"""Tests for Path B CSLS anti-hubness, Query-Conditioned Evidence Forest, and readout wiring."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np

from mr_mem_aml.line_read import LineReadPolicy, RawMessage, Step, compose, compose_within
from mr_mem_aml.pathb import (
    _components,
    build_two_scale_space,
    csls_scores,
    mutual_knn,
    select_evidence_forest,
    select_skeleton,
)


def test_two_scale_space_separates_projects_and_unites_cross_session_stretches():
    # Two orthogonal projects (A in dims 0-1, B in dims 2-3) across two sessions
    vecs = {
        "a1": np.array([1.0, 0.1, 0.0, 0.0]),
        "a2": np.array([0.95, 0.2, 0.0, 0.0]),
        "a3": np.array([0.92, 0.15, 0.0, 0.0]),
        "a4": np.array([0.96, 0.05, 0.0, 0.0]),
        "b1": np.array([0.0, 0.0, 1.0, 0.1]),
        "b2": np.array([0.0, 0.0, 0.95, 0.2]),
    }
    order = {"a1": 1, "a2": 2, "b1": 3, "b2": 4, "a3": 5, "a4": 6}
    threads = {
        "t_a_s1": {"summary": "Project A kickoff", "members": ["a1", "a2"]},
        "t_b_s1": {"summary": "Project B setup", "members": ["b1", "b2"]},
        "t_a_s2": {"summary": "Project A follow-up", "members": ["a3", "a4"]},
    }
    space = build_two_scale_space(
        vecs, order, threads, sb_k=2, sb_min_sim=0.7, stretch_k=2, stretch_min_sim=0.72
    )
    assert space.tree_of_sb("a1") == space.tree_of_sb("a3")
    assert space.tree_of_sb("a1") != space.tree_of_sb("b1")
    skel = select_skeleton(
        space,
        ranked=["a4", "b1", "a2"],
        found={"a4", "b1"},
        text_len=lambda b: 20,
        sb_order=order,
        char_budget=200,
        tree_seeds=1,
    )
    assert "a1" in skel and "a2" in skel and "a3" in skel
    assert "a4" not in skel and "b1" not in skel


def test_compose_inline_skeleton_unified_chronological_timeline_and_raw_isolation():
    t1 = datetime(2026, 11, 1, 10, 0, tzinfo=UTC)
    t2 = datetime(2026, 11, 1, 10, 5, tzinfo=UTC)
    t3 = datetime(2026, 11, 1, 10, 10, tzinfo=UTC)
    t4 = datetime(2026, 11, 5, 14, 0, tzinfo=UTC)
    steps = {
        "a1": Step("User started project Alpha [confirmed; before]", t1, True, (1, 1)),
        "a2": Step("User chose SQLite for Alpha [confirmed; before]", t2, True, (1, 2)),
        "a3": Step("User tested Alpha locally [confirmed; before]", t3, True, (1, 3)),
        "a4": Step("User deployed Alpha to staging [confirmed; before]", t4, True, (2, 1)),
    }
    raws = {
        "r1": RawMessage("RAW_DETAIL_A1", "user", t1, (1, 1)),
        "r2": RawMessage("RAW_DETAIL_A2", "user", t2, (1, 2)),
        "r3": RawMessage("RAW_DETAIL_A3", "user", t3, (1, 3)),
        "r4": RawMessage("RAW_DETAIL_A4", "user", t4, (2, 1)),
    }
    src_map = {"a1": ("r1",), "a2": ("r2",), "a3": ("r3",), "a4": ("r4",)}
    threads = {
        "t_s1": {"summary": "Alpha phase 1", "members": ["a1", "a2", "a3"]},
        "t_s2": {"summary": "Alpha phase 2", "members": ["a4"]},
    }
    pol = LineReadPolicy(
        by_stretch=True,
        sbs=2,
        marks=False,
        raw_of_sb="hits",
        sb_raw=True,
        raw_under_sb=True,
        assistant="step",
    )
    items = compose(
        "Alpha history",
        ranked=["a4", "a2", "a1", "a3"],
        raw_records=["r4", "r2"],
        policy=pol,
        lang="en",
        step=steps.__getitem__,
        parents=lambda _: (),
        children=lambda _: (),
        sources=src_map.__getitem__,
        message=raws.get,
        threads=lambda: threads,
        blocks_of=lambda r: [b for b, rs in src_map.items() if r in rs],
        extra_skeleton=["a1", "a3"],
        tree_of=lambda _: 0,
    )
    assert len(items) == 2
    assert "Alpha phase 1" in items[0]["content"]
    assert "Alpha phase 2" in items[1]["content"]

    s1_text = items[0]["content"]
    i1 = s1_text.index("User started project Alpha")
    i2 = s1_text.index("User chose SQLite for Alpha")
    i3 = s1_text.index("User tested Alpha locally")
    assert i1 < i2 < i3
    assert "RAW_DETAIL_A2" in s1_text
    assert "RAW_DETAIL_A1" not in s1_text
    assert "RAW_DETAIL_A3" not in s1_text
    assert "RAW_DETAIL_A4" in items[1]["content"]
    assert "[confirmed; before]" not in s1_text
    assert "[confirmed; before]" not in items[1]["content"]


def test_user_full_under_preserves_short_user_message_and_strips_pasted():
    t1 = datetime(2026, 11, 1, 10, 0, tzinfo=UTC)
    full_msg = "First sentence has key fact. Second sentence is in span. PASTED_BLOB"
    p_start = full_msg.index("PASTED_BLOB")
    s_start = full_msg.index("Second sentence")
    s_end = full_msg.index(" PASTED_BLOB")
    steps = {"b1": Step("User shared a detail [confirmed; before]", t1, True, (1, 1))}
    raws = {"r1": RawMessage(full_msg, "user", t1, (1, 1))}
    ptrs = {"b1": {"chars": True, "own": {"r1": [[s_start, s_end]]}, "parts": []}}

    def run(user_full_under: int) -> str:
        pol = LineReadPolicy(
            by_stretch=True,
            sbs=1,
            marks=False,
            raw_of_sb="hits",
            sb_raw=True,
            raw_under_sb=True,
            assistant="told",
            user_full_under=user_full_under,
        )
        items = compose(
            "key fact",
            ranked=["b1"],
            raw_records=["r1"],
            hit_chars={"r1": [[s_start, s_end]]},
            policy=pol,
            lang="en",
            step=steps.__getitem__,
            parents=lambda _: (),
            children=lambda _: (),
            sources=lambda _: ("r1",),
            message=raws.get,
            pointers=ptrs.get,
            pasted=lambda r: [(p_start, len(full_msg))] if r == "r1" else (),
            threads=lambda: {},
            blocks_of=lambda r: ["b1"] if r == "r1" else [],
        )
        return "\n".join(x["content"] for x in items)

    sliced = run(0)
    assert "First sentence has key fact." not in sliced
    assert "Second sentence is in span." in sliced

    kept = run(2000)
    assert "First sentence has key fact." in kept
    assert "Second sentence is in span." in kept
    assert "PASTED_BLOB" not in kept
    assert "left out" in kept


def test_select_skeleton_precision_no_backfill_and_header_budget():
    vecs = {
        "a1": np.array([1.0, 0.05, 0.0, 0.0]),
        "a2": np.array([0.98, 0.1, 0.0, 0.0]),
        "a3": np.array([0.96, 0.12, 0.0, 0.0]),
        "b1": np.array([0.0, 0.0, 1.0, 0.05]),
        "b2": np.array([0.0, 0.0, 0.98, 0.1]),
    }
    order = {"a1": 1, "a2": 2, "a3": 3, "b1": 4, "b2": 5}
    threads = {
        "t_a1": {"summary": "A part 1", "members": ["a1", "a2"]},
        "t_a2": {"summary": "A part 2", "members": ["a3"]},
        "t_b1": {"summary": "Unrelated B", "members": ["b1", "b2"]},
    }
    space = build_two_scale_space(
        vecs, order, threads, sb_k=2, sb_min_sim=0.7, stretch_k=2, stretch_min_sim=0.72
    )
    skel = select_skeleton(
        space,
        ranked=["a1", "b1", "b2", "a2", "a3"],
        found={"a1"},
        text_len=lambda _: 30,
        sb_order=order,
        char_budget=100,
        tree_seeds=1,
        backfill_ranked=False,
        unit_header_len=lambda u: 90 if u in threads else 0,
    )
    assert skel == ["a2"]

    skel2 = select_skeleton(
        space,
        ranked=["a1", "b1", "b2", "a2", "a3"],
        found={"a1"},
        text_len=lambda _: 30,
        sb_order=order,
        char_budget=160,
        tree_seeds=1,
        backfill_ranked=False,
        unit_header_len=lambda u: 90 if u in threads else 0,
    )
    assert skel2 == ["a2", "a3"]


def test_has_natural_breakpoint_max_open_prevents_mega_stretch():
    from mr_mem_aml.compiler import has_natural_breakpoint

    assert has_natural_breakpoint([False] * 6, 8, flush_closed=False, max_open=0) is False
    assert has_natural_breakpoint([False] * 6, 8, flush_closed=False, max_open=12) is True
    assert has_natural_breakpoint([False] * 3, 4, flush_closed=False, max_open=12) is False


def test_csls_anti_hubness_suppresses_generic_course_bridge():
    """Generic hub vector bridging clusters under raw cosine is broken by CSLS scaling."""
    vecs: dict[str, np.ndarray] = {}
    # Two specific sub-topics (c0, c1) of 2 nodes each + dense generic boilerplate cluster (g_*)
    for j in range(2):
        v0 = np.array([0.62, 0.77, 0.0, 0.0, 0.12 * (j + 1)], dtype=np.float32)
        vecs[f"c0_{j}"] = v0 / np.linalg.norm(v0)
        v1 = np.array([0.62, 0.0, 0.77, 0.0, 0.12 * (j + 1)], dtype=np.float32)
        vecs[f"c1_{j}"] = v1 / np.linalg.norm(v1)
    for j in range(8):
        vg = np.array([0.92, 0.10, 0.10, 0.35, 0.02 * j], dtype=np.float32)
        vecs[f"gen_{j}"] = vg / np.linalg.norm(vg)
    # Bridge hub has cos ~0.78 to c0_0 & c1_0 AND ~0.92 to all 8 generic nodes (high r_K!)
    hub = np.array([0.84, 0.37, 0.37, 0.14, 0.0], dtype=np.float32)
    vecs["hub"] = hub / np.linalg.norm(hub)
    ids = sorted(vecs)

    mat = np.stack([vecs[i] for i in ids], axis=0)
    csls, rk = csls_scores(mat @ mat.T, csls_k=8)
    assert csls.shape == (len(ids), len(ids))
    assert rk[ids.index("hub")] > rk[ids.index("c0_0")]
    assert csls[ids.index("c0_0"), ids.index("hub")] < 0.0

    # Without CSLS (`csls_k=0`), `k=10` raw mKNN bridges c0 and c1 via `hub`
    raw_adj = mutual_knn(ids, vecs, k=10, min_sim=0.72, csls_k=0)
    raw_comps = _components(ids, raw_adj)
    assert any("c0_0" in c and "c1_0" in c for c in raw_comps)

    # With CSLS (`csls_k=8`), `csls(c0_0, hub) < 0` rejects the hub bridge cleanly
    csls_adj = mutual_knn(ids, vecs, k=10, min_sim=0.72, csls_k=8, min_csls=0.02)
    csls_comps = _components(ids, csls_adj)
    assert not any("c0_0" in c and "c1_0" in c for c in csls_comps)


def test_evidence_forest_2hop_edges_entity_tokens_and_forgot_sealing():
    """2-hop expansion traverses explicit links, CSLS mKNN, and rare entity_tokens while
    strictly excluding FORGOT-sealed units and capping |C_q| <= 60."""
    rng = np.random.default_rng(42)
    vecs: dict[str, np.ndarray] = {}
    order: dict[str, int] = {}
    sb_texts: dict[str, str] = {}

    # Seed in Session 1
    vecs["seed"] = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    order["seed"] = 1
    sb_texts["seed"] = "User configured `fnOS` storage pool and `src/router/jwt_guard.py`"

    # Edge (a): explicit settled_by target in distant vector region
    vecs["settled_step"] = np.array([0.1, 0.99, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    vecs["settled_step"] /= np.linalg.norm(vecs["settled_step"])
    order["settled_step"] = 20
    sb_texts["settled_step"] = "User finalized the storage migration schedule"

    # Edge (c): rare identifier co-occurrence (`fnOS` + `src/router/jwt_guard.py`) with low cosine
    vecs["entity_peer"] = np.array([0.15, 0.0, 0.98, 0.0, 0.0, 0.0], dtype=np.float32)
    vecs["entity_peer"] /= np.linalg.norm(vecs["entity_peer"])
    order["entity_peer"] = 30
    sb_texts["entity_peer"] = "User patched `src/router/jwt_guard.py` on `fnOS` backup node"

    # Edge (b): CSLS mKNN complementary facet (moderate cosine ~0.80, below 0.88 redundancy gate)
    vecs["mknn_peer"] = np.array([0.80, 0.0, 0.0, 0.60, 0.0, 0.0], dtype=np.float32)
    vecs["mknn_peer"] /= np.linalg.norm(vecs["mknn_peer"])
    order["mknn_peer"] = 40
    sb_texts["mknn_peer"] = "User benchmarked snapshot throughput"

    # FORGOT-sealed unit: high cosine + shared identifier, MUST NEVER enter cross-unit expansion
    vecs["sealed_sb"] = np.array([0.96, 0.28, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    vecs["sealed_sb"] /= np.linalg.norm(vecs["sealed_sb"])
    order["sealed_sb"] = 50
    sb_texts["sealed_sb"] = "User asked assistant to forget `fnOS` credentials"

    # Add 80 2-hop background SBs branching off a noisy hub so 2-hop pool exceeds 60
    vecs["hub_step"] = np.array([0.45, 0.0, 0.0, 0.0, 0.89, 0.0], dtype=np.float32)
    vecs["hub_step"] /= np.linalg.norm(vecs["hub_step"])
    order["hub_step"] = 90
    sb_texts["hub_step"] = "User started general practice list"
    for idx in range(80):
        noise = rng.normal(0.0, 0.18, size=6).astype(np.float32)
        v = np.array([0.20, 0.0, 0.0, 0.0, 0.95, 0.0], dtype=np.float32) + noise
        mid = f"bg_{idx}"
        vecs[mid] = v / np.linalg.norm(v)
        order[mid] = 100 + idx
        sb_texts[mid] = f"User worked on generic exercise {idx}"

    threads = {
        "t_seed": {"summary": "Setup session", "members": ["seed"]},
        "t_settle": {"summary": "Migration settled", "members": ["settled_step"]},
        "t_entity": {"summary": "Router patch", "members": ["entity_peer"]},
        "t_mknn": {"summary": "Throughput check", "members": ["mknn_peer"]},
        "t_sealed": {"summary": "Forget directive", "members": ["sealed_sb"]},
    }
    bg_parents: dict[str, tuple[str, ...]] = {"hub_step": ("seed",)}
    for i in range(80):
        bg_parents[f"bg_{i}"] = ("hub_step",)
    space = build_two_scale_space(
        vecs,
        order,
        threads,
        sb_k=4,
        sb_min_sim=0.68,
        stretch_k=4,
        stretch_min_sim=0.70,
        sb_texts=sb_texts,
        sb_parents=bg_parents,
        sb_settled_by={"seed": ("settled_step",)},
        sealed_sbs={"sealed_sb"},
    )
    assert "sealed_sb" in space.sealed_sbs
    assert "t_sealed" in space.sealed_units
    assert "entity_peer" in space.entity_adj.get("seed", {})

    good = {"seed", "settled_step", "entity_peer", "mknn_peer"}
    res = select_evidence_forest(
        space,
        ranked=["seed", "settled_step", "entity_peer", "mknn_peer"],
        found={"seed"},
        text_len=lambda _: 40,
        sb_order=order,
        char_budget=2500,
        max_candidates=60,
        relevance=lambda m: 0.65 if m in good else 0.1,
    )
    assert res.candidate_pool_size <= 60
    assert "sealed_sb" not in res.selected
    assert "settled_step" in res.cross_selected
    assert "entity_peer" in res.cross_selected
    assert "mknn_peer" in res.cross_selected


def test_third_surface_redundancy_suppression_preserves_causal_progression():
    """Candidates with cos > 0.88 to an anchor are suppressed as 3rd-surface repeated drills
    ONLY when no direct/indirect after/settles path connects them."""
    vecs = {
        "anchor": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        # Identical high cosine (0.96 > 0.88) to `anchor`:
        "dup_drill": np.array([0.96, 0.28, 0.0, 0.0], dtype=np.float32),
        "mid_step": np.array([0.82, 0.57, 0.0, 0.0], dtype=np.float32),
        "causal_step": np.array([0.96, 0.0, 0.28, 0.0], dtype=np.float32),
        # Orthogonal distractor so CSLS has realistic background variance
        "other_topic": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
    }
    for k in list(vecs):
        vecs[k] = vecs[k] / np.linalg.norm(vecs[k])
    order = {"anchor": 1, "mid_step": 2, "causal_step": 3, "dup_drill": 4, "other_topic": 5}
    threads = {
        "t_anc": {"summary": "Initial schema design", "members": ["anchor"]},
        "t_causal": {"summary": "Schema v2 follow-up", "members": ["mid_step", "causal_step"]},
        "t_drill": {"summary": "Repeated practice drill", "members": ["dup_drill"]},
        "t_other": {"summary": "Unrelated topic", "members": ["other_topic"]},
    }
    # 2-hop indirect `after` path: anchor -> mid_step -> causal_step; NO path to dup_drill
    space = build_two_scale_space(
        vecs,
        order,
        threads,
        sb_k=3,
        sb_min_sim=0.65,
        stretch_k=3,
        stretch_min_sim=0.68,
        sb_parents={"mid_step": ("anchor",), "causal_step": ("mid_step",)},
    )
    res = select_evidence_forest(
        space,
        ranked=["anchor", "dup_drill", "causal_step", "mid_step"],
        found={"anchor"},
        text_len=lambda _: 40,
        sb_order=order,
        char_budget=2000,
        relevance=lambda m: 0.75 if m != "other_topic" else 0.0,
    )
    assert "causal_step" in res.selected
    assert "dup_drill" not in res.selected


def test_unbounded_evidence_forest_prevents_hairball_without_hard_cap():
    """On a 120-SB single-domain chain where static connected components collapse all 120 SBs
    into one component, unbounded Evidence Forest (no 24-SB cap) stays compact."""
    vecs: dict[str, np.ndarray] = {}
    order: dict[str, int] = {}
    parents: dict[str, tuple[str, ...]] = {}
    threads: dict[str, dict[str, object]] = {}
    for i in range(120):
        angle = 0.035 * i
        v = np.array(
            [0.72, 0.55 * np.cos(angle), 0.55 * np.sin(angle), 0.05 * ((i % 7) - 3)],
            dtype=np.float32,
        )
        mid = f"m_{i:03d}"
        vecs[mid] = v / np.linalg.norm(v)
        order[mid] = i + 1
        if i > 0:
            parents[mid] = (f"m_{i - 1:03d}",)
        if i % 3 == 0:
            tid = f"t_{i // 3:02d}"
            threads[tid] = {
                "summary": f"Math lesson segment {i // 3}",
                "members": [f"m_{j:03d}" for j in range(i, min(120, i + 3))],
            }

    space = build_two_scale_space(
        vecs,
        order,
        threads,
        sb_k=4,
        sb_min_sim=0.68,
        stretch_k=4,
        stretch_min_sim=0.70,
        sb_parents=parents,
    )
    q_vec = vecs["m_060"]
    res = select_evidence_forest(
        space,
        ranked=[f"m_{i:03d}" for i in range(58, 70)],
        found={"m_060", "m_061"},
        text_len=lambda _: 80,
        sb_order=order,
        char_budget=1_000_000,  # No hard 24-SB cap and effectively infinite char budget
        relevance=lambda m: float(q_vec @ vecs[m]),
    )
    assert res.candidate_pool_size <= 60
    assert 1 <= len(res.selected) <= 30
    tree_counts: dict[int, int] = {}
    for b, tid in res.sb_tree_id.items():
        if b in set(res.selected) | {"m_060", "m_061"}:
            tree_counts[tid] = tree_counts.get(tid, 0) + 1
    assert max(tree_counts.values()) <= 22


def test_decoupled_cross_stretch_quota_and_targeted_raw_attachment_no_stamp_leak():
    """Cross-stretch quota prevents hit_units_first starvation, attaches compact pointed user
    raw spans (excluding pasted/assistant text) within readout_tokens, and leaks 0 stamps."""
    vecs: dict[str, np.ndarray] = {}
    order: dict[str, int] = {}
    # Hit stretch has anchor h0 + 12 verbose siblings that previously starved cross-stretch SBs
    hit_members = []
    for i in range(13):
        mid = f"h_{i}"
        v = np.array([0.92, 0.15 + 0.02 * i, 0.0, 0.0], dtype=np.float32)
        vecs[mid] = v / np.linalg.norm(v)
        order[mid] = i + 1
        hit_members.append(mid)

    # Complementary cross-stretch SB c1 linked by origin + mKNN (moderate cosine 0.82)
    v_c1 = np.array([0.82, 0.0, 0.57, 0.0], dtype=np.float32)
    vecs["c_1"] = v_c1 / np.linalg.norm(v_c1)
    order["c_1"] = 50

    v_other = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    vecs["z_1"] = v_other
    order["z_1"] = 60

    threads = {
        "t_hit": {"summary": "Phase 1 kickoff", "members": hit_members},
        "t_cross": {
            "summary": "Phase 2 benchmark",
            "members": ["c_1"],
            "origin": {"thread": "t_hit", "step": "h_0", "why": ""},
        },
        "t_other": {"summary": "Other", "members": ["z_1"]},
    }
    space = build_two_scale_space(vecs, order, threads, sb_k=4, sb_min_sim=0.68, stretch_k=4)
    res = select_evidence_forest(
        space,
        ranked=["h_0", "c_1", *hit_members[1:]],
        found={"h_0"},
        text_len=lambda _: 60,
        sb_order=order,
        char_budget=450,
        cross_share=0.60,
        unit_header_len=lambda u: 120 if u in threads else 0,
        relevance=lambda m: 0.80 if m in {"h_0", "c_1"} else 0.45,
    )
    assert "c_1" in res.cross_selected
    assert "c_1" in res.promoted_raw

    # Verify compose_within attaches c_1's pointed user own span (not pasted, not assistant),
    # preserves anchor raw on h_0, and leaks zero status stamps!
    t1 = datetime(2026, 11, 1, 9, 0, tzinfo=UTC)
    t2 = datetime(2026, 11, 8, 15, 30, tzinfo=UTC)
    c1_msg = "Latency dropped to 11.4ms on 2026-11-08. ATTACHED_LOG_BLOB"
    p_idx = c1_msg.index("ATTACHED_LOG_BLOB")
    own_end = c1_msg.index(" ATTACHED_LOG_BLOB")
    steps = {
        m: Step(
            f"Step {m} [confirmed; before]",
            t1,
            True,
            (1, idx + 1),
            holder="self",
            stance="fact",
        )
        for idx, m in enumerate(hit_members)
    }
    # Even when c_1 has stance="question", user's own factual clause must still attach cleanly
    steps["c_1"] = Step(
        "User reported benchmark drop and asked next step [likely; after]",
        t2,
        False,
        (2, 1),
        holder="self",
        stance="question",
    )
    raws = {
        "r_h0": RawMessage("ANCHOR_USER_FACT_H0", "user", t1, (1, 1)),
        "r_c1_u": RawMessage(c1_msg, "user", t2, (2, 1)),
        "r_c1_ai": RawMessage("ASSISTANT_SPECULATION_DO_NOT_PROMOTE", "assistant", t2, (2, 2)),
    }
    src_map = {m: ("r_h0",) for m in hit_members}
    src_map["c_1"] = ("r_c1_u", "r_c1_ai")
    ptrs = {
        "h_0": {"chars": True, "own": {"r_h0": [[0, len("ANCHOR_USER_FACT_H0")]]}, "parts": []},
        "c_1": {
            "chars": True,
            "own": {"r_c1_u": [[0, own_end]]},
            "parts": [{"r_c1_ai": [[0, 36]]}],
        },
    }

    base_pol = LineReadPolicy(
        by_stretch=True,
        sbs=1,
        marks=False,
        raw_of_sb="hits",
        sb_raw=True,
        raw_under_sb=True,
        assistant="told",
        readout_tokens=2000,
    )
    # Off by default: identical baseline without cross-stretch skeleton/raw
    items_off = compose_within(
        "benchmark latency",
        ranked=["h_0"],
        raw_records=["r_h0"],
        policy=base_pol,
        lang="en",
        step=steps.__getitem__,
        parents=lambda _: (),
        children=lambda _: (),
        sources=src_map.__getitem__,
        message=raws.get,
        pointers=ptrs.get,
        pasted=lambda r: [(p_idx, len(c1_msg))] if r == "r_c1_u" else (),
        threads=lambda: threads,
        blocks_of=lambda r: ["h_0"] if r == "r_h0" else ["c_1"],
    )
    off_txt = "\n".join(i["content"] for i in items_off)
    assert "ANCHOR_USER_FACT_H0" in off_txt
    assert "11.4ms" not in off_txt

    pol_on = LineReadPolicy(
        by_stretch=True,
        sbs=1,
        marks=False,
        raw_of_sb="hits",
        sb_raw=True,
        raw_under_sb=True,
        assistant="told",
        readout_tokens=2000,
        pathb_skeleton_chars=450,
        pathb_raw_chars=800,
    )
    items_on = compose_within(
        "benchmark latency",
        ranked=["h_0"],
        raw_records=["r_h0"],
        policy=pol_on,
        lang="en",
        step=steps.__getitem__,
        parents=lambda _: (),
        children=lambda _: (),
        sources=src_map.__getitem__,
        message=raws.get,
        pointers=ptrs.get,
        pasted=lambda r: [(p_idx, len(c1_msg))] if r == "r_c1_u" else (),
        threads=lambda: threads,
        blocks_of=lambda r: ["h_0"] if r == "r_h0" else ["c_1"],
        extra_skeleton=res.selected,
        promoted_raw_sbs=res.promoted_raw,
        tree_of=res.tree_of_sb,
    )
    on_txt = "\n".join(i["content"] for i in items_on)
    assert "ANCHOR_USER_FACT_H0" in on_txt
    assert "Latency dropped to 11.4ms on 2026-11-08." in on_txt
    assert "ATTACHED_LOG_BLOB" not in on_txt
    assert "ASSISTANT_SPECULATION_DO_NOT_PROMOTE" not in on_txt
    assert "[confirmed; before]" not in on_txt
    assert "[likely; after]" not in on_txt
