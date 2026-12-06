"""Tests for Path B two-scale spatial geometry and unified-timeline inline readout."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np

from mr_mem_aml.line_read import LineReadPolicy, RawMessage, Step, compose
from mr_mem_aml.pathb import build_two_scale_space, select_skeleton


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
        "r1": RawMessage("user", "RAW_DETAIL_A1", t1, (1, 1)),
        "r2": RawMessage("user", "RAW_DETAIL_A2", t2, (1, 2)),
        "r3": RawMessage("user", "RAW_DETAIL_A3", t3, (1, 3)),
        "r4": RawMessage("user", "RAW_DETAIL_A4", t4, (2, 1)),
    }
    src_map = {"a1": ("r1",), "a2": ("r2",), "a3": ("r3",), "a4": ("r4",)}
    threads = {
        "t_s1": {"summary": "Alpha phase 1", "members": ["a1", "a2", "a3"]},
        "t_s2": {"summary": "Alpha phase 2", "members": ["a4"]},
    }
    # Session 2 anchor (a4) ranked #1, Session 1 anchor (a2) ranked #2; a1 & a3 are Path B skeleton!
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
        tree_of=lambda _: 0,  # both stretches belong to Path B Tree #0
    )
    assert len(items) == 2
    # Stretches inside the same Path B Tree must be ordered chronologically (S1 -> S2)
    assert "Alpha phase 1" in items[0]["content"]
    assert "Alpha phase 2" in items[1]["content"]

    s1_text = items[0]["content"]
    # Inline chronological order inside Session 1 stretch: a1 -> a2 -> a3
    i1 = s1_text.index("User started project Alpha")
    i2 = s1_text.index("User chose SQLite for Alpha")
    i3 = s1_text.index("User tested Alpha locally")
    assert i1 < i2 < i3
    # Raw excerpts ONLY on search-found anchors (a2, a4), NEVER on skeleton-only SBs (a1, a3)
    assert "RAW_DETAIL_A2" in s1_text
    assert "RAW_DETAIL_A1" not in s1_text
    assert "RAW_DETAIL_A3" not in s1_text
    assert "RAW_DETAIL_A4" in items[1]["content"]
    # Zero terminator tag leakage (LCE_FROZEN §4.1)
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
    # Project A across two stretches (t_a1, t_a2), unrelated Project B (t_b1)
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
    # Only a1 is found; b1/b2 are in ranked but NOT in Project A's Tree.
    # Budget=100, each SB=30, new-stretch header=90 -> a2 (hit stretch, 30) fits,
    # a3 (new stretch t_a2, 120) exceeds budget, and unrelated b1/b2 are NEVER backfilled.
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

    # With budget=160, t_a2 (90+30=120) now fits too, still zero leak from unrelated Project B.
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
