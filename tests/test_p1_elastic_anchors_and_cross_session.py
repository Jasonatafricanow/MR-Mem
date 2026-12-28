"""P1 unit tests: elastic anchors, anti-backflow closure, cross-session & write-side wakeup."""

from __future__ import annotations

import hashlib

import numpy as np

from mr_mem_aml.truespan.contract import CompiledSB
from mr_mem_aml.truespan.engine import TrueSpanReadout, TrueSpanStore
from mr_mem_aml.truespan.readout import expand_and_deref_d3
from mr_mem_aml.truespan.retrieval import retrieve_d2_seeds
from mr_mem_aml.truespan.runtime_modes import DynamicSessionRuntime, local_ngram_encode
from mr_mem_aml.truespan.segmenter import Span


def _axis_enc(dim: int = 512):
    """Deterministic orthogonal-axis + n-gram encoder for repeatable elastic & graph tests."""
    axes: tuple[tuple[int, tuple[str, ...]], ...] = (
        (0, ("quartz", "oscillator", "crystal", "clock")),
        (1, ("marathon", "running", "mileage", "tempo", "race", "shoes")),
        (2, ("aurora", "telescope", "nebula", "starlight")),
        (3, ("glacier", "kayak", "fjord", "paddle")),
        (4, ("ceramic", "kiln", "glaze", "pottery")),
        (5, ("solar", "inverter", "battery", "grid")),
        (6, ("orchard", "grafting", "apple", "pruning")),
        (7, ("neptune", "cryovolcano", "triton")),
    )

    def _enc(texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, dim), dtype=np.float32)
        tail = local_ngram_encode(texts, dim=dim - 16)
        out = np.zeros((len(texts), dim), dtype=np.float32)
        out[:, 16:] = tail * 0.20
        for row, txt in enumerate(texts):
            low = (txt or "").lower()
            for ax, kws in axes:
                hits = sum(1 for kw in kws if kw in low)
                if hits:
                    out[row, ax] += 1.0 + 0.1 * min(hits, 3)
            norm = float(np.linalg.norm(out[row]))
            if norm <= 1e-8:
                h = hashlib.blake2b(low.encode("utf-8"), digest_size=8).digest()
                out[row, 16 + (h[0] % (dim - 16))] = 1.0
                norm = 1.0
            out[row] /= norm
        return out

    return _enc


def _mk_span(
    idx: int,
    text: str,
    *,
    sess: str,
    role: str = "user",
    ts: str = "2026-08-01T10:00:00Z",
    part: int = 1,
) -> Span:
    return Span(
        span_id=f"M{idx}.{part}",
        msg_id=f"M{idx}",
        msg_idx=idx,
        part_idx=part,
        session_id=sess,
        role=role,
        speaker="User" if role == "user" else "Assistant",
        timestamp=ts,
        kind="prose",
        full_text=text,
    )


def _bg_blocks(count: int, start_idx: int = 1) -> tuple[list[Span], list[CompiledSB], int]:
    topics = (
        "Checked office inventory audit and shelf labeling status",
        "Restocked pantry staples, grains, and kitchen spices",
        "Reviewed commuter rail timetable and monthly pass renewal",
        "Adjusted home desk ergonomics and routed monitor cables",
        "Logged balcony rain gauge reading and morning breeze",
        "Summarized classical history essays from reading group",
    )
    spans: list[Span] = []
    cbs: list[CompiledSB] = []
    m = start_idx
    for i in range(count):
        sess = f"S_BG_{i + 1:02d}"
        txt = f"{topics[i % len(topics)]} (ref BG_{i + 1:03d})."
        sp = _mk_span(m, txt, sess=sess, ts=f"2026-06-{(i % 28) + 1:02d}T09:00:00Z")
        spans.append(sp)
        cbs.append(CompiledSB(id=f"BG{i + 1}", session_id=sess, spans=[sp.span_id], text=txt))
        m += 1
    return spans, cbs, m


def test_elastic_anchors_sharp_tight_broad_expands_and_zero_signal_abstains() -> None:
    enc = _axis_enc()
    spans, cbs, m = _bg_blocks(32)

    # 1) Single sharp point target (quartz oscillator)
    sp_q = _mk_span(
        m,
        "Measured quartz oscillator drift at 0.4ppm with crystal XTAL-902.",
        sess="S_Q",
    )
    spans.append(sp_q)
    cbs.append(
        CompiledSB(
            "B_Q", "S_Q", [sp_q.span_id], "Measured quartz oscillator crystal XTAL-902 drift."
        )
    )
    m += 1

    # 2) Broad multi-session cluster (5 marathon training sessions)
    for k in range(1, 6):
        sp_m = _mk_span(
            m,
            f"Marathon training session {k}: tempo running mileage {10 + k}km in race shoes.",
            sess=f"S_MAR_{k}",
            ts=f"2026-07-0{k}T07:00:00Z",
        )
        spans.append(sp_m)
        cbs.append(
            CompiledSB(
                f"B_MAR_{k}",
                f"S_MAR_{k}",
                [sp_m.span_id],
                f"Marathon running session {k} tempo mileage {10 + k}km race shoes.",
            )
        )
        m += 1

    # 3) Distinct rare-entity anchors for cond_b multi-entity coverage
    sp_e1 = _mk_span(
        m, "Booked kayak trip across fjord FJOR-411 near the glacier.", sess="S_E1"
    )
    sp_e2 = _mk_span(
        m + 1, "Fired ceramic pottery glaze test KILN-887 at cone six.", sess="S_E2"
    )
    spans.extend([sp_e1, sp_e2])
    cbs.extend(
        [
            CompiledSB("B_E1", "S_E1", [sp_e1.span_id], "Glacier fjord kayak trip FJOR-411."),
            CompiledSB(
                "B_E2", "S_E2", [sp_e2.span_id], "Ceramic kiln glaze pottery test KILN-887."
            ),
        ]
    )

    store = TrueSpanStore()
    store.ingest_window(spans, cbs, compile_profile="companion")
    ro = TrueSpanReadout(store, enc, compile_profile="companion")

    # (a) Sharp single-point query stays tight (1..3 anchors)
    d2_sharp = retrieve_d2_seeds(ro, "What was the quartz oscillator XTAL-902 crystal drift?")
    bi_q = next(i for i, b in enumerate(store.blocks) if "XTAL-902" in b.text)
    assert bi_q in d2_sharp.base_seed_bis
    assert 1 <= len(d2_sharp.base_seed_bis) <= 3

    # (b) Broad cluster query elastically gathers all 5 marathon anchors via cond_a
    d2_broad = retrieve_d2_seeds(
        ro, "Summarize all my marathon running tempo mileage and race shoes."
    )
    mar_bis = {i for i, b in enumerate(store.blocks) if "Marathon" in b.text}
    assert len(mar_bis) == 5
    assert mar_bis.issubset(set(d2_broad.base_seed_bis))

    # (c) Multi-entity query gathers BOTH rare entities via cond_b (zero regexes)
    d2_multi = retrieve_d2_seeds(
        ro, "Compare FJOR-411 glacier kayak notes with KILN-887 kiln test."
    )
    bi_e1 = next(i for i, b in enumerate(store.blocks) if "FJOR-411" in b.text)
    bi_e2 = next(i for i, b in enumerate(store.blocks) if "KILN-887" in b.text)
    assert {bi_e1, bi_e2}.issubset(set(d2_multi.base_seed_bis))

    # (d) Completely orthogonal zero-signal query yields empty base_seed_bis
    d2_ood = retrieve_d2_seeds(ro, "neptune cryovolcano triton")
    assert d2_ood.base_seed_bis == ()


def test_cross_session_unblocked_and_spoiler_rejected_with_zero_sibling_backflow() -> None:
    enc = _axis_enc()
    spans, cbs, m = _bg_blocks(32)

    # Cross-session 2-hop `after` chain + cross-session relevant `continued_by` + unrelated spoiler
    sp_root = _mk_span(
        m, "Early solar inverter battery sizing draft on grid phase one.", sess="S_CS1"
    )
    sp_mid = _mk_span(
        m + 1, "Follow-up solar inverter battery cabling audit for grid tie.", sess="S_CS2"
    )
    sp_hit = _mk_span(
        m + 2,
        "Finalized solar inverter battery INV-5500 grid cutout specification.",
        sess="S_CS3",
    )
    sp_rel_cont = _mk_span(
        m + 3,
        "Commissioned solar inverter battery array and verified grid sync output.",
        sess="S_CS4",
    )
    sp_spoiler = _mk_span(
        m + 4,
        "Unrelated orchard apple grafting and pruning schedule for autumn.",
        sess="S_CS5",
    )

    # Same-session parent -> two sibling children to prove ZERO parent->sibling backflow
    sp_p = _mk_span(
        m + 5, "Nebula telescope aurora session setup and mount alignment.", sess="S_TREE"
    )
    sp_c1 = _mk_span(
        m + 6,
        "Captured aurora nebula starlight exposure TARGET_FRAME_01 with telescope.",
        sess="S_TREE",
    )
    sp_c2 = _mk_span(
        m + 7,
        "Separate aurora nebula starlight branch SIBLING_BRANCH_02 with telescope.",
        sess="S_TREE",
    )
    spans.extend([sp_root, sp_mid, sp_hit, sp_rel_cont, sp_spoiler, sp_p, sp_c1, sp_c2])
    cbs.extend(
        [
            CompiledSB(
                "B_ROOT", "S_CS1", [sp_root.span_id], "Solar inverter battery grid phase one."
            ),
            CompiledSB(
                "B_MID",
                "S_CS2",
                [sp_mid.span_id],
                "Solar inverter battery grid cabling.",
                after=["B_ROOT"],
            ),
            CompiledSB(
                "B_HIT",
                "S_CS3",
                [sp_hit.span_id],
                "Solar inverter battery INV-5500 grid cutout spec.",
                after=["B_MID"],
            ),
            CompiledSB(
                "B_CONT",
                "S_CS4",
                [sp_rel_cont.span_id],
                "Solar inverter battery grid sync verification.",
                after=["B_HIT"],
            ),
            CompiledSB(
                "B_SPOIL",
                "S_CS5",
                [sp_spoiler.span_id],
                "Orchard apple grafting and pruning autumn schedule.",
                after=["B_HIT"],
            ),
            CompiledSB("B_P", "S_TREE", [sp_p.span_id], "Nebula telescope aurora mount setup."),
            CompiledSB(
                "B_C1",
                "S_TREE",
                [sp_c1.span_id],
                "Aurora nebula starlight TARGET_FRAME_01.",
                after=["B_P"],
            ),
            CompiledSB(
                "B_C2",
                "S_TREE",
                [sp_c2.span_id],
                "Aurora nebula starlight SIBLING_BRANCH_02.",
                after=["B_P"],
            ),
        ]
    )

    store = TrueSpanStore()
    store.ingest_window(spans, cbs, compile_profile="work")
    ro = TrueSpanReadout(store, enc, compile_profile="work")

    def _bi_of(needle: str) -> int:
        return next(i for i, b in enumerate(store.blocks) if needle in b.text)

    bi_root = _bi_of("phase one")
    bi_mid = _bi_of("cabling")
    bi_hit = _bi_of("INV-5500")
    bi_cont = _bi_of("sync verification")
    bi_spoil = _bi_of("Orchard apple")
    bi_p = _bi_of("mount setup")
    bi_c1 = _bi_of("TARGET_FRAME_01")
    bi_c2 = _bi_of("SIBLING_BRANCH_02")

    # Seed ONLY bi_hit directly to test pure D3 cross-session closure (2-hop after + continued_by)
    d2_cs = retrieve_d2_seeds(ro, "solar inverter battery INV-5500 grid cutout")
    d2_hit_only = type(d2_cs)(
        **{**d2_cs.__dict__, "base_seed_bis": (bi_hit,), "standing_woken_bis": ()}
    )
    out_cs = expand_and_deref_d3(store, ro, d2_hit_only, enable_hot_tail=False)
    assert bi_hit in out_cs["sb_indices"]
    assert bi_mid in out_cs["sb_indices"]
    assert bi_root in out_cs["sb_indices"]
    assert bi_cont in out_cs["sb_indices"]
    assert bi_spoil not in out_cs["sb_indices"]
    # raw_of_sb="hits": walked after/continued_by neighbors stay context_only (not raw_deref)
    assert bi_hit in out_cs["raw_deref_sb_indices"]
    for nb in (bi_mid, bi_root, bi_cont):
        assert nb not in out_cs["raw_deref_sb_indices"]

    # Seed ONLY bi_c1 -> climbs to bi_p ("up"), STRICTLY ZERO backflow into sibling bi_c2!
    d2_tree = retrieve_d2_seeds(ro, "aurora nebula starlight telescope")
    d2_c1_only = type(d2_tree)(
        **{**d2_tree.__dict__, "base_seed_bis": (bi_c1,), "standing_woken_bis": ()}
    )
    out_tree = expand_and_deref_d3(store, ro, d2_c1_only, enable_hot_tail=False)
    assert bi_c1 in out_tree["sb_indices"]
    assert bi_p in out_tree["sb_indices"]
    assert bi_c2 not in out_tree["sb_indices"]


def test_unconditional_updates_and_contradicts_closure_even_with_negative_z() -> None:
    enc = _axis_enc()
    spans, cbs, m = _bg_blocks(28)
    sp_old = _mk_span(m, "Original archive retention was 14 days on tape.", sess="S_U1")
    sp_new = _mk_span(
        m + 1, "Replaced retention with 90 days cloud vault RETAIN-90X.", sess="S_U2"
    )
    sp_cf = _mk_span(
        m + 2, "Audit warning: vault bucket clock mismatch found.", sess="S_U3"
    )
    spans.extend([sp_old, sp_new, sp_cf])
    cbs.extend(
        [
            CompiledSB("B_OLD", "S_U1", [sp_old.span_id], "Original retention 14 days tape."),
            CompiledSB(
                "B_NEW",
                "S_U2",
                [sp_new.span_id],
                "Retention updated to 90 days cloud vault RETAIN-90X.",
                updates=["B_OLD"],
            ),
            CompiledSB(
                "B_CF",
                "S_U3",
                [sp_cf.span_id],
                "Audit warning on vault bucket clock mismatch.",
                contradicts=["B_NEW"],
            ),
        ]
    )
    store = TrueSpanStore()
    store.ingest_window(spans, cbs, compile_profile="work")
    ro = TrueSpanReadout(store, enc, compile_profile="work")
    bi_old = next(i for i, b in enumerate(store.blocks) if "14 days" in b.text)
    bi_new = next(i for i, b in enumerate(store.blocks) if "RETAIN-90X" in b.text)
    bi_cf = next(i for i, b in enumerate(store.blocks) if "clock mismatch" in b.text)

    # Force negative z_scores on bi_old and bi_cf to prove zero Z-gating on strong edges
    d2 = retrieve_d2_seeds(ro, "What is RETAIN-90X vault retention?")
    z_forced = d2.z_scores.copy()
    z_forced[bi_old] = -3.0
    z_forced[bi_cf] = -3.0
    d2_forced = type(d2)(
        **{
            **d2.__dict__,
            "z_scores": z_forced,
            "base_seed_bis": (bi_new,),
            "standing_woken_bis": (),
        }
    )
    out = expand_and_deref_d3(store, ro, d2_forced, enable_hot_tail=False)
    assert {bi_old, bi_new, bi_cf}.issubset(set(out["sb_indices"]))
    assert {bi_old, bi_new, bi_cf}.issubset(set(out["raw_deref_sb_indices"]))
    out_text = "\n".join(store.spans[si].full_text for si in out["span_indices"])
    assert "14 days" in out_text and "90 days" in out_text and "clock mismatch" in out_text


def test_wakeup_historical_candidates_beyond_6_spans_human_primary_and_rare_lexical_slots() -> None:
    enc = _axis_enc()
    rt = DynamicSessionRuntime(enc, domain="chat", compile_profile="companion", wakeup_top_k=6)

    hist_spans, hist_cbs, m = _bg_blocks(25)
    sp_rare = _mk_span(m, "Sketched ZIRCON_BRIDGE_77 arch notes for review.", sess="S_HIST_RARE")
    sp_late = _mk_span(
        m + 1, "Archived LATE_WINDOW_SPAN_88 logistics spec sheet.", sess="S_HIST_LATE"
    )
    sp_asst_u = _mk_span(
        m + 2,
        "Checked office inventory audit and shelf labeling status (ref BG_028).",
        sess="S_HIST_ASST",
    )
    sp_asst_a = _mk_span(
        m + 3,
        "Assistant tangent about ASST_ONLY_WAKEUP_99 trivia.",
        sess="S_HIST_ASST",
        role="assistant",
    )
    hist_spans.extend([sp_rare, sp_late, sp_asst_u, sp_asst_a])
    hist_cbs.extend(
        [
            CompiledSB("B_RARE", "S_HIST_RARE", [sp_rare.span_id], "Sketched arch notes."),
            CompiledSB("B_LATE", "S_HIST_LATE", [sp_late.span_id], "Archived logistics spec."),
            CompiledSB(
                "B_ASST",
                "S_HIST_ASST",
                [sp_asst_u.span_id, sp_asst_a.span_id],
                "Checked office inventory audit and shelf labeling status (ref BG_028).",
            ),
        ]
    )
    rt.store.ingest_window(hist_spans, hist_cbs, compile_profile="companion")
    gid_rare = next(b.global_id for b in rt.store.blocks if b.session_id == "S_HIST_RARE")
    gid_late = next(b.global_id for b in rt.store.blocks if b.session_id == "S_HIST_LATE")
    gid_asst = next(b.global_id for b in rt.store.blocks if b.session_id == "S_HIST_ASST")

    # 9-user-span window where spans 1..6 are filler and spans 7..9 carry rare tokens
    win_spans: list[Span] = []
    for k in range(1, 7):
        win_spans.append(
            _mk_span(
                m + 10 + k,
                f"Marathon training session {k} tempo running shoes update.",
                sess="S_NEW",
            )
        )
    win_spans.append(
        _mk_span(m + 17, "Wait, let us revisit ZIRCON_BRIDGE_77 from last quarter.", sess="S_NEW")
    )
    win_spans.append(
        _mk_span(m + 18, "Also pull up LATE_WINDOW_SPAN_88 for cross-checking.", sess="S_NEW")
    )
    win_spans.append(
        _mk_span(m + 19, "Mentioning opaque marker ASST_ONLY_WAKEUP_99 briefly.", sess="S_NEW")
    )

    _, woken_ids = rt.wakeup_historical_candidates(win_spans, exclude_ids=set())
    assert gid_rare in woken_ids
    assert gid_late in woken_ids
    assert gid_asst not in woken_ids
