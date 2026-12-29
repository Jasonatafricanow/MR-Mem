"""Unit tests for Lane A: T1.1 cond_a tightening, T1.4 multi-session trigger, T2.2a dead regex."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from mr_mem_aml.truespan import engine, retrieval
from mr_mem_aml.truespan.contract import CompiledSB
from mr_mem_aml.truespan.engine import TrueSpanReadout
from mr_mem_aml.truespan.retrieval import D2ScoringParams, retrieve_d2_seeds
from mr_mem_aml.truespan.segmenter import Span
from mr_mem_aml.truespan.store import TrueSpanStore

TRUESPAN_ROOT = Path(retrieval.__file__).resolve().parent


def _mk_span(msg_idx: int, text: str, *, sess: str, ts: str) -> Span:
    return Span(
        span_id=f"M{msg_idx}.1",
        msg_id=f"M{msg_idx}",
        msg_idx=msg_idx,
        part_idx=1,
        session_id=sess,
        role="user",
        speaker="User",
        timestamp=ts,
        kind="sentence",
        full_text=text,
        time_given=bool(ts),
    )


def test_mature_high_bg_cosine_store_blocks_top12_dump_while_keeping_indirect_matches() -> None:
    """Mature store (`bg_med ~ 0.60`) evaluates `cond_a` on background-centered `eff_rel`,
    blocking single-topic background Top-12 dumps while still admitting genuine indirect
    semantic matches (both relative-cliff and sharp-spike secondary matches)."""
    store = TrueSpanStore()
    spans: list[Span] = []
    cbs: list[CompiledSB] = []

    docs = [
        ("N1", "Configured primary telemetry ring buffer with zero-copy mmap."),
        ("N2", "Archived diagnostic capture pipeline avoids extra heap allocation."),
        ("N3", "Secondary observability collector flushes batched ring snapshots."),
    ]
    for idx in range(4, 29):
        docs.append(
            (f"N{idx}", f"Routine weekly sprint note {idx} discussing shared backend backlog.")
        )

    for m_idx, (_, txt) in enumerate(docs, start=1):
        spans.append(_mk_span(m_idx, txt, sess="S1", ts=f"2026-08-01T10:{m_idx:02d}:00Z"))
        cbs.append(CompiledSB(id=f"B{m_idx}", session_id="S1", spans=[f"M{m_idx}.1"], text=txt))
    store.ingest_window(spans, cbs, compile_profile="work")

    # Anisotropic 8D encoder simulating BGE single-topic cone (`bg_med ~ 0.60`):
    # - Dim 0 is the shared corpus-cone axis (all docs + query align ~0.60 on it).
    # - Dim 1 is the true target semantic axis.
    # - Mediocre background SBs sit at cos ~ 0.60..0.67 (which WOULD clear `0.72 * 0.88 = 0.634`
    #   under raw-cosine cond_a, dumping the whole Top-12 pool!).
    def _anisotropic_enc(texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), 8), dtype=np.float32)
        for i, raw in enumerate(texts):
            low = raw.lower()
            if "ring buffer" in low and "mmap" in low:
                # Primary anchor N1 (cos ~ 0.89 vs query -> eff_rel ~ 0.28)
                v = np.array([0.78, 0.62, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
            elif "zero-copy" in low or "memory-mapped" in low:
                # Query vector (shares cone dim 0 + target dim 1)
                v = np.array([0.78, 0.62, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
            elif "extra heap allocation" in low:
                # Genuine indirect semantic match N2 (zero lexical overlap, cos ~ 0.83)
                v = np.array([0.78, 0.44, 0.44, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
            elif "batched ring snapshots" in low:
                # Genuine secondary semantic match N3 under sharp top1 spike (cos ~ 0.76, z >= 2.0)
                v = np.array([0.78, 0.30, 0.0, 0.55, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
            else:
                # 25 single-topic background notes: raw cos ~ 0.60..0.67 against query!
                h = (sum(ord(c) for c in low) % 7) * 0.012
                v = np.array(
                    [0.78, 0.02 + h, 0.0, 0.0, 0.40, 0.42 - h, 0.20, 0.0],
                    dtype=np.float32,
                )
            out[i] = v / (float(np.linalg.norm(v)) + 1e-12)
        return out

    ro = TrueSpanReadout(store, _anisotropic_enc, compile_profile="work")
    d2 = retrieve_d2_seeds(
        ro,
        "How does the memory-mapped ring buffer pipeline work?",
        params=D2ScoringParams(z_sig=3.80),
    )

    assert d2.bg_med_sb_cos >= 0.58
    admitted_gids = {store.blocks[bi].global_id for bi in d2.base_seed_bis}
    assert "N1" in admitted_gids
    assert "N2" in admitted_gids
    assert "N3" in admitted_gids
    # Must NOT dump the 12-item pool of mediocre background notes!
    assert len(admitted_gids) <= 4


def test_tiny_store_falls_back_to_raw_cosine_cond_a() -> None:
    """When `n_active_sbs < 4` (`not use_bg_med`), `cond_a` retains raw-cosine admission."""
    store = TrueSpanStore()
    spans = [
        _mk_span(1, "Primary cache TTL is 300 seconds.", sess="S1", ts="2026-08-01T10:00:00Z"),
        _mk_span(
            2,
            "Secondary invalidation uses pubsub broadcast.",
            sess="S1",
            ts="2026-08-01T10:01:00Z",
        ),
        _mk_span(
            3,
            "Office plant watering schedule is Tuesdays.",
            sess="S1",
            ts="2026-08-01T10:02:00Z",
        ),
    ]
    cbs = [
        CompiledSB(id="B1", session_id="S1", spans=["M1.1"], text=spans[0].full_text),
        CompiledSB(id="B2", session_id="S1", spans=["M2.1"], text=spans[1].full_text),
        CompiledSB(id="B3", session_id="S1", spans=["M3.1"], text=spans[2].full_text),
    ]
    store.ingest_window(spans, cbs, compile_profile="work")

    def _tiny_enc(texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), 4), dtype=np.float32)
        for i, raw in enumerate(texts):
            low = raw.lower()
            if "cache" in low or "ttl" in low:
                v = np.array([0.98, 0.20, 0.0, 0.0], dtype=np.float32)
            elif "invalidation" in low or "pubsub" in low:
                v = np.array([0.80, 0.60, 0.0, 0.0], dtype=np.float32)
            else:
                v = np.array([0.05, 0.0, 0.99, 0.10], dtype=np.float32)
            out[i] = v / (float(np.linalg.norm(v)) + 1e-12)
        return out

    ro = TrueSpanReadout(store, _tiny_enc, compile_profile="work")
    d2 = retrieve_d2_seeds(
        ro, "How is cache expiration handled?", params=D2ScoringParams(z_sig=3.80)
    )
    admitted_gids = {store.blocks[bi].global_id for bi in d2.base_seed_bis}
    assert admitted_gids == {"N1", "N2"}


def test_broad_multi_session_triggers_on_explicit_multi_event_spread_with_high_top1_z() -> None:
    """Explicit multi-session anchor spread triggers `broad_multi_session` even when one named
    event has a sharp lexical spike (`top1_z >= 3.90`), while sharp single-session queries and
    single-session stores stay strictly `False`."""
    store = TrueSpanStore()
    spans: list[Span] = []
    cbs: list[CompiledSB] = []

    named_events = [
        ("S1", "2026-09-01T09:00:00Z", "Deployed Zephyr edge router firmware version 42."),
        ("S2", "2026-09-02T09:00:00Z", "Benchmarked Quartz storage cluster replication."),
        ("S3", "2026-09-03T09:00:00Z", "Rotated Cobalt signing keys across gateways."),
    ]
    msg_idx = 1
    for sess, ts, txt in named_events:
        spans.append(_mk_span(msg_idx, txt, sess=sess, ts=ts))
        cbs.append(CompiledSB(id=f"B{msg_idx}", session_id=sess, spans=[f"M{msg_idx}.1"], text=txt))
        msg_idx += 1

    for s_i in range(1, 4):
        for k in range(9):
            sess = f"S{s_i}"
            ts = f"2026-09-0{s_i}T12:{k:02d}:00Z"
            txt = f"Routine cafeteria lunch planning note {s_i}-{k}."
            spans.append(_mk_span(msg_idx, txt, sess=sess, ts=ts))
            cbs.append(
                CompiledSB(id=f"B{msg_idx}", session_id=sess, spans=[f"M{msg_idx}.1"], text=txt)
            )
            msg_idx += 1

    store.ingest_window(spans, cbs, compile_profile="work")

    def _multi_event_enc(texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), 8), dtype=np.float32)
        for i, raw in enumerate(texts):
            low = raw.lower()
            if "zephyr" in low and "quartz" in low and "cobalt" in low:
                # Multi-event ordering query aligned with Zephyr (sharp spike) + Quartz/Cobalt
                v = np.array([0.85, 0.36, 0.36, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
            elif "zephyr" in low:
                v = np.array([0.97, 0.15, 0.15, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
            elif "quartz" in low:
                v = np.array([0.52, 0.85, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
            elif "cobalt" in low:
                v = np.array([0.52, 0.0, 0.85, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
            else:
                h = (sum(ord(c) for c in low) % 7) * 0.02
                v = np.array([0.08 + h, 0.0, 0.0, 0.0, 0.65, 0.74 - h, 0.0, 0.0], dtype=np.float32)
            out[i] = v / (float(np.linalg.norm(v)) + 1e-12)
        return out

    ro = TrueSpanReadout(store, _multi_event_enc, compile_profile="work")

    # 1. Explicit 3-session multi-event query with high top1_z >= 3.90 -> broad_multi_session=True!
    d2_multi = retrieve_d2_seeds(
        ro,
        "Zephyr Quartz Cobalt",
        params=D2ScoringParams(z_sig=3.80),
    )
    top1_z_multi = float(np.max(d2_multi.z_scores))
    admitted_sessions = {store.blocks[bi].session_id for bi in d2_multi.base_seed_bis}
    assert top1_z_multi >= 3.90
    assert admitted_sessions == {"S1", "S2", "S3"}
    assert d2_multi.broad_multi_session is True

    # 2. Sharp single-session point query on the SAME 3-session store -> broad_multi_session=False!
    d2_single = retrieve_d2_seeds(
        ro,
        "Zephyr firmware version 42",
        params=D2ScoringParams(z_sig=3.80),
    )
    assert d2_single.broad_multi_session is False

    # 3. Single-session store (`active_session_count < 3`) stays strictly False even on flat query!
    single_store = TrueSpanStore()
    s_spans = [
        _mk_span(
            i,
            f"Single session topic note {i} about distributed telemetry.",
            sess="S1",
            ts=f"2026-09-01T10:{i:02d}:00Z",
        )
        for i in range(1, 13)
    ]
    s_cbs = [
        CompiledSB(id=f"B{i}", session_id="S1", spans=[f"M{i}.1"], text=s_spans[i - 1].full_text)
        for i in range(1, 13)
    ]
    single_store.ingest_window(s_spans, s_cbs, compile_profile="work")
    ro_single = TrueSpanReadout(single_store, _multi_event_enc, compile_profile="work")
    d2_one_sess = retrieve_d2_seeds(
        ro_single, "distributed telemetry notes", params=D2ScoringParams(z_sig=3.80)
    )
    assert d2_one_sess.active_session_count == 1
    assert d2_one_sess.broad_multi_session is False


def test_scale_free_cond_a_rescues_high_bg_matches_and_rejects_low_ratio_chatter() -> None:
    """Scale-free `cond_a` (`eff_rel >= 0.55 * max_rel` OR `z >= 1.50 & eff_rel >= 0.22 * max_rel`
    with `eff_rel >= 0.04`) admits genuine secondary anchors even on compressed high-`bg_med`
    stores (`top1_rel ~ 0.12`) and mid-`top1_z` (`< 4.0`) queries, while still rejecting
    near-background chatter (`eff_rel < 0.04` or `rel_r < 0.22`)."""
    store = TrueSpanStore()
    spans: list[Span] = []
    cbs: list[CompiledSB] = []

    docs = [
        ("N1", "Primary solar microgrid inverter target calibrated to 65 percent baseline."),
        ("N2", "Follow-up microgrid calibration update raised efficiency target to 78 percent."),
        ("N3", "Routine warehouse shipping manifest unrelated to microgrid calibration."),
    ]
    for idx in range(4, 29):
        docs.append(
            (f"N{idx}", f"General daily operations log {idx} covering office scheduling.")
        )

    for m_idx, (_, txt) in enumerate(docs, start=1):
        spans.append(_mk_span(m_idx, txt, sess="S1", ts=f"2026-08-02T10:{m_idx:02d}:00Z"))
        cbs.append(CompiledSB(id=f"B{m_idx}", session_id="S1", spans=[f"M{m_idx}.1"], text=txt))
    store.ingest_window(spans, cbs, compile_profile="companion")

    # High-bg_med (~0.69) compressed cone simulating real BGE single-topic stores:
    # - top1_rel ~ 0.14 (so an old hardcoded 0.10 floor would kill secondary matches!).
    # - N2 sits at eff_rel ~ 0.075 (rel_r ~ 0.54, z >= 2.0) -> MUST be admitted!
    # - N3 sits at eff_rel ~ 0.025 (rel_r ~ 0.18, even if slight overlap) -> MUST be rejected!
    def _compressed_cone_enc(texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), 8), dtype=np.float32)
        for i, raw in enumerate(texts):
            low = raw.lower()
            if "latest microgrid efficiency" in low:
                v = np.array([0.83, 0.55, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
            elif "65 percent baseline" in low:
                # Primary match: cos ~ 0.85 -> eff_rel ~ 0.15
                v = np.array([0.83, 0.29, 0.47, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
            elif "78 percent" in low:
                # Genuine secondary update: cos ~ 0.77 -> eff_rel ~ 0.075 (< 0.10, z >= 2.0)
                v = np.array([0.83, 0.14, 0.0, 0.54, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
            elif "warehouse shipping manifest" in low:
                # Low-ratio chatter: cos ~ 0.72 -> eff_rel ~ 0.02 (< 0.04 & rel_r < 0.22)
                v = np.array([0.83, 0.04, 0.0, 0.0, 0.55, 0.0, 0.0, 0.0], dtype=np.float32)
            else:
                h = (sum(ord(c) for c in low) % 7) * 0.008
                v = np.array(
                    [0.83, 0.01 + h, 0.0, 0.0, 0.0, 0.40, 0.38 - h, 0.10],
                    dtype=np.float32,
                )
            out[i] = v / (float(np.linalg.norm(v)) + 1e-12)
        return out

    ro = TrueSpanReadout(store, _compressed_cone_enc, compile_profile="companion")
    d2 = retrieve_d2_seeds(
        ro,
        "What is the latest microgrid efficiency percentage?",
        params=D2ScoringParams(z_sig=3.80),
    )
    admitted_gids = {store.blocks[bi].global_id for bi in d2.base_seed_bis}
    assert d2.bg_med_sb_cos >= 0.68
    assert "N1" in admitted_gids
    assert "N2" in admitted_gids
    assert "N3" not in admitted_gids
    assert len(admitted_gids) <= 3


def test_dead_retrospective_horizon_regex_deleted() -> None:
    """`_RETROSPECTIVE_HORIZON_QUERY_RE` is removed from `retrieval.py` and `engine.py`."""
    assert not hasattr(retrieval, "_RETROSPECTIVE_HORIZON_QUERY_RE")
    assert not hasattr(engine, "_RETROSPECTIVE_HORIZON_QUERY_RE")
    assert "_RETROSPECTIVE_HORIZON_QUERY_RE" not in (TRUESPAN_ROOT / "retrieval.py").read_text(
        encoding="utf-8"
    )
    assert "_RETROSPECTIVE_HORIZON_QUERY_RE" not in (TRUESPAN_ROOT / "engine.py").read_text(
        encoding="utf-8"
    )
