"""P3 (Route 3A) unit tests: zero-regex macro routing, zero passive D5/D6/Stretch load,
outside-pool[:16] multi-event cond_b recovery, and distribution-driven broad-session
chronological `context_only=True` timeline skeleton."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

from mr_mem_aml.truespan.context_renderer import render_evidence_for_llm
from mr_mem_aml.truespan.contract import CompiledSB
from mr_mem_aml.truespan.engine import TrueSpanReadout
from mr_mem_aml.truespan.retrieval import D2ScoringParams, retrieve_d2_seeds
from mr_mem_aml.truespan.segmenter import Span
from mr_mem_aml.truespan.service import TrueSpanV41Service
from mr_mem_aml.truespan.storage_sqlite import SQLiteTrueSpanRepository
from mr_mem_aml.truespan.store import TrueSpanStore

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
TRUESPAN_ROOT = SRC_ROOT / "mr_mem_aml" / "truespan"


def _mk_span(
    msg_idx: int,
    text: str,
    *,
    sess: str,
    ts: str,
    role: str = "user",
) -> Span:
    return Span(
        span_id=f"M{msg_idx}.1",
        msg_id=f"M{msg_idx}",
        msg_idx=msg_idx,
        part_idx=1,
        session_id=sess,
        role=role,
        speaker="User" if role == "user" else "Assistant",
        timestamp=ts,
        kind="sentence",
        full_text=text,
        time_given=bool(ts),
    )


def test_macro_overview_regex_deleted_and_zero_new_tables() -> None:
    """`MACRO_OVERVIEW_QUERY_RE` must not exist anywhere in `src/`, and table count stays 18."""
    for py_f in sorted(SRC_ROOT.rglob("*.py")):
        if "_vendor" in py_f.parts:
            continue
        content = py_f.read_text(encoding="utf-8")
        assert "MACRO_OVERVIEW_QUERY_RE" not in content, f"Found deleted regex in {py_f}"

    sidecar_txt = (TRUESPAN_ROOT / "sidecar_coordinator.py").read_text(encoding="utf-8")
    assert "re.compile(" not in sidecar_txt

    table_cnt = sum(
        len(re.findall(r"\bCREATE\s+TABLE\b", f.read_text(encoding="utf-8"), re.I))
        for f in TRUESPAN_ROOT.glob("*.py")
    )
    assert table_cnt == 18


def test_passive_search_loads_zero_d5_d6_sidecars_even_on_broad_timeline_query() -> None:
    """Default passive `svc.search()` loads 0 D5/D6 sidecars including `stretch`."""
    probe = """
import sys, tempfile
from pathlib import Path
import mr_mem_aml.truespan.service as svc_mod
from mr_mem_aml.truespan.contract import CompiledSB
from mr_mem_aml.truespan.runtime_modes import local_ngram_encode
from mr_mem_aml.truespan.segmenter import Span
from mr_mem_aml.truespan.storage_sqlite import SQLiteTrueSpanRepository
from mr_mem_aml.truespan.store import TrueSpanStore

forbidden = {
    "mr_mem_aml.truespan.stretch",
    "mr_mem_aml.truespan.sidecar_coordinator",
    "mr_mem_aml.truespan.project_tree",
    "mr_mem_aml.truespan.inspiration_trigger",
    "mr_mem_aml.truespan.sleep_protocol",
    "mr_mem_aml.truespan.bitemporal_a4r",
}

with tempfile.TemporaryDirectory() as td:
    db = Path(td) / "passive_p3.sqlite"
    store = TrueSpanStore()
    spans, cbs = [], []
    for i in range(1, 10):
        sess = f"S{(i - 1) // 3 + 1}"
        ts = f"2026-10-0{(i - 1) // 3 + 1}T0{i}:00:00Z"
        txt = f"Telemetry milestone {i} for Atlas pipeline across cluster node {i}."
        spans.append(Span(
            span_id=f"M{i}.1", msg_id=f"M{i}", msg_idx=i, part_idx=1,
            session_id=sess, role="user", speaker="User", timestamp=ts,
            kind="sentence", full_text=txt,
        ))
        cbs.append(CompiledSB(id=f"B{i}", session_id=sess, spans=[f"M{i}.1"], text=txt))
    store.ingest_window(spans, cbs, compile_profile="work")
    SQLiteTrueSpanRepository(db, encoder_id="ngram-256").save_store(
        store, encode_fn=lambda xs: local_ngram_encode(xs, dim=256)
    )
    svc = svc_mod.TrueSpanV41Service(
        sqlite_path=db, compile_profile="work",
        encode_fn=lambda xs: local_ngram_encode(xs, dim=256),
        encoder_id="ngram-256", vector_dim=256,
    )
    try:
        res = svc.search({"user_id": "u1", "query": "Atlas pipeline cluster milestones"})
        assert "macro_overview" not in res
        assert svc._sidecar is None
        assert len(res["summaries"]) >= 1
    finally:
        svc.close()

loaded = sorted(m for m in sys.modules if m in forbidden)
assert not loaded, f"Forbidden passive sidecars loaded: {loaded}"
print("PASSIVE_OK")
"""
    env = dict(os.environ)
    src_str = str(SRC_ROOT)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_str}{os.pathsep}{existing_pp}" if existing_pp else src_str
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"Probe failed: {proc.stdout}\n{proc.stderr}"
    assert "PASSIVE_OK" in proc.stdout


def test_multi_event_cond_b_recovers_all_5_entities_beyond_pool16() -> None:
    """A query referencing 5 distinct entities across 5 sessions recovers ALL 5 events even
    when events #4 and #5 rank far beyond `pool[:16]` in dense similarity."""
    store = TrueSpanStore()
    spans: list[Span] = []
    cbs: list[CompiledSB] = []

    # 5 target events in 5 distinct sessions + 28 background filler SBs (33 total active SBs).
    targets = [
        ("S1", "2026-05-01T10:00:00Z", "Deployed Zephyr router firmware on edge cluster."),
        ("S2", "2026-05-02T10:00:00Z", "Benchmarked Quartz storage engine throughput."),
        ("S3", "2026-05-03T10:00:00Z", "Audited Cobalt authentication token rotation."),
        ("S4", "2026-05-04T10:00:00Z", "Migrated Amber telemetry pipeline to parquet."),
        ("S5", "2026-05-05T10:00:00Z", "Validated Obsidian failover switch under load."),
    ]
    msg_idx = 1
    target_gids: list[str] = []
    for sess, ts, txt in targets:
        spans.append(_mk_span(msg_idx, txt, sess=sess, ts=ts))
        gid = f"B{msg_idx}"
        cbs.append(CompiledSB(id=gid, session_id=sess, spans=[f"M{msg_idx}.1"], text=txt))
        target_gids.append(f"N{msg_idx}")
        msg_idx += 1

    for k in range(28):
        sess = f"S{(k % 5) + 1}"
        ts = f"2026-05-0{(k % 5) + 1}T12:{k:02d}:00Z"
        txt = f"Routine sprint status note {k} reviewing general backlog maintenance tasks."
        spans.append(_mk_span(msg_idx, txt, sess=sess, ts=ts))
        cbs.append(CompiledSB(id=f"B{msg_idx}", session_id=sess, spans=[f"M{msg_idx}.1"], text=txt))
        msg_idx += 1

    store.ingest_window(spans, cbs, compile_profile="work")

    # Controlled 8D encoder:
    # - Query aligns strongly with dim 0 (Zephyr, Quartz, Cobalt + 20 filler notes)
    # - Amber (#4) and Obsidian (#5) sit on near-orthogonal dims so they rank BEYOND top-16!
    def _skewed_enc(texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), 8), dtype=np.float32)
        for i, raw in enumerate(texts):
            low = raw.lower()
            if "zephyr" in low and "obsidian" in low:
                # Multi-event query vector dominated by dim 0
                v = np.array([0.98, 0.08, 0.08, 0.05, 0.05, 0.0, 0.0, 0.0], dtype=np.float32)
            elif "zephyr" in low:
                v = np.array([0.96, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
            elif "quartz" in low:
                v = np.array([0.94, 0.0, 0.30, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
            elif "cobalt" in low:
                v = np.array([0.92, 0.0, 0.0, 0.35, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
            elif "amber" in low:
                # Near-median cosine -> ranks well outside pool[:16]!
                v = np.array([0.18, 0.0, 0.0, 0.0, 0.98, 0.0, 0.0, 0.0], dtype=np.float32)
            elif "obsidian" in low:
                # Near-median cosine -> ranks well outside pool[:16]!
                v = np.array([0.16, 0.0, 0.0, 0.0, 0.0, 0.98, 0.0, 0.0], dtype=np.float32)
            else:
                # 28 fillers get moderately high dim-0 alignment so they crowd pool[:16]
                v = np.array([0.78, 0.0, 0.0, 0.0, 0.0, 0.0, 0.45, 0.42], dtype=np.float32)
            out[i] = v / (float(np.linalg.norm(v)) + 1e-12)
        return out

    ro = TrueSpanReadout(store, _skewed_enc, compile_profile="work")
    query = "Zephyr Quartz Cobalt Amber Obsidian"
    d2 = retrieve_d2_seeds(ro, query, params=D2ScoringParams(z_sig=3.80))

    # Confirm Amber (bi=3) and Obsidian (bi=4) truly ranked beyond pool[:16] by raw cosine!
    cos_order = list(np.argsort(-d2.raw_cos_sb))
    assert cos_order.index(3) >= 16
    assert cos_order.index(4) >= 16

    # Outside-pool cond_b MUST recover ALL 5 target events across all 5 sessions!
    admitted_gids = {store.blocks[bi].global_id for bi in d2.base_seed_bis}
    for gid in target_gids:
        assert gid in admitted_gids, f"Missed multi-event target {gid}; admitted={admitted_gids}"


def test_broad_multi_session_skeleton_context_only_and_zero_noise_on_point_query(
    tmp_path: Path,
) -> None:
    """Flat multi-session relevance distribution (0 regex keywords!) adds compact chronological
    `context_only=True` stems across sessions without dumping non-anchor raw spans, while a sharp
    point query adds 0 skeleton noise."""
    store = TrueSpanStore()
    spans: list[Span] = []
    cbs: list[CompiledSB] = []

    # 4 sessions x 8 SBs = 32 active SBs:
    # - S1..S4 each have 4 Aurora milestones (S1.1 is anchor-tier; remaining milestones sit in the
    #   0.58..0.68 * top1 band so `cond_a` (0.72) only picks the anchor while the broad-session
    #   skeleton adds S2..S4 + remaining S1 milestones as `context_only=True`).
    # - Plus 4 unrelated background SBs per session (S2 holds a sharp unique PgBouncer fact).
    msg_idx = 1
    for s_idx in range(1, 5):
        sess = f"S{s_idx}"
        day = f"2026-06-0{s_idx}"
        for k in range(1, 5):
            txt = f"Session {s_idx} milestone {k} advancing the Aurora distributed system."
            raw = f"RAW_S{s_idx}_M{k}: Verbatim transcript for Aurora milestone {s_idx}.{k}."
            spans.append(_mk_span(msg_idx, raw, sess=sess, ts=f"{day}T0{k}:00:00Z"))
            cbs.append(
                CompiledSB(id=f"B{msg_idx}", session_id=sess, spans=[f"M{msg_idx}.1"], text=txt)
            )
            msg_idx += 1
        for k in range(5, 9):
            if s_idx == 2 and k == 6:
                txt = "Configured PgBouncer pool port 6432 with transaction pooling."
                raw = "RAW_SHARP: Configured PgBouncer pool port 6432 with transaction pooling."
            else:
                txt = f"Session {s_idx} routine cafeteria lunch schedule note {k}."
                raw = f"RAW_BG_S{s_idx}_{k}: Routine lunch logistics note {k}."
            spans.append(_mk_span(msg_idx, raw, sess=sess, ts=f"{day}T1{k}:00:00Z"))
            cbs.append(
                CompiledSB(id=f"B{msg_idx}", session_id=sess, spans=[f"M{msg_idx}.1"], text=txt)
            )
            msg_idx += 1

    store.ingest_window(spans, cbs, compile_profile="work")

    def _geom_enc(texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), 8), dtype=np.float32)
        for i, raw in enumerate(texts):
            low = raw.lower()
            if "pgbouncer" in low or "6432" in low:
                v = np.array([0.05, 0.99, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
            elif "aurora" in low:
                m_s = re.search(r"session\s+(\d)\s+milestone\s+(\d)", low)
                if m_s:
                    si_n, ki_n = int(m_s.group(1)), int(m_s.group(2))
                    if si_n == 1 and ki_n == 1:
                        # Top anchor (cos ~ 0.96 -> rel ~ 0.88)
                        v = np.array([0.96, 0.0, 0.15, 0.15, 0.18, 0.0, 0.0, 0.0], dtype=np.float32)
                    else:
                        # Broad moderate-relevance band across all 4 sessions (cos ~ 0.62..0.67,
                        # rel ~ 0.54..0.59 -> ~0.62..0.67 * top1: below cond_a 0.72, above 0.55!)
                        base = 0.67 - 0.01 * si_n - 0.01 * ki_n
                        v = np.array(
                            [base, 0.0, 0.15 * si_n, 0.15 * ki_n, 0.55, 0.0, 0.0, 0.0],
                            dtype=np.float32,
                        )
                else:
                    # Broad query containing ZERO regex words!
                    v = np.array([0.98, 0.0, 0.10, 0.10, 0.12, 0.0, 0.0, 0.0], dtype=np.float32)
            elif "helicopter" in low:
                # Orthogonal OOD query vector (zero alignment with store topics)
                v = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
            else:
                # Background notes spread slightly across dims 5-6 so corpus null MAD > 0
                h = (sum(ord(c) for c in low) % 7) * 0.03
                v = np.array([0.08 + h, 0.0, 0.0, 0.0, 0.0, 0.65, 0.75 - h, 0.0], dtype=np.float32)
            out[i] = v / (float(np.linalg.norm(v)) + 1e-12)
        return out

    db_path = tmp_path / "broad_vs_point.sqlite"
    SQLiteTrueSpanRepository(db_path, encoder_id="geom-8").save_store(store, encode_fn=_geom_enc)
    svc = TrueSpanV41Service(
        sqlite_path=db_path,
        compile_profile="work",
        encode_fn=_geom_enc,
        encoder_id="geom-8",
        vector_dim=8,
        decision_filter=None,
    )
    try:
        # 1. Broad cross-session query with ZERO regex keywords ("Aurora distributed system")
        res_broad = svc.search({"user_id": "u1", "query": "Aurora distributed system"})
        assert res_broad["abstained"] is False
        assert "macro_overview" not in res_broad  # Passive search stays pure core D2/D3/D4!
        assert svc._sidecar is None

        broad_sessions = {s["session_id"] for s in res_broad["summaries"]}
        assert broad_sessions == {"S1", "S2", "S3", "S4"}
        ctx_only_sbs = [s for s in res_broad["summaries"] if s["context_only"]]
        assert len(ctx_only_sbs) >= 3
        # Non-anchor skeleton SBs MUST NOT dump raw spans!
        deref_span_ids = {sp["span_id"] for sp in res_broad["spans"]}
        for csb in ctx_only_sbs:
            assert csb["raw_deref"] is False
            for sid in csb["spans"]:
                assert sid not in deref_span_ids
        # Rendered natively inside D4 [HISTORY] in chronological order
        rc_broad = res_broad["rendered_context"]
        assert "[HISTORY]" in rc_broad
        assert rc_broad.index("2026-06-01") < rc_broad.index("2026-06-04")

        # 2. Sharp point query on the SAME multi-session store -> 0 skeleton noise!
        res_point = svc.search({"user_id": "u1", "query": "PgBouncer 6432"})
        assert res_point["abstained"] is False
        assert len(res_point["summaries"]) == 1
        assert res_point["summaries"][0]["raw_deref"] is True
        assert "6432" in res_point["rendered_context"]
        assert all(not s["context_only"] for s in res_point["summaries"])

        # 3. Genuine OOD query with old regex keywords + overview_mode="auto" + decision_filter=None
        #    MUST abstain cleanly and NEVER produce macro_overview!
        res_ood = svc.search(
            {
                "user_id": "u1",
                "query": "Summarize chronological order of helicopter pilot lessons",
                "overview_mode": "auto",
            }
        )
        assert res_ood["abstained"] is True
        assert "macro_overview" not in res_ood
        assert res_ood["summaries"] == []
    finally:
        svc.close()


def test_d4_same_day_context_only_and_raw_deref_strict_chronological_order() -> None:
    """In D4 `[HISTORY]`, an earlier same-day `context_only=True` SB (`M2.1`) must sort strictly
    BEFORE a later same-day `raw_deref=True` SB (`M20.1`)."""
    payload = {
        "abstained": False,
        "summaries": [
            {
                "global_id": "N20",
                "session_id": "S1",
                "timestamp": "2026-07-01T00:00:00Z",
                "text": "Later milestone twenty.",
                "spans": ["M20.1"],
                "raw_deref": True,
                "context_only": False,
                "z_score": 5.0,
            },
            {
                "global_id": "N2",
                "session_id": "S1",
                "timestamp": "2026-07-01T00:00:00Z",
                "text": "Earlier milestone two.",
                "spans": ["M2.1"],
                "raw_deref": False,
                "context_only": True,
                "z_score": 1.2,
            },
        ],
        "spans": [
            {
                "span_id": "M20.1",
                "msg_idx": 20,
                "part_idx": 1,
                "session_id": "S1",
                "role": "user",
                "speaker": "User",
                "timestamp": "2026-07-01T00:00:00Z",
                "time_given": True,
                "full_text": "Verbatim text for milestone twenty.",
            }
        ],
    }
    rendered = render_evidence_for_llm(payload)
    assert rendered.text.index("(N2) Earlier milestone two.") < rendered.text.index(
        "(N20) Later milestone twenty."
    )
    assert "Verbatim text for milestone twenty." in rendered.text
