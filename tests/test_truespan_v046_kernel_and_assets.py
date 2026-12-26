"""High-density unit tests for TrueSpan v0.4.6 kernel fixes, span_assets slots, and dehydration."""

from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mr_mem_aml.truespan.compiler_backends import (
    AgySubscriptionCompilerBackend,
    GeminiBatchCompilerBackend,
    StatelessAPICompilerBackend,
)
from mr_mem_aml.truespan.contract import (
    STATIC_SYSTEM_PREFIX_END,
    CompiledSB,
    build_window_prompt,
    close_orphan_assistant_evidence,
    parse_and_lock_window,
)
from mr_mem_aml.truespan.engine import (
    TrueSpanReadout,
    TrueSpanStore,
    tokenize_mixed,
)
from mr_mem_aml.truespan.runtime_modes import (
    DynamicSessionRuntime,
    local_ngram_encode,
)
from mr_mem_aml.truespan.segmenter import Span
from mr_mem_aml.truespan.service import TrueSpanV41Service, _make_online_compiler
from mr_mem_aml.truespan.storage_sqlite import SQLiteTrueSpanRepository
from mr_mem_aml.truespan.tenant_pool import TenantTrueSpanPool


def _basis_enc(dim: int = 16):
    axes = {
        "climbing": 0,
        "climb": 0,
        "bouldering": 0,
        "heights": 0,
        "gout": 1,
        "seafood": 1,
        "晚饭": 1,
        "饮食": 1,
        "cat": 2,
        "simba": 2,
        "pet": 2,
        "therapy": 3,
        "therapist": 3,
        "counseling": 3,
        "allergy": 4,
        "allergic": 4,
        "peanuts": 4,
        "postgres": 5,
        "mysql": 5,
    }

    def _enc(texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), dim), dtype=np.float32)
        for i, txt in enumerate(texts):
            low = (txt or "").lower()
            h = hashlib.sha256(low.encode("utf-8")).digest()
            v = np.array([((b / 255.0) - 0.5) * 0.06 for b in h[:dim]], dtype=np.float32)
            for kw, ax in axes.items():
                if kw in low:
                    v[ax] += 1.0
            out[i] = v / max(float(np.linalg.norm(v)), 1e-8)
        return out

    return _enc


def _mk_span(
    idx: int,
    text: str,
    *,
    sess: str = "S1",
    role: str = "user",
    ts: str = "2026-08-01T10:00:00Z",
) -> Span:
    return Span(
        span_id=f"M{idx}.1",
        msg_id=f"M{idx}",
        msg_idx=idx,
        part_idx=1,
        session_id=sess,
        role=role,
        speaker="User" if role == "user" else "Assistant",
        timestamp=ts,
        kind="prose",
        full_text=text,
        source_kind="user_authored",
    )


def test_span_assets_lifecycle_sealing_abstract_only_and_purge_orphans(tmp_path: Path) -> None:
    db_path = tmp_path / "assets.sqlite"
    svc = TrueSpanV41Service(
        sqlite_path=db_path,
        compile_profile="companion",
        encode_fn=local_ngram_encode,
        encoder_id="ngram-512",
        vector_dim=512,
        decision_filter=None,
        add_fallback_mode="deterministic",
    )
    sha_shared = "a" * 64
    sha_unique = "b" * 64
    sha_secret = "c" * 64

    # Binary payload must be rejected eagerly (zero-binary contract)
    with pytest.raises(ValueError, match="binary payload"):
        svc.add(
            {
                "user_id": "u1",
                "session_id": "s1",
                "content": "Attaching raw bytes should fail.",
                "attachments": [{"sha256": sha_unique, "data": "raw-blob"}],
            }
        )

    # 1. Ingest doc with shared + unique multimodal asset metadata
    svc.add(
        {
            "request_id": "att1",
            "user_id": "u1",
            "session_id": "s1",
            "messages": [
                {
                    "role": "user",
                    "content": "Reviewing quarterly architecture diagram and audio clip.",
                    "timestamp": "2026-08-01T10:00:00Z",
                    "attachments": [
                        {
                            "sha256": sha_shared,
                            "mime_type": "application/pdf",
                            "uri": "s3://vault/q3-arch.pdf",
                            "page_idx": 4,
                            "bbox": [0.1, 0.2, 0.8, 0.9],
                            "meta": {"doc": "arch"},
                        },
                        {
                            "sha256": sha_unique,
                            "mime_type": "audio/wav",
                            "uri": "file:///audio/note1.wav",
                            "t_start_ms": 1200,
                            "t_end_ms": 5400,
                        },
                    ],
                }
            ],
        }
    )
    # 2. Second span referencing sha_shared
    svc.add(
        {
            "request_id": "att2",
            "user_id": "u1",
            "session_id": "s2",
            "messages": [
                {
                    "role": "user",
                    "content": "Follow-up referencing the same architecture PDF diagram.",
                    "timestamp": "2026-08-02T10:00:00Z",
                    "attachments": [
                        {
                            "sha256": sha_shared,
                            "mime_type": "application/pdf",
                            "uri": "s3://vault/q3-arch.pdf",
                            "page_idx": 5,
                        }
                    ],
                }
            ],
        }
    )
    # 3. Third span with secret asset, then forgotten via explicit forgets
    svc.add(
        {
            "request_id": "att3",
            "user_id": "u1",
            "session_id": "s3",
            "messages": [
                {
                    "role": "user",
                    "content": "Private scan of my sapphire vault badge.",
                    "timestamp": "2026-08-03T10:00:00Z",
                    "attachments": [
                        {
                            "sha256": sha_secret,
                            "mime_type": "image/png",
                            "uri": "file:///private/badge.png",
                            "page_idx": 1,
                        }
                    ],
                }
            ],
        }
    )
    svc.add(
        {
            "request_id": "att4",
            "user_id": "u1",
            "session_id": "s3",
            "messages": [
                {
                    "role": "user",
                    "content": "Please forget my sapphire vault badge scan.",
                    "timestamp": "2026-08-03T10:05:00Z",
                }
            ],
            "raw_compiler_output": (
                "ANALYSIS:\nM4.1 -> B1\nJSON:\n"
                '[{"id": "B1", "text": "User requested forgetting the sapphire vault badge scan", '
                '"standing": false, "facets": [], "after": [], "updates": [], "forgets": ["N3"]}]'
            ),
        }
    )

    # Verify STRICT table & transactional sealing sync in SQLite + 5 invariants == 0
    conn = sqlite3.connect(str(db_path))
    tbl_sql = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name='span_assets';"
    ).fetchone()[0]
    assert "STRICT" in tbl_sql.upper()
    sealed_row = conn.execute(
        "SELECT is_sealed FROM span_assets WHERE sha256 = ?;", (sha_secret,)
    ).fetchone()
    assert sealed_row is not None and int(sealed_row[0]) == 1
    conn.close()
    assert sum(svc.repo.verify_integrity().values()) == 0

    # Full search surfaces unsealed asset_refs, never sealed ones
    res_full = svc.search({"user_id": "u1", "query": "architecture diagram audio clip"})
    full_shas = {a["sha256"] for a in res_full.get("asset_refs", [])}
    assert sha_shared in full_shas
    assert sha_secret not in full_shas
    assert any(a.get("uri") == "s3://vault/q3-arch.pdf" for a in res_full["asset_refs"])

    # abstract_only strictly masks uri and raw coordinates
    res_abs = svc.search(
        {"user_id": "u1", "query": "architecture diagram audio clip"},
        enforced_read_tier="abstract_only",
    )
    assert res_abs["spans"] == []
    assert res_abs.get("asset_refs")
    for ref in res_abs["asset_refs"]:
        assert set(ref.keys()) == {"sha256", "mime_type"}
        assert "uri" not in ref and "bbox_json" not in ref and "page_idx" not in ref
    for s in res_abs["summaries"]:
        for ref in s.get("asset_refs", []):
            assert set(ref.keys()) == {"sha256", "mime_type"}

    # Purge s1 -> sha_unique is orphaned; sha_shared still actively referenced in s2
    p1 = svc.purge({"user_id": "u1", "session_id": "s1"})
    assert p1["purged_span_assets"] == 2
    assert p1["orphaned_asset_sha256s"] == [sha_unique]

    # Purge s2 -> sha_shared now has zero active references
    p2 = svc.purge({"user_id": "u1", "session_id": "s2"})
    assert p2["orphaned_asset_sha256s"] == [sha_shared]
    svc.close()


def test_mcq_opt_probes_recall_and_forget_tombstone_zero_leak(tmp_path: Path) -> None:
    enc = _basis_enc(16)
    store = TrueSpanStore()
    spans: list[Span] = []
    cbs: list[CompiledSB] = []
    for i in range(1, 31):
        txt = f"Routine filler conversation turn number {i} about neutral daily chores."
        spans.append(_mk_span(i, txt, sess=f"S{i}"))
        cbs.append(CompiledSB(id=f"B{i}", session_id=f"S{i}", spans=[f"M{i}.1"], text=txt))

    # Target block 31 about climbing / heights
    climb_txt = "I love indoor bouldering and rock climbing on weekends."
    spans.append(_mk_span(31, climb_txt, sess="S31"))
    cbs.append(
        CompiledSB(
            id="B31",
            session_id="S31",
            spans=["M31.1"],
            text="User enjoys indoor bouldering and rock climbing on weekends.",
        )
    )
    # Forgotten block 32 + forget command 33 about pet cat Simba
    spans.append(_mk_span(32, "My secret pet cat Simba sleeps on the couch.", sess="S32"))
    cbs.append(
        CompiledSB(
            id="B32",
            session_id="S32",
            spans=["M32.1"],
            text="User has pet cat Simba at home.",
        )
    )
    spans.append(_mk_span(33, "Please forget my pet cat Simba completely.", sess="S32"))
    cbs.append(
        CompiledSB(
            id="B33",
            session_id="S32",
            spans=["M33.1"],
            text="User explicitly asked to forget pet cat Simba.",
            forgets=["B32"],
        )
    )
    store.ingest_window(spans, cbs, compile_profile="companion")

    ro = TrueSpanReadout(store, enc, compile_profile="companion")
    res_core = ro.retrieve_pure_mechanism("What should I do this weekend?")
    # Same query with MCQ options -> climbing block admitted without polluting z_scores
    mcq_q = (
        "What should I do this weekend?\nOptions:\n"
        "- Try indoor bouldering and climbing\n"
        "- Visit a quiet library"
    )
    res_mcq = ro.retrieve_pure_mechanism(mcq_q)
    assert 30 in res_mcq["sb_indices"]
    assert np.allclose(res_core["z_scores"], res_mcq["z_scores"])

    # Service search(options=...) triggers [FORGET] tombstone when option hits Simba
    db_path = tmp_path / "mcq.sqlite"
    repo = SQLiteTrueSpanRepository(db_path, encoder_id="basis-16")
    repo.save_store(store, encode_fn=enc)
    svc = TrueSpanV41Service(
        sqlite_path=db_path,
        compile_profile="companion",
        encode_fn=enc,
        encoder_id="basis-16",
        vector_dim=16,
        decision_filter=None,
    )
    res_svc = svc.search(
        {"user_id": "u1", "query": "Which weekend recommendation fits me best?"},
        options=[
            "Go indoor bouldering and climbing",
            "Spend time playing with pet cat Simba",
        ],
    )
    assert any("bouldering" in s["text"] for s in res_svc["summaries"])
    assert len(res_svc["forget_tombstones"]) == 1
    assert res_svc["forget_tombstones"][0]["spans"] == []
    assert all("sleeps on the couch" not in sp["full_text"] for sp in res_svc["spans"])
    svc.close()


def test_zero_overlap_bound_span_penetration() -> None:
    enc = _basis_enc(16)
    store = TrueSpanStore()
    spans: list[Span] = []
    cbs: list[CompiledSB] = []
    for i in range(1, 35):
        txt = f"Ordinary routine status note {i} with neutral boilerplate phrasing."
        spans.append(_mk_span(i, txt, sess=f"S{i}"))
        cbs.append(CompiledSB(id=f"B{i}", session_id=f"S{i}", spans=[f"M{i}.1"], text=txt))

    # Block 35: generic SB summary, bound span carries incidental peanut allergy cue
    spans.append(_mk_span(35, "Quick wrap-up note on event catering logistics.", sess="S35"))
    spans.append(
        Span(
            span_id="M35.2",
            msg_id="M35",
            msg_idx=35,
            part_idx=2,
            session_id="S35",
            role="user",
            speaker="User",
            timestamp="2026-08-05T10:00:00Z",
            kind="prose",
            full_text="By the way I have a severe allergy to peanuts.",
            source_kind="user_authored",
        )
    )
    cbs.append(
        CompiledSB(
            id="B35",
            session_id="S35",
            spans=["M35.1", "M35.2"],
            text="Wrapped up event catering logistics discussion.",
        )
    )
    store.ingest_window(spans, cbs, compile_profile="companion")

    ro = TrueSpanReadout(store, enc, compile_profile="companion")
    # Pure semantic query matching axis 4 without matching SB summary text
    res = ro.retrieve_pure_mechanism(
        "severe allergic reaction risk", z_sig=4.5, z_span_or=6.0, z_dir_or=6.0
    )
    assert 34 in res["sb_indices"]


def test_english_lightweight_stemming_and_orphan_1800c_closure() -> None:
    # 1. Morphological pairs share normalized stem tokens
    assert set(tokenize_mixed("therapy")) & set(tokenize_mixed("therapist"))
    assert set(tokenize_mixed("allergies")) & set(tokenize_mixed("allergic"))
    assert set(tokenize_mixed("climbing")) & set(tokenize_mixed("climbed"))
    assert set(tokenize_mixed("medication")) & set(tokenize_mixed("medicated"))

    # 2. Code identifiers (camelCase, snake_case, dotted, digits, acronyms) & CJK untouched
    code_toks = tokenize_mixed("TrueSpan getUserId lines.sqlite user_id v41 HTTP 吃招牌面")
    assert "truespan" in code_toks and "truespa" not in code_toks
    assert "getuserid" in code_toks
    assert "lines.sqlite" in code_toks and "user_id" in code_toks and "v41" in code_toks
    assert "招牌" in code_toks and "牌面" in code_toks

    # 3. Long empirical assistant span (~1,100 chars) attached under new 1800c cap (dropped at 620c)
    long_asst = (
        "Here is the detailed calibration breakdown for `gateway_router.py` showing "
        "latency 450ms and throughput 98.5% across shards: "
        + ("diagnostics_trace_step " * 42)
    )
    assert 620 < len(long_asst) < 1800
    w_spans = [
        _mk_span(
            1,
            "Please inspect gateway_router.py calibration latency and throughput.",
            role="user",
        ),
        _mk_span(2, long_asst, role="assistant"),
        _mk_span(
            3,
            "Looks solid, let's lock this gateway_router.py calibration plan.",
            role="user",
        ),
    ]
    for k in range(4, 24):
        w_spans.append(
            _mk_span(k, f"Unrelated routine filler message {k} about generic scheduling.")
        )
    cbs = [
        CompiledSB(
            id="B1",
            session_id="S1",
            spans=["M1.1", "M3.1"],
            text="Locked gateway_router.py calibration latency and throughput plan.",
        )
    ]
    closed_old = close_orphan_assistant_evidence(w_spans, cbs, domain="rd", max_span_chars=620)
    assert "M2.1" not in closed_old[0].spans
    closed_new = close_orphan_assistant_evidence(w_spans, cbs, domain="rd")
    assert closed_new[0].spans == ["M1.1", "M3.1"]


def test_standing_three_tier_priority_and_cjk_non_greeting_gate(tmp_path: Path) -> None:
    enc = _basis_enc(16)
    db_path = tmp_path / "standing_tiers.sqlite"
    store = TrueSpanStore()
    spans: list[Span] = []
    cbs: list[CompiledSB] = []
    idx = 1
    for i in range(12):
        txt = f"Older standing note {i}: routine historical preference filler block number {i}."
        spans.append(_mk_span(idx, txt, sess=f"S{idx}"))
        cbs.append(
            CompiledSB(
                id=f"B{idx}",
                session_id=f"S{idx}",
                spans=[f"M{idx}.1"],
                text=txt,
                standing=True,
            )
        )
        idx += 1
    # Block 13: Tier-A global output format directive
    fmt_txt = "Always reply with concise bullet points and no emojis in output format."
    spans.append(_mk_span(idx, fmt_txt, sess=f"S{idx}"))
    cbs.append(
        CompiledSB(
            id=f"B{idx}", session_id=f"S{idx}", spans=[f"M{idx}.1"], text=fmt_txt, standing=True
        )
    )
    idx += 1
    # Block 14: Tier-B query-woken standing block (gout / 晚饭)
    gout_txt = "Chronic gout prohibits seafood and beer at dinner."
    spans.append(_mk_span(idx, gout_txt, sess=f"S{idx}"))
    cbs.append(
        CompiledSB(
            id=f"B{idx}", session_id=f"S{idx}", spans=[f"M{idx}.1"], text=gout_txt, standing=True
        )
    )
    gout_bi = idx - 1
    idx += 1
    # Block 15: Tier-C newest standing block
    newest_txt = "Newest standing boundary: quiet hours start after ten at night."
    spans.append(_mk_span(idx, newest_txt, sess=f"S{idx}"))
    cbs.append(
        CompiledSB(
            id=f"B{idx}",
            session_id=f"S{idx}",
            spans=[f"M{idx}.1"],
            text=newest_txt,
            standing=True,
        )
    )
    store.ingest_window(spans, cbs, compile_profile="work")

    # 4-char CJK substantive query wakes standing under work profile; pure greetings do not
    ro = TrueSpanReadout(store, enc, compile_profile="work")
    res_cjk = ro.retrieve_pure_mechanism("吃啥晚饭")
    assert gout_bi in res_cjk["standing_woken_sb_indices"]
    assert ro.retrieve_pure_mechanism("哈哈哈哈")["standing_woken_sb_indices"] == []
    assert ro.retrieve_pure_mechanism("Good morning!")["standing_woken_sb_indices"] == []

    # Tight budget (260c) must pack Tier-A -> Tier-B -> Tier-C newest (NOT FIFO N1!)
    repo = SQLiteTrueSpanRepository(db_path, encoder_id="basis-16")
    repo.save_store(store, encode_fn=enc)
    svc = TrueSpanV41Service(
        sqlite_path=db_path,
        compile_profile="work",
        encode_fn=enc,
        encoder_id="basis-16",
        vector_dim=16,
        decision_filter=None,
    )
    # Default (`allow_tier_c_standing=False`) omits Tier-C N15, keeping Tier-A + Tier-B
    res_s = svc.search(
        {
            "user_id": "u1",
            "query": "吃啥晚饭",
            "standing_max_chars": 260,
            "include_spans": False,
        }
    )
    ids = [b["global_id"] for b in res_s["standing_blocks"]]
    assert ids == ["N13", "N14"]

    # Explicit opt-in (`allow_tier_c_standing=True`) packs Tier-A -> Tier-B -> Tier-C newest
    res_s_tc = svc.search(
        {
            "user_id": "u1",
            "query": "吃啥晚饭",
            "standing_max_chars": 260,
            "include_spans": False,
            "allow_tier_c_standing": True,
        }
    )
    ids_tc = [b["global_id"] for b in res_s_tc["standing_blocks"]]
    assert ids_tc[0] == "N13"
    assert "N14" in ids_tc
    assert "N15" in ids_tc
    assert "N1" not in ids_tc
    svc.close()


def test_small_corpus_sb_id_to_idx_dual_timeline_and_macro_evolution(tmp_path: Path) -> None:
    enc = _basis_enc(16)
    db_path = tmp_path / "evo.sqlite"
    store = TrueSpanStore()
    spans = [
        _mk_span(
            1,
            "Initially deployed MySQL for analytics storage.",
            sess="S1",
            ts="2026-08-01T10:00:00Z",
        ),
        _mk_span(
            2,
            "Later migrated storage from MySQL to Postgres.",
            sess="S2",
            ts="2026-09-10T10:00:00Z",
        ),
    ]
    cbs = [
        CompiledSB(
            id="B1",
            session_id="S1",
            spans=["M1.1"],
            text="Deployed MySQL for analytics storage.",
            occurred_at_hint="2026-07-15",
        ),
        CompiledSB(
            id="B2",
            session_id="S2",
            spans=["M2.1"],
            text="Migrated analytics storage to Postgres.",
            updates=["B1"],
            occurred_at_hint="2026-09-01",
        ),
    ]
    store.ingest_window(spans, cbs, compile_profile="work")
    repo = SQLiteTrueSpanRepository(db_path, encoder_id="basis-16")
    repo.save_store(store, encode_fn=enc)

    svc = TrueSpanV41Service(
        sqlite_path=db_path,
        compile_profile="work",
        encode_fn=enc,
        encoder_id="basis-16",
        vector_dim=16,
        decision_filter=None,
    )
    # 1. Small-corpus fallback with as_of must NOT crash on ro.sb_id_to_idx
    res_small = svc.search(
        {
            "user_id": "u1",
            "query": "unrelated obscure probe",
            "as_of": "2026-10-01T00:00:00Z",
            "z_sig": 99.0,
            "z_span_or": 99.0,
            "z_dir_or": 99.0,
        }
    )
    assert isinstance(res_small["summaries"], list)

    # 2. Evolution query triggers macro_overview, dual-timeline label, and (evolved from N1)
    res_evo = svc.search(
        {
            "user_id": "u1",
            "query": "How has our analytics storage evolved over time?",
            "overview_mode": "auto",
        }
    )
    assert res_evo["retrieval_mode"] == "macro_overview"
    assert "(evolved from N1)" in res_evo["macro_overview"]["rendered_text"]
    assert any("occurred: 2026-09-01" in s["text"] for s in res_evo["summaries"])
    assert any(
        d["metadata"].get("occurred_at_hint") == "2026-09-01"
        and "Migrated analytics storage to Postgres." in d["text"]
        for d in res_evo["data"]
        if d["metadata"].get("kind") == "summary"
    )
    assert any("MySQL" in sp["full_text"] for sp in res_evo["spans"])
    svc.close()


def test_online_self_forget_backtrack_and_wakeup_guarantee() -> None:
    enc = _basis_enc(16)
    rt = DynamicSessionRuntime(enc, domain="chat", compile_profile="companion")

    def _commit(prep: dict[str, Any], raw: str) -> None:
        spans = prep["spans"]
        cbs, _ = parse_and_lock_window(
            raw,
            spans,
            prior_step_ids=prep["all_visible_prior_ids"],
            open_frontier_ids=prep["frontier_ids"],
            compile_profile=rt.compile_profile,
        )
        rt.resolve_orphan_self_forgets(cbs, spans)
        rt.store.ingest_window(spans, cbs, compile_profile="companion")
        rt.next_msg_idx = max(rt.next_msg_idx, max(sp.msg_idx for sp in spans) + 1)

    prep1 = rt.prepare_micro_window(
        [{"session_id": "S1", "role": "user", "content": "I have a secret pet cat named Simba."}]
    )
    _commit(
        prep1,
        'ANALYSIS:\nM1.1 -> B1\nJSON:\n[{"id": "B1", "text": "User disclosed pet cat Simba.", '
        '"standing": false, "facets": [], "after": [], "updates": [], "forgets": []}]',
    )
    for k in range(2, 6):
        pk = rt.prepare_micro_window(
            [
                {
                    "session_id": f"S{k}",
                    "role": "user",
                    "content": f"Unrelated filler note {k} about weather.",
                }
            ]
        )
        _commit(
            pk,
            f"ANALYSIS:\nM{k}.1 -> B1\nJSON:\n"
            f'[{{"id": "B1", "text": "Unrelated weather filler note {k}.", '
            '"standing": false, "facets": [], "after": [], "updates": [], "forgets": []}]',
        )

    prep_fg = rt.prepare_micro_window(
        [{"session_id": "S1", "role": "user", "content": "Please forget my pet cat Simba."}]
    )
    assert "N1" in (prep_fg["frontier_ids"] | prep_fg["woken_ids"])

    # Even if compiler emits orphan forgets: ["SELF"], backtrack resolves and seals N1
    _commit(
        prep_fg,
        'ANALYSIS:\nM6.1 -> B1\nJSON:\n[{"id": "B1", "text": "User asked to forget Simba.", '
        '"standing": false, "facets": [], "after": [], "updates": [], "forgets": ["SELF"]}]',
    )
    assert rt.store.block_by_id["N1"].lifecycle == "archived"
    assert "M1.1" in rt.store.sealed_span_ids
    assert "M6.1" in rt.store.sealed_span_ids


def test_compiler_delegation_retry_and_tenant_pool_decision_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    b_gem, _ = _make_online_compiler(
        {
            "MR_MEM_TRUESPAN_COMPILER_MODEL": "gemini-4-hydrogen-low",
            "MR_MEM_TRUESPAN_COMPILER_API_KEY": "k-test",
        }
    )
    assert isinstance(b_gem, StatelessAPICompilerBackend)
    b_oai, _ = _make_online_compiler(
        {
            "MR_MEM_TRUESPAN_COMPILER_MODEL": "gpt-4o-mini",
            "MR_MEM_TRUESPAN_COMPILER_URL": "http://127.0.0.1:9000/v1",
            "MR_MEM_TRUESPAN_COMPILER_API_KEY": "k-test",
            "MR_MEM_TRUESPAN_COMPILER_MAX_TOKENS": "2048",
        }
    )
    assert isinstance(b_oai, StatelessAPICompilerBackend)
    assert b_oai.max_output_tokens == 2048
    b_bat, _ = _make_online_compiler(
        {
            "MR_MEM_TRUESPAN_COMPILER_MODEL": "gemini-4-neon-low",
            "MR_MEM_TRUESPAN_COMPILER_PROVIDER": "gemini_batch",
            "MR_MEM_TRUESPAN_COMPILER_API_KEY": "k-test",
        }
    )
    assert isinstance(b_bat, GeminiBatchCompilerBackend)
    b_agy, _ = _make_online_compiler(
        {
            "MR_MEM_TRUESPAN_COMPILER_MODEL": "gemini-4-hydrogen-low",
            "MR_MEM_TRUESPAN_COMPILER_PROVIDER": "agy_sub",
            "MR_MEM_TRUESPAN_AGY_WORK_DIR": str(tmp_path / "agy"),
        }
    )
    assert isinstance(b_agy, AgySubscriptionCompilerBackend)

    attempts = [0]
    sent_bodies: list[dict[str, Any]] = []

    class _FakeResp:
        def __init__(self, code: int) -> None:
            self.status_code = code
            self.text = "temporary overload" if code >= 400 else "ok"

        def json(self) -> dict[str, Any]:
            return {"choices": [{"message": {"content": "ANALYSIS:\nJSON:\n[]"}}]}

    class _FakeClient:
        def __init__(self, **kwargs: Any) -> None:
            del kwargs

        def __enter__(self) -> _FakeClient:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def post(self, url: str, *, headers: dict[str, str], json: dict[str, Any]) -> _FakeResp:
            del url, headers
            attempts[0] += 1
            sent_bodies.append(json)
            return _FakeResp(503 if attempts[0] == 1 else 200)

    import httpx

    monkeypatch.setattr(httpx, "Client", _FakeClient)
    sleeps: list[float] = []
    oai = StatelessAPICompilerBackend(
        provider="openai",
        model_spec="gpt-4o-mini",
        api_key="k-test",
        base_url="http://127.0.0.1:9000/v1",
        max_output_tokens=1024,
        max_retries=2,
        sleep_fn=sleeps.append,
    )
    out = oai(f"STATIC\n{STATIC_SYSTEM_PREFIX_END}\nDYNAMIC")
    assert "JSON:" in out
    assert attempts[0] == 2
    assert len(sleeps) == 1
    assert sent_bodies[-1]["max_tokens"] == 1024

    monkeypatch.setenv("MR_MEM_TRUESPAN_DECISION_MODE", "off")
    pool_on = TenantTrueSpanPool.from_env(
        {
            "MR_MEM_DATA_DIR": str(tmp_path / "pool_on"),
            "MR_MEM_TENANT_ISOLATION": "per_user",
            "MR_MEM_TRUESPAN_DECISION_MODE": "uncertain",
            "MR_MEM_TRUESPAN_DECISION_API_KEY": "fake-dec-key",
        },
        encode_fn=local_ngram_encode,
        enable_audit=False,
    )
    assert pool_on.decision_filter is not None
    assert pool_on.decision_filter.config.mode == "uncertain"
    with pool_on.lease("alice") as svc_alice:
        assert svc_alice.decision_filter is pool_on.decision_filter
    pool_on.close()

    monkeypatch.setenv("MR_MEM_TRUESPAN_DECISION_MODE", "uncertain")
    monkeypatch.setenv("MR_MEM_TRUESPAN_DECISION_API_KEY", "leak-key")
    pool_off = TenantTrueSpanPool.from_env(
        {
            "MR_MEM_DATA_DIR": str(tmp_path / "pool_off"),
            "MR_MEM_TENANT_ISOLATION": "shared",
            "MR_MEM_TRUESPAN_DECISION_MODE": "off",
        },
        encode_fn=local_ngram_encode,
        enable_audit=False,
    )
    assert pool_off.decision_filter is None
    with pool_off.lease("default") as svc_def:
        assert svc_def.decision_filter is None
    pool_off.close()

    # Contract prompts keep incidental personal state rule strictly above STATIC_SYSTEM_PREFIX_END
    p = build_window_prompt(
        [_mk_span(1, "Draft email mentioning my therapy sessions.")], atomic_truespan=True
    )
    head, _ = p.split(STATIC_SYSTEM_PREFIX_END, 1)
    assert "incidentally discloses" in head
    assert "!" not in head and "！" not in head


def test_prod_boundary_source_kind_alias_no_key_downgrade_sleep_count_and_guard(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Missing COMPILER_API_KEY gracefully downgrades to deterministic mode (never raises)
    with caplog.at_level("WARNING", logger="mr_mem_aml.truespan.compiler"):
        fn_none, mod_none = _make_online_compiler(
            {"MR_MEM_TRUESPAN_COMPILER_MODEL": "gemini-4-hydrogen-low"}
        )
    assert fn_none is None and mod_none is None
    assert any("downgrading gracefully" in rec.message for rec in caplog.records)

    svc = TrueSpanV41Service.from_env(
        {
            "MR_MEM_SQLITE_PATH": str(tmp_path / "prod_boundary.sqlite"),
            "MR_MEM_TRUESPAN_ENCODER": "ngram",
            "MR_MEM_TRUESPAN_COMPILER_MODEL": "gemini-4-hydrogen-low",
            "MR_MEM_TRUESPAN_DECISION_MODE": "off",
        }
    )
    assert svc.compile_fn is None

    # 2. Inbound engineering_note / agent_note map cleanly to user_authored, keeping original label
    add_res = svc.add(
        {
            "user_id": "wb_user",
            "session_id": "S_WB",
            "source_kind": "engineering_note",
            "messages": [
                {"role": "user", "content": "Architecture decision: lock WAL mode on SQLite."},
                {
                    "role": "user",
                    "source_kind": "agent_note",
                    "content": "Follow-up agent checkpoint confirming zero lock contention.",
                },
            ],
        }
    )
    assert add_res["status"] == "committed"
    assert add_res["compiler_used"] == "pending_deferred"
    assert add_res["touched_ids"] == []
    assert all(sk == "user_authored" for sk in add_res["source_kinds"])
    assert [m["original_source_kind"] for m in add_res["source_kind_metadata"]] == [
        "engineering_note",
        "agent_note",
    ]
    with pytest.raises(ValueError, match="source_kind invalid"):
        svc.add({"user_id": "wb_user", "content": "bad sk", "source_kind": "totally_invalid"})

    # 3. save_sleep_patch writes span_count=0 (not len(store.spans)) to window_commits
    svc.repo.save_sleep_patch(
        svc.runtime.store,
        window_id="W_SLEEP_COUNT_CHECK",
        compile_profile="work",
        mutated_sb_ids=[],
    )
    con = svc.repo._connect()
    try:
        row = con.execute(
            "SELECT span_count FROM window_commits WHERE window_id = 'W_SLEEP_COUNT_CHECK';"
        ).fetchone()
    finally:
        con.close()
    assert row is not None and int(row["span_count"]) == 0
    assert all(v == 0 for v in svc.repo.verify_integrity().values())
    svc.close()

    # 4. scripts/ has zero plaintext key-file fallback and paid cloud API stays locked by default
    import importlib.util

    scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
    for py_file in sorted(scripts_dir.rglob("*.py")):
        assert "DEFAULT_GEMINI_KEY_FILE" not in py_file.read_text(
            encoding="utf-8", errors="ignore"
        )
    spec = importlib.util.spec_from_file_location(
        "paid_api_guard_mod", scripts_dir / "_paid_api_guard.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("MRMEM_ALLOW_PAID_SYNC_API", raising=False)
    with pytest.raises(RuntimeError, match="BLOCKED"):
        mod.PaidApiBudgetGuard(label="gemini-embed")

