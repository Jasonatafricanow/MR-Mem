"""Unit tests for TrueSpan v0.4.5 implicit persona, Null-Z, cloud embeddings, and Gate-2 forgets."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mr_mem_aml.truespan.body_proposal import (
    PIGGYBACK_STATIC_PREFIX_END,
    build_body_piggyback_static_prefix,
    estimate_prompt_tokens,
)
from mr_mem_aml.truespan.contract import (
    STATIC_SYSTEM_PREFIX_END,
    build_window_prompt,
)
from mr_mem_aml.truespan.decision_filter import GeminiDecisionConfig, GeminiDecisionFilter
from mr_mem_aml.truespan.engine import (
    CompiledSB,
    Span,
    TrueSpanReadout,
    TrueSpanStore,
    _robust_null_scale,
    compute_whitened_null_z,
)
from mr_mem_aml.truespan.runtime_modes import DynamicSessionRuntime, FastLibraryBuilder
from mr_mem_aml.truespan.service import TrueSpanV41Service, _make_cloud_embedding_encoder
from mr_mem_aml.truespan.storage_sqlite import SQLiteTrueSpanRepository


def _basis_encoder(dim: int = 16):
    """Deterministic semantic encoder mapping topic tags to distinct unit directions."""
    topic_axes = {
        "gout": 0,
        "seafood": 0,
        "beer": 0,
        "dinner": 0,
        "lactose": 1,
        "milk": 1,
        "dairy": 1,
        "knee": 2,
        "hiking": 2,
        "trail": 2,
        "review": 3,
        "canary": 3,
        "release": 3,
        "mars": 14,
        "violin": 15,
    }

    def _enc(texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), dim), dtype=np.float32)
        for i, txt in enumerate(texts):
            low = txt.lower()
            h = hashlib.sha256(low.encode("utf-8")).digest()
            base = np.array([((b / 255.0) - 0.5) * 0.08 for b in h[:dim]], dtype=np.float32)
            for kw, ax in topic_axes.items():
                if kw in low:
                    base[ax] += 1.0
            norm = float(np.linalg.norm(base))
            out[i] = base / max(norm, 1e-8)
        return out

    return _enc


def test_silent_bm25_zero_overlap_preserves_pure_semantic_z() -> None:
    rng = np.random.default_rng(7)
    n = 180
    c_iso = rng.normal(0.0, 0.05, size=n).astype(np.float32)
    c_iso[0] = 0.25  # ~5 sigma semantic peak
    b_zero = np.zeros(n, dtype=np.float32)
    mask = np.ones(n, dtype=np.float32)

    z = compute_whitened_null_z(c_iso, b_zero, mask)
    med = float(np.median(c_iso))
    scale = _robust_null_scale(c_iso)
    zc_expected = (c_iso[0] - med) / scale
    # With all-zero BM25, z must equal pure semantic zc with zero 0.40 dilution or std squashing
    assert abs(float(z[0]) - zc_expected) < 1e-4
    assert float(z[0]) > 4.0


def test_right_tail_multi_block_cluster_does_not_inflate_null_scale() -> None:
    rng = np.random.default_rng(11)
    # Exactly symmetric background (150 blocks) -> trigger must NOT fire
    half = np.abs(rng.normal(0.0, 0.05, size=75)).astype(np.float32)
    sym = np.concatenate([-half, half])
    sym_med = float(np.median(sym))
    sym_two_mad = float(np.median(np.abs(sym - sym_med))) * 1.4826
    assert abs(_robust_null_scale(sym) - (sym_two_mad + 1e-6)) < 1e-7

    # Inject 60 relevant right-tail blocks (~29% of 210) -> inflates two-sided MAD above 1.15x left
    cluster = rng.uniform(0.16, 0.28, size=60).astype(np.float32)
    bg = np.concatenate([cluster, sym])
    med = float(np.median(bg))
    two_mad = float(np.median(np.abs(bg - med))) * 1.4826
    robust = _robust_null_scale(bg, right_tail_ratio_trigger=1.15, min_ratio_to_mad=0.72)
    assert 0.72 * two_mad <= robust < two_mad
    # Right-tail cluster members stay significantly elevated under left-half protected scale
    z_cluster = (cluster - med) / robust
    assert float(np.median(z_cluster)) > 2.5


def test_two_tier_standing_semantic_bypass_beyond_slot_cap_and_phatic_guard() -> None:
    enc = _basis_encoder(16)
    store = TrueSpanStore()
    # Populate 40 filler blocks + 25 early standing blocks (>1,200c slot) + late target block
    spans: list[Span] = []
    cbs: list[CompiledSB] = []
    idx = 1
    for i in range(25):
        sid = f"M{idx}.1"
        txt = (
            f"Early standing preference number {i} with lengthy filler text "
            "to saturate the compact pinned slot budget easily."
        )
        spans.append(
            Span(
                span_id=sid,
                msg_id=f"M{idx}",
                msg_idx=idx,
                part_idx=1,
                session_id="S1",
                role="user",
                speaker="U",
                timestamp="2026-06-01T10:00:00Z",
                full_text=txt,
                kind="user_turn",
            )
        )
        cbs.append(CompiledSB(id=f"B{idx}", session_id="S1", spans=[sid], text=txt, standing=True))
        idx += 1
    for i in range(40):
        sid = f"M{idx}.1"
        txt = f"Ordinary episodic log note {i} discussing routine errands and daily weather."
        spans.append(
            Span(
                span_id=sid,
                msg_id=f"M{idx}",
                msg_idx=idx,
                part_idx=1,
                session_id="S2",
                role="user",
                speaker="U",
                timestamp="2026-07-01T10:00:00Z",
                full_text=txt,
                kind="user_turn",
            )
        )
        cbs.append(CompiledSB(id=f"B{idx}", session_id="S2", spans=[sid], text=txt, standing=False))
        idx += 1
    # Late standing block well past the 1,200c chronological slot
    gout_sid = f"M{idx}.1"
    spans.append(
        Span(
            span_id=gout_sid,
            msg_id=f"M{idx}",
            msg_idx=idx,
            part_idx=1,
            session_id="S3",
            role="user",
            speaker="U",
            timestamp="2026-08-01T10:00:00Z",
            full_text="User has chronic gout and strictly avoids seafood and beer.",
            kind="user_turn",
        )
    )
    cbs.append(
        CompiledSB(
            id=f"B{idx}",
            session_id="S3",
            spans=[gout_sid],
            text="Chronic gout prohibits seafood and beer.",
            standing=True,
        )
    )
    gout_bi = idx - 1
    store.ingest_window(spans, cbs, compile_profile="companion")

    ro = TrueSpanReadout(store, enc, compile_profile="companion")
    # Zero lexical overlap query maps to axis 0 -> wakes late gout standing block
    res = ro.retrieve_pure_mechanism(
        "weekend dinner plan recommendation", z_sig=3.80, z_span_or=5.15, z_dir_or=4.55
    )
    assert gout_bi in res["standing_woken_sb_indices"]
    assert gout_bi in res["sb_indices"]

    # Ultra-short phatic greeting must NOT wake standing bypass
    res_phatic = ro.retrieve_pure_mechanism("早安呀", z_sig=3.80, z_span_or=5.15, z_dir_or=4.55)
    assert res_phatic["standing_woken_sb_indices"] == []

    # Both work and companion profiles support Tier-2 standing semantic wakeup (v0.4.6)
    ro_work = TrueSpanReadout(store, enc, compile_profile="work")
    res_work = ro_work.retrieve_pure_mechanism(
        "weekend dinner plan recommendation", z_sig=3.80, z_span_or=5.15, z_dir_or=4.55
    )
    assert gout_bi in res_work["standing_woken_sb_indices"]
    assert gout_bi in res_work["sb_indices"]


def test_decision_filter_forwards_semantic_standing_hits_instead_of_gate0_blind_abstain() -> None:
    calls: list[dict[str, Any]] = []

    def fake_decide(shared_input: str, questions: dict[str, dict[str, Any]]) -> dict[str, Any]:
        calls.append({"input": shared_input, "questions": list(questions.keys())})
        return {
            "answers": {
                "has_relevant_evidence": {"answer": "yes", "probability": 0.92},
                "rel_N10": {"answer": "yes", "probability": 0.89},
            },
            "usage": {"total_input_tokens": 120},
        }

    df = GeminiDecisionFilter(
        GeminiDecisionConfig(
            mode="uncertain", api_key="test-key", small_corpus_block_threshold=150
        ),
        decide_fn=fake_decide,
    )
    summaries = [
        {
            "global_id": "N10",
            "text": "Chronic gout prohibits seafood.",
            "z_score": 2.4,
            "spans": ["M10.1"],
            "standing_semantic_hit": True,
        }
    ]
    spans = [{"span_id": "M10.1", "full_text": "Chronic gout prohibits seafood."}]

    # Without semantic standing hits on large corpus (N=200), Gate 0 blind-abstains locally
    r_blind = df.filter_readout(
        query="weekend dinner plan",
        summaries=summaries,
        spans=spans,
        conflict_pairs=[],
        fallback_argmax_used=True,
        active_block_count=200,
        has_semantic_standing_hits=False,
    )
    assert r_blind["abstained"] is True
    assert r_blind["meta"]["short_circuited"] is True
    assert len(calls) == 0

    # With Tier-2 semantic standing hits on large corpus (N=200), Gate 0 forwards to Decisions 1
    r_fwd = df.filter_readout(
        query="weekend dinner plan",
        summaries=summaries,
        spans=spans,
        conflict_pairs=[],
        fallback_argmax_used=True,
        active_block_count=200,
        has_semantic_standing_hits=True,
    )
    assert r_fwd["abstained"] is False
    assert r_fwd["meta"]["trigger_reason"] == "standing_semantic_verify"
    assert len(calls) == 1
    assert len(r_fwd["summaries"]) == 1


def test_gate2_cross_shard_forgets_seals_target_zero_sql_violations(
    tmp_path: Path,
) -> None:
    enc = _basis_encoder(16)
    sp1 = [
        Span(
            span_id="M1.1",
            msg_id="M1",
            msg_idx=1,
            part_idx=1,
            session_id="S1",
            role="user",
            speaker="U",
            timestamp="2026-06-01T10:00:00Z",
            full_text="Private note about gout clinic visit.",
            kind="user_turn",
        ),
        Span(
            span_id="M2.1",
            msg_id="M2",
            msg_idx=2,
            part_idx=1,
            session_id="S1",
            role="assistant",
            speaker="A",
            timestamp="2026-06-01T10:01:00Z",
            full_text="Noted your private gout clinic visit.",
            kind="assistant_turn",
        ),
    ]
    cb1 = [
        CompiledSB(
            id="B1",
            session_id="S1",
            spans=["M1.1", "M2.1"],
            text="Private gout clinic visit disclosure.",
            standing=False,
        )
    ]

    sp2 = [
        Span(
            span_id="M3.1",
            msg_id="M3",
            msg_idx=3,
            part_idx=1,
            session_id="S2",
            role="user",
            speaker="U",
            timestamp="2026-07-01T10:00:00Z",
            full_text="Please forget my earlier gout clinic visit.",
            kind="user_turn",
        ),
        Span(
            span_id="M4.1",
            msg_id="M4",
            msg_idx=4,
            part_idx=1,
            session_id="S2",
            role="assistant",
            speaker="A",
            timestamp="2026-07-01T10:01:00Z",
            full_text="Understood, I will forget that gout clinic visit.",
            kind="assistant_turn",
        ),
    ]
    # Cross-shard forget command self-archived in shard 2 because N1 was in shard 1
    cb2 = [
        CompiledSB(
            id="B1",
            session_id="S2",
            spans=["M3.1", "M4.1"],
            text="User asks to forget earlier gout clinic visit.",
            standing=False,
            forgets=["SELF"],
        )
    ]

    store, pairs = FastLibraryBuilder.merge_parallel_shards(
        [(sp1, cb1, [], "companion"), (sp2, cb2, [], "companion")],
        enc,
    )
    assert len(pairs) >= 1
    prompt = FastLibraryBuilder.build_gate2_catalog_prompt(store, pairs)
    assert "[FORGET_CMD]" in prompt
    assert '"forgets"' in prompt

    stats = FastLibraryBuilder.apply_gate2_adjudications(
        store, '[{"later_id": "N2", "earlier_id": "N1", "edge": "forgets"}]'
    )
    assert stats["forgets"] == 1
    assert store.block_by_id["N1"].lifecycle == "archived"
    assert store.block_by_id["N2"].lifecycle == "archived"
    assert "N1" in store.block_by_id["N2"].forgets
    assert {"M1.1", "M2.1", "M3.1", "M4.1"}.issubset(store.sealed_span_ids)

    # Persist to SQLite WAL and verify all 5 SQL invariants are zero
    db_path = tmp_path / "gate2_forgets.sqlite"
    rt = DynamicSessionRuntime(enc, domain="chat", compile_profile="companion")
    rt.store = store
    rt.next_msg_idx = 5
    repo = SQLiteTrueSpanRepository(db_path, encoder_id="basis-16")
    repo.save_runtime_state(rt, persist_vectors=True, sync_store=True)
    integ = repo.verify_integrity()
    assert sum(integ.values()) == 0


def test_phase4_prompts_preserve_static_kv_prefix_and_define_standing_and_forgets() -> None:
    s1 = [
        Span(
            span_id="M1.1",
            msg_id="M1",
            msg_idx=1,
            part_idx=1,
            session_id="S1",
            role="user",
            speaker="U",
            timestamp="2026-06-01T10:00:00Z",
            full_text="Alpha turn.",
            kind="user_turn",
        )
    ]
    s2 = [
        Span(
            span_id="M9.1",
            msg_id="M9",
            msg_idx=9,
            part_idx=1,
            session_id="S2",
            role="user",
            speaker="U",
            timestamp="2026-09-01T10:00:00Z",
            full_text="Beta turn.",
            kind="user_turn",
        )
    ]

    for profile, atomic in (
        ("companion", False),
        ("work", False),
        ("companion", True),
        ("work", True),
    ):
        p1 = build_window_prompt(
            s1,
            compile_profile=profile,
            atomic_truespan=atomic,
            reference_timestamp="2026-06-01T10:00:00Z",
        )
        p2 = build_window_prompt(
            s2,
            compile_profile=profile,
            atomic_truespan=atomic,
            reference_timestamp="2026-09-01T10:00:00Z",
        )
        assert STATIC_SYSTEM_PREFIX_END in p1 and STATIC_SYSTEM_PREFIX_END in p2
        head1, _ = p1.split(STATIC_SYSTEM_PREFIX_END, 1)
        head2, _ = p2.split(STATIC_SYSTEM_PREFIX_END, 1)
        assert head1 == head2
        assert '"standing": true' in head1
        assert '"standing": false' in head1
        assert "forgets" in head1
        assert "!" not in head1 and "！" not in head1

    for prof in ("companion", "work"):
        pb = build_body_piggyback_static_prefix(prof)
        assert PIGGYBACK_STATIC_PREFIX_END in pb
        assert "standing=true" in pb
        assert estimate_prompt_tokens(pb) < 250


def test_sqlite_vector_dim_metadata_mismatch_raises_clear_error(tmp_path: Path) -> None:
    db_path = tmp_path / "dim_check.sqlite"
    enc16 = _basis_encoder(16)
    svc = TrueSpanV41Service(
        sqlite_path=db_path,
        compile_profile="companion",
        encode_fn=enc16,
        encoder_id="basis-16",
        add_fallback_mode="deterministic",
        vector_dim=16,
    )
    svc.add({"user_id": "u1", "session_id": "s1", "content": "User avoids seafood due to gout."})
    svc.close()

    repo = SQLiteTrueSpanRepository(db_path, encoder_id="basis-16")
    v_sp, v_sb = repo.load_precomputed_vectors(expected_dim=16)
    assert v_sp is not None and v_sp.shape[1] == 16
    assert v_sb is not None and v_sb.shape[1] == 16

    with pytest.raises(ValueError, match="vector_dim metadata mismatch"):
        repo.load_precomputed_vectors(expected_dim=1024)


def test_cloud_gemini_embedding_cache_and_dim_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import urllib.request

    calls = [0]

    class _FakeResp:
        def __init__(self, body: bytes) -> None:
            self._body = body

        def read(self) -> bytes:
            return self._body

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

    def _fake_urlopen(req: Any, timeout: float = 60.0) -> _FakeResp:
        calls[0] += 1
        payload = json.loads(req.data.decode("utf-8"))
        n = len(payload["requests"])
        dim = int(payload["requests"][0]["outputDimensionality"])
        embs = [{"values": [1.0] + [0.0] * (dim - 1)} for _ in range(n)]
        return _FakeResp(json.dumps({"embeddings": embs}).encode("utf-8"))

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    cache_fp = tmp_path / "gem_cache.sqlite"
    enc_fn, dim = _make_cloud_embedding_encoder(
        provider="gemini",
        model="gemini-embedding-001",
        dimension=8,
        api_key="fake-key-for-unit-test",
        cache_path=cache_fp,
        batch_size=4,
        workers=2,
    )
    assert dim == 8
    v1 = enc_fn(["hello world", "second text"])
    assert v1.shape == (2, 8)
    assert calls[0] == 1
    # Second call hits persistent SQLite cache with zero network requests
    v2 = enc_fn(["hello world", "second text"])
    assert np.allclose(v1, v2)
    assert calls[0] == 1


def test_gate2_forgets_same_shard_single_shard_and_seam_local_prev() -> None:
    def _mk_span(idx: int, sid: str, text: str) -> Span:
        return Span(
            span_id=f"M{idx}.1",
            msg_id=f"M{idx}",
            msg_idx=idx,
            part_idx=1,
            session_id=sid,
            role="user",
            speaker="U",
            timestamp=f"2026-06-01T10:{idx:02d}:00Z",
            full_text=text,
            kind="user_turn",
        )

    def _ortho_enc(texts: list[str]) -> np.ndarray:
        # Strictly orthogonal vectors so cosine similarity is 0.0 across all pairs
        dim = max(len(texts), 1)
        return np.eye(len(texts), dim, dtype=np.float32)

    # 1. Single shard WITHOUT forgets must skip encoding entirely
    enc_calls = [0]

    def _counting_enc(texts: list[str]) -> np.ndarray:
        enc_calls[0] += 1
        return _ortho_enc(texts)

    sp_clean = [_mk_span(1, "S1", "alpha"), _mk_span(2, "S1", "beta")]
    cb_clean = [
        CompiledSB(id="B1", session_id="S1", spans=["M1.1"], text="alpha note"),
        CompiledSB(id="B2", session_id="S1", spans=["M2.1"], text="beta note"),
    ]
    _, pairs_clean = FastLibraryBuilder.merge_parallel_shards([(sp_clean, cb_clean)], _counting_enc)
    assert pairs_clean == []
    assert enc_calls[0] == 0

    # 2. Single shard WITH self-only forget wakes up zero-overlap prior block in same session,
    #    and excludes unrelated session from forget_local_prev
    sp_single = [
        _mk_span(1, "OTHER", "unrelated other session"),
        _mk_span(2, "S1", "playing with Simba at home"),
        _mk_span(3, "S1", "please erase pet cat preference"),
    ]
    cb_single = [
        CompiledSB(id="B1", session_id="OTHER", spans=["M1.1"], text="quantum physics lecture"),
        CompiledSB(id="B2", session_id="S1", spans=["M2.1"], text="suggests playing with Simba"),
        CompiledSB(
            id="B3",
            session_id="S1",
            spans=["M3.1"],
            text="forget enjoying pet cat",
            forgets=["SELF"],
        ),
    ]
    st_single, pairs_single = FastLibraryBuilder.merge_parallel_shards(
        [(sp_single, cb_single)],
        _ortho_enc,
        candidate_threshold=0.99,  # force semantic/BM25 wakeup off to test local-prev injection
    )
    assert len(pairs_single) == 1
    assert pairs_single[0]["later_id"] == "N3"
    cand_map = {c["earlier_id"]: c for c in pairs_single[0]["candidates"]}
    assert "N2" in cand_map
    assert cand_map["N2"]["kind"] == "forget_local_prev"
    assert "N1" not in cand_map

    # 3. Multi-shard: archived forget at shard-1 head wakes shard-0 tail across seam,
    #    and a forget already targeting N3 still wakes intermediate follow-up N4 in same shard
    sh0_sp = [_mk_span(1, "S1", "edgy stand-up comedians like Jeselnik")]
    sh0_cb = [CompiledSB(id="B1", session_id="S1", spans=["M1.1"], text="recommends Jeselnik")]
    sh1_sp = [
        _mk_span(2, "S1", "forget irreverent humor"),
        _mk_span(3, "S1", "weak Hindi at family visit"),
        _mk_span(4, "S1", "learn casual Hindi phrases"),
        _mk_span(5, "S1", "forget feeling disconnected on family visit"),
    ]
    sh1_cb = [
        CompiledSB(
            id="B1",
            session_id="S1",
            spans=["M2.1"],
            text="forget edgy humor",
            forgets=["SELF"],
        ),
        CompiledSB(id="B2", session_id="S1", spans=["M3.1"], text="weak Hindi on family visit"),
        CompiledSB(id="B3", session_id="S1", spans=["M4.1"], text="casual phrase study tip"),
        CompiledSB(
            id="B4",
            session_id="S1",
            spans=["M5.1"],
            text="forget disconnection on visit",
            forgets=["B2"],  # already seals N3, misses intermediate N4
        ),
    ]
    st_multi, pairs_multi = FastLibraryBuilder.merge_parallel_shards(
        [(sh0_sp, sh0_cb), (sh1_sp, sh1_cb)],
        _ortho_enc,
        candidate_threshold=0.99,
    )
    by_later = {
        p["later_id"]: {c["earlier_id"] for c in p["candidates"]} for p in pairs_multi
    }
    assert "N1" in by_later.get("N2", set())
    assert "N4" in by_later.get("N5", set())
    assert "N3" not in by_later.get("N5", set())  # already archived by B2 edge

    prompt = FastLibraryBuilder.build_gate2_catalog_prompt(st_multi, pairs_multi)
    assert "follow-up/recommendation blocks" in prompt
