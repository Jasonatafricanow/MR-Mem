"""Tests for TrueSpan span-level incremental dedup, zero-LLM legacy migration/cleanup,
and online fallback vs sleep Phase 2 LLM decoupling.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import subprocess
import sys
import threading
import urllib.request
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

from mr_mem_aml.config import RuntimeConfig
from mr_mem_aml.server import _Server, make_handler
from mr_mem_aml.truespan.runtime_modes import local_ngram_encode
from mr_mem_aml.truespan.security import PrincipalAuthPolicy
from mr_mem_aml.truespan.service import (
    TrueSpanV41Service,
    _make_sleep_llm,
    _resolve_add_fallback_mode,
    span_content_sha256,
    span_dedup_key,
)
from mr_mem_aml.truespan.storage_sqlite import SQLiteTrueSpanRepository
from mr_mem_aml.truespan.stretch import SQLiteStretchStore, Stretch, StretchLink
from mr_mem_aml.truespan.tenant_pool import TenantTrueSpanPool
from scripts._legacy_migration import (
    cleanup_duplicate_spans,
    migrate_mrmem_vector_to_truespan,
    read_mrmem_vector_entries,
)


def _enc(texts: list[str]):
    return local_ngram_encode(texts, dim=256)


def _create_legacy_vector_db(
    db_path: Path, rows: list[tuple[str, str, str, str, str, str]]
) -> None:
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute(
            "CREATE TABLE entries ("
            "scope TEXT, collection TEXT, id TEXT, space TEXT, vector_key TEXT, metadata TEXT)"
        )
        conn.executemany("INSERT INTO entries VALUES (?,?,?,?,?,?)", rows)
        conn.commit()


def _legacy_entry_row(
    scope: str,
    collection: str,
    raw_id: str,
    text: str,
    *,
    kind: str = "aml-compiled-v1",
    occurred_at: str | None = "2026-12-14T10:00:00Z",
    standing: bool = False,
    status: str = "confirmed",
    sources: list[dict[str, Any]] | None = None,
    space: str = "default-space",
) -> tuple[str, str, str, str, str, str]:
    meta: dict[str, Any] = {
        "id": raw_id,
        "kind": kind,
        "text": text,
        "occurred_at": occurred_at,
        "note": {"when": "12-14", "status": status, "standing": standing},
        "sources": sources or [],
    }
    return (scope, collection, raw_id, space, f"vk:{raw_id}", json.dumps(meta, ensure_ascii=False))


# ---------------------------------------------------------------------------
# 1. Span-level incremental deduplication on /v1/memory/add
# ---------------------------------------------------------------------------


def test_span_dedup_sliding_window_partial_and_full_skip(tmp_path: Path) -> None:
    """Sliding-window overlap compiles only new spans and skips 100%-dup windows at 0 LLM cost."""
    compiled_prompts: list[str] = []

    def fake_compiler(prompt: str) -> str:
        compiled_prompts.append(prompt)
        import re

        m = re.findall(r"\[(M\d+\.\d+)\s*\|", prompt)
        assert m, "Expected span IDs in compiler prompt"
        sids = list(dict.fromkeys(m))
        return (
            "ANALYSIS:\n"
            + f"{', '.join(sids)} -> B1 | compile new span only\n\n"
            + "JSON:\n"
            + json.dumps(
                [
                    {
                        "id": "B1",
                        "text": "记录新增对话内容并保持唯一切片归档避免重复编译污染",
                        "standing": False,
                        "facets": [],
                        "after": [],
                        "updates": [],
                        "forgets": [],
                        "contradicts": [],
                    }
                ],
                ensure_ascii=False,
            )
        )

    db_path = tmp_path / "sliding_dedup.sqlite"
    svc = TrueSpanV41Service(
        sqlite_path=db_path,
        compile_profile="companion",
        encode_fn=_enc,
        vector_dim=256,
        compile_fn=fake_compiler,
        add_fallback_mode="online_llm",
    )

    msg1 = {
        "role": "user",
        "timestamp": "2026-12-18T08:00:00Z",
        "content": "今天早上喝了美式咖啡并安排了全天的散步计划。",
    }
    msg2 = {
        "role": "assistant",
        "timestamp": "2026-12-18T08:01:00Z",
        "content": "好的，已经记住早上喝美式和散步安排，记得补水。",
    }
    msg3 = {
        "role": "user",
        "timestamp": "2026-12-18T08:05:00Z",
        "content": "下午准备去图书馆借一本天体物理入门书。",
    }

    # Turn 1: ingests [msg1, msg2]
    r1 = svc.add(
        {
            "request_id": "req-win-1",
            "session_id": "sess-slide",
            "messages": [msg1, msg2],
        }
    )
    assert r1["status"] == "committed"
    assert r1["span_count"] == 2
    assert r1["deduped_span_count"] == 0
    assert r1["compiler_llm_calls"] == 1
    assert len(compiled_prompts) == 1

    # Turn 2: sliding window [msg1, msg2, msg3] with NEW request_id -> window_sha256 misses,
    # but span-level dedup strips msg1 & msg2 and compiles ONLY msg3!
    r2 = svc.add(
        {
            "request_id": "req-win-2",
            "session_id": "sess-slide",
            "messages": [msg1, msg2, msg3],
        }
    )
    assert r2["status"] == "committed"
    assert r2["span_count"] == 1
    assert r2["deduped_span_count"] == 2
    assert r2["span_dedup_partial"] is True
    assert r2["compiler_llm_calls"] == 1
    assert len(compiled_prompts) == 2
    assert "图书馆借一本天体物理入门书" in compiled_prompts[-1]
    assert "美式咖啡" not in compiled_prompts[-1]
    assert len(svc.runtime.store.spans) == 3

    # Turn 3: 100% overlapping sliding window [msg2, msg3] -> 0 LLM calls, 0 new spans!
    next_idx_before = svc.runtime.next_msg_idx
    r3 = svc.add(
        {
            "request_id": "req-win-3",
            "session_id": "sess-slide",
            "messages": [msg2, msg3],
        }
    )
    assert r3["status"] == "duplicate_replayed"
    assert r3["idempotent_hit"] is True
    assert r3["span_dedup_hit"] is True
    assert r3["admission_path"] == "span_dedup_skip"
    assert r3["compiler_llm_calls"] == 0
    assert r3["span_count"] == 0
    assert r3["deduped_span_count"] == 2
    assert len(compiled_prompts) == 2
    assert svc.runtime.next_msg_idx == next_idx_before
    assert len(svc.runtime.store.spans) == 3

    telem = svc.proposal_telemetry()
    assert telem["span_dedup_hits"] == 1
    assert telem["span_dedup_partial_hits"] == 1
    assert telem["deduped_spans_total"] == 4
    assert all(v == 0 for v in svc.repo.verify_integrity().values())

    # Restart service from disk -> dedup index still blocks re-ingest of persisted spans
    svc.close()
    svc2 = TrueSpanV41Service(
        sqlite_path=db_path,
        compile_profile="companion",
        encode_fn=_enc,
        vector_dim=256,
        compile_fn=lambda _p: (_ for _ in ()).throw(
            AssertionError("Must not call LLM on duplicate")
        ),
        add_fallback_mode="online_llm",
    )
    r4 = svc2.add(
        {
            "request_id": "req-after-restart",
            "session_id": "sess-slide",
            "messages": [msg1, msg3],
        }
    )
    assert r4["span_dedup_hit"] is True
    assert r4["compiler_llm_calls"] == 0
    assert len(svc2.runtime.store.spans) == 3
    svc2.close()


def test_span_dedup_respects_session_role_intrabatch_and_purge(tmp_path: Path) -> None:
    """Dedup key is strictly (session_id, role, content_sha256) and resets on purge."""
    svc = TrueSpanV41Service(
        sqlite_path=tmp_path / "dedup_boundaries.sqlite",
        compile_profile="companion",
        encode_fn=_enc,
        vector_dim=256,
    )
    text = "决定把周末露营装备清单改成轻量化帐篷和防潮垫。"

    # Intra-batch duplicate inside a single request is collapsed
    r1 = svc.add(
        {
            "request_id": "b1",
            "user_id": "u1",
            "session_id": "S1",
            "messages": [
                {"role": "user", "content": text},
                {"role": "user", "content": text + "   "},
            ],
        }
    )
    assert r1["span_count"] == 1
    assert r1["deduped_span_count"] == 1

    # Different role in same session -> NOT deduped
    r2 = svc.add(
        {
            "request_id": "b2",
            "user_id": "u1",
            "session_id": "S1",
            "messages": [{"role": "assistant", "content": text}],
        }
    )
    assert r2["span_count"] == 1
    assert r2["deduped_span_count"] == 0

    # Different session with same role & text -> NOT deduped
    r3 = svc.add(
        {
            "request_id": "b3",
            "user_id": "u1",
            "session_id": "S2",
            "messages": [{"role": "user", "content": text}],
        }
    )
    assert r3["span_count"] == 1
    assert r3["deduped_span_count"] == 0

    # Purge S2 -> re-ingesting same text in S2 succeeds
    svc.purge({"user_id": "u1", "session_id": "S2"})
    r4 = svc.add(
        {
            "request_id": "b4",
            "user_id": "u1",
            "session_id": "S2",
            "messages": [{"role": "user", "content": text}],
        }
    )
    assert r4["status"] == "committed"
    assert r4["span_count"] == 1
    assert r4["deduped_span_count"] == 0
    assert all(v == 0 for v in svc.repo.verify_integrity().values())
    svc.close()


# ---------------------------------------------------------------------------
# 2. Decoupling /v1/memory/add fallback switch & Sleep Phase 2 llm_fn
# ---------------------------------------------------------------------------


def test_decouple_add_fallback_default_deterministic_and_independent_sleep_llm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Env-based service defaults /v1/memory/add fallback to deterministic (0 external LLM)
    and decouples sleep Phase 2 llm_fn from MR_MEM_TRUESPAN_COMPILER_* / paid Gemini keys.
    """
    captured_sleep_reqs: list[dict[str, Any]] = []

    class _FakeResp:
        status_code = 200
        text = "ok"

        def json(self) -> dict[str, Any]:
            return {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                [
                                    {
                                        "cand_id": "C1",
                                        "verdict": "ACCEPT",
                                        "content": (
                                            "两处跨会话排障均指向代理探针与真实状态脱节，"
                                            "建议补建独立回执对账守卫。"
                                        ),
                                        "reason": "isomorphic_guard",
                                    }
                                ],
                                ensure_ascii=False,
                            )
                        }
                    }
                ]
            }

    class _FakeClient:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

        def __enter__(self) -> _FakeClient:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def post(self, url: str, *, headers: dict[str, str], json: dict[str, Any]) -> _FakeResp:
            captured_sleep_reqs.append({"url": url, "headers": headers, "json": json})
            return _FakeResp()

    import httpx

    monkeypatch.setattr(httpx, "Client", _FakeClient)

    # Case A: ONLY MR_MEM_TRUESPAN_COMPILER_* set, ADD_FALLBACK_MODE unset, SLEEP_LLM unset
    env_compiler_only = {
        "MR_MEM_SQLITE_PATH": str(tmp_path / "env_a.sqlite"),
        "MR_MEM_TRUESPAN_COMPILER_MODEL": "gpt-4o-mini",
        "MR_MEM_TRUESPAN_COMPILER_URL": "https://api.example.invalid/v1",
        "MR_MEM_TRUESPAN_COMPILER_API_KEY": "comp-key-unused",
    }
    svc_a = TrueSpanV41Service.from_env(env=env_compiler_only, encode_fn=_enc)
    assert svc_a.add_fallback_mode == "pending"
    assert svc_a.compile_fn is not None
    assert svc_a.sleep_llm_fn is None  # Strictly decoupled from MR_MEM_TRUESPAN_COMPILER_*!
    res_a = svc_a.add(
        {
            "request_id": "no-inline-1",
            "session_id": "s1",
            "content": "没有 inline_proposal 时默认进 pending_span_ids 零外置 LLM 编译。",
        }
    )
    assert res_a["compiler_used"] == "pending_deferred"
    assert res_a["compiler_llm_calls"] == 0
    assert len(captured_sleep_reqs) == 0
    health_a = svc_a.health()
    assert health_a["add_fallback_mode"] == "pending"
    assert health_a["sleep_llm_configured"] is False
    svc_a.close()

    # Case B: Low-cost OpenAI-compatible SLEEP_LLM; NO compiler; NO paid Gemini key
    env_sleep_openai = {
        "MR_MEM_SQLITE_PATH": str(tmp_path / "env_b.sqlite"),
        "MR_MEM_COMPILE_PROFILE": "work",
        "MR_MEM_TRUESPAN_ADD_FALLBACK_MODE": "deterministic",
        "MR_MEM_TRUESPAN_SLEEP_LLM_PROVIDER": "openai",
        "MR_MEM_TRUESPAN_SLEEP_LLM_URL": "https://api.deepseek.com/v1",
        "MR_MEM_TRUESPAN_SLEEP_LLM_MODEL": "deepseek-chat",
        "MR_MEM_TRUESPAN_SLEEP_LLM_API_KEY_ENV": "DEEPSEEK_TEST_KEY",
        "DEEPSEEK_TEST_KEY": "sk-deepseek-unit-test",
    }
    svc_b = TrueSpanV41Service.from_env(env=env_sleep_openai, encode_fn=_enc)
    assert svc_b.add_fallback_mode == "deterministic"
    assert svc_b.compile_fn is None
    assert svc_b.sleep_llm_fn is not None
    assert svc_b.sleep_llm_model == "deepseek-chat"

    # /v1/memory/add without inline_proposal stays 100% zero-LLM deterministic
    r_b1 = svc_b.add(
        {
            "request_id": "b-1",
            "session_id": "sess-A",
            "messages": [
                {
                    "role": "user",
                    "timestamp": "2026-12-10T10:00:00Z",
                    "content": "确认北岸网关健康探针与真实队列积压状态脱节，导致告警静默漏报。",
                }
            ],
        }
    )
    r_b2 = svc_b.add(
        {
            "request_id": "b-2",
            "session_id": "sess-B",
            "messages": [
                {
                    "role": "user",
                    "timestamp": "2026-12-12T10:00:00Z",
                    "content": "确认青屿批处理表层状态码正常但实际消费中断，补建独立回执对账守卫。",
                }
            ],
        }
    )
    assert r_b1["compiler_used"] == "deterministic"
    assert r_b2["compiler_used"] == "deterministic"
    assert r_b1["compiler_llm_calls"] == 0
    assert r_b2["compiler_llm_calls"] == 0
    assert len(captured_sleep_reqs) == 0

    # Seed two stretches + analogy link so sleep Phase 2 invokes sleep_llm_fn
    sb1 = r_b1["touched_ids"][0]
    sb2 = r_b2["touched_ids"][0]
    stretch_repo = SQLiteStretchStore(svc_b.sqlite_path)
    stretch_repo.upsert_stretches(
        [
            Stretch(
                stretch_id="ST_A",
                head_sb_id=sb1,
                tail_sb_id=sb1,
                member_sb_ids=(sb1,),
                session_ids=("sess-A",),
                occurred_start="2026-12-10T10:00:00Z",
                occurred_end="2026-12-10T10:00:00Z",
                known_at="2026-12-10T10:00:00Z",
                is_closed=True,
                is_process_bearing=True,
                stretch_summary="网关表层探针失真导致漏报并改用独立回执审计",
                arc_type="SILENT_BLINDSPOT",
                operator_tags=("PROXY_STATE_DIVERGENCE",),
                slot_expectation="表层探针反映真实状态",
                slot_rupture="表层探针与真实积压状态脱节",
                slot_diagnosis="代理探针未穿透下游消费端",
                slot_operator="增设独立回执对账守卫",
                stretch_sha256="sha_decouple_a",
            ),
            Stretch(
                stretch_id="ST_B",
                head_sb_id=sb2,
                tail_sb_id=sb2,
                member_sb_ids=(sb2,),
                session_ids=("sess-B",),
                occurred_start="2026-12-12T10:00:00Z",
                occurred_end="2026-12-12T10:00:00Z",
                known_at="2026-12-12T10:00:00Z",
                is_closed=True,
                is_process_bearing=True,
                stretch_summary="批处理表层状态码失真并建立独立回执校验",
                arc_type="SILENT_BLINDSPOT",
                operator_tags=("PROXY_STATE_DIVERGENCE",),
                slot_expectation="状态码正常即下游成功",
                slot_rupture="下游消费静默中断未被状态码捕获",
                slot_diagnosis="单一代理状态位掩盖消费异常",
                slot_operator="引入下游独立回执对账守卫",
                stretch_sha256="sha_decouple_b",
            ),
        ]
    )
    stretch_repo.upsert_stretch_links(
        [
            StretchLink(
                link_id="SL_DECOUPLE_1",
                link_kind="SURFACE2_ANALOGY",
                stretch_a_id="ST_A",
                stretch_b_id="ST_B",
                confidence=0.92,
                rationale="两处均因表层代理探针失真并通过独立回执对账守卫修复",
                derived_known_at="2026-12-12T10:00:00Z",
            )
        ]
    )

    sleep_res = svc_b.sleep({"discover_inspirations": True, "mode": "DREAM"})
    assert sleep_res["healthy"] is True
    assert sleep_res["inspiration_report"]["sleep_llm_configured"] is True
    assert sleep_res["inspiration_report"]["sleep_llm_model"] == "deepseek-chat"
    assert sleep_res["inspiration_report"]["discovered_materials"] == 1
    assert len(captured_sleep_reqs) == 1
    req = captured_sleep_reqs[0]
    assert req["url"] == "https://api.deepseek.com/v1/chat/completions"
    assert req["headers"]["Authorization"] == "Bearer sk-deepseek-unit-test"
    assert req["json"]["model"] == "deepseek-chat"

    health_b = svc_b.health()
    assert health_b["add_fallback_mode"] == "deterministic"
    assert health_b["compiler_configured"] is False
    assert health_b["sleep_llm_configured"] is True
    assert health_b["sleep_llm_model"] == "deepseek-chat"
    svc_b.close()


def test_sleep_llm_factory_egress_scrub_local_keyless_and_fallback_mode_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify _make_sleep_llm supports local keyless OpenAI endpoints and scrubs secrets."""
    captured: list[dict[str, Any]] = []

    class _Resp:
        status_code = 200
        text = "ok"

        def json(self) -> dict[str, Any]:
            return {"choices": [{"message": {"content": "[]"}}]}

    class _Client:
        def __init__(self, **kwargs: Any) -> None:
            pass

        def __enter__(self) -> _Client:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def post(self, url: str, *, headers: dict[str, str], json: dict[str, Any]) -> _Resp:
            captured.append({"url": url, "headers": headers, "json": json})
            return _Resp()

    import httpx

    monkeypatch.setattr(httpx, "Client", _Client)

    # Local loopback OpenAI-compatible server allowed without API key, still scrubs egress secrets
    fn_local, model_local = _make_sleep_llm(
        {
            "MR_MEM_TRUESPAN_SLEEP_LLM_MODEL": "qwen2.5-7b-instruct",
            "MR_MEM_TRUESPAN_SLEEP_LLM_URL": "http://127.0.0.1:8700/v1",
        }
    )
    assert fn_local is not None and model_local == "qwen2.5-7b-instruct"
    syn_secret = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"
    assert fn_local(f"Analyze candidate with token {syn_secret}") == "[]"
    assert "Authorization" not in captured[-1]["headers"]
    assert syn_secret not in captured[-1]["json"]["messages"][0]["content"]
    assert "[REDACTED_SECRET]" in captured[-1]["json"]["messages"][0]["content"]

    # Remote HTTPS OpenAI endpoint without API key must fail closed
    with pytest.raises(ValueError, match="sleep LLM API key is missing"):
        _make_sleep_llm(
            {
                "MR_MEM_TRUESPAN_SLEEP_LLM_MODEL": "deepseek-chat",
                "MR_MEM_TRUESPAN_SLEEP_LLM_URL": "https://api.deepseek.com/v1",
            }
        )

    # Fallback mode resolution checks
    assert _resolve_add_fallback_mode(env={}) == "pending"
    assert (
        _resolve_add_fallback_mode(env={"MR_MEM_TRUESPAN_ALLOW_ONLINE_FALLBACK": "1"})
        == "online_llm"
    )
    assert (
        _resolve_add_fallback_mode(env={"MR_MEM_TRUESPAN_ALLOW_ONLINE_FALLBACK": "0"})
        == "pending"
    )
    assert (
        _resolve_add_fallback_mode(env={"MR_MEM_TRUESPAN_ADD_FALLBACK_MODE": "deterministic"})
        == "deterministic"
    )
    assert (
        _resolve_add_fallback_mode(env={"MR_MEM_TRUESPAN_ADD_FALLBACK_MODE": "online_llm"})
        == "online_llm"
    )
    with pytest.raises(ValueError):
        _resolve_add_fallback_mode(env={"MR_MEM_TRUESPAN_ADD_FALLBACK_MODE": "invalid_mode"})


def test_tenant_pool_from_env_preserves_decoupled_fallback_and_sleep_llm(tmp_path: Path) -> None:
    """TenantTrueSpanPool forwards decoupled fallback/sleep settings in per_user mode."""
    env = {
        "MR_MEM_DATA_DIR": str(tmp_path / "pool_data"),
        "MR_MEM_TENANT_ISOLATION": "per_user",
        "MR_MEM_TRUESPAN_COMPILER_MODEL": "gpt-4o-mini",
        "MR_MEM_TRUESPAN_COMPILER_URL": "http://127.0.0.1:8700/v1",
        "MR_MEM_TRUESPAN_COMPILER_API_KEY": "unused-comp-key",
        "MR_MEM_TRUESPAN_SLEEP_LLM_MODEL": "deepseek-chat",
        "MR_MEM_TRUESPAN_SLEEP_LLM_URL": "http://127.0.0.1:8701/v1",
    }
    pool = TenantTrueSpanPool.from_env(env=env, encode_fn=_enc)
    try:
        assert pool.add_fallback_mode == "pending"
        assert pool.sleep_llm_fn is not None
        assert pool.sleep_llm_model == "deepseek-chat"
        h = pool.health()
        assert h["add_fallback_mode"] == "pending"
        assert h["sleep_llm_configured"] is True
        assert h["sleep_llm_model"] == "deepseek-chat"
        assert h["span_dedup_enabled"] is True

        res = pool.add(
            {
                "user_id": "alice",
                "session_id": "s1",
                "request_id": "p1",
                "content": "测试多租户默认 pending 兜底且不触发外置编译器。",
            }
        )
        assert res["compiler_used"] == "pending_deferred"
        assert res["compiler_llm_calls"] == 0
    finally:
        pool.close()


# ---------------------------------------------------------------------------
# 3. Zero-LLM Legacy mrmem-vector -> TrueSpan Migration & Duplicate Cleanup
# ---------------------------------------------------------------------------


def test_zero_llm_migration_and_1215_1219_duplicate_span_cleanup_e2e(tmp_path: Path) -> None:
    """End-to-end zero-LLM backflow of aml-compiled-v1 + 12/15-12/19 duplicate-span cleanup."""
    # Step A: Seed target :8883-style TrueSpan DB with history + 12/15-12/19 sliding-window dups
    target_db = tmp_path / "mrmem_xiyue_8883.sqlite"
    svc = TrueSpanV41Service(
        sqlite_path=target_db,
        compile_profile="companion",
        encode_fn=_enc,
        vector_dim=256,
        span_dedup_enabled=False,  # Simulate pre-fix :8883 before span dedup existed!
    )
    # Pre-12/15 clean memory (including one text that also exists in :8880)
    svc.add(
        {
            "request_id": "pre-1",
            "user_id": "xiyue",
            "scope": "xiyue-pi",
            "session_id": "pi-sess-1",
            "messages": [
                {
                    "role": "user",
                    "timestamp": "2026-12-12T09:00:00Z",
                    "content": "我平时习惯晚上十一点前关掉主灯准备休息。",
                }
            ],
            "raw_compiler_output": (
                "ANALYSIS:\nM1.1 -> B1 | pre-existing preference\n\nJSON:\n"
                '[{"id":"B1","text":"用户习惯晚上十一点前关掉主灯准备休息",'
                '"standing":true,"facets":[],"after":[],"updates":[],"forgets":[],"contradicts":[]}]'
            ),
        }
    )
    # 12/16 first unique turn
    svc.add(
        {
            "request_id": "dec16-1",
            "user_id": "xiyue",
            "scope": "xiyue-pi",
            "session_id": "pi-sess-2",
            "messages": [
                {
                    "role": "user",
                    "timestamp": "2026-12-16T08:00:00Z",
                    "content": "这周四要去复查牙齿并顺路买无糖豆浆。",
                }
            ],
            "raw_compiler_output": (
                "ANALYSIS:\nM2.1 -> B1 | dental check\n\nJSON:\n"
                '[{"id":"B1","text":"用户计划周四去复查牙齿并顺路买无糖豆浆",'
                '"standing":false,"facets":[],"after":[],"updates":[],"forgets":[],"contradicts":[]}]'
            ),
        }
    )
    # 12/17 sliding-window pollution #1: 100% duplicate of M2.1 -> creates fully-duplicate SB N3
    svc.add(
        {
            "request_id": "dec17-dup-full",
            "user_id": "xiyue",
            "scope": "xiyue-pi",
            "session_id": "pi-sess-2",
            "messages": [
                {
                    "role": "user",
                    "timestamp": "2026-12-17T08:00:00Z",
                    "content": "这周四要去复查牙齿并顺路买无糖豆浆。",
                }
            ],
            "raw_compiler_output": (
                "ANALYSIS:\nM3.1 -> B1 | dup sliding window\n\nJSON:\n"
                '[{"id":"B1","text":"重复滑窗编译：用户计划周四去复查牙齿并买豆浆",'
                '"standing":false,"facets":[],"after":["N2"],"updates":[],"forgets":[],"contradicts":[]}]'
            ),
        }
    )
    # 12/18 sliding-window pollution #2: MIXED window containing duplicate M2.1 + unique new message
    svc.add(
        {
            "request_id": "dec18-dup-mixed",
            "user_id": "xiyue",
            "scope": "xiyue-pi",
            "session_id": "pi-sess-2",
            "messages": [
                {
                    "role": "user",
                    "timestamp": "2026-12-18T08:00:00Z",
                    "content": "这周四要去复查牙齿并顺路买无糖豆浆。",
                },
                {
                    "role": "user",
                    "timestamp": "2026-12-18T08:05:00Z",
                    "content": "医生说恢复得不错，下个月再做一次常规洗牙。",
                },
            ],
            "raw_compiler_output": (
                "ANALYSIS:\nM4.1, M5.1 -> B1 | mixed dup+new\n\nJSON:\n"
                '[{"id":"B1","text":"复查牙齿恢复良好并约定下个月做常规洗牙",'
                '"standing":false,"facets":[],"after":["N3"],"updates":[],"forgets":[],"contradicts":[]}]'
            ),
        }
    )
    assert len(svc.runtime.store.spans) == 5
    assert len(svc.runtime.store.blocks) == 4
    svc.close()

    # Step B: Build legacy :8880 mrmem-vector DB (multi-space dups, other scopes, post-12/13 rows)
    vector_db = tmp_path / "mrmem_vector_8880.sqlite"
    orig_quote = "我特别喜欢在阴雨天泡一壶岩茶看科幻小说。"
    orig_fp = hashlib.sha256(orig_quote.encode("utf-8")).hexdigest()
    source_db = tmp_path / "orig_sources.sqlite"
    with closing(sqlite3.connect(source_db)) as sconn:
        sconn.execute("CREATE TABLE messages (record_id TEXT, role TEXT, ts TEXT, content TEXT)")
        sconn.execute(
            "INSERT INTO messages VALUES ('rec-tea-1', 'user', '2026-12-14T15:00:00Z', ?)",
            (orig_quote,),
        )
        sconn.commit()

    legacy_rows = [
        # Already exists as active SB N1 in target -> should be skipped via SB text dedup
        _legacy_entry_row(
            "xiyue-pi",
            "memory",
            "old-dup-1",
            "用户习惯晚上十一点前关掉主灯准备休息",
            occurred_at="2026-12-12T09:00:00Z",
            standing=True,
            sources=[{"source_namespace": "pi-session", "session_id": "pi-sess-1"}],
        ),
        # New pre-12/13 entry (duplicated across two embedding spaces -> must import once!)
        _legacy_entry_row(
            "xiyue-pi",
            "memory",
            "old-pre-1",
            "用户长期偏爱低咖啡因乌龙茶且不加糖",
            occurred_at="2026-12-11T10:00:00Z",
            standing=True,
            sources=[{"source_namespace": "pi-session", "session_id": "pi-sess-old"}],
            space="space-a",
        ),
        _legacy_entry_row(
            "xiyue-pi",
            "memory",
            "old-pre-1",
            "用户长期偏爱低咖啡因乌龙茶且不加糖",
            occurred_at="2026-12-11T10:00:00Z",
            standing=True,
            sources=[{"source_namespace": "pi-session", "session_id": "pi-sess-old"}],
            space="space-b",
        ),
        # Post-12/13 incremental entry with verified original source quote
        _legacy_entry_row(
            "xiyue-pi",
            "memory",
            "inc-post-1",
            "用户喜欢在阴雨天泡岩茶并阅读科幻小说",
            occurred_at="2026-12-14T15:00:00Z",
            standing=True,
            sources=[
                {
                    "store_id": "xiyue-pi",
                    "source_namespace": "pi-session",
                    "session_id": "pi-sess-inc1",
                    "record_id": "rec-tea-1",
                    "fingerprint": orig_fp,
                }
            ],
        ),
        # Post-12/13 statebar-state incremental entry
        _legacy_entry_row(
            "xiyue-pi",
            "memory",
            "inc-statebar-2",
            "状态记录：夜间睡眠约七小时，清晨精神状态平稳（statebar）",
            occurred_at="2026-12-16T00:30:00Z",
            standing=False,
            sources=[
                {
                    "store_id": "statebar",
                    "source_namespace": "statebar-state",
                    "session_id": "xiyue-user",
                    "record_id": "st-991",
                }
            ],
        ),
        # Different scope -> MUST NOT be imported
        _legacy_entry_row(
            "other-agent",
            "memory",
            "other-1",
            "其他助手私有记忆不应混入溪月伴侣库",
            occurred_at="2026-12-15T12:00:00Z",
        ),
        # Different kind -> MUST NOT be imported
        _legacy_entry_row(
            "xiyue-pi",
            "memory",
            "raw-kind-1",
            "非 aml-compiled-v1 原始记录不应迁移",
            kind="raw-log-v0",
            occurred_at="2026-12-15T12:00:00Z",
        ),
    ]
    _create_legacy_vector_db(vector_db, legacy_rows)

    # Verify read_mrmem_vector_entries filters & deduplicates spaces cleanly
    entries = read_mrmem_vector_entries(
        vector_db,
        scope="xiyue-pi",
        collection="memory",
        source_db=source_db,
    )
    assert [e["raw_id"] for e in entries] == [
        "old-pre-1",
        "old-dup-1",
        "inc-post-1",
        "inc-statebar-2",
    ]
    tea_entry = next(e for e in entries if e["raw_id"] == "inc-post-1")
    assert tea_entry["span_text"] == orig_quote

    # Step C: Dry-run must NOT modify target_db
    bytes_before = target_db.read_bytes()
    dry_report = migrate_mrmem_vector_to_truespan(
        vector_db,
        target_db,
        scope="xiyue-pi",
        collection="memory",
        source_db=source_db,
        cleanup_dups_since="2026-12-15",
        cleanup_dups_until="2026-12-19",
        dry_run=True,
    )
    assert dry_report["dry_run"] is True
    assert dry_report["llm_calls"] == 0
    assert dry_report["cleanup_report"]["duplicate_spans_removed"] == 2
    assert dry_report["cleanup_report"]["duplicate_sbs_removed"] == 1
    assert dry_report["cleanup_report"]["trimmed_sbs"] == 1
    assert dry_report["source_entries_total"] == 4
    assert dry_report["migrated_count"] == 3
    assert dry_report["skipped_existing_sb_text"] == 1
    assert target_db.read_bytes() == bytes_before

    # Step D: Real zero-LLM migration + 12/15-12/19 cleanup + backup + local vector recomputation
    backup_file = tmp_path / "pre_migrate_backup.sqlite"
    report = migrate_mrmem_vector_to_truespan(
        vector_db,
        target_db,
        scope="xiyue-pi",
        collection="memory",
        source_db=source_db,
        cleanup_dups_since="2026-12-15",
        cleanup_dups_until="2026-12-19",
        encode_fn=_enc,
        encoder_id="BAAI/bge-small-zh-v1.5",
        reembed_all=True,
        backup_path=backup_file,
    )
    assert backup_file.is_file()
    assert report["llm_calls"] == 0
    assert report["integrity_ok"] is True
    assert report["cleanup_report"]["duplicate_spans_removed"] == 2
    assert report["cleanup_report"]["duplicate_sbs_removed"] == 1
    assert report["cleanup_report"]["trimmed_sbs"] == 1
    assert report["migrated_count"] == 3
    assert report["skipped_existing_sb_text"] == 1
    assert report["reembed_report"]["encoder_id"] == "BAAI/bge-small-zh-v1.5"
    assert report["reembed_report"]["llm_calls"] == 0

    # Verify DB tables: mode='migration', bind_origin='migration', after-bridge N4->N2 intact
    repo = SQLiteTrueSpanRepository(target_db)
    store_after, _ = repo.load_store()
    # Original 5 spans - 2 dup spans + 3 migrated spans = 6 spans
    assert len(store_after.spans) == 6
    # Original 4 SBs - 1 dup SB + 3 migrated SBs = 6 SBs
    assert len(store_after.blocks) == 6
    # Mixed SB N4 was trimmed to 1 unique surviving span and bridged after->N2 (skipping removed N3)
    sb_n4 = store_after.block_by_id["N4"]
    assert len(sb_n4.spans) == 1
    assert "N2" in sb_n4.after
    assert "N3" not in sb_n4.after

    with closing(repo._connect()) as conn:
        mig_commits = conn.execute(
            "SELECT mode FROM window_commits WHERE mode = 'migration';"
        ).fetchall()
        assert len(mig_commits) >= 2  # dedup audit + migration import
        mig_binds = conn.execute(
            "SELECT COUNT(*) AS c FROM sb_span_bindings WHERE bind_origin = 'migration';"
        ).fetchone()["c"]
        assert int(mig_binds) >= 3

    # Step E: Re-running migration is 100% idempotent
    report2 = migrate_mrmem_vector_to_truespan(
        vector_db,
        target_db,
        scope="xiyue-pi",
        collection="memory",
        source_db=source_db,
        cleanup_dups_since="2026-12-15",
        cleanup_dups_until="2026-12-19",
        encode_fn=_enc,
        encoder_id="BAAI/bge-small-zh-v1.5",
        reembed_all=False,
    )
    assert report2["cleanup_report"]["duplicate_spans_removed"] == 0
    assert report2["migrated_count"] == 0
    assert report2["skipped_already_migrated"] == 3
    assert report2["skipped_existing_sb_text"] == 1
    assert report2["integrity_ok"] is True

    # Step F: Re-open TrueSpanV41Service -> 0 startup re-encode, search finds migrated standing,
    # and new add() advances msg_idx cleanly without colliding!
    svc_post = TrueSpanV41Service(
        sqlite_path=target_db,
        compile_profile="companion",
        encode_fn=_enc,
        encoder_id="BAAI/bge-small-zh-v1.5",
        vector_dim=256,
    )
    assert svc_post.startup_encode_calls == 0
    sres = svc_post.search(
        {"user_id": "xiyue", "scope": "xiyue-pi", "query": "阴雨天泡岩茶科幻小说"}
    )
    assert any("岩茶" in s["text"] for s in sres["summaries"])
    # Non-woken standing block emits compact stem ONLY (zero raw quote stuffing); opt-out hides it
    for st in sres.get("standing_blocks", []):
        if "乌龙茶" in st["text"]:
            assert st["spans"] == []
    sres_optout = svc_post.search(
        {
            "user_id": "xiyue",
            "scope": "xiyue-pi",
            "query": "阴雨天泡岩茶科幻小说",
            "allow_tier_c_standing": False,
        }
    )
    assert not any("乌龙茶" in st["text"] for st in sres_optout.get("standing_blocks", []))
    sres_oolong = svc_post.search(
        {"user_id": "xiyue", "scope": "xiyue-pi", "query": "平时长期偏爱喝什么乌龙茶"}
    )
    assert any("乌龙茶" in st["text"] for st in sres_oolong.get("standing_blocks", []))

    add_after = svc_post.add(
        {
            "request_id": "post-mig-1",
            "user_id": "xiyue",
            "scope": "xiyue-pi",
            "session_id": "pi-sess-new",
            "content": "迁移完成后继续正常记录新的日程安排。",
        }
    )
    assert add_after["status"] == "committed"
    assert add_after["span_count"] == 1
    assert all(v == 0 for v in svc_post.repo.verify_integrity().values())
    svc_post.close()


def test_cleanup_duplicate_spans_direct_and_date_window(tmp_path: Path) -> None:
    """cleanup_duplicate_spans preserves duplicates outside date filter and cleans inside."""
    db_path = tmp_path / "cleanup_window.sqlite"
    svc = TrueSpanV41Service(
        sqlite_path=db_path,
        compile_profile="companion",
        encode_fn=_enc,
        vector_dim=256,
        span_dedup_enabled=False,
        add_fallback_mode="deterministic",
    )
    text = "每天晚饭后散步三十分钟保持习惯。"
    for rid, ts in (
        ("r1", "2026-12-10T10:00:00Z"),
        ("r2", "2026-12-12T10:00:00Z"),  # outside 12/15-12/19
        ("r3", "2026-12-17T10:00:00Z"),  # inside 12/15-12/19
    ):
        svc.add(
            {
                "request_id": rid,
                "session_id": "sw1",
                "messages": [{"role": "user", "timestamp": ts, "content": text}],
            }
        )
    svc.close()

    rep = cleanup_duplicate_spans(
        db_path,
        since_ts="2026-12-15",
        until_ts="2026-12-19",
    )
    assert rep["duplicate_spans_removed"] == 1
    assert rep["duplicate_sbs_removed"] == 1
    assert rep["remaining_spans"] == 2
    assert rep["integrity_ok"] is True


def test_migration_cli_script_end_to_end(tmp_path: Path) -> None:
    """Verify migrate_mrmem_vector_to_truespan.py CLI in dry-run, migrate, and cleanup-only."""
    vector_db = tmp_path / "cli_vec.sqlite"
    target_db = tmp_path / "cli_target.sqlite"
    _create_legacy_vector_db(
        vector_db,
        [
            _legacy_entry_row(
                "xiyue-pi",
                "memory",
                "cli-1",
                "命令行迁移测试：用户偏好清晨六点半慢跑三公里",
                occurred_at="2026-12-15T06:30:00Z",
                standing=True,
                sources=[{"source_namespace": "pi-session", "session_id": "cli-s1"}],
            )
        ],
    )
    script = Path(__file__).resolve().parents[1] / "scripts" / "migrate_mrmem_vector_to_truespan.py"

    # Dry-run
    p_dry = subprocess.run(
        [
            sys.executable,
            str(script),
            "--vector-db",
            str(vector_db),
            "--target-sqlite",
            str(target_db),
            "--scope",
            "xiyue-pi",
            "--collection",
            "memory",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    out_dry = json.loads(p_dry.stdout)
    assert out_dry["dry_run"] is True
    assert out_dry["migrated_count"] == 1

    # Real run with ngram encoder
    p_run = subprocess.run(
        [
            sys.executable,
            str(script),
            "--vector-db",
            str(vector_db),
            "--target-sqlite",
            str(target_db),
            "--scope",
            "xiyue-pi",
            "--collection",
            "memory",
            "--encoder",
            "ngram",
            "--ngram-dim",
            "256",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    out_run = json.loads(p_run.stdout)
    assert out_run["migrated_count"] == 1
    assert out_run["llm_calls"] == 0
    assert out_run["integrity_ok"] is True

    # Cleanup-only mode
    p_clean = subprocess.run(
        [
            sys.executable,
            str(script),
            "--target-sqlite",
            str(target_db),
            "--cleanup-only",
            "--cleanup-all-dups",
            "--encoder",
            "none",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    out_clean = json.loads(p_clean.stdout)
    assert out_clean["duplicate_spans_removed"] == 0
    assert out_clean["integrity_ok"] is True


def test_http_v1_memory_add_span_dedup_and_health(tmp_path: Path) -> None:
    """Verify HTTP /v1/memory/add span dedup and /health decoupled configuration fields."""
    pool = TenantTrueSpanPool(
        data_dir=tmp_path / "http_data",
        tenant_isolation="shared",
        compile_profile="companion",
        encode_fn=_enc,
        vector_dim=256,
        add_fallback_mode="deterministic",
        sleep_llm_fn=None,
    )
    cfg = RuntimeConfig(
        data_dir=tmp_path / "http_data",
        compiler={"type": "command", "argv": ["true"]},
        host="127.0.0.1",
        port=0,
        engine_mode="truespan_v41",
    )
    auth = PrincipalAuthPolicy(auth_token="tok-test-http", host="127.0.0.1")
    server = _Server(
        (cfg.host, cfg.port),
        make_handler(None, "tok-test-http", truespan_service=pool, auth_policy=auth),
    )
    port = server.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()

    def _req(method: str, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Authorization": "Bearer tok-test-http"}
        if data is not None:
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(base_url + path, data=data, headers=headers, method=method)
        with urllib.request.urlopen(req, timeout=10) as resp:
            return json.loads(resp.read().decode("utf-8"))

    try:
        r1 = _req(
            "POST",
            "/v1/memory/add",
            {
                "request_id": "http-1",
                "session_id": "hs1",
                "messages": [{"role": "user", "content": "HTTP 滑动窗口第一条消息测试内容。"}],
            },
        )
        assert r1["status"] == "committed"
        assert r1["compiler_used"] == "deterministic"
        assert r1["span_count"] == 1

        # Overlapping sliding window over HTTP -> only new message committed
        r2 = _req(
            "POST",
            "/v1/memory/add",
            {
                "request_id": "http-2",
                "session_id": "hs1",
                "messages": [
                    {"role": "user", "content": "HTTP 滑动窗口第一条消息测试内容。"},
                    {"role": "user", "content": "HTTP 滑动窗口第二条新增消息内容。"},
                ],
            },
        )
        assert r2["status"] == "committed"
        assert r2["span_count"] == 1
        assert r2["deduped_span_count"] == 1

        h = _req("GET", "/health")
        assert h["add_fallback_mode"] == "deterministic"
        assert h["span_dedup_enabled"] is True
        assert h["sleep_llm_configured"] is False
        assert h["proposal_telemetry"]["deduped_spans_total"] == 1
    finally:
        server.shutdown()
        server.server_close()
        th.join(timeout=5)
        pool.close()


def test_span_dedup_key_normalization() -> None:
    assert span_content_sha256("hello\r\nworld ") == span_content_sha256("  hello\nworld")
    assert span_dedup_key(" s1 ", "user", "abc") == span_dedup_key("s1", "user", "abc\n")
    assert span_dedup_key("s1", "user", "abc") != span_dedup_key("s2", "user", "abc")
    assert span_dedup_key("s1", "user", "abc") != span_dedup_key("s1", "assistant", "abc")


def test_sleep_llm_primary_and_fallback_chain_with_egress_scrub(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify MR_MEM_TRUESPAN_SLEEP_LLM_* -> MR_MEM_TRUESPAN_SLEEP_LLM_FALLBACK_* chain."""
    import httpx

    calls: list[dict[str, Any]] = []
    mode = {"primary_ok": True}

    class _FakeResp:
        def __init__(self, status_code: int, payload: dict[str, Any]) -> None:
            self.status_code = status_code
            self._payload = payload
            self.text = json.dumps(payload, ensure_ascii=False)

        def json(self) -> dict[str, Any]:
            return self._payload

    class _FakeClient:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

        def __enter__(self) -> _FakeClient:
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

        def post(self, url: str, *, headers: dict[str, str], json: dict[str, Any]) -> _FakeResp:
            calls.append({"url": url, "headers": dict(headers), "json": json})
            if ":8892/internal/llm/chat/completions" in url:
                if mode["primary_ok"]:
                    return _FakeResp(
                        200,
                        {"choices": [{"message": {"content": "PRIMARY_OK"}}]},
                    )
                return _FakeResp(502, {"error": {"message": "subscription quota exhausted"}})
            if ":8700/p/deepseek/chat/completions" in url:
                return _FakeResp(
                    200,
                    {"choices": [{"message": {"content": "FALLBACK_DEEPSEEK_OK"}}]},
                )
            return _FakeResp(404, {"error": "unexpected url"})

    monkeypatch.setattr(httpx, "Client", _FakeClient)

    env = {
        "MR_MEM_TRUESPAN_SLEEP_LLM_PROVIDER": "openai",
        "MR_MEM_TRUESPAN_SLEEP_LLM_URL": "http://198.51.100.10:8892/internal/llm",
        "MR_MEM_TRUESPAN_SLEEP_LLM_MODEL": "google-ai-ultra/gemini-4-hydrogen-low",
        "MR_MEM_TRUESPAN_SLEEP_LLM_API_KEY": "tok-internal-sub",
        "MR_MEM_TRUESPAN_SLEEP_LLM_FALLBACK_PROVIDER": "deepseek",
        "MR_MEM_TRUESPAN_SLEEP_LLM_FALLBACK_URL": "http://198.51.100.10:8700/p/deepseek",
        "MR_MEM_TRUESPAN_SLEEP_LLM_FALLBACK_MODEL": "deepseek-flash",
        "MR_MEM_TRUESPAN_SLEEP_LLM_FALLBACK_API_KEY": "tok-consumer-xiyue",
        "MR_MEM_TRUESPAN_SCRUB_EGRESS": "1",
        "MR_MEM_TRUESPAN_REDACT_PII": "1",
    }
    fn, model_label = _make_sleep_llm(env)
    assert fn is not None
    assert model_label == "google-ai-ultra/gemini-4-hydrogen-low (fallback: deepseek-flash)"

    prompt = (
        "Static instructions\n<!-- STATIC_SYSTEM_PREFIX_END -->\n"
        "User phone 13812345678 and secret sk-1234567890abcdef1234567890"
    )

    # 1. Primary succeeds -> fallback is NOT called, and egress scrubbing applies on proxy URL
    out1 = fn(prompt)
    assert out1 == "PRIMARY_OK"
    assert len(calls) == 1
    assert calls[0]["url"] == "http://198.51.100.10:8892/internal/llm/chat/completions"
    assert calls[0]["headers"]["Authorization"] == "Bearer tok-internal-sub"
    sent_primary = json.dumps(calls[0]["json"], ensure_ascii=False)
    assert "sk-1234567890abcdef1234567890" not in sent_primary
    assert "13812345678" not in sent_primary

    # 2. Primary fails (502) -> automatically falls back to DeepSeek, also egress-scrubbed
    calls.clear()
    mode["primary_ok"] = False
    out2 = fn(prompt)
    assert out2 == "FALLBACK_DEEPSEEK_OK"
    assert len(calls) == 2
    assert calls[0]["url"] == "http://198.51.100.10:8892/internal/llm/chat/completions"
    assert calls[1]["url"] == "http://198.51.100.10:8700/p/deepseek/chat/completions"
    assert calls[1]["headers"]["Authorization"] == "Bearer tok-consumer-xiyue"
    assert calls[1]["json"]["model"] == "deepseek-flash"
    sent_fallback = json.dumps(calls[1]["json"], ensure_ascii=False)
    assert "sk-1234567890abcdef1234567890" not in sent_fallback
    assert "13812345678" not in sent_fallback
