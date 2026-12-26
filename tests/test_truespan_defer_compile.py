"""Tests for two-stage `defer_compile` fast WAL span persistence & default decision_mode='off'."""

from __future__ import annotations

import json
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mr_mem_aml.config import RuntimeConfig
from mr_mem_aml.server import build_truespan_v41_server
from mr_mem_aml.truespan.decision_filter import GeminiDecisionConfig
from mr_mem_aml.truespan.service import TrueSpanV41Service
from mr_mem_aml.truespan.tenant_pool import TenantTrueSpanPool

REPO_ROOT = Path(__file__).resolve().parents[1]


def _hash_encode(texts: list[str], dim: int = 64) -> np.ndarray:
    if not texts:
        return np.zeros((0, dim), dtype=np.float32)
    out = np.zeros((len(texts), dim), dtype=np.float32)
    for idx, txt in enumerate(texts):
        s = (txt or "").lower()
        for i in range(max(1, len(s) - 1)):
            tok = s[i : i + 2]
            out[idx, hash(tok) % dim] += 1.0
        norm = float(np.linalg.norm(out[idx]))
        if norm > 1e-9:
            out[idx] /= norm
    return out


def _http_post(
    url: str,
    payload: dict[str, Any],
    *,
    token: str = "dev-tok",
    timeout: float = 10.0,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        method="POST",
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def _make_valid_compiler_output(span_ids: list[str], summary_text: str) -> str:
    joined = ", ".join(span_ids)
    blocks = [
        {
            "id": "B1",
            "text": summary_text,
            "standing": False,
            "facets": ["部署配置"],
            "after": [],
            "updates": [],
            "forgets": [],
        }
    ]
    return (
        f"ANALYSIS:\n{joined} -> B1 | background deferred compile\n\n"
        f"JSON:\n{json.dumps(blocks, ensure_ascii=False)}"
    )


def test_defer_compile_fast_persist_under_blocking_compiler_and_immediate_session_search(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With a blocked online compiler, `defer_compile=True` returns in milliseconds and
    newly written verbatim spans are immediately 100% recallable via `session_search`."""
    gate = threading.Event()
    compiler_entered = threading.Event()
    compiler_calls: list[str] = []

    def _blocking_compiler(prompt: str) -> str:
        compiler_calls.append(prompt)
        compiler_entered.set()
        gate.wait(timeout=15.0)
        win_section = prompt.split("## WINDOW_SPANS", 1)[-1]
        sids = list(dict.fromkeys(re.findall(r"\bM\d+\.\d+\b", win_section)))
        return _make_valid_compiler_output(
            sids,
            "用户确认灰度发布使用 --canary-weight=15 --drain-timeout=45s 并保留本地热尾验证",
        )

    db_path = tmp_path / "defer_http.sqlite"
    svc = TrueSpanV41Service(
        sqlite_path=db_path,
        compile_profile="work",
        encode_fn=_hash_encode,
        vector_dim=64,
        compile_fn=_blocking_compiler,
        compiler_model="mock-slow-compiler",
    )
    monkeypatch.setenv("TEST_DEFER_TOK", "tok-defer")
    cfg = RuntimeConfig(
        data_dir=tmp_path,
        compiler={"type": "command", "argv": ["true"]},
        host="127.0.0.1",
        port=0,
        engine_mode="truespan_v41",
        auth_token_env="TEST_DEFER_TOK",
    )
    httpd, _ = build_truespan_v41_server(cfg, service=svc)
    port = httpd.server_address[1]
    base = f"http://127.0.0.1:{port}"
    srv_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    srv_thread.start()

    try:
        msgs = [
            {
                "role": "user",
                "speaker": "Jason",
                "timestamp": "2026-12-18T10:00:00Z",
                "content": (
                    "灰度命令参数记得固定为 --canary-weight=15 --drain-timeout=45s，别改错。"
                ),
            },
            {
                "role": "assistant",
                "speaker": "Xiyue",
                "timestamp": "2026-12-18T10:00:12Z",
                "content": "明白，已记录灰度参数 --canary-weight=15 与 --drain-timeout=45s。",
            },
        ]
        t0 = time.monotonic()
        st, res = _http_post(
            f"{base}/v1/memory/add",
            {
                "user_id": "jason",
                "session_id": "sess-compact-01",
                "defer_compile": True,
                "messages": msgs,
            },
            token="tok-defer",
        )
        elapsed_ms = (time.monotonic() - t0) * 1000.0

        assert st == 200
        # Fast WAL commit returns immediately without waiting on the blocked compiler
        assert elapsed_ms < 500.0, f"defer_compile add took too long: {elapsed_ms:.1f}ms"
        assert res["status"] == "committed"
        assert res["deferred_compile"] is True
        assert res["compile_status"] == "queued"
        assert res["compiler_llm_calls"] == 0
        assert res["touched_ids"] == []
        assert len(res["span_ids"]) >= 2
        assert len(res["msg_range"]) == 2
        assert res["msg_range"][0] == "M1"
        assert res["msg_range"][1] == "M2"

        # Wait until background compiler actually blocks on `gate`
        assert compiler_entered.wait(timeout=3.0)
        assert not gate.is_set()

        # While compiler is STILL blocked, session_search immediately recalls verbatim flags
        st_ss, ss = _http_post(
            f"{base}/v1/memory/session_search",
            {
                "user_id": "jason",
                "session_id": "sess-compact-01",
                "query": "--canary-weight=15",
                "match_mode": "literal",
                "context_turns": 1,
            },
            token="tok-defer",
        )
        assert st_ss == 200
        assert len(ss["windows"]) == 1
        joined_text = "\n".join(t["text"] for t in ss["windows"][0]["turns"])
        assert "--canary-weight=15" in joined_text
        assert "--drain-timeout=45s" in joined_text

        # Idempotent replay returns duplicate_replayed with exact span_ids & msg_range
        st_dup, dup = _http_post(
            f"{base}/v1/memory/add",
            {
                "user_id": "jason",
                "session_id": "sess-compact-01",
                "defer_compile": True,
                "messages": msgs,
            },
            token="tok-defer",
        )
        assert st_dup == 200
        assert dup["status"] == "duplicate_replayed"
        assert dup["span_ids"] == res["span_ids"]
        assert dup["msg_range"] == res["msg_range"]

        # Unblock slow compiler and verify Stage-2 finishes cleanly with 0 duplicate spans
        gate.set()
        drain_res = svc.drain_deferred_compile(timeout=10.0)
        assert drain_res["idle"] is True
        assert drain_res["remaining_pending"] == 0
        assert len(compiler_calls) == 1
        assert len(svc.runtime.store.spans) == len(res["span_ids"])
        assert len(svc.runtime.store.blocks) == 1
        assert all(v == 0 for v in svc.repo.verify_integrity().values())

        # Restart hydration: precomputed span + SB vectors hydrate with 0 startup re-encodes
        svc.close()
        reloaded = TrueSpanV41Service(
            sqlite_path=db_path,
            compile_profile="work",
            encode_fn=_hash_encode,
            vector_dim=64,
        )
        try:
            assert reloaded.startup_encode_calls == 0
            assert len(reloaded.runtime.store.spans) == len(res["span_ids"])
            assert len(reloaded.runtime.store.blocks) == 1
            assert all(v == 0 for v in reloaded.repo.verify_integrity().values())
        finally:
            reloaded.close()
    finally:
        gate.set()
        httpd.shutdown()
        httpd.server_close()
        svc.close()


def test_defer_compile_does_not_block_behind_foreground_online_compile(tmp_path: Path) -> None:
    """Even when a foreground `defer_compile=False` request is blocked inside `compile_fn`,
    concurrent `defer_compile=True` pre-flush finishes in ms with disjoint `msg_idx`."""
    fg_entered = threading.Event()
    fg_release = threading.Event()

    def _compiler(prompt: str) -> str:
        win_section = prompt.split("## WINDOW_SPANS", 1)[-1]
        sids = list(dict.fromkeys(re.findall(r"\bM\d+\.\d+\b", win_section)))
        if "FOREGROUND_SLOW_MARKER" in prompt:
            fg_entered.set()
            fg_release.wait(timeout=15.0)
            return _make_valid_compiler_output(
                sids,
                "前台慢编译任务记录了 FOREGROUND_SLOW_MARKER 配置状态",
            )
        return _make_valid_compiler_output(
            sids,
            "后台快落盘任务记录了 PREFLUSH_FAST_MARKER 折叠原话",
        )

    svc = TrueSpanV41Service(
        sqlite_path=tmp_path / "concurrent.sqlite",
        compile_profile="work",
        encode_fn=_hash_encode,
        vector_dim=64,
        compile_fn=_compiler,
    )
    fg_result: dict[str, Any] = {}
    fg_error: list[Exception] = []

    def _run_fg() -> None:
        try:
            fg_result.update(
                svc.add(
                    {
                        "user_id": "jason",
                        "session_id": "sess-fg",
                        "messages": [
                            {
                                "role": "user",
                                "content": (
                                    "记录 FOREGROUND_SLOW_MARKER 模拟正在编译的常规轮次。"
                                ),
                                "timestamp": "2026-12-18T11:00:00Z",
                            }
                        ],
                    }
                )
            )
        except Exception as exc:  # noqa: BLE001
            fg_error.append(exc)

    fg_thread = threading.Thread(target=_run_fg, daemon=True)
    fg_thread.start()
    try:
        assert fg_entered.wait(timeout=3.0)

        t0 = time.monotonic()
        fast_res = svc.add(
            {
                "user_id": "jason",
                "session_id": "sess-compact",
                "messages": [
                    {
                        "role": "user",
                        "content": "折叠前快落盘 PREFLUSH_FAST_MARKER 必须立刻落盘不排队。",
                        "timestamp": "2026-12-18T11:00:05Z",
                    }
                ],
            },
            defer_compile=True,
        )
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        assert elapsed_ms < 250.0, f"Concurrent defer_compile blocked: {elapsed_ms:.1f}ms"
        assert fast_res["status"] == "committed"
        assert fast_res["deferred_compile"] is True

        # Immediately recallable while foreground compile is STILL blocked
        ss = svc.session_search(
            {"user_id": "jason", "query": "PREFLUSH_FAST_MARKER", "match_mode": "literal"}
        )
        assert len(ss["windows"]) == 1

        fg_release.set()
        fg_thread.join(timeout=10.0)
        assert not fg_error
        assert fg_result["status"] == "committed"
        assert set(fg_result["span_ids"]).isdisjoint(set(fast_res["span_ids"]))

        drain = svc.drain_deferred_compile(timeout=10.0)
        assert drain["idle"] is True
        assert drain["remaining_pending"] == 0
        assert all(v == 0 for v in svc.repo.verify_integrity().values())
    finally:
        fg_release.set()
        fg_thread.join(timeout=5.0)
        svc.close()


def test_defer_compile_without_online_compiler_persists_across_restart_and_settles_on_sleep(
    tmp_path: Path,
) -> None:
    """When `compile_fn is None` and `defer_compile=True`, Stage 1 persists raw spans in ms
    (`pending_batch`), survives restart, stays searchable, and settles cleanly on `sleep()`."""
    db_path = tmp_path / "no_llm_defer.sqlite"
    svc = TrueSpanV41Service(
        sqlite_path=db_path,
        compile_profile="companion",
        encode_fn=_hash_encode,
        vector_dim=64,
        compile_fn=None,
    )
    res = svc.add(
        {
            "user_id": "jason",
            "session_id": "sess-batch",
            "defer_compile": True,
            "messages": [
                {
                    "role": "user",
                    "content": "记得明早九点把冷链样本编号 COLD-9918 发给实验室。",
                    "timestamp": "2026-12-18T12:00:00Z",
                },
                {
                    "role": "assistant",
                    "content": "好的，已记下冷链样本编号 COLD-9918，明早九点发实验室。",
                    "timestamp": "2026-12-18T12:00:08Z",
                },
            ],
        }
    )
    assert res["status"] == "committed"
    assert res["deferred_compile"] is True
    assert res["compile_status"] == "pending_batch"
    assert res["touched_ids"] == []
    assert res["msg_range"] == ["M1", "M2"]
    assert svc.health()["deferred_compile"]["pending_persisted"] == 1

    ss1 = svc.session_search(
        {"user_id": "jason", "query": "COLD-9918", "match_mode": "literal"}
    )
    assert len(ss1["windows"]) == 1
    svc.close()

    # Restart before sleep: pending job survives in SQLite schema_meta; without an LLM compiler
    # sleep() keeps spans in pending_span_ids (0 fake SBs), then settles once sleep_llm_fn runs.
    svc2 = TrueSpanV41Service(
        sqlite_path=db_path,
        compile_profile="companion",
        encode_fn=_hash_encode,
        vector_dim=64,
        compile_fn=None,
    )
    try:
        assert svc2.health()["deferred_compile"]["pending_persisted"] == 1
        sleep_no_llm = svc2.sleep({})
        assert sleep_no_llm["healthy"] is True
        assert sleep_no_llm["deferred_compile"]["compiled_windows"] == 0
        assert sleep_no_llm["deferred_compile"]["remaining_pending"] == 1
        assert len(svc2.runtime.store.blocks) == 0

        svc2.sleep_llm_fn = lambda _p: json.dumps(
            {
                "blocks": [
                    {
                        "id": "B1",
                        "spans": ["M1", "M2"],
                        "text": "用户提醒助手明早将冷链样本编号 COLD-9918 发送给实验室",
                    }
                ],
                "carry_from": None,
            },
            ensure_ascii=False,
        )
        sleep_res = svc2.sleep({})
        assert sleep_res["healthy"] is True
        assert sleep_res["deferred_compile"]["compiled_windows"] == 1
        assert sleep_res["deferred_compile"]["remaining_pending"] == 0
        assert len(svc2.runtime.store.blocks) == 1
        assert len(svc2.runtime.store.spans) == len(res["span_ids"])
        assert all(v == 0 for v in svc2.repo.verify_integrity().values())
    finally:
        svc2.close()


def test_tenant_pool_defer_compile_and_invalid_type_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`TenantTrueSpanPool` supports `defer_compile=True` and HTTP rejects non-bool values."""
    monkeypatch.setenv("TEST_POOL_DEFER_TOK", "pool-tok")
    pool = TenantTrueSpanPool(
        data_dir=tmp_path / "pool",
        tenant_isolation="per_user",
        compile_profile="companion",
        encode_fn=_hash_encode,
        vector_dim=64,
        compile_fn=None,
    )
    cfg = RuntimeConfig(
        data_dir=tmp_path / "pool",
        compiler={"type": "command", "argv": ["true"]},
        host="127.0.0.1",
        port=0,
        engine_mode="truespan_v41",
        tenant_isolation="per_user",
        auth_token_env="TEST_POOL_DEFER_TOK",
    )
    httpd, _ = build_truespan_v41_server(cfg, service=pool)
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    try:
        st_bad, err_body = _http_post(
            f"{base}/v1/memory/add",
            {
                "user_id": "alice",
                "session_id": "s1",
                "defer_compile": "yes",
                "messages": [{"role": "user", "content": "invalid bool test"}],
            },
            token="pool-tok",
        )
        assert st_bad == 400
        assert "defer_compile" in str(err_body.get("error", ""))

        st_ok, ok_body = _http_post(
            f"{base}/v1/memory/add",
            {
                "user_id": "alice",
                "session_id": "s1",
                "defer_compile": True,
                "messages": [
                    {
                        "role": "user",
                        "content": "租户隔离快落盘校验口令 TENANT-FAST-7721。",
                        "timestamp": "2026-12-18T13:00:00Z",
                    }
                ],
            },
            token="pool-tok",
        )
        assert st_ok == 200
        assert ok_body["deferred_compile"] is True
        assert ok_body["msg_range"] == ["M1", "M1"]

        st_ss, ss = _http_post(
            f"{base}/v1/memory/session_search",
            {
                "user_id": "alice",
                "query": "TENANT-FAST-7721",
                "match_mode": "literal",
            },
            token="pool-tok",
        )
        assert st_ss == 200
        assert len(ss["windows"]) == 1
    finally:
        httpd.shutdown()
        httpd.server_close()
        pool.close()


def test_defer_compile_stage1_under_50ms_sync_hot_tail_indexing_and_blocked_compiler(
    tmp_path: Path,
) -> None:
    """Prove Stage-1 fast WAL persist stays < 50ms with 0 LLM calls, synchronously indexes hot-tail
    span vectors + token_df in a single batch, and makes Turn-0 /search 100% recallable."""
    gate = threading.Event()
    encode_calls: list[int] = []

    def _tracked_local_encode(texts: list[str]) -> np.ndarray:
        encode_calls.append(len(texts))
        return _hash_encode(texts, dim=64)

    def _blocked_compile(prompt: str) -> str:
        gate.wait(timeout=10.0)
        win_section = prompt.split("## WINDOW_SPANS", 1)[-1]
        sids = list(dict.fromkeys(re.findall(r"\bM\d+\.\d+\b", win_section)))
        return _make_valid_compiler_output(
            sids,
            "用户确认本地快落盘压测参数为 FAST_WAL_LATENCY_GUARD_42 且零阻塞",
        )

    svc = TrueSpanV41Service(
        sqlite_path=tmp_path / "fast50ms.sqlite",
        compile_profile="work",
        encode_fn=_tracked_local_encode,
        vector_dim=64,
        compile_fn=_blocked_compile,
    )
    try:
        # Warm up SQLite schema/file handle + readout cache before timing Stage 1
        _ = svc.health()
        _ = svc.runtime.readout()
        encode_calls.clear()
        t0 = time.monotonic()
        res = svc.add(
            {
                "user_id": "jason",
                "session_id": "sess-latency",
                "defer_compile": True,
                "messages": [
                    {
                        "role": "user",
                        "timestamp": "2026-12-18T14:00:00Z",
                        "content": "验证参数 FAST_WAL_LATENCY_GUARD_42 必须在 50ms 内落盘。",
                    },
                    {
                        "role": "assistant",
                        "timestamp": "2026-12-18T14:00:03Z",
                        "content": "已确认 FAST_WAL_LATENCY_GUARD_42 快落盘路径无阻塞。",
                    },
                ],
            }
        )
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        assert res["status"] == "committed"
        assert res["deferred_compile"] is True
        assert res["compiler_llm_calls"] == 0
        assert res["msg_range"] == ["M1", "M2"]
        # Single memoized batch encode for Stage-1 hot-tail vector persistence (0 duplicate!)
        assert encode_calls == [2]
        assert elapsed_ms < 50.0, (
            f"Stage-1 WAL persist + hot-tail index exceeded 50ms: {elapsed_ms:.1f}ms"
        )

        # Immediately searchable via `/search` (hot_tail_spans) and `session_search`!
        sr = svc.search({"user_id": "jason", "query": "FAST_WAL_LATENCY_GUARD_42"})
        assert any("FAST_WAL_LATENCY_GUARD_42" in sp["full_text"] for sp in sr["hot_tail_spans"])
        ss = svc.session_search(
            {"user_id": "jason", "query": "FAST_WAL_LATENCY_GUARD_42", "match_mode": "literal"}
        )
        assert len(ss["windows"]) == 1

        gate.set()
        drain = svc.drain_deferred_compile(timeout=10.0)
        assert drain["idle"] is True
        assert drain["remaining_pending"] == 0
        assert len(encode_calls) >= 2  # Stage-2 asynchronously encoded the compiled SB
        assert all(v == 0 for v in svc.repo.verify_integrity().values())
    finally:
        gate.set()
        svc.close()


def test_decision_mode_defaults_to_off_in_code_and_templates() -> None:
    """Verify `MR_MEM_TRUESPAN_DECISION_MODE` defaults to `'off'` in code & templates."""
    assert GeminiDecisionConfig.from_env({}) is None
    cfg_with_key = GeminiDecisionConfig.from_env({"GEMINI_API_KEY": "dummy-local-only"})
    assert cfg_with_key is not None
    assert cfg_with_key.mode == "off"

    env_example = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    assert "MR_MEM_TRUESPAN_DECISION_MODE=off" in env_example

    compose_yaml = (REPO_ROOT / "compose.yaml").read_text(encoding="utf-8")
    assert "MR_MEM_TRUESPAN_DECISION_MODE: ${MR_MEM_TRUESPAN_DECISION_MODE:-off}" in compose_yaml


def test_defer_compile_source_kind_alias_span_assets_and_session_search_e2e(
    tmp_path: Path,
) -> None:
    """End-to-end cross-feature check: defer_compile=True + source_kind aliases + attachments."""
    db_path = tmp_path / "defer_assets_e2e.sqlite"
    sha_pdf = "a" * 64
    sha_png = "b" * 64
    compiler_calls = 0

    def _mock_compiler(prompt: str) -> str:
        nonlocal compiler_calls
        compiler_calls += 1
        return _make_valid_compiler_output(
            ["M1.1", "M2.1"],
            "Recorded engineering architecture PDF ARCH_SLOT_TOKEN_77 and deployment "
            "verification screenshot DEPLOY_SHOT_TOKEN_88.",
        )

    svc = TrueSpanV41Service(
        sqlite_path=db_path,
        compile_profile="work",
        compile_fn=_mock_compiler,
        add_fallback_mode="deterministic",
        decision_filter=None,
    )
    try:
        # Stage 1: defer_compile=True with source_kind aliases & zero-binary attachments
        res = svc.add(
            {
                "user_id": "jason",
                "session_id": "sess-defer-assets",
                "request_id": "req-defer-assets-1",
                "defer_compile": True,
                "messages": [
                    {
                        "role": "user",
                        "speaker": "User",
                        "source_kind": "engineering_note",
                        "timestamp": "2026-12-19T02:00:00Z",
                        "content": "ARCH_SLOT_TOKEN_77: uploaded architecture spec PDF.",
                        "attachments": [
                            {
                                "sha256": sha_pdf,
                                "mime_type": "application/pdf",
                                "uri": "s3://vault/specs/arch-v046.pdf",
                                "page_idx": 3,
                                "bbox": [0.1, 0.2, 0.8, 0.9],
                                "meta": {"label": "arch-diagram"},
                            }
                        ],
                    },
                    {
                        "role": "assistant",
                        "speaker": "Assistant",
                        "source_kind": "agent_note",
                        "timestamp": "2026-12-19T02:00:05Z",
                        "content": "DEPLOY_SHOT_TOKEN_88: captured verification screenshot.",
                        "attachments": [
                            {
                                "sha256": sha_png,
                                "mime_type": "image/png",
                                "uri": "s3://vault/shots/deploy-046.png",
                            }
                        ],
                    },
                ],
            }
        )
        assert res["status"] == "committed"
        assert res["deferred_compile"] is True
        assert res["compile_status"] == "pending_batch"
        assert res["compiler_llm_calls"] == 0
        assert compiler_calls == 0
        assert res["source_kinds"] == ["user_authored", "user_authored"]
        assert res["source_kind_metadata"] == [
            {
                "msg_index": 0,
                "original_source_kind": "engineering_note",
                "mapped_source_kind": "user_authored",
            },
            {
                "msg_index": 1,
                "original_source_kind": "agent_note",
                "mapped_source_kind": "user_authored",
            },
        ]
        assert len(res["span_ids"]) == 2
        sid1, sid2 = res["span_ids"]

        # Verify span_assets committed atomically in Stage-1 SQLite WAL
        conn = svc.repo._connect()
        try:
            asset_rows = conn.execute(
                "SELECT span_id, sha256, mime_type, uri, page_idx, is_sealed "
                "FROM span_assets ORDER BY span_id ASC, asset_ord ASC;"
            ).fetchall()
        finally:
            conn.close()
        assert len(asset_rows) == 2
        assert asset_rows[0]["span_id"] == sid1
        assert asset_rows[0]["sha256"] == sha_pdf
        assert asset_rows[0]["page_idx"] == 3
        assert asset_rows[0]["is_sealed"] == 0
        assert asset_rows[1]["span_id"] == sid2
        assert asset_rows[1]["sha256"] == sha_png
        assert asset_rows[1]["is_sealed"] == 0

        # Immediate zero-LLM session_search BEFORE Stage-2 returns visible asset_refs
        ss_pre = svc.session_search(
            {
                "user_id": "jason",
                "session_id": "sess-defer-assets",
                "query": "ARCH_SLOT_TOKEN_77",
                "match_mode": "literal",
                "context_turns": 1,
            }
        )
        assert ss_pre["total_windows"] == 1
        top_shas_pre = {a["sha256"] for a in ss_pre.get("asset_refs", [])}
        assert top_shas_pre == {sha_pdf, sha_png}
        win0 = ss_pre["windows"][0]
        assert {a["sha256"] for a in win0.get("asset_refs", [])} == {sha_pdf, sha_png}
        turn0 = win0["turns"][0]
        assert turn0["asset_refs"][0]["sha256"] == sha_pdf
        assert turn0["asset_refs"][0]["uri"] == "s3://vault/specs/arch-v046.pdf"
        assert turn0["asset_refs"][0]["page_idx"] == 3

        # Stage-2 settlement (online_llm) must preserve span_assets with 0 duplicate spans
        svc.add_fallback_mode = "online_llm"
        drain = svc.drain_deferred_compile(timeout=10.0)
        assert drain["compiled_windows"] == 1
        assert drain["remaining_pending"] == 0
        assert compiler_calls == 1
        assert len(svc.runtime.store.spans) == 2
        assert all(v == 0 for v in svc.repo.verify_integrity().values())

        # Search and session_search both surface intact asset_refs after Stage-2
        srch = svc.search({"user_id": "jason", "query": "ARCH_SLOT_TOKEN_77"})
        assert {a["sha256"] for a in srch.get("asset_refs", [])} == {sha_pdf, sha_png}
        ss_post = svc.session_search(
            {
                "user_id": "jason",
                "session_id": "sess-defer-assets",
                "recent_turns": 5,
            }
        )
        assert {a["sha256"] for a in ss_post.get("asset_refs", [])} == {sha_pdf, sha_png}
    finally:
        svc.close()

    # Reopen from SQLite: 0 startup encode calls, assets hydrated & visible, then seal via forgets
    svc2 = TrueSpanV41Service(
        sqlite_path=db_path,
        compile_profile="work",
        decision_filter=None,
    )
    try:
        assert svc2.startup_encode_calls == 0
        ss_reopen = svc2.session_search(
            {
                "user_id": "jason",
                "session_id": "sess-defer-assets",
                "query": "DEPLOY_SHOT_TOKEN_88",
                "match_mode": "literal",
                "context_turns": 0,
            }
        )
        assert ss_reopen["total_windows"] == 1
        assert [a["sha256"] for a in ss_reopen.get("asset_refs", [])] == [sha_png]

        # Seal N1 via forgets -> span_assets must become is_sealed=1 and vanish from session_search
        target_gid = svc2.runtime.store.blocks[0].global_id
        forget_res = svc2.add(
            {
                "user_id": "jason",
                "session_id": "sess-defer-assets",
                "request_id": "req-defer-assets-forget",
                "messages": [
                    {
                        "role": "user",
                        "speaker": "User",
                        "timestamp": "2026-12-19T02:10:00Z",
                        "content": "Forget the architecture PDF and deployment screenshot notes.",
                    }
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "forget",
                            "target_id": target_gid,
                            "text": "Forget architecture and screenshot notes.",
                            "spans": ["M3.1"],
                        }
                    ],
                },
            }
        )
        assert forget_res["status"] == "committed"
        assert all(v == 0 for v in svc2.repo.verify_integrity().values())

        conn2 = svc2.repo._connect()
        try:
            sealed_flags = [
                int(r["is_sealed"])
                for r in conn2.execute("SELECT is_sealed FROM span_assets;").fetchall()
            ]
        finally:
            conn2.close()
        assert sealed_flags == [1, 1]

        ss_sealed = svc2.session_search(
            {
                "user_id": "jason",
                "session_id": "sess-defer-assets",
                "query": "ARCH_SLOT_TOKEN_77",
                "match_mode": "literal",
            }
        )
        assert ss_sealed["total_windows"] == 0
        assert not ss_sealed.get("asset_refs")

        ss_tail = svc2.session_search(
            {
                "user_id": "jason",
                "session_id": "sess-defer-assets",
                "recent_turns": 10,
            }
        )
        assert not ss_tail.get("asset_refs")
    finally:
        svc2.close()
