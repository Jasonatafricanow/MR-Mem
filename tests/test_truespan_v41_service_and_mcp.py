"""Integration tests for TrueSpan v4.1.1 HTTP/MCP adapter and container_entrypoint overrides."""

from __future__ import annotations

import importlib.util
import io
import json
import threading
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from mr_mem.mcp_server import (
    MrMemMcpServer,
    _TrueSpanV41EmbeddedBackend,
    _TrueSpanV41RemoteBackend,
)
from mr_mem_aml.config import RuntimeConfig
from mr_mem_aml.server import build_truespan_v41_server
from mr_mem_aml.truespan import TrueSpanV41Service

REPO_ROOT = Path(__file__).resolve().parents[1]
ENTRYPOINT_PATH = REPO_ROOT / "scripts" / "container_entrypoint.py"


def _load_entrypoint():
    spec = importlib.util.spec_from_file_location("container_entrypoint_v411", ENTRYPOINT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _http_json(
    url: str,
    payload: dict[str, Any] | None = None,
    *,
    headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    hdrs = {"Accept": "application/json", **(headers or {})}
    data: bytes | None = None
    method = "GET"
    if payload is not None:
        method = "POST"
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        hdrs["Content-Type"] = "application/json; charset=utf-8"
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    with urllib.request.urlopen(req, timeout=15) as resp:
        assert resp.status == 200
        return json.loads(resp.read().decode("utf-8"))


def _run_mcp(server: MrMemMcpServer, msgs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    stdin = io.StringIO("\n".join(json.dumps(m, ensure_ascii=False) for m in msgs) + "\n")
    stdout = io.StringIO()
    assert server.serve_stdio(stdin, stdout) == 0
    return [json.loads(line) for line in stdout.getvalue().splitlines() if line.strip()]


def test_container_entrypoint_loads_truespan_v41_env_before_api_key_checks(tmp_path: Path) -> None:
    mod = _load_entrypoint()
    cfg_fp = tmp_path / "runtime.json"
    cfg_fp.write_text(
        json.dumps(
            {
                "data_dir": str(tmp_path / "data"),
                "compiler": {
                    "type": "openai",
                    "base_url": "https://api.example.invalid/v1",
                    "api_key_env": "LEGACY_COMPILER_KEY",
                    "model": "dummy",
                },
                "auth_token_env": "MR_MEM_TOKEN",
            }
        ),
        encoding="utf-8",
    )

    # Default engine_mode is truespan_v41 (no legacy compiler keys required)
    default_cfg = mod.load_effective_config({"MRMEM_CONFIG": str(cfg_fp)})
    assert default_cfg.engine_mode == "truespan_v41"
    assert default_cfg.compile_profile is None
    assert mod.missing_required_env(default_cfg, {"MR_MEM_TOKEN": "tok-1"}) == []

    # Explicit legacy engine_mode remains accepted for old configs and requires LEGACY_COMPILER_KEY
    legacy_cfg = mod.load_effective_config(
        {"MRMEM_CONFIG": str(cfg_fp), "MR_MEM_ENGINE_MODE": "legacy"}
    )
    assert legacy_cfg.engine_mode == "legacy"
    assert "LEGACY_COMPILER_KEY" in mod.missing_required_env(
        legacy_cfg, {"MR_MEM_TOKEN": "tok-1"}
    )

    # truespan_v41 loads env overrides BEFORE API-key checks and does not require legacy keys
    db_fp = tmp_path / "custom_v41.sqlite"
    scopes = {"work:*": "work", "workbench:*": "work", "personal:*": "companion"}
    v41_env = {
        "MRMEM_CONFIG": str(cfg_fp),
        "MR_MEM_ENGINE_MODE": "truespan_v41",
        "MR_MEM_SQLITE_PATH": str(db_fp),
        "MR_MEM_COMPILE_PROFILE": "legacy",
        "MR_MEM_SCOPE_PROFILES_JSON": json.dumps(scopes),
        "MR_MEM_TOKEN": "tok-1",
    }
    v41_cfg = mod.load_effective_config(v41_env)
    assert v41_cfg.engine_mode == "truespan_v41"
    assert v41_cfg.sqlite_path == str(db_fp)
    assert v41_cfg.compile_profile == "legacy"
    assert v41_cfg.scope_compile_profiles == scopes
    assert mod.missing_required_env(v41_cfg, v41_env) == []

    # Invalid MR_MEM_SCOPE_PROFILES_JSON fails fast
    with pytest.raises(ValueError, match="MR_MEM_SCOPE_PROFILES_JSON"):
        mod.load_effective_config(
            {**v41_env, "MR_MEM_SCOPE_PROFILES_JSON": "not-json"}
        )


def test_http_v1_memory_add_search_sleep_presets_idempotency_as_of_and_conflicts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MR_MEM_TRUESPAN_ADD_FALLBACK_MODE", "deterministic")
    db_path = tmp_path / "sidecar_v41.sqlite"
    cfg = RuntimeConfig(
        data_dir=tmp_path / "data",
        compiler={"type": "command", "argv": ["true"]},
        host="127.0.0.1",
        port=0,
        engine_mode="truespan_v41",
        sqlite_path=str(db_path),
        compile_profile="legacy",
        scope_compile_profiles={
            "work:*": "work",
            "workbench:*": "work",
            "personal:*": "companion",
        },
    )
    server, svc = build_truespan_v41_server(cfg)
    port = server.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        health = _http_json(f"{base_url}/health")
        assert health["status"] == "ok"
        assert health["engine_mode"] == "truespan_v41"
        assert health["schema_version"] == "v4.1.1"
        assert all(v == 0 for v in health["integrity"].values())

        # 1. Add under work:* scope + source_kind passthrough + window_sha256 idempotency
        add_payload_1 = {
            "user_id": "work:alpha",
            "session_id": "sess_w1",
            "messages": [
                {
                    "role": "user",
                    "content": "排查 gateway_probe 端口阻塞并确认切换到独立配置池。",
                    "timestamp": "2026-09-01T10:00:00Z",
                    "source_kind": "user_authored",
                },
                {
                    "role": "assistant",
                    "content": "Traceback: TimeoutError on gateway_probe socket pool",
                    "timestamp": "2026-09-01T10:01:00Z",
                    "source_kind": "tool_log",
                },
            ],
        }
        r1 = _http_json(f"{base_url}/v1/memory/add", add_payload_1)
        assert r1["status"] == "committed"
        assert r1["idempotent_hit"] is False
        assert r1["compile_profile"] == "work"
        assert r1["source_kinds"] == ["user_authored", "tool_log"]
        assert len(r1["touched_ids"]) == 1
        first_gid = r1["touched_ids"][0]

        # Exact crash replay returns idempotent_hit=True without duplicating spans
        r1_dup = _http_json(f"{base_url}/v1/memory/add", add_payload_1)
        assert r1_dup["status"] == "duplicate_replayed"
        assert r1_dup["idempotent_hit"] is True
        assert r1_dup["window_sha256"] == r1["window_sha256"]
        assert r1_dup["touched_ids"] == r1["touched_ids"]

        # 2. Add under personal:* scope (companion) + header override check + conflict edge
        r2 = _http_json(
            f"{base_url}/v1/memory/add",
            {
                "user_id": "personal:daily",
                "session_id": "sess_p1",
                "content": "晚间散步记录并调整周末咖啡豆采购清单。",
                "timestamp": "2026-09-05T10:00:00Z",
                "source_kind": "pasted_external",
            },
        )
        assert r2["compile_profile"] == "companion"
        assert r2["source_kinds"] == ["pasted_external"]

        # 3. Add conflicting work block later in time (contradicts first_gid)
        r3 = _http_json(
            f"{base_url}/v1/memory/add",
            {
                "user_id": "work:alpha",
                "session_id": "sess_w2",
                "content": "另一份监控日志报告 gateway_probe 未发生端口阻塞，与旧排查结论矛盾。",
                "timestamp": "2026-09-10T10:00:00Z",
                "contradicts": [first_gid],
            },
            headers={"X-MRMem-Compile-Profile": "work"},
        )
        assert r3["compile_profile"] == "work"
        second_gid = r3["touched_ids"][0]

        # 4. Search with v4.1_interactive and v4.1_benchmark presets + conflict_pairs + as_of
        s_inter = _http_json(
            f"{base_url}/v1/memory/search",
            {"query": "gateway_probe 端口阻塞", "preset": "v4.1_interactive"},
        )
        assert s_inter["preset"] == "v4.1_interactive"
        assert len(s_inter["summaries"]) >= 1
        assert len(s_inter["spans"]) >= 1
        assert [first_gid, second_gid] in s_inter["conflict_pairs"]

        s_bench = _http_json(
            f"{base_url}/v1/memory/search",
            {
                "query": "gateway_probe 端口阻塞",
                "preset": "v4.1_benchmark",
                "as_of": "2026-09-03T00:00:00Z",
            },
        )
        assert s_bench["preset"] == "v4.1_benchmark"
        # Future 2026-09-10 block must be strictly invisible at as_of=2026-09-03
        assert all(s["global_id"] != second_gid for s in s_bench["summaries"])
        assert all("2026-09-10" not in sp["timestamp"] for sp in s_bench["spans"])

        # 5. Sleep triggers zero-LLM consolidate_sleep + save_runtime_state + 5 SQL checks
        sleep_res = _http_json(f"{base_url}/v1/memory/sleep", {})
        assert sleep_res["status"] == "ok"
        assert sleep_res["healthy"] is True
        assert sleep_res["schema_version"] == "v4.1.1"
        assert all(v == 0 for v in sleep_res["integrity"].values())
        assert "consolidation" in sleep_res

        # 6. Remote MCP backend over the live HTTP server
        remote_mcp = MrMemMcpServer(
            _TrueSpanV41RemoteBackend(url=base_url),
            user_id="work:alpha",
            allow_multi_user=True,
        )
        replies = _run_mcp(
            remote_mcp,
            [
                {"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {
                        "name": "memory_search",
                        "arguments": {
                            "user_id": "work:alpha",
                            "query": "gateway_probe 端口阻塞",
                            "preset": "v4.1_benchmark",
                        },
                    },
                },
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {"name": "memory_sleep", "arguments": {"user_id": "work:alpha"}},
                },
            ],
        )
        tool_names = [t["name"] for t in replies[0]["result"]["tools"]]
        assert tool_names == [
            "memory_add",
            "memory_search",
            "memory_sleep",
            "memory_status",
            "memory_session_search",
        ]
        search_body = json.loads(replies[1]["result"]["content"][0]["text"])
        assert search_body["engine_mode"] == "truespan_v41"
        assert len(search_body["spans"]) >= 1
        sleep_body = json.loads(replies[2]["result"]["content"][0]["text"])
        assert sleep_body["healthy"] is True
    finally:
        server.shutdown()
        server.server_close()
        svc.close()

    # 7. Restart hydration: crash-idempotent window_sha256 still deduplicates after reload
    restarted = TrueSpanV41Service(
        sqlite_path=db_path,
        compile_profile="legacy",
        scope_compile_profiles={"work:*": "work", "personal:*": "companion"},
    )
    replay_after_restart = restarted.add(add_payload_1)
    assert replay_after_restart["idempotent_hit"] is True
    assert replay_after_restart["window_sha256"] == r1["window_sha256"]
    restarted.close()


def test_mcp_embedded_truespan_v41_roundtrip(tmp_path: Path) -> None:
    db_fp = tmp_path / "mcp_emb.sqlite"
    backend = _TrueSpanV41EmbeddedBackend(
        sqlite_path=str(db_fp),
        compile_profile="legacy",
        scope_compile_profiles={"workbench:*": "work", "personal:*": "companion"},
    )
    mcp = MrMemMcpServer(backend, user_id="workbench:exec1", allow_multi_user=True)
    replies = _run_mcp(
        mcp,
        [
            {"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "memory_add",
                    "arguments": {
                        "user_id": "workbench:exec1",
                        "session_id": "wb_s1",
                        "content": "完成工作台任务调度器重试队列修复与 WAL 持久化核验。",
                        "source_kind": "user_authored",
                    },
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "memory_search",
                    "arguments": {
                        "user_id": "workbench:exec1",
                        "query": "任务调度器重试队列修复",
                        "preset": "v4.1_interactive",
                    },
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "memory_sleep", "arguments": {"user_id": "workbench:exec1"}},
            },
        ],
    )
    assert [t["name"] for t in replies[0]["result"]["tools"]] == [
        "memory_add",
        "memory_search",
        "memory_sleep",
        "memory_status",
        "memory_session_search",
    ]
    add_res = json.loads(replies[1]["result"]["content"][0]["text"])
    assert add_res["compile_profile"] == "work"
    assert add_res["status"] == "committed"
    search_res = json.loads(replies[2]["result"]["content"][0]["text"])
    assert len(search_res["spans"]) >= 1
    sleep_res = json.loads(replies[3]["result"]["content"][0]["text"])
    assert sleep_res["healthy"] is True
    assert all(v == 0 for v in sleep_res["integrity"].values())


def test_truespan_egress_prefix_split_and_gemini_thinking_parser() -> None:
    from mr_mem_aml.truespan.contract import STATIC_SYSTEM_PREFIX_END
    from mr_mem_aml.truespan.service import (
        _parse_gemini_model_and_thinking,
        _split_prompt_for_egress,
    )

    assert _parse_gemini_model_and_thinking("gemini-4-hydrogen-low") == (
        "gemini-4-hydrogen",
        "LOW",
    )
    assert _parse_gemini_model_and_thinking("gemini-4-hydrogen") == ("gemini-4-hydrogen", None)

    static_head = "STATIC RULES DO NOT MUTATE sk-example-static-rule-text\n"
    dyn_tail = (
        "\n## WINDOW_SPANS\n"
        "M1.1: API token is sk-1234567890abcdef1234567890abcdef "
        "and module watchdog_probe.py failed."
    )
    prompt = static_head + STATIC_SYSTEM_PREFIX_END + dyn_tail
    head, tail = _split_prompt_for_egress(prompt, scrub_egress=True)
    assert head == static_head + STATIC_SYSTEM_PREFIX_END
    assert "sk-1234567890abcdef1234567890abcdef" not in tail
    assert "watchdog_probe.py" in tail


def test_truespan_online_compiler_retry_forgets_and_zero_reencode_restart(tmp_path: Path) -> None:
    db_path = tmp_path / "online_retry.sqlite"
    calls: list[str] = []

    def fake_compiler(prompt: str) -> str:
        calls.append(prompt)
        if len(calls) == 1:
            # First call deliberately malformed to verify validation retry preserves static prefix
            return "ANALYSIS:\nINVALID\n\nJSON:\n[]"
        if len(calls) == 2:
            return (
                "ANALYSIS:\n"
                "M1.1, M2.1 -> B1 | gateway timeout investigation\n\n"
                "JSON:\n"
                '[{"id": "B1", "text": "排查网关配置触发的超时回退机制并确认重试上限", '
                '"standing": false, "facets": ["网关排障"], "after": [], '
                '"updates": [], "forgets": [], "contradicts": []}]'
            )
        return (
            "ANALYSIS:\n"
            "M3.1, M4.1 -> B1 | user retracts earlier gateway note\n\n"
            "JSON:\n"
            '[{"id": "B1", "text": "用户明确要求作废并撤回先前的网关超时排查记录", '
            '"standing": false, "facets": [], "after": [], '
            '"updates": [], "forgets": ["N1"], "contradicts": []}]'
        )

    svc = TrueSpanV41Service(
        sqlite_path=db_path,
        compile_profile="legacy",
        scope_compile_profiles={"workbench:*": "work"},
        encoder_id="BAAI/bge-small-zh-v1.5",
        compile_fn=fake_compiler,
        compiler_model="gemini-4-hydrogen-low",
    )
    add1 = svc.add(
        {
            "user_id": "workbench:live",
            "session_id": "s_live",
            "messages": [
                {"role": "user", "content": "排查 gateway_retry.py 配置超时回退问题。"},
                {"role": "assistant", "content": "已定位 gateway_retry.py 超时后自动回退。"},
            ],
        }
    )
    assert add1["compiler_used"] == "online_llm"
    assert add1["compile_profile"] == "work"
    assert len(calls) == 2

    h1 = svc.health()
    assert h1["encoder_id"] == "BAAI/bge-small-zh-v1.5"
    assert h1["vector_dim"] == 512
    assert h1["compiler_configured"] is True
    assert h1["compiler_model"] == "gemini-4-hydrogen-low"

    # Restart from SQLite WAL: must restore precomputed vectors with 0 re-encode calls
    svc2 = TrueSpanV41Service(
        sqlite_path=db_path,
        compile_profile="legacy",
        scope_compile_profiles={"workbench:*": "work"},
        encoder_id="BAAI/bge-small-zh-v1.5",
        compile_fn=fake_compiler,
        compiler_model="gemini-4-hydrogen-low",
    )
    h2 = svc2.health()
    assert h2["startup_encode_calls"] == 0
    assert h2["blocks"] == 1

    # Retract N1 via forgets -> 0 leaked spans on search + 5 SQL invariants all 0
    add2 = svc2.add(
        {
            "user_id": "workbench:live",
            "session_id": "s_live",
            "messages": [
                {"role": "user", "content": "请把刚才那条网关超时排查记录全部作废撤回。"},
                {"role": "assistant", "content": "好的，已撤回该条网关超时排查记录。"},
            ],
        }
    )
    assert add2["compiler_used"] == "online_llm"
    s_after = svc2.search({"query": "gateway_retry.py 超时回退", "small_corpus_min_cos": 0.1})
    assert s_after["summaries"] == []
    assert s_after["spans"] == []

    sl = svc2.sleep({})
    assert sl["healthy"] is True
    assert all(v == 0 for v in sl["integrity"].values())


def test_truespan_bge_onnx_encoder_local_parity_if_cached() -> None:
    import os

    import numpy as np

    from mr_mem_aml.truespan.service import _make_bge_onnx_encoder

    cache_root = Path(
        os.environ.get("LOCALAPPDATA", "")
    ) / "Temp" / "fastembed_cache" / "models--Qdrant--bge-small-zh-v1.5" / "snapshots"
    if not cache_root.is_dir():
        return
    snaps = [p for p in cache_root.iterdir() if p.is_dir()]
    if not snaps:
        return
    enc = _make_bge_onnx_encoder(snaps[0], max_length=512, stride=256)
    long_text = "排查网关超时回退机制并验证SQLite持久层。" * 80
    vecs = enc(
        ["排查配置超时回退", "参数等待时间过短触发降级", "周末去超市买西红柿炒鸡蛋食材", long_text]
    )
    assert vecs.shape == (4, 512)
    assert vecs.dtype == np.float32
    norms = np.linalg.norm(vecs, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-4)
    # Semantic paraphrase with zero shared keywords should substantially beat unrelated text
    sim_related = float(vecs[0] @ vecs[1])
    sim_unrelated = float(vecs[0] @ vecs[2])
    assert sim_related > 0.55
    assert sim_related > sim_unrelated + 0.15

