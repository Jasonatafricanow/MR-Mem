"""Offline tests for mr-mem-mcp stdio JSON-RPC 2.0 MCP server."""

from __future__ import annotations

import json
import threading
from pathlib import Path

from mr_mem.mcp_server import MrMemMcpServer, _EmbeddedBackend, _RemoteBackend
from mr_mem_aml.config import RuntimeConfig
from mr_mem_aml.runtime import MemoryRuntime
from mr_mem_aml.server import RuntimeHost, build_server
from tests.conftest import run_mcp_stdio as _run_stdio


def test_mcp_embedded_zero_key_chinese_lock_and_purge_gate(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("MR_MEM_COMPILER_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    backend = _EmbeddedBackend(data_dir=str(tmp_path))
    assert backend.compiler_configured is False
    server = MrMemMcpServer(backend, user_id="alice", allow_multi_user=False, enable_purge=False)

    replies = _run_stdio(
        server,
        [
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2024-11-05"},
            },
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "ping"},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "memory_add",
                    "arguments": {
                        "content": "我们在杭州西湖边讨论了分布式架构升级方案。",
                        "timestamp": "2026-12-09T13:04:11+08:00",
                        "session_id": "zh-sess",
                    },
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "memory_search",
                    "arguments": {"query": "西湖 分布式架构"},
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {
                    "name": "memory_search",
                    "arguments": {"query": "test", "user_id": "bob"},
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {
                    "name": "memory_purge",
                    "arguments": {"session_id": "zh-sess"},
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 8,
                "method": "tools/call",
                "params": {"name": "memory_status", "arguments": {}},
            },
        ],
    )

    by_id = {r["id"]: r for r in replies}
    assert by_id[1]["result"]["protocolVersion"] == "2024-11-05"
    assert by_id[2]["result"] == {}

    tools = by_id[3]["result"]["tools"]
    tool_names = [t["name"] for t in tools]
    assert tool_names == ["memory_search", "memory_add", "memory_discover", "memory_status"]
    for t in tools:
        assert "user_id" not in t["inputSchema"]["properties"]
        ann = t.get("annotations") or {}
        for hint in ("readOnlyHint", "destructiveHint", "idempotentHint", "openWorldHint"):
            assert isinstance(ann.get(hint), bool), f"{t['name']}.{hint} must be bool"

    add_res = json.loads(by_id[4]["result"]["content"][0]["text"])
    assert by_id[4]["result"]["isError"] is False
    assert add_res["success"] is True
    assert add_res["user_id"] == "alice"

    search_res = json.loads(by_id[5]["result"]["content"][0]["text"])
    assert by_id[5]["result"]["isError"] is False
    assert any("西湖" in str(item.get("content", "")) for item in search_res["data"])

    # Cross-tenant override rejected
    assert by_id[6]["result"]["isError"] is True
    assert "single-tenant lock" in by_id[6]["result"]["content"][0]["text"]

    # memory_purge rejected when disabled
    assert by_id[7]["result"]["isError"] is True
    assert "disabled" in by_id[7]["result"]["content"][0]["text"]

    status_res = json.loads(by_id[8]["result"]["content"][0]["text"])
    assert status_res["mode"] == "embedded"
    assert status_res["compiler_configured"] is False
    assert status_res["health"]["status"] == "ok"


def test_mcp_purge_enabled_requires_confirm_for_entire_user(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("MR_MEM_COMPILER_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    backend = _EmbeddedBackend(data_dir=str(tmp_path))
    server = MrMemMcpServer(backend, user_id="alice", enable_purge=True)

    replies = _run_stdio(
        server,
        [
            {"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "memory_add", "arguments": {"content": "ephemeral note"}},
            },
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "memory_purge", "arguments": {}},
            },
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "memory_purge",
                    "arguments": {"confirm_entire_user": True},
                },
            },
        ],
    )
    by_id = {r["id"]: r for r in replies}
    assert "memory_purge" in [t["name"] for t in by_id[1]["result"]["tools"]]
    assert by_id[3]["result"]["isError"] is True
    assert "confirm_entire_user" in by_id[3]["result"]["content"][0]["text"]
    assert by_id[4]["result"]["isError"] is False


def test_mcp_remote_mode_end_to_end(tmp_path: Path) -> None:
    cfg = RuntimeConfig(
        data_dir=tmp_path,
        compiler={"type": "command", "argv": ["unused"]},
        host="127.0.0.1",
        port=0,
        tenant_isolation="per_user",
        policy_profile="production_assistant",
        raw_base=True,
        compile_before_search=False,
    )
    host = RuntimeHost(MemoryRuntime, config=cfg)
    http_server = build_server(cfg, host)
    thread = threading.Thread(target=http_server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{http_server.server_port}"
    try:
        backend = _RemoteBackend(url=url, user_id="remote-user")
        server = MrMemMcpServer(backend, user_id="remote-user")
        replies = _run_stdio(
            server,
            [
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {
                        "name": "memory_add",
                        "arguments": {"content": "Remote MCP garden has sunflowers."},
                    },
                },
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {
                        "name": "memory_search",
                        "arguments": {"query": "sunflowers"},
                    },
                },
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {"name": "memory_status", "arguments": {}},
                },
            ],
        )
        by_id = {r["id"]: r for r in replies}
        assert by_id[1]["result"]["isError"] is False
        search_data = json.loads(by_id[2]["result"]["content"][0]["text"])["data"]
        assert any("sunflowers" in str(item.get("content", "")) for item in search_data)
        status_data = json.loads(by_id[3]["result"]["content"][0]["text"])
        assert status_data["mode"] == "remote"
        assert status_data["health"]["status"] == "ok"
    finally:
        http_server.shutdown()
        thread.join(timeout=5)
        http_server.server_close()
        host.close()


def test_mcp_embedded_boots_without_optional_numpy_or_qdrant(
    tmp_path: Path, monkeypatch
) -> None:
    """Zero-dep PyPI install (`uvx --from mr-mem mr-mem-mcp`) must boot without numpy/qdrant."""
    import importlib
    import sys

    import mr_mem_aml.raw_arm as raw_arm_mod

    monkeypatch.setitem(sys.modules, "numpy", None)
    monkeypatch.setitem(sys.modules, "qdrant_client", None)
    try:
        importlib.reload(raw_arm_mod)
        assert raw_arm_mod.np is None
        backend = _EmbeddedBackend(data_dir=str(tmp_path))
        server = MrMemMcpServer(backend, user_id="zero-dep")
        replies = _run_stdio(
            server,
            [
                {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
                {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {
                        "name": "memory_add",
                        "arguments": {"content": "Zero-dep sandbox deploys on Fridays."},
                    },
                },
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {"name": "memory_search", "arguments": {"query": "Fridays"}},
                },
            ],
        )
        by_id = {r["id"]: r for r in replies}
        assert by_id[1]["result"]["serverInfo"]["name"] == "mr-mem-mcp"
        assert len(by_id[2]["result"]["tools"]) >= 4
        assert by_id[3]["result"]["isError"] is False
        assert by_id[4]["result"]["isError"] is False
        search_data = json.loads(by_id[4]["result"]["content"][0]["text"])["data"]
        assert any("Fridays" in str(item.get("content", "")) for item in search_data)
    finally:
        monkeypatch.undo()
        importlib.reload(raw_arm_mod)
