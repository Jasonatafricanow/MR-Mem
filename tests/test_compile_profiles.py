"""Tests for compile profiles (legacy / companion / work), scope routing, raw_base safety net,
lossless numeric scrubbing, TrueSpan MCP/HTTP passthrough, and container_entrypoint fixes."""

from __future__ import annotations

import importlib.util
import io
import json
import threading
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from mr_mem.contracts import (
    PROFILE_POLICIES,
    CompileProfile,
    CompileProfilePolicy,
    resolve_scope_compile_profile,
    scrub_forbidden_numbers_lossless,
)
from mr_mem.mcp_server import MrMemMcpServer, _TrueSpanV41EmbeddedBackend
from mr_mem.mcp_server import main as mcp_main
from mr_mem_aml.config import RuntimeConfig
from mr_mem_aml.server import build_truespan_v41_server
from mr_mem_aml.truespan.runtime_modes import local_ngram_encode
from mr_mem_aml.truespan.tenant_pool import TenantTrueSpanPool

REPO_ROOT = Path(__file__).resolve().parents[1]
ENTRYPOINT_PATH = REPO_ROOT / "scripts" / "container_entrypoint.py"
DEFAULT_CONFIG_PATH = REPO_ROOT / "deploy" / "runtime.server.json"
_DUMMY_COMPILER = {"type": "command", "argv": ["true"]}


def _load_entrypoint_module() -> Any:
    spec = importlib.util.spec_from_file_location("container_entrypoint_cp", ENTRYPOINT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_contracts_exports_and_policy_invariants() -> None:
    assert isinstance(PROFILE_POLICIES[CompileProfile.LEGACY], CompileProfilePolicy)
    assert isinstance(PROFILE_POLICIES[CompileProfile.COMPANION], CompileProfilePolicy)
    assert isinstance(PROFILE_POLICIES[CompileProfile.WORK], CompileProfilePolicy)

    legacy = PROFILE_POLICIES[CompileProfile.LEGACY]
    companion = PROFILE_POLICIES[CompileProfile.COMPANION]
    work = PROFILE_POLICIES[CompileProfile.WORK]

    assert legacy.force_raw_base_fallback is False
    assert legacy.enable_final_retry_numeric_scrub is False

    assert companion.min_user_span_coverage == pytest.approx(0.88)
    assert companion.allow_zero_user_outcome_sb is False
    assert companion.force_raw_base_fallback is True
    assert companion.enable_final_retry_numeric_scrub is True

    assert work.min_user_span_coverage == pytest.approx(0.0)
    assert work.allow_zero_user_outcome_sb is True
    assert work.force_raw_base_fallback is True
    assert work.collapse_continuation_acks_to_noop is True
    assert work.enable_final_retry_numeric_scrub is True


def test_resolve_scope_compile_profile_precedence_and_prefix_routing() -> None:
    scope_map = {
        "work:*": "work",
        "coding:*": "coding",
        "writing:*": "writing",
        "companion:*": "companion",
        "exact_vip": "work",
    }

    p = resolve_scope_compile_profile(
        user_id="work:repo1",
        request_override="companion",
        scope_compile_profiles=scope_map,
        store_default="legacy",
        scene_fallback="work",
    )
    assert p.profile is CompileProfile.COMPANION

    p = resolve_scope_compile_profile(
        user_id="exact_vip",
        scope_compile_profiles=scope_map,
        store_default="companion",
    )
    assert p.profile is CompileProfile.WORK

    assert (
        resolve_scope_compile_profile(
            user_id="coding:backend",
            scope_compile_profiles=scope_map,
            store_default="companion",
        ).profile
        is CompileProfile.WORK
    )
    assert (
        resolve_scope_compile_profile(
            user_id="writing:essay-01",
            scope_compile_profiles=scope_map,
            store_default="companion",
        ).profile
        is CompileProfile.WORK
    )
    assert (
        resolve_scope_compile_profile(
            user_id="companion:alice",
            scope_compile_profiles=scope_map,
            store_default="work",
        ).profile
        is CompileProfile.COMPANION
    )

    assert (
        resolve_scope_compile_profile(
            user_id="other:bob",
            scope_compile_profiles=scope_map,
            store_default="companion",
        ).profile
        is CompileProfile.COMPANION
    )

    assert resolve_scope_compile_profile(scene_fallback="work").profile is CompileProfile.WORK
    assert resolve_scope_compile_profile(scene_fallback="chat").profile is CompileProfile.LEGACY


def test_runtime_config_validation_and_raw_base_safety_net(tmp_path: Path) -> None:
    cfg_legacy = RuntimeConfig(data_dir=tmp_path / "legacy", compiler=_DUMMY_COMPILER)
    assert cfg_legacy.compile_profile is None
    assert cfg_legacy.raw_base is False

    cfg_work = RuntimeConfig(
        data_dir=tmp_path / "work",
        compiler=_DUMMY_COMPILER,
        compile_profile="work",
        raw_base=False,
    )
    assert cfg_work.compile_profile == "work"
    assert cfg_work.raw_base is True

    cfg_comp = RuntimeConfig(
        data_dir=tmp_path / "comp",
        compiler=_DUMMY_COMPILER,
        compile_profile="companion",
        raw_base=False,
    )
    assert cfg_comp.compile_profile == "companion"
    assert cfg_comp.raw_base is True

    cfg_scoped = RuntimeConfig(
        data_dir=tmp_path / "scoped",
        compiler=_DUMMY_COMPILER,
        scope_compile_profiles={"work:*": "work", "companion:*": "companion"},
        raw_base=False,
    )
    assert cfg_scoped.raw_base is True
    assert cfg_scoped.scope_compile_profiles == {
        "work:*": "work",
        "companion:*": "companion",
    }

    cfg_explicit_legacy = RuntimeConfig(
        data_dir=tmp_path / "explicit_legacy",
        compiler=_DUMMY_COMPILER,
        compile_profile="legacy",
        raw_base=False,
    )
    assert cfg_explicit_legacy.compile_profile == "legacy"
    assert cfg_explicit_legacy.raw_base is False

    with pytest.raises(ValueError, match="compile_profile"):
        RuntimeConfig(
            data_dir=tmp_path / "bad1", compiler=_DUMMY_COMPILER, compile_profile="nonexistent"
        )
    with pytest.raises(ValueError, match="compile_profile"):
        RuntimeConfig(
            data_dir=tmp_path / "bad2",
            compiler=_DUMMY_COMPILER,
            scope_compile_profiles={"work:*": "invalid_profile"},
        )
    with pytest.raises(ValueError, match="scope_compile_profiles"):
        RuntimeConfig(
            data_dir=tmp_path / "bad3",
            compiler=_DUMMY_COMPILER,
            scope_compile_profiles={"": "work"},
        )


def test_lossless_numeric_scrub() -> None:
    raw = "5月28日花了$120.50在14:30压测达到98.5%，耗时420ms，修改了第128行提交a1b2c3d"
    scrubbed = scrub_forbidden_numbers_lossless(raw, technical=True)
    assert "120.50" not in scrubbed
    assert "14:30" not in scrubbed
    assert "98.5%" not in scrubbed
    assert "420ms" not in scrubbed
    assert "128" not in scrubbed
    assert "a1b2c3d" not in scrubbed
    assert "压测" in scrubbed


def test_truespan_http_header_compile_profile_passthrough(tmp_path: Path) -> None:
    http_cfg = RuntimeConfig(
        data_dir=tmp_path / "ts_http",
        compiler=_DUMMY_COMPILER,
        host="127.0.0.1",
        port=0,
        compile_profile="companion",
        scope_compile_profiles={"work:*": "work"},
    )
    pool = TenantTrueSpanPool(
        data_dir=http_cfg.data_dir,
        tenant_isolation="shared",
        sqlite_path=http_cfg.data_dir / "ts.sqlite",
        compile_profile="companion",
        scope_compile_profiles={"work:*": "work"},
        encode_fn=local_ngram_encode,
        encoder_id="test-ngram",
        vector_dim=512,
        compile_fn=None,
        add_fallback_mode="deterministic",
    )
    httpd, svc = build_truespan_v41_server(http_cfg, service=pool)
    port = httpd.server_port
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/memory/add",
            data=json.dumps(
                {
                    "user_id": "carol",
                    "session_id": "s-hdr",
                    "messages": [{"role": "user", "content": "记录一次写作结构推演"}],
                },
                ensure_ascii=False,
            ).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "X-MRMem-Compile-Profile": "work",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            assert resp.status == 200
            body = json.loads(resp.read().decode("utf-8"))
        assert body["compile_profile"] == "work"
    finally:
        httpd.shutdown()
        httpd.server_close()
        svc.close()


def test_mcp_server_compile_profile_cli_env_schema_and_passthrough(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("MR_MEM_TRUESPAN_COMPILER_API_KEY", raising=False)
    monkeypatch.setenv("MR_MEM_TRUESPAN_ADD_FALLBACK_MODE", "deterministic")
    monkeypatch.setenv("MR_MEM_COMPILE_PROFILE", "work")

    monkeypatch.setattr("sys.stdin", io.StringIO('{"jsonrpc":"2.0","id":9,"method":"ping"}\n'))
    cap_out = io.StringIO()
    monkeypatch.setattr("sys.stdout", cap_out)
    assert mcp_main(["--sqlite-path", str(tmp_path / "cli_env.sqlite")]) == 0
    assert json.loads(cap_out.getvalue().strip())["id"] == 9

    monkeypatch.setattr("sys.stdin", io.StringIO('{"jsonrpc":"2.0","id":10,"method":"ping"}\n'))
    cap_out2 = io.StringIO()
    monkeypatch.setattr("sys.stdout", cap_out2)
    rc2 = mcp_main(
        [
            "--sqlite-path",
            str(tmp_path / "cli_arg.sqlite"),
            "--compile-profile",
            "companion",
        ]
    )
    assert rc2 == 0
    assert json.loads(cap_out2.getvalue().strip())["id"] == 10

    backend = _TrueSpanV41EmbeddedBackend(
        sqlite_path=str(tmp_path / "mcp_cp.sqlite"),
        compile_profile="work",
    )
    server = MrMemMcpServer(backend, user_id="dev1", allow_multi_user=False)
    messages = [
        {"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "memory_add",
                "arguments": {
                    "content": "完成 Stage D 双时间轴测试并归档。",
                    "session_id": "s-mcp",
                    "compile_profile": "companion",
                },
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "memory_add",
                "arguments": {
                    "content": "bad profile test",
                    "compile_profile": "not_a_profile",
                },
            },
        },
    ]
    try:
        replies = {m["id"]: server.handle_message(m) for m in messages}

        tools = {t["name"]: t for t in replies[1]["result"]["tools"]}
        add_props = tools["memory_add"]["inputSchema"]["properties"]
        assert "compile_profile" in add_props
        assert add_props["compile_profile"]["enum"] == ["work", "companion", "legacy"]

        assert replies[2]["result"]["isError"] is False
        add_res = json.loads(replies[2]["result"]["content"][0]["text"])
        assert add_res["compile_profile"] == "companion"

        assert replies[3]["result"]["isError"] is True
        assert "compile_profile" in replies[3]["result"]["content"][0]["text"]
    finally:
        backend.close()


def test_container_entrypoint_compile_profile_and_decision_on_bugfix(tmp_path: Path) -> None:
    mod = _load_entrypoint_module()

    cfg = mod.load_effective_config(
        {
            "MRMEM_CONFIG": str(DEFAULT_CONFIG_PATH),
            "MR_MEM_COMPILE_PROFILE": "work",
        }
    )
    assert cfg.compile_profile == "work"
    assert cfg.raw_base is True

    raw = json.loads(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    raw["decision"] = None
    cfg_path = tmp_path / "runtime_no_dec.json"
    cfg_path.write_text(json.dumps(raw), encoding="utf-8")

    with pytest.raises(ValueError, match="MR_MEM_DECISION_BASE_URL"):
        mod.load_effective_config(
            {
                "MRMEM_CONFIG": str(cfg_path),
                "MR_MEM_DECISION": "on",
            }
        )

    cfg_dec = mod.load_effective_config(
        {
            "MRMEM_CONFIG": str(cfg_path),
            "MR_MEM_DECISION": "on",
            "MR_MEM_DECISION_BASE_URL": "http://127.0.0.1:9000/v1",
            "MR_MEM_DECISION_API_KEY_ENV": "DEC_KEY",
            "MR_MEM_DECISION_MODEL": "decision-v2",
        }
    )
    assert cfg_dec.decision == {
        "base_url": "http://127.0.0.1:9000/v1",
        "api_key_env": "DEC_KEY",
        "model": "decision-v2",
    }
