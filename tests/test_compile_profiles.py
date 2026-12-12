"""Tests for dual compile profiles (legacy / companion / work), scope routing, raw_base safety net,
lossless numeric scrubbing, MCP/HTTP passthrough, and container_entrypoint fixes."""

from __future__ import annotations

import importlib.util
import io
import json
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from mr_mem.client import MrMemClient
from mr_mem.contracts import (
    PROFILE_POLICIES,
    CompileProfile,
    CompileProfilePolicy,
    resolve_scope_compile_profile,
    scrub_forbidden_numbers_lossless,
)
from mr_mem.mcp_server import MrMemMcpServer, _EmbeddedBackend
from mr_mem.mcp_server import main as mcp_main
from mr_mem_aml.compiler import CompileError, SemanticCompiler
from mr_mem_aml.config import RuntimeConfig
from mr_mem_aml.runtime import InvalidRequest, MemoryRuntime, validate_add
from mr_mem_aml.server import RuntimeHost, build_server
from mr_mem_aml.source_store import RawMessage

REPO_ROOT = Path(__file__).resolve().parents[1]
ENTRYPOINT_PATH = REPO_ROOT / "scripts" / "container_entrypoint.py"
DEFAULT_CONFIG_PATH = REPO_ROOT / "deploy" / "runtime.server.json"


def _load_entrypoint_module() -> Any:
    spec = importlib.util.spec_from_file_location("container_entrypoint_cp", ENTRYPOINT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_record(
    rid: str,
    role: str,
    content: str,
    *,
    session_id: str = "s1",
    index: int = 0,
) -> RawMessage:
    return RawMessage(
        record_id=rid,
        user_id="u1",
        session_id=session_id,
        request_id=f"req-{rid}",
        index=index,
        role=role,
        content=content,
        occurred_at=datetime(2026, 5, 28, 10, 0, tzinfo=UTC),
        fingerprint=f"fp-{rid}",
    )


class _ScriptedBackend:
    """Deterministic compiler backend returning scripted responses in sequence."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.prompts: list[str] = []

    def complete(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if not self._responses:
            raise AssertionError("No scripted responses left")
        return self._responses.pop(0)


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

    # 1. Per-request explicit override wins over everything
    p = resolve_scope_compile_profile(
        user_id="work:repo1",
        request_override="companion",
        scope_compile_profiles=scope_map,
        store_default="legacy",
        scene_fallback="work",
    )
    assert p.profile is CompileProfile.COMPANION

    # 2. Exact match in scope_compile_profiles
    p = resolve_scope_compile_profile(
        user_id="exact_vip",
        scope_compile_profiles=scope_map,
        store_default="companion",
    )
    assert p.profile is CompileProfile.WORK

    # 2b. Prefix match in scope_compile_profiles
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

    # 3. Store default when user_id doesn't match scope_compile_profiles
    assert (
        resolve_scope_compile_profile(
            user_id="other:bob",
            scope_compile_profiles=scope_map,
            store_default="companion",
        ).profile
        is CompileProfile.COMPANION
    )

    # 4. Fallback to scene when nothing configured: work -> WORK, chat -> LEGACY
    assert resolve_scope_compile_profile(scene_fallback="work").profile is CompileProfile.WORK
    assert resolve_scope_compile_profile(scene_fallback="chat").profile is CompileProfile.LEGACY


_DUMMY_COMPILER = {"type": "command", "argv": ["true"]}


def test_runtime_config_validation_and_raw_base_safety_net(tmp_path: Path) -> None:
    # Default compile_profile=None keeps raw_base=False (legacy protection)
    cfg_legacy = RuntimeConfig(data_dir=tmp_path / "legacy", compiler=_DUMMY_COMPILER)
    assert cfg_legacy.compile_profile is None
    assert cfg_legacy.raw_base is False

    # Explicit work or companion automatically forces raw_base=True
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

    # scope_compile_profiles containing work/companion also forces raw_base=True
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

    # Explicit legacy keeps raw_base=False
    cfg_explicit_legacy = RuntimeConfig(
        data_dir=tmp_path / "explicit_legacy",
        compiler=_DUMMY_COMPILER,
        compile_profile="legacy",
        raw_base=False,
    )
    assert cfg_explicit_legacy.compile_profile == "legacy"
    assert cfg_explicit_legacy.raw_base is False

    # Invalid values rejected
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


def test_work_vs_companion_vs_legacy_moves_gating_chat_scene() -> None:
    """In chat scene, work profile permits 0-user outcome SBs and collapses '继续',
    whereas companion enforces >=88% user coverage and bans orphan 0-user assistant SBs."""
    records = [
        _make_record("r1", "user", "继续"),
        _make_record(
            "r2",
            "assistant",
            "已完成路由模块拆分，定位并修复了状态机死锁阻碍，当前停在待补充回归用例阶段。",
        ),
    ]
    # Assistant-only outcome SB (M2 only; M1 is user '继续')
    work_answer = (
        "ANALYSIS:\n"
        "- M1 is a pure continuation ack; M2 records concrete progress and resolved blocker.\n"
        "JSON:\n"
        '[{"text": "拆分路由模块并修复状态机死锁，当前停在待补回归用例阶段", '
        '"turns": "M2", "status": "done"}]\n'
        "STOP: end\n"
    )

    # Work profile accepts 0-user outcome SB and skips continuation ack M1
    backend_work = _ScriptedBackend([work_answer])
    compiler_work = SemanticCompiler(backend_work, scene="chat", compile_profile="work", attempts=1)
    blocks = compiler_work.compile(tuple(records), ())
    assert len(blocks) == 1
    assert blocks[0].source_record_ids == ("r2",)
    assert "compile_profile=work" in backend_work.prompts[0]

    # Companion profile rejects 0-user assistant-only SB
    backend_comp = _ScriptedBackend([work_answer])
    compiler_comp = SemanticCompiler(
        backend_comp, scene="chat", compile_profile="companion", attempts=1
    )
    with pytest.raises(CompileError):
        compiler_comp.compile(tuple(records), ())
    assert "compile_profile=companion" in backend_comp.prompts[0]

    # Legacy profile keeps prompt completely free of profile notes and preserves legacy behavior
    backend_leg = _ScriptedBackend([work_answer])
    compiler_leg = SemanticCompiler(backend_leg, scene="chat", compile_profile=None, attempts=1)
    legacy_blocks = compiler_leg.compile(tuple(records), ())
    assert len(legacy_blocks) == 1
    assert "compile_profile=work" not in backend_leg.prompts[0]
    assert "compile_profile=companion" not in backend_leg.prompts[0]


def test_final_retry_lossless_numeric_scrub_preserves_topology_edges() -> None:
    """When final attempt only fails due to forbidden numbers/dates/units in SB.text,
    compiler scrubs text in-place and preserves all topology edges (after/updates/forgets)."""
    # First test standalone scrubber
    raw = "5月28日花了$120.50在14:30压测达到98.5%，耗时420ms，修改了第128行提交a1b2c3d"
    scrubbed = scrub_forbidden_numbers_lossless(raw, technical=True)
    assert "120.50" not in scrubbed
    assert "14:30" not in scrubbed
    assert "98.5%" not in scrubbed
    assert "420ms" not in scrubbed
    assert "128" not in scrubbed
    assert "a1b2c3d" not in scrubbed
    assert "压测" in scrubbed

    records = [
        _make_record("r1", "user", "我们把重试策略改成指数退避，放弃旧的固定间隔方案。"),
        _make_record("r2", "assistant", "已落地指数退避重试，旧方案已标记废弃。"),
    ]
    numeric_answer = (
        "ANALYSIS:\n"
        "- Retry strategy migrated.\n"
        "JSON:\n"
        '[{"text": "在5月28日将重试超时调为350ms并达成99.5%成功率，替换旧固定间隔方案", '
        '"turns": "M1-M2", "status": "done", '
        '"after": ["N1"], "updates": ["N2"], "forgets": ["N3"]}]\n'
        "STOP: end\n"
    )

    # Two attempts both emit forbidden numbers: attempt 1 retries,
    # attempt 2 (final) scrubs losslessly
    backend = _ScriptedBackend([numeric_answer, numeric_answer])
    compiler = SemanticCompiler(backend, scene="chat", compile_profile="work", attempts=2)
    blocks = compiler.compile(
        tuple(records),
        (),
        known_lines={
            "language": "zh",
            "steps": ["旧架构设计", "固定间隔重试配置", "废弃轮询脚本"],
        },
    )
    assert len(backend.prompts) == 2
    assert len(blocks) == 1
    blk = blocks[0]
    assert "350ms" not in blk.content
    assert "99.5%" not in blk.content
    assert "5月28日" not in blk.content
    # Topology edges strictly preserved!
    assert blk.after == ("N1",)
    assert blk.updates == ("N2",)
    assert blk.forgets == ("N3",)
    assert blk.source_record_ids == ("r1", "r2")


def test_runtime_and_http_header_compile_profile_passthrough(tmp_path: Path) -> None:
    cfg = RuntimeConfig(
        data_dir=tmp_path / "rt",
        compiler=_DUMMY_COMPILER,
        compile_profile="companion",
        scope_compile_profiles={"work:*": "work"},
    )
    assert cfg.raw_base is True

    # validate_add normalizes aliases and rejects invalid profiles
    validated = validate_add(
        {
            "request_id": "req-1",
            "user_id": "u1",
            "session_id": "s1",
            "messages": [{"role": "user", "content": "hello"}],
            "compile_profile": "coding",
        }
    )
    assert validated["compile_profile"] == "work"
    with pytest.raises(InvalidRequest, match="compile_profile"):
        validate_add(
            {
                "request_id": "req-2",
                "user_id": "u1",
                "session_id": "s1",
                "messages": [{"role": "user", "content": "hello"}],
                "compile_profile": "bogus",
            }
        )

    # MemoryRuntime.resolve_compile_profile honors scope map & per-user override
    rt = MemoryRuntime(cfg)
    assert rt.resolve_compile_profile("work:projA").profile is CompileProfile.WORK
    assert rt.resolve_compile_profile("alice").profile is CompileProfile.COMPANION
    rt.add(
        {
            "request_id": "req-hdr",
            "user_id": "alice",
            "session_id": "s1",
            "messages": [{"role": "user", "content": "设计重构方案"}],
            "compile_profile": "work",
        }
    )
    assert rt.resolve_compile_profile("alice").profile is CompileProfile.WORK

    # HTTP server reads X-MRMem-Compile-Profile header and MrMemClient sends it
    http_cfg = RuntimeConfig(
        data_dir=tmp_path / "rt_http",
        compiler=_DUMMY_COMPILER,
        host="127.0.0.1",
        port=0,
        compile_profile="companion",
        scope_compile_profiles={"work:*": "work"},
        compile_before_search=False,
    )
    host = RuntimeHost(MemoryRuntime, config=http_cfg)
    httpd = build_server(http_cfg, host)
    port = httpd.server_port
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        client = MrMemClient(f"http://127.0.0.1:{port}", token="")
        res = client.add(
            user_id="bob",
            session_id="s-http",
            messages=[{"role": "user", "content": "完成核心状态机重构"}],
            compile_profile="work",
        )
        assert res["success"] is True
        assert host.runtime is not None
        assert host.runtime.resolve_compile_profile("bob").profile is CompileProfile.WORK

        # Also verify raw HTTP header X-MRMem-Compile-Profile without body compile_profile
        import urllib.request

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/add",
            data=json.dumps(
                {
                    "request_id": "req-hdr-only",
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
        assert host.runtime.resolve_compile_profile("carol").profile is CompileProfile.WORK
    finally:
        httpd.shutdown()
        httpd.server_close()
        host.close()


def test_mcp_server_compile_profile_cli_env_schema_and_passthrough(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("MR_MEM_COMPILER_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("MR_MEM_COMPILE_PROFILE", "work")

    # Test CLI main() with MR_MEM_COMPILE_PROFILE env and explicit --compile-profile flag
    monkeypatch.setattr("sys.stdin", io.StringIO('{"jsonrpc":"2.0","id":9,"method":"ping"}\n'))
    cap_out = io.StringIO()
    monkeypatch.setattr("sys.stdout", cap_out)
    assert mcp_main(["--data-dir", str(tmp_path / "cli_env")]) == 0
    assert json.loads(cap_out.getvalue().strip())["id"] == 9

    monkeypatch.setattr("sys.stdin", io.StringIO('{"jsonrpc":"2.0","id":10,"method":"ping"}\n'))
    cap_out2 = io.StringIO()
    monkeypatch.setattr("sys.stdout", cap_out2)
    rc2 = mcp_main(["--data-dir", str(tmp_path / "cli_arg"), "--compile-profile", "companion"])
    assert rc2 == 0
    assert json.loads(cap_out2.getvalue().strip())["id"] == 10

    backend = _EmbeddedBackend(data_dir=str(tmp_path), compile_profile="work")
    assert backend.host.config.compile_profile == "work"
    assert backend.host.config.raw_base is True

    server = MrMemMcpServer(backend, user_id="dev1", allow_multi_user=False)
    messages = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/list",
        },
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
        tenant_rt = backend.host._tenants["dev1"].runtime
        assert tenant_rt is not None
        assert tenant_rt.resolve_compile_profile("dev1").profile is CompileProfile.COMPANION

        assert replies[3]["result"]["isError"] is True
        assert "compile_profile" in replies[3]["result"]["content"][0]["text"]
    finally:
        backend.close()


def test_container_entrypoint_compile_profile_and_decision_on_bugfix(tmp_path: Path) -> None:
    mod = _load_entrypoint_module()

    # MR_MEM_COMPILE_PROFILE override enables raw_base automatically
    cfg = mod.load_effective_config(
        {
            "MRMEM_CONFIG": str(DEFAULT_CONFIG_PATH),
            "MR_MEM_COMPILE_PROFILE": "work",
        }
    )
    assert cfg.compile_profile == "work"
    assert cfg.raw_base is True

    # Historical bugfix: MR_MEM_DECISION=on when config.decision is None must not silently pass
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

    # Supplying MR_MEM_DECISION_BASE_URL constructs the decision block properly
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
