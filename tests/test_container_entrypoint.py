"""Tests for scripts/container_entrypoint.py environment overrides and key validation."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
ENTRYPOINT_PATH = REPO_ROOT / "scripts" / "container_entrypoint.py"
DEFAULT_CONFIG_PATH = REPO_ROOT / "deploy" / "runtime.server.json"


def _load_entrypoint_module() -> Any:
    spec = importlib.util.spec_from_file_location("container_entrypoint", ENTRYPOINT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_load_effective_config_preserves_json_defaults() -> None:
    mod = _load_entrypoint_module()
    cfg = mod.load_effective_config({"MRMEM_CONFIG": str(DEFAULT_CONFIG_PATH)})
    assert cfg.engine_mode == "truespan_v41"
    assert cfg.tz_minutes == 0
    assert cfg.tenant_isolation == "shared"
    assert cfg.policy_profile == "aml_benchmark"
    assert cfg.line_read is not None and cfg.line_read["profile"] == "elastic"
    assert cfg.decision is not None and cfg.decision["api_key_env"] == "QWEN_PLAN_API_KEY"
    assert cfg.compile_before_search is True
    assert cfg.background_compile is not None
    assert "search_closes_tail" not in cfg.background_compile
    assert cfg.compile_concurrency == 8


def test_load_effective_config_applies_all_env_overrides() -> None:
    mod = _load_entrypoint_module()
    env = {
        "MRMEM_CONFIG": str(DEFAULT_CONFIG_PATH),
        "MR_MEM_TZ_MINUTES": "480",
        "MR_MEM_SCOPE_MODE": "per_user",
        "MR_MEM_POLICY_PROFILE": "production_assistant",
        "MR_MEM_LINE_PROFILE": "compact",
        "MR_MEM_DECISION": "off",
        "MR_MEM_COMPILE_BEFORE_SEARCH": "false",
        "MR_MEM_SEARCH_CLOSES_TAIL": "false",
        "MRMEM_COMPILE_CONCURRENCY": "4",
    }
    cfg = mod.load_effective_config(env)
    assert cfg.tz_minutes == 480
    assert cfg.tenant_isolation == "per_user"
    assert cfg.policy_profile == "production_assistant"
    assert cfg.line_read is not None
    assert cfg.line_read["profile"] == "compact"
    assert cfg.line_read["readout_tokens"] == 110000
    assert cfg.decision is None
    assert cfg.compile_before_search is False
    assert cfg.background_compile is not None
    assert cfg.background_compile["search_closes_tail"] is False
    assert cfg.background_compile["search_wait"] == 15
    assert cfg.compile_concurrency == 4


def test_decision_off_skips_decision_api_key_requirement(tmp_path: Path) -> None:
    mod = _load_entrypoint_module()
    raw = json.loads(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    raw["decision"]["api_key_env"] = "DECISION_ONLY_API_KEY"
    cfg_path = tmp_path / "runtime.json"
    cfg_path.write_text(json.dumps(raw), encoding="utf-8")

    base_env = {
        "MRMEM_CONFIG": str(cfg_path),
        "MRMEM_AML_TOKEN": "tok-test",
        "QWEN_PLAN_API_KEY": "qwen-test",
        "DASHSCOPE_API_KEY": "dash-test",
    }
    # Default truespan_v41 mode does not require legacy provider/decision API keys
    cfg_default = mod.load_effective_config(base_env)
    assert cfg_default.engine_mode == "truespan_v41"
    assert mod.missing_required_env(cfg_default, base_env) == []

    # Legacy compatibility mode still enforces decision key when MR_MEM_DECISION=on
    cfg_on = mod.load_effective_config(
        {**base_env, "MR_MEM_ENGINE_MODE": "legacy", "MR_MEM_DECISION": "on"}
    )
    assert cfg_on.decision is not None
    assert mod.missing_required_env(cfg_on, base_env) == ["DECISION_ONLY_API_KEY"]

    cfg_off = mod.load_effective_config(
        {**base_env, "MR_MEM_ENGINE_MODE": "legacy", "MR_MEM_DECISION": "off"}
    )
    assert cfg_off.decision is None
    assert mod.missing_required_env(cfg_off, base_env) == []


def test_load_effective_config_rejects_invalid_values() -> None:
    mod = _load_entrypoint_module()
    base = {"MRMEM_CONFIG": str(DEFAULT_CONFIG_PATH)}

    with pytest.raises(ValueError, match="tenant_isolation"):
        mod.load_effective_config({**base, "MR_MEM_SCOPE_MODE": "invalid"})

    with pytest.raises(ValueError, match="MR_MEM_DECISION"):
        mod.load_effective_config({**base, "MR_MEM_DECISION": "maybe"})

    with pytest.raises(ValueError, match="MR_MEM_COMPILE_BEFORE_SEARCH"):
        mod.load_effective_config({**base, "MR_MEM_COMPILE_BEFORE_SEARCH": "notabool"})

    with pytest.raises(ValueError, match="line_read profile"):
        mod.load_effective_config({**base, "MR_MEM_LINE_PROFILE": "unknown"})


def test_main_checks_keys_after_overrides_and_invokes_serve(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = _load_entrypoint_module()
    raw = json.loads(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    raw["decision"]["api_key_env"] = "DECISION_ONLY_API_KEY"
    cfg_path = tmp_path / "runtime.json"
    cfg_path.write_text(json.dumps(raw), encoding="utf-8")

    monkeypatch.setenv("MRMEM_CONFIG", str(cfg_path))
    monkeypatch.delenv("MRMEM_AML_TOKEN", raising=False)
    monkeypatch.setenv("QWEN_PLAN_API_KEY", "qwen-test")
    monkeypatch.setenv("DASHSCOPE_API_KEY", "dash-test")
    monkeypatch.delenv("DECISION_ONLY_API_KEY", raising=False)

    # Default truespan_v41 requires auth_token_env (MRMEM_AML_TOKEN)
    with pytest.raises(SystemExit, match="MRMEM_AML_TOKEN"):
        mod.main()

    monkeypatch.setenv("MRMEM_AML_TOKEN", "tok-test")
    # Explicit legacy mode still requires DECISION_ONLY_API_KEY when MR_MEM_DECISION is unset
    monkeypatch.setenv("MR_MEM_ENGINE_MODE", "legacy")
    monkeypatch.delenv("MR_MEM_DECISION", raising=False)
    with pytest.raises(SystemExit, match="DECISION_ONLY_API_KEY"):
        mod.main()

    served: list[Any] = []
    monkeypatch.delenv("MR_MEM_ENGINE_MODE", raising=False)
    monkeypatch.setenv("MR_MEM_DECISION", "off")
    monkeypatch.setenv("MR_MEM_SCOPE_MODE", "per_user")
    monkeypatch.setenv("MR_MEM_POLICY_PROFILE", "production_assistant")
    monkeypatch.setenv("MR_MEM_TZ_MINUTES", "480")
    monkeypatch.setattr(mod, "serve", lambda cfg: served.append(cfg))

    mod.main()
    assert len(served) == 1
    assert served[0].engine_mode == "truespan_v41"
    assert served[0].decision is None
    assert served[0].tenant_isolation == "per_user"
    assert served[0].policy_profile == "production_assistant"
    assert served[0].tz_minutes == 480
