"""Validate deployment settings without sending any provider requests, then serve."""

from __future__ import annotations

import json
import os
import signal
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from mr_mem_aml.config import RuntimeConfig
from mr_mem_aml.server import serve

_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})
_FALSE_VALUES = frozenset({"0", "false", "no", "off"})


def _parse_bool(raw: str, name: str) -> bool:
    lowered = raw.strip().lower()
    if lowered in _TRUE_VALUES:
        return True
    if lowered in _FALSE_VALUES:
        return False
    raise ValueError(f"{name} must be a boolean ('true'/'false'/'1'/'0'/'on'/'off'), got {raw!r}")


def _env_value(env: Mapping[str, str], name: str) -> str | None:
    raw = env.get(name)
    if raw is None:
        return None
    stripped = raw.strip()
    return stripped or None


def load_effective_config(
    env: Mapping[str, str] | None = None,
    config_path: Path | str | None = None,
) -> RuntimeConfig:
    """Load RuntimeConfig and apply container environment overrides before API-key checks."""
    source_env = os.environ if env is None else env
    path = (
        config_path
        or _env_value(source_env, "MRMEM_CONFIG")
        or "/app/deploy/runtime.server.json"
    )
    config = RuntimeConfig.load(path)
    updates: dict[str, Any] = {}

    if (raw := _env_value(source_env, "MR_MEM_TZ_MINUTES")) is not None:
        updates["tz_minutes"] = int(raw)

    if (raw := _env_value(source_env, "MR_MEM_SCOPE_MODE")) is not None:
        updates["tenant_isolation"] = raw

    if (raw := _env_value(source_env, "MR_MEM_TENANT_ISOLATION")) is not None:
        updates["tenant_isolation"] = raw

    if (raw := _env_value(source_env, "MR_MEM_POLICY_PROFILE")) is not None:
        updates["policy_profile"] = raw

    if (raw := _env_value(source_env, "MR_MEM_COMPILE_PROFILE")) is not None:
        updates["compile_profile"] = raw

    if (raw := _env_value(source_env, "MR_MEM_ENGINE_MODE")) is not None:
        updates["engine_mode"] = raw.lower()

    if (raw := _env_value(source_env, "MR_MEM_SQLITE_PATH")) is not None:
        updates["sqlite_path"] = raw

    if (raw := _env_value(source_env, "MR_MEM_SCOPE_PROFILES_JSON")) is not None:
        try:
            parsed_scopes = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"MR_MEM_SCOPE_PROFILES_JSON must be valid JSON: {exc}") from exc
        if not isinstance(parsed_scopes, dict):
            raise ValueError("MR_MEM_SCOPE_PROFILES_JSON must be a JSON object")
        updates["scope_compile_profiles"] = {str(k): str(v) for k, v in parsed_scopes.items()}

    if (raw := _env_value(source_env, "MR_MEM_LINE_PROFILE")) is not None:
        line_read = dict(config.line_read or {})
        line_read["profile"] = raw
        updates["line_read"] = line_read

    if (raw := _env_value(source_env, "MR_MEM_DECISION")) is not None:
        lowered = raw.lower()
        if lowered in ("off", "none", "false", "0"):
            updates["decision"] = None
        elif lowered in ("on", "true", "1"):
            if config.decision is None:
                base_url = _env_value(source_env, "MR_MEM_DECISION_BASE_URL")
                base_url_env = _env_value(source_env, "MR_MEM_DECISION_BASE_URL_ENV")
                if not base_url and not base_url_env:
                    raise ValueError(
                        "MR_MEM_DECISION='on' requires a 'decision' block in RuntimeConfig "
                        "or MR_MEM_DECISION_BASE_URL / MR_MEM_DECISION_BASE_URL_ENV"
                    )
                dec_cfg: dict[str, Any] = {}
                if base_url:
                    dec_cfg["base_url"] = base_url
                if base_url_env:
                    dec_cfg["base_url_env"] = base_url_env
                api_key_env = _env_value(source_env, "MR_MEM_DECISION_API_KEY_ENV")
                if api_key_env is not None:
                    dec_cfg["api_key_env"] = api_key_env
                if (model := _env_value(source_env, "MR_MEM_DECISION_MODEL")) is not None:
                    dec_cfg["model"] = model
                updates["decision"] = dec_cfg
        else:
            raise ValueError(f"MR_MEM_DECISION must be 'off' or 'on', got {raw!r}")

    if (raw := _env_value(source_env, "MR_MEM_COMPILE_BEFORE_SEARCH")) is not None:
        updates["compile_before_search"] = _parse_bool(raw, "MR_MEM_COMPILE_BEFORE_SEARCH")

    if (raw := _env_value(source_env, "MR_MEM_SEARCH_CLOSES_TAIL")) is not None:
        bg = dict(config.background_compile or {})
        bg["search_closes_tail"] = _parse_bool(raw, "MR_MEM_SEARCH_CLOSES_TAIL")
        updates["background_compile"] = bg

    if (raw := _env_value(source_env, "MRMEM_COMPILE_CONCURRENCY")) is not None:
        updates["compile_concurrency"] = int(raw)

    return replace(config, **updates) if updates else config


def missing_required_env(
    config: RuntimeConfig,
    env: Mapping[str, str] | None = None,
) -> list[str]:
    """Return sorted required auth/provider env var names missing from ``env``."""
    source_env = os.environ if env is None else env
    required = {config.auth_token_env}
    if config.engine_mode != "truespan_v41":
        for spec in (config.compiler, config.embedding, config.decision):
            if spec and spec.get("api_key_env"):
                required.add(spec["api_key_env"])
    return sorted(name for name in required if name and not source_env.get(name, "").strip())


def main() -> None:
    config = load_effective_config(os.environ)
    missing = missing_required_env(config, os.environ)
    if missing:
        raise SystemExit("Missing environment variables: " + ", ".join(missing))

    def stop(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    serve(config)


if __name__ == "__main__":
    main()
