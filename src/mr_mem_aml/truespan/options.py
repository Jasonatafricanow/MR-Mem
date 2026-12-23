"""Normalized runtime options shared by ``TrueSpanV41Service`` and ``TenantTrueSpanPool``."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from mr_mem_aml.truespan.decision_filter import GeminiDecisionFilter
from mr_mem_aml.truespan.providers import (
    _make_online_compiler,
    _make_sleep_llm,
    _resolve_encoder,
)
from mr_mem_aml.truespan.security import PrivacyPolicy, parse_env_bool

VALID_ADD_FALLBACK_MODES: tuple[str, ...] = ("deterministic", "online_llm")
_UNSET: Any = object()
_UNSET_DECISION_FILTER: Any = object()


def _resolve_add_fallback_mode(
    mode: str | None = None,
    *,
    env: Mapping[str, str] | None = None,
    explicit_compile_fn: bool = False,
) -> str:
    """Resolve `/v1/memory/add` no-inline fallback policy (`deterministic` by default for env/prod)."""
    if mode is not None:
        norm = str(mode).strip().lower()
        if norm not in VALID_ADD_FALLBACK_MODES:
            raise ValueError(
                f"add_fallback_mode must be one of {VALID_ADD_FALLBACK_MODES}, got {mode!r}"
            )
        return norm
    src = os.environ if env is None else env
    raw_mode = (src.get("MR_MEM_TRUESPAN_ADD_FALLBACK_MODE") or "").strip().lower()
    if raw_mode:
        if raw_mode not in VALID_ADD_FALLBACK_MODES:
            raise ValueError(
                "MR_MEM_TRUESPAN_ADD_FALLBACK_MODE must be one of "
                f"{VALID_ADD_FALLBACK_MODES}, got {raw_mode!r}"
            )
        return raw_mode
    raw_allow = src.get("MR_MEM_TRUESPAN_ALLOW_ONLINE_FALLBACK")
    if raw_allow is not None and str(raw_allow).strip():
        allow = parse_env_bool(
            raw_allow,
            default=False,
            name="MR_MEM_TRUESPAN_ALLOW_ONLINE_FALLBACK",
        )
        return "online_llm" if allow else "deterministic"
    if explicit_compile_fn:
        return "online_llm"
    return "deterministic"


@dataclass(frozen=True)
class TrueSpanRuntimeOptions:
    """Normalized env/override runtime options shared by `TrueSpanV41Service` & `TenantTrueSpanPool`."""

    data_dir: Path
    sqlite_path: Path | None
    compile_profile: str
    scope_compile_profiles: dict[str, str]
    encode_fn: Callable[[list[str]], np.ndarray]
    encoder_id: str | None
    vector_dim: int
    compile_fn: Callable[[str], str] | None
    compiler_model: str | None
    add_fallback_mode: str
    sleep_llm_fn: Callable[[str], str] | None
    sleep_llm_model: str | None
    offline_structural_sleep: bool
    span_dedup_enabled: bool
    privacy: PrivacyPolicy
    decision_filter: GeminiDecisionFilter | None

    @classmethod
    def from_env(
        cls,
        env: Mapping[str, str] | None = None,
        *,
        data_dir: str | Path | None = None,
        compile_profile: str | None = None,
        scope_compile_profiles: Mapping[str, str] | None = None,
        encode_fn: Callable[[list[str]], np.ndarray] | None = None,
        compile_fn: Callable[[str], str] | None = None,
        add_fallback_mode: str | None = None,
        sleep_llm_fn: Callable[[str], str] | None = _UNSET,
        sleep_llm_model: str | None = None,
        offline_structural_sleep: bool | None = None,
        span_dedup_enabled: bool | None = None,
        privacy: PrivacyPolicy | Mapping[str, Any] | None = None,
        decision_filter: GeminiDecisionFilter | None = _UNSET_DECISION_FILTER,
    ) -> TrueSpanRuntimeOptions:
        src = os.environ if env is None else env
        root = (
            Path(data_dir)
            if data_dir is not None
            else Path((src.get("MR_MEM_DATA_DIR") or "").strip() or (Path.home() / ".mr-mem"))
        )
        raw_db = (src.get("MR_MEM_SQLITE_PATH") or "").strip()
        sqlite_path = Path(raw_db) if raw_db else None

        prof = compile_profile
        if prof is None:
            raw_prof = (src.get("MR_MEM_COMPILE_PROFILE") or "").strip()
            prof = raw_prof if raw_prof else "legacy"

        scopes: dict[str, str] = dict(scope_compile_profiles or {})
        raw_scopes = (src.get("MR_MEM_SCOPE_PROFILES_JSON") or "").strip()
        if raw_scopes and not scope_compile_profiles:
            parsed = json.loads(raw_scopes)
            if not isinstance(parsed, dict):
                raise ValueError("MR_MEM_SCOPE_PROFILES_JSON must be a JSON object")
            scopes = {str(k): str(v) for k, v in parsed.items()}

        if encode_fn is None:
            resolved_encode, resolved_enc_id, resolved_dim = _resolve_encoder(src)
        else:
            resolved_encode, resolved_enc_id, resolved_dim = encode_fn, None, 512

        if compile_fn is None:
            resolved_compile, resolved_compiler_model = _make_online_compiler(src)
        else:
            resolved_compile, resolved_compiler_model = compile_fn, None

        eff_fallback_mode = _resolve_add_fallback_mode(
            add_fallback_mode,
            env=src,
            explicit_compile_fn=(compile_fn is not None),
        )
        if sleep_llm_fn is _UNSET:
            resolved_sleep_fn, resolved_sleep_model = _make_sleep_llm(src)
            if resolved_sleep_fn is None and compile_fn is not None:
                resolved_sleep_fn = compile_fn
                resolved_sleep_model = sleep_llm_model or "custom-compiler"
        else:
            resolved_sleep_fn = sleep_llm_fn
            resolved_sleep_model = sleep_llm_model

        eff_offline_sleep = (
            bool(offline_structural_sleep)
            if offline_structural_sleep is not None
            else parse_env_bool(src.get("MR_MEM_TRUESPAN_OFFLINE_STRUCTURAL_SLEEP"), default=False, name="MR_MEM_TRUESPAN_OFFLINE_STRUCTURAL_SLEEP")
        )
        eff_span_dedup = (
            bool(span_dedup_enabled)
            if span_dedup_enabled is not None
            else parse_env_bool(src.get("MR_MEM_TRUESPAN_SPAN_DEDUP"), default=True, name="MR_MEM_TRUESPAN_SPAN_DEDUP")
        )
        eff_privacy = (
            privacy
            if isinstance(privacy, PrivacyPolicy)
            else PrivacyPolicy.from_env(src, privacy=privacy if isinstance(privacy, Mapping) else None)
        )
        eff_decision = (
            GeminiDecisionFilter.from_env(src, privacy=eff_privacy)
            if decision_filter is _UNSET_DECISION_FILTER
            else decision_filter
        )
        return cls(
            data_dir=root, sqlite_path=sqlite_path, compile_profile=prof,
            scope_compile_profiles=scopes, encode_fn=resolved_encode,
            encoder_id=resolved_enc_id, vector_dim=resolved_dim,
            compile_fn=resolved_compile, compiler_model=resolved_compiler_model,
            add_fallback_mode=eff_fallback_mode, sleep_llm_fn=resolved_sleep_fn,
            sleep_llm_model=sleep_llm_model or resolved_sleep_model,
            offline_structural_sleep=eff_offline_sleep, span_dedup_enabled=eff_span_dedup,
            privacy=eff_privacy, decision_filter=eff_decision,
        )

    def common_kwargs(self) -> dict[str, Any]:
        return {
            "compile_profile": self.compile_profile,
            "scope_compile_profiles": self.scope_compile_profiles,
            "encode_fn": self.encode_fn,
            "encoder_id": self.encoder_id,
            "vector_dim": self.vector_dim,
            "compile_fn": self.compile_fn,
            "compiler_model": self.compiler_model,
            "add_fallback_mode": self.add_fallback_mode,
            "sleep_llm_fn": self.sleep_llm_fn,
            "sleep_llm_model": self.sleep_llm_model,
            "offline_structural_sleep": self.offline_structural_sleep,
            "span_dedup_enabled": self.span_dedup_enabled,
            "privacy": self.privacy,
            "decision_filter": self.decision_filter,
        }
