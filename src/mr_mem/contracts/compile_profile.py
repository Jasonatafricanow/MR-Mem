"""
Per-Store and Per-Scope Compile Profile Contract for MR-Mem
(`src/mr_mem/contracts/compile_profile.py`).

Unifies Coding (`Build`) and Writing (`文字类工作`) under the lean 2-axis `work` profile while
keeping `companion` for personal/lifestyle chat and `legacy` for 100% byte-identical Gen-1
(`v0.1.0-gen1`) benchmark replay.
"""
from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum


class CompileProfile(StrEnum):
    # Preserves v0.1.0-gen1 / Arm 10b (63.02) 122/122 zero-diff behavior
    LEGACY = "legacy"
    # Personal/lifestyle chat: >=88% user coverage, 0-user SB ban, personal habit/event retention
    COMPANION = "companion"
    # Coding (Build) & Writing: 2-axis outcome+decision skeleton, forces raw_base=True
    WORK = "work"


@dataclass(frozen=True, slots=True)
class CompileProfilePolicy:
    profile: CompileProfile
    min_user_span_coverage: float
    allow_zero_user_outcome_sb: bool
    max_assistant_bound_ratio: float
    force_raw_base_fallback: bool
    collapse_continuation_acks_to_noop: bool
    enable_final_retry_numeric_scrub: bool


PROFILE_POLICIES: dict[CompileProfile, CompileProfilePolicy] = {
    CompileProfile.LEGACY: CompileProfilePolicy(
        profile=CompileProfile.LEGACY,
        min_user_span_coverage=0.88,
        allow_zero_user_outcome_sb=False,
        max_assistant_bound_ratio=0.55,
        force_raw_base_fallback=False,
        collapse_continuation_acks_to_noop=False,
        enable_final_retry_numeric_scrub=False,
    ),
    CompileProfile.COMPANION: CompileProfilePolicy(
        profile=CompileProfile.COMPANION,
        min_user_span_coverage=0.88,
        allow_zero_user_outcome_sb=False,
        max_assistant_bound_ratio=0.55,
        force_raw_base_fallback=True,
        collapse_continuation_acks_to_noop=False,
        enable_final_retry_numeric_scrub=True,
    ),
    CompileProfile.WORK: CompileProfilePolicy(
        profile=CompileProfile.WORK,
        min_user_span_coverage=0.0,
        allow_zero_user_outcome_sb=True,
        max_assistant_bound_ratio=0.88,
        force_raw_base_fallback=True,
        collapse_continuation_acks_to_noop=True,
        enable_final_retry_numeric_scrub=True,
    ),
}

_ALIASES: dict[str, CompileProfile] = {
    "legacy": CompileProfile.LEGACY,
    "aml": CompileProfile.LEGACY,
    "companion": CompileProfile.COMPANION,
    "chat": CompileProfile.COMPANION,
    "life": CompileProfile.COMPANION,
    "personal": CompileProfile.COMPANION,
    "work": CompileProfile.WORK,
    "build": CompileProfile.WORK,
    "coding": CompileProfile.WORK,
    "writing": CompileProfile.WORK,
}


def parse_compile_profile(
    value: str | CompileProfile | None,
    *,
    default: CompileProfile = CompileProfile.LEGACY,
) -> CompileProfile:
    if value is None:
        return default
    if isinstance(value, CompileProfile):
        return value
    key = str(value).strip().lower()
    if key not in _ALIASES:
        raise ValueError(f"Unsupported compile_profile {value!r}; valid values: {sorted(_ALIASES)}")
    return _ALIASES[key]


def resolve_scope_compile_profile(
    *,
    user_id: str | None = None,
    request_override: str | None = None,
    scope_compile_profiles: Mapping[str, str] | None = None,
    store_default: str | CompileProfile | None = None,
    scene_fallback: str = "chat",
) -> CompileProfilePolicy:
    """
    Deterministic precedence for compile profile resolution:
    1. Per-request explicit override (`memory_add(compile_profile=...)` / HTTP header)
    2. Per-scope / per-tenant mapping in `RuntimeConfig.scope_compile_profiles[user_id]`
       (supports exact or prefix `work:*` match)
    3. Store-wide `RuntimeConfig.compile_profile`
    4. Fallback from `RuntimeConfig.scene` (`scene == 'work'` -> `WORK`,
       else `LEGACY` to protect existing 508 tests!)
    """
    if request_override is not None and str(request_override).strip():
        prof = parse_compile_profile(request_override)
        return PROFILE_POLICIES[prof]

    if user_id and scope_compile_profiles:
        uid = user_id.strip()
        if uid in scope_compile_profiles:
            return PROFILE_POLICIES[parse_compile_profile(scope_compile_profiles[uid])]
        for prefix, mapped in scope_compile_profiles.items():
            if prefix.endswith("*") and uid.startswith(prefix[:-1]):
                return PROFILE_POLICIES[parse_compile_profile(mapped)]

    if store_default is not None:
        return PROFILE_POLICIES[parse_compile_profile(store_default)]

    if scene_fallback == "work":
        return PROFILE_POLICIES[CompileProfile.WORK]
    return PROFILE_POLICIES[CompileProfile.LEGACY]


def scrub_forbidden_numbers_lossless(text: str, *, technical: bool = True) -> str:
    """Lossless final-retry numeric/date/line scrubber preserving topology edges instead of
    dropping the compile window."""
    t = (text or "").strip()
    if not t:
        return t
    pats: list[tuple[re.Pattern[str], str]] = [
        (re.compile(r"[$€£¥]\s*\d+(?:,\d{3})*(?:\.\d+)?"), "若干金额"),
        (re.compile(r"(?<!\d)\d{1,2}:\d{2}(?!\d)"), "特定时刻"),
        (re.compile(r"(?<!\d)\d+(?:\.\d+)?\s*%"), "一定比例"),
        (
            re.compile(r"(?:(?:19|20)\d{2}\s*年\s*)?(?<!\d)\d{1,2}\s*月\s*\d{1,2}\s*[日号]"),
            "此前日期",
        ),
        (
            re.compile(
                r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2}"
                r"(?:,\s*(?:19|20)\d{2})?(?!\d)",
                re.IGNORECASE,
            ),
            "earlier date",
        ),
        (re.compile(r"(?<![A-Za-z0-9_-])(?:19|20)\d{2}\s*年?"), ""),
        (re.compile(r"(?<![A-Za-z0-9_-])\d{5,}(?![A-Za-z0-9_-])"), "多位数"),
    ]
    if technical:
        pats.extend(
            [
                (
                    re.compile(
                        r"(?<!\d)\d+(?:\.\d+)?\s*(?:ms|msec|sec|seconds|MB|GB|KB|"
                        r"chars|tokens|毫秒|秒|字符)(?![a-zA-Z])",
                        re.IGNORECASE,
                    ),
                    "实测开销",
                ),
                (
                    re.compile(
                        r"(?:\b(?:L\d{2,5}|lines?\s+\d{1,5})\b|第\s*\d{1,5}\s*行)",
                        re.IGNORECASE,
                    ),
                    "对应代码处",
                ),
                (
                    re.compile(
                        r"(?<![0-9a-zA-Z_])(?=[0-9a-f]{7,40}(?![0-9a-zA-Z_]))"
                        r"(?:[0-9]+[a-f]|[a-f]+[0-9])[0-9a-f]*"
                    ),
                    "目标提交",
                ),
                (re.compile(r"(?<!\d)\d+\.\d+(?!\d)"), "实测指标"),
            ]
        )
    for pat, rep in pats:
        t = pat.sub(rep, t)
    return re.sub(r"\s{2,}", " ", t).strip(" ，,、;；")
