"""Unified TrueSpan v4.3 Security Kernel (zero third-party heavy dependencies).

Single source of truth for:
1. ADR-0011 credential & PII redaction (shared with ``mr_mem_aml.redaction``).
2. Pre-persistence ingest gate (``scrub_ingest_payload`` / ``scrub_ingest_text``).
3. Loopback reverse-proxy-proof egress redaction with static KV-prefix invariance
   (``scrub_compiler_prompt`` / ``split_and_scrub_compiler_prompt``).
4. Scoped Principal Token three-dimensional authentication & authorization
   (``PrincipalAuthPolicy``: capability x user_id x scope + read_tier + admin separation).
5. Public-domain zero-raw-span abstract-only readout projection
   (``project_search_abstract_only``).
6. Tamper-evident SHA-256 hash-chain audit ledger (``AuditLedger``).
"""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import json
import os
import re
import sqlite3
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

STATIC_SYSTEM_PREFIX_END = "<!-- STATIC_SYSTEM_PREFIX_END -->"

VALID_INGEST_MODES = ("off", "credentials", "strict_pii")
VALID_TRUST_ZONES = ("local", "cloud")
VALID_COMPILER_TRUST_ZONES = ("local_model", "local", "cloud", "proxy")
VALID_CAPABILITIES = frozenset(
    {
        "memory.read",
        "memory.write",
        "memory.sleep",
        "memory.purge",
        "admin",
        "consensus.read",
        "consensus.observe",
        "consensus.resolve",
        "consensus.admin",
    }
)
CONSENSUS_CAPABILITIES = frozenset(
    {
        "consensus.read",
        "consensus.observe",
        "consensus.resolve",
        "consensus.admin",
    }
)
VALID_CONSENSUS_CHANNELS = frozenset(
    {
        "owner_explicit",
        "tool_verified",
        "sleep_curated",
        "agent_observed",
    }
)
VALID_READ_TIERS = frozenset({"full", "abstract_only"})

_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})
_FALSE_VALUES = frozenset({"0", "false", "no", "off"})


class InvalidRequest(ValueError):
    """Client input or policy violation mapped to HTTP 400."""


class ForbiddenRequest(PermissionError):
    """Authorization or read-tier policy violation mapped to HTTP 403."""


def set_secure_permissions(path: Path | str, *, is_dir: bool = False) -> None:
    """Apply restrictive POSIX permissions (0o700 dirs / 0o600 files) where supported."""
    if os.name == "nt":
        return
    p = Path(path)
    if p.exists():
        os.chmod(p, 0o700 if is_dir else 0o600)


def parse_env_bool(raw: str | None, *, default: bool = False, name: str = "flag") -> bool:
    if raw is None or not raw.strip():
        return default
    lowered = raw.strip().lower()
    if lowered in _TRUE_VALUES:
        return True
    if lowered in _FALSE_VALUES:
        return False
    raise ValueError(f"{name} must be a boolean ('1'/'0'/'true'/'false'), got {raw!r}")


# ---------------------------------------------------------------------------
# 1. ADR-0011 High-risk credential & PII patterns (single source of truth)
# ---------------------------------------------------------------------------

_PEM_PRIVATE_KEY_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]+?-----END [A-Z0-9 ]*PRIVATE KEY-----"
)
_BEARER_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?i:bearer|token)[\s:=]+[A-Za-z0-9._~+/=-]{12,}"
)
_KV_SECRET_RE = re.compile(
    r"(?i:((?:api[_-]?key|access[_-]?token|auth[_-]?token|secret[_-]?(?:key|token)"
    r"|password|x-api-key)\s*[:=]\s*['\"]?))[A-Za-z0-9._~+/=-]{8,}"
)
_URL_QUERY_SECRET_RE = re.compile(
    r"([?&](?:api[_-]?key|key|token|access_token|secret)=)[^&\s\"']+",
    re.IGNORECASE,
)
# Prefix-based keys intentionally avoid `\b` because Python 3 `\w` includes CJK characters.
_PREFIX_SECRET_RES = (
    re.compile(r"(?<![A-Za-z0-9_-])(?:sk|pk)-[A-Za-z0-9_-]{16,}(?![A-Za-z0-9_-])"),
    re.compile(r"(?<![A-Za-z0-9_])ghp_[A-Za-z0-9]{20,}(?![A-Za-z0-9])"),
    re.compile(r"(?<![A-Za-z0-9_])github_pat_[A-Za-z0-9_]{20,}(?![A-Za-z0-9_])"),
    re.compile(r"(?<![A-Za-z0-9_-])xox[baprs]-[A-Za-z0-9-]{10,}(?![A-Za-z0-9-])"),
    re.compile(r"(?<![A-Za-z0-9])AKIA[0-9A-Z]{16}(?![A-Za-z0-9])"),
)

_ALL_SECRET_RES = (
    _PEM_PRIVATE_KEY_RE,
    _BEARER_TOKEN_RE,
    _KV_SECRET_RE,
    _URL_QUERY_SECRET_RE,
    *_PREFIX_SECRET_RES,
)

# High-sensitivity PII patterns (ADR-0011: natural personal names are preserved by default)
_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?![A-Za-z])"
)
_ID_CARD_RE = re.compile(
    r"(?<!\d)[1-9]\d{5}(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{3}[\dXx](?!\d)"
)
_BANK_CARD_RE = re.compile(r"(?<!\d)\d{14,19}(?!\d)")
_PHONE_RE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")


def contains_secret(text: str) -> bool:
    if not text:
        return False
    return any(pattern.search(text) is not None for pattern in _ALL_SECRET_RES)


def redact_secrets(text: str) -> str:
    if not text:
        return text
    out = _PEM_PRIVATE_KEY_RE.sub("[REDACTED_SECRET]", text)
    out = _URL_QUERY_SECRET_RE.sub(r"\1[REDACTED_SECRET]", out)
    out = _BEARER_TOKEN_RE.sub("[REDACTED_SECRET]", out)
    out = _KV_SECRET_RE.sub(r"\1[REDACTED_SECRET]", out)
    for pattern in _PREFIX_SECRET_RES:
        out = pattern.sub("[REDACTED_SECRET]", out)
    return out


def _is_probable_bank_card(digits: str) -> bool:
    if not (14 <= len(digits) <= 19) or not digits.isdigit():
        return False
    if len(set(digits)) == 1:
        return False
    total = 0
    for idx, ch in enumerate(reversed(digits)):
        d = ord(ch) - 48
        if idx % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def redact_pii_text(text: str) -> str:
    if not text:
        return text
    out = _EMAIL_RE.sub("[EMAIL]", text)
    out = _ID_CARD_RE.sub("[ID_CARD]", out)
    out = _BANK_CARD_RE.sub(
        lambda m: "[BANK_CARD]" if _is_probable_bank_card(m.group(0)) else m.group(0),
        out,
    )
    out = _PHONE_RE.sub("[PHONE]", out)
    return out


def extract_secret_matches(text: str) -> set[str]:
    """Extract normalized sensitive credential spans present in ``text``."""
    if not text:
        return set()
    found: set[str] = set()
    for pat in _ALL_SECRET_RES:
        for m in pat.finditer(text):
            val = m.group(0).strip()
            if val:
                found.add(val)
    return found


def extract_pii_matches(text: str) -> set[str]:
    """Extract normalized high-sensitivity PII matches (email, ID card, phone, Luhn bank card)."""
    if not text:
        return set()
    found: set[str] = set()
    for pat in (_EMAIL_RE, _ID_CARD_RE, _PHONE_RE):
        for m in pat.finditer(text):
            found.add(m.group(0).lower())
    for m in _BANK_CARD_RE.finditer(text):
        val = m.group(0)
        if _is_probable_bank_card(val):
            found.add(val)
    return found


def sanitize_log_text(val: object, *, limit: int = 300) -> str:
    """Permanently-active log & error sanitizer (independent of privacy config)."""
    cleaned = redact_secrets(str(val))
    if limit > 0 and len(cleaned) > limit:
        return cleaned[:limit]
    return cleaned


# ---------------------------------------------------------------------------
# 2. Pre-persistence ingest gate
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PrivacyPolicy:
    """TrueSpan privacy & egress protection configuration."""

    ingest_mode: str = "off"
    reject_on_secret: bool = False
    egress_scrub: bool = True
    egress_redact_pii: bool = True
    compiler_trust_zone: str | None = None

    def __post_init__(self) -> None:
        if self.ingest_mode not in VALID_INGEST_MODES:
            raise ValueError(f"privacy.ingest_mode must be one of {VALID_INGEST_MODES}")
        if not isinstance(self.reject_on_secret, bool):
            raise ValueError("privacy.reject_on_secret must be a boolean")
        if self.compiler_trust_zone is not None and (
            self.compiler_trust_zone not in VALID_COMPILER_TRUST_ZONES
        ):
            raise ValueError(
                f"compiler_trust_zone must be one of {VALID_COMPILER_TRUST_ZONES}, "
                f"got {self.compiler_trust_zone!r}"
            )

    @classmethod
    def from_env(
        cls,
        env: Mapping[str, str] | None = None,
        *,
        privacy: Mapping[str, Any] | None = None,
    ) -> PrivacyPolicy:
        src = os.environ if env is None else env
        p = dict(privacy or {})

        raw_mode = src.get("MR_MEM_INGEST_REDACT_MODE")
        ingest_mode = (
            raw_mode.strip().lower()
            if (raw_mode is not None and raw_mode.strip())
            else str(p.get("ingest_mode", "off")).strip().lower()
        )

        raw_reject = src.get("MR_MEM_REJECT_ON_SECRET")
        if raw_reject is not None and raw_reject.strip():
            reject_on_secret = parse_env_bool(
                raw_reject, default=False, name="MR_MEM_REJECT_ON_SECRET"
            )
        else:
            reject_on_secret = bool(p.get("reject_on_secret", False))

        raw_egress = src.get("MR_MEM_TRUESPAN_SCRUB_EGRESS")
        if raw_egress is not None and raw_egress.strip():
            egress_scrub = parse_env_bool(
                raw_egress, default=True, name="MR_MEM_TRUESPAN_SCRUB_EGRESS"
            )
        else:
            egress_scrub = bool(p.get("cloud_redact_credentials", True))

        raw_pii = src.get("MR_MEM_TRUESPAN_REDACT_PII")
        if raw_pii is not None and raw_pii.strip():
            egress_redact_pii = parse_env_bool(
                raw_pii, default=True, name="MR_MEM_TRUESPAN_REDACT_PII"
            )
        elif "cloud_redact_pii" in p:
            egress_redact_pii = bool(p["cloud_redact_pii"])
        else:
            egress_redact_pii = True

        raw_tz = (src.get("MR_MEM_COMPILER_TRUST_ZONE") or "").strip().lower() or None
        return cls(
            ingest_mode=ingest_mode,
            reject_on_secret=reject_on_secret,
            egress_scrub=egress_scrub,
            egress_redact_pii=egress_redact_pii,
            compiler_trust_zone=raw_tz,
        )


def scrub_ingest_text(
    text: str,
    *,
    mode: str = "off",
    reject_on_secret: bool = False,
) -> str:
    """Ingest gate executed BEFORE request hashing, segmentation, and SQLite persistence."""
    if mode not in VALID_INGEST_MODES:
        raise ValueError(f"privacy.ingest_mode must be one of {VALID_INGEST_MODES}")
    if reject_on_secret and contains_secret(text):
        raise InvalidRequest("request rejected: sensitive credential material detected")
    if mode == "off" or not text:
        return text
    out = redact_secrets(text)
    if mode == "strict_pii":
        out = redact_pii_text(out)
    return out


def _scrub_ingest_nested(
    value: Any,
    *,
    mode: str,
    reject_on_secret: bool,
) -> Any:
    if isinstance(value, str):
        return scrub_ingest_text(value, mode=mode, reject_on_secret=reject_on_secret)
    if isinstance(value, Mapping):
        return {
            k: _scrub_ingest_nested(v, mode=mode, reject_on_secret=reject_on_secret)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [
            _scrub_ingest_nested(v, mode=mode, reject_on_secret=reject_on_secret)
            for v in value
        ]
    if isinstance(value, tuple):
        return tuple(
            _scrub_ingest_nested(v, mode=mode, reject_on_secret=reject_on_secret)
            for v in value
        )
    if hasattr(value, "to_dict") and callable(value.to_dict):
        return _scrub_ingest_nested(
            value.to_dict(), mode=mode, reject_on_secret=reject_on_secret
        )
    return value


def scrub_ingest_payload(
    payload: Mapping[str, Any],
    *,
    ingest_mode: str = "off",
    reject_on_secret: bool = False,
) -> dict[str, Any]:
    """Scrub or fail-closed reject an `/v1/memory/add` payload BEFORE hashing or SQLite I/O."""
    if ingest_mode not in VALID_INGEST_MODES:
        raise ValueError(f"privacy.ingest_mode must be one of {VALID_INGEST_MODES}")
    out = dict(payload)

    if isinstance(out.get("content"), str):
        out["content"] = scrub_ingest_text(
            out["content"],
            mode=ingest_mode,
            reject_on_secret=reject_on_secret,
        )

    raw_msgs = out.get("messages")
    if isinstance(raw_msgs, list):
        clean_msgs: list[Any] = []
        for item in raw_msgs:
            if isinstance(item, Mapping):
                msg_copy = dict(item)
                if isinstance(msg_copy.get("content"), str):
                    msg_copy["content"] = scrub_ingest_text(
                        msg_copy["content"],
                        mode=ingest_mode,
                        reject_on_secret=reject_on_secret,
                    )
                clean_msgs.append(msg_copy)
            else:
                clean_msgs.append(item)
        out["messages"] = clean_msgs

    if out.get("inline_proposal") is not None:
        out["inline_proposal"] = _scrub_ingest_nested(
            out["inline_proposal"],
            mode=ingest_mode,
            reject_on_secret=reject_on_secret,
        )

    return out


# ---------------------------------------------------------------------------
# 3. Egress trust-zone & loopback reverse-proxy protection + static KV prefix
# ---------------------------------------------------------------------------


def is_loopback_host(host: str | None) -> bool:
    if not host or not host.strip():
        return True
    h = host.strip().lower()
    if h == "localhost":
        return True
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False


def is_loopback_url(base_url: str | None) -> bool:
    if not base_url or not base_url.strip():
        return True
    parsed = urlparse(base_url.strip())
    return is_loopback_host(parsed.hostname)


def infer_trust_zone(base_url: str | None, explicit: str | None = None) -> str:
    """Classify an endpoint as 'local' (loopback/empty) or 'cloud' (external host)."""
    if explicit is not None:
        if explicit not in VALID_TRUST_ZONES:
            raise ValueError(f"trust_zone must be 'local' or 'cloud', got {explicit!r}")
        return explicit
    return "local" if is_loopback_url(base_url) else "cloud"


def scrub_egress_text(
    text: str,
    *,
    trust_zone: str,
    redact_credentials: bool,
    redact_pii: bool,
) -> str:
    """Cloud egress gate executed before sending text to external model/embedding endpoints."""
    if trust_zone != "cloud" or not text:
        return text
    out = text
    if redact_credentials:
        out = redact_secrets(out)
    if redact_pii:
        out = redact_pii_text(out)
    return out


def should_scrub_compiler_egress(
    base_url: str | None,
    *,
    scrub_egress: bool = True,
    trust_zone: str | None = None,
) -> bool:
    """Loopback reverse-proxy-safe egress decision for TrueSpan compiler calls.

    Even when ``base_url`` targets ``127.0.0.1`` / ``localhost`` (e.g. a local
    ``model-gateway`` proxying cloud LLMs), egress scrubbing stays ENABLED by
    default. Raw passthrough is permitted ONLY when:
    - ``trust_zone == "local_model"`` is explicitly declared, OR
    - ``scrub_egress is False`` AND ``base_url`` resolves to a loopback host.
    """
    tz_norm = trust_zone.strip().lower() if isinstance(trust_zone, str) and trust_zone.strip() else None
    if tz_norm is not None and tz_norm not in VALID_COMPILER_TRUST_ZONES:
        raise ValueError(
            f"trust_zone must be one of {VALID_COMPILER_TRUST_ZONES}, got {trust_zone!r}"
        )
    if tz_norm == "local_model":
        return False
    if not scrub_egress and is_loopback_url(base_url):
        return False
    return True


def scrub_compiler_prompt(
    prompt: str,
    *,
    base_url: str | None = None,
    scrub_egress: bool = True,
    trust_zone: str | None = None,
    redact_credentials: bool = True,
    redact_pii: bool = True,
) -> str:
    """Scrub dynamic compiler prompt tail while keeping static prefix byte-identical."""
    if not prompt or not should_scrub_compiler_egress(
        base_url, scrub_egress=scrub_egress, trust_zone=trust_zone
    ):
        return prompt
    if STATIC_SYSTEM_PREFIX_END in prompt:
        head, tail = prompt.split(STATIC_SYSTEM_PREFIX_END, 1)
        clean_tail = scrub_egress_text(
            tail,
            trust_zone="cloud",
            redact_credentials=redact_credentials,
            redact_pii=redact_pii,
        )
        return head + STATIC_SYSTEM_PREFIX_END + clean_tail
    return scrub_egress_text(
        prompt,
        trust_zone="cloud",
        redact_credentials=redact_credentials,
        redact_pii=redact_pii,
    )


def split_and_scrub_compiler_prompt(
    prompt: str,
    *,
    base_url: str | None = None,
    scrub_egress: bool = True,
    trust_zone: str | None = None,
    redact_credentials: bool = True,
    redact_pii: bool = True,
) -> tuple[str, str]:
    """Split prompt at ``STATIC_SYSTEM_PREFIX_END`` and scrub ONLY the dynamic footer."""
    scrubbed = scrub_compiler_prompt(
        prompt,
        base_url=base_url,
        scrub_egress=scrub_egress,
        trust_zone=trust_zone,
        redact_credentials=redact_credentials,
        redact_pii=redact_pii,
    )
    if STATIC_SYSTEM_PREFIX_END in scrubbed:
        head, tail = scrubbed.split(STATIC_SYSTEM_PREFIX_END, 1)
        return head + STATIC_SYSTEM_PREFIX_END, tail.lstrip("\n")
    return "", scrubbed


# ---------------------------------------------------------------------------
# 4. Scoped Principal Token three-dimensional auth & separation of duties
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Principal:
    principal_id: str
    kind: str  # "none" | "admin" | "global" | "scoped"
    user_ids: tuple[str, ...]
    allowed_scopes: tuple[str, ...]
    capabilities: frozenset[str]
    read_tier: str = "full"  # "full" | "abstract_only"
    allowed_consensus_pools: tuple[str, ...] = ()
    consensus_channel: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "principal_id": self.principal_id,
            "kind": self.kind,
            "user_ids": list(self.user_ids),
            "allowed_scopes": list(self.allowed_scopes),
            "capabilities": self.capabilities,
            "read_tier": self.read_tier,
        }
        if self.allowed_consensus_pools:
            out["allowed_consensus_pools"] = list(self.allowed_consensus_pools)
        if self.consensus_channel:
            out["consensus_channel"] = self.consensus_channel
        return out


class AuthorizationResult(tuple):
    """2-tuple ``(allowed, reason)`` also carrying resolved ``effective_scope``.

    Subclasses ``tuple`` of length 2 so callers unpacking
    ``allowed, reason = policy.authorize(...)`` remain backward-compatible.
    """

    effective_scope: str | None

    def __new__(
        cls,
        allowed: bool,
        reason: str | None,
        *,
        effective_scope: str | None = None,
    ) -> AuthorizationResult:
        obj = super().__new__(cls, (bool(allowed), reason))
        obj.effective_scope = effective_scope
        return obj

    @property
    def allowed(self) -> bool:
        return bool(self[0])

    @property
    def reason(self) -> str | None:
        return self[1]


def extract_explicit_user_id(payload: Mapping[str, Any] | None) -> str | None:
    """Return explicitly supplied ``user_id`` or ``tenant_id`` (or ``None`` if omitted)."""
    if not isinstance(payload, Mapping):
        return None
    raw_u = payload.get("user_id")
    raw_t = payload.get("tenant_id")
    if raw_u is not None and not isinstance(raw_u, str):
        raise InvalidRequest("user_id must be a string")
    if raw_t is not None and not isinstance(raw_t, str):
        raise InvalidRequest("tenant_id must be a string")
    u = raw_u.strip() if isinstance(raw_u, str) else ""
    t = raw_t.strip() if isinstance(raw_t, str) else ""
    if u and t and u != t:
        raise InvalidRequest("conflicting user_id and tenant_id in request")
    return u or t or None


def should_enforce_shared_user_filter(
    tenant_isolation: str,
    explicit_user_id: str | None,
    scope_index: Mapping[str, Mapping[str, Any]] | None,
) -> bool:
    """Return True when shared-mode operations must isolate spans/blocks by ``user_id``."""
    if tenant_isolation != "shared":
        return False
    if not explicit_user_id or not explicit_user_id.strip():
        return False
    if not scope_index:
        return False
    return any(
        isinstance(meta, Mapping) and bool(str(meta.get("u") or "").strip())
        for meta in scope_index.values()
    )


def span_matches_tenant_and_scope(
    span_id: str,
    scope_index: Mapping[str, Mapping[str, Any]] | None,
    *,
    user_id: str | None = None,
    scope: str | None = None,
    enforce_user: bool = False,
) -> bool:
    """Fail-closed ownership & scope predicate for a single span ID."""
    if not enforce_user and scope is None:
        return True
    if scope_index is None:
        return False
    meta = scope_index.get(span_id)
    if not isinstance(meta, Mapping):
        return False
    if enforce_user:
        owner = str(meta.get("u") or "").strip()
        if not user_id or owner != user_id.strip():
            return False
    if scope is not None:
        rec_scope = str(meta.get("sc") or "").strip()
        if not match_scope(rec_scope, (scope,)):
            return False
    return True


def block_matches_tenant_and_scope(
    block: Any,
    scope_index: Mapping[str, Mapping[str, Any]] | None,
    *,
    user_id: str | None = None,
    scope: str | None = None,
    enforce_user: bool = False,
) -> bool:
    """Fail-closed ownership & scope predicate for a SummaryBlock (all spans must match)."""
    if not enforce_user and scope is None:
        return True
    spans = getattr(block, "spans", None)
    if not spans:
        return False
    return all(
        span_matches_tenant_and_scope(
            sid,
            scope_index,
            user_id=user_id,
            scope=scope,
            enforce_user=enforce_user,
        )
        for sid in spans
    )


def _parse_single_scoped_token(meta: Any) -> dict[str, Any]:
    if not isinstance(meta, dict):
        raise ValueError("scoped token entry must be an object")
    principal_id = meta.get("principal_id")
    if not isinstance(principal_id, str) or not principal_id.strip():
        raise ValueError("scoped token entry requires nonempty string principal_id")

    raw_cp = meta.get("allowed_consensus_pools")
    if raw_cp is None:
        allowed_consensus_pools: list[str] = []
    elif isinstance(raw_cp, list) and all(isinstance(p, str) and p.strip() for p in raw_cp):
        allowed_consensus_pools = [p.strip() for p in raw_cp]
    else:
        raise ValueError(
            "scoped token entry allowed_consensus_pools must be a list of nonempty strings"
        )

    raw_ch = meta.get("consensus_channel")
    if raw_ch is None:
        consensus_channel: str | None = None
    elif isinstance(raw_ch, str) and raw_ch.strip() in VALID_CONSENSUS_CHANNELS:
        consensus_channel = raw_ch.strip()
    else:
        raise ValueError(
            f"scoped token entry consensus_channel must be one of {sorted(VALID_CONSENSUS_CHANNELS)}"
        )

    caps = meta.get("capabilities")
    if not isinstance(caps, list) or not caps or not all(
        isinstance(c, str) and c in VALID_CAPABILITIES for c in caps
    ):
        raise ValueError(
            f"scoped token entry requires nonempty capabilities subset of {sorted(VALID_CAPABILITIES)}"
        )
    caps_set = frozenset(caps)

    user_ids = meta.get("user_ids")
    is_c_only = bool(allowed_consensus_pools) and caps_set.issubset(CONSENSUS_CAPABILITIES)
    if (user_ids is None or user_ids == []) and is_c_only:
        clean_user_ids: list[str] = []
    elif isinstance(user_ids, list) and user_ids and all(
        isinstance(u, str) and u.strip() for u in user_ids
    ):
        clean_user_ids = [u.strip() for u in user_ids]
    else:
        raise ValueError("scoped token entry requires nonempty list of nonempty user_ids")

    raw_scopes = meta.get("allowed_scopes")
    if raw_scopes is None:
        allowed_scopes = ["*"]
    elif isinstance(raw_scopes, list) and raw_scopes and all(
        isinstance(s, str) and s.strip() for s in raw_scopes
    ):
        allowed_scopes = [s.strip() for s in raw_scopes]
    else:
        raise ValueError(
            "scoped token entry allowed_scopes must be a nonempty list of nonempty strings"
        )

    read_tier = meta.get("read_tier", "full")
    if not isinstance(read_tier, str) or read_tier.strip() not in VALID_READ_TIERS:
        raise ValueError(f"scoped token entry read_tier must be one of {sorted(VALID_READ_TIERS)}")

    return {
        "principal_id": principal_id.strip(),
        "user_ids": clean_user_ids,
        "allowed_scopes": allowed_scopes,
        "capabilities": caps_set,
        "read_tier": read_tier.strip(),
        "allowed_consensus_pools": allowed_consensus_pools,
        "consensus_channel": consensus_channel,
    }


def parse_scoped_tokens(raw: str) -> dict[str, dict[str, Any]]:
    """Parse and strictly validate ``MR_MEM_SCOPED_TOKENS_JSON``."""
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError("scoped_tokens_env must contain valid JSON") from exc
    if not isinstance(data, dict) or not data:
        raise ValueError("scoped_tokens_env must be a nonempty JSON object")
    parsed: dict[str, dict[str, Any]] = {}
    for tok_key, meta in data.items():
        if not isinstance(tok_key, str) or not tok_key.strip():
            raise ValueError("scoped token keys must be nonempty strings")
        parsed[tok_key.strip()] = _parse_single_scoped_token(meta)
    return parsed


def match_user_id(target_user_id: str | None, allowed_users: Sequence[str]) -> bool:
    if "*" in allowed_users:
        return True
    if not isinstance(target_user_id, str) or not target_user_id.strip():
        return False
    return target_user_id.strip() in allowed_users


def match_scope(target_scope: str | None, allowed_scopes: Sequence[str]) -> bool:
    if "*" in allowed_scopes:
        return True
    if not isinstance(target_scope, str) or not target_scope.strip():
        return False
    ts = target_scope.strip()
    for pat in allowed_scopes:
        p = pat.strip()
        if p == "*" or p == ts:
            return True
        if p.endswith("*"):
            prefix = p[:-1]
            if prefix and ts.startswith(prefix):
                return True
    return False


class PrincipalAuthPolicy:
    """Three-dimensional token authentication & authorization policy."""

    def __init__(
        self,
        *,
        auth_token: str | None = None,
        admin_token: str | None = None,
        scoped_tokens: Mapping[str, Mapping[str, Any]] | None = None,
        host: str = "127.0.0.1",
    ) -> None:
        self.auth_token = auth_token.strip() if auth_token and auth_token.strip() else None
        self.admin_token = admin_token.strip() if admin_token and admin_token.strip() else None
        self.scoped_tokens: dict[str, dict[str, Any]] = {}
        if scoped_tokens:
            for tok_k, entry in scoped_tokens.items():
                self.scoped_tokens[tok_k.strip()] = {
                    "principal_id": str(entry["principal_id"]).strip(),
                    "user_ids": tuple(str(u).strip() for u in entry["user_ids"]),
                    "allowed_scopes": tuple(
                        str(s).strip() for s in entry.get("allowed_scopes", ("*",))
                    ),
                    "capabilities": frozenset(entry["capabilities"]),
                    "read_tier": str(entry.get("read_tier", "full")).strip(),
                    "allowed_consensus_pools": tuple(
                        str(p).strip()
                        for p in entry.get("allowed_consensus_pools", ())
                        if str(p).strip()
                    ),
                    "consensus_channel": (
                        str(entry["consensus_channel"]).strip()
                        if entry.get("consensus_channel")
                        else None
                    ),
                }
        self.auth_enabled = (
            self.auth_token is not None
            or self.admin_token is not None
            or bool(self.scoped_tokens)
        )
        if not self.auth_enabled and not is_loopback_host(host):
            raise ValueError("non-loopback listeners require authentication")

    @classmethod
    def from_env(
        cls,
        env: Mapping[str, str] | None = None,
        *,
        host: str = "127.0.0.1",
        auth_token_env: str | None = None,
        admin_token_env: str | None = None,
        scoped_tokens_env: str | None = None,
        fallback_default_env_names: bool = False,
    ) -> PrincipalAuthPolicy:
        src = os.environ if env is None else env

        def _load_required_or_fallback(
            explicit_env: str | None, default_env: str, label: str
        ) -> str | None:
            if explicit_env:
                raw = src.get(explicit_env)
                if not (raw and raw.strip()):
                    raise ValueError(
                        f"configured {label} environment variable is missing or empty"
                    )
                return raw.strip()
            if fallback_default_env_names and default_env in src:
                raw = src.get(default_env)
                if not (raw and raw.strip()):
                    raise ValueError(
                        f"configured {default_env} ({label}) environment variable is empty"
                    )
                return raw.strip()
            return None

        auth_token = _load_required_or_fallback(
            auth_token_env, "MR_MEM_AUTH_TOKEN", "authentication"
        )
        admin_token = _load_required_or_fallback(
            admin_token_env, "MR_MEM_ADMIN_TOKEN", "admin_token_env"
        )
        raw_scoped = _load_required_or_fallback(
            scoped_tokens_env, "MR_MEM_SCOPED_TOKENS_JSON", "scoped_tokens_env"
        )
        scoped_tokens = parse_scoped_tokens(raw_scoped) if raw_scoped else None

        return cls(
            auth_token=auth_token,
            admin_token=admin_token,
            scoped_tokens=scoped_tokens,
            host=host,
        )

    def authenticate(self, presented: str | None) -> Principal | None:
        if not self.auth_enabled:
            return Principal(
                principal_id="anonymous",
                kind="none",
                user_ids=("*",),
                allowed_scopes=("*",),
                capabilities=VALID_CAPABILITIES,
                read_tier="full",
                allowed_consensus_pools=("*",),
                consensus_channel="owner_explicit",
            )
        if not presented or not presented.strip():
            return None
        cand = presented.strip()
        if self.admin_token is not None and hmac.compare_digest(cand, self.admin_token):
            return Principal(
                principal_id="admin",
                kind="admin",
                user_ids=("*",),
                allowed_scopes=("*",),
                capabilities=VALID_CAPABILITIES,
                read_tier="full",
                allowed_consensus_pools=("*",),
                consensus_channel="owner_explicit",
            )
        if self.auth_token is not None and hmac.compare_digest(cand, self.auth_token):
            caps = (
                frozenset(
                    {
                        "memory.read",
                        "memory.write",
                        "memory.sleep",
                        "consensus.read",
                        "consensus.observe",
                        "consensus.resolve",
                    }
                )
                if self.admin_token is not None
                else (VALID_CAPABILITIES - frozenset({"consensus.admin"}))
            )
            return Principal(
                principal_id="global",
                kind="global",
                user_ids=("*",),
                allowed_scopes=("*",),
                capabilities=caps,
                read_tier="full",
                allowed_consensus_pools=("*",),
                consensus_channel="agent_observed",
            )
        if self.scoped_tokens:
            matched: dict[str, Any] | None = None
            for tok_key, entry in self.scoped_tokens.items():
                if hmac.compare_digest(cand, tok_key):
                    matched = entry
            if matched is not None:
                return Principal(
                    principal_id=matched["principal_id"],
                    kind="scoped",
                    user_ids=matched["user_ids"],
                    allowed_scopes=matched["allowed_scopes"],
                    capabilities=matched["capabilities"],
                    read_tier=matched["read_tier"],
                    allowed_consensus_pools=matched["allowed_consensus_pools"],
                    consensus_channel=matched["consensus_channel"],
                )
        return None

    @staticmethod
    def authorize(
        principal: Principal,
        *,
        route: str,
        target_user_id: str | None = None,
        target_scope: str | None = None,
        target_pool_id: str | None = None,
        target_pool_ids: Sequence[str] | None = None,
    ) -> AuthorizationResult:
        """Verify capability x user_id x scope for a route and return effective_scope."""
        # Resolve effective scope: explicit scope wins; if omitted and user_id uses
        # legacy `namespace:name` syntax, treat that as scope candidate when needed.
        eff_scope: str | None = (
            target_scope.strip()
            if isinstance(target_scope, str) and target_scope.strip()
            else None
        )
        if (
            eff_scope is None
            and isinstance(target_user_id, str)
            and ":" in target_user_id
            and "*" not in principal.allowed_scopes
        ):
            eff_scope = target_user_id.strip()

        if route == "/admin/flush":
            if "admin" not in principal.capabilities:
                return AuthorizationResult(
                    False, "forbidden: admin capability required", effective_scope=eff_scope
                )
            return AuthorizationResult(True, None, effective_scope=eff_scope)

        if route in ("/admin/purge", "/v1/memory/purge"):
            if "admin" in principal.capabilities:
                return AuthorizationResult(True, None, effective_scope=eff_scope)
            user_ok = (
                isinstance(target_user_id, str)
                and bool(target_user_id.strip())
                and match_user_id(target_user_id, principal.user_ids)
            )
            scope_ok = match_scope(eff_scope, principal.allowed_scopes)
            if "memory.purge" in principal.capabilities and user_ok and scope_ok:
                return AuthorizationResult(True, None, effective_scope=eff_scope)
            return AuthorizationResult(
                False, "forbidden: purge capability or scope denied", effective_scope=eff_scope
            )

        if route in (
            "/v1/memory/inspirations/reserve", "/v1/memory/inspirations/consume",
            "/v1/memory/inspirations/release", "/v1/memory/inspirations/dismiss",
            "/v1/memory/inspirations/reopen", "/v1/memory/derivations/retract",
            "/v1/memory/derivations/reopen", "/v1/memory/cognition/commit",
        ):
            if principal.read_tier == "abstract_only":
                return AuthorizationResult(
                    False,
                    "forbidden: abstract_only read_tier cannot access inspirations",
                    effective_scope=eff_scope,
                )
            req_cap = (
                "memory.write"
                if route in (
                    "/v1/memory/inspirations/dismiss", "/v1/memory/inspirations/reopen",
                    "/v1/memory/derivations/retract", "/v1/memory/derivations/reopen",
                    "/v1/memory/cognition/commit",
                )
                else "memory.read"
            )
            if principal.kind != "scoped" and "*" in principal.user_ids and "*" in principal.allowed_scopes:
                if req_cap not in principal.capabilities:
                    return AuthorizationResult(
                        False, "forbidden: scope or capability denied", effective_scope=eff_scope
                    )
                return AuthorizationResult(True, None, effective_scope=eff_scope)
            cap_ok = req_cap in principal.capabilities
            user_ok = (
                isinstance(target_user_id, str)
                and bool(target_user_id.strip())
                and match_user_id(target_user_id, principal.user_ids)
            )
            scope_ok = match_scope(eff_scope, principal.allowed_scopes)
            if not (cap_ok and user_ok and scope_ok):
                return AuthorizationResult(
                    False, "forbidden: scope or capability denied", effective_scope=eff_scope
                )
            return AuthorizationResult(True, None, effective_scope=eff_scope)

        if route in (
            "/add",
            "/search",
            "/discover",
            "/consolidate_sleep",
            "/admin/consolidate_sleep",
            "/v1/memory/add",
            "/v1/memory/search",
            "/v1/memory/session_search",
            "/v1/memory/export_timeline",
            "/v1/memory/tree", "/v1/memory/cognition/history",
            "/v1/memory/sleep", "/v1/memory/sleep/prepare", "/v1/memory/sleep/commit",
            "/v1/export/memories", "/v1/export/segments", "/v1/export/evidence",
        ):
            if route in ("/add", "/v1/memory/add"):
                cap_ok = "memory.write" in principal.capabilities
            elif route in ("/v1/memory/sleep", "/v1/memory/sleep/prepare", "/v1/memory/sleep/commit"):
                cap_ok = "memory.sleep" in principal.capabilities or "admin" in principal.capabilities
            elif route in ("/consolidate_sleep", "/admin/consolidate_sleep"):
                cap_ok = (
                    "memory.sleep" in principal.capabilities
                    or "memory.write" in principal.capabilities
                    or "admin" in principal.capabilities
                )
            elif route in (
                "/v1/memory/search", "/v1/memory/session_search", "/v1/memory/export_timeline",
                "/v1/memory/tree", "/v1/memory/cognition/history", "/search", "/discover",
                "/v1/export/memories", "/v1/export/segments", "/v1/export/evidence",
            ):
                cap_ok = "memory.read" in principal.capabilities
            else:
                cap_ok = False

            if principal.kind != "scoped" and "*" in principal.user_ids and "*" in principal.allowed_scopes:
                if not cap_ok:
                    return AuthorizationResult(
                        False, "forbidden: scope or capability denied", effective_scope=eff_scope
                    )
                return AuthorizationResult(True, None, effective_scope=eff_scope)

            user_ok = (
                isinstance(target_user_id, str)
                and bool(target_user_id.strip())
                and match_user_id(target_user_id, principal.user_ids)
            )
            scope_ok = match_scope(eff_scope, principal.allowed_scopes)
            if not (cap_ok and user_ok and scope_ok):
                return AuthorizationResult(
                    False, "forbidden: scope or capability denied", effective_scope=eff_scope
                )
            if route == "/v1/memory/search" and target_pool_ids and principal.kind == "scoped":
                is_c_adm = "consensus.admin" in principal.capabilities
                if not (is_c_adm or "consensus.read" in principal.capabilities):
                    return AuthorizationResult(
                        False, "forbidden: consensus.read capability denied", effective_scope=eff_scope
                    )
                for pid in target_pool_ids:
                    if isinstance(pid, str) and pid.strip():
                        if not match_scope(pid.strip(), principal.allowed_consensus_pools):
                            return AuthorizationResult(
                                False, "forbidden: consensus pool denied", effective_scope=eff_scope
                            )
            return AuthorizationResult(True, None, effective_scope=eff_scope)

        if route in (
            "/v1/consensus/observe",
            "/v1/consensus/resolve",
            "/v1/consensus/alias",
            "/v1/consensus/view",
        ):
            is_c_admin = principal.kind in ("none", "admin") or (
                "consensus.admin" in principal.capabilities
            )
            if route == "/v1/consensus/view":
                cap_ok = is_c_admin or ("consensus.read" in principal.capabilities)
            elif route == "/v1/consensus/observe":
                cap_ok = is_c_admin or ("consensus.observe" in principal.capabilities)
            elif route == "/v1/consensus/resolve":
                cap_ok = is_c_admin or ("consensus.resolve" in principal.capabilities)
            else:
                cap_ok = is_c_admin
            if not cap_ok:
                return AuthorizationResult(
                    False, "forbidden: consensus capability denied", effective_scope=eff_scope
                )
            if principal.kind != "scoped":
                return AuthorizationResult(True, None, effective_scope=eff_scope)

            pools_to_check: list[str] = []
            if isinstance(target_pool_id, str) and target_pool_id.strip():
                pools_to_check.append(target_pool_id.strip())
            if target_pool_ids:
                for p in target_pool_ids:
                    if isinstance(p, str) and p.strip() and p.strip() not in pools_to_check:
                        pools_to_check.append(p.strip())
            if not pools_to_check:
                return AuthorizationResult(
                    False, "forbidden: consensus pool_id required", effective_scope=eff_scope
                )
            for pid in pools_to_check:
                if not match_scope(pid, principal.allowed_consensus_pools):
                    return AuthorizationResult(
                        False, "forbidden: consensus pool denied", effective_scope=eff_scope
                    )
            return AuthorizationResult(True, None, effective_scope=eff_scope)

        return AuthorizationResult(
            False, "forbidden: unauthorized route", effective_scope=eff_scope
        )


# ---------------------------------------------------------------------------
# 5. Public-domain zero-raw-span abstract-only projection
# ---------------------------------------------------------------------------

_URI_OR_ABS_PATH_RE = re.compile(
    r"(?:https?|file|workdesk|ssh|s3)://[^\s\"'<>）)】\]]+"
    r"|[A-Za-z]:\\[^\s\"'<>）)】\]]+"
    r"|(?<![A-Za-z0-9_])/(?:[A-Za-z0-9_.-]+/){2,}[A-Za-z0-9_.-]+",
    re.IGNORECASE,
)


def scrub_abstract_only_text(text: str) -> str:
    """Scrub secrets, high-sensitivity PII, and URIs/absolute paths for abstract_only outputs."""
    if not text:
        return text
    out = redact_secrets(text)
    out = redact_pii_text(out)
    return _URI_OR_ABS_PATH_RE.sub("[REDACTED_URI]", out)


_LEGACY_RAW_ITEM_PREFIXES = ("raw:", "msg:", "span:", "evidence:")
_LEGACY_SEGMENT_RAW_KEYS = frozenset(
    {"raw_text", "raw_snippets", "spans", "messages", "full_text", "snippet", "source_refs"}
)


def project_legacy_search_abstract_only(result: Mapping[str, Any]) -> dict[str, Any]:
    """Enforce zero-raw-span + secret/PII/URI redaction on legacy ``POST /search`` responses."""
    out = dict(result)
    clean_data: list[dict[str, Any]] = []
    for item in result.get("data") or ():
        if not isinstance(item, Mapping):
            continue
        item_id = str(item.get("id") or "")
        if item_id.startswith(_LEGACY_RAW_ITEM_PREFIXES):
            continue
        clean_item = dict(item)
        if isinstance(clean_item.get("content"), str):
            clean_item["content"] = scrub_abstract_only_text(clean_item["content"])
        if isinstance(clean_item.get("text"), str):
            clean_item["text"] = scrub_abstract_only_text(clean_item["text"])
        for raw_key in ("spans", "source_refs", "raw_quotes", "own_spans"):
            if raw_key in clean_item:
                clean_item[raw_key] = {} if raw_key == "own_spans" else []
        clean_data.append(clean_item)
    out["data"] = clean_data
    out["read_tier"] = "abstract_only"
    return out


def _scrub_discover_card_abstract_only(card: Mapping[str, Any]) -> dict[str, Any]:
    clean = dict(card)
    for text_key in (
        "content",
        "matter",
        "logic",
        "stretch_summary",
        "holder",
        "stance",
        "text",
        "summary",
    ):
        if isinstance(clean.get(text_key), str):
            clean[text_key] = scrub_abstract_only_text(clean[text_key])
    if "source_refs" in clean:
        clean["source_refs"] = []
    if "own_spans" in clean:
        clean["own_spans"] = {}
    if "spans" in clean:
        clean["spans"] = []
    return clean


def project_legacy_discover_abstract_only(result: Mapping[str, Any]) -> dict[str, Any]:
    """Enforce zero-raw-span + secret/PII/URI redaction on legacy ``POST /discover`` responses."""
    out = dict(result)
    clean_data: list[dict[str, Any]] = []
    for item in result.get("data") or ():
        if not isinstance(item, Mapping):
            continue
        clean_item = _scrub_discover_card_abstract_only(item)
        if isinstance(item.get("left"), Mapping):
            clean_item["left"] = _scrub_discover_card_abstract_only(item["left"])
        if isinstance(item.get("right"), Mapping):
            clean_item["right"] = _scrub_discover_card_abstract_only(item["right"])
        clean_data.append(clean_item)
    out["data"] = clean_data
    out["read_tier"] = "abstract_only"
    return out


def project_legacy_export_memories_abstract_only(result: Mapping[str, Any]) -> dict[str, Any]:
    """Redact content/attributes/segments and strip raw source_refs on ``/v1/export/memories``."""
    out = dict(result)
    clean_data: list[dict[str, Any]] = []
    for item in result.get("data") or ():
        if not isinstance(item, Mapping):
            continue
        clean_item = dict(item)
        if isinstance(clean_item.get("content"), str):
            clean_item["content"] = scrub_abstract_only_text(clean_item["content"])
        raw_attrs = clean_item.get("attributes")
        if isinstance(raw_attrs, Mapping):
            clean_attrs: dict[str, Any] = {}
            for k, v in raw_attrs.items():
                if k in ("pointers", "spans", "raw_text", "raw_spans", "source_refs"):
                    continue
                clean_attrs[k] = scrub_abstract_only_text(v) if isinstance(v, str) else v
            clean_item["attributes"] = clean_attrs
        clean_item["source_refs"] = []
        raw_segs = clean_item.get("segments")
        if isinstance(raw_segs, list):
            clean_segs: list[dict[str, Any]] = []
            for seg in raw_segs:
                if not isinstance(seg, Mapping):
                    continue
                sc = dict(seg)
                if isinstance(sc.get("summary"), str):
                    sc["summary"] = scrub_abstract_only_text(sc["summary"])
                clean_segs.append(sc)
            clean_item["segments"] = clean_segs
        clean_data.append(clean_item)
    out["data"] = clean_data
    out["read_tier"] = "abstract_only"
    return out


def project_legacy_export_segments_abstract_only(result: Mapping[str, Any]) -> dict[str, Any]:
    """Project compiled segment summaries under ``abstract_only``; 403 if raw snippets appear."""
    out = dict(result)
    clean_data: list[dict[str, Any]] = []
    for item in result.get("data") or ():
        if not isinstance(item, Mapping):
            continue
        for rk in _LEGACY_SEGMENT_RAW_KEYS:
            if rk in item and item[rk]:
                raise ForbiddenRequest(
                    "forbidden: abstract_only read_tier cannot export raw segment snippets"
                )
        clean_item = dict(item)
        if isinstance(clean_item.get("summary"), str):
            clean_item["summary"] = scrub_abstract_only_text(clean_item["summary"])
        if isinstance(clean_item.get("text"), str):
            clean_item["text"] = scrub_abstract_only_text(clean_item["text"])
        clean_data.append(clean_item)
    out["data"] = clean_data
    out["read_tier"] = "abstract_only"
    return out


def _project_asset_refs_abstract_only(raw_refs: Any) -> list[dict[str, Any]]:
    """Strip URI, raw spatiotemporal coordinates, and arbitrary metadata under `abstract_only`."""
    out: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for ref in raw_refs or ():
        if not isinstance(ref, Mapping):
            continue
        sha = str(ref.get("sha256") or "").strip()
        if not sha:
            continue
        mime = str(ref.get("mime_type") or "").strip()
        key = (sha, mime)
        if key not in seen:
            seen.add(key)
            out.append({"sha256": sha, "mime_type": mime})
    return out


def _project_guardrails_abstract_only(raw_gr: Mapping[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Scrub secrets, PII, and internal path segments from search guardrails in abstract_only."""
    def _mod(v: Any) -> str:
        s = scrub_abstract_only_text(str(v or ""))
        return "[REDACTED_MODULE]" if ("/" in s or "\\" in s) else s

    sops = [
        {
            **dict(s), "stable_key": _mod(s.get("stable_key")), "module_glob": _mod(s.get("module_glob")),
            "trigger_condition": scrub_abstract_only_text(str(s.get("trigger_condition") or "")),
            "anti_pattern": scrub_abstract_only_text(str(s.get("anti_pattern") or "")),
            "required_guard": scrub_abstract_only_text(str(s.get("required_guard") or "")),
        }
        for s in (raw_gr.get("sops") or ()) if isinstance(s, Mapping)
    ]
    scars = [
        {
            **dict(sc), "rupture_summary": scrub_abstract_only_text(str(sc.get("rupture_summary") or "")),
            "guard_summary": scrub_abstract_only_text(str(sc.get("guard_summary") or "")),
        }
        for sc in (raw_gr.get("scars") or ()) if isinstance(sc, Mapping)
    ]
    return {"sops": sops, "scars": scars}


def _scrub_consensus_view_for_abstract_only(raw_cv: Mapping[str, Any]) -> dict[str, Any]:
    clean_cv = dict(raw_cv)
    for key in ("steady", "active_bounded"):
        clean_items: list[dict[str, Any]] = []
        for item in raw_cv.get(key) or ():
            if not isinstance(item, Mapping):
                continue
            cc = dict(item)
            for tk in ("summary", "subject_label", "scope_constraint"):
                if isinstance(cc.get(tk), str):
                    cc[tk] = scrub_abstract_only_text(cc[tk])
            cc.pop("traces", None)
            clean_items.append(cc)
        clean_cv[key] = clean_items
    return clean_cv


def _apply_abstract_only_overlays(result: Mapping[str, Any], out: dict[str, Any]) -> None:
    if isinstance(result.get("guardrails"), Mapping):
        out["guardrails"] = _project_guardrails_abstract_only(result["guardrails"])
    if isinstance(result.get("consensus_view"), Mapping):
        out["consensus_view"] = _scrub_consensus_view_for_abstract_only(result["consensus_view"])


def project_search_abstract_only(result: Mapping[str, Any]) -> dict[str, Any]:
    """Strip ALL raw spans & raw_fallback hits and secondary-redact SB abstracts & facets."""
    out = dict(result)
    clean_summaries: list[dict[str, Any]] = []
    clean_data: list[dict[str, Any]] = []

    for s in result.get("summaries") or ():
        if not isinstance(s, Mapping):
            continue
        clean_text = redact_pii_text(redact_secrets(str(s.get("text") or "")))
        clean_facets = [
            redact_pii_text(redact_secrets(str(f)))
            for f in (s.get("facets") or ())
            if str(f).strip()
        ]
        conflict_with = list(s.get("conflict_with") or ())
        item: dict[str, Any] = {
            "global_id": s.get("global_id"),
            "session_id": s.get("session_id"),
            "text": clean_text,
            "timestamp": s.get("timestamp", ""),
            "occurred_at_hint": s.get("occurred_at_hint"),
            "facets": clean_facets,
            "spans": [],
            "updated_by": list(s.get("updated_by") or ()),
            "conflict_with": conflict_with,
            "z_score": s.get("z_score", 0.0),
        }
        if s.get("asset_refs"):
            item["asset_refs"] = _project_asset_refs_abstract_only(s.get("asset_refs"))
        clean_summaries.append(item)

        cf_tag = f" [CONFLICT_WITH: {', '.join(conflict_with)}]" if conflict_with else ""
        clean_data.append(
            {
                "id": f"sb:{item['global_id']}",
                "text": f"{clean_text}{cf_tag}",
                "timestamp": item["timestamp"],
                "metadata": {
                    "kind": "summary",
                    "global_id": item["global_id"],
                    "session_id": item["session_id"],
                    "facets": clean_facets,
                    "conflict_with": conflict_with,
                    "z_score": item["z_score"],
                },
            }
        )

    clean_standing: list[dict[str, Any]] = []
    for sb_st in result.get("standing_blocks") or ():
        if not isinstance(sb_st, Mapping):
            continue
        clean_text = redact_pii_text(redact_secrets(str(sb_st.get("text") or "")))
        clean_facets = [
            redact_pii_text(redact_secrets(str(f)))
            for f in (sb_st.get("facets") or ())
            if str(f).strip()
        ]
        st_item = {
            "global_id": sb_st.get("global_id"),
            "session_id": sb_st.get("session_id"),
            "text": clean_text,
            "timestamp": sb_st.get("timestamp", ""),
            "facets": clean_facets,
            "spans": [],
            "pinned_standing": True,
        }
        clean_standing.append(st_item)
        clean_data.append(
            {
                "id": f"standing:{st_item['global_id']}",
                "text": f"[STANDING] {clean_text}",
                "timestamp": st_item["timestamp"],
                "metadata": {
                    "kind": "standing",
                    "global_id": st_item["global_id"],
                    "session_id": st_item["session_id"],
                    "facets": clean_facets,
                    "pinned_standing": True,
                },
            }
        )

    clean_forgets: list[dict[str, Any]] = []
    for ft in result.get("forget_tombstones") or ():
        if not isinstance(ft, Mapping):
            continue
        ft_text = redact_pii_text(redact_secrets(str(ft.get("text") or "")))
        ft_item = {
            "global_id": ft.get("global_id"),
            "session_id": ft.get("session_id"),
            "timestamp": ft.get("timestamp", ""),
            "text": ft_text,
            "target_ids": list(ft.get("target_ids") or ()),
            "spans": [],
        }
        clean_forgets.append(ft_item)
        clean_data.append(
            {
                "id": f"forget:{ft_item['global_id']}",
                "text": ft_text,
                "timestamp": ft_item["timestamp"],
                "metadata": {
                    "kind": "forget_tombstone",
                    "global_id": ft_item["global_id"],
                    "target_ids": ft_item["target_ids"],
                },
            }
        )

    raw_macro = result.get("macro_overview")
    if isinstance(raw_macro, Mapping):
        clean_rendered = redact_pii_text(redact_secrets(str(raw_macro.get("rendered_text") or "")))
        clean_timeline = [
            {
                "global_id": ml.get("global_id"),
                "session_id": ml.get("session_id"),
                "timestamp": ml.get("timestamp", ""),
                "text": redact_pii_text(redact_secrets(str(ml.get("text") or ""))),
            }
            for ml in (raw_macro.get("timeline") or ())
            if isinstance(ml, Mapping)
        ]
        clean_trees = [
            {**dict(tr), "label": redact_pii_text(redact_secrets(str(tr.get("label") or "")))}
            for tr in (raw_macro.get("trees") or ()) if isinstance(tr, Mapping)
        ]
        clean_stretches = [
            {**dict(sr), "summary": redact_pii_text(redact_secrets(str(sr.get("summary") or "")))}
            for sr in (raw_macro.get("stretches") or ()) if isinstance(sr, Mapping)
        ]
        out["macro_overview"] = {
            "trees": clean_trees, "stretches": clean_stretches,
            "timeline": clean_timeline, "rendered_text": clean_rendered,
        }
        if clean_rendered:
            clean_data.append({
                "id": "macro:overview", "text": clean_rendered, "timestamp": "",
                "metadata": {
                    "kind": "macro_overview", "tree_count": len(clean_trees),
                    "stretch_count": len(clean_stretches), "timeline_count": len(clean_timeline),
                },
            })

    out["summaries"] = clean_summaries
    out["spans"] = []
    if "asset_refs" in result:
        out["asset_refs"] = _project_asset_refs_abstract_only(result.get("asset_refs"))
    if "standing_blocks" in result or clean_standing:
        out["standing_blocks"] = clean_standing
    if "forget_tombstones" in result or clean_forgets:
        out["forget_tombstones"] = clean_forgets
    out["conflict_pairs"] = [list(pair) for pair in (result.get("conflict_pairs") or ())]
    out["data"] = clean_data
    out["read_tier"] = "abstract_only"
    for _ctx_key in (
        "open_frontier",
        "wakeup_candidates",
        "canonical_facets",
        "next_msg_idx",
        "body_piggyback_instruction",
        "body_piggyback_static_prefix",
        "body_piggyback_dynamic_tail",
        "proposal_context",
        "inspiration_piggyback",
        "inspiration_candidates",
        "inspiration_materials",
    ):
        out.pop(_ctx_key, None)
    _apply_abstract_only_overlays(result, out)
    return out


# ---------------------------------------------------------------------------
# 6. Tamper-evident append-only SHA-256 hash-chain audit ledger
# ---------------------------------------------------------------------------

VALID_EVENT_TYPES = frozenset(
    {
        "add",
        "search",
        "sleep",
        "sleep_prepare",
        "sleep_commit",
        "discover",
        "flush",
        "purge",
        "consolidate_sleep",
        "auth_denied",
        "export_memories",
        "export_segments",
        "export_evidence",
        "export_timeline",
        "tree_mount",
        "inspiration_reserve",
        "inspiration_consume",
        "inspiration_release",
        "inspiration_dismiss", "inspiration_reopen", "derivation_retract", "derivation_reopen", "cognition_history", "cognition_commit",
        "consensus_observe", "consensus_resolve", "consensus_alias", "consensus_view",
    }
)
GENESIS_HASH = "0" * 64


def compute_entry_hash(
    seq: int,
    occurred_at: str,
    event_type: str,
    principal_id: str,
    target_user_id: str,
    status_code: int,
    meta_json: str,
    prev_hash: str,
) -> str:
    payload = json.dumps(
        [
            seq,
            occurred_at,
            event_type,
            principal_id,
            target_user_id,
            status_code,
            meta_json,
            prev_hash,
        ],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _sanitize_meta(value: Any) -> Any:
    if isinstance(value, str):
        return sanitize_log_text(value, limit=300)
    if isinstance(value, dict):
        return {sanitize_log_text(k, limit=64): _sanitize_meta(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_meta(v) for v in value]
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return sanitize_log_text(value, limit=300)


class AuditLedger:
    """Append-only SQLite hash-chain audit ledger."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        parent_existed = self.path.parent.exists()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not parent_existed:
            set_secure_permissions(self.path.parent, is_dir=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.execute("PRAGMA secure_delete=ON")
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=FULL")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS audit_events (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                occurred_at TEXT NOT NULL,
                event_type TEXT NOT NULL,
                principal_id TEXT NOT NULL,
                target_user_id TEXT NOT NULL,
                status_code INTEGER NOT NULL,
                meta_json TEXT NOT NULL,
                prev_hash TEXT NOT NULL,
                entry_hash TEXT NOT NULL
            )
            """
        )
        self._conn.commit()
        set_secure_permissions(self.path, is_dir=False)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def record(
        self,
        *,
        event_type: str,
        principal_id: str,
        target_user_id: str,
        status_code: int,
        meta: dict[str, Any] | None = None,
        occurred_at: datetime | None = None,
    ) -> int:
        if event_type not in VALID_EVENT_TYPES:
            raise ValueError(f"unsupported audit event_type: {event_type!r}")
        ts = (occurred_at or datetime.now(UTC)).astimezone(UTC).isoformat()
        safe_event = sanitize_log_text(event_type, limit=64)
        safe_principal = sanitize_log_text(principal_id or "anonymous", limit=128)
        safe_target = sanitize_log_text(target_user_id or "", limit=128)
        safe_meta = _sanitize_meta(meta or {})
        meta_json = json.dumps(
            safe_meta, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
        code = int(status_code)

        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute(
                    "SELECT seq, entry_hash FROM audit_events ORDER BY seq DESC LIMIT 1"
                ).fetchone()
                next_seq = 1 if row is None else int(row[0]) + 1
                prev_hash = GENESIS_HASH if row is None else str(row[1])
                entry_hash = compute_entry_hash(
                    next_seq,
                    ts,
                    safe_event,
                    safe_principal,
                    safe_target,
                    code,
                    meta_json,
                    prev_hash,
                )
                self._conn.execute(
                    "INSERT INTO audit_events "
                    "(seq, occurred_at, event_type, principal_id, target_user_id, "
                    "status_code, meta_json, prev_hash, entry_hash) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        next_seq,
                        ts,
                        safe_event,
                        safe_principal,
                        safe_target,
                        code,
                        meta_json,
                        prev_hash,
                        entry_hash,
                    ),
                )
                self._conn.commit()
                return next_seq
            except BaseException:
                self._conn.rollback()
                raise

    def verify_chain(self) -> tuple[bool, int, str | None]:
        """Verify full-table sequence continuity and SHA-256 hash chain."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT seq, occurred_at, event_type, principal_id, target_user_id, "
                "status_code, meta_json, prev_hash, entry_hash "
                "FROM audit_events ORDER BY seq ASC"
            ).fetchall()
        expected_seq = 1
        expected_prev = GENESIS_HASH
        for (
            seq,
            occurred_at,
            event_type,
            principal_id,
            target_user_id,
            status_code,
            meta_json,
            prev_hash,
            entry_hash,
        ) in rows:
            seq_i = int(seq)
            if seq_i != expected_seq:
                return False, len(rows), f"sequence gap at seq={seq_i} (expected {expected_seq})"
            if str(prev_hash) != expected_prev:
                return False, len(rows), f"prev_hash mismatch at seq={seq_i}"
            computed = compute_entry_hash(
                seq_i,
                str(occurred_at),
                str(event_type),
                str(principal_id),
                str(target_user_id),
                int(status_code),
                str(meta_json),
                str(prev_hash),
            )
            if str(entry_hash) != computed:
                return False, len(rows), f"entry_hash mismatch at seq={seq_i}"
            expected_prev = str(entry_hash)
            expected_seq += 1
        return True, len(rows), None

    def health_summary(self) -> dict[str, Any]:
        chain_ok, entries, _ = self.verify_chain()
        return {"entries": entries, "chain_ok": chain_ok}
