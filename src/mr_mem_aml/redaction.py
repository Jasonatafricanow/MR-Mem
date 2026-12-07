"""Single-source-of-truth credential & PII redaction for ingest, cloud egress, and logs.

Follows Mind-Runtime ADR-0011:
- High-risk credentials (API keys, bearer/header tokens, URL query secrets, PEM private keys)
  are detected without relying on leading/trailing ``\\b`` so adjacent CJK text never hides keys.
- High-sensitivity PII (18-digit ID cards, 14-19 digit bank cards, 11-digit mobile numbers,
  email addresses) can be redacted while preserving personal names by default.
- ``sanitize_log_text`` is permanently active regardless of runtime privacy settings.
"""

from __future__ import annotations

import ipaddress
import re
from urllib.parse import urlparse

VALID_INGEST_MODES = ("off", "credentials", "strict_pii")
VALID_TRUST_ZONES = ("local", "cloud")

# ---------------------------------------------------------------------------
# High-risk credential patterns (SECRET)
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

# ---------------------------------------------------------------------------
# High-sensitivity PII patterns (ADR-0011: personal names are preserved)
# ---------------------------------------------------------------------------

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


def scrub_ingest_text(
    text: str,
    *,
    mode: str = "off",
    reject_on_secret: bool = False,
) -> str:
    """Ingest gate executed BEFORE request hashing, fingerprinting, and SQLite persistence."""
    if mode not in VALID_INGEST_MODES:
        raise ValueError(f"privacy.ingest_mode must be one of {VALID_INGEST_MODES}")
    if reject_on_secret and contains_secret(text):
        from mr_mem_aml.runtime import InvalidRequest

        raise InvalidRequest("request rejected: sensitive credential material detected")
    if mode == "off" or not text:
        return text
    out = redact_secrets(text)
    if mode == "strict_pii":
        out = redact_pii_text(out)
    return out


def infer_trust_zone(base_url: str | None, explicit: str | None = None) -> str:
    """Classify an endpoint as 'local' (loopback/empty) or 'cloud' (external host)."""
    if explicit is not None:
        if explicit not in VALID_TRUST_ZONES:
            raise ValueError(f"trust_zone must be 'local' or 'cloud', got {explicit!r}")
        return explicit
    if not base_url or not base_url.strip():
        return "local"
    parsed = urlparse(base_url.strip())
    host = parsed.hostname
    if not host or host.lower() == "localhost":
        return "local"
    try:
        if ipaddress.ip_address(host).is_loopback:
            return "local"
    except ValueError:
        pass
    return "cloud"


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


def sanitize_log_text(val: object, *, limit: int = 300) -> str:
    """Permanently-active log & error sanitizer (independent of privacy config)."""
    cleaned = redact_secrets(str(val))
    if limit > 0 and len(cleaned) > limit:
        return cleaned[:limit]
    return cleaned
