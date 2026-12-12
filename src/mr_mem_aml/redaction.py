"""Single-source-of-truth credential & PII redaction compatibility shim.

Primary pure-stdlib implementation lives in ``mr_mem_aml.truespan.security`` so
both Gen-1 AML and Gen-2 TrueSpan share identical ADR-0011 patterns without
diverging regex copies or requiring optional ``[aml]`` heavy dependencies.
"""

from __future__ import annotations

from mr_mem_aml.truespan.security import (
    _ALL_SECRET_RES,
    _BANK_CARD_RE,
    _BEARER_TOKEN_RE,
    _EMAIL_RE,
    _ID_CARD_RE,
    _KV_SECRET_RE,
    _PEM_PRIVATE_KEY_RE,
    _PHONE_RE,
    _PREFIX_SECRET_RES,
    _URL_QUERY_SECRET_RE,
    VALID_INGEST_MODES,
    VALID_TRUST_ZONES,
    _is_probable_bank_card,
    contains_secret,
    infer_trust_zone,
    redact_pii_text,
    redact_secrets,
    sanitize_log_text,
    scrub_egress_text,
    scrub_ingest_text,
)

__all__ = [
    "VALID_INGEST_MODES",
    "VALID_TRUST_ZONES",
    "_ALL_SECRET_RES",
    "_BANK_CARD_RE",
    "_BEARER_TOKEN_RE",
    "_EMAIL_RE",
    "_ID_CARD_RE",
    "_KV_SECRET_RE",
    "_PEM_PRIVATE_KEY_RE",
    "_PHONE_RE",
    "_PREFIX_SECRET_RES",
    "_URL_QUERY_SECRET_RE",
    "_is_probable_bank_card",
    "contains_secret",
    "infer_trust_zone",
    "redact_pii_text",
    "redact_secrets",
    "sanitize_log_text",
    "scrub_egress_text",
    "scrub_ingest_text",
]
