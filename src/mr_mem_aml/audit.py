"""Tamper-evident append-only hash-chain audit ledger compatibility shim.

Primary pure-stdlib implementation lives in ``mr_mem_aml.truespan.security`` so
Gen-1 AML and Gen-2 TrueSpan share a single hash-chain format and event catalog.
"""

from __future__ import annotations

from mr_mem_aml.truespan.security import (
    GENESIS_HASH,
    VALID_EVENT_TYPES,
    AuditLedger,
    _sanitize_meta,
    compute_entry_hash,
)

__all__ = [
    "AuditLedger",
    "GENESIS_HASH",
    "VALID_EVENT_TYPES",
    "_sanitize_meta",
    "compute_entry_hash",
]
