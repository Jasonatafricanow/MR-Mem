"""Tamper-evident append-only hash-chain audit ledger (audit.sqlite).

Records structured security & operational events (add, search, discover, flush,
purge, auth_denied) without ever storing raw message text, query plaintext, or
credential tokens. Every row is chained to its predecessor via SHA-256 so any
in-place modification or middle-row deletion is detected by ``verify_chain()``.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from mr_mem_aml.redaction import sanitize_log_text

VALID_EVENT_TYPES = frozenset(
    {
        "add",
        "search",
        "discover",
        "flush",
        "purge",
        "consolidate_sleep",
        "auth_denied",
        "export_memories",
        "export_segments",
        "export_evidence",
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
        if not parent_existed and os.name != "nt":
            os.chmod(self.path.parent, 0o700)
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
        meta_json = json.dumps(safe_meta, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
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
