"""Derived SQLite WAL persistence and canonical support-liveness store for proactive inspirations."""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from mr_mem_aml.truespan.bitemporal_a4r import parse_iso_utc
from mr_mem_aml.truespan.engine import TrueSpanStore
from mr_mem_aml.truespan.stretch import _resolve_sb_timestamps

DEFAULT_INSPIRATION_TTL_DAYS = 14
TRIGGER_PREFIX_HAZARD = "PREFIX_HAZARD_CHECK"
TRIGGER_CROSS_DOMAIN = "CROSS_DOMAIN_BRIDGE"
TRIGGER_SURFACE3_RECURRENCE = "SURFACE3_RECURRENCE_UPGRADE"
VALID_TRIGGER_KINDS: tuple[str, ...] = (
    TRIGGER_PREFIX_HAZARD,
    TRIGGER_CROSS_DOMAIN,
    TRIGGER_SURFACE3_RECURRENCE,
)
VALID_INSPIRATION_STATUSES: tuple[str, ...] = (
    "PENDING",
    "RESERVED",
    "CONSUMED",
    "DISMISSED",
    "EXPIRED",
    "INVALIDATED_BY_SUPPORT",
)
_SB_NUM_RE = re.compile(r"^[A-Za-z]+(\d+)$")


def _utc_now(now: str | datetime | None = None) -> datetime:
    if isinstance(now, datetime):
        return now.astimezone(UTC) if now.tzinfo is not None else now.replace(tzinfo=UTC)
    if isinstance(now, str) and now.strip():
        dt = parse_iso_utc(now)
        if dt is not None:
            return dt.astimezone(UTC)
    return datetime.now(UTC)


def _iso_utc(dt: datetime) -> str:
    return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_epoch(ts: str | None) -> float | None:
    if not ts or not str(ts).strip():
        return None
    dt = parse_iso_utc(str(ts).strip())
    return dt.timestamp() if dt is not None else None


def _sb_numeric_key(sb_id: str) -> tuple[int, str]:
    m = _SB_NUM_RE.match(sb_id.strip())
    if m:
        return (int(m.group(1)), sb_id.strip())
    return (10**9, sb_id.strip())


@dataclass(frozen=True, slots=True)
class InspirationMaterial:
    """Narrow downstream-consumable proactive cognition material (compatible with Mind-Runtime)."""

    material_id: str
    content: str

    def __post_init__(self) -> None:
        if not isinstance(self.material_id, str) or not self.material_id.strip():
            raise ValueError("material_id must be a nonempty string")
        if not isinstance(self.content, str) or not self.content.strip():
            raise ValueError("content must be a nonempty string")

    def to_dict(self) -> dict[str, str]:
        return {"material_id": self.material_id, "content": self.content}


@dataclass(frozen=True)
class InspirationRecord:
    """Full persisted record stored in derived SQLite table ``inspiration_materials``."""

    material_id: str
    pair_sig: str
    trigger_kind: str
    content: str
    anchor_tree_ids: tuple[str, ...] = ()
    support_sb_ids: tuple[str, ...] = ()
    created_at: str = ""
    expires_at: str = ""
    status: str = "PENDING"
    priority_score: float = 0.0
    reserved_wake_id: str | None = None
    reserved_at: str | None = None
    consumed_at: str | None = None

    def to_material(self) -> InspirationMaterial:
        return InspirationMaterial(material_id=self.material_id, content=self.content)


@dataclass(frozen=True)
class RejectedInspiration:
    """Permanent negative-constraint entry stored in ``rejected_inspirations``."""

    pair_sig: str
    trigger_kind: str
    root_anchors: tuple[str, ...] = ()
    dismissed_material_id: str = ""
    reason: str = ""
    rejected_at: str = ""


class SQLiteInspirationStore:
    """Derived WAL SQLite persistence for proactive inspiration pool and permanent negative ledger.

    Lives alongside existing v4.1.1 canonical tables without modifying any canonical table or DDL.
    """

    DDL_STATEMENTS: tuple[str, ...] = (
        """
        CREATE TABLE IF NOT EXISTS inspiration_materials (
            material_id             TEXT PRIMARY KEY,
            pair_sig                TEXT NOT NULL,
            trigger_kind            TEXT NOT NULL CHECK (trigger_kind IN (
                                        'PREFIX_HAZARD_CHECK',
                                        'CROSS_DOMAIN_BRIDGE',
                                        'SURFACE3_RECURRENCE_UPGRADE'
                                    )),
            content                 TEXT NOT NULL,
            anchor_tree_ids_json    TEXT NOT NULL DEFAULT '[]',
            support_sb_ids_json     TEXT NOT NULL DEFAULT '[]',
            priority_score          REAL NOT NULL DEFAULT 0.0,
            created_at              TEXT NOT NULL,
            expires_at              TEXT NOT NULL,
            status                  TEXT NOT NULL CHECK (status IN (
                                        'PENDING',
                                        'RESERVED',
                                        'CONSUMED',
                                        'DISMISSED',
                                        'EXPIRED',
                                        'INVALIDATED_BY_SUPPORT'
                                    )),
            reserved_wake_id        TEXT,
            reserved_at             TEXT,
            consumed_at             TEXT
        );
        """,
        "CREATE INDEX IF NOT EXISTS idx_insp_materials_status ON inspiration_materials(status, priority_score DESC, created_at DESC);",
        "CREATE INDEX IF NOT EXISTS idx_insp_materials_pair_sig ON inspiration_materials(pair_sig, status);",
        """
        CREATE TABLE IF NOT EXISTS rejected_inspirations (
            pair_sig                TEXT PRIMARY KEY,
            trigger_kind            TEXT NOT NULL,
            root_anchors_json       TEXT NOT NULL DEFAULT '[]',
            dismissed_material_id   TEXT NOT NULL DEFAULT '',
            reason                  TEXT NOT NULL DEFAULT '',
            rejected_at             TEXT NOT NULL
        );
        """,
        """
        CREATE TABLE IF NOT EXISTS inspiration_meta (
            meta_key                TEXT PRIMARY KEY,
            meta_value              TEXT NOT NULL,
            updated_at              TEXT NOT NULL
        );
        """,
    )

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._write_lock = threading.RLock()
        self.init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA busy_timeout = 15000;")
        conn.execute("PRAGMA temp_store = MEMORY;")
        return conn

    def init_schema(self) -> None:
        with self._write_lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE;")
                for stmt in self.DDL_STATEMENTS:
                    conn.execute(stmt)
                existing_cols = {
                    str(r["name"])
                    for r in conn.execute("PRAGMA table_info(inspiration_materials);").fetchall()
                }
                for col_name, col_ddl in (
                    ("reserved_wake_id", "TEXT"),
                    ("reserved_at", "TEXT"),
                    ("consumed_at", "TEXT"),
                ):
                    if col_name not in existing_cols:
                        conn.execute(
                            f"ALTER TABLE inspiration_materials ADD COLUMN {col_name} {col_ddl};"
                        )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_insp_materials_wake "
                    "ON inspiration_materials(reserved_wake_id, status);"
                )
                conn.execute("COMMIT;")
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK;")
                raise
            finally:
                conn.close()

    @staticmethod
    def _row_to_record(r: sqlite3.Row) -> InspirationRecord:
        keys = set(r.keys())
        return InspirationRecord(
            material_id=str(r["material_id"]),
            pair_sig=str(r["pair_sig"]),
            trigger_kind=str(r["trigger_kind"]),
            content=str(r["content"]),
            anchor_tree_ids=tuple(str(x) for x in json.loads(r["anchor_tree_ids_json"] or "[]")),
            support_sb_ids=tuple(str(x) for x in json.loads(r["support_sb_ids_json"] or "[]")),
            created_at=str(r["created_at"]),
            expires_at=str(r["expires_at"]),
            status=str(r["status"]),
            priority_score=float(r["priority_score"]),
            reserved_wake_id=(
                str(r["reserved_wake_id"])
                if "reserved_wake_id" in keys and r["reserved_wake_id"] is not None
                else None
            ),
            reserved_at=(
                str(r["reserved_at"])
                if "reserved_at" in keys and r["reserved_at"] is not None
                else None
            ),
            consumed_at=(
                str(r["consumed_at"])
                if "consumed_at" in keys and r["consumed_at"] is not None
                else None
            ),
        )

    def insert_material(self, record: InspirationRecord) -> None:
        if record.trigger_kind not in VALID_TRIGGER_KINDS:
            raise ValueError(f"Unsupported trigger_kind: {record.trigger_kind!r}")
        if record.status not in VALID_INSPIRATION_STATUSES:
            raise ValueError(f"Unsupported status: {record.status!r}")
        with self._write_lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE;")
                conn.execute(
                    """
                    INSERT OR REPLACE INTO inspiration_materials(
                        material_id, pair_sig, trigger_kind, content,
                        anchor_tree_ids_json, support_sb_ids_json, priority_score,
                        created_at, expires_at, status,
                        reserved_wake_id, reserved_at, consumed_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        record.material_id,
                        record.pair_sig,
                        record.trigger_kind,
                        record.content,
                        json.dumps(list(record.anchor_tree_ids), ensure_ascii=False),
                        json.dumps(list(record.support_sb_ids), ensure_ascii=False),
                        float(record.priority_score),
                        record.created_at,
                        record.expires_at,
                        record.status,
                        record.reserved_wake_id,
                        record.reserved_at,
                        record.consumed_at,
                    ),
                )
                conn.execute("COMMIT;")
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK;")
                raise
            finally:
                conn.close()

    def get_material(self, material_id: str) -> InspirationRecord | None:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT * FROM inspiration_materials WHERE material_id = ?;",
                (material_id,),
            ).fetchone()
            return self._row_to_record(row) if row is not None else None
        finally:
            conn.close()

    def list_materials(
        self,
        *,
        statuses: Sequence[str] | None = None,
        limit: int | None = None,
    ) -> list[InspirationRecord]:
        conn = self._connect()
        try:
            if statuses:
                placeholders = ",".join("?" for _ in statuses)
                sql = (
                    f"SELECT * FROM inspiration_materials WHERE status IN ({placeholders}) "
                    "ORDER BY priority_score DESC, created_at DESC, material_id ASC"
                )
                params: list[Any] = list(statuses)
            else:
                sql = (
                    "SELECT * FROM inspiration_materials "
                    "ORDER BY priority_score DESC, created_at DESC, material_id ASC"
                )
                params = []
            if limit is not None:
                sql += " LIMIT ?"
                params.append(int(limit))
            rows = conn.execute(sql + ";", params).fetchall()
            return [self._row_to_record(r) for r in rows]
        finally:
            conn.close()

    def pending_materials(self, *, limit: int = 20) -> tuple[InspirationMaterial, ...]:
        """Return narrow two-field ``InspirationMaterial`` tuples for downstream consumers."""
        recs = self.list_materials(statuses=("PENDING",), limit=limit)
        return tuple(r.to_material() for r in recs)

    def update_status(
        self,
        material_id: str,
        new_status: str,
        *,
        now: str | datetime | None = None,
    ) -> bool:
        if new_status not in VALID_INSPIRATION_STATUSES:
            raise ValueError(f"Unsupported status: {new_status!r}")
        with self._write_lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE;")
                if new_status in ("PENDING", "DISMISSED", "EXPIRED", "INVALIDATED_BY_SUPPORT"):
                    cur = conn.execute(
                        "UPDATE inspiration_materials "
                        "SET status = ?, reserved_wake_id = NULL, reserved_at = NULL "
                        "WHERE material_id = ?;",
                        (new_status, material_id),
                    )
                elif new_status == "CONSUMED":
                    now_iso = _iso_utc(_utc_now(now))
                    cur = conn.execute(
                        "UPDATE inspiration_materials "
                        "SET status = ?, reserved_at = NULL, "
                        "    consumed_at = COALESCE(consumed_at, ?) "
                        "WHERE material_id = ?;",
                        (new_status, now_iso, material_id),
                    )
                else:
                    cur = conn.execute(
                        "UPDATE inspiration_materials SET status = ? WHERE material_id = ?;",
                        (new_status, material_id),
                    )
                conn.execute("COMMIT;")
                return cur.rowcount > 0
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK;")
                raise
            finally:
                conn.close()

    def _revalidate_in_tx(
        self,
        conn: sqlite3.Connection,
        *,
        store: TrueSpanStore | None,
        now_ep: float,
        as_of_ep: float | None = None,
        span_timestamps: Mapping[str, Mapping[str, str]] | None = None,
    ) -> dict[str, int]:
        rows = conn.execute(
            "SELECT * FROM inspiration_materials WHERE status IN ('PENDING', 'RESERVED') "
            "ORDER BY priority_score DESC, created_at DESC, material_id ASC;"
        ).fetchall()
        checked = 0
        valid = 0
        expired = 0
        invalidated = 0
        for row in rows:
            rec = self._row_to_record(row)
            checked += 1
            exp_ep = _parse_epoch(rec.expires_at)
            if exp_ep is not None and now_ep > exp_ep:
                conn.execute(
                    "UPDATE inspiration_materials "
                    "SET status = 'EXPIRED', reserved_wake_id = NULL, reserved_at = NULL "
                    "WHERE material_id = ?;",
                    (rec.material_id,),
                )
                expired += 1
                continue
            if store is not None:
                support_ok = bool(rec.support_sb_ids)
                if support_ok:
                    for sb_id in rec.support_sb_ids:
                        ok_sb, _ = _is_sb_live_canonical(
                            sb_id, store, as_of_ep=as_of_ep, span_timestamps=span_timestamps
                        )
                        if not ok_sb:
                            support_ok = False
                            break
                if not support_ok:
                    conn.execute(
                        "UPDATE inspiration_materials "
                        "SET status = 'INVALIDATED_BY_SUPPORT', "
                        "    reserved_wake_id = NULL, reserved_at = NULL "
                        "WHERE material_id = ?;",
                        (rec.material_id,),
                    )
                    invalidated += 1
                    continue
            valid += 1
        return {
            "checked": checked,
            "valid": valid,
            "expired": expired,
            "invalidated_by_support": invalidated,
        }

    def reserve_next(
        self,
        wake_id: str,
        now: datetime | str | None = None,
        lease_ttl_minutes: int = 30,
        *,
        store: TrueSpanStore | None = None,
        as_of: str | None = None,
        span_timestamps: Mapping[str, Mapping[str, str]] | None = None,
    ) -> InspirationMaterial | None:
        """Atomically lease the top non-expired ``PENDING`` material for ``wake_id``.

        Runs inside a single ``BEGIN IMMEDIATE`` transaction:
        1. Revalidates ``PENDING``/``RESERVED`` records (expiry + canonical SB liveness).
        2. Reclaims zombie ``RESERVED`` leases older than ``lease_ttl_minutes`` back to ``PENDING``.
        3. Honors idempotency if ``wake_id`` already holds a valid ``RESERVED`` (returns it)
           or already-consumed record (clears lease timestamp residual and returns ``None``).
        4. Locks the highest-priority non-expired ``PENDING`` record as ``RESERVED`` and returns
           only the narrow two-field ``InspirationMaterial(material_id, content)``.
        """
        if not isinstance(wake_id, str) or not wake_id.strip():
            raise ValueError("wake_id must be a nonempty string")
        if (
            isinstance(lease_ttl_minutes, bool)
            or not isinstance(lease_ttl_minutes, int)
            or lease_ttl_minutes < 1
        ):
            raise ValueError("lease_ttl_minutes must be a positive integer")
        clean_wake = wake_id.strip()
        now_dt = _utc_now(now)
        now_ep = now_dt.timestamp()
        now_iso = _iso_utc(now_dt)
        as_of_ep = _parse_epoch(as_of)
        ttl_seconds = float(lease_ttl_minutes) * 60.0

        with self._write_lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE;")
                # 1. Revalidate pending & reserved inspirations inside the transaction
                self._revalidate_in_tx(
                    conn,
                    store=store,
                    now_ep=now_ep,
                    as_of_ep=as_of_ep,
                    span_timestamps=span_timestamps,
                )
                # 2. Reclaim timed-out zombie RESERVED leases back to PENDING
                reserved_rows = conn.execute(
                    "SELECT material_id, reserved_at FROM inspiration_materials "
                    "WHERE status = 'RESERVED';"
                ).fetchall()
                for rrow in reserved_rows:
                    res_ep = _parse_epoch(rrow["reserved_at"])
                    if res_ep is None or (now_ep - res_ep) > ttl_seconds:
                        conn.execute(
                            "UPDATE inspiration_materials "
                            "SET status = 'PENDING', reserved_wake_id = NULL, reserved_at = NULL "
                            "WHERE material_id = ? AND status = 'RESERVED';",
                            (str(rrow["material_id"]),),
                        )

                # 3. Idempotency check for wake_id
                held = conn.execute(
                    "SELECT material_id, content, status, reserved_at FROM inspiration_materials "
                    "WHERE reserved_wake_id = ? "
                    "ORDER BY CASE status WHEN 'RESERVED' THEN 0 WHEN 'CONSUMED' THEN 1 ELSE 2 END, "
                    "         created_at DESC LIMIT 1;",
                    (clean_wake,),
                ).fetchone()
                if held is not None:
                    held_status = str(held["status"])
                    held_mid = str(held["material_id"])
                    if held_status == "RESERVED":
                        conn.execute("COMMIT;")
                        return InspirationMaterial(
                            material_id=held_mid,
                            content=str(held["content"]),
                        )
                    if held_status == "CONSUMED":
                        if held["reserved_at"] is not None:
                            conn.execute(
                                "UPDATE inspiration_materials SET reserved_at = NULL "
                                "WHERE material_id = ?;",
                                (held_mid,),
                            )
                        conn.execute("COMMIT;")
                        return None
                    conn.execute(
                        "UPDATE inspiration_materials "
                        "SET reserved_wake_id = NULL, reserved_at = NULL "
                        "WHERE material_id = ?;",
                        (held_mid,),
                    )
                    conn.execute("COMMIT;")
                    return None

                # 4. Atomically lock top non-expired PENDING material
                cand_rows = conn.execute(
                    "SELECT material_id, content, expires_at FROM inspiration_materials "
                    "WHERE status = 'PENDING' "
                    "ORDER BY priority_score DESC, created_at DESC, material_id ASC;"
                ).fetchall()
                chosen: sqlite3.Row | None = None
                for crow in cand_rows:
                    exp_ep = _parse_epoch(crow["expires_at"])
                    if exp_ep is not None and now_ep > exp_ep:
                        conn.execute(
                            "UPDATE inspiration_materials "
                            "SET status = 'EXPIRED', reserved_wake_id = NULL, reserved_at = NULL "
                            "WHERE material_id = ?;",
                            (str(crow["material_id"]),),
                        )
                        continue
                    chosen = crow
                    break

                if chosen is None:
                    conn.execute("COMMIT;")
                    return None

                chosen_mid = str(chosen["material_id"])
                chosen_content = str(chosen["content"])
                conn.execute(
                    "UPDATE inspiration_materials "
                    "SET status = 'RESERVED', reserved_wake_id = ?, reserved_at = ? "
                    "WHERE material_id = ? AND status = 'PENDING';",
                    (clean_wake, now_iso, chosen_mid),
                )
                conn.execute("COMMIT;")
                return InspirationMaterial(material_id=chosen_mid, content=chosen_content)
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK;")
                raise
            finally:
                conn.close()

    def consume_for_wake(
        self,
        wake_id: str,
        now: datetime | str | None = None,
        *,
        store: TrueSpanStore | None = None,
        as_of: str | None = None,
        span_timestamps: Mapping[str, Mapping[str, str]] | None = None,
        verify_only: bool = False,
        return_detail: bool | None = None,
    ) -> Any:
        """Atomically revalidate H1 support and transition ``RESERVED`` -> ``CONSUMED`` for ``wake_id``.

        Inside a single ``BEGIN IMMEDIATE`` write transaction, before flipping ``RESERVED`` to
        ``CONSUMED``, re-checks expiry and runs ``_is_sb_live_canonical`` (H1) across all
        supporting ``sb_id`` entries whenever ``store`` is provided. If a concurrent ``forgets``
        or ``updates`` invalidated any supporting block after ``reserve_next``, atomically marks
        the row ``INVALIDATED_BY_SUPPORT`` (never ``CONSUMED``) and returns a rejection payload
        ``{consumed=False, invalidated_by_support=True, ...}``.

        Returns a structured dict when ``return_detail=True`` or when ``store`` / ``verify_only``
        is supplied (unless ``return_detail=False``); otherwise returns ``material_id | None``
        for legacy callers.
        """
        if not isinstance(wake_id, str) or not wake_id.strip():
            raise ValueError("wake_id must be a nonempty string")
        clean_wake = wake_id.strip()
        now_dt = _utc_now(now)
        now_ep = now_dt.timestamp()
        now_iso = _iso_utc(now_dt)
        as_of_ep = _parse_epoch(as_of)
        want_detail = (
            bool(return_detail)
            if return_detail is not None
            else (store is not None or bool(verify_only))
        )

        def _finish(detail: dict[str, Any]) -> Any:
            if want_detail:
                return detail
            return detail["material_id"] if detail["consumed"] else None

        with self._write_lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE;")
                row = conn.execute(
                    "SELECT * FROM inspiration_materials "
                    "WHERE reserved_wake_id = ? "
                    "ORDER BY CASE status WHEN 'RESERVED' THEN 0 WHEN 'CONSUMED' THEN 1 ELSE 2 END, "
                    "         created_at DESC "
                    "LIMIT 1;",
                    (clean_wake,),
                ).fetchone()
                if row is None:
                    conn.execute("COMMIT;")
                    return _finish(
                        {
                            "consumed": False,
                            "valid": False,
                            "invalidated_by_support": False,
                            "material_id": None,
                            "rejected_material_id": None,
                            "status": None,
                            "reason": "not_found",
                        }
                    )
                rec = self._row_to_record(row)
                mat_id = rec.material_id
                st = rec.status
                if st == "RESERVED":
                    exp_ep = _parse_epoch(rec.expires_at)
                    if exp_ep is not None and now_ep > exp_ep:
                        conn.execute(
                            "UPDATE inspiration_materials "
                            "SET status = 'EXPIRED', reserved_wake_id = NULL, reserved_at = NULL "
                            "WHERE material_id = ? AND status = 'RESERVED';",
                            (mat_id,),
                        )
                        conn.execute("COMMIT;")
                        return _finish(
                            {
                                "consumed": False,
                                "valid": False,
                                "invalidated_by_support": False,
                                "material_id": None,
                                "rejected_material_id": mat_id,
                                "status": "EXPIRED",
                                "reason": "expired",
                            }
                        )
                    if store is not None:
                        support_ok = bool(rec.support_sb_ids)
                        fail_why = "" if support_ok else "empty_support_sb_ids"
                        if support_ok:
                            for sb_id in rec.support_sb_ids:
                                ok_sb, why_sb = _is_sb_live_canonical(
                                    sb_id,
                                    store,
                                    as_of_ep=as_of_ep,
                                    span_timestamps=span_timestamps,
                                )
                                if not ok_sb:
                                    support_ok = False
                                    fail_why = why_sb or f"stale_support:{sb_id}"
                                    break
                        if not support_ok:
                            conn.execute(
                                "UPDATE inspiration_materials "
                                "SET status = 'INVALIDATED_BY_SUPPORT', "
                                "    reserved_wake_id = NULL, reserved_at = NULL "
                                "WHERE material_id = ? AND status = 'RESERVED';",
                                (mat_id,),
                            )
                            conn.execute("COMMIT;")
                            return _finish(
                                {
                                    "consumed": False,
                                    "valid": False,
                                    "invalidated_by_support": True,
                                    "material_id": None,
                                    "rejected_material_id": mat_id,
                                    "status": "INVALIDATED_BY_SUPPORT",
                                    "reason": fail_why,
                                }
                            )
                    if verify_only:
                        conn.execute("COMMIT;")
                        return _finish(
                            {
                                "consumed": True,
                                "valid": True,
                                "invalidated_by_support": False,
                                "material_id": mat_id,
                                "rejected_material_id": None,
                                "status": "RESERVED",
                                "reason": "",
                            }
                        )
                    conn.execute(
                        "UPDATE inspiration_materials "
                        "SET status = 'CONSUMED', reserved_at = NULL, consumed_at = ? "
                        "WHERE material_id = ? AND status = 'RESERVED';",
                        (now_iso, mat_id),
                    )
                    conn.execute("COMMIT;")
                    return _finish(
                        {
                            "consumed": True,
                            "valid": True,
                            "invalidated_by_support": False,
                            "material_id": mat_id,
                            "rejected_material_id": None,
                            "status": "CONSUMED",
                            "reason": "",
                        }
                    )
                if st == "CONSUMED":
                    conn.execute("COMMIT;")
                    return _finish(
                        {
                            "consumed": True,
                            "valid": True,
                            "invalidated_by_support": False,
                            "material_id": mat_id,
                            "rejected_material_id": None,
                            "status": "CONSUMED",
                            "reason": "already_consumed",
                        }
                    )
                if st == "INVALIDATED_BY_SUPPORT":
                    conn.execute("COMMIT;")
                    return _finish(
                        {
                            "consumed": False,
                            "valid": False,
                            "invalidated_by_support": True,
                            "material_id": None,
                            "rejected_material_id": mat_id,
                            "status": "INVALIDATED_BY_SUPPORT",
                            "reason": "already_invalidated_by_support",
                        }
                    )
                conn.execute("COMMIT;")
                return _finish(
                    {
                        "consumed": False,
                        "valid": False,
                        "invalidated_by_support": False,
                        "material_id": None,
                        "rejected_material_id": mat_id,
                        "status": st,
                        "reason": f"status_{st.lower()}",
                    }
                )
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK;")
                raise
            finally:
                conn.close()

    def release_for_wake(self, wake_id: str) -> str | None:
        """Release a ``RESERVED`` lease owned by ``wake_id`` back to ``PENDING``."""
        if not isinstance(wake_id, str) or not wake_id.strip():
            raise ValueError("wake_id must be a nonempty string")
        clean_wake = wake_id.strip()
        with self._write_lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE;")
                row = conn.execute(
                    "SELECT material_id FROM inspiration_materials "
                    "WHERE reserved_wake_id = ? AND status = 'RESERVED' LIMIT 1;",
                    (clean_wake,),
                ).fetchone()
                if row is None:
                    conn.execute("COMMIT;")
                    return None
                mat_id = str(row["material_id"])
                conn.execute(
                    "UPDATE inspiration_materials "
                    "SET status = 'PENDING', reserved_wake_id = NULL, reserved_at = NULL "
                    "WHERE material_id = ? AND status = 'RESERVED';",
                    (mat_id,),
                )
                conn.execute("COMMIT;")
                return mat_id
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK;")
                raise
            finally:
                conn.close()

    def _get_meta_sb_id_set(self, meta_key: str) -> set[str]:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT meta_value FROM inspiration_meta WHERE meta_key = ?;",
                (meta_key,),
            ).fetchone()
            if row is None or not row["meta_value"]:
                return set()
            parsed = json.loads(str(row["meta_value"]))
            return {str(x) for x in parsed} if isinstance(parsed, list) else set()
        except json.JSONDecodeError:
            return set()
        finally:
            conn.close()

    def _set_meta_sb_id_set(
        self,
        meta_key: str,
        sb_ids: Sequence[str],
        *,
        now: str | datetime | None = None,
    ) -> None:
        clean = sorted({str(x).strip() for x in sb_ids if str(x).strip()})
        now_iso = _iso_utc(_utc_now(now))
        with self._write_lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE;")
                conn.execute(
                    """
                    INSERT INTO inspiration_meta(meta_key, meta_value, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(meta_key) DO UPDATE SET
                        meta_value = excluded.meta_value,
                        updated_at = excluded.updated_at;
                    """,
                    (meta_key, json.dumps(clean, ensure_ascii=False), now_iso),
                )
                conn.execute("COMMIT;")
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK;")
                raise
            finally:
                conn.close()

    def get_discovery_watermark_sb_ids(self) -> set[str]:
        """Return the set of active SB global_ids already scanned by sleep inspiration discovery."""
        return self._get_meta_sb_id_set("discovery_active_sb_ids_json")

    def set_discovery_watermark_sb_ids(
        self,
        sb_ids: Sequence[str],
        *,
        now: str | datetime | None = None,
    ) -> None:
        """Persist the latest scanned active SB watermark without touching canonical tables."""
        self._set_meta_sb_id_set("discovery_active_sb_ids_json", sb_ids, now=now)

    def get_stretch_consolidation_watermark_sb_ids(self) -> set[str]:
        """Return the set of active SB global_ids already consolidated for stretch links."""
        return self._get_meta_sb_id_set("stretch_consolidation_active_sb_ids_json")

    def set_stretch_consolidation_watermark_sb_ids(
        self,
        sb_ids: Sequence[str],
        *,
        now: str | datetime | None = None,
    ) -> None:
        """Persist the latest active SB watermark scanned by sleep stretch consolidation."""
        self._set_meta_sb_id_set("stretch_consolidation_active_sb_ids_json", sb_ids, now=now)

    def record_rejection(self, rej: RejectedInspiration) -> None:
        now_s = rej.rejected_at or _iso_utc(_utc_now())
        with self._write_lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE;")
                conn.execute(
                    """
                    INSERT OR IGNORE INTO rejected_inspirations(
                        pair_sig, trigger_kind, root_anchors_json,
                        dismissed_material_id, reason, rejected_at
                    ) VALUES (?, ?, ?, ?, ?, ?);
                    """,
                    (
                        rej.pair_sig,
                        rej.trigger_kind,
                        json.dumps(list(rej.root_anchors), ensure_ascii=False),
                        rej.dismissed_material_id,
                        rej.reason,
                        now_s,
                    ),
                )
                conn.execute("COMMIT;")
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK;")
                raise
            finally:
                conn.close()

    def load_rejected_sigs(self) -> set[str]:
        conn = self._connect()
        try:
            return {
                str(r["pair_sig"])
                for r in conn.execute("SELECT pair_sig FROM rejected_inspirations;").fetchall()
            }
        finally:
            conn.close()

    def load_rejected_records(self) -> list[RejectedInspiration]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT * FROM rejected_inspirations ORDER BY rejected_at ASC, pair_sig ASC;"
            ).fetchall()
            return [
                RejectedInspiration(
                    pair_sig=str(r["pair_sig"]),
                    trigger_kind=str(r["trigger_kind"]),
                    root_anchors=tuple(str(x) for x in json.loads(r["root_anchors_json"] or "[]")),
                    dismissed_material_id=str(r["dismissed_material_id"]),
                    reason=str(r["reason"]),
                    rejected_at=str(r["rejected_at"]),
                )
                for r in rows
            ]
        finally:
            conn.close()

    def load_active_or_consumed_sigs(self) -> set[str]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT pair_sig FROM inspiration_materials "
                "WHERE status IN ('PENDING', 'RESERVED', 'CONSUMED', 'DISMISSED');"
            ).fetchall()
            return {str(r["pair_sig"]) for r in rows}
        finally:
            conn.close()

    def load_rejected_stretch_pair_shas(self) -> set[str]:
        """Read ``rejected_stretch_pairs`` if present in the same derived SQLite DB."""
        conn = self._connect()
        try:
            exists = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='rejected_stretch_pairs';"
            ).fetchone()
            if exists is None:
                return set()
            return {
                str(r["pair_sha256"])
                for r in conn.execute("SELECT pair_sha256 FROM rejected_stretch_pairs;").fetchall()
            }
        finally:
            conn.close()


# ---------------------------------------------------------------------------
# Support Liveness Helpers & Task 1.1: Four Deterministic Hard Gates (0 LLM)
# ---------------------------------------------------------------------------


def _is_sb_live_canonical(
    sb_id: str,
    store: TrueSpanStore,
    *,
    as_of_ep: float | None = None,
    span_timestamps: Mapping[str, Mapping[str, str]] | None = None,
) -> tuple[bool, str]:
    """Check H1 for a single supporting SB: active, unsealed, not superseded, ``known_at <= as_of``."""
    blk = store.block_by_id.get(sb_id)
    if blk is None:
        return False, f"missing_sb:{sb_id}"
    if blk.lifecycle != "active":
        return False, f"non_active_lifecycle:{sb_id}:{blk.lifecycle}"
    if getattr(blk, "is_sealed", 0):
        return False, f"sealed_sb:{sb_id}"
    if blk.spans and any(sid in store.sealed_span_ids for sid in blk.spans):
        return False, f"sealed_span_in_sb:{sb_id}"
    if blk.forgets and ("SELF" in blk.forgets or sb_id in blk.forgets):
        return False, f"self_forgotten_sb:{sb_id}"

    _, _, known_at = _resolve_sb_timestamps(store, blk, span_timestamps)
    if as_of_ep is not None:
        k_ep = _parse_epoch(known_at)
        if k_ep is not None and k_ep > as_of_ep + 1e-6:
            return False, f"future_sb:{sb_id}:{known_at}"
        for sid in blk.spans:
            sp = store.span_by_id.get(sid)
            if sp is not None and sp.timestamp:
                sp_ep = _parse_epoch(sp.timestamp)
                if sp_ep is not None and sp_ep > as_of_ep + 1e-6:
                    return False, f"future_span:{sid}"

    # Check updated_by (must have NO visible active successor under as_of)
    for succ_id in blk.updated_by:
        succ = store.block_by_id.get(succ_id)
        if succ is None or succ.lifecycle != "active":
            continue
        if succ.spans and any(sid in store.sealed_span_ids for sid in succ.spans):
            continue
        if as_of_ep is not None:
            _, _, succ_known = _resolve_sb_timestamps(store, succ, span_timestamps)
            succ_ep = _parse_epoch(succ_known)
            if succ_ep is not None and succ_ep > as_of_ep + 1e-6:
                continue
        return False, f"superseded_by:{sb_id}->{succ_id}"

    return True, ""
