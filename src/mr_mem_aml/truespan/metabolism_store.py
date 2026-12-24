"""SQLite WAL sidecar store & records for Puzzle 6 Memory Metabolism & Provenance Isolation.

Stores strictly memory-side sidecar tables in the same tenant WAL SQLite DB (`secure_delete=ON`):
- `sb_provenance`: tracks `producer_principal`, `producer_kind`, and `trust_state` (`verified`,
  `provisional`, `promoted`, `rejected`) for subagent provisional isolation.
- `standing_activity`: tracks attention reinforcement / retrieval activity for 90-day cold decay
  without ever mutating canonical truth tables (`LCE_DESIGN.md` §3.4).
- `noop_rescan_candidates`: non-destructive slow-path recovery candidates for subtle pivots found
  inside `is_noop=1` user spans.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from collections.abc import Collection, Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from contextlib import contextmanager
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from ._utils import parse_epoch, utc_now_iso
from .storage_sqlite import open_wal_sqlite, sqlite_write_tx

DEFAULT_STANDING_COLD_DAYS = 90.0

EXPLICIT_ADD_PROVENANCE_KEYS: tuple[str, ...] = (
    "producer_principal", "producer_kind", "subagent_provisional",
)

VALID_NOOP_PIVOT_KINDS: tuple[str, ...] = (
    "PREFERENCE_SHIFT", "RULE_OR_CONSTRAINT", "CORRECTION_OR_NEGATION",
    "PLAN_SETTLEMENT", "DECISION_PIVOT",
)

VALID_NOOP_CANDIDATE_STATUSES: tuple[str, ...] = (
    "OPEN", "ACKNOWLEDGED", "DISMISSED", "RECOVERED",
)


class ProducerKind(StrEnum):
    """Source authority tier for SB provenance isolation."""

    HUMAN_PRIMARY = "human_primary"
    HOST_BODY = "host_body"
    SUBAGENT_PROVISIONAL = "subagent_provisional"


class TrustState(StrEnum):
    """Lifecycle of SB provenance trust (provisional subagent writes cannot promote unverified)."""

    VERIFIED = "verified"
    PROVISIONAL = "provisional"
    PROMOTED = "promoted"
    REJECTED = "rejected"


@dataclass(frozen=True, slots=True)
class SBProvenanceRecord:
    """Provenance and trust-tier metadata for one SB (memory-side sidecar)."""

    global_id: str
    producer_principal: str = "user"
    producer_kind: ProducerKind = ProducerKind.HUMAN_PRIMARY
    trust_state: TrustState = TrustState.VERIFIED
    promoted_by_sb_id: str = ""
    promoted_at: str = ""
    known_at: str = ""
    updated_at: str = ""

    def is_unverified_at(self, as_of_ep: float | None = None) -> bool:
        """True if this SB is provisional/rejected (or not yet promoted at `as_of`)."""
        if self.trust_state is TrustState.VERIFIED:
            return False
        if self.trust_state in (TrustState.PROVISIONAL, TrustState.REJECTED):
            return True
        if self.trust_state is TrustState.PROMOTED and as_of_ep is not None and self.promoted_at:
            prom_ep = parse_epoch(self.promoted_at)
            if prom_ep is not None and prom_ep > as_of_ep + 1e-6:
                return True
        return False

    def to_dict(self) -> dict[str, Any]:
        return {
            "global_id": self.global_id,
            "producer_principal": self.producer_principal,
            "producer_kind": self.producer_kind.value,
            "trust_state": self.trust_state.value,
            "promoted_by_sb_id": self.promoted_by_sb_id,
            "promoted_at": self.promoted_at,
            "known_at": self.known_at,
            "updated_at": self.updated_at,
        }


@dataclass(frozen=True, slots=True)
class StandingActivityRecord:
    """Attention-activity ledger for `standing=True` blocks (`LCE_DESIGN.md` §3.4)."""

    global_id: str
    last_reinforced_at: str = ""
    last_hit_at: str = ""
    hit_count: int = 0
    decay_state: str = "warm"
    updated_at: str = ""
    activity_timestamps: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "global_id": self.global_id,
            "last_reinforced_at": self.last_reinforced_at,
            "last_hit_at": self.last_hit_at,
            "hit_count": self.hit_count,
            "decay_state": self.decay_state,
            "updated_at": self.updated_at,
            "activity_timestamps": list(self.activity_timestamps),
        }


@dataclass(frozen=True, slots=True)
class StandingDecayVerdict:
    """Deterministic attention-decay evaluation for one standing SB at `ref_time`."""

    global_id: str
    decay_state: str
    age_days: float
    last_active_at: str
    cold_after_days: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "global_id": self.global_id,
            "decay_state": self.decay_state,
            "age_days": round(self.age_days, 2),
            "last_active_at": self.last_active_at,
            "cold_after_days": self.cold_after_days,
        }


@dataclass(frozen=True, slots=True)
class NoopRescanCandidate:
    """Non-destructive recovery candidate for a subtle pivot found inside `is_noop=1` spans."""

    candidate_id: str
    span_id: str
    session_id: str
    pivot_kind: str
    confidence: float
    excerpt: str
    rationale: str
    status: str = "OPEN"
    detected_at: str = ""
    span_timestamp: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "span_id": self.span_id,
            "session_id": self.session_id,
            "pivot_kind": self.pivot_kind,
            "confidence": round(self.confidence, 4),
            "excerpt": self.excerpt,
            "rationale": self.rationale,
            "status": self.status,
            "detected_at": self.detected_at,
            "span_timestamp": self.span_timestamp,
        }


@dataclass(frozen=True, slots=True)
class RawClosureAudit:
    """Global transitive raw-evidence closure audit across a set of support SBs."""

    independent_components: int
    distinct_sessions: int
    raw_span_count: int
    sb_to_component: Mapping[str, str]
    component_keys: tuple[str, ...]
    collapsed_pairs: tuple[tuple[str, str], ...]


def _max_iso(a: str, b: str) -> str:
    if not a:
        return b
    if not b:
        return a
    ea, eb = parse_epoch(a), parse_epoch(b)
    if ea is not None and eb is not None:
        return a if ea >= eb else b
    return max(a, b)


class SQLiteMetabolismStore:
    """WAL SQLite sidecar store for Puzzle 6 provenance, standing cold decay & NOOP rescan."""

    DDL_STATEMENTS: tuple[str, ...] = (
        """
        CREATE TABLE IF NOT EXISTS sb_provenance (
            global_id           TEXT PRIMARY KEY,
            producer_principal  TEXT NOT NULL DEFAULT 'user',
            producer_kind       TEXT NOT NULL DEFAULT 'human_primary'
                                CHECK (producer_kind IN ('human_primary', 'host_body', 'subagent_provisional')),
            trust_state         TEXT NOT NULL DEFAULT 'verified'
                                CHECK (trust_state IN ('verified', 'provisional', 'promoted', 'rejected')),
            promoted_by_sb_id   TEXT NOT NULL DEFAULT '',
            promoted_at         TEXT NOT NULL DEFAULT '',
            known_at            TEXT NOT NULL DEFAULT '',
            updated_at          TEXT NOT NULL
        );
        """,
        "CREATE INDEX IF NOT EXISTS idx_sb_prov_trust ON sb_provenance(trust_state, producer_kind);",
        "CREATE INDEX IF NOT EXISTS idx_sb_prov_principal ON sb_provenance(producer_principal);",
        """
        CREATE TABLE IF NOT EXISTS standing_activity (
            global_id                TEXT PRIMARY KEY,
            last_reinforced_at       TEXT NOT NULL DEFAULT '',
            last_hit_at              TEXT NOT NULL DEFAULT '',
            hit_count                INTEGER NOT NULL DEFAULT 0,
            decay_state              TEXT NOT NULL DEFAULT 'warm'
                                     CHECK (decay_state IN ('warm', 'cold_standing')),
            activity_timestamps_json TEXT NOT NULL DEFAULT '[]',
            updated_at               TEXT NOT NULL
        );
        """,
        "CREATE INDEX IF NOT EXISTS idx_standing_act_state ON standing_activity(decay_state);",
        """
        CREATE TABLE IF NOT EXISTS noop_rescan_candidates (
            candidate_id    TEXT PRIMARY KEY,
            span_id         TEXT NOT NULL UNIQUE,
            session_id      TEXT NOT NULL,
            pivot_kind      TEXT NOT NULL,
            confidence      REAL NOT NULL,
            excerpt         TEXT NOT NULL,
            rationale       TEXT NOT NULL,
            status          TEXT NOT NULL DEFAULT 'OPEN'
                            CHECK (status IN ('OPEN', 'ACKNOWLEDGED', 'DISMISSED', 'RECOVERED')),
            detected_at     TEXT NOT NULL,
            span_timestamp  TEXT NOT NULL DEFAULT ''
        );
        """,
        "CREATE INDEX IF NOT EXISTS idx_noop_rescan_status ON noop_rescan_candidates(status, detected_at);",
    )

    def __init__(self, db_path: str | Path, *, readonly: bool = False) -> None:
        self.db_path = Path(db_path).expanduser().resolve()
        self._readonly = readonly
        self._write_lock = threading.RLock()
        if not readonly:
            self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        if self._readonly:
            conn = open_readonly_sqlite(self.db_path)
            if conn is None:
                raise sqlite3.OperationalError(f"cannot open readonly: {self.db_path}")
            return conn
        return open_wal_sqlite(self.db_path, secure_delete=True)

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        with sqlite_write_tx(self._connect, self._write_lock) as conn:
            yield conn

    def _init_schema(self) -> None:
        with self._tx() as conn:
            for ddl in self.DDL_STATEMENTS:
                conn.execute(ddl)
            cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(standing_activity);").fetchall()}
            if "activity_timestamps_json" not in cols:
                conn.execute(
                    "ALTER TABLE standing_activity ADD COLUMN activity_timestamps_json TEXT NOT NULL DEFAULT '[]';"
                )

    @staticmethod
    def _row_to_provenance(r: sqlite3.Row) -> SBProvenanceRecord:
        return SBProvenanceRecord(
            global_id=str(r["global_id"]),
            producer_principal=str(r["producer_principal"]),
            producer_kind=ProducerKind(str(r["producer_kind"])),
            trust_state=TrustState(str(r["trust_state"])),
            promoted_by_sb_id=str(r["promoted_by_sb_id"]),
            promoted_at=str(r["promoted_at"]),
            known_at=str(r["known_at"]),
            updated_at=str(r["updated_at"]),
        )

    def upsert_provenance(self, records: Sequence[SBProvenanceRecord]) -> int:
        if not records:
            return 0
        now_iso = utc_now_iso()
        written = 0
        with self._tx() as conn:
            for rec in records:
                conn.execute(
                    """
                    INSERT INTO sb_provenance
                        (global_id, producer_principal, producer_kind, trust_state,
                         promoted_by_sb_id, promoted_at, known_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(global_id) DO UPDATE SET
                        producer_principal = CASE WHEN sb_provenance.trust_state = 'rejected'
                            THEN sb_provenance.producer_principal ELSE excluded.producer_principal END,
                        producer_kind = CASE WHEN sb_provenance.trust_state = 'rejected'
                            THEN sb_provenance.producer_kind ELSE excluded.producer_kind END,
                        trust_state = CASE
                            WHEN sb_provenance.trust_state = 'provisional' AND excluded.trust_state = 'verified'
                            THEN 'promoted'
                            WHEN sb_provenance.trust_state = 'rejected' THEN 'rejected'
                            ELSE excluded.trust_state
                        END,
                        promoted_by_sb_id = CASE
                            WHEN sb_provenance.trust_state = 'rejected' THEN sb_provenance.promoted_by_sb_id
                            WHEN sb_provenance.trust_state = 'provisional' AND excluded.trust_state = 'verified'
                            THEN COALESCE(NULLIF(excluded.promoted_by_sb_id, ''), sb_provenance.promoted_by_sb_id)
                            ELSE excluded.promoted_by_sb_id
                        END,
                        promoted_at = CASE
                            WHEN sb_provenance.trust_state = 'rejected' THEN sb_provenance.promoted_at
                            WHEN sb_provenance.trust_state = 'provisional' AND excluded.trust_state = 'verified'
                            THEN COALESCE(NULLIF(excluded.promoted_at, ''), NULLIF(excluded.known_at, ''), excluded.updated_at)
                            ELSE excluded.promoted_at
                        END,
                        known_at = CASE WHEN sb_provenance.known_at = '' THEN excluded.known_at ELSE sb_provenance.known_at END,
                        updated_at = excluded.updated_at;
                    """,
                    (
                        rec.global_id, rec.producer_principal, rec.producer_kind.value,
                        rec.trust_state.value, rec.promoted_by_sb_id, rec.promoted_at,
                        rec.known_at, rec.updated_at or now_iso,
                    ),
                )
                written += 1
        return written

    def get_provenance(self, global_id: str) -> SBProvenanceRecord | None:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT * FROM sb_provenance WHERE global_id = ?;", (str(global_id),)
            ).fetchone()
            return self._row_to_provenance(row) if row is not None else None
        finally:
            conn.close()

    def load_unverified_provisional_ids(self, *, as_of: str | None = None) -> set[str]:
        """Return SB IDs currently blocked as unverified provisional or rejected at `as_of`."""
        as_of_ep = parse_epoch(as_of)
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT * FROM sb_provenance WHERE trust_state IN ('provisional', 'rejected', 'promoted');"
            ).fetchall()
        finally:
            conn.close()
        return {
            rec.global_id
            for r in rows
            if (rec := self._row_to_provenance(r)).is_unverified_at(as_of_ep)
        }

    def list_provenance(
        self,
        *,
        trust_states: Sequence[str] | None = None,
        allowed_sb_ids: AbstractSet[str] | None = None,
        as_of: str | None = None,
    ) -> list[SBProvenanceRecord]:
        as_of_ep = parse_epoch(as_of)
        conn = self._connect()
        try:
            rows = conn.execute("SELECT * FROM sb_provenance ORDER BY global_id;").fetchall()
        finally:
            conn.close()
        norm_states = {str(s).strip().lower() for s in (trust_states or ()) if str(s).strip()}
        out: list[SBProvenanceRecord] = []
        for r in rows:
            rec = self._row_to_provenance(r)
            if allowed_sb_ids is not None and rec.global_id not in allowed_sb_ids:
                continue
            if as_of_ep is not None:
                k_ep = parse_epoch(rec.known_at) if rec.known_at else None
                if k_ep is not None and k_ep > as_of_ep + 1e-6:
                    continue
                if rec.trust_state in (TrustState.PROMOTED, TrustState.REJECTED) and rec.promoted_at:
                    p_ep = parse_epoch(rec.promoted_at)
                    if p_ep is not None and p_ep > as_of_ep + 1e-6:
                        rec = SBProvenanceRecord(
                            global_id=rec.global_id, producer_principal=rec.producer_principal,
                            producer_kind=rec.producer_kind, trust_state=TrustState.PROVISIONAL,
                            promoted_by_sb_id="", promoted_at="", known_at=rec.known_at, updated_at=rec.updated_at,
                        )
            if norm_states and rec.trust_state.value not in norm_states:
                continue
            out.append(rec)
        return out

    def promote_provisional(
        self, global_id: str, *, promoted_by_sb_id: str = "", promoted_at: str | None = None,
    ) -> bool:
        now_iso = utc_now_iso()
        eff_at = str(promoted_at).strip() if promoted_at else now_iso
        with self._tx() as conn:
            cur = conn.execute(
                """
                UPDATE sb_provenance
                SET trust_state = 'promoted', promoted_by_sb_id = ?, promoted_at = ?, updated_at = ?
                WHERE global_id = ? AND trust_state = 'provisional';
                """,
                (str(promoted_by_sb_id or ""), eff_at, now_iso, str(global_id)),
            )
            return cur.rowcount > 0

    def reject_provisional(
        self, global_id: str, *, rejected_by_sb_id: str = "", rejected_at: str | None = None,
    ) -> bool:
        now_iso = utc_now_iso()
        eff_at = str(rejected_at).strip() if rejected_at else now_iso
        with self._tx() as conn:
            cur = conn.execute(
                """
                UPDATE sb_provenance
                SET trust_state = 'rejected', promoted_by_sb_id = ?, promoted_at = ?, updated_at = ?
                WHERE global_id = ? AND trust_state = 'provisional';
                """,
                (str(rejected_by_sb_id or ""), eff_at, now_iso, str(global_id)),
            )
            return cur.rowcount > 0

    def record_standing_activity(
        self, global_id: str, *, at: str | None = None, is_hit: bool = False, decay_state: str = "warm",
    ) -> None:
        now_iso = utc_now_iso()
        eff_at = str(at).strip() if at else now_iso
        d_state = decay_state if decay_state in ("warm", "cold_standing") else "warm"
        with self._tx() as conn:
            row = conn.execute(
                "SELECT last_reinforced_at, last_hit_at, hit_count, activity_timestamps_json "
                "FROM standing_activity WHERE global_id = ?;",
                (str(global_id),),
            ).fetchone()
            if row is None:
                ts_list = [eff_at] if eff_at else []
                conn.execute(
                    """
                    INSERT INTO standing_activity
                        (global_id, last_reinforced_at, last_hit_at, hit_count, decay_state, activity_timestamps_json, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        str(global_id), eff_at, eff_at if is_hit else "", 1 if is_hit else 0,
                        d_state, json.dumps(ts_list), now_iso,
                    ),
                )
                return
            try:
                hist = list(json.loads(str(row["activity_timestamps_json"] or "[]")))
            except json.JSONDecodeError:
                hist = []
            for seed_ts in (str(row["last_reinforced_at"] or ""), str(row["last_hit_at"] or ""), eff_at):
                if seed_ts and seed_ts not in hist:
                    hist.append(seed_ts)
            hist = sorted(set(hist))[-64:]
            new_r = _max_iso(str(row["last_reinforced_at"] or ""), eff_at)
            new_h = _max_iso(str(row["last_hit_at"] or ""), eff_at) if is_hit else str(row["last_hit_at"] or "")
            new_cnt = int(row["hit_count"]) + (1 if is_hit else 0)
            conn.execute(
                """
                UPDATE standing_activity
                SET last_reinforced_at = ?, last_hit_at = ?, hit_count = ?, decay_state = ?,
                    activity_timestamps_json = ?, updated_at = ?
                WHERE global_id = ?;
                """,
                (new_r, new_h, new_cnt, d_state, json.dumps(hist), now_iso, str(global_id)),
            )

    def load_all_standing_activity(self) -> dict[str, StandingActivityRecord]:
        conn = self._connect()
        try:
            rows = conn.execute("SELECT * FROM standing_activity;").fetchall()
        finally:
            conn.close()
        out: dict[str, StandingActivityRecord] = {}
        for r in rows:
            try:
                raw_ts = json.loads(str(r["activity_timestamps_json"] or "[]"))
                ts_tup = tuple(str(x) for x in raw_ts if str(x).strip()) if isinstance(raw_ts, list) else ()
            except (json.JSONDecodeError, IndexError, KeyError):
                ts_tup = ()
            out[str(r["global_id"])] = StandingActivityRecord(
                global_id=str(r["global_id"]), last_reinforced_at=str(r["last_reinforced_at"]),
                last_hit_at=str(r["last_hit_at"]), hit_count=int(r["hit_count"]),
                decay_state=str(r["decay_state"]), updated_at=str(r["updated_at"]),
                activity_timestamps=ts_tup,
            )
        return out

    @staticmethod
    def _row_to_noop_cand(r: sqlite3.Row) -> NoopRescanCandidate:
        return NoopRescanCandidate(
            candidate_id=str(r["candidate_id"]), span_id=str(r["span_id"]),
            session_id=str(r["session_id"]), pivot_kind=str(r["pivot_kind"]),
            confidence=float(r["confidence"]), excerpt=str(r["excerpt"]),
            rationale=str(r["rationale"]), status=str(r["status"]),
            detected_at=str(r["detected_at"]), span_timestamp=str(r["span_timestamp"]),
        )

    def insert_noop_candidate_if_new(self, cand: NoopRescanCandidate) -> bool:
        with self._tx() as conn:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO noop_rescan_candidates
                    (candidate_id, span_id, session_id, pivot_kind, confidence,
                     excerpt, rationale, status, detected_at, span_timestamp)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    cand.candidate_id, cand.span_id, cand.session_id, cand.pivot_kind,
                    float(cand.confidence), cand.excerpt, cand.rationale, cand.status,
                    cand.detected_at or utc_now_iso(), cand.span_timestamp,
                ),
            )
            return cur.rowcount > 0

    def list_noop_candidates(
        self,
        *,
        statuses: Sequence[str] | None = None,
        allowed_span_ids: AbstractSet[str] | None = None,
        as_of: str | None = None,
    ) -> list[NoopRescanCandidate]:
        as_of_ep = parse_epoch(as_of)
        conn = self._connect()
        try:
            if statuses:
                norm = [str(s).strip().upper() for s in statuses if str(s).strip()]
                qm = ",".join("?" for _ in norm)
                rows = conn.execute(
                    f"SELECT * FROM noop_rescan_candidates WHERE status IN ({qm}) ORDER BY detected_at DESC, candidate_id;",
                    norm,
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM noop_rescan_candidates ORDER BY detected_at DESC, candidate_id;"
                ).fetchall()
        finally:
            conn.close()
        out = [self._row_to_noop_cand(r) for r in rows]
        if allowed_span_ids is not None:
            out = [c for c in out if c.span_id in allowed_span_ids]
        if as_of_ep is not None:
            out = [
                c for c in out
                if not c.span_timestamp or (parse_epoch(c.span_timestamp) or 0.0) <= as_of_ep + 1e-6
            ]
        return out

    def update_noop_candidate_status(self, candidate_id: str, status: str) -> bool:
        norm = str(status or "").strip().upper()
        if norm not in VALID_NOOP_CANDIDATE_STATUSES:
            raise ValueError(f"Unsupported NOOP candidate status: {status!r}")
        with self._tx() as conn:
            cur = conn.execute(
                "UPDATE noop_rescan_candidates SET status = ? WHERE candidate_id = ?;",
                (norm, str(candidate_id)),
            )
            return cur.rowcount > 0


def purge_metabolism_tables_in_tx(
    conn: sqlite3.Connection, *, purged_sb_ids: Collection[str],
    purged_span_ids: Collection[str] = (), clear_all: bool = False,
) -> dict[str, int]:
    """Cascade-delete Puzzle 6 sidecar rows inside `purge_truespan_store()` TX."""
    stats = {
        "purged_sb_provenance": 0,
        "purged_standing_activity": 0,
        "purged_noop_rescan_candidates": 0,
    }
    tables = {
        str(r[0])
        for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' "
            "AND name IN ('sb_provenance', 'standing_activity', 'noop_rescan_candidates');"
        ).fetchall()
    }
    if not tables:
        return stats
    if clear_all:
        for tbl, key in (
            ("sb_provenance", "purged_sb_provenance"),
            ("standing_activity", "purged_standing_activity"),
            ("noop_rescan_candidates", "purged_noop_rescan_candidates"),
        ):
            if tbl in tables:
                stats[key] = conn.execute(f"DELETE FROM {tbl};").rowcount
        return stats

    dead_sbs = sorted({str(x) for x in purged_sb_ids if str(x).strip()})
    for idx in range(0, len(dead_sbs), 400):
        chunk = dead_sbs[idx : idx + 400]
        qm = ",".join("?" for _ in chunk)
        if "sb_provenance" in tables:
            stats["purged_sb_provenance"] += conn.execute(
                f"DELETE FROM sb_provenance WHERE global_id IN ({qm});", chunk
            ).rowcount
            conn.execute(
                f"UPDATE sb_provenance SET promoted_by_sb_id = '' WHERE promoted_by_sb_id IN ({qm});", chunk
            )
        if "standing_activity" in tables:
            stats["purged_standing_activity"] += conn.execute(
                f"DELETE FROM standing_activity WHERE global_id IN ({qm});", chunk
            ).rowcount

    dead_spans = sorted({str(x) for x in purged_span_ids if str(x).strip()})
    if "noop_rescan_candidates" in tables:
        for idx in range(0, len(dead_spans), 400):
            chunk = dead_spans[idx : idx + 400]
            qm = ",".join("?" for _ in chunk)
            stats["purged_noop_rescan_candidates"] += conn.execute(
                f"DELETE FROM noop_rescan_candidates WHERE span_id IN ({qm});", chunk
            ).rowcount
    return stats


def _is_readonly_without_wal(p: Path) -> bool:
    """True when `p` is read-only and has no non-empty pending WAL file."""
    try:
        mode_ro = (
            (p.stat().st_mode & 0o222) == 0 if os.name != "nt" else (not os.access(p, os.W_OK))
        )
        if not (mode_ro or not os.access(p, os.W_OK)):
            return False
        wal = p.with_name(p.name + "-wal")
        return (not wal.is_file()) or wal.stat().st_size == 0
    except OSError:
        return False


def open_readonly_sqlite(db_path: str | Path) -> sqlite3.Connection | None:
    """Open an existing SQLite DB strictly read-only (`?mode=ro`, fallback `immutable=1`)."""
    p = Path(db_path)
    if not p.is_file():
        return None
    uri = p.resolve().as_uri()
    suffixes = (
        ("?mode=ro&immutable=1", "?mode=ro")
        if _is_readonly_without_wal(p)
        else ("?mode=ro", "?mode=ro&immutable=1")
    )
    for suffix in suffixes:
        conn: sqlite3.Connection | None = None
        try:
            conn = sqlite3.connect(f"{uri}{suffix}", uri=True, timeout=5.0)
            conn.row_factory = sqlite3.Row
            conn.execute("SELECT 1 FROM sqlite_master LIMIT 1;").fetchone()
            return conn
        except sqlite3.Error:
            if conn is not None:
                conn.close()
            continue
    return None

def has_readonly_tables(
    db_path: str | Path, required_tables: Collection[str], *, require_all: bool = True
) -> bool:
    """Strictly read-only check for SQLite table existence (0 DDL on read-only mounts)."""
    req = tuple(dict.fromkeys(str(t) for t in required_tables if t))
    conn = open_readonly_sqlite(db_path) if req else None
    if conn is None:
        return False
    try:
        qm = ",".join("?" for _ in req)
        rows = conn.execute(
            f"SELECT name FROM sqlite_master WHERE type='table' AND name IN ({qm});", req
        ).fetchall()
        return (len(rows) == len(req)) if require_all else bool(rows)
    finally:
        conn.close()


def has_metabolism_tables(db_path: str | Path) -> bool:
    """Strictly read-only check avoiding DDL writes on read-only DB mounts during `search()`."""
    return has_readonly_tables(db_path, ("sb_provenance", "standing_activity"), require_all=False)


__all__ = [
    "DEFAULT_STANDING_COLD_DAYS", "EXPLICIT_ADD_PROVENANCE_KEYS",
    "VALID_NOOP_CANDIDATE_STATUSES", "VALID_NOOP_PIVOT_KINDS", "NoopRescanCandidate",
    "ProducerKind", "RawClosureAudit", "SBProvenanceRecord", "SQLiteMetabolismStore",
    "StandingActivityRecord", "StandingDecayVerdict", "TrustState",
    "has_metabolism_tables", "has_readonly_tables",
    "open_readonly_sqlite", "purge_metabolism_tables_in_tx",
]
