"""Memory-side Epistemic Stance, Propositional Time Terminator & Dual-Axis Evolution Store.

Implements Path B Slice 1 (`LCE_FROZEN.md` §3-§4.1 & `LCE_DESIGN.md` §3.1, §4.5, §4.8):
- Reuses core `EpistemicStatus` and `TemporalScope` from `mr_mem.memory.semantic_contracts`.
- Persists 3 dedicated sidecar tables (`sb_epistemic_state`, `sb_terminator_settles`,
  `sb_evolution_edges`) inside the tenant TrueSpan SQLite WAL file without modifying any of
  the 9 v4.1.1 canonical truth tables.
- Computes the `Thread` (bright / `DAY`) vs `Path A` (dark / `PAST`) terminator dynamically
  from `(said_happened, stated_deadline_iso, settles <= now)` — never moving SBs between
  containers and never leaking terminator fields into QA `search()` readout (`LCE_FROZEN.md` §4.1).
- Distinguishes `STATE_CHANGE` (world changed; both states historically true at their times)
  from `CORRECTION_RETRACTION` (prior claim misstated/falsified; retracted for `as_of >= src.known_at`
  while preserved non-destructively for pre-correction `as_of` replay).
- Exposes `purge_epistemic_tables_in_tx()` for zero-residual cascade purge inside `purge_truespan_store()`.
"""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Collection, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from mr_mem.memory.semantic_contracts import EpistemicStatus, TemporalScope

from ._utils import parse_epoch, utc_now_iso
from .engine import TrueSpanStore
from .storage_sqlite import open_wal_sqlite, sqlite_write_tx

VALID_EPISTEMIC_STATUSES: tuple[str, ...] = tuple(s.value for s in EpistemicStatus)
VALID_TEMPORAL_SCOPES: tuple[str, ...] = tuple(s.value for s in TemporalScope)


class TerminatorSide(StrEnum):
    """Dynamic terminator side computed at `now` (`LCE_FROZEN.md` §3, memory-side ONLY)."""

    DAY = "day"  # Bright side (`Thread`): still open / in progress / mutable
    PAST = "past"  # Dark side (`Path A`): happened, deadline passed, or settled


class EvolutionKind(StrEnum):
    """Orthogonal dual-axis semantics on `updates` edges (`src_id -> dst_id`)."""

    STATE_CHANGE = "state_change"  # World/decision changed; prior state stayed true at its time
    CORRECTION_RETRACTION = "correction_retraction"  # Prior claim misstated/falsified; retracted
    UNSPECIFIED = "unspecified"  # Legacy/ambiguous update; conservatively non-retracting


VALID_EVOLUTION_KINDS: tuple[str, ...] = tuple(k.value for k in EvolutionKind)
VALID_EPISTEMIC_ORIGINS: tuple[str, ...] = (
    "explicit",
    "inline_proposal",
    "compiler",
    "classifier",
    "backfill",
)

_OPEN_TARGET_STATUSES: frozenset[EpistemicStatus] = frozenset(
    {
        EpistemicStatus.ASSERTED,
        EpistemicStatus.PLANNED,
        EpistemicStatus.UNCERTAIN,
    }
)

_EXPLICIT_ORIGINS: frozenset[str] = frozenset({"explicit", "inline_proposal", "compiler"})


def parse_epistemic_status(raw: str | EpistemicStatus | None) -> EpistemicStatus | None:
    if raw is None:
        return None
    if isinstance(raw, EpistemicStatus):
        return raw
    norm = str(raw).strip().lower()
    if not norm:
        return None
    aliases = {
        "fact": EpistemicStatus.ASSERTED,
        "assertion": EpistemicStatus.ASSERTED,
        "plan": EpistemicStatus.PLANNED,
        "intent": EpistemicStatus.PLANNED,
        "proposed": EpistemicStatus.PLANNED,
        "hypothesis": EpistemicStatus.HYPOTHETICAL,
        "quote": EpistemicStatus.REPORTED,
        "quoted": EpistemicStatus.REPORTED,
        "pasted": EpistemicStatus.REPORTED,
    }
    if norm in aliases:
        return aliases[norm]
    try:
        return EpistemicStatus(norm)
    except ValueError as exc:
        raise ValueError(
            f"Unsupported epistemic_status {raw!r}; expected one of {VALID_EPISTEMIC_STATUSES}"
        ) from exc


def parse_temporal_scope(raw: str | TemporalScope | None) -> TemporalScope | None:
    if raw is None:
        return None
    if isinstance(raw, TemporalScope):
        return raw
    norm = str(raw).strip().lower()
    if not norm:
        return None
    aliases = {
        "present": TemporalScope.CURRENT,
        "ongoing": TemporalScope.CURRENT,
        "standing": TemporalScope.ATEMPORAL,
        "timeless": TemporalScope.ATEMPORAL,
    }
    if norm in aliases:
        return aliases[norm]
    try:
        return TemporalScope(norm)
    except ValueError as exc:
        raise ValueError(
            f"Unsupported temporal_scope {raw!r}; expected one of {VALID_TEMPORAL_SCOPES}"
        ) from exc


def parse_evolution_kind(raw: str | EvolutionKind | None) -> EvolutionKind | None:
    if raw is None:
        return None
    if isinstance(raw, EvolutionKind):
        return raw
    norm = str(raw).strip().lower()
    if not norm:
        return None
    aliases = {
        "state": EvolutionKind.STATE_CHANGE,
        "transition": EvolutionKind.STATE_CHANGE,
        "supersede": EvolutionKind.STATE_CHANGE,
        "world_change": EvolutionKind.STATE_CHANGE,
        "correction": EvolutionKind.CORRECTION_RETRACTION,
        "retraction": EvolutionKind.CORRECTION_RETRACTION,
        "retract": EvolutionKind.CORRECTION_RETRACTION,
        "corrects": EvolutionKind.CORRECTION_RETRACTION,
        "falsification": EvolutionKind.CORRECTION_RETRACTION,
    }
    if norm in aliases:
        return aliases[norm]
    try:
        return EvolutionKind(norm)
    except ValueError as exc:
        raise ValueError(
            f"Unsupported evolution_kind {raw!r}; expected one of {VALID_EVOLUTION_KINDS}"
        ) from exc


def _epoch_of(ts: str | datetime | None) -> float | None:
    if ts is None:
        return None
    if isinstance(ts, datetime):
        return ts.timestamp()
    return parse_epoch(ts)


@dataclass(frozen=True, slots=True)
class SBEpistemicRecord:
    """Memory-side epistemic profile for one canonical TrueSpan SB."""

    global_id: str
    epistemic_status: EpistemicStatus
    temporal_scope: TemporalScope
    said_happened: bool
    stated_deadline_iso: str | None = None
    source_origin: str = "classifier"
    known_at: str = ""
    updated_at: str = ""

    def __post_init__(self) -> None:
        if not self.global_id.strip():
            raise ValueError("global_id must be nonempty")
        if self.source_origin not in VALID_EPISTEMIC_ORIGINS:
            raise ValueError(f"Unsupported source_origin: {self.source_origin!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "global_id": self.global_id,
            "epistemic_status": self.epistemic_status.value,
            "temporal_scope": self.temporal_scope.value,
            "said_happened": bool(self.said_happened),
            "stated_deadline_iso": self.stated_deadline_iso,
            "source_origin": self.source_origin,
            "known_at": self.known_at,
            "updated_at": self.updated_at,
        }


@dataclass(frozen=True, slots=True)
class SettleRecord:
    """Memory-side settlement edge: `settler_sb_id` settled open `target_sb_id` at `settled_at`."""

    target_sb_id: str
    settler_sb_id: str
    settled_at: str
    origin: str = "classifier"
    outcome: str = "executed"  # "executed" | "cancelled_or_negated"

    def __post_init__(self) -> None:
        if not self.target_sb_id.strip() or not self.settler_sb_id.strip():
            raise ValueError("target_sb_id and settler_sb_id must be nonempty")
        if self.target_sb_id == self.settler_sb_id:
            raise ValueError("SB cannot settle itself")
        if self.origin not in VALID_EPISTEMIC_ORIGINS:
            raise ValueError(f"Unsupported settle origin: {self.origin!r}")
        if self.outcome not in ("executed", "cancelled_or_negated"):
            raise ValueError(f"Unsupported settle outcome: {self.outcome!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_sb_id": self.target_sb_id, "settler_sb_id": self.settler_sb_id,
            "settled_at": self.settled_at, "origin": self.origin, "outcome": self.outcome,
        }


@dataclass(frozen=True, slots=True)
class EvolutionEdgeRecord:
    """Orthogonal dual-axis semantics attached to a canonical `updates` edge (`src_id -> dst_id`)."""

    src_id: str
    dst_id: str
    evolution_kind: EvolutionKind
    rationale: str = ""
    origin: str = "classifier"
    known_at: str = ""

    def __post_init__(self) -> None:
        if not self.src_id.strip() or not self.dst_id.strip():
            raise ValueError("src_id and dst_id must be nonempty")
        if self.src_id == self.dst_id:
            raise ValueError("evolution edge cannot be a self-loop")
        if self.origin not in VALID_EPISTEMIC_ORIGINS:
            raise ValueError(f"Unsupported evolution origin: {self.origin!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "src_id": self.src_id,
            "dst_id": self.dst_id,
            "evolution_kind": self.evolution_kind.value,
            "rationale": self.rationale,
            "origin": self.origin,
            "known_at": self.known_at,
        }


@dataclass(frozen=True, slots=True)
class PathBEvidenceVerdict:
    """Memory-side evidence eligibility decision for Path B sleep/cognition consumers."""

    global_id: str
    side: TerminatorSide
    confirmed_happened: bool
    epistemic_status: EpistemicStatus
    temporal_scope: TemporalScope
    retracted_by_correction: bool
    retracted_by_ids: tuple[str, ...]
    settled_by_ids: tuple[str, ...]
    eligible_as_executed_fact: bool
    eligible_as_open_target: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "global_id": self.global_id,
            "side": self.side.value,
            "confirmed_happened": self.confirmed_happened,
            "epistemic_status": self.epistemic_status.value,
            "temporal_scope": self.temporal_scope.value,
            "retracted_by_correction": self.retracted_by_correction,
            "retracted_by_ids": list(self.retracted_by_ids),
            "settled_by_ids": list(self.settled_by_ids),
            "eligible_as_executed_fact": self.eligible_as_executed_fact,
            "eligible_as_open_target": self.eligible_as_open_target,
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class StretchEpistemicVerdict:
    """Aggregated memory-side epistemic & terminator verdict for a process stretch."""

    stretch_id: str
    side: TerminatorSide
    member_count: int
    confirmed_fact_count: int
    open_day_count: int
    retracted_count: int
    non_factual_count: int
    eligible_as_executed_precedent: bool
    eligible_as_open_target: bool
    retracted_member_ids: tuple[str, ...]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "stretch_id": self.stretch_id,
            "side": self.side.value,
            "member_count": self.member_count,
            "confirmed_fact_count": self.confirmed_fact_count,
            "open_day_count": self.open_day_count,
            "retracted_count": self.retracted_count,
            "non_factual_count": self.non_factual_count,
            "eligible_as_executed_precedent": self.eligible_as_executed_precedent,
            "eligible_as_open_target": self.eligible_as_open_target,
            "retracted_member_ids": list(self.retracted_member_ids),
            "reason": self.reason,
        }


def _sb_is_live_in_store(sb_id: str, store: TrueSpanStore | None) -> bool:
    if store is None:
        return True
    blk = store.block_by_id.get(sb_id)
    if blk is None or blk.lifecycle != "active" or blk.forgets:
        return False
    if blk.spans and all(sid in store.sealed_span_ids for sid in blk.spans):
        return False
    return True


def purge_epistemic_tables_in_tx(
    conn: sqlite3.Connection,
    *,
    purged_sb_ids: Collection[str],
    trimmed_sb_ids: Collection[str] = (),
    clear_all: bool = False,
) -> dict[str, int]:
    """Cascade-delete epistemic, settle, and evolution rows inside `purge_truespan_store()` TX."""
    stats = {
        "purged_epistemic_states": 0,
        "purged_epistemic_settles": 0,
        "purged_evolution_edges": 0,
    }
    tables = {
        str(r[0])
        for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table';").fetchall()
    }
    has_state = "sb_epistemic_state" in tables
    has_settles = "sb_terminator_settles" in tables
    has_evo = "sb_evolution_edges" in tables
    if not (has_state or has_settles or has_evo):
        return stats

    if clear_all:
        if has_state:
            stats["purged_epistemic_states"] = conn.execute(
                "DELETE FROM sb_epistemic_state;"
            ).rowcount
        if has_settles:
            stats["purged_epistemic_settles"] = conn.execute(
                "DELETE FROM sb_terminator_settles;"
            ).rowcount
        if has_evo:
            stats["purged_evolution_edges"] = conn.execute(
                "DELETE FROM sb_evolution_edges;"
            ).rowcount
        return stats

    dead = sorted({str(x) for x in purged_sb_ids if str(x).strip()})
    trimmed = sorted({str(x) for x in trimmed_sb_ids if str(x).strip()})
    if dead:
        for idx in range(0, len(dead), 400):
            chunk = dead[idx : idx + 400]
            qm = ",".join("?" for _ in chunk)
            if has_state:
                stats["purged_epistemic_states"] += conn.execute(
                    f"DELETE FROM sb_epistemic_state WHERE global_id IN ({qm});",
                    chunk,
                ).rowcount
            if has_settles:
                stats["purged_epistemic_settles"] += conn.execute(
                    f"DELETE FROM sb_terminator_settles "
                    f"WHERE target_sb_id IN ({qm}) OR settler_sb_id IN ({qm});",
                    [*chunk, *chunk],
                ).rowcount
            if has_evo:
                stats["purged_evolution_edges"] += conn.execute(
                    f"DELETE FROM sb_evolution_edges "
                    f"WHERE src_id IN ({qm}) OR dst_id IN ({qm});",
                    [*chunk, *chunk],
                ).rowcount
    # Trimmed multi-source SBs drop classifier cache so next backfill re-evaluates surviving text
    if trimmed and has_state:
        for idx in range(0, len(trimmed), 400):
            chunk = trimmed[idx : idx + 400]
            qm = ",".join("?" for _ in chunk)
            stats["purged_epistemic_states"] += conn.execute(
                f"DELETE FROM sb_epistemic_state WHERE global_id IN ({qm});",
                chunk,
            ).rowcount
    return stats


class SQLiteEpistemicStore:
    """WAL SQLite sidecar store for memory-side epistemic state, terminator settles & evolution."""

    DDL_STATEMENTS: tuple[str, ...] = (
        """
        CREATE TABLE IF NOT EXISTS sb_epistemic_state (
            global_id           TEXT PRIMARY KEY,
            epistemic_status    TEXT NOT NULL
                                CHECK (epistemic_status IN (
                                    'asserted','uncertain','hypothetical',
                                    'counterfactual','planned','reported','unknown'
                                )),
            temporal_scope      TEXT NOT NULL
                                CHECK (temporal_scope IN (
                                    'past','current','future','atemporal','unknown'
                                )),
            said_happened       INTEGER NOT NULL CHECK (said_happened IN (0, 1)),
            stated_deadline_iso TEXT,
            source_origin       TEXT NOT NULL DEFAULT 'classifier'
                                CHECK (source_origin IN (
                                    'explicit','inline_proposal','compiler','classifier','backfill'
                                )),
            known_at            TEXT NOT NULL DEFAULT '',
            updated_at          TEXT NOT NULL
        );
        """,
        "CREATE INDEX IF NOT EXISTS idx_sb_epistemic_status ON sb_epistemic_state(epistemic_status, said_happened);",
        """
        CREATE TABLE IF NOT EXISTS sb_terminator_settles (
            target_sb_id  TEXT NOT NULL,
            settler_sb_id TEXT NOT NULL,
            settled_at    TEXT NOT NULL,
            origin        TEXT NOT NULL DEFAULT 'classifier'
                          CHECK (origin IN (
                              'explicit','inline_proposal','compiler','classifier','backfill'
                          )),
            outcome       TEXT NOT NULL DEFAULT 'executed'
                          CHECK (outcome IN ('executed','cancelled_or_negated')),
            PRIMARY KEY (target_sb_id, settler_sb_id)
        );
        """,
        "CREATE INDEX IF NOT EXISTS idx_sb_settles_target ON sb_terminator_settles(target_sb_id, settled_at);",
        "CREATE INDEX IF NOT EXISTS idx_sb_settles_settler ON sb_terminator_settles(settler_sb_id);",
        """
        CREATE TABLE IF NOT EXISTS sb_evolution_edges (
            src_id          TEXT NOT NULL,
            dst_id          TEXT NOT NULL,
            evolution_kind  TEXT NOT NULL
                            CHECK (evolution_kind IN (
                                'state_change','correction_retraction','unspecified'
                            )),
            rationale       TEXT NOT NULL DEFAULT '',
            origin          TEXT NOT NULL DEFAULT 'classifier'
                            CHECK (origin IN (
                                'explicit','inline_proposal','compiler','classifier','backfill'
                            )),
            known_at        TEXT NOT NULL DEFAULT '',
            PRIMARY KEY (src_id, dst_id)
        );
        """,
        "CREATE INDEX IF NOT EXISTS idx_sb_evo_dst ON sb_evolution_edges(dst_id, evolution_kind, known_at);",
        "CREATE INDEX IF NOT EXISTS idx_sb_evo_src ON sb_evolution_edges(src_id, evolution_kind);",
    )

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.init_schema()

    def _connect(self) -> sqlite3.Connection:
        return open_wal_sqlite(self.db_path, secure_delete=True)

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        with sqlite_write_tx(self._connect, self._lock) as conn:
            yield conn

    def init_schema(self) -> None:
        with self._tx() as conn:
            for ddl in self.DDL_STATEMENTS:
                conn.execute(ddl)
            cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(sb_terminator_settles);").fetchall()}
            if "outcome" not in cols:
                conn.execute("ALTER TABLE sb_terminator_settles ADD COLUMN outcome TEXT NOT NULL DEFAULT 'executed';")

    @staticmethod
    def _row_to_epistemic(row: sqlite3.Row) -> SBEpistemicRecord:
        return SBEpistemicRecord(
            global_id=str(row["global_id"]),
            epistemic_status=EpistemicStatus(str(row["epistemic_status"])),
            temporal_scope=TemporalScope(str(row["temporal_scope"])),
            said_happened=bool(int(row["said_happened"])),
            stated_deadline_iso=(
                str(row["stated_deadline_iso"]) if row["stated_deadline_iso"] else None
            ),
            source_origin=str(row["source_origin"]),
            known_at=str(row["known_at"] or ""),
            updated_at=str(row["updated_at"] or ""),
        )

    @staticmethod
    def _row_to_evolution(row: sqlite3.Row) -> EvolutionEdgeRecord:
        return EvolutionEdgeRecord(
            src_id=str(row["src_id"]),
            dst_id=str(row["dst_id"]),
            evolution_kind=EvolutionKind(str(row["evolution_kind"])),
            rationale=str(row["rationale"] or ""),
            origin=str(row["origin"]),
            known_at=str(row["known_at"] or ""),
        )

    def upsert_epistemic(
        self,
        records: Sequence[SBEpistemicRecord],
        *,
        preserve_explicit: bool = True,
    ) -> int:
        if not records:
            return 0
        now_iso = utc_now_iso()
        written = 0
        with self._tx() as conn:
            for rec in records:
                if preserve_explicit and rec.source_origin not in _EXPLICIT_ORIGINS:
                    existing = conn.execute(
                        "SELECT source_origin FROM sb_epistemic_state WHERE global_id = ?;",
                        (rec.global_id,),
                    ).fetchone()
                    if existing is not None and str(existing["source_origin"]) in _EXPLICIT_ORIGINS:
                        continue
                conn.execute(
                    "INSERT INTO sb_epistemic_state("
                    "global_id, epistemic_status, temporal_scope, said_happened, "
                    "stated_deadline_iso, source_origin, known_at, updated_at"
                    ") VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
                    "ON CONFLICT(global_id) DO UPDATE SET "
                    "epistemic_status=excluded.epistemic_status, "
                    "temporal_scope=excluded.temporal_scope, "
                    "said_happened=excluded.said_happened, "
                    "stated_deadline_iso=excluded.stated_deadline_iso, "
                    "source_origin=excluded.source_origin, "
                    "known_at=excluded.known_at, "
                    "updated_at=excluded.updated_at;",
                    (
                        rec.global_id,
                        rec.epistemic_status.value,
                        rec.temporal_scope.value,
                        1 if rec.said_happened else 0,
                        rec.stated_deadline_iso,
                        rec.source_origin,
                        rec.known_at,
                        rec.updated_at or now_iso,
                    ),
                )
                written += 1
        return written

    def record_settles(self, records: Sequence[SettleRecord]) -> int:
        if not records:
            return 0
        written = 0
        with self._tx() as conn:
            for rec in records:
                cur = conn.execute(
                    "INSERT INTO sb_terminator_settles(target_sb_id, settler_sb_id, settled_at, origin, outcome) "
                    "VALUES (?, ?, ?, ?, ?) "
                    "ON CONFLICT(target_sb_id, settler_sb_id) DO UPDATE SET "
                    "settled_at=excluded.settled_at, origin=excluded.origin, outcome=excluded.outcome;",
                    (rec.target_sb_id, rec.settler_sb_id, rec.settled_at, rec.origin, rec.outcome),
                )
                written += int(cur.rowcount > 0)
        return written

    def upsert_evolution_edges(
        self,
        records: Sequence[EvolutionEdgeRecord],
        *,
        preserve_explicit: bool = True,
    ) -> int:
        if not records:
            return 0
        written = 0
        with self._tx() as conn:
            for rec in records:
                if preserve_explicit and rec.origin not in _EXPLICIT_ORIGINS:
                    existing = conn.execute(
                        "SELECT origin FROM sb_evolution_edges WHERE src_id = ? AND dst_id = ?;",
                        (rec.src_id, rec.dst_id),
                    ).fetchone()
                    if existing is not None and str(existing["origin"]) in _EXPLICIT_ORIGINS:
                        continue
                conn.execute(
                    "INSERT INTO sb_evolution_edges("
                    "src_id, dst_id, evolution_kind, rationale, origin, known_at"
                    ") VALUES (?, ?, ?, ?, ?, ?) "
                    "ON CONFLICT(src_id, dst_id) DO UPDATE SET "
                    "evolution_kind=excluded.evolution_kind, "
                    "rationale=excluded.rationale, "
                    "origin=excluded.origin, "
                    "known_at=excluded.known_at;",
                    (
                        rec.src_id,
                        rec.dst_id,
                        rec.evolution_kind.value,
                        rec.rationale[:240],
                        rec.origin,
                        rec.known_at,
                    ),
                )
                written += 1
        return written

    def get_epistemic(self, global_id: str) -> SBEpistemicRecord | None:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT * FROM sb_epistemic_state WHERE global_id = ?;",
                (global_id,),
            ).fetchone()
            return self._row_to_epistemic(row) if row is not None else None
        finally:
            conn.close()

    def load_all_epistemic(self, *, as_of: str | None = None) -> dict[str, SBEpistemicRecord]:
        cutoff = _epoch_of(as_of)
        conn = self._connect()
        try:
            rows = conn.execute("SELECT * FROM sb_epistemic_state;").fetchall()
        finally:
            conn.close()
        out: dict[str, SBEpistemicRecord] = {}
        for row in rows:
            rec = self._row_to_epistemic(row)
            if cutoff is not None and rec.known_at:
                rec_ep = _epoch_of(rec.known_at)
                if rec_ep is not None and rec_ep > cutoff + 1e-6:
                    continue
            out[rec.global_id] = rec
        return out

    def _settled_entries(
        self, global_id: str, *, now: str | datetime | None = None, store: TrueSpanStore | None = None
    ) -> list[tuple[str, str]]:
        now_ep = _epoch_of(now)
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT settler_sb_id, settled_at, outcome FROM sb_terminator_settles "
                "WHERE target_sb_id = ? ORDER BY settled_at ASC, settler_sb_id ASC;",
                (global_id,),
            ).fetchall()
        finally:
            conn.close()
        out: list[tuple[str, str]] = []
        seen: set[str] = set()
        for row in rows:
            sid = str(row["settler_sb_id"])
            if sid in seen or not _sb_is_live_in_store(sid, store):
                continue
            if now_ep is not None:
                s_ep = _epoch_of(str(row["settled_at"] or ""))
                if s_ep is not None and s_ep > now_ep + 1e-6:
                    continue
            seen.add(sid)
            out.append((sid, str(row["outcome"] or "executed")))
        return out

    def settled_by(
        self, global_id: str, *, now: str | datetime | None = None, store: TrueSpanStore | None = None
    ) -> tuple[str, ...]:
        return tuple(sid for sid, _ in self._settled_entries(global_id, now=now, store=store))

    def terminator_side(
        self, global_id: str, *, now: str | datetime, tz_minutes: int = 0, store: TrueSpanStore | None = None
    ) -> TerminatorSide | None:
        """Compute bright (`DAY` = Thread) vs dark (`PAST` = Path A) dynamically at `now`."""
        del tz_minutes  # Deadlines are normalized to canonical UTC on parse
        rec = self.get_epistemic(global_id)
        if rec is None:
            return None
        if rec.said_happened:
            return TerminatorSide.PAST
        now_ep = _epoch_of(now)
        if now_ep is not None and rec.stated_deadline_iso:
            dl_ep = _epoch_of(rec.stated_deadline_iso)
            if dl_ep is not None and dl_ep <= now_ep + 1e-6:
                return TerminatorSide.PAST
        if self._settled_entries(global_id, now=now, store=store):
            return TerminatorSide.PAST
        return TerminatorSide.DAY

    def is_confirmed_happened(
        self, global_id: str, *, now: str | datetime, store: TrueSpanStore | None = None
    ) -> bool | None:
        """True ONLY when said as happened or settled as executed; cancelled/expired != happened."""
        rec = self.get_epistemic(global_id)
        if rec is None:
            return None
        if rec.said_happened:
            return True
        return any(out == "executed" for _, out in self._settled_entries(global_id, now=now, store=store))

    def evolution_edges_for(
        self,
        global_id: str,
        *,
        as_of: str | None = None,
    ) -> tuple[tuple[EvolutionEdgeRecord, ...], tuple[EvolutionEdgeRecord, ...]]:
        """Return `(outgoing_from_global_id, incoming_to_global_id)` filtered by `as_of`."""
        cutoff = _epoch_of(as_of)
        conn = self._connect()
        try:
            out_rows = conn.execute(
                "SELECT * FROM sb_evolution_edges WHERE src_id = ? ORDER BY dst_id ASC;",
                (global_id,),
            ).fetchall()
            in_rows = conn.execute(
                "SELECT * FROM sb_evolution_edges WHERE dst_id = ? ORDER BY src_id ASC;",
                (global_id,),
            ).fetchall()
        finally:
            conn.close()

        def _filter(rows: Sequence[sqlite3.Row]) -> tuple[EvolutionEdgeRecord, ...]:
            items: list[EvolutionEdgeRecord] = []
            for r in rows:
                edge = self._row_to_evolution(r)
                if cutoff is not None and edge.known_at:
                    e_ep = _epoch_of(edge.known_at)
                    if e_ep is not None and e_ep > cutoff + 1e-6:
                        continue
                items.append(edge)
            return tuple(items)

        return _filter(out_rows), _filter(in_rows)

    def load_all_evolution_edges(self, *, as_of: str | None = None) -> list[EvolutionEdgeRecord]:
        cutoff = _epoch_of(as_of)
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT * FROM sb_evolution_edges ORDER BY known_at ASC, src_id ASC, dst_id ASC;"
            ).fetchall()
        finally:
            conn.close()
        out: list[EvolutionEdgeRecord] = []
        for r in rows:
            edge = self._row_to_evolution(r)
            if cutoff is not None and edge.known_at:
                e_ep = _epoch_of(edge.known_at)
                if e_ep is not None and e_ep > cutoff + 1e-6:
                    continue
            out.append(edge)
        return out

    def is_retracted_by_correction(
        self,
        global_id: str,
        *,
        as_of: str | None = None,
        store: TrueSpanStore | None = None,
    ) -> tuple[bool, tuple[str, ...]]:
        """True iff an active `CORRECTION_RETRACTION` edge targeting `global_id` is visible at `as_of`."""
        _, incoming = self.evolution_edges_for(global_id, as_of=as_of)
        retractors: list[str] = []
        for edge in incoming:
            if edge.evolution_kind is not EvolutionKind.CORRECTION_RETRACTION:
                continue
            if not _sb_is_live_in_store(edge.src_id, store):
                continue
            if edge.src_id not in retractors:
                retractors.append(edge.src_id)
        return (bool(retractors), tuple(retractors))

    def evaluate_sb(
        self,
        global_id: str,
        *,
        now: str | datetime | None = None,
        as_of: str | None = None,
        tz_minutes: int = 0,
        store: TrueSpanStore | None = None,
    ) -> PathBEvidenceVerdict | None:
        """Evaluate full memory-side Path B eligibility for one SB at `(now, as_of)`."""
        rec = self.get_epistemic(global_id)
        if rec is None:
            return None
        as_of_ep = _epoch_of(as_of)
        if as_of_ep is not None and rec.known_at:
            rec_ep = _epoch_of(rec.known_at)
            if rec_ep is not None and rec_ep > as_of_ep + 1e-6:
                return None
        del tz_minutes  # Deadlines are normalized to canonical UTC on parse
        eff_now = now if now is not None else (as_of or utc_now_iso())
        settle_cutoff = as_of if as_of is not None else eff_now
        retracted, retractor_ids = self.is_retracted_by_correction(
            global_id, as_of=as_of, store=store
        )
        settle_entries = self._settled_entries(global_id, now=settle_cutoff, store=store)
        settlers = tuple(sid for sid, _ in settle_entries)
        executed_settled = any(out == "executed" for _, out in settle_entries)
        now_ep = _epoch_of(eff_now)
        deadline_passed = False
        if not rec.said_happened and now_ep is not None and rec.stated_deadline_iso:
            dl_ep = _epoch_of(rec.stated_deadline_iso)
            if dl_ep is not None and dl_ep <= now_ep + 1e-6:
                deadline_passed = True

        confirmed = bool(rec.said_happened or executed_settled)
        side = TerminatorSide.PAST if (rec.said_happened or settlers or deadline_passed) else TerminatorSide.DAY
        eligible_fact = (
            not retracted
            and rec.epistemic_status is EpistemicStatus.ASSERTED
            and confirmed
        )
        eligible_open = (
            not retracted
            and side is TerminatorSide.DAY
            and rec.epistemic_status in _OPEN_TARGET_STATUSES
        )
        if retracted:
            reason = f"retracted_by_correction:{','.join(retractor_ids)}"
        elif eligible_fact:
            reason = "confirmed_asserted_fact"
        elif eligible_open:
            reason = f"bright_thread:{rec.epistemic_status.value}"
        elif deadline_passed and not confirmed:
            reason = f"deadline_passed_unconfirmed:{rec.epistemic_status.value}"
        else:
            reason = f"non_factual:{rec.epistemic_status.value}"

        return PathBEvidenceVerdict(
            global_id=global_id,
            side=side,
            confirmed_happened=confirmed,
            epistemic_status=rec.epistemic_status,
            temporal_scope=rec.temporal_scope,
            retracted_by_correction=retracted,
            retracted_by_ids=retractor_ids,
            settled_by_ids=settlers,
            eligible_as_executed_fact=eligible_fact,
            eligible_as_open_target=eligible_open,
            reason=reason,
        )


__all__ = [
    "EpistemicStatus",
    "EvolutionEdgeRecord",
    "EvolutionKind",
    "PathBEvidenceVerdict",
    "SBEpistemicRecord",
    "SQLiteEpistemicStore",
    "SettleRecord",
    "StretchEpistemicVerdict",
    "TemporalScope",
    "TerminatorSide",
    "VALID_EPISTEMIC_ORIGINS",
    "VALID_EPISTEMIC_STATUSES",
    "VALID_EVOLUTION_KINDS",
    "VALID_TEMPORAL_SCOPES",
    "parse_epistemic_status",
    "parse_evolution_kind",
    "parse_temporal_scope",
    "purge_epistemic_tables_in_tx",
]
