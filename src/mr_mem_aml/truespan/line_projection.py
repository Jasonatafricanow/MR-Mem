"""Late-Arrival Backfill Edge Splicing & Bounded k-Hop Local Line Projection (Path B Slice 2).

Implements Puzzle 3b without mutating any v4.1.1 canonical truth table (`storage_sqlite.py`):
1. `SQLiteLineSpliceStore`: knowledge-time revisioned causal edge table (`line_edge_revisions`)
   living in the same tenant WAL SQLite file (`secure_delete=ON`). Retiring `P -> C` at
   `retired_at = mid.known_at` and splicing `P -> mid -> C` preserves 100% deterministic
   bitemporal `as_of` replay (before `mid.known_at` -> `P -> C`; at/after -> `P -> mid -> C`,
   zero cycles, zero causal inversions, zero history rewrites).
2. `build_effective_causal_graph()`: merges canonical `after` + `updates` edges with active
   splice revisions and retirements at any `as_of` cutoff.
3. `CallableLineProjector`: bounded k-hop local neighborhood projector for 1-2 year super-long
   lines (`LCE_DESIGN.md` §5.3), capping projected nodes strictly to `max_nodes` with explicit
   omission telemetry and zero terminator leakage (`LCE_FROZEN.md` §4.1).
"""

from __future__ import annotations

import hashlib
import sqlite3
import threading
from collections import defaultdict, deque
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ._utils import parse_epoch, sb_num_sort_key, utc_now_iso
from .engine import StoredSB, TrueSpanStore, tokenize_mixed
from .epistemic_store import EvolutionKind, SQLiteEpistemicStore, purge_epistemic_tables_in_tx
from .storage_sqlite import open_wal_sqlite, sqlite_write_tx

VALID_SPLICE_EDGE_KINDS: tuple[str, ...] = ("after", "updates", "splice")
VALID_SPLICE_ORIGINS: tuple[str, ...] = ("splice", "canonical_sync", "explicit")


def _rev_digest(*parts: str) -> str:
    return "lrev_" + hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:24]


def _sb_occurred_epoch(blk: StoredSB) -> float | None:
    return parse_epoch(blk.occurred_at_hint or blk.timestamp)


def _sb_known_epoch(blk: StoredSB) -> float | None:
    return parse_epoch(blk.timestamp)


def _sb_is_visible(
    blk: StoredSB,
    store: TrueSpanStore,
    *,
    as_of_ep: float | None = None,
    allowed_sb_ids: AbstractSet[str] | None = None,
) -> bool:
    if blk.lifecycle != "active" or blk.forgets:
        return False
    if allowed_sb_ids is not None and blk.global_id not in allowed_sb_ids:
        return False
    if blk.spans and all(sid in store.sealed_span_ids for sid in blk.spans):
        return False
    if as_of_ep is not None and blk.timestamp:
        k_ep = parse_epoch(blk.timestamp)
        if k_ep is not None and k_ep > as_of_ep + 1e-6:
            return False
    return True


def _token_jaccard(text_a: str, text_b: str) -> float:
    ta = {t for t in tokenize_mixed(text_a) if len(t) >= 2 and not t.startswith("~")}
    tb = {t for t in tokenize_mixed(text_b) if len(t) >= 2 and not t.startswith("~")}
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / max(1, len(ta | tb))


@dataclass(frozen=True, slots=True)
class LineEdgeRevision:
    """One bitemporal edge revision (`known_at` -> optional `retired_at`) on the causal DAG."""

    edge_rev_id: str
    parent_sb_id: str
    child_sb_id: str
    edge_kind: str
    known_at: str
    retired_at: str | None = None
    spliced_by_sb_id: str | None = None
    origin: str = "splice"

    def to_dict(self) -> dict[str, Any]:
        return {
            "edge_rev_id": self.edge_rev_id,
            "parent_sb_id": self.parent_sb_id,
            "child_sb_id": self.child_sb_id,
            "edge_kind": self.edge_kind,
            "known_at": self.known_at,
            "retired_at": self.retired_at,
            "spliced_by_sb_id": self.spliced_by_sb_id,
            "origin": self.origin,
        }


@dataclass(frozen=True, slots=True)
class SpliceResult:
    """Outcome of splicing late-arriving `mid_sb_id` into an existing `parent_sb_id -> child_sb_id`."""

    spliced: bool
    parent_sb_id: str
    mid_sb_id: str
    child_sb_id: str
    known_at: str
    retired_direct_edge: bool
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "spliced": self.spliced,
            "parent_sb_id": self.parent_sb_id,
            "mid_sb_id": self.mid_sb_id,
            "child_sb_id": self.child_sb_id,
            "known_at": self.known_at,
            "retired_direct_edge": self.retired_direct_edge,
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class ProjectedEdge:
    """One directed causal/evolution edge inside a bounded k-hop local projection."""

    parent_sb_id: str
    child_sb_id: str
    edge_kind: str  # "after" | "updates" | "splice"
    evolution_kind: str = ""  # "" | "state_change" | "correction_retraction" | "unspecified"

    def to_dict(self) -> dict[str, str]:
        out = {
            "parent_sb_id": self.parent_sb_id,
            "child_sb_id": self.child_sb_id,
            "edge_kind": self.edge_kind,
        }
        if self.evolution_kind:
            out["evolution_kind"] = self.evolution_kind
        return out


@dataclass(frozen=True, slots=True)
class EffectiveCausalGraph:
    """Bitemporal effective causal DAG at `as_of` merging canonical + revisioned splice edges."""

    as_of: str | None
    visible_ids: frozenset[str]
    parents: Mapping[str, tuple[str, ...]]
    children: Mapping[str, tuple[str, ...]]
    edge_kinds: Mapping[tuple[str, str], str]
    evolution_kinds: Mapping[tuple[str, str], EvolutionKind]

    def directed_edges(self) -> list[tuple[str, str, str]]:
        return [
            (p, c, self.edge_kinds[(p, c)])
            for p, c in sorted(self.edge_kinds.keys(), key=lambda x: (sb_num_sort_key(x[0]), sb_num_sort_key(x[1])))
        ]


@dataclass(frozen=True, slots=True)
class LocalLineProjection:
    """Bounded k-hop local projection around query-hit seeds (never dumps entire multi-year line)."""

    seed_sb_ids: tuple[str, ...]
    node_ids: tuple[str, ...]
    hop_distances: Mapping[str, int]
    edges: tuple[ProjectedEdge, ...]
    omitted_ancestor_count: int
    omitted_descendant_count: int
    truncated: bool
    as_of: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed_sb_ids": list(self.seed_sb_ids),
            "node_ids": list(self.node_ids),
            "hop_distances": dict(self.hop_distances),
            "edges": [e.to_dict() for e in self.edges],
            "omitted_ancestor_count": self.omitted_ancestor_count,
            "omitted_descendant_count": self.omitted_descendant_count,
            "truncated": self.truncated,
            "as_of": self.as_of,
        }


def purge_line_splice_tables_in_tx(
    conn: sqlite3.Connection,
    *,
    purged_sb_ids: Collection[str],
    clear_all: bool = False,
) -> dict[str, int]:
    """Cascade-delete revisioned line splice edges referencing purged SBs inside `purge()` TX."""
    stats = {"purged_line_edge_revisions": 0}
    has_tbl = (
        conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='line_edge_revisions';"
        ).fetchone()
        is not None
    )
    if not has_tbl:
        return stats
    if clear_all:
        stats["purged_line_edge_revisions"] = conn.execute(
            "DELETE FROM line_edge_revisions;"
        ).rowcount
        return stats
    dead = sorted({str(x) for x in purged_sb_ids if str(x).strip()})
    for idx in range(0, len(dead), 400):
        chunk = dead[idx : idx + 400]
        qm = ",".join("?" for _ in chunk)
        stats["purged_line_edge_revisions"] += conn.execute(
            f"DELETE FROM line_edge_revisions "
            f"WHERE parent_sb_id IN ({qm}) OR child_sb_id IN ({qm}) OR spliced_by_sb_id IN ({qm});",
            [*chunk, *chunk, *chunk],
        ).rowcount
    return stats


def purge_pathb_sidecar_tables_in_tx(
    conn: sqlite3.Connection,
    *,
    purged_sb_ids: Collection[str],
    trimmed_sb_ids: Collection[str] = (),
    purged_span_ids: Collection[str] = (),
    clear_all: bool = False,
) -> dict[str, int]:
    """Atomic cascade purge across ALL Path B sidecar tables inside `purge_truespan_store()` TX."""
    stats = purge_epistemic_tables_in_tx(
        conn, purged_sb_ids=purged_sb_ids, trimmed_sb_ids=trimmed_sb_ids, clear_all=clear_all
    )
    stats.update(
        purge_line_splice_tables_in_tx(
            conn, purged_sb_ids=purged_sb_ids, clear_all=clear_all
        )
    )
    from .memory_metabolism import purge_metabolism_tables_in_tx

    stats.update(
        purge_metabolism_tables_in_tx(
            conn, purged_sb_ids=purged_sb_ids, purged_span_ids=purged_span_ids, clear_all=clear_all
        )
    )
    has_intro = (
        conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='introspective_reflections';"
        ).fetchone()
        is not None
    )
    if has_intro:
        if clear_all:
            stats["purged_introspective_reflections"] = conn.execute(
                "DELETE FROM introspective_reflections;"
            ).rowcount
        elif purged_sb_ids or trimmed_sb_ids:
            dead_set = {str(x) for x in (*purged_sb_ids, *trimmed_sb_ids) if str(x).strip()}
            rows = conn.execute(
                "SELECT reflection_id, support_sb_ids_json FROM introspective_reflections;"
            ).fetchall()
            drop_ids: list[str] = []
            import json

            for r in rows:
                try:
                    sbs = json.loads(str(r["support_sb_ids_json"] or "[]"))
                except json.JSONDecodeError:
                    sbs = []
                if any(str(g) in dead_set for g in sbs):
                    drop_ids.append(str(r["reflection_id"]))
            removed = 0
            for idx in range(0, len(drop_ids), 400):
                chunk = drop_ids[idx : idx + 400]
                qm = ",".join("?" for _ in chunk)
                removed += conn.execute(
                    f"DELETE FROM introspective_reflections WHERE reflection_id IN ({qm});",
                    chunk,
                ).rowcount
            stats["purged_introspective_reflections"] = removed
    return stats


class SQLiteLineSpliceStore:
    """WAL SQLite store for bitemporal knowledge-time revisioned causal edge splices."""

    DDL_STATEMENTS: tuple[str, ...] = (
        """
        CREATE TABLE IF NOT EXISTS line_edge_revisions (
            edge_rev_id       TEXT PRIMARY KEY,
            parent_sb_id      TEXT NOT NULL,
            child_sb_id       TEXT NOT NULL,
            edge_kind         TEXT NOT NULL DEFAULT 'splice'
                              CHECK (edge_kind IN ('after', 'updates', 'splice')),
            known_at          TEXT NOT NULL,
            retired_at        TEXT,
            spliced_by_sb_id  TEXT,
            origin            TEXT NOT NULL DEFAULT 'splice'
                              CHECK (origin IN ('splice', 'canonical_sync', 'explicit'))
        );
        """,
        "CREATE INDEX IF NOT EXISTS idx_ler_pair_time ON line_edge_revisions(parent_sb_id, child_sb_id, known_at);",
        "CREATE INDEX IF NOT EXISTS idx_ler_retired ON line_edge_revisions(retired_at, known_at);",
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

    @staticmethod
    def _row_to_rev(row: sqlite3.Row) -> LineEdgeRevision:
        return LineEdgeRevision(
            edge_rev_id=str(row["edge_rev_id"]),
            parent_sb_id=str(row["parent_sb_id"]),
            child_sb_id=str(row["child_sb_id"]),
            edge_kind=str(row["edge_kind"]),
            known_at=str(row["known_at"]),
            retired_at=(str(row["retired_at"]) if row["retired_at"] else None),
            spliced_by_sb_id=(str(row["spliced_by_sb_id"]) if row["spliced_by_sb_id"] else None),
            origin=str(row["origin"]),
        )

    def list_revisions(self) -> list[LineEdgeRevision]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT * FROM line_edge_revisions ORDER BY known_at ASC, parent_sb_id ASC, child_sb_id ASC;"
            ).fetchall()
            return [self._row_to_rev(r) for r in rows]
        finally:
            conn.close()

    def active_and_retired_at(
        self, *, as_of: str | None = None
    ) -> tuple[list[LineEdgeRevision], set[tuple[str, str]]]:
        """Return `(active_added_revs, retired_edge_pairs)` strictly respecting `as_of`."""
        cutoff = parse_epoch(as_of)
        revs = self.list_revisions()
        active_added: list[LineEdgeRevision] = []
        retired_pairs: set[tuple[str, str]] = set()

        for r in revs:
            k_ep = parse_epoch(r.known_at)
            ret_ep = parse_epoch(r.retired_at) if r.retired_at else None
            if cutoff is not None and k_ep is not None and k_ep > cutoff + 1e-6:
                continue
            is_retired_at_cutoff = r.retired_at is not None and (
                cutoff is None or (ret_ep is not None and ret_ep <= cutoff + 1e-6)
            )
            if is_retired_at_cutoff:
                retired_pairs.add((r.parent_sb_id, r.child_sb_id))
            elif r.origin != "canonical_sync":
                active_added.append(r)
        return active_added, retired_pairs

    def record_splice(
        self,
        *,
        parent_sb_id: str,
        mid_sb_id: str,
        child_sb_id: str,
        known_at: str,
        baseline_edge_known_at: str,
        edge_kind: str = "splice",
        origin: str = "splice",
    ) -> bool:
        """Atomically retire `parent -> child` from `known_at` forward and add `parent -> mid -> child`."""
        if edge_kind not in VALID_SPLICE_EDGE_KINDS:
            raise ValueError(f"Unsupported splice edge_kind: {edge_kind!r}")
        if origin not in VALID_SPLICE_ORIGINS:
            raise ValueError(f"Unsupported splice origin: {origin!r}")
        if len({parent_sb_id, mid_sb_id, child_sb_id}) != 3:
            raise ValueError("Splice requires three distinct SB IDs")

        with self._tx() as conn:
            # Check idempotency: if (parent->mid) and (mid->child) already active from this splice
            existing_pm = conn.execute(
                "SELECT 1 FROM line_edge_revisions "
                "WHERE parent_sb_id = ? AND child_sb_id = ? AND retired_at IS NULL LIMIT 1;",
                (parent_sb_id, mid_sb_id),
            ).fetchone()
            existing_mc = conn.execute(
                "SELECT 1 FROM line_edge_revisions "
                "WHERE parent_sb_id = ? AND child_sb_id = ? AND retired_at IS NULL LIMIT 1;",
                (mid_sb_id, child_sb_id),
            ).fetchone()
            existing_ret = conn.execute(
                "SELECT 1 FROM line_edge_revisions "
                "WHERE parent_sb_id = ? AND child_sb_id = ? AND retired_at IS NOT NULL LIMIT 1;",
                (parent_sb_id, child_sb_id),
            ).fetchone()
            if existing_pm and existing_mc and existing_ret:
                return False

            # 1. Retire any active direct revision `parent -> child` from `known_at` forward
            updated = conn.execute(
                "UPDATE line_edge_revisions SET retired_at = ?, spliced_by_sb_id = ? "
                "WHERE parent_sb_id = ? AND child_sb_id = ? AND retired_at IS NULL;",
                (known_at, mid_sb_id, parent_sb_id, child_sb_id),
            ).rowcount
            if updated == 0:
                # Record a retired canonical_sync tombstone so `as_of < known_at` keeps canonical `P->C`
                # and `as_of >= known_at` suppresses the retired shortcut!
                ret_id = _rev_digest("retire", parent_sb_id, child_sb_id, known_at, mid_sb_id)
                conn.execute(
                    "INSERT OR IGNORE INTO line_edge_revisions("
                    "edge_rev_id, parent_sb_id, child_sb_id, edge_kind, known_at, retired_at, "
                    "spliced_by_sb_id, origin"
                    ") VALUES (?, ?, ?, 'after', ?, ?, ?, 'canonical_sync');",
                    (ret_id, parent_sb_id, child_sb_id, baseline_edge_known_at, known_at, mid_sb_id),
                )

            # 2. Add active revisions `parent -> mid` and `mid -> child` effective at `known_at`
            for p_id, c_id in ((parent_sb_id, mid_sb_id), (mid_sb_id, child_sb_id)):
                rev_id = _rev_digest("add", p_id, c_id, known_at, mid_sb_id)
                conn.execute(
                    "INSERT OR IGNORE INTO line_edge_revisions("
                    "edge_rev_id, parent_sb_id, child_sb_id, edge_kind, known_at, retired_at, "
                    "spliced_by_sb_id, origin"
                    ") VALUES (?, ?, ?, ?, ?, NULL, ?, ?);",
                    (rev_id, p_id, c_id, edge_kind, known_at, mid_sb_id, origin),
                )
            return True


def _is_reachable(
    children: Mapping[str, Collection[str]], start: str, target: str
) -> bool:
    seen: set[str] = set()
    stack = [start]
    while stack:
        cur = stack.pop()
        if cur == target:
            return True
        if cur in seen:
            continue
        seen.add(cur)
        stack.extend(children.get(cur, ()))
    return False


def build_effective_causal_graph(
    store: TrueSpanStore,
    splice_store: SQLiteLineSpliceStore | None = None,
    epistemic_store: SQLiteEpistemicStore | None = None,
    *,
    as_of: str | None = None,
    allowed_sb_ids: AbstractSet[str] | None = None,
) -> EffectiveCausalGraph:
    """Build the bitemporal effective causal DAG at `as_of` merging canonical + splice revisions."""
    as_of_ep = parse_epoch(as_of)
    visible_ids = frozenset(
        blk.global_id
        for blk in store.blocks
        if _sb_is_visible(blk, store, as_of_ep=as_of_ep, allowed_sb_ids=allowed_sb_ids)
    )
    active_added, retired_pairs = (
        splice_store.active_and_retired_at(as_of=as_of)
        if splice_store is not None
        else ([], set())
    )

    edge_kinds: dict[tuple[str, str], str] = {}
    for gid in visible_ids:
        blk = store.block_by_id[gid]
        for p_id in blk.after:
            if p_id in visible_ids and p_id != gid and (p_id, gid) not in retired_pairs:
                edge_kinds.setdefault((p_id, gid), "after")
        for u_id in blk.updates:
            if u_id in visible_ids and u_id != gid and (u_id, gid) not in retired_pairs:
                edge_kinds[(u_id, gid)] = "updates"

    for rev in active_added:
        p_id, c_id = rev.parent_sb_id, rev.child_sb_id
        if p_id in visible_ids and c_id in visible_ids and p_id != c_id:
            edge_kinds.setdefault((p_id, c_id), rev.edge_kind)

    parents_map: dict[str, list[str]] = defaultdict(list)
    children_map: dict[str, list[str]] = defaultdict(list)
    for p_id, c_id in sorted(
        edge_kinds.keys(), key=lambda x: (sb_num_sort_key(x[0]), sb_num_sort_key(x[1]))
    ):
        parents_map[c_id].append(p_id)
        children_map[p_id].append(c_id)

    evo_kinds: dict[tuple[str, str], EvolutionKind] = {}
    if epistemic_store is not None:
        for e in epistemic_store.load_all_evolution_edges(as_of=as_of):
            if e.dst_id in visible_ids and e.src_id in visible_ids:
                evo_kinds[(e.dst_id, e.src_id)] = e.evolution_kind

    return EffectiveCausalGraph(
        as_of=as_of,
        visible_ids=visible_ids,
        parents={k: tuple(v) for k, v in parents_map.items()},
        children={k: tuple(v) for k, v in children_map.items()},
        edge_kinds=edge_kinds,
        evolution_kinds=evo_kinds,
    )


def splice_late_arrival_edge(
    store: TrueSpanStore,
    splice_store: SQLiteLineSpliceStore,
    *,
    parent_sb_id: str,
    mid_sb_id: str,
    child_sb_id: str,
    known_at: str | None = None,
    origin: str = "splice",
) -> SpliceResult:
    """Retire `parent -> child` at `known_at` and splice `parent -> mid -> child` preserving `as_of`."""
    p_blk = store.block_by_id.get(parent_sb_id)
    m_blk = store.block_by_id.get(mid_sb_id)
    c_blk = store.block_by_id.get(child_sb_id)
    eff_known = str(known_at or (m_blk.timestamp if m_blk else "") or utc_now_iso()).strip()
    if p_blk is None or m_blk is None or c_blk is None:
        return SpliceResult(False, parent_sb_id, mid_sb_id, child_sb_id, eff_known, False, "missing_sb")
    if len({parent_sb_id, mid_sb_id, child_sb_id}) != 3:
        return SpliceResult(False, parent_sb_id, mid_sb_id, child_sb_id, eff_known, False, "duplicate_ids")
    if not all(_sb_is_visible(b, store) for b in (p_blk, m_blk, c_blk)):
        return SpliceResult(False, parent_sb_id, mid_sb_id, child_sb_id, eff_known, False, "inactive_or_sealed_sb")

    # Enforce strict occurred_at partial order: occurred(P) <= occurred(mid) <= occurred(C)
    p_occ, m_occ, c_occ = _sb_occurred_epoch(p_blk), _sb_occurred_epoch(m_blk), _sb_occurred_epoch(c_blk)
    if p_occ is not None and m_occ is not None and m_occ < p_occ - 1e-6:
        return SpliceResult(False, parent_sb_id, mid_sb_id, child_sb_id, eff_known, False, "mid_precedes_parent_occurred")
    if m_occ is not None and c_occ is not None and m_occ > c_occ + 1e-6:
        return SpliceResult(False, parent_sb_id, mid_sb_id, child_sb_id, eff_known, False, "mid_postdates_child_occurred")

    # Verify `parent -> child` exists prior to splice, is not a canonical `updates` edge, and stays acyclic at eff_known & latest
    graph = build_effective_causal_graph(store, splice_store, as_of=eff_known)
    cur_ekind = graph.edge_kinds.get((parent_sb_id, child_sb_id))
    if cur_ekind is None:
        return SpliceResult(False, parent_sb_id, mid_sb_id, child_sb_id, eff_known, False, "parent_child_edge_not_active")
    if cur_ekind == "updates":
        return SpliceResult(False, parent_sb_id, mid_sb_id, child_sb_id, eff_known, False, "cannot_splice_updates_edge")
    full_graph = build_effective_causal_graph(store, splice_store, as_of=None)
    for g_chk in (graph, full_graph):
        if _is_reachable(g_chk.children, child_sb_id, mid_sb_id) or _is_reachable(g_chk.children, mid_sb_id, parent_sb_id):
            return SpliceResult(False, parent_sb_id, mid_sb_id, child_sb_id, eff_known, False, "cycle_detected")

    base_known = max(str(p_blk.timestamp or ""), str(c_blk.timestamp or "")) or eff_known
    written = splice_store.record_splice(
        parent_sb_id=parent_sb_id,
        mid_sb_id=mid_sb_id,
        child_sb_id=child_sb_id,
        known_at=eff_known,
        baseline_edge_known_at=base_known,
        edge_kind="splice",
        origin=origin,
    )
    return SpliceResult(
        spliced=written,
        parent_sb_id=parent_sb_id,
        mid_sb_id=mid_sb_id,
        child_sb_id=child_sb_id,
        known_at=eff_known,
        retired_direct_edge=written,
        reason="spliced" if written else "already_spliced",
    )


def detect_and_splice_late_arrivals(
    store: TrueSpanStore,
    splice_store: SQLiteLineSpliceStore,
    *,
    min_lexical_coherence: float = 0.08,
    allowed_sb_ids: AbstractSet[str] | None = None,
) -> list[SpliceResult]:
    """Auto-detect off-diagonal late-arriving SBs (`occurred_at_hint << known_at`) and splice into `P -> C`."""
    graph = build_effective_causal_graph(store, splice_store, allowed_sb_ids=allowed_sb_ids)
    results: list[SpliceResult] = []
    # Sort candidate late arrivals by known_at ascending so cascading backfills splice deterministically
    candidates = [
        store.block_by_id[gid]
        for gid in sorted(graph.visible_ids, key=sb_num_sort_key)
        if store.block_by_id[gid].occurred_at_hint
    ]
    candidates.sort(key=lambda b: (parse_epoch(b.timestamp) or 0.0, sb_num_sort_key(b.global_id)))

    for mid in candidates:
        m_occ = _sb_occurred_epoch(mid)
        m_known = _sb_known_epoch(mid)
        if m_occ is None or m_known is None or m_occ >= m_known - 60.0:
            continue
        cur_graph = build_effective_causal_graph(store, splice_store, allowed_sb_ids=allowed_sb_ids)
        for p_id in mid.after:
            if p_id not in cur_graph.visible_ids:
                continue
            p_blk = store.block_by_id[p_id]
            p_occ = _sb_occurred_epoch(p_blk)
            if p_occ is not None and m_occ < p_occ - 1e-6:
                continue
            # Find direct children C of P with occurred(mid) < occurred(C) and C known before mid
            best_c: tuple[float, str] | None = None
            for c_id in cur_graph.children.get(p_id, ()):
                if c_id == mid.global_id:
                    continue
                c_blk = store.block_by_id[c_id]
                c_occ = _sb_occurred_epoch(c_blk)
                c_known = _sb_known_epoch(c_blk)
                if c_occ is None or not (m_occ < c_occ - 1e-6):
                    continue
                if c_known is not None and c_known > m_known + 1e-6:
                    continue
                coh = max(_token_jaccard(mid.text, c_blk.text), _token_jaccard(mid.text, p_blk.text))
                if coh < min_lexical_coherence:
                    continue
                if best_c is None or c_occ < best_c[0]:
                    best_c = (c_occ, c_id)
            if best_c is not None:
                res = splice_late_arrival_edge(
                    store,
                    splice_store,
                    parent_sb_id=p_id,
                    mid_sb_id=mid.global_id,
                    child_sb_id=best_c[1],
                    known_at=mid.timestamp or utc_now_iso(),
                    origin="splice",
                )
                if res.spliced:
                    results.append(res)
    return results


def _bfs_directional(
    adj: Mapping[str, tuple[str, ...]],
    seeds: Sequence[str],
    *,
    max_hops: int,
) -> tuple[dict[str, int], int]:
    """Walk up to `max_hops` and count how many deeper nodes exist beyond the hop boundary."""
    dist: dict[str, int] = {}
    q: deque[tuple[str, int]] = deque()
    for s in seeds:
        dist[s] = 0
        q.append((s, 0))
    beyond: set[str] = set()
    while q:
        cur, d = q.popleft()
        for nb in adj.get(cur, ()):
            if nb in dist:
                continue
            if d + 1 <= max_hops:
                dist[nb] = d + 1
                q.append((nb, d + 1))
            else:
                beyond.add(nb)
    # Count full reachable tail beyond `max_hops` (bounded walk up to 2048 for O(1) safety)
    tail_q = deque(beyond)
    tail_seen = set(beyond)
    while tail_q and len(tail_seen) < 2048:
        cur = tail_q.popleft()
        for nb in adj.get(cur, ()):
            if nb not in dist and nb not in tail_seen:
                tail_seen.add(nb)
                tail_q.append(nb)
    return dist, len(tail_seen)


class CallableLineProjector:
    """Bounded k-hop local causal-graph projector for 1-2 year super-long Lines (`LCE_DESIGN.md` §5.3)."""

    def __init__(
        self,
        store: TrueSpanStore,
        *,
        splice_store: SQLiteLineSpliceStore | None = None,
        epistemic_store: SQLiteEpistemicStore | None = None,
        encode_fn: Callable[[list[str]], np.ndarray] | None = None,
    ) -> None:
        self.store = store
        self.splice_store = splice_store
        self.epistemic_store = epistemic_store
        self.encode_fn = encode_fn

    def _relevance_scores(self, node_ids: Sequence[str], query: str) -> dict[str, float]:
        if not query.strip() or not node_ids:
            return {nid: 0.0 for nid in node_ids}
        scores = {
            nid: _token_jaccard(query, self.store.block_by_id[nid].text) for nid in node_ids
        }
        if self.encode_fn is not None:
            texts = [query, *(self.store.block_by_id[nid].text for nid in node_ids)]
            vecs = np.asarray(self.encode_fn(texts), dtype=np.float32)
            norms = np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-8)
            vecs = vecs / norms
            q_vec = vecs[0]
            for idx, nid in enumerate(node_ids):
                cos = max(0.0, float(np.dot(q_vec, vecs[idx + 1])))
                scores[nid] = 0.55 * cos + 0.45 * scores[nid]
        return scores

    def __call__(
        self,
        seed_sb_ids: Sequence[str],
        *,
        query: str = "",
        max_hops_back: int = 2,
        max_hops_forward: int = 2,
        max_nodes: int = 12,
        as_of: str | None = None,
        allowed_sb_ids: AbstractSet[str] | None = None,
        include_retracted: bool = False,
    ) -> LocalLineProjection:
        """Project a bounded local k-hop causal neighborhood around `seed_sb_ids`."""
        cap = max(1, int(max_nodes))
        graph = build_effective_causal_graph(
            self.store,
            self.splice_store,
            self.epistemic_store,
            as_of=as_of,
            allowed_sb_ids=allowed_sb_ids,
        )
        seeds = tuple(
            dict.fromkeys(
                gid for gid in seed_sb_ids if gid in graph.visible_ids and gid in self.store.block_by_id
            )
        )
        if not seeds:
            return LocalLineProjection((), (), {}, (), 0, 0, False, as_of=as_of)

        # Filter retracted non-seed nodes BEFORE BFS so traversal never bridges through retracted SBs
        seed_set = set(seeds)
        blocked_ret: set[str] = set()
        if not include_retracted and self.epistemic_store is not None:
            for nid in graph.visible_ids:
                if nid not in seed_set and self.epistemic_store.is_retracted_by_correction(nid, as_of=as_of, store=self.store)[0]:
                    blocked_ret.add(nid)
        eff_parents = {k: tuple(p for p in v if p not in blocked_ret) for k, v in graph.parents.items() if k not in blocked_ret}
        eff_children = {k: tuple(c for c in v if c not in blocked_ret) for k, v in graph.children.items() if k not in blocked_ret}
        up_dist, omitted_anc = _bfs_directional(eff_parents, seeds, max_hops=max(0, int(max_hops_back)))
        dn_dist, omitted_desc = _bfs_directional(eff_children, seeds, max_hops=max(0, int(max_hops_forward)))

        signed_dist: dict[str, int] = {s: 0 for s in seeds}
        for nid, d in up_dist.items():
            if nid not in signed_dist:
                signed_dist[nid] = -d
        for nid, d in dn_dist.items():
            if nid not in signed_dist or d < abs(signed_dist[nid]):
                signed_dist[nid] = d
        pool_ids: list[str] = list(signed_dist.keys())

        truncated = (omitted_anc + omitted_desc) > 0
        if len(pool_ids) > cap:
            truncated = True
            rel = self._relevance_scores(pool_ids, query)
            kept: list[str] = list(seeds[:cap])
            kept_set = set(kept)
            others = [nid for nid in pool_ids if nid not in kept_set]
            others.sort(key=lambda nid: (abs(signed_dist[nid]), -rel.get(nid, 0.0), sb_num_sort_key(nid)))
            for nid in others:
                if len(kept) < cap:
                    kept.append(nid)
                    kept_set.add(nid)
                elif signed_dist[nid] < 0:
                    omitted_anc += 1
                else:
                    omitted_desc += 1
            chosen_ids = kept
        else:
            chosen_ids = pool_ids

        # Order projected nodes chronologically by occurred_at (then SB id) for clean reasoning flow
        chosen_ids.sort(
            key=lambda gid: (
                _sb_occurred_epoch(self.store.block_by_id[gid]) or 0.0,
                sb_num_sort_key(gid),
            )
        )
        chosen_set = set(chosen_ids)
        edges: list[ProjectedEdge] = []
        for (p_id, c_id), ekind in sorted(
            graph.edge_kinds.items(), key=lambda x: (sb_num_sort_key(x[0][0]), sb_num_sort_key(x[0][1]))
        ):
            if p_id in chosen_set and c_id in chosen_set:
                evo = graph.evolution_kinds.get((p_id, c_id))
                edges.append(
                    ProjectedEdge(
                        parent_sb_id=p_id,
                        child_sb_id=c_id,
                        edge_kind=ekind,
                        evolution_kind=(evo.value if evo is not None else ""),
                    )
                )

        return LocalLineProjection(
            seed_sb_ids=seeds,
            node_ids=tuple(chosen_ids),
            hop_distances={gid: signed_dist[gid] for gid in chosen_ids},
            edges=tuple(edges),
            omitted_ancestor_count=omitted_anc,
            omitted_descendant_count=omitted_desc,
            truncated=truncated,
            as_of=as_of,
        )


def execute_service_splice(service: Any, payload: Mapping[str, Any]) -> dict[str, Any]:
    """Service adapter for late-arrival edge splicing (explicit or auto-detect)."""
    from .security import InvalidRequest, extract_explicit_user_id

    if not isinstance(payload, Mapping):
        raise InvalidRequest("JSON object required")
    explicit_uid = extract_explicit_user_id(payload)
    raw_scope = payload.get("scope")
    req_scope = str(raw_scope).strip() if isinstance(raw_scope, str) and raw_scope.strip() else None

    with service._state_lock:
        store = service.runtime.store
        splice_store = service.get_line_splice_store()
        _, _, allowed_sb_ids = service._resolve_tenant_scope_filter_locked(
            explicit_user_id=explicit_uid, scope=req_scope
        )
        p_id = str(payload.get("parent_sb_id") or "").strip()
        m_id = str(payload.get("mid_sb_id") or "").strip()
        c_id = str(payload.get("child_sb_id") or "").strip()
        if p_id and m_id and c_id:
            if allowed_sb_ids is not None and not {p_id, m_id, c_id}.issubset(allowed_sb_ids):
                return {"ok": False, "spliced": False, "reason": "out_of_scope"}
            res = splice_late_arrival_edge(
                store,
                splice_store,
                parent_sb_id=p_id,
                mid_sb_id=m_id,
                child_sb_id=c_id,
                known_at=(str(payload["known_at"]).strip() if payload.get("known_at") else None),
                origin="explicit",
            )
            return {"ok": res.spliced, **res.to_dict()}
        auto_results = detect_and_splice_late_arrivals(
            store, splice_store, allowed_sb_ids=allowed_sb_ids
        )
        return {
            "ok": True,
            "spliced_count": len(auto_results),
            "splices": [r.to_dict() for r in auto_results],
        }


def execute_service_project_line(service: Any, payload: Mapping[str, Any]) -> dict[str, Any]:
    """Service adapter for bounded k-hop local Line projection (`CallableLineProjector`)."""
    from .security import InvalidRequest, extract_explicit_user_id

    if not isinstance(payload, Mapping):
        raise InvalidRequest("JSON object required")
    raw_seeds = payload.get("seed_sb_ids")
    if not isinstance(raw_seeds, (list, tuple)):
        raise InvalidRequest("seed_sb_ids must be a list of SB IDs")
    seeds = [str(x).strip() for x in raw_seeds if str(x).strip()]
    explicit_uid = extract_explicit_user_id(payload)
    raw_scope = payload.get("scope")
    req_scope = str(raw_scope).strip() if isinstance(raw_scope, str) and raw_scope.strip() else None
    as_of_raw = payload.get("as_of")
    as_of = str(as_of_raw).strip() if isinstance(as_of_raw, str) and as_of_raw.strip() else None

    with service._state_lock:
        _, _, allowed_sb_ids = service._resolve_tenant_scope_filter_locked(explicit_user_id=explicit_uid, scope=req_scope)
        from .epistemic_classifier import ensure_store_epistemic_backfilled
        from .service_guards import snapshot_truespan_store

        ep_store, sp_store = service.get_epistemic_store(), service.get_line_splice_store()
        ensure_store_epistemic_backfilled(service.runtime.store, ep_store)
        store_snap = snapshot_truespan_store(service.runtime.store)
    proj = CallableLineProjector(
        store_snap, splice_store=sp_store, epistemic_store=ep_store,
        encode_fn=service.encode_fn if payload.get("use_vectors", False) else None,
    )(
        seeds, query=str(payload.get("query") or ""),
        max_hops_back=int(payload.get("max_hops_back", 2)),
        max_hops_forward=int(payload.get("max_hops_forward", 2)),
        max_nodes=int(payload.get("max_nodes", 12)),
        as_of=as_of, allowed_sb_ids=allowed_sb_ids,
        include_retracted=bool(payload.get("include_retracted", False)),
    )
    return {"ok": True, **proj.to_dict()}


__all__ = [
    "CallableLineProjector",
    "EffectiveCausalGraph",
    "LineEdgeRevision",
    "LocalLineProjection",
    "ProjectedEdge",
    "SQLiteLineSpliceStore",
    "SpliceResult",
    "VALID_SPLICE_EDGE_KINDS",
    "VALID_SPLICE_ORIGINS",
    "build_effective_causal_graph",
    "detect_and_splice_late_arrivals",
    "execute_service_project_line",
    "execute_service_splice",
    "purge_line_splice_tables_in_tx",
    "purge_pathb_sidecar_tables_in_tx",
    "splice_late_arrival_edge",
]
