"""Canonical Memory persistence. Only admission calls the private commit seam."""

import json
import logging
import sqlite3
from collections.abc import Collection, Iterator
from contextlib import contextmanager
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from mr_mem.contracts import Scope, ScopeDomain, SyncFields
from mr_mem.memory.contracts import CommittedMemory, MemoryLifecycle, MemoryProvenance
from mr_mem.memory.semantic_store import SEMANTIC_SCHEMA_SQL, read_metadata
from mr_mem.memory.source import SourceRef

if TYPE_CHECKING:
    from mr_mem.memory.projection import ProjectionQueue

_log = logging.getLogger(__name__)


class MemoryConflict(ValueError):
    """Immutable identity reuse; never last-write-wins."""


def scope_json(scope: Scope) -> str:
    return json.dumps(asdict(scope), sort_keys=True, ensure_ascii=False)


def _encode(memory: CommittedMemory) -> str:
    data = asdict(memory)
    data["committed_at"] = memory.committed_at.isoformat()
    for ref in data["provenance"]["source_refs"]:
        ref["occurred_at"] = ref["occurred_at"].isoformat()
    return json.dumps(data, sort_keys=True, ensure_ascii=False)


def _decode(payload: str) -> CommittedMemory:
    data = json.loads(payload)
    scope_data = data.pop("scope")
    scope_data["domain"] = ScopeDomain(scope_data["domain"])
    scope = Scope(**scope_data)
    sync_data = data.pop("sync")
    if sync_data.pop("scope") != json.loads(scope_json(scope)):
        raise MemoryConflict("corrupt sync scope")
    provenance = data.pop("provenance")
    provenance["evidence_refs"] = tuple(provenance["evidence_refs"])
    provenance["source_refs"] = tuple(
        SourceRef(**{**ref, "occurred_at": datetime.fromisoformat(ref["occurred_at"])})
        for ref in provenance.get("source_refs", ())
    )
    data["attributes"] = tuple(tuple(pair) for pair in data.get("attributes", ()))
    for name in ("supports_memory_ids", "contradicts_memory_ids"):
        data[name] = tuple(data.get(name, ()))
    data["lifecycle"] = MemoryLifecycle(data["lifecycle"])
    data["committed_at"] = datetime.fromisoformat(data["committed_at"])
    return CommittedMemory(
        scope=scope,
        sync=SyncFields(scope=scope, **sync_data),
        provenance=MemoryProvenance(**provenance),
        **data,
    )


class CanonicalMemoryStore:
    def __init__(self, path: str | Path, *, read_only: bool = False) -> None:
        if read_only:
            self._conn = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
            self._conn.execute("PRAGMA query_only=ON")
            return
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path)
        self._conn.execute("PRAGMA secure_delete=ON")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.execute("PRAGMA synchronous=FULL")
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS admission_jobs (
                source_key TEXT PRIMARY KEY, registered_at TEXT NOT NULL,
                candidates TEXT, done INTEGER NOT NULL DEFAULT 0);
            CREATE TABLE IF NOT EXISTS canonical_memory (
                memory_id TEXT PRIMARY KEY, payload TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS semantic_sources (
                scope TEXT NOT NULL, source_key TEXT NOT NULL, version_key TEXT NOT NULL,
                memory_id TEXT NOT NULL REFERENCES canonical_memory(memory_id),
                PRIMARY KEY(scope, source_key, memory_id));
            CREATE INDEX IF NOT EXISTS semantic_sources_lookup
                ON semantic_sources(scope, source_key, version_key);
            CREATE TABLE IF NOT EXISTS projection_intents (
                intent_id TEXT PRIMARY KEY,
                memory_id TEXT NOT NULL REFERENCES canonical_memory(memory_id),
                target TEXT NOT NULL, operation TEXT NOT NULL DEFAULT 'upsert',
                status TEXT NOT NULL DEFAULT 'pending', attempts INTEGER NOT NULL DEFAULT 0,
                provider_ref TEXT, last_error TEXT,
                UNIQUE(memory_id, target));
            CREATE TABLE IF NOT EXISTS projection_targets (
                target TEXT PRIMARY KEY);
        """)
        self._conn.executescript(SEMANTIC_SCHEMA_SQL)
        # Producer-owned time at which a non-supersede lifecycle change became known.
        # Rows invalidated before this table existed have no entry: time stays unknown.
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS lifecycle_transitions ("
            "memory_id TEXT PRIMARY KEY, lifecycle TEXT NOT NULL, transitioned_at TEXT NOT NULL)"
        )
        columns = {row[1] for row in self._conn.execute("PRAGMA table_info(projection_intents)")}
        if "generation" not in columns:
            self._conn.execute(
                "ALTER TABLE projection_intents ADD COLUMN generation INTEGER NOT NULL DEFAULT 0"
            )
            self._conn.commit()

    @contextmanager
    def _transaction(self) -> Iterator[None]:
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            yield
            self._conn.commit()
        except BaseException:
            self._conn.rollback()
            raise

    def close(self) -> None:
        self._conn.close()

    def get(self, memory_id: str) -> CommittedMemory | None:
        row = self._conn.execute(
            "SELECT payload FROM canonical_memory WHERE memory_id=?", (memory_id,)
        ).fetchone()
        return None if row is None else _decode(row[0])

    def load_all(self) -> tuple[CommittedMemory, ...]:
        return tuple(
            _decode(row[0])
            for row in self._conn.execute("SELECT payload FROM canonical_memory ORDER BY memory_id")
        )

    def _transition_map(self) -> dict[str, datetime]:
        try:
            rows = self._conn.execute(
                "SELECT memory_id, transitioned_at FROM lifecycle_transitions"
            ).fetchall()
        except sqlite3.OperationalError:
            return {}
        out: dict[str, datetime] = {}
        for mid, ts in rows:
            dt = datetime.fromisoformat(ts)
            out[mid] = dt.astimezone(UTC) if dt.tzinfo is not None else dt.replace(tzinfo=UTC)
        return out

    def _superseders_map(
        self, memories: tuple[CommittedMemory, ...], scope: Scope
    ) -> dict[str, list[datetime]]:
        by_id = {m.memory_id: m for m in memories if m.scope == scope}
        superseders: dict[str, list[datetime]] = {}
        for m in by_id.values():
            if m.supersedes_memory_id is not None:
                superseders.setdefault(m.supersedes_memory_id, []).append(m.known_at)
        try:
            rows = self._conn.execute(
                "SELECT from_memory_id, to_memory_id FROM semantic_relations "
                "WHERE lifecycle_effect='supersede'"
            ).fetchall()
        except sqlite3.OperationalError:
            rows = ()
        for frm, to in rows:
            if to in by_id and frm in by_id:
                superseders.setdefault(to, []).append(by_id[frm].known_at)
        return superseders

    def _is_active_at_loaded(
        self,
        memory: CommittedMemory,
        cutoff_utc: datetime,
        *,
        transitions: dict[str, datetime],
        superseders: dict[str, list[datetime]],
        forgotten_at_cutoff: set[str] | None = None,
        visible_records: set[str] | None = None,
    ) -> bool:
        if memory.known_at > cutoff_utc:
            return False
        if visible_records is not None:
            if any(ref.record_id not in visible_records for ref in memory.provenance.source_refs):
                return False
        else:
            if any(ref.occurred_at > cutoff_utc for ref in memory.provenance.source_refs):
                return False
        if forgotten_at_cutoff and memory.memory_id in forgotten_at_cutoff:
            return False
        if memory.lifecycle is MemoryLifecycle.ACTIVE:
            return True
        if memory.lifecycle in (MemoryLifecycle.INVALIDATED, MemoryLifecycle.ARCHIVED):
            trans_at = transitions.get(memory.memory_id)
            return trans_at is not None and trans_at > cutoff_utc
        if memory.lifecycle is MemoryLifecycle.SUPERSEDED:
            succ_times = superseders.get(memory.memory_id, ())
            return bool(succ_times) and all(t > cutoff_utc for t in succ_times)
        return False

    def is_active_at(
        self,
        memory: CommittedMemory,
        cutoff: datetime,
        *,
        forgotten_at_cutoff: set[str] | None = None,
        visible_records: set[str] | None = None,
    ) -> bool:
        """Read-only check whether ``memory`` was ACTIVE at knowledge cutoff ``cutoff``."""
        cutoff_utc = (
            cutoff.astimezone(UTC) if cutoff.tzinfo is not None else cutoff.replace(tzinfo=UTC)
        )
        transitions = self._transition_map()
        superseders = (
            self._superseders_map(self.load_all(), memory.scope)
            if memory.lifecycle is MemoryLifecycle.SUPERSEDED
            else {}
        )
        return self._is_active_at_loaded(
            memory,
            cutoff_utc,
            transitions=transitions,
            superseders=superseders,
            forgotten_at_cutoff=forgotten_at_cutoff,
            visible_records=visible_records,
        )

    def active_ids_at(
        self,
        scope: Scope,
        cutoff: datetime,
        *,
        forgotten_at_cutoff: set[str] | None = None,
        visible_records: set[str] | None = None,
    ) -> set[str]:
        """Batch read-only set of memory_ids in ``scope`` that were ACTIVE at ``cutoff``."""
        cutoff_utc = (
            cutoff.astimezone(UTC) if cutoff.tzinfo is not None else cutoff.replace(tzinfo=UTC)
        )
        all_mems = self.load_all()
        transitions = self._transition_map()
        superseders = self._superseders_map(all_mems, scope)
        return {
            m.memory_id
            for m in all_mems
            if m.scope == scope
            and self._is_active_at_loaded(
                m,
                cutoff_utc,
                transitions=transitions,
                superseders=superseders,
                forgotten_at_cutoff=forgotten_at_cutoff,
                visible_records=visible_records,
            )
        }

    def _insert(self, memory: CommittedMemory) -> None:
        payload = _encode(memory)
        row = self._conn.execute(
            "SELECT payload FROM canonical_memory WHERE memory_id=?", (memory.memory_id,)
        ).fetchone()
        if row is not None:
            if _decode(row[0]) != memory:
                raise MemoryConflict(f"immutable Memory conflict: {memory.memory_id}")
            return
        self._conn.execute(
            "INSERT INTO canonical_memory VALUES (?, ?)", (memory.memory_id, payload)
        )
        self.projection_queue()._enqueue(memory.memory_id, "unassigned")
        for (target,) in self._conn.execute(
            "SELECT target FROM projection_targets ORDER BY target"
        ):
            self.projection_queue()._enqueue(memory.memory_id, target)
        for ref in memory.provenance.source_refs:
            self._conn.execute(
                "INSERT INTO semantic_sources VALUES (?,?,?,?)",
                (scope_json(memory.scope), ref.source_key, ref.version_key, memory.memory_id),
            )

    def _set_lifecycle(
        self,
        memory: CommittedMemory,
        lifecycle: MemoryLifecycle,
        *,
        at: datetime | None = None,
    ) -> None:
        if lifecycle is MemoryLifecycle.ACTIVE:
            self._conn.execute(
                "DELETE FROM lifecycle_transitions WHERE memory_id=?",
                (memory.memory_id,),
            )
        elif (
            lifecycle in (MemoryLifecycle.ARCHIVED, MemoryLifecycle.INVALIDATED)
            and at is not None
        ):
            self._conn.execute(
                "INSERT OR REPLACE INTO lifecycle_transitions VALUES (?,?,?)",
                (memory.memory_id, lifecycle.value, at.isoformat()),
            )
        self._conn.execute(
            "UPDATE canonical_memory SET payload=? WHERE memory_id=?",
            (_encode(replace(memory, lifecycle=lifecycle)), memory.memory_id),
        )
        # Consumers must revalidate canonical lifecycle; stale derived text is never authority.
        self._conn.execute(
            "UPDATE projection_intents SET status='pending',last_error=NULL,"
            "generation=generation+1 WHERE memory_id=?",
            (memory.memory_id,),
        )

    def invalidate_source(
        self,
        scope: Scope,
        ref: SourceRef,
        *,
        deleted: bool = False,
        at: datetime | None = None,
    ) -> tuple[str, ...]:
        """Invalidate only support with this identity and stale revision, or a tombstone.

        ``at`` is when the invalidation became known (default: now, UTC). It is recorded
        so as-of readers can tell whether a past cutoff predates the invalidation.
        """
        if type(deleted) is not bool:
            raise ValueError("deleted must be bool")
        if at is None:
            at = datetime.now(UTC)
        if type(at) is not datetime or at.tzinfo is None or at.utcoffset() != UTC.utcoffset(None):
            raise ValueError("at must be a UTC datetime")
        with self._transaction():
            ids = self._conn.execute(
                "SELECT memory_id FROM semantic_sources WHERE scope=? AND source_key=? "
                "AND (? OR version_key!=?) ORDER BY memory_id",
                (scope_json(scope), ref.source_key, deleted, ref.version_key),
            ).fetchall()
            changed = []
            for (memory_id,) in ids:
                memory = self.get(memory_id)
                if memory is not None and memory.lifecycle is MemoryLifecycle.ACTIVE:
                    if at < memory.known_at:
                        raise ValueError("at must not precede the memory's known_at")
                    self._set_lifecycle(memory, MemoryLifecycle.INVALIDATED, at=at)
                    changed.append(memory_id)
        return tuple(changed)

    def _commit_semantic(self, memory: CommittedMemory) -> None:
        with self._transaction():
            previous = None
            if memory.supersedes_memory_id is not None:
                previous = self.get(memory.supersedes_memory_id)
                if previous is None or previous.scope != memory.scope:
                    raise MemoryConflict("supersession requires same-scope canonical support")
            for memory_id in (*memory.supports_memory_ids, *memory.contradicts_memory_ids):
                support = self.get(memory_id)
                if support is None or support.scope != memory.scope:
                    raise MemoryConflict("semantic relation exceeds canonical authority")
            self._insert(memory)
            if previous is not None and previous.lifecycle is not MemoryLifecycle.SUPERSEDED:
                self._set_lifecycle(previous, MemoryLifecycle.SUPERSEDED)

    def _commit(self, memories: tuple[CommittedMemory, ...]) -> None:
        with self._transaction():
            for memory in memories:
                self._insert(memory)

    def _register_job(self, source_key: str, registered_at: datetime) -> None:
        with self._transaction():
            self._conn.execute(
                "INSERT OR IGNORE INTO admission_jobs(source_key,registered_at) VALUES (?,?)",
                (source_key, registered_at.isoformat()),
            )

    def _job(
        self, source_key: str
    ) -> tuple[datetime, tuple[CommittedMemory, ...] | None, bool] | None:
        row = self._conn.execute(
            "SELECT registered_at,candidates,done FROM admission_jobs WHERE source_key=?",
            (source_key,),
        ).fetchone()
        if row is None:
            return None
        candidates = None if row[1] is None else tuple(_decode(p) for p in json.loads(row[1]))
        return datetime.fromisoformat(row[0]), candidates, bool(row[2])

    def _freeze_job(
        self,
        source_key: str,
        memories: tuple[CommittedMemory, ...],
        *,
        semantic_compilation: dict | None = None,
    ) -> None:
        payload = json.dumps([_encode(m) for m in memories])
        with self._transaction():
            row = self._conn.execute(
                "SELECT candidates FROM admission_jobs WHERE source_key=?", (source_key,)
            ).fetchone()
            if row is None or (row[0] is not None and row[0] != payload):
                raise MemoryConflict("missing job or conflicting extraction replay")
            if semantic_compilation is not None:
                accepted = json.dumps(semantic_compilation, sort_keys=True, ensure_ascii=False)
                prior = self._semantic_compilation(source_key)
                if prior is not None and prior[0] != semantic_compilation:
                    raise MemoryConflict("conflicting accepted semantic compilation")
                self._conn.execute(
                    "INSERT OR IGNORE INTO semantic_compilations(source_key,accepted) VALUES (?,?)",
                    (source_key, accepted),
                )
            self._conn.execute(
                "UPDATE admission_jobs SET candidates=? WHERE source_key=?", (payload, source_key)
            )

    def _complete_job(self, source_key: str) -> None:
        with self._transaction():
            job = self._job(source_key)
            if job is None or job[1] is None:
                raise MemoryConflict("no frozen candidates")
            if job[2]:
                return
            for memory in job[1]:
                self._insert(memory)
            compilation = self._semantic_compilation(source_key)
            if compilation is not None:
                self._complete_semantic_mutations(source_key, compilation[0])
            self._conn.execute("UPDATE admission_jobs SET done=1 WHERE source_key=?", (source_key,))

    def _semantic_compilation(self, source_key: str) -> tuple[dict, str] | None:
        row = self._conn.execute(
            "SELECT accepted,status FROM semantic_compilations WHERE source_key=?",
            (source_key,),
        ).fetchone()
        return None if row is None else (json.loads(row[0]), row[1])

    def get_semantic_metadata(self, memory_id: str):
        row = self._conn.execute(
            "SELECT payload FROM semantic_block_metadata WHERE memory_id=?",
            (memory_id,),
        ).fetchone()
        return None if row is None else read_metadata(row[0])

    def _pending_semantic_compilations(self, limit: int) -> tuple[tuple[str, dict], ...]:
        if type(limit) is not int or limit < 1:
            raise ValueError("recovery limit must be a positive integer")
        return tuple(
            (key, json.loads(accepted))
            for key, accepted in self._conn.execute(
                "SELECT source_key,accepted FROM semantic_compilations "
                "WHERE status='frozen' ORDER BY source_key LIMIT ?",
                (limit,),
            )
        )

    def semantic_relations(self, memory_id: str) -> tuple[tuple[str, ...], ...]:
        return tuple(
            self._conn.execute(
                "SELECT * FROM semantic_relations WHERE from_memory_id=? "
                "ORDER BY to_memory_id,relation,boundary_policy,lifecycle_effect,interaction_id",
                (memory_id,),
            )
        )

    def _complete_semantic_mutations(self, source_key: str, accepted: dict) -> None:
        # Called inside _complete_job's transaction, after all new blocks are insertable.
        scope = accepted["binding"]["scope"]
        for mid in accepted["activated_memory_ids"]:
            target = self.get(mid)
            if (
                target is None
                or asdict(target.scope) != scope
                or target.lifecycle is not MemoryLifecycle.ACTIVE
            ):
                raise MemoryConflict("activated canonical target changed before commit")
        for metadata in accepted["metadata"]:
            self._conn.execute(
                "INSERT INTO semantic_block_metadata VALUES (?,?)",
                (metadata["memory_id"], json.dumps(metadata, sort_keys=True, ensure_ascii=False)),
            )
        for relation in accepted["relations"]:
            self._conn.execute("INSERT INTO semantic_relations VALUES (?,?,?,?,?,?)", relation)
            # Both endpoint views change, even when the relation has no lifecycle effect.
            self._conn.execute(
                "UPDATE projection_intents SET status='pending',last_error=NULL,"
                "generation=generation+1 "
                "WHERE memory_id IN (?,?)", relation[:2],
            )
        for mid in sorted({r[1] for r in accepted["relations"] if r[4] == "supersede"}):
            self._set_lifecycle(self.get(mid), MemoryLifecycle.SUPERSEDED)
        self._conn.execute(
            "UPDATE semantic_compilations SET status='complete' WHERE source_key=?",
            (source_key,),
        )

    def purge_memories(
        self,
        scope: Scope,
        dead_memory_ids: Collection[str],
        *,
        trimmed_memories: Collection[tuple[CommittedMemory, set[str]]] = (),
        whole_user: bool = False,
    ) -> int:
        """Physically delete dead memories and trim multi-source SBs in FK-safe order."""
        dead = list(dict.fromkeys(dead_memory_ids))
        scope_key = scope_json(scope)
        scope_dict = asdict(scope)
        with self._transaction():
            for mem, removed_source_keys in trimmed_memories:
                if removed_source_keys:
                    keys = list(removed_source_keys)
                    for i in range(0, len(keys), 400):
                        chunk = keys[i : i + 400]
                        placeholders = ",".join("?" * len(chunk))
                        self._conn.execute(
                            "DELETE FROM semantic_sources WHERE scope=? AND memory_id=? "
                            f"AND source_key IN ({placeholders})",
                            [scope_key, mem.memory_id, *chunk],
                        )
                self._conn.execute(
                    "UPDATE canonical_memory SET payload=? WHERE memory_id=?",
                    (_encode(mem), mem.memory_id),
                )
            for i in range(0, len(dead), 400):
                chunk = dead[i : i + 400]
                placeholders = ",".join("?" * len(chunk))
                self._conn.execute(
                    f"DELETE FROM semantic_sources WHERE memory_id IN ({placeholders})",
                    chunk,
                )
                self._conn.execute(
                    f"DELETE FROM projection_intents WHERE memory_id IN ({placeholders})",
                    chunk,
                )
                self._conn.execute(
                    f"DELETE FROM semantic_block_metadata WHERE memory_id IN ({placeholders})",
                    chunk,
                )
                self._conn.execute(
                    f"DELETE FROM semantic_relations WHERE from_memory_id IN ({placeholders}) "
                    f"OR to_memory_id IN ({placeholders})",
                    [*chunk, *chunk],
                )
                self._conn.execute(
                    f"DELETE FROM lifecycle_transitions WHERE memory_id IN ({placeholders})",
                    chunk,
                )
                self._conn.execute(
                    f"DELETE FROM canonical_memory WHERE memory_id IN ({placeholders})",
                    chunk,
                )
            if whole_user:
                job_keys: set[str] = set()
                for sk, accepted_raw in self._conn.execute(
                    "SELECT source_key, accepted FROM semantic_compilations"
                ).fetchall():
                    try:
                        acc = json.loads(accepted_raw)
                        if (acc.get("binding") or {}).get("scope") == scope_dict:
                            job_keys.add(str(sk))
                    except (json.JSONDecodeError, AttributeError, TypeError) as exc:
                        _log.warning(
                            "purge skipped unreadable semantic_compilations row (%s)",
                            type(exc).__name__,
                        )
                        continue
                for sk, cand_raw in self._conn.execute(
                    "SELECT source_key, candidates FROM admission_jobs"
                ).fetchall():
                    if str(sk) in job_keys:
                        continue
                    if cand_raw:
                        try:
                            cands = [_decode(p) for p in json.loads(cand_raw)]
                            if cands and all(m.scope == scope for m in cands):
                                job_keys.add(str(sk))
                        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                            _log.warning(
                                "purge skipped unreadable admission_jobs row (%s)",
                                type(exc).__name__,
                            )
                            continue
                if job_keys:
                    keys = list(job_keys)
                    for i in range(0, len(keys), 400):
                        chunk = keys[i : i + 400]
                        placeholders = ",".join("?" * len(chunk))
                        self._conn.execute(
                            "DELETE FROM semantic_compilations "
                            f"WHERE source_key IN ({placeholders})",
                            chunk,
                        )
                        self._conn.execute(
                            f"DELETE FROM admission_jobs WHERE source_key IN ({placeholders})",
                            chunk,
                        )
        return len(dead)

    def projection_queue(self) -> "ProjectionQueue":
        """A capability exposing only canonical reads and derived projection writes."""
        from mr_mem.memory.projection import ProjectionQueue

        return ProjectionQueue(self._conn)
