"""Persistent SQLite Derived Overlay & Dirty-Path Incremental Refresh for ProjectTree v2.

Maintains 3 rebuildable derived tables inside the tenant WAL SQLite file (leaving all v4.1.1
canonical truth tables untouched):
- `project_tree_bindings`: SB -> `(stable_key, parent_key, role_slot, module_key)` anchors.
- `project_tree_nodes`: cached per-node four-slot state with `dirty` path markers.
- `project_tree_sops`: sleep-induced operational SOPs (`Trace2Skill`) with ratchet candidates.

Always opens SQLite with `secure_delete=True` and exposes `purge_project_tree_tables_in_tx` so
fine-grained `purge_truespan_store()` cascades inside the same write transaction before
`checkpoint_truncate()`, preserving zero binary residuals.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from contextlib import contextmanager
from dataclasses import dataclass
from dataclasses import replace as dc_replace
from pathlib import Path
from typing import Any

from ._utils import (
    extract_path_repo_and_module,
    extract_scope_repo_slug,
    parse_branch_state,
    parse_epoch,
    sb_num_sort_key,
    sha256_text,
    utc_now_iso,
)
from .bitemporal_a4r import AuthorityProfile, pareto_admit_and_converge
from .engine import StoredSB, TrueSpanStore
from .project_tree import ProjectNode, ProjectTreeForest
from .security import scrub_egress_text
from .storage_sqlite import open_wal_sqlite, sqlite_write_tx
from .tree_anchors import _extract_module_identifiers
from .tree_slots import ScarRecord, StretchOverlay, derive_four_slots

ORPHAN_REBUILD_THRESHOLD = 12


def _jdumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False)


def _jloads_list(raw: Any) -> list[Any]:
    try:
        val = json.loads(str(raw or "[]"))
        return val if isinstance(val, list) else []
    except json.JSONDecodeError:
        return []


_UPSERT_NODE_SQL = """INSERT INTO project_tree_nodes(
    stable_key, parent_key, profile_mode, depth, root_signature, root_anchors_json,
    contracts_json, scars_json, frontier_json, active_sb_ids_json, stretch_ids_json,
    bridge_link_ids_json, dirty, built_gen, start_ts, end_ts, updated_at
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?)
ON CONFLICT(stable_key) DO UPDATE SET
    parent_key = excluded.parent_key, profile_mode = excluded.profile_mode, depth = excluded.depth,
    root_signature = excluded.root_signature, root_anchors_json = excluded.root_anchors_json,
    contracts_json = excluded.contracts_json, scars_json = excluded.scars_json,
    frontier_json = excluded.frontier_json, active_sb_ids_json = excluded.active_sb_ids_json,
    stretch_ids_json = excluded.stretch_ids_json, bridge_link_ids_json = excluded.bridge_link_ids_json,
    dirty = 0, built_gen = excluded.built_gen, start_ts = excluded.start_ts,
    end_ts = excluded.end_ts, updated_at = excluded.updated_at;"""

_UPSERT_BINDING_SQL = """INSERT INTO project_tree_bindings(
    sb_global_id, stable_key, parent_key, role_slot, module_key, bound_gen, updated_at
) VALUES (?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(sb_global_id) DO UPDATE SET
    stable_key = excluded.stable_key, parent_key = excluded.parent_key, role_slot = excluded.role_slot,
    module_key = excluded.module_key, bound_gen = excluded.bound_gen, updated_at = excluded.updated_at;"""

_UPSERT_SOP_SQL = """INSERT INTO project_tree_sops(
    sop_id, sop_sha256, stable_key, module_glob, trigger_condition, anti_pattern, required_guard,
    ratchet_candidate, recurrence_count, support_sb_ids_json, known_at, revision_num, parent_sop_sha256
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(sop_sha256) DO UPDATE SET
    module_glob = excluded.module_glob, trigger_condition = excluded.trigger_condition,
    anti_pattern = excluded.anti_pattern, required_guard = excluded.required_guard,
    ratchet_candidate = excluded.ratchet_candidate,
    recurrence_count = MAX(project_tree_sops.recurrence_count, excluded.recurrence_count),
    support_sb_ids_json = excluded.support_sb_ids_json, known_at = excluded.known_at,
    revision_num = MAX(project_tree_sops.revision_num, excluded.revision_num),
    parent_sop_sha256 = CASE WHEN excluded.parent_sop_sha256 <> '' THEN excluded.parent_sop_sha256 ELSE project_tree_sops.parent_sop_sha256 END;"""


@dataclass(frozen=True)
class ModuleSOP:
    """Sleep-induced operational guardrail synthesized from recurring `scars`."""

    sop_id: str
    sop_sha256: str
    stable_key: str
    module_glob: str = "*"
    trigger_condition: str = ""
    anti_pattern: str = ""
    required_guard: str = ""
    ratchet_candidate: bool = False
    recurrence_count: int = 1
    support_sb_ids: tuple[str, ...] = ()
    known_at: str = ""
    revision_num: int = 1
    parent_sop_sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "sop_id": self.sop_id, "sop_sha256": self.sop_sha256, "stable_key": self.stable_key,
            "module_glob": self.module_glob, "trigger_condition": self.trigger_condition,
            "anti_pattern": self.anti_pattern, "required_guard": self.required_guard,
            "ratchet_candidate": bool(self.ratchet_candidate),
            "recurrence_count": int(self.recurrence_count),
            "support_sb_ids": list(self.support_sb_ids), "known_at": self.known_at,
            "revision_num": int(self.revision_num), "parent_sop_sha256": self.parent_sop_sha256,
        }

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> ModuleSOP:
        keys = set(row.keys())
        return cls(
            sop_id=str(row["sop_id"]), sop_sha256=str(row["sop_sha256"]),
            stable_key=str(row["stable_key"]), module_glob=str(row["module_glob"] or "*"),
            trigger_condition=str(row["trigger_condition"] or ""),
            anti_pattern=str(row["anti_pattern"] or ""),
            required_guard=str(row["required_guard"] or ""),
            ratchet_candidate=bool(int(row["ratchet_candidate"] or 0)),
            recurrence_count=int(row["recurrence_count"] or 1),
            support_sb_ids=tuple(str(x) for x in _jloads_list(row["support_sb_ids_json"]) if str(x)),
            known_at=str(row["known_at"] or ""),
            revision_num=int(row["revision_num"] or 1) if "revision_num" in keys else 1,
            parent_sop_sha256=str(row["parent_sop_sha256"] or "") if "parent_sop_sha256" in keys else "",
        )


@dataclass(frozen=True)
class PersistedTreeNode:
    """Typed row view of `project_tree_nodes`."""

    stable_key: str
    parent_key: str
    profile_mode: str
    depth: int
    root_signature: str
    root_anchors: tuple[str, ...]
    contracts: tuple[str, ...]
    scars: tuple[ScarRecord, ...]
    frontier: tuple[str, ...]
    active_sb_ids: tuple[str, ...]
    stretch_ids: tuple[str, ...]
    bridge_link_ids: tuple[str, ...]
    dirty: bool
    built_gen: int
    start_ts: float | None
    end_ts: float | None
    updated_at: str

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> PersistedTreeNode:
        return cls(
            stable_key=str(row["stable_key"]), parent_key=str(row["parent_key"] or ""),
            profile_mode=str(row["profile_mode"]), depth=int(row["depth"]),
            root_signature=str(row["root_signature"] or ""),
            root_anchors=tuple(str(x) for x in _jloads_list(row["root_anchors_json"])),
            contracts=tuple(str(x) for x in _jloads_list(row["contracts_json"])),
            scars=tuple(ScarRecord.from_dict(x) for x in _jloads_list(row["scars_json"]) if isinstance(x, Mapping)),
            frontier=tuple(str(x) for x in _jloads_list(row["frontier_json"])),
            active_sb_ids=tuple(str(x) for x in _jloads_list(row["active_sb_ids_json"])),
            stretch_ids=tuple(str(x) for x in _jloads_list(row["stretch_ids_json"])),
            bridge_link_ids=tuple(str(x) for x in _jloads_list(row["bridge_link_ids_json"])),
            dirty=bool(int(row["dirty"] or 0)), built_gen=int(row["built_gen"] or 0),
            start_ts=float(row["start_ts"]) if row["start_ts"] is not None else None,
            end_ts=float(row["end_ts"]) if row["end_ts"] is not None else None,
            updated_at=str(row["updated_at"] or ""),
        )


def _node_role_slot(node: ProjectNode, gid: str) -> str:
    if gid in node.tentative_sb_ids:
        return "tentative"
    if gid in node.contracts:
        return "contract"
    if any(s.falsified_sb_id == gid for s in node.scars):
        return "scar"
    if gid in node.frontier:
        return "frontier"
    return "spine"


def _flatten_nodes(nodes: Sequence[ProjectNode]) -> list[ProjectNode]:
    out: list[ProjectNode] = []
    for n in nodes:
        out.append(n)
        if n.children:
            out.extend(_flatten_nodes(n.children))
    return out


class SQLiteProjectTreeStore:
    """Rebuildable derived persistence layer for ProjectTree v2 (`secure_delete=True`)."""

    DDL_STATEMENTS: tuple[str, ...] = (
        """CREATE TABLE IF NOT EXISTS project_tree_bindings (
            sb_global_id TEXT PRIMARY KEY, stable_key TEXT NOT NULL,
            parent_key TEXT NOT NULL DEFAULT '',
            role_slot TEXT NOT NULL CHECK (role_slot IN ('contract', 'scar', 'frontier', 'spine', 'tentative')),
            module_key TEXT NOT NULL DEFAULT '', bound_gen INTEGER NOT NULL, updated_at TEXT NOT NULL
        );""",
        "CREATE INDEX IF NOT EXISTS idx_pt_bindings_key ON project_tree_bindings(stable_key, role_slot);",
        """CREATE TABLE IF NOT EXISTS project_tree_nodes (
            stable_key TEXT PRIMARY KEY, parent_key TEXT NOT NULL DEFAULT '',
            profile_mode TEXT NOT NULL CHECK (profile_mode IN ('companion', 'work')),
            depth INTEGER NOT NULL CHECK (depth BETWEEN 1 AND 3), root_signature TEXT NOT NULL,
            root_anchors_json TEXT NOT NULL DEFAULT '[]', contracts_json TEXT NOT NULL DEFAULT '[]',
            scars_json TEXT NOT NULL DEFAULT '[]', frontier_json TEXT NOT NULL DEFAULT '[]',
            active_sb_ids_json TEXT NOT NULL DEFAULT '[]', stretch_ids_json TEXT NOT NULL DEFAULT '[]',
            bridge_link_ids_json TEXT NOT NULL DEFAULT '[]',
            dirty INTEGER NOT NULL DEFAULT 0 CHECK (dirty IN (0, 1)),
            built_gen INTEGER NOT NULL, start_ts REAL, end_ts REAL, updated_at TEXT NOT NULL
        );""",
        "CREATE INDEX IF NOT EXISTS idx_pt_nodes_mode_dirty ON project_tree_nodes(profile_mode, dirty);",
        """CREATE TABLE IF NOT EXISTS project_tree_sops (
            sop_id TEXT PRIMARY KEY, sop_sha256 TEXT NOT NULL UNIQUE, stable_key TEXT NOT NULL,
            module_glob TEXT NOT NULL DEFAULT '*', trigger_condition TEXT NOT NULL,
            anti_pattern TEXT NOT NULL, required_guard TEXT NOT NULL,
            ratchet_candidate INTEGER NOT NULL DEFAULT 0 CHECK (ratchet_candidate IN (0, 1)),
            recurrence_count INTEGER NOT NULL DEFAULT 1, support_sb_ids_json TEXT NOT NULL,
            known_at TEXT NOT NULL, revision_num INTEGER NOT NULL DEFAULT 1,
            parent_sop_sha256 TEXT NOT NULL DEFAULT ''
        );""",
        "CREATE INDEX IF NOT EXISTS idx_pt_sops_key ON project_tree_sops(stable_key, known_at);",
        "CREATE TABLE IF NOT EXISTS project_tree_meta (meta_key TEXT PRIMARY KEY, meta_value TEXT NOT NULL, updated_at TEXT NOT NULL);",
    )

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._write_lock = threading.RLock()
        self.init_schema()

    def _connect(self) -> sqlite3.Connection:
        return open_wal_sqlite(self.db_path, secure_delete=True)

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        with sqlite_write_tx(self._connect, self._write_lock) as conn:
            yield conn

    def init_schema(self) -> None:
        with self._tx() as conn:
            for stmt in self.DDL_STATEMENTS:
                conn.execute(stmt)
            cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(project_tree_sops);").fetchall()}
            for cname, cddl in (("revision_num", "INTEGER NOT NULL DEFAULT 1"), ("parent_sop_sha256", "TEXT NOT NULL DEFAULT ''")):
                if cname not in cols:
                    conn.execute(f"ALTER TABLE project_tree_sops ADD COLUMN {cname} {cddl};")

    def is_rebuild_in_progress(self) -> bool:
        """LCE PR #59 fail-closed check: True if a prior tree rebuild exited before completion."""
        conn = self._connect()
        try:
            row = conn.execute("SELECT meta_value FROM project_tree_meta WHERE meta_key = 'rebuild_in_progress';").fetchone()
            return row is not None and str(row["meta_value"]) == "1"
        finally:
            conn.close()

    def set_rebuild_in_progress(self, active: bool) -> None:
        with self._tx() as conn:
            conn.execute(
                "INSERT INTO project_tree_meta(meta_key, meta_value, updated_at) VALUES ('rebuild_in_progress', ?, ?) "
                "ON CONFLICT(meta_key) DO UPDATE SET meta_value = excluded.meta_value, updated_at = excluded.updated_at;",
                ("1" if active else "0", utc_now_iso()),
            )

    def persist_forest(self, forest: ProjectTreeForest, *, built_gen: int) -> None:
        """Persist all nodes & SB bindings for `forest.profile_mode` with `dirty = 0`."""
        now = utc_now_iso()
        all_nodes = _flatten_nodes(forest.trees)
        with self._tx() as conn:
            conn.execute(
                "INSERT INTO project_tree_meta(meta_key, meta_value, updated_at) VALUES ('rebuild_in_progress', '1', ?) "
                "ON CONFLICT(meta_key) DO UPDATE SET meta_value = '1', updated_at = excluded.updated_at;",
                (now,),
            )
            conn.execute("DELETE FROM project_tree_nodes WHERE profile_mode = ?;", (forest.profile_mode,))
            for node in all_nodes:
                if not node.stable_key:
                    continue
                conn.execute(
                    _UPSERT_NODE_SQL,
                    (
                        node.stable_key, node.parent_key, forest.profile_mode,
                        max(1, min(3, int(node.depth))), node.root_signature,
                        _jdumps(list(node.root_anchors)), _jdumps(list(node.contracts)),
                        _jdumps([s.to_dict() for s in node.scars]), _jdumps(list(node.frontier)),
                        _jdumps(list(node.active_sb_ids)), _jdumps(list(node.stretch_ids)),
                        _jdumps(list(node.bridge_link_ids)), int(built_gen), node.start_ts, node.end_ts, now,
                    ),
                )
            for node in sorted(all_nodes, key=lambda n: (1 if n.parent_key else 0, n.stable_key)):
                if not node.stable_key:
                    continue
                mod_key = node.stable_key.split("__", 1)[1] if "__" in node.stable_key else ""
                for gid in node.active_sb_ids:
                    conn.execute(
                        _UPSERT_BINDING_SQL,
                        (gid, node.stable_key, node.parent_key, _node_role_slot(node, gid), mod_key, int(built_gen), now),
                    )
            conn.execute(
                "INSERT INTO project_tree_meta(meta_key, meta_value, updated_at) VALUES ('rebuild_in_progress', '0', ?) "
                "ON CONFLICT(meta_key) DO UPDATE SET meta_value = '0', updated_at = excluded.updated_at;",
                (now,),
            )

    def load_nodes(self, profile_mode: str | None = None, *, dirty_only: bool = False) -> list[PersistedTreeNode]:
        conn = self._connect()
        try:
            clauses, params = [], []
            if profile_mode is not None:
                clauses.append("profile_mode = ?")
                params.append(profile_mode)
            if dirty_only:
                clauses.append("dirty = 1")
            where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            rows = conn.execute(f"SELECT * FROM project_tree_nodes {where} ORDER BY stable_key ASC;", params).fetchall()
            return [PersistedTreeNode.from_row(r) for r in rows]
        finally:
            conn.close()

    def load_bindings_for_keys(self, stable_keys: Sequence[str]) -> dict[str, list[str]]:
        if not stable_keys:
            return {}
        conn = self._connect()
        try:
            qm = ",".join("?" for _ in stable_keys)
            rows = conn.execute(
                f"SELECT sb_global_id, stable_key, parent_key FROM project_tree_bindings "
                f"WHERE stable_key IN ({qm}) OR parent_key IN ({qm});",
                list(stable_keys) + list(stable_keys),
            ).fetchall()
            out: dict[str, list[str]] = {k: [] for k in stable_keys}
            for r in rows:
                gid = str(r["sb_global_id"])
                sk = str(r["stable_key"])
                pk = str(r["parent_key"] or "")
                if sk in out:
                    out[sk].append(gid)
                if pk and pk in out:
                    out[pk].append(gid)
            return out
        finally:
            conn.close()

    def route_and_mark_dirty(
        self,
        new_blocks: Sequence[StoredSB],
        *,
        scope_index: Mapping[str, Mapping[str, Any]] | None,
        bound_gen: int,
    ) -> tuple[set[str], int]:
        """Route newly added blocks to existing `stable_key`s and mark ONLY touched paths dirty."""
        if not new_blocks:
            return set(), 0
        now = utc_now_iso()
        dirtied: set[str] = set()
        orphans = 0
        with self._tx() as conn:
            node_parents = {
                str(r["stable_key"]): str(r["parent_key"] or "")
                for r in conn.execute(
                    "SELECT stable_key, parent_key FROM project_tree_nodes;"
                ).fetchall()
            }
            if not node_parents:
                return set(), len(new_blocks)

            bindings = {
                str(r["sb_global_id"]): (str(r["stable_key"]), str(r["parent_key"] or ""))
                for r in conn.execute(
                    "SELECT sb_global_id, stable_key, parent_key FROM project_tree_bindings;"
                ).fetchall()
            }

            for blk in new_blocks:
                if blk.lifecycle != "active" or blk.forgets:
                    # Still dirty any targets referenced by forgets/updates/contradicts
                    for ref in blk.forgets + blk.updates + blk.contradicts:
                        if ref in bindings:
                            sk, pk = bindings[ref]
                            dirtied.add(sk)
                            if pk:
                                dirtied.add(pk)
                    continue

                target_sk = ""
                target_pk = ""
                # 1. Explicit edge routing (`after` / `updates` / `contradicts`)
                for ref in blk.after + blk.updates + blk.contradicts:
                    if ref in bindings:
                        target_sk, target_pk = bindings[ref]
                        break

                # 2. Deterministic engineering repo/module routing
                if not target_sk:
                    repo_slug = ""
                    if scope_index is not None:
                        for sid in blk.spans:
                            meta = scope_index.get(sid)
                            rs = extract_scope_repo_slug(meta.get("sc") if meta else None)
                            if rs:
                                repo_slug = rs
                                break
                    mod_cands: list[str] = []
                    for mid in _extract_module_identifiers(blk.text):
                        rs, mk = extract_path_repo_and_module(mid)
                        if not repo_slug and rs:
                            repo_slug = rs
                        if mk:
                            mod_cands.append(mk)
                    if repo_slug:
                        root_key = f"pt_work_{repo_slug}"
                        for mk in mod_cands:
                            sub_mod = mk.split(".", 1)[0]
                            for cand_mod in (sub_mod, mk.replace(".", "_")):
                                ck = f"{root_key}__{cand_mod}"
                                if ck in node_parents:
                                    target_sk = ck
                                    target_pk = root_key
                                    break
                            if target_sk:
                                break
                        if not target_sk and root_key in node_parents:
                            target_sk = root_key
                            target_pk = ""

                if not target_sk:
                    orphans += 1
                    continue

                br_state, _ = parse_branch_state(blk.facets)
                role = (
                    "tentative"
                    if br_state == "tentative"
                    else ("scar" if br_state == "abandoned" else ("contract" if blk.standing else "frontier"))
                )
                mod_key = target_sk.split("__", 1)[1] if "__" in target_sk else ""
                conn.execute(
                    _UPSERT_BINDING_SQL,
                    (blk.global_id, target_sk, target_pk, role, mod_key, int(bound_gen), now),
                )
                bindings[blk.global_id] = (target_sk, target_pk)
                dirtied.add(target_sk)
                if target_pk:
                    dirtied.add(target_pk)
                for ref in blk.updates + blk.contradicts:
                    if ref in bindings:
                        rsk, rpk = bindings[ref]
                        dirtied.update((rsk, rpk) if rpk else (rsk,))

            for sk in sorted(dirtied):
                conn.execute(
                    "UPDATE project_tree_nodes SET dirty = 1, updated_at = ? WHERE stable_key = ?;",
                    (now, sk),
                )
        return dirtied, orphans

    def refresh_dirty_nodes_in_forest(
        self,
        forest: ProjectTreeForest,
        *,
        store: TrueSpanStore,
        stretches: Sequence[StretchOverlay] | None,
        open_frontier_ids: AbstractSet[str] | None,
        built_gen: int,
    ) -> ProjectTreeForest:
        """O(k) local recomputation of ONLY dirty nodes inside an already-built `ProjectTreeForest`."""
        dirty_rows = self.load_nodes(forest.profile_mode, dirty_only=True)
        if not dirty_rows:
            return forest
        dirty_keys = {r.stable_key for r in dirty_rows}
        bound_by_key = self.load_bindings_for_keys(sorted(dirty_keys))
        sb_by_id = store.block_by_id
        n_active = sum(1 for b in store.blocks if b.lifecycle == "active" and not b.forgets)
        now = utc_now_iso()
        updated_nodes: list[ProjectNode] = []

        def _patch_node(node: ProjectNode) -> ProjectNode:
            new_children = tuple(_patch_node(c) for c in node.children)
            if node.stable_key not in dirty_keys:
                if new_children is node.children:
                    return node
                return dc_replace(node, children=new_children)

            candidate_sbs = set(node.active_sb_ids) | set(bound_by_key.get(node.stable_key, ()))
            for ch in new_children:
                candidate_sbs.update(ch.active_sb_ids)
            uniq_sbs = sorted(
                (
                    gid
                    for gid in candidate_sbs
                    if gid in sb_by_id
                    and sb_by_id[gid].lifecycle == "active"
                    and not sb_by_id[gid].forgets
                ),
                key=lambda g: (sb_by_id[g].timestamp, g),
            )
            uniq_sb_set = set(uniq_sbs)
            node_sublines = [forest.sublines[sl_id] for sl_id in node.subline_ids if sl_id in forest.sublines]
            matched_stretches = sorted(
                (st for st in (stretches or ()) if any(gid in uniq_sb_set for gid in st.member_sb_ids)),
                key=lambda s: (s.occurred_start, s.occurred_end, s.stretch_id),
            )
            contracts, scars, frontier, tentative = derive_four_slots(
                store, uniq_sbs, node_sublines, matched_stretches, open_frontier_ids,
            )
            patched = dc_replace(
                node, children=new_children, active_sb_ids=tuple(uniq_sbs),
                active_sb_share=len(uniq_sbs) / max(n_active, 1),
                stretch_ids=tuple(s.stretch_id for s in matched_stretches) or node.stretch_ids,
                contracts=contracts, scars=scars, frontier=frontier, tentative_sb_ids=tentative,
            )
            updated_nodes.append(patched)
            return patched

        new_trees = tuple(_patch_node(t) for t in forest.trees)
        if updated_nodes:
            with self._tx() as conn:
                for node in updated_nodes:
                    conn.execute(
                        "UPDATE project_tree_nodes SET contracts_json = ?, scars_json = ?, frontier_json = ?, "
                        "active_sb_ids_json = ?, stretch_ids_json = ?, dirty = 0, built_gen = ?, updated_at = ? "
                        "WHERE stable_key = ?;",
                        (
                            _jdumps(list(node.contracts)), _jdumps([s.to_dict() for s in node.scars]),
                            _jdumps(list(node.frontier)), _jdumps(list(node.active_sb_ids)),
                            _jdumps(list(node.stretch_ids)), int(built_gen), now, node.stable_key,
                        ),
                    )
                    for gid in node.active_sb_ids:
                        conn.execute(
                            "UPDATE project_tree_bindings SET role_slot = ?, bound_gen = ?, updated_at = ? "
                            "WHERE sb_global_id = ? AND stable_key = ?;",
                            (_node_role_slot(node, gid), int(built_gen), now, gid, node.stable_key),
                        )

        sb_to_trees: dict[str, list[str]] = {}
        for t in new_trees:
            for gid in t.active_sb_ids:
                sb_to_trees.setdefault(gid, []).append(t.tree_id)
        return dc_replace(
            forest,
            trees=new_trees,
            sb_to_tree_ids={k: tuple(v) for k, v in sb_to_trees.items()},
            total_active_sbs=n_active,
            max_tree_share=max((t.active_sb_share for t in new_trees), default=0.0),
        )

    def upsert_sops(self, sops: Sequence[ModuleSOP]) -> int:
        if not sops:
            return 0
        now = utc_now_iso()
        with self._tx() as conn:
            for sop in sops:
                sup_sorted = sorted(set(sop.support_sb_ids), key=sb_num_sort_key)
                conn.execute(
                    _UPSERT_SOP_SQL,
                    (
                        sop.sop_id, sop.sop_sha256, sop.stable_key, sop.module_glob or "*",
                        sop.trigger_condition, sop.anti_pattern, sop.required_guard,
                        1 if sop.ratchet_candidate else 0, max(1, int(sop.recurrence_count)),
                        _jdumps(sup_sorted), sop.known_at or now,
                        max(1, int(sop.revision_num)), sop.parent_sop_sha256 or "",
                    ),
                )
        return len(sops)

    def prune_stale_sops(self, live_sb_ids: AbstractSet[str]) -> int:
        """Remove persisted `project_tree_sops` rows whose support SBs are no longer live/active."""
        with self._tx() as conn:
            rows = conn.execute("SELECT sop_id, support_sb_ids_json FROM project_tree_sops;").fetchall()
            stale_ids = [
                str(r["sop_id"])
                for r in rows
                if not (sups := [str(x) for x in _jloads_list(r["support_sb_ids_json"]) if str(x)])
                or any(gid not in live_sb_ids for gid in sups)
            ]
            if not stale_ids:
                return 0
            conn.executemany("DELETE FROM project_tree_sops WHERE sop_id = ?;", [(s,) for s in stale_ids])
            return len(stale_ids)

    def load_sops(
        self, *, stable_key: str | None = None, as_of: str | None = None
    ) -> list[ModuleSOP]:
        if stable_key is not None:
            sql = "SELECT * FROM project_tree_sops WHERE stable_key = ? ORDER BY sop_id ASC;"
            args: tuple[str, ...] = (stable_key,)
        else:
            sql, args = "SELECT * FROM project_tree_sops ORDER BY sop_id ASC;", ()
        conn = self._connect()
        try:
            out = [ModuleSOP.from_row(r) for r in conn.execute(sql, args).fetchall()]
        finally:
            conn.close()
        as_of_ep = parse_epoch(as_of)
        if as_of_ep is None:
            return out
        return [
            s for s in out
            if not s.known_at or (parse_epoch(s.known_at) or 0.0) <= as_of_ep + 1e-6
        ]


def fetch_guardrail_rows_readonly(
    db_path: str | Path, sb_ids: Sequence[str]
) -> tuple[list[ModuleSOP], list[dict[str, Any]]]:
    """Strictly read-only SQLite fetch of SOPs and raw scars bound to `sb_ids` (0 DDL)."""
    clean_ids = [str(g) for g in sb_ids if str(g)]
    from .metabolism_store import open_readonly_sqlite

    conn = open_readonly_sqlite(db_path) if clean_ids else None
    if conn is None:
        return [], []
    try:
        q_tbl = (
            "SELECT name FROM sqlite_master WHERE type='table' "
            "AND name IN ('project_tree_bindings','project_tree_nodes','project_tree_sops');"
        )
        tbls = {str(r["name"]) for r in conn.execute(q_tbl).fetchall()}
        if "project_tree_bindings" not in tbls:
            return [], []
        qm = ",".join("?" for _ in clean_ids)
        b_sql = (
            "SELECT DISTINCT stable_key, parent_key FROM project_tree_bindings "
            f"WHERE sb_global_id IN ({qm});"
        )
        b_rows = conn.execute(b_sql, clean_ids).fetchall()
        keys = sorted(
            {k for r in b_rows for k in (str(r["stable_key"] or ""), str(r["parent_key"] or "")) if k}
        )
        if not keys:
            return [], []
        km = ",".join("?" for _ in keys)
        s_sql = (
            f"SELECT * FROM project_tree_sops WHERE stable_key IN ({km}) "
            "ORDER BY ratchet_candidate DESC, recurrence_count DESC, sop_id ASC;"
        )
        s_rows = conn.execute(s_sql, keys).fetchall() if "project_tree_sops" in tbls else []
        sops = [ModuleSOP.from_row(r) for r in s_rows]
        n_sql = (
            f"SELECT scars_json FROM project_tree_nodes "
            f"WHERE stable_key IN ({km}) ORDER BY stable_key ASC;"
        )
        n_rows = conn.execute(n_sql, keys).fetchall() if "project_tree_nodes" in tbls else []
        scars = [
            dict(x)
            for r in n_rows
            for x in _jloads_list(r["scars_json"])
            if isinstance(x, Mapping)
        ]
        return sops, scars
    finally:
        conn.close()


def purge_project_tree_tables_in_tx(
    conn: sqlite3.Connection, *, purged_sb_ids: AbstractSet[str],
    trimmed_sb_ids: AbstractSet[str], clear_all: bool = False,
) -> dict[str, int]:
    """Cascade-purge ProjectTree derived tables inside `purge_truespan_store()` TX."""
    q_tbl = (
        "SELECT name FROM sqlite_master WHERE type = 'table' "
        "AND name IN ('project_tree_bindings', 'project_tree_nodes', 'project_tree_sops');"
    )
    existing_tables = {str(r["name"]) for r in conn.execute(q_tbl).fetchall()}
    stats = {
        "purged_tree_bindings": 0, "purged_tree_nodes": 0,
        "dirtied_tree_nodes": 0, "purged_tree_sops": 0,
    }
    if not existing_tables:
        return stats

    if clear_all:
        for tbl, key in (
            ("project_tree_bindings", "purged_tree_bindings"),
            ("project_tree_nodes", "purged_tree_nodes"),
            ("project_tree_sops", "purged_tree_sops"),
        ):
            if tbl in existing_tables:
                stats[key] = conn.execute(f"DELETE FROM {tbl};").rowcount
        return stats
    touched_ids = set(purged_sb_ids) | set(trimmed_sb_ids)
    if not touched_ids:
        return stats
    affected_keys: set[str] = set()
    if "project_tree_bindings" in existing_tables:
        t_list = sorted(touched_ids)
        qm = ",".join("?" for _ in t_list)
        q_bind = (
            f"SELECT stable_key, parent_key FROM project_tree_bindings "
            f"WHERE sb_global_id IN ({qm});"
        )
        for r in conn.execute(q_bind, t_list).fetchall():
            affected_keys.add(str(r["stable_key"]))
            if r["parent_key"]:
                affected_keys.add(str(r["parent_key"]))
        if purged_sb_ids:
            p_list = sorted(purged_sb_ids)
            pqm = ",".join("?" for _ in p_list)
            d_bind = f"DELETE FROM project_tree_bindings WHERE sb_global_id IN ({pqm});"
            stats["purged_tree_bindings"] = conn.execute(d_bind, p_list).rowcount

    if "project_tree_nodes" in existing_tables:
        now = utc_now_iso()
        for r in conn.execute("SELECT * FROM project_tree_nodes;").fetchall():
            node = PersistedTreeNode.from_row(r)
            node_sbs = set(node.active_sb_ids)
            has_scar_hit = any(
                (s.falsified_sb_id in touched_ids)
                or bool(set(s.refuting_sb_ids) & touched_ids)
                for s in node.scars
            )
            if node.stable_key not in affected_keys and not (node_sbs & touched_ids) and not has_scar_hit:
                continue
            surv_sbs = [g for g in node.active_sb_ids if g not in purged_sb_ids]
            if not surv_sbs:
                conn.execute(
                    "DELETE FROM project_tree_nodes WHERE stable_key = ?;",
                    (node.stable_key,),
                )
                stats["purged_tree_nodes"] += 1
                continue
            surv_contracts = [g for g in node.contracts if g not in purged_sb_ids]
            surv_frontier = [g for g in node.frontier if g not in purged_sb_ids]
            surv_scars = [
                s.to_dict() for s in node.scars
                if s.falsified_sb_id not in touched_ids and not (set(s.refuting_sb_ids) & touched_ids)
            ]
            conn.execute(
                "UPDATE project_tree_nodes SET contracts_json = ?, scars_json = ?, frontier_json = ?, "
                "active_sb_ids_json = ?, dirty = 1, updated_at = ? WHERE stable_key = ?;",
                (_jdumps(surv_contracts), _jdumps(surv_scars), _jdumps(surv_frontier), _jdumps(surv_sbs), now, node.stable_key),
            )
            stats["dirtied_tree_nodes"] += 1

    if "project_tree_sops" in existing_tables:
        for r in conn.execute("SELECT sop_id, support_sb_ids_json FROM project_tree_sops;").fetchall():
            if set(_jloads_list(r["support_sb_ids_json"])) & touched_ids:
                conn.execute("DELETE FROM project_tree_sops WHERE sop_id = ?;", (str(r["sop_id"]),))
                stats["purged_tree_sops"] += 1

    return stats


# ---------------------------------------------------------------------------
# Trace2Skill Offline Multi-Trajectory `+Error` SOP Induction (0 online LLM)
# ---------------------------------------------------------------------------


def _truncate_sop_text(text: str, limit: int = 220) -> str:
    clean = " ".join((text or "").split())
    if len(clean) <= limit:
        return clean
    return clean[: max(16, limit - 1)].rstrip(" ,;，；、") + "…"


def _scar_module_keys(scar: ScarRecord) -> list[str]:
    keys: list[str] = []
    for mid in scar.module_ids:
        _, mk = extract_path_repo_and_module(mid)
        cand = mk or mid.strip().lower()
        if cand and cand not in keys:
            keys.append(cand)
    return keys


def _compute_scar_cluster_authority(
    group: Sequence[ScarRecord],
    store: TrueSpanStore,
) -> tuple[int, AuthorityProfile]:
    """LCE F07/F08 independent-support folding + 5D AuthorityProfile over a recurring scar cluster."""
    by_id = store.block_by_id
    indep_keys: set[str] = set()
    sessions: set[str] = set()
    guard_ids: set[str] = set()
    recip = 0
    for sc in group:
        sids = [x for x in (sc.falsified_sb_id, *sc.refuting_sb_ids) if x and x in by_id]
        sc_sess = sorted({by_id[x].session_id for x in sids if by_id[x].session_id})
        sessions.update(sc_sess)
        indep_keys.add("|".join(sc_sess) if sc_sess else sc.scar_id)
        if sc.refuting_sb_ids:
            recip += 1
            guard_ids.update(x for x in sc.refuting_sb_ids if x in by_id)
    contra = sum(
        1 for b in store.blocks
        if b.lifecycle == "active" and not b.forgets and (set(b.contradicts) & guard_ids)
    )
    indep = len(indep_keys)
    return indep, AuthorityProfile(
        independent_support=indep,
        reciprocal_support=recip,
        context_support=max(len(sessions), 1 if indep else 0),
        derivation_stability=len(group),
        contradiction_pressure=contra,
    )


def discover_scar_sop_clusters(
    forest: ProjectTreeForest,
    *,
    existing_by_sha: Mapping[str, ModuleSOP] | None = None,
    known_at: str = "",
    store: TrueSpanStore | None = None,
) -> list[tuple[ModuleSOP, list[ScarRecord]]]:
    """Scan `ProjectNode.scars` for recurring hard failures (`>= 2`) needing SOP induction/upgrade."""
    existing = existing_by_sha or {}
    eff_known = known_at or utc_now_iso()
    candidates: list[tuple[ModuleSOP, list[ScarRecord]]] = []

    for root in forest.trees:
        if not root.stable_key or len(root.scars) < 2:
            continue
        uniq_scars: list[ScarRecord] = []
        seen_ids: set[str] = set()
        for sc in root.scars:
            if sc.scar_id not in seen_ids:
                seen_ids.add(sc.scar_id)
                uniq_scars.append(sc)
        if len(uniq_scars) < 2:
            continue
        mod_freq: dict[str, int] = {}
        scar_keys = [_scar_module_keys(sc) for sc in uniq_scars]
        for ks in scar_keys:
            for k in ks:
                mod_freq[k] = mod_freq.get(k, 0) + 1
        buckets: dict[str, list[ScarRecord]] = {}
        for sc, ks in zip(uniq_scars, scar_keys, strict=True):
            shared = sorted((k for k in ks if mod_freq.get(k, 0) >= 2), key=lambda k: (-mod_freq[k], -len(k), k))
            buckets.setdefault(shared[0] if shared else "*", []).append(sc)
        for mod_glob in sorted(buckets.keys()):
            group = sorted(buckets[mod_glob], key=lambda s: s.scar_id)
            if len(group) < 2:
                continue
            sup_set = {x for sc in group for x in (sc.falsified_sb_id, *sc.refuting_sb_ids) if x}
            support_sbs = tuple(sorted(sup_set, key=sb_num_sort_key))
            if not support_sbs:
                continue
            sop_sha = sha256_text(f"sop_v1|{root.stable_key}|{mod_glob}")
            prev = existing.get(sop_sha)
            if store is not None:
                indep_cnt, auth = _compute_scar_cluster_authority(group, store)
                pareto = pareto_admit_and_converge(
                    [(f"SOP_{sop_sha[:10]}", auth)], min_independent=3, min_reciprocal=1, min_context=2, min_stability=2
                )
                ratchet_ok, rec_count = (pareto["status"] == "CONVERGED"), max(1, indep_cnt)
            else:
                ratchet_ok, rec_count = (len(group) >= 3), len(group)
            if (
                prev is not None
                and rec_count <= prev.recurrence_count
                and set(support_sbs) <= set(prev.support_sb_ids)
                and ratchet_ok == prev.ratchet_candidate
            ):
                continue
            rev_num = (prev.revision_num + 1) if prev is not None else 1
            parent_sha = (
                sha256_text(f"{prev.trigger_condition}|{prev.anti_pattern}|{prev.required_guard}|{','.join(prev.support_sb_ids)}")
                if prev is not None
                else ""
            )
            anti_parts = list(dict.fromkeys(sc.rupture_summary.strip() for sc in group if sc.rupture_summary.strip()))
            guard_parts = list(dict.fromkeys(sc.guard_summary.strip() for sc in group if sc.guard_summary.strip()))
            candidates.append((
                ModuleSOP(
                    sop_id=f"SOP_{sop_sha[:10]}", sop_sha256=sop_sha, stable_key=root.stable_key,
                    module_glob=mod_glob,
                    trigger_condition=_truncate_sop_text(f"Modifying or debugging {mod_glob} in {root.stable_key}", 200),
                    anti_pattern=_truncate_sop_text(" ; ".join(anti_parts), 220),
                    required_guard=_truncate_sop_text(" ; ".join(guard_parts) or "Verify guard against prior falsified runs", 220),
                    ratchet_candidate=ratchet_ok, recurrence_count=rec_count,
                    support_sb_ids=support_sbs, known_at=eff_known,
                    revision_num=rev_num, parent_sop_sha256=parent_sha,
                ),
                group,
            ))
    return candidates


def induce_tree_sops_offline(
    forest: ProjectTreeForest,
    tree_store: SQLiteProjectTreeStore,
    *,
    known_at: str = "",
    live_sb_ids: AbstractSet[str] | None = None,
    store: TrueSpanStore | None = None,
) -> dict[str, Any]:
    """Pure offline zero-LLM deterministic SOP induction + stale-SOP pruning for `sleep()`."""
    pruned = tree_store.prune_stale_sops(live_sb_ids) if live_sb_ids is not None else 0
    existing_by_sha = {s.sop_sha256: s for s in tree_store.load_sops()}
    clusters = discover_scar_sop_clusters(forest, existing_by_sha=existing_by_sha, known_at=known_at, store=store)
    sops = [draft for draft, _ in clusters]
    if sops:
        tree_store.upsert_sops(sops)
    return {
        "discovered_sops": len(sops),
        "pruned_stale_sops": pruned,
        "ratchet_candidates": sum(1 for s in sops if s.ratchet_candidate),
        "sop_ids": [s.sop_id for s in sops],
    }


def build_tree_scar_sop_prompt(
    draft_sop: ModuleSOP, scars: Sequence[ScarRecord], *, previous_sop: ModuleSOP | None = None
) -> str:
    """Build an egress-scrubbed `+Error` prompt supporting B1+M4->B2 incremental revision & `UNKNOWN`."""
    lines = [
        "You are an engineering error analyst. Synthesize ONE concise (<240 chars per field) "
        "operational SOP JSON object with keys `trigger_condition`, `anti_pattern`, `required_guard` "
        "(reply `USE_DRAFT` if the deterministic draft is already crisp, or `UNKNOWN` if evidence is insufficient).",
        f"Scope: stable_key={draft_sop.stable_key} module_glob={draft_sop.module_glob} "
        f"recurrence={draft_sop.recurrence_count} rev={draft_sop.revision_num}",
    ]
    if previous_sop is not None:
        lines.append(
            f"Previous Accepted SOP (B1 rev={previous_sop.revision_num}): "
            + _jdumps({
                "trigger_condition": previous_sop.trigger_condition,
                "anti_pattern": previous_sop.anti_pattern,
                "required_guard": previous_sop.required_guard,
            })
        )
    lines.extend([
        "Observed failure trajectories (M4):",
        *(f"{i}. [{sc.kind}] rupture={sc.rupture_summary} -> guard={sc.guard_summary}" for i, sc in enumerate(scars, 1)),
        "Draft JSON: " + _jdumps({
            "trigger_condition": draft_sop.trigger_condition,
            "anti_pattern": draft_sop.anti_pattern,
            "required_guard": draft_sop.required_guard,
        }),
    ])
    return scrub_egress_text("\n".join(lines), trust_zone="cloud", redact_credentials=True, redact_pii=True)


def parse_tree_scar_sop_response(raw_output: str, draft_sop: ModuleSOP) -> ModuleSOP | None:
    """Parse refined SOP JSON; returns `None` on explicit `UNKNOWN` (LCE Semantic UNKNOWN)."""
    txt = (raw_output or "").strip()
    if not txt or txt.upper() == "USE_DRAFT":
        return draft_sop
    if txt.upper() == "UNKNOWN":
        return None
    lo, hi = txt.find("{"), txt.rfind("}")
    if lo == -1 or hi < lo:
        return draft_sop
    try:
        obj = json.loads(txt[lo : hi + 1])
    except json.JSONDecodeError:
        return draft_sop
    if not isinstance(obj, Mapping):
        return draft_sop
    if str(obj.get("status") or "").strip().upper() == "UNKNOWN":
        return None
    trig = _truncate_sop_text(str(obj.get("trigger_condition") or draft_sop.trigger_condition), 240)
    anti = _truncate_sop_text(str(obj.get("anti_pattern") or draft_sop.anti_pattern), 240)
    guard = _truncate_sop_text(str(obj.get("required_guard") or draft_sop.required_guard), 240)
    return dc_replace(
        draft_sop,
        trigger_condition=trig or draft_sop.trigger_condition,
        anti_pattern=anti or draft_sop.anti_pattern,
        required_guard=guard or draft_sop.required_guard,
    )


__all__ = [
    "ORPHAN_REBUILD_THRESHOLD",
    "ModuleSOP",
    "PersistedTreeNode",
    "SQLiteProjectTreeStore",
    "build_tree_scar_sop_prompt",
    "discover_scar_sop_clusters",
    "induce_tree_sops_offline",
    "parse_tree_scar_sop_response",
    "purge_project_tree_tables_in_tx",
]
