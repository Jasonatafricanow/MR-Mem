"""Zero-API read-only structural telemetry for compiled MR-Mem stores (T2-2).

Pure read-only SQLite scanning (``?mode=ro`` + ``PRAGMA query_only=ON``).
Never instantiates ``MemoryRuntime``, compilers, or embedding clients.
Supports both shared root stores and ``tenants/*`` per-user directory layouts.
"""

from __future__ import annotations

import collections
import json
import math
import sqlite3
from pathlib import Path
from typing import Any

from mr_mem.lce.path_a import scope_root
from mr_mem_aml.config import tenant_data_dir
from mr_mem_aml.source_store import user_scope

_STANDARD_LIFECYCLES = ("active", "superseded", "invalidated", "archived")


def _connect_ro(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    conn.execute("PRAGMA query_only=ON")
    return conn


def _table_exists(conn: sqlite3.Connection, table: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
    ).fetchone()
    return row is not None


def _table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    if not _table_exists(conn, table):
        return set()
    return {str(row[1]) for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}


def _percentile(sorted_vals: list[int], q: float) -> float:
    """Linear-interpolation percentile matching numpy.percentile (R-7)."""
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (len(sorted_vals) - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * frac)


def _ratio(count: int, total: int) -> float:
    return round(count / total, 4) if total > 0 else 0.0


def _connected_components(
    nodes: set[Any], edges: set[tuple[Any, Any]]
) -> list[set[Any]]:
    adj: dict[Any, set[Any]] = {n: set() for n in nodes}
    for a, b in edges:
        if a in adj and b in adj and a != b:
            adj[a].add(b)
            adj[b].add(a)
    visited: set[Any] = set()
    components: list[set[Any]] = []
    for node in nodes:
        if node in visited:
            continue
        comp: set[Any] = set()
        queue = collections.deque([node])
        visited.add(node)
        while queue:
            cur = queue.popleft()
            comp.add(cur)
            for nxt in adj[cur]:
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)
        components.append(comp)
    return components


def _has_store_files(directory: Path) -> bool:
    return (
        (directory / "aml_source.sqlite").is_file()
        or (directory / "memory.sqlite").is_file()
        or (directory / "lce_tree").is_dir()
    )


def _discover_stores(
    root: Path, user_id: str | None, tenant_isolation: str | None = None
) -> tuple[str, list[Path]]:
    if not root.exists():
        raise FileNotFoundError(f"data_dir does not exist: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"data_dir is not a directory: {root}")

    tenants_root = root / "tenants"
    all_tenant_dirs = (
        sorted(d for d in tenants_root.iterdir() if d.is_dir() and _has_store_files(d))
        if tenants_root.is_dir()
        else []
    )

    def _select_tenant_dirs() -> list[Path]:
        if user_id is not None:
            if not tenants_root.is_dir():
                return []
            candidate = tenant_data_dir(root, user_id)
            if candidate.is_dir() and _has_store_files(candidate):
                return [candidate]
            return []
        return list(all_tenant_dirs)

    if tenant_isolation == "per_user":
        return "per_user", _select_tenant_dirs()

    if tenant_isolation == "shared":
        return ("shared", [root]) if _has_store_files(root) else ("empty", [])

    has_root = _has_store_files(root)
    if has_root and all_tenant_dirs:
        return "mixed", [root, *_select_tenant_dirs()]
    if has_root:
        return "shared", [root]
    if tenants_root.is_dir():
        return "per_user", _select_tenant_dirs()
    return "empty", []


def _parse_attributes(raw_attrs: Any) -> dict[str, Any]:
    if isinstance(raw_attrs, dict):
        return raw_attrs
    out: dict[str, Any] = {}
    if isinstance(raw_attrs, list):
        for pair in raw_attrs:
            if isinstance(pair, (list, tuple)) and len(pair) == 2:
                out[str(pair[0])] = pair[1]
    return out


def _has_own_pointer(attrs: dict[str, Any]) -> bool:
    raw = attrs.get("pointers")
    if not raw:
        return False
    try:
        parsed = json.loads(raw) if isinstance(raw, str) else raw
    except (TypeError, ValueError):
        return False
    if not isinstance(parsed, dict):
        return False
    own = parsed.get("own")
    return isinstance(own, dict) and len(own) > 0


def collect_structural_telemetry(
    data_dir: Path | str,
    *,
    user_id: str | None = None,
    tenant_isolation: str | None = None,
) -> dict[str, Any]:
    """Scan a compiled MR-Mem store read-only and return 6 structural metric groups."""
    root = Path(data_dir)
    if user_id is not None and (not isinstance(user_id, str) or not user_id.strip()):
        raise ValueError("user_id must be a nonempty string when provided")
    if tenant_isolation is not None and tenant_isolation not in ("shared", "per_user"):
        raise ValueError("tenant_isolation must be 'shared' or 'per_user' when provided")
    target_user = user_id.strip() if user_id is not None else None

    layout, store_dirs = _discover_stores(root, target_user, tenant_isolation)

    users: set[str] = set()
    requests_count = 0
    messages_count = 0
    windows_by_status: dict[str, int] = {}
    memories_total = 0
    memories_by_lifecycle: dict[str, int] = {k: 0 for k in _STANDARD_LIFECYCLES}

    stretch_sizes: list[int] = []
    total_active_non_standing = 0
    unthreaded_active_count = 0

    lines_count = 0
    nodes_count = 0
    edges_by_relation: dict[str, int] = {}
    largest_component_nodes = 0

    conflict_components_total = 0
    conflict_pair_components = 0
    conflict_multi_node_components = 0
    conflict_non_clique_components = 0

    multi_source_sbs = 0
    missing_own_pointer_sbs = 0
    dangling_source_refs = 0

    active_forgotten_edges = 0
    restored_forgotten_edges = 0

    for store_idx, store_dir in enumerate(store_dirs):
        source_path = store_dir / "aml_source.sqlite"
        memory_path = store_dir / "memory.sqlite"
        lce_root = store_dir / "lce_tree"

        # 1. Read aml_source.sqlite (overview, message ids, thread memberships)
        existing_records: set[str] = set()
        thread_members_by_user: dict[tuple[str, str], list[str]] = {}
        threaded_mids_store: set[str] = set()

        if source_path.is_file():
            sconn = _connect_ro(source_path)
            try:
                if _table_exists(sconn, "requests"):
                    if target_user is None:
                        requests_count += int(
                            sconn.execute("SELECT COUNT(*) FROM requests").fetchone()[0]
                        )
                        for (uid,) in sconn.execute("SELECT DISTINCT user_id FROM requests"):
                            if uid:
                                users.add(str(uid))
                    else:
                        c = int(
                            sconn.execute(
                                "SELECT COUNT(*) FROM requests WHERE user_id=?",
                                (target_user,),
                            ).fetchone()[0]
                        )
                        requests_count += c
                        if c > 0:
                            users.add(target_user)

                if _table_exists(sconn, "messages"):
                    if target_user is None:
                        for (rid, uid) in sconn.execute(
                            "SELECT record_id, user_id FROM messages"
                        ):
                            existing_records.add(str(rid))
                            if uid:
                                users.add(str(uid))
                        messages_count += len(existing_records)
                    else:
                        rows = sconn.execute(
                            "SELECT record_id FROM messages WHERE user_id=?",
                            (target_user,),
                        ).fetchall()
                        for (rid,) in rows:
                            existing_records.add(str(rid))
                        messages_count += len(rows)
                        if rows:
                            users.add(target_user)

                if _table_exists(sconn, "windows"):
                    if target_user is None:
                        w_rows = sconn.execute(
                            "SELECT status, COUNT(*) FROM windows GROUP BY status"
                        ).fetchall()
                        for (uid,) in sconn.execute("SELECT DISTINCT user_id FROM windows"):
                            if uid:
                                users.add(str(uid))
                    else:
                        w_rows = sconn.execute(
                            "SELECT status, COUNT(*) FROM windows WHERE user_id=? GROUP BY status",
                            (target_user,),
                        ).fetchall()
                        if w_rows:
                            users.add(target_user)
                    for status, cnt in w_rows:
                        key = str(status)
                        windows_by_status[key] = windows_by_status.get(key, 0) + int(cnt)

                if _table_exists(sconn, "thread_members"):
                    if target_user is None:
                        tm_rows = sconn.execute(
                            "SELECT user_id, thread_id, memory_id FROM thread_members "
                            "ORDER BY rowid"
                        ).fetchall()
                    else:
                        tm_rows = sconn.execute(
                            "SELECT user_id, thread_id, memory_id FROM thread_members "
                            "WHERE user_id=? ORDER BY rowid",
                            (target_user,),
                        ).fetchall()
                    for uid, tid, mid in tm_rows:
                        uid_s = str(uid)
                        if uid_s:
                            users.add(uid_s)
                        thread_members_by_user.setdefault((uid_s, str(tid)), []).append(str(mid))
                        threaded_mids_store.add(str(mid))

                if _table_exists(sconn, "threads"):
                    if target_user is None:
                        for (uid,) in sconn.execute("SELECT DISTINCT user_id FROM threads"):
                            if uid:
                                users.add(str(uid))
                    else:
                        has_t = sconn.execute(
                            "SELECT 1 FROM threads WHERE user_id=? LIMIT 1",
                            (target_user,),
                        ).fetchone()
                        if has_t is not None:
                            users.add(target_user)
            finally:
                sconn.close()

        # 2. Read memory.sqlite (canonical_memory, conflicts, provenance)
        active_mids_store: set[str] = set()
        active_non_standing_store: set[str] = set()
        active_by_scope: dict[str, set[str]] = {}
        raw_conflicts_by_scope: dict[str, list[tuple[str, str]]] = {}

        if memory_path.is_file():
            mconn = _connect_ro(memory_path)
            try:
                if _table_exists(mconn, "canonical_memory"):
                    for (mid, payload_str) in mconn.execute(
                        "SELECT memory_id, payload FROM canonical_memory"
                    ):
                        try:
                            data = json.loads(payload_str)
                        except ValueError:
                            continue
                        scope_data = data.get("scope") or {}
                        mem_uid = scope_data.get("user_id")
                        mem_uid_s = str(mem_uid) if mem_uid is not None else ""
                        if target_user is not None and mem_uid_s != target_user:
                            continue
                        if mem_uid_s:
                            users.add(mem_uid_s)

                        memories_total += 1
                        lifecycle = str(data.get("lifecycle", "unknown"))
                        memories_by_lifecycle[lifecycle] = (
                            memories_by_lifecycle.get(lifecycle, 0) + 1
                        )

                        prov = data.get("provenance") or {}
                        source_refs = prov.get("source_refs") or []
                        if len(source_refs) >= 2:
                            multi_source_sbs += 1
                        for ref in source_refs:
                            rid = ref.get("record_id") if isinstance(ref, dict) else None
                            if rid is not None and str(rid) not in existing_records:
                                dangling_source_refs += 1

                        if lifecycle == "active":
                            mid_s = str(mid)
                            active_mids_store.add(mid_s)
                            active_by_scope.setdefault(mem_uid_s, set()).add(mid_s)
                            attrs = _parse_attributes(data.get("attributes"))
                            is_standing = str(attrs.get("standing", "")).lower() == "true"
                            if not is_standing:
                                active_non_standing_store.add(mid_s)
                            if not _has_own_pointer(attrs):
                                missing_own_pointer_sbs += 1

                            for cid in data.get("contradicts_memory_ids") or ():
                                cid_s = str(cid)
                                if cid_s and cid_s != mid_s:
                                    raw_conflicts_by_scope.setdefault(mem_uid_s, []).append(
                                        (mid_s, cid_s)
                                    )
            finally:
                mconn.close()

        # Stretch sizing for this store (count active SB members per stretch)
        for (_uid, _tid), mids in thread_members_by_user.items():
            # Deduplicate while preserving active membership check
            active_members = {m for m in mids if m in active_mids_store}
            if active_members:
                stretch_sizes.append(len(active_members))

        total_active_non_standing += len(active_non_standing_store)
        unthreaded_active_count += sum(
            1 for mid in active_non_standing_store if mid not in threaded_mids_store
        )

        # Conflict connected components per scope in this store
        for scope_uid, pairs in raw_conflicts_by_scope.items():
            active_in_scope = active_by_scope.get(scope_uid, set())
            conflict_edges: set[tuple[str, str]] = set()
            conflict_nodes: set[str] = set()
            for a, b in pairs:
                if a in active_in_scope and b in active_in_scope and a != b:
                    edge = (a, b) if a < b else (b, a)
                    conflict_edges.add(edge)
                    conflict_nodes.add(a)
                    conflict_nodes.add(b)
            if not conflict_nodes:
                continue
            comps = _connected_components(conflict_nodes, conflict_edges)
            conflict_components_total += len(comps)
            for comp in comps:
                k = len(comp)
                if k == 2:
                    conflict_pair_components += 1
                elif k >= 3:
                    conflict_multi_node_components += 1
                    e_comp = sum(1 for a, b in conflict_edges if a in comp and b in comp)
                    if e_comp < k * (k - 1) // 2:
                        conflict_non_clique_components += 1

        # 3. Read lce_tree/*/{lines.sqlite, tense.sqlite}
        if lce_root.is_dir():
            if target_user is not None:
                candidate_scope_dirs = [scope_root(lce_root, user_scope(target_user))]
                scope_dirs = [d for d in candidate_scope_dirs if d.is_dir()]
            else:
                scope_dirs = sorted(d for d in lce_root.iterdir() if d.is_dir())

            for sdir in scope_dirs:
                lines_db = sdir / "lines.sqlite"
                if lines_db.is_file():
                    lconn = _connect_ro(lines_db)
                    try:
                        if _table_exists(lconn, "lines"):
                            lines_count += int(
                                lconn.execute("SELECT COUNT(*) FROM lines").fetchone()[0]
                            )
                        scope_nodes: set[str] = set()
                        if _table_exists(lconn, "line_nodes"):
                            for (nid,) in lconn.execute("SELECT node_id FROM line_nodes"):
                                scope_nodes.add(str(nid))
                            nodes_count += len(scope_nodes)
                        scope_edges: set[tuple[str, str]] = set()
                        if _table_exists(lconn, "line_edges"):
                            for parent_id, child_id, kind in lconn.execute(
                                "SELECT parent_node_id, child_node_id, kind FROM line_edges"
                            ):
                                rel = str(kind)
                                edges_by_relation[rel] = edges_by_relation.get(rel, 0) + 1
                                a, b = str(parent_id), str(child_id)
                                if a != b:
                                    scope_edges.add((a, b) if a < b else (b, a))
                        if scope_nodes:
                            comps = _connected_components(scope_nodes, scope_edges)
                            max_c = max((len(c) for c in comps), default=0)
                            if max_c > largest_component_nodes:
                                largest_component_nodes = max_c
                    finally:
                        lconn.close()

                tense_db = sdir / "tense.sqlite"
                if tense_db.is_file():
                    tconn = _connect_ro(tense_db)
                    try:
                        if _table_exists(tconn, "forgotten"):
                            f_cols = _table_columns(tconn, "forgotten")
                            if "unforgotten_at" in f_cols:
                                act_f = int(
                                    tconn.execute(
                                        "SELECT COUNT(*) FROM forgotten "
                                        "WHERE unforgotten_at IS NULL"
                                    ).fetchone()[0]
                                )
                                res_f = int(
                                    tconn.execute(
                                        "SELECT COUNT(*) FROM forgotten "
                                        "WHERE unforgotten_at IS NOT NULL"
                                    ).fetchone()[0]
                                )
                                active_forgotten_edges += act_f
                                restored_forgotten_edges += res_f
                            else:
                                act_f = int(
                                    tconn.execute("SELECT COUNT(*) FROM forgotten").fetchone()[0]
                                )
                                active_forgotten_edges += act_f
                    finally:
                        tconn.close()

        _ = store_idx  # loop index kept for clarity

    stretch_sizes.sort()
    stretch_count = len(stretch_sizes)
    if stretch_count == 0:
        sbs_per_stretch = {"min": 0, "p50": 0.0, "p90": 0.0, "max": 0, "mean": 0.0}
        giant_count = 0
        singleton_count = 0
    else:
        sbs_per_stretch = {
            "min": int(stretch_sizes[0]),
            "p50": round(_percentile(stretch_sizes, 0.50), 4),
            "p90": round(_percentile(stretch_sizes, 0.90), 4),
            "max": int(stretch_sizes[-1]),
            "mean": round(sum(stretch_sizes) / stretch_count, 4),
        }
        giant_count = sum(1 for s in stretch_sizes if s > 12)
        singleton_count = sum(1 for s in stretch_sizes if s == 1)

    return {
        "data_dir": str(root),
        "layout": layout,
        "user_id": target_user,
        "tenants_scanned": len(store_dirs),
        "overview": {
            "users_count": len(users),
            "requests_count": requests_count,
            "messages_count": messages_count,
            "windows_by_status": dict(sorted(windows_by_status.items())),
            "memories_total": memories_total,
            "memories_by_lifecycle": memories_by_lifecycle,
        },
        "stretches": {
            "stretch_count": stretch_count,
            "sbs_per_stretch": sbs_per_stretch,
            "giant_stretches_gt12": {
                "count": giant_count,
                "ratio": _ratio(giant_count, stretch_count),
            },
            "singleton_stretches": {
                "count": singleton_count,
                "ratio": _ratio(singleton_count, stretch_count),
            },
            "unthreaded_active_sbs": {
                "count": unthreaded_active_count,
                "ratio": _ratio(unthreaded_active_count, total_active_non_standing),
            },
        },
        "line_graph": {
            "lines_count": lines_count,
            "nodes_count": nodes_count,
            "edges_by_relation": dict(sorted(edges_by_relation.items())),
            "largest_component_nodes": largest_component_nodes,
        },
        "conflicts": {
            "components_total": conflict_components_total,
            "pair_components": conflict_pair_components,
            "multi_node_components": conflict_multi_node_components,
            "non_clique_components": conflict_non_clique_components,
        },
        "provenance_hygiene": {
            "multi_source_sbs": multi_source_sbs,
            "missing_own_pointer_sbs": missing_own_pointer_sbs,
            "dangling_source_refs": dangling_source_refs,
        },
        "forget_ledger": {
            "active_forgotten_edges": active_forgotten_edges,
            "restored_forgotten_edges": restored_forgotten_edges,
        },
    }
