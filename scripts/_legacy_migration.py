"""Zero-LLM migration & duplicate-span cleanup pipeline for TrueSpan v4.1+ SQLite stores.

Provides two production maintenance capabilities (strictly 0 external LLM calls):
1. ``cleanup_duplicate_spans``:
   Detects and physically removes duplicate spans keyed by
   ``(session_id, role, content_sha256)`` (e.g. sliding-window preflush pollution
   in a date range such as ``2026-12-15`` .. ``2026-12-19``), removing SBs whose
   bound spans are 100% duplicates, trimming mixed SBs to their surviving unique
   spans, repacking ``span_ord`` / ``sb_ord`` / ``embed_vectors.entity_ord``,
   recomputing ``token_df`` and ``corpus_mean_f32``, and verifying all 5 SQLite
   integrity invariants == 0.
2. ``migrate_mrmem_vector_to_truespan``:
   Read-only reads ``aml-compiled-v1`` entries from a legacy ``mrmem-vector``
   ``vectors.sqlite`` (``entries`` table, e.g. ``scope='xiyue-pi'``,
   ``collection='memory'``), losslessly merges unmigrated records into an
   existing or fresh TrueSpan SQLite store under ``mode='migration'`` and
   ``bind_origin='migration'`` with idempotent ledger + text/span dedup, and
   recomputes local vectors (e.g. ``BAAI/bge-small-zh-v1.5``) with 0 LLM calls.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from mr_mem_aml.truespan.engine import StoredSB, TrueSpanReadout, TrueSpanStore
from mr_mem_aml.truespan.segmenter import Span
from mr_mem_aml.truespan.service import span_content_sha256, span_dedup_key
from mr_mem_aml.truespan.storage_sqlite import SQLiteTrueSpanRepository

MIGRATION_LEDGER_META_KEY = "mrmem_vector_migration_ledger_json"


def _utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_iso_epoch(ts: str | None, *, end_of_day: bool = False) -> float | None:
    if not ts or not str(ts).strip():
        return None
    raw = str(ts).strip()
    if len(raw) == 10 and raw[4] == "-" and raw[7] == "-":
        raw = raw + ("T23:59:59+00:00" if end_of_day else "T00:00:00+00:00")
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.timestamp()


def _normalize_iso_utc(ts: str | None) -> str:
    if not ts or not str(ts).strip():
        return ""
    raw = str(ts).strip()
    if len(raw) == 10 and raw[4] == "-" and raw[7] == "-":
        return f"{raw}T00:00:00Z"
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return raw
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _connect_readonly(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=10.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only = ON;")
    return conn


def _read_migration_ledger(conn: sqlite3.Connection) -> dict[str, dict[str, Any]]:
    row = conn.execute(
        "SELECT meta_value FROM schema_meta WHERE meta_key = ?;",
        (MIGRATION_LEDGER_META_KEY,),
    ).fetchone()
    if row is None or not row["meta_value"]:
        return {}
    try:
        data = json.loads(str(row["meta_value"]))
    except json.JSONDecodeError:
        return {}
    if not isinstance(data, dict):
        return {}
    return {str(k): v for k, v in data.items() if isinstance(v, dict)}


def _write_migration_ledger(conn: sqlite3.Connection, ledger: dict[str, dict[str, Any]]) -> None:
    now = _utc_now_iso()
    conn.execute(
        "INSERT OR REPLACE INTO schema_meta(meta_key, meta_value, meta_blob, updated_at) "
        "VALUES (?, ?, NULL, ?);",
        (
            MIGRATION_LEDGER_META_KEY,
            json.dumps(ledger, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
            now,
        ),
    )


def read_mrmem_vector_entries(
    vector_db: str | Path,
    *,
    scope: str | None = "xiyue-pi",
    collection: str | None = "memory",
    allowed_kinds: Sequence[str] = ("aml-compiled-v1",),
    since_ts: str | None = None,
    until_ts: str | None = None,
    source_db: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Read deduplicated entries read-only from legacy ``mrmem-vector`` ``vectors.sqlite``.

    Deduplicates multi-embedding-space rows by ``(scope, collection, id)``, filters by
    ``scope``, ``collection``, ``metadata.kind``, and optional ``[since_ts, until_ts]``
    window, and returns chronologically ordered records (dated entries first, undated last).
    """
    db_path = Path(vector_db).expanduser().resolve()
    if not db_path.is_file():
        raise FileNotFoundError(f"mrmem-vector SQLite database not found: {db_path}")

    src_conn: sqlite3.Connection | None = None
    if source_db is not None:
        src_path = Path(source_db).expanduser().resolve()
        if not src_path.is_file():
            raise FileNotFoundError(f"Optional source messages database not found: {src_path}")
        src_conn = _connect_readonly(src_path)

    since_ep = _parse_iso_epoch(since_ts, end_of_day=False)
    until_ep = _parse_iso_epoch(until_ts, end_of_day=True)
    kind_set = {str(k).strip() for k in allowed_kinds if str(k).strip()}

    where_clauses: list[str] = []
    params: list[Any] = []
    if scope is not None and str(scope).strip():
        where_clauses.append("scope = ?")
        params.append(str(scope).strip())
    if collection is not None and str(collection).strip():
        where_clauses.append("collection = ?")
        params.append(str(collection).strip())
    where_sql = (" WHERE " + " AND ".join(where_clauses)) if where_clauses else ""

    seen: set[tuple[str, str, str]] = set()
    records: list[dict[str, Any]] = []
    conn = _connect_readonly(db_path)
    try:
        sql = (
            f"SELECT scope, collection, id, metadata FROM entries{where_sql} "
            "ORDER BY scope, collection, id;"
        )
        for row in conn.execute(sql, params):
            sc = str(row["scope"] or "").strip()
            col = str(row["collection"] or "").strip()
            raw_id = str(row["id"] or "").strip()
            key = (sc, col, raw_id)
            if not raw_id or key in seen:
                continue
            seen.add(key)

            raw_meta = row["metadata"]
            if not isinstance(raw_meta, str) or not raw_meta.strip():
                continue
            try:
                meta = json.loads(raw_meta)
            except json.JSONDecodeError:
                continue
            if not isinstance(meta, dict):
                continue

            kind = str(meta.get("kind") or "").strip()
            if kind_set and kind not in kind_set:
                continue

            text = str(meta.get("text") or "").strip()
            if not text:
                continue

            occ_raw = meta.get("occurred_at")
            occ_iso = _normalize_iso_utc(str(occ_raw)) if occ_raw else ""
            occ_ep = _parse_iso_epoch(occ_iso)
            if since_ep is not None and (occ_ep is None or occ_ep < since_ep):
                continue
            if until_ep is not None and (occ_ep is None or occ_ep > until_ep):
                continue

            note = meta.get("note") if isinstance(meta.get("note"), dict) else {}
            sources = [s for s in (meta.get("sources") or []) if isinstance(s, dict)]

            session_id = ""
            source_namespace = ""
            record_id = ""
            fingerprint = ""
            for s in sources:
                if (
                    not session_id
                    and isinstance(s.get("session_id"), str)
                    and s["session_id"].strip()
                ):
                    session_id = s["session_id"].strip()
                if (
                    not source_namespace
                    and isinstance(s.get("source_namespace"), str)
                    and s["source_namespace"].strip()
                ):
                    source_namespace = s["source_namespace"].strip()
                if not record_id and isinstance(s.get("record_id"), str) and s["record_id"].strip():
                    record_id = s["record_id"].strip()
                if (
                    not fingerprint
                    and isinstance(s.get("fingerprint"), str)
                    and s["fingerprint"].strip()
                ):
                    fingerprint = s["fingerprint"].strip()
            if not session_id:
                session_id = f"legacy:{sc}/{col}"

            raw_quote: str | None = None
            raw_role = "user"
            if src_conn is not None and record_id:
                srow = src_conn.execute(
                    "SELECT role, content FROM messages WHERE record_id = ? LIMIT 1;",
                    (record_id,),
                ).fetchone()
                if (
                    srow is not None
                    and isinstance(srow["content"], str)
                    and srow["content"].strip()
                ):
                    cand_content = srow["content"]
                    cand_sha = hashlib.sha256(cand_content.encode("utf-8")).hexdigest()
                    if not fingerprint or cand_sha == fingerprint:
                        raw_quote = cand_content.strip()
                        r_val = str(srow["role"] or "user").strip()
                        if r_val in ("user", "assistant", "system", "tool"):
                            raw_role = r_val

            raw_facets: list[str] = []
            for fc in (meta.get("facets") or note.get("facets") or ()):
                f_s = str(fc).strip()
                if f_s and f_s not in raw_facets:
                    raw_facets.append(f_s)
            facets = raw_facets[:2]

            records.append(
                {
                    "ledger_key": f"{sc}|{col}|{raw_id}",
                    "scope": sc,
                    "collection": col,
                    "raw_id": raw_id,
                    "kind": kind,
                    "text": text,
                    "span_text": raw_quote if raw_quote is not None else text,
                    "span_role": raw_role,
                    "occurred_at": occ_iso,
                    "standing": bool(note.get("standing") is True),
                    "status": str(note.get("status") or "").strip(),
                    "session_id": session_id,
                    "source_namespace": source_namespace,
                    "facets": facets,
                    "sources": sources,
                }
            )
    finally:
        conn.close()
        if src_conn is not None:
            src_conn.close()

    dated = [r for r in records if r["occurred_at"]]
    undated = [r for r in records if not r["occurred_at"]]
    dated.sort(key=lambda r: (r["occurred_at"], r["scope"], r["collection"], r["raw_id"]))
    undated.sort(key=lambda r: (r["scope"], r["collection"], r["raw_id"]))
    return dated + undated


def _build_store_from_conn(conn: sqlite3.Connection) -> TrueSpanStore:
    store = TrueSpanStore()
    for r in conn.execute("SELECT * FROM spans ORDER BY span_ord ASC;").fetchall():
        sp = Span(
            span_id=str(r["span_id"]),
            msg_id=str(r["msg_id"]),
            msg_idx=int(r["msg_idx"]),
            part_idx=int(r["part_idx"]),
            session_id=str(r["session_id"]),
            role=str(r["role"]),
            speaker=str(r["speaker"]),
            timestamp=str(r["timestamp"]),
            kind=str(r["kind"]),
            full_text=str(r["full_text"]),
            source_kind=str(r["source_kind"]),
        )
        store.spans.append(sp)
        store.span_by_id[sp.span_id] = sp
        if int(r["is_noop"]) == 1:
            store.noop_span_ids.add(sp.span_id)
        if int(r["is_sealed"]) == 1:
            store.sealed_span_ids.add(sp.span_id)

    binds_by_sb: dict[str, list[str]] = defaultdict(list)
    for r in conn.execute(
        "SELECT global_id, span_id FROM sb_span_bindings ORDER BY global_id, bind_ord ASC;"
    ).fetchall():
        binds_by_sb[str(r["global_id"])].append(str(r["span_id"]))

    facets_by_sb: dict[str, list[str]] = defaultdict(list)
    for r in conn.execute(
        "SELECT global_id, facet_label FROM sb_facets ORDER BY global_id, facet_ord ASC;"
    ).fetchall():
        facets_by_sb[str(r["global_id"])].append(str(r["facet_label"]))

    for r in conn.execute("SELECT * FROM semantic_blocks ORDER BY sb_ord ASC;").fetchall():
        gid = str(r["global_id"])
        sb = StoredSB(
            global_id=gid,
            session_id=str(r["session_id"]),
            spans=binds_by_sb.get(gid, []),
            text=str(r["text"]),
            timestamp=str(r["timestamp"]),
            standing=bool(int(r["standing"]) == 1),
            facets=facets_by_sb.get(gid, []),
            lifecycle=str(r["lifecycle"]),
            occurred_at_hint=(
                str(r["occurred_at_hint"]) if r["occurred_at_hint"] is not None else None
            ),
            compile_profile=str(r["compile_profile"]),
        )
        store.blocks.append(sb)
        store.block_by_id[gid] = sb
    return store


def _verify_integrity_on_conn(conn: sqlite3.Connection) -> dict[str, int]:
    queries = {
        "leaked_active_bindings": """
            SELECT COUNT(*) AS c
            FROM sb_span_bindings b
            JOIN semantic_blocks sb ON sb.global_id = b.global_id
            JOIN spans sp ON sp.span_id = b.span_id
            WHERE sb.lifecycle = 'active' AND (sp.is_sealed = 1 OR sp.is_noop = 1);
        """,
        "oversized_atomic_sbs": """
            SELECT COUNT(*) AS c
            FROM (
                SELECT sb.global_id, COUNT(b.span_id) AS cnt
                FROM semantic_blocks sb
                JOIN sb_span_bindings b ON b.global_id = sb.global_id
                WHERE sb.compile_profile IN ('work', 'companion')
                GROUP BY sb.global_id
                HAVING cnt > 16
            );
        """,
        "illegal_self_loops": """
            SELECT COUNT(*) AS c
            FROM governance_edges
            WHERE src_id = dst_id
              AND edge_kind IN ('after', 'updates', 'contradicts', 'stage_d_sibling');
        """,
        "updates_contradicts_collision": """
            SELECT COUNT(*) AS c
            FROM governance_edges e1
            JOIN governance_edges e2
              ON ((e1.src_id = e2.src_id AND e1.dst_id = e2.dst_id)
                  OR (e1.src_id = e2.dst_id AND e1.dst_id = e2.src_id))
            WHERE e1.edge_kind = 'contradicts' AND e2.edge_kind = 'updates';
        """,
        "corrupted_vector_blobs": """
            SELECT COUNT(*) AS c
            FROM embed_vectors
            WHERE length(vec_f32) <> (dim * 4);
        """,
    }
    res = {name: int(conn.execute(sql).fetchone()["c"]) for name, sql in queries.items()}
    violations = {k: v for k, v in res.items() if v != 0}
    if violations:
        raise AssertionError(f"SQLite storage invariant violation(s): {violations}")
    return res


def _load_target_readonly(
    target_path: Path,
) -> tuple[
    TrueSpanStore,
    dict[str, dict[str, Any]],
    dict[str, dict[str, str]],
    dict[str, Any],
    dict[str, int],
]:
    """Inspect an existing TrueSpan SQLite store strictly read-only without mutating bytes."""
    conn = _connect_readonly(target_path)
    try:
        store = _build_store_from_conn(conn)
        ledger = _read_migration_ledger(conn)
        scope_idx = SQLiteTrueSpanRepository.read_scope_index(conn)
        rt_row = conn.execute(
            "SELECT meta_value FROM schema_meta WHERE meta_key = 'runtime_config_json';"
        ).fetchone()
        rt_cfg = (
            json.loads(str(rt_row["meta_value"]))
            if (rt_row is not None and rt_row["meta_value"])
            else {}
        )
        integrity = _verify_integrity_on_conn(conn)
        return store, ledger, scope_idx, rt_cfg, integrity
    finally:
        conn.close()


def cleanup_duplicate_spans(
    repo: SQLiteTrueSpanRepository | str | Path,
    *,
    since_ts: str | None = None,
    until_ts: str | None = None,
    session_ids: Sequence[str] | None = None,
    dry_run: bool = False,
    vacuum: bool = False,
) -> dict[str, Any]:
    """Physically remove duplicate ``(session_id, role, content_sha256)`` spans and duplicate SBs.

    Preserves the earliest canonical span for every ``(session_id, role, content_sha256)``,
    protects ``forgets`` command blocks so forgotten memories are never unsealed, trims mixed
    SBs to their surviving unique spans, repacks ``span_ord`` / ``sb_ord`` / ``embed_vectors``,
    recomputes ``token_df`` and ``corpus_mean_f32``, and verifies all 5 SQLite invariants == 0.
    """
    t0 = time.monotonic()
    target_repo: SQLiteTrueSpanRepository | None = None
    ro_integrity: dict[str, int] | None = None
    if isinstance(repo, SQLiteTrueSpanRepository):
        target_repo = repo
        db_path = repo.db_path
        store, _ = target_repo.load_store()
    else:
        db_path = Path(repo).expanduser().resolve()
        if dry_run:
            if db_path.is_file():
                store, _, _, _, ro_integrity = _load_target_readonly(db_path)
            else:
                store = TrueSpanStore()
                ro_integrity = {
                    "leaked_active_bindings": 0,
                    "oversized_atomic_sbs": 0,
                    "illegal_self_loops": 0,
                    "updates_contradicts_collision": 0,
                    "corrupted_vector_blobs": 0,
                }
        else:
            target_repo = SQLiteTrueSpanRepository(db_path)
            store, _ = target_repo.load_store()

    since_ep = _parse_iso_epoch(since_ts, end_of_day=False)
    until_ep = _parse_iso_epoch(until_ts, end_of_day=True)
    sess_filter = (
        {str(s).strip() for s in session_ids if str(s).strip()}
        if session_ids is not None
        else None
    )

    # Protect spans bound to forget-directive SBs so tombstone sealing is never weakened
    protected_span_ids: set[str] = set()
    for b in store.blocks:
        if b.forgets:
            protected_span_ids.update(b.spans)

    canonical_by_key: dict[tuple[str, str, str], Span] = {}
    dup_to_canon: dict[str, str] = {}
    sample_duplicates: list[dict[str, str]] = []

    for sp in store.spans:
        key = span_dedup_key(sp.session_id, sp.role, sp.full_text)
        canon = canonical_by_key.get(key)
        if canon is None:
            canonical_by_key[key] = sp
            continue
        if sp.span_id in protected_span_ids:
            continue
        if sess_filter is not None and sp.session_id not in sess_filter:
            continue
        if since_ep is not None or until_ep is not None:
            sp_ep = _parse_iso_epoch(sp.timestamp)
            if sp_ep is None:
                continue
            if since_ep is not None and sp_ep < since_ep:
                continue
            if until_ep is not None and sp_ep > until_ep:
                continue
        dup_to_canon[sp.span_id] = canon.span_id
        if len(sample_duplicates) < 10:
            sample_duplicates.append(
                {
                    "duplicate_span_id": sp.span_id,
                    "canonical_span_id": canon.span_id,
                    "session_id": sp.session_id,
                    "role": sp.role,
                    "timestamp": sp.timestamp,
                }
            )

    dup_span_ids = set(dup_to_canon.keys())
    removed_sb_ids: set[str] = set()
    trimmed_sbs: dict[str, list[str]] = {}

    for b in store.blocks:
        if b.forgets:
            continue
        removed_in_b = [sid for sid in b.spans if sid in dup_span_ids]
        if not removed_in_b:
            continue
        surviving_in_b = [sid for sid in b.spans if sid not in dup_span_ids]
        if not surviving_in_b:
            removed_sb_ids.add(b.global_id)
        else:
            trimmed_sbs[b.global_id] = surviving_in_b

    if dry_run or not dup_span_ids:
        integrity = (
            ro_integrity
            if ro_integrity is not None
            else (target_repo.verify_integrity() if target_repo is not None else {})
        )
        return {
            "dry_run": bool(dry_run),
            "sqlite_path": str(db_path),
            "since_ts": since_ts,
            "until_ts": until_ts,
            "spans_before": len(store.spans),
            "sbs_before": len(store.blocks),
            "duplicate_spans_removed": len(dup_span_ids),
            "duplicate_sbs_removed": len(removed_sb_ids),
            "trimmed_sbs": len(trimmed_sbs),
            "remaining_spans": len(store.spans) - len(dup_span_ids),
            "remaining_sbs": len(store.blocks) - len(removed_sb_ids),
            "sample_duplicates": sample_duplicates,
            "llm_calls": 0,
            "integrity": integrity,
            "integrity_ok": sum(integrity.values()) == 0,
            "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1),
        }
    assert target_repo is not None

    now = _utc_now_iso()
    dedup_sha = hashlib.sha256(
        json.dumps(
            {
                "op": "cleanup_duplicate_spans",
                "dup_spans": sorted(dup_span_ids),
                "removed_sbs": sorted(removed_sb_ids),
                "trimmed_sbs": sorted(trimmed_sbs.keys()),
                "ts": now,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()

    # Build transitive after-predecessor bridge map before deleting duplicate SBs
    after_preds_by_sb = {b.global_id: list(b.after) for b in store.blocks}

    def _surviving_after_ancestors(start_id: str) -> list[str]:
        found: list[str] = []
        visited = {start_id}
        stack = list(after_preds_by_sb.get(start_id, ()))
        while stack:
            cur = stack.pop(0)
            if cur in visited:
                continue
            visited.add(cur)
            if cur not in removed_sb_ids:
                if cur not in found:
                    found.append(cur)
            else:
                stack.extend(after_preds_by_sb.get(cur, ()))
        return found

    with target_repo.write_transaction() as conn:
        # Preserve sealing if any duplicate span was sealed
        for d_sid, c_sid in dup_to_canon.items():
            if d_sid in store.sealed_span_ids:
                conn.execute("UPDATE spans SET is_sealed = 1 WHERE span_id = ?;", (c_sid,))

        # Bridge surviving SBs whose after-edge pointed to a removed duplicate SB
        if removed_sb_ids:
            for b in store.blocks:
                if b.global_id in removed_sb_ids:
                    continue
                if not any(dst in removed_sb_ids for dst in b.after):
                    continue
                new_after: list[str] = []
                for dst in b.after:
                    if dst not in removed_sb_ids:
                        if dst != b.global_id and dst not in new_after:
                            new_after.append(dst)
                    else:
                        for anc in _surviving_after_ancestors(dst):
                            if anc != b.global_id and anc not in new_after:
                                new_after.append(anc)
                conn.execute(
                    "DELETE FROM governance_edges WHERE src_id = ? AND edge_kind = 'after';",
                    (b.global_id,),
                )
                for e_ord, dst in enumerate(new_after):
                    conn.execute(
                        "INSERT OR IGNORE INTO governance_edges"
                        "(src_id, dst_id, edge_kind, edge_ord, origin, created_at) "
                        "VALUES (?, ?, 'after', ?, 'migration', ?);",
                        (b.global_id, dst, e_ord, now),
                    )

        # Delete fully-duplicate SBs (cascades sb_span_bindings, sb_facets, governance_edges)
        if removed_sb_ids:
            for gid in sorted(removed_sb_ids):
                conn.execute("DELETE FROM semantic_blocks WHERE global_id = ?;", (gid,))
                conn.execute(
                    "DELETE FROM embed_vectors WHERE entity_kind = 'sb' AND entity_id = ?;",
                    (gid,),
                )

        # Trim mixed SBs' bindings and re-pack bind_ord
        for gid, surviving_sids in trimmed_sbs.items():
            conn.execute("DELETE FROM sb_span_bindings WHERE global_id = ?;", (gid,))
            for b_ord, sid in enumerate(surviving_sids):
                conn.execute(
                    "INSERT INTO sb_span_bindings(global_id, span_id, bind_ord, bind_origin) "
                    "VALUES (?, ?, ?, 'migration');",
                    (gid, sid, b_ord),
                )

        # Delete duplicate spans and their embed_vectors
        for sid in sorted(dup_span_ids):
            conn.execute("DELETE FROM spans WHERE span_id = ?;", (sid,))
            conn.execute(
                "DELETE FROM embed_vectors WHERE entity_kind = 'span' AND entity_id = ?;",
                (sid,),
            )

        # Repack span_ord (0..N-1) without UNIQUE collisions and align embed_vectors.entity_ord
        surv_span_rows = conn.execute(
            "SELECT span_id FROM spans ORDER BY span_ord ASC;"
        ).fetchall()
        conn.execute("UPDATE spans SET span_ord = -(span_ord + 1);")
        for new_ord, r in enumerate(surv_span_rows):
            sid = str(r["span_id"])
            conn.execute("UPDATE spans SET span_ord = ? WHERE span_id = ?;", (new_ord, sid))
            conn.execute(
                "UPDATE embed_vectors SET entity_ord = ? "
                "WHERE entity_kind = 'span' AND entity_id = ?;",
                (new_ord, sid),
            )

        # Repack sb_ord (0..M-1) without UNIQUE collisions and align embed_vectors.entity_ord
        surv_sb_rows = conn.execute(
            "SELECT global_id FROM semantic_blocks ORDER BY sb_ord ASC;"
        ).fetchall()
        conn.execute("UPDATE semantic_blocks SET sb_ord = -(sb_ord + 1);")
        for new_ord, r in enumerate(surv_sb_rows):
            gid = str(r["global_id"])
            conn.execute(
                "UPDATE semantic_blocks SET sb_ord = ? WHERE global_id = ?;",
                (new_ord, gid),
            )
            conn.execute(
                "UPDATE embed_vectors SET entity_ord = ? "
                "WHERE entity_kind = 'sb' AND entity_id = ?;",
                (new_ord, gid),
            )

        # Clean scope index
        scope_idx = SQLiteTrueSpanRepository.read_scope_index(conn)
        if scope_idx:
            changed_sc = False
            for sid in dup_span_ids:
                if sid in scope_idx:
                    scope_idx.pop(sid, None)
                    changed_sc = True
            if changed_sc:
                SQLiteTrueSpanRepository.write_scope_index(conn, scope_idx)

        # Clean session_frontiers references to deleted SBs/spans
        for fr in conn.execute("SELECT * FROM session_frontiers;").fetchall():
            f_sid = str(fr["session_id"])
            open_ids = [
                x for x in json.loads(fr["open_frontier_ids_json"]) if x not in removed_sb_ids
            ]
            rolled_ids = [
                x for x in json.loads(fr["rolled_over_ids_json"]) if x not in removed_sb_ids
            ]
            pend_ids = [
                x for x in json.loads(fr["pending_span_ids_json"]) if x not in dup_span_ids
            ]
            conn.execute(
                "UPDATE session_frontiers SET open_frontier_ids_json = ?, "
                "rolled_over_ids_json = ?, pending_span_ids_json = ?, updated_at = ? "
                "WHERE session_id = ?;",
                (
                    json.dumps(open_ids, ensure_ascii=False),
                    json.dumps(rolled_ids, ensure_ascii=False),
                    json.dumps(pend_ids, ensure_ascii=False),
                    now,
                    f_sid,
                ),
            )

        # Record audit window commit in migration mode
        prof_row = conn.execute(
            "SELECT meta_value FROM schema_meta WHERE meta_key = 'runtime_config_json';"
        ).fetchone()
        rt_prof = "companion"
        if prof_row and prof_row["meta_value"]:
            try:
                rt_prof = str(
                    json.loads(str(prof_row["meta_value"])).get("compile_profile") or "companion"
                )
            except json.JSONDecodeError:
                pass
        conn.execute(
            """
            INSERT INTO window_commits(
                window_id, window_sha256, mode, compile_profile, span_count,
                touched_sb_ids_json, noop_span_ids_json, raw_compiler_response, committed_at
            ) VALUES (?, ?, 'migration', ?, 0, ?, '[]', '', ?);
            """,
            (
                f"W_DEDUP_{dedup_sha[:12]}",
                dedup_sha,
                rt_prof,
                json.dumps(sorted(trimmed_sbs.keys()), ensure_ascii=False),
                now,
            ),
        )

        # Recompute corpus stats (token_df + corpus_mean_f32)
        updated_store = _build_store_from_conn(conn)
        SQLiteTrueSpanRepository.recompute_corpus_stats(conn, updated_store)

    if vacuum:
        target_repo.checkpoint_truncate(vacuum=True)
    integrity = target_repo.verify_integrity()
    return {
        "dry_run": False,
        "sqlite_path": str(target_repo.db_path),
        "since_ts": since_ts,
        "until_ts": until_ts,
        "spans_before": len(store.spans),
        "sbs_before": len(store.blocks),
        "duplicate_spans_removed": len(dup_span_ids),
        "duplicate_sbs_removed": len(removed_sb_ids),
        "trimmed_sbs": len(trimmed_sbs),
        "remaining_spans": len(store.spans) - len(dup_span_ids),
        "remaining_sbs": len(store.blocks) - len(removed_sb_ids),
        "sample_duplicates": sample_duplicates,
        "llm_calls": 0,
        "integrity": integrity,
        "integrity_ok": sum(integrity.values()) == 0,
        "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1),
    }


def migrate_mrmem_vector_to_truespan(
    vector_db: str | Path,
    target_repo: SQLiteTrueSpanRepository | str | Path,
    *,
    scope: str | None = "xiyue-pi",
    collection: str | None = "memory",
    allowed_kinds: Sequence[str] = ("aml-compiled-v1",),
    since_ts: str | None = None,
    until_ts: str | None = None,
    source_db: str | Path | None = None,
    compile_profile: str | None = None,
    target_user_id: str | None = None,
    target_scope: str | None = None,
    dedup_by_sb_text: bool = True,
    cleanup_dups_since: str | None = None,
    cleanup_dups_until: str | None = None,
    cleanup_all_dups: bool = False,
    encode_fn: Callable[[list[str]], np.ndarray] | None = None,
    encoder_id: str | None = None,
    reembed_all: bool = True,
    batch_size: int = 512,
    backup_path: str | Path | None = None,
    dry_run: bool = False,
    vacuum: bool = False,
) -> dict[str, Any]:
    """Formal zero-LLM migration/backflow pipeline from legacy ``mrmem-vector`` into TrueSpan.

    Executes up to 4 strictly zero-LLM stages:
    1. Optional atomic ``VACUUM INTO`` backup snapshot of ``target_repo``.
    2. Optional duplicate-span cleanup in ``target_repo`` (e.g. sliding-window pollution).
    3. Idempotent lossless backflow of ``aml-compiled-v1`` entries from read-only ``vector_db``
       under ``window_commits.mode='migration'`` and ``sb_span_bindings.bind_origin='migration'``.
    4. Optional local vector recomputation (e.g. ``BAAI/bge-small-zh-v1.5``) + 5-invariant audit.
    """
    t0 = time.monotonic()
    repo: SQLiteTrueSpanRepository | None = None
    if isinstance(target_repo, SQLiteTrueSpanRepository):
        repo = target_repo
        target_db_path = repo.db_path
    else:
        target_db_path = Path(target_repo).expanduser().resolve()
        if not dry_run:
            repo = SQLiteTrueSpanRepository(
                target_db_path,
                encoder_id=encoder_id or "BAAI/bge-small-zh-v1.5",
            )

    backup_written: str | None = None
    if backup_path is not None and not dry_run:
        assert repo is not None
        backup_written = str(repo.backup_snapshot(backup_path))

    # Stage 1: Optional duplicate-span cleanup on target store
    cleanup_report: dict[str, Any] | None = None
    if cleanup_all_dups or cleanup_dups_since is not None or cleanup_dups_until is not None:
        cleanup_report = cleanup_duplicate_spans(
            repo if repo is not None else target_db_path,
            since_ts=None if cleanup_all_dups else cleanup_dups_since,
            until_ts=None if cleanup_all_dups else cleanup_dups_until,
            dry_run=dry_run,
            vacuum=False,
        )

    # Stage 2: Read legacy aml-compiled-v1 entries strictly read-only
    source_entries = read_mrmem_vector_entries(
        vector_db,
        scope=scope,
        collection=collection,
        allowed_kinds=allowed_kinds,
        since_ts=since_ts,
        until_ts=until_ts,
        source_db=source_db,
    )

    # Stage 3: Compute idempotent diff against target store
    ro_integrity: dict[str, int] | None = None
    if repo is not None:
        store, _ = repo.load_store()
        conn_ro = repo._connect()
        try:
            ledger = _read_migration_ledger(conn_ro)
            existing_scope_idx = SQLiteTrueSpanRepository.read_scope_index(conn_ro)
            rt_row = conn_ro.execute(
                "SELECT meta_value FROM schema_meta WHERE meta_key = 'runtime_config_json';"
            ).fetchone()
            rt_cfg = (
                json.loads(str(rt_row["meta_value"]))
                if (rt_row is not None and rt_row["meta_value"])
                else {}
            )
        finally:
            conn_ro.close()
    elif target_db_path.is_file():
        store, ledger, existing_scope_idx, rt_cfg, ro_integrity = _load_target_readonly(
            target_db_path
        )
    else:
        store = TrueSpanStore()
        ledger = {}
        existing_scope_idx = {}
        rt_cfg = {}
        ro_integrity = {
            "leaked_active_bindings": 0,
            "oversized_atomic_sbs": 0,
            "illegal_self_loops": 0,
            "updates_contradicts_collision": 0,
            "corrupted_vector_blobs": 0,
        }

    eff_profile = (
        str(compile_profile).strip()
        if (compile_profile is not None and str(compile_profile).strip())
        else str(rt_cfg.get("compile_profile") or "companion").strip()
    )
    if eff_profile not in ("work", "companion", "legacy"):
        eff_profile = "legacy"

    existing_span_keys: set[tuple[str, str, str]] = {
        span_dedup_key(sp.session_id, sp.role, sp.full_text) for sp in store.spans
    }
    existing_sb_text_shas: set[str] = {
        span_content_sha256(b.text) for b in store.blocks if b.lifecycle == "active"
    }

    staged: list[dict[str, Any]] = []
    skipped_already_migrated = 0
    skipped_existing_sb_text = 0
    skipped_existing_span = 0
    seen_batch_sb_shas: set[str] = set()
    seen_batch_span_keys: set[tuple[str, str, str]] = set()

    for rec in source_entries:
        lkey = str(rec["ledger_key"])
        if lkey in ledger:
            skipped_already_migrated += 1
            continue
        sb_sha = span_content_sha256(rec["text"])
        if dedup_by_sb_text and (sb_sha in existing_sb_text_shas or sb_sha in seen_batch_sb_shas):
            skipped_existing_sb_text += 1
            continue
        sp_key = span_dedup_key(rec["session_id"], rec["span_role"], rec["span_text"])
        if sp_key in existing_span_keys or sp_key in seen_batch_span_keys:
            skipped_existing_span += 1
            continue
        seen_batch_sb_shas.add(sb_sha)
        seen_batch_span_keys.add(sp_key)
        staged.append(rec)

    if dry_run:
        integrity = (
            ro_integrity
            if ro_integrity is not None
            else (repo.verify_integrity() if repo is not None else {})
        )
        return {
            "dry_run": True,
            "vector_db": str(Path(vector_db).expanduser().resolve()),
            "target_sqlite": str(target_db_path),
            "scope": scope,
            "collection": collection,
            "compile_profile": eff_profile,
            "source_entries_total": len(source_entries),
            "migrated_count": len(staged),
            "skipped_already_migrated": skipped_already_migrated,
            "skipped_existing_sb_text": skipped_existing_sb_text,
            "skipped_existing_span": skipped_existing_span,
            "cleanup_report": cleanup_report,
            "reembed_report": None,
            "llm_calls": 0,
            "integrity": integrity,
            "integrity_ok": sum(integrity.values()) == 0,
            "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1),
        }
    assert repo is not None

    # Stage 4: Atomic migration commit (mode='migration', bind_origin='migration')
    migrated_spans: list[Span] = []
    migrated_sbs: list[StoredSB] = []
    window_id = ""
    if staged:
        now = _utc_now_iso()
        batch_sha = hashlib.sha256(
            json.dumps(
                {
                    "op": "migrate_mrmem_vector_to_truespan",
                    "scope": scope,
                    "collection": collection,
                    "keys": [r["ledger_key"] for r in staged],
                    "ts": now,
                },
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        window_id = f"W_MIGRATE_{batch_sha[:12]}"

        max_msg_idx = max((sp.msg_idx for sp in store.spans), default=0)
        max_sb_num = max(
            (
                int(b.global_id[1:])
                for b in store.blocks
                if b.global_id.startswith("N") and b.global_id[1:].isdigit()
            ),
            default=0,
        )
        base_span_ord = len(store.spans)
        base_sb_ord = len(store.blocks)

        # Infer default user_id/scope from scope_index when caller omitted explicit override
        eff_uid = target_user_id
        eff_sc = target_scope
        if eff_uid is None and existing_scope_idx:
            uid_counts = Counter(
                str(v.get("u") or "") for v in existing_scope_idx.values() if v.get("u")
            )
            if uid_counts:
                eff_uid = uid_counts.most_common(1)[0][0]
        if eff_sc is None and existing_scope_idx and eff_uid:
            sc_counts = Counter(
                str(v.get("sc") or "")
                for v in existing_scope_idx.values()
                if str(v.get("u") or "") == eff_uid
            )
            if sc_counts:
                eff_sc = sc_counts.most_common(1)[0][0]

        with repo.write_transaction() as conn:
            touched_ids: list[str] = []
            for idx, rec in enumerate(staged):
                msg_idx = max_msg_idx + 1 + idx
                msg_id = f"M{msg_idx}"
                span_id = f"{msg_id}.1"
                gid = f"N{max_sb_num + 1 + idx}"
                role_val = (
                    rec["span_role"]
                    if rec["span_role"] in ("user", "assistant", "system", "tool")
                    else "user"
                )
                speaker_val = (
                    "Statebar"
                    if rec["source_namespace"] == "statebar-state"
                    else ("User" if role_val == "user" else "Assistant")
                )
                span_txt = str(rec["span_text"])
                kind_val = "code" if span_txt.startswith("```") else "prose"
                sp = Span(
                    span_id=span_id,
                    msg_id=msg_id,
                    msg_idx=msg_idx,
                    part_idx=1,
                    session_id=str(rec["session_id"]),
                    role=role_val,
                    speaker=speaker_val,
                    timestamp=str(rec["occurred_at"]),
                    kind=kind_val,
                    full_text=span_txt,
                    source_kind="user_authored",
                )
                sb = StoredSB(
                    global_id=gid,
                    session_id=str(rec["session_id"]),
                    spans=[span_id],
                    text=str(rec["text"]),
                    timestamp=str(rec["occurred_at"]),
                    standing=bool(rec["standing"]),
                    facets=list(rec["facets"])[:2],
                    lifecycle="active",
                    occurred_at_hint=str(rec["occurred_at"]) or None,
                    compile_profile=eff_profile,
                )
                migrated_spans.append(sp)
                migrated_sbs.append(sb)
                touched_ids.append(gid)
                ledger[str(rec["ledger_key"])] = {
                    "sb_id": gid,
                    "span_id": span_id,
                    "text_sha256": span_content_sha256(sb.text),
                    "migrated_at": now,
                }

            conn.execute(
                """
                INSERT INTO window_commits(
                    window_id, window_sha256, mode, compile_profile, span_count,
                    touched_sb_ids_json, noop_span_ids_json, raw_compiler_response, committed_at
                ) VALUES (?, ?, 'migration', ?, ?, ?, '[]', '', ?);
                """,
                (
                    window_id,
                    batch_sha,
                    eff_profile,
                    len(migrated_spans),
                    json.dumps(touched_ids, ensure_ascii=False),
                    now,
                ),
            )

            for idx, (sp, sb) in enumerate(zip(migrated_spans, migrated_sbs, strict=True)):
                conn.execute(
                    """
                    INSERT INTO spans(
                        span_id, span_ord, msg_id, msg_idx, part_idx, session_id, role, speaker,
                        timestamp, kind, source_kind, full_text, is_noop, is_sealed, window_id
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 0, ?);
                    """,
                    (
                        sp.span_id,
                        base_span_ord + idx,
                        sp.msg_id,
                        sp.msg_idx,
                        sp.part_idx,
                        sp.session_id,
                        sp.role,
                        sp.speaker,
                        sp.timestamp,
                        sp.kind,
                        sp.source_kind,
                        sp.full_text,
                        window_id,
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO semantic_blocks(
                        global_id, sb_ord, session_id, text, timestamp, occurred_at_hint,
                        compile_profile, standing, lifecycle, created_window_id,
                        last_extended_window_id
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'active', ?, ?);
                    """,
                    (
                        sb.global_id,
                        base_sb_ord + idx,
                        sb.session_id,
                        sb.text,
                        sb.timestamp,
                        sb.occurred_at_hint,
                        sb.compile_profile,
                        1 if sb.standing else 0,
                        window_id,
                        window_id,
                    ),
                )
                conn.execute(
                    "INSERT INTO sb_span_bindings(global_id, span_id, bind_ord, bind_origin) "
                    "VALUES (?, ?, 0, 'migration');",
                    (sb.global_id, sp.span_id),
                )
                for f_ord, fc in enumerate(sb.facets):
                    conn.execute(
                        "INSERT INTO sb_facets(global_id, facet_ord, facet_label, raw_facet_label) "
                        "VALUES (?, ?, ?, ?);",
                        (sb.global_id, f_ord, fc, fc),
                    )

            # Update scope index if configured or already in use
            if eff_uid is not None or eff_sc is not None:
                s_idx = SQLiteTrueSpanRepository.read_scope_index(conn)
                for sp in migrated_spans:
                    s_idx[sp.span_id] = {"u": eff_uid or "default", "sc": eff_sc or ""}
                SQLiteTrueSpanRepository.write_scope_index(conn, s_idx)

            # Persist migration ledger & advance runtime_config_json.next_msg_idx
            _write_migration_ledger(conn, ledger)
            new_next_msg_idx = max(
                int(rt_cfg.get("next_msg_idx") or 0), max_msg_idx + len(staged) + 1
            )
            rt_cfg["next_msg_idx"] = new_next_msg_idx
            if not rt_cfg.get("compile_profile"):
                rt_cfg["compile_profile"] = eff_profile
            conn.execute(
                "INSERT OR REPLACE INTO schema_meta(meta_key, meta_value, meta_blob, updated_at) "
                "VALUES ('runtime_config_json', ?, NULL, ?);",
                (json.dumps(rt_cfg, ensure_ascii=False), now),
            )

            # If incremental embed (not reembed_all) and encode_fn given, encode only new rows here
            if encode_fn is not None and not reembed_all:
                sp_texts = [TrueSpanReadout._format_span_text(sp) for sp in migrated_spans]
                sb_texts = [TrueSpanReadout._format_sb_index_text(b) for b in migrated_sbs]
                bs = max(1, int(batch_size))

                def _batched(texts: list[str]) -> np.ndarray:
                    chunks = [
                        np.asarray(encode_fn(texts[i : i + bs]), dtype="<f4")
                        for i in range(0, len(texts), bs)
                    ]
                    return np.vstack(chunks)

                v_sp = _batched(sp_texts)
                v_sb = _batched(sb_texts)
                dim = int(v_sp.shape[1])
                for idx, (sp, fmt_t, vec) in enumerate(
                    zip(migrated_spans, sp_texts, v_sp, strict=True)
                ):
                    conn.execute(
                        "INSERT OR REPLACE INTO embed_vectors"
                        "(entity_kind, entity_id, entity_ord, dim, text_sha256, vec_f32) "
                        "VALUES ('span', ?, ?, ?, ?, ?);",
                        (
                            sp.span_id,
                            base_span_ord + idx,
                            dim,
                            hashlib.sha256(fmt_t.encode("utf-8")).hexdigest(),
                            vec.tobytes(),
                        ),
                    )
                for idx, (sb, fmt_t, vec) in enumerate(
                    zip(migrated_sbs, sb_texts, v_sb, strict=True)
                ):
                    conn.execute(
                        "INSERT OR REPLACE INTO embed_vectors"
                        "(entity_kind, entity_id, entity_ord, dim, text_sha256, vec_f32) "
                        "VALUES ('sb', ?, ?, ?, ?, ?);",
                        (
                            sb.global_id,
                            base_sb_ord + idx,
                            dim,
                            hashlib.sha256(fmt_t.encode("utf-8")).hexdigest(),
                            vec.tobytes(),
                        ),
                    )
                if encoder_id:
                    conn.execute(
                        "INSERT OR REPLACE INTO schema_meta"
                        "(meta_key, meta_value, meta_blob, updated_at) "
                        "VALUES ('encoder_id', ?, NULL, ?);",
                        (str(encoder_id), now),
                    )

            updated_store = _build_store_from_conn(conn)
            SQLiteTrueSpanRepository.recompute_corpus_stats(conn, updated_store)

    # Stage 5: Full local vector recomputation (e.g. BAAI/bge-small-zh-v1.5)
    reembed_report: dict[str, Any] | None = None
    if encode_fn is not None and reembed_all:
        eff_enc_id = encoder_id or repo.encoder_id or "BAAI/bge-small-zh-v1.5"
        reembed_report = repo.reembed_vectors(
            encode_fn,
            encoder_id=eff_enc_id,
            batch_size=batch_size,
        )

    if vacuum:
        repo.checkpoint_truncate(vacuum=True)

    integrity = repo.verify_integrity()
    return {
        "dry_run": False,
        "vector_db": str(Path(vector_db).expanduser().resolve()),
        "target_sqlite": str(repo.db_path),
        "backup_path": backup_written,
        "scope": scope,
        "collection": collection,
        "compile_profile": eff_profile,
        "window_id": window_id,
        "source_entries_total": len(source_entries),
        "migrated_count": len(migrated_sbs),
        "skipped_already_migrated": skipped_already_migrated,
        "skipped_existing_sb_text": skipped_existing_sb_text,
        "skipped_existing_span": skipped_existing_span,
        "cleanup_report": cleanup_report,
        "reembed_report": reembed_report,
        "llm_calls": 0,
        "integrity": integrity,
        "integrity_ok": sum(integrity.values()) == 0,
        "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1),
    }
