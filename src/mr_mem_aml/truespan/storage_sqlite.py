"""
Production SQLite WAL Persistence, Crash-Idempotent Window Commits, Compact Float32 Vector Slab & Gen-1 Zero-Downtime Migration (`v4.1.1`).

Implements the exact 9-table DDL and 5 invariant integrity checks specified in `docs/STORAGE_SCHEMA_AND_MIGRATION_V41.md`.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import threading
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from .contract import CompiledSB
from .engine import SpanAssetRef, StoredSB, TrueSpanReadout, TrueSpanStore, tokenize_mixed
from .runtime_modes import DynamicSessionRuntime
from .security import set_secure_permissions
from .segmenter import Span, segment_single_message

SCHEMA_VERSION = "v4.1.1"
log = logging.getLogger(__name__)


def _utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class SQLiteTrueSpanRepository:
    """
    Production single-writer WAL SQLite repository for `TrueSpanStore` and `DynamicSessionRuntime`:
    - `journal_mode=WAL`, `foreign_keys=ON`, `synchronous=NORMAL`, process-local single-writer lock.
    - Crash-idempotent `commit_window` keyed by `window_sha256` (replaying an already-committed window returns cached `touched_ids`).
    - Compact little-endian `float32` binary vector storage (`embed_vectors`) for `< 35 ms` `np.frombuffer` hydration.
    - `migrate_from_gen1_records` shadow-import from `MR-Mem v0.1.0-gen1` + 5 SQL invariant self-audit checks (`verify_integrity`).
    """

    DDL_STATEMENTS: tuple[str, ...] = (
        """
        CREATE TABLE IF NOT EXISTS schema_meta (
            meta_key    TEXT PRIMARY KEY,
            meta_value  TEXT NOT NULL,
            meta_blob   BLOB,
            updated_at  TEXT NOT NULL
        );
        """,
        """
        CREATE TABLE IF NOT EXISTS window_commits (
            window_id               TEXT PRIMARY KEY,
            window_sha256           TEXT NOT NULL UNIQUE,
            mode                    TEXT NOT NULL CHECK (mode IN ('coldstart', 'dynamic', 'sleep_patch', 'migration')),
            compile_profile         TEXT NOT NULL,
            span_count              INTEGER NOT NULL,
            touched_sb_ids_json     TEXT NOT NULL,
            noop_span_ids_json      TEXT NOT NULL,
            raw_compiler_response   TEXT NOT NULL DEFAULT '',
            committed_at            TEXT NOT NULL
        );
        """,
        "CREATE INDEX IF NOT EXISTS idx_window_commits_time ON window_commits(committed_at);",
        """
        CREATE TABLE IF NOT EXISTS spans (
            span_id         TEXT PRIMARY KEY,
            span_ord        INTEGER NOT NULL UNIQUE,
            msg_id          TEXT NOT NULL,
            msg_idx         INTEGER NOT NULL,
            part_idx        INTEGER NOT NULL,
            session_id      TEXT NOT NULL,
            role            TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'system', 'tool')),
            speaker         TEXT NOT NULL,
            timestamp       TEXT NOT NULL DEFAULT '',
            kind            TEXT NOT NULL CHECK (kind IN ('prose', 'code')),
            source_kind     TEXT NOT NULL DEFAULT 'user_authored'
                            CHECK (source_kind IN ('user_authored', 'pasted_external', 'tool_log', 'longform_essay')),
            full_text       TEXT NOT NULL,
            is_noop         INTEGER NOT NULL DEFAULT 0 CHECK (is_noop IN (0, 1)),
            is_sealed       INTEGER NOT NULL DEFAULT 0 CHECK (is_sealed IN (0, 1)),
            window_id       TEXT REFERENCES window_commits(window_id)
        );
        """,
        "CREATE INDEX IF NOT EXISTS idx_spans_ord ON spans(span_ord);",
        "CREATE INDEX IF NOT EXISTS idx_spans_session_msg ON spans(session_id, msg_idx, part_idx);",
        "CREATE INDEX IF NOT EXISTS idx_spans_visible ON spans(is_sealed, is_noop, span_ord);",
        """
        CREATE TABLE IF NOT EXISTS semantic_blocks (
            global_id               TEXT PRIMARY KEY,
            sb_ord                  INTEGER NOT NULL UNIQUE,
            session_id              TEXT NOT NULL,
            text                    TEXT NOT NULL,
            timestamp               TEXT NOT NULL DEFAULT '',
            occurred_at_hint        TEXT,
            compile_profile         TEXT NOT NULL DEFAULT 'companion',
            standing                INTEGER NOT NULL DEFAULT 0 CHECK (standing IN (0, 1)),
            lifecycle               TEXT NOT NULL DEFAULT 'active' CHECK (lifecycle IN ('active', 'archived')),
            created_window_id       TEXT REFERENCES window_commits(window_id),
            last_extended_window_id TEXT REFERENCES window_commits(window_id)
        );
        """,
        "CREATE INDEX IF NOT EXISTS idx_sb_ord ON semantic_blocks(sb_ord);",
        "CREATE INDEX IF NOT EXISTS idx_sb_session_life ON semantic_blocks(session_id, lifecycle, sb_ord);",
        """
        CREATE TABLE IF NOT EXISTS sb_span_bindings (
            global_id   TEXT NOT NULL REFERENCES semantic_blocks(global_id) ON DELETE CASCADE,
            span_id     TEXT NOT NULL REFERENCES spans(span_id) ON DELETE CASCADE,
            bind_ord    INTEGER NOT NULL,
            bind_origin TEXT NOT NULL DEFAULT 'compiler' CHECK (bind_origin IN ('compiler', 'orphan_closure', 'extend', 'migration')),
            PRIMARY KEY (global_id, span_id)
        );
        """,
        "CREATE INDEX IF NOT EXISTS idx_sb_bindings_by_span ON sb_span_bindings(span_id, global_id);",
        "CREATE INDEX IF NOT EXISTS idx_sb_bindings_by_sb_ord ON sb_span_bindings(global_id, bind_ord);",
        """
        CREATE TABLE IF NOT EXISTS sb_facets (
            global_id       TEXT NOT NULL REFERENCES semantic_blocks(global_id) ON DELETE CASCADE,
            facet_ord       INTEGER NOT NULL DEFAULT 0,
            facet_label     TEXT NOT NULL,
            raw_facet_label TEXT NOT NULL DEFAULT '',
            PRIMARY KEY (global_id, facet_label)
        );
        """,
        "CREATE INDEX IF NOT EXISTS idx_sb_facets_label ON sb_facets(facet_label, global_id);",
        """
        CREATE TABLE IF NOT EXISTS governance_edges (
            src_id      TEXT NOT NULL REFERENCES semantic_blocks(global_id) ON DELETE CASCADE,
            dst_id      TEXT NOT NULL REFERENCES semantic_blocks(global_id) ON DELETE CASCADE,
            edge_kind   TEXT NOT NULL CHECK (edge_kind IN ('after', 'updates', 'forgets', 'contradicts', 'stage_d_sibling')),
            edge_ord    INTEGER NOT NULL DEFAULT 0,
            origin      TEXT NOT NULL DEFAULT 'compiler' CHECK (origin IN ('compiler', 'gate2_seam', 'sleep_a4r', 'rollover', 'migration')),
            created_at  TEXT NOT NULL DEFAULT '',
            PRIMARY KEY (src_id, dst_id, edge_kind)
        );
        """,
        "CREATE INDEX IF NOT EXISTS idx_gov_edges_src ON governance_edges(src_id, edge_kind, edge_ord);",
        "CREATE INDEX IF NOT EXISTS idx_gov_edges_dst ON governance_edges(dst_id, edge_kind, edge_ord);",
        """
        CREATE TABLE IF NOT EXISTS session_frontiers (
            session_id              TEXT PRIMARY KEY,
            last_msg_idx            INTEGER NOT NULL DEFAULT 0,
            open_frontier_ids_json  TEXT NOT NULL DEFAULT '[]',
            rolled_over_ids_json    TEXT NOT NULL DEFAULT '[]',
            pending_span_ids_json   TEXT NOT NULL DEFAULT '[]',
            updated_at              TEXT NOT NULL
        );
        """,
        """
        CREATE TABLE IF NOT EXISTS token_df (
            corpus_kind TEXT NOT NULL CHECK (corpus_kind IN ('span', 'sb')),
            token       TEXT NOT NULL,
            df          INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY (corpus_kind, token)
        );
        """,
        """
        CREATE TABLE IF NOT EXISTS embed_vectors (
            entity_kind TEXT NOT NULL CHECK (entity_kind IN ('span', 'sb', 'facet')),
            entity_id   TEXT NOT NULL,
            entity_ord  INTEGER NOT NULL DEFAULT 0,
            dim         INTEGER NOT NULL,
            text_sha256 TEXT NOT NULL,
            vec_f32     BLOB NOT NULL,
            PRIMARY KEY (entity_kind, entity_id)
        );
        """,
        "CREATE INDEX IF NOT EXISTS idx_embed_vectors_kind_ord ON embed_vectors(entity_kind, entity_ord);",
    )

    ASSET_DDL_STATEMENTS: tuple[str, ...] = (
        """
        CREATE TABLE IF NOT EXISTS span_assets (
            span_id     TEXT NOT NULL REFERENCES spans(span_id) ON DELETE CASCADE,
            asset_ord   INTEGER NOT NULL DEFAULT 0,
            sha256      TEXT NOT NULL,
            mime_type   TEXT NOT NULL DEFAULT '',
            uri         TEXT NOT NULL DEFAULT '',
            page_idx    INTEGER,
            bbox_json   TEXT,
            t_start_ms  INTEGER,
            t_end_ms    INTEGER,
            meta_json   TEXT NOT NULL DEFAULT '{}',
            is_sealed   INTEGER NOT NULL DEFAULT 0 CHECK (is_sealed IN (0, 1)),
            PRIMARY KEY (span_id, sha256, asset_ord)
        ) STRICT;
        """,
        "CREATE INDEX IF NOT EXISTS idx_span_assets_sha256 ON span_assets(sha256);",
        "CREATE INDEX IF NOT EXISTS idx_span_assets_visible ON span_assets(is_sealed, span_id);",
    )

    def __init__(self, db_path: str | Path, *, encoder_id: str = "BAAI/bge-small-zh-v1.5") -> None:
        self.db_path = Path(db_path)
        parent_existed = self.db_path.parent.exists()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        if not parent_existed:
            set_secure_permissions(self.db_path.parent, is_dir=True)
        self.encoder_id = encoder_id
        self._write_lock = threading.RLock()
        self.init_schema()
        set_secure_permissions(self.db_path, is_dir=False)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA secure_delete = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA busy_timeout = 15000;")
        conn.execute("PRAGMA temp_store = MEMORY;")
        return conn

    @contextmanager
    def write_transaction(self) -> Iterator[sqlite3.Connection]:
        """Minimal single-writer IMMEDIATE transaction helper for maintenance / purge."""
        with self._write_lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE;")
                yield conn
                conn.execute("COMMIT;")
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK;")
                raise
            finally:
                conn.close()

    def checkpoint_truncate(self, *, vacuum: bool = False) -> None:
        """Zero/truncate WAL frames and optionally VACUUM after destructive purge."""
        with self._write_lock:
            conn = self._connect()
            try:
                if vacuum:
                    conn.execute("VACUUM;")
                conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            finally:
                conn.close()
        set_secure_permissions(self.db_path, is_dir=False)

    @staticmethod
    def read_scope_index(conn: sqlite3.Connection) -> dict[str, dict[str, str]]:
        """Read span ownership & scope metadata stored in ``schema_meta``."""
        row = conn.execute(
            "SELECT meta_value FROM schema_meta WHERE meta_key = 'truespan_scope_index_json';"
        ).fetchone()
        if row is None or not row["meta_value"]:
            return {}
        try:
            data = json.loads(str(row["meta_value"]))
        except json.JSONDecodeError as exc:
            log.warning("corrupt truespan_scope_index_json in schema_meta (%s)", exc.msg)
            return {}
        if not isinstance(data, dict):
            return {}
        return {
            str(k): {str(mk): str(mv) for mk, mv in v.items()}
            for k, v in data.items()
            if isinstance(v, dict)
        }

    @staticmethod
    def write_scope_index(conn: sqlite3.Connection, index: dict[str, dict[str, str]]) -> None:
        """Persist span ownership & scope metadata in ``schema_meta`` without altering DDL."""
        now = _utc_now_iso()
        conn.execute(
            "INSERT OR REPLACE INTO schema_meta(meta_key, meta_value, meta_blob, updated_at) "
            "VALUES ('truespan_scope_index_json', ?, NULL, ?);",
            (json.dumps(index, ensure_ascii=False, sort_keys=True, separators=(",", ":")), now),
        )

    @staticmethod
    def recompute_corpus_stats(conn: sqlite3.Connection, store: TrueSpanStore) -> None:
        """Deterministically recompute ``token_df`` and ``schema_meta.corpus_mean_f32``."""
        now = _utc_now_iso()
        conn.execute("DELETE FROM token_df;")
        sp_df: Counter[str] = Counter()
        for sp in store.spans:
            txt = TrueSpanReadout._format_span_text(sp)
            for tok in set(tokenize_mixed(txt)):
                if len(tok) >= 2:
                    sp_df[tok] += 1
        sb_df: Counter[str] = Counter()
        for b in store.blocks:
            txt = TrueSpanReadout._format_sb_index_text(b)
            for tok in set(tokenize_mixed(txt)):
                if len(tok) >= 2:
                    sb_df[tok] += 1
        if sp_df:
            conn.executemany(
                "INSERT INTO token_df(corpus_kind, token, df) VALUES ('span', ?, ?);",
                list(sp_df.items()),
            )
        if sb_df:
            conn.executemany(
                "INSERT INTO token_df(corpus_kind, token, df) VALUES ('sb', ?, ?);",
                list(sb_df.items()),
            )

        sp_rows = conn.execute(
            "SELECT dim, vec_f32 FROM embed_vectors WHERE entity_kind = 'span' ORDER BY entity_ord ASC;"
        ).fetchall()
        if sp_rows:
            dim0 = int(sp_rows[0]["dim"])
            mat = np.vstack([np.frombuffer(r["vec_f32"], dtype="<f4") for r in sp_rows])
            mean_vec = np.mean(mat, axis=0, keepdims=True).astype("<f4")
            conn.execute(
                "INSERT OR REPLACE INTO schema_meta(meta_key, meta_value, meta_blob, updated_at) "
                "VALUES ('vector_dim', ?, NULL, ?);",
                (str(dim0), now),
            )
            conn.execute(
                "INSERT OR REPLACE INTO schema_meta(meta_key, meta_value, meta_blob, updated_at) "
                "VALUES ('corpus_mean_f32', 'float32_le', ?, ?);",
                (mean_vec.tobytes(), now),
            )
        else:
            conn.execute("DELETE FROM schema_meta WHERE meta_key = 'corpus_mean_f32';")

    def init_schema(self) -> None:
        now = _utc_now_iso()
        with self._write_lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE;")
                for stmt in self.DDL_STATEMENTS:
                    conn.execute(stmt)
                for stmt in self.ASSET_DDL_STATEMENTS:
                    conn.execute(stmt)
                conn.execute(
                    "INSERT OR REPLACE INTO schema_meta(meta_key, meta_value, meta_blob, updated_at) VALUES (?, ?, NULL, ?);",
                    ("schema_version", SCHEMA_VERSION, now),
                )
                conn.execute(
                    "INSERT OR IGNORE INTO schema_meta(meta_key, meta_value, meta_blob, updated_at) VALUES (?, ?, NULL, ?);",
                    ("encoder_id", self.encoder_id, now),
                )
                conn.execute("COMMIT;")
            except Exception:
                conn.execute("ROLLBACK;")
                raise
            finally:
                conn.close()

    @staticmethod
    def compute_window_sha256(
        window_spans: Sequence[Span],
        compiled_blocks: Sequence[CompiledSB],
        noop_span_ids: Sequence[str] = (),
        *,
        compile_profile: str = "companion",
    ) -> str:
        payload = {
            "schema_version": SCHEMA_VERSION,
            "compile_profile": compile_profile,
            "spans": [
                (
                    sp.span_id,
                    sp.session_id,
                    sp.role,
                    getattr(sp, "source_kind", "user_authored"),
                    sp.full_text,
                )
                for sp in window_spans
            ],
            "blocks": [
                (
                    cb.id,
                    cb.op,
                    cb.spans,
                    cb.text,
                    cb.standing,
                    cb.facets,
                    cb.after,
                    cb.updates,
                    cb.forgets,
                    getattr(cb, "occurred_at_hint", None),
                    getattr(cb, "contradicts", []),
                )
                for cb in compiled_blocks
            ],
            "noops": sorted(set(noop_span_ids)),
        }
        canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return _sha256_text(canonical)

    @staticmethod
    def _upsert_span_assets(
        conn: sqlite3.Connection,
        store: TrueSpanStore,
        span_ids: Sequence[str],
    ) -> None:
        if not store.span_assets:
            return
        for sid in span_ids:
            assets = store.span_assets.get(sid)
            if not assets:
                continue
            sealed = 1 if sid in store.sealed_span_ids else 0
            for a in assets:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO span_assets(
                        span_id, asset_ord, sha256, mime_type, uri, page_idx,
                        bbox_json, t_start_ms, t_end_ms, meta_json, is_sealed
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        sid,
                        int(a.asset_ord),
                        a.sha256,
                        a.mime_type,
                        a.uri,
                        a.page_idx,
                        a.bbox_json,
                        a.t_start_ms,
                        a.t_end_ms,
                        a.meta_json,
                        sealed,
                    ),
                )

    def _sync_store_to_conn(
        self,
        conn: sqlite3.Connection,
        store: TrueSpanStore,
        *,
        window_id: str,
        encode_fn: Callable[[list[str]], np.ndarray] | None = None,
        stage_d_siblings: dict[int, set[int]] | None = None,
        preserve_stage_d_siblings: bool = False,
    ) -> None:
        now = _utc_now_iso()
        preserved_stage_d: list[tuple[str, str, int, str, str]] = []
        if preserve_stage_d_siblings and stage_d_siblings is None:
            preserved_stage_d = [
                (
                    str(r["src_id"]),
                    str(r["dst_id"]),
                    int(r["edge_ord"]),
                    str(r["origin"] or "sleep_a4r"),
                    str(r["created_at"] or now),
                )
                for r in conn.execute(
                    "SELECT src_id, dst_id, edge_ord, origin, created_at "
                    "FROM governance_edges WHERE edge_kind = 'stage_d_sibling';"
                ).fetchall()
            ]
        existing_spans = {
            r["span_id"] for r in conn.execute("SELECT span_id FROM spans;").fetchall()
        }
        for ord_i, sp in enumerate(store.spans):
            is_noop = 1 if sp.span_id in store.noop_span_ids else 0
            is_sealed = 1 if sp.span_id in store.sealed_span_ids else 0
            sk = getattr(sp, "source_kind", "user_authored") or "user_authored"
            role_val = sp.role if sp.role in ("user", "assistant", "system", "tool") else "user"
            kind_val = sp.kind if sp.kind in ("prose", "code") else "prose"
            if sp.span_id not in existing_spans:
                conn.execute(
                    """
                    INSERT INTO spans(
                        span_id, span_ord, msg_id, msg_idx, part_idx, session_id, role, speaker,
                        timestamp, kind, source_kind, full_text, is_noop, is_sealed, window_id
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        sp.span_id,
                        ord_i,
                        sp.msg_id,
                        sp.msg_idx,
                        sp.part_idx,
                        sp.session_id,
                        role_val,
                        sp.speaker,
                        sp.timestamp or "",
                        kind_val,
                        sk,
                        sp.full_text,
                        is_noop,
                        is_sealed,
                        window_id,
                    ),
                )
            else:
                conn.execute(
                    "UPDATE spans SET span_ord = ?, is_noop = ?, is_sealed = ? WHERE span_id = ?;",
                    (ord_i, is_noop, is_sealed, sp.span_id),
                )

        self._upsert_span_assets(conn, store, [sp.span_id for sp in store.spans])
        conn.execute(
            "UPDATE span_assets SET is_sealed = (SELECT is_sealed FROM spans WHERE spans.span_id = span_assets.span_id);"
        )

        existing_sbs = {
            r["global_id"]: r["created_window_id"]
            for r in conn.execute(
                "SELECT global_id, created_window_id FROM semantic_blocks;"
            ).fetchall()
        }
        for sb_ord, b in enumerate(store.blocks):
            c_wid = existing_sbs.get(b.global_id) or window_id
            ext_wid = window_id if b.global_id in existing_sbs else c_wid
            conn.execute(
                """
                INSERT OR REPLACE INTO semantic_blocks(
                    global_id, sb_ord, session_id, text, timestamp, occurred_at_hint,
                    compile_profile, standing, lifecycle, created_window_id, last_extended_window_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    b.global_id,
                    sb_ord,
                    b.session_id,
                    b.text,
                    b.timestamp or "",
                    b.occurred_at_hint,
                    getattr(b, "compile_profile", "companion") or "companion",
                    1 if b.standing else 0,
                    b.lifecycle,
                    c_wid,
                    ext_wid,
                ),
            )
            conn.execute("DELETE FROM sb_span_bindings WHERE global_id = ?;", (b.global_id,))
            for b_ord, sid in enumerate(b.spans):
                if sid in store.span_by_id:
                    conn.execute(
                        "INSERT INTO sb_span_bindings(global_id, span_id, bind_ord, bind_origin) VALUES (?, ?, ?, 'compiler');",
                        (b.global_id, sid, b_ord),
                    )
            conn.execute("DELETE FROM sb_facets WHERE global_id = ?;", (b.global_id,))
            for f_ord, fc in enumerate(b.facets):
                conn.execute(
                    "INSERT INTO sb_facets(global_id, facet_ord, facet_label, raw_facet_label) VALUES (?, ?, ?, ?);",
                    (b.global_id, f_ord, fc, fc),
                )

        conn.execute("DELETE FROM governance_edges;")
        for b in store.blocks:
            for e_ord, dst in enumerate(b.after):
                if dst in store.block_by_id and dst != b.global_id:
                    conn.execute(
                        "INSERT OR IGNORE INTO governance_edges(src_id, dst_id, edge_kind, edge_ord, origin, created_at) VALUES (?, ?, 'after', ?, 'compiler', ?);",
                        (b.global_id, dst, e_ord, now),
                    )
            for e_ord, dst in enumerate(b.updates):
                if dst in store.block_by_id and dst != b.global_id:
                    conn.execute(
                        "INSERT OR IGNORE INTO governance_edges(src_id, dst_id, edge_kind, edge_ord, origin, created_at) VALUES (?, ?, 'updates', ?, 'compiler', ?);",
                        (b.global_id, dst, e_ord, now),
                    )
            for e_ord, dst in enumerate(b.forgets):
                if dst in store.block_by_id:
                    conn.execute(
                        "INSERT OR IGNORE INTO governance_edges(src_id, dst_id, edge_kind, edge_ord, origin, created_at) VALUES (?, ?, 'forgets', ?, 'compiler', ?);",
                        (b.global_id, dst, e_ord, now),
                    )
            for e_ord, dst in enumerate(getattr(b, "contradicts", ())):
                if dst in store.block_by_id and dst != b.global_id and dst not in b.updates:
                    conn.execute(
                        "INSERT OR IGNORE INTO governance_edges(src_id, dst_id, edge_kind, edge_ord, origin, created_at) VALUES (?, ?, 'contradicts', ?, 'compiler', ?);",
                        (b.global_id, dst, e_ord, now),
                    )

        if stage_d_siblings:
            for src_bi, sib_bis in stage_d_siblings.items():
                if 0 <= src_bi < len(store.blocks):
                    src_gid = store.blocks[src_bi].global_id
                    for e_ord, dst_bi in enumerate(sorted(sib_bis)):
                        if 0 <= dst_bi < len(store.blocks) and dst_bi != src_bi:
                            dst_gid = store.blocks[dst_bi].global_id
                            conn.execute(
                                "INSERT OR IGNORE INTO governance_edges(src_id, dst_id, edge_kind, edge_ord, origin, created_at) VALUES (?, ?, 'stage_d_sibling', ?, 'sleep_a4r', ?);",
                                (src_gid, dst_gid, e_ord, now),
                            )
        elif preserved_stage_d:
            valid_stage_d = [
                row
                for row in preserved_stage_d
                if row[0] in store.block_by_id
                and row[1] in store.block_by_id
                and row[0] != row[1]
            ]
            if valid_stage_d:
                conn.executemany(
                    "INSERT OR IGNORE INTO governance_edges(src_id, dst_id, edge_kind, edge_ord, origin, created_at) VALUES (?, ?, 'stage_d_sibling', ?, ?, ?);",
                    valid_stage_d,
                )

        # Refresh token_df incrementally / deterministically
        conn.execute("DELETE FROM token_df;")
        sp_df: Counter[str] = Counter()
        for sp in store.spans:
            txt = TrueSpanReadout._format_span_text(sp)
            for tok in set(tokenize_mixed(txt)):
                if len(tok) >= 2:
                    sp_df[tok] += 1
        sb_df: Counter[str] = Counter()
        for b in store.blocks:
            txt = TrueSpanReadout._format_sb_index_text(b)
            for tok in set(tokenize_mixed(txt)):
                if len(tok) >= 2:
                    sb_df[tok] += 1
        conn.executemany(
            "INSERT INTO token_df(corpus_kind, token, df) VALUES ('span', ?, ?);",
            list(sp_df.items()),
        )
        conn.executemany(
            "INSERT INTO token_df(corpus_kind, token, df) VALUES ('sb', ?, ?);",
            list(sb_df.items()),
        )

        # Incrementally encode & persist only missing or mutated float32 vector blobs
        if encode_fn is not None:
            cached_sp_hashes = {
                r["entity_id"]: r["text_sha256"]
                for r in conn.execute(
                    "SELECT entity_id, text_sha256 FROM embed_vectors WHERE entity_kind = 'span';"
                ).fetchall()
            }
            missing_sp_items: list[tuple[int, str, str, str]] = []
            for ord_i, sp in enumerate(store.spans):
                fmt_t = TrueSpanReadout._format_span_text(sp)
                th = _sha256_text(fmt_t)
                if cached_sp_hashes.get(sp.span_id) != th:
                    missing_sp_items.append((ord_i, sp.span_id, fmt_t, th))
                else:
                    conn.execute(
                        "UPDATE embed_vectors SET entity_ord = ? WHERE entity_kind = 'span' AND entity_id = ?;",
                        (ord_i, sp.span_id),
                    )
            if missing_sp_items:
                vecs = encode_fn([x[2] for x in missing_sp_items]).astype("<f4", copy=False)
                dim = int(vecs.shape[1])
                for (ord_i, sid, _, th), v in zip(missing_sp_items, vecs, strict=True):
                    conn.execute(
                        "INSERT OR REPLACE INTO embed_vectors(entity_kind, entity_id, entity_ord, dim, text_sha256, vec_f32) VALUES ('span', ?, ?, ?, ?, ?);",
                        (sid, ord_i, dim, th, v.tobytes()),
                    )

            cached_sb_hashes = {
                r["entity_id"]: r["text_sha256"]
                for r in conn.execute(
                    "SELECT entity_id, text_sha256 FROM embed_vectors WHERE entity_kind = 'sb';"
                ).fetchall()
            }
            missing_sb_items: list[tuple[int, str, str, str]] = []
            for ord_i, b in enumerate(store.blocks):
                fmt_t = TrueSpanReadout._format_sb_index_text(b)
                th = _sha256_text(fmt_t)
                if cached_sb_hashes.get(b.global_id) != th:
                    missing_sb_items.append((ord_i, b.global_id, fmt_t, th))
                else:
                    conn.execute(
                        "UPDATE embed_vectors SET entity_ord = ? WHERE entity_kind = 'sb' AND entity_id = ?;",
                        (ord_i, b.global_id),
                    )
            if missing_sb_items:
                vecs_sb = encode_fn([x[2] for x in missing_sb_items]).astype("<f4", copy=False)
                dim = int(vecs_sb.shape[1])
                for (ord_i, gid, _, th), v in zip(missing_sb_items, vecs_sb, strict=True):
                    conn.execute(
                        "INSERT OR REPLACE INTO embed_vectors(entity_kind, entity_id, entity_ord, dim, text_sha256, vec_f32) VALUES ('sb', ?, ?, ?, ?, ?);",
                        (gid, ord_i, dim, th, v.tobytes()),
                    )

            sp_rows = conn.execute(
                "SELECT dim, vec_f32 FROM embed_vectors WHERE entity_kind = 'span' ORDER BY entity_ord ASC;"
            ).fetchall()
            if sp_rows:
                dim0 = int(sp_rows[0]["dim"])
                mat = np.vstack([np.frombuffer(r["vec_f32"], dtype="<f4") for r in sp_rows])
                mean_vec = np.mean(mat, axis=0, keepdims=True).astype("<f4")
                conn.execute(
                    "INSERT OR REPLACE INTO schema_meta(meta_key, meta_value, meta_blob, updated_at) VALUES ('vector_dim', ?, NULL, ?);",
                    (str(dim0), now),
                )
                conn.execute(
                    "INSERT OR REPLACE INTO schema_meta(meta_key, meta_value, meta_blob, updated_at) VALUES ('corpus_mean_f32', 'float32_le', ?, ?);",
                    (mean_vec.tobytes(), now),
                )
        self._persist_max_sb_num_to_conn(conn, store, now)

    @staticmethod
    def _persist_max_sb_num_to_conn(
        conn: sqlite3.Connection, store: TrueSpanStore, now: str
    ) -> None:
        row = conn.execute(
            "SELECT meta_value FROM schema_meta WHERE meta_key = 'max_allocated_sb_num';"
        ).fetchone()
        prev_persisted = (
            int(row["meta_value"]) if (row and str(row["meta_value"] or "").isdigit()) else 0
        )
        max_n = max(prev_persisted, int(getattr(store, "max_allocated_sb_num", 0) or 0))
        for gid in store.block_by_id:
            if gid.startswith("N") and gid[1:].isdigit():
                n = int(gid[1:])
                if n > max_n:
                    max_n = n
        if max_n > 0:
            store.max_allocated_sb_num = max_n
            conn.execute(
                "INSERT OR REPLACE INTO schema_meta(meta_key, meta_value, meta_blob, updated_at) "
                "VALUES ('max_allocated_sb_num', ?, NULL, ?);",
                (str(max_n), now),
            )

    def _sync_incremental_window_to_conn(
        self,
        conn: sqlite3.Connection,
        store: TrueSpanStore,
        *,
        window_id: str,
        prev_span_count: int,
        prev_sb_count: int,
        prev_sealed: set[str],
        prev_noop: set[str],
        prev_sb_snapshots: dict[str, tuple[Any, ...]],
        encode_fn: Callable[[list[str]], np.ndarray] | None = None,
    ) -> bool:
        """O(delta) incremental WAL sync for ``commit_window``; returns False to trigger full sync."""
        if prev_span_count <= 0:
            return False
        db_span_cnt = int(conn.execute("SELECT COUNT(*) FROM spans;").fetchone()[0])
        db_sb_cnt = int(conn.execute("SELECT COUNT(*) FROM semantic_blocks;").fetchone()[0])
        if db_span_cnt != prev_span_count or db_sb_cnt != prev_sb_count:
            return False

        now = _utc_now_iso()
        new_spans = store.spans[prev_span_count:]
        sp_df_delta: Counter[str] = Counter()
        for offset, sp in enumerate(new_spans):
            ord_i = prev_span_count + offset
            is_noop = 1 if sp.span_id in store.noop_span_ids else 0
            is_sealed = 1 if sp.span_id in store.sealed_span_ids else 0
            sk = getattr(sp, "source_kind", "user_authored") or "user_authored"
            role_val = sp.role if sp.role in ("user", "assistant", "system", "tool") else "user"
            kind_val = sp.kind if sp.kind in ("prose", "code") else "prose"
            conn.execute(
                """
                INSERT INTO spans(
                    span_id, span_ord, msg_id, msg_idx, part_idx, session_id, role, speaker,
                    timestamp, kind, source_kind, full_text, is_noop, is_sealed, window_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    sp.span_id,
                    ord_i,
                    sp.msg_id,
                    sp.msg_idx,
                    sp.part_idx,
                    sp.session_id,
                    role_val,
                    sp.speaker,
                    sp.timestamp or "",
                    kind_val,
                    sk,
                    sp.full_text,
                    is_noop,
                    is_sealed,
                    window_id,
                ),
            )
            fmt_t = TrueSpanReadout._format_span_text(sp)
            for tok in set(tokenize_mixed(fmt_t)):
                if len(tok) >= 2:
                    sp_df_delta[tok] += 1

        if new_spans:
            self._upsert_span_assets(conn, store, [sp.span_id for sp in new_spans])

        # Update existing spans whose sealed/noop flags changed
        new_span_id_set = {sp.span_id for sp in new_spans}
        mutated_flag_sids = (
            (store.sealed_span_ids ^ prev_sealed) | (store.noop_span_ids ^ prev_noop)
        ) - new_span_id_set
        for sid in mutated_flag_sids:
            if sid in store.span_by_id:
                is_sealed_flag = 1 if sid in store.sealed_span_ids else 0
                conn.execute(
                    "UPDATE spans SET is_noop = ?, is_sealed = ? WHERE span_id = ?;",
                    (
                        1 if sid in store.noop_span_ids else 0,
                        is_sealed_flag,
                        sid,
                    ),
                )
                conn.execute(
                    "UPDATE span_assets SET is_sealed = ? WHERE span_id = ?;",
                    (is_sealed_flag, sid),
                )

        # Sync only new or mutated SBs
        changed_sbs: list[tuple[int, StoredSB, str | None]] = []
        for sb_ord, b in enumerate(store.blocks):
            cur_snap = (
                b.lifecycle,
                b.text,
                tuple(b.spans),
                tuple(b.facets),
                tuple(b.after),
                tuple(b.updates),
                tuple(b.forgets),
                tuple(getattr(b, "contradicts", ())),
                bool(b.standing),
                b.occurred_at_hint,
            )
            old_snap = prev_sb_snapshots.get(b.global_id)
            if old_snap is None:
                changed_sbs.append((sb_ord, b, None))
            elif old_snap != cur_snap:
                old_idx_text = str(old_snap[1])
                if old_snap[3]:
                    old_idx_text = old_idx_text + " [" + ", ".join(old_snap[3]) + "]"
                changed_sbs.append((sb_ord, b, old_idx_text))

        sb_df_delta: Counter[str] = Counter()
        for sb_ord, b, old_idx_text in changed_sbs:
            if old_idx_text is not None:
                row_cw = conn.execute(
                    "SELECT created_window_id FROM semantic_blocks WHERE global_id = ?;",
                    (b.global_id,),
                ).fetchone()
                c_wid = str(row_cw["created_window_id"]) if row_cw is not None else window_id
                ext_wid = window_id
                for tok in set(tokenize_mixed(old_idx_text)):
                    if len(tok) >= 2:
                        sb_df_delta[tok] -= 1
            else:
                c_wid = window_id
                ext_wid = window_id
            for tok in set(tokenize_mixed(TrueSpanReadout._format_sb_index_text(b))):
                if len(tok) >= 2:
                    sb_df_delta[tok] += 1

            conn.execute(
                """
                INSERT INTO semantic_blocks(
                    global_id, sb_ord, session_id, text, timestamp, occurred_at_hint,
                    compile_profile, standing, lifecycle, created_window_id, last_extended_window_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(global_id) DO UPDATE SET
                    sb_ord = excluded.sb_ord,
                    session_id = excluded.session_id,
                    text = excluded.text,
                    timestamp = excluded.timestamp,
                    occurred_at_hint = excluded.occurred_at_hint,
                    compile_profile = excluded.compile_profile,
                    standing = excluded.standing,
                    lifecycle = excluded.lifecycle,
                    created_window_id = excluded.created_window_id,
                    last_extended_window_id = excluded.last_extended_window_id;
                """,
                (
                    b.global_id,
                    sb_ord,
                    b.session_id,
                    b.text,
                    b.timestamp or "",
                    b.occurred_at_hint,
                    getattr(b, "compile_profile", "companion") or "companion",
                    1 if b.standing else 0,
                    b.lifecycle,
                    c_wid,
                    ext_wid,
                ),
            )
            conn.execute("DELETE FROM sb_span_bindings WHERE global_id = ?;", (b.global_id,))
            for b_ord, sid in enumerate(b.spans):
                if sid in store.span_by_id:
                    conn.execute(
                        "INSERT INTO sb_span_bindings(global_id, span_id, bind_ord, bind_origin) VALUES (?, ?, ?, 'compiler');",
                        (b.global_id, sid, b_ord),
                    )
            conn.execute("DELETE FROM sb_facets WHERE global_id = ?;", (b.global_id,))
            for f_ord, fc in enumerate(b.facets):
                conn.execute(
                    "INSERT INTO sb_facets(global_id, facet_ord, facet_label, raw_facet_label) VALUES (?, ?, ?, ?);",
                    (b.global_id, f_ord, fc, fc),
                )
            conn.execute(
                "DELETE FROM governance_edges WHERE src_id = ? AND edge_kind IN ('after', 'updates', 'forgets', 'contradicts');",
                (b.global_id,),
            )
            for e_ord, dst in enumerate(b.after):
                if dst in store.block_by_id and dst != b.global_id:
                    conn.execute(
                        "INSERT OR IGNORE INTO governance_edges(src_id, dst_id, edge_kind, edge_ord, origin, created_at) VALUES (?, ?, 'after', ?, 'compiler', ?);",
                        (b.global_id, dst, e_ord, now),
                    )
            for e_ord, dst in enumerate(b.updates):
                if dst in store.block_by_id and dst != b.global_id:
                    conn.execute(
                        "INSERT OR IGNORE INTO governance_edges(src_id, dst_id, edge_kind, edge_ord, origin, created_at) VALUES (?, ?, 'updates', ?, 'compiler', ?);",
                        (b.global_id, dst, e_ord, now),
                    )
            for e_ord, dst in enumerate(b.forgets):
                if dst in store.block_by_id:
                    conn.execute(
                        "INSERT OR IGNORE INTO governance_edges(src_id, dst_id, edge_kind, edge_ord, origin, created_at) VALUES (?, ?, 'forgets', ?, 'compiler', ?);",
                        (b.global_id, dst, e_ord, now),
                    )
            for e_ord, dst in enumerate(getattr(b, "contradicts", ())):
                if dst in store.block_by_id and dst != b.global_id and dst not in b.updates:
                    conn.execute(
                        "INSERT OR IGNORE INTO governance_edges(src_id, dst_id, edge_kind, edge_ord, origin, created_at) VALUES (?, ?, 'contradicts', ?, 'compiler', ?);",
                        (b.global_id, dst, e_ord, now),
                    )

        # Apply incremental token_df updates
        for corpus_kind, delta_map in (("span", sp_df_delta), ("sb", sb_df_delta)):
            for tok, diff in delta_map.items():
                if diff == 0:
                    continue
                if diff > 0:
                    conn.execute(
                        """
                        INSERT INTO token_df(corpus_kind, token, df) VALUES (?, ?, ?)
                        ON CONFLICT(corpus_kind, token) DO UPDATE SET df = df + excluded.df;
                        """,
                        (corpus_kind, tok, int(diff)),
                    )
                else:
                    row_df = conn.execute(
                        "SELECT df FROM token_df WHERE corpus_kind = ? AND token = ?;",
                        (corpus_kind, tok),
                    ).fetchone()
                    if row_df is not None:
                        new_df = int(row_df["df"]) + int(diff)
                        if new_df <= 0:
                            conn.execute(
                                "DELETE FROM token_df WHERE corpus_kind = ? AND token = ?;",
                                (corpus_kind, tok),
                            )
                        else:
                            conn.execute(
                                "UPDATE token_df SET df = ? WHERE corpus_kind = ? AND token = ?;",
                                (new_df, corpus_kind, tok),
                            )

        # Incrementally encode & persist only new spans and changed SBs
        if encode_fn is not None:
            new_sp_vecs: np.ndarray | None = None
            if new_spans:
                sp_items = [
                    (prev_span_count + offset, sp.span_id, TrueSpanReadout._format_span_text(sp))
                    for offset, sp in enumerate(new_spans)
                ]
                new_sp_vecs = encode_fn([x[2] for x in sp_items]).astype("<f4", copy=False)
                dim = int(new_sp_vecs.shape[1])
                for (ord_i, sid, fmt_t), v in zip(sp_items, new_sp_vecs, strict=True):
                    conn.execute(
                        "INSERT OR REPLACE INTO embed_vectors(entity_kind, entity_id, entity_ord, dim, text_sha256, vec_f32) VALUES ('span', ?, ?, ?, ?, ?);",
                        (sid, ord_i, dim, _sha256_text(fmt_t), v.tobytes()),
                    )

            if changed_sbs:
                sb_items = [
                    (sb_ord, b.global_id, TrueSpanReadout._format_sb_index_text(b))
                    for sb_ord, b, _ in changed_sbs
                ]
                new_sb_vecs = encode_fn([x[2] for x in sb_items]).astype("<f4", copy=False)
                dim_sb = int(new_sb_vecs.shape[1])
                for (sb_ord, gid, fmt_t), v in zip(sb_items, new_sb_vecs, strict=True):
                    conn.execute(
                        "INSERT OR REPLACE INTO embed_vectors(entity_kind, entity_id, entity_ord, dim, text_sha256, vec_f32) VALUES ('sb', ?, ?, ?, ?, ?);",
                        (gid, sb_ord, dim_sb, _sha256_text(fmt_t), v.tobytes()),
                    )

            if new_sp_vecs is not None and len(new_sp_vecs) > 0:
                dim0 = int(new_sp_vecs.shape[1])
                meta_row = conn.execute(
                    "SELECT meta_blob FROM schema_meta WHERE meta_key = 'corpus_mean_f32';"
                ).fetchone()
                total_sp = len(store.spans)
                if meta_row is not None and meta_row["meta_blob"] is not None:
                    prev_mean = np.frombuffer(meta_row["meta_blob"], dtype="<f4").reshape(1, -1)
                    if prev_mean.shape[1] == dim0:
                        sum_new = np.sum(new_sp_vecs.astype(np.float64), axis=0, keepdims=True)
                        mean_vec = (
                            (prev_mean.astype(np.float64) * float(prev_span_count) + sum_new)
                            / float(total_sp)
                        ).astype("<f4")
                    else:
                        sp_rows = conn.execute(
                            "SELECT vec_f32 FROM embed_vectors WHERE entity_kind = 'span' ORDER BY entity_ord ASC;"
                        ).fetchall()
                        mat = np.vstack([np.frombuffer(r["vec_f32"], dtype="<f4") for r in sp_rows])
                        mean_vec = np.mean(mat, axis=0, keepdims=True).astype("<f4")
                else:
                    sp_rows = conn.execute(
                        "SELECT vec_f32 FROM embed_vectors WHERE entity_kind = 'span' ORDER BY entity_ord ASC;"
                    ).fetchall()
                    mat = np.vstack([np.frombuffer(r["vec_f32"], dtype="<f4") for r in sp_rows])
                    mean_vec = np.mean(mat, axis=0, keepdims=True).astype("<f4")
                conn.execute(
                    "INSERT OR REPLACE INTO schema_meta(meta_key, meta_value, meta_blob, updated_at) VALUES ('vector_dim', ?, NULL, ?);",
                    (str(dim0), now),
                )
                conn.execute(
                    "INSERT OR REPLACE INTO schema_meta(meta_key, meta_value, meta_blob, updated_at) VALUES ('corpus_mean_f32', 'float32_le', ?, ?);",
                    (mean_vec.tobytes(), now),
                )
        self._persist_max_sb_num_to_conn(conn, store, now)
        return True

    def save_sleep_patch(
        self,
        store: TrueSpanStore,
        *,
        window_id: str = "W_SLEEP_CONSOLIDATE",
        compile_profile: str = "work",
        mutated_sb_ids: Sequence[str] = (),
        encode_fn: Callable[[list[str]], np.ndarray] | None = None,
        stage_d_siblings: dict[int, set[int]] | None = None,
    ) -> str:
        """Fast incremental WAL persistence for ``sleep()`` consolidation without re-scanning all spans."""
        now = _utc_now_iso()
        compile_profile = str(compile_profile or "companion").strip() or "companion"
        snap_payload = (
            f"{window_id}:{len(store.spans)}:{len(store.blocks)}:{sorted(store.sealed_span_ids)}"
        )
        snap_sha = _sha256_text(snap_payload)
        with self._write_lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE;")
                db_span_cnt = int(conn.execute("SELECT COUNT(*) FROM spans;").fetchone()[0])
                db_sb_cnt = int(conn.execute("SELECT COUNT(*) FROM semantic_blocks;").fetchone()[0])
                if db_span_cnt != len(store.spans) or db_sb_cnt != len(store.blocks):
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO window_commits(
                            window_id, window_sha256, mode, compile_profile, span_count,
                            touched_sb_ids_json, noop_span_ids_json, raw_compiler_response, committed_at
                        ) VALUES (?, ?, 'sleep_patch', ?, ?, ?, ?, '', ?);
                        """,
                        (
                            window_id,
                            snap_sha,
                            compile_profile,
                            0,
                            json.dumps([b.global_id for b in store.blocks], ensure_ascii=False),
                            json.dumps(sorted(store.noop_span_ids), ensure_ascii=False),
                            now,
                        ),
                    )
                    self._sync_store_to_conn(
                        conn,
                        store,
                        window_id=window_id,
                        encode_fn=encode_fn,
                        stage_d_siblings=stage_d_siblings,
                    )
                    conn.execute("COMMIT;")
                    return snap_sha

                conn.execute(
                    """
                    INSERT OR REPLACE INTO window_commits(
                        window_id, window_sha256, mode, compile_profile, span_count,
                        touched_sb_ids_json, noop_span_ids_json, raw_compiler_response, committed_at
                    ) VALUES (?, ?, 'sleep_patch', ?, ?, ?, ?, '', ?);
                    """,
                    (
                        window_id,
                        snap_sha,
                        compile_profile,
                        0,
                        json.dumps(list(mutated_sb_ids), ensure_ascii=False),
                        json.dumps(sorted(store.noop_span_ids), ensure_ascii=False),
                        now,
                    ),
                )

                mut_set = set(mutated_sb_ids)
                if mut_set:
                    reembed_items: list[tuple[int, str, str]] = []
                    for sb_ord, b in enumerate(store.blocks):
                        if b.global_id not in mut_set:
                            continue
                        conn.execute("DELETE FROM sb_facets WHERE global_id = ?;", (b.global_id,))
                        for f_ord, fc in enumerate(b.facets):
                            conn.execute(
                                "INSERT INTO sb_facets(global_id, facet_ord, facet_label, raw_facet_label) VALUES (?, ?, ?, ?);",
                                (b.global_id, f_ord, fc, fc),
                            )
                        conn.execute(
                            "DELETE FROM governance_edges WHERE src_id = ? AND edge_kind = 'after';",
                            (b.global_id,),
                        )
                        for e_ord, dst in enumerate(b.after):
                            if dst in store.block_by_id and dst != b.global_id:
                                conn.execute(
                                    "INSERT OR IGNORE INTO governance_edges(src_id, dst_id, edge_kind, edge_ord, origin, created_at) VALUES (?, ?, 'after', ?, 'compiler', ?);",
                                    (b.global_id, dst, e_ord, now),
                                )
                        reembed_items.append(
                            (sb_ord, b.global_id, TrueSpanReadout._format_sb_index_text(b))
                        )
                    if encode_fn is not None and reembed_items:
                        vecs_sb = encode_fn([x[2] for x in reembed_items]).astype("<f4", copy=False)
                        dim = int(vecs_sb.shape[1])
                        for (sb_ord, gid, fmt_t), v in zip(reembed_items, vecs_sb, strict=True):
                            conn.execute(
                                "INSERT OR REPLACE INTO embed_vectors(entity_kind, entity_id, entity_ord, dim, text_sha256, vec_f32) VALUES ('sb', ?, ?, ?, ?, ?);",
                                (gid, sb_ord, dim, _sha256_text(fmt_t), v.tobytes()),
                            )

                conn.execute("DELETE FROM governance_edges WHERE edge_kind = 'stage_d_sibling';")
                if stage_d_siblings:
                    edge_rows: list[tuple[str, str, int, str]] = []
                    for src_bi, sib_bis in stage_d_siblings.items():
                        if 0 <= src_bi < len(store.blocks):
                            src_gid = store.blocks[src_bi].global_id
                            for e_ord, dst_bi in enumerate(sorted(sib_bis)):
                                if 0 <= dst_bi < len(store.blocks) and dst_bi != src_bi:
                                    dst_gid = store.blocks[dst_bi].global_id
                                    edge_rows.append((src_gid, dst_gid, e_ord, now))
                    if edge_rows:
                        conn.executemany(
                            "INSERT OR IGNORE INTO governance_edges(src_id, dst_id, edge_kind, edge_ord, origin, created_at) VALUES (?, ?, 'stage_d_sibling', ?, 'sleep_a4r', ?);",
                            edge_rows,
                        )
                conn.execute("COMMIT;")
                return snap_sha
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK;")
                raise
            finally:
                conn.close()

    def commit_window(
        self,
        store: TrueSpanStore,
        window_spans: Sequence[Span],
        compiled_blocks: Sequence[CompiledSB],
        noop_span_ids: Sequence[str] = (),
        *,
        window_id: str | None = None,
        window_sha256: str | None = None,
        mode: str = "dynamic",
        compile_profile: str = "companion",
        raw_compiler_response: str = "",
        max_cumulative_spans: int | None = 16,
        encode_fn: Callable[[list[str]], np.ndarray] | None = None,
        span_assets: Mapping[str, Sequence[SpanAssetRef | Mapping[str, Any]]] | None = None,
    ) -> dict[str, Any]:
        """
        Crash-idempotent atomic window ingestion + SQLite WAL commit:
        If `window_sha256` already exists in `window_commits`, returns the cached result without re-ingesting.
        """
        win_sha = window_sha256 or self.compute_window_sha256(
            window_spans,
            compiled_blocks,
            noop_span_ids,
            compile_profile=compile_profile,
        )
        now = _utc_now_iso()
        with self._write_lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE;")
                row = conn.execute(
                    "SELECT window_id, touched_sb_ids_json FROM window_commits WHERE window_sha256 = ?;",
                    (win_sha,),
                ).fetchone()
                if row is not None:
                    conn.execute("COMMIT;")
                    return {
                        "idempotent_hit": True,
                        "window_id": str(row["window_id"]),
                        "window_sha256": win_sha,
                        "touched_ids": json.loads(row["touched_sb_ids_json"]),
                    }

                prev_span_count = len(store.spans)
                prev_sb_count = len(store.blocks)
                prev_sealed = set(store.sealed_span_ids)
                prev_noop = set(store.noop_span_ids)
                prev_sb_snapshots = {
                    b.global_id: (
                        b.lifecycle,
                        b.text,
                        tuple(b.spans),
                        tuple(b.facets),
                        tuple(b.after),
                        tuple(b.updates),
                        tuple(b.forgets),
                        tuple(getattr(b, "contradicts", ())),
                        bool(b.standing),
                        b.occurred_at_hint,
                    )
                    for b in store.blocks
                }

                eff_wid = window_id or f"W_{win_sha[:12]}"
                touched_ids = store.ingest_window(
                    window_spans,
                    compiled_blocks,
                    noop_span_ids=noop_span_ids,
                    compile_profile=compile_profile,
                    max_cumulative_spans=max_cumulative_spans,
                    span_assets=span_assets,
                )
                conn.execute(
                    """
                    INSERT INTO window_commits(
                        window_id, window_sha256, mode, compile_profile, span_count,
                        touched_sb_ids_json, noop_span_ids_json, raw_compiler_response, committed_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        eff_wid,
                        win_sha,
                        mode,
                        compile_profile,
                        len(window_spans),
                        json.dumps(touched_ids, ensure_ascii=False),
                        json.dumps(sorted(set(noop_span_ids)), ensure_ascii=False),
                        raw_compiler_response,
                        now,
                    ),
                )
                did_inc = self._sync_incremental_window_to_conn(
                    conn,
                    store,
                    window_id=eff_wid,
                    prev_span_count=prev_span_count,
                    prev_sb_count=prev_sb_count,
                    prev_sealed=prev_sealed,
                    prev_noop=prev_noop,
                    prev_sb_snapshots=prev_sb_snapshots,
                    encode_fn=encode_fn,
                )
                if not did_inc:
                    self._sync_store_to_conn(
                        conn,
                        store,
                        window_id=eff_wid,
                        encode_fn=encode_fn,
                        preserve_stage_d_siblings=True,
                    )
                conn.execute("COMMIT;")
                return {
                    "idempotent_hit": False,
                    "window_id": eff_wid,
                    "window_sha256": win_sha,
                    "touched_ids": touched_ids,
                }
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK;")
                raise
            finally:
                conn.close()

    def save_store(
        self,
        store: TrueSpanStore,
        *,
        window_id: str = "W_SNAPSHOT",
        mode: str = "coldstart",
        compile_profile: str = "work",
        encode_fn: Callable[[list[str]], np.ndarray] | None = None,
        stage_d_siblings: dict[int, set[int]] | None = None,
    ) -> str:
        """Persist an entire in-memory `TrueSpanStore` snapshot (plus optional float32 vector slab & Stage D edges)."""
        now = _utc_now_iso()
        compile_profile = str(compile_profile or "companion").strip() or "companion"
        snap_payload = (
            f"{window_id}:{len(store.spans)}:{len(store.blocks)}:{sorted(store.sealed_span_ids)}"
        )
        snap_sha = _sha256_text(snap_payload)
        with self._write_lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE;")
                conn.execute(
                    """
                    INSERT OR REPLACE INTO window_commits(
                        window_id, window_sha256, mode, compile_profile, span_count,
                        touched_sb_ids_json, noop_span_ids_json, raw_compiler_response, committed_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, '', ?);
                    """,
                    (
                        window_id,
                        snap_sha,
                        mode,
                        compile_profile,
                        len(store.spans),
                        json.dumps([b.global_id for b in store.blocks], ensure_ascii=False),
                        json.dumps(sorted(store.noop_span_ids), ensure_ascii=False),
                        now,
                    ),
                )
                self._sync_store_to_conn(
                    conn,
                    store,
                    window_id=window_id,
                    encode_fn=encode_fn,
                    stage_d_siblings=stage_d_siblings,
                )
                conn.execute("COMMIT;")
                return snap_sha
            except Exception:
                conn.execute("ROLLBACK;")
                raise
            finally:
                conn.close()

    def load_store(self) -> tuple[TrueSpanStore, dict[int, set[int]]]:
        """Reconstruct `TrueSpanStore` + `stage_d_siblings` 100% losslessly from SQLite WAL tables."""
        store = TrueSpanStore()
        conn = self._connect()
        try:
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

            for ar in conn.execute(
                "SELECT span_id, asset_ord, sha256, mime_type, uri, page_idx, "
                "bbox_json, t_start_ms, t_end_ms, meta_json, is_sealed "
                "FROM span_assets ORDER BY span_id ASC, asset_ord ASC, sha256 ASC;"
            ).fetchall():
                sid = str(ar["span_id"])
                if sid not in store.span_by_id:
                    continue
                store.span_assets.setdefault(sid, []).append(
                    SpanAssetRef(
                        span_id=sid,
                        asset_ord=int(ar["asset_ord"]),
                        sha256=str(ar["sha256"]),
                        mime_type=str(ar["mime_type"]),
                        uri=str(ar["uri"]),
                        page_idx=int(ar["page_idx"]) if ar["page_idx"] is not None else None,
                        bbox_json=str(ar["bbox_json"]) if ar["bbox_json"] is not None else None,
                        t_start_ms=int(ar["t_start_ms"]) if ar["t_start_ms"] is not None else None,
                        t_end_ms=int(ar["t_end_ms"]) if ar["t_end_ms"] is not None else None,
                        meta_json=str(ar["meta_json"]),
                        is_sealed=bool(int(ar["is_sealed"]) == 1 or sid in store.sealed_span_ids),
                    )
                )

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
                    occurred_at_hint=str(r["occurred_at_hint"])
                    if r["occurred_at_hint"] is not None
                    else None,
                    compile_profile=str(r["compile_profile"]),
                )
                store.blocks.append(sb)
                store.block_by_id[gid] = sb

            id_to_bi = {b.global_id: i for i, b in enumerate(store.blocks)}
            stage_d_sibs: dict[int, set[int]] = defaultdict(set)
            for r in conn.execute(
                "SELECT src_id, dst_id, edge_kind FROM governance_edges ORDER BY src_id, edge_kind, edge_ord ASC;"
            ).fetchall():
                src = str(r["src_id"])
                dst = str(r["dst_id"])
                ek = str(r["edge_kind"])
                if src not in store.block_by_id or dst not in store.block_by_id:
                    continue
                b_src = store.block_by_id[src]
                b_dst = store.block_by_id[dst]
                if ek == "after":
                    if dst not in b_src.after:
                        b_src.after.append(dst)
                    if src not in b_dst.continued_by:
                        b_dst.continued_by.append(src)
                elif ek == "updates":
                    if dst not in b_src.updates:
                        b_src.updates.append(dst)
                    if src not in b_dst.updated_by:
                        b_dst.updated_by.append(src)
                elif ek == "forgets":
                    if dst not in b_src.forgets:
                        b_src.forgets.append(dst)
                elif ek == "contradicts":
                    store.wire_contradiction(src, dst)
                elif ek == "stage_d_sibling":
                    stage_d_sibs[id_to_bi[src]].add(id_to_bi[dst])
                    stage_d_sibs[id_to_bi[dst]].add(id_to_bi[src])

            meta_max_row = conn.execute(
                "SELECT meta_value FROM schema_meta WHERE meta_key = 'max_allocated_sb_num';"
            ).fetchone()
            persisted_max = (
                int(meta_max_row["meta_value"])
                if (meta_max_row and str(meta_max_row["meta_value"] or "").isdigit())
                else 0
            )
            max_loaded_n = persisted_max
            for gid in store.block_by_id:
                if gid.startswith("N") and gid[1:].isdigit():
                    n = int(gid[1:])
                    if n > max_loaded_n:
                        max_loaded_n = n
            store.max_allocated_sb_num = max_loaded_n

            return store, dict(stage_d_sibs)
        finally:
            conn.close()

    def load_precomputed_vectors(
        self, *, expected_dim: int | None = None
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Hydrate `(v_spans, v_sbs)` directly from compact little-endian `float32` SQLite BLOBs via `np.frombuffer`."""
        conn = self._connect()
        try:
            meta_rows = {
                str(r["meta_key"]): str(r["meta_value"] or "")
                for r in conn.execute(
                    "SELECT meta_key, meta_value FROM schema_meta "
                    "WHERE meta_key IN ('vector_dim', 'encoder_id');"
                ).fetchall()
            }
            stored_dim = int(meta_rows["vector_dim"]) if meta_rows.get("vector_dim", "").isdigit() else 0
            stored_enc = meta_rows.get("encoder_id", "")
            n_sp = int(conn.execute("SELECT COUNT(*) AS c FROM spans;").fetchone()["c"])
            n_sb = int(conn.execute("SELECT COUNT(*) AS c FROM semantic_blocks;").fetchone()["c"])
            sp_rows = conn.execute(
                "SELECT vec_f32 FROM embed_vectors WHERE entity_kind = 'span' ORDER BY entity_ord ASC;"
            ).fetchall()
            sb_rows = conn.execute(
                "SELECT vec_f32 FROM embed_vectors WHERE entity_kind = 'sb' ORDER BY entity_ord ASC;"
            ).fetchall()
            v_sp = (
                np.vstack([np.frombuffer(r["vec_f32"], dtype="<f4").copy() for r in sp_rows])
                if (n_sp > 0 and len(sp_rows) == n_sp)
                else None
            )
            v_sb = (
                np.vstack([np.frombuffer(r["vec_f32"], dtype="<f4").copy() for r in sb_rows])
                if (n_sb > 0 and len(sb_rows) == n_sb)
                else None
            )
            actual_dim = (
                int(v_sp.shape[1])
                if v_sp is not None and v_sp.ndim == 2
                else (int(v_sb.shape[1]) if v_sb is not None and v_sb.ndim == 2 else stored_dim)
            )
            if v_sp is not None and v_sb is not None and int(v_sp.shape[1]) != int(v_sb.shape[1]):
                raise ValueError(
                    f"Corrupt SQLite embed_vectors dim mismatch: spans={v_sp.shape[1]}d vs sbs={v_sb.shape[1]}d"
                )
            if stored_dim > 0 and actual_dim > 0 and stored_dim != actual_dim:
                raise ValueError(
                    f"SQLite schema_meta vector_dim ({stored_dim}d) disagrees with stored blobs ({actual_dim}d)"
                )
            if expected_dim is not None and actual_dim > 0 and int(expected_dim) != actual_dim:
                raise ValueError(
                    f"SQLite vector_dim metadata mismatch: store has {actual_dim}d (encoder={stored_enc or 'unknown'}), "
                    f"but active encoder expects {expected_dim}d; run scripts/reembed_truespan_sqlite.py first"
                )
            return v_sp, v_sb
        finally:
            conn.close()

    def reembed_vectors(
        self,
        encode_fn: Callable[[list[str]], np.ndarray],
        *,
        encoder_id: str,
        batch_size: int = 512,
    ) -> dict[str, Any]:
        """Offline zero-LLM vector recomputation for switching embedding encoders on an existing store.

        Recomputes all `embed_vectors` rows (`span` and `sb`), updates `corpus_mean_f32`, `vector_dim`,
        and `encoder_id` in `schema_meta` inside a single `BEGIN IMMEDIATE` transaction, then verifies
        all 5 SQL integrity invariants. Never modifies spans, semantic blocks, or governance edges.
        """
        import time as _time

        t0 = _time.monotonic()
        store, _ = self.load_store()
        bs = max(1, int(batch_size))

        def _batched_encode(texts: list[str]) -> np.ndarray:
            if not texts:
                return np.zeros((0, 0), dtype="<f4")
            parts: list[np.ndarray] = []
            for start in range(0, len(texts), bs):
                chunk = texts[start : start + bs]
                parts.append(np.asarray(encode_fn(chunk), dtype="<f4"))
            return np.vstack(parts)

        sp_texts = [TrueSpanReadout._format_span_text(sp) for sp in store.spans]
        sb_texts = [TrueSpanReadout._format_sb_index_text(b) for b in store.blocks]

        v_sp = _batched_encode(sp_texts)
        v_sb = _batched_encode(sb_texts)

        dim = (
            int(v_sp.shape[1])
            if len(sp_texts) > 0
            else (int(v_sb.shape[1]) if len(sb_texts) > 0 else 0)
        )
        if len(sp_texts) > 0 and len(sb_texts) > 0 and int(v_sp.shape[1]) != int(v_sb.shape[1]):
            raise ValueError(
                f"Encoder dimension mismatch between spans ({v_sp.shape[1]}) and blocks ({v_sb.shape[1]})"
            )

        now = _utc_now_iso()
        with self._write_lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE;")
                conn.execute("DELETE FROM embed_vectors;")
                for ord_i, (sp, fmt_t, vec) in enumerate(zip(store.spans, sp_texts, v_sp, strict=True)):
                    conn.execute(
                        "INSERT INTO embed_vectors(entity_kind, entity_id, entity_ord, dim, text_sha256, vec_f32) "
                        "VALUES ('span', ?, ?, ?, ?, ?);",
                        (sp.span_id, ord_i, dim, _sha256_text(fmt_t), vec.astype("<f4", copy=False).tobytes()),
                    )
                for ord_i, (b, fmt_t, vec) in enumerate(zip(store.blocks, sb_texts, v_sb, strict=True)):
                    conn.execute(
                        "INSERT INTO embed_vectors(entity_kind, entity_id, entity_ord, dim, text_sha256, vec_f32) "
                        "VALUES ('sb', ?, ?, ?, ?, ?);",
                        (b.global_id, ord_i, dim, _sha256_text(fmt_t), vec.astype("<f4", copy=False).tobytes()),
                    )
                conn.execute(
                    "INSERT OR REPLACE INTO schema_meta(meta_key, meta_value, meta_blob, updated_at) "
                    "VALUES ('encoder_id', ?, NULL, ?);",
                    (str(encoder_id), now),
                )
                if dim > 0:
                    conn.execute(
                        "INSERT OR REPLACE INTO schema_meta(meta_key, meta_value, meta_blob, updated_at) "
                        "VALUES ('vector_dim', ?, NULL, ?);",
                        (str(dim), now),
                    )
                if len(sp_texts) > 0:
                    mean_vec = np.mean(v_sp, axis=0, keepdims=True).astype("<f4")
                    conn.execute(
                        "INSERT OR REPLACE INTO schema_meta(meta_key, meta_value, meta_blob, updated_at) "
                        "VALUES ('corpus_mean_f32', 'float32_le', ?, ?);",
                        (mean_vec.tobytes(), now),
                    )
                else:
                    conn.execute("DELETE FROM schema_meta WHERE meta_key = 'corpus_mean_f32';")
                conn.execute("COMMIT;")
            except Exception:
                conn.execute("ROLLBACK;")
                raise
            finally:
                conn.close()

        integrity = self.verify_integrity()
        return {
            "sqlite_path": str(self.db_path),
            "encoder_id": str(encoder_id),
            "vector_dim": dim,
            "spans_reembedded": len(sp_texts),
            "sbs_reembedded": len(sb_texts),
            "llm_calls": 0,
            "integrity": integrity,
            "integrity_ok": sum(integrity.values()) == 0,
            "elapsed_ms": round((_time.monotonic() - t0) * 1000.0, 1),
        }

    def save_runtime_state(
        self,
        runtime: DynamicSessionRuntime,
        *,
        persist_vectors: bool = True,
        sync_store: bool = True,
        touched_sessions: Sequence[str] | None = None,
    ) -> None:
        """Persist `DynamicSessionRuntime` store, per-session frontiers, canonical facets, and vector slab."""
        now = _utc_now_iso()
        prof = runtime.compile_profile or "companion"
        if sync_store:
            self.save_store(
                runtime.store,
                window_id="W_RUNTIME_SYNC",
                mode="dynamic",
                compile_profile=prof,
                encode_fn=runtime.encode_fn if persist_vectors else None,
                stage_d_siblings=runtime._cached_stage_d_siblings or None,
            )
        if touched_sessions is None:
            all_sessions = sorted(
                {sp.session_id for sp in runtime.store.spans}
                | set(runtime._session_last_msg_idx.keys())
                | set(runtime._rolled_over_by_session.keys())
            )
        else:
            all_sessions = sorted({str(s).strip() for s in touched_sessions if str(s).strip()})
        with self._write_lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE;")
                rt_meta = {
                    "domain": runtime.domain,
                    "scene": runtime.scene,
                    "compile_profile": runtime.compile_profile,
                    "max_frontier": runtime.max_frontier,
                    "max_open_frontier_spans": runtime.max_open_frontier_spans,
                    "max_spans_per_sb": runtime.max_spans_per_sb,
                    "wakeup_z_sig": runtime.wakeup_z_sig,
                    "canonical_facets": runtime.canonical_facets,
                    "facet_alias_map": runtime.facet_alias_map,
                    "next_msg_idx": runtime.next_msg_idx,
                    "last_consolidated_sb_idx": runtime._last_consolidated_sb_idx,
                }
                conn.execute(
                    "INSERT OR REPLACE INTO schema_meta(meta_key, meta_value, meta_blob, updated_at) VALUES ('runtime_config_json', ?, NULL, ?);",
                    (json.dumps(rt_meta, ensure_ascii=False), now),
                )
                if touched_sessions is None:
                    conn.execute("DELETE FROM session_frontiers;")
                for sid in all_sessions:
                    _, open_ids = runtime._open_frontier_blocks(sid)
                    pend_ids = [sp.span_id for sp in runtime._pending_frontier_spans(sid)]
                    rolled_ids = list(runtime._rolled_over_by_session.get(sid, ()))
                    last_midx = int(runtime._session_last_msg_idx.get(sid, 0))
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO session_frontiers(
                            session_id, last_msg_idx, open_frontier_ids_json, rolled_over_ids_json, pending_span_ids_json, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?);
                        """,
                        (
                            sid,
                            last_midx,
                            json.dumps(sorted(open_ids), ensure_ascii=False),
                            json.dumps(rolled_ids, ensure_ascii=False),
                            json.dumps(pend_ids, ensure_ascii=False),
                            now,
                        ),
                    )
                conn.execute("COMMIT;")
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK;")
                raise
            finally:
                conn.close()

    def restore_runtime(
        self,
        encode_fn: Callable[[list[str]], np.ndarray],
        *,
        expected_dim: int | None = None,
    ) -> DynamicSessionRuntime:
        """Restore `DynamicSessionRuntime` from SQLite WAL, hydrating precomputed float32 vectors with zero redundant encoding."""
        store, stage_d_sibs = self.load_store()
        v_sp, v_sb = self.load_precomputed_vectors(expected_dim=expected_dim)
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT meta_value FROM schema_meta WHERE meta_key = 'runtime_config_json';"
            ).fetchone()
            cfg = json.loads(row["meta_value"]) if row else {}
            rt = DynamicSessionRuntime(
                encode_fn,
                domain=cfg.get("domain", "chat"),
                scene=cfg.get("scene", "human_assistant"),
                compile_profile=cfg.get("compile_profile"),
                max_frontier=int(cfg.get("max_frontier", 3)),
                max_open_frontier_spans=int(cfg.get("max_open_frontier_spans", 12)),
                max_spans_per_sb=int(cfg.get("max_spans_per_sb", 16)),
                wakeup_z_sig=float(cfg.get("wakeup_z_sig", 2.8)),
                canonical_facets=cfg.get("canonical_facets", ()),
            )
            rt.register_canonical_facets(
                cfg.get("canonical_facets", ()), alias_map=cfg.get("facet_alias_map")
            )
            rt.store = store
            span_floor = max((sp.msg_idx for sp in store.spans), default=0) + 1
            rt.next_msg_idx = max(int(cfg.get("next_msg_idx") or 0), span_floor)
            rt._last_consolidated_sb_idx = int(cfg.get("last_consolidated_sb_idx", 0))
            rt._cached_stage_d_siblings = stage_d_sibs
            for fr in conn.execute("SELECT * FROM session_frontiers;").fetchall():
                sid = str(fr["session_id"])
                rt._session_last_msg_idx[sid] = int(fr["last_msg_idx"])
                rt._rolled_over_by_session[sid] = list(json.loads(fr["rolled_over_ids_json"]))
            if v_sp is not None and v_sb is not None:
                rt._readout_cache = TrueSpanReadout(
                    rt.store,
                    encode_fn,
                    domain=rt.domain,
                    compile_profile=rt.compile_profile,
                    precomputed_v_spans=v_sp,
                    precomputed_v_sbs=v_sb,
                )
                rt._readout_sig = (
                    len(rt.store.blocks),
                    len(rt.store.spans),
                    sum(len(b.spans) for b in rt.store.blocks),
                    len(rt.store.sealed_span_ids),
                    len(rt.store.noop_span_ids),
                    sum(
                        len(b.facets) + len(b.after) + len(b.updates) + len(b.contradicts)
                        for b in rt.store.blocks
                    ),
                )
            return rt
        finally:
            conn.close()

    def migrate_from_gen1_records(
        self,
        gen1_turns: Sequence[dict[str, Any]],
        gen1_nodes: Sequence[dict[str, Any]],
        *,
        encode_fn: Callable[[list[str]], np.ndarray] | None = None,
        resegment_prose: bool = False,
    ) -> dict[str, Any]:
        """
        Shadow-import `MR-Mem v0.1.0-gen1` turns and memory nodes into `TrueSpan v4.1.1` SQLite WAL store
        under `compile_profile='legacy'` with full tombstone sealing and vector pre-warming.
        """
        store = TrueSpanStore()
        turn_to_span_ids: dict[str, list[str]] = {}
        all_spans: list[Span] = []

        for idx, t in enumerate(gen1_turns, start=1):
            tid = str(t.get("turn_id") or f"T{idx}")
            sid = str(t.get("session_id") or "S_GEN1")
            role = str(t.get("role") or "user")
            content = str(t.get("content") or t.get("text") or "").strip()
            ts = str(t.get("created_at") or t.get("timestamp") or "")
            speaker = str(t.get("speaker") or ("User" if role == "user" else "Assistant"))
            if not content:
                continue
            if resegment_prose:
                sps = segment_single_message(
                    content, role, msg_idx=idx, session_id=sid, speaker=speaker, timestamp=ts
                )
            else:
                sps = [
                    Span(
                        span_id=f"M{idx}.1",
                        msg_id=f"M{idx}",
                        msg_idx=idx,
                        part_idx=1,
                        session_id=sid,
                        role=role,
                        speaker=speaker,
                        timestamp=ts,
                        kind="code" if content.startswith("```") else "prose",
                        full_text=content,
                        source_kind="user_authored",
                    )
                ]
            all_spans.extend(sps)
            turn_to_span_ids[tid] = [sp.span_id for sp in sps]

        for sp in all_spans:
            store.spans.append(sp)
            store.span_by_id[sp.span_id] = sp

        gen1_id_to_gid: dict[str, str] = {}
        for n_idx, nd in enumerate(gen1_nodes, start=1):
            old_id = str(nd.get("node_id") or nd.get("id") or f"G{n_idx}")
            gid = f"N{n_idx}"
            gen1_id_to_gid[old_id] = gid
            bound_sids: list[str] = []
            for ref_t in nd.get("turn_ids") or nd.get("span_ids") or ():
                rt_s = str(ref_t)
                if rt_s in turn_to_span_ids:
                    bound_sids.extend(turn_to_span_ids[rt_s])
                elif rt_s in store.span_by_id:
                    bound_sids.append(rt_s)
            first_sp = store.span_by_id.get(bound_sids[0]) if bound_sids else None
            is_deleted = bool(
                nd.get("deleted") or nd.get("archived") or nd.get("lifecycle") == "archived"
            )
            sb = StoredSB(
                global_id=gid,
                session_id=str(
                    nd.get("session_id") or (first_sp.session_id if first_sp else "S_GEN1")
                ),
                spans=list(dict.fromkeys(bound_sids)),
                text=str(nd.get("text") or nd.get("summary") or "").strip(),
                timestamp=str(
                    nd.get("created_at")
                    or nd.get("timestamp")
                    or (first_sp.timestamp if first_sp else "")
                ),
                standing=bool(nd.get("standing", False)),
                facets=list(nd.get("facets") or ())[:2],
                lifecycle="archived" if is_deleted else "active",
                compile_profile="legacy",
            )
            store.blocks.append(sb)
            store.block_by_id[gid] = sb

        for nd in gen1_nodes:
            old_id = str(nd.get("node_id") or nd.get("id") or "")
            gid = gen1_id_to_gid.get(old_id)
            if not gid:
                continue
            sb = store.block_by_id[gid]
            for r_after in nd.get("after") or ():
                ga = gen1_id_to_gid.get(str(r_after))
                if ga and ga != gid and ga not in sb.after:
                    sb.after.append(ga)
                    store.block_by_id[ga].continued_by.append(gid)
            for r_upd in nd.get("updates") or ():
                gu = gen1_id_to_gid.get(str(r_upd))
                if gu and gu != gid and gu not in sb.updates:
                    sb.updates.append(gu)
                    store.block_by_id[gu].updated_by.append(gid)
            for r_fgt in nd.get("forgets") or ():
                gf = gen1_id_to_gid.get(str(r_fgt))
                if gf:
                    sb.forgets.append(gf)
                    store.block_by_id[gf].lifecycle = "archived"
                    sb.lifecycle = "archived"

        store._recompute_sealed_spans()
        self.save_store(
            store,
            window_id="W_GEN1_MIGRATION",
            mode="migration",
            compile_profile="legacy",
            encode_fn=encode_fn,
        )
        now = _utc_now_iso()
        with self._write_lock:
            conn = self._connect()
            try:
                conn.execute(
                    "INSERT OR REPLACE INTO schema_meta(meta_key, meta_value, meta_blob, updated_at) VALUES ('migrated_from_gen1_at', ?, NULL, ?);",
                    (now, now),
                )
            finally:
                conn.close()
        audit = self.verify_integrity()
        return {
            "migrated_spans": len(store.spans),
            "migrated_sbs": len(store.blocks),
            "sealed_spans": len(store.sealed_span_ids),
            "id_map": gen1_id_to_gid,
            "integrity": audit,
        }

    def verify_integrity(self) -> dict[str, int]:
        """Execute all 5 invariant SQL audits from `STORAGE_SCHEMA_AND_MIGRATION_V41.md` (all 5 must equal 0)."""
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
                WHERE src_id = dst_id AND edge_kind IN ('after', 'updates', 'contradicts', 'stage_d_sibling');
            """,
            "updates_contradicts_collision": """
                SELECT COUNT(*) AS c
                FROM governance_edges e1
                JOIN governance_edges e2
                  ON ((e1.src_id = e2.src_id AND e1.dst_id = e2.dst_id) OR (e1.src_id = e2.dst_id AND e1.dst_id = e2.src_id))
                WHERE e1.edge_kind = 'contradicts' AND e2.edge_kind = 'updates';
            """,
            "corrupted_vector_blobs": """
                SELECT COUNT(*) AS c
                FROM embed_vectors
                WHERE length(vec_f32) <> (dim * 4);
            """,
        }
        conn = self._connect()
        try:
            res = {name: int(conn.execute(sql).fetchone()["c"]) for name, sql in queries.items()}
            violations = {k: v for k, v in res.items() if v != 0}
            if violations:
                raise AssertionError(f"SQLite storage invariant violation(s): {violations}")
            return res
        finally:
            conn.close()

    def backup_snapshot(self, target_path: str | Path) -> Path:
        """Create an atomic online consistent backup snapshot via `VACUUM INTO`."""
        dst = Path(target_path).resolve()
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            dst.unlink()
        conn = self._connect()
        try:
            escaped = str(dst).replace("'", "''")
            conn.execute(f"VACUUM INTO '{escaped}';")
            return dst
        finally:
            conn.close()
