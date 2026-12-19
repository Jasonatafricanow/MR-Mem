"""Proactive Inspiration Trigger Contract, Lineage-Root Negative Ledger & Pre-Turn Piggyback (`exp/v43`).

Implements:
1. Narrow downstream contract ``InspirationMaterial(material_id, content)`` compatible with
   ``Mind-Runtime lce_inspiration.py``.
2. Four zero-LLM deterministic hard admission gates (``check_inspiration_hard_gates``):
   - H1: Live Canonical Support (``lifecycle == 'active'``, unsealed, not superseded, ``known_at <= as_of``)
   - H2: Non-Trivial Tension Gate (blocks ``NONE`` / ``ROUTINE_LINEAR`` unless dual-live ``contradicts``)
   - H3: Cross-Session Independence (``>= 2`` distinct sessions for pairwise, ``>= 3`` for recurrence)
   - H4: Drift-Resistant Lineage-Root Blocklist & Idempotent Dedup (``rejected_inspirations``,
     ``rejected_stretch_pairs``, existing ``PENDING / RESERVED / CONSUMED`` pool)
3. Drift-resistant lineage root extraction (``canonical_lineage_root``) tracing ``after`` and
   ``updates``/``revises`` predecessors back to the earliest stable root ``sb_id``, ensuring
   tail appends never cause dismissed pairs to resurface.
4. Derived SQLite WAL persistence (``SQLiteInspirationStore``: ``inspiration_materials`` and
   ``rejected_inspirations``), 3-way feedback settlement (``settle_inspiration_feedback``),
   and automatic support-invalidation sweep (``revalidate_pending_inspirations``).
5. Slow-path sleep discovery (``discover_sleep_inspirations``) with hard mode caps
   (``DAYDREAM <= 3``, ``DREAM <= 10``), mandatory ``security.scrub_egress_text``, epistemic
   downgrade prefix ``[待核实推演 | 非既定事实]``, and zero internal ID/score leakage.
6. Relevance-gated pre-turn piggyback selection (``select_preturn_inspiration_piggyback``):
   zero writes to canonical ``spans`` / ``semantic_blocks``, at most 1 candidate when the user
   turn hits a matching ``ProjectTree`` or achieves whitened ``max_z >= 2.5`` on support SBs.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import threading
from collections import defaultdict, deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from mr_mem_aml.truespan.bitemporal_a4r import parse_iso_utc
from mr_mem_aml.truespan.engine import (
    StoredSB,
    TrueSpanReadout,
    TrueSpanStore,
    compute_whitened_null_z,
    tokenize_mixed,
)
from mr_mem_aml.truespan.project_tree import ProjectTreeForest
from mr_mem_aml.truespan.security import (
    contains_secret,
    extract_pii_matches,
    redact_pii_text,
    redact_secrets,
    scrub_egress_text,
)
from mr_mem_aml.truespan.storage_sqlite import SQLiteTrueSpanRepository
from mr_mem_aml.truespan.stretch import (
    SQLiteStretchStore,
    Stretch,
    StretchLink,
    _resolve_sb_timestamps,
    compute_pair_sha256,
    is_deterministic_fallback_card,
)

EPISTEMIC_DOWNGRADE_PREFIX = "[待核实推演 | 非既定事实]"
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

MODE_PACKAGE_CAPS: dict[str, int] = {
    "DAYDREAM": 3,
    "DREAM": 10,
}

_TRIVIAL_ARCHETYPES: frozenset[str] = frozenset({"", "NONE", "ROUTINE_LINEAR"})

_UNRESOLVED_TENSION_CUE_RE = re.compile(
    r"(?:待核查|待验证|待确认|待排查|待处理|待定|尚未|仍存在|仍持续|未解决|未闭合|"
    r"需进一步|继续排查|疑似|隐患|风险|矛盾|冲突|回归|todo|tbd|pending|unresolved|open)",
    re.IGNORECASE,
)

_INTERNAL_ID_LEAK_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:N\d+|B\d+|S\d+|M\d+\.\d+|SL_[A-Za-z0-9_]+|pir_[0-9a-f]{6,}|"
    r"insp_[A-Za-z0-9_]+|PT_\d+|SUB_\d+|S3_[A-Za-z0-9_]+)(?![A-Za-z0-9_])"
)
_INTERNAL_SCORE_LEAK_RE = re.compile(
    r"(?i)(?:conf(?:idence)?|score|max_z|z_score|rup_cos|op_cos|matter_cos)\s*[:=]\s*[-+]?\d+(?:\.\d+)?"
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


def _normalize_center_rows(vecs: np.ndarray, *, shrink_alpha: float = 1.0) -> np.ndarray:
    arr = np.asarray(vecs, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return arr
    if shrink_alpha > 0.0 and arr.shape[0] >= 3:
        mean_v = np.mean(arr, axis=0, keepdims=True).astype(np.float32)
        arr = arr - float(shrink_alpha) * mean_v
    norms = np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-8)
    return (arr / norms).astype(np.float32)


def _extract_json_array(raw_output: str) -> list[dict[str, Any]]:
    text = (raw_output or "").strip()
    if not text:
        return []
    m_fence = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text, re.IGNORECASE)
    if m_fence:
        text = m_fence.group(1).strip()
    lo = text.find("[")
    hi = text.rfind("]")
    if lo == -1 or hi < lo:
        return []
    try:
        parsed = json.loads(text[lo : hi + 1])
    except json.JSONDecodeError:
        return []
    if not isinstance(parsed, list):
        return []
    return [row for row in parsed if isinstance(row, dict)]


# ---------------------------------------------------------------------------
# Public Narrow Contract & Internal Record Dataclasses
# ---------------------------------------------------------------------------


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


@dataclass(frozen=True)
class HardGateResult:
    """Outcome of the four deterministic zero-LLM admission gates (H1-H4)."""

    passed: bool
    failed_gate: str | None = None  # "H1" | "H2" | "H3" | "H4" | None
    reason: str = ""
    pair_sig: str = ""
    distinct_sessions: tuple[str, ...] = ()
    root_anchors: tuple[str, ...] = ()


@dataclass
class InspirationCandidate:
    """Internal candidate structure before hard-gate filtering and LLM interpretation."""

    trigger_kind: str
    support_sb_ids: tuple[str, ...]
    stretches: tuple[Stretch, ...] = ()
    anchor_tree_ids: tuple[str, ...] = ()
    tree_id_or_archetype: str = ""
    primary_mech_tag: str = ""
    priority_score: float = 0.0
    stretch_pair_sha256: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Task 1.2: Drift-Resistant Lineage Root Anchor & Signatures
# ---------------------------------------------------------------------------


def _build_predecessor_graph(
    repository: TrueSpanStore | SQLiteTrueSpanRepository | Mapping[str, StoredSB],
) -> tuple[dict[str, set[str]], dict[str, int]]:
    """Return ``(predecessors_by_sb, order_by_sb)`` following ``after`` and ``updates``."""
    preds: dict[str, set[str]] = defaultdict(set)
    ord_map: dict[str, int] = {}

    if isinstance(repository, TrueSpanStore):
        for idx, blk in enumerate(repository.blocks):
            ord_map[blk.global_id] = idx
            preds.setdefault(blk.global_id, set())
            for p in (*blk.after, *blk.updates):
                if p and p != blk.global_id and p in repository.block_by_id:
                    preds[blk.global_id].add(p)
        return preds, ord_map

    if isinstance(repository, SQLiteTrueSpanRepository):
        conn = repository._connect()
        try:
            for r in conn.execute("SELECT global_id, sb_ord FROM semantic_blocks;").fetchall():
                gid = str(r["global_id"])
                ord_map[gid] = int(r["sb_ord"])
                preds.setdefault(gid, set())
            for r in conn.execute(
                "SELECT src_id, dst_id FROM governance_edges WHERE edge_kind IN ('after', 'updates');"
            ).fetchall():
                src = str(r["src_id"])
                dst = str(r["dst_id"])
                if src and dst and src != dst:
                    preds[src].add(dst)
        finally:
            conn.close()
        return preds, ord_map

    if isinstance(repository, Mapping):
        for idx, (gid, blk) in enumerate(repository.items()):
            ord_map[gid] = idx
            preds.setdefault(gid, set())
            for p in (*getattr(blk, "after", ()), *getattr(blk, "updates", ())):
                if p and p != gid and p in repository:
                    preds[gid].add(p)
        return preds, ord_map

    raise TypeError(f"Unsupported repository type for canonical_lineage_root: {type(repository)!r}")


def canonical_lineage_root(
    sb_id: str,
    repository: TrueSpanStore | SQLiteTrueSpanRepository | Mapping[str, StoredSB],
    *,
    _graph_cache: tuple[dict[str, set[str]], dict[str, int]] | None = None,
) -> str:
    """Trace backward along ``after`` and ``updates``/``revises`` predecessors to the earliest stable root ``sb_id``.

    Invariant under tail appends: appending new ``after`` or ``updates`` nodes to the end of a
    Line preserves the exact same root anchor.
    """
    target = str(sb_id or "").strip()
    if not target:
        return ""
    preds, ord_map = _graph_cache if _graph_cache is not None else _build_predecessor_graph(repository)
    if target not in preds and target not in ord_map:
        return target

    visited: set[str] = {target}
    queue: deque[str] = deque([target])
    roots: list[str] = []

    while queue:
        cur = queue.popleft()
        cur_preds = [p for p in preds.get(cur, ()) if p != cur]
        if not cur_preds:
            roots.append(cur)
            continue
        progressed = False
        for p in cur_preds:
            if p not in visited:
                visited.add(p)
                queue.append(p)
                progressed = True
        if not progressed and not any(p in visited and not preds.get(p) for p in cur_preds):
            # Defensive break on synthetic cycles: keep earliest cycle member as root
            roots.append(cur)

    pool = roots if roots else list(visited)
    pool.sort(key=lambda gid: (ord_map.get(gid, 10**9), _sb_numeric_key(gid)))
    return pool[0]


def _stretch_lineage_root(
    st: Stretch,
    repository: TrueSpanStore | SQLiteTrueSpanRepository | Mapping[str, StoredSB],
    *,
    graph_cache: tuple[dict[str, set[str]], dict[str, int]] | None = None,
) -> str:
    """Extract the earliest stable lineage root across a Stretch's head, members, and revised ancestors."""
    _, ord_map = graph_cache if graph_cache is not None else _build_predecessor_graph(repository)
    candidates = list(dict.fromkeys([st.head_sb_id, *st.member_sb_ids, *st.revises_sb_ids]))
    roots = [
        canonical_lineage_root(cid, repository, _graph_cache=graph_cache)
        for cid in candidates
        if cid
    ]
    roots = [r for r in roots if r]
    if not roots:
        return st.head_sb_id
    roots.sort(key=lambda gid: (ord_map.get(gid, 10**9), _sb_numeric_key(gid)))
    return roots[0]


def compute_pairwise_root_signature(trigger_kind: str, root_a: str, root_b: str) -> str:
    """Order-independent drift-resistant pairwise signature ``pir_<24-hex>``."""
    roots = sorted([str(root_a).strip(), str(root_b).strip()])
    payload = f"{trigger_kind.strip()}:{roots[0]}:{roots[1]}"
    return "pir_" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def compute_cohort_root_signature(
    root_a: str,
    root_b: str,
    tree_id_or_archetype: str,
    primary_mech_tag: str,
) -> str:
    """Drift-resistant recurrence cohort signature from the earliest two session roots + group key."""
    roots = sorted([str(root_a).strip(), str(root_b).strip()])
    payload = (
        f"{TRIGGER_SURFACE3_RECURRENCE}:{roots[0]}:{roots[1]}:"
        f"{tree_id_or_archetype.strip()}:{primary_mech_tag.strip()}"
    )
    return "pir_" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def _compute_cohort_roots_and_sig(
    support_sb_ids: Sequence[str],
    store: TrueSpanStore,
    tree_id_or_archetype: str,
    primary_mech_tag: str,
    *,
    graph_cache: tuple[dict[str, set[str]], dict[str, int]],
) -> tuple[str, tuple[str, ...]]:
    _, ord_map = graph_cache
    by_session: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for sid in support_sb_ids:
        blk = store.block_by_id.get(sid)
        if blk is None or not blk.session_id:
            continue
        root = canonical_lineage_root(sid, store, _graph_cache=graph_cache)
        by_session[blk.session_id].append((ord_map.get(root, 10**9), root))

    earliest_per_sess: list[tuple[int, str]] = []
    for entries in by_session.values():
        entries.sort(key=lambda x: (x[0], _sb_numeric_key(x[1])))
        earliest_per_sess.append(entries[0])
    earliest_per_sess.sort(key=lambda x: (x[0], _sb_numeric_key(x[1])))

    if len(earliest_per_sess) >= 2:
        r1, r2 = earliest_per_sess[0][1], earliest_per_sess[1][1]
    elif len(earliest_per_sess) == 1:
        r1 = r2 = earliest_per_sess[0][1]
    else:
        r1 = r2 = ""
    roots = tuple(sorted([r1, r2]))
    sig = compute_cohort_root_signature(roots[0], roots[1], tree_id_or_archetype, primary_mech_tag)
    return sig, roots


# ---------------------------------------------------------------------------
# Derived SQLite Persistence (`inspiration_materials` & `rejected_inspirations`)
# ---------------------------------------------------------------------------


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


def _has_dual_live_contradicts(
    sb_ids: Sequence[str],
    store: TrueSpanStore,
    *,
    as_of_ep: float | None = None,
    span_timestamps: Mapping[str, Mapping[str, str]] | None = None,
) -> bool:
    """True iff any SB in ``sb_ids`` participates in a dual-live ``contradicts`` edge."""
    for gid in sb_ids:
        blk = store.block_by_id.get(gid)
        if blk is None:
            continue
        ok_self, _ = _is_sb_live_canonical(
            gid, store, as_of_ep=as_of_ep, span_timestamps=span_timestamps
        )
        if not ok_self:
            continue
        for other_id in (*blk.contradicts, *blk.contradicted_by):
            if other_id == gid:
                continue
            ok_other, _ = _is_sb_live_canonical(
                other_id, store, as_of_ep=as_of_ep, span_timestamps=span_timestamps
            )
            if ok_other:
                return True
    return False


def check_inspiration_hard_gates(
    candidate: InspirationCandidate,
    store: TrueSpanStore,
    *,
    as_of: str | None = None,
    rejected_sigs: set[str] | None = None,
    rejected_stretch_pair_shas: set[str] | None = None,
    existing_pool_sigs: set[str] | None = None,
    span_timestamps: Mapping[str, Mapping[str, str]] | None = None,
    _graph_cache: tuple[dict[str, set[str]], dict[str, int]] | None = None,
) -> HardGateResult:
    """Apply all four zero-LLM deterministic hard admission gates (H1-H4) in strict order."""
    as_of_ep = _parse_epoch(as_of)
    graph_cache = _graph_cache if _graph_cache is not None else _build_predecessor_graph(store)

    # Pre-compute drift-resistant pair_sig & root anchors for auditability
    pair_sig = ""
    root_anchors: tuple[str, ...] = ()
    if candidate.trigger_kind in (TRIGGER_PREFIX_HAZARD, TRIGGER_CROSS_DOMAIN):
        if len(candidate.stretches) >= 2:
            ra = _stretch_lineage_root(candidate.stretches[0], store, graph_cache=graph_cache)
            rb = _stretch_lineage_root(candidate.stretches[1], store, graph_cache=graph_cache)
            root_anchors = tuple(sorted([ra, rb]))
            pair_sig = compute_pairwise_root_signature(candidate.trigger_kind, ra, rb)
        elif len(candidate.support_sb_ids) >= 2:
            ra = canonical_lineage_root(candidate.support_sb_ids[0], store, _graph_cache=graph_cache)
            rb = canonical_lineage_root(candidate.support_sb_ids[-1], store, _graph_cache=graph_cache)
            root_anchors = tuple(sorted([ra, rb]))
            pair_sig = compute_pairwise_root_signature(candidate.trigger_kind, ra, rb)
    elif candidate.trigger_kind == TRIGGER_SURFACE3_RECURRENCE:
        pair_sig, root_anchors = _compute_cohort_roots_and_sig(
            candidate.support_sb_ids,
            store,
            candidate.tree_id_or_archetype,
            candidate.primary_mech_tag,
            graph_cache=graph_cache,
        )

    # ---- H1: Live Canonical Support ----
    if not candidate.support_sb_ids:
        return HardGateResult(
            passed=False,
            failed_gate="H1",
            reason="empty_support_sb_ids",
            pair_sig=pair_sig,
            root_anchors=root_anchors,
        )
    for st in candidate.stretches:
        if as_of_ep is not None and st.known_at:
            st_ep = _parse_epoch(st.known_at)
            if st_ep is not None and st_ep > as_of_ep + 1e-6:
                return HardGateResult(
                    passed=False,
                    failed_gate="H1",
                    reason=f"future_stretch:{st.stretch_id}:{st.known_at}",
                    pair_sig=pair_sig,
                    root_anchors=root_anchors,
                )
    if as_of_ep is not None and candidate.metadata.get("derived_known_at"):
        dk_ep = _parse_epoch(str(candidate.metadata["derived_known_at"]))
        if dk_ep is not None and dk_ep > as_of_ep + 1e-6:
            return HardGateResult(
                passed=False,
                failed_gate="H1",
                reason=f"future_derived_link:{candidate.metadata['derived_known_at']}",
                pair_sig=pair_sig,
                root_anchors=root_anchors,
            )

    sessions_seen: list[str] = []
    for sb_id in candidate.support_sb_ids:
        ok, why = _is_sb_live_canonical(
            sb_id, store, as_of_ep=as_of_ep, span_timestamps=span_timestamps
        )
        if not ok:
            return HardGateResult(
                passed=False,
                failed_gate="H1",
                reason=why,
                pair_sig=pair_sig,
                root_anchors=root_anchors,
            )
        blk = store.block_by_id[sb_id]
        if blk.session_id and blk.session_id not in sessions_seen:
            sessions_seen.append(blk.session_id)

    distinct_sessions = tuple(sessions_seen)

    # ---- H2: Non-Trivial Tension Gate ----
    has_live_conflict = _has_dual_live_contradicts(
        candidate.support_sb_ids, store, as_of_ep=as_of_ep, span_timestamps=span_timestamps
    )
    if not has_live_conflict:
        if not candidate.stretches:
            return HardGateResult(
                passed=False,
                failed_gate="H2",
                reason="missing_process_stretches",
                pair_sig=pair_sig,
                distinct_sessions=distinct_sessions,
                root_anchors=root_anchors,
            )
        for st in candidate.stretches:
            arch = (st.arc_type or "NONE").strip().upper()
            is_open_frontier = not st.is_closed
            if not is_open_frontier and not st.is_process_bearing:
                return HardGateResult(
                    passed=False,
                    failed_gate="H2",
                    reason=f"not_process_bearing:{st.stretch_id}",
                    pair_sig=pair_sig,
                    distinct_sessions=distinct_sessions,
                    root_anchors=root_anchors,
                )
            if arch in _TRIVIAL_ARCHETYPES:
                # Allow open frontier S_cur in PREFIX_HAZARD_CHECK only if it explicitly carries
                # unresolved rupture/tension text (never ROUTINE_LINEAR!).
                if (
                    candidate.trigger_kind == TRIGGER_PREFIX_HAZARD
                    and is_open_frontier
                    and arch != "ROUTINE_LINEAR"
                    and (
                        bool(st.slot_rupture.strip())
                        or bool(_UNRESOLVED_TENSION_CUE_RE.search(st.stretch_summary or ""))
                        or any(
                            bool(
                                _UNRESOLVED_TENSION_CUE_RE.search(
                                    store.block_by_id[m].text
                                )
                            )
                            for m in st.member_sb_ids
                            if m in store.block_by_id
                        )
                    )
                ):
                    continue
                return HardGateResult(
                    passed=False,
                    failed_gate="H2",
                    reason=f"trivial_archetype:{st.stretch_id}:{arch or 'NONE'}",
                    pair_sig=pair_sig,
                    distinct_sessions=distinct_sessions,
                    root_anchors=root_anchors,
                )
            has_r_or_t = (
                bool(st.slot_rupture.strip())
                or bool(st.slot_operator.strip())
                or bool(st.slot_diagnosis.strip())
                or is_open_frontier
            )
            if not has_r_or_t:
                return HardGateResult(
                    passed=False,
                    failed_gate="H2",
                    reason=f"missing_rupture_or_tension_slot:{st.stretch_id}",
                    pair_sig=pair_sig,
                    distinct_sessions=distinct_sessions,
                    root_anchors=root_anchors,
                )

    # ---- H3: Cross-Session Independence ----
    min_sessions = 3 if candidate.trigger_kind == TRIGGER_SURFACE3_RECURRENCE else 2
    if len(distinct_sessions) < min_sessions:
        return HardGateResult(
            passed=False,
            failed_gate="H3",
            reason=f"insufficient_sessions:{len(distinct_sessions)}<{min_sessions}",
            pair_sig=pair_sig,
            distinct_sessions=distinct_sessions,
            root_anchors=root_anchors,
        )
    if (
        candidate.trigger_kind in (TRIGGER_PREFIX_HAZARD, TRIGGER_CROSS_DOMAIN)
        and len(candidate.stretches) >= 2
    ):
        sess_a = {
            store.block_by_id[m].session_id
            for m in candidate.stretches[0].member_sb_ids
            if m in store.block_by_id and store.block_by_id[m].session_id
        }
        sess_b = {
            store.block_by_id[m].session_id
            for m in candidate.stretches[1].member_sb_ids
            if m in store.block_by_id and store.block_by_id[m].session_id
        }
        if not sess_a or not sess_b or not sess_a.isdisjoint(sess_b):
            return HardGateResult(
                passed=False,
                failed_gate="H3",
                reason="overlapping_pair_sessions",
                pair_sig=pair_sig,
                distinct_sessions=distinct_sessions,
                root_anchors=root_anchors,
            )

    # ---- H4: Drift-Resistant Root-Signature Blocklist & Idempotent Dedup ----
    if not pair_sig:
        return HardGateResult(
            passed=False,
            failed_gate="H4",
            reason="empty_pair_sig",
            pair_sig=pair_sig,
            distinct_sessions=distinct_sessions,
            root_anchors=root_anchors,
        )
    if rejected_sigs and pair_sig in rejected_sigs:
        return HardGateResult(
            passed=False,
            failed_gate="H4",
            reason="blocked_by_rejected_inspirations",
            pair_sig=pair_sig,
            distinct_sessions=distinct_sessions,
            root_anchors=root_anchors,
        )
    if (
        rejected_stretch_pair_shas
        and candidate.stretch_pair_sha256
        and candidate.stretch_pair_sha256 in rejected_stretch_pair_shas
    ):
        return HardGateResult(
            passed=False,
            failed_gate="H4",
            reason="blocked_by_rejected_stretch_pairs",
            pair_sig=pair_sig,
            distinct_sessions=distinct_sessions,
            root_anchors=root_anchors,
        )
    if existing_pool_sigs and pair_sig in existing_pool_sigs:
        return HardGateResult(
            passed=False,
            failed_gate="H4",
            reason="duplicate_existing_material",
            pair_sig=pair_sig,
            distinct_sessions=distinct_sessions,
            root_anchors=root_anchors,
        )

    return HardGateResult(
        passed=True,
        failed_gate=None,
        reason="",
        pair_sig=pair_sig,
        distinct_sessions=distinct_sessions,
        root_anchors=root_anchors,
    )


# ---------------------------------------------------------------------------
# Task 1.2: Three-Way Feedback Settlement & Support Liveness Sweep
# ---------------------------------------------------------------------------


def settle_inspiration_feedback(
    inspiration_store: SQLiteInspirationStore,
    material_id: str,
    outcome: str,
    *,
    reason: str = "",
    store: TrueSpanStore | SQLiteTrueSpanRepository | None = None,
    root_anchors: Sequence[str] | None = None,
    now: str | datetime | None = None,
) -> dict[str, Any]:
    """Settle user/host feedback on an inspiration material without mutating canonical spans/sbs.

    Three-way semantics:
    1. ``CONSUMED`` / ``ACCEPTED``:
       Marks ``material_id`` as ``CONSUMED``. Canonical facts are ONLY written via the regular
       turn ``<mr_mem_proposal>`` commit path.
    2. ``DISMISSED`` / ``REJECTED_RELATION`` (``A + B -/-> E``):
       Marks ``material_id`` as ``DISMISSED`` and permanently records its drift-resistant
       ``pair_sig`` in ``rejected_inspirations``. Strictly NEVER modifies underlying ``spans/sbs``.
    3. ``INVALIDATED_BY_SUPPORT`` / ``FACT_NEGATED`` (``~A``):
       Marks ``material_id`` as ``INVALIDATED_BY_SUPPORT`` WITHOUT recording a negative relation
       in ``rejected_inspirations``.
    """
    norm = (outcome or "").strip().upper()
    alias_map = {
        "ACCEPTED": "CONSUMED",
        "ADOPTED": "CONSUMED",
        "CONSUMED": "CONSUMED",
        "DISMISSED": "DISMISSED",
        "REJECTED": "DISMISSED",
        "REJECTED_RELATION": "DISMISSED",
        "INVALIDATED": "INVALIDATED_BY_SUPPORT",
        "INVALIDATED_BY_SUPPORT": "INVALIDATED_BY_SUPPORT",
        "FACT_NEGATED": "INVALIDATED_BY_SUPPORT",
    }
    target_status = alias_map.get(norm)
    if target_status is None:
        raise ValueError(f"Unsupported inspiration settlement outcome: {outcome!r}")

    rec = inspiration_store.get_material(material_id)
    if rec is None:
        return {
            "found": False,
            "material_id": material_id,
            "status": None,
            "dismissed": False,
            "rejected_recorded": False,
        }

    if target_status == "DISMISSED":
        if rec.status not in ("PENDING", "RESERVED", "CONSUMED", "DISMISSED"):
            return {
                "found": True,
                "material_id": rec.material_id,
                "pair_sig": rec.pair_sig,
                "status": rec.status,
                "dismissed": False,
                "rejected_recorded": False,
            }

    inspiration_store.update_status(material_id, target_status, now=now)
    rejected_recorded = False
    if target_status == "DISMISSED":
        anchors: tuple[str, ...]
        if root_anchors is not None:
            anchors = tuple(sorted({str(a).strip() for a in root_anchors if str(a).strip()}))
        elif store is not None and rec.support_sb_ids:
            g_cache = _build_predecessor_graph(store)
            anchors = tuple(
                sorted(
                    {
                        canonical_lineage_root(sid, store, _graph_cache=g_cache)
                        for sid in rec.support_sb_ids
                    }
                )
            )
        else:
            anchors = rec.support_sb_ids
        inspiration_store.record_rejection(
            RejectedInspiration(
                pair_sig=rec.pair_sig,
                trigger_kind=rec.trigger_kind,
                root_anchors=anchors,
                dismissed_material_id=rec.material_id,
                reason=reason.strip() or "user_dismissed_relation",
                rejected_at=_iso_utc(_utc_now(now)),
            )
        )
        rejected_recorded = True

    return {
        "found": True,
        "material_id": rec.material_id,
        "pair_sig": rec.pair_sig,
        "status": target_status,
        "dismissed": target_status == "DISMISSED",
        "rejected_recorded": rejected_recorded,
    }


def revalidate_pending_inspirations(
    inspiration_store: SQLiteInspirationStore,
    store: TrueSpanStore,
    *,
    now: str | datetime | None = None,
    as_of: str | None = None,
    span_timestamps: Mapping[str, Mapping[str, str]] | None = None,
) -> dict[str, int]:
    """Sweep all ``PENDING`` / ``RESERVED`` materials, auto-expiring or invalidating stale support.

    Strictly never writes to ``spans`` / ``semantic_blocks`` and never inserts support-invalidated
    materials into ``rejected_inspirations``.
    """
    now_dt = _utc_now(now)
    now_ep = now_dt.timestamp()
    as_of_ep = _parse_epoch(as_of)

    with inspiration_store._write_lock:
        conn = inspiration_store._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            stats = inspiration_store._revalidate_in_tx(
                conn,
                store=store,
                now_ep=now_ep,
                as_of_ep=as_of_ep,
                span_timestamps=span_timestamps,
            )
            conn.execute("COMMIT;")
            return stats
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()


# ---------------------------------------------------------------------------
# Content Sanitizer & Epistemic Downgrade Enforcer
# ---------------------------------------------------------------------------


def sanitize_inspiration_content(raw_text: str, *, max_chars: int = 128) -> str:
    """Enforce egress scrub, zero internal ID/score leakage, epistemic prefix, and concise length."""
    cleaned = " ".join((raw_text or "").split())
    cleaned = scrub_egress_text(
        cleaned, trust_zone="cloud", redact_credentials=True, redact_pii=True
    )
    cleaned = redact_pii_text(redact_secrets(cleaned))
    cleaned = _INTERNAL_SCORE_LEAK_RE.sub("", cleaned)
    cleaned = _INTERNAL_ID_LEAK_RE.sub("", cleaned)
    # Remove any duplicate/variant epistemic prefix before adding canonical prefix
    cleaned = re.sub(
        r"^(?:\[\s*待核实推演\s*[|｜/]\s*非既定事实\s*\]\s*)+",
        "",
        cleaned,
    ).strip(" ：:;；,-—()（）[]")
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    if not cleaned:
        cleaned = "历史同类结构模式提示可能存在相似隐患，建议结合当前上下文逐项核实。"
    body_budget = max(24, max_chars - len(EPISTEMIC_DOWNGRADE_PREFIX) - 1)
    if len(cleaned) > body_budget:
        cleaned = cleaned[: body_budget - 1].rstrip(" ，,、;；。") + "…"
    return f"{EPISTEMIC_DOWNGRADE_PREFIX} {cleaned}"


def has_internal_leak(text: str) -> bool:
    """True iff text leaks internal IDs, scores, secrets, or high-sensitivity PII."""
    if not text:
        return False
    return bool(
        _INTERNAL_ID_LEAK_RE.search(text)
        or _INTERNAL_SCORE_LEAK_RE.search(text)
        or contains_secret(text)
        or extract_pii_matches(text)
    )


# ---------------------------------------------------------------------------
# Task 1.3: Three Deterministic Structural Triggers & Slow-Path Discovery
# ---------------------------------------------------------------------------


def _stretch_effective_rupture_text(st: Stretch, store: TrueSpanStore) -> str:
    if st.slot_rupture.strip():
        return st.slot_rupture.strip()
    if st.stretch_summary.strip():
        return st.stretch_summary.strip()
    parts = [
        store.block_by_id[m].text
        for m in st.member_sb_ids
        if m in store.block_by_id and store.block_by_id[m].text.strip()
    ]
    return " ".join(parts[:3])


def _stretch_anchor_trees(
    st: Stretch,
    project_forest: ProjectTreeForest | None,
) -> tuple[str, ...]:
    if project_forest is None:
        return ()
    trees: list[str] = []
    for mid in st.member_sb_ids:
        for tid in project_forest.sb_to_tree_ids.get(mid, ()):
            if tid not in trees:
                trees.append(tid)
    return tuple(trees)


def _discover_prefix_hazard_candidates(
    store: TrueSpanStore,
    stretches: Sequence[Stretch],
    encode_fn: Callable[[list[str]], np.ndarray] | None,
    *,
    project_forest: ProjectTreeForest | None,
    as_of_ep: float | None,
    recency_window_days: float = 21.0,
    min_rupture_cos: float = 0.40,
) -> list[InspirationCandidate]:
    """Trigger 1: ``PREFIX_HAZARD_CHECK`` (``P_cur -> R_cur => O_hist?``)."""
    if len(stretches) < 2:
        return []

    st_epochs = [
        _parse_epoch(st.known_at) or _parse_epoch(st.occurred_end) or 0.0 for st in stretches
    ]
    ref_ep = as_of_ep if as_of_ep is not None else max(st_epochs, default=0.0)
    recency_floor = ref_ep - recency_window_days * 86400.0 if ref_ep > 0.0 else 0.0

    # Identify recent/open frontier stretches (S_cur) and closed historical stretches (S_hist)
    sorted_indices = sorted(range(len(stretches)), key=lambda i: (st_epochs[i], stretches[i].stretch_id))
    recent_tail_set = set(sorted_indices[max(0, len(sorted_indices) - max(8, len(sorted_indices) // 4)) :])

    cur_indices: list[int] = []
    hist_indices: list[int] = []

    for idx, st in enumerate(stretches):
        arch = (st.arc_type or "NONE").strip().upper()
        if arch == "ROUTINE_LINEAR":
            continue
        is_open = not st.is_closed
        has_tension_text = bool(
            _UNRESOLVED_TENSION_CUE_RE.search(st.slot_operator or "")
            or _UNRESOLVED_TENSION_CUE_RE.search(st.slot_rupture or "")
            or _UNRESOLVED_TENSION_CUE_RE.search(st.stretch_summary or "")
        )
        has_live_conf = _has_dual_live_contradicts(st.member_sb_ids, store, as_of_ep=as_of_ep)
        is_recent = (st_epochs[idx] >= recency_floor and st_epochs[idx] > 0.0) or (idx in recent_tail_set)

        if is_open or (is_recent and (has_tension_text or has_live_conf or arch not in _TRIVIAL_ARCHETYPES)):
            if bool(_stretch_effective_rupture_text(st, store)):
                cur_indices.append(idx)

        if (
            st.is_closed
            and st.is_process_bearing
            and arch not in _TRIVIAL_ARCHETYPES
            and not is_deterministic_fallback_card(st)
            and bool(st.slot_rupture.strip())
            and bool(st.slot_operator.strip())
        ):
            hist_indices.append(idx)

    if not cur_indices or not hist_indices:
        return []

    # Encode rupture texts for similarity matching
    all_idx = sorted(set(cur_indices) | set(hist_indices))
    pos_of = {idx: pos for pos, idx in enumerate(all_idx)}
    rup_texts = [_stretch_effective_rupture_text(stretches[i], store) for i in all_idx]

    if encode_fn is not None and rup_texts:
        alpha = min(1.0, max(0.0, (len(all_idx) - 8) / 16.0))
        v_rup = _normalize_center_rows(encode_fn(rup_texts), shrink_alpha=alpha)
        rup_sim = (v_rup @ v_rup.T).astype(np.float32)
    else:
        # Lexical fallback when encode_fn is omitted
        toks = [set(tokenize_mixed(t)) for t in rup_texts]
        n = len(all_idx)
        rup_sim = np.zeros((n, n), dtype=np.float32)
        for a in range(n):
            for b in range(n):
                if toks[a] and toks[b]:
                    rup_sim[a, b] = len(toks[a] & toks[b]) / math.sqrt(len(toks[a]) * len(toks[b]))

    candidates: list[InspirationCandidate] = []
    seen_pairs: set[tuple[str, str]] = set()

    for ci in cur_indices:
        sc = stretches[ci]
        sc_arch = (sc.arc_type or "NONE").strip().upper()
        sc_tags = set(sc.operator_tags)
        sc_sess = set(sc.session_ids)
        best_match: tuple[float, int] | None = None

        for hi in hist_indices:
            if hi == ci:
                continue
            sh = stretches[hi]
            # Strictly earlier historical stretch
            if st_epochs[hi] >= st_epochs[ci] and st_epochs[ci] > 0.0:
                continue
            if not sc_sess.isdisjoint(set(sh.session_ids)):
                continue
            sh_arch = (sh.arc_type or "NONE").strip().upper()
            if sc.is_closed and sc_arch not in _TRIVIAL_ARCHETYPES and sc_arch != sh_arch:
                continue
            rc = float(rup_sim[pos_of[ci], pos_of[hi]])
            tag_ov = len(sc_tags & set(sh.operator_tags))
            eff_min = (min_rupture_cos - 0.10) if tag_ov > 0 else min_rupture_cos
            if rc < eff_min:
                continue
            open_bonus = 0.20 if not sc.is_closed else 0.0
            unresolved_bonus = (
                0.12 if _UNRESOLVED_TENSION_CUE_RE.search(sc.slot_operator or "") else 0.0
            )
            score = rc + 0.12 * min(tag_ov, 2) + open_bonus + unresolved_bonus
            if best_match is None or score > best_match[0]:
                best_match = (score, hi)

        if best_match is not None:
            score, hi = best_match
            sh = stretches[hi]
            pkey = tuple(sorted((sc.stretch_id, sh.stretch_id)))
            if pkey in seen_pairs:
                continue
            seen_pairs.add(pkey)
            support_ids = tuple(dict.fromkeys([*sc.member_sb_ids, *sh.member_sb_ids]))
            trees = tuple(
                dict.fromkeys(
                    [*_stretch_anchor_trees(sc, project_forest), *_stretch_anchor_trees(sh, project_forest)]
                )
            )
            candidates.append(
                InspirationCandidate(
                    trigger_kind=TRIGGER_PREFIX_HAZARD,
                    support_sb_ids=support_ids,
                    stretches=(sc, sh),
                    anchor_tree_ids=trees,
                    priority_score=round(float(score), 4),
                    stretch_pair_sha256=compute_pair_sha256(sc.stretch_sha256, sh.stretch_sha256),
                    metadata={
                        "current_stretch_id": sc.stretch_id,
                        "history_stretch_id": sh.stretch_id,
                        "rupture_cos": round(float(rup_sim[pos_of[ci], pos_of[hi]]), 4),
                        "is_open_current": not sc.is_closed,
                    },
                )
            )

    candidates.sort(key=lambda c: (-c.priority_score, c.stretches[0].stretch_id, c.stretches[1].stretch_id))
    return candidates


def _discover_cross_domain_bridge_candidates(
    stretches: Sequence[Stretch],
    stretch_links: Sequence[StretchLink],
    *,
    project_forest: ProjectTreeForest | None,
    min_analogy_conf: float = 0.82,
    min_bridge_conf: float = 0.80,
) -> list[InspirationCandidate]:
    """Trigger 2: ``CROSS_DOMAIN_BRIDGE`` (high-confidence ``SURFACE2_ANALOGY`` or delayed root-cause bridge)."""
    st_by_id = {s.stretch_id: s for s in stretches}
    candidates: list[InspirationCandidate] = []
    for lk in stretch_links:
        sa = st_by_id.get(lk.stretch_a_id)
        sb = st_by_id.get(lk.stretch_b_id)
        if sa is None or sb is None:
            continue
        if lk.link_kind == "SURFACE2_ANALOGY":
            if lk.confidence < min_analogy_conf:
                continue
        elif lk.link_kind == "CROSS_SESSION_BRIDGE":
            if lk.confidence < min_bridge_conf:
                continue
        else:
            continue

        support_ids = tuple(dict.fromkeys([*sa.member_sb_ids, *sb.member_sb_ids]))
        trees = tuple(
            dict.fromkeys(
                [*_stretch_anchor_trees(sa, project_forest), *_stretch_anchor_trees(sb, project_forest)]
            )
        )
        priority = float(lk.confidence) + (0.08 if lk.link_kind == "SURFACE2_ANALOGY" else 0.05)
        candidates.append(
            InspirationCandidate(
                trigger_kind=TRIGGER_CROSS_DOMAIN,
                support_sb_ids=support_ids,
                stretches=(sa, sb),
                anchor_tree_ids=trees,
                priority_score=round(priority, 4),
                stretch_pair_sha256=compute_pair_sha256(sa.stretch_sha256, sb.stretch_sha256),
                metadata={
                    "link_id": lk.link_id,
                    "link_kind": lk.link_kind,
                    "confidence": float(lk.confidence),
                    "rationale": lk.rationale,
                    "slot_alignment": dict(lk.slot_alignment),
                    "derived_known_at": lk.derived_known_at,
                },
            )
        )

    candidates.sort(key=lambda c: (-c.priority_score, c.metadata.get("link_id", "")))
    return candidates


def _discover_recurrence_upgrade_candidates(
    store: TrueSpanStore,
    stretches: Sequence[Stretch],
    *,
    project_forest: ProjectTreeForest | None,
    as_of_ep: float | None,
    recency_window_days: float = 21.0,
) -> list[InspirationCandidate]:
    """Trigger 3: ``SURFACE3_RECURRENCE_UPGRADE`` (>= 3 independent sessions in same tree or (arc, mech))."""
    non_routine: list[Stretch] = []
    for st in stretches:
        arch = (st.arc_type or "NONE").strip().upper()
        if arch in _TRIVIAL_ARCHETYPES:
            continue
        if not st.is_process_bearing:
            continue
        if is_deterministic_fallback_card(st):
            continue
        if not (st.slot_rupture.strip() or st.slot_operator.strip()):
            continue
        non_routine.append(st)

    if len(non_routine) < 3:
        return []

    st_epochs = {
        st.stretch_id: (_parse_epoch(st.known_at) or _parse_epoch(st.occurred_end) or 0.0)
        for st in non_routine
    }
    ref_ep = as_of_ep if as_of_ep is not None else max(st_epochs.values(), default=0.0)
    recency_floor = ref_ep - recency_window_days * 86400.0 if ref_ep > 0.0 else 0.0

    # Group by (tree_id, primary_mech_tag) and by (arc_type, primary_mech_tag)
    groups: dict[tuple[str, str], list[Stretch]] = defaultdict(list)
    for st in non_routine:
        mech_tag = st.operator_tags[0] if st.operator_tags else st.arc_type
        trees = _stretch_anchor_trees(st, project_forest)
        for tid in trees:
            groups[(tid, mech_tag)].append(st)
        groups[(st.arc_type, mech_tag)].append(st)

    candidates: list[InspirationCandidate] = []
    seen_member_sets: set[tuple[str, ...]] = set()

    for (group_key, mech_tag), members in sorted(groups.items()):
        # Order chronologically
        ordered = sorted(members, key=lambda s: (st_epochs[s.stretch_id], s.stretch_id))
        sess_set: set[str] = set()
        for s in ordered:
            for mid in s.member_sb_ids:
                blk = store.block_by_id.get(mid)
                if blk is not None and blk.session_id:
                    sess_set.add(blk.session_id)
        if len(sess_set) < 3:
            continue

        latest_ep = max(st_epochs[s.stretch_id] for s in ordered)
        if ref_ep > 0.0 and latest_ep > 0.0 and latest_ep < recency_floor:
            continue

        # Select representative stretches (earliest 2 distinct sessions + latest distinct session, up to 5)
        picked: list[Stretch] = []
        picked_sessions: set[str] = set()
        for s in ordered:
            s_sess = set(s.session_ids)
            if s_sess - picked_sessions:
                picked.append(s)
                picked_sessions.update(s_sess)
            if len(picked) >= 3:
                break
        if ordered[-1] not in picked:
            picked.append(ordered[-1])
        if len(picked) < 3:
            for s in ordered:
                if s not in picked:
                    picked.append(s)
                if len(picked) >= 3:
                    break

        mkey = tuple(sorted(s.stretch_id for s in picked))
        if mkey in seen_member_sets:
            continue
        seen_member_sets.add(mkey)

        support_ids = tuple(dict.fromkeys(mid for s in picked for mid in s.member_sb_ids))
        anchor_trees: list[str] = []
        if project_forest is not None and any(t.tree_id == group_key for t in project_forest.trees):
            anchor_trees.append(group_key)
        for s in picked:
            for tid in _stretch_anchor_trees(s, project_forest):
                if tid not in anchor_trees:
                    anchor_trees.append(tid)

        is_tree_group = group_key in anchor_trees
        priority = 0.78 + 0.04 * min(len(sess_set), 6) + (0.06 if is_tree_group else 0.0)
        candidates.append(
            InspirationCandidate(
                trigger_kind=TRIGGER_SURFACE3_RECURRENCE,
                support_sb_ids=support_ids,
                stretches=tuple(picked),
                anchor_tree_ids=tuple(anchor_trees),
                tree_id_or_archetype=group_key,
                primary_mech_tag=mech_tag,
                priority_score=round(priority, 4),
                metadata={
                    "group_key": group_key,
                    "primary_mech_tag": mech_tag,
                    "distinct_session_count": len(sess_set),
                    "total_group_stretches": len(ordered),
                    "is_tree_group": is_tree_group,
                },
            )
        )

    candidates.sort(key=lambda c: (-c.priority_score, c.tree_id_or_archetype, c.primary_mech_tag))
    return candidates


def _build_interpreter_prompt(
    batch: Sequence[tuple[str, InspirationCandidate]],
    *,
    store: TrueSpanStore,
) -> tuple[str, int]:
    """Build egress-scrubbed interpreter prompt for a bounded candidate batch.

    Returns ``(scrubbed_prompt, leak_count_after_scrub)``.
    """
    lines = [
        "你是慢路径主动灵感解释器。请基于以下通过四道硬门禁的结构候选，为每条候选判断是否有足够信息量生成可证伪、非空洞的主动探讨提示。",
        "",
        "## 严格输出规范（宁缺毋滥）",
        "1. 若候选仅为泛泛的常规流程或缺乏具体可核查抓手，必须判 `REJECT`。",
        "2. `PREFIX_HAZARD_CHECK`：基于历史段 `O_hist / T_hist` 针对当前前沿 `P_cur -> R_cur` 写 1-2 句**可证伪核查建议**（严禁断言未发生事实）。",
        "3. `CROSS_DOMAIN_BRIDGE`：简明点出跨项目结构同构或延迟根因合龙点，给出 1 句探讨性对照核查。",
        "4. `SURFACE3_RECURRENCE_UPGRADE`：指出同类机制在多场独立会话中反复复现，建议从局部补丁升级为公共守卫或契约重构。",
        "5. 每条 `content` 控制在 45-95 字以内，探讨口吻，严禁出现内部编号（如 N12/S34/M1.0/SL_xxx/pir_xxx）或分数数值。",
        "",
        '仅输出严格 JSON 数组：`[{"cand_id":"C1","verdict":"ACCEPT"|"REJECT","content":"...","reason":"1句依据"}]`',
        "",
        "## 候选包",
    ]
    for cid, cand in batch:
        lines.append(f"### {cid} | trigger_kind={cand.trigger_kind}")
        if cand.trigger_kind == TRIGGER_PREFIX_HAZARD and len(cand.stretches) >= 2:
            sc, sh = cand.stretches[0], cand.stretches[1]
            lines.extend(
                [
                    f"[当前前沿段] 摘要: {sc.stretch_summary or _stretch_effective_rupture_text(sc, store)}",
                    f"  预期P: {sc.slot_expectation} | 偏差R: {sc.slot_rupture} | 现处置: {sc.slot_operator}",
                    f"[历史已收口段] 摘要: {sh.stretch_summary}",
                    f"  预期P: {sh.slot_expectation} | 偏差R: {sh.slot_rupture} | 诊断: {sh.slot_diagnosis} | 处置O: {sh.slot_operator}",
                ]
            )
        elif cand.trigger_kind == TRIGGER_CROSS_DOMAIN and len(cand.stretches) >= 2:
            sa, sb = cand.stretches[0], cand.stretches[1]
            lines.extend(
                [
                    f"[关联类型] {cand.metadata.get('link_kind', '')} | 依据: {cand.metadata.get('rationale', '')}",
                    f"[段A] 摘要: {sa.stretch_summary} | R: {sa.slot_rupture} | O: {sa.slot_operator}",
                    f"[段B] 摘要: {sb.stretch_summary} | R: {sb.slot_rupture} | O: {sb.slot_operator}",
                ]
            )
        else:
            lines.append(
                f"[复现同群] group={cand.tree_id_or_archetype} | mech={cand.primary_mech_tag} | "
                f"sessions={cand.metadata.get('distinct_session_count', 0)}"
            )
            for idx, st in enumerate(cand.stretches[:4], start=1):
                lines.append(
                    f"  [复现实例{idx}] 摘要: {st.stretch_summary} | R: {st.slot_rupture} | O: {st.slot_operator}"
                )

    raw_prompt = "\n".join(lines)
    scrubbed = scrub_egress_text(
        raw_prompt, trust_zone="cloud", redact_credentials=True, redact_pii=True
    )
    scrubbed = redact_pii_text(redact_secrets(scrubbed))
    leaks = int(contains_secret(scrubbed)) + len(extract_pii_matches(scrubbed))
    return scrubbed, leaks


def _deterministic_interpret_candidate(cand: InspirationCandidate, store: TrueSpanStore) -> str:
    """Zero-LLM deterministic falsifiable inspiration synthesis for offline/unit-test mode."""
    if cand.trigger_kind == TRIGGER_PREFIX_HAZARD and len(cand.stretches) >= 2:
        sc, sh = cand.stretches[0], cand.stretches[1]
        cur_hint = (sc.slot_rupture or sc.stretch_summary or _stretch_effective_rupture_text(sc, store))[:36]
        op_hint = (sh.slot_operator or sh.slot_diagnosis or sh.stretch_summary)[:46]
        return sanitize_inspiration_content(
            f"当前“{cur_hint}”与历史同类偏差结构相似，建议核查是否也需要“{op_hint}”以防同类隐患重演。"
        )
    if cand.trigger_kind == TRIGGER_CROSS_DOMAIN and len(cand.stretches) >= 2:
        sa, sb = cand.stretches[0], cand.stretches[1]
        rat = str(cand.metadata.get("rationale") or "").strip()
        if rat:
            return sanitize_inspiration_content(
                f"跨场结构对照提示：{rat[:68]}，可核查两侧守卫或排障策略是否能互为参考。"
            )
        op_a = (sa.slot_operator or sa.stretch_summary)[:34]
        op_b = (sb.slot_operator or sb.stretch_summary)[:34]
        return sanitize_inspiration_content(
            f"两段跨场经历呈现相近失真与修补机制（{op_a} / {op_b}），建议核查底层契约能否复用同一守卫。"
        )
    mech = cand.primary_mech_tag or cand.tree_id_or_archetype
    sample_op = (
        cand.stretches[-1].slot_operator
        or cand.stretches[-1].slot_rupture
        or cand.stretches[-1].stretch_summary
        if cand.stretches
        else ""
    )[:42]
    return sanitize_inspiration_content(
        f"同类机制（{mech}）已在多场独立会话中反复复现（近期涉及“{sample_op}”），建议评估升级为统一公共守卫或契约重构。"
    )


def _select_balanced_frontier(
    candidates: Sequence[tuple[InspirationCandidate, HardGateResult]],
    cap: int,
) -> list[tuple[InspirationCandidate, HardGateResult]]:
    """Deterministically select up to ``cap`` top candidates with round-robin diversity across triggers."""
    if len(candidates) <= cap:
        return list(candidates)
    by_kind: dict[str, list[tuple[InspirationCandidate, HardGateResult]]] = defaultdict(list)
    for pair in candidates:
        by_kind[pair[0].trigger_kind].append(pair)
    for k in by_kind:
        by_kind[k].sort(key=lambda x: (-x[0].priority_score, x[1].pair_sig))

    selected: list[tuple[InspirationCandidate, HardGateResult]] = []
    seen_sigs: set[str] = set()
    order = (TRIGGER_CROSS_DOMAIN, TRIGGER_PREFIX_HAZARD, TRIGGER_SURFACE3_RECURRENCE)
    # Round-robin pick so all 3 triggers get representation within the hard cap
    idx_map = {k: 0 for k in order}
    while len(selected) < cap:
        progressed = False
        for k in order:
            lst = by_kind.get(k, [])
            while idx_map[k] < len(lst):
                item = lst[idx_map[k]]
                idx_map[k] += 1
                if item[1].pair_sig not in seen_sigs:
                    seen_sigs.add(item[1].pair_sig)
                    selected.append(item)
                    progressed = True
                    break
            if len(selected) >= cap:
                break
        if not progressed:
            break
    return selected


def discover_sleep_inspirations(
    store: TrueSpanStore,
    stretches: Sequence[Stretch],
    *,
    inspiration_store: SQLiteInspirationStore,
    stretch_links: Sequence[StretchLink] = (),
    stretch_repo: SQLiteStretchStore | None = None,
    project_forest: ProjectTreeForest | None = None,
    encode_fn: Callable[[list[str]], np.ndarray] | None = None,
    llm_fn: Callable[[str], str] | None = None,
    mode: str = "DREAM",
    max_packages: int | None = None,
    as_of: str | None = None,
    now: str | datetime | None = None,
    ttl_days: int = DEFAULT_INSPIRATION_TTL_DAYS,
    recency_window_days: float = 21.0,
    min_rupture_cos: float = 0.40,
    min_analogy_conf: float = 0.82,
    min_bridge_conf: float = 0.80,
    span_timestamps: Mapping[str, Mapping[str, str]] | None = None,
    revalidation_lock: threading.RLock | threading.Lock | None = None,
    live_store_fn: Callable[[], TrueSpanStore] | None = None,
    skip_initial_revalidation: bool = False,
    allow_deterministic_offline_accept: bool = False,
) -> dict[str, Any]:
    """Slow-path sleep/idle inspiration discovery pipeline (0 LLM on query path, 0 writes to spans/sbs).

    Enforces:
    - Hard mode cap: ``DAYDREAM <= 3``, ``DREAM <= 10``.
    - All four deterministic hard gates (H1-H4) before any interpreter LLM call.
    - Mandatory ``security.scrub_egress_text`` before outbound interpreter calls.
    - Epistemic downgrade prefix + zero internal ID/score/secret leakage on stored materials.
    - Idempotent re-runs: second incremental-free ``DREAM`` pass submits ``0`` packages to LLM.
    - Optimistic live revalidation before commit when ``live_store_fn`` is provided: external
      ``llm_fn`` runs unlocked on the read-only snapshot, then every candidate's support blocks
      are re-checked against live canonical H1 state under ``revalidation_lock`` before insert.
    """
    mode_norm = (mode or "DREAM").strip().upper()
    if mode_norm not in MODE_PACKAGE_CAPS:
        raise ValueError(f"Unsupported inspiration discovery mode: {mode!r}; expected DAYDREAM or DREAM")
    hard_cap = MODE_PACKAGE_CAPS[mode_norm]
    eff_cap = hard_cap if max_packages is None else max(0, min(int(max_packages), hard_cap))

    as_of_ep = _parse_epoch(as_of)
    now_dt = _utc_now(now or as_of)
    now_iso = _iso_utc(now_dt)
    expires_iso = _iso_utc(now_dt + timedelta(days=max(1, int(ttl_days))))

    # 1. Revalidate existing pending inspirations before discovery (unless caller handles under lock)
    if skip_initial_revalidation:
        reval_stats = {"checked": 0, "valid": 0, "expired": 0, "invalidated_by_support": 0}
    else:
        reval_stats = revalidate_pending_inspirations(
            inspiration_store,
            store,
            now=now_dt,
            as_of=as_of,
            span_timestamps=span_timestamps,
        )

    # 2. Stretch-level funnel census (for transparent H1-H4 funnel reporting)
    graph_cache = _build_predecessor_graph(store)
    visible_stretches: list[Stretch] = []
    routine_linear_total = 0
    routine_linear_blocked = 0
    stretch_h1_pass = 0
    stretch_h2_pass = 0

    for st in stretches:
        if as_of_ep is not None and st.known_at:
            s_ep = _parse_epoch(st.known_at)
            if s_ep is not None and s_ep > as_of_ep + 1e-6:
                continue
        visible_stretches.append(st)
        arch = (st.arc_type or "NONE").strip().upper()
        if arch == "ROUTINE_LINEAR":
            routine_linear_total += 1
        all_live = bool(st.member_sb_ids) and all(
            _is_sb_live_canonical(m, store, as_of_ep=as_of_ep, span_timestamps=span_timestamps)[0]
            for m in st.member_sb_ids
        )
        if not all_live:
            if arch == "ROUTINE_LINEAR":
                routine_linear_blocked += 1
            continue
        stretch_h1_pass += 1
        has_conf = _has_dual_live_contradicts(
            st.member_sb_ids, store, as_of_ep=as_of_ep, span_timestamps=span_timestamps
        )
        if (
            arch in _TRIVIAL_ARCHETYPES
            and not has_conf
            and not (not st.is_closed and arch != "ROUTINE_LINEAR")
        ) or (st.is_closed and not st.is_process_bearing and not has_conf):
            if arch == "ROUTINE_LINEAR":
                routine_linear_blocked += 1
            continue
        stretch_h2_pass += 1

    visible_links = [
        lk
        for lk in stretch_links
        if as_of_ep is None
        or not lk.derived_known_at
        or (_parse_epoch(lk.derived_known_at) or 0.0) <= as_of_ep + 1e-6
    ]

    # 3. Run the 3 deterministic structural triggers (0 LLM)
    cands_prefix = _discover_prefix_hazard_candidates(
        store,
        visible_stretches,
        encode_fn,
        project_forest=project_forest,
        as_of_ep=as_of_ep,
        recency_window_days=recency_window_days,
        min_rupture_cos=min_rupture_cos,
    )
    cands_cross = _discover_cross_domain_bridge_candidates(
        visible_stretches,
        visible_links,
        project_forest=project_forest,
        min_analogy_conf=min_analogy_conf,
        min_bridge_conf=min_bridge_conf,
    )
    cands_recur = _discover_recurrence_upgrade_candidates(
        store,
        visible_stretches,
        project_forest=project_forest,
        as_of_ep=as_of_ep,
        recency_window_days=recency_window_days,
    )
    raw_candidates = [*cands_cross, *cands_prefix, *cands_recur]

    # 4. Evaluate H1-H4 hard gates deterministically
    rejected_sigs = inspiration_store.load_rejected_sigs()
    existing_pool_sigs = inspiration_store.load_active_or_consumed_sigs()
    rejected_stretch_shas = inspiration_store.load_rejected_stretch_pair_shas()
    if stretch_repo is not None:
        rejected_stretch_shas |= stretch_repo.load_rejected_pair_shas()

    blocked_counts: dict[str, int] = {"H1": 0, "H2": 0, "H3": 0, "H4": 0}
    h1_to_h3_survivors: list[tuple[InspirationCandidate, HardGateResult]] = []
    rejected_examples: list[dict[str, Any]] = []
    seen_h13_sigs: set[str] = set()

    for cand in raw_candidates:
        # Check H1-H3 first (passing empty blocklists) so we get deterministic frontier before H4
        res_h13 = check_inspiration_hard_gates(
            cand,
            store,
            as_of=as_of,
            rejected_sigs=None,
            rejected_stretch_pair_shas=None,
            existing_pool_sigs=None,
            span_timestamps=span_timestamps,
            _graph_cache=graph_cache,
        )
        if not res_h13.passed:
            assert res_h13.failed_gate is not None
            blocked_counts[res_h13.failed_gate] += 1
            if len(rejected_examples) < 20:
                rejected_examples.append(
                    {
                        "trigger_kind": cand.trigger_kind,
                        "stage": res_h13.failed_gate,
                        "reason": res_h13.reason,
                        "support_sb_ids": list(cand.support_sb_ids),
                    }
                )
            continue
        if res_h13.pair_sig in seen_h13_sigs:
            blocked_counts["H4"] += 1
            continue
        seen_h13_sigs.add(res_h13.pair_sig)
        h1_to_h3_survivors.append((cand, res_h13))

    # Select bounded deterministic top-K frontier BEFORE applying H4 so incremental-free reruns submit 0
    frontier = _select_balanced_frontier(h1_to_h3_survivors, eff_cap)

    to_submit: list[tuple[InspirationCandidate, HardGateResult]] = []
    for cand, _ in frontier:
        res_full = check_inspiration_hard_gates(
            cand,
            store,
            as_of=as_of,
            rejected_sigs=rejected_sigs,
            rejected_stretch_pair_shas=rejected_stretch_shas,
            existing_pool_sigs=existing_pool_sigs,
            span_timestamps=span_timestamps,
            _graph_cache=graph_cache,
        )
        if not res_full.passed:
            assert res_full.failed_gate is not None
            blocked_counts[res_full.failed_gate] += 1
            if len(rejected_examples) < 20:
                rejected_examples.append(
                    {
                        "trigger_kind": cand.trigger_kind,
                        "stage": res_full.failed_gate,
                        "reason": res_full.reason,
                        "pair_sig": res_full.pair_sig,
                    }
                )
            continue
        to_submit.append((cand, res_full))

    # Count any remaining non-frontier H4 hits for full visibility without submitting them
    frontier_sigs = {g.pair_sig for _, g in frontier}
    for cand, g in h1_to_h3_survivors:
        if g.pair_sig in frontier_sigs:
            continue
        if (
            g.pair_sig in rejected_sigs
            or g.pair_sig in existing_pool_sigs
            or (cand.stretch_pair_sha256 and cand.stretch_pair_sha256 in rejected_stretch_shas)
        ):
            blocked_counts["H4"] += 1

    # 5. Interpreter generation (egress-scrubbed LLM call or deterministic offline fallback)
    created_materials: list[InspirationMaterial] = []
    created_records: list[InspirationRecord] = []
    llm_calls = 0
    llm_accepted = 0
    llm_rejected = 0
    egress_scrub_leaks = 0
    tombstone_refs = 0
    stale_support_dropped = 0
    routine_linear_llm_calls = 0
    skipped_no_llm = 0
    omitted_candidates = 0

    if to_submit:
        # Final defensive assertion: ZERO ROUTINE_LINEAR without dual-live contradicts may ever reach LLM
        for cand, _ in to_submit:
            if any(
                (st.arc_type or "").strip().upper() == "ROUTINE_LINEAR"
                and not _has_dual_live_contradicts(
                    cand.support_sb_ids, store, as_of_ep=as_of_ep, span_timestamps=span_timestamps
                )
                for st in cand.stretches
            ):
                routine_linear_llm_calls += 1

        batch_items = [(f"C{i + 1}", cand) for i, (cand, _) in enumerate(to_submit)]
        gate_by_cid = {f"C{i + 1}": gate for i, (_, gate) in enumerate(to_submit)}
        cand_by_cid = {cid: cand for cid, cand in batch_items}

        parsed_by_cid: dict[str, dict[str, Any]] = {}
        if llm_fn is not None:
            scrubbed_prompt, leaks = _build_interpreter_prompt(batch_items, store=store)
            egress_scrub_leaks += leaks
            llm_calls += 1
            raw_resp = llm_fn(scrubbed_prompt)
            for row in _extract_json_array(raw_resp):
                cid = str(row.get("cand_id") or "").strip()
                if cid in cand_by_cid:
                    parsed_by_cid[cid] = {
                        "verdict": str(row.get("verdict") or "REJECT").strip().upper(),
                        "content": str(row.get("content") or "").strip(),
                        "reason": str(row.get("reason") or "").strip(),
                    }
        elif allow_deterministic_offline_accept:
            for cid, cand in batch_items:
                parsed_by_cid[cid] = {
                    "verdict": "ACCEPT",
                    "content": _deterministic_interpret_candidate(cand, store),
                    "reason": "deterministic_offline_accept",
                }
        else:
            # Fail-closed without poisoning rejected_inspirations: skip until a sleep LLM is available
            skipped_no_llm = len(batch_items)
            batch_items = []

        def _commit_interpreted_batch() -> None:
            nonlocal llm_accepted, llm_rejected, tombstone_refs, stale_support_dropped
            nonlocal omitted_candidates
            commit_store = live_store_fn() if live_store_fn is not None else store
            live_rejected_sigs = (
                inspiration_store.load_rejected_sigs() if live_store_fn is not None else rejected_sigs
            )
            live_pool_sigs = (
                inspiration_store.load_active_or_consumed_sigs()
                if live_store_fn is not None
                else existing_pool_sigs
            )
            for cid, cand in batch_items:
                gate = gate_by_cid[cid]
                if cid not in parsed_by_cid:
                    # HTTP 200 truncation or omitted cand_id: skip without poisoning negative ledger
                    omitted_candidates += 1
                    continue
                verdict_info = parsed_by_cid[cid]
                verdict = verdict_info["verdict"]
                raw_content = verdict_info["content"]
                if verdict != "ACCEPT" or not raw_content:
                    llm_rejected += 1
                    inspiration_store.record_rejection(
                        RejectedInspiration(
                            pair_sig=gate.pair_sig,
                            trigger_kind=cand.trigger_kind,
                            root_anchors=gate.root_anchors,
                            dismissed_material_id="",
                            reason=f"interpreter_rejected:{verdict_info.get('reason', '')}",
                            rejected_at=now_iso,
                        )
                    )
                    rejected_examples.append(
                        {
                            "trigger_kind": cand.trigger_kind,
                            "stage": "INTERPRETER_LLM",
                            "reason": verdict_info.get("reason", "rejected"),
                            "pair_sig": gate.pair_sig,
                            "stretches": [st.stretch_id for st in cand.stretches],
                        }
                    )
                    continue

                # Optimistic live H1 support revalidation before persisting any material
                stale_why = ""
                if not cand.support_sb_ids:
                    stale_why = "empty_support_sb_ids"
                else:
                    for sb_id in cand.support_sb_ids:
                        ok_sb, why_sb = _is_sb_live_canonical(
                            sb_id, commit_store, as_of_ep=as_of_ep, span_timestamps=span_timestamps
                        )
                        if not ok_sb:
                            stale_why = why_sb or f"stale_support:{sb_id}"
                            break
                if stale_why:
                    stale_support_dropped += 1
                    rejected_examples.append(
                        {
                            "trigger_kind": cand.trigger_kind,
                            "stage": "OPTIMISTIC_H1_REVALIDATION",
                            "reason": stale_why,
                            "pair_sig": gate.pair_sig,
                            "support_sb_ids": list(cand.support_sb_ids),
                        }
                    )
                    continue

                if gate.pair_sig in live_rejected_sigs or gate.pair_sig in live_pool_sigs:
                    blocked_counts["H4"] += 1
                    continue

                clean_content = sanitize_inspiration_content(raw_content)
                mat_id = "insp_" + hashlib.sha256(
                    f"{gate.pair_sig}:{now_iso}".encode()
                ).hexdigest()[:12]
                rec = InspirationRecord(
                    material_id=mat_id,
                    pair_sig=gate.pair_sig,
                    trigger_kind=cand.trigger_kind,
                    content=clean_content,
                    anchor_tree_ids=cand.anchor_tree_ids,
                    support_sb_ids=cand.support_sb_ids,
                    created_at=now_iso,
                    expires_at=expires_iso,
                    status="PENDING",
                    priority_score=cand.priority_score,
                )
                inspiration_store.insert_material(rec)
                live_pool_sigs.add(gate.pair_sig)
                created_records.append(rec)
                created_materials.append(rec.to_material())
                llm_accepted += 1

        if revalidation_lock is not None:
            with revalidation_lock:
                _commit_interpreted_batch()
        else:
            _commit_interpreted_batch()

    return {
        "mode": mode_norm,
        "max_packages": eff_cap,
        "as_of": as_of,
        "revalidation": reval_stats,
        "funnel": {
            "total_stretches_scanned": len(visible_stretches),
            "stretches_h1_live": stretch_h1_pass,
            "stretches_h2_nontrivial": stretch_h2_pass,
            "routine_linear_total": routine_linear_total,
            "routine_linear_blocked": routine_linear_blocked,
            "routine_linear_block_rate": (
                round(routine_linear_blocked / routine_linear_total, 4)
                if routine_linear_total > 0
                else 1.0
            ),
            "routine_linear_llm_calls": routine_linear_llm_calls,
            "raw_candidates_total": len(raw_candidates),
            "raw_candidates_by_trigger": {
                TRIGGER_PREFIX_HAZARD: len(cands_prefix),
                TRIGGER_CROSS_DOMAIN: len(cands_cross),
                TRIGGER_SURFACE3_RECURRENCE: len(cands_recur),
            },
            "blocked_by_gate": blocked_counts,
            "h1_to_h3_survivors": len(h1_to_h3_survivors),
            "frontier_selected": len(frontier),
            "submitted_to_llm": 0 if skipped_no_llm else len(to_submit),
            "skipped_no_llm": skipped_no_llm,
            "llm_calls": llm_calls,
            "llm_accepted": llm_accepted,
            "llm_rejected": llm_rejected,
            "omitted_candidates": omitted_candidates,
            "stale_support_dropped": stale_support_dropped,
            "stored_materials": len(created_materials),
            "egress_scrub_leaks": egress_scrub_leaks,
            "tombstone_refs": tombstone_refs,
        },
        "materials": created_materials,
        "records": created_records,
        "rejected_examples": rejected_examples,
    }


# ---------------------------------------------------------------------------
# Task 1.4: Pre-Turn Relevance-Gated Piggyback Selector (0 DB writes to spans/sbs)
# ---------------------------------------------------------------------------


def select_preturn_inspiration_piggyback(
    query: str,
    *,
    inspiration_store: SQLiteInspirationStore,
    store: TrueSpanStore,
    readout: TrueSpanReadout | None = None,
    project_forest: ProjectTreeForest | None = None,
    matched_tree_ids: Sequence[str] | None = None,
    query_sb_z_scores: np.ndarray | None = None,
    min_z_score: float = 2.5,
    small_corpus_min_cos: float = 0.55,
    as_of: str | None = None,
    now: str | datetime | None = None,
    span_timestamps: Mapping[str, Mapping[str, str]] | None = None,
) -> tuple[InspirationMaterial | None, dict[str, Any]]:
    """Relevance-gated pre-turn selector returning AT MOST 1 ``InspirationMaterial`` (or ``None``).

    1. First executes ``revalidate_pending_inspirations()`` so expired/invalidated materials never surface.
    2. Computes query-to-SB whitened null Z-scores (if not provided) and matched ProjectTrees.
    3. Admits a ``PENDING`` material ONLY IF:
       - At least one of its ``anchor_tree_ids`` matches a query-hit ``ProjectTree``, OR
       - ``max_z >= min_z_score`` (default ``2.5``) over its ``support_sb_ids`` (with a strict
         small-corpus lexical+cosine guard only when ``n_active < 24``).
    4. Returns ``(None, telemetry)`` on small talk or unrelated turns (0 topic hijacking).
    """
    reval = revalidate_pending_inspirations(
        inspiration_store,
        store,
        now=now or as_of,
        as_of=as_of,
        span_timestamps=span_timestamps,
    )
    clean_q = (query or "").strip()
    if not clean_q:
        return None, {"selected": False, "reason": "empty_query", "revalidation": reval}

    pending_recs = inspiration_store.list_materials(statuses=("PENDING",))
    if not pending_recs:
        return None, {"selected": False, "reason": "no_pending_materials", "revalidation": reval}

    as_of_ep = _parse_epoch(as_of)

    # Compute whitened Z-scores, raw cosine, and BM25 over active visible SBs
    z_vec: np.ndarray | None = query_sb_z_scores
    sb_cos_vec: np.ndarray | None = None
    b_raw_vec: np.ndarray | None = None
    active_vis_count = 0
    sb_id_to_idx = {b.global_id: idx for idx, b in enumerate(store.blocks)}

    if readout is not None and len(store.blocks) > 0:
        valid_mask = readout.active_sb_mask.copy()
        if as_of_ep is not None:
            for bi, b in enumerate(store.blocks):
                if valid_mask[bi] <= 0:
                    continue
                ok_sb, _ = _is_sb_live_canonical(
                    b.global_id, store, as_of_ep=as_of_ep, span_timestamps=span_timestamps
                )
                if not ok_sb:
                    valid_mask[bi] = 0.0
        active_vis_count = int(np.sum(valid_mask > 0))
        q_vec = readout.encode_fn([clean_q])[0]
        if len(readout.v_sbs) == len(store.blocks):
            sb_cos_vec = (readout.v_sbs @ q_vec).astype(np.float32)
        b_raw_vec = (
            readout.sat_bm_sbs.raw_score(clean_q)
            if hasattr(readout, "sat_bm_sbs")
            else readout.bm_sbs.score(clean_q)
        )
        if z_vec is None or len(z_vec) != len(store.blocks):
            # Centered cosine for whitened null Z
            if sb_cos_vec is not None and active_vis_count >= 4:
                v_act = readout.v_sbs[valid_mask > 0]
                mean_v = np.mean(v_act, axis=0)
                q_c = q_vec - mean_v
                q_c = q_c / max(float(np.linalg.norm(q_c)), 1e-8)
                v_c = readout.v_sbs - mean_v[None, :]
                v_c = v_c / np.maximum(np.linalg.norm(v_c, axis=1, keepdims=True), 1e-8)
                c_iso = (v_c @ q_c).astype(np.float32)
            elif sb_cos_vec is not None:
                c_iso = sb_cos_vec
            else:
                c_iso = np.zeros(len(store.blocks), dtype=np.float32)
            z_vec = compute_whitened_null_z(c_iso, b_raw_vec, valid_mask)

    # Determine query-hit ProjectTrees strictly from retrieval-grade focal matches (preventing
    # Gaussian multiple-testing false positives on small talk / unrelated queries).
    hit_trees: set[str] = set(matched_tree_ids or ())
    q_low = clean_q.lower()
    if project_forest is not None and z_vec is not None and len(z_vec) == len(store.blocks):
        tree_z_floor = max(3.80, float(min_z_score))
        for bi, b in enumerate(store.blocks):
            z_val = float(z_vec[bi])
            cos_val = float(sb_cos_vec[bi]) if sb_cos_vec is not None else 1.0
            bm_val = float(b_raw_vec[bi]) if b_raw_vec is not None else 0.0
            if z_val >= tree_z_floor and cos_val >= 0.52 and (bm_val >= 6.5 or cos_val >= 0.64):
                for tid in project_forest.sb_to_tree_ids.get(b.global_id, ()):
                    hit_trees.add(tid)
        # Also allow direct high-IDF ProjectTree root_anchor hits backed by semantic similarity
        for tree in project_forest.trees:
            if tree.tree_id in hit_trees:
                continue
            anchor_matched = any(
                len(anc.strip()) >= 2 and anc.strip().lower() in q_low
                for anc in tree.root_anchors
            )
            if not anchor_matched:
                continue
            tree_cos = max(
                (
                    float(sb_cos_vec[sb_id_to_idx[sid]])
                    for sid in tree.active_sb_ids
                    if sid in sb_id_to_idx and sb_cos_vec is not None
                ),
                default=0.0,
            )
            if tree_cos >= 0.46:
                hit_trees.add(tree.tree_id)

    q_toks = {t for t in tokenize_mixed(clean_q) if len(t) >= 2}
    mat_cos_by_id: dict[str, float] = {}
    if readout is not None and len(pending_recs) > 0:
        q_vec_mat = readout.encode_fn([clean_q])[0]
        m_vecs = readout.encode_fn([r.content for r in pending_recs])
        m_sims = (m_vecs @ q_vec_mat).astype(np.float32)
        for idx_r, r in enumerate(pending_recs):
            mat_cos_by_id[r.material_id] = float(m_sims[idx_r])

    best_choice: tuple[tuple[int, float, float, str], InspirationRecord, dict[str, Any]] | None = None
    for rec in pending_recs:
        # Defense-in-depth: double check all support SBs are live under as_of
        if not rec.support_sb_ids or not all(
            _is_sb_live_canonical(sid, store, as_of_ep=as_of_ep, span_timestamps=span_timestamps)[0]
            for sid in rec.support_sb_ids
        ):
            continue

        matched_trees = sorted(set(rec.anchor_tree_ids) & hit_trees)
        tree_hit = bool(matched_trees)

        max_z = -999.0
        max_cos = -1.0
        max_bm25 = 0.0
        lex_overlap = 0
        if z_vec is not None:
            for sid in rec.support_sb_ids:
                bi = sb_id_to_idx.get(sid)
                if bi is not None and bi < len(z_vec):
                    max_z = max(max_z, float(z_vec[bi]))
                    if sb_cos_vec is not None and bi < len(sb_cos_vec):
                        max_cos = max(max_cos, float(sb_cos_vec[bi]))
                    if b_raw_vec is not None and bi < len(b_raw_vec):
                        max_bm25 = max(max_bm25, float(b_raw_vec[bi]))
        if q_toks:
            sup_toks: set[str] = set()
            for sid in rec.support_sb_ids:
                blk = store.block_by_id.get(sid)
                if blk is not None:
                    sup_toks.update(t for t in tokenize_mixed(blk.text) if len(t) >= 2)
                    sup_toks.update(t for t in tokenize_mixed(" ".join(blk.facets)) if len(t) >= 2)
            lex_overlap = len(q_toks & sup_toks)

        content_cos = mat_cos_by_id.get(rec.material_id, -1.0)
        # Semantic coherence guardrail: refuse topic hijacking when the inspiration content itself
        # is semantically unrelated to the current user message (prevents stray 2-char lexical
        # collisions or broad ProjectTree spillover on small-talk turns).
        content_coherent = (
            not mat_cos_by_id
            or content_cos >= 0.45
            or (0 < active_vis_count < 24 and lex_overlap >= 2)
        )
        if not content_coherent:
            continue

        z_grounded = (
            sb_cos_vec is None
            or max_cos >= 0.50
            or content_cos >= 0.45
        )
        z_hit = (max_z >= float(min_z_score)) and z_grounded
        # Small-corpus cold-start guard (< 24 active SBs where MAD null saturates):
        # require BOTH high cosine (>= small_corpus_min_cos) AND real lexical anchor overlap (>= 2 tokens).
        small_hit = (
            0 < active_vis_count < 24
            and max_cos >= float(small_corpus_min_cos)
            and lex_overlap >= 2
        )

        if not (tree_hit or z_hit or small_hit):
            continue

        rank_key = (
            1 if tree_hit else 0,
            round(rec.priority_score, 4),
            round(max(max_z, max_cos), 4),
            rec.material_id,
        )
        info = {
            "selected": True,
            "material_id": rec.material_id,
            "trigger_kind": rec.trigger_kind,
            "matched_trees": matched_trees,
            "tree_hit": tree_hit,
            "z_hit": z_hit,
            "small_corpus_hit": small_hit,
            "max_z": round(max_z, 4) if max_z > -900.0 else 0.0,
            "max_cos": round(max_cos, 4) if max_cos > -0.9 else 0.0,
            "revalidation": reval,
        }
        if best_choice is None or rank_key > best_choice[0]:
            best_choice = (rank_key, rec, info)

    if best_choice is None:
        return None, {
            "selected": False,
            "reason": "below_relevance_gate",
            "hit_trees": sorted(hit_trees),
            "revalidation": reval,
        }

    _, winner_rec, winner_info = best_choice
    return winner_rec.to_material(), winner_info


__all__ = [
    "DEFAULT_INSPIRATION_TTL_DAYS",
    "EPISTEMIC_DOWNGRADE_PREFIX",
    "MODE_PACKAGE_CAPS",
    "TRIGGER_CROSS_DOMAIN",
    "TRIGGER_PREFIX_HAZARD",
    "TRIGGER_SURFACE3_RECURRENCE",
    "VALID_INSPIRATION_STATUSES",
    "VALID_TRIGGER_KINDS",
    "HardGateResult",
    "InspirationCandidate",
    "InspirationMaterial",
    "InspirationRecord",
    "RejectedInspiration",
    "SQLiteInspirationStore",
    "canonical_lineage_root",
    "check_inspiration_hard_gates",
    "compute_cohort_root_signature",
    "compute_pairwise_root_signature",
    "discover_sleep_inspirations",
    "has_internal_leak",
    "revalidate_pending_inspirations",
    "sanitize_inspiration_content",
    "select_preturn_inspiration_piggyback",
    "settle_inspiration_feedback",
]
