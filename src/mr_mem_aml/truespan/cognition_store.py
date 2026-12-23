"""Derived SQLite WAL Store for Compiled Cognition Baselines, Worktree Drafts & Universal Rejection Ledger.

All 7 tables live inside the tenant TrueSpan SQLite WAL file (`secure_delete=ON`) without altering
any of the 9 v4.1.1 canonical truth tables. Provides:
- Immutable revisioned `CognitionBaseline` lineages with atomic `BEGIN IMMEDIATE` HEAD pointers,
  order-insensitive `SUPPORT_UPDATE` vs `MEANINGFUL_UPDATE` vs `NO_SEMANTIC_CHANGE` semantics,
  and bitemporal `as_of` + non-destructive rollback readout.
- Evidence-progressive `CognitionDraft` (LCE Worktree) staging with PK-deduplicated qualifying
  `support_identity` observations so recaps/permutations never inflate support counts.
- Universal `DerivedRejection` ledger covering `cognition_baseline`, `cognition_draft`,
  `module_sop`, `stretch_link`, and `inspiration`, distinguishing `derivation_only` (auto-reopens
  when support closure changes) vs `conclusion_claim` (requires explicit `reopen`), plus
  `relevant_rejections()` for semantic compiler-prompt injection.
- `purge_cognition_tables_in_tx()` for zero-residual cascade deletion inside `purge_truespan_store()`.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
import unicodedata
import uuid
from collections import defaultdict
from collections.abc import Collection, Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ._utils import parse_epoch, sb_num_sort_key, utc_now_iso
from .storage_sqlite import open_wal_sqlite, sqlite_write_tx

VALID_DRAFT_STATUSES: tuple[str, ...] = ("OPEN", "MERGED", "DROPPED")
VALID_SUPPORT_KINDS: tuple[str, ...] = ("emergent", "frontier", "explicit_path_a")
VALID_DERIVED_ARTIFACT_KINDS: tuple[str, ...] = (
    "cognition_baseline",
    "cognition_draft",
    "module_sop",
    "stretch_link",
    "inspiration",
)
VALID_REJECTION_SCOPES: tuple[str, ...] = ("derivation_only", "conclusion_claim")

_ALLOWED_MODEL_TRACE_KEYS = frozenset(
    {"provider", "model", "model_version", "run_id", "confidence", "timestamp", "duration_ms"}
)
_MAX_TRACE_STR_LEN = 128


def normalize_cognition_text(text: str) -> str:
    """Collapse whitespace after NFKC normalization for deterministic equivalence checks."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(text or ""))).strip()


def compute_cognition_content_hash(text: str) -> str:
    """Case-insensitive SHA-256 digest of normalized cognition text."""
    return hashlib.sha256(normalize_cognition_text(text).casefold().encode("utf-8")).hexdigest()


def normalize_sb_ids(sb_ids: Sequence[str]) -> tuple[str, ...]:
    """Deduplicate preserving order while stripping blank entries."""
    out: list[str] = []
    seen: set[str] = set()
    for raw in sb_ids:
        s = str(raw or "").strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return tuple(out)


def compute_sb_support_signature(sb_ids: Sequence[str]) -> str:
    """Order-independent canonical support-closure hash (changes automatically on new evidence)."""
    norm = sorted(normalize_sb_ids(sb_ids), key=sb_num_sort_key)
    payload = json.dumps(norm, ensure_ascii=False, separators=(",", ":"))
    return "sup_" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


def is_cognition_content_equivalent(left: str, right: str) -> bool:
    return compute_cognition_content_hash(left) == compute_cognition_content_hash(right)


def is_cognition_support_equivalent(left_sb_ids: Sequence[str], right_sb_ids: Sequence[str]) -> bool:
    """Order-insensitive support identity (LCE PR #43: permutations do not trigger SUPPORT_UPDATE)."""
    return frozenset(normalize_sb_ids(left_sb_ids)) == frozenset(normalize_sb_ids(right_sb_ids))


def validate_model_trace(model_trace: Mapping[str, object]) -> dict[str, object]:
    """Enforce LCE bounded scalar allowlist on `model_trace` (blocks hidden raw text dumps)."""
    if not isinstance(model_trace, Mapping):
        raise TypeError("model_trace must be a Mapping")
    clean: dict[str, object] = {}
    for key, val in model_trace.items():
        if not isinstance(key, str) or key not in _ALLOWED_MODEL_TRACE_KEYS:
            raise ValueError(f"Unsupported model_trace key: {key!r}")
        if val is None:
            continue
        if key in ("provider", "model", "model_version", "run_id", "timestamp"):
            if not isinstance(val, str):
                raise TypeError(f"model_trace[{key!r}] must be a string")
            if len(val) > _MAX_TRACE_STR_LEN:
                raise ValueError(f"model_trace[{key!r}] exceeds {_MAX_TRACE_STR_LEN} chars")
            clean[key] = val
        elif key in ("confidence", "duration_ms"):
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise TypeError(f"model_trace[{key!r}] must be numeric")
            fval = float(val)
            if key == "confidence" and not (0.0 <= fval <= 1.0):
                raise ValueError("model_trace['confidence'] must be in [0.0, 1.0]")
            if key == "duration_ms" and fval < 0.0:
                raise ValueError("model_trace['duration_ms'] must be >= 0.0")
            clean[key] = fval
    return clean


def _jdumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _jloads_list(raw: Any) -> list[str]:
    try:
        val = json.loads(str(raw or "[]"))
        return [str(x) for x in val if str(x).strip()] if isinstance(val, list) else []
    except json.JSONDecodeError:
        return []


def _jloads_dict(raw: Any) -> dict[str, Any]:
    try:
        val = json.loads(str(raw or "{}"))
        return dict(val) if isinstance(val, Mapping) else {}
    except json.JSONDecodeError:
        return {}


@dataclass(frozen=True, slots=True)
class CognitionBaseline:
    """Immutable compiled longitudinal understanding revision anchored to TrueSpan SBs."""

    baseline_id: str
    lineage_id: str
    revision_number: int
    content: str
    content_hash: str
    supporting_sb_ids: tuple[str, ...]
    known_at: str
    created_at: str
    previous_baseline_id: str | None = None
    stable_key: str = ""
    applicability: str = ""
    unresolved: str = ""
    model_trace: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.baseline_id.strip() or not self.lineage_id.strip():
            raise ValueError("baseline_id and lineage_id must be nonempty")
        if self.revision_number < 1:
            raise ValueError("revision_number must be >= 1")
        if not self.content.strip() or not self.supporting_sb_ids:
            raise ValueError("content and supporting_sb_ids must be nonempty")
        if self.revision_number == 1 and self.previous_baseline_id is not None:
            raise ValueError("revision 1 must have previous_baseline_id=None")
        if self.revision_number > 1 and (
            not self.previous_baseline_id or self.previous_baseline_id == self.baseline_id
        ):
            raise ValueError("revision > 1 requires a distinct previous_baseline_id")
        validate_model_trace(self.model_trace)

    def to_dict(self) -> dict[str, Any]:
        return {
            "baseline_id": self.baseline_id,
            "lineage_id": self.lineage_id,
            "revision_number": int(self.revision_number),
            "previous_baseline_id": self.previous_baseline_id,
            "content": self.content,
            "content_hash": self.content_hash,
            "supporting_sb_ids": list(self.supporting_sb_ids),
            "stable_key": self.stable_key,
            "applicability": self.applicability,
            "unresolved": self.unresolved,
            "known_at": self.known_at,
            "created_at": self.created_at,
            "model_trace": dict(self.model_trace),
        }


@dataclass(frozen=True, slots=True)
class CognitionDraft:
    """Evidence-progressive Worktree draft revision prior to Baseline promotion."""

    draft_id: str
    lineage_id: str
    candidate_content: str
    supporting_sb_ids: tuple[str, ...]
    status: str
    created_at: str
    updated_at: str
    stable_key: str = ""
    base_baseline_id: str | None = None
    base_revision: int | None = None
    needs_rebuild: bool = False
    merged_baseline_id: str | None = None
    applicability: str = ""
    unresolved: str = ""
    processing_input_id: str | None = None
    support_kind: str = "emergent"

    def __post_init__(self) -> None:
        if self.status not in VALID_DRAFT_STATUSES:
            raise ValueError(f"Unsupported draft status: {self.status!r}")
        if self.support_kind not in VALID_SUPPORT_KINDS:
            raise ValueError(f"Unsupported support_kind: {self.support_kind!r}")
        if not self.candidate_content.strip() or not self.supporting_sb_ids:
            raise ValueError("candidate_content and supporting_sb_ids must be nonempty")

    def to_dict(self) -> dict[str, Any]:
        return {
            "draft_id": self.draft_id,
            "lineage_id": self.lineage_id,
            "stable_key": self.stable_key,
            "base_baseline_id": self.base_baseline_id,
            "base_revision": self.base_revision,
            "candidate_content": self.candidate_content,
            "supporting_sb_ids": list(self.supporting_sb_ids),
            "status": self.status,
            "needs_rebuild": bool(self.needs_rebuild),
            "merged_baseline_id": self.merged_baseline_id,
            "applicability": self.applicability,
            "unresolved": self.unresolved,
            "processing_input_id": self.processing_input_id,
            "support_kind": self.support_kind,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


@dataclass(frozen=True, slots=True)
class DerivedRejection:
    """Universal audit-preserving negative constraint across all derived TrueSpan layers."""

    rejection_id: str
    artifact_kind: str
    artifact_id: str
    lineage_key: str
    rejection_scope: str
    content_hash: str
    support_signature: str
    source_sb_ids: tuple[str, ...]
    rejected_content: str
    rejected_at: str
    authority_ref: str = "user"
    reason: str = ""
    reopened_at: str | None = None
    reopening_authority_ref: str | None = None

    def is_active_at(self, as_of_ep: float | None = None) -> bool:
        if as_of_ep is None:
            return self.reopened_at is None
        rej_ep = parse_epoch(self.rejected_at)
        if rej_ep is not None and rej_ep > as_of_ep + 1e-6:
            return False
        if self.reopened_at is None:
            return True
        reopen_ep = parse_epoch(self.reopened_at)
        return reopen_ep is None or reopen_ep > as_of_ep + 1e-6

    def to_dict(self) -> dict[str, Any]:
        return {
            "rejection_id": self.rejection_id,
            "artifact_kind": self.artifact_kind,
            "artifact_id": self.artifact_id,
            "lineage_key": self.lineage_key,
            "rejection_scope": self.rejection_scope,
            "content_hash": self.content_hash,
            "support_signature": self.support_signature,
            "source_sb_ids": list(self.source_sb_ids),
            "rejected_content": self.rejected_content,
            "rejected_at": self.rejected_at,
            "authority_ref": self.authority_ref,
            "reason": self.reason,
            "reopened_at": self.reopened_at,
            "reopening_authority_ref": self.reopening_authority_ref,
            "active": self.reopened_at is None,
        }


class SQLiteCognitionStore:
    """Derived SQLite WAL store for Compiled Cognition & Universal Corrigible Evolution."""

    DDL_STATEMENTS: tuple[str, ...] = (
        """CREATE TABLE IF NOT EXISTS cognition_baselines (
            baseline_id          TEXT PRIMARY KEY,
            lineage_id           TEXT NOT NULL,
            revision_number      INTEGER NOT NULL CHECK (revision_number >= 1),
            previous_baseline_id TEXT,
            content              TEXT NOT NULL,
            content_hash         TEXT NOT NULL,
            stable_key           TEXT NOT NULL DEFAULT '',
            applicability        TEXT NOT NULL DEFAULT '',
            unresolved           TEXT NOT NULL DEFAULT '',
            known_at             TEXT NOT NULL,
            created_at           TEXT NOT NULL,
            model_trace_json     TEXT NOT NULL DEFAULT '{}',
            UNIQUE (lineage_id, revision_number)
        );""",
        "CREATE INDEX IF NOT EXISTS idx_cog_base_lineage ON cognition_baselines(lineage_id, revision_number DESC);",
        "CREATE INDEX IF NOT EXISTS idx_cog_base_stable_key ON cognition_baselines(stable_key, lineage_id);",
        """CREATE TABLE IF NOT EXISTS cognition_baseline_refs (
            baseline_id  TEXT NOT NULL REFERENCES cognition_baselines(baseline_id) ON DELETE CASCADE,
            sb_global_id TEXT NOT NULL,
            ref_ord      INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY (baseline_id, sb_global_id)
        );""",
        "CREATE INDEX IF NOT EXISTS idx_cog_base_refs_sb ON cognition_baseline_refs(sb_global_id, baseline_id);",
        """CREATE TABLE IF NOT EXISTS cognition_heads (
            lineage_id  TEXT PRIMARY KEY,
            baseline_id TEXT NOT NULL REFERENCES cognition_baselines(baseline_id) ON DELETE CASCADE,
            updated_at  TEXT NOT NULL
        );""",
        """CREATE TABLE IF NOT EXISTS cognition_drafts (
            draft_id             TEXT PRIMARY KEY,
            lineage_id           TEXT NOT NULL,
            stable_key           TEXT NOT NULL DEFAULT '',
            base_baseline_id     TEXT,
            base_revision        INTEGER,
            candidate_content    TEXT NOT NULL,
            supporting_sb_ids_json TEXT NOT NULL,
            status               TEXT NOT NULL CHECK (status IN ('OPEN', 'MERGED', 'DROPPED')),
            needs_rebuild        INTEGER NOT NULL DEFAULT 0 CHECK (needs_rebuild IN (0, 1)),
            merged_baseline_id   TEXT,
            applicability        TEXT NOT NULL DEFAULT '',
            unresolved           TEXT NOT NULL DEFAULT '',
            processing_input_id  TEXT,
            support_kind         TEXT NOT NULL DEFAULT 'emergent'
                                 CHECK (support_kind IN ('emergent', 'frontier', 'explicit_path_a')),
            created_at           TEXT NOT NULL,
            updated_at           TEXT NOT NULL
        );""",
        "CREATE INDEX IF NOT EXISTS idx_cog_drafts_lineage_status ON cognition_drafts(lineage_id, status);",
        "CREATE INDEX IF NOT EXISTS idx_cog_drafts_input ON cognition_drafts(lineage_id, processing_input_id);",
        """CREATE TABLE IF NOT EXISTS cognition_draft_observations (
            draft_id         TEXT NOT NULL REFERENCES cognition_drafts(draft_id) ON DELETE CASCADE,
            support_identity TEXT NOT NULL,
            observed_at      TEXT NOT NULL,
            PRIMARY KEY (draft_id, support_identity)
        );""",
        """CREATE TABLE IF NOT EXISTS derived_cognition_rejections (
            rejection_id            TEXT PRIMARY KEY,
            artifact_kind           TEXT NOT NULL CHECK (artifact_kind IN (
                                        'cognition_baseline', 'cognition_draft',
                                        'module_sop', 'stretch_link', 'inspiration'
                                    )),
            artifact_id             TEXT NOT NULL DEFAULT '',
            lineage_key             TEXT NOT NULL,
            rejection_scope         TEXT NOT NULL DEFAULT 'derivation_only'
                                    CHECK (rejection_scope IN ('derivation_only', 'conclusion_claim')),
            content_hash            TEXT NOT NULL,
            support_signature       TEXT NOT NULL,
            source_sb_ids_json      TEXT NOT NULL DEFAULT '[]',
            rejected_content        TEXT NOT NULL DEFAULT '',
            authority_ref           TEXT NOT NULL DEFAULT 'user',
            reason                  TEXT NOT NULL DEFAULT '',
            rejected_at             TEXT NOT NULL,
            reopened_at             TEXT,
            reopening_authority_ref TEXT
        );""",
        "CREATE INDEX IF NOT EXISTS idx_dcr_lookup ON derived_cognition_rejections(artifact_kind, lineage_key, content_hash, reopened_at);",
        "CREATE TABLE IF NOT EXISTS cognition_meta (meta_key TEXT PRIMARY KEY, meta_value TEXT NOT NULL, updated_at TEXT NOT NULL);",
    )

    def __init__(self, db_path: str | Path, *, readonly: bool = False) -> None:
        self.db_path = Path(db_path)
        self._readonly = readonly
        self._write_lock = threading.RLock()
        if not readonly:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self.init_schema()

    def _connect(self) -> sqlite3.Connection:
        if self._readonly:
            from .metabolism_store import open_readonly_sqlite
            conn = open_readonly_sqlite(self.db_path)
            if conn is None:
                raise sqlite3.OperationalError(f"cannot open readonly: {self.db_path}")
            return conn
        return open_wal_sqlite(self.db_path, secure_delete=True)

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        with sqlite_write_tx(self._connect, self._write_lock) as conn:
            yield conn

    def init_schema(self) -> None:
        with self._tx() as conn:
            for stmt in self.DDL_STATEMENTS:
                conn.execute(stmt)

    # ------------------------------------------------------------------
    # Baseline Revision Chain & Non-Destructive Rollback Queries
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_baseline(row: sqlite3.Row, refs: Sequence[str]) -> CognitionBaseline:
        return CognitionBaseline(
            baseline_id=str(row["baseline_id"]),
            lineage_id=str(row["lineage_id"]),
            revision_number=int(row["revision_number"]),
            previous_baseline_id=(str(row["previous_baseline_id"]) if row["previous_baseline_id"] else None),
            content=str(row["content"]),
            content_hash=str(row["content_hash"]),
            supporting_sb_ids=tuple(refs),
            stable_key=str(row["stable_key"] or ""),
            applicability=str(row["applicability"] or ""),
            unresolved=str(row["unresolved"] or ""),
            known_at=str(row["known_at"]),
            created_at=str(row["created_at"]),
            model_trace=_jloads_dict(row["model_trace_json"]),
        )

    @classmethod
    def _load_baseline_with_refs(cls, conn: sqlite3.Connection, row: sqlite3.Row) -> CognitionBaseline:
        ref_rows = conn.execute(
            "SELECT sb_global_id FROM cognition_baseline_refs WHERE baseline_id = ? ORDER BY ref_ord ASC;",
            (str(row["baseline_id"]),),
        ).fetchall()
        return cls._row_to_baseline(row, [str(r["sb_global_id"]) for r in ref_rows])

    def _get_head_in_tx(self, conn: sqlite3.Connection, lineage_id: str) -> CognitionBaseline | None:
        row = conn.execute(
            "SELECT b.* FROM cognition_heads h "
            "JOIN cognition_baselines b ON h.baseline_id = b.baseline_id "
            "WHERE h.lineage_id = ?;",
            (lineage_id,),
        ).fetchone()
        return self._load_baseline_with_refs(conn, row) if row is not None else None

    def get_head(self, lineage_id: str) -> CognitionBaseline | None:
        conn = self._connect()
        try:
            return self._get_head_in_tx(conn, lineage_id)
        finally:
            conn.close()

    def get_baseline(self, baseline_id: str) -> CognitionBaseline | None:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT * FROM cognition_baselines WHERE baseline_id = ?;", (baseline_id,)
            ).fetchone()
            return self._load_baseline_with_refs(conn, row) if row is not None else None
        finally:
            conn.close()

    def get_history(self, lineage_id: str, *, limit: int | None = None) -> list[CognitionBaseline]:
        conn = self._connect()
        try:
            sql = "SELECT * FROM cognition_baselines WHERE lineage_id = ? ORDER BY revision_number DESC"
            params: list[Any] = [lineage_id]
            if limit is not None:
                sql += " LIMIT ?"
                params.append(int(limit))
            rows = conn.execute(sql + ";", params).fetchall()
            return [self._load_baseline_with_refs(conn, r) for r in rows]
        finally:
            conn.close()

    def list_lineages(self) -> list[str]:
        conn = self._connect()
        try:
            rows = conn.execute("SELECT lineage_id FROM cognition_heads ORDER BY lineage_id ASC;").fetchall()
            return [str(r["lineage_id"]) for r in rows]
        finally:
            conn.close()

    def commit_revision(
        self,
        *,
        lineage_id: str,
        content: str,
        supporting_sb_ids: Sequence[str],
        known_at: str | None = None,
        stable_key: str = "",
        applicability: str = "",
        unresolved: str = "",
        model_trace: Mapping[str, object] | None = None,
        draft_id: str | None = None,
    ) -> tuple[CognitionBaseline, bool, str]:
        """Atomically persist a new immutable Baseline revision and advance HEAD.

        Returns `(baseline, revised, reason)` where `reason` is one of:
        `INITIAL_CREATION`, `MEANINGFUL_UPDATE`, `SUPPORT_UPDATE`, or `NO_SEMANTIC_CHANGE`.
        """
        lid = str(lineage_id or "").strip()
        clean_content = str(content or "").strip()
        sup = normalize_sb_ids(supporting_sb_ids)
        if not lid or not clean_content or not sup:
            raise ValueError("lineage_id, content, and supporting_sb_ids must be nonempty")
        clean_trace = validate_model_trace(model_trace or {})
        now_iso = utc_now_iso()
        eff_known = str(known_at or "").strip() or now_iso
        c_hash = compute_cognition_content_hash(clean_content)

        with self._tx() as conn:
            head = self._get_head_in_tx(conn, lid)
            content_eq = head is not None and is_cognition_content_equivalent(clean_content, head.content)
            support_eq = head is not None and is_cognition_support_equivalent(sup, head.supporting_sb_ids)
            if content_eq and support_eq:
                assert head is not None
                if draft_id:
                    conn.execute(
                        "UPDATE cognition_drafts SET status = 'MERGED', merged_baseline_id = ?, "
                        "needs_rebuild = 0, updated_at = ? WHERE draft_id = ?;",
                        (head.baseline_id, now_iso, draft_id),
                    )
                return head, False, "NO_SEMANTIC_CHANGE"

            rev_num = 1 if head is None else head.revision_number + 1
            prev_id = None if head is None else head.baseline_id
            eff_sk = str(stable_key or "").strip() or (head.stable_key if head is not None else "")
            bid = f"base_{uuid.uuid4().hex[:20]}"
            new_b = CognitionBaseline(
                baseline_id=bid,
                lineage_id=lid,
                revision_number=rev_num,
                previous_baseline_id=prev_id,
                content=clean_content,
                content_hash=c_hash,
                supporting_sb_ids=sup,
                stable_key=eff_sk,
                applicability=str(applicability or "").strip(),
                unresolved=str(unresolved or "").strip(),
                known_at=eff_known,
                created_at=now_iso,
                model_trace=clean_trace,
            )
            conn.execute(
                "INSERT INTO cognition_baselines("
                "baseline_id, lineage_id, revision_number, previous_baseline_id, content, content_hash, "
                "stable_key, applicability, unresolved, known_at, created_at, model_trace_json"
                ") VALUES (?,?,?,?,?,?,?,?,?,?,?,?);",
                (
                    new_b.baseline_id, new_b.lineage_id, new_b.revision_number,
                    new_b.previous_baseline_id, new_b.content, new_b.content_hash,
                    new_b.stable_key, new_b.applicability, new_b.unresolved,
                    new_b.known_at, new_b.created_at, _jdumps(clean_trace),
                ),
            )
            conn.executemany(
                "INSERT INTO cognition_baseline_refs(baseline_id, sb_global_id, ref_ord) VALUES (?,?,?);",
                [(new_b.baseline_id, gid, idx) for idx, gid in enumerate(new_b.supporting_sb_ids)],
            )
            conn.execute(
                "INSERT INTO cognition_heads(lineage_id, baseline_id, updated_at) VALUES (?,?,?) "
                "ON CONFLICT(lineage_id) DO UPDATE SET baseline_id = excluded.baseline_id, updated_at = excluded.updated_at;",
                (new_b.lineage_id, new_b.baseline_id, now_iso),
            )
            if draft_id:
                conn.execute(
                    "UPDATE cognition_drafts SET status = 'MERGED', merged_baseline_id = ?, "
                    "needs_rebuild = 0, updated_at = ? WHERE draft_id = ?;",
                    (new_b.baseline_id, now_iso, draft_id),
                )
            reason = (
                "INITIAL_CREATION"
                if head is None
                else ("SUPPORT_UPDATE" if content_eq else "MEANINGFUL_UPDATE")
            )
            return new_b, True, reason

    @classmethod
    def _pick_effective_revision(
        cls,
        history: Sequence[CognitionBaseline],
        rejs: Sequence[DerivedRejection],
        *,
        as_of_ep: float | None,
        forbidden_sb_ids: AbstractSet[str] | None,
    ) -> CognitionBaseline | None:
        for rev in history:
            if as_of_ep is not None:
                rev_ep = parse_epoch(rev.known_at)
                if rev_ep is not None and rev_ep > as_of_ep + 1e-6:
                    continue
            if forbidden_sb_ids and any(gid in forbidden_sb_ids for gid in rev.supporting_sb_ids):
                continue
            if cls._matches_any_rejection(
                rejs,
                content_hash=rev.content_hash,
                support_sig=compute_sb_support_signature(rev.supporting_sb_ids),
                as_of_ep=as_of_ep,
            ):
                continue
            return rev
        return None

    def get_effective_baseline(
        self,
        lineage_id: str,
        *,
        as_of: str | None = None,
        forbidden_sb_ids: AbstractSet[str] | None = None,
    ) -> CognitionBaseline | None:
        """Resolve highest revision visible at `as_of` that is NOT actively rejected (auto-rollback)."""
        history = self.get_history(lineage_id)
        if not history:
            return None
        rejs = self.list_rejections(artifact_kind="cognition_baseline", lineage_key=lineage_id)
        return self._pick_effective_revision(
            history, rejs, as_of_ep=parse_epoch(as_of), forbidden_sb_ids=forbidden_sb_ids
        )

    def load_all_effective_baselines(
        self,
        *,
        as_of: str | None = None,
        forbidden_sb_ids: AbstractSet[str] | None = None,
    ) -> dict[str, CognitionBaseline]:
        """Batch-resolve effective Baselines across all lineages in ONE SQLite connection."""
        as_of_ep = parse_epoch(as_of)
        conn = self._connect()
        try:
            b_rows = conn.execute(
                "SELECT * FROM cognition_baselines ORDER BY lineage_id ASC, revision_number DESC;"
            ).fetchall()
            if not b_rows:
                return {}
            refs_by_bid: dict[str, list[str]] = defaultdict(list)
            for rr in conn.execute(
                "SELECT baseline_id, sb_global_id FROM cognition_baseline_refs "
                "ORDER BY baseline_id ASC, ref_ord ASC;"
            ).fetchall():
                refs_by_bid[str(rr["baseline_id"])].append(str(rr["sb_global_id"]))
            rejs_by_lid: dict[str, list[DerivedRejection]] = defaultdict(list)
            for rj in conn.execute(
                "SELECT * FROM derived_cognition_rejections "
                "WHERE artifact_kind = 'cognition_baseline' "
                "ORDER BY rejected_at ASC, rejection_id ASC;"
            ).fetchall():
                rec = self._row_to_rejection(rj)
                rejs_by_lid[rec.lineage_key].append(rec)
        finally:
            conn.close()

        hist_by_lid: dict[str, list[CognitionBaseline]] = defaultdict(list)
        for r in b_rows:
            b = self._row_to_baseline(r, refs_by_bid.get(str(r["baseline_id"]), ()))
            hist_by_lid[b.lineage_id].append(b)
        out: dict[str, CognitionBaseline] = {}
        for lid, hist in hist_by_lid.items():
            eff = self._pick_effective_revision(
                hist, rejs_by_lid.get(lid, ()),
                as_of_ep=as_of_ep, forbidden_sb_ids=forbidden_sb_ids,
            )
            if eff is not None:
                out[lid] = eff
        return out

    # ------------------------------------------------------------------
    # Worktree Draft Staging & Deduplicated Qualifying Support Cycles
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_draft(r: sqlite3.Row) -> CognitionDraft:
        return CognitionDraft(
            draft_id=str(r["draft_id"]),
            lineage_id=str(r["lineage_id"]),
            stable_key=str(r["stable_key"] or ""),
            base_baseline_id=(str(r["base_baseline_id"]) if r["base_baseline_id"] else None),
            base_revision=(int(r["base_revision"]) if r["base_revision"] is not None else None),
            candidate_content=str(r["candidate_content"]),
            supporting_sb_ids=tuple(_jloads_list(r["supporting_sb_ids_json"])),
            status=str(r["status"]),
            needs_rebuild=bool(int(r["needs_rebuild"] or 0)),
            merged_baseline_id=(str(r["merged_baseline_id"]) if r["merged_baseline_id"] else None),
            applicability=str(r["applicability"] or ""),
            unresolved=str(r["unresolved"] or ""),
            processing_input_id=(str(r["processing_input_id"]) if r["processing_input_id"] else None),
            support_kind=str(r["support_kind"] or "emergent"),
            created_at=str(r["created_at"]),
            updated_at=str(r["updated_at"]),
        )

    def get_draft(self, draft_id: str) -> CognitionDraft | None:
        conn = self._connect()
        try:
            row = conn.execute("SELECT * FROM cognition_drafts WHERE draft_id = ?;", (draft_id,)).fetchone()
            return self._row_to_draft(row) if row is not None else None
        finally:
            conn.close()

    def find_open_draft(self, lineage_id: str) -> CognitionDraft | None:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT * FROM cognition_drafts WHERE lineage_id = ? AND status = 'OPEN' "
                "ORDER BY created_at ASC LIMIT 1;",
                (lineage_id,),
            ).fetchone()
            return self._row_to_draft(row) if row is not None else None
        finally:
            conn.close()

    def list_drafts(
        self, *, status: str | None = None, lineage_id: str | None = None
    ) -> list[CognitionDraft]:
        conn = self._connect()
        try:
            clauses, params = [], []
            if status is not None:
                clauses.append("status = ?")
                params.append(status)
            if lineage_id is not None:
                clauses.append("lineage_id = ?")
                params.append(lineage_id)
            where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            rows = conn.execute(
                f"SELECT * FROM cognition_drafts {where} ORDER BY created_at ASC;", params
            ).fetchall()
            return [self._row_to_draft(r) for r in rows]
        finally:
            conn.close()

    def stage_draft(
        self,
        *,
        lineage_id: str,
        candidate_content: str,
        supporting_sb_ids: Sequence[str],
        support_identity: str,
        stable_key: str = "",
        base_baseline: CognitionBaseline | None = None,
        applicability: str = "",
        unresolved: str = "",
        processing_input_id: str | None = None,
        support_kind: str = "emergent",
        now: str | None = None,
    ) -> tuple[CognitionDraft, int]:
        """Create or update an `OPEN` Worktree draft and record deduplicated `support_identity`.

        Returns `(draft, qualifying_cycle_count)`.
        """
        lid = str(lineage_id or "").strip()
        sup = normalize_sb_ids(supporting_sb_ids)
        now_iso = str(now or "").strip() or utc_now_iso()
        if not lid or not str(candidate_content or "").strip() or not sup:
            raise ValueError("lineage_id, candidate_content, and supporting_sb_ids must be nonempty")
        with self._tx() as conn:
            row = conn.execute(
                "SELECT * FROM cognition_drafts WHERE lineage_id = ? AND status = 'OPEN' "
                "ORDER BY created_at ASC LIMIT 1;",
                (lid,),
            ).fetchone()
            if row is None:
                did = f"draft_{uuid.uuid4().hex[:20]}"
                draft = CognitionDraft(
                    draft_id=did,
                    lineage_id=lid,
                    stable_key=str(stable_key or "").strip(),
                    base_baseline_id=(base_baseline.baseline_id if base_baseline else None),
                    base_revision=(base_baseline.revision_number if base_baseline else None),
                    candidate_content=str(candidate_content).strip(),
                    supporting_sb_ids=sup,
                    status="OPEN",
                    needs_rebuild=False,
                    applicability=str(applicability or "").strip(),
                    unresolved=str(unresolved or "").strip(),
                    processing_input_id=processing_input_id,
                    support_kind=support_kind,
                    created_at=now_iso,
                    updated_at=now_iso,
                )
                conn.execute(
                    "INSERT INTO cognition_drafts("
                    "draft_id, lineage_id, stable_key, base_baseline_id, base_revision, candidate_content, "
                    "supporting_sb_ids_json, status, needs_rebuild, merged_baseline_id, applicability, "
                    "unresolved, processing_input_id, support_kind, created_at, updated_at"
                    ") VALUES (?,?,?,?,?,?,?,?,0,NULL,?,?,?,?,?,?);",
                    (
                        draft.draft_id, draft.lineage_id, draft.stable_key, draft.base_baseline_id,
                        draft.base_revision, draft.candidate_content, _jdumps(list(draft.supporting_sb_ids)),
                        draft.status, draft.applicability, draft.unresolved,
                        draft.processing_input_id, draft.support_kind, draft.created_at, draft.updated_at,
                    ),
                )
            else:
                existing = self._row_to_draft(row)
                did = existing.draft_id
                merged_sup = (
                    sup
                    if existing.needs_rebuild
                    else normalize_sb_ids((*existing.supporting_sb_ids, *sup))
                )
                eff_sk = str(stable_key or "").strip() or existing.stable_key
                conn.execute(
                    "UPDATE cognition_drafts SET stable_key = ?, candidate_content = ?, "
                    "supporting_sb_ids_json = ?, applicability = ?, unresolved = ?, "
                    "processing_input_id = COALESCE(?, processing_input_id), "
                    "needs_rebuild = 0, updated_at = ? WHERE draft_id = ?;",
                    (
                        eff_sk, str(candidate_content).strip(), _jdumps(list(merged_sup)),
                        str(applicability or "").strip() or existing.applicability,
                        str(unresolved or "").strip() or existing.unresolved,
                        processing_input_id, now_iso, did,
                    ),
                )
            conn.execute(
                "INSERT OR IGNORE INTO cognition_draft_observations(draft_id, support_identity, observed_at) "
                "VALUES (?,?,?);",
                (did, str(support_identity), now_iso),
            )
            cnt = int(
                conn.execute(
                    "SELECT COUNT(*) AS c FROM cognition_draft_observations WHERE draft_id = ?;", (did,)
                ).fetchone()["c"]
            )
            fresh_row = conn.execute("SELECT * FROM cognition_drafts WHERE draft_id = ?;", (did,)).fetchone()
            assert fresh_row is not None
            return self._row_to_draft(fresh_row), cnt

    def draft_observation_count(self, draft_id: str) -> int:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT COUNT(*) AS c FROM cognition_draft_observations WHERE draft_id = ?;", (draft_id,)
            ).fetchone()
            return int(row["c"]) if row is not None else 0
        finally:
            conn.close()

    def set_draft_status(
        self, draft_id: str, status: str, *, merged_baseline_id: str | None = None
    ) -> bool:
        if status not in VALID_DRAFT_STATUSES:
            raise ValueError(f"Unsupported draft status: {status!r}")
        with self._tx() as conn:
            cur = conn.execute(
                "UPDATE cognition_drafts SET status = ?, merged_baseline_id = COALESCE(?, merged_baseline_id), "
                "updated_at = ? WHERE draft_id = ?;",
                (status, merged_baseline_id, utc_now_iso(), draft_id),
            )
            return cur.rowcount > 0

    def mark_drafts_needs_rebuild(self, affected_sb_ids: AbstractSet[str]) -> int:
        if not affected_sb_ids:
            return 0
        marked = 0
        now_iso = utc_now_iso()
        with self._tx() as conn:
            for r in conn.execute(
                "SELECT draft_id, supporting_sb_ids_json FROM cognition_drafts WHERE status = 'OPEN';"
            ).fetchall():
                if set(_jloads_list(r["supporting_sb_ids_json"])) & affected_sb_ids:
                    conn.execute(
                        "UPDATE cognition_drafts SET needs_rebuild = 1, updated_at = ? WHERE draft_id = ?;",
                        (now_iso, str(r["draft_id"])),
                    )
                    marked += 1
        return marked

    # ------------------------------------------------------------------
    # Universal Derived-Cognition Rejection & Reopen Ledger
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_rejection(r: sqlite3.Row) -> DerivedRejection:
        return DerivedRejection(
            rejection_id=str(r["rejection_id"]),
            artifact_kind=str(r["artifact_kind"]),
            artifact_id=str(r["artifact_id"] or ""),
            lineage_key=str(r["lineage_key"]),
            rejection_scope=str(r["rejection_scope"] or "derivation_only"),
            content_hash=str(r["content_hash"]),
            support_signature=str(r["support_signature"]),
            source_sb_ids=tuple(_jloads_list(r["source_sb_ids_json"])),
            rejected_content=str(r["rejected_content"] or ""),
            authority_ref=str(r["authority_ref"] or "user"),
            reason=str(r["reason"] or ""),
            rejected_at=str(r["rejected_at"]),
            reopened_at=(str(r["reopened_at"]) if r["reopened_at"] else None),
            reopening_authority_ref=(
                str(r["reopening_authority_ref"]) if r["reopening_authority_ref"] else None
            ),
        )

    @staticmethod
    def _matches_any_rejection(
        rejs: Sequence[DerivedRejection],
        *,
        content_hash: str,
        support_sig: str,
        as_of_ep: float | None = None,
    ) -> bool:
        for rej in rejs:
            if not rej.is_active_at(as_of_ep):
                continue
            if rej.content_hash != content_hash:
                continue
            if rej.rejection_scope == "conclusion_claim" or rej.support_signature == support_sig:
                return True
        return False

    def record_rejection(
        self,
        *,
        artifact_kind: str,
        lineage_key: str,
        content: str,
        source_sb_ids: Sequence[str],
        artifact_id: str = "",
        rejection_scope: str = "derivation_only",
        reason: str = "",
        authority_ref: str = "user",
        rejected_at: str | None = None,
    ) -> DerivedRejection:
        """Persist a narrow `derivation_only` or broad `conclusion_claim` rejection (audit-preserving)."""
        if artifact_kind not in VALID_DERIVED_ARTIFACT_KINDS:
            raise ValueError(f"Unsupported artifact_kind: {artifact_kind!r}")
        if rejection_scope not in VALID_REJECTION_SCOPES:
            raise ValueError(f"Unsupported rejection_scope: {rejection_scope!r}")
        lkey = str(lineage_key or "").strip()
        clean_content = str(content or "").strip()
        if not lkey or not clean_content:
            raise ValueError("lineage_key and content must be nonempty")
        src_sbs = tuple(sorted(normalize_sb_ids(source_sb_ids), key=sb_num_sort_key))
        c_hash = compute_cognition_content_hash(clean_content)
        sup_sig = compute_sb_support_signature(src_sbs)
        now_iso = str(rejected_at or "").strip() or utc_now_iso()

        with self._tx() as conn:
            existing_rows = conn.execute(
                "SELECT * FROM derived_cognition_rejections "
                "WHERE artifact_kind = ? AND lineage_key = ? AND content_hash = ? "
                "AND rejection_scope = ? AND reopened_at IS NULL;",
                (artifact_kind, lkey, c_hash, rejection_scope),
            ).fetchall()
            for r in existing_rows:
                rec = self._row_to_rejection(r)
                if rejection_scope == "conclusion_claim" or rec.support_signature == sup_sig:
                    return rec

            rid = "crej_" + hashlib.sha256(
                f"{artifact_kind}|{lkey}|{rejection_scope}|{c_hash}|{sup_sig}|{now_iso}".encode()
            ).hexdigest()[:24]
            conn.execute(
                "INSERT OR IGNORE INTO derived_cognition_rejections("
                "rejection_id, artifact_kind, artifact_id, lineage_key, rejection_scope, content_hash, "
                "support_signature, source_sb_ids_json, rejected_content, authority_ref, reason, "
                "rejected_at, reopened_at, reopening_authority_ref"
                ") VALUES (?,?,?,?,?,?,?,?,?,?,?,?,NULL,NULL);",
                (
                    rid, artifact_kind, str(artifact_id or "").strip(), lkey, rejection_scope,
                    c_hash, sup_sig, _jdumps(list(src_sbs)), clean_content,
                    str(authority_ref or "user").strip() or "user", str(reason or "").strip(), now_iso,
                ),
            )
            # Drop any matching OPEN cognition draft so retracted conclusion cannot stay staged
            if artifact_kind in ("cognition_baseline", "cognition_draft"):
                for dr in conn.execute(
                    "SELECT draft_id, candidate_content FROM cognition_drafts "
                    "WHERE lineage_id = ? AND status = 'OPEN';",
                    (lkey,),
                ).fetchall():
                    if compute_cognition_content_hash(str(dr["candidate_content"])) == c_hash:
                        conn.execute(
                            "UPDATE cognition_drafts SET status = 'DROPPED', updated_at = ? WHERE draft_id = ?;",
                            (now_iso, str(dr["draft_id"])),
                        )
            out_row = conn.execute(
                "SELECT * FROM derived_cognition_rejections WHERE rejection_id = ?;", (rid,)
            ).fetchone()
            assert out_row is not None
            return self._row_to_rejection(out_row)

    def reopen_rejection(
        self,
        rejection_id: str,
        *,
        authority_ref: str = "user",
        reopened_at: str | None = None,
    ) -> DerivedRejection | None:
        rid = str(rejection_id or "").strip()
        if not rid:
            return None
        now_iso = str(reopened_at or "").strip() or utc_now_iso()
        auth = str(authority_ref or "user").strip() or "user"
        with self._tx() as conn:
            row = conn.execute(
                "SELECT * FROM derived_cognition_rejections WHERE rejection_id = ?;", (rid,)
            ).fetchone()
            if row is None:
                return None
            if row["reopened_at"] is None:
                conn.execute(
                    "UPDATE derived_cognition_rejections SET reopened_at = ?, reopening_authority_ref = ? "
                    "WHERE rejection_id = ?;",
                    (now_iso, auth, rid),
                )
            fresh = conn.execute(
                "SELECT * FROM derived_cognition_rejections WHERE rejection_id = ?;", (rid,)
            ).fetchone()
            return self._row_to_rejection(fresh) if fresh is not None else None

    def list_rejections(
        self,
        *,
        artifact_kind: str | None = None,
        lineage_key: str | None = None,
        active_only: bool = False,
    ) -> list[DerivedRejection]:
        conn = self._connect()
        try:
            clauses, params = [], []
            if artifact_kind is not None:
                clauses.append("artifact_kind = ?")
                params.append(artifact_kind)
            if lineage_key is not None:
                clauses.append("lineage_key = ?")
                params.append(lineage_key)
            if active_only:
                clauses.append("reopened_at IS NULL")
            where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            rows = conn.execute(
                f"SELECT * FROM derived_cognition_rejections {where} ORDER BY rejected_at ASC, rejection_id ASC;",
                params,
            ).fetchall()
            return [self._row_to_rejection(r) for r in rows]
        finally:
            conn.close()

    def is_rejected(
        self,
        *,
        artifact_kind: str,
        lineage_key: str,
        content: str,
        source_sb_ids: Sequence[str],
        as_of: str | None = None,
    ) -> bool:
        rejs = self.list_rejections(artifact_kind=artifact_kind, lineage_key=str(lineage_key).strip())
        if not rejs:
            return False
        return self._matches_any_rejection(
            rejs,
            content_hash=compute_cognition_content_hash(content),
            support_sig=compute_sb_support_signature(source_sb_ids),
            as_of_ep=parse_epoch(as_of),
        )

    def relevant_rejections(
        self,
        *,
        lineage_keys: Collection[str] = (),
        source_sb_ids: Collection[str] = (),
        artifact_kinds: Collection[str] = (),
        as_of: str | None = None,
    ) -> list[DerivedRejection]:
        """Return active rejections touching given lineages or SBs for compiler-prompt injection."""
        lset = {str(x).strip() for x in lineage_keys if str(x).strip()}
        sset = {str(x).strip() for x in source_sb_ids if str(x).strip()}
        kset = set(artifact_kinds)
        as_of_ep = parse_epoch(as_of)
        out: list[DerivedRejection] = []
        for rej in self.list_rejections(active_only=(as_of_ep is None)):
            if kset and rej.artifact_kind not in kset:
                continue
            if not rej.is_active_at(as_of_ep):
                continue
            if (lset and rej.lineage_key in lset) or (sset and bool(sset & set(rej.source_sb_ids))):
                out.append(rej)
        return out

    # ------------------------------------------------------------------
    # Watermark Metadata
    # ------------------------------------------------------------------

    def get_cognition_watermark_sb_ids(self) -> set[str]:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT meta_value FROM cognition_meta WHERE meta_key = 'cognition_watermark_sb_ids';"
            ).fetchone()
            return set(_jloads_list(row["meta_value"])) if row is not None else set()
        finally:
            conn.close()

    def set_cognition_watermark_sb_ids(self, sb_ids: Sequence[str], *, now: str | None = None) -> None:
        norm = sorted(normalize_sb_ids(sb_ids), key=sb_num_sort_key)
        with self._tx() as conn:
            conn.execute(
                "INSERT INTO cognition_meta(meta_key, meta_value, updated_at) "
                "VALUES ('cognition_watermark_sb_ids', ?, ?) "
                "ON CONFLICT(meta_key) DO UPDATE SET meta_value = excluded.meta_value, updated_at = excluded.updated_at;",
                (_jdumps(norm), str(now or "").strip() or utc_now_iso()),
            )


def _purge_all_cognition_tables(conn: sqlite3.Connection, existing: AbstractSet[str]) -> dict[str, int]:
    stats = {"purged_cognition_baselines": 0, "purged_cognition_drafts": 0, "purged_derived_rejections": 0}
    for tbl in ("cognition_heads", "cognition_baseline_refs", "cognition_draft_observations", "cognition_meta"):
        if tbl in existing:
            conn.execute(f"DELETE FROM {tbl};")
    for tbl, key in (
        ("cognition_baselines", "purged_cognition_baselines"),
        ("cognition_drafts", "purged_cognition_drafts"),
        ("derived_cognition_rejections", "purged_derived_rejections"),
    ):
        if tbl in existing:
            stats[key] = conn.execute(f"DELETE FROM {tbl};").rowcount
    return stats


def _purge_touched_baselines(
    conn: sqlite3.Connection, existing: AbstractSet[str], touched: AbstractSet[str]
) -> int:
    if "cognition_baselines" not in existing or "cognition_baseline_refs" not in existing:
        return 0
    t_list = sorted(touched)
    qm = ",".join("?" for _ in t_list)
    bad_bids = {
        str(r["baseline_id"])
        for r in conn.execute(
            f"SELECT DISTINCT baseline_id FROM cognition_baseline_refs WHERE sb_global_id IN ({qm});",
            t_list,
        ).fetchall()
    }
    if not bad_bids:
        return 0
    affected_lineages = {
        str(r["lineage_id"])
        for r in conn.execute(
            f"SELECT DISTINCT lineage_id FROM cognition_baselines WHERE baseline_id IN ({','.join('?' for _ in bad_bids)});",
            sorted(bad_bids),
        ).fetchall()
    }
    removed = 0
    for bid in sorted(bad_bids):
        conn.execute("DELETE FROM cognition_heads WHERE baseline_id = ?;", (bid,))
        conn.execute("DELETE FROM cognition_baseline_refs WHERE baseline_id = ?;", (bid,))
        removed += conn.execute("DELETE FROM cognition_baselines WHERE baseline_id = ?;", (bid,)).rowcount
    if "cognition_heads" in existing:
        now_iso = utc_now_iso()
        for lid in sorted(affected_lineages):
            surv = conn.execute(
                "SELECT baseline_id FROM cognition_baselines WHERE lineage_id = ? ORDER BY revision_number DESC LIMIT 1;",
                (lid,),
            ).fetchone()
            if surv is None:
                conn.execute("DELETE FROM cognition_heads WHERE lineage_id = ?;", (lid,))
            else:
                conn.execute(
                    "INSERT INTO cognition_heads(lineage_id, baseline_id, updated_at) VALUES (?,?,?) "
                    "ON CONFLICT(lineage_id) DO UPDATE SET baseline_id = excluded.baseline_id, updated_at = excluded.updated_at;",
                    (lid, str(surv["baseline_id"]), now_iso),
                )
    return removed


def _purge_touched_drafts_rejections_and_meta(
    conn: sqlite3.Connection, existing: AbstractSet[str], touched: AbstractSet[str]
) -> tuple[int, int]:
    purged_drafts, purged_rejs = 0, 0
    if "cognition_drafts" in existing:
        for r in conn.execute("SELECT draft_id, supporting_sb_ids_json FROM cognition_drafts;").fetchall():
            if set(_jloads_list(r["supporting_sb_ids_json"])) & touched:
                did = str(r["draft_id"])
                if "cognition_draft_observations" in existing:
                    conn.execute("DELETE FROM cognition_draft_observations WHERE draft_id = ?;", (did,))
                purged_drafts += conn.execute("DELETE FROM cognition_drafts WHERE draft_id = ?;", (did,)).rowcount
    if "derived_cognition_rejections" in existing:
        for r in conn.execute("SELECT rejection_id, source_sb_ids_json FROM derived_cognition_rejections;").fetchall():
            if set(_jloads_list(r["source_sb_ids_json"])) & touched:
                purged_rejs += conn.execute(
                    "DELETE FROM derived_cognition_rejections WHERE rejection_id = ?;", (str(r["rejection_id"]),)
                ).rowcount
    if "cognition_meta" in existing:
        row = conn.execute("SELECT meta_value FROM cognition_meta WHERE meta_key = 'cognition_watermark_sb_ids';").fetchone()
        if row is not None:
            rem = [gid for gid in _jloads_list(row["meta_value"]) if gid not in touched]
            conn.execute(
                "UPDATE cognition_meta SET meta_value = ?, updated_at = ? WHERE meta_key = 'cognition_watermark_sb_ids';",
                (_jdumps(rem), utc_now_iso()),
            )
    return purged_drafts, purged_rejs


def purge_cognition_tables_in_tx(
    conn: sqlite3.Connection,
    *,
    purged_sb_ids: AbstractSet[str],
    trimmed_sb_ids: AbstractSet[str],
    clear_all: bool = False,
) -> dict[str, int]:
    """Cascade-purge compiled cognition & rejection tables inside `purge_truespan_store()` BEFORE
    `checkpoint_truncate()` so fine-grained purges leave zero binary residuals on disk.
    """
    all_tables = (
        "cognition_baselines", "cognition_baseline_refs", "cognition_heads",
        "cognition_drafts", "cognition_draft_observations", "derived_cognition_rejections", "cognition_meta",
    )
    existing = {
        str(r["name"])
        for r in conn.execute(
            f"SELECT name FROM sqlite_master WHERE type = 'table' AND name IN ({','.join('?' for _ in all_tables)});",
            all_tables,
        ).fetchall()
    }
    stats = {"purged_cognition_baselines": 0, "purged_cognition_drafts": 0, "purged_derived_rejections": 0}
    if not existing:
        return stats
    if clear_all:
        return _purge_all_cognition_tables(conn, existing)
    touched = set(purged_sb_ids) | set(trimmed_sb_ids)
    if not touched:
        return stats
    stats["purged_cognition_baselines"] = _purge_touched_baselines(conn, existing, touched)
    stats["purged_cognition_drafts"], stats["purged_derived_rejections"] = (
        _purge_touched_drafts_rejections_and_meta(conn, existing, touched)
    )
    return stats


__all__ = [
    "VALID_DERIVED_ARTIFACT_KINDS", "VALID_DRAFT_STATUSES",
    "VALID_REJECTION_SCOPES", "VALID_SUPPORT_KINDS",
    "CognitionBaseline", "CognitionDraft", "DerivedRejection", "SQLiteCognitionStore",
    "compute_cognition_content_hash", "compute_sb_support_signature",
    "is_cognition_content_equivalent", "is_cognition_support_equivalent",
    "normalize_cognition_text", "normalize_sb_ids",
    "purge_cognition_tables_in_tx", "validate_model_trace",
]
