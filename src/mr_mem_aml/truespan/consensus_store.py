"""Physical SQLite WAL storage and deterministic projection engine for Defeasible Consensus Pools.

Hardened invariants:
1. Stored strictly under `<data_dir>/commons/<slug>_<sha16>/consensus.sqlite` (NEVER `tenants/`).
2. Compound PK `(subject_key, lane)` (`steady_fact` | `steady_boundary` | `bounded`).
3. Persisted `status` is time-independent; `effective_from_ms` / `expires_at_ms` are lazy-evaluated.
4. Canonical UTC ms (`observed_at_ms`) + monotonic `seq` defeat SQLite TEXT sort & clock skew.
5. Episode-sliced `bounded` rebuild separates comparative `probe_ok` from exact-bucket/global
   `recovery`, guards cooldown coalescing across recovery/retraction barriers, validates
   `target_trace_id` ownership, and preserves cross-device diversity in `recent_traces`.
6. Dedicated `idempotency_ledger` enforces principal/subject/lane/payload binding (409 on conflict).
7. Full-field recursive secret/Basic-Auth/URI/PII/tag scrubbing + allowlisted finite scalar
   `method_profile` prevent cross-agent credential exfiltration and indirect prompt injection.
8. Top-level `<data_dir>/consensus_purge_links.sqlite` (`synchronous=FULL`, `secure_delete=ON`,
   `0o600`) provides crash-safe write-ahead links & outbox, physical cascade `DELETE` of linked
   traces + dependent retractions + `consensus_rejections`, and verified `wal_checkpoint(TRUNCATE)`.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import threading
import time
import unicodedata
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .security import (
    _URI_OR_ABS_PATH_RE,
    InvalidRequest,
    contains_secret,
    extract_pii_matches,
    redact_pii_text,
    redact_secrets,
    scrub_abstract_only_text,
    set_secure_permissions,
)

VALID_LANES: tuple[str, ...] = ("steady_fact", "steady_boundary", "bounded")
VALID_STABILITY_CLASSES: tuple[str, ...] = ("steady", "bounded")
VALID_CATEGORIES: tuple[str, ...] = ("fact", "boundary", "incident", "trip_or_phase")
VALID_TRACE_KINDS: tuple[str, ...] = (
    "fact",
    "boundary",
    "failure",
    "probe_ok",
    "recovery",
    "state_change",
    "retraction",
)
VALID_ORIGIN_CHANNELS: tuple[str, ...] = (
    "owner_explicit",
    "tool_verified",
    "sleep_curated",
    "agent_observed",
)
VALID_REJECTION_SCOPES: tuple[str, ...] = ("derivation_only", "conclusion_claim")

CHANNEL_TO_TRUST_LEVEL: dict[str, str] = {
    "owner_explicit": "owner_verified",
    "tool_verified": "tool_verified",
    "sleep_curated": "sleep_curated",
    "agent_observed": "agent_untrusted",
}

_ALLOWED_METHOD_PROFILE_KEYS: frozenset[str] = frozenset(
    {
        "key_alias",
        "key",
        "proxy",
        "route",
        "transport",
        "task_tag",
        "task",
        "env",
        "region",
        "version",
        "provider",
        "tool",
    }
)
_CONTROL_TAG_RE = re.compile(
    r"</?(?:mr_mem_proposal|system|assistant|user|instructions?|prompt|tool_call)\b[^>]*>",
    re.IGNORECASE,
)
_BASIC_AUTH_URI_RE = re.compile(
    r"[A-Za-z][A-Za-z0-9+.-]*://[^\s/@\"']+?:[^\s/@\"']+?@[^\s\"']+"
)
_WHITESPACE_RE = re.compile(r"[\r\n\t]+")
_SUBJECT_KEY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:/-]{0,127}$")
_POOL_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,95}$")

DEFAULT_BOUNDED_DECAY_HOURS: float = 48.0
DEFAULT_COOLDOWN_SECONDS: float = 60.0
DEFAULT_MIN_RECURRENCE_SECONDS: float = 300.0
DEFAULT_CLOCK_SKEW_TOLERANCE_MS: int = 60_000
MAX_SUMMARY_CHARS: int = 240
MAX_LABEL_CHARS: int = 80
MAX_SCOPE_CHARS: int = 64
MAX_CODE_CHARS: int = 48
MAX_DEVICE_CHARS: int = 64
MAX_REASON_CHARS: int = 240
MAX_METHOD_STR_CHARS: int = 64
MAX_RECENT_TRACES: int = 5


class ConsensusConflictError(ValueError):
    """Conflict error (alias cycle or idempotency collision) mapped to HTTP 409."""


def now_utc_ms() -> int:
    return int(datetime.now(UTC).timestamp() * 1000)


def ms_to_utc_iso(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000.0, tz=UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def parse_utc_ms(
    raw: str | datetime | int | float | None, *, field_name: str = "timestamp"
) -> int | None:
    if raw is None:
        return None
    if isinstance(raw, bool):
        raise InvalidRequest(f"{field_name} must be an ISO-8601 timestamp")
    if isinstance(raw, (int, float)):
        if math.isnan(raw) or math.isinf(raw):
            raise InvalidRequest(f"{field_name} must be finite")
        return int(raw)
    if isinstance(raw, datetime):
        dt = raw if raw.tzinfo is not None else raw.replace(tzinfo=UTC)
        return int(dt.astimezone(UTC).timestamp() * 1000)
    if not isinstance(raw, str):
        raise InvalidRequest(f"{field_name} must be an ISO-8601 string")
    s = raw.strip()
    if not s:
        return None
    if s.endswith(("Z", "z")):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError as exc:
        raise InvalidRequest(f"invalid ISO-8601 {field_name}: {raw!r}") from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return int(dt.astimezone(UTC).timestamp() * 1000)


def normalize_subject_key(raw: Any, *, field_name: str = "subject_key") -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise InvalidRequest(f"{field_name} must be a nonempty string")
    val = raw.strip()
    if not _SUBJECT_KEY_RE.match(val):
        raise InvalidRequest(f"{field_name} has invalid syntax: {raw!r}")
    if (
        contains_secret(val)
        or "://" in val
        or ":/" in val
        or _BASIC_AUTH_URI_RE.search(val)
        or _URI_OR_ABS_PATH_RE.search(val)
        or extract_pii_matches(val)
    ):
        raise InvalidRequest(
            f"{field_name} must not contain secrets, PII, raw URIs, or absolute paths"
        )
    return val


def normalize_pool_id(raw: Any) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise InvalidRequest("pool_id must be a nonempty string")
    val = raw.strip()
    if not _POOL_ID_RE.match(val) or ".." in val:
        raise InvalidRequest(f"invalid pool_id: {raw!r}")
    return val


def consensus_pool_dir(data_dir: Path | str, pool_id: str) -> Path:
    pid = normalize_pool_id(pool_id)
    cleaned = "".join(ch for ch in pid if ch.isascii() and (ch.isalnum() or ch in ("_", "-")))[:24]
    digest = hashlib.sha256(pid.encode("utf-8")).hexdigest()[:16]
    commons_root = Path(data_dir).expanduser().resolve() / "commons"
    target = commons_root / f"{cleaned or 'pool'}_{digest}"
    if target.resolve().parent != commons_root.resolve():
        raise ValueError("invalid consensus pool path")
    return target


def consensus_sqlite_path(data_dir: Path | str, pool_id: str) -> Path:
    return consensus_pool_dir(data_dir, pool_id) / "consensus.sqlite"


def normalize_summary_hash(text: str) -> str:
    norm = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(text or ""))).strip().casefold()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def sanitize_consensus_text(
    raw: Any,
    *,
    field_name: str,
    max_chars: int,
    allow_empty: bool = False,
    forbid_uris: bool = True,
) -> str:
    if raw is None:
        if allow_empty:
            return ""
        raise InvalidRequest(f"{field_name} is required")
    if not isinstance(raw, str):
        raise InvalidRequest(f"{field_name} must be a string")
    if contains_secret(raw) or _BASIC_AUTH_URI_RE.search(raw):
        raise InvalidRequest(
            f"request rejected: sensitive credential material detected in {field_name}"
        )
    cleaned = _CONTROL_TAG_RE.sub(" ", raw)
    cleaned = re.sub(r"\s+", " ", _WHITESPACE_RE.sub(" ", cleaned)).strip()
    cleaned = redact_pii_text(redact_secrets(cleaned))
    if forbid_uris and (_URI_OR_ABS_PATH_RE.search(cleaned) is not None or "://" in cleaned):
        raise InvalidRequest(f"{field_name} must not contain raw URIs or absolute paths")
    if len(cleaned) > max_chars:
        raise InvalidRequest(f"{field_name} exceeds maximum length of {max_chars} chars")
    if not cleaned and not allow_empty:
        raise InvalidRequest(f"{field_name} must be a nonempty string")
    return cleaned


def validate_method_profile(raw: Any) -> dict[str, str | int | float | bool]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise InvalidRequest("method_profile must be a JSON object")
    clean: dict[str, str | int | float | bool] = {}
    for k, v in raw.items():
        if not isinstance(k, str) or k not in _ALLOWED_METHOD_PROFILE_KEYS:
            raise InvalidRequest(
                f"unsupported method_profile key {k!r}; allowed={sorted(_ALLOWED_METHOD_PROFILE_KEYS)}"
            )
        if v is None:
            continue
        if isinstance(v, bool):
            clean[k] = v
        elif isinstance(v, (int, float)):
            if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
                raise InvalidRequest(f"method_profile[{k!r}] must be finite")
            clean[k] = v
        elif isinstance(v, str):
            clean[k] = sanitize_consensus_text(
                v, field_name=f"method_profile.{k}", max_chars=MAX_METHOD_STR_CHARS, forbid_uris=True
            )
        else:
            raise InvalidRequest(f"method_profile[{k!r}] must be a scalar")
    return clean


def method_signature(method_profile: Mapping[str, Any]) -> str:
    if not method_profile:
        return "{}"
    return json.dumps(dict(method_profile), ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def resolve_lane(
    *, lane: str | None = None, stability_class: str | None = None, category: str | None = None
) -> tuple[str, str, str]:
    if lane is not None:
        ln = str(lane).strip().lower()
        if ln not in VALID_LANES:
            raise InvalidRequest(f"lane must be one of {VALID_LANES}, got {lane!r}")
        if ln == "steady_fact":
            eff_stab, eff_cat = "steady", "fact"
        elif ln == "steady_boundary":
            eff_stab, eff_cat = "steady", "boundary"
        else:
            eff_stab = "bounded"
            eff_cat = (category or "incident").strip().lower() if category else "incident"
            if eff_cat not in ("incident", "trip_or_phase"):
                raise InvalidRequest(f"bounded lane requires incident/trip_or_phase, got {eff_cat!r}")
        if stability_class and stability_class.strip().lower() != eff_stab:
            raise InvalidRequest(f"stability_class {stability_class!r} conflicts with lane {ln!r}")
        if category and category.strip().lower() != eff_cat:
            raise InvalidRequest(f"category {category!r} conflicts with lane {ln!r}")
        return ln, eff_stab, eff_cat

    stab = (stability_class or "bounded").strip().lower()
    if stab not in VALID_STABILITY_CLASSES:
        raise InvalidRequest(f"stability_class must be one of {VALID_STABILITY_CLASSES}")
    if stab == "steady":
        cat = (category or "fact").strip().lower()
        if cat in ("fact", "boundary"):
            return f"steady_{cat}", "steady", cat
        raise InvalidRequest("steady requires category 'fact' or 'boundary'")
    cat = (category or "incident").strip().lower()
    if cat not in ("incident", "trip_or_phase"):
        raise InvalidRequest("bounded requires category 'incident' or 'trip_or_phase'")
    return "bounded", "bounded", cat


def _open_consensus_sqlite(db_path: Path, *, synchronous: str = "NORMAL") -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path), timeout=15.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA secure_delete = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute(f"PRAGMA synchronous = {synchronous};")
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA busy_timeout = 15000;")
    conn.execute("PRAGMA temp_store = MEMORY;")
    return conn


def _checkpoint_truncate(db_path: Path, lock: threading.RLock, *, synchronous: str = "NORMAL") -> bool:
    """Run `PRAGMA wal_checkpoint(TRUNCATE)` with brief retry and return True iff busy == 0."""
    for attempt in range(5):
        with lock:
            conn = _open_consensus_sqlite(db_path, synchronous=synchronous)
            try:
                row = conn.execute("PRAGMA wal_checkpoint(TRUNCATE);").fetchone()
                busy = int(row[0]) if row is not None else 1
            finally:
                conn.close()
        if busy == 0:
            return True
        if attempt < 4:
            time.sleep(0.02 * (attempt + 1))
    return False


class SQLiteConsensusStore:
    """Single-writer WAL store for one isolated consensus pool."""

    DDL_STATEMENTS: tuple[str, ...] = (
        """
        CREATE TABLE IF NOT EXISTS public_traces (
            seq                         INTEGER PRIMARY KEY AUTOINCREMENT,
            trace_id                    TEXT NOT NULL UNIQUE,
            subject_key                 TEXT NOT NULL,
            subject_label               TEXT NOT NULL DEFAULT '',
            lane                        TEXT NOT NULL CHECK (lane IN ('steady_fact', 'steady_boundary', 'bounded')),
            stability_class             TEXT NOT NULL CHECK (stability_class IN ('steady', 'bounded')),
            category                    TEXT NOT NULL CHECK (category IN ('fact', 'boundary', 'incident', 'trip_or_phase')),
            kind                        TEXT NOT NULL CHECK (kind IN ('fact', 'boundary', 'failure', 'probe_ok', 'recovery', 'state_change', 'retraction')),
            recorded_by_principal_id    TEXT NOT NULL,
            device_id                   TEXT NOT NULL DEFAULT '',
            method_profile_json         TEXT NOT NULL DEFAULT '{}',
            method_sig                  TEXT NOT NULL DEFAULT '{}',
            scope_constraint            TEXT NOT NULL DEFAULT '',
            summary                     TEXT NOT NULL,
            outcome_code                TEXT NOT NULL DEFAULT '',
            observed_at                 TEXT NOT NULL,
            observed_at_ms              INTEGER NOT NULL,
            effective_from              TEXT,
            effective_from_ms           INTEGER,
            expected_until              TEXT,
            expected_until_ms           INTEGER,
            decay_hours                 REAL,
            origin_channel              TEXT NOT NULL CHECK (origin_channel IN ('owner_explicit', 'tool_verified', 'sleep_curated', 'agent_observed')),
            target_trace_id             TEXT,
            repeat_count                INTEGER NOT NULL DEFAULT 1,
            last_seen_at_ms             INTEGER NOT NULL,
            created_at                  TEXT NOT NULL
        );
        """,
        "CREATE INDEX IF NOT EXISTS idx_pt_subj_lane_seq ON public_traces(subject_key, lane, observed_at_ms ASC, seq ASC);",
        "CREATE INDEX IF NOT EXISTS idx_pt_target ON public_traces(target_trace_id);",
        """
        CREATE TABLE IF NOT EXISTS idempotency_ledger (
            idempotency_key  TEXT PRIMARY KEY,
            principal_id     TEXT NOT NULL,
            subject_key      TEXT NOT NULL,
            lane             TEXT NOT NULL,
            payload_sha256   TEXT NOT NULL,
            trace_id         TEXT NOT NULL,
            created_at       TEXT NOT NULL
        );
        """,
        """
        CREATE TABLE IF NOT EXISTS subject_aliases (
            alias_key             TEXT PRIMARY KEY,
            canonical_subject_key TEXT NOT NULL,
            created_by            TEXT NOT NULL,
            created_at            TEXT NOT NULL,
            CHECK (alias_key != canonical_subject_key)
        );
        """,
        "CREATE INDEX IF NOT EXISTS idx_sa_canonical ON subject_aliases(canonical_subject_key);",
        """
        CREATE TABLE IF NOT EXISTS consensus_projections (
            subject_key         TEXT NOT NULL,
            lane                TEXT NOT NULL CHECK (lane IN ('steady_fact', 'steady_boundary', 'bounded')),
            subject_label       TEXT NOT NULL,
            stability_class     TEXT NOT NULL CHECK (stability_class IN ('steady', 'bounded')),
            category            TEXT NOT NULL CHECK (category IN ('fact', 'boundary', 'incident', 'trip_or_phase')),
            status              TEXT NOT NULL CHECK (status IN ('observing', 'active', 'resolved', 'retracted', 'archived')),
            current_summary     TEXT NOT NULL,
            scope_constraint    TEXT NOT NULL DEFAULT '',
            trust_level         TEXT NOT NULL DEFAULT 'agent_untrusted',
            trace_count         INTEGER NOT NULL DEFAULT 1,
            distinct_actors     INTEGER NOT NULL DEFAULT 1,
            distinct_devices    INTEGER NOT NULL DEFAULT 1,
            distinct_methods    INTEGER NOT NULL DEFAULT 1,
            recent_traces_json  TEXT NOT NULL DEFAULT '[]',
            first_observed_at   TEXT NOT NULL,
            first_observed_ms   INTEGER NOT NULL,
            last_confirmed_at   TEXT NOT NULL,
            last_confirmed_ms   INTEGER NOT NULL,
            effective_from      TEXT,
            effective_from_ms   INTEGER,
            expected_until      TEXT,
            expected_until_ms   INTEGER,
            expires_at          TEXT,
            expires_at_ms       INTEGER,
            resolved_at         TEXT,
            evolution_kind      TEXT NOT NULL DEFAULT 'none' CHECK (evolution_kind IN ('none', 'state_change', 'correction_retraction')),
            updated_at          TEXT NOT NULL,
            PRIMARY KEY (subject_key, lane)
        );
        """,
        "CREATE INDEX IF NOT EXISTS idx_cp_status_lane ON consensus_projections(status, lane, last_confirmed_ms DESC);",
        """
        CREATE TABLE IF NOT EXISTS consensus_rejections (
            rejection_id          TEXT PRIMARY KEY,
            subject_key           TEXT NOT NULL,
            lane                  TEXT NOT NULL CHECK (lane IN ('steady_fact', 'steady_boundary', 'bounded')),
            target_trace_id       TEXT,
            rejected_summary_text TEXT NOT NULL,
            rejected_summary_hash TEXT NOT NULL,
            reason                TEXT NOT NULL,
            scope                 TEXT NOT NULL CHECK (scope IN ('derivation_only', 'conclusion_claim')),
            support_signature     TEXT NOT NULL DEFAULT '',
            created_at            TEXT NOT NULL,
            reopened_at           TEXT
        );
        """,
        "CREATE INDEX IF NOT EXISTS idx_cr_subj_lane ON consensus_rejections(subject_key, lane, reopened_at);",
        "CREATE INDEX IF NOT EXISTS idx_cr_target ON consensus_rejections(target_trace_id);",
    )

    def __init__(
        self,
        *,
        pool_id: str,
        db_path: Path | str,
        pool_policy: str = "engineering",
        default_decay_hours: float = DEFAULT_BOUNDED_DECAY_HOURS,
        cooldown_seconds: float = DEFAULT_COOLDOWN_SECONDS,
        min_recurrence_seconds: float = DEFAULT_MIN_RECURRENCE_SECONDS,
        clock_skew_tolerance_ms: int = DEFAULT_CLOCK_SKEW_TOLERANCE_MS,
        clock_fn: Callable[[], int] = now_utc_ms,
    ) -> None:
        self.pool_id = normalize_pool_id(pool_id)
        self.db_path = Path(db_path).expanduser().resolve()
        if pool_policy not in ("engineering", "personal"):
            raise ValueError(f"unsupported pool_policy: {pool_policy!r}")
        self.pool_policy = pool_policy
        self.default_decay_hours = float(default_decay_hours)
        self.cooldown_ms = max(0, int(float(cooldown_seconds) * 1000))
        self.min_recurrence_ms = max(0, int(float(min_recurrence_seconds) * 1000))
        self.clock_skew_tolerance_ms = max(0, int(clock_skew_tolerance_ms))
        self._clock_fn = clock_fn
        self._lock = threading.RLock()
        self._closed = False

        existed = self.db_path.parent.exists()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        if not existed:
            set_secure_permissions(self.db_path.parent, is_dir=True)
        with self._write_tx() as conn:
            for stmt in self.DDL_STATEMENTS:
                conn.execute(stmt)
        set_secure_permissions(self.db_path, is_dir=False)

    @contextmanager
    def _write_tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            if self._closed:
                raise RuntimeError(f"consensus store {self.pool_id!r} is closed")
            conn = _open_consensus_sqlite(self.db_path, synchronous="NORMAL")
            try:
                conn.execute("BEGIN IMMEDIATE;")
                yield conn
                if conn.in_transaction:
                    conn.execute("COMMIT;")
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK;")
                raise
            finally:
                conn.close()

    @contextmanager
    def _read_conn(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            if self._closed:
                raise RuntimeError(f"consensus store {self.pool_id!r} is closed")
            conn = _open_consensus_sqlite(self.db_path, synchronous="NORMAL")
            try:
                yield conn
            finally:
                conn.close()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            conn = _open_consensus_sqlite(self.db_path, synchronous="NORMAL")
            try:
                conn.execute("PRAGMA wal_checkpoint(PASSIVE);")
            finally:
                conn.close()

    @staticmethod
    def _resolve_canonical_key_locked(conn: sqlite3.Connection, subject_key: str) -> str:
        cur = subject_key
        visited: set[str] = {cur}
        while True:
            row = conn.execute(
                "SELECT canonical_subject_key FROM subject_aliases WHERE alias_key = ?;", (cur,)
            ).fetchone()
            if row is None:
                return cur
            nxt = str(row["canonical_subject_key"])
            if nxt in visited:
                raise ConsensusConflictError(f"alias cycle detected at {cur!r} -> {nxt!r}")
            visited.add(nxt)
            cur = nxt

    @staticmethod
    def _all_keys_for_canonical_locked(conn: sqlite3.Connection, canonical_key: str) -> list[str]:
        rows = conn.execute(
            "SELECT alias_key FROM subject_aliases WHERE canonical_subject_key = ?;", (canonical_key,)
        ).fetchall()
        return [canonical_key, *[str(r["alias_key"]) for r in rows]]

    def _format_trace_display(self, row: Mapping[str, Any], *, clamp_as_of: bool = False) -> dict[str, Any]:
        actor = "owner" if self.pool_policy == "personal" else str(row["recorded_by_principal_id"])
        item: dict[str, Any] = {
            "trace_id": str(row["trace_id"]),
            "actor": actor,
            "kind": str(row["kind"]),
            "at": str(row["observed_at"]),
        }
        dev = str(row["device_id"] or "")
        if dev and self.pool_policy != "personal":
            item["device"] = dev
        try:
            mp = json.loads(str(row["method_profile_json"] or "{}"))
        except json.JSONDecodeError:
            mp = {}
        if mp and self.pool_policy != "personal":
            item["method"] = mp
        code = str(row["outcome_code"] or "")
        if code:
            item["code"] = code
        rep = 1 if clamp_as_of else int(row["repeat_count"] or 1)
        if rep > 1:
            item["repeat_count"] = rep
        return item

    def _select_diverse_recent_traces(
        self, rows: Sequence[Mapping[str, Any]], *, clamp_as_of: bool = False
    ) -> list[dict[str, Any]]:
        ordered = sorted(rows, key=lambda r: int(r["seq"]), reverse=True)
        picked: list[Mapping[str, Any]] = []
        seen_ids: set[str] = set()
        seen_buckets: set[tuple[str, str, str]] = set()
        for r in ordered:
            bucket = (str(r["device_id"] or ""), str(r["method_sig"] or "{}"), str(r["kind"]))
            if bucket not in seen_buckets:
                seen_buckets.add(bucket)
                picked.append(r)
                seen_ids.add(str(r["trace_id"]))
                if len(picked) >= MAX_RECENT_TRACES:
                    break
        for r in ordered:
            if len(picked) >= MAX_RECENT_TRACES:
                break
            tid = str(r["trace_id"])
            if tid not in seen_ids:
                picked.append(r)
                seen_ids.add(tid)
        return [self._format_trace_display(r, clamp_as_of=clamp_as_of) for r in picked]

    @staticmethod
    def _effective_seen_ms(row: Mapping[str, Any], eval_now_ms: int | None) -> int:
        obs = int(row["observed_at_ms"])
        last = int(row.get("last_seen_at_ms") or obs)
        if eval_now_ms is not None:
            return min(last, eval_now_ms)
        return last

    @staticmethod
    def _build_retracted_projection(
        canonical_key: str, lane: str, latest_retraction: Mapping[str, Any], now_iso: str
    ) -> dict[str, Any]:
        return {
            "subject_key": canonical_key,
            "lane": lane,
            "subject_label": str(latest_retraction["subject_label"] or canonical_key),
            "stability_class": "steady" if lane.startswith("steady") else "bounded",
            "category": str(latest_retraction["category"]),
            "status": "retracted",
            "current_summary": str(latest_retraction["summary"]),
            "scope_constraint": str(latest_retraction["scope_constraint"] or ""),
            "trust_level": CHANNEL_TO_TRUST_LEVEL.get(str(latest_retraction["origin_channel"]), "agent_untrusted"),
            "trace_count": 0,
            "distinct_actors": 0,
            "distinct_devices": 0,
            "distinct_methods": 0,
            "recent_traces_json": "[]",
            "first_observed_at": str(latest_retraction["observed_at"]),
            "first_observed_ms": int(latest_retraction["observed_at_ms"]),
            "last_confirmed_at": str(latest_retraction["observed_at"]),
            "last_confirmed_ms": int(latest_retraction["observed_at_ms"]),
            "effective_from": None,
            "effective_from_ms": None,
            "expected_until": None,
            "expected_until_ms": None,
            "expires_at": None,
            "expires_at_ms": None,
            "resolved_at": str(latest_retraction["observed_at"]),
            "evolution_kind": "correction_retraction",
            "updated_at": now_iso,
        }

    def _build_steady_projection(
        self, canonical_key: str, lane: str, surviving: Sequence[dict[str, Any]], *, clamp: bool, now_iso: str
    ) -> dict[str, Any]:
        latest, earliest = surviving[-1], surviving[0]
        has_sc = any(r["kind"] == "state_change" for r in surviving) or len(surviving) > 1
        return {
            "subject_key": canonical_key,
            "lane": lane,
            "subject_label": str(latest["subject_label"] or earliest["subject_label"] or canonical_key),
            "stability_class": "steady",
            "category": "boundary" if lane == "steady_boundary" else "fact",
            "status": "active",
            "current_summary": str(latest["summary"]),
            "scope_constraint": str(latest["scope_constraint"] or ""),
            "trust_level": CHANNEL_TO_TRUST_LEVEL.get(str(latest["origin_channel"]), "agent_untrusted"),
            "trace_count": len(surviving),
            "distinct_actors": len({str(r["recorded_by_principal_id"]) for r in surviving}),
            "distinct_devices": len({str(r["device_id"]) for r in surviving if r["device_id"]}),
            "distinct_methods": len({str(r["method_sig"]) for r in surviving}),
            "recent_traces_json": json.dumps(
                self._select_diverse_recent_traces(surviving, clamp_as_of=clamp),
                ensure_ascii=False,
                separators=(",", ":"),
            ),
            "first_observed_at": str(earliest["observed_at"]),
            "first_observed_ms": int(earliest["observed_at_ms"]),
            "last_confirmed_at": str(latest["observed_at"]),
            "last_confirmed_ms": int(latest["observed_at_ms"]),
            "effective_from": latest["effective_from"],
            "effective_from_ms": latest["effective_from_ms"],
            "expected_until": None,
            "expected_until_ms": None,
            "expires_at": None,
            "expires_at_ms": None,
            "resolved_at": None,
            "evolution_kind": "state_change" if has_sc else "none",
            "updated_at": now_iso,
        }

    def _build_trip_projection(
        self, canonical_key: str, surviving: Sequence[dict[str, Any]], *, clamp: bool, now_iso: str
    ) -> dict[str, Any]:
        ep: list[dict[str, Any]] = []
        for r in surviving:
            if ep and ep[-1]["kind"] == "recovery":
                ep = []
            ep.append(r)
        earliest, latest = ep[0], ep[-1]
        resolved = latest["kind"] == "recovery"
        content_rows = [r for r in ep if r["kind"] in ("fact", "state_change")]
        src = content_rows[-1] if content_rows else latest
        decay_h = float(src["decay_hours"]) if src["decay_hours"] is not None else self.default_decay_hours
        eff_from_ms, exp_until_ms = src["effective_from_ms"], src["expected_until_ms"]
        end_ms = exp_until_ms if exp_until_ms is not None else (
            (eff_from_ms if eff_from_ms is not None else int(src["observed_at_ms"])) + int(decay_h * 3600_000)
        )
        label = next((str(r["subject_label"]) for r in reversed(ep) if r["subject_label"]), canonical_key)
        return {
            "subject_key": canonical_key,
            "lane": "bounded",
            "subject_label": label,
            "stability_class": "bounded",
            "category": "trip_or_phase",
            "status": "resolved" if resolved else "active",
            "current_summary": str(latest["summary"] if resolved else src["summary"]),
            "scope_constraint": str(src["scope_constraint"] or ""),
            "trust_level": CHANNEL_TO_TRUST_LEVEL.get(str(src["origin_channel"]), "agent_untrusted"),
            "trace_count": len(ep),
            "distinct_actors": len({str(r["recorded_by_principal_id"]) for r in ep}),
            "distinct_devices": len({str(r["device_id"]) for r in ep if r["device_id"]}),
            "distinct_methods": len({str(r["method_sig"]) for r in ep}),
            "recent_traces_json": json.dumps(
                self._select_diverse_recent_traces(ep, clamp_as_of=clamp),
                ensure_ascii=False,
                separators=(",", ":"),
            ),
            "first_observed_at": str(earliest["observed_at"]),
            "first_observed_ms": int(earliest["observed_at_ms"]),
            "last_confirmed_at": str(latest["observed_at"]),
            "last_confirmed_ms": int(latest["observed_at_ms"]),
            "effective_from": ms_to_utc_iso(int(eff_from_ms)) if eff_from_ms is not None else None,
            "effective_from_ms": int(eff_from_ms) if eff_from_ms is not None else None,
            "expected_until": ms_to_utc_iso(int(exp_until_ms)) if exp_until_ms is not None else None,
            "expected_until_ms": int(exp_until_ms) if exp_until_ms is not None else None,
            "expires_at": ms_to_utc_iso(int(end_ms)),
            "expires_at_ms": int(end_ms),
            "resolved_at": str(latest["observed_at"]) if resolved else None,
            "evolution_kind": "state_change" if any(r["kind"] == "state_change" for r in ep) else "none",
            "updated_at": now_iso,
        }

    @staticmethod
    def _apply_incident_recovery(
        r: Mapping[str, Any], active_buckets: dict[tuple[str, str], list[dict[str, Any]]]
    ) -> bool:
        sc = str(r["scope_constraint"] or "").strip()
        sc_low = sc.lower()
        if sc_low in ("", "global"):
            active_buckets.clear()
            return True
        target_dev = str(r["device_id"] or "")
        if not target_dev and sc_low.startswith("device:"):
            target_dev = sc.split(":", 1)[1].strip()
        has_method = str(r["method_sig"] or "{}") != "{}"
        for bk in list(active_buckets):
            if (has_method and bk == (target_dev, str(r["method_sig"]))) or (
                not has_method and target_dev and bk[0] == target_dev
            ):
                active_buckets.pop(bk, None)
        return not active_buckets

    def _build_incident_projection(
        self,
        canonical_key: str,
        surviving: Sequence[dict[str, Any]],
        *,
        eval_now_ms: int | None,
        clamp: bool,
        now_iso: str,
    ) -> dict[str, Any]:
        ep_rows: list[dict[str, Any]] = []
        active_buckets: dict[tuple[str, str], list[dict[str, Any]]] = {}
        last_resolved_row: dict[str, Any] | None = None
        last_fail_or_rec_ms: int | None = None
        last_decay_ms: int = int(self.default_decay_hours * 3600_000)

        for r in surviving:
            kind, cur_ms = str(r["kind"]), int(r["observed_at_ms"])
            r_decay_h = float(r["decay_hours"]) if r["decay_hours"] is not None else self.default_decay_hours
            r_decay_ms = max(1000, int(r_decay_h * 3600_000))
            if kind == "failure" and (
                (not active_buckets and last_resolved_row is not None)
                or (last_fail_or_rec_ms is not None and (cur_ms - last_fail_or_rec_ms) > last_decay_ms)
                or (not active_buckets and ep_rows and (cur_ms - int(ep_rows[-1]["observed_at_ms"])) > r_decay_ms)
            ):
                ep_rows, last_resolved_row = [], None
                active_buckets.clear()

            ep_rows.append(r)
            bucket = (str(r["device_id"] or ""), str(r["method_sig"] or "{}"))
            if kind == "failure":
                active_buckets.setdefault(bucket, []).append(r)
                last_resolved_row = None
                last_fail_or_rec_ms, last_decay_ms = self._effective_seen_ms(r, eval_now_ms), r_decay_ms
            elif kind == "recovery":
                if self._apply_incident_recovery(r, active_buckets):
                    last_resolved_row = r
                last_fail_or_rec_ms = cur_ms

        earliest, latest = ep_rows[0], ep_rows[-1]
        label = next((str(r["subject_label"]) for r in reversed(ep_rows) if r["subject_label"]), canonical_key)
        recent_json = json.dumps(
            self._select_diverse_recent_traces(ep_rows, clamp_as_of=clamp),
            ensure_ascii=False,
            separators=(",", ":"),
        )
        if not active_buckets:
            res_row = last_resolved_row or latest
            return {
                "subject_key": canonical_key,
                "lane": "bounded",
                "subject_label": label,
                "stability_class": "bounded",
                "category": "incident",
                "status": "resolved",
                "current_summary": str(res_row["summary"]),
                "scope_constraint": str(res_row["scope_constraint"] or ""),
                "trust_level": CHANNEL_TO_TRUST_LEVEL.get(str(res_row["origin_channel"]), "agent_untrusted"),
                "trace_count": len(ep_rows),
                "distinct_actors": len({str(r["recorded_by_principal_id"]) for r in ep_rows}),
                "distinct_devices": len({str(r["device_id"]) for r in ep_rows if r["device_id"]}),
                "distinct_methods": len({str(r["method_sig"]) for r in ep_rows}),
                "recent_traces_json": recent_json,
                "first_observed_at": str(earliest["observed_at"]),
                "first_observed_ms": int(earliest["observed_at_ms"]),
                "last_confirmed_at": str(latest["observed_at"]),
                "last_confirmed_ms": int(latest["observed_at_ms"]),
                "effective_from": None,
                "effective_from_ms": None,
                "expected_until": None,
                "expected_until_ms": None,
                "expires_at": None,
                "expires_at_ms": None,
                "resolved_at": str(res_row["observed_at"]),
                "evolution_kind": "none",
                "updated_at": now_iso,
            }

        active_fail_rows = [r for grp in active_buckets.values() for r in grp]
        latest_fail = max(active_fail_rows, key=lambda r: int(r["seq"]))
        first_fail_ms = min(int(r["observed_at_ms"]) for r in active_fail_rows)
        last_fail_ms = max(self._effective_seen_ms(r, eval_now_ms) for r in active_fail_rows)
        fail_devices = {str(r["device_id"]) for r in active_fail_rows if r["device_id"]}
        fail_methods = {str(r["method_sig"]) for r in active_fail_rows}
        is_promoted = (
            len(fail_devices) >= 2
            or len(fail_methods) >= 2
            or (last_fail_ms - first_fail_ms) >= self.min_recurrence_ms
        )
        explicit_scope = str(latest_fail["scope_constraint"] or "")
        if explicit_scope:
            eff_scope = explicit_scope
        elif len(fail_devices) == 1:
            eff_scope = "" if self.pool_policy == "personal" else f"observed_on:{next(iter(fail_devices))}"
        elif len(fail_devices) >= 2:
            eff_scope = "global"
        else:
            eff_scope = ""
        decay_h = float(latest_fail["decay_hours"]) if latest_fail["decay_hours"] is not None else self.default_decay_hours
        expires_ms = last_fail_ms + int(decay_h * 3600_000)
        return {
            "subject_key": canonical_key,
            "lane": "bounded",
            "subject_label": label,
            "stability_class": "bounded",
            "category": "incident",
            "status": "active" if is_promoted else "observing",
            "current_summary": str(latest_fail["summary"]),
            "scope_constraint": eff_scope,
            "trust_level": CHANNEL_TO_TRUST_LEVEL.get(str(latest_fail["origin_channel"]), "agent_untrusted"),
            "trace_count": len(ep_rows),
            "distinct_actors": len({str(r["recorded_by_principal_id"]) for r in ep_rows}),
            "distinct_devices": len(fail_devices),
            "distinct_methods": len(fail_methods),
            "recent_traces_json": recent_json,
            "first_observed_at": str(earliest["observed_at"]),
            "first_observed_ms": int(earliest["observed_at_ms"]),
            "last_confirmed_at": str(latest["observed_at"]),
            "last_confirmed_ms": int(latest["observed_at_ms"]),
            "effective_from": None,
            "effective_from_ms": None,
            "expected_until": None,
            "expected_until_ms": None,
            "expires_at": ms_to_utc_iso(expires_ms),
            "expires_at_ms": expires_ms,
            "resolved_at": None,
            "evolution_kind": "none",
            "updated_at": now_iso,
        }

    def _compute_lane_projection(
        self,
        canonical_key: str,
        lane: str,
        raw_rows: Sequence[Mapping[str, Any]],
        *,
        eval_now_ms: int | None = None,
    ) -> dict[str, Any] | None:
        if not raw_rows:
            return None
        rows = [dict(r) for r in raw_rows]
        if eval_now_ms is not None:
            rows = [r for r in rows if int(r["observed_at_ms"]) <= eval_now_ms]
            if not rows:
                return None

        is_incident_lane = lane == "bounded" and any(r["category"] == "incident" for r in rows)
        rows.sort(
            key=(lambda r: int(r["seq"]))
            if is_incident_lane
            else (lambda r: (int(r["observed_at_ms"]), int(r["seq"])))
        )

        retracted_ids: set[str] = set()
        blanket_retract_seq = -1
        latest_retraction: dict[str, Any] | None = None
        for r in rows:
            if r["kind"] == "retraction":
                latest_retraction = r
                if r.get("target_trace_id"):
                    retracted_ids.add(str(r["target_trace_id"]))
                else:
                    blanket_retract_seq = max(blanket_retract_seq, int(r["seq"]))

        surviving = [
            r
            for r in rows
            if r["kind"] != "retraction"
            and str(r["trace_id"]) not in retracted_ids
            and int(r["seq"]) > blanket_retract_seq
        ]
        now_iso = ms_to_utc_iso(self._clock_fn())
        clamp = eval_now_ms is not None

        if not surviving:
            return (
                self._build_retracted_projection(canonical_key, lane, latest_retraction, now_iso)
                if latest_retraction is not None
                else None
            )
        if lane in ("steady_fact", "steady_boundary"):
            return self._build_steady_projection(canonical_key, lane, surviving, clamp=clamp, now_iso=now_iso)
        active_cat = str(surviving[-1]["category"])
        cat_rows = [r for r in surviving if str(r["category"]) == active_cat]
        if active_cat == "trip_or_phase":
            cat_rows.sort(key=lambda r: (int(r["observed_at_ms"]), int(r["seq"])))
            return self._build_trip_projection(canonical_key, cat_rows, clamp=clamp, now_iso=now_iso)
        return self._build_incident_projection(
            canonical_key, cat_rows, eval_now_ms=eval_now_ms, clamp=clamp, now_iso=now_iso
        )

    def _rebuild_lane_locked(
        self, conn: sqlite3.Connection, canonical_key: str, lane: str
    ) -> dict[str, Any] | None:
        all_keys = self._all_keys_for_canonical_locked(conn, canonical_key)
        qm = ",".join("?" for _ in all_keys)
        rows = conn.execute(
            f"SELECT * FROM public_traces WHERE subject_key IN ({qm}) AND lane = ? ORDER BY seq ASC;",
            (*all_keys, lane),
        ).fetchall()
        proj = self._compute_lane_projection(canonical_key, lane, rows)
        if proj is None:
            conn.execute(
                "DELETE FROM consensus_projections WHERE subject_key = ? AND lane = ?;",
                (canonical_key, lane),
            )
            return None
        conn.execute(
            """
            INSERT INTO consensus_projections (
                subject_key, lane, subject_label, stability_class, category, status,
                current_summary, scope_constraint, trust_level,
                trace_count, distinct_actors, distinct_devices, distinct_methods,
                recent_traces_json, first_observed_at, first_observed_ms,
                last_confirmed_at, last_confirmed_ms, effective_from, effective_from_ms,
                expected_until, expected_until_ms, expires_at, expires_at_ms,
                resolved_at, evolution_kind, updated_at
            ) VALUES (
                :subject_key, :lane, :subject_label, :stability_class, :category, :status,
                :current_summary, :scope_constraint, :trust_level,
                :trace_count, :distinct_actors, :distinct_devices, :distinct_methods,
                :recent_traces_json, :first_observed_at, :first_observed_ms,
                :last_confirmed_at, :last_confirmed_ms, :effective_from, :effective_from_ms,
                :expected_until, :expected_until_ms, :expires_at, :expires_at_ms,
                :resolved_at, :evolution_kind, :updated_at
            )
            ON CONFLICT(subject_key, lane) DO UPDATE SET
                subject_label = excluded.subject_label, stability_class = excluded.stability_class,
                category = excluded.category, status = excluded.status,
                current_summary = excluded.current_summary, scope_constraint = excluded.scope_constraint,
                trust_level = excluded.trust_level, trace_count = excluded.trace_count,
                distinct_actors = excluded.distinct_actors, distinct_devices = excluded.distinct_devices,
                distinct_methods = excluded.distinct_methods, recent_traces_json = excluded.recent_traces_json,
                first_observed_at = excluded.first_observed_at, first_observed_ms = excluded.first_observed_ms,
                last_confirmed_at = excluded.last_confirmed_at, last_confirmed_ms = excluded.last_confirmed_ms,
                effective_from = excluded.effective_from, effective_from_ms = excluded.effective_from_ms,
                expected_until = excluded.expected_until, expected_until_ms = excluded.expected_until_ms,
                expires_at = excluded.expires_at, expires_at_ms = excluded.expires_at_ms,
                resolved_at = excluded.resolved_at, evolution_kind = excluded.evolution_kind,
                updated_at = excluded.updated_at;
            """,
            proj,
        )
        return proj

    def _check_idempotency_locked(
        self,
        conn: sqlite3.Connection,
        *,
        idem: str | None,
        principal_id: str,
        canonical_key: str,
        lane: str,
        payload_sha: str,
    ) -> dict[str, Any] | None:
        if idem is None:
            return None
        id_row = conn.execute(
            "SELECT * FROM idempotency_ledger WHERE idempotency_key = ?;", (idem,)
        ).fetchone()
        if id_row is None:
            return None
        ex_canon = self._resolve_canonical_key_locked(conn, str(id_row["subject_key"]))
        if (
            str(id_row["principal_id"]) != principal_id
            or ex_canon != canonical_key
            or str(id_row["lane"]) != lane
            or str(id_row["payload_sha256"]) != payload_sha
        ):
            raise ConsensusConflictError(
                f"idempotency_key {idem!r} already bound to a different request"
            )
        proj = conn.execute(
            "SELECT * FROM consensus_projections WHERE subject_key = ? AND lane = ?;",
            (ex_canon, lane),
        ).fetchone()
        return {
            "ok": True,
            "pool_id": self.pool_id,
            "trace_id": str(id_row["trace_id"]),
            "canonical_subject_key": ex_canon,
            "lane": lane,
            "idempotent_hit": True,
            "coalesced": False,
            "projection": dict(proj) if proj is not None else None,
        }

    def _validate_target_trace_locked(
        self,
        conn: sqlite3.Connection,
        *,
        target_trace_id: str | None,
        canonical_key: str,
        lane: str,
    ) -> str | None:
        if target_trace_id is None:
            return None
        t_row = conn.execute(
            "SELECT subject_key, lane, summary FROM public_traces WHERE trace_id = ?;",
            (target_trace_id,),
        ).fetchone()
        if t_row is None:
            raise InvalidRequest(f"unknown target_trace_id: {target_trace_id!r}")
        t_canon = self._resolve_canonical_key_locked(conn, str(t_row["subject_key"]))
        if t_canon != canonical_key or str(t_row["lane"]) != lane:
            raise InvalidRequest("target_trace_id does not belong to target subject_key/lane")
        return str(t_row["summary"])

    def _try_coalesce_cooldown_locked(
        self,
        conn: sqlite3.Connection,
        *,
        all_keys: Sequence[str],
        canonical_key: str,
        lane: str,
        principal_id: str,
        device_id: str,
        mp_json: str,
        kind: str,
        code: str,
        obs_ms: int,
        srv_now_ms: int,
        idem: str | None,
        payload_sha: str,
    ) -> dict[str, Any] | None:
        if kind not in ("failure", "probe_ok") or self.cooldown_ms <= 0:
            return None
        qm = ",".join("?" for _ in all_keys)
        barrier_row = conn.execute(
            f"SELECT COALESCE(MAX(seq), 0) AS bseq FROM public_traces WHERE subject_key IN ({qm}) AND lane = ? AND kind IN ('recovery', 'retraction');",
            (*all_keys, lane),
        ).fetchone()
        barrier_seq = int(barrier_row["bseq"]) if barrier_row is not None else 0
        cool_row = conn.execute(
            f"""
            SELECT seq, trace_id, last_seen_at_ms, repeat_count FROM public_traces
            WHERE subject_key IN ({qm}) AND lane = ? AND seq > ?
              AND recorded_by_principal_id = ? AND device_id = ?
              AND method_sig = ? AND kind = ? AND outcome_code = ?
              AND last_seen_at_ms >= ? AND observed_at_ms <= ?
            ORDER BY seq DESC LIMIT 1;
            """,
            (*all_keys, lane, barrier_seq, principal_id, device_id, mp_json, kind, code, obs_ms - self.cooldown_ms, obs_ms),
        ).fetchone()
        if cool_row is None:
            return None
        conn.execute(
            "UPDATE public_traces SET repeat_count = repeat_count + 1, last_seen_at_ms = ? WHERE seq = ?;",
            (max(int(cool_row["last_seen_at_ms"]), obs_ms), int(cool_row["seq"])),
        )
        if idem is not None:
            conn.execute(
                "INSERT INTO idempotency_ledger (idempotency_key, principal_id, subject_key, lane, payload_sha256, trace_id, created_at) VALUES (?, ?, ?, ?, ?, ?, ?);",
                (idem, principal_id, canonical_key, lane, payload_sha, str(cool_row["trace_id"]), ms_to_utc_iso(srv_now_ms)),
            )
        proj = self._rebuild_lane_locked(conn, canonical_key, lane)
        return {
            "ok": True,
            "pool_id": self.pool_id,
            "trace_id": str(cool_row["trace_id"]),
            "canonical_subject_key": canonical_key,
            "lane": lane,
            "idempotent_hit": False,
            "coalesced": True,
            "repeat_count": int(cool_row["repeat_count"]) + 1,
            "projection": proj,
        }

    def _insert_rejection_locked(
        self,
        conn: sqlite3.Connection,
        *,
        canonical_key: str,
        lane: str,
        target_trace_id: str | None,
        target_summary: str | None,
        fallback_summary: str,
        reason: str | None,
        scope: str | None,
        support_signature: str,
        created_iso: str,
    ) -> str:
        r_scope = (scope or "conclusion_claim").strip().lower()
        if r_scope not in VALID_REJECTION_SCOPES:
            raise InvalidRequest(f"rejection_scope must be one of {VALID_REJECTION_SCOPES}")
        r_reason = sanitize_consensus_text(
            reason or fallback_summary, field_name="reason", max_chars=MAX_REASON_CHARS, forbid_uris=True
        )
        rej_text = target_summary or fallback_summary
        if target_summary is None:
            p_row = conn.execute(
                "SELECT current_summary FROM consensus_projections WHERE subject_key = ? AND lane = ?;",
                (canonical_key, lane),
            ).fetchone()
            if p_row is not None:
                rej_text = str(p_row["current_summary"])
        rejection_id = f"crej_{uuid.uuid4().hex[:12]}"
        conn.execute(
            """
            INSERT INTO consensus_rejections (
                rejection_id, subject_key, lane, target_trace_id, rejected_summary_text,
                rejected_summary_hash, reason, scope, support_signature, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                rejection_id,
                canonical_key,
                lane,
                target_trace_id,
                rej_text,
                normalize_summary_hash(rej_text),
                r_reason,
                r_scope,
                sanitize_consensus_text(
                    support_signature, field_name="support_signature", max_chars=128, allow_empty=True, forbid_uris=True
                ),
                created_iso,
            ),
        )
        return rejection_id

    @staticmethod
    def _validate_decay_hours(decay_hours: float | None) -> float | None:
        if decay_hours is None:
            return None
        if (
            isinstance(decay_hours, bool)
            or not isinstance(decay_hours, (int, float))
            or float(decay_hours) <= 0
            or math.isnan(float(decay_hours))
            or math.isinf(float(decay_hours))
        ):
            raise InvalidRequest("decay_hours must be a finite positive number")
        return float(decay_hours)

    def get_lane_category(self, subject_key: str, lane: str) -> str | None:
        norm_key = normalize_subject_key(subject_key)
        with self._read_conn() as conn:
            canonical_key = self._resolve_canonical_key_locked(conn, norm_key)
            row = conn.execute(
                "SELECT category FROM consensus_projections WHERE subject_key = ? AND lane = ?;",
                (canonical_key, lane),
            ).fetchone()
            return str(row["category"]) if row is not None else None

    @staticmethod
    def _check_bounded_category_conflict_locked(
        conn: sqlite3.Connection, *, canonical_key: str, eff_cat: str, srv_now_ms: int
    ) -> None:
        row = conn.execute(
            "SELECT category, status, expires_at_ms FROM consensus_projections WHERE subject_key = ? AND lane = 'bounded';",
            (canonical_key,),
        ).fetchone()
        if row is None:
            return
        ex_cat = str(row["category"])
        ex_status = str(row["status"])
        ex_exp = row["expires_at_ms"]
        is_live = ex_status in ("observing", "active") and (ex_exp is None or int(ex_exp) > srv_now_ms)
        if is_live and ex_cat != eff_cat:
            raise InvalidRequest(
                f"bounded category conflict on {canonical_key!r}: live projection is {ex_cat!r}, cannot write {eff_cat!r}"
            )

    def record_trace(
        self,
        *,
        subject_key: str,
        lane: str,
        stability_class: str,
        category: str,
        kind: str,
        summary: Any,
        recorded_by_principal_id: str,
        origin_channel: str,
        subject_label: str = "",
        device_id: str = "",
        method_profile: Mapping[str, Any] | None = None,
        scope_constraint: str = "",
        outcome_code: str = "",
        observed_at: str | datetime | None = None,
        effective_from: str | datetime | None = None,
        expected_until: str | datetime | None = None,
        decay_hours: float | None = None,
        target_trace_id: str | None = None,
        idempotency_key: str | None = None,
        rejection_reason: str | None = None,
        rejection_scope: str | None = None,
        rejection_support_signature: str = "",
        trace_id: str | None = None,
        now_ms_override: int | None = None,
    ) -> dict[str, Any]:
        norm_key = normalize_subject_key(subject_key)
        eff_lane, eff_stab, eff_cat = resolve_lane(
            lane=lane, stability_class=stability_class, category=category
        )
        if kind not in VALID_TRACE_KINDS:
            raise InvalidRequest(f"kind must be one of {VALID_TRACE_KINDS}, got {kind!r}")
        if origin_channel not in VALID_ORIGIN_CHANNELS:
            raise InvalidRequest(f"origin_channel must be one of {VALID_ORIGIN_CHANNELS}")

        clean_summary = sanitize_consensus_text(summary, field_name="summary", max_chars=MAX_SUMMARY_CHARS, forbid_uris=True)
        clean_label = sanitize_consensus_text(subject_label, field_name="subject_label", max_chars=MAX_LABEL_CHARS, allow_empty=True, forbid_uris=True)
        clean_device = sanitize_consensus_text(device_id, field_name="device_id", max_chars=MAX_DEVICE_CHARS, allow_empty=True, forbid_uris=True)
        clean_scope = sanitize_consensus_text(scope_constraint, field_name="scope_constraint", max_chars=MAX_SCOPE_CHARS, allow_empty=True, forbid_uris=True)
        clean_code = sanitize_consensus_text(outcome_code, field_name="outcome_code", max_chars=MAX_CODE_CHARS, allow_empty=True, forbid_uris=True)
        mp_json = method_signature(validate_method_profile(method_profile))

        srv_now_ms = int(now_ms_override) if now_ms_override is not None else int(self._clock_fn())
        obs_ms = parse_utc_ms(observed_at, field_name="observed_at")
        obs_ms = srv_now_ms if obs_ms is None else obs_ms
        if obs_ms > srv_now_ms + self.clock_skew_tolerance_ms:
            raise InvalidRequest(f"observed_at exceeds server time by more than {self.clock_skew_tolerance_ms}ms")
        eff_from_ms = parse_utc_ms(effective_from, field_name="effective_from")
        exp_until_ms = parse_utc_ms(expected_until, field_name="expected_until")
        if eff_from_ms is not None and exp_until_ms is not None and exp_until_ms <= eff_from_ms:
            raise InvalidRequest("expected_until must be after effective_from")

        eff_decay = self._validate_decay_hours(decay_hours)
        idem = (
            sanitize_consensus_text(idempotency_key, field_name="idempotency_key", max_chars=128, forbid_uris=True)
            if idempotency_key is not None
            else None
        )
        clean_target_tid = (
            sanitize_consensus_text(target_trace_id, field_name="target_trace_id", max_chars=64, forbid_uris=True)
            if target_trace_id is not None
            else None
        )
        payload_sha = hashlib.sha256(
            json.dumps(
                [norm_key, eff_lane, eff_cat, kind, clean_device, mp_json, clean_scope, clean_summary, clean_code, clean_target_tid],
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()

        with self._write_tx() as conn:
            canonical_key = self._resolve_canonical_key_locked(conn, norm_key)
            all_keys = self._all_keys_for_canonical_locked(conn, canonical_key)

            idem_res = self._check_idempotency_locked(
                conn,
                idem=idem,
                principal_id=recorded_by_principal_id,
                canonical_key=canonical_key,
                lane=eff_lane,
                payload_sha=payload_sha,
            )
            if idem_res is not None:
                return idem_res

            target_summary = self._validate_target_trace_locked(
                conn, target_trace_id=clean_target_tid, canonical_key=canonical_key, lane=eff_lane
            )
            if eff_lane == "bounded":
                self._check_bounded_category_conflict_locked(
                    conn, canonical_key=canonical_key, eff_cat=eff_cat, srv_now_ms=srv_now_ms
                )
            cool_res = self._try_coalesce_cooldown_locked(
                conn,
                all_keys=all_keys,
                canonical_key=canonical_key,
                lane=eff_lane,
                principal_id=recorded_by_principal_id,
                device_id=clean_device,
                mp_json=mp_json,
                kind=kind,
                code=clean_code,
                obs_ms=obs_ms,
                srv_now_ms=srv_now_ms,
                idem=idem,
                payload_sha=payload_sha,
            )
            if cool_res is not None:
                return cool_res

            eff_trace_id = trace_id or f"tr_{uuid.uuid4().hex[:16]}"
            created_iso = ms_to_utc_iso(srv_now_ms)
            conn.execute(
                """
                INSERT INTO public_traces (
                    trace_id, subject_key, subject_label, lane, stability_class, category, kind,
                    recorded_by_principal_id, device_id, method_profile_json, method_sig,
                    scope_constraint, summary, outcome_code,
                    observed_at, observed_at_ms, effective_from, effective_from_ms,
                    expected_until, expected_until_ms, decay_hours, origin_channel,
                    target_trace_id, repeat_count, last_seen_at_ms, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?);
                """,
                (
                    eff_trace_id, norm_key, clean_label, eff_lane, eff_stab, eff_cat, kind,
                    recorded_by_principal_id, clean_device, mp_json, mp_json, clean_scope,
                    clean_summary, clean_code, ms_to_utc_iso(obs_ms), obs_ms,
                    ms_to_utc_iso(eff_from_ms) if eff_from_ms is not None else None, eff_from_ms,
                    ms_to_utc_iso(exp_until_ms) if exp_until_ms is not None else None, exp_until_ms,
                    eff_decay, origin_channel, clean_target_tid, obs_ms, created_iso,
                ),
            )
            if idem is not None:
                conn.execute(
                    "INSERT INTO idempotency_ledger (idempotency_key, principal_id, subject_key, lane, payload_sha256, trace_id, created_at) VALUES (?, ?, ?, ?, ?, ?, ?);",
                    (idem, recorded_by_principal_id, canonical_key, eff_lane, payload_sha, eff_trace_id, created_iso),
                )

            rejection_id = (
                self._insert_rejection_locked(
                    conn,
                    canonical_key=canonical_key,
                    lane=eff_lane,
                    target_trace_id=clean_target_tid,
                    target_summary=target_summary,
                    fallback_summary=clean_summary,
                    reason=rejection_reason,
                    scope=rejection_scope,
                    support_signature=rejection_support_signature,
                    created_iso=created_iso,
                )
                if kind == "retraction"
                else None
            )
            proj = self._rebuild_lane_locked(conn, canonical_key, eff_lane)
            out: dict[str, Any] = {
                "ok": True,
                "pool_id": self.pool_id,
                "trace_id": eff_trace_id,
                "canonical_subject_key": canonical_key,
                "lane": eff_lane,
                "idempotent_hit": False,
                "coalesced": False,
                "projection": proj,
            }
            if rejection_id is not None:
                out["rejection_id"] = rejection_id
            return out

    def add_alias(
        self, *, alias_key: str, canonical_subject_key: str, created_by: str
    ) -> dict[str, Any]:
        norm_alias = normalize_subject_key(alias_key, field_name="alias_key")
        norm_canon = normalize_subject_key(canonical_subject_key, field_name="canonical_subject_key")
        if norm_alias == norm_canon:
            raise ConsensusConflictError("alias_key cannot equal canonical_subject_key")

        with self._write_tx() as conn:
            prev_row = conn.execute(
                "SELECT canonical_subject_key FROM subject_aliases WHERE alias_key = ?;", (norm_alias,)
            ).fetchone()
            old_root = (
                self._resolve_canonical_key_locked(conn, str(prev_row["canonical_subject_key"]))
                if prev_row is not None
                else None
            )

            cur = norm_canon
            visited = {norm_alias}
            while True:
                if cur in visited:
                    raise ConsensusConflictError(f"alias cycle detected: {norm_alias!r} -> {norm_canon!r}")
                visited.add(cur)
                row = conn.execute(
                    "SELECT canonical_subject_key FROM subject_aliases WHERE alias_key = ?;", (cur,)
                ).fetchone()
                if row is None:
                    root_key = cur
                    break
                cur = str(row["canonical_subject_key"])

            now_iso = ms_to_utc_iso(self._clock_fn())
            conn.execute(
                "UPDATE subject_aliases SET canonical_subject_key = ? WHERE canonical_subject_key = ?;",
                (root_key, norm_alias),
            )
            conn.execute(
                """
                INSERT INTO subject_aliases (alias_key, canonical_subject_key, created_by, created_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(alias_key) DO UPDATE SET
                    canonical_subject_key = excluded.canonical_subject_key,
                    created_by = excluded.created_by,
                    created_at = excluded.created_at;
                """,
                (norm_alias, root_key, created_by, now_iso),
            )
            # Migrate rejections & clean ghost projections (NEW-P1-6 fix!)
            conn.execute(
                """
                UPDATE consensus_rejections
                SET subject_key = ?
                WHERE subject_key = ?
                   OR target_trace_id IN (
                       SELECT trace_id FROM public_traces WHERE subject_key = ?
                   );
                """,
                (root_key, norm_alias, norm_alias),
            )
            conn.execute("DELETE FROM consensus_projections WHERE subject_key = ?;", (norm_alias,))
            if old_root is not None and old_root != root_key:
                for ln in VALID_LANES:
                    self._rebuild_lane_locked(conn, old_root, ln)
            rebuilt: dict[str, Any] = {}
            for ln in VALID_LANES:
                p = self._rebuild_lane_locked(conn, root_key, ln)
                if p is not None:
                    rebuilt[ln] = p
            return {
                "ok": True,
                "pool_id": self.pool_id,
                "alias_key": norm_alias,
                "canonical_subject_key": root_key,
                "rebuilt_lanes": sorted(rebuilt.keys()),
                "projections": rebuilt,
            }

    def physical_delete_traces(self, trace_ids: Sequence[str]) -> dict[str, Any]:
        """Privacy-grade physical deletion cascading to dependent retractions & rejections + WAL truncate."""
        ids = {str(t).strip() for t in trace_ids if str(t).strip()}
        if not ids:
            return {"deleted_traces": 0, "rebuilt_subjects": 0, "deleted_projections": 0, "wal_truncated": True}
        deleted_traces = 0
        rebuilt_subjects = 0
        deleted_projections = 0
        with self._write_tx() as conn:
            # Expand to dependent retraction traces targeting any deleted trace (NEW-P0-4 fix!)
            frontier = set(ids)
            while frontier:
                qm_f = ",".join("?" for _ in frontier)
                dep_rows = conn.execute(
                    f"SELECT trace_id FROM public_traces WHERE target_trace_id IN ({qm_f});",
                    sorted(frontier),
                ).fetchall()
                new_deps = {str(r["trace_id"]) for r in dep_rows} - ids
                ids |= new_deps
                frontier = new_deps

            all_del = sorted(ids)
            qm = ",".join("?" for _ in all_del)
            affected_rows = conn.execute(
                f"SELECT DISTINCT subject_key, lane, summary, kind, target_trace_id FROM public_traces WHERE trace_id IN ({qm});",
                all_del,
            ).fetchall()
            del_summary_hashes = sorted({normalize_summary_hash(str(r["summary"])) for r in affected_rows})
            conn.execute(
                f"DELETE FROM consensus_rejections WHERE target_trace_id IN ({qm});", all_del
            )
            for r in affected_rows:
                if str(r["kind"]) != "retraction":
                    continue
                if r["target_trace_id"]:
                    conn.execute(
                        "DELETE FROM consensus_rejections WHERE target_trace_id = ?;",
                        (str(r["target_trace_id"]),),
                    )
                else:
                    canon_r = self._resolve_canonical_key_locked(conn, str(r["subject_key"]))
                    conn.execute(
                        "DELETE FROM consensus_rejections WHERE subject_key = ? AND lane = ? AND target_trace_id IS NULL AND reason = ?;",
                        (canon_r, str(r["lane"]), str(r["summary"])),
                    )
            if del_summary_hashes:
                qmh = ",".join("?" for _ in del_summary_hashes)
                conn.execute(
                    f"DELETE FROM consensus_rejections WHERE target_trace_id IS NULL AND rejected_summary_hash IN ({qmh});",
                    del_summary_hashes,
                )
            conn.execute(
                f"DELETE FROM idempotency_ledger WHERE trace_id IN ({qm});", all_del
            )
            cur = conn.execute(f"DELETE FROM public_traces WHERE trace_id IN ({qm});", all_del)
            deleted_traces = int(cur.rowcount)

            seen_targets: set[tuple[str, str]] = set()
            for r in affected_rows:
                canon = self._resolve_canonical_key_locked(conn, str(r["subject_key"]))
                ln = str(r["lane"])
                if (canon, ln) in seen_targets:
                    continue
                seen_targets.add((canon, ln))
                # If no non-retraction traces remain in this lane, purge lingering blanket retractions & rejections!
                all_keys = self._all_keys_for_canonical_locked(conn, canon)
                qmk = ",".join("?" for _ in all_keys)
                rem_non_ret = conn.execute(
                    f"SELECT COUNT(*) AS c FROM public_traces WHERE subject_key IN ({qmk}) AND lane = ? AND kind != 'retraction';",
                    (*all_keys, ln),
                ).fetchone()
                if rem_non_ret is not None and int(rem_non_ret["c"]) == 0:
                    conn.execute(
                        f"DELETE FROM public_traces WHERE subject_key IN ({qmk}) AND lane = ?;",
                        (*all_keys, ln),
                    )
                    conn.execute(
                        "DELETE FROM consensus_rejections WHERE subject_key = ? AND lane = ?;",
                        (canon, ln),
                    )
                proj = self._rebuild_lane_locked(conn, canon, ln)
                if proj is None:
                    deleted_projections += 1
                else:
                    rebuilt_subjects += 1

        wal_ok = True
        if deleted_traces > 0:
            wal_ok = _checkpoint_truncate(self.db_path, self._lock, synchronous="NORMAL")
        return {
            "deleted_traces": deleted_traces,
            "rebuilt_subjects": rebuilt_subjects,
            "deleted_projections": deleted_projections,
            "wal_truncated": wal_ok,
        }

    def list_rejections(
        self, *, subject_key: str | None = None, lane: str | None = None
    ) -> list[dict[str, Any]]:
        with self._read_conn() as conn:
            if subject_key is not None:
                canon = self._resolve_canonical_key_locked(conn, normalize_subject_key(subject_key))
                if lane is not None:
                    rows = conn.execute(
                        "SELECT * FROM consensus_rejections WHERE subject_key = ? AND lane = ? AND reopened_at IS NULL ORDER BY created_at DESC;",
                        (canon, lane),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT * FROM consensus_rejections WHERE subject_key = ? AND reopened_at IS NULL ORDER BY created_at DESC;",
                        (canon,),
                    ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM consensus_rejections WHERE reopened_at IS NULL ORDER BY created_at DESC;"
                ).fetchall()
        return [dict(r) for r in rows]

    def _project_row_to_view_item(
        self,
        p: Mapping[str, Any],
        *,
        norm_prefixes: Sequence[str],
        prefix_canonical_hits: set[str],
        q_tokens: Sequence[str],
        caller_device_id: str,
        eval_ms: int,
        include_scheduled: bool,
        include_resolved: bool,
        abstract_only: bool,
    ) -> tuple[bool, int, dict[str, Any]] | None:
        sk, ln, st = str(p["subject_key"]), str(p["lane"]), str(p["status"])
        eff_from_ms, exp_ms = p.get("effective_from_ms"), p.get("expires_at_ms")
        is_prefix_hit = any(sk.startswith(pf) for pf in norm_prefixes) or sk in prefix_canonical_hits

        if st in ("retracted", "archived") or (st == "resolved" and not include_resolved):
            return None
        display_status = st
        if st != "resolved":
            if eff_from_ms is not None and int(eff_from_ms) > eval_ms:
                if not include_scheduled:
                    return None
                display_status = "scheduled"
            if exp_ms is not None and int(exp_ms) <= eval_ms:
                return None

        try:
            raw_traces = json.loads(str(p.get("recent_traces_json") or "[]"))
        except json.JSONDecodeError:
            raw_traces = []
        traces_list = raw_traces if isinstance(raw_traces, list) else []

        if st == "observing":
            sc = str(p.get("scope_constraint") or "")
            dev_in_traces = bool(caller_device_id) and any(
                isinstance(tr, Mapping) and str(tr.get("device") or "") == caller_device_id
                for tr in traces_list
            )
            if not (is_prefix_hit or sc == f"observed_on:{caller_device_id}" or dev_in_traces):
                return None

        haystack = f"{sk} {p['subject_label']} {p['current_summary']} {p['scope_constraint']}".lower()
        q_hits = sum(1 for tok in q_tokens if tok in haystack)
        if norm_prefixes and not q_tokens and not is_prefix_hit:
            return None

        summary_out = str(p["current_summary"])
        label_out = str(p["subject_label"])
        scope_out = str(p["scope_constraint"] or "")
        if abstract_only:
            summary_out = scrub_abstract_only_text(summary_out)
            label_out = scrub_abstract_only_text(label_out)
            scope_out = scrub_abstract_only_text(scope_out)
            traces_out: list[dict[str, Any]] = []
        else:
            traces_out = traces_list

        item: dict[str, Any] = {
            "pool_id": self.pool_id,
            "subject_key": sk,
            "subject_label": label_out,
            "lane": ln,
            "category": str(p["category"]),
            "status": display_status,
            "scope_constraint": scope_out,
            "trust_level": str(p["trust_level"]),
            "summary": summary_out,
            "last_confirmed_at": str(p["last_confirmed_at"]),
        }
        for opt_k in ("effective_from", "expected_until", "expires_at"):
            if p.get(opt_k):
                item[opt_k] = str(p[opt_k])
        if ln == "bounded":
            item["trace_count"] = int(p["trace_count"])
            item["distinct_devices"] = int(p["distinct_devices"])
            if traces_out:
                item["traces"] = traces_out
        return (is_prefix_hit, q_hits, item)

    def query_projections(
        self,
        *,
        subject_prefixes: Sequence[str] = (),
        query: str = "",
        caller_device_id: str = "",
        as_of: str | datetime | None = None,
        now_ms_override: int | None = None,
        include_scheduled: bool = False,
        include_resolved: bool = False,
        abstract_only: bool = False,
    ) -> dict[str, Any]:
        as_of_ms = parse_utc_ms(as_of, field_name="as_of")
        eval_ms = (
            as_of_ms
            if as_of_ms is not None
            else (int(now_ms_override) if now_ms_override is not None else int(self._clock_fn()))
        )
        norm_prefixes = [str(p).strip() for p in subject_prefixes if isinstance(p, str) and p.strip()]
        q_tokens = [tok.lower() for tok in re.findall(r"[A-Za-z0-9_.:/-]{2,}|[\u4e00-\u9fff]{2,}", query or "")]

        with self._read_conn() as conn:
            prefix_canonical_hits = (
                {
                    str(ar["canonical_subject_key"])
                    for ar in conn.execute("SELECT alias_key, canonical_subject_key FROM subject_aliases;").fetchall()
                    if any(str(ar["alias_key"]).startswith(pf) for pf in norm_prefixes)
                }
                if norm_prefixes
                else set()
            )
            if as_of_ms is not None:
                grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
                for tr in conn.execute(
                    "SELECT * FROM public_traces WHERE observed_at_ms <= ? ORDER BY seq ASC;", (as_of_ms,)
                ).fetchall():
                    canon = self._resolve_canonical_key_locked(conn, str(tr["subject_key"]))
                    grouped.setdefault((canon, str(tr["lane"])), []).append(dict(tr))
                raw_projs = [
                    p
                    for (ck, ln), grp in grouped.items()
                    if (p := self._compute_lane_projection(ck, ln, grp, eval_now_ms=as_of_ms)) is not None
                ]
            else:
                raw_projs = [dict(r) for r in conn.execute("SELECT * FROM consensus_projections;").fetchall()]

        ranked_items = [
            entry
            for p in raw_projs
            if (
                entry := self._project_row_to_view_item(
                    p,
                    norm_prefixes=norm_prefixes,
                    prefix_canonical_hits=prefix_canonical_hits,
                    q_tokens=q_tokens,
                    caller_device_id=caller_device_id,
                    eval_ms=eval_ms,
                    include_scheduled=include_scheduled,
                    include_resolved=include_resolved,
                    abstract_only=abstract_only,
                )
            )
            is not None
        ]
        return {"pool_id": self.pool_id, "ranked_items": ranked_items}


class ConsensusPurgeLedger:
    """Top-level privileged write-ahead privacy purge links & outbox (`synchronous=FULL`, `0o600`)."""

    DDL_STATEMENTS: tuple[str, ...] = (
        """
        CREATE TABLE IF NOT EXISTS purge_links (
            origin_tenant  TEXT NOT NULL,
            origin_sb_id   TEXT NOT NULL,
            pool_id        TEXT NOT NULL,
            trace_id       TEXT NOT NULL,
            created_at     TEXT NOT NULL,
            PRIMARY KEY (origin_tenant, origin_sb_id, pool_id, trace_id)
        );
        """,
        "CREATE INDEX IF NOT EXISTS idx_pl_origin ON purge_links(origin_tenant, origin_sb_id);",
        "CREATE INDEX IF NOT EXISTS idx_pl_trace ON purge_links(pool_id, trace_id);",
        """
        CREATE TABLE IF NOT EXISTS purge_outbox (
            outbox_id          TEXT PRIMARY KEY,
            origin_tenant      TEXT NOT NULL,
            origin_sb_ids_json TEXT NOT NULL,
            is_whole_tenant    INTEGER NOT NULL DEFAULT 0 CHECK (is_whole_tenant IN (0, 1)),
            created_at         TEXT NOT NULL
        );
        """,
    )

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path).expanduser().resolve()
        self._lock = threading.RLock()
        self._closed = False
        existed = self.path.parent.exists()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not existed:
            set_secure_permissions(self.path.parent, is_dir=True)
        with self._write_tx() as conn:
            for stmt in self.DDL_STATEMENTS:
                conn.execute(stmt)
        set_secure_permissions(self.path, is_dir=False)

    @contextmanager
    def _write_tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            if self._closed:
                raise RuntimeError("ConsensusPurgeLedger is closed")
            conn = _open_consensus_sqlite(self.path, synchronous="FULL")
            try:
                conn.execute("BEGIN IMMEDIATE;")
                yield conn
                if conn.in_transaction:
                    conn.execute("COMMIT;")
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK;")
                raise
            finally:
                conn.close()

    @property
    def has_pending(self) -> bool:
        """Cross-process safe check directly against WAL SQLite (NEW-P1-7 fix!)."""
        with self._lock:
            if self._closed:
                return False
            conn = _open_consensus_sqlite(self.path, synchronous="FULL")
            try:
                return conn.execute("SELECT 1 FROM purge_outbox LIMIT 1;").fetchone() is not None
            finally:
                conn.close()

    def close(self) -> None:
        with self._lock:
            self._closed = True

    def record_link(
        self, *, origin_tenant: str, origin_sb_id: str, pool_id: str, trace_id: str
    ) -> None:
        with self._write_tx() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO purge_links
                    (origin_tenant, origin_sb_id, pool_id, trace_id, created_at)
                VALUES (?, ?, ?, ?, ?);
                """,
                (origin_tenant.strip(), origin_sb_id.strip(), pool_id.strip(), trace_id.strip(), ms_to_utc_iso(now_utc_ms())),
            )

    def delete_link_by_trace(self, *, pool_id: str, trace_id: str) -> None:
        with self._write_tx() as conn:
            conn.execute(
                "DELETE FROM purge_links WHERE pool_id = ? AND trace_id = ?;",
                (pool_id.strip(), trace_id.strip()),
            )

    def enqueue_outbox(
        self, *, origin_tenant: str, origin_sb_ids: Sequence[str] = (), is_whole_tenant: bool = False
    ) -> str | None:
        sb_list = sorted({str(s).strip() for s in origin_sb_ids if str(s).strip()})
        if not is_whole_tenant and not sb_list:
            return None
        outbox_id = f"pob_{uuid.uuid4().hex[:16]}"
        with self._write_tx() as conn:
            conn.execute(
                """
                INSERT INTO purge_outbox (outbox_id, origin_tenant, origin_sb_ids_json, is_whole_tenant, created_at)
                VALUES (?, ?, ?, ?, ?);
                """,
                (outbox_id, origin_tenant.strip(), json.dumps(sb_list, ensure_ascii=False), 1 if is_whole_tenant else 0, ms_to_utc_iso(now_utc_ms())),
            )
        return outbox_id

    def drain_outbox(
        self, delete_traces_fn: Callable[[str, Sequence[str]], dict[str, Any]]
    ) -> dict[str, int]:
        with self._lock:
            if self._closed:
                return {"processed_outbox": 0, "deleted_traces": 0, "deleted_links": 0}
            conn = _open_consensus_sqlite(self.path, synchronous="FULL")
            try:
                pending = [dict(r) for r in conn.execute("SELECT * FROM purge_outbox ORDER BY rowid ASC;").fetchall()]
            finally:
                conn.close()

        if not pending:
            return {"processed_outbox": 0, "deleted_traces": 0, "deleted_links": 0}

        total_deleted_traces = 0
        total_deleted_links = 0
        processed = 0
        for item in pending:
            oid = str(item["outbox_id"])
            tenant = str(item["origin_tenant"])
            whole = bool(item["is_whole_tenant"])
            try:
                sb_ids = json.loads(str(item["origin_sb_ids_json"] or "[]"))
            except json.JSONDecodeError:
                sb_ids = []

            with self._write_tx() as conn:
                if whole:
                    rows = conn.execute(
                        "SELECT origin_tenant, origin_sb_id, pool_id, trace_id FROM purge_links WHERE origin_tenant = ?;",
                        (tenant,),
                    ).fetchall()
                elif sb_ids:
                    qm = ",".join("?" for _ in sb_ids)
                    rows = conn.execute(
                        f"SELECT origin_tenant, origin_sb_id, pool_id, trace_id FROM purge_links WHERE origin_tenant = ? AND origin_sb_id IN ({qm});",
                        (tenant, *sb_ids),
                    ).fetchall()
                else:
                    rows = []
                links = [dict(r) for r in rows]

            by_pool: dict[str, list[str]] = {}
            for lk in links:
                by_pool.setdefault(str(lk["pool_id"]), []).append(str(lk["trace_id"]))

            for pid, tids in by_pool.items():
                res = delete_traces_fn(pid, tids)
                total_deleted_traces += int(res.get("deleted_traces", 0))

            with self._write_tx() as conn:
                for lk in links:
                    cur = conn.execute(
                        "DELETE FROM purge_links WHERE origin_tenant = ? AND origin_sb_id = ? AND pool_id = ? AND trace_id = ?;",
                        (lk["origin_tenant"], lk["origin_sb_id"], lk["pool_id"], lk["trace_id"]),
                    )
                    total_deleted_links += int(cur.rowcount)
                conn.execute("DELETE FROM purge_outbox WHERE outbox_id = ?;", (oid,))
            processed += 1

        _checkpoint_truncate(self.path, self._lock, synchronous="FULL")
        return {
            "processed_outbox": processed,
            "deleted_traces": total_deleted_traces,
            "deleted_links": total_deleted_links,
        }
