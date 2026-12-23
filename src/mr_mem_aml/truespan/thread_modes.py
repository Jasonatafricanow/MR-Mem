"""Mid-Timescale Bright-Side `Thread` Projection & Layered 3-Mode Cognition (`INTROSPECTIVE`/`DAYDREAM`/`DREAM`).

Implements Path B Slice 2 (Puzzle 5) strictly honoring `docs/LCE_FROZEN.md` (§3, §4.1) and
`docs/LCE_DESIGN.md` (§3.4, §4.5, §4.8):
1. `WorkingThread` & `project_active_threads()`: dynamically projects unfinished working lines
   from the bright side (`TerminatorSide.DAY`) of the effective causal graph — NEVER moves SBs
   between containers and separates attention dormancy (`active` vs `dormant`) from factuality.
2. True 3-Mode Cognitive Separation (`CognitiveMode`):
   - `INTROSPECTIVE`: strictly non-factual self-reflection & epistemic hygiene audit (`0` canonical
     writes, `0` writes to `inspiration_materials` or `cognition_baselines`). Persists only to an
     isolated `introspective_reflections` table that NEVER feeds QA `search()` or factual baselines.
   - `DAYDREAM`: short-window active-frontier mode (`cap <= 3`, `recency_window_days <= 14`)
     focused on positive-counterfactual-gain `PREFIX_HAZARD_CHECK` over bright-side active `Thread`s.
   - `DREAM`: deep cross-month consolidation mode (`cap <= 10`) running full `SURFACE2_ANALOGY`,
     `SURFACE3_RECURRENCE_UPGRADE`, `PREFIX_HAZARD_CHECK`, and `CognitionBaseline` compilation.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
from collections import defaultdict, deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from mr_mem.memory.semantic_contracts import EpistemicStatus

from ._utils import parse_epoch, sb_num_sort_key, utc_now_iso
from .engine import TrueSpanStore
from .epistemic_classifier import ensure_store_epistemic_backfilled
from .epistemic_store import SQLiteEpistemicStore, TerminatorSide
from .line_projection import SQLiteLineSpliceStore, build_effective_causal_graph
from .security import redact_pii_text, redact_secrets, scrub_egress_text
from .storage_sqlite import open_wal_sqlite, sqlite_write_tx

INTROSPECTIVE_PREFIX = "[内省反思候选 | 非事实记录]"
DEFAULT_DORMANT_DAYS = 14.0
MAX_INTROSPECTIVE_PER_PASS = 5


class CognitiveMode(StrEnum):
    """True layered cognitive operating modes for slow-path sleep / idle cycles."""

    INTROSPECTIVE = "introspective"
    DAYDREAM = "daydream"
    DREAM = "dream"


VALID_COGNITIVE_MODES: tuple[str, ...] = tuple(m.value for m in CognitiveMode)

VALID_REFLECTION_KINDS: tuple[str, ...] = (
    "UNRESOLVED_CONTRADICTION",
    "STALLED_BRIGHT_THREAD",
    "DEADLINE_EXPIRED_UNCONFIRMED",
    "EPISTEMIC_UNCERTAINTY_CLUSTER",
)


@dataclass(frozen=True, slots=True)
class ModeExecutionPolicy:
    """Explicit behavioral separation between `INTROSPECTIVE`, `DAYDREAM`, and `DREAM`."""

    mode: CognitiveMode
    package_cap: int
    recency_window_days: float
    allows_canonical_or_baseline_write: bool
    allows_inspiration_pool_write: bool
    run_prefix_hazard: bool
    run_cross_domain_analogy: bool
    run_surface3_recurrence: bool
    run_introspective_audit: bool


MODE_POLICIES: dict[CognitiveMode, ModeExecutionPolicy] = {
    CognitiveMode.INTROSPECTIVE: ModeExecutionPolicy(
        mode=CognitiveMode.INTROSPECTIVE,
        package_cap=MAX_INTROSPECTIVE_PER_PASS,
        recency_window_days=30.0,
        allows_canonical_or_baseline_write=False,
        allows_inspiration_pool_write=False,
        run_prefix_hazard=False,
        run_cross_domain_analogy=False,
        run_surface3_recurrence=False,
        run_introspective_audit=True,
    ),
    CognitiveMode.DAYDREAM: ModeExecutionPolicy(
        mode=CognitiveMode.DAYDREAM,
        package_cap=3,
        recency_window_days=14.0,
        allows_canonical_or_baseline_write=False,
        allows_inspiration_pool_write=True,
        run_prefix_hazard=True,
        run_cross_domain_analogy=False,
        run_surface3_recurrence=False,
        run_introspective_audit=False,
    ),
    CognitiveMode.DREAM: ModeExecutionPolicy(
        mode=CognitiveMode.DREAM,
        package_cap=10,
        recency_window_days=21.0,
        allows_canonical_or_baseline_write=True,
        allows_inspiration_pool_write=True,
        run_prefix_hazard=True,
        run_cross_domain_analogy=True,
        run_surface3_recurrence=True,
        run_introspective_audit=False,
    ),
}


def resolve_cognitive_mode(raw: str | CognitiveMode | None) -> CognitiveMode:
    if isinstance(raw, CognitiveMode):
        return raw
    norm = str(raw or "dream").strip().lower()
    try:
        return CognitiveMode(norm)
    except ValueError as exc:
        raise ValueError(
            f"Unsupported cognitive mode {raw!r}; expected one of {VALID_COGNITIVE_MODES}"
        ) from exc


@dataclass(frozen=True, slots=True)
class WorkingThread:
    """Dynamic bright-side (`DAY`) working line projection (memory-side ONLY, never a container)."""

    thread_id: str
    open_sb_ids: tuple[str, ...]
    frontier_sb_ids: tuple[str, ...]
    anchor_past_sb_ids: tuple[str, ...]
    session_ids: tuple[str, ...]
    earliest_deadline_iso: str | None
    last_activity_at: str
    age_days: float
    attention_state: str  # "active" | "dormant" (`LCE_DESIGN.md` §3.4: attention != factuality)
    epistemic_mix: Mapping[str, int]
    has_live_contradiction: bool
    summary: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "thread_id": self.thread_id,
            "open_sb_ids": list(self.open_sb_ids),
            "frontier_sb_ids": list(self.frontier_sb_ids),
            "anchor_past_sb_ids": list(self.anchor_past_sb_ids),
            "session_ids": list(self.session_ids),
            "earliest_deadline_iso": self.earliest_deadline_iso,
            "last_activity_at": self.last_activity_at,
            "age_days": self.age_days,
            "attention_state": self.attention_state,
            "epistemic_mix": dict(self.epistemic_mix),
            "has_live_contradiction": self.has_live_contradiction,
            "summary": self.summary,
        }


@dataclass(frozen=True, slots=True)
class ThreadProjectionReport:
    """Snapshot of active bright-side `WorkingThread`s and recently settled lines at `(now, as_of)`."""

    now: str
    as_of: str | None
    active_threads: tuple[WorkingThread, ...]
    dormant_threads: tuple[WorkingThread, ...]
    settled_sb_ids: tuple[str, ...]
    expired_unconfirmed_sb_ids: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "now": self.now,
            "as_of": self.as_of,
            "active_count": len(self.active_threads),
            "dormant_count": len(self.dormant_threads),
            "settled_count": len(self.settled_sb_ids),
            "expired_unconfirmed_count": len(self.expired_unconfirmed_sb_ids),
            "active_threads": [t.to_dict() for t in self.active_threads],
            "dormant_threads": [t.to_dict() for t in self.dormant_threads],
            "settled_sb_ids": list(self.settled_sb_ids),
            "expired_unconfirmed_sb_ids": list(self.expired_unconfirmed_sb_ids),
        }


@dataclass(frozen=True, slots=True)
class IntrospectiveReflection:
    """Strictly non-factual self-reflection candidate (isolated from QA & factual baselines)."""

    reflection_id: str
    kind: str
    fingerprint: str
    content: str
    support_sb_ids: tuple[str, ...]
    thread_id: str = ""
    created_at: str = ""
    status: str = "OPEN"  # "OPEN" | "ACKNOWLEDGED" | "DISMISSED"

    def to_dict(self) -> dict[str, Any]:
        return {
            "reflection_id": self.reflection_id,
            "kind": self.kind,
            "fingerprint": self.fingerprint,
            "content": self.content,
            "support_sb_ids": list(self.support_sb_ids),
            "thread_id": self.thread_id,
            "created_at": self.created_at,
            "status": self.status,
        }


_HEADER_STRIP_RE = re.compile(
    r"\[(?:常驻规则|事件记录|状态更新|证伪纠偏)[^\]\n]{0,80}\]\s*|(?:用户|助手|系统)\s*[:：]\s*"
)


def _strip_sb_header(text: str, *, limit: int = 72) -> str:
    clean = " ".join(_HEADER_STRIP_RE.sub("", text or "").split())
    return clean if len(clean) <= limit else (clean[: limit - 1].rstrip(" ,;，；、") + "…")


def _clean_reflection_content(text: str, *, max_chars: int = 240) -> str:
    clean = " ".join(redact_pii_text(redact_secrets(text or "")).split())
    if clean.startswith(INTROSPECTIVE_PREFIX):
        clean = clean[len(INTROSPECTIVE_PREFIX) :].strip()
    budget = max(24, max_chars - len(INTROSPECTIVE_PREFIX) - 1)
    if len(clean) > budget:
        clean = clean[: budget - 1].rstrip(" ,;，；、") + "…"
    return f"{INTROSPECTIVE_PREFIX} {clean}"


def _epoch_any(ts: str | datetime | None) -> float | None:
    if ts is None:
        return None
    if isinstance(ts, datetime):
        return ts.timestamp()
    return parse_epoch(ts)


# ---------------------------------------------------------------------------
# Dynamic Bright-Side `Thread` Projection (`LCE_FROZEN.md` §3 & `LCE_DESIGN.md` §3.4/§4.5)
# ---------------------------------------------------------------------------


def _build_thread_from_component(
    comp: list[str],
    store: TrueSpanStore,
    graph: Any,
    verdicts: Mapping[str, Any],
    records: Mapping[str, Any],
    *,
    now_ep: float | None,
    dormant_after_days: float,
) -> WorkingThread:
    comp_set = set(comp)
    comp_sorted = sorted(
        comp,
        key=lambda g: (parse_epoch(store.block_by_id[g].timestamp) or 0.0, sb_num_sort_key(g)),
    )
    frontier = tuple(
        g for g in comp_sorted if not any(c in comp_set for c in graph.children.get(g, ()))
    ) or (comp_sorted[-1],)

    # Collect immediate dark-side `PAST` causal anchors (<= 2 hops upstream) for context
    anchors: list[str] = []
    q: deque[tuple[str, int]] = deque((g, 0) for g in comp_sorted)
    seen_up = set(comp_set)
    while q:
        cur, d = q.popleft()
        if d >= 2:
            continue
        for p in graph.parents.get(cur, ()):
            if p in seen_up:
                continue
            seen_up.add(p)
            pv = verdicts.get(p)
            if pv is not None and pv.side is TerminatorSide.PAST and not pv.retracted_by_correction:
                anchors.append(p)
            q.append((p, d + 1))

    sessions = tuple(
        dict.fromkeys(
            store.block_by_id[g].session_id
            for g in comp_sorted
            if store.block_by_id[g].session_id
        )
    )
    deadlines = [
        records[g].stated_deadline_iso
        for g in comp_sorted
        if g in records and records[g].stated_deadline_iso
    ]
    earliest_dl = min(deadlines, key=lambda d: parse_epoch(d) or float("inf")) if deadlines else None

    ts_list = [store.block_by_id[g].timestamp for g in comp_sorted if store.block_by_id[g].timestamp]
    last_ts = max(ts_list, key=lambda t: parse_epoch(t) or 0.0) if ts_list else ""
    last_ep = parse_epoch(last_ts)
    age_days = (
        round(max(0.0, (now_ep - last_ep) / 86400.0), 2)
        if (now_ep is not None and last_ep is not None)
        else 0.0
    )

    imminent_dl = False
    if earliest_dl and now_ep is not None:
        dl_ep = parse_epoch(earliest_dl)
        if dl_ep is not None and 0.0 <= (dl_ep - now_ep) <= 7.0 * 86400.0:
            imminent_dl = True

    attention = "active" if (age_days <= float(dormant_after_days) or imminent_dl) else "dormant"
    ep_mix: dict[str, int] = defaultdict(int)
    has_contra = False
    for g in comp_sorted:
        ep_mix[verdicts[g].epistemic_status.value] += 1
        blk = store.block_by_id[g]
        if any(c in graph.visible_ids for c in (*blk.contradicts, *blk.contradicted_by)):
            has_contra = True

    tid = "thr_" + hashlib.sha256(",".join(comp_sorted).encode("utf-8")).hexdigest()[:16]
    summary = _strip_sb_header(store.block_by_id[frontier[-1]].text, limit=120)
    return WorkingThread(
        thread_id=tid,
        open_sb_ids=tuple(comp_sorted),
        frontier_sb_ids=frontier,
        anchor_past_sb_ids=tuple(sorted(set(anchors), key=sb_num_sort_key)),
        session_ids=sessions,
        earliest_deadline_iso=earliest_dl,
        last_activity_at=last_ts,
        age_days=age_days,
        attention_state=attention,
        epistemic_mix=dict(ep_mix),
        has_live_contradiction=has_contra,
        summary=summary,
    )


def project_active_threads(
    store: TrueSpanStore,
    epistemic_store: SQLiteEpistemicStore,
    *,
    splice_store: SQLiteLineSpliceStore | None = None,
    now: str | datetime | None = None,
    as_of: str | None = None,
    tz_minutes: int = 0,
    dormant_after_days: float = DEFAULT_DORMANT_DAYS,
    allowed_sb_ids: AbstractSet[str] | None = None,
) -> ThreadProjectionReport:
    """Dynamically project bright-side (`DAY`) unfinished `WorkingThread`s without moving SBs."""
    eff_now = (now.isoformat() if isinstance(now, datetime) else str(now)) if now is not None else (as_of or utc_now_iso())
    now_ep = _epoch_any(eff_now)
    ensure_store_epistemic_backfilled(store, epistemic_store)

    graph = build_effective_causal_graph(
        store, splice_store, epistemic_store, as_of=as_of, allowed_sb_ids=allowed_sb_ids
    )
    records = epistemic_store.load_all_epistemic(as_of=as_of)
    verdicts: dict[str, Any] = {}
    bright_ids: set[str] = set()
    settled_ids: list[str] = []
    expired_unconfirmed: list[str] = []

    for gid in sorted(graph.visible_ids, key=sb_num_sort_key):
        v = epistemic_store.evaluate_sb(
            gid, now=eff_now, as_of=as_of, tz_minutes=tz_minutes, store=store
        )
        if v is None:
            continue
        verdicts[gid] = v
        if v.settled_by_ids:
            settled_ids.append(gid)
        if v.reason.startswith("deadline_passed_unconfirmed:"):
            expired_unconfirmed.append(gid)
        if v.eligible_as_open_target:
            bright_ids.add(gid)

    # Group connected bright-side SBs along undirected effective causal edges
    undir: dict[str, set[str]] = defaultdict(set)
    for p_id, c_id in graph.edge_kinds:
        if p_id in bright_ids and c_id in bright_ids:
            undir[p_id].add(c_id)
            undir[c_id].add(p_id)

    visited: set[str] = set()
    active_threads: list[WorkingThread] = []
    dormant_threads: list[WorkingThread] = []
    for gid in sorted(bright_ids, key=sb_num_sort_key):
        if gid in visited:
            continue
        comp: list[str] = []
        q = deque([gid])
        visited.add(gid)
        while q:
            cur = q.popleft()
            comp.append(cur)
            for nb in undir.get(cur, ()):
                if nb not in visited:
                    visited.add(nb)
                    q.append(nb)
        thr = _build_thread_from_component(
            comp,
            store,
            graph,
            verdicts,
            records,
            now_ep=now_ep,
            dormant_after_days=dormant_after_days,
        )
        if thr.attention_state == "active":
            active_threads.append(thr)
        else:
            dormant_threads.append(thr)

    active_threads.sort(key=lambda t: (t.age_days, t.thread_id))
    dormant_threads.sort(key=lambda t: (t.age_days, t.thread_id))
    return ThreadProjectionReport(
        now=eff_now,
        as_of=as_of,
        active_threads=tuple(active_threads),
        dormant_threads=tuple(dormant_threads),
        settled_sb_ids=tuple(settled_ids),
        expired_unconfirmed_sb_ids=tuple(expired_unconfirmed),
    )


# ---------------------------------------------------------------------------
# Isolated Non-Factual Introspection Store & `INTROSPECTIVE` Mode Engine
# ---------------------------------------------------------------------------


class SQLiteIntrospectionStore:
    """Isolated WAL SQLite store for non-factual `INTROSPECTIVE` reflections (0 canonical writes)."""

    DDL_STATEMENTS: tuple[str, ...] = (
        """
        CREATE TABLE IF NOT EXISTS introspective_reflections (
            reflection_id       TEXT PRIMARY KEY,
            kind                TEXT NOT NULL CHECK (kind IN (
                                    'UNRESOLVED_CONTRADICTION',
                                    'STALLED_BRIGHT_THREAD',
                                    'DEADLINE_EXPIRED_UNCONFIRMED',
                                    'EPISTEMIC_UNCERTAINTY_CLUSTER'
                                )),
            fingerprint         TEXT NOT NULL UNIQUE,
            content             TEXT NOT NULL,
            support_sb_ids_json TEXT NOT NULL DEFAULT '[]',
            thread_id           TEXT NOT NULL DEFAULT '',
            created_at          TEXT NOT NULL,
            status              TEXT NOT NULL DEFAULT 'OPEN'
                                CHECK (status IN ('OPEN', 'ACKNOWLEDGED', 'DISMISSED'))
        );
        """,
        "CREATE INDEX IF NOT EXISTS idx_intro_status_time ON introspective_reflections(status, created_at DESC);",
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
    def _row_to_item(row: sqlite3.Row) -> IntrospectiveReflection:
        try:
            sbs = tuple(str(x) for x in json.loads(str(row["support_sb_ids_json"] or "[]")))
        except json.JSONDecodeError:
            sbs = ()
        return IntrospectiveReflection(
            reflection_id=str(row["reflection_id"]),
            kind=str(row["kind"]),
            fingerprint=str(row["fingerprint"]),
            content=str(row["content"]),
            support_sb_ids=sbs,
            thread_id=str(row["thread_id"] or ""),
            created_at=str(row["created_at"] or ""),
            status=str(row["status"] or "OPEN"),
        )

    def insert_if_new(self, item: IntrospectiveReflection) -> bool:
        with self._tx() as conn:
            cur = conn.execute(
                "INSERT OR IGNORE INTO introspective_reflections("
                "reflection_id, kind, fingerprint, content, support_sb_ids_json, "
                "thread_id, created_at, status"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?);",
                (
                    item.reflection_id,
                    item.kind,
                    item.fingerprint,
                    item.content,
                    json.dumps(list(item.support_sb_ids), ensure_ascii=False, separators=(",", ":")),
                    item.thread_id,
                    item.created_at,
                    item.status,
                ),
            )
            return cur.rowcount > 0

    def list_reflections(
        self,
        *,
        statuses: Sequence[str] = ("OPEN",),
        allowed_sb_ids: AbstractSet[str] | None = None,
    ) -> list[IntrospectiveReflection]:
        conn = self._connect()
        try:
            qm = ",".join("?" for _ in statuses)
            rows = conn.execute(
                f"SELECT * FROM introspective_reflections WHERE status IN ({qm}) "
                "ORDER BY created_at DESC, reflection_id ASC;",
                list(statuses),
            ).fetchall()
        finally:
            conn.close()
        items = [self._row_to_item(r) for r in rows]
        if allowed_sb_ids is not None:
            items = [
                it
                for it in items
                if it.support_sb_ids and all(g in allowed_sb_ids for g in it.support_sb_ids)
            ]
        return items

    def set_status(self, reflection_id: str, status: str) -> bool:
        norm = str(status or "").strip().upper()
        if norm not in ("OPEN", "ACKNOWLEDGED", "DISMISSED"):
            raise ValueError(f"Unsupported reflection status: {status!r}")
        with self._tx() as conn:
            cur = conn.execute(
                "UPDATE introspective_reflections SET status = ? WHERE reflection_id = ?;",
                (norm, reflection_id),
            )
            return cur.rowcount > 0


def _is_superseded_or_retracted(
    gid: str, store: TrueSpanStore, graph: Any, epistemic_store: SQLiteEpistemicStore, *, as_of: str | None
) -> bool:
    blk = store.block_by_id[gid]
    return any(u in graph.visible_ids for u in blk.updated_by) or epistemic_store.is_retracted_by_correction(
        gid, as_of=as_of, store=store
    )[0]


def _collect_introspective_candidates(
    store: TrueSpanStore, epistemic_store: SQLiteEpistemicStore, thread_report: ThreadProjectionReport,
    *, splice_store: SQLiteLineSpliceStore | None = None, as_of: str | None,
    allowed_sb_ids: AbstractSet[str] | None,
) -> list[tuple[str, tuple[str, ...], str, str]]:
    """Collect `(kind, support_sb_ids, thread_id, draft_text)` reflection candidates (0 LLM)."""
    candidates: list[tuple[str, tuple[str, ...], str, str]] = []
    graph = build_effective_causal_graph(
        store, splice_store, epistemic_store, as_of=as_of, allowed_sb_ids=allowed_sb_ids
    )

    # 1. Dual-live unresolved contradictions (skip superseded or retracted sides)
    seen_conf: set[tuple[str, str]] = set()
    for gid in sorted(graph.visible_ids, key=sb_num_sort_key):
        if _is_superseded_or_retracted(gid, store, graph, epistemic_store, as_of=as_of):
            continue
        blk = store.block_by_id[gid]
        for other in blk.contradicts:
            if other not in graph.visible_ids or other == gid or _is_superseded_or_retracted(other, store, graph, epistemic_store, as_of=as_of):
                continue
            pair = (min(gid, other), max(gid, other))
            if pair in seen_conf:
                continue
            seen_conf.add(pair)
            a_txt = _strip_sb_header(store.block_by_id[pair[0]].text, limit=60)
            b_txt = _strip_sb_header(store.block_by_id[pair[1]].text, limit=60)
            candidates.append(
                (
                    "UNRESOLVED_CONTRADICTION",
                    pair,
                    "",
                    f"存在尚未澄清的冲突陈述（「{a_txt}」与「{b_txt}」），后续交互可确认哪一结论仍有效。",
                )
            )

    # 2. Stalled dormant bright-side Threads
    for thr in thread_report.dormant_threads:
        candidates.append((
            "STALLED_BRIGHT_THREAD", thr.open_sb_ids, thr.thread_id,
            f"有一条敞口事项已静置超过 {int(thr.age_days)} 天尚未收口（「{thr.summary[:72]}」），可自检是否仍需推进或关闭。",
        ))

    # 3. Plans whose stated deadline passed without any confirmation / outcome
    for gid in thread_report.expired_unconfirmed_sb_ids:
        exp_blk = store.block_by_id.get(gid)
        if exp_blk is None:
            continue
        candidates.append((
            "DEADLINE_EXPIRED_UNCONFIRMED", (gid,), "",
            f"有一项带时限的计划已过约定时间但尚未记录实际结果（「{_strip_sb_header(exp_blk.text, limit=72)}」），仅可记为曾有意向、不可当作已执行事实。",
        ))

    # 4. Recurring UNCERTAIN / HYPOTHETICAL cluster across >= 2 distinct sessions
    unc_sbs: list[str] = []
    unc_sessions: set[str] = set()
    for gid in sorted(graph.visible_ids, key=sb_num_sort_key):
        rec = epistemic_store.get_epistemic(gid)
        if rec is None or rec.epistemic_status not in (
            EpistemicStatus.UNCERTAIN,
            EpistemicStatus.HYPOTHETICAL,
        ):
            continue
        v = epistemic_store.evaluate_sb(gid, now=thread_report.now, as_of=as_of, store=store)
        if v is None or v.retracted_by_correction or v.confirmed_happened:
            continue
        unc_sbs.append(gid)
        if store.block_by_id[gid].session_id:
            unc_sessions.add(store.block_by_id[gid].session_id)
    if len(unc_sbs) >= 2 and len(unc_sessions) >= 2:
        sample = _strip_sb_header(store.block_by_id[unc_sbs[-1]].text, limit=68)
        candidates.append(
            (
                "EPISTEMIC_UNCERTAINTY_CLUSTER",
                tuple(unc_sbs[-4:]),
                "",
                f"跨多会话累计出现 {len(unc_sbs)} 条待验证假设/存疑记录（近期如「{sample}」），建议核实前避免外推为既定结论。",
            )
        )
    return candidates


def _interleave_by_kind(
    cands: Sequence[tuple[str, tuple[str, ...], str, str]],
) -> list[tuple[str, tuple[str, ...], str, str]]:
    """Round-robin across reflection kinds so no single trigger starves the introspective budget."""
    buckets: dict[str, list[tuple[str, tuple[str, ...], str, str]]] = defaultdict(list)
    for item in cands:
        buckets[item[0]].append(item)
    out: list[tuple[str, tuple[str, ...], str, str]] = []
    idx_by_k = {k: 0 for k in VALID_REFLECTION_KINDS}
    while True:
        progressed = False
        for k in VALID_REFLECTION_KINDS:
            lst = buckets.get(k)
            if lst and idx_by_k[k] < len(lst):
                out.append(lst[idx_by_k[k]])
                idx_by_k[k] += 1
                progressed = True
        if not progressed:
            break
    return out


def run_introspective_reflection(
    store: TrueSpanStore,
    epistemic_store: SQLiteEpistemicStore,
    introspection_store: SQLiteIntrospectionStore,
    *,
    splice_store: SQLiteLineSpliceStore | None = None,
    llm_fn: Callable[[str], str] | None = None,
    now: str | datetime | None = None,
    as_of: str | None = None,
    dormant_after_days: float = DEFAULT_DORMANT_DAYS,
    max_reflections: int = MAX_INTROSPECTIVE_PER_PASS,
    allowed_sb_ids: AbstractSet[str] | None = None,
) -> dict[str, Any]:
    """Run strictly non-factual `INTROSPECTIVE` self-audit (0 canonical/baseline/inspiration writes)."""
    eff_now = (now.isoformat() if isinstance(now, datetime) else str(now)) if now is not None else (as_of or utc_now_iso())
    cap = max(0, min(int(max_reflections), MAX_INTROSPECTIVE_PER_PASS))
    should_persist = as_of is None
    thread_report = project_active_threads(
        store, epistemic_store, splice_store=splice_store, now=eff_now, as_of=as_of,
        dormant_after_days=dormant_after_days, allowed_sb_ids=allowed_sb_ids,
    )
    raw_cands = _interleave_by_kind(
        _collect_introspective_candidates(
            store, epistemic_store, thread_report, splice_store=splice_store,
            as_of=as_of, allowed_sb_ids=allowed_sb_ids,
        )
    )

    created: list[IntrospectiveReflection] = []
    for kind, sup_ids, thr_id, draft_txt in raw_cands:
        if len(created) >= cap:
            break
        norm_sup = tuple(sorted(set(sup_ids), key=sb_num_sort_key))
        fp = "rfp_" + hashlib.sha256(f"{kind}|{','.join(norm_sup)}".encode()).hexdigest()[:24]
        body_txt = draft_txt
        if llm_fn is not None:
            prompt = scrub_egress_text(
                f"将以下记忆内省观察改写为一句话克制的非事实自我反思（禁止输出内部编号）：\n{draft_txt}",
                trust_zone="cloud", redact_credentials=True, redact_pii=True,
            )
            try:
                out = str(llm_fn(prompt) or "").strip()
                if out:
                    body_txt = out
            except Exception:  # noqa: BLE001 — fail-soft to deterministic reflection draft
                body_txt = draft_txt
        item = IntrospectiveReflection(
            reflection_id="refl_" + hashlib.sha256(f"{fp}|{eff_now}".encode()).hexdigest()[:16],
            kind=kind,
            fingerprint=fp,
            content=_clean_reflection_content(body_txt),
            support_sb_ids=norm_sup,
            thread_id=thr_id,
            created_at=eff_now,
            status="OPEN",
        )
        if not should_persist or introspection_store.insert_if_new(item):
            created.append(item)

    open_total = (
        len(introspection_store.list_reflections(statuses=("OPEN",), allowed_sb_ids=allowed_sb_ids))
        if should_persist
        else len(created)
    )
    return {
        "mode": CognitiveMode.INTROSPECTIVE.value,
        "non_factual_only": True,
        "canonical_writes": 0,
        "inspiration_pool_writes": 0,
        "baseline_writes": 0,
        "created_count": len(created),
        "open_reflections_total": open_total,
        "created_reflections": [r.to_dict() for r in created],
        "threads_summary": {
            "active": len(thread_report.active_threads),
            "dormant": len(thread_report.dormant_threads),
            "settled": len(thread_report.settled_sb_ids),
            "expired_unconfirmed": len(thread_report.expired_unconfirmed_sb_ids),
        },
    }


def execute_service_active_threads(
    service: Any, payload: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Service adapter for memory-side active/dormant `Thread` projection."""
    from .security import extract_explicit_user_id

    req = payload if isinstance(payload, Mapping) else {}
    explicit_uid = extract_explicit_user_id(req)
    raw_scope = req.get("scope")
    req_scope = str(raw_scope).strip() if isinstance(raw_scope, str) and raw_scope.strip() else None
    as_of_raw = req.get("as_of")
    as_of = str(as_of_raw).strip() if isinstance(as_of_raw, str) and as_of_raw.strip() else None
    now_raw = req.get("now")
    eff_now = str(now_raw).strip() if isinstance(now_raw, str) and now_raw.strip() else None
    tz_minutes = int(req.get("tz_minutes", 0) or 0)
    dormant_days = float(req.get("dormant_after_days", DEFAULT_DORMANT_DAYS))

    with service._state_lock:
        _, _, allowed_sb_ids = service._resolve_tenant_scope_filter_locked(
            explicit_user_id=explicit_uid, scope=req_scope
        )
        rep = project_active_threads(
            service.runtime.store,
            service.get_epistemic_store(),
            splice_store=service.get_line_splice_store(),
            now=eff_now,
            as_of=as_of,
            tz_minutes=tz_minutes,
            dormant_after_days=dormant_days,
            allowed_sb_ids=allowed_sb_ids,
        )
    return {"ok": True, **rep.to_dict()}


def execute_service_introspection(
    service: Any,
    *,
    as_of: str | None = None,
    now: Any = None,
    explicit_user_id: str | None = None,
    scope: str | None = None,
    dormant_after_days: float = DEFAULT_DORMANT_DAYS,
    max_reflections: int = MAX_INTROSPECTIVE_PER_PASS,
) -> dict[str, Any]:
    """Service adapter executing strictly isolated `INTROSPECTIVE` sleep cycle."""
    with service._state_lock:
        _, _, allowed_sb_ids = service._resolve_tenant_scope_filter_locked(
            explicit_user_id=explicit_user_id, scope=scope
        )
        from .service_guards import snapshot_truespan_store

        ep_store, splice_store = service.get_epistemic_store(), service.get_line_splice_store()
        ensure_store_epistemic_backfilled(service.runtime.store, ep_store)
        store_snap = snapshot_truespan_store(service.runtime.store)
        intro_store = getattr(service, "_introspection_store", None)
        if intro_store is None:
            intro_store = SQLiteIntrospectionStore(service.sqlite_path)
            service._introspection_store = intro_store
    return run_introspective_reflection(
        store_snap,
        ep_store,
        intro_store,
        splice_store=splice_store,
        llm_fn=None,
        now=now,
        as_of=as_of,
        dormant_after_days=dormant_after_days,
        max_reflections=max_reflections,
        allowed_sb_ids=allowed_sb_ids,
    )


__all__ = [
    "CognitiveMode",
    "DEFAULT_DORMANT_DAYS",
    "INTROSPECTIVE_PREFIX",
    "IntrospectiveReflection",
    "MAX_INTROSPECTIVE_PER_PASS",
    "MODE_POLICIES",
    "ModeExecutionPolicy",
    "SQLiteIntrospectionStore",
    "ThreadProjectionReport",
    "VALID_COGNITIVE_MODES",
    "VALID_REFLECTION_KINDS",
    "WorkingThread",
    "execute_service_active_threads",
    "execute_service_introspection",
    "project_active_threads",
    "resolve_cognitive_mode",
    "run_introspective_reflection",
]
