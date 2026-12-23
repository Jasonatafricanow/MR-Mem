"""Proactive Inspiration Trigger Contract, Derivation-Level Negative Ledger & Pre-Turn Piggyback.

1. Narrow downstream contract `InspirationMaterial(material_id, content)`.
2. Four zero-LLM hard admission gates (`H1` live support, `H2` tension, `H3` cross-session, `H4` dedup/rejection).
3. Narrow LCE derivation rejection `(scope, content_hash, support_signature)` auto-reopening on new evidence.
4. Honest `Semantic UNKNOWN` interpreter stopping boundary without poisoning negative ledgers.
"""

from __future__ import annotations

import hashlib
import math
import re
import threading
from collections import defaultdict, deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

import numpy as np

from mr_mem_aml.truespan._utils import (
    extract_json_array as _extract_json_array,
)
from mr_mem_aml.truespan._utils import (
    parse_epoch as _parse_epoch,
)
from mr_mem_aml.truespan.engine import (
    StoredSB,
    TrueSpanReadout,
    TrueSpanStore,
    compute_whitened_null_z,
    tokenize_mixed,
)
from mr_mem_aml.truespan.inspiration_store import (  # noqa: F401
    DerivedProposalRejection,
    InspirationMaterial,
    InspirationRecord,
    RejectedInspiration,
    SQLiteInspirationStore,
    _is_sb_live_canonical,
    _iso_utc,
    _sb_numeric_key,
    _utc_now,
    compute_proposal_content_hash,
    compute_support_signature,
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
    _adaptive_disp_scale,
    compute_pair_sha256,
    has_degenerate_structure_card,
    is_degenerate_structure_slot,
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
def _normalize_center_rows(vecs: np.ndarray, *, shrink_alpha: float = 1.0) -> np.ndarray:
    arr = np.asarray(vecs, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return arr
    if shrink_alpha > 0.0 and arr.shape[0] >= 3:
        mean_v = np.mean(arr, axis=0, keepdims=True).astype(np.float32)
        arr = arr - float(shrink_alpha) * mean_v
    norms = np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-8)
    return (arr / norms).astype(np.float32)


# ---------------------------------------------------------------------------
# Public Narrow Contract & Internal Record Dataclasses
# ---------------------------------------------------------------------------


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


def _record_sb_edges(
    gid: str,
    updates: Sequence[str],
    after: Sequence[str],
    valid_ids: Mapping[str, Any],
    upd_preds: dict[str, set[str]],
    after_preds: dict[str, set[str]],
    after_succs: dict[str, set[str]],
) -> None:
    for p in updates:
        if p and p != gid and p in valid_ids:
            upd_preds[gid].add(p)
    for p in after:
        if p and p != gid and p in valid_ids:
            after_preds[gid].add(p)
            after_succs[p].add(gid)


def _finalize_linear_preds(
    ord_map: dict[str, int],
    upd_preds: dict[str, set[str]],
    after_preds: dict[str, set[str]],
    after_succs: dict[str, set[str]],
) -> tuple[dict[str, set[str]], dict[str, int]]:
    """Keep all ``updates`` edges plus strictly linear (deg-1) ``after`` edges to prevent percolation."""
    preds: dict[str, set[str]] = defaultdict(set)
    for gid in ord_map:
        preds[gid].update(upd_preds.get(gid, ()))
        ap_set = after_preds.get(gid)
        if ap_set and len(ap_set) == 1:
            ap = next(iter(ap_set))
            if len(after_succs.get(ap, ())) == 1:
                preds[gid].add(ap)
    return preds, ord_map


def _build_predecessor_graph(
    repository: TrueSpanStore | SQLiteTrueSpanRepository | Mapping[str, StoredSB],
) -> tuple[dict[str, set[str]], dict[str, int]]:
    """Return ``(predecessors_by_sb, order_by_sb)`` over ``updates`` and unbranched ``after`` chains."""
    ord_map: dict[str, int] = {}
    upd_preds: dict[str, set[str]] = defaultdict(set)
    after_preds: dict[str, set[str]] = defaultdict(set)
    after_succs: dict[str, set[str]] = defaultdict(set)

    if isinstance(repository, TrueSpanStore):
        for idx, blk in enumerate(repository.blocks):
            ord_map[blk.global_id] = idx
            _record_sb_edges(blk.global_id, blk.updates, blk.after, repository.block_by_id, upd_preds, after_preds, after_succs)
        return _finalize_linear_preds(ord_map, upd_preds, after_preds, after_succs)

    if isinstance(repository, SQLiteTrueSpanRepository):
        conn = repository._connect()
        try:
            for r in conn.execute("SELECT global_id, sb_ord FROM semantic_blocks;").fetchall():
                ord_map[str(r["global_id"])] = int(r["sb_ord"])
            for r in conn.execute(
                "SELECT src_id, dst_id, edge_kind FROM governance_edges WHERE edge_kind IN ('after', 'updates');"
            ).fetchall():
                src, dst, kind = str(r["src_id"]), str(r["dst_id"]), str(r["edge_kind"])
                if src and dst and src != dst:
                    if kind == "updates":
                        upd_preds[src].add(dst)
                    else:
                        after_preds[src].add(dst)
                        after_succs[dst].add(src)
        finally:
            conn.close()
        return _finalize_linear_preds(ord_map, upd_preds, after_preds, after_succs)

    if isinstance(repository, Mapping):
        for idx, (gid, blk) in enumerate(repository.items()):
            ord_map[gid] = idx
            _record_sb_edges(gid, getattr(blk, "updates", ()), getattr(blk, "after", ()), repository, upd_preds, after_preds, after_succs)
        return _finalize_linear_preds(ord_map, upd_preds, after_preds, after_succs)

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
    epistemic_store: Any | None = None,
    metabolism_store: Any | None = None,
    now: str | datetime | None = None,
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
        return HardGateResult(passed=False, failed_gate="H1", reason="empty_support_sb_ids", pair_sig=pair_sig, root_anchors=root_anchors)
    for st in candidate.stretches:
        if as_of_ep is not None and st.known_at:
            st_ep = _parse_epoch(st.known_at)
            if st_ep is not None and st_ep > as_of_ep + 1e-6:
                return HardGateResult(passed=False, failed_gate="H1", reason=f"future_stretch:{st.stretch_id}:{st.known_at}", pair_sig=pair_sig, root_anchors=root_anchors)
    if as_of_ep is not None and candidate.metadata.get("derived_known_at"):
        dk_ep = _parse_epoch(str(candidate.metadata["derived_known_at"]))
        if dk_ep is not None and dk_ep > as_of_ep + 1e-6:
            return HardGateResult(passed=False, failed_gate="H1", reason=f"future_derived_link:{candidate.metadata['derived_known_at']}", pair_sig=pair_sig, root_anchors=root_anchors)

    sessions_seen: list[str] = []
    for sb_id in candidate.support_sb_ids:
        ok, why = _is_sb_live_canonical(sb_id, store, as_of_ep=as_of_ep, span_timestamps=span_timestamps)
        if not ok:
            if epistemic_store is not None:
                from .epistemic_classifier import refine_h1_retraction_reason
                why = refine_h1_retraction_reason(sb_id, why, store, epistemic_store, as_of=as_of)
            return HardGateResult(passed=False, failed_gate="H1", reason=why, pair_sig=pair_sig, root_anchors=root_anchors)
        blk = store.block_by_id[sb_id]
        if blk.session_id and blk.session_id not in sessions_seen:
            sessions_seen.append(blk.session_id)

    if metabolism_store is not None:
        blocked_prov = metabolism_store.load_unverified_provisional_ids(as_of=as_of)
        bad_prov = next((g for g in candidate.support_sb_ids if g in blocked_prov), "")
        if bad_prov:
            return HardGateResult(passed=False, failed_gate="H1", reason=f"provisional_subagent_support:{bad_prov}", pair_sig=pair_sig, root_anchors=root_anchors)

    distinct_sessions = tuple(sessions_seen)

    # ---- H2: Non-Trivial Tension Gate ----
    has_live_conflict = _has_dual_live_contradicts(candidate.support_sb_ids, store, as_of_ep=as_of_ep, span_timestamps=span_timestamps)
    if not has_live_conflict:
        if not candidate.stretches:
            return HardGateResult(passed=False, failed_gate="H2", reason="missing_process_stretches", pair_sig=pair_sig, distinct_sessions=distinct_sessions, root_anchors=root_anchors)
        for st in candidate.stretches:
            arch = (st.arc_type or "NONE").strip().upper()
            is_open_frontier = not st.is_closed
            if (
                not is_open_frontier
                and epistemic_store is not None
                and candidate.trigger_kind == TRIGGER_PREFIX_HAZARD
                and st is candidate.stretches[0]
            ):
                from .epistemic_classifier import is_stretch_bright_open_target
                is_open_frontier = is_stretch_bright_open_target(st, store, epistemic_store, now=now, as_of=as_of)
            if not is_open_frontier and not st.is_process_bearing:
                return HardGateResult(passed=False, failed_gate="H2", reason=f"not_process_bearing:{st.stretch_id}", pair_sig=pair_sig, distinct_sessions=distinct_sessions, root_anchors=root_anchors)
            if arch in _TRIVIAL_ARCHETYPES:
                if (
                    candidate.trigger_kind == TRIGGER_PREFIX_HAZARD
                    and is_open_frontier
                    and arch != "ROUTINE_LINEAR"
                    and (
                        bool(st.slot_rupture.strip())
                        or bool(_UNRESOLVED_TENSION_CUE_RE.search(st.stretch_summary or ""))
                        or any(bool(_UNRESOLVED_TENSION_CUE_RE.search(store.block_by_id[m].text)) for m in st.member_sb_ids if m in store.block_by_id)
                    )
                ):
                    continue
                return HardGateResult(passed=False, failed_gate="H2", reason=f"trivial_archetype:{st.stretch_id}:{arch or 'NONE'}", pair_sig=pair_sig, distinct_sessions=distinct_sessions, root_anchors=root_anchors)
            has_r_or_t = bool(st.slot_rupture.strip()) or bool(st.slot_operator.strip()) or bool(st.slot_diagnosis.strip()) or is_open_frontier
            if not has_r_or_t:
                return HardGateResult(passed=False, failed_gate="H2", reason=f"missing_rupture_or_tension_slot:{st.stretch_id}", pair_sig=pair_sig, distinct_sessions=distinct_sessions, root_anchors=root_anchors)

    if epistemic_store is not None:
        from .epistemic_classifier import check_candidate_epistemic_gate
        ep_ok, ep_gate, ep_reason = check_candidate_epistemic_gate(candidate, store, epistemic_store, now=now, as_of=as_of)
        if not ep_ok:
            return HardGateResult(passed=False, failed_gate=ep_gate, reason=ep_reason, pair_sig=pair_sig, distinct_sessions=distinct_sessions, root_anchors=root_anchors)

    # ---- H3: Cross-Session Independence ----
    min_sessions = 3 if candidate.trigger_kind == TRIGGER_SURFACE3_RECURRENCE else 2
    if len(distinct_sessions) < min_sessions:
        return HardGateResult(passed=False, failed_gate="H3", reason=f"insufficient_sessions:{len(distinct_sessions)}<{min_sessions}", pair_sig=pair_sig, distinct_sessions=distinct_sessions, root_anchors=root_anchors)
    if candidate.trigger_kind in (TRIGGER_PREFIX_HAZARD, TRIGGER_CROSS_DOMAIN) and len(candidate.stretches) >= 2:
        sess_a = {store.block_by_id[m].session_id for m in candidate.stretches[0].member_sb_ids if m in store.block_by_id and store.block_by_id[m].session_id}
        sess_b = {
            store.block_by_id[m].session_id
            for m in candidate.stretches[1].member_sb_ids
            if m in store.block_by_id and store.block_by_id[m].session_id
        }
        if not sess_a or not sess_b or not sess_a.isdisjoint(sess_b):
            return HardGateResult(passed=False, failed_gate="H3", reason="overlapping_pair_sessions", pair_sig=pair_sig, distinct_sessions=distinct_sessions, root_anchors=root_anchors)
    from .memory_metabolism import check_pathb_metabolism_and_closure_gates
    cl_ok, cl_gate, cl_reason = check_pathb_metabolism_and_closure_gates(candidate, store, metabolism_store=None, as_of=as_of)
    if not cl_ok:
        return HardGateResult(passed=False, failed_gate=cl_gate, reason=cl_reason, pair_sig=pair_sig, distinct_sessions=distinct_sessions, root_anchors=root_anchors)

    # ---- H4: Drift-Resistant Root-Signature Blocklist & Idempotent Dedup ----
    if not pair_sig:
        return HardGateResult(passed=False, failed_gate="H4", reason="empty_pair_sig", pair_sig=pair_sig, distinct_sessions=distinct_sessions, root_anchors=root_anchors)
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
    allowed_sb_ids: Sequence[str] | set[str] | frozenset[str] | None = None,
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
        "REJECTED_DERIVATION": "DISMISSED",
        "INVALIDATED": "INVALIDATED_BY_SUPPORT",
        "INVALIDATED_BY_SUPPORT": "INVALIDATED_BY_SUPPORT",
        "FACT_NEGATED": "INVALIDATED_BY_SUPPORT",
    }
    narrow_only = norm == "REJECTED_DERIVATION"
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
    if allowed_sb_ids is not None:
        allowed_set = set(allowed_sb_ids)
        if not rec.support_sb_ids or not all(sb in allowed_set for sb in rec.support_sb_ids):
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
    derivation_rejection_id: str | None = None
    if target_status == "DISMISSED":
        derivation_rejection_id = inspiration_store.record_derivation_rejection(
            rec.trigger_kind,
            rec.content,
            rec.support_sb_ids,
            reason=reason.strip() or ("narrow_derivation_rejected" if narrow_only else "user_dismissed_relation"),
            now=now,
        )
        if not narrow_only:
            anchors: tuple[str, ...]
            if root_anchors is not None:
                anchors = tuple(sorted({str(a).strip() for a in root_anchors if str(a).strip()}))
            elif store is not None and rec.support_sb_ids:
                g_cache = _build_predecessor_graph(store)
                anchors = tuple(
                    sorted({canonical_lineage_root(sid, store, _graph_cache=g_cache) for sid in rec.support_sb_ids})
                )
            else:
                anchors = rec.support_sb_ids
            inspiration_store.record_rejection(
                RejectedInspiration(
                    pair_sig=rec.pair_sig, trigger_kind=rec.trigger_kind,
                    root_anchors=anchors, dismissed_material_id=rec.material_id,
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
        "derivation_rejection_id": derivation_rejection_id,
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
    epistemic_store: Any | None = None,
    now: str | datetime | None = None,
    as_of: str | None = None,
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

    if epistemic_store is not None:
        from .epistemic_classifier import is_stretch_bright_open_target
    for idx, st in enumerate(stretches):
        arch = (st.arc_type or "NONE").strip().upper()
        if arch == "ROUTINE_LINEAR":
            continue
        is_open = (not st.is_closed) or (
            epistemic_store is not None
            and is_stretch_bright_open_target(st, store, epistemic_store, now=now, as_of=as_of)
        )
        has_tension_text = bool(
            _UNRESOLVED_TENSION_CUE_RE.search(st.slot_operator or "")
            or _UNRESOLVED_TENSION_CUE_RE.search(st.slot_rupture or "")
            or _UNRESOLVED_TENSION_CUE_RE.search(st.stretch_summary or "")
        )
        has_live_conf = _has_dual_live_contradicts(st.member_sb_ids, store, as_of_ep=as_of_ep)
        is_recent = (st_epochs[idx] >= recency_floor and st_epochs[idx] > 0.0) or (idx in recent_tail_set)

        if is_open or (is_recent and (has_tension_text or has_live_conf or arch not in _TRIVIAL_ARCHETYPES)):
            eff_rup = _stretch_effective_rupture_text(st, store)
            if eff_rup and not (st.slot_rupture.strip() and is_degenerate_structure_slot(st.slot_rupture)):
                cur_indices.append(idx)

        if (
            st.is_closed
            and st.is_process_bearing
            and arch not in _TRIVIAL_ARCHETYPES
            and not is_deterministic_fallback_card(st)
            and not has_degenerate_structure_card(st)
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

    rup_scale = 1.0
    if encode_fn is not None and rup_texts:
        alpha = min(1.0, max(0.0, (len(all_idx) - 8) / 16.0))
        v_rup = _normalize_center_rows(encode_fn(rup_texts), shrink_alpha=alpha)
        rup_sim = (v_rup @ v_rup.T).astype(np.float32)
        if alpha >= 0.5:
            rup_scale = _adaptive_disp_scale(rup_sim, list(range(len(all_idx))))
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
            eff_min = ((min_rupture_cos - 0.10) if tag_ov > 0 else min_rupture_cos) * rup_scale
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
    min_analogy_conf: float = 0.72,
    min_bridge_conf: float = 0.75,
    min_bridge_gap_hours: float = 48.0,
    include_same_domain_bridges: bool = False,
) -> list[InspirationCandidate]:
    """Trigger 2: ``CROSS_DOMAIN_BRIDGE`` (verified cross-domain ``SURFACE2_ANALOGY``; same-domain bridges opt-in)."""
    st_by_id = {s.stretch_id: s for s in stretches}
    enforce_gap = len(stretches) >= 8 and min_bridge_gap_hours > 0.0
    candidates: list[InspirationCandidate] = []
    for lk in stretch_links:
        sa, sb = st_by_id.get(lk.stretch_a_id), st_by_id.get(lk.stretch_b_id)
        if sa is None or sb is None:
            continue
        if (
            is_deterministic_fallback_card(sa)
            or is_deterministic_fallback_card(sb)
            or has_degenerate_structure_card(sa)
            or has_degenerate_structure_card(sb)
        ):
            continue
        if lk.link_kind == "SURFACE2_ANALOGY":
            if lk.confidence < min_analogy_conf:
                continue
        elif lk.link_kind == "CROSS_SESSION_BRIDGE" and include_same_domain_bridges:
            if lk.confidence < min_bridge_conf:
                continue
            if enforce_gap:
                ea = _parse_epoch(sa.occurred_end or sa.known_at) or 0.0
                eb = _parse_epoch(sb.occurred_end or sb.known_at) or 0.0
                if ea > 0.0 and eb > 0.0 and abs(ea - eb) < min_bridge_gap_hours * 3600.0:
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
                trigger_kind=TRIGGER_CROSS_DOMAIN, support_sb_ids=support_ids, stretches=(sa, sb),
                anchor_tree_ids=trees, priority_score=round(priority, 4),
                stretch_pair_sha256=compute_pair_sha256(sa.stretch_sha256, sb.stretch_sha256),
                metadata={
                    "link_id": lk.link_id, "link_kind": lk.link_kind, "confidence": float(lk.confidence),
                    "rationale": lk.rationale, "slot_alignment": dict(lk.slot_alignment),
                    "derived_known_at": lk.derived_known_at,
                },
            )
        )
    candidates.sort(key=lambda c: (-c.priority_score, c.metadata.get("link_id", "")))
    return candidates


def _compute_slot_sim_matrix(
    stretches: Sequence[Stretch],
    encode_fn: Callable[[list[str]], np.ndarray] | None,
) -> tuple[np.ndarray, bool]:
    """Compute pairwise structural slot similarity matrix and whether centering was applied."""
    texts = [f"{s.slot_rupture.strip()} {s.slot_operator.strip()}".strip() for s in stretches]
    if encode_fn is not None and texts:
        alpha = min(1.0, max(0.0, (len(texts) - 8) / 16.0))
        vecs = _normalize_center_rows(encode_fn(texts), shrink_alpha=alpha)
        return (vecs @ vecs.T).astype(np.float32), alpha >= 0.5
    toks = [set(tokenize_mixed(t)) for t in texts]
    n = len(texts)
    sim = np.zeros((n, n), dtype=np.float32)
    for a in range(n):
        for b in range(n):
            if toks[a] and toks[b]:
                sim[a, b] = len(toks[a] & toks[b]) / math.sqrt(len(toks[a]) * len(toks[b]))
    return sim, False


def _pick_coherent_cohort(
    ordered: Sequence[Stretch],
    st_epochs: Mapping[str, float],
    idx_of: Mapping[str, int],
    sim_mat: np.ndarray,
    *,
    is_tree_group: bool,
    centered: bool,
    ref_ep: float,
    recency_floor: float,
    disp_scale: float = 1.0,
) -> tuple[list[Stretch], float, int] | None:
    """Select a semantically coherent >=3-session sub-cohort instead of coarse global mega-buckets."""
    base_min = (0.20 if centered else 0.30) if is_tree_group else (0.38 if centered else 0.45)
    min_sim = base_min * (disp_scale if centered else 1.0)
    seeds = [s for s in reversed(ordered) if ref_ep <= 0.0 or st_epochs[s.stretch_id] <= 0.0 or st_epochs[s.stretch_id] >= recency_floor]
    best: tuple[float, list[Stretch], int] | None = None
    for seed in seeds[:6]:
        si = idx_of[seed.stretch_id]
        nbrs = [m for m in ordered if m.stretch_id == seed.stretch_id or float(sim_mat[si, idx_of[m.stretch_id]]) >= min_sim]
        sess_all = {sid for m in nbrs for sid in m.session_ids if sid}
        if len(sess_all) < 3:
            continue
        picked: list[Stretch] = []
        used_sess: set[str] = set()
        for m in nbrs:
            ms = set(m.session_ids)
            if ms - used_sess:
                picked.append(m)
                used_sess.update(ms)
            if len(picked) >= 3:
                break
        if seed not in picked:
            picked.append(seed)
        if len(picked) < 3:
            continue
        pairs = [float(sim_mat[idx_of[picked[a].stretch_id], idx_of[picked[b].stretch_id]]) for a in range(len(picked)) for b in range(a + 1, len(picked))]
        mean_sim = sum(pairs) / max(len(pairs), 1)
        if mean_sim < min_sim:
            continue
        if best is None or mean_sim > best[0]:
            best = (mean_sim, picked, len(sess_all))
    return (best[1], best[0], best[2]) if best is not None else None


def _discover_recurrence_upgrade_candidates(
    store: TrueSpanStore,
    stretches: Sequence[Stretch],
    *,
    project_forest: ProjectTreeForest | None,
    as_of_ep: float | None,
    recency_window_days: float = 21.0,
    encode_fn: Callable[[list[str]], np.ndarray] | None = None,
) -> list[InspirationCandidate]:
    """Trigger 3: ``SURFACE3_RECURRENCE_UPGRADE`` (>= 3 coherent sessions in same tree or (arc, mech))."""
    non_routine = [
        st for st in stretches
        if (st.arc_type or "NONE").strip().upper() not in _TRIVIAL_ARCHETYPES
        and st.is_process_bearing
        and not is_deterministic_fallback_card(st)
        and not has_degenerate_structure_card(st)
        and bool(st.slot_rupture.strip())
        and bool(st.slot_operator.strip())
    ]
    if len(non_routine) < 3:
        return []
    st_epochs = {st.stretch_id: (_parse_epoch(st.known_at) or _parse_epoch(st.occurred_end) or 0.0) for st in non_routine}
    ref_ep = as_of_ep if as_of_ep is not None else max(st_epochs.values(), default=0.0)
    recency_floor = ref_ep - recency_window_days * 86400.0 if ref_ep > 0.0 else 0.0
    sim_mat, centered = _compute_slot_sim_matrix(non_routine, encode_fn)
    disp_scale = _adaptive_disp_scale(sim_mat, list(range(len(non_routine)))) if centered else 1.0
    idx_of = {st.stretch_id: i for i, st in enumerate(non_routine)}
    tree_ids = {t.tree_id for t in project_forest.trees} if project_forest is not None else set()

    groups: dict[tuple[str, str], list[Stretch]] = defaultdict(list)
    for st in non_routine:
        mech_tag = st.operator_tags[0] if st.operator_tags else st.arc_type
        for tid in _stretch_anchor_trees(st, project_forest):
            groups[(tid, mech_tag)].append(st)
        groups[(st.arc_type, mech_tag)].append(st)

    candidates: list[InspirationCandidate] = []
    seen_member_sets: set[tuple[str, ...]] = set()
    for (group_key, mech_tag), members in sorted(groups.items()):
        ordered = sorted(members, key=lambda s: (st_epochs[s.stretch_id], s.stretch_id))
        is_tree_group = group_key in tree_ids
        picked_res = _pick_coherent_cohort(
            ordered, st_epochs, idx_of, sim_mat, is_tree_group=is_tree_group,
            centered=centered, ref_ep=ref_ep, recency_floor=recency_floor, disp_scale=disp_scale,
        )
        if picked_res is None:
            continue
        picked, mean_sim, coh_sessions = picked_res
        mkey = tuple(sorted(s.stretch_id for s in picked))
        if mkey in seen_member_sets:
            continue
        seen_member_sets.add(mkey)
        support_ids = tuple(dict.fromkeys(mid for s in picked for mid in s.member_sb_ids))
        anchor_trees = [group_key] if is_tree_group else []
        for s in picked:
            for tid in _stretch_anchor_trees(s, project_forest):
                if tid not in anchor_trees:
                    anchor_trees.append(tid)
        priority = 0.55 + 0.30 * max(0.0, min(1.0, mean_sim)) + (0.05 if is_tree_group else 0.0)
        candidates.append(
            InspirationCandidate(
                trigger_kind=TRIGGER_SURFACE3_RECURRENCE, support_sb_ids=support_ids,
                stretches=tuple(picked), anchor_tree_ids=tuple(anchor_trees),
                tree_id_or_archetype=group_key, primary_mech_tag=mech_tag, priority_score=round(priority, 4),
                metadata={
                    "group_key": group_key, "primary_mech_tag": mech_tag,
                    "distinct_session_count": coh_sessions, "total_group_stretches": len(ordered),
                    "coherent_mean_sim": round(mean_sim, 4), "is_tree_group": is_tree_group,
                },
            )
        )
    candidates.sort(key=lambda c: (-c.priority_score, c.tree_id_or_archetype, c.primary_mech_tag))
    return candidates


def _clip_prompt_text(text: str, limit: int = 240) -> str:
    s = " ".join((text or "").split())
    return s if len(s) <= limit else s[: limit - 1].rstrip() + "…"


def _build_interpreter_prompt(
    batch: Sequence[tuple[str, InspirationCandidate]],
    *,
    store: TrueSpanStore,
) -> tuple[str, int]:
    """Build egress-scrubbed bounded interpreter prompt for a candidate batch."""
    lines = [
        "你是慢路径主动灵感解释器。请基于以下通过四道硬门禁的结构候选，为每条候选判断是否有足够信息量生成可证伪、非空洞的主动探讨提示。",
        "",
        "## 严格输出规范（宁缺毋滥）",
        "1. 若候选仅为泛泛的常规流程、同项目顺延续做或缺乏具体可核查抓手，必须判 `REJECT`；若观察到真实结构呼应但当前证据尚不足以下语义定论，判 `UNKNOWN`（不拉黑，待新证据重评）；严禁把未证实落地的改动或草稿写成既成事实。",
        "2. **反事实增量铁律**：做严格反事实核对——若删去历史段（或段 A），当前段（或段 B）自身已包含全部核查步骤与结论（零净增量“事后诸葛亮”），必须判 `REJECT`。",
        "3. **具体靶点铁律**：严禁输出无具体落脚点的泛泛清单（如“排查其余入口/其他模块”）；若两段均已彻底结案且无明确在研载体或未闭合风险，必须判 `REJECT`。",
        "4. `PREFIX_HAZARD_CHECK`：仅当历史段 `O_hist` 提供了当前前沿 `P_cur -> R_cur` 尚未想到的增量核查抓手时，写 1-2 句**可证伪核查建议**（严禁断言未发生事实）。",
        "5. `CROSS_DOMAIN_BRIDGE`：仅针对仍存在在研延伸或未闭合风险的跨领域结构同构给出 1 句具体对照核查。",
        "6. `SURFACE3_RECURRENCE_UPGRADE`：指出同类机制在多场独立会话中反复复现，建议从局部补丁升级为公共守卫或契约重构。",
        "7. 每条 `content` 控制在 45-95 字以内，探讨口吻，严禁出现内部编号（如 N12/S34/M1.0/SL_xxx/pir_xxx）或分数数值。",
        "",
        '仅输出严格 JSON 数组：`[{"cand_id":"C1","verdict":"ACCEPT"|"UNKNOWN"|"REJECT","content":"...","reason":"1句依据"}]`',
        "",
        "## 候选包",
    ]
    for cid, cand in batch:
        lines.append(f"### {cid} | trigger_kind={cand.trigger_kind}")
        if cand.trigger_kind == TRIGGER_PREFIX_HAZARD and len(cand.stretches) >= 2:
            sc, sh = cand.stretches[0], cand.stretches[1]
            lines.extend([
                f"[当前前沿段] 摘要: {_clip_prompt_text(sc.stretch_summary or _stretch_effective_rupture_text(sc, store))}",
                f"  预期P: {_clip_prompt_text(sc.slot_expectation, 140)} | 偏差R: {_clip_prompt_text(sc.slot_rupture, 140)} | 现处置: {_clip_prompt_text(sc.slot_operator, 140)}",
                f"[历史已收口段] 摘要: {_clip_prompt_text(sh.stretch_summary)}",
                f"  预期P: {_clip_prompt_text(sh.slot_expectation, 140)} | 偏差R: {_clip_prompt_text(sh.slot_rupture, 140)} | 诊断: {_clip_prompt_text(sh.slot_diagnosis, 140)} | 处置O: {_clip_prompt_text(sh.slot_operator, 140)}",
            ])
        elif cand.trigger_kind == TRIGGER_CROSS_DOMAIN and len(cand.stretches) >= 2:
            sa, sb = cand.stretches[0], cand.stretches[1]
            lines.extend([
                f"[关联类型] {cand.metadata.get('link_kind', '')} | 依据: {_clip_prompt_text(str(cand.metadata.get('rationale', '')), 180)}",
                f"[段A] 摘要: {_clip_prompt_text(sa.stretch_summary)} | R: {_clip_prompt_text(sa.slot_rupture, 140)} | O: {_clip_prompt_text(sa.slot_operator, 140)}",
                f"[段B] 摘要: {_clip_prompt_text(sb.stretch_summary)} | R: {_clip_prompt_text(sb.slot_rupture, 140)} | O: {_clip_prompt_text(sb.slot_operator, 140)}",
            ])
        else:
            lines.append(f"[复现同群] group={cand.tree_id_or_archetype} | mech={cand.primary_mech_tag} | sessions={cand.metadata.get('distinct_session_count', 0)}")
            for idx, st in enumerate(cand.stretches[:4], start=1):
                lines.append(f"  [复现实例{idx}] 摘要: {_clip_prompt_text(st.stretch_summary, 200)} | R: {_clip_prompt_text(st.slot_rupture, 120)} | O: {_clip_prompt_text(st.slot_operator, 120)}")
    scrubbed = redact_pii_text(redact_secrets(scrub_egress_text("\n".join(lines), trust_zone="cloud", redact_credentials=True, redact_pii=True)))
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
    min_analogy_conf: float = 0.72,
    min_bridge_conf: float = 0.75,
    include_same_domain_bridges: bool = False,
    span_timestamps: Mapping[str, Mapping[str, str]] | None = None,
    revalidation_lock: threading.RLock | threading.Lock | None = None,
    live_store_fn: Callable[[], TrueSpanStore] | None = None,
    skip_initial_revalidation: bool = False,
    allow_deterministic_offline_accept: bool = False,
    epistemic_store: Any | None = None,
    metabolism_store: Any | None = None,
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

    # 3. Run layered deterministic structural triggers (DAYDREAM=short-window active frontier; DREAM=full)
    layered_daydream = mode_norm == "DAYDREAM" and epistemic_store is not None
    eff_recency = min(float(recency_window_days), 14.0) if layered_daydream else float(recency_window_days)
    cands_prefix = _discover_prefix_hazard_candidates(
        store, visible_stretches, encode_fn,
        project_forest=project_forest, as_of_ep=as_of_ep,
        recency_window_days=eff_recency, min_rupture_cos=min_rupture_cos,
        epistemic_store=epistemic_store, now=now_iso, as_of=as_of,
    )
    cands_cross = (
        []
        if layered_daydream
        else _discover_cross_domain_bridge_candidates(
            visible_stretches, visible_links, project_forest=project_forest,
            min_analogy_conf=min_analogy_conf, min_bridge_conf=min_bridge_conf,
            include_same_domain_bridges=include_same_domain_bridges,
        )
    )
    cands_recur = (
        []
        if layered_daydream
        else _discover_recurrence_upgrade_candidates(
            store, visible_stretches, project_forest=project_forest,
            as_of_ep=as_of_ep, recency_window_days=recency_window_days, encode_fn=encode_fn,
        )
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
            cand, store, as_of=as_of, rejected_sigs=None, rejected_stretch_pair_shas=None,
            existing_pool_sigs=None, span_timestamps=span_timestamps, _graph_cache=graph_cache,
            epistemic_store=epistemic_store, metabolism_store=metabolism_store, now=now_iso,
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
            cand, store, as_of=as_of, rejected_sigs=rejected_sigs,
            rejected_stretch_pair_shas=rejected_stretch_shas, existing_pool_sigs=existing_pool_sigs,
            span_timestamps=span_timestamps, _graph_cache=graph_cache,
            epistemic_store=epistemic_store, metabolism_store=metabolism_store, now=now_iso,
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
    llm_unknown = 0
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
            nonlocal llm_accepted, llm_rejected, llm_unknown, tombstone_refs, stale_support_dropped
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
                if verdict == "UNKNOWN":
                    # LCE F12 Semantic UNKNOWN: pattern observed, insufficient certainty -> skip without blacklisting
                    llm_unknown += 1
                    continue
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
                live_blocked_prov = metabolism_store.load_unverified_provisional_ids(as_of=as_of) if metabolism_store is not None else set()
                if not cand.support_sb_ids:
                    stale_why = "empty_support_sb_ids"
                else:
                    for sb_id in cand.support_sb_ids:
                        ok_sb, why_sb = _is_sb_live_canonical(sb_id, commit_store, as_of_ep=as_of_ep, span_timestamps=span_timestamps)
                        if not ok_sb:
                            stale_why = why_sb or f"stale_support:{sb_id}"
                            break
                        if sb_id in live_blocked_prov:
                            stale_why = f"provisional_subagent_support:{sb_id}"
                            break
                        if epistemic_store is not None and epistemic_store.is_retracted_by_correction(sb_id, as_of=as_of, store=commit_store)[0]:
                            stale_why = f"retracted_by_correction:{sb_id}"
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
                if inspiration_store.is_derivation_rejected(
                    cand.trigger_kind, clean_content, cand.support_sb_ids
                ):
                    blocked_counts["H4"] += 1
                    continue
                mat_id = "insp_" + hashlib.sha256(f"{gate.pair_sig}:{now_iso}".encode()).hexdigest()[:12]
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
            "llm_unknown": llm_unknown,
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
    allowed_sb_ids: Sequence[str] | set[str] | frozenset[str] | None = None,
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
    allowed_set = set(allowed_sb_ids) if allowed_sb_ids is not None else None
    if allowed_set is None:
        reval = revalidate_pending_inspirations(
            inspiration_store,
            store,
            now=now or as_of,
            as_of=as_of,
            span_timestamps=span_timestamps,
        )
    else:
        with inspiration_store._tx() as conn:
            reval = inspiration_store._revalidate_in_tx(
                conn,
                store=store,
                now_ep=_utc_now(now or as_of).timestamp(),
                as_of_ep=_parse_epoch(as_of),
                span_timestamps=span_timestamps,
                allowed_sb_ids=allowed_set,
            )
    clean_q = (query or "").strip()
    if not clean_q:
        return None, {"selected": False, "reason": "empty_query", "revalidation": reval}

    pending_recs = inspiration_store.list_materials(
        statuses=("PENDING",),
        allowed_sb_ids=allowed_set,
    )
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
        if allowed_set is not None:
            for bi, b in enumerate(store.blocks):
                if b.global_id not in allowed_set:
                    valid_mask[bi] = 0.0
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
