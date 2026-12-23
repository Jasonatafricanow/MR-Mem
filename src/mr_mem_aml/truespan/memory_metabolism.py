"""Memory Metabolism, Subagent Provisional Isolation, NOOP Rescan & Global Raw-Evidence Closure (Puzzle 6).

Implements Path B Slice 3 strictly honoring `docs/LCE_FROZEN.md` (§3, §4, §4.1) and
`docs/LCE_DESIGN.md` (§1, §2, §3.4, §4.8):
1. Global Transitive Raw-Evidence Closure across ALL Path B triggers (`PREFIX_HAZARD_CHECK`,
   `CROSS_DOMAIN_BRIDGE`, `SURFACE3_RECURRENCE_UPGRADE`).
2. `standing` 90-Day Cold Decay (`LCE_DESIGN.md` §3.4): attention-only demotion out of
   unconditional Tier-C packing while keeping Tier-B semantic wakeup & `as_of` factuality intact.
3. `is_noop=1` Subtle-Pivot Sleep Rescan: non-destructive slow-path audit of user NOOP spans.
4. Subagent `producer_principal` Provisional Isolation with `as_of` anti-hindsight promotion.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from datetime import datetime
from typing import Any

from ._utils import parse_epoch, sb_num_sort_key, utc_now_iso
from .cognition_compiler import count_independent_support_units
from .cognition_store import compute_cognition_content_hash, normalize_sb_ids
from .engine import StoredSB, TrueSpanStore, tokenize_mixed
from .metabolism_store import (
    DEFAULT_STANDING_COLD_DAYS,
    EXPLICIT_ADD_PROVENANCE_KEYS,
    VALID_NOOP_CANDIDATE_STATUSES,
    VALID_NOOP_PIVOT_KINDS,
    NoopRescanCandidate,
    ProducerKind,
    RawClosureAudit,
    SBProvenanceRecord,
    SQLiteMetabolismStore,
    StandingActivityRecord,
    StandingDecayVerdict,
    TrustState,
    has_metabolism_tables,
    has_readonly_tables,
    open_readonly_sqlite,
    purge_metabolism_tables_in_tx,
)
from .security import redact_pii_text, redact_secrets, scrub_egress_text

_SUBAGENT_PRINCIPAL_PREFIXES: tuple[str, ...] = (
    "subagent:", "subagent/", "worker:", "worker/", "delegate:", "delegate/",
)
_HOST_PRINCIPAL_PREFIXES: tuple[str, ...] = ("host:", "host/", "body:", "body/", "assistant:")

_PHATIC_NOOP_RE = re.compile(
    r"^(?:好的|好哒|收到|明白|了解|知道了|谢谢|多谢|感谢|辛苦了|可以|行|嗯+|哦+|好+|没问题|"
    r"ok(?:ay)?|thanks?(?:\s+you)?|got\s+it|sounds\s+good|sure|roger|ack|nice|great|cool)[!！。.,，~～\s]*$",
    re.IGNORECASE,
)

_NOOP_PIVOT_RULES: tuple[tuple[str, float, re.Pattern[str], str], ...] = (
    (
        "CORRECTION_OR_NEGATION",
        0.90,
        re.compile(
            r"(?:刚才说错了|之前说错了|说错了|记错了|搞错了|弄错了|更正一下|纠正一下|其实不是|并非如此|"
            r"不是那样|别按刚才|撤回刚才|"
            r"\b(?:actually\s+(?:that|it)\s+was\s+wrong|i\s+misspoke|correction|retract\s+that|never\s+mind\s+that)\b)",
            re.IGNORECASE,
        ),
        "user NOOP span contains explicit correction or retraction cue",
    ),
    (
        "RULE_OR_CONSTRAINT",
        0.88,
        re.compile(
            r"(?:以后一律|以后都|切记|红线|硬约束|原则上必须|严格禁止|绝对不要|永远不要|务必遵守|"
            r"\b(?:from\s+now\s+on|hard\s+(?:rule|constraint)|must\s+always|never\s+again|strictly\s+forbid)\b)",
            re.IGNORECASE,
        ),
        "user NOOP span states a standing rule or hard constraint",
    ),
    (
        "PREFERENCE_SHIFT",
        0.84,
        re.compile(
            r"(?:其实我(?:更喜欢|不太喜欢|不喜欢|偏好)|以后改(?:成|用|为)|换成|不再用|已经不吃|戒掉了|改喝|"
            r"\b(?:actually\s+i\s+(?:prefer|don'?t\s+like)|switched\s+to|stopped\s+using|no\s+longer\s+(?:use|eat|like))\b)",
            re.IGNORECASE,
        ),
        "user NOOP span indicates a subtle preference or habit shift",
    ),
    (
        "PLAN_SETTLEMENT",
        0.82,
        re.compile(
            r"(?:已经搞定了|已经完成|做完了|落地了|取消了|不去了|不买了|没赶上|改期到|改签了|推迟到|"
            r"\b(?:already\s+(?:finished|done|completed)|cancelled\s+it|canceled\s+it|rescheduled\s+to|decided\s+not\s+to)\b)",
            re.IGNORECASE,
        ),
        "user NOOP span settles or cancels an earlier plan/thread",
    ),
    (
        "DECISION_PIVOT",
        0.78,
        re.compile(
            r"(?:我决定了|最终定为|拍板|就按这个来|改成用|确定采用|放弃旧方案|"
            r"\b(?:i\s+decided|we\s+decided|let'?s\s+go\s+with|finalized\s+on|switching\s+direction)\b)",
            re.IGNORECASE,
        ),
        "user NOOP span contains a decision pivot",
    ),
)


# ---------------------------------------------------------------------------
# 6.4 Provenance Recording & Subagent Provisional Isolation
# ---------------------------------------------------------------------------


def add_provenance_keys_to_window_canon(
    canon_obj: dict[str, Any], payload: Mapping[str, Any] | None
) -> None:
    if not isinstance(payload, Mapping):
        return
    for key in EXPLICIT_ADD_PROVENANCE_KEYS:
        val = payload.get(key)
        if val is not None:
            canon_obj[key] = val


def has_explicit_provenance_payload(payload: Mapping[str, Any] | None) -> bool:
    if not isinstance(payload, Mapping):
        return False
    return any(payload.get(k) is not None for k in EXPLICIT_ADD_PROVENANCE_KEYS)


def has_provisional_span_overlap(svc: Any, span_ids: Sequence[str]) -> bool:
    """True if any dedup-matched span belongs to a currently unverified provisional SB."""
    if not span_ids or not hasattr(svc, "sqlite_path") or not has_metabolism_tables(svc.sqlite_path):
        return False
    blocked = svc.get_metabolism_store().load_unverified_provisional_ids()
    if not blocked:
        return False
    sid_set = set(span_ids)
    return any(
        b.global_id in blocked and any(s in sid_set for s in b.spans)
        for b in svc.runtime.store.blocks
    )


def _spec_from_mapping(src: Mapping[str, Any] | None) -> tuple[str, ProducerKind, TrustState]:
    if not isinstance(src, Mapping):
        return "user", ProducerKind.HUMAN_PRIMARY, TrustState.VERIFIED
    principal = str(src.get("producer_principal") or "").strip()
    raw_kind = str(src.get("producer_kind") or "").strip().lower()
    if raw_kind == ProducerKind.SUBAGENT_PROVISIONAL.value or bool(src.get("subagent_provisional", False)):
        return principal or "subagent:unnamed", ProducerKind.SUBAGENT_PROVISIONAL, TrustState.PROVISIONAL
    if raw_kind == ProducerKind.HOST_BODY.value:
        return principal or "host:body", ProducerKind.HOST_BODY, TrustState.VERIFIED
    if raw_kind == ProducerKind.HUMAN_PRIMARY.value:
        return principal or "user", ProducerKind.HUMAN_PRIMARY, TrustState.VERIFIED
    low_p = principal.lower()
    if low_p.startswith(_SUBAGENT_PRINCIPAL_PREFIXES):
        return principal, ProducerKind.SUBAGENT_PROVISIONAL, TrustState.PROVISIONAL
    if low_p.startswith(_HOST_PRINCIPAL_PREFIXES):
        return principal, ProducerKind.HOST_BODY, TrustState.VERIFIED
    return principal or "user", ProducerKind.HUMAN_PRIMARY, TrustState.VERIFIED


def _resolve_producer_spec(
    payload: Mapping[str, Any] | None,
    item_hint: Mapping[str, Any] | None = None,
) -> tuple[str, ProducerKind, TrustState]:
    """Monotonic trust resolution: untrusted `item_hint` may lower trust, NEVER escalate `payload`."""
    p_princ, p_kind, p_trust = _spec_from_mapping(payload)
    if p_trust is TrustState.PROVISIONAL or not isinstance(item_hint, Mapping):
        return p_princ, p_kind, p_trust
    i_princ, i_kind, i_trust = _spec_from_mapping(item_hint)
    if i_trust is TrustState.PROVISIONAL:
        return i_princ, i_kind, i_trust
    return p_princ, p_kind, p_trust


def _extract_inline_prov_hints(
    inline_proposal: Any, touched_ids: Sequence[str]
) -> dict[str, dict[str, Any]]:
    if not isinstance(inline_proposal, Mapping) or not isinstance(inline_proposal.get("items"), list):
        return {}
    active_items = [
        it for it in inline_proposal["items"]
        if isinstance(it, Mapping) and str(it.get("action") or "new").strip().lower() not in ("noop", "skip")
    ]
    out: dict[str, dict[str, Any]] = {}
    for idx, gid in enumerate(touched_ids):
        if idx < len(active_items):
            hint = {k: active_items[idx][k] for k in EXPLICIT_ADD_PROVENANCE_KEYS if active_items[idx].get(k) is not None}
            if hint:
                out[gid] = hint
    return out


def record_window_provenance_and_standing(
    store: TrueSpanStore,
    metabolism_store: SQLiteMetabolismStore,
    *,
    touched_ids: Sequence[str],
    compiled_sbs: Sequence[Any] = (),
    payload: Mapping[str, Any] | None = None,
    inline_proposal: Any = None,
    allowed_sb_ids: AbstractSet[str] | None = None,
) -> dict[str, int]:
    """Persist SB provenance, auto-promote corroborated subagent SBs, and stamp standing activity."""
    del compiled_sbs
    if not touched_ids:
        return {"provenance_written": 0, "auto_promoted": 0, "auto_rejected": 0, "standing_stamped": 0}

    per_item = _extract_inline_prov_hints(inline_proposal, touched_ids)
    has_payload_keys = has_explicit_provenance_payload(payload)
    prov_recs: list[SBProvenanceRecord] = []
    auto_promoted, auto_rejected, standing_stamped = 0, 0, 0
    scope_allowed = (set(allowed_sb_ids) | set(touched_ids)) if allowed_sb_ids is not None else None

    for gid in touched_ids:
        blk = store.block_by_id.get(gid)
        if blk is None:
            continue
        principal, pkind, tstate = _resolve_producer_spec(payload, per_item.get(gid))
        ts = str(blk.timestamp or "")
        if tstate is TrustState.PROVISIONAL or has_payload_keys or gid in per_item:
            prov_recs.append(
                SBProvenanceRecord(
                    global_id=gid, producer_principal=principal, producer_kind=pkind,
                    trust_state=tstate, known_at=ts,
                )
            )
        if tstate is TrustState.VERIFIED:
            for cid in blk.contradicts:
                if scope_allowed is not None and cid not in scope_allowed:
                    continue
                if metabolism_store.reject_provisional(cid, rejected_by_sb_id=gid, rejected_at=ts or None):
                    auto_rejected += 1
            for ref_id in (*blk.after, *blk.updates):
                if scope_allowed is not None and ref_id not in scope_allowed:
                    continue
                if ref_id not in blk.contradicts and ref_id not in blk.forgets:
                    if metabolism_store.promote_provisional(ref_id, promoted_by_sb_id=gid, promoted_at=ts or None):
                        auto_promoted += 1
        if blk.standing and tstate is not TrustState.PROVISIONAL:
            metabolism_store.record_standing_activity(gid, at=ts or None, is_hit=False, decay_state="warm")
            standing_stamped += 1

    return {
        "provenance_written": metabolism_store.upsert_provenance(prov_recs),
        "auto_promoted": auto_promoted,
        "auto_rejected": auto_rejected,
        "standing_stamped": standing_stamped,
    }


# ---------------------------------------------------------------------------
# 6.1 Global Transitive Raw-Evidence Closure across ALL Path B Triggers
# ---------------------------------------------------------------------------


def _expand_span_connected_sbs(norm_ids: Sequence[str], store: TrueSpanStore) -> list[str]:
    expanded = set(norm_ids)
    frontier_spans = {sid for g in norm_ids for sid in store.block_by_id[g].spans}
    span_to_sbs: dict[str, list[str]] = {}
    for blk in store.blocks:
        if blk.lifecycle == "active":
            for sid in blk.spans:
                span_to_sbs.setdefault(sid, []).append(blk.global_id)
    visited: set[str] = set()
    while frontier_spans:
        sid = frontier_spans.pop()
        if sid in visited:
            continue
        visited.add(sid)
        for gid in span_to_sbs.get(sid, ()):
            if gid not in expanded:
                expanded.add(gid)
                frontier_spans.update(s for s in store.block_by_id[gid].spans if s not in visited)
    return sorted(expanded, key=sb_num_sort_key)


def _build_closure_parent_map(all_nodes: Sequence[str], store: TrueSpanStore) -> dict[str, str]:
    parent = {gid: gid for gid in all_nodes}

    def _find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: str, b: str) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    span_owner: dict[str, str] = {}
    content_owner: dict[str, str] = {}
    for gid in all_nodes:
        blk = store.block_by_id[gid]
        chash = compute_cognition_content_hash(blk.text)
        if chash in content_owner:
            _union(gid, content_owner[chash])
        else:
            content_owner[chash] = gid
        for sid in blk.spans:
            if sid in span_owner:
                _union(gid, span_owner[sid])
            else:
                span_owner[sid] = gid
    return {gid: _find(gid) for gid in all_nodes}


def audit_raw_evidence_closure(sb_ids: Sequence[str], store: TrueSpanStore) -> RawClosureAudit:
    """Global transitive raw-span + normalized-recap Union-Find closure over `sb_ids`."""
    norm_ids = [gid for gid in normalize_sb_ids(sb_ids) if gid in store.block_by_id]
    if not norm_ids:
        return RawClosureAudit(0, 0, 0, {}, (), ())

    all_nodes = _expand_span_connected_sbs(norm_ids, store)
    root_of = _build_closure_parent_map(all_nodes, store)

    comp_members: dict[str, list[str]] = {}
    for gid in norm_ids:
        comp_members.setdefault(root_of[gid], []).append(gid)

    sb_to_comp: dict[str, str] = {}
    comp_keys: list[str] = []
    collapsed_pairs: list[tuple[str, str]] = []
    for members in comp_members.values():
        m_sorted = sorted(members, key=sb_num_sort_key)
        raw_set = sorted({sid for m in m_sorted for sid in store.block_by_id[m].spans})
        sig = "rcmp_" + hashlib.sha256(",".join(raw_set or m_sorted).encode()).hexdigest()[:20]
        comp_keys.append(sig)
        for m in m_sorted:
            sb_to_comp[m] = sig
        for i in range(len(m_sorted)):
            for j in range(i + 1, len(m_sorted)):
                collapsed_pairs.append((m_sorted[i], m_sorted[j]))

    base_stats = count_independent_support_units(norm_ids, store)
    eff_comps = (
        min(len(comp_members), base_stats.independent_components)
        if base_stats.independent_components
        else len(comp_members)
    )
    return RawClosureAudit(
        independent_components=eff_comps,
        distinct_sessions=len(
            {store.block_by_id[g].session_id for g in norm_ids if store.block_by_id[g].session_id}
        ),
        raw_span_count=len({sid for g in norm_ids for sid in store.block_by_id[g].spans}),
        sb_to_component=sb_to_comp,
        component_keys=tuple(sorted(comp_keys)),
        collapsed_pairs=tuple(collapsed_pairs),
    )


def check_pathb_metabolism_and_closure_gates(
    candidate: Any,
    store: TrueSpanStore,
    *,
    metabolism_store: SQLiteMetabolismStore | None = None,
    as_of: str | None = None,
) -> tuple[bool, str | None, str]:
    """Enforce Puzzle 6 H1 provisional isolation and H3 global raw-evidence closure independence."""
    support_ids = tuple(getattr(candidate, "support_sb_ids", ()))
    if metabolism_store is not None and support_ids:
        blocked = metabolism_store.load_unverified_provisional_ids(as_of=as_of)
        bad = next((g for g in support_ids if g in blocked), "")
        if bad:
            return False, "H1", f"provisional_subagent_support:{bad}"
    if not support_ids:
        return True, None, ""

    trigger_kind = str(getattr(candidate, "trigger_kind", "")).upper()
    stretches = tuple(getattr(candidate, "stretches", ()))
    audit = audit_raw_evidence_closure(support_ids, store)
    min_comp = 3 if trigger_kind == "SURFACE3_RECURRENCE_UPGRADE" else 2
    if audit.independent_components < min_comp:
        return False, "H3", f"insufficient_independent_raw_components:{audit.independent_components}<{min_comp}"

    if trigger_kind in ("PREFIX_HAZARD_CHECK", "CROSS_DOMAIN_BRIDGE") and len(stretches) >= 2:
        ca = {audit.sb_to_component[m] for m in stretches[0].member_sb_ids if m in audit.sb_to_component}
        cb = {audit.sb_to_component[m] for m in stretches[1].member_sb_ids if m in audit.sb_to_component}
        if not ca or not cb or not ca.isdisjoint(cb):
            return False, "H3", "shared_raw_evidence_closure"

    if trigger_kind == "SURFACE3_RECURRENCE_UPGRADE" and len(stretches) >= 3:
        used: set[str] = set()
        disjoint = 0
        for st in stretches:
            sc = {audit.sb_to_component[m] for m in st.member_sb_ids if m in audit.sb_to_component}
            if sc and sc.isdisjoint(used):
                disjoint += 1
                used.update(sc)
        if disjoint < 3:
            return False, "H3", f"shared_raw_evidence_closure_cohort:{disjoint}<3"
    return True, None, ""


# ---------------------------------------------------------------------------
# 6.2 `standing` 90-Day Cold Decay (Attention-Only, Never Erases Factuality)
# ---------------------------------------------------------------------------


def _corpus_reference_epoch(
    store: TrueSpanStore,
    *,
    as_of_ep: float | None = None,
    now: str | datetime | None = None,
    allowed_sb_ids: AbstractSet[str] | None = None,
    allowed_span_ids: AbstractSet[str] | None = None,
) -> float | None:
    """Deterministic tenant-scoped message-time clock per `LCE_DESIGN.md` §2."""
    if as_of_ep is not None:
        return as_of_ep
    if now is not None:
        return now.timestamp() if isinstance(now, datetime) else parse_epoch(now)
    eps = [
        ep for b in store.blocks
        if (allowed_sb_ids is None or b.global_id in allowed_sb_ids)
        and (ep := parse_epoch(b.timestamp)) is not None
    ]
    if allowed_sb_ids is None or allowed_span_ids is not None:
        eps.extend(
            ep for s in store.spans
            if (allowed_span_ids is None or s.span_id in allowed_span_ids)
            and (ep := parse_epoch(s.timestamp)) is not None
        )
    return max(eps) if eps else None


def evaluate_standing_decay_verdict(
    blk: StoredSB,
    activity: StandingActivityRecord | None,
    *,
    ref_ep: float | None,
    as_of_ep: float | None = None,
    cold_after_days: float = DEFAULT_STANDING_COLD_DAYS,
) -> StandingDecayVerdict:
    """Classify one standing SB as `warm` or `cold_standing` strictly from message time."""
    cand_iso = [blk.timestamp or ""]
    if activity is not None:
        for ts in (*activity.activity_timestamps, activity.last_reinforced_at, activity.last_hit_at):
            ep = parse_epoch(ts) if ts else None
            if ts and not (as_of_ep is not None and ep is not None and ep > as_of_ep + 1e-6):
                cand_iso.append(ts)
    last_iso, last_ep = "", None
    for ts in cand_iso:
        ep = parse_epoch(ts)
        if ep is not None and (last_ep is None or ep > last_ep):
            last_ep, last_iso = ep, ts
    if ref_ep is None or last_ep is None:
        return StandingDecayVerdict(blk.global_id, "warm", 0.0, last_iso, float(cold_after_days))
    age_days = max(0.0, (ref_ep - last_ep) / 86400.0)
    state = "cold_standing" if age_days > float(cold_after_days) else "warm"
    return StandingDecayVerdict(blk.global_id, state, age_days, last_iso, float(cold_after_days))


def load_blocked_provisional_for_service(svc: Any, *, as_of_ep: float | None = None) -> set[str]:
    """Read-only lookup of unverified provisional/rejected SB IDs (0 DDL on read-only DB mounts)."""
    if not hasattr(svc, "sqlite_path") or not has_metabolism_tables(svc.sqlite_path):
        return set()
    conn = open_readonly_sqlite(svc.sqlite_path)
    if conn is None:
        return set()
    try:
        rows = conn.execute(
            "SELECT global_id, trust_state, promoted_at FROM sb_provenance "
            "WHERE trust_state IN ('provisional', 'rejected', 'promoted');"
        ).fetchall()
    finally:
        conn.close()
    return {
        str(r["global_id"]) for r in rows
        if str(r["trust_state"]) in ("provisional", "rejected")
        or (
            str(r["trust_state"]) == "promoted" and as_of_ep is not None and bool(r["promoted_at"])
            and (parse_epoch(str(r["promoted_at"])) or 0.0) > as_of_ep + 1e-6
        )
    }


def filter_standing_blocks_for_metabolism(
    svc: Any, eligible_bis: list[int], woken: AbstractSet[int], *,
    as_of_ep: float | None = None, cold_after_days: float = DEFAULT_STANDING_COLD_DAYS,
    visible_sb_ids: AbstractSet[str] | None = None,
    visible_span_ids: AbstractSet[str] | None = None,
) -> tuple[list[int], set[int]]:
    """Read-only filter for `collect_standing_blocks_locked`: blocks provisional SBs and demotes cold Tier-C."""
    if not eligible_bis or not hasattr(svc, "get_metabolism_store"):
        return eligible_bis, set()
    store = svc.runtime.store
    blocked_prov = load_blocked_provisional_for_service(svc, as_of_ep=as_of_ep)
    act_map: dict[str, StandingActivityRecord] = {}
    if has_readonly_tables(svc.sqlite_path, ("standing_activity",)):
        act_map = SQLiteMetabolismStore(svc.sqlite_path, readonly=True).load_all_standing_activity()
    ref_ep = _corpus_reference_epoch(
        store, as_of_ep=as_of_ep, allowed_sb_ids=visible_sb_ids, allowed_span_ids=visible_span_ids
    )

    kept: list[int] = []
    cold_bis: set[int] = set()
    for bi in eligible_bis:
        blk = store.blocks[bi]
        if blk.global_id in blocked_prov:
            continue
        kept.append(bi)
        if bi not in woken:
            v = evaluate_standing_decay_verdict(
                blk, act_map.get(blk.global_id), ref_ep=ref_ep,
                as_of_ep=as_of_ep, cold_after_days=cold_after_days,
            )
            if v.decay_state == "cold_standing":
                cold_bis.add(bi)
    return kept, cold_bis


def _is_visible_superseder(
    uid: str,
    store: TrueSpanStore,
    *,
    blocked_prov: AbstractSet[str],
    allowed_sb_ids: AbstractSet[str] | None,
    as_of_ep: float | None,
) -> bool:
    if uid in blocked_prov or (allowed_sb_ids is not None and uid not in allowed_sb_ids):
        return False
    ub = store.block_by_id.get(uid)
    if ub is None or ub.lifecycle != "active" or ub.forgets:
        return False
    if ub.spans and all(s in store.sealed_span_ids for s in ub.spans):
        return False
    return not (as_of_ep is not None and ub.timestamp and (parse_epoch(ub.timestamp) or 0.0) > as_of_ep + 1e-6)


def audit_standing_cold_decay(
    store: TrueSpanStore,
    metabolism_store: SQLiteMetabolismStore,
    *,
    now: str | datetime | None = None,
    as_of: str | None = None,
    cold_after_days: float = DEFAULT_STANDING_COLD_DAYS,
    allowed_sb_ids: AbstractSet[str] | None = None,
    allowed_span_ids: AbstractSet[str] | None = None,
    persist_states: bool = False,
) -> dict[str, Any]:
    """Audit all active non-superseded standing blocks for 90-day attention decay."""
    as_of_ep = parse_epoch(as_of)
    ref_ep = _corpus_reference_epoch(
        store, as_of_ep=as_of_ep, now=now, allowed_sb_ids=allowed_sb_ids, allowed_span_ids=allowed_span_ids
    )
    act_map = metabolism_store.load_all_standing_activity()
    blocked_prov = metabolism_store.load_unverified_provisional_ids(as_of=as_of)
    warm: list[dict[str, Any]] = []
    cold: list[dict[str, Any]] = []
    provisional_blocked: list[str] = []

    for blk in store.blocks:
        if not blk.standing or blk.lifecycle != "active" or blk.forgets:
            continue
        if allowed_sb_ids is not None and blk.global_id not in allowed_sb_ids:
            continue
        if as_of_ep is not None and blk.timestamp and (parse_epoch(blk.timestamp) or 0.0) > as_of_ep + 1e-6:
            continue
        if blk.global_id in blocked_prov:
            provisional_blocked.append(blk.global_id)
            continue
        if any(
            _is_visible_superseder(uid, store, blocked_prov=blocked_prov, allowed_sb_ids=allowed_sb_ids, as_of_ep=as_of_ep)
            for uid in blk.updated_by
        ):
            continue
        v = evaluate_standing_decay_verdict(
            blk, act_map.get(blk.global_id), ref_ep=ref_ep,
            as_of_ep=as_of_ep, cold_after_days=cold_after_days,
        )
        if persist_states and as_of is None:
            metabolism_store.record_standing_activity(
                blk.global_id, at=v.last_active_at or blk.timestamp or None,
                is_hit=False, decay_state=v.decay_state,
            )
        (cold if v.decay_state == "cold_standing" else warm).append(v.to_dict())

    return {
        "cold_after_days": float(cold_after_days),
        "warm_count": len(warm),
        "cold_count": len(cold),
        "provisional_blocked_count": len(provisional_blocked),
        "warm": warm,
        "cold": cold,
        "provisional_blocked_ids": provisional_blocked,
    }


# ---------------------------------------------------------------------------
# 6.3 `is_noop=1` Subtle-Pivot Sleep Rescan (Non-Destructive)
# ---------------------------------------------------------------------------


def classify_noop_subtle_pivot(text: str) -> tuple[str, float, str] | None:
    """Detect whether a user NOOP span hides a subtle preference/rule/correction/decision pivot."""
    clean = " ".join((text or "").split()).strip()
    if len(clean) < 10 or _PHATIC_NOOP_RE.match(clean):
        return None
    for kind, conf, pat, rationale in _NOOP_PIVOT_RULES:
        if pat.search(clean):
            return kind, conf, rationale
    return None


def _is_span_covered_by_session_sb(sp_text: str, session_sb_toks: Sequence[set[str]]) -> bool:
    sp_toks = {t for t in tokenize_mixed(sp_text) if len(t) >= 2 and not t.startswith("~")}
    if len(sp_toks) < 3:
        return False
    return any(sb_toks and (len(sp_toks & sb_toks) / len(sp_toks)) >= 0.72 for sb_toks in session_sb_toks)


def rescan_noop_spans_for_subtle_pivots(
    store: TrueSpanStore,
    metabolism_store: SQLiteMetabolismStore,
    *,
    as_of: str | None = None,
    now: str | datetime | None = None,
    allowed_sb_ids: AbstractSet[str] | None = None,
    allowed_span_ids: AbstractSet[str] | None = None,
    max_candidates: int = 20,
    persist: bool | None = None,
) -> dict[str, Any]:
    """Slow-path audit of `is_noop=1` user spans to catch subtle pivots without mutating spans."""
    as_of_ep = parse_epoch(as_of)
    should_persist = (as_of is None) if persist is None else bool(persist)
    now_iso = now.isoformat() if isinstance(now, datetime) else str(now or utc_now_iso())

    sb_toks_by_sess: dict[str, list[set[str]]] = {}
    for blk in store.blocks:
        if blk.lifecycle != "active" or blk.forgets:
            continue
        if allowed_sb_ids is not None and blk.global_id not in allowed_sb_ids:
            continue
        if as_of_ep is not None and blk.timestamp and (parse_epoch(blk.timestamp) or 0.0) > as_of_ep + 1e-6:
            continue
        toks = {t for t in tokenize_mixed(blk.text) if len(t) >= 2 and not t.startswith("~")}
        if toks:
            sb_toks_by_sess.setdefault(blk.session_id, []).append(toks)

    scanned, skipped_covered = 0, 0
    created: list[NoopRescanCandidate] = []

    for sp in store.spans:
        if sp.span_id not in store.noop_span_ids or sp.span_id in store.sealed_span_ids or sp.role != "user":
            continue
        if allowed_span_ids is not None and sp.span_id not in allowed_span_ids:
            continue
        if as_of_ep is not None and sp.timestamp and (parse_epoch(sp.timestamp) or 0.0) > as_of_ep + 1e-6:
            continue
        scanned += 1
        hit = classify_noop_subtle_pivot(sp.full_text)
        if hit is None:
            continue
        if _is_span_covered_by_session_sb(sp.full_text, sb_toks_by_sess.get(sp.session_id, ())):
            skipped_covered += 1
            continue
        pkind, conf, rationale = hit
        safe_txt = redact_pii_text(
            redact_secrets(
                scrub_egress_text(" ".join(sp.full_text.split()), trust_zone="cloud", redact_credentials=True, redact_pii=True)
            )
        )
        excerpt = safe_txt if len(safe_txt) <= 180 else (safe_txt[:179].rstrip() + "…")
        cid = "noopc_" + hashlib.sha256(f"{sp.span_id}|{pkind}".encode()).hexdigest()[:16]
        cand = NoopRescanCandidate(
            candidate_id=cid, span_id=sp.span_id, session_id=sp.session_id, pivot_kind=pkind,
            confidence=conf, excerpt=excerpt, rationale=rationale, status="OPEN",
            detected_at=now_iso, span_timestamp=sp.timestamp or "",
        )
        if not should_persist or metabolism_store.insert_noop_candidate_if_new(cand):
            created.append(cand)
        if len(created) >= max(1, int(max_candidates)):
            break

    open_cands = (
        metabolism_store.list_noop_candidates(statuses=("OPEN",), allowed_span_ids=allowed_span_ids, as_of=as_of)
        if should_persist
        else created
    )
    return {
        "scanned_noop_user_spans": scanned,
        "skipped_already_covered": skipped_covered,
        "created_count": len(created),
        "open_total": len(open_cands),
        "canonical_writes": 0,
        "created_candidates": [c.to_dict() for c in created],
    }


# ---------------------------------------------------------------------------
# Service Facade Adapters & Cognition Helpers
# ---------------------------------------------------------------------------


def filter_provisional_sbs_for_cognition(
    sbs: Sequence[StoredSB], metabolism_store: SQLiteMetabolismStore | None, *, as_of: str | None = None
) -> list[StoredSB]:
    if metabolism_store is None or not sbs:
        return list(sbs)
    blocked = metabolism_store.load_unverified_provisional_ids(as_of=as_of)
    return [b for b in sbs if b.global_id not in blocked] if blocked else list(sbs)


def check_cognition_support_provenance(
    sb_ids: Sequence[str], metabolism_store: SQLiteMetabolismStore | None, *, as_of: str | None = None
) -> tuple[bool, str]:
    if metabolism_store is None or not sb_ids:
        return True, ""
    blocked = metabolism_store.load_unverified_provisional_ids(as_of=as_of)
    bad = next((g for g in sb_ids if g in blocked), "")
    return (False, f"provisional_subagent_unverified:{bad}") if bad else (True, "")


def execute_service_metabolism_audit(
    service: Any, payload: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Service adapter running standing cold-decay audit, NOOP subtle-pivot rescan & provenance summary."""
    from .security import extract_explicit_user_id, span_matches_tenant_and_scope

    req = payload if isinstance(payload, Mapping) else {}
    explicit_uid = extract_explicit_user_id(req)
    raw_scope = req.get("scope")
    req_scope = str(raw_scope).strip() if isinstance(raw_scope, str) and raw_scope.strip() else None
    as_of = str(req["as_of"]).strip() if isinstance(req.get("as_of"), str) and req["as_of"].strip() else None
    eff_now = str(req["now"]).strip() if isinstance(req.get("now"), str) and req["now"].strip() else None
    cold_days = float(req.get("cold_after_days", DEFAULT_STANDING_COLD_DAYS))
    run_noop = bool(req.get("rescan_noop", True))
    persist_decay = bool(req.get("persist_decay_states", False))

    with service._state_lock:
        store = service.runtime.store
        meta_store = service.get_metabolism_store()
        s_idx, enforce_user, allowed_sb_ids = service._resolve_tenant_scope_filter_locked(
            explicit_user_id=explicit_uid, scope=req_scope
        )
        allowed_span_ids = (
            {
                sp.span_id for sp in store.spans
                if span_matches_tenant_and_scope(
                    sp.span_id, s_idx, user_id=explicit_uid, scope=req_scope, enforce_user=enforce_user
                )
            }
            if (enforce_user or req_scope is not None)
            else None
        )
        standing_rep = audit_standing_cold_decay(
            store, meta_store, now=eff_now, as_of=as_of, cold_after_days=cold_days,
            allowed_sb_ids=allowed_sb_ids, allowed_span_ids=allowed_span_ids, persist_states=persist_decay,
        )
        noop_rep = (
            rescan_noop_spans_for_subtle_pivots(
                store, meta_store, as_of=as_of, now=eff_now,
                allowed_sb_ids=allowed_sb_ids, allowed_span_ids=allowed_span_ids,
            )
            if run_noop
            else {"scanned_noop_user_spans": 0, "created_count": 0, "open_total": 0, "canonical_writes": 0}
        )
        prov_rows = meta_store.list_provenance(allowed_sb_ids=allowed_sb_ids, as_of=as_of)

    return {
        "ok": True,
        "as_of": as_of,
        "standing_decay": standing_rep,
        "noop_rescan": noop_rep,
        "provenance": {
            "total_tracked": len(prov_rows),
            "provisional_count": sum(1 for r in prov_rows if r.trust_state is TrustState.PROVISIONAL),
            "promoted_count": sum(1 for r in prov_rows if r.trust_state is TrustState.PROMOTED),
            "rejected_count": sum(1 for r in prov_rows if r.trust_state is TrustState.REJECTED),
            "records": [r.to_dict() for r in prov_rows],
        },
    }


def execute_service_promote_provisional(
    service: Any, payload: Mapping[str, Any], *, enforced_read_tier: str | None = None
) -> dict[str, Any]:
    """Explicitly promote or reject a `provisional` subagent SB on behalf of primary user/host."""
    from .security import InvalidRequest, extract_explicit_user_id

    if not isinstance(payload, Mapping):
        raise InvalidRequest("JSON object required")
    if enforced_read_tier == "abstract_only":
        return {"ok": False, "updated": False, "reason": "insufficient_read_tier"}
    _, caller_kind, caller_trust = _spec_from_mapping(payload)
    if caller_kind is ProducerKind.SUBAGENT_PROVISIONAL or caller_trust is TrustState.PROVISIONAL:
        return {"ok": False, "updated": False, "reason": "subagent_cannot_promote"}
    sb_id = str(payload.get("sb_id") or payload.get("global_id") or "").strip()
    if not sb_id:
        raise InvalidRequest("sb_id is required")
    action = str(payload.get("action") or "promote").strip().lower()
    if action not in ("promote", "reject"):
        raise InvalidRequest(f"Unsupported action {action!r}; expected 'promote' or 'reject'")
    by_sb = str(payload.get("promoted_by_sb_id") or payload.get("by_sb_id") or "").strip()
    if by_sb and by_sb == sb_id:
        return {"ok": False, "updated": False, "reason": "self_promotion_forbidden"}
    at_raw = payload.get("at") or payload.get("promoted_at")
    eff_at = str(at_raw).strip() if isinstance(at_raw, str) and at_raw.strip() else None
    explicit_uid = extract_explicit_user_id(payload)
    raw_scope = payload.get("scope")
    req_scope = str(raw_scope).strip() if isinstance(raw_scope, str) and raw_scope.strip() else None

    with service._state_lock:
        _, _, allowed_sb_ids = service._resolve_tenant_scope_filter_locked(
            explicit_user_id=explicit_uid, scope=req_scope
        )
        if allowed_sb_ids is not None and sb_id not in allowed_sb_ids:
            return {"ok": False, "updated": False, "reason": "out_of_scope"}
        meta_store = service.get_metabolism_store()
        if by_sb:
            by_blk = service.runtime.store.block_by_id.get(by_sb)
            if (
                by_blk is None or by_blk.lifecycle != "active" or by_blk.forgets
                or (by_blk.spans and all(s in service.runtime.store.sealed_span_ids for s in by_blk.spans))
                or (allowed_sb_ids is not None and by_sb not in allowed_sb_ids)
                or by_sb in meta_store.load_unverified_provisional_ids()
            ):
                return {"ok": False, "updated": False, "reason": "invalid_promoter_sb"}
        ok = (
            meta_store.promote_provisional(sb_id, promoted_by_sb_id=by_sb, promoted_at=eff_at)
            if action == "promote"
            else meta_store.reject_provisional(sb_id, rejected_by_sb_id=by_sb, rejected_at=eff_at)
        )
        blk = service.runtime.store.block_by_id.get(sb_id)
        if ok and action == "promote" and blk is not None and blk.standing:
            meta_store.record_standing_activity(sb_id, at=eff_at or blk.timestamp or None, is_hit=False, decay_state="warm")
        rec = meta_store.get_provenance(sb_id)
    return {"ok": ok, "updated": ok, "action": action, "record": rec.to_dict() if rec else None}


__all__ = [
    "DEFAULT_STANDING_COLD_DAYS",
    "EXPLICIT_ADD_PROVENANCE_KEYS",
    "VALID_NOOP_CANDIDATE_STATUSES",
    "VALID_NOOP_PIVOT_KINDS",
    "NoopRescanCandidate",
    "ProducerKind",
    "RawClosureAudit",
    "SBProvenanceRecord",
    "SQLiteMetabolismStore",
    "StandingActivityRecord",
    "StandingDecayVerdict",
    "TrustState",
    "add_provenance_keys_to_window_canon",
    "audit_raw_evidence_closure",
    "audit_standing_cold_decay",
    "check_cognition_support_provenance",
    "check_pathb_metabolism_and_closure_gates",
    "classify_noop_subtle_pivot",
    "evaluate_standing_decay_verdict",
    "execute_service_metabolism_audit",
    "execute_service_promote_provisional",
    "filter_provisional_sbs_for_cognition",
    "filter_standing_blocks_for_metabolism",
    "has_explicit_provenance_payload",
    "has_provisional_span_overlap",
    "load_blocked_provisional_for_service",
    "purge_metabolism_tables_in_tx",
    "record_window_provenance_and_standing",
    "rescan_noop_spans_for_subtle_pivots",
]
