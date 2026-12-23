"""Tenant/scope isolation guards, pre-turn proposal context, and inspiration boundaries for TrueSpanV41Service."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import replace as dc_replace
from typing import TYPE_CHECKING, Any

import numpy as np

from mr_mem.contracts.compile_profile import CompileProfile
from mr_mem_aml.truespan.body_proposal import (
    build_body_piggyback_instruction,
    parse_body_proposal,
    split_body_piggyback_instruction,
)
from mr_mem_aml.truespan.engine import StoredSB, TrueSpanStore
from mr_mem_aml.truespan.inspiration_trigger import (
    select_preturn_inspiration_piggyback,
    settle_inspiration_feedback,
)
from mr_mem_aml.truespan.security import (
    ForbiddenRequest,
    InvalidRequest,
    block_matches_tenant_and_scope,
    extract_explicit_user_id,
    should_enforce_shared_user_filter,
    span_matches_tenant_and_scope,
)
from mr_mem_aml.truespan.segmenter import presegment_messages

if TYPE_CHECKING:
    from mr_mem_aml.truespan.service import TrueSpanV41Service


def _sb_sort_key(gid: str) -> int:
    return int(gid[1:]) if gid[1:].isdigit() else 0


def snapshot_truespan_store(store: TrueSpanStore) -> TrueSpanStore:
    """Create an isolated read-only snapshot of a ``TrueSpanStore`` under ``_state_lock``."""
    snap = TrueSpanStore()
    snap.spans = list(store.spans)
    snap.span_by_id = dict(store.span_by_id)
    snap.sealed_span_ids = set(store.sealed_span_ids)
    snap.noop_span_ids = set(store.noop_span_ids)
    snap.span_assets = {
        sid: [dc_replace(a) for a in assets] for sid, assets in store.span_assets.items()
    }
    blocks_copy: list[StoredSB] = []
    for b in store.blocks:
        bc = StoredSB(
            global_id=b.global_id,
            session_id=b.session_id,
            spans=list(b.spans),
            text=b.text,
            timestamp=b.timestamp,
            standing=bool(b.standing),
            facets=list(b.facets),
            lifecycle=b.lifecycle,
            after=list(b.after),
            updates=list(b.updates),
            forgets=list(b.forgets),
            updated_by=list(b.updated_by),
            continued_by=list(b.continued_by),
            occurred_at_hint=b.occurred_at_hint,
            compile_profile=b.compile_profile,
            contradicts=list(b.contradicts),
            contradicted_by=list(b.contradicted_by),
        )
        blocks_copy.append(bc)
        snap.block_by_id[bc.global_id] = bc
    snap.blocks = blocks_copy
    return snap


def resolve_tenant_scope_filter_locked(
    service: TrueSpanV41Service,
    *,
    explicit_user_id: str | None,
    scope: str | None,
) -> tuple[dict[str, dict[str, str]] | None, bool, set[str] | None]:
    """Return ``(scope_index, enforce_user, allowed_sb_ids)`` under ``_state_lock``.

    ``allowed_sb_ids`` is ``None`` when no tenant/scope filter is active; otherwise it is the
    exact set of active non-forget block IDs owned by ``(explicit_user_id, scope)``.
    """
    need_idx = scope is not None or (
        service.tenant_isolation == "shared" and explicit_user_id is not None
    )
    if not need_idx:
        return None, False, None
    s_idx = service._read_scope_index_locked()
    enforce_user = should_enforce_shared_user_filter(
        service.tenant_isolation, explicit_user_id, s_idx
    )
    if not enforce_user and scope is None:
        return s_idx, False, None
    allowed_sbs = {
        b.global_id
        for b in service.runtime.store.blocks
        if b.lifecycle == "active"
        and not b.forgets
        and block_matches_tenant_and_scope(
            b,
            s_idx,
            user_id=explicit_user_id,
            scope=scope,
            enforce_user=enforce_user,
        )
    }
    return s_idx, enforce_user, allowed_sbs


def filter_store_by_scope(
    store: TrueSpanStore,
    scope_index: Mapping[str, Mapping[str, Any]],
    scope: str | None,
    *,
    user_id: str | None = None,
    enforce_user: bool = False,
) -> TrueSpanStore:
    """Return a shallow read-only `TrueSpanStore` view restricted to `(user_id, scope)`."""
    view = TrueSpanStore()
    vis_spans = [
        sp
        for sp in store.spans
        if span_matches_tenant_and_scope(
            sp.span_id,
            scope_index,
            user_id=user_id,
            scope=scope,
            enforce_user=enforce_user,
        )
    ]
    view.spans = vis_spans
    view.span_by_id = {sp.span_id: sp for sp in vis_spans}
    vis_blocks = [
        b
        for b in store.blocks
        if block_matches_tenant_and_scope(
            b,
            scope_index,
            user_id=user_id,
            scope=scope,
            enforce_user=enforce_user,
        )
    ]
    view.blocks = vis_blocks
    view.block_by_id = {b.global_id: b for b in vis_blocks}
    view.sealed_span_ids = {sid for sid in store.sealed_span_ids if sid in view.span_by_id}
    view.noop_span_ids = {sid for sid in store.noop_span_ids if sid in view.span_by_id}
    return view


def _extend_clean_ids(dst: list[str], raw: Any) -> None:
    if isinstance(raw, str):
        val = raw.strip()
        if val and val not in dst:
            dst.append(val)
    elif isinstance(raw, (list, tuple)):
        for elem in raw:
            if isinstance(elem, str):
                val = elem.strip()
                if val and val not in dst:
                    dst.append(val)


def extract_inspiration_settlement_ids(
    inline_proposal: Any,
    payload: Mapping[str, Any],
) -> tuple[list[str], list[str]]:
    consumed: list[str] = []
    dismissed: list[str] = []
    if inline_proposal is not None:
        try:
            parsed = parse_body_proposal(inline_proposal)
            _extend_clean_ids(consumed, parsed.consumed_inspiration_ids)
            _extend_clean_ids(dismissed, parsed.dismissed_inspiration_ids)
        except ValueError:
            if isinstance(inline_proposal, Mapping):
                _extend_clean_ids(consumed, inline_proposal.get("consumed_inspiration_ids"))
                _extend_clean_ids(dismissed, inline_proposal.get("dismissed_inspiration_ids"))

    _extend_clean_ids(consumed, payload.get("consumed_inspiration_ids"))
    _extend_clean_ids(dismissed, payload.get("dismissed_inspiration_ids"))
    return consumed, dismissed


def settle_inline_inspirations(
    service: TrueSpanV41Service,
    inline_proposal: Any,
    payload: Mapping[str, Any],
    *,
    allowed_sb_ids: AbstractSet[str] | None = None,
) -> dict[str, Any] | None:
    consumed_ids, dismissed_ids = service._extract_inspiration_settlement_ids(
        inline_proposal, payload
    )
    if not consumed_ids and not dismissed_ids:
        return None
    insp_store = service.get_inspiration_store()
    allowed_set = set(allowed_sb_ids) if allowed_sb_ids is not None else None
    dismissed_set = set(dismissed_ids)
    settled_dismissed = [
        settle_inspiration_feedback(
            insp_store,
            mid,
            "DISMISSED",
            reason="turn_proposal_dismissed",
            store=service.runtime.store,
            allowed_sb_ids=allowed_set,
        )
        for mid in dismissed_ids
    ]
    settled_consumed = [
        settle_inspiration_feedback(
            insp_store,
            mid,
            "CONSUMED",
            reason="turn_proposal_consumed",
            allowed_sb_ids=allowed_set,
        )
        for mid in consumed_ids
        if mid not in dismissed_set
    ]
    return {"consumed": settled_consumed, "dismissed": settled_dismissed}


def enforce_inspiration_access(
    payload: Mapping[str, Any],
    *,
    enforced_read_tier: str | None = None,
) -> None:
    if enforced_read_tier == "abstract_only" or bool(payload.get("disallow_raw_spans", False)):
        raise ForbiddenRequest(
            "forbidden: abstract_only / disallow_raw_spans cannot access inspirations"
        )


def _parse_scoped_inspiration_request(
    service: TrueSpanV41Service,
    payload: Mapping[str, Any],
    *,
    enforced_read_tier: str | None = None,
) -> tuple[str | None, str | None]:
    if not isinstance(payload, Mapping):
        raise InvalidRequest("JSON object required")
    service._enforce_inspiration_access(payload, enforced_read_tier=enforced_read_tier)
    explicit_user_id = extract_explicit_user_id(payload)
    raw_scope = payload.get("scope")
    if raw_scope is not None and not isinstance(raw_scope, str):
        raise InvalidRequest("scope must be a string")
    req_scope = raw_scope.strip() if isinstance(raw_scope, str) and raw_scope.strip() else None
    return explicit_user_id, req_scope


def _require_nonempty_str(payload: Mapping[str, Any], field: str) -> str:
    raw = payload.get(field)
    if not isinstance(raw, str) or not raw.strip():
        raise InvalidRequest(f"{field} must be a nonempty string")
    return raw.strip()


def _optional_as_of_str(payload: Mapping[str, Any]) -> str | None:
    raw = payload.get("as_of")
    return str(raw).strip() if isinstance(raw, str) and raw.strip() else None


def execute_reserve_inspiration(
    service: TrueSpanV41Service,
    payload: Mapping[str, Any],
    *,
    enforced_read_tier: str | None = None,
) -> dict[str, Any]:
    explicit_user_id, req_scope = _parse_scoped_inspiration_request(
        service, payload, enforced_read_tier=enforced_read_tier
    )
    wake_id = _require_nonempty_str(payload, "wake_id")
    raw_ttl = payload.get("lease_ttl_minutes", 30)
    if isinstance(raw_ttl, bool) or not isinstance(raw_ttl, int) or raw_ttl < 1:
        raise InvalidRequest("lease_ttl_minutes must be a positive integer")
    now_val = payload.get("now")
    as_of_str = _optional_as_of_str(payload)
    with service._state_lock:
        _, _, allowed_sb_ids = service._resolve_tenant_scope_filter_locked(
            explicit_user_id=explicit_user_id,
            scope=req_scope,
        )
        insp_store = service.get_inspiration_store()
        mat = insp_store.reserve_next(
            wake_id,
            now=now_val,
            lease_ttl_minutes=raw_ttl,
            store=service.runtime.store,
            as_of=as_of_str,
            allowed_sb_ids=allowed_sb_ids,
        )
        return {
            "ok": True,
            "material": mat.to_dict() if mat is not None else None,
        }


def execute_consume_inspiration(
    service: TrueSpanV41Service,
    payload: Mapping[str, Any],
    *,
    enforced_read_tier: str | None = None,
) -> dict[str, Any]:
    explicit_user_id, req_scope = _parse_scoped_inspiration_request(
        service, payload, enforced_read_tier=enforced_read_tier
    )
    wake_id = _require_nonempty_str(payload, "wake_id")
    now_val = payload.get("now")
    as_of_str = _optional_as_of_str(payload)
    verify_only = bool(payload.get("verify_only", False))
    with service._state_lock:
        _, _, allowed_sb_ids = service._resolve_tenant_scope_filter_locked(
            explicit_user_id=explicit_user_id,
            scope=req_scope,
        )
        insp_store = service.get_inspiration_store()
        detail = insp_store.consume_for_wake(
            wake_id,
            now=now_val,
            store=service.runtime.store,
            as_of=as_of_str,
            verify_only=verify_only,
            return_detail=True,
            allowed_sb_ids=allowed_sb_ids,
        )
        resp: dict[str, Any] = {
            "ok": True,
            "consumed": bool(detail["consumed"]),
            "valid": bool(detail.get("valid", detail["consumed"])),
            "invalidated_by_support": bool(detail["invalidated_by_support"]),
            "material_id": detail["material_id"],
            "status": detail["status"],
            "reason": detail["reason"],
        }
        if detail.get("rejected_material_id"):
            resp["rejected_material_id"] = detail["rejected_material_id"]
        return resp


def execute_release_inspiration(
    service: TrueSpanV41Service,
    payload: Mapping[str, Any],
    *,
    enforced_read_tier: str | None = None,
) -> dict[str, Any]:
    explicit_user_id, req_scope = _parse_scoped_inspiration_request(
        service, payload, enforced_read_tier=enforced_read_tier
    )
    wake_id = _require_nonempty_str(payload, "wake_id")
    with service._state_lock:
        _, _, allowed_sb_ids = service._resolve_tenant_scope_filter_locked(
            explicit_user_id=explicit_user_id,
            scope=req_scope,
        )
        insp_store = service.get_inspiration_store()
        mat_id = insp_store.release_for_wake(
            wake_id,
            allowed_sb_ids=allowed_sb_ids,
        )
        return {
            "ok": True,
            "material_id": mat_id,
        }


def execute_dismiss_inspiration(
    service: TrueSpanV41Service, payload: Mapping[str, Any], *, enforced_read_tier: str | None = None
) -> dict[str, Any]:
    explicit_user_id, req_scope = _parse_scoped_inspiration_request(
        service, payload, enforced_read_tier=enforced_read_tier
    )
    material_id = _require_nonempty_str(payload, "material_id")
    raw_reason = payload.get("reason")
    reason = raw_reason.strip() if isinstance(raw_reason, str) and raw_reason.strip() else "user_dismissed"
    raw_outcome = payload.get("outcome")
    if raw_outcome is not None and not isinstance(raw_outcome, str):
        raise InvalidRequest("outcome must be a string")
    outcome = "REJECTED_DERIVATION" if bool(payload.get("narrow_only", False)) else (
        raw_outcome.strip().upper() if isinstance(raw_outcome, str) and raw_outcome.strip() else "DISMISSED"
    )
    with service._state_lock:
        _, _, allowed_sb_ids = service._resolve_tenant_scope_filter_locked(
            explicit_user_id=explicit_user_id, scope=req_scope
        )
        try:
            res = settle_inspiration_feedback(
                service.get_inspiration_store(), material_id, outcome, reason=reason,
                store=service.runtime.store, now=payload.get("now"), allowed_sb_ids=allowed_sb_ids,
            )
        except ValueError as exc:
            raise InvalidRequest(str(exc)) from exc
        dismissed = bool(res.get("found") and res.get("dismissed"))
        out: dict[str, Any] = {
            "ok": True, "dismissed": dismissed,
            "pair_sig": str(res["pair_sig"]) if dismissed and res.get("pair_sig") else None,
            "rejected_recorded": bool(res.get("rejected_recorded", False)),
        }
        if res.get("derivation_rejection_id"):
            out["derivation_rejection_id"] = str(res["derivation_rejection_id"])
        return out


def execute_reopen_inspiration_rejection(
    service: TrueSpanV41Service, payload: Mapping[str, Any], *, enforced_read_tier: str | None = None
) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        raise InvalidRequest("JSON object required")
    enforce_inspiration_access(payload, enforced_read_tier=enforced_read_tier)
    rej_id = _require_nonempty_str(payload, "rejection_id")
    auth_ref = str(payload.get("authority_ref") or "user").strip() or "user"
    with service._state_lock:
        reopened = service.get_inspiration_store().reopen_derivation_rejection(
            rej_id, authority_ref=auth_ref, now=payload.get("now")
        )
        return {"ok": True, "reopened": reopened, "rejection_id": rej_id}


def _format_block_lines(store: TrueSpanStore, block_ids: AbstractSet[str]) -> list[str]:
    return [
        f"{gid}: {store.block_by_id[gid].text}"
        for gid in sorted(block_ids, key=_sb_sort_key)
        if gid in store.block_by_id
    ]


def _collect_turn_facets_locked(
    service: TrueSpanV41Service,
    allowed_sb_ids: AbstractSet[str] | None,
) -> list[str]:
    if allowed_sb_ids is None:
        return service.runtime.controlled_facets_for_prompt()
    scoped_facets: list[str] = list(getattr(service.runtime, "canonical_facets", ()) or ())
    seen_f = set(scoped_facets)
    for gid in sorted(allowed_sb_ids, key=_sb_sort_key):
        blk_f = service.runtime.store.block_by_id.get(gid)
        if blk_f is None:
            continue
        for fc in blk_f.facets:
            nf = service.runtime.normalize_facet_label(fc)
            if nf and nf not in seen_f:
                seen_f.add(nf)
                scoped_facets.append(nf)
    return scoped_facets


def _build_turn_cards(
    store: TrueSpanStore,
    open_ids: AbstractSet[str],
    rolled_ids: AbstractSet[str],
    woken_ids: AbstractSet[str],
    *,
    max_spans_per_sb: int,
    max_frontier: int,
    max_candidates: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    open_frontier_cards: list[dict[str, Any]] = []
    for gid in sorted(open_ids, key=_sb_sort_key):
        blk = store.block_by_id.get(gid)
        if blk is None:
            continue
        open_frontier_cards.append({
            "global_id": blk.global_id, "session_id": blk.session_id,
            "span_count": len(blk.spans), "max_spans": max_spans_per_sb,
            "facets": list(blk.facets), "text": blk.text,
        })
    open_frontier_cards = open_frontier_cards[-max(1, int(max_frontier)) :]

    ordered_woken_ids = sorted(rolled_ids | woken_ids, key=_sb_sort_key)
    wakeup_cards: list[dict[str, Any]] = []
    for gid in ordered_woken_ids[: max(1, int(max_candidates))]:
        blk = store.block_by_id.get(gid)
        if blk is None:
            continue
        wakeup_cards.append({
            "global_id": blk.global_id, "session_id": blk.session_id,
            "standing": bool(blk.standing), "rolled_over": gid in rolled_ids,
            "facets": list(blk.facets),
            "conflict_with": sorted(set(blk.contradicts) | set(blk.contradicted_by)),
            "text": blk.text,
        })
    return open_frontier_cards, wakeup_cards


def _select_turn_inspiration_locked(
    service: TrueSpanV41Service,
    *,
    query: str,
    scope: str | None,
    eff_uid: str | None,
    enforce_user: bool,
    as_of: str | None,
    query_sb_z_scores: np.ndarray | None,
    matched_sb_ids: Sequence[str],
    allowed_sb_ids: set[str] | None,
) -> dict[str, str] | None:
    insp_store = service.get_inspiration_store()
    pending_recs = insp_store.list_materials(
        statuses=("PENDING",),
        allowed_sb_ids=allowed_sb_ids,
    )
    need_forest = any(bool(r.anchor_tree_ids) for r in pending_recs)
    forest = None
    matched_trees: list[str] = []
    ro_for_insp = service.runtime.readout() if service.runtime.store.blocks else None
    if need_forest and service.runtime.store.blocks and ro_for_insp is not None:
        pre_vecs = {
            b.global_id: ro_for_insp.v_sbs[bi]
            for bi, b in enumerate(service.runtime.store.blocks)
            if bi < len(ro_for_insp.v_sbs)
            and (allowed_sb_ids is None or b.global_id in allowed_sb_ids)
        }
        forest = service.get_or_build_project_forest(
            profile_mode=service._default_tree_profile_mode(scope),
            scope=scope, user_id=(eff_uid if enforce_user else None),
            as_of=as_of, precomputed_sb_vecs=pre_vecs,
        )
        for mid in matched_sb_ids:
            if allowed_sb_ids is not None and mid not in allowed_sb_ids:
                continue
            for tid in forest.sb_to_tree_ids.get(mid, ()):
                if tid not in matched_trees:
                    matched_trees.append(tid)
    mat, _ = select_preturn_inspiration_piggyback(
        query.strip(), inspiration_store=insp_store, store=service.runtime.store,
        readout=ro_for_insp, project_forest=forest, matched_tree_ids=matched_trees,
        query_sb_z_scores=query_sb_z_scores, as_of=as_of, allowed_sb_ids=allowed_sb_ids,
    )
    return mat.to_dict() if mat is not None else None


def build_turn_proposal_context_locked(
    service: TrueSpanV41Service,
    *,
    user_id: str,
    session_id: str,
    query: str,
    resolved: CompileProfile,
    max_frontier: int = 3,
    max_candidates: int = 5,
    include_inspiration_piggyback: bool = False,
    as_of: str | None = None,
    query_sb_z_scores: np.ndarray | None = None,
    matched_sb_ids: Sequence[str] = (),
    scope: str | None = None,
    explicit_user_id: str | None = None,
) -> dict[str, Any]:
    engine_profile = "work" if resolved is CompileProfile.WORK else "companion"
    eff_uid = explicit_user_id
    if eff_uid is None and isinstance(user_id, str):
        stripped_uid = user_id.strip()
        if stripped_uid and stripped_uid != "default":
            eff_uid = stripped_uid
    s_idx, enforce_user, allowed_sb_ids = service._resolve_tenant_scope_filter_locked(
        explicit_user_id=eff_uid,
        scope=scope,
    )
    is_filtered = allowed_sb_ids is not None
    store = service.runtime.store

    open_lines, open_ids, rolled_lines, rolled_ids = service.runtime._partition_frontier_blocks(
        session_id
    )
    if is_filtered:
        assert allowed_sb_ids is not None
        open_ids = {gid for gid in open_ids if gid in allowed_sb_ids}
        rolled_ids = {gid for gid in rolled_ids if gid in allowed_sb_ids}
        open_lines = _format_block_lines(store, open_ids)
        rolled_lines = _format_block_lines(store, rolled_ids)

    probe_spans = (
        presegment_messages(
            [
                {
                    "session_id": session_id,
                    "role": "user",
                    "speaker": "User",
                    "content": query.strip(),
                }
            ],
            start_msg_idx=service.runtime.next_msg_idx,
        )
        if query.strip()
        else []
    )
    pending_spans = service.runtime._pending_frontier_spans(session_id)
    if is_filtered:
        pending_spans = [
            sp
            for sp in pending_spans
            if span_matches_tenant_and_scope(
                sp.span_id,
                s_idx,
                user_id=eff_uid,
                scope=scope,
                enforce_user=enforce_user,
            )
        ]
    anaph_ctx = [sp.full_text for sp in pending_spans[-2:]] + (open_lines[-1:] or rolled_lines[-1:])
    exclude_ids = set(open_ids | rolled_ids)
    if is_filtered:
        assert allowed_sb_ids is not None
        exclude_ids.update(
            b.global_id for b in store.blocks if b.global_id not in allowed_sb_ids
        )
    woken_lines, woken_ids = service.runtime.wakeup_historical_candidates(
        probe_spans,
        exclude_ids=exclude_ids,
        anaphora_context=anaph_ctx,
    )
    if is_filtered:
        assert allowed_sb_ids is not None
        woken_ids = {gid for gid in woken_ids if gid in allowed_sb_ids}
        woken_lines = _format_block_lines(store, woken_ids)

    combined_woken_lines = rolled_lines + woken_lines
    canonical_facets = _collect_turn_facets_locked(service, allowed_sb_ids)
    open_frontier_cards, wakeup_cards = _build_turn_cards(
        store,
        open_ids,
        rolled_ids,
        woken_ids,
        max_spans_per_sb=service.max_spans_per_sb,
        max_frontier=max_frontier,
        max_candidates=max_candidates,
    )

    selected_insp: dict[str, str] | None = None
    if include_inspiration_piggyback:
        selected_insp = _select_turn_inspiration_locked(
            service,
            query=query,
            scope=scope,
            eff_uid=eff_uid,
            enforce_user=enforce_user,
            as_of=as_of,
            query_sb_z_scores=query_sb_z_scores,
            matched_sb_ids=matched_sb_ids,
            allowed_sb_ids=allowed_sb_ids,
        )

    instruction = build_body_piggyback_instruction(
        engine_profile,
        open_lines[-max(1, int(max_frontier)) :],
        combined_woken_lines[: max(1, int(max_candidates))],
        canonical_facets=canonical_facets,
        inspiration_candidate=selected_insp,
        max_frontier_items=max(1, int(max_frontier)),
        max_candidate_items=max(1, int(max_candidates)),
    )
    static_prefix, dynamic_tail = split_body_piggyback_instruction(instruction)
    ctx_out: dict[str, Any] = {
        "engine_mode": "truespan_v41",
        "user_id": user_id,
        "session_id": session_id,
        "compile_profile": resolved.value,
        "next_msg_idx": int(service.runtime.next_msg_idx),
        "open_frontier": open_frontier_cards,
        "wakeup_candidates": wakeup_cards,
        "canonical_facets": list(canonical_facets),
        "body_piggyback_instruction": instruction,
        "body_piggyback_static_prefix": static_prefix,
        "body_piggyback_dynamic_tail": dynamic_tail,
    }
    if include_inspiration_piggyback:
        ctx_out["inspiration_piggyback"] = selected_insp
    return ctx_out


def execute_prepare_turn_context(
    service: TrueSpanV41Service,
    payload: Mapping[str, Any],
) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        raise ValueError("JSON object required")
    explicit_user_id = extract_explicit_user_id(payload)
    user_id = explicit_user_id or "default"
    session_id = str(payload.get("session_id") or "default").strip() or "default"
    query = str(payload.get("query") or payload.get("message") or "").strip()
    req_profile = payload.get("compile_profile")
    if req_profile is not None and not isinstance(req_profile, str):
        raise ValueError("compile_profile must be a string")
    raw_scope = payload.get("scope")
    if raw_scope is not None and not isinstance(raw_scope, str):
        raise InvalidRequest("scope must be a string")
    scope = raw_scope.strip() if isinstance(raw_scope, str) and raw_scope.strip() else None
    resolved = service._resolve_profile(
        user_id=user_id, request_override=req_profile, scope=scope
    )
    max_frontier = int(payload.get("max_frontier") or 3)
    max_candidates = int(payload.get("max_candidates") or 5)
    include_insp = bool(payload.get("include_inspiration_piggyback", False))
    as_of_raw = payload.get("as_of")
    as_of = str(as_of_raw).strip() if as_of_raw is not None and str(as_of_raw).strip() else None
    with service._state_lock:
        return service._build_turn_proposal_context_locked(
            user_id=user_id,
            session_id=session_id,
            query=query,
            resolved=resolved,
            max_frontier=max_frontier,
            max_candidates=max_candidates,
            include_inspiration_piggyback=include_insp,
            as_of=as_of,
            scope=scope,
            explicit_user_id=explicit_user_id,
        )
