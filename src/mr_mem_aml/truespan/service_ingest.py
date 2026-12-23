"""Stateful online write/ingest orchestration (`add`) for TrueSpanV41Service."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from dataclasses import replace as dc_replace
from typing import TYPE_CHECKING, Any

from mr_mem.contracts.compile_profile import CompileProfile
from mr_mem_aml.truespan.body_proposal import (
    ADMISSION_PATH_FALLBACK,
    ADMISSION_PATH_FAST,
    ADMISSION_PATH_REPAIRED,
    admit_or_fallback,
)
from mr_mem_aml.truespan.contract import (
    CompiledSB,
    close_orphan_assistant_evidence,
    extract_noop_span_ids,
    parse_and_lock_window,
)
from mr_mem_aml.truespan.defer_compile import (
    fast_persist_deferred_spans,
    lookup_window_span_coords,
    parse_defer_compile_flag,
)
from mr_mem_aml.truespan.engine import SpanAssetRef, normalize_span_asset
from mr_mem_aml.truespan.epistemic_classifier import (
    add_epistemic_keys_to_window_canon,
    has_explicit_epistemic_payload,
    record_window_epistemic_and_evolution,
)
from mr_mem_aml.truespan.memory_metabolism import (
    add_provenance_keys_to_window_canon,
    has_explicit_provenance_payload,
    has_provisional_span_overlap,
    record_window_provenance_and_standing,
)
from mr_mem_aml.truespan.security import (
    InvalidRequest,
    extract_explicit_user_id,
    redact_pii_text,
    redact_secrets,
    scrub_ingest_payload,
    span_matches_tenant_and_scope,
)
from mr_mem_aml.truespan.segmenter import Span, presegment_messages
from mr_mem_aml.truespan.service_compile import (
    extract_inline_governance_ops,
    renumber_spans,
    span_dedup_key,
)
from mr_mem_aml.truespan.tenant_pool import extract_tenant_id

if TYPE_CHECKING:
    from mr_mem_aml.truespan.service import TrueSpanV41Service


@dataclass(frozen=True)
class _AddRequest:
    payload: Mapping[str, Any]
    explicit_user_id: str | None
    user_id: str
    scope: str | None
    session_id: str
    resolved: CompileProfile
    engine_profile: str
    eff_domain: str
    doc_mode: str | None
    raw_compiler_override: Any
    inline_proposal: Any
    facets: list[str]
    contradicts: list[str]
    occurred_at_hint: str | None
    messages: list[dict[str, Any]]
    explicit_sk: dict[int, str]
    attachments_by_idx: dict[int, list[dict[str, Any]]]
    inline_gov_ops: list[dict[str, Any]]
    win_sha: str


@dataclass
class _CompilePlan:
    spans: list[Span]
    compiled_sbs: list[CompiledSB] = field(default_factory=list)
    noop_sids: list[str] = field(default_factory=list)
    raw_out: str = ""
    compiler_used: str = "deterministic"
    admission_path: str = ADMISSION_PATH_FALLBACK
    compiler_llm_calls: int = 0
    fallback_reason: str | None = None
    fallback_violations: list[str] = field(default_factory=list)
    repaired_block_ids: list[str] = field(default_factory=list)
    need_online_llm: bool = False
    online_prep: dict[str, Any] | None = None


def _compute_add_window_sha256(req: _AddRequest) -> str:
    req_sha_override = req.payload.get("window_sha256")
    if req_sha_override is not None and str(req_sha_override).strip():
        return str(req_sha_override).strip()
    canon_obj: dict[str, Any] = {
        "user_id": req.user_id,
        "session_id": req.session_id,
        "compile_profile": req.resolved.value,
        "request_id": req.payload.get("request_id"),
        "doc_mode": req.doc_mode,
        "messages": req.messages,
    }
    if req.attachments_by_idx:
        canon_obj["attachments"] = req.attachments_by_idx
    if req.scope is not None:
        canon_obj["scope"] = req.scope
    if req.contradicts:
        canon_obj["contradicts"] = sorted(set(req.contradicts))
    if req.facets:
        canon_obj["facets"] = sorted(set(req.facets))
    if req.occurred_at_hint is not None:
        canon_obj["occurred_at_hint"] = req.occurred_at_hint
    if req.inline_gov_ops:
        canon_obj["inline_governance_ops"] = req.inline_gov_ops
    elif req.payload.get("request_id") is None and isinstance(req.inline_proposal, Mapping):
        canon_obj["inline_proposal"] = req.inline_proposal
    add_epistemic_keys_to_window_canon(canon_obj, req.payload)
    add_provenance_keys_to_window_canon(canon_obj, req.payload)
    canon = json.dumps(canon_obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def _parse_add_request(
    service: TrueSpanV41Service,
    payload: Mapping[str, Any],
    *,
    _already_scrubbed: bool,
) -> _AddRequest:
    if not _already_scrubbed:
        payload = scrub_ingest_payload(
            payload,
            ingest_mode=service.privacy.ingest_mode,
            reject_on_secret=service.privacy.reject_on_secret,
        )
    explicit_user_id = extract_explicit_user_id(payload)
    user_id = extract_tenant_id(payload, tenant_isolation=service.tenant_isolation)
    raw_scope = payload.get("scope")
    if raw_scope is not None and not isinstance(raw_scope, str):
        raise InvalidRequest("scope must be a string")
    scope = raw_scope.strip() if isinstance(raw_scope, str) and raw_scope.strip() else None
    session_id = str(payload.get("session_id") or "default").strip() or "default"
    req_profile = payload.get("compile_profile")
    if req_profile is not None and not isinstance(req_profile, str):
        raise ValueError("compile_profile must be a string")
    resolved = service._resolve_profile(
        user_id=user_id, request_override=req_profile, scope=scope
    )
    engine_profile = "work" if resolved is CompileProfile.WORK else "companion"
    eff_domain = "rd" if resolved is CompileProfile.WORK else "chat"
    doc_mode = str(payload.get("doc_mode") or "").strip() or None
    inline_proposal = payload.get("inline_proposal")
    facets = [str(f).strip() for f in (payload.get("facets") or ()) if str(f).strip()]
    contradicts = [str(c).strip() for c in (payload.get("contradicts") or ()) if str(c).strip()]
    occurred_at_hint_raw = payload.get("occurred_at_hint")
    occurred_at_hint = (
        str(occurred_at_hint_raw).strip() or None if occurred_at_hint_raw is not None else None
    )
    messages, explicit_sk, attachments_by_idx = service._normalize_add_messages(
        payload, session_id=session_id
    )
    inline_gov_ops = extract_inline_governance_ops(inline_proposal)
    req = _AddRequest(
        payload=payload,
        explicit_user_id=explicit_user_id,
        user_id=user_id,
        scope=scope,
        session_id=session_id,
        resolved=resolved,
        engine_profile=engine_profile,
        eff_domain=eff_domain,
        doc_mode=doc_mode,
        raw_compiler_override=payload.get("raw_compiler_output"),
        inline_proposal=inline_proposal,
        facets=facets,
        contradicts=contradicts,
        occurred_at_hint=occurred_at_hint,
        messages=messages,
        explicit_sk=explicit_sk,
        attachments_by_idx=attachments_by_idx,
        inline_gov_ops=inline_gov_ops,
        win_sha="",
    )
    return dc_replace(req, win_sha=_compute_add_window_sha256(req))


def _check_idempotent_replay_locked(
    service: TrueSpanV41Service,
    req: _AddRequest,
) -> dict[str, Any] | None:
    conn = service.repo._connect()
    try:
        row = conn.execute(
            "SELECT window_id, touched_sb_ids_json, span_count FROM window_commits WHERE window_sha256 = ?;",
            (req.win_sha,),
        ).fetchone()
    finally:
        conn.close()
    if row is None:
        return None
    service._proposal_telemetry["idempotent_hits"] += 1
    wid_rep = str(row["window_id"])
    rep_sids, rep_msg_range = lookup_window_span_coords(service.repo, wid_rep)
    return {
        "status": "duplicate_replayed",
        "idempotent_hit": True,
        "deferred_compile": False,
        "engine_mode": "truespan_v41",
        "admission_path": "idempotent_replay",
        "compiler_llm_calls": 0,
        "fallback_reason": None,
        "user_id": req.user_id,
        "session_id": req.session_id,
        "compile_profile": req.resolved.value,
        "window_id": wid_rep,
        "window_sha256": req.win_sha,
        "span_count": int(row["span_count"]),
        "span_ids": rep_sids,
        "msg_range": rep_msg_range,
        "deduped_span_count": 0,
        "touched_ids": json.loads(row["touched_sb_ids_json"]),
    }


def _dedup_batch_spans_locked(
    service: TrueSpanV41Service,
    req: _AddRequest,
    *,
    spans: list[Span],
    orig_rel_by_sid: dict[str, int],
    start_idx: int,
    s_idx_add: dict[str, dict[str, str]] | None,
    enforce_user_add: bool,
    allowed_sb_ids_add: set[str] | None,
) -> tuple[list[Span], dict[str, int], int, list[str], dict[str, Any] | None]:
    skip_span_dedup = bool(req.payload.get("skip_span_dedup", False))
    if not (service.span_dedup_enabled and not skip_span_dedup and spans):
        return spans, orig_rel_by_sid, 0, [], None

    existing_dedup = service._get_span_dedup_index_locked()
    seen_in_batch: set[tuple[str, str, str]] = set()
    kept_raw: list[Span] = []
    deduped_span_count = 0
    deduped_existing_span_ids: list[str] = []
    filter_active = enforce_user_add or req.scope is not None

    prov_override = has_explicit_provenance_payload(req.payload)
    for sp in spans:
        dkey = span_dedup_key(sp.session_id, sp.role, sp.full_text)
        existing_sid = existing_dedup.get(dkey)
        if existing_sid is not None and (
            not filter_active
            or span_matches_tenant_and_scope(existing_sid, s_idx_add, user_id=req.explicit_user_id, scope=req.scope, enforce_user=enforce_user_add)
        ) and not prov_override and not has_provisional_span_overlap(service, (existing_sid,)):
            deduped_span_count += 1
            if existing_sid not in deduped_existing_span_ids:
                deduped_existing_span_ids.append(existing_sid)
            continue
        if dkey in seen_in_batch:
            deduped_span_count += 1
            continue
        seen_in_batch.add(dkey)
        kept_raw.append(sp)

    if deduped_span_count == 0:
        return spans, orig_rel_by_sid, 0, [], None

    has_gov_mutation = bool(req.contradicts or req.facets or req.inline_gov_ops or has_explicit_epistemic_payload(req.payload) or has_explicit_provenance_payload(req.payload) or has_provisional_span_overlap(service, deduped_existing_span_ids))
    if not kept_raw and has_gov_mutation:
        # Do not swallow explicit conflict/facet/governance mutations via span dedup
        return spans, orig_rel_by_sid, 0, [], None

    service._proposal_telemetry["deduped_spans_total"] += deduped_span_count
    if not kept_raw:
        service._proposal_telemetry["span_dedup_hits"] += 1
        service._proposal_telemetry["idempotent_hits"] += 1
        insp_settlement = service._settle_inline_inspirations(
            req.inline_proposal, req.payload, allowed_sb_ids=allowed_sb_ids_add
        )
        skip_resp: dict[str, Any] = {
            "status": "duplicate_replayed",
            "idempotent_hit": True,
            "span_dedup_hit": True,
            "deduped_span_count": deduped_span_count,
            "deduped_existing_span_ids": deduped_existing_span_ids,
            "engine_mode": "truespan_v41",
            "compiler_used": "none",
            "admission_path": "span_dedup_skip",
            "compiler_llm_calls": 0,
            "fallback_reason": None,
            "user_id": req.user_id,
            "session_id": req.session_id,
            "compile_profile": req.resolved.value,
            "window_id": "",
            "window_sha256": req.win_sha,
            "span_count": 0,
            "touched_ids": [],
            "active_sbs_total": sum(
                1 for b in service.runtime.store.blocks if b.lifecycle == "active"
            ),
        }
        if insp_settlement is not None:
            skip_resp["inspiration_settlement"] = insp_settlement
        return spans, orig_rel_by_sid, deduped_span_count, deduped_existing_span_ids, skip_resp

    service._proposal_telemetry["span_dedup_partial_hits"] += 1
    kept_orig_rels = [orig_rel_by_sid.get(sp.span_id, sp.msg_idx - start_idx) for sp in kept_raw]
    renumbered = renumber_spans(kept_raw, start_msg_idx=start_idx)
    new_orig_rel = {sp.span_id: rel_i for sp, rel_i in zip(renumbered, kept_orig_rels, strict=True)}
    return renumbered, new_orig_rel, deduped_span_count, deduped_existing_span_ids, None


def _collect_batch_frontier_locked(
    service: TrueSpanV41Service,
    req: _AddRequest,
    *,
    sessions_in_batch: list[str],
    s_idx_add: dict[str, dict[str, str]] | None,
    enforce_user_add: bool,
    allowed_sb_ids_add: set[str] | None,
) -> tuple[set[str], list[Span], set[str]]:
    frontier_ids_set: set[str] = set()
    pending_spans: list[Span] = []
    for sess_i in sessions_in_batch:
        _, f_ids, _, _ = service.runtime._partition_frontier_blocks(sess_i)
        frontier_ids_set.update(f_ids)
        pending_spans.extend(service.runtime._pending_frontier_spans(sess_i))
    all_visible_prior_ids = {
        b.global_id for b in service.runtime.store.blocks if b.lifecycle == "active"
    }
    if allowed_sb_ids_add is not None:
        frontier_ids_set &= allowed_sb_ids_add
        all_visible_prior_ids &= allowed_sb_ids_add
        pending_spans = [
            sp
            for sp in pending_spans
            if span_matches_tenant_and_scope(
                sp.span_id,
                s_idx_add,
                user_id=req.explicit_user_id,
                scope=req.scope,
                enforce_user=enforce_user_add,
            )
        ]
    return frontier_ids_set, pending_spans, all_visible_prior_ids


def _select_compilation_plan_locked(
    service: TrueSpanV41Service,
    req: _AddRequest,
    *,
    spans: list[Span],
    frontier_ids_set: set[str],
    pending_spans: list[Span],
    all_visible_prior_ids: set[str],
) -> _CompilePlan:
    if isinstance(req.raw_compiler_override, str) and req.raw_compiler_override.strip():
        raw_out = req.raw_compiler_override
        compiled_sbs, _ = parse_and_lock_window(
            raw_out,
            spans,
            prior_step_ids=all_visible_prior_ids,
            open_frontier_ids=frontier_ids_set,
            pending_frontier_spans=pending_spans,
            domain=req.eff_domain,
            compile_profile=req.engine_profile,
            allow_final_retry_numeric_scrub=True,
            max_asst_bound_ratio=(0.95 if req.engine_profile == "work" else 0.85),
            max_spans_per_sb=service.max_spans_per_sb,
            auto_close_orphan_evidence=False,
        )
        noop_sids = extract_noop_span_ids(raw_out, spans)
        compiled_sbs = close_orphan_assistant_evidence(
            list(pending_spans) + list(spans),
            compiled_sbs,
            noop_sids,
            domain=req.eff_domain,
            max_spans_per_sb=service.max_spans_per_sb,
        )
        service._proposal_telemetry["override"] += 1
        return _CompilePlan(
            spans=spans,
            compiled_sbs=compiled_sbs,
            noop_sids=list(noop_sids),
            raw_out=raw_out,
            compiler_used="override",
            admission_path="override",
        )

    adm = admit_or_fallback(
        req.inline_proposal,
        spans,
        prior_step_ids=all_visible_prior_ids,
        open_frontier_ids=frontier_ids_set,
        pending_frontier_spans=pending_spans,
        existing_blocks_by_id=service.runtime.store.block_by_id,
        domain=req.eff_domain,
        compile_profile=req.engine_profile,
        max_spans_per_sb=service.max_spans_per_sb,
    )
    if adm.admitted and adm.admission_path in (ADMISSION_PATH_FAST, ADMISSION_PATH_REPAIRED):
        service._proposal_telemetry[adm.admission_path] += 1
        return _CompilePlan(
            spans=spans,
            compiled_sbs=adm.compiled_sbs,
            noop_sids=list(adm.noop_span_ids),
            raw_out=adm.raw_wire_output,
            compiler_used="body_inline",
            admission_path=adm.admission_path,
            repaired_block_ids=list(adm.repaired_block_ids),
        )

    fallback_reason = adm.fallback_reason or "no_inline_proposal"
    fallback_violations = list(adm.violations)
    service._proposal_telemetry["compiler_fallback"] += 1
    service._record_fallback_reason(fallback_reason)
    if service.add_fallback_mode == "online_llm" and service.compile_fn is not None:
        service.runtime.compile_profile = req.engine_profile
        service.runtime.domain = req.eff_domain
        online_prep = service.runtime.prepare_micro_window(
            req.messages, doc_mode=req.doc_mode, presegmented_spans=spans
        )
        prep_spans = list(online_prep["spans"])
        service._in_flight_max_msg_idx = max(
            service._in_flight_max_msg_idx, max((sp.msg_idx for sp in prep_spans), default=0)
        )
        return _CompilePlan(
            spans=prep_spans,
            compiler_used="online_llm",
            admission_path=ADMISSION_PATH_FALLBACK,
            fallback_reason=fallback_reason,
            fallback_violations=fallback_violations,
            need_online_llm=True,
            online_prep=online_prep,
        )

    safe_contradicts = [c for c in req.contradicts if c in all_visible_prior_ids]
    compiled_sbs, det_noops, raw_out = service._deterministic_compile_blocks(
        spans, session_id=req.session_id, resolved_profile=req.resolved,
        frontier_ids=sorted(frontier_ids_set), contradicts=safe_contradicts,
        occurred_at_hint=req.occurred_at_hint, facets=req.facets,
    )
    return _CompilePlan(
        spans=spans,
        compiled_sbs=compiled_sbs,
        noop_sids=list(det_noops),
        raw_out=raw_out,
        compiler_used="deterministic",
        admission_path=ADMISSION_PATH_FALLBACK,
        fallback_reason=fallback_reason,
        fallback_violations=fallback_violations,
    )


def _build_span_assets_by_sid(
    spans: Sequence[Span],
    orig_rel_by_sid: Mapping[str, int],
    start_idx: int,
    attachments_by_idx: Mapping[int, list[dict[str, Any]]],
) -> dict[str, list[SpanAssetRef]]:
    if not attachments_by_idx or not spans:
        return {}
    span_assets_by_sid: dict[str, list[SpanAssetRef]] = {}
    for sp in spans:
        rel_idx = orig_rel_by_sid.get(sp.span_id, sp.msg_idx - start_idx)
        att_list = attachments_by_idx.get(rel_idx)
        if not att_list:
            continue
        refs_for_sp = [
            normalize_span_asset(sp.span_id, att, default_ord=a_ord)
            for a_ord, att in enumerate(att_list)
            if att.get("part_idx") is None or int(att["part_idx"]) == sp.part_idx
        ]
        if refs_for_sp:
            span_assets_by_sid[sp.span_id] = refs_for_sp
    return span_assets_by_sid


def _normalize_compiled_facets_locked(
    service: TrueSpanV41Service,
    compiled_sbs: Sequence[CompiledSB],
) -> None:
    for cb in compiled_sbs:
        if not cb.facets:
            continue
        normed: list[str] = []
        for fc in cb.facets:
            nf = service.runtime.normalize_facet_label(fc)
            if nf and nf not in normed:
                normed.append(nf)
        cb.facets = normed


def _build_add_response(
    req: _AddRequest,
    plan: _CompilePlan,
    commit_res: Mapping[str, Any],
    *,
    active_sbs_total: int,
    deduped_span_count: int,
    deduped_existing_span_ids: list[str],
    insp_settlement: dict[str, Any] | None,
) -> dict[str, Any]:
    resp: dict[str, Any] = {
        "status": "committed",
        "idempotent_hit": bool(commit_res["idempotent_hit"]),
        "deferred_compile": False,
        "engine_mode": "truespan_v41",
        "compiler_used": plan.compiler_used,
        "admission_path": plan.admission_path,
        "compiler_llm_calls": plan.compiler_llm_calls,
        "fallback_reason": plan.fallback_reason,
        "user_id": req.user_id,
        "session_id": req.session_id,
        "compile_profile": req.resolved.value,
        "window_id": commit_res["window_id"],
        "window_sha256": commit_res["window_sha256"],
        "span_count": len(plan.spans),
        "span_ids": [sp.span_id for sp in plan.spans],
        "msg_range": [plan.spans[0].msg_id, plan.spans[-1].msg_id] if plan.spans else [],
        "deduped_span_count": deduped_span_count,
        "source_kinds": [sp.source_kind for sp in plan.spans],
        "touched_ids": commit_res["touched_ids"],
        "active_sbs_total": active_sbs_total,
    }
    orig_sk_meta = [
        {
            "msg_index": idx,
            "original_source_kind": m["meta"]["original_source_kind"],
            "mapped_source_kind": m.get("source_kind", "user_authored"),
        }
        for idx, m in enumerate(req.messages)
        if isinstance(m.get("meta"), Mapping) and m["meta"].get("original_source_kind")
    ]
    if orig_sk_meta:
        resp["source_kind_metadata"] = orig_sk_meta
    if deduped_span_count > 0:
        resp["span_dedup_partial"] = True
        if deduped_existing_span_ids:
            resp["deduped_existing_span_ids"] = deduped_existing_span_ids
    if plan.repaired_block_ids:
        resp["repaired_block_ids"] = plan.repaired_block_ids
    if plan.fallback_violations:
        resp["fallback_violations"] = plan.fallback_violations
    if insp_settlement is not None:
        resp["inspiration_settlement"] = insp_settlement
    return resp


def _commit_add_window_locked(
    service: TrueSpanV41Service,
    req: _AddRequest,
    plan: _CompilePlan,
    *,
    orig_rel_by_sid: Mapping[str, int],
    start_idx: int,
    sessions_in_batch: list[str],
    deduped_span_count: int,
    deduped_existing_span_ids: list[str],
) -> dict[str, Any]:
    service._in_flight_max_msg_idx = 0
    if plan.compiler_llm_calls > 0:
        service._proposal_telemetry["compiler_llm_calls"] += plan.compiler_llm_calls

    _normalize_compiled_facets_locked(service, plan.compiled_sbs)
    _, _, allowed_sb_ids_pre = service._resolve_tenant_scope_filter_locked(explicit_user_id=req.explicit_user_id, scope=req.scope)
    service.runtime.resolve_orphan_self_forgets(plan.compiled_sbs, plan.spans, allowed_prior_ids=allowed_sb_ids_pre)
    span_assets_by_sid = _build_span_assets_by_sid(
        plan.spans, orig_rel_by_sid, start_idx, req.attachments_by_idx
    )
    safe_raw_out = redact_secrets(plan.raw_out)
    if service.privacy.ingest_mode == "strict_pii":
        safe_raw_out = redact_pii_text(safe_raw_out)

    commit_res = service.repo.commit_window(
        service.runtime.store, plan.spans, plan.compiled_sbs,
        noop_span_ids=list(plan.noop_sids), window_sha256=req.win_sha, mode="dynamic",
        compile_profile=req.engine_profile, raw_compiler_response=safe_raw_out,
        max_cumulative_spans=service.max_spans_per_sb, encode_fn=service.encode_fn,
        span_assets=span_assets_by_sid or None, origin_tenant=req.user_id,
    )
    record_window_epistemic_and_evolution(
        service.runtime.store, service.get_epistemic_store(), touched_ids=commit_res["touched_ids"],
        compiled_sbs=plan.compiled_sbs, payload=req.payload, inline_proposal=req.inline_proposal, allowed_sb_ids=allowed_sb_ids_pre,
    )
    record_window_provenance_and_standing(
        service.runtime.store, service.get_metabolism_store(), touched_ids=commit_res["touched_ids"],
        compiled_sbs=plan.compiled_sbs, payload=req.payload, inline_proposal=req.inline_proposal, allowed_sb_ids=allowed_sb_ids_pre,
    )
    s_idx_after: dict[str, dict[str, str]] | None = None
    if plan.spans:
        service._register_spans_in_dedup_index_locked(plan.spans)
        with service.repo.write_transaction() as scope_conn:
            s_idx = service.repo.read_scope_index(scope_conn)
            for sp in plan.spans:
                s_idx[sp.span_id] = {"u": req.user_id, "sc": req.scope or ""}
            service.repo.write_scope_index(scope_conn, s_idx)
            s_idx_after = s_idx
        service.runtime.next_msg_idx = max(service.runtime.next_msg_idx, max(sp.msg_idx for sp in plan.spans) + 1)
        for sp in plan.spans:
            service.runtime._session_last_msg_idx[sp.session_id] = max(service.runtime._session_last_msg_idx.get(sp.session_id, 0), sp.msg_idx)
    service.repo.save_runtime_state(service.runtime, sync_store=False, touched_sessions=sessions_in_batch)
    service.bump_tree_gen(new_sb_ids=commit_res["touched_ids"], scope_index=s_idx_after)

    _, _, allowed_sb_ids_post = service._resolve_tenant_scope_filter_locked(
        explicit_user_id=req.explicit_user_id, scope=req.scope
    )
    insp_settlement = service._settle_inline_inspirations(
        req.inline_proposal, req.payload, allowed_sb_ids=allowed_sb_ids_post
    )
    active_total = sum(1 for b in service.runtime.store.blocks if b.lifecycle == "active")
    return _build_add_response(
        req,
        plan,
        commit_res,
        active_sbs_total=active_total,
        deduped_span_count=deduped_span_count,
        deduped_existing_span_ids=deduped_existing_span_ids,
        insp_settlement=insp_settlement,
    )


def execute_service_add(
    service: TrueSpanV41Service,
    payload: Mapping[str, Any],
    *,
    defer_compile: bool = False,
    _already_scrubbed: bool = False,
) -> dict[str, Any]:
    """Execute POST /v1/memory/add & MCP memory_add with WAL idempotency & unlocked LLM I/O."""
    if not isinstance(payload, Mapping):
        raise InvalidRequest("JSON object required")
    eff_defer_compile = parse_defer_compile_flag(payload, defer_compile)
    req = _parse_add_request(service, payload, _already_scrubbed=_already_scrubbed)

    if eff_defer_compile:
        return fast_persist_deferred_spans(
            service, user_id=req.user_id, scope=req.scope, session_id=req.session_id,
            resolved=req.resolved, engine_profile=req.engine_profile, eff_domain=req.eff_domain,
            doc_mode=req.doc_mode, messages=req.messages, explicit_sk=req.explicit_sk,
            attachments_by_idx=req.attachments_by_idx, win_sha=req.win_sha, facets=req.facets,
            contradicts=req.contradicts, occurred_at_hint=req.occurred_at_hint,
            inline_proposal=req.inline_proposal, payload=req.payload,
        )

    # Serialize online compilation windows via _compile_lock while releasing _state_lock
    # across outbound LLM requests so concurrent search() and sleep() are never blocked.
    with service._compile_lock:
        with service._state_lock:
            service._proposal_telemetry["total_adds"] += 1
            replay = _check_idempotent_replay_locked(service, req)
            if replay is not None:
                return replay

            start_idx = service.runtime.next_msg_idx
            spans = presegment_messages(
                req.messages, start_msg_idx=start_idx, doc_mode=req.doc_mode
            )
            orig_rel_by_sid: dict[str, int] = {
                sp.span_id: sp.msg_idx - start_idx for sp in spans
            }
            if req.explicit_sk:
                spans = [
                    dc_replace(sp, source_kind=sk)
                    if (sk := req.explicit_sk.get(sp.msg_idx - start_idx))
                    else sp
                    for sp in spans
                ]

            s_idx_add, enforce_user_add, allowed_sb_ids_add = (
                service._resolve_tenant_scope_filter_locked(
                    explicit_user_id=req.explicit_user_id, scope=req.scope
                )
            )
            spans, orig_rel_by_sid, deduped_span_count, deduped_existing_span_ids, skip_resp = (
                _dedup_batch_spans_locked(
                    service,
                    req,
                    spans=spans,
                    orig_rel_by_sid=orig_rel_by_sid,
                    start_idx=start_idx,
                    s_idx_add=s_idx_add,
                    enforce_user_add=enforce_user_add,
                    allowed_sb_ids_add=allowed_sb_ids_add,
                )
            )
            if skip_resp is not None:
                return skip_resp

            sessions_in_batch = list(dict.fromkeys(sp.session_id for sp in spans)) or [
                req.session_id
            ]
            frontier_ids_set, pending_spans, all_visible_prior_ids = (
                _collect_batch_frontier_locked(
                    service,
                    req,
                    sessions_in_batch=sessions_in_batch,
                    s_idx_add=s_idx_add,
                    enforce_user_add=enforce_user_add,
                    allowed_sb_ids_add=allowed_sb_ids_add,
                )
            )
            plan = _select_compilation_plan_locked(
                service,
                req,
                spans=spans,
                frontier_ids_set=frontier_ids_set,
                pending_spans=pending_spans,
                all_visible_prior_ids=all_visible_prior_ids,
            )

        # Outbound LLM compilation runs completely outside service._state_lock.
        if plan.need_online_llm:
            assert plan.online_prep is not None
            try:
                (
                    plan.spans,
                    plan.compiled_sbs,
                    unlocked_noops,
                    plan.raw_out,
                    plan.compiler_llm_calls,
                ) = service._run_online_compiler_unlocked(
                    prep=plan.online_prep,
                    spans=plan.spans,
                    engine_profile=req.engine_profile,
                    eff_domain=req.eff_domain,
                )
                plan.noop_sids = list(unlocked_noops)
            except Exception:
                with service._state_lock:
                    service._in_flight_max_msg_idx = 0
                raise

        with service._state_lock:
            return _commit_add_window_locked(
                service,
                req,
                plan,
                orig_rel_by_sid=orig_rel_by_sid,
                start_idx=start_idx,
                sessions_in_batch=sessions_in_batch,
                deduped_span_count=deduped_span_count,
                deduped_existing_span_ids=deduped_existing_span_ids,
            )
