"""Agent-initiated pull/commit sleep protocol (`POST /v1/memory/sleep/{prepare,commit}`).

Allows a compliant agent sub-session (e.g. a Pi Sleep Specialist subagent using its own native
tools) to drive sleep consolidation and Phase-2 curation without exposing any reverse-proxy LLM
endpoint:

1. `POST /v1/memory/sleep/prepare`:
   Runs deterministic Phase-1 consolidation (Stage-D trajectories + WAL patch) on demand and
   returns the next bounded, egress-scrubbed curation packet (`deferred_compile` ->
   `stretch_cards` -> `stretch_links` -> `inspirations` -> `done`) with an ephemeral `job_id`.
2. `POST /v1/memory/sleep/commit`:
   Validates the agent's structured output via MR-Mem's exact parsers, self-anchor linters,
   bijection locks, and live H1 revalidation under `_state_lock`, then persists atomically.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
import uuid
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np

from mr_mem_aml.truespan.contract import (
    FORGET_DIRECTIVE_GUARD_RE,
    ContractViolation,
    close_orphan_assistant_evidence,
    extract_noop_span_ids,
    parse_and_lock_window,
)
from mr_mem_aml.truespan.defer_compile import (
    _build_deferred_window_prep_locked,
    _remove_pending_job,
    _sha256_text,
    backfill_missing_span_vectors,
    read_pending_deferred_jobs,
)
from mr_mem_aml.truespan.engine import tokenize_mixed
from mr_mem_aml.truespan.inspiration_trigger import (
    DEFAULT_INSPIRATION_TTL_DAYS,
    MODE_PACKAGE_CAPS,
    InspirationRecord,
    RejectedInspiration,
    _build_interpreter_prompt,
    _build_predecessor_graph,
    _discover_cross_domain_bridge_candidates,
    _discover_prefix_hazard_candidates,
    _discover_recurrence_upgrade_candidates,
    _extract_json_array,
    _is_sb_live_canonical,
    _iso_utc,
    _parse_epoch,
    _select_balanced_frontier,
    _utc_now,
    check_inspiration_hard_gates,
    revalidate_pending_inspirations,
    sanitize_inspiration_content,
)
from mr_mem_aml.truespan.project_tree import ProjectTreeConfig, build_emergent_project_trees
from mr_mem_aml.truespan.security import (
    ForbiddenRequest,
    InvalidRequest,
    extract_explicit_user_id,
    match_scope,
    redact_pii_text,
    redact_secrets,
    scrub_egress_text,
    span_matches_tenant_and_scope,
)
from mr_mem_aml.truespan.stretch import (
    RejectedStretchPair,
    SQLiteStretchStore,
    Stretch,
    StretchLink,
    _max_iso,
    _utc_now_iso,
    build_pairwise_verification_prompt,
    build_stretch_bm25,
    build_stretch_extraction_prompt,
    build_stretches_from_store,
    extract_self_anchor_banned_terms,
    is_deterministic_fallback_card,
    lint_structure_card,
    parse_pairwise_verification_response,
    parse_stretch_extraction_response,
    prescreen_stretch_pairs,
    sanitize_structure_card,
)
from mr_mem_aml.truespan.tree_store import (
    ModuleSOP,
    build_tree_scar_sop_prompt,
    discover_scar_sop_clusters,
    parse_tree_scar_sop_response,
)

_JOB_TTL_SECONDS = 1800.0
_MAX_ACTIVE_JOBS = 8
_STRETCH_CARD_BATCH_SIZE = 12
_STRETCH_LINK_BATCH_SIZE = 8
_MIN_LINK_ACCEPT_CONF = 0.72


def _get_job_registry(service: Any) -> tuple[threading.Lock, dict[str, dict[str, Any]]]:
    lock = getattr(service, "_sleep_protocol_lock", None)
    if lock is None:
        lock = threading.Lock()
        service._sleep_protocol_lock = lock
    jobs = getattr(service, "_sleep_protocol_jobs", None)
    if jobs is None:
        jobs = {}
        service._sleep_protocol_jobs = jobs
    return lock, jobs


def _store_job(service: Any, job_payload: dict[str, Any]) -> str:
    lock, jobs = _get_job_registry(service)
    now_mono = time.monotonic()
    job_id = f"sleepjob_{uuid.uuid4().hex[:12]}"
    with lock:
        expired = [
            jid
            for jid, rec in jobs.items()
            if now_mono - float(rec.get("_created_mono", 0.0)) > _JOB_TTL_SECONDS
        ]
        for jid in expired:
            jobs.pop(jid, None)
        while len(jobs) >= _MAX_ACTIVE_JOBS:
            oldest = min(jobs, key=lambda k: float(jobs[k].get("_created_mono", 0.0)))
            jobs.pop(oldest, None)
        job_payload["_created_mono"] = now_mono
        jobs[job_id] = job_payload
    return job_id


def _pop_job(
    service: Any,
    job_id: str,
    *,
    caller_user_id: str | None = None,
    caller_scope: str | None = None,
) -> dict[str, Any]:
    lock, jobs = _get_job_registry(service)
    now_mono = time.monotonic()
    with lock:
        rec = jobs.get(job_id)
        if rec is None:
            raise InvalidRequest(f"Unknown or already-committed sleep job_id: {job_id!r}")
        if now_mono - float(rec.get("_created_mono", 0.0)) > _JOB_TTL_SECONDS:
            jobs.pop(job_id, None)
            raise InvalidRequest(f"Expired sleep job_id: {job_id!r}")
        owner_u = rec.get("owner_user_id")
        owner_sc = rec.get("owner_scope")
        if owner_u is not None and caller_user_id != owner_u:
            raise ForbiddenRequest("forbidden: sleep job belongs to another user")
        if owner_sc is not None and caller_scope != owner_sc:
            raise ForbiddenRequest("forbidden: sleep job belongs to another scope")
        if owner_sc is None and caller_scope is not None:
            raise ForbiddenRequest("forbidden: scoped caller cannot commit unscoped sleep job")
        jobs.pop(job_id, None)
    return rec


def _reinsert_job(service: Any, job_id: str, rec: dict[str, Any]) -> None:
    lock, jobs = _get_job_registry(service)
    with lock:
        jobs[job_id] = rec


def _normalize_task_output(raw_output: Any) -> str:
    if isinstance(raw_output, str):
        return raw_output
    if isinstance(raw_output, (list, dict)):
        return json.dumps(raw_output, ensure_ascii=False)
    raise InvalidRequest("Each commit result.output must be a string, JSON array, or JSON object")


def _snapshot_store_and_vecs(
    service: Any,
    *,
    explicit_user_id: str | None = None,
    scope: str | None = None,
) -> tuple[Any, list[str], dict[str, np.ndarray], set[str] | None, bool, dict[str, dict[str, str]] | None]:
    from mr_mem_aml.truespan.service import _snapshot_truespan_store

    with service._state_lock:
        store_live = service.runtime.store
        s_idx, enforce_user, allowed_sb_ids = service._resolve_tenant_scope_filter_locked(
            explicit_user_id=explicit_user_id,
            scope=scope,
        )
        if allowed_sb_ids is not None:
            active_ids = sorted(allowed_sb_ids)
            filtered_view = service._filter_store_by_scope(
                store_live,
                s_idx or {},
                scope,
                user_id=explicit_user_id,
                enforce_user=enforce_user,
            )
            store_snap = _snapshot_truespan_store(filtered_view)
        else:
            active_ids = sorted(b.global_id for b in store_live.blocks if b.lifecycle == "active")
            store_snap = _snapshot_truespan_store(store_live)
        pre_vecs: dict[str, np.ndarray] = {}
        if store_live.blocks:
            ro = service.runtime.readout()
            pre_vecs = {
                b.global_id: ro.v_sbs[bi].copy()
                for bi, b in enumerate(store_live.blocks)
                if bi < len(ro.v_sbs)
                and (allowed_sb_ids is None or b.global_id in allowed_sb_ids)
            }
    return store_snap, active_ids, pre_vecs, allowed_sb_ids, enforce_user, s_idx


def _collect_live_valid_stretches(
    service: Any,
    stretches: list[Stretch],
    *,
    as_of_ep: float | None,
) -> tuple[set[str], set[str]]:
    live_store = service.runtime.store
    valid_ids: set[str] = set()
    valid_shas: set[str] = set()
    for st in stretches:
        if st.member_sb_ids and all(
            _is_sb_live_canonical(mid, live_store, as_of_ep=as_of_ep)[0]
            for mid in st.member_sb_ids
        ):
            valid_ids.add(st.stretch_id)
            valid_shas.add(st.stretch_sha256)
    return valid_ids, valid_shas


def _allocate_noncolliding_stretch_ids(
    fresh: list[Stretch],
    stored_stretches: list[Stretch],
) -> None:
    """Ensure fresh stretches never reuse an existing `stretch_id` with a different sha256.

    `build_stretches_from_store()` numbers stretches sequentially (`S1..Sn`), so when an earlier
    stretch merges or shifts, a newly built stretch can receive an existing `S<k>` ID. Without
    reassignment, `SQLiteStretchStore.upsert_stretches()` deletes the previous row holding `S<k>`,
    causing domino evictions and infinite re-extraction loops across incremental sleep batches.
    """
    used_ids: set[str] = {st.stretch_id for st in stored_stretches}
    max_num = 0
    for sid in used_ids:
        m = re.fullmatch(r"S(\d+)", sid)
        if m:
            max_num = max(max_num, int(m.group(1)))
    for st in fresh:
        if st.stretch_id in used_ids:
            max_num += 1
            st.stretch_id = f"S{max_num}"
        used_ids.add(st.stretch_id)


def sleep_prepare(service: Any, payload: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Run deterministic sleep consolidation and return the next agent-curated work packet."""
    req = payload if isinstance(payload, Mapping) else {}
    explicit_user_id = extract_explicit_user_id(req)
    raw_scope = req.get("scope")
    if raw_scope is not None and not isinstance(raw_scope, str):
        raise InvalidRequest("scope must be a string")
    req_scope = raw_scope.strip() if isinstance(raw_scope, str) and raw_scope.strip() else None
    owner_meta: dict[str, Any] = {
        "owner_user_id": explicit_user_id,
        "owner_scope": req_scope,
    }
    explicit_as_of = req.get("as_of")
    as_of_clean = (
        str(explicit_as_of).strip()
        if isinstance(explicit_as_of, str) and explicit_as_of.strip()
        else None
    )
    phase1_as_of = as_of_clean or "2099-12-31T23:59:59Z"
    auto_wire = bool(req.get("auto_wire_high_conf_after", False))
    discover_insp = bool(req.get("discover_inspirations", True))
    discover_tree_sops = bool(req.get("discover_tree_sops", True))
    compile_cognition = bool(req.get("compile_cognition", False))
    insp_mode_raw = str(req.get("inspiration_mode") or req.get("mode") or "dream").strip().lower()
    if discover_insp and insp_mode_raw not in ("introspective", "daydream", "dream"):
        raise InvalidRequest(
            f"Unsupported inspiration_mode {insp_mode_raw!r}; expected 'introspective', 'daydream', or 'dream'"
        )
    if insp_mode_raw == "introspective" and (discover_insp or bool(req.get("run_introspection", False))):
        from .thread_modes import execute_service_introspection
        with service._sleep_lock:
            intro = execute_service_introspection(
                service, as_of=as_of_clean, now=req.get("now"),
                explicit_user_id=explicit_user_id, scope=req_scope,
                dormant_after_days=float(req.get("dormant_after_days", 14.0)),
            )
        return {"ok": True, "stage": "done", "healthy": True, "tasks": [], "introspection_report": intro}
    run_phase1 = bool(req.get("run_phase1", True))
    raw_max_tasks = req.get("max_tasks", 1)
    try:
        max_tasks = max(1, min(8, int(raw_max_tasks)))
    except (TypeError, ValueError) as exc:
        raise InvalidRequest("max_tasks must be an integer between 1 and 8") from exc

    eff_now = req.get("now") if req.get("now") is not None else datetime.now(UTC)
    now_dt = _utc_now(eff_now)
    as_of_ep = _parse_epoch(as_of_clean)

    def _pjob_visible(pjob: Any) -> bool:
        if getattr(service, "tenant_isolation", "shared") == "shared" and explicit_user_id is not None:
            if getattr(pjob, "user_id", None) != explicit_user_id:
                return False
        if req_scope is not None:
            if not match_scope(getattr(pjob, "scope", None) or "", (req_scope,)):
                return False
        return True

    with service._sleep_lock:
        # Stage 1: Pending deferred_compile raw-span windows (causal wave-batching before Stage D)
        pending_jobs = [j for j in read_pending_deferred_jobs(service.repo) if _pjob_visible(j)]
        if pending_jobs:
            def_tasks: list[dict[str, Any]] = []
            task_contexts: dict[str, dict[str, Any]] = {}
            with service._state_lock:
                store_s1, stops = service.runtime.store, service.runtime._SELF_FORGET_STOPWORDS
                df_cap = max(2, len(pending_jobs) // 5) if len(pending_jobs) >= 4 else 999999
                pend_df: dict[str, int] = {}
                job_toks: dict[str, set[str]] = {}
                for pj in pending_jobs[: max_tasks * 3]:
                    txt = " ".join(store_s1.span_by_id[s].full_text for s in pj.span_ids if s in store_s1.span_by_id)
                    ts = {t for t in tokenize_mixed(txt) if len(t) >= 2 and t not in stops}
                    job_toks[pj.window_sha256] = ts
                    for t in ts:
                        pend_df[t] = pend_df.get(t, 0) + 1
                batch_sessions: set[str] = set()
                batch_rare: set[str] = set()
                for pjob in pending_jobs:
                    if len(def_tasks) >= max_tasks:
                        break
                    compile_sha = _sha256_text(f"deferred_compile:{pjob.window_sha256}")
                    conn = service.repo._connect()
                    try:
                        done_row = conn.execute("SELECT 1 FROM window_commits WHERE window_sha256 = ?;", (compile_sha,)).fetchone()
                    finally:
                        conn.close()
                    if done_row is not None:
                        _remove_pending_job(service.repo, pjob.window_sha256)
                        continue
                    win_txt = " ".join(store_s1.span_by_id[s].full_text for s in pjob.span_ids if s in store_s1.span_by_id)
                    rare_ts = {t for t in job_toks.get(pjob.window_sha256, ()) if pend_df.get(t, 0) <= df_cap}
                    ov = rare_ts & batch_rare
                    if def_tasks and (
                        pjob.session_id in batch_sessions
                        or FORGET_DIRECTIVE_GUARD_RE.search(win_txt)
                        or len(ov) >= 2
                        or any(len(t) >= 4 for t in ov)
                    ):
                        break
                    target_spans, online_prep, frontier_ids, sessions_in_batch = _build_deferred_window_prep_locked(
                        service, pjob, need_llm_prompt=True
                    )
                    if not target_spans or online_prep is None:
                        _remove_pending_job(service.repo, pjob.window_sha256)
                        continue
                    tid = f"D{len(def_tasks) + 1}"
                    def_tasks.append({"task_id": tid, "kind": "deferred_compile", "window_id": pjob.window_id, "span_count": len(target_spans), "prompt": str(online_prep["prompt"])})
                    task_contexts[tid] = {"job": pjob, "target_spans": target_spans, "online_prep": online_prep, "frontier_ids": frontier_ids, "sessions_in_batch": sessions_in_batch}
                    batch_sessions.update(sessions_in_batch)
                    batch_rare.update(rare_ts)
            if def_tasks:
                vis_remaining = [j for j in read_pending_deferred_jobs(service.repo) if _pjob_visible(j)]
                job_id = _store_job(service, {**owner_meta, "stage": "deferred_compile", "tasks": task_contexts})
                return {"ok": True, "stage": "deferred_compile", "job_id": job_id, "remaining_after_batch": max(0, len(vis_remaining) - len(def_tasks)), "tasks": def_tasks}

        # Deterministic Phase-1 consolidation (Stage-D trajectories + WAL patch, 0 LLM)
        phase1_body: dict[str, Any] | None = None
        if run_phase1:
            phase1_body = service._consolidate_phase1_unlocked(
                as_of=phase1_as_of,
                auto_wire=auto_wire,
                explicit_user_id=explicit_user_id,
                scope=req_scope,
            )

        if not discover_insp:
            if discover_tree_sops:
                sop_packet = _maybe_build_tree_sop_prepare_packet(
                    service, as_of_clean=as_of_clean, now_iso=_iso_utc(now_dt), max_tasks=max_tasks,
                    phase1_body=phase1_body, explicit_user_id=explicit_user_id, req_scope=req_scope, owner_meta=owner_meta,
                )
                if sop_packet is not None:
                    return sop_packet
            if compile_cognition:
                from .cognition_compiler import maybe_build_cognition_prepare_packet
                cog_pkt = maybe_build_cognition_prepare_packet(
                    service, as_of_clean=as_of_clean, now_iso=_iso_utc(now_dt), max_tasks=max_tasks,
                    phase1_body=phase1_body, explicit_user_id=explicit_user_id, req_scope=req_scope,
                    owner_meta=owner_meta, store_job_fn=_store_job, force_scan=bool(req.get("force_scan", False)),
                )
                if cog_pkt is not None:
                    return cog_pkt
            if discover_tree_sops and as_of_clean is None and req_scope is None and not explicit_user_id and service.runtime.store.blocks:
                service.get_or_build_project_forest(
                    profile_mode=service._default_tree_profile_mode(req_scope), persist=True,
                )
            with service._state_lock:
                integrity = service.repo.verify_integrity()
                healthy = all(v == 0 for v in integrity.values())
                store = service.runtime.store
                s_idx_d, enforce_user_d, allowed_sbs_d = service._resolve_tenant_scope_filter_locked(
                    explicit_user_id=explicit_user_id,
                    scope=req_scope,
                )
                if allowed_sbs_d is not None:
                    store_stats = {
                        "spans": sum(
                            1
                            for sp in store.spans
                            if span_matches_tenant_and_scope(
                                sp.span_id,
                                s_idx_d,
                                user_id=explicit_user_id,
                                scope=req_scope,
                                enforce_user=enforce_user_d,
                            )
                        ),
                        "blocks": len(allowed_sbs_d),
                        "active_blocks": len(allowed_sbs_d),
                    }
                else:
                    store_stats = {
                        "spans": len(store.spans),
                        "blocks": len(store.blocks),
                        "active_blocks": sum(1 for b in store.blocks if b.lifecycle == "active"),
                    }
            return {
                "ok": True,
                "stage": "done",
                "healthy": healthy,
                "integrity": integrity,
                "consolidation": phase1_body.get("consolidation") if phase1_body else None,
                "store_stats": store_stats,
                "tasks": [],
            }

        (
            store_snap,
            active_sb_ids_snap,
            pre_vecs,
            allowed_sb_ids,
            enforce_user,
            s_idx,
        ) = _snapshot_store_and_vecs(
            service,
            explicit_user_id=explicit_user_id,
            scope=req_scope,
        )
        is_filtered = allowed_sb_ids is not None
        with service._state_lock:
            insp_store = service.get_inspiration_store()
            prev_insp_wm = insp_store.get_discovery_watermark_sb_ids()
            prev_stretch_wm = insp_store.get_stretch_consolidation_watermark_sb_ids()

        stretch_repo = SQLiteStretchStore(service.sqlite_path)
        stored_stretches = stretch_repo.load_stretches()
        stored_links = stretch_repo.load_stretch_links()
        stored_rejected_shas = stretch_repo.load_rejected_pair_shas()
        live_stored = [
            st
            for st in stored_stretches
            if st.member_sb_ids
            and (allowed_sb_ids is None or all(mid in allowed_sb_ids for mid in st.member_sb_ids))
            and all(
                _is_sb_live_canonical(mid, store_snap, as_of_ep=as_of_ep)[0]
                for mid in st.member_sb_ids
            )
        ]
        if is_filtered:
            kept_st_ids = {st.stretch_id for st in live_stored}
            stored_links = [
                lk
                for lk in stored_links
                if lk.stretch_a_id in kept_st_ids and lk.stretch_b_id in kept_st_ids
            ]
        covered_shas = {st.stretch_sha256 for st in stored_stretches}
        covered_member_sets = {frozenset(st.member_sb_ids) for st in stored_stretches}

        # Stage 2: Fresh stretch card extraction + optional legacy fallback-card re-extraction
        built = [
            st
            for st in build_stretches_from_store(
                store_snap, as_of=as_of_clean,
                stage_d_directed_edges=getattr(service.runtime, "_cached_stage_d_directed_edges", None) or None,
            )
            if st.member_sb_ids
            and all(_is_sb_live_canonical(mid, store_snap, as_of_ep=as_of_ep)[0] for mid in st.member_sb_ids)
        ]
        fresh = [
            st
            for st in built
            if st.stretch_sha256 not in covered_shas
            and frozenset(st.member_sb_ids) not in covered_member_sets
        ]
        todo: list[Stretch] = []
        if fresh:
            _allocate_noncolliding_stretch_ids(fresh, stored_stretches)
            auto_persist: list[Stretch] = []
            for st in fresh:
                needs_sum = (
                    st.is_closed and len(st.member_sb_ids) >= 2 and not st.stretch_summary.strip()
                )
                needs_card = st.is_closed and st.is_process_bearing and not st.arc_type.strip()
                if needs_sum or needs_card:
                    todo.append(st)
                else:
                    auto_persist.append(st)
            if auto_persist:
                with service._state_lock:
                    valid_ids, _ = _collect_live_valid_stretches(
                        service, auto_persist, as_of_ep=as_of_ep
                    )
                    to_save = [st for st in auto_persist if st.stretch_id in valid_ids]
                    if to_save:
                        stretch_repo.upsert_stretches(to_save)
                        live_stored.extend(to_save)

        reextract_fallback = bool(req.get("reextract_fallback_cards", True))
        reextract_todo: list[Stretch] = []
        if reextract_fallback:
            all_fallback_live = [
                st for st in live_stored if st.is_closed and is_deterministic_fallback_card(st)
            ]
            raw_re_lim = req.get("reextract_limit", 0)
            try:
                re_lim = max(0, int(raw_re_lim))
            except (TypeError, ValueError):
                re_lim = 0
            reextract_todo = all_fallback_live[:re_lim] if re_lim > 0 else all_fallback_live
            todo.extend(reextract_todo)

        if todo:
            eff_bm25 = build_stretch_bm25(store_snap, [*live_stored, *fresh])
            all_batches = [
                todo[i : i + _STRETCH_CARD_BATCH_SIZE]
                for i in range(0, len(todo), _STRETCH_CARD_BATCH_SIZE)
            ]
            selected_batches = all_batches[:max_tasks]
            selected_stretches = [st for b in selected_batches for st in b]
            banned_by_sid = {
                st.stretch_id: extract_self_anchor_banned_terms(store_snap, st, eff_bm25)
                for st in selected_stretches
            }
            tasks_out: list[dict[str, Any]] = []
            batch_meta: dict[str, list[str]] = {}
            for idx_b, batch in enumerate(selected_batches, start=1):
                items = [
                    {
                        "stretch_id": st.stretch_id,
                        "needs_summary": len(st.member_sb_ids) >= 2,
                        "member_texts": [
                            store_snap.block_by_id[mid].text
                            for mid in st.member_sb_ids
                            if mid in store_snap.block_by_id
                        ],
                        "forbidden_terms": banned_by_sid[st.stretch_id],
                    }
                    for st in batch
                ]
                tid = f"SC{idx_b}"
                tasks_out.append(
                    {
                        "task_id": tid,
                        "kind": "stretch_cards",
                        "stretch_ids": [st.stretch_id for st in batch],
                        "prompt": build_stretch_extraction_prompt(items),
                    }
                )
                batch_meta[tid] = [st.stretch_id for st in batch]
            job_id = _store_job(
                service,
                {
                    **owner_meta,
                    "is_filtered": is_filtered,
                    "stage": "stretch_cards",
                    "stretches_by_id": {st.stretch_id: st for st in selected_stretches},
                    "banned_by_sid": banned_by_sid,
                    "batch_meta": batch_meta,
                    "store_snap": store_snap,
                    "as_of_ep": as_of_ep,
                },
            )
            return {
                "ok": True,
                "stage": "stretch_cards",
                "job_id": job_id,
                "remaining_after_batch": max(0, len(all_batches) - len(selected_batches)),
                "fallback_cards_pending": len(reextract_todo),
                "consolidation": phase1_body.get("consolidation") if phase1_body else None,
                "tasks": tasks_out,
            }

        if bool(req.get("cards_only", False)):
            with service._state_lock:
                integrity = service.repo.verify_integrity()
                healthy = all(v == 0 for v in integrity.values())
            return {
                "ok": True,
                "stage": "done",
                "healthy": healthy,
                "integrity": integrity,
                "consolidation": phase1_body.get("consolidation") if phase1_body else None,
                "tasks": [],
            }

        # Stage 3: Pairwise stretch-link consolidation
        cards_just_upgraded = bool(getattr(service, "_sleep_protocol_cards_upgraded", False))
        force_scan = bool(req.get("force_scan", False))
        need_stretch_links = len(active_sb_ids_snap) >= 2 and (
            any(gid not in prev_stretch_wm for gid in active_sb_ids_snap)
            or cards_just_upgraded
            or force_scan
        )
        if need_stretch_links and len(live_stored) >= 2:
            raw_ma = req.get("max_analogy_pairs", 32)
            raw_mb = req.get("max_bridge_pairs", 18)
            raw_mt = req.get("max_total_pairs", 50)
            max_analogy = max(1, min(120, int(raw_ma)))
            max_bridge = max(1, min(80, int(raw_mb)))
            max_total = max(1, min(160, int(raw_mt)))
            candidates, pre_stats = prescreen_stretch_pairs(
                store_snap,
                live_stored,
                service.encode_fn,
                existing_links=stored_links,
                rejected_pair_shas=stored_rejected_shas,
                max_analogy_pairs=max_analogy,
                max_bridge_pairs=max_bridge,
                max_total_pairs=max_total,
            )
            if candidates:
                all_batches = [
                    candidates[i : i + _STRETCH_LINK_BATCH_SIZE]
                    for i in range(0, len(candidates), _STRETCH_LINK_BATCH_SIZE)
                ]
                selected_batches = all_batches[:max_tasks]
                tasks_out = []
                batch_cands: dict[str, list[dict[str, Any]]] = {}
                for idx_b, b_cands in enumerate(selected_batches, start=1):
                    tid = f"SL{idx_b}"
                    tasks_out.append(
                        {
                            "task_id": tid,
                            "kind": "stretch_links",
                            "pair_ids": [str(c["pair_id"]) for c in b_cands],
                            "prompt": build_pairwise_verification_prompt(b_cands),
                        }
                    )
                    batch_cands[tid] = b_cands
                job_id = _store_job(
                    service,
                    {
                        **owner_meta,
                        "is_filtered": is_filtered,
                        "stage": "stretch_links",
                        "batch_cands": batch_cands,
                        "all_cands_exhausted": len(selected_batches) == len(all_batches),
                        "active_sb_ids_snap": active_sb_ids_snap,
                        "live_stored": live_stored,
                        "as_of_ep": as_of_ep,
                        "now_dt": now_dt,
                    },
                )
                return {
                    "ok": True,
                    "stage": "stretch_links",
                    "job_id": job_id,
                    "remaining_after_batch": max(0, len(all_batches) - len(selected_batches)),
                    "pre_screen_stats": pre_stats,
                    "consolidation": phase1_body.get("consolidation") if phase1_body else None,
                    "tasks": tasks_out,
                }
            if not is_filtered:
                insp_store.set_stretch_consolidation_watermark_sb_ids(active_sb_ids_snap, now=now_dt)
        elif not is_filtered and any(gid not in prev_stretch_wm for gid in active_sb_ids_snap):
            insp_store.set_stretch_consolidation_watermark_sb_ids(active_sb_ids_snap, now=now_dt)

        # Stage 4: Inspiration candidate interpretation (H1-H4 gated, 0 LLM pre-filter)
        has_new_sbs = any(gid not in prev_insp_wm for gid in active_sb_ids_snap)
        links_just_minted = bool(getattr(service, "_sleep_protocol_links_minted", False))
        should_discover = (
            has_new_sbs
            or need_stretch_links
            or links_just_minted
            or bool(req.get("force_scan", False))
        )
        if should_discover:
            mode_norm = insp_mode_raw.upper()
            hard_cap = MODE_PACKAGE_CAPS[mode_norm]
            raw_mi = req.get("max_inspirations")
            if raw_mi is not None:
                try:
                    mi_val = max(1, min(24, int(raw_mi)))
                    eff_cap = min(mi_val, hard_cap) if mode_norm == "DAYDREAM" else mi_val
                except (TypeError, ValueError) as exc:
                    raise InvalidRequest("max_inspirations must be an integer between 1 and 24") from exc
            else:
                eff_cap = hard_cap
            visible_stretches = [
                st
                for st in live_stored
                if as_of_ep is None
                or not st.known_at
                or (_parse_epoch(st.known_at) or 0.0) <= as_of_ep + 1e-6
            ]
            visible_links = [
                lk
                for lk in stored_links
                if as_of_ep is None
                or not lk.derived_known_at
                or (_parse_epoch(lk.derived_known_at) or 0.0) <= as_of_ep + 1e-6
            ]
            pt_cfg = (
                ProjectTreeConfig.for_work_profile()
                if service._default_tree_profile_mode(req_scope) == "work"
                else ProjectTreeConfig()
            )
            project_forest = (
                build_emergent_project_trees(
                    store_snap, service.encode_fn, config=pt_cfg, precomputed_sb_vecs=pre_vecs,
                    stretches=visible_stretches, stretch_links=visible_links, as_of=as_of_clean,
                )
                if store_snap.blocks
                else None
            )
            ep_store, meta_store = service.get_epistemic_store(), service.get_metabolism_store()
            now_iso_s4 = _iso_utc(now_dt)
            is_daydream = mode_norm == "DAYDREAM"
            cands_prefix = _discover_prefix_hazard_candidates(
                store_snap, visible_stretches, service.encode_fn, project_forest=project_forest,
                as_of_ep=as_of_ep, recency_window_days=(14.0 if is_daydream else 21.0),
                epistemic_store=ep_store, now=now_iso_s4, as_of=as_of_clean,
            )
            cands_cross = [] if is_daydream else _discover_cross_domain_bridge_candidates(visible_stretches, visible_links, project_forest=project_forest)
            cands_recur = [] if is_daydream else _discover_recurrence_upgrade_candidates(store_snap, visible_stretches, project_forest=project_forest, as_of_ep=as_of_ep, encode_fn=service.encode_fn)
            raw_candidates = [*cands_cross, *cands_prefix, *cands_recur]

            graph_cache = _build_predecessor_graph(store_snap)
            rejected_sigs = insp_store.load_rejected_sigs()
            existing_pool_sigs = insp_store.load_active_or_consumed_sigs()
            rejected_stretch_shas = insp_store.load_rejected_stretch_pair_shas() | stretch_repo.load_rejected_pair_shas()
            h1_to_h4: list[tuple[Any, Any]] = []
            seen_sigs: set[str] = set()
            for cand in raw_candidates:
                g_full = check_inspiration_hard_gates(
                    cand, store_snap, as_of=as_of_clean, rejected_sigs=rejected_sigs,
                    rejected_stretch_pair_shas=rejected_stretch_shas, existing_pool_sigs=existing_pool_sigs,
                    _graph_cache=graph_cache, epistemic_store=ep_store, metabolism_store=meta_store, now=now_iso_s4,
                )
                if not g_full.passed or g_full.pair_sig in seen_sigs:
                    continue
                seen_sigs.add(g_full.pair_sig)
                h1_to_h4.append((cand, g_full))
            to_submit = _select_balanced_frontier(h1_to_h4, eff_cap)

            if to_submit:
                batch_items = [(f"C{i + 1}", cand) for i, (cand, _) in enumerate(to_submit)]
                gate_by_cid = {f"C{i + 1}": gate for i, (_, gate) in enumerate(to_submit)}
                cand_by_cid = {cid: cand for cid, cand in batch_items}
                prompt, _ = _build_interpreter_prompt(batch_items, store=store_snap)
                expires_iso = _iso_utc(now_dt + timedelta(days=DEFAULT_INSPIRATION_TTL_DAYS))
                job_id = _store_job(
                    service,
                    {
                        **owner_meta,
                        "is_filtered": is_filtered,
                        "allowed_sb_ids": sorted(allowed_sb_ids) if allowed_sb_ids is not None else None,
                        "stage": "inspirations",
                        "batch_items": batch_items,
                        "gate_by_cid": gate_by_cid,
                        "cand_by_cid": cand_by_cid,
                        "active_sb_ids_snap": active_sb_ids_snap,
                        "as_of_clean": as_of_clean,
                        "as_of_ep": as_of_ep,
                        "now_dt": now_dt,
                        "now_iso": _iso_utc(now_dt),
                        "expires_iso": expires_iso,
                    },
                )
                return {
                    "ok": True,
                    "stage": "inspirations",
                    "job_id": job_id,
                    "remaining_after_batch": 0,
                    "consolidation": phase1_body.get("consolidation") if phase1_body else None,
                    "tasks": [
                        {
                            "task_id": "INSP1",
                            "kind": "inspirations",
                            "cand_ids": [cid for cid, _ in batch_items],
                            "prompt": prompt,
                        }
                    ],
                }

        # Stage 4.5: Tree scar SOP refinement & optional Stage 4.6 compiled cognition baselines
        if discover_tree_sops:
            sop_packet = _maybe_build_tree_sop_prepare_packet(
                service, as_of_clean=as_of_clean, now_iso=_iso_utc(now_dt), max_tasks=max_tasks,
                phase1_body=phase1_body, stretches=live_stored, stretch_links=stored_links,
                explicit_user_id=explicit_user_id, req_scope=req_scope, owner_meta=owner_meta,
            )
            if sop_packet is not None:
                return sop_packet
        if compile_cognition:
            from .cognition_compiler import maybe_build_cognition_prepare_packet
            cog_pkt = maybe_build_cognition_prepare_packet(
                service, as_of_clean=as_of_clean, now_iso=_iso_utc(now_dt), max_tasks=max_tasks,
                phase1_body=phase1_body, explicit_user_id=explicit_user_id, req_scope=req_scope,
                owner_meta=owner_meta, store_job_fn=_store_job, force_scan=bool(req.get("force_scan", False)),
            )
            if cog_pkt is not None:
                return cog_pkt

        # Stage 5: Done — finalize pending sweep, watermarks, project forest persistence, and integrity
        if not is_filtered and as_of_clean is None and service.runtime.store.blocks:
            service.get_or_build_project_forest(
                profile_mode=service._default_tree_profile_mode(req_scope),
                stretches=live_stored or None, stretch_links=stored_links or None, persist=True,
            )
        if not is_filtered:
            service._sleep_protocol_links_minted = False
            service._sleep_protocol_cards_upgraded = False
        with service._state_lock:
            live_store = service.runtime.store
            if is_filtered:
                with insp_store._tx() as conn:
                    insp_store._revalidate_in_tx(
                        conn,
                        store=live_store,
                        now_ep=now_dt.timestamp(),
                        as_of_ep=as_of_ep,
                        allowed_sb_ids=allowed_sb_ids,
                    )
            else:
                revalidate_pending_inspirations(
                    insp_store, live_store, now=now_dt, as_of=as_of_clean
                )
                insp_store.set_discovery_watermark_sb_ids(active_sb_ids_snap, now=now_dt)
                insp_store.set_stretch_consolidation_watermark_sb_ids(active_sb_ids_snap, now=now_dt)
            pending_count = len(
                insp_store.list_materials(
                    statuses=("PENDING",),
                    allowed_sb_ids=allowed_sb_ids,
                )
            )
            integrity = service.repo.verify_integrity()
            healthy = all(v == 0 for v in integrity.values())
            if is_filtered:
                assert allowed_sb_ids is not None
                store_stats = {
                    "spans": sum(
                        1
                        for sp in live_store.spans
                        if span_matches_tenant_and_scope(
                            sp.span_id,
                            s_idx,
                            user_id=explicit_user_id,
                            scope=req_scope,
                            enforce_user=enforce_user,
                        )
                    ),
                    "blocks": len(allowed_sb_ids),
                    "active_blocks": len(allowed_sb_ids),
                }
            else:
                store_stats = {
                    "spans": len(live_store.spans),
                    "blocks": len(live_store.blocks),
                    "active_blocks": sum(1 for b in live_store.blocks if b.lifecycle == "active"),
                }
        return {
            "ok": True,
            "stage": "done",
            "healthy": healthy,
            "integrity": integrity,
            "consolidation": phase1_body.get("consolidation") if phase1_body else None,
            "store_stats": store_stats,
            "summary": {
                "pending_materials": pending_count,
                "stretches_total": len(live_stored) if is_filtered else len(stretch_repo.load_stretches()),
                "stretch_links_total": len(stored_links) if is_filtered else len(stretch_repo.load_stretch_links()),
            },
            "tasks": [],
        }


def sleep_commit(service: Any, payload: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and atomically commit agent-produced decisions for a prepared sleep job."""
    if not isinstance(payload, Mapping):
        raise InvalidRequest("JSON object required")
    caller_user_id = extract_explicit_user_id(payload)
    raw_scope = payload.get("scope")
    if raw_scope is not None and not isinstance(raw_scope, str):
        raise InvalidRequest("scope must be a string")
    caller_scope = raw_scope.strip() if isinstance(raw_scope, str) and raw_scope.strip() else None
    job_id = str(payload.get("job_id") or "").strip()
    if not job_id:
        raise InvalidRequest("job_id is required")
    raw_results = payload.get("results")
    if not isinstance(raw_results, list):
        raise InvalidRequest("results must be a list of {task_id, output} objects")

    result_map: dict[str, str] = {}
    for row in raw_results:
        if not isinstance(row, Mapping):
            raise InvalidRequest("Each item in results must be an object")
        tid = str(row.get("task_id") or "").strip()
        if not tid:
            raise InvalidRequest("Each result item requires a non-empty task_id")
        result_map[tid] = _normalize_task_output(row.get("output"))

    job = _pop_job(
        service,
        job_id,
        caller_user_id=caller_user_id,
        caller_scope=caller_scope,
    )
    stage = str(job["stage"])

    with service._sleep_lock:
        if stage == "deferred_compile":
            return _commit_deferred_compile(service, job_id, job, result_map)
        if stage == "stretch_cards":
            return _commit_stretch_cards(service, job_id, job, result_map)
        if stage == "stretch_links":
            return _commit_stretch_links(service, job_id, job, result_map)
        if stage == "inspirations":
            return _commit_inspirations(service, job_id, job, result_map)
        if stage == "tree_scar_sop":
            return _commit_tree_scar_sops(service, job_id, job, result_map)
        if stage == "cognition_baselines":
            from .cognition_compiler import commit_cognition_sleep_batch
            return commit_cognition_sleep_batch(service, job, result_map)
        raise InvalidRequest(f"Unsupported sleep job stage: {stage!r}")


def _commit_deferred_compile(
    service: Any,
    job_id: str,
    job: dict[str, Any],
    result_map: dict[str, str],
) -> dict[str, Any]:
    task_contexts: dict[str, dict[str, Any]] = job["tasks"]
    compiled_windows = 0
    touched_ids: list[str] = []
    errors: list[dict[str, str]] = []
    remaining_tasks: dict[str, dict[str, Any]] = {}

    for tid, ctx in task_contexts.items():
        if tid not in result_map:
            remaining_tasks[tid] = ctx
            errors.append({"task_id": tid, "error": "missing output"})
            continue
        pjob = ctx["job"]
        target_spans = ctx["target_spans"]
        online_prep = ctx["online_prep"]
        sessions_in_batch = ctx["sessions_in_batch"]
        raw_out = result_map[tid]
        try:
            compiled_sbs, _ = parse_and_lock_window(
                raw_out,
                target_spans,
                prior_step_ids=online_prep["all_visible_prior_ids"],
                open_frontier_ids=online_prep["frontier_ids"],
                pending_frontier_spans=online_prep.get("pending_spans", ()),
                domain=pjob.eff_domain,
                compile_profile=pjob.engine_profile,
                allow_final_retry_numeric_scrub=True,
                max_asst_bound_ratio=(0.95 if pjob.engine_profile == "work" else 0.85),
                max_spans_per_sb=service.max_spans_per_sb,
                auto_close_orphan_evidence=False,
            )
        except (ValueError, ContractViolation) as exc:
            remaining_tasks[tid] = ctx
            errors.append({"task_id": tid, "error": str(exc)})
            continue

        noop_sids = extract_noop_span_ids(raw_out, target_spans)
        explicit_skip_sids: set[str] = set()
        for m_sk in re.finditer(
            r"^\s*[-*]?\s*(M\d+\.\d+(?:\s*,\s*M\d+\.\d+)*)\s*(?:->|→|:)\s*SKIP\b",
            raw_out,
            re.MULTILINE,
        ):
            for tok_s in m_sk.group(1).split(","):
                explicit_skip_sids.add(tok_s.strip())
        max_msg_by_sess: dict[str, int] = {}
        for sp_w in target_spans:
            max_msg_by_sess[sp_w.session_id] = max(
                max_msg_by_sess.get(sp_w.session_id, -1), sp_w.msg_idx
            )
        trailing_unconfirmed = {
            sp_w.span_id
            for sp_w in target_spans
            if sp_w.role == "assistant" and sp_w.msg_idx == max_msg_by_sess.get(sp_w.session_id)
        }
        compiled_sbs = close_orphan_assistant_evidence(
            list(online_prep.get("pending_spans", ())) + list(target_spans),
            compiled_sbs,
            set(noop_sids) | explicit_skip_sids | trailing_unconfirmed,
            domain=pjob.eff_domain,
            max_spans_per_sb=service.max_spans_per_sb,
        )

        compile_sha = _sha256_text(f"deferred_compile:{pjob.window_sha256}")
        compile_wid = f"W_DEF_{pjob.window_sha256[:12]}"
        with service._compile_lock:
            with service._state_lock:
                for cb in compiled_sbs:
                    if cb.facets:
                        normed: list[str] = []
                        for fc in cb.facets:
                            nf = service.runtime.normalize_facet_label(fc)
                            if nf and nf not in normed:
                                normed.append(nf)
                        cb.facets = normed
                _, _, allowed_fg = service._resolve_tenant_scope_filter_locked(
                    explicit_user_id=pjob.user_id, scope=pjob.scope
                )
                service.runtime.resolve_orphan_self_forgets(
                    compiled_sbs, target_spans, allowed_prior_ids=allowed_fg
                )
                safe_raw_out = redact_secrets(raw_out)
                if service.privacy.ingest_mode == "strict_pii":
                    safe_raw_out = redact_pii_text(safe_raw_out)
                commit_res = service.repo.commit_window(
                    service.runtime.store, [], compiled_sbs, noop_span_ids=noop_sids,
                    window_id=compile_wid, window_sha256=compile_sha, mode="dynamic",
                    compile_profile=pjob.engine_profile, raw_compiler_response=safe_raw_out,
                    max_cumulative_spans=service.max_spans_per_sb, encode_fn=service.encode_fn,
                    origin_tenant=pjob.user_id,
                )
                from .epistemic_classifier import record_window_epistemic_and_evolution
                from .memory_metabolism import record_window_provenance_and_standing
                record_window_epistemic_and_evolution(service.runtime.store, service.get_epistemic_store(), touched_ids=commit_res["touched_ids"], compiled_sbs=compiled_sbs, payload=getattr(pjob, "epistemic_hint", None) or None, allowed_sb_ids=allowed_fg)
                record_window_provenance_and_standing(service.runtime.store, service.get_metabolism_store(), touched_ids=commit_res["touched_ids"], compiled_sbs=compiled_sbs, payload=getattr(pjob, "provenance_hint", None) or None, allowed_sb_ids=allowed_fg)
                service.repo.save_runtime_state(service.runtime, sync_store=False, touched_sessions=sessions_in_batch)
                service.bump_tree_gen(new_sb_ids=commit_res["touched_ids"])
                _remove_pending_job(service.repo, pjob.window_sha256)
        backfill_missing_span_vectors(service, pjob.span_ids)
        compiled_windows += 1
        touched_ids.extend(commit_res["touched_ids"])

    if remaining_tasks:
        job["tasks"] = remaining_tasks
        _reinsert_job(service, job_id, job)

    return {
        "ok": len(errors) == 0,
        "stage": "deferred_compile",
        "compiled_windows": compiled_windows,
        "touched_ids": touched_ids,
        "errors": errors,
        "next_action": "retry_commit" if errors else "call_sleep_prepare",
    }


def _commit_stretch_cards(
    service: Any,
    job_id: str,
    job: dict[str, Any],
    result_map: dict[str, str],
) -> dict[str, Any]:
    stretches_by_id: dict[str, Stretch] = job["stretches_by_id"]
    banned_by_sid: dict[str, list[str]] = job["banned_by_sid"]
    batch_meta: dict[str, list[str]] = job["batch_meta"]
    as_of_ep = job["as_of_ep"]

    parsed_all: dict[str, Any] = {}
    for tid, sids in batch_meta.items():
        if tid in result_map:
            parsed_all.update(parse_stretch_extraction_response(result_map[tid], set(sids)))

    if stretches_by_id and not parsed_all:
        _reinsert_job(service, job_id, job)
        return {
            "ok": False,
            "stage": "stretch_cards",
            "persisted_stretches": 0,
            "errors": [
                {
                    "task_id": ",".join(batch_meta.keys()),
                    "error": "No valid stretch card objects parsed from specialist output",
                }
            ],
            "next_action": "retry_commit",
        }

    sanitized_count = 0
    omitted_count = 0
    updated_stretches: list[Stretch] = []
    for sid, st in stretches_by_id.items():
        card = parsed_all.get(sid)
        if card is None:
            # Skip omitted items without overwriting with deterministic placeholder card
            omitted_count += 1
            continue
        if st.is_process_bearing and lint_structure_card(card, banned_by_sid[sid]):
            card = sanitize_structure_card(card, banned_by_sid[sid])
            sanitized_count += 1
        if len(st.member_sb_ids) >= 2 and card.stretch_summary:
            st.stretch_summary = card.stretch_summary
        if st.is_process_bearing:
            st.arc_type = card.arc_type
            st.operator_tags = list(card.operator_tags)
            st.slot_expectation = card.slot_expectation
            st.slot_rupture = card.slot_rupture
            st.slot_diagnosis = card.slot_diagnosis
            st.slot_operator = card.slot_operator
        updated_stretches.append(st)

    stretch_repo = SQLiteStretchStore(service.sqlite_path)
    stale_dropped = 0
    persisted = 0
    with service._state_lock:
        valid_ids, _ = _collect_live_valid_stretches(
            service, updated_stretches, as_of_ep=as_of_ep
        )
        validated = [st for st in updated_stretches if st.stretch_id in valid_ids]
        stale_dropped = len(updated_stretches) - len(validated)
        if validated:
            stretch_repo.upsert_stretches(validated)
            persisted = len(validated)
            service._sleep_protocol_cards_upgraded = True

    return {
        "ok": True,
        "stage": "stretch_cards",
        "persisted_stretches": persisted,
        "stale_stretches_dropped": stale_dropped,
        "sanitized_count": sanitized_count,
        "omitted_stretches": omitted_count,
        "next_action": "call_sleep_prepare",
    }


def _commit_stretch_links(
    service: Any,
    job_id: str,
    job: dict[str, Any],
    result_map: dict[str, str],
) -> dict[str, Any]:
    batch_cands: dict[str, list[dict[str, Any]]] = job["batch_cands"]
    all_cands_exhausted = bool(job["all_cands_exhausted"])
    active_sb_ids_snap: list[str] = job["active_sb_ids_snap"]
    live_stored: list[Stretch] = job["live_stored"]
    as_of_ep = job["as_of_ep"]
    now_dt = job["now_dt"]
    now_iso = _utc_now_iso()

    all_verdicts: dict[str, dict[str, Any]] = {}
    all_cands: list[dict[str, Any]] = []
    for tid, b_cands in batch_cands.items():
        all_cands.extend(b_cands)
        if tid in result_map:
            all_verdicts.update(
                parse_pairwise_verification_response(
                    result_map[tid], {str(c["pair_id"]) for c in b_cands}
                )
            )

    if all_cands and not all_verdicts:
        _reinsert_job(service, job_id, job)
        return {
            "ok": False,
            "stage": "stretch_links",
            "links_created": 0,
            "pairs_rejected": 0,
            "errors": [
                {
                    "task_id": ",".join(batch_cands.keys()),
                    "error": "No valid pairwise verdicts parsed from specialist output",
                }
            ],
            "next_action": "retry_commit",
        }

    new_links: list[StretchLink] = []
    new_rejected: list[RejectedStretchPair] = []
    omitted_pairs = 0
    for cand in all_cands:
        sa: Stretch = cand["stretch_a"]
        sb: Stretch = cand["stretch_b"]
        v = all_verdicts.get(str(cand["pair_id"]))
        if v is None:
            # Partial output / omitted pair_id: skip without poisoning rejected_stretch_pairs
            omitted_pairs += 1
            continue
        if v["verdict"] == "ACCEPT" and v["confidence"] >= _MIN_LINK_ACCEPT_CONF:
            dk = _max_iso([sa.known_at, sb.known_at])
            new_links.append(
                StretchLink(
                    link_id=f"SL_{cand['pair_sha256'][:12]}",
                    stretch_a_id=sa.stretch_id,
                    stretch_b_id=sb.stretch_id,
                    link_kind=cand["link_kind"],
                    confidence=round(float(v["confidence"]), 4),
                    slot_alignment=dict(v.get("slot_alignment") or {}),
                    rationale=str(v.get("rationale") or ""),
                    derived_known_at=dk,
                )
            )
        else:
            reason = (
                v["rationale"]
                if v.get("rationale")
                else f"low_confidence:{v['confidence']}"
            )
            new_rejected.append(
                RejectedStretchPair(
                    pair_sha256=cand["pair_sha256"],
                    stretch_a_sha256=sa.stretch_sha256,
                    stretch_b_sha256=sb.stretch_sha256,
                    reject_reason=reason,
                    checked_at=now_iso,
                )
            )

    stretch_repo = SQLiteStretchStore(service.sqlite_path)
    with service._state_lock:
        valid_ids, valid_shas = _collect_live_valid_stretches(
            service, live_stored, as_of_ep=as_of_ep
        )
        val_links = [
            lk
            for lk in new_links
            if lk.stretch_a_id in valid_ids and lk.stretch_b_id in valid_ids
        ]
        val_rej = [
            rp
            for rp in new_rejected
            if rp.stretch_a_sha256 in valid_shas and rp.stretch_b_sha256 in valid_shas
        ]
        if val_links:
            stretch_repo.upsert_stretch_links(val_links)
            service._sleep_protocol_links_minted = True
        if val_rej:
            stretch_repo.record_rejected_pairs(val_rej)
        if all_cands_exhausted and not bool(job.get("is_filtered", False)):
            service.get_inspiration_store().set_stretch_consolidation_watermark_sb_ids(
                active_sb_ids_snap, now=now_dt
            )
            service._sleep_protocol_cards_upgraded = False

    return {
        "ok": True,
        "stage": "stretch_links",
        "links_created": len(val_links),
        "pairs_rejected": len(val_rej),
        "pairs_omitted": omitted_pairs,
        "watermark_advanced": all_cands_exhausted,
        "next_action": "call_sleep_prepare",
    }


def _commit_inspirations(
    service: Any,
    job_id: str,
    job: dict[str, Any],
    result_map: dict[str, str],
) -> dict[str, Any]:
    batch_items: list[tuple[str, Any]] = job["batch_items"]
    gate_by_cid: dict[str, Any] = job["gate_by_cid"]
    cand_by_cid: dict[str, Any] = job["cand_by_cid"]
    active_sb_ids_snap: list[str] = job["active_sb_ids_snap"]
    as_of_clean = job["as_of_clean"]
    as_of_ep = job["as_of_ep"]
    now_dt = job["now_dt"]
    now_iso = str(job["now_iso"])
    expires_iso = str(job["expires_iso"])

    parsed_by_cid: dict[str, dict[str, Any]] = {}
    raw_resp = result_map.get("INSP1") or (next(iter(result_map.values())) if result_map else "[]")
    for row in _extract_json_array(raw_resp):
        cid = str(row.get("cand_id") or "").strip()
        if cid in cand_by_cid:
            parsed_by_cid[cid] = {
                "verdict": str(row.get("verdict") or "REJECT").strip().upper(),
                "content": str(row.get("content") or "").strip(),
                "reason": str(row.get("reason") or "").strip(),
            }

    if batch_items and not parsed_by_cid:
        _reinsert_job(service, job_id, job)
        return {
            "ok": False,
            "stage": "inspirations",
            "discovered_materials": 0,
            "rejected_candidates": 0,
            "errors": [
                {
                    "task_id": "INSP1",
                    "error": "No valid inspiration verdicts parsed from specialist output",
                }
            ],
            "next_action": "retry_commit",
        }

    accepted, rejected, unknown, omitted, stale_dropped = 0, 0, 0, 0, 0
    with service._state_lock:
        insp_store, ep_store_c, meta_store_c = service.get_inspiration_store(), service.get_epistemic_store(), service.get_metabolism_store()
        commit_store = service.runtime.store
        blocked_prov_c = meta_store_c.load_unverified_provisional_ids(as_of=as_of_clean)
        live_rejected = insp_store.load_rejected_sigs()
        live_pool = insp_store.load_active_or_consumed_sigs()
        for cid, cand in batch_items:
            gate = gate_by_cid[cid]
            if cid not in parsed_by_cid:
                omitted += 1
                continue
            verdict_info = parsed_by_cid[cid]
            if verdict_info["verdict"] == "UNKNOWN":
                unknown += 1
                continue
            if verdict_info["verdict"] != "ACCEPT" or not verdict_info["content"]:
                rejected += 1
                insp_store.record_rejection(
                    RejectedInspiration(
                        pair_sig=gate.pair_sig, trigger_kind=cand.trigger_kind,
                        root_anchors=gate.root_anchors, dismissed_material_id="",
                        reason=f"specialist_rejected:{verdict_info.get('reason', '')}",
                        rejected_at=now_iso,
                    )
                )
                continue
            if not cand.support_sb_ids or any(
                not _is_sb_live_canonical(sb_id, commit_store, as_of_ep=as_of_ep)[0]
                or sb_id in blocked_prov_c
                or ep_store_c.is_retracted_by_correction(sb_id, as_of=as_of_clean, store=commit_store)[0]
                for sb_id in cand.support_sb_ids
            ):
                stale_dropped += 1
                continue
            if gate.pair_sig in live_rejected or gate.pair_sig in live_pool:
                continue
            clean_content = sanitize_inspiration_content(verdict_info["content"])
            if insp_store.is_derivation_rejected(cand.trigger_kind, clean_content, cand.support_sb_ids):
                continue
            mat_id = "insp_" + hashlib.sha256(f"{gate.pair_sig}:{now_iso}".encode()).hexdigest()[:12]
            insp_store.insert_material(
                InspirationRecord(
                    material_id=mat_id, pair_sig=gate.pair_sig, trigger_kind=cand.trigger_kind,
                    content=clean_content, anchor_tree_ids=cand.anchor_tree_ids,
                    support_sb_ids=cand.support_sb_ids, created_at=now_iso, expires_at=expires_iso,
                    status="PENDING", priority_score=cand.priority_score,
                )
            )
            live_pool.add(gate.pair_sig)
            accepted += 1

        job_filtered = bool(job.get("is_filtered", False))
        job_allowed = job.get("allowed_sb_ids")
        if job_filtered:
            with insp_store._tx() as conn:
                insp_store._revalidate_in_tx(
                    conn,
                    store=commit_store,
                    now_ep=now_dt.timestamp(),
                    as_of_ep=as_of_ep,
                    allowed_sb_ids=job_allowed,
                )
        else:
            revalidate_pending_inspirations(insp_store, commit_store, now=now_dt, as_of=as_of_clean)
            insp_store.set_discovery_watermark_sb_ids(active_sb_ids_snap, now=now_dt)
            service._sleep_protocol_links_minted = False
        service.bump_tree_gen(force_full_invalidate=True)
        pending_count = len(
            insp_store.list_materials(
                statuses=("PENDING",),
                allowed_sb_ids=job_allowed if job_filtered else None,
            )
        )

    return {
        "ok": True,
        "stage": "inspirations",
        "discovered_materials": accepted,
        "unknown_candidates": unknown,
        "rejected_candidates": rejected,
        "omitted_candidates": omitted,
        "stale_support_dropped": stale_dropped,
        "pending_materials": pending_count,
        "next_action": "call_sleep_prepare",
    }


def _maybe_build_tree_sop_prepare_packet(
    service: Any,
    *,
    as_of_clean: str | None,
    now_iso: str,
    max_tasks: int,
    phase1_body: dict[str, Any] | None,
    stretches: list[Stretch] | None = None,
    stretch_links: list[StretchLink] | None = None,
    explicit_user_id: str | None = None,
    req_scope: str | None = None,
    owner_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Discover uninduced recurring scar clusters and emit read-only `tree_scar_sop` tasks."""
    with service._state_lock:
        if not service.runtime.store.blocks:
            return None
        _, enforce_user, allowed_sb_ids = service._resolve_tenant_scope_filter_locked(
            explicit_user_id=explicit_user_id,
            scope=req_scope,
        )
        eff_mode = (
            "work"
            if (
                service.runtime.compile_profile == "work"
                or service.default_compile_profile == "work"
            )
            else "companion"
        )
        st_list = stretches
        lk_list = stretch_links
        if st_list is None:
            st_repo = SQLiteStretchStore(service.sqlite_path)
            st_list = st_repo.load_stretches()
            lk_list = st_repo.load_stretch_links()
            if allowed_sb_ids is not None:
                st_list = [
                    st
                    for st in st_list
                    if st.member_sb_ids and all(mid in allowed_sb_ids for mid in st.member_sb_ids)
                ]
                kept_st = {st.stretch_id for st in st_list}
                lk_list = [
                    lk
                    for lk in lk_list
                    if lk.stretch_a_id in kept_st and lk.stretch_b_id in kept_st
                ]
        forest = service.get_or_build_project_forest(
            profile_mode=eff_mode,
            scope=req_scope,
            user_id=(explicit_user_id if enforce_user else None),
            as_of=as_of_clean,
            stretches=st_list or None,
            stretch_links=lk_list or None,
            persist=False,
        )
        tree_store = service.get_project_tree_store()
        if allowed_sb_ids is None and as_of_clean is None:
            tree_store.prune_stale_sops(service._live_sop_sb_ids_locked())
        existing_by_sha = {s.sop_sha256: s for s in tree_store.load_sops()}
        live_store_snap = service.runtime.store

    clusters = discover_scar_sop_clusters(
        forest, existing_by_sha=existing_by_sha, known_at=now_iso, store=live_store_snap
    )
    if not clusters:
        return None

    selected = clusters[:max_tasks]
    tasks_out: list[dict[str, Any]] = []
    draft_by_tid: dict[str, ModuleSOP] = {}
    for idx, (draft_sop, scars) in enumerate(selected, start=1):
        tid = f"SOP{idx}"
        draft_by_tid[tid] = draft_sop
        scrubbed_draft = {
            k: scrub_egress_text(getattr(draft_sop, k), trust_zone="cloud", redact_credentials=True, redact_pii=True)
            for k in ("trigger_condition", "anti_pattern", "required_guard")
        }
        tasks_out.append({
            "task_id": tid, "task_type": "tree_scar_sop", "kind": "tree_scar_sop",
            "stable_key": draft_sop.stable_key, "module_glob": draft_sop.module_glob,
            "recurrence_count": draft_sop.recurrence_count, "ratchet_candidate": draft_sop.ratchet_candidate,
            "support_sb_ids": list(draft_sop.support_sb_ids), "draft_sop": scrubbed_draft,
            "prompt": build_tree_scar_sop_prompt(draft_sop, scars, previous_sop=existing_by_sha.get(draft_sop.sop_sha256)),
        })

    job_id = _store_job(
        service,
        {
            **(dict(owner_meta) if owner_meta else {}),
            "stage": "tree_scar_sop",
            "draft_by_tid": draft_by_tid,
            "as_of_ep": _parse_epoch(as_of_clean),
        },
    )
    return {
        "ok": True,
        "stage": "tree_scar_sop",
        "job_id": job_id,
        "remaining_after_batch": max(0, len(clusters) - len(selected)),
        "consolidation": phase1_body.get("consolidation") if phase1_body else None,
        "tasks": tasks_out,
    }


def _commit_tree_scar_sops(
    service: Any,
    job_id: str,
    job: dict[str, Any],
    result_map: dict[str, str],
) -> dict[str, Any]:
    """Validate support_sb_ids live & unsealed under `_state_lock`, then persist refined SOPs."""
    draft_by_tid: dict[str, ModuleSOP] = job["draft_by_tid"]
    as_of_ep: float | None = job.get("as_of_ep")
    committed: list[ModuleSOP] = []
    stale_dropped, omitted, unknown_sops = 0, 0, 0

    with service._state_lock:
        live_store = service.runtime.store
        for tid, draft_sop in draft_by_tid.items():
            if tid not in result_map:
                omitted += 1
                continue
            support_ok = bool(draft_sop.support_sb_ids)
            for sb_id in draft_sop.support_sb_ids:
                is_live, _ = _is_sb_live_canonical(sb_id, live_store, as_of_ep=as_of_ep)
                blk = live_store.block_by_id.get(sb_id)
                if not is_live or blk is None or blk.lifecycle != "active" or blk.forgets:
                    support_ok = False
                    break
                if blk.spans and all(sid in live_store.sealed_span_ids for sid in blk.spans):
                    support_ok = False
                    break
            if not support_ok:
                stale_dropped += 1
                continue
            refined = parse_tree_scar_sop_response(result_map[tid], draft_sop)
            if refined is None:
                unknown_sops += 1
                continue
            committed.append(refined)

        if committed:
            service.get_project_tree_store().upsert_sops(committed)
            service.bump_tree_gen(force_full_invalidate=True)

    return {
        "ok": True, "stage": "tree_scar_sop", "committed_sops": len(committed),
        "unknown_sops": unknown_sops, "sop_ids": [s.sop_id for s in committed],
        "ratchet_candidates": sum(1 for s in committed if s.ratchet_candidate),
        "stale_support_dropped": stale_dropped, "omitted_tasks": omitted,
        "next_action": "call_sleep_prepare",
    }
