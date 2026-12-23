"""Deterministic Phase-1 Stage-D BitemporalA4R consolidation for TrueSpanV41Service."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np

from mr_mem_aml.truespan.bitemporal_a4r import BitemporalA4RRuntime, BitemporalBlock
from mr_mem_aml.truespan.engine import TrueSpanStore
from mr_mem_aml.truespan.runtime_modes import _normalize_iso_timestamp
from mr_mem_aml.truespan.security import span_matches_tenant_and_scope
from mr_mem_aml.truespan.service_guards import snapshot_truespan_store
from mr_mem_aml.truespan.storage_sqlite import SCHEMA_VERSION

if TYPE_CHECKING:
    from mr_mem_aml.truespan.service import TrueSpanV41Service


def _snapshot_phase1_inputs_locked(
    service: TrueSpanV41Service,
    *,
    explicit_user_id: str | None,
    scope: str | None,
) -> tuple[TrueSpanStore, int, dict[str, np.ndarray]]:
    with service._state_lock:
        s_idx, enforce_user, allowed_sb_ids = service._resolve_tenant_scope_filter_locked(
            explicit_user_id=explicit_user_id,
            scope=scope,
        )
        is_filtered = allowed_sb_ids is not None
        ro = service.runtime.readout() if service.runtime.store.blocks else None
        if is_filtered:
            filtered_view = service._filter_store_by_scope(
                service.runtime.store,
                s_idx or {},
                scope,
                user_id=explicit_user_id,
                enforce_user=enforce_user,
            )
            store_snap = snapshot_truespan_store(filtered_view)
        else:
            store_snap = snapshot_truespan_store(service.runtime.store)
        last_cons_idx = 0 if is_filtered else int(service.runtime._last_consolidated_sb_idx)
        cached_vec_by_text: dict[str, np.ndarray] = {}
        if ro is not None and len(ro.v_sbs) == len(service.runtime.store.blocks):
            for bi, b in enumerate(service.runtime.store.blocks):
                if allowed_sb_ids is not None and b.global_id not in allowed_sb_ids:
                    continue
                if b.text not in cached_vec_by_text:
                    cached_vec_by_text[b.text] = ro.v_sbs[bi].copy()
        return store_snap, last_cons_idx, cached_vec_by_text


def _compute_bitemporal_mature_lines(
    service: TrueSpanV41Service, store_snap: TrueSpanStore,
    cached_vec_by_text: dict[str, np.ndarray], *, as_of: str,
) -> tuple[list[tuple[str, tuple[str, ...]]], int, list[tuple[str, str]]]:
    b_blocks: list[BitemporalBlock] = []
    off_diagonal_count = 0
    dom = "companion" if (service.runtime.compile_profile == "companion" or service.default_compile_profile == "companion") else "work"
    for b in store_snap.blocks:
        if b.lifecycle != "active":
            continue
        known_ts = _normalize_iso_timestamp(b.timestamp)
        if b.occurred_at_hint:
            occ_ts = _normalize_iso_timestamp(b.occurred_at_hint, fallback=known_ts)
            if occ_ts != known_ts:
                off_diagonal_count += 1
        else:
            occ_ts = known_ts
        b_blocks.append(
            BitemporalBlock(
                block_id=b.global_id, text=b.text, domain=dom, session_id=b.session_id,
                raw_span_ids=tuple(b.spans), occurred_start=occ_ts, occurred_end=occ_ts,
                known_at=known_ts, explicit_after=tuple(b.after), updates=tuple(b.updates),
                contradicts=tuple(b.contradicts), forgets=tuple(b.forgets),
                facets=tuple(b.facets), standing=b.standing,
            )
        )

    if len(b_blocks) < 2:
        return [], off_diagonal_count, []

    def _cached_encode_matter(texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, service.vector_dim), dtype=np.float32)
        missing = [t for t in texts if t not in cached_vec_by_text]
        if missing:
            enc = service.encode_fn(missing)
            for t, v in zip(missing, enc, strict=True):
                cached_vec_by_text[t] = v
        return np.vstack([cached_vec_by_text[t] for t in texts]).astype(np.float32)

    rt_a4r = BitemporalA4RRuntime(encode_matter_fn=_cached_encode_matter)
    rt_a4r.add_blocks(b_blocks)
    snap_a4r = rt_a4r.snapshot_at(as_of)
    mature_lines_ids = [(ln.line_id, tuple(ln.block_ids)) for ln in snap_a4r.mature_lines]
    directed_edges = [(u, v) for u, v, _ in snap_a4r.directed_edges]
    return mature_lines_ids, off_diagonal_count, directed_edges


def _snap_active_facets_locked(
    service: TrueSpanV41Service,
    allowed_sb_ids: set[str] | None,
) -> tuple[int, list[str]]:
    facets_snapped = 0
    mutated_sb_ids: list[str] = []
    for b in service.runtime.store.blocks:
        if b.lifecycle != "active" or not b.facets:
            continue
        if allowed_sb_ids is not None and b.global_id not in allowed_sb_ids:
            continue
        new_fcs: list[str] = []
        changed_fc = False
        for fc in b.facets:
            nf = service.runtime.normalize_facet_label(fc)
            if nf != fc:
                facets_snapped += 1
                changed_fc = True
            if nf and nf not in new_fcs:
                new_fcs.append(nf)
        if changed_fc or new_fcs != b.facets:
            b.facets = new_fcs
            mutated_sb_ids.append(b.global_id)
    return facets_snapped, mutated_sb_ids


def _collect_drift_pairs_and_siblings_locked(
    store: TrueSpanStore,
    mature_lines_ids: list[tuple[str, tuple[str, ...]]],
    *,
    last_cons_idx: int,
    auto_wire: bool,
    allowed_sb_ids: set[str] | None,
    mutated_sb_ids: list[str],
) -> tuple[dict[int, set[int]], list[dict[str, Any]]]:
    id_to_bi = {b.global_id: idx for idx, b in enumerate(store.blocks)}
    sibs: dict[int, set[int]] = defaultdict(set)
    uncovered_drift_pairs: list[dict[str, Any]] = []
    seen_pairs = {
        tuple(sorted((b.global_id, r)))
        for b in store.blocks
        for r in (b.after + b.updates + b.forgets + b.contradicts)
    }
    for line_id, block_ids in mature_lines_ids:
        live_block_ids = [
            nid
            for nid in block_ids
            if nid in id_to_bi
            and store.blocks[id_to_bi[nid]].lifecycle == "active"
            and (allowed_sb_ids is None or nid in allowed_sb_ids)
        ]
        bis = [id_to_bi[nid] for nid in live_block_ids]
        for bi in bis:
            sibs[bi].update(bis)
            sibs[bi].discard(bi)
        for idx_b in range(len(live_block_ids) - 1):
            u_id, v_id = live_block_ids[idx_b], live_block_ids[idx_b + 1]
            u_bi, v_bi = id_to_bi[u_id], id_to_bi[v_id]
            if max(u_bi, v_bi) < last_cons_idx:
                continue
            bu, bv = store.blocks[u_bi], store.blocks[v_bi]
            if bu.session_id == bv.session_id:
                continue
            key = tuple(sorted((u_id, v_id)))
            if key in seen_pairs:
                continue
            seen_pairs.add(key)
            uncovered_drift_pairs.append(
                {
                    "earlier_id": u_id,
                    "earlier_session": bu.session_id,
                    "earlier_text": bu.text,
                    "later_id": v_id,
                    "later_session": bv.session_id,
                    "later_text": bv.text,
                    "line_id": line_id,
                }
            )
            if auto_wire and u_id not in bv.after and u_id not in bv.updates:
                bv.after.append(u_id)
                if v_id not in bu.continued_by:
                    bu.continued_by.append(v_id)
                if bv.global_id not in mutated_sb_ids:
                    mutated_sb_ids.append(bv.global_id)
    return sibs, uncovered_drift_pairs


def _compute_phase1_store_stats(
    store: TrueSpanStore,
    *,
    s_idx: Mapping[str, Mapping[str, Any]] | None,
    explicit_user_id: str | None,
    scope: str | None,
    enforce_user: bool,
    allowed_sb_ids: set[str] | None,
) -> dict[str, int]:
    if allowed_sb_ids is None:
        return {
            "spans": len(store.spans),
            "blocks": len(store.blocks),
            "active_blocks": sum(1 for b in store.blocks if b.lifecycle == "active"),
            "sealed_spans": len(store.sealed_span_ids),
            "noop_spans": len(store.noop_span_ids),
        }
    vis_spans_cnt = sum(
        1
        for sp in store.spans
        if span_matches_tenant_and_scope(
            sp.span_id,
            s_idx,
            user_id=explicit_user_id,
            scope=scope,
            enforce_user=enforce_user,
        )
    )
    vis_sealed_cnt = sum(
        1
        for sid in store.sealed_span_ids
        if span_matches_tenant_and_scope(
            sid,
            s_idx,
            user_id=explicit_user_id,
            scope=scope,
            enforce_user=enforce_user,
        )
    )
    vis_noop_cnt = sum(
        1
        for sid in store.noop_span_ids
        if span_matches_tenant_and_scope(
            sid,
            s_idx,
            user_id=explicit_user_id,
            scope=scope,
            enforce_user=enforce_user,
        )
    )
    return {
        "spans": vis_spans_cnt,
        "blocks": len(allowed_sb_ids),
        "active_blocks": len(allowed_sb_ids),
        "sealed_spans": vis_sealed_cnt,
        "noop_spans": vis_noop_cnt,
    }


def consolidate_phase1_unlocked(
    service: TrueSpanV41Service,
    *,
    as_of: str,
    auto_wire: bool = False,
    explicit_user_id: str | None = None,
    scope: str | None = None,
) -> dict[str, Any]:
    """Run deterministic Phase-1 Stage-D consolidation + WAL patch (caller holds `_sleep_lock`)."""
    # Phase 1A: Brief read-only snapshot under _state_lock
    store_snap, last_cons_idx, cached_vec_by_text = _snapshot_phase1_inputs_locked(
        service, explicit_user_id=explicit_user_id, scope=scope
    )

    # Phase 1B: Heavy BitemporalA4R trajectory computation outside _state_lock
    mature_lines_ids, off_diagonal_count, directed_edges = _compute_bitemporal_mature_lines(
        service, store_snap, cached_vec_by_text, as_of=as_of
    )

    # Phase 1C: Brief commit under _state_lock (facets + Stage D siblings + WAL patch)
    with service._state_lock:
        store = service.runtime.store
        s_idx_c, enforce_user_c, allowed_sb_ids_c = service._resolve_tenant_scope_filter_locked(
            explicit_user_id=explicit_user_id,
            scope=scope,
        )
        is_filtered_c = allowed_sb_ids_c is not None
        facets_snapped, mutated_sb_ids = _snap_active_facets_locked(service, allowed_sb_ids_c)
        sibs, uncovered_drift_pairs = _collect_drift_pairs_and_siblings_locked(
            store,
            mature_lines_ids,
            last_cons_idx=last_cons_idx,
            auto_wire=auto_wire,
            allowed_sb_ids=allowed_sb_ids_c,
            mutated_sb_ids=mutated_sb_ids,
        )

        prev_idx = service.runtime._last_consolidated_sb_idx
        if is_filtered_c:
            merged_sibs = {
                k: set(v) for k, v in (service.runtime._cached_stage_d_siblings or {}).items()
            }
            for k, v in sibs.items():
                merged_sibs[k] = set(v)
            service.runtime._cached_stage_d_siblings = merged_sibs
        else:
            service.runtime._cached_stage_d_siblings = dict(sibs)
            service.runtime._cached_stage_d_directed_edges = list(directed_edges)
            service.runtime._last_consolidated_sb_idx = len(store.blocks)
        if service.runtime._readout_cache is not None and mutated_sb_ids:
            service.runtime._last_sync_telemetry = (
                service.runtime._readout_cache.sync_incremental()
            )
        consol = {
            "consolidated_from_sb_idx": prev_idx,
            "consolidated_to_sb_idx": service.runtime._last_consolidated_sb_idx,
            "facets_snapped": facets_snapped,
            "off_diagonal_bitemporal_blocks": off_diagonal_count,
            "mature_lines": len(mature_lines_ids),
            "uncovered_cross_session_drift_pairs": uncovered_drift_pairs,
        }
        service.repo.save_sleep_patch(
            store,
            window_id="W_SLEEP_CONSOLIDATE",
            compile_profile=service.runtime.compile_profile or "companion",
            mutated_sb_ids=mutated_sb_ids,
            encode_fn=service.encode_fn,
            stage_d_siblings=service.runtime._cached_stage_d_siblings or None,
        )
        service.repo.save_runtime_state(
            service.runtime, sync_store=False, touched_sessions=()
        )
        service.bump_tree_gen(force_full_invalidate=True)
        integrity = service.repo.verify_integrity()
        healthy = all(v == 0 for v in integrity.values())
        store_stats_out = _compute_phase1_store_stats(
            store,
            s_idx=s_idx_c,
            explicit_user_id=explicit_user_id,
            scope=scope,
            enforce_user=enforce_user_c,
            allowed_sb_ids=allowed_sb_ids_c,
        )
        return {
            "status": "ok" if healthy else "degraded",
            "healthy": healthy,
            "engine_mode": "truespan_v41",
            "schema_version": SCHEMA_VERSION,
            "integrity": integrity,
            "consolidation": consol,
            "store_stats": store_stats_out,
        }
