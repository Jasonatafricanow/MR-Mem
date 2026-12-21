"""Zero-LLM read-only structured timeline export & unified Stretch overlay loader."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from mr_mem_aml.redaction import scrub_egress_text
from mr_mem_aml.truespan.bitemporal_a4r import parse_iso_utc
from mr_mem_aml.truespan.colocated_redaction import build_colocated_span_redactor
from mr_mem_aml.truespan.contract import FORGET_DIRECTIVE_GUARD_RE as _FORGET_DIRECTIVE_GUARD_RE
from mr_mem_aml.truespan.engine import TrueSpanStore
from mr_mem_aml.truespan.project_tree import build_emergent_project_trees
from mr_mem_aml.truespan.stretch import SQLiteStretchStore, build_stretches_from_store


def _ts_le_epoch(ts: str | None, as_of_ep: float | None) -> bool:
    if as_of_ep is None or not ts:
        return True
    dt = parse_iso_utc(ts)
    return dt is None or dt.timestamp() <= as_of_ep + 1e-6


def load_effective_stretches(
    store: TrueSpanStore,
    sqlite_path: Path,
    *,
    as_of_raw: str | None = None,
    as_of_ep: float | None = None,
    vis_ids: Collection[str] | None = None,
) -> tuple[list[Any], list[Any]]:
    """Merge persisted SQLite stretches/links with live DAG stretches without member-set duplicates."""
    eff_ep = as_of_ep
    if eff_ep is None and as_of_raw:
        dt_ao = parse_iso_utc(as_of_raw)
        if dt_ao is not None:
            eff_ep = dt_ao.timestamp()

    live_built = build_stretches_from_store(store, as_of=as_of_raw)
    if not sqlite_path.exists():
        return (
            [
                lb
                for lb in live_built
                if lb.member_sb_ids
                and _ts_le_epoch(lb.known_at, eff_ep)
                and (vis_ids is None or any(mid in vis_ids for mid in lb.member_sb_ids))
            ],
            [],
        )

    s_repo = SQLiteStretchStore(sqlite_path)
    stored_st = s_repo.load_stretches(as_of=as_of_raw)
    visible_links = [
        lk
        for lk in s_repo.load_stretch_links(as_of=as_of_raw)
        if _ts_le_epoch(lk.derived_known_at, eff_ep)
    ]
    valid_stored = [
        st
        for st in stored_st
        if st.member_sb_ids
        and _ts_le_epoch(st.known_at, eff_ep)
        and (vis_ids is None or any(mid in vis_ids for mid in st.member_sb_ids))
    ]
    by_members = {frozenset(s.member_sb_ids): s for s in valid_stored}
    effective = list(valid_stored)
    for lb in live_built:
        if (
            lb.member_sb_ids
            and _ts_le_epoch(lb.known_at, eff_ep)
            and frozenset(lb.member_sb_ids) not in by_members
            and (vis_ids is None or any(mid in vis_ids for mid in lb.member_sb_ids))
        ):
            effective.append(lb)
    return effective, visible_links


def empty_timeline_export_response(
    user_id: str,
    payload: Mapping[str, Any],
    *,
    enforced_read_tier: str | None = None,
) -> dict[str, Any]:
    """Canonical empty response when a per-user tenant DB has not been initialized yet."""
    return {
        "engine_mode": "truespan_v41",
        "user_id": user_id,
        "as_of": payload.get("as_of"),
        "requested_sb_ids": list(payload.get("sb_ids") or ()),
        "matched_seed_count": 0,
        "blocks": [],
        "spans": [],
        "stretches": [],
        "stretch_links": [],
        "project_trees": [],
        "cross_tree_analogies": [],
        "read_tier": enforced_read_tier or "full",
    }


def export_timeline_for_service(
svc: Any,
    payload: Mapping[str, Any],
    *,
    enforced_read_tier: str | None = None,
) -> dict[str, Any]:
    """POST /v1/memory/export_timeline: zero-LLM, non-truncated read-only export of exact SBs,
    raw spans, Stretch cognitive arcs (4-slot cards), StretchLinks, and fused ProjectTrees."""
    if not isinstance(payload, Mapping):
        raise ValueError("JSON object required")
    user_id = str(payload.get("user_id") or "default").strip() or "default"
    raw_sb_ids = payload.get("sb_ids")
    if raw_sb_ids is not None and not isinstance(raw_sb_ids, (list, tuple)):
        raise ValueError("sb_ids must be a list of SB identifiers")
    req_sb_ids: list[str] = []
    seen_req: set[str] = set()
    for raw_gid in (raw_sb_ids or ()):
        gid = str(raw_gid or "").strip().upper()
        if gid and gid not in seen_req:
            seen_req.add(gid)
            req_sb_ids.append(gid)

    tree_id_filter = str(payload.get("tree_id") or "").strip() or None
    start_ts_raw = str(payload.get("start_ts") or "").strip() or None
    end_ts_raw = str(payload.get("end_ts") or "").strip() or None
    as_of_raw = str(payload.get("as_of") or "").strip() or None
    include_spans = bool(payload.get("include_spans", True))
    if enforced_read_tier == "abstract_only":
        include_spans = False
    include_stretches = bool(payload.get("include_stretches", True))
    include_project_tree = bool(payload.get("include_project_tree", True))
    try:
        expand_hops = max(0, min(2, int(payload.get("expand_hops", 1))))
    except (TypeError, ValueError) as exc:
        raise ValueError("expand_hops must be an integer 0..2") from exc
    try:
        max_blocks = max(1, min(2000, int(payload.get("max_blocks", 500))))
    except (TypeError, ValueError) as exc:
        raise ValueError("max_blocks must be an integer 1..2000") from exc


    def _to_epoch(raw: str | None) -> float | None:
        dt = parse_iso_utc(raw) if raw else None
        return dt.timestamp() if dt is not None else None

    as_of_ep = _to_epoch(as_of_raw)
    start_ep = _to_epoch(start_ts_raw)
    end_ep = _to_epoch(end_ts_raw)

    def _sb_num(gid: str) -> int:
        return int(gid[1:]) if len(gid) >= 2 and gid[0] in ("N", "n") and gid[1:].isdigit() else 10**9

    def _ts_le_as_of(ts: str | None) -> bool:
        if as_of_ep is None or not ts:
            return True
        dt = parse_iso_utc(ts)
        return dt is None or dt.timestamp() <= as_of_ep + 1e-6

    with svc._state_lock:
        store = svc.runtime.store
        vis_by_id: dict[str, Any] = {}
        for blk in store.blocks:
            if (
                blk.lifecycle != "active"
                or blk.forgets
                or _FORGET_DIRECTIVE_GUARD_RE.search(blk.text or "")
            ):
                continue
            if as_of_ep is not None:
                if blk.timestamp:
                    if not _ts_le_as_of(blk.timestamp):
                        continue
                else:
                    if any(
                        store.span_by_id[s].timestamp
                        and not _ts_le_as_of(store.span_by_id[s].timestamp)
                        for s in blk.spans
                        if s in store.span_by_id
                    ):
                        continue
            vis_by_id[blk.global_id] = blk

        pre_vecs: dict[str, np.ndarray] = {}
        if vis_by_id and (include_project_tree or tree_id_filter):
            ro = svc.runtime.readout()
            for bi, blk in enumerate(store.blocks):
                if blk.global_id in vis_by_id and bi < len(ro.v_sbs):
                    pre_vecs[blk.global_id] = ro.v_sbs[bi]

        effective_stretches: list[Any] = []
        visible_links: list[Any] = []
        if vis_by_id and (include_stretches or include_project_tree or tree_id_filter or expand_hops > 0):
            effective_stretches, visible_links = load_effective_stretches(
                store,
                svc.sqlite_path,
                as_of_raw=as_of_raw,
                as_of_ep=as_of_ep,
                vis_ids=vis_by_id,
            )

        forest = None
        if vis_by_id and (include_project_tree or tree_id_filter):
            forest = build_emergent_project_trees(
                store,
                svc.encode_fn,
                precomputed_sb_vecs=pre_vecs,
                stretches=effective_stretches or None,
                stretch_links=visible_links or None,
                as_of=as_of_raw,
            )

        seed_ids: set[str] = set()
        has_explicit_seed = bool(req_sb_ids or tree_id_filter)
        for gid in req_sb_ids:
            if gid in vis_by_id:
                seed_ids.add(gid)

        if tree_id_filter and forest is not None:
            def _find_node(nodes):
                for n in nodes:
                    if n.tree_id == tree_id_filter:
                        return n
                    hit = _find_node(n.children)
                    if hit is not None:
                        return hit
                return None

            matched_node = _find_node(forest.trees)
            if matched_node is not None:
                for gid in matched_node.active_sb_ids:
                    if gid in vis_by_id:
                        seed_ids.add(gid)

        if has_explicit_seed:
            selected_ids = set(seed_ids)
            stretch_by_id = {st.stretch_id: st for st in effective_stretches}
            sb_to_stretches: dict[str, list[Any]] = {}
            for st in effective_stretches:
                for mid in st.member_sb_ids:
                    sb_to_stretches.setdefault(mid, []).append(st)

            frontier = set(selected_ids)
            for _ in range(expand_hops):
                nxt: set[str] = set()
                for gid in frontier:
                    blk = vis_by_id.get(gid)
                    if blk is None:
                        continue
                    for nb in (
                        *blk.after,
                        *blk.continued_by,
                        *blk.updates,
                        *blk.updated_by,
                        *blk.contradicts,
                        *blk.contradicted_by,
                    ):
                        if nb in vis_by_id and nb not in selected_ids:
                            nxt.add(nb)
                    for st in sb_to_stretches.get(gid, ()):
                        for mid in (*st.member_sb_ids, *st.revises_sb_ids):
                            if mid in vis_by_id and mid not in selected_ids:
                                nxt.add(mid)
                selected_ids.update(nxt)
                frontier = nxt

            if expand_hops >= 1 and visible_links and stretch_by_id:
                touched_st_ids = {
                    st.stretch_id
                    for gid in selected_ids
                    for st in sb_to_stretches.get(gid, ())
                }
                for lk in visible_links:
                    if lk.link_kind != "CROSS_SESSION_BRIDGE":
                        continue
                    other_id = None
                    if lk.stretch_a_id in touched_st_ids and lk.stretch_b_id not in touched_st_ids:
                        other_id = lk.stretch_b_id
                    elif lk.stretch_b_id in touched_st_ids and lk.stretch_a_id not in touched_st_ids:
                        other_id = lk.stretch_a_id
                    if other_id and other_id in stretch_by_id:
                        for mid in stretch_by_id[other_id].member_sb_ids:
                            if mid in vis_by_id:
                                selected_ids.add(mid)
        else:
            selected_ids = set(vis_by_id.keys())

        # Optional occurred_at window filter
        if start_ep is not None or end_ep is not None:
            windowed: set[str] = set()
            for gid in selected_ids:
                blk = vis_by_id[gid]
                occ_str = blk.occurred_at_hint or blk.timestamp
                dt = parse_iso_utc(occ_str) if occ_str else None
                if dt is None:
                    windowed.add(gid)
                    continue
                ep = dt.timestamp()
                if start_ep is not None and ep < start_ep:
                    continue
                if end_ep is not None and ep > end_ep:
                    continue
                windowed.add(gid)
            selected_ids = windowed

        ordered_gids = sorted(
            selected_ids,
            key=lambda g: (
                str(vis_by_id[g].occurred_at_hint or vis_by_id[g].timestamp or ""),
                _sb_num(g),
            ),
        )[:max_blocks]
        ordered_set = set(ordered_gids)

        redact_span_text = build_colocated_span_redactor(store) if include_spans else None
        sealed_sids = store.sealed_span_ids
        spans_by_out_id: dict[str, dict[str, Any]] = {}
        spans_out: list[dict[str, Any]] = []
        if include_spans and redact_span_text is not None:
            seen_span_ids: set[str] = set()
            for gid in ordered_gids:
                blk = vis_by_id[gid]
                for sid in blk.spans:
                    if sid in seen_span_ids or sid in sealed_sids or sid not in store.span_by_id:
                        continue
                    seen_span_ids.add(sid)
                    sp = store.span_by_id[sid]
                    if as_of_ep is not None and sp.timestamp and not _ts_le_as_of(sp.timestamp):
                        continue
                    redacted_txt = (redact_span_text(sp) or "").strip()
                    if not redacted_txt or _FORGET_DIRECTIVE_GUARD_RE.search(redacted_txt):
                        continue
                    clean_txt = scrub_egress_text(
                        redacted_txt,
                        trust_zone="cloud",
                        redact_credentials=True,
                        redact_pii=False,
                    )
                    sp_entry = {
                        "span_id": sp.span_id,
                        "msg_id": sp.msg_id,
                        "session_id": sp.session_id,
                        "role": sp.role,
                        "speaker": sp.speaker,
                        "timestamp": sp.timestamp,
                        "source_kind": sp.source_kind,
                        "full_text": clean_txt,
                    }
                    spans_by_out_id[sid] = sp_entry
                    spans_out.append(sp_entry)

        blocks_out: list[dict[str, Any]] = []
        for gid in ordered_gids:
            blk = vis_by_id[gid]
            visible_blk_spans = (
                [sid for sid in blk.spans if sid in spans_by_out_id]
                if include_spans
                else [sid for sid in blk.spans if sid not in sealed_sids]
            )
            blocks_out.append(
                {
                    "global_id": blk.global_id,
                    "session_id": blk.session_id,
                    "text": blk.text,
                    "timestamp": blk.timestamp,
                    "occurred_at_hint": blk.occurred_at_hint,
                    "standing": bool(blk.standing),
                    "facets": list(blk.facets),
                    "spans": visible_blk_spans,
                    "after": [x for x in blk.after if x in vis_by_id],
                    "updates": [x for x in blk.updates if x in vis_by_id],
                    "updated_by": [x for x in blk.updated_by if x in vis_by_id],
                    "contradicts": [x for x in blk.contradicts if x in vis_by_id],
                    "contradicted_by": [x for x in blk.contradicted_by if x in vis_by_id],
                    "is_seed": gid in seed_ids,
                }
            )

        stretches_out: list[dict[str, Any]] = []
        selected_stretch_ids: set[str] = set()
        if include_stretches:
            rel_stretches = [
                st
                for st in effective_stretches
                if any(mid in ordered_set for mid in st.member_sb_ids)
            ]
            rel_stretches.sort(
                key=lambda s: (s.occurred_start or "", s.occurred_end or "", s.stretch_id)
            )
            for st in rel_stretches:
                selected_stretch_ids.add(st.stretch_id)
                stretches_out.append(
                    {
                        "stretch_id": st.stretch_id,
                        "head_sb_id": st.head_sb_id,
                        "tail_sb_id": st.tail_sb_id,
                        "member_sb_ids": [m for m in st.member_sb_ids if m in vis_by_id],
                        "revises_sb_ids": [m for m in st.revises_sb_ids if m in vis_by_id],
                        "session_ids": list(st.session_ids),
                        "is_closed": bool(st.is_closed),
                        "is_process_bearing": bool(st.is_process_bearing),
                        "stretch_summary": st.stretch_summary,
                        "arc_type": st.arc_type,
                        "operator_tags": list(st.operator_tags),
                        "slot_expectation": st.slot_expectation,
                        "slot_rupture": st.slot_rupture,
                        "slot_diagnosis": st.slot_diagnosis,
                        "slot_operator": st.slot_operator,
                        "occurred_start": st.occurred_start,
                        "occurred_end": st.occurred_end,
                        "known_at": st.known_at,
                    }
                )

        links_out: list[dict[str, Any]] = []
        if include_stretches and selected_stretch_ids:
            for lk in visible_links:
                if lk.stretch_a_id in selected_stretch_ids or lk.stretch_b_id in selected_stretch_ids:
                    links_out.append(
                        {
                            "link_id": lk.link_id,
                            "stretch_a_id": lk.stretch_a_id,
                            "stretch_b_id": lk.stretch_b_id,
                            "link_kind": lk.link_kind,
                            "confidence": round(float(lk.confidence), 4),
                            "slot_alignment": dict(lk.slot_alignment or {}),
                            "rationale": lk.rationale,
                            "derived_known_at": lk.derived_known_at,
                        }
                    )

        trees_out: list[dict[str, Any]] = []
        cross_tree_analogies_out: list[dict[str, Any]] = []
        if include_project_tree and forest is not None:
            matched_tids: set[str] = set()
            for node in forest.trees:
                if tree_id_filter and node.tree_id != tree_id_filter and not any(
                    c.tree_id == tree_id_filter for c in node.children
                ):
                    continue
                if not has_explicit_seed or any(gid in ordered_set for gid in node.active_sb_ids):
                    matched_tids.add(node.tree_id)
                    trees_out.append(node.to_dict())
            for an in forest.cross_tree_analogies:
                if not matched_tids or any(t in matched_tids for t in (*an["tree_a_ids"], *an["tree_b_ids"])):
                    cross_tree_analogies_out.append(an)

    return {
        "engine_mode": "truespan_v41",
        "user_id": user_id,
        "as_of": as_of_raw,
        "requested_sb_ids": req_sb_ids,
        "matched_seed_count": len(seed_ids),
        "blocks": blocks_out,
        "spans": spans_out,
        "stretches": stretches_out,
        "stretch_links": links_out,
        "project_trees": trees_out,
        "cross_tree_analogies": cross_tree_analogies_out,
        "read_tier": enforced_read_tier or "full",
    }
