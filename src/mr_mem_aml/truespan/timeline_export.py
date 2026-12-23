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
from mr_mem_aml.truespan.security import (
    InvalidRequest,
    block_matches_tenant_and_scope,
    extract_explicit_user_id,
    scrub_abstract_only_text,
    should_enforce_shared_user_filter,
    span_matches_tenant_and_scope,
)
from mr_mem_aml.truespan.stretch import SQLiteStretchStore, build_stretches_from_store


def _ts_le_epoch(ts: str | None, as_of_ep: float | None) -> bool:
    if as_of_ep is None or not ts:
        return True
    dt = parse_iso_utc(ts)
    return dt is None or dt.timestamp() <= as_of_ep + 1e-6


def load_effective_stretches(
    store: TrueSpanStore, sqlite_path: Path, *,
    as_of_raw: str | None = None, as_of_ep: float | None = None,
    vis_ids: Collection[str] | None = None, strict_vis: bool = False,
    stage_d_directed_edges: Collection[tuple[str, str]] | None = None,
) -> tuple[list[Any], list[Any]]:
    """Merge persisted SQLite stretches/links with live DAG stretches without member-set duplicates."""
    eff_ep = as_of_ep
    if eff_ep is None and as_of_raw:
        dt_ao = parse_iso_utc(as_of_raw)
        if dt_ao is not None:
            eff_ep = dt_ao.timestamp()

    def _members_visible(member_ids: Collection[str]) -> bool:
        if vis_ids is None:
            return True
        return (bool(member_ids) and all(mid in vis_ids for mid in member_ids)) if strict_vis else any(mid in vis_ids for mid in member_ids)

    edges_seq = list(stage_d_directed_edges) if stage_d_directed_edges is not None else None
    live_built = build_stretches_from_store(store, as_of=as_of_raw, stage_d_directed_edges=edges_seq)
    if not sqlite_path.exists():
        return (
            [
                lb
                for lb in live_built
                if lb.member_sb_ids
                and _ts_le_epoch(lb.known_at, eff_ep)
                and _members_visible(lb.member_sb_ids)
            ],
            [],
        )

    s_repo = SQLiteStretchStore(sqlite_path)
    stored_st = s_repo.load_stretches(as_of=as_of_raw)
    valid_stored = [
        st
        for st in stored_st
        if st.member_sb_ids
        and _ts_le_epoch(st.known_at, eff_ep)
        and _members_visible(st.member_sb_ids)
    ]
    by_members = {frozenset(s.member_sb_ids): s for s in valid_stored}
    effective = list(valid_stored)
    for lb in live_built:
        if (
            lb.member_sb_ids
            and _ts_le_epoch(lb.known_at, eff_ep)
            and frozenset(lb.member_sb_ids) not in by_members
            and _members_visible(lb.member_sb_ids)
        ):
            effective.append(lb)
    eff_ids = {s.stretch_id for s in effective}
    visible_links = [
        lk
        for lk in s_repo.load_stretch_links(as_of=as_of_raw)
        if _ts_le_epoch(lk.derived_known_at, eff_ep)
        and (
            not strict_vis
            or (lk.stretch_a_id in eff_ids and lk.stretch_b_id in eff_ids)
        )
    ]
    return effective, visible_links


def _scrub_project_tree_dict_abstract_only(node: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(node)
    if isinstance(out.get("root_signature"), str):
        out["root_signature"] = scrub_abstract_only_text(out["root_signature"])
    if isinstance(out.get("root_anchors"), list):
        out["root_anchors"] = [
            scrub_abstract_only_text(a) if isinstance(a, str) else a
            for a in out["root_anchors"]
        ]
    if isinstance(out.get("scars"), list):
        clean_scars: list[Any] = []
        for sc in out["scars"]:
            if not isinstance(sc, Mapping):
                continue
            sc_d = dict(sc)
            sc_d["module_ids"] = []
            if isinstance(sc_d.get("rupture_summary"), str):
                sc_d["rupture_summary"] = scrub_abstract_only_text(sc_d["rupture_summary"])
            if isinstance(sc_d.get("guard_summary"), str):
                sc_d["guard_summary"] = scrub_abstract_only_text(sc_d["guard_summary"])
            clean_scars.append(sc_d)
        out["scars"] = clean_scars
    if isinstance(out.get("children"), list):
        out["children"] = [
            _scrub_project_tree_dict_abstract_only(c)
            for c in out["children"]
            if isinstance(c, Mapping)
        ]
    return out


def _scrub_slot_alignment_abstract_only(val: Any) -> Any:
    if isinstance(val, str):
        return scrub_abstract_only_text(val)
    if isinstance(val, Mapping):
        return {k: _scrub_slot_alignment_abstract_only(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_scrub_slot_alignment_abstract_only(v) for v in val]
    return val


def empty_timeline_export_response(
    user_id: str,
    payload: Mapping[str, Any],
    *,
    enforced_read_tier: str | None = None,
) -> dict[str, Any]:
    """Canonical empty response when a per-user tenant DB has not been initialized yet."""
    is_abstract_only = (enforced_read_tier == "abstract_only") or bool(
        payload.get("disallow_raw_spans", False)
    )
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
        "read_tier": "abstract_only" if is_abstract_only else (enforced_read_tier or "full"),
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
    explicit_user_id = extract_explicit_user_id(payload)
    user_id = explicit_user_id or "default"
    raw_scope = payload.get("scope")
    if raw_scope is not None and not isinstance(raw_scope, str):
        raise InvalidRequest("scope must be a string")
    req_scope = raw_scope.strip() if isinstance(raw_scope, str) and raw_scope.strip() else None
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
    is_abstract_only = (enforced_read_tier == "abstract_only") or bool(
        payload.get("disallow_raw_spans", False)
    )
    include_spans = bool(payload.get("include_spans", True)) and (not is_abstract_only)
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
        scope_index: Mapping[str, Mapping[str, Any]] | None = None
        need_scope_index = req_scope is not None or (
            getattr(svc, "tenant_isolation", "shared") == "shared"
            and explicit_user_id is not None
        )
        if need_scope_index:
            conn = svc.repo._connect()
            try:
                scope_index = svc.repo.read_scope_index(conn)
            finally:
                conn.close()
        enforce_user = should_enforce_shared_user_filter(
            getattr(svc, "tenant_isolation", "shared"),
            explicit_user_id,
            scope_index,
        )
        is_filtered = enforce_user or req_scope is not None

        vis_by_id: dict[str, Any] = {}
        for blk in store.blocks:
            if (
                blk.lifecycle != "active"
                or blk.forgets
                or _FORGET_DIRECTIVE_GUARD_RE.search(blk.text or "")
            ):
                continue
            if is_filtered and not block_matches_tenant_and_scope(
                blk,
                scope_index,
                user_id=explicit_user_id,
                scope=req_scope,
                enforce_user=enforce_user,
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
                store, svc.sqlite_path, as_of_raw=as_of_raw, as_of_ep=as_of_ep,
                vis_ids=vis_by_id, strict_vis=is_filtered,
                stage_d_directed_edges=getattr(svc.runtime, "_cached_stage_d_directed_edges", None) or None,
            )

        forest = None
        if vis_by_id and (include_project_tree or tree_id_filter):
            raw_pm = payload.get("profile_mode")
            eff_pm = raw_pm.strip() if isinstance(raw_pm, str) and raw_pm.strip() else svc._default_tree_profile_mode(req_scope)
            forest = svc.get_or_build_project_forest(
                profile_mode=eff_pm, scope=req_scope,
                user_id=(explicit_user_id if enforce_user else None), as_of=as_of_raw,
                precomputed_sb_vecs=pre_vecs, stretches=effective_stretches or None,
                stretch_links=visible_links or None,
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
                    if is_filtered and not span_matches_tenant_and_scope(
                        sid,
                        scope_index,
                        user_id=explicit_user_id,
                        scope=req_scope,
                        enforce_user=enforce_user,
                    ):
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
            if is_abstract_only:
                visible_blk_spans: list[str] = []
                blk_text = scrub_abstract_only_text(blk.text)
                blk_facets = [scrub_abstract_only_text(f) for f in blk.facets]
            else:
                visible_blk_spans = (
                    [sid for sid in blk.spans if sid in spans_by_out_id]
                    if include_spans
                    else [sid for sid in blk.spans if sid not in sealed_sids]
                )
                blk_text = blk.text
                blk_facets = list(blk.facets)
            blocks_out.append(
                {
                    "global_id": blk.global_id,
                    "session_id": blk.session_id,
                    "text": blk_text,
                    "timestamp": blk.timestamp,
                    "occurred_at_hint": blk.occurred_at_hint,
                    "standing": bool(blk.standing),
                    "facets": blk_facets,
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
            selected_stretch_ids = {st.stretch_id for st in rel_stretches}
            # Hydrate visible linked peer stretches so stretch_links never emit dangling stretch IDs.
            vis_st_by_id = {st.stretch_id: st for st in effective_stretches}
            hydrated_ids = set(selected_stretch_ids)
            for lk in visible_links:
                if is_filtered and not (lk.stretch_a_id in vis_st_by_id and lk.stretch_b_id in vis_st_by_id):
                    continue
                if lk.stretch_a_id in selected_stretch_ids or lk.stretch_b_id in selected_stretch_ids:
                    for pid in (lk.stretch_a_id, lk.stretch_b_id):
                        if pid not in hydrated_ids and pid in vis_st_by_id:
                            rel_stretches.append(vis_st_by_id[pid])
                            hydrated_ids.add(pid)
            rel_stretches.sort(
                key=lambda s: (s.occurred_start or "", s.occurred_end or "", s.stretch_id)
            )
            def _ab(val: str) -> str:
                return scrub_abstract_only_text(val) if (is_abstract_only and val) else val

            for st in rel_stretches:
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
                        "stretch_summary": _ab(st.stretch_summary),
                        "arc_type": st.arc_type,
                        "operator_tags": [_ab(t) for t in st.operator_tags],
                        "slot_expectation": _ab(st.slot_expectation),
                        "slot_rupture": _ab(st.slot_rupture),
                        "slot_diagnosis": _ab(st.slot_diagnosis),
                        "slot_operator": _ab(st.slot_operator),
                        "occurred_start": st.occurred_start,
                        "occurred_end": st.occurred_end,
                        "known_at": st.known_at,
                    }
                )

        links_out: list[dict[str, Any]] = []
        if include_stretches and selected_stretch_ids:
            visible_st_ids = {st.stretch_id for st in effective_stretches}
            for lk in visible_links:
                if is_filtered and not (
                    lk.stretch_a_id in visible_st_ids and lk.stretch_b_id in visible_st_ids
                ):
                    continue
                if lk.stretch_a_id in selected_stretch_ids or lk.stretch_b_id in selected_stretch_ids:
                    slot_align = dict(lk.slot_alignment or {})
                    rationale = lk.rationale
                    if is_abstract_only:
                        slot_align = _scrub_slot_alignment_abstract_only(slot_align)
                        if isinstance(rationale, str):
                            rationale = scrub_abstract_only_text(rationale)
                    links_out.append(
                        {
                            "link_id": lk.link_id,
                            "stretch_a_id": lk.stretch_a_id,
                            "stretch_b_id": lk.stretch_b_id,
                            "link_kind": lk.link_kind,
                            "confidence": round(float(lk.confidence), 4),
                            "slot_alignment": slot_align,
                            "rationale": rationale,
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
                    td = node.to_dict()
                    trees_out.append(
                        _scrub_project_tree_dict_abstract_only(td) if is_abstract_only else td
                    )
            for an in forest.cross_tree_analogies:
                if not matched_tids or any(t in matched_tids for t in (*an["tree_a_ids"], *an["tree_b_ids"])):
                    if is_abstract_only and isinstance(an, Mapping):
                        an_clean = dict(an)
                        if isinstance(an_clean.get("rationale"), str):
                            an_clean["rationale"] = scrub_abstract_only_text(an_clean["rationale"])
                        cross_tree_analogies_out.append(an_clean)
                    else:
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
        "read_tier": "abstract_only" if is_abstract_only else (enforced_read_tier or "full"),
    }
