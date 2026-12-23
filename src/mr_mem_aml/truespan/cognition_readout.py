"""Compiled-First Readout, Tree-Mount Fusion & Universal Derived-Cognition Correction Handlers.

Provides:
- Dual-route Compiled-First Readout (`apply_compiled_first_readout`) for `POST /v1/memory/search`
  (`readout_mode="compiled_first"`): selects effective accepted `CognitionBaseline`s via
  support-hit upward route + cached semantic similarity route (both agreeing ranked first),
  respects bitemporal `as_of`, tenant/scope isolation, `forgets` redaction, `abstract_only`,
  and compresses verbose raw spans of already-compiled SBs while keeping delta/conflict/raw_fallback spans.
- `enrich_tree_mount_with_cognition()` and `filter_rejected_sops_and_links()` so retracted SOPs
  and stretch links are suppressed across `tree_mount` / `macro_overview` / `sleep` without
  mutating underlying factual SBs or scars.
- Service execution handlers for `/v1/memory/derivations/{retract,reopen}` and
  `/v1/memory/cognition/history` (plus explicit Path-A `commit_cognition`).
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from typing import Any

import numpy as np

from ._utils import parse_epoch, sb_num_sort_key, utc_now_iso
from .cognition_compiler import (
    CognitionCompileCandidate,
    ParsedCognitionProposal,
    evaluate_and_commit_proposal,
)
from .cognition_store import (
    VALID_DERIVED_ARTIFACT_KINDS,
    VALID_REJECTION_SCOPES,
    CognitionBaseline,
    SQLiteCognitionStore,
    compute_cognition_content_hash,
    compute_sb_support_signature,
    normalize_sb_ids,
)
from .colocated_redaction import build_forgets_text_redactor
from .metabolism_store import has_readonly_tables
from .security import (
    InvalidRequest,
    block_matches_tenant_and_scope,
    extract_explicit_user_id,
    scrub_abstract_only_text,
    should_enforce_shared_user_filter,
)
from .stretch import SQLiteStretchStore

VALID_READOUT_MODES: frozenset[str] = frozenset({"evidence_only", "compiled_first"})
_DEFAULT_COMPILED_LIMIT, _SUPPORT_RANK_WINDOW, _MIN_SEMANTIC_COS = 5, 24, 0.52
_PINNED_TOP_ANCHOR_K, _MACRO_BASELINE_MIN_SBS, _MAX_SOURCE_MSG_IDS = 3, 6, 12


def resolve_readout_mode(payload: Mapping[str, Any]) -> str:
    """Resolve `readout_mode` from request payload or `MR_MEM_TRUESPAN_READOUT_MODE` env."""
    raw = payload.get("readout_mode")
    if raw is None:
        raw = os.environ.get("MR_MEM_TRUESPAN_READOUT_MODE") or "evidence_only"
    if not isinstance(raw, str):
        raise InvalidRequest("readout_mode must be 'evidence_only' or 'compiled_first'")
    mode = raw.strip().lower() or "evidence_only"
    if mode not in VALID_READOUT_MODES:
        raise InvalidRequest(
            f"Unsupported readout_mode {mode!r}; expected one of {sorted(VALID_READOUT_MODES)}"
        )
    return mode


def _get_cached_baseline_vecs(
    svc: Any, baselines: Sequence[CognitionBaseline]
) -> dict[str, np.ndarray]:
    cache: dict[tuple[str, str], np.ndarray] | None = getattr(svc, "_cognition_vec_cache", None)
    if cache is None:
        cache = {}
        svc._cognition_vec_cache = cache
    out: dict[str, np.ndarray] = {}
    missing: list[CognitionBaseline] = []
    for b in baselines:
        vec = cache.get((b.baseline_id, b.content_hash))
        if vec is not None:
            out[b.baseline_id] = vec
        else:
            missing.append(b)
    if missing:
        arr = svc.encode_fn([b.content for b in missing])
        if len(cache) + len(missing) > 4096:
            cache.clear()
        for idx, b in enumerate(missing):
            if idx >= len(arr):
                break
            v = np.asarray(arr[idx], dtype=np.float32)
            norm = float(np.linalg.norm(v))
            vec = (v / norm) if norm > 1e-8 else v
            cache[(b.baseline_id, b.content_hash)] = vec
            out[b.baseline_id] = vec
    return out


def _sealed_or_forgotten_sb_ids(store: Any) -> set[str]:
    sealed = store.sealed_span_ids
    return {
        b.global_id
        for b in store.blocks
        if bool(b.forgets) or (b.spans and all(sid in sealed for sid in b.spans))
    }


def _baseline_passes_scope_and_forget(
    baseline: CognitionBaseline, *, store: Any, scope_index: Mapping[str, Mapping[str, Any]] | None,
    req_scope: str | None, explicit_user_id: str | None, enforce_user: bool,
    sealed_or_forgotten: AbstractSet[str],
) -> tuple[bool, bool, list[str]]:
    """Return `(visible, evidence_complete, stale_sb_ids)` fail-closed on forgets & tenant scope."""
    if not baseline.supporting_sb_ids:
        return False, False, []
    stale_sbs: list[str] = []
    live_cnt = 0
    for gid in baseline.supporting_sb_ids:
        if gid in sealed_or_forgotten:
            return False, False, []
        blk = store.block_by_id.get(gid)
        if blk is None:
            stale_sbs.append(gid)
            continue
        if (enforce_user or req_scope is not None) and not block_matches_tenant_and_scope(
            blk, scope_index, user_id=explicit_user_id, scope=req_scope, enforce_user=enforce_user
        ):
            return False, False, []
        if blk.lifecycle != "active":
            stale_sbs.append(gid)
        else:
            live_cnt += 1
    if live_cnt == 0 and (enforce_user or req_scope is not None):
        return False, False, []
    return True, (len(stale_sbs) == 0), stale_sbs


def _earlier_revisions_for_lineage(
    cog_store: SQLiteCognitionStore, eff: CognitionBaseline, *,
    as_of_ep: float | None, sealed_or_forgotten: AbstractSet[str], redact: Any, limit: int = 3,
) -> list[dict[str, Any]]:
    rejs = cog_store.list_rejections(artifact_kind="cognition_baseline", lineage_key=eff.lineage_id)
    out: list[dict[str, Any]] = []
    for rev in cog_store.get_history(eff.lineage_id):
        if rev.revision_number >= eff.revision_number:
            continue
        if as_of_ep is not None and (rep := parse_epoch(rev.known_at)) is not None:
            if rep > as_of_ep + 1e-6:
                continue
        if any(g in sealed_or_forgotten for g in rev.supporting_sb_ids):
            continue
        if cog_store._matches_any_rejection(
            rejs, content_hash=rev.content_hash,
            support_sig=compute_sb_support_signature(rev.supporting_sb_ids), as_of_ep=as_of_ep,
        ):
            continue
        out.append({
            "baseline_id": rev.baseline_id, "revision_number": rev.revision_number,
            "known_at": rev.known_at, "content": redact(rev.content),
        })
        if len(out) >= limit:
            break
    out.reverse()
    return out


def _score_compiled_candidates(
    svc: Any, effective_baselines: Sequence[CognitionBaseline], *, query: str,
    rank_of_sb: Mapping[str, int], z_of_sb: Mapping[str, float],
    scope_index: Mapping[str, Mapping[str, Any]] | None, req_scope: str | None,
    explicit_user_id: str | None, enforce_user: bool, sealed_or_forgotten: AbstractSet[str],
) -> list[tuple[float, int, float, CognitionBaseline, bool, list[str], str]]:
    store = svc.runtime.store
    visible: list[tuple[CognitionBaseline, bool, list[str]]] = []
    for eff in effective_baselines:
        vis, ev_complete, stale_sbs = _baseline_passes_scope_and_forget(
            eff, store=store, scope_index=scope_index, req_scope=req_scope,
            explicit_user_id=explicit_user_id, enforce_user=enforce_user,
            sealed_or_forgotten=sealed_or_forgotten,
        )
        if vis:
            visible.append((eff, ev_complete, stale_sbs))
    if not visible:
        return []

    q_vec: np.ndarray | None = None
    b_vecs: dict[str, np.ndarray] = {}
    if query.strip():
        q_arr = svc.encode_fn([query.strip()])
        if len(q_arr) > 0:
            qv = np.asarray(q_arr[0], dtype=np.float32)
            qn = float(np.linalg.norm(qv))
            q_vec = (qv / qn) if qn > 1e-8 else qv
            b_vecs = _get_cached_baseline_vecs(svc, [eff for eff, _, _ in visible])

    scored: list[tuple[float, int, float, CognitionBaseline, bool, list[str], str]] = []
    for eff, ev_complete, stale_sbs in visible:
        matched_sbs = [g for g in eff.supporting_sb_ids if g in rank_of_sb]
        best_rank = min((rank_of_sb[g] for g in matched_sbs), default=10**9)
        top_zs = sorted((max(0.0, z_of_sb[g]) for g in matched_sbs), reverse=True)[:3]
        best_z = top_zs[0] if top_zs else 0.0
        extra_z = sum(top_zs[1:])
        by_support = best_rank <= _SUPPORT_RANK_WINDOW
        sem_cos = 0.0
        if q_vec is not None:
            b_vec = b_vecs.get(eff.baseline_id)
            if b_vec is not None and b_vec.shape == q_vec.shape:
                sem_cos = float(np.dot(q_vec, b_vec))
        by_semantic = q_vec is not None and sem_cos >= _MIN_SEMANTIC_COS
        if not (by_support or by_semantic):
            continue
        route = "both" if (by_support and by_semantic) else ("support" if by_support else "semantic")
        rank_tie = (1.0 / (1.0 + best_rank)) if best_rank < 10**8 else 0.0
        blend = (
            best_z + 0.35 * extra_z + 2.5 * max(0.0, sem_cos) + (1.5 if route == "both" else 0.0) + rank_tie
        )
        scored.append((-blend, best_rank, -sem_cos, eff, ev_complete, stale_sbs, route))
    scored.sort(key=lambda x: (x[0], x[1], x[2], x[3].lineage_id))
    return scored


def _collect_prioritized_source_msg_ids(
    store: Any,
    supporting_sb_ids: Sequence[str],
    *,
    z_of_sb: Mapping[str, float],
    limit: int = _MAX_SOURCE_MSG_IDS,
) -> list[str]:
    """Return query-prioritized provenance `msg_id`s (matched SBs first, then newest SBs)."""
    ordered = sorted(
        supporting_sb_ids,
        key=lambda g: (0 if g in z_of_sb else 1, -float(z_of_sb.get(g, 0.0)), -sb_num_sort_key(g)[0]),
    )
    sealed = store.sealed_span_ids
    mids: list[str] = []
    seen: set[str] = set()
    for gid in ordered:
        blk = store.block_by_id.get(gid)
        if blk is None:
            continue
        for sid in blk.spans:
            if sid in sealed:
                continue
            sp = store.span_by_id.get(sid)
            if sp is not None and sp.msg_id and sp.msg_id not in seen:
                seen.add(sp.msg_id)
                mids.append(sp.msg_id)
                if len(mids) >= limit:
                    return mids
    return mids


def _sort_spans_by_relevance(
    summaries: Sequence[Mapping[str, Any]],
    spans_out: list[dict[str, Any]],
    *,
    pinned_sb_ids: AbstractSet[str] = frozenset(),
) -> list[dict[str, Any]]:
    """Order `compiled_first` spans by pinned/conflict anchor first, then parent SB `z_score` DESC."""
    if len(spans_out) <= 1:
        return spans_out
    span_prio: dict[str, tuple[int, float]] = {}
    for s in summaries:
        gid = str(s["global_id"])
        is_hi = 1 if (gid in pinned_sb_ids or bool(s.get("conflict_with"))) else 0
        z = float(s.get("z_score") or 0.0)
        for sid in s.get("spans") or ():
            prev = span_prio.get(str(sid))
            if prev is None or (is_hi, z) > prev:
                span_prio[str(sid)] = (is_hi, z)
    return [
        sp
        for _, sp in sorted(
            enumerate(spans_out),
            key=lambda it: (
                -span_prio.get(str(it[1]["span_id"]), (0, -1e9))[0],
                -span_prio.get(str(it[1]["span_id"]), (0, -1e9))[1],
                it[0],
            ),
        )
    ]


def order_readout_by_active_heads(
    summaries: list[dict[str, Any]], spans_out: list[dict[str, Any]],
    superseded_map: Mapping[str, Sequence[str]], demoted: AbstractSet[str],
    *, is_temporal_evolution: bool = False,
) -> None:
    """Rank summaries/spans in place with chain-local active-head priority & demoted retractions."""
    eff_z = {str(s["global_id"]): float(s.get("z_score") or 0.0) for s in summaries}
    if superseded_map and not is_temporal_evolution:
        for anc_gid, direct_u in superseded_map.items():
            anc_z = eff_z.get(anc_gid, -1e9)
            stack, seen_u = list(direct_u), {anc_gid}
            while stack:
                u = stack.pop()
                if u in seen_u:
                    continue
                seen_u.add(u)
                if u in eff_z and anc_z > eff_z[u]:
                    eff_z[u] = anc_z
                if u in superseded_map:
                    stack.extend(superseded_map[u])

    def _s_key(s: dict[str, Any]) -> tuple[int, float, int, float]:
        gid, rz = str(s["global_id"]), float(s.get("z_score") or 0.0)
        if is_temporal_evolution:
            return (0, -rz, 0, -rz)
        return (1 if gid in demoted else 0, -eff_z.get(gid, rz), 1 if gid in superseded_map else 0, -rz)

    summaries.sort(key=_s_key)
    sp_rank: dict[str, tuple[int, float, int, float]] = {}
    for s in summaries:
        rk = _s_key(s)
        for sid in s.get("spans") or ():
            if sid not in sp_rank or rk < sp_rank[sid]:
                sp_rank[sid] = rk
    fb = (0, 1e9, 0, 1e9)
    spans_out.sort(key=lambda sp: (*sp_rank.get(sp["span_id"], fb), 0 if sp.get("role") == "user" else 1))


def apply_search_readout_postprocess_locked(
    svc: Any, ro: Any, eff_sb_mask: Any, req: Any,
    summaries: list[dict[str, Any]], spans_out: list[dict[str, Any]],
    *, as_of_str: str | None, scope_index: Any, enforce_user: bool,
) -> tuple[
    list[dict[str, Any]], list[dict[str, Any]],
    list[dict[str, Any]], dict[str, list[dict[str, Any]]] | None,
]:
    """Run blocked_prov supersession/ranking, compiled_first, and single-track guardrails."""
    from .epistemic_classifier import resolve_readout_supersession_and_retractions
    from .memory_metabolism import load_blocked_provisional_for_service
    from .tree_mount import collect_search_guardrails_locked

    blocked_prov = load_blocked_provisional_for_service(svc, as_of_ep=req.as_of_ep)
    summaries, spans_out, sup_map, demoted = resolve_readout_supersession_and_retractions(
        svc, ro, eff_sb_mask, summaries, spans_out, as_of=as_of_str,
        blocked_prov=blocked_prov,
        suppress_explicit=(not req.has_time_window and not req.is_temporal_evolution),
    )
    if not req.has_time_window:
        order_readout_by_active_heads(
            summaries, spans_out, sup_map, demoted, is_temporal_evolution=req.is_temporal_evolution
        )
    compiled: list[dict[str, Any]] = []
    if req.readout_mode == "compiled_first" and not req.has_time_window:
        compiled, spans_out = select_compiled_cognition_locked(
            svc, query=req.query, summaries=summaries, spans_out=spans_out,
            as_of_raw=as_of_str, is_temporal_evolution=req.is_temporal_evolution,
            is_abstract_only=req.is_abstract_only, scope_index=scope_index,
            req_scope=req.req_scope, explicit_user_id=req.explicit_user_id,
            enforce_user=enforce_user, compiled_limit=req.compiled_limit,
            expand_compiled_spans=req.expand_compiled_spans,
        )
    guardrails: dict[str, list[dict[str, Any]]] | None = None
    if req.include_guardrails and not req.has_time_window and summaries:
        store = svc.runtime.store
        vis_ids = {
            store.blocks[bi].global_id
            for bi in range(len(store.blocks))
            if eff_sb_mask[bi] > 0 and store.blocks[bi].global_id not in blocked_prov
        }
        guardrails = collect_search_guardrails_locked(
            svc, summaries, as_of_raw=as_of_str, visible_sb_ids=vis_ids, compiled_cognition=compiled
        )
    return summaries, spans_out, compiled, guardrails


def _compress_covered_spans(
    store: Any,
    summaries: list[dict[str, Any]],
    spans_out: list[dict[str, Any]],
    covered_sb_to_bid: Mapping[str, str],
    *,
    pinned_sb_ids: AbstractSet[str] = frozenset(),
) -> list[dict[str, Any]]:
    keep_span_ids: set[str] = set()
    for s in summaries:
        gid = str(s["global_id"])
        blk = store.block_by_id.get(gid)
        has_conflict = bool(s.get("conflict_with")) or (
            blk is not None and (bool(blk.contradicts) or bool(blk.contradicted_by))
        )
        if gid in covered_sb_to_bid and not has_conflict:
            s["covered_by_baseline"] = covered_sb_to_bid[gid]
            if gid in pinned_sb_ids:
                s["pinned_top_anchor"] = True
                keep_span_ids.update(str(sid) for sid in (s.get("spans") or ()))
        else:
            keep_span_ids.update(str(sid) for sid in (s.get("spans") or ()))
    kept = [sp for sp in spans_out if bool(sp.get("raw_fallback")) or str(sp["span_id"]) in keep_span_ids]
    return _sort_spans_by_relevance(summaries, kept, pinned_sb_ids=pinned_sb_ids)


def _find_delta_sb_ids(
    store: Any, summaries: Sequence[Mapping[str, Any]], sup_set: AbstractSet[str]
) -> list[str]:
    delta_ids: list[str] = []
    for s in summaries:
        gid = str(s["global_id"])
        if gid in sup_set:
            continue
        blk = store.block_by_id.get(gid)
        neighbors = (
            set(s.get("updates") or ()) | set(s.get("updated_by") or ())
            | set(s.get("after") or ()) | set(s.get("continued_by") or ())
            | set(s.get("conflict_with") or ())
            | (set(blk.contradicts) | set(blk.contradicted_by) if blk is not None else set())
        )
        if neighbors & sup_set:
            delta_ids.append(gid)
    return sorted(delta_ids, key=sb_num_sort_key)


def select_compiled_cognition_locked(
    svc: Any, *, query: str, summaries: list[dict[str, Any]], spans_out: list[dict[str, Any]],
    as_of_raw: str | None, is_temporal_evolution: bool, is_abstract_only: bool,
    scope_index: Mapping[str, Mapping[str, Any]] | None, req_scope: str | None,
    explicit_user_id: str | None, enforce_user: bool,
    compiled_limit: int = _DEFAULT_COMPILED_LIMIT, expand_compiled_spans: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Dual-route Compiled-First Readout selection + covered-SB span compression."""
    if compiled_limit <= 0 or not svc.sqlite_path.exists():
        return [], spans_out
    store = svc.runtime.store
    as_of_ep = parse_epoch(as_of_raw)
    sealed_or_forgotten = _sealed_or_forgotten_sb_ids(store)
    req_tbls = ("cognition_baselines", "cognition_baseline_refs", "derived_cognition_rejections")
    if not has_readonly_tables(svc.sqlite_path, req_tbls):
        return [], spans_out
    cog_store = SQLiteCognitionStore(svc.sqlite_path, readonly=True)
    eff_by_lid = cog_store.load_all_effective_baselines(
        as_of=as_of_raw, forbidden_sb_ids=sealed_or_forgotten
    )
    if not eff_by_lid:
        return [], spans_out

    redact_base = build_forgets_text_redactor(store)
    redact = (lambda t: scrub_abstract_only_text(redact_base(t))) if is_abstract_only else redact_base

    ranked = sorted(enumerate(summaries), key=lambda it: (-float(it[1].get("z_score") or 0.0), it[0]))
    rank_of_sb = {str(s["global_id"]): pos for pos, (_, s) in enumerate(ranked, start=1)}
    z_of_sb = {str(s["global_id"]): float(s.get("z_score") or 0.0) for _, s in ranked}
    scored = _score_compiled_candidates(
        svc, list(eff_by_lid.values()), query=query, rank_of_sb=rank_of_sb, z_of_sb=z_of_sb,
        scope_index=scope_index, req_scope=req_scope,
        explicit_user_id=explicit_user_id, enforce_user=enforce_user,
        sealed_or_forgotten=sealed_or_forgotten,
    )
    if not scored:
        return [], spans_out

    compiled_out: list[dict[str, Any]] = []
    covered_sb_to_bid: dict[str, str] = {}
    macro_covered_sbs: set[str] = set()
    for _nb, _r, neg_cos, eff, ev_complete, stale_sbs, route in scored[:compiled_limit]:
        sup_set = set(eff.supporting_sb_ids)
        is_macro = len(sup_set) >= _MACRO_BASELINE_MIN_SBS
        for gid in sup_set:
            covered_sb_to_bid.setdefault(gid, eff.baseline_id)
            if is_macro:
                macro_covered_sbs.add(gid)
        item: dict[str, Any] = {
            "baseline_id": eff.baseline_id, "lineage_id": eff.lineage_id,
            "revision_number": eff.revision_number, "stable_key": eff.stable_key,
            "content": redact(eff.content),
            "applicability": redact(eff.applicability) if eff.applicability else "",
            "unresolved": redact(eff.unresolved) if eff.unresolved else "",
            "supporting_sb_ids": list(eff.supporting_sb_ids),
            "delta_sb_ids": _find_delta_sb_ids(store, summaries, sup_set),
            "evidence_complete": ev_complete, "known_at": eff.known_at,
            "match_route": route, "semantic_cos": round(-neg_cos, 4),
        }
        if not is_abstract_only:
            item["source_msg_ids"] = _collect_prioritized_source_msg_ids(
                store, eff.supporting_sb_ids, z_of_sb=z_of_sb
            )
        if stale_sbs:
            item["stale_support_sb_ids"] = stale_sbs
        if is_temporal_evolution and eff.revision_number > 1:
            earlier = _earlier_revisions_for_lineage(
                cog_store, eff, as_of_ep=as_of_ep, sealed_or_forgotten=sealed_or_forgotten, redact=redact,
            )
            if earlier:
                item["earlier_revisions"] = earlier
        compiled_out.append(item)

    pinned_top_sbs = {
        gid
        for gid, pos in rank_of_sb.items()
        if pos <= _PINNED_TOP_ANCHOR_K and z_of_sb.get(gid, 0.0) > 0.0 and gid in macro_covered_sbs
    }
    if not spans_out:
        return compiled_out, spans_out
    if expand_compiled_spans:
        return compiled_out, _sort_spans_by_relevance(summaries, spans_out, pinned_sb_ids=pinned_top_sbs)
    return compiled_out, _compress_covered_spans(
        store, summaries, spans_out, covered_sb_to_bid, pinned_sb_ids=pinned_top_sbs
    )


def prepend_compiled_cognition_data_items(
    data_items: list[dict[str, Any]],
    compiled_cognition: Sequence[dict[str, Any]],
    *,
    guardrails: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
) -> list[dict[str, Any]]:
    """Insert `[COMPILED_COGNITION]` and optional deduplicated guardrails after standing/forgets."""
    gr_sops = list((guardrails or {}).get("sops") or ())
    gr_scars = list((guardrails or {}).get("scars") or ())
    if not compiled_cognition and not gr_sops and not gr_scars:
        return data_items
    pinned_prefix: list[dict[str, Any]] = []
    rest: list[dict[str, Any]] = []
    for item in data_items:
        kind = str((item.get("metadata") or {}).get("kind") or "")
        (pinned_prefix if kind in ("standing", "forget_tombstone") else rest).append(item)
    cog_items: list[dict[str, Any]] = []
    for c in compiled_cognition:
        ev_tag = "" if c.get("evidence_complete", True) else " | partial_evidence"
        unres = f" [UNRESOLVED: {c['unresolved']}]" if c.get("unresolved") else ""
        cog_items.append({
            "id": f"cognition:{c['baseline_id']}",
            "text": f"[COMPILED_COGNITION rev={c['revision_number']}{ev_tag}] {c['content']}{unres}",
            "timestamp": str(c.get("known_at") or ""),
            "metadata": {
                "kind": "compiled_cognition", "baseline_id": c["baseline_id"],
                "lineage_id": c["lineage_id"], "revision_number": int(c["revision_number"]),
                "supporting_sb_ids": list(c.get("supporting_sb_ids") or ()),
                "delta_sb_ids": list(c.get("delta_sb_ids") or ()),
                "evidence_complete": bool(c.get("evidence_complete", True)),
                "match_route": str(c.get("match_route") or ""),
            },
        })
    for sop in gr_sops:
        s_txt = (
            f"[GUARDRAIL/SOP | {sop['module_glob']}] "
            f"避免: {sop['anti_pattern']} -> 必做: {sop['required_guard']}"
        )
        cog_items.append({
            "id": f"guardrail:sop:{sop['sop_id']}", "text": s_txt,
            "timestamp": str(sop.get("known_at") or ""),
            "metadata": {
                "kind": "guardrail_sop", "sop_id": sop["sop_id"],
                "stable_key": str(sop.get("stable_key") or ""), "module_glob": sop["module_glob"],
                "ratchet_candidate": bool(sop.get("ratchet_candidate")),
            },
        })
    for sc in gr_scars:
        cog_items.append({
            "id": f"guardrail:scar:{sc['scar_id']}",
            "text": f"[SCAR] 证伪教训: {sc['rupture_summary']} -> 护栏: {sc['guard_summary']}",
            "timestamp": "",
            "metadata": {
                "kind": "guardrail_scar", "scar_id": sc["scar_id"],
                "falsified_sb_id": str(sc.get("falsified_sb_id") or ""),
            },
        })
    return [*pinned_prefix, *cog_items, *rest]


# ---------------------------------------------------------------------------
# Universal Rejection Filtering & Tree-Mount Fusion
# ---------------------------------------------------------------------------


def _load_rejections_ro(svc: Any, artifact_kind: str) -> dict[str, list[Any]]:
    """Read-only rejection lookup avoiding DDL writes when rejection table is absent."""
    cached = getattr(svc, "_cognition_store", None)
    if cached is not None:
        rejs = cached.list_rejections(artifact_kind=artifact_kind)
    elif has_readonly_tables(svc.sqlite_path, ("derived_cognition_rejections",)):
        rejs = SQLiteCognitionStore(svc.sqlite_path, readonly=True).list_rejections(
            artifact_kind=artifact_kind
        )
    else:
        return {}
    by_key: dict[str, list[Any]] = {}
    for r in rejs:
        by_key.setdefault(r.lineage_key, []).append(r)
    return by_key


def filter_rejected_sops(
    svc: Any, sops: Sequence[Any], *, as_of: str | None = None
) -> list[Any]:
    """Filter out `ModuleSOP` records actively retracted in `derived_cognition_rejections`."""
    if not sops or not svc.sqlite_path.exists():
        return list(sops)
    rejs_by_key = _load_rejections_ro(svc, "module_sop")
    if not rejs_by_key:
        return list(sops)
    as_of_ep = parse_epoch(as_of)
    return [
        sop
        for sop in sops
        if not (
            (kr := rejs_by_key.get(sop.sop_sha256))
            and SQLiteCognitionStore._matches_any_rejection(
                kr,
                content_hash=compute_cognition_content_hash(
                    f"{sop.anti_pattern} -> {sop.required_guard}"
                ),
                support_sig=compute_sb_support_signature(sop.support_sb_ids),
                as_of_ep=as_of_ep,
            )
        )
    ]


def filter_rejected_stretch_links(
    svc: Any, links: Sequence[Any], stretches_by_id: Mapping[str, Any], *, as_of: str | None = None
) -> list[Any]:
    """Filter out `StretchLink` records actively retracted in `derived_cognition_rejections`."""
    if not links or not svc.sqlite_path.exists():
        return list(links)
    rejs_by_key = _load_rejections_ro(svc, "stretch_link")
    if not rejs_by_key:
        return list(links)
    as_of_ep = parse_epoch(as_of)
    out: list[Any] = []
    for lk in links:
        kr = rejs_by_key.get(lk.link_id)
        if kr:
            sa, sb = stretches_by_id.get(lk.stretch_a_id), stretches_by_id.get(lk.stretch_b_id)
            sup = normalize_sb_ids(
                (*(sa.member_sb_ids if sa else ()), *(sb.member_sb_ids if sb else ()))
            )
            if SQLiteCognitionStore._matches_any_rejection(
                kr,
                content_hash=compute_cognition_content_hash(lk.rationale or lk.link_id),
                support_sig=compute_sb_support_signature(sup or (lk.link_id,)),
                as_of_ep=as_of_ep,
            ):
                continue
        out.append(lk)
    return out


def enrich_tree_mount_with_cognition(
    svc: Any, result: dict[str, Any], *, target_stable_key: str,
    visible_sb_ids: AbstractSet[str], as_of: str | None,
    include_drafts: bool = False, disallow_raw_spans: bool = False,
) -> dict[str, Any]:
    """Attach compiled cognition baselines & optional drafts to `POST /v1/memory/tree` response."""
    if not result.get("matched") or not svc.sqlite_path.exists():
        return result
    cog_store, store = svc.get_cognition_store(), svc.runtime.store
    sealed_or_forgotten = _sealed_or_forgotten_sb_ids(store)
    redact_base = build_forgets_text_redactor(store)
    redact = (lambda t: scrub_abstract_only_text(redact_base(t))) if disallow_raw_spans else redact_base

    def _matches(sk: str, sbs: Sequence[str]) -> bool:
        return bool((target_stable_key and sk == target_stable_key) or (visible_sb_ids and set(sbs) <= visible_sb_ids))

    compiled_items: list[dict[str, Any]] = []
    for eff in cog_store.load_all_effective_baselines(
        as_of=as_of, forbidden_sb_ids=sealed_or_forgotten
    ).values():
        if not _matches(eff.stable_key, eff.supporting_sb_ids):
            continue
        compiled_items.append({
            "baseline_id": eff.baseline_id, "lineage_id": eff.lineage_id,
            "revision_number": eff.revision_number, "content": redact(eff.content),
            "applicability": redact(eff.applicability) if eff.applicability else "",
            "unresolved": redact(eff.unresolved) if eff.unresolved else "",
            "supporting_sb_ids": list(eff.supporting_sb_ids), "known_at": eff.known_at,
        })

    drafts_out: list[dict[str, Any]] = []
    if include_drafts:
        for dr in cog_store.list_drafts(status="OPEN"):
            if any(g in sealed_or_forgotten for g in dr.supporting_sb_ids):
                continue
            if _matches(dr.stable_key, dr.supporting_sb_ids):
                drafts_out.append({
                    "draft_id": dr.draft_id, "lineage_id": dr.lineage_id,
                    "candidate_content": redact(dr.candidate_content),
                    "supporting_sb_ids": list(dr.supporting_sb_ids), "needs_rebuild": dr.needs_rebuild,
                })

    def _append_block(idx: int, lines: list[str]) -> None:
        blocks = list(result.get("cache_aligned_blocks") or ())
        if blocks:
            blocks[idx] = {"section": blocks[idx]["section"], "text": blocks[idx]["text"] + "\n" + "\n".join(lines)}
            result["cache_aligned_blocks"] = blocks

    if compiled_items:
        result["compiled_cognition"] = compiled_items
        cog_lns = [f"[COMPILED_COGNITION:{target_stable_key}]"] + [
            f"- {c['baseline_id']} (rev {c['revision_number']}) {c['content']}" for c in compiled_items
        ]
        _append_block(0, cog_lns)
    if drafts_out:
        result["cognition_drafts"] = drafts_out
        _append_block(-1, [f"- {d['draft_id']} [DRAFT] {d['candidate_content']}" for d in drafts_out])
    return result


# ---------------------------------------------------------------------------
# Service Execution Handlers: Retract, Reopen, History & Explicit Path-A Commit
# ---------------------------------------------------------------------------


def _resolve_retraction_target_locked(
    svc: Any, cog_store: SQLiteCognitionStore, *, kind: str, artifact_id: str, lineage_key: str,
    content: str, source_sbs: tuple[str, ...], reason: str, authority_ref: str, rejected_at: str,
) -> tuple[str, str, str, tuple[str, ...]]:
    if kind == "cognition_baseline":
        target = cog_store.get_baseline(artifact_id) if artifact_id else (
            cog_store.get_effective_baseline(lineage_key) if lineage_key else None
        )
        if target is not None:
            return target.baseline_id, target.lineage_id, target.content, target.supporting_sb_ids
    elif kind == "cognition_draft":
        dr = cog_store.get_draft(artifact_id) if artifact_id else (
            cog_store.find_open_draft(lineage_key) if lineage_key else None
        )
        if dr is not None:
            cog_store.set_draft_status(dr.draft_id, "DROPPED")
            return dr.draft_id, dr.lineage_id, dr.candidate_content, dr.supporting_sb_ids
    elif kind == "module_sop":
        hit = next(
            (s for s in svc.get_project_tree_store().load_sops() if s.sop_id == artifact_id or s.sop_sha256 == lineage_key),
            None,
        )
        if hit is not None:
            return hit.sop_id, hit.sop_sha256, f"{hit.anti_pattern} -> {hit.required_guard}", hit.support_sb_ids
    elif kind == "stretch_link":
        st_repo = SQLiteStretchStore(svc.sqlite_path)
        hit_lk = next((lk for lk in st_repo.load_stretch_links() if lk.link_id in (artifact_id, lineage_key)), None)
        if hit_lk is not None:
            st_by_id = {st.stretch_id: st for st in st_repo.load_stretches()}
            sa, sb = st_by_id.get(hit_lk.stretch_a_id), st_by_id.get(hit_lk.stretch_b_id)
            sup = normalize_sb_ids((*(sa.member_sb_ids if sa else ()), *(sb.member_sb_ids if sb else ()))) or (hit_lk.link_id,)
            return hit_lk.link_id, hit_lk.link_id, hit_lk.rationale or hit_lk.link_id, sup
    elif kind == "inspiration" and artifact_id:
        insp = svc.get_inspiration_store().get_material(artifact_id)
        if insp is not None:
            svc.get_inspiration_store().update_status(artifact_id, "DISMISSED")
            svc.get_inspiration_store().record_derivation_rejection(
                scope_key=insp.trigger_kind, content=insp.content, support_sb_ids=insp.support_sb_ids,
                reason=reason, authority_ref=authority_ref, now=rejected_at,
            )
            return artifact_id, insp.trigger_kind, insp.content, insp.support_sb_ids
    return artifact_id, lineage_key, content, source_sbs


def execute_retract_derivation(
    svc: Any, payload: Mapping[str, Any], *, enforced_read_tier: str | None = None,
) -> dict[str, Any]:
    """POST /v1/memory/derivations/retract: non-destructive retraction across all 5 derived kinds."""
    svc._enforce_inspiration_access(payload, enforced_read_tier=enforced_read_tier)
    kind = str(payload.get("artifact_kind") or "cognition_baseline").strip().lower()
    if kind not in VALID_DERIVED_ARTIFACT_KINDS:
        raise InvalidRequest(f"Unsupported artifact_kind {kind!r}; expected one of {VALID_DERIVED_ARTIFACT_KINDS}")
    scope_mode = str(payload.get("rejection_scope") or "derivation_only").strip().lower()
    if scope_mode not in VALID_REJECTION_SCOPES:
        raise InvalidRequest(f"Unsupported rejection_scope {scope_mode!r}; expected one of {VALID_REJECTION_SCOPES}")
    reason = str(payload.get("reason") or "").strip()
    authority_ref = str(payload.get("authority_ref") or "user").strip() or "user"
    rejected_at = str(payload.get("now") or payload.get("rejected_at") or "").strip() or utc_now_iso()
    raw_sbs = payload.get("source_sb_ids")
    init_sbs: tuple[str, ...] = (
        normalize_sb_ids([str(x) for x in raw_sbs])
        if isinstance(raw_sbs, Sequence) and not isinstance(raw_sbs, (str, bytes))
        else ()
    )

    with svc._state_lock:
        cog_store = svc.get_cognition_store()
        artifact_id, lineage_key, content, source_sbs = _resolve_retraction_target_locked(
            svc, cog_store, kind=kind,
            artifact_id=str(payload.get("artifact_id") or "").strip(),
            lineage_key=str(payload.get("lineage_key") or payload.get("lineage_id") or "").strip(),
            content=str(payload.get("content") or "").strip(),
            source_sbs=init_sbs, reason=reason, authority_ref=authority_ref, rejected_at=rejected_at,
        )
        if not lineage_key or not content:
            raise InvalidRequest(f"Could not resolve target {kind!r}; provide valid artifact_id or (lineage_key, content)")
        rej = cog_store.record_rejection(
            artifact_kind=kind, artifact_id=artifact_id, lineage_key=lineage_key,
            rejection_scope=scope_mode, content=content, source_sb_ids=source_sbs,
            reason=reason, authority_ref=authority_ref, rejected_at=rejected_at,
        )
        rolled_back: dict[str, Any] | None = None
        if kind == "cognition_baseline":
            eff_after = cog_store.get_effective_baseline(
                lineage_key, forbidden_sb_ids=_sealed_or_forgotten_sb_ids(svc.runtime.store)
            )
            rolled_back = eff_after.to_dict() if eff_after is not None else None
        elif kind == "stretch_link" and isinstance(getattr(svc, "_tree_forest_cache", None), dict):
            svc._tree_forest_cache.clear()
        return {"ok": True, "retracted": True, "rejection": rej.to_dict(), "effective_baseline_after": rolled_back}


def execute_reopen_derivation(
    svc: Any, payload: Mapping[str, Any], *, enforced_read_tier: str | None = None,
) -> dict[str, Any]:
    """POST /v1/memory/derivations/reopen: lift a rejection preserving audit history."""
    svc._enforce_inspiration_access(payload, enforced_read_tier=enforced_read_tier)
    rid = payload.get("rejection_id")
    if not isinstance(rid, str) or not rid.strip():
        raise InvalidRequest("rejection_id must be a nonempty string")
    auth_ref = str(payload.get("authority_ref") or "user").strip() or "user"
    reopened_at = str(payload.get("now") or payload.get("reopened_at") or "").strip() or utc_now_iso()
    with svc._state_lock:
        cog_store = svc.get_cognition_store()
        rej = cog_store.reopen_rejection(rid.strip(), authority_ref=auth_ref, reopened_at=reopened_at)
        if rej is None:
            return {"ok": True, "reopened": False, "rejection_id": rid.strip()}
        restored: dict[str, Any] | None = None
        if rej.artifact_kind == "cognition_baseline":
            eff = cog_store.get_effective_baseline(
                rej.lineage_key, forbidden_sb_ids=_sealed_or_forgotten_sb_ids(svc.runtime.store)
            )
            restored = eff.to_dict() if eff is not None else None
        elif rej.artifact_kind == "stretch_link" and isinstance(getattr(svc, "_tree_forest_cache", None), dict):
            svc._tree_forest_cache.clear()
        return {
            "ok": True, "reopened": True,
            "rejection": rej.to_dict(), "effective_baseline_after": restored,
        }


def execute_cognition_history(
    svc: Any, payload: Mapping[str, Any], *, enforced_read_tier: str | None = None,
) -> dict[str, Any]:
    """POST /v1/memory/cognition/history: inspect baselines, worktree drafts & rejections."""
    if not isinstance(payload, Mapping):
        raise InvalidRequest("JSON object required")
    is_abstract = (enforced_read_tier == "abstract_only") or bool(payload.get("disallow_raw_spans", False))
    explicit_uid = extract_explicit_user_id(payload)
    raw_scope = payload.get("scope")
    req_scope = raw_scope.strip() if isinstance(raw_scope, str) and raw_scope.strip() else None
    lineage_id = str(payload.get("lineage_id") or "").strip() or None
    as_of = str(payload.get("as_of") or "").strip() or None

    with svc._state_lock:
        cog_store = svc.get_cognition_store()
        store = svc.runtime.store
        s_idx = svc._read_scope_index_locked() if (
            req_scope is not None or (svc.tenant_isolation == "shared" and explicit_uid is not None)
        ) else None
        enforce_user = should_enforce_shared_user_filter(svc.tenant_isolation, explicit_uid, s_idx)
        sealed_or_forgotten = _sealed_or_forgotten_sb_ids(store)
        redact_base = build_forgets_text_redactor(store)
        redact = (lambda t: scrub_abstract_only_text(redact_base(t))) if is_abstract else redact_base

        if lineage_id:
            eff_one = cog_store.get_effective_baseline(
                lineage_id, as_of=as_of, forbidden_sb_ids=sealed_or_forgotten
            )
            eff_map = {lineage_id: eff_one} if eff_one is not None else {}
        else:
            eff_map = cog_store.load_all_effective_baselines(
                as_of=as_of, forbidden_sb_ids=sealed_or_forgotten
            )
        effective_out: list[dict[str, Any]] = []
        histories_out: dict[str, list[dict[str, Any]]] = {}
        for eff in eff_map.values():
            vis, ev_ok, stale_sbs = _baseline_passes_scope_and_forget(
                eff, store=store, scope_index=s_idx, req_scope=req_scope,
                explicit_user_id=explicit_uid, enforce_user=enforce_user,
                sealed_or_forgotten=sealed_or_forgotten,
            )
            if not vis:
                continue
            d = eff.to_dict()
            d["content"] = redact(d["content"])
            d["applicability"] = redact(d["applicability"]) if d["applicability"] else ""
            d["unresolved"] = redact(d["unresolved"]) if d["unresolved"] else ""
            d["evidence_complete"] = ev_ok
            if stale_sbs:
                d["stale_support_sb_ids"] = stale_sbs
            effective_out.append(d)
        if lineage_id:
            histories_out[lineage_id] = [
                {**rev.to_dict(), "content": redact(rev.content)}
                for rev in cog_store.get_history(lineage_id)
                if _baseline_passes_scope_and_forget(
                    rev, store=store, scope_index=s_idx, req_scope=req_scope,
                    explicit_user_id=explicit_uid, enforce_user=enforce_user,
                    sealed_or_forgotten=sealed_or_forgotten,
                )[0]
            ]

        drafts_out: list[dict[str, Any]] = []
        for dr in cog_store.list_drafts(lineage_id=lineage_id):
            if any(g in sealed_or_forgotten for g in dr.supporting_sb_ids):
                continue
            if (enforce_user or req_scope is not None) and not all(
                (b := store.block_by_id.get(g)) is not None
                and block_matches_tenant_and_scope(
                    b, s_idx, user_id=explicit_uid, scope=req_scope, enforce_user=enforce_user
                )
                for g in dr.supporting_sb_ids
            ):
                continue
            dd = dr.to_dict()
            dd["candidate_content"] = redact(dd["candidate_content"])
            dd["qualifying_cycles"] = cog_store.draft_observation_count(dr.draft_id)
            drafts_out.append(dd)

        rejs_out = [
            {**r.to_dict(), "rejected_content": redact(r.rejected_content)}
            for r in cog_store.list_rejections(lineage_key=lineage_id)
        ]
        return {
            "ok": True, "as_of": as_of, "compiled_cognition": effective_out,
            "histories": histories_out, "cognition_drafts": drafts_out, "rejections": rejs_out,
        }


def execute_commit_explicit_cognition(
    svc: Any, payload: Mapping[str, Any], *, enforced_read_tier: str | None = None,
) -> dict[str, Any]:
    """Explicit Path-A cognition stage/promote helper (zero LLM, respects rejection & union-find gates)."""
    svc._enforce_inspiration_access(payload, enforced_read_tier=enforced_read_tier)
    lid, content = str(payload.get("lineage_id") or "").strip(), str(payload.get("content") or "").strip()
    raw_sbs = payload.get("supporting_sb_ids")
    if not lid or not content or not isinstance(raw_sbs, Sequence) or isinstance(raw_sbs, (str, bytes)):
        raise InvalidRequest("lineage_id, content, and supporting_sb_ids list are required")
    sup = normalize_sb_ids([str(x) for x in raw_sbs])
    support_kind = str(payload.get("support_kind") or "explicit_path_a").strip()
    stable_key = str(payload.get("stable_key") or "").strip()
    applicability = str(payload.get("applicability") or "").strip()
    unresolved = str(payload.get("unresolved") or "").strip()
    known_at = str(payload.get("known_at") or payload.get("now") or "").strip() or utc_now_iso()

    with svc._state_lock:
        cog_store = svc.get_cognition_store()
        prev = cog_store.get_effective_baseline(lid)
        cand = CognitionCompileCandidate(
            lineage_id=lid, stable_key=stable_key or (prev.stable_key if prev else ""),
            support_kind=support_kind, arriving_sb_ids=sup,
            authorized_sb_ids=normalize_sb_ids((*(prev.supporting_sb_ids if prev else ()), *sup)),
            previous_baseline=prev, open_draft=cog_store.find_open_draft(lid),
            relevant_rejections=tuple(
                cog_store.relevant_rejections(lineage_keys=(lid,), source_sb_ids=sup)
            ),
        )
        prop = ParsedCognitionProposal(
            status="PROPOSED", content=content, supporting_sb_ids=sup,
            applicability=applicability, unresolved=unresolved,
        )
        res = evaluate_and_commit_proposal(
            cand=cand, proposal=prop, store=svc.runtime.store, cognition_store=cog_store,
            known_at=known_at, model_trace={"provider": str(payload.get("provider") or "explicit_path_a")[:128]},
        )
        return {"ok": True, **res}


__all__ = [
    "VALID_READOUT_MODES", "apply_search_readout_postprocess_locked",
    "enrich_tree_mount_with_cognition", "execute_cognition_history",
    "execute_commit_explicit_cognition", "execute_reopen_derivation",
    "execute_retract_derivation", "filter_rejected_sops", "filter_rejected_stretch_links",
    "order_readout_by_active_heads", "prepend_compiled_cognition_data_items",
    "resolve_readout_mode", "select_compiled_cognition_locked",
]
