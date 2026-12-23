"""Incremental `B1 + M4 -> B2` Cognition Compiler, Anti-Inflation Promotion Gate & Dual-Track Sleep.

Implements compiled-first frontier matching (soft temporal prior, zero hard day cutoff), global
transitive raw-span Union-Find independent support counting (LCE F07/F08/Z0-B4), bounded
egress-scrubbed prompts with active negative-constraint injection (`relevant_rejections`),
fail-closed source + arriving-edge validation, `ConservativePromotionPolicy`, and both Agent
pull/commit (`sleep_prepare`/`sleep_commit`) and API/offline (`sleep()`) execution tracks.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Collection, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from typing import Any

import numpy as np

from ._utils import parse_epoch, sb_num_sort_key, sha256_text, utc_now_iso
from .cognition_store import (
    CognitionBaseline,
    CognitionDraft,
    DerivedRejection,
    SQLiteCognitionStore,
    compute_cognition_content_hash,
    normalize_cognition_text,
    normalize_sb_ids,
)
from .engine import StoredSB, TrueSpanStore, tokenize_mixed
from .project_tree import ProjectTreeForest
from .security import scrub_egress_text

_TEMPORAL_HALF_LIFE_DAYS = 180.0
_TEMPORAL_FLOOR = 0.35
_FRONTIER_ABSORPTION_THRESHOLD = 0.62
_FRONTIER_RESCUE_SUPPORT_COS = 0.82
_MAX_BASELINE_SUPPORT_SBS = 64
_MAX_COGNITION_CONTENT_CHARS = 600
_MAX_AUX_FIELD_CHARS = 240
_COGNITION_BATCH_SIZE = 6


@dataclass(frozen=True, slots=True)
class SupportAuthorityStats:
    """Transitive raw-span Union-Find authority metrics preventing recap/overlap inflation."""

    independent_components: int
    distinct_sessions: int
    raw_span_count: int
    component_keys: tuple[str, ...]


@dataclass(frozen=True)
class CognitionCompileCandidate:
    """Bounded incremental compilation unit (`B1 + M4 -> B2` or new emergent lineage)."""

    lineage_id: str
    stable_key: str
    support_kind: str  # "frontier" | "emergent" | "explicit_path_a"
    arriving_sb_ids: tuple[str, ...]
    authorized_sb_ids: tuple[str, ...]
    previous_baseline: CognitionBaseline | None
    open_draft: CognitionDraft | None
    relevant_rejections: tuple[DerivedRejection, ...]
    frontier_score: float = 0.0
    root_label: str = ""


@dataclass(frozen=True, slots=True)
class ParsedCognitionProposal:
    """Validated bounded interpretation outcome (`PROPOSED`, `NO_CHANGE`, or `UNKNOWN`)."""

    status: str  # "PROPOSED" | "NO_CHANGE" | "UNKNOWN"
    content: str = ""
    supporting_sb_ids: tuple[str, ...] = ()
    applicability: str = ""
    unresolved: str = ""
    rejection_reason: str = ""


# ---------------------------------------------------------------------------
# Transitive Raw-Span Union-Find & Anti-Inflation Support Identity
# ---------------------------------------------------------------------------


def count_independent_support_units(
    sb_ids: Sequence[str],
    store: TrueSpanStore,
) -> SupportAuthorityStats:
    """LCE global transitive raw-span Union-Find + normalized-recap collapsing.

    Merges two SBs into the same independent support unit whenever:
    1. They share any raw `span_id` (transitively: `{E1,E2}` + `{E2,E3}` -> 1 component), OR
    2. Their normalized text is identical (prevents cross-session verbatim recaps from
       inflating support count).
    """
    norm_ids = [gid for gid in normalize_sb_ids(sb_ids) if gid in store.block_by_id]
    if not norm_ids:
        return SupportAuthorityStats(0, 0, 0, ())

    parent = {gid: gid for gid in norm_ids}

    def _find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: str, b: str) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    span_owner: dict[str, str] = {}
    content_owner: dict[str, str] = {}
    all_spans: set[str] = set()
    for gid in norm_ids:
        blk = store.block_by_id[gid]
        chash = compute_cognition_content_hash(blk.text)
        if chash in content_owner:
            _union(gid, content_owner[chash])
        else:
            content_owner[chash] = gid
        for sid in blk.spans:
            all_spans.add(sid)
            if sid in span_owner:
                _union(gid, span_owner[sid])
            else:
                span_owner[sid] = gid

    comp_members: dict[str, list[str]] = {}
    for gid in norm_ids:
        comp_members.setdefault(_find(gid), []).append(gid)

    comp_keys: list[str] = []
    comp_sessions: set[str] = set()
    for members in comp_members.values():
        m_sorted = sorted(members, key=sb_num_sort_key)
        raw_set = sorted({sid for m in m_sorted for sid in store.block_by_id[m].spans})
        sig_payload = json.dumps(raw_set or m_sorted, ensure_ascii=False, separators=(",", ":"))
        comp_keys.append("rawcomp_" + hashlib.sha256(sig_payload.encode("utf-8")).hexdigest()[:20])
        sess_set = {store.block_by_id[m].session_id for m in m_sorted if store.block_by_id[m].session_id}
        if len(sess_set) == 1:
            comp_sessions.update(sess_set)
        elif sess_set:
            comp_sessions.add(sorted(sess_set)[0])

    return SupportAuthorityStats(
        independent_components=len(comp_members),
        distinct_sessions=len(comp_sessions),
        raw_span_count=len(all_spans),
        component_keys=tuple(sorted(comp_keys)),
    )


def compute_qualifying_support_identity(
    lineage_id: str,
    support_kind: str,
    supporting_sb_ids: Sequence[str],
    store: TrueSpanStore,
) -> str:
    """Order-insensitive, recap-invariant support fingerprint for `cognition_draft_observations`.

    Prevents Z0-B4 / Z2 / R3 inflation: permuting SB order or adding verbatim recaps with
    overlapping spans yields the exact same `support_identity` and never increments cycle count.
    """
    stats = count_independent_support_units(supporting_sb_ids, store)
    content_hashes = sorted(
        {
            compute_cognition_content_hash(store.block_by_id[gid].text)
            for gid in normalize_sb_ids(supporting_sb_ids)
            if gid in store.block_by_id
        }
    )
    payload = json.dumps(
        {
            "lineage_id": str(lineage_id).strip(),
            "support_kind": str(support_kind).strip(),
            "components": list(stats.component_keys),
            "content_hashes": content_hashes,
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return "qsup_" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


# ---------------------------------------------------------------------------
# Compiled-First Frontier Discovery (Soft Temporal Prior, Zero Hard Cutoff)
# ---------------------------------------------------------------------------


def _is_sb_eligible_for_cognition(
    blk: StoredSB,
    store: TrueSpanStore,
    *,
    as_of_ep: float | None = None,
    allowed_sb_ids: AbstractSet[str] | None = None,
) -> bool:
    if blk.lifecycle != "active" or blk.forgets or not (blk.text or "").strip():
        return False
    if allowed_sb_ids is not None and blk.global_id not in allowed_sb_ids:
        return False
    if blk.spans and all(sid in store.sealed_span_ids for sid in blk.spans):
        return False
    if as_of_ep is not None and blk.timestamp:
        ep = parse_epoch(blk.timestamp)
        if ep is not None and ep > as_of_ep + 1e-6:
            return False
    return True


def _soft_temporal_prior(arriving_ep: float | None, frontier_ep: float | None) -> float:
    """LCE soft temporal decay with 0.35 floor (never a hard day-window cutoff)."""
    if arriving_ep is None or frontier_ep is None:
        return 0.65
    age_days = max(0.0, (arriving_ep - frontier_ep) / 86400.0)
    return _TEMPORAL_FLOOR + (1.0 - _TEMPORAL_FLOOR) * math.pow(2.0, -age_days / _TEMPORAL_HALF_LIFE_DAYS)


def _token_jaccard(text_a: str, text_b: str) -> float:
    ta = {t for t in tokenize_mixed(text_a) if len(t) >= 2 and not t.startswith("~")}
    tb = {t for t in tokenize_mixed(text_b) if len(t) >= 2 and not t.startswith("~")}
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / max(1, len(ta | tb))


def _sb_vector_map(
    store: TrueSpanStore,
    encode_fn: Callable[[list[str]], np.ndarray],
    precomputed_sb_vecs: Mapping[str, np.ndarray] | None,
    needed_ids: Collection[str],
) -> dict[str, np.ndarray]:
    vecs: dict[str, np.ndarray] = {}
    missing_ids: list[str] = []
    for gid in sorted(set(needed_ids), key=sb_num_sort_key):
        if precomputed_sb_vecs and gid in precomputed_sb_vecs:
            v = np.asarray(precomputed_sb_vecs[gid], dtype=np.float32)
            norm = float(np.linalg.norm(v))
            vecs[gid] = (v / norm) if norm > 1e-8 else v
        elif gid in store.block_by_id:
            missing_ids.append(gid)
    if missing_ids:
        arr = encode_fn([store.block_by_id[gid].text for gid in missing_ids])
        for gid, v in zip(missing_ids, arr, strict=True):
            v32 = np.asarray(v, dtype=np.float32)
            norm = float(np.linalg.norm(v32))
            vecs[gid] = (v32 / norm) if norm > 1e-8 else v32
    return vecs


def _mean_unit_vec(ids: Sequence[str], vecs: Mapping[str, np.ndarray]) -> np.ndarray | None:
    arr = [vecs[g] for g in ids if g in vecs]
    if not arr:
        return None
    m = np.mean(np.stack(arr, axis=0), axis=0).astype(np.float32)
    norm = float(np.linalg.norm(m))
    return (m / norm) if norm > 1e-8 else None


def _max_sb_epoch(sb_ids: Sequence[str], store: TrueSpanStore) -> float | None:
    eps = [
        ep
        for g in sb_ids
        if g in store.block_by_id
        and (ep := parse_epoch(store.block_by_id[g].timestamp)) is not None
    ]
    return max(eps) if eps else None


def _collect_active_frontier_items(
    cognition_store: SQLiteCognitionStore,
    *,
    eligible_ids: AbstractSet[str],
    sealed_or_forgotten: AbstractSet[str],
    as_of: str | None,
) -> dict[str, tuple[CognitionBaseline | None, CognitionDraft | None, str, tuple[str, ...]]]:
    items: dict[str, tuple[CognitionBaseline | None, CognitionDraft | None, str, tuple[str, ...]]] = {}
    eff_by_lid = cognition_store.load_all_effective_baselines(
        as_of=as_of, forbidden_sb_ids=sealed_or_forgotten
    )
    open_drafts: dict[str, CognitionDraft] = {}
    for dr in cognition_store.list_drafts(status="OPEN"):
        open_drafts.setdefault(dr.lineage_id, dr)
    for lid in cognition_store.list_lineages():
        eff = eff_by_lid.get(lid)
        draft = open_drafts.get(lid)
        fallback = cognition_store.get_head(lid) if (eff is None and draft is None) else None
        if fallback is not None and any(g in sealed_or_forgotten for g in fallback.supporting_sb_ids):
            fallback = None
        if eff is None and draft is None and fallback is None:
            continue
        sup = tuple(
            g
            for g in normalize_sb_ids(
                (
                    *(eff.supporting_sb_ids if eff else ()),
                    *(draft.supporting_sb_ids if draft else ()),
                    *(fallback.supporting_sb_ids if fallback else ()),
                )
            )
            if g in eligible_ids
        )
        if not sup:
            continue
        sk = (
            (draft.stable_key if draft and draft.stable_key else "")
            or (eff.stable_key if eff else "")
            or (fallback.stable_key if fallback else "")
        )
        items[lid] = (eff, draft, sk, sup)
    for lid, dr in open_drafts.items():
        if lid in items:
            continue
        sup = tuple(g for g in dr.supporting_sb_ids if g in eligible_ids)
        if sup:
            items[lid] = (None, dr, dr.stable_key, sup)
    return items


def _group_arriving_sbs(
    store: TrueSpanStore,
    arriving_ids: Sequence[str],
    forest: ProjectTreeForest | None,
) -> tuple[dict[str, list[str]], dict[str, str]]:
    sb_to_node: dict[str, tuple[str, str]] = {}
    if forest is not None:
        for root in forest.trees:
            r_label = root.root_signature or ", ".join(root.root_anchors[:4])
            for ch in root.children:
                if ch.stable_key:
                    c_label = ch.root_signature or r_label
                    for gid in ch.active_sb_ids:
                        sb_to_node[gid] = (ch.stable_key, c_label)
            if root.stable_key:
                for gid in root.active_sb_ids:
                    sb_to_node.setdefault(gid, (root.stable_key, r_label))
    grouped: dict[str, list[str]] = {}
    labels: dict[str, str] = {}
    for gid in arriving_ids:
        sk, lbl = sb_to_node.get(gid, ("", ""))
        gkey = sk or f"session:{store.block_by_id[gid].session_id or 'default'}"
        grouped.setdefault(gkey, []).append(gid)
        if lbl and gkey not in labels:
            labels[gkey] = lbl
    return grouped, labels


def _match_best_frontier_lineage(
    store: TrueSpanStore,
    g_sbs: Sequence[str],
    stable_key: str,
    frontier_items: Mapping[str, tuple[CognitionBaseline | None, CognitionDraft | None, str, tuple[str, ...]]],
    matched_lineages: AbstractSet[str],
    sb_vecs: Mapping[str, np.ndarray],
) -> tuple[str | None, float]:
    g_vec = _mean_unit_vec(g_sbs, sb_vecs)
    g_text = " ".join(store.block_by_id[g].text for g in g_sbs if g in store.block_by_id)
    g_ep = _max_sb_epoch(g_sbs, store)
    best_lid: str | None = None
    best_score = -1.0
    for lid, (eff, draft, f_sk, f_sup) in frontier_items.items():
        if lid in matched_lineages:
            continue
        if stable_key and f_sk and stable_key == f_sk:
            return lid, 1.0
        f_ep = _max_sb_epoch(f_sup, store)
        if g_ep is not None and f_ep is not None and f_ep > g_ep + 1e-6:
            continue
        f_cen = _mean_unit_vec(f_sup, sb_vecs)
        cen_cos = float(np.dot(g_vec, f_cen)) if (g_vec is not None and f_cen is not None) else 0.0
        max_sup_cos = max(
            (float(np.dot(sb_vecs[a], sb_vecs[b])) for a in g_sbs if a in sb_vecs for b in f_sup if b in sb_vecs),
            default=0.0,
        )
        f_text = (draft.candidate_content if draft else "") or (eff.content if eff else "")
        f_sup_text = " ".join(store.block_by_id[g].text for g in f_sup if g in store.block_by_id)
        jac = max(_token_jaccard(g_text, f_text), _token_jaccard(g_text, f_sup_text))
        score = 0.45 * max(0.0, cen_cos) + 0.30 * max(0.0, max_sup_cos) + 0.15 * jac + 0.10 * _soft_temporal_prior(g_ep, f_ep)
        if (score >= _FRONTIER_ABSORPTION_THRESHOLD or max_sup_cos >= _FRONTIER_RESCUE_SUPPORT_COS) and score > best_score:
            best_lid, best_score = lid, score
    return best_lid, best_score


def _resolve_node_sbs(
    g_sbs: Sequence[str], stable_key: str, forest: ProjectTreeForest | None, eligible_ids: AbstractSet[str]
) -> list[str]:
    node_sbs = list(g_sbs)
    if stable_key and forest is not None:
        for root in forest.trees:
            for node in (root, *root.children):
                if node.stable_key == stable_key:
                    node_sbs = [g for g in node.active_sb_ids if g in eligible_ids]
                    break
    return sorted(set(node_sbs), key=sb_num_sort_key)[-_MAX_BASELINE_SUPPORT_SBS:]


def discover_cognition_candidates(
    store: TrueSpanStore, cognition_store: SQLiteCognitionStore,
    encode_fn: Callable[[list[str]], np.ndarray], *, forest: ProjectTreeForest | None = None,
    precomputed_sb_vecs: Mapping[str, np.ndarray] | None = None, as_of: str | None = None,
    allowed_sb_ids: AbstractSet[str] | None = None, force_scan: bool = False,
    epistemic_store: Any | None = None, metabolism_store: Any | None = None,
) -> list[CognitionCompileCandidate]:
    """Discover bounded `B1 + M4 -> B2` frontier candidates and new emergent lineage candidates."""
    as_of_ep = parse_epoch(as_of)
    eligible_sbs = [
        b for b in store.blocks
        if _is_sb_eligible_for_cognition(b, store, as_of_ep=as_of_ep, allowed_sb_ids=allowed_sb_ids)
    ]
    if epistemic_store is not None and eligible_sbs:
        from .epistemic_classifier import filter_cognition_eligible_sbs
        eligible_sbs = filter_cognition_eligible_sbs(eligible_sbs, store, epistemic_store, as_of=as_of)
    if metabolism_store is not None and eligible_sbs:
        from .memory_metabolism import filter_provisional_sbs_for_cognition
        eligible_sbs = filter_provisional_sbs_for_cognition(eligible_sbs, metabolism_store, as_of=as_of)
    if not eligible_sbs:
        return []
    eligible_ids = {b.global_id for b in eligible_sbs}
    sealed_or_forgotten = {
        b.global_id for b in store.blocks
        if b.lifecycle != "active" or bool(b.forgets)
        or (b.spans and all(sid in store.sealed_span_ids for sid in b.spans))
    }
    prev_wm = set() if force_scan else cognition_store.get_cognition_watermark_sb_ids()
    arriving_ids = [b.global_id for b in eligible_sbs if b.global_id not in prev_wm]
    if not arriving_ids:
        return []

    frontier_items = _collect_active_frontier_items(
        cognition_store, eligible_ids=eligible_ids, sealed_or_forgotten=sealed_or_forgotten, as_of=as_of,
    )
    needed_vec_ids = set(arriving_ids) | {g for _, _, _, sup in frontier_items.values() for g in sup}
    sb_vecs = _sb_vector_map(store, encode_fn, precomputed_sb_vecs, needed_vec_ids)
    grouped_arriving, group_labels = _group_arriving_sbs(store, arriving_ids, forest)

    candidates: list[CognitionCompileCandidate] = []
    matched_lineages: set[str] = set()
    for gkey in sorted(grouped_arriving.keys()):
        g_sbs = sorted(grouped_arriving[gkey], key=sb_num_sort_key)
        stable_key = "" if gkey.startswith("session:") else gkey
        best_lid, best_score = _match_best_frontier_lineage(
            store, g_sbs, stable_key, frontier_items, matched_lineages, sb_vecs
        )
        if best_lid is not None:
            matched_lineages.add(best_lid)
            eff, draft, f_sk, f_sup = frontier_items[best_lid]
            new_only = tuple(g for g in g_sbs if g not in set(f_sup))
            if not new_only and not (draft is not None and draft.needs_rebuild):
                continue
            auth = normalize_sb_ids((*f_sup, *g_sbs))[-_MAX_BASELINE_SUPPORT_SBS:]
            rejs = tuple(
                cognition_store.relevant_rejections(
                    lineage_keys=(best_lid,), source_sb_ids=auth,
                    artifact_kinds=("cognition_baseline", "cognition_draft"), as_of=as_of,
                )
            )
            candidates.append(
                CognitionCompileCandidate(
                    lineage_id=best_lid, stable_key=stable_key or f_sk, support_kind="frontier",
                    arriving_sb_ids=new_only or tuple(g_sbs), authorized_sb_ids=auth,
                    previous_baseline=eff, open_draft=draft, relevant_rejections=rejs,
                    frontier_score=round(best_score, 4), root_label=group_labels.get(gkey, ""),
                )
            )
            continue

        node_sbs = _resolve_node_sbs(g_sbs, stable_key, forest, eligible_ids)
        if len(node_sbs) < 2:
            continue
        lid = (
            f"cog_{sha256_text('sk|' + stable_key)[:16]}"
            if stable_key
            else f"cog_{sha256_text('sbs|' + ','.join(node_sbs[:4]))[:16]}"
        )
        if lid in matched_lineages or lid in frontier_items:
            continue
        rejs = tuple(
            cognition_store.relevant_rejections(
                lineage_keys=(lid,), source_sb_ids=node_sbs,
                artifact_kinds=("cognition_baseline", "cognition_draft"), as_of=as_of,
            )
        )
        candidates.append(
            CognitionCompileCandidate(
                lineage_id=lid, stable_key=stable_key, support_kind="emergent",
                arriving_sb_ids=tuple(g_sbs), authorized_sb_ids=tuple(node_sbs),
                previous_baseline=None, open_draft=None, relevant_rejections=rejs,
                frontier_score=0.0, root_label=group_labels.get(gkey, ""),
            )
        )

    candidates.sort(key=lambda c: (0 if c.support_kind == "frontier" else 1, -c.frontier_score, c.lineage_id))
    return candidates


# ---------------------------------------------------------------------------
# Egress-Scrubbed `B1 + M4 -> B2` Prompt & Strict Fail-Closed Parser
# ---------------------------------------------------------------------------


def build_cognition_compile_prompt(
    cand: CognitionCompileCandidate,
    store: TrueSpanStore,
) -> str:
    """Build a bounded egress-scrubbed `B1 + M4 -> B2` prompt with negative-constraint injection."""
    lines: list[str] = [
        "You are a longitudinal cognition compiler. Produce ONE concise, factual, grounded "
        "understanding JSON object (<= 500 chars) over ONLY the authorized evidence below.",
        'Return JSON: {"status": "PROPOSED"|"NO_CHANGE"|"UNKNOWN", "content": "...", '
        '"supporting_sb_ids": ["N1", ...], "applicability": "...", "unresolved": "..."}.',
        "Rules: Use `NO_CHANGE` if previous accepted understanding already captures the delta; "
        "use `UNKNOWN` if evidence is insufficient or contradictory without resolution; "
        "NEVER cite SB IDs outside the authorized list; NEVER regenerate any Active User Rejection "
        "(even paraphrased) unless genuinely new evidence overrides it.",
        f"Lineage: {cand.lineage_id} | mode={cand.support_kind}"
        + (f" | scope={cand.stable_key}" if cand.stable_key else "")
        + (f" | topic={cand.root_label}" if cand.root_label else ""),
    ]
    if cand.previous_baseline is not None:
        pb = cand.previous_baseline
        lines.append(
            f"Previous Accepted Baseline (B1 rev={pb.revision_number}, known_at={pb.known_at}): {pb.content}"
        )
        if pb.applicability:
            lines.append(f"  B1 applicability: {pb.applicability}")
        if pb.unresolved:
            lines.append(f"  B1 unresolved: {pb.unresolved}")
    if cand.open_draft is not None:
        lines.append(f"Current Open Worktree Draft: {cand.open_draft.candidate_content}")

    if cand.relevant_rejections:
        lines.append("Active User Rejections / Negative Constraints (DO NOT repeat or paraphrase):")
        for rej in cand.relevant_rejections[:6]:
            rsn = f" (reason: {rej.reason})" if rej.reason else ""
            lines.append(f"- [{rej.rejection_scope}] DENIED: {rej.rejected_content}{rsn}")

    arriving_set = set(cand.arriving_sb_ids)
    prior_ids = [g for g in cand.authorized_sb_ids if g not in arriving_set][-8:]
    if prior_ids:
        lines.append("Prior Support Context:")
        for gid in prior_ids:
            blk = store.block_by_id.get(gid)
            if blk is not None:
                lines.append(f"- {gid} [{blk.timestamp}] {blk.text}")

    lines.append("Delta Arriving Evidence (M4 — must ground updates here):")
    for gid in cand.arriving_sb_ids:
        blk = store.block_by_id.get(gid)
        if blk is not None:
            lines.append(f"- {gid} [{blk.timestamp}] {blk.text}")

    return scrub_egress_text("\n".join(lines), trust_zone="cloud", redact_credentials=True, redact_pii=True)


def _clip_text(text: str, limit: int) -> str:
    clean = normalize_cognition_text(text)
    if len(clean) <= limit:
        return clean
    return clean[: max(16, limit - 1)].rstrip(" ,;，；、") + "…"


def parse_cognition_compile_response(
    raw_output: str,
    cand: CognitionCompileCandidate,
) -> ParsedCognitionProposal:
    """Strictly parse and fail-close validate model output against authorized SBs & arriving-edge guard."""
    txt = (raw_output or "").strip()
    upper = txt.upper()
    if not txt or upper == "UNKNOWN":
        return ParsedCognitionProposal(status="UNKNOWN")
    if upper == "NO_CHANGE":
        return ParsedCognitionProposal(status="NO_CHANGE")

    lo, hi = txt.find("{"), txt.rfind("}")
    if lo == -1 or hi < lo:
        return ParsedCognitionProposal(status="UNKNOWN", rejection_reason="unparseable_json")
    try:
        obj = json.loads(txt[lo : hi + 1])
    except json.JSONDecodeError:
        return ParsedCognitionProposal(status="UNKNOWN", rejection_reason="json_decode_error")
    if not isinstance(obj, Mapping):
        return ParsedCognitionProposal(status="UNKNOWN", rejection_reason="non_object_json")

    status = str(obj.get("status") or "PROPOSED").strip().upper()
    if status in ("UNKNOWN", "NO_CHANGE"):
        return ParsedCognitionProposal(status=status)
    if status != "PROPOSED":
        return ParsedCognitionProposal(status="UNKNOWN", rejection_reason=f"invalid_status:{status}")

    content = _clip_text(str(obj.get("content") or ""), _MAX_COGNITION_CONTENT_CHARS)
    if not content:
        return ParsedCognitionProposal(status="UNKNOWN", rejection_reason="empty_content")

    raw_sbs = obj.get("supporting_sb_ids")
    auth_set = set(cand.authorized_sb_ids)
    if isinstance(raw_sbs, Sequence) and not isinstance(raw_sbs, (str, bytes)):
        cited = normalize_sb_ids([str(x) for x in raw_sbs])
    else:
        cited = ()
    if not cited:
        return ParsedCognitionProposal(status="UNKNOWN", rejection_reason="empty_support")
    unauthorized = [g for g in cited if g not in auth_set]
    if unauthorized:
        return ParsedCognitionProposal(
            status="UNKNOWN",
            rejection_reason=f"unauthorized_sb_ids:{','.join(unauthorized[:4])}",
        )

    # Arriving-edge guard (LCE projection.py:1066-1075): frontier update MUST cite >= 1 arriving SB
    if cand.support_kind == "frontier" and cand.previous_baseline is not None:
        if not (set(cited) & set(cand.arriving_sb_ids)):
            return ParsedCognitionProposal(status="UNKNOWN", rejection_reason="missing_arriving_edge")
        # Preserve cumulative live support from B1 merged with newly cited M4 SBs
        prev_live = [g for g in cand.previous_baseline.supporting_sb_ids if g in auth_set]
        final_support = normalize_sb_ids((*prev_live, *cited))[-_MAX_BASELINE_SUPPORT_SBS:]
    else:
        final_support = cited[-_MAX_BASELINE_SUPPORT_SBS:]

    return ParsedCognitionProposal(
        status="PROPOSED",
        content=content,
        supporting_sb_ids=final_support,
        applicability=_clip_text(str(obj.get("applicability") or ""), _MAX_AUX_FIELD_CHARS),
        unresolved=_clip_text(str(obj.get("unresolved") or ""), _MAX_AUX_FIELD_CHARS),
    )


def build_deterministic_cognition_proposal(
    cand: CognitionCompileCandidate,
    store: TrueSpanStore,
) -> ParsedCognitionProposal:
    """Zero-LLM grounded deterministic compiler used only when offline compilation is opted in."""
    auth_live = [g for g in cand.authorized_sb_ids if g in store.block_by_id]
    if not auth_live:
        return ParsedCognitionProposal(status="UNKNOWN")
    snippets: list[str] = []
    if cand.previous_baseline is not None:
        snippets.append(cand.previous_baseline.content)
        delta_sbs = [g for g in cand.arriving_sb_ids if g in store.block_by_id]
        if not delta_sbs:
            return ParsedCognitionProposal(status="NO_CHANGE")
        for g in delta_sbs[-2:]:
            snippets.append(store.block_by_id[g].text)
    else:
        for g in auth_live[-3:]:
            snippets.append(store.block_by_id[g].text)
    merged = _clip_text(" ; ".join(dict.fromkeys(s.strip() for s in snippets if s.strip())), _MAX_COGNITION_CONTENT_CHARS)
    if not merged:
        return ParsedCognitionProposal(status="UNKNOWN")
    return ParsedCognitionProposal(
        status="PROPOSED",
        content=merged,
        supporting_sb_ids=tuple(auth_live[-_MAX_BASELINE_SUPPORT_SBS:]),
        applicability=cand.root_label[:_MAX_AUX_FIELD_CHARS] if cand.root_label else "",
        unresolved="",
    )


# ---------------------------------------------------------------------------
# Worktree Staging & Conservative Promotion Policy
# ---------------------------------------------------------------------------


def _max_support_known_at(sb_ids: Sequence[str], store: TrueSpanStore, fallback: str) -> str:
    """Bitemporal invariant (matching stretch.py): derived cognition is known at max support timestamp."""
    best_ts = ""
    best_ep = -1.0
    for gid in sb_ids:
        blk = store.block_by_id.get(gid)
        if blk is None or not blk.timestamp:
            continue
        ep = parse_epoch(blk.timestamp)
        if ep is not None and ep > best_ep:
            best_ep, best_ts = ep, blk.timestamp
    return best_ts or fallback


def evaluate_and_commit_proposal(
    *, cand: CognitionCompileCandidate, proposal: ParsedCognitionProposal,
    store: TrueSpanStore, cognition_store: SQLiteCognitionStore,
    known_at: str | None = None, model_trace: Mapping[str, object] | None = None,
    min_emergent_independent: int = 2, min_emergent_cycles: int = 2,
    epistemic_store: Any | None = None, metabolism_store: Any | None = None,
) -> dict[str, Any]:
    """Enforce rejection ledger -> stage `CognitionDraft` -> check promotion gate -> commit Baseline."""
    if proposal.status != "PROPOSED" or not proposal.content or not proposal.supporting_sb_ids:
        return {"outcome": proposal.status, "promoted": False, "reason": proposal.rejection_reason or proposal.status}

    # Fail-closed live check on all supporting SBs
    for gid in proposal.supporting_sb_ids:
        blk = store.block_by_id.get(gid)
        if blk is None or not _is_sb_eligible_for_cognition(blk, store):
            return {"outcome": "STALE_SUPPORT", "promoted": False, "reason": f"stale_sb:{gid}"}
    if epistemic_store is not None and cand.support_kind != "explicit_path_a":
        from .epistemic_classifier import check_cognition_support_epistemic
        ep_ok, ep_why = check_cognition_support_epistemic(proposal.supporting_sb_ids, store, epistemic_store, now=known_at, as_of=known_at)
        if not ep_ok:
            return {"outcome": "EPISTEMIC_INELIGIBLE", "promoted": False, "reason": ep_why}
    if metabolism_store is not None and cand.support_kind != "explicit_path_a":
        from .memory_metabolism import check_cognition_support_provenance
        pv_ok, pv_why = check_cognition_support_provenance(proposal.supporting_sb_ids, metabolism_store, as_of=known_at)
        if not pv_ok:
            return {"outcome": "PROVISIONAL_UNVERIFIED", "promoted": False, "reason": pv_why}

    # Negative-constraint hard gate (blocks exact/conclusion-claim regeneration)
    if cognition_store.is_rejected(
        artifact_kind="cognition_baseline",
        lineage_key=cand.lineage_id,
        content=proposal.content,
        source_sb_ids=proposal.supporting_sb_ids,
    ) or cognition_store.is_rejected(
        artifact_kind="cognition_draft",
        lineage_key=cand.lineage_id,
        content=proposal.content,
        source_sb_ids=proposal.supporting_sb_ids,
    ):
        return {"outcome": "SUPPRESSED_BY_REJECTION", "promoted": False, "reason": "active_rejection"}

    eff_known = str(known_at or "").strip() or _max_support_known_at(
        proposal.supporting_sb_ids, store, utc_now_iso()
    )
    q_sup_id = compute_qualifying_support_identity(
        cand.lineage_id, cand.support_kind, proposal.supporting_sb_ids, store
    )
    proc_id = "cog_in_" + hashlib.sha256(
        f"{cand.lineage_id}|{q_sup_id}|{compute_cognition_content_hash(proposal.content)}".encode()
    ).hexdigest()[:20]

    draft, cycle_count = cognition_store.stage_draft(
        lineage_id=cand.lineage_id,
        candidate_content=proposal.content,
        supporting_sb_ids=proposal.supporting_sb_ids,
        support_identity=q_sup_id,
        stable_key=cand.stable_key,
        base_baseline=cand.previous_baseline,
        applicability=proposal.applicability,
        unresolved=proposal.unresolved,
        processing_input_id=proc_id,
        support_kind=cand.support_kind,
        now=eff_known,
    )

    stats = count_independent_support_units(draft.supporting_sb_ids, store)
    should_promote = False
    if cand.support_kind == "explicit_path_a":
        should_promote = len(draft.supporting_sb_ids) >= 1 and stats.independent_components >= 1
    elif cand.support_kind == "frontier" and cand.previous_baseline is not None:
        should_promote = cycle_count >= 1 and stats.independent_components >= 1
    else:
        # Path-B emergent lineage: requires >= min_emergent_independent independent units
        # AND either cross-session corroboration or >= min_emergent_cycles qualifying cycles.
        should_promote = (
            len(draft.supporting_sb_ids) >= 2
            and stats.independent_components >= min_emergent_independent
            and (stats.distinct_sessions >= 2 or cycle_count >= min_emergent_cycles)
        )

    if not should_promote:
        return {
            "outcome": "STAGED_DRAFT",
            "promoted": False,
            "draft_id": draft.draft_id,
            "lineage_id": draft.lineage_id,
            "qualifying_cycles": cycle_count,
            "independent_components": stats.independent_components,
            "distinct_sessions": stats.distinct_sessions,
        }

    baseline, revised, reason = cognition_store.commit_revision(
        lineage_id=draft.lineage_id,
        content=draft.candidate_content,
        supporting_sb_ids=draft.supporting_sb_ids,
        known_at=eff_known,
        stable_key=draft.stable_key,
        applicability=draft.applicability,
        unresolved=draft.unresolved,
        model_trace=model_trace,
        draft_id=draft.draft_id,
    )
    return {
        "outcome": reason,
        "promoted": True,
        "revised": revised,
        "baseline_id": baseline.baseline_id,
        "lineage_id": baseline.lineage_id,
        "revision_number": baseline.revision_number,
        "draft_id": draft.draft_id,
        "independent_components": stats.independent_components,
    }


# ---------------------------------------------------------------------------
# Dual-Track Sleep Drivers (API/Offline Track + Agent Pull/Commit Track)
# ---------------------------------------------------------------------------


def _snapshot_for_cognition(
    service: Any,
    *,
    explicit_user_id: str | None,
    scope: str | None,
    as_of: str | None,
) -> tuple[TrueSpanStore, ProjectTreeForest | None, dict[str, np.ndarray], set[str] | None, list[str]]:
    from .service_guards import snapshot_truespan_store

    with service._state_lock:
        live = service.runtime.store
        s_idx, enforce_user, allowed_sb_ids = service._resolve_tenant_scope_filter_locked(
            explicit_user_id=explicit_user_id, scope=scope
        )
        if allowed_sb_ids is not None:
            view = service._filter_store_by_scope(
                live, s_idx or {}, scope, user_id=explicit_user_id, enforce_user=enforce_user
            )
            store_snap = snapshot_truespan_store(view)
            active_ids = sorted(allowed_sb_ids)
        else:
            store_snap = snapshot_truespan_store(live)
            active_ids = sorted(b.global_id for b in live.blocks if b.lifecycle == "active" and not b.forgets)
        pre_vecs: dict[str, np.ndarray] = {}
        if live.blocks:
            ro = service.runtime.readout()
            pre_vecs = {
                b.global_id: ro.v_sbs[bi].copy()
                for bi, b in enumerate(live.blocks)
                if bi < len(ro.v_sbs) and (allowed_sb_ids is None or b.global_id in allowed_sb_ids)
            }
        forest = (
            service.get_or_build_project_forest(
                profile_mode=service._default_tree_profile_mode(scope),
                scope=scope,
                user_id=(explicit_user_id if enforce_user else None),
                as_of=as_of,
                precomputed_sb_vecs=pre_vecs,
                persist=False,
            )
            if store_snap.blocks
            else None
        )
    return store_snap, forest, pre_vecs, allowed_sb_ids, active_ids


def run_sleep_cognition_compilation(
    service: Any,
    *,
    as_of: str | None = None,
    now: str | None = None,
    explicit_user_id: str | None = None,
    scope: str | None = None,
    llm_fn: Callable[[str], str] | None = None,
    offline_deterministic: bool = False,
    force_scan: bool = False,
) -> dict[str, Any]:
    """API / offline sleep compilation track invoked from `TrueSpanV41Service.sleep()`."""
    store_snap, forest, pre_vecs, allowed_sb_ids, active_ids = _snapshot_for_cognition(
        service, explicit_user_id=explicit_user_id, scope=scope, as_of=as_of
    )
    cog_store = service.get_cognition_store()
    eff_llm = llm_fn if llm_fn is not None else service.sleep_llm_fn
    if eff_llm is None and not offline_deterministic:
        return {
            "candidates": 0, "promoted": 0, "staged_drafts": 0, "suppressed": 0,
            "skipped_no_llm": True, "baseline_ids": [],
        }

    ep_store, meta_store = service.get_epistemic_store(), service.get_metabolism_store()
    cands = discover_cognition_candidates(
        store_snap, cog_store, service.encode_fn,
        forest=forest, precomputed_sb_vecs=pre_vecs, as_of=as_of,
        allowed_sb_ids=allowed_sb_ids, force_scan=force_scan, epistemic_store=ep_store, metabolism_store=meta_store,
    )
    explicit_known = str(as_of or now or "").strip() or None
    wm_now = explicit_known or utc_now_iso()
    proposals: list[tuple[CognitionCompileCandidate, ParsedCognitionProposal, dict[str, object]]] = []
    for cand in cands:
        if eff_llm is not None:
            raw = eff_llm(build_cognition_compile_prompt(cand, store_snap))
            prop = parse_cognition_compile_response(raw, cand)
            trace: dict[str, object] = {
                "provider": "sleep_llm",
                "model": str(service.sleep_llm_model or "custom")[:128],
            }
        else:
            prop = build_deterministic_cognition_proposal(cand, store_snap)
            trace = {"provider": "deterministic"}
        proposals.append((cand, prop, trace))

    promoted, staged, suppressed, unknown_cnt = 0, 0, 0, 0
    baseline_ids: list[str] = []
    with service._state_lock:
        live_store = service.runtime.store
        for cand, prop, trace in proposals:
            res = evaluate_and_commit_proposal(
                cand=cand, proposal=prop, store=live_store, cognition_store=cog_store,
                known_at=explicit_known, model_trace=trace, epistemic_store=ep_store, metabolism_store=meta_store,
            )
            if res.get("promoted"):
                promoted += 1
                baseline_ids.append(str(res["baseline_id"]))
            elif res.get("outcome") == "STAGED_DRAFT":
                staged += 1
            elif res.get("outcome") == "SUPPRESSED_BY_REJECTION":
                suppressed += 1
            elif res.get("outcome") in ("UNKNOWN", "NO_CHANGE"):
                unknown_cnt += 1
        if allowed_sb_ids is None and as_of is None:
            cog_store.set_cognition_watermark_sb_ids(active_ids, now=wm_now)

    return {
        "candidates": len(cands),
        "promoted": promoted,
        "staged_drafts": staged,
        "suppressed": suppressed,
        "unknown_or_no_change": unknown_cnt,
        "baseline_ids": baseline_ids,
    }


def maybe_build_cognition_prepare_packet(
    service: Any, *, as_of_clean: str | None, now_iso: str, max_tasks: int,
    phase1_body: dict[str, Any] | None, explicit_user_id: str | None, req_scope: str | None,
    owner_meta: Mapping[str, Any] | None, store_job_fn: Callable[[Any, dict[str, Any]], str],
    force_scan: bool = False,
) -> dict[str, Any] | None:
    """Agent-driven pull stage (`cognition_baselines`) for `POST /v1/memory/sleep/prepare`."""
    store_snap, forest, pre_vecs, allowed_sb_ids, active_ids = _snapshot_for_cognition(
        service, explicit_user_id=explicit_user_id, scope=req_scope, as_of=as_of_clean
    )
    cog_store, ep_store, meta_store = service.get_cognition_store(), service.get_epistemic_store(), service.get_metabolism_store()
    cands = discover_cognition_candidates(
        store_snap, cog_store, service.encode_fn,
        forest=forest, precomputed_sb_vecs=pre_vecs, as_of=as_of_clean,
        allowed_sb_ids=allowed_sb_ids, force_scan=force_scan, epistemic_store=ep_store, metabolism_store=meta_store,
    )
    if not cands:
        if allowed_sb_ids is None and as_of_clean is None and active_ids:
            cog_store.set_cognition_watermark_sb_ids(active_ids, now=now_iso)
        return None

    selected = cands[: min(max_tasks, _COGNITION_BATCH_SIZE)]
    tasks_out: list[dict[str, Any]] = []
    cand_by_tid: dict[str, CognitionCompileCandidate] = {}
    for idx, cand in enumerate(selected, start=1):
        tid = f"COG{idx}"
        cand_by_tid[tid] = cand
        tasks_out.append(
            {
                "task_id": tid,
                "kind": "cognition_baselines",
                "lineage_id": cand.lineage_id,
                "stable_key": cand.stable_key,
                "support_kind": cand.support_kind,
                "arriving_sb_ids": list(cand.arriving_sb_ids),
                "authorized_sb_ids": list(cand.authorized_sb_ids),
                "previous_revision": (
                    cand.previous_baseline.revision_number if cand.previous_baseline else 0
                ),
                "prompt": build_cognition_compile_prompt(cand, store_snap),
            }
        )

    job_id = store_job_fn(
        service,
        {
            **(dict(owner_meta) if owner_meta else {}),
            "stage": "cognition_baselines",
            "cand_by_tid": cand_by_tid,
            "active_ids": active_ids,
            "is_filtered": allowed_sb_ids is not None,
            "as_of_clean": as_of_clean,
            "now_iso": now_iso,
            "all_exhausted": len(selected) == len(cands),
        },
    )
    return {
        "ok": True,
        "stage": "cognition_baselines",
        "job_id": job_id,
        "remaining_after_batch": max(0, len(cands) - len(selected)),
        "consolidation": phase1_body.get("consolidation") if phase1_body else None,
        "tasks": tasks_out,
    }


def commit_cognition_sleep_batch(
    service: Any,
    job: Mapping[str, Any],
    result_map: Mapping[str, str],
) -> dict[str, Any]:
    """Commit agent-curated `cognition_baselines` batch inside `POST /v1/memory/sleep/commit`."""
    cand_by_tid: Mapping[str, CognitionCompileCandidate] = job["cand_by_tid"]
    explicit_known = str(job.get("as_of_clean") or "").strip() or None
    wm_now = explicit_known or str(job.get("now_iso") or "").strip() or utc_now_iso()
    cog_store, ep_store, meta_store = service.get_cognition_store(), service.get_epistemic_store(), service.get_metabolism_store()
    promoted, staged, suppressed, unknown_cnt, omitted = 0, 0, 0, 0, 0
    baseline_ids: list[str] = []
    processed_arriving: set[str] = set()

    with service._state_lock:
        live_store = service.runtime.store
        for tid, cand in cand_by_tid.items():
            if tid not in result_map:
                omitted += 1
                continue
            processed_arriving.update(cand.arriving_sb_ids)
            prop = parse_cognition_compile_response(result_map[tid], cand)
            res = evaluate_and_commit_proposal(
                cand=cand, proposal=prop, store=live_store, cognition_store=cog_store,
                known_at=explicit_known, model_trace={"provider": "sleep_agent"}, epistemic_store=ep_store, metabolism_store=meta_store,
            )
            if res.get("promoted"):
                promoted += 1
                baseline_ids.append(str(res["baseline_id"]))
            elif res.get("outcome") == "STAGED_DRAFT":
                staged += 1
            elif res.get("outcome") == "SUPPRESSED_BY_REJECTION":
                suppressed += 1
            else:
                unknown_cnt += 1
        if not job.get("is_filtered") and not job.get("as_of_clean"):
            if job.get("all_exhausted") and omitted == 0:
                cog_store.set_cognition_watermark_sb_ids(job.get("active_ids") or (), now=wm_now)
            elif processed_arriving:
                prev_wm = cog_store.get_cognition_watermark_sb_ids()
                cog_store.set_cognition_watermark_sb_ids(
                    sorted(prev_wm | processed_arriving), now=wm_now
                )

    return {
        "ok": True,
        "stage": "cognition_baselines",
        "promoted_baselines": promoted,
        "staged_drafts": staged,
        "suppressed_by_rejection": suppressed,
        "unknown_or_no_change": unknown_cnt,
        "omitted_tasks": omitted,
        "baseline_ids": baseline_ids,
        "next_action": "call_sleep_prepare",
    }


__all__ = [
    "CognitionCompileCandidate",
    "ParsedCognitionProposal",
    "SupportAuthorityStats",
    "build_cognition_compile_prompt",
    "build_deterministic_cognition_proposal",
    "commit_cognition_sleep_batch",
    "compute_qualifying_support_identity",
    "count_independent_support_units",
    "discover_cognition_candidates",
    "evaluate_and_commit_proposal",
    "maybe_build_cognition_prepare_packet",
    "parse_cognition_compile_response",
    "run_sleep_cognition_compilation",
]
