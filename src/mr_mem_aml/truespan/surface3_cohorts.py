"""Label-Free Geometric Surface-3 Recurring Event Cohort Discovery & Surface-1 Orthogonality (v4.3).

Strictly read-only over `TrueSpanStore` (never reads `StoredSB.facets`, zero LLM calls).
Discovers recurring independent cross-session event cohorts while enforcing Surface-1 vs Surface-3
orthogonality so unlinked engineering progression chains stay attributed to Surface-1 Project Trees.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict, deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from .engine import TrueSpanStore, tokenize_mixed
from .tree_anchors import (
    _CJK_EDGE_GLUE_CHARS,
    _CJK_RUN_RE,
    _EVENT_CLASS_LABEL_HINT,
    _GENERIC_ACTION_SEED_TOKENS,
    _NON_DEV_RECURRING_CLASSES,
    _build_corpus_anchor_index,
    _encode_active_blocks_centered,
    _merge_overlapping_cjk_phrases,
    extract_event_frame,
)

if TYPE_CHECKING:
    from .project_tree import ProjectTreeForest


@dataclass(frozen=True)
class Surface3DiscoveryConfig:
    """Configuration for label-free geometric Surface-3 recurring independent event cohort discovery."""

    min_centered_cos: float = 0.52
    min_distinct_sessions: int = 3
    max_cohort_size: int = 28
    max_cohort_share: float = 0.08
    min_intra_mean_cos: float = 0.26
    min_pair_cos_floor: float = 0.20
    enable_anchor_frame_expansion: bool = True
    max_causal_hops: int = 3
    reject_project_progression: bool = True
    center_corpus_mean: bool = True


@dataclass(frozen=True)
class UnlabeledSurface3Cohort:
    """A label-free geometric Surface-3 recurring independent event cohort."""

    cohort_id: str
    signature: str
    all_labels: tuple[str, ...]
    event_class: str
    member_sb_ids: tuple[str, ...]
    member_bis: tuple[int, ...]
    session_ids: tuple[str, ...]
    mean_centroid_cos: float
    mean_pairwise_cos: float
    discovery_source: str
    vec: np.ndarray | None = field(default=None, repr=False)

    def to_readout_group(
        self,
        encode_fn: Callable[[list[str]], np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Convert to exact dict schema consumed by `TrueSpanReadout.surface3_groups`."""
        desc = " ".join(self.all_labels) if self.all_labels else self.signature
        vec = self.vec
        if vec is None and encode_fn is not None:
            vec = encode_fn([desc])[0].astype(np.float32)
        return {
            "label": self.signature,
            "all_labels": list(self.all_labels),
            "desc": desc,
            "member_bis": list(self.member_bis),
            "vec": vec,
            "unlabeled_cohort_id": self.cohort_id,
            "event_class": self.event_class,
            "discovery_source": self.discovery_source,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "cohort_id": self.cohort_id,
            "signature": self.signature,
            "all_labels": list(self.all_labels),
            "event_class": self.event_class,
            "member_count": len(self.member_sb_ids),
            "member_sb_ids": list(self.member_sb_ids),
            "session_count": len(self.session_ids),
            "mean_centroid_cos": round(self.mean_centroid_cos, 4),
            "mean_pairwise_cos": round(self.mean_pairwise_cos, 4),
            "discovery_source": self.discovery_source,
        }


@dataclass(frozen=True)
class Surface3DiscoveryResult:
    """Result bundle for label-free geometric Surface-3 cohort discovery."""

    cohorts: tuple[UnlabeledSurface3Cohort, ...]
    rejected_causal_candidates: int
    rejected_project_progression: int
    rejected_session_diversity: int
    rejected_verb_inconsistency: int

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "cohort_count": len(self.cohorts),
            "total_covered_sbs": len({gid for c in self.cohorts for gid in c.member_sb_ids}),
            "rejected_causal_candidates": self.rejected_causal_candidates,
            "rejected_project_progression": self.rejected_project_progression,
            "rejected_session_diversity": self.rejected_session_diversity,
            "rejected_verb_inconsistency": self.rejected_verb_inconsistency,
            "cohorts": [c.to_dict() for c in self.cohorts],
        }


# ---------------------------------------------------------------------------
# Surface-1 vs Surface-3 Boundary Orthogonality Classifier
# ---------------------------------------------------------------------------


def _build_causal_reachability(
    store: TrueSpanStore,
    active_ids: set[str],
    max_hops: int,
) -> dict[str, set[str]]:
    """Build symmetric reachability map over `after` and `updates` edges up to `max_hops`.

    Any pair `(u, v)` with `v in reach[u]` has a causal/evolutionary relationship and MUST NOT
    co-exist in a Surface-3 independent recurring event cohort.
    """
    fwd: dict[str, set[str]] = defaultdict(set)
    bwd: dict[str, set[str]] = defaultdict(set)
    for gid in active_ids:
        b = store.block_by_id[gid]
        for prev in b.after + b.updates:
            if prev in active_ids and prev != gid:
                fwd[prev].add(gid)
                bwd[gid].add(prev)
        for nxt in b.continued_by + b.updated_by:
            if nxt in active_ids and nxt != gid:
                fwd[gid].add(nxt)
                bwd[nxt].add(gid)

    reach: dict[str, set[str]] = defaultdict(set)
    for start in active_ids:
        q: deque[tuple[str, int]] = deque([(start, 0)])
        seen = {start}
        while q:
            cur, d = q.popleft()
            if d >= max_hops:
                continue
            for nb in fwd.get(cur, ()):
                if nb not in seen:
                    seen.add(nb)
                    reach[start].add(nb)
                    reach[nb].add(start)
                    q.append((nb, d + 1))
        for nb in bwd.get(start, ()):
            reach[start].add(nb)
            reach[nb].add(start)
    return reach


def classify_domain_surface_orthogonality(
    store: TrueSpanStore,
    sb_ids: Sequence[str],
    *,
    project_forest: ProjectTreeForest | None = None,
    max_causal_hops: int = 3,
    precomputed_reach: Mapping[str, set[str]] | None = None,
) -> dict[str, Any]:
    """Classify whether a same-domain set of active SBs belongs to `surface1_project_tree`
    (causal evolution or upstream/downstream module-division progression) vs
    `surface3_recurring_cohort` (independent recurring events across >= 3 sessions).
    """
    active_ids = {b.global_id for b in store.blocks if b.lifecycle == "active"}
    valid_ids = [gid for gid in sb_ids if gid in active_ids]
    if len(valid_ids) < 2:
        return {
            "surface": "insufficient",
            "reason": "fewer_than_2_active_sbs",
            "has_causal_edges": False,
            "causal_pairs": 0,
            "distinct_sessions": len({store.block_by_id[g].session_id for g in valid_ids}),
            "dominant_event_class": "",
            "dev_stage_spread": 0,
            "unique_module_ratio": 0.0,
        }

    reach = (
        precomputed_reach
        if precomputed_reach is not None
        else _build_causal_reachability(store, active_ids, max_causal_hops)
    )
    causal_pairs = 0
    for i, u in enumerate(valid_ids):
        for v in valid_ids[i + 1 :]:
            if v in reach.get(u, ()):
                causal_pairs += 1

    sessions = {
        store.block_by_id[g].session_id for g in valid_ids if store.block_by_id[g].session_id
    }
    frames = [extract_event_frame(store.block_by_id[g].text) for g in valid_ids]

    non_dev_counts: Counter[str] = Counter()
    dev_hits = 0
    all_stages: set[str] = set()
    staged_blocks = 0
    mod_doc_freq: Counter[str] = Counter()
    blocks_with_mods = 0

    for fr in frames:
        vcs = set(fr["verb_classes"])
        for c in vcs & _NON_DEV_RECURRING_CLASSES:
            non_dev_counts[c] += 1
        if "dev_progression" in vcs:
            dev_hits += 1
        if fr["dev_stages"]:
            staged_blocks += 1
            all_stages.update(fr["dev_stages"])
        if fr["module_ids"]:
            blocks_with_mods += 1
            for m_id in set(fr["module_ids"]):
                mod_doc_freq[m_id] += 1

    n = len(valid_ids)
    unique_mods = sum(1 for _, cnt in mod_doc_freq.items() if cnt == 1)
    total_mods = max(len(mod_doc_freq), 1)
    unique_mod_ratio = unique_mods / total_mods if mod_doc_freq else 0.0

    best_non_dev_cls, best_non_dev_cnt = (
        non_dev_counts.most_common(1)[0] if non_dev_counts else ("", 0)
    )
    non_dev_consistency = best_non_dev_cnt / n
    dev_ratio = dev_hits / n
    stage_ratio = staged_blocks / n

    same_tree_ratio = 0.0
    distinct_sublines_in_tree = 0
    if project_forest is not None:
        tree_votes: Counter[str] = Counter()
        for gid in valid_ids:
            for tid in project_forest.sb_to_tree_ids.get(gid, ()):
                tree_votes[tid] += 1
        if tree_votes:
            top_tid, top_tcnt = tree_votes.most_common(1)[0]
            same_tree_ratio = top_tcnt / n
            sl_hits: set[str] = set()
            for sl_id, sl in project_forest.sublines.items():
                if top_tid in project_forest.subline_to_tree_ids.get(sl_id, ()):
                    if any(g in sl.active_sb_ids for g in valid_ids):
                        sl_hits.add(sl_id)
            distinct_sublines_in_tree = len(sl_hits)

    if causal_pairs > 0:
        return {
            "surface": "surface1_project_tree",
            "reason": "explicit_causal_after_or_updates_edges",
            "has_causal_edges": True,
            "causal_pairs": causal_pairs,
            "distinct_sessions": len(sessions),
            "dominant_event_class": best_non_dev_cls or ("dev_progression" if dev_hits else ""),
            "dev_stage_spread": len(all_stages),
            "unique_module_ratio": round(unique_mod_ratio, 4),
        }

    # Unlinked engineering/research progression: upstream/downstream module division or lifecycle
    # stages without a pure non-engineering recurring event frame (correction/routine/social/shutdown).
    pure_non_eng_cls = best_non_dev_cls in {
        "correction_audit",
        "routine_log",
        "social_interaction",
        "shutdown_cancel",
    }
    is_module_division_progression = (
        dev_ratio >= 0.50
        and not (pure_non_eng_cls and non_dev_consistency >= 0.65)
        and (
            (len(all_stages) >= 2 and stage_ratio >= 0.50 and (non_dev_consistency < 0.65 or dev_ratio >= 0.70))
            or (blocks_with_mods >= max(2, int(0.50 * n)) and unique_mod_ratio >= 0.50 and dev_ratio >= 0.65)
            or (same_tree_ratio >= 0.65 and distinct_sublines_in_tree >= 2 and non_dev_consistency < 0.65)
        )
    )
    if is_module_division_progression:
        return {
            "surface": "surface1_project_tree",
            "reason": "unlinked_upstream_downstream_module_progression",
            "has_causal_edges": False,
            "causal_pairs": 0,
            "distinct_sessions": len(sessions),
            "dominant_event_class": "dev_progression",
            "dev_stage_spread": len(all_stages),
            "unique_module_ratio": round(unique_mod_ratio, 4),
        }

    if len(sessions) < 3:
        return {
            "surface": "insufficient",
            "reason": "fewer_than_3_distinct_sessions",
            "has_causal_edges": False,
            "causal_pairs": 0,
            "distinct_sessions": len(sessions),
            "dominant_event_class": best_non_dev_cls,
            "dev_stage_spread": len(all_stages),
            "unique_module_ratio": round(unique_mod_ratio, 4),
        }

    return {
        "surface": "surface3_recurring_cohort",
        "reason": "independent_cross_session_recurring_events",
        "has_causal_edges": False,
        "causal_pairs": 0,
        "distinct_sessions": len(sessions),
        "dominant_event_class": best_non_dev_cls or "recurring_episode",
        "dev_stage_spread": len(all_stages),
        "unique_module_ratio": round(unique_mod_ratio, 4),
    }


# ---------------------------------------------------------------------------
# Public API: Label-Free Geometric Surface-3 Recurring Event Cohort Discovery
# ---------------------------------------------------------------------------


def _build_safe_readout_labels(
    sig_terms: Sequence[str],
    event_cls: str,
    anchor_hint: str | None = None,
) -> tuple[str, tuple[str, ...]]:
    """Build deterministic signature & high-precision `all_labels` for `TrueSpanReadout`."""
    clean_terms = list(dict.fromkeys(t for t in sig_terms if t))
    if not clean_terms:
        clean_terms = [event_cls]
    signature = " ".join(clean_terms[:3])

    def _toks(s: str) -> set[str]:
        return {t for t in tokenize_mixed(s) if len(t) >= 2 and not t.startswith("~")}

    def _is_balanced_label(parts: Sequence[str]) -> bool:
        uniq_parts = [p for p in dict.fromkeys(parts) if p]
        if len(uniq_parts) < 2:
            return False
        full_t = _toks(" ".join(uniq_parts))
        if len(full_t) < 3:
            return False
        max_part_t = max((len(_toks(p)) for p in uniq_parts), default=0)
        return (max_part_t / len(full_t)) <= 0.50 + 1e-9

    cands: list[str] = []
    if _is_balanced_label(clean_terms[:3]):
        cands.append(signature)

    cls_hint = _EVENT_CLASS_LABEL_HINT.get(event_cls, "")
    hint_clean = (
        anchor_hint
        if (
            anchor_hint
            and len(_toks(anchor_hint)) >= 1
            and not (
                _CJK_RUN_RE.fullmatch(anchor_hint)
                and (
                    anchor_hint[0] in _CJK_EDGE_GLUE_CHARS
                    or anchor_hint[-1] in _CJK_EDGE_GLUE_CHARS
                )
            )
        )
        else ""
    )
    lead = hint_clean or clean_terms[0]
    if lead:
        sec = next((t for t in clean_terms if t != lead and t != cls_hint), "")
        if cls_hint and cls_hint not in lead:
            if sec and _is_balanced_label([lead, sec, cls_hint]):
                cands.append(f"{lead} {sec} {cls_hint}")
            elif _is_balanced_label([lead, cls_hint]):
                cands.append(f"{lead} {cls_hint}")
        elif sec and _is_balanced_label([lead, sec]):
            cands.append(f"{lead} {sec}")

    if not cands:
        padded = f"{signature} {cls_hint}".strip() if (cls_hint and cls_hint not in signature) else signature
        cands.append(padded)

    return signature, tuple(dict.fromkeys(cands[:2]))


def discover_unlabeled_surface3_cohorts(
    store: TrueSpanStore,
    encode_fn: Callable[[list[str]], np.ndarray],
    *,
    config: Surface3DiscoveryConfig | None = None,
    project_forest: ProjectTreeForest | None = None,
    existing_surface3_groups: Sequence[Mapping[str, Any]] | None = None,
    precomputed_sb_vecs: Mapping[str, np.ndarray] | np.ndarray | None = None,
    corpus_mean_vec: np.ndarray | None = None,
) -> Surface3DiscoveryResult:
    """Discover label-free geometric Surface-3 recurring independent event cohorts strictly read-only
    over `TrueSpanStore` (never reads `StoredSB.facets`).
    """
    cfg = config or Surface3DiscoveryConfig()
    active_blocks = [b for b in store.blocks if b.lifecycle == "active"]
    n_active = len(active_blocks)
    if n_active < cfg.min_distinct_sessions:
        return Surface3DiscoveryResult((), 0, 0, 0, 0)

    active_ids = {b.global_id for b in active_blocks}
    store_id_to_bi = {b.global_id: idx for idx, b in enumerate(store.blocks)}

    raw_vecs, sb_zero_cen = _encode_active_blocks_centered(
        store,
        active_blocks,
        encode_fn,
        precomputed_sb_vecs=precomputed_sb_vecs,
        corpus_mean_vec=None,
        center_corpus_mean=cfg.center_corpus_mean,
    )
    if corpus_mean_vec is not None and cfg.center_corpus_mean and n_active >= 4:
        _, centered_vecs = _encode_active_blocks_centered(
            store,
            active_blocks,
            encode_fn,
            precomputed_sb_vecs=raw_vecs,
            corpus_mean_vec=corpus_mean_vec,
            center_corpus_mean=True,
        )
    else:
        centered_vecs = sb_zero_cen

    doc_anchor_weights, token_idf, token_df, token_R = _build_corpus_anchor_index(
        active_blocks, sb_zero_cen
    )

    cand_indices = list(range(n_active))
    if len(cand_indices) < cfg.min_distinct_sessions:
        return Surface3DiscoveryResult((), 0, 0, 0, 0)

    term_vecs = centered_vecs[cand_indices]
    cos_mat = np.clip(term_vecs @ term_vecs.T, -1.0, 1.0)
    np.fill_diagonal(cos_mat, -2.0)

    reach = _build_causal_reachability(store, active_ids, cfg.max_causal_hops)
    frames = [extract_event_frame(active_blocks[i].text) for i in cand_indices]
    terminal_indices = cand_indices

    max_size = min(
        cfg.max_cohort_size,
        max(12, int(cfg.max_cohort_share * n_active)) if n_active >= 50 else cfg.max_cohort_size,
    )

    rejected_causal = 0
    rejected_proj_prog = 0
    rejected_sessions = 0
    rejected_verbs = 0

    def _verb_compatible(ti: int, tj: int) -> tuple[bool, str]:
        ci = set(frames[ti]["verb_classes"])
        cj = set(frames[tj]["verb_classes"])
        shared_non_dev = (ci & cj) & _NON_DEV_RECURRING_CLASSES
        if shared_non_dev:
            best = max(
                shared_non_dev,
                key=lambda c: (
                    frames[ti]["class_hits"].get(c, 0) + frames[tj]["class_hits"].get(c, 0),
                    c,
                ),
            )
            return True, best
        return False, ""

    def _causal_free_subset(
        ranked_members: Sequence[int],
        target_cls: str,
    ) -> list[int]:
        picked: list[int] = []
        picked_gids: set[str] = set()
        for t_idx in ranked_members:
            if len(picked) >= max_size:
                break
            gid = active_blocks[terminal_indices[t_idx]].global_id
            if any(pg in reach.get(gid, ()) for pg in picked_gids):
                nonlocal rejected_causal
                rejected_causal += 1
                continue
            vcs = set(frames[t_idx]["verb_classes"])
            if target_cls != "recurring_episode" and target_cls not in vcs:
                if "dev_progression" in vcs and not (vcs & _NON_DEV_RECURRING_CLASSES):
                    continue
            picked.append(t_idx)
            picked_gids.add(gid)
        return picked

    def _validate_and_finalize_candidate(
        cand_t_idxs: Sequence[int],
        event_cls: str,
        source_tag: str,
        anchor_hint: str | None = None,
    ) -> UnlabeledSurface3Cohort | None:
        nonlocal rejected_causal, rejected_proj_prog, rejected_sessions, rejected_verbs

        if len(cand_t_idxs) < cfg.min_distinct_sessions:
            rejected_sessions += 1
            return None

        cur = list(dict.fromkeys(cand_t_idxs))
        for _ in range(3):
            if len(cur) < cfg.min_distinct_sessions:
                break
            cen = np.mean(term_vecs[cur], axis=0)
            cen /= max(float(np.linalg.norm(cen)), 1e-8)
            to_cen = {t: float(np.dot(term_vecs[t], cen)) for t in cur}
            kept = [t for t in cur if to_cen[t] >= cfg.min_centered_cos]
            if len(kept) == len(cur):
                break
            cur = kept

        if len(cur) < cfg.min_distinct_sessions:
            rejected_sessions += 1
            return None

        cen = np.mean(term_vecs[cur], axis=0)
        cen /= max(float(np.linalg.norm(cen)), 1e-8)
        cur.sort(key=lambda t: (-float(np.dot(term_vecs[t], cen)), terminal_indices[t]))
        cur = _causal_free_subset(cur, event_cls)
        if len(cur) < cfg.min_distinct_sessions:
            rejected_sessions += 1
            return None

        cen = np.mean(term_vecs[cur], axis=0)
        cen /= max(float(np.linalg.norm(cen)), 1e-8)
        mem_cen_cos = [float(np.dot(term_vecs[t], cen)) for t in cur]
        if min(mem_cen_cos) < cfg.min_centered_cos:
            cur = [t for t, c in zip(cur, mem_cen_cos, strict=True) if c >= cfg.min_centered_cos]
            if len(cur) < cfg.min_distinct_sessions:
                rejected_sessions += 1
                return None
            cen = np.mean(term_vecs[cur], axis=0)
            cen /= max(float(np.linalg.norm(cen)), 1e-8)
            mem_cen_cos = [float(np.dot(term_vecs[t], cen)) for t in cur]

        sessions = tuple(
            dict.fromkeys(
                active_blocks[terminal_indices[t]].session_id
                for t in cur
                if active_blocks[terminal_indices[t]].session_id
            )
        )
        if len(sessions) < cfg.min_distinct_sessions:
            rejected_sessions += 1
            return None

        sub = cos_mat[np.ix_(cur, cur)]
        tri = sub[np.triu_indices(len(cur), k=1)]
        mean_pw = float(np.mean(tri)) if len(tri) else 1.0
        target_cen = min(0.95, cfg.min_centered_cos + 0.07)
        sphere_floor = (len(cur) * (target_cen**2) - 1.0) / max(len(cur) - 1, 1)
        req_pw = max(cfg.min_intra_mean_cos, sphere_floor)
        if mean_pw < req_pw:
            return None

        if event_cls != "recurring_episode":
            cls_match = sum(1 for t in cur if event_cls in frames[t]["verb_classes"])
            if cls_match / len(cur) < 0.60:
                rejected_verbs += 1
                return None

        member_gids = [active_blocks[terminal_indices[t]].global_id for t in cur]
        if cfg.reject_project_progression:
            ortho = classify_domain_surface_orthogonality(
                store,
                member_gids,
                project_forest=project_forest,
                max_causal_hops=cfg.max_causal_hops,
                precomputed_reach=reach,
            )
            if ortho["surface"] != "surface3_recurring_cohort":
                if ortho["reason"] == "unlinked_upstream_downstream_module_progression":
                    rejected_proj_prog += 1
                elif ortho["has_causal_edges"]:
                    rejected_causal += 1
                return None

        agg_w: dict[str, float] = defaultdict(float)
        tok_cov: Counter[str] = Counter()
        for t in cur:
            wmap = doc_anchor_weights[terminal_indices[t]]
            for tok, w in wmap.items():
                agg_w[tok] += w
                tok_cov[tok] += 1
        ranked_toks = sorted(
            [
                (tok, w * (1.0 + 0.7 * tok_cov[tok]))
                for tok, w in agg_w.items()
                if tok_cov[tok] >= 2 or tok == anchor_hint
            ],
            key=lambda kv: (-kv[1], kv[0]),
        )
        sample_texts = [active_blocks[terminal_indices[t]].text for t in cur]
        sig_terms = _merge_overlapping_cjk_phrases(ranked_toks, sample_texts, max_terms=3)
        if anchor_hint and not any(
            anchor_hint in term or term in anchor_hint for term in sig_terms
        ):
            sig_terms = [anchor_hint] + sig_terms[:2]
        signature, all_labels = _build_safe_readout_labels(
            sig_terms, event_cls, anchor_hint=anchor_hint
        )

        ordered_pairs = sorted(
            zip(member_gids, [store_id_to_bi[g] for g in member_gids], strict=True),
            key=lambda x: x[1],
        )
        ordered_gids = tuple(g for g, _ in ordered_pairs)
        ordered_bis = tuple(bi for _, bi in ordered_pairs)

        return UnlabeledSurface3Cohort(
            cohort_id="",
            signature=signature,
            all_labels=all_labels,
            event_class=event_cls,
            member_sb_ids=ordered_gids,
            member_bis=ordered_bis,
            session_ids=sessions,
            mean_centroid_cos=float(np.mean(mem_cen_cos)),
            mean_pairwise_cos=mean_pw,
            discovery_source=source_tag,
            vec=None,
        )

    raw_cohorts: list[UnlabeledSurface3Cohort] = []
    n_term = len(terminal_indices)

    # Path A: Direct Pure-Vector Compact Cohort Discovery (`centered_matter_cos >= 0.52`)
    adj_ge: dict[int, list[tuple[float, int, str]]] = defaultdict(list)
    for i in range(n_term):
        gi = active_blocks[terminal_indices[i]].global_id
        si = active_blocks[terminal_indices[i]].session_id
        js = np.where(cos_mat[i] >= cfg.min_centered_cos)[0]
        for j in js.tolist():
            if j <= i:
                continue
            gj = active_blocks[terminal_indices[j]].global_id
            sj = active_blocks[terminal_indices[j]].session_id
            if gj in reach.get(gi, ()):
                rejected_causal += 1
                continue
            if si and sj and si == sj:
                continue
            ok_v, v_cls = _verb_compatible(i, j)
            if not ok_v:
                rejected_verbs += 1
                continue
            cij = float(cos_mat[i, j])
            adj_ge[i].append((cij, j, v_cls))
            adj_ge[j].append((cij, i, v_cls))

    seed_order = sorted(
        [i for i, nbrs in adj_ge.items() if len(nbrs) >= 2],
        key=lambda i: (-len(adj_ge[i]), -sum(x[0] for x in adj_ge[i]), i),
    )
    used_in_path_a: set[int] = set()

    for seed in seed_order:
        if seed in used_in_path_a:
            continue
        by_cls: dict[str, list[tuple[float, int]]] = defaultdict(list)
        for cij, nb, v_cls in adj_ge[seed]:
            by_cls[v_cls].append((cij, nb))
        best_cls, cls_nbrs = max(
            by_cls.items(),
            key=lambda kv: (len(kv[1]), sum(x[0] for x in kv[1]), kv[0]),
        )
        cls_nbrs.sort(reverse=True)

        core = [seed]
        for _, nb in cls_nbrs:
            if len(core) >= max_size:
                break
            nb_gid = active_blocks[terminal_indices[nb]].global_id
            if any(
                active_blocks[terminal_indices[c]].global_id in reach.get(nb_gid, ()) for c in core
            ):
                continue
            if min(float(cos_mat[nb, c]) for c in core) >= cfg.min_pair_cos_floor:
                core.append(nb)

        if len(core) < cfg.min_distinct_sessions:
            continue

        core_cen = np.mean(term_vecs[core], axis=0)
        core_cen /= max(float(np.linalg.norm(core_cen)), 1e-8)
        sims_to_cen = term_vecs @ core_cen
        expanded = list(core)
        exp_set = set(expanded)
        cand_extra = np.where(sims_to_cen >= cfg.min_centered_cos)[0]
        extra_ranked = sorted(
            [int(x) for x in cand_extra if int(x) not in exp_set],
            key=lambda x: (-float(sims_to_cen[x]), x),
        )
        for x in extra_ranked:
            if len(expanded) >= max_size:
                break
            if best_cls not in frames[x]["verb_classes"]:
                continue
            if float(np.min(cos_mat[x, core])) < cfg.min_pair_cos_floor:
                continue
            expanded.append(x)

        coh = _validate_and_finalize_candidate(expanded, best_cls, "direct_geometric")
        if coh is not None:
            raw_cohorts.append(coh)
            gid_to_t = {active_blocks[terminal_indices[t]].global_id: t for t in expanded}
            for gid in coh.member_sb_ids:
                if gid in gid_to_t:
                    used_in_path_a.add(gid_to_t[gid])

    # Path B: Zero-Label `(High-IDF Spatial Anchor, Event-Action Frame)` Medoid-Centroid Cohorts
    if cfg.enable_anchor_frame_expansion:
        bucket_members: dict[tuple[str, str], list[int]] = defaultdict(list)
        max_seed_df = max(12, int(0.08 * n_active)) if n_active >= 50 else n_active
        for t_idx in range(n_term):
            act_i = terminal_indices[t_idx]
            vcs = set(frames[t_idx]["verb_classes"]) & _NON_DEV_RECURRING_CLASSES
            if not vcs:
                continue
            for tok, w in doc_anchor_weights[act_i].items():
                if w < 1.8 or tok in _GENERIC_ACTION_SEED_TOKENS:
                    continue
                if _CJK_RUN_RE.fullmatch(tok) and (
                    tok[0] in _CJK_EDGE_GLUE_CHARS or tok[-1] in _CJK_EDGE_GLUE_CHARS
                ):
                    continue
                if n_active >= 20 and token_df.get(tok, 0) < cfg.min_distinct_sessions:
                    continue
                if n_active >= 50 and token_df.get(tok, 0) > max_seed_df:
                    continue
                if n_active >= 20 and token_R.get(tok, 0.0) < 0.28:
                    continue
                for vc in vcs:
                    bucket_members[(tok, vc)].append(t_idx)

        scored_buckets: list[tuple[float, str, str, list[int]]] = []
        for (tok, vc), members in bucket_members.items():
            uniq = list(dict.fromkeys(members))
            if len(uniq) < cfg.min_distinct_sessions:
                continue
            sess_cnt = len({active_blocks[terminal_indices[t]].session_id for t in uniq})
            if sess_cnt < cfg.min_distinct_sessions:
                continue
            len_bonus = 1.35 if len(tok) >= 4 else (1.15 if len(tok) == 3 else 1.0)
            sc = token_idf.get(tok, 1.0) * token_R.get(tok, 0.5) * math.log1p(sess_cnt) * len_bonus
            scored_buckets.append((sc, tok, vc, uniq))

        scored_buckets.sort(key=lambda x: (-x[0], x[1], x[2]))
        for _, tok, vc, members in scored_buckets:
            sub_cos = cos_mat[np.ix_(members, members)]
            if len(members) >= 4:
                medoid_pos = int(np.argmax(np.sum(np.maximum(sub_cos, 0.0), axis=1)))
                med_sims = sub_cos[medoid_pos].copy()
                med_sims[medoid_pos] = 1.0
                top_local = [
                    members[p]
                    for p in np.argsort(-med_sims)[: min(len(members), 12)]
                    if med_sims[p] >= cfg.min_pair_cos_floor
                ]
            else:
                top_local = list(members)
            if len(top_local) < cfg.min_distinct_sessions:
                top_local = list(members)

            cen = np.mean(term_vecs[top_local], axis=0)
            cen /= max(float(np.linalg.norm(cen)), 1e-8)
            in_bucket = [
                t for t in members if float(np.dot(term_vecs[t], cen)) >= cfg.min_centered_cos
            ]
            if len(in_bucket) < cfg.min_distinct_sessions:
                continue

            core_cen = np.mean(term_vecs[in_bucket], axis=0)
            core_cen /= max(float(np.linalg.norm(core_cen)), 1e-8)
            all_sims = term_vecs @ core_cen
            in_set = set(in_bucket)
            extras = [
                int(x)
                for x in np.where(all_sims >= cfg.min_centered_cos + 0.03)[0].tolist()
                if int(x) not in in_set and vc in frames[int(x)]["verb_classes"]
            ]
            cand_all = in_bucket + extras
            coh = _validate_and_finalize_candidate(
                cand_all, vc, "anchor_frame_centroid", anchor_hint=tok
            )
            if coh is not None:
                raw_cohorts.append(coh)

    # Consolidate cohesive sibling cohorts of the same event class
    gid_to_tidx = {active_blocks[terminal_indices[t]].global_id: t for t in range(n_term)}
    raw_cohorts.sort(
        key=lambda c: (
            len(c.session_ids),
            len(c.member_sb_ids),
            1 if c.discovery_source == "direct_geometric" else 0,
            c.mean_centroid_cos,
        ),
        reverse=True,
    )

    consolidated: list[UnlabeledSurface3Cohort] = []
    consumed: set[int] = set()
    for i, base_c in enumerate(raw_cohorts):
        if i in consumed:
            continue
        base_t = [gid_to_tidx[g] for g in base_c.member_sb_ids if g in gid_to_tidx]
        if not base_t:
            continue
        base_cen = np.mean(term_vecs[base_t], axis=0)
        base_cen /= max(float(np.linalg.norm(base_cen)), 1e-8)
        merged_t = list(base_t)
        merged_set = set(merged_t)
        merged_any = False

        for j in range(i + 1, len(raw_cohorts)):
            if j in consumed:
                continue
            oth = raw_cohorts[j]
            if oth.event_class != base_c.event_class:
                continue
            oth_t = [gid_to_tidx[g] for g in oth.member_sb_ids if g in gid_to_tidx]
            if not oth_t:
                continue
            oth_cen = np.mean(term_vecs[oth_t], axis=0)
            oth_cen /= max(float(np.linalg.norm(oth_cen)), 1e-8)
            cen_sim = float(np.dot(base_cen, oth_cen))
            inter = len(merged_set & set(oth_t))
            jacc = inter / max(len(merged_set | set(oth_t)), 1)
            if cen_sim >= 0.65 or jacc >= 0.35:
                trial = list(dict.fromkeys(merged_t + oth_t))
                if len(trial) <= max_size:
                    trial_coh = _validate_and_finalize_candidate(
                        trial,
                        base_c.event_class,
                        base_c.discovery_source,
                        anchor_hint=base_c.signature.split()[0],
                    )
                    if trial_coh is not None:
                        kept_t = [
                            gid_to_tidx[g] for g in trial_coh.member_sb_ids if g in gid_to_tidx
                        ]
                        kept_set = set(kept_t)
                        ret_base = len(kept_set & merged_set) / max(len(merged_set), 1)
                        ret_oth = len(kept_set & set(oth_t)) / max(len(oth_t), 1)
                        if ret_base >= 0.75 and ret_oth >= 0.60:
                            merged_t = kept_t
                            merged_set = kept_set
                            base_cen = np.mean(term_vecs[merged_t], axis=0)
                            base_cen /= max(float(np.linalg.norm(base_cen)), 1e-8)
                            consumed.add(j)
                            merged_any = True

        if merged_any:
            rebuilt = _validate_and_finalize_candidate(
                merged_t,
                base_c.event_class,
                base_c.discovery_source,
                anchor_hint=base_c.signature.split()[0],
            )
            if rebuilt is not None:
                base_c = UnlabeledSurface3Cohort(
                    cohort_id="",
                    signature=rebuilt.signature,
                    all_labels=rebuilt.all_labels,
                    event_class=rebuilt.event_class,
                    member_sb_ids=rebuilt.member_sb_ids,
                    member_bis=rebuilt.member_bis,
                    session_ids=rebuilt.session_ids,
                    mean_centroid_cos=rebuilt.mean_centroid_cos,
                    mean_pairwise_cos=rebuilt.mean_pairwise_cos,
                    discovery_source=rebuilt.discovery_source,
                    vec=None,
                )
        consolidated.append(base_c)

    consolidated.sort(
        key=lambda c: (
            len(c.session_ids),
            len(c.member_sb_ids),
            1 if c.discovery_source == "direct_geometric" else 0,
            c.mean_centroid_cos,
        ),
        reverse=True,
    )
    deduped: list[UnlabeledSurface3Cohort] = []
    for cand in consolidated:
        if (
            n_active >= 100
            and len(cand.member_sb_ids) < 4
            and cand.discovery_source != "direct_geometric"
        ):
            continue
        cset = set(cand.member_sb_ids)
        duplicate = False
        for kept in deduped:
            kset = set(kept.member_sb_ids)
            inter = len(cset & kset)
            if inter == 0:
                continue
            jacc = inter / max(len(cset | kset), 1)
            contain = inter / max(min(len(cset), len(kset)), 1)
            same_cls = cand.event_class == kept.event_class
            if jacc >= (0.30 if same_cls else 0.45) or contain >= (0.55 if same_cls else 0.75):
                duplicate = True
                break
        if not duplicate:
            deduped.append(cand)

    descs = [" ".join(c.all_labels) for c in deduped]
    vecs = encode_fn(descs).astype(np.float32) if descs else np.zeros((0, 1), dtype=np.float32)

    final_cohorts: list[UnlabeledSurface3Cohort] = []
    for idx, c in enumerate(deduped):
        cid = f"US3_{idx + 1:02d}"
        final_cohorts.append(
            UnlabeledSurface3Cohort(
                cohort_id=cid,
                signature=c.signature,
                all_labels=c.all_labels,
                event_class=c.event_class,
                member_sb_ids=c.member_sb_ids,
                member_bis=c.member_bis,
                session_ids=c.session_ids,
                mean_centroid_cos=c.mean_centroid_cos,
                mean_pairwise_cos=c.mean_pairwise_cos,
                discovery_source=c.discovery_source,
                vec=vecs[idx],
            )
        )

    _ = existing_surface3_groups

    return Surface3DiscoveryResult(
        cohorts=tuple(final_cohorts),
        rejected_causal_candidates=rejected_causal,
        rejected_project_progression=rejected_proj_prog,
        rejected_session_diversity=rejected_sessions,
        rejected_verb_inconsistency=rejected_verbs,
    )


def merge_surface3_groups(
    existing_groups: Sequence[Mapping[str, Any]],
    unlabeled_cohorts: Sequence[UnlabeledSurface3Cohort],
    *,
    encode_fn: Callable[[list[str]], np.ndarray] | None = None,
    dedup_jaccard: float = 0.35,
    dedup_containment: float = 0.40,
    max_augment_per_group: int = 6,
    max_cohort_size: int = 28,
) -> list[dict[str, Any]]:
    """Overlay discovered label-free `UnlabeledSurface3Cohort`s onto existing `TrueSpanReadout.surface3_groups`
    without mutating existing groups or breaching volume ceilings.
    """
    merged: list[dict[str, Any]] = [
        {
            "label": g["label"],
            "all_labels": list(g.get("all_labels") or [g["label"]]),
            "desc": g.get("desc", g["label"]),
            "member_bis": list(g["member_bis"]),
            "vec": g.get("vec"),
        }
        for g in existing_groups
    ]
    n_existing = len(merged)
    augmented_counts = [0] * n_existing

    for coh in unlabeled_cohorts:
        c_bis = set(coh.member_bis)
        if len(c_bis) < 3:
            continue

        best_idx = -1
        best_jacc = 0.0
        best_contain = 0.0
        for gi, g in enumerate(merged):
            g_bis = set(g["member_bis"])
            inter = len(c_bis & g_bis)
            if inter == 0:
                continue
            jacc = inter / max(len(c_bis | g_bis), 1)
            contain = inter / max(min(len(c_bis), len(g_bis)), 1)
            score = max(jacc, contain)
            if score > max(best_jacc, best_contain) or (
                score == max(best_jacc, best_contain) and jacc > best_jacc
            ):
                best_jacc = jacc
                best_contain = contain
                best_idx = gi

        if best_idx >= 0 and (best_jacc >= dedup_jaccard or best_contain >= dedup_containment):
            g = merged[best_idx]
            cur_bis = set(g["member_bis"])
            extra = sorted(c_bis - cur_bis)
            room = max(0, max_cohort_size - len(cur_bis))
            if best_idx < n_existing:
                room = min(room, max(0, max_augment_per_group - augmented_counts[best_idx]))
            if extra and room > 0:
                to_add = extra[:room]
                g["member_bis"] = sorted(cur_bis | set(to_add))
                if best_idx < n_existing:
                    augmented_counts[best_idx] += len(to_add)
        else:
            merged.append(coh.to_readout_group(encode_fn=encode_fn))
    return merged


__all__ = [
    "Surface3DiscoveryConfig",
    "Surface3DiscoveryResult",
    "UnlabeledSurface3Cohort",
    "classify_domain_surface_orthogonality",
    "discover_unlabeled_surface3_cohorts",
    "merge_surface3_groups",
]
