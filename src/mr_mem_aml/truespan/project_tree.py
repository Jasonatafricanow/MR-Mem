"""Surface-1 Emergent & Engineering Nested Project Trees (v4.3 / ProjectTree v2).

Strictly read-only over `TrueSpanStore` (zero mutation of `store.blocks` / `store.spans`, zero LLM
calls in default mode, optional single-call slow-path tree overview hook).

Supports dual profiles:
- `companion` (default): 100% backward-compatible emergent clustering (`max_tree_share=0.20`).
- `work` (`ProjectTreeConfig.for_work_profile()`): 3-level engineering tree (Depth-1 Repo Root
  exempt from the 20% cap -> Depth-2 Module Branches with shared utility mounting -> Depth-3
  Causal SubLine leaves), four-slot cognitive separation (`contracts` / `scars` / `frontier` /
  `folded_spine`), `stable_key` addressing, and `br:t:` / `br:x` draft isolation.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from dataclasses import replace as dc_replace
from typing import Any

import numpy as np

from .bitemporal_a4r import parse_iso_utc
from .engine import StoredSB, TrueSpanStore, tokenize_mixed
from .surface3_cohorts import (
    Surface3DiscoveryConfig,
    Surface3DiscoveryResult,
    UnlabeledSurface3Cohort,
    classify_domain_surface_orthogonality,
    discover_unlabeled_surface3_cohorts,
    merge_surface3_groups,
)
from .tree_anchors import (
    SubLineNode,
    _anchor_cosine,
    _build_corpus_anchor_index,
    _compute_csls,
    _encode_active_blocks_centered,
    _fold_updates_and_extract_sublines,
    _merge_overlapping_cjk_phrases,
    _temporal_affinity,
    extract_event_frame,
)
from .tree_slots import (
    ScarRecord,
    StretchLinkOverlay,
    StretchOverlay,
    _ClusterState,
    build_work_module_children,
    compute_stable_key,
    derive_four_slots,
    infer_work_repo_and_modules,
)

# ---------------------------------------------------------------------------
# Public Configuration & Output Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProjectTreeConfig:
    """Configuration for Surface-1 bottom-up emergent & work-profile Project Tree construction."""

    min_centered_cos: float = 0.42
    max_tree_share: float = 0.20
    min_csls: float = 0.04
    csls_k: int = 10
    mutual_k: int = 10
    csls_steep_drop_abs: float = 0.22
    csls_steep_drop_ratio: float = 0.52
    min_complete_cos: float = 0.10
    min_shared_anchors: int = 1
    min_anchor_cos: float = 0.04
    max_trees_per_subline: int = 2
    secondary_mount_cos: float = 0.42
    secondary_mount_rel_ratio: float = 0.78
    temporal_decay_days: float = 45.0
    max_subline_nodes: int = 36
    branch_weak_edge_cos: float = 0.14
    max_depth: int = 3
    min_tree_sbs: int = 2
    center_corpus_mean: bool = True
    profile_mode: str = "companion"
    root_max_tree_share: float | None = None
    sub_max_share: float = 0.35

    @classmethod
    def for_work_profile(cls) -> ProjectTreeConfig:
        """Engineering 3-level tree profile: Depth-1 repo root exempt from 20% cap."""
        return cls(
            profile_mode="work",
            max_tree_share=1.0,
            root_max_tree_share=1.0,
            sub_max_share=0.35,
            min_centered_cos=0.34,
            min_csls=-0.02,
            min_complete_cos=0.05,
            min_shared_anchors=1,
            min_anchor_cos=0.02,
            max_depth=3,
            min_tree_sbs=2,
        )


@dataclass(frozen=True)
class ProjectNode:
    """Emergent/engineering Surface-1 Project Tree node (`ProjectNode -> [ChildNodes] -> SubLines`)."""

    tree_id: str
    depth: int
    root_signature: str
    root_anchors: tuple[str, ...]
    children: tuple[ProjectNode, ...]
    subline_ids: tuple[str, ...]
    shared_subline_ids: tuple[str, ...]
    active_sb_ids: tuple[str, ...]
    active_sb_share: float
    mean_cohesion: float
    start_ts: float | None
    end_ts: float | None
    overview: str | None = None
    stretch_ids: tuple[str, ...] = ()
    bridge_link_ids: tuple[str, ...] = ()
    stable_key: str = ""
    parent_key: str = ""
    contracts: tuple[str, ...] = ()
    scars: tuple[ScarRecord, ...] = ()
    frontier: tuple[str, ...] = ()
    tentative_sb_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "tree_id": self.tree_id,
            "stable_key": self.stable_key,
            "parent_key": self.parent_key,
            "depth": self.depth,
            "root_signature": self.root_signature,
            "root_anchors": list(self.root_anchors),
            "child_count": len(self.children),
            "children": [c.to_dict() for c in self.children],
            "subline_ids": list(self.subline_ids),
            "shared_subline_ids": list(self.shared_subline_ids),
            "active_sb_count": len(self.active_sb_ids),
            "active_sb_share": round(self.active_sb_share, 4),
            "mean_cohesion": round(self.mean_cohesion, 4),
            "overview": self.overview,
            "stretch_ids": list(self.stretch_ids),
            "bridge_link_ids": list(self.bridge_link_ids),
            "contracts": list(self.contracts),
            "scars": [s.to_dict() for s in self.scars],
            "frontier": list(self.frontier),
            "tentative_sb_ids": list(self.tentative_sb_ids),
        }


@dataclass(frozen=True)
class ProjectTreeForest:
    """Complete Surface-1 forest over a read-only `TrueSpanStore`."""

    trees: tuple[ProjectNode, ...]
    sublines: dict[str, SubLineNode]
    unassigned_subline_ids: tuple[str, ...]
    subline_to_tree_ids: dict[str, tuple[str, ...]]
    sb_to_tree_ids: dict[str, tuple[str, ...]]
    total_active_sbs: int
    total_folded_heads: int
    max_tree_share: float
    shared_subline_count: int
    blocked_merges_capacity: int
    blocked_merges_csls_cliff: int
    bridge_edges_injected: int = 0
    cross_tree_analogies: tuple[dict[str, Any], ...] = ()
    profile_mode: str = "companion"

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "tree_count": len(self.trees),
            "subline_count": len(self.sublines),
            "unassigned_subline_count": len(self.unassigned_subline_ids),
            "total_active_sbs": self.total_active_sbs,
            "total_folded_heads": self.total_folded_heads,
            "max_tree_share": round(self.max_tree_share, 4),
            "shared_subline_count": self.shared_subline_count,
            "blocked_merges_capacity": self.blocked_merges_capacity,
            "blocked_merges_csls_cliff": self.blocked_merges_csls_cliff,
            "bridge_edges_injected": self.bridge_edges_injected,
            "cross_tree_analogies": list(self.cross_tree_analogies),
            "trees": [t.to_dict() for t in self.trees],
        }


# ---------------------------------------------------------------------------
# Public API: Surface-1 Emergent & Engineering Nested Project Tree Builder
# ---------------------------------------------------------------------------


def build_emergent_project_trees(
    store: TrueSpanStore,
    encode_fn: Callable[[list[str]], np.ndarray],
    *,
    config: ProjectTreeConfig | None = None,
    precomputed_sb_vecs: Mapping[str, np.ndarray] | np.ndarray | None = None,
    corpus_mean_vec: np.ndarray | None = None,
    span_timestamps: Mapping[str, str] | None = None,
    overview_fn: Callable[[ProjectNode, Mapping[str, StoredSB]], str] | None = None,
    stretches: Sequence[StretchOverlay] | None = None,
    stretch_links: Sequence[StretchLinkOverlay] | None = None,
    as_of: str | None = None,
    min_bridge_confidence: float = 0.72,
    scope_index: Mapping[str, Mapping[str, Any]] | None = None,
    open_frontier_ids: AbstractSet[str] | None = None,
) -> ProjectTreeForest:
    """Build Surface-1 nested Project Trees strictly read-only over `TrueSpanStore` (0 LLM)."""
    cfg = config or ProjectTreeConfig()
    is_work = cfg.profile_mode == "work"

    as_of_ep: float | None = None
    if as_of:
        dt_ao = parse_iso_utc(as_of)
        if dt_ao is not None:
            as_of_ep = dt_ao.timestamp()

    def _visible_at_as_of(iso_ts: str | None) -> bool:
        if as_of_ep is None or not iso_ts:
            return True
        dt = parse_iso_utc(str(iso_ts))
        return dt is None or dt.timestamp() <= as_of_ep + 1e-6

    def _block_visible_at_as_of(blk: StoredSB) -> bool:
        if as_of_ep is None:
            return True
        if blk.timestamp:
            return _visible_at_as_of(blk.timestamp)
        for sid in blk.spans:
            sp = store.span_by_id.get(sid)
            if sp is not None and sp.timestamp and not _visible_at_as_of(sp.timestamp):
                return False
        return True

    active_blocks = [
        b
        for b in store.blocks
        if b.lifecycle == "active" and not b.forgets and _block_visible_at_as_of(b)
    ]
    n_active = len(active_blocks)
    if n_active == 0:
        return ProjectTreeForest(
            trees=(),
            sublines={},
            unassigned_subline_ids=(),
            subline_to_tree_ids={},
            sb_to_tree_ids={},
            total_active_sbs=0,
            total_folded_heads=0,
            max_tree_share=0.0,
            shared_subline_count=0,
            blocked_merges_capacity=0,
            blocked_merges_csls_cliff=0,
            bridge_edges_injected=0,
            cross_tree_analogies=(),
            profile_mode=cfg.profile_mode,
        )

    active_ids_as_of = {b.global_id for b in active_blocks}
    visible_stretches: list[StretchOverlay] = []
    stretch_by_id: dict[str, StretchOverlay] = {}
    if stretches:
        for st in stretches:
            sid = st.stretch_id.strip()
            if not sid or not _visible_at_as_of(st.known_at):
                continue
            if st.member_sb_ids and not any(m in active_ids_as_of for m in st.member_sb_ids):
                continue
            visible_stretches.append(st)
            stretch_by_id[sid] = st

    visible_links: list[StretchLinkOverlay] = [
        lk for lk in (stretch_links or ()) if _visible_at_as_of(lk.derived_known_at)
    ]

    _, centered_vecs = _encode_active_blocks_centered(
        store,
        active_blocks,
        encode_fn,
        precomputed_sb_vecs=precomputed_sb_vecs,
        corpus_mean_vec=corpus_mean_vec,
        center_corpus_mean=cfg.center_corpus_mean,
    )
    doc_anchor_weights, _, _, _ = _build_corpus_anchor_index(active_blocks, centered_vecs)
    sublines, sl_vecs, sl_anchors, cross_sl_links = _fold_updates_and_extract_sublines(
        store,
        active_blocks,
        centered_vecs,
        doc_anchor_weights,
        cfg,
        span_timestamps=span_timestamps,
        include_contradicts_links=is_work,
    )

    m = len(sublines)
    total_folded_heads = sum(len(sl.head_ids) for sl in sublines)
    eff_root_share = (
        cfg.root_max_tree_share if cfg.root_max_tree_share is not None else cfg.max_tree_share
    )
    max_tree_cap = max(1, int(math.floor(eff_root_share * n_active)))

    cos_mat = np.clip(sl_vecs @ sl_vecs.T, -1.0, 1.0)
    np.fill_diagonal(cos_mat, -2.0)

    def _cluster_centroid(idxs: Sequence[int]) -> np.ndarray:
        weights = np.array(
            [math.sqrt(len(sublines[k].active_sb_ids)) for k in idxs], dtype=np.float32
        )
        v = np.sum(sl_vecs[list(idxs)] * weights[:, None], axis=0)
        return (v / max(float(np.linalg.norm(v)), 1e-8)).astype(np.float32)

    def _cluster_anchor_map(idxs: Sequence[int]) -> dict[str, float]:
        acc: dict[str, float] = defaultdict(float)
        for k in idxs:
            for tok, w in sl_anchors[k].items():
                acc[tok] += w
        return acc

    def _cluster_time_bounds(idxs: Sequence[int]) -> tuple[float | None, float | None]:
        s_vals = [sublines[k].start_ts for k in idxs if sublines[k].start_ts is not None]
        e_vals = [sublines[k].end_ts for k in idxs if sublines[k].end_ts is not None]
        return (min(s_vals), max(e_vals)) if (s_vals and e_vals) else (None, None)

    sl_id_to_idx = {sublines[i].subline_id: i for i in range(m)}
    sb_to_sl_idx = {gid: i for i, sl in enumerate(sublines) for gid in sl.active_sb_ids}

    # Work profile: deterministic Depth-1 repo bucketing before emergent fallback on unanchored SBs
    work_repo_clusters: list[_ClusterState] = []
    sl_modules_map: dict[int, tuple[str, ...]] = {}
    free_indices: list[int] = list(range(m))
    if is_work:
        sl_repo_map, sl_modules_map = infer_work_repo_and_modules(store, sublines, scope_index)
        by_repo: dict[str, list[int]] = defaultdict(list)
        for sl_i, rslug in sl_repo_map.items():
            by_repo[rslug].append(sl_i)
        claimed: set[int] = set()
        for rslug in sorted(by_repo.keys()):
            r_idxs = sorted(by_repo[rslug])
            r_sbs = {g for i in r_idxs for g in sublines[i].active_sb_ids}
            if len(r_sbs) < cfg.min_tree_sbs:
                continue
            claimed.update(r_idxs)
            mod_children = build_work_module_children(
                r_idxs, sublines, sl_modules_map, sl_vecs, sl_anchors, cfg
            )
            work_repo_clusters.append(
                _ClusterState(
                    cid=len(work_repo_clusters),
                    subline_indices=r_idxs,
                    active_sb_set=r_sbs,
                    children=mod_children,
                    merge_cohesions=[],
                    depth=3 if mod_children else 2,
                    explicit_repo_slug=rslug,
                )
            )
        free_indices = [i for i in range(m) if i not in claimed]

    # Bottom-up hierarchical agglomeration on free_indices (all sublines in companion mode)
    clusters: dict[int, _ClusterState] = {
        i: _ClusterState(
            cid=i,
            subline_indices=[i],
            active_sb_set=set(sublines[i].active_sb_ids),
            children=[],
            merge_cohesions=[],
            depth=1,
        )
        for i in free_indices
    }

    next_cid = m
    blocked_capacity = 0
    blocked_csls_cliff = 0
    recorded_cap_pairs: set[tuple[frozenset[int], frozenset[int]]] = set()
    recorded_cliff_pairs: set[tuple[frozenset[int], frozenset[int]]] = set()
    active_cids: list[int] = list(free_indices)

    if active_cids:
        cen_mat = np.stack([_cluster_centroid([i]) for i in active_cids], axis=0).astype(np.float32)
        c_cos = np.clip(cen_mat @ cen_mat.T, -1.0, 1.0).astype(np.float32)
        np.fill_diagonal(c_cos, -2.0)
    else:
        cen_mat = np.zeros((0, sl_vecs.shape[1] if sl_vecs.ndim == 2 else 1), dtype=np.float32)
        c_cos = np.zeros((0, 0), dtype=np.float32)

    anchor_cache = {i: dict(sl_anchors[i]) for i in active_cids}
    anchor_norm_cache = {
        i: math.sqrt(sum(v * v for v in sl_anchors[i].values())) for i in active_cids
    }
    time_cache = {i: _cluster_time_bounds([i]) for i in active_cids}

    free_set = set(free_indices)
    explicit_adj: dict[int, set[int]] = defaultdict(set)
    for i in active_cids:
        for nb_sl_id in cross_sl_links.get(sublines[i].subline_id, ()):
            j_idx = sl_id_to_idx.get(nb_sl_id)
            if j_idx is not None and j_idx != i and j_idx in free_set:
                explicit_adj[i].add(j_idx)
                explicit_adj[j_idx].add(i)

    bridge_adj: dict[int, set[int]] = defaultdict(set)
    bridge_edges_injected = 0
    if visible_links and stretch_by_id:
        for lk in visible_links:
            if lk.link_kind != "CROSS_SESSION_BRIDGE" or lk.confidence < float(min_bridge_confidence):
                continue
            sa = stretch_by_id.get(lk.stretch_a_id)
            sb = stretch_by_id.get(lk.stretch_b_id)
            if sa is None or sb is None:
                continue
            sls_a = {sb_to_sl_idx[g] for g in sa.member_sb_ids if g in sb_to_sl_idx}
            sls_b = {sb_to_sl_idx[g] for g in sb.member_sb_ids if g in sb_to_sl_idx}
            for ia in sls_a:
                for ib in sls_b:
                    if ia != ib and ib not in bridge_adj[ia]:
                        bridge_edges_injected += 1
                        if ia in free_set and ib in free_set:
                            bridge_adj[ia].add(ib)
                            bridge_adj[ib].add(ia)
                            explicit_adj[ia].add(ib)
                            explicit_adj[ib].add(ia)

    def _fast_anchor_cos(cid1: int, cid2: int) -> tuple[float, int]:
        w1, w2 = anchor_cache[cid1], anchor_cache[cid2]
        n1, n2 = anchor_norm_cache[cid1], anchor_norm_cache[cid2]
        if not w1 or not w2 or n1 <= 1e-8 or n2 <= 1e-8:
            return 0.0, 0
        if len(w1) > len(w2):
            w1, w2 = w2, w1
        dot, shared_cnt = 0.0, 0
        for k, v1 in w1.items():
            v2 = w2.get(k)
            if v2 is not None:
                dot += v1 * v2
                shared_cnt += 1
        return (float(dot / (n1 * n2)), shared_cnt) if shared_cnt else (0.0, 0)

    def _merge_adj_map(adj: dict[int, set[int]], a: int, b: int, new_id: int) -> None:
        merged_nbs = (adj.pop(a, set()) | adj.pop(b, set())) - {a, b}
        for nb in merged_nbs:
            adj[nb].discard(a)
            adj[nb].discard(b)
            adj[nb].add(new_id)
        if merged_nbs:
            adj[new_id] = merged_nbs

    def _record_pair(
        rec: set[tuple[frozenset[int], frozenset[int]]], a_idxs: Sequence[int], b_idxs: Sequence[int]
    ) -> bool:
        ka, kb = frozenset(a_idxs), frozenset(b_idxs)
        sig = (ka, kb) if min(ka) < min(kb) else (kb, ka)
        if sig in rec:
            return False
        rec.add(sig)
        return True

    while len(clusters) > 1:
        k_cur = len(active_cids)
        c_csls, _ = _compute_csls(c_cos, cfg.csls_k)
        apply_csls = k_cur > 4
        cand_mask = (c_cos >= cfg.min_centered_cos) & (c_csls >= cfg.min_csls) if apply_csls else (c_cos >= cfg.min_centered_cos)
        score_mat = np.where(cand_mask, c_csls if apply_csls else c_cos, -9.0)

        kk = min(cfg.mutual_k, k_cur - 1)
        top_cols = np.argpartition(score_mat, k_cur - kk, axis=1)[:, k_cur - kk :]
        row_arange = np.arange(k_cur)[:, None]
        top_valid = cand_mask[row_arange, top_cols]
        top_s_arr = score_mat[row_arange, top_cols]
        top_c_arr = c_cos[row_arange, top_cols]
        active_rows = np.flatnonzero(np.any(top_valid, axis=1))

        admissible: list[set[int]] = [set() for _ in range(k_cur)]
        for i in active_rows.tolist():
            cands = [
                (top_s_arr[i, p].item(), top_c_arr[i, p].item(), int(top_cols[i, p]))
                for p in range(kk)
                if top_valid[i, p]
            ]
            if not cands:
                continue
            cands.sort(key=lambda x: (-x[0], -x[1], x[2]))
            top_s = cands[0][0]
            kept: list[tuple[float, float, int]] = []
            for rank, (sij, cij, j) in enumerate(cands):
                if rank > 0:
                    abs_drop = kept[-1][0] - sij
                    rel_ratio = sij / max(top_s, 1e-6) if top_s > 0 else 1.0
                    if abs_drop >= cfg.csls_steep_drop_abs or rel_ratio < cfg.csls_steep_drop_ratio:
                        a_sl = clusters[active_cids[i]].subline_indices
                        for _, _, dj in cands[rank:]:
                            if _record_pair(recorded_cliff_pairs, a_sl, clusters[active_cids[dj]].subline_indices):
                                blocked_csls_cliff += 1
                        break
                kept.append((sij, cij, j))
            admissible[i] = {j for _, _, j in kept}

        cid_to_pos = {c: pos for pos, c in enumerate(active_cids)}
        valid_pairs: list[tuple[float, int, int, int, int, float]] = []
        min_bridge_cos = min(cfg.min_centered_cos, 0.25)

        for i in range(k_cur):
            cid_i = active_cids[i]
            exp_nbs, br_nbs = explicit_adj.get(cid_i), bridge_adj.get(cid_i)
            cand_js = {j for j in admissible[i] if j > i and i in admissible[j]}
            if exp_nbs:
                cand_js.update(p for nb in exp_nbs if (p := cid_to_pos.get(nb)) is not None and p > i)
            if not cand_js:
                continue
            ca, tb_i = clusters[cid_i], time_cache[cid_i]
            for j in sorted(cand_js):
                cid_j = active_cids[j]
                has_explicit = bool(exp_nbs and cid_j in exp_nbs)
                has_bridge = bool(br_nbs and cid_j in br_nbs)
                cij = float(c_cos[i, j])
                if cij < (min_bridge_cos if has_bridge else cfg.min_centered_cos):
                    continue
                cb = clusters[cid_j]
                if len(ca.active_sb_set | cb.active_sb_set) > max_tree_cap:
                    if _record_pair(recorded_cap_pairs, ca.subline_indices, cb.subline_indices):
                        blocked_capacity += 1
                    continue
                if len(ca.subline_indices) == 1 and len(cb.subline_indices) == 1:
                    min_cos = avg_cos = float(cos_mat[ca.subline_indices[0], cb.subline_indices[0]])
                else:
                    cross_sub = cos_mat[np.ix_(ca.subline_indices, cb.subline_indices)]
                    min_cos, avg_cos = float(np.min(cross_sub)), float(np.mean(cross_sub))
                if min_cos < cfg.min_complete_cos and not has_explicit:
                    continue
                a_cos, shared_cnt = _fast_anchor_cos(cid_i, cid_j)
                if not has_bridge and (shared_cnt < cfg.min_shared_anchors or a_cos < cfg.min_anchor_cos):
                    continue
                if ca.merge_cohesions and cb.merge_cohesions:
                    int_coh = min(float(np.mean(ca.merge_cohesions)), float(np.mean(cb.merge_cohesions)))
                    if (int_coh - cij) >= cfg.csls_steep_drop_abs or (
                        int_coh > 0 and cij < cfg.csls_steep_drop_ratio * int_coh
                    ):
                        if _record_pair(recorded_cliff_pairs, ca.subline_indices, cb.subline_indices):
                            blocked_csls_cliff += 1
                        continue
                t_aff = _temporal_affinity(tb_i, time_cache[cid_j], cfg.temporal_decay_days)
                sij_bonus = 0.05 * max(float(c_csls[i, j]), 0.0) if apply_csls else 0.0
                score = (
                    0.56 * cij + 0.22 * a_cos + 0.14 * t_aff + 0.08 * max(avg_cos, 0.0)
                    + sij_bonus + (0.05 if has_explicit else 0.0)
                )
                valid_pairs.append((score, cid_i, cid_j, i, j, cij))

        if not valid_pairs:
            break

        valid_pairs.sort(key=lambda x: (-x[0], x[1], x[2]))
        if k_cur <= 200:
            merges_this_pass = [valid_pairs[0]]
        else:
            min_batch_score = valid_pairs[0][0] * 0.88
            used_cids: set[int] = set()
            merges_this_pass = []
            for vp in valid_pairs:
                if merges_this_pass and vp[0] < min_batch_score:
                    break
                if vp[1] in used_cids or vp[2] in used_cids:
                    continue
                used_cids.update((vp[1], vp[2]))
                merges_this_pass.append(vp)

        removed_pos: set[int] = set()
        new_cids_batch: list[int] = []
        new_cens_batch: list[np.ndarray] = []
        for _, cid_a, cid_b, ia, ib, best_cen_cos in merges_this_pass:
            removed_pos.update((ia, ib))
            ca, cb = clusters.pop(cid_a), clusters.pop(cid_b)
            merged_indices = sorted(ca.subline_indices + cb.subline_indices)
            if len(ca.subline_indices) >= 2 and len(cb.subline_indices) >= 2:
                wrapped: list[_ClusterState] = []
                for ch in (ca, cb):
                    wrapped.extend(ch.children if (ch.depth >= cfg.max_depth and ch.children) else [ch])
                new_children, new_depth = wrapped, min(cfg.max_depth, 3)
            else:
                new_children = ca.children + cb.children
                new_depth = max(2, ca.depth, cb.depth)

            clusters[next_cid] = _ClusterState(
                cid=next_cid,
                subline_indices=merged_indices,
                active_sb_set=ca.active_sb_set | cb.active_sb_set,
                children=new_children,
                merge_cohesions=ca.merge_cohesions + cb.merge_cohesions + [best_cen_cos],
                depth=new_depth,
            )
            new_cids_batch.append(next_cid)
            new_cens_batch.append(_cluster_centroid(merged_indices))

            new_amap = dict(anchor_cache.pop(cid_a))
            for tok, w in anchor_cache.pop(cid_b).items():
                new_amap[tok] = new_amap.get(tok, 0.0) + w
            anchor_norm_cache.pop(cid_a, None)
            anchor_norm_cache.pop(cid_b, None)
            anchor_cache[next_cid] = new_amap
            anchor_norm_cache[next_cid] = math.sqrt(sum(v * v for v in new_amap.values()))

            tba, tbb = time_cache.pop(cid_a), time_cache.pop(cid_b)
            starts = [x for x in (tba[0], tbb[0]) if x is not None]
            ends = [x for x in (tba[1], tbb[1]) if x is not None]
            time_cache[next_cid] = (min(starts), max(ends)) if (starts and ends) else (None, None)
            _merge_adj_map(explicit_adj, cid_a, cid_b, next_cid)
            _merge_adj_map(bridge_adj, cid_a, cid_b, next_cid)
            next_cid += 1

        keep = np.ones(k_cur, dtype=bool)
        for rp in removed_pos:
            keep[rp] = False
        cen_kept = cen_mat[keep]
        new_cen_mat = np.stack(new_cens_batch, axis=0).astype(np.float32)
        n_kept = cen_kept.shape[0]
        k_new = n_kept + new_cen_mat.shape[0]
        next_cos = np.empty((k_new, k_new), dtype=np.float32)
        if n_kept > 0:
            next_cos[:n_kept, :n_kept] = c_cos[np.ix_(keep, keep)]
            cross_new = np.clip(cen_kept @ new_cen_mat.T, -1.0, 1.0).astype(np.float32)
            next_cos[:n_kept, n_kept:] = cross_new
            next_cos[n_kept:, :n_kept] = cross_new.T
        new_self = np.clip(new_cen_mat @ new_cen_mat.T, -1.0, 1.0).astype(np.float32)
        np.fill_diagonal(new_self, -2.0)
        next_cos[n_kept:, n_kept:] = new_self
        c_cos = next_cos
        cen_mat = np.vstack([cen_kept, new_cen_mat]) if n_kept > 0 else new_cen_mat
        active_cids = [c for idx_c, c in enumerate(active_cids) if idx_c not in removed_pos] + new_cids_batch

    # Combine explicit work repo roots + emergent clusters vs unassigned singletons
    primary_clusters: list[_ClusterState] = list(work_repo_clusters)
    unassigned_sl_indices: list[int] = []
    for cl in clusters.values():
        if len(cl.active_sb_set) >= cfg.min_tree_sbs:
            if is_work and not cl.children and len(cl.subline_indices) >= 2:
                cl.children = build_work_module_children(
                    cl.subline_indices, sublines, sl_modules_map, sl_vecs, sl_anchors, cfg
                )
            primary_clusters.append(cl)
        else:
            unassigned_sl_indices.extend(cl.subline_indices)

    primary_clusters.sort(key=lambda c: (-len(c.active_sb_set), c.subline_indices[0]))

    # Phase 2: Non-Exclusive Secondary Mounting across top-level trees (`<= max_trees_per_subline`)
    sl_to_primary_tidx = {
        sl_idx: tidx for tidx, cl in enumerate(primary_clusters) for sl_idx in cl.subline_indices
    }
    tree_sublines: list[list[int]] = [list(cl.subline_indices) for cl in primary_clusters]
    tree_shared_sublines: list[list[int]] = [[] for _ in primary_clusters]
    tree_active_sbs: list[set[str]] = [set(cl.active_sb_set) for cl in primary_clusters]

    if cfg.max_trees_per_subline >= 2 and len(primary_clusters) >= 2:
        tree_centroids = [_cluster_centroid(idxs) for idxs in tree_sublines]
        tree_anchor_maps = [_cluster_anchor_map(idxs) for idxs in tree_sublines]
        tree_sl_sets = [set(idxs) for idxs in tree_sublines]
        max_shared_sl_sbs = max(3, int(0.08 * n_active))
        mounted_counts = {
            sl_idx: (1 if sl_idx in sl_to_primary_tidx else 0) for sl_idx in range(m)
        }
        for sl_idx in range(m):
            if mounted_counts[sl_idx] >= cfg.max_trees_per_subline:
                continue
            sl = sublines[sl_idx]
            if len(sl.active_sb_ids) > max_shared_sl_sbs:
                continue
            primary_tidx = sl_to_primary_tidx.get(sl_idx)
            if primary_tidx is not None:
                other_primary = [k for k in tree_sublines[primary_tidx] if k != sl_idx]
                primary_ref = _cluster_centroid(other_primary) if other_primary else tree_centroids[primary_tidx]
                primary_cos = float(np.dot(sl_vecs[sl_idx], primary_ref))
            else:
                primary_cos = 0.0

            sec_cands: list[tuple[float, int]] = []
            for tidx in range(len(primary_clusters)):
                if tidx == primary_tidx or sl_idx in tree_sl_sets[tidx]:
                    continue
                if is_work and primary_clusters[tidx].explicit_repo_slug:
                    # Do not cross-mount an unrelated repo's subline into another explicit repo root
                    if primary_tidx is not None and primary_clusters[primary_tidx].explicit_repo_slug:
                        continue
                if len(tree_active_sbs[tidx] | set(sl.active_sb_ids)) > max_tree_cap:
                    continue
                t_cos = float(np.dot(sl_vecs[sl_idx], tree_centroids[tidx]))
                if t_cos < cfg.secondary_mount_cos:
                    continue
                a_cos, shared_a = _anchor_cosine(sl_anchors[sl_idx], tree_anchor_maps[tidx])
                if len(shared_a) < cfg.min_shared_anchors or a_cos < cfg.min_anchor_cos:
                    continue
                has_x_link = any(
                    sublines[other_i].subline_id in cross_sl_links.get(sl.subline_id, ())
                    for other_i in tree_sl_sets[tidx]
                )
                if primary_tidx is not None and not has_x_link:
                    if t_cos < cfg.secondary_mount_rel_ratio * max(primary_cos, 1e-6):
                        continue
                if float(np.min(cos_mat[sl_idx, list(tree_sl_sets[tidx])])) < cfg.min_complete_cos and not has_x_link:
                    continue
                sec_cands.append((0.65 * t_cos + 0.35 * a_cos, tidx))

            sec_cands.sort(reverse=True)
            for _, tidx in sec_cands:
                if mounted_counts[sl_idx] >= cfg.max_trees_per_subline:
                    break
                if len(tree_active_sbs[tidx] | set(sl.active_sb_ids)) > max_tree_cap:
                    continue
                tree_sublines[tidx].append(sl_idx)
                tree_shared_sublines[tidx].append(sl_idx)
                tree_sl_sets[tidx].add(sl_idx)
                tree_active_sbs[tidx].update(sl.active_sb_ids)
                mounted_counts[sl_idx] += 1

        unassigned_sl_indices = [i for i in unassigned_sl_indices if mounted_counts[i] == 0]

    sb_by_id = {b.global_id: b for b in active_blocks}
    used_stable_keys: set[str] = set()

    def _dedup_stable_key(candidate: str) -> str:
        if candidate not in used_stable_keys:
            used_stable_keys.add(candidate)
            return candidate
        suffix = 2
        while f"{candidate}_{suffix}" in used_stable_keys:
            suffix += 1
        final = f"{candidate}_{suffix}"
        used_stable_keys.add(final)
        return final

    def _synthesize_signature(sl_idxs: Sequence[int]) -> tuple[str, tuple[str, ...]]:
        sl_cov: Counter[str] = Counter()
        total_w: dict[str, float] = defaultdict(float)
        for k in sl_idxs:
            for tok, w in sl_anchors[k].items():
                sl_cov[tok] += 1
                total_w[tok] += w
        n_sl = len(sl_idxs)
        scored = sorted(
            (
                (tok, w * ((1.0 + 0.65 * (sl_cov[tok] - 1)) if n_sl >= 2 else 1.0))
                for tok, w in total_w.items()
            ),
            key=lambda kv: (-kv[1], kv[0]),
        )
        sample_texts = [
            sb_by_id[gid].text
            for k in sl_idxs
            for gid in sublines[k].active_sb_ids
            if gid in sb_by_id
        ]
        terms = _merge_overlapping_cjk_phrases(scored, sample_texts, max_terms=4)
        if not terms:
            first_gid = sublines[sl_idxs[0]].head_ids[0]
            terms = [
                t for t in tokenize_mixed(sb_by_id[first_gid].text) if len(t) >= 2 and not t.startswith("~")
            ][:3] or [first_gid]
        return " · ".join(terms), tuple(terms)

    def _mean_cohesion(sl_idxs: Sequence[int]) -> float:
        if len(sl_idxs) <= 1:
            return 1.0
        sub = cos_mat[np.ix_(list(sl_idxs), list(sl_idxs))]
        tri = sub[np.triu_indices(len(sl_idxs), k=1)]
        return float(np.mean(tri)) if len(tri) else 1.0

    def _build_node(
        node_id: str,
        sl_idxs: Sequence[int],
        shared_idxs: Sequence[int],
        child_states: Sequence[_ClusterState],
        *,
        level: int,
        parent_key: str,
        explicit_repo_slug: str = "",
        explicit_module_slug: str = "",
    ) -> ProjectNode:
        uniq_sbs = sorted(
            {gid for k in sl_idxs for gid in sublines[k].active_sb_ids},
            key=lambda g: (store.block_by_id[g].timestamp if g in store.block_by_id else "", g),
        )
        sig, root_anchors = _synthesize_signature(sl_idxs)
        t0, t1 = _cluster_time_bounds(sl_idxs)
        skey = _dedup_stable_key(
            compute_stable_key(
                profile_mode=cfg.profile_mode,
                root_anchors=root_anchors,
                parent_key=parent_key,
                explicit_repo_slug=explicit_repo_slug,
                explicit_module_slug=explicit_module_slug,
                fallback_seed=uniq_sbs[0] if uniq_sbs else node_id,
            )
        )

        child_nodes: list[ProjectNode] = []
        if level < cfg.max_depth and child_states:
            valid_children = [
                ch
                for ch in child_states
                if (len(ch.active_sb_set) >= 2 if is_work else len(ch.subline_indices) >= 2)
            ]
            if len(valid_children) >= 2:
                for c_idx, ch in enumerate(
                    sorted(valid_children, key=lambda c: (-len(c.active_sb_set), c.subline_indices[0]))
                ):
                    child_nodes.append(
                        _build_node(
                            f"{node_id}.{c_idx + 1}",
                            ch.subline_indices,
                            ch.shared_subline_indices,
                            ch.children,
                            level=level + 1,
                            parent_key=skey,
                            explicit_module_slug=ch.explicit_module_slug,
                        )
                    )

        depth = 3 if child_nodes else 2
        uniq_sb_set = set(uniq_sbs)
        matched_stretches = sorted(
            (st for st in visible_stretches if any(gid in uniq_sb_set for gid in st.member_sb_ids)),
            key=lambda s: (s.occurred_start, s.occurred_end, s.stretch_id),
        )
        node_stretch_ids = tuple(s.stretch_id for s in matched_stretches)
        node_st_set = set(node_stretch_ids)
        node_bridge_ids = tuple(
            lk.link_id
            for lk in visible_links
            if lk.link_kind == "CROSS_SESSION_BRIDGE"
            and lk.stretch_a_id in node_st_set
            and lk.stretch_b_id in node_st_set
        )
        contracts, scars, frontier, tentative = derive_four_slots(
            store,
            uniq_sbs,
            [sublines[k] for k in sl_idxs],
            matched_stretches,
            open_frontier_ids,
        )
        node = ProjectNode(
            tree_id=node_id,
            depth=depth,
            root_signature=sig,
            root_anchors=root_anchors,
            children=tuple(child_nodes),
            subline_ids=tuple(sublines[k].subline_id for k in sl_idxs),
            shared_subline_ids=tuple(sublines[k].subline_id for k in shared_idxs),
            active_sb_ids=tuple(uniq_sbs),
            active_sb_share=len(uniq_sbs) / max(n_active, 1),
            mean_cohesion=_mean_cohesion(sl_idxs),
            start_ts=t0,
            end_ts=t1,
            overview=None,
            stretch_ids=node_stretch_ids,
            bridge_link_ids=node_bridge_ids,
            stable_key=skey,
            parent_key=parent_key,
            contracts=contracts,
            scars=scars,
            frontier=frontier,
            tentative_sb_ids=tentative,
        )
        if level == 1 and overview_fn is not None:
            node = dc_replace(node, overview=overview_fn(node, sb_by_id))
        return node

    trees: list[ProjectNode] = []
    sl_to_trees: dict[str, list[str]] = defaultdict(list)
    sb_to_trees: dict[str, list[str]] = defaultdict(list)

    for tidx, cl in enumerate(primary_clusters):
        tid = f"PT{tidx + 1:02d}"
        node = _build_node(
            tid,
            tree_sublines[tidx],
            tree_shared_sublines[tidx],
            cl.children,
            level=1,
            parent_key="",
            explicit_repo_slug=cl.explicit_repo_slug,
        )
        trees.append(node)
        for sl_id in node.subline_ids:
            sl_to_trees[sl_id].append(tid)
        for gid in node.active_sb_ids:
            sb_to_trees[gid].append(tid)

    stretch_to_trees: dict[str, list[str]] = {}
    for st in visible_stretches:
        t_list: list[str] = []
        for gid in st.member_sb_ids:
            for tid in sb_to_trees.get(gid, ()):
                if tid not in t_list:
                    t_list.append(tid)
        if t_list:
            stretch_to_trees[st.stretch_id] = t_list

    cross_tree_analogies = tuple(
        {
            "link_id": lk.link_id,
            "stretch_a_id": lk.stretch_a_id,
            "stretch_b_id": lk.stretch_b_id,
            "tree_a_ids": stretch_to_trees.get(lk.stretch_a_id, []),
            "tree_b_ids": stretch_to_trees.get(lk.stretch_b_id, []),
            "confidence": round(float(lk.confidence), 4),
            "slot_alignment": dict(lk.slot_alignment),
            "rationale": lk.rationale,
            "derived_known_at": lk.derived_known_at,
        }
        for lk in visible_links
        if lk.link_kind == "SURFACE2_ANALOGY"
    )

    return ProjectTreeForest(
        trees=tuple(trees),
        sublines={sl.subline_id: sl for sl in sublines},
        unassigned_subline_ids=tuple(
            sublines[i].subline_id for i in sorted(unassigned_sl_indices)
        ),
        subline_to_tree_ids={k: tuple(v) for k, v in sl_to_trees.items()},
        sb_to_tree_ids={k: tuple(v) for k, v in sb_to_trees.items()},
        total_active_sbs=n_active,
        total_folded_heads=total_folded_heads,
        max_tree_share=max((t.active_sb_share for t in trees), default=0.0),
        shared_subline_count=sum(1 for tids in sl_to_trees.values() if len(tids) >= 2),
        blocked_merges_capacity=blocked_capacity,
        blocked_merges_csls_cliff=blocked_csls_cliff,
        bridge_edges_injected=bridge_edges_injected,
        cross_tree_analogies=cross_tree_analogies,
        profile_mode=cfg.profile_mode,
    )


__all__ = [
    "ProjectNode",
    "ProjectTreeConfig",
    "ProjectTreeForest",
    "ScarRecord",
    "StretchLinkOverlay",
    "StretchOverlay",
    "SubLineNode",
    "Surface3DiscoveryConfig",
    "Surface3DiscoveryResult",
    "UnlabeledSurface3Cohort",
    "build_emergent_project_trees",
    "classify_domain_surface_orthogonality",
    "discover_unlabeled_surface3_cohorts",
    "extract_event_frame",
    "merge_surface3_groups",
]
