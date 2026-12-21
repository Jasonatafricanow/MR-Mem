"""Surface-1 Emergent Nested Project Trees (v4.3 / ProjectTree v2 modular core).

Strictly read-only over `TrueSpanStore` (zero mutation of `store.blocks` / `store.spans`, zero LLM
calls in default mode, optional single-call slow-path tree overview hook).

Shared lexical/anchor primitives live in `tree_anchors.py` and label-free Surface-3 recurring
cohort discovery lives in `surface3_cohorts.py`; public Surface-3 symbols remain re-exported here
for 100% backward compatibility.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from dataclasses import replace as dc_replace
from typing import Any, Protocol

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

# ---------------------------------------------------------------------------
# Typed Stretch Overlay Protocols (replaces defensive getattr on Sequence[Any])
# ---------------------------------------------------------------------------


class StretchOverlay(Protocol):
    stretch_id: str
    member_sb_ids: Sequence[str]
    known_at: str
    occurred_start: str
    occurred_end: str
    slot_rupture: str
    slot_operator: str
    slot_diagnosis: str
    slot_expectation: str
    stretch_summary: str


class StretchLinkOverlay(Protocol):
    link_id: str
    stretch_a_id: str
    stretch_b_id: str
    link_kind: str
    confidence: float
    slot_alignment: Mapping[str, Any]
    rationale: str
    derived_known_at: str


# ---------------------------------------------------------------------------
# Public Configuration & Output Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProjectTreeConfig:
    """Configuration for Surface-1 bottom-up emergent nested Project Tree construction."""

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


@dataclass(frozen=True)
class ProjectNode:
    """Emergent nested Surface-1 Project Tree node (`ProjectNode -> [ChildProjectNodes] -> SubLineNodes -> SBs`)."""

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

    def to_dict(self) -> dict[str, Any]:
        return {
            "tree_id": self.tree_id,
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
        }


@dataclass(frozen=True)
class ProjectTreeForest:
    """Complete Surface-1 emergent forest over a read-only `TrueSpanStore`."""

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
# Public API: Surface-1 Bottom-Up Emergent Nested Project Tree Builder
# ---------------------------------------------------------------------------


@dataclass
class _ClusterState:
    cid: int
    subline_indices: list[int]
    active_sb_set: set[str]
    children: list[_ClusterState]
    merge_cohesions: list[float]
    depth: int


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
) -> ProjectTreeForest:
    """Build bottom-up emergent Surface-1 nested Project Trees (`ProjectNode -> SubLineNodes -> SBs`)
    strictly read-only over `TrueSpanStore` with zero LLM calls and hard anti-hairball redlines.
    """
    cfg = config or ProjectTreeConfig()

    # Filter active blocks, stretches & stretch_links by bitemporal `as_of` cutoff (zero future leak).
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

    visible_links: list[StretchLinkOverlay] = []
    if stretch_links:
        for lk in stretch_links:
            if not _visible_at_as_of(lk.derived_known_at):
                continue
            visible_links.append(lk)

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
    )

    m = len(sublines)
    total_folded_heads = sum(len(sl.head_ids) for sl in sublines)
    max_tree_cap = max(1, int(math.floor(cfg.max_tree_share * n_active)))

    cos_mat = np.clip(sl_vecs @ sl_vecs.T, -1.0, 1.0)
    np.fill_diagonal(cos_mat, -2.0)

    clusters: dict[int, _ClusterState] = {
        i: _ClusterState(
            cid=i,
            subline_indices=[i],
            active_sb_set=set(sublines[i].active_sb_ids),
            children=[],
            merge_cohesions=[],
            depth=1,
        )
        for i in range(m)
    }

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
        if not s_vals or not e_vals:
            return None, None
        return min(s_vals), max(e_vals)

    # Bottom-up hierarchical agglomeration with dynamic CSLS mutual-kNN & steep-drop gating
    next_cid = m
    blocked_capacity = 0
    blocked_csls_cliff = 0
    recorded_cap_pairs: set[tuple[frozenset[int], frozenset[int]]] = set()
    recorded_cliff_pairs: set[tuple[frozenset[int], frozenset[int]]] = set()

    active_cids: list[int] = list(range(m))
    if m > 0:
        cen_mat = np.stack([_cluster_centroid([i]) for i in range(m)], axis=0).astype(np.float32)
        c_cos = np.clip(cen_mat @ cen_mat.T, -1.0, 1.0).astype(np.float32)
        np.fill_diagonal(c_cos, -2.0)
    else:
        cen_mat = np.zeros((0, sl_vecs.shape[1] if sl_vecs.ndim == 2 else 1), dtype=np.float32)
        c_cos = np.zeros((0, 0), dtype=np.float32)

    anchor_cache: dict[int, dict[str, float]] = {i: dict(sl_anchors[i]) for i in range(m)}
    anchor_norm_cache: dict[int, float] = {
        i: math.sqrt(sum(v * v for v in sl_anchors[i].values())) for i in range(m)
    }
    time_cache: dict[int, tuple[float | None, float | None]] = {
        i: _cluster_time_bounds([i]) for i in range(m)
    }
    sl_id_to_idx = {sublines[i].subline_id: i for i in range(m)}
    sb_to_sl_idx: dict[str, int] = {}
    for i, sl in enumerate(sublines):
        for gid in sl.active_sb_ids:
            sb_to_sl_idx[gid] = i

    explicit_adj: dict[int, set[int]] = defaultdict(set)
    for i in range(m):
        for nb_sl_id in cross_sl_links.get(sublines[i].subline_id, ()):
            j_idx = sl_id_to_idx.get(nb_sl_id)
            if j_idx is not None and j_idx != i:
                explicit_adj[i].add(j_idx)
                explicit_adj[j_idx].add(i)

    # Inject ONLY verified same-domain `CROSS_SESSION_BRIDGE` stretch_links into `bridge_adj`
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
                        bridge_adj[ia].add(ib)
                        bridge_adj[ib].add(ia)
                        explicit_adj[ia].add(ib)
                        explicit_adj[ib].add(ia)
                        bridge_edges_injected += 1

    def _fast_anchor_cos(cid1: int, cid2: int) -> tuple[float, int]:
        w1 = anchor_cache[cid1]
        w2 = anchor_cache[cid2]
        if not w1 or not w2:
            return 0.0, 0
        n1 = anchor_norm_cache[cid1]
        n2 = anchor_norm_cache[cid2]
        if n1 <= 1e-8 or n2 <= 1e-8:
            return 0.0, 0
        if len(w1) > len(w2):
            w1, w2 = w2, w1
        dot = 0.0
        shared_cnt = 0
        for k, v1 in w1.items():
            v2 = w2.get(k)
            if v2 is not None:
                dot += v1 * v2
                shared_cnt += 1
        if shared_cnt == 0:
            return 0.0, 0
        return float(dot / (n1 * n2)), shared_cnt

    while len(clusters) > 1:
        k_cur = len(active_cids)
        c_csls, _ = _compute_csls(c_cos, cfg.csls_k)
        apply_csls = k_cur > 4

        if apply_csls:
            cand_mask = (c_cos >= cfg.min_centered_cos) & (c_csls >= cfg.min_csls)
            score_mat = np.where(cand_mask, c_csls, -9.0)
        else:
            cand_mask = c_cos >= cfg.min_centered_cos
            score_mat = np.where(cand_mask, c_cos, -9.0)

        kk = min(cfg.mutual_k, k_cur - 1)
        top_cols = np.argpartition(score_mat, k_cur - kk, axis=1)[:, k_cur - kk :]
        row_arange = np.arange(k_cur)[:, None]
        top_valid = cand_mask[row_arange, top_cols]
        top_s_arr = score_mat[row_arange, top_cols]
        top_c_arr = c_cos[row_arange, top_cols]
        active_rows = np.flatnonzero(np.any(top_valid, axis=1))

        admissible: list[set[int]] = [set() for _ in range(k_cur)]
        for i in active_rows.tolist():
            cols_i = top_cols[i].tolist()
            val_i = top_valid[i].tolist()
            s_i = top_s_arr[i].tolist()
            c_i = top_c_arr[i].tolist()
            cands = [(s_i[p], c_i[p], cols_i[p]) for p in range(kk) if val_i[p]]
            if not cands:
                continue
            cands.sort(key=lambda x: (-x[0], -x[1], x[2]))
            top_s = cands[0][0]
            kept: list[tuple[float, float, int]] = []
            for rank, (sij, cij, j) in enumerate(cands):
                if rank > 0:
                    prev_s = kept[-1][0]
                    abs_drop = prev_s - sij
                    rel_ratio = sij / max(top_s, 1e-6) if top_s > 0 else 1.0
                    if abs_drop >= cfg.csls_steep_drop_abs or rel_ratio < cfg.csls_steep_drop_ratio:
                        ka = frozenset(clusters[active_cids[i]].subline_indices)
                        for _, _, dropped_j in cands[rank:]:
                            kb = frozenset(clusters[active_cids[dropped_j]].subline_indices)
                            pair_sig = (ka, kb) if min(ka) < min(kb) else (kb, ka)
                            if pair_sig not in recorded_cliff_pairs:
                                recorded_cliff_pairs.add(pair_sig)
                                blocked_csls_cliff += 1
                        break
                kept.append((sij, cij, j))
            admissible[i] = {j for _, _, j in kept}

        cid_to_pos = {c: pos for pos, c in enumerate(active_cids)}
        valid_pairs: list[tuple[float, int, int, int, int, float]] = []

        min_bridge_cos = min(cfg.min_centered_cos, 0.25)
        for i in range(k_cur):
            cid_i = active_cids[i]
            adm_i = admissible[i]
            exp_nbs = explicit_adj.get(cid_i)
            br_nbs = bridge_adj.get(cid_i)
            cand_js: set[int] = {j for j in adm_i if j > i and i in admissible[j]}
            if exp_nbs:
                for nb_cid in exp_nbs:
                    j_pos = cid_to_pos.get(nb_cid)
                    if j_pos is not None and j_pos > i:
                        cand_js.add(j_pos)
            if not cand_js:
                continue

            ca = clusters[cid_i]
            tb_i = time_cache[cid_i]
            for j in sorted(cand_js):
                cid_j = active_cids[j]
                has_explicit = bool(exp_nbs and cid_j in exp_nbs)
                has_bridge = bool(br_nbs and cid_j in br_nbs)
                cij = float(c_cos[i, j])
                eff_min_cos = min_bridge_cos if has_bridge else cfg.min_centered_cos
                if cij < eff_min_cos:
                    continue
                cb = clusters[cid_j]

                if len(ca.active_sb_set | cb.active_sb_set) > max_tree_cap:
                    ka = frozenset(ca.subline_indices)
                    kb = frozenset(cb.subline_indices)
                    pair_sig = (ka, kb) if min(ka) < min(kb) else (kb, ka)
                    if pair_sig not in recorded_cap_pairs:
                        recorded_cap_pairs.add(pair_sig)
                        blocked_capacity += 1
                    continue

                if len(ca.subline_indices) == 1 and len(cb.subline_indices) == 1:
                    c_val = float(cos_mat[ca.subline_indices[0], cb.subline_indices[0]])
                    min_cos = c_val
                    avg_cos = c_val
                else:
                    cross_sub = cos_mat[np.ix_(ca.subline_indices, cb.subline_indices)]
                    min_cos = float(np.min(cross_sub))
                    avg_cos = float(np.mean(cross_sub))
                if min_cos < cfg.min_complete_cos and not has_explicit:
                    continue

                a_cos, shared_cnt = _fast_anchor_cos(cid_i, cid_j)
                if not has_bridge and (shared_cnt < cfg.min_shared_anchors or a_cos < cfg.min_anchor_cos):
                    continue

                if ca.merge_cohesions and cb.merge_cohesions:
                    int_coh = min(
                        float(np.mean(ca.merge_cohesions)), float(np.mean(cb.merge_cohesions))
                    )
                    if (int_coh - cij) >= cfg.csls_steep_drop_abs or (
                        int_coh > 0 and cij < cfg.csls_steep_drop_ratio * int_coh
                    ):
                        ka = frozenset(ca.subline_indices)
                        kb = frozenset(cb.subline_indices)
                        pair_sig = (ka, kb) if min(ka) < min(kb) else (kb, ka)
                        if pair_sig not in recorded_cliff_pairs:
                            recorded_cliff_pairs.add(pair_sig)
                            blocked_csls_cliff += 1
                        continue

                t_aff = _temporal_affinity(tb_i, time_cache[cid_j], cfg.temporal_decay_days)
                sij_bonus = 0.05 * max(float(c_csls[i, j]), 0.0) if apply_csls else 0.0
                exp_bonus = 0.05 if has_explicit else 0.0
                score = (
                    0.56 * cij + 0.22 * a_cos + 0.14 * t_aff + 0.08 * max(avg_cos, 0.0)
                    + sij_bonus + exp_bonus
                )
                valid_pairs.append((score, cid_i, cid_j, i, j, cij))

        if not valid_pairs:
            break

        valid_pairs.sort(key=lambda x: (-x[0], x[1], x[2]))
        if k_cur <= 200:
            merges_this_pass = [valid_pairs[0]]
        else:
            top_score_pass = valid_pairs[0][0]
            min_batch_score = top_score_pass * 0.88
            used_cids: set[int] = set()
            merges_this_pass = []
            for vp in valid_pairs:
                sc, c_a, c_b, _, _, _ = vp
                if merges_this_pass and sc < min_batch_score:
                    break
                if c_a in used_cids or c_b in used_cids:
                    continue
                used_cids.add(c_a)
                used_cids.add(c_b)
                merges_this_pass.append(vp)

        removed_pos: set[int] = set()
        new_cids_batch: list[int] = []
        new_cens_batch: list[np.ndarray] = []

        for _, cid_a, cid_b, ia, ib, best_cen_cos in merges_this_pass:
            removed_pos.add(ia)
            removed_pos.add(ib)
            ca = clusters.pop(cid_a)
            cb = clusters.pop(cid_b)
            merged_indices = sorted(ca.subline_indices + cb.subline_indices)
            merged_sbs = ca.active_sb_set | cb.active_sb_set
            merged_cohs = ca.merge_cohesions + cb.merge_cohesions + [best_cen_cos]

            if len(ca.subline_indices) >= 2 and len(cb.subline_indices) >= 2:
                wrapped: list[_ClusterState] = []
                for ch in (ca, cb):
                    if ch.depth >= cfg.max_depth and ch.children:
                        wrapped.extend(ch.children)
                    else:
                        wrapped.append(ch)
                new_children = wrapped
                new_depth = min(cfg.max_depth, 3)
            else:
                new_children = ca.children + cb.children
                new_depth = max(2, ca.depth, cb.depth)

            clusters[next_cid] = _ClusterState(
                cid=next_cid,
                subline_indices=merged_indices,
                active_sb_set=merged_sbs,
                children=new_children,
                merge_cohesions=merged_cohs,
                depth=new_depth,
            )
            new_cids_batch.append(next_cid)
            new_cens_batch.append(_cluster_centroid(merged_indices))

            amap_a = anchor_cache.pop(cid_a)
            amap_b = anchor_cache.pop(cid_b)
            anchor_norm_cache.pop(cid_a, None)
            anchor_norm_cache.pop(cid_b, None)
            new_amap = dict(amap_a)
            for tok, w in amap_b.items():
                new_amap[tok] = new_amap.get(tok, 0.0) + w
            anchor_cache[next_cid] = new_amap
            anchor_norm_cache[next_cid] = math.sqrt(sum(v * v for v in new_amap.values()))

            tba = time_cache.pop(cid_a)
            tbb = time_cache.pop(cid_b)
            starts = [x for x in (tba[0], tbb[0]) if x is not None]
            ends = [x for x in (tba[1], tbb[1]) if x is not None]
            time_cache[next_cid] = (min(starts), max(ends)) if (starts and ends) else (None, None)

            nb_a = explicit_adj.pop(cid_a, set())
            nb_b = explicit_adj.pop(cid_b, set())
            merged_nbs = (nb_a | nb_b) - {cid_a, cid_b}
            for nb in merged_nbs:
                explicit_adj[nb].discard(cid_a)
                explicit_adj[nb].discard(cid_b)
                explicit_adj[nb].add(next_cid)
            if merged_nbs:
                explicit_adj[next_cid] = merged_nbs

            br_a = bridge_adj.pop(cid_a, set())
            br_b = bridge_adj.pop(cid_b, set())
            merged_br = (br_a | br_b) - {cid_a, cid_b}
            for nb in merged_br:
                bridge_adj[nb].discard(cid_a)
                bridge_adj[nb].discard(cid_b)
                bridge_adj[nb].add(next_cid)
            if merged_br:
                bridge_adj[next_cid] = merged_br

            next_cid += 1

        keep = np.ones(k_cur, dtype=bool)
        for rp in removed_pos:
            keep[rp] = False
        cen_kept = cen_mat[keep]
        new_cen_mat = np.stack(new_cens_batch, axis=0).astype(np.float32)
        n_kept = cen_kept.shape[0]
        n_new = new_cen_mat.shape[0]
        k_new = n_kept + n_new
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
        active_cids = [c for idx_c, c in enumerate(active_cids) if idx_c not in removed_pos]
        active_cids.extend(new_cids_batch)

    # Partition into emergent top-level trees vs unassigned isolated singletons
    primary_clusters: list[_ClusterState] = []
    unassigned_sl_indices: list[int] = []
    for cl in clusters.values():
        if len(cl.active_sb_set) >= cfg.min_tree_sbs:
            primary_clusters.append(cl)
        else:
            unassigned_sl_indices.extend(cl.subline_indices)

    primary_clusters.sort(key=lambda c: (-len(c.active_sb_set), c.subline_indices[0]))

    # Phase 2: Non-Exclusive Secondary Mounting (`<= max_trees_per_subline`, default 2)
    sl_to_primary_tidx: dict[int, int] = {}
    for tidx, cl in enumerate(primary_clusters):
        for sl_idx in cl.subline_indices:
            sl_to_primary_tidx[sl_idx] = tidx

    tree_sublines: list[list[int]] = [list(cl.subline_indices) for cl in primary_clusters]
    tree_shared_sublines: list[list[int]] = [[] for _ in primary_clusters]
    tree_active_sbs: list[set[str]] = [set(cl.active_sb_set) for cl in primary_clusters]

    if cfg.max_trees_per_subline >= 2 and len(primary_clusters) >= 2:
        tree_centroids = [_cluster_centroid(idxs) for idxs in tree_sublines]
        tree_anchor_maps = [_cluster_anchor_map(idxs) for idxs in tree_sublines]
        tree_sl_sets = [set(idxs) for idxs in tree_sublines]

        max_shared_sl_sbs = max(3, int(0.08 * n_active))
        mounted_counts: dict[int, int] = {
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
                primary_ref = (
                    _cluster_centroid(other_primary)
                    if other_primary
                    else tree_centroids[primary_tidx]
                )
                primary_cos = float(np.dot(sl_vecs[sl_idx], primary_ref))
            else:
                primary_cos = 0.0

            sec_cands: list[tuple[float, int]] = []
            for tidx in range(len(primary_clusters)):
                if tidx == primary_tidx or sl_idx in tree_sl_sets[tidx]:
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
                min_to_tree = float(np.min(cos_mat[sl_idx, list(tree_sl_sets[tidx])]))
                if min_to_tree < cfg.min_complete_cos and not has_x_link:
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

    # Deterministic zero-LLM root signature synthesis & ProjectNode hierarchy materialization
    sb_by_id = {b.global_id: b for b in active_blocks}

    def _synthesize_signature(sl_idxs: Sequence[int]) -> tuple[str, tuple[str, ...]]:
        sl_cov: Counter[str] = Counter()
        total_w: dict[str, float] = defaultdict(float)
        for k in sl_idxs:
            for tok, w in sl_anchors[k].items():
                sl_cov[tok] += 1
                total_w[tok] += w
        n_sl = len(sl_idxs)
        scored: list[tuple[str, float]] = []
        for tok, w in total_w.items():
            cov_mult = (1.0 + 0.65 * (sl_cov[tok] - 1)) if n_sl >= 2 else 1.0
            scored.append((tok, w * cov_mult))
        scored.sort(key=lambda kv: (-kv[1], kv[0]))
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
        is_root: bool,
    ) -> ProjectNode:
        uniq_sbs = sorted(
            {gid for k in sl_idxs for gid in sublines[k].active_sb_ids},
            key=lambda g: (
                store.block_by_id[g].timestamp if g in store.block_by_id else "",
                g,
            ),
        )
        sig, root_anchors = _synthesize_signature(sl_idxs)
        t0, t1 = _cluster_time_bounds(sl_idxs)
        child_nodes: list[ProjectNode] = []
        if is_root and child_states:
            valid_children = [ch for ch in child_states if len(ch.subline_indices) >= 2]
            if len(valid_children) >= 2:
                for c_idx, ch in enumerate(
                    sorted(
                        valid_children,
                        key=lambda c: (-len(c.active_sb_set), c.subline_indices[0]),
                    )
                ):
                    child_nodes.append(
                        _build_node(
                            f"{node_id}.{c_idx + 1}",
                            ch.subline_indices,
                            (),
                            (),
                            is_root=False,
                        )
                    )
        depth = 3 if child_nodes else 2
        uniq_sb_set = set(uniq_sbs)
        matched_stretches = [
            st for st in visible_stretches if any(gid in uniq_sb_set for gid in st.member_sb_ids)
        ]
        matched_stretches.sort(key=lambda s: (s.occurred_start, s.occurred_end, s.stretch_id))
        node_stretch_ids = tuple(s.stretch_id for s in matched_stretches)
        node_st_set = set(node_stretch_ids)
        node_bridge_ids = tuple(
            lk.link_id
            for lk in visible_links
            if lk.link_kind == "CROSS_SESSION_BRIDGE"
            and lk.stretch_a_id in node_st_set
            and lk.stretch_b_id in node_st_set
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
        )
        if is_root and overview_fn is not None:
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
            is_root=True,
        )
        trees.append(node)
        for sl_id in node.subline_ids:
            sl_to_trees[sl_id].append(tid)
        for gid in node.active_sb_ids:
            sb_to_trees[gid].append(tid)

    # Project `SURFACE2_ANALOGY` links as cross-tree annotations (strictly outside tree clustering).
    stretch_to_trees: dict[str, list[str]] = {}
    for st in visible_stretches:
        t_list: list[str] = []
        for gid in st.member_sb_ids:
            for tid in sb_to_trees.get(gid, ()):
                if tid not in t_list:
                    t_list.append(tid)
        if t_list:
            stretch_to_trees[st.stretch_id] = t_list

    cross_tree_analogies: list[dict[str, Any]] = []
    for lk in visible_links:
        if lk.link_kind != "SURFACE2_ANALOGY":
            continue
        ta = stretch_to_trees.get(lk.stretch_a_id, [])
        tb = stretch_to_trees.get(lk.stretch_b_id, [])
        cross_tree_analogies.append(
            {
                "link_id": lk.link_id,
                "stretch_a_id": lk.stretch_a_id,
                "stretch_b_id": lk.stretch_b_id,
                "tree_a_ids": ta,
                "tree_b_ids": tb,
                "confidence": round(float(lk.confidence), 4),
                "slot_alignment": dict(lk.slot_alignment),
                "rationale": lk.rationale,
                "derived_known_at": lk.derived_known_at,
            }
        )

    max_share = max((t.active_sb_share for t in trees), default=0.0)
    shared_count = sum(1 for tids in sl_to_trees.values() if len(tids) >= 2)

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
        max_tree_share=max_share,
        shared_subline_count=shared_count,
        blocked_merges_capacity=blocked_capacity,
        blocked_merges_csls_cliff=blocked_csls_cliff,
        bridge_edges_injected=bridge_edges_injected,
        cross_tree_analogies=tuple(cross_tree_analogies),
    )


__all__ = [
    "ProjectNode",
    "ProjectTreeConfig",
    "ProjectTreeForest",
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
