"""Path B two-scale spatial geometry for readout and Tree discovery.

Faithful to LCE's original point-cloud geometry (`structure/trajectory.py`):
- Fine scale: SB mutual-kNN graph over unit-normalized embeddings (no global cohesion gate,
  overlapping paths with shared intersection points).
- Coarse scale: Stretch-centroid mutual-kNN graph over closed stretches (+ solo SBs),
  forming cross-session Project Trees without rewritten global summaries.
- Zero LLM calls at build or read time.
"""

from __future__ import annotations

import collections
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class TwoScaleSpace:
    """Two-scale spatial structure over one user's compiled SBs and stretches."""

    sb_adj: dict[str, dict[str, float]]
    unit_of: dict[str, str]
    unit_members: dict[str, list[str]]
    stretch_adj: dict[str, dict[str, float]]
    unit_tree_id: dict[str, int]
    tree_members: dict[int, list[str]]

    def tree_of_sb(self, memory_id: str) -> int | None:
        unit = self.unit_of.get(memory_id)
        if unit is None:
            return None
        return self.unit_tree_id.get(unit)


def mutual_knn(
    ids: Sequence[str],
    vecs: Mapping[str, np.ndarray],
    *,
    k: int,
    min_sim: float,
) -> dict[str, dict[str, float]]:
    """Exact cosine mutual-kNN graph over unit-normalized vectors."""
    valid = [i for i in ids if i in vecs]
    if len(valid) < 2 or k < 1:
        return {}
    mat = np.stack([vecs[i] for i in valid], axis=0)
    sim = mat @ mat.T
    np.fill_diagonal(sim, -1.0)
    topk: dict[str, dict[str, float]] = {}
    for idx, uid in enumerate(valid):
        row = sim[idx]
        cand = np.where(row >= min_sim)[0]
        if len(cand) == 0:
            topk[uid] = {}
            continue
        order = cand[np.argsort(-row[cand])][:k]
        topk[uid] = {valid[int(j)]: float(row[int(j)]) for j in order}

    adj: dict[str, dict[str, float]] = collections.defaultdict(dict)
    for u, nbrs in topk.items():
        for v, sc in nbrs.items():
            if u in topk.get(v, {}):
                w = min(sc, topk[v][u])
                adj[u][v] = w
                adj[v][u] = w
    return dict(adj)


def _components(nodes: Sequence[str], adj: Mapping[str, Mapping[str, float]]) -> list[list[str]]:
    seen: set[str] = set()
    comps: list[list[str]] = []
    for n in nodes:
        if n in seen:
            continue
        stack = [n]
        seen.add(n)
        comp = []
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nb in adj.get(cur, ()):
                if nb not in seen:
                    seen.add(nb)
                    stack.append(nb)
        comps.append(comp)
    return comps


def build_two_scale_space(
    raw_vecs: Mapping[str, Sequence[float] | np.ndarray],
    sb_order: Mapping[str, int],
    threads: Mapping[str, Mapping[str, object]],
    *,
    sb_k: int = 4,
    sb_min_sim: float = 0.68,
    stretch_k: int = 4,
    stretch_min_sim: float = 0.72,
) -> TwoScaleSpace:
    """Build fine SB mKNN + coarse Stretch-centroid Project Trees for one scope."""
    vecs: dict[str, np.ndarray] = {}
    for mid, raw in raw_vecs.items():
        v = np.asarray(raw, dtype=np.float32)
        n = float(np.linalg.norm(v))
        if n > 0.0:
            vecs[mid] = v / n

    ids = sorted(vecs, key=lambda m: (sb_order.get(m, 0), m))
    sb_adj = mutual_knn(ids, vecs, k=sb_k, min_sim=sb_min_sim)

    closed_of: dict[str, str] = {}
    for tid, info in threads.items():
        summary = str(info.get("summary") or "").strip()
        if not summary:
            continue
        for mid in info.get("members") or ():
            if mid in vecs and mid not in closed_of:
                closed_of[mid] = tid

    unit_of: dict[str, str] = {}
    unit_members: dict[str, list[str]] = collections.defaultdict(list)
    for mid in ids:
        u = closed_of.get(mid, f"solo:{mid}")
        unit_of[mid] = u
        unit_members[u].append(mid)

    unit_vecs: dict[str, np.ndarray] = {}
    for u, mids in unit_members.items():
        mids.sort(key=lambda m: (sb_order.get(m, 0), m))
        centroid = np.mean([vecs[m] for m in mids], axis=0)
        n = float(np.linalg.norm(centroid))
        if n > 0.0:
            unit_vecs[u] = centroid / n

    unit_ids = sorted(unit_vecs, key=lambda u: (sb_order.get(unit_members[u][0], 0), u))
    stretch_adj = mutual_knn(unit_ids, unit_vecs, k=stretch_k, min_sim=stretch_min_sim)

    unit_tree_id: dict[str, int] = {}
    tree_members: dict[int, list[str]] = collections.defaultdict(list)
    for cid, comp in enumerate(_components(unit_ids, stretch_adj)):
        comp.sort(key=lambda u: (sb_order.get(unit_members[u][0], 0), u))
        for u in comp:
            unit_tree_id[u] = cid
            tree_members[cid].extend(unit_members[u])
        tree_members[cid].sort(key=lambda m: (sb_order.get(m, 0), m))

    return TwoScaleSpace(
        sb_adj=sb_adj,
        unit_of=unit_of,
        unit_members=dict(unit_members),
        stretch_adj=stretch_adj,
        unit_tree_id=unit_tree_id,
        tree_members=dict(tree_members),
    )


def select_skeleton(
    space: TwoScaleSpace,
    ranked: Sequence[str],
    found: set[str],
    text_len: Callable[[str], int],
    sb_order: Mapping[str, int],
    *,
    char_budget: int,
    tree_seeds: int = 2,
    fine_seeds: int = 5,
    backfill_ranked: bool = False,
    hit_units_first: bool = True,
    unit_header_len: Callable[[str], int] | None = None,
    relevance: Callable[[str], float] | None = None,
) -> list[str]:
    """Select compact SB-only skeleton steps from already-hit stretches and hit Path B Trees.

    Precision-first design (no blind cross-topic noise):
    - Prioritizes remaining SBs inside already-hit stretches (`hit_units_first`) so existing
      timelines become complete without opening unrelated stretches.
    - Expands only within the top `tree_seeds` Path B Project Trees + fine SB mKNN neighbors
      (`backfill_ranked=False` by default, preventing unrelated stretches from flooding budget).
    - Honestly charges `unit_header_len(unit)` against `char_budget` whenever a skeleton step
      opens a stretch not already present in `found`, keeping real prompt growth tightly bounded.
    """
    if char_budget <= 0 or not ranked:
        return []
    mrank = {b: i for i, b in enumerate(ranked)}
    found_ranked = [b for b in ranked if b in found]
    hit_units = {space.unit_of[b] for b in found if b in space.unit_of}
    hit_trees = list(
        dict.fromkeys(
            tid
            for b in found_ranked[:tree_seeds]
            if (tid := space.tree_of_sb(b)) is not None
        )
    )
    fine_nbrs = {v for u in found_ranked[:fine_seeds] for v in space.sb_adj.get(u, ())}
    top_units = {space.unit_of[b] for b in found_ranked[:fine_seeds] if b in space.unit_of}

    cands_list: list[str] = []
    seen_c: set[str] = set(found)
    if hit_units_first:
        for b in ranked:
            if b not in found:
                continue
            u = space.unit_of.get(b)
            if u is None:
                continue
            for m in space.unit_members.get(u, ()):
                if m not in seen_c:
                    cands_list.append(m)
                    seen_c.add(m)
    for tc in hit_trees:
        for m in space.tree_members.get(tc, ()):
            if m not in seen_c:
                cands_list.append(m)
                seen_c.add(m)
    for m in fine_nbrs:
        if m not in seen_c:
            cands_list.append(m)
            seen_c.add(m)

    def sort_key(m: str) -> tuple:
        u = space.unit_of.get(m)
        in_hit = 0 if (hit_units_first and u in hit_units) else 1
        in_near = 0 if (m in fine_nbrs or u in top_units) else 1
        rel = -relevance(m) if relevance is not None else 0.0
        return (in_hit, in_near, rel, mrank.get(m, len(ranked) + 100), sb_order.get(m, 0))

    cands_list.sort(key=sort_key)
    pool = cands_list
    if backfill_ranked:
        pool = cands_list + [b for b in ranked if b not in seen_c]

    chosen: list[str] = []
    used = 0
    opened_units = set(hit_units)
    for b in pool:
        cost = text_len(b)
        if cost <= 0:
            continue
        u = space.unit_of.get(b)
        hdr = 0
        if unit_header_len is not None and u is not None and u not in opened_units:
            hdr = max(0, unit_header_len(u))
        total_cost = cost + hdr
        if used + total_cost > char_budget:
            if hdr > 0:
                continue  # skip heavy new-stretch opener; smaller hit-unit SBs may still fit
            break
        chosen.append(b)
        used += total_cost
        if u is not None:
            opened_units.add(u)
    return chosen


@dataclass(frozen=True, slots=True)
class LogicBridgeCandidate:
    """Cross-domain structural resonance between two SBs in dual-subspace coordinates."""

    left_id: str
    right_id: str
    logic_sim: float
    matter_sim: float
    separation_gain: float


MAX_DISCOVER_NODES = 512


def cross_domain_logic_pairs(
    matter_vecs: Mapping[str, Sequence[float] | np.ndarray],
    logic_vecs: Mapping[str, Sequence[float] | np.ndarray],
    *,
    unit_of: Mapping[str, str] | None = None,
    sb_order: Mapping[str, int] | None = None,
    min_logic_sim: float = 0.40,
    max_matter_sim: float = 0.58,
    top_k: int = 20,
    max_nodes: int = MAX_DISCOVER_NODES,
) -> list[LogicBridgeCandidate]:
    """Find SB pairs with strong alignment in V_logic yet distinct surface domains in V_matter.

    Operationalizes LCE cross-domain underlying-logic discovery (0 LLM calls):
    - Trivial daily SBs have no entry in `logic_vecs` and never enter the candidate pool.
    - When `unit_of` (e.g. `sb_id -> stretch_id`) is given, SBs inside the same stretch/episode
      are skipped so intra-episode continuity never crowds out cross-episode bridges.
    - Pairs sharing the same concrete topic (`matter_sim > max_matter_sim`) are filtered out
      because ordinary `V_matter` retrieval already links them.
    - Caps pairwise scan at `max_nodes` most recent SBs so query-less `/discover` never allocates
      unbounded O(N^2) matrices on the storage thread.
    """
    ids = sorted(i for i in logic_vecs if i in matter_vecs)
    if max_nodes > 0 and len(ids) > max_nodes:
        if sb_order is not None:
            ids = sorted(ids, key=lambda i: (sb_order.get(i, 0), i))[-max_nodes:]
        else:
            ids = ids[-max_nodes:]
        ids.sort()
    if len(ids) < 2 or top_k < 1:
        return []

    def _norm_mat(source: Mapping[str, Sequence[float] | np.ndarray]) -> np.ndarray:
        mat = np.stack([np.asarray(source[i], dtype=np.float32) for i in ids], axis=0)
        norms = np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-12)
        return mat / norms

    l_mat = _norm_mat(logic_vecs)
    m_mat = _norm_mat(matter_vecs)
    l_sim = l_mat @ l_mat.T
    m_sim = m_mat @ m_mat.T

    mask = np.triu((l_sim >= min_logic_sim) & (m_sim <= max_matter_sim), k=1)
    ii, jj = np.nonzero(mask)
    cands: list[LogicBridgeCandidate] = []
    for i_idx, j_idx in zip(ii.tolist(), jj.tolist(), strict=True):
        ua = unit_of.get(ids[i_idx], "") if unit_of is not None else ""
        if ua and unit_of is not None and ua == unit_of.get(ids[j_idx], ""):
            continue
        ls = float(l_sim[i_idx, j_idx])
        ms = float(m_sim[i_idx, j_idx])
        cands.append(
            LogicBridgeCandidate(
                left_id=ids[i_idx],
                right_id=ids[j_idx],
                logic_sim=ls,
                matter_sim=ms,
                separation_gain=ls - ms,
            )
        )
    cands.sort(key=lambda c: (-c.logic_sim, -c.separation_gain, c.left_id, c.right_id))
    return cands[:top_k]
