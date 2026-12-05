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
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True, slots=True)
class TwoScaleSpace:
    """Two-scale spacetime worldline structure over one user's compiled SBs and stretches."""

    sb_adj: dict[str, dict[str, float]]
    unit_of: dict[str, str]
    unit_members: dict[str, list[str]]
    stretch_adj: dict[str, dict[str, float]]
    unit_tree_id: dict[str, int]
    tree_members: dict[int, list[str]]
    unit_parents: dict[str, tuple[str, ...]] = field(default_factory=dict)
    unit_children: dict[str, tuple[str, ...]] = field(default_factory=dict)
    sealed_units: frozenset[str] = frozenset()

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
    stretch_min_sim: float = 0.64,
    sb_parents: Mapping[str, Sequence[str]] | None = None,
    sealed_sbs: set[str] | frozenset[str] = frozenset(),
    causal_min_sim: float = 0.35,
    max_tree_sbs: int = 24,
) -> TwoScaleSpace:
    """Build fine SB mKNN + directed spacetime Stretch Worldline Trees `(v, t)` for one scope.

    Spacetime geometry:
    - Each Stretch/unit is a directed trajectory arc `(v_in -> v_mean -> v_out)` ordered in `t`.
    - Edges point strictly forward in time (`u -> v` with `t_start(u) < t_start(v)`), combining:
      1) explicit Step-1 `after` bridges (`sb_parents`) and Step-2 `origin` resumptions that stay
         above `causal_min_sim`, and
      2) directed exit-to-entry / centroid mutual-kNN continuations in `(v, t)` above
         `stretch_min_sim`.
    - Units containing `sealed_sbs` (explicit forget requests) are sealed capsules: they never
      emit or accept cross-unit worldline edges.
    - Root-coherence gating prevents transitive topic drift from collapsing a long multi-chapter
      history into one giant hairball component, while preserving genuine parallel branches that
      fork from a shared root.
    """
    vecs: dict[str, np.ndarray] = {}
    for mid, raw in raw_vecs.items():
        v = np.asarray(raw, dtype=np.float32)
        n = float(np.linalg.norm(v))
        if n > 0.0:
            vecs[mid] = v / n

    ids = sorted(vecs, key=lambda m: (sb_order.get(m, 0), m))
    live_ids = [m for m in ids if m not in sealed_sbs]
    sb_adj = mutual_knn(live_ids, vecs, k=sb_k, min_sim=sb_min_sim)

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

    sealed_units: set[str] = set()
    unit_vecs: dict[str, np.ndarray] = {}
    unit_in_vecs: dict[str, np.ndarray] = {}
    unit_out_vecs: dict[str, np.ndarray] = {}
    for u, mids in unit_members.items():
        mids.sort(key=lambda m: (sb_order.get(m, 0), m))
        if any(m in sealed_sbs for m in mids):
            sealed_units.add(u)
        centroid = np.mean([vecs[m] for m in mids], axis=0)
        n = float(np.linalg.norm(centroid))
        if n > 0.0:
            unit_vecs[u] = centroid / n
            unit_in_vecs[u] = vecs[mids[0]]
            unit_out_vecs[u] = vecs[mids[-1]]

    unit_ids = sorted(unit_vecs, key=lambda u: (sb_order.get(unit_members[u][0], 0), u))
    unit_pos = {u: idx for idx, u in enumerate(unit_ids)}
    live_units = [u for u in unit_ids if u not in sealed_units]

    def _traj_sim(u_early: str, u_late: str) -> float:
        c_sim = float(unit_vecs[u_early] @ unit_vecs[u_late])
        io_sim = float(unit_out_vecs[u_early] @ unit_in_vecs[u_late])
        return max(c_sim, io_sim)

    # 1. Explicit causal worldline bridges (Step-1 `sb_parents` + Step-2 `origin`), strictly forward
    causal_edges: dict[tuple[str, str], float] = {}
    if sb_parents is not None:
        for child_sb, p_list in sb_parents.items():
            if child_sb not in unit_of or child_sb in sealed_sbs:
                continue
            v_unit = unit_of[child_sb]
            if v_unit in sealed_units or v_unit not in unit_pos:
                continue
            for parent_sb in p_list:
                if parent_sb not in unit_of or parent_sb in sealed_sbs:
                    continue
                u_unit = unit_of[parent_sb]
                if u_unit == v_unit or u_unit in sealed_units or u_unit not in unit_pos:
                    continue
                if unit_pos[u_unit] >= unit_pos[v_unit]:
                    continue
                sb_sim = float(vecs[parent_sb] @ vecs[child_sb])
                tr_sim = _traj_sim(u_unit, v_unit)
                best_sim = max(sb_sim, tr_sim)
                if best_sim >= causal_min_sim:
                    causal_edges[(u_unit, v_unit)] = max(
                        causal_edges.get((u_unit, v_unit), 0.0), min(1.0, best_sim + 0.08)
                    )

    for tid, info in threads.items():
        orig = info.get("origin")
        if not isinstance(orig, dict):
            continue
        frm = str(orig.get("thread") or "")
        if (
            not frm
            or frm == tid
            or frm not in unit_pos
            or tid not in unit_pos
            or frm in sealed_units
            or tid in sealed_units
            or unit_pos[frm] >= unit_pos[tid]
        ):
            continue
        tr_sim = _traj_sim(frm, tid)
        if tr_sim >= causal_min_sim:
            causal_edges[(frm, tid)] = max(
                causal_edges.get((frm, tid), 0.0), min(1.0, tr_sim + 0.08)
            )

    has_causal_parent = {v for (_, v) in causal_edges}

    # 2. Directed forward/backward trajectory mutual-kNN in (v, t) for units lacking causal origin
    #    (never serializes two explicit parallel sibling branches that forked from an earlier root).
    fwd_top: dict[str, dict[str, float]] = {}
    bwd_top: dict[str, dict[str, float]] = {}
    if len(live_units) >= 2 and stretch_k >= 1:
        fwd_cands: dict[str, list[tuple[float, str]]] = collections.defaultdict(list)
        bwd_cands: dict[str, list[tuple[float, str]]] = collections.defaultdict(list)
        for i, u in enumerate(live_units):
            for v in live_units[i + 1 :]:
                sc = _traj_sim(u, v)
                if sc >= stretch_min_sim:
                    fwd_cands[u].append((sc, v))
                    bwd_cands[v].append((sc, u))
        for u, cs in fwd_cands.items():
            cs.sort(key=lambda x: (-x[0], unit_pos[x[1]]))
            fwd_top[u] = {v: sc for sc, v in cs[:stretch_k]}
        for v, cs in bwd_cands.items():
            cs.sort(key=lambda x: (-x[0], -unit_pos[x[1]]))
            bwd_top[v] = {u: sc for sc, u in cs[:stretch_k]}

    directed_edges: dict[tuple[str, str], float] = dict(causal_edges)
    for u, nbrs in fwd_top.items():
        for v, sc in nbrs.items():
            if v not in has_causal_parent and u in bwd_top.get(v, {}):
                directed_edges[(u, v)] = max(directed_edges.get((u, v), 0.0), sc)

    stretch_adj: dict[str, dict[str, float]] = collections.defaultdict(dict)
    parents_map: dict[str, list[tuple[float, str]]] = collections.defaultdict(list)
    children_map: dict[str, list[tuple[float, str]]] = collections.defaultdict(list)
    for (u, v), w in directed_edges.items():
        stretch_adj[u][v] = w
        stretch_adj[v][u] = w
        parents_map[v].append((w, u))
        children_map[u].append((w, v))

    unit_parents: dict[str, tuple[str, ...]] = {
        v: tuple(u for _, u in sorted(ps, key=lambda x: (-x[0], unit_pos[x[1]])))
        for v, ps in parents_map.items()
    }
    unit_children: dict[str, tuple[str, ...]] = {
        u: tuple(v for _, v in sorted(cs, key=lambda x: (-x[0], unit_pos[x[1]])))
        for u, cs in children_map.items()
    }

    # 3. Grow coherence-gated Worldline Trees forward in time (preserving parallel forks from a
    #    shared root while preventing multi-chapter drift from creating 50-SB hairballs).
    unit_tree_id: dict[str, int] = {}
    tree_root_vec: dict[int, np.ndarray] = {}
    tree_sb_count: dict[int, int] = collections.defaultdict(int)
    tree_members: dict[int, list[str]] = collections.defaultdict(list)
    root_floor = max(causal_min_sim, min(0.45, stretch_min_sim - 0.12))
    next_tid = 0

    for u in unit_ids:
        u_len = len(unit_members[u])
        assigned: int | None = None
        if u not in sealed_units and u in parents_map:
            for _, p in sorted(parents_map[u], key=lambda x: (-x[0], unit_pos[x[1]])):
                cand_t = unit_tree_id.get(p)
                if cand_t is None:
                    continue
                if max_tree_sbs > 0 and tree_sb_count[cand_t] + u_len > max_tree_sbs:
                    continue
                if float(unit_vecs[u] @ tree_root_vec[cand_t]) < root_floor:
                    continue
                assigned = cand_t
                break
        if assigned is None:
            assigned = next_tid
            next_tid += 1
            tree_root_vec[assigned] = unit_vecs[u]
        unit_tree_id[u] = assigned
        tree_sb_count[assigned] += u_len
        tree_members[assigned].extend(unit_members[u])

    for cid in tree_members:
        tree_members[cid].sort(key=lambda m: (sb_order.get(m, 0), m))

    return TwoScaleSpace(
        sb_adj=sb_adj,
        unit_of=unit_of,
        unit_members=dict(unit_members),
        stretch_adj=dict(stretch_adj),
        unit_tree_id=unit_tree_id,
        tree_members=dict(tree_members),
        unit_parents=unit_parents,
        unit_children=unit_children,
        sealed_units=frozenset(sealed_units),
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
    hit_units = {
        space.unit_of[b]
        for b in found
        if b in space.unit_of and space.unit_of[b] not in space.sealed_units
    }
    seed_units = [
        space.unit_of[b]
        for b in found_ranked[:tree_seeds]
        if b in space.unit_of and space.unit_of[b] not in space.sealed_units
    ]
    hit_trees = list(
        dict.fromkeys(
            tid
            for b in found_ranked[:tree_seeds]
            if b in space.unit_of
            and space.unit_of[b] not in space.sealed_units
            and (tid := space.tree_of_sb(b)) is not None
        )
    )
    # Local 2-hop worldline cone around seed units (up to roots, down sibling branches)
    cone_units: set[str] = set(seed_units)
    for su in seed_units:
        anc1 = set(space.unit_parents.get(su, ()))
        anc2 = {p2 for p1 in anc1 for p2 in space.unit_parents.get(p1, ())}
        roots = {su, *anc1, *anc2}
        cone_units |= roots
        desc1 = {c1 for r in roots for c1 in space.unit_children.get(r, ())}
        desc2 = {c2 for c1 in desc1 for c2 in space.unit_children.get(c1, ())}
        cone_units |= desc1 | desc2
    cone_units -= space.sealed_units

    fine_nbrs = {
        v
        for u in found_ranked[:fine_seeds]
        for v in space.sb_adj.get(u, ())
        if space.unit_of.get(v) not in space.sealed_units
    }
    top_units = {
        space.unit_of[b]
        for b in found_ranked[:fine_seeds]
        if b in space.unit_of and space.unit_of[b] not in space.sealed_units
    }

    max_seed_rel = (
        max((relevance(b) for b in found_ranked[: max(1, tree_seeds)]), default=0.0)
        if relevance is not None
        else 0.0
    )
    rel_floor = 0.45 * max_seed_rel if max_seed_rel > 0.0 else 0.0

    cands_list: list[str] = []
    seen_c: set[str] = set(found)
    if hit_units_first:
        for b in ranked:
            if b not in found:
                continue
            u = space.unit_of.get(b)
            if u is None or u in space.sealed_units:
                continue
            for m in space.unit_members.get(u, ()):
                if m not in seen_c:
                    cands_list.append(m)
                    seen_c.add(m)
    for tc in hit_trees:
        for m in space.tree_members.get(tc, ()):
            u_m = space.unit_of.get(m)
            if m in seen_c or u_m in space.sealed_units:
                continue
            if cone_units and u_m not in cone_units:
                continue
            if relevance is not None and rel_floor > 0.0 and relevance(m) < rel_floor:
                continue
            cands_list.append(m)
            seen_c.add(m)
    for m in fine_nbrs:
        if m not in seen_c:
            if relevance is not None and rel_floor > 0.0 and relevance(m) < rel_floor:
                continue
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


def cross_domain_logic_pairs(
    matter_vecs: Mapping[str, Sequence[float] | np.ndarray],
    logic_vecs: Mapping[str, Sequence[float] | np.ndarray],
    *,
    unit_of: Mapping[str, str] | None = None,
    min_logic_sim: float = 0.40,
    max_matter_sim: float = 0.58,
    top_k: int = 20,
) -> list[LogicBridgeCandidate]:
    """Find SB pairs with strong alignment in V_logic yet distinct surface domains in V_matter.

    Operationalizes LCE cross-domain underlying-logic discovery (0 LLM calls):
    - Trivial daily SBs have no entry in `logic_vecs` and never enter the candidate pool.
    - When `unit_of` (e.g. `sb_id -> stretch_id`) is given, SBs inside the same stretch/episode
      are skipped so intra-episode continuity never crowds out cross-episode bridges.
    - Pairs sharing the same concrete topic (`matter_sim > max_matter_sim`) are filtered out
      because ordinary `V_matter` retrieval already links them.
    """
    ids = sorted(i for i in logic_vecs if i in matter_vecs)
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

    cands: list[LogicBridgeCandidate] = []
    n = len(ids)
    for i in range(n):
        ua = unit_of.get(ids[i], "") if unit_of is not None else ""
        for j in range(i + 1, n):
            if ua and unit_of is not None and ua == unit_of.get(ids[j], ""):
                continue
            ls = float(l_sim[i, j])
            ms = float(m_sim[i, j])
            if ls >= min_logic_sim and ms <= max_matter_sim:
                cands.append(
                    LogicBridgeCandidate(
                        left_id=ids[i],
                        right_id=ids[j],
                        logic_sim=ls,
                        matter_sim=ms,
                        separation_gain=ls - ms,
                    )
                )
    cands.sort(key=lambda c: (-c.logic_sim, -c.separation_gain, c.left_id, c.right_id))
    return cands[:top_k]
