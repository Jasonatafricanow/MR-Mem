"""Dual-Timeline (occurred_at x known_at) A4-R Spatiotemporal Reconnection & 5D Pareto Convergence.

Key mechanisms:
1. IDF-Decoupled Matter Affinity (V_matter): combines dense cosine with corpus-IDF anchor cosine.
2. Time-Cone Directional Reciprocal CSLS Mutual-kNN: prevents same-timestamp peers from starving
   longitudinal predecessor/successor neighbor slots.
3. A + B <- C Retroactive Drift Bridge Reconnection: reconnects drifted nodes across sessions
   with derived_known_at = C.known_at and Hasse shortcut pruning.
4. Off-Diagonal Bitemporal Wedge (occurred_at << known_at): visibility gated by known_at <= cutoff,
   edges oriented strictly by occurred_at partial order (0 causal inversions, 0 hindsight leaks).
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict, deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import numpy as np

from mr_mem_aml.truespan.engine import tokenize_mixed


def parse_iso_utc(ts: str | None) -> datetime | None:
    if not ts or not str(ts).strip():
        return None
    s = str(ts).strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


@dataclass(frozen=True)
class BitemporalBlock:
    block_id: str
    text: str
    domain: str = "work"
    session_id: str = "S1"
    state_id: str = ""
    raw_span_ids: tuple[str, ...] = ()
    occurred_start: str | None = (
        None  # None => Temporal UNKNOWN (e.g. T1/T2 shuffled or undated chat)
    )
    occurred_end: str | None = None
    known_at: str = "2026-01-01T00:00:00Z"
    derived_known_at: str | None = None
    explicit_after: tuple[str, ...] = ()
    updates: tuple[str, ...] = ()
    contradicts: tuple[str, ...] = ()
    forgets: tuple[str, ...] = ()
    facets: tuple[str, ...] = ()
    standing: bool = False

    @property
    def effective_state_id(self) -> str:
        return self.state_id or f"{self.block_id}@v1"

    @property
    def effective_derived_known_at(self) -> str:
        return self.derived_known_at or self.known_at


@dataclass(frozen=True)
class AuthorityProfile:
    """5-Dimensional Non-Weighted Evidence Profile (`LCE_DECENTRALIZED_CONVERGENCE_V1`)."""

    independent_support: int
    reciprocal_support: int
    context_support: int
    derivation_stability: int
    contradiction_pressure: int

    def meets_floors(
        self, *, min_independent: int = 2, min_reciprocal: int = 1,
        min_context: int = 1, min_stability: int = 1, max_contradiction: int = 0,
    ) -> bool:
        return (
            self.independent_support >= min_independent
            and self.reciprocal_support >= min_reciprocal
            and self.context_support >= min_context
            and self.derivation_stability >= min_stability
            and self.contradiction_pressure <= max_contradiction
        )

    def dominates(self, other: AuthorityProfile) -> bool:
        ge_all = (
            self.independent_support >= other.independent_support
            and self.reciprocal_support >= other.reciprocal_support
            and self.context_support >= other.context_support
            and self.derivation_stability >= other.derivation_stability
            and self.contradiction_pressure <= other.contradiction_pressure
        )
        strict_one = (
            self.independent_support > other.independent_support
            or self.reciprocal_support > other.reciprocal_support
            or self.context_support > other.context_support
            or self.derivation_stability > other.derivation_stability
            or self.contradiction_pressure < other.contradiction_pressure
        )
        return ge_all and strict_one


def pareto_admit_and_converge(
    candidates: Sequence[tuple[str, AuthorityProfile]], *,
    min_independent: int = 2, min_reciprocal: int = 1, min_context: int = 1, min_stability: int = 1,
) -> dict[str, Any]:
    eligible = [
        (cid, prof) for cid, prof in candidates
        if prof.meets_floors(
            min_independent=min_independent, min_reciprocal=min_reciprocal,
            min_context=min_context, min_stability=min_stability,
        )
    ]
    if not eligible:
        return {"status": "UNRESOLVED", "winner": None, "undominated": []}
    undominated = [
        (cid_a, prof_a) for cid_a, prof_a in eligible
        if not any(prof_b.dominates(prof_a) for cid_b, prof_b in eligible if cid_b != cid_a)
    ]
    if len(undominated) == 1:
        return {"status": "CONVERGED", "winner": undominated[0][0], "undominated": [undominated[0][0]]}
    return {"status": "UNRESOLVED", "winner": None, "undominated": [c for c, _ in undominated]}


@dataclass(frozen=True)
class LineTrajectory:
    line_id: str
    block_ids: tuple[str, ...]
    is_directed: bool
    domain_hint: str
    edge_cosines: tuple[float, ...]
    head_tail_cosine: float
    temporal_span_days: float | None
    authority: AuthorityProfile
    derived_known_at: str


@dataclass(frozen=True)
class A4RConfig:
    k: int = 3
    min_affinity: float = 0.14
    min_csls: float = 0.03
    idf_anchor_weight: float = 0.45  # Blends corpus-IDF entity anchor cosine with dense V_matter cosine
    center_dense_cone: bool = True  # All-but-the-Top isotropy centering on multi-topic stores (n >= 8)
    max_incremental_parents: int = 1  # LCE_TRAJECTORY_RUNTIME_V1 §4: no conjunctive rejoin on vector edges
    max_auto_children: int = 1  # Prevent noisy 1-to-many fan-out unless linked via `explicit_after`
    enable_bridge_reconnection: bool = True
    min_line_nodes: int = 3
    max_path_nodes: int = 16
    min_independent_support: int = 2
    min_reciprocal_support: int = 1
    edge_selection_mode: str = "continuous_tau_cone"  # "legacy_topk" | "continuous_tau_cone"
    cross_session_tau_edge: float = 0.36
    cross_session_rel_cliff: float = 0.88
    intra_session_max_step_links: int = 1


@dataclass(frozen=True)
class BitemporalSnapshotResult:
    known_cutoff: str
    visible_raw_blocks: tuple[BitemporalBlock, ...]
    folded_active_blocks: tuple[BitemporalBlock, ...]
    directed_edges: tuple[tuple[str, str, float], ...]
    undirected_mutual_edges: tuple[tuple[str, str, float], ...]
    bridged_reconnections: tuple[
        tuple[str, str, str], ...
    ]  # Triples (A, B, C) where C bridged drifted A -> B!
    mature_lines: tuple[LineTrajectory, ...]
    all_chains: tuple[LineTrajectory, ...]
    max_line_node_share: float
    bitemporal_wedge_edges: tuple[tuple[str, str], ...]
    causal_inversions: int


def _raw_evidence_component_count(blocks: Sequence[BitemporalBlock]) -> int:
    if not blocks:
        return 0
    adj: dict[int, set[int]] = {i: set() for i in range(len(blocks))}
    span_owners: dict[str, list[int]] = defaultdict(list)
    for idx, b in enumerate(blocks):
        sids = b.raw_span_ids or (f"__synthetic_raw_{b.block_id}",)
        for sid in sids:
            for prev in span_owners[sid]:
                adj[idx].add(prev)
                adj[prev].add(idx)
            span_owners[sid].append(idx)
    visited: set[int] = set()
    comps = 0
    for i in range(len(blocks)):
        if i in visited:
            continue
        comps += 1
        q = deque([i])
        visited.add(i)
        while q:
            cur = q.popleft()
            for nb in adj[cur]:
                if nb not in visited:
                    visited.add(nb)
                    q.append(nb)
    return comps


_BOILERPLATE_PREFIX_RE = re.compile(r"^([^：:\n]{3,24}[：:])\s*")
_CONCRETE_IDENT_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:[A-Za-z][A-Za-z0-9]*(?:[-_][A-Za-z0-9]+)+|[A-Za-z][a-z]+[A-Z][A-Za-z0-9]*"
    r"|[A-Za-z0-9_-]+\.(?:py|ts|tsx|js|jsx|go|rs|md|yml|yaml|json|sql|sqlite|sh|toml|env|cfg|ini|csv))(?!\w)"
)


def _strip_boilerplate_prefixes(texts: Sequence[str], session_ids: Sequence[str]) -> list[str]:
    """Strip corpus-repeated non-identifier colon headers (e.g. compiler wrappers) before IDF scoring."""
    n_sess = len({s for s in session_ids if s})
    if len(texts) < 8 or n_sess < 6:
        return list(texts)
    pref_sess: dict[str, set[str]] = defaultdict(set)
    pref_cnt: Counter[str] = Counter()
    parsed: list[tuple[str | None, str]] = []
    for t, sid in zip(texts, session_ids, strict=True):
        m = _BOILERPLATE_PREFIX_RE.match(t)
        if m and not _CONCRETE_IDENT_RE.search(m.group(1)):
            p = m.group(1)
            parsed.append((p, t[m.end() :].strip()))
            pref_cnt[p] += 1
            if sid:
                pref_sess[p].add(sid)
        else:
            parsed.append((None, t))
    min_sess = max(6, int(0.08 * n_sess))
    bad = {p for p, ss in pref_sess.items() if pref_cnt[p] >= 8 and len(ss) >= min_sess}
    if not bad:
        return list(texts)
    return [rest if (p in bad and rest) else (rest if p is None else p + rest) for p, rest in parsed]


def _disjoint_concrete_ident_mask(texts: Sequence[str], session_ids: Sequence[str]) -> np.ndarray:
    """True for pairs carrying non-empty, completely disjoint rare concrete repo/code/component identifiers."""
    n = len(texts)
    mask = np.zeros((n, n), dtype=bool)
    if n < 8:
        return mask
    raw_sets = [{m.group(0).lower() for m in _CONCRETE_IDENT_RE.finditer(t)} for t in texts]
    ident_sess: dict[str, set[str]] = defaultdict(set)
    for idents, sid in zip(raw_sets, session_ids, strict=True):
        for w in idents:
            ident_sess[w].add(sid or "")
    n_sess = max(1, len({s for s in session_ids if s}))
    max_sess = max(4, int(0.15 * n_sess))
    rare_sets = [{w for w in s if len(ident_sess[w]) <= max_sess} for s in raw_sets]
    for i in range(n):
        si = rare_sets[i]
        if not si:
            continue
        for j in range(i + 1, n):
            sj = rare_sets[j]
            if sj and si.isdisjoint(sj):
                mask[i, j] = mask[j, i] = True
    return mask


def _same_session_mask(session_ids: Sequence[str]) -> np.ndarray:
    n = len(session_ids)
    same = np.zeros((n, n), dtype=bool)
    groups: dict[str, list[int]] = defaultdict(list)
    for idx_s, sid in enumerate(session_ids):
        if sid:
            groups[sid].append(idx_s)
    for idxs in groups.values():
        if len(idxs) > 1:
            arr = np.array(idxs, dtype=np.int32)
            same[np.ix_(arr, arr)] = True
    return same


def _idf_matter_cosine_matrix(texts: Sequence[str]) -> np.ndarray:
    """
    Corpus-IDF weighted 2+-char anchor TF-IDF cosine matrix.
    Naturally suppresses high-DF meta-reasoning verbs shared across domains (`静默/外推/约束/证伪`)
    while amplifying domain-specific concrete matter anchors
    (`代码/模块/耦合`, `电网/晶圆/土地`, `因子/流动性/回撤`).
    """
    n = len(texts)
    if n == 0:
        return np.zeros((0, 0), dtype=np.float32)
    doc_toks: list[Counter[str]] = []
    df: Counter[str] = Counter()
    for t in texts:
        # Keep >= 2-char bigrams/identifiers (excluding auxiliary ~stem tokens so L2 norm stays balanced)
        toks = [w for w in tokenize_mixed(t) if len(w) >= 2 and not w.startswith("~")]
        tf = Counter(toks)
        doc_toks.append(tf)
        for w in tf:
            df[w] += 1
    # Sub-linear TF * sharpened IDF (zeroing out words in >45% of corpus when n >= 8)
    max_df = max(2, int(0.42 * n)) if n >= 8 else n + 1
    kept_words = [w for w, freq in df.items() if freq <= max_df]
    vocab = {w: idx for idx, w in enumerate(kept_words)}
    if not vocab:
        vocab = {w: idx for idx, w in enumerate(df.keys())}
    mat = np.zeros((n, len(vocab)), dtype=np.float32)
    for i, tf in enumerate(doc_toks):
        for w, cnt in tf.items():
            col = vocab.get(w)
            if col is not None:
                idf = math.log(1.0 + (n + 1.0) / (df[w] + 0.5)) ** 1.5
                mat[i, col] = (1.0 + math.log(cnt)) * idf
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    mat /= np.maximum(norms, 1e-8)
    return np.clip(mat @ mat.T, 0.0, 1.0)


class BitemporalA4RRuntime:
    """Bitemporal (occurred_at x known_at) Mutual-kNN CSLS Trajectory Runtime."""

    def __init__(
        self,
        encode_matter_fn: Callable[[list[str]], np.ndarray],
        config: A4RConfig | None = None,
    ) -> None:
        self.encode_matter_fn = encode_matter_fn
        self.config = config or A4RConfig()
        self._blocks: list[BitemporalBlock] = []

    def add_blocks(self, blocks: Sequence[BitemporalBlock]) -> None:
        existing = {b.block_id for b in self._blocks}
        for b in blocks:
            if b.block_id not in existing:
                self._blocks.append(b)
                existing.add(b.block_id)

    @staticmethod
    def precedes_occurred(left: BitemporalBlock, right: BitemporalBlock) -> bool:
        l_start = parse_iso_utc(left.occurred_start)
        l_end = parse_iso_utc(left.occurred_end or left.occurred_start)
        r_start = parse_iso_utc(right.occurred_start)
        if l_start is None or l_end is None or r_start is None:
            return False
        return l_start < r_start and l_end <= r_start

    def visible_and_folded_at(
        self, known_cutoff: str
    ) -> tuple[list[BitemporalBlock], list[BitemporalBlock]]:
        cutoff_dt = parse_iso_utc(known_cutoff)
        if cutoff_dt is None:
            raise ValueError(f"Invalid known_cutoff: {known_cutoff!r}")

        visible: list[BitemporalBlock] = []
        for b in self._blocks:
            k_dt = parse_iso_utc(b.known_at)
            dk_dt = parse_iso_utc(b.effective_derived_known_at)
            if k_dt is not None and dk_dt is not None and k_dt <= cutoff_dt and dk_dt <= cutoff_dt:
                visible.append(b)

        vis_by_id = {b.block_id: b for b in visible}
        forgotten_ids: set[str] = set()
        for b in visible:
            if b.forgets:
                forgotten_ids.add(b.block_id)
                for fid in b.forgets:
                    if fid == "SELF":
                        forgotten_ids.add(b.block_id)
                    else:
                        forgotten_ids.add(fid)

        surviving = [b for b in visible if b.block_id not in forgotten_ids]
        surv_ids = {b.block_id for b in surviving}

        updated_by: dict[str, list[str]] = defaultdict(list)
        for b in surviving:
            for uid in b.updates:
                if uid in surv_ids and uid != b.block_id:
                    updated_by[uid].append(b.block_id)

        folded: list[BitemporalBlock] = []
        for b in surviving:
            if updated_by.get(b.block_id):
                continue
            anc_ids: set[str] = set()
            q = deque(uid for uid in b.updates if uid in surv_ids)
            while q:
                cur = q.popleft()
                if cur in anc_ids:
                    continue
                anc_ids.add(cur)
                for p_uid in vis_by_id[cur].updates:
                    if p_uid in surv_ids and p_uid not in anc_ids:
                        q.append(p_uid)
            if not anc_ids:
                folded.append(b)
            else:
                merged_after = tuple(
                    dict.fromkeys(
                        aid
                        for aid in (
                            [x for anc in sorted(anc_ids) for x in vis_by_id[anc].explicit_after]
                            + list(b.explicit_after)
                        )
                        if aid not in anc_ids and aid != b.block_id and aid in surv_ids
                    )
                )
                merged_spans = tuple(
                    dict.fromkeys(
                        sid
                        for sid in (
                            [s for anc in sorted(anc_ids) for s in vis_by_id[anc].raw_span_ids]
                            + list(b.raw_span_ids)
                        )
                    )
                )
                folded.append(
                    BitemporalBlock(
                        block_id=b.block_id, text=b.text, domain=b.domain, session_id=b.session_id,
                        state_id=f"{b.block_id}@folded_{len(anc_ids) + 1}", raw_span_ids=merged_spans,
                        occurred_start=b.occurred_start, occurred_end=b.occurred_end,
                        known_at=b.known_at, derived_known_at=b.effective_derived_known_at,
                        explicit_after=merged_after, updates=(), forgets=(),
                        facets=b.facets, standing=b.standing,
                    )
                )
        return visible, folded

    def _compute_csls_matrix(self, aff_mat: np.ndarray, k: int) -> np.ndarray:
        n = aff_mat.shape[0]
        eff_k = max(1, min(k, n - 1))
        no_diag = aff_mat.copy()
        np.fill_diagonal(no_diag, -2.0)
        mean_knn = np.zeros(n, dtype=np.float32)
        for i in range(n):
            top_v = np.sort(no_diag[i])[::-1][:eff_k]
            mean_knn[i] = float(np.mean(np.maximum(top_v, 0.0)))
        csls = 2.0 * aff_mat - 0.5 * (mean_knn[:, None] + mean_knn[None, :])
        np.fill_diagonal(csls, -9.0)
        return csls

    def _directional_and_undirected_mutual_edges(
        self,
        folded: Sequence[BitemporalBlock],
        aff_mat: np.ndarray,
        k: int,
    ) -> tuple[set[tuple[int, int]], set[tuple[int, int]], list[tuple[int, int, int]]]:
        """
        Vectorized Time-Cone Mutual Edge Discovery:
        - `legacy_topk`: Fixed-k forward/backward time-cone mutual-kNN (regression parity).
        - `continuous_tau_cone`: Unbounded-K hierarchical time-cone separating intra-session
          continuity from cross-session relative-cliff mutual time-cones (zero Top-K cap).
        """
        n = len(folded)
        if n <= 1:
            return set(), set(), []
        csls = self._compute_csls_matrix(aff_mat, k)

        # Precompute float64 epoch timestamps once (eliminates O(N^2) ISO datetime parsing!)
        t_start = np.full(n, np.nan, dtype=np.float64)
        t_end = np.full(n, np.nan, dtype=np.float64)
        has_time = np.zeros(n, dtype=bool)
        for i, b in enumerate(folded):
            dt_s = parse_iso_utc(b.occurred_start)
            if dt_s is not None:
                dt_e = parse_iso_utc(b.occurred_end or b.occurred_start) or dt_s
                t_start[i] = dt_s.timestamp()
                t_end[i] = dt_e.timestamp()
                has_time[i] = True

        # precedes[i, j] iff has_time[i] & has_time[j] & t_start[i] < t_start[j]
        # and t_end[i] <= t_start[j]
        valid_time_pair = has_time[:, None] & has_time[None, :]
        precedes = (
            valid_time_pair
            & (t_start[:, None] < t_start[None, :])
            & (t_end[:, None] <= t_start[None, :])
        )
        np.fill_diagonal(precedes, False)

        dir_mutual: set[tuple[int, int]] = set()
        undir_mutual: set[tuple[int, int]] = set()

        if self.config.edge_selection_mode == "continuous_tau_cone":
            same_sess = _same_session_mask([b.session_id or "" for b in folded])
            cross_sess = ~same_sess
            np.fill_diagonal(cross_sess, False)

            tau_e = self.config.cross_session_tau_edge
            rel_c = self.config.cross_session_rel_cliff
            cross_elig = precedes & cross_sess & (aff_mat >= tau_e) & (csls >= self.config.min_csls)
            cross_csls = np.where(cross_elig, csls, -9.0)
            max_fwd_csls = np.max(cross_csls, axis=1)
            max_back_csls = np.max(cross_csls, axis=0)
            fwd_thr = np.where(max_fwd_csls >= 0.0, rel_c * max_fwd_csls, max_fwd_csls / max(rel_c, 1e-6))
            back_thr = np.where(max_back_csls >= 0.0, rel_c * max_back_csls, max_back_csls / max(rel_c, 1e-6))
            us, vs = np.where(cross_elig & (csls >= fwd_thr[:, None]) & (csls >= back_thr[None, :]))
            for u, v in zip(us.tolist(), vs.tolist(), strict=True):
                dir_mutual.add((u, v))

            if max(0, int(self.config.intra_session_max_step_links)) > 0:
                intra_elig = (
                    precedes & same_sess & (aff_mat >= self.config.min_affinity) & (csls >= self.config.min_csls)
                )
                for i in range(n):
                    if not has_time[i]:
                        continue
                    f_js = np.where(intra_elig[i])[0]
                    if f_js.size > 0:
                        best_j = int(f_js[np.argmax(csls[i, f_js])])
                        b_is = np.where(intra_elig[:, best_j])[0]
                        if b_is.size > 0 and int(b_is[np.argmax(csls[b_is, best_j])]) == i:
                            dir_mutual.add((i, best_j))

            undir_mask = (~has_time[:, None]) & (~has_time[None, :]) & (aff_mat >= tau_e) & (csls >= self.config.min_csls)
            np.fill_diagonal(undir_mask, False)
            if np.any(undir_mask):
                u_scores = np.where(undir_mask, aff_mat, -1.0)
                u_max = np.max(u_scores, axis=1)
                u_pass = undir_mask & (aff_mat >= np.maximum(tau_e, rel_c * u_max[:, None]))
                u_mut = u_pass & u_pass.T
                ui, uj = np.where(np.triu(u_mut, k=1))
                for i, j in zip(ui.tolist(), uj.tolist(), strict=True):
                    undir_mutual.add((i, j))
        else:
            # Vectorized legacy_topk mode (exact parity with original fixed-k mutual-kNN)
            elig_dir = (
                precedes & (aff_mat >= self.config.min_affinity) & (csls >= self.config.min_csls)
            )
            fwd_topk: list[set[int]] = [set() for _ in range(n)]
            back_topk: list[set[int]] = [set() for _ in range(n)]
            undir_topk: list[set[int]] = [set() for _ in range(n)]
            undir_elig = (
                (~has_time[:, None])
                & (~has_time[None, :])
                & (aff_mat >= self.config.min_affinity)
                & (csls >= self.config.min_csls)
            )
            np.fill_diagonal(undir_elig, False)

            for i in range(n):
                if has_time[i]:
                    f_js = np.where(elig_dir[i])[0]
                    if f_js.size > 0:
                        order = f_js[np.argsort(-csls[i, f_js])[:k]]
                        fwd_topk[i] = set(order.tolist())
                    b_js = np.where(elig_dir[:, i])[0]
                    if b_js.size > 0:
                        order = b_js[np.argsort(-csls[b_js, i])[:k]]
                        back_topk[i] = set(order.tolist())
                else:
                    u_js = np.where(undir_elig[i])[0]
                    if u_js.size > 0:
                        order = u_js[np.argsort(-csls[i, u_js])[:k]]
                        undir_topk[i] = set(order.tolist())

            for u in range(n):
                for v in fwd_topk[u]:
                    if u in back_topk[v]:
                        dir_mutual.add((u, v))
            for i in range(n):
                for j in undir_topk[i]:
                    if i < j and i in undir_topk[j]:
                        undir_mutual.add((i, j))

        # A + B <- C Retroactive Prefix Bridge Reconnection (cross-session, fan-in bounded)
        bridges: list[tuple[int, int, int]] = []
        if self.config.enable_bridge_reconnection:
            parents_of: dict[int, list[int]] = defaultdict(list)
            for u, v in dir_mutual:
                parents_of[v].append(u)
            bridge_cap = (
                max(k, 6) if self.config.edge_selection_mode == "continuous_tau_cone" else k
            )
            for c, pars in list(parents_of.items()):
                if len(pars) < 2:
                    continue
                if len(pars) > bridge_cap:
                    pars = sorted(pars, key=lambda p: -float(aff_mat[p, c]))[:bridge_cap]
                c_sid = folded[c].session_id
                for pa in pars:
                    for pb in pars:
                        if pa != pb and bool(precedes[pa, pb]) and (pa, pb) not in dir_mutual:
                            a_sid, b_sid = folded[pa].session_id, folded[pb].session_id
                            if a_sid and b_sid and c_sid and (a_sid == b_sid == c_sid):
                                continue
                            min_bridge_aff = (
                                self.config.cross_session_tau_edge * 1.05
                                if self.config.edge_selection_mode == "continuous_tau_cone"
                                else self.config.min_affinity * 1.15
                            )
                            if (
                                float(aff_mat[pa, c]) >= min_bridge_aff
                                and float(aff_mat[pb, c]) >= min_bridge_aff
                                and float(aff_mat[pa, pb]) > 0.0
                            ):
                                dir_mutual.add((pa, pb))
                                bridges.append((pa, pb, c))

        return dir_mutual, undir_mutual, bridges

    @staticmethod
    def _hasse_reduce_dag(n: int, edges: set[tuple[int, int]]) -> set[tuple[int, int]]:
        if not edges:
            return set()
        adj: dict[int, list[int]] = defaultdict(list)
        in_deg = [0] * n
        for u, v in edges:
            adj[u].append(v)
            in_deg[v] += 1
        # Kahn topological order (fallback to BFS only if cycle exists)
        q = deque(i for i in range(n) if in_deg[i] == 0)
        topo: list[int] = []
        while q:
            cur = q.popleft()
            topo.append(cur)
            for nb in adj.get(cur, ()):
                in_deg[nb] -= 1
                if in_deg[nb] == 0:
                    q.append(nb)
        if len(topo) == n:
            # Reverse topological bitmask DP: reach[u] = bitmask of all strict descendants of u
            reach = [0] * n
            for u in reversed(topo):
                mask = 0
                for v in adj.get(u, ()):
                    mask |= (1 << v) | reach[v]
                reach[u] = mask
            reduced: set[tuple[int, int]] = set()
            for u, v_list in adj.items():
                # An edge (u, w) is redundant iff some other neighbor v of u can reach w
                for w in v_list:
                    w_bit = 1 << w
                    redundant = False
                    for v in v_list:
                        if v != w and (reach[v] & w_bit):
                            redundant = True
                            break
                    if not redundant:
                        reduced.add((u, w))
            return reduced
        # Cycle-safe fallback
        adj_set: dict[int, set[int]] = {u: set(vs) for u, vs in adj.items()}
        reduced = set()
        for u, w in edges:
            dq = deque(nb for nb in adj_set.get(u, ()) if nb != w)
            seen = set(dq)
            reachable = False
            while dq:
                cur = dq.popleft()
                if cur == w:
                    reachable = True
                    break
                for nxt in adj_set.get(cur, ()):
                    if nxt not in seen:
                        seen.add(nxt)
                        dq.append(nxt)
            if not reachable:
                reduced.add((u, w))
        return reduced

    def snapshot_at(self, known_cutoff: str) -> BitemporalSnapshotResult:
        visible_raw, folded = self.visible_and_folded_at(known_cutoff)
        n = len(folded)
        if n == 0:
            return BitemporalSnapshotResult(
                known_cutoff=known_cutoff, visible_raw_blocks=tuple(visible_raw),
                folded_active_blocks=(), directed_edges=(), undirected_mutual_edges=(),
                bridged_reconnections=(), mature_lines=(), all_chains=(),
                max_line_node_share=0.0, bitemporal_wedge_edges=(), causal_inversions=0,
            )

        texts = [b.text for b in folded]
        sids = [b.session_id or "" for b in folded]
        vecs = self.encode_matter_fn(texts).astype(np.float32)
        vecs = vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-8)
        if self.config.center_dense_cone and n >= 8:
            vecs = vecs - np.mean(vecs, axis=0, keepdims=True)
            vecs = vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-8)
        dense_cos = np.clip(vecs @ vecs.T, -1.0, 1.0)
        if n >= 4:
            c_vecs = vecs - np.mean(vecs, axis=0, keepdims=True)
            c_vecs /= np.maximum(np.linalg.norm(c_vecs, axis=1, keepdims=True), 1e-8)
            iso_cos = np.clip(c_vecs @ c_vecs.T, -1.0, 1.0)
        else:
            iso_cos = dense_cos
        clean_texts = _strip_boilerplate_prefixes(texts, sids)
        idf_cos = _idf_matter_cosine_matrix(clean_texts)
        w_idf = self.config.idf_anchor_weight
        aff_mat = (1.0 - w_idf) * np.maximum(dense_cos, 0.0) + w_idf * idf_cos
        if n >= 5:
            cross_domain_mask = (iso_cos <= 0.02) & (idf_cos <= 0.06)
            aff_mat = np.where(cross_domain_mask, 0.0, aff_mat)
        if n >= 8:
            cross_sess = ~_same_session_mask(sids)
            np.fill_diagonal(cross_sess, False)
            disj_ident = _disjoint_concrete_ident_mask(clean_texts, sids)
            aff_mat = np.where(cross_sess & ((idf_cos <= 0.0) | disj_ident), 0.0, aff_mat)

        dir_k, undir_k, bridges = self._directional_and_undirected_mutual_edges(
            folded, aff_mat, self.config.k
        )
        dir_kp, undir_kp, _ = self._directional_and_undirected_mutual_edges(
            folded, aff_mat, self.config.k + 2
        )
        mutual_k_pairs = {(min(u, v), max(u, v)) for u, v in (dir_k | undir_k)}
        mutual_kp_pairs = {(min(u, v), max(u, v)) for u, v in (dir_kp | undir_kp)}

        id_to_idx = {b.block_id: i for i, b in enumerate(folded)}
        raw_dir_edges = set(dir_k)
        for j, b in enumerate(folded):
            for aid in b.explicit_after:
                i = id_to_idx.get(aid)
                if i is not None and i != j:
                    if self.precedes_occurred(folded[j], folded[i]):
                        raw_dir_edges.add((j, i))
                    else:
                        raw_dir_edges.add((i, j))

        reduced_dir = self._hasse_reduce_dag(n, raw_dir_edges)
        # Enforce LCE_TRAJECTORY_RUNTIME_V1 §4 single-parent / anti-fork constraint
        explicit_set = {
            (id_to_idx[aid], j)
            for j, b in enumerate(folded)
            for aid in b.explicit_after
            if aid in id_to_idx and id_to_idx[aid] != j
        }
        if self.config.max_incremental_parents >= 1:
            # Maximum-weight causal matching respecting max_incremental_parents/children
            auto_edges = sorted(
                [e for e in reduced_dir if e not in explicit_set],
                key=lambda e: -float(aff_mat[e[0], e[1]]),
            )
            kept_dir = set(explicit_set)
            in_cnt: dict[int, int] = defaultdict(int)
            out_cnt: dict[int, int] = defaultdict(int)
            for u, v in explicit_set:
                out_cnt[u] += 1
                in_cnt[v] += 1
            for u, v in auto_edges:
                if (
                    in_cnt[v] < self.config.max_incremental_parents
                    and out_cnt[u] < self.config.max_auto_children
                ):
                    kept_dir.add((u, v))
                    out_cnt[u] += 1
                    in_cnt[v] += 1
            reduced_dir = self._hasse_reduce_dag(n, kept_dir)

        wedge_edges: list[tuple[str, str]] = []
        inversions = 0
        for u, v in sorted(reduced_dir):
            bu, bv = folded[u], folded[v]
            uo = parse_iso_utc(bu.occurred_start)
            vo = parse_iso_utc(bv.occurred_start)
            uk = parse_iso_utc(bu.known_at)
            vk = parse_iso_utc(bv.known_at)
            if uo is not None and vo is not None:
                if uo > vo:
                    inversions += 1
                elif uk is not None and vk is not None and uo < vo and uk > vk:
                    wedge_edges.append((bu.block_id, bv.block_id))

        lines: list[LineTrajectory] = []
        if reduced_dir:
            out_adj: dict[int, list[int]] = defaultdict(list)
            in_deg: dict[int, int] = defaultdict(int)
            for u, v in sorted(reduced_dir):
                out_adj[u].append(v)
                in_deg[v] += 1
            roots = [i for i in range(n) if i in out_adj and in_deg[i] == 0]
            raw_paths: list[list[int]] = []

            def dfs(cur: int, path: list[int], budget: list[int]) -> None:
                if budget[0] <= 0:
                    return
                nxts = [nb for nb in out_adj.get(cur, ()) if nb not in path]
                if not nxts or len(path) >= self.config.max_path_nodes:
                    if len(path) >= 2:
                        raw_paths.append(list(path))
                        budget[0] -= 1
                    return
                for nb in sorted(nxts, key=lambda x: -float(aff_mat[cur, x]))[:2]:
                    if budget[0] <= 0:
                        break
                    path.append(nb)
                    dfs(nb, path, budget)
                    path.pop()

            for r in roots:
                dfs(r, [r], [16])

            # Greedy non-redundant trajectory cover (highest mean affinity & length)
            raw_paths.sort(
                key=lambda p: (
                    len(p),
                    sum(float(aff_mat[p[a], p[a + 1]]) for a in range(len(p) - 1))
                    / max(len(p) - 1, 1),
                ),
                reverse=True,
            )
            kept_paths: list[tuple[int, ...]] = []
            covered_edges: set[tuple[int, int]] = set()
            for p in raw_paths:
                pt = tuple(p)
                p_edges = {(pt[a], pt[a + 1]) for a in range(len(pt) - 1)}
                if not p_edges.issubset(covered_edges):
                    kept_paths.append(pt)
                    covered_edges.update(p_edges)
            kept_paths.sort()

            for idx_p, pt in enumerate(kept_paths):
                lines.append(
                    self._build_line_obj(
                        f"L_dir_{idx_p + 1}",
                        pt,
                        True,
                        folded,
                        aff_mat,
                        mutual_k_pairs,
                        mutual_kp_pairs,
                    )
                )

        # Undirected Temporal-UNKNOWN components (degree-2 max-weight chain extraction)
        if undir_k:
            # Cap each node to top-2 undirected mutual edges (a linear chain node has degree <= 2!)
            u_edges_sorted = sorted(undir_k, key=lambda pair: -float(aff_mat[pair[0], pair[1]]))
            u_deg: dict[int, int] = defaultdict(int)
            u_adj: dict[int, list[int]] = defaultdict(list)
            # Kruskal cycle-free degree<=2 chain forest!
            # Precompute corpus-centered isotropic vectors for anti-snake gate
            iso_vecs = vecs - np.mean(vecs, axis=0, keepdims=True) if n >= 4 else vecs.copy()
            iso_vecs /= np.maximum(np.linalg.norm(iso_vecs, axis=1, keepdims=True), 1e-8)

            uf_parent = list(range(n))
            comp_members: dict[int, set[int]] = {idx_n: {idx_n} for idx_n in range(n)}
            comp_edge_affs: dict[int, list[float]] = {idx_n: [] for idx_n in range(n)}

            def uf_find(x: int) -> int:
                while uf_parent[x] != x:
                    uf_parent[x] = uf_parent[uf_parent[x]]
                    x = uf_parent[x]
                return x

            for i, j in u_edges_sorted:
                ri, rj = uf_find(i), uf_find(j)
                if u_deg[i] >= 2 or u_deg[j] >= 2 or ri == rj:
                    continue
                mi, mj = comp_members[ri], comp_members[rj]
                # Anti-Snake Coherence Gate: prevent gluing chains across weak cross-domain bridge
                if len(mi) + len(mj) > 4:
                    ci = np.mean(iso_vecs[list(mi)], axis=0)
                    cj = np.mean(iso_vecs[list(mj)], axis=0)
                    ci /= max(float(np.linalg.norm(ci)), 1e-8)
                    cj /= max(float(np.linalg.norm(cj)), 1e-8)
                    if float(np.dot(ci, cj)) < 0.22:
                        continue
                existing_affs = comp_edge_affs[ri] + comp_edge_affs[rj]
                if existing_affs and float(aff_mat[i, j]) < 0.84 * (
                    sum(existing_affs) / len(existing_affs)
                ):
                    continue
                u_deg[i] += 1
                u_deg[j] += 1
                u_adj[i].append(j)
                u_adj[j].append(i)
                uf_parent[rj] = ri
                comp_members[ri] |= mj
                comp_edge_affs[ri] = existing_affs + [float(aff_mat[i, j])]

            seen_u: set[int] = set()
            u_idx = 0
            for start in sorted(u_adj.keys()):
                if start in seen_u or u_deg[start] > 1:
                    continue  # Start strictly from chain degree-1 endpoints!
                path = [start]
                seen_u.add(start)
                cur = start
                while True:
                    nxts = [nb for nb in u_adj[cur] if nb not in seen_u]
                    if not nxts:
                        break
                    cur = nxts[0]
                    seen_u.add(cur)
                    path.append(cur)
                if len(path) >= 2:
                    u_idx += 1
                    lines.append(
                        self._build_line_obj(
                            f"L_unk_{u_idx}", tuple(path), False,
                            folded, aff_mat, mutual_k_pairs, mutual_kp_pairs,
                        )
                    )

        mature = [
            ln for ln in lines
            if len(ln.block_ids) >= self.config.min_line_nodes
            and ln.authority.meets_floors(
                min_independent=self.config.min_independent_support,
                min_reciprocal=self.config.min_reciprocal_support,
            )
        ]
        max_share = max((len(ln.block_ids) / max(n, 1) for ln in lines), default=0.0)

        return BitemporalSnapshotResult(
            known_cutoff=known_cutoff, visible_raw_blocks=tuple(visible_raw),
            folded_active_blocks=tuple(folded),
            directed_edges=tuple(
                (folded[u].block_id, folded[v].block_id, round(float(aff_mat[u, v]), 4))
                for u, v in sorted(reduced_dir)
            ),
            undirected_mutual_edges=tuple(
                (folded[u].block_id, folded[v].block_id, round(float(aff_mat[u, v]), 4))
                for u, v in sorted(undir_k)
            ),
            bridged_reconnections=tuple(
                (folded[a].block_id, folded[b].block_id, folded[c].block_id) for a, b, c in bridges
            ),
            mature_lines=tuple(mature), all_chains=tuple(lines),
            max_line_node_share=round(max_share, 4),
            bitemporal_wedge_edges=tuple(wedge_edges), causal_inversions=inversions,
        )

    def _build_line_obj(
        self,
        line_id: str,
        pt: tuple[int, ...],
        is_directed: bool,
        folded: Sequence[BitemporalBlock],
        aff_mat: np.ndarray,
        mutual_k: set[tuple[int, int]],
        mutual_kp: set[tuple[int, int]],
    ) -> LineTrajectory:
        blks = [folded[i] for i in pt]
        edge_cos = tuple(round(float(aff_mat[pt[a], pt[a + 1]]), 4) for a in range(len(pt) - 1))
        ht_cos = round(float(aff_mat[pt[0], pt[-1]]), 4)

        t_starts = [
            parse_iso_utc(b.occurred_start)
            for b in blks
            if parse_iso_utc(b.occurred_start) is not None
        ]
        span_days: float | None = None
        if len(t_starts) >= 2:
            span_days = round((max(t_starts) - min(t_starts)).total_seconds() / 86400.0, 2)

        indep_sup = _raw_evidence_component_count(blks)
        recip_cnt = 0
        stable_kp = 0
        for a in range(len(pt) - 1):
            pair = (min(pt[a], pt[a + 1]), max(pt[a], pt[a + 1]))
            if pair in mutual_k:
                recip_cnt += 1
            if pair in mutual_kp:
                stable_kp += 1
        stability = (1 if recip_cnt >= 1 else 0) + (1 if stable_kp >= 1 else 0)
        ctx_sup = len({b.session_id for b in blks})
        dom_counts: dict[str, int] = defaultdict(int)
        for b in blks:
            dom_counts[b.domain] += 1
        dom_hint = max(dom_counts.items(), key=lambda kv: kv[1])[0]
        latest_known = max(b.effective_derived_known_at for b in blks)
        folded_ids = {b.block_id for b in folded}
        contra_pairs = {
            tuple(sorted((b.block_id, cid)))
            for b in blks for cid in b.contradicts
            if cid in folded_ids and cid != b.block_id
        }
        auth = AuthorityProfile(
            independent_support=indep_sup,
            reciprocal_support=max(recip_cnt, 1 if is_directed and any(b.explicit_after for b in blks) else 0),
            context_support=ctx_sup,
            derivation_stability=max(stability, 1 if is_directed else 0),
            contradiction_pressure=len(contra_pairs),
        )
        return LineTrajectory(
            line_id=line_id, block_ids=tuple(b.block_id for b in blks),
            is_directed=is_directed, domain_hint=dom_hint, edge_cosines=edge_cos,
            head_tail_cosine=ht_cos, temporal_span_days=span_days,
            authority=auth, derived_known_at=latest_known,
        )
