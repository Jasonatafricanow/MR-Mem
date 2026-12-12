"""
Dual Subspaces (`V_matter x V_process`) Over Directed `Line` Transformation Sequences (`m >= 3`).

VM Falsification & Calibration Findings Embedded Here:
1. `legacy_raw_shape_signature` (`Abl-1`, port of `surface.py`): Origin-subtracted arc-length shape in raw `V_matter`.
   Lacks `O(d)` domain-rotation invariance (`cos -> 0` across orthogonal domain subspaces).
2. `p_geo_signature` (`P-Geo`, Zero-LLM `O(d)`-invariant intrinsic Gram curvature): Exact machine-precision invariance
   (`0.00e+00` error) under `O(d)` rotation, BUT on real neural embeddings (`BAAI/bge-small-zh-v1.5`), any 3 distinct sentences
   on the unit sphere form a quasi-equilateral simplex (`cos(Delta_1, Delta_2) ~ -0.50`), causing false positives on monotonic checklists!
3. `V_process` Ordered Step-Role Trajectory Signature (`LCE_dual`): Projects each step `u_t` of a mature `Line` (`m >= 3`) into
   entity-scrubbed epistemic transition space (`e_proc(u_1) -> ... -> e_proc(u_m)`), rejects degenerate stationary/monotonic checklists
   (`unique_epistemic_states < 2`), and compares the **ordered trajectory sequence** while gating `centered_matter_centroid_cos < 0.35`
   (All-but-the-Top isotropic domain separation) so only genuinely CROSS-DOMAIN isomorphic processes form `Surface-2`!
"""
from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from mr_mem_aml.truespan.bitemporal_a4r import BitemporalBlock, LineTrajectory


def arc_length_resample(points: np.ndarray, samples: int = 9) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] < 2:
        return pts
    diffs = pts[1:] - pts[:-1]
    seg_lens = np.linalg.norm(diffs, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total = float(cum[-1])
    if total <= 1e-12:
        return np.repeat(pts[:1], samples, axis=0)

    targets = np.linspace(0.0, total, samples)
    out = np.zeros((samples, pts.shape[1]), dtype=np.float64)
    seg = 0
    m = pts.shape[0]
    for idx, t in enumerate(targets):
        while seg < m - 2 and cum[seg + 1] < t:
            seg += 1
        denom = cum[seg + 1] - cum[seg]
        ratio = 0.0 if denom <= 1e-12 else (t - cum[seg]) / denom
        out[idx] = pts[seg] + ratio * (pts[seg + 1] - pts[seg])
    return out


def legacy_raw_shape_signature(points: np.ndarray, samples: int = 17) -> np.ndarray:
    """Exact port of `LCE-Longitudinal-Cognition-Engine/src/lce/structure/surface.py:_shape_signature` (`Abl-1`)."""
    resampled = arc_length_resample(points, samples=samples)
    if resampled.shape[0] == 0:
        return np.zeros(0, dtype=np.float32)
    shifted = (resampled - resampled[0:1]).reshape(-1)
    norm = float(np.linalg.norm(shifted))
    if norm <= 1e-12:
        return np.zeros_like(shifted, dtype=np.float32)
    return (shifted / norm).astype(np.float32)


def p_geo_signature(points: np.ndarray, samples: int = 9) -> np.ndarray:
    """Zero-LLM `O(d)`-Rotation-Invariant Intrinsic Trajectory Signature (`P-Geo`)."""
    resampled = arc_length_resample(points, samples=samples)
    s = resampled.shape[0]
    if s < 3:
        return np.zeros(1, dtype=np.float32)

    deltas = resampled[1:] - resampled[:-1]
    d_norms = np.linalg.norm(deltas, axis=1, keepdims=True)
    unit_deltas = deltas / np.maximum(d_norms, 1e-12)
    g_delta = np.clip(unit_deltas @ unit_deltas.T, -1.0, 1.0)
    iu_d = np.triu_indices(s - 1, k=1)
    feat_turning = g_delta[iu_d]

    centered = resampled - np.mean(resampled, axis=0, keepdims=True)
    c_norms = np.linalg.norm(centered, axis=1, keepdims=True)
    unit_centered = centered / np.maximum(c_norms, 1e-12)
    c_mat = np.clip(unit_centered @ unit_centered.T, -1.0, 1.0)
    iu_c = np.triu_indices(s, k=1)
    feat_centered = c_mat[iu_c]

    step_lens = d_norms.reshape(-1)
    cum_arc = np.cumsum(step_lens)
    chords = np.linalg.norm(resampled[1:] - resampled[0:1], axis=1)
    pullback = (chords / np.maximum(cum_arc, 1e-12)) - 0.5

    raw_feat = np.concatenate([1.20 * feat_turning, 0.85 * feat_centered, 1.40 * pullback])
    nrm = float(np.linalg.norm(raw_feat))
    if nrm <= 1e-12:
        return np.zeros_like(raw_feat, dtype=np.float32)
    return (raw_feat / nrm).astype(np.float32)


_FORBIDDEN_DOMAIN_IDENTIFIER_RE = re.compile(
    r"(?:\b[a-zA-Z0-9_]+\.(?:py|sqlite|json|md|ts|rs|cpp)\b|"
    r"\b(?:SQLite|Qdrant|BM25|RRF|CSLS|FastBuild|沪深300|中证1000|夏普|回撤|电网|港口|矿山|算力卡)\b)",
    re.IGNORECASE,
)


def lint_delexicalized_morphism(skeleton_text: str, extra_forbidden_terms: Sequence[str] = ()) -> list[str]:
    errs: list[str] = []
    if _FORBIDDEN_DOMAIN_IDENTIFIER_RE.search(skeleton_text):
        m = _FORBIDDEN_DOMAIN_IDENTIFIER_RE.search(skeleton_text)
        errs.append(f"Domain identifier leaked into P-Morph skeleton: {m.group(0)!r}")
    low = skeleton_text.lower()
    for term in extra_forbidden_terms:
        if term and len(term) >= 2 and term.lower() in low:
            errs.append(f"Forbidden domain term {term!r} leaked into P-Morph skeleton")
    if "->" not in skeleton_text and "→" not in skeleton_text:
        errs.append("P-Morph skeleton must represent an ordered state-transition sequence using '->' or '→'")
    return errs


# Ordered priority: falsification/boundary & constraint-recompute checked BEFORE generic local cues!
_MONOTONIC_TAG = "[同向常规线性顺延无结构折返]"
_DEFAULT_TAG = "[阶段状态观测与局部推进]"

_ROLE_RULES: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(r"(?:持续扩写|线性累加|微调.*(?:排版|样式|对齐|措辞)|顺延(?:推进|生成|补齐|整理)|继续堆叠|monotonic)", re.IGNORECASE),
        _MONOTONIC_TAG,
    ),
    (
        re.compile(
            r"(?:保留.*(?:条件|约束|边界|变量|储备|备份)|重算|回滚做减法|可证伪模型|条件化(?:边界|统合)|未增益.*回滚|preserve constraints|recompute)",
            re.IGNORECASE,
        ),
        "[显式保留非移除刚性约束并在新证据下重算模型]",
    ),
    (
        re.compile(
            r"(?:证伪|回落|坍缩|回撤|衰减|锁死|不可绕过.*硬边界|慢时间常数.*约束|故障域|极端.*恢复.*(?:恶化|背离|雪崩)|不等于.*架构判断|不该存在|falsified|recovery resilience)",
            re.IGNORECASE,
        ),
        "[遭遇底层刚性边界约束或同源故障域反例证伪]",
    ),
    (
        re.compile(
            r"(?:外推|删去.*条件|省略.*前提|剥离.*前提|误当成|直接当成|必然.*接管|忽视.*底座|无条件推广|叙事陷阱|deleting conditions|unconditional leap)",
            re.IGNORECASE,
        ),
        "[静默删去层级使能条件向全局跨层无条件外推]",
    ),
    (
        re.compile(
            r"(?:局部.*(?:提升|有效|跑通|高分|亮眼|便捷|易用|廉价|获取)|样本内|封装在.*接口|调用变得.*便利|检索.*廉价|local competence|easy invocation|cheap retrieval)",
            re.IGNORECASE,
        ),
        "[验证局部能力有效或表层封装接口调用便利]",
    ),
]


def classify_step_epistemic_roles(step_texts: Sequence[str]) -> list[str]:
    roles: list[str] = []
    for txt in step_texts:
        matched = _DEFAULT_TAG
        for pat, label in _ROLE_RULES:
            if pat.search(txt):
                matched = label
                break
        roles.append(matched)
    return roles


def structural_role_skeleton(step_texts: Sequence[str]) -> str:
    return " -> ".join(classify_step_epistemic_roles(step_texts))


def is_nontrivial_process_roles(roles: Sequence[str]) -> bool:
    """Reject degenerate stationary/monotonic checklists (`[常规顺延] -> [常规顺延] -> [常规顺延]`) from Surface-2."""
    substantive = [r for r in roles if r not in (_MONOTONIC_TAG, _DEFAULT_TAG)]
    return len(set(substantive)) >= 2


def build_llm_delexicalize_batch_prompt(lines_with_texts: Sequence[tuple[str, Sequence[str]]]) -> str:
    """Single-batch LLM prompt (`Vector-first, LLM-last`: 1 call for all mature Lines at cutoff freeze!) to extract domain-free morphisms."""
    blocks_txt = []
    for lid, txts in lines_with_texts:
        steps = "\n".join(f"  Step {i+1}: {t}" for i, t in enumerate(txts))
        blocks_txt.append(f"[{lid}]\n{steps}")
    joined = "\n\n".join(blocks_txt)
    return (
        "You are the LCE Process-Subspace Morphism Projector (`V_process`).\n"
        "For each mature directed trajectory below, abstract each step into a concise epistemic/structural transition role "
        "(10-18 Chinese chars per step) joined by ` -> `.\n"
        "STRICT RULES:\n"
        "1. Strip ALL domain-specific nouns, filenames (`.py`, `.sqlite`), stock/factor names, hardware/grid nouns, and numbers!\n"
        "2. Preserve ONLY the relational mechanism (e.g. `[验证局部能力有效] -> [静默删去使能条件跨层外推] -> [撞上底层刚性约束证伪] -> [显式保留边界条件重算]`, "
        "or `[同向常规线性顺延无结构折返]` for routine checklists without tension/pivot).\n"
        "3. Output strict JSON: `{\"L_id\": \"[step1] -> [step2] -> ...\", ...}`.\n\n"
        f"{joined}\n"
    )


@dataclass(frozen=True)
class Surface2Config:
    min_lines: int = 2
    min_path_nodes: int = 3
    center_matter_isotropy: bool = True
    max_matter_centroid_cosine: float = 0.35   # On corpus-mean-centered isotropic V_matter: >0.35 = same domain, <0.35 = cross-domain!
    min_process_similarity: float = 0.76
    p_morph_weight: float = 0.80               # Ordered V_process step-trajectory similarity weight (0.0 => pure V_matter P-Geo ablation)
    require_nontrivial_transition: bool = True
    allow_legacy_regex_fallback: bool = True  # Set False in production: strictly Vector-first, LLM-last (zero hand-crafted regex!)


@dataclass(frozen=True)
class ProcessSurfaceCandidate:
    surface_id: str
    line_ids: tuple[str, ...]
    domains: tuple[str, ...]
    block_chains: tuple[tuple[str, ...], ...]
    skeletons: tuple[str, ...]
    min_process_similarity: float
    mean_process_similarity: float
    max_matter_cosine: float
    raw_span_closure: tuple[str, ...]


@dataclass(frozen=True)
class QuadrantSurfaceReport:
    surface3_recurrence_groups: dict[str, tuple[str, ...]]
    surface1_parallel_trees: dict[str, tuple[str, ...]]
    surface2_cross_domain: tuple[ProcessSurfaceCandidate, ...]
    filtered_monotonic_lines: tuple[str, ...]
    unresolved_line_ids: tuple[str, ...]




def _best_subsequence_process_sim(
    roles_a: Sequence[str],
    roles_b: Sequence[str],
    role_vec_map: dict[str, np.ndarray],
    *,
    allow_reverse: bool = False,
    min_len: int = 3,
) -> float:
    """
    Compare ordered trajectories in `V_process`, allowing a shorter mature prefix (`len >= 3`, e.g. `R0->R1->R2`)
    to align against contiguous sub-trajectories of the same length in a longer trajectory (`R0->R1->R2->R3`).
    """
    if len(roles_a) > len(roles_b):
        roles_a, roles_b = roles_b, roles_a
    la, lb = len(roles_a), len(roles_b)
    va_fwd = _ordered_process_trajectory_vector(roles_a, role_vec_map, samples=7)
    va_rev = _ordered_process_trajectory_vector(list(reversed(roles_a)), role_vec_map, samples=7) if allow_reverse else None

    if la == lb or la < min_len:
        vb = _ordered_process_trajectory_vector(roles_b, role_vec_map, samples=7)
        best = float(np.dot(va_fwd, vb))
        if va_rev is not None:
            best = max(best, float(np.dot(va_rev, vb)))
        return best

    best = -1.0
    for start in range(0, lb - la + 1):
        sub_b = roles_b[start : start + la]
        vb = _ordered_process_trajectory_vector(sub_b, role_vec_map, samples=7)
        best = max(best, float(np.dot(va_fwd, vb)))
        if va_rev is not None:
            best = max(best, float(np.dot(va_rev, vb)))
    return best


def _ordered_process_trajectory_vector(step_roles: Sequence[str], role_vec_map: dict[str, np.ndarray], samples: int = 7) -> np.ndarray:
    """
    Embed the ORDERED trajectory `(e_proc(u_1) -> ... -> e_proc(u_m))` in `V_process` via arc-length resampling!
    Unlike a bag-of-words sentence embedding, reversing `A -> B -> C -> D` into `D -> C -> B -> A` changes the resampled coordinates!
    """
    pts = np.stack([role_vec_map[r] for r in step_roles], axis=0)
    resampled = arc_length_resample(pts, samples=samples).reshape(-1)
    nrm = float(np.linalg.norm(resampled))
    if nrm <= 1e-12:
        return np.zeros_like(resampled, dtype=np.float32)
    return (resampled / nrm).astype(np.float32)


def discover_quadrant_surfaces(
    blocks: Sequence[BitemporalBlock],
    lines: Sequence[LineTrajectory],
    encode_matter_fn: Callable[[list[str]], np.ndarray],
    *,
    encode_process_fn: Callable[[list[str]], np.ndarray] | None = None,
    custom_skeletons: dict[str, str] | None = None,
    config: Surface2Config | None = None,
    use_legacy_raw_shape: bool = False,
) -> QuadrantSurfaceReport:
    cfg = config or Surface2Config()
    proc_encoder = encode_process_fn or encode_matter_fn
    blk_map = {b.block_id: b for b in blocks}

    # 1. Surface-3: Same-domain discrete recurrence
    facet_buckets: dict[str, list[str]] = {}
    for b in blocks:
        for fc in b.facets:
            facet_buckets.setdefault(fc, []).append(b.block_id)
    s3_groups = {fc: tuple(bids) for fc, bids in facet_buckets.items() if len(bids) >= 3}

    eligible_lines = [ln for ln in lines if len(ln.block_ids) >= cfg.min_path_nodes]
    if not eligible_lines:
        return QuadrantSurfaceReport(
            surface3_recurrence_groups=s3_groups,
            surface1_parallel_trees={},
            surface2_cross_domain=(),
            filtered_monotonic_lines=(),
            unresolved_line_ids=tuple(ln.line_id for ln in lines),
        )

    all_needed_bids = sorted({bid for ln in eligible_lines for bid in ln.block_ids if bid in blk_map})
    raw_mvecs = encode_matter_fn([blk_map[bid].text for bid in all_needed_bids]).astype(np.float32)
    raw_mvecs /= np.maximum(np.linalg.norm(raw_mvecs, axis=1, keepdims=True), 1e-8)

    if cfg.center_matter_isotropy and len(all_needed_bids) >= 4:
        centered_mvecs = raw_mvecs - np.mean(raw_mvecs, axis=0, keepdims=True)
        centered_mvecs /= np.maximum(np.linalg.norm(centered_mvecs, axis=1, keepdims=True), 1e-8)
    else:
        centered_mvecs = raw_mvecs

    bid_to_raw_mvec = {bid: raw_mvecs[i] for i, bid in enumerate(all_needed_bids)}
    bid_to_iso_mvec = {bid: centered_mvecs[i] for i, bid in enumerate(all_needed_bids)}

    centroids: list[np.ndarray] = []
    geo_sigs: list[np.ndarray] = []
    geo_rev_sigs: list[np.ndarray] = []
    line_roles: list[list[str]] = []
    skeletons: list[str] = []
    nontrivial_flags: list[bool] = []

    for ln in eligible_lines:
        iso_seq = np.stack([bid_to_iso_mvec[bid] for bid in ln.block_ids], axis=0)
        raw_seq = np.stack([bid_to_raw_mvec[bid] for bid in ln.block_ids], axis=0)
        c = np.mean(iso_seq, axis=0)
        c = c / max(float(np.linalg.norm(c)), 1e-8)
        centroids.append(c)

        if use_legacy_raw_shape:
            g_fwd = legacy_raw_shape_signature(raw_seq, samples=17)
            g_rev = legacy_raw_shape_signature(raw_seq[::-1], samples=17)
        else:
            g_fwd = p_geo_signature(iso_seq, samples=9)
            g_rev = p_geo_signature(iso_seq[::-1], samples=9)
        geo_sigs.append(g_fwd)
        geo_rev_sigs.append(g_rev)

        if custom_skeletons and ln.line_id in custom_skeletons:
            skel = custom_skeletons[ln.line_id]
            roles = [s.strip() for s in re.split(r"->|→", skel) if s.strip()]
        elif cfg.allow_legacy_regex_fallback:
            roles = classify_step_epistemic_roles([blk_map[bid].text for bid in ln.block_ids])
            skel = " -> ".join(roles)
        else:
            roles = []
            skel = ""
        line_roles.append(roles)
        skeletons.append(skel)
        nontrivial_flags.append(is_nontrivial_process_roles(roles))

    # Build ordered V_process trajectory vectors from per-step role embeddings (centered across unique roles)
    proc_traj_vecs: list[np.ndarray] = []
    proc_traj_rev_vecs: list[np.ndarray] = []
    effective_morph_weight = cfg.p_morph_weight
    role_vec_map: dict[str, np.ndarray] = {}
    if not use_legacy_raw_shape and cfg.p_morph_weight > 0.0:
        uniq_roles = sorted({r for roles in line_roles for r in roles})
        if not uniq_roles:
            effective_morph_weight = 0.0
        else:
            r_mat = proc_encoder(uniq_roles).astype(np.float32)
            r_mat /= np.maximum(np.linalg.norm(r_mat, axis=1, keepdims=True), 1e-8)
            if len(uniq_roles) >= 4:
                centered = r_mat - np.mean(r_mat, axis=0, keepdims=True)
                c_norms = np.linalg.norm(centered, axis=1, keepdims=True)
                if float(np.min(c_norms)) >= 1e-4:
                    r_mat = centered / c_norms
            role_vec_map = {r: r_mat[idx] for idx, r in enumerate(uniq_roles)}
            for roles in line_roles:
                proc_traj_vecs.append(_ordered_process_trajectory_vector(roles, role_vec_map, samples=7))
                proc_traj_rev_vecs.append(_ordered_process_trajectory_vector(list(reversed(roles)), role_vec_map, samples=7))

    m_cnt = len(eligible_lines)
    s1_adj: dict[int, set[int]] = {i: set() for i in range(m_cnt)}
    s2_adj: dict[int, set[int]] = {i: set() for i in range(m_cnt)}
    proc_sim_map: dict[tuple[int, int], float] = {}
    matter_sim_map: dict[tuple[int, int], float] = {}

    for i in range(m_cnt):
        for j in range(i + 1, m_cnt):
            li, lj = eligible_lines[i], eligible_lines[j]
            m_cos = float(np.dot(centroids[i], centroids[j]))
            matter_sim_map[(i, j)] = m_cos

            g_sim = float(np.dot(geo_sigs[i], geo_sigs[j]))
            if not (li.is_directed and lj.is_directed):
                g_sim = max(g_sim, float(np.dot(geo_sigs[i], geo_rev_sigs[j])))

            if use_legacy_raw_shape or effective_morph_weight <= 0.0:
                p_sim = g_sim
            else:
                m_sim = _best_subsequence_process_sim(
                    line_roles[i],
                    line_roles[j],
                    role_vec_map,
                    allow_reverse=not (li.is_directed and lj.is_directed),
                    min_len=cfg.min_path_nodes,
                )
                w = effective_morph_weight
                p_sim = (1.0 - w) * g_sim + w * m_sim

            proc_sim_map[(i, j)] = p_sim

            if m_cos >= cfg.max_matter_centroid_cosine:
                s1_adj[i].add(j)
                s1_adj[j].add(i)
            else:
                # Cross-domain candidate: check non-trivial process gate when enabled
                if cfg.require_nontrivial_transition and not use_legacy_raw_shape and effective_morph_weight > 0.0:
                    if not (nontrivial_flags[i] and nontrivial_flags[j]):
                        continue
                if p_sim >= cfg.min_process_similarity:
                    s2_adj[i].add(j)
                    s2_adj[j].add(i)

    s1_trees: dict[str, tuple[str, ...]] = {}
    seen_s1: set[int] = set()
    t_idx = 0
    for i in range(m_cnt):
        if i in seen_s1 or not s1_adj[i]:
            continue
        comp = {i}
        stack = [i]
        while stack:
            cur = stack.pop()
            for nb in s1_adj[cur]:
                if nb not in comp:
                    comp.add(nb)
                    stack.append(nb)
        seen_s1.update(comp)
        t_idx += 1
        s1_trees[f"tree_{t_idx}"] = tuple(eligible_lines[x].line_id for x in sorted(comp))

    maximal_cliques: list[tuple[int, ...]] = []

    def bk_expand(clique: set[int], cands: set[int], excl: set[int]) -> None:
        if not cands and not excl:
            if len(clique) >= cfg.min_lines:
                maximal_cliques.append(tuple(sorted(clique)))
            return
        pool = cands | excl
        pivot = max(pool, key=lambda u: len(cands & s2_adj[u]))
        for v in sorted(cands - s2_adj[pivot]):
            bk_expand(clique | {v}, cands & s2_adj[v], excl & s2_adj[v])
            cands.remove(v)
            excl.add(v)

    if m_cnt >= cfg.min_lines:
        bk_expand(set(), set(range(m_cnt)), set())

    s2_candidates: list[ProcessSurfaceCandidate] = []
    participating: set[str] = set()
    for grp in sorted(set(maximal_cliques)):
        p_scores = [proc_sim_map[(min(a, b), max(a, b))] for idx_a, a in enumerate(grp) for b in grp[idx_a + 1 :]]
        m_scores = [matter_sim_map[(min(a, b), max(a, b))] for idx_a, a in enumerate(grp) for b in grp[idx_a + 1 :]]
        lids = tuple(eligible_lines[x].line_id for x in grp)
        participating.update(lids)
        raw_spans = sorted({sid for x in grp for bid in eligible_lines[x].block_ids for sid in blk_map[bid].raw_span_ids})
        digest = hashlib.sha256("|".join(lids).encode("utf-8")).hexdigest()[:16]
        s2_candidates.append(
            ProcessSurfaceCandidate(
                surface_id=f"surf2_{digest}",
                line_ids=lids,
                domains=tuple(eligible_lines[x].domain_hint for x in grp),
                block_chains=tuple(eligible_lines[x].block_ids for x in grp),
                skeletons=tuple(skeletons[x] for x in grp),
                min_process_similarity=round(min(p_scores), 4),
                mean_process_similarity=round(sum(p_scores) / len(p_scores), 4),
                max_matter_cosine=round(max(m_scores), 4),
                raw_span_closure=tuple(raw_spans),
            )
        )
    s2_candidates.sort(key=lambda c: (-len(c.line_ids), -c.mean_process_similarity, c.surface_id))

    filtered_mono = tuple(eligible_lines[i].line_id for i in range(m_cnt) if not nontrivial_flags[i])
    s1_lids = {lid for grp in s1_trees.values() for lid in grp}
    unresolved = tuple(
        ln.line_id for ln in lines if ln.line_id not in participating and ln.line_id not in s1_lids
    )
    return QuadrantSurfaceReport(
        surface3_recurrence_groups=s3_groups,
        surface1_parallel_trees=s1_trees,
        surface2_cross_domain=tuple(s2_candidates),
        filtered_monotonic_lines=filtered_mono,
        unresolved_line_ids=unresolved,
    )


def audit_h1b_falsification(
    *,
    llm_morphism_surface2_f1: float,
    llm_morphism_false_surface_rate: float,
    pgeo_surface2_f1: float,
    pgeo_false_surface_rate: float,
    min_f1_gain_pp: float = 8.0,
    min_false_surface_drop_pp: float = 25.0,
) -> dict[str, Any]:
    """Design Doc §9.3 H1b Kill Criterion: cut LLM process projection unless F1 gain >= +8 pp OR false-surface drop >= 25 pp."""
    delta_f1 = round(llm_morphism_surface2_f1 - pgeo_surface2_f1, 2)
    false_drop = round(pgeo_false_surface_rate - llm_morphism_false_surface_rate, 2)
    passed = (delta_f1 >= min_f1_gain_pp) or (false_drop >= min_false_surface_drop_pp)
    return {
        "h1b_passed": passed,
        "verdict": "KEEP_LLM_BATCH_MORPHISM" if passed else "VETO_CUT_LLM_USE_PGEO",
        "delta_surface2_f1_pp": delta_f1,
        "false_surface_drop_pp": false_drop,
        "thresholds": {"min_f1_gain_pp": min_f1_gain_pp, "min_false_surface_drop_pp": min_false_surface_drop_pp},
    }


# ---------------------------------------------------------------------------
# Exp v4.2.1 (H-ProcessNav-IntraSB): Natural-language V_process projection
# covering BOTH mature Lines (m >= 3) AND standalone intra-SB tension blocks (m = 1..2)
# ---------------------------------------------------------------------------

_SYNTAX_ENTITY_STRIP_PATS: tuple[re.Pattern[str], ...] = (
    re.compile(r"`[^`]{1,120}`"),
    re.compile(r"https?://\S+"),
    re.compile(r"(?:^|(?<=[\s(（\[【:,：]))(?:/[A-Za-z0-9._-]+)+/?"),
    re.compile(r"(?<![A-Za-z0-9_])[A-Za-z0-9_]+(?:[./_-][A-Za-z0-9_]+)+(?![A-Za-z0-9_])"),
    re.compile(r"(?<![0-9])\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?(?![0-9])"),
    re.compile(r"(?<![A-Za-z0-9_])[A-Za-z][A-Za-z0-9]*(?![A-Za-z0-9_])"),
    re.compile(r"(?:(?:19|20)\d{2}\s*年\s*)?\d{1,2}\s*月\s*\d{1,2}\s*[日号]"),
    re.compile(r"[$€£¥]?\s*-?\d+(?:[.,:]\d+)*\s*%?"),
)

# Universal systems & epistemic failure-mode primitives (100% domain-agnostic)
_NOMINAL_SURFACE_RE = re.compile(
    r"(?:正常|就绪|通过|成功|绿灯|全绿|无报错|不报错|无.*?错误|误标.*?无|误报.*?正常|"
    r"在线|可用|跑通|返回正常|状态正常|未报错|无异常|看似正常|表面正常|存活|运行中)"
)
_SILENT_FAILURE_RE = re.compile(
    r"(?:为空|空数组|空列表|缺失|漏掉|遗漏|漏拷|漏发|漏报|丢弃|丢失|丢单|吞没|吞掉|"
    r"未触发|未生效|不生效|没生效|静默|未写入|跳过|忽略|没执行|未执行|未落盘|未落库|"
    r"未入账|未送达|未投递|不同步|未同步|脱节|失效|无输出|空跑|空转|被截断|拦截|"
    r"被限流|限流吞|被过滤|被屏蔽|静默失败)"
)
_CONCURRENCY_LOCK_RE = re.compile(
    r"(?:并发|锁等待|死锁|阻塞|超时|竞争|串线|串场|污染|覆盖|隔离|串行)"
)
_DIAG_FIX_RE = re.compile(
    r"(?:排查|定位|根因|诊断|查明|发现|补报|补发).{0,48}"
    r"(?:修复|补全|补齐|补报|改用|替换|重算|锁定|加固|校验|验证|解决)"
)
_ROLLBACK_GUARD_RE = re.compile(
    r"(?:回滚|撤回|废除|弃用|推翻|禁止|严禁|红线|护栏|硬约束|守卫|防吞并)"
)

_EP_NATURAL_MAP: dict[str, str] = {
    "[显式保留非移除刚性约束并在新证据下重算模型]": "显式保留底层刚性约束条件并在新证据下重新计算模型",
    "[遭遇底层刚性边界约束或同源故障域反例证伪]": "遭遇底层刚性边界约束或同源故障域反例证伪原假设",
    "[静默删去层级使能条件向全局跨层无条件外推]": "静默删去前提使能条件而将局部能力无条件外推至全局",
    "[验证局部能力有效或表层封装接口调用便利]": "局部接口封装看似调用便利且样本内表现良好",
}


def build_llm_delexicalize_unified_prompt(
    items: Sequence[tuple[str, Sequence[str]]],
) -> str:
    """Single-batch slow-path prompt covering BOTH mature Lines (`m >= 3`) AND standalone
    tension-bearing SBs (`m = 1..2`), emitting natural-language mechanism prose aligned
    with natural-language queries (zero bracketed pseudo-tags)."""
    blocks_txt = []
    for item_id, txts in items:
        steps = "\n".join(f"  Step {i + 1}: {t}" for i, t in enumerate(txts))
        blocks_txt.append(f"[{item_id}]\n{steps}")
    joined = "\n\n".join(blocks_txt)
    return (
        "You are the LCE Natural-Language Process-Subspace Projector (`V_process`).\n"
        "For each trajectory OR standalone atomic diagnostic block below, write ONE concise "
        "natural-language Chinese mechanism sentence (20-45 chars) describing the abstract "
        "cause-effect/failure-resolution dynamic (appearance -> hidden failure -> fix/guard).\n"
        "STRICT RULES:\n"
        "1. Strip ALL concrete domain nouns, project/product names, filenames, IPs, symbols, and numbers.\n"
        "2. Write plain natural prose matching how a user asks about abstract patterns — DO NOT use "
        "`[...]` brackets or `->` arrows.\n"
        "3. For routine factual notes without failure or pivot, write a brief natural delexicalized "
        "activity summary (10-20 chars, varied to match the action — do NOT emit identical boilerplate).\n"
        '4. Output ONLY a valid JSON object mapping EVERY input id to its string: `{"N1": "...", ...}`.\n\n'
        f"{joined}\n"
    )


def strip_syntax_entities(text: str) -> str:
    """Pure syntactic delexicalizer (zero rules/templates): strips concrete paths, code
    identifiers, ASCII tech tokens, IPs, dates, and numbers while preserving natural prose."""
    cleaned = (text or "").strip()
    if not cleaned:
        return ""
    for pat in _SYNTAX_ENTITY_STRIP_PATS:
        cleaned = pat.sub(" ", cleaned)
    cleaned = re.sub(r"[\"'“”‘’()（）\[\]【】<>《》|\\/:;；,，。！？!?]+", " ", cleaned)
    return re.sub(r"\s{2,}", " ", cleaned).strip()


def delexicalize_to_process_natural(
    text: str,
    *,
    neighbor_context: str = "",
) -> tuple[str, bool]:
    """Strictly domain-agnostic natural-language V_process projection.

    Returns `(natural_process_sig, is_nontrivial)`. Strips concrete identifiers, paths,
    ASCII tech tokens, IPs, dates, and numbers while preserving each block's distinct
    natural-language action/mechanism prose (preventing identical-template collapse in
    whitened Null-Z scoring). Covers both `m = 1` standalone intra-SB tension blocks and
    `m >= 2` causal chains.
    """
    raw = (text or "").strip()
    if not raw:
        return "", False

    has_raw_nominal = bool(_NOMINAL_SURFACE_RE.search(raw))
    has_raw_silent = bool(_SILENT_FAILURE_RE.search(raw))
    has_nb_nominal = bool(neighbor_context and _NOMINAL_SURFACE_RE.search(neighbor_context))

    clauses: list[str] = []
    if has_raw_silent and (has_raw_nominal or has_nb_nominal):
        clauses.append("表层状态全绿无报错但下游核心动作静默失效被吞没或未生效")
    if _CONCURRENCY_LOCK_RE.search(raw):
        clauses.append("并发状态冲突或资源阻塞触发隔离与串行重构")
    if _ROLLBACK_GUARD_RE.search(raw):
        clauses.append("推翻旧方案执行状态回滚并增设刚性约束护栏")
    if _DIAG_FIX_RE.search(raw):
        clauses.append("排查定位隐蔽根因后补全约束并验证修复")

    ep_role = classify_step_epistemic_roles([raw])[0]
    ep_prose = _EP_NATURAL_MAP.get(ep_role)
    if ep_prose and ep_prose not in clauses:
        clauses.append(ep_prose)

    cleaned = raw
    for pat in _SYNTAX_ENTITY_STRIP_PATS:
        cleaned = pat.sub(" ", cleaned)
    cleaned = re.sub(r"[\"'“”‘’()（）\[\]【】<>《》|\\/:;；,，。！？!?]+", " ", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    cjk_cnt = sum(1 for ch in cleaned if "\u4e00" <= ch <= "\u9fff")

    is_nontrivial = len(clauses) > 0
    parts: list[str] = []
    if clauses:
        parts.append("，".join(clauses))
    if cjk_cnt >= 6:
        parts.append(cleaned)
    sig = "：".join(parts) if parts else "阶段状态观测与常规推进"
    return sig, is_nontrivial


def delexicalize_to_process_skeleton(
    text: str,
    *,
    line_skeleton: str = "",
) -> str:
    """Backward-compatible wrapper returning the natural-language V_process projection."""
    sig, _ = delexicalize_to_process_natural(text, neighbor_context=line_skeleton)
    return sig


def build_process_nav_index_artifacts(
    sb_texts: Sequence[str],
    sb_sessions: Sequence[str],
    active_sb_mask: np.ndarray,
    v_sbs_iso: np.ndarray,
    encode_fn: Callable[[list[str]], np.ndarray],
    *,
    block_ids: Sequence[str] = (),
    neighbor_contexts: Sequence[str] = (),
    b_blocks: Sequence[BitemporalBlock] = (),
    mature_lines: Sequence[LineTrajectory] = (),
    custom_process_sigs: Mapping[str, str] | None = None,
    max_matter_cos: float = 0.35,
    min_proc_cos: float = 0.72,
    max_s2_neighbors_per_sb: int = 8,
) -> tuple[list[str], np.ndarray, np.ndarray, dict[int, set[int]], np.ndarray]:
    """Offline slow-path builder for natural-language V_process embeddings & cross-domain Surface-2.

    Covers BOTH mature Lines (`m >= 3`) AND standalone intra-SB tension blocks (`m = 1..2`),
    accepting optional slow-path single-batch LLM `custom_process_sigs` while restricting
    Surface-2 cross-domain sibling edges to non-trivial mechanism blocks satisfying
    `centered_matter_cos < max_matter_cos` (0.35).
    """
    n = len(sb_texts)
    if n == 0:
        return (
            [],
            np.zeros((1, 1), dtype=np.float32),
            np.zeros((0, 1), dtype=np.float32),
            {},
            np.zeros(0, dtype=np.float32),
        )

    line_ctx_by_bid: dict[str, str] = {}
    if b_blocks and mature_lines:
        blk_map = {b.block_id: b for b in b_blocks}
        for ln in mature_lines:
            if len(ln.block_ids) < 2:
                continue
            joined = " ".join(blk_map[bid].text for bid in ln.block_ids if bid in blk_map)
            for bid in ln.block_ids:
                line_ctx_by_bid.setdefault(bid, joined)

    routine_sentinels = {"", "常规进展记录", "阶段状态观测与常规推进"}
    proc_sigs: list[str] = []
    nontrivial = np.zeros(n, dtype=np.float32)
    for idx, txt in enumerate(sb_texts):
        bid = block_ids[idx] if idx < len(block_ids) else ""
        if custom_process_sigs is not None and bid in custom_process_sigs:
            raw_sig = (custom_process_sigs[bid] or "").strip()
            sig = raw_sig if raw_sig else "常规进展记录"
            is_nt = sig not in routine_sentinels and len(sig) >= 8
        else:
            nb_ctx = neighbor_contexts[idx] if idx < len(neighbor_contexts) else ""
            ln_ctx = line_ctx_by_bid.get(bid, "")
            merged_ctx = f"{nb_ctx} {ln_ctx}".strip()
            sig, is_nt = delexicalize_to_process_natural(txt, neighbor_context=merged_ctx)
        proc_sigs.append(sig)
        if is_nt and active_sb_mask[idx] > 0:
            nontrivial[idx] = 1.0

    raw_pvecs = encode_fn(proc_sigs).astype(np.float32)
    raw_pvecs /= np.maximum(np.linalg.norm(raw_pvecs, axis=1, keepdims=True), 1e-8)
    valid_idxs = [i for i in range(n) if active_sb_mask[i] > 0]
    if len(valid_idxs) >= 4:
        proc_mean = np.mean(raw_pvecs[valid_idxs], axis=0, keepdims=True).astype(np.float32)
        p_c = raw_pvecs - proc_mean
        v_proc_iso = (p_c / (np.linalg.norm(p_c, axis=1, keepdims=True) + 1e-12)).astype(np.float32)
    else:
        proc_mean = np.zeros((1, raw_pvecs.shape[1]), dtype=np.float32)
        v_proc_iso = raw_pvecs

    # Cross-domain Surface-2 isomorphic siblings over NON-TRIVIAL process blocks only
    nt_idxs = [i for i in valid_idxs if nontrivial[i] > 0]
    s2_sibs: dict[int, set[int]] = {}
    if len(nt_idxs) >= 2 and len(v_sbs_iso) == n:
        p_sub = v_proc_iso[nt_idxs]
        m_sub = v_sbs_iso[nt_idxs]
        p_sim = p_sub @ p_sub.T
        m_sim = m_sub @ m_sub.T
        for a_pos, bi in enumerate(nt_idxs):
            cands: list[tuple[float, int]] = []
            for b_pos, bj in enumerate(nt_idxs):
                if a_pos == b_pos or sb_sessions[bi] == sb_sessions[bj]:
                    continue
                if float(m_sim[a_pos, b_pos]) >= max_matter_cos:
                    continue
                ps = float(p_sim[a_pos, b_pos])
                if ps >= min_proc_cos:
                    cands.append((ps, bj))
            if cands:
                cands.sort(key=lambda x: -x[0])
                s2_sibs[bi] = {bj for _, bj in cands[:max_s2_neighbors_per_sb]}

    return proc_sigs, proc_mean, v_proc_iso, s2_sibs, nontrivial
