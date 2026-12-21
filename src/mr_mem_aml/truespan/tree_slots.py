"""Four-Slot Cognitive Partitioning, Stable Key Addressing & Work-Profile Hierarchy Helpers (0 LLM).

Pure read-only domain helpers shared by `project_tree.py` (full forest build) and
`tree_store.py` (O(k) dirty-path local subtree refresh).
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

from ._utils import (
    extract_path_repo_and_module,
    extract_scope_repo_slug,
    parse_branch_state,
    sb_num_sort_key,
    sha256_text,
    slugify_tree_key,
)
from .engine import StoredSB, TrueSpanStore
from .tree_anchors import (
    SubLineNode,
    _anchor_cosine,
    _compute_csls,
    _extract_module_identifiers,
)

if TYPE_CHECKING:
    from .project_tree import ProjectTreeConfig

_HARD_ERROR_CUE_RE = re.compile(
    r"(?:error|exception|traceback|fail|crash|timeout|deadlock|bug|leak|corrupt|40[134]|50[023]"
    r"|报错|失败|故障|证伪|打回|泄漏|残影|吞掉|阻塞|死锁|超时|崩溃|回滚)",
    re.IGNORECASE,
)


class StretchOverlay(Protocol):
    stretch_id: str
    member_sb_ids: Sequence[str]
    known_at: str
    occurred_start: str
    occurred_end: str
    arc_type: str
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


@dataclass(frozen=True)
class ScarRecord:
    """Hard negative lesson / falsified path record anchored to explicit evidence."""

    scar_id: str
    kind: str  # "contradiction" | "abandoned_branch" | "stretch_rupture"
    falsified_sb_id: str | None
    refuting_sb_ids: tuple[str, ...]
    stretch_id: str | None
    module_ids: tuple[str, ...]
    rupture_summary: str
    guard_summary: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "scar_id": self.scar_id,
            "kind": self.kind,
            "falsified_sb_id": self.falsified_sb_id,
            "refuting_sb_ids": list(self.refuting_sb_ids),
            "stretch_id": self.stretch_id,
            "module_ids": list(self.module_ids),
            "rupture_summary": self.rupture_summary,
            "guard_summary": self.guard_summary,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ScarRecord:
        return cls(
            scar_id=str(data.get("scar_id") or ""),
            kind=str(data.get("kind") or "contradiction"),
            falsified_sb_id=(
                str(data["falsified_sb_id"]) if data.get("falsified_sb_id") else None
            ),
            refuting_sb_ids=tuple(str(x) for x in (data.get("refuting_sb_ids") or ()) if str(x)),
            stretch_id=str(data["stretch_id"]) if data.get("stretch_id") else None,
            module_ids=tuple(str(x) for x in (data.get("module_ids") or ()) if str(x)),
            rupture_summary=str(data.get("rupture_summary") or ""),
            guard_summary=str(data.get("guard_summary") or ""),
        )


@dataclass
class _ClusterState:
    cid: int
    subline_indices: list[int]
    active_sb_set: set[str]
    children: list[_ClusterState]
    merge_cohesions: list[float]
    depth: int
    explicit_repo_slug: str = ""
    explicit_module_slug: str = ""
    shared_subline_indices: tuple[int, ...] = ()


def _passes_stretch_scar_gate(st: StretchOverlay, sb_by_id: Mapping[str, StoredSB]) -> bool:
    """Anchor admission gate: keep only hard operational/code/error ruptures, drop small-talk."""
    rupture = st.slot_rupture.strip()
    operator = st.slot_operator.strip()
    if not rupture or not operator:
        return False
    combined = f"{rupture} {operator} {st.slot_diagnosis}"
    if st.arc_type and st.arc_type not in ("", "ROUTINE_LINEAR"):
        return True
    if _extract_module_identifiers(combined) or _HARD_ERROR_CUE_RE.search(combined):
        return True
    return any(
        _extract_module_identifiers(sb_by_id[gid].text)
        for gid in st.member_sb_ids
        if gid in sb_by_id
    )


def derive_four_slots(
    store: TrueSpanStore,
    uniq_sbs: Sequence[str],
    node_sublines: Sequence[SubLineNode],
    matched_stretches: Sequence[StretchOverlay],
    open_frontier_ids: AbstractSet[str] | None,
) -> tuple[tuple[str, ...], tuple[ScarRecord, ...], tuple[str, ...], tuple[str, ...]]:
    """Deterministically partition a node's active SBs & Stretches into 4 mutually exclusive views:
    `(contracts, scars, frontier, tentative_sb_ids)`.
    """
    sb_by_id = store.block_by_id
    open_set = set(open_frontier_ids) if open_frontier_ids else set()
    folded_closed_heads: set[str] = set()
    for sl in node_sublines:
        for head_id, members in sl.folded_map.items():
            if len(members) >= 2:
                folded_closed_heads.add(head_id)

    contracts: list[str] = []
    scars: list[ScarRecord] = []
    frontier: list[str] = []
    tentative: list[str] = []

    for gid in uniq_sbs:
        blk = sb_by_id.get(gid)
        if blk is None or blk.lifecycle != "active" or blk.forgets:
            continue
        br_state, _ = parse_branch_state(blk.facets)
        if br_state == "tentative":
            tentative.append(gid)
            continue

        active_refuters = tuple(
            sorted(
                (
                    r
                    for r in blk.contradicted_by
                    if r in sb_by_id and sb_by_id[r].lifecycle == "active"
                ),
                key=sb_num_sort_key,
            )
        )
        active_updaters = [
            u for u in blk.updated_by if u in sb_by_id and sb_by_id[u].lifecycle == "active"
        ]
        active_conts = [
            c for c in blk.continued_by if c in sb_by_id and sb_by_id[c].lifecycle == "active"
        ]

        if br_state == "abandoned":
            mods = _extract_module_identifiers(blk.text)
            guard = " | ".join(sb_by_id[r].text for r in active_refuters) if active_refuters else ""
            scars.append(
                ScarRecord(
                    scar_id=f"scar_x_{gid}",
                    kind="abandoned_branch",
                    falsified_sb_id=gid,
                    refuting_sb_ids=active_refuters,
                    stretch_id=None,
                    module_ids=mods,
                    rupture_summary=blk.text,
                    guard_summary=guard or "abandoned tentative branch",
                )
            )
            continue

        if active_refuters:
            mods_set = set(_extract_module_identifiers(blk.text))
            for r in active_refuters:
                mods_set.update(_extract_module_identifiers(sb_by_id[r].text))
            scars.append(
                ScarRecord(
                    scar_id=f"scar_c_{gid}",
                    kind="contradiction",
                    falsified_sb_id=gid,
                    refuting_sb_ids=active_refuters,
                    stretch_id=None,
                    module_ids=tuple(sorted(mods_set)),
                    rupture_summary=blk.text,
                    guard_summary=" | ".join(sb_by_id[r].text for r in active_refuters),
                )
            )
            continue

        if active_updaters:
            continue

        if blk.standing or (gid in folded_closed_heads and gid not in open_set):
            contracts.append(gid)
        elif not active_conts or gid in open_set:
            frontier.append(gid)

    for st in matched_stretches:
        if not _passes_stretch_scar_gate(st, sb_by_id):
            continue
        mods_set = set(
            _extract_module_identifiers(f"{st.slot_rupture} {st.slot_operator} {st.slot_diagnosis}")
        )
        for mg in st.member_sb_ids:
            if mg in sb_by_id:
                mods_set.update(_extract_module_identifiers(sb_by_id[mg].text))
        scars.append(
            ScarRecord(
                scar_id=f"scar_s_{st.stretch_id}",
                kind="stretch_rupture",
                falsified_sb_id=None,
                refuting_sb_ids=tuple(sorted(st.member_sb_ids, key=sb_num_sort_key)),
                stretch_id=st.stretch_id,
                module_ids=tuple(sorted(mods_set)),
                rupture_summary=st.slot_rupture.strip(),
                guard_summary=st.slot_operator.strip(),
            )
        )

    contracts.sort(key=sb_num_sort_key)
    frontier.sort(key=sb_num_sort_key)
    tentative.sort(key=sb_num_sort_key)
    scars.sort(key=lambda s: s.scar_id)
    return tuple(contracts), tuple(scars), tuple(frontier), tuple(tentative)


def compute_stable_key(
    *,
    profile_mode: str,
    root_anchors: Sequence[str],
    parent_key: str,
    explicit_repo_slug: str = "",
    explicit_module_slug: str = "",
    fallback_seed: str = "",
) -> str:
    """Compute a corpus-order-invariant `stable_key` anchored to repo/module or top-2 IDF anchors."""
    if profile_mode == "work":
        if not parent_key and explicit_repo_slug:
            return f"pt_work_{slugify_tree_key(explicit_repo_slug, max_len=28)}"
        if parent_key and explicit_module_slug:
            return f"{parent_key}__{slugify_tree_key(explicit_module_slug, max_len=28)}"
    top2 = sorted(a.strip().lower() for a in root_anchors[:2] if a and a.strip())
    if not top2:
        top2 = [fallback_seed or "node"]
    h6 = sha256_text("|".join(top2))[:6]
    slug = slugify_tree_key(top2[0], max_len=20)
    if parent_key:
        return f"{parent_key}__{slug}_{h6}"
    return f"pt_emg_{slug}_{h6}"


def infer_work_repo_and_modules(
    store: TrueSpanStore,
    sublines: Sequence[SubLineNode],
    scope_index: Mapping[str, Mapping[str, Any]] | None,
) -> tuple[dict[int, str], dict[int, tuple[str, ...]]]:
    """Infer deterministic Depth-1 repo slug and Depth-2 module keys per SubLine for `work` mode."""
    sl_scope_repo: dict[int, str] = {}
    sl_path_repos: dict[int, Counter[str]] = {}
    sl_modules: dict[int, list[str]] = {}
    corpus_repo_df: Counter[str] = Counter()

    for idx, sl in enumerate(sublines):
        sc_votes: Counter[str] = Counter()
        if scope_index is not None:
            for gid in sl.active_sb_ids:
                blk = store.block_by_id.get(gid)
                if blk is None:
                    continue
                for sid in blk.spans:
                    meta = scope_index.get(sid)
                    rslug = extract_scope_repo_slug(meta.get("sc") if meta else None)
                    if rslug:
                        sc_votes[rslug] += 1
        if sc_votes:
            sl_scope_repo[idx] = sc_votes.most_common(1)[0][0]

        p_votes: Counter[str] = Counter()
        mods: list[str] = []
        for mid in sl.module_ids:
            rslug, mkey = extract_path_repo_and_module(mid)
            if rslug:
                p_votes[rslug] += 1
            if mkey and mkey not in mods:
                mods.append(mkey)
        sl_path_repos[idx] = p_votes
        sl_modules[idx] = mods
        for rslug in p_votes:
            corpus_repo_df[rslug] += 1

    sl_repo: dict[int, str] = {}
    for idx in range(len(sublines)):
        if idx in sl_scope_repo:
            sl_repo[idx] = sl_scope_repo[idx]
            continue
        p_votes = sl_path_repos[idx]
        if p_votes:
            best_r, best_cnt = p_votes.most_common(1)[0]
            if corpus_repo_df[best_r] >= 2 or best_cnt >= 2:
                sl_repo[idx] = best_r
    return sl_repo, {k: tuple(v) for k, v in sl_modules.items()}


def build_work_module_children(
    sl_idxs: Sequence[int],
    sublines: Sequence[SubLineNode],
    sl_modules: Mapping[int, tuple[str, ...]],
    sl_vecs: np.ndarray,
    sl_anchors: Sequence[Mapping[str, float]],
    cfg: ProjectTreeConfig,
) -> list[_ClusterState]:
    """Partition a Depth-1 `work` repo root into Depth-2 module branches with `<= 2` shared mounts."""
    total_sbs = len({gid for i in sl_idxs for gid in sublines[i].active_sb_ids})
    if len(sl_idxs) < 2 or total_sbs < 4:
        return []

    def _bucket_by_level(use_subsystem: bool) -> dict[str, list[int]]:
        buckets: dict[str, list[int]] = defaultdict(list)
        for idx in sl_idxs:
            mods = sl_modules.get(idx, ())
            if not mods:
                continue
            keys = [m.split(".", 1)[0] if use_subsystem and "." in m else m for m in mods]
            primary = Counter(keys).most_common(1)[0][0]
            buckets[primary].append(idx)
        return {
            k: v
            for k, v in buckets.items()
            if len({g for i in v for g in sublines[i].active_sb_ids}) >= 2
        }

    chosen = _bucket_by_level(use_subsystem=True)
    if len(chosen) < 2:
        chosen = _bucket_by_level(use_subsystem=False)

    if len(chosen) < 2:
        sub_cap = max(2, int(math.ceil(cfg.sub_max_share * total_sbs)))
        if len(sl_idxs) < 4:
            return []
        local_cos = np.clip(sl_vecs[list(sl_idxs)] @ sl_vecs[list(sl_idxs)].T, -1.0, 1.0)
        np.fill_diagonal(local_cos, -2.0)
        l_csls, _ = _compute_csls(local_cos, min(cfg.csls_k, len(sl_idxs) - 1))
        groups: list[list[int]] = [[i] for i in sl_idxs]
        while len(groups) > 2:
            best_pair: tuple[float, int, int] | None = None
            for gi in range(len(groups)):
                for gj in range(gi + 1, len(groups)):
                    sbs_union = len(
                        {g for idx in groups[gi] + groups[gj] for g in sublines[idx].active_sb_ids}
                    )
                    if sbs_union > sub_cap:
                        continue
                    pos_i = [sl_idxs.index(x) for x in groups[gi]]
                    pos_j = [sl_idxs.index(x) for x in groups[gj]]
                    sim = float(np.mean(local_cos[np.ix_(pos_i, pos_j)]))
                    csls_v = float(np.mean(l_csls[np.ix_(pos_i, pos_j)]))
                    if sim >= cfg.min_centered_cos and csls_v >= cfg.min_csls:
                        if best_pair is None or sim > best_pair[0]:
                            best_pair = (sim, gi, gj)
            if best_pair is None:
                break
            _, gi, gj = best_pair
            groups[gi] = sorted(groups[gi] + groups[gj])
            groups.pop(gj)
        valid = [
            g for g in groups if len({sb for i in g for sb in sublines[i].active_sb_ids}) >= 2
        ]
        if len(valid) < 2:
            return []
        return [
            _ClusterState(
                cid=ci,
                subline_indices=g,
                active_sb_set={sb for i in g for sb in sublines[i].active_sb_ids},
                children=[],
                merge_cohesions=[],
                depth=2,
            )
            for ci, g in enumerate(sorted(valid, key=lambda g: (-len(g), g[0])))
        ]

    mod_names = sorted(
        chosen.keys(),
        key=lambda m: (-len({g for i in chosen[m] for g in sublines[i].active_sb_ids}), m),
    )
    mod_sls: dict[str, list[int]] = {m: sorted(chosen[m]) for m in mod_names}
    mod_shared: dict[str, list[int]] = {m: [] for m in mod_names}
    mounted_in: dict[int, list[str]] = defaultdict(list)
    for m in mod_names:
        for idx in mod_sls[m]:
            mounted_in[idx].append(m)

    mod_centroids = {}
    mod_anchors = {}
    for m in mod_names:
        v = np.sum(sl_vecs[mod_sls[m]], axis=0)
        mod_centroids[m] = (v / max(float(np.linalg.norm(v)), 1e-8)).astype(np.float32)
        acc: dict[str, float] = defaultdict(float)
        for idx in mod_sls[m]:
            for tok, w in sl_anchors[idx].items():
                acc[tok] += w
        mod_anchors[m] = acc

    for idx in sl_idxs:
        if len(mounted_in[idx]) >= cfg.max_trees_per_subline:
            continue
        sl_mkeys = {m.split(".", 1)[0] for m in sl_modules.get(idx, ())} | set(
            sl_modules.get(idx, ())
        )
        cands: list[tuple[float, str]] = []
        for m in mod_names:
            if m in mounted_in[idx]:
                continue
            explicit_hit = m in sl_mkeys
            sim = float(np.dot(sl_vecs[idx], mod_centroids[m]))
            a_cos, shared_a = _anchor_cosine(sl_anchors[idx], mod_anchors[m])
            if explicit_hit or (
                sim >= cfg.secondary_mount_cos
                and len(shared_a) >= 1
                and a_cos >= cfg.min_anchor_cos
            ):
                cands.append((1.0 + sim if explicit_hit else sim + 0.3 * a_cos, m))
        cands.sort(reverse=True)
        for _, m in cands:
            if len(mounted_in[idx]) >= cfg.max_trees_per_subline:
                break
            mod_sls[m].append(idx)
            mod_shared[m].append(idx)
            mounted_in[idx].append(m)

    return [
        _ClusterState(
            cid=ci,
            subline_indices=sorted(dict.fromkeys(mod_sls[m])),
            active_sb_set={g for i in mod_sls[m] for g in sublines[i].active_sb_ids},
            children=[],
            merge_cohesions=[],
            depth=2,
            explicit_module_slug=m,
            shared_subline_indices=tuple(sorted(dict.fromkeys(mod_shared[m]))),
        )
        for ci, m in enumerate(mod_names)
    ]


__all__ = [
    "ScarRecord",
    "StretchLinkOverlay",
    "StretchOverlay",
    "build_work_module_children",
    "compute_stable_key",
    "derive_four_slots",
    "infer_work_repo_and_modules",
]
