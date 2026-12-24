"""Compound multi-clause query probing and forgets-safe co-message evidence completion.

Addresses two structural recall bottlenecks on dense analytical / multi-domain corpora:
1. Compound queries referencing multiple distinct domains in one turn suffer single-vector
   embedding dilution and single-spike Null-Z masking across secondary pillars.
2. Fine-grained sub-message span segmentation (essential for co-located `forgets` redaction)
   can leave sibling parts of an active-bound clean message—or its immediate unbound assistant
   reply—excluded or falsely marked `NOOP` when a compiler cites only 1-2 representative spans.

Every helper enforces strict fail-closed boundaries:
- Messages touching any `sealed_span_ids`, archived block, or `forgets` turn (`msg_idx +/- 1`)
  are NEVER unmasked or expanded.
- Expansion is query-gated (`max(z_sp, z_sp_opt) >= gate_z`) so peripheral DAG-hop / background
  blocks never inflate readout tokens.
- All candidate spans must pass `eff_sp_mask` (bitemporal `as_of` + tenant/scope + sealing).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

import numpy as np

_CLAUSE_SEP_RE = re.compile(
    r"(?:[；;。？！\n]+|(?<=\S)、(?=\S)|"
    r"，(?:以及在|以及|并且|同时|和对|并|与|再|还|另外)|"
    r"以及|并且|\band\b|\bversus\b|\bvs\.?\b)",
    re.IGNORECASE,
)
_EN_WORD_RE = re.compile(r"[A-Za-z0-9_]+")


def _count_cjk(text: str) -> int:
    return sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")


def extract_compound_clause_probes(core_q: str, *, max_clauses: int = 5) -> list[str]:
    """Deterministically split genuinely long compound queries into independent clause probes.

    Returns ``[]`` for short or single-topic queries so the single-probe path stays bit-exact.
    """
    q = (core_q or "").strip()
    if not q:
        return []
    if _count_cjk(q) < 36 and len(_EN_WORD_RE.findall(q)) < 22:
        return []
    parts = [p.strip(" ，,、；;：:（）()\"'“”") for p in _CLAUSE_SEP_RE.split(q)]
    good: list[str] = []
    seen: set[str] = set()
    for part in parts:
        if not part or part in seen:
            continue
        if _count_cjk(part) >= 8 or len(_EN_WORD_RE.findall(part)) >= 4:
            seen.add(part)
            good.append(part)
    if len(good) < 2:
        return []
    return good[:max_clauses]


def collect_protected_forget_turns(store: Any) -> set[tuple[str, int]]:
    """Return all `(session_id, msg_idx)` turns (plus +/-1 neighbors) touched by sealing/forgets."""
    archived_sids: set[str] = set()
    for blk in store.blocks:
        if blk.lifecycle != "active" or getattr(blk, "forgets", None):
            archived_sids.update(blk.spans)
    sealed_sids: set[str] = getattr(store, "sealed_span_ids", set())
    protected: set[tuple[str, int]] = set()
    for sp in store.spans:
        if sp.span_id in sealed_sids or sp.span_id in archived_sids:
            sid, midx = sp.session_id, sp.msg_idx
            protected.add((sid, midx))
            protected.add((sid, midx - 1))
            protected.add((sid, midx + 1))
    return protected


def compute_effective_noop_span_ids(
    store: Any,
    span_id_to_idx: dict[str, int],
) -> set[str]:
    """Return effective NOOP span IDs without silencing siblings of active-bound clean messages.

    - Standalone routine NOOP turns remain masked in `effective_noop`.
    - Sibling spans of a *clean* message already bound to an active SB are never silenced as NOOP.
    - Messages in `protected_forget_turns` remain untouched.
    """
    raw_noop: set[str] = set(getattr(store, "noop_span_ids", ()))
    if not raw_noop:
        return set()
    protected_turns = collect_protected_forget_turns(store)
    sealed_sids: set[str] = getattr(store, "sealed_span_ids", set())

    by_msg: dict[tuple[str, int], list[int]] = {}
    for si, sp in enumerate(store.spans):
        by_msg.setdefault((sp.session_id, sp.msg_idx), []).append(si)

    active_bound_clean_msgs: set[tuple[str, int]] = set()
    for blk in store.blocks:
        if blk.lifecycle != "active":
            continue
        for sid in blk.spans:
            si_opt = span_id_to_idx.get(sid)
            if si_opt is None or sid in sealed_sids:
                continue
            mk = (store.spans[si_opt].session_id, store.spans[si_opt].msg_idx)
            if mk not in protected_turns:
                active_bound_clean_msgs.add(mk)

    effective_noop = set(raw_noop)
    for mk in active_bound_clean_msgs:
        for si in by_msg.get(mk, ()):
            effective_noop.discard(store.spans[si].span_id)
    return effective_noop


def _span_peak_z(si: int, z_sp: np.ndarray, z_sp_opt: np.ndarray | None) -> float:
    z1 = float(z_sp[si]) if si < len(z_sp) else -999.0
    z2 = float(z_sp_opt[si]) if (z_sp_opt is not None and si < len(z_sp_opt)) else -999.0
    return max(z1, z2)


def _select_query_aligned_spans(
    cand_sis: Sequence[int],
    *,
    ro: Any,
    z_sp: np.ndarray,
    z_sp_opt: np.ndarray | None,
    q_vecs: np.ndarray | None,
    z_thr: float,
    z_opt_thr: float,
    cos_thr: float,
    top_cos_k: int = 2,
) -> list[int]:
    picked: set[int] = set()
    for si in cand_sis:
        if si < len(z_sp) and float(z_sp[si]) >= z_thr:
            picked.add(si)
        elif z_sp_opt is not None and si < len(z_sp_opt) and float(z_sp_opt[si]) >= z_opt_thr:
            picked.add(si)
    if q_vecs is not None and len(q_vecs) > 0 and len(ro.v_spans) > max(cand_sis):
        c_mat = ro.v_spans[list(cand_sis)] @ q_vecs.T
        c_best = np.max(c_mat, axis=1) if c_mat.ndim == 2 else c_mat
        for pos in np.argsort(-c_best)[:top_cos_k]:
            if float(c_best[int(pos)]) >= cos_thr:
                picked.add(cand_sis[int(pos)])
    return sorted(picked)


def _expand_adjacent_assistant_replies(
    store: Any,
    ro: Any,
    out_set: set[int],
    *,
    gated_msgs: set[tuple[str, int]],
    by_msg: dict[tuple[str, int], list[int]],
    protected_turns: set[tuple[str, int]],
    active_bound_msgs: set[tuple[str, int]],
    eff_sp_mask: np.ndarray,
    z_sp: np.ndarray,
    z_sp_opt: np.ndarray | None,
    q_vecs: np.ndarray | None,
) -> None:
    sealed_sids: set[str] = getattr(store, "sealed_span_ids", set())
    for sid_m, midx_m in gated_msgs:
        if not any(store.spans[si].role == "user" for si in by_msg.get((sid_m, midx_m), ())):
            continue
        nxt_k = (sid_m, midx_m + 1)
        if nxt_k in protected_turns or nxt_k in active_bound_msgs:
            continue
        nxt_sis = [
            si
            for si in by_msg.get(nxt_k, ())
            if si < len(eff_sp_mask)
            and eff_sp_mask[si] > 0
            and store.spans[si].span_id not in sealed_sids
            and store.spans[si].role == "assistant"
        ]
        if not nxt_sis:
            continue
        if sum(len(store.spans[si].full_text) for si in nxt_sis) <= 400:
            out_set.update(nxt_sis)
        else:
            out_set.update(
                _select_query_aligned_spans(
                    nxt_sis,
                    ro=ro,
                    z_sp=z_sp,
                    z_sp_opt=z_sp_opt,
                    q_vecs=q_vecs,
                    z_thr=2.6,
                    z_opt_thr=2.9,
                    cos_thr=0.54,
                    top_cos_k=2,
                )
            )


def expand_clean_comessage_spans(
    store: Any,
    ro: Any,
    selected_span_indices: Sequence[int],
    *,
    eff_sp_mask: np.ndarray,
    z_sp: np.ndarray,
    z_sp_opt: np.ndarray | None = None,
    query_texts: Sequence[str] = (),
    encode_fn: Any = None,
    gate_z: float = 1.8,
) -> list[int]:
    """Query-gated completion of clean multi-span messages and unbound direct assistant replies.

    Only messages with at least one selected span exceeding `gate_z` are expanded, keeping
    peripheral DAG/Surface-3 blocks compact while repairing sub-message evidence shredding.
    Never touches `protected_forget_turns` or any span failing `eff_sp_mask`.
    """
    if not selected_span_indices:
        return []
    protected_turns = collect_protected_forget_turns(store)
    sealed_sids: set[str] = getattr(store, "sealed_span_ids", set())
    base_set = set(selected_span_indices)

    gated_msgs = {
        (store.spans[si].session_id, store.spans[si].msg_idx)
        for si in selected_span_indices
        if _span_peak_z(si, z_sp, z_sp_opt) >= gate_z
    }
    if not gated_msgs:
        return sorted(base_set)

    by_msg: dict[tuple[str, int], list[int]] = {}
    for si, sp in enumerate(store.spans):
        by_msg.setdefault((sp.session_id, sp.msg_idx), []).append(si)

    active_bound_msgs = {
        (store.spans[si].session_id, store.spans[si].msg_idx)
        for blk in store.blocks
        if blk.lifecycle == "active"
        for sid in blk.spans
        if sid not in sealed_sids and (si := ro.span_id_to_idx.get(sid)) is not None
    }

    q_vecs: np.ndarray | None = None
    clean_q = [t.strip() for t in query_texts if t and t.strip()]
    if clean_q and encode_fn is not None and len(ro.v_spans) == len(store.spans):
        arr = np.asarray(encode_fn(clean_q), dtype=np.float32)
        if arr.ndim == 2 and arr.shape[1] == ro.v_spans.shape[1]:
            q_vecs = arr

    out_set: set[int] = set(base_set)
    for mk in gated_msgs:
        if mk in protected_turns:
            continue
        m_sis = [
            si
            for si in by_msg.get(mk, ())
            if si < len(eff_sp_mask)
            and eff_sp_mask[si] > 0
            and store.spans[si].span_id not in sealed_sids
        ]
        if len(m_sis) <= 1:
            continue
        if len(m_sis) <= 3 or sum(len(store.spans[si].full_text) for si in m_sis) <= 450:
            out_set.update(m_sis)
            continue
        for pos, si in enumerate(m_sis):
            if si in base_set and _span_peak_z(si, z_sp, z_sp_opt) >= gate_z:
                if pos > 0:
                    out_set.add(m_sis[pos - 1])
                if pos + 1 < len(m_sis):
                    out_set.add(m_sis[pos + 1])
        out_set.update(
            _select_query_aligned_spans(
                m_sis,
                ro=ro,
                z_sp=z_sp,
                z_sp_opt=z_sp_opt,
                q_vecs=q_vecs,
                z_thr=2.4,
                z_opt_thr=2.7,
                cos_thr=0.52,
                top_cos_k=2,
            )
        )

    _expand_adjacent_assistant_replies(
        store,
        ro,
        out_set,
        gated_msgs=gated_msgs,
        by_msg=by_msg,
        protected_turns=protected_turns,
        active_bound_msgs=active_bound_msgs,
        eff_sp_mask=eff_sp_mask,
        z_sp=z_sp,
        z_sp_opt=z_sp_opt,
        q_vecs=q_vecs,
    )
    return sorted(out_set)
