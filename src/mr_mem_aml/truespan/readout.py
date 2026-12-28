"""D3 Pure Stateless Readout Projection (graph closure, 1:1 span deref, visibility masks, time-window, event-window projection, standing/forget readout).

Strict purity invariants: zero service instance references, zero locks, zero D5/D6 sidecar imports.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import numpy as np

from .colocated_redaction import _mask_span_text, build_colocated_span_redactor
from .contract import FORGET_DIRECTIVE_GUARD_RE, en_light_stem, tokenize_mixed
from .retrieval import (
    _RETROSPECTIVE_HORIZON_QUERY_RE,
    D2QueryMasks,
    D2RetrievalResult,
    D2ScoringParams,
    TrueSpanIndex,
    _is_substantive_standing_query,
    dewrap_query,
    retrieve_d2_seeds,
)
from .security import match_scope
from .segmenter import Span
from .store import TrueSpanStore, format_bitemporal_text

_CLAUSE_BOUNDARY_RE = re.compile(r"(?<=[。！？!?\n；;])")

_STANDING_FORMAT_DIRECTIVE_RE = re.compile(
    r"(?:\b(?:output|reply|respond|response|answer|writing|communication|formatting)\s+"
    r"(?:format|style|tone|rule|guideline|preference|in\s+bullet|concisely|briefly)"
    r"|\b(?:always|never|prefer\s+to)\s+(?:reply|respond|answer|format|write|start|end|use\s+(?:bullet|markdown|tables?|json|plain))"
    r"|\b(?:bullet\s*points?|numbered\s+list|markdown|json\s+only|concise\s+(?:answers?|replies|responses?)|"
    r"no\s+emojis?|avoid\s+(?:jargon|emojis?|filler|fluff)|step-by-step\s+(?:format|explanation)|"
    r"plain\s+language|formal\s+tone|casual\s+tone|tl;dr|tldr)\b"
    r"|(?:(?:回复|回答|输出|表达|写作|沟通|交互)(?:时|一律|必须|请|要|格式|风格|语气|口吻|规范)"
    r"|(?:回复|回答|输出)[^\n，。；]{0,8}(?:不要|禁止|不用|切勿|一律|必须|永远)"
    r"|(?:不要|禁止|不用|切勿|别)(?:用|使用)(?:表格|列表|markdown|代码块|表情)"
    r"|(?:分点|要点列表|表格形式|纯中文|纯英文|双语对照|先给结论|先说结论|直接给结论|不客套|禁(?:止|用)表情|格式要求|输出规范)))",
    re.IGNORECASE,
)

_TEMPORAL_EVOLUTION_QUERY_RE = re.compile(
    r"(?:\b(?:chronolog\w*|in\s+(?:what|which|the|correct|proper|chronological|temporal)\s+order|"
    r"order\s+(?:in\s+which|of\s+(?:the\s+)?(?:events|occurrences|items|steps|actions|these|those|happenings)|(?:the|all|these|those|following)\s+(?:events|items|milestones|activities|occurrences|steps|actions))|"
    r"earliest\s+to\s+latest|first\s+to\s+last|oldest\s+to\s+newest|"
    r"which\s+(?:event\s+|one\s+)?(?:came|happened|occurred)\s+(?:first|earlier|last|before|after)|"
    r"(?:evolved|evolution|progression|trajectory|timeline|history\s+of|used\s+to|originally|previously|before\s+(?:switching|changing|moving|updating)))\b"
    r"|(?:按时间|依时间|时间顺序|先后顺序|前后顺序|排列顺序|时间线|先发生|后发生|谁先谁后|哪个先发生|演变|演进|变化历程|变化脉络|最初|之前.*后来|盘点.*变化))",
    re.IGNORECASE,
)

_TOMBSTONE_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "with", "from", "that", "this", "have", "has", "had",
        "what", "when", "where", "which", "who", "how", "about", "user", "assistant",
        "asked", "explicitly", "request", "requested", "forget", "forgot", "please",
        "delete", "deleted", "erase", "erased", "remove", "removed", "retract", "retracted",
        "memory", "remember", "prior", "earlier", "previous", "topic", "details",
        "information", "mention", "mentioned", "told", "said", "personal", "preference",
        "prefer", "recommend", "recommendation", "suggest", "suggestion", "option",
        "would", "could", "should", "they", "their", "them", "your", "you", "are",
        "was", "were", "can", "will", "just", "also", "like", "know", "want",
        "some", "more", "very", "into", "make", "take", "give", "keep", "help",
        "good", "best", "great", "time", "days", "week", "work", "life", "feel",
        "feeling", "think", "need", "going", "there", "here", "been", "being",
        "other", "than", "then", "only", "even", "still", "well", "back", "much",
        "many", "something", "anything", "really", "maybe", "might", "plan",
        "用户", "助手", "要求", "请求", "遗忘", "忘记", "之前", "有关", "关于", "记录",
    }
)


def parse_iso_epoch(ts: str | None) -> float | None:
    """Parse an ISO-8601 date or timestamp into a UTC epoch float."""
    if not ts or not str(ts).strip():
        return None
    raw = str(ts).strip()
    if len(raw) == 10 and raw[4] == "-" and raw[7] == "-":
        raw = raw + "T23:59:59+00:00"
    dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.timestamp()


def _tombstone_content_keys(text: str) -> set[str]:
    """Canonical deduplicated content tokens for tombstone matching (each word counted once)."""
    keys: set[str] = set()
    for t in tokenize_mixed(text):
        if t.startswith("~") or len(t) < 2:
            continue
        low = t.lower()
        if low in _TOMBSTONE_STOPWORDS:
            continue
        if len(low) >= 4 and low.isascii() and low.isalpha():
            st = en_light_stem(low)
            keys.add(st or low)
        else:
            keys.add(low)
    return keys


def build_forget_safe_span_accessor(
    store: Any,
    base_redactor: Callable[[Span], str],
) -> tuple[frozenset[str], Callable[[Span], str]]:
    """Structural readout guard for `forgets`-turn spans & dual-bound assistant confirmation echoes."""
    cmd_blocks = [b for b in store.blocks if getattr(b, "forgets", ())]
    if not cmd_blocks:
        return frozenset(), base_redactor

    cache_sig = (
        len(store.blocks),
        len(store.spans),
        len(store.sealed_span_ids),
        tuple((b.global_id, tuple(b.forgets)) for b in cmd_blocks),
    )
    cached_acc = getattr(store, "_forget_accessor_cache", None)
    if cached_acc is not None and cached_acc[0] == cache_sig:
        sup_cached, ov_cached = cached_acc[1], cached_acc[2]
        if not ov_cached and not sup_cached:
            return frozenset(), base_redactor
        return (
            sup_cached,
            lambda sp: ov_cached[sp.span_id] if sp.span_id in ov_cached else base_redactor(sp),
        )

    active_by_span: dict[str, list[Any]] = {}
    active_by_turn: dict[tuple[str, int], list[Any]] = {}
    for blk in store.blocks:
        if blk.lifecycle == "active":
            for sid in blk.spans:
                active_by_span.setdefault(sid, []).append(blk)
                sp_a = store.span_by_id.get(sid)
                if sp_a is not None:
                    active_by_turn.setdefault((sp_a.session_id, sp_a.msg_idx), []).append(blk)

    unsealed_by_turn: dict[tuple[str, int], list[Any]] = {}
    for sp_u in store.spans:
        if sp_u.span_id not in store.sealed_span_ids:
            unsealed_by_turn.setdefault((sp_u.session_id, sp_u.msg_idx), []).append(sp_u)

    archived_forget_sids: set[str] = set()
    cmd_turns: set[tuple[str, int]] = set()
    cluster_by_span: dict[str, list[Any]] = {}

    for cmd_b in cmd_blocks:
        cluster: list[Any] = [cmd_b]
        for tid in getattr(cmd_b, "forgets", ()):
            tb = store.block_by_id.get(tid)
            if tb is not None and tb not in cluster:
                cluster.append(tb)
        c_sids: set[str] = set()
        c_turns: set[tuple[str, int]] = set()
        for fb in cluster:
            for sid in fb.spans:
                c_sids.add(sid)
                archived_forget_sids.add(sid)
                sp_r = store.span_by_id.get(sid)
                if sp_r is not None:
                    c_turns.add((sp_r.session_id, sp_r.msg_idx))
                    if fb is cmd_b:
                        cmd_turns.add((sp_r.session_id, sp_r.msg_idx))

        cand_spans: dict[str, Any] = {}
        for sid_c in c_sids:
            if sid_c not in store.sealed_span_ids and sid_c in store.span_by_id:
                cand_spans[sid_c] = store.span_by_id[sid_c]
        for sess_c, midx_c in c_turns:
            for sp_t in unsealed_by_turn.get((sess_c, midx_c), ()):
                cand_spans[sp_t.span_id] = sp_t
            for sp_t in unsealed_by_turn.get((sess_c, midx_c + 1), ()):
                if sp_t.role == "assistant":
                    cand_spans[sp_t.span_id] = sp_t
            for sp_t in unsealed_by_turn.get((sess_c, midx_c - 1), ()):
                if sp_t.role == "user":
                    cand_spans[sp_t.span_id] = sp_t

        for sp in cand_spans.values():
            bucket = cluster_by_span.setdefault(sp.span_id, [])
            for fb in cluster:
                if fb not in bucket:
                    bucket.append(fb)

    if not cluster_by_span:
        store._forget_accessor_cache = (cache_sig, frozenset(), {})
        return frozenset(), base_redactor

    overrides: dict[str, str] = {}
    suppressed: set[str] = set()

    for sid, fblocks in cluster_by_span.items():
        sp = store.span_by_id.get(sid)
        if sp is None:
            continue
        act_sibs = list(active_by_span.get(sid, ()))
        if not act_sibs and sp.role == "assistant":
            act_sibs = list(active_by_turn.get((sp.session_id, sp.msg_idx - 1), ()))
        active_protected = "\n".join(
            f"{ab.text} {' '.join(getattr(ab, 'facets', ()))}" for ab in act_sibs
        )
        f_parts: list[str] = []
        for fb in fblocks:
            if fb.text:
                f_parts.append(fb.text)
            for fsid in fb.spans:
                if fsid in store.sealed_span_ids and fsid in store.span_by_id:
                    f_parts.append(store.span_by_id[fsid].full_text)
        forgotten_src = "\n".join(f_parts)
        cur_txt = base_redactor(sp)
        masked = (
            _mask_span_text(cur_txt, forgotten_src, active_protected)
            if forgotten_src
            else cur_txt
        )

        is_forget_cmd_asst = sp.role == "assistant" and (
            sp.span_id in archived_forget_sids
            or (sp.session_id, sp.msg_idx) in cmd_turns
            or (sp.session_id, sp.msg_idx - 1) in cmd_turns
        )
        if is_forget_cmd_asst:
            act_toks = {
                t
                for t in tokenize_mixed(active_protected)
                if len(t) >= 2 and not t.startswith("~")
            }
            kept_clauses: list[str] = []
            for raw_cl in _CLAUSE_BOUNDARY_RE.split(masked):
                cl = raw_cl.strip()
                if not cl:
                    continue
                if FORGET_DIRECTIVE_GUARD_RE.search(cl):
                    continue
                cl_clean = cl.replace("[REDACTED]", " ")
                cl_toks = {
                    t for t in tokenize_mixed(cl_clean) if len(t) >= 2 and not t.startswith("~")
                }
                if "[REDACTED]" in cl and not (cl_toks & act_toks):
                    continue
                if act_toks and not (cl_toks & act_toks):
                    continue
                if not act_toks:
                    continue
                kept_clauses.append(cl)
            if not kept_clauses:
                suppressed.add(sid)
                overrides[sid] = ""
                continue
            masked = " ".join(kept_clauses)

        if masked != sp.full_text:
            overrides[sid] = masked

    sup_frozen = frozenset(suppressed)
    store._forget_accessor_cache = (cache_sig, sup_frozen, dict(overrides))
    if not overrides and not sup_frozen:
        return frozenset(), base_redactor

    return (
        sup_frozen,
        lambda sp: overrides[sp.span_id] if sp.span_id in overrides else base_redactor(sp),
    )


def expand_and_deref_d3(
    store: TrueSpanStore,
    index: TrueSpanIndex,
    d2_result: D2RetrievalResult,
    *,
    sup_deref_z: float | None = 1.8,
    raw_fallback_z: float | None = 5.3,
    dag_hop2_z: float | None = 2.1,
    stage_d_siblings: dict[int, set[int]] | None = None,
    stage_d_z: float | None = None,
    enable_hot_tail: bool = True,
    raw_fallback: bool | None = None,
) -> dict[str, Any]:
    """Stateless D3 causal graph closure, 1:1 bound-span deref, pending hot-tail pairing & raw fallback."""
    n_active_sbs = d2_result.active_sb_count
    n_valid_sp = d2_result.valid_span_count
    if n_active_sbs <= 0 and n_valid_sp <= 0:
        return {
            "sb_indices": [],
            "visible_note_sb_indices": [],
            "raw_deref_sb_indices": [],
            "span_indices": [],
            "attached_asst_by_sb": {},
            "hot_tail_span_indices": [],
            "raw_fallback_span_indices": [],
            "standing_woken_sb_indices": [],
            "conflict_pairs": [],
            "conflict_notes": {},
            "z_scores": np.zeros(0, dtype=np.float32),
            "span_affinities": np.zeros(0, dtype=np.float32),
            "fallback_argmax_used": False,
            "active_sb_count": 0,
            "query_vecs": {},
        }

    eff_sb_mask = d2_result.eff_sb_mask
    eff_sp_mask = d2_result.eff_sp_mask
    full_sb_vis = d2_result.full_sb_vis
    z_scores = d2_result.z_scores
    z_sp = d2_result.z_sp
    z_sp_all = d2_result.z_sp_all
    z_sp_opt_max = d2_result.z_sp_opt_max
    raw_cos_sb = d2_result.raw_cos_sb
    raw_cos_sp = d2_result.raw_cos_sp
    b_sb = d2_result.b_sb
    b_sp = d2_result.b_sp

    ordered_sbs: list[int] = []
    raw_deref_sbs: set[int] = set()
    standing_woken: set[int] = set(d2_result.standing_woken_bis)
    conflict_pairs_set: set[tuple[str, str]] = set()
    conflict_notes: dict[int, list[str]] = {}
    deref_spans: set[int] = set()

    if n_active_sbs > 0:
        id_to_bi = {b.global_id: idx for idx, b in enumerate(store.blocks)}
        base_set = set(d2_result.base_seed_bis)
        base_sbs = sorted(base_set)
        admitted_sbs = set(base_sbs) | set(standing_woken)

        core_seed_sbs = set(base_set)
        q_seed = list(core_seed_sbs)
        while q_seed:
            cur_bi = q_seed.pop()
            for ub_id in store.blocks[cur_bi].updated_by:
                ubi = id_to_bi.get(ub_id)
                if ubi is not None and eff_sb_mask[ubi] > 0 and ubi not in core_seed_sbs:
                    core_seed_sbs.add(ubi)
                    q_seed.append(ubi)
        admitted_sbs.update(core_seed_sbs)

        mature_dag_guard = n_active_sbs >= 24
        is_retro_horizon = bool(_RETROSPECTIVE_HORIZON_QUERY_RE.search(d2_result.core_query))
        bg_med_sb_cos = d2_result.bg_med_sb_cos
        bg_med_sp_cos_all = d2_result.bg_med_sp_cos_all
        eff_z_sig = d2_result.eff_z_sig

        def _has_neighbor_query_affinity(rbi_chk: int) -> bool:
            if not mature_dag_guard:
                return True
            if float(b_sb[rbi_chk]) > 1e-6 or float(raw_cos_sb[rbi_chk]) >= bg_med_sb_cos + 0.06:
                return True
            return any(
                eff_sp_mask[si_n] > 0
                and (
                    float(b_sp[si_n]) > 1e-6
                    or float(raw_cos_sp[si_n]) >= bg_med_sp_cos_all + 0.06
                )
                for si_n in index.bound_user_sidxs_per_sb[rbi_chk]
            )

        upd_hop_z = min(1.6, float(sup_deref_z)) if sup_deref_z is not None else 1.6
        hop1_updates_added: set[int] = set()
        hop1_after_same_sess: set[int] = set()
        hop1_legacy_small: set[int] = set()
        updates_chain_bis: set[int] = set()
        cross_after_z_thr = max(2.75, eff_z_sig - 1.05)
        same_after_z_thr = 1.80 if mature_dag_guard else 1.60
        same_cont_z_thr = (
            max(2.90, eff_z_sig - 0.85)
            if (mature_dag_guard and is_retro_horizon)
            else (2.25 if mature_dag_guard else 1.60)
        )

        for bi in list(core_seed_sbs):
            blk_b = store.blocks[bi]
            for ref_id in blk_b.updates:
                rbi = id_to_bi.get(ref_id)
                if rbi is not None and eff_sb_mask[rbi] > 0 and float(z_scores[rbi]) >= upd_hop_z:
                    if rbi not in admitted_sbs:
                        hop1_updates_added.add(rbi)
                    admitted_sbs.add(rbi)
                    updates_chain_bis.add(rbi)
            for ref_id in blk_b.after:
                rbi = id_to_bi.get(ref_id)
                if rbi is None or eff_sb_mask[rbi] <= 0 or not _has_neighbor_query_affinity(rbi):
                    continue
                same_sess = store.blocks[rbi].session_id == blk_b.session_id
                req_z = same_after_z_thr if same_sess else cross_after_z_thr
                if float(z_scores[rbi]) >= req_z:
                    if rbi not in admitted_sbs:
                        if same_sess:
                            hop1_after_same_sess.add(rbi)
                        if not mature_dag_guard:
                            hop1_legacy_small.add(rbi)
                    admitted_sbs.add(rbi)
            for ref_id in blk_b.continued_by:
                rbi = id_to_bi.get(ref_id)
                if rbi is None or eff_sb_mask[rbi] <= 0:
                    continue
                same_sess = store.blocks[rbi].session_id == blk_b.session_id
                if mature_dag_guard and not same_sess:
                    continue
                if float(z_scores[rbi]) >= same_cont_z_thr and _has_neighbor_query_affinity(rbi):
                    if rbi not in admitted_sbs and not mature_dag_guard:
                        hop1_legacy_small.add(rbi)
                    admitted_sbs.add(rbi)

        if dag_hop2_z is not None:
            for bi in list(hop1_updates_added):
                blk_h1 = store.blocks[bi]
                for ref_id in blk_h1.updates:
                    rbi = id_to_bi.get(ref_id)
                    if (
                        rbi is not None
                        and eff_sb_mask[rbi] > 0
                        and float(z_scores[rbi]) >= dag_hop2_z
                    ):
                        admitted_sbs.add(rbi)
                        if bi in updates_chain_bis:
                            updates_chain_bis.add(rbi)
            eff_hop2_after_z = (
                max(float(dag_hop2_z), 2.30) if mature_dag_guard else float(dag_hop2_z)
            )
            for bi in list(hop1_after_same_sess if mature_dag_guard else hop1_legacy_small):
                blk_h1 = store.blocks[bi]
                cand_refs = (
                    blk_h1.after if mature_dag_guard else (blk_h1.after + blk_h1.continued_by)
                )
                for ref_id in cand_refs:
                    rbi = id_to_bi.get(ref_id)
                    if (
                        rbi is not None
                        and eff_sb_mask[rbi] > 0
                        and (
                            not mature_dag_guard
                            or store.blocks[rbi].session_id == blk_h1.session_id
                        )
                        and float(z_scores[rbi]) >= eff_hop2_after_z
                        and _has_neighbor_query_affinity(rbi)
                    ):
                        admitted_sbs.add(rbi)

        eff_stage_d_z = (
            2.3 if (stage_d_siblings is not None and stage_d_z is None) else stage_d_z
        )
        if stage_d_siblings is not None and eff_stage_d_z is not None:
            for bi in list(core_seed_sbs):
                for sbi in stage_d_siblings.get(bi, ()):
                    if (
                        eff_sb_mask[sbi] > 0
                        and full_sb_vis[sbi] > 0
                        and float(z_scores[sbi]) >= eff_stage_d_z
                    ):
                        admitted_sbs.add(sbi)

        conflict_pulled_bis: set[int] = set()
        for bi in list(admitted_sbs):
            blk_c = store.blocks[bi]
            for peer_id in blk_c.contradicts + blk_c.contradicted_by:
                pbi = id_to_bi.get(peer_id)
                if pbi is not None and eff_sb_mask[pbi] > 0 and full_sb_vis[pbi] > 0:
                    admitted_sbs.add(pbi)
                    conflict_pulled_bis.add(pbi)
                    conflict_pulled_bis.add(bi)
                    pair = tuple(
                        sorted(
                            (blk_c.global_id, peer_id), key=lambda gid: id_to_bi.get(gid, 0)
                        )
                    )
                    conflict_pairs_set.add((pair[0], pair[1]))

        conflict_resolved_bis = set(conflict_pulled_bis)
        q_cf = list(conflict_pulled_bis)
        while q_cf:
            cur_cf = q_cf.pop()
            for ub_id in store.blocks[cur_cf].updated_by:
                ubi = id_to_bi.get(ub_id)
                if ubi is not None and eff_sb_mask[ubi] > 0 and ubi not in conflict_resolved_bis:
                    conflict_resolved_bis.add(ubi)
                    q_cf.append(ubi)

        queue_f = list(admitted_sbs)
        while queue_f:
            cur_bi = queue_f.pop()
            for ub_id in store.blocks[cur_bi].updated_by:
                ubi = id_to_bi.get(ub_id)
                if ubi is not None and eff_sb_mask[ubi] > 0 and ubi not in admitted_sbs:
                    admitted_sbs.add(ubi)
                    queue_f.append(ubi)

        ordered_sbs = sorted(admitted_sbs)
        admitted_set_final = set(ordered_sbs)
        for bi in ordered_sbs:
            blk = store.blocks[bi]
            peers = [
                pid
                for pid in dict.fromkeys(blk.contradicts + blk.contradicted_by)
                if pid in id_to_bi and id_to_bi[pid] in admitted_set_final
            ]
            if peers:
                conflict_notes[bi] = peers

        deref_eligible_sbs = (
            core_seed_sbs | standing_woken | conflict_resolved_bis | updates_chain_bis
        )
        for bi in ordered_sbs:
            if bi not in deref_eligible_sbs:
                continue
            blk = store.blocks[bi]
            has_active_updater = any(
                (uid in id_to_bi and eff_sb_mask[id_to_bi[uid]] > 0) for uid in blk.updated_by
            )
            sup_ok = (
                (bi in base_set)
                or (bi in conflict_pulled_bis)
                or (
                    bi in updates_chain_bis
                    and sup_deref_z is not None
                    and float(z_scores[bi]) >= sup_deref_z
                )
                or (
                    bi in core_seed_sbs
                    and sup_deref_z is not None
                    and float(z_scores[bi]) >= sup_deref_z
                )
            )
            if (not has_active_updater) or sup_ok:
                raw_deref_sbs.add(bi)
                for si in index.bound_user_sidxs_per_sb[bi]:
                    if eff_sp_mask[si] > 0:
                        deref_spans.add(si)

    attached_asst_by_sb: dict[int, list[int]] = {}
    if raw_deref_sbs and n_valid_sp > 0:
        z_sp_opt_all = (
            d2_result.z_sp_opt_max_all
            if d2_result.z_sp_opt_max_all is not None
            else z_sp_opt_max
        )
        unified_sp = (
            np.maximum(z_sp_all, z_sp_opt_all)
            if (z_sp_opt_all is not None and len(z_sp_opt_all) == len(z_sp_all))
            else z_sp_all
        )
        valid_pos_sidxs = [
            int(si)
            for si in np.flatnonzero(eff_sp_mask > 0)
            if float(unified_sp[int(si)]) > 0.0
        ]
        valid_pos_sidxs.sort(key=lambda si: (-float(unified_sp[si]), si))
        top_k_hit_set = set(valid_pos_sidxs[:30])

        for bi in sorted(raw_deref_sbs):
            sub_cands = [
                si
                for si in index.subordinate_asst_sidxs_per_sb[bi]
                if eff_sp_mask[si] > 0
            ]
            if not sub_cands:
                continue
            ranked_hits = sorted(
                (si for si in sub_cands if si in top_k_hit_set),
                key=lambda si: (-float(unified_sp[si]), si),
            )[:2]
            if not ranked_hits and not any(
                eff_sp_mask[si] > 0 for si in index.bound_user_sidxs_per_sb[bi]
            ):
                ranked_hits = sorted(
                    sub_cands,
                    key=lambda si: (-float(unified_sp[si]), si),
                )[:2]
            if ranked_hits:
                chosen = sorted(ranked_hits)
                attached_asst_by_sb[bi] = chosen
                deref_spans.update(chosen)

    hot_tail_spans: set[int] = set(d2_result.hot_tail_sidxs) if enable_hot_tail else set()
    if enable_hot_tail and hot_tail_spans and n_valid_sp > 0:
        pending_elig = (index.pending_span_mask > 0) & (eff_sp_mask > 0)
        n_total_sp = len(store.spans)
        for si in list(hot_tail_spans):
            sp_i = store.spans[si]
            if sp_i.role not in ("user", "assistant"):
                continue
            for sj in range(max(0, si - 3), min(n_total_sp, si + 4)):
                if sj == si or not pending_elig[sj]:
                    continue
                sp_j = store.spans[sj]
                if (
                    sp_j.session_id == sp_i.session_id
                    and sp_j.role in ("user", "assistant")
                    and sp_j.role != sp_i.role
                    and abs(sp_j.msg_idx - sp_i.msg_idx) <= 1
                ):
                    hot_tail_spans.add(sj)
        deref_spans.update(hot_tail_spans)

    use_raw_fallback = index.raw_fallback if raw_fallback is None else bool(raw_fallback)
    raw_fallback_spans: list[int] = list(hot_tail_spans)
    if use_raw_fallback and raw_fallback_z is not None and n_valid_sp > 0:
        all_active_bound = {
            si for bi, sidxs in enumerate(index.bound_sidxs_per_sb)
            if bi < len(eff_sb_mask) and eff_sb_mask[bi] > 0 for si in sidxs
        }
        for si in range(len(store.spans)):
            if (
                si not in deref_spans and si not in all_active_bound and eff_sp_mask[si] > 0
                and (store.spans[si].role != "assistant" or index.pending_span_mask[si] > 0)
                and (float(z_sp_all[si]) >= raw_fallback_z or (z_sp_opt_max is not None and float(z_sp_opt_max[si]) >= raw_fallback_z + 0.35))
            ):
                deref_spans.add(si)
                raw_fallback_spans.append(si)

    return {
        "sb_indices": ordered_sbs,
        "visible_note_sb_indices": [bi for bi in ordered_sbs if full_sb_vis[bi] > 0],
        "raw_deref_sb_indices": sorted(bi for bi in raw_deref_sbs if full_sb_vis[bi] > 0),
        "span_indices": sorted(deref_spans),
        "attached_asst_by_sb": {
            bi: sidxs for bi, sidxs in attached_asst_by_sb.items() if full_sb_vis[bi] > 0
        },
        "hot_tail_span_indices": sorted(hot_tail_spans),
        "raw_fallback_span_indices": sorted(set(raw_fallback_spans)),
        "standing_woken_sb_indices": sorted(standing_woken),
        "conflict_pairs": sorted(conflict_pairs_set),
        "conflict_notes": conflict_notes,
        "z_scores": z_scores,
        "span_affinities": z_sp,
        "fallback_argmax_used": d2_result.fallback_argmax_used,
        "active_sb_count": n_active_sbs,
        "query_vecs": dict(d2_result.query_vecs),
    }


@dataclass(frozen=True)
class D3ReadoutRequest:
    """Explicit stateless request contract entering `execute_d3_readout`."""

    query: str
    preset_cfg: Mapping[str, Any]
    include_spans: bool = True
    standing_max_chars: int = 1200
    allow_tier_c_standing: bool = False
    allow_fallback_argmax: bool = False
    small_corpus_min_cos: float = 0.50
    req_scope: str | None = None
    filter_session_id: str | None = None
    has_time_window: bool = False
    time_from_raw: str | None = None
    time_to_raw: str | None = None
    time_from_ep: float | None = None
    time_to_ep: float | None = None
    include_noop: bool = False
    max_window_spans: int = 200
    replay_known_at_ep: float | None = None
    event_window_ep: float | None = None
    effective_decision_mode: str = "off"
    defer_abstention: bool = False


@dataclass(frozen=True)
class D3ReadoutBundle:
    """Immutable materialized D3 readout payload returned to service / D4 renderer."""

    retrieval_mode: str
    abstained: bool
    summaries: list[dict[str, Any]]
    spans: list[dict[str, Any]]
    standing_blocks: list[dict[str, Any]]
    forget_tombstones: list[dict[str, Any]]
    conflict_pairs: list[list[str]]
    dag_neighbors: dict[str, set[str]]
    top_asset_refs: list[dict[str, Any]]
    standing_woken_set: frozenset[int]
    fallback_argmax_used: bool
    n_active_vis: int
    z_scores: np.ndarray
    time_window_meta: dict[str, Any] | None = None
    eff_sb_mask: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    eff_full_sb_vis: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))


@dataclass(frozen=True)
class D3VisibilityMasks:
    """Pre-Null-Z (ACL / `replay_known_at`) and post-Null-Z (`as_of` / `occurred_before`) masks."""

    active_sb_mask: np.ndarray | None
    visible_span_mask: np.ndarray | None
    sb_full_visible_mask: np.ndarray | None
    full_sb_mask: np.ndarray
    full_sp_mask: np.ndarray
    eff_sb_mask: np.ndarray
    eff_full_sb_vis: np.ndarray
    eff_sp_mask: np.ndarray
    n_active_vis: int


def build_readout_visibility_masks(
    store: TrueSpanStore,
    index: TrueSpanIndex,
    *,
    scope_index: Mapping[str, Mapping[str, Any]] | None = None,
    req_scope: str | None = None,
    replay_known_at_ep: float | None = None,
    event_window_ep: float | None = None,
) -> D3VisibilityMasks:
    """Build ACL (`scope`), `replay_known_at`, and `as_of` / `occurred_before` masks."""
    acl_sb_mask: np.ndarray | None = None
    acl_sp_mask: np.ndarray | None = None
    if req_scope is not None and scope_index is not None:
        acl_sp_mask = np.array(
            [1.0 if match_scope((scope_index.get(sp.span_id) or {}).get("sc", ""), (req_scope,)) else 0.0 for sp in store.spans],
            dtype=np.float32,
        )
        sc_sb = index.active_sb_mask.copy()
        for bi, b in enumerate(store.blocks):
            if b.lifecycle != "active" or not b.spans or not any(
                match_scope((scope_index.get(sid) or {}).get("sc", ""), (req_scope,)) for sid in b.spans
            ):
                sc_sb[bi] = 0.0
        acl_sb_mask = sc_sb

    active_sb_mask, visible_span_mask, sb_full_visible_mask = acl_sb_mask, acl_sp_mask, acl_sb_mask
    if replay_known_at_ep is not None:
        sp_vis = np.ones(len(store.spans), dtype=np.float32) if acl_sp_mask is None else acl_sp_mask.copy()
        for idx, sp in enumerate(store.spans):
            ep = parse_iso_epoch(sp.timestamp)
            if ep is not None and ep > replay_known_at_ep + 1e-6:
                sp_vis[idx] = 0.0
        visible_span_mask = sp_vis
        base_sb = index.active_sb_mask if acl_sb_mask is None else acl_sb_mask
        sb_any, sb_full = base_sb.copy(), base_sb.copy()
        for bi, b in enumerate(store.blocks):
            if b.lifecycle != "active" or base_sb[bi] <= 0:
                sb_any[bi] = sb_full[bi] = 0.0
                continue
            sp_eps = [ep for sid in b.spans if sid in store.span_by_id and (ep := parse_iso_epoch(store.span_by_id[sid].timestamp)) is not None]
            if not sp_eps:
                b_ep = parse_iso_epoch(b.timestamp)
                if b_ep is not None and b_ep > replay_known_at_ep + 1e-6:
                    sb_any[bi] = sb_full[bi] = 0.0
            else:
                if min(sp_eps) > replay_known_at_ep + 1e-6:
                    sb_any[bi] = 0.0
                if max(sp_eps) > replay_known_at_ep + 1e-6:
                    sb_full[bi] = 0.0
        active_sb_mask, sb_full_visible_mask = sb_any, sb_full

    full_sb_mask = index.active_sb_mask if active_sb_mask is None else active_sb_mask
    full_sp_mask = index.unsealed_span_mask if visible_span_mask is None else (index.unsealed_span_mask * visible_span_mask)
    eff_sb_mask = full_sb_mask.copy()
    eff_full_sb_vis = full_sb_mask.copy() if sb_full_visible_mask is None else sb_full_visible_mask.copy()
    eff_sp_mask = full_sp_mask.copy()
    if event_window_ep is not None:
        for idx, sp in enumerate(store.spans):
            ep = parse_iso_epoch(sp.timestamp)
            if ep is not None and ep > event_window_ep + 1e-6:
                eff_sp_mask[idx] = 0.0
        for bi, b in enumerate(store.blocks):
            if eff_sb_mask[bi] <= 0 or b.lifecycle != "active":
                eff_sb_mask[bi] = eff_full_sb_vis[bi] = 0.0
                continue
            sp_eps = [ep for sid in b.spans if sid in store.span_by_id and (ep := parse_iso_epoch(store.span_by_id[sid].timestamp)) is not None]
            occ_ep = parse_iso_epoch(b.occurred_at_hint) if b.occurred_at_hint else None
            if sp_eps:
                if (min(occ_ep, min(sp_eps)) if occ_ep is not None else min(sp_eps)) > event_window_ep + 1e-6:
                    eff_sb_mask[bi] = 0.0
                if (min(occ_ep, max(sp_eps)) if occ_ep is not None else max(sp_eps)) > event_window_ep + 1e-6:
                    eff_full_sb_vis[bi] = 0.0
            else:
                b_ep = occ_ep if occ_ep is not None else parse_iso_epoch(b.timestamp)
                if b_ep is not None and b_ep > event_window_ep + 1e-6:
                    eff_sb_mask[bi] = eff_full_sb_vis[bi] = 0.0

    return D3VisibilityMasks(
        active_sb_mask, visible_span_mask, sb_full_visible_mask,
        full_sb_mask, full_sp_mask, eff_sb_mask, eff_full_sb_vis, eff_sp_mask,
        int(np.sum(eff_sb_mask > 0)),
    )


def execute_time_window_readout(
    store: TrueSpanStore,
    masks: D3VisibilityMasks,
    request: D3ReadoutRequest,
) -> tuple[list[int], set[int], list[int], dict[str, Any]]:
    """Deterministic `time_from..time_to` window readout without Null-Z scoring."""
    eff_to_ep = request.time_to_ep
    if request.event_window_ep is not None:
        eff_to_ep = request.event_window_ep if eff_to_ep is None else min(eff_to_ep, request.event_window_ep)
    if request.include_noop:
        tw_sp_mask = np.array([0.0 if sp.span_id in store.sealed_span_ids else 1.0 for sp in store.spans], dtype=np.float32)
        if masks.visible_span_mask is not None:
            tw_sp_mask = tw_sp_mask * masks.visible_span_mask
        if request.event_window_ep is not None:
            tw_sp_mask = tw_sp_mask * np.array(
                [0.0 if ((ep := parse_iso_epoch(sp.timestamp)) is not None and ep > request.event_window_ep + 1e-6) else 1.0 for sp in store.spans],
                dtype=np.float32,
            )
    else:
        tw_sp_mask = masks.eff_sp_mask

    matched_sp: list[tuple[float, int, int, int]] = []
    for si, sp in enumerate(store.spans):
        if tw_sp_mask[si] <= 0 or (request.filter_session_id is not None and sp.session_id != request.filter_session_id):
            continue
        sp_ep = parse_iso_epoch(sp.timestamp)
        if sp_ep is None or (request.time_from_ep is not None and sp_ep < request.time_from_ep - 1e-6) or (eff_to_ep is not None and sp_ep > eff_to_ep + 1e-6):
            continue
        matched_sp.append((sp_ep, sp.msg_idx, sp.part_idx, si))
    matched_sp.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
    selected_span_indices = [item[3] for item in matched_sp[: request.max_window_spans]]
    selected_sp_id_set = {store.spans[si].span_id for si in selected_span_indices}

    visible_sb_indices: list[int] = []
    for bi, b in enumerate(store.blocks):
        if masks.eff_sb_mask[bi] <= 0 or masks.eff_full_sb_vis[bi] <= 0 or b.lifecycle != "active":
            continue
        if request.filter_session_id is not None and b.session_id != request.filter_session_id:
            continue
        if any(sid in selected_sp_id_set for sid in b.spans):
            visible_sb_indices.append(bi)
            continue
        b_ep = parse_iso_epoch(b.occurred_at_hint or b.timestamp)
        if b_ep is not None and (request.time_from_ep is None or b_ep >= request.time_from_ep - 1e-6) and (eff_to_ep is None or b_ep <= eff_to_ep + 1e-6):
            visible_sb_indices.append(bi)

    tw_meta = {
        "time_from": request.time_from_raw,
        "time_to": request.time_to_raw,
        "filter_session_id": request.filter_session_id,
        "include_noop": request.include_noop,
        "matched_spans": len(matched_sp),
        "returned_spans": len(selected_span_indices) if request.include_spans else 0,
        "truncated": len(matched_sp) > request.max_window_spans,
    }
    return visible_sb_indices, set(visible_sb_indices), selected_span_indices, tw_meta


def project_event_window_readout(
    store: TrueSpanStore,
    index: TrueSpanIndex,
    masks: D3VisibilityMasks,
    event_window_ep: float,
    visible_sb_indices: list[int],
    raw_deref_sb_set: set[int],
    selected_span_indices: list[int],
    hot_tail_set: set[int],
    raw_fb_set: set[int],
    standing_woken_set: set[int],
    conflict_notes: dict[int, list[str]],
    conflict_pairs: list[tuple[str, str]],
) -> tuple[list[int], set[int], list[int], set[int], set[int], set[int], dict[int, list[str]], list[tuple[str, str]]]:
    """Post-Null-Z `as_of` / `occurred_before` causal projection walking backward along `updates`/`after`."""

    def _sb_in_win(bi_chk: int) -> bool:
        blk_chk = store.blocks[bi_chk]
        occ_chk = parse_iso_epoch(blk_chk.occurred_at_hint) if blk_chk.occurred_at_hint else None
        sp_eps_chk = [ep_s for sid_s in blk_chk.spans if sid_s in store.span_by_id and (ep_s := parse_iso_epoch(store.span_by_id[sid_s].timestamp)) is not None]
        if sp_eps_chk:
            return (min(occ_chk, max(sp_eps_chk)) if occ_chk is not None else max(sp_eps_chk)) <= event_window_ep + 1e-6
        b_ep_chk = occ_chk if occ_chk is not None else parse_iso_epoch(blk_chk.timestamp)
        return b_ep_chk is None or b_ep_chk <= event_window_ep + 1e-6

    def _sp_in_win(si_chk: int) -> bool:
        sp_ep_chk = parse_iso_epoch(store.spans[si_chk].timestamp)
        return sp_ep_chk is None or sp_ep_chk <= event_window_ep + 1e-6

    proj_sbs: set[int] = set()
    proj_raw_deref_sbs: set[int] = set()
    proj_spans: set[int] = {si for si in selected_span_indices if _sp_in_win(si)}
    visited_back: set[int] = set()
    back_queue: list[tuple[int, bool]] = []
    for bi_v in visible_sb_indices:
        is_hit_v = bi_v in raw_deref_sb_set
        if _sb_in_win(bi_v):
            proj_sbs.add(bi_v)
            if is_hit_v:
                proj_raw_deref_sbs.add(bi_v)
        else:
            back_queue.append((bi_v, is_hit_v))

    while back_queue:
        cur_b, cur_hit = back_queue.pop()
        if cur_b in visited_back:
            continue
        visited_back.add(cur_b)
        blk_cur = store.blocks[cur_b]
        for edge_kind, prev_gids in (("updates", blk_cur.updates), ("after", blk_cur.after)):
            for prev_gid in prev_gids:
                prev_bi = index.sb_id_to_idx.get(prev_gid)
                if prev_bi is None or masks.full_sb_mask[prev_bi] <= 0 or store.blocks[prev_bi].lifecycle != "active":
                    continue
                if _sb_in_win(prev_bi):
                    proj_sbs.add(prev_bi)
                    if edge_kind == "updates" and cur_hit:
                        proj_raw_deref_sbs.add(prev_bi)
                        user_added = False
                        for si_p in index.bound_user_sidxs_per_sb[prev_bi]:
                            if masks.full_sp_mask[si_p] > 0 and _sp_in_win(si_p):
                                proj_spans.add(si_p)
                                user_added = True
                        if not user_added:
                            for si_a in index.subordinate_asst_sidxs_per_sb[prev_bi][:2]:
                                if masks.full_sp_mask[si_a] > 0 and _sp_in_win(si_a):
                                    proj_spans.add(si_a)
                else:
                    back_queue.append((prev_bi, cur_hit if edge_kind == "updates" else False))

    out_sbs = sorted(proj_sbs)
    vis_gids = {store.blocks[bi].global_id for bi in out_sbs}
    out_cn = {bi: peers for bi, raw_p in conflict_notes.items() if bi in proj_sbs and (peers := [p for p in raw_p if p in vis_gids])}
    return (
        out_sbs, proj_raw_deref_sbs, sorted(proj_spans),
        {si for si in hot_tail_set if si in proj_spans},
        {si for si in raw_fb_set if si in proj_spans},
        {bi for bi in standing_woken_set if _sb_in_win(bi)},
        out_cn,
        [(a, b) for a, b in conflict_pairs if a in vis_gids and b in vis_gids],
    )


def collect_standing_blocks(
    store: TrueSpanStore,
    *,
    eff_sb_mask: np.ndarray,
    full_sb_vis: np.ndarray,
    eff_sp_mask: np.ndarray,
    max_chars: int = 1200,
    include_raw_quotes: bool = True,
    standing_woken_set: set[int] | frozenset[int] | None = None,
    z_scores: np.ndarray | None = None,
    allow_tier_c_standing: bool = False,
) -> list[dict[str, Any]]:
    """Collect active, non-superseded `standing=True` constraints (Tier-A format directives -> Tier-B query-woken)."""
    if max_chars <= 0:
        return []
    id_to_bi = {b.global_id: idx for idx, b in enumerate(store.blocks)}
    span_id_to_idx = {sp.span_id: idx for idx, sp in enumerate(store.spans)}
    woken = standing_woken_set or set()

    eligible_bis: list[int] = []
    for bi, b in enumerate(store.blocks):
        if not b.standing or b.lifecycle != "active":
            continue
        if bi >= len(eff_sb_mask) or eff_sb_mask[bi] <= 0 or full_sb_vis[bi] <= 0:
            continue
        if b.forgets or FORGET_DIRECTIVE_GUARD_RE.search(b.text or ""):
            continue
        if any((uid in id_to_bi and eff_sb_mask[id_to_bi[uid]] > 0) for uid in b.updated_by):
            continue
        if not (b.text or "").strip():
            continue
        eligible_bis.append(bi)

    if not eligible_bis:
        return []

    tier_a = [
        bi
        for bi in reversed(eligible_bis)
        if _STANDING_FORMAT_DIRECTIVE_RE.search(store.blocks[bi].text or "")
    ]
    tier_a_set = set(tier_a)
    tier_b = sorted(
        [bi for bi in eligible_bis if bi in woken and bi not in tier_a_set],
        key=lambda i: (
            -(float(z_scores[i]) if z_scores is not None and i < len(z_scores) else 0.0),
            -i,
        ),
    )
    if allow_tier_c_standing:
        tier_ab_set = tier_a_set | set(tier_b)
        tier_c = [bi for bi in reversed(eligible_bis) if bi not in tier_ab_set]
        prioritized = tier_a + tier_b + tier_c
    else:
        prioritized = tier_a + tier_b

    if not prioritized:
        return []

    if include_raw_quotes:
        suppressed_st_sids, redact_span_text = build_forget_safe_span_accessor(
            store, build_colocated_span_redactor(store)
        )
    else:
        suppressed_st_sids, redact_span_text = frozenset(), None
    per_block_quote_cap = (
        max_chars if len(prioritized) == 1 else max(160, max_chars // min(len(prioritized), 4))
    )
    standing_out: list[dict[str, Any]] = []
    used_chars = 0

    for bi in prioritized:
        b = store.blocks[bi]
        entry_text = (b.text or "").strip()
        if used_chars > 0 and used_chars + len(entry_text) + 2 > max_chars:
            if max_chars - used_chars < 24:
                break
            continue
        used_chars += len(entry_text) + 2

        quote_spans: list[dict[str, Any]] = []
        if include_raw_quotes and redact_span_text is not None:
            quote_budget_left = min(max_chars - used_chars, per_block_quote_cap)
            for sid in b.spans:
                if sid in suppressed_st_sids:
                    continue
                si = span_id_to_idx.get(sid)
                if si is None or si >= len(eff_sp_mask) or eff_sp_mask[si] <= 0:
                    continue
                sp = store.spans[si]
                if sp.role != "user":
                    continue
                qtxt = (redact_span_text(sp) or "").strip()
                if not qtxt or FORGET_DIRECTIVE_GUARD_RE.search(qtxt):
                    continue
                if quote_budget_left < 24:
                    break
                snippet = (
                    qtxt
                    if len(qtxt) <= quote_budget_left
                    else (qtxt[: max(0, quote_budget_left - 1)].rstrip() + "…")
                )
                quote_spans.append(
                    {
                        "span_id": sp.span_id,
                        "role": sp.role,
                        "speaker": sp.speaker,
                        "timestamp": sp.timestamp,
                        "full_text": snippet,
                    }
                )
                used_chars += len(snippet) + 2
                quote_budget_left -= len(snippet) + 2

        standing_out.append(
            {
                "global_id": b.global_id,
                "session_id": b.session_id,
                "text": entry_text,
                "timestamp": b.timestamp,
                "facets": list(b.facets),
                "spans": quote_spans,
                "pinned_standing": True,
            }
        )
        if used_chars >= max_chars:
            break

    return standing_out


def collect_forget_tombstones(
    store: TrueSpanStore,
    index: TrueSpanIndex,
    *,
    query: str,
    as_of_ep: float | None,
    scope_index: Mapping[str, Mapping[str, Any]] | None,
    req_scope: str | None,
    max_tombstones: int = 2,
    precomputed_probe_vecs: Mapping[str, np.ndarray] | None = None,
) -> list[dict[str, Any]]:
    """On-demand third-person `[FORGET]` tombstones when query targets a sealed forget directive (0 raw span leak)."""
    if not query.strip() or max_tombstones <= 0:
        return []
    forget_bis = [bi for bi, b in enumerate(store.blocks) if b.forgets]
    if not forget_bis:
        return []

    id_to_bi = {b.global_id: idx for idx, b in enumerate(store.blocks)}
    core_q, opt_probes = dewrap_query(query.strip())
    probes = [core_q] + [p.strip() for p in opt_probes if p and p.strip()]
    probe_toks_list = [_tombstone_content_keys(p) for p in probes]
    probe_isos: list[np.ndarray | None] = [None] * len(probes)
    if len(index.v_sbs) == len(store.blocks) and len(index.v_sbs_iso) == len(store.blocks):
        vmap: dict[str, np.ndarray] = (
            dict(precomputed_probe_vecs) if precomputed_probe_vecs else {}
        )
        missing = [p for p in dict.fromkeys(probes) if p not in vmap]
        if missing:
            for m_txt, m_vec in zip(missing, index.encode_fn(missing), strict=True):
                vmap[m_txt] = m_vec
        for idx_p, p_txt in enumerate(probes):
            q_vec = vmap[p_txt]
            if q_vec.shape[0] == index.corpus_mean_vec.shape[1]:
                q_c = q_vec - index.corpus_mean_vec[0]
                probe_isos[idx_p] = (
                    q_c / (float(np.linalg.norm(q_c)) + 1e-12)
                ).astype(np.float32)
            else:
                probe_isos[idx_p] = q_vec

    scored: list[tuple[float, int, Any]] = []
    for bi in forget_bis:
        b = store.blocks[bi]
        if as_of_ep is not None:
            b_ep = parse_iso_epoch(b.timestamp)
            if b_ep is not None and b_ep > as_of_ep + 1e-6:
                continue
        if req_scope is not None and scope_index is not None:
            cand_sids = list(b.spans)
            for tid in b.forgets:
                tb = store.block_by_id.get(tid)
                if tb is not None:
                    cand_sids.extend(tb.spans)
            if cand_sids and not any(
                match_scope((scope_index.get(sid) or {}).get("sc", ""), (req_scope,))
                for sid in cand_sids
            ):
                continue

        match_bis = [bi]
        for tid in b.forgets:
            tbi = id_to_bi.get(tid)
            if tbi is not None:
                match_bis.append(tbi)

        cand_toks: set[str] = set()
        for mbi in match_bis:
            mb = store.blocks[mbi]
            cand_toks.update(_tombstone_content_keys(mb.text or ""))

        best_probe_sc = -1.0
        for idx_p, (p_toks, p_iso) in enumerate(zip(probe_toks_list, probe_isos, strict=True)):
            max_iso = -1.0
            if p_iso is not None:
                for mbi in match_bis:
                    if mbi < len(index.v_sbs_iso):
                        max_iso = max(max_iso, float(np.dot(index.v_sbs_iso[mbi], p_iso)))
            overlap = p_toks & cand_toks
            rare_hit = any(len(t) >= 4 for t in overlap)
            is_opt = idx_p > 0
            iso_hi = 0.46 if is_opt else 0.42
            iso_ov2 = 0.24 if is_opt else 0.15
            iso_rare = 0.36 if is_opt else 0.30
            if (
                (max_iso >= iso_hi)
                or (len(overlap) >= 2 and max_iso >= iso_ov2)
                or (rare_hit and max_iso >= iso_rare)
            ):
                sc = max(0.0, max_iso) + 0.12 * len(overlap)
                if sc > best_probe_sc:
                    best_probe_sc = sc
        if best_probe_sc >= 0.0:
            scored.append((best_probe_sc, bi, b))

    scored.sort(key=lambda item: (-item[0], item[1]))
    out: list[dict[str, Any]] = []
    for _sc, _bi, b in scored[:max_tombstones]:
        directive = (b.text or "").strip()
        if not directive:
            directive = "The user explicitly asked to forget prior details on this topic."
        if not directive.startswith("[FORGET]"):
            directive = f"[FORGET] {directive}"
        out.append(
            {
                "global_id": b.global_id,
                "session_id": b.session_id,
                "timestamp": b.timestamp,
                "text": directive,
                "target_ids": list(b.forgets),
                "spans": [],
            }
        )
    return out


def should_abstain_locally(
    *, already_abstained: bool, has_time_window: bool, query: str,
    summaries: list[dict[str, Any]], spans: list[dict[str, Any]],
    standing_woken_set: set[int] | frozenset[int], standing_blocks: list[dict[str, Any]],
    has_macro_overview: bool, effective_decision_mode: str,
) -> bool:
    """Deterministic empty-readout local Null-Z abstention check."""
    return (
        not already_abstained and not has_time_window and bool(query.strip())
        and not summaries and not spans and not standing_woken_set and not has_macro_overview
        and (effective_decision_mode == "off" or not standing_blocks)
    )


def execute_d3_readout(
    store: TrueSpanStore,
    index: TrueSpanIndex,
    request: D3ReadoutRequest,
    *,
    scope_index: Mapping[str, Mapping[str, Any]] | None = None,
    stage_d_siblings: dict[int, set[int]] | None = None,
    precomputed_d2: D2RetrievalResult | None = None,
) -> D3ReadoutBundle:
    """Execute full stateless D3 readout over `(store, index)` and optional precomputed `D2RetrievalResult`."""
    masks = build_readout_visibility_masks(
        store, index, scope_index=scope_index, req_scope=request.req_scope,
        replay_known_at_ep=request.replay_known_at_ep, event_window_ep=request.event_window_ep,
    )
    retrieval_mode = "standard"
    time_window_meta: dict[str, Any] | None = None
    query_vecs: Mapping[str, np.ndarray] | None = None

    if request.has_time_window:
        retrieval_mode = "time_window"
        visible_sb_indices, raw_deref_sb_set, selected_span_indices, time_window_meta = (
            execute_time_window_readout(store, masks, request)
        )
        z_scores = np.zeros(len(store.blocks), dtype=np.float32)
        conflict_notes: dict[int, list[str]] = {}
        conflict_pairs_raw: list[tuple[str, str]] = []
        raw_fb_set: set[int] = set()
        hot_tail_set: set[int] = set()
        standing_woken_set: set[int] = set()
        attached_asst_by_sb: dict[int, list[int]] = {}
        fallback_argmax_used = False
    else:
        cfg = request.preset_cfg
        if precomputed_d2 is not None:
            res = expand_and_deref_d3(
                store, index, precomputed_d2,
                sup_deref_z=cfg.get("sup_deref_z"), raw_fallback_z=cfg.get("raw_fallback_z"),
                dag_hop2_z=cfg.get("dag_hop2_z"),
                stage_d_siblings=stage_d_siblings, stage_d_z=cfg.get("stage_d_z"),
                enable_hot_tail=True,
            )
        elif hasattr(index, "retrieve_pure_mechanism"):
            res = index.retrieve_pure_mechanism(
                request.query.strip(),
                z_sig=float(cfg["z_sig"]), z_span_or=cfg.get("z_span_or"), z_dir_or=cfg.get("z_dir_or"),
                sup_deref_z=cfg.get("sup_deref_z"), raw_fallback_z=cfg.get("raw_fallback_z"),
                dag_hop2_z=cfg.get("dag_hop2_z"),
                stage_d_siblings=stage_d_siblings, stage_d_z=cfg.get("stage_d_z"),
                allow_fallback_argmax=request.allow_fallback_argmax,
                small_corpus_min_cos=request.small_corpus_min_cos,
                active_sb_mask=masks.active_sb_mask, visible_span_mask=masks.visible_span_mask,
                sb_full_visible_mask=masks.sb_full_visible_mask,
            )
        else:
            d2_res = retrieve_d2_seeds(
                index, request.query.strip(),
                params=D2ScoringParams(
                    z_sig=float(cfg["z_sig"]), z_span_or=cfg.get("z_span_or"), z_dir_or=cfg.get("z_dir_or"),
                    allow_fallback_argmax=request.allow_fallback_argmax, enable_hot_tail=True,
                    small_corpus_min_cos=request.small_corpus_min_cos,
                ),
                masks=D2QueryMasks(masks.active_sb_mask, masks.visible_span_mask, masks.sb_full_visible_mask),
            )
            res = expand_and_deref_d3(
                store, index, d2_res,
                sup_deref_z=cfg.get("sup_deref_z"), raw_fallback_z=cfg.get("raw_fallback_z"),
                dag_hop2_z=cfg.get("dag_hop2_z"),
                stage_d_siblings=stage_d_siblings, stage_d_z=cfg.get("stage_d_z"),
                enable_hot_tail=True,
            )
        query_vecs = res.get("query_vecs")
        z_scores = res.get("z_scores", np.zeros(0, dtype=np.float32))
        conflict_notes = dict(res.get("conflict_notes", {}))
        conflict_pairs_raw = list(res.get("conflict_pairs", ()))
        raw_fb_set = set(res.get("raw_fallback_span_indices", ()))
        hot_tail_set = set(res.get("hot_tail_span_indices", ()))
        standing_woken_set = set(res.get("standing_woken_sb_indices", ()))
        fallback_argmax_used = bool(res.get("fallback_argmax_used", False))
        visible_sb_indices = list(res["visible_note_sb_indices"])
        raw_deref_sb_set = set(res.get("raw_deref_sb_indices", visible_sb_indices))
        selected_span_indices = list(res["span_indices"])
        attached_asst_by_sb = {
            int(bi): list(sidxs) for bi, sidxs in (res.get("attached_asst_by_sb") or {}).items()
        }
        if request.event_window_ep is not None:
            (
                visible_sb_indices, raw_deref_sb_set, selected_span_indices,
                hot_tail_set, raw_fb_set, standing_woken_set, conflict_notes, conflict_pairs_raw,
            ) = project_event_window_readout(
                store, index, masks, request.event_window_ep,
                visible_sb_indices, raw_deref_sb_set, selected_span_indices,
                hot_tail_set, raw_fb_set, standing_woken_set, conflict_notes, conflict_pairs_raw,
            )
            sel_sp_set = set(selected_span_indices)
            proj_attached: dict[int, list[int]] = {}
            for bi_p in raw_deref_sb_set:
                if bi_p in attached_asst_by_sb:
                    kept_a = [si for si in attached_asst_by_sb[bi_p] if si in sel_sp_set]
                else:
                    kept_a = [
                        si for si in index.subordinate_asst_sidxs_per_sb[bi_p] if si in sel_sp_set
                    ]
                if kept_a:
                    proj_attached[bi_p] = kept_a
            attached_asst_by_sb = proj_attached

    eff_standing_vis = masks.eff_full_sb_vis
    if request.event_window_ep is not None:
        eff_standing_vis = masks.eff_full_sb_vis.copy()
        for bi_st, blk_st in enumerate(store.blocks):
            sp_eps_st = [ep_s for sid_s in blk_st.spans if sid_s in store.span_by_id and (ep_s := parse_iso_epoch(store.span_by_id[sid_s].timestamp)) is not None]
            if sp_eps_st and max(sp_eps_st) > request.event_window_ep + 1e-6:
                eff_standing_vis[bi_st] = 0.0
            elif not sp_eps_st and (b_ep_st := parse_iso_epoch(blk_st.timestamp)) is not None and b_ep_st > request.event_window_ep + 1e-6:
                eff_standing_vis[bi_st] = 0.0

    standing_blocks = collect_standing_blocks(
        store, eff_sb_mask=masks.eff_sb_mask, full_sb_vis=eff_standing_vis, eff_sp_mask=masks.eff_sp_mask,
        max_chars=request.standing_max_chars, include_raw_quotes=request.include_spans,
        standing_woken_set=standing_woken_set, z_scores=z_scores,
        allow_tier_c_standing=request.allow_tier_c_standing or (request.effective_decision_mode != "off" and masks.n_active_vis < 8),
    )
    forget_tombstones = (
        collect_forget_tombstones(
            store, index, query=request.query, as_of_ep=request.event_window_ep,
            scope_index=scope_index, req_scope=request.req_scope, precomputed_probe_vecs=query_vecs,
        )
        if request.query.strip()
        else []
    )

    def _visible_assets(sid: str) -> list[dict[str, Any]]:
        si_chk = index.span_id_to_idx.get(sid)
        if sid in store.sealed_span_ids or si_chk is None or si_chk >= len(masks.eff_sp_mask) or masks.eff_sp_mask[si_chk] <= 0:
            return []
        return [a.to_dict(abstract_only=False) for a in store.span_assets.get(sid, ()) if not a.is_sealed]

    if request.include_spans:
        suppressed_sids, redact_span_text = build_forget_safe_span_accessor(
            store, build_colocated_span_redactor(store)
        )
    else:
        suppressed_sids, redact_span_text = frozenset(), None

    summaries: list[dict[str, Any]] = []
    dag_neighbors: dict[str, set[str]] = {}
    top_asset_refs: list[dict[str, Any]] = []
    seen_top_assets: set[tuple[str, str, int]] = set()
    for bi in visible_sb_indices:
        b = store.blocks[bi]
        cf_peers = list(conflict_notes.get(bi, ()))
        nbs = set(b.updates) | set(b.updated_by) | set(b.after) | set(b.continued_by) | set(cf_peers)
        if nbs:
            dag_neighbors[b.global_id] = nbs
        if not request.has_time_window and bi in raw_deref_sb_set:
            deref_sidxs_bi: list[int] = [
                si
                for si in index.bound_user_sidxs_per_sb[bi]
                if si < len(masks.eff_sp_mask)
                and masks.eff_sp_mask[si] > 0
                and store.spans[si].span_id not in suppressed_sids
            ]
            seen_bi = set(deref_sidxs_bi)
            for si_a in attached_asst_by_sb.get(bi, ()):
                if (
                    si_a not in seen_bi
                    and si_a < len(masks.eff_sp_mask)
                    and masks.eff_sp_mask[si_a] > 0
                    and store.spans[si_a].span_id not in suppressed_sids
                ):
                    seen_bi.add(si_a)
                    deref_sidxs_bi.append(si_a)
            deref_sidxs_bi.sort()
            sum_span_ids = [store.spans[si].span_id for si in deref_sidxs_bi]
        else:
            sum_span_ids = list(b.spans)
        sb_assets: list[dict[str, Any]] = []
        for sid in dict.fromkeys((*b.spans, *sum_span_ids)):
            for ad in _visible_assets(sid):
                sb_assets.append(ad)
                akey = (ad["span_id"], ad["sha256"], int(ad["asset_ord"]))
                if akey not in seen_top_assets:
                    seen_top_assets.add(akey)
                    top_asset_refs.append(ad)
        sum_item: dict[str, Any] = {
            "global_id": b.global_id, "session_id": b.session_id,
            "text": format_bitemporal_text(b.text, b.timestamp, b.occurred_at_hint),
            "timestamp": b.timestamp, "occurred_at_hint": b.occurred_at_hint,
            "facets": list(b.facets), "spans": sum_span_ids,
            "raw_deref": bi in raw_deref_sb_set, "context_only": bi not in raw_deref_sb_set,
            "updates": list(b.updates), "updated_by": list(b.updated_by),
            "after": list(b.after), "continued_by": list(b.continued_by),
            "conflict_with": cf_peers,
            "z_score": round(float(z_scores[bi]), 4) if bi < len(z_scores) else 0.0,
        }
        if sb_assets:
            sum_item["asset_refs"] = sb_assets
        if bi in standing_woken_set:
            sum_item["standing_semantic_hit"] = True
        summaries.append(sum_item)

    spans_out: list[dict[str, Any]] = []
    if request.include_spans and redact_span_text is not None:
        noop_sids_out = getattr(store, "noop_span_ids", set())
        for si in selected_span_indices:
            sp = store.spans[si]
            if sp.span_id in suppressed_sids:
                continue
            sp_entry: dict[str, Any] = {
                "span_id": sp.span_id, "msg_id": sp.msg_id, "msg_idx": sp.msg_idx, "part_idx": sp.part_idx,
                "session_id": sp.session_id, "role": sp.role, "speaker": sp.speaker,
                "timestamp": sp.timestamp, "kind": sp.kind, "source_kind": sp.source_kind,
                "full_text": redact_span_text(sp), "raw_fallback": si in raw_fb_set, "hot_tail": si in hot_tail_set,
            }
            sp_assets = _visible_assets(sp.span_id)
            if sp_assets:
                sp_entry["asset_refs"] = sp_assets
                for ad in sp_assets:
                    akey = (ad["span_id"], ad["sha256"], int(ad["asset_ord"]))
                    if akey not in seen_top_assets:
                        seen_top_assets.add(akey)
                        top_asset_refs.append(ad)
            if request.has_time_window and request.include_noop:
                sp_entry["is_noop"] = sp.span_id in noop_sids_out
            spans_out.append(sp_entry)

    abstained = False
    if not request.defer_abstention and should_abstain_locally(
        already_abstained=False, has_time_window=request.has_time_window, query=request.query,
        summaries=summaries, spans=spans_out, standing_woken_set=standing_woken_set,
        standing_blocks=standing_blocks, has_macro_overview=False,
        effective_decision_mode=request.effective_decision_mode,
    ):
        abstained = True
        standing_blocks = []
        top_asset_refs = []

    return D3ReadoutBundle(
        retrieval_mode=retrieval_mode, abstained=abstained, summaries=summaries, spans=spans_out,
        standing_blocks=standing_blocks, forget_tombstones=forget_tombstones,
        conflict_pairs=[[a, b] for a, b in conflict_pairs_raw], dag_neighbors=dag_neighbors,
        top_asset_refs=top_asset_refs, standing_woken_set=frozenset(standing_woken_set),
        fallback_argmax_used=fallback_argmax_used, n_active_vis=masks.n_active_vis,
        z_scores=z_scores, time_window_meta=time_window_meta,
        eff_sb_mask=masks.eff_sb_mask, eff_full_sb_vis=masks.eff_full_sb_vis,
    )


__all__ = [
    "D3ReadoutBundle", "D3ReadoutRequest", "D3VisibilityMasks",
    "_STANDING_FORMAT_DIRECTIVE_RE", "_TEMPORAL_EVOLUTION_QUERY_RE",
    "_is_substantive_standing_query", "_tombstone_content_keys",
    "build_forget_safe_span_accessor", "build_readout_visibility_masks",
    "collect_forget_tombstones", "collect_standing_blocks",
    "execute_d3_readout", "execute_time_window_readout", "expand_and_deref_d3",
    "parse_iso_epoch", "project_event_window_readout", "should_abstain_locally",
]
