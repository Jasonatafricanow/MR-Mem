"""Pure read-only search, macro-overview, standing-constraint, tombstone, and session-search queries."""

from __future__ import annotations

import logging
import re
import sqlite3
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import numpy as np

from mr_mem_aml.truespan.colocated_redaction import (
    build_colocated_span_redactor,
    build_forgets_text_redactor,
)
from mr_mem_aml.truespan.contract import (
    FORGET_DIRECTIVE_GUARD_RE as _FORGET_DIRECTIVE_GUARD_RE,
)
from mr_mem_aml.truespan.contract import (
    en_light_stem,
)
from mr_mem_aml.truespan.decision_filter import VALID_DECISION_MODES
from mr_mem_aml.truespan.engine import dewrap_query, tokenize_mixed
from mr_mem_aml.truespan.readout_recovery import expand_clean_comessage_spans
from mr_mem_aml.truespan.security import (
    InvalidRequest,
    block_matches_tenant_and_scope,
    extract_explicit_user_id,
    project_search_abstract_only,
    should_enforce_shared_user_filter,
    span_matches_tenant_and_scope,
)
from mr_mem_aml.truespan.session_search import (
    execute_session_search,
    parse_session_search_params,
)

log = logging.getLogger(__name__)

READOUT_PRESETS: dict[str, dict[str, Any]] = {
    "v4.1_benchmark": {
        "z_sig": 4.05,
        "z_span_or": 5.45,
        "z_dir_or": 4.80,
        "dag_hop2_z": 2.10,
        "stage_d_z": 2.30,
        "s3_struct_min_seeds": 3,
        "sup_deref_z": 1.80,
        "raw_fallback_z": 5.30,
    },
    "v4.1_interactive": {
        "z_sig": 3.80,
        "z_span_or": 5.15,
        "z_dir_or": 4.55,
        "dag_hop2_z": 2.10,
        "stage_d_z": 2.30,
        "s3_struct_min_seeds": 3,
        "sup_deref_z": 1.80,
        "raw_fallback_z": 5.30,
    },
}


DEFAULT_STANDING_MAX_CHARS: int = 1200
DEFAULT_MACRO_OVERVIEW_MAX_CHARS: int = 12000
DEFAULT_TIME_WINDOW_MAX_SPANS: int = 200
VALID_OVERVIEW_MODES: frozenset[str] = frozenset({"auto", "always", "off"})


_STANDING_FORMAT_DIRECTIVE_RE = re.compile(
    r"(?:\b(?:output|reply|respond|response|answer|writing|communication|formatting)\s+"
    r"(?:format|style|tone|rule|guideline|preference|in\s+bullet|concisely|briefly)"
    r"|\b(?:always|never|prefer\s+to)\s+(?:reply|respond|answer|format|write|start|end|use\s+(?:bullet|markdown|tables?|json|plain))"
    r"|\b(?:bullet\s*points?|numbered\s+list|markdown|json\s+only|concise\s+(?:answers?|replies|responses?)|"
    r"no\s+emojis?|avoid\s+(?:jargon|emojis?|filler|fluff)|step-by-step\s+(?:format|explanation)|"
    r"plain\s+language|formal\s+tone|casual\s+tone|tl;dr|tldr)\b"
    r"|(?:(?:回复|回答|输出|表达|写作|沟通|交互)(?:时|一律|必须|请|要|格式|风格|语气|口吻|规范)"
    r"|(?:分点|要点列表|表格形式|纯中文|纯英文|双语对照|先给结论|先说结论|直接给结论|不客套|禁(?:止|用)表情|格式要求|输出规范)))",
    re.IGNORECASE,
)

_MACRO_OVERVIEW_QUERY_RE = re.compile(
    r"(?:\b(?:(?:summarize|summary\s+of|summaries\s+of|overview\s+of|recap\s+of|synthesize|synthesise)\s+"
    r"(?:the\s+|our\s+|my\s+|all\s+|key\s+|main\s+|major\s+)?(?:entire|whole|full|complete|overall|all|everything|"
    r"conversation|conversations|discussion|discussions|history|chat|chats|sessions|"
    r"events|topics|projects|milestones|story|journey|points|themes|developments|progress|interactions|exchanges)|"
    r"(?:summarize|summary|overview|recap|synthesize|synthesise)\b.{0,65}\b(?:so\s+far|over\s+time|"
    r"across\s+(?:our|all|the)\s+(?:sessions|conversations|chats|discussions)|"
    r"from\s+(?:our|all|previous|past)\s+(?:sessions|conversations|chats|discussions)|"
    r"we(?:'ve|\s+have)?\s+(?:discussed|talked\s+about|covered)|"
    r"all\s+(?:the\s+)?(?:sessions|conversations|chats|events|topics|projects|discussions))|"
    r"(?:overall|full|complete|entire|comprehensive|global)\s+(?:summary|overview|recap|timeline)|"
    r"(?:how\s+(?:has|have|did)\s+.{0,45}\s+(?:evolved|changed|progressed|developed|shifted)\s+(?:over\s+time|across|since|from))|"
    r"(?:evolution|progression|trajectory|timeline|chronology|history)\s+of\b|"
    r"(?:trace|track|walk\s+(?:me\s+)?through|review)\s+(?:the\s+|our\s+|my\s+)?(?:evolution|progression|timeline|history|changes?|journey|arc|themes?|topics?)|"
    r"(?:all|every|major|main|key|recurring)\s+(?:themes?|topics?|subjects?|interests?|projects?|areas?|patterns?)\s+(?:we(?:'ve|\s+have)?\s+|discussed|covered|talked\s+about|across|from|in\s+(?:our|the)\s+(?:chats?|conversations?|sessions?))|"
    r"(?:what|which)\s+(?:topics?|themes?|projects?|events?)\s+(?:have\s+we|did\s+we)\s+(?:discussed|talked\s+about|covered|worked\s+on)|"
    r"chronolog\w*|"
    r"in\s+(?:what|which|the|correct|proper|chronological|temporal)\s+order|"
    r"order\s+in\s+which|order\s+of\s+(?:the\s+)?(?:events|occurrences|items|steps|actions|these|those|happenings)|"
    r"order\s+(?:the\s+|all\s+|these\s+|those\s+|following\s+)(?:events|items|milestones|activities|occurrences|steps|actions|following)|"
    r"(?:what|which|correct|exact|proper)\s+order|"
    r"(?:arrange|sort|rank|put|place|list)\s+.{0,55}\s+(?:in\s+(?:chronological\s+|temporal\s+|correct\s+)?order|chronologically|by\s+(?:time|date)|from\s+(?:earliest|first|oldest)\s+to\s+(?:latest|last|newest))|"
    r"sequence\s+of|earliest\s+to\s+latest|first\s+to\s+last|oldest\s+to\s+newest|"
    r"which\s+(?:event\s+|one\s+)?(?:came|happened|occurred)\s+(?:first|earlier|last|before|after)|"
    r"in\s+order\s+from|"
    r"list\s+all\s+(?:the\s+)?(?:events|topics|projects|milestones))\b"
    r"|(?:(?:全部|整体|全程|所有|完整|全局|跨会话|多轮|一路|从头到尾|从早到晚).{0,10}(?:总结|梳理|复盘|回顾|概览|脉络|归纳|发生|聊过|主题|演变|演进|历程|盘点|排序)"
    r"|(?:总结|梳理|复盘|回顾|概览|列出|盘点|汇总|归纳).{0,10}(?:全部|所有|整体|全程|完整|主要|核心|今天所有|至今|目前为止|这些天|这段时间)"
    r"|(?:演变|演进|变化)(?:过程|脉络|历程|轨迹|盘点|梳理)"
    r"|(?:按时间|依时间|时间先后|按时间顺序|时间顺序|先后顺序|前后顺序|排列顺序|完整时间线|全部时间线|全局时间线|全程时间线|整体时间线)"
    r"|(?:先发生|后发生|谁先谁后|哪个先发生|全局概览|全程复盘|整体梳理|脉络梳理)))",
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


def _format_bitemporal_text(text: str, timestamp: str, occurred_at_hint: str | None) -> str:
    """Explicitly surface dual-timeline `[timestamp | occurred: occurred_at_hint]` per LCE_FROZEN.md §4."""
    if not occurred_at_hint:
        return text
    tag = f"[{timestamp} | occurred: {occurred_at_hint}]" if timestamp else f"[occurred: {occurred_at_hint}]"
    if text.startswith(tag):
        return text
    return f"{tag} {text}"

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


def _parse_iso_epoch(ts: str | None) -> float | None:
    if not ts or not str(ts).strip():
        return None
    raw = str(ts).strip()
    if len(raw) == 10 and raw[4] == "-" and raw[7] == "-":
        raw = raw + "T23:59:59+00:00"
    dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.timestamp()


def collect_standing_blocks_locked(
    svc: Any, *, eff_sb_mask: np.ndarray, full_sb_vis: np.ndarray, eff_sp_mask: np.ndarray,
    max_chars: int = DEFAULT_STANDING_MAX_CHARS, include_raw_quotes: bool = True,
    standing_woken_set: set[int] | None = None, z_scores: np.ndarray | None = None,
    as_of_ep: float | None = None,
) -> list[dict[str, Any]]:
    """Collect active, non-superseded `standing=True` constraints via 3-tier priority packing:
    Tier-A global output/interaction format directives -> Tier-B query-woken standing hits
    -> Tier-C newest-first remaining standing blocks within `max_chars`."""
    if max_chars <= 0:
        return []
    store = svc.runtime.store
    id_to_bi = {b.global_id: idx for idx, b in enumerate(store.blocks)}
    span_id_to_idx = {sp.span_id: idx for idx, sp in enumerate(store.spans)}
    woken = standing_woken_set or set()

    from .memory_metabolism import (
        filter_standing_blocks_for_metabolism,
        load_blocked_provisional_for_service,
    )

    blocked_prov = load_blocked_provisional_for_service(svc, as_of_ep=as_of_ep)
    eligible_bis: list[int] = []
    for bi, b in enumerate(store.blocks):
        if not b.standing or b.lifecycle != "active" or b.global_id in blocked_prov:
            continue
        if bi >= len(eff_sb_mask) or eff_sb_mask[bi] <= 0 or full_sb_vis[bi] <= 0:
            continue
        if b.forgets or _FORGET_DIRECTIVE_GUARD_RE.search(b.text or ""):
            continue
        if any((uid not in blocked_prov and uid in id_to_bi and eff_sb_mask[id_to_bi[uid]] > 0) for uid in b.updated_by):
            continue
        if not (b.text or "").strip():
            continue
        eligible_bis.append(bi)

    if not eligible_bis:
        return []
    vis_sbs = {store.blocks[i].global_id for i in range(len(store.blocks)) if i < len(eff_sb_mask) and eff_sb_mask[i] > 0}
    vis_sps = {store.spans[i].span_id for i in range(len(store.spans)) if i < len(eff_sp_mask) and eff_sp_mask[i] > 0}
    eligible_bis, cold_tier_c_bis = filter_standing_blocks_for_metabolism(
        svc, eligible_bis, woken, as_of_ep=as_of_ep, visible_sb_ids=vis_sbs, visible_span_ids=vis_sps,
    )
    if not eligible_bis:
        return []

    tier_a = [bi for bi in reversed(eligible_bis) if _STANDING_FORMAT_DIRECTIVE_RE.search(store.blocks[bi].text or "")]
    tier_a_set = set(tier_a)
    tier_b = sorted(
        [bi for bi in eligible_bis if bi in woken and bi not in tier_a_set],
        key=lambda i: (-(float(z_scores[i]) if z_scores is not None and i < len(z_scores) else 0.0), -i),
    )
    tier_ab_set = tier_a_set | set(tier_b)
    tier_c = [bi for bi in reversed(eligible_bis) if bi not in tier_ab_set and bi not in cold_tier_c_bis]
    prioritized = tier_a + tier_b + tier_c
    if not prioritized:
        return []

    redact_span_text = build_colocated_span_redactor(store) if include_raw_quotes else None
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
                si = span_id_to_idx.get(sid)
                if si is None or si >= len(eff_sp_mask) or eff_sp_mask[si] <= 0:
                    continue
                sp = store.spans[si]
                if sp.role != "user":
                    continue
                qtxt = (redact_span_text(sp) or "").strip()
                if not qtxt or _FORGET_DIRECTIVE_GUARD_RE.search(qtxt):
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

def collect_forget_tombstones_locked(
    svc: Any,
    *,
    query: str,
    as_of_ep: float | None,
    scope_index: Mapping[str, Mapping[str, Any]] | None,
    req_scope: str | None,
    explicit_user_id: str | None = None,
    enforce_user: bool = False,
    max_tombstones: int = 2,
) -> list[dict[str, Any]]:
    """On-demand third-person `[FORGET]` tombstones when query targets a sealed forget directive (0 raw span leak)."""
    if not query.strip() or max_tombstones <= 0:
        return []
    store = svc.runtime.store
    forget_bis = [bi for bi, b in enumerate(store.blocks) if b.forgets]
    if not forget_bis:
        return []

    ro = svc.runtime.readout()
    id_to_bi = {b.global_id: idx for idx, b in enumerate(store.blocks)}
    core_q, opt_probes = dewrap_query(query.strip())
    probes = [core_q] + [p.strip() for p in opt_probes if p and p.strip()]
    probe_toks_list = [_tombstone_content_keys(p) for p in probes]
    probe_isos: list[np.ndarray | None] = [None] * len(probes)
    if len(ro.v_sbs) == len(store.blocks) and len(ro.v_sbs_iso) == len(store.blocks):
        q_vecs = svc.encode_fn(probes)
        for idx_p, q_vec in enumerate(q_vecs):
            if q_vec.shape[0] == ro.corpus_mean_vec.shape[1]:
                q_c = q_vec - ro.corpus_mean_vec[0]
                probe_isos[idx_p] = (
                    q_c / (float(np.linalg.norm(q_c)) + 1e-12)
                ).astype(np.float32)
            else:
                probe_isos[idx_p] = q_vec

    scored: list[tuple[float, int, Any]] = []
    for bi in forget_bis:
        b = store.blocks[bi]
        if as_of_ep is not None:
            b_ep = _parse_iso_epoch(b.timestamp)
            if b_ep is not None and b_ep > as_of_ep + 1e-6:
                continue
        if enforce_user or req_scope is not None:
            cand_sids = list(b.spans)
            for tid in b.forgets:
                tb = store.block_by_id.get(tid)
                if tb is not None:
                    cand_sids.extend(tb.spans)
            if not cand_sids or not all(
                span_matches_tenant_and_scope(
                    sid,
                    scope_index,
                    user_id=explicit_user_id,
                    scope=req_scope,
                    enforce_user=enforce_user,
                )
                for sid in cand_sids
            ):
                continue

        # Match against compiled summary vectors/tokens ONLY (never read or output sealed spans)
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
        for idx_p, (p_toks, p_iso) in enumerate(
            zip(probe_toks_list, probe_isos, strict=True)
        ):
            max_iso = -1.0
            if p_iso is not None:
                for mbi in match_bis:
                    if mbi < len(ro.v_sbs_iso):
                        max_iso = max(max_iso, float(np.dot(ro.v_sbs_iso[mbi], p_iso)))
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
    redact_tombstone = build_forgets_text_redactor(store) if scored else (lambda txt: txt)
    out: list[dict[str, Any]] = []
    for _sc, _bi, b in scored[:max_tombstones]:
        raw_directive = (b.text or "").strip()
        directive = redact_tombstone(raw_directive).strip() if raw_directive else ""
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

def build_macro_overview_locked(
    svc: Any,
    *,
    eff_sb_mask: np.ndarray,
    full_sb_vis: np.ndarray,
    as_of_raw: str | None,
    max_chars: int = DEFAULT_MACRO_OVERVIEW_MAX_CHARS,
    include_evolved_history: bool = False,
    req_scope: str | None = None,
    user_id: str | None = None,
    enforce_user: bool = False,
) -> dict[str, Any] | None:
    """Build a zero-LLM chronological ProjectTree + Stretch macro overview strictly within visible active SBs."""
    store = svc.runtime.store
    ro = svc.runtime.readout()
    id_to_bi = {b.global_id: idx for idx, b in enumerate(store.blocks)}

    vis_bis = [
        bi
        for bi, b in enumerate(store.blocks)
        if b.lifecycle == "active"
        and not b.forgets
        and bi < len(eff_sb_mask)
        and eff_sb_mask[bi] > 0
        and full_sb_vis[bi] > 0
    ]
    if not vis_bis:
        return None
    vis_ids = {store.blocks[bi].global_id for bi in vis_bis}

    pre_vecs = {
        store.blocks[bi].global_id: ro.v_sbs[bi]
        for bi in vis_bis
        if bi < len(ro.v_sbs)
    }
    effective_stretches: list[Any] = []
    stored_links: list[Any] = []
    try:
        from mr_mem_aml.truespan.cognition_readout import filter_rejected_stretch_links
        from mr_mem_aml.truespan.timeline_export import load_effective_stretches

        effective_stretches, raw_links = load_effective_stretches(
            store, svc.sqlite_path, as_of_raw=as_of_raw, vis_ids=vis_ids,
            strict_vis=(enforce_user or req_scope is not None),
            stage_d_directed_edges=getattr(svc.runtime, "_cached_stage_d_directed_edges", None) or None,
        )
        stored_links = filter_rejected_stretch_links(
            svc, raw_links, {st.stretch_id: st for st in effective_stretches}, as_of=as_of_raw
        )
    except (sqlite3.Error, ValueError, OSError):
        log.warning("stretch overlay load failed during macro overview", exc_info=True)
        effective_stretches, stored_links = [], []

    trees_out: list[dict[str, Any]] = []
    cross_analogies_out: list[dict[str, Any]] = []
    sops_out: list[dict[str, Any]] = []
    try:
        forest = svc.get_or_build_project_forest(
            profile_mode=svc._default_tree_profile_mode(req_scope),
            scope=req_scope, user_id=(user_id if enforce_user else None), as_of=as_of_raw,
            precomputed_sb_vecs=pre_vecs, stretches=effective_stretches or None,
            stretch_links=stored_links or None,
        )
        for node in forest.trees[:12]:
            node_vis = [gid for gid in node.active_sb_ids if gid in vis_ids]
            if not node_vis:
                continue
            trees_out.append({
                "tree_id": node.tree_id, "stable_key": node.stable_key,
                "label": node.root_signature or ", ".join(node.root_anchors[:4]),
                "sb_count": len(node_vis), "start_ts": node.start_ts, "end_ts": node.end_ts,
                "member_ids": node_vis[:12], "stretch_ids": list(node.stretch_ids),
                "bridge_link_ids": list(node.bridge_link_ids),
                "contract_count": len(node.contracts), "scar_count": len(node.scars),
            })
        kept_lk_ids = {lk.link_id for lk in stored_links}
        cross_analogies_out = [
            dict(a) for a in forest.cross_tree_analogies if str(a.get("link_id") or "") in kept_lk_ids
        ][:8]
        if svc.sqlite_path.exists():
            from mr_mem_aml.truespan.cognition_readout import filter_rejected_sops

            vis_sops = [
                s.to_dict()
                for s in filter_rejected_sops(svc, svc.get_project_tree_store().load_sops(as_of=as_of_raw), as_of=as_of_raw)
                if not s.support_sb_ids or all(gid in vis_ids for gid in s.support_sb_ids)
            ]
            sops_out = vis_sops[:8]
    except Exception:  # noqa: BLE001 - fail-soft macro overview projection
        log.warning("build_emergent_project_trees failed during macro overview", exc_info=True)
        trees_out = []

    stretches_out: list[dict[str, Any]] = []
    for st_rec in effective_stretches:
        vis_members = [gid for gid in st_rec.member_sb_ids if gid in vis_ids]
        if len(vis_members) < 2:
            continue
        chain_texts = [
            store.block_by_id[gid].text
            for gid in vis_members
            if gid in store.block_by_id
        ]
        stretches_out.append(
            {
                "stretch_id": st_rec.stretch_id,
                "session_ids": list(st_rec.session_ids),
                "occurred_start": st_rec.occurred_start,
                "occurred_end": st_rec.occurred_end,
                "member_ids": vis_members,
                "summary": st_rec.stretch_summary or " -> ".join(chain_texts[:4]),
            }
        )

    # Chronological active SB milestone timeline (strictly respecting visibility)
    def _sb_sort_key(bi: int) -> tuple[str, int]:
        blk = store.blocks[bi]
        return (str(blk.occurred_at_hint or blk.timestamp or ""), bi)

    timeline_out: list[dict[str, Any]] = []
    for bi in sorted(vis_bis, key=_sb_sort_key):
        blk = store.blocks[bi]
        active_updaters = [
            uid
            for uid in blk.updated_by
            if uid in id_to_bi and eff_sb_mask[id_to_bi[uid]] > 0
        ]
        if active_updaters and not include_evolved_history:
            continue
        evolved_from: list[str] = []
        if blk.updates:
            queue_anc = list(blk.updates)
            seen_anc: set[str] = {blk.global_id}
            while queue_anc:
                anc_id = queue_anc.pop(0)
                if anc_id in seen_anc or anc_id not in id_to_bi:
                    continue
                seen_anc.add(anc_id)
                abi = id_to_bi[anc_id]
                if abi < len(eff_sb_mask) and eff_sb_mask[abi] > 0:
                    evolved_from.append(anc_id)
                    queue_anc.extend(store.blocks[abi].updates)
        ml_entry: dict[str, Any] = {
            "global_id": blk.global_id,
            "session_id": blk.session_id,
            "timestamp": blk.occurred_at_hint or blk.timestamp,
            "text": _format_bitemporal_text(blk.text, blk.timestamp, blk.occurred_at_hint),
        }
        if evolved_from:
            ml_entry["evolved_from"] = evolved_from
        if active_updaters:
            ml_entry["superseded_by"] = active_updaters
        timeline_out.append(ml_entry)

    lines: list[str] = ["[Macro Memory Overview (Chronological Skeleton)]"]
    used = len(lines[0])
    # Reserve >=70% of max_chars for full chronological timeline coverage (earliest -> latest)
    # so global summarization and event-ordering queries never truncate later sessions.
    aux_budget = max(400, int(max_chars * 0.30))
    if trees_out:
        hdr = "Topic / Project Trees:"
        lines.append(hdr)
        used += len(hdr) + 1
        for tr in trees_out[:8]:
            ts_r = f" ({tr['start_ts']}..{tr['end_ts']})" if tr["start_ts"] or tr["end_ts"] else ""
            row = f"- [{tr['tree_id']}]{ts_r} {tr['label']} ({tr['sb_count']} blocks)"
            if used + len(row) + 1 > aux_budget:
                break
            lines.append(row)
            used += len(row) + 1

    if stretches_out and used < aux_budget - 80:
        hdr = "Evolution Stretches:"
        lines.append(hdr)
        used += len(hdr) + 1
        for sr in stretches_out[:12]:
            ts_r = f"[{sr['occurred_start']}..{sr['occurred_end']}] " if sr["occurred_start"] else ""
            row = f"- {ts_r}{sr['summary']}"
            if used + len(row) + 1 > aux_budget:
                break
            lines.append(row)
            used += len(row) + 1

    if timeline_out and used < max_chars - 80:
        hdr = "Chronological Timeline Milestones:"
        lines.append(hdr)
        used += len(hdr) + 1
        rem_tl = max_chars - used
        # Estimate total timeline length; if over budget, compress per-row text & stride evenly
        # across the entire temporal span instead of dropping the tail.
        raw_rows: list[str] = []
        for ml in timeline_out:
            ts_s = f"[{ml['timestamp']}] " if ml["timestamp"] else ""
            sess_s = f"({ml['session_id']}) " if ml["session_id"] else ""
            sup_s = (
                f"[{ml['global_id']}, superseded by {', '.join(ml['superseded_by'])}] "
                if ml.get("superseded_by")
                else ""
            )
            evo_s = (
                f" (evolved from {', '.join(ml['evolved_from'])})"
                if ml.get("evolved_from")
                else ""
            )
            raw_rows.append(f"- {ts_s}{sess_s}{sup_s}{ml['text']}{evo_s}")
        total_tl_len = sum(len(r) + 1 for r in raw_rows)
        if total_tl_len <= rem_tl:
            for row in raw_rows:
                lines.append(row)
                used += len(row) + 1
        else:
            per_row_cap = max(64, (rem_tl // max(1, len(raw_rows))) - 2)
            if per_row_cap < 64:
                step = max(1, len(raw_rows) // max(1, rem_tl // 68))
                chosen = raw_rows[::step]
                if chosen[-1] != raw_rows[-1]:
                    chosen.append(raw_rows[-1])
            else:
                chosen = raw_rows
            for row in chosen:
                r_trim = row if len(row) <= per_row_cap else (row[: per_row_cap - 1].rstrip() + "…")
                if used + len(r_trim) + 1 > max_chars:
                    break
                lines.append(r_trim)
                used += len(r_trim) + 1

    mo_res: dict[str, Any] = {
        "trees": trees_out, "stretches": stretches_out,
        "timeline": timeline_out, "rendered_text": "\n".join(lines),
    }
    if cross_analogies_out:
        mo_res["cross_tree_analogies"] = cross_analogies_out
    if sops_out:
        mo_res["sops"] = sops_out
    return mo_res

_PROPOSAL_CTX_KEYS: tuple[str, ...] = (
    "open_frontier",
    "wakeup_candidates",
    "canonical_facets",
    "next_msg_idx",
    "body_piggyback_instruction",
    "body_piggyback_static_prefix",
    "body_piggyback_dynamic_tail",
)


def _parse_optional_str(payload: Mapping[str, Any], key: str, err: str) -> str | None:
    raw = payload.get(key)
    if raw is not None and not isinstance(raw, str):
        raise InvalidRequest(err)
    return raw.strip() if isinstance(raw, str) and raw.strip() else None


def _parse_bool_flag(payload: Mapping[str, Any], key: str, default: bool) -> bool:
    raw = payload.get(key, default)
    if not isinstance(raw, bool):
        raise InvalidRequest(f"{key} must be a boolean")
    return raw


def _parse_clamped_int(payload: Mapping[str, Any], key: str, default: int, lo: int, hi: int) -> int:
    try:
        return max(lo, min(hi, int(payload.get(key, default))))
    except (TypeError, ValueError) as exc:
        raise InvalidRequest(f"{key} must be an integer") from exc


def _parse_iso_bound(raw: str | None, *, end_of_day: bool) -> float | None:
    if not raw:
        return None
    val = raw
    if len(val) == 10 and val[4] == "-" and val[7] == "-":
        val += "T23:59:59.999999+00:00" if end_of_day else "T00:00:00+00:00"
    return _parse_iso_epoch(val)


def _attach_proposal_context(
    target: dict[str, Any],
    pctx: Mapping[str, Any],
    *,
    include_inspiration_piggyback: bool,
) -> None:
    for key in _PROPOSAL_CTX_KEYS:
        target[key] = pctx[key]
    if include_inspiration_piggyback:
        target["inspiration_piggyback"] = pctx.get("inspiration_piggyback")


@dataclass(frozen=True)
class SearchRequest:
    """Validated, boundary-clamped parameters for TrueSpan ``/v1/memory/search``."""

    time_from_raw: str | None
    time_to_raw: str | None
    has_time_window: bool
    time_from_ep: float | None
    time_to_ep: float | None
    query: str
    core_q_for_routing: str
    is_temporal_evolution: bool
    req_scope: str | None
    filter_session_id: str | None
    is_abstract_only: bool
    include_spans: bool
    include_noop: bool
    standing_max_chars: int
    overview_mode: str
    overview_max_chars: int
    max_window_spans: int
    preset: str
    preset_cfg: Mapping[str, Any]
    raw_small_corpus_min_cos: Any
    as_of_raw: Any
    as_of_ep: float | None
    include_proposal_ctx: bool
    include_inspiration_piggyback: bool
    user_id: str
    session_id: str
    compile_profile: str | None
    decision_mode: str | None
    explicit_user_id: str | None = None
    readout_mode: str = "evidence_only"
    expand_compiled_spans: bool = False
    compiled_limit: int = 5
    include_guardrails: bool = False

    @classmethod
    def from_payload(
        cls,
        payload: Mapping[str, Any],
        *,
        enforced_read_tier: str | None = None,
        options: Sequence[str] | None = None,
    ) -> SearchRequest:
        if not isinstance(payload, Mapping):
            raise InvalidRequest("JSON object required")

        time_from_raw = payload.get("time_from")
        time_to_raw = payload.get("time_to")
        tf_clean = _parse_optional_str(payload, "time_from", "time_from must be an ISO-8601 string")
        tt_clean = _parse_optional_str(payload, "time_to", "time_to must be an ISO-8601 string")
        has_time_window = bool(tf_clean or tt_clean)
        try:
            time_from_ep = _parse_iso_bound(tf_clean, end_of_day=False)
            time_to_ep = _parse_iso_bound(tt_clean, end_of_day=True)
        except ValueError as exc:
            raise InvalidRequest(f"Invalid time_from/time_to ISO-8601 timestamp: {exc}") from exc
        if time_from_ep is not None and time_to_ep is not None and time_from_ep > time_to_ep:
            raise InvalidRequest("time_from must be <= time_to")

        query_raw = payload.get("query")
        if query_raw is None and has_time_window:
            query = ""
        elif not isinstance(query_raw, str) or (not query_raw.strip() and not has_time_window):
            raise InvalidRequest("query must be a nonempty string")
        else:
            query = query_raw

        raw_options = options if options is not None else payload.get("options")
        if raw_options is not None:
            if isinstance(raw_options, (str, bytes)) or not isinstance(raw_options, Sequence):
                raise InvalidRequest("options must be a list of strings")
            clean_opts = [str(o).strip() for o in raw_options if isinstance(o, str) and o.strip()]
            if clean_opts and query.strip() and not dewrap_query(query)[1]:
                query = query.rstrip() + "\nOptions:\n" + "\n".join(f"- {o}" for o in clean_opts)

        core_q_for_routing, _ = dewrap_query(query.strip())
        is_temporal_evolution = bool(
            core_q_for_routing and _TEMPORAL_EVOLUTION_QUERY_RE.search(core_q_for_routing)
        )
        explicit_user_id = extract_explicit_user_id(payload)
        req_scope = _parse_optional_str(payload, "scope", "scope must be a string")
        filter_session_id = _parse_optional_str(
            payload, "filter_session_id", "filter_session_id must be a string"
        )

        is_abstract_only = (enforced_read_tier == "abstract_only") or bool(
            payload.get("disallow_raw_spans", False)
        )
        raw_inc_spans = _parse_bool_flag(payload, "include_spans", True)
        include_spans = (not is_abstract_only) and raw_inc_spans
        raw_inc_noop = _parse_bool_flag(payload, "include_noop", False)
        if raw_inc_noop and not has_time_window:
            raise InvalidRequest(
                "include_noop=True is only allowed when time_from or time_to is specified"
            )
        raw_inc_standing = _parse_bool_flag(payload, "include_standing", True)
        parsed_standing_max = _parse_clamped_int(
            payload, "standing_max_chars", DEFAULT_STANDING_MAX_CHARS, 0, 8000
        )
        standing_max_chars = parsed_standing_max if raw_inc_standing else 0

        overview_mode = str(payload.get("overview_mode") or "auto").strip().lower()
        if overview_mode not in VALID_OVERVIEW_MODES:
            raise InvalidRequest(
                f"Unsupported overview_mode {overview_mode!r}; "
                f"expected one of {sorted(VALID_OVERVIEW_MODES)}"
            )
        overview_max_chars = _parse_clamped_int(
            payload, "overview_max_chars", DEFAULT_MACRO_OVERVIEW_MAX_CHARS, 256, 24000
        )
        max_window_spans = _parse_clamped_int(
            payload, "max_window_spans", DEFAULT_TIME_WINDOW_MAX_SPANS, 1, 1000
        )

        preset = str(payload.get("preset") or "v4.1_interactive").strip()
        if preset not in READOUT_PRESETS:
            raise ValueError(
                f"Unsupported preset {preset!r}; valid presets: {sorted(READOUT_PRESETS)}"
            )
        preset_cfg = dict(READOUT_PRESETS[preset])
        for opt_k in (
            "z_sig",
            "z_span_or",
            "z_dir_or",
            "dag_hop2_z",
            "stage_d_z",
            "raw_fallback_z",
            "sup_deref_z",
        ):
            if payload.get(opt_k) is not None:
                preset_cfg[opt_k] = float(payload[opt_k])
        if is_temporal_evolution and payload.get("sup_deref_z") is None:
            preset_cfg["sup_deref_z"] = min(float(preset_cfg["sup_deref_z"]), 0.65)

        as_of_raw = payload.get("as_of")
        as_of_ep = (
            _parse_iso_epoch(str(as_of_raw))
            if as_of_raw is not None and str(as_of_raw).strip()
            else None
        )
        include_proposal_ctx = (not is_abstract_only) and bool(
            payload.get("include_proposal_context") or payload.get("include_frontier")
        )
        req_profile = payload.get("compile_profile")
        if req_profile is not None and not isinstance(req_profile, str):
            raise ValueError("compile_profile must be a string")

        cand_dm = _parse_optional_str(payload, "decision_mode", "decision_mode must be a string")
        req_decision_mode = cand_dm.lower() if cand_dm else None
        if req_decision_mode is not None and req_decision_mode not in VALID_DECISION_MODES:
            raise InvalidRequest(
                f"Unsupported decision_mode {req_decision_mode!r}; "
                f"expected one of {sorted(VALID_DECISION_MODES)}"
            )

        from mr_mem_aml.truespan.cognition_readout import resolve_readout_mode

        readout_mode = resolve_readout_mode(payload)
        expand_compiled_spans = _parse_bool_flag(payload, "expand_compiled_spans", False)
        compiled_limit = _parse_clamped_int(payload, "compiled_limit", 5, 0, 20)
        include_guardrails = _parse_bool_flag(
            payload, "include_guardrails", readout_mode == "compiled_first"
        )
        return cls(
            time_from_raw=time_from_raw, time_to_raw=time_to_raw, has_time_window=has_time_window,
            time_from_ep=time_from_ep, time_to_ep=time_to_ep, query=query,
            core_q_for_routing=core_q_for_routing, is_temporal_evolution=is_temporal_evolution,
            req_scope=req_scope, filter_session_id=filter_session_id, is_abstract_only=is_abstract_only,
            include_spans=include_spans, include_noop=has_time_window and raw_inc_noop,
            standing_max_chars=standing_max_chars, overview_mode=overview_mode,
            overview_max_chars=overview_max_chars, max_window_spans=max_window_spans,
            preset=preset, preset_cfg=preset_cfg, raw_small_corpus_min_cos=payload.get("small_corpus_min_cos"),
            as_of_raw=as_of_raw, as_of_ep=as_of_ep, include_proposal_ctx=include_proposal_ctx,
            include_inspiration_piggyback=(include_proposal_ctx and bool(payload.get("include_inspiration_piggyback", False))),
            user_id=explicit_user_id or "default",
            session_id=str(payload.get("session_id") or "default").strip() or "default",
            compile_profile=req_profile, decision_mode=req_decision_mode,
            explicit_user_id=explicit_user_id, readout_mode=readout_mode,
            expand_compiled_spans=expand_compiled_spans, compiled_limit=compiled_limit,
            include_guardrails=include_guardrails,
        )


@dataclass(frozen=True)
class _RetrievalPassResult:
    retrieval_mode: str
    visible_sb_indices: list[int]
    selected_span_indices: list[int]
    z_scores: np.ndarray
    conflict_notes: Mapping[int, Sequence[str]]
    raw_fb_set: set[int]
    standing_woken_set: set[int]
    fallback_argmax_used: bool
    conflict_pairs: list[list[str]]
    time_window_meta: dict[str, Any] | None = None


def _read_scope_index_readonly(svc: Any) -> Mapping[str, Mapping[str, Any]]:
    from .metabolism_store import open_readonly_sqlite

    conn = open_readonly_sqlite(svc.sqlite_path)
    if conn is None:
        return {}
    try:
        return svc.repo.read_scope_index(conn)
    finally:
        conn.close()


def _compute_visibility_masks(
    svc: Any,
    store: Any,
    ro: Any,
    req: SearchRequest,
) -> tuple[
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    Mapping[str, Mapping[str, Any]] | None,
    bool,
]:
    active_sb_mask: np.ndarray | None = None
    visible_span_mask: np.ndarray | None = None
    sb_full_visible_mask: np.ndarray | None = None

    if req.as_of_ep is not None:
        cutoff = req.as_of_ep + 1e-6
        sp_vis = np.ones(len(store.spans), dtype=np.float32)
        for idx, sp in enumerate(store.spans):
            ep = _parse_iso_epoch(sp.timestamp)
            if ep is not None and ep > cutoff:
                sp_vis[idx] = 0.0
        visible_span_mask = sp_vis

        sb_any = ro.active_sb_mask.copy()
        sb_full = ro.active_sb_mask.copy()
        for bi, b in enumerate(store.blocks):
            if b.lifecycle != "active":
                sb_any[bi] = 0.0
                sb_full[bi] = 0.0
                continue
            sp_eps = [
                ep
                for sid in b.spans
                if sid in store.span_by_id
                and (ep := _parse_iso_epoch(store.span_by_id[sid].timestamp)) is not None
            ]
            if not sp_eps:
                b_ep = _parse_iso_epoch(b.timestamp)
                if b_ep is not None and b_ep > cutoff:
                    sb_any[bi] = 0.0
                    sb_full[bi] = 0.0
            else:
                if min(sp_eps) > cutoff:
                    sb_any[bi] = 0.0
                if max(sp_eps) > cutoff:
                    sb_full[bi] = 0.0
        active_sb_mask = sb_any
        sb_full_visible_mask = sb_full

    scope_index: Mapping[str, Mapping[str, Any]] | None = None
    need_scope_index = req.req_scope is not None or (
        getattr(svc, "tenant_isolation", "shared") == "shared"
        and req.explicit_user_id is not None
    )
    if need_scope_index:
        scope_index = _read_scope_index_readonly(svc)

    enforce_user = should_enforce_shared_user_filter(
        getattr(svc, "tenant_isolation", "shared"),
        req.explicit_user_id,
        scope_index,
    )
    if enforce_user or req.req_scope is not None:
        sc_sp_vis = np.array(
            [
                1.0
                if span_matches_tenant_and_scope(
                    sp.span_id,
                    scope_index,
                    user_id=req.explicit_user_id,
                    scope=req.req_scope,
                    enforce_user=enforce_user,
                )
                else 0.0
                for sp in store.spans
            ],
            dtype=np.float32,
        )
        visible_span_mask = (
            sc_sp_vis if visible_span_mask is None else (visible_span_mask * sc_sp_vis)
        )

        sc_sb = ro.active_sb_mask.copy()
        for bi, b in enumerate(store.blocks):
            if b.lifecycle != "active" or not block_matches_tenant_and_scope(
                b,
                scope_index,
                user_id=req.explicit_user_id,
                scope=req.req_scope,
                enforce_user=enforce_user,
            ):
                sc_sb[bi] = 0.0
        active_sb_mask = sc_sb if active_sb_mask is None else (active_sb_mask * sc_sb)
        sb_full_visible_mask = (
            sc_sb if sb_full_visible_mask is None else (sb_full_visible_mask * sc_sb)
        )

    eff_sb_mask = ro.active_sb_mask if active_sb_mask is None else active_sb_mask
    eff_sp_mask = (
        ro.unsealed_span_mask
        if visible_span_mask is None
        else (ro.unsealed_span_mask * visible_span_mask)
    )
    eff_full_sb_vis = (
        eff_sb_mask if sb_full_visible_mask is None else (eff_sb_mask * sb_full_visible_mask)
    )
    return (
        active_sb_mask,
        visible_span_mask,
        sb_full_visible_mask,
        eff_sb_mask,
        eff_sp_mask,
        eff_full_sb_vis,
        scope_index,
        enforce_user,
    )


def _run_time_window_retrieval(
    store: Any,
    req: SearchRequest,
    *,
    eff_sb_mask: np.ndarray,
    eff_sp_mask: np.ndarray,
    eff_full_sb_vis: np.ndarray,
    visible_span_mask: np.ndarray | None,
) -> _RetrievalPassResult:
    """Episodic time-window fast path: chronological readout immune to Null-Z starvation."""
    eff_to_ep: float | None = req.time_to_ep
    if req.as_of_ep is not None:
        eff_to_ep = req.as_of_ep if eff_to_ep is None else min(eff_to_ep, req.as_of_ep)

    if req.include_noop:
        tw_sp_mask = np.array(
            [0.0 if sp.span_id in store.sealed_span_ids else 1.0 for sp in store.spans],
            dtype=np.float32,
        )
        if visible_span_mask is not None:
            tw_sp_mask = tw_sp_mask * visible_span_mask
    else:
        tw_sp_mask = eff_sp_mask

    matched_sp: list[tuple[float, int, int, int]] = []
    for si, sp in enumerate(store.spans):
        if tw_sp_mask[si] <= 0 or (
            req.filter_session_id is not None and sp.session_id != req.filter_session_id
        ):
            continue
        sp_ep = _parse_iso_epoch(sp.timestamp)
        if sp_ep is None:
            continue
        if (req.time_from_ep is not None and sp_ep < req.time_from_ep - 1e-6) or (
            eff_to_ep is not None and sp_ep > eff_to_ep + 1e-6
        ):
            continue
        matched_sp.append((sp_ep, sp.msg_idx, sp.part_idx, si))
    matched_sp.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
    selected_span_indices = [item[3] for item in matched_sp[: req.max_window_spans]]
    selected_sp_id_set = {store.spans[si].span_id for si in selected_span_indices}

    visible_sb_indices: list[int] = []
    for bi, b in enumerate(store.blocks):
        if (
            eff_sb_mask[bi] <= 0
            or eff_full_sb_vis[bi] <= 0
            or b.lifecycle != "active"
            or (req.filter_session_id is not None and b.session_id != req.filter_session_id)
        ):
            continue
        if any(sid in selected_sp_id_set for sid in b.spans):
            visible_sb_indices.append(bi)
            continue
        b_ep = _parse_iso_epoch(b.occurred_at_hint or b.timestamp)
        if (
            b_ep is not None
            and (req.time_from_ep is None or b_ep >= req.time_from_ep - 1e-6)
            and (eff_to_ep is None or b_ep <= eff_to_ep + 1e-6)
        ):
            visible_sb_indices.append(bi)

    return _RetrievalPassResult(
        retrieval_mode="time_window",
        visible_sb_indices=visible_sb_indices,
        selected_span_indices=selected_span_indices,
        z_scores=np.zeros(len(store.blocks), dtype=np.float32),
        conflict_notes={},
        raw_fb_set=set(),
        standing_woken_set=set(),
        fallback_argmax_used=False,
        conflict_pairs=[],
        time_window_meta={
            "time_from": req.time_from_raw,
            "time_to": req.time_to_raw,
            "filter_session_id": req.filter_session_id,
            "include_noop": req.include_noop,
            "matched_spans": len(matched_sp),
            "returned_spans": len(selected_span_indices) if req.include_spans else 0,
            "truncated": len(matched_sp) > req.max_window_spans,
        },
    )


def _ensure_unlabeled_surface3_overlay(svc: Any, store: Any, ro: Any) -> None:
    """Lazily merge label-free geometric Surface-3 cohorts onto `ro.surface3_groups` once per store gen."""
    cur_gen = int(getattr(svc, "_store_gen", 0))
    if getattr(ro, "_unlabeled_s3_gen", -1) == cur_gen or len(ro.v_sbs) != len(store.blocks):
        return
    ro._unlabeled_s3_gen = cur_gen
    active_sessions = {b.session_id for b in store.blocks if b.lifecycle == "active" and b.session_id}
    if len(active_sessions) < 3:
        return
    from .surface3_cohorts import discover_unlabeled_surface3_cohorts, merge_surface3_groups

    pre_vecs = {b.global_id: ro.v_sbs[bi] for bi, b in enumerate(store.blocks) if b.lifecycle == "active"}
    base_groups = ro._build_surface3_groups()
    s3_res = discover_unlabeled_surface3_cohorts(
        store, svc.encode_fn, existing_surface3_groups=base_groups, precomputed_sb_vecs=pre_vecs,
    )
    if s3_res.cohorts:
        ro.surface3_groups = merge_surface3_groups(base_groups, s3_res.cohorts, encode_fn=svc.encode_fn)


def _run_hybrid_retrieval(
    svc: Any, store: Any, ro: Any, req: SearchRequest, *,
    active_sb_mask: np.ndarray | None, visible_span_mask: np.ndarray | None,
    sb_full_visible_mask: np.ndarray | None, eff_sb_mask: np.ndarray,
    eff_sp_mask: np.ndarray, n_active_vis: int,
) -> _RetrievalPassResult:
    """Hybrid Null-Z retrieval plus small-corpus cold-start & unbound raw-fallback guards."""
    _ensure_unlabeled_surface3_overlay(svc, store, ro)
    cfg = req.preset_cfg
    q_clean = req.query.strip()
    res = ro.retrieve_pure_mechanism(
        q_clean, z_sig=cfg["z_sig"], z_span_or=cfg["z_span_or"], z_dir_or=cfg["z_dir_or"],
        sup_deref_z=cfg["sup_deref_z"], raw_fallback_z=cfg["raw_fallback_z"],
        dag_hop2_z=cfg["dag_hop2_z"], s3_struct_min_seeds=cfg["s3_struct_min_seeds"],
        stage_d_siblings=svc.runtime._cached_stage_d_siblings or None, stage_d_z=cfg["stage_d_z"],
        active_sb_mask=active_sb_mask, visible_span_mask=visible_span_mask,
        sb_full_visible_mask=sb_full_visible_mask,
    )
    raw_fb_set = set(res.get("raw_fallback_span_indices", ()))
    visible_sb_indices = list(res["visible_note_sb_indices"])
    selected_span_indices = list(res["span_indices"])

    # Small-sample cold-start guard (< 24 active visible blocks where Median/MAD null saturates)
    if (
        not visible_sb_indices
        and not selected_span_indices
        and 0 < n_active_vis < 24
        and len(ro.v_sbs) == len(store.blocks)
    ):
        q_vec = svc.encode_fn([q_clean])[0]
        sb_cos = (ro.v_sbs @ q_vec).astype(np.float32)
        sp_cos = (
            (ro.v_spans @ q_vec).astype(np.float32)
            if len(ro.v_spans) == len(store.spans)
            else np.zeros(len(store.spans), dtype=np.float32)
        )
        scored_small: list[tuple[float, int]] = []
        for bi, b in enumerate(store.blocks):
            if eff_sb_mask[bi] <= 0 or b.lifecycle != "active":
                continue
            if b.updated_by and any(
                succ in store.block_by_id
                and store.block_by_id[succ].lifecycle == "active"
                and (succ_idx := ro.sb_id_to_idx.get(succ)) is not None
                and eff_sb_mask[succ_idx] > 0
                for succ in b.updated_by
            ):
                continue
            best_c = max(
                [float(sb_cos[bi])]
                + [
                    float(sp_cos[si])
                    for sid in b.spans
                    if (si := ro.span_id_to_idx.get(sid)) is not None and eff_sp_mask[si] > 0
                ]
            )
            if best_c >= float(req.raw_small_corpus_min_cos or 0.55):
                scored_small.append((best_c, bi))
        scored_small.sort(key=lambda x: -x[0])
        visible_sb_indices = [bi for _, bi in scored_small]
        seen_sp: set[int] = set()
        for bi in visible_sb_indices:
            for sid in store.blocks[bi].spans:
                si = ro.span_id_to_idx.get(sid)
                if si is not None and eff_sp_mask[si] > 0 and si not in seen_sp:
                    seen_sp.add(si)
                    selected_span_indices.append(si)
        selected_span_indices.sort()

    # Small-corpus raw_fallback for unbound surviving spans (e.g. after contaminated SB retraction)
    if not req.is_abstract_only and n_active_vis < 24 and len(ro.v_spans) == len(store.spans):
        all_active_bound = {
            si for bi, sidxs in enumerate(ro.bound_sidxs_per_sb) if eff_sb_mask[bi] > 0 for si in sidxs
        }
        unbound_vis = [si for si in range(len(store.spans)) if si not in all_active_bound and eff_sp_mask[si] > 0]
        if unbound_vis:
            q_vec_fb = svc.encode_fn([q_clean])[0]
            sp_cos_fb, bm_sp_fb = (ro.v_spans @ q_vec_fb).astype(np.float32), ro.bm_spans.score(q_clean)
            sel_set = set(selected_span_indices)
            min_cos = float(req.raw_small_corpus_min_cos or 0.55)
            for si in unbound_vis:
                if si not in sel_set and (float(sp_cos_fb[si]) >= min_cos or float(bm_sp_fb[si]) >= 0.8):
                    selected_span_indices.append(si)
                    raw_fb_set.add(si)
                    sel_set.add(si)
            selected_span_indices.sort()

    if not req.is_abstract_only and req.include_spans and selected_span_indices:
        selected_span_indices = expand_clean_comessage_spans(
            store, ro, selected_span_indices, eff_sp_mask=eff_sp_mask,
            z_sp=res.get("span_affinities", np.zeros(0, dtype=np.float32)),
            z_sp_opt=res.get("span_opt_affinities"),
            query_texts=[q_clean] + list(res.get("clause_probes") or ()),
            encode_fn=svc.encode_fn,
        )

    return _RetrievalPassResult(
        retrieval_mode="standard", visible_sb_indices=visible_sb_indices,
        selected_span_indices=selected_span_indices,
        z_scores=res.get("z_scores", np.zeros(0, dtype=np.float32)),
        conflict_notes=res.get("conflict_notes", {}), raw_fb_set=raw_fb_set,
        standing_woken_set=set(res.get("standing_woken_sb_indices", ())),
        fallback_argmax_used=bool(res.get("fallback_argmax_used", False)),
        conflict_pairs=[[a, b] for a, b in res.get("conflict_pairs", ())],
    )


def _format_search_response(
    req: SearchRequest,
    *,
    retrieval_mode: str,
    summaries: list[dict[str, Any]],
    spans_out: list[dict[str, Any]],
    standing_blocks: list[dict[str, Any]],
    forget_tombstones: list[dict[str, Any]],
    conflict_pairs: list[list[str]],
    top_asset_refs: list[dict[str, Any]],
    time_window_meta: dict[str, Any] | None,
    macro_overview: dict[str, Any] | None,
    abstained: bool,
    decision_meta: dict[str, Any] | None,
    pctx: Mapping[str, Any] | None,
    compiled_cognition: list[dict[str, Any]] | None = None,
    guardrails: dict[str, list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Assemble final HTTP/MCP search response envelope, data items, and tier projections."""
    data_items: list[dict[str, Any]] = []
    if not abstained:
        for sb_st in standing_blocks:
            quotes = (
                " ("
                + " | ".join(f"{qsp['speaker']}: {qsp['full_text']}" for qsp in sb_st["spans"])
                + ")"
                if sb_st.get("spans")
                else ""
            )
            data_items.append(
                {
                    "id": f"standing:{sb_st['global_id']}",
                    "text": f"[STANDING] {sb_st['text']}{quotes}",
                    "timestamp": sb_st["timestamp"],
                    "metadata": {
                        "kind": "standing",
                        "global_id": sb_st["global_id"],
                        "session_id": sb_st["session_id"],
                        "facets": sb_st["facets"],
                        "pinned_standing": True,
                    },
                }
            )
    for ft in forget_tombstones:
        data_items.append(
            {
                "id": f"forget:{ft['global_id']}",
                "text": ft["text"],
                "timestamp": ft["timestamp"],
                "metadata": {
                    "kind": "forget_tombstone",
                    "global_id": ft["global_id"],
                    "target_ids": ft["target_ids"],
                },
            }
        )
    if not abstained and macro_overview is not None and macro_overview.get("rendered_text"):
        data_items.append(
            {
                "id": "macro:overview",
                "text": macro_overview["rendered_text"],
                "timestamp": "",
                "metadata": {
                    "kind": "macro_overview",
                    "tree_count": len(macro_overview.get("trees") or ()),
                    "stretch_count": len(macro_overview.get("stretches") or ()),
                    "timeline_count": len(macro_overview.get("timeline") or ()),
                },
            }
        )
    for s in summaries:
        cf_tag = (
            f" [CONFLICT_WITH: {', '.join(s['conflict_with'])}]" if s["conflict_with"] else ""
        )
        meta_d: dict[str, Any] = {
            "kind": "summary",
            "global_id": s["global_id"],
            "session_id": s["session_id"],
            "facets": s["facets"],
            "updates": s.get("updates", []),
            "updated_by": s.get("updated_by", []),
            "after": s.get("after", []),
            "continued_by": s.get("continued_by", []),
            "conflict_with": s["conflict_with"],
            "z_score": s["z_score"],
        }
        if s.get("occurred_at_hint"):
            meta_d["occurred_at_hint"] = s["occurred_at_hint"]
        if "decision_prob" in s:
            meta_d["decision_prob"] = s["decision_prob"]
        data_items.append(
            {
                "id": f"sb:{s['global_id']}",
                "text": f"{s['text']}{cf_tag}",
                "timestamp": s["timestamp"],
                "metadata": meta_d,
            }
        )
    if req.include_spans:
        for sp_d in spans_out:
            data_items.append(
                {
                    "id": f"span:{sp_d['span_id']}",
                    "text": f"{sp_d['speaker']}: {sp_d['full_text']}",
                    "timestamp": sp_d["timestamp"],
                    "metadata": {
                        "kind": "span",
                        "span_id": sp_d["span_id"],
                        "session_id": sp_d["session_id"],
                        "role": sp_d["role"],
                        "source_kind": sp_d["source_kind"],
                        "raw_fallback": sp_d["raw_fallback"],
                    },
                }
            )

    if not abstained and (compiled_cognition or guardrails):
        from mr_mem_aml.truespan.cognition_readout import prepend_compiled_cognition_data_items

        data_items = prepend_compiled_cognition_data_items(
            data_items, compiled_cognition or (), guardrails=guardrails
        )

    result: dict[str, Any] = {
        "engine_mode": "truespan_v41", "retrieval_mode": retrieval_mode, "preset": req.preset,
        "as_of": req.as_of_raw, "abstained": abstained, "include_spans": req.include_spans,
        "summaries": summaries, "spans": spans_out, "standing_blocks": standing_blocks,
        "forget_tombstones": forget_tombstones, "conflict_pairs": conflict_pairs, "data": data_items,
    }
    if req.readout_mode == "compiled_first":
        result["readout_mode"] = req.readout_mode
        result["compiled_cognition"] = [] if abstained else list(compiled_cognition or ())
    if not abstained and guardrails:
        result["guardrails"] = guardrails
    if top_asset_refs:
        result["asset_refs"] = top_asset_refs
    if time_window_meta is not None:
        result["time_window"] = time_window_meta
    if macro_overview is not None:
        result["macro_overview"] = macro_overview
    if decision_meta is not None:
        result["decision_filter"] = decision_meta
    if req.is_abstract_only:
        projected = project_search_abstract_only(result)
        projected["abstained"] = abstained
        if not abstained and (compiled_cognition or projected.get("guardrails")):
            from mr_mem_aml.truespan.cognition_readout import prepend_compiled_cognition_data_items

            projected["data"] = prepend_compiled_cognition_data_items(
                projected["data"], compiled_cognition or (), guardrails=projected.get("guardrails")
            )
        if decision_meta is not None:
            projected["decision_filter"] = decision_meta
        return projected
    if pctx is not None:
        _attach_proposal_context(
            result, pctx, include_inspiration_piggyback=req.include_inspiration_piggyback
        )
    return result


def execute_service_search(
    svc: Any,
    payload: Mapping[str, Any],
    *,
    enforced_read_tier: str | None = None,
    options: Sequence[str] | None = None,
) -> dict[str, Any]:
    """POST /v1/memory/search & MCP memory_search: whitened Null-Z, time-window replay, standing & macro overview."""
    req = SearchRequest.from_payload(
        payload, enforced_read_tier=enforced_read_tier, options=options
    )
    as_of_str = str(req.as_of_raw) if req.as_of_raw is not None else None

    with svc._state_lock:
        store = svc.runtime.store
        if not store.blocks and not store.spans:
            empty_res: dict[str, Any] = {
                "engine_mode": "truespan_v41",
                "preset": req.preset,
                "as_of": req.as_of_raw,
                "summaries": [],
                "spans": [],
                "conflict_pairs": [],
                "data": [],
            }
            if req.is_abstract_only:
                return project_search_abstract_only(empty_res)
            if req.include_proposal_ctx:
                resolved_p = svc._resolve_profile(
                    user_id=req.user_id,
                    request_override=req.compile_profile,
                    scope=req.req_scope,
                )
                empty_pctx = svc._build_turn_proposal_context_locked(
                    user_id=req.user_id,
                    session_id=req.session_id,
                    query=req.query.strip(),
                    resolved=resolved_p,
                    include_inspiration_piggyback=req.include_inspiration_piggyback,
                    as_of=as_of_str,
                    scope=req.req_scope,
                    explicit_user_id=req.explicit_user_id,
                )
                _attach_proposal_context(
                    empty_res,
                    empty_pctx,
                    include_inspiration_piggyback=req.include_inspiration_piggyback,
                )
            return empty_res

        ro = svc.runtime.readout()
        (
            active_sb_mask,
            visible_span_mask,
            sb_full_visible_mask,
            eff_sb_mask,
            eff_sp_mask,
            eff_full_sb_vis,
            scope_index,
            enforce_user,
        ) = _compute_visibility_masks(svc, store, ro, req)
        n_active_vis = int(np.sum(eff_sb_mask > 0))

        pass_res = (
            _run_time_window_retrieval(
                store, req, eff_sb_mask=eff_sb_mask, eff_sp_mask=eff_sp_mask,
                eff_full_sb_vis=eff_full_sb_vis, visible_span_mask=visible_span_mask,
            )
            if req.has_time_window
            else _run_hybrid_retrieval(
                svc, store, ro, req, active_sb_mask=active_sb_mask,
                visible_span_mask=visible_span_mask, sb_full_visible_mask=sb_full_visible_mask,
                eff_sb_mask=eff_sb_mask, eff_sp_mask=eff_sp_mask, n_active_vis=n_active_vis,
            )
        )
        retrieval_mode = pass_res.retrieval_mode
        macro_overview: dict[str, Any] | None = None

        standing_blocks = collect_standing_blocks_locked(
            svc, eff_sb_mask=eff_sb_mask, full_sb_vis=eff_full_sb_vis, eff_sp_mask=eff_sp_mask,
            max_chars=req.standing_max_chars, include_raw_quotes=req.include_spans,
            standing_woken_set=pass_res.standing_woken_set, z_scores=pass_res.z_scores, as_of_ep=req.as_of_ep,
        )
        forget_tombstones = (
            collect_forget_tombstones_locked(
                svc,
                query=req.query,
                as_of_ep=req.as_of_ep,
                scope_index=scope_index,
                req_scope=req.req_scope,
                explicit_user_id=req.explicit_user_id,
                enforce_user=enforce_user,
            )
            if req.query.strip()
            else []
        )
        want_macro = req.overview_mode == "always" or (
            req.overview_mode == "auto"
            and not req.has_time_window
            and bool(req.core_q_for_routing)
            and bool(_MACRO_OVERVIEW_QUERY_RE.search(req.core_q_for_routing))
        )
        if want_macro:
            macro_overview = build_macro_overview_locked(
                svc,
                eff_sb_mask=eff_sb_mask,
                full_sb_vis=eff_full_sb_vis,
                as_of_raw=as_of_str,
                max_chars=req.overview_max_chars,
                include_evolved_history=req.is_temporal_evolution,
                req_scope=req.req_scope,
                user_id=req.explicit_user_id,
                enforce_user=enforce_user,
            )
            if macro_overview is not None and retrieval_mode == "standard":
                retrieval_mode = "macro_overview"

        def _visible_asset_dicts_for_span(sid: str) -> list[dict[str, Any]]:
            if sid in store.sealed_span_ids:
                return []
            si_chk = ro.span_id_to_idx.get(sid)
            if si_chk is None or si_chk >= len(eff_sp_mask) or eff_sp_mask[si_chk] <= 0:
                return []
            return [
                a.to_dict(abstract_only=False)
                for a in store.span_assets.get(sid, ())
                if not a.is_sealed
            ]

        summaries: list[dict[str, Any]] = []
        dag_neighbors: dict[str, set[str]] = {}
        top_asset_refs: list[dict[str, Any]] = []
        seen_top_assets: set[tuple[str, str, int]] = set()
        for bi in pass_res.visible_sb_indices:
            b = store.blocks[bi]
            cf_peers = list(pass_res.conflict_notes.get(bi, ()))
            nbs = (
                set(b.updates)
                | set(b.updated_by)
                | set(b.after)
                | set(b.continued_by)
                | set(cf_peers)
            )
            if nbs:
                dag_neighbors[b.global_id] = nbs
            sb_assets: list[dict[str, Any]] = []
            for sid in b.spans:
                for ad in _visible_asset_dicts_for_span(sid):
                    sb_assets.append(ad)
                    akey = (ad["span_id"], ad["sha256"], int(ad["asset_ord"]))
                    if akey not in seen_top_assets:
                        seen_top_assets.add(akey)
                        top_asset_refs.append(ad)
            sum_item: dict[str, Any] = {
                "global_id": b.global_id,
                "session_id": b.session_id,
                "text": _format_bitemporal_text(b.text, b.timestamp, b.occurred_at_hint),
                "timestamp": b.timestamp,
                "occurred_at_hint": b.occurred_at_hint,
                "facets": list(b.facets),
                "spans": list(b.spans),
                "updates": list(b.updates),
                "updated_by": list(b.updated_by),
                "after": list(b.after),
                "continued_by": list(b.continued_by),
                "conflict_with": cf_peers,
                "z_score": round(float(pass_res.z_scores[bi]), 4)
                if bi < len(pass_res.z_scores)
                else 0.0,
            }
            if sb_assets:
                sum_item["asset_refs"] = sb_assets
            if bi in pass_res.standing_woken_set:
                sum_item["standing_semantic_hit"] = True
            summaries.append(sum_item)

        spans_out: list[dict[str, Any]] = []
        if req.include_spans:
            noop_sids_out: set[str] = getattr(store, "noop_span_ids", set())
            redact_span_text = build_colocated_span_redactor(store)
            for si in pass_res.selected_span_indices:
                sp = store.spans[si]
                sp_entry: dict[str, Any] = {
                    "span_id": sp.span_id,
                    "msg_id": sp.msg_id,
                    "msg_idx": sp.msg_idx,
                    "part_idx": sp.part_idx,
                    "session_id": sp.session_id,
                    "role": sp.role,
                    "speaker": sp.speaker,
                    "timestamp": sp.timestamp,
                    "kind": sp.kind,
                    "source_kind": sp.source_kind,
                    "full_text": redact_span_text(sp),
                    "raw_fallback": si in pass_res.raw_fb_set,
                }
                sp_assets = _visible_asset_dicts_for_span(sp.span_id)
                if sp_assets:
                    sp_entry["asset_refs"] = sp_assets
                    for ad in sp_assets:
                        akey = (ad["span_id"], ad["sha256"], int(ad["asset_ord"]))
                        if akey not in seen_top_assets:
                            seen_top_assets.add(akey)
                            top_asset_refs.append(ad)
                if req.has_time_window and req.include_noop:
                    sp_entry["is_noop"] = sp.span_id in noop_sids_out
                spans_out.append(sp_entry)

        from mr_mem_aml.truespan.cognition_readout import apply_search_readout_postprocess_locked

        summaries, spans_out, compiled_cognition, matched_guardrails = (
            apply_search_readout_postprocess_locked(
                svc, ro, eff_sb_mask, req, summaries, spans_out,
                as_of_str=as_of_str, scope_index=scope_index, enforce_user=enforce_user,
            )
        )

        conflict_pairs = pass_res.conflict_pairs
        pctx: dict[str, Any] | None = None
        if (not req.is_abstract_only) and req.include_proposal_ctx:
            resolved_p = svc._resolve_profile(
                user_id=req.user_id, request_override=req.compile_profile, scope=req.req_scope,
            )
            pctx = svc._build_turn_proposal_context_locked(
                user_id=req.user_id, session_id=req.session_id, query=req.query.strip(),
                resolved=resolved_p, include_inspiration_piggyback=req.include_inspiration_piggyback,
                as_of=as_of_str,
                query_sb_z_scores=pass_res.z_scores if len(pass_res.z_scores) == len(store.blocks) else None,
                matched_sb_ids=[s["global_id"] for s in summaries],
                scope=req.req_scope, explicit_user_id=req.explicit_user_id,
            )

    # Run optional Gemini Decisions 1 sidecar filter OUTSIDE svc._state_lock.
    abstained = False
    decision_meta: dict[str, Any] | None = None
    if (
        svc.decision_filter is not None
        and not req.has_time_window
        and (summaries or standing_blocks or macro_overview is not None or compiled_cognition)
    ):
        dec_res = svc.decision_filter.filter_readout(
            query=req.query.strip(), summaries=summaries, spans=spans_out,
            conflict_pairs=conflict_pairs, dag_neighbors=dag_neighbors,
            fallback_argmax_used=pass_res.fallback_argmax_used, active_block_count=n_active_vis,
            standing_blocks=standing_blocks if standing_blocks else None,
            has_semantic_standing_hits=bool(pass_res.standing_woken_set),
            macro_overview_text=(str(macro_overview.get("rendered_text") or "") if macro_overview is not None else None),
            as_of=as_of_str, mode_override=req.decision_mode,
        )
        summaries, spans_out, conflict_pairs = dec_res["summaries"], dec_res["spans"], dec_res["conflict_pairs"]
        abstained, decision_meta = bool(dec_res["abstained"]), dec_res["meta"]
        if abstained:
            macro_overview, standing_blocks, top_asset_refs = None, [], []
            compiled_cognition, matched_guardrails = [], None
        elif top_asset_refs:
            kept_sids = {sp_d["span_id"] for sp_d in spans_out} | {
                sid for s in summaries for sid in (s.get("spans") or ())
            }
            top_asset_refs = [ad for ad in top_asset_refs if ad["span_id"] in kept_sids]

    return _format_search_response(
        req, retrieval_mode=retrieval_mode, summaries=summaries, spans_out=spans_out,
        standing_blocks=standing_blocks, forget_tombstones=forget_tombstones,
        conflict_pairs=conflict_pairs, top_asset_refs=top_asset_refs,
        time_window_meta=pass_res.time_window_meta, macro_overview=macro_overview,
        abstained=abstained, decision_meta=decision_meta, pctx=pctx,
        compiled_cognition=compiled_cognition, guardrails=matched_guardrails,
    )


@dataclass(frozen=True, slots=True)
class _SessionSearchStoreSnapshot:
    """Immutable snapshot of span state so regex/BM25 search executes outside ``_state_lock``."""

    spans: tuple[Any, ...]
    sealed_span_ids: frozenset[str]
    noop_span_ids: frozenset[str]
    span_assets: dict[str, tuple[Any, ...]]


def execute_service_session_search(
    svc: Any,
    payload: Mapping[str, Any],
    *,
    enforced_read_tier: str | None = None,
) -> dict[str, Any]:
    """POST /v1/memory/session_search & MCP memory_session_search: lock-free zero-LLM raw-span recall."""
    params = parse_session_search_params(payload, enforced_read_tier=enforced_read_tier)
    scope_index: Mapping[str, Mapping[str, Any]] | None = None
    with svc._state_lock:
        live_store = svc.runtime.store
        need_scope_index = params.scope is not None or (
            getattr(svc, "tenant_isolation", "shared") == "shared"
            and params.explicit_user_id is not None
        )
        if need_scope_index:
            scope_index = _read_scope_index_readonly(svc)
        enforce_user = should_enforce_shared_user_filter(
            getattr(svc, "tenant_isolation", "shared"),
            params.explicit_user_id,
            scope_index,
        )
        snap = _SessionSearchStoreSnapshot(
            spans=tuple(live_store.spans),
            sealed_span_ids=frozenset(live_store.sealed_span_ids),
            noop_span_ids=frozenset(getattr(live_store, "noop_span_ids", ())),
            span_assets={
                sid: tuple(assets)
                for sid, assets in (getattr(live_store, "span_assets", None) or {}).items()
            },
        )
        redactor = build_colocated_span_redactor(live_store)
    # Execute BM25 / literal / regex matching strictly OUTSIDE svc._state_lock.
    return execute_session_search(
        snap,
        payload,
        enforced_read_tier=enforced_read_tier,
        scope_index=scope_index,
        redact_fn=redactor,
        enforce_user=enforce_user,
        bm25_cache_key=live_store,
    )
