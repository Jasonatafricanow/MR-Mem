"""D3 Pure Stateless Readout Projection (graph closure, 1:1 span deref, visibility masks, time-window, event-window projection, standing/forget readout).

Strict purity invariants: zero service instance references, zero locks, zero D5/D6 sidecar imports.
"""

from __future__ import annotations

import re
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import numpy as np

from .colocated_redaction import (
    _mask_span_text,
    build_colocated_span_redactor,
    build_partial_forget_redactors,
)
from .contract import FORGET_DIRECTIVE_GUARD_RE, en_light_stem, tokenize_mixed
from .retrieval import (
    D2QueryMasks,
    D2RetrievalResult,
    D2ScoringParams,
    TrueSpanIndex,
    _compute_whitened_null_z_detailed,
    _is_substantive_standing_query,
    dewrap_query,
    retrieve_d2_seeds,
)
from .security import match_scope
from .segmenter import Span
from .store import TrueSpanStore, format_bitemporal_text

_CLAUSE_BOUNDARY_RE = re.compile(r"(?<=[。！？!?\n；;])")

_TOMBSTONE_STOPWORDS: frozenset[str] = frozenset(
    {
        "to", "in", "of", "on", "at", "by", "as", "an", "is", "it", "be", "do", "or",
        "if", "so", "up", "no", "my", "we", "me", "us", "he", "she", "his", "her",
        "its", "our", "am", "not", "but", "all", "out", "any", "one", "get", "got",
        "did", "does", "don", "doesn", "didn", "won", "own", "off", "new", "now", "too",
        "the", "and", "for", "with", "from", "that", "this", "have", "has", "had",
        "what", "when", "where", "which", "who", "how", "about", "user", "assistant",
        "ask", "asks", "asked", "asking", "explicitly", "request", "requested", "requests",
        "instruct", "instructs", "instructed", "forget", "forgot", "forgetting", "please",
        "delete", "deleted", "erase", "erased", "remove", "removed", "retract", "retracted",
        "memory", "remember", "prior", "earlier", "previous", "topic", "detail", "details",
        "information", "mention", "mentioned", "told", "said", "personal", "preference",
        "prefer", "prefers", "preferred", "recommend", "recommendation", "suggest", "suggestion",
        "option", "options", "would", "could", "should", "they", "their", "them", "your",
        "you", "are", "was", "were", "can", "will", "just", "also", "like", "likes", "liked",
        "love", "loves", "enjoy", "enjoys", "enjoyed", "enjoying", "avoid", "avoids", "without",
        "know", "want", "wants", "wanted", "some", "more", "most", "less", "very", "pretty",
        "quite", "into", "make", "makes", "making", "made", "take", "takes", "taking",
        "give", "gives", "giving", "keep", "keeps", "keeping", "stay", "staying", "help",
        "good", "best", "great", "nice", "fun", "little", "lot", "lots", "few",
        "time", "times", "day", "days", "week", "weeks", "month", "months", "year", "years",
        "work", "life", "feel", "feels", "felt", "feeling", "think", "need", "going",
        "look", "looks", "looking", "try", "trying", "tried", "use", "uses", "used", "using",
        "way", "ways", "thing", "things", "people", "person", "others", "someone", "nothing",
        "there", "here", "been", "being", "other", "than", "then", "only", "even", "still",
        "well", "back", "down", "much", "many", "something", "anything", "everything",
        "really", "actually", "often", "usually", "sometimes", "always", "never",
        "maybe", "might", "plan", "around", "through", "over", "after", "before", "during",
        "between", "under", "again", "while", "because", "since", "though", "until", "able",
        "sure",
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


def _try_parse_iso_epoch(ts: str | None) -> float | None:
    """Safely parse ISO-8601 date/timestamp, returning None for non-ISO relative hints."""
    try:
        return parse_iso_epoch(ts)
    except ValueError:
        return None


def resolve_store_reference_epoch(
    store: TrueSpanStore,
    *,
    event_window_ep: float | None = None,
) -> float | None:
    """Resolve deterministic memory-side reference epoch without fabricating wall-clock time."""
    if event_window_ep is not None:
        return event_window_ep
    latest: float | None = None
    for sp in store.spans:
        if not getattr(sp, "time_given", True) or not sp.timestamp:
            continue
        ep = _try_parse_iso_epoch(sp.timestamp)
        if ep is not None and (latest is None or ep > latest):
            latest = ep
    return latest


def is_expired_open_block(
    blk: Any,
    *,
    reference_ep: float | None = None,
) -> bool:
    """Memory-side terminator freeze check for dated `happened='open'` plans (LCE_FROZEN §3).

    Strictly memory-side metadata — never emits `[EXPIRED]`/`[OPEN]` stamps into D4 readout text
    per `LCE_FROZEN §4.1`. Time passing freezes the plan ('曾有此计划'), never proves execution.
    """
    if getattr(blk, "happened", "unknown") != "open":
        return False
    if getattr(blk, "settled_by", None) or reference_ep is None:
        return False
    occ_ep = _try_parse_iso_epoch(getattr(blk, "occurred_at_hint", None))
    return occ_ep is not None and occ_ep < reference_ep - 1e-6


def effective_memory_happened(
    blk: Any,
    *,
    reference_ep: float | None = None,
) -> str:
    """Memory-side effective terminator state (`'past'` when settled or past scheduled time)."""
    raw = str(getattr(blk, "happened", "unknown") or "unknown")
    if raw != "open":
        return raw
    if getattr(blk, "settled_by", None) or is_expired_open_block(blk, reference_ep=reference_ep):
        return "past"
    return "open"


def _is_redacted_only_stub(text: str) -> bool:
    """Return True when redaction left a dead `[REDACTED]` stub with < 6 surviving alnum chars."""
    if "[REDACTED]" not in text:
        return False
    return sum(1 for ch in text.replace("[REDACTED]", "") if ch.isalnum()) < 6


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
            if st and st not in _TOMBSTONE_STOPWORDS:
                keys.add(st)
            elif not st:
                keys.add(low)
        else:
            keys.add(low)
    return keys


def build_forget_safe_span_accessor(
    store: Any,
    base_redactor: Callable[[Span], str],
) -> tuple[frozenset[str], Callable[[Span], str]]:
    """Structural readout guard for `forgets`-turn spans & dual-bound assistant confirmation echoes."""
    partial_span_redactor, _ = build_partial_forget_redactors(store)

    def _composed_base(sp: Span) -> str:
        t = base_redactor(sp)
        if t == sp.full_text:
            return partial_span_redactor(sp)
        pt = partial_span_redactor(sp)
        return pt if pt != sp.full_text else t

    cmd_blocks = [b for b in store.blocks if getattr(b, "forgets", ())]
    if not cmd_blocks:
        return frozenset(), _composed_base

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
            return frozenset(), _composed_base
        return (
            sup_cached,
            lambda sp: ov_cached[sp.span_id] if sp.span_id in ov_cached else _composed_base(sp),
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
            # Active multi-attribute standing targets are surgically redacted via
            # `build_partial_forget_redactors`; never pull their whole spans into echo suppression.
            if tb is not None and tb.lifecycle == "archived" and tb not in cluster:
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
        return frozenset(), _composed_base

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
        cur_txt = _composed_base(sp)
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
        return frozenset(), _composed_base

    return (
        sup_frozen,
        lambda sp: overrides[sp.span_id] if sp.span_id in overrides else _composed_base(sp),
    )


def _is_unadopted_open_question_sb(
    store: TrueSpanStore,
    index: TrueSpanIndex,
    bi: int,
    eff_sp_mask: np.ndarray,
) -> bool:
    """P2.3 unadopted assistant guard: short single-turn exploratory question on an unsettled `open` SB."""
    blk = store.blocks[bi]
    if getattr(blk, "happened", "unknown") != "open":
        return False
    if blk.settled_by or blk.continued_by:
        return False
    user_sidxs = [si for si in index.bound_user_sidxs_per_sb[bi] if eff_sp_mask[si] > 0]
    if not user_sidxs:
        return False
    if len({store.spans[si].msg_idx for si in user_sidxs}) > 1:
        return False
    if any(
        getattr(store.spans[si], "source_kind", "user_authored") != "user_authored"
        for si in user_sidxs
    ):
        return False
    user_text = " ".join((store.spans[si].full_text or "").strip() for si in user_sidxs).strip()
    return 0 < len(user_text) <= 280 and ("?" in user_text or "？" in user_text)


def expand_and_deref_d3(
    store: TrueSpanStore,
    index: TrueSpanIndex,
    d2_result: D2RetrievalResult,
    *,
    raw_fallback_z: float | None = 5.3,
    cross_session_rel_ratio: float = 0.55,
    stage_d_siblings: dict[int, set[int]] | None = None,
    stage_d_z: float | None = None,
    enable_hot_tail: bool = True,
    raw_fallback: bool | None = None,
    skeleton_max_chars: int = 5000,
    **_compat_unused: Any,
) -> dict[str, Any]:
    """Stateless D3 directed anti-backflow closure, 1:1 bound-span deref, hot-tail pairing & raw fallback."""
    n_active_sbs = d2_result.active_sb_count
    n_valid_sp = d2_result.valid_span_count
    if n_active_sbs <= 0 and n_valid_sp <= 0:
        return {
            "sb_indices": [],
            "base_seed_sb_indices": [],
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
            "pre_seal_data": dict(d2_result.pre_seal_data),
            "broad_multi_session": False,
            "active_session_count": 0,
            "relevant_session_count": 0,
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
    base_set: set[int] = set()
    raw_deref_sbs: set[int] = set()
    standing_woken: set[int] = set(d2_result.standing_woken_bis)
    conflict_pairs_set: set[tuple[str, str]] = set()
    conflict_notes: dict[int, list[str]] = {}
    deref_spans: set[int] = set()

    if n_active_sbs > 0:
        id_to_bi = {b.global_id: idx for idx, b in enumerate(store.blocks)}
        base_set = set(d2_result.base_seed_bis)
        admitted_seeds = sorted(base_set | standing_woken)
        admitted_seed_set = set(admitted_seeds)

        if len(d2_result.rel_sb) == len(store.blocks):
            rel_sb = d2_result.rel_sb
        else:
            bg_sb = d2_result.bg_med_sb_cos
            bg_sp = d2_result.bg_med_sp_cos_all
            rel_sb = np.zeros(len(store.blocks), dtype=np.float32)
            for bi in range(len(store.blocks)):
                if eff_sb_mask[bi] <= 0:
                    continue
                sp_vis = [si for si in index.bound_user_sidxs_per_sb[bi] if eff_sp_mask[si] > 0]
                rel_sb[bi] = max(
                    [
                        0.0,
                        float(raw_cos_sb[bi]) - bg_sb,
                        *(float(raw_cos_sp[si]) - bg_sp for si in sp_vis),
                    ]
                )

        max_admitted_rel = max((float(rel_sb[bi]) for bi in admitted_seeds), default=0.0)
        has_dense_rel = max_admitted_rel > 0.0

        def _has_lexical_affinity(bi_chk: int) -> bool:
            if float(b_sb[bi_chk]) > 1e-6:
                return True
            return any(
                eff_sp_mask[si_n] > 0 and float(b_sp[si_n]) > 1e-6
                for si_n in index.bound_user_sidxs_per_sb[bi_chk]
            )

        def _can_follow_after(cur: int, nxt: int) -> bool:
            if store.blocks[nxt].session_id == store.blocks[cur].session_id:
                return float(rel_sb[nxt]) > 0.0 or _has_lexical_affinity(nxt)
            if has_dense_rel:
                return (
                    float(rel_sb[nxt]) >= cross_session_rel_ratio * max_admitted_rel
                    and float(rel_sb[nxt]) > 0.0
                )
            return cur in admitted_seed_set and _has_lexical_affinity(nxt)

        # Directed anti-backflow BFS (0fd31e9 native mechanism):
        # - updates/updated_by, retracts/retracted_by, settles/settled_by & contradicts/contradicted_by:
        #   100% unconditional bidirectional strong kernel closure.
        # - after (parents): mode in ("both", "rel", "up") -> enqueue "up" (0 parent->sibling backflow).
        # - continued_by (children): mode in ("both", "rel", "down") -> enqueue "down" (0 child->parent bounce).
        admitted_sbs: set[int] = set(admitted_seeds)
        strong_closure_bis: set[int] = set(admitted_seeds)
        visited_modes: dict[int, set[str]] = {bi: {"both"} for bi in admitted_seeds}
        queue: deque[tuple[int, str]] = deque((bi, "both") for bi in admitted_seeds)

        def _enqueue(nxt: int, mode: str, *, is_strong: bool = False) -> None:
            if eff_sb_mask[nxt] <= 0:
                return
            admitted_sbs.add(nxt)
            if is_strong:
                strong_closure_bis.add(nxt)
            modes = visited_modes.setdefault(nxt, set())
            if mode not in modes:
                modes.add(mode)
                queue.append((nxt, mode))

        while queue:
            cur, mode = queue.popleft()
            blk_cur = store.blocks[cur]
            for ref_id in (
                *blk_cur.updates,
                *blk_cur.updated_by,
                *blk_cur.retracts,
                *blk_cur.retracted_by,
                *blk_cur.settles,
                *blk_cur.settled_by,
            ):
                nxt = id_to_bi.get(ref_id)
                if nxt is not None and eff_sb_mask[nxt] > 0:
                    _enqueue(nxt, "rel", is_strong=True)
            if mode in ("both", "rel", "up"):
                for ref_id in blk_cur.after:
                    nxt = id_to_bi.get(ref_id)
                    if nxt is not None and eff_sb_mask[nxt] > 0 and _can_follow_after(cur, nxt):
                        _enqueue(nxt, "up")
            if mode in ("both", "rel", "down"):
                for ref_id in blk_cur.continued_by:
                    nxt = id_to_bi.get(ref_id)
                    if nxt is not None and eff_sb_mask[nxt] > 0 and _can_follow_after(cur, nxt):
                        _enqueue(nxt, "down")

        # Bounded 1-hop primary-anchor conflict closure (only primary strong-chain anchors
        # `rel >= cross_session_rel_ratio * max_admitted_rel` expand up to top-2 direct peers —
        # prevents 2-hop conflict stars and stops tail seeds from hijacking unrelated queries).
        conflict_origins = set(strong_closure_bis)
        for bi in sorted(conflict_origins):
            if eff_sb_mask[bi] <= 0 or full_sb_vis[bi] <= 0:
                continue
            if has_dense_rel and float(rel_sb[bi]) < cross_session_rel_ratio * max_admitted_rel:
                continue
            blk_cf = store.blocks[bi]
            direct_peers = [
                (pid, id_to_bi[pid])
                for pid in dict.fromkeys((*blk_cf.contradicts, *blk_cf.contradicted_by))
                if pid in id_to_bi
                and eff_sb_mask[id_to_bi[pid]] > 0
                and full_sb_vis[id_to_bi[pid]] > 0
            ]
            direct_peers.sort(
                key=lambda item: (-float(rel_sb[item[1]]), -float(z_scores[item[1]]), item[1])
            )
            for peer_id, pbi in direct_peers[:2]:
                admitted_sbs.add(pbi)
                strong_closure_bis.add(pbi)
                pair = tuple(
                    sorted((blk_cf.global_id, peer_id), key=lambda gid: id_to_bi.get(gid, 0))
                )
                conflict_pairs_set.add((pair[0], pair[1]))

        eff_stage_d_z = (
            2.3 if (stage_d_siblings is not None and stage_d_z is None) else stage_d_z
        )
        if stage_d_siblings is not None and eff_stage_d_z is not None:
            for bi in list(strong_closure_bis):
                for sbi in stage_d_siblings.get(bi, ()):
                    if (
                        eff_sb_mask[sbi] > 0
                        and full_sb_vis[sbi] > 0
                        and float(z_scores[sbi]) >= eff_stage_d_z
                    ):
                        admitted_sbs.add(sbi)

        # Distribution-driven broad-session chronological skeleton (ZERO regex, ZERO Stretch):
        # When active-SB scores are mathematically broad and flat across >=3 sessions, append
        # 1-line `context_only=True` (`raw_deref=False`, zero raw-span dump) stems round-robin
        # across relevant sessions (uncovered sessions first) so D4 `[HISTORY]` renders the full
        # chronological timeline skeleton without raw-span bloat.
        if (
            d2_result.broad_multi_session
            and admitted_seeds
            and not d2_result.fallback_argmax_used
            and skeleton_max_chars > 0
        ):
            admitted_sessions = {store.blocks[bi].session_id for bi in admitted_sbs}
            sess_queues: dict[str, list[int]] = {}
            for bi in range(len(store.blocks)):
                if bi in admitted_sbs or eff_sb_mask[bi] <= 0 or full_sb_vis[bi] <= 0:
                    continue
                blk_s = store.blocks[bi]
                if blk_s.lifecycle != "active" or blk_s.forgets:
                    continue
                if float(rel_sb[bi]) <= 0.0:
                    continue
                if FORGET_DIRECTIVE_GUARD_RE.search(blk_s.text or ""):
                    continue
                if any(
                    uid in id_to_bi and eff_sb_mask[id_to_bi[uid]] > 0
                    for uid in (*blk_s.updated_by, *blk_s.retracted_by)
                ):
                    continue
                sess_queues.setdefault(blk_s.session_id, []).append(bi)
            for s_bis in sess_queues.values():
                s_bis.sort(key=lambda b_i: (-float(rel_sb[b_i]), -float(z_scores[b_i]), b_i))
            sess_order = sorted(
                sess_queues,
                key=lambda s_id: (
                    0 if s_id not in admitted_sessions else 1,
                    -max(float(rel_sb[b_i]) for b_i in sess_queues[s_id]),
                    s_id,
                ),
            )
            if sess_order:
                used_skel = 0
                ptrs = {s_id: 0 for s_id in sess_order}
                progressed = True
                while progressed and used_skel < skeleton_max_chars:
                    progressed = False
                    for s_id in sess_order:
                        q_bis = sess_queues[s_id]
                        idx_q = ptrs[s_id]
                        while idx_q < len(q_bis):
                            cand_bi = q_bis[idx_q]
                            idx_q += 1
                            est_c = len((store.blocks[cand_bi].text or "").strip()) + 30
                            if used_skel + est_c <= skeleton_max_chars:
                                used_skel += est_c
                                admitted_sbs.add(cand_bi)
                                progressed = True
                                break
                        ptrs[s_id] = idx_q

        ordered_sbs = sorted(admitted_sbs)
        admitted_set_final = set(ordered_sbs)
        for bi in ordered_sbs:
            blk = store.blocks[bi]
            peers = [
                pid
                for pid in dict.fromkeys(blk.contradicts + blk.contradicted_by)
                if pid in id_to_bi
                and id_to_bi[pid] in admitted_set_final
                and tuple(sorted((blk.global_id, pid), key=lambda gid: id_to_bi.get(gid, 0)))
                in conflict_pairs_set
            ]
            if peers:
                conflict_notes[bi] = peers

        # raw_of_sb="hits": strong closure (hit anchors, standing, updates/updated_by chain,
        # conflict peers) gets 1:1 user-primary deref; walked after/continued_by neighbors
        # remain context_only=True (1-line SB.text only, zero neighbor raw span dump).
        for bi in ordered_sbs:
            if bi not in strong_closure_bis:
                continue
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
            asst_cap = (
                1 if _is_unadopted_open_question_sb(store, index, bi, eff_sp_mask) else 2
            )
            ranked_hits = sorted(
                (si for si in sub_cands if si in top_k_hit_set),
                key=lambda si: (-float(unified_sp[si]), si),
            )[:asst_cap]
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
        "base_seed_sb_indices": sorted(base_set),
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
        "pre_seal_data": dict(d2_result.pre_seal_data),
        "broad_multi_session": bool(d2_result.broad_multi_session),
        "active_session_count": int(d2_result.active_session_count),
        "relevant_session_count": int(d2_result.relevant_session_count),
    }


@dataclass(frozen=True)
class D3ReadoutRequest:
    """Explicit stateless request contract entering `execute_d3_readout`."""

    query: str
    preset_cfg: Mapping[str, Any]
    include_spans: bool = True
    standing_max_chars: int = 1800
    allow_tier_c_standing: bool = True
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
    broad_multi_session: bool = False
    active_session_count: int = 0
    relevant_session_count: int = 0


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


def _find_hard_forget_isolated_map(
    store: TrueSpanStore,
    index: TrueSpanIndex,
    *,
    max_ep: float | None = None,
) -> tuple[frozenset[int], frozenset[int], dict[int, frozenset[int]]]:
    """Readout-time hard-forget isolation for compile-missed immediate-predecessor turns (`0fd31e9` Tier 3).

    Inspects ALL `forgets` directives — including `"SELF"`-only / self-only `[fb.global_id]` directives
    with zero external targets. When `fb` immediately follows (`1 <= gap <= 2`) an unsealed,
    non-standing active SB `pb` in the same session whose spans show strong semantic alignment
    (`max cosine >= 0.35`) with `fb`'s spans, isolate `pb` (and its non-shared spans) from readout
    and link `pb` under `iso_by_forget[fbi]` without mutating physical storage. Respects `max_ep`.
    """
    if len(store.blocks) < 2 or len(index.v_spans_iso) != len(store.spans):
        return frozenset(), frozenset(), {}
    cmd_bis = [bi for bi, b in enumerate(store.blocks) if b.forgets]
    if not cmd_bis:
        return frozenset(), frozenset(), {}

    cache_sig = (len(store.blocks), len(store.spans), len(store.sealed_span_ids), max_ep)
    cached = getattr(store, "_hard_forget_iso_cache", None)
    if cached is not None and cached[0] == cache_sig:
        return cached[1], cached[2], cached[3]

    sp_map = index.span_id_to_idx
    use_raw_fallback = len(store.blocks) < 8 and len(index.v_spans) == len(store.spans)
    iso_bis: set[int] = set()
    iso_by_forget_mut: dict[int, set[int]] = {}
    for fbi in cmd_bis:
        fb = store.blocks[fbi]
        if max_ep is not None:
            fb_ep = parse_iso_epoch(fb.timestamp)
            if fb_ep is not None and fb_ep > max_ep + 1e-6:
                continue
        f_ms = [store.span_by_id[s].msg_idx for s in fb.spans if s in store.span_by_id]
        if not f_ms:
            continue
        f_min = min(f_ms)
        f_sidxs = [sp_map[s] for s in fb.spans if s in sp_map]
        if not f_sidxs:
            continue
        fb_toks = _tombstone_content_keys(fb.text or "")
        for sid_f in fb.spans:
            sp_f = store.span_by_id.get(sid_f)
            if sp_f is not None and sp_f.role != "assistant":
                fb_toks |= _tombstone_content_keys(sp_f.full_text)
        for pbi, pb in enumerate(store.blocks):
            if (
                pb.lifecycle != "active"
                or pb.standing
                or pb.session_id != fb.session_id
                or pb.global_id == fb.global_id
                or pb.global_id in fb.forgets
            ):
                continue
            p_spans = [store.span_by_id[s] for s in pb.spans if s in store.span_by_id]
            if not p_spans:
                continue
            if any(sp.role == "user" and sp.msg_idx >= f_min for sp in p_spans):
                continue
            p_pre_ms = [sp.msg_idx for sp in p_spans if sp.msg_idx < f_min]
            if not p_pre_ms or not (1 <= f_min - max(p_pre_ms) <= 2):
                continue
            p_sidxs = [sp_map[s] for s in pb.spans if s in sp_map]
            if not p_sidxs:
                continue
            max_sim = max(
                (float(index.v_spans_iso[fi] @ index.v_spans_iso[si]) for fi in f_sidxs for si in p_sidxs),
                default=0.0,
            )
            if use_raw_fallback:
                max_raw = max(
                    (float(index.v_spans[fi] @ index.v_spans[si]) for fi in f_sidxs for si in p_sidxs),
                    default=0.0,
                )
                max_sim = max(max_sim, max_raw)
            aligned = max_sim >= 0.35
            if not aligned and max_sim >= 0.18 and fb_toks:
                pb_toks = _tombstone_content_keys(pb.text or "")
                for sp_p in p_spans:
                    if sp_p.role != "assistant":
                        pb_toks |= _tombstone_content_keys(sp_p.full_text)
                aligned = bool(fb_toks & pb_toks)
            if aligned:
                iso_bis.add(pbi)
                iso_by_forget_mut.setdefault(fbi, set()).add(pbi)

    if not iso_bis:
        res_empty: tuple[frozenset[int], frozenset[int], dict[int, frozenset[int]]] = (
            frozenset(),
            frozenset(),
            {},
        )
        store._hard_forget_iso_cache = (cache_sig, *res_empty)
        return res_empty

    non_iso_active_sids = {
        s
        for bi, b in enumerate(store.blocks)
        if b.lifecycle == "active" and bi not in iso_bis
        for s in b.spans
    }
    iso_sidxs = {
        sp_map[s]
        for bi in iso_bis
        for s in store.blocks[bi].spans
        if s in sp_map and s not in non_iso_active_sids
    }
    iso_by_forget = {k: frozenset(v) for k, v in iso_by_forget_mut.items()}
    out_triple = (frozenset(iso_bis), frozenset(iso_sidxs), iso_by_forget)
    store._hard_forget_iso_cache = (cache_sig, *out_triple)
    return out_triple


def _find_hard_forget_isolated_masks(
    store: TrueSpanStore,
    index: TrueSpanIndex,
    *,
    max_ep: float | None = None,
) -> tuple[frozenset[int], frozenset[int]]:
    """Return `(isolated_sb_indices, isolated_span_indices)` for Tier-3 hard-forget isolation."""
    iso_bis, iso_sidxs, _ = _find_hard_forget_isolated_map(store, index, max_ep=max_ep)
    return iso_bis, iso_sidxs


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
    iso_max_ep = (
        min(replay_known_at_ep, event_window_ep)
        if (replay_known_at_ep is not None and event_window_ep is not None)
        else (replay_known_at_ep if replay_known_at_ep is not None else event_window_ep)
    )
    iso_bis, iso_sidxs = _find_hard_forget_isolated_masks(store, index, max_ep=iso_max_ep)
    if iso_bis:
        full_sb_mask = full_sb_mask.copy()
        eff_sb_mask = eff_sb_mask.copy()
        eff_full_sb_vis = eff_full_sb_vis.copy()
        if active_sb_mask is not None:
            active_sb_mask = active_sb_mask.copy()
        else:
            active_sb_mask = full_sb_mask.copy()
        if sb_full_visible_mask is not None:
            sb_full_visible_mask = sb_full_visible_mask.copy()
        else:
            sb_full_visible_mask = eff_full_sb_vis.copy()
        for pbi in iso_bis:
            full_sb_mask[pbi] = 0.0
            eff_sb_mask[pbi] = 0.0
            eff_full_sb_vis[pbi] = 0.0
            active_sb_mask[pbi] = 0.0
            sb_full_visible_mask[pbi] = 0.0
        if iso_sidxs:
            full_sp_mask = full_sp_mask.copy()
            eff_sp_mask = eff_sp_mask.copy()
            if visible_span_mask is not None:
                visible_span_mask = visible_span_mask.copy()
            else:
                visible_span_mask = np.ones(len(store.spans), dtype=np.float32)
            for psi in iso_sidxs:
                full_sp_mask[psi] = 0.0
                eff_sp_mask[psi] = 0.0
                visible_span_mask[psi] = 0.0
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
        for edge_kind, prev_gids in (
            ("updates", blk_cur.updates),
            ("retracts", blk_cur.retracts),
            ("settles", blk_cur.settles),
            ("after", blk_cur.after),
        ):
            is_strong_back = edge_kind in ("updates", "retracts", "settles")
            for prev_gid in prev_gids:
                prev_bi = index.sb_id_to_idx.get(prev_gid)
                if prev_bi is None or masks.full_sb_mask[prev_bi] <= 0 or store.blocks[prev_bi].lifecycle != "active":
                    continue
                if _sb_in_win(prev_bi):
                    proj_sbs.add(prev_bi)
                    if is_strong_back and cur_hit:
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
                    back_queue.append((prev_bi, cur_hit if is_strong_back else False))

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
    max_chars: int = 1800,
    include_raw_quotes: bool = True,
    standing_woken_set: set[int] | frozenset[int] | None = None,
    z_scores: np.ndarray | None = None,
    allow_tier_c_standing: bool = True,
) -> list[dict[str, Any]]:
    """Collect active, non-superseded `standing=True` constraints (regex-free stem-vs-raw separation).

    Priority 1 (`bi in standing_woken_set`): ranked first by `z_scores` desc, emitting BOTH
    1-line `SB.text` stem AND forget-safe user raw quote spans (`include_raw_quotes=True`).
    Priority 2 (remaining active standing blocks when `allow_tier_c_standing=True`): compact
    1-line `SB.text` stems ONLY (`spans=[]`, up to 16 stems bounded by `max_chars`), ranked by
    `z_scores` desc (tie-broken newest first). When `allow_tier_c_standing=False`, only woken
    standing blocks are emitted.
    """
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
        if any(
            (uid in id_to_bi and eff_sb_mask[id_to_bi[uid]] > 0)
            for uid in (*b.updated_by, *b.retracted_by)
        ):
            continue
        if not (b.text or "").strip():
            continue
        bound_non_asst = [
            store.span_by_id[s]
            for s in b.spans
            if s in store.span_by_id and store.span_by_id[s].role != "assistant"
        ]
        if bound_non_asst and all(
            getattr(sp, "source_kind", "user_authored") == "pasted_external"
            for sp in bound_non_asst
        ):
            continue
        eligible_bis.append(bi)

    if not eligible_bis:
        return []

    def _z_of(i: int) -> float:
        return float(z_scores[i]) if (z_scores is not None and i < len(z_scores)) else 0.0

    woken_ranked = sorted(
        [bi for bi in eligible_bis if bi in woken],
        key=lambda i: (-_z_of(i), -i),
    )
    woken_set_eff = set(woken_ranked)
    remaining_ranked: list[int] = []
    if allow_tier_c_standing:
        rem_raw = [bi for bi in eligible_bis if bi not in woken_set_eff]
        if rem_raw:
            z_vals = [_z_of(i) for i in rem_raw]
            has_z_spread = len(rem_raw) > 1 and (max(z_vals) - min(z_vals)) > 1e-5
            if has_z_spread:
                rem_raw.sort(key=lambda i: (-_z_of(i), -i))
            else:
                rem_raw.reverse()
            remaining_ranked = rem_raw[:16]

    prioritized = woken_ranked + remaining_ranked
    if not prioritized:
        return []

    _, redact_sb_text = build_partial_forget_redactors(store)
    if include_raw_quotes and woken_ranked:
        suppressed_st_sids, redact_span_text = build_forget_safe_span_accessor(
            store, build_colocated_span_redactor(store)
        )
    else:
        suppressed_st_sids, redact_span_text = frozenset(), None

    # Phase 1: pack compact 1-line SB.text stems (woken first, then remaining non-woken stems).
    packed: list[tuple[int, dict[str, Any]]] = []
    used_chars = 0
    for bi in prioritized:
        b = store.blocks[bi]
        entry_text = redact_sb_text(b, (b.text or "").strip()).strip()
        if not entry_text or _is_redacted_only_stub(entry_text):
            continue
        if used_chars > 0 and used_chars + len(entry_text) + 2 > max_chars:
            if max_chars - used_chars < 24:
                break
            continue
        used_chars += len(entry_text) + 2
        packed.append(
            (
                bi,
                {
                    "global_id": b.global_id,
                    "session_id": b.session_id,
                    "text": entry_text,
                    "timestamp": b.timestamp,
                    "facets": list(b.facets),
                    "spans": [],
                    "pinned_standing": True,
                },
            )
        )
        if used_chars >= max_chars:
            break

    # Phase 2: expand forget-safe user raw quote spans ONLY for query-woken standing blocks.
    if include_raw_quotes and redact_span_text is not None and used_chars < max_chars:
        woken_packed = [(bi, item) for bi, item in packed if bi in woken_set_eff]
        if woken_packed:
            rem_budget = max_chars - used_chars
            per_block_quote_cap = (
                rem_budget
                if len(woken_packed) == 1
                else max(160, rem_budget // min(len(woken_packed), 4))
            )
            for bi, item in woken_packed:
                if used_chars >= max_chars:
                    break
                b = store.blocks[bi]
                quote_budget_left = min(max_chars - used_chars, per_block_quote_cap)
                quote_spans: list[dict[str, Any]] = []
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
                    if (
                        not qtxt
                        or _is_redacted_only_stub(qtxt)
                        or FORGET_DIRECTIVE_GUARD_RE.search(qtxt)
                    ):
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
                            "timestamp": sp.timestamp if sp.time_given else "",
                            "time_given": bool(sp.time_given),
                            "full_text": snippet,
                        }
                    )
                    used_chars += len(snippet) + 2
                    quote_budget_left -= len(snippet) + 2
                item["spans"] = quote_spans

    return [item for _, item in packed]


def _compute_pre_seal_on_the_fly(
    store: TrueSpanStore,
    index: TrueSpanIndex,
    probes: list[str],
    precomputed_probe_vecs: Mapping[str, np.ndarray] | None,
) -> dict[str, Any]:
    """Fallback pre-seal rank/cosine computation when `collect_forget_tombstones` is called directly."""
    n_sbs = len(store.blocks)
    n_sps = len(store.spans)
    vmap: dict[str, np.ndarray] = dict(precomputed_probe_vecs) if precomputed_probe_vecs else {}
    missing = [p for p in dict.fromkeys(probes) if p not in vmap]
    if missing:
        for m_txt, m_vec in zip(missing, index.encode_fn(missing), strict=True):
            vmap[m_txt] = m_vec
    all_sb_mask = np.ones(n_sbs, dtype=np.float32)
    all_sp_mask = np.ones(n_sps, dtype=np.float32)
    user_sp_mask = np.array(
        [1.0 if sp.role != "assistant" else 0.0 for sp in store.spans], dtype=np.float32
    )
    sb_ranks: dict[int, int] = {}
    u_sp_ranks: dict[int, int] = {}
    a_sp_ranks: dict[int, int] = {}
    sb_z: np.ndarray | None = None
    sb_iso: np.ndarray | None = None
    sb_raw: np.ndarray | None = None
    u_sp_z: np.ndarray | None = None
    u_sp_iso: np.ndarray | None = None
    u_sp_raw: np.ndarray | None = None
    a_sp_z: np.ndarray | None = None
    a_sp_iso: np.ndarray | None = None
    top_act_sb_iso = top_act_sb_raw = 0.0
    top_act_u_sp_iso = top_act_u_sp_raw = top_act_a_sp_iso = 0.0
    has_sbs = len(index.v_sbs_iso) == n_sbs and n_sbs > 0
    has_sps = len(index.v_spans_iso) == n_sps and n_sps > 0

    for p_txt in probes:
        q_raw = vmap[p_txt]
        if q_raw.shape[0] == index.corpus_mean_vec.shape[1]:
            q_c = q_raw - index.corpus_mean_vec[0]
            q_iso = (q_c / (float(np.linalg.norm(q_c)) + 1e-12)).astype(np.float32)
        else:
            q_iso = q_raw
        if has_sbs:
            c_sb = (index.v_sbs_iso @ q_iso).astype(np.float32)
            r_sb = (
                (index.v_sbs @ q_raw).astype(np.float32)
                if (len(index.v_sbs) == n_sbs and q_raw.shape[0] == index.v_sbs.shape[1])
                else c_sb
            )
            b_sb = index.sat_bm_sbs.raw_score(p_txt)
            z_sb_k, _, _ = _compute_whitened_null_z_detailed(c_sb, b_sb, all_sb_mask, c_raw=r_sb)
            for rk, bi in enumerate(np.argsort(-z_sb_k)[:20]):
                bi_i = int(bi)
                if bi_i not in sb_ranks or rk < sb_ranks[bi_i]:
                    sb_ranks[bi_i] = rk
            sb_z = z_sb_k if sb_z is None else np.maximum(sb_z, z_sb_k)
            sb_iso = c_sb.copy() if sb_iso is None else np.maximum(sb_iso, c_sb)
            sb_raw = r_sb.copy() if sb_raw is None else np.maximum(sb_raw, r_sb)
            if np.any(index.active_sb_mask > 0):
                top_act_sb_iso = max(top_act_sb_iso, float(np.max(c_sb[index.active_sb_mask > 0])))
                top_act_sb_raw = max(top_act_sb_raw, float(np.max(r_sb[index.active_sb_mask > 0])))
        if has_sps:
            c_sp = (index.v_spans_iso @ q_iso).astype(np.float32)
            r_sp = (
                (index.v_spans @ q_raw).astype(np.float32)
                if (len(index.v_spans) == n_sps and q_raw.shape[0] == index.v_spans.shape[1])
                else c_sp
            )
            b_sp = index.sat_bm_spans.raw_score(p_txt)
            z_u_k, _, _ = _compute_whitened_null_z_detailed(c_sp, b_sp, user_sp_mask, c_raw=r_sp)
            z_a_k, _, _ = _compute_whitened_null_z_detailed(c_sp, b_sp, all_sp_mask, c_raw=r_sp)
            for rk, si in enumerate(np.argsort(-z_u_k)[:24]):
                si_i = int(si)
                if user_sp_mask[si_i] > 0 and (si_i not in u_sp_ranks or rk < u_sp_ranks[si_i]):
                    u_sp_ranks[si_i] = rk
            for rk, si in enumerate(np.argsort(-z_a_k)[:24]):
                si_i = int(si)
                if si_i not in a_sp_ranks or rk < a_sp_ranks[si_i]:
                    a_sp_ranks[si_i] = rk
            u_sp_z = z_u_k if u_sp_z is None else np.maximum(u_sp_z, z_u_k)
            u_sp_iso = c_sp.copy() if u_sp_iso is None else np.maximum(u_sp_iso, c_sp)
            u_sp_raw = r_sp.copy() if u_sp_raw is None else np.maximum(u_sp_raw, r_sp)
            a_sp_z = z_a_k if a_sp_z is None else np.maximum(a_sp_z, z_a_k)
            a_sp_iso = c_sp.copy() if a_sp_iso is None else np.maximum(a_sp_iso, c_sp)
            unsealed_u = (index.unsealed_span_mask > 0) & (user_sp_mask > 0)
            if np.any(unsealed_u):
                top_act_u_sp_iso = max(top_act_u_sp_iso, float(np.max(c_sp[unsealed_u])))
                top_act_u_sp_raw = max(top_act_u_sp_raw, float(np.max(r_sp[unsealed_u])))
            if np.any(index.unsealed_span_mask > 0):
                top_act_a_sp_iso = max(
                    top_act_a_sp_iso, float(np.max(c_sp[index.unsealed_span_mask > 0]))
                )

    return {
        "sb_ranks": sb_ranks,
        "u_sp_ranks": u_sp_ranks,
        "a_sp_ranks": a_sp_ranks,
        "sb_z": sb_z if sb_z is not None else np.zeros(0, dtype=np.float32),
        "sb_iso": sb_iso if sb_iso is not None else np.zeros(0, dtype=np.float32),
        "sb_raw": sb_raw if sb_raw is not None else np.zeros(0, dtype=np.float32),
        "u_sp_z": u_sp_z if u_sp_z is not None else np.zeros(0, dtype=np.float32),
        "u_sp_iso": u_sp_iso if u_sp_iso is not None else np.zeros(0, dtype=np.float32),
        "u_sp_raw": u_sp_raw if u_sp_raw is not None else np.zeros(0, dtype=np.float32),
        "a_sp_z": a_sp_z if a_sp_z is not None else np.zeros(0, dtype=np.float32),
        "a_sp_iso": a_sp_iso if a_sp_iso is not None else np.zeros(0, dtype=np.float32),
        "top_act_sb_iso": top_act_sb_iso,
        "top_act_sb_raw": top_act_sb_raw,
        "top_act_u_sp_iso": top_act_u_sp_iso,
        "top_act_u_sp_raw": top_act_u_sp_raw,
        "top_act_a_sp_iso": top_act_a_sp_iso,
    }


def _adjacent_sealed_targets(
    store: TrueSpanStore,
    id_to_bi: Mapping[str, int],
    iso_by_forget: Mapping[int, frozenset[int]],
    fbi: int,
) -> list[int]:
    """Return isolated or archived immediate-predecessor (`1 <= gap <= 2`) targets of forget block `fbi`."""
    fb = store.blocks[fbi]
    f_ms = [store.span_by_id[s].msg_idx for s in fb.spans if s in store.span_by_id]
    f_min = min(f_ms) if f_ms else -1
    adj: set[int] = set(iso_by_forget.get(fbi, ()))
    if f_min >= 0:
        for tid in fb.forgets:
            tbi = id_to_bi.get(tid)
            if tbi is None or tbi == fbi:
                continue
            tb = store.blocks[tbi]
            if tb.lifecycle != "archived" or tb.standing or tb.session_id != fb.session_id:
                continue
            t_pre_ms = [
                store.span_by_id[s].msg_idx
                for s in tb.spans
                if s in store.span_by_id and store.span_by_id[s].msg_idx < f_min
            ]
            if t_pre_ms and 1 <= f_min - max(t_pre_ms) <= 2:
                adj.add(tbi)
    return sorted(adj)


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
    pre_seal_data: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """On-demand third-person `[FORGET]` tombstones gated by `pre_seal_hits` (0 raw span leak, 0 extra encodes)."""
    if not query.strip() or max_tombstones <= 0:
        return []
    forget_bis = [bi for bi, b in enumerate(store.blocks) if b.forgets]
    if not forget_bis:
        return []

    id_to_bi = {b.global_id: idx for idx, b in enumerate(store.blocks)}
    sp_to_si = index.span_id_to_idx
    core_q, opt_probes = dewrap_query(query.strip())
    probes = [core_q] + [p.strip() for p in opt_probes if p and p.strip()]
    probe_toks_union: set[str] = set()
    for p in probes:
        probe_toks_union.update(_tombstone_content_keys(p))

    psd = (
        pre_seal_data
        if (pre_seal_data and len(pre_seal_data.get("sb_iso", ())) == len(store.blocks))
        else _compute_pre_seal_on_the_fly(store, index, probes, precomputed_probe_vecs)
    )
    sb_ranks: Mapping[int, int] = psd.get("sb_ranks") or {}
    u_sp_ranks: Mapping[int, int] = psd.get("u_sp_ranks") or {}
    sb_z: np.ndarray = psd.get("sb_z", np.zeros(0, dtype=np.float32))
    sb_iso: np.ndarray = psd.get("sb_iso", np.zeros(0, dtype=np.float32))
    sb_raw: np.ndarray = psd.get("sb_raw", np.zeros(0, dtype=np.float32))
    u_sp_z: np.ndarray = psd.get("u_sp_z", np.zeros(0, dtype=np.float32))
    u_sp_iso: np.ndarray = psd.get("u_sp_iso", np.zeros(0, dtype=np.float32))
    u_sp_raw: np.ndarray = psd.get("u_sp_raw", np.zeros(0, dtype=np.float32))
    top_act_sb_iso = float(psd.get("top_act_sb_iso", 0.0))
    top_act_sb_raw = float(psd.get("top_act_sb_raw", 0.0))
    top_act_u_sp_iso = float(psd.get("top_act_u_sp_iso", 0.0))
    top_act_u_sp_raw = float(psd.get("top_act_u_sp_raw", 0.0))

    has_sb_scores = len(sb_iso) == len(store.blocks)
    has_sp_scores = len(u_sp_iso) == len(store.spans)
    mature_store = len(store.blocks) >= 24
    _, _, iso_by_forget = _find_hard_forget_isolated_map(store, index, max_ep=as_of_ep)

    scored: list[tuple[tuple[int, float, float, int], float, int, Any]] = []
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
            for pbi in iso_by_forget.get(bi, ()):
                cand_sids.extend(store.blocks[pbi].spans)
            if cand_sids and not any(
                match_scope((scope_index.get(sid) or {}).get("sc", ""), (req_scope,))
                for sid in cand_sids
            ):
                continue

        fb_keys = _tombstone_content_keys(b.text or "")
        for sid_f in b.spans:
            sp_f = store.span_by_id.get(sid_f)
            if sp_f is not None and sp_f.role != "assistant":
                fb_keys |= _tombstone_content_keys(sp_f.full_text)
        is_anaphoric = len(fb_keys) == 0
        ov_fb = len(probe_toks_union & fb_keys)
        adj_bis = _adjacent_sealed_targets(store, id_to_bi, iso_by_forget, bi)

        if mature_store and has_sb_scores:
            # Single native pre-seal competition rule:
            # Concrete forget directives evaluate ONLY the forget directive block itself (so
            # unrelated sibling wording in an archived parent turn never pollutes non-forget
            # queries); anaphoric directives ("forget what I just said") inherit their immediate
            # sealed targets' vectors AND content keys.
            check_bis = [bi, *adj_bis] if is_anaphoric else [bi]
            eff_keys = set(fb_keys)
            if is_anaphoric:
                for mbi in adj_bis:
                    eff_keys |= _tombstone_content_keys(store.blocks[mbi].text or "")
                    for s_m in store.blocks[mbi].spans:
                        sp_m = store.span_by_id.get(s_m)
                        if sp_m is not None and sp_m.role != "assistant":
                            eff_keys |= _tombstone_content_keys(sp_m.full_text)
            ov_eff = len(probe_toks_union & eff_keys) if is_anaphoric else ov_fb
            u_chk = [
                sp_to_si[s]
                for mbi in check_bis
                for s in store.blocks[mbi].spans
                if s in sp_to_si and store.spans[sp_to_si[s]].role != "assistant"
            ]
            rk_sb = min((sb_ranks.get(mbi, 99) for mbi in check_bis), default=99)
            rk_u = min((u_sp_ranks.get(si, 99) for si in u_chk), default=99)
            iso_sb = max((float(sb_iso[mbi]) for mbi in check_bis), default=0.0)
            raw_sb = max((float(sb_raw[mbi]) for mbi in check_bis), default=0.0)
            iso_u = (
                max((float(u_sp_iso[si]) for si in u_chk), default=0.0)
                if (has_sp_scores and u_chk)
                else 0.0
            )
            raw_u = (
                max((float(u_sp_raw[si]) for si in u_chk), default=0.0)
                if (has_sp_scores and u_chk)
                else 0.0
            )
            z_sb = max((float(sb_z[mbi]) for mbi in check_bis), default=-99.0)
            z_u = (
                max((float(u_sp_z[si]) for si in u_chk), default=-99.0)
                if (has_sp_scores and u_chk)
                else -99.0
            )
            rel_sb = (
                (iso_sb / top_act_sb_iso)
                if top_act_sb_iso > 0.05
                else (1.0 if iso_sb >= 0.25 else 0.0)
            )
            rel_u = (
                (iso_u / top_act_u_sp_iso)
                if top_act_u_sp_iso > 0.05
                else (1.0 if iso_u >= 0.25 else 0.0)
            )
            sb_ok = (
                iso_sb >= 0.20
                and raw_sb >= 0.20
                and z_sb >= 2.8
                and ((rk_sb <= 2 and rel_sb >= 0.80) or rel_sb >= 1.00)
            )
            u_ok = (
                bool(u_chk)
                and iso_u >= 0.20
                and raw_u >= 0.20
                and z_u >= 2.8
                and ((rk_u <= 4 and rel_u >= 0.80) or rel_u >= 1.00)
            )
            r_fb = max(rel_sb if sb_ok else 0.0, rel_u if u_ok else 0.0)
            fb_hit = (sb_ok or u_ok) and (not eff_keys or ov_eff >= 1 or r_fb >= 1.30)

            # Paraphrased sealed-target fallback (concrete forgets only; anaphoric forgets
            # already evaluated `adj_bis` in `check_bis`): admit only when the sealed immediate
            # target dominates pre-seal AND either the forget directive has matching signal or
            # the sealed target crushes all active blocks in raw cosine (`adj_rrel >= 1.34`).
            adj_hit = False
            adj_rel = 0.0
            adj_z = -99.0
            if not fb_hit and adj_bis and not is_anaphoric:
                u_adj = [
                    sp_to_si[s]
                    for mbi in adj_bis
                    for s in store.blocks[mbi].spans
                    if s in sp_to_si and store.spans[sp_to_si[s]].role != "assistant"
                ]
                ark_sb = min((sb_ranks.get(mbi, 99) for mbi in adj_bis), default=99)
                ark_u = min((u_sp_ranks.get(si, 99) for si in u_adj), default=99)
                adj_rel = max(
                    (max((float(sb_iso[mbi]) for mbi in adj_bis), default=0.0) / top_act_sb_iso)
                    if top_act_sb_iso > 0.05
                    else 0.0,
                    (max((float(u_sp_iso[si]) for si in u_adj), default=0.0) / top_act_u_sp_iso)
                    if (has_sp_scores and u_adj and top_act_u_sp_iso > 0.05)
                    else 0.0,
                )
                adj_rrel = max(
                    (max((float(sb_raw[mbi]) for mbi in adj_bis), default=0.0) / top_act_sb_raw)
                    if top_act_sb_raw > 0.05
                    else 0.0,
                    (max((float(u_sp_raw[si]) for si in u_adj), default=0.0) / top_act_u_sp_raw)
                    if (has_sp_scores and u_adj and top_act_u_sp_raw > 0.05)
                    else 0.0,
                )
                adj_z = max(
                    max((float(sb_z[mbi]) for mbi in adj_bis), default=-99.0),
                    max((float(u_sp_z[si]) for si in u_adj), default=-99.0)
                    if (has_sp_scores and u_adj)
                    else -99.0,
                )
                adj_hit = ark_sb <= 1 and ark_u <= 1 and adj_z >= 5.0 and (
                    (ov_fb >= 1 and max(z_sb, z_u) >= 2.5 and max(rel_sb, rel_u) >= 0.80 and adj_rel >= 1.20)
                    or (ark_sb == 0 and ark_u == 0 and adj_rrel >= 1.34 and adj_z >= 6.0)
                )

            admit = fb_hit or adj_hit
            direct_hit = int(fb_hit)
            r_score = r_fb if fb_hit else adj_rel
            z_best = max(z_sb if sb_ok else -99.0, z_u if u_ok else -99.0, adj_z if adj_hit else -99.0)
            best_rk = min(rk_sb, rk_u) if fb_hit else min(ark_sb, ark_u) if adj_hit else 99
        else:
            check_bis = [bi, *adj_bis]
            for tid in b.forgets:
                tbi = id_to_bi.get(tid)
                if (
                    tbi is not None
                    and tbi not in check_bis
                    and store.blocks[tbi].lifecycle == "archived"
                    and not store.blocks[tbi].standing
                ):
                    check_bis.append(tbi)
            cand_keys = set(fb_keys)
            for mbi in check_bis[1:]:
                cand_keys |= _tombstone_content_keys(store.blocks[mbi].text or "")
            ov_all = len(probe_toks_union & cand_keys)
            u_all = [
                sp_to_si[s]
                for mbi in check_bis
                for s in store.blocks[mbi].spans
                if s in sp_to_si and store.spans[sp_to_si[s]].role != "assistant"
            ]
            rk_sb = min((sb_ranks.get(mbi, 99) for mbi in check_bis), default=99)
            rk_u = min((u_sp_ranks.get(si, 99) for si in u_all), default=99)
            b_sb_raw = max((float(sb_raw[mbi]) for mbi in check_bis), default=0.0) if has_sb_scores else 0.0
            b_u_raw = max((float(u_sp_raw[si]) for si in u_all), default=0.0) if (has_sp_scores and u_all) else 0.0
            r_raw = max(b_sb_raw, b_u_raw)
            top_raw = max(top_act_sb_raw, top_act_u_sp_raw)
            direct_hit = int(rk_sb <= 2 or rk_u <= 4)
            rel_raw = (r_raw / top_raw) if top_raw > 0.05 else (1.0 if r_raw >= 0.20 else 0.0)
            if top_raw > 0.05:
                admit = (
                    r_raw >= 0.22
                    and ((direct_hit and r_raw >= 0.80 * top_raw) or r_raw >= 0.96 * top_raw)
                    and (is_anaphoric or ov_all >= 1 or r_raw >= 0.96 * top_raw)
                )
            else:
                admit = bool((direct_hit and (r_raw >= 0.20 or ov_all >= 1)) or ov_all >= 2)
            r_score = rel_raw if top_raw > 0.05 else r_raw
            z_best = r_raw + 0.1 * ov_all
            best_rk = min(rk_sb, rk_u)

        if admit:
            scored.append(((direct_hit, r_score, z_best, -best_rk), r_score, bi, b))

    scored.sort(key=lambda item: item[0], reverse=True)
    out: list[dict[str, Any]] = []
    for _key, _r_m, _bi, b in scored[:max_tombstones]:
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
    pre_seal_data: Mapping[str, Any] | None = None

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
        base_seed_set: set[int] = set()
        attached_asst_by_sb: dict[int, list[int]] = {}
        fallback_argmax_used = False
        broad_multi_session = False
        active_session_count = 0
        relevant_session_count = 0
    else:
        cfg = request.preset_cfg
        if precomputed_d2 is not None:
            res = expand_and_deref_d3(
                store, index, precomputed_d2,
                raw_fallback_z=cfg.get("raw_fallback_z"),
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
                raw_fallback_z=cfg.get("raw_fallback_z"),
                stage_d_siblings=stage_d_siblings, stage_d_z=cfg.get("stage_d_z"),
                enable_hot_tail=True,
            )
        query_vecs = res.get("query_vecs")
        pre_seal_data = res.get("pre_seal_data") or None
        z_scores = res.get("z_scores", np.zeros(0, dtype=np.float32))
        conflict_notes = dict(res.get("conflict_notes", {}))
        conflict_pairs_raw = list(res.get("conflict_pairs", ()))
        raw_fb_set = set(res.get("raw_fallback_span_indices", ()))
        hot_tail_set = set(res.get("hot_tail_span_indices", ()))
        standing_woken_set = set(res.get("standing_woken_sb_indices", ()))
        base_seed_set = (
            set(res["base_seed_sb_indices"])
            if "base_seed_sb_indices" in res
            else (set(precomputed_d2.base_seed_bis) if precomputed_d2 is not None else set())
        )
        fallback_argmax_used = bool(res.get("fallback_argmax_used", False))
        broad_multi_session = bool(res.get("broad_multi_session", False))
        active_session_count = int(res.get("active_session_count", 0))
        relevant_session_count = int(res.get("relevant_session_count", 0))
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
            pre_seal_data=pre_seal_data,
        )
        if request.query.strip()
        else []
    )

    def _visible_assets(sid: str) -> list[dict[str, Any]]:
        si_chk = index.span_id_to_idx.get(sid)
        if sid in store.sealed_span_ids or si_chk is None or si_chk >= len(masks.eff_sp_mask) or masks.eff_sp_mask[si_chk] <= 0:
            return []
        return [a.to_dict(abstract_only=False) for a in store.span_assets.get(sid, ()) if not a.is_sealed]

    _, redact_sb_text = build_partial_forget_redactors(store)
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
        nbs = (
            set(b.updates)
            | set(b.updated_by)
            | set(b.retracts)
            | set(b.retracted_by)
            | set(b.settles)
            | set(b.settled_by)
            | set(b.after)
            | set(b.continued_by)
            | set(cf_peers)
        )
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
            "text": format_bitemporal_text(redact_sb_text(b, b.text), b.timestamp, b.occurred_at_hint),
            "timestamp": b.timestamp, "occurred_at_hint": b.occurred_at_hint,
            "facets": list(b.facets), "spans": sum_span_ids,
            "direct_seed": bi in base_seed_set,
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
                "timestamp": sp.timestamp if sp.time_given else "",
                "time_given": bool(sp.time_given),
                "kind": sp.kind, "source_kind": sp.source_kind,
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
        broad_multi_session=broad_multi_session,
        active_session_count=active_session_count,
        relevant_session_count=relevant_session_count,
    )


__all__ = [
    "D3ReadoutBundle", "D3ReadoutRequest", "D3VisibilityMasks",
    "_is_substantive_standing_query", "_tombstone_content_keys",
    "build_forget_safe_span_accessor", "build_readout_visibility_masks",
    "collect_forget_tombstones", "collect_standing_blocks",
    "effective_memory_happened", "execute_d3_readout", "execute_time_window_readout",
    "expand_and_deref_d3", "is_expired_open_block", "parse_iso_epoch",
    "project_event_window_readout", "resolve_store_reference_epoch",
    "should_abstain_locally",
]
