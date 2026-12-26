"""
Two Explicitly Separated Production Capabilities Over `TrueSpanStore` & `TrueSpanReadout` (v4.1.1 Unified Cold + Hot Architecture):
1. `FastLibraryBuilder`:
   - `build_skip_read_digest`, `build_skip_read_plan_prompt`, `parse_skip_read_plan`: O(1) skip-read planning for thread profiles & canonical recurring `facets`.
   - `partition_parallel_shards`, `merge_parallel_shards`, `build_gate2_catalog_prompt`, `apply_gate2_adjudications`, and `run_coldstart_pipeline`: Full end-to-end 3-stage parallel cold-start builder.
2. `DynamicSessionRuntime` (v4.1.1 Hot-Start Streaming + `12`-Span Frontier Rollover + O(Delta) Incremental Sync + Bitemporal Sleep Consolidation):
   - Per-session concurrent isolation + automatic `OPEN_FRONTIER` rollover when `len(N_open.spans) >= max_open_frontier_spans` (`12`) + cumulative `<= 16` guard.
   - O(Delta) `TrueSpanReadout.sync_incremental()` hot append (zero redundant re-encoding of historical spans/SBs).
   - Off-diagonal bitemporal `occurred_at_hint -> BitemporalBlock.occurred_start/end` wiring inside zero-LLM `consolidate_sleep()`.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np

from .contract import (
    FORGET_DIRECTIVE_GUARD_RE,
    CompiledSB,
    ContractViolation,
    build_repair_prompt,
    build_window_prompt,
    extract_noop_span_ids,
    parse_and_lock_window,
    resolve_compile_profile,
)
from .engine import (
    SimpleBM25,
    TrueSpanReadout,
    TrueSpanStore,
    compute_whitened_null_z,
    hybrid_norm_score,
    tokenize_mixed,
)
from .segmenter import Span, chunk_exchange_windows, presegment_messages


def _normalize_iso_timestamp(ts: str | None, fallback: str = "2026-01-01T00:00:00Z") -> str:
    s = (ts or "").strip()
    if not s:
        return fallback
    if re.match(r"^\d{4}-\d{2}-\d{2}$", s):
        return f"{s}T00:00:00Z"
    if "T" in s or " " in s:
        s_clean = s.replace(" ", "T")
        if not (s_clean.endswith("Z") or re.search(r"[+-]\d{2}:\d{2}$", s_clean)):
            s_clean += "Z"
        return s_clean
    return fallback


def local_ngram_encode(texts: Sequence[str], dim: int = 512) -> np.ndarray:
    """Zero-network deterministic signed-hash encoder over code identifiers and CJK n-grams."""
    if not texts:
        return np.zeros((0, dim), dtype=np.float32)
    mat = np.zeros((len(texts), dim), dtype=np.float32)
    for row, text in enumerate(texts):
        s = (text or "").lower()
        feats = tokenize_mixed(s)
        clean = "".join(ch for ch in s if not ch.isspace())
        feats.extend(clean[i : i + 3] for i in range(max(len(clean) - 2, 0)))
        if not feats:
            mat[row, 0] = 1.0
            continue
        for feat in feats:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            h = int.from_bytes(digest, "little")
            idx = h % dim
            sign = 1.0 if ((h >> 31) & 1) == 0 else -1.0
            weight = (
                1.6 if (len(feat) >= 3 and any(c.isascii() and c.isalpha() for c in feat)) else 1.0
            )
            mat[row, idx] += sign * weight
        norm = float(np.linalg.norm(mat[row]))
        if norm > 1e-8:
            mat[row] /= norm
    return mat


class FastLibraryBuilder:
    """Capability 1: 快速建库能力 (Bulk Cold-Start Skip-Read Planning, Thread-Clean Sharding, Seam-Aware Merge & Gate-2 Orchestrator)."""

    @staticmethod
    def build_skip_read_digest(
        messages: Sequence[dict[str, Any]],
        *,
        step_user_turns: int = 15,
        max_samples_per_session: int = 5,
    ) -> list[dict[str, Any]]:
        """
        Build a compact O(1) skip-read session digest (~1-2% of corpus tokens) for Cold-Start Planning:
        - Never merges concurrent wall-clock sessions blindly.
        - Step-samples every `step_user_turns`-th user message to expose mid-session topic/profile switches.
        - Extracts high-specificity session entities (`2 <= session_df <= 25%`) for thread routing & canonical facet discovery.
        """
        all_spans = presegment_messages(messages, start_msg_idx=1)
        by_sess: dict[str, list[Span]] = defaultdict(list)
        for sp in all_spans:
            by_sess[sp.session_id].append(sp)

        n_sess = max(1, len(by_sess))
        doc_df: Counter[str] = Counter()
        for sps in by_sess.values():
            joined = " ".join(x.full_text for x in sps)
            for t in set(tokenize_mixed(joined)):
                if len(t) >= 2:
                    doc_df[t] += 1

        max_df = max(2, int(0.30 * n_sess)) if n_sess >= 8 else n_sess + 1
        min_df = 2 if n_sess >= 6 else 1

        cards: list[dict[str, Any]] = []
        for sid, sps in sorted(by_sess.items(), key=lambda kv: (kv[1][0].timestamp or "", kv[0])):
            u_sps = [x for x in sps if x.role == "user" and len(x.full_text.strip()) >= 6]
            if u_sps:
                idxs = sorted(
                    set(
                        [0, min(1, len(u_sps) - 1)]
                        + list(range(step_user_turns, len(u_sps), max(1, step_user_turns)))
                        + [len(u_sps) - 1]
                    )
                )
                samples = [
                    u_sps[i].full_text.strip().replace("\n", " ")[:80]
                    for i in idxs[:max_samples_per_session]
                ]
            else:
                samples = [sps[0].full_text.strip().replace("\n", " ")[:80]] if sps else []

            tf = Counter(
                t
                for x in sps
                for t in tokenize_mixed(x.full_text)
                if len(t) >= 3
                and min_df <= doc_df[t] <= max_df
                and any(c.isalpha() or ("\u4e00" <= c <= "\u9fff") for c in t)
            )
            cards.append(
                {
                    "session_id": sid,
                    "start_timestamp": sps[0].timestamp if sps else "",
                    "span_count": len(sps),
                    "top_entities": [w for w, _ in tf.most_common(6)],
                    "skim_samples": samples,
                }
            )
        return cards

    @staticmethod
    def build_skip_read_plan_prompt(
        digest_cards: Sequence[dict[str, Any]], *, default_profile: str = "work"
    ) -> str:
        """Build single-call global skip-read planning prompt over `digest_cards` (~1-2% of raw corpus tokens)."""
        cards_json = json.dumps(list(digest_cards), ensure_ascii=False, indent=2)
        return (
            "You are the TrueSpan v4.1 Cold-Start Skip-Read Architect.\n"
            "Given the session skip-read digest below, output a single JSON object with keys:\n"
            '- `"canonical_facets"`: 4 to 16 concise recurring episode/subsystem slot names (`<= 16` chars each, zero vague meta-tags).\n'
            '- `"facet_aliases"`: dict mapping synonym/variant labels to an exact `"canonical_facets"` slot.\n'
            f'- `"session_profiles"`: dict mapping `session_id` to `"work"` or `"companion"` (default `"{default_profile}"`).\n'
            '- `"topic_switch_sessions"`: list of `session_id`s exhibiting mid-session topic shifts.\n\n'
            f"## SESSION_SKIP_READ_DIGEST:\n{cards_json}\n"
        )

    @staticmethod
    def parse_skip_read_plan(
        raw_plan_output: str | None,
        digest_cards: Sequence[dict[str, Any]],
        *,
        default_profile: str = "work",
    ) -> dict[str, Any]:
        """Parse planner LLM output or deterministically synthesize a valid plan when `raw_plan_output` is None."""
        all_sids = [str(c["session_id"]) for c in digest_cards]
        if raw_plan_output and raw_plan_output.strip():
            s = raw_plan_output.strip()
            lo, hi = s.find("{"), s.rfind("}")
            if lo != -1 and hi > lo:
                try:
                    obj = json.loads(s[lo : hi + 1])
                    if isinstance(obj, dict):
                        c_facets = [
                            str(x).strip()
                            for x in (obj.get("canonical_facets") or [])
                            if str(x).strip() and len(str(x).strip()) <= 32
                        ]
                        aliases = {
                            str(k).strip(): str(v).strip()
                            for k, v in (obj.get("facet_aliases") or {}).items()
                            if str(k).strip() and str(v).strip()
                        }
                        s_profs = {
                            sid: resolve_compile_profile(
                                str((obj.get("session_profiles") or {}).get(sid) or default_profile)
                            )
                            for sid in all_sids
                        }
                        t_sw = [
                            str(x)
                            for x in (obj.get("topic_switch_sessions") or [])
                            if str(x) in s_profs
                        ]
                        return {
                            "canonical_facets": list(dict.fromkeys(c_facets)),
                            "facet_aliases": aliases,
                            "session_profiles": s_profs,
                            "topic_switch_sessions": t_sw,
                        }
                except json.JSONDecodeError:
                    pass

        # Deterministic zero-LLM fallback over `digest_cards`
        ent_df: Counter[str] = Counter()
        for c in digest_cards:
            for e in set(c.get("top_entities") or ()):
                if len(str(e).strip()) >= 2:
                    ent_df[str(e).strip()] += 1
        min_freq = 2 if len(digest_cards) >= 4 else 1
        auto_facets = [w for w, cnt in ent_df.most_common(12) if cnt >= min_freq]
        work_kw = re.compile(
            r"(?:sqlite|api|bug|git|python|cron|port|quant|回测|重构|代码|接口|目录|论文|手稿)",
            re.IGNORECASE,
        )
        s_profs = {}
        for c in digest_cards:
            sid = str(c["session_id"])
            joined = (
                " ".join(c.get("skim_samples") or []) + " " + " ".join(c.get("top_entities") or [])
            )
            s_profs[sid] = (
                "work" if (default_profile == "work" or work_kw.search(joined)) else "companion"
            )
        return {
            "canonical_facets": auto_facets,
            "facet_aliases": {},
            "session_profiles": s_profs,
            "topic_switch_sessions": [],
        }

    @staticmethod
    def partition_parallel_shards(
        messages: Sequence[dict[str, Any]],
        *,
        target_shard_chars: int = 120000,
        isolate_sessions: bool = False,
        doc_mode: str | None = None,
    ) -> list[list[Span]]:
        """
        Partition messages into turn-aligned compilation windows.
        When `isolate_sessions=True`, concurrent unrelated sessions are NEVER mixed into the same window purely by wall-clock proximity.
        """
        all_spans = presegment_messages(messages, start_msg_idx=1, doc_mode=doc_mode)
        if not isolate_sessions:
            return chunk_exchange_windows(all_spans, max_window_chars=target_shard_chars)
        by_sess: dict[str, list[Span]] = defaultdict(list)
        order: list[str] = []
        for sp in all_spans:
            if sp.session_id not in by_sess:
                order.append(sp.session_id)
            by_sess[sp.session_id].append(sp)
        shards: list[list[Span]] = []
        for sid in order:
            shards.extend(chunk_exchange_windows(by_sess[sid], max_window_chars=target_shard_chars))
        return shards

    @staticmethod
    def merge_parallel_shards(
        shards_with_blocks: Sequence[tuple[Any, ...]],
        encode_fn: Callable[[list[str]], np.ndarray],
        *,
        auto_wire_threshold: float | None = None,
        candidate_threshold: float = 0.36,
        top_k_candidates: int = 6,
        include_same_session_seams: bool = True,
    ) -> tuple[TrueSpanStore, list[dict[str, Any]]]:
        """
        Merge independently compiled parallel shards in causal order and wake up BOTH:
        - Cross-shard semantic/lexical link candidates, AND
        - Same-session chopped window seam pairs (tail 3 SBs of window k <-> head 3 SBs of window k+1 in the same session).
        """
        store = TrueSpanStore()
        shard_ranges: list[tuple[int, int]] = []
        for entry in shards_with_blocks:
            w_spans, c_sbs = entry[0], entry[1]
            noop_sids = entry[2] if len(entry) >= 3 else ()
            prof = str(entry[3]) if len(entry) >= 4 else "companion"
            start_idx = len(store.blocks)
            store.ingest_window(w_spans, c_sbs, noop_span_ids=noop_sids, compile_profile=prof)
            end_idx = len(store.blocks)
            shard_ranges.append((start_idx, end_idx))

        if not store.blocks:
            return store, []
        has_forget_cmds = any(b.forgets for b in store.blocks)
        if len(shard_ranges) <= 1 and not has_forget_cmds:
            return store, []

        sb_texts = [b.text for b in store.blocks]
        vecs = encode_fn(sb_texts)
        bm = SimpleBM25(sb_texts)
        candidate_pairs: list[dict[str, Any]] = []

        seam_prev_for_bi: dict[int, list[int]] = defaultdict(list)
        if include_same_session_seams:
            sess_shard_bis: dict[str, list[list[int]]] = defaultdict(list)
            for lo, hi in shard_ranges:
                by_s: dict[str, list[int]] = defaultdict(list)
                for bi in range(lo, hi):
                    if store.blocks[bi].lifecycle == "active":
                        by_s[store.blocks[bi].session_id].append(bi)
                for sid, bis in by_s.items():
                    sess_shard_bis[sid].append(bis)
            for _sid, win_lists in sess_shard_bis.items():
                for w_i in range(len(win_lists) - 1):
                    tails = win_lists[w_i][-3:]
                    heads = win_lists[w_i + 1][:3]
                    for h_bi in heads:
                        seam_prev_for_bi[h_bi].extend(tails)

        for s_idx in range(len(shard_ranges)):
            lo, hi = shard_ranges[s_idx]
            for bi in range(lo, hi):
                blk = store.blocks[bi]
                is_forget_cmd = bool(blk.forgets)
                if s_idx == 0 and not is_forget_cmd:
                    continue
                search_end = bi if is_forget_cmd else lo
                if search_end <= 0:
                    continue
                d_sim = vecs[:search_end] @ vecs[bi]
                b_sim = bm.score(blk.text)[:search_end]
                rel = hybrid_norm_score(d_sim, b_sim)
                for prev_i in range(search_end):
                    if store.blocks[prev_i].lifecycle != "active":
                        rel[prev_i] = 0.0
                eff_top_k = max(top_k_candidates, 6) if is_forget_cmd else top_k_candidates
                eff_thr = min(candidate_threshold, 0.25) if is_forget_cmd else candidate_threshold
                top_idxs = list(np.argsort(-rel)[:eff_top_k])
                hits_by_id: dict[str, dict[str, Any]] = {}
                for pi in top_idxs:
                    sc = float(rel[int(pi)])
                    if sc >= eff_thr:
                        prev_blk = store.blocks[int(pi)]
                        hits_by_id[prev_blk.global_id] = {
                            "earlier_id": prev_blk.global_id,
                            "score": round(sc, 3),
                            "kind": "forget_wakeup" if is_forget_cmd else "semantic_wakeup",
                            "text": prev_blk.text,
                        }
                        if (
                            auto_wire_threshold is not None
                            and blk.lifecycle == "active"
                            and sc >= auto_wire_threshold
                            and prev_blk.global_id not in blk.after
                        ):
                            blk.after.append(prev_blk.global_id)
                            prev_blk.continued_by.append(blk.global_id)

                if is_forget_cmd:
                    local_added = 0
                    for prev_i in range(bi - 1, -1, -1):
                        p_blk = store.blocks[prev_i]
                        if p_blk.lifecycle != "active" or p_blk.session_id != blk.session_id:
                            continue
                        if p_blk.global_id not in hits_by_id:
                            hits_by_id[p_blk.global_id] = {
                                "earlier_id": p_blk.global_id,
                                "score": round(float(rel[prev_i]), 3),
                                "kind": "forget_local_prev",
                                "text": p_blk.text,
                            }
                        local_added += 1
                        if local_added >= 3:
                            break

                for seam_pi in seam_prev_for_bi.get(bi, ()):
                    if seam_pi < lo and store.blocks[seam_pi].lifecycle == "active":
                        p_blk = store.blocks[seam_pi]
                        if p_blk.global_id not in hits_by_id:
                            hits_by_id[p_blk.global_id] = {
                                "earlier_id": p_blk.global_id,
                                "score": round(float(rel[seam_pi]), 3),
                                "kind": "same_session_seam",
                                "text": p_blk.text,
                            }

                if hits_by_id:
                    candidate_pairs.append(
                        {
                            "later_id": blk.global_id,
                            "later_session": blk.session_id,
                            "later_lifecycle": blk.lifecycle,
                            "later_text": blk.text,
                            "candidates": list(hits_by_id.values()),
                        }
                    )
        return store, candidate_pairs

    @staticmethod
    def build_gate2_catalog_prompt(
        store: TrueSpanStore, candidate_pairs: Sequence[dict[str, Any]]
    ) -> str:
        """Build deduplicated `[SB_CATALOG]` Gate-2 cross-shard/seam adjudication prompt."""
        involved_ids: list[str] = []
        seen: set[str] = set()
        pair_rows: list[str] = []
        for item in candidate_pairs:
            lid = str(item["later_id"])
            if lid not in seen and lid in store.block_by_id:
                seen.add(lid)
                involved_ids.append(lid)
            for c in item.get("candidates") or ():
                eid = str(c["earlier_id"])
                if eid not in seen and eid in store.block_by_id:
                    seen.add(eid)
                    involved_ids.append(eid)
                pair_rows.append(
                    f"- ({lid} -> {eid}) | kind={c.get('kind', 'wakeup')} | score={c.get('score', 0.0)}"
                )

        catalog_lines = []
        for gid in sorted(involved_ids, key=lambda g: int(g[1:])):
            b = store.block_by_id[gid]
            f_tag = " [FORGET_CMD]" if b.forgets else ""
            catalog_lines.append(f"{gid} [{b.session_id} | {b.timestamp}]{f_tag}: {b.text}")

        return (
            "You are the TrueSpan Gate-2 Cross-Window Link Adjudicator.\n"
            "Classify each candidate `(later_id -> earlier_id)` into one of:\n"
            '- `"forgets"`: `later_id` (often tagged `[FORGET_CMD]`) is an explicit forget/delete/retract instruction ordering that the fact in `earlier_id` be forgotten or deleted from memory. Include BOTH direct statements and follow-up/recommendation blocks that rely on or reveal that forgotten fact (multiple earlier blocks may need `"forgets"`).\n'
            '- `"updates"`: `later_id` supersedes, rolls back, or replaces the state/rule/diagnosis of `earlier_id`.\n'
            '- `"after"`: `later_id` causally continues or builds upon `earlier_id` without superseding it.\n'
            '- `"contradicts"`: `later_id` factually conflicts with `earlier_id` while both remain unresolved.\n'
            '- `"none"`: unrelated or merely topical co-occurrence.\n'
            'Emit a JSON array of non-`"none"` edges: `[{"later_id": "N5", "earlier_id": "N1", "edge": "updates"}]`.\n\n'
            "[SB_CATALOG]\n"
            + "\n".join(catalog_lines)
            + "\n\n[CANDIDATE_PAIRS]\n"
            + "\n".join(pair_rows)
            + "\n"
        )

    @staticmethod
    def apply_gate2_adjudications(store: TrueSpanStore, raw_gate2_output: str) -> dict[str, int]:
        """Apply Gate-2 JSON edge decisions (`forgets`, `updates`, `after`, `contradicts`) onto `store` idempotently."""
        stats = {"updates": 0, "after": 0, "contradicts": 0, "forgets": 0}
        s = (raw_gate2_output or "").strip()
        lo, hi = s.find("["), s.rfind("]")
        if lo == -1 or hi <= lo:
            return stats
        try:
            items = json.loads(s[lo : hi + 1])
        except json.JSONDecodeError:
            return stats
        if not isinstance(items, list):
            return stats

        id_ord = {b.global_id: idx for idx, b in enumerate(store.blocks)}
        for row in items:
            if not isinstance(row, dict):
                continue
            lid = str(row.get("later_id") or "").strip().upper()
            eid = str(row.get("earlier_id") or "").strip().upper()
            edge = str(row.get("edge") or row.get("relation") or "").strip().lower()
            if lid not in id_ord or eid not in id_ord or id_ord[lid] <= id_ord[eid]:
                continue
            b_lat = store.block_by_id[lid]
            b_ear = store.block_by_id[eid]
            if edge == "forgets":
                # Allow self-archived cross-shard forget commands (`b_lat.forgets` non-empty) to seal active targets
                if b_ear.lifecycle != "active":
                    continue
                if b_lat.lifecycle != "active" and not b_lat.forgets:
                    continue
                if eid not in b_lat.forgets:
                    b_lat.forgets.append(eid)
                b_ear.lifecycle = "archived"
                b_lat.lifecycle = "archived"
                stats["forgets"] += 1
                continue
            if b_lat.lifecycle != "active" or b_ear.lifecycle != "active":
                continue
            if edge == "updates":
                if eid not in b_lat.updates and eid not in b_lat.contradicts:
                    b_lat.updates.append(eid)
                    if lid not in b_ear.updated_by:
                        b_ear.updated_by.append(lid)
                    stats["updates"] += 1
            elif edge == "after":
                if eid not in b_lat.after and eid not in b_lat.updates:
                    b_lat.after.append(eid)
                    if lid not in b_ear.continued_by:
                        b_ear.continued_by.append(lid)
                    stats["after"] += 1
            elif edge == "contradicts":
                if store.wire_contradiction(lid, eid):
                    stats["contradicts"] += 1
        if stats["forgets"] > 0:
            store._recompute_sealed_spans()
        return stats

    @classmethod
    def run_coldstart_pipeline(
        cls,
        messages: Sequence[dict[str, Any]],
        *,
        compile_llm_fn: Callable[[str], str],
        encode_fn: Callable[[list[str]], np.ndarray],
        plan_llm_fn: Callable[[str], str] | None = None,
        gate2_llm_fn: Callable[[str], str] | None = None,
        compile_batch_fn: Callable[[Sequence[str]], list[str]] | None = None,
        default_profile: str = "work",
        target_shard_chars: int = 120000,
        isolate_sessions: bool = True,
        doc_mode: str | None = None,
        max_compile_retries: int = 2,
        max_workers: int = 1,
    ) -> dict[str, Any]:
        """
        End-to-End 3-Stage Cold-Start Bulk Library Construction Orchestrator:
        Stage 1: Global O(1) Skip-Read Digest & Canonical Facet / Profile Plan (`plan_llm_fn` or zero-LLM fallback).
        Stage 2: Session-Isolated Turn-Aligned Parallel Window Compilation (`atomic_truespan=True` + repair loop + orphan closure).
        Stage 3: Causal Merge + Same-Session Seam & Cross-Shard Wakeup + Optional Gate-2 `[SB_CATALOG]` Adjudication + Stage D Trajectories.
        """
        from .bitemporal_a4r import BitemporalA4RRuntime, BitemporalBlock

        digest = cls.build_skip_read_digest(messages)
        plan_prompt = cls.build_skip_read_plan_prompt(digest, default_profile=default_profile)
        raw_plan = plan_llm_fn(plan_prompt) if plan_llm_fn is not None else None
        plan = cls.parse_skip_read_plan(raw_plan, digest, default_profile=default_profile)

        canon_facets: list[str] = list(plan["canonical_facets"])
        alias_map: dict[str, str] = dict(plan["facet_aliases"])
        sess_profiles: dict[str, str] = dict(plan["session_profiles"])

        shards = cls.partition_parallel_shards(
            messages,
            target_shard_chars=target_shard_chars,
            isolate_sessions=isolate_sessions,
            doc_mode=doc_mode,
        )

        def _snap_facet(lbl: str) -> str:
            s = lbl.strip()
            if s in alias_map:
                return alias_map[s]
            return s

        def _prepare_shard(w_spans: list[Span]) -> tuple[list[Span], str, str]:
            sid0 = w_spans[0].session_id if w_spans else "S1"
            prof = sess_profiles.get(sid0, resolve_compile_profile(default_profile))
            ref_ts = next((sp.timestamp for sp in reversed(w_spans) if sp.timestamp), "")
            base_prompt = build_window_prompt(
                w_spans,
                existing_facets=canon_facets,
                reference_timestamp=ref_ts,
                compile_profile=prof,
                atomic_truespan=True,
            )
            return w_spans, prof, base_prompt

        def _compile_one_shard(
            w_spans: list[Span],
            *,
            prepared: tuple[list[Span], str, str] | None = None,
            initial_raw: str | None = None,
        ) -> tuple[list[Span], list[CompiledSB], list[str], str]:
            _, prof, base_prompt = prepared if prepared is not None else _prepare_shard(w_spans)
            cur_prompt = base_prompt
            last_errs: list[str] = []
            for attempt in range(max_compile_retries + 1):
                raw_out = (
                    initial_raw
                    if (attempt == 0 and initial_raw is not None)
                    else compile_llm_fn(cur_prompt)
                )
                try:
                    c_sbs, stop_msg_idx = parse_and_lock_window(
                        raw_out,
                        w_spans,
                        compile_profile=prof,
                        atomic_truespan=True,
                        allow_final_retry_numeric_scrub=(attempt >= max_compile_retries),
                    )
                    consumed_spans = (
                        [sp for sp in w_spans if sp.msg_idx <= stop_msg_idx]
                        if stop_msg_idx is not None
                        else list(w_spans)
                    )
                    carried_tail = (
                        [sp for sp in w_spans if sp.msg_idx > stop_msg_idx]
                        if stop_msg_idx is not None
                        else []
                    )
                    noops = sorted(extract_noop_span_ids(raw_out, consumed_spans))
                    for cb in c_sbs:
                        if cb.facets:
                            cb.facets = list(
                                dict.fromkeys(_snap_facet(f) for f in cb.facets if f.strip())
                            )[:2]
                    if carried_tail:
                        _, tail_sbs, tail_noops, _ = _compile_one_shard(carried_tail)
                        used_b = {cb.id for cb in c_sbs}
                        remap: dict[str, str] = {}
                        next_num = len(c_sbs) + 1
                        for tcb in tail_sbs:
                            while f"B{next_num}" in used_b:
                                next_num += 1
                            new_bid = f"B{next_num}"
                            used_b.add(new_bid)
                            remap[tcb.id] = new_bid
                            next_num += 1
                        for tcb in tail_sbs:
                            tcb.id = remap[tcb.id]
                            tcb.after = [remap.get(r, r) for r in tcb.after]
                            tcb.updates = [remap.get(r, r) for r in tcb.updates]
                            tcb.contradicts = [remap.get(r, r) for r in tcb.contradicts]
                            tcb.forgets = [remap.get(r, r) for r in tcb.forgets]
                        c_sbs = list(c_sbs) + list(tail_sbs)
                        noops = sorted(set(noops) | set(tail_noops))
                    return (w_spans, c_sbs, noops, prof)
                except ContractViolation as exc:
                    last_errs = exc.errors
                    cur_prompt = base_prompt + "\n\n" + build_repair_prompt(last_errs)
            raise ContractViolation(last_errs)

        if compile_batch_fn is not None and shards:
            prepared_shards = [_prepare_shard(sh) for sh in shards]
            initial_outputs = list(compile_batch_fn([bp for _, _, bp in prepared_shards]))
            if len(initial_outputs) != len(prepared_shards):
                raise RuntimeError(
                    f"compile_batch_fn returned {len(initial_outputs)} outputs for "
                    f"{len(prepared_shards)} shards"
                )
            compiled_shards = [
                _compile_one_shard(sh, prepared=prep, initial_raw=raw_out)
                for sh, prep, raw_out in zip(shards, prepared_shards, initial_outputs, strict=True)
            ]
        elif max_workers > 1 and len(shards) > 1:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                compiled_shards = list(pool.map(_compile_one_shard, shards))
        else:
            compiled_shards = [_compile_one_shard(sh) for sh in shards]

        store, candidate_pairs = cls.merge_parallel_shards(
            compiled_shards,
            encode_fn,
            include_same_session_seams=True,
        )

        gate2_stats = {"updates": 0, "after": 0, "contradicts": 0, "forgets": 0}
        if gate2_llm_fn is not None and candidate_pairs:
            g2_prompt = cls.build_gate2_catalog_prompt(store, candidate_pairs)
            g2_raw = gate2_llm_fn(g2_prompt)
            gate2_stats = cls.apply_gate2_adjudications(store, g2_raw)

        # Zero-LLM Stage D Bitemporal Trajectory Discovery (honoring `occurred_at_hint`)
        b_blocks: list[BitemporalBlock] = []
        for b in store.blocks:
            if b.lifecycle != "active":
                continue
            known_ts = _normalize_iso_timestamp(b.timestamp)
            occ_ts = (
                _normalize_iso_timestamp(b.occurred_at_hint, fallback=known_ts)
                if b.occurred_at_hint
                else known_ts
            )
            b_blocks.append(
                BitemporalBlock(
                    block_id=b.global_id,
                    text=b.text,
                    domain="work",
                    session_id=b.session_id,
                    raw_span_ids=tuple(b.spans),
                    occurred_start=occ_ts,
                    occurred_end=occ_ts,
                    known_at=known_ts,
                    explicit_after=tuple(b.after),
                    updates=tuple(b.updates),
                    forgets=tuple(b.forgets),
                    facets=tuple(b.facets),
                    standing=b.standing,
                )
            )
        stage_d_siblings: dict[int, set[int]] = defaultdict(set)
        if len(b_blocks) >= 2:
            id_to_bi = {b.global_id: i for i, b in enumerate(store.blocks)}
            a4r = BitemporalA4RRuntime(encode_matter_fn=encode_fn)
            a4r.add_blocks(b_blocks)
            snap = a4r.snapshot_at("2099-12-31T23:59:59Z")
            for ln in snap.mature_lines:
                bis = [id_to_bi[nid] for nid in ln.block_ids if nid in id_to_bi]
                for bi in bis:
                    stage_d_siblings[bi].update(bis)
                    stage_d_siblings[bi].discard(bi)

        return {
            "store": store,
            "plan": plan,
            "shard_count": len(shards),
            "candidate_pairs": candidate_pairs,
            "gate2_stats": gate2_stats,
            "stage_d_siblings": dict(stage_d_siblings),
        }


class DynamicSessionRuntime:
    """
    Capability 2: 动态热启动流式运行态 (v4.1.1 Concurrent-Safe Streaming + 12-Span Frontier Rollover + O(Delta) Sync + Bitemporal Sleep Consolidation).
    """

    def __init__(
        self,
        encode_fn: Callable[[list[str]], np.ndarray],
        *,
        domain: str = "chat",
        scene: str = "human_assistant",
        compile_profile: str | None = None,
        max_frontier: int = 3,
        max_open_frontier_spans: int = 12,
        max_spans_per_sb: int = 16,
        wakeup_top_k: int | None = None,
        wakeup_z_sig: float = 2.8,
        canonical_facets: Sequence[str] = (),
        auto_close_orphan_evidence: bool = True,
    ) -> None:
        self.store = TrueSpanStore()
        self.encode_fn = encode_fn
        self.domain = domain
        self.scene = scene
        self.compile_profile = compile_profile
        self.max_frontier = max_frontier
        self.max_open_frontier_spans = max_open_frontier_spans
        self.max_spans_per_sb = max_spans_per_sb
        self.wakeup_top_k = wakeup_top_k
        self.wakeup_z_sig = wakeup_z_sig
        self.canonical_facets: list[str] = list(
            dict.fromkeys(fc.strip() for fc in canonical_facets if fc and fc.strip())
        )
        self.facet_alias_map: dict[str, str] = {}
        self.auto_close_orphan_evidence = auto_close_orphan_evidence
        self.next_msg_idx = 1
        self._session_last_msg_idx: dict[str, int] = {}
        self._rolled_over_by_session: dict[str, list[str]] = defaultdict(list)
        self._pending_span_ids_by_session: dict[str, list[str]] = defaultdict(list)
        self._last_consolidated_sb_idx = 0
        self._cached_stage_d_siblings: dict[int, set[int]] = {}
        self._readout_cache: TrueSpanReadout | None = None
        self._last_sync_telemetry: dict[str, Any] = {}

    def register_canonical_facets(
        self,
        facets: Sequence[str],
        alias_map: dict[str, str] | None = None,
    ) -> None:
        """Register or extend the controlled canonical recurring facet vocabulary and optional synonym aliases."""
        for fc in facets:
            c = fc.strip()
            if c and c not in self.canonical_facets:
                self.canonical_facets.append(c)
        if alias_map:
            for k, v in alias_map.items():
                ks, vs = k.strip(), v.strip()
                if ks and vs:
                    self.facet_alias_map[ks] = vs
                    if vs not in self.canonical_facets:
                        self.canonical_facets.append(vs)

    def normalize_facet_label(self, raw_label: str) -> str:
        """Snap near-duplicate / drifted online facet labels onto registered canonical slots via alias or high token Jaccard."""
        lbl = (raw_label or "").strip()
        if not lbl:
            return ""
        if lbl in self.facet_alias_map:
            return self.facet_alias_map[lbl]
        if not self.canonical_facets or lbl in self.canonical_facets:
            return lbl
        ltoks = {t for t in tokenize_mixed(lbl) if len(t) >= 2}
        if not ltoks:
            return lbl
        best_c, best_j = lbl, 0.0
        for cand in self.canonical_facets:
            ctoks = {t for t in tokenize_mixed(cand) if len(t) >= 2}
            if not ctoks:
                continue
            j = len(ltoks & ctoks) / max(1, len(ltoks | ctoks))
            if j > best_j:
                best_j = j
                best_c = cand
        return best_c if best_j >= 0.60 else lbl

    def controlled_facets_for_prompt(self) -> list[str]:
        """Return canonical facets first, followed by active non-aliased facets (preventing uncontrolled tag drift)."""
        out = list(self.canonical_facets)
        for fc in self.store.active_facets():
            norm = self.normalize_facet_label(fc)
            if norm and norm not in out:
                out.append(norm)
        return out

    def readout(self) -> TrueSpanReadout:
        sig = (
            len(self.store.blocks),
            len(self.store.spans),
            sum(len(b.spans) for b in self.store.blocks),
            len(self.store.sealed_span_ids),
            len(self.store.noop_span_ids),
            sum(
                len(b.facets) + len(b.after) + len(b.updates) + len(b.contradicts)
                for b in self.store.blocks
            ),
        )
        if self._readout_cache is None:
            self._readout_cache = TrueSpanReadout(
                self.store,
                self.encode_fn,
                domain=self.domain,
                compile_profile=self.compile_profile,
            )
            self._last_sync_telemetry = {
                "mode": "initial_build",
                "encoded_spans": len(self.store.spans),
                "encoded_sbs": len(self.store.blocks),
            }
            self._readout_sig = sig
        elif getattr(self, "_readout_sig", None) != sig:
            self._last_sync_telemetry = self._readout_cache.sync_incremental()
            self._readout_sig = sig
        return self._readout_cache

    def record_pending_spans(self, spans: Sequence[Span]) -> None:
        """Record uncompiled / carried spans into session-isolated `pending_span_ids`."""
        for sp in spans:
            lst = self._pending_span_ids_by_session[sp.session_id]
            if sp.span_id not in lst:
                lst.append(sp.span_id)

    def settle_compiled_spans(
        self,
        consumed_spans: Sequence[Span],
        carried_spans: Sequence[Span] = (),
    ) -> list[str]:
        """Clear consumed spans from `pending_span_ids` and record any newly carried tail spans."""
        consumed_ids = {sp.span_id for sp in consumed_spans}
        active_bound = {
            sid for b in self.store.blocks if b.lifecycle == "active" for sid in b.spans
        }
        settled_out = consumed_ids | active_bound | self.store.sealed_span_ids | self.store.noop_span_ids
        for sess_id in list(self._pending_span_ids_by_session.keys()):
            self._pending_span_ids_by_session[sess_id] = [
                sid
                for sid in self._pending_span_ids_by_session[sess_id]
                if sid not in settled_out
            ]
        self.record_pending_spans(carried_spans)
        return [sp.span_id for sp in carried_spans]

    def _pending_frontier_spans(self, current_session_id: str) -> list[Span]:
        """Session-isolated pending uncompiled spans (explicitly carried/deferred spans + recent unbound assistant tail)."""
        sess_spans = [sp for sp in self.store.spans if sp.session_id == current_session_id]
        if not sess_spans:
            return []
        active_bound = {
            sid for b in self.store.blocks if b.lifecycle == "active" for sid in b.spans
        }
        explicit_ids = set(self._pending_span_ids_by_session.get(current_session_id, ()))
        explicit_pending = [
            sp
            for sp in sess_spans
            if sp.span_id in explicit_ids
            and sp.span_id not in active_bound
            and sp.span_id not in self.store.sealed_span_ids
            and sp.span_id not in self.store.noop_span_ids
        ]
        last_user_msg = max((sp.msg_idx for sp in sess_spans if sp.role == "user"), default=-1)
        trailing_asst: list[Span] = []
        if last_user_msg >= 0:
            explicit_set = {sp.span_id for sp in explicit_pending}
            trailing_asst = [
                sp
                for sp in sess_spans
                if sp.role == "assistant"
                and sp.msg_idx >= last_user_msg
                and sp.span_id not in explicit_set
                and sp.span_id not in active_bound
                and sp.span_id not in self.store.sealed_span_ids
                and sp.span_id not in self.store.noop_span_ids
            ][-6:]
        return explicit_pending + trailing_asst

    def _open_frontier_blocks(self, current_session_id: str) -> tuple[list[str], set[str]]:
        open_lines, open_ids, _, _ = self._partition_frontier_blocks(current_session_id)
        return open_lines, open_ids

    def _partition_frontier_blocks(
        self, current_session_id: str
    ) -> tuple[list[str], set[str], list[str], set[str]]:
        """
        Session-isolated Open Frontier with automatic `12`-span rollover (`max_open_frontier_spans`):
        - Active terminal blocks with `len(spans) < max_open_frontier_spans` stay open for in-place `extend`.
        - Active terminal blocks reaching `>= max_open_frontier_spans` automatically seal out of `OPEN_FRONTIER`
          and surface in `RETRIEVED_HISTORY_CANDIDATES` (`[ROLLED_OVER_FRONTIER]`) so continuations chain cleanly via `after`.
        """
        same_sess = [
            b
            for b in self.store.blocks
            if b.lifecycle == "active" and not b.updated_by and b.session_id == current_session_id
        ]
        open_elig = [b for b in same_sess if len(b.spans) < self.max_open_frontier_spans]
        rolled_elig = [b for b in same_sess if len(b.spans) >= self.max_open_frontier_spans]
        for rb in rolled_elig:
            if rb.global_id not in self._rolled_over_by_session[current_session_id]:
                self._rolled_over_by_session[current_session_id].append(rb.global_id)

        chosen_open = open_elig[-self.max_frontier :]
        open_lines: list[str] = []
        for b in chosen_open:
            ts = f" | {b.timestamp}" if b.timestamp else ""
            fc = f" [facets={','.join(b.facets)}]" if b.facets else ""
            open_lines.append(
                f"{b.global_id} [{b.session_id}{ts} | spans={len(b.spans)}/{self.max_spans_per_sb}]{fc}: {b.text}"
            )

        recent_rolled = rolled_elig[-2:]
        rolled_lines: list[str] = []
        for b in recent_rolled:
            ts = f" | {b.timestamp}" if b.timestamp else ""
            fc = f" [facets={','.join(b.facets)}]" if b.facets else ""
            rolled_lines.append(
                f"{b.global_id} [{b.session_id}{ts}] [ROLLED_OVER_FRONTIER: link continuation via after]{fc}: {b.text}"
            )
        return (
            open_lines,
            {b.global_id for b in chosen_open},
            rolled_lines,
            {b.global_id for b in recent_rolled},
        )

    def wakeup_historical_candidates(
        self,
        window_spans: Sequence[Span],
        exclude_ids: set[str],
        *,
        anaphora_context: Sequence[str] = (),
    ) -> tuple[list[str], set[str]]:
        """
        v4.1 Bidirectional Whitened Null Z-Score Historical Wakeup (zero rigid top_k=8 truncation when `wakeup_top_k=None`).
        """
        elig_mask = np.array(
            [
                1.0
                if (b.lifecycle == "active" and not b.updated_by and b.global_id not in exclude_ids)
                else 0.0
                for b in self.store.blocks
            ],
            dtype=np.float32,
        )
        n_elig = int(np.sum(elig_mask))
        if n_elig == 0:
            return [], set()

        ro = self.readout()
        user_queries = [
            sp.full_text
            for sp in window_spans
            if sp.role == "user" and len(sp.full_text.strip()) > 6
        ]
        if not user_queries:
            user_queries = [sp.full_text for sp in window_spans[:3] if sp.full_text.strip()]
        probe_texts = list(user_queries[:6])
        if anaphora_context and all(len(q) < 36 for q in probe_texts):
            probe_texts.append(" ".join(probe_texts + list(anaphora_context)[:2]))
        elif len(probe_texts) > 1:
            probe_texts = [" ".join(user_queries)] + probe_texts
        if not probe_texts:
            return [], set()

        q_vecs = self.encode_fn(probe_texts)
        use_whitened_z = len(self.store.blocks) >= 24 and int(np.sum(ro.active_sb_mask)) >= 20

        if use_whitened_z:
            max_z_fused = np.full(len(self.store.blocks), -999.0, dtype=np.float32)
            max_z_chan = np.full(len(self.store.blocks), -999.0, dtype=np.float32)
            for q_txt, q_raw in zip(probe_texts, q_vecs, strict=True):
                if q_raw.shape[0] == ro.corpus_mean_vec.shape[1]:
                    qc = q_raw - ro.corpus_mean_vec[0]
                    q_iso = (qc / (float(np.linalg.norm(qc)) + 1e-12)).astype(np.float32)
                else:
                    q_iso = q_raw
                z_sp = compute_whitened_null_z(
                    (ro.v_spans_iso @ q_iso).astype(np.float32),
                    ro.sat_bm_spans.raw_score(q_txt),
                    ro.unsealed_span_mask,
                )
                z_dir = compute_whitened_null_z(
                    (ro.v_sbs_iso @ q_iso).astype(np.float32),
                    ro.sat_bm_sbs.raw_score(q_txt),
                    ro.active_sb_mask,
                )
                z_bnd = np.array(
                    [
                        max(
                            (float(z_sp[si]) for si in sidxs if ro.unsealed_span_mask[si] > 0),
                            default=float(z_dir[bi]),
                        )
                        for bi, sidxs in enumerate(ro.bound_sidxs_per_sb)
                    ],
                    dtype=np.float32,
                )
                z_raw = 0.50 * z_dir + 0.50 * z_bnd
                av = z_raw[ro.active_sb_mask > 0]
                med = float(np.median(av))
                mad = max(
                    float(np.median(np.abs(av - med))) * 1.4826, 0.5 * float(np.std(av)), 1e-4
                )
                zf = np.where(elig_mask > 0, (z_raw - med) / mad, -999.0).astype(np.float32)
                zc = np.where(elig_mask > 0, np.maximum(z_dir, z_bnd), -999.0).astype(np.float32)
                max_z_fused = np.maximum(max_z_fused, zf)
                max_z_chan = np.maximum(max_z_chan, zc)

            admitted_bis = [
                bi
                for bi in range(len(self.store.blocks))
                if elig_mask[bi] > 0
                and (
                    float(max_z_fused[bi]) >= self.wakeup_z_sig
                    or float(max_z_chan[bi]) >= self.wakeup_z_sig + 1.1
                )
            ]
            if len(admitted_bis) < 3:
                fallback_top = [
                    int(i)
                    for i in np.argsort(-max_z_fused)
                    if elig_mask[int(i)] > 0 and float(max_z_fused[int(i)]) >= 1.2
                ][:3]
                admitted_bis = list(dict.fromkeys(admitted_bis + fallback_top))
            ranked = sorted(admitted_bis, key=lambda i: -float(max_z_fused[i]))
        else:
            best_scores = np.zeros(len(self.store.blocks), dtype=np.float32)
            for q_txt, q_vec in zip(probe_texts, q_vecs, strict=True):
                s_rel = (
                    hybrid_norm_score(ro.v_spans @ q_vec, ro.bm_spans.score(q_txt))
                    * ro.unsealed_span_mask
                )
                sb_rel = hybrid_norm_score(ro.v_sbs @ q_vec, ro.bm_sbs.score(q_txt))
                sb_up = np.array(
                    [
                        max((float(s_rel[si]) for si in sidxs), default=0.0)
                        for sidxs in ro.bound_sidxs_per_sb
                    ],
                    dtype=np.float32,
                )
                fused = (0.55 * sb_rel + 0.45 * sb_up) * elig_mask
                best_scores = np.maximum(best_scores, fused)
            ranked = [
                int(i)
                for i in np.argsort(-best_scores)
                if elig_mask[int(i)] > 0 and float(best_scores[int(i)]) > 0.15
            ]

        if self.wakeup_top_k is not None:
            ranked = ranked[: self.wakeup_top_k]

        # Forget-directive guarantee: always inject up to 3 recent same-session active blocks
        # (`forget_local_prev`) and top-6 dense semantic candidates so online forget turns
        # never miss their target block due to low lexical overlap or frontier rollover.
        is_forget_window = any(
            FORGET_DIRECTIVE_GUARD_RE.search(sp.full_text or "") for sp in window_spans
        )
        if is_forget_window:
            pinned: list[int] = []
            sess_in_win = list(dict.fromkeys(sp.session_id for sp in window_spans))
            for sess_id in sess_in_win:
                local_added = 0
                for bi in range(len(self.store.blocks) - 1, -1, -1):
                    if elig_mask[bi] > 0 and self.store.blocks[bi].session_id == sess_id:
                        if bi not in pinned:
                            pinned.append(bi)
                        local_added += 1
                        if local_added >= 3:
                            break
            if len(ro.v_sbs) == len(self.store.blocks) and len(q_vecs) > 0:
                dense_max = np.full(len(self.store.blocks), -999.0, dtype=np.float32)
                for qv in q_vecs:
                    if qv.shape[0] == ro.v_sbs.shape[1]:
                        sims = (ro.v_sbs @ qv).astype(np.float32)
                        dense_max = np.maximum(dense_max, np.where(elig_mask > 0, sims, -999.0))
                top6_dense = [
                    int(i)
                    for i in np.argsort(-dense_max)[:6]
                    if elig_mask[int(i)] > 0 and float(dense_max[int(i)]) > -900.0
                ]
                for bi in top6_dense:
                    if bi not in pinned:
                        pinned.append(bi)
            ranked = list(dict.fromkeys(list(ranked) + pinned))

        ranked_sorted = sorted(ranked)
        lines: list[str] = []
        woken_ids: set[str] = set()
        for bi in ranked_sorted:
            b = self.store.blocks[bi]
            woken_ids.add(b.global_id)
            state = " [standing]" if b.standing else ""
            conflicts = sorted(set(b.contradicts) | set(b.contradicted_by))
            cf = f" [conflicts_with={','.join(conflicts)}]" if conflicts else ""
            fc = f" [facets={','.join(b.facets)}]" if b.facets else ""
            ts = f" | {b.timestamp}" if b.timestamp else ""
            lines.append(f"{b.global_id} [{b.session_id}{ts}]{state}{cf}{fc}: {b.text}")
        return lines, woken_ids

    def prepare_micro_window(
        self,
        new_messages: Sequence[dict[str, Any]],
        *,
        reference_timestamp: str | None = None,
        doc_mode: str | None = None,
        presegmented_spans: Sequence[Span] | None = None,
    ) -> dict[str, Any]:
        """Prepare a concurrent-safe online micro-window compilation prompt with 12-span frontier rollover & 100% static KV header."""
        spans = (
            list(presegmented_spans)
            if presegmented_spans is not None
            else presegment_messages(
                new_messages, start_msg_idx=self.next_msg_idx, doc_mode=doc_mode
            )
        )
        sessions_in_batch = list(dict.fromkeys(sp.session_id for sp in spans)) if spans else ["S1"]
        frontier_lines: list[str] = []
        frontier_ids: set[str] = set()
        rolled_lines: list[str] = []
        rolled_ids: set[str] = set()
        pending_spans: list[Span] = []
        for sess_id in sessions_in_batch:
            f_ln, f_id, r_ln, r_id = self._partition_frontier_blocks(sess_id)
            frontier_lines.extend(f_ln)
            frontier_ids.update(f_id)
            rolled_lines.extend(r_ln)
            rolled_ids.update(r_id)
            pending_spans.extend(self._pending_frontier_spans(sess_id))

        anaph_ctx = [sp.full_text for sp in pending_spans[-2:]] + (
            frontier_lines[-1:] or rolled_lines[-1:]
        )
        woken_lines, woken_ids = self.wakeup_historical_candidates(
            spans,
            exclude_ids=(frontier_ids | rolled_ids),
            anaphora_context=anaph_ctx,
        )
        combined_history_lines = rolled_lines + woken_lines
        combined_woken_ids = rolled_ids | woken_ids
        ref_ts = (
            reference_timestamp
            if reference_timestamp is not None
            else next((sp.timestamp for sp in reversed(spans) if sp.timestamp), "")
        )
        prompt = build_window_prompt(
            spans,
            active_steps=combined_history_lines,
            open_frontier=frontier_lines,
            pending_frontier_spans=pending_spans,
            existing_facets=self.controlled_facets_for_prompt(),
            reference_timestamp=ref_ts,
            domain=self.domain,
            scene=self.scene,
            compile_profile=self.compile_profile,
            mode="dynamic",
        )
        return {
            "spans": spans,
            "sessions_in_batch": sessions_in_batch,
            "pending_spans": pending_spans,
            "frontier_ids": frontier_ids,
            "rolled_over_ids": rolled_ids,
            "woken_ids": combined_woken_ids,
            "all_visible_prior_ids": {
                b.global_id for b in self.store.blocks if b.lifecycle == "active"
            },
            "reference_timestamp": ref_ts,
            "prompt": prompt,
            "prompt_chars": len(prompt),
        }

    _SELF_FORGET_STOPWORDS = frozenset(
        {
            "the", "and", "for", "with", "from", "that", "this", "what", "about", "user",
            "assistant", "please", "forget", "forgot", "erase", "delete", "remove", "drop",
            "memory", "remember", "remembering", "stop", "never", "mention", "told", "said",
            "just", "previous", "earlier", "last", "prior", "record", "details", "asked",
            "request", "requested", "用户", "助手", "要求", "请求", "遗忘", "忘掉", "忘记",
            "抹掉", "抹除", "删除", "记录", "之前", "刚才", "前面", "上一条", "那条", "那件事",
            "不再", "记住", "不要", "再提", "关于", "有关",
        }
    )
    _ANAPHORIC_FORGET_RE = re.compile(
        r"(?:\b(?:just\s+said|previous|earlier|last\s+(?:message|turn|thing)|that\s+(?:fact|detail|thing|note)|what\s+i\s+(?:just\s+)?(?:said|told|mentioned))\b"
        r"|(?:刚才|刚刚|上一条|上一轮|前面那条|前面说的|那件事|那条记录))",
        re.IGNORECASE,
    )

    def resolve_orphan_self_forgets(
        self,
        compiled_sbs: Sequence[CompiledSB],
        window_spans: Sequence[Span],
    ) -> list[str]:
        """Resolve orphan `forgets: ["SELF"]` directives back to adjacent high-affinity active
        same-session block(s) so online streaming never seals only the command while leaking the target."""
        resolved_targets: list[str] = []
        sp_by_id = {sp.span_id: sp for sp in window_spans}
        active_by_sess: dict[str, list[int]] = defaultdict(list)
        for bi, b in enumerate(self.store.blocks):
            if b.lifecycle == "active":
                active_by_sess[b.session_id].append(bi)

        ro = self.readout() if self.store.blocks else None
        for idx_cb, cb in enumerate(compiled_sbs):
            if cb.op != "new" or not cb.forgets:
                continue
            if not all(r.strip().upper() == "SELF" for r in cb.forgets):
                continue
            cb_spans = [sp_by_id[sid] for sid in cb.spans if sid in sp_by_id]
            user_txt = " ".join(sp.full_text for sp in cb_spans if sp.role == "user").strip()
            probe_txt = f"{cb.text} {user_txt}".strip()
            if not FORGET_DIRECTIVE_GUARD_RE.search(probe_txt):
                continue

            # Candidate pool: recent active store blocks in the same session + earlier same-window blocks
            cand_entries: list[tuple[str, str, int]] = []
            sess_bis = active_by_sess.get(cb.session_id, [])[-8:]
            for rev_rank, bi in enumerate(reversed(sess_bis)):
                b = self.store.blocks[bi]
                span_txt = " ".join(
                    self.store.span_by_id[sid].full_text
                    for sid in b.spans
                    if sid in self.store.span_by_id
                )
                cand_entries.append((b.global_id, f"{b.text} {span_txt}".strip(), rev_rank + 1))
            for prev_cb in reversed(compiled_sbs[:idx_cb]):
                if prev_cb.session_id == cb.session_id and not prev_cb.forgets and prev_cb.op == "new":
                    p_txt = " ".join(
                        sp_by_id[sid].full_text for sid in prev_cb.spans if sid in sp_by_id
                    )
                    cand_entries.insert(0, (prev_cb.id, f"{prev_cb.text} {p_txt}".strip(), 1))
            if not cand_entries:
                continue

            probe_toks = {
                t
                for t in tokenize_mixed(probe_txt)
                if len(t) >= 2 and t not in self._SELF_FORGET_STOPWORDS
            }
            if not probe_toks and self._ANAPHORIC_FORGET_RE.search(probe_txt):
                target_id = cand_entries[0][0]
                cb.forgets = [target_id]
                resolved_targets.append(target_id)
                continue

            texts = [probe_txt] + [c[1] for c in cand_entries]
            vecs = self.encode_fn(texts)
            q_vec = vecs[0]
            scored: list[tuple[float, int, str]] = []
            for c_i, (cid, ctext, rec_dist) in enumerate(cand_entries):
                cos = float(vecs[c_i + 1] @ q_vec) if len(vecs) > c_i + 1 else 0.0
                if ro is not None and cid in self.store.block_by_id:
                    bi_m = next(
                        (i for i, b in enumerate(self.store.blocks) if b.global_id == cid), None
                    )
                    if (
                        bi_m is not None
                        and bi_m < len(ro.v_sbs)
                        and q_vec.shape[0] == ro.v_sbs.shape[1]
                    ):
                        cos = max(cos, float(ro.v_sbs[bi_m] @ q_vec))
                c_toks = {
                    t
                    for t in tokenize_mixed(ctext)
                    if len(t) >= 2 and t not in self._SELF_FORGET_STOPWORDS
                }
                ov = len(probe_toks & c_toks)
                prox_bonus = 0.08 if rec_dist == 1 else (0.04 if rec_dist == 2 else 0.0)
                score = cos + 0.18 * ov + prox_bonus
                if ov >= 1 or cos >= 0.30 or (rec_dist <= 2 and cos >= 0.15):
                    scored.append((score, -rec_dist, cid))
            if not scored and self._ANAPHORIC_FORGET_RE.search(probe_txt):
                target_id = cand_entries[0][0]
                cb.forgets = [target_id]
                resolved_targets.append(target_id)
                continue
            if scored:
                scored.sort(key=lambda x: (-x[0], -x[1]))
                top_sc = scored[0][0]
                picked = [scored[0][2]]
                for sc, _, cid in scored[1:2]:
                    if sc >= max(0.45, 0.85 * top_sc) and cid not in picked:
                        picked.append(cid)
                cb.forgets = picked
                resolved_targets.extend(picked)
        return resolved_targets

    def commit_micro_window(
        self,
        prepared: dict[str, Any],
        raw_compiler_output: str,
        *,
        allow_final_retry_numeric_scrub: bool = False,
    ) -> dict[str, Any]:
        spans: list[Span] = prepared["spans"]
        profile = resolve_compile_profile(
            self.compile_profile, domain=self.domain, scene=self.scene
        )
        compiled_sbs, stop_msg_idx = parse_and_lock_window(
            raw_compiler_output,
            spans,
            prior_step_ids=prepared["all_visible_prior_ids"],
            open_frontier_ids=prepared["frontier_ids"],
            pending_frontier_spans=prepared.get("pending_spans", ()),
            domain=self.domain,
            scene=self.scene,
            compile_profile=self.compile_profile,
            allow_final_retry_numeric_scrub=allow_final_retry_numeric_scrub,
        )
        consumed_spans = (
            [sp for sp in spans if sp.msg_idx <= stop_msg_idx]
            if stop_msg_idx is not None
            else list(spans)
        )
        carried_spans = (
            [sp for sp in spans if sp.msg_idx > stop_msg_idx]
            if stop_msg_idx is not None
            else []
        )
        noop_sids = extract_noop_span_ids(raw_compiler_output, consumed_spans)

        for cb in compiled_sbs:
            if cb.facets:
                normed = []
                for fc in cb.facets:
                    nf = self.normalize_facet_label(fc)
                    if nf and nf not in normed:
                        normed.append(nf)
                cb.facets = normed

        self.resolve_orphan_self_forgets(compiled_sbs, list(prepared.get("pending_spans", ())) + consumed_spans)
        touched_ids = self.store.ingest_window(
            spans,
            compiled_sbs,
            noop_span_ids=sorted(noop_sids),
            compile_profile=profile,
            max_cumulative_spans=None,
        )
        carried_ids = self.settle_compiled_spans(
            list(prepared.get("pending_spans", ())) + consumed_spans,
            carried_spans,
        )
        if spans:
            self.next_msg_idx = max(self.next_msg_idx, max(sp.msg_idx for sp in spans) + 1)
            for sp in spans:
                self._session_last_msg_idx[sp.session_id] = max(
                    self._session_last_msg_idx.get(sp.session_id, 0), sp.msg_idx
                )
        # Keep `self._readout_cache` alive so next `self.readout()` executes O(Delta) `sync_incremental()`!
        return {
            "touched_ids": touched_ids,
            "extended_count": 0,
            "new_count": len(compiled_sbs),
            "noop_spans_count": len(noop_sids),
            "stop_msg_idx": stop_msg_idx,
            "carried_span_ids": carried_ids,
            "active_sbs_total": sum(1 for b in self.store.blocks if b.lifecycle == "active"),
        }

    def consolidate_sleep(
        self,
        *,
        known_cutoff: str = "2099-12-31T23:59:59Z",
        auto_wire_high_conf_after: bool = False,
    ) -> dict[str, Any]:
        """
        v4.1.1 Background Idle / Nightly Sleep Consolidation Slow-Path (Zero LLM Calls):
        1. Normalizes drifted facets across active SBs onto `canonical_facets`.
        2. Runs `BitemporalA4RRuntime` Stage D time-cone trajectory discovery honoring off-diagonal
           `occurred_at_hint` (`occurred_start / occurred_end`) vs `timestamp` (`known_at`).
        3. Surfaces newly emerged cross-session trajectory drift pairs for lightweight Gate-2 batch adjudication.
        """
        from .bitemporal_a4r import BitemporalA4RRuntime, BitemporalBlock

        facets_snapped = 0
        for b in self.store.blocks:
            if b.lifecycle != "active" or not b.facets:
                continue
            new_fcs: list[str] = []
            for fc in b.facets:
                nf = self.normalize_facet_label(fc)
                if nf != fc:
                    facets_snapped += 1
                if nf and nf not in new_fcs:
                    new_fcs.append(nf)
            b.facets = new_fcs

        b_blocks: list[BitemporalBlock] = []
        off_diagonal_count = 0
        for b in self.store.blocks:
            if b.lifecycle != "active":
                continue
            known_ts = _normalize_iso_timestamp(b.timestamp)
            if b.occurred_at_hint:
                occ_ts = _normalize_iso_timestamp(b.occurred_at_hint, fallback=known_ts)
                if occ_ts != known_ts:
                    off_diagonal_count += 1
            else:
                occ_ts = known_ts
            b_blocks.append(
                BitemporalBlock(
                    block_id=b.global_id,
                    text=b.text,
                    domain="work",
                    session_id=b.session_id,
                    raw_span_ids=tuple(b.spans),
                    occurred_start=occ_ts,
                    occurred_end=occ_ts,
                    known_at=known_ts,
                    explicit_after=tuple(b.after),
                    updates=tuple(b.updates),
                    forgets=tuple(b.forgets),
                    facets=tuple(b.facets),
                    standing=b.standing,
                )
            )

        id_to_bi = {b.global_id: idx for idx, b in enumerate(self.store.blocks)}
        sibs: dict[int, set[int]] = defaultdict(set)
        uncovered_drift_pairs: list[dict[str, Any]] = []
        mature_line_count = 0

        if len(b_blocks) >= 2:
            rt = BitemporalA4RRuntime(encode_matter_fn=self.encode_fn)
            rt.add_blocks(b_blocks)
            snap = rt.snapshot_at(known_cutoff)
            mature_line_count = len(snap.mature_lines)

            existing_edges = {
                tuple(sorted((b.global_id, r)))
                for b in self.store.blocks
                for r in (b.after + b.updates + b.forgets + b.contradicts)
            }
            seen_pairs = set(existing_edges)
            for ln in snap.mature_lines:
                bis = [id_to_bi[nid] for nid in ln.block_ids if nid in id_to_bi]
                for bi in bis:
                    sibs[bi].update(bis)
                    sibs[bi].discard(bi)
                for idx_b in range(len(ln.block_ids) - 1):
                    u_id, v_id = ln.block_ids[idx_b], ln.block_ids[idx_b + 1]
                    if u_id not in id_to_bi or v_id not in id_to_bi:
                        continue
                    u_bi, v_bi = id_to_bi[u_id], id_to_bi[v_id]
                    if max(u_bi, v_bi) < self._last_consolidated_sb_idx:
                        continue
                    bu, bv = self.store.blocks[u_bi], self.store.blocks[v_bi]
                    if bu.session_id == bv.session_id:
                        continue
                    key = tuple(sorted((u_id, v_id)))
                    if key not in seen_pairs:
                        seen_pairs.add(key)
                        uncovered_drift_pairs.append(
                            {
                                "earlier_id": u_id,
                                "earlier_session": bu.session_id,
                                "earlier_text": bu.text,
                                "later_id": v_id,
                                "later_session": bv.session_id,
                                "later_text": bv.text,
                                "line_id": ln.line_id,
                            }
                        )
                        if (
                            auto_wire_high_conf_after
                            and u_id not in bv.after
                            and u_id not in bv.updates
                        ):
                            bv.after.append(u_id)
                            if v_id not in bu.continued_by:
                                bu.continued_by.append(v_id)

        self._cached_stage_d_siblings = dict(sibs)
        prev_idx = self._last_consolidated_sb_idx
        self._last_consolidated_sb_idx = len(self.store.blocks)
        if self._readout_cache is not None:
            self._last_sync_telemetry = self._readout_cache.sync_incremental()
        return {
            "consolidated_from_sb_idx": prev_idx,
            "consolidated_to_sb_idx": self._last_consolidated_sb_idx,
            "facets_snapped": facets_snapped,
            "off_diagonal_bitemporal_blocks": off_diagonal_count,
            "mature_lines": mature_line_count,
            "uncovered_cross_session_drift_pairs": uncovered_drift_pairs,
        }

    def query_pure_mechanism(
        self,
        query: str,
        *,
        z_sig: float = 3.8,
        z_span_or: float | None = 5.15,
        z_dir_or: float | None = 4.55,
    ) -> dict[str, Any]:
        """Unbounded v4.1.1 pure-mechanism readout directly leveraging `consolidate_sleep()` Stage D trajectories."""
        if not self.store.blocks:
            return {
                "sb_indices": [],
                "span_indices": [],
                "raw_fallback_span_indices": [],
                "conflict_pairs": [],
                "conflict_notes": {},
            }
        return self.readout().retrieve_pure_mechanism(
            query,
            z_sig=z_sig,
            z_span_or=z_span_or,
            z_dir_or=z_dir_or,
            stage_d_siblings=self._cached_stage_d_siblings or None,
        )

    def query_now(
        self, query: str, *, char_budget: int = 2600, use_option_probes: bool = False
    ) -> dict[str, Any]:
        if not self.store.blocks:
            return {"tau": 1.0, "sb_ids": [], "span_ids": [], "chars": 0, "text": ""}
        return self.readout().format_readout_at_budget(
            query,
            char_budget=char_budget,
            use_option_probes=use_option_probes,
        )
