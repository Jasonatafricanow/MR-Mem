"""Cold-start FastLibraryBuilder & hot-start DynamicSessionRuntime (TrueSpan v4.1 Unified)."""

from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from mr_mem_aml.truespan.bitemporal_a4r import BitemporalA4RRuntime, BitemporalBlock
from mr_mem_aml.truespan.contract import (
    build_window_prompt,
    close_orphan_assistant_evidence,
    extract_noop_span_ids,
    parse_and_lock_window,
    resolve_compile_profile,
)
from mr_mem_aml.truespan.engine import (
    SimpleBM25,
    TrueSpanReadout,
    TrueSpanStore,
    compute_whitened_null_z,
    hybrid_norm_score,
    tokenize_mixed,
)
from mr_mem_aml.truespan.segmenter import Span, chunk_exchange_windows, presegment_messages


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
    """Cold-start bulk library builder: skip-read digest, isolated sharding, seam-aware merge."""

    @staticmethod
    def build_skip_read_digest(
        messages: Sequence[dict[str, Any]],
        *,
        step_user_turns: int = 15,
        max_samples_per_session: int = 5,
    ) -> list[dict[str, Any]]:
        """Build an O(1) skip-read digest (~1-2% of corpus tokens) for cold-start planning."""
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
    def partition_parallel_shards(
        messages: Sequence[dict[str, Any]],
        *,
        target_shard_chars: int = 32000,
        isolate_sessions: bool = True,
    ) -> list[list[Span]]:
        """Partition messages into turn-aligned compilation windows.

        When isolate_sessions=True (v4.1 default), concurrent sessions are physically isolated
        by session_id and never mixed into the same shard purely by wall-clock overlap.
        """
        all_spans = presegment_messages(messages, start_msg_idx=1)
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
        candidate_threshold: float = 0.48,
        top_k_candidates: int = 5,
        include_same_session_seams: bool = True,
    ) -> tuple[TrueSpanStore, list[dict[str, Any]]]:
        """Merge parallel shards in causal order and wake cross-shard + same-session seam pairs."""
        store = TrueSpanStore()
        shard_ranges: list[tuple[int, int]] = []
        for entry in shards_with_blocks:
            w_spans, c_sbs = entry[0], entry[1]
            noop_sids = entry[2] if len(entry) >= 3 else ()
            start_idx = len(store.blocks)
            store.ingest_window(w_spans, c_sbs, noop_span_ids=noop_sids)
            end_idx = len(store.blocks)
            shard_ranges.append((start_idx, end_idx))

        if len(shard_ranges) <= 1 or not store.blocks:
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

        for s_idx in range(1, len(shard_ranges)):
            lo, hi = shard_ranges[s_idx]
            if lo == 0:
                continue
            for bi in range(lo, hi):
                blk = store.blocks[bi]
                d_sim = vecs[:lo] @ vecs[bi]
                b_sim = bm.score(blk.text)[:lo]
                rel = hybrid_norm_score(d_sim, b_sim)
                for prev_i in range(lo):
                    if store.blocks[prev_i].lifecycle != "active":
                        rel[prev_i] = 0.0
                top_idxs = list(np.argsort(-rel)[:top_k_candidates])
                hits_by_id: dict[str, dict[str, Any]] = {}
                for pi in top_idxs:
                    sc = float(rel[int(pi)])
                    if sc >= candidate_threshold:
                        prev_blk = store.blocks[int(pi)]
                        hits_by_id[prev_blk.global_id] = {
                            "earlier_id": prev_blk.global_id,
                            "score": round(sc, 3),
                            "kind": "semantic_wakeup",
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


class DynamicSessionRuntime:
    """Hot-start streaming runtime (v4.1 concurrent session isolation + sleep consolidation)."""

    def __init__(
        self,
        encode_fn: Callable[[list[str]], np.ndarray],
        *,
        domain: str = "chat",
        scene: str = "human_assistant",
        compile_profile: str | None = None,
        max_frontier: int = 3,
        wakeup_top_k: int | None = None,
        wakeup_z_sig: float = 2.8,
        wakeup_small_store_floor: float = 0.48,
        canonical_facets: Sequence[str] = (),
        auto_close_orphan_evidence: bool = True,
    ) -> None:
        self.store = TrueSpanStore()
        self.encode_fn = encode_fn
        self.domain = domain
        self.scene = scene
        self.compile_profile = compile_profile
        self.max_frontier = max_frontier
        self.wakeup_top_k = wakeup_top_k
        self.wakeup_z_sig = wakeup_z_sig
        self.wakeup_small_store_floor = wakeup_small_store_floor
        self.canonical_facets: list[str] = list(
            dict.fromkeys(fc.strip() for fc in canonical_facets if fc and fc.strip())
        )
        self.facet_alias_map: dict[str, str] = {}
        self.auto_close_orphan_evidence = auto_close_orphan_evidence
        self.next_msg_idx = 1
        self._session_last_msg_idx: dict[str, int] = {}
        self._open_frontier_by_session: dict[str, list[str]] = {}
        self._pending_frontier_spans_by_session: dict[str, list[Span]] = {}
        self._last_consolidated_sb_idx = 0
        self._cached_stage_d_siblings: dict[int, set[int]] = {}
        self._readout_cache: TrueSpanReadout | None = None
        self._readout_sig: tuple[int, ...] | None = None

    def register_canonical_facets(
        self,
        facets: Sequence[str],
        alias_map: dict[str, str] | None = None,
    ) -> None:
        """Register or extend the controlled canonical recurring facet vocabulary and aliases."""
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
        """Snap drifted online facet labels onto canonical slots via alias or token Jaccard."""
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
        """Return canonical facets first, followed by active normalized facets."""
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
            sum(len(b.facets) + len(b.after) + len(b.updates) for b in self.store.blocks),
        )
        if self._readout_cache is None or self._readout_sig != sig:
            self._readout_cache = TrueSpanReadout(
                self.store,
                self.encode_fn,
                domain=self.domain,
                compile_profile=self.compile_profile,
            )
            self._readout_sig = sig
        return self._readout_cache

    def _refresh_session_frontiers(self, session_ids: Sequence[str]) -> None:
        active_bound = {
            sid for b in self.store.blocks if b.lifecycle == "active" for sid in b.spans
        }
        for sid in session_ids:
            same_sess_ids = [
                b.global_id
                for b in self.store.blocks
                if b.lifecycle == "active" and not b.updated_by and b.session_id == sid
            ][-self.max_frontier :]
            self._open_frontier_by_session[sid] = same_sess_ids

            sess_spans = [sp for sp in self.store.spans if sp.session_id == sid]
            last_user_msg = max((sp.msg_idx for sp in sess_spans if sp.role == "user"), default=-1)
            if last_user_msg < 0:
                self._pending_frontier_spans_by_session[sid] = []
            else:
                self._pending_frontier_spans_by_session[sid] = [
                    sp
                    for sp in sess_spans
                    if sp.role == "assistant"
                    and sp.msg_idx >= last_user_msg
                    and sp.span_id not in active_bound
                    and sp.span_id not in self.store.sealed_span_ids
                    and sp.span_id not in self.store.noop_span_ids
                ][-6:]

    def _pending_frontier_spans(self, current_session_id: str) -> list[Span]:
        """Return session-isolated pending unbound assistant spans."""
        self._refresh_session_frontiers([current_session_id])
        return list(self._pending_frontier_spans_by_session.get(current_session_id, ()))

    def _open_frontier_blocks(self, current_session_id: str) -> tuple[list[str], set[str]]:
        """Return session-isolated OPEN_FRONTIER blocks for current_session_id."""
        self._refresh_session_frontiers([current_session_id])
        chosen_ids = self._open_frontier_by_session.get(current_session_id, [])
        lines: list[str] = []
        for gid in chosen_ids:
            b = self.store.block_by_id[gid]
            ts = f" | {b.timestamp}" if b.timestamp else ""
            fc = f" [facets={','.join(b.facets)}]" if b.facets else ""
            lines.append(f"{b.global_id} [{b.session_id}{ts}]{fc}: {b.text}")
        return lines, set(chosen_ids)

    def wakeup_historical_candidates(
        self,
        window_spans: Sequence[Span],
        exclude_ids: set[str],
        *,
        anaphora_context: Sequence[str] = (),
    ) -> tuple[list[str], set[str]]:
        """v4.1 unbounded whitened null-Z historical wakeup with <24-block graceful fallback."""
        elig_mask = np.array(
            [
                1.0
                if (b.lifecycle == "active" and not b.updated_by and b.global_id not in exclude_ids)
                else 0.0
                for b in self.store.blocks
            ],
            dtype=np.float32,
        )
        if int(np.sum(elig_mask)) == 0:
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
                    float(np.median(np.abs(av - med))) * 1.4826,
                    0.5 * float(np.std(av)),
                    1e-4,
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
                if elig_mask[int(i)] > 0
                and float(best_scores[int(i)]) >= self.wakeup_small_store_floor
            ]

        if self.wakeup_top_k is not None:
            ranked = ranked[: self.wakeup_top_k]

        ranked_sorted = sorted(ranked)
        lines: list[str] = []
        woken_ids: set[str] = set()
        for bi in ranked_sorted:
            b = self.store.blocks[bi]
            woken_ids.add(b.global_id)
            state = " [standing]" if b.standing else ""
            fc = f" [facets={','.join(b.facets)}]" if b.facets else ""
            ts = f" | {b.timestamp}" if b.timestamp else ""
            lines.append(f"{b.global_id} [{b.session_id}{ts}]{state}{fc}: {b.text}")
        return lines, woken_ids

    def prepare_micro_window(self, new_messages: Sequence[dict[str, Any]]) -> dict[str, Any]:
        """Prepare a concurrent-safe online micro-window prompt."""
        spans = presegment_messages(new_messages, start_msg_idx=self.next_msg_idx)
        sessions_in_batch = list(dict.fromkeys(sp.session_id for sp in spans)) if spans else ["S1"]
        frontier_lines: list[str] = []
        frontier_ids: set[str] = set()
        pending_spans: list[Span] = []
        for sess_id in sessions_in_batch:
            f_ln, f_id = self._open_frontier_blocks(sess_id)
            frontier_lines.extend(f_ln)
            frontier_ids.update(f_id)
            pending_spans.extend(self._pending_frontier_spans(sess_id))

        anaph_ctx = [sp.full_text for sp in pending_spans[-2:]] + frontier_lines[-1:]
        woken_lines, woken_ids = self.wakeup_historical_candidates(
            spans, exclude_ids=frontier_ids, anaphora_context=anaph_ctx
        )
        prompt = build_window_prompt(
            spans,
            active_steps=woken_lines,
            open_frontier=frontier_lines,
            pending_frontier_spans=pending_spans,
            existing_facets=self.controlled_facets_for_prompt(),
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
            "woken_ids": woken_ids,
            "all_visible_prior_ids": {
                b.global_id for b in self.store.blocks if b.lifecycle == "active"
            },
            "prompt": prompt,
            "prompt_chars": len(prompt),
        }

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
        eff_domain = "rd" if (profile == "work" and self.domain == "chat") else self.domain
        compiled_sbs, _ = parse_and_lock_window(
            raw_compiler_output,
            spans,
            prior_step_ids=prepared["all_visible_prior_ids"],
            open_frontier_ids=prepared["frontier_ids"],
            pending_frontier_spans=prepared.get("pending_spans", ()),
            domain=self.domain,
            scene=self.scene,
            compile_profile=self.compile_profile,
            allow_final_retry_numeric_scrub=allow_final_retry_numeric_scrub,
            auto_close_orphan_evidence=False,
        )
        noop_sids = extract_noop_span_ids(raw_compiler_output, spans)
        if self.auto_close_orphan_evidence and spans:
            explicit_skip_sids: set[str] = set()
            for m_sk in re.finditer(
                r"^\s*[-*]?\s*(M\d+\.\d+(?:\s*,\s*M\d+\.\d+)*)\s*(?:->|→|:)\s*SKIP\b",
                raw_compiler_output,
                re.MULTILINE,
            ):
                for tok_s in m_sk.group(1).split(","):
                    explicit_skip_sids.add(tok_s.strip())
            max_msg_by_sess: dict[str, int] = {}
            for sp_w in spans:
                max_msg_by_sess[sp_w.session_id] = max(
                    max_msg_by_sess.get(sp_w.session_id, -1), sp_w.msg_idx
                )
            trailing_unconfirmed = {
                sp_w.span_id
                for sp_w in spans
                if sp_w.role == "assistant" and sp_w.msg_idx == max_msg_by_sess.get(sp_w.session_id)
            }
            all_win_spans = list(prepared.get("pending_spans", ())) + list(spans)
            compiled_sbs = close_orphan_assistant_evidence(
                all_win_spans,
                compiled_sbs,
                set(noop_sids) | explicit_skip_sids | trailing_unconfirmed,
                domain=eff_domain,
            )

        for cb in compiled_sbs:
            if cb.facets:
                normed: list[str] = []
                for fc in cb.facets:
                    nf = self.normalize_facet_label(fc)
                    if nf and nf not in normed:
                        normed.append(nf)
                cb.facets = normed

        touched_ids = self.store.ingest_window(spans, compiled_sbs, noop_span_ids=sorted(noop_sids))
        if spans:
            self.next_msg_idx = max(self.next_msg_idx, max(sp.msg_idx for sp in spans) + 1)
            for sp in spans:
                self._session_last_msg_idx[sp.session_id] = max(
                    self._session_last_msg_idx.get(sp.session_id, 0), sp.msg_idx
                )
            self._refresh_session_frontiers(prepared.get("sessions_in_batch", ()))
        self._readout_cache = None
        return {
            "touched_ids": touched_ids,
            "extended_count": sum(1 for b in compiled_sbs if b.op == "extend"),
            "new_count": sum(1 for b in compiled_sbs if b.op == "new"),
            "noop_spans_count": len(noop_sids),
            "active_sbs_total": sum(1 for b in self.store.blocks if b.lifecycle == "active"),
        }

    def consolidate_sleep(
        self,
        *,
        known_cutoff: str = "2099-12-31T23:59:59Z",
        auto_wire_high_conf_after: bool = False,
        enable_process_nav: bool = False,
    ) -> dict[str, Any]:
        """Zero-LLM background idle / sleep consolidation running Stage D BitemporalA4RRuntime."""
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
        for b in self.store.blocks:
            if b.lifecycle != "active":
                continue
            ts = b.timestamp if (b.timestamp and "T" in b.timestamp) else "2026-01-01T00:00:00Z"
            b_blocks.append(
                BitemporalBlock(
                    block_id=b.global_id,
                    text=b.text,
                    domain="work",
                    session_id=b.session_id,
                    raw_span_ids=tuple(b.spans),
                    occurred_start=ts,
                    occurred_end=ts,
                    known_at=ts,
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
        mature_lines_snap: tuple[Any, ...] = ()

        if len(b_blocks) >= 2:
            rt = BitemporalA4RRuntime(encode_matter_fn=self.encode_fn)
            rt.add_blocks(b_blocks)
            snap = rt.snapshot_at(known_cutoff)
            mature_lines_snap = snap.mature_lines
            mature_line_count = len(snap.mature_lines)

            existing_edges = {
                tuple(sorted((b.global_id, r)))
                for b in self.store.blocks
                for r in (b.after + b.updates + b.forgets)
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
        self._readout_cache = None
        proc_nav_s2_nodes = 0
        if enable_process_nav and self.store.blocks:
            ro = self.readout()
            ro.build_process_nav_index(b_blocks=b_blocks, mature_lines=mature_lines_snap)
            proc_nav_s2_nodes = len(ro.surface2_proc_siblings)
        return {
            "consolidated_from_sb_idx": prev_idx,
            "consolidated_to_sb_idx": self._last_consolidated_sb_idx,
            "facets_snapped": facets_snapped,
            "mature_lines": mature_line_count,
            "process_nav_surface2_nodes": proc_nav_s2_nodes,
            "uncovered_cross_session_drift_pairs": uncovered_drift_pairs,
        }

    def query_pure_mechanism(
        self,
        query: str,
        *,
        z_sig: float = 3.8,
        z_span_or: float | None = 5.15,
        z_dir_or: float | None = 4.55,
        z_proc_or: float | None = None,
    ) -> dict[str, Any]:
        """Unbounded pure-mechanism readout leveraging consolidate_sleep() trajectories."""
        if not self.store.blocks:
            return {"sb_indices": [], "span_indices": [], "raw_fallback_span_indices": []}
        return self.readout().retrieve_pure_mechanism(
            query,
            z_sig=z_sig,
            z_span_or=z_span_or,
            z_dir_or=z_dir_or,
            z_proc_or=z_proc_or,
            stage_d_siblings=self._cached_stage_d_siblings or None,
        )
