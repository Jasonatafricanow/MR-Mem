"""DynamicSessionRuntime: Hot-Start Streaming + 12-Span Frontier Rollover + O(Delta) Incremental Sync."""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from collections.abc import Callable, Sequence
from collections.abc import Set as AbstractSet
from typing import Any

import numpy as np

from .contract import (
    FORGET_DIRECTIVE_GUARD_RE,
    CompiledSB,
    build_window_prompt,
)
from .engine import (
    TrueSpanReadout,
    TrueSpanStore,
    compute_whitened_null_z,
    hybrid_norm_score,
    tokenize_mixed,
)
from .retrieval import _ELASTIC_STOPWORDS, extract_forget_content_keys, project_iso
from .segmenter import Span, presegment_messages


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
        wakeup_z_sig: float = 1.6,
        canonical_facets: Sequence[str] = (),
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
                len(b.facets)
                + len(b.after)
                + len(b.updates)
                + len(b.contradicts)
                + len(b.settles)
                + len(b.retracts)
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
        """Session-isolated pending uncompiled spans (strictly `carry_from` or `defer_compile` spans;
        unbound assistant paragraphs from already-compiled windows belong to readout subordination)."""
        sess_spans = [sp for sp in self.store.spans if sp.session_id == current_session_id]
        if not sess_spans:
            return []
        active_bound = {
            sid for b in self.store.blocks if b.lifecycle == "active" for sid in b.spans
        }
        explicit_ids = set(self._pending_span_ids_by_session.get(current_session_id, ()))
        return [
            sp
            for sp in sess_spans
            if sp.span_id in explicit_ids
            and sp.span_id not in active_bound
            and sp.span_id not in self.store.sealed_span_ids
            and sp.span_id not in self.store.noop_span_ids
        ]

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
            if b.lifecycle == "active"
            and not b.updated_by
            and not b.retracted_by
            and b.session_id == current_session_id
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
            term = (
                " [settled]"
                if b.settled_by
                else (" [open]" if b.happened == "open" else "")
            )
            fc = f" [facets={','.join(b.facets)}]" if b.facets else ""
            open_lines.append(
                f"{b.global_id} [{b.session_id}{ts} | spans={len(b.spans)}/{self.max_spans_per_sb}]{term}{fc}: {b.text}"
            )

        recent_rolled = rolled_elig[-2:]
        rolled_lines: list[str] = []
        for b in recent_rolled:
            ts = f" | {b.timestamp}" if b.timestamp else ""
            term = (
                " [settled]"
                if b.settled_by
                else (" [open]" if b.happened == "open" else "")
            )
            fc = f" [facets={','.join(b.facets)}]" if b.facets else ""
            rolled_lines.append(
                f"{b.global_id} [{b.session_id}{ts}] [ROLLED_OVER_FRONTIER: link continuation via after]{term}{fc}: {b.text}"
            )
        return (
            open_lines,
            {b.global_id for b in chosen_open},
            rolled_lines,
            {b.global_id for b in recent_rolled},
        )

    def _wakeup_semantic_candidates(
        self,
        ro: TrueSpanReadout,
        probe_texts: Sequence[str],
        q_vecs: np.ndarray,
        elig_mask: np.ndarray,
        cross_elig_mask: np.ndarray,
        prim_sp_mask: np.ndarray,
        sem_cap: int,
        cross_sem_min: int,
    ) -> list[int]:
        """Score probes over active SBs and select bounded cross-session + general semantic slots."""
        if sem_cap <= 0:
            return []
        n_blks = len(self.store.blocks)
        has_cross = cross_sem_min > 0
        use_whitened = n_blks >= 24 and int(np.sum(ro.active_sb_mask)) >= 20

        def _round_robin(
            probe_lists: Sequence[Sequence[int]],
            fallback: Sequence[int],
            allowed: set[int],
            limit: int,
            already: set[int],
        ) -> list[int]:
            picked: list[int] = []
            if limit <= 0 or not allowed:
                return picked
            for depth in range(max((len(lst) for lst in probe_lists), default=0)):
                for lst in probe_lists:
                    if depth >= len(lst):
                        continue
                    bi = lst[depth]
                    if bi in allowed and bi not in already and bi not in picked:
                        picked.append(bi)
                        if len(picked) >= limit:
                            return picked
            for bi in fallback:
                if bi in allowed and bi not in already and bi not in picked:
                    picked.append(bi)
                    if len(picked) >= limit:
                        return picked
            return picked

        def _max_bound(sp_arr: np.ndarray, sb_arr: np.ndarray, *, use_default: bool = True) -> np.ndarray:
            return np.array(
                [
                    max(
                        (float(sp_arr[si]) for si in sidxs if prim_sp_mask[si] > 0),
                        default=(float(sb_arr[bi]) if use_default else 0.0),
                    )
                    for bi, sidxs in enumerate(ro.bound_user_sidxs_per_sb)
                ],
                dtype=np.float32,
            )

        per_probe_cross: list[list[int]] = []
        per_probe_all: list[list[int]] = []
        ranked: list[int] = []

        if use_whitened:
            max_z = np.full(n_blks, -999.0, dtype=np.float32)
            max_zc = np.full(n_blks, -999.0, dtype=np.float32)
            max_exc = np.full(n_blks, -999.0, dtype=np.float32)
            has_raw = len(ro.v_sbs) == n_blks and len(ro.v_spans) == len(self.store.spans)
            for q_txt, q_raw in zip(probe_texts, q_vecs, strict=True):
                q_iso = project_iso(q_raw, ro.corpus_mean_vec)
                c_sp_iso = (ro.v_spans_iso @ q_iso).astype(np.float32)
                c_sb_iso = (ro.v_sbs_iso @ q_iso).astype(np.float32)
                bm_sp = ro.sat_bm_spans.raw_score(q_txt)
                bm_sb = ro.sat_bm_sbs.raw_score(q_txt)
                z_sp = compute_whitened_null_z(c_sp_iso, bm_sp, prim_sp_mask)
                z_dir = compute_whitened_null_z(c_sb_iso, bm_sb, ro.active_sb_mask)
                z_bnd = _max_bound(z_sp, z_dir)
                z_raw = 0.50 * z_dir + 0.50 * z_bnd
                av = z_raw[ro.active_sb_mask > 0]
                med = float(np.median(av))
                mad = max(float(np.median(np.abs(av - med))) * 1.4826, 0.5 * float(np.std(av)), 1e-4)

                c_comb_iso = 0.50 * c_sb_iso + 0.50 * _max_bound(c_sp_iso, c_sb_iso)
                act_mask_b = ro.active_sb_mask > 0
                c_iso_med = float(np.median(c_comb_iso[act_mask_b])) if np.any(act_mask_b) else 0.0
                c_iso_exc = c_comb_iso - c_iso_med
                if (
                    has_raw
                    and q_raw.shape[0] == ro.v_sbs.shape[1]
                    and q_raw.shape[0] == ro.v_spans.shape[1]
                ):
                    c_sb_raw = (ro.v_sbs @ q_raw).astype(np.float32)
                    c_sp_raw = (ro.v_spans @ q_raw).astype(np.float32)
                    c_raw_comb = 0.50 * c_sb_raw + 0.50 * _max_bound(c_sp_raw, c_sb_raw)
                    c_raw_med = float(np.median(c_raw_comb[act_mask_b])) if np.any(act_mask_b) else 0.0
                    c_raw_exc = c_raw_comb - c_raw_med
                    eff_exc = np.minimum(c_iso_exc, c_raw_exc)
                    bm_any = np.maximum(bm_sb, _max_bound(bm_sp, bm_sb)) > 0.0
                    has_sig = bm_any | ((c_raw_comb > 0.12) & (eff_exc >= 0.08))
                else:
                    eff_exc = c_iso_exc
                    has_sig = np.ones(n_blks, dtype=bool)

                active_sig = (elig_mask > 0) & has_sig
                zf = np.where(active_sig, (z_raw - med) / mad, -999.0).astype(np.float32)
                zc = np.where(active_sig, np.maximum(z_dir, z_bnd), -999.0).astype(np.float32)
                exc = np.where(active_sig, eff_exc, -999.0).astype(np.float32)
                max_z = np.maximum(max_z, zf)
                max_zc = np.maximum(max_zc, zc)
                max_exc = np.maximum(max_exc, exc)
                if has_cross:
                    cross_zf = np.where(cross_elig_mask > 0, zf, -999.0)
                    pc = [
                        int(i)
                        for i in np.argsort(-cross_zf)
                        if cross_elig_mask[int(i)] > 0
                        and (
                            float(zf[int(i)]) >= 0.70
                            or float(zc[int(i)]) >= 1.25
                            or float(exc[int(i)]) >= 0.08
                        )
                    ][:3]
                    if pc:
                        per_probe_cross.append(pc)
                pa = [
                    int(i)
                    for i in np.argsort(-zf)
                    if elig_mask[int(i)] > 0
                    and (
                        float(zf[int(i)]) >= 0.85
                        or float(zc[int(i)]) >= 1.40
                        or float(exc[int(i)]) >= 0.08
                    )
                ][:3]
                if pa:
                    per_probe_all.append(pa)

            all_order = sorted(
                (int(i) for i in np.flatnonzero(elig_mask > 0)),
                key=lambda i: (-float(max_z[i]), -float(max_exc[i])),
            )
            if has_cross:
                cross_bis = [i for i in all_order if cross_elig_mask[i] > 0]
                top_c_exc = max((float(max_exc[i]) for i in cross_bis), default=0.0)
                c_floor = max(0.08, 0.50 * top_c_exc)
                qual_cross = {
                    i
                    for i in cross_bis
                    if (
                        float(max_z[i]) >= 0.90
                        or float(max_exc[i]) >= c_floor
                        or float(max_zc[i]) >= 1.60
                    )
                }
                ranked.extend(
                    _round_robin(per_probe_cross, cross_bis, qual_cross, cross_sem_min, set(ranked))
                )
            rem = max(0, sem_cap - len(ranked))
            if rem > 0 and all_order:
                top_z = max((float(max_z[i]) for i in all_order), default=0.0)
                top_exc = max((float(max_exc[i]) for i in all_order), default=0.0)
                z_cliff = max(1.0, min(1.8, 0.45 * top_z))
                exc_cliff = max(0.08, 0.60 * top_exc)
                qual_all = {
                    i
                    for i in all_order
                    if (
                        float(max_z[i]) >= z_cliff
                        or float(max_exc[i]) >= exc_cliff
                        or float(max_zc[i]) >= 2.2
                    )
                }
                ranked.extend(_round_robin(per_probe_all, all_order, qual_all, rem, set(ranked)))
            return ranked

        best_scores = np.zeros(n_blks, dtype=np.float32)
        for q_txt, q_vec in zip(probe_texts, q_vecs, strict=True):
            s_rel = hybrid_norm_score(ro.v_spans @ q_vec, ro.bm_spans.score(q_txt)) * prim_sp_mask
            sb_rel = hybrid_norm_score(ro.v_sbs @ q_vec, ro.bm_sbs.score(q_txt))
            fused = (0.55 * sb_rel + 0.45 * _max_bound(s_rel, sb_rel, use_default=False)) * elig_mask
            best_scores = np.maximum(best_scores, fused)
            if has_cross:
                pc = [
                    int(i)
                    for i in np.argsort(-(fused * cross_elig_mask))
                    if cross_elig_mask[int(i)] > 0 and float(fused[int(i)]) > 0.12
                ][:3]
                if pc:
                    per_probe_cross.append(pc)
            pa = [
                int(i)
                for i in np.argsort(-fused)
                if elig_mask[int(i)] > 0 and float(fused[int(i)]) > 0.15
            ][:3]
            if pa:
                per_probe_all.append(pa)

        all_order = [
            int(i)
            for i in np.argsort(-best_scores)
            if elig_mask[int(i)] > 0 and float(best_scores[int(i)]) > 0.12
        ]
        bg_med = float(np.median(best_scores[elig_mask > 0])) if int(np.sum(elig_mask)) >= 4 else 0.0
        if has_cross:
            cross_order = [i for i in all_order if cross_elig_mask[i] > 0]
            top_c = max((float(best_scores[i]) for i in cross_order), default=0.0)
            c_floor = max(0.12, bg_med + 0.01, 0.50 * top_c)
            qual_c = {i for i in cross_order if float(best_scores[i]) >= c_floor}
            ranked.extend(
                _round_robin(per_probe_cross, cross_order, qual_c, cross_sem_min, set(ranked))
            )
        rem = max(0, sem_cap - len(ranked))
        if rem > 0:
            top_a = max((float(best_scores[i]) for i in all_order), default=0.0)
            a_floor = max(0.15, min(0.25, 0.50 * top_a))
            qual_a = {i for i in all_order if float(best_scores[i]) >= a_floor}
            ranked.extend(_round_robin(per_probe_all, all_order, qual_a, rem, set(ranked)))
        return ranked

    def wakeup_historical_candidates(
        self,
        window_spans: Sequence[Span],
        exclude_ids: set[str],
        *,
        anaphora_context: Sequence[str] = (),
    ) -> tuple[list[str], set[str]]:
        """Human-primary cross-session semantic + rare-entity IDF lexical historical wakeup (budget <= 20)."""
        elig_mask = np.array(
            [
                1.0
                if (
                    b.lifecycle == "active"
                    and not b.updated_by
                    and not b.retracted_by
                    and b.global_id not in exclude_ids
                )
                else 0.0
                for b in self.store.blocks
            ],
            dtype=np.float32,
        )
        if int(np.sum(elig_mask)) == 0:
            return [], set()

        current_sessions = {sp.session_id for sp in window_spans if sp.session_id}
        cross_elig_mask = np.array(
            [
                1.0 if (elig_mask[bi] > 0 and bool(current_sessions) and b.session_id not in current_sessions) else 0.0
                for bi, b in enumerate(self.store.blocks)
            ],
            dtype=np.float32,
        )
        has_cross = int(np.sum(cross_elig_mask)) > 0

        total_cap = 20 if self.wakeup_top_k is None else max(1, int(self.wakeup_top_k))
        lex_slots = 4 if self.wakeup_top_k is None else min(4, max(1, total_cap // 3))
        sem_cap = max(0, total_cap - lex_slots)
        cross_sem_min = min(6, sem_cap) if has_cross else 0

        ro = self.readout()
        user_queries = list(
            dict.fromkeys(
                sp.full_text.strip()
                for sp in window_spans
                if sp.role == "user" and len(sp.full_text.strip()) > 6
            )
        ) or list(dict.fromkeys(sp.full_text.strip() for sp in window_spans[:3] if sp.full_text.strip()))
        probe_texts = list(user_queries)
        if anaphora_context and all(len(q) < 36 for q in probe_texts):
            probe_texts.append(" ".join(probe_texts + list(anaphora_context)[:2]))
        elif len(probe_texts) > 1:
            probe_texts = [" ".join(user_queries)] + probe_texts
        if not probe_texts:
            return [], set()

        q_vecs = self.encode_fn(probe_texts)
        prim_sp_mask = ro.admitted_span_mask if float(np.sum(ro.admitted_span_mask > 0)) > 0 else ro.unsealed_span_mask
        ranked = self._wakeup_semantic_candidates(
            ro, probe_texts, q_vecs, elig_mask, cross_elig_mask, prim_sp_mask, sem_cap, cross_sem_min
        )

        def _lex_tokens(text: str) -> set[str]:
            return {
                t
                for t in tokenize_mixed(text)
                if len(t) >= 2 and not t.startswith("~") and t not in _ELASTIC_STOPWORDS
            }

        # Dedicated rare-entity IDF lexical slots prioritizing cross-session blocks first
        q_lex_toks: set[str] = set()
        for q_txt in user_queries:
            q_lex_toks.update(_lex_tokens(q_txt))
        if q_lex_toks and lex_slots > 0:
            elig_bis = [int(i) for i in np.flatnonzero(elig_mask > 0)]
            cand_toks_w: dict[int, set[str]] = {}
            df_w: dict[str, int] = {}
            for bi in elig_bis:
                toks = _lex_tokens(ro.sb_index_texts[bi])
                for si in ro.bound_user_sidxs_per_sb[bi]:
                    if prim_sp_mask[si] > 0:
                        toks.update(_lex_tokens(ro.span_texts[si]))
                cand_toks_w[bi] = toks
                for tok in toks:
                    df_w[tok] = df_w.get(tok, 0) + 1
            ranked_set = set(ranked)
            max_rare_df = max(2, int(0.08 * len(elig_bis))) if len(elig_bis) >= 25 else len(elig_bis)
            cross_lex: list[tuple[float, int, int]] = []
            same_lex: list[tuple[float, int, int]] = []
            for bi in elig_bis:
                if bi in ranked_set:
                    continue
                rare_shared = {
                    tok for tok in (q_lex_toks & cand_toks_w[bi]) if 0 < df_w.get(tok, 0) <= max_rare_df
                }
                if rare_shared:
                    entry = (-sum(1.0 / df_w[tok] for tok in rare_shared), -len(rare_shared), bi)
                    if has_cross and cross_elig_mask[bi] > 0:
                        cross_lex.append(entry)
                    else:
                        same_lex.append(entry)
            cross_lex.sort()
            cross_lex_cap = max(1, lex_slots // 2) if same_lex else lex_slots
            lex_picked = [bi for _, _, bi in cross_lex[:cross_lex_cap]]
            for _, _, bi in sorted(cross_lex + same_lex):
                if len(lex_picked) >= lex_slots:
                    break
                if bi not in lex_picked:
                    lex_picked.append(bi)
            ranked.extend(lex_picked)

        ranked = ranked[:total_cap]

        # Forget-directive guarantee: pin up to 3 recent same-session active blocks + top-6 dense candidates
        if any(FORGET_DIRECTIVE_GUARD_RE.search(sp.full_text or "") for sp in window_spans):
            pinned: list[int] = []
            for sess_id in dict.fromkeys(sp.session_id for sp in window_spans):
                added = 0
                for bi in range(len(self.store.blocks) - 1, -1, -1):
                    if elig_mask[bi] > 0 and self.store.blocks[bi].session_id == sess_id:
                        if bi not in pinned:
                            pinned.append(bi)
                        added += 1
                        if added >= 3:
                            break
            if len(ro.v_sbs) == len(self.store.blocks) and len(q_vecs) > 0:
                dense_max = np.full(len(self.store.blocks), -999.0, dtype=np.float32)
                for qv in q_vecs:
                    if qv.shape[0] == ro.v_sbs.shape[1]:
                        sims = np.where(elig_mask > 0, (ro.v_sbs @ qv).astype(np.float32), -999.0)
                        dense_max = np.maximum(dense_max, sims)
                for bi in np.argsort(-dense_max)[:6]:
                    bi_i = int(bi)
                    if elig_mask[bi_i] > 0 and float(dense_max[bi_i]) > -900.0 and bi_i not in pinned:
                        pinned.append(bi_i)
            ranked = list(dict.fromkeys(list(ranked) + pinned))

        lines: list[str] = []
        woken_ids: set[str] = set()
        for bi in sorted(ranked):
            b = self.store.blocks[bi]
            woken_ids.add(b.global_id)
            tags: list[str] = []
            if b.settled_by:
                tags.append("[settled]")
            elif b.happened == "open":
                tags.append("[open]")
            if b.standing:
                tags.append("[standing]")
            state = (" " + " ".join(tags)) if tags else ""
            conflicts = sorted(set(b.contradicts) | set(b.contradicted_by))
            cf = f" [conflicts_with={','.join(conflicts)}]" if conflicts else ""
            fc = f" [facets={','.join(b.facets)}]" if b.facets else ""
            ts = f" | {b.timestamp}" if b.timestamp else ""
            lines.append(f"{b.global_id} [{b.session_id}{ts}]{state}{cf}{fc}: {b.text}")
        return lines, woken_ids

    def resolve_session_reference_timestamp(self, spans: Sequence[Span]) -> str:
        """Resolve latest explicit `time_given=True` timestamp from `spans`, falling back ONLY
        to earlier `time_given=True` spans of the same `session_id` already in `self.store.spans`.
        Returns `""` when the session has no real timestamps (never fabricates wall-clock time)."""
        cur_ts = next(
            (
                sp.timestamp
                for sp in reversed(spans)
                if getattr(sp, "time_given", True) and sp.timestamp
            ),
            "",
        )
        if cur_ts:
            return cur_ts
        max_msg_by_sess: dict[str, int] = {}
        for sp in spans:
            if sp.session_id:
                prev_m = max_msg_by_sess.get(sp.session_id, -1)
                if sp.msg_idx > prev_m:
                    max_msg_by_sess[sp.session_id] = sp.msg_idx
        if not max_msg_by_sess:
            return ""
        return next(
            (
                sp.timestamp
                for sp in reversed(self.store.spans)
                if sp.session_id in max_msg_by_sess
                and sp.msg_idx <= max_msg_by_sess[sp.session_id]
                and getattr(sp, "time_given", True)
                and sp.timestamp
            ),
            "",
        )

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
            else self.resolve_session_reference_timestamp(spans)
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

    _ANAPHORIC_FORGET_RE = re.compile(
        r"(?:\b(?:just\s+said|previous|earlier|last\s+(?:message|turn|thing)|that\s+(?:fact|detail|thing|note)|what\s+i\s+(?:just\s+)?(?:said|told|mentioned))\b"
        r"|(?:刚才|刚刚|上一条|上一轮|前面那条|前面说的|那件事|那条记录))",
        re.IGNORECASE,
    )

    @classmethod
    def _self_forget_content_keys(cls, text: str) -> set[str]:
        """Deduplicated canonical content stems for orphan/adjacent forget target matching."""
        return extract_forget_content_keys(text, min_ascii_len=3)

    def resolve_orphan_self_forgets(
        self,
        compiled_sbs: Sequence[CompiledSB],
        window_spans: Sequence[Span],
    ) -> list[str]:
        """Resolve orphan `forgets: ["SELF"]` directives back to the single concrete active
        same-session target block AND seal unlisted immediately preceding non-standing turns
        that prompted concrete-target forgets (`1 <= gap <= 2`)."""
        resolved_targets: list[str] = []
        sp_by_id = {sp.span_id: sp for sp in window_spans}
        active_by_sess: dict[str, list[int]] = defaultdict(list)
        for bi, b in enumerate(self.store.blocks):
            if b.lifecycle == "active":
                active_by_sess[b.session_id].append(bi)
        ro = self.readout() if self.store.blocks else None

        def _is_imm_pred(spans_c: Sequence[Span], f_min: int | None) -> bool:
            if f_min is None or not spans_c or any(sp.role == "user" and sp.msg_idx >= f_min for sp in spans_c):
                return False
            pre_ms = [sp.msg_idx for sp in spans_c if sp.msg_idx < f_min]
            return bool(pre_ms) and (1 <= f_min - max(pre_ms) <= 2)

        def _collect_session_candidates(
            idx_cb: int,
            cb: CompiledSB,
            f_min: int | None,
            *,
            imm_non_standing_only: bool = False,
            exclude_upper: AbstractSet[str] = frozenset(),
            exclude_msg_keys: AbstractSet[tuple[str, int]] = frozenset(),
        ) -> list[tuple[str, str, int, bool]]:
            cands: list[tuple[str, str, int, bool]] = []
            for offset, prev_cb in enumerate(reversed(compiled_sbs[:idx_cb])):
                if prev_cb.session_id != cb.session_id or prev_cb.forgets or prev_cb.op != "new":
                    continue
                if imm_non_standing_only and (prev_cb.standing or prev_cb.id.upper() in exclude_upper):
                    continue
                p_spans = [sp_by_id[sid] for sid in prev_cb.spans if sid in sp_by_id]
                is_imm = _is_imm_pred(p_spans, f_min)
                if imm_non_standing_only and (
                    not is_imm
                    or any((sp.session_id, sp.msg_idx) in exclude_msg_keys for sp in p_spans)
                ):
                    continue
                p_txt = f"{prev_cb.text} {' '.join(sp.full_text for sp in p_spans)}".strip()
                cands.append((prev_cb.id, p_txt, offset + 1, is_imm))
            base_rank = len(cands)
            tail_limit = 4 if imm_non_standing_only else 8
            for rev_rank, bi in enumerate(reversed(active_by_sess.get(cb.session_id, [])[-tail_limit:])):
                b = self.store.blocks[bi]
                if imm_non_standing_only and (b.standing or b.forgets or b.global_id.upper() in exclude_upper):
                    continue
                b_spans = [self.store.span_by_id[sid] for sid in b.spans if sid in self.store.span_by_id]
                is_imm = _is_imm_pred(b_spans, f_min)
                if imm_non_standing_only and (
                    not is_imm
                    or any((sp.session_id, sp.msg_idx) in exclude_msg_keys for sp in b_spans)
                ):
                    continue
                b_txt = f"{b.text} {' '.join(sp.full_text for sp in b_spans)}".strip()
                cands.append((b.global_id, b_txt, base_rank + rev_rank + 1, is_imm))
            return cands

        for idx_cb, cb in enumerate(compiled_sbs):
            if cb.op != "new" or not cb.forgets:
                continue
            cb_spans = [sp_by_id[sid] for sid in cb.spans if sid in sp_by_id]
            user_txt = " ".join(sp.full_text for sp in cb_spans if sp.role == "user").strip()
            probe_txt = f"{cb.text} {user_txt}".strip()
            if not FORGET_DIRECTIVE_GUARD_RE.search(probe_txt):
                continue
            f_min = min((sp.msg_idx for sp in cb_spans), default=None)
            is_self_only = all(r.strip().upper() in ("SELF", cb.id.upper()) for r in cb.forgets)

            if not is_self_only:
                listed_upper = {r.strip().upper() for r in cb.forgets}
                prev_cb_map = {p.id.upper(): p for p in compiled_sbs[:idx_cb]}
                listed_spans: list[Span] = []
                target_parts = [probe_txt]
                for ref_id in listed_upper:
                    if ref_id in prev_cb_map:
                        listed_spans.extend(sp_by_id[s] for s in prev_cb_map[ref_id].spans if s in sp_by_id)
                        target_parts.append(prev_cb_map[ref_id].text)
                    elif ref_id in self.store.block_by_id:
                        tb = self.store.block_by_id[ref_id]
                        listed_spans.extend(self.store.span_by_id[s] for s in tb.spans if s in self.store.span_by_id)
                        target_parts.append(tb.text)
                if _is_imm_pred(listed_spans, f_min):
                    continue
                imm_cands = _collect_session_candidates(
                    idx_cb,
                    cb,
                    f_min,
                    imm_non_standing_only=True,
                    exclude_upper=listed_upper,
                    exclude_msg_keys={(sp.session_id, sp.msg_idx) for sp in listed_spans},
                )
                if not imm_cands:
                    continue
                aug_probe = " ".join(p for p in target_parts if p).strip()
                probe_keys = self._self_forget_content_keys(aug_probe)
                vecs = self.encode_fn([probe_txt, aug_probe] + [c[1] for c in imm_cands])
                best_imm: tuple[float, str] | None = None
                for ci, (cid, ctext, _, _) in enumerate(imm_cands):
                    cv = vecs[ci + 2] if len(vecs) > ci + 2 else None
                    cos_c = max(float(cv @ vecs[0]), float(cv @ vecs[1])) if cv is not None else 0.0
                    ov_c = len(probe_keys & self._self_forget_content_keys(ctext))
                    if ov_c >= 1 or cos_c >= 0.35:
                        sc_c = cos_c + 0.18 * ov_c
                        if best_imm is None or sc_c > best_imm[0]:
                            best_imm = (sc_c, cid)
                if best_imm is not None:
                    cb.forgets = list(cb.forgets) + [best_imm[1]]
                    resolved_targets.append(best_imm[1])
                continue

            cand_entries = _collect_session_candidates(idx_cb, cb, f_min)
            if not cand_entries:
                continue
            probe_toks = self._self_forget_content_keys(probe_txt)
            if not probe_toks and self._ANAPHORIC_FORGET_RE.search(probe_txt):
                target_id = next((c[0] for c in cand_entries if c[3]), cand_entries[0][0])
                cb.forgets = [target_id]
                resolved_targets.append(target_id)
                continue

            probe_full_txt = f"{cb.text} {' '.join(sp.full_text for sp in cb_spans)}".strip()
            vecs = self.encode_fn([probe_txt, probe_full_txt] + [c[1] for c in cand_entries])
            q_vec, q_full_vec = vecs[0], vecs[1]
            gid_to_bi = {b.global_id: i for i, b in enumerate(self.store.blocks)} if ro is not None else {}
            scored: list[tuple[float, int, str, bool]] = []
            for c_i, (cid, ctext, rec_dist, is_imm) in enumerate(cand_entries):
                c_vec = vecs[c_i + 2] if len(vecs) > c_i + 2 else None
                cos = float(c_vec @ q_vec) if c_vec is not None else 0.0
                full_cos = float(c_vec @ q_full_vec) if c_vec is not None else 0.0
                if (
                    ro is not None
                    and (bi_m := gid_to_bi.get(cid)) is not None
                    and bi_m < len(ro.v_sbs)
                    and q_vec.shape[0] == ro.v_sbs.shape[1]
                ):
                    cos = max(cos, float(ro.v_sbs[bi_m] @ q_vec))
                    full_cos = max(full_cos, float(ro.v_sbs[bi_m] @ q_full_vec))
                ov = len(probe_toks & self._self_forget_content_keys(ctext))
                eff_cos = max(cos, full_cos) if is_imm else cos
                ok = (
                    (ov >= 1 or eff_cos >= 0.30 or (rec_dist == 1 and eff_cos >= 0.18))
                    if is_imm
                    else (ov >= 2 or (ov >= 1 and cos >= 0.35) or cos >= 0.45)
                )
                if ok:
                    scored.append((eff_cos + 0.18 * ov + (0.12 if is_imm else 0.0), -rec_dist, cid, is_imm))
            if not scored and self._ANAPHORIC_FORGET_RE.search(probe_txt):
                target_id = next((c[0] for c in cand_entries if c[3]), cand_entries[0][0])
                cb.forgets = [target_id]
                resolved_targets.append(target_id)
                continue
            if scored:
                scored.sort(key=lambda x: (-x[0], -x[1]))
                picked = [scored[0][2]]
                for _sc, _, cid, is_imm in scored[1:]:
                    if is_imm and cid not in picked:
                        picked.append(cid)
                        break
                cb.forgets = picked
                resolved_targets.extend(picked)
        return resolved_targets
