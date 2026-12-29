"""DynamicSessionRuntime: Hot-Start Streaming + 12-Span Frontier Rollover + O(Delta) Incremental Sync."""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from .contract import (
    FORGET_DIRECTIVE_GUARD_RE,
    CompiledSB,
    build_window_prompt,
    en_light_stem,
)
from .engine import (
    TrueSpanReadout,
    TrueSpanStore,
    compute_whitened_null_z,
    hybrid_norm_score,
    tokenize_mixed,
)
from .retrieval import _ELASTIC_STOPWORDS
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

    def wakeup_historical_candidates(
        self,
        window_spans: Sequence[Span],
        exclude_ids: set[str],
        *,
        anaphora_context: Sequence[str] = (),
    ) -> tuple[list[str], set[str]]:
        """
        Human-primary Relative Top-K Cross-Session Semantic + Rare-Entity IDF Lexical Wakeup.
        Replaces hard `wakeup_z_sig=2.8` truncation with positive-excess relative-cliff admission
        (default budget 20 slots total) and reserves dedicated prior-session semantic (`>= 6`) +
        rare-entity IDF lexical (`>= 4`) slots so same-session blocks never crowd out cross-session
        updates, contradictions, or continuations.
        """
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
        n_elig = int(np.sum(elig_mask))
        if n_elig == 0:
            return [], set()

        current_sessions = {sp.session_id for sp in window_spans if sp.session_id}
        cross_elig_mask = np.array(
            [
                1.0
                if (
                    elig_mask[bi] > 0
                    and bool(current_sessions)
                    and b.session_id not in current_sessions
                )
                else 0.0
                for bi, b in enumerate(self.store.blocks)
            ],
            dtype=np.float32,
        )
        has_cross = int(np.sum(cross_elig_mask)) > 0

        total_cap = 20 if self.wakeup_top_k is None else max(1, int(self.wakeup_top_k))
        lex_slots = (
            4
            if self.wakeup_top_k is None
            else min(4, max(1, total_cap // 3))
        )
        sem_cap = max(0, total_cap - lex_slots)
        cross_sem_min = min(6, sem_cap) if has_cross else 0

        ro = self.readout()
        user_queries = list(
            dict.fromkeys(
                sp.full_text.strip()
                for sp in window_spans
                if sp.role == "user" and len(sp.full_text.strip()) > 6
            )
        )
        if not user_queries:
            user_queries = list(
                dict.fromkeys(sp.full_text.strip() for sp in window_spans[:3] if sp.full_text.strip())
            )
        probe_texts = list(user_queries)
        if anaphora_context and all(len(q) < 36 for q in probe_texts):
            probe_texts.append(" ".join(probe_texts + list(anaphora_context)[:2]))
        elif len(probe_texts) > 1:
            probe_texts = [" ".join(user_queries)] + probe_texts
        if not probe_texts:
            return [], set()

        q_vecs = self.encode_fn(probe_texts)
        prim_sp_mask = (
            ro.admitted_span_mask
            if float(np.sum(ro.admitted_span_mask > 0)) > 0
            else ro.unsealed_span_mask
        )
        use_whitened_z = len(self.store.blocks) >= 24 and int(np.sum(ro.active_sb_mask)) >= 20

        def _round_robin_merge(
            probe_lists: Sequence[Sequence[int]],
            fallback_order: Sequence[int],
            allowed: set[int],
            limit: int,
            already: set[int],
        ) -> list[int]:
            picked: list[int] = []
            if limit <= 0 or not allowed:
                return picked
            max_depth = max((len(lst) for lst in probe_lists), default=0)
            for depth in range(max_depth):
                for lst in probe_lists:
                    if depth < len(lst):
                        bi = lst[depth]
                        if bi in allowed and bi not in already and bi not in picked:
                            picked.append(bi)
                            if len(picked) >= limit:
                                return picked
            for bi in fallback_order:
                if bi in allowed and bi not in already and bi not in picked:
                    picked.append(bi)
                    if len(picked) >= limit:
                        return picked
            return picked

        ranked: list[int] = []
        if use_whitened_z:
            n_blks = len(self.store.blocks)
            max_z_fused = np.full(n_blks, -999.0, dtype=np.float32)
            max_z_chan = np.full(n_blks, -999.0, dtype=np.float32)
            max_cos_exc = np.full(n_blks, -999.0, dtype=np.float32)
            per_probe_cross: list[list[int]] = []
            per_probe_all: list[list[int]] = []
            for q_txt, q_raw in zip(probe_texts, q_vecs, strict=True):
                if q_raw.shape[0] == ro.corpus_mean_vec.shape[1]:
                    qc = q_raw - ro.corpus_mean_vec[0]
                    q_iso = (qc / (float(np.linalg.norm(qc)) + 1e-12)).astype(np.float32)
                else:
                    q_iso = q_raw
                c_sp_iso = (ro.v_spans_iso @ q_iso).astype(np.float32)
                c_sb_iso = (ro.v_sbs_iso @ q_iso).astype(np.float32)
                bm_sp_raw = ro.sat_bm_spans.raw_score(q_txt)
                bm_sb_raw = ro.sat_bm_sbs.raw_score(q_txt)
                z_sp = compute_whitened_null_z(
                    c_sp_iso,
                    bm_sp_raw,
                    prim_sp_mask,
                )
                z_dir = compute_whitened_null_z(
                    c_sb_iso,
                    bm_sb_raw,
                    ro.active_sb_mask,
                )
                z_bnd = np.array(
                    [
                        max(
                            (float(z_sp[si]) for si in sidxs if prim_sp_mask[si] > 0),
                            default=float(z_dir[bi]),
                        )
                        for bi, sidxs in enumerate(ro.bound_user_sidxs_per_sb)
                    ],
                    dtype=np.float32,
                )
                z_raw = 0.50 * z_dir + 0.50 * z_bnd
                av = z_raw[ro.active_sb_mask > 0]
                med = float(np.median(av))
                mad = max(
                    float(np.median(np.abs(av - med))) * 1.4826, 0.5 * float(np.std(av)), 1e-4
                )

                c_bnd_iso = np.array(
                    [
                        max(
                            (float(c_sp_iso[si]) for si in sidxs if prim_sp_mask[si] > 0),
                            default=float(c_sb_iso[bi]),
                        )
                        for bi, sidxs in enumerate(ro.bound_user_sidxs_per_sb)
                    ],
                    dtype=np.float32,
                )
                c_comb_iso = 0.50 * c_sb_iso + 0.50 * c_bnd_iso
                c_act = c_comb_iso[ro.active_sb_mask > 0]
                c_med = float(np.median(c_act)) if len(c_act) else 0.0
                c_iso_exc = c_comb_iso - c_med

                if q_raw.shape[0] == ro.v_sbs.shape[1] and q_raw.shape[0] == ro.v_spans.shape[1]:
                    c_sb_raw = (ro.v_sbs @ q_raw).astype(np.float32)
                    c_sp_raw = (ro.v_spans @ q_raw).astype(np.float32)
                    c_bnd_raw = np.array(
                        [
                            max(
                                (float(c_sp_raw[si]) for si in sidxs if prim_sp_mask[si] > 0),
                                default=float(c_sb_raw[bi]),
                            )
                            for bi, sidxs in enumerate(ro.bound_user_sidxs_per_sb)
                        ],
                        dtype=np.float32,
                    )
                    c_raw_comb = 0.50 * c_sb_raw + 0.50 * c_bnd_raw
                    c_raw_act = c_raw_comb[ro.active_sb_mask > 0]
                    c_raw_med = float(np.median(c_raw_act)) if len(c_raw_act) else 0.0
                    c_raw_exc = c_raw_comb - c_raw_med
                    bm_bnd = np.array(
                        [
                            max(
                                (float(bm_sp_raw[si]) for si in sidxs if prim_sp_mask[si] > 0),
                                default=float(bm_sb_raw[bi]),
                            )
                            for bi, sidxs in enumerate(ro.bound_user_sidxs_per_sb)
                        ],
                        dtype=np.float32,
                    )
                    eff_exc = np.minimum(c_iso_exc, c_raw_exc)
                    has_probe_sig = (np.maximum(bm_sb_raw, bm_bnd) > 0.0) | (
                        (c_raw_comb > 0.12) & (eff_exc >= 0.08)
                    )
                else:
                    has_probe_sig = np.ones(n_blks, dtype=bool)
                    eff_exc = c_iso_exc

                active_sig = (elig_mask > 0) & has_probe_sig
                zf = np.where(active_sig, (z_raw - med) / mad, -999.0).astype(np.float32)
                zc = np.where(active_sig, np.maximum(z_dir, z_bnd), -999.0).astype(np.float32)
                c_exc = np.where(active_sig, eff_exc, -999.0).astype(np.float32)

                max_z_fused = np.maximum(max_z_fused, zf)
                max_z_chan = np.maximum(max_z_chan, zc)
                max_cos_exc = np.maximum(max_cos_exc, c_exc)

                if has_cross:
                    p_cross = [
                        int(i)
                        for i in np.argsort(-np.where(cross_elig_mask > 0, zf, -999.0))
                        if cross_elig_mask[int(i)] > 0
                        and (
                            float(zf[int(i)]) >= 0.70
                            or float(zc[int(i)]) >= 1.25
                            or float(c_exc[int(i)]) >= 0.08
                        )
                    ][:3]
                    if p_cross:
                        per_probe_cross.append(p_cross)
                p_all = [
                    int(i)
                    for i in np.argsort(-zf)
                    if elig_mask[int(i)] > 0
                    and (
                        float(zf[int(i)]) >= 0.85
                        or float(zc[int(i)]) >= 1.40
                        or float(c_exc[int(i)]) >= 0.08
                    )
                ][:3]
                if p_all:
                    per_probe_all.append(p_all)

            all_order = sorted(
                (int(i) for i in np.flatnonzero(elig_mask > 0)),
                key=lambda i: (-float(max_z_fused[i]), -float(max_cos_exc[i])),
            )
            if has_cross and cross_sem_min > 0:
                cross_bis = [i for i in all_order if cross_elig_mask[i] > 0]
                top_cross_exc = max(
                    (float(max_cos_exc[i]) for i in cross_bis), default=0.0
                )
                cross_exc_floor = max(0.08, 0.50 * top_cross_exc) if top_cross_exc > 0.0 else 0.08
                qual_cross = {
                    i
                    for i in cross_bis
                    if (
                        float(max_z_fused[i]) >= 0.90
                        or float(max_cos_exc[i]) >= cross_exc_floor
                        or float(max_z_chan[i]) >= 1.60
                    )
                }
                ranked.extend(
                    _round_robin_merge(
                        per_probe_cross,
                        cross_bis,
                        qual_cross,
                        cross_sem_min,
                        set(ranked),
                    )
                )

            rem_sem = max(0, sem_cap - len(ranked))
            if rem_sem > 0 and all_order:
                top_all_z = max((float(max_z_fused[i]) for i in all_order), default=0.0)
                top_all_exc = max((float(max_cos_exc[i]) for i in all_order), default=0.0)
                z_cliff = max(1.0, min(1.8, 0.45 * top_all_z))
                exc_cliff = max(0.08, 0.60 * top_all_exc) if top_all_exc > 0.0 else 0.08
                qual_all = {
                    i
                    for i in all_order
                    if (
                        float(max_z_fused[i]) >= z_cliff
                        or float(max_cos_exc[i]) >= exc_cliff
                        or float(max_z_chan[i]) >= 2.2
                    )
                }
                ranked.extend(
                    _round_robin_merge(
                        per_probe_all,
                        all_order,
                        qual_all,
                        rem_sem,
                        set(ranked),
                    )
                )
        else:
            best_scores = np.zeros(len(self.store.blocks), dtype=np.float32)
            per_probe_cross_sm: list[list[int]] = []
            per_probe_all_sm: list[list[int]] = []
            for q_txt, q_vec in zip(probe_texts, q_vecs, strict=True):
                s_rel = (
                    hybrid_norm_score(ro.v_spans @ q_vec, ro.bm_spans.score(q_txt))
                    * prim_sp_mask
                )
                sb_rel = hybrid_norm_score(ro.v_sbs @ q_vec, ro.bm_sbs.score(q_txt))
                sb_up = np.array(
                    [
                        max(
                            (float(s_rel[si]) for si in sidxs if prim_sp_mask[si] > 0),
                            default=0.0,
                        )
                        for sidxs in ro.bound_user_sidxs_per_sb
                    ],
                    dtype=np.float32,
                )
                fused = (0.55 * sb_rel + 0.45 * sb_up) * elig_mask
                best_scores = np.maximum(best_scores, fused)
                if has_cross:
                    pc = [
                        int(i)
                        for i in np.argsort(-(fused * cross_elig_mask))
                        if cross_elig_mask[int(i)] > 0 and float(fused[int(i)]) > 0.12
                    ][:3]
                    if pc:
                        per_probe_cross_sm.append(pc)
                pa = [
                    int(i)
                    for i in np.argsort(-fused)
                    if elig_mask[int(i)] > 0 and float(fused[int(i)]) > 0.15
                ][:3]
                if pa:
                    per_probe_all_sm.append(pa)

            all_order_sm = [
                int(i)
                for i in np.argsort(-best_scores)
                if elig_mask[int(i)] > 0 and float(best_scores[int(i)]) > 0.12
            ]
            bg_med_sm = (
                float(np.median(best_scores[elig_mask > 0])) if n_elig >= 4 else 0.0
            )
            if has_cross and cross_sem_min > 0:
                cross_order_sm = [i for i in all_order_sm if cross_elig_mask[i] > 0]
                top_cross_sm = max(
                    (float(best_scores[i]) for i in cross_order_sm), default=0.0
                )
                cross_floor_sm = max(0.12, bg_med_sm + 0.01, 0.50 * top_cross_sm)
                qual_cross_sm = {
                    i for i in cross_order_sm if float(best_scores[i]) >= cross_floor_sm
                }
                ranked.extend(
                    _round_robin_merge(
                        per_probe_cross_sm,
                        cross_order_sm,
                        qual_cross_sm,
                        cross_sem_min,
                        set(ranked),
                    )
                )
            rem_sem = max(0, sem_cap - len(ranked))
            if rem_sem > 0:
                top_all_sm = max(
                    (float(best_scores[i]) for i in all_order_sm), default=0.0
                )
                all_floor_sm = max(0.15, min(0.25, 0.50 * top_all_sm))
                qual_all_sm = {
                    i for i in all_order_sm if float(best_scores[i]) >= all_floor_sm
                }
                ranked.extend(
                    _round_robin_merge(
                        per_probe_all_sm,
                        all_order_sm,
                        qual_all_sm,
                        rem_sem,
                        set(ranked),
                    )
                )

        # Reserve dedicated rare-entity IDF lexical slots (0fd31e9 `_link_steps` older_closed),
        # prioritizing prior-session active blocks FIRST so same-session terms never crowd out
        # cross-session historical facts sharing rare entities under semantic drift.
        q_lex_toks = {
            t
            for q_txt in user_queries
            for t in tokenize_mixed(q_txt)
            if len(t) >= 2 and not t.startswith("~") and t not in _ELASTIC_STOPWORDS
        }
        if q_lex_toks and lex_slots > 0:
            elig_bis = [int(i) for i in np.flatnonzero(elig_mask > 0)]
            cand_toks_w: dict[int, set[str]] = {}
            df_w: dict[str, int] = {}
            for bi in elig_bis:
                toks = {
                    t
                    for t in tokenize_mixed(ro.sb_index_texts[bi])
                    if len(t) >= 2 and not t.startswith("~") and t not in _ELASTIC_STOPWORDS
                }
                for si in ro.bound_user_sidxs_per_sb[bi]:
                    if prim_sp_mask[si] > 0:
                        toks.update(
                            t
                            for t in tokenize_mixed(ro.span_texts[si])
                            if len(t) >= 2
                            and not t.startswith("~")
                            and t not in _ELASTIC_STOPWORDS
                        )
                cand_toks_w[bi] = toks
                for tok in toks:
                    df_w[tok] = df_w.get(tok, 0) + 1
            ranked_set = set(ranked)
            cross_lex_scored: list[tuple[float, int, int]] = []
            same_lex_scored: list[tuple[float, int, int]] = []
            max_rare_df = max(2, int(0.08 * len(elig_bis))) if len(elig_bis) >= 25 else len(elig_bis)
            for bi in elig_bis:
                if bi in ranked_set:
                    continue
                shared = q_lex_toks & cand_toks_w[bi]
                rare_shared = {tok for tok in shared if 0 < df_w.get(tok, 0) <= max_rare_df}
                if rare_shared:
                    idf_sum = sum(1.0 / df_w[tok] for tok in rare_shared)
                    entry = (-idf_sum, -len(rare_shared), bi)
                    if has_cross and cross_elig_mask[bi] > 0:
                        cross_lex_scored.append(entry)
                    else:
                        same_lex_scored.append(entry)
            cross_lex_scored.sort()
            all_lex_scored = sorted(cross_lex_scored + same_lex_scored)
            lex_picked: list[int] = []
            # Reserve at most half of lexical slots for cross-session rare entities so prior
            # sessions stay reachable without starving high-IDF same-session updates.
            cross_lex_cap = max(1, lex_slots // 2) if same_lex_scored else lex_slots
            for _, _, bi in cross_lex_scored[:cross_lex_cap]:
                lex_picked.append(bi)
            lex_picked_set = set(lex_picked)
            for _, _, bi in all_lex_scored:
                if len(lex_picked) >= lex_slots:
                    break
                if bi not in lex_picked_set:
                    lex_picked.append(bi)
                    lex_picked_set.add(bi)
            ranked.extend(lex_picked)

        ranked = ranked[:total_cap]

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
            state_tags: list[str] = []
            if b.settled_by:
                state_tags.append("[settled]")
            elif b.happened == "open":
                state_tags.append("[open]")
            if b.standing:
                state_tags.append("[standing]")
            state = (" " + " ".join(state_tags)) if state_tags else ""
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

    _FORGET_META_STOPWORDS = _ELASTIC_STOPWORDS | frozenset(
        {
            "please", "forget", "forgot", "erase", "delete", "remove", "drop",
            "memory", "remember", "remembering", "stop", "never", "mention",
            "previous", "earlier", "prior", "record", "ask", "asks", "request",
            "requested", "instruct", "instructs", "instructed", "feel", "feeling",
            "felt", "constantly", "always", "often", "really", "actually", "thing",
            "things", "遗忘", "忘掉", "忘记", "抹掉", "抹除", "删除", "刚才", "刚刚",
            "上一条", "那条", "那件事", "不再", "记住", "不要", "再提",
        }
    )
    _ANAPHORIC_FORGET_RE = re.compile(
        r"(?:\b(?:just\s+said|previous|earlier|last\s+(?:message|turn|thing)|that\s+(?:fact|detail|thing|note)|what\s+i\s+(?:just\s+)?(?:said|told|mentioned))\b"
        r"|(?:刚才|刚刚|上一条|上一轮|前面那条|前面说的|那件事|那条记录))",
        re.IGNORECASE,
    )

    @classmethod
    def _self_forget_content_keys(cls, text: str) -> set[str]:
        """Deduplicated canonical content stems for orphan `SELF` forget matching."""
        keys: set[str] = set()
        for t in tokenize_mixed(text):
            if t.startswith("~"):
                continue
            low = t.lower()
            if (low.isascii() and len(low) < 3) or (not low.isascii() and len(low) < 2):
                continue
            if low in cls._FORGET_META_STOPWORDS:
                continue
            st = en_light_stem(low) if (len(low) >= 4 and low.isascii() and low.isalpha()) else low
            keys.add(st if st and st not in cls._FORGET_META_STOPWORDS else low)
        return keys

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
        for idx_cb, cb in enumerate(compiled_sbs):
            if cb.op != "new" or not cb.forgets:
                continue
            is_self_only = all(r.strip().upper() in ("SELF", cb.id.upper()) for r in cb.forgets)
            cb_spans = [sp_by_id[sid] for sid in cb.spans if sid in sp_by_id]
            user_txt = " ".join(sp.full_text for sp in cb_spans if sp.role == "user").strip()
            full_cb_txt = " ".join(sp.full_text for sp in cb_spans).strip()
            probe_txt = f"{cb.text} {user_txt}".strip()
            probe_full_txt = f"{cb.text} {full_cb_txt}".strip()
            if not FORGET_DIRECTIVE_GUARD_RE.search(probe_txt):
                continue

            f_min = min((sp.msg_idx for sp in cb_spans), default=None)

            def _is_imm_pred(spans_c: Sequence[Span], cur_f_min: int | None = f_min) -> bool:
                if cur_f_min is None or not spans_c:
                    return False
                if any(sp.role == "user" and sp.msg_idx >= cur_f_min for sp in spans_c):
                    return False
                pre_ms = [sp.msg_idx for sp in spans_c if sp.msg_idx < cur_f_min]
                return bool(pre_ms) and (1 <= cur_f_min - max(pre_ms) <= 2)

            if not is_self_only:
                # Concrete-target forget: check whether the immediately preceding same-session
                # non-standing turn (1 <= gap <= 2) prompted this forget and was left unlisted
                # (e.g. compiler named earlier root standing bio `N35`, omitting preceding `N37`).
                # Never touch co-located sibling blocks sharing a message/span with an already-listed
                # target (or when an already-listed target itself occupies the immediate turn).
                listed_upper = {r.strip().upper() for r in cb.forgets}
                prev_cb_map = {p.id.upper(): p for p in compiled_sbs[:idx_cb]}
                listed_target_spans: list[Span] = []
                for ref_id in listed_upper:
                    if ref_id in prev_cb_map:
                        listed_target_spans.extend(
                            sp_by_id[s] for s in prev_cb_map[ref_id].spans if s in sp_by_id
                        )
                    elif ref_id in self.store.block_by_id:
                        listed_target_spans.extend(
                            self.store.span_by_id[s]
                            for s in self.store.block_by_id[ref_id].spans
                            if s in self.store.span_by_id
                        )
                if _is_imm_pred(listed_target_spans):
                    continue
                listed_msg_keys = {(sp.session_id, sp.msg_idx) for sp in listed_target_spans}
                imm_cands: list[tuple[str, str]] = []
                for prev_cb in reversed(compiled_sbs[:idx_cb]):
                    if (
                        prev_cb.session_id != cb.session_id
                        or prev_cb.forgets
                        or prev_cb.op != "new"
                        or prev_cb.standing
                        or prev_cb.id.upper() in listed_upper
                    ):
                        continue
                    p_spans = [sp_by_id[sid] for sid in prev_cb.spans if sid in sp_by_id]
                    if any((sp.session_id, sp.msg_idx) in listed_msg_keys for sp in p_spans):
                        continue
                    if _is_imm_pred(p_spans):
                        p_txt = " ".join(sp.full_text for sp in p_spans)
                        imm_cands.append((prev_cb.id, f"{prev_cb.text} {p_txt}".strip()))
                for bi in reversed(active_by_sess.get(cb.session_id, [])[-4:]):
                    b = self.store.blocks[bi]
                    if b.standing or b.forgets or b.global_id.upper() in listed_upper:
                        continue
                    b_spans = [
                        self.store.span_by_id[sid]
                        for sid in b.spans
                        if sid in self.store.span_by_id
                    ]
                    if any((sp.session_id, sp.msg_idx) in listed_msg_keys for sp in b_spans):
                        continue
                    if _is_imm_pred(b_spans):
                        span_txt = " ".join(sp.full_text for sp in b_spans)
                        imm_cands.append((b.global_id, f"{b.text} {span_txt}".strip()))
                if not imm_cands:
                    continue
                # Include text of already-listed concrete target(s) in matching context
                target_parts = [probe_txt]
                for ref_id in listed_upper:
                    if ref_id in prev_cb_map:
                        target_parts.append(prev_cb_map[ref_id].text)
                    elif ref_id in self.store.block_by_id:
                        target_parts.append(self.store.block_by_id[ref_id].text)
                aug_probe = " ".join(p for p in target_parts if p).strip()
                probe_keys_c = self._self_forget_content_keys(aug_probe)
                vecs_c = self.encode_fn([probe_txt, aug_probe] + [c[1] for c in imm_cands])
                qv1, qv2 = vecs_c[0], vecs_c[1]
                best_imm: tuple[float, str] | None = None
                for ci, (cid, ctext) in enumerate(imm_cands):
                    cv = vecs_c[ci + 2] if len(vecs_c) > ci + 2 else None
                    cos_c = max(float(cv @ qv1), float(cv @ qv2)) if cv is not None else 0.0
                    ov_c = len(probe_keys_c & self._self_forget_content_keys(ctext))
                    if ov_c >= 1 or cos_c >= 0.35:
                        sc_c = cos_c + 0.18 * ov_c
                        if best_imm is None or sc_c > best_imm[0]:
                            best_imm = (sc_c, cid)
                if best_imm is not None:
                    cb.forgets = list(cb.forgets) + [best_imm[1]]
                    resolved_targets.append(best_imm[1])
                continue

            cand_entries: list[tuple[str, str, int, bool]] = []
            for offset, prev_cb in enumerate(reversed(compiled_sbs[:idx_cb])):
                if prev_cb.session_id != cb.session_id or prev_cb.forgets or prev_cb.op != "new":
                    continue
                p_spans = [sp_by_id[sid] for sid in prev_cb.spans if sid in sp_by_id]
                p_txt = " ".join(sp.full_text for sp in p_spans)
                cand_entries.append(
                    (prev_cb.id, f"{prev_cb.text} {p_txt}".strip(), offset + 1, _is_imm_pred(p_spans))
                )

            base_rank = len(cand_entries)
            for rev_rank, bi in enumerate(reversed(active_by_sess.get(cb.session_id, [])[-8:])):
                b = self.store.blocks[bi]
                b_spans = [self.store.span_by_id[sid] for sid in b.spans if sid in self.store.span_by_id]
                span_txt = " ".join(sp.full_text for sp in b_spans)
                cand_entries.append(
                    (b.global_id, f"{b.text} {span_txt}".strip(), base_rank + rev_rank + 1, _is_imm_pred(b_spans))
                )

            if not cand_entries:
                continue

            probe_toks = self._self_forget_content_keys(probe_txt)
            if not probe_toks and self._ANAPHORIC_FORGET_RE.search(probe_txt):
                imm_cands = [c[0] for c in cand_entries if c[3]]
                target_id = imm_cands[0] if imm_cands else cand_entries[0][0]
                cb.forgets = [target_id]
                resolved_targets.append(target_id)
                continue

            vecs = self.encode_fn([probe_txt, probe_full_txt] + [c[1] for c in cand_entries])
            q_vec, q_full_vec = vecs[0], vecs[1]
            scored: list[tuple[float, int, str, bool]] = []
            for c_i, (cid, ctext, rec_dist, is_imm) in enumerate(cand_entries):
                c_vec = vecs[c_i + 2] if len(vecs) > c_i + 2 else None
                cos = float(c_vec @ q_vec) if c_vec is not None else 0.0
                full_cos = float(c_vec @ q_full_vec) if c_vec is not None else 0.0
                if ro is not None and cid in self.store.block_by_id:
                    bi_m = next((i for i, b in enumerate(self.store.blocks) if b.global_id == cid), None)
                    if bi_m is not None and bi_m < len(ro.v_sbs) and q_vec.shape[0] == ro.v_sbs.shape[1]:
                        cos = max(cos, float(ro.v_sbs[bi_m] @ q_vec))
                        full_cos = max(full_cos, float(ro.v_sbs[bi_m] @ q_full_vec))
                ov = len(probe_toks & self._self_forget_content_keys(ctext))
                eff_cos = max(cos, full_cos) if is_imm else cos
                score = eff_cos + 0.18 * ov + (0.12 if is_imm else 0.0)
                ok = (
                    (ov >= 1 or eff_cos >= 0.30 or (rec_dist == 1 and eff_cos >= 0.18))
                    if is_imm
                    else (ov >= 2 or (ov >= 1 and cos >= 0.35) or cos >= 0.45)
                )
                if ok:
                    scored.append((score, -rec_dist, cid, is_imm))
            if not scored and self._ANAPHORIC_FORGET_RE.search(probe_txt):
                imm_cands = [c[0] for c in cand_entries if c[3]]
                target_id = imm_cands[0] if imm_cands else cand_entries[0][0]
                cb.forgets = [target_id]
                resolved_targets.append(target_id)
                continue
            if scored:
                scored.sort(key=lambda x: (-x[0], -x[1]))
                # Emit ONLY the single highest-scoring target (plus immediate predecessor if distinct)
                # to eliminate collateral multi-block archival on vague cosine overlap.
                picked = [scored[0][2]]
                for _sc, _, cid, is_imm in scored[1:]:
                    if is_imm and cid not in picked:
                        picked.append(cid)
                        break
                cb.forgets = picked
                resolved_targets.extend(picked)
        return resolved_targets
