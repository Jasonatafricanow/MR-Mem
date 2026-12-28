"""Compatibility facade & legacy `tau` isolation shell over `store.py` (L1), `retrieval.py` (D2), and `readout.py` (D3)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from .contract import _COMMON_FORBIDDEN, _RD_EXTRA_FORBIDDEN, CompiledSB, tokenize_mixed
from .readout import build_forget_safe_span_accessor, expand_and_deref_d3
from .retrieval import (
    _RETROSPECTIVE_HORIZON_QUERY_RE,
    SMALL_CORPUS_N_THRESHOLD,
    D2QueryMasks,
    D2RetrievalResult,
    D2ScoringParams,
    SaturatedBM25,
    SimpleBM25,
    TrueSpanIndex,
    _compute_whitened_null_z_detailed,
    _is_substantive_standing_query,
    _robust_null_scale,
    _trimmed_bg_std,
    compute_whitened_null_z,
    dewrap_query,
    hybrid_norm_score,
    retrieve_d2_seeds,
)
from .segmenter import Span
from .store import (
    SpanAssetRef,
    StoredSB,
    TrueSpanStore,
    format_sb_display_text,
    format_sb_index_text,
    format_span_text,
    normalize_span_asset,
)


def _span_has_stripped_quantitative_payload(sp: Span, domain: str) -> bool:
    """True when an assistant span carries code or quantitative measurements contractually stripped from `SB.text`."""
    if sp.kind == "code":
        return True
    pats = _COMMON_FORBIDDEN + (_RD_EXTRA_FORBIDDEN if domain == "rd" else [])
    return any(p.search(sp.full_text) for p, _ in pats)


class TrueSpanReadout(TrueSpanIndex):
    """Backward-compatible facade composing `TrueSpanIndex` (D2) with `readout.expand_and_deref_d3` (D3) and isolated legacy `tau` packer."""

    _format_span_text = staticmethod(format_span_text)
    _format_sb_display_text = staticmethod(format_sb_display_text)
    _format_sb_index_text = staticmethod(format_sb_index_text)

    def _refresh_masks_and_bindings(self, *, rebuild_surface3: bool = True) -> None:
        super()._refresh_masks_and_bindings(rebuild_surface3=rebuild_surface3)
        self.asst_payload_mask = np.array(
            [
                1.0
                if (
                    sp.role == "assistant"
                    and _span_has_stripped_quantitative_payload(sp, self.domain)
                )
                else 0.0
                for sp in self.store.spans
            ],
            dtype=np.float32,
        )

    def _score_query_internal(
        self,
        raw_query: str,
        *,
        use_option_probes: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any] | None]:
        core_q, opt_probes = dewrap_query(raw_query)

        if use_option_probes and opt_probes:
            full_clean = core_q + "\n" + "\n".join(opt_probes)
            texts_to_encode = [core_q, full_clean] + opt_probes
            q_vecs = self.encode_fn(texts_to_encode)
            s_core = hybrid_norm_score(self.v_spans @ q_vecs[0], self.bm_spans.score(core_q))
            sb_core = hybrid_norm_score(self.v_sbs @ q_vecs[0], self.bm_sbs.score(core_q))
            s_full = hybrid_norm_score(self.v_spans @ q_vecs[1], self.bm_spans.score(full_clean))
            sb_full = hybrid_norm_score(self.v_sbs @ q_vecs[1], self.bm_sbs.score(full_clean))
            opt_s = np.max(
                np.stack(
                    [
                        hybrid_norm_score(
                            self.v_spans @ q_vecs[k], self.bm_spans.score(opt_probes[k - 2])
                        )
                        for k in range(2, len(q_vecs))
                    ],
                    axis=0,
                ),
                axis=0,
            )
            opt_sb = np.max(
                np.stack(
                    [
                        hybrid_norm_score(
                            self.v_sbs @ q_vecs[k], self.bm_sbs.score(opt_probes[k - 2])
                        )
                        for k in range(2, len(q_vecs))
                    ],
                    axis=0,
                ),
                axis=0,
            )
            s_rel = 0.30 * s_core + 0.40 * s_full + 0.30 * opt_s
            sb_rel = 0.30 * sb_core + 0.40 * sb_full + 0.30 * opt_sb
        else:
            q_vec = self.encode_fn([core_q])[0]
            s_rel = hybrid_norm_score(self.v_spans @ q_vec, self.bm_spans.score(core_q))
            sb_rel = hybrid_norm_score(self.v_sbs @ q_vec, self.bm_sbs.score(core_q))

        s_rel = s_rel * self.unsealed_span_mask
        self._last_s_rel = s_rel
        s_adm = s_rel * self.admitted_span_mask

        sb_up = np.array(
            [
                max((float(s_adm[si]) for si in sidxs), default=0.0)
                for sidxs in self.bound_sidxs_per_sb
            ],
            dtype=np.float32,
        )
        sb_fused_raw = (0.50 * sb_rel + 0.50 * sb_up) * self.active_sb_mask
        s3_hit = self._match_surface3(core_q, sb_fused_raw)
        sb_fused = sb_fused_raw.copy()

        if s3_hit is not None:
            max_active = float(np.max(sb_fused_raw))
            cohort_floor = 0.87 * max_active
            for bi in s3_hit["member_bis"]:
                if self.active_sb_mask[bi] > 0 and float(sb_fused[bi]) < cohort_floor:
                    sb_fused[bi] = cohort_floor

        s_eff = s_adm.copy()
        for si, p_bis in enumerate(self.parent_sbs_per_span):
            if p_bis and self.unsealed_span_mask[si] > 0:
                p_max = max(float(sb_fused[bi]) for bi in p_bis)
                lifted = 0.52 * p_max + 0.35 * float(s_adm[si])
                if lifted > s_eff[si]:
                    s_eff[si] = lifted
        return sb_fused, s_eff, s3_hit

    def score_query(
        self, raw_query: str, *, use_option_probes: bool = True
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute tombstone-masked `(sb_fused_scores, s_eff_scores)`."""
        sb_fused, s_eff, _ = self._score_query_internal(
            raw_query, use_option_probes=use_option_probes
        )
        return sb_fused, s_eff

    def _match_surface3(self, core_q: str, sb_fused_raw: np.ndarray) -> dict[str, Any] | None:
        """Detect when a query targets a `Surface-3` recurring event cohort rather than a single dominant episode/module."""
        if not self.surface3_groups:
            return None
        term_vals = sorted(
            [
                float(v)
                for bi, v in enumerate(sb_fused_raw)
                if v > 0 and not self.store.blocks[bi].updated_by
            ],
            reverse=True,
        )
        if len(term_vals) < 2 or term_vals[0] <= 1e-8:
            return None
        if (term_vals[0] - term_vals[1]) / term_vals[0] >= 0.18:
            return None

        q_toks = {t for t in tokenize_mixed(core_q) if len(t) >= 2 and not t.startswith("~")}
        q_has_cjk = any("\u4e00" <= c <= "\u9fff" for c in core_q)
        q_vec = self.encode_fn([core_q])[0]
        top6 = set(int(x) for x in np.argsort(-sb_fused_raw)[:6] if sb_fused_raw[x] > 0)

        best_g = None
        best_sc = 0.0
        for g in self.surface3_groups:
            m_vals = sorted(
                [float(sb_fused_raw[bi]) for bi in g["member_bis"] if self.active_sb_mask[bi] > 0],
                reverse=True,
            )
            if len(m_vals) < 2 or m_vals[0] <= 1e-8:
                continue
            if (m_vals[0] - m_vals[1]) / m_vals[0] >= 0.18:
                continue

            g_toks = {t for t in tokenize_mixed(g["desc"]) if len(t) >= 2 and not t.startswith("~")}
            g_has_cjk = any("\u4e00" <= c <= "\u9fff" for c in g["desc"])
            lex_overlap = len(q_toks & g_toks) / max(min(len(g_toks), 3), 1)
            cos_sim = float(g["vec"] @ q_vec)
            member_hits = len(top6 & set(g["member_bis"]))
            same_cjk = q_has_cjk and g_has_cjk
            matched = (
                (lex_overlap >= 0.33) if same_cjk else (lex_overlap >= 0.33 or cos_sim >= 0.82)
            )
            if matched and member_hits >= 2:
                sc = (
                    0.55 * lex_overlap
                    + 0.30 * cos_sim
                    + 0.15 * (member_hits / max(len(g["member_bis"]), 1))
                )
                if sc > best_sc:
                    best_sc = sc
                    best_g = g
        return best_g

    def retrieve_at_tau(
        self,
        sb_fused: np.ndarray,
        s_adm: np.ndarray,
        tau: float,
    ) -> tuple[list[int], list[int], int]:
        """Continuous-tau retrieval with connected `updates` closure, symmetric `contradicts` dual-alive pull & standing-policy exception alert."""
        if len(sb_fused) == 0 or float(np.max(sb_fused)) <= 1e-8:
            return [], [], 0

        max_sb = float(np.max(sb_fused))
        base_sbs = [i for i, v in enumerate(sb_fused) if float(v) >= tau * max_sb and v > 0]
        if not base_sbs:
            base_sbs = [int(np.argmax(sb_fused))]

        id_to_bi = {b.global_id: idx for idx, b in enumerate(self.store.blocks)}
        expanded_sbs = set(base_sbs)

        for bi in list(base_sbs):
            cur = [bi]
            seen_f = {bi}
            while cur:
                nxt: list[int] = []
                for ni in cur:
                    for sid in self.store.blocks[ni].updated_by:
                        s_bi = id_to_bi.get(sid)
                        if (
                            s_bi is not None
                            and self.store.blocks[s_bi].lifecycle == "active"
                            and s_bi not in seen_f
                        ):
                            seen_f.add(s_bi)
                            expanded_sbs.add(s_bi)
                            nxt.append(s_bi)
                cur = nxt

            for cid in self.store.blocks[bi].contradicts + self.store.blocks[bi].contradicted_by:
                c_bi = id_to_bi.get(cid)
                if c_bi is not None and self.store.blocks[c_bi].lifecycle == "active":
                    expanded_sbs.add(c_bi)

            if tau <= 0.94:
                anc = [bi]
                seen_b = {bi}
                while anc:
                    nxt_b: list[int] = []
                    for ni in anc:
                        for uid in self.store.blocks[ni].updates:
                            u_bi = id_to_bi.get(uid)
                            if (
                                u_bi is not None
                                and self.store.blocks[u_bi].lifecycle == "active"
                                and u_bi not in seen_b
                            ):
                                seen_b.add(u_bi)
                                expanded_sbs.add(u_bi)
                                nxt_b.append(u_bi)
                    anc = nxt_b

            if self.store.blocks[bi].standing:
                for cid in self.store.blocks[bi].continued_by:
                    c_bi = id_to_bi.get(cid)
                    if c_bi is not None and self.store.blocks[c_bi].lifecycle == "active":
                        expanded_sbs.add(c_bi)
                if tau <= 0.94:
                    for aid in self.store.blocks[bi].after:
                        a_bi = id_to_bi.get(aid)
                        if a_bi is not None and self.store.blocks[a_bi].lifecycle == "active":
                            expanded_sbs.add(a_bi)
            elif tau <= 0.92:
                gate = 0.80 * tau * max_sb
                for cid in self.store.blocks[bi].continued_by:
                    c_bi = id_to_bi.get(cid)
                    if (
                        c_bi is not None
                        and self.store.blocks[c_bi].lifecycle == "active"
                        and float(sb_fused[c_bi]) >= gate
                    ):
                        expanded_sbs.add(c_bi)

        final_sbs = sorted(expanded_sbs)
        mounted_spans: set[int] = set()
        for bi in final_sbs:
            b_sidxs = self.bound_sidxs_per_sb[bi]
            if not b_sidxs:
                continue
            user_sidxs = [si for si in b_sidxs if self.store.spans[si].role == "user"]
            user_chars = sum(int(self.span_lens[si]) for si in user_sidxs)
            loc_max = max((float(s_adm[si]) for si in b_sidxs), default=0.0)

            if len(b_sidxs) <= 2 or tau < 0.58:
                mounted_spans.update(b_sidxs)
            elif user_chars <= 380 and tau <= 0.88:
                mounted_spans.update(user_sidxs)
                for si in b_sidxs:
                    if si not in mounted_spans and float(s_adm[si]) >= tau * 0.78 * max(
                        loc_max, 1e-6
                    ):
                        mounted_spans.add(si)
            else:
                kept = [si for si in b_sidxs if float(s_adm[si]) >= tau * 0.78 * max(loc_max, 1e-6)]
                if not kept:
                    kept = [max(b_sidxs, key=lambda si: float(s_adm[si]))]
                mounted_spans.update(kept)

        max_s_adm = float(np.max(s_adm)) if len(s_adm) else 0.0
        if max_s_adm > 1e-8:
            for si, val in enumerate(s_adm):
                if val > 0 and float(val) >= tau * max_s_adm:
                    mounted_spans.add(si)

        ordered_spans = sorted(mounted_spans)
        raw_chars = int(sum(int(self.span_lens[si]) for si in ordered_spans))
        sb_chars = sum(len(self.sb_texts[bi]) + 4 for bi in final_sbs)
        return final_sbs, ordered_spans, raw_chars + sb_chars

    def format_readout_at_budget(
        self,
        raw_query: str,
        char_budget: int = 3000,
        *,
        taus: Sequence[float] | None = None,
        use_option_probes: bool = True,
    ) -> dict[str, Any]:
        """Cliff-Aware & 2-Tier Fair Budget Packer with `[CONFLICT_WITH: N<k>]` dual-alive conflict annotations."""
        tau_grid = taus or [
            0.99,
            0.96,
            0.93,
            0.89,
            0.85,
            0.80,
            0.75,
            0.70,
            0.64,
            0.58,
            0.52,
            0.45,
            0.38,
            0.30,
            0.20,
        ]
        sb_fused, s_eff, s3_hit = self._score_query_internal(
            raw_query, use_option_probes=use_option_probes
        )
        if len(sb_fused) == 0 or float(np.max(sb_fused)) <= 1e-8:
            return {"tau": 1.0, "sb_ids": [], "span_ids": [], "chars": 0, "text": ""}

        ranked_active = sorted([float(v) for v in sb_fused if v > 0], reverse=True)
        max_sb = ranked_active[0]
        cliff_tau = 0.70
        for idx in range(min(len(ranked_active) - 1, 5)):
            hi_v, lo_v = ranked_active[idx], ranked_active[idx + 1]
            if (hi_v - lo_v) >= 0.14 * max_sb and (lo_v / max_sb) < 0.86:
                cliff_tau = max(0.75, ((hi_v + lo_v) * 0.5) / max_sb)
                break

        header_cap = int(char_budget * (0.68 if s3_hit else 0.58))

        chosen = self.retrieve_at_tau(sb_fused, s_eff, tau_grid[0])
        chosen_tau = tau_grid[0]
        for tau in tau_grid:
            cand = self.retrieve_at_tau(sb_fused, s_eff, tau)
            hdr_cost = 20 + sum(len(self.sb_texts[bi]) + 22 for bi in cand[0])
            if cand[2] <= char_budget or (tau >= cliff_tau and hdr_cost <= header_cap):
                chosen = cand
                chosen_tau = tau
            else:
                break

        sbs_set = set(chosen[0])
        cand_spans_set = set(chosen[1])

        lines: list[str] = ["[Semantic Index]"]
        if s3_hit:
            s3_bis = s3_hit["member_bis"]
            core_s3_cost = sum(len(self.sb_texts[bi]) + 22 for bi in s3_bis)
            union_cost = sum(len(self.sb_texts[bi]) + 22 for bi in (sbs_set | set(s3_bis)))
            if union_cost <= int(char_budget * 0.72):
                lines.append(
                    f"# Surface-3 [{s3_hit['label']}]: {len(s3_bis)} active recurring episodes"
                )
                sbs_set.update(s3_bis)
                for bi in s3_bis:
                    cand_spans_set.update(self.bound_sidxs_per_sb[bi])
            elif core_s3_cost <= int(char_budget * 0.72):
                lines.append(
                    f"# Surface-3 [{s3_hit['label']}]: {len(s3_bis)} active recurring episodes"
                )
                anchors = [
                    bi
                    for bi in sorted(sbs_set, key=lambda b: -float(sb_fused[b]))
                    if bi not in s3_bis
                ]
                kept_sbs = set(s3_bis)
                cur_cost = core_s3_cost
                for bi in anchors:
                    c_bi = len(self.sb_texts[bi]) + 22
                    if cur_cost + c_bi <= int(char_budget * 0.72):
                        kept_sbs.add(bi)
                        cur_cost += c_bi
                sbs_set = kept_sbs
                cand_spans_set = {si for bi in sbs_set for si in self.bound_sidxs_per_sb[bi]}

        sbs_i = sorted(sbs_set)
        admitted_gids = {self.store.blocks[bi].global_id for bi in sbs_i}
        for bi in sbs_i:
            blk = self.store.blocks[bi]
            upd_note = f" (updated by {', '.join(blk.updated_by)})" if blk.updated_by else ""
            cf_peers = [
                cid
                for cid in dict.fromkeys(blk.contradicts + blk.contradicted_by)
                if cid in admitted_gids
                or (
                    cid in self.store.block_by_id
                    and self.store.block_by_id[cid].lifecycle == "active"
                )
            ]
            cf_note = f" [CONFLICT_WITH: {', '.join(cf_peers)}]" if cf_peers else ""
            fc_note = f" [{','.join(blk.facets)}]" if blk.facets else ""
            lines.append(f"- {blk.global_id}{upd_note}{cf_note}{fc_note}: {self.sb_texts[bi]}")

        lines.append("\n[Source Spans]")
        used_c = sum(len(x) + 1 for x in lines)

        terminal_bis = sorted(
            [bi for bi in sbs_i if not self.store.blocks[bi].updated_by],
            key=lambda b: -float(sb_fused[b]),
        )
        ancestor_bis = sorted(
            [
                bi
                for bi in sbs_i
                if self.store.blocks[bi].updated_by and float(sb_fused[bi]) >= 0.74 * max_sb
            ],
            key=lambda b: -float(sb_fused[b]),
        )
        terminal_span_set = {si for bi in terminal_bis for si in self.bound_sidxs_per_sb[bi]}
        admitted_bound_span_set = {si for bi in sbs_i for si in self.bound_sidxs_per_sb[bi]}

        def pack_score(si: int) -> float:
            comp_bonus = (
                0.08
                if (
                    s3_hit is None
                    and si in admitted_bound_span_set
                    and self.asst_payload_mask[si] > 0
                )
                else 0.0
            )
            return float(s_eff[si]) + comp_bonus

        ordered_queue: list[int] = []
        queued_set: set[int] = set()
        for bi in terminal_bis + ancestor_bis:
            b_sidxs = [
                si for si in self.bound_sidxs_per_sb[bi] if si in cand_spans_set
            ] or self.bound_sidxs_per_sb[bi]
            if b_sidxs:
                top_si = max(b_sidxs, key=pack_score)
                if top_si not in queued_set:
                    ordered_queue.append(top_si)
                    queued_set.add(top_si)

        rest_spans = sorted(
            [si for si in cand_spans_set if si not in queued_set],
            key=lambda si: -(pack_score(si) + (0.08 if si in terminal_span_set else 0.0)),
        )
        ordered_queue.extend(rest_spans)

        if self.raw_fallback and hasattr(self, "_last_s_rel") and len(self._last_s_rel) > 0:
            s_raw = self._last_s_rel
            max_raw = float(np.max(s_raw))
            if max_raw > 1e-8:
                raw_floor = max(0.58, 0.86 * max_raw)
                fallback_cands = sorted(
                    [
                        si
                        for si in range(len(s_raw))
                        if si not in queued_set
                        and si not in cand_spans_set
                        and self.unsealed_span_mask[si] > 0
                        and float(s_raw[si]) >= raw_floor
                    ],
                    key=lambda si: -float(s_raw[si]),
                )[:3]
                ordered_queue.extend(fallback_cands)

        kept_spans: list[int] = []
        for si in ordered_queue:
            ln_len = len(f"- [{self.store.spans[si].span_id}] {self.span_texts[si]}") + 1
            if used_c + ln_len <= char_budget or not kept_spans:
                kept_spans.append(si)
                used_c += ln_len

        spans_i = sorted(kept_spans)
        for si in spans_i:
            sp = self.store.spans[si]
            lines.append(f"- [{sp.span_id}] {self.span_texts[si]}")
        text = "\n".join(lines)
        return {
            "tau": chosen_tau,
            "sb_ids": [self.store.blocks[bi].global_id for bi in sbs_i],
            "span_ids": [self.store.spans[si].span_id for si in spans_i],
            "chars": len(text),
            "text": text,
        }

    def retrieve_pure_mechanism(
        self, raw_query: str, *,
        z_sig: float = 3.5, z_span_or: float | None = 5.0, z_dir_or: float | None = 4.5,
        sup_deref_z: float | None = 1.8, raw_fallback_z: float | None = 5.3,
        dag_hop2_z: float | None = 2.1, s3_struct_min_seeds: int | None = None,
        stage_d_siblings: dict[int, set[int]] | None = None, stage_d_z: float | None = None,
        enable_surface3: bool = False, allow_fallback_argmax: bool = False,
        enable_hot_tail: bool = True, small_corpus_min_cos: float = 0.50,
        active_sb_mask: np.ndarray | None = None, visible_span_mask: np.ndarray | None = None,
        sb_full_visible_mask: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Compose D2 (`retrieval.retrieve_d2_seeds`) -> D3 (`readout.expand_and_deref_d3`)."""
        d2_res = retrieve_d2_seeds(
            self, raw_query,
            params=D2ScoringParams(z_sig, z_span_or, z_dir_or, allow_fallback_argmax, enable_hot_tail, small_corpus_min_cos),
            masks=D2QueryMasks(active_sb_mask, visible_span_mask, sb_full_visible_mask),
        )
        return expand_and_deref_d3(
            self.store, self, d2_res,
            sup_deref_z=sup_deref_z, raw_fallback_z=raw_fallback_z, dag_hop2_z=dag_hop2_z,
            s3_struct_min_seeds=s3_struct_min_seeds, stage_d_siblings=stage_d_siblings,
            stage_d_z=stage_d_z, enable_surface3=enable_surface3, enable_hot_tail=enable_hot_tail,
        )


__all__ = [
    "CompiledSB", "D2QueryMasks", "D2RetrievalResult", "D2ScoringParams",
    "SMALL_CORPUS_N_THRESHOLD", "SaturatedBM25", "SimpleBM25", "Span", "SpanAssetRef",
    "StoredSB", "TrueSpanIndex", "TrueSpanReadout", "TrueSpanStore",
    "_RETROSPECTIVE_HORIZON_QUERY_RE", "_compute_whitened_null_z_detailed",
    "_is_substantive_standing_query", "_robust_null_scale",
    "_span_has_stripped_quantitative_payload", "_trimmed_bg_std",
    "build_forget_safe_span_accessor", "compute_whitened_null_z", "dewrap_query",
    "expand_and_deref_d3", "hybrid_norm_score", "normalize_span_asset",
    "retrieve_d2_seeds", "tokenize_mixed",
]
