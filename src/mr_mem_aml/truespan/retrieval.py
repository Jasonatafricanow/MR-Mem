"""D2 Retrieval & Incremental Indexing (`SimpleBM25`, `SaturatedBM25`, Whitened Null-Z, `TrueSpanIndex`, `retrieve_d2_seeds`)."""

from __future__ import annotations

import ast
import math
import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .contract import (
    en_light_stem,
    resolve_compile_profile,
    tokenize_mixed,
)
from .store import (
    TrueSpanStore,
    format_sb_display_text,
    format_sb_index_text,
    format_span_text,
)

_PURE_GREETING_QUERY_RE = re.compile(
    r"^(?:hi|hello|hey|yo|sup|good\s+(?:morning|afternoon|evening|night)|"
    r"morning|thanks|thank\s+you|thx|ok|okay|got\s+it|sure|bye|goodbye|"
    r"早安|早上好|早呀|你好|您好|哈喽|嗨|晚安|谢谢|感谢|好的|收到|明白|没问题|哈哈+|呵呵+|嗯+)"
    r"[呀啊呢哦吧嘛啦,!.，。！？~\s]*$",
    re.IGNORECASE,
)


def _is_substantive_standing_query(core_q: str) -> bool:
    """CJK-aware non-greeting check for Tier-2 standing semantic wakeup."""
    s = (core_q or "").strip()
    if not s or _PURE_GREETING_QUERY_RE.match(s):
        return False
    cjk_cnt = sum(1 for ch in s if "\u4e00" <= ch <= "\u9fff")
    return cjk_cnt >= 4 or len(s) >= 6


class SimpleBM25:
    """Zero-dependency Okapi BM25 over prose, technical identifiers, and CJK tokens with O(Delta) incremental update support."""

    def __init__(self, docs: Sequence[str], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.n = 0
        self.doc_tfs: list[Counter[str]] = []
        self.doc_lens: list[int] = []
        self.df: Counter[str] = Counter()
        self._postings: dict[str, dict[int, int]] = {}
        self._denom_base: list[float] = []
        self._total_len = 0
        self.avgdl = 0.0
        self.idf: dict[str, float] = {}
        if docs:
            self.append_docs(docs)

    def _tokenize_doc(self, text: str) -> list[str]:
        return tokenize_mixed(text)

    def _max_df_cutoff(self) -> int | None:
        return None

    def _recompute_idf(self) -> None:
        self.avgdl = self._total_len / max(self.n, 1)
        eff_avgdl = max(self.avgdl, 1e-6)
        k1, b = self.k1, self.b
        self._denom_base = [k1 * (1.0 - b + b * dl / eff_avgdl) for dl in self.doc_lens]
        max_df = self._max_df_cutoff()
        self.idf = {
            w: math.log(1.0 + (self.n - freq + 0.5) / (freq + 0.5))
            for w, freq in self.df.items()
            if freq > 0 and (max_df is None or freq <= max_df)
        }

    def append_docs(self, new_docs: Sequence[str]) -> None:
        if not new_docs:
            return
        prev_n = self.n
        touched_words: set[str] = set()
        new_dls: list[int] = []
        for d in new_docs:
            idx = self.n
            toks = self._tokenize_doc(d)
            tf = Counter(toks)
            self.doc_tfs.append(tf)
            dl = sum(1 for t in toks if not t.startswith("~"))
            self.doc_lens.append(dl)
            new_dls.append(dl)
            self._total_len += dl
            self.n += 1
            for w, freq in tf.items():
                self.df[w] += 1
                touched_words.add(w)
                post = self._postings.get(w)
                if post is None:
                    self._postings[w] = {idx: freq}
                else:
                    post[idx] = freq
        inc_count = getattr(self, "_inc_since_recompute", 0) + len(new_docs)
        if prev_n >= 64 and len(new_docs) <= max(4, prev_n // 50) and inc_count < 32:
            self._inc_since_recompute = inc_count
            self.avgdl = self._total_len / max(self.n, 1)
            eff_avgdl = max(self.avgdl, 1e-6)
            k1, b = self.k1, self.b
            for dl in new_dls:
                self._denom_base.append(k1 * (1.0 - b + b * dl / eff_avgdl))
            max_df = self._max_df_cutoff()
            for w in touched_words:
                freq = self.df.get(w, 0)
                if freq > 0 and (max_df is None or freq <= max_df):
                    self.idf[w] = math.log(1.0 + (self.n - freq + 0.5) / (freq + 0.5))
                else:
                    self.idf.pop(w, None)
        else:
            self._inc_since_recompute = 0
            self._recompute_idf()

    def replace_doc(self, idx: int, new_doc: str) -> None:
        old_tf = self.doc_tfs[idx]
        old_dl = self.doc_lens[idx]
        for w in old_tf:
            self.df[w] -= 1
            if self.df[w] <= 0:
                del self.df[w]
            post = self._postings.get(w)
            if post is not None:
                post.pop(idx, None)
                if not post:
                    del self._postings[w]
        toks = self._tokenize_doc(new_doc)
        new_tf = Counter(toks)
        new_dl = sum(1 for t in toks if not t.startswith("~"))
        self.doc_tfs[idx] = new_tf
        self.doc_lens[idx] = new_dl
        self._total_len += new_dl - old_dl
        for w, freq in new_tf.items():
            self.df[w] += 1
            post = self._postings.get(w)
            if post is None:
                self._postings[w] = {idx: freq}
            else:
                post[idx] = freq
        self._recompute_idf()

    def _score_query(self, query: str, *, dedup_query: bool) -> np.ndarray:
        scores = np.zeros(self.n, dtype=np.float32)
        if self.n == 0:
            return scores
        q_toks = [t for t in tokenize_mixed(query) if t in self.idf]
        if not q_toks:
            return scores
        q_iter = list(dict.fromkeys(q_toks)) if dedup_query else q_toks
        acc: dict[int, float] = {}
        k1_plus_1 = self.k1 + 1.0
        denom_base = self._denom_base
        postings = self._postings
        idf = self.idf
        exact_by_stem: dict[str, set[int]] = {}
        for tok in q_iter:
            if tok.startswith("~"):
                continue
            post = postings.get(tok)
            if not post:
                continue
            idf_t = idf[tok]
            if idf_t == 0.0:
                continue
            stem_k = (
                f"~{st}"
                if (len(tok) >= 4 and tok.isascii() and tok.isalpha() and (st := en_light_stem(tok)))
                else None
            )
            hit_set = exact_by_stem.setdefault(stem_k, set()) if stem_k else None
            for idx, freq in post.items():
                acc[idx] = acc.get(idx, 0.0) + idf_t * (freq * k1_plus_1) / (freq + denom_base[idx])
                if hit_set is not None:
                    hit_set.add(idx)
        for tok in q_iter:
            if not tok.startswith("~"):
                continue
            post = postings.get(tok)
            if not post:
                continue
            idf_t = idf[tok]
            if idf_t == 0.0:
                continue
            covered = exact_by_stem.get(tok)
            for idx, freq in post.items():
                if covered and idx in covered:
                    continue
                acc[idx] = (
                    acc.get(idx, 0.0)
                    + 0.85 * idf_t * (freq * k1_plus_1) / (freq + denom_base[idx])
                )
        for idx, val in acc.items():
            scores[idx] = val
        return scores

    def score(self, query: str) -> np.ndarray:
        return self._score_query(query, dedup_query=False)


class SaturatedBM25(SimpleBM25):
    """Specificity-filtered Okapi BM25 (`df <= max_df_ratio * N` for `N >= 50`) exposing uncompressed
    `raw_score(query)` for whitened two-channel null Z-score standardization."""

    def __init__(
        self,
        docs: Sequence[str],
        k1: float = 1.5,
        b: float = 0.75,
        k_sat: float = 7.0,
        max_df_ratio: float = 0.08,
    ):
        self.k_sat = k_sat
        self.max_df_ratio = max_df_ratio
        super().__init__(docs, k1=k1, b=b)

    def _tokenize_doc(self, text: str) -> list[str]:
        return [t for t in tokenize_mixed(text) if len(t) >= 2]

    def _max_df_cutoff(self) -> int | None:
        return max(3, int(self.max_df_ratio * self.n)) if self.n >= 50 else None

    def raw_score(self, query: str) -> np.ndarray:
        return self._score_query(query, dedup_query=True)

    def score(self, query: str) -> np.ndarray:
        raw = self.raw_score(query)
        return (raw / (raw + self.k_sat)).astype(np.float32)


SMALL_CORPUS_N_THRESHOLD: int = 150


def _robust_null_scale(
    vals: np.ndarray,
    *,
    right_tail_ratio_trigger: float = 1.15,
    min_ratio_to_mad: float = 0.72,
) -> float:
    """Estimate background null scale resilient to multi-block right-tail inflation."""
    med = float(np.median(vals))
    two_mad = float(np.median(np.abs(vals - med))) * 1.4826
    left_diffs = med - vals[vals <= med]
    if len(left_diffs) < 4:
        return two_mad + 1e-6
    left_mad = float(np.median(left_diffs)) * 1.4826
    if two_mad / max(left_mad, 1e-6) <= right_tail_ratio_trigger:
        return two_mad + 1e-6
    clamped = min(two_mad, max(left_mad, min_ratio_to_mad * two_mad))
    return clamped + 1e-6


def _trimmed_bg_std(vals: np.ndarray, *, upper_quantile: float = 0.85) -> float:
    """Estimate background standard deviation using the lower bulk to prevent right-tail blowup."""
    if len(vals) < 10 or upper_quantile >= 1.0:
        return float(np.std(vals))
    cutoff = float(np.quantile(vals, upper_quantile))
    bg = vals[vals <= cutoff]
    return float(np.std(bg)) if len(bg) >= 4 else float(np.std(vals))


def _compute_whitened_null_z_detailed(
    c_iso: np.ndarray,
    b_raw: np.ndarray,
    valid_mask: np.ndarray,
    *,
    c_raw: np.ndarray | None = None,
    w_c: float = 0.60,
    w_b: float = 0.40,
    b_floor: float = 4.0,
    silent_zb_lo: float = 0.25,
    silent_zb_hi: float = 0.85,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Whitened corpus-null Z-score returning `(z_joint, zc_null, max_zb)`."""
    valid = valid_mask > 0
    n_valid = int(np.sum(valid))
    if n_valid == 0:
        neg = np.full(len(c_iso), -999.0, dtype=np.float32)
        return neg, neg, 0.0

    cv = c_iso[valid]
    med_c = float(np.median(cv))
    scale_c = _robust_null_scale(cv, right_tail_ratio_trigger=1.15, min_ratio_to_mad=0.72)
    zc = (c_iso - med_c) / scale_c
    if c_raw is not None and len(c_raw) == len(c_iso):
        crv = c_raw[valid]
        med_cr = float(np.median(crv))
        scale_cr = _robust_null_scale(crv, right_tail_ratio_trigger=1.15, min_ratio_to_mad=0.72)
        zc_raw = (c_raw - med_cr) / scale_cr
        zc = np.where(zc > 0.0, np.minimum(zc, zc_raw), zc)
    zc_out = np.where(valid, zc, -999.0).astype(np.float32)

    bv = b_raw[valid]
    b_max = float(np.max(bv)) if len(bv) else 0.0
    mu_b = float(np.mean(bv))
    eff_b_floor = float(b_floor)
    if eff_b_floor > 0.0 and n_valid < SMALL_CORPUS_N_THRESHOLD:
        eff_b_floor = max(
            1.0,
            eff_b_floor * (math.log(max(n_valid, 2)) / math.log(float(SMALL_CORPUS_N_THRESHOLD))),
        )
    sd_b = max(float(np.std(bv)), eff_b_floor)
    zb = (b_raw - mu_b) / sd_b
    max_zb = float(np.max(zb[valid])) if b_max > 1e-8 else 0.0

    if b_max <= 1e-8 or max_zb <= silent_zb_lo:
        alpha_b = 0.0
    elif max_zb >= silent_zb_hi:
        alpha_b = 1.0
    else:
        alpha_b = (max_zb - silent_zb_lo) / max(silent_zb_hi - silent_zb_lo, 1e-6)

    if alpha_b <= 0.0:
        return zc_out, zc_out, max_zb

    eff_wb = float(w_b) * alpha_b
    eff_wc = 1.0 - eff_wb
    zcv, zbv = zc[valid], zb[valid]
    if float(np.std(zbv)) > 1e-5 and float(np.std(zcv)) > 1e-5 and len(zcv) >= 4:
        corr_val = float(np.corrcoef(zcv, zbv)[0, 1])
        rho = max(0.0, corr_val) if not math.isnan(corr_val) else 0.0
    else:
        rho = 0.0

    denom = math.sqrt(eff_wc * eff_wc + eff_wb * eff_wb + 2.0 * eff_wc * eff_wb * rho)
    zj = (eff_wc * zc + eff_wb * zb) / denom
    zjv = zj[valid]
    med_j = float(np.median(zjv))
    bg_std = _trimmed_bg_std(zjv, upper_quantile=0.85)
    mad_j = max(float(np.median(np.abs(zjv - med_j))) * 1.4826, 0.5 * bg_std, 1e-4)
    z_out = np.where(valid, (zj - med_j) / mad_j, -999.0).astype(np.float32)
    return z_out, zc_out, max_zb


def compute_whitened_null_z(
    c_iso: np.ndarray,
    b_raw: np.ndarray,
    valid_mask: np.ndarray,
    *,
    w_c: float = 0.60,
    w_b: float = 0.40,
    b_floor: float = 4.0,
) -> np.ndarray:
    """Stouffer's Whitened Two-Channel Corpus-Null Z-Score with silent-BM25 & right-tail protection."""
    z_out, _, _ = _compute_whitened_null_z_detailed(
        c_iso, b_raw, valid_mask, w_c=w_c, w_b=w_b, b_floor=b_floor
    )
    return z_out


def hybrid_norm_score(dense_sim: np.ndarray, bm25_raw: np.ndarray) -> np.ndarray:
    """Steep-slope continuous hybrid relevance in [0, 1] (Dense + BM25 + RRF rank separation)."""
    n = len(dense_sim)
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    d_pos = np.maximum(dense_sim.astype(np.float32), 0.0)
    b_max = float(np.max(bm25_raw)) if np.max(bm25_raw) > 0 else 1.0
    b_norm = (bm25_raw / b_max).astype(np.float32)
    d_order = np.argsort(-d_pos)
    b_order = np.argsort(-bm25_raw)
    d_rank = np.empty_like(d_order)
    b_rank = np.empty_like(b_order)
    d_rank[d_order] = np.arange(n)
    b_rank[b_order] = np.arange(n)
    rrf = ((1.0 / (25.0 + d_rank) + 0.75 / (25.0 + b_rank)) / (1.75 / 25.0)).astype(np.float32)
    return 0.55 * d_pos + 0.25 * b_norm + 0.20 * rrf


def dewrap_query(raw_query: str) -> tuple[str, list[str]]:
    """Strip outer dict/JSON wrappers and separate multiple-choice `Options:` blocks into `(core_query, option_probes)`."""
    q = (raw_query or "").strip()
    opt_lines: list[str] = []
    if "\nOptions:\n" in q:
        head, tail = q.split("\nOptions:\n", 1)
        q = head.strip()
        cur_opt: list[str] = []
        base_indent: int | None = None
        for ln in tail.splitlines():
            stripped = ln.lstrip(" \t")
            indent = len(ln) - len(stripped)
            if stripped.startswith("-") and (base_indent is None or indent == base_indent):
                if base_indent is None:
                    base_indent = indent
                if cur_opt:
                    opt_lines.append("\n".join(cur_opt).strip())
                body = stripped[1:]
                if body.startswith(" "):
                    body = body[1:]
                cur_opt = [body]
            elif cur_opt:
                cur_opt.append(ln)
        if cur_opt:
            opt_lines.append("\n".join(cur_opt).strip())
        opt_lines = [o for o in opt_lines if o]
    elif "\nOption (" in q:
        parts = re.split(r"\nOption \([a-dA-D]\):?", q)
        q = parts[0].strip()
        opt_lines = [p.strip() for p in parts[1:] if p.strip()]

    if q.startswith("{") and "content" in q:
        try:
            parsed = ast.literal_eval(q)
            if isinstance(parsed, dict) and "content" in parsed:
                q = str(parsed["content"]).strip()
        except (ValueError, SyntaxError):
            m = re.search(r"['\"]content['\"]\s*:\s*(['\"])(.*?)\1\s*\}?$", q, re.DOTALL)
            if m:
                q = m.group(2).strip()
    return q, opt_lines


class TrueSpanIndex:
    """Mutable D2 vector, isotropic-centered, BM25, bidirectional binding & mask index over a ``TrueSpanStore``."""

    _format_span_text = staticmethod(format_span_text)
    _format_sb_display_text = staticmethod(format_sb_display_text)
    _format_sb_index_text = staticmethod(format_sb_index_text)

    def __init__(
        self,
        store: TrueSpanStore,
        encode_fn: Callable[[list[str]], np.ndarray],
        *,
        domain: str | None = None,
        compile_profile: str | None = None,
        raw_fallback: bool | None = None,
        precomputed_v_spans: np.ndarray | None = None,
        precomputed_v_sbs: np.ndarray | None = None,
    ):
        self.store = store
        self.encode_fn = encode_fn
        self.compile_profile = resolve_compile_profile(compile_profile, domain=(domain or "chat"))
        self.domain = domain or ("rd" if self.compile_profile == "work" else "chat")
        self.raw_fallback = (
            (self.compile_profile == "work") if raw_fallback is None else bool(raw_fallback)
        )
        self._full_build(
            precomputed_v_spans=precomputed_v_spans, precomputed_v_sbs=precomputed_v_sbs
        )

    def _recompute_isotropic_projections(self) -> None:
        if len(self.v_spans) > 0:
            self.corpus_mean_vec = np.mean(self.v_spans, axis=0, keepdims=True).astype(np.float32)
            sp_c = self.v_spans - self.corpus_mean_vec
            self.v_spans_iso = (
                sp_c / (np.linalg.norm(sp_c, axis=1, keepdims=True) + 1e-12)
            ).astype(np.float32)
        else:
            self.corpus_mean_vec = np.zeros((1, 1), dtype=np.float32)
            self.v_spans_iso = self.v_spans
        if len(self.v_sbs) > 0 and self.v_sbs.shape[1] == self.corpus_mean_vec.shape[1]:
            sb_c = self.v_sbs - self.corpus_mean_vec
            self.v_sbs_iso = (sb_c / (np.linalg.norm(sb_c, axis=1, keepdims=True) + 1e-12)).astype(
                np.float32
            )
        else:
            self.v_sbs_iso = self.v_sbs

    def _refresh_masks_and_bindings(self) -> None:
        store = self.store
        self.span_id_to_idx = {sp.span_id: i for i, sp in enumerate(store.spans)}
        self.sb_id_to_idx = {b.global_id: i for i, b in enumerate(store.blocks)}
        self.span_lens = np.array([len(t) for t in self.span_texts], dtype=np.int32)
        self.active_sb_mask = np.array(
            [1.0 if b.lifecycle == "active" else 0.0 for b in store.blocks], dtype=np.float32
        )
        any_bound_sids = {sid for b in store.blocks for sid in b.spans}
        noop_sids = getattr(store, "noop_span_ids", set())
        max_compiled_msg_by_sess: dict[str, int] = {}
        for sid_c in any_bound_sids | set(noop_sids):
            sp_c = store.span_by_id.get(sid_c)
            if sp_c is not None:
                prev_m = max_compiled_msg_by_sess.get(sp_c.session_id, -1)
                if sp_c.msg_idx > prev_m:
                    max_compiled_msg_by_sess[sp_c.session_id] = sp_c.msg_idx
        self.admitted_span_mask = np.array(
            [
                0.0
                if (
                    sp.span_id in store.sealed_span_ids
                    or sp.span_id in noop_sids
                    or sp.role == "assistant"
                )
                else 1.0
                for sp in store.spans
            ],
            dtype=np.float32,
        )
        self.unsealed_span_mask = np.array(
            [
                0.0 if (sp.span_id in store.sealed_span_ids or sp.span_id in noop_sids) else 1.0
                for sp in store.spans
            ],
            dtype=np.float32,
        )
        mature_store = len(store.blocks) >= 24
        self.pending_span_mask = np.array(
            [
                1.0
                if (
                    sp.span_id not in store.sealed_span_ids
                    and sp.span_id not in noop_sids
                    and sp.span_id not in any_bound_sids
                    and (
                        sp.msg_idx > max_compiled_msg_by_sess.get(sp.session_id, -1)
                        or (not mature_store and sp.role != "assistant")
                    )
                )
                else 0.0
                for sp in store.spans
            ],
            dtype=np.float32,
        )
        self.bound_sidxs_per_sb: list[list[int]] = [
            [
                self.span_id_to_idx[sid]
                for sid in b.spans
                if sid in self.span_id_to_idx and sid not in store.sealed_span_ids
            ]
            for b in store.blocks
        ]
        self.bound_user_sidxs_per_sb: list[list[int]] = [
            [
                si
                for si in sidxs
                if store.spans[si].span_id not in noop_sids
                and store.spans[si].role != "assistant"
            ]
            for sidxs in self.bound_sidxs_per_sb
        ]
        asst_sidxs_by_turn: dict[tuple[str, int], list[int]] = {}
        for si, sp in enumerate(store.spans):
            if (
                sp.role == "assistant"
                and sp.span_id not in store.sealed_span_ids
                and sp.span_id not in noop_sids
            ):
                asst_sidxs_by_turn.setdefault((sp.session_id, sp.msg_idx), []).append(si)
        active_sbs_by_asst_turn: dict[tuple[str, int], set[int]] = {}
        for bi, b in enumerate(store.blocks):
            if b.lifecycle != "active":
                continue
            for si in self.bound_sidxs_per_sb[bi]:
                sp = store.spans[si]
                if sp.role == "assistant" and sp.span_id not in noop_sids:
                    active_sbs_by_asst_turn.setdefault((sp.session_id, sp.msg_idx), set()).add(bi)
        self.subordinate_asst_sidxs_per_sb: list[list[int]] = [[] for _ in store.blocks]
        for bi, b in enumerate(store.blocks):
            if b.lifecycle != "active":
                continue
            sub_set: set[int] = set()
            bound_asst_turns: set[tuple[str, int]] = set()
            bound_user_turns: set[tuple[str, int]] = set()
            for si in self.bound_sidxs_per_sb[bi]:
                sp = store.spans[si]
                if sp.span_id in noop_sids:
                    continue
                if sp.role == "assistant":
                    sub_set.add(si)
                    bound_asst_turns.add((sp.session_id, sp.msg_idx))
                else:
                    bound_user_turns.add((sp.session_id, sp.msg_idx))
            for turn_key in bound_asst_turns:
                sub_set.update(asst_sidxs_by_turn.get(turn_key, ()))
            for sess_u, m_u in bound_user_turns:
                reply_turn = (sess_u, m_u + 1)
                owners = active_sbs_by_asst_turn.get(reply_turn)
                if not owners or owners == {bi}:
                    sub_set.update(asst_sidxs_by_turn.get(reply_turn, ()))
            if sub_set:
                self.subordinate_asst_sidxs_per_sb[bi] = sorted(sub_set)
        self.parent_sbs_per_span: list[list[int]] = [[] for _ in store.spans]
        for bi, b in enumerate(store.blocks):
            if b.lifecycle == "active":
                for si in self.bound_sidxs_per_sb[bi]:
                    self.parent_sbs_per_span[si].append(bi)

        self._synced_span_count = len(store.spans)
        self._synced_sb_count = len(store.blocks)
        self._synced_sb_index_texts = list(self.sb_index_texts)
        self._synced_sealed_ids = set(store.sealed_span_ids)

    def _full_build(
        self,
        *,
        precomputed_v_spans: np.ndarray | None = None,
        precomputed_v_sbs: np.ndarray | None = None,
    ) -> None:
        store = self.store
        self.span_texts = [self._format_span_text(sp) for sp in store.spans]
        self.sb_texts = [self._format_sb_display_text(b) for b in store.blocks]
        self.sb_index_texts = [self._format_sb_index_text(b) for b in store.blocks]

        if precomputed_v_spans is not None and len(precomputed_v_spans) == len(self.span_texts):
            self.v_spans = precomputed_v_spans.astype(np.float32, copy=False)
        else:
            self.v_spans = (
                self.encode_fn(self.span_texts)
                if self.span_texts
                else np.zeros((0, 1), dtype=np.float32)
            )
        self.bm_spans = SimpleBM25(self.span_texts)
        self.sat_bm_spans = SaturatedBM25(self.span_texts, k_sat=7.5)

        if precomputed_v_sbs is not None and len(precomputed_v_sbs) == len(self.sb_index_texts):
            self.v_sbs = precomputed_v_sbs.astype(np.float32, copy=False)
        else:
            self.v_sbs = (
                self.encode_fn(self.sb_index_texts)
                if self.sb_index_texts
                else np.zeros((0, 1), dtype=np.float32)
            )
        self.bm_sbs = SimpleBM25(self.sb_index_texts)
        self.sat_bm_sbs = SaturatedBM25(self.sb_index_texts, k_sat=6.0)

        self._recompute_isotropic_projections()
        self._refresh_masks_and_bindings()

    def sync_incremental(self) -> dict[str, Any]:
        """O(Delta) Hot-Start Incremental Vector & BM25 Synchronization."""
        store = self.store
        old_n_sp = getattr(self, "_synced_span_count", 0)
        old_n_sb = getattr(self, "_synced_sb_count", 0)
        if len(store.spans) < old_n_sp or len(store.blocks) < old_n_sb:
            self._full_build()
            return {
                "mode": "full_rebuild",
                "encoded_spans": len(store.spans),
                "encoded_sbs": len(store.blocks),
            }

        delta_sp = len(store.spans) - old_n_sp
        if delta_sp > 0:
            new_sp_texts = [self._format_span_text(sp) for sp in store.spans[old_n_sp:]]
            self.span_texts.extend(new_sp_texts)
            new_v_sp = self.encode_fn(new_sp_texts).astype(np.float32, copy=False)
            self.v_spans = new_v_sp if old_n_sp == 0 else np.vstack([self.v_spans, new_v_sp])
            self.bm_spans.append_docs(new_sp_texts)
            self.sat_bm_spans.append_docs(new_sp_texts)

        dirty_existing_bis: list[int] = []
        for bi in range(old_n_sb):
            b = store.blocks[bi]
            new_disp = self._format_sb_display_text(b)
            new_idx_txt = self._format_sb_index_text(b)
            self.sb_texts[bi] = new_disp
            if new_idx_txt != self._synced_sb_index_texts[bi]:
                self.sb_index_texts[bi] = new_idx_txt
                dirty_existing_bis.append(bi)
                self.bm_sbs.replace_doc(bi, new_idx_txt)
                self.sat_bm_sbs.replace_doc(bi, new_idx_txt)

        delta_sb = len(store.blocks) - old_n_sb
        new_sb_idx_texts: list[str] = []
        if delta_sb > 0:
            for b in store.blocks[old_n_sb:]:
                self.sb_texts.append(self._format_sb_display_text(b))
                new_sb_idx_texts.append(self._format_sb_index_text(b))
            self.sb_index_texts.extend(new_sb_idx_texts)
            self.bm_sbs.append_docs(new_sb_idx_texts)
            self.sat_bm_sbs.append_docs(new_sb_idx_texts)

        to_encode_sb_texts = [
            self.sb_index_texts[bi] for bi in dirty_existing_bis
        ] + new_sb_idx_texts
        if to_encode_sb_texts:
            enc_sb_vecs = self.encode_fn(to_encode_sb_texts).astype(np.float32, copy=False)
            for offset, bi in enumerate(dirty_existing_bis):
                self.v_sbs[bi] = enc_sb_vecs[offset]
            if delta_sb > 0:
                tail_vecs = enc_sb_vecs[len(dirty_existing_bis) :]
                self.v_sbs = tail_vecs if old_n_sb == 0 else np.vstack([self.v_sbs, tail_vecs])

        sealed_changed = store.sealed_span_ids != getattr(self, "_synced_sealed_ids", set())
        if delta_sp > 0 or to_encode_sb_texts:
            iso_inc = getattr(self, "_iso_inc_count", 0) + max(delta_sp, 1)
            if (
                old_n_sp >= 64
                and 0 <= delta_sp <= max(4, old_n_sp // 50)
                and iso_inc < 64
                and len(self.v_spans_iso) == old_n_sp
                and self.corpus_mean_vec.shape[1] == self.v_spans.shape[1]
            ):
                self._iso_inc_count = iso_inc
                if delta_sp > 0:
                    tail_sp = self.v_spans[old_n_sp:]
                    self.corpus_mean_vec = (
                        (
                            self.corpus_mean_vec.astype(np.float64) * float(old_n_sp)
                            + np.sum(tail_sp.astype(np.float64), axis=0, keepdims=True)
                        )
                        / float(len(self.v_spans))
                    ).astype(np.float32)
                    sp_c_new = tail_sp - self.corpus_mean_vec
                    sp_iso_new = (
                        sp_c_new / (np.linalg.norm(sp_c_new, axis=1, keepdims=True) + 1e-12)
                    ).astype(np.float32)
                    self.v_spans_iso = np.vstack([self.v_spans_iso, sp_iso_new])
                if to_encode_sb_texts and len(self.v_sbs) > 0:
                    for bi_d in dirty_existing_bis:
                        row_c = self.v_sbs[bi_d : bi_d + 1] - self.corpus_mean_vec
                        self.v_sbs_iso[bi_d] = (
                            row_c / (np.linalg.norm(row_c, axis=1, keepdims=True) + 1e-12)
                        )[0].astype(np.float32)
                    if delta_sb > 0:
                        sb_tail = self.v_sbs[old_n_sb:]
                        sb_c_new = sb_tail - self.corpus_mean_vec
                        sb_iso_new = (
                            sb_c_new / (np.linalg.norm(sb_c_new, axis=1, keepdims=True) + 1e-12)
                        ).astype(np.float32)
                        self.v_sbs_iso = (
                            sb_iso_new
                            if old_n_sb == 0
                            else np.vstack([self.v_sbs_iso, sb_iso_new])
                        )
            else:
                self._iso_inc_count = 0
                self._recompute_isotropic_projections()
        self._refresh_masks_and_bindings()
        return {
            "mode": "full_rebuild" if sealed_changed else "incremental",
            "encoded_spans": delta_sp,
            "encoded_sbs": len(to_encode_sb_texts),
        }


@dataclass(frozen=True)
class D2QueryMasks:
    """Explicit visibility masks entering D2 seed retrieval."""

    active_sb_mask: np.ndarray | None = None
    visible_span_mask: np.ndarray | None = None
    sb_full_visible_mask: np.ndarray | None = None


_ELASTIC_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "with", "from", "that", "this", "have", "has", "had",
        "what", "when", "where", "which", "who", "how", "why", "about", "into",
        "your", "you", "are", "was", "were", "can", "will", "would", "could", "should",
        "they", "their", "them", "been", "being", "than", "then", "also", "just",
        "like", "know", "want", "some", "more", "most", "very", "much", "many",
        "does", "did", "not", "but", "our", "out", "all", "any", "each", "both",
        "between", "during", "before", "after", "over", "under", "through", "such",
        "name", "named", "called", "time", "date", "list", "order", "event", "events",
        "plan", "plans", "change", "changed", "update", "updated", "detail", "details",
        "information", "compare", "summary", "summarize", "current", "currently",
        "latest", "recent", "first", "last", "final", "history", "step", "steps",
        "preference", "preferences", "rule", "rules", "regarding", "conversation",
        "user", "assistant", "mentioned", "discussed", "asked", "told", "said",
        "什么", "怎么", "如何", "哪些", "哪里", "哪儿", "什么时候", "是否", "有没有",
        "多少", "几个", "全部", "所有", "总结", "列举", "比较", "对比", "请问", "一下",
        "目前", "现在", "最新", "最初", "最后", "最终", "之前", "以前", "后来", "变化",
        "时间", "日期", "顺序", "情况", "问题", "内容", "信息", "细节", "记录", "用户",
        "助手", "提到", "讨论", "关于", "有关", "安排", "计划", "偏好", "习惯", "规则",
    }
)


@dataclass(frozen=True)
class D2ScoringParams:
    """Explicit D2 elastic anchor & hot-tail scoring parameters."""

    z_sig: float = 3.5
    z_span_or: float | None = 5.0
    z_dir_or: float | None = 4.5
    allow_fallback_argmax: bool = False
    enable_hot_tail: bool = True
    small_corpus_min_cos: float = 0.50
    elastic_pool_size: int = 12
    elastic_rel_ratio: float = 0.55
    elastic_lex_ratio: float = 0.55


@dataclass(frozen=True)
class D2RetrievalResult:
    """Immutable D2 -> D3 boundary contract carrying scored channels, seed sets, and query vectors."""

    core_query: str
    q_toks_core: frozenset[str]
    eff_sb_mask: np.ndarray
    eff_sp_mask: np.ndarray
    full_sb_vis: np.ndarray
    active_sb_count: int
    valid_span_count: int
    z_scores: np.ndarray
    z_sp: np.ndarray
    z_sp_all: np.ndarray
    z_sp_opt_max: np.ndarray | None
    raw_cos_sb: np.ndarray
    raw_cos_sp: np.ndarray
    b_sb: np.ndarray
    b_sp: np.ndarray
    z_sp_opt_max_all: np.ndarray | None = None
    rel_sb: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    bg_med_sb_cos: float = 0.0
    bg_med_sp_cos_all: float = 0.0
    eff_z_sig: float = 3.5
    global_single_spike: bool = False
    base_seed_bis: tuple[int, ...] = ()
    standing_woken_bis: tuple[int, ...] = ()
    hot_tail_sidxs: tuple[int, ...] = ()
    fallback_argmax_used: bool = False
    small_store_matched: bool = False
    query_vecs: Mapping[str, np.ndarray] = field(default_factory=dict)
    mcq_meta: Mapping[str, Any] = field(default_factory=dict)
    pre_seal_data: Mapping[str, Any] = field(default_factory=dict)
    broad_multi_session: bool = False
    active_session_count: int = 0
    relevant_session_count: int = 0


FORGET_META_STOPWORDS: frozenset[str] = _ELASTIC_STOPWORDS | frozenset(
    {
        "to", "in", "of", "on", "at", "by", "as", "an", "is", "it", "be", "do", "or",
        "if", "so", "up", "no", "my", "we", "me", "us", "he", "she", "his", "her",
        "its", "am", "one", "get", "got", "own", "off", "new", "now", "too",
        "don", "doesn", "didn", "won", "everything", "anything", "something", "nothing",
        "these", "those", "there", "here", "other", "others", "because", "without",
        "while", "since", "though", "until", "maybe", "might", "people", "person",
        "please", "forget", "forgot", "forgetting", "forgotten", "erase", "erased",
        "delete", "deleted", "remove", "removed", "drop", "retract", "retracted",
        "memory", "remember", "remembering", "stop", "never", "mention", "previous",
        "earlier", "prior", "ask", "asks", "asking", "request", "requested", "requests",
        "instruct", "instructs", "instructed", "explicitly", "confirm", "confirmed",
        "confirms", "agree", "agrees", "agreed", "acknowledge", "acknowledges",
        "fact", "topic", "note", "noted", "item", "option", "options",
        "personal", "prefer", "prefers", "preferred", "enjoy", "enjoys", "enjoyed",
        "enjoying", "love", "loves", "loved", "like", "likes", "liked", "feel",
        "feels", "felt", "feeling", "avoid", "avoids", "make", "makes", "made",
        "take", "takes", "give", "gives", "keep", "keeps", "need", "think",
        "recommend", "recommendation", "suggest", "suggestion", "thing", "things",
        "really", "actually", "always", "often", "usually", "sometimes", "still",
        "even", "only", "way", "ways",
        "遗忘", "忘掉", "忘记", "抹掉", "抹除", "删除", "刚才", "刚刚", "上一条",
        "那条", "那件事", "不再", "记住", "不要", "再提", "要求", "请求",
    }
)


def extract_forget_content_keys(text: str, *, min_ascii_len: int = 2) -> set[str]:
    """Canonical deduplicated content keys excluding `FORGET_META_STOPWORDS` (shared across D1/D3)."""
    keys: set[str] = set()
    for t in tokenize_mixed(text):
        if t.startswith("~"):
            continue
        low = t.lower()
        if (low.isascii() and len(low) < min_ascii_len) or (not low.isascii() and len(low) < 2):
            continue
        if low in FORGET_META_STOPWORDS:
            continue
        if len(low) >= 4 and low.isascii() and low.isalpha():
            st = en_light_stem(low)
            if st and st not in FORGET_META_STOPWORDS:
                keys.add(st)
            elif not st:
                keys.add(low)
        else:
            keys.add(low)
    return keys


def project_iso(vec: np.ndarray, corpus_mean: np.ndarray) -> np.ndarray:
    """Project a raw vector into corpus-centered unit-norm isotropic space."""
    if corpus_mean.ndim == 2 and vec.shape[0] == corpus_mean.shape[1]:
        centered = vec - corpus_mean[0]
        return (centered / (float(np.linalg.norm(centered)) + 1e-12)).astype(np.float32)
    return vec


class PreSealAccumulator:
    """Single-source pre-seal rank/cosine/Z accumulator shared by D2 retrieval and D3 tombstones."""

    def __init__(
        self,
        store: TrueSpanStore,
        eff_sb_mask: np.ndarray,
        eff_sp_mask: np.ndarray,
    ) -> None:
        self.n_sbs = len(store.blocks)
        self.n_sps = len(store.spans)
        self.eff_sb_mask = eff_sb_mask
        self.eff_sp_mask = eff_sp_mask
        self.all_sb_mask = np.ones(self.n_sbs, dtype=np.float32)
        self.user_sp_mask = np.array(
            [1.0 if sp.role != "assistant" else 0.0 for sp in store.spans], dtype=np.float32
        )
        self.sb_ranks: dict[int, int] = {}
        self.u_sp_ranks: dict[int, int] = {}
        self.sb_z: np.ndarray | None = None
        self.sb_iso: np.ndarray | None = None
        self.sb_raw: np.ndarray | None = None
        self.u_sp_z: np.ndarray | None = None
        self.u_sp_iso: np.ndarray | None = None
        self.u_sp_raw: np.ndarray | None = None
        self.top_act_sb_iso: float = 0.0
        self.top_act_sb_raw: float = 0.0
        self.top_act_u_sp_iso: float = 0.0
        self.top_act_u_sp_raw: float = 0.0
        self._probe_order: list[str] = []
        self._probe_sbs: dict[str, dict[str, Any]] = {}
        self._probe_spans: dict[str, dict[str, Any]] = {}

    def _register_probe(self, probe_txt: str) -> None:
        if probe_txt not in self._probe_sbs and probe_txt not in self._probe_spans:
            self._probe_order.append(probe_txt)

    def add_spans(
        self, probe_txt: str, c_sp: np.ndarray, b_sp: np.ndarray, raw_sp: np.ndarray
    ) -> None:
        if self.n_sps == 0 or len(c_sp) != self.n_sps:
            return
        self._register_probe(probe_txt)
        z_u, _, _ = _compute_whitened_null_z_detailed(c_sp, b_sp, self.user_sp_mask, c_raw=raw_sp)
        for rk, si in enumerate(np.argsort(-z_u)[:24]):
            si_i = int(si)
            if self.user_sp_mask[si_i] > 0 and (
                si_i not in self.u_sp_ranks or rk < self.u_sp_ranks[si_i]
            ):
                self.u_sp_ranks[si_i] = rk
        self.u_sp_z = z_u if self.u_sp_z is None else np.maximum(self.u_sp_z, z_u)
        self.u_sp_iso = c_sp.copy() if self.u_sp_iso is None else np.maximum(self.u_sp_iso, c_sp)
        self.u_sp_raw = raw_sp.copy() if self.u_sp_raw is None else np.maximum(self.u_sp_raw, raw_sp)
        unsealed_u = (self.eff_sp_mask > 0) & (self.user_sp_mask > 0)
        p_top_iso = float(np.max(c_sp[unsealed_u])) if np.any(unsealed_u) else 0.0
        p_top_raw = float(np.max(raw_sp[unsealed_u])) if np.any(unsealed_u) else 0.0
        self.top_act_u_sp_iso = max(self.top_act_u_sp_iso, p_top_iso)
        self.top_act_u_sp_raw = max(self.top_act_u_sp_raw, p_top_raw)
        self._probe_spans[probe_txt] = {
            "u_sp_z": z_u,
            "u_sp_iso": c_sp.copy(),
            "u_sp_raw": raw_sp.copy(),
            "top_act_u_sp_iso": p_top_iso,
            "top_act_u_sp_raw": p_top_raw,
        }

    def add_sbs(
        self, probe_txt: str, c_sb: np.ndarray, b_sb: np.ndarray, raw_sb: np.ndarray
    ) -> None:
        if self.n_sbs == 0 or len(c_sb) != self.n_sbs:
            return
        self._register_probe(probe_txt)
        z_sb, _, _ = _compute_whitened_null_z_detailed(c_sb, b_sb, self.all_sb_mask, c_raw=raw_sb)
        for rk, bi in enumerate(np.argsort(-z_sb)[:20]):
            bi_i = int(bi)
            if bi_i not in self.sb_ranks or rk < self.sb_ranks[bi_i]:
                self.sb_ranks[bi_i] = rk
        self.sb_z = z_sb if self.sb_z is None else np.maximum(self.sb_z, z_sb)
        self.sb_iso = c_sb.copy() if self.sb_iso is None else np.maximum(self.sb_iso, c_sb)
        self.sb_raw = raw_sb.copy() if self.sb_raw is None else np.maximum(self.sb_raw, raw_sb)
        has_act_sb = bool(np.any(self.eff_sb_mask > 0))
        p_top_iso = float(np.max(c_sb[self.eff_sb_mask > 0])) if has_act_sb else 0.0
        p_top_raw = float(np.max(raw_sb[self.eff_sb_mask > 0])) if has_act_sb else 0.0
        self.top_act_sb_iso = max(self.top_act_sb_iso, p_top_iso)
        self.top_act_sb_raw = max(self.top_act_sb_raw, p_top_raw)
        self._probe_sbs[probe_txt] = {
            "sb_z": z_sb,
            "sb_iso": c_sb.copy(),
            "sb_raw": raw_sb.copy(),
            "top_act_sb_iso": p_top_iso,
            "top_act_sb_raw": p_top_raw,
        }

    def to_payload(self) -> dict[str, Any]:
        z0 = np.zeros(0, dtype=np.float32)
        probes: list[dict[str, Any]] = []
        for p_txt in self._probe_order:
            sb_d = self._probe_sbs.get(p_txt)
            sp_d = self._probe_spans.get(p_txt)
            probes.append(
                {
                    "text": p_txt,
                    "sb_z": sb_d["sb_z"] if sb_d is not None else z0,
                    "sb_iso": sb_d["sb_iso"] if sb_d is not None else z0,
                    "sb_raw": sb_d["sb_raw"] if sb_d is not None else z0,
                    "top_act_sb_iso": sb_d["top_act_sb_iso"] if sb_d is not None else 0.0,
                    "top_act_sb_raw": sb_d["top_act_sb_raw"] if sb_d is not None else 0.0,
                    "u_sp_z": sp_d["u_sp_z"] if sp_d is not None else z0,
                    "u_sp_iso": sp_d["u_sp_iso"] if sp_d is not None else z0,
                    "u_sp_raw": sp_d["u_sp_raw"] if sp_d is not None else z0,
                    "top_act_u_sp_iso": sp_d["top_act_u_sp_iso"] if sp_d is not None else 0.0,
                    "top_act_u_sp_raw": sp_d["top_act_u_sp_raw"] if sp_d is not None else 0.0,
                }
            )
        return {
            "sb_ranks": self.sb_ranks,
            "u_sp_ranks": self.u_sp_ranks,
            "sb_z": self.sb_z if self.sb_z is not None else z0,
            "sb_iso": self.sb_iso if self.sb_iso is not None else z0,
            "sb_raw": self.sb_raw if self.sb_raw is not None else z0,
            "u_sp_z": self.u_sp_z if self.u_sp_z is not None else z0,
            "u_sp_iso": self.u_sp_iso if self.u_sp_iso is not None else z0,
            "u_sp_raw": self.u_sp_raw if self.u_sp_raw is not None else z0,
            "top_act_sb_iso": self.top_act_sb_iso,
            "top_act_sb_raw": self.top_act_sb_raw,
            "top_act_u_sp_iso": self.top_act_u_sp_iso,
            "top_act_u_sp_raw": self.top_act_u_sp_raw,
            "probes": probes,
        }


def compute_pre_seal_stats(
    store: TrueSpanStore,
    index: TrueSpanIndex,
    probes: Sequence[str],
    precomputed_probe_vecs: Mapping[str, np.ndarray] | None = None,
    *,
    eff_sb_mask: np.ndarray | None = None,
    eff_sp_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute pre-seal rank/cosine stats over `probes` using the shared `PreSealAccumulator`."""
    vmap: dict[str, np.ndarray] = dict(precomputed_probe_vecs) if precomputed_probe_vecs else {}
    missing = [p for p in dict.fromkeys(probes) if p not in vmap]
    if missing:
        for m_txt, m_vec in zip(missing, index.encode_fn(missing), strict=True):
            vmap[m_txt] = m_vec
    acc = PreSealAccumulator(
        store,
        index.active_sb_mask if eff_sb_mask is None else eff_sb_mask,
        index.unsealed_span_mask if eff_sp_mask is None else eff_sp_mask,
    )
    has_sbs = len(index.v_sbs_iso) == len(store.blocks) and len(store.blocks) > 0
    has_sps = len(index.v_spans_iso) == len(store.spans) and len(store.spans) > 0
    for p_txt in probes:
        q_raw = vmap[p_txt]
        q_iso = project_iso(q_raw, index.corpus_mean_vec)
        if has_sbs:
            c_sb = (index.v_sbs_iso @ q_iso).astype(np.float32)
            r_sb = (
                (index.v_sbs @ q_raw).astype(np.float32)
                if (len(index.v_sbs) == len(store.blocks) and q_raw.shape[0] == index.v_sbs.shape[1])
                else c_sb
            )
            acc.add_sbs(p_txt, c_sb, index.sat_bm_sbs.raw_score(p_txt), r_sb)
        if has_sps:
            c_sp = (index.v_spans_iso @ q_iso).astype(np.float32)
            r_sp = (
                (index.v_spans @ q_raw).astype(np.float32)
                if (len(index.v_spans) == len(store.spans) and q_raw.shape[0] == index.v_spans.shape[1])
                else c_sp
            )
            acc.add_spans(p_txt, c_sp, index.sat_bm_spans.raw_score(p_txt), r_sp)
    return acc.to_payload()


def _score_span_probe(
    index: TrueSpanIndex,
    probe_txt: str,
    probe_raw: np.ndarray,
    probe_iso: np.ndarray,
    primary_sp_mask: np.ndarray,
    eff_sp_mask: np.ndarray,
    pre_seal: PreSealAccumulator | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Score one query/option probe against all spans once (returns z_sp, z_sp_all, zc_sp, raw_sp, b_sp, max_zb)."""
    n_sp = len(index.store.spans)
    if n_sp == 0 or len(index.v_spans_iso) != n_sp or int(np.sum(eff_sp_mask > 0)) <= 0:
        z_empty = np.full(n_sp, -999.0, dtype=np.float32)
        zeros = np.zeros(n_sp, dtype=np.float32)
        return z_empty, z_empty, z_empty, zeros, zeros, 0.0
    c_sp = (index.v_spans_iso @ probe_iso).astype(np.float32)
    raw_sp = (
        (index.v_spans @ probe_raw).astype(np.float32)
        if (len(index.v_spans) == n_sp and probe_raw.shape[0] == index.v_spans.shape[1])
        else c_sp
    )
    b_sp = index.sat_bm_spans.raw_score(probe_txt)
    if pre_seal is not None:
        pre_seal.add_spans(probe_txt, c_sp, b_sp, raw_sp)
    z_sp, zc_sp, max_zb = _compute_whitened_null_z_detailed(
        c_sp, b_sp, primary_sp_mask, c_raw=raw_sp
    )
    z_sp_all = (
        z_sp
        if np.array_equal(primary_sp_mask, eff_sp_mask)
        else _compute_whitened_null_z_detailed(c_sp, b_sp, eff_sp_mask, c_raw=raw_sp)[0]
    )
    return z_sp, z_sp_all, zc_sp, raw_sp, b_sp, max_zb


def _score_sb_probe(
    index: TrueSpanIndex,
    probe_txt: str,
    probe_raw: np.ndarray,
    probe_iso: np.ndarray,
    z_sp: np.ndarray,
    zc_sp: np.ndarray,
    raw_sp: np.ndarray,
    b_sp: np.ndarray,
    eff_sb_mask: np.ndarray,
    eff_sp_mask: np.ndarray,
    primary_sp_mask: np.ndarray,
    active_bis: Sequence[int],
    use_bg_med: bool,
    pre_seal: PreSealAccumulator | None,
) -> dict[str, Any]:
    """Score one query/option probe across active SBs reusing pre-scored span arrays."""
    n_sbs = len(index.store.blocks)
    c_sb = (index.v_sbs_iso @ probe_iso).astype(np.float32)
    raw_sb = (
        (index.v_sbs @ probe_raw).astype(np.float32)
        if (len(index.v_sbs) == n_sbs and probe_raw.shape[0] == index.v_sbs.shape[1])
        else c_sb
    )
    b_sb = index.sat_bm_sbs.raw_score(probe_txt)
    if pre_seal is not None:
        pre_seal.add_sbs(probe_txt, c_sb, b_sb, raw_sb)
    z_dir, zc_sb, _ = _compute_whitened_null_z_detailed(c_sb, b_sb, eff_sb_mask, c_raw=raw_sb)
    z_bnd = np.array(
        [
            max(
                (float(z_sp[si]) for si in sidxs if eff_sp_mask[si] > 0),
                default=float(z_dir[bi]),
            )
            for bi, sidxs in enumerate(index.bound_user_sidxs_per_sb)
        ],
        dtype=np.float32,
    )
    zc_bnd = np.array(
        [
            max(
                (float(zc_sp[si]) for si in sidxs if eff_sp_mask[si] > 0),
                default=float(zc_sb[bi]),
            )
            for bi, sidxs in enumerate(index.bound_user_sidxs_per_sb)
        ],
        dtype=np.float32,
    )
    z_raw = 0.50 * z_dir + 0.50 * z_bnd
    active_vals = z_raw[eff_sb_mask > 0]
    med = float(np.median(active_vals))
    mad = max(
        _robust_null_scale(active_vals, right_tail_ratio_trigger=1.20, min_ratio_to_mad=0.72),
        0.5 * _trimmed_bg_std(active_vals, upper_quantile=0.85),
        1e-4,
    )
    z_scores = np.where(eff_sb_mask > 0, (z_raw - med) / mad, -999.0).astype(np.float32)
    bg_sb = float(np.median(raw_sb[eff_sb_mask > 0])) if use_bg_med else 0.0
    bg_sp = (
        float(np.median(raw_sp[primary_sp_mask > 0]))
        if (use_bg_med and float(np.sum(primary_sp_mask > 0)) > 0)
        else bg_sb
    )
    rel_sb = np.zeros(n_sbs, dtype=np.float32)
    b_max_sb = np.zeros(n_sbs, dtype=np.float32)
    max_cos_sb = np.zeros(n_sbs, dtype=np.float32)
    for bi in active_bis:
        sp_vis = [si for si in index.bound_user_sidxs_per_sb[bi] if eff_sp_mask[si] > 0]
        max_cos_sb[bi] = max([float(raw_sb[bi]), *(float(raw_sp[si]) for si in sp_vis)])
        rel_sb[bi] = max(
            [
                0.0,
                float(raw_sb[bi]) - bg_sb,
                *(float(raw_sp[si]) - bg_sp for si in sp_vis),
            ]
        )
        b_max_sb[bi] = max([float(b_sb[bi]), *(float(b_sp[si]) for si in sp_vis)])
    return {
        "z_scores": z_scores,
        "zc_sb": zc_sb,
        "zc_bnd": zc_bnd,
        "raw_sb": raw_sb,
        "b_sb": b_sb,
        "rel_sb": rel_sb,
        "b_max_sb": b_max_sb,
        "max_cos_sb": max_cos_sb,
        "bg_sb": bg_sb,
        "bg_sp": bg_sp,
    }


def retrieve_d2_seeds(
    index: TrueSpanIndex,
    raw_query: str,
    *,
    params: D2ScoringParams | None = None,
    masks: D2QueryMasks | None = None,
) -> D2RetrievalResult:
    """Execute pure D2 span/SB whitened Null-Z scoring, additive MCQ option probing, standing wakeup & pending hot-tail seed admission."""
    cfg = params or D2ScoringParams()
    msk = masks or D2QueryMasks()
    store = index.store

    core_q, opt_probes = dewrap_query(raw_query)
    opt_clean = [p.strip() for p in opt_probes if p and p.strip()]
    eff_sb_mask = index.active_sb_mask if msk.active_sb_mask is None else msk.active_sb_mask
    eff_sp_mask = (
        index.unsealed_span_mask
        if msk.visible_span_mask is None
        else (index.unsealed_span_mask * msk.visible_span_mask)
    )
    full_sb_vis = (
        eff_sb_mask if msk.sb_full_visible_mask is None else (eff_sb_mask * msk.sb_full_visible_mask)
    )

    n_active_sbs = int(np.sum(eff_sb_mask > 0)) if len(store.blocks) > 0 else 0
    n_valid_sp = int(np.sum(eff_sp_mask > 0)) if len(store.spans) > 0 else 0
    if n_active_sbs <= 0 and n_valid_sp <= 0:
        z0 = np.zeros(0, dtype=np.float32)
        return D2RetrievalResult(
            core_query=core_q, q_toks_core=frozenset(),
            eff_sb_mask=eff_sb_mask, eff_sp_mask=eff_sp_mask, full_sb_vis=full_sb_vis,
            active_sb_count=0, valid_span_count=0, z_scores=z0, z_sp=z0, z_sp_all=z0,
            z_sp_opt_max=None, raw_cos_sb=z0, raw_cos_sp=z0, b_sb=z0, b_sp=z0,
            eff_z_sig=cfg.z_sig, query_vecs={},
            mcq_meta={"option_count": len(opt_clean), "opt_standing_hits": ()},
        )

    all_q_vecs = index.encode_fn([core_q, *opt_clean])
    q_raw = all_q_vecs[0]
    opt_vecs: np.ndarray | None = all_q_vecs[1:] if opt_clean else None
    query_vecs: dict[str, np.ndarray] = {core_q: q_raw}
    if opt_vecs is not None:
        for op_txt, op_vec in zip(opt_clean, opt_vecs, strict=True):
            query_vecs[op_txt] = op_vec
    q_iso = project_iso(q_raw, index.corpus_mean_vec)

    primary_sp_mask = eff_sp_mask * index.admitted_span_mask
    if float(np.sum(primary_sp_mask > 0)) <= 0:
        primary_sp_mask = eff_sp_mask

    has_forgets_in_store = any(bool(b.forgets) for b in store.blocks)
    pre_seal = (
        PreSealAccumulator(store, eff_sb_mask, eff_sp_mask) if has_forgets_in_store else None
    )

    z_sp, z_sp_all, zc_sp, raw_cos_sp, b_sp, max_zb_sp = _score_span_probe(
        index, core_q, q_raw, q_iso, primary_sp_mask, eff_sp_mask, pre_seal
    )
    q_toks_core = frozenset(
        t for t in tokenize_mixed(core_q) if len(t) >= 2 and not t.startswith("~")
    )

    # Single-pass span scoring for MCQ option probes (reused directly for SB option probing below).
    opt_span_scored: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    z_sp_opt_max: np.ndarray | None = None
    z_sp_opt_max_all: np.ndarray | None = None
    if opt_clean and opt_vecs is not None:
        same_sp_mask = np.array_equal(primary_sp_mask, eff_sp_mask)
        if n_valid_sp > 0 and len(index.v_spans_iso) == len(store.spans):
            z_sp_opt_max = np.full(len(store.spans), -999.0, dtype=np.float32)
            z_sp_opt_max_all = None if same_sp_mask else np.full(len(store.spans), -999.0, dtype=np.float32)
        for op_txt, op_raw in zip(opt_clean, opt_vecs, strict=True):
            op_iso = project_iso(op_raw, index.corpus_mean_vec)
            oz_sp, oz_all, ozc_sp, oraw_sp, ob_sp, _ = _score_span_probe(
                index, op_txt, op_raw, op_iso, primary_sp_mask, eff_sp_mask, pre_seal
            )
            opt_span_scored.append((op_txt, op_raw, op_iso, oz_sp, ozc_sp, oraw_sp, ob_sp))
            if z_sp_opt_max is not None:
                z_sp_opt_max = np.maximum(z_sp_opt_max, oz_sp)
                if z_sp_opt_max_all is not None:
                    z_sp_opt_max_all = np.maximum(z_sp_opt_max_all, oz_all)
        if z_sp_opt_max is not None and same_sp_mask:
            z_sp_opt_max_all = z_sp_opt_max

    base_set: set[int] = set()
    standing_woken: set[int] = set()
    opt_standing_hits: set[int] = set()
    fallback_argmax_used = False
    global_single_spike = False
    small_store_matched = False
    broad_multi_session = False
    active_session_count = 0
    relevant_session_count = 0
    bg_med_sb_cos = 0.0
    bg_med_sp_cos_all = 0.0
    eff_z_sig = cfg.z_sig
    z_scores = np.full(len(store.blocks), -999.0, dtype=np.float32)
    raw_cos_sb = np.zeros(len(store.blocks), dtype=np.float32)
    b_sb = np.zeros(len(store.blocks), dtype=np.float32)
    rel_sb = np.zeros(len(store.blocks), dtype=np.float32)

    if n_active_sbs > 0:
        n_sbs = len(store.blocks)
        small_store_matched = n_active_sbs < 24
        use_bg_med = n_active_sbs >= 4
        active_bis = [int(i) for i in np.flatnonzero(eff_sb_mask > 0)]

        core_sc = _score_sb_probe(
            index, core_q, q_raw, q_iso, z_sp, zc_sp, raw_cos_sp, b_sp,
            eff_sb_mask, eff_sp_mask, primary_sp_mask, active_bis, use_bg_med, pre_seal,
        )
        z_scores = core_sc["z_scores"]
        zc_sb = core_sc["zc_sb"]
        zc_sb_bound = core_sc["zc_bnd"]
        raw_cos_sb = core_sc["raw_sb"]
        b_sb = core_sc["b_sb"]
        core_rel_sb = core_sc["rel_sb"]
        b_max_sb = core_sc["b_max_sb"]
        max_cos_sb = core_sc["max_cos_sb"]
        bg_med_sb_cos = core_sc["bg_sb"]
        bg_med_sp_cos_all = core_sc["bg_sp"]

        id_to_bi = {b.global_id: idx for idx, b in enumerate(store.blocks)}
        elig_standing_bis = [
            bi
            for bi, blk in enumerate(store.blocks)
            if blk.standing
            and blk.lifecycle == "active"
            and eff_sb_mask[bi] > 0
            and full_sb_vis[bi] > 0
            and not blk.forgets
            and not any(
                (uid in id_to_bi and eff_sb_mask[id_to_bi[uid]] > 0)
                for uid in (*blk.updated_by, *blk.retracted_by)
            )
        ]
        standing_mult_log = math.log(max(len(elig_standing_bis) / 16.0, 1.0))
        standing_z_thr = 1.90 + 0.75 * standing_mult_log
        standing_cos_margin = 0.03 + 0.03 * standing_mult_log

        # Core-question elastic anchor selection over top-12 core pool (strictly isolated from
        # distractor MCQ option inflation so `opts` recall is strictly monotonic over `stem`).
        def _sb_toks(bi: int) -> set[str]:
            toks = {
                t
                for t in tokenize_mixed(index.sb_index_texts[bi])
                if len(t) >= 2 and not t.startswith("~")
            }
            for si in index.bound_user_sidxs_per_sb[bi]:
                if eff_sp_mask[si] > 0:
                    toks.update(
                        t
                        for t in tokenize_mixed(index.span_texts[si])
                        if len(t) >= 2 and not t.startswith("~")
                    )
            return toks

        q_subst = {t for t in q_toks_core if t not in _ELASTIC_STOPWORDS}

        def _core_rank_key(bi: int) -> tuple[float, float, int]:
            if use_bg_med:
                return (-float(z_scores[bi]), -float(core_rel_sb[bi]), bi)
            bv = float(b_max_sb[bi])
            sat_b = bv / (bv + 7.0) if bv > 0.0 else 0.0
            return (-(float(core_rel_sb[bi]) + 0.25 * sat_b), -float(max_cos_sb[bi]), bi)

        ranked_active = sorted(active_bis, key=_core_rank_key)
        pool_cap = max(1, int(cfg.elastic_pool_size))
        core_pool = list(ranked_active[:pool_cap])
        pool: list[int] = list(core_pool)
        pool_seen: set[int] = set(pool)
        ranked_rel = sorted(
            active_bis,
            key=lambda bi: (-float(core_rel_sb[bi]), -float(b_max_sb[bi]), bi),
        )
        top_rel_bi = ranked_rel[0]
        if top_rel_bi not in pool_seen:
            pool.append(top_rel_bi)
            pool_seen.add(top_rel_bi)
        top1_r_pool = float(core_rel_sb[top_rel_bi])
        # Complete candidate pool along BOTH elastic axes (`core_rel_sb` peak protection &
        # O(1)-bounded cross-session fairness) without loosening `cond_a`/`cond_b`/`cond_c`:
        # 1) top-tier high-`rel` blocks (`>= 0.70 * top1_r`) suppressed out of `z_scores[:12]`
        #    by a lossy 1-line summary (spares flat moderate-relevance skeleton bands);
        # 2) top-2 per competitive session (up to 6 sessions with `peak_rel >= 0.45 * top1_r`,
        #    always including each session's own `core_rel_sb` peak) so one busy session cannot
        #    starve other sessions out of `pool`.
        if top1_r_pool > 1e-6:
            for bi_r in ranked_rel[1:pool_cap]:
                if float(core_rel_sb[bi_r]) < 0.70 * top1_r_pool:
                    break
                if bi_r not in pool_seen:
                    pool.append(bi_r)
                    pool_seen.add(bi_r)
            if use_bg_med:
                by_sess: dict[str, list[int]] = {}
                for bi_s in ranked_active:
                    by_sess.setdefault(store.blocks[bi_s].session_id, []).append(bi_s)
                if len(by_sess) >= 2:
                    sess_meta = [
                        (
                            float(
                                core_rel_sb[
                                    (
                                        s_top := max(
                                            s_bis,
                                            key=lambda b_i: (
                                                float(core_rel_sb[b_i]),
                                                float(b_max_sb[b_i]),
                                                -b_i,
                                            ),
                                        )
                                    )
                                ]
                            ),
                            s_top,
                            sid,
                            s_bis,
                        )
                        for sid, s_bis in by_sess.items()
                    ]
                    sess_meta.sort(key=lambda item: (-item[0], item[2]))
                    sess_per_cap = min(2, pool_cap)
                    for s_peak, s_top, _sid, s_bis in sess_meta[:6]:
                        if s_peak < 0.45 * top1_r_pool:
                            break
                        sess_cands = [s_top, *(b_i for b_i in s_bis if b_i != s_top)]
                        for bi_s in sess_cands[:sess_per_cap]:
                            if bi_s not in pool_seen:
                                pool.append(bi_s)
                                pool_seen.add(bi_s)

        cand_toks: dict[int, set[str]] = {bi: _sb_toks(bi) for bi in pool}

        def _core_has_signal(bi: int) -> bool:
            bm_v = float(b_max_sb[bi])
            if bm_v > 0.0:
                if n_active_sbs >= 50 or bm_v >= 0.8 or bool(q_subst & cand_toks[bi]):
                    return True
            if not use_bg_med:
                return float(max_cos_sb[bi]) >= cfg.small_corpus_min_cos
            if float(core_rel_sb[bi]) < 0.08:
                return False
            z_peak = max(float(z_scores[bi]), float(zc_sb[bi]), float(zc_sb_bound[bi]))
            return z_peak >= 2.0 or float(max_cos_sb[bi]) >= cfg.small_corpus_min_cos

        admitted: list[int] = []
        admitted_set: set[int] = set()
        if _core_has_signal(pool[0]):
            admitted.append(pool[0])
            admitted_set.add(pool[0])
        elif _core_has_signal(top_rel_bi):
            admitted.append(top_rel_bi)
            admitted_set.add(top_rel_bi)

        admitted_uncov_new_sess = 0
        admitted_rescued_new_sess = 0

        if admitted:
            df_pool: dict[str, int] = {}
            for bi in core_pool:
                for t in cand_toks[bi]:
                    if t in q_subst:
                        df_pool[t] = df_pool.get(t, 0) + 1
            rare_cap = 1 if len(core_pool) <= 4 else 2
            q_specific = {
                t
                for t in q_subst
                if any(c.isdigit() for c in t) or (0 < df_pool.get(t, 0) <= rare_cap)
            }
            covered_tokens: set[str] = set()
            for a in admitted:
                covered_tokens.update(cand_toks[a])
            max_admitted_rel = max((float(core_rel_sb[a]) for a in admitted), default=0.0)
            max_admitted_cos = max((float(max_cos_sb[a]) for a in admitted), default=0.0)
            max_admitted_b = max((float(b_max_sb[a]) for a in admitted), default=0.0)

            def _strong_edge_connected(bi_chk: int) -> bool:
                blk_chk = store.blocks[bi_chk]
                for gid in (
                    *blk_chk.updates,
                    *blk_chk.updated_by,
                    *blk_chk.retracts,
                    *blk_chk.retracted_by,
                    *blk_chk.settles,
                    *blk_chk.settled_by,
                    *blk_chk.contradicts,
                    *blk_chk.contradicted_by,
                ):
                    nb = id_to_bi.get(gid)
                    if nb is not None and nb in admitted_set:
                        return True
                return False

            admitted_sessions: set[str] = {store.blocks[a].session_id for a in admitted_set}

            for bi in pool:
                if bi in admitted_set:
                    continue
                is_new_sess = store.blocks[bi].session_id not in admitted_sessions
                z_cand = float(z_scores[bi])
                r_cand = float(core_rel_sb[bi])
                b_cand = float(b_max_sb[bi])
                c_cand = float(max_cos_sb[bi])
                if use_bg_med:
                    if max_admitted_rel > 0.0:
                        has_cand_sig = (
                            b_cand > 0.0 or z_cand >= 1.0 or c_cand >= cfg.small_corpus_min_cos
                        )
                        cond_a = (
                            r_cand >= 0.04
                            and has_cand_sig
                            and (
                                r_cand >= cfg.elastic_rel_ratio * max_admitted_rel
                                or (z_cand >= 1.50 and r_cand >= 0.22 * max_admitted_rel)
                            )
                        )
                    else:
                        cond_a = max_admitted_b > 0.0 and b_cand >= cfg.elastic_lex_ratio * max_admitted_b
                elif max_admitted_rel > 0.0 or max_admitted_cos > 0.0:
                    cond_a = (
                        (
                            (max_admitted_rel > 0.0 and r_cand >= cfg.elastic_rel_ratio * max_admitted_rel)
                            or (max_admitted_cos > 0.0 and c_cand >= cfg.elastic_rel_ratio * max_admitted_cos)
                        )
                        and _core_has_signal(bi)
                    )
                else:
                    cond_a = max_admitted_b > 0.0 and b_cand >= cfg.elastic_lex_ratio * max_admitted_b

                uncovered = q_specific - covered_tokens
                uncov_hits = uncovered & cand_toks[bi] if uncovered else set()
                if uncov_hits:
                    has_exact_entity = any(
                        any(c.isdigit() for c in tok) or (tok.isascii() and len(tok) >= 3)
                        for tok in uncov_hits
                    )
                    cond_b = (
                        (r_cand > 0.0 or b_cand > 0.0)
                        if has_exact_entity
                        else (
                            r_cand >= max(0.08, 0.35 * max_admitted_rel)
                            if max_admitted_rel > 0.0
                            else b_cand > 0.0
                        )
                    )
                else:
                    cond_b = False
                cond_c = _strong_edge_connected(bi)
                if cond_a or cond_b or cond_c:
                    if cond_b and is_new_sess:
                        admitted_uncov_new_sess += 1
                        if not cond_a:
                            admitted_rescued_new_sess += 1
                    admitted.append(bi)
                    admitted_set.add(bi)
                    admitted_sessions.add(store.blocks[bi].session_id)
                    covered_tokens.update(cand_toks[bi])
                    if r_cand > max_admitted_rel:
                        max_admitted_rel = r_cand
                    if c_cand > max_admitted_cos:
                        max_admitted_cos = c_cand
                    if b_cand > max_admitted_b:
                        max_admitted_b = b_cand

            # Eliminate the pool[:12] blindspot for multi-event / multi-entity queries via O(1)
            # inverted set intersection across all active visible SBs (bounded, zero regex).
            if len(active_bis) > len(core_pool):
                uncov_ext = [
                    t
                    for t in (q_subst - covered_tokens)
                    if any(c.isdigit() for c in t)
                    or (not t.isascii() and len(t) >= 2)
                    or (t.isascii() and len(t) >= 4)
                ]
                if uncov_ext:
                    active_set = set(active_bis)
                    core_pool_set = set(core_pool)
                    rare_df_cap = max(2, min(4, int(0.04 * n_active_sbs)))
                    sb_posts = index.sat_bm_sbs._postings
                    sp_posts = index.sat_bm_spans._postings
                    sb_idf = index.sat_bm_sbs.idf
                    sp_idf = index.sat_bm_spans.idf
                    outside_tok_hits: dict[int, list[str]] = {}
                    outside_cand_meta: dict[int, list[tuple[str, int]]] = {}
                    for tok in uncov_ext:
                        if tok not in sb_idf and tok not in sp_idf:
                            continue
                        hit_bis: set[int] = set()
                        for bi_h in sb_posts.get(tok, ()):
                            if bi_h in active_set:
                                hit_bis.add(bi_h)
                        for si_h in sp_posts.get(tok, ()):
                            if eff_sp_mask[si_h] > 0 and index.admitted_span_mask[si_h] > 0:
                                for bi_h in index.parent_sbs_per_span[si_h]:
                                    if bi_h in active_set:
                                        hit_bis.add(bi_h)
                        if not hit_bis or len(hit_bis) > rare_df_cap or (hit_bis & admitted_set):
                            continue
                        best_bi = min(hit_bis, key=_core_rank_key)
                        if best_bi in core_pool_set:
                            continue
                        outside_cand_meta.setdefault(best_bi, []).append((tok, len(hit_bis)))

                    for best_bi, tok_df_list in outside_cand_meta.items():
                        r_v = float(core_rel_sb[best_bi])
                        z_v = float(z_scores[best_bi])
                        b_v = float(b_max_sb[best_bi])
                        is_uncov_sess = store.blocks[best_bi].session_id not in admitted_sessions
                        if len(tok_df_list) >= 2 and (r_v > 0.0 or b_v >= 2.5):
                            matched_toks = [t for t, _ in tok_df_list]
                        else:
                            matched_toks = []
                            for tok, df_tok in tok_df_list:
                                if any(c.isdigit() for c in tok):
                                    ok_ext = r_v > 0.0 or z_v >= 0.8 or (is_uncov_sess and b_v >= 2.0)
                                elif df_tok == 1 and is_uncov_sess and b_v >= 2.5:
                                    ok_ext = True
                                else:
                                    ok_ext = r_v >= max(0.06, 0.35 * max_admitted_rel) and z_v >= 1.2
                                if ok_ext:
                                    matched_toks.append(tok)
                        if matched_toks:
                            outside_tok_hits[best_bi] = matched_toks

                    if outside_tok_hits:
                        ranked_ext = sorted(
                            outside_tok_hits,
                            key=lambda bi_e: (-len(outside_tok_hits[bi_e]), _core_rank_key(bi_e)),
                        )[:6]
                        for bi_e in ranked_ext:
                            if bi_e not in admitted_set:
                                if store.blocks[bi_e].session_id not in admitted_sessions:
                                    admitted_uncov_new_sess += 1
                                    admitted_rescued_new_sess += 1
                                admitted.append(bi_e)
                                admitted_set.add(bi_e)
                                admitted_sessions.add(store.blocks[bi_e].session_id)
                                covered_tokens.update(_sb_toks(bi_e))

        core_admitted_set = set(admitted_set)

        # Additive MCQ option probing: each option selects at most 1 unadmitted block passing
        # the same semantic signal floor (`rel >= 0.08 & z >= 2.0`) so already-admitted core hits
        # never shadow genuine incremental evidence and distractor options never evict core seeds.
        rel_opt_max: np.ndarray | None = None
        priority_set: set[int] = set()
        if opt_span_scored:
            rel_opt_max = np.zeros(n_sbs, dtype=np.float32)
            for op_txt, op_raw, op_iso, oz_sp, ozc_sp, oraw_sp, ob_sp in opt_span_scored:
                op_sc = _score_sb_probe(
                    index, op_txt, op_raw, op_iso, oz_sp, ozc_sp, oraw_sp, ob_sp,
                    eff_sb_mask, eff_sp_mask, primary_sp_mask, active_bis, use_bg_med, pre_seal,
                )
                z_k = op_sc["z_scores"]
                op_rel_k = op_sc["rel_sb"]
                op_bmax_k = op_sc["b_max_sb"]
                op_cmax_k = op_sc["max_cos_sb"]
                rel_opt_max = np.maximum(rel_opt_max, op_rel_k)

                ranked_op = sorted(
                    active_bis,
                    key=lambda bi: (
                        -(float(z_k[bi]) if use_bg_med else float(op_rel_k[bi])),
                        -float(op_rel_k[bi]),
                        -float(op_bmax_k[bi]),
                        bi,
                    ),
                )
                for cand in ranked_op[:8]:
                    if cand in core_admitted_set or cand in priority_set:
                        continue
                    if use_bg_med:
                        op_z_peak = max(
                            float(z_k[cand]),
                            float(op_sc["zc_sb"][cand]),
                            float(op_sc["zc_bnd"][cand]),
                        )
                        cand_ok = float(op_rel_k[cand]) >= 0.08 and op_z_peak >= 2.0
                    else:
                        cand_ok = (
                            float(op_cmax_k[cand]) >= cfg.small_corpus_min_cos
                            or float(op_bmax_k[cand]) >= 0.8
                        )
                    if cand_ok:
                        priority_set.add(cand)
                        break

                if elig_standing_bis and _is_substantive_standing_query(op_txt):
                    bg_med_k = float(np.median(op_sc["raw_sb"][eff_sb_mask > 0]))
                    for bi in elig_standing_bis:
                        k_sp = max(
                            sum(
                                1
                                for si in index.bound_user_sidxs_per_sb[bi]
                                if eff_sp_mask[si] > 0
                            ),
                            1,
                        )
                        z_st_k = max(
                            float(op_sc["zc_sb"][bi]),
                            0.85 * (float(op_sc["zc_bnd"][bi]) - 0.35 * math.log(k_sp)),
                        )
                        if (
                            z_st_k >= standing_z_thr + 0.35
                            and float(op_sc["raw_sb"][bi]) >= bg_med_k + standing_cos_margin + 0.01
                        ):
                            opt_standing_hits.add(bi)

        # Strictly additive union of validated MCQ option anchors (zero core-hit eviction!)
        base_set = core_admitted_set | priority_set
        rel_sb = (
            core_rel_sb
            if (core_admitted_set or rel_opt_max is None)
            else np.maximum(core_rel_sb, rel_opt_max)
        )

        # Pure mathematical cross-session score dispersion & multi-event anchor spread (0 regex):
        sess_peak_rel: dict[str, float] = {}
        for bi in active_bis:
            if full_sb_vis[bi] <= 0:
                continue
            sid_b = store.blocks[bi].session_id
            r_b = float(core_rel_sb[bi])
            if sid_b not in sess_peak_rel or r_b > sess_peak_rel[sid_b]:
                sess_peak_rel[sid_b] = r_b
        active_session_count = len(sess_peak_rel)
        if core_admitted_set and active_session_count >= 2:
            rels_sorted = sorted((float(core_rel_sb[bi]) for bi in active_bis), reverse=True)
            top1_r = rels_sorted[0] if rels_sorted else 0.0
            top2_r = rels_sorted[1] if len(rels_sorted) > 1 else top1_r
            top1_z = max((float(z_scores[bi]) for bi in active_bis), default=0.0)
            if top1_r > 1e-6:
                rel_sc1 = sum(1 for r_s in sess_peak_rel.values() if r_s >= 0.55 * top1_r)
                isolated_top1 = top1_r > 1.35 * top2_r and top2_r >= 0.06
                rel_sc2 = (
                    sum(1 for r_s in sess_peak_rel.values() if r_s >= max(0.06, 0.55 * top2_r))
                    if isolated_top1
                    else rel_sc1
                )
                relevant_session_count = max(rel_sc1, rel_sc2)
                if active_session_count >= 3 and n_active_sbs >= 6:
                    q80_idx = min(len(rels_sorted) - 1, max(0, int(0.20 * len(rels_sorted)) - 1))
                    r_q80 = rels_sorted[q80_idx]
                    r_q80_ratio = r_q80 / top1_r
                    r_q80_ratio2 = (r_q80 / top2_r) if isolated_top1 else 0.0
                    flat_broad = top1_z < 3.90 and (
                        (rel_sc1 >= 3 and r_q80_ratio >= 0.50)
                        or (isolated_top1 and rel_sc2 >= 3 and r_q80_ratio2 >= 0.55 and r_q80 >= 0.05)
                    )
                    base_sessions = {
                        store.blocks[bi].session_id for bi in core_admitted_set if full_sb_vis[bi] > 0
                    }
                    max_base_rel = max((float(core_rel_sb[bi]) for bi in core_admitted_set), default=0.0)
                    hi_rel_sessions = {
                        store.blocks[bi].session_id
                        for bi in core_admitted_set
                        if full_sb_vis[bi] > 0
                        and max_base_rel > 0.0
                        and float(core_rel_sb[bi]) >= 0.45 * max_base_rel
                    }
                    explicit_multi_spread = (
                        len(base_sessions) >= 3
                        and len(hi_rel_sessions) >= 2
                        and (
                            admitted_uncov_new_sess >= 2
                            or (admitted_rescued_new_sess >= 1 and rel_sc1 >= 3 and r_q80_ratio >= 0.52)
                        )
                    )
                    broad_multi_session = bool(flat_broad or explicit_multi_spread)

        standing_woken = set(opt_standing_hits)
        if elig_standing_bis and _is_substantive_standing_query(core_q):
            if n_active_sbs >= 24:
                bg_med_cos = float(np.median(raw_cos_sb[eff_sb_mask > 0]))
                for bi in elig_standing_bis:
                    k_sp = max(
                        sum(1 for si in index.bound_user_sidxs_per_sb[bi] if eff_sp_mask[si] > 0),
                        1,
                    )
                    z_st = max(
                        float(zc_sb[bi]),
                        0.85 * (float(zc_sb_bound[bi]) - 0.35 * math.log(k_sp)),
                    )
                    if (
                        z_st >= standing_z_thr
                        and float(raw_cos_sb[bi]) >= bg_med_cos + standing_cos_margin
                    ):
                        standing_woken.add(bi)
            else:
                bm_sb_st = index.bm_sbs.score(core_q)
                bg_med_cos_sc = float(np.median(raw_cos_sb[eff_sb_mask > 0]))
                for bi in elig_standing_bis:
                    st_toks = _sb_toks(bi)
                    n_st_hits = len(q_toks_core & st_toks)
                    st_cov = n_st_hits / len(q_toks_core) if q_toks_core else 0.0
                    if (
                        float(max_cos_sb[bi]) >= cfg.small_corpus_min_cos
                        or (
                            n_active_sbs >= 10
                            and float(zc_sb[bi]) >= standing_z_thr
                            and float(raw_cos_sb[bi]) >= max(0.35, bg_med_cos_sc + standing_cos_margin)
                        )
                        or (st_cov >= 0.45 and float(bm_sb_st[bi]) > 0.0)
                        or (n_st_hits >= 2 and float(bm_sb_st[bi]) >= 0.30)
                    ):
                        standing_woken.add(bi)

        if not base_set and cfg.allow_fallback_argmax:
            fallback_argmax_used = True
            if not standing_woken:
                if 1 <= n_active_sbs < SMALL_CORPUS_N_THRESHOLD:
                    base_set = set(ranked_active[: min(3, len(ranked_active))])
                else:
                    base_set = {ranked_active[0]}

    # Score uncompiled pending hot-tail span seeds in the exact same whitened `z_sp` + BM25 space.
    hot_tail_seeds: set[int] = set()
    if cfg.enable_hot_tail and n_valid_sp > 0:
        pending_elig = (index.pending_span_mask > 0) & (eff_sp_mask > 0)
        n_prim_ht = int(np.sum(primary_sp_mask > 0))
        if np.any(pending_elig):
            if n_prim_ht >= 24:
                eff_sp_z_sig = (
                    cfg.z_sig
                    * (0.86 + 0.14 * (math.log(min(n_prim_ht, SMALL_CORPUS_N_THRESHOLD)) / math.log(float(SMALL_CORPUS_N_THRESHOLD))))
                    if n_prim_ht < SMALL_CORPUS_N_THRESHOLD
                    else cfg.z_sig
                )
                bg_med_sp_cos = float(np.median(raw_cos_sp[primary_sp_mask > 0]))
                n_nz_ht_sp = int(np.sum(b_sp[primary_sp_mask > 0] > 0))
                sem_ht_z_thr = 3.15 + max(
                    0.0, math.sqrt(2.0 * math.log(max(n_prim_ht, 2))) - math.sqrt(2.0 * math.log(120.0))
                )
                for si in np.flatnonzero(pending_elig):
                    idx_i = int(si)
                    has_sp_margin = float(b_sp[idx_i]) > 1e-6 or float(raw_cos_sp[idx_i]) >= bg_med_sp_cos + 0.08
                    if (
                        (float(z_sp[idx_i]) >= eff_sp_z_sig and has_sp_margin)
                        or (1 <= n_nz_ht_sp <= 4 and float(b_sp[idx_i]) >= 6.8 and float(z_sp[idx_i]) >= 1.90)
                        or (z_sp_opt_max is not None and float(z_sp_opt_max[idx_i]) >= eff_sp_z_sig + 0.35)
                        or (max_zb_sp < 2.5 and float(zc_sp[idx_i]) >= sem_ht_z_thr and float(raw_cos_sp[idx_i]) >= bg_med_sp_cos + 0.08)
                    ):
                        hot_tail_seeds.add(idx_i)
            else:
                bm_sp_small = index.bm_spans.score(core_q)
                for si in np.flatnonzero(pending_elig):
                    idx_i = int(si)
                    sp_toks = {t for t in tokenize_mixed(index.span_texts[idx_i]) if len(t) >= 2 and not t.startswith("~")}
                    n_sp_hits = len(q_toks_core & sp_toks)
                    sp_cov = n_sp_hits / len(q_toks_core) if q_toks_core else 0.0
                    if (
                        float(raw_cos_sp[idx_i]) >= cfg.small_corpus_min_cos
                        or (n_sp_hits >= 1 and float(bm_sp_small[idx_i]) >= 0.80)
                        or (n_sp_hits >= 1 and sp_cov >= 0.45 and float(bm_sp_small[idx_i]) > 0.0)
                        or (n_sp_hits >= 2 and float(bm_sp_small[idx_i]) >= 0.30)
                    ):
                        hot_tail_seeds.add(idx_i)

    pre_seal_payload: dict[str, Any] = {}
    if pre_seal is not None:
        need_sb = pre_seal.sb_z is None and len(index.v_sbs_iso) == len(store.blocks) and len(store.blocks) > 0
        need_sp = pre_seal.u_sp_z is None and len(index.v_spans_iso) == len(store.spans) and len(store.spans) > 0
        if need_sb or need_sp:
            for p_txt, p_raw in zip([core_q, *opt_clean], all_q_vecs, strict=True):
                p_iso = project_iso(p_raw, index.corpus_mean_vec)
                if need_sb:
                    c_sb0 = (index.v_sbs_iso @ p_iso).astype(np.float32)
                    r_sb0 = (
                        (index.v_sbs @ p_raw).astype(np.float32)
                        if (len(index.v_sbs) == len(store.blocks) and p_raw.shape[0] == index.v_sbs.shape[1])
                        else c_sb0
                    )
                    pre_seal.add_sbs(p_txt, c_sb0, index.sat_bm_sbs.raw_score(p_txt), r_sb0)
                if need_sp:
                    c_sp0 = (index.v_spans_iso @ p_iso).astype(np.float32)
                    r_sp0 = (
                        (index.v_spans @ p_raw).astype(np.float32)
                        if (len(index.v_spans) == len(store.spans) and p_raw.shape[0] == index.v_spans.shape[1])
                        else c_sp0
                    )
                    pre_seal.add_spans(p_txt, c_sp0, index.sat_bm_spans.raw_score(p_txt), r_sp0)
        pre_seal_payload = pre_seal.to_payload()

    return D2RetrievalResult(
        core_query=core_q, q_toks_core=q_toks_core,
        eff_sb_mask=eff_sb_mask, eff_sp_mask=eff_sp_mask, full_sb_vis=full_sb_vis,
        active_sb_count=n_active_sbs, valid_span_count=n_valid_sp,
        z_scores=z_scores, z_sp=z_sp, z_sp_all=z_sp_all, z_sp_opt_max=z_sp_opt_max,
        raw_cos_sb=raw_cos_sb, raw_cos_sp=raw_cos_sp, b_sb=b_sb, b_sp=b_sp,
        z_sp_opt_max_all=z_sp_opt_max_all, rel_sb=rel_sb,
        bg_med_sb_cos=bg_med_sb_cos, bg_med_sp_cos_all=bg_med_sp_cos_all,
        eff_z_sig=eff_z_sig, global_single_spike=global_single_spike,
        base_seed_bis=tuple(sorted(base_set)), standing_woken_bis=tuple(sorted(standing_woken)),
        hot_tail_sidxs=tuple(sorted(hot_tail_seeds)), fallback_argmax_used=fallback_argmax_used,
        small_store_matched=small_store_matched, query_vecs=query_vecs,
        mcq_meta={"option_count": len(opt_clean), "opt_standing_hits": tuple(sorted(opt_standing_hits))},
        pre_seal_data=pre_seal_payload,
        broad_multi_session=broad_multi_session,
        active_session_count=active_session_count,
        relevant_session_count=relevant_session_count,
    )
