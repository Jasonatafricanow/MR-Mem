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

    def _recompute_idf(self) -> None:
        self.avgdl = self._total_len / max(self.n, 1)
        eff_avgdl = max(self.avgdl, 1e-6)
        k1 = self.k1
        b = self.b
        self._denom_base = [k1 * (1.0 - b + b * dl / eff_avgdl) for dl in self.doc_lens]
        self.idf = {
            w: math.log(1.0 + (self.n - freq + 0.5) / (freq + 0.5))
            for w, freq in self.df.items()
            if freq > 0
        }

    def append_docs(self, new_docs: Sequence[str]) -> None:
        if not new_docs:
            return
        prev_n = self.n
        touched_words: set[str] = set()
        new_dls: list[int] = []
        for d in new_docs:
            idx = self.n
            toks = tokenize_mixed(d)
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
            for w in touched_words:
                freq = self.df.get(w, 0)
                if freq > 0:
                    self.idf[w] = math.log(1.0 + (self.n - freq + 0.5) / (freq + 0.5))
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
        toks = tokenize_mixed(new_doc)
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

    def score(self, query: str) -> np.ndarray:
        scores = np.zeros(self.n, dtype=np.float32)
        if self.n == 0:
            return scores
        q_toks = tokenize_mixed(query)
        if not q_toks:
            return scores
        acc: dict[int, float] = {}
        k1_plus_1 = self.k1 + 1.0
        denom_base = self._denom_base
        postings = self._postings
        idf = self.idf
        exact_by_stem: dict[str, set[int]] = {}
        for tok in q_toks:
            if tok.startswith("~"):
                continue
            post = postings.get(tok)
            if not post:
                continue
            idf_t = idf.get(tok, 0.0)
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
        for tok in q_toks:
            if not tok.startswith("~"):
                continue
            post = postings.get(tok)
            if not post:
                continue
            idf_t = idf.get(tok, 0.0)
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


class SaturatedBM25:
    """
    Specificity-filtered Okapi BM25 with O(Delta) incremental append/replace support:
    - Eliminates conversational stop-word bigrams (`df > max_df_ratio * N` when `N >= 50` contributes 0.0).
    - Exposes uncompressed `raw_score(query)` for Stouffer whitened two-channel null Z-score standardization.
    """

    def __init__(
        self,
        docs: Sequence[str],
        k1: float = 1.5,
        b: float = 0.75,
        k_sat: float = 7.0,
        max_df_ratio: float = 0.08,
    ):
        self.k1 = k1
        self.b = b
        self.k_sat = k_sat
        self.max_df_ratio = max_df_ratio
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

    def _recompute_idf(self) -> None:
        self.avgdl = self._total_len / max(self.n, 1)
        eff_avgdl = max(self.avgdl, 1e-6)
        k1 = self.k1
        b = self.b
        self._denom_base = [k1 * (1.0 - b + b * dl / eff_avgdl) for dl in self.doc_lens]
        max_df = max(3, int(self.max_df_ratio * self.n)) if self.n >= 50 else self.n + 1
        self.idf = {
            w: math.log(1.0 + (self.n - freq + 0.5) / (freq + 0.5))
            for w, freq in self.df.items()
            if 0 < freq <= max_df
        }

    def append_docs(self, new_docs: Sequence[str]) -> None:
        if not new_docs:
            return
        prev_n = self.n
        touched_words: set[str] = set()
        new_dls: list[int] = []
        for d in new_docs:
            idx = self.n
            toks = [t for t in tokenize_mixed(d) if len(t) >= 2]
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
            max_df = max(3, int(self.max_df_ratio * self.n)) if self.n >= 50 else self.n + 1
            for w in touched_words:
                freq = self.df.get(w, 0)
                if 0 < freq <= max_df:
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
        toks = [t for t in tokenize_mixed(new_doc) if len(t) >= 2]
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

    def raw_score(self, query: str) -> np.ndarray:
        raw = np.zeros(self.n, dtype=np.float32)
        if self.n == 0:
            return raw
        q_toks = [t for t in tokenize_mixed(query) if t in self.idf]
        if not q_toks:
            return raw
        q_set = list(dict.fromkeys(q_toks))
        acc: dict[int, float] = {}
        k1_plus_1 = self.k1 + 1.0
        denom_base = self._denom_base
        postings = self._postings
        idf = self.idf
        exact_by_stem: dict[str, set[int]] = {}
        for tok in q_set:
            if tok.startswith("~"):
                continue
            post = postings.get(tok)
            if not post:
                continue
            idf_t = idf[tok]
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
        for tok in q_set:
            if not tok.startswith("~"):
                continue
            post = postings.get(tok)
            if not post:
                continue
            idf_t = idf[tok]
            covered = exact_by_stem.get(tok)
            for idx, freq in post.items():
                if covered and idx in covered:
                    continue
                acc[idx] = (
                    acc.get(idx, 0.0)
                    + 0.85 * idf_t * (freq * k1_plus_1) / (freq + denom_base[idx])
                )
        for idx, val in acc.items():
            raw[idx] = val
        return raw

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
        opt_lines = [
            ln.lstrip("- ").strip() for ln in tail.splitlines() if ln.strip().startswith("-")
        ]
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
    elastic_rel_ratio: float = 0.72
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


def retrieve_d2_seeds(
    index: TrueSpanIndex,
    raw_query: str,
    *,
    params: D2ScoringParams | None = None,
    masks: D2QueryMasks | None = None,
) -> D2RetrievalResult:
    """Execute pure D2 span/SB whitened Null-Z scoring, MCQ option probing, standing wakeup & pending hot-tail seed admission."""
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
    if q_raw.shape[0] == index.corpus_mean_vec.shape[1]:
        q_c = q_raw - index.corpus_mean_vec[0]
        q_iso = (q_c / (float(np.linalg.norm(q_c)) + 1e-12)).astype(np.float32)
    else:
        q_iso = q_raw

    primary_sp_mask = eff_sp_mask * index.admitted_span_mask
    if float(np.sum(primary_sp_mask > 0)) <= 0:
        primary_sp_mask = eff_sp_mask

    has_forgets_in_store = any(bool(b.forgets) for b in store.blocks)
    pre_seal_sb_ranks: dict[int, int] = {}
    pre_seal_u_sp_ranks: dict[int, int] = {}
    pre_seal_a_sp_ranks: dict[int, int] = {}
    pre_seal_sb_z: np.ndarray | None = None
    pre_seal_sb_iso: np.ndarray | None = None
    pre_seal_sb_raw: np.ndarray | None = None
    pre_seal_u_sp_z: np.ndarray | None = None
    pre_seal_u_sp_iso: np.ndarray | None = None
    pre_seal_u_sp_raw: np.ndarray | None = None
    pre_seal_a_sp_z: np.ndarray | None = None
    pre_seal_a_sp_iso: np.ndarray | None = None
    pre_seal_top_act_sb_iso: float = 0.0
    pre_seal_top_act_sb_raw: float = 0.0
    pre_seal_top_act_u_sp_iso: float = 0.0
    pre_seal_top_act_u_sp_raw: float = 0.0
    pre_seal_top_act_a_sp_iso: float = 0.0
    pre_all_sb_mask: np.ndarray | None = (
        np.ones(len(store.blocks), dtype=np.float32) if has_forgets_in_store else None
    )
    pre_all_sp_mask: np.ndarray | None = (
        np.ones(len(store.spans), dtype=np.float32) if has_forgets_in_store else None
    )
    pre_user_sp_mask: np.ndarray | None = (
        np.array([1.0 if sp.role != "assistant" else 0.0 for sp in store.spans], dtype=np.float32)
        if has_forgets_in_store
        else None
    )

    def _accum_pre_seal_spans(
        c_sp_k: np.ndarray, b_sp_k: np.ndarray, raw_sp_k: np.ndarray
    ) -> None:
        nonlocal pre_seal_u_sp_z, pre_seal_u_sp_iso, pre_seal_u_sp_raw
        nonlocal pre_seal_a_sp_z, pre_seal_a_sp_iso
        nonlocal pre_seal_top_act_u_sp_iso, pre_seal_top_act_u_sp_raw, pre_seal_top_act_a_sp_iso
        if not has_forgets_in_store or len(c_sp_k) != len(store.spans) or len(store.spans) == 0:
            return
        assert pre_user_sp_mask is not None and pre_all_sp_mask is not None
        z_u_k, _, _ = _compute_whitened_null_z_detailed(
            c_sp_k, b_sp_k, pre_user_sp_mask, c_raw=raw_sp_k
        )
        z_a_k, _, _ = _compute_whitened_null_z_detailed(
            c_sp_k, b_sp_k, pre_all_sp_mask, c_raw=raw_sp_k
        )
        for rk, si in enumerate(np.argsort(-z_u_k)[:24]):
            si_i = int(si)
            if pre_user_sp_mask[si_i] > 0 and (
                si_i not in pre_seal_u_sp_ranks or rk < pre_seal_u_sp_ranks[si_i]
            ):
                pre_seal_u_sp_ranks[si_i] = rk
        for rk, si in enumerate(np.argsort(-z_a_k)[:24]):
            si_i = int(si)
            if si_i not in pre_seal_a_sp_ranks or rk < pre_seal_a_sp_ranks[si_i]:
                pre_seal_a_sp_ranks[si_i] = rk
        pre_seal_u_sp_z = z_u_k if pre_seal_u_sp_z is None else np.maximum(pre_seal_u_sp_z, z_u_k)
        pre_seal_u_sp_iso = (
            c_sp_k.copy() if pre_seal_u_sp_iso is None else np.maximum(pre_seal_u_sp_iso, c_sp_k)
        )
        pre_seal_u_sp_raw = (
            raw_sp_k.copy()
            if pre_seal_u_sp_raw is None
            else np.maximum(pre_seal_u_sp_raw, raw_sp_k)
        )
        pre_seal_a_sp_z = z_a_k if pre_seal_a_sp_z is None else np.maximum(pre_seal_a_sp_z, z_a_k)
        pre_seal_a_sp_iso = (
            c_sp_k.copy() if pre_seal_a_sp_iso is None else np.maximum(pre_seal_a_sp_iso, c_sp_k)
        )
        unsealed_u = (eff_sp_mask > 0) & (pre_user_sp_mask > 0)
        if np.any(unsealed_u):
            pre_seal_top_act_u_sp_iso = max(
                pre_seal_top_act_u_sp_iso, float(np.max(c_sp_k[unsealed_u]))
            )
            pre_seal_top_act_u_sp_raw = max(
                pre_seal_top_act_u_sp_raw, float(np.max(raw_sp_k[unsealed_u]))
            )
        if np.any(eff_sp_mask > 0):
            pre_seal_top_act_a_sp_iso = max(
                pre_seal_top_act_a_sp_iso, float(np.max(c_sp_k[eff_sp_mask > 0]))
            )

    def _accum_pre_seal_sbs(
        c_sb_k: np.ndarray, b_sb_k: np.ndarray, raw_sb_k: np.ndarray
    ) -> None:
        nonlocal pre_seal_sb_z, pre_seal_sb_iso, pre_seal_sb_raw
        nonlocal pre_seal_top_act_sb_iso, pre_seal_top_act_sb_raw
        if not has_forgets_in_store or len(c_sb_k) != len(store.blocks) or len(store.blocks) == 0:
            return
        assert pre_all_sb_mask is not None
        z_sb_k, _, _ = _compute_whitened_null_z_detailed(
            c_sb_k, b_sb_k, pre_all_sb_mask, c_raw=raw_sb_k
        )
        for rk, bi in enumerate(np.argsort(-z_sb_k)[:20]):
            bi_i = int(bi)
            if bi_i not in pre_seal_sb_ranks or rk < pre_seal_sb_ranks[bi_i]:
                pre_seal_sb_ranks[bi_i] = rk
        pre_seal_sb_z = z_sb_k if pre_seal_sb_z is None else np.maximum(pre_seal_sb_z, z_sb_k)
        pre_seal_sb_iso = (
            c_sb_k.copy() if pre_seal_sb_iso is None else np.maximum(pre_seal_sb_iso, c_sb_k)
        )
        pre_seal_sb_raw = (
            raw_sb_k.copy()
            if pre_seal_sb_raw is None
            else np.maximum(pre_seal_sb_raw, raw_sb_k)
        )
        if np.any(eff_sb_mask > 0):
            pre_seal_top_act_sb_iso = max(
                pre_seal_top_act_sb_iso, float(np.max(c_sb_k[eff_sb_mask > 0]))
            )
            pre_seal_top_act_sb_raw = max(
                pre_seal_top_act_sb_raw, float(np.max(raw_sb_k[eff_sb_mask > 0]))
            )

    if n_valid_sp > 0 and len(index.v_spans_iso) == len(store.spans):
        c_sp = (index.v_spans_iso @ q_iso).astype(np.float32)
        raw_cos_sp = (
            (index.v_spans @ q_raw).astype(np.float32)
            if (len(index.v_spans) == len(store.spans) and q_raw.shape[0] == index.v_spans.shape[1])
            else c_sp
        )
        b_sp = index.sat_bm_spans.raw_score(core_q)
        _accum_pre_seal_spans(c_sp, b_sp, raw_cos_sp)
        z_sp, zc_sp, max_zb_sp = _compute_whitened_null_z_detailed(
            c_sp, b_sp, primary_sp_mask, c_raw=raw_cos_sp
        )
        z_sp_all = (
            z_sp
            if np.array_equal(primary_sp_mask, eff_sp_mask)
            else _compute_whitened_null_z_detailed(c_sp, b_sp, eff_sp_mask, c_raw=raw_cos_sp)[0]
        )
    else:
        c_sp = np.zeros(len(store.spans), dtype=np.float32)
        b_sp = np.zeros(len(store.spans), dtype=np.float32)
        z_sp = np.full(len(store.spans), -999.0, dtype=np.float32)
        z_sp_all = z_sp
        zc_sp = np.full(len(store.spans), -999.0, dtype=np.float32)
        raw_cos_sp = np.zeros(len(store.spans), dtype=np.float32)
        max_zb_sp = 0.0

    q_toks_core = frozenset(
        t for t in tokenize_mixed(core_q) if len(t) >= 2 and not t.startswith("~")
    )

    z_sp_opt_max: np.ndarray | None = None
    z_sp_opt_max_all: np.ndarray | None = None
    if opt_clean and opt_vecs is not None:
        if n_valid_sp > 0 and len(index.v_spans_iso) == len(store.spans):
            z_sp_opt_max = np.full(len(store.spans), -999.0, dtype=np.float32)
            same_sp_mask = np.array_equal(primary_sp_mask, eff_sp_mask)
            z_sp_opt_max_all = (
                None if same_sp_mask else np.full(len(store.spans), -999.0, dtype=np.float32)
            )
            for op_txt, op_raw in zip(opt_clean, opt_vecs, strict=True):
                if op_raw.shape[0] == index.corpus_mean_vec.shape[1]:
                    op_c = op_raw - index.corpus_mean_vec[0]
                    op_iso = (op_c / (float(np.linalg.norm(op_c)) + 1e-12)).astype(np.float32)
                else:
                    op_iso = op_raw
                op_c_sp = (index.v_spans_iso @ op_iso).astype(np.float32)
                op_b_sp = index.sat_bm_spans.raw_score(op_txt)
                op_raw_sp = (
                    (index.v_spans @ op_raw).astype(np.float32)
                    if (
                        len(index.v_spans) == len(store.spans)
                        and op_raw.shape[0] == index.v_spans.shape[1]
                    )
                    else None
                )
                _accum_pre_seal_spans(op_c_sp, op_b_sp, op_raw_sp if op_raw_sp is not None else op_c_sp)
                z_sp_k, _, _ = _compute_whitened_null_z_detailed(
                    op_c_sp,
                    op_b_sp,
                    primary_sp_mask,
                    c_raw=op_raw_sp,
                )
                z_sp_opt_max = np.maximum(z_sp_opt_max, z_sp_k)
                if z_sp_opt_max_all is not None:
                    z_sp_k_all, _, _ = _compute_whitened_null_z_detailed(
                        op_c_sp,
                        op_b_sp,
                        eff_sp_mask,
                        c_raw=op_raw_sp,
                    )
                    z_sp_opt_max_all = np.maximum(z_sp_opt_max_all, z_sp_k_all)
            if same_sp_mask:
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
        c_sb = (index.v_sbs_iso @ q_iso).astype(np.float32)
        raw_cos_sb = (
            (index.v_sbs @ q_raw).astype(np.float32)
            if (len(index.v_sbs) == n_sbs and q_raw.shape[0] == index.v_sbs.shape[1])
            else c_sb
        )
        b_sb = index.sat_bm_sbs.raw_score(core_q)
        _accum_pre_seal_sbs(c_sb, b_sb, raw_cos_sb)
        z_sb_direct, zc_sb, _ = _compute_whitened_null_z_detailed(
            c_sb, b_sb, eff_sb_mask, c_raw=raw_cos_sb
        )

        z_sb_bound = np.array(
            [
                max(
                    (float(z_sp[si]) for si in sidxs if eff_sp_mask[si] > 0),
                    default=float(z_sb_direct[bi]),
                )
                for bi, sidxs in enumerate(index.bound_user_sidxs_per_sb)
            ],
            dtype=np.float32,
        )
        zc_sb_bound = np.array(
            [
                max(
                    (float(zc_sp[si]) for si in sidxs if eff_sp_mask[si] > 0),
                    default=float(zc_sb[bi]),
                )
                for bi, sidxs in enumerate(index.bound_user_sidxs_per_sb)
            ],
            dtype=np.float32,
        )
        z_raw = 0.50 * z_sb_direct + 0.50 * z_sb_bound
        active_vals = z_raw[eff_sb_mask > 0]
        med = float(np.median(active_vals))
        scale_mad = _robust_null_scale(
            active_vals, right_tail_ratio_trigger=1.20, min_ratio_to_mad=0.72
        )
        bg_std = _trimmed_bg_std(active_vals, upper_quantile=0.85)
        mad = max(scale_mad, 0.5 * bg_std, 1e-4)
        z_scores = np.where(eff_sb_mask > 0, (z_raw - med) / mad, -999.0).astype(np.float32)

        use_bg_med = n_active_sbs >= 4
        bg_med_sb_cos = float(np.median(raw_cos_sb[eff_sb_mask > 0])) if use_bg_med else 0.0
        bg_med_sp_cos_all = (
            float(np.median(raw_cos_sp[primary_sp_mask > 0]))
            if (use_bg_med and float(np.sum(primary_sp_mask > 0)) > 0)
            else bg_med_sb_cos
        )

        active_bis = [int(i) for i in np.flatnonzero(eff_sb_mask > 0)]
        max_cos_sb = np.zeros(n_sbs, dtype=np.float32)
        b_max_sb = np.zeros(n_sbs, dtype=np.float32)
        for bi in active_bis:
            sp_vis = [si for si in index.bound_user_sidxs_per_sb[bi] if eff_sp_mask[si] > 0]
            best_c = max(
                [float(raw_cos_sb[bi]), *(float(raw_cos_sp[si]) for si in sp_vis)]
            )
            c_ex = max(
                [
                    0.0,
                    float(raw_cos_sb[bi]) - bg_med_sb_cos,
                    *(float(raw_cos_sp[si]) - bg_med_sp_cos_all for si in sp_vis),
                ]
            )
            bm_bi = max(
                [float(b_sb[bi]), *(float(b_sp[si]) for si in sp_vis)]
            )
            max_cos_sb[bi] = best_c
            rel_sb[bi] = c_ex
            b_max_sb[bi] = bm_bi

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

        z_opt_max: np.ndarray | None = None
        rel_opt_max: np.ndarray | None = None
        b_opt_max: np.ndarray | None = None
        cos_opt_max: np.ndarray | None = None
        priority_anchors: list[int] = []
        if opt_clean and opt_vecs is not None:
            z_opt_max = np.full(n_sbs, -999.0, dtype=np.float32)
            rel_opt_max = np.zeros(n_sbs, dtype=np.float32)
            b_opt_max = np.zeros(n_sbs, dtype=np.float32)
            cos_opt_max = np.zeros(n_sbs, dtype=np.float32)
            has_v_sbs = len(index.v_sbs) == n_sbs
            has_v_sps = len(index.v_spans) == len(store.spans)
            for op_txt, op_raw in zip(opt_clean, opt_vecs, strict=True):
                if op_raw.shape[0] == index.corpus_mean_vec.shape[1]:
                    op_c = op_raw - index.corpus_mean_vec[0]
                    op_iso = (op_c / (float(np.linalg.norm(op_c)) + 1e-12)).astype(np.float32)
                else:
                    op_iso = op_raw
                op_raw_sp = (
                    (index.v_spans @ op_raw).astype(np.float32)
                    if (has_v_sps and op_raw.shape[0] == index.v_spans.shape[1])
                    else np.zeros(len(store.spans), dtype=np.float32)
                )
                op_raw_sb = (
                    (index.v_sbs @ op_raw).astype(np.float32)
                    if (has_v_sbs and op_raw.shape[0] == index.v_sbs.shape[1])
                    else (index.v_sbs_iso @ op_iso).astype(np.float32)
                )
                op_b_sp = (
                    index.sat_bm_spans.raw_score(op_txt)
                    if n_valid_sp > 0
                    else np.zeros(len(store.spans), dtype=np.float32)
                )
                op_b_sb = index.sat_bm_sbs.raw_score(op_txt)
                z_sp_k, zc_sp_k, _ = (
                    _compute_whitened_null_z_detailed(
                        (index.v_spans_iso @ op_iso).astype(np.float32),
                        op_b_sp,
                        primary_sp_mask,
                        c_raw=op_raw_sp if has_v_sps else None,
                    )
                    if (n_valid_sp > 0 and len(index.v_spans_iso) == len(store.spans))
                    else (
                        np.full(len(store.spans), -999.0, dtype=np.float32),
                        np.full(len(store.spans), -999.0, dtype=np.float32),
                        0.0,
                    )
                )
                op_c_sb = (index.v_sbs_iso @ op_iso).astype(np.float32)
                _accum_pre_seal_sbs(op_c_sb, op_b_sb, op_raw_sb)
                z_dir_k, zc_sb_k, _ = _compute_whitened_null_z_detailed(
                    op_c_sb,
                    op_b_sb,
                    eff_sb_mask,
                    c_raw=op_raw_sb if has_v_sbs else None,
                )
                z_bnd_k = np.array(
                    [
                        max(
                            (float(z_sp_k[si]) for si in sidxs if eff_sp_mask[si] > 0),
                            default=float(z_dir_k[bi]),
                        )
                        for bi, sidxs in enumerate(index.bound_user_sidxs_per_sb)
                    ],
                    dtype=np.float32,
                )
                zc_bnd_k = np.array(
                    [
                        max(
                            (float(zc_sp_k[si]) for si in sidxs if eff_sp_mask[si] > 0),
                            default=float(zc_sb_k[bi]),
                        )
                        for bi, sidxs in enumerate(index.bound_user_sidxs_per_sb)
                    ],
                    dtype=np.float32,
                )
                zr_k = 0.50 * z_dir_k + 0.50 * z_bnd_k
                av_k = zr_k[eff_sb_mask > 0]
                med_k = float(np.median(av_k))
                mad_k = max(
                    _robust_null_scale(
                        av_k, right_tail_ratio_trigger=1.20, min_ratio_to_mad=0.72
                    ),
                    0.5 * _trimmed_bg_std(av_k, upper_quantile=0.85),
                    1e-4,
                )
                z_k = np.where(eff_sb_mask > 0, (zr_k - med_k) / mad_k, -999.0).astype(np.float32)
                bg_sb_k = float(np.median(op_raw_sb[eff_sb_mask > 0])) if use_bg_med else 0.0
                bg_sp_k = (
                    float(np.median(op_raw_sp[primary_sp_mask > 0]))
                    if (use_bg_med and float(np.sum(primary_sp_mask > 0)) > 0)
                    else bg_sb_k
                )
                op_rel_k = np.zeros(n_sbs, dtype=np.float32)
                op_bmax_k = np.zeros(n_sbs, dtype=np.float32)
                op_cmax_k = np.zeros(n_sbs, dtype=np.float32)
                for bi in active_bis:
                    sp_vis = [si for si in index.bound_user_sidxs_per_sb[bi] if eff_sp_mask[si] > 0]
                    op_cmax_k[bi] = max(
                        [float(op_raw_sb[bi]), *(float(op_raw_sp[si]) for si in sp_vis)]
                    )
                    op_rel_k[bi] = max(
                        [
                            0.0,
                            float(op_raw_sb[bi]) - bg_sb_k,
                            *(float(op_raw_sp[si]) - bg_sp_k for si in sp_vis),
                        ]
                    )
                    op_bmax_k[bi] = max(
                        [float(op_b_sb[bi]), *(float(op_b_sp[si]) for si in sp_vis)]
                    )
                z_opt_max = np.maximum(z_opt_max, z_k)
                rel_opt_max = np.maximum(rel_opt_max, op_rel_k)
                b_opt_max = np.maximum(b_opt_max, op_bmax_k)
                cos_opt_max = np.maximum(cos_opt_max, op_cmax_k)

                op_top = max(
                    active_bis,
                    key=lambda bi: (
                        float(z_k[bi]) if use_bg_med else float(op_rel_k[bi]),
                        float(op_rel_k[bi]),
                        float(op_bmax_k[bi]),
                        -bi,
                    ),
                )
                op_has_sig = (
                    float(op_bmax_k[op_top]) >= (0.8 if n_active_sbs < 50 else 1e-6)
                    or (
                        float(op_rel_k[op_top]) >= 0.08
                        and (
                            max(float(z_k[op_top]), float(zc_sb_k[op_top]), float(zc_bnd_k[op_top]))
                            >= 2.0
                            or float(op_cmax_k[op_top]) >= cfg.small_corpus_min_cos
                        )
                        if use_bg_med
                        else float(op_cmax_k[op_top]) >= cfg.small_corpus_min_cos
                    )
                )
                if op_has_sig and op_top not in priority_anchors:
                    priority_anchors.append(op_top)

                if elig_standing_bis and _is_substantive_standing_query(op_txt):
                    bg_med_k = float(np.median(op_raw_sb[eff_sb_mask > 0]))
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
                            float(zc_sb_k[bi]),
                            0.85 * (float(zc_bnd_k[bi]) - 0.35 * math.log(k_sp)),
                        )
                        if (
                            z_st_k >= standing_z_thr + 0.35
                            and float(op_raw_sb[bi]) >= bg_med_k + standing_cos_margin + 0.01
                        ):
                            opt_standing_hits.add(bi)

        eff_rel = (
            np.maximum(rel_sb, rel_opt_max) if rel_opt_max is not None else rel_sb
        )
        eff_b = np.maximum(b_max_sb, b_opt_max) if b_opt_max is not None else b_max_sb
        eff_cos = (
            np.maximum(max_cos_sb, cos_opt_max) if cos_opt_max is not None else max_cos_sb
        )
        rel_sb = eff_rel

        # Scale-free elastic anchor selection over top-16 candidate pool (zero magic Z-threshold soup):
        # 1) Single signal floor separates literal zero-signal OOD from answerable queries;
        # 2) Rank-1 + MCQ priority anchors admitted cleanly;
        # 3) Relative relevance cliff (cond_a), uncovered rare/numeric token coverage (cond_b),
        #    and direct strong kernel edge connectivity (cond_c) elastically gather multi-anchors.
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

        q_subst = {
            t
            for t in q_toks_core
            if t not in _ELASTIC_STOPWORDS
        }

        def _sb_rank_key(bi: int) -> tuple[float, float, int]:
            if use_bg_med:
                z_rank = max(
                    float(z_scores[bi]),
                    float(z_opt_max[bi]) if z_opt_max is not None else -999.0,
                )
                return (-z_rank, -float(eff_rel[bi]), bi)
            sat_b = float(eff_b[bi]) / (float(eff_b[bi]) + 7.0) if float(eff_b[bi]) > 0.0 else 0.0
            return (-(float(eff_rel[bi]) + 0.25 * sat_b), -float(eff_cos[bi]), bi)

        ranked_active = sorted(active_bis, key=_sb_rank_key)
        pool_cap = max(1, int(cfg.elastic_pool_size))
        pool = list(ranked_active[:pool_cap])
        top_rel_bi = max(active_bis, key=lambda bi: (float(eff_rel[bi]), float(eff_b[bi]), -bi))
        if top_rel_bi not in pool:
            pool.append(top_rel_bi)
        for pa in priority_anchors:
            if pa not in pool:
                pool.append(pa)

        cand_toks: dict[int, set[str]] = {bi: _sb_toks(bi) for bi in pool}

        def _has_signal(bi: int) -> bool:
            bm_v = float(eff_b[bi])
            if bm_v > 0.0:
                if n_active_sbs >= 50 or bm_v >= 0.8 or bool(q_subst & cand_toks[bi]):
                    return True
            if not use_bg_med:
                return float(eff_cos[bi]) >= cfg.small_corpus_min_cos
            if float(eff_rel[bi]) < 0.08:
                return False
            z_peak = max(
                float(z_scores[bi]),
                float(zc_sb[bi]),
                float(zc_sb_bound[bi]),
                float(z_opt_max[bi]) if z_opt_max is not None else -999.0,
            )
            return z_peak >= 2.0 or float(eff_cos[bi]) >= cfg.small_corpus_min_cos

        admitted: list[int] = []
        admitted_set: set[int] = set()
        if _has_signal(pool[0]):
            admitted.append(pool[0])
            admitted_set.add(pool[0])
        elif _has_signal(top_rel_bi):
            admitted.append(top_rel_bi)
            admitted_set.add(top_rel_bi)
        for pa in priority_anchors:
            if pa not in admitted_set and _has_signal(pa):
                admitted.append(pa)
                admitted_set.add(pa)

        admitted_uncov_new_sess = 0
        admitted_rescued_new_sess = 0
        top1_z_all = max(
            (
                max(
                    float(z_scores[bi_a]),
                    float(z_opt_max[bi_a]) if z_opt_max is not None else -999.0,
                )
                for bi_a in active_bis
            ),
            default=0.0,
        )

        if admitted:
            df_pool: dict[str, int] = {}
            for bi in pool:
                for t in cand_toks[bi]:
                    if t in q_subst:
                        df_pool[t] = df_pool.get(t, 0) + 1
            rare_cap = 1 if len(pool) <= 4 else 2
            q_specific = {
                t
                for t in q_subst
                if any(c.isdigit() for c in t) or (0 < df_pool.get(t, 0) <= rare_cap)
            }
            covered_tokens: set[str] = set()
            for a in admitted:
                covered_tokens.update(cand_toks[a])
            max_admitted_rel = max((float(eff_rel[a]) for a in admitted), default=0.0)
            max_admitted_cos = max((float(eff_cos[a]) for a in admitted), default=0.0)
            max_admitted_b = max((float(eff_b[a]) for a in admitted), default=0.0)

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
                z_cand = max(
                    float(z_scores[bi]),
                    float(z_opt_max[bi]) if z_opt_max is not None else -999.0,
                )
                if use_bg_med:
                    if max_admitted_rel > 0.0:
                        cond_a = (
                            (
                                float(eff_rel[bi]) >= cfg.elastic_rel_ratio * max_admitted_rel
                                or (
                                    top1_z_all >= 4.0
                                    and z_cand >= 2.0
                                    and float(eff_rel[bi]) >= max(0.10, 0.40 * max_admitted_rel)
                                )
                                or (
                                    is_new_sess
                                    and float(z_scores[bi]) >= cfg.z_sig
                                    and float(eff_rel[bi]) >= 0.55 * max_admitted_rel
                                )
                            )
                            and _has_signal(bi)
                        )
                    else:
                        cond_a = (
                            max_admitted_b > 0.0
                            and float(eff_b[bi]) >= cfg.elastic_lex_ratio * max_admitted_b
                        )
                elif max_admitted_rel > 0.0 or max_admitted_cos > 0.0:
                    cond_a = (
                        (
                            (
                                max_admitted_rel > 0.0
                                and float(eff_rel[bi]) >= cfg.elastic_rel_ratio * max_admitted_rel
                            )
                            or (
                                max_admitted_cos > 0.0
                                and float(eff_cos[bi]) >= cfg.elastic_rel_ratio * max_admitted_cos
                            )
                        )
                        and _has_signal(bi)
                    )
                else:
                    cond_a = (
                        max_admitted_b > 0.0
                        and float(eff_b[bi]) >= cfg.elastic_lex_ratio * max_admitted_b
                    )
                uncovered = q_specific - covered_tokens
                uncov_hits = uncovered & cand_toks[bi] if uncovered else set()
                if uncov_hits:
                    has_exact_entity = any(
                        any(c.isdigit() for c in tok) or (tok.isascii() and len(tok) >= 3)
                        for tok in uncov_hits
                    )
                    cond_b = (
                        (float(eff_rel[bi]) > 0.0 or float(eff_b[bi]) > 0.0)
                        if has_exact_entity
                        else (
                            float(eff_rel[bi]) >= max(0.08, 0.35 * max_admitted_rel)
                            if max_admitted_rel > 0.0
                            else float(eff_b[bi]) > 0.0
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
                    if float(eff_rel[bi]) > max_admitted_rel:
                        max_admitted_rel = float(eff_rel[bi])
                    if float(eff_cos[bi]) > max_admitted_cos:
                        max_admitted_cos = float(eff_cos[bi])
                    if float(eff_b[bi]) > max_admitted_b:
                        max_admitted_b = float(eff_b[bi])

            # Eliminate the pool[:16] blindspot for multi-event / multi-entity queries via O(1)
            # inverted set intersection across all active visible SBs (bounded, zero regex).
            if len(active_bis) > len(pool):
                uncov_ext = [
                    t
                    for t in (q_subst - covered_tokens)
                    if any(c.isdigit() for c in t)
                    or (not t.isascii() and len(t) >= 2)
                    or (t.isascii() and len(t) >= 4)
                ]
                if uncov_ext:
                    active_set = set(active_bis)
                    pool_set = set(pool)
                    rare_df_cap = max(2, min(4, int(0.04 * n_active_sbs)))
                    sb_posts = index.sat_bm_sbs._postings
                    sp_posts = index.sat_bm_spans._postings
                    sb_idf = index.sat_bm_sbs.idf
                    sp_idf = index.sat_bm_spans.idf
                    outside_tok_hits: dict[int, list[str]] = {}
                    outside_cand_meta: dict[int, list[tuple[str, int]]] = {}
                    for tok in uncov_ext:
                        in_sb_idf = tok in sb_idf
                        in_sp_idf = tok in sp_idf
                        if not in_sb_idf and not in_sp_idf:
                            continue
                        hit_bis: set[int] = set()
                        if in_sb_idf:
                            for bi_h in sb_posts.get(tok, ()):
                                if bi_h in active_set:
                                    hit_bis.add(bi_h)
                        if in_sp_idf:
                            for si_h in sp_posts.get(tok, ()):
                                if eff_sp_mask[si_h] > 0 and index.admitted_span_mask[si_h] > 0:
                                    for bi_h in index.parent_sbs_per_span[si_h]:
                                        if bi_h in active_set:
                                            hit_bis.add(bi_h)
                        if not hit_bis or len(hit_bis) > rare_df_cap or (hit_bis & admitted_set):
                            continue
                        best_bi = min(hit_bis, key=_sb_rank_key)
                        if best_bi in pool_set:
                            continue
                        outside_cand_meta.setdefault(best_bi, []).append((tok, len(hit_bis)))

                    for best_bi, tok_df_list in outside_cand_meta.items():
                        r_v = float(eff_rel[best_bi])
                        z_v = float(z_scores[best_bi])
                        b_v = float(eff_b[best_bi])
                        is_uncov_sess = store.blocks[best_bi].session_id not in admitted_sessions
                        matched_toks: list[str] = []
                        if len(tok_df_list) >= 2 and (r_v > 0.0 or b_v >= 2.5):
                            matched_toks = [t for t, _ in tok_df_list]
                        else:
                            for tok, df_tok in tok_df_list:
                                if any(c.isdigit() for c in tok):
                                    ok_ext = r_v > 0.0 or z_v >= 0.8 or (is_uncov_sess and b_v >= 2.0)
                                elif df_tok == 1 and is_uncov_sess and b_v >= 2.5:
                                    ok_ext = True
                                else:
                                    ok_ext = (
                                        r_v >= max(0.06, 0.35 * max_admitted_rel)
                                        and z_v >= 1.2
                                    )
                                if ok_ext:
                                    matched_toks.append(tok)
                        if matched_toks:
                            outside_tok_hits[best_bi] = matched_toks

                    if outside_tok_hits:
                        ranked_ext = sorted(
                            outside_tok_hits,
                            key=lambda bi_e: (-len(outside_tok_hits[bi_e]), _sb_rank_key(bi_e)),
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

            base_set = admitted_set

        # Pure mathematical cross-session score dispersion & multi-event anchor spread (0 regex):
        # Strictly disabled when `active_session_count < 3` (single/dual-session stores stay 0).
        # Triggers on >=3 sessions via either:
        # (a) flat broad dispersion across >=3 sessions (outlier-robust to a single isolated
        #     top-1 SB spike via top-2 reference when `top1_r > 1.35 * top2_r`), or
        # (b) explicit multi-session anchor spread where `base_set` already spans >=3 sessions
        #     with >=2 high-excess sessions and uncovered-token expansion across sessions (even
        #     when one listed event produces a sharp `top1_z >= 3.90`).
        sess_peak_rel: dict[str, float] = {}
        for bi in active_bis:
            if full_sb_vis[bi] <= 0:
                continue
            sid_b = store.blocks[bi].session_id
            r_b = float(eff_rel[bi])
            if sid_b not in sess_peak_rel or r_b > sess_peak_rel[sid_b]:
                sess_peak_rel[sid_b] = r_b
        active_session_count = len(sess_peak_rel)
        if base_set and active_session_count >= 2:
            rels_sorted = sorted((float(eff_rel[bi]) for bi in active_bis), reverse=True)
            top1_r = rels_sorted[0] if rels_sorted else 0.0
            top2_r = rels_sorted[1] if len(rels_sorted) > 1 else top1_r
            top1_z = max((float(z_scores[bi]) for bi in active_bis), default=0.0)
            if top1_r > 1e-6:
                rel_sc1 = sum(1 for r_s in sess_peak_rel.values() if r_s >= 0.55 * top1_r)
                isolated_top1 = top1_r > 1.35 * top2_r and top2_r >= 0.06
                rel_sc2 = (
                    sum(
                        1
                        for r_s in sess_peak_rel.values()
                        if r_s >= max(0.06, 0.55 * top2_r)
                    )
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
                        store.blocks[bi].session_id for bi in base_set if full_sb_vis[bi] > 0
                    }
                    max_base_rel = max((float(eff_rel[bi]) for bi in base_set), default=0.0)
                    hi_rel_sessions = {
                        store.blocks[bi].session_id
                        for bi in base_set
                        if full_sb_vis[bi] > 0
                        and max_base_rel > 0.0
                        and float(eff_rel[bi]) >= 0.45 * max_base_rel
                    }
                    explicit_multi_spread = (
                        len(base_sessions) >= 3
                        and len(hi_rel_sessions) >= 2
                        and (
                            admitted_uncov_new_sess >= 2
                            or (
                                admitted_rescued_new_sess >= 1
                                and rel_sc1 >= 3
                                and r_q80_ratio >= 0.52
                            )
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
                            and float(raw_cos_sb[bi])
                            >= max(0.35, bg_med_cos_sc + standing_cos_margin)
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
    if has_forgets_in_store:
        # Ensure SB pre-seal stats are also computed if all SBs were archived (n_active_sbs == 0).
        if pre_seal_sb_z is None and len(index.v_sbs_iso) == len(store.blocks) and len(store.blocks) > 0:
            c_sb0 = (index.v_sbs_iso @ q_iso).astype(np.float32)
            raw_sb0 = (
                (index.v_sbs @ q_raw).astype(np.float32)
                if (len(index.v_sbs) == len(store.blocks) and q_raw.shape[0] == index.v_sbs.shape[1])
                else c_sb0
            )
            _accum_pre_seal_sbs(c_sb0, index.sat_bm_sbs.raw_score(core_q), raw_sb0)
            if opt_clean and opt_vecs is not None:
                for op_txt, op_raw in zip(opt_clean, opt_vecs, strict=True):
                    op_iso = (
                        ((op_raw - index.corpus_mean_vec[0]) / (float(np.linalg.norm(op_raw - index.corpus_mean_vec[0])) + 1e-12)).astype(np.float32)
                        if op_raw.shape[0] == index.corpus_mean_vec.shape[1]
                        else op_raw
                    )
                    op_c_sb0 = (index.v_sbs_iso @ op_iso).astype(np.float32)
                    op_raw_sb0 = (
                        (index.v_sbs @ op_raw).astype(np.float32)
                        if (len(index.v_sbs) == len(store.blocks) and op_raw.shape[0] == index.v_sbs.shape[1])
                        else op_c_sb0
                    )
                    _accum_pre_seal_sbs(op_c_sb0, index.sat_bm_sbs.raw_score(op_txt), op_raw_sb0)
        if pre_seal_u_sp_z is None and len(index.v_spans_iso) == len(store.spans) and len(store.spans) > 0:
            c_sp0 = (index.v_spans_iso @ q_iso).astype(np.float32)
            raw_sp0 = (
                (index.v_spans @ q_raw).astype(np.float32)
                if (len(index.v_spans) == len(store.spans) and q_raw.shape[0] == index.v_spans.shape[1])
                else c_sp0
            )
            _accum_pre_seal_spans(c_sp0, index.sat_bm_spans.raw_score(core_q), raw_sp0)
        pre_seal_payload = {
            "sb_ranks": pre_seal_sb_ranks,
            "u_sp_ranks": pre_seal_u_sp_ranks,
            "a_sp_ranks": pre_seal_a_sp_ranks,
            "sb_z": pre_seal_sb_z if pre_seal_sb_z is not None else np.zeros(0, dtype=np.float32),
            "sb_iso": pre_seal_sb_iso if pre_seal_sb_iso is not None else np.zeros(0, dtype=np.float32),
            "sb_raw": pre_seal_sb_raw if pre_seal_sb_raw is not None else np.zeros(0, dtype=np.float32),
            "u_sp_z": pre_seal_u_sp_z if pre_seal_u_sp_z is not None else np.zeros(0, dtype=np.float32),
            "u_sp_iso": pre_seal_u_sp_iso if pre_seal_u_sp_iso is not None else np.zeros(0, dtype=np.float32),
            "u_sp_raw": pre_seal_u_sp_raw if pre_seal_u_sp_raw is not None else np.zeros(0, dtype=np.float32),
            "a_sp_z": pre_seal_a_sp_z if pre_seal_a_sp_z is not None else np.zeros(0, dtype=np.float32),
            "a_sp_iso": pre_seal_a_sp_iso if pre_seal_a_sp_iso is not None else np.zeros(0, dtype=np.float32),
            "top_act_sb_iso": pre_seal_top_act_sb_iso,
            "top_act_sb_raw": pre_seal_top_act_sb_raw,
            "top_act_u_sp_iso": pre_seal_top_act_u_sp_iso,
            "top_act_u_sp_raw": pre_seal_top_act_u_sp_raw,
            "top_act_a_sp_iso": pre_seal_top_act_a_sp_iso,
        }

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
