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


_RETROSPECTIVE_HORIZON_QUERY_RE = re.compile(
    r"(?:截至|截止到?|在[^，。；？\n]{1,20}(?:之前|以前|前夕)|"
    r"(?:\d{4}\s*年|\d{1,2}\s*月(?:\s*\d{1,2}\s*[日号])?)[^，。；？\n]{0,12}(?:之前|以前|前)|"
    r"最初|最早|起初|初版|早期|"
    r"\b(?:as\s+of|prior\s+to|up\s+until|up\s+to|originally|initially|"
    r"before\s+(?:\d{4}\b|(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\b|"
    r"the\s+(?:end|start|beginning)\s+of\b))\b)",
    re.IGNORECASE,
)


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

    def _refresh_masks_and_bindings(self, *, rebuild_surface3: bool = True) -> None:
        store = self.store
        self.span_id_to_idx = {sp.span_id: i for i, sp in enumerate(store.spans)}
        self.sb_id_to_idx = {b.global_id: i for i, b in enumerate(store.blocks)}
        self.span_lens = np.array([len(t) for t in self.span_texts], dtype=np.int32)
        self.active_sb_mask = np.array(
            [1.0 if b.lifecycle == "active" else 0.0 for b in store.blocks], dtype=np.float32
        )
        active_bound_sids = {
            sid for b in store.blocks if b.lifecycle == "active" for sid in b.spans
        }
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
                    or (sp.role == "assistant" and sp.span_id not in active_bound_sids)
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
        self.parent_sbs_per_span: list[list[int]] = [[] for _ in store.spans]
        for bi, b in enumerate(store.blocks):
            if b.lifecycle == "active":
                for si in self.bound_sidxs_per_sb[bi]:
                    self.parent_sbs_per_span[si].append(bi)

        cur_facet_sig = tuple(
            (b.global_id, tuple(b.facets), b.lifecycle, tuple(b.updated_by))
            for b in store.blocks
            if b.facets
        )
        if rebuild_surface3 or cur_facet_sig != getattr(self, "_synced_facet_sig", None):
            self._surface3_groups = None
            self._synced_facet_sig = cur_facet_sig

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
        self._surface3_groups: list[dict[str, Any]] | None = None
        self._refresh_masks_and_bindings(rebuild_surface3=True)

    @property
    def surface3_groups(self) -> list[dict[str, Any]]:
        if self._surface3_groups is None:
            self._surface3_groups = self._build_surface3_groups()
        return self._surface3_groups

    @surface3_groups.setter
    def surface3_groups(self, value: list[dict[str, Any]]) -> None:
        self._surface3_groups = value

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
        self._refresh_masks_and_bindings(rebuild_surface3=False)
        return {
            "mode": "full_rebuild" if sealed_changed else "incremental",
            "encoded_spans": delta_sp,
            "encoded_sbs": len(to_encode_sb_texts),
        }

    def _build_surface3_groups(self) -> list[dict[str, Any]]:
        raw_facet_to_bis: dict[str, list[int]] = {}
        for bi, b in enumerate(self.store.blocks):
            if b.lifecycle == "active":
                for fc in b.facets:
                    raw_facet_to_bis.setdefault(fc, []).append(bi)
        if not raw_facet_to_bis:
            return []

        labels = list(raw_facet_to_bis.keys())
        f_vecs = self.encode_fn(labels)
        parent = list(range(len(labels)))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        bi_toks = [
            {t for t in tokenize_mixed(lbl) if len(t) >= 2 and not t.startswith("~")}
            for lbl in labels
        ]
        has_cjk = [any("\u4e00" <= c <= "\u9fff" for c in lbl) for lbl in labels]
        for i in range(len(labels)):
            for j in range(i + 1, len(labels)):
                li, lj = labels[i].lower().strip(), labels[j].lower().strip()
                t1, t2 = bi_toks[i], bi_toks[j]
                jaccard = len(t1 & t2) / max(len(t1 | t2), 1)
                cos_ij = float(f_vecs[i] @ f_vecs[j])
                same_cjk = has_cjk[i] and has_cjk[j]
                cross_script = has_cjk[i] != has_cjk[j]
                if (
                    li == lj
                    or (jaccard >= 0.55 and cos_ij >= 0.84)
                    or (not same_cjk and jaccard >= 0.34 and cos_ij >= 0.82)
                    or (cross_script and cos_ij >= 0.88)
                ):
                    parent[find(j)] = find(i)

        merged: dict[int, dict[str, Any]] = {}
        for idx, lbl in enumerate(labels):
            root = find(idx)
            g = merged.setdefault(root, {"label": labels[root], "all_labels": [], "raw_bis": set()})
            g["all_labels"].append(lbl)
            g["raw_bis"].update(raw_facet_to_bis[lbl])

        id_to_bi = {b.global_id: i for i, b in enumerate(self.store.blocks)}
        groups: list[dict[str, Any]] = []
        for g in merged.values():
            resolved_heads: set[int] = set()
            for bi in g["raw_bis"]:
                cur = bi
                visited = {cur}
                while self.store.blocks[cur].updated_by:
                    nxts = [
                        id_to_bi[sid]
                        for sid in self.store.blocks[cur].updated_by
                        if sid in id_to_bi
                        and self.store.blocks[id_to_bi[sid]].lifecycle == "active"
                    ]
                    if not nxts or nxts[-1] in visited:
                        break
                    cur = nxts[-1]
                    visited.add(cur)
                if self.store.blocks[cur].lifecycle == "active":
                    resolved_heads.add(cur)
            n_active_total = int(np.sum(self.active_sb_mask))
            max_cohort_heads = (
                max(12, int(0.08 * n_active_total))
                if n_active_total >= 50
                else (n_active_total + 1)
            )
            if 3 <= len(resolved_heads) <= max_cohort_heads:
                ordered_bis = sorted(resolved_heads)
                desc = " ".join(g["all_labels"])
                groups.append(
                    {
                        "label": min(g["all_labels"], key=len),
                        "all_labels": list(g["all_labels"]),
                        "desc": desc,
                        "member_bis": ordered_bis,
                        "vec": self.encode_fn([desc])[0],
                    }
                )
        return groups


@dataclass(frozen=True)
class D2QueryMasks:
    """Explicit visibility masks entering D2 seed retrieval."""

    active_sb_mask: np.ndarray | None = None
    visible_span_mask: np.ndarray | None = None
    sb_full_visible_mask: np.ndarray | None = None


@dataclass(frozen=True)
class D2ScoringParams:
    """Explicit D2 Null-Z and small-store scoring parameters."""

    z_sig: float = 3.5
    z_span_or: float | None = 5.0
    z_dir_or: float | None = 4.5
    allow_fallback_argmax: bool = False
    enable_hot_tail: bool = True
    small_corpus_min_cos: float = 0.50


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

    primary_sp_elig = np.where(
        (index.admitted_span_mask > 0) | (index.pending_span_mask > 0), 1.0, 0.0
    ).astype(np.float32)
    primary_sp_mask = eff_sp_mask * primary_sp_elig
    if float(np.sum(primary_sp_mask > 0)) <= 0:
        primary_sp_mask = eff_sp_mask

    if n_valid_sp > 0 and len(index.v_spans_iso) == len(store.spans):
        c_sp = (index.v_spans_iso @ q_iso).astype(np.float32)
        raw_cos_sp = (
            (index.v_spans @ q_raw).astype(np.float32)
            if (len(index.v_spans) == len(store.spans) and q_raw.shape[0] == index.v_spans.shape[1])
            else c_sp
        )
        b_sp = index.sat_bm_spans.raw_score(core_q)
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
    if opt_clean and opt_vecs is not None:
        if n_valid_sp > 0 and len(index.v_spans_iso) == len(store.spans):
            z_sp_opt_max = np.full(len(store.spans), -999.0, dtype=np.float32)
            for op_txt, op_raw in zip(opt_clean, opt_vecs, strict=True):
                if op_raw.shape[0] == index.corpus_mean_vec.shape[1]:
                    op_c = op_raw - index.corpus_mean_vec[0]
                    op_iso = (op_c / (float(np.linalg.norm(op_c)) + 1e-12)).astype(np.float32)
                else:
                    op_iso = op_raw
                op_raw_sp = (
                    (index.v_spans @ op_raw).astype(np.float32)
                    if (
                        len(index.v_spans) == len(store.spans)
                        and op_raw.shape[0] == index.v_spans.shape[1]
                    )
                    else None
                )
                z_sp_k, _, _ = _compute_whitened_null_z_detailed(
                    (index.v_spans_iso @ op_iso).astype(np.float32),
                    index.sat_bm_spans.raw_score(op_txt),
                    primary_sp_mask,
                    c_raw=op_raw_sp,
                )
                z_sp_opt_max = np.maximum(z_sp_opt_max, z_sp_k)

    base_set: set[int] = set()
    standing_woken: set[int] = set()
    opt_standing_hits: set[int] = set()
    fallback_argmax_used = False
    global_single_spike = False
    small_store_matched = False
    bg_med_sb_cos = 0.0
    bg_med_sp_cos_all = 0.0
    eff_z_sig = cfg.z_sig
    z_scores = np.full(len(store.blocks), -999.0, dtype=np.float32)
    raw_cos_sb = np.zeros(len(store.blocks), dtype=np.float32)
    b_sb = np.zeros(len(store.blocks), dtype=np.float32)

    if n_active_sbs > 0:
        c_sb = (index.v_sbs_iso @ q_iso).astype(np.float32)
        raw_cos_sb = (
            (index.v_sbs @ q_raw).astype(np.float32)
            if (len(index.v_sbs) == len(store.blocks) and q_raw.shape[0] == index.v_sbs.shape[1])
            else c_sb
        )
        b_sb = index.sat_bm_sbs.raw_score(core_q)
        z_sb_direct, zc_sb, max_zb_sb = _compute_whitened_null_z_detailed(
            c_sb, b_sb, eff_sb_mask, c_raw=raw_cos_sb
        )
        lexical_strong = max_zb_sb >= 2.5

        z_sb_bound = np.array(
            [
                max(
                    (float(z_sp[si]) for si in sidxs if eff_sp_mask[si] > 0),
                    default=float(z_sb_direct[bi]),
                )
                for bi, sidxs in enumerate(index.bound_sidxs_per_sb)
            ],
            dtype=np.float32,
        )
        zc_sb_bound = np.array(
            [
                max(
                    (float(zc_sp[si]) for si in sidxs if eff_sp_mask[si] > 0),
                    default=float(zc_sb[bi]),
                )
                for bi, sidxs in enumerate(index.bound_sidxs_per_sb)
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

        eff_z_sig = (
            cfg.z_sig
            * (
                0.86
                + 0.14 * (math.log(n_active_sbs) / math.log(float(SMALL_CORPUS_N_THRESHOLD)))
            )
            if 24 <= n_active_sbs < SMALL_CORPUS_N_THRESHOLD
            else cfg.z_sig
        )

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
                (uid in id_to_bi and eff_sb_mask[id_to_bi[uid]] > 0) for uid in blk.updated_by
            )
        ]
        standing_mult_log = math.log(max(len(elig_standing_bis) / 16.0, 1.0))
        standing_z_thr = 1.90 + 0.75 * standing_mult_log
        standing_cos_margin = 0.03 + 0.03 * standing_mult_log

        z_opt_max: np.ndarray | None = None

        if n_active_sbs >= 24:
            bg_med_sb_cos = float(np.median(raw_cos_sb[eff_sb_mask > 0]))
            bg_med_sp_cos_all = (
                float(np.median(raw_cos_sp[primary_sp_mask > 0]))
                if float(np.sum(primary_sp_mask > 0)) > 0
                else 0.0
            )
            n_prim_sp = max(int(np.sum(primary_sp_mask > 0)), 2)
            sem_sb_z_thr = 3.15 + max(
                0.0,
                math.sqrt(2.0 * math.log(max(n_active_sbs, 2)))
                - math.sqrt(2.0 * math.log(60.0)),
            )
            sem_sp_z_thr = 3.45 + max(
                0.0,
                math.sqrt(2.0 * math.log(n_prim_sp)) - math.sqrt(2.0 * math.log(120.0)),
            )

            def _has_semantic_margin_or_lexical(bi_chk: int) -> bool:
                sidxs_chk = index.bound_sidxs_per_sb[bi_chk]
                if float(b_sb[bi_chk]) > 1e-6 or any(
                    float(b_sp[si_c]) > 1e-6 for si_c in sidxs_chk if eff_sp_mask[si_c] > 0
                ):
                    return True
                if float(raw_cos_sb[bi_chk]) >= bg_med_sb_cos + 0.08:
                    return True
                return any(
                    float(raw_cos_sp[si_c]) >= bg_med_sp_cos_all + 0.08
                    for si_c in sidxs_chk
                    if eff_sp_mask[si_c] > 0
                )

            base_set = {
                int(i)
                for i, zv in enumerate(z_scores)
                if float(zv) >= eff_z_sig and _has_semantic_margin_or_lexical(int(i))
            }
            if cfg.z_span_or is not None:
                for bi in range(len(store.blocks)):
                    if (
                        eff_sb_mask[bi] > 0
                        and float(z_sb_bound[bi]) >= cfg.z_span_or
                        and _has_semantic_margin_or_lexical(bi)
                    ):
                        base_set.add(bi)
            if cfg.z_dir_or is not None:
                for bi in range(len(store.blocks)):
                    if (
                        eff_sb_mask[bi] > 0
                        and float(z_sb_direct[bi]) >= cfg.z_dir_or
                        and _has_semantic_margin_or_lexical(bi)
                    ):
                        base_set.add(bi)
            if not lexical_strong:
                for bi in range(len(store.blocks)):
                    if (
                        eff_sb_mask[bi] > 0
                        and _has_semantic_margin_or_lexical(bi)
                        and (
                            float(zc_sb[bi]) >= sem_sb_z_thr
                            or float(zc_sb_bound[bi]) >= sem_sp_z_thr
                            or float(z_sb_bound[bi]) >= max(eff_z_sig, sem_sp_z_thr)
                        )
                    ):
                        base_set.add(bi)
            if not base_set:
                n_nz_sp = int(np.sum(b_sp[eff_sp_mask > 0] > 0))
                n_nz_sb = int(np.sum(b_sb[eff_sb_mask > 0] > 0))
                if 1 <= n_nz_sp <= 4 or 1 <= n_nz_sb <= 2:
                    for bi, sidxs in enumerate(index.bound_sidxs_per_sb):
                        if eff_sb_mask[bi] <= 0:
                            continue
                        max_b_sp_bi = max(
                            (float(b_sp[si]) for si in sidxs if eff_sp_mask[si] > 0),
                            default=0.0,
                        )
                        if (
                            1 <= n_nz_sp <= 4
                            and max_b_sp_bi >= 6.8
                            and float(z_sb_bound[bi]) >= 1.90
                        ) or (
                            1 <= n_nz_sb <= 2
                            and float(b_sb[bi]) >= 6.8
                            and float(z_sb_direct[bi]) >= 1.90
                        ):
                            base_set.add(bi)

            if opt_clean and opt_vecs is not None:
                n_sbs = len(store.blocks)
                z_opt_max = np.full(n_sbs, -999.0, dtype=np.float32)
                z_opt_span_max = np.full(n_sbs, -999.0, dtype=np.float32)
                z_opt_dir_max = np.full(n_sbs, -999.0, dtype=np.float32)
                has_v_sbs = len(index.v_sbs) == n_sbs
                for op_txt, op_raw in zip(opt_clean, opt_vecs, strict=True):
                    if op_raw.shape[0] == index.corpus_mean_vec.shape[1]:
                        op_c = op_raw - index.corpus_mean_vec[0]
                        op_iso = (op_c / (float(np.linalg.norm(op_c)) + 1e-12)).astype(np.float32)
                    else:
                        op_iso = op_raw
                    op_raw_sp_mc = (
                        (index.v_spans @ op_raw).astype(np.float32)
                        if (
                            len(index.v_spans) == len(store.spans)
                            and op_raw.shape[0] == index.v_spans.shape[1]
                        )
                        else None
                    )
                    op_raw_sb_mc = (
                        (index.v_sbs @ op_raw).astype(np.float32)
                        if (has_v_sbs and op_raw.shape[0] == index.v_sbs.shape[1])
                        else None
                    )
                    z_sp_k, zc_sp_k, _ = (
                        _compute_whitened_null_z_detailed(
                            (index.v_spans_iso @ op_iso).astype(np.float32),
                            index.sat_bm_spans.raw_score(op_txt),
                            primary_sp_mask,
                            c_raw=op_raw_sp_mc,
                        )
                        if (n_valid_sp > 0 and len(index.v_spans_iso) == len(store.spans))
                        else (
                            np.full(len(store.spans), -999.0, dtype=np.float32),
                            np.full(len(store.spans), -999.0, dtype=np.float32),
                            0.0,
                        )
                    )
                    z_dir_k, zc_sb_k, max_zb_k = _compute_whitened_null_z_detailed(
                        (index.v_sbs_iso @ op_iso).astype(np.float32),
                        index.sat_bm_sbs.raw_score(op_txt),
                        eff_sb_mask,
                        c_raw=op_raw_sb_mc,
                    )
                    z_bnd_k = np.array(
                        [
                            max(
                                (float(z_sp_k[si]) for si in sidxs if eff_sp_mask[si] > 0),
                                default=float(z_dir_k[bi]),
                            )
                            for bi, sidxs in enumerate(index.bound_sidxs_per_sb)
                        ],
                        dtype=np.float32,
                    )
                    zc_bnd_k = np.array(
                        [
                            max(
                                (float(zc_sp_k[si]) for si in sidxs if eff_sp_mask[si] > 0),
                                default=float(zc_sb_k[bi]),
                            )
                            for bi, sidxs in enumerate(index.bound_sidxs_per_sb)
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
                    z_k = np.where(eff_sb_mask > 0, (zr_k - med_k) / mad_k, -999.0).astype(
                        np.float32
                    )
                    z_opt_max = np.maximum(z_opt_max, z_k)
                    z_opt_span_max = np.maximum(z_opt_span_max, z_bnd_k)
                    z_opt_dir_max = np.maximum(z_opt_dir_max, z_dir_k)
                    if max_zb_k < 2.5:
                        for bi in range(n_sbs):
                            if eff_sb_mask[bi] > 0 and (
                                float(zc_sb_k[bi]) >= 3.45 or float(zc_bnd_k[bi]) >= 3.75
                            ):
                                base_set.add(bi)
                    if elig_standing_bis and _is_substantive_standing_query(op_txt):
                        raw_cos_k = (
                            (index.v_sbs @ op_raw).astype(np.float32)
                            if (has_v_sbs and op_raw.shape[0] == index.v_sbs.shape[1])
                            else (index.v_sbs_iso @ op_iso).astype(np.float32)
                        )
                        bg_med_k = float(np.median(raw_cos_k[eff_sb_mask > 0]))
                        for bi in elig_standing_bis:
                            k_sp = max(
                                sum(
                                    1
                                    for si in index.bound_sidxs_per_sb[bi]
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
                                and float(raw_cos_k[bi]) >= bg_med_k + standing_cos_margin + 0.01
                            ):
                                opt_standing_hits.add(bi)

                opt_z_sig = eff_z_sig + 0.35
                for bi in range(n_sbs):
                    if eff_sb_mask[bi] <= 0:
                        continue
                    if float(z_opt_max[bi]) >= opt_z_sig:
                        base_set.add(bi)
                    elif (
                        cfg.z_span_or is not None
                        and float(z_opt_span_max[bi]) >= cfg.z_span_or + 0.35
                    ):
                        base_set.add(bi)
                    elif (
                        cfg.z_dir_or is not None
                        and float(z_opt_dir_max[bi]) >= cfg.z_dir_or + 0.35
                    ):
                        base_set.add(bi)

            term_z = sorted(
                [
                    float(z_scores[bi])
                    for bi in range(len(store.blocks))
                    if eff_sb_mask[bi] > 0
                    and not any(
                        (uid in id_to_bi and eff_sb_mask[id_to_bi[uid]] > 0)
                        for uid in store.blocks[bi].updated_by
                    )
                ],
                reverse=True,
            )
            global_single_spike = len(term_z) >= 2 and (term_z[0] - term_z[1]) >= 1.35

            if not global_single_spike:
                if len(base_set) <= 4:
                    obs_tail = int(np.sum((eff_sb_mask > 0) & (z_scores >= 2.35)))
                    exp_tail = 0.0094 * n_active_sbs
                    min_obs_tail = 4 if n_active_sbs < 80 else 6
                    if obs_tail >= max(min_obs_tail, int(math.ceil(2.8 * exp_tail + 3.0))):
                        for bi in range(len(store.blocks)):
                            if (
                                eff_sb_mask[bi] > 0
                                and float(z_scores[bi]) >= 2.85
                                and _has_semantic_margin_or_lexical(bi)
                            ):
                                base_set.add(bi)
        else:
            small_store_matched = True
            probe_pairs: list[tuple[str, frozenset[str] | set[str], np.ndarray, np.ndarray]] = [
                (core_q, q_toks_core, raw_cos_sb, raw_cos_sp)
            ]
            if opt_clean and opt_vecs is not None:
                has_v_sbs_sc = len(index.v_sbs) == len(store.blocks)
                has_v_sps_sc = len(index.v_spans) == len(store.spans)
                for op_txt, op_raw in zip(opt_clean, opt_vecs, strict=True):
                    op_toks = {
                        t
                        for t in tokenize_mixed(op_txt)
                        if len(t) >= 2 and not t.startswith("~")
                    }
                    op_cos_sb = (
                        (index.v_sbs @ op_raw).astype(np.float32)
                        if (has_v_sbs_sc and op_raw.shape[0] == index.v_sbs.shape[1])
                        else np.zeros(len(store.blocks), dtype=np.float32)
                    )
                    op_cos_sp = (
                        (index.v_spans @ op_raw).astype(np.float32)
                        if (has_v_sps_sc and op_raw.shape[0] == index.v_spans.shape[1])
                        else np.zeros(len(store.spans), dtype=np.float32)
                    )
                    probe_pairs.append((op_txt, op_toks, op_cos_sb, op_cos_sp))

            for p_txt, p_toks, p_cos_sb, p_cos_sp in probe_pairs:
                bm_sb_norm = index.bm_sbs.score(p_txt)
                bm_sp_norm_sc = (
                    index.bm_spans.score(p_txt)
                    if n_valid_sp > 0
                    else np.zeros(len(store.spans), dtype=np.float32)
                )
                for bi in range(len(store.blocks)):
                    if eff_sb_mask[bi] <= 0:
                        continue
                    best_c = float(p_cos_sb[bi])
                    best_bm = float(bm_sb_norm[bi])
                    doc_toks = {
                        t
                        for t in tokenize_mixed(index.sb_index_texts[bi])
                        if len(t) >= 2 and not t.startswith("~")
                    }
                    for si in index.bound_sidxs_per_sb[bi]:
                        if eff_sp_mask[si] > 0:
                            best_c = max(best_c, float(p_cos_sp[si]))
                            best_bm = max(best_bm, float(bm_sp_norm_sc[si]))
                            doc_toks.update(
                                t
                                for t in tokenize_mixed(index.span_texts[si])
                                if len(t) >= 2 and not t.startswith("~")
                            )
                    n_hit_toks = len(p_toks & doc_toks)
                    tok_cov = n_hit_toks / len(p_toks) if p_toks else 0.0
                    if (
                        best_c >= cfg.small_corpus_min_cos
                        or (n_hit_toks >= 1 and tok_cov >= 0.50 and best_bm > 0.0)
                        or (n_hit_toks >= 1 and tok_cov >= 0.34 and best_bm >= 1.20)
                        or (
                            n_hit_toks >= 2
                            and best_bm > 0.0
                            and (tok_cov >= 0.22 or best_bm >= 0.30)
                        )
                        or (n_hit_toks >= 1 and best_bm >= 1.80)
                    ):
                        base_set.add(bi)

        standing_woken = set(opt_standing_hits)
        if elig_standing_bis and _is_substantive_standing_query(core_q):
            if n_active_sbs >= 24:
                bg_med_cos = float(np.median(raw_cos_sb[eff_sb_mask > 0]))
                for bi in elig_standing_bis:
                    k_sp = max(
                        sum(1 for si in index.bound_sidxs_per_sb[bi] if eff_sp_mask[si] > 0),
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
                    st_toks = {
                        t
                        for t in tokenize_mixed(index.sb_index_texts[bi])
                        if len(t) >= 2 and not t.startswith("~")
                    }
                    best_st_cos = float(raw_cos_sb[bi])
                    for si in index.bound_sidxs_per_sb[bi]:
                        if eff_sp_mask[si] > 0:
                            best_st_cos = max(best_st_cos, float(raw_cos_sp[si]))
                            st_toks.update(
                                t
                                for t in tokenize_mixed(index.span_texts[si])
                                if len(t) >= 2 and not t.startswith("~")
                            )
                    n_st_hits = len(q_toks_core & st_toks)
                    st_cov = n_st_hits / len(q_toks_core) if q_toks_core else 0.0
                    if (
                        best_st_cos >= cfg.small_corpus_min_cos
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
                    ranked_active = sorted(
                        (bi for bi in range(len(store.blocks)) if eff_sb_mask[bi] > 0),
                        key=lambda bi: (
                            -max(
                                float(z_scores[bi]),
                                (float(z_opt_max[bi]) - 0.35)
                                if z_opt_max is not None
                                else -999.0,
                            ),
                            bi,
                        ),
                    )
                    base_set = set(ranked_active[: min(3, len(ranked_active))])
                else:
                    base_set = {int(np.argmax(z_scores))}

    # Score uncompiled pending hot-tail span seeds in the exact same whitened `z_sp` + BM25 space.
    hot_tail_seeds: set[int] = set()
    if cfg.enable_hot_tail and n_valid_sp > 0:
        pending_elig = (index.pending_span_mask > 0) & (eff_sp_mask > 0)
        if np.any(pending_elig):
            if n_valid_sp >= 24:
                eff_sp_z_sig = (
                    cfg.z_sig
                    * (0.86 + 0.14 * (math.log(min(n_valid_sp, SMALL_CORPUS_N_THRESHOLD)) / math.log(float(SMALL_CORPUS_N_THRESHOLD))))
                    if n_valid_sp < SMALL_CORPUS_N_THRESHOLD
                    else cfg.z_sig
                )
                bg_med_sp_cos = float(np.median(raw_cos_sp[eff_sp_mask > 0]))
                n_nz_ht_sp = int(np.sum(b_sp[eff_sp_mask > 0] > 0))
                sem_ht_z_thr = 3.15 + max(
                    0.0, math.sqrt(2.0 * math.log(max(n_valid_sp, 2))) - math.sqrt(2.0 * math.log(120.0))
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

    return D2RetrievalResult(
        core_query=core_q, q_toks_core=q_toks_core,
        eff_sb_mask=eff_sb_mask, eff_sp_mask=eff_sp_mask, full_sb_vis=full_sb_vis,
        active_sb_count=n_active_sbs, valid_span_count=n_valid_sp,
        z_scores=z_scores, z_sp=z_sp, z_sp_all=z_sp_all, z_sp_opt_max=z_sp_opt_max,
        raw_cos_sb=raw_cos_sb, raw_cos_sp=raw_cos_sp, b_sb=b_sb, b_sp=b_sp,
        bg_med_sb_cos=bg_med_sb_cos, bg_med_sp_cos_all=bg_med_sp_cos_all,
        eff_z_sig=eff_z_sig, global_single_spike=global_single_spike,
        base_seed_bis=tuple(sorted(base_set)), standing_woken_bis=tuple(sorted(standing_woken)),
        hot_tail_sidxs=tuple(sorted(hot_tail_seeds)), fallback_argmax_used=fallback_argmax_used,
        small_store_matched=small_store_matched, query_vecs=query_vecs,
        mcq_meta={"option_count": len(opt_clean), "opt_standing_hits": tuple(sorted(opt_standing_hits))},
    )
