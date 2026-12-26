"""Rolling Multi-Window TrueSpan Store (`updates` / `forgets` / `contradicts` / `NOOP` / `Surface-3` Facets) & Incremental Hybrid Readout Engine (v4.1.1)."""

from __future__ import annotations

import ast
import json
import math
import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .colocated_redaction import _mask_span_text
from .contract import (
    _COMMON_FORBIDDEN,
    _RD_EXTRA_FORBIDDEN,
    FORGET_DIRECTIVE_GUARD_RE,
    CompiledSB,
    en_light_stem,
    resolve_compile_profile,
    tokenize_mixed,
)
from .segmenter import Span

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


def _span_has_stripped_quantitative_payload(sp: Span, domain: str) -> bool:
    """True when an assistant span carries code or quantitative measurements contractually stripped from `SB.text`."""
    if sp.kind == "code":
        return True
    pats = _COMMON_FORBIDDEN + (_RD_EXTRA_FORBIDDEN if domain == "rd" else [])
    return any(p.search(sp.full_text) for p, _ in pats)


_CLAUSE_BOUNDARY_RE = re.compile(r"(?<=[。！？!?\n；;])")


def build_forget_safe_span_accessor(
    store: Any,
    base_redactor: Callable[[Span], str],
) -> tuple[frozenset[str], Callable[[Span], str]]:
    """Structural readout guard for `forgets`-turn spans & dual-bound assistant confirmation echoes.

    1. Extends co-located redaction to spans sharing the `forgets` directive turn itself (`cmd_blk`
       + all forgotten target `tb` blocks), masking forgotten phrases even when `tb` lived in an
       earlier session.
    2. For `assistant` confirmation spans in a `forgets` turn (or dual-bound to an archived forget/
       forgotten SB and an active sibling SB), strips forget-confirmation clauses (`FORGET_DIRECTIVE_GUARD_RE`
       or zero-active-overlap echo clauses) and suppresses the span completely if no active-sibling
       payload remains (`0` exam/benchmark stopwords, 100% structural).
    """
    cmd_blocks = [b for b in store.blocks if getattr(b, "forgets", ())]
    if not cmd_blocks:
        return frozenset(), base_redactor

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
            return frozenset(), base_redactor
        return (
            sup_cached,
            lambda sp: ov_cached[sp.span_id] if sp.span_id in ov_cached else base_redactor(sp),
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
            if tb is not None and tb not in cluster:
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
        return frozenset(), base_redactor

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
        cur_txt = base_redactor(sp)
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
        return frozenset(), base_redactor

    return (
        sup_frozen,
        lambda sp: overrides[sp.span_id] if sp.span_id in overrides else base_redactor(sp),
    )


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
    """Estimate background null scale resilient to multi-block right-tail inflation.

    When the distribution is symmetric (`two_sided_mad / left_mad <= trigger`), returns exact
    two-sided `1.4826 * MAD`. When multi-block relevant clusters inflate the right tail, shifts
    to the lower-half (`<= median`) background scale floored by `min_ratio_to_mad * two_sided_mad`.
    """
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
    """Whitened corpus-null Z-score returning `(z_joint, zc_null, max_zb)`.

    - Standardizes centered cosine `c_iso` with right-tail-immune `_robust_null_scale`, and when
      uncentered `c_raw` is provided, bounds positive semantic Z by `min(zc_iso, zc_raw)` so
      out-of-distribution queries never trigger anti-mean (`+||mu||^2`) phantom spikes on outliers.
    - Smoothly gates lexical weight `w_b` by `alpha_b` in `[0, 1]` based on peak lexical Z (`max_zb`):
      when BM25 is all-zero or flat noise (`max_zb <= 0.25`), returns pure semantic `zc` directly
      without `0.40` dead-weight dilution or triple re-standardization compression; preserves full
      lexical boost whenever any genuine rare-term match exists (`max_zb >= 0.85`).
    - Protects the `0.5 * std` floor against multi-block right-tail inflation via lower-85% trimmed std.
    """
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

_FORBIDDEN_ASSET_BINARY_KEYS = frozenset({"data", "bytes", "raw_bytes", "blob", "base64", "content_b64", "content_base64"})


@dataclass
class SpanAssetRef:
    span_id: str
    sha256: str
    asset_ord: int = 0
    mime_type: str = ""
    uri: str = ""
    page_idx: int | None = None
    bbox_json: str | None = None
    t_start_ms: int | None = None
    t_end_ms: int | None = None
    meta_json: str = "{}"
    is_sealed: bool = False

    def to_dict(self, *, abstract_only: bool = False) -> dict[str, Any]:
        if abstract_only:
            return {
                "sha256": self.sha256,
                "mime_type": self.mime_type,
            }
        return {
            "span_id": self.span_id,
            "asset_ord": self.asset_ord,
            "sha256": self.sha256,
            "mime_type": self.mime_type,
            "uri": self.uri,
            "page_idx": self.page_idx,
            "bbox_json": self.bbox_json,
            "t_start_ms": self.t_start_ms,
            "t_end_ms": self.t_end_ms,
            "meta_json": self.meta_json,
        }


def normalize_span_asset(
    span_id: str,
    raw: SpanAssetRef | Mapping[str, Any],
    *,
    default_ord: int = 0,
    is_sealed: bool = False,
) -> SpanAssetRef:
    """Validate and normalize a zero-binary multimodal asset reference for `span_assets`."""
    if isinstance(raw, SpanAssetRef):
        return SpanAssetRef(
            span_id=span_id,
            sha256=raw.sha256.strip(),
            asset_ord=int(raw.asset_ord),
            mime_type=str(raw.mime_type or ""),
            uri=str(raw.uri or ""),
            page_idx=int(raw.page_idx) if raw.page_idx is not None else None,
            bbox_json=raw.bbox_json,
            t_start_ms=int(raw.t_start_ms) if raw.t_start_ms is not None else None,
            t_end_ms=int(raw.t_end_ms) if raw.t_end_ms is not None else None,
            meta_json=str(raw.meta_json or "{}"),
            is_sealed=bool(is_sealed or raw.is_sealed),
        )
    if not isinstance(raw, Mapping):
        raise ValueError("attachment entry must be an object")
    for k, v in raw.items():
        if str(k).lower() in _FORBIDDEN_ASSET_BINARY_KEYS or isinstance(v, (bytes, bytearray)):
            raise ValueError(f"binary payload field {k!r} is forbidden in span_assets (zero-binary contract)")
    sha = str(raw.get("sha256") or "").strip()
    if not sha:
        raise ValueError("attachment requires nonempty 'sha256'")
    raw_ord = raw.get("asset_ord", default_ord)
    asset_ord = int(raw_ord)
    mime_type = str(raw.get("mime_type") or "").strip()
    uri = str(raw.get("uri") or "").strip()
    page_idx = int(raw["page_idx"]) if raw.get("page_idx") is not None else None
    t_start_ms = int(raw["t_start_ms"]) if raw.get("t_start_ms") is not None else None
    t_end_ms = int(raw["t_end_ms"]) if raw.get("t_end_ms") is not None else None

    bbox_json: str | None = None
    if raw.get("bbox_json") is not None:
        bbox_json = str(raw["bbox_json"])
    elif raw.get("bbox") is not None:
        bbox = raw["bbox"]
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            raise ValueError("attachment 'bbox' must be a 4-element normalized list [x0, y0, x1, y1]")
        bbox_json = json.dumps([float(x) for x in bbox], separators=(",", ":"))

    if raw.get("meta_json") is not None:
        meta_json = str(raw["meta_json"])
    elif raw.get("meta") is not None:
        meta_json = json.dumps(raw["meta"], ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    else:
        meta_json = "{}"

    return SpanAssetRef(
        span_id=span_id,
        sha256=sha,
        asset_ord=asset_ord,
        mime_type=mime_type,
        uri=uri,
        page_idx=page_idx,
        bbox_json=bbox_json,
        t_start_ms=t_start_ms,
        t_end_ms=t_end_ms,
        meta_json=meta_json,
        is_sealed=bool(is_sealed),
    )


@dataclass
class StoredSB:
    global_id: str
    session_id: str
    spans: list[str]
    text: str
    timestamp: str = ""
    standing: bool = False
    facets: list[str] = field(default_factory=list)
    lifecycle: str = "active"  # "active" | "archived"
    after: list[str] = field(default_factory=list)
    updates: list[str] = field(default_factory=list)
    forgets: list[str] = field(default_factory=list)
    updated_by: list[str] = field(default_factory=list)
    continued_by: list[str] = field(default_factory=list)
    occurred_at_hint: str | None = None
    compile_profile: str = "companion"
    contradicts: list[str] = field(default_factory=list)
    contradicted_by: list[str] = field(default_factory=list)


class TrueSpanStore:
    """Causal multi-window single-layer TrueSpan memory store with `forgets` tombstoning, `contradicts` dual-alive edges, `NOOP` masking & `Surface-3` facets."""

    def __init__(self) -> None:
        self.spans: list[Span] = []
        self.span_by_id: dict[str, Span] = {}
        self.blocks: list[StoredSB] = []
        self.block_by_id: dict[str, StoredSB] = {}
        self.sealed_span_ids: set[str] = set()
        self.noop_span_ids: set[str] = set()
        self.span_assets: dict[str, list[SpanAssetRef]] = {}
        self.max_allocated_sb_num: int = 0

    @staticmethod
    def _span_key(sid: str) -> tuple[int, int]:
        m, p = sid[1:].split(".")
        return int(m), int(p)

    def active_facets(self) -> list[str]:
        seen: list[str] = []
        for b in self.blocks:
            if b.lifecycle == "active":
                for fc in b.facets:
                    if fc not in seen:
                        seen.append(fc)
        return seen

    def wire_contradiction(self, src_id: str, dst_id: str) -> bool:
        """Symmetrically wire an unresolved dual-alive contradiction edge without folding either block into `updated_by`."""
        if src_id == dst_id or src_id not in self.block_by_id or dst_id not in self.block_by_id:
            return False
        b_src = self.block_by_id[src_id]
        b_dst = self.block_by_id[dst_id]
        if dst_id in b_src.updates or src_id in b_dst.updates:
            return False
        added = False
        if dst_id not in b_src.contradicts:
            b_src.contradicts.append(dst_id)
            added = True
        if src_id not in b_dst.contradicted_by:
            b_dst.contradicted_by.append(src_id)
            added = True
        return added

    def _next_global_id(self) -> str:
        """Allocate a strictly monotonic collision-free ``N<k>`` ID even after dedup/purge gaps."""
        max_n = max(len(self.blocks), int(getattr(self, "max_allocated_sb_num", 0) or 0))
        for gid in self.block_by_id:
            if gid.startswith("N") and gid[1:].isdigit():
                n = int(gid[1:])
                if n > max_n:
                    max_n = n
        nxt = max_n + 1
        while f"N{nxt}" in self.block_by_id:
            nxt += 1
        self.max_allocated_sb_num = nxt
        return f"N{nxt}"

    def ingest_window(
        self,
        window_spans: Sequence[Span],
        compiled_blocks: Sequence[CompiledSB],
        noop_span_ids: Sequence[str] = (),
        *,
        compile_profile: str = "companion",
        max_cumulative_spans: int | None = None,
        span_assets: Mapping[str, Sequence[SpanAssetRef | Mapping[str, Any]]] | None = None,
    ) -> list[str]:
        for sp in window_spans:
            if sp.span_id not in self.span_by_id:
                self.spans.append(sp)
                self.span_by_id[sp.span_id] = sp
        if span_assets:
            for sid, raw_list in span_assets.items():
                if sid not in self.span_by_id or not raw_list:
                    continue
                bucket = self.span_assets.setdefault(sid, [])
                existing_keys = {(a.sha256, a.asset_ord) for a in bucket}
                for idx, raw_a in enumerate(raw_list):
                    ref = normalize_span_asset(sid, raw_a, default_ord=idx)
                    if (ref.sha256, ref.asset_ord) not in existing_keys:
                        bucket.append(ref)
                        existing_keys.add((ref.sha256, ref.asset_ord))
                bucket.sort(key=lambda a: (a.asset_ord, a.sha256))
        if noop_span_ids:
            self.noop_span_ids.update(noop_span_ids)

        local_to_global: dict[str, str] = {}
        touched_ids: list[str] = []

        def resolve_ref(ref: str) -> str | None:
            r = ref.strip().upper()
            if r in local_to_global:
                return local_to_global[r]
            if r in self.block_by_id:
                return r
            return None

        for cb in compiled_blocks:
            cb_occ = getattr(cb, "occurred_at_hint", None)
            cb_contra = list(getattr(cb, "contradicts", ()) or ())
            if cb.op == "extend" and cb.id in self.block_by_id:
                existing = self.block_by_id[cb.id]
                # Enforce 100% Append-Only Immutable SBs: never overwrite existing.text or existing.spans in-place.
                # Fork a fresh immutable SB chained via `after = [existing.global_id]` (or archive if `forgets`).
                delta_spans = sorted(
                    set(cb.spans) - set(existing.spans), key=self._span_key
                ) or list(cb.spans)
                gid = self._next_global_id()
                local_to_global[cb.id] = gid
                first_sp = self.span_by_id.get(delta_spans[0]) if delta_spans else None
                ts = first_sp.timestamp if first_sp else existing.timestamp
                self_forget_ext = any(r.strip().upper() == "SELF" for r in cb.forgets)
                g_forgets_ext = [
                    x
                    for r in cb.forgets
                    if r.strip().upper() != "SELF" and (x := resolve_ref(r)) is not None
                ]
                if cb.forgets:
                    if existing.global_id not in g_forgets_ext:
                        g_forgets_ext.insert(0, existing.global_id)
                g_updates = [
                    x for r in cb.updates if (x := resolve_ref(r)) is not None and x != gid
                ]
                g_contra = [
                    x
                    for r in cb_contra
                    if (x := resolve_ref(r)) is not None and x != gid and x not in g_updates
                ]
                g_after_base = (
                    []
                    if (
                        cb.forgets
                        or existing.global_id in g_updates
                        or existing.global_id in g_contra
                    )
                    else [existing.global_id]
                )
                g_after = g_after_base + [
                    x
                    for r in cb.after
                    if (x := resolve_ref(r)) is not None
                    and x != existing.global_id
                    and x != gid
                    and x not in g_updates
                ]
                lifecycle_ext = "archived" if (g_forgets_ext or self_forget_ext) else "active"
                sb_fork = StoredSB(
                    global_id=gid,
                    session_id=existing.session_id,
                    spans=delta_spans,
                    text=cb.text,
                    timestamp=ts,
                    standing=cb.standing,
                    facets=list(dict.fromkeys(list(cb.facets) or list(existing.facets)))[:2],
                    lifecycle=lifecycle_ext,
                    after=g_after,
                    updates=g_updates,
                    forgets=g_forgets_ext + ([gid] if self_forget_ext else []),
                    occurred_at_hint=cb_occ,
                    compile_profile=compile_profile or existing.compile_profile,
                    contradicts=g_contra,
                )
                self.blocks.append(sb_fork)
                self.block_by_id[gid] = sb_fork
                touched_ids.append(gid)
                for aid in g_after:
                    if gid not in self.block_by_id[aid].continued_by:
                        self.block_by_id[aid].continued_by.append(gid)
                for uid in g_updates:
                    if gid not in self.block_by_id[uid].updated_by:
                        self.block_by_id[uid].updated_by.append(gid)
                for cid in g_contra:
                    if gid not in self.block_by_id[cid].contradicted_by:
                        self.block_by_id[cid].contradicted_by.append(gid)
                for fid in g_forgets_ext:
                    self.block_by_id[fid].lifecycle = "archived"
                continue

            gid = self._next_global_id()
            local_to_global[cb.id] = gid
            first_sp = self.span_by_id.get(cb.spans[0]) if cb.spans else None
            ts = first_sp.timestamp if first_sp else ""

            g_after = [x for r in cb.after if (x := resolve_ref(r)) is not None and x != gid]
            g_updates = [x for r in cb.updates if (x := resolve_ref(r)) is not None and x != gid]
            g_contra = [
                x
                for r in cb_contra
                if (x := resolve_ref(r)) is not None and x != gid and x not in g_updates
            ]
            self_forget = any(r.strip().upper() == "SELF" for r in cb.forgets)
            g_forgets = [
                x
                for r in cb.forgets
                if r.strip().upper() != "SELF" and (x := resolve_ref(r)) is not None
            ]

            lifecycle = "archived" if (g_forgets or self_forget) else "active"
            sb = StoredSB(
                global_id=gid,
                session_id=cb.session_id,
                spans=list(cb.spans),
                text=cb.text,
                timestamp=ts,
                standing=cb.standing,
                facets=list(cb.facets),
                lifecycle=lifecycle,
                after=g_after,
                updates=g_updates,
                forgets=g_forgets + ([gid] if self_forget else []),
                occurred_at_hint=cb_occ,
                compile_profile=compile_profile,
                contradicts=g_contra,
            )
            self.blocks.append(sb)
            self.block_by_id[gid] = sb
            touched_ids.append(gid)

            for aid in g_after:
                if gid not in self.block_by_id[aid].continued_by:
                    self.block_by_id[aid].continued_by.append(gid)
            for uid in g_updates:
                if gid not in self.block_by_id[uid].updated_by:
                    self.block_by_id[uid].updated_by.append(gid)
            for cid in g_contra:
                if gid not in self.block_by_id[cid].contradicted_by:
                    self.block_by_id[cid].contradicted_by.append(gid)
            for fid in g_forgets:
                self.block_by_id[fid].lifecycle = "archived"

        self._recompute_sealed_spans()
        return touched_ids

    def _recompute_sealed_spans(self) -> None:
        active_bound = {
            sid for blk in self.blocks if blk.lifecycle == "active" for sid in blk.spans
        }
        self.noop_span_ids -= active_bound
        archived_bound = {
            sid for blk in self.blocks if blk.lifecycle == "archived" for sid in blk.spans
        }
        archived_sess_msgs = {
            (self.span_by_id[sid].session_id, self.span_by_id[sid].msg_idx)
            for sid in archived_bound
            if sid in self.span_by_id
        }
        active_sess_msgs = {
            (self.span_by_id[sid].session_id, self.span_by_id[sid].msg_idx)
            for sid in active_bound
            if sid in self.span_by_id
        }
        # Seal co-message spans ONLY when that message has no active sibling SB (zero collateral over-sealing),
        # AND seal contiguous paired assistant/tool echo turns following a purely archived user turn
        # (plus any assistant forget-confirmation echo sub-spans).
        by_sess_msgs: dict[str, list[tuple[int, str, list[str]]]] = {}
        msg_bucket: dict[tuple[str, int], list[Span]] = {}
        for sp in self.spans:
            msg_bucket.setdefault((sp.session_id, sp.msg_idx), []).append(sp)
        for (sess_id, m_idx), sp_list in sorted(msg_bucket.items()):
            by_sess_msgs.setdefault(sess_id, []).append(
                (m_idx, sp_list[0].role, [x.span_id for x in sp_list])
            )

        forget_echo_re = re.compile(
            r"(?:\b(?:forgot|forgotten|erased|deleted|removed|retracted)\b"
            r"|已封存|已遗忘|已忘掉|已抹除|已抹掉|已删除|已作废|不再记住)",
            re.IGNORECASE,
        )
        echo_chain_sids: set[str] = set()
        for sess_id, msg_rows in by_sess_msgs.items():
            sealing_follow_up = False
            co_located_forget_turn = False
            for idx_r, (m_idx, role_r, sids_r) in enumerate(msg_rows):
                in_arch = (sess_id, m_idx) in archived_sess_msgs
                in_act = (sess_id, m_idx) in active_sess_msgs
                if in_arch:
                    if not in_act:
                        echo_chain_sids.update(sids_r)
                    if role_r == "user":
                        sealing_follow_up = not in_act
                        co_located_forget_turn = in_act
                    elif role_r == "assistant" and idx_r > 0 and not in_act:
                        prev_m, prev_role, prev_sids = msg_rows[idx_r - 1]
                        if (
                            prev_role == "user"
                            and prev_m == m_idx - 1
                            and (sess_id, prev_m) not in active_sess_msgs
                        ):
                            echo_chain_sids.update(prev_sids)
                    continue
                if role_r == "user":
                    sealing_follow_up = False
                    co_located_forget_turn = False
                elif role_r in ("assistant", "tool", "system"):
                    if sealing_follow_up and not in_act:
                        echo_chain_sids.update(sids_r)
                    elif co_located_forget_turn or sealing_follow_up:
                        for s_cand in sids_r:
                            sp_c = self.span_by_id.get(s_cand)
                            if sp_c is not None and forget_echo_re.search(sp_c.full_text):
                                echo_chain_sids.add(s_cand)

        paired_turn_spans = {
            sid for sid in echo_chain_sids if sid not in active_bound
        }
        self.sealed_span_ids = (archived_bound | paired_turn_spans) - active_bound
        for sid, assets in self.span_assets.items():
            sealed = sid in self.sealed_span_ids
            for a in assets:
                a.is_sealed = sealed

    def active_steps_for_prompt(self, max_steps: int = 75) -> list[str]:
        candidates = [b for b in self.blocks if b.lifecycle == "active"][-max_steps:]
        out: list[str] = []
        for b in candidates:
            state = " [superseded]" if b.updated_by else (" [standing]" if b.standing else "")
            conflicts = sorted(set(b.contradicts) | set(b.contradicted_by))
            cf_str = f" [conflicts_with={','.join(conflicts)}]" if conflicts else ""
            fc_str = f" [facets={','.join(b.facets)}]" if b.facets else ""
            ts = f" | {b.timestamp}" if b.timestamp else ""
            out.append(f"{b.global_id} [{b.session_id}{ts}]{state}{cf_str}{fc_str}: {b.text}")
        return out


class TrueSpanReadout:
    """
    Bidirectional `Span <-> SB` Hybrid Readout Engine (v4.1.1):
    - Tombstone sealing (`0%` forgotten-fact leakage) + Ephemeral `NOOP` span masking
    - Connected `updates` forward folding + symmetric dual-alive `contradicts` conflict cross-pull
    - O(Delta) `sync_incremental()` hot-start vector & BM25 incremental append/update without re-encoding old corpus.
    """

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

    @staticmethod
    def _format_span_text(sp: Span) -> str:
        return (f"[{sp.timestamp}] " if sp.timestamp else "") + f"{sp.speaker}: {sp.full_text}"

    @staticmethod
    def _format_sb_display_text(b: StoredSB) -> str:
        if b.occurred_at_hint:
            ts_tag = (
                f"[{b.timestamp} | occurred: {b.occurred_at_hint}] "
                if b.timestamp
                else f"[occurred: {b.occurred_at_hint}] "
            )
            return ts_tag + b.text
        return (f"[{b.timestamp}] " if b.timestamp else "") + b.text

    @staticmethod
    def _format_sb_index_text(b: StoredSB) -> str:
        return b.text + (f" [{' '.join(b.facets)}]" if b.facets else "")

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
        # True uncompiled hot-tail turns sit strictly after the last compiled `msg_idx` of their
        # session (`sp.msg_idx > max_compiled_msg_by_sess[session_id]`). On tiny cold-start stores
        # (`< 24` blocks), unbound unsealed user spans also remain eligible after SB retraction.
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
        self.asst_payload_mask = np.array(
            [
                1.0
                if (
                    sp.role == "assistant"
                    and _span_has_stripped_quantitative_payload(sp, self.domain)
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
        """
        O(Delta) Hot-Start Incremental Vector & BM25 Synchronization:
        - Encodes ONLY newly appended spans and newly appended / in-place-extended SBs (`text` or `facets` mutated).
        - Updates `sealed_span_ids` masks and Surface 3 cohorts in-place without re-encoding or rebuilding BM25.
        - Falls back cleanly to `_full_build()` only if the store shrank (e.g. physical purge).
        """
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

        # Check modified existing SBs (via `op == "extend"` or facet snap) + newly appended SBs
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

            # Symmetric dual-alive conflict pull (`contradicts` / `contradicted_by`)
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
        self,
        raw_query: str,
        *,
        z_sig: float = 3.5,
        z_span_or: float | None = 5.0,
        z_dir_or: float | None = 4.5,
        sup_deref_z: float | None = 1.8,
        raw_fallback_z: float | None = 5.3,
        dag_hop2_z: float | None = 2.1,
        s3_struct_min_seeds: int | None = None,
        stage_d_siblings: dict[int, set[int]] | None = None,
        stage_d_z: float | None = None,
        enable_surface3: bool = False,
        allow_fallback_argmax: bool = False,
        enable_hot_tail: bool = True,
        small_corpus_min_cos: float = 0.50,
        active_sb_mask: np.ndarray | None = None,
        visible_span_mask: np.ndarray | None = None,
        sb_full_visible_mask: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """
        Pure-Mechanism Unbounded Bidirectional TrueSpan Readout (`known_at = now`):
        - Native corpus-wide Whitened `Null-Z` admission + exact `1:1` bound-span dereference (zero arbitrary hard caps).
        - Unified corpus-wide `z_sp` + BM25 hot-tail visibility for uncompiled/unbound unsealed spans (`companion` & `work`).
        - Zero passive D5 (`stage_d_siblings` / `surface3`) contamination by default; clean local OOD abstention.
        """
        core_q, opt_probes = dewrap_query(raw_query)
        opt_clean = [p.strip() for p in opt_probes if p and p.strip()]
        eff_sb_mask = self.active_sb_mask if active_sb_mask is None else active_sb_mask
        eff_sp_mask = (
            self.unsealed_span_mask
            if visible_span_mask is None
            else (self.unsealed_span_mask * visible_span_mask)
        )
        full_sb_vis = (
            eff_sb_mask if sb_full_visible_mask is None else (eff_sb_mask * sb_full_visible_mask)
        )

        n_active_sbs = int(np.sum(eff_sb_mask > 0)) if len(self.store.blocks) > 0 else 0
        n_valid_sp = int(np.sum(eff_sp_mask > 0)) if len(self.store.spans) > 0 else 0

        if n_active_sbs <= 0 and n_valid_sp <= 0:
            return {
                "sb_indices": [],
                "visible_note_sb_indices": [],
                "raw_deref_sb_indices": [],
                "span_indices": [],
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
            }

        all_q_vecs = self.encode_fn([core_q, *opt_clean])
        q_raw = all_q_vecs[0]
        opt_vecs: np.ndarray | None = all_q_vecs[1:] if opt_clean else None
        query_vecs: dict[str, np.ndarray] = {core_q: q_raw}
        if opt_vecs is not None:
            for op_txt, op_vec in zip(opt_clean, opt_vecs, strict=True):
                query_vecs[op_txt] = op_vec
        if q_raw.shape[0] == self.corpus_mean_vec.shape[1]:
            q_c = q_raw - self.corpus_mean_vec[0]
            q_iso = (q_c / (float(np.linalg.norm(q_c)) + 1e-12)).astype(np.float32)
        else:
            q_iso = q_raw

        # Human-Primary, Assistant-Subordinate: primary span Null-Z distribution excludes
        # intentionally unbound historical assistant paragraphs while keeping all active-bound
        # spans and uncompiled hot-tail spans.
        primary_sp_elig = np.where(
            (self.admitted_span_mask > 0) | (self.pending_span_mask > 0), 1.0, 0.0
        ).astype(np.float32)
        primary_sp_mask = eff_sp_mask * primary_sp_elig
        if float(np.sum(primary_sp_mask > 0)) <= 0:
            primary_sp_mask = eff_sp_mask

        if n_valid_sp > 0 and len(self.v_spans_iso) == len(self.store.spans):
            c_sp = (self.v_spans_iso @ q_iso).astype(np.float32)
            raw_cos_sp = (
                (self.v_spans @ q_raw).astype(np.float32)
                if (len(self.v_spans) == len(self.store.spans) and q_raw.shape[0] == self.v_spans.shape[1])
                else c_sp
            )
            b_sp = self.sat_bm_spans.raw_score(core_q)
            z_sp, zc_sp, max_zb_sp = _compute_whitened_null_z_detailed(
                c_sp, b_sp, primary_sp_mask, c_raw=raw_cos_sp
            )
            z_sp_all = (
                z_sp
                if np.array_equal(primary_sp_mask, eff_sp_mask)
                else _compute_whitened_null_z_detailed(c_sp, b_sp, eff_sp_mask, c_raw=raw_cos_sp)[0]
            )
        else:
            c_sp = np.zeros(len(self.store.spans), dtype=np.float32)
            b_sp = np.zeros(len(self.store.spans), dtype=np.float32)
            z_sp = np.full(len(self.store.spans), -999.0, dtype=np.float32)
            z_sp_all = z_sp
            zc_sp = np.full(len(self.store.spans), -999.0, dtype=np.float32)
            raw_cos_sp = np.zeros(len(self.store.spans), dtype=np.float32)
            max_zb_sp = 0.0

        q_toks_core = {
            t for t in tokenize_mixed(core_q) if len(t) >= 2 and not t.startswith("~")
        }

        z_sp_opt_max: np.ndarray | None = None
        if opt_clean and opt_vecs is not None:
            if n_valid_sp > 0 and len(self.v_spans_iso) == len(self.store.spans):
                z_sp_opt_max = np.full(len(self.store.spans), -999.0, dtype=np.float32)
                for op_txt, op_raw in zip(opt_clean, opt_vecs, strict=True):
                    if op_raw.shape[0] == self.corpus_mean_vec.shape[1]:
                        op_c = op_raw - self.corpus_mean_vec[0]
                        op_iso = (op_c / (float(np.linalg.norm(op_c)) + 1e-12)).astype(np.float32)
                    else:
                        op_iso = op_raw
                    op_raw_sp = (
                        (self.v_spans @ op_raw).astype(np.float32)
                        if (
                            len(self.v_spans) == len(self.store.spans)
                            and op_raw.shape[0] == self.v_spans.shape[1]
                        )
                        else None
                    )
                    z_sp_k, _, _ = _compute_whitened_null_z_detailed(
                        (self.v_spans_iso @ op_iso).astype(np.float32),
                        self.sat_bm_spans.raw_score(op_txt),
                        primary_sp_mask,
                        c_raw=op_raw_sp,
                    )
                    z_sp_opt_max = np.maximum(z_sp_opt_max, z_sp_k)

        ordered_sbs: list[int] = []
        raw_deref_sbs: set[int] = set()
        standing_woken: set[int] = set()
        conflict_pairs_set: set[tuple[str, str]] = set()
        conflict_notes: dict[int, list[str]] = {}
        deref_spans: set[int] = set()
        fallback_argmax_used = False
        z_scores = np.full(len(self.store.blocks), -999.0, dtype=np.float32)

        if n_active_sbs > 0:
            c_sb = (self.v_sbs_iso @ q_iso).astype(np.float32)
            raw_cos_sb = (
                (self.v_sbs @ q_raw).astype(np.float32)
                if (
                    len(self.v_sbs) == len(self.store.blocks)
                    and q_raw.shape[0] == self.v_sbs.shape[1]
                )
                else c_sb
            )
            b_sb = self.sat_bm_sbs.raw_score(core_q)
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
                    for bi, sidxs in enumerate(self.bound_sidxs_per_sb)
                ],
                dtype=np.float32,
            )
            zc_sb_bound = np.array(
                [
                    max(
                        (float(zc_sp[si]) for si in sidxs if eff_sp_mask[si] > 0),
                        default=float(zc_sb[bi]),
                    )
                    for bi, sidxs in enumerate(self.bound_sidxs_per_sb)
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
                z_sig
                * (
                    0.86
                    + 0.14
                    * (math.log(n_active_sbs) / math.log(float(SMALL_CORPUS_N_THRESHOLD)))
                )
                if 24 <= n_active_sbs < SMALL_CORPUS_N_THRESHOLD
                else z_sig
            )

            id_to_bi = {b.global_id: idx for idx, b in enumerate(self.store.blocks)}
            elig_standing_bis = [
                bi
                for bi, blk in enumerate(self.store.blocks)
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

            base_set: set[int] = set()
            z_opt_max: np.ndarray | None = None
            opt_standing_hits: set[int] = set()
            global_single_spike = False
            bg_med_sb_cos = 0.0
            bg_med_sp_cos_all = 0.0

            if n_active_sbs >= 24:
                bg_med_sb_cos = float(np.median(raw_cos_sb[eff_sb_mask > 0]))
                bg_med_sp_cos_all = (
                    float(np.median(raw_cos_sp[primary_sp_mask > 0]))
                    if float(np.sum(primary_sp_mask > 0)) > 0
                    else 0.0
                )
                n_prim_sp = max(int(np.sum(primary_sp_mask > 0)), 2)
                # Extreme-value multiplicity scaling sqrt(2*ln(K)) above baseline (N0=60, M0=120)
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
                    sidxs_chk = self.bound_sidxs_per_sb[bi_chk]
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
                if z_span_or is not None:
                    for bi in range(len(self.store.blocks)):
                        if (
                            eff_sb_mask[bi] > 0
                            and float(z_sb_bound[bi]) >= z_span_or
                            and _has_semantic_margin_or_lexical(bi)
                        ):
                            base_set.add(bi)
                if z_dir_or is not None:
                    for bi in range(len(self.store.blocks)):
                        if (
                            eff_sb_mask[bi] > 0
                            and float(z_sb_direct[bi]) >= z_dir_or
                            and _has_semantic_margin_or_lexical(bi)
                        ):
                            base_set.add(bi)
                # Pure-semantic & LCE §1 bound-span penetration OR-gate when SB lexical signal is silent/weak
                if not lexical_strong:
                    for bi in range(len(self.store.blocks)):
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
                # Isolated rare-identifier rescue when `base_set` is otherwise empty (`df <= 4` across corpus)
                if not base_set:
                    n_nz_sp = int(np.sum(b_sp[eff_sp_mask > 0] > 0))
                    n_nz_sb = int(np.sum(b_sb[eff_sb_mask > 0] > 0))
                    if 1 <= n_nz_sp <= 4 or 1 <= n_nz_sb <= 2:
                        for bi, sidxs in enumerate(self.bound_sidxs_per_sb):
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

                # Independent MCQ option-probe channel (strictly bypassed when opt_probes is empty -> bit-exact non-MCQ path).
                if opt_clean and opt_vecs is not None:
                    n_sbs = len(self.store.blocks)
                    z_opt_max = np.full(n_sbs, -999.0, dtype=np.float32)
                    z_opt_span_max = np.full(n_sbs, -999.0, dtype=np.float32)
                    z_opt_dir_max = np.full(n_sbs, -999.0, dtype=np.float32)
                    has_v_sbs = len(self.v_sbs) == n_sbs
                    for op_txt, op_raw in zip(opt_clean, opt_vecs, strict=True):
                        if op_raw.shape[0] == self.corpus_mean_vec.shape[1]:
                            op_c = op_raw - self.corpus_mean_vec[0]
                            op_iso = (op_c / (float(np.linalg.norm(op_c)) + 1e-12)).astype(
                                np.float32
                            )
                        else:
                            op_iso = op_raw
                        op_raw_sp_mc = (
                            (self.v_spans @ op_raw).astype(np.float32)
                            if (
                                len(self.v_spans) == len(self.store.spans)
                                and op_raw.shape[0] == self.v_spans.shape[1]
                            )
                            else None
                        )
                        op_raw_sb_mc = (
                            (self.v_sbs @ op_raw).astype(np.float32)
                            if (has_v_sbs and op_raw.shape[0] == self.v_sbs.shape[1])
                            else None
                        )
                        z_sp_k, zc_sp_k, _ = (
                            _compute_whitened_null_z_detailed(
                                (self.v_spans_iso @ op_iso).astype(np.float32),
                                self.sat_bm_spans.raw_score(op_txt),
                                primary_sp_mask,
                                c_raw=op_raw_sp_mc,
                            )
                            if (n_valid_sp > 0 and len(self.v_spans_iso) == len(self.store.spans))
                            else (
                                np.full(len(self.store.spans), -999.0, dtype=np.float32),
                                np.full(len(self.store.spans), -999.0, dtype=np.float32),
                                0.0,
                            )
                        )
                        z_dir_k, zc_sb_k, max_zb_k = _compute_whitened_null_z_detailed(
                            (self.v_sbs_iso @ op_iso).astype(np.float32),
                            self.sat_bm_sbs.raw_score(op_txt),
                            eff_sb_mask,
                            c_raw=op_raw_sb_mc,
                        )
                        z_bnd_k = np.array(
                            [
                                max(
                                    (float(z_sp_k[si]) for si in sidxs if eff_sp_mask[si] > 0),
                                    default=float(z_dir_k[bi]),
                                )
                                for bi, sidxs in enumerate(self.bound_sidxs_per_sb)
                            ],
                            dtype=np.float32,
                        )
                        zc_bnd_k = np.array(
                            [
                                max(
                                    (float(zc_sp_k[si]) for si in sidxs if eff_sp_mask[si] > 0),
                                    default=float(zc_sb_k[bi]),
                                )
                                for bi, sidxs in enumerate(self.bound_sidxs_per_sb)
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
                        # Option-level standing semantic probe wakeup (Bonferroni-guarded)
                        if elig_standing_bis and _is_substantive_standing_query(op_txt):
                            raw_cos_k = (
                                (self.v_sbs @ op_raw).astype(np.float32)
                                if (has_v_sbs and op_raw.shape[0] == self.v_sbs.shape[1])
                                else (self.v_sbs_iso @ op_iso).astype(np.float32)
                            )
                            bg_med_k = float(np.median(raw_cos_k[eff_sb_mask > 0]))
                            for bi in elig_standing_bis:
                                k_sp = max(
                                    sum(
                                        1
                                        for si in self.bound_sidxs_per_sb[bi]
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
                                    and float(raw_cos_k[bi])
                                    >= bg_med_k + standing_cos_margin + 0.01
                                ):
                                    opt_standing_hits.add(bi)

                    opt_z_sig = eff_z_sig + 0.35
                    for bi in range(n_sbs):
                        if eff_sb_mask[bi] <= 0:
                            continue
                        if float(z_opt_max[bi]) >= opt_z_sig:
                            base_set.add(bi)
                        elif (
                            z_span_or is not None
                            and float(z_opt_span_max[bi]) >= z_span_or + 0.35
                        ):
                            base_set.add(bi)
                        elif z_dir_or is not None and float(z_opt_dir_max[bi]) >= z_dir_or + 0.35:
                            base_set.add(bi)

                term_z = sorted(
                    [
                        float(z_scores[bi])
                        for bi in range(len(self.store.blocks))
                        if eff_sb_mask[bi] > 0
                        and not any(
                            (uid in id_to_bi and eff_sb_mask[id_to_bi[uid]] > 0)
                            for uid in self.store.blocks[bi].updated_by
                        )
                    ],
                    reverse=True,
                )
                global_single_spike = len(term_z) >= 2 and (term_z[0] - term_z[1]) >= 1.35

                if not global_single_spike:
                    # Broad multi-block right-tail excess-mass test vs Gaussian null P(Z >= 2.35) = 0.0094:
                    # only expands multi-block clusters when observed tail count significantly exceeds
                    # binomial null expectation (never flooding 10+ Z=2.2 blocks on a 2-seed tie).
                    if len(base_set) <= 4:
                        obs_tail = int(np.sum((eff_sb_mask > 0) & (z_scores >= 2.35)))
                        exp_tail = 0.0094 * n_active_sbs
                        min_obs_tail = 4 if n_active_sbs < 80 else 6
                        if obs_tail >= max(min_obs_tail, int(math.ceil(2.8 * exp_tail + 3.0))):
                            for bi in range(len(self.store.blocks)):
                                if (
                                    eff_sb_mask[bi] > 0
                                    and float(z_scores[bi]) >= 2.85
                                    and _has_semantic_margin_or_lexical(bi)
                                ):
                                    base_set.add(bi)
            else:
                # Small-corpus (< 24 active blocks) finite-sample guard where Median/MAD saturates:
                # admit genuinely matching active blocks via raw cosine or lexical BM25/token match,
                # cleanly rejecting random low-cosine OOD noise without finite-MAD Z blowup.
                probe_pairs: list[tuple[str, set[str], np.ndarray, np.ndarray]] = [
                    (
                        core_q,
                        q_toks_core,
                        raw_cos_sb,
                        raw_cos_sp,
                    )
                ]
                if opt_clean and opt_vecs is not None:
                    has_v_sbs_sc = len(self.v_sbs) == len(self.store.blocks)
                    has_v_sps_sc = len(self.v_spans) == len(self.store.spans)
                    for op_txt, op_raw in zip(opt_clean, opt_vecs, strict=True):
                        op_toks = {
                            t
                            for t in tokenize_mixed(op_txt)
                            if len(t) >= 2 and not t.startswith("~")
                        }
                        op_cos_sb = (
                            (self.v_sbs @ op_raw).astype(np.float32)
                            if (has_v_sbs_sc and op_raw.shape[0] == self.v_sbs.shape[1])
                            else np.zeros(len(self.store.blocks), dtype=np.float32)
                        )
                        op_cos_sp = (
                            (self.v_spans @ op_raw).astype(np.float32)
                            if (has_v_sps_sc and op_raw.shape[0] == self.v_spans.shape[1])
                            else np.zeros(len(self.store.spans), dtype=np.float32)
                        )
                        probe_pairs.append((op_txt, op_toks, op_cos_sb, op_cos_sp))

                for p_txt, p_toks, p_cos_sb, p_cos_sp in probe_pairs:
                    bm_sb_norm = self.bm_sbs.score(p_txt)
                    bm_sp_norm_sc = (
                        self.bm_spans.score(p_txt)
                        if n_valid_sp > 0
                        else np.zeros(len(self.store.spans), dtype=np.float32)
                    )
                    for bi in range(len(self.store.blocks)):
                        if eff_sb_mask[bi] <= 0:
                            continue
                        best_c = float(p_cos_sb[bi])
                        best_bm = float(bm_sb_norm[bi])
                        doc_toks = {
                            t
                            for t in tokenize_mixed(self.sb_index_texts[bi])
                            if len(t) >= 2 and not t.startswith("~")
                        }
                        for si in self.bound_sidxs_per_sb[bi]:
                            if eff_sp_mask[si] > 0:
                                best_c = max(best_c, float(p_cos_sp[si]))
                                best_bm = max(best_bm, float(bm_sp_norm_sc[si]))
                                doc_toks.update(
                                    t
                                    for t in tokenize_mixed(self.span_texts[si])
                                    if len(t) >= 2 and not t.startswith("~")
                                )
                        n_hit_toks = len(p_toks & doc_toks)
                        tok_cov = n_hit_toks / len(p_toks) if p_toks else 0.0
                        if (
                            best_c >= small_corpus_min_cos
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

            # Two-tier standing=True pure-semantic cosine wakeup bypass (both work & companion profiles,
            # multiplicity-calibrated over active standing pool size & bound-span count)
            standing_woken = set(opt_standing_hits)
            if elig_standing_bis and _is_substantive_standing_query(core_q):
                if n_active_sbs >= 24:
                    bg_med_cos = float(np.median(raw_cos_sb[eff_sb_mask > 0]))
                    for bi in elig_standing_bis:
                        k_sp = max(
                            sum(1 for si in self.bound_sidxs_per_sb[bi] if eff_sp_mask[si] > 0),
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
                    bm_sb_st = self.bm_sbs.score(core_q)
                    bg_med_cos_sc = float(np.median(raw_cos_sb[eff_sb_mask > 0]))
                    for bi in elig_standing_bis:
                        st_toks = {
                            t
                            for t in tokenize_mixed(self.sb_index_texts[bi])
                            if len(t) >= 2 and not t.startswith("~")
                        }
                        best_st_cos = float(raw_cos_sb[bi])
                        for si in self.bound_sidxs_per_sb[bi]:
                            if eff_sp_mask[si] > 0:
                                best_st_cos = max(best_st_cos, float(raw_cos_sp[si]))
                                st_toks.update(
                                    t
                                    for t in tokenize_mixed(self.span_texts[si])
                                    if len(t) >= 2 and not t.startswith("~")
                                )
                        n_st_hits = len(q_toks_core & st_toks)
                        st_cov = n_st_hits / len(q_toks_core) if q_toks_core else 0.0
                        if (
                            best_st_cos >= small_corpus_min_cos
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

            if not base_set and allow_fallback_argmax:
                fallback_argmax_used = True
                if not standing_woken:
                    if 1 <= n_active_sbs < SMALL_CORPUS_N_THRESHOLD:
                        ranked_active = sorted(
                            (bi for bi in range(len(self.store.blocks)) if eff_sb_mask[bi] > 0),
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

            base_sbs = sorted(base_set)
            admitted_sbs = set(base_sbs) | set(standing_woken)

            if (enable_surface3 or s3_struct_min_seeds is not None) and not global_single_spike:
                for g in self.surface3_groups:
                    act_members = [bi for bi in g["member_bis"] if eff_sb_mask[bi] > 0]
                    if len(act_members) < 3:
                        continue
                    m_z = sorted([float(z_scores[bi]) for bi in act_members], reverse=True)
                    if len(m_z) >= 2 and (m_z[0] - m_z[1]) >= 1.25:
                        continue
                    cand_labels = g.get("all_labels") or [g["label"]]
                    best_lbl_ov = max(
                        len(
                            q_toks_core
                            & {
                                t
                                for t in tokenize_mixed(lbl)
                                if len(t) >= 2 and not t.startswith("~")
                            }
                        )
                        / max(
                            len(
                                {
                                    t
                                    for t in tokenize_mixed(lbl)
                                    if len(t) >= 2 and not t.startswith("~")
                                }
                            ),
                            1,
                        )
                        for lbl in cand_labels
                    )
                    sig_members = sum(1 for zv in m_z if zv >= 2.0)
                    struct_seeds = (
                        sum(
                            1
                            for bi in act_members
                            if bi in base_set and float(z_scores[bi]) >= 3.0
                        )
                        if (s3_struct_min_seeds is not None and len(act_members) <= 28)
                        else 0
                    )
                    if (best_lbl_ov >= 0.50 and sig_members >= 2) or (
                        s3_struct_min_seeds is not None and struct_seeds >= s3_struct_min_seeds
                    ):
                        admitted_sbs.update(act_members)

            core_seed_sbs = set(base_set)
            q_seed = list(core_seed_sbs)
            while q_seed:
                cur_bi = q_seed.pop()
                for ub_id in self.store.blocks[cur_bi].updated_by:
                    ubi = id_to_bi.get(ub_id)
                    if ubi is not None and eff_sb_mask[ubi] > 0 and ubi not in core_seed_sbs:
                        core_seed_sbs.add(ubi)
                        q_seed.append(ubi)
            admitted_sbs.update(core_seed_sbs)

            # Semantically-bounded `after` / `continued_by` neighbor expansion (`[M1b]`, LCE_DESIGN §8 12-06):
            # - `updates` precursors preserve state-evolution chain (`upd_hop_z`).
            # - Backward `after` requires query affinity and a higher bar across sessions.
            # - Forward `continued_by` never auto-expands across different sessions on mature stores (`N >= 24`)
            #   and tightens within-session forward walks on retrospective/pre-cutoff queries.
            mature_dag_guard = n_active_sbs >= 24
            is_retro_horizon = bool(_RETROSPECTIVE_HORIZON_QUERY_RE.search(core_q))

            def _has_neighbor_query_affinity(rbi_chk: int) -> bool:
                if not mature_dag_guard:
                    return True
                if float(b_sb[rbi_chk]) > 1e-6 or float(raw_cos_sb[rbi_chk]) >= bg_med_sb_cos + 0.06:
                    return True
                return any(
                    eff_sp_mask[si_n] > 0
                    and (
                        float(b_sp[si_n]) > 1e-6
                        or float(raw_cos_sp[si_n]) >= bg_med_sp_cos_all + 0.06
                    )
                    for si_n in self.bound_sidxs_per_sb[rbi_chk]
                )

            upd_hop_z = min(1.6, float(sup_deref_z)) if sup_deref_z is not None else 1.6
            hop1_updates_added: set[int] = set()
            hop1_after_same_sess: set[int] = set()
            hop1_legacy_small: set[int] = set()
            updates_chain_bis: set[int] = set()
            cross_after_z_thr = max(2.75, eff_z_sig - 1.05)
            same_after_z_thr = 1.80 if mature_dag_guard else 1.60
            same_cont_z_thr = (
                max(2.90, eff_z_sig - 0.85)
                if (mature_dag_guard and is_retro_horizon)
                else (2.25 if mature_dag_guard else 1.60)
            )

            for bi in list(core_seed_sbs):
                blk_b = self.store.blocks[bi]
                for ref_id in blk_b.updates:
                    rbi = id_to_bi.get(ref_id)
                    if rbi is not None and eff_sb_mask[rbi] > 0 and float(z_scores[rbi]) >= upd_hop_z:
                        if rbi not in admitted_sbs:
                            hop1_updates_added.add(rbi)
                        admitted_sbs.add(rbi)
                        updates_chain_bis.add(rbi)
                for ref_id in blk_b.after:
                    rbi = id_to_bi.get(ref_id)
                    if rbi is None or eff_sb_mask[rbi] <= 0 or not _has_neighbor_query_affinity(rbi):
                        continue
                    same_sess = self.store.blocks[rbi].session_id == blk_b.session_id
                    req_z = same_after_z_thr if same_sess else cross_after_z_thr
                    if float(z_scores[rbi]) >= req_z:
                        if rbi not in admitted_sbs:
                            if same_sess:
                                hop1_after_same_sess.add(rbi)
                            if not mature_dag_guard:
                                hop1_legacy_small.add(rbi)
                        admitted_sbs.add(rbi)
                for ref_id in blk_b.continued_by:
                    rbi = id_to_bi.get(ref_id)
                    if rbi is None or eff_sb_mask[rbi] <= 0:
                        continue
                    same_sess = self.store.blocks[rbi].session_id == blk_b.session_id
                    if mature_dag_guard and not same_sess:
                        continue
                    if float(z_scores[rbi]) >= same_cont_z_thr and _has_neighbor_query_affinity(rbi):
                        if rbi not in admitted_sbs and not mature_dag_guard:
                            hop1_legacy_small.add(rbi)
                        admitted_sbs.add(rbi)

            if dag_hop2_z is not None:
                for bi in list(hop1_updates_added):
                    blk_h1 = self.store.blocks[bi]
                    for ref_id in blk_h1.updates:
                        rbi = id_to_bi.get(ref_id)
                        if (
                            rbi is not None
                            and eff_sb_mask[rbi] > 0
                            and float(z_scores[rbi]) >= dag_hop2_z
                        ):
                            admitted_sbs.add(rbi)
                            if bi in updates_chain_bis:
                                updates_chain_bis.add(rbi)
                eff_hop2_after_z = max(float(dag_hop2_z), 2.30) if mature_dag_guard else float(dag_hop2_z)
                for bi in list(hop1_after_same_sess if mature_dag_guard else hop1_legacy_small):
                    blk_h1 = self.store.blocks[bi]
                    cand_refs = (
                        blk_h1.after
                        if mature_dag_guard
                        else (blk_h1.after + blk_h1.continued_by)
                    )
                    for ref_id in cand_refs:
                        rbi = id_to_bi.get(ref_id)
                        if (
                            rbi is not None
                            and eff_sb_mask[rbi] > 0
                            and (
                                not mature_dag_guard
                                or self.store.blocks[rbi].session_id == blk_h1.session_id
                            )
                            and float(z_scores[rbi]) >= eff_hop2_after_z
                            and _has_neighbor_query_affinity(rbi)
                        ):
                            admitted_sbs.add(rbi)

            eff_stage_d_z = (
                2.3 if (stage_d_siblings is not None and stage_d_z is None) else stage_d_z
            )
            if stage_d_siblings is not None and eff_stage_d_z is not None:
                for bi in list(core_seed_sbs):
                    for sbi in stage_d_siblings.get(bi, ()):
                        if (
                            eff_sb_mask[sbi] > 0
                            and full_sb_vis[sbi] > 0
                            and float(z_scores[sbi]) >= eff_stage_d_z
                        ):
                            admitted_sbs.add(sbi)

            # Dual-alive `contradicts` / `contradicted_by` symmetric conflict peer closure
            conflict_pulled_bis: set[int] = set()
            for bi in list(admitted_sbs):
                blk_c = self.store.blocks[bi]
                for peer_id in blk_c.contradicts + blk_c.contradicted_by:
                    pbi = id_to_bi.get(peer_id)
                    if pbi is not None and eff_sb_mask[pbi] > 0 and full_sb_vis[pbi] > 0:
                        admitted_sbs.add(pbi)
                        conflict_pulled_bis.add(pbi)
                        conflict_pulled_bis.add(bi)
                        pair = tuple(
                            sorted(
                                (blk_c.global_id, peer_id), key=lambda gid: id_to_bi.get(gid, 0)
                            )
                        )
                        conflict_pairs_set.add((pair[0], pair[1]))

            conflict_resolved_bis = set(conflict_pulled_bis)
            q_cf = list(conflict_pulled_bis)
            while q_cf:
                cur_cf = q_cf.pop()
                for ub_id in self.store.blocks[cur_cf].updated_by:
                    ubi = id_to_bi.get(ub_id)
                    if ubi is not None and eff_sb_mask[ubi] > 0 and ubi not in conflict_resolved_bis:
                        conflict_resolved_bis.add(ubi)
                        q_cf.append(ubi)

            queue_f = list(admitted_sbs)
            while queue_f:
                cur_bi = queue_f.pop()
                for ub_id in self.store.blocks[cur_bi].updated_by:
                    ubi = id_to_bi.get(ub_id)
                    if ubi is not None and eff_sb_mask[ubi] > 0 and ubi not in admitted_sbs:
                        admitted_sbs.add(ubi)
                        queue_f.append(ubi)

            ordered_sbs = sorted(admitted_sbs)
            admitted_set_final = set(ordered_sbs)
            for bi in ordered_sbs:
                blk = self.store.blocks[bi]
                peers = [
                    pid
                    for pid in dict.fromkeys(blk.contradicts + blk.contradicted_by)
                    if pid in id_to_bi and id_to_bi[pid] in admitted_set_final
                ]
                if peers:
                    conflict_notes[bi] = peers

            # `raw_of_sb="hits"` (LCE_DESIGN 11-08): direct Null-Z hits, terminal `updates` heads,
            # woken standing hits, conflict peers, and `sup_deref_z`-qualified `updates` precursors
            # dereference their 1:1 bound raw spans; auxiliary neighbors pulled purely along `after`
            # / `continued_by` carry their 1-line `SB.text` summary without dumping neighbor chatter.
            deref_eligible_sbs = (
                core_seed_sbs | standing_woken | conflict_resolved_bis | updates_chain_bis
            )
            for bi in ordered_sbs:
                if bi not in deref_eligible_sbs:
                    continue
                blk = self.store.blocks[bi]
                has_active_updater = any(
                    (uid in id_to_bi and eff_sb_mask[id_to_bi[uid]] > 0) for uid in blk.updated_by
                )
                sup_ok = (
                    (bi in base_set)
                    or (bi in conflict_pulled_bis)
                    or (
                        bi in updates_chain_bis
                        and sup_deref_z is not None
                        and float(z_scores[bi]) >= sup_deref_z
                    )
                    or (
                        bi in core_seed_sbs
                        and sup_deref_z is not None
                        and float(z_scores[bi]) >= sup_deref_z
                    )
                )
                if (not has_active_updater) or sup_ok:
                    raw_deref_sbs.add(bi)
                    for si in self.bound_sidxs_per_sb[bi]:
                        if eff_sp_mask[si] > 0:
                            deref_spans.add(si)

        # Corpus-wide hot-tail visibility for uncompiled/unbound pending spans across BOTH
        # `companion` and `work` profiles inside the exact same whitened `z_sp` + BM25 distribution.
        hot_tail_spans: set[int] = set()
        if enable_hot_tail and n_valid_sp > 0:
            pending_mask = getattr(self, "pending_span_mask", None)
            if pending_mask is None or len(pending_mask) != len(self.store.spans):
                any_bnd = {sid for b in self.store.blocks for sid in b.spans}
                noop_s = getattr(self.store, "noop_span_ids", set())
                pending_mask = np.array(
                    [
                        1.0
                        if (
                            sp.span_id not in self.store.sealed_span_ids
                            and sp.span_id not in noop_s
                            and sp.span_id not in any_bnd
                        )
                        else 0.0
                        for sp in self.store.spans
                    ],
                    dtype=np.float32,
                )
            pending_elig = (pending_mask > 0) & (eff_sp_mask > 0)
            if np.any(pending_elig):
                if n_valid_sp >= 24:
                    eff_sp_z_sig = (
                        z_sig
                        * (
                            0.86
                            + 0.14
                            * (
                                math.log(min(n_valid_sp, SMALL_CORPUS_N_THRESHOLD))
                                / math.log(float(SMALL_CORPUS_N_THRESHOLD))
                            )
                        )
                        if n_valid_sp < SMALL_CORPUS_N_THRESHOLD
                        else z_sig
                    )
                    bg_med_sp_cos = float(np.median(raw_cos_sp[eff_sp_mask > 0]))
                    n_nz_ht_sp = int(np.sum(b_sp[eff_sp_mask > 0] > 0))
                    sem_ht_z_thr = 3.15 + max(
                        0.0,
                        math.sqrt(2.0 * math.log(max(n_valid_sp, 2)))
                        - math.sqrt(2.0 * math.log(120.0)),
                    )
                    for si in np.flatnonzero(pending_elig):
                        idx_i = int(si)
                        has_sp_margin = (
                            float(b_sp[idx_i]) > 1e-6
                            or float(raw_cos_sp[idx_i]) >= bg_med_sp_cos + 0.08
                        )
                        if (
                            (float(z_sp[idx_i]) >= eff_sp_z_sig and has_sp_margin)
                            or (
                                1 <= n_nz_ht_sp <= 4
                                and float(b_sp[idx_i]) >= 6.8
                                and float(z_sp[idx_i]) >= 1.90
                            )
                            or (
                                z_sp_opt_max is not None
                                and float(z_sp_opt_max[idx_i]) >= eff_sp_z_sig + 0.35
                            )
                            or (
                                max_zb_sp < 2.5
                                and float(zc_sp[idx_i]) >= sem_ht_z_thr
                                and float(raw_cos_sp[idx_i]) >= bg_med_sp_cos + 0.08
                            )
                        ):
                            hot_tail_spans.add(idx_i)
                else:
                    bm_sp_small = self.bm_spans.score(core_q)
                    for si in np.flatnonzero(pending_elig):
                        idx_i = int(si)
                        sp_toks = {
                            t
                            for t in tokenize_mixed(self.span_texts[idx_i])
                            if len(t) >= 2 and not t.startswith("~")
                        }
                        n_sp_hits = len(q_toks_core & sp_toks)
                        sp_cov = n_sp_hits / len(q_toks_core) if q_toks_core else 0.0
                        if (
                            float(raw_cos_sp[idx_i]) >= small_corpus_min_cos
                            or (n_sp_hits >= 1 and float(bm_sp_small[idx_i]) >= 0.80)
                            or (n_sp_hits >= 1 and sp_cov >= 0.45 and float(bm_sp_small[idx_i]) > 0.0)
                            or (n_sp_hits >= 2 and float(bm_sp_small[idx_i]) >= 0.30)
                        ):
                            hot_tail_spans.add(idx_i)

                # Pair immediate pending user<->assistant turn-exchange partner in the same session
                if hot_tail_spans:
                    seed_ht = list(hot_tail_spans)
                    n_total_sp = len(self.store.spans)
                    for si in seed_ht:
                        sp_i = self.store.spans[si]
                        if sp_i.role not in ("user", "assistant"):
                            continue
                        lo_j = max(0, si - 3)
                        hi_j = min(n_total_sp, si + 4)
                        for sj in range(lo_j, hi_j):
                            if sj == si or not pending_elig[sj]:
                                continue
                            sp_j = self.store.spans[sj]
                            if (
                                sp_j.session_id == sp_i.session_id
                                and sp_j.role in ("user", "assistant")
                                and sp_j.role != sp_i.role
                                and abs(sp_j.msg_idx - sp_i.msg_idx) <= 1
                            ):
                                hot_tail_spans.add(sj)
                deref_spans.update(hot_tail_spans)

        raw_fallback_spans: list[int] = list(hot_tail_spans)
        if self.raw_fallback and raw_fallback_z is not None and n_valid_sp > 0:
            all_active_bound = {
                si
                for bi, sidxs in enumerate(self.bound_sidxs_per_sb)
                if bi < len(eff_sb_mask) and eff_sb_mask[bi] > 0
                for si in sidxs
            }
            for si in range(len(self.store.spans)):
                if (
                    si not in deref_spans
                    and si not in all_active_bound
                    and eff_sp_mask[si] > 0
                    and (
                        float(z_sp_all[si]) >= raw_fallback_z
                        or (
                            z_sp_opt_max is not None
                            and float(z_sp_opt_max[si]) >= raw_fallback_z + 0.35
                        )
                    )
                ):
                    deref_spans.add(si)
                    raw_fallback_spans.append(si)

        return {
            "sb_indices": ordered_sbs,
            "visible_note_sb_indices": [bi for bi in ordered_sbs if full_sb_vis[bi] > 0],
            "raw_deref_sb_indices": sorted(bi for bi in raw_deref_sbs if full_sb_vis[bi] > 0),
            "span_indices": sorted(deref_spans),
            "hot_tail_span_indices": sorted(hot_tail_spans),
            "raw_fallback_span_indices": sorted(set(raw_fallback_spans)),
            "standing_woken_sb_indices": sorted(standing_woken),
            "conflict_pairs": sorted(conflict_pairs_set),
            "conflict_notes": conflict_notes,
            "z_scores": z_scores,
            "span_affinities": z_sp,
            "fallback_argmax_used": fallback_argmax_used,
            "active_sb_count": n_active_sbs,
            "query_vecs": query_vecs,
        }
