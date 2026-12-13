"""Rolling Multi-Window TrueSpan Store (`updates` / `forgets` / `contradicts` / `NOOP` / `Surface-3` Facets) & Incremental Hybrid Readout Engine (v4.1.1)."""

from __future__ import annotations

import ast
import math
import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .contract import _COMMON_FORBIDDEN, _RD_EXTRA_FORBIDDEN, CompiledSB, resolve_compile_profile
from .segmenter import Span

_COMPOUND_TOK_RE = re.compile(r"[a-z0-9]+(?:[._/-][a-z0-9]+)*|[\u4e00-\u9fff]+", re.IGNORECASE)


def tokenize_mixed(text: str) -> list[str]:
    """Tokenize prose, code identifiers (`lines.sqlite` -> `lines.sqlite`, `lines`, `sqlite`), and CJK unigrams+bigrams."""
    out: list[str] = []
    for m in _COMPOUND_TOK_RE.finditer((text or "").lower()):
        tok = m.group(0)
        if "\u4e00" <= tok[0] <= "\u9fff":
            out.extend(list(tok))
            if len(tok) >= 2:
                out.extend(tok[i : i + 2] for i in range(len(tok) - 1))
        elif any(sep in tok for sep in (".", "_", "/", "-")):
            if any(c.isalpha() for c in tok):
                out.append(tok)
            for sub in re.split(r"[._/-]+", tok):
                if len(sub) >= 1 and sub.isalnum():
                    out.append(sub)
        else:
            out.append(tok)
    return out


def _span_has_stripped_quantitative_payload(sp: Span, domain: str) -> bool:
    """True when an assistant span carries code or quantitative measurements contractually stripped from `SB.text`."""
    if sp.kind == "code":
        return True
    pats = _COMMON_FORBIDDEN + (_RD_EXTRA_FORBIDDEN if domain == "rd" else [])
    return any(p.search(sp.full_text) for p, _ in pats)


class SimpleBM25:
    """Zero-dependency Okapi BM25 over prose, technical identifiers, and CJK tokens with O(Delta) incremental update support."""

    def __init__(self, docs: Sequence[str], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.n = 0
        self.doc_tfs: list[Counter[str]] = []
        self.doc_lens: list[int] = []
        self.df: Counter[str] = Counter()
        self._total_len = 0
        self.avgdl = 0.0
        self.idf: dict[str, float] = {}
        if docs:
            self.append_docs(docs)

    def _recompute_idf(self) -> None:
        self.avgdl = self._total_len / max(self.n, 1)
        self.idf = {
            w: math.log(1.0 + (self.n - freq + 0.5) / (freq + 0.5))
            for w, freq in self.df.items()
            if freq > 0
        }

    def append_docs(self, new_docs: Sequence[str]) -> None:
        if not new_docs:
            return
        for d in new_docs:
            toks = tokenize_mixed(d)
            tf = Counter(toks)
            self.doc_tfs.append(tf)
            dl = len(toks)
            self.doc_lens.append(dl)
            self._total_len += dl
            self.n += 1
            for w in tf:
                self.df[w] += 1
        self._recompute_idf()

    def replace_doc(self, idx: int, new_doc: str) -> None:
        old_tf = self.doc_tfs[idx]
        old_dl = self.doc_lens[idx]
        for w in old_tf:
            self.df[w] -= 1
            if self.df[w] <= 0:
                del self.df[w]
        toks = tokenize_mixed(new_doc)
        new_tf = Counter(toks)
        new_dl = len(toks)
        self.doc_tfs[idx] = new_tf
        self.doc_lens[idx] = new_dl
        self._total_len += new_dl - old_dl
        for w in new_tf:
            self.df[w] += 1
        self._recompute_idf()

    def score(self, query: str) -> np.ndarray:
        scores = np.zeros(self.n, dtype=np.float32)
        if self.n == 0:
            return scores
        q_toks = tokenize_mixed(query)
        if not q_toks:
            return scores
        for idx, tf_map in enumerate(self.doc_tfs):
            dl = self.doc_lens[idx]
            denom_base = self.k1 * (1.0 - self.b + self.b * dl / max(self.avgdl, 1e-6))
            s = 0.0
            for tok in q_toks:
                freq = tf_map.get(tok, 0)
                if freq:
                    s += self.idf.get(tok, 0.0) * (freq * (self.k1 + 1.0)) / (freq + denom_base)
            scores[idx] = s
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
        self._total_len = 0
        self.avgdl = 0.0
        self.idf: dict[str, float] = {}
        if docs:
            self.append_docs(docs)

    def _recompute_idf(self) -> None:
        self.avgdl = self._total_len / max(self.n, 1)
        max_df = max(3, int(self.max_df_ratio * self.n)) if self.n >= 50 else self.n + 1
        self.idf = {
            w: math.log(1.0 + (self.n - freq + 0.5) / (freq + 0.5))
            for w, freq in self.df.items()
            if 0 < freq <= max_df
        }

    def append_docs(self, new_docs: Sequence[str]) -> None:
        if not new_docs:
            return
        for d in new_docs:
            toks = [t for t in tokenize_mixed(d) if len(t) >= 2]
            tf = Counter(toks)
            self.doc_tfs.append(tf)
            dl = len(toks)
            self.doc_lens.append(dl)
            self._total_len += dl
            self.n += 1
            for w in tf:
                self.df[w] += 1
        self._recompute_idf()

    def replace_doc(self, idx: int, new_doc: str) -> None:
        old_tf = self.doc_tfs[idx]
        old_dl = self.doc_lens[idx]
        for w in old_tf:
            self.df[w] -= 1
            if self.df[w] <= 0:
                del self.df[w]
        toks = [t for t in tokenize_mixed(new_doc) if len(t) >= 2]
        new_tf = Counter(toks)
        new_dl = len(toks)
        self.doc_tfs[idx] = new_tf
        self.doc_lens[idx] = new_dl
        self._total_len += new_dl - old_dl
        for w in new_tf:
            self.df[w] += 1
        self._recompute_idf()

    def raw_score(self, query: str) -> np.ndarray:
        raw = np.zeros(self.n, dtype=np.float32)
        if self.n == 0:
            return raw
        q_toks = [t for t in tokenize_mixed(query) if t in self.idf]
        if not q_toks:
            return raw
        q_set = list(dict.fromkeys(q_toks))
        for idx, tf_map in enumerate(self.doc_tfs):
            dl = self.doc_lens[idx]
            denom_base = self.k1 * (1.0 - self.b + self.b * dl / max(self.avgdl, 1e-6))
            s = 0.0
            for tok in q_set:
                freq = tf_map.get(tok, 0)
                if freq:
                    s += self.idf[tok] * (freq * (self.k1 + 1.0)) / (freq + denom_base)
            raw[idx] = s
        return raw

    def score(self, query: str) -> np.ndarray:
        raw = self.raw_score(query)
        return (raw / (raw + self.k_sat)).astype(np.float32)


def compute_whitened_null_z(
    c_iso: np.ndarray,
    b_raw: np.ndarray,
    valid_mask: np.ndarray,
    *,
    w_c: float = 0.60,
    w_b: float = 0.40,
    b_floor: float = 4.0,
) -> np.ndarray:
    """
    Stouffer's Whitened Two-Channel Corpus-Null Z-Score:
    - Standardizes continuous centered cosine `c_iso` via robust Gaussian `Median / (1.4826 * MAD)`.
    - Standardizes zero-inflated Okapi BM25 `b_raw` via `Mean / max(SD, b_floor)` (preventing zero-point-mass MAD collapse).
    - Combines channels accounting for empirical cross-channel correlation `rho` so the joint null has unit scale `N(0, 1)`.
    """
    valid = valid_mask > 0
    if not np.any(valid):
        return np.full(len(c_iso), -999.0, dtype=np.float32)

    cv = c_iso[valid]
    med_c = float(np.median(cv))
    mad_c = float(np.median(np.abs(cv - med_c))) * 1.4826 + 1e-6
    zc = (c_iso - med_c) / mad_c

    bv = b_raw[valid]
    mu_b = float(np.mean(bv))
    sd_b = max(float(np.std(bv)), b_floor)
    zb = (b_raw - mu_b) / sd_b

    zcv, zbv = zc[valid], zb[valid]
    if float(np.std(zbv)) > 1e-5 and float(np.std(zcv)) > 1e-5 and len(zcv) >= 4:
        corr_val = float(np.corrcoef(zcv, zbv)[0, 1])
        rho = max(0.0, corr_val) if not math.isnan(corr_val) else 0.0
    else:
        rho = 0.0

    denom = math.sqrt(w_c * w_c + w_b * w_b + 2.0 * w_c * w_b * rho)
    zj = (w_c * zc + w_b * zb) / denom
    zjv = zj[valid]
    med_j = float(np.median(zjv))
    mad_j = max(float(np.median(np.abs(zjv - med_j))) * 1.4826, 0.5 * float(np.std(zjv)), 1e-4)
    return np.where(valid, (zj - med_j) / mad_j, -999.0).astype(np.float32)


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

    def ingest_window(
        self,
        window_spans: Sequence[Span],
        compiled_blocks: Sequence[CompiledSB],
        noop_span_ids: Sequence[str] = (),
        *,
        compile_profile: str = "companion",
        max_cumulative_spans: int | None = None,
    ) -> list[str]:
        for sp in window_spans:
            if sp.span_id not in self.span_by_id:
                self.spans.append(sp)
                self.span_by_id[sp.span_id] = sp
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
                merged_spans = sorted(set(existing.spans) | set(cb.spans), key=self._span_key)
                # Cumulative atomic rollover guard: if in-place extend would exceed `max_cumulative_spans` (e.g. 16),
                # automatically fork the new increment into a fresh block `N_new` chained via `after = [existing.global_id]`.
                if (
                    max_cumulative_spans is not None
                    and len(merged_spans) > max_cumulative_spans
                    and not cb.forgets
                ):
                    delta_spans = sorted(
                        set(cb.spans) - set(existing.spans), key=self._span_key
                    ) or list(cb.spans)
                    gid = f"N{len(self.blocks) + 1}"
                    local_to_global[cb.id] = gid
                    first_sp = self.span_by_id.get(delta_spans[0]) if delta_spans else None
                    ts = first_sp.timestamp if first_sp else existing.timestamp
                    g_after = [existing.global_id] + [
                        x
                        for r in cb.after
                        if (x := resolve_ref(r)) is not None
                        and x != existing.global_id
                        and x != gid
                    ]
                    g_updates = [
                        x for r in cb.updates if (x := resolve_ref(r)) is not None and x != gid
                    ]
                    g_contra = [
                        x for r in cb_contra if (x := resolve_ref(r)) is not None and x != gid
                    ]
                    sb_fork = StoredSB(
                        global_id=gid,
                        session_id=existing.session_id,
                        spans=delta_spans,
                        text=cb.text,
                        timestamp=ts,
                        standing=cb.standing or existing.standing,
                        facets=list(dict.fromkeys(list(existing.facets) + list(cb.facets)))[:2],
                        lifecycle="active",
                        after=g_after,
                        updates=g_updates,
                        forgets=[],
                        occurred_at_hint=cb_occ or existing.occurred_at_hint,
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
                    continue

                existing.spans = merged_spans
                existing.text = cb.text
                if cb_occ:
                    existing.occurred_at_hint = cb_occ
                if cb.standing:
                    existing.standing = True
                for fc in cb.facets:
                    if fc not in existing.facets:
                        existing.facets.append(fc)
                for r in cb.after:
                    gr = resolve_ref(r)
                    if gr and gr != existing.global_id and gr not in existing.after:
                        existing.after.append(gr)
                        if existing.global_id not in self.block_by_id[gr].continued_by:
                            self.block_by_id[gr].continued_by.append(existing.global_id)
                for r in cb.updates:
                    gr = resolve_ref(r)
                    if gr and gr != existing.global_id and gr not in existing.updates:
                        existing.updates.append(gr)
                        if existing.global_id not in self.block_by_id[gr].updated_by:
                            self.block_by_id[gr].updated_by.append(existing.global_id)
                for r in cb_contra:
                    gr = resolve_ref(r)
                    if gr and gr != existing.global_id:
                        self.wire_contradiction(existing.global_id, gr)
                if cb.forgets:
                    for r in cb.forgets:
                        if r.strip().upper() == "SELF":
                            existing.lifecycle = "archived"
                        else:
                            gr = resolve_ref(r)
                            if gr:
                                if gr not in existing.forgets:
                                    existing.forgets.append(gr)
                                self.block_by_id[gr].lifecycle = "archived"
                    existing.lifecycle = "archived"
                local_to_global[cb.id] = existing.global_id
                touched_ids.append(existing.global_id)
                continue

            gid = f"N{len(self.blocks) + 1}"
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
        paired_turn_spans = {
            sp.span_id
            for sp in self.spans
            if (
                (sp.session_id, sp.msg_idx) in archived_sess_msgs
                or (
                    sp.role == "assistant" and (sp.session_id, sp.msg_idx - 1) in archived_sess_msgs
                )
                or (sp.role == "user" and (sp.session_id, sp.msg_idx + 1) in archived_sess_msgs)
            )
            and sp.span_id not in active_bound
        }
        self.sealed_span_ids = (archived_bound | paired_turn_spans) - active_bound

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
        self.span_lens = np.array([len(t) for t in self.span_texts], dtype=np.int32)
        self.active_sb_mask = np.array(
            [1.0 if b.lifecycle == "active" else 0.0 for b in store.blocks], dtype=np.float32
        )
        active_bound_sids = {
            sid for b in store.blocks if b.lifecycle == "active" for sid in b.spans
        }
        noop_sids = getattr(store, "noop_span_ids", set())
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
        - Falls back cleanly to `_full_build()` if `sealed_span_ids` changed (e.g. a `forgets` tombstone fired) or store shrank.
        """
        store = self.store
        old_n_sp = getattr(self, "_synced_span_count", 0)
        old_n_sb = getattr(self, "_synced_sb_count", 0)
        if (
            len(store.spans) < old_n_sp
            or len(store.blocks) < old_n_sb
            or store.sealed_span_ids != getattr(self, "_synced_sealed_ids", set())
        ):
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

        if delta_sp > 0 or to_encode_sb_texts:
            self._recompute_isotropic_projections()
        self._refresh_masks_and_bindings(rebuild_surface3=False)
        return {
            "mode": "incremental",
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

        bi_toks = [{t for t in tokenize_mixed(lbl) if len(t) >= 2} for lbl in labels]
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

        q_toks = {t for t in tokenize_mixed(core_q) if len(t) >= 2}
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

            g_toks = {t for t in tokenize_mixed(g["desc"]) if len(t) >= 2}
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
        s3_struct_min_seeds: int | None = 3,
        stage_d_siblings: dict[int, set[int]] | None = None,
        stage_d_z: float | None = 2.3,
        active_sb_mask: np.ndarray | None = None,
        visible_span_mask: np.ndarray | None = None,
        sb_full_visible_mask: np.ndarray | None = None,
        stretch_index: Any | None = None,
        as_of: str | None = None,
        as_of_epoch: float | None = None,
        layered_readout: bool = False,
        layered_span_z: float = 3.2,
        enable_stretch_links: bool = False,
        sparse_matter_max_seeds: int = 3,
        slot_z_sig: float = 3.2,
        max_slot_seeds: int = 3,
        stretch_link_min_conf: float = 0.80,
        max_bridge_sbs: int = 4,
        max_analogy_sbs: int = 3,
        analogy_dst_z_trigger: float = 0.8,
    ) -> dict[str, Any]:
        """
        v4.1.1 + exp/v43 Pure-Mechanism Unbounded Bidirectional TrueSpan Readout (0 query-time LLM calls):
        - Preserves bit-exact v4.1.1 behavior when `layered_readout=False` and `enable_stretch_links=False`.
        - When `layered_readout=True` (Gen-1 `11-08` layered readout): focal SBs (`base_set`,
          `updated_by` terminals, `contradicts` pairs, `Surface-3` hits, `Open Tail`, and
          `stretch_links` hits) expand 1:1 bound spans; non-focal DAG/Stage-D context steps
          render via closed visible Stretch summaries + single-line `SB.text`, locally expanding
          only high-salience sub-spans (`z_sp >= layered_span_z`) or ancestor deref hits.
        - When `enable_stretch_links=True` and `stretch_index` is supplied: traverses `as_of`-gated
          `CROSS_SESSION_BRIDGE` from `core_seed_sbs` and 1-hop `SURFACE2_ANALOGY` on sparse
          `V_matter` cold-start (`matter_seed_count <= sparse_matter_max_seeds`) or cross-experience
          comparison queries.
        """
        core_q, _ = dewrap_query(raw_query)
        eff_sb_mask = self.active_sb_mask if active_sb_mask is None else active_sb_mask
        eff_sp_mask = (
            self.unsealed_span_mask
            if visible_span_mask is None
            else (self.unsealed_span_mask * visible_span_mask)
        )
        full_sb_vis = (
            eff_sb_mask if sb_full_visible_mask is None else (eff_sb_mask * sb_full_visible_mask)
        )

        if len(self.store.blocks) == 0 or float(np.sum(eff_sb_mask)) <= 0:
            return {
                "sb_indices": [],
                "visible_note_sb_indices": [],
                "span_indices": [],
                "raw_fallback_span_indices": [],
                "conflict_pairs": [],
                "conflict_notes": {},
                "z_scores": np.zeros(0, dtype=np.float32),
                "span_affinities": np.zeros(0, dtype=np.float32),
                "focal_sb_indices": [],
                "context_only_sb_indices": [],
                "matter_seed_count": 0,
                "visible_stretches": [],
                "stretch_link_hits": [],
            }

        eff_as_of_ep = as_of_epoch
        if eff_as_of_ep is None and as_of:
            from .bitemporal_a4r import parse_iso_utc

            dt_a = parse_iso_utc(as_of)
            if dt_a is not None:
                eff_as_of_ep = dt_a.timestamp()

        q_raw = self.encode_fn([core_q])[0]
        if q_raw.shape[0] == self.corpus_mean_vec.shape[1]:
            q_c = q_raw - self.corpus_mean_vec[0]
            q_iso = (q_c / (float(np.linalg.norm(q_c)) + 1e-12)).astype(np.float32)
        else:
            q_iso = q_raw

        c_sp = (self.v_spans_iso @ q_iso).astype(np.float32)
        b_sp = self.sat_bm_spans.raw_score(core_q)
        z_sp = compute_whitened_null_z(c_sp, b_sp, eff_sp_mask)

        c_sb = (self.v_sbs_iso @ q_iso).astype(np.float32)
        b_sb = self.sat_bm_sbs.raw_score(core_q)
        z_sb_direct = compute_whitened_null_z(c_sb, b_sb, eff_sb_mask)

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
        z_raw = 0.50 * z_sb_direct + 0.50 * z_sb_bound
        active_vals = z_raw[eff_sb_mask > 0]
        med = float(np.median(active_vals))
        mad = max(
            float(np.median(np.abs(active_vals - med))) * 1.4826,
            0.5 * float(np.std(active_vals)),
            1e-4,
        )
        z_scores = np.where(eff_sb_mask > 0, (z_raw - med) / mad, -999.0).astype(np.float32)

        base_set: set[int] = {int(i) for i, zv in enumerate(z_scores) if float(zv) >= z_sig}
        if z_span_or is not None:
            for bi in range(len(self.store.blocks)):
                if eff_sb_mask[bi] > 0 and float(z_sb_bound[bi]) >= z_span_or:
                    base_set.add(bi)
        if z_dir_or is not None:
            for bi in range(len(self.store.blocks)):
                if eff_sb_mask[bi] > 0 and float(z_sb_direct[bi]) >= z_dir_or:
                    base_set.add(bi)
        matter_seed_count = len(base_set)
        if not base_set:
            base_set = {int(np.argmax(z_scores))}
        base_sbs = sorted(base_set)

        id_to_bi = {b.global_id: idx for idx, b in enumerate(self.store.blocks)}
        admitted_sbs = set(base_sbs)
        s3_admitted_bis: set[int] = set()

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
            q_toks = {t for t in tokenize_mixed(core_q) if len(t) >= 2}
            for g in self.surface3_groups:
                act_members = [bi for bi in g["member_bis"] if eff_sb_mask[bi] > 0]
                if len(act_members) < 3:
                    continue
                m_z = sorted([float(z_scores[bi]) for bi in act_members], reverse=True)
                if len(m_z) >= 2 and (m_z[0] - m_z[1]) >= 1.25:
                    continue
                cand_labels = g.get("all_labels") or [g["label"]]
                best_lbl_ov = max(
                    len(q_toks & {t for t in tokenize_mixed(lbl) if len(t) >= 2})
                    / max(len({t for t in tokenize_mixed(lbl) if len(t) >= 2}), 1)
                    for lbl in cand_labels
                )
                sig_members = sum(1 for zv in m_z if zv >= 2.0)
                struct_seeds = (
                    sum(1 for bi in act_members if bi in base_set and float(z_scores[bi]) >= 3.0)
                    if (s3_struct_min_seeds is not None and len(act_members) <= 28)
                    else 0
                )
                if (best_lbl_ov >= 0.50 and sig_members >= 2) or (
                    s3_struct_min_seeds is not None and struct_seeds >= s3_struct_min_seeds
                ):
                    admitted_sbs.update(act_members)
                    s3_admitted_bis.update(act_members)

        core_seed_sbs = set(base_set)
        updated_by_terminals: set[int] = set()
        q_seed = list(core_seed_sbs)
        while q_seed:
            cur_bi = q_seed.pop()
            for ub_id in self.store.blocks[cur_bi].updated_by:
                ubi = id_to_bi.get(ub_id)
                if ubi is not None and eff_sb_mask[ubi] > 0 and ubi not in core_seed_sbs:
                    core_seed_sbs.add(ubi)
                    q_seed.append(ubi)
        admitted_sbs.update(core_seed_sbs)

        dag_expanded_sbs: set[int] = set()
        hop1_added: set[int] = set()
        for bi in list(core_seed_sbs):
            blk_b = self.store.blocks[bi]
            for ref_id in blk_b.updates + blk_b.after + blk_b.continued_by:
                rbi = id_to_bi.get(ref_id)
                if rbi is not None and eff_sb_mask[rbi] > 0 and float(z_scores[rbi]) >= 1.6:
                    if rbi not in admitted_sbs:
                        hop1_added.add(rbi)
                    dag_expanded_sbs.add(rbi)
                    admitted_sbs.add(rbi)
        if dag_hop2_z is not None:
            for bi in list(hop1_added):
                blk_h1 = self.store.blocks[bi]
                for ref_id in blk_h1.updates + blk_h1.after + blk_h1.continued_by:
                    rbi = id_to_bi.get(ref_id)
                    if (
                        rbi is not None
                        and eff_sb_mask[rbi] > 0
                        and float(z_scores[rbi]) >= dag_hop2_z
                    ):
                        dag_expanded_sbs.add(rbi)
                        admitted_sbs.add(rbi)

        if stage_d_siblings is not None and stage_d_z is not None:
            for bi in list(core_seed_sbs):
                for sbi in stage_d_siblings.get(bi, ()):
                    if (
                        eff_sb_mask[sbi] > 0
                        and full_sb_vis[sbi] > 0
                        and float(z_scores[sbi]) >= stage_d_z
                    ):
                        dag_expanded_sbs.add(sbi)
                        admitted_sbs.add(sbi)

        # Phase 3 (v4.3.1): Strict 1-hop non-cascading `stretch_links` traversal from `active_source_sbs`
        link_woken_bis: set[int] = set()
        stretch_link_hits: list[dict[str, Any]] = []
        seen_hit_links: set[str] = set()

        if enable_stretch_links and stretch_index is not None:
            from .stretch import has_cross_experience_intent

            def _active_terminal_member_bis(target_sid: str) -> list[int]:
                out_bis: list[int] = []
                for mbi in stretch_index.stretch_member_bis.get(target_sid, ()):
                    if eff_sb_mask[mbi] <= 0 or full_sb_vis[mbi] <= 0:
                        continue
                    blk_m = self.store.blocks[mbi]
                    if blk_m.lifecycle != "active" or blk_m.forgets:
                        continue
                    has_active_upd = any(
                        (uid in id_to_bi and eff_sb_mask[id_to_bi[uid]] > 0)
                        for uid in blk_m.updated_by
                    )
                    if not has_active_upd:
                        out_bis.append(mbi)
                return out_bis

            def _select_bridge_bis(term_bis: list[int]) -> list[int]:
                if len(term_bis) <= max_bridge_sbs:
                    return list(term_bis)
                top = sorted(term_bis, key=lambda mbi: (-float(z_scores[mbi]), mbi))[:max_bridge_sbs]
                return sorted(top)

            def _select_analogy_core_bis(term_bis: list[int]) -> list[int]:
                if len(term_bis) <= max_analogy_sbs:
                    return list(term_bis)
                # R -> O turning-point core: final resolution (O), penultimate rupture pivot (R),
                # plus highest query-scoring earlier member (chronologically ordered, <= max_analogy_sbs).
                picked: list[int] = []
                for cand in (term_bis[-1], term_bis[-2]):
                    if cand not in picked:
                        picked.append(cand)
                remaining = [mbi for mbi in term_bis if mbi not in picked]
                if remaining and len(picked) < max_analogy_sbs:
                    best_rem = max(remaining, key=lambda mbi: (float(z_scores[mbi]), mbi))
                    picked.append(best_rem)
                return sorted(picked[:max_analogy_sbs])

            def _admit_selected_bis(sel_bis: list[int]) -> list[int]:
                added_loc: list[int] = []
                for mbi in sel_bis:
                    if mbi not in admitted_sbs:
                        link_woken_bis.add(mbi)
                    admitted_sbs.add(mbi)
                    added_loc.append(mbi)
                return added_loc

            active_source_sbs = core_seed_sbs | dag_expanded_sbs
            active_source_sids = {
                stretch_index.bi_to_stretch_id[bi]
                for bi in active_source_sbs
                if bi in stretch_index.bi_to_stretch_id
            }

            # Path 1: `CROSS_SESSION_BRIDGE` (`conf >= stretch_link_min_conf`, strict 1-hop from `active_source_sbs`)
            for src_sid in sorted(active_source_sids):
                for dst_sid, li in stretch_index.bridge_adj.get(src_sid, ()):
                    lk = stretch_index.links[li]
                    if lk.confidence < stretch_link_min_conf or lk.link_id in seen_hit_links:
                        continue
                    if not stretch_index.is_link_visible(
                        li, as_of_ep=eff_as_of_ep, sb_full_vis=full_sb_vis
                    ):
                        continue
                    dst_terms = _active_terminal_member_bis(dst_sid)
                    sel_bis = _select_bridge_bis(dst_terms)
                    woken = _admit_selected_bis(sel_bis)
                    if woken:
                        seen_hit_links.add(lk.link_id)
                        stretch_link_hits.append(
                            {
                                "link_id": lk.link_id,
                                "link_kind": lk.link_kind,
                                "src_stretch_id": src_sid,
                                "dst_stretch_id": dst_sid,
                                "confidence": lk.confidence,
                                "rationale": lk.rationale,
                                "mapping_note": (
                                    f"[Verified Cross-Session Bridge: {src_sid} <-> {dst_sid}] "
                                    f"{lk.rationale}"
                                ),
                                "woken_sb_ids": [self.store.blocks[mbi].global_id for mbi in woken],
                            }
                        )

            # Path 2: `SURFACE2_ANALOGY` (`conf >= stretch_link_min_conf`, strict 1-hop)
            is_cross_intent = has_cross_experience_intent(core_q)
            active_source_sessions = {
                self.store.blocks[bi].session_id
                for bi in active_source_sbs
                if self.store.blocks[bi].session_id
            }
            multi_session_sources = len(active_source_sessions) >= 2
            is_sparse_matter = matter_seed_count <= sparse_matter_max_seeds

            for src_sid in sorted(active_source_sids):
                for dst_sid, li in stretch_index.analogy_adj.get(src_sid, ()):
                    lk = stretch_index.links[li]
                    if lk.confidence < stretch_link_min_conf or lk.link_id in seen_hit_links:
                        continue
                    if not stretch_index.is_link_visible(
                        li, as_of_ep=eff_as_of_ep, sb_full_vis=full_sb_vis
                    ):
                        continue
                    dst_terms = _active_terminal_member_bis(dst_sid)
                    if not dst_terms:
                        continue
                    max_dst_z = max(float(z_scores[mbi]) for mbi in dst_terms)
                    if not (
                        is_cross_intent
                        or multi_session_sources
                        or max_dst_z >= analogy_dst_z_trigger
                    ):
                        continue
                    sel_bis = _select_analogy_core_bis(dst_terms)
                    woken = _admit_selected_bis(sel_bis)
                    if woken:
                        seen_hit_links.add(lk.link_id)
                        stretch_link_hits.append(
                            {
                                "link_id": lk.link_id,
                                "link_kind": lk.link_kind,
                                "src_stretch_id": src_sid,
                                "dst_stretch_id": dst_sid,
                                "confidence": lk.confidence,
                                "rationale": lk.rationale,
                                "mapping_note": (
                                    f"[Verified Cross-Domain Isomorphism: {src_sid} <-> {dst_sid}] "
                                    f"{lk.rationale}"
                                ),
                                "woken_sb_ids": [self.store.blocks[mbi].global_id for mbi in woken],
                            }
                        )

            # Sparse V_matter cold-start fallback: when query has cross-experience intent & <=3 matter seeds
            if is_sparse_matter and is_cross_intent:
                slot_scores = stretch_index.score_query_slots(
                    core_q, q_raw, as_of_ep=eff_as_of_ep, sb_full_vis=full_sb_vis
                )
                slot_seed_sids: list[str] = []
                for sid_c, z_f, z_r, z_o in slot_scores:
                    if len(slot_seed_sids) >= max_slot_seeds:
                        break
                    if (z_f >= slot_z_sig and z_r >= 1.5 and z_o >= 1.5) or (
                        z_f >= slot_z_sig + 0.8
                    ):
                        slot_seed_sids.append(sid_c)
                for seed_sid in slot_seed_sids:
                    if not stretch_index.is_stretch_summary_visible(
                        seed_sid, as_of_ep=eff_as_of_ep, sb_full_vis=full_sb_vis
                    ):
                        continue
                    _admit_selected_bis(_select_analogy_core_bis(_active_terminal_member_bis(seed_sid)))
                    for dst_sid, li in stretch_index.analogy_adj.get(seed_sid, ()):
                        lk = stretch_index.links[li]
                        if lk.confidence < stretch_link_min_conf or lk.link_id in seen_hit_links:
                            continue
                        if not stretch_index.is_link_visible(
                            li, as_of_ep=eff_as_of_ep, sb_full_vis=full_sb_vis
                        ):
                            continue
                        dst_terms = _active_terminal_member_bis(dst_sid)
                        sel_bis = _select_analogy_core_bis(dst_terms)
                        woken = _admit_selected_bis(sel_bis)
                        if woken:
                            seen_hit_links.add(lk.link_id)
                            stretch_link_hits.append(
                                {
                                    "link_id": lk.link_id,
                                    "link_kind": lk.link_kind,
                                    "src_stretch_id": seed_sid,
                                    "dst_stretch_id": dst_sid,
                                    "confidence": lk.confidence,
                                    "rationale": lk.rationale,
                                    "mapping_note": (
                                        f"[Verified Cross-Domain Isomorphism: {seed_sid} <-> {dst_sid}] "
                                        f"{lk.rationale}"
                                    ),
                                    "woken_sb_ids": [
                                        self.store.blocks[mbi].global_id for mbi in woken
                                    ],
                                }
                            )

        # Dual-alive `contradicts` / `contradicted_by` symmetric conflict peer closure
        # (Anti-snowball iron law: `link_woken_bis` NEVER triggers further graph expansion.)
        conflict_pulled_bis: set[int] = set()
        conflict_pairs_set: set[tuple[str, str]] = set()
        conflict_notes: dict[int, list[str]] = {}
        for bi in list(admitted_sbs - link_woken_bis):
            blk_c = self.store.blocks[bi]
            for peer_id in blk_c.contradicts + blk_c.contradicted_by:
                pbi = id_to_bi.get(peer_id)
                if pbi is not None and eff_sb_mask[pbi] > 0 and full_sb_vis[pbi] > 0:
                    admitted_sbs.add(pbi)
                    conflict_pulled_bis.add(pbi)
                    conflict_pulled_bis.add(bi)
                    pair = tuple(
                        sorted((blk_c.global_id, peer_id), key=lambda gid: id_to_bi.get(gid, 0))
                    )
                    conflict_pairs_set.add((pair[0], pair[1]))

        queue_f = list(admitted_sbs - link_woken_bis)
        while queue_f:
            cur_bi = queue_f.pop()
            for ub_id in self.store.blocks[cur_bi].updated_by:
                ubi = id_to_bi.get(ub_id)
                if ubi is not None and eff_sb_mask[ubi] > 0:
                    if ubi not in admitted_sbs:
                        admitted_sbs.add(ubi)
                        queue_f.append(ubi)
                    # Record terminal `updated_by` targets as focal SBs
                    if not any(
                        (nid in id_to_bi and eff_sb_mask[id_to_bi[nid]] > 0)
                        for nid in self.store.blocks[ubi].updated_by
                    ):
                        updated_by_terminals.add(ubi)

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

        # Identify Open-Tail / as_of-unclosed SBs (their stretch summary must remain hidden!)
        open_tail_bis: set[int] = set()
        if stretch_index is not None:
            for bi in ordered_sbs:
                sid = stretch_index.bi_to_stretch_id.get(bi)
                if sid is None or not stretch_index.is_stretch_summary_visible(
                    sid, as_of_ep=eff_as_of_ep, sb_full_vis=full_sb_vis
                ):
                    open_tail_bis.add(bi)

        focal_sbs: set[int] = (
            set(base_set)
            | updated_by_terminals
            | conflict_pulled_bis
            | s3_admitted_bis
            | link_woken_bis
            | (open_tail_bis if layered_readout else set())
        )
        context_only_sbs = [bi for bi in ordered_sbs if bi not in focal_sbs]

        deref_spans: set[int] = set()
        for bi in ordered_sbs:
            blk = self.store.blocks[bi]
            has_active_updater = any(
                (uid in id_to_bi and eff_sb_mask[id_to_bi[uid]] > 0) for uid in blk.updated_by
            )
            sup_ok = (
                (bi in base_set)
                or (bi in conflict_pulled_bis)
                or (sup_deref_z is not None and float(z_scores[bi]) >= sup_deref_z)
            )
            if not layered_readout or bi in focal_sbs:
                if (not has_active_updater) or sup_ok:
                    for si in self.bound_sidxs_per_sb[bi]:
                        if eff_sp_mask[si] > 0:
                            deref_spans.add(si)
            else:
                # Gen-1 `11-08` layered readout: non-focal DAG/Stage-D context step only expands
                # specific bound sub-spans with high direct `z_sp` OR historical ancestor deref hits.
                vis_b_spans = [si for si in self.bound_sidxs_per_sb[bi] if eff_sp_mask[si] > 0]
                if not vis_b_spans:
                    continue
                if has_active_updater and sup_ok:
                    hi_anc = [si for si in vis_b_spans if float(z_sp[si]) >= 1.8]
                    if hi_anc:
                        deref_spans.update(hi_anc)
                    else:
                        deref_spans.add(max(vis_b_spans, key=lambda si: float(z_sp[si])))
                elif not has_active_updater:
                    for si in vis_b_spans:
                        if float(z_sp[si]) >= layered_span_z:
                            deref_spans.add(si)

        raw_fallback_spans: list[int] = []
        if self.raw_fallback and raw_fallback_z is not None:
            all_active_bound = {
                si
                for bi, sidxs in enumerate(self.bound_sidxs_per_sb)
                if eff_sb_mask[bi] > 0
                for si in sidxs
            }
            for si in range(len(self.store.spans)):
                if (
                    si not in deref_spans
                    and si not in all_active_bound
                    and eff_sp_mask[si] > 0
                    and float(z_sp[si]) >= raw_fallback_z
                ):
                    deref_spans.add(si)
                    raw_fallback_spans.append(si)

        visible_note_bis = [bi for bi in ordered_sbs if full_sb_vis[bi] > 0]

        # Collect visible closed multi-SB stretches containing admitted SBs (Gen-1 `11-08` rule:
        # stretch summaries ONLY for stretches of admitted SBs, omitting singletons & future stretches)
        visible_stretches: list[dict[str, Any]] = []
        if stretch_index is not None:
            seen_sids: set[str] = set()
            for bi in visible_note_bis:
                sid = stretch_index.bi_to_stretch_id.get(bi)
                if not sid or sid in seen_sids:
                    continue
                if not stretch_index.is_stretch_summary_visible(
                    sid, as_of_ep=eff_as_of_ep, sb_full_vis=full_sb_vis
                ):
                    continue
                st = stretch_index.stretch_by_id[sid]
                if len(st.member_sb_ids) < 2 or not st.stretch_summary.strip():
                    continue
                seen_sids.add(sid)
                visible_stretches.append(
                    {
                        "stretch_id": st.stretch_id,
                        "head_sb_id": st.head_sb_id,
                        "tail_sb_id": st.tail_sb_id,
                        "member_sb_ids": list(st.member_sb_ids),
                        "occurred_start": st.occurred_start,
                        "occurred_end": st.occurred_end,
                        "known_at": st.known_at,
                        "stretch_summary": st.stretch_summary,
                        "arc_type": st.arc_type,
                    }
                )

        return {
            "sb_indices": ordered_sbs,
            "visible_note_sb_indices": visible_note_bis,
            "span_indices": sorted(deref_spans),
            "raw_fallback_span_indices": sorted(raw_fallback_spans),
            "conflict_pairs": sorted(conflict_pairs_set),
            "conflict_notes": conflict_notes,
            "z_scores": z_scores,
            "span_affinities": z_sp,
            "focal_sb_indices": sorted(focal_sbs & admitted_set_final),
            "context_only_sb_indices": context_only_sbs,
            "matter_seed_count": matter_seed_count,
            "visible_stretches": visible_stretches,
            "stretch_link_hits": stretch_link_hits,
        }
