"""Rolling TrueSpan store & v4.1 pure-mechanism whitened null-Z Star-Union readout engine."""

from __future__ import annotations

import ast
import math
import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from mr_mem_aml.truespan.contract import (
    _COMMON_FORBIDDEN,
    _RD_EXTRA_FORBIDDEN,
    CompiledSB,
    resolve_compile_profile,
)
from mr_mem_aml.truespan.segmenter import Span

_COMPOUND_TOK_RE = re.compile(r"[a-z0-9]+(?:[._/-][a-z0-9]+)*|[\u4e00-\u9fff]+", re.IGNORECASE)


def tokenize_mixed(text: str) -> list[str]:
    """Tokenize prose, code identifiers (lines.sqlite -> full + parts), and CJK 1/2-grams."""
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
    """True when an assistant span carries code or measurements stripped from SB.text."""
    if sp.kind == "code":
        return True
    pats = _COMMON_FORBIDDEN + (_RD_EXTRA_FORBIDDEN if domain == "rd" else [])
    return any(p.search(sp.full_text) for p, _ in pats)


class SimpleBM25:
    """Zero-dependency Okapi BM25 over prose, technical identifiers, and CJK tokens."""

    def __init__(self, docs: Sequence[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.n = len(docs)
        self.doc_tfs: list[Counter[str]] = []
        self.doc_lens: list[int] = []
        df: Counter[str] = Counter()
        for d in docs:
            toks = tokenize_mixed(d)
            tf = Counter(toks)
            self.doc_tfs.append(tf)
            self.doc_lens.append(len(toks))
            for w in tf:
                df[w] += 1
        self.avgdl = sum(self.doc_lens) / max(self.n, 1)
        self.idf = {
            w: math.log(1.0 + (self.n - freq + 0.5) / (freq + 0.5)) for w, freq in df.items()
        }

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
    """Specificity-filtered Okapi BM25 (df <= max_df_ratio * N when N >= 50).

    Exposes uncompressed linear raw_score(query) for whitened two-channel Stouffer null Z-score
    standardization as well as saturated score(query).
    """

    def __init__(
        self,
        docs: Sequence[str],
        k1: float = 1.5,
        b: float = 0.75,
        k_sat: float = 7.0,
        max_df_ratio: float = 0.08,
    ) -> None:
        self.k1 = k1
        self.b = b
        self.k_sat = k_sat
        self.n = len(docs)
        self.doc_tfs: list[Counter[str]] = []
        self.doc_lens: list[int] = []
        df: Counter[str] = Counter()
        for d in docs:
            toks = [t for t in tokenize_mixed(d) if len(t) >= 2]
            tf = Counter(toks)
            self.doc_tfs.append(tf)
            self.doc_lens.append(len(toks))
            for w in tf:
                df[w] += 1
        self.avgdl = sum(self.doc_lens) / max(self.n, 1)
        max_df = max(3, int(max_df_ratio * self.n)) if self.n >= 50 else self.n + 1
        self.idf = {
            w: math.log(1.0 + (self.n - freq + 0.5) / (freq + 0.5))
            for w, freq in df.items()
            if freq <= max_df
        }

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
    """Stouffer's whitened two-channel corpus-null Z-score.

    - Standardizes continuous centered cosine c_iso (NO ReLU) via Median / (1.4826 * MAD).
    - Standardizes zero-inflated linear Okapi BM25 b_raw via Mean / max(SD, b_floor).
    - Whitens cross-channel empirical correlation rho = max(0, corrcoef) so the joint null
      retains unit scale N(0, 1).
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
    """Strip outer dict/JSON wrappers and separate multiple-choice Options blocks."""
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


class TrueSpanStore:
    """Causal multi-window TrueSpan store with forgets tombstoning, NOOP masking & facets."""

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

    def ingest_window(
        self,
        window_spans: Sequence[Span],
        compiled_blocks: Sequence[CompiledSB],
        noop_span_ids: Sequence[str] = (),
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
            if cb.op == "extend" and cb.id in self.block_by_id:
                existing = self.block_by_id[cb.id]
                merged_spans = sorted(set(existing.spans) | set(cb.spans), key=self._span_key)
                existing.spans = merged_spans
                existing.text = cb.text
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

            g_after = [x for r in cb.after if (x := resolve_ref(r)) is not None]
            g_updates = [x for r in cb.updates if (x := resolve_ref(r)) is not None]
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
        archived_msgs = {
            (self.span_by_id[sid].session_id, self.span_by_id[sid].msg_idx)
            for sid in archived_bound
            if sid in self.span_by_id
        }
        paired_turn_spans = {
            sp.span_id
            for sp in self.spans
            if (
                (sp.session_id, sp.msg_idx) in archived_msgs
                or (sp.role == "assistant" and (sp.session_id, sp.msg_idx - 1) in archived_msgs)
                or (sp.role == "user" and (sp.session_id, sp.msg_idx + 1) in archived_msgs)
            )
            and sp.span_id not in active_bound
        }
        self.sealed_span_ids = (archived_bound | paired_turn_spans) - active_bound

    def active_steps_for_prompt(self, max_steps: int = 75) -> list[str]:
        candidates = [b for b in self.blocks if b.lifecycle == "active"][-max_steps:]
        out: list[str] = []
        for b in candidates:
            state = " [superseded]" if b.updated_by else (" [standing]" if b.standing else "")
            fc_str = f" [facets={','.join(b.facets)}]" if b.facets else ""
            ts = f" | {b.timestamp}" if b.timestamp else ""
            out.append(f"{b.global_id} [{b.session_id}{ts}]{state}{fc_str}: {b.text}")
        return out


class TrueSpanReadout:
    """Bidirectional Span <-> SB readout engine with v4.1 whitened Star-Union retrieval."""

    def __init__(
        self,
        store: TrueSpanStore,
        encode_fn: Callable[[list[str]], np.ndarray],
        *,
        domain: str | None = None,
        compile_profile: str | None = None,
        raw_fallback: bool | None = None,
        enable_process_nav: bool = False,
    ) -> None:
        self.store = store
        self.encode_fn = encode_fn
        self.compile_profile = resolve_compile_profile(compile_profile, domain=(domain or "chat"))
        self.domain = domain or ("rd" if self.compile_profile == "work" else "chat")
        self.raw_fallback = (
            (self.compile_profile == "work") if raw_fallback is None else bool(raw_fallback)
        )
        self.span_id_to_idx = {sp.span_id: i for i, sp in enumerate(store.spans)}
        self.span_texts = [
            (f"[{sp.timestamp}] " if sp.timestamp else "") + f"{sp.speaker}: {sp.full_text}"
            for sp in store.spans
        ]
        self.span_lens = np.array([len(t) for t in self.span_texts], dtype=np.int32)

        self.sb_texts = [
            (f"[{b.timestamp}] " if b.timestamp else "") + b.text for b in store.blocks
        ]
        self.sb_index_texts = [
            b.text + (f" [{' '.join(b.facets)}]" if b.facets else "") for b in store.blocks
        ]
        self.v_spans = (
            encode_fn(self.span_texts) if self.span_texts else np.zeros((0, 1), dtype=np.float32)
        )
        self.bm_spans = SimpleBM25(self.span_texts)
        self.v_sbs = (
            encode_fn(self.sb_index_texts)
            if self.sb_index_texts
            else np.zeros((0, 1), dtype=np.float32)
        )
        self.bm_sbs = SimpleBM25(self.sb_index_texts)
        self.sat_bm_spans = SaturatedBM25(self.span_texts, k_sat=7.5)
        self.sat_bm_sbs = SaturatedBM25(self.sb_index_texts, k_sat=6.0)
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

        self.surface3_groups: list[dict[str, Any]] = self._build_surface3_groups()
        self.sb_process_sigs: list[str] = []
        self.proc_mean_vec: np.ndarray | None = None
        self.v_sbs_proc_iso: np.ndarray | None = None
        self.sat_bm_proc: SaturatedBM25 | None = None
        self.surface2_proc_siblings: dict[int, set[int]] = {}
        if enable_process_nav:
            self.build_process_nav_index()

    def build_process_nav_index(
        self,
        *,
        b_blocks: Sequence[Any] = (),
        mature_lines: Sequence[Any] = (),
        max_matter_cos: float = 0.35,
        min_proc_cos: float = 0.72,
    ) -> None:
        """Offline / consolidate_sleep slow-path builder for V_process navigation & Surface-2."""
        from mr_mem_aml.truespan.dual_subspace import build_process_nav_index_artifacts

        sigs, p_mean, v_p_iso, s2_sibs = build_process_nav_index_artifacts(
            [b.text for b in self.store.blocks],
            [b.session_id for b in self.store.blocks],
            self.active_sb_mask,
            self.v_sbs_iso,
            self.encode_fn,
            block_ids=[b.global_id for b in self.store.blocks],
            b_blocks=b_blocks,
            mature_lines=mature_lines,
            max_matter_cos=max_matter_cos,
            min_proc_cos=min_proc_cos,
        )
        self.sb_process_sigs = sigs
        self.proc_mean_vec = p_mean
        self.v_sbs_proc_iso = v_p_iso
        self.sat_bm_proc = SaturatedBM25(sigs, k_sat=6.0)
        self.surface2_proc_siblings = s2_sibs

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
        z_proc_or: float | None = None,
        s2_proc_sib_z: float = 2.5,
        proc_nav_max_matter_seeds: int | None = 3,
    ) -> dict[str, Any]:
        """v4.1 Pure-Mechanism Unbounded Bidirectional Star-Union TrueSpan Readout.

        - Preserves the 0.50 * z_sb_direct + 0.50 * z_sb_bound global null distribution untouched
          (never replaces global z_scores with MaxPool).
        - Admits core_seed_sbs via undistorted bidirectional OR-gate:
          z_scores >= z_sig OR z_sb_bound >= z_span_or OR z_sb_direct >= z_dir_or.
        - Expands strictly from core_seed_sbs via non-cascading Star-Union across:
          (A) 2-hop decayed causal DAG (hop1 z >= 1.6, hop2 z >= dag_hop2_z),
          (B) as_of-gated Stage D trajectory siblings (z >= stage_d_z),
          (C) spike-guarded Surface-3 recurrence cohorts (<= 28 heads).
        - Performs forward updated_by folding, historical ancestor deref (z >= sup_deref_z),
          exact 1:1 SB -> SB.spans dereferencing, and zero-tombstone unbound raw fallback
          (z_sp >= raw_fallback_z) with ZERO Top-K caps, regex splitting, or ±1 turn expansion.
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
                "z_scores": np.zeros(0, dtype=np.float32),
                "span_affinities": np.zeros(0, dtype=np.float32),
            }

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

        # Undistorted Bidirectional OR-Gate Admission (preserves global z_scores null distribution)
        base_set: set[int] = {int(i) for i, zv in enumerate(z_scores) if float(zv) >= z_sig}
        if z_span_or is not None:
            for bi in range(len(self.store.blocks)):
                if eff_sb_mask[bi] > 0 and float(z_sb_bound[bi]) >= z_span_or:
                    base_set.add(bi)
        if z_dir_or is not None:
            for bi in range(len(self.store.blocks)):
                if eff_sb_mask[bi] > 0 and float(z_sb_direct[bi]) >= z_dir_or:
                    base_set.add(bi)

        # H-ProcessNav (Exp 3): V_process first-hop auxiliary navigation & Surface-2 sibling wakeup
        # process_sig is NEVER returned as fact text; woken SBs dereference their exact 1:1 SB.spans
        proc_nav_s2_added: set[int] = set()
        matter_seed_count = len(base_set)
        proc_gate_open = (
            proc_nav_max_matter_seeds is None or matter_seed_count <= proc_nav_max_matter_seeds
        )
        if (
            proc_gate_open
            and z_proc_or is not None
            and self.v_sbs_proc_iso is not None
            and self.proc_mean_vec is not None
            and self.sat_bm_proc is not None
            and len(self.v_sbs_proc_iso) == len(self.store.blocks)
        ):
            from mr_mem_aml.truespan.dual_subspace import delexicalize_to_process_skeleton

            q_proc_txt = delexicalize_to_process_skeleton(core_q)
            q_p_raw = self.encode_fn([q_proc_txt])[0]
            if q_p_raw.shape[0] == self.proc_mean_vec.shape[1]:
                q_pc = q_p_raw - self.proc_mean_vec[0]
                q_p_iso = (q_pc / (float(np.linalg.norm(q_pc)) + 1e-12)).astype(np.float32)
            else:
                q_p_iso = q_p_raw
            c_proc = (self.v_sbs_proc_iso @ q_p_iso).astype(np.float32)
            b_proc = self.sat_bm_proc.raw_score(q_proc_txt)
            z_sb_process = compute_whitened_null_z(c_proc, b_proc, eff_sb_mask)

            proc_seeds: list[int] = []
            for bi in range(len(self.store.blocks)):
                if (
                    eff_sb_mask[bi] > 0
                    and full_sb_vis[bi] > 0
                    and float(z_sb_process[bi]) >= z_proc_or
                ):
                    base_set.add(bi)
                    proc_seeds.append(bi)
            for bi in proc_seeds:
                for sbi in self.surface2_proc_siblings.get(bi, ()):
                    if (
                        eff_sb_mask[sbi] > 0
                        and full_sb_vis[sbi] > 0
                        and float(z_sb_process[sbi]) >= s2_proc_sib_z
                    ):
                        proc_nav_s2_added.add(sbi)

        if not base_set:
            base_set = {int(np.argmax(z_scores))}
        base_sbs = sorted(base_set)

        id_to_bi = {b.global_id: idx for idx, b in enumerate(self.store.blocks)}
        admitted_sbs = set(base_sbs) | proc_nav_s2_added

        # First-pass forward updated_by folding on base_set to construct core_seed_sbs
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

        # Non-Cascading Star-Union Branch C: Spike-Guarded Surface-3 Recurrence Cohort Closure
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

        # Non-Cascading Star-Union Branch A: 2-hop Decayed Causal DAG from core_seed_sbs ONLY
        hop1_added: set[int] = set()
        for bi in list(core_seed_sbs):
            blk_b = self.store.blocks[bi]
            for ref_id in blk_b.updates + blk_b.after + blk_b.continued_by:
                rbi = id_to_bi.get(ref_id)
                if rbi is not None and eff_sb_mask[rbi] > 0 and float(z_scores[rbi]) >= 1.6:
                    if rbi not in admitted_sbs:
                        hop1_added.add(rbi)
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
                        admitted_sbs.add(rbi)

        # Non-Cascading Star-Union Branch B: as_of-Gated Stage D Siblings from core_seed_sbs ONLY
        if stage_d_siblings is not None and stage_d_z is not None:
            for bi in list(core_seed_sbs):
                for sbi in stage_d_siblings.get(bi, ()):
                    if (
                        eff_sb_mask[sbi] > 0
                        and full_sb_vis[sbi] > 0
                        and float(z_scores[sbi]) >= stage_d_z
                    ):
                        admitted_sbs.add(sbi)

        # Final Forward updated_by State Folding Closure
        queue_f = list(admitted_sbs)
        while queue_f:
            cur_bi = queue_f.pop()
            for ub_id in self.store.blocks[cur_bi].updated_by:
                ubi = id_to_bi.get(ub_id)
                if ubi is not None and eff_sb_mask[ubi] > 0 and ubi not in admitted_sbs:
                    admitted_sbs.add(ubi)
                    queue_f.append(ubi)

        ordered_sbs = sorted(admitted_sbs)

        # Exact 1:1 SB -> SB.spans Dereferencing (ZERO Top-K, ZERO ±1 blind turn expansion)
        deref_spans: set[int] = set()
        for bi in ordered_sbs:
            blk = self.store.blocks[bi]
            has_active_updater = any(
                (uid in id_to_bi and eff_sb_mask[id_to_bi[uid]] > 0) for uid in blk.updated_by
            )
            sup_ok = (bi in base_set) or (
                sup_deref_z is not None and float(z_scores[bi]) >= sup_deref_z
            )
            if (not has_active_updater) or sup_ok:
                for si in self.bound_sidxs_per_sb[bi]:
                    if eff_sp_mask[si] > 0:
                        deref_spans.add(si)

        # Zero-Tombstone Unbound High-Significance Raw-Base Fallback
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

        return {
            "sb_indices": ordered_sbs,
            "visible_note_sb_indices": [bi for bi in ordered_sbs if full_sb_vis[bi] > 0],
            "span_indices": sorted(deref_spans),
            "raw_fallback_span_indices": sorted(raw_fallback_spans),
            "z_scores": z_scores,
            "span_affinities": z_sp,
        }
