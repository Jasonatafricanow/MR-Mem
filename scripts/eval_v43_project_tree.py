#!/usr/bin/env python3
"""Offline eval for v4.3 Surface-1 Emergent Project Trees & Label-Free Surface-3 Cohorts.

Runs strictly read-only against the sealed 1,061-block `Synthetic-Life-Quant v1.1.1` corpus and
60-question bidirectional benchmark (`H1..H5`, with focused `H4` 12-question enumeration audit):
1. Measures emergent `ProjectNode -> SubLineNodes -> SBs` tree count, max single-tree active SB
   share (hard anti-hairball gate `<= 20.0%`), non-exclusive shared subline mounts (`<= 2` trees),
   and ex-post domain purity against sealed `facets` (never read by the algorithms).
2. Runs total-facet-erasure blind ablation (`facets = []`) and hybrid overlay (`facets + unlabeled`)
   through unmodified `TrueSpanReadout.retrieve_pure_mechanism` (via `ro.surface3_groups = ...`),
   reporting `H4` recall recovery, 60-question `SpRec`, `MeanTok / MedTok` volume guardrails,
   tombstone/NOOP safety leaks, and `Reg41` zero-regression audit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
REPO_SRC = REPO_ROOT / "src"
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

from mr_mem_aml.truespan import (  # noqa: E402
    BitemporalA4RRuntime,
    BitemporalBlock,
    CompiledSB,
    Span,
    TrueSpanReadout,
    TrueSpanStore,
    close_orphan_assistant_evidence,
)
from mr_mem_aml.truespan.project_tree import (  # noqa: E402
    ProjectTreeConfig,
    ProjectTreeForest,
    Surface3DiscoveryConfig,
    Surface3DiscoveryResult,
    build_emergent_project_trees,
    discover_unlabeled_surface3_cohorts,
    merge_surface3_groups,
)

DEFAULT_HANDOVER_WS = Path(
    os.environ.get("MRMEM_V41_HANDOVER_DIR", r"C:\workspace\mrmem-eval\local\v41_handover")
)


def to_ep(ts: str | None) -> float:
    if not ts:
        return 0.0
    return datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()


def estimate_llm_tokens(text: str) -> int:
    if not text:
        return 0
    cjk = sum(1 for c in text if "\u2e80" <= c <= "\u9fff" or "\uf900" <= c <= "\uffef")
    ascii_alnum_runs = re.findall(r"[A-Za-z0-9_]+", text)
    ascii_toks = sum(max(1, (len(r) + 3) // 4) for r in ascii_alnum_runs)
    other_sym = len(text) - cjk - sum(len(r) for r in ascii_alnum_runs)
    ws = sum(1 for c in text if c.isspace())
    punct = max(0, other_sym - ws)
    return int(round(0.66 * cjk + ascii_toks + 0.55 * punct + 0.05 * ws))


class CachedBGEEncoder:
    """Read-only wrapper over frozen v4.1 BGE cache + isolated extra cache for new strings."""

    def __init__(
        self,
        base_cache: Path,
        extra_cache: Path,
        ro_extra_caches: tuple[Path, ...] = (),
    ) -> None:
        self.extra_cache = extra_cache
        self.fmap: dict[str, np.ndarray] = {}
        self._extra_dirty = False
        self._extra_map: dict[str, np.ndarray] = {}
        for fp in (base_cache, *ro_extra_caches):
            if fp.exists():
                npz = np.load(fp, allow_pickle=False)
                for k, v in zip(npz["keys"], npz["vecs"], strict=True):
                    self.fmap[str(k)] = v
        if extra_cache.exists():
            npz = np.load(extra_cache, allow_pickle=False)
            for k, v in zip(npz["keys"], npz["vecs"], strict=True):
                ks = str(k)
                self.fmap[ks] = v
                self._extra_map[ks] = v
        self._model = None

    def _get_model(self) -> Any:
        if self._model is None:
            from fastembed import TextEmbedding

            self._model = TextEmbedding(model_name="BAAI/bge-small-zh-v1.5", threads=4)
        return self._model

    def __call__(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 512), dtype=np.float32)
        need_chunks: dict[str, str] = {}
        long_plan: dict[str, list[str]] = {}
        for t in texts:
            fk = "F_" + hashlib.sha256(t.encode("utf-8")).hexdigest()[:18]
            if fk in self.fmap or fk in long_plan:
                continue
            if len(t) <= 500:
                need_chunks[fk] = t
                long_plan[fk] = [fk]
            else:
                cks: list[str] = []
                for off in range(0, len(t), 280):
                    ch = t[off : off + 420]
                    if not ch:
                        break
                    ck = "C_" + hashlib.sha256(ch.encode("utf-8")).hexdigest()[:18]
                    cks.append(ck)
                    if ck not in self.fmap and ck not in need_chunks:
                        need_chunks[ck] = ch
                    if off + 420 >= len(t):
                        break
                long_plan[fk] = cks

        if need_chunks:
            model = self._get_model()
            items = list(need_chunks.items())
            vecs = np.array(list(model.embed([t for _, t in items])), dtype=np.float32)
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            vecs = (vecs / np.maximum(norms, 1e-8)).astype(np.float32)
            chunk_map = {k: vecs[i] for i, (k, _) in enumerate(items)}
            for fk, cks in long_plan.items():
                if len(cks) == 1 and cks[0] == fk:
                    v = chunk_map[fk]
                else:
                    arr = np.stack([self.fmap.get(ck, chunk_map[ck]) for ck in cks], axis=0)
                    mv = np.mean(arr, axis=0)
                    v = (mv / max(float(np.linalg.norm(mv)), 1e-8)).astype(np.float32)
                self.fmap[fk] = v
                self._extra_map[fk] = v
            self._extra_dirty = True
            self.save_extra()

        out = np.zeros((len(texts), 512), dtype=np.float32)
        for i, t in enumerate(texts):
            fk = "F_" + hashlib.sha256(t.encode("utf-8")).hexdigest()[:18]
            out[i] = self.fmap[fk]
        return out

    def save_extra(self) -> None:
        if self._extra_dirty and self._extra_map:
            self.extra_cache.parent.mkdir(parents=True, exist_ok=True)
            keys = np.array(list(self._extra_map.keys()))
            vecs = np.stack([self._extra_map[k] for k in keys], axis=0).astype(np.float32)
            np.savez_compressed(self.extra_cache, keys=keys, vecs=vecs)
            self._extra_dirty = False


def build_sealed_v411_store(
    handover_ws: Path,
    *,
    wipe_facets: bool = False,
) -> tuple[TrueSpanStore, dict[str, dict[str, Any]], dict[str, str]]:
    """Reconstruct the sealed 1,061-block corpus (optionally erasing all facets)."""
    build_v40 = handover_ws / "slq_v1_1_v40_atomic_build"
    g2_dir = build_v40 / "gate2_adjudication"
    post_dir = build_v40 / "v41_coldstart_postcheck"

    plan = json.loads((build_v40 / "coldstart_shard_plan.json").read_text(encoding="utf-8"))
    spans_cat = json.loads((build_v40 / "spans_catalog.json").read_text(encoding="utf-8"))
    span_to_orig = json.loads((build_v40 / "span_to_orig_msg.json").read_text(encoding="utf-8"))
    span_meta = {sp["span_id"]: sp for sp in spans_cat}
    backfilled_facets = json.loads(
        (post_dir / "backfilled_446_facets.json").read_text(encoding="utf-8")
    )
    post_edges = json.loads(
        (post_dir / "post_edges_part1.json").read_text(encoding="utf-8")
    ) + json.loads((post_dir / "post_edges_part2.json").read_text(encoding="utf-8"))

    store = TrueSpanStore()
    for wm in plan["windows"]:
        wid = wm["window_id"]
        w_obj = json.loads((build_v40 / f"windows/{wid}.json").read_text(encoding="utf-8"))
        c40 = json.loads(
            (build_v40 / f"compiled_windows/{wid}_compiled.json").read_text(encoding="utf-8")
        )
        w_spans = [Span(**sp) for sp in w_obj["spans"]]
        sbs40 = [CompiledSB(**sb) for sb in c40["compiled_sbs"]]
        noop_sids = list(c40.get("noop_span_ids", []))
        closed_sbs = close_orphan_assistant_evidence(w_spans, sbs40, noop_sids, domain="rd")
        store.ingest_window(w_spans, closed_sbs, noop_span_ids=noop_sids)

    for gid, fcs in backfilled_facets.items():
        if gid in store.block_by_id and store.block_by_id[gid].lifecycle == "active":
            b = store.block_by_id[gid]
            for fc in fcs:
                if fc not in b.facets:
                    b.facets.append(fc)

    sb_occ_s: dict[str, float] = {}
    for b in store.blocks:
        ots = sorted(
            span_meta[sid]["occurred_at"]
            for sid in b.spans
            if sid in span_meta and span_meta[sid].get("occurred_at")
        )
        os_str = ots[0] if ots else (b.timestamp or "")
        sb_occ_s[b.global_id] = to_ep(os_str)

    for b in store.blocks:
        es = sb_occ_s[b.global_id]
        b.after = [aid for aid in b.after if aid in sb_occ_s and sb_occ_s[aid] <= es + 1e-6]
        b.updates = [uid for uid in b.updates if uid in sb_occ_s and sb_occ_s[uid] <= es + 1e-6]
        b.continued_by, b.updated_by = [], []

    cand_map = {
        p["pair_id"]: (p["earlier_id"], p["later_id"])
        for p in json.loads((g2_dir / "gate2_candidate_pairs.json").read_text(encoding="utf-8"))
    }
    g2_edges_raw: list[dict[str, Any]] = []
    for fn in (
        "gate2_B1_edges.json",
        "gate2_B2_edges.json",
        "gate2_B3_edges.json",
        "gate2_B4_edges.json",
    ):
        g2_edges_raw.extend(json.loads((g2_dir / fn).read_text(encoding="utf-8")))

    for e in g2_edges_raw + post_edges:
        pid = e.get("pair_id")
        eid, lid = cand_map.get(pid, (e.get("earlier_id"), e.get("later_id")))
        if eid not in store.block_by_id or lid not in store.block_by_id or eid == lid:
            continue
        if sb_occ_s[eid] > sb_occ_s[lid] + 1e-6:
            continue
        rel = str(e.get("rel", "")).lower().strip()
        conf = float(e.get("conf", 0.0))
        be, bl = store.block_by_id[eid], store.block_by_id[lid]
        if be.forgets or bl.forgets:
            continue
        if rel == "forgets" and conf >= 0.88 and eid not in bl.forgets:
            bl.forgets.append(eid)
        elif rel == "updates" and conf >= 0.70 and eid not in bl.updates:
            bl.updates.append(eid)
        elif rel == "after" and conf >= 0.72 and eid not in bl.after and eid not in bl.updates:
            bl.after.append(eid)

    for b in store.blocks:
        for aid in b.after:
            if b.global_id not in store.block_by_id[aid].continued_by:
                store.block_by_id[aid].continued_by.append(b.global_id)
        for uid in b.updates:
            if b.global_id not in store.block_by_id[uid].updated_by:
                store.block_by_id[uid].updated_by.append(b.global_id)

    if wipe_facets:
        for b in store.blocks:
            b.facets = []

    return store, span_meta, span_to_orig


def compute_ex_post_domain_purity(
    sb_ids: Sequence[str],
    facet_truth: dict[str, list[str]],
) -> tuple[float, str, int, int]:
    """Ex-post domain purity evaluated against sealed `facets` (never seen by the algorithm)."""
    counts: Counter[str] = Counter()
    labeled = 0
    for gid in sb_ids:
        fcs = facet_truth.get(gid, [])
        if fcs:
            labeled += 1
            for fc in fcs:
                counts[fc] += 1
    if not labeled or not counts:
        return 1.0, "(unlabeled)", 0, 0
    dom, _ = counts.most_common(1)[0]
    dom_sbs = sum(1 for gid in sb_ids if dom in facet_truth.get(gid, []))
    return dom_sbs / max(labeled, 1), dom, dom_sbs, labeled


def load_41_full_score_qids(handover_ws: Path) -> set[str]:
    rep_fp = (
        handover_ws
        / "slq_v1_1_pareto_120_v41_eval"
        / "pareto_120_v41_official_unblinded_report.json"
    )
    rep = json.loads(rep_fp.read_text(encoding="utf-8"))
    qids = {
        row["qa_id"]
        for row in rep["per_question_paired"]
        if float(row["TrueSpan_v41_FullStructure"]["final_score"]) >= 0.999
    }
    assert len(qids) == 41, f"Expected 41 full-score Qs, got {len(qids)}"
    return qids


@dataclass
class EvalContext:
    """Precomputed read-only retrieval context (shared across arms on the same store)."""

    store: TrueSpanStore
    ro: TrueSpanReadout
    default_s3_groups: list[dict[str, Any]]
    id_to_bi: dict[str, int]
    stage_d_sibs: dict[int, set[int]]
    sb_occ_s: dict[str, float]
    span_known_ep: np.ndarray
    span_occ_ep: np.ndarray
    sb_known_ep: np.ndarray
    sb_min_known_ep: np.ndarray
    span_mids: list[str]


def build_eval_context(
    store: TrueSpanStore,
    span_meta: dict[str, dict[str, Any]],
    span_to_orig: dict[str, str],
    encode_fn: CachedBGEEncoder,
) -> EvalContext:
    """Build `TrueSpanReadout` + Stage D mature trajectories once per store."""
    ro = TrueSpanReadout(store, encode_fn, domain="rd", compile_profile="work", raw_fallback=True)
    default_s3 = list(ro.surface3_groups)
    id_to_bi = {b.global_id: idx for idx, b in enumerate(store.blocks)}

    b_blocks: list[BitemporalBlock] = []
    sb_occ_s: dict[str, float] = {}
    sb_known: dict[str, float] = {}
    sb_min_known: dict[str, float] = {}
    for b in store.blocks:
        ots = sorted(
            span_meta[sid]["occurred_at"]
            for sid in b.spans
            if sid in span_meta and span_meta[sid].get("occurred_at")
        )
        kts = sorted(
            span_meta[sid]["known_at"]
            for sid in b.spans
            if sid in span_meta and span_meta[sid].get("known_at")
        )
        os_str = ots[0] if ots else (b.timestamp or "2026-01-01T00:00:00Z")
        sb_occ_s[b.global_id] = to_ep(os_str)
        sb_known[b.global_id] = to_ep(kts[-1] if kts else (ots[-1] if ots else os_str))
        sb_min_known[b.global_id] = to_ep(kts[0] if kts else os_str)
        b_blocks.append(
            BitemporalBlock(
                block_id=b.global_id,
                text=b.text,
                domain="work",
                session_id=b.session_id,
                raw_span_ids=tuple(b.spans),
                occurred_start=os_str,
                occurred_end=ots[-1] if ots else os_str,
                known_at=kts[-1] if kts else os_str,
                explicit_after=tuple(b.after),
                updates=tuple(b.updates),
                forgets=tuple(b.forgets),
                facets=tuple(b.facets),
                standing=b.standing,
            )
        )

    rt = BitemporalA4RRuntime(encode_matter_fn=encode_fn)
    rt.add_blocks(b_blocks)
    snap = rt.snapshot_at("2099-12-31T23:59:59Z")
    stage_d_sibs: dict[int, set[int]] = defaultdict(set)
    for ln in snap.mature_lines:
        bis = [id_to_bi[nid] for nid in ln.block_ids if nid in id_to_bi]
        for bi in bis:
            stage_d_sibs[bi].update(bis)
            stage_d_sibs[bi].discard(bi)

    store_spans = store.spans
    return EvalContext(
        store=store,
        ro=ro,
        default_s3_groups=default_s3,
        id_to_bi=id_to_bi,
        stage_d_sibs=stage_d_sibs,
        sb_occ_s=sb_occ_s,
        span_known_ep=np.array(
            [to_ep(span_meta[sp.span_id].get("known_at")) for sp in store_spans],
            dtype=np.float64,
        ),
        span_occ_ep=np.array(
            [to_ep(span_meta[sp.span_id].get("occurred_at")) for sp in store_spans],
            dtype=np.float64,
        ),
        sb_known_ep=np.array([sb_known[b.global_id] for b in store.blocks], dtype=np.float64),
        sb_min_known_ep=np.array(
            [sb_min_known[b.global_id] for b in store.blocks], dtype=np.float64
        ),
        span_mids=[span_to_orig[sp.span_id] for sp in store_spans],
    )


def evaluate_60q_arm(
    arm_name: str,
    ctx: EvalContext,
    tier2: dict[str, Any],
    *,
    surface3_groups: list[dict[str, Any]] | None = None,
    base_per_q_rec: dict[str, float] | None = None,
    full_score_qids: set[str] | None = None,
) -> dict[str, Any]:
    """Evaluate a 60-question arm through unmodified `TrueSpanReadout.retrieve_pure_mechanism`."""
    store = ctx.store
    ro = ctx.ro
    ro.surface3_groups = (
        list(ctx.default_s3_groups) if surface3_groups is None else list(surface3_groups)
    )
    id_to_bi = ctx.id_to_bi
    store_spans = store.spans

    sp_rec_list: list[float] = []
    full_list: list[float] = []
    contam_list: list[float] = []
    toks_list: list[int] = []
    by_bucket_rec: dict[str, list[float]] = defaultdict(list)
    by_bucket_full: dict[str, list[float]] = defaultdict(list)
    per_q_rec: dict[str, float] = {}
    per_q_toks: dict[str, int] = {}
    tomb_leaks = 0
    noop_leaks = 0

    for q in tier2["questions"]:
        qa_id = q["qa_id"]
        as_ep = to_ep(q["as_of_timestamp"])
        req = {a["msg_id"] for a in q["required_anchors"]}
        v_req = {
            a["msg_id"]
            for a in q["required_anchors"]
            if not a.get("known_at") or to_ep(a["known_at"]) <= as_ep + 1e-6
        }
        forb = {f["msg_id"] for f in q["forbidden_obsolete_anchors"]}
        sp_ok = (ctx.span_known_ep <= as_ep + 1e-6).astype(np.float32)
        sb_any_ok = (ctx.sb_min_known_ep <= as_ep + 1e-6).astype(np.float32)
        sb_full_ok = (ctx.sb_known_ep <= as_ep + 1e-6).astype(np.float32)

        tomb_sbs: set[int] = set()
        for bi, b in enumerate(store.blocks):
            if sb_full_ok[bi] > 0 and b.forgets:
                for fid in b.forgets:
                    if fid in id_to_bi:
                        tomb_sbs.add(id_to_bi[fid])
                tomb_sbs.add(bi)
        tomb_msgs = {
            (store.span_by_id[sid].session_id, store.span_by_id[sid].msg_idx)
            for tbi in tomb_sbs
            for sid in store.blocks[tbi].spans
            if sid in store.span_by_id
        }
        tomb_span_mask = np.array(
            [0.0 if (sp.session_id, sp.msg_idx) in tomb_msgs else 1.0 for sp in store_spans],
            dtype=np.float32,
        )
        sb_eff_mask = ro.active_sb_mask.copy() * sb_any_ok
        for tbi in tomb_sbs:
            sb_eff_mask[tbi] = 0.0
        vis_sp_mask = sp_ok * tomb_span_mask

        res = ro.retrieve_pure_mechanism(
            q["question"],
            z_sig=4.05,
            z_span_or=5.45,
            z_dir_or=4.80,
            sup_deref_z=1.8,
            raw_fallback_z=5.3,
            dag_hop2_z=2.1,
            s3_struct_min_seeds=3,
            stage_d_siblings=ctx.stage_d_sibs,
            stage_d_z=2.3,
            active_sb_mask=sb_eff_mask,
            visible_span_mask=vis_sp_mask,
            sb_full_visible_mask=sb_full_ok,
        )

        final_sbs = sorted(
            res["sb_indices"],
            key=lambda bi: (ctx.sb_occ_s[store.blocks[bi].global_id], bi),
        )
        visible_note_sbs = [bi for bi in final_sbs if sb_full_ok[bi] > 0]
        deref_sidxs = sorted(
            res["span_indices"],
            key=lambda idx: (
                float(ctx.span_occ_ep[idx]),
                store_spans[idx].session_id,
                store_spans[idx].msg_idx,
                idx,
            ),
        )

        for si in deref_sidxs:
            sp_i = store_spans[si]
            if (
                sp_i.span_id in store.sealed_span_ids
                or (sp_i.session_id, sp_i.msg_idx) in tomb_msgs
            ):
                tomb_leaks += 1
            if sp_i.span_id in store.noop_span_ids:
                noop_leaks += 1

        note_map = {
            store.blocks[bi].global_id: f"Note #{idx + 1}"
            for idx, bi in enumerate(visible_note_sbs)
        }
        ts_lines = ["[Retrieved Memory Context]"]
        if visible_note_sbs:
            ts_lines.append("Summary Notes:")
            for bi in visible_note_sbs:
                blk = store.blocks[bi]
                up_lbls = [
                    note_map.get(uid, "a later note")
                    for uid in blk.updated_by
                    if uid in id_to_bi and sb_full_ok[id_to_bi[uid]] > 0
                ]
                st = f" [SUPERSEDED/UPDATED BY {', '.join(up_lbls)}]" if up_lbls else ""
                tg = f" (tags: {', '.join(blk.facets)})" if blk.facets else ""
                ts_lines.append(f"* {note_map[blk.global_id]}{st}{tg}: {ro.sb_texts[bi]}")

        si_active_notes: dict[int, list[str]] = defaultdict(list)
        si_sup_notes: dict[int, list[str]] = defaultdict(list)
        for bi in visible_note_sbs:
            blk = store.blocks[bi]
            nlbl = note_map[blk.global_id]
            up_lbls = [
                note_map.get(uid, "a later note")
                for uid in blk.updated_by
                if uid in id_to_bi and sb_full_ok[id_to_bi[uid]] > 0
            ]
            for si in ro.bound_sidxs_per_sb[bi]:
                if up_lbls:
                    si_sup_notes[si].append(f"{nlbl} superseded by {', '.join(up_lbls)}")
                else:
                    si_active_notes[si].append(nlbl)

        ts_lines.append("Transcript Excerpts:")
        for si in deref_sidxs:
            if si_active_notes.get(si):
                prov = f"({', '.join(dict.fromkeys(si_active_notes[si]))}) "
            elif si_sup_notes.get(si):
                prov = f"[HISTORICAL: {'; '.join(dict.fromkeys(si_sup_notes[si]))}] "
            else:
                prov = ""
            ts_lines.append(f"- {prov}{ro.span_texts[si]}")
        ts_tok = estimate_llm_tokens("\n".join(ts_lines))

        ts_sp_mids = {ctx.span_mids[si] for si in deref_sidxs}
        r_sp = len(v_req & ts_sp_mids) / max(1, len(req))
        is_full = 1.0 if len(v_req & ts_sp_mids) == len(req) else 0.0
        sp_rec_list.append(r_sp)
        full_list.append(is_full)
        if forb:
            contam_list.append(1.0 if (forb & ts_sp_mids) else 0.0)
        toks_list.append(ts_tok)
        bkt = q["bucket"][:2]
        by_bucket_rec[bkt].append(r_sp)
        by_bucket_full[bkt].append(is_full)
        per_q_rec[qa_id] = r_sp
        per_q_toks[qa_id] = ts_tok

    regressed_41: list[str] = []
    if base_per_q_rec is not None and full_score_qids is not None:
        for qid in sorted(full_score_qids):
            if per_q_rec[qid] < base_per_q_rec[qid] - 1e-9:
                regressed_41.append(qid)

    return {
        "arm": arm_name,
        "surface3_group_count": len(ro.surface3_groups),
        "mean_tokens": float(np.mean(toks_list)),
        "median_tokens": float(np.median(toks_list)),
        "p95_tokens": float(np.percentile(toks_list, 95)),
        "span_recall_pct": float(np.mean(sp_rec_list)) * 100.0,
        "full_q_count": int(sum(full_list)),
        "full_q_pct": float(np.mean(full_list)) * 100.0,
        "contam_pct": float(np.mean(contam_list)) * 100.0 if contam_list else 0.0,
        "tombstone_leaks": tomb_leaks,
        "noop_leaks": noop_leaks,
        "regressed_on_41_full_score": regressed_41,
        "per_bucket_sp_rec": {
            k: round(float(np.mean(v)) * 100.0, 2) for k, v in sorted(by_bucket_rec.items())
        },
        "per_bucket_full_q": {k: int(sum(v)) for k, v in sorted(by_bucket_full.items())},
        "per_q_rec": per_q_rec,
        "per_q_toks": per_q_toks,
    }


def print_project_tree_report(
    forest: ProjectTreeForest,
    facet_truth: dict[str, list[str]],
) -> dict[str, Any]:
    """Print Table 1: Emergent Surface-1 Project Tree statistics & ex-post domain purity."""
    print("\n" + "=" * 112)
    print(
        "TABLE 1: Surface-1 Emergent Project Trees on 1,061-block "
        "Synthetic-Life-Quant v1.1.1 (0 LLM, 0 Facets)"
    )
    print("=" * 112)
    depth_counts = Counter(t.depth for t in forest.trees)
    multi_sl_trees = sum(1 for t in forest.trees if len(t.subline_ids) >= 2)
    print(
        f"Active SBs: {forest.total_active_sbs} | Folded Heads: {forest.total_folded_heads} | "
        f"SubLines: {len(forest.sublines)} | Emergent Trees: {len(forest.trees)} "
        f"(multi-subline={multi_sl_trees}, depth={dict(sorted(depth_counts.items()))}) | "
        f"Unassigned Singletons: {len(forest.unassigned_subline_ids)}"
    )
    gate_20 = "PASS" if forest.max_tree_share <= 0.200001 else "FAIL"
    print(
        f"Max Single-Tree Share: {forest.max_tree_share * 100:.2f}% "
        f"(HARD GATE <= 20.00%: {gate_20}) | "
        f"Shared Non-Exclusive SubLines (<=2 trees): {forest.shared_subline_count} | "
        f"Blocked Merges: capacity={forest.blocked_merges_capacity}, "
        f"csls_cliff={forest.blocked_merges_csls_cliff}"
    )

    max_mounts = max((len(v) for v in forest.subline_to_tree_ids.values()), default=0)
    gate_m = "PASS" if max_mounts <= 2 else "FAIL"
    print(f"Max Trees Per SubLine Invariant: {max_mounts} (HARD GATE <= 2: {gate_m})")
    print("-" * 112)
    print(
        f"{'TreeID':6s} | {'Dep':3s} | {'SBs':4s} | {'Share':6s} | {'SubL':4s} | {'Shrd':4s} | "
        f"{'Coh':5s} | {'Purity':7s} | {'Ex-Post Dominant Facet':20s} | "
        f"{'Deterministic Root Signature'}"
    )
    print("-" * 112)

    weighted_num = 0.0
    weighted_den = 0
    tree_rows: list[dict[str, Any]] = []
    for t in forest.trees:
        purity, dom_fc, dom_sbs, labeled = compute_ex_post_domain_purity(
            t.active_sb_ids, facet_truth
        )
        if labeled > 0:
            weighted_num += dom_sbs
            weighted_den += labeled
        tree_rows.append(
            {
                "tree_id": t.tree_id,
                "depth": t.depth,
                "active_sbs": len(t.active_sb_ids),
                "share_pct": round(t.active_sb_share * 100.0, 2),
                "subline_count": len(t.subline_ids),
                "shared_sublines": len(t.shared_subline_ids),
                "cohesion": round(t.mean_cohesion, 3),
                "purity_pct": round(purity * 100.0, 1),
                "labeled_sbs": labeled,
                "dominant_facet": dom_fc,
                "root_signature": t.root_signature,
                "child_count": len(t.children),
            }
        )
        if len(tree_rows) <= 25:
            print(
                f"{t.tree_id:6s} | L{t.depth:<2d} | {len(t.active_sb_ids):4d} | "
                f"{t.active_sb_share * 100:5.2f}% | {len(t.subline_ids):4d} | "
                f"{len(t.shared_subline_ids):4d} | {t.mean_cohesion:5.3f} | "
                f"{purity * 100:6.1f}% | {dom_fc:20s} | {t.root_signature}"
            )
    if len(forest.trees) > 25:
        print(f"  ... ({len(forest.trees) - 25} smaller trees omitted from display)")

    weighted_purity = (weighted_num / max(weighted_den, 1)) * 100.0
    top15_num = sum(
        compute_ex_post_domain_purity(t.active_sb_ids, facet_truth)[2] for t in forest.trees[:15]
    )
    top15_den = sum(
        compute_ex_post_domain_purity(t.active_sb_ids, facet_truth)[3] for t in forest.trees[:15]
    )
    top15_purity = (top15_num / max(top15_den, 1)) * 100.0
    print("-" * 112)
    print(
        f"Weighted Domain Purity (all {len(forest.trees)} trees): {weighted_purity:.2f}% | "
        f"Top-15 Major Trees Purity: {top15_purity:.2f}%"
    )
    return {
        "tree_count": len(forest.trees),
        "multi_subline_trees": multi_sl_trees,
        "depth_counts": dict(depth_counts),
        "subline_count": len(forest.sublines),
        "unassigned_singletons": len(forest.unassigned_subline_ids),
        "max_tree_share_pct": round(forest.max_tree_share * 100.0, 2),
        "max_mounts_per_subline": max_mounts,
        "shared_subline_count": forest.shared_subline_count,
        "blocked_merges_capacity": forest.blocked_merges_capacity,
        "blocked_merges_csls_cliff": forest.blocked_merges_csls_cliff,
        "weighted_domain_purity_pct": round(weighted_purity, 2),
        "top15_domain_purity_pct": round(top15_purity, 2),
        "trees": tree_rows,
    }


def print_surface3_discovery_report(
    s3_res: Surface3DiscoveryResult,
    facet_truth: dict[str, list[str]],
) -> dict[str, Any]:
    """Print discovered label-free Surface-3 cohorts & orthogonality rejection stats."""
    print("\n" + "=" * 112)
    print("TABLE 2A: Label-Free Geometric Surface-3 Cohorts Discovered with Zero `facets` Input")
    print("=" * 112)
    print(
        f"Cohorts Discovered: {len(s3_res.cohorts)} | "
        f"Rejected (causal edges={s3_res.rejected_causal_candidates}, "
        f"project_progression={s3_res.rejected_project_progression}, "
        f"sessions<3={s3_res.rejected_session_diversity}, "
        f"verb_inconsistent={s3_res.rejected_verb_inconsistency})"
    )
    print("-" * 112)
    print(
        f"{'ID':7s} | {'Src':6s} | {'EventClass':18s} | {'Mem':3s} | {'Ses':3s} | "
        f"{'CenC':5s} | {'PwC':5s} | {'Purity':6s} | {'Ex-Post Facet':18s} | {'Signature'}"
    )
    print("-" * 112)
    rows: list[dict[str, Any]] = []
    for c in s3_res.cohorts:
        purity, dom_fc, _, labeled = compute_ex_post_domain_purity(c.member_sb_ids, facet_truth)
        src_short = "direct" if c.discovery_source == "direct_geometric" else "anchor"
        rows.append(
            {
                "cohort_id": c.cohort_id,
                "source": c.discovery_source,
                "event_class": c.event_class,
                "members": len(c.member_sb_ids),
                "sessions": len(c.session_ids),
                "mean_centroid_cos": round(c.mean_centroid_cos, 3),
                "mean_pairwise_cos": round(c.mean_pairwise_cos, 3),
                "purity_pct": round(purity * 100.0, 1),
                "labeled": labeled,
                "dominant_facet": dom_fc,
                "signature": c.signature,
                "all_labels": list(c.all_labels),
            }
        )
        print(
            f"{c.cohort_id:7s} | {src_short:6s} | {c.event_class:18s} | "
            f"{len(c.member_sb_ids):3d} | {len(c.session_ids):3d} | "
            f"{c.mean_centroid_cos:5.3f} | {c.mean_pairwise_cos:5.3f} | "
            f"{purity * 100:5.1f}% | {dom_fc:18s} | {c.signature}"
        )
    return {
        "cohort_count": len(s3_res.cohorts),
        "rejected_causal": s3_res.rejected_causal_candidates,
        "rejected_project_progression": s3_res.rejected_project_progression,
        "rejected_sessions": s3_res.rejected_session_diversity,
        "rejected_verbs": s3_res.rejected_verb_inconsistency,
        "cohorts": rows,
    }


def print_arm_row(s: dict[str, Any], base: dict[str, Any] | None = None) -> None:
    d_tok = f" ({s['mean_tokens'] - base['mean_tokens']:+.0f})" if base else ""
    d_rec = f" ({s['span_recall_pct'] - base['span_recall_pct']:+.2f} pp)" if base else ""
    h4_cur = s["per_bucket_sp_rec"]["H4"]
    d_h4 = f" ({h4_cur - base['per_bucket_sp_rec']['H4']:+.2f} pp)" if base else ""
    print(
        f"[{s['arm']:30s}] S3={s['surface3_group_count']:2d} | "
        f"MeanTok={s['mean_tokens']:5.0f}{d_tok:8s} (Med={s['median_tokens']:5.0f}) | "
        f"SpRec={s['span_recall_pct']:5.2f}%{d_rec:12s} | "
        f"H4={h4_cur:5.2f}%{d_h4:12s} | "
        f"FullQ={s['full_q_count']:2d}/60 | "
        f"Tomb={s['tombstone_leaks']} Noop={s['noop_leaks']} | "
        f"Reg41={len(s['regressed_on_41_full_score'])}"
    )


def main() -> None:
    ap = argparse.ArgumentParser(
        description="v4.3 Surface-1 Project Tree & Unlabeled Surface-3 Offline Eval"
    )
    ap.add_argument("--handover-dir", type=Path, default=DEFAULT_HANDOVER_WS)
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--extra-cache", type=Path, default=None)
    args = ap.parse_args()

    handover_ws: Path = args.handover_dir
    if not handover_ws.exists():
        raise FileNotFoundError(f"Handover directory not found: {handover_ws}")

    extra_cache = args.extra_cache or (
        Path.home() / ".cache/mr_mem_eval/v43_project_tree_bge_cache.npz"
    )
    ro_extra = (
        handover_ws.parent / "v42_ablation/v421_extra_bge_cache.npz",
        handover_ws.parent / "v42_ablation/v42_extra_bge_cache.npz",
    )
    enc = CachedBGEEncoder(
        handover_ws / "slq_v1_1_bge_full_notrunc_cache.npz",
        extra_cache,
        ro_extra,
    )

    print("Building sealed 1,061-block corpus stores (Full & Blind 0-Facet)...")
    store_full, span_meta, span_to_orig = build_sealed_v411_store(handover_ws, wipe_facets=False)
    store_blind, _, _ = build_sealed_v411_store(handover_ws, wipe_facets=True)
    facet_truth = {b.global_id: list(b.facets) for b in store_full.blocks}
    span_ts_map = {sid: meta.get("occurred_at", "") for sid, meta in span_meta.items()}

    # Build reusable EvalContexts once per store (~3x speedup vs per-arm rebuilds)
    ctx_full = build_eval_context(store_full, span_meta, span_to_orig, enc)
    ctx_blind = build_eval_context(store_blind, span_meta, span_to_orig, enc)

    # Precompute pure-text BGE vectors over active SBs once (read-only)
    active_full = [b for b in store_full.blocks if b.lifecycle == "active"]
    pure_sb_vecs_arr = enc([b.text for b in active_full]).astype(np.float32)
    pure_sb_vecs = {b.global_id: pure_sb_vecs_arr[i] for i, b in enumerate(active_full)}

    before_facets_blind = [tuple(b.facets) for b in store_blind.blocks]
    before_after_blind = [tuple(b.after) for b in store_blind.blocks]

    # 1. Surface-1 Emergent Project Trees on the blind (0-facet) store (true zero-mean V_matter)
    tree_cfg = ProjectTreeConfig()
    forest = build_emergent_project_trees(
        store_blind,
        enc,
        config=tree_cfg,
        precomputed_sb_vecs=pure_sb_vecs,
        span_timestamps=span_ts_map,
    )
    tree_stats = print_project_tree_report(forest, facet_truth)

    # 2. Label-Free Geometric Surface-3 Cohorts on the blind (0-facet) store
    s3_cfg = Surface3DiscoveryConfig()
    s3_res = discover_unlabeled_surface3_cohorts(
        store_blind,
        enc,
        config=s3_cfg,
        project_forest=forest,
        precomputed_sb_vecs=pure_sb_vecs,
        corpus_mean_vec=ctx_blind.ro.corpus_mean_vec[0],
    )
    s3_stats = print_surface3_discovery_report(s3_res, facet_truth)

    assert [tuple(b.facets) for b in store_blind.blocks] == before_facets_blind
    assert [tuple(b.after) for b in store_blind.blocks] == before_after_blind

    # 3. 60-Question & H4 Blind / Hybrid Ablation via unmodified TrueSpanReadout
    tier2_fp = (
        handover_ws
        / "qa_gold_quarantined_v1_1_1"
        / "tier2_hard_cross_segment_60_bidirectional_v1_1_1.json"
    )
    tier2 = json.loads(tier2_fp.read_text(encoding="utf-8"))
    full_score_qids = load_41_full_score_qids(handover_ws)

    print("\n" + "=" * 112)
    print(
        "TABLE 2B: 60-Question & H4 (12 Enumeration Qs) "
        "Blind-Facet vs Unlabeled Surface-3 vs Hybrid"
    )
    print("=" * 112)

    arm_base = evaluate_60q_arm(
        "1. v4.1.1 Base (Full Facets)",
        ctx_full,
        tier2,
        surface3_groups=ctx_full.default_s3_groups,
        full_score_qids=full_score_qids,
    )
    print_arm_row(arm_base)

    arm_blind = evaluate_60q_arm(
        "2. Blind (0 Facets, No S3)",
        ctx_blind,
        tier2,
        surface3_groups=[],
        base_per_q_rec=arm_base["per_q_rec"],
        full_score_qids=full_score_qids,
    )
    print_arm_row(arm_blind, base=arm_base)

    blind_unlabeled_groups = merge_surface3_groups([], s3_res.cohorts, encode_fn=enc)
    arm_blind_s3 = evaluate_60q_arm(
        "3. Blind (0 Facets) + UnlabS3",
        ctx_blind,
        tier2,
        surface3_groups=blind_unlabeled_groups,
        base_per_q_rec=arm_base["per_q_rec"],
        full_score_qids=full_score_qids,
    )
    print_arm_row(arm_blind_s3, base=arm_base)

    arm_full_nos3 = evaluate_60q_arm(
        "3b. FullIdx + 0 S3 (Control)",
        ctx_full,
        tier2,
        surface3_groups=[],
        base_per_q_rec=arm_base["per_q_rec"],
        full_score_qids=full_score_qids,
    )
    print_arm_row(arm_full_nos3, base=arm_base)

    arm_full_only_unlab = evaluate_60q_arm(
        "3c. FullIdx + UnlabS3 Only",
        ctx_full,
        tier2,
        surface3_groups=blind_unlabeled_groups,
        base_per_q_rec=arm_base["per_q_rec"],
        full_score_qids=full_score_qids,
    )
    print_arm_row(arm_full_only_unlab, base=arm_base)

    hybrid_groups = merge_surface3_groups(
        ctx_full.default_s3_groups, s3_res.cohorts, encode_fn=enc
    )
    arm_hybrid = evaluate_60q_arm(
        "4. Full Facets + UnlabS3 Hyb",
        ctx_full,
        tier2,
        surface3_groups=hybrid_groups,
        base_per_q_rec=arm_base["per_q_rec"],
        full_score_qids=full_score_qids,
    )
    print_arm_row(arm_hybrid, base=arm_base)

    print("\n--- Per-Question H4 (12 Enumeration Qs) Recall Breakdown ---")
    print(
        f"{'QA_ID':12s} | {'Base':6s} | {'Blind0':6s} | {'Bld+U3':6s} | {'Hybrid':6s} | "
        f"{'Hyb-Bas':7s} | {'BldRec':7s} | {'Question'}"
    )
    print("-" * 112)
    h4_rows: list[dict[str, Any]] = []
    for q in tier2["questions"]:
        if not q["bucket"].startswith("H4"):
            continue
        qid = q["qa_id"]
        rb = arm_base["per_q_rec"][qid]
        r0 = arm_blind["per_q_rec"][qid]
        ru = arm_blind_s3["per_q_rec"][qid]
        rh = arm_hybrid["per_q_rec"][qid]
        h4_rows.append(
            {
                "qa_id": qid,
                "base": round(rb, 4),
                "blind0": round(r0, 4),
                "blind_plus_unlabeled_s3": round(ru, 4),
                "hybrid": round(rh, 4),
                "delta_hybrid_vs_base": round(rh - rb, 4),
                "delta_blind_recovery": round(ru - r0, 4),
            }
        )
        print(
            f"{qid:12s} | {rb:6.2f} | {r0:6.2f} | {ru:6.2f} | {rh:6.2f} | "
            f"{rh - rb:+7.2f} | {ru - r0:+7.2f} | {q['question'][:50]}"
        )

    h4_base = arm_base["per_bucket_sp_rec"]["H4"]
    h4_blind0 = arm_blind["per_bucket_sp_rec"]["H4"]
    h4_blind_u3 = arm_blind_s3["per_bucket_sp_rec"]["H4"]
    h4_hyb = arm_hybrid["per_bucket_sp_rec"]["H4"]
    gap_lost = max(h4_base - h4_blind0, 1e-6)
    recovery_pct = ((h4_blind_u3 - h4_blind0) / gap_lost) * 100.0 if h4_base > h4_blind0 else 0.0
    reg41_cnt = len(arm_hybrid["regressed_on_41_full_score"])
    print("-" * 112)
    print(
        f"H4 Summary: Base={h4_base:.2f}% | Blind0={h4_blind0:.2f}% "
        f"(gap={h4_blind0 - h4_base:+.2f} pp) | "
        f"Blind+UnlabS3={h4_blind_u3:.2f}% "
        f"(recovered {h4_blind_u3 - h4_blind0:+.2f} pp = {recovery_pct:.1f}% of blind loss) | "
        f"Hybrid={h4_hyb:.2f}% ({h4_hyb - h4_base:+.2f} pp vs Base, Reg41={reg41_cnt})"
    )

    hyb_diffs = [
        f"{qid}:{arm_base['per_q_rec'][qid]:.2f}->{arm_hybrid['per_q_rec'][qid]:.2f}"
        for qid in sorted(arm_base["per_q_rec"])
        if abs(arm_hybrid["per_q_rec"][qid] - arm_base["per_q_rec"][qid]) > 1e-6
    ]
    print("Hybrid vs Base per-question movements:", ", ".join(hyb_diffs) if hyb_diffs else "(none)")

    payload = {
        "project_tree_stats": tree_stats,
        "surface3_discovery_stats": s3_stats,
        "arms": {
            "base": arm_base,
            "blind0": arm_blind,
            "blind_plus_unlabeled_s3": arm_blind_s3,
            "full_idx_no_s3": arm_full_nos3,
            "full_idx_only_unlabeled_s3": arm_full_only_unlab,
            "hybrid": arm_hybrid,
        },
        "h4_rows": h4_rows,
        "h4_blind_recovery_pct": round(recovery_pct, 2),
    }
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"\nSaved full evaluation report JSON to: {args.out_json}")


if __name__ == "__main__":
    main()
