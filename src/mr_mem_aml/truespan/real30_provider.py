"""Track 1 v4.3.1 `V431StretchProvider` for Real-30 zero-recompile longitudinal evaluation.

Implements strict bitemporal cutoff isolation (`known_at <= cutoff` for every SB, Span,
Project Tree, Stretch, 4-slot Structure Card, Surface-3 cohort, and Sleep StretchLink)
and delivers a bounded (`<= 30,000` tok) layered macro longitudinal readout:
  1. Surface-1 Emergent Project Tree root directory (`project_tree.build_emergent_project_trees`)
  2. Closed Stretch summaries + key turning-point anchor quotes (strictly `known_at <= cutoff`)
  3. Deep-sleep verified `SURFACE2_ANALOGY` & `CROSS_SESSION_BRIDGE` alignments + supporting quotes
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from mr_mem_aml.redaction import scrub_egress_text
from mr_mem_aml.truespan.bitemporal_a4r import (
    BitemporalBlock,
    BitemporalSnapshotResult,
    parse_iso_utc,
)
from mr_mem_aml.truespan.engine import StoredSB, TrueSpanStore
from mr_mem_aml.truespan.project_tree import (
    ProjectTreeConfig,
    Surface3DiscoveryConfig,
    build_emergent_project_trees,
    discover_unlabeled_surface3_cohorts,
)
from mr_mem_aml.truespan.segmenter import Span
from mr_mem_aml.truespan.service import _parse_gemini_model_and_thinking
from mr_mem_aml.truespan.stretch import (
    SQLiteStretchStore,
    Stretch,
    StretchLink,
    build_stretch_bm25,
    build_stretches_from_store,
    consolidate_sleep_stretches,
    extract_stretch_cards,
)

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_V431_CACHE_ROOT = Path(
    r"C:\workspace\mrmem-eval\local\exp_v43_real_history_author_logic\eval_cache\v431_provider_cache"
)


@dataclass(frozen=True)
class ProviderOutputCompat:
    """Fallback output dataclass mirroring `eval_real30_author_logic.StretchProviderOutput`."""

    provider_name: str
    chains: tuple[tuple[str, ...], ...]
    surface2_clusters: tuple[dict[str, Any], ...]
    stretch_summaries: dict[str, str] = field(default_factory=dict)
    extra_wedge_edges: tuple[tuple[str, str], ...] = ()
    surface3_groups: dict[str, tuple[str, ...]] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


def _make_cutoff_gemini_fn(
    *,
    cache_jsonl: Path,
    model_spec: str = "gemini-4-hydrogen-low",
    api_key_env: str = "GOOGLE_API_KEY_1",
    max_output_tokens: int = 6144,
) -> Callable[[str], str]:
    api_key = (os.environ.get(api_key_env) or "").strip()
    if not api_key:
        raise RuntimeError(f"Missing {api_key_env} for V431StretchProvider")
    api_model, thinking_level = _parse_gemini_model_and_thinking(model_spec)
    mem_cache: dict[str, str] = {}
    if cache_jsonl.exists():
        for ln in cache_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                obj = json.loads(ln)
                mem_cache[str(obj["prompt_sha"])] = str(obj["response"])

    def _call(prompt: str) -> str:
        safe_prompt = scrub_egress_text(
            prompt, trust_zone="cloud", redact_credentials=True, redact_pii=False
        )
        p_sha = hashlib.sha256(f"{model_spec}|real30_v431|{safe_prompt}".encode()).hexdigest()
        if p_sha in mem_cache:
            return mem_cache[p_sha]

        gen_cfg: dict[str, Any] = {"temperature": 0.0, "maxOutputTokens": max_output_tokens}
        if thinking_level:
            gen_cfg["thinkingConfig"] = {"thinkingLevel": thinking_level}
        body = {
            "contents": [{"role": "user", "parts": [{"text": safe_prompt}]}],
            "generationConfig": gen_cfg,
        }
        url = f"{GEMINI_BASE_URL}/models/{api_model}:generateContent"
        headers = {"Content-Type": "application/json", "x-goog-api-key": api_key}

        last_err: Exception | None = None
        for attempt in range(4):
            try:
                with httpx.Client(timeout=240.0) as client:
                    resp = client.post(url, headers=headers, json=body)
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < 3:
                    time.sleep(2.5 * (2**attempt))
                    continue
                if resp.status_code >= 400:
                    raise RuntimeError(f"Gemini HTTP {resp.status_code}: {resp.text[:300]}")
                data = resp.json()
                parts = (data.get("candidates") or [{}])[0].get("content", {}).get("parts", [])
                text = "".join(
                    str(p["text"])
                    for p in parts
                    if isinstance(p, dict) and "text" in p and not p.get("thought")
                ).strip()
                if text:
                    mem_cache[p_sha] = text
                    cache_jsonl.parent.mkdir(parents=True, exist_ok=True)
                    with cache_jsonl.open("a", encoding="utf-8") as fh:
                        fh.write(
                            json.dumps(
                                {"prompt_sha": p_sha, "model": model_spec, "response": text},
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                    return text
                last_err = RuntimeError("Empty Gemini candidate text")
            except Exception as exc:
                last_err = exc
                if attempt < 3:
                    time.sleep(2.5 * (2**attempt))
        raise RuntimeError(f"V431StretchProvider Gemini call failed: {last_err}")

    return _call


def _build_cutoff_isolated_store(
    full_store: TrueSpanStore,
    visible_blocks: Sequence[BitemporalBlock],
    known_cutoff: str,
) -> tuple[TrueSpanStore, dict[str, dict[str, str]]]:
    """Construct a physically isolated read-only `TrueSpanStore` containing ONLY `known_at <= cutoff` data."""
    cutoff_dt = parse_iso_utc(known_cutoff)
    assert cutoff_dt is not None

    vis_map: dict[str, BitemporalBlock] = {}
    for vb in visible_blocks:
        k_dt = parse_iso_utc(vb.known_at)
        if k_dt is None or k_dt > cutoff_dt:
            continue
        vis_map[vb.block_id] = vb

    vis_ids = set(vis_map.keys())
    cut_store = TrueSpanStore()
    span_ts_map: dict[str, dict[str, str]] = {}
    added_span_ids: set[str] = set()

    for b in full_store.blocks:
        if b.global_id not in vis_ids or b.lifecycle != "active":
            continue
        vb = vis_map[b.global_id]
        occ_ts = vb.occurred_start or vb.known_at
        known_ts = vb.known_at

        kept_span_ids: list[str] = []
        for sid in b.spans:
            sp = full_store.span_by_id.get(sid)
            if sp is None or sid in full_store.sealed_span_ids or sid in full_store.noop_span_ids:
                continue
            kept_span_ids.append(sid)
            span_ts_map[sid] = {"occurred_at": occ_ts, "known_at": known_ts}
            if sid not in added_span_ids:
                sp_copy = Span(
                    span_id=sp.span_id,
                    msg_id=sp.msg_id,
                    msg_idx=sp.msg_idx,
                    part_idx=sp.part_idx,
                    session_id=sp.session_id,
                    role=sp.role,
                    speaker=sp.speaker,
                    timestamp=occ_ts,
                    kind=sp.kind,
                    full_text=sp.full_text,
                    source_kind=sp.source_kind,
                )
                cut_store.spans.append(sp_copy)
                cut_store.span_by_id[sid] = sp_copy
                added_span_ids.add(sid)

        b_occ_dt = parse_iso_utc(occ_ts)
        cur_gid = b.global_id

        def _valid_prev(ref_id: str, cur_dt=b_occ_dt, gid=cur_gid) -> bool:
            if ref_id not in vis_ids or ref_id == gid:
                return False
            ref_dt = parse_iso_utc(vis_map[ref_id].occurred_start or vis_map[ref_id].known_at)
            if cur_dt is not None and ref_dt is not None and ref_dt > cur_dt:
                return False
            return True

        sb_copy = StoredSB(
            global_id=b.global_id,
            text=b.text,
            spans=kept_span_ids,
            session_id=b.session_id,
            timestamp=known_ts,
            occurred_at_hint=occ_ts,
            standing=b.standing,
            facets=list(b.facets),
            after=[aid for aid in b.after if _valid_prev(aid)],
            updates=[uid for uid in b.updates if _valid_prev(uid)],
            forgets=[],
            contradicts=[cid for cid in b.contradicts if cid in vis_ids and cid != b.global_id],
            lifecycle="active",
            compile_profile=b.compile_profile,
        )
        cut_store.blocks.append(sb_copy)
        cut_store.block_by_id[sb_copy.global_id] = sb_copy

    # Reconstruct reverse edges strictly inside `cut_store`
    for b in cut_store.blocks:
        for aid in b.after:
            if aid in cut_store.block_by_id and b.global_id not in cut_store.block_by_id[aid].continued_by:
                cut_store.block_by_id[aid].continued_by.append(b.global_id)
        for uid in b.updates:
            if uid in cut_store.block_by_id and b.global_id not in cut_store.block_by_id[uid].updated_by:
                cut_store.block_by_id[uid].updated_by.append(b.global_id)
        for cid in b.contradicts:
            if (
                cid in cut_store.block_by_id
                and b.global_id not in cut_store.block_by_id[cid].contradicted_by
            ):
                cut_store.block_by_id[cid].contradicted_by.append(b.global_id)

    return cut_store, span_ts_map


def _pick_turning_point_quote(
    cut_store: TrueSpanStore,
    st: Stretch,
    *,
    max_chars: int = 160,
) -> str:
    """Pick a concise verbatim anchor quote from the turning-point/tail SB strictly inside `cut_store`."""
    cand_sbs = list(reversed(st.member_sb_ids))
    for gid in cand_sbs:
        blk = cut_store.block_by_id.get(gid)
        if blk is None:
            continue
        user_spans = [
            cut_store.span_by_id[sid]
            for sid in blk.spans
            if sid in cut_store.span_by_id and cut_store.span_by_id[sid].role == "user"
        ]
        all_spans = [
            cut_store.span_by_id[sid] for sid in blk.spans if sid in cut_store.span_by_id
        ]
        pool = user_spans or all_spans
        if not pool:
            continue
        best = max(pool, key=lambda sp: min(len(sp.full_text.strip()), 240))
        txt = " ".join(best.full_text.split()).strip()
        if len(txt) >= 18:
            return (txt[: max_chars - 1] + "…") if len(txt) > max_chars else txt
    return ""


def _max_known_at_for_chains(
    chains: Sequence[Sequence[str]],
    fold_map: Mapping[str, BitemporalBlock],
    known_cutoff: str,
) -> str:
    knowns = [fold_map[bid].known_at for ch in chains for bid in ch if bid in fold_map and fold_map[bid].known_at]
    if not knowns:
        return known_cutoff
    best = max(knowns, key=lambda ts: ((parse_iso_utc(ts).timestamp() if parse_iso_utc(ts) else 0.0), ts))
    cutoff_dt = parse_iso_utc(known_cutoff)
    best_dt = parse_iso_utc(best)
    if cutoff_dt is not None and best_dt is not None and best_dt > cutoff_dt:
        raise AssertionError(f"Bitemporal violation: derived_known_at {best} > cutoff {known_cutoff}")
    return best


class V431StretchProvider:
    """Track 1 v4.3.1 zero-recompile `StretchProvider` for Real-30 `K1 / K2 / K3` evaluation."""

    def __init__(
        self,
        *,
        name: str = "TrueSpan_v4.3.1_StretchLinks",
        cache_root: Path | None = None,
        llm_model: str = "gemini-4-hydrogen-low",
        api_key_env: str = "GOOGLE_API_KEY_1",
        offline_mode: bool = False,
        max_workers: int = 4,
    ) -> None:
        self.name = name
        self.cache_root = Path(cache_root) if cache_root is not None else DEFAULT_V431_CACHE_ROOT
        self.llm_model = llm_model
        self.api_key_env = api_key_env
        self.offline_mode = offline_mode
        self.max_workers = max_workers

    def provide(
        self,
        *,
        sqlite_path: Path,
        store: TrueSpanStore,
        cutoff_name: str,
        known_cutoff: str,
        visible_blocks: Sequence[BitemporalBlock],
        folded_blocks: Sequence[BitemporalBlock],
        baseline_snapshot: BitemporalSnapshotResult,
        encode_fn: Callable[[list[str]], np.ndarray],
        session_domains: Mapping[str, str],
    ) -> Any:
        _ = sqlite_path
        cutoff_dt = parse_iso_utc(known_cutoff)
        assert cutoff_dt is not None

        # 1. Strict physical cutoff isolation: NEVER read any SB or Span with known_at > cutoff!
        cut_store, span_ts_map = _build_cutoff_isolated_store(store, visible_blocks, known_cutoff)
        fold_map = {b.block_id: b for b in folded_blocks}
        fold_ids = set(fold_map.keys())
        vis_ids = {b.block_id for b in visible_blocks}

        # Precompute pure-text SB vectors strictly for cutoff-visible active SBs
        active_cut_sbs = [b for b in cut_store.blocks if b.lifecycle == "active"]
        sb_vecs_arr = (
            encode_fn([b.text for b in active_cut_sbs]).astype(np.float32)
            if active_cut_sbs
            else np.zeros((0, 512), dtype=np.float32)
        )
        pure_sb_vecs = {b.global_id: sb_vecs_arr[i] for i, b in enumerate(active_cut_sbs)}
        corpus_mean = (
            np.mean(sb_vecs_arr, axis=0, keepdims=True).astype(np.float32)
            if len(sb_vecs_arr) > 0
            else None
        )

        # 2. Surface-1 Emergent Project Tree & Label-Free Geometric Surface-3 (strictly <= cutoff)
        span_occ_map = {sid: meta["occurred_at"] for sid, meta in span_ts_map.items()}
        forest = build_emergent_project_trees(
            cut_store,
            encode_fn,
            config=ProjectTreeConfig(),
            precomputed_sb_vecs=pure_sb_vecs,
            span_timestamps=span_occ_map,
        )
        s3_res = discover_unlabeled_surface3_cohorts(
            cut_store,
            encode_fn,
            config=Surface3DiscoveryConfig(),
            project_forest=forest,
            precomputed_sb_vecs=pure_sb_vecs,
            corpus_mean_vec=corpus_mean[0] if corpus_mean is not None else None,
        )

        # 3. Deterministic `Line -> Stretch` projection strictly inside `cut_store` (as_of=known_cutoff)
        sd_dir_edges: list[tuple[str, str]] = []
        for u, v, _ in baseline_snapshot.directed_edges:
            if u in vis_ids and v in vis_ids:
                sd_dir_edges.append((u, v))

        self.cache_root.mkdir(parents=True, exist_ok=True)
        cutoff_db = self.cache_root / f"real30_v431_derived_{cutoff_name}.sqlite"
        cutoff_llm_cache = self.cache_root / f"real30_v431_llm_cache_{cutoff_name}.jsonl"
        st_repo = SQLiteStretchStore(cutoff_db)
        existing_by_sha = {s.stretch_sha256: s for s in st_repo.load_stretches(as_of=known_cutoff)}

        stretches = build_stretches_from_store(
            cut_store,
            stage_d_directed_edges=sd_dir_edges,
            span_timestamps=span_ts_map,
            as_of=known_cutoff,
            existing_by_sha=existing_by_sha,
        )
        # Hard assert: EVERY stretch known_at <= cutoff
        for st in stretches:
            st_dt = parse_iso_utc(st.known_at)
            assert st_dt is None or st_dt <= cutoff_dt, (
                f"Stretch {st.stretch_id} known_at {st.known_at} > {known_cutoff}"
            )

        # 4. Slow-path 4-slot card + summary extraction & Deep-sleep dual-lane pairwise linking
        llm_fn = (
            None
            if self.offline_mode
            else _make_cutoff_gemini_fn(
                cache_jsonl=cutoff_llm_cache,
                model_spec=self.llm_model,
                api_key_env=self.api_key_env,
            )
        )
        bm25_st = build_stretch_bm25(cut_store, stretches)
        ext_stats = extract_stretch_cards(
            cut_store,
            stretches,
            llm_fn=llm_fn,
            bm25=bm25_st,
            batch_size=10,
            max_workers=1 if self.offline_mode else self.max_workers,
            idf_threshold=5.0,
            max_lint_retries=1,
        )
        st_repo.upsert_stretches(stretches, replace_all=False)

        sleep_res = consolidate_sleep_stretches(
            cut_store,
            stretches,
            encode_fn,
            llm_fn=llm_fn,
            stretch_repo=st_repo,
            corpus_matter_mean=corpus_mean,
            batch_size=8,
            max_workers=1 if self.offline_mode else self.max_workers,
            min_accept_conf=0.72,
            max_analogy_pairs=32,
            max_bridge_pairs=18,
            max_total_pairs=50,
            max_per_stretch=5,
        )
        all_links: list[StretchLink] = [
            lk
            for lk in st_repo.load_stretch_links(as_of=known_cutoff)
            if lk.stretch_a_id in {s.stretch_id for s in stretches}
            and lk.stretch_b_id in {s.stretch_id for s in stretches}
        ]

        st_by_id = {s.stretch_id: s for s in stretches}

        # Map each SB to its enclosing baseline chain (len >= 2) for Metric 3 chain resolution
        sb_to_base_chain: dict[str, tuple[str, ...]] = {}
        for ln in baseline_snapshot.all_chains:
            valid_ch = tuple(bid for bid in ln.block_ids if bid in fold_ids)
            if len(valid_ch) >= 2:
                for bid in valid_ch:
                    if bid not in sb_to_base_chain or len(valid_ch) > len(sb_to_base_chain[bid]):
                        sb_to_base_chain[bid] = valid_ch

        def _resolve_stretch_chain(st: Stretch) -> list[str]:
            mem = [bid for bid in st.member_sb_ids if bid in fold_ids]
            if len(mem) >= 2:
                return mem
            if len(mem) == 1 and mem[0] in sb_to_base_chain:
                return list(sb_to_base_chain[mem[0]])
            return mem

        def _chain_majority_domain(ch: Sequence[str]) -> str:
            doms = [
                fold_map[bid].domain
                for bid in ch
                if bid in fold_map and fold_map[bid].domain != "unknown"
            ]
            if not doms:
                doms = [
                    session_domains.get(cut_store.block_by_id[bid].session_id, "unknown")
                    for bid in ch
                    if bid in cut_store.block_by_id
                ]
            return Counter(doms).most_common(1)[0][0] if doms else "unknown"

        # 5. Collect verified CROSS_SESSION_BRIDGE edges (strictly chronological -> 0 inversions!)
        extra_wedge_edges: list[tuple[str, str]] = []
        bridge_links: list[StretchLink] = []
        for lk in sorted(all_links, key=lambda x: (-x.confidence, x.link_id)):
            if lk.link_kind != "CROSS_SESSION_BRIDGE":
                continue
            sa, sb = st_by_id.get(lk.stretch_a_id), st_by_id.get(lk.stretch_b_id)
            if sa is None or sb is None:
                continue
            bridge_links.append(lk)
            ca, cb = _resolve_stretch_chain(sa), _resolve_stretch_chain(sb)
            if not ca or not cb:
                continue
            ua, vb = ca[-1], cb[0]
            if ua in fold_map and vb in fold_map and ua != vb:
                du = parse_iso_utc(fold_map[ua].occurred_start)
                dv = parse_iso_utc(fold_map[vb].occurred_start)
                if du is not None and dv is not None and du < dv:
                    extra_wedge_edges.append((ua, vb))
                else:
                    ub, va = cb[-1], ca[0]
                    du2 = parse_iso_utc(fold_map[ub].occurred_start)
                    dv2 = parse_iso_utc(fold_map[va].occurred_start)
                    if du2 is not None and dv2 is not None and du2 < dv2:
                        extra_wedge_edges.append((ub, va))

        # 6. Build verified cross-domain `SURFACE2_ANALOGY` clusters (len >= 2 chains, >= 2 domains)
        # Keep pairwise/component grouping tight so unrelated analogies don't lump together
        analogy_links = [
            lk
            for lk in sorted(all_links, key=lambda x: (-x.confidence, x.link_id))
            if lk.link_kind == "SURFACE2_ANALOGY"
        ]
        surface2_clusters: list[dict[str, Any]] = []
        intra_domain_analogies: list[StretchLink] = []
        seen_s2_pairs: set[tuple[tuple[str, ...], tuple[str, ...]]] = set()

        for lk in analogy_links:
            sa, sb = st_by_id.get(lk.stretch_a_id), st_by_id.get(lk.stretch_b_id)
            if sa is None or sb is None:
                continue
            ca, cb = _resolve_stretch_chain(sa), _resolve_stretch_chain(sb)
            if len(ca) < 2 or len(cb) < 2:
                continue
            da, db = _chain_majority_domain(ca), _chain_majority_domain(cb)
            if da == db or da == "unknown" or db == "unknown":
                intra_domain_analogies.append(lk)
                continue
            pair_key = tuple(sorted((tuple(ca), tuple(cb))))
            if pair_key in seen_s2_pairs:
                continue
            seen_s2_pairs.add(pair_key)

            derived_ka = _max_known_at_for_chains([ca, cb], fold_map, known_cutoff)
            qa = _pick_turning_point_quote(cut_store, sa, max_chars=120)
            qb = _pick_turning_point_quote(cut_store, sb, max_chars=120)
            skel_a = (
                f"[{da}|{sa.arc_type}] E:{sa.slot_expectation[:32]} -> "
                f"R:{sa.slot_rupture[:38]} -> O:{sa.slot_operator[:38]}"
            )
            skel_b = (
                f"[{db}|{sb.arc_type}] E:{sb.slot_expectation[:32]} -> "
                f"R:{sb.slot_rupture[:38]} -> O:{sb.slot_operator[:38]}"
            )
            align_bits = [
                f"{k}={str(v)[:50]}"
                for k, v in (lk.slot_alignment or {}).items()
                if v
            ]
            align_str = " | ".join(align_bits[:4])
            quote_str = f' 支撑原话A:"{qa}" ; 支撑原话B:"{qb}"' if (qa or qb) else ""
            rationale_full = (
                f"(conf={lk.confidence:.2f}, {sa.stretch_id}<->{sb.stretch_id}) "
                f"{lk.rationale}"
                + (f" [{align_str}]" if align_str else "")
                + quote_str
            )
            surface2_clusters.append(
                {
                    "surface_id": f"V431_S2_{len(surface2_clusters) + 1}",
                    "link_id": lk.link_id,
                    "chains": [ca, cb],
                    "skeletons": [skel_a, skel_b],
                    "domains": sorted({da, db}),
                    "derived_known_at": derived_ka,
                    "confidence": lk.confidence,
                    "rationale": rationale_full,
                }
            )

        # 7. Layered macro readout in `stretch_summaries` (<= 40 entries, total prompt <= 30k tok):
        #    (a) Surface-1 Emergent Project Tree directory (top 8 trees)
        #    (b) Closed non-routine Stretch summaries + turning-point verbatim quotes (top 26 stretches)
        #    (c) Verified CROSS_SESSION_BRIDGE alignments + quotes (top 6 bridges)
        stretch_summaries: dict[str, str] = {}

        for t_idx, tree in enumerate(forest.trees[:8], start=1):
            t_doms = Counter(
                fold_map[bid].domain for bid in tree.active_sb_ids if bid in fold_map
            )
            dom_lbl = t_doms.most_common(1)[0][0] if t_doms else "mixed"
            anchors = ", ".join(tree.root_anchors[:5])
            sub_cnt = len(tree.subline_ids)
            stretch_summaries[f"ProjectTree_T{t_idx} ({dom_lbl})"] = (
                f"涌现主干项目簇（{len(tree.active_sb_ids)} 活跃块 / {sub_cnt} 条子线，占比 "
                f"{tree.active_sb_share * 100:.1f}%）| 核心锚点: {anchors or tree.root_signature}"
            )

        # Rank closed stretches: prioritize non-routine multi-SB stretches & verified-link endpoints
        linked_sids = {lk.stretch_a_id for lk in all_links} | {lk.stretch_b_id for lk in all_links}
        ranked_stretches = sorted(
            [s for s in stretches if s.is_closed and s.stretch_summary.strip()],
            key=lambda s: (
                int(s.stretch_id in linked_sids),
                int(s.arc_type not in ("", "ROUTINE_LINEAR")),
                len(s.member_sb_ids),
                len(s.revises_sb_ids),
            ),
            reverse=True,
        )
        # Ensure balanced domain representation across top ~26 stretches
        picked_stretches: list[Stretch] = []
        dom_counts: Counter[str] = Counter()
        for st in ranked_stretches:
            if len(picked_stretches) >= 26:
                break
            ch = _resolve_stretch_chain(st)
            dom = _chain_majority_domain(ch) if ch else "unknown"
            if dom_counts[dom] >= 12 and len(ranked_stretches) > 26:
                continue
            picked_stretches.append(st)
            dom_counts[dom] += 1

        for st in picked_stretches:
            ch = _resolve_stretch_chain(st)
            dom = _chain_majority_domain(ch) if ch else "unknown"
            t0, t1 = (st.occurred_start or "")[:10], (st.occurred_end or "")[:10]
            quote = _pick_turning_point_quote(cut_store, st, max_chars=150)
            arc_tag = f"[{dom}|{st.arc_type or 'LINEAR'}]"
            slot_hint = (
                f" | 断裂:{st.slot_rupture[:45]} => 算子:{st.slot_operator[:45]}"
                if st.arc_type not in ("", "ROUTINE_LINEAR") and st.slot_rupture and st.slot_operator
                else ""
            )
            q_part = f' | 关键转折原话:"{quote}"' if quote else ""
            stretch_summaries[f"{st.stretch_id} {t0}..{t1}"] = (
                f"{arc_tag} {st.stretch_summary[:180]}{slot_hint}{q_part}"
            )

        for b_idx, lk in enumerate(bridge_links[:6], start=1):
            sa, sb = st_by_id.get(lk.stretch_a_id), st_by_id.get(lk.stretch_b_id)
            if sa is None or sb is None:
                continue
            qa = _pick_turning_point_quote(cut_store, sa, max_chars=90)
            qb = _pick_turning_point_quote(cut_store, sb, max_chars=90)
            stretch_summaries[f"Bridge_B{b_idx} ({sa.stretch_id}->{sb.stretch_id})"] = (
                f"[跨会话续接 conf={lk.confidence:.2f}] {lk.rationale[:120]} "
                f'| 原话衔接:"{qa}" => "{qb}"'
            )

        # 8. Label-free Surface-3 groups (strictly folded visible IDs)
        s3_groups: dict[str, tuple[str, ...]] = {}
        for coh in s3_res.cohorts:
            valid_m = tuple(bid for bid in coh.member_sb_ids if bid in fold_ids)
            if len(valid_m) >= 3:
                s3_groups[coh.signature] = valid_m

        # Construct exact `eval_real30_author_logic.StretchProviderOutput` if loaded in evaluator process
        out_cls: Any = ProviderOutputCompat
        import sys

        ev_mod = sys.modules.get("__main__") or sys.modules.get("eval_real30_author_logic")
        if ev_mod is not None and hasattr(ev_mod, "StretchProviderOutput"):
            out_cls = ev_mod.StretchProviderOutput

        return out_cls(
            provider_name=self.name,
            chains=tuple(tuple(ln.block_ids) for ln in baseline_snapshot.all_chains),
            surface2_clusters=tuple(surface2_clusters),
            stretch_summaries=stretch_summaries,
            extra_wedge_edges=tuple(dict.fromkeys(extra_wedge_edges)),
            surface3_groups=s3_groups,
            metadata={
                "cutoff_name": cutoff_name,
                "known_cutoff": known_cutoff,
                "project_trees_count": len(forest.trees),
                "project_trees_max_share_pct": round(forest.max_tree_share * 100.0, 2),
                "stretches_total": len(stretches),
                "stretches_multi_sb": sum(1 for s in stretches if len(s.member_sb_ids) >= 2),
                "stretches_non_routine": sum(1 for s in stretches if s.is_eligible_for_linking),
                "extract_stats": ext_stats,
                "sleep_sent_pairs": sleep_res["sent_to_llm_pairs"],
                "sleep_pre_screen_stats": sleep_res["pre_screen_stats"],
                "verified_links_total": len(all_links),
                "verified_surface2_links": len(analogy_links),
                "verified_cross_domain_s2_clusters": len(surface2_clusters),
                "verified_intra_domain_analogies": len(intra_domain_analogies),
                "verified_bridge_links": len(bridge_links),
                "unlabeled_surface3_cohorts": len(s3_groups),
            },
        )
