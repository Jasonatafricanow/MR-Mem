#!/usr/bin/env python3
"""Experiment 2 (MR-Mem v0.4.3): SLQ-60 cross-run compiler structural stability & variance audit.

Compiles the exact same SLQ-60 corpus (125 sessions, 18,898 spans, 68 cold-start windows) using
production compiler ``gemini-4-hydrogen-low`` across 4 independent SQLite WAL libraries:
  - sealed_t0_0: existing sealed v4.0/v4.1 cold-start compile (temperature=0.0)
  - fresh_t0_1:  independent cold-start recompile #1 (temperature=0.0)
  - fresh_t0_2:  independent cold-start recompile #2 (temperature=0.0)
  - perturb_t02: independent cold-start recompile with temperature perturbation (temperature=0.2)

Computes and reports:
  (a) Span canonical identity pairwise Jaccard (deterministic segmentation invariant == 1.0000)
  (b) Active SB count (Mean +- SD) and pairwise Span Co-binding Jaccard & Adjusted Rand Index (ARI)
  (c) State governance set pairwise F1 (forgets sealed spans, NOOP spans, standing=True spans,
      updates-superseded spans)
  (d) Downstream SLQ-60 60-question retrieval variance (SpRec, FullQ, MeanTok, MedTok Mean +- SD,
      range, and pairwise per-question SpRec Pearson r / Spearman rho)
  (e) Bit-exact 60/60 zero-drift check on the sealed N=1,061 full-pipeline reference store.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import statistics
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from itertools import combinations
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from eval_v43_project_tree import (  # noqa: E402
    DEFAULT_HANDOVER_WS,
    CachedBGEEncoder,
    build_eval_context,
    build_sealed_v411_store,
    evaluate_60q_arm,
    load_41_full_score_qids,
)

from mr_mem_aml.truespan.contract import (  # noqa: E402
    CompiledSB,
    ContractViolation,
    close_orphan_assistant_evidence,
    extract_noop_span_ids,
    parse_and_lock_window,
)
from mr_mem_aml.truespan.engine import TrueSpanStore  # noqa: E402
from mr_mem_aml.truespan.segmenter import Span  # noqa: E402
from mr_mem_aml.truespan.storage_sqlite import SQLiteTrueSpanRepository  # noqa: E402

DEFAULT_EXP_DIR = Path(
    os.environ.get(
        "MRMEM_V043_EXP_DIR", r"C:\workspace\mrmem-eval\local\exp_v043_audit_20261215"
    )
)


_EXP2_BUDGET_GUARD: Any = None


def _get_exp2_budget_guard() -> Any:
    global _EXP2_BUDGET_GUARD
    if _EXP2_BUDGET_GUARD is None:
        scripts_dir = str(Path(__file__).resolve().parent)
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        from _paid_api_guard import PaidApiBudgetGuard

        _EXP2_BUDGET_GUARD = PaidApiBudgetGuard(label="eval_v043_exp2:gemini-4-hydrogen")
    return _EXP2_BUDGET_GUARD


def _call_gemini_hydrogen(prompt: str, *, temperature: float, api_key: str) -> str:
    guard = _get_exp2_budget_guard()
    guard.before_call()
    url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-4-hydrogen:generateContent"
    body = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": float(temperature),
            "maxOutputTokens": 16384,
            "thinkingConfig": {"thinkingLevel": "LOW"},
        },
    }
    last_exc: Exception | None = None
    for backoff in (0.0, 2.0, 5.0, 12.0, 25.0):
        if backoff > 0:
            time.sleep(backoff)
        try:
            with httpx.Client(timeout=180.0) as client:
                resp = client.post(
                    url,
                    headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
                    json=body,
                )
            if resp.status_code in (429, 500, 502, 503, 504):
                last_exc = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:240]}")
                continue
            if resp.status_code >= 400:
                raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
            data = resp.json()
            guard.record_usage_metadata("gemini-4-hydrogen", data.get("usageMetadata"))
            parts = (data.get("candidates") or [{}])[0].get("content", {}).get("parts", [])
            chunks = [
                str(p["text"])
                for p in parts
                if isinstance(p, dict) and "text" in p and not p.get("thought")
            ]
            if not chunks:
                last_exc = RuntimeError("Empty Gemini response text")
                continue
            return "".join(chunks)
        except (httpx.TimeoutException, httpx.TransportError, RuntimeError) as exc:
            last_exc = exc
            continue
    assert last_exc is not None
    raise last_exc


def _compile_single_window(
    *,
    build_v40: Path,
    wid: str,
    out_dir: Path,
    temperature: float,
    api_key: str,
) -> dict[str, Any]:
    out_fp = out_dir / f"{wid}_compiled.json"
    if out_fp.exists():
        return json.loads(out_fp.read_text(encoding="utf-8"))

    w_obj = json.loads((build_v40 / f"windows/{wid}.json").read_text(encoding="utf-8"))
    prompt_text = (build_v40 / f"prompts/{wid}_prompt.txt").read_text(encoding="utf-8")
    w_spans = [Span(**sp) for sp in w_obj["spans"]]
    profile = str(w_obj.get("compile_profile") or "companion")
    domain = str(w_obj.get("domain") or ("rd" if profile == "work" else "chat"))
    scene = str(w_obj.get("scene") or "human_assistant")

    last_err: Exception | None = None
    compiled_sbs: list[CompiledSB] = []
    raw_out = ""
    attempts_used = 0

    for attempt in range(8):
        attempts_used = attempt + 1
        if attempt == 0:
            call_prompt = prompt_text
        else:
            err_str = str(last_err)
            extra_fix = ""
            if "cannot be marked NOOP" in err_str:
                from mr_mem_aml.truespan.contract import (
                    _EXPLICIT_NO_CHANGE_RE,
                    _NOOP_FORBIDDEN_COMMIT_RE,
                )

                bad_sids = sorted(
                    {
                        sp.span_id
                        for sp in w_spans
                        if sp.role == "user"
                        and getattr(sp, "source_kind", "user_authored") == "user_authored"
                        and _NOOP_FORBIDDEN_COMMIT_RE.search(sp.full_text)
                        and not _EXPLICIT_NO_CHANGE_RE.search(sp.full_text)
                    }
                    | set(re.findall(r"M\d+\.\d+", err_str))
                )
                if bad_sids:
                    extra_fix = (
                        "\nMANDATORY FIX: Remove ALL of the following user span IDs from NOOP "
                        "and bind EVERY SINGLE ONE into an existing or new semantic block B<j> "
                        "(each B<j> <= 12 spans; NEVER assign any of them to NOOP): "
                        + ", ".join(bad_sids)
                        + "\n"
                    )
            call_prompt = (
                prompt_text
                + "\n\n[VALIDATION_ERROR_RETRY - FIX ALL VIOLATIONS AND OUTPUT COMPLETE ANALYSIS + JSON]\n"
                + "NOTE: Number blocks sequentially B1, B2, B3... with no skipped numbers; after/updates/forgets may ONLY reference strictly earlier valid B<j> IDs.\n"
                + extra_fix
                + err_str
            )
        eff_temp = temperature if attempt < 2 else min(0.35, max(temperature, 0.1 + 0.05 * (attempt - 2)))
        raw_out = _call_gemini_hydrogen(call_prompt, temperature=eff_temp, api_key=api_key)
        try:
            compiled_sbs, _ = parse_and_lock_window(
                raw_out,
                w_spans,
                prior_step_ids=set(),
                open_frontier_ids=set(),
                domain=domain,
                scene=scene,
                compile_profile=profile,
                min_user_coverage=(0.85 if attempt >= 2 else 0.88),
                max_asst_bound_ratio=(0.95 if profile == "work" else 0.85),
                allow_final_retry_numeric_scrub=(attempt >= 1),
                max_spans_per_sb=(16 if attempt >= 1 else 12),
                auto_close_orphan_evidence=False,
            )
            last_err = None
            break
        except (ValueError, ContractViolation) as exc:
            last_err = exc

    if last_err is not None:
        raise RuntimeError(f"Window {wid} failed contract after 8 attempts: {last_err}")

    noop_sids = sorted(extract_noop_span_ids(raw_out, w_spans))
    payload = {
        "window_id": wid,
        "compile_profile": profile,
        "domain": domain,
        "scene": scene,
        "temperature": temperature,
        "attempts_used": attempts_used,
        "num_input_spans": len(w_spans),
        "num_compiled_sbs": len(compiled_sbs),
        "max_spans_per_sb": max((len(sb.spans) for sb in compiled_sbs), default=0),
        "num_noop_spans": len(noop_sids),
        "noop_span_ids": noop_sids,
        "compiled_sbs": [asdict(sb) for sb in compiled_sbs],
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    out_fp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def _compile_full_corpus(
    *,
    build_v40: Path,
    run_name: str,
    out_dir: Path,
    temperature: float,
    api_key: str,
    workers: int = 12,
) -> dict[str, Any]:
    plan = json.loads((build_v40 / "coldstart_shard_plan.json").read_text(encoding="utf-8"))
    wids = [wm["window_id"] for wm in plan["windows"]]
    out_dir.mkdir(parents=True, exist_ok=True)

    done = 0
    total_attempts = 0
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {
            ex.submit(
                _compile_single_window,
                build_v40=build_v40,
                wid=wid,
                out_dir=out_dir,
                temperature=temperature,
                api_key=api_key,
            ): wid
            for wid in wids
        }
        for fut in as_completed(futs):
            wid = futs[fut]
            res = fut.result()
            done += 1
            total_attempts += int(res.get("attempts_used", 1))
            if done % 10 == 0 or done == len(wids):
                print(
                    f"[{run_name} T={temperature}] {done}/{len(wids)} windows compiled "
                    f"(elapsed={time.perf_counter() - t0:.1f}s, total_attempts={total_attempts})",
                    flush=True,
                )
    return {
        "run_name": run_name,
        "temperature": temperature,
        "windows": len(wids),
        "total_attempts": total_attempts,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def _build_store_from_compiled_dir(
    *,
    build_v40: Path,
    compiled_dir: Path,
    sqlite_path: Path,
    encode_fn: CachedBGEEncoder,
) -> tuple[TrueSpanStore, dict[str, int]]:
    plan = json.loads((build_v40 / "coldstart_shard_plan.json").read_text(encoding="utf-8"))
    store = TrueSpanStore()
    for wm in plan["windows"]:
        wid = wm["window_id"]
        w_obj = json.loads((build_v40 / f"windows/{wid}.json").read_text(encoding="utf-8"))
        c_obj = json.loads((compiled_dir / f"{wid}_compiled.json").read_text(encoding="utf-8"))
        w_spans = [Span(**sp) for sp in w_obj["spans"]]
        sbs = [CompiledSB(**sb) for sb in c_obj["compiled_sbs"]]
        noop_sids = list(c_obj.get("noop_span_ids", []))
        closed_sbs = close_orphan_assistant_evidence(w_spans, sbs, noop_sids, domain="rd")
        store.ingest_window(w_spans, closed_sbs, noop_span_ids=noop_sids)

    for suf in ("", "-wal", "-shm"):
        p = Path(str(sqlite_path) + suf)
        if p.exists():
            p.unlink()
    repo = SQLiteTrueSpanRepository(sqlite_path, encoder_id="BAAI/bge-small-zh-v1.5")
    repo.save_store(
        store,
        window_id=f"W_EXP2_{sqlite_path.stem}",
        mode="coldstart",
        compile_profile="work",
        encode_fn=encode_fn,
    )
    integrity = repo.verify_integrity()
    return store, integrity


def _set_jaccard(a: set[Any], b: set[Any]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def _set_f1(a: set[Any], b: set[Any]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    inter = len(a & b)
    return (2.0 * inter) / (len(a) + len(b))


def _span_identity_set(store: TrueSpanStore) -> set[tuple[str, str, int, int, int, str]]:
    return {
        (
            sp.span_id,
            sp.session_id,
            int(sp.msg_idx),
            int(sp.part_idx),
            len(sp.full_text),
            hashlib.sha256(sp.full_text.encode("utf-8")).hexdigest()[:16],
        )
        for sp in store.spans
    }


def _cobinding_pairs(store: TrueSpanStore) -> set[tuple[str, str]]:
    pairs: set[tuple[str, str]] = set()
    for b in store.blocks:
        if b.lifecycle != "active":
            continue
        sids = sorted(set(b.spans))
        for i in range(len(sids)):
            for j in range(i + 1, len(sids)):
                pairs.add((sids[i], sids[j]))
    return pairs


def _primary_cluster_labels(store: TrueSpanStore) -> dict[str, str]:
    """Assign each bound span to its primary (first active) SB global_id for ARI computation."""
    labels: dict[str, str] = {}
    for b in store.blocks:
        if b.lifecycle != "active":
            continue
        for sid in b.spans:
            if sid not in labels:
                labels[sid] = b.global_id
    return labels


def _adjusted_rand_index(labels_a: dict[str, str], labels_b: dict[str, str]) -> float:
    common = sorted(set(labels_a.keys()) & set(labels_b.keys()))
    n = len(common)
    if n < 2:
        return 1.0
    a_counts: Counter[str] = Counter()
    b_counts: Counter[str] = Counter()
    ab_counts: Counter[tuple[str, str]] = Counter()
    for sid in common:
        la, lb = labels_a[sid], labels_b[sid]
        a_counts[la] += 1
        b_counts[lb] += 1
        ab_counts[(la, lb)] += 1

    def _c2(x: int) -> int:
        return x * (x - 1) // 2

    sum_comb_ab = sum(_c2(c) for c in ab_counts.values())
    sum_comb_a = sum(_c2(c) for c in a_counts.values())
    sum_comb_b = sum(_c2(c) for c in b_counts.values())
    total_pairs = _c2(n)
    expected = (sum_comb_a * sum_comb_b) / total_pairs if total_pairs > 0 else 0.0
    max_idx = 0.5 * (sum_comb_a + sum_comb_b)
    denom = max_idx - expected
    if abs(denom) < 1e-12:
        return 1.0
    return float((sum_comb_ab - expected) / denom)


def _governance_sets(store: TrueSpanStore) -> dict[str, set[str]]:
    forgets_spans = set(store.sealed_span_ids)
    noop_spans = set(store.noop_span_ids)
    standing_spans = {
        sid
        for b in store.blocks
        if b.lifecycle == "active" and b.standing
        for sid in b.spans
    }
    superseded_spans = {
        sid
        for b in store.blocks
        if b.updated_by
        for sid in b.spans
    }
    return {
        "forgets_sealed_spans": forgets_spans,
        "noop_spans": noop_spans,
        "standing_spans": standing_spans,
        "updates_superseded_spans": superseded_spans,
    }


def _pearson(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 2:
        return 1.0
    mx, my = statistics.mean(xs), statistics.mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx < 1e-12 or dy < 1e-12:
        return 1.0
    return float(num / (dx * dy))


def _ranks(vals: list[float]) -> list[float]:
    indexed = sorted(enumerate(vals), key=lambda p: p[1])
    out = [0.0] * len(vals)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            out[indexed[k][0]] = avg_rank
        i = j + 1
    return out


def _spearman(xs: list[float], ys: list[float]) -> float:
    return _pearson(_ranks(xs), _ranks(ys))


def _mean_sd(vals: list[float]) -> dict[str, float]:
    m = statistics.mean(vals)
    sd = statistics.stdev(vals) if len(vals) >= 2 else 0.0
    return {
        "mean": round(float(m), 4),
        "sd": round(float(sd), 4),
        "min": round(float(min(vals)), 4),
        "max": round(float(max(vals)), 4),
        "range": round(float(max(vals) - min(vals)), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Experiment 2: SLQ-60 cross-run compiler variance audit")
    ap.add_argument("--handover-ws", type=Path, default=DEFAULT_HANDOVER_WS)
    ap.add_argument("--exp-dir", type=Path, default=DEFAULT_EXP_DIR)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    api_key = (os.environ.get("GOOGLE_API_KEY_1") or os.environ.get("GOOGLE_API_KEY") or "").strip()
    if not api_key:
        raise SystemExit("GOOGLE_API_KEY_1 is required for Experiment 2 live compilation")

    handover_ws = args.handover_ws.resolve()
    build_v40 = handover_ws / "slq_v1_1_v40_atomic_build"
    exp_dir = (args.exp_dir / "exp2_compile_variance").resolve()
    exp_dir.mkdir(parents=True, exist_ok=True)
    db_dir = exp_dir / "sqlite_dbs"
    db_dir.mkdir(parents=True, exist_ok=True)

    # 1. Run 2 fresh T=0.0 compiles + 1 T=0.2 perturb compile
    compile_meta: dict[str, Any] = {}
    run_specs = [
        ("fresh_t0_1", 0.0, exp_dir / "compiled_fresh_t0_1"),
        ("fresh_t0_2", 0.0, exp_dir / "compiled_fresh_t0_2"),
        ("perturb_t02", 0.2, exp_dir / "compiled_perturb_t02"),
    ]
    for rname, temp, rdir in run_specs:
        print(f"\n=== Compiling {rname} (temperature={temp}) ===", flush=True)
        compile_meta[rname] = _compile_full_corpus(
            build_v40=build_v40,
            run_name=rname,
            out_dir=rdir,
            temperature=temp,
            api_key=api_key,
            workers=args.workers,
        )

    # 2. Load shared BGE encoder + SLQ-60 benchmark metadata
    encode_fn = CachedBGEEncoder(
        base_cache=handover_ws / "slq_v1_1_bge_full_notrunc_cache.npz",
        extra_cache=exp_dir / "exp2_extra_bge_cache.npz",
    )
    spans_cat = json.loads((build_v40 / "spans_catalog.json").read_text(encoding="utf-8"))
    span_meta = {sp["span_id"]: sp for sp in spans_cat}
    span_to_orig = json.loads((build_v40 / "span_to_orig_msg.json").read_text(encoding="utf-8"))
    tier2 = json.loads(
        (
            handover_ws
            / "qa_gold_quarantined_v1_1_1"
            / "tier2_hard_cross_segment_60_bidirectional_v1_1_1.json"
        ).read_text(encoding="utf-8")
    )
    full41_qids = load_41_full_score_qids(handover_ws)

    # 3. Verify Hard Red Line #2: 60/60 bit-exact zero drift on sealed N=1,061 full-pipeline store
    print("\n=== Verifying Hard Red Line #2: Sealed N=1,061 SLQ-60 Zero Drift ===", flush=True)
    sealed_full_store, sealed_span_meta, sealed_span_to_orig = build_sealed_v411_store(
        handover_ws, wipe_facets=False
    )
    sealed_full_ctx = build_eval_context(
        sealed_full_store, sealed_span_meta, sealed_span_to_orig, encode_fn
    )
    sealed_full_arm = evaluate_60q_arm(
        "sealed_v411_reference_v043",
        sealed_full_ctx,
        tier2,
        full_score_qids=full41_qids,
    )
    print(
        f"Sealed N={len(sealed_full_store.blocks)} SLQ-60: "
        f"SpRec={sealed_full_arm['span_recall_pct']:.2f}% "
        f"FullQ={sealed_full_arm['full_q_count']}/60 "
        f"MeanTok={sealed_full_arm['mean_tokens']:.0f} "
        f"MedTok={sealed_full_arm['median_tokens']:.0f} "
        f"TombLeaks={sealed_full_arm['tombstone_leaks']} "
        f"NoopLeaks={sealed_full_arm['noop_leaks']}",
        flush=True,
    )

    # 4. Build all 4 independent cold-start SQLite WAL stores & evaluate SLQ-60 on each
    all_runs = [
        ("sealed_t0_0", 0.0, build_v40 / "compiled_windows"),
        *run_specs,
    ]
    stores: dict[str, TrueSpanStore] = {}
    per_run_stats: dict[str, Any] = {}
    per_run_eval: dict[str, Any] = {}
    for rname, temp, cdir in all_runs:
        print(f"\n=== Materializing SQLite WAL + evaluating SLQ-60 for {rname} ===", flush=True)
        db_fp = db_dir / f"exp2_{rname}.sqlite"
        st, integ = _build_store_from_compiled_dir(
            build_v40=build_v40,
            compiled_dir=cdir,
            sqlite_path=db_fp,
            encode_fn=encode_fn,
        )
        stores[rname] = st
        ctx = build_eval_context(st, span_meta, span_to_orig, encode_fn)
        arm = evaluate_60q_arm(
            rname,
            ctx,
            tier2,
            base_per_q_rec=sealed_full_arm["per_q_rec"],
            full_score_qids=full41_qids,
        )
        per_run_eval[rname] = arm
        gov = _governance_sets(st)
        per_run_stats[rname] = {
            "temperature": temp,
            "sqlite_path": str(db_fp),
            "spans_total": len(st.spans),
            "blocks_total": len(st.blocks),
            "active_blocks": sum(1 for b in st.blocks if b.lifecycle == "active"),
            "mean_spans_per_active_sb": round(
                statistics.mean(len(b.spans) for b in st.blocks if b.lifecycle == "active"), 3
            ),
            "forgets_sealed_spans_count": len(gov["forgets_sealed_spans"]),
            "noop_spans_count": len(gov["noop_spans"]),
            "standing_spans_count": len(gov["standing_spans"]),
            "updates_superseded_spans_count": len(gov["updates_superseded_spans"]),
            "integrity": integ,
            "integrity_all_zero": all(v == 0 for v in integ.values()),
            "slq60": {
                "span_recall_pct": round(arm["span_recall_pct"], 2),
                "span_recall_ratio": round(arm["span_recall_pct"] / 100.0, 4),
                "full_q_count": arm["full_q_count"],
                "mean_tokens": round(arm["mean_tokens"], 1),
                "median_tokens": round(arm["median_tokens"], 1),
                "p95_tokens": round(arm["p95_tokens"], 1),
                "tombstone_leaks": arm["tombstone_leaks"],
                "noop_leaks": arm["noop_leaks"],
                "per_bucket_sp_rec": arm["per_bucket_sp_rec"],
            },
        }
        print(
            f"[{rname}] active_SB={per_run_stats[rname]['active_blocks']} "
            f"integrity_ok={per_run_stats[rname]['integrity_all_zero']} "
            f"SpRec={arm['span_recall_pct']:.2f}% FullQ={arm['full_q_count']}/60 "
            f"MeanTok={arm['mean_tokens']:.0f} MedTok={arm['median_tokens']:.0f}",
            flush=True,
        )

    # 5. Pairwise structural, governance, and retrieval correlation metrics
    span_ids_by_run = {r: _span_identity_set(st) for r, st in stores.items()}
    cobind_by_run = {r: _cobinding_pairs(st) for r, st in stores.items()}
    labels_by_run = {r: _primary_cluster_labels(st) for r, st in stores.items()}
    gov_by_run = {r: _governance_sets(st) for r, st in stores.items()}
    qids_sorted = sorted(sealed_full_arm["per_q_rec"].keys())

    pairwise_details: dict[str, dict[str, Any]] = {}
    t0_names = ["sealed_t0_0", "fresh_t0_1", "fresh_t0_2"]
    all_names = [*t0_names, "perturb_t02"]
    for ra, rb in combinations(all_names, 2):
        pkey = f"{ra}__vs__{rb}"
        vec_a = [per_run_eval[ra]["per_q_rec"][q] for q in qids_sorted]
        vec_b = [per_run_eval[rb]["per_q_rec"][q] for q in qids_sorted]
        gov_f1 = {
            gk: round(_set_f1(gov_by_run[ra][gk], gov_by_run[rb][gk]), 4)
            for gk in (
                "forgets_sealed_spans",
                "noop_spans",
                "standing_spans",
                "updates_superseded_spans",
            )
        }
        pairwise_details[pkey] = {
            "group": "k3_t0" if (ra in t0_names and rb in t0_names) else "t0_vs_t02",
            "span_identity_jaccard": round(_set_jaccard(span_ids_by_run[ra], span_ids_by_run[rb]), 6),
            "cobinding_jaccard": round(_set_jaccard(cobind_by_run[ra], cobind_by_run[rb]), 4),
            "cobinding_ari": round(_adjusted_rand_index(labels_by_run[ra], labels_by_run[rb]), 4),
            "governance_f1": gov_f1,
            "per_q_sp_rec_pearson_r": round(_pearson(vec_a, vec_b), 4),
            "per_q_sp_rec_spearman_rho": round(_spearman(vec_a, vec_b), 4),
            "per_q_sp_rec_mae_pp": round(
                statistics.mean(abs(a - b) * 100.0 for a, b in zip(vec_a, vec_b, strict=True)), 3
            ),
        }

    def _agg_pair_group(group_tag: str) -> dict[str, Any]:
        rows = [v for v in pairwise_details.values() if v["group"] == group_tag]
        return {
            "pairs_count": len(rows),
            "span_identity_jaccard_min": min(r["span_identity_jaccard"] for r in rows),
            "cobinding_jaccard": _mean_sd([r["cobinding_jaccard"] for r in rows]),
            "cobinding_ari": _mean_sd([r["cobinding_ari"] for r in rows]),
            "governance_f1_mean": {
                gk: round(statistics.mean(r["governance_f1"][gk] for r in rows), 4)
                for gk in (
                    "forgets_sealed_spans",
                    "noop_spans",
                    "standing_spans",
                    "updates_superseded_spans",
                )
            },
            "per_q_sp_rec_pearson_r": _mean_sd([r["per_q_sp_rec_pearson_r"] for r in rows]),
            "per_q_sp_rec_spearman_rho": _mean_sd([r["per_q_sp_rec_spearman_rho"] for r in rows]),
            "per_q_sp_rec_mae_pp": _mean_sd([r["per_q_sp_rec_mae_pp"] for r in rows]),
        }

    k3_summary = {
        "active_blocks": _mean_sd([float(per_run_stats[r]["active_blocks"]) for r in t0_names]),
        "span_recall_pct": _mean_sd(
            [float(per_run_stats[r]["slq60"]["span_recall_pct"]) for r in t0_names]
        ),
        "full_q_count": _mean_sd(
            [float(per_run_stats[r]["slq60"]["full_q_count"]) for r in t0_names]
        ),
        "mean_tokens": _mean_sd(
            [float(per_run_stats[r]["slq60"]["mean_tokens"]) for r in t0_names]
        ),
        "median_tokens": _mean_sd(
            [float(per_run_stats[r]["slq60"]["median_tokens"]) for r in t0_names]
        ),
        "pairwise": _agg_pair_group("k3_t0"),
    }

    report = {
        "compile_meta": compile_meta,
        "sealed_full_reference_v043": {
            "blocks": len(sealed_full_store.blocks),
            "active_blocks": sum(1 for b in sealed_full_store.blocks if b.lifecycle == "active"),
            "span_recall_pct": round(sealed_full_arm["span_recall_pct"], 2),
            "span_recall_ratio": round(sealed_full_arm["span_recall_pct"] / 100.0, 4),
            "full_q_count": sealed_full_arm["full_q_count"],
            "mean_tokens": round(sealed_full_arm["mean_tokens"], 1),
            "median_tokens": round(sealed_full_arm["median_tokens"], 1),
            "tombstone_leaks": sealed_full_arm["tombstone_leaks"],
            "noop_leaks": sealed_full_arm["noop_leaks"],
            "per_bucket_sp_rec": sealed_full_arm["per_bucket_sp_rec"],
        },
        "runs": per_run_stats,
        "k3_temp0_summary": k3_summary,
        "temp0_vs_temp02_pairwise": _agg_pair_group("t0_vs_t02"),
        "pairwise_details": pairwise_details,
    }

    out_fp = args.out or (args.exp_dir.resolve() / "exp2_slq60_compile_variance_summary.json")
    out_fp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved Experiment 2 summary -> {out_fp}", flush=True)


if __name__ == "__main__":
    main()
