#!/usr/bin/env python3
"""Experiment 1 (MR-Mem v0.4.3): Path A / Path B lock contention and delivery race stress test.

Compares unmodified v0.4.2 (coarse single RLock) against v0.4.3 (3-lock split: _state_lock,
_compile_lock, _sleep_lock + optimistic H1 commit + atomic consume_for_wake H1 interlock) on
identical copies of the sealed 1,061-block SLQ-60 SQLite WAL store.

Workloads:
1. sim_800ms_x10: background sleep(discover_inspirations=True) running 10 rounds of 800ms
   interpreter LLM calls while foreground threads issue 200 search() + 40 add(updates/forgets).
2. real_cloud_llm: background sleep(discover_inspirations=True) calling real gemini-4-hydrogen-low
   while foreground threads issue 200 search() + 40 add(updates/forgets).
3. race_100: 100 concurrent reserve_next -> add(forgets) -> consume_for_wake race trials.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HANDOVER_WS = Path(
    os.environ.get("MRMEM_V41_HANDOVER_DIR", r"C:\workspace\mrmem-eval\local\v41_handover")
)
DEFAULT_EXP_DIR = Path(
    os.environ.get(
        "MRMEM_V043_EXP_DIR", r"C:\workspace\mrmem-eval\local\exp_v043_audit_20261215"
    )
)


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return round(float(s[idx]), 2)


def _summarize_latencies(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"count": 0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "max_ms": 0.0, "mean_ms": 0.0}
    return {
        "count": len(vals),
        "p50_ms": _pct(vals, 50.0),
        "p95_ms": _pct(vals, 95.0),
        "p99_ms": _pct(vals, 99.0),
        "max_ms": round(max(vals), 2),
        "mean_ms": round(statistics.mean(vals), 2),
    }


def _make_cached_bge_encoder(handover_ws: Path) -> Any:
    """Thread-safe wrapper over frozen 512d BGE vector cache with deterministic hash fallback."""
    cache_fp = handover_ws / "slq_v1_1_bge_full_notrunc_cache.npz"
    fmap: dict[str, np.ndarray] = {}
    if cache_fp.exists():
        npz = np.load(cache_fp, allow_pickle=False)
        for k, v in zip(npz["keys"], npz["vecs"], strict=True):
            fmap[str(k)] = v.astype(np.float32, copy=False)

    from mr_mem_aml.truespan.runtime_modes import local_ngram_encode

    def _encode(texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 512), dtype=np.float32)
        out = np.zeros((len(texts), 512), dtype=np.float32)
        miss_idxs: list[int] = []
        miss_texts: list[str] = []
        for i, t in enumerate(texts):
            fk = "F_" + hashlib.sha256(t.encode("utf-8")).hexdigest()[:18]
            vec = fmap.get(fk)
            if vec is not None and vec.shape[0] == 512:
                out[i] = vec
            else:
                miss_idxs.append(i)
                miss_texts.append(t)
        if miss_texts:
            fb = local_ngram_encode(miss_texts, dim=512)
            for idx, v in zip(miss_idxs, fb, strict=True):
                out[idx] = v
        return out

    return _encode


def _build_master_wal(handover_ws: Path, master_db: Path) -> dict[str, Any]:
    """Materialize a sealed 1,061-block SQLite WAL store copy with seeded Stretches/Links."""
    if str(REPO_ROOT / "src") not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "src"))
    if str(REPO_ROOT / "scripts") not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "scripts"))

    from eval_v43_project_tree import build_sealed_v411_store
    from mr_mem_aml.truespan.storage_sqlite import SQLiteTrueSpanRepository
    from mr_mem_aml.truespan.stretch import SQLiteStretchStore, Stretch, StretchLink

    for suf in ("", "-wal", "-shm"):
        p = Path(str(master_db) + suf)
        if p.exists():
            p.unlink()

    store, _, _ = build_sealed_v411_store(handover_ws, wipe_facets=False)
    encode_fn = _make_cached_bge_encoder(handover_ws)
    repo = SQLiteTrueSpanRepository(master_db, encoder_id="BAAI/bge-small-zh-v1.5")
    repo.save_store(
        store,
        window_id="W_SEALED_1061",
        mode="coldstart",
        compile_profile="work",
        encode_fn=encode_fn,
    )
    # Persist runtime_config_json with compile_profile="work" so both v0.4.2 and v0.4.3
    # restore a valid non-null compile_profile for sleep() consolidation.
    conn_meta = repo._connect()
    try:
        conn_meta.execute("BEGIN IMMEDIATE;")
        conn_meta.execute(
            "INSERT OR REPLACE INTO schema_meta(meta_key, meta_value, meta_blob, updated_at) "
            "VALUES ('runtime_config_json', ?, NULL, '2026-12-15T00:00:00Z');",
            (
                json.dumps(
                    {
                        "domain": "rd",
                        "scene": "human_assistant",
                        "compile_profile": "work",
                        "max_frontier": 6,
                        "max_open_frontier_spans": 12,
                        "max_spans_per_sb": 12,
                        "wakeup_z_sig": 2.4,
                        "canonical_facets": [],
                        "facet_alias_map": {},
                        "next_msg_idx": max((sp.msg_idx for sp in store.spans), default=0) + 1,
                        "last_consolidated_sb_idx": len(store.blocks),
                    },
                    ensure_ascii=False,
                ),
            ),
        )
        conn_meta.execute("COMMIT;")
    finally:
        conn_meta.close()
    integrity = repo.verify_integrity()

    # Pick 2 active non-superseded SBs from distinct sessions (indices 200 and 500) to seed
    # process-bearing Stretches + SURFACE2_ANALOGY links so sleep(discover_inspirations=True)
    # executes interpreter LLM verification on every benchmark round.
    live_active = [
        b
        for b in store.blocks
        if b.lifecycle == "active"
        and not b.updated_by
        and not b.forgets
        and b.spans
        and all(sid not in store.sealed_span_ids for sid in b.spans)
    ]
    # Pick 12 pairs across distinct sessions so even 10 sleep rounds can find fresh candidates
    chosen_by_sess: list[Any] = []
    seen_s: set[str] = set()
    for b in live_active:
        if b.session_id not in seen_s:
            seen_s.add(b.session_id)
            chosen_by_sess.append(b)
        if len(chosen_by_sess) >= 24:
            break

    stretch_repo = SQLiteStretchStore(master_db)
    stretches: list[Stretch] = []
    links: list[StretchLink] = []
    for i in range(0, 20, 2):
        ba, bb = chosen_by_sess[i], chosen_by_sess[i + 1]
        st_a = Stretch(
            stretch_id=f"ST_EXP_{i:02d}A",
            head_sb_id=ba.global_id,
            tail_sb_id=ba.global_id,
            member_sb_ids=(ba.global_id,),
            session_ids=(ba.session_id,),
            occurred_start=ba.timestamp or "2026-06-10T00:00:00Z",
            occurred_end=ba.timestamp or "2026-06-10T00:00:00Z",
            known_at=ba.timestamp or "2026-06-10T00:00:00Z",
            is_closed=True,
            is_process_bearing=True,
            stretch_summary=ba.text[:100],
            arc_type="SILENT_BLINDSPOT",
            operator_tags=("PROXY_STATE_DIVERGENCE",),
            slot_expectation="表层状态与实际输出保持一致",
            slot_rupture="表层代理信号与底层真实状态偏离",
            slot_diagnosis="缺少独立回执校验门禁",
            slot_operator="引入独立回执对账守卫",
            stretch_sha256=f"exp_sha_a_{i:02d}",
        )
        st_b = Stretch(
            stretch_id=f"ST_EXP_{i:02d}B",
            head_sb_id=bb.global_id,
            tail_sb_id=bb.global_id,
            member_sb_ids=(bb.global_id,),
            session_ids=(bb.session_id,),
            occurred_start=bb.timestamp or "2026-07-10T00:00:00Z",
            occurred_end=bb.timestamp or "2026-07-10T00:00:00Z",
            known_at=bb.timestamp or "2026-07-10T00:00:00Z",
            is_closed=True,
            is_process_bearing=True,
            stretch_summary=bb.text[:100],
            arc_type="SILENT_BLINDSPOT",
            operator_tags=("PROXY_STATE_DIVERGENCE",),
            slot_expectation="监控探针反映真实状态",
            slot_rupture="下游处理异常未被探针捕获",
            slot_diagnosis="代理探针未穿透实际消费链路",
            slot_operator="增设独立端到端核验守卫",
            stretch_sha256=f"exp_sha_b_{i:02d}",
        )
        stretches.extend([st_a, st_b])
        links.append(
            StretchLink(
                link_id=f"SL_EXP_{i:02d}",
                link_kind="SURFACE2_ANALOGY",
                stretch_a_id=st_a.stretch_id,
                stretch_b_id=st_b.stretch_id,
                confidence=0.91,
                rationale="两处均因代理探针掩盖真实状态并通过独立回执守卫闭环",
                derived_known_at=bb.timestamp or "2026-07-10T00:00:00Z",
            )
        )
    stretch_repo.upsert_stretches(stretches)
    stretch_repo.upsert_stretch_links(links)
    return {
        "master_db": str(master_db),
        "spans": len(store.spans),
        "blocks": len(store.blocks),
        "active_blocks": sum(1 for b in store.blocks if b.lifecycle == "active"),
        "integrity": integrity,
        "seeded_stretch_pairs": len(links),
    }


def _load_slq_queries(handover_ws: Path) -> list[str]:
    qa_fp = (
        handover_ws
        / "qa_gold_quarantined_v1_1_1"
        / "tier2_hard_cross_segment_60_bidirectional_v1_1_1.json"
    )
    raw = json.loads(qa_fp.read_text(encoding="utf-8"))
    rows = raw["questions"] if isinstance(raw, dict) and "questions" in raw else raw
    return [str(r.get("question") or r.get("query") or "") for r in rows if r]


def _make_real_gemini_fn() -> Any:
    import httpx

    scripts_dir = str(Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from _paid_api_guard import PaidApiBudgetGuard

    guard = PaidApiBudgetGuard(label="eval_v043_exp1:gemini-4-hydrogen")
    api_key = (os.environ.get("GOOGLE_API_KEY_1") or os.environ.get("GOOGLE_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError("GOOGLE_API_KEY_1 is required for real_cloud_llm arm")
    url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-4-hydrogen:generateContent"

    def _call(prompt: str) -> str:
        guard.before_call()
        body = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.0,
                "maxOutputTokens": 1024,
                "thinkingConfig": {"thinkingLevel": "LOW"},
            },
        }
        with httpx.Client(timeout=60.0) as client:
            resp = client.post(
                url,
                headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
                json=body,
            )
            resp.raise_for_status()
            data = resp.json()
        guard.record_usage_metadata("gemini-4-hydrogen", data.get("usageMetadata"))
        parts = (data.get("candidates") or [{}])[0].get("content", {}).get("parts", [])
        return "".join(
            str(p["text"]) for p in parts if isinstance(p, dict) and "text" in p and not p.get("thought")
        )

    return _call


def _run_lock_contention_worker(
    *,
    db_path: Path,
    handover_ws: Path,
    mode: str,
    n_searches: int,
    n_adds: int,
    sleep_rounds: int,
    sim_delay_ms: int,
) -> dict[str, Any]:
    from mr_mem_aml.truespan.service import TrueSpanV41Service

    encode_fn = _make_cached_bge_encoder(handover_ws)
    queries = _load_slq_queries(handover_ws)

    llm_call_latencies: list[float] = []
    real_fn = _make_real_gemini_fn() if mode == "real_cloud_llm" else None

    def _sleep_llm(prompt: str) -> str:
        t0 = time.perf_counter()
        if mode == "real_cloud_llm":
            assert real_fn is not None
            out = real_fn(prompt)
        else:
            time.sleep(sim_delay_ms / 1000.0)
            out = json.dumps(
                [
                    {
                        "cand_id": "C1",
                        "verdict": "ACCEPT",
                        "content": "跨会话排障显示同类代理探针失真模式，建议核查独立回执校验守卫。",
                        "reason": "structural isomorphism",
                    }
                ],
                ensure_ascii=False,
            )
        llm_call_latencies.append((time.perf_counter() - t0) * 1000.0)
        return out

    svc = TrueSpanV41Service(
        sqlite_path=db_path,
        compile_profile="work",
        encode_fn=encode_fn,
        compile_fn=_sleep_llm,
        compiler_model=("gemini-4-hydrogen-low" if mode == "real_cloud_llm" else "sim-800ms"),
    )

    # Pick 40 distinct active non-protected SBs (from the tail of the 1,061 store, disjoint from
    # the first 24 used for stretches) for 20 updates + 20 forgets mutations.
    tail_active = [
        b.global_id
        for b in svc.runtime.store.blocks[-300:]
        if b.lifecycle == "active" and not b.forgets and not b.updated_by
    ]
    assert len(tail_active) >= n_adds, f"Not enough tail active SBs: {len(tail_active)}"
    mutation_targets = tail_active[:n_adds]

    sleep_started = threading.Event()
    sleep_done = threading.Event()
    sleep_errors: list[str] = []
    sleep_round_latencies: list[float] = []

    def _bg_sleep_loop() -> None:
        insp_store = svc.get_inspiration_store()
        try:
            for r_idx in range(sleep_rounds):
                # Reset watermark + clear previous derived materials so every round triggers
                # real candidate discovery + external LLM verification.
                conn = insp_store._connect()
                try:
                    conn.execute("BEGIN IMMEDIATE;")
                    conn.execute("DELETE FROM inspiration_materials;")
                    conn.execute("DELETE FROM rejected_inspirations;")
                    conn.execute("DELETE FROM inspiration_meta;")
                    conn.execute("DELETE FROM stretches WHERE stretch_id NOT LIKE 'ST_EXP_%';")
                    conn.execute("COMMIT;")
                finally:
                    conn.close()
                sleep_started.set()
                t0 = time.perf_counter()
                svc.sleep({"discover_inspirations": True, "inspiration_mode": "daydream"})
                sleep_round_latencies.append((time.perf_counter() - t0) * 1000.0)
        except BaseException as exc:
            sleep_errors.append(f"{type(exc).__name__}: {exc}")
        finally:
            sleep_started.set()
            sleep_done.set()

    bg_thread = threading.Thread(target=_bg_sleep_loop, daemon=True)
    bg_thread.start()
    sleep_started.wait(timeout=5.0)
    # Give background sleep 80ms head start so it enters LLM verification before foreground wave
    time.sleep(0.08)

    search_latencies: list[float] = []
    add_latencies: list[float] = []
    errors: list[str] = []
    db_locked_errors = 0
    err_lock = threading.Lock()

    def _record_err(label: str, exc: BaseException) -> None:
        nonlocal db_locked_errors
        msg = f"{label}: {type(exc).__name__}: {exc}"
        with err_lock:
            errors.append(msg)
            if "locked" in str(exc).lower():
                db_locked_errors += 1

    # Pace 200 searches + 40 adds across the active sleep window with 8 concurrent workers
    # so requests collide directly with background sleep LLM calls.
    target_span_s = (
        max(2.0, (sleep_rounds * sim_delay_ms) / 1000.0 * 0.85)
        if mode == "sim_800ms_x10"
        else max(2.0, sleep_rounds * 1.5)
    )
    total_ops = n_searches + n_adds
    schedule: list[tuple[float, str, int]] = []
    for i in range(n_searches):
        schedule.append(((i / max(1, n_searches)) * target_span_s, "search", i))
    for j in range(n_adds):
        schedule.append((((j + 0.5) / max(1, n_adds)) * target_span_s, "add", j))
    schedule.sort(key=lambda x: x[0])

    t_wave_start = time.perf_counter()

    def _exec_op(op_offset: float, op_kind: str, op_idx: int) -> None:
        wait_s = op_offset - (time.perf_counter() - t_wave_start)
        if wait_s > 0:
            time.sleep(wait_s)
        if op_kind == "search":
            q = queries[op_idx % len(queries)]
            t0 = time.perf_counter()
            try:
                svc.search({"query": q, "preset": "v4.1_benchmark"})
                dt = (time.perf_counter() - t0) * 1000.0
                with err_lock:
                    search_latencies.append(dt)
            except BaseException as exc:
                _record_err(f"search[{op_idx}]", exc)
        else:
            target_gid = mutation_targets[op_idx]
            is_forget = op_idx % 2 == 1
            if is_forget:
                content = f"请彻底遗忘编号批次 {op_idx} 对应的历史草稿记录，不再保留。"
                item = {
                    "action": "forgets",
                    "anchors": ["user"],
                    "forgets": [target_gid],
                    "text": f"用户要求彻底遗忘历史批次草稿记录并物理封存旧切片",
                }
            else:
                content = f"确认将批次 {op_idx} 的监控配置正式切换为新版独立回执校验参数。"
                item = {
                    "action": "updates",
                    "anchors": ["user"],
                    "updates": [target_gid],
                    "text": f"确认将监控配置正式切换为新版独立回执校验参数并取代旧配置",
                }
            t0 = time.perf_counter()
            try:
                svc.add(
                    {
                        "request_id": f"exp1-{mode}-add-{op_idx}",
                        "session_id": f"exp1_sess_{op_idx // 4}",
                        "messages": [
                            {
                                "role": "user",
                                "speaker": "User",
                                "timestamp": f"2026-12-01T10:{op_idx:02d}:00Z",
                                "content": content,
                            }
                        ],
                        "inline_proposal": {"v": 1, "items": [item]},
                    }
                )
                dt = (time.perf_counter() - t0) * 1000.0
                with err_lock:
                    add_latencies.append(dt)
            except BaseException as exc:
                _record_err(f"add[{op_idx}]", exc)

    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_exec_op, off, kind, idx) for off, kind, idx in schedule]
        for fut in futs:
            fut.result()

    bg_thread.join(timeout=180.0)
    wall_s = round(time.perf_counter() - t_wave_start, 3)
    integrity = svc.repo.verify_integrity()
    all_zero_integrity = all(v == 0 for v in integrity.values())
    svc.close()

    return {
        "mode": mode,
        "has_state_lock": hasattr(svc, "_state_lock"),
        "wall_seconds": wall_s,
        "sleep_rounds_completed": len(sleep_round_latencies),
        "sleep_llm_calls": len(llm_call_latencies),
        "sleep_llm_latency": _summarize_latencies(llm_call_latencies),
        "sleep_round_latency": _summarize_latencies(sleep_round_latencies),
        "search_latency": _summarize_latencies(search_latencies),
        "add_latency": _summarize_latencies(add_latencies),
        "errors_total": len(errors) + len(sleep_errors),
        "db_locked_errors": db_locked_errors,
        "errors_sample": (errors + sleep_errors)[:5],
        "integrity": integrity,
        "integrity_all_zero": all_zero_integrity,
    }


def _run_race_100_worker(*, db_path: Path, handover_ws: Path, trials: int = 100) -> dict[str, Any]:
    from mr_mem_aml.truespan.inspiration_trigger import (
        TRIGGER_CROSS_DOMAIN,
        InspirationRecord,
        compute_pairwise_root_signature,
        sanitize_inspiration_content,
    )
    from mr_mem_aml.truespan.service import TrueSpanV41Service

    encode_fn = _make_cached_bge_encoder(handover_ws)
    svc = TrueSpanV41Service(
        sqlite_path=db_path,
        compile_profile="work",
        encode_fn=encode_fn,
    )
    candidates = [
        b.global_id
        for b in svc.runtime.store.blocks[-300:]
        if b.lifecycle == "active" and not b.forgets and not b.updated_by
    ][:trials]
    assert len(candidates) == trials

    insp_store = svc.get_inspiration_store()
    # Clear pre-existing materials if any
    conn = insp_store._connect()
    try:
        conn.execute("BEGIN IMMEDIATE;")
        conn.execute("DELETE FROM inspiration_materials;")
        conn.execute("COMMIT;")
    finally:
        conn.close()

    invalidated_count = 0
    stale_consumed_count = 0
    other_count = 0
    errors: list[str] = []

    for idx, sb_id in enumerate(candidates):
        mat_id = f"insp_race_{idx:03d}"
        wake_id = f"wake_race_{idx:03d}"
        insp_store.insert_material(
            InspirationRecord(
                material_id=mat_id,
                pair_sig=compute_pairwise_root_signature(TRIGGER_CROSS_DOMAIN, sb_id, f"R{idx}"),
                trigger_kind=TRIGGER_CROSS_DOMAIN,
                content=sanitize_inspiration_content("跨会话结构核查提示，建议核对前置条件一致性。"),
                support_sb_ids=(sb_id,),
                created_at="2026-12-01T00:00:00Z",
                expires_at="2099-12-31T23:59:59Z",
                status="PENDING",
                priority_score=0.90 + (trials - idx) * 1e-4,
            )
        )
        try:
            r_res = svc.reserve_inspiration({"wake_id": wake_id})
            assert r_res["material"] is not None
            # Concurrent forgets seals sb_id between reserve_next and consume_for_wake
            svc.add(
                {
                    "request_id": f"race-forget-{idx:03d}",
                    "session_id": f"race_sess_{idx // 10}",
                    "messages": [
                        {
                            "role": "user",
                            "speaker": "User",
                            "timestamp": f"2026-12-02T{(idx // 60):02d}:{(idx % 60):02d}:00Z",
                            "content": f"请彻底遗忘竞态测试编号 {idx} 对应的原记录，不再保留。",
                        }
                    ],
                    "inline_proposal": {
                        "v": 1,
                        "items": [
                            {
                                "action": "forgets",
                                "anchors": ["user"],
                                "forgets": [sb_id],
                                "text": "用户要求彻底遗忘竞态测试原记录并物理封存",
                            }
                        ],
                    },
                }
            )
            c_res = svc.consume_inspiration({"wake_id": wake_id})
            rec = insp_store.get_material(mat_id)
            if (
                rec is not None
                and rec.status == "INVALIDATED_BY_SUPPORT"
                and c_res.get("consumed") is False
                and c_res.get("invalidated_by_support") is True
            ):
                invalidated_count += 1
            elif rec is not None and rec.status == "CONSUMED":
                stale_consumed_count += 1
            else:
                other_count += 1
        except BaseException as exc:
            errors.append(f"trial[{idx}]: {type(exc).__name__}: {exc}")

    integrity = svc.repo.verify_integrity()
    svc.close()
    return {
        "trials": trials,
        "has_state_lock": hasattr(svc, "_state_lock"),
        "invalidated_by_support_count": invalidated_count,
        "stale_consumed_leaks": stale_consumed_count,
        "other_count": other_count,
        "errors_total": len(errors),
        "errors_sample": errors[:5],
        "integrity": integrity,
        "integrity_all_zero": all(v == 0 for v in integrity.values()),
    }


def _invoke_worker(
    *,
    src_path: Path,
    arm_kind: str,
    db_path: Path,
    handover_ws: Path,
    out_json: Path,
    sleep_rounds: int = 10,
    sim_delay_ms: int = 800,
    n_searches: int = 200,
    n_adds: int = 40,
) -> dict[str, Any]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(src_path)
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        arm_kind,
        "--db",
        str(db_path),
        "--handover-ws",
        str(handover_ws),
        "--out",
        str(out_json),
        "--sleep-rounds",
        str(sleep_rounds),
        "--sim-delay-ms",
        str(sim_delay_ms),
        "--n-searches",
        str(n_searches),
        "--n-adds",
        str(n_adds),
    ]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Worker {arm_kind} ({src_path}) failed rc={proc.returncode}:\n"
            f"STDOUT:\n{proc.stdout[-1500:]}\nSTDERR:\n{proc.stderr[-1500:]}"
        )
    return json.loads(out_json.read_text(encoding="utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser(description="Experiment 1: Path A / Path B concurrency & race audit")
    ap.add_argument("--handover-ws", type=Path, default=DEFAULT_HANDOVER_WS)
    ap.add_argument("--exp-dir", type=Path, default=DEFAULT_EXP_DIR)
    ap.add_argument("--v042-src", type=Path, default=None)
    ap.add_argument("--worker", choices=["sim_800ms_x10", "real_cloud_llm", "race_100"], default=None)
    ap.add_argument("--db", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--sleep-rounds", type=int, default=10)
    ap.add_argument("--sim-delay-ms", type=int, default=800)
    ap.add_argument("--n-searches", type=int, default=200)
    ap.add_argument("--n-adds", type=int, default=40)
    ap.add_argument("--skip-real-cloud", action="store_true")
    args = ap.parse_args()

    if args.worker is not None:
        assert args.db is not None and args.out is not None
        if args.worker == "race_100":
            res = _run_race_100_worker(db_path=args.db, handover_ws=args.handover_ws, trials=100)
        else:
            res = _run_lock_contention_worker(
                db_path=args.db,
                handover_ws=args.handover_ws,
                mode=args.worker,
                n_searches=args.n_searches,
                n_adds=args.n_adds,
                sleep_rounds=args.sleep_rounds,
                sim_delay_ms=args.sim_delay_ms,
            )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        return

    exp_dir = args.exp_dir.resolve()
    exp_dir.mkdir(parents=True, exist_ok=True)
    v042_src = (args.v042_src or (exp_dir / "v042_code" / "src")).resolve()
    v043_src = (REPO_ROOT / "src").resolve()
    if not (v042_src / "mr_mem_aml" / "truespan" / "service.py").is_file():
        raise SystemExit(f"v0.4.2 baseline src not found at {v042_src}")

    master_db = exp_dir / "master_1061_wal.sqlite"
    print("Building master 1,061-block SQLite WAL store...", flush=True)
    master_info = _build_master_wal(args.handover_ws, master_db)
    print(f"Master WAL ready: {master_info}", flush=True)

    def _fresh_db(name: str) -> Path:
        dst = exp_dir / f"exp1_{name}.sqlite"
        for suf in ("", "-wal", "-shm"):
            p = Path(str(dst) + suf)
            if p.exists():
                p.unlink()
        shutil.copy2(master_db, dst)
        return dst

    summary: dict[str, Any] = {
        "master_store": master_info,
        "arms": {},
    }

    for label, src_p in (("v042_before", v042_src), ("v043_after", v043_src)):
        print(f"\n--- Running sim_800ms_x10 [{label}] ---", flush=True)
        r_sim = _invoke_worker(
            src_path=src_p,
            arm_kind="sim_800ms_x10",
            db_path=_fresh_db(f"sim_{label}"),
            handover_ws=args.handover_ws,
            out_json=exp_dir / f"exp1_sim_{label}.json",
            sleep_rounds=10,
            sim_delay_ms=800,
            n_searches=200,
            n_adds=40,
        )
        summary["arms"][f"sim_800ms_x10_{label}"] = r_sim
        print(
            f"[{label} sim] search P50={r_sim['search_latency']['p50_ms']}ms "
            f"P95={r_sim['search_latency']['p95_ms']}ms Max={r_sim['search_latency']['max_ms']}ms | "
            f"add P50={r_sim['add_latency']['p50_ms']}ms P95={r_sim['add_latency']['p95_ms']}ms "
            f"Max={r_sim['add_latency']['max_ms']}ms | errs={r_sim['errors_total']} "
            f"locked={r_sim['db_locked_errors']} integrity_ok={r_sim['integrity_all_zero']}",
            flush=True,
        )

        if not args.skip_real_cloud:
            print(f"--- Running real_cloud_llm [{label}] ---", flush=True)
            r_cloud = _invoke_worker(
                src_path=src_p,
                arm_kind="real_cloud_llm",
                db_path=_fresh_db(f"cloud_{label}"),
                handover_ws=args.handover_ws,
                out_json=exp_dir / f"exp1_cloud_{label}.json",
                sleep_rounds=3,
                sim_delay_ms=0,
                n_searches=200,
                n_adds=40,
            )
            summary["arms"][f"real_cloud_llm_{label}"] = r_cloud
            print(
                f"[{label} cloud] search P50={r_cloud['search_latency']['p50_ms']}ms "
                f"P95={r_cloud['search_latency']['p95_ms']}ms Max={r_cloud['search_latency']['max_ms']}ms | "
                f"add P50={r_cloud['add_latency']['p50_ms']}ms P95={r_cloud['add_latency']['p95_ms']}ms "
                f"Max={r_cloud['add_latency']['max_ms']}ms | errs={r_cloud['errors_total']} "
                f"locked={r_cloud['db_locked_errors']} integrity_ok={r_cloud['integrity_all_zero']}",
                flush=True,
            )

        print(f"--- Running race_100 [{label}] ---", flush=True)
        r_race = _invoke_worker(
            src_path=src_p,
            arm_kind="race_100",
            db_path=_fresh_db(f"race_{label}"),
            handover_ws=args.handover_ws,
            out_json=exp_dir / f"exp1_race_{label}.json",
        )
        summary["arms"][f"race_100_{label}"] = r_race
        print(
            f"[{label} race_100] invalidated={r_race['invalidated_by_support_count']}/100 "
            f"stale_leaks={r_race['stale_consumed_leaks']}/100 errs={r_race['errors_total']} "
            f"integrity_ok={r_race['integrity_all_zero']}",
            flush=True,
        )

    out_path = args.out or (exp_dir / "exp1_concurrency_stress_summary.json")
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved Experiment 1 summary -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
