"""Regression tests for MR-Mem v0.4.3 lock split, consume H1 race fix, and inline telemetry."""

from __future__ import annotations

import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from mr_mem_aml.truespan.inspiration_trigger import (
    TRIGGER_CROSS_DOMAIN,
    InspirationRecord,
    compute_pairwise_root_signature,
    sanitize_inspiration_content,
)
from mr_mem_aml.truespan.service import TrueSpanV41Service
from mr_mem_aml.truespan.stretch import (
    SQLiteStretchStore,
    Stretch,
    StretchLink,
)
from mr_mem_aml.truespan.tenant_pool import TenantTrueSpanPool


def _seed_block(
    svc: TrueSpanV41Service,
    *,
    req_id: str,
    session_id: str,
    content: str,
    summary: str,
    ts: str = "2026-09-01T10:00:00Z",
    updates: list[str] | None = None,
    forgets: list[str] | None = None,
) -> dict[str, Any]:
    item: dict[str, Any] = {
        "action": "forgets" if forgets else ("updates" if updates else "new"),
        "anchors": ["user"],
        "text": summary,
    }
    if updates:
        item["updates"] = updates
    if forgets:
        item["forgets"] = forgets
    return svc.add(
        {
            "request_id": req_id,
            "session_id": session_id,
            "messages": [
                {
                    "role": "user",
                    "speaker": "User",
                    "timestamp": ts,
                    "content": content,
                }
            ],
            "inline_proposal": {"v": 1, "items": [item]},
        }
    )


def test_lock_split_online_compile_does_not_block_search(tmp_path: Path) -> None:
    """Slow cloud compile_fn inside add() must not block concurrent search() calls."""
    compile_entered = threading.Event()
    release_compile = threading.Event()

    def slow_compiler(prompt: str) -> str:
        compile_entered.set()
        release_compile.wait(timeout=5.0)
        sids = re.findall(r"M\d+\.\d+", prompt)
        sid = sids[-1] if sids else "M1.0"
        return (
            "ANALYSIS:\n"
            f"{sid} -> B1 | slow compile test\n\n"
            "JSON:\n"
            '[{"id":"B1","text":"用户补充说明采用分层日志切分与异步归档策略以降低写放大",'
            '"standing":false,"facets":["storage"],"after":[],"updates":[],"forgets":[],"contradicts":[]}]'
        )

    svc = TrueSpanV41Service(
        sqlite_path=tmp_path / "lock_compile.sqlite",
        compile_profile="work",
        compile_fn=slow_compiler,
    )
    assert hasattr(svc, "_state_lock")
    assert hasattr(svc, "_compile_lock")
    assert hasattr(svc, "_sleep_lock")

    _seed_block(
        svc,
        req_id="seed-1",
        session_id="s1",
        content="主网关采用 SQLite WAL 模式并开启只读容器保护与独立审计链。",
        summary="主网关采用 SQLite WAL 模式并开启只读容器保护与独立审计链",
    )

    add_result: dict[str, Any] = {}
    add_err: list[BaseException] = []

    def _run_slow_add() -> None:
        try:
            res = svc.add(
                {
                    "request_id": "slow-llm-1",
                    "session_id": "s2",
                    "messages": [
                        {
                            "role": "user",
                            "speaker": "User",
                            "timestamp": "2026-09-02T10:00:00Z",
                            "content": "决定改为分层日志切分与异步归档策略，防止单文件刷写放大。",
                        }
                    ],
                }
            )
            add_result.update(res)
        except BaseException as exc:  # noqa: BLE001 - capture worker thread failure
            add_err.append(exc)

    t = threading.Thread(target=_run_slow_add, daemon=True)
    t.start()
    assert compile_entered.wait(timeout=3.0), "slow compiler was not entered"

    # While add() is blocked inside slow_compiler, search() must execute immediately
    t0 = time.perf_counter()
    sres = svc.search({"query": "SQLite WAL 只读容器保护"})
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert sres["summaries"], "search should return seeded summary while add() LLM is in flight"
    assert elapsed_ms < 200.0, f"search blocked by compile LLM ({elapsed_ms:.1f}ms)"

    release_compile.set()
    t.join(timeout=5.0)
    assert not add_err, f"slow add failed: {add_err}"
    assert add_result.get("compiler_used") == "online_llm"
    assert add_result.get("compiler_llm_calls") == 1
    assert all(v == 0 for v in svc.repo.verify_integrity().values())


def test_lock_split_sleep_discovery_concurrent_search_add_optimistic_h1(
    tmp_path: Path,
) -> None:
    """Slow sleep(discover_inspirations=True) never blocks search/add and drops stale H1 items."""
    llm_entered = threading.Event()
    release_llm = threading.Event()

    def slow_interpreter(prompt: str) -> str:
        llm_entered.set()
        release_llm.wait(timeout=5.0)
        return json.dumps(
            [
                {
                    "cand_id": "C1",
                    "verdict": "ACCEPT",
                    "content": "两处跨会话排障显示同类代理探针偏差，建议核查底层回执校验守卫。",
                    "reason": "structural isomorphism",
                }
            ],
            ensure_ascii=False,
        )

    svc = TrueSpanV41Service(
        sqlite_path=tmp_path / "lock_sleep.sqlite",
        compile_profile="work",
        compile_fn=slow_interpreter,
    )
    r1 = _seed_block(
        svc,
        req_id="sb-1",
        session_id="sess-A",
        content="确认北岸网关健康检查表层探针与真实队列积压状态脱节，导致告警静默漏报。",
        summary="确认北岸网关表层探针与真实队列状态脱节引发告警漏报",
        ts="2026-09-01T10:00:00Z",
    )
    r2 = _seed_block(
        svc,
        req_id="sb-2",
        session_id="sess-B",
        content="确认青屿批处理任务表层状态码正常但实际下游消费中断，补建独立回执对账守卫。",
        summary="确认青屿批处理任务表层状态失真并补建独立回执对账守卫",
        ts="2026-09-05T10:00:00Z",
    )
    sb1 = r1["touched_ids"][0]
    sb2 = r2["touched_ids"][0]

    # Seed two pre-extracted process-bearing stretches + high-confidence SURFACE2_ANALOGY link
    stretch_repo = SQLiteStretchStore(svc.sqlite_path)
    st_a = Stretch(
        stretch_id="ST_A",
        head_sb_id=sb1,
        tail_sb_id=sb1,
        member_sb_ids=(sb1,),
        session_ids=("sess-A",),
        occurred_start="2026-09-01T10:00:00Z",
        occurred_end="2026-09-01T10:00:00Z",
        known_at="2026-09-01T10:00:00Z",
        is_closed=True,
        is_process_bearing=True,
        stretch_summary="网关表层探针失真导致漏报并改用独立回执审计",
        arc_type="SILENT_BLINDSPOT",
        operator_tags=("PROXY_STATE_DIVERGENCE",),
        slot_expectation="表层探针反映真实状态",
        slot_rupture="表层探针与真实积压状态脱节",
        slot_diagnosis="代理探针未穿透下游消费端",
        slot_operator="增设独立回执对账守卫",
        stretch_sha256="sha_st_a_001",
    )
    st_b = Stretch(
        stretch_id="ST_B",
        head_sb_id=sb2,
        tail_sb_id=sb2,
        member_sb_ids=(sb2,),
        session_ids=("sess-B",),
        occurred_start="2026-09-05T10:00:00Z",
        occurred_end="2026-09-05T10:00:00Z",
        known_at="2026-09-05T10:00:00Z",
        is_closed=True,
        is_process_bearing=True,
        stretch_summary="批处理表层状态码失真并建立独立回执校验",
        arc_type="SILENT_BLINDSPOT",
        operator_tags=("PROXY_STATE_DIVERGENCE",),
        slot_expectation="状态码正常即下游成功",
        slot_rupture="下游消费静默中断未被状态码捕获",
        slot_diagnosis="单一代理状态位掩盖消费异常",
        slot_operator="引入下游独立回执对账守卫",
        stretch_sha256="sha_st_b_002",
    )
    stretch_repo.upsert_stretches([st_a, st_b])
    stretch_repo.upsert_stretch_links(
        [
            StretchLink(
                link_id="SL_001",
                link_kind="SURFACE2_ANALOGY",
                stretch_a_id="ST_A",
                stretch_b_id="ST_B",
                confidence=0.92,
                rationale="两处均因表层代理探针掩盖真实状态并通过独立回执对账修复",
                derived_known_at="2026-09-05T10:00:00Z",
            )
        ]
    )

    sleep_out: dict[str, Any] = {}
    sleep_err: list[BaseException] = []

    def _run_sleep() -> None:
        try:
            sleep_out.update(
                svc.sleep({"discover_inspirations": True, "inspiration_mode": "dream"})
            )
        except BaseException as exc:  # noqa: BLE001 - capture worker thread failure
            sleep_err.append(exc)

    t = threading.Thread(target=_run_sleep, daemon=True)
    t.start()
    assert llm_entered.wait(timeout=5.0), "sleep interpreter LLM was not reached"

    # Concurrent search() succeeds immediately while sleep LLM is in flight
    t0 = time.perf_counter()
    sres = svc.search({"query": "北岸网关 表层探针"})
    search_ms = (time.perf_counter() - t0) * 1000.0
    assert sres["summaries"]
    assert search_ms < 200.0, f"search blocked by sleep LLM ({search_ms:.1f}ms)"

    # Concurrent add(forgets) commits immediately while sleep LLM is in flight, sealing sb1
    t1 = time.perf_counter()
    fres = _seed_block(
        svc,
        req_id="forget-sb1",
        session_id="sess-C",
        content="请彻底遗忘北岸网关表层探针那条旧记录，不再保留。",
        summary="用户要求彻底遗忘北岸网关表层探针旧记录",
        ts="2026-09-06T10:00:00Z",
        forgets=[sb1],
    )
    add_ms = (time.perf_counter() - t1) * 1000.0
    assert fres["status"] == "committed"
    assert add_ms < 250.0, f"add(forgets) blocked by sleep LLM ({add_ms:.1f}ms)"

    # Release sleep LLM: optimistic H1 revalidation must drop the stale candidate
    release_llm.set()
    t.join(timeout=5.0)
    assert not sleep_err, f"sleep failed: {sleep_err}"
    insp_rep = sleep_out["inspiration_report"]
    assert insp_rep["discovered_materials"] == 0
    assert insp_rep["stale_support_dropped"] >= 1
    assert insp_rep["pending_materials"] == 0
    assert svc.get_inspiration_store().list_materials(statuses=("PENDING",)) == []
    assert all(v == 0 for v in svc.repo.verify_integrity().values())


def test_search_decision_filter_runs_concurrently_outside_state_lock(tmp_path: Path) -> None:
    """Multiple concurrent search() calls with a slow decision_filter execute in parallel."""

    class _SlowDecisionFilter:
        def filter_readout(self, **kwargs: Any) -> dict[str, Any]:
            time.sleep(0.18)
            return {
                "summaries": kwargs["summaries"],
                "spans": kwargs["spans"],
                "conflict_pairs": kwargs["conflict_pairs"],
                "abstained": False,
                "meta": {"mode": "always", "mock": True},
            }

        def health(self) -> dict[str, Any]:
            return {"configured": True, "status": "ok", "mode": "always"}

    svc = TrueSpanV41Service(
        sqlite_path=tmp_path / "parallel_search.sqlite",
        compile_profile="work",
        decision_filter=_SlowDecisionFilter(),  # type: ignore[arg-type]
    )
    _seed_block(
        svc,
        req_id="ps-1",
        session_id="s1",
        content="确认核心服务并发读写使用细粒度状态锁并释放外部网络请求。",
        summary="确认核心服务并发读写使用细粒度状态锁并释放外部网络请求",
    )

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(svc.search, {"query": "核心服务 细粒度状态锁"}) for _ in range(4)]
        results = [f.result(timeout=5.0) for f in futs]
    wall_s = time.perf_counter() - t0
    assert all(len(r["summaries"]) >= 1 for r in results)
    # 4 * 0.18s = 0.72s if serialized; parallel execution must finish well under 0.55s
    assert wall_s < 0.55, f"concurrent search() calls appeared serialized ({wall_s:.3f}s)"


def test_consume_for_wake_check_then_act_race_forgets_and_updates(tmp_path: Path) -> None:
    """reserve_next -> concurrent forgets/updates -> consume_for_wake rejects stale support."""
    svc = TrueSpanV41Service(sqlite_path=tmp_path / "race_consume.sqlite", compile_profile="work")
    r1 = _seed_block(
        svc,
        req_id="r1",
        session_id="s1",
        content="项目采用双机热备方案，主节点部署在青屿机房。",
        summary="项目采用双机热备方案并部署主节点于青屿机房",
        ts="2026-09-01T10:00:00Z",
    )
    r2 = _seed_block(
        svc,
        req_id="r2",
        session_id="s2",
        content="项目备份频率定为每周五晚执行全量快照。",
        summary="项目备份频率定为每周五晚执行全量快照",
        ts="2026-09-02T10:00:00Z",
    )
    sb1 = r1["touched_ids"][0]
    sb2 = r2["touched_ids"][0]
    insp_store = svc.get_inspiration_store()

    # Case A: forgets race
    insp_store.insert_material(
        InspirationRecord(
            material_id="insp_race_forgets",
            pair_sig=compute_pairwise_root_signature(TRIGGER_CROSS_DOMAIN, sb1, sb1),
            trigger_kind=TRIGGER_CROSS_DOMAIN,
            content=sanitize_inspiration_content("青屿机房双机热备配置与历史切换演练存在相似边界。"),
            support_sb_ids=(sb1,),
            created_at="2026-09-03T00:00:00Z",
            expires_at="2099-12-31T23:59:59Z",
            status="PENDING",
            priority_score=0.95,
        )
    )
    res_r1 = svc.reserve_inspiration({"wake_id": "wake-forgets-1"})
    assert res_r1["material"] is not None
    assert res_r1["material"]["material_id"] == "insp_race_forgets"

    # Concurrent forgets seals sb1 before consume_for_wake
    _seed_block(
        svc,
        req_id="r3-forget",
        session_id="s3",
        content="请忘记之前关于青屿机房双机热备的部署记录。",
        summary="用户要求遗忘青屿机房双机热备部署记录",
        ts="2026-09-04T10:00:00Z",
        forgets=[sb1],
    )
    cons_a = svc.consume_inspiration({"wake_id": "wake-forgets-1"})
    assert cons_a["ok"] is True
    assert cons_a["consumed"] is False
    assert cons_a["invalidated_by_support"] is True
    assert cons_a["material_id"] is None
    assert cons_a["status"] == "INVALIDATED_BY_SUPPORT"
    rec_a = insp_store.get_material("insp_race_forgets")
    assert rec_a is not None and rec_a.status == "INVALIDATED_BY_SUPPORT"
    assert insp_store.load_rejected_sigs() == set()

    # Case B: updates supersession race
    insp_store.insert_material(
        InspirationRecord(
            material_id="insp_race_updates",
            pair_sig=compute_pairwise_root_signature(TRIGGER_CROSS_DOMAIN, sb2, sb2),
            trigger_kind=TRIGGER_CROSS_DOMAIN,
            content=sanitize_inspiration_content("每周五全量快照窗口可能与夜间归档重叠，建议核查。"),
            support_sb_ids=(sb2,),
            created_at="2026-09-05T00:00:00Z",
            expires_at="2099-12-31T23:59:59Z",
            status="PENDING",
            priority_score=0.92,
        )
    )
    res_r2 = svc.reserve_inspiration({"wake_id": "wake-updates-1"})
    assert res_r2["material"] is not None
    assert res_r2["material"]["material_id"] == "insp_race_updates"

    # Concurrent updates supersedes sb2 before verify_only / consume
    _seed_block(
        svc,
        req_id="r4-update",
        session_id="s4",
        content="备份频率已改为每日凌晨增量快照加周末校验，不再采用每周五全量快照。",
        summary="备份策略更新为每日凌晨增量快照并取代每周五全量方案",
        ts="2026-09-06T10:00:00Z",
        updates=[sb2],
    )
    verify_b = svc.consume_inspiration({"wake_id": "wake-updates-1", "verify_only": True})
    assert verify_b["consumed"] is False
    assert verify_b["invalidated_by_support"] is True
    assert verify_b["status"] == "INVALIDATED_BY_SUPPORT"
    rec_b = insp_store.get_material("insp_race_updates")
    assert rec_b is not None and rec_b.status == "INVALIDATED_BY_SUPPORT"


def test_health_exposes_inline_proposal_telemetry_shared_and_per_user(tmp_path: Path) -> None:
    """GET /health telemetry.inline_proposal tracks fast_path, auto_repair, and fallback counts."""
    pool = TenantTrueSpanPool(
        data_dir=tmp_path / "pool_telem",
        tenant_isolation="per_user",
        compile_profile="work",
    )
    try:
        # 1. Fast-path admission
        pool.add(
            {
                "user_id": "u1",
                "request_id": "t-fast",
                "session_id": "s1",
                "messages": [
                    {
                        "role": "user",
                        "content": "决定启用独立审计账本并开启细粒度并发锁。",
                        "timestamp": "2026-09-01T10:00:00Z",
                    }
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "new",
                            "anchors": ["user"],
                            "text": "决定启用独立审计账本并开启细粒度并发锁",
                        }
                    ],
                },
            }
        )
        # 2. Auto-repair admission (forbidden decimal/line/latency literals scrubbed)
        pool.add(
            {
                "user_id": "u1",
                "request_id": "t-repair",
                "session_id": "s1",
                "compile_profile": "work",
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "复盘模块 signal_filter.py L746 处夏普仅 0.42 "
                            "且耗时 450ms 的失败归因。"
                        ),
                        "timestamp": "2026-09-01T10:05:00Z",
                    }
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "new",
                            "anchors": ["user"],
                            "text": (
                                "复盘模块 signal_filter.py L746 处夏普仅 0.42 "
                                "且耗时 450ms 的失败归因"
                            ),
                        }
                    ],
                },
            }
        )
        # 3. Fallback: no_inline_proposal
        pool.add(
            {
                "user_id": "u1",
                "request_id": "t-no-prop",
                "session_id": "s1",
                "messages": [
                    {
                        "role": "user",
                        "content": "同步开启只读挂载与容器权限收窄。",
                        "timestamp": "2026-09-01T10:10:00Z",
                    }
                ],
            }
        )
        # 4. Fallback: invalid_proposal_schema
        pool.add(
            {
                "user_id": "u1",
                "request_id": "t-bad-schema",
                "session_id": "s1",
                "messages": [
                    {
                        "role": "user",
                        "content": "新增离线镜像冷备清单与校验脚本。",
                        "timestamp": "2026-09-01T10:15:00Z",
                    }
                ],
                "inline_proposal": "{not valid json",
            }
        )
        # 5. Fallback: noop_forbidden_commit_violation
        pool.add(
            {
                "user_id": "u1",
                "request_id": "t-lazy-noop",
                "session_id": "s1",
                "messages": [
                    {
                        "role": "user",
                        "content": "把实盘归档底座压缩格式正式改成 zstd_fast 档位。",
                        "timestamp": "2026-09-01T10:20:00Z",
                    }
                ],
                "inline_proposal": {"v": 1, "action": "noop"},
            }
        )

        h = pool.health()
        assert "telemetry" in h
        ip = h["telemetry"]["inline_proposal"]
        assert ip["admitted_fast_path"] == 1
        assert ip["admitted_auto_repair"] == 1
        assert ip["fallback_total"] == 3
        reasons = ip["by_reason"]
        assert reasons["no_inline_proposal"] == 1
        assert reasons["invalid_proposal_schema"] == 1
        assert reasons["noop_forbidden_commit_violation"] == 1
        assert reasons["contract_bijection_violation"] == 0
    finally:
        pool.close()


def test_stretch_upsert_handles_same_stretch_id_with_new_sha256(tmp_path: Path) -> None:
    """Repeated incremental sleep upserts with a mutated stretch_sha256 must not fail UNIQUE."""
    from mr_mem_aml.truespan.stretch import SQLiteStretchStore, Stretch

    st_store = SQLiteStretchStore(tmp_path / "stretch_upsert.sqlite")
    st1 = Stretch(
        stretch_id="ST_0001",
        head_sb_id="N1",
        tail_sb_id="N2",
        member_sb_ids=("N1", "N2"),
        session_ids=("s1",),
        occurred_start="2026-09-01T00:00:00Z",
        occurred_end="2026-09-02T00:00:00Z",
        known_at="2026-09-02T00:00:00Z",
        is_closed=True,
        is_process_bearing=True,
        stretch_summary="v1 summary",
        stretch_sha256="sha_v1",
    )
    st2 = Stretch(
        stretch_id="ST_0001",
        head_sb_id="N1",
        tail_sb_id="N3",
        member_sb_ids=("N1", "N2", "N3"),
        session_ids=("s1",),
        occurred_start="2026-09-01T00:00:00Z",
        occurred_end="2026-09-03T00:00:00Z",
        known_at="2026-09-03T00:00:00Z",
        is_closed=True,
        is_process_bearing=True,
        stretch_summary="v2 summary",
        stretch_sha256="sha_v2",
    )
    st_store.upsert_stretches([st1], replace_all=False)
    st_store.upsert_stretches([st2], replace_all=False)
    loaded = st_store.load_stretches()
    assert len(loaded) == 1
    assert loaded[0].stretch_sha256 == "sha_v2"
    assert loaded[0].tail_sb_id == "N3"


def test_bm25_inverted_index_replace_doc_exact_parity() -> None:
    """Inverted-index SimpleBM25 and SaturatedBM25 stay exact after append and replace_doc."""
    import numpy as np

    from mr_mem_aml.truespan.engine import SaturatedBM25, SimpleBM25

    docs = [
        "部署服务到香港节点并开启本地 WAL 归档",
        "例行巡检确认集群磁盘和内存均处于正常范围",
        "将生产排程窗口迁移至周三晚间低峰时段",
    ]
    bm = SimpleBM25(docs)
    sbm = SaturatedBM25(docs)
    bm.replace_doc(1, "新增东京灾备节点并启用独立回执守卫校验")
    sbm.replace_doc(1, "新增东京灾备节点并启用独立回执守卫校验")
    docs_after = [docs[0], "新增东京灾备节点并启用独立回执守卫校验", docs[2]]

    bm_fresh = SimpleBM25(docs_after)
    sbm_fresh = SaturatedBM25(docs_after)
    for q in ("东京 灾备 回执守卫", "例行巡检 磁盘", "香港 WAL 归档"):
        assert np.array_equal(bm.score(q), bm_fresh.score(q))
        assert np.array_equal(sbm.raw_score(q), sbm_fresh.raw_score(q))
