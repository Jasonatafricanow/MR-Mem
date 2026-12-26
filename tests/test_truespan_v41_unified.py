"""Unit and integration tests for TrueSpan v4.1 Unified + Stage D in MR-Mem."""

from __future__ import annotations

import io
import json
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mr_mem.client import MrMemClient
from mr_mem.contracts import (
    PROFILE_POLICIES,
    CompileProfile,
    resolve_scope_compile_profile,
)
from mr_mem.mcp_server import MrMemMcpServer, _EmbeddedBackend, _RemoteBackend
from mr_mem_aml.config import RuntimeConfig
from mr_mem_aml.runtime import MemoryRuntime
from mr_mem_aml.server import RuntimeHost, build_server
from mr_mem_aml.truespan import (
    BitemporalA4RRuntime,
    BitemporalBlock,
    CompiledSB,
    DynamicSessionRuntime,
    FastLibraryBuilder,
    Span,
    TrueSpanReadout,
    TrueSpanStore,
    close_orphan_assistant_evidence,
    compute_whitened_null_z,
    local_ngram_encode,
    parse_and_lock_window,
    presegment_messages,
)


def _run_mcp_stdio(server: MrMemMcpServer, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    stdin = io.StringIO("\n".join(json.dumps(m, ensure_ascii=False) for m in messages) + "\n")
    stdout = io.StringIO()
    assert server.serve_stdio(stdin, stdout) == 0
    return [json.loads(line) for line in stdout.getvalue().splitlines() if line.strip()]


def test_compile_profile_default_legacy_and_v41_atomic_16_span_ceiling() -> None:
    pol_default = resolve_scope_compile_profile(user_id="plain_user")
    assert pol_default.profile is CompileProfile.LEGACY
    assert pol_default is PROFILE_POLICIES[CompileProfile.LEGACY]

    pol_work = resolve_scope_compile_profile(
        user_id="work:quant",
        scope_compile_profiles={"work:*": "work", "companion:*": "companion"},
    )
    assert pol_work.profile is CompileProfile.WORK
    assert pol_work.force_raw_base_fallback is True

    pol_comp = resolve_scope_compile_profile(
        user_id="companion:life",
        scope_compile_profiles={"work:*": "work", "companion:*": "companion"},
    )
    assert pol_comp.profile is CompileProfile.COMPANION
    assert pol_comp.force_raw_base_fallback is True

    # Forward Immutable SB contract removes the <= 16 spans/SB hard ceiling (17+ spans pass)
    msgs_17 = [
        {
            "session_id": "S1",
            "role": "user" if k % 2 == 0 else "assistant",
            "content": f"排查量化服务模块 alpha_step_{k} 运行状态与日志检查记录",
        }
        for k in range(17)
    ]
    spans_17 = presegment_messages(msgs_17)
    sids_17 = ", ".join(sp.span_id for sp in spans_17[:17])
    raw_17 = (
        f"ANALYSIS:\n{sids_17} -> B1 | multi-span coherent walk-through\n\nJSON:\n"
        '[{"id": "B1", "text": "排查量化服务模块运行状态与日志检查记录汇总", '
        '"standing": false, "facets": [], "after": [], "updates": [], "forgets": []}]\n'
    )
    compiled_17, _ = parse_and_lock_window(
        raw_17, spans_17, compile_profile="work", atomic_truespan=True
    )
    assert len(compiled_17) == 1
    assert len(compiled_17[0].spans) == 17

    # 16 bound spans (leaving 1 assistant span SKIP so assistant ratio = 7/8 <= 0.95) passes
    sids_16 = ", ".join(sp.span_id for sp in spans_17[:15] + [spans_17[16]])
    raw_16 = (
        f"ANALYSIS:\n{sids_16} -> B1 | within v4.1 atomic ceiling\n"
        f"{spans_17[15].span_id} -> SKIP | routine boilerplate\n\nJSON:\n"
        '[{"id": "B1", "text": "排查量化服务模块运行状态与日志检查记录汇总", '
        '"standing": false, "facets": [], "after": [], "updates": [], "forgets": []}]\n'
    )
    compiled, _ = parse_and_lock_window(
        raw_16, spans_17, compile_profile="work", atomic_truespan=True
    )
    assert len(compiled) == 1
    assert len(compiled[0].spans) == 16


def test_orphan_assistant_closure_shared_root_guard_and_zero_tombstone_leak() -> None:
    # Shared root prompt M1.1 is bound to BOTH B1 and B2.
    # M3.1 is an unbound intermediate empirical assistant span belonging to B1.
    # M4.1 is a tool_call header, M5.1 is explicit SKIP/NOOP, M6.1 is forgotten, M7.1 is its ack.
    spans = [
        Span(
            "M1.1",
            "M1",
            1,
            1,
            "S1",
            "user",
            "User",
            "2026-09-02",
            "prose",
            "今天两件事：先排查 northshore_quant 的 quant_experiments 目录，再看看 cron 调度。",
        ),
        Span(
            "M2.1",
            "M2",
            2,
            1,
            "S1",
            "assistant",
            "Assistant",
            "2026-09-02",
            "prose",
            "检查 northshore_quant 服务接口 /internal/v1/research/runs 返回空列表。",
        ),
        Span(
            "M3.1",
            "M3",
            3,
            1,
            "S1",
            "assistant",
            "Assistant",
            "2026-09-02",
            "prose",
            "中间排查 northshore_quant 容器 /app/data/ 仅有 quant_control.db "
            "缺失 quant_experiments 目录。",
        ),
        Span(
            "M4.1",
            "M4",
            4,
            1,
            "S1",
            "assistant",
            "Assistant",
            "2026-09-02",
            "prose",
            "<|tool_call|> ls /app/data/quant_experiments northshore_quant",
        ),
        Span(
            "M5.1",
            "M5",
            5,
            1,
            "S1",
            "assistant",
            "Assistant",
            "2026-09-02",
            "prose",
            "northshore_quant 显式跳过冗余回显 /app/data/quant_experiments 120ms。",
        ),
        Span(
            "M6.1",
            "M6",
            6,
            1,
            "S1",
            "assistant",
            "Assistant",
            "2026-09-02",
            "prose",
            "最终定位 northshore_quant NAS 迁移遗漏 "
            "/srv/example/quant_experiments 目录。",
        ),
        Span(
            "M7.1",
            "M7",
            7,
            1,
            "S1",
            "user",
            "User",
            "2026-09-02",
            "prose",
            "继续检查 cron_scheduler 心跳任务状态。",
        ),
        Span(
            "M8.1",
            "M8",
            8,
            1,
            "S1",
            "assistant",
            "Assistant",
            "2026-09-02",
            "prose",
            "cron_scheduler 任务表 /etc/cron_scheduler.conf 配置加载完成。",
        ),
        Span(
            "M9.1",
            "M9",
            9,
            1,
            "S1",
            "user",
            "User",
            "2026-09-02",
            "prose",
            "临时记一个测试密钥 /tmp/secret_vault_991，立刻作废忘掉它。",
        ),
        Span(
            "M10.1",
            "M10",
            10,
            1,
            "S1",
            "assistant",
            "Assistant",
            "2026-09-02",
            "prose",
            "已封存并忽略 /tmp/secret_vault_991 密钥路径。",
        ),
    ]
    sbs = [
        CompiledSB(
            "B1",
            "S1",
            ["M1.1", "M2.1", "M6.1"],
            "排查 northshore_quant 研究接口返回空根因：容器 data 目录缺失 quant_experiments",
            facets=["量化数据管线"],
        ),
        CompiledSB(
            "B2",
            "S1",
            ["M1.1", "M7.1", "M8.1"],
            "检查 cron_scheduler 心跳调度配置并确认加载完成",
            facets=["定时任务"],
        ),
        CompiledSB("B3", "S1", ["M9.1"], "用户撤回临时测试密钥路径记录", forgets=["SELF"]),
    ]

    closed = close_orphan_assistant_evidence(
        spans,
        sbs,
        noop_span_ids={"M5.1"},
        domain="rd",
        min_idf_gain=1.5,
        min_cov_ratio=0.05,
    )
    # close_orphan_assistant_evidence is now a clean non-mutating backward-compatible stub
    assert closed[0].spans == ["M1.1", "M2.1", "M6.1"]
    assert "M4.1" not in closed[0].spans
    assert "M5.1" not in closed[0].spans
    assert "M10.1" not in closed[0].spans and "M10.1" not in closed[1].spans
    assert closed[2].spans == ["M9.1"]


def test_whitened_null_z_bidirectional_or_gate_star_union_and_as_of_gating() -> None:
    # Build a store with:
    # - N1..N3: Surface-3 cohort ("网关健康探针"); N3 -> N4 DAG edge must NOT cascade!
    # - N5 -> N6 (updates): superseded ancestor N5 + terminal N6
    # - N7: Stage D sibling of N6 gated by as_of (hidden when full_sb_vis[6] == 0)
    # - N8 (forgotten via N9) + unbound empirical span M10.1 + NOOP span M11.1
    # - N10..N15: neutral background blocks for stable corpus null distribution
    spans = [
        Span(
            "M1.1",
            "M1",
            1,
            1,
            "S1",
            "user",
            "U",
            "2026-08-01T00:00:00Z",
            "prose",
            "网关健康探针巡检 alpha_probe 记录。",
        ),
        Span(
            "M2.1",
            "M2",
            2,
            1,
            "S2",
            "user",
            "U",
            "2026-08-02T00:00:00Z",
            "prose",
            "网关健康探针巡检 beta_probe 记录。",
        ),
        Span(
            "M3.1",
            "M3",
            3,
            1,
            "S3",
            "user",
            "U",
            "2026-08-03T00:00:00Z",
            "prose",
            "网关健康探针巡检 gamma_probe 记录。",
        ),
        Span(
            "M4.1",
            "M4",
            4,
            1,
            "S3",
            "user",
            "U",
            "2026-08-04T00:00:00Z",
            "prose",
            "独立磁盘清理任务 disk_vacuum_job 归档完成。",
        ),
        Span(
            "M5.1",
            "M5",
            5,
            1,
            "S4",
            "user",
            "U",
            "2026-08-05T00:00:00Z",
            "prose",
            "早期选用 legacy_pool_driver 连接池因阻塞被证伪。",
        ),
        Span(
            "M6.1",
            "M6",
            6,
            1,
            "S4",
            "user",
            "U",
            "2026-08-06T00:00:00Z",
            "prose",
            "改为 single_writer_wal_queue 替代连接池方案。",
        ),
        Span(
            "M7.1",
            "M7",
            7,
            1,
            "S5",
            "user",
            "U",
            "2026-08-10T00:00:00Z",
            "prose",
            "后续复盘 single_writer_wal_queue 在高并发下的稳定表现。",
        ),
        Span(
            "M8.1",
            "M8",
            8,
            1,
            "S6",
            "user",
            "U",
            "2026-08-11T00:00:00Z",
            "prose",
            "旧凭证 SECRET_KEY_V41_9981 临时记录。",
        ),
        Span(
            "M9.1",
            "M9",
            9,
            1,
            "S6",
            "user",
            "U",
            "2026-08-12T00:00:00Z",
            "prose",
            "彻底遗忘旧凭证记录。",
        ),
        Span(
            "M10.1",
            "M10",
            10,
            1,
            "S4",
            "assistant",
            "A",
            "2026-08-06T00:01:00Z",
            "prose",
            "实测吞吐指标 ERR_UNBOUND_48291 延迟 12ms。",
        ),
        Span(
            "M11.1",
            "M11",
            11,
            1,
            "S6",
            "user",
            "U",
            "2026-08-13T00:00:00Z",
            "prose",
            "例行绿灯检查 NOOP_PING_771 正常。",
        ),
    ]
    for idx in range(12, 22):
        spans.append(
            Span(
                f"M{idx}.1",
                f"M{idx}",
                idx,
                1,
                f"SBG{idx}",
                "user",
                "U",
                f"2026-08-{idx:02d}T00:00:00Z",
                "prose",
                f"常规生活随笔记录第 {idx} 篇徒步摄影和饮食笔记。",
            )
        )

    compiled = [
        CompiledSB(
            "B1", "S1", ["M1.1"], "网关健康探针巡检 alpha_probe 记录", facets=["网关健康探针"]
        ),
        CompiledSB(
            "B2", "S2", ["M2.1"], "网关健康探针巡检 beta_probe 记录", facets=["网关健康探针"]
        ),
        CompiledSB(
            "B3", "S3", ["M3.1"], "网关健康探针巡检 gamma_probe 记录", facets=["网关健康探针"]
        ),
        CompiledSB("B4", "S3", ["M4.1"], "磁盘清理任务 disk_vacuum_job 归档完成", after=["B3"]),
        CompiledSB("B5", "S4", ["M5.1"], "早期选用 legacy_pool_driver 连接池因阻塞证伪"),
        CompiledSB(
            "B6", "S4", ["M6.1"], "切换 single_writer_wal_queue 取代旧连接池", updates=["B5"]
        ),
        CompiledSB("B7", "S5", ["M7.1"], "复盘 single_writer_wal_queue 并发稳定性"),
        CompiledSB("B8", "S6", ["M8.1"], "临时记录旧凭证"),
        CompiledSB("B9", "S6", ["M9.1"], "用户要求彻底遗忘旧凭证", forgets=["B8"]),
    ] + [
        CompiledSB(f"B{idx}", f"SBG{idx}", [f"M{idx}.1"], f"生活随笔记录第 {idx} 篇徒步饮食")
        for idx in range(12, 22)
    ]

    store = TrueSpanStore()
    store.ingest_window(spans, compiled, noop_span_ids=["M11.1"])

    ro = TrueSpanReadout(
        store,
        lambda txts: local_ngram_encode(txts, dim=512),
        domain="rd",
        compile_profile="work",
        raw_fallback=True,
    )

    # 1) Whitened null Z-score produces finite N(0, 1)-scaled scores with zero-inflated BM25
    z_test = compute_whitened_null_z(
        np.array([0.8, 0.1, -0.1, 0.0, 0.05, -0.05], dtype=np.float32),
        np.array([12.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
        np.ones(6, dtype=np.float32),
    )
    assert np.all(np.isfinite(z_test))
    assert float(z_test[0]) > 2.5

    # 2) Forward updated_by folding + historical ancestor deref + as_of gating on Stage D siblings
    id_to_bi = {b.global_id: i for i, b in enumerate(store.blocks)}
    bi_b5, bi_b6, bi_b7 = id_to_bi["N5"], id_to_bi["N6"], id_to_bi["N7"]
    stage_d_sibs = {bi_b6: {bi_b7}, bi_b7: {bi_b6}}

    vis_before_b7 = np.ones(len(store.blocks), dtype=np.float32)
    vis_before_b7[bi_b7] = 0.0
    res_before = ro.retrieve_pure_mechanism(
        "早期为什么放弃 legacy_pool_driver 连接池改用 single_writer_wal_queue",
        z_sig=2.2,
        stage_d_siblings=stage_d_sibs,
        stage_d_z=0.5,
        sb_full_visible_mask=vis_before_b7,
    )
    assert bi_b5 in res_before["sb_indices"]
    assert bi_b6 in res_before["sb_indices"]
    assert bi_b7 not in res_before["visible_note_sb_indices"]
    # Both historical ancestor M5.1 and terminal M6.1 dereferenced cleanly
    hit_sids = {store.spans[i].span_id for i in res_before["span_indices"]}
    assert "M5.1" in hit_sids and "M6.1" in hit_sids

    # 3) Unbound empirical span rescued by raw_fallback_z; forgotten & NOOP spans NEVER leak!
    res_fb = ro.retrieve_pure_mechanism("ERR_UNBOUND_48291", z_sig=3.5, raw_fallback_z=2.0)
    assert "M10.1" in {store.spans[i].span_id for i in res_fb["raw_fallback_span_indices"]}

    res_tomb = ro.retrieve_pure_mechanism("SECRET_KEY_V41_9981", z_sig=3.5, raw_fallback_z=1.0)
    assert "M8.1" not in {store.spans[i].span_id for i in res_tomb["span_indices"]}

    res_noop = ro.retrieve_pure_mechanism("NOOP_PING_771", z_sig=3.5, raw_fallback_z=1.0)
    assert "M11.1" not in {store.spans[i].span_id for i in res_noop["span_indices"]}

    # 4) Non-cascading Star-Union: Surface-3 cohort expansion for N1/N2/N3 does NOT cascade to N4
    res_s3 = ro.retrieve_pure_mechanism(
        "列出所有网关健康探针巡检记录",
        z_sig=2.0,
        z_span_or=4.0,
        z_dir_or=3.5,
        dag_hop2_z=2.1,
    )
    assert {id_to_bi["N1"], id_to_bi["N2"], id_to_bi["N3"]}.issubset(set(res_s3["sb_indices"]))
    assert id_to_bi["N4"] not in res_s3["sb_indices"]


def test_coldstart_session_isolation_seams_and_hotstart_concurrent_runtime() -> None:
    # Cold-start: concurrent wall-clock sessions are isolated by session_id
    interleaved = [
        {
            "session_id": "S_OPS",
            "role": "user",
            "content": "排查 gateway_worker 端口超时问题 " * 8,
            "timestamp": "2026-08-01T01:00:00Z",
        },
        {
            "session_id": "S_LIFE",
            "role": "user",
            "content": "今天午饭吃了牛肉面记录热量 " * 8,
            "timestamp": "2026-08-01T01:00:10Z",
        },
        {
            "session_id": "S_OPS",
            "role": "assistant",
            "content": "确认 gateway_worker 连接池泄漏 " * 8,
            "timestamp": "2026-08-01T01:00:20Z",
        },
        {
            "session_id": "S_OPS",
            "role": "user",
            "content": "第二段继续修 gateway_worker 补丁 " * 8,
            "timestamp": "2026-08-01T01:01:00Z",
        },
        {
            "session_id": "S_OPS",
            "role": "assistant",
            "content": "gateway_worker 补丁验证通过 " * 8,
            "timestamp": "2026-08-01T01:01:10Z",
        },
    ]
    digest = FastLibraryBuilder.build_skip_read_digest(interleaved)
    assert {c["session_id"] for c in digest} == {"S_OPS", "S_LIFE"}

    shards = FastLibraryBuilder.partition_parallel_shards(
        interleaved, target_shard_chars=260, isolate_sessions=True
    )
    assert len(shards) >= 3
    for sh in shards:
        assert len({sp.session_id for sp in sh}) == 1

    # Same-session seam wakeup pairs tail of S_OPS shard 1 with head of S_OPS shard 2
    ops_shards = [sh for sh in shards if sh[0].session_id == "S_OPS"]
    assert len(ops_shards) >= 2
    shards_with_blocks = [
        (
            ops_shards[0],
            [
                CompiledSB(
                    "B1",
                    "S_OPS",
                    [ops_shards[0][0].span_id],
                    "排查 gateway_worker 端口超时定位连接池泄漏",
                )
            ],
        ),
        (
            ops_shards[1],
            [
                CompiledSB(
                    "B1", "S_OPS", [ops_shards[1][0].span_id], "修复 gateway_worker 补丁并验证通过"
                )
            ],
        ),
    ]
    _, cand_pairs = FastLibraryBuilder.merge_parallel_shards(
        shards_with_blocks,
        lambda txts: local_ngram_encode(txts, dim=512),
        candidate_threshold=0.99,  # force seam-only wakeup check
        include_same_session_seams=True,
    )
    assert any(c["kind"] == "same_session_seam" for item in cand_pairs for c in item["candidates"])

    # Hot-start DynamicSessionRuntime: concurrent session_id isolation, trailing assistant guard,
    # canonical facet alias+Jaccard snap, unbounded Z-wakeup (>8 blocks), & consolidate_sleep
    rt = DynamicSessionRuntime(
        lambda txts: local_ngram_encode(txts, dim=512),
        domain="rd",
        compile_profile="work",
        wakeup_top_k=None,
        wakeup_z_sig=1.2,
        canonical_facets=["定时任务故障", "网关健康探针"],
    )
    rt.register_canonical_facets(["量化数据管线"], alias_map={"Cron调度异常": "定时任务故障"})

    # Ingest 26 blocks (> 24 threshold so whitened Z-wakeup activates!):
    # 10 blocks about gateway_probe_v41 + 16 background blocks across interleaved sessions
    for k in range(1, 27):
        if k <= 10:
            sid = f"S_GATE_{k % 2}"
            u_txt = f"排查 gateway_probe_v41 端口超时故障批次_{k} 配置项"
            a_txt = f"发现 gateway_probe_v41 节点_{k} 配置文件 /etc/gw_{k}.conf 耗时 180ms"
            sb_txt = f"排查 gateway_probe_v41 端口超时故障批次_{k}"
            fc = "网关健康探针"
        else:
            sid = "S_QUANT" if k % 2 == 0 else "S_LIFE"
            u_txt = f"处理背景事务 topic_bg_{k} 常规计划记录"
            a_txt = f"记录背景事务 topic_bg_{k} 进度说明"
            sb_txt = f"处理背景事务 topic_bg_{k} 常规计划"
            fc = "Cron调度异常" if sid == "S_QUANT" else ""

        prep = rt.prepare_micro_window(
            [
                {
                    "session_id": sid,
                    "role": "user",
                    "timestamp": f"2026-09-{k:02d}T10:00:00Z",
                    "content": u_txt,
                },
                {
                    "session_id": sid,
                    "role": "assistant",
                    "timestamp": f"2026-09-{k:02d}T10:00:30Z",
                    "content": a_txt,
                },
            ]
        )
        # Session isolation: OPEN_FRONTIER only ever contains blocks from the active session_id
        for fid in prep["frontier_ids"]:
            assert rt.store.block_by_id[fid].session_id == sid
        u_sid = prep["spans"][0].span_id
        payload = [
            {
                "id": "B1",
                "text": sb_txt,
                "standing": False,
                "facets": [fc] if fc else [],
                "after": [],
                "updates": [],
                "forgets": [],
            }
        ]
        raw = f"ANALYSIS:\n{u_sid} -> B1 | log\n\nJSON:\n{json.dumps(payload, ensure_ascii=False)}"
        rt.commit_micro_window(prep, raw)

    # Trailing unconfirmed assistant spans stay isolated per session_id
    assert len(rt._open_frontier_blocks("S_GATE_0")[1]) >= 1
    assert len(rt._open_frontier_blocks("S_QUANT")[1]) >= 1
    assert len(rt._pending_frontier_spans("S_GATE_0")) >= 1
    assert all(sp.session_id == "S_GATE_0" for sp in rt._pending_frontier_spans("S_GATE_0"))

    # Canonical facet alias snapped 'Cron调度异常' -> '定时任务故障'
    quant_sbs = [b for b in rt.store.blocks if b.session_id == "S_QUANT"]
    assert quant_sbs and all("定时任务故障" in b.facets for b in quant_sbs)

    # Unbounded whitened-Z wakeup on >=24-block store wakes >8 blocks when wakeup_top_k=None!
    prep_query = rt.prepare_micro_window(
        [
            {
                "session_id": "S_SUMMARY",
                "role": "user",
                "timestamp": "2026-09-29T10:00:00Z",
                "content": "汇总全部 gateway_probe_v41 端口超时故障批次配置记录",
            }
        ]
    )
    assert len(prep_query["woken_ids"]) >= 9

    # Zero-LLM Stage D sleep consolidation runs cleanly
    sleep_rep = rt.consolidate_sleep(auto_wire_high_conf_after=False)
    assert sleep_rep["consolidated_to_sb_idx"] == len(rt.store.blocks)
    assert "mature_lines" in sleep_rep


def test_bitemporal_a4r_wedge_and_mcp_client_consolidate_sleep_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Direct Stage D BitemporalA4RRuntime check
    blks = [
        BitemporalBlock(
            "T_MID",
            "动量突破因子流动性收缩滑点回撤降仓",
            domain="trading",
            occurred_start="2026-07-15T00:00:00Z",
            known_at="2026-07-15T00:00:00Z",
        ),
        BitemporalBlock(
            "T_END",
            "动量突破因子保留换手率流动性约束重算仓位",
            domain="trading",
            occurred_start="2026-08-15T00:00:00Z",
            known_at="2026-08-15T00:00:00Z",
        ),
        BitemporalBlock(
            "T_WEDGE",
            "事后复盘查明五月底动量突破因子上线删去了流动性条件",
            domain="trading",
            occurred_start="2026-05-28T00:00:00Z",
            known_at="2026-09-04T00:00:00Z",
        ),
    ]
    a4r = BitemporalA4RRuntime(lambda txts: local_ngram_encode(txts, dim=512))
    a4r.add_blocks(blks)
    snap_aug = a4r.snapshot_at("2026-08-20T00:00:00Z")
    assert "T_WEDGE" not in {b.block_id for b in snap_aug.folded_active_blocks}
    snap_sep = a4r.snapshot_at("2026-09-05T00:00:00Z")
    assert snap_sep.causal_inversions == 0

    # End-to-end Embedded MCP + HTTP + MrMemClient consolidate_sleep wiring (0 LLM calls)
    monkeypatch.delenv("MR_MEM_COMPILER_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    emb_backend = _EmbeddedBackend(data_dir=str(tmp_path / "emb"))
    emb_server = MrMemMcpServer(
        emb_backend,
        user_id="alice",
        enable_sleep_consolidation=True,
    )
    emb_replies = _run_mcp_stdio(
        emb_server,
        [
            {"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "memory_consolidate_sleep", "arguments": {}},
            },
        ],
    )
    by_id = {r["id"]: r for r in emb_replies}
    assert "memory_consolidate_sleep" in [t["name"] for t in by_id[1]["result"]["tools"]]
    assert by_id[2]["result"]["isError"] is False
    emb_res = json.loads(by_id[2]["result"]["content"][0]["text"])
    assert emb_res["status"] == "ok"
    assert emb_res["user_id"] == "alice"

    # Remote HTTP server + MrMemClient + Remote MCP backend
    cfg = RuntimeConfig(
        data_dir=tmp_path / "srv",
        compiler={"type": "command", "argv": ["unused"]},
        host="127.0.0.1",
        port=0,
        tenant_isolation="per_user",
        policy_profile="production_assistant",
        raw_base=True,
        compile_before_search=False,
    )
    host = RuntimeHost(MemoryRuntime, config=cfg)
    http_server = build_server(cfg, host)
    thread = threading.Thread(target=http_server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{http_server.server_port}"
    try:
        client = MrMemClient(url, user_id="remote-u1")
        client.add(
            messages=[
                {
                    "role": "user",
                    "content": "排查 gateway 端口超时问题。",
                    "timestamp": int(datetime(2026, 9, 1, 10, 0, tzinfo=UTC).timestamp() * 1000),
                }
            ],
            session_id="s-rem",
        )
        cli_res = client.consolidate_sleep(as_of="2026-09-10T00:00:00Z")
        assert cli_res["status"] == "ok"
        assert cli_res["user_id"] == "remote-u1"

        rem_backend = _RemoteBackend(url=url, user_id="remote-u1")
        rem_server = MrMemMcpServer(rem_backend, user_id="remote-u1")
        rem_replies = _run_mcp_stdio(
            rem_server,
            [
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {
                        "name": "memory_consolidate_sleep",
                        "arguments": {"as_of": "2026-09-10T00:00:00Z"},
                    },
                }
            ],
        )
        assert rem_replies[0]["result"]["isError"] is False
        rem_res = json.loads(rem_replies[0]["result"]["content"][0]["text"])
        assert rem_res["status"] == "ok"
    finally:
        http_server.shutdown()
        thread.join(timeout=5)
        http_server.server_close()
        host.close()
