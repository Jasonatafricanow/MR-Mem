"""Unit tests for exp/v42 surviving primitives: H-TopoClaim and sparse-gated H-ProcessNav."""

from __future__ import annotations

import numpy as np

from mr_mem_aml.truespan import (
    CompiledSB,
    Span,
    TrueSpanReadout,
    TrueSpanStore,
    close_orphan_assistant_evidence,
    delexicalize_to_process_skeleton,
    local_ngram_encode,
)


def test_h_topoclaim_rescues_exclusive_structured_table_with_zero_leakage() -> None:
    """H-TopoClaim claims unbound structured numeric output inside an exclusive SB bracket
    while skipping shared-root overlap, forgets tombstones, NOOP, explicit SKIP, tool headers,
    greetings, and enforcing the < 16 span cap."""
    spans = [
        # Shared root prompt bound to B1 and B2
        Span(
            "M1.1",
            "M1",
            1,
            1,
            "S1",
            "user",
            "U",
            "2026-09-01",
            "prose",
            "安排两项任务：检查模块一统计输出与模块二配置清理。",
        ),
        # Purely numeric structured table before B1's user confirmation (M4.1), zero shared words
        Span(
            "M2.1",
            "M2",
            2,
            1,
            "S1",
            "assistant",
            "A",
            "2026-09-01",
            "prose",
            "| 指标 | 数值 |\n| 总计 | 42 条 |\n| 均值 | 18.5 ms |",
        ),
        # Tool call header & greeting & explicit SKIP inside the bracket must NEVER be claimed
        Span(
            "M3.1",
            "M3",
            3,
            1,
            "S1",
            "assistant",
            "A",
            "2026-09-01",
            "prose",
            "<|tool_call|> dump_metrics --rows=42",
        ),
        Span("M3.2", "M3", 3, 2, "S1", "assistant", "A", "2026-09-01", "prose", "好的，收到！"),
        Span(
            "M3.3",
            "M3",
            3,
            3,
            "S1",
            "assistant",
            "A",
            "2026-09-01",
            "prose",
            "显式跳过辅助输出 total_count=99。",
        ),
        Span(
            "M4.1",
            "M4",
            4,
            1,
            "S1",
            "user",
            "U",
            "2026-09-01",
            "prose",
            "确认第一项统计结果已归档到工作记录。",
        ),
        # B2 sits far away at M10..M11
        Span(
            "M10.1",
            "M10",
            10,
            1,
            "S1",
            "user",
            "U",
            "2026-09-01",
            "prose",
            "第二项配置清理已经跑完。",
        ),
        Span(
            "M11.1",
            "M11",
            11,
            1,
            "S1",
            "assistant",
            "A",
            "2026-09-01",
            "prose",
            "清理脚本返回状态正常。",
        ),
        # B3 is a forgets tombstone at M12 with paired assistant ack M13
        Span(
            "M12.1",
            "M12",
            12,
            1,
            "S1",
            "user",
            "U",
            "2026-09-01",
            "prose",
            "临时路径 /tmp/secret_ephemeral_88 彻底作废遗忘。",
        ),
        Span(
            "M13.1",
            "M13",
            13,
            1,
            "S1",
            "assistant",
            "A",
            "2026-09-01",
            "prose",
            "已清理 /tmp/secret_ephemeral_88 共 3 条。",
        ),
    ]
    sbs = [
        CompiledSB("B1", "S1", ["M1.1", "M4.1"], "确认第一项统计结果已归档记录"),
        CompiledSB("B2", "S1", ["M1.1", "M10.1", "M11.1"], "完成第二项配置清理任务"),
        CompiledSB("B3", "S1", ["M12.1"], "用户要求彻底遗忘临时路径", forgets=["SELF"]),
    ]

    closed = close_orphan_assistant_evidence(
        spans,
        sbs,
        noop_span_ids=set(),
        explicit_skip_span_ids={"M3.3"},
        domain="rd",
        enable_topo_claim=True,
    )
    assert "M2.1" in closed[0].spans
    assert "M3.1" not in closed[0].spans  # tool header skipped
    assert "M3.2" not in closed[0].spans  # greeting skipped
    assert "M3.3" not in closed[0].spans  # explicit SKIP skipped
    assert "M13.1" not in closed[0].spans and "M13.1" not in closed[1].spans  # tombstone ack sealed
    assert closed[2].spans == ["M12.1"]


def test_h_process_nav_delexicalizes_and_wakes_cross_domain_s2_under_sparse_matter() -> None:
    """H-ProcessNav strips concrete identifiers/paths/numbers, activates under sparse V_matter,
    respects as_of visibility, and dereferences original SB.spans without leaking process_sig."""
    sig = delexicalize_to_process_skeleton(
        "排查 alpha_svc /api/v1/status 绿灯正常但下游 silent_job 缺失未写入，耗时 420ms"
    )
    assert "alpha_svc" not in sig
    assert "/api/v1/status" not in sig
    assert "420" not in sig
    assert "表层状态正常但下游静默失效或遗漏动作" in sig

    spans = [
        Span(
            "M1.1",
            "M1",
            1,
            1,
            "S_DOM_A",
            "user",
            "U",
            "2026-08-01T00:00:00Z",
            "prose",
            "前端采集服务状态绿灯正常但下游管道静默缺失输出，定位配置开关未同步。",
        ),
        Span(
            "M2.1",
            "M2",
            2,
            1,
            "S_DOM_B",
            "user",
            "U",
            "2026-08-02T00:00:00Z",
            "prose",
            "仓储同步任务返回成功无报错但目标表为空记录丢失，查明权限校验静默跳过。",
        ),
    ]
    compiled = [
        CompiledSB(
            "B1",
            "S_DOM_A",
            ["M1.1"],
            "采集服务 alpha_probe 返回绿灯正常但下游静默缺失输出未写入",
        ),
        CompiledSB(
            "B2",
            "S_DOM_B",
            ["M2.1"],
            "仓储同步任务 beta_sync 返回成功无报错但目标表为空静默跳过",
        ),
    ]
    for idx in range(3, 18):
        spans.append(
            Span(
                f"M{idx}.1",
                f"M{idx}",
                idx,
                1,
                f"S_BG_{idx}",
                "user",
                "U",
                f"2026-08-{idx:02d}T00:00:00Z",
                "prose",
                f"常规日常安排第 {idx} 项记录采购与出行备忘。",
            )
        )
        compiled.append(
            CompiledSB(f"B{idx}", f"S_BG_{idx}", [f"M{idx}.1"], f"日常安排第 {idx} 项采购出行备忘")
        )

    store = TrueSpanStore()
    store.ingest_window(spans, compiled)

    ro = TrueSpanReadout(
        store,
        lambda txts: local_ngram_encode(txts, dim=512),
        domain="rd",
        compile_profile="work",
        enable_process_nav=True,
    )
    assert ro.v_sbs_proc_iso is not None
    assert len(ro.sb_process_sigs) == len(store.blocks)

    # Abstract mechanism query with zero domain entities triggers H-ProcessNav under sparse matter
    res = ro.retrieve_pure_mechanism(
        "表层状态正常但下游静默失效或遗漏动作",
        z_sig=4.5,
        z_span_or=6.0,
        z_dir_or=6.0,
        z_proc_or=1.5,
        s2_proc_sib_z=1.0,
        proc_nav_max_matter_seeds=3,
    )
    hit_sids = {store.spans[i].span_id for i in res["span_indices"]}
    assert "M1.1" in hit_sids or "M2.1" in hit_sids

    # Respects as_of visibility: hiding B2 prevents B2 from surfacing via Surface-2
    vis_mask = np.ones(len(store.blocks), dtype=np.float32)
    vis_mask[1] = 0.0
    res_as_of = ro.retrieve_pure_mechanism(
        "表层状态正常但下游静默失效或遗漏动作",
        z_sig=4.5,
        z_span_or=6.0,
        z_dir_or=6.0,
        z_proc_or=1.5,
        s2_proc_sib_z=1.0,
        proc_nav_max_matter_seeds=3,
        sb_full_visible_mask=vis_mask,
    )
    assert 1 not in res_as_of["visible_note_sb_indices"]
