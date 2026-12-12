"""Unit tests for exp/v42.1 surviving primitive: unified Line + standalone-SB H-ProcessNav."""

from __future__ import annotations

import numpy as np

from mr_mem_aml.truespan import (
    CompiledSB,
    Span,
    TrueSpanReadout,
    TrueSpanStore,
    build_llm_delexicalize_unified_prompt,
    delexicalize_to_process_natural,
    local_ngram_encode,
)


def test_natural_vprocess_strips_cjk_glued_identifiers_and_avoids_template_collapse() -> None:
    """Natural-language V_process strips CJK-glued ASCII identifiers/paths/numbers,
    emits plain natural prose without bracketed pseudo-tags, and preserves per-SB diversity."""
    sig_a, nt_a = delexicalize_to_process_natural(
        "查明 alpha_probe 服务状态正常但下游 beta_job.py 被限流吞没且 cron误标无投递错误并补报"
    )
    sig_b, nt_b = delexicalize_to_process_natural(
        "排查 gamma_api /v1/check 返回绿灯正常但后台写库静默丢弃记录，定位锁阻塞并修复"
    )
    assert nt_a is True and nt_b is True
    for forbidden in ("alpha_probe", "beta_job", "cron", "gamma_api", "/v1/check", "[", "]", "->"):
        assert forbidden not in sig_a
        assert forbidden not in sig_b
    # Distinct stripped prose prevents identical-template collapse in whitened Null-Z
    assert sig_a != sig_b


def test_unified_llm_prompt_accepts_both_mature_lines_and_m1_standalone_sbs() -> None:
    prompt = build_llm_delexicalize_unified_prompt(
        [
            ("L1", ["步骤一表层正常", "步骤二下游静默失效", "步骤三补齐校验修复"]),
            ("N570", ["单块压缩三拍：表层无报错但下游静默吞没并补报修复"]),
        ]
    )
    assert "[L1]" in prompt and "[N570]" in prompt
    assert "DO NOT use `[...]` brackets" in prompt


def test_h_process_nav_intrasb_wakes_m1_standalone_block_under_sparse_matter() -> None:
    """H-ProcessNav-IntraSB wakes an isolated m=1 standalone tension SB under sparse V_matter,
    respects as_of visibility, and dereferences original SB.spans without leaking process_sig."""
    spans = [
        # Isolated m=1 standalone SB (no after/updates edges at all!)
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
            "采集任务 alpha_cron 误标无投递错误但下游通道限流静默吞没消息，随后补报修复。",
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
            "仓储同步任务 beta_sync 返回绿灯正常但目标表为空静默丢失写入，定位权限跳过并修复。",
        ),
    ]
    compiled = [
        CompiledSB(
            "B1",
            "S_DOM_A",
            ["M1.1"],
            "查明推送被网关限流吞没而定时任务误标无投递错误并补报修复",
        ),
        CompiledSB(
            "B2",
            "S_DOM_B",
            ["M2.1"],
            "查明仓储同步返回绿灯正常但后台静默丢失写入并定位权限修复",
        ),
    ]
    for idx in range(3, 20):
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
                f"常规生活采购与行程备忘第 {idx} 项记录。",
            )
        )
        compiled.append(
            CompiledSB(f"B{idx}", f"S_BG_{idx}", [f"M{idx}.1"], f"生活采购与行程备忘第 {idx} 项")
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
    assert ro.nontrivial_proc_mask is not None
    assert ro.nontrivial_proc_mask[0] == 1.0 and ro.nontrivial_proc_mask[1] == 1.0

    # Pure abstract mechanism query wakes standalone m=1 tension SB under sparse V_matter
    res = ro.retrieve_pure_mechanism(
        "表层状态全绿无报错但下游核心动作静默失效被吞没",
        z_sig=4.5,
        z_span_or=6.0,
        z_dir_or=6.0,
        z_proc_or=1.5,
        s2_proc_sib_z=1.0,
        proc_nav_max_matter_seeds=3,
    )
    hit_sids = {store.spans[i].span_id for i in res["span_indices"]}
    assert "M1.1" in hit_sids or "M2.1" in hit_sids

    # as_of visibility strictly blocks hidden blocks from surfacing via V_process or Surface-2
    vis_mask = np.ones(len(store.blocks), dtype=np.float32)
    vis_mask[0] = 0.0
    vis_mask[1] = 0.0
    res_as_of = ro.retrieve_pure_mechanism(
        "表层状态全绿无报错但下游核心动作静默失效被吞没",
        z_sig=4.5,
        z_span_or=6.0,
        z_dir_or=6.0,
        z_proc_or=1.5,
        s2_proc_sib_z=1.0,
        proc_nav_max_matter_seeds=3,
        sb_full_visible_mask=vis_mask,
    )
    assert 0 not in res_as_of["visible_note_sb_indices"]
    assert 1 not in res_as_of["visible_note_sb_indices"]
