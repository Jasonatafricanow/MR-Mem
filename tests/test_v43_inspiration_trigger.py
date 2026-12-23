"""Adversarial & invariant tests for TrueSpan v4.3 proactive inspiration trigger."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from mr_mem_aml.truespan.body_proposal import (
    PIGGYBACK_STATIC_PREFIX_END,
    PROPOSAL_CLOSE_TAG,
    PROPOSAL_OPEN_TAG,
    build_body_piggyback_instruction,
    estimate_prompt_tokens,
    extract_and_strip_body_proposal,
    split_body_piggyback_instruction,
)
from mr_mem_aml.truespan.contract import CompiledSB
from mr_mem_aml.truespan.engine import TrueSpanStore
from mr_mem_aml.truespan.inspiration_trigger import (
    EPISTEMIC_DOWNGRADE_PREFIX,
    TRIGGER_CROSS_DOMAIN,
    TRIGGER_PREFIX_HAZARD,
    TRIGGER_SURFACE3_RECURRENCE,
    InspirationCandidate,
    InspirationMaterial,
    InspirationRecord,
    SQLiteInspirationStore,
    canonical_lineage_root,
    check_inspiration_hard_gates,
    compute_cohort_root_signature,
    compute_pairwise_root_signature,
    discover_sleep_inspirations,
    has_internal_leak,
    revalidate_pending_inspirations,
    sanitize_inspiration_content,
    select_preturn_inspiration_piggyback,
    settle_inspiration_feedback,
)
from mr_mem_aml.truespan.runtime_modes import local_ngram_encode
from mr_mem_aml.truespan.security import (
    contains_secret,
    extract_pii_matches,
    project_search_abstract_only,
)
from mr_mem_aml.truespan.segmenter import Span
from mr_mem_aml.truespan.service import TrueSpanV41Service
from mr_mem_aml.truespan.stretch import Stretch, StretchLink, build_stretches_from_store


def _make_span(
    span_id: str,
    msg_idx: int,
    session_id: str,
    text: str,
    ts: str,
    role: str = "user",
) -> Span:
    return Span(
        span_id=span_id,
        msg_id=f"M{msg_idx}",
        msg_idx=msg_idx,
        part_idx=0,
        session_id=session_id,
        role=role,
        speaker="User" if role == "user" else "Assistant",
        timestamp=ts,
        kind="prose",
        full_text=text,
        source_kind="user_authored",
    )


def _add_sb(
    store: TrueSpanStore,
    *,
    bid: str,
    msg_idx: int,
    session_id: str,
    text: str,
    ts: str,
    after: list[str] | None = None,
    updates: list[str] | None = None,
    forgets: list[str] | None = None,
    contradicts: list[str] | None = None,
    facets: list[str] | None = None,
) -> str:
    sp = _make_span(f"M{msg_idx}.0", msg_idx, session_id, text, ts)
    cb = CompiledSB(
        id=bid,
        session_id=session_id,
        spans=[sp.span_id],
        text=text,
        standing=False,
        facets=list(facets or ()),
        after=list(after or ()),
        updates=list(updates or ()),
        forgets=list(forgets or ()),
        contradicts=list(contradicts or ()),
    )
    touched = store.ingest_window([sp], [cb])
    return touched[0]


def _make_stretch(
    *,
    sid: str,
    sb_ids: list[str],
    sessions: list[str],
    summary: str,
    arc_type: str,
    tags: list[str],
    slot_p: str,
    slot_r: str,
    slot_d: str,
    slot_o: str,
    occ: str,
    is_closed: bool = True,
    is_process_bearing: bool = True,
    revises: list[str] | None = None,
) -> Stretch:
    return Stretch(
        stretch_id=sid,
        stretch_sha256=f"sha_{sid}_{'_'.join(sb_ids)}",
        head_sb_id=sb_ids[0],
        tail_sb_id=sb_ids[-1],
        member_sb_ids=list(sb_ids),
        revises_sb_ids=list(revises or ()),
        session_ids=list(sessions),
        is_closed=is_closed,
        is_process_bearing=is_process_bearing,
        stretch_summary=summary,
        arc_type=arc_type,
        operator_tags=list(tags),
        slot_expectation=slot_p,
        slot_rupture=slot_r,
        slot_diagnosis=slot_d,
        slot_operator=slot_o,
        occurred_start=occ,
        occurred_end=occ,
        known_at=occ,
    )


# ---------------------------------------------------------------------------
# 1. ROUTINE_LINEAR 100% Zero-LLM Hard Gate Suppression
# ---------------------------------------------------------------------------


def test_routine_linear_100pct_zero_llm_blocked(tmp_path: Path) -> None:
    store = TrueSpanStore()
    n1 = _add_sb(
        store,
        bid="B1",
        msg_idx=1,
        session_id="SESS_1",
        text="按计划拉取代码并执行每日构建流程完成归档",
        ts="2026-08-01T10:00:00Z",
    )
    n2 = _add_sb(
        store,
        bid="B2",
        msg_idx=2,
        session_id="SESS_2",
        text="按计划执行每日文档同步与常规状态检查归档",
        ts="2026-08-05T10:00:00Z",
    )
    n3 = _add_sb(
        store,
        bid="B3",
        msg_idx=3,
        session_id="SESS_3",
        text="按计划核对日常配置列表并常规提交变更记录",
        ts="2026-08-08T10:00:00Z",
    )

    stretches = [
        _make_stretch(
            sid="S1",
            sb_ids=[n1],
            sessions=["SESS_1"],
            summary="每日构建常规流水完成",
            arc_type="ROUTINE_LINEAR",
            tags=["STATE_STALENESS"],
            slot_p="常规执行构建",
            slot_r="无异常",
            slot_d="线性推进",
            slot_o="按既定步骤完成",
            occ="2026-08-01T10:00:00Z",
        ),
        _make_stretch(
            sid="S2",
            sb_ids=[n2],
            sessions=["SESS_2"],
            summary="每日文档同步常规流水完成",
            arc_type="ROUTINE_LINEAR",
            tags=["STATE_STALENESS"],
            slot_p="常规同步文档",
            slot_r="无异常",
            slot_d="线性推进",
            slot_o="按既定步骤完成",
            occ="2026-08-05T10:00:00Z",
        ),
        _make_stretch(
            sid="S3",
            sb_ids=[n3],
            sessions=["SESS_3"],
            summary="常规配置核对提交完成",
            arc_type="ROUTINE_LINEAR",
            tags=["STATE_STALENESS"],
            slot_p="常规核对配置",
            slot_r="无异常",
            slot_d="线性推进",
            slot_o="按既定步骤完成",
            occ="2026-08-08T10:00:00Z",
        ),
    ]
    # Even if an upstream link connects two ROUTINE_LINEAR stretches, H2 MUST block it.
    bogus_link = StretchLink(
        link_id="SL_BOGUS",
        stretch_a_id="S1",
        stretch_b_id="S2",
        link_kind="SURFACE2_ANALOGY",
        confidence=0.95,
        rationale="两个常规流程",
        derived_known_at="2026-08-05T10:00:00Z",
    )

    llm_calls = 0

    def _spy_llm(prompt: str) -> str:
        nonlocal llm_calls
        llm_calls += 1
        return "[]"

    insp_store = SQLiteInspirationStore(tmp_path / "insp.sqlite")
    res = discover_sleep_inspirations(
        store,
        stretches,
        inspiration_store=insp_store,
        stretch_links=[bogus_link],
        encode_fn=lambda texts: local_ngram_encode(texts, dim=256),
        llm_fn=_spy_llm,
        mode="DREAM",
        now="2026-08-10T00:00:00Z",
    )
    assert llm_calls == 0
    assert res["funnel"]["routine_linear_total"] == 3
    assert res["funnel"]["routine_linear_blocked"] == 3
    assert res["funnel"]["routine_linear_block_rate"] == 1.0
    assert res["funnel"]["routine_linear_llm_calls"] == 0
    assert res["funnel"]["submitted_to_llm"] == 0
    assert res["funnel"]["blocked_by_gate"]["H2"] >= 1
    assert res["materials"] == []

    # Exception: a NONE candidate carrying an active dual-live `contradicts` edge passes H2.
    n4 = _add_sb(
        store,
        bid="B4",
        msg_idx=4,
        session_id="SESS_4",
        text="声明策略阈值应锁定为宽松模式以保召回",
        ts="2026-08-09T10:00:00Z",
    )
    n5 = _add_sb(
        store,
        bid="B5",
        msg_idx=5,
        session_id="SESS_5",
        text="声明同一策略阈值必须收紧防止误触发",
        ts="2026-08-10T10:00:00Z",
        contradicts=[n4],
    )
    s4 = _make_stretch(
        sid="S4",
        sb_ids=[n4],
        sessions=["SESS_4"],
        summary="宽松阈值立场",
        arc_type="NONE",
        tags=[],
        slot_p="",
        slot_r="",
        slot_d="",
        slot_o="",
        occ="2026-08-09T10:00:00Z",
    )
    s5 = _make_stretch(
        sid="S5",
        sb_ids=[n5],
        sessions=["SESS_5"],
        summary="收紧阈值立场",
        arc_type="NONE",
        tags=[],
        slot_p="",
        slot_r="",
        slot_d="",
        slot_o="",
        occ="2026-08-10T10:00:00Z",
    )
    gate_conflict = check_inspiration_hard_gates(
        InspirationCandidate(
            trigger_kind=TRIGGER_CROSS_DOMAIN,
            support_sb_ids=(n4, n5),
            stretches=(s4, s5),
        ),
        store,
    )
    assert gate_conflict.passed is True


# ---------------------------------------------------------------------------
# 2. Drift-Resistant Lineage Root Negative Ledger (Appending 2 nodes on both sides)
# ---------------------------------------------------------------------------


def test_lineage_root_drift_resistance_after_tail_appends_and_updates(tmp_path: Path) -> None:
    store = TrueSpanStore()
    n1 = _add_sb(
        store,
        bid="B1",
        msg_idx=1,
        session_id="SESS_A1",
        text="量化筛选服务表层探针显示正常但下游候选集持续静默归零",
        ts="2026-08-01T10:00:00Z",
    )
    n2 = _add_sb(
        store,
        bid="B2",
        msg_idx=2,
        session_id="SESS_A1",
        text="排查发现量化过滤门禁逐字匹配过严，新增独立回执审计核对真实入池数",
        ts="2026-08-01T12:00:00Z",
        after=[n1],
    )
    n3 = _add_sb(
        store,
        bid="B3",
        msg_idx=3,
        session_id="SESS_B1",
        text="运动记账同步服务接口返回成功但持久化表记录静默缺失",
        ts="2026-08-05T10:00:00Z",
    )
    n4 = _add_sb(
        store,
        bid="B4",
        msg_idx=4,
        session_id="SESS_B1",
        text="定位为写入守卫校验丢弃改写表述，改为独立存储回执校验并补录对齐",
        ts="2026-08-05T12:00:00Z",
        after=[n3],
    )

    s_a_v1 = _make_stretch(
        sid="S1",
        sb_ids=[n1, n2],
        sessions=["SESS_A1"],
        summary="量化过滤守卫过严致候选静默归零并增设独立回执审计",
        arc_type="SILENT_BLINDSPOT",
        tags=["SILENT_DROP", "INDEPENDENT_RECEIPT_AUDIT"],
        slot_p="预期表层探针正常则过滤主链路完整入池",
        slot_r="实际守卫门禁静默丢弃导致下游真实状态归零",
        slot_d="查明表层代理状态与底层真实入池发生背离",
        slot_o="以独立持久化回执作为完成判据并校准过滤边界",
        occ="2026-08-01T12:00:00Z",
    )
    s_b_v1 = _make_stretch(
        sid="S2",
        sb_ids=[n3, n4],
        sessions=["SESS_B1"],
        summary="运动记账写入守卫静默丢弃并改用独立存储回执对齐",
        arc_type="SILENT_BLINDSPOT",
        tags=["SILENT_DROP", "INDEPENDENT_RECEIPT_AUDIT"],
        slot_p="预期接口返回成功即持久化落库完成",
        slot_r="实际守卫门禁静默丢弃导致底层真实记录缺失",
        slot_d="查明表层成功反馈与持久化真实状态背离",
        slot_o="以独立持久化回执作为完成判据并补录缺失记录",
        occ="2026-08-05T12:00:00Z",
    )
    link_v1 = StretchLink(
        link_id="SL_AB_V1",
        stretch_a_id="S1",
        stretch_b_id="S2",
        link_kind="SURFACE2_ANALOGY",
        confidence=0.88,
        rationale="两者均在表层成功反馈掩盖守卫静默丢弃与引入独立回执审计上结构同构",
        derived_known_at="2026-08-05T12:00:00Z",
    )

    insp_store = SQLiteInspirationStore(tmp_path / "drift.sqlite")
    llm_call_log: list[str] = []

    def _accept_llm(prompt: str) -> str:
        llm_call_log.append(prompt)
        return json.dumps(
            [
                {
                    "cand_id": "C1",
                    "verdict": "ACCEPT",
                    "content": (
                        "两套系统都暴露了表层成功反馈掩盖静默丢弃的问题，"
                        "可核查是否能统一抽取独立回执审计守卫？"
                    ),
                    "reason": "concrete structural parallel",
                },
                {
                    "cand_id": "C2",
                    "verdict": "ACCEPT",
                    "content": (
                        "当前静默丢弃偏差与历史案例高度相似，"
                        "建议核查是否也需要独立持久化回执作为完成判据？"
                    ),
                    "reason": "prefix hazard",
                },
            ],
            ensure_ascii=False,
        )

    res1 = discover_sleep_inspirations(
        store,
        [s_a_v1, s_b_v1],
        inspiration_store=insp_store,
        stretch_links=[link_v1],
        encode_fn=lambda texts: local_ngram_encode(texts, dim=256),
        llm_fn=_accept_llm,
        mode="DREAM",
        now="2026-08-06T00:00:00Z",
    )
    assert res1["funnel"]["submitted_to_llm"] >= 1
    assert len(res1["materials"]) >= 1
    calls_after_pass1 = len(llm_call_log)

    # Second incremental-free DREAM run MUST submit 0 packages to LLM
    res_idem = discover_sleep_inspirations(
        store,
        [s_a_v1, s_b_v1],
        inspiration_store=insp_store,
        stretch_links=[link_v1],
        encode_fn=lambda texts: local_ngram_encode(texts, dim=256),
        llm_fn=_accept_llm,
        mode="DREAM",
        now="2026-08-06T01:00:00Z",
    )
    assert res_idem["funnel"]["submitted_to_llm"] == 0
    assert len(llm_call_log) == calls_after_pass1

    before_sb_snapshot = [(b.global_id, b.lifecycle, b.text) for b in store.blocks]
    before_span_snapshot = [(sp.span_id, sp.full_text) for sp in store.spans]

    # Dismiss all produced materials (`A + B -/-> E`)
    for mat in res1["materials"]:
        settled = settle_inspiration_feedback(
            insp_store,
            mat.material_id,
            "DISMISSED",
            reason="two domains are intentionally decoupled",
            store=store,
            now="2026-08-06T02:00:00Z",
        )
        assert settled["status"] == "DISMISSED"
        assert settled["rejected_recorded"] is True

    # Underlying canonical spans & SBs MUST be 100% untouched
    assert [(b.global_id, b.lifecycle, b.text) for b in store.blocks] == before_sb_snapshot
    assert [(sp.span_id, sp.full_text) for sp in store.spans] == before_span_snapshot

    # Append TWO new `after` / `updates` SBs onto BOTH Lineage A and Lineage B
    n5 = _add_sb(
        store,
        bid="B5",
        msg_idx=5,
        session_id="SESS_A2",
        text="量化独立回执审计补充告警阈值并追加异常重试路径",
        ts="2026-08-07T10:00:00Z",
        after=[n2],
    )
    n6 = _add_sb(
        store,
        bid="B6",
        msg_idx=6,
        session_id="SESS_A2",
        text="修订量化回执审计告警策略，改用分档静默拦截指标",
        ts="2026-08-07T12:00:00Z",
        updates=[n5],
    )
    n7 = _add_sb(
        store,
        bid="B7",
        msg_idx=7,
        session_id="SESS_B2",
        text="运动记账持久化回执增加次日自动对账扫描任务",
        ts="2026-08-08T10:00:00Z",
        after=[n4],
    )
    n8 = _add_sb(
        store,
        bid="B8",
        msg_idx=8,
        session_id="SESS_B2",
        text="修订运动记账对账扫描窗口避免跨日边界漏算",
        ts="2026-08-08T12:00:00Z",
        updates=[n7],
    )

    # Lineage roots MUST stay 100% invariant after 2 tail appends/updates on each side
    root_a_new = canonical_lineage_root(n6, store)
    root_b_new = canonical_lineage_root(n8, store)
    assert root_a_new == n1
    assert root_b_new == n3
    sig_old = compute_pairwise_root_signature(TRIGGER_CROSS_DOMAIN, n1, n3)
    sig_new = compute_pairwise_root_signature(TRIGGER_CROSS_DOMAIN, root_a_new, root_b_new)
    assert sig_old == sig_new

    rebuilt = build_stretches_from_store(store)
    assert len(rebuilt) == 2
    s_a_v2, s_b_v2 = rebuilt[0], rebuilt[1]
    assert s_a_v2.stretch_sha256 != s_a_v1.stretch_sha256
    assert s_b_v2.stretch_sha256 != s_b_v1.stretch_sha256
    for st, src in ((s_a_v2, s_a_v1), (s_b_v2, s_b_v1)):
        st.is_closed = True
        st.is_process_bearing = True
        st.stretch_summary = src.stretch_summary + "（已追加后续演进）"
        st.arc_type = src.arc_type
        st.operator_tags = list(src.operator_tags)
        st.slot_expectation = src.slot_expectation
        st.slot_rupture = src.slot_rupture
        st.slot_diagnosis = src.slot_diagnosis
        st.slot_operator = src.slot_operator

    link_v2 = StretchLink(
        link_id="SL_AB_V2",
        stretch_a_id=s_a_v2.stretch_id,
        stretch_b_id=s_b_v2.stretch_id,
        link_kind="SURFACE2_ANALOGY",
        confidence=0.91,
        rationale="追加新演进节点后的同构对照",
        derived_known_at="2026-08-08T12:00:00Z",
    )

    # Re-run DREAM after tail appends -> H4 MUST block 100% with 0 LLM submissions
    res3 = discover_sleep_inspirations(
        store,
        [s_a_v2, s_b_v2],
        inspiration_store=insp_store,
        stretch_links=[link_v2],
        encode_fn=lambda texts: local_ngram_encode(texts, dim=256),
        llm_fn=_accept_llm,
        mode="DREAM",
        now="2026-08-09T00:00:00Z",
    )
    assert res3["funnel"]["submitted_to_llm"] == 0
    assert res3["funnel"]["blocked_by_gate"]["H4"] >= 1
    assert len(llm_call_log) == calls_after_pass1
    assert res3["materials"] == []


def test_cohort_root_signature_invariant_when_fourth_session_joins(tmp_path: Path) -> None:
    store = TrueSpanStore()
    n1 = _add_sb(
        store,
        bid="B1",
        msg_idx=1,
        session_id="S1",
        text="事件一静默丢弃",
        ts="2026-08-01T00:00:00Z",
    )
    n2 = _add_sb(
        store,
        bid="B2",
        msg_idx=2,
        session_id="S2",
        text="事件二静默丢弃",
        ts="2026-08-02T00:00:00Z",
    )
    n3 = _add_sb(
        store,
        bid="B3",
        msg_idx=3,
        session_id="S3",
        text="事件三静默丢弃",
        ts="2026-08-03T00:00:00Z",
    )
    n4 = _add_sb(
        store,
        bid="B4",
        msg_idx=4,
        session_id="S4",
        text="事件四静默丢弃",
        ts="2026-08-04T00:00:00Z",
    )

    s_a = _make_stretch(
        sid="S1",
        sb_ids=[n1],
        sessions=["S1"],
        summary="链路一静默丢弃",
        arc_type="SILENT_BLINDSPOT",
        tags=["SILENT_DROP"],
        slot_p="预期完整落库",
        slot_r="表层成功但实际静默丢弃",
        slot_d="校验过严吞掉记录",
        slot_o="增设回执审计",
        occ="2026-08-01T00:00:00Z",
    )
    s_b = _make_stretch(
        sid="S2",
        sb_ids=[n2],
        sessions=["S2"],
        summary="链路二静默丢弃",
        arc_type="SILENT_BLINDSPOT",
        tags=["SILENT_DROP"],
        slot_p="预期完整落库",
        slot_r="表层成功但实际静默丢弃",
        slot_d="校验过严吞掉记录",
        slot_o="增设回执审计",
        occ="2026-08-02T00:00:00Z",
    )
    s_c = _make_stretch(
        sid="S3",
        sb_ids=[n3],
        sessions=["S3"],
        summary="链路三静默丢弃",
        arc_type="SILENT_BLINDSPOT",
        tags=["SILENT_DROP"],
        slot_p="预期完整落库",
        slot_r="表层成功但实际静默丢弃",
        slot_d="校验过严吞掉记录",
        slot_o="增设回执审计",
        occ="2026-08-03T00:00:00Z",
    )
    s_d = _make_stretch(
        sid="S4",
        sb_ids=[n4],
        sessions=["S4"],
        summary="链路四静默丢弃",
        arc_type="SILENT_BLINDSPOT",
        tags=["SILENT_DROP"],
        slot_p="预期完整落库",
        slot_r="表层成功但实际静默丢弃",
        slot_d="校验过严吞掉记录",
        slot_o="增设回执审计",
        occ="2026-08-04T00:00:00Z",
    )

    g3 = check_inspiration_hard_gates(
        InspirationCandidate(
            trigger_kind=TRIGGER_SURFACE3_RECURRENCE,
            support_sb_ids=(n1, n2, n3),
            stretches=(s_a, s_b, s_c),
            tree_id_or_archetype="PT_01",
            primary_mech_tag="SILENT_DROP",
        ),
        store,
    )
    g4 = check_inspiration_hard_gates(
        InspirationCandidate(
            trigger_kind=TRIGGER_SURFACE3_RECURRENCE,
            support_sb_ids=(n1, n2, n3, n4),
            stretches=(s_a, s_b, s_c, s_d),
            tree_id_or_archetype="PT_01",
            primary_mech_tag="SILENT_DROP",
        ),
        store,
    )
    assert g3.passed and g4.passed
    expected_sig = compute_cohort_root_signature(n1, n2, "PT_01", "SILENT_DROP")
    assert g3.pair_sig == g4.pair_sig == expected_sig

    # Also verify Trigger 3 & Trigger 1 fire deterministically in explicit offline test mode
    insp_store = SQLiteInspirationStore(tmp_path / "cohort.sqlite")
    res = discover_sleep_inspirations(
        store,
        [s_a, s_b, s_c],
        inspiration_store=insp_store,
        encode_fn=lambda texts: local_ngram_encode(texts, dim=256),
        llm_fn=None,
        allow_deterministic_offline_accept=True,
        mode="DREAM",
        now="2026-08-05T00:00:00Z",
    )
    kinds = {r.trigger_kind for r in res["records"]}
    assert TRIGGER_SURFACE3_RECURRENCE in kinds
    assert TRIGGER_PREFIX_HAZARD in kinds


# ---------------------------------------------------------------------------
# 3. Underlying SB `forgets / updates` -> INVALIDATED_BY_SUPPORT
# ---------------------------------------------------------------------------


def test_support_invalidation_on_forgets_and_updates_never_surfaces_in_preturn(
    tmp_path: Path,
) -> None:
    store = TrueSpanStore()
    n1 = _add_sb(
        store,
        bid="B1",
        msg_idx=1,
        session_id="S1",
        text="Redis 缓存代理在高频并发写入下触发键空间静默淘汰",
        ts="2026-08-01T10:00:00Z",
    )
    n2 = _add_sb(
        store,
        bid="B2",
        msg_idx=2,
        session_id="S2",
        text="网关限流中间件在突发请求下丢弃队列尾部消息",
        ts="2026-08-02T10:00:00Z",
    )
    n3 = _add_sb(
        store,
        bid="B3",
        msg_idx=3,
        session_id="S3",
        text="SQLite WAL 检查点阻塞导致异步回执延迟落盘",
        ts="2026-08-03T10:00:00Z",
    )
    n4 = _add_sb(
        store,
        bid="B4",
        msg_idx=4,
        session_id="S4",
        text="事件总线消费者未校验持久化回执导致指标漏统计",
        ts="2026-08-04T10:00:00Z",
    )

    insp_store = SQLiteInspirationStore(tmp_path / "inval.sqlite")
    insp_store.insert_material(
        InspirationRecord(
            material_id="insp_forgot_case",
            pair_sig=compute_pairwise_root_signature(TRIGGER_CROSS_DOMAIN, n1, n2),
            trigger_kind=TRIGGER_CROSS_DOMAIN,
            content=(
                f"{EPISTEMIC_DOWNGRADE_PREFIX} "
                "Redis 缓存静默淘汰与网关限流尾部丢弃结构相似，建议核查背压守卫。"
            ),
            support_sb_ids=(n1, n2),
            created_at="2026-08-04T12:00:00Z",
            expires_at="2026-08-18T12:00:00Z",
            status="PENDING",
            priority_score=0.95,
        )
    )
    insp_store.insert_material(
        InspirationRecord(
            material_id="insp_update_case",
            pair_sig=compute_pairwise_root_signature(TRIGGER_CROSS_DOMAIN, n3, n4),
            trigger_kind=TRIGGER_CROSS_DOMAIN,
            content=(
                f"{EPISTEMIC_DOWNGRADE_PREFIX} "
                "SQLite WAL 检查点阻塞与事件总线漏统计均涉及异步回执核验，建议统一对账。"
            ),
            support_sb_ids=(n3, n4),
            created_at="2026-08-04T12:00:00Z",
            expires_at="2026-08-18T12:00:00Z",
            status="PENDING",
            priority_score=0.90,
        )
    )

    # Case A: Forget N1 via canonical `forgets` edge
    _add_sb(
        store,
        bid="B5",
        msg_idx=5,
        session_id="S5",
        text="撤回旧 Redis 缓存静默淘汰判断，经核实该节点并未启用缓存代理",
        ts="2026-08-05T10:00:00Z",
        forgets=[n1],
    )
    # Case B: Supersede N3 via canonical `updates` edge
    _add_sb(
        store,
        bid="B6",
        msg_idx=6,
        session_id="S6",
        text="更新 SQLite 检查点结论：实为磁盘权限导致而非 WAL 阻塞",
        ts="2026-08-05T11:00:00Z",
        updates=[n3],
    )

    reval = revalidate_pending_inspirations(
        insp_store,
        store,
        now="2026-08-06T00:00:00Z",
    )
    assert reval["checked"] == 2
    assert reval["invalidated_by_support"] == 2
    assert reval["valid"] == 0

    rec_f = insp_store.get_material("insp_forgot_case")
    rec_u = insp_store.get_material("insp_update_case")
    assert rec_f is not None and rec_f.status == "INVALIDATED_BY_SUPPORT"
    assert rec_u is not None and rec_u.status == "INVALIDATED_BY_SUPPORT"
    # MUST NOT pollute negative relation blocklist (`rejected_inspirations`)
    assert insp_store.load_rejected_sigs() == set()

    # Pre-turn selector MUST never surface either invalidated material
    mat, info = select_preturn_inspiration_piggyback(
        "Redis 缓存静默淘汰和 SQLite WAL 检查点问题怎么排查？",
        inspiration_store=insp_store,
        store=store,
        now="2026-08-06T00:00:00Z",
    )
    assert mat is None
    assert info["selected"] is False


# ---------------------------------------------------------------------------
# 4 & 5. Zero Fact Self-Pollution, Relevance Gate, abstract_only & Settlement
# ---------------------------------------------------------------------------


def test_zero_self_pollution_relevance_gate_abstract_only_and_exhale_settlement(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "svc_insp.sqlite"
    svc = TrueSpanV41Service(
        sqlite_path=db_path,
        compile_profile="work",
        encode_fn=lambda texts: local_ngram_encode(texts, dim=256),
        encoder_id="test-ngram-256",
        vector_dim=256,
    )

    seed_turns = [
        (
            "SESS_1",
            "2026-08-01T10:00:00Z",
            "交易网关 order_router.py 发生静默丢单，表层健康探针返回绿色",
        ),
        (
            "SESS_2",
            "2026-08-02T10:00:00Z",
            "行情拉取服务 quote_sync.py 因过严时间窗过滤导致候选池归零",
        ),
        ("SESS_3", "2026-08-03T10:00:00Z", "数据库备份脚本 backup_runner.py 完成归档压缩校验"),
        ("SESS_4", "2026-08-04T10:00:00Z", "配置中心 config_loader.py 切换环境变量读取策略"),
        ("SESS_5", "2026-08-05T10:00:00Z", "前端仪表盘 chart_panel.tsx 调整折线图采样频率"),
        ("SESS_6", "2026-08-06T10:00:00Z", "部署流水线 docker_build.sh 增加镜像缓存清理阶段"),
    ]
    for idx, (sess, ts, text) in enumerate(seed_turns, start=1):
        svc.add(
            {
                "user_id": "u1",
                "session_id": sess,
                "request_id": f"seed_{idx}",
                "messages": [{"role": "user", "content": text, "timestamp": ts}],
            }
        )

    def _canonical_counts() -> tuple[int, int]:
        conn = sqlite3.connect(str(db_path))
        try:
            n_spans = conn.execute("SELECT COUNT(*) FROM spans;").fetchone()[0]
            n_sbs = conn.execute("SELECT COUNT(*) FROM semantic_blocks;").fetchone()[0]
            return int(n_spans), int(n_sbs)
        finally:
            conn.close()

    spans_before, sbs_before = _canonical_counts()

    insp_store = svc.get_inspiration_store()
    insp_store.insert_material(
        InspirationRecord(
            material_id="insp_router_guard",
            pair_sig=compute_pairwise_root_signature(TRIGGER_CROSS_DOMAIN, "N1", "N2"),
            trigger_kind=TRIGGER_CROSS_DOMAIN,
            content=sanitize_inspiration_content(
                "order_router.py 静默丢单与 quote_sync.py 过严过滤归零均呈现表层探针失真，"
                "建议核查是否统一增设独立回执对账守卫？"
            ),
            support_sb_ids=("N1", "N2"),
            created_at="2026-08-06T12:00:00Z",
            expires_at="2099-08-20T12:00:00Z",
            status="PENDING",
            priority_score=0.92,
        )
    )

    # Default search (`include_inspiration_piggyback` omitted -> False): zero intrusion
    res_default = svc.search(
        {
            "user_id": "u1",
            "session_id": "SESS_7",
            "query": "order_router.py 静默丢单怎么排查独立回执对账？",
            "include_proposal_context": True,
        }
    )
    assert "inspiration_piggyback" not in res_default
    assert "[INSPIRATION_CANDIDATE" not in res_default["body_piggyback_instruction"]

    # Unrelated small-talk turn -> MUST return 0 piggyback
    res_smalltalk = svc.search(
        {
            "user_id": "u1",
            "session_id": "SESS_7",
            "query": "今天晚饭吃拉面还是烤肉？天气真不错。",
            "include_proposal_context": True,
            "include_inspiration_piggyback": True,
        }
    )
    assert res_smalltalk["inspiration_piggyback"] is None
    assert "[INSPIRATION_CANDIDATE" not in res_smalltalk["body_piggyback_instruction"]

    # On-topic turn -> MUST surface top-1 narrow material
    res_ontopic = svc.search(
        {
            "user_id": "u1",
            "session_id": "SESS_7",
            "query": "我们继续看 order_router.py 静默丢单与健康探针失真的问题",
            "include_proposal_context": True,
            "include_inspiration_piggyback": True,
        }
    )
    pig = res_ontopic["inspiration_piggyback"]
    assert pig is not None
    assert set(pig.keys()) == {"material_id", "content"}
    assert pig["material_id"] == "insp_router_guard"
    assert pig["content"].startswith(EPISTEMIC_DOWNGRADE_PREFIX)
    assert not has_internal_leak(pig["content"])

    # Static prefix MUST be 100% byte-identical and total tokens <= 420
    inst_on = res_ontopic["body_piggyback_instruction"]
    head_default, _ = split_body_piggyback_instruction(res_default["body_piggyback_instruction"])
    head_on, tail_on = split_body_piggyback_instruction(inst_on)
    assert PIGGYBACK_STATIC_PREFIX_END in inst_on
    assert head_default == head_on
    assert "[INSPIRATION_CANDIDATE id=insp_router_guard]" in tail_on
    assert estimate_prompt_tokens(inst_on) <= 420

    insp_block_start = tail_on.index("[INSPIRATION_CANDIDATE")
    insp_block = tail_on[insp_block_start:]
    assert estimate_prompt_tokens(insp_block) <= 90

    # Zero Fact Self-Pollution: canonical spans & semantic_blocks row delta MUST be 0
    spans_after, sbs_after = _canonical_counts()
    assert spans_after - spans_before == 0
    assert sbs_after - sbs_before == 0
    assert all(v == 0 for v in svc.repo.verify_integrity().values())

    # `abstract_only` enforcement: ZERO inspiration_piggyback leakage
    res_abs_tier = svc.search(
        {
            "user_id": "u1",
            "session_id": "SESS_7",
            "query": "order_router.py 静默丢单与健康探针失真",
            "include_proposal_context": True,
            "include_inspiration_piggyback": True,
        },
        enforced_read_tier="abstract_only",
    )
    assert "inspiration_piggyback" not in res_abs_tier
    assert "body_piggyback_instruction" not in res_abs_tier
    assert res_abs_tier["read_tier"] == "abstract_only"

    res_abs_flag = svc.search(
        {
            "user_id": "u1",
            "session_id": "SESS_7",
            "query": "order_router.py 静默丢单与健康探针失真",
            "include_proposal_context": True,
            "include_inspiration_piggyback": True,
            "disallow_raw_spans": True,
        }
    )
    assert "inspiration_piggyback" not in res_abs_flag
    assert "inspiration_piggyback" not in project_search_abstract_only(res_ontopic)

    # Exhale `<mr_mem_proposal>` settlement on real user turn commit
    # Verify ProjectTree-anchored path through service (exercises precomputed_sb_vecs)
    insp_store.insert_material(
        InspirationRecord(
            material_id="insp_tree_anchored",
            pair_sig=compute_pairwise_root_signature(TRIGGER_CROSS_DOMAIN, "N1", "N3"),
            trigger_kind=TRIGGER_CROSS_DOMAIN,
            content=sanitize_inspiration_content(
                "order_router.py 静默丢单与备份校验链路可核查是否共用统一对账守卫？"
            ),
            anchor_tree_ids=("PT_01",),
            support_sb_ids=("N1", "N3"),
            created_at="2026-08-06T12:00:00Z",
            expires_at="2099-08-20T12:00:00Z",
            status="PENDING",
            priority_score=0.80,
        )
    )
    res_tree_path = svc.prepare_turn_context(
        {
            "user_id": "u1",
            "session_id": "SESS_7",
            "query": "order_router.py 静默丢单怎么查",
            "include_inspiration_piggyback": True,
        }
    )
    assert res_tree_path["inspiration_piggyback"] is not None
    assert estimate_prompt_tokens(res_tree_path["body_piggyback_instruction"]) <= 420
    # Clean up auxiliary tree material so settlement focuses on insp_router_guard
    settle_inspiration_feedback(insp_store, "insp_tree_anchored", "CONSUMED")

    raw_reply = (
        "收到，先不把这两个系统的回执守卫合并，分开排查。\n"
        f"{PROPOSAL_OPEN_TAG}"
        + json.dumps(
            {
                "v": 1,
                "items": [
                    {
                        "action": "new",
                        "anchors": ["user"],
                        "text": "用户决定 order_router.py 与 quote_sync.py 分开排查不合并守卫",
                    }
                ],
                "dismissed_inspiration_ids": ["insp_router_guard"],
            },
            ensure_ascii=False,
        )
        + f"{PROPOSAL_CLOSE_TAG}"
    )
    ext = extract_and_strip_body_proposal(raw_reply)
    assert ext.proposal is not None
    assert ext.proposal.dismissed_inspiration_ids == ("insp_router_guard",)
    assert PROPOSAL_OPEN_TAG not in ext.clean_reply

    commit_res = svc.add(
        {
            "user_id": "u1",
            "session_id": "SESS_7",
            "request_id": "turn_settle_1",
            "messages": [
                {
                    "role": "user",
                    "content": "这两个系统先不要合并守卫，分开查就行。",
                    "timestamp": "2026-08-07T10:00:00Z",
                }
            ],
            "inline_proposal": ext.proposal,
        }
    )
    assert commit_res["status"] == "committed"
    assert commit_res["inspiration_settlement"]["dismissed"][0]["status"] == "DISMISSED"
    rec_after = insp_store.get_material("insp_router_guard")
    assert rec_after is not None and rec_after.status == "DISMISSED"
    assert rec_after.pair_sig in insp_store.load_rejected_sigs()
    assert all(v == 0 for v in svc.repo.verify_integrity().values())


# ---------------------------------------------------------------------------
# 6. Egress Scrub, Internal ID Sanitizer, Mode Caps & Bitemporal H1 Isolation
# ---------------------------------------------------------------------------


def _syn_sk(*parts: str) -> str:
    """Assemble synthetic API-key fixture at runtime without static secret literals."""
    return "-".join(("sk", *parts))


def test_egress_scrub_mode_caps_and_bitemporal_h1_isolation(tmp_path: Path) -> None:
    syn_sk = _syn_sk("fixture", "12345678" + "90abcdef")
    store = TrueSpanStore()
    n1 = _add_sb(
        store,
        bid="B1",
        msg_idx=1,
        session_id="S1",
        text=f"支付回调签名校验异常，含 {syn_sk} 和 dev@example.com",
        ts="2026-07-01T10:00:00Z",
    )
    n2 = _add_sb(
        store,
        bid="B2",
        msg_idx=2,
        session_id="S2",
        text="通知服务表层状态与真实发送背离，联系 13812345678",
        ts="2026-07-04T10:00:00Z",
    )
    n_future = _add_sb(
        store,
        bid="B3",
        msg_idx=3,
        session_id="S3",
        text="未来切面之后的回执审计重构事件",
        ts="2026-08-20T10:00:00Z",
    )

    s1 = _make_stretch(
        sid="S1",
        sb_ids=[n1],
        sessions=["S1"],
        summary=f"支付回调签名校验异常含 {syn_sk} 与 dev@example.com",
        arc_type="SILENT_BLINDSPOT",
        tags=["PROXY_STATE_DIVERGENCE"],
        slot_p="预期签名校验通过",
        slot_r="实际代理状态与真实回调背离",
        slot_d="表层日志掩盖真实失败",
        slot_o="增加独立回执校验",
        occ="2026-07-01T10:00:00Z",
    )
    s2 = _make_stretch(
        sid="S2",
        sb_ids=[n2],
        sessions=["S2"],
        summary="通知服务表层成功但实际未送达，涉及 13812345678",
        arc_type="SILENT_BLINDSPOT",
        tags=["PROXY_STATE_DIVERGENCE"],
        slot_p="预期发送接口返回成功即送达",
        slot_r="实际代理状态与真实送达背离",
        slot_d="缺少独立回执核验",
        slot_o="引入独立回执审计",
        occ="2026-07-04T10:00:00Z",
    )
    s_future = _make_stretch(
        sid="S3",
        sb_ids=[n_future],
        sessions=["S3"],
        summary="未来切面之后的回执审计重构",
        arc_type="SILENT_BLINDSPOT",
        tags=["PROXY_STATE_DIVERGENCE"],
        slot_p="预期",
        slot_r="实际代理状态背离",
        slot_d="诊断",
        slot_o="引入独立回执审计",
        occ="2026-08-20T10:00:00Z",
    )
    lk_past = StretchLink(
        link_id="SL_PAST",
        stretch_a_id="S1",
        stretch_b_id="S2",
        link_kind="SURFACE2_ANALOGY",
        confidence=0.88,
        rationale="表层成功与真实状态背离",
        derived_known_at="2026-07-04T10:00:00Z",
    )
    lk_future = StretchLink(
        link_id="SL_FUTURE",
        stretch_a_id="S2",
        stretch_b_id="S3",
        link_kind="SURFACE2_ANALOGY",
        confidence=0.92,
        rationale="跨越切面的未来关联",
        derived_known_at="2026-08-20T10:00:00Z",
    )

    seen_prompts: list[str] = []

    def _check_llm(prompt: str) -> str:
        seen_prompts.append(prompt)
        assert not contains_secret(prompt)
        assert not extract_pii_matches(prompt)
        return json.dumps(
            [
                {
                    "cand_id": "C1",
                    "verdict": "ACCEPT",
                    "content": (
                        "基于 N1 与 S2 (SL_PAST, conf=0.88) 的结构对照，"
                        "建议核查回调与通知链路是否都需要独立回执校验？"
                    ),
                    "reason": "valid",
                }
            ],
            ensure_ascii=False,
        )

    insp_store = SQLiteInspirationStore(tmp_path / "egress.sqlite")
    res = discover_sleep_inspirations(
        store,
        [s1, s2, s_future],
        inspiration_store=insp_store,
        stretch_links=[lk_past, lk_future],
        encode_fn=lambda texts: local_ngram_encode(texts, dim=256),
        llm_fn=_check_llm,
        mode="DAYDREAM",
        as_of="2026-07-05T23:59:59Z",
        now="2026-07-05T23:59:59Z",
    )
    assert res["max_packages"] == 3
    assert res["funnel"]["egress_scrub_leaks"] == 0
    assert res["funnel"]["tombstone_refs"] == 0
    assert len(seen_prompts) == 1
    assert len(res["materials"]) == 1

    mat = res["materials"][0]
    assert isinstance(mat, InspirationMaterial)
    assert mat.content.startswith(EPISTEMIC_DOWNGRADE_PREFIX)
    assert not has_internal_leak(mat.content)
    assert "N1" not in mat.content and "S2" not in mat.content and "SL_PAST" not in mat.content

    for rec in res["records"]:
        assert n_future not in rec.support_sb_ids

    # Piggyback builder strictly enforces <= 420 tokens even under extreme inputs
    long_body = "这是一个非常长的待核实结构对照推演建议需要被安全截断到九十词元以内" * 5
    long_inst = build_body_piggyback_instruction(
        "work",
        open_frontier=[f"N{i}: " + "测试超长前沿推进记录内容" * 6 for i in range(1, 5)],
        awakened_candidates=[f"N{i}: " + "历史唤醒候选上下文内容" * 6 for i in range(10, 16)],
        canonical_facets=["策略回测", "实盘事故", "系统架构", "排障复盘"],
        inspiration_candidate=InspirationMaterial(
            material_id="insp_long_0001",
            content=f"{EPISTEMIC_DOWNGRADE_PREFIX} {long_body}",
        ),
    )
    assert estimate_prompt_tokens(long_inst) <= 420
    assert "[INSPIRATION_CANDIDATE id=insp_long_0001]" in long_inst

    with pytest.raises(ValueError):
        InspirationMaterial(material_id="", content="nonempty")
    with pytest.raises(ValueError):
        InspirationMaterial(material_id="insp_1", content="   ")


def test_atomic_wake_lease_migration_reclaim_idempotency_and_consumed_dismiss(
    tmp_path: Path,
) -> None:
    """Task 1.2: column migration, atomic wake lease, zombie reclaim & CONSUMED->DISMISSED."""
    import sqlite3
    from datetime import UTC, datetime, timedelta

    db_path = tmp_path / "legacy_insp.sqlite"
    # Create legacy schema WITHOUT reserved_wake_id / reserved_at / consumed_at
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE inspiration_materials (
            material_id TEXT PRIMARY KEY,
            pair_sig TEXT NOT NULL,
            trigger_kind TEXT NOT NULL,
            content TEXT NOT NULL,
            anchor_tree_ids_json TEXT NOT NULL DEFAULT '[]',
            support_sb_ids_json TEXT NOT NULL DEFAULT '[]',
            priority_score REAL NOT NULL DEFAULT 0.0,
            created_at TEXT NOT NULL,
            expires_at TEXT NOT NULL,
            status TEXT NOT NULL
        );
        """
    )
    conn.commit()
    conn.close()

    insp_store = SQLiteInspirationStore(db_path)
    # Verify ALTER TABLE migration added the 3 lease columns
    conn = sqlite3.connect(str(db_path))
    cols = {r[1] for r in conn.execute("PRAGMA table_info(inspiration_materials);").fetchall()}
    conn.close()
    assert {"reserved_wake_id", "reserved_at", "consumed_at"}.issubset(cols)

    store = TrueSpanStore()
    n1 = _add_sb(
        store,
        bid="B1",
        msg_idx=1,
        session_id="S1",
        text="order_router.py 静默吞异常导致重连超时",
        ts="2026-08-01T10:00:00Z",
    )
    n2 = _add_sb(
        store,
        bid="B2",
        msg_idx=2,
        session_id="S2",
        text="backup_sync.py 也出现静默吞异常告警缺失",
        ts="2026-08-03T10:00:00Z",
    )
    sig1 = compute_pairwise_root_signature(TRIGGER_CROSS_DOMAIN, n1, n2)
    insp_store.insert_material(
        InspirationRecord(
            material_id="insp_lease_1",
            pair_sig=sig1,
            trigger_kind=TRIGGER_CROSS_DOMAIN,
            content=sanitize_inspiration_content(
                "order_router.py 与 backup_sync.py 均出现静默吞异常，建议核查是否共用守卫？"
            ),
            support_sb_ids=(n1, n2),
            created_at="2026-08-05T08:00:00Z",
            expires_at="2026-08-20T08:00:00Z",
            status="PENDING",
            priority_score=0.95,
        )
    )

    t0 = datetime(2026, 8, 6, 10, 0, tzinfo=UTC)
    # 1. Atomic reserve + idempotent re-reserve
    m1 = insp_store.reserve_next("wake-1", now=t0, lease_ttl_minutes=30, store=store)
    assert m1 is not None and m1.material_id == "insp_lease_1"
    m1_again = insp_store.reserve_next(
        "wake-1", now=t0 + timedelta(minutes=1), lease_ttl_minutes=30, store=store
    )
    assert m1_again == m1

    # While RESERVED, another wake gets None AND pre-turn piggyback skips it
    assert (
        insp_store.reserve_next(
            "wake-2", now=t0 + timedelta(minutes=2), lease_ttl_minutes=30, store=store
        )
        is None
    )
    pre_mat, _ = select_preturn_inspiration_piggyback(
        "order_router.py 静默吞异常怎么排查",
        inspiration_store=insp_store,
        store=store,
        now=t0 + timedelta(minutes=2),
    )
    assert pre_mat is None

    # 2. Zombie lease timeout (> 30 min) auto-reclaims to PENDING and lets wake-2 lease it
    m2 = insp_store.reserve_next(
        "wake-2", now=t0 + timedelta(minutes=31), lease_ttl_minutes=30, store=store
    )
    assert m2 is not None and m2.material_id == "insp_lease_1"
    rec_after_reclaim = insp_store.get_material("insp_lease_1")
    assert rec_after_reclaim is not None and rec_after_reclaim.reserved_wake_id == "wake-2"

    # 3. Release returns RESERVED -> PENDING and clears reserved_wake_id
    rel_id = insp_store.release_for_wake("wake-2")
    assert rel_id == "insp_lease_1"
    rec_rel = insp_store.get_material("insp_lease_1")
    assert rec_rel is not None and rec_rel.status == "PENDING" and rec_rel.reserved_wake_id is None

    # 4. Re-reserve for wake-3 and consume (idempotent)
    m3 = insp_store.reserve_next(
        "wake-3", now=t0 + timedelta(minutes=35), lease_ttl_minutes=30, store=store
    )
    assert m3 is not None and m3.material_id == "insp_lease_1"
    c1 = insp_store.consume_for_wake("wake-3", now=t0 + timedelta(minutes=36))
    c2 = insp_store.consume_for_wake("wake-3", now=t0 + timedelta(minutes=37))
    assert c1 == "insp_lease_1" and c2 == "insp_lease_1"
    rec_cons = insp_store.get_material("insp_lease_1")
    assert (
        rec_cons is not None
        and rec_cons.status == "CONSUMED"
        and rec_cons.consumed_at is not None
    )
    # Re-reserving already-consumed wake-3 returns None and does not allocate new material
    assert (
        insp_store.reserve_next(
            "wake-3", now=t0 + timedelta(minutes=38), lease_ttl_minutes=30, store=store
        )
        is None
    )

    # 5. Cross-turn rebuttal: CONSUMED -> DISMISSED writes pair_sig & clears lease
    sb_before = [(b.global_id, b.text, b.lifecycle) for b in store.blocks]
    settled = settle_inspiration_feedback(
        insp_store,
        "insp_lease_1",
        "dismissed",
        reason="user_rejected_after_proactive",
        store=store,
        now=t0 + timedelta(hours=1),
    )
    assert settled["status"] == "DISMISSED"
    assert settled["dismissed"] is True
    assert settled["rejected_recorded"] is True
    assert settled["pair_sig"] == sig1
    rec_dis = insp_store.get_material("insp_lease_1")
    assert (
        rec_dis is not None
        and rec_dis.status == "DISMISSED"
        and rec_dis.reserved_wake_id is None
    )
    assert sig1 in insp_store.load_rejected_sigs()
    assert [(b.global_id, b.text, b.lifecycle) for b in store.blocks] == sb_before


def test_truespan_inspiration_http_endpoints_multitenant_security_and_sleep_watermark(
    tmp_path: Path,
) -> None:
    """Task 1.3: 4 HTTP endpoints, per_user isolation, abstract_only 403+audit, sleep watermark."""
    import sqlite3
    import threading
    import urllib.error
    import urllib.request

    from mr_mem_aml.config import RuntimeConfig
    from mr_mem_aml.server import _Server, make_handler
    from mr_mem_aml.truespan.security import PrincipalAuthPolicy
    from mr_mem_aml.truespan.tenant_pool import TenantTrueSpanPool

    llm_calls: list[str] = []

    def _counting_llm(prompt: str) -> str:
        llm_calls.append(prompt)
        return "[]"

    pool = TenantTrueSpanPool(
        data_dir=tmp_path / "mt_data",
        tenant_isolation="per_user",
        compile_profile="work",
        encode_fn=lambda texts: local_ngram_encode(texts, dim=256),
        compile_fn=_counting_llm,
        enable_audit=True,
    )
    cfg = RuntimeConfig(
        data_dir=tmp_path / "mt_data",
        compiler={"type": "command", "argv": ["true"]},
        host="127.0.0.1",
        port=0,
        engine_mode="truespan_v41",
        tenant_isolation="per_user",
    )
    auth = PrincipalAuthPolicy(
        scoped_tokens={
            "tok-full-all": {
                "principal_id": "agent_full",
                "user_ids": ["*"],
                "allowed_scopes": ["*"],
                "capabilities": ["memory.read", "memory.write", "memory.sleep"],
                "read_tier": "full",
            },
            "tok-public-abs": {
                "principal_id": "public_abs",
                "user_ids": ["*"],
                "allowed_scopes": ["*"],
                "capabilities": ["memory.read", "memory.write"],
                "read_tier": "abstract_only",
            },
        },
        host="127.0.0.1",
    )
    server = _Server(
        (cfg.host, cfg.port),
        make_handler(None, None, truespan_service=pool, auth_policy=auth),
    )
    port = server.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()

    def _post(
        path: str,
        body: dict[str, object],
        token: str = "tok-full-all",
    ) -> tuple[int, dict[str, object]]:
        req = urllib.request.Request(
            f"{base_url}{path}",
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {token}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    try:
        # Seed tenant user:xiyue and user:kayla with distinct records
        for uid, msg, mid, content_txt in (
            (
                "user:xiyue",
                "确定 xiyue 项目网关超时重试采用指数退避策略",
                "insp_xiyue_01",
                "网关超时重试链路与日志告警可能共用同一防抖配置，建议核查？",
            ),
            (
                "user:kayla",
                "确定 kayla 离线任务采用独立队列隔离重试",
                "insp_kayla_01",
                "离线队列与批处理校验可能存在相似死信隐患，建议核查？",
            ),
        ):
            st, res_add = _post(
                "/v1/memory/add",
                {
                    "user_id": uid,
                    "session_id": "s1",
                    "request_id": f"req-{uid}",
                    "messages": [
                        {"role": "user", "content": msg, "timestamp": "2026-08-01T10:00:00Z"},
                    ],
                    "inline_proposal": {
                        "v": 1,
                        "items": [{"action": "new", "anchors": ["user"], "text": msg}],
                    },
                },
            )
            assert st == 200 and res_add["status"] == "committed"
            with pool.lease(uid) as svc:
                svc.get_inspiration_store().insert_material(
                    InspirationRecord(
                        material_id=mid,
                        pair_sig=compute_pairwise_root_signature(TRIGGER_CROSS_DOMAIN, "N1", "N1"),
                        trigger_kind=TRIGGER_CROSS_DOMAIN,
                        content=sanitize_inspiration_content(content_txt),
                        support_sb_ids=("N1",),
                        created_at="2026-08-02T00:00:00Z",
                        expires_at="2099-08-20T00:00:00Z",
                        status="PENDING",
                        priority_score=0.90,
                    )
                )

        # 1. Security red line: abstract_only token & disallow_raw_spans=True both return 403
        for ep, payload in (
            ("/v1/memory/inspirations/reserve", {"user_id": "user:xiyue", "wake_id": "w-abs"}),
            ("/v1/memory/inspirations/consume", {"user_id": "user:xiyue", "wake_id": "w-abs"}),
            ("/v1/memory/inspirations/release", {"user_id": "user:xiyue", "wake_id": "w-abs"}),
            (
                "/v1/memory/inspirations/dismiss",
                {"user_id": "user:xiyue", "material_id": "insp_xiyue_01"},
            ),
        ):
            code_abs, _ = _post(ep, payload, token="tok-public-abs")
            assert code_abs == 403
            code_dis, _ = _post(ep, {**payload, "disallow_raw_spans": True}, token="tok-full-all")
            assert code_dis == 403

        # 2. Tenant-isolated reserve / release / consume / dismiss
        c_res, b_res = _post(
            "/v1/memory/inspirations/reserve",
            {"user_id": "user:xiyue", "wake_id": "wake-x1", "lease_ttl_minutes": 30},
        )
        assert c_res == 200 and b_res["ok"] is True
        mat_x = b_res["material"]
        assert isinstance(mat_x, dict) and mat_x["material_id"] == "insp_xiyue_01"

        c_k, b_k = _post(
            "/v1/memory/inspirations/reserve",
            {"user_id": "user:kayla", "wake_id": "wake-k1", "lease_ttl_minutes": 30},
        )
        assert c_k == 200
        mat_k = b_k["material"]
        assert isinstance(mat_k, dict) and mat_k["material_id"] == "insp_kayla_01"

        # Release kayla and confirm re-reservable; consume xiyue and dismiss post-consume
        c_rel, b_rel = _post(
            "/v1/memory/inspirations/release",
            {"user_id": "user:kayla", "wake_id": "wake-k1"},
        )
        assert c_rel == 200 and b_rel["material_id"] == "insp_kayla_01"

        c_con, b_con = _post(
            "/v1/memory/inspirations/consume",
            {"user_id": "user:xiyue", "wake_id": "wake-x1"},
        )
        assert c_con == 200 and b_con["material_id"] == "insp_xiyue_01"

        c_dism, b_dism = _post(
            "/v1/memory/inspirations/dismiss",
            {
                "user_id": "user:xiyue",
                "material_id": "insp_xiyue_01",
                "reason": "user_dismissed",
            },
        )
        assert c_dism == 200 and b_dism["ok"] is True and b_dism["dismissed"] is True
        assert isinstance(b_dism["pair_sig"], str) and b_dism["pair_sig"].startswith("pir_")

        # 3. /v1/memory/sleep watermark -> 0 LLM on repeat without new active SBs
        llm_calls.clear()
        c_sl1, b_sl1 = _post(
            "/v1/memory/sleep",
            {
                "user_id": "user:xiyue",
                "discover_inspirations": True,
                "inspiration_mode": "daydream",
            },
        )
        assert c_sl1 == 200 and isinstance(b_sl1.get("inspiration_report"), dict)
        rep1 = b_sl1["inspiration_report"]
        assert rep1["mode"] == "daydream"
        assert rep1["new_active_sbs"] == 1
        calls_after_1 = len(llm_calls)

        c_sl2, b_sl2 = _post(
            "/v1/memory/sleep",
            {
                "user_id": "user:xiyue",
                "discover_inspirations": True,
                "inspiration_mode": "dream",
            },
        )
        assert c_sl2 == 200 and isinstance(b_sl2.get("inspiration_report"), dict)
        rep2 = b_sl2["inspiration_report"]
        assert rep2["new_active_sbs"] == 0
        assert rep2["discovered_materials"] == 0
        assert len(llm_calls) == calls_after_1

        # 4. AuditLedger integrity & zero plaintext leakage
        assert pool.audit is not None
        ok_chain, count, err = pool.audit.verify_chain()
        assert ok_chain is True and err is None and count >= 10
        aconn = sqlite3.connect(str(pool.audit.path))
        all_meta = "\n".join(
            str(r[0]) for r in aconn.execute("SELECT meta_json FROM audit_events;").fetchall()
        )
        aconn.close()
        assert "防抖配置" not in all_meta
        assert "死信隐患" not in all_meta
    finally:
        server.shutdown()
        server.server_close()
        pool.close()


def test_p05_lce_narrow_derivation_rejection_and_semantic_unknown(tmp_path: Path) -> None:
    """P0.5: narrow REJECTED_DERIVATION auto-reopens on new evidence + audit reopen;
    Semantic UNKNOWN skips without poisoning rejected_inspirations."""
    store = TrueSpanStore()
    n1 = _add_sb(
        store,
        bid="B1",
        msg_idx=1,
        session_id="S_A",
        text="量化行情接口静默丢包后增设独立回执审计",
        ts="2026-08-01T10:00:00Z",
    )
    n2 = _add_sb(
        store,
        bid="B2",
        msg_idx=2,
        session_id="S_B",
        text="健康记账接口过严过滤后引入独立回执审计",
        ts="2026-08-05T10:00:00Z",
    )
    n3 = _add_sb(
        store,
        bid="B3",
        msg_idx=3,
        session_id="S_C",
        text="新增第三场独立回执审计证据",
        ts="2026-08-09T10:00:00Z",
    )
    insp_store = SQLiteInspirationStore(tmp_path / "p05_narrow_unknown.sqlite")
    sig = compute_pairwise_root_signature(TRIGGER_CROSS_DOMAIN, n1, n2)
    content = sanitize_inspiration_content(
        "量化行情静默丢包与健康记账过严过滤均依赖独立回执审计，建议核查？"
    )
    insp_store.insert_material(
        InspirationRecord(
            material_id="insp_narrow_1",
            pair_sig=sig,
            trigger_kind=TRIGGER_CROSS_DOMAIN,
            content=content,
            support_sb_ids=(n1, n2),
            created_at="2026-08-06T00:00:00Z",
            expires_at="2099-08-20T00:00:00Z",
            status="PENDING",
            priority_score=0.90,
        )
    )

    # 1. REJECTED_DERIVATION records ONLY narrow rejection (does NOT blacklist pair_sig)
    settled = settle_inspiration_feedback(
        insp_store,
        "insp_narrow_1",
        "REJECTED_DERIVATION",
        reason="wording premature on 2 supports",
        store=store,
        now="2026-08-06T01:00:00Z",
    )
    assert settled["status"] == "DISMISSED"
    assert settled["rejected_recorded"] is False
    assert insp_store.load_rejected_sigs() == set()
    rid = settled["derivation_rejection_id"]
    assert isinstance(rid, str) and rid.startswith("dpr_")
    assert insp_store.is_derivation_rejected(TRIGGER_CROSS_DOMAIN, content, (n1, n2)) is True
    # Auto-reopens automatically when new support evidence n3 joins!
    assert insp_store.is_derivation_rejected(TRIGGER_CROSS_DOMAIN, content, (n1, n2, n3)) is False
    # Audit-preserving explicit reopen lifts suppression while keeping row on disk
    assert insp_store.reopen_derivation_rejection(rid, authority_ref="user:ok") is True
    assert insp_store.is_derivation_rejected(TRIGGER_CROSS_DOMAIN, content, (n1, n2)) is False

    # 2. Semantic UNKNOWN verdict in discover_sleep_inspirations does NOT blacklist pair_sig
    s_a = _make_stretch(
        sid="S1",
        sb_ids=[n1],
        sessions=["S_A"],
        summary="量化静默丢包引入独立回执",
        arc_type="SILENT_BLINDSPOT",
        tags=["SILENT_DROP", "INDEPENDENT_RECEIPT_AUDIT"],
        slot_p="预期完整到达",
        slot_r="静默丢包无报错",
        slot_d="通道吞包",
        slot_o="增加独立回执对账",
        occ="2026-08-01T10:00:00Z",
    )
    s_b = _make_stretch(
        sid="S2",
        sb_ids=[n2],
        sessions=["S_B"],
        summary="健康记账过严过滤引入独立回执",
        arc_type="OVER_STRICT_GUARD",
        tags=["ASYMMETRIC_GUARD", "INDEPENDENT_RECEIPT_AUDIT"],
        slot_p="预期完整记账",
        slot_r="过严拦截漏记",
        slot_d="校验边界过紧",
        slot_o="增加独立回执对账",
        occ="2026-08-05T10:00:00Z",
    )
    link = StretchLink(
        link_id="SL_UNK_1",
        stretch_a_id="S1",
        stretch_b_id="S2",
        link_kind="SURFACE2_ANALOGY",
        confidence=0.92,
        rationale="独立回执同构",
        derived_known_at="2026-08-05T10:00:00Z",
    )
    res_unk = discover_sleep_inspirations(
        store,
        [s_a, s_b],
        inspiration_store=insp_store,
        stretch_links=[link],
        encode_fn=lambda ts: local_ngram_encode(ts, dim=256),
        llm_fn=lambda _p: json.dumps(
            [{"cand_id": "C1", "verdict": "UNKNOWN", "content": "", "reason": "need more proof"}]
        ),
        mode="DREAM",
        now="2026-08-06T02:00:00Z",
    )
    assert res_unk["funnel"]["llm_unknown"] == 1
    assert res_unk["materials"] == []
    assert insp_store.load_rejected_sigs() == set()


def test_p1_http_narrow_dismiss_and_reopen_endpoint(tmp_path: Path) -> None:
    """P1: HTTP /inspirations/dismiss supports narrow_only=True (REJECTED_DERIVATION)
    and /inspirations/reopen lifts narrow suppression with abstract_only 403 + audit chain."""
    import threading
    import urllib.error
    import urllib.request

    from mr_mem_aml.config import RuntimeConfig
    from mr_mem_aml.server import _Server, make_handler
    from mr_mem_aml.truespan.security import PrincipalAuthPolicy
    from mr_mem_aml.truespan.tenant_pool import TenantTrueSpanPool

    pool = TenantTrueSpanPool(
        data_dir=tmp_path / "p1_reopen",
        tenant_isolation="per_user",
        compile_profile="work",
        encode_fn=lambda texts: local_ngram_encode(texts, dim=256),
        enable_audit=True,
    )
    cfg = RuntimeConfig(
        data_dir=tmp_path / "p1_reopen",
        compiler={"type": "command", "argv": ["true"]},
        host="127.0.0.1",
        port=0,
        engine_mode="truespan_v41",
        tenant_isolation="per_user",
    )
    auth = PrincipalAuthPolicy(
        scoped_tokens={
            "tok-full": {
                "principal_id": "agent_full",
                "user_ids": ["*"],
                "allowed_scopes": ["*"],
                "capabilities": ["memory.read", "memory.write", "memory.sleep"],
                "read_tier": "full",
            },
            "tok-abs": {
                "principal_id": "pub_abs",
                "user_ids": ["*"],
                "allowed_scopes": ["*"],
                "capabilities": ["memory.read", "memory.write"],
                "read_tier": "abstract_only",
            },
        },
        host="127.0.0.1",
    )
    srv = _Server(
        (cfg.host, cfg.port),
        make_handler(None, None, truespan_service=pool, auth_policy=auth),
    )
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def _post(
        path: str, body: dict[str, object], tok: str = "tok-full"
    ) -> tuple[int, dict[str, object]]:
        req = urllib.request.Request(
            f"{base}{path}",
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {tok}"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    try:
        st, _ = _post(
            "/v1/memory/add",
            {
                "user_id": "u_nr",
                "session_id": "s1",
                "messages": [
                    {
                        "role": "user",
                        "content": "网关限流静默丢包后增加了独立回执核验",
                        "timestamp": "2026-08-01T10:00:00Z",
                    }
                ],
            },
        )
        assert st == 200
        content = sanitize_inspiration_content("两处链路均缺回执核验，建议核查？")
        with pool.lease("u_nr") as svc:
            svc.get_inspiration_store().insert_material(
                InspirationRecord(
                    material_id="insp_nr_1",
                    pair_sig=compute_pairwise_root_signature(TRIGGER_CROSS_DOMAIN, "N1", "N1"),
                    trigger_kind=TRIGGER_CROSS_DOMAIN,
                    content=content,
                    support_sb_ids=("N1",),
                    created_at="2026-08-02T00:00:00Z",
                    expires_at="2099-08-20T00:00:00Z",
                    status="PENDING",
                    priority_score=0.9,
                )
            )

        c_d, b_d = _post(
            "/v1/memory/inspirations/dismiss",
            {"user_id": "u_nr", "material_id": "insp_nr_1", "narrow_only": True},
        )
        assert c_d == 200 and b_d["dismissed"] is True and b_d["rejected_recorded"] is False
        rid = b_d["derivation_rejection_id"]
        assert isinstance(rid, str) and rid.startswith("dpr_")
        with pool.lease("u_nr") as svc:
            ist = svc.get_inspiration_store()
            assert ist.load_rejected_sigs() == set()
            assert ist.is_derivation_rejected(TRIGGER_CROSS_DOMAIN, content, ("N1",)) is True

        # abstract_only MUST be blocked with 403 on /reopen
        c_abs, _ = _post(
            "/v1/memory/inspirations/reopen",
            {"user_id": "u_nr", "rejection_id": rid},
            tok="tok-abs",
        )
        assert c_abs == 403

        c_ro, b_ro = _post(
            "/v1/memory/inspirations/reopen",
            {"user_id": "u_nr", "rejection_id": rid, "authority_ref": "user:review"},
        )
        assert c_ro == 200 and b_ro["reopened"] is True
        with pool.lease("u_nr") as svc:
            assert svc.get_inspiration_store().is_derivation_rejected(
                TRIGGER_CROSS_DOMAIN, content, ("N1",)
            ) is False
        assert pool.audit is not None and pool.audit.verify_chain()[0] is True
    finally:
        srv.shutdown()
        srv.server_close()
        pool.close()


def test_stage4_bugfixes_lineage_percolation_fallback_bridge_coarse_salad_and_prompt_clip(
    tmp_path: Path,
) -> None:
    """Regression suite for the 4 Stage-4 audit fixes:
    1) Fallback-card CROSS_SESSION_BRIDGE rejected & verified 0.76 SURFACE2_ANALOGY admitted.
    2) Fan-out `after` hub does not collapse independent branches onto N1 in canonical_lineage_root.
    3) Global coarse (arc, mech) bucket with unrelated slots emits 0 recurrence salad.
    4) _build_interpreter_prompt clips oversized summaries.
    """
    from mr_mem_aml.truespan.inspiration_trigger import _build_interpreter_prompt
    from mr_mem_aml.truespan.stretch import _deterministic_fallback_card

    store = TrueSpanStore()
    n_hub = _add_sb(
        store, bid="B1", msg_idx=1, session_id="S0",
        text="早期通用起点", ts="2026-07-01T10:00:00Z",
    )
    n_a1 = _add_sb(
        store, bid="B2", msg_idx=2, session_id="S1",
        text="量化行情链路静默漏报后加回执", ts="2026-08-01T10:00:00Z", after=[n_hub],
    )
    n_a2 = _add_sb(
        store, bid="B3", msg_idx=3, session_id="S1",
        text="量化回执告警补充校验", ts="2026-08-01T12:00:00Z", after=[n_a1],
    )
    n_b1 = _add_sb(
        store, bid="B4", msg_idx=4, session_id="S2",
        text="记账写库静默丢失后加独立对账", ts="2026-08-05T10:00:00Z", after=[n_hub],
    )
    n_c1 = _add_sb(
        store, bid="B5", msg_idx=5, session_id="S3",
        text="食材采购清单与厨房库存整理", ts="2026-08-08T10:00:00Z", after=[n_hub],
    )

    # Fix 2: Fan-out hub N1 has 3 after-children -> branches stay isolated (NOT collapsed to N1),
    # while linear tail append n_a2 -> n_a1 still resolves to n_a1!
    r_a2 = canonical_lineage_root(n_a2, store)
    r_b1 = canonical_lineage_root(n_b1, store)
    r_c1 = canonical_lineage_root(n_c1, store)
    assert r_a2 == n_a1 and r_b1 == n_b1 and r_c1 == n_c1
    assert len({r_a2, r_b1, r_c1}) == 3

    long_summary = "超长摘要背景" * 500
    s_a = _make_stretch(
        sid="S1", sb_ids=[n_a1, n_a2], sessions=["S1"], summary=long_summary,
        arc_type="SILENT_BLINDSPOT", tags=["SILENT_DROP"],
        slot_p="预期表层心跳绿灯代表下游入库成功",
        slot_r="消息通道静默吞包导致下游真实入库归零",
        slot_d="核对落盘行数揭穿假健康假象",
        slot_o="改为下游持久化回执驱动重试与告警",
        occ="2026-08-01T12:00:00Z",
    )
    s_b = _make_stretch(
        sid="S2", sb_ids=[n_b1], sessions=["S2"], summary="记账链路假成功漏落库改为对账核验",
        arc_type="SILENT_BLINDSPOT", tags=["SILENT_DROP"],
        slot_p="预期接口返回成功代表写入持久层完成",
        slot_r="静默丢弃改写请求导致底层真实台账缺失",
        slot_d="对照持久层流水揭穿表层成功误判",
        slot_o="改为底层独立存储回执校验并补录对齐",
        occ="2026-08-05T10:00:00Z",
    )
    s_c = _make_stretch(
        sid="S3", sb_ids=[n_c1], sessions=["S3"], summary="周末买菜与冰箱食材库存整理",
        arc_type="SILENT_BLINDSPOT", tags=["SILENT_DROP"],
        slot_p="计划按周菜单采购新鲜蔬果",
        slot_r="冰箱蔬菜腐坏未及时清点造成浪费",
        slot_d="翻看保鲜层标签确认过期批次",
        slot_o="改为按两日频次少量采购并贴日期条",
        occ="2026-08-08T10:00:00Z",
    )
    # Build two fallback stretches joined by a fake 0.99 CROSS_SESSION_BRIDGE
    n_f1 = _add_sb(
        store, bid="B6", msg_idx=6, session_id="S4",
        text="早餐排查记录", ts="2026-08-09T10:00:00Z",
    )
    n_f2 = _add_sb(
        store, bid="B7", msg_idx=7, session_id="S5",
        text="晚餐排查记录", ts="2026-08-10T10:00:00Z",
    )
    s_f1 = _make_stretch(
        sid="S4", sb_ids=[n_f1], sessions=["S4"], summary="早餐",
        arc_type="DRIFTED_CHAIN", tags=[],
        slot_p="", slot_r="", slot_d="", slot_o="", occ="2026-08-09T10:00:00Z",
    )
    s_f2 = _make_stretch(
        sid="S5", sb_ids=[n_f2], sessions=["S5"], summary="晚餐",
        arc_type="DRIFTED_CHAIN", tags=[],
        slot_p="", slot_r="", slot_d="", slot_o="", occ="2026-08-10T10:00:00Z",
    )
    for st in (s_f1, s_f2):
        c_fb = _deterministic_fallback_card(store, st, [])
        st.arc_type, st.operator_tags = c_fb.arc_type, list(c_fb.operator_tags)
        st.slot_expectation = c_fb.slot_expectation
        st.slot_rupture = c_fb.slot_rupture
        st.slot_diagnosis = c_fb.slot_diagnosis
        st.slot_operator = c_fb.slot_operator

    lk_fake_fb = StretchLink(
        link_id="SL_FAKE_FB", stretch_a_id="S4", stretch_b_id="S5",
        link_kind="CROSS_SESSION_BRIDGE", confidence=0.99, rationale="fallback clone",
        derived_known_at="2026-08-10T10:00:00Z",
    )
    lk_real_analogy = StretchLink(
        link_id="SL_REAL_76", stretch_a_id="S1", stretch_b_id="S2",
        link_kind="SURFACE2_ANALOGY", confidence=0.76,
        rationale="表层成功掩盖静默丢弃并引入独立回执",
        derived_known_at="2026-08-05T10:00:00Z",
    )

    insp_store = SQLiteInspirationStore(tmp_path / "stage4_fixes.sqlite")
    seen_prompts: list[str] = []

    def _spy(prompt: str) -> str:
        seen_prompts.append(prompt)
        return json.dumps(
            [
                {
                    "cand_id": "C1",
                    "verdict": "ACCEPT",
                    "content": (
                        "两套链路均因表层成功掩盖静默丢弃，"
                        "建议核查是否统一抽取独立回执校验？"
                    ),
                    "reason": "ok",
                }
            ],
            ensure_ascii=False,
        )

    res = discover_sleep_inspirations(
        store,
        [s_a, s_b, s_c, s_f1, s_f2],
        inspiration_store=insp_store,
        stretch_links=[lk_fake_fb, lk_real_analogy],
        encode_fn=lambda ts: local_ngram_encode(ts, dim=256),
        llm_fn=_spy,
        mode="DREAM",
        now="2026-08-11T00:00:00Z",
    )
    # Fix 1: Fake 0.99 fallback bridge blocked; real 0.76 SURFACE2_ANALOGY admitted!
    assert res["funnel"]["raw_candidates_by_trigger"][TRIGGER_CROSS_DOMAIN] == 1
    assert len(res["records"]) == 1
    assert set(res["records"][0].support_sb_ids) == {n_a1, n_a2, n_b1}
    # Fix 3: Unrelated 3rd stretch s_c prevents global (SILENT_BLINDSPOT, SILENT_DROP) salad!
    assert res["funnel"]["raw_candidates_by_trigger"][TRIGGER_SURFACE3_RECURRENCE] == 0
    # Fix 4: Oversized 3,000-char summary clipped inside interpreter prompt!
    assert len(seen_prompts) == 1 and len(seen_prompts[0]) < 2200
    cand_clip = InspirationCandidate(
        trigger_kind=TRIGGER_CROSS_DOMAIN,
        support_sb_ids=(n_a1, n_b1),
        stretches=(s_a, s_b),
    )
    clipped_p, _ = _build_interpreter_prompt([("C1", cand_clip)], store=store)
    assert len(clipped_p) < 2200
    assert "严禁把未证实落地的改动" in clipped_p
    assert "反事实增量铁律" in clipped_p
    assert "具体靶点铁律" in clipped_p

    # Closeout: default proactive DREAM excludes same-domain CROSS_SESSION_BRIDGE (retrieval-only);
    # opt-in include_same_domain_bridges=True still enforces the >=48h gap when n>=8.
    from mr_mem_aml.truespan.inspiration_trigger import _discover_cross_domain_bridge_candidates

    pad = [
        _make_stretch(
            sid=f"SP{k}", sb_ids=[n_hub], sessions=[f"SP_{k}"], summary=f"填充{k}",
            arc_type="SILENT_BLINDSPOT", tags=["SILENT_DROP"],
            slot_p="预期", slot_r="表层代理信号背离真实状态", slot_d="核对",
            slot_o="改为独立回执审计核验", occ=f"2026-07-{10+k:02d}T10:00:00Z",
        )
        for k in range(6)
    ]
    s_ov1 = _make_stretch(
        sid="SOV1", sb_ids=[n_a1], sessions=["S1"], summary="隔夜段一",
        arc_type="SILENT_BLINDSPOT", tags=["SILENT_DROP"],
        slot_p="预期", slot_r="表层代理信号背离真实状态", slot_d="核对",
        slot_o="改为独立回执审计核验", occ="2026-09-04T18:00:00Z",
    )
    s_ov2 = _make_stretch(
        sid="SOV2", sb_ids=[n_b1], sessions=["S2"], summary="隔夜段二",
        arc_type="SILENT_BLINDSPOT", tags=["SILENT_DROP"],
        slot_p="预期", slot_r="表层代理信号背离真实状态", slot_d="核对",
        slot_o="改为独立回执审计核验", occ="2026-09-05T10:00:00Z",  # 16h later
    )
    s_md = _make_stretch(
        sid="SMD", sb_ids=[n_c1], sessions=["S3"], summary="跨日段三",
        arc_type="SILENT_BLINDSPOT", tags=["SILENT_DROP"],
        slot_p="预期", slot_r="表层代理信号背离真实状态", slot_d="核对",
        slot_o="改为独立回执审计核验", occ="2026-09-08T10:00:00Z",  # 88h later
    )
    lk_overnight = StretchLink(
        link_id="SL_OV16", stretch_a_id="SOV1", stretch_b_id="SOV2",
        link_kind="CROSS_SESSION_BRIDGE", confidence=0.88, rationale="隔夜续做",
        derived_known_at="2026-09-05T10:00:00Z",
    )
    lk_multiday = StretchLink(
        link_id="SL_MD88", stretch_a_id="SOV1", stretch_b_id="SMD",
        link_kind="CROSS_SESSION_BRIDGE", confidence=0.88, rationale="多日复发合龙",
        derived_known_at="2026-09-08T10:00:00Z",
    )
    default_cands = _discover_cross_domain_bridge_candidates(
        [*pad, s_ov1, s_ov2, s_md], [lk_overnight, lk_multiday], project_forest=None
    )
    assert default_cands == []
    optin_cands = _discover_cross_domain_bridge_candidates(
        [*pad, s_ov1, s_ov2, s_md],
        [lk_overnight, lk_multiday],
        project_forest=None,
        include_same_domain_bridges=True,
    )
    assert [c.metadata["link_id"] for c in optin_cands] == ["SL_MD88"]



