"""Slice 1 tests: Epistemic Stance, Propositional Time Terminator & Dual-Axis Evolution.

Covers `docs/LCE_FROZEN.md` (§3, §4, §4.1), `docs/LCE_DESIGN.md` (§3.1, §4.5, §4.8),
Path B Inspiration / Cognition eligibility gates, BGE Red-Team regression cases,
bitemporal `as_of` anti-hindsight, legacy backfill, and zero-residual cascade purge.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from mr_mem.memory.semantic_contracts import EpistemicStatus as CoreEpistemicStatus
from mr_mem.memory.semantic_contracts import TemporalScope as CoreTemporalScope
from mr_mem_aml.truespan.cognition_compiler import (
    CognitionCompileCandidate,
    ParsedCognitionProposal,
    discover_cognition_candidates,
    evaluate_and_commit_proposal,
)
from mr_mem_aml.truespan.epistemic_classifier import (
    ensure_store_epistemic_backfilled,
    extract_stated_deadline_iso,
)
from mr_mem_aml.truespan.epistemic_store import (
    EpistemicStatus,
    EvolutionKind,
    SQLiteEpistemicStore,
    TemporalScope,
    TerminatorSide,
)
from mr_mem_aml.truespan.inspiration_store import SQLiteInspirationStore
from mr_mem_aml.truespan.inspiration_trigger import (
    TRIGGER_CROSS_DOMAIN,
    TRIGGER_PREFIX_HAZARD,
    InspirationCandidate,
    check_inspiration_hard_gates,
    discover_sleep_inspirations,
)
from mr_mem_aml.truespan.purge import purge_truespan_store
from mr_mem_aml.truespan.service import TrueSpanV41Service
from mr_mem_aml.truespan.stretch import Stretch, StretchLink


def _det_encode(texts: list[str], *, dim: int = 64) -> np.ndarray:
    out = np.zeros((len(texts), dim), dtype=np.float32)
    for row_i, txt in enumerate(texts):
        low = str(txt or "").lower()
        grams = [tok for tok in low.split() if len(tok) >= 2]
        cjk = [ch for ch in low if "\u4e00" <= ch <= "\u9fff"]
        grams.extend(cjk[i] + cjk[i + 1] for i in range(max(0, len(cjk) - 1)))
        if not grams:
            grams = [low or "empty"]
        for g in grams:
            h = hashlib.sha256(g.encode("utf-8")).digest()
            idx = int.from_bytes(h[:2], "little") % dim
            sign = 1.0 if (h[2] & 1) == 0 else -1.0
            out[row_i, idx] += sign
        norm = float(np.linalg.norm(out[row_i]))
        if norm > 1e-8:
            out[row_i] /= norm
    return out


def _make_service(tmp_path: Path, **kwargs: Any) -> TrueSpanV41Service:
    return TrueSpanV41Service(
        sqlite_path=tmp_path / "epistemic_test.sqlite",
        encode_fn=_det_encode,
        vector_dim=64,
        add_fallback_mode="deterministic",
        decision_filter=None,
        **kwargs,
    )


def _add_turn(
    svc: TrueSpanV41Service,
    *,
    session_id: str,
    text: str,
    timestamp: str,
    user_id: str = "u1",
    scope: str | None = None,
    source_kind: str | None = None,
    updates: list[str] | None = None,
    after: list[str] | None = None,
    standing: bool = False,
    extra: dict[str, Any] | None = None,
) -> str:
    msg: dict[str, Any] = {
        "role": "user",
        "speaker": "User",
        "content": text,
        "timestamp": timestamp,
    }
    if source_kind is not None:
        msg["source_kind"] = source_kind
    payload: dict[str, Any] = {
        "user_id": user_id,
        "session_id": session_id,
        "messages": [msg],
    }
    if scope is not None:
        payload["scope"] = scope
    if updates or after or standing:
        item: dict[str, Any] = {
            "action": "updates" if updates else "new",
            "anchors": ["user"],
            "text": text,
        }
        if updates:
            item["updates"] = updates
            item["target_id"] = updates[0]
        if after:
            item["after"] = after
        if standing:
            item["standing"] = True
        payload["inline_proposal"] = {"v": 1, "items": [item]}
    if extra:
        payload.update(extra)
    res = svc.add(payload)
    assert res["status"] == "committed", res
    return str(res["touched_ids"][0])


def test_reuses_core_epistemic_and_temporal_enums_without_duplication() -> None:
    """LCE_DESIGN.md §3.1: reuse core EpistemicStatus and TemporalScope directly."""
    assert EpistemicStatus is CoreEpistemicStatus
    assert list(EpistemicStatus) == list(CoreEpistemicStatus)
    assert TemporalScope is CoreTemporalScope


def test_lce_frozen_section4_one_level_deadline_and_iceland_nested_guard() -> None:
    """LCE_FROZEN.md §4: parse 1-level plan deadlines; never drill into nested speech."""
    assert (
        extract_stated_deadline_iso(
            "我今天说三年之前我说十年前去过冰岛",
            "2026-10-31T10:00:00Z",
            is_future_plan=True,
        )
        is None
    )
    assert extract_stated_deadline_iso("计划明天 19:00 吃饭", "", is_future_plan=True) is None
    dl = extract_stated_deadline_iso(
        "约了明天 19:00 和团队聚餐",
        "2026-05-06T10:00:00Z",
        is_future_plan=True,
    )
    assert dl == "2026-05-07T19:00:00Z"
    assert (
        extract_stated_deadline_iso(
            "2026-05-07 19:00 已经完成了上线发布",
            "2026-05-07T20:00:00Z",
            is_future_plan=False,
        )
        is None
    )


def test_terminator_dynamic_day_to_past_deadline_and_settlement(tmp_path: Path) -> None:
    """LCE_FROZEN §3 & §4.5/§4.8: terminator moves by time/settles; expired != confirmed."""
    svc = _make_service(tmp_path)
    try:
        n_dec = _add_turn(
            svc,
            session_id="s1",
            timestamp="2026-05-06T09:00:00Z",
            text="决定把默认持久化引擎锁死为本地 WAL 模式，不再变更。",
            standing=True,
        )
        n_plan = _add_turn(
            svc,
            session_id="s1",
            timestamp="2026-05-06T10:00:00Z",
            text="计划明天 19:00 飞往葡萄牙度假。",
        )
        n_intent = _add_turn(
            svc,
            session_id="s2",
            timestamp="2026-05-06T11:00:00Z",
            text="想买一台新的轻薄笔记本电脑。",
        )

        ep = svc.get_epistemic_store()
        store = svc.runtime.store
        v_dec = ep.evaluate_sb(n_dec, now="2026-05-06T09:05:00Z", store=store)
        assert v_dec is not None
        assert v_dec.side is TerminatorSide.PAST
        assert v_dec.confirmed_happened is True
        assert v_dec.eligible_as_executed_fact is True

        v_before = ep.evaluate_sb(n_plan, now="2026-05-07T12:00:00Z", store=store)
        assert v_before is not None
        assert v_before.epistemic_status is EpistemicStatus.PLANNED
        assert v_before.side is TerminatorSide.DAY
        assert v_before.confirmed_happened is False
        assert v_before.eligible_as_open_target is True
        assert v_before.eligible_as_executed_fact is False

        # After deadline passes with NO follow-up: frozen to PAST, still NOT confirmed!
        v_after = ep.evaluate_sb(n_plan, now="2026-05-08T08:00:00Z", store=store)
        assert v_after is not None
        assert v_after.side is TerminatorSide.PAST
        assert v_after.confirmed_happened is False
        assert v_after.eligible_as_executed_fact is False
        assert v_after.eligible_as_open_target is False

        # Timeless intention stays DAY even a year later without settlement
        v_later = ep.evaluate_sb(n_intent, now="2027-05-06T12:00:00Z", store=store)
        assert v_later is not None
        assert v_later.side is TerminatorSide.DAY
        assert v_later.confirmed_happened is False

        n_settle = _add_turn(
            svc,
            session_id="s3",
            timestamp="2026-05-12T15:00:00Z",
            text="测试后发现旧笔记本还能流畅运行，决定不买了。",
            after=[n_intent],
        )
        v_pre = ep.evaluate_sb(
            n_intent,
            now="2026-05-10T00:00:00Z",
            as_of="2026-05-10T00:00:00Z",
            store=store,
        )
        assert v_pre is not None and v_pre.side is TerminatorSide.DAY

        v_post = ep.evaluate_sb(n_intent, now="2026-05-13T00:00:00Z", store=store)
        assert v_post is not None
        assert v_post.side is TerminatorSide.PAST
        assert v_post.settled_by_ids == (n_settle,)
        # Cancelled settlement freezes into PAST without pretending the plan executed
        assert v_post.confirmed_happened is False
        assert all(v == 0 for v in svc.repo.verify_integrity().values())
    finally:
        svc.close()


def test_lce_frozen_section41_zero_terminator_leak_into_qa_readout(tmp_path: Path) -> None:
    """LCE_FROZEN §4.1: terminator fields stay memory-side and never leak into QA search output."""
    svc = _make_service(tmp_path)
    try:
        n1 = _add_turn(
            svc,
            session_id="s1",
            timestamp="2026-05-06T10:00:00Z",
            text="计划明天 19:00 去葡萄牙旅行。",
        )
        _add_turn(
            svc,
            session_id="s2",
            timestamp="2026-05-08T10:00:00Z",
            text="已经顺利抵达葡萄牙并入住了市中心酒店。",
            after=[n1],
            extra={"settles": [n1]},
        )
        res = svc.search(
            {
                "user_id": "u1",
                "query": "葡萄牙旅行安排和进展是什么",
                "overview_mode": "always",
            }
        )
        assert len(res.get("summaries") or []) >= 1
        assert len(res.get("spans") or []) >= 1
        surfaces = [
            json.dumps(res.get("summaries") or [], ensure_ascii=False),
            json.dumps(res.get("spans") or [], ensure_ascii=False),
            json.dumps(res.get("standing_blocks") or [], ensure_ascii=False),
            json.dumps(res.get("data") or [], ensure_ascii=False),
            str((res.get("macro_overview") or {}).get("rendered_text") or ""),
        ]
        blob = "\n".join(surfaces).lower()
        assert "葡萄牙" in blob
        for forbidden in (
            "[confirmed",
            "[likely",
            "later settled",
            "stated_deadline",
            "epistemic_status",
            "terminator",
            "[day]",
            "[past]",
        ):
            assert forbidden not in blob, f"Terminator token {forbidden!r} leaked into QA readout"
    finally:
        svc.close()


def test_dual_axis_evolution_state_change_vs_correction_retraction(tmp_path: Path) -> None:
    """Puzzle 3a: STATE_CHANGE preserves history; CORRECTION_RETRACTION retracts post-correction."""
    svc = _make_service(tmp_path)
    try:
        n_redis = _add_turn(
            svc,
            session_id="s1",
            timestamp="2026-05-01T10:00:00Z",
            text="线上缓存层采用 Redis 集群承担热数据读取。",
        )
        n_sqlite = _add_turn(
            svc,
            session_id="s2",
            timestamp="2026-05-05T10:00:00Z",
            text="因为内存成本飙升，把线上缓存层从 Redis 切换到本地 SQLite WAL。",
            updates=[n_redis],
        )
        n_wrong = _add_turn(
            svc,
            session_id="s3",
            timestamp="2026-05-02T10:00:00Z",
            text="技术周会安排在每周二下午召开。",
        )
        n_corr = _add_turn(
            svc,
            session_id="s4",
            timestamp="2026-05-06T10:00:00Z",
            text="正式订正：之前记错了，技术周会一直在每周三下午，从来没改到周二。",
            updates=[n_wrong],
        )

        ep = svc.get_epistemic_store()
        store = svc.runtime.store
        _, in_redis = ep.evolution_edges_for(n_redis)
        assert len(in_redis) == 1
        assert in_redis[0].src_id == n_sqlite
        assert in_redis[0].evolution_kind is EvolutionKind.STATE_CHANGE

        _, in_wrong = ep.evolution_edges_for(n_wrong)
        assert len(in_wrong) == 1
        assert in_wrong[0].src_id == n_corr
        assert in_wrong[0].evolution_kind is EvolutionKind.CORRECTION_RETRACTION

        v_redis = ep.evaluate_sb(n_redis, now="2026-05-10T00:00:00Z", store=store)
        assert v_redis is not None
        assert v_redis.retracted_by_correction is False
        assert v_redis.eligible_as_executed_fact is True

        # Strict anti-hindsight before correction known_at
        ret_early, by_early = ep.is_retracted_by_correction(
            n_wrong, as_of="2026-05-04T00:00:00Z", store=store
        )
        assert ret_early is False and by_early == ()

        # Post-correction: retracted for Path B, preserved non-destructively in canonical store
        ret_late, by_late = ep.is_retracted_by_correction(
            n_wrong, as_of="2026-05-10T00:00:00Z", store=store
        )
        assert ret_late is True and by_late == (n_corr,)
        v_wrong_late = ep.evaluate_sb(
            n_wrong,
            now="2026-05-10T00:00:00Z",
            as_of="2026-05-10T00:00:00Z",
            store=store,
        )
        assert v_wrong_late is not None
        assert v_wrong_late.eligible_as_executed_fact is False
        assert n_wrong in store.block_by_id

        snap_early = svc.epistemic_snapshot({"user_id": "u1", "as_of": "2026-05-04T00:00:00Z"})
        assert snap_early["counts"]["retracted"] == 0
        snap_late = svc.epistemic_snapshot({"user_id": "u1", "as_of": "2026-05-10T00:00:00Z"})
        assert snap_late["counts"]["retracted"] == 1
        assert len(snap_late["evolution_edges"]) == 2
    finally:
        svc.close()


def test_bge_redteam_path_b_epistemic_gates_on_inspirations(tmp_path: Path) -> None:
    """Blocks unimplemented proposals/pasted specs from analogy & allows bright Thread hazards."""
    svc = _make_service(tmp_path)
    try:
        n_hist = _add_turn(
            svc,
            session_id="sess_hist",
            timestamp="2026-03-10T10:00:00Z",
            text="实测发现重启子网关进程后仍读旧守护环境变量，改为冷加载配置文件并验证修复。",
        )
        n_hist2 = _add_turn(
            svc,
            session_id="sess_hist2",
            timestamp="2026-04-12T10:00:00Z",
            text="量化面板手动刷新未清后端快照导致展示陈旧净值，改为全量重算并跑通。",
        )
        n_prop = _add_turn(
            svc,
            session_id="sess_prop",
            timestamp="2026-05-01T10:00:00Z",
            text="提案草案：计划给子进程重载链路增加缓存热加载层，尚未开发落地验证。",
        )
        n_pasted = _add_turn(
            svc,
            session_id="sess_pasted",
            timestamp="2026-05-02T10:00:00Z",
            text="外部需求规格摘录：网关服务热重载期间需保证环境变量一致性与零陈旧缓存。",
            source_kind="pasted_external",
        )
        n_false = _add_turn(
            svc,
            session_id="sess_false",
            timestamp="2026-03-15T10:00:00Z",
            text="实测网关重连后丢失了所有历史状态表。",
        )
        _add_turn(
            svc,
            session_id="sess_false_fix",
            timestamp="2026-03-16T10:00:00Z",
            text="正式订正：之前日志看错了，网关重连从未丢失历史状态表。",
            updates=[n_false],
        )

        store = svc.runtime.store
        ep = svc.get_epistemic_store()
        now_iso = "2026-05-03T12:00:00Z"

        def _mk_stretch(
            sid: str, gid: str, sess: str, ts: str, *, closed: bool = True
        ) -> Stretch:
            return Stretch(
                stretch_id=sid,
                session_ids=[sess],
                member_sb_ids=[gid],
                head_sb_id=gid,
                tail_sb_id=gid,
                occurred_start=ts,
                occurred_end=ts,
                known_at=ts,
                is_closed=closed,
                is_process_bearing=True,
                stretch_summary=store.block_by_id[gid].text,
                arc_type="SILENT_BLINDSPOT",
                operator_tags=["STATE_STALENESS"],
                slot_expectation="局部重载即可同步最新配置",
                slot_rupture="子模块局部重启或刷新未清理父层陈旧缓存导致静默读旧值",
                slot_diagnosis="对比运行态快照发现父级状态未随局部刷新更新",
                slot_operator="改为冷加载或全量重算消除陈旧父级状态依赖",
                stretch_sha256=f"sha_{sid}",
            )

        st_hist = _mk_stretch("S416", n_hist, "sess_hist", "2026-03-10T10:00:00Z")
        st_hist2 = _mk_stretch("S634", n_hist2, "sess_hist2", "2026-04-12T10:00:00Z")
        st_prop = _mk_stretch("S714", n_prop, "sess_prop", "2026-05-01T10:00:00Z")
        st_pasted = _mk_stretch(
            "S807", n_pasted, "sess_pasted", "2026-05-02T10:00:00Z", closed=False
        )
        st_false = _mk_stretch("S999", n_false, "sess_false", "2026-03-15T10:00:00Z")

        # 1. Unimplemented proposal S714 as SURFACE2_ANALOGY -> BLOCKED at H2
        cand_prop = InspirationCandidate(
            trigger_kind=TRIGGER_CROSS_DOMAIN,
            support_sb_ids=(n_prop, n_hist),
            stretches=(st_prop, st_hist),
        )
        g1 = check_inspiration_hard_gates(cand_prop, store, epistemic_store=ep, now=now_iso)
        assert not g1.passed and g1.failed_gate == "H2"
        assert "epistemic_unconfirmed_precedent:S714" in g1.reason

        # 2. Pasted external spec S807 as SURFACE2_ANALOGY -> BLOCKED at H2
        cand_pasted = InspirationCandidate(
            trigger_kind=TRIGGER_CROSS_DOMAIN,
            support_sb_ids=(n_pasted, n_hist),
            stretches=(st_pasted, st_hist),
        )
        g2 = check_inspiration_hard_gates(cand_pasted, store, epistemic_store=ep, now=now_iso)
        assert not g2.passed and g2.failed_gate == "H2"

        # 3. Retracted claim S999 as SURFACE2_ANALOGY -> BLOCKED at H1
        cand_ret = InspirationCandidate(
            trigger_kind=TRIGGER_CROSS_DOMAIN,
            support_sb_ids=(n_false, n_hist),
            stretches=(st_false, st_hist),
        )
        g3 = check_inspiration_hard_gates(cand_ret, store, epistemic_store=ep, now=now_iso)
        assert not g3.passed and g3.failed_gate == "H1"
        assert "retracted_by_correction" in g3.reason

        # 4. Bright-side DAY plan S714 warned by executed S416 (PREFIX_HAZARD_CHECK) -> PASSES
        cand_hz_ok = InspirationCandidate(
            trigger_kind=TRIGGER_PREFIX_HAZARD,
            support_sb_ids=(n_prop, n_hist),
            stretches=(st_prop, st_hist),
        )
        g4 = check_inspiration_hard_gates(cand_hz_ok, store, epistemic_store=ep, now=now_iso)
        assert g4.passed, g4

        # 5. Closed-past S634 vs closed-past S416 as PREFIX_HAZARD_CHECK -> BLOCKED at H2
        cand_hz_closed = InspirationCandidate(
            trigger_kind=TRIGGER_PREFIX_HAZARD,
            support_sb_ids=(n_hist2, n_hist),
            stretches=(st_hist2, st_hist),
        )
        g5 = check_inspiration_hard_gates(cand_hz_closed, store, epistemic_store=ep, now=now_iso)
        assert not g5.passed and g5.failed_gate == "H2"
        assert "epistemic_closed_or_non_target:S634" in g5.reason

        # 6. Confirmed S634 vs confirmed S416 as SURFACE2_ANALOGY -> PASSES
        cand_ok = InspirationCandidate(
            trigger_kind=TRIGGER_CROSS_DOMAIN,
            support_sb_ids=(n_hist2, n_hist),
            stretches=(st_hist2, st_hist),
        )
        g6 = check_inspiration_hard_gates(cand_ok, store, epistemic_store=ep, now=now_iso)
        assert g6.passed, g6

        # 7. End-to-end discover_sleep_inspirations keeps analogy & blocks retracted/pasted
        insp_store = SQLiteInspirationStore(svc.sqlite_path)
        links = [
            StretchLink(
                link_id="L_BAD",
                stretch_a_id="S714",
                stretch_b_id="S416",
                link_kind="SURFACE2_ANALOGY",
                confidence=0.90,
                derived_known_at="2026-05-02T00:00:00Z",
            ),
            StretchLink(
                link_id="L_GOOD",
                stretch_a_id="S634",
                stretch_b_id="S416",
                link_kind="SURFACE2_ANALOGY",
                confidence=0.90,
                derived_known_at="2026-04-13T00:00:00Z",
            ),
        ]
        disc = discover_sleep_inspirations(
            store,
            [st_hist, st_hist2, st_prop, st_pasted, st_false],
            inspiration_store=insp_store,
            stretch_links=links,
            encode_fn=_det_encode,
            llm_fn=None,
            mode="DREAM",
            now=now_iso,
            allow_deterministic_offline_accept=True,
            epistemic_store=ep,
        )
        mat_pairs = {tuple(sorted(r.support_sb_ids)) for r in disc["records"]}
        assert tuple(sorted((n_hist2, n_hist))) in mat_pairs
        assert tuple(sorted((n_false, n_hist))) not in mat_pairs
        assert tuple(sorted((n_pasted, n_hist))) not in mat_pairs
        # Also verify S714<->S416 survived ONLY as PREFIX_HAZARD_CHECK (never CROSS_DOMAIN_BRIDGE)
        cross_pairs = {
            tuple(sorted(r.support_sb_ids))
            for r in disc["records"]
            if r.trigger_kind == TRIGGER_CROSS_DOMAIN
        }
        assert tuple(sorted((n_prop, n_hist))) not in cross_pairs
    finally:
        svc.close()


def test_cognition_compiler_blocks_non_factual_and_retracted_support(tmp_path: Path) -> None:
    """Compiled Cognition baselines refuse pure REPORTED/PLANNED/HYPOTHETICAL or retracted SBs."""
    svc = _make_service(tmp_path)
    try:
        n_plan1 = _add_turn(
            svc,
            session_id="s1",
            timestamp="2026-05-01T10:00:00Z",
            text="提案草案：计划把所有任务都迁移到新调度框架，尚未实施。",
        )
        n_plan2 = _add_turn(
            svc,
            session_id="s2",
            timestamp="2026-05-02T10:00:00Z",
            text="提案草案：打算在调度框架里引入自动扩缩容，尚未落地。",
        )
        n_wrong = _add_turn(
            svc,
            session_id="s3",
            timestamp="2026-05-03T10:00:00Z",
            text="系统在生产集群中已经启用了双活多区部署。",
        )
        _add_turn(
            svc,
            session_id="s4",
            timestamp="2026-05-04T10:00:00Z",
            text="正式订正：之前搞错了，生产集群从未启用双活多区部署。",
            updates=[n_wrong],
        )

        store = svc.runtime.store
        cog_store = svc.get_cognition_store()
        ep = svc.get_epistemic_store()

        cands = discover_cognition_candidates(
            store, cog_store, _det_encode, epistemic_store=ep, force_scan=True
        )
        seen_sbs = {g for c in cands for g in c.authorized_sb_ids}
        assert n_plan1 not in seen_sbs
        assert n_plan2 not in seen_sbs
        assert n_wrong not in seen_sbs

        for bad_ids, expected_prefix in (
            ((n_plan1, n_plan2), "epistemic_no_confirmed_fact_support"),
            ((n_wrong,), "retracted_by_correction"),
        ):
            cand = CognitionCompileCandidate(
                lineage_id="cog_test_bad",
                stable_key="",
                support_kind="emergent",
                arriving_sb_ids=bad_ids,
                authorized_sb_ids=bad_ids,
                previous_baseline=None,
                open_draft=None,
                relevant_rejections=(),
            )
            prop = ParsedCognitionProposal(
                status="PROPOSED",
                content="系统已采用双活调度架构。",
                supporting_sb_ids=bad_ids,
            )
            res = evaluate_and_commit_proposal(
                cand=cand,
                proposal=prop,
                store=store,
                cognition_store=cog_store,
                known_at="2026-05-05T00:00:00Z",
                epistemic_store=ep,
            )
            assert res["outcome"] == "EPISTEMIC_INELIGIBLE"
            assert res["promoted"] is False
            assert expected_prefix in str(res["reason"])
    finally:
        svc.close()


def test_explicit_override_preserved_on_backfill_and_zero_residual_purge(tmp_path: Path) -> None:
    """Explicit epistemic/evolution hints survive backfill and cascade-delete cleanly on purge."""
    svc = _make_service(tmp_path)
    try:
        n1 = _add_turn(
            svc,
            session_id="s1",
            timestamp="2026-05-01T10:00:00Z",
            text="某条常规系统运行状态的初步观察记录。",
            extra={"epistemic_status": "hypothetical", "happened": False},
        )
        n2 = _add_turn(
            svc,
            session_id="s2",
            timestamp="2026-05-02T10:00:00Z",
            text="更新并覆写这条常规系统运行状态的观察记录。",
            updates=[n1],
            extra={"evolution_kind": "correction_retraction", "settles": [n1]},
        )

        ep = svc.get_epistemic_store()
        rec1 = ep.get_epistemic(n1)
        assert rec1 is not None
        assert rec1.epistemic_status is EpistemicStatus.HYPOTHETICAL
        assert rec1.source_origin == "explicit"

        ensure_store_epistemic_backfilled(svc.runtime.store, ep)
        rec1_after = ep.get_epistemic(n1)
        assert (
            rec1_after is not None
            and rec1_after.epistemic_status is EpistemicStatus.HYPOTHETICAL
        )
        _, in_edges = ep.evolution_edges_for(n1)
        assert in_edges and in_edges[0].evolution_kind is EvolutionKind.CORRECTION_RETRACTION

        purge_res = purge_truespan_store(
            svc.repo, svc.runtime, user_id="u1", session_id="s1"
        )
        assert purge_res["purged_sbs"] == 1
        assert ep.get_epistemic(n1) is None
        assert ep.evolution_edges_for(n1) == ((), ())
        assert ep.settled_by(n1) == ()
        assert all(v == 0 for v in svc.repo.verify_integrity().values())

        assert ep.get_epistemic(n2) is not None
        purge_truespan_store(svc.repo, svc.runtime, user_id="u1", session_id="s2")
        assert ep.load_all_epistemic() == {}
        assert ep.load_all_evolution_edges() == []
        assert all(v == 0 for v in svc.repo.verify_integrity().values())
    finally:
        svc.close()


def test_ongoing_unresolved_incident_stays_bright_day_thread_until_settled(
    tmp_path: Path,
) -> None:
    """Observed bug still under investigation stays bright-side DAY until a fix settles it."""
    svc = _make_service(tmp_path)
    try:
        n_open = _add_turn(
            svc,
            session_id="s1",
            timestamp="2026-05-01T10:00:00Z",
            text="刚刚线上网关重连后出现静默丢消息报错，目前还在排查还没定位原因。",
        )
        ep = svc.get_epistemic_store()
        v1 = ep.evaluate_sb(n_open, now="2026-05-01T12:00:00Z", store=svc.runtime.store)
        assert v1 is not None
        assert v1.epistemic_status is EpistemicStatus.ASSERTED
        assert v1.side is TerminatorSide.DAY
        assert v1.eligible_as_open_target is True
        assert v1.eligible_as_executed_fact is False

        n_fix = _add_turn(
            svc,
            session_id="s2",
            timestamp="2026-05-02T10:00:00Z",
            text="已定位到陈旧心跳缓存导致丢消息并完成修复验证通过。",
            after=[n_open],
        )
        v2 = ep.evaluate_sb(n_open, now="2026-05-02T12:00:00Z", store=svc.runtime.store)
        assert v2 is not None
        assert v2.side is TerminatorSide.PAST
        assert v2.settled_by_ids == (n_fix,)
    finally:
        svc.close()


def test_standing_adr_still_proposed_stays_planned_and_tail_closes_stretch(
    tmp_path: Path,
) -> None:
    """Real SLQ-Synthesis regressions: standing PROPOSED ADR stays PLANNED; tail closes stretch."""
    from mr_mem_aml.truespan.epistemic_classifier import evaluate_stretch_epistemic

    svc = _make_service(tmp_path)
    try:
        n_adr = _add_turn(
            svc,
            session_id="s_adr",
            timestamp="2026-09-10T10:00:00Z",
            text="ADR 仍为 PROPOSED，未实施，本结论不代表实现或测试通过。",
            standing=True,
        )
        n_plan = _add_turn(
            svc,
            session_id="s_fix",
            timestamp="2026-09-11T10:00:00Z",
            text="计划先验证 TTS 语音脚本是否能够独立运行。",
        )
        n_done = _add_turn(
            svc,
            session_id="s_fix",
            timestamp="2026-09-11T10:20:00Z",
            text="两条链路都实测跑通，重启子进程后加载新代码并验证修复。",
            after=[n_plan],
        )
        ep = svc.get_epistemic_store()
        store = svc.runtime.store
        v_adr = ep.evaluate_sb(n_adr, now="2026-09-12T00:00:00Z", store=store)
        assert v_adr is not None
        assert v_adr.epistemic_status is EpistemicStatus.PLANNED
        assert v_adr.eligible_as_executed_fact is False
        assert v_adr.eligible_as_open_target is True

        st_closed = Stretch(
            stretch_id="S_TAIL",
            session_ids=["s_fix"],
            member_sb_ids=[n_plan, n_done],
            head_sb_id=n_plan,
            tail_sb_id=n_done,
            occurred_start="2026-09-11T10:00:00Z",
            occurred_end="2026-09-11T10:20:00Z",
            known_at="2026-09-11T10:20:00Z",
            is_closed=True,
            is_process_bearing=True,
            stretch_summary="TTS 验证并重启修复",
            arc_type="SILENT_BLINDSPOT",
            stretch_sha256="sha_tail",
        )
        sv = evaluate_stretch_epistemic(st_closed, store, ep, now="2026-09-12T00:00:00Z")
        assert sv.side is TerminatorSide.PAST
        assert sv.eligible_as_executed_precedent is True
        assert sv.eligible_as_open_target is False
    finally:
        svc.close()


def test_legacy_store_backfill_populates_epistemic_tables_idempotently(tmp_path: Path) -> None:
    """Existing pre-Slice-1 SQLite DBs backfill cleanly via epistemic_snapshot()."""
    svc = _make_service(tmp_path)
    try:
        n1 = _add_turn(
            svc,
            session_id="s1",
            timestamp="2026-05-01T10:00:00Z",
            text="计划下周把离线索引升级到压缩存储格式。",
        )
        n2 = _add_turn(
            svc,
            session_id="s2",
            timestamp="2026-05-04T10:00:00Z",
            text="已完成离线索引压缩存储格式升级并验证通过。",
            updates=[n1],
        )
        ep = SQLiteEpistemicStore(svc.sqlite_path)
        with ep._tx() as conn:
            conn.execute("DELETE FROM sb_epistemic_state;")
            conn.execute("DELETE FROM sb_terminator_settles;")
            conn.execute("DELETE FROM sb_evolution_edges;")
        assert ep.load_all_epistemic() == {}

        snap = svc.epistemic_snapshot({"user_id": "u1", "now": "2026-05-05T00:00:00Z"})
        assert snap["ok"] is True
        by_id = {b["global_id"]: b for b in snap["blocks"]}
        assert by_id[n1]["epistemic_status"] == "planned"
        assert by_id[n1]["verdict"]["side"] == "past"
        assert by_id[n1]["verdict"]["settled_by_ids"] == [n2]
        assert by_id[n2]["epistemic_status"] == "asserted"
        assert by_id[n2]["verdict"]["eligible_as_executed_fact"] is True
        assert len(snap["evolution_edges"]) == 1
        assert snap["evolution_edges"][0]["evolution_kind"] == "state_change"
    finally:
        svc.close()
