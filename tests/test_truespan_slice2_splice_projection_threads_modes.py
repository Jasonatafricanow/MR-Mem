"""Slice 2 tests: Late-Arrival Edge Splicing, k-Hop Line Projection, Threads & 3-Mode Cognition.

Covers Puzzle 3b (bitemporal mid-chain edge splicing + CallableLineProjector) and Puzzle 5
(dynamic bright-side WorkingThread projection + INTROSPECTIVE / DAYDREAM / DREAM separation).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from mr_mem_aml.truespan.inspiration_store import SQLiteInspirationStore
from mr_mem_aml.truespan.inspiration_trigger import (
    TRIGGER_CROSS_DOMAIN,
    TRIGGER_PREFIX_HAZARD,
    discover_sleep_inspirations,
)
from mr_mem_aml.truespan.line_projection import (
    CallableLineProjector,
    build_effective_causal_graph,
    detect_and_splice_late_arrivals,
    splice_late_arrival_edge,
)
from mr_mem_aml.truespan.purge import purge_truespan_store
from mr_mem_aml.truespan.service import TrueSpanV41Service
from mr_mem_aml.truespan.stretch import Stretch, StretchLink
from mr_mem_aml.truespan.thread_modes import (
    INTROSPECTIVE_PREFIX,
    SQLiteIntrospectionStore,
    project_active_threads,
)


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
        sqlite_path=tmp_path / "slice2_test.sqlite",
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
    occurred_at_hint: str | None = None,
    after: list[str] | None = None,
    updates: list[str] | None = None,
    contradicts: list[str] | None = None,
    extra: dict[str, Any] | None = None,
) -> str:
    payload: dict[str, Any] = {
        "user_id": user_id,
        "session_id": session_id,
        "messages": [
            {"role": "user", "speaker": "User", "content": text, "timestamp": timestamp},
        ],
    }
    if occurred_at_hint is not None:
        payload["occurred_at_hint"] = occurred_at_hint
    if after or updates or contradicts or occurred_at_hint:
        item: dict[str, Any] = {
            "action": "updates" if updates else ("contradicts" if contradicts else "new"),
            "anchors": ["user"],
            "text": text,
        }
        if after:
            item["after"] = after
        if updates:
            item["updates"] = updates
            item["target_id"] = updates[0]
        if contradicts:
            item["contradicts"] = contradicts
            item["target_id"] = contradicts[0]
        if occurred_at_hint:
            item["occurred_at_hint"] = occurred_at_hint
        payload["inline_proposal"] = {"v": 1, "items": [item]}
    if extra:
        payload.update(extra)
    res = svc.add(payload)
    assert res["status"] == "committed", res
    return str(res["touched_ids"][0])


def test_late_arrival_backfill_edge_splice_preserves_bitemporal_as_of(tmp_path: Path) -> None:
    """Puzzle 3b: late mid-chain evidence retires P->C at known_at and splits into P->mid->C."""
    svc = _make_service(tmp_path)
    try:
        n1 = _add_turn(
            svc,
            session_id="s1",
            timestamp="2026-01-05T10:00:00Z",
            text="启动本地存储引擎分片写入架构重构设计与基线压测。",
        )
        n2 = _add_turn(
            svc,
            session_id="s2",
            timestamp="2026-01-20T10:00:00Z",
            text="完成存储引擎分片写入架构重构并正式上线生产环境。",
            after=[n1],
        )
        # Late-arriving historical evidence (occurred Jan 12, known Jan 30)
        n3 = _add_turn(
            svc,
            session_id="s3",
            timestamp="2026-01-30T10:00:00Z",
            occurred_at_hint="2026-01-12T10:00:00Z",
            text="补录存储引擎分片写入灰度压测暴露锁竞争并改为独立队列。",
            after=[n1],
        )

        # Auto-detect & splice N3 cleanly between N1 and N2
        splice_store = svc.get_line_splice_store()
        auto_res = detect_and_splice_late_arrivals(svc.runtime.store, splice_store)
        assert len(auto_res) == 1
        assert auto_res[0].spliced is True
        assert (auto_res[0].parent_sb_id, auto_res[0].mid_sb_id, auto_res[0].child_sb_id) == (
            n1,
            n3,
            n2,
        )

        # Replay BEFORE N3 was known (2026-01-25): direct edge N1 -> N2 MUST still be active!
        g_before = build_effective_causal_graph(
            svc.runtime.store, splice_store, as_of="2026-01-25T00:00:00Z"
        )
        assert (n1, n2) in g_before.edge_kinds
        assert n3 not in g_before.visible_ids

        # Replay AFTER N3 arrived (2026-02-01): N1 -> N2 retired; N1 -> N3 -> N2 active!
        g_after = build_effective_causal_graph(
            svc.runtime.store, splice_store, as_of="2026-02-01T00:00:00Z"
        )
        assert (n1, n2) not in g_after.edge_kinds
        assert (n1, n3) in g_after.edge_kinds
        assert (n3, n2) in g_after.edge_kinds

        # Repeat auto-splice is idempotent (0 duplicate splices)
        assert detect_and_splice_late_arrivals(svc.runtime.store, splice_store) == []

        # Out-of-order inversion rejected fail-closed
        n_bad = _add_turn(
            svc,
            session_id="s4",
            timestamp="2026-02-02T10:00:00Z",
            occurred_at_hint="2025-12-01T10:00:00Z",
            text="去年底一次早期存储调研备忘记录。",
        )
        bad_res = splice_late_arrival_edge(
            svc.runtime.store,
            splice_store,
            parent_sb_id=n1,
            mid_sb_id=n_bad,
            child_sb_id=n3,
            known_at="2026-02-02T10:00:00Z",
        )
        assert bad_res.spliced is False
        assert bad_res.reason == "mid_precedes_parent_occurred"
    finally:
        svc.close()


def test_callable_line_projector_bounds_super_long_line_and_excludes_retracted(
    tmp_path: Path,
) -> None:
    """Puzzle 3b: k-hop local projector bounds 25-node line, respects splices & retractions."""
    svc = _make_service(tmp_path)
    try:
        chain_ids: list[str] = []
        for idx in range(25):
            total_m = idx // 2
            year = 2026 + (total_m // 12)
            month = 1 + (total_m % 12)
            day = 5 + (idx % 2) * 10
            ts = f"{year}-{month:02d}-{day:02d}T10:00:00Z"
            prev = [chain_ids[-1]] if chain_ids else None
            gid = _add_turn(
                svc,
                session_id=f"s_long_{idx:02d}",
                timestamp=ts,
                text=f"长周期量化引擎迭代步骤之第{idx + 1}阶段优化与实测验证。",
                after=prev,
            )
            chain_ids.append(gid)

        # Attach a retracted mistake next to middle seed N13 (index 12)
        seed = chain_ids[12]
        n_err = _add_turn(
            svc,
            session_id="s_err",
            timestamp="2026-07-06T10:00:00Z",
            text="实测误以为量化引擎迭代出现严重内存泄漏故障。",
            after=[seed],
        )
        _add_turn(
            svc,
            session_id="s_err_fix",
            timestamp="2026-07-07T10:00:00Z",
            text="正式订正：之前日志看错了，量化引擎从未出现内存泄漏故障。",
            updates=[n_err],
        )

        # Project 2 hops around N13 with strict max_nodes=5
        proj = svc.project_local_line(
            {
                "user_id": "u1",
                "seed_sb_ids": [seed],
                "query": "量化引擎迭代验证",
                "max_hops_back": 2,
                "max_hops_forward": 2,
                "max_nodes": 5,
            }
        )
        assert proj["ok"] is True
        assert len(proj["node_ids"]) <= 5
        assert seed in proj["node_ids"]
        assert proj["hop_distances"][seed] == 0
        assert proj["truncated"] is True
        assert proj["omitted_ancestor_count"] >= 10
        assert proj["omitted_descendant_count"] >= 10
        assert n_err not in proj["node_ids"]  # CORRECTION_RETRACTION excluded!

        # Direct CallableLineProjector respects as_of cutoff (cannot see nodes after March)
        projector = CallableLineProjector(
            svc.runtime.store,
            splice_store=svc.get_line_splice_store(),
            epistemic_store=svc.get_epistemic_store(),
        )
        early_proj = projector(
            [chain_ids[2]],
            max_hops_back=2,
            max_hops_forward=5,
            max_nodes=12,
            as_of="2026-03-01T00:00:00Z",
        )
        assert chain_ids[2] in early_proj.node_ids
        assert chain_ids[6] not in early_proj.node_ids
    finally:
        svc.close()


def test_dynamic_bright_side_thread_projection_and_dormancy_lifecycle(tmp_path: Path) -> None:
    """Puzzle 5: Thread is dynamic bright-side projection (active vs dormant vs settled)."""
    svc = _make_service(tmp_path)
    try:
        # Dark-side anchor -> spawns bright-side active working thread
        n_anchor = _add_turn(
            svc,
            session_id="s1",
            timestamp="2026-05-01T10:00:00Z",
            text="已完成基础异步事件总线架构重构并上线运行。",
        )
        n_open1 = _add_turn(
            svc,
            session_id="s2",
            timestamp="2026-05-10T10:00:00Z",
            text="计划给异步事件总线补充背压限流队列，尚未开发落地。",
            after=[n_anchor],
        )
        n_open2 = _add_turn(
            svc,
            session_id="s3",
            timestamp="2026-05-12T10:00:00Z",
            text="正在推进背压限流队列的指标监控与熔断预案，尚未完成。",
            after=[n_open1],
        )
        # Separate older timeless intention (will go dormant after > 14d without losing factuality)
        n_old_intent = _add_turn(
            svc,
            session_id="s0",
            timestamp="2026-04-01T10:00:00Z",
            text="想买一台新的大屏护眼外接显示器。",
        )
        # Dated plan whose deadline expires before 2026-05-15 without follow-up
        n_expired = _add_turn(
            svc,
            session_id="s_exp",
            timestamp="2026-05-05T10:00:00Z",
            text="计划明天 19:00 和客户电话复盘接口协议。",
        )

        rep = svc.active_threads(
            {"user_id": "u1", "now": "2026-05-15T10:00:00Z", "dormant_after_days": 14.0}
        )
        assert rep["ok"] is True
        assert rep["active_count"] == 1
        assert rep["dormant_count"] == 1
        assert n_expired in rep["expired_unconfirmed_sb_ids"]

        act = rep["active_threads"][0]
        assert act["open_sb_ids"] == [n_open1, n_open2]
        assert act["frontier_sb_ids"] == [n_open2]
        assert act["anchor_past_sb_ids"] == [n_anchor]
        assert act["attention_state"] == "active"

        dorm = rep["dormant_threads"][0]
        assert dorm["open_sb_ids"] == [n_old_intent]
        assert dorm["attention_state"] == "dormant"

        # Settling the active frontier moves it out of active threads into settled_sb_ids
        _add_turn(
            svc,
            session_id="s4",
            timestamp="2026-05-18T10:00:00Z",
            text="已完成异步事件总线背压限流队列与熔断预案开发并验证通过。",
            after=[n_open2],
            extra={"settles": [n_open1, n_open2]},
        )
        rep2 = svc.active_threads({"user_id": "u1", "now": "2026-05-19T10:00:00Z"})
        assert rep2["active_count"] == 0
        assert n_open1 in rep2["settled_sb_ids"]
        assert n_open2 in rep2["settled_sb_ids"]
    finally:
        svc.close()


def test_layered_3mode_separation_introspective_daydream_dream_and_purge(tmp_path: Path) -> None:
    """Puzzle 5: INTROSPECTIVE=zero-write reflection; DAYDREAM=active hazard; DREAM=deep analogy."""
    svc = _make_service(tmp_path)
    try:
        # 1. Executed historical incidents across 2 domains + verified SURFACE2_ANALOGY
        n_hist1 = _add_turn(
            svc,
            session_id="sess_h1",
            timestamp="2026-03-10T10:00:00Z",
            text="实测发现重启子网关进程后仍读旧守护环境变量，改为冷加载配置文件并验证修复。",
        )
        n_hist2 = _add_turn(
            svc,
            session_id="sess_h2",
            timestamp="2026-04-12T10:00:00Z",
            text="量化面板手动刷新未清后端快照导致展示陈旧净值，改为全量重算并跑通。",
        )
        # 2. Active bright-side plan (`Thread`) matching the historical trap
        n_active_plan = _add_turn(
            svc,
            session_id="sess_plan",
            timestamp="2026-05-10T10:00:00Z",
            text="提案草案：计划给子进程重载链路增加缓存热加载层，尚未开发落地验证。",
        )
        # 3. Dormant bright-side intention + contradiction + expired plan for INTROSPECTIVE
        _add_turn(
            svc,
            session_id="sess_old",
            timestamp="2026-03-01T10:00:00Z",
            text="想买一台新的机械键盘改善夜间编码体验。",
        )
        _add_turn(
            svc,
            session_id="sess_exp",
            timestamp="2026-05-01T10:00:00Z",
            text="计划明天 18:00 完成数据库慢查询索引巡检。",
        )
        n_c1 = _add_turn(
            svc,
            session_id="sess_c1",
            timestamp="2026-05-08T10:00:00Z",
            text="默认导出接口保持返回完整原始字段用于排障审计。",
        )
        _add_turn(
            svc,
            session_id="sess_c2",
            timestamp="2026-05-09T10:00:00Z",
            text="默认导出接口应当脱敏隐藏原始字段禁止对外输出。",
            contradicts=[n_c1],
        )

        # ---- Mode 1: INTROSPECTIVE (isolated: 0 canonical / inspiration / baseline writes)
        now_iso = "2026-05-14T12:00:00Z"
        sl_intro = svc.sleep(
            {
                "user_id": "u1",
                "discover_inspirations": True,
                "inspiration_mode": "introspective",
                "now": now_iso,
            }
        )
        assert sl_intro["status"] == "ok"
        intro = sl_intro["introspection_report"]
        assert intro["mode"] == "introspective"
        assert intro["non_factual_only"] is True
        assert intro["canonical_writes"] == 0
        assert intro["inspiration_pool_writes"] == 0
        assert intro["baseline_writes"] == 0
        kinds = {r["kind"] for r in intro["created_reflections"]}
        assert "UNRESOLVED_CONTRADICTION" in kinds
        assert "STALLED_BRIGHT_THREAD" in kinds
        assert "DEADLINE_EXPIRED_UNCONFIRMED" in kinds
        for r in intro["created_reflections"]:
            assert r["content"].startswith(INTROSPECTIVE_PREFIX)

        # Inspiration pool & cognition baselines remain untouched by INTROSPECTIVE!
        assert svc.get_inspiration_store().list_materials(statuses=("PENDING",)) == []
        assert svc.get_cognition_store().list_lineages() == []
        # Repeat INTROSPECTIVE is idempotent (0 duplicate reflections)
        sl_intro2 = svc.sleep(
            {
                "user_id": "u1",
                "discover_inspirations": True,
                "inspiration_mode": "introspective",
                "now": now_iso,
            }
        )
        assert sl_intro2["introspection_report"]["created_count"] == 0
        # QA search NEVER leaks introspective reflections (inspect actual response payload!)
        sr = svc.search({"user_id": "u1", "query": "机械键盘和慢查询巡检"})
        assert len(sr.get("summaries") or []) >= 1
        sr_blob = json.dumps(sr, ensure_ascii=False)
        assert "机械键盘" in sr_blob or "慢查询" in sr_blob
        assert INTROSPECTIVE_PREFIX not in sr_blob

        # ---- Mode 2 vs Mode 3: DAYDREAM (active Thread hazard ONLY) vs DREAM (full analogy + all)
        store = svc.runtime.store
        ep = svc.get_epistemic_store()

        def _mk_st(sid: str, gid: str, sess: str, ts: str) -> Stretch:
            return Stretch(
                stretch_id=sid,
                session_ids=[sess],
                member_sb_ids=[gid],
                head_sb_id=gid,
                tail_sb_id=gid,
                occurred_start=ts,
                occurred_end=ts,
                known_at=ts,
                is_closed=True,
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

        st_h1 = _mk_st("S416", n_hist1, "sess_h1", "2026-03-10T10:00:00Z")
        st_h2 = _mk_st("S634", n_hist2, "sess_h2", "2026-04-12T10:00:00Z")
        st_plan = _mk_st("S714", n_active_plan, "sess_plan", "2026-05-10T10:00:00Z")
        links = [
            StretchLink(
                link_id="L_ANALOGY",
                stretch_a_id="S416",
                stretch_b_id="S634",
                link_kind="SURFACE2_ANALOGY",
                confidence=0.92,
                derived_known_at="2026-04-13T00:00:00Z",
            )
        ]

        insp_day = SQLiteInspirationStore(tmp_path / "daydream_only.sqlite")
        res_day = discover_sleep_inspirations(
            store,
            [st_h1, st_h2, st_plan],
            inspiration_store=insp_day,
            stretch_links=links,
            encode_fn=_det_encode,
            llm_fn=None,
            mode="DAYDREAM",
            now=now_iso,
            allow_deterministic_offline_accept=True,
            epistemic_store=ep,
        )
        day_triggers = {r.trigger_kind for r in res_day["records"]}
        assert TRIGGER_PREFIX_HAZARD in day_triggers
        assert TRIGGER_CROSS_DOMAIN not in day_triggers  # DAYDREAM skips deep closed-past analogy!

        insp_dream = SQLiteInspirationStore(tmp_path / "dream_full.sqlite")
        res_dream = discover_sleep_inspirations(
            store,
            [st_h1, st_h2, st_plan],
            inspiration_store=insp_dream,
            stretch_links=links,
            encode_fn=_det_encode,
            llm_fn=None,
            mode="DREAM",
            now=now_iso,
            allow_deterministic_offline_accept=True,
            epistemic_store=ep,
        )
        dream_triggers = {r.trigger_kind for r in res_dream["records"]}
        assert TRIGGER_CROSS_DOMAIN in dream_triggers  # DREAM runs full cross-domain analogy!
        assert TRIGGER_PREFIX_HAZARD in dream_triggers

        # ---- Zero-residual cascade purge clears ALL 5 Path B sidecar tables cleanly
        purge_truespan_store(svc.repo, svc.runtime, user_id="u1")
        intro_store = SQLiteIntrospectionStore(svc.sqlite_path)
        assert intro_store.list_reflections(statuses=("OPEN", "ACKNOWLEDGED", "DISMISSED")) == []
        assert svc.get_line_splice_store().list_revisions() == []
        assert ep.load_all_epistemic() == {}
        assert all(v == 0 for v in svc.repo.verify_integrity().values())
        assert project_active_threads(svc.runtime.store, ep, now=now_iso).active_threads == ()
    finally:
        svc.close()
