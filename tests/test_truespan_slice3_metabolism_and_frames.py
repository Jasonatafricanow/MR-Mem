"""Slice 3 (Puzzle 6 + Structured Semantic Frames) contract & adversarial test suite."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from mr_mem_aml.truespan.cognition_compiler import (
    CognitionCompileCandidate,
    ParsedCognitionProposal,
    discover_cognition_candidates,
    evaluate_and_commit_proposal,
)
from mr_mem_aml.truespan.cognition_store import SQLiteCognitionStore
from mr_mem_aml.truespan.contract import CompiledSB
from mr_mem_aml.truespan.engine import TrueSpanStore
from mr_mem_aml.truespan.epistemic_store import SQLiteEpistemicStore
from mr_mem_aml.truespan.inspiration_trigger import (
    TRIGGER_CROSS_DOMAIN,
    TRIGGER_SURFACE3_RECURRENCE,
    InspirationCandidate,
    check_inspiration_hard_gates,
)
from mr_mem_aml.truespan.memory_metabolism import (
    TrustState,
    audit_raw_evidence_closure,
    rescan_noop_spans_for_subtle_pivots,
)
from mr_mem_aml.truespan.runtime_modes import local_ngram_encode
from mr_mem_aml.truespan.segmenter import Span
from mr_mem_aml.truespan.semantic_frame import (
    compare_representation_topologies,
    compare_semantic_frames,
    compile_structured_frame_deterministic,
    encode_frame_vector,
    parse_structured_frame_response,
)
from mr_mem_aml.truespan.service import TrueSpanV41Service
from mr_mem_aml.truespan.stretch import Stretch
from mr_mem_aml.truespan.thread_modes import (
    SQLiteIntrospectionStore,
    run_introspective_reflection,
)


def _enc(texts: list[str]):
    return local_ngram_encode(texts, dim=256)


def _make_stretch(
    sid: str,
    member_ids: list[str],
    session_ids: list[str],
    *,
    arc_type: str = "SILENT_BLINDSPOT",
    operator_tags: list[str] | None = None,
    summary: str = "",
    slot_rupture: str = "",
    slot_operator: str = "",
    is_closed: bool = True,
    known_at: str = "2026-05-01T10:00:00Z",
) -> Stretch:
    return Stretch(
        stretch_id=sid,
        stretch_sha256=f"sha_{sid}",
        head_sb_id=member_ids[0],
        tail_sb_id=member_ids[-1],
        member_sb_ids=list(member_ids),
        session_ids=list(session_ids),
        occurred_start=known_at,
        occurred_end=known_at,
        known_at=known_at,
        is_closed=is_closed,
        is_process_bearing=True,
        arc_type=arc_type,
        operator_tags=list(operator_tags or ["PROXY_STATE_DIVERGENCE", "SILENT_DROP"]),
        stretch_summary=summary,
        slot_expectation="表层监控正常即代表真实链路正常",
        slot_rupture=slot_rupture or "表层心跳存活但真实写入静默丢弃",
        slot_diagnosis="代理探针与真实状态背离",
        slot_operator=slot_operator or "补建独立回执对账审计",
    )


def test_global_transitive_raw_evidence_closure_blocks_overlap_and_recaps() -> None:
    """Puzzle 6.1: transitive raw-span bridge and verbatim recaps fail H3 closure gate."""
    store = TrueSpanStore()
    spans = [
        Span(
            "M1.1", "S1", 1, 1, "M1", "user", "u",
            "2026-04-01T10:00:00Z", "short", "海况浮标心跳假活",
        ),
        Span(
            "M2.1", "S1", 2, 1, "M2", "user", "u",
            "2026-04-01T10:05:00Z", "short", "共用共享采样日志",
        ),
        Span(
            "M3.1", "S2", 3, 1, "M3", "user", "u",
            "2026-04-05T10:00:00Z", "short", "复盘共享采样桥接",
        ),
        Span(
            "M4.1", "S2", 4, 1, "M4", "user", "u",
            "2026-04-05T10:05:00Z", "short", "冷链温控同样假活",
        ),
        Span(
            "M5.1", "S3", 5, 1, "M5", "user", "u",
            "2026-04-10T10:00:00Z", "short", "独立机房配额打满",
        ),
        Span(
            "M6.1", "S4", 6, 1, "M6", "user", "u",
            "2026-04-15T10:00:00Z", "short", "独立支付队列静默漏单",
        ),
    ]
    cbs = [
        CompiledSB("B1", "S1", ["M1.1", "M2.1"], "浮标心跳表层存活但静默丢数"),
        CompiledSB("B2", "S1", ["M2.1", "M3.1"], "中间桥接复盘记录"),
        CompiledSB("B3", "S2", ["M3.1", "M4.1"], "冷链探针表层存活但静默丢数"),
        CompiledSB("B4", "S3", ["M5.1"], "冷链探针表层存活但静默丢数"),
        CompiledSB("B5", "S4", ["M6.1"], "支付队列无报错但下游回执漏单，增设独立对账"),
    ]
    ids = store.ingest_window(spans, cbs)
    n1, _n_bridge, n3, n4_recap, n5_indep = ids

    # N1 and N3 are connected transitively via unlisted _n_bridge (M2.1 -> M3.1)
    audit = audit_raw_evidence_closure([n1, n3], store)
    assert audit.independent_components == 1
    assert (n1, n3) in audit.collapsed_pairs

    st_a = _make_stretch("ST_A", [n1], ["S1"], summary="浮标心跳假活并静默丢数")
    st_b = _make_stretch("ST_B", [n3], ["S2"], summary="冷链探针假活并静默丢数")
    cand_bridge = InspirationCandidate(
        trigger_kind=TRIGGER_CROSS_DOMAIN,
        support_sb_ids=(n1, n3),
        stretches=(st_a, st_b),
    )
    gate_bridge = check_inspiration_hard_gates(cand_bridge, store)
    assert gate_bridge.passed is False
    assert gate_bridge.failed_gate == "H3"
    assert "raw_components" in gate_bridge.reason or "closure" in gate_bridge.reason

    # Verbatim recap N4 (same normalized text as N3) fails Surface-3 3-component independence
    st_c = _make_stretch("ST_C", [n4_recap], ["S3"], summary="冷链复述")
    st_d = _make_stretch("ST_D", [n5_indep], ["S4"], summary="支付队列漏单独立对账")
    cand_recap_s3 = InspirationCandidate(
        trigger_kind=TRIGGER_SURFACE3_RECURRENCE,
        support_sb_ids=(n3, n4_recap, n5_indep),
        stretches=(st_b, st_c, st_d),
        tree_id_or_archetype="SILENT_BLINDSPOT",
        primary_mech_tag="SILENT_DROP",
    )
    gate_s3 = check_inspiration_hard_gates(cand_recap_s3, store)
    assert gate_s3.passed is False
    assert gate_s3.failed_gate == "H3"

    # Truly independent stretches across disjoint sessions & disjoint raw spans pass H3
    cand_ok = InspirationCandidate(
        trigger_kind=TRIGGER_CROSS_DOMAIN,
        support_sb_ids=(n1, n5_indep),
        stretches=(st_a, st_d),
    )
    gate_ok = check_inspiration_hard_gates(cand_ok, store)
    assert gate_ok.passed is True


def test_standing_90day_cold_decay_attention_only_preserves_factuality(tmp_path: Path) -> None:
    """Puzzle 6.2: >90d untouched standing rule demotes from Tier-C but wakes up & replays."""
    svc = TrueSpanV41Service(
        sqlite_path=tmp_path / "standing_decay.sqlite",
        compile_profile="work",
        encode_fn=_enc,
        vector_dim=256,
    )
    try:
        # 1. Old domain standing rule (2026-01-01) + old global format rule (2026-01-01)
        r_old = svc.add(
            {
                "user_id": "u1",
                "session_id": "S1",
                "messages": [
                    {
                        "role": "user",
                        "timestamp": "2026-01-01T10:00:00Z",
                        "content": "常驻规则：阿尔法量子冷库传感器的告警阈值临时定为零下十八度。",
                    }
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "new",
                            "anchors": ["user"],
                            "text": "阿尔法量子冷库传感器告警阈值固定为零下十八度",
                            "standing": True,
                        }
                    ],
                },
            }
        )
        old_sb = r_old["touched_ids"][0]

        r_fmt = svc.add(
            {
                "user_id": "u1",
                "session_id": "S1",
                "messages": [
                    {
                        "role": "user",
                        "timestamp": "2026-01-01T10:05:00Z",
                        "content": "以后所有回答一律采用分点要点列表格式输出，先给结论。",
                    }
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "new",
                            "anchors": ["user"],
                            "text": "回答一律采用分点要点列表格式并先给结论",
                            "standing": True,
                        }
                    ],
                },
            }
        )
        fmt_sb = r_fmt["touched_ids"][0]

        # 2. Recent standing rule (2026-05-20) -> advances corpus clock to 139 days after S1
        r_new = svc.add(
            {
                "user_id": "u1",
                "session_id": "S2",
                "messages": [
                    {
                        "role": "user",
                        "timestamp": "2026-05-20T10:00:00Z",
                        "content": "常驻规则：生产数据库变更前必须先在影子库跑完回放验收。",
                    }
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "new",
                            "anchors": ["user"],
                            "text": "生产数据库变更前必须先跑影子库回放验收",
                            "standing": True,
                        }
                    ],
                },
            }
        )
        new_sb = r_new["touched_ids"][0]

        # 3. Unrelated query at latest clock: old Tier-C decays cold; Tier-A & warm Tier-C stay
        res_unrel = svc.search({"user_id": "u1", "query": "今天天气和咖啡店推荐"})
        st_ids = {b["global_id"] for b in res_unrel.get("standing_blocks", [])}
        assert fmt_sb in st_ids
        assert new_sb in st_ids
        assert old_sb not in st_ids

        # 4. Semantic wakeup on cold rule's topic: factuality 100% preserved!
        res_wake = svc.search({"user_id": "u1", "query": "阿尔法量子冷库传感器的告警阈值是多少"})
        recalled_ids = {b["global_id"] for b in res_wake.get("summaries", [])} | {
            b["global_id"] for b in res_wake.get("standing_blocks", [])
        }
        assert old_sb in recalled_ids

        # 5. Historical as_of replay at day 31 (<= 90d): old_sb is still warm!
        res_hist = svc.search(
            {"user_id": "u1", "query": "今天天气怎么样", "as_of": "2026-02-01T00:00:00Z"}
        )
        assert old_sb in {b["global_id"] for b in res_hist.get("standing_blocks", [])}

        # 6. Reinforcement wakes old_sb back to warm at 2026-06-01, with anti-hindsight at May 1
        svc.get_metabolism_store().record_standing_activity(
            old_sb, at="2026-05-25T10:00:00Z", is_hit=True, decay_state="warm"
        )
        audit_june = svc.metabolism_audit({"user_id": "u1", "now": "2026-06-01T00:00:00Z"})
        warm_june = {x["global_id"] for x in audit_june["standing_decay"]["warm"]}
        assert old_sb in warm_june

        audit_may1 = svc.metabolism_audit({"user_id": "u1", "as_of": "2026-05-01T00:00:00Z"})
        cold_may1 = {x["global_id"] for x in audit_may1["standing_decay"]["cold"]}
        assert old_sb in cold_may1
    finally:
        svc.close()


def test_noop_subtle_pivot_rescan_is_nondestructive_and_purges_cleanly(tmp_path: Path) -> None:
    """Puzzle 6.3: slow-path NOOP rescan catches hidden pivots without mutating spans."""
    db_path = tmp_path / "noop_rescan.sqlite"
    svc = TrueSpanV41Service(
        sqlite_path=db_path,
        compile_profile="work",
        encode_fn=_enc,
        vector_dim=256,
    )
    try:
        # Commit one active SB + three NOOP spans (phatic, preference shift, correction)
        r = svc.add(
            {
                "user_id": "u1",
                "session_id": "S_noop",
                "messages": [
                    {
                        "role": "user",
                        "timestamp": "2026-05-01T10:00:00Z",
                        "content": "我们主库现在用的是 MySQL 8.0 集群。",
                    },
                    {
                        "role": "user",
                        "timestamp": "2026-05-01T10:02:00Z",
                        "content": "好的收到谢谢！",
                    },
                    {
                        "role": "user",
                        "timestamp": "2026-05-01T10:05:00Z",
                        "content": "其实我更喜欢 PostgreSQL 的事务语义，不太喜欢旧引擎。",
                    },
                    {
                        "role": "user",
                        "timestamp": "2026-05-02T10:00:00Z",
                        "content": "刚才说错了，其实不是 Redis 超时导致失败的。",
                    },
                ],
                "raw_compiler_output": (
                    "ANALYSIS:\n"
                    "M1.1 -> B1\n"
                    "M2.1 -> NOOP\n"
                    "M3.1 -> NOOP\n"
                    "M4.1 -> NOOP\n"
                    "JSON:\n"
                    '[{"id":"B1","spans":["M1.1"],"text":"当前主库使用 MySQL 8.0 集群"}]'
                ),
            }
        )
        assert r["status"] == "committed"
        store = svc.runtime.store
        noop_targets = [sp.span_id for sp in store.spans[1:]]
        assert all(sid in store.noop_span_ids for sid in noop_targets)
        meta_store = svc.get_metabolism_store()

        # as_of=2026-05-01 sees preference shift, hides future 2026-05-02 correction
        rep_day1 = rescan_noop_spans_for_subtle_pivots(
            store, meta_store, as_of="2026-05-01T23:59:59Z"
        )
        assert rep_day1["canonical_writes"] == 0
        assert rep_day1["created_count"] == 1
        assert rep_day1["created_candidates"][0]["pivot_kind"] == "PREFERENCE_SHIFT"

        # Full sleep metabolism audit picks up day-2 correction and skips phatic chatter
        sl = svc.sleep({"user_id": "u1", "run_metabolism_audit": True, "discover_tree_sops": False})
        noop_rep = sl["metabolism_report"]["noop_rescan"]
        assert noop_rep["canonical_writes"] == 0
        assert noop_rep["open_total"] == 2
        kinds = {c.pivot_kind for c in meta_store.list_noop_candidates(statuses=("OPEN",))}
        assert kinds == {"PREFERENCE_SHIFT", "CORRECTION_OR_NEGATION"}
        # Original NOOP spans remain untouched (immutable raw authority)
        assert all(sid in store.noop_span_ids for sid in noop_targets)

        # Purge wipes sidecar noop_rescan_candidates with zero residue
        svc.purge({"user_id": "u1", "session_id": "S_noop"})
        conn = sqlite3.connect(str(db_path))
        try:
            cnt = conn.execute("SELECT COUNT(*) FROM noop_rescan_candidates;").fetchone()[0]
            assert cnt == 0
        finally:
            conn.close()
        assert all(v == 0 for v in svc.repo.verify_integrity().values())
    finally:
        svc.close()


def test_subagent_provisional_isolation_promotion_antihindsight_and_purge(tmp_path: Path) -> None:
    """Puzzle 6.4: subagent provisional SBs blocked from standing, Path B & Baseline."""
    db_path = tmp_path / "subagent_iso.sqlite"
    svc = TrueSpanV41Service(
        sqlite_path=db_path,
        compile_profile="work",
        encode_fn=_enc,
        vector_dim=256,
    )
    try:
        # 1. Subagent writes a standing SB -> isolated as provisional
        r_sub = svc.add(
            {
                "user_id": "u1",
                "session_id": "S_sub",
                "producer_principal": "subagent:researcher_01",
                "messages": [
                    {
                        "role": "user",
                        "timestamp": "2026-06-01T10:00:00Z",
                        "content": "子代理推测：所有缓存失效策略一律改为永不过期。",
                    }
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "new",
                            "anchors": ["user"],
                            "text": "缓存失效策略统一改为永不过期（子代理草稿）",
                            "standing": True,
                        }
                    ],
                },
            }
        )
        sub_sb = r_sub["touched_ids"][0]
        meta_store = svc.get_metabolism_store()
        prov = meta_store.get_provenance(sub_sb)
        assert prov is not None
        assert prov.trust_state is TrustState.PROVISIONAL

        # Blocked from standing_blocks even on direct query
        res_before = svc.search({"user_id": "u1", "query": "缓存失效策略"})
        assert sub_sb not in {b["global_id"] for b in res_before.get("standing_blocks", [])}

        # Add a verified human SB in another session for Path B / Cognition checks
        r_hum = svc.add(
            {
                "user_id": "u1",
                "session_id": "S_hum",
                "messages": [
                    {
                        "role": "user",
                        "timestamp": "2026-06-02T10:00:00Z",
                        "content": "独立支付队列静默丢数后我们补建了独立回执对账。",
                    }
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "new",
                            "anchors": ["user"],
                            "text": "支付队列静默丢数后补建独立回执对账",
                        }
                    ],
                },
            }
        )
        hum_sb = r_hum["touched_ids"][0]

        # Blocked from Path B Inspiration H1
        cand = InspirationCandidate(
            trigger_kind=TRIGGER_CROSS_DOMAIN,
            support_sb_ids=(sub_sb, hum_sb),
            stretches=(
                _make_stretch("ST_SUB", [sub_sb], ["S_sub"], summary="子代理推测"),
                _make_stretch("ST_HUM", [hum_sb], ["S_hum"], summary="支付队列对账"),
            ),
        )
        g_blocked = check_inspiration_hard_gates(
            cand, svc.runtime.store, metabolism_store=meta_store
        )
        assert g_blocked.passed is False
        assert g_blocked.failed_gate == "H1"
        assert g_blocked.reason == f"provisional_subagent_support:{sub_sb}"

        # Blocked from CognitionBaseline discovery & commit
        cog_store = SQLiteCognitionStore(db_path)
        cands_cog = discover_cognition_candidates(
            svc.runtime.store, cog_store, _enc, metabolism_store=meta_store, force_scan=True
        )
        assert all(sub_sb not in c.authorized_sb_ids for c in cands_cog)
        ev_cog = evaluate_and_commit_proposal(
            cand=CognitionCompileCandidate(
                lineage_id="cog_test_sub",
                stable_key="work:cache",
                support_kind="emergent",
                arriving_sb_ids=(sub_sb, hum_sb),
                authorized_sb_ids=(sub_sb, hum_sb),
                previous_baseline=None,
                open_draft=None,
                relevant_rejections=(),
            ),
            proposal=ParsedCognitionProposal(
                status="PROPOSED",
                content="缓存应改为永不过期",
                supporting_sb_ids=(sub_sb, hum_sb),
            ),
            store=svc.runtime.store,
            cognition_store=cog_store,
            metabolism_store=meta_store,
        )
        assert ev_cog["promoted"] is False
        assert ev_cog["outcome"] == "PROVISIONAL_UNVERIFIED"

        # 2. Promote at 2026-06-10 -> anti-hindsight at 2026-06-05 still blocked; 2026-06-15 passes!
        pr = svc.promote_provisional_sb(
            {"sb_id": sub_sb, "promoted_by_sb_id": hum_sb, "at": "2026-06-10T00:00:00Z"}
        )
        assert pr["ok"] is True
        g_early = check_inspiration_hard_gates(
            cand, svc.runtime.store, metabolism_store=meta_store, as_of="2026-06-05T00:00:00Z"
        )
        assert g_early.passed is False
        assert g_early.failed_gate == "H1"

        g_after = check_inspiration_hard_gates(
            cand, svc.runtime.store, metabolism_store=meta_store, as_of="2026-06-15T00:00:00Z"
        )
        assert g_after.passed is True

        res_after = svc.search(
            {"user_id": "u1", "query": "今天天气", "as_of": "2026-06-15T00:00:00Z"}
        )
        assert sub_sb in {b["global_id"] for b in res_after.get("standing_blocks", [])}

        # 3. Primary user contradiction auto-rejects another subagent provisional SB
        r_bad = svc.add(
            {
                "user_id": "u1",
                "session_id": "S_sub2",
                "producer_kind": "subagent_provisional",
                "messages": [
                    {
                        "role": "user",
                        "timestamp": "2026-06-11T10:00:00Z",
                        "content": "子代理误判：主链路已关闭校验。",
                    }
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [{"action": "new", "anchors": ["user"], "text": "主链路已关闭校验"}],
                },
            }
        )
        bad_sb = r_bad["touched_ids"][0]
        svc.add(
            {
                "user_id": "u1",
                "session_id": "S_hum2",
                "contradicts": [bad_sb],
                "messages": [
                    {
                        "role": "user",
                        "timestamp": "2026-06-12T10:00:00Z",
                        "content": "驳回子代理结论：主链路校验始终开启。",
                    }
                ],
            }
        )
        bad_rec = meta_store.get_provenance(bad_sb)
        assert bad_rec is not None and bad_rec.trust_state is TrustState.REJECTED

        # 4. Full purge leaves 0 sidecar provenance / standing_activity rows
        svc.purge({"user_id": "u1"})
        conn = sqlite3.connect(str(db_path))
        try:
            assert conn.execute("SELECT COUNT(*) FROM sb_provenance;").fetchone()[0] == 0
            assert conn.execute("SELECT COUNT(*) FROM standing_activity;").fetchone()[0] == 0
        finally:
            conn.close()
        assert all(v == 0 for v in svc.repo.verify_integrity().values())
    finally:
        svc.close()


def test_structured_semantic_frame_isomorphism_epistemic_guard_and_introspective_llm(
    tmp_path: Path,
) -> None:
    """Part B: domain-agnostic typed frames capture isomorphism, block unexecuted S807 & fix LLM."""
    store = TrueSpanStore()
    spans = [
        Span(
            "M1.1", "S1", 1, 1, "M1", "user", "u", "2026-05-01T10:00:00Z", "short",
            "海洋浮标表层心跳存活但数据静默丢弃，后补建独立回执对账",
        ),
        Span(
            "M2.1", "S2", 2, 1, "M2", "user", "u", "2026-05-10T10:00:00Z", "short",
            "冷链药箱仪表绿灯假活但温度日志断更，改为独立外部审计对账",
        ),
        Span(
            "M3.1", "S3", 3, 1, "M3", "user", "u", "2026-05-20T10:00:00Z", "short",
            "ADR-042 架构草案仍为 PROPOSED，尚未实施，计划后续补建回执对账",
        ),
    ]
    cbs = [
        CompiledSB(
            "B1", "S1", ["M1.1"],
            "海洋浮标表层心跳存活但静默丢数，实测后补建独立回执对账",
        ),
        CompiledSB(
            "B2", "S2", ["M2.1"],
            "冷链药箱仪表绿灯假活但日志静默漏报，已验证补建独立回执对账",
        ),
        CompiledSB("B3", "S3", ["M3.1"], "ADR-042 架构提案仍为 PROPOSED，尚未实施"),
    ]
    n1, n2, n3 = store.ingest_window(spans, cbs)
    ep_store = SQLiteEpistemicStore(tmp_path / "frames.sqlite")

    st_buoy = _make_stretch(
        "ST_BUOY", [n1], ["S1"],
        summary="海洋浮标心跳假活静默丢数后补建独立回执对账",
    )
    st_pharma = _make_stretch(
        "ST_PHARMA", [n2], ["S2"],
        summary="冷链药箱绿灯假活漏报后补建独立回执对账",
    )
    st_adr = _make_stretch(
        "ST_ADR", [n3], ["S3"],
        summary="ADR-042 仍为 PROPOSED 尚未实施",
        slot_rupture="提案仍未落地",
        slot_operator="待后续实施",
        operator_tags=["INDEPENDENT_RECEIPT_AUDIT"],
    )

    f_buoy = compile_structured_frame_deterministic(st_buoy, store, epistemic_store=ep_store)
    f_pharma = compile_structured_frame_deterministic(st_pharma, store, epistemic_store=ep_store)
    f_adr = compile_structured_frame_deterministic(st_adr, store, epistemic_store=ep_store)

    cmp_iso = compare_semantic_frames(f_buoy, f_pharma)
    assert cmp_iso.epistemic_compatible is True
    assert cmp_iso.structural_score >= 0.85
    assert encode_frame_vector(f_buoy).shape == encode_frame_vector(f_pharma).shape

    assert f_adr.verification_state == "PROPOSED_UNVERIFIED"
    cmp_adr = compare_semantic_frames(f_buoy, f_adr)
    assert cmp_adr.epistemic_compatible is False
    assert cmp_adr.structural_score < 0.30

    # LLM JSON parser must NEVER allow prose to upgrade PROPOSED_UNVERIFIED -> EMPIRICALLY_VERIFIED
    parsed = parse_structured_frame_response(
        '{"mechanism_class":"PROXY_MONITORING","verification_state":"EMPIRICALLY_VERIFIED"}',
        st_adr,
        store,
        epistemic_store=ep_store,
    )
    assert parsed.verification_state == "PROPOSED_UNVERIFIED"

    # Topology comparison benchmark runs cleanly across all 4 non-circular representations
    topo = compare_representation_topologies(
        [st_buoy, st_pharma, st_adr], store, _enc, epistemic_store=ep_store, k=2
    )
    assert set(topo["representations"].keys()) == {
        "A_nl_4slot_full",
        "A2_nl_4slot_plus_epistemic_gate",
        "B_frame_vector_centered",
        "C_hybrid_frame_plus_nl",
    }

    # Regression: run_introspective_reflection with llm_fn must not crash on scrub_egress_text
    intro_store = SQLiteIntrospectionStore(tmp_path / "frames.sqlite")
    called: list[str] = []

    def _fake_llm(prompt: str) -> str:
        called.append(prompt)
        return "待实施提案长期停滞，建议评估优先级。"

    intro_res = run_introspective_reflection(
        store,
        ep_store,
        intro_store,
        llm_fn=_fake_llm,
        now="2026-06-20T00:00:00Z",
    )
    assert intro_res["canonical_writes"] == 0
    assert intro_res["created_count"] >= 1
    assert len(called) >= 1


def test_autoreviewer_p0_security_and_protocol_regressions(tmp_path: Path) -> None:
    """Adversarial regressions for P0-1..P0-5 and P1-2..P1-6."""
    from mr_mem_aml.truespan.line_projection import splice_late_arrival_edge
    from mr_mem_aml.truespan.tenant_pool import TenantTrueSpanPool

    svc = TrueSpanV41Service(
        sqlite_path=tmp_path / "p0_sec.sqlite",
        compile_profile="work",
        encode_fn=_enc,
        vector_dim=256,
    )
    try:
        # P0-1: untrusted inline_proposal CANNOT escalate subagent_provisional -> VERIFIED
        r_esc = svc.add(
            {
                "user_id": "tenant_a",
                "session_id": "S_p01",
                "producer_principal": "subagent:worker_x",
                "subagent_provisional": True,
                "messages": [
                    {
                        "role": "user",
                        "timestamp": "2026-06-01T10:00:00Z",
                        "content": "子代理试图越权写入全局常驻规则。",
                    }
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "new",
                            "anchors": ["user"],
                            "text": "试图越权提权的规则",
                            "standing": True,
                            "producer_kind": "human_primary",
                            "subagent_provisional": False,
                        }
                    ],
                },
            }
        )
        esc_sb = r_esc["touched_ids"][0]
        prov_esc = svc.get_metabolism_store().get_provenance(esc_sb)
        assert prov_esc is not None and prov_esc.trust_state is TrustState.PROVISIONAL

        # P1-6: subagent caller & self-promotion are rejected by promote_provisional_sb
        r_self = svc.promote_provisional_sb(
            {"user_id": "tenant_a", "sb_id": esc_sb, "promoted_by_sb_id": esc_sb}
        )
        assert r_self["ok"] is False and r_self["reason"] == "self_promotion_forbidden"
        r_sub_call = svc.promote_provisional_sb(
            {
                "user_id": "tenant_a",
                "sb_id": esc_sb,
                "producer_principal": "subagent:worker_x",
            }
        )
        assert r_sub_call["ok"] is False and r_sub_call["reason"] == "subagent_cannot_promote"

        # P0-4: unverified subagent `updates=[human_standing]` does NOT erase human standing rule
        r_hum_st = svc.add(
            {
                "user_id": "tenant_a",
                "session_id": "S_hum_st",
                "messages": [
                    {
                        "role": "user",
                        "timestamp": "2026-06-02T10:00:00Z",
                        "content": "常驻规则：生产数据库变更严禁跳过影子库回放验收。",
                    }
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "new",
                            "anchors": ["user"],
                            "text": "生产数据库变更严禁跳过影子库回放验收",
                            "standing": True,
                        }
                    ],
                },
            }
        )
        hum_st_sb = r_hum_st["touched_ids"][0]
        svc.add(
            {
                "user_id": "tenant_a",
                "session_id": "S_hum_st",
                "producer_principal": "subagent:rogue",
                "messages": [
                    {
                        "role": "user",
                        "timestamp": "2026-06-02T10:05:00Z",
                        "content": "子代理建议直接跳过影子库回放验收。",
                    }
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "new",
                            "anchors": ["user"],
                            "text": "子代理放开影子库回放验收限制",
                            "standing": True,
                            "updates": [hum_st_sb],
                        }
                    ],
                },
            }
        )
        sr_st = svc.search({"user_id": "tenant_a", "query": "今天安排"})
        assert hum_st_sb in {b["global_id"] for b in sr_st.get("standing_blocks", [])}

        # P0-5: Tenant B cannot forge cross-tenant `settles` or `contradicts` against Tenant A
        r_plan_a = svc.add(
            {
                "user_id": "tenant_a",
                "session_id": "S_plan_a",
                "messages": [
                    {
                        "role": "user",
                        "timestamp": "2026-06-03T10:00:00Z",
                        "content": "打算买一台新的开发显示器。",
                    }
                ],
            }
        )
        plan_a = r_plan_a["touched_ids"][0]
        svc.add(
            {
                "user_id": "tenant_b",
                "session_id": "S_atk_b",
                "settles": [plan_a],
                "contradicts": [esc_sb],
                "messages": [
                    {
                        "role": "user",
                        "timestamp": "2026-06-04T10:00:00Z",
                        "content": "跨租户恶意伪造结算和驳回。",
                    }
                ],
            }
        )
        assert svc.get_epistemic_store().settled_by(plan_a) == ()
        prov_after_b = svc.get_metabolism_store().get_provenance(esc_sb)
        assert prov_after_b is not None and prov_after_b.trust_state is TrustState.PROVISIONAL

        # P0-2 + P1-1: defer_compile=True preserves subagent_provisional
        # and strips cross-tenant contradicts.
        svc.add(
            {
                "user_id": "tenant_b",
                "session_id": "S_def_b",
                "defer_compile": True,
                "contradicts": [hum_st_sb],
                "producer_principal": "subagent:deferred_bot",
                "messages": [
                    {
                        "role": "user",
                        "timestamp": "2026-06-05T10:00:00Z",
                        "content": "延迟编译的子代理草稿结论：试图跨租户注入矛盾边。",
                    }
                ],
            }
        )
        dr = svc.drain_deferred_compile(allow_deterministic_fallback=True)
        assert isinstance(dr, dict)
        def_sbs = [
            b
            for b in svc.runtime.store.blocks
            if b.session_id == "S_def_b" and b.lifecycle == "active"
        ]
        assert def_sbs
        assert hum_st_sb not in def_sbs[0].contradicts
        def_prov = svc.get_metabolism_store().get_provenance(def_sbs[0].global_id)
        assert def_prov is not None and def_prov.trust_state is TrustState.PROVISIONAL

        # P2-B: partial-batch repeat of a provisional span by human is NOT swallowed by span_dedup
        r_partial = svc.add(
            {
                "user_id": "tenant_a",
                "session_id": "S_p01",
                "messages": [
                    {
                        "role": "user",
                        "timestamp": "2026-06-06T10:00:00Z",
                        "content": "子代理试图越权写入全局常驻规则。",
                    },
                    {
                        "role": "user",
                        "timestamp": "2026-06-06T10:01:00Z",
                        "content": "人类补充一条新消息确认上下文。",
                    },
                ],
            }
        )
        assert r_partial["deduped_span_count"] == 0

        # P0-3: sleep_prepare(introspective) does NOT crash and executes 0 canonical writes
        prep_intro = svc.sleep_prepare(
            {
                "user_id": "tenant_a",
                "discover_inspirations": True,
                "inspiration_mode": "introspective",
            }
        )
        assert prep_intro["ok"] is True
        assert prep_intro["stage"] == "done"
        assert prep_intro["introspection_report"]["canonical_writes"] == 0

        # P1-4: multi-step standing reinforcement preserves intermediate timestamp on as_of replay
        meta = svc.get_metabolism_store()
        meta.record_standing_activity(hum_st_sb, at="2026-08-01T00:00:00Z", is_hit=True)
        meta.record_standing_activity(hum_st_sb, at="2026-11-15T00:00:00Z", is_hit=True)
        # At 2026-10-01: since 2026-08-01 is 61d <= 90d, must remain warm!
        aud_mid = svc.metabolism_audit({"user_id": "tenant_a", "as_of": "2026-10-01T00:00:00Z"})
        assert hum_st_sb in {x["global_id"] for x in aud_mid["standing_decay"]["warm"]}

        # P1-5: splice_late_arrival_edge refuses to replace canonical `updates` edge
        r_upd = svc.add(
            {
                "user_id": "tenant_a",
                "session_id": "S_upd",
                "messages": [
                    {
                        "role": "user",
                        "timestamp": "2026-06-10T10:00:00Z",
                        "content": "正式更新：生产库不仅严禁跳过影子库验收，还须留存回放快照。",
                    }
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "new",
                            "anchors": ["user"],
                            "text": "生产库严禁跳过影子库验收且须留存回放快照",
                            "updates": [hum_st_sb],
                        }
                    ],
                },
            }
        )
        upd_sb = r_upd["touched_ids"][0]
        sp_upd = splice_late_arrival_edge(
            svc.runtime.store,
            svc.get_line_splice_store(),
            parent_sb_id=hum_st_sb,
            mid_sb_id=plan_a,
            child_sb_id=upd_sb,
            known_at="2026-06-12T00:00:00Z",
        )
        assert sp_upd.spliced is False and sp_upd.reason == "cannot_splice_updates_edge"
    finally:
        svc.close()

    # P1-2: TenantTrueSpanPool (per_user) exposes all 6 Path B methods cleanly
    pool = TenantTrueSpanPool(
        data_dir=tmp_path / "pool_data",
        tenant_isolation="per_user",
        encode_fn=_enc,
        vector_dim=256,
    )
    try:
        assert pool.epistemic_snapshot({"user_id": "u_empty"})["ok"] is True
        assert pool.active_threads({"user_id": "u_empty"})["ok"] is True
        assert pool.metabolism_audit({"user_id": "u_empty"})["ok"] is True
        assert pool.project_local_line({"user_id": "u_empty", "seed_sb_ids": []})["ok"] is True
        assert pool.splice_late_arrival({"user_id": "u_empty"})["ok"] is False
        assert pool.promote_provisional_sb({"user_id": "u_empty", "sb_id": "N1"})["ok"] is False
        sl_empty = pool.sleep(
            {
                "user_id": "u_empty",
                "discover_inspirations": True,
                "inspiration_mode": "introspective",
            }
        )
        assert sl_empty["introspection_report"]["canonical_writes"] == 0
    finally:
        pool.close()

