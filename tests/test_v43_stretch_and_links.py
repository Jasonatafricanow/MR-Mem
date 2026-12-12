"""Unit and invariant tests for exp/v43 Stretch projection, 4-slot cards, and sleep links."""

from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

import numpy as np

from mr_mem_aml.truespan.contract import CompiledSB
from mr_mem_aml.truespan.engine import TrueSpanReadout, TrueSpanStore
from mr_mem_aml.truespan.runtime_modes import local_ngram_encode
from mr_mem_aml.truespan.segmenter import Span
from mr_mem_aml.truespan.storage_sqlite import SQLiteTrueSpanRepository
from mr_mem_aml.truespan.stretch import (
    SQLiteStretchStore,
    StretchLink,
    StretchQueryIndex,
    StretchStructureCard,
    build_stretch_bm25,
    build_stretches_from_store,
    consolidate_sleep_stretches,
    extract_self_anchor_banned_terms,
    extract_stretch_cards,
    has_cross_experience_intent,
    lint_structure_card,
    prescreen_stretch_pairs,
    sanitize_structure_card,
)


def _mk_span(
    msg_idx: int,
    text: str,
    *,
    session_id: str = "S1",
    role: str = "user",
    ts: str = "2026-09-01T10:00:00Z",
    part_idx: int = 1,
) -> Span:
    return Span(
        span_id=f"M{msg_idx}.{part_idx}",
        msg_id=f"M{msg_idx}",
        msg_idx=msg_idx,
        part_idx=part_idx,
        session_id=session_id,
        role=role,
        speaker="User" if role == "user" else "Assistant",
        timestamp=ts,
        kind="prose",
        full_text=text,
        source_kind="user_authored",
    )


def _mk_sb(
    bid: str,
    spans: list[str],
    text: str,
    *,
    session_id: str = "S1",
    standing: bool = False,
    facets: list[str] | None = None,
    after: list[str] | None = None,
    updates: list[str] | None = None,
    forgets: list[str] | None = None,
    contradicts: list[str] | None = None,
) -> CompiledSB:
    return CompiledSB(
        id=bid,
        spans=spans,
        text=text,
        session_id=session_id,
        standing=standing,
        facets=list(facets or []),
        after=list(after or []),
        updates=list(updates or []),
        forgets=list(forgets or []),
        contradicts=list(contradicts or []),
    )


class V43StretchAndLinksTests(unittest.TestCase):
    """Verify Phase 1-3 mechanisms, bitemporal bounds, SQLite WAL isolation, and 0-leak guards."""

    def test_01_updates_prefold_and_topology_fork_merge_and_hasse(self) -> None:
        store = TrueSpanStore()
        spans = [
            _mk_span(1, "设置连接池参数初版", ts="2026-08-01T10:00:00Z"),
            _mk_span(2, "调整连接池参数第二版", ts="2026-08-02T10:00:00Z"),
            _mk_span(3, "最终锁定连接池参数终版", ts="2026-08-03T10:00:00Z"),
            _mk_span(4, "开始排查网关限流根因", ts="2026-08-04T10:00:00Z"),
            _mk_span(5, "定位探针只查存活未查真实状态", ts="2026-08-05T10:00:00Z"),
            _mk_span(6, "分叉方案一：加独立回执对账", ts="2026-08-06T10:00:00Z"),
            _mk_span(7, "分叉方案一补全回执告警落地", ts="2026-08-07T10:00:00Z"),
            _mk_span(8, "分叉方案二：增加备机健康校验", ts="2026-08-08T10:00:00Z"),
            _mk_span(9, "静态偏好：回答保持简洁", ts="2026-08-09T10:00:00Z"),
        ]
        # N1 <-updates- N2 <-updates- N3 (must fold into 1 Unit-Stretch with revises=[N1, N2])
        # N4 -> N5 (linear) -> forks to [N6 -> N7] and [N8]
        # Also add transitive shortcut N4 -> N5 -> N6? No, N4 -> N5 is 2-node, let's test shortcut
        # inside [N6 -> N7] + [N10] below.
        c_sbs = [
            _mk_sb("B1", ["M1.1"], "初始化连接池参数方案第一版"),
            _mk_sb("B2", ["M2.1"], "更新连接池参数方案至第二版", updates=["B1"]),
            _mk_sb("B3", ["M3.1"], "最终确定连接池并发参数配置", updates=["B2"]),
            _mk_sb("B4", ["M4.1"], "排查网关限流吞没异常的起因"),
            _mk_sb("B5", ["M5.1"], "查明探针仅查进程存活未查真实状态", after=["B4"]),
            _mk_sb("B6", ["M6.1"], "方案一新增独立回执校验门禁", after=["B5"]),
            _mk_sb("B7", ["M7.1"], "方案一上线独立回执告警修复闭环", after=["B6", "B5"]),
            _mk_sb("B8", ["M8.1"], "方案二增加备机真实状态读取校验", after=["B5"]),
            _mk_sb("B9", ["M9.1"], "长期偏好：回复保持简洁直接", standing=True),
        ]
        store.ingest_window(spans, c_sbs)

        stretches = build_stretches_from_store(store)
        by_members = {tuple(s.member_sb_ids): s for s in stretches}

        # 3-step updates chain folded to a single node N3 with provenance [N1, N2]
        self.assertIn(("N3",), by_members)
        self.assertEqual(by_members[("N3",)].revises_sb_ids, ["N1", "N2"])
        self.assertEqual(by_members[("N3",)].stretch_summary, store.block_by_id["N3"].text)

        # Fork at N5 (out_degree=2 after Hasse pruning of B5->B7 shortcut!):
        # [N4, N5] closes at fork; [N6, N7] stays intact as 2-node chain; [N8] is branch 2
        self.assertIn(("N4", "N5"), by_members)
        self.assertIn(("N6", "N7"), by_members)
        self.assertIn(("N8",), by_members)
        self.assertEqual(by_members[("N4", "N5")].head_sb_id, "N4")
        self.assertEqual(by_members[("N4", "N5")].tail_sb_id, "N5")
        self.assertEqual(by_members[("N4", "N5")].occurred_start, "2026-08-04T10:00:00Z")
        self.assertEqual(by_members[("N4", "N5")].occurred_end, "2026-08-05T10:00:00Z")
        self.assertEqual(by_members[("N4", "N5")].known_at, "2026-08-05T10:00:00Z")

        # Standing unit-stretch is marked is_process_bearing=False
        self.assertIn(("N9",), by_members)
        self.assertFalse(by_members[("N9",)].is_process_bearing)

    def test_02_open_tail_and_bitemporal_as_of_zero_leak(self) -> None:
        store = TrueSpanStore()
        spans = [
            _mk_span(1, "八月一日发现交易回测滑点异常", session_id="S1", ts="2026-08-01T10:00:00Z"),
            _mk_span(
                2,
                "八月十日查明因删去流动性条件导致失效",
                session_id="S1",
                ts="2026-08-10T10:00:00Z",
            ),
            _mk_span(3, "正在进行中的新会话排查记录", session_id="S2", ts="2026-08-12T10:00:00Z"),
        ]
        c_sbs = [
            _mk_sb("B1", ["M1.1"], "八月发现回测滑点异常触发排查", session_id="S1"),
            _mk_sb(
                "B2",
                ["M2.1"],
                "查明因删去流动性前提导致外推证伪并加约束修复",
                session_id="S1",
                after=["B1"],
            ),
            _mk_sb("B3", ["M3.1"], "正在排查新的实时数据延迟异常", session_id="S2"),
        ]
        store.ingest_window(spans, c_sbs)

        stretches = build_stretches_from_store(store, open_frontier_ids={"N3"})
        by_head = {s.head_sb_id: s for s in stretches}
        self.assertTrue(by_head["N1"].is_closed)
        self.assertEqual(by_head["N1"].known_at, "2026-08-10T10:00:00Z")
        self.assertFalse(by_head["N3"].is_closed)
        self.assertEqual(by_head["N3"].stretch_summary, "")
        self.assertFalse(by_head["N3"].is_process_bearing)

        # Populate closed summary on S1 (`N1..N2`) and verify as_of="2026-08-05" hides it!
        by_head["N1"].stretch_summary = "八月十日最终定论：滑点异常源于删去流动性约束，已重算修复。"
        s_idx = StretchQueryIndex(store, stretches, [], local_ngram_encode)
        ro = TrueSpanReadout(store, local_ngram_encode, domain="rd", compile_profile="work")

        # Mask future span M2.1 and future SB N2 at as_of = 2026-08-05
        sb_ok = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        sp_ok = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        res = ro.retrieve_pure_mechanism(
            "回测滑点异常",
            z_sig=0.5,
            active_sb_mask=sb_ok,
            visible_span_mask=sp_ok,
            sb_full_visible_mask=sb_ok,
            stretch_index=s_idx,
            as_of="2026-08-05T00:00:00Z",
            layered_readout=True,
        )
        # Future stretch summary (known_at=2026-08-10 > as_of) MUST be invisible!
        self.assertEqual(res["visible_stretches"], [])
        # Prefix SB N1 falls back to Open Tail and exposes M1.1 cleanly
        self.assertIn(0, res["focal_sb_indices"])
        self.assertIn(0, res["span_indices"])
        self.assertNotIn(1, res["span_indices"])

    def test_03_sqlite_three_tables_preserve_v411_schema_and_rejection_ledger(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "truespan_v43.sqlite"
            repo = SQLiteTrueSpanRepository(db_path)
            store = TrueSpanStore()
            spans = [
                _mk_span(
                    1,
                    "主链路健康探针只查进程存活未读真实状态文件",
                    session_id="S1",
                    ts="2026-08-01T10:00:00Z",
                ),
                _mk_span(
                    2,
                    "告警推送被限流静默吞没而任务误标绿灯无错",
                    session_id="S2",
                    ts="2026-08-05T10:00:00Z",
                ),
            ]
            c_sbs = [
                _mk_sb(
                    "B1",
                    ["M1.1"],
                    "健康探针只查进程存活导致状态背离，改为读取真实状态文件修复",
                    session_id="S1",
                ),
                _mk_sb(
                    "B2",
                    ["M2.1"],
                    "推送被限流静默吞没且任务误标无错，新增独立回执核验补发修复",
                    session_id="S2",
                ),
            ]
            repo.commit_window(
                store, spans, c_sbs, compile_profile="work", encode_fn=local_ngram_encode
            )

            # Capture original v4.1.1 table schema before creating stretch tables
            conn = sqlite3.connect(str(db_path))
            orig_tables = {
                r[0]: r[1]
                for r in conn.execute(
                    "SELECT name, sql FROM sqlite_master "
                    "WHERE type='table' AND name NOT LIKE 'sqlite_%';"
                ).fetchall()
            }
            conn.close()

            st_repo = SQLiteStretchStore(db_path)
            stretches = build_stretches_from_store(store)
            for st in stretches:
                st.arc_type = "SILENT_BLINDSPOT"
                st.operator_tags = ["PROXY_STATE_DIVERGENCE", "INDEPENDENT_RECEIPT_AUDIT"]
                st.slot_expectation = "表层探针仅依据代理信号判定主链路正常"
                st.slot_rupture = "表层代理信号与下游真实状态背离导致静默失效漏报"
                st.slot_diagnosis = "通过外部对照核验真实状态揭穿表层盲区"
                st.slot_operator = "引入独立回执审计与真实状态强校验修补门禁"
            st_repo.upsert_stretches(stretches)

            # Verify ZERO schema changes to all original v4.1.1 tables & all 5 SQL invariants == 0!
            conn = sqlite3.connect(str(db_path))
            after_tables = {
                r[0]: r[1]
                for r in conn.execute(
                    "SELECT name, sql FROM sqlite_master "
                    "WHERE type='table' AND name NOT LIKE 'sqlite_%';"
                ).fetchall()
            }
            conn.close()
            for tname, tsql in orig_tables.items():
                self.assertEqual(after_tables[tname], tsql, f"v4.1.1 table {tname} mutated!")
            self.assertIn("stretches", after_tables)
            self.assertIn("stretch_links", after_tables)
            self.assertIn("rejected_stretch_pairs", after_tables)
            self.assertEqual(
                repo.verify_integrity(),
                {
                    "leaked_active_bindings": 0,
                    "oversized_atomic_sbs": 0,
                    "illegal_self_loops": 0,
                    "updates_contradicts_collision": 0,
                    "corrupted_vector_blobs": 0,
                },
            )

            # First sleep run rejects the pair -> recorded permanently in rejected_stretch_pairs
            calls = []

            def reject_llm(prompt: str) -> str:
                calls.append(prompt)
                return json.dumps(
                    [
                        {
                            "pair_id": "P1",
                            "verdict": "REJECT",
                            "confidence": 0.2,
                            "rationale": "not aligned",
                        }
                    ]
                )

            res1 = consolidate_sleep_stretches(
                store,
                stretches,
                local_ngram_encode,
                llm_fn=reject_llm,
                stretch_repo=st_repo,
                rupture_min_cos=-1.0,
                operator_min_cos=-1.0,
            )
            self.assertEqual(res1["sent_to_llm_pairs"], 1)
            self.assertEqual(len(res1["new_rejected"]), 1)
            self.assertEqual(len(st_repo.load_rejected_pair_shas()), 1)

            # Second incremental sleep run MUST send 0 pairs (permanent rejection ledger!)
            res2 = consolidate_sleep_stretches(
                store,
                stretches,
                local_ngram_encode,
                llm_fn=reject_llm,
                stretch_repo=st_repo,
                rupture_min_cos=-1.0,
                operator_min_cos=-1.0,
            )
            self.assertEqual(res2["sent_to_llm_pairs"], 0)
            self.assertEqual(len(calls), 1)

    def test_04_dynamic_self_anchor_linter_retry_sanitize_and_egress_scrub(self) -> None:
        store = TrueSpanStore()
        spans = [
            _mk_span(
                1,
                "alpha_engine.py 端口 :9981 在 2026-08-01 误把 "
                "sk-secret1234567890abcdefg 写入日志导致限流",
                session_id="S1",
                ts="2026-08-01T10:00:00Z",
            ),
            _mk_span(2, "日常买菜清单整理完毕", session_id="S2", ts="2026-08-02T10:00:00Z"),
            _mk_span(3, "周末阅读笔记归档完毕", session_id="S3", ts="2026-08-03T10:00:00Z"),
        ]
        c_sbs = [
            _mk_sb(
                "B1",
                ["M1.1"],
                "排查 alpha_engine.py 限流故障并修复 sk-secret1234567890abcdefg 泄漏",
                session_id="S1",
                facets=["AlphaGateway"],
            ),
            _mk_sb("B2", ["M2.1"], "整理日常买菜清单与冰箱库存", session_id="S2"),
            _mk_sb("B3", ["M3.1"], "归档周末阅读笔记目录", session_id="S3"),
        ]
        store.ingest_window(spans, c_sbs)
        stretches = build_stretches_from_store(store)
        bm = build_stretch_bm25(store, stretches)
        banned = extract_self_anchor_banned_terms(store, stretches[0], bm)
        self.assertIn("alpha_engine.py", banned)
        self.assertIn("AlphaGateway", banned)

        # Card leaking code path, number, and facet must fail lint
        dirty_card = StretchStructureCard(
            stretch_id="S1",
            arc_type="SILENT_BLINDSPOT",
            operator_tags=["SILENT_DROP"],
            slot_expectation="alpha_engine.py 默认在 2026-08-01 正常输出",
            slot_rupture="AlphaGateway 在 99% 场景下静默丢弃输出",
            slot_diagnosis="通过外部对照排查发现异常",
            slot_operator="引入独立回执审计修补门禁",
        )
        viols = lint_structure_card(dirty_card, banned)
        self.assertGreaterEqual(len(viols), 3)
        cleaned = sanitize_structure_card(dirty_card, banned)
        self.assertEqual(lint_structure_card(cleaned, banned), [])

        # Verify extract_stretch_cards scrubs credentials before egress & retries on violation
        seen_prompts: list[str] = []

        def mock_llm(prompt: str) -> str:
            seen_prompts.append(prompt)
            if len(seen_prompts) == 1:
                # First attempt leaks banned term -> triggers retry
                return json.dumps(
                    [
                        {
                            "stretch_id": "S1",
                            "stretch_summary": "",
                            "arc_type": "SILENT_BLINDSPOT",
                            "operator_tags": ["SILENT_DROP"],
                            "slot_expectation": "alpha_engine.py 默认表层探针正常",
                            "slot_rupture": "表层探针掩盖下游静默丢失",
                            "slot_diagnosis": "外部独立对照揭穿真实状态背离",
                            "slot_operator": "引入独立回执校验修补门禁",
                        }
                    ],
                    ensure_ascii=False,
                )
            return json.dumps(
                [
                    {
                        "stretch_id": "S1",
                        "stretch_summary": "",
                        "arc_type": "SILENT_BLINDSPOT",
                        "operator_tags": ["SILENT_DROP"],
                        "slot_expectation": "主链路默认依赖表层探针判定正常",
                        "slot_rupture": "表层探针掩盖下游消费端静默丢失",
                        "slot_diagnosis": "通过外部独立对照揭穿真实状态背离",
                        "slot_operator": "引入独立回执核验修补守卫门禁",
                    }
                ],
                ensure_ascii=False,
            )

        res = extract_stretch_cards(
            store, [stretches[0]], llm_fn=mock_llm, bm25=bm, max_lint_retries=1
        )
        self.assertEqual(res["lint_retries"], 1)
        self.assertTrue(all("sk-secret1234567890abcdefg" not in p for p in seen_prompts))
        self.assertEqual(
            lint_structure_card(
                StretchStructureCard(
                    stretch_id="S1",
                    arc_type=stretches[0].arc_type,
                    operator_tags=stretches[0].operator_tags,
                    slot_expectation=stretches[0].slot_expectation,
                    slot_rupture=stretches[0].slot_rupture,
                    slot_diagnosis=stretches[0].slot_diagnosis,
                    slot_operator=stretches[0].slot_operator,
                ),
                banned,
            ),
            [],
        )

    def test_05_dual_slot_gate_rejects_single_slot_false_similarity(self) -> None:
        store = TrueSpanStore()
        spans = [
            _mk_span(1, "甲系统排查故障并修补完成", session_id="S1", ts="2026-08-01T10:00:00Z"),
            _mk_span(2, "乙领域发现异常并调整机制", session_id="S2", ts="2026-08-02T10:00:00Z"),
        ]
        c_sbs = [
            _mk_sb("B1", ["M1.1"], "甲系统表层探针失真导致异常，改为回执校验修复", session_id="S1"),
            _mk_sb("B2", ["M2.1"], "乙领域参数过度扩张导致失衡，改用静态缩容策略", session_id="S2"),
        ]
        store.ingest_window(spans, c_sbs)
        stretches = build_stretches_from_store(store)
        stretches[0].arc_type = "SILENT_BLINDSPOT"
        stretches[0].slot_expectation = "E_A"
        stretches[0].slot_rupture = "RUP_SAME"
        stretches[0].slot_diagnosis = "D_A"
        stretches[0].slot_operator = "OP_ALPHA"

        stretches[1].arc_type = "SILENT_BLINDSPOT"
        stretches[1].slot_expectation = "E_B"
        stretches[1].slot_rupture = "RUP_SAME"
        stretches[1].slot_diagnosis = "D_B"
        stretches[1].slot_operator = "OP_ORTHOGONAL"

        # Custom orthogonal encoder: matter=0.0, rupture=1.0, operator=0.0
        vec_map = {
            stretches[0].stretch_summary: np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            stretches[1].stretch_summary: np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
            "RUP_SAME": np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32),
            "OP_ALPHA": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            "OP_ORTHOGONAL": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
            "E_A": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            "E_B": np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
            "D_A": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            "D_B": np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
        }

        def orth_enc(texts: list[str]) -> np.ndarray:
            return np.stack([vec_map[t] for t in texts], axis=0)

        cands, _ = prescreen_stretch_pairs(store, stretches, orth_enc)
        # Single-slot high rupture + orthogonal operator MUST be rejected!
        self.assertEqual(cands, [])

        # When BOTH rupture and operator match, candidate passes cleanly!
        stretches[1].slot_operator = "OP_ALPHA"
        cands2, _ = prescreen_stretch_pairs(store, stretches, orth_enc)
        self.assertEqual(len(cands2), 1)
        self.assertEqual(cands2[0]["link_kind"], "SURFACE2_ANALOGY")

    def test_06_query_layered_readout_and_stretch_links_zero_tombstone_leak(self) -> None:
        store = TrueSpanStore()
        spans = [
            _mk_span(1, "部署风控网关初始健康检测机制", session_id="S1", ts="2026-08-01T10:00:00Z"),
            _mk_span(
                2,
                "详尽的冗余背景说明文字用于测试分层读出压缩",
                session_id="S1",
                ts="2026-08-01T10:05:00Z",
                part_idx=2,
            ),
            _mk_span(
                3,
                "发现风控探针只查进程存活导致状态背离",
                session_id="S1",
                ts="2026-08-02T10:00:00Z",
            ),
            _mk_span(
                4,
                "运动打卡记录被逐字核对门禁静默拦截并补加回执",
                session_id="S2",
                ts="2026-08-10T10:00:00Z",
            ),
            _mk_span(
                5, "忘记我的秘密银行卡密码九九八一", session_id="S3", ts="2026-08-12T10:00:00Z"
            ),
            _mk_span(
                6, "例行巡检全部绿灯正常无配置改动", session_id="S4", ts="2026-08-13T10:00:00Z"
            ),
        ]
        c_sbs = [
            _mk_sb("B1", ["M1.1", "M1.2"], "部署风控网关初始健康检测机制", session_id="S1"),
            _mk_sb(
                "B2",
                ["M3.1"],
                "查明风控探针只查进程存活与真实状态背离，改为读取真实状态修复",
                session_id="S1",
                after=["B1"],
            ),
            _mk_sb(
                "B3",
                ["M4.1"],
                "查明运动打卡因逐字核对过严被拦截，放宽门禁并增加回执修复",
                session_id="S2",
            ),
            _mk_sb("B4", ["M5.1"], "用户要求忘记银行卡密码记录", session_id="S3", forgets=["SELF"]),
        ]
        store.ingest_window(spans, c_sbs, noop_span_ids=["M6.1"])

        stretches = build_stretches_from_store(store)
        # Archived B4 must NEVER enter stretches!
        all_members = {m for st in stretches for m in st.member_sb_ids}
        self.assertNotIn("N4", all_members)

        st_s1 = next(st for st in stretches if "N2" in st.member_sb_ids)
        st_s2 = next(st for st in stretches if "N3" in st.member_sb_ids)
        st_s1.stretch_summary = "风控探针初版仅查存活，后查明与真实状态背离并改为真实状态校验。"
        st_s1.arc_type = "SILENT_BLINDSPOT"
        st_s1.slot_expectation = "表层探针默认代表主链路正常"
        st_s1.slot_rupture = "表层代理信号与真实状态背离导致漏报"
        st_s1.slot_diagnosis = "外部对照核验揭穿盲区"
        st_s1.slot_operator = "引入真实状态与独立回执校验门禁"

        st_s2.arc_type = "OVER_STRICT_GUARD"
        st_s2.slot_expectation = "表层校验门禁默认准确放行"
        st_s2.slot_rupture = "表层代理规则与真实语义背离导致静默拦截"
        st_s2.slot_diagnosis = "外部核对揭穿守卫盲区"
        st_s2.slot_operator = "引入放宽校验与独立回执审计算子"

        link = StretchLink(
            link_id="SL_TEST_ANALOGY",
            stretch_a_id=st_s1.stretch_id,
            stretch_b_id=st_s2.stretch_id,
            link_kind="SURFACE2_ANALOGY",
            confidence=0.91,
            rationale=(
                "both suffer proxy-vs-real-state blindspot fixed by independent receipt check"
            ),
            derived_known_at="2026-08-10T10:00:00Z",
        )
        s_idx = StretchQueryIndex(store, stretches, [link], local_ngram_encode)
        ro = TrueSpanReadout(store, local_ngram_encode, domain="rd", compile_profile="work")

        self.assertTrue(has_cross_experience_intent("我们在不同领域都踩过哪些共同模式和盲区？"))

        # Query targeting S1 with cross-experience intent wakes S2 via SURFACE2_ANALOGY (0 LLM!)
        res_b2 = ro.retrieve_pure_mechanism(
            "风控探针和不同领域里有哪些共同模式的盲区？",
            z_sig=0.8,
            stretch_index=s_idx,
            as_of="2026-08-20T00:00:00Z",
            layered_readout=True,
            enable_stretch_links=True,
        )
        self.assertIn(2, res_b2["sb_indices"])  # N3 woken via SURFACE2_ANALOGY!
        self.assertEqual(len(res_b2["stretch_link_hits"]), 1)
        self.assertEqual(res_b2["stretch_link_hits"][0]["link_kind"], "SURFACE2_ANALOGY")
        # Tombstone (span idx 4) & NOOP (span idx 5) must NEVER leak
        self.assertNotIn(4, res_b2["span_indices"])
        self.assertNotIn(5, res_b2["span_indices"])

        # Under as_of BEFORE link.derived_known_at (2026-08-05 < 2026-08-10), link MUST NOT fire!
        sb_ok_early = np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float32)
        sp_ok_early = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        res_early = ro.retrieve_pure_mechanism(
            "风控探针和不同领域里有哪些共同模式的盲区？",
            z_sig=0.8,
            active_sb_mask=sb_ok_early,
            visible_span_mask=sp_ok_early,
            sb_full_visible_mask=sb_ok_early,
            stretch_index=s_idx,
            as_of="2026-08-05T00:00:00Z",
            layered_readout=True,
            enable_stretch_links=True,
        )
        self.assertEqual(res_early["stretch_link_hits"], [])
        self.assertNotIn(2, res_early["sb_indices"])


if __name__ == "__main__":
    unittest.main()
