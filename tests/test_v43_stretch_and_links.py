"""Unit and invariant tests for TrueSpan v4.3 Stretch projection, 4-slot cards, and sleep links.

These tests exercise the sleep-time derived layer (`mr_mem_aml.truespan.stretch`) directly,
preserving strict read/write decoupling from default passive `engine.py` retrieval.
"""

from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from mr_mem_aml.truespan.contract import CompiledSB
from mr_mem_aml.truespan.engine import TrueSpanStore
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


def _syn_sk(*parts: str) -> str:
    """Assemble synthetic API-key fixture at runtime without static secret literals."""
    return "-".join(("sk", *parts))


def _iso_ep(iso_ts: str) -> float:
    return datetime.fromisoformat(iso_ts.replace("Z", "+00:00")).astimezone(UTC).timestamp()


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
    """Verify Stretch construction, bitemporal bounds, SQLite isolation, and 0-leak guards."""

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

        # Fork at N5 (out_degree=2 after Hasse pruning of B5->B7 shortcut):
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

    def test_02_open_tail_and_bitemporal_as_of_visibility_zero_leak(self) -> None:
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
        st_closed = by_head["N1"]
        st_open = by_head["N3"]
        self.assertTrue(st_closed.is_closed)
        self.assertEqual(st_closed.known_at, "2026-08-10T10:00:00Z")
        self.assertFalse(st_open.is_closed)
        self.assertEqual(st_open.stretch_summary, "")
        self.assertFalse(st_open.is_process_bearing)

        st_closed.stretch_summary = "八月十日最终定论：滑点异常源于删去流动性约束，已重算修复。"
        s_idx = StretchQueryIndex(store, stretches, [], local_ngram_encode)

        # Future stretch summary (known_at=2026-08-10 > as_of=2026-08-05) MUST be invisible
        self.assertFalse(
            s_idx.is_stretch_summary_visible(
                st_closed.stretch_id,
                as_of_ep=_iso_ep("2026-08-05T00:00:00Z"),
            )
        )
        # Open tail stretch MUST stay invisible regardless of as_of
        self.assertFalse(
            s_idx.is_stretch_summary_visible(
                st_open.stretch_id,
                as_of_ep=_iso_ep("2026-08-20T00:00:00Z"),
            )
        )
        # Closed stretch becomes visible at/after its known_at when members are visible
        self.assertTrue(
            s_idx.is_stretch_summary_visible(
                st_closed.stretch_id,
                as_of_ep=_iso_ep("2026-08-10T10:00:00Z"),
                sb_full_vis=np.array([1.0, 1.0, 0.0], dtype=np.float32),
            )
        )
        # Partial member visibility hides the closed stretch summary
        self.assertFalse(
            s_idx.is_stretch_summary_visible(
                st_closed.stretch_id,
                as_of_ep=_iso_ep("2026-08-20T00:00:00Z"),
                sb_full_vis=np.array([1.0, 0.0, 0.0], dtype=np.float32),
            )
        )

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

            # Verify ZERO schema changes to all original v4.1.1 tables & all 5 SQL invariants == 0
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
            calls: list[str] = []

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

            # Second incremental sleep run MUST send 0 pairs (permanent rejection ledger)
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
        syn_sk = _syn_sk("fixture", "12345678" + "90abcdefg")
        store = TrueSpanStore()
        spans = [
            _mk_span(
                1,
                f"alpha_engine.py 端口 :9981 在 2026-08-01 误把 {syn_sk} 写入日志导致限流",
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
                f"排查 alpha_engine.py 限流故障并修复 {syn_sk} 泄漏",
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
        self.assertTrue(all(syn_sk not in p for p in seen_prompts))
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
        # Single-slot high rupture + orthogonal operator MUST be rejected
        self.assertEqual(cands, [])

        # When BOTH rupture and operator match, candidate passes cleanly
        stretches[1].slot_operator = "OP_ALPHA"
        cands2, _ = prescreen_stretch_pairs(store, stretches, orth_enc)
        self.assertEqual(len(cands2), 1)
        self.assertEqual(cands2[0]["link_kind"], "SURFACE2_ANALOGY")

    def test_06_stretch_index_tombstone_exclusion_and_link_bitemporal_cutoff(self) -> None:
        store = TrueSpanStore()
        spans = [
            _mk_span(1, "部署风控网关初始健康检测机制", session_id="S1", ts="2026-08-01T10:00:00Z"),
            _mk_span(
                2,
                "详尽的冗余背景说明文字用于测试分层投影压缩",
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
        # Archived B4 (forgets=SELF) MUST NEVER enter stretches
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

        self.assertTrue(has_cross_experience_intent("我们在不同领域都踩过哪些共同模式和盲区？"))
        self.assertFalse(has_cross_experience_intent("今天天气怎么样？"))

        # Under as_of AFTER derived_known_at (2026-08-20 >= 2026-08-10), link is visible
        self.assertTrue(s_idx.is_link_visible(0, as_of_ep=_iso_ep("2026-08-20T00:00:00Z")))
        self.assertEqual(len(s_idx.analogy_adj[st_s1.stretch_id]), 1)
        self.assertEqual(s_idx.analogy_adj[st_s1.stretch_id][0][0], st_s2.stretch_id)

        # Under as_of BEFORE derived_known_at (2026-08-05 < 2026-08-10), link MUST NOT fire
        self.assertFalse(s_idx.is_link_visible(0, as_of_ep=_iso_ep("2026-08-05T00:00:00Z")))

        # score_query_slots respects as_of and returns only visible non-routine stretches
        q_text = "表层代理信号与真实状态背离并引入独立回执校验"
        q_vec = local_ngram_encode([q_text])[0]
        early_scores = s_idx.score_query_slots(
            q_text, q_vec, as_of_ep=_iso_ep("2026-08-05T00:00:00Z")
        )
        self.assertEqual([sid for sid, *_ in early_scores], [st_s1.stretch_id])
        late_scores = s_idx.score_query_slots(
            q_text, q_vec, as_of_ep=_iso_ep("2026-08-20T00:00:00Z")
        )
        self.assertEqual({sid for sid, *_ in late_scores}, {st_s1.stretch_id, st_s2.stretch_id})

    def test_07_standing_multi_sb_and_revised_stretches_process_bearing(self) -> None:
        store = TrueSpanStore()
        spans = [
            _mk_span(1, "规则初版：仅检查主进程状态", ts="2026-08-01T10:00:00Z"),
            _mk_span(2, "规则修订：增加真实回执核对", ts="2026-08-02T10:00:00Z"),
            _mk_span(3, "规则延伸：补齐失败重发门禁", ts="2026-08-03T10:00:00Z"),
            _mk_span(4, "单句修订前偏好", ts="2026-08-04T10:00:00Z"),
            _mk_span(5, "单句修订后偏好", ts="2026-08-05T10:00:00Z"),
            _mk_span(6, "冲突立场甲", ts="2026-08-06T10:00:00Z"),
            _mk_span(7, "冲突立场乙", ts="2026-08-07T10:00:00Z"),
            _mk_span(8, "纯静态个人偏好：简洁输出", ts="2026-08-08T10:00:00Z"),
        ]
        c_sbs = [
            _mk_sb("B1", ["M1.1"], "长期规则初版", standing=True),
            _mk_sb("B2", ["M2.1"], "长期规则第二阶段", standing=True, after=["B1"]),
            _mk_sb("B3", ["M3.1"], "长期规则第三阶段", standing=True, after=["B2"]),
            _mk_sb("B4", ["M4.1"], "旧版静态原则", standing=True),
            _mk_sb("B5", ["M5.1"], "新版静态原则", standing=True, updates=["B4"]),
            _mk_sb("B6", ["M6.1"], "立场甲常驻规则", standing=True),
            _mk_sb("B7", ["M7.1"], "立场乙常驻规则", standing=True, contradicts=["B6"]),
            _mk_sb("B8", ["M8.1"], "纯静态偏好保持简洁", standing=True),
        ]
        store.ingest_window(spans, c_sbs)
        stretches = build_stretches_from_store(store)
        by_members = {tuple(s.member_sb_ids): s for s in stretches}

        self.assertTrue(by_members[("N1", "N2", "N3")].is_process_bearing)
        self.assertEqual(by_members[("N5",)].revises_sb_ids, ["N4"])
        self.assertTrue(by_members[("N5",)].is_process_bearing)
        self.assertTrue(by_members[("N6",)].is_process_bearing)
        self.assertTrue(by_members[("N7",)].is_process_bearing)
        self.assertFalse(by_members[("N8",)].is_process_bearing)

    def test_08_cjk_compound_and_ascii_word_boundary_sanitization(self) -> None:
        store = TrueSpanStore()
        spans = [
            _mk_span(
                1,
                "后台进程在时间窗口内触发条件异常导致青屿门店订单丢失并涉及 alpha_engine.py",
                session_id="S1",
                ts="2026-08-01T10:00:00Z",
            ),
            _mk_span(2, "日常散步与阅读笔记记录", session_id="S2", ts="2026-08-02T10:00:00Z"),
            _mk_span(3, "周末采购食材与整理清单", session_id="S3", ts="2026-08-03T10:00:00Z"),
        ]
        c_sbs = [
            _mk_sb(
                "B1",
                ["M1.1"],
                (
                    "排查后台进程在时间窗口内状态转移异常导致青屿门店订单静默丢弃并修复 "
                    "alpha_engine.py"
                ),
                session_id="S1",
                facets=["青屿门店"],
            ),
            _mk_sb("B2", ["M2.1"], "整理日常散步与阅读笔记", session_id="S2"),
            _mk_sb("B3", ["M3.1"], "整理周末采购食材与清单", session_id="S3"),
        ]
        store.ingest_window(spans, c_sbs)
        stretches = build_stretches_from_store(store)
        bm = build_stretch_bm25(store, stretches)
        banned = extract_self_anchor_banned_terms(store, stretches[0], bm)
        self.assertNotIn("台进", banned)
        self.assertNotIn("间窗", banned)
        self.assertIn("青屿门店", banned)
        self.assertIn("alpha_engine.py", banned)

        manual_banned = [*banned, "台进", "间窗", "bar"]
        card = StretchStructureCard(
            stretch_id="S1",
            arc_type="SILENT_BLINDSPOT",
            operator_tags=["SILENT_DROP", "INDEPENDENT_RECEIPT_AUDIT"],
            slot_expectation="表层探针仅检查后台进程存活并假定时间窗口内运转正常",
            slot_rupture="青屿门店写入在状态转移与触发条件异常时被静默丢弃，sidebar与bar边界不同",
            slot_diagnosis="通过外部独立对照核验 alpha_engine.py 暴露真实状态背离",
            slot_operator="改用时间窗口分段审计并在后台进程外引入独立回执门禁",
        )
        cleaned = sanitize_structure_card(card, manual_banned)
        self.assertIn("后台进程", cleaned.slot_expectation)
        self.assertIn("时间窗口", cleaned.slot_expectation)
        self.assertIn("状态转移", cleaned.slot_rupture)
        self.assertIn("触发条件", cleaned.slot_rupture)
        self.assertIn("后台进程", cleaned.slot_operator)
        self.assertIn("时间窗口", cleaned.slot_operator)
        self.assertNotIn("后目标对象程", cleaned.slot_expectation)
        self.assertNotIn("时目标对象口", cleaned.slot_expectation)
        self.assertNotIn("青屿门店", cleaned.slot_rupture)
        self.assertIn("sidebar", cleaned.slot_rupture)
        self.assertEqual(lint_structure_card(cleaned, manual_banned), [])

    def test_09_dual_lane_prescreen_cross_arc_operator_and_bridge_and_idempotency(self) -> None:
        store = TrueSpanStore()
        spans = [
            _mk_span(
                1,
                "量化行情推送被限流吞没后增加独立回执审计",
                session_id="S1",
                ts="2026-08-01T10:00:00Z",
            ),
            _mk_span(
                2,
                "健康记账逐字核对过严后引入独立回执审计",
                session_id="S2",
                ts="2026-08-05T10:00:00Z",
            ),
            _mk_span(
                3,
                "量化行情历史回补接口排查并补齐回执审计",
                session_id="S3",
                ts="2026-08-08T10:00:00Z",
            ),
        ]
        c_sbs = [
            _mk_sb(
                "B1",
                ["M1.1"],
                "量化行情推送链路因频控静默丢弃消息，引入独立回执审计补发修复",
                session_id="S1",
                facets=["QuantPush"],
            ),
            _mk_sb(
                "B2",
                ["M2.1"],
                "健康记账因逐字校验过严拦截写入，放宽校验并增设独立回执审计修复",
                session_id="S2",
                facets=["HealthLog"],
            ),
            _mk_sb(
                "B3",
                ["M3.1"],
                "量化行情历史回补链路延续排查字段过滤问题并完善独立回执审计",
                session_id="S3",
                facets=["QuantPush"],
            ),
        ]
        store.ingest_window(spans, c_sbs)
        stretches = build_stretches_from_store(store)
        stretches[0].arc_type = "SILENT_BLINDSPOT"
        stretches[0].operator_tags = ["SILENT_DROP", "INDEPENDENT_RECEIPT_AUDIT"]
        stretches[0].slot_expectation = "E_Q"
        stretches[0].slot_rupture = "R_BLINDSPOT"
        stretches[0].slot_diagnosis = "D_Q"
        stretches[0].slot_operator = "O_RECEIPT"

        stretches[1].arc_type = "OVER_STRICT_GUARD"
        stretches[1].operator_tags = ["ASYMMETRIC_GUARD", "INDEPENDENT_RECEIPT_AUDIT"]
        stretches[1].slot_expectation = "E_H"
        stretches[1].slot_rupture = "R_STRICT"
        stretches[1].slot_diagnosis = "D_H"
        stretches[1].slot_operator = "O_RECEIPT"

        stretches[2].arc_type = "DRIFTED_CHAIN"
        stretches[2].operator_tags = ["STATE_STALENESS"]
        stretches[2].slot_expectation = "O_RECEIPT"
        stretches[2].slot_rupture = "R_DRIFT"
        stretches[2].slot_diagnosis = "D_Q2"
        stretches[2].slot_operator = "O_OTHER"

        vec_map = {
            stretches[0].stretch_summary: np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            stretches[1].stretch_summary: np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
            stretches[2].stretch_summary: np.array([0.85, 0.0, 0.52678, 0.0], dtype=np.float32),
            "R_BLINDSPOT": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            "R_STRICT": np.array([-0.10, 0.995, 0.0, 0.0], dtype=np.float32),
            "R_DRIFT": np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32),
            "O_RECEIPT": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
            "O_OTHER": np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
            "E_Q": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            "E_H": np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
            "D_Q": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            "D_H": np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
            "D_Q2": np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32),
        }

        def custom_enc(texts: list[str]) -> np.ndarray:
            return np.stack([vec_map[t] for t in texts], axis=0)

        cands, stats = prescreen_stretch_pairs(
            store, stretches, custom_enc, corpus_matter_mean=None
        )
        kinds = {
            (c["stretch_a"].stretch_id, c["stretch_b"].stretch_id): c["link_kind"]
            for c in cands
        }
        s0_id, s1_id, s2_id = (
            stretches[0].stretch_id,
            stretches[1].stretch_id,
            stretches[2].stretch_id,
        )
        self.assertEqual(kinds.get((s0_id, s1_id)), "SURFACE2_ANALOGY")
        self.assertEqual(kinds.get((s0_id, s2_id)), "CROSS_SESSION_BRIDGE")
        self.assertLessEqual(len(cands), 50)
        self.assertEqual(stats["analogy_candidates"], 1)
        self.assertEqual(stats["bridge_candidates"], 1)

        # Idempotent second pass with all pairs rejected returns 0 pairs
        rej = {c["pair_sha256"] for c in cands}
        cands_2, _ = prescreen_stretch_pairs(
            store, stretches, custom_enc, rejected_pair_shas=rej, corpus_matter_mean=None
        )
        self.assertEqual(cands_2, [])

    def test_10_prescreen_blocks_overlapping_forks_and_same_session_analogies(
        self,
    ) -> None:
        store = TrueSpanStore()
        spans = [
            # Forked session A & B with identical/nested time window
            _mk_span(
                1,
                "量化行情排查第一节点",
                session_id="cc:projects:aaa111",
                ts="2026-10-30T19:18:48Z",
            ),
            _mk_span(
                2,
                "量化行情排查收口结论",
                session_id="cc:projects:aaa111",
                ts="2026-10-30T20:01:25Z",
            ),
            _mk_span(
                3,
                "量化行情分叉会话第一节点",
                session_id="cc:projects:bbb222",
                ts="2026-10-30T19:20:00Z",
            ),
            _mk_span(
                4,
                "量化行情分叉会话收口结论",
                session_id="cc:projects:bbb222",
                ts="2026-10-30T19:59:00Z",
            ),
            # Same-session later stretch (same session_id as A -> must NOT form SURFACE2_ANALOGY)
            _mk_span(
                5,
                "不同主题但同会话事件",
                session_id="cc:projects:aaa111",
                ts="2026-10-31T10:00:00Z",
            ),
            # Same workspace within 1 hour of A -> same-domain burst suppressed from analogy
            _mk_span(
                6,
                "同目录紧邻一小时事件",
                session_id="cc:projects:ccc333",
                ts="2026-10-30T20:30:00Z",
            ),
            # Genuinely distinct later cross-domain session (days later, different workspace)
            _mk_span(
                7, "独立健康记账回执修复", session_id="telegram:chat:999", ts="2026-11-05T09:00:00Z"
            ),
        ]
        c_sbs = [
            _mk_sb("B1", ["M1.1"], "量化排查发现静默丢包", session_id="cc:projects:aaa111"),
            _mk_sb(
                "B2",
                ["M2.1"],
                "量化排查加回执修复",
                session_id="cc:projects:aaa111",
                after=["B1"],
            ),
            _mk_sb("B3", ["M3.1"], "量化分叉排查发现丢包", session_id="cc:projects:bbb222"),
            _mk_sb(
                "B4",
                ["M4.1"],
                "量化分叉排查加回执修复",
                session_id="cc:projects:bbb222",
                after=["B3"],
            ),
            _mk_sb("B5", ["M5.1"], "同会话另一事项加回执修复", session_id="cc:projects:aaa111"),
            _mk_sb("B6", ["M6.1"], "同目录紧邻事件加回执修复", session_id="cc:projects:ccc333"),
            _mk_sb(
                "B7",
                ["M7.1"],
                "健康记账表层校验失真加独立回执修复",
                session_id="telegram:chat:999",
            ),
        ]
        store.ingest_window(spans, c_sbs)
        stretches = build_stretches_from_store(store)
        self.assertEqual(len(stretches), 5)
        # Assign distinct summaries & shared structural slots
        sum_vecs = [
            np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),  # s0: quant A
            np.array([0.85, 0.52, 0.0, 0.0], dtype=np.float32),  # s1: forked quant B
            np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),  # s2: same session as s0
            np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32),  # s3: same ws <2h from s0/s1
            np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),  # s4: cross-domain days later
        ]
        vec_map: dict[str, np.ndarray] = {
            "R_SHARED": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            "O_SHARED": np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
            "E_SHARED": np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32),
            "D_SHARED": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        }
        for idx, st in enumerate(stretches):
            st.is_closed = True
            st.is_process_bearing = True
            st.stretch_summary = f"SUMMARY_{idx}"
            st.arc_type = "SILENT_BLINDSPOT"
            st.operator_tags = ["INDEPENDENT_RECEIPT_AUDIT"]
            st.slot_expectation = "E_SHARED"
            st.slot_rupture = "R_SHARED"
            st.slot_diagnosis = "D_SHARED"
            st.slot_operator = "O_SHARED"
            vec_map[st.stretch_summary] = sum_vecs[idx]

        def enc(texts: list[str]) -> np.ndarray:
            return np.stack([vec_map[t] for t in texts], axis=0)

        cands, stats = prescreen_stretch_pairs(
            store, stretches, enc, corpus_matter_mean=None
        )
        pair_ids = {
            tuple(sorted((c["stretch_a"].stretch_id, c["stretch_b"].stretch_id))): c["link_kind"]
            for c in cands
        }
        s0, s1, s2, s3, s4 = [st.stretch_id for st in stretches]
        # Forked overlapping sessions (s0, s1) MUST NOT appear as bridge or analogy
        self.assertNotIn(tuple(sorted((s0, s1))), pair_ids)
        self.assertGreaterEqual(stats["filtered_time_overlap"], 1)
        # Same-session pair (s0, s2) MUST NOT appear as analogy
        self.assertNotIn(tuple(sorted((s0, s2))), pair_ids)
        self.assertGreaterEqual(stats["filtered_same_session"], 1)
        # Same-workspace <2h burst (s0, s3) MUST be suppressed from analogy
        self.assertNotIn(tuple(sorted((s0, s3))), pair_ids)
        self.assertGreaterEqual(stats["filtered_analogy_same_domain"], 1)
        # Genuine cross-domain pair (s0, s4) MUST survive cleanly
        self.assertEqual(pair_ids.get(tuple(sorted((s0, s4)))), "SURFACE2_ANALOGY")

    def test_bounded_2hop_neighborhood_prevents_global_percolation(self) -> None:
        """Bounded 2-hop neighborhood blocks 1- and 2-hop chains while unblocking 3+-hop pairs."""
        store = TrueSpanStore()
        spans = [
            _mk_span(
                i + 1,
                f"跨月独立实验记录{i}",
                session_id=f"s_chain_{i}",
                ts=f"2026-0{i + 3}-01T10:00:00Z",
            )
            for i in range(4)
        ]
        # Connect B1 <- B2 <- B3 <- B4 in one chain (global Union-Find merges all 4!)
        c_sbs = [
            _mk_sb(
                "B1", ["M1.1"], "量化排查发现静默漏报改为独立回执", session_id="s_chain_0"
            ),
            _mk_sb(
                "B2",
                ["M2.1"],
                "日志管线中间过渡检查点记录",
                session_id="s_chain_1",
                after=["B1"],
            ),
            _mk_sb(
                "B3",
                ["M3.1"],
                "网络转发中间过渡检查点记录",
                session_id="s_chain_2",
                after=["B2"],
            ),
            _mk_sb(
                "B4",
                ["M4.1"],
                "健康记账表层校验失真改为独立回执",
                session_id="s_chain_3",
                after=["B3"],
            ),
        ]
        store.ingest_window(spans, c_sbs)
        # Construct 4 single-SB stretches along the 4-node chain (dist 1, 2, 3)
        from mr_mem_aml.truespan.stretch import Stretch

        stretches = []
        vecs: dict[str, np.ndarray] = {
            "R_SHARED": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            "O_SHARED": np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
            "E_SHARED": np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32),
            "D_SHARED": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        }
        basis = np.eye(4, dtype=np.float32)
        for i, blk in enumerate(store.blocks):
            st = Stretch(
                stretch_id=f"S{i + 1}",
                stretch_sha256=f"sha_chain_{i}",
                head_sb_id=blk.global_id,
                tail_sb_id=blk.global_id,
                member_sb_ids=[blk.global_id],
                session_ids=[blk.session_id],
                occurred_start=blk.timestamp,
                occurred_end=blk.timestamp,
                known_at=blk.timestamp,
                is_closed=True,
                is_process_bearing=True,
                stretch_summary=f"CHAIN_SUM_{i}",
                arc_type="SILENT_BLINDSPOT",
                operator_tags=["INDEPENDENT_RECEIPT_AUDIT"],
                slot_expectation="E_SHARED",
                slot_rupture="R_SHARED",
                slot_diagnosis="D_SHARED",
                slot_operator="O_SHARED",
            )
            stretches.append(st)
            vecs[st.stretch_summary] = basis[i]

        cands, _ = prescreen_stretch_pairs(
            store,
            stretches,
            lambda ts: np.stack([vecs[t] for t in ts], axis=0),
            corpus_matter_mean=None,
        )
        pairs = {
            tuple(sorted((c["stretch_a"].stretch_id, c["stretch_b"].stretch_id))) for c in cands
        }
        self.assertNotIn(("S1", "S2"), pairs)  # 1-hop blocked
        self.assertNotIn(("S1", "S3"), pairs)  # 2-hop blocked
        self.assertIn(("S1", "S4"), pairs)  # 3-hop unblocked (no giant-component percolation)

    def test_offline_structural_card_zero_skeleton_and_fallback_isolation(self) -> None:
        """offline_structural=True strips headers, avoids templates, and isolates 0-rule cards."""
        from mr_mem_aml.truespan.stretch import is_deterministic_fallback_card

        store = TrueSpanStore()
        spans = [
            _mk_span(1, "排查静默丢包", session_id="s_off_1", ts="2026-08-01T10:00:00Z"),
            _mk_span(2, "普通过程记录", session_id="s_off_2", ts="2026-08-15T10:00:00Z"),
        ]
        c_sbs = [
            _mk_sb(
                "B1",
                ["M1.1"],
                "[事件记录 | 运维] 用户：原本以为通知通道稳定运行；"
                "但结果静默漏报且无报错；排查发现队列满后被静默吞掉；"
                "最终改为落盘独立回执对账。",
                session_id="s_off_1",
            ),
            _mk_sb(
                "B2",
                ["M2.1"],
                "今天排查了一下周会安排，最后确定改成周四下午开会并同步到日历。",
                session_id="s_off_2",
            ),
        ]
        store.ingest_window(spans, c_sbs)
        stretches = build_stretches_from_store(store)
        for st in stretches:
            st.is_closed = True
            st.is_process_bearing = True
        extract_stretch_cards(store, stretches, llm_fn=None, offline_structural=True)
        by_sess = {st.session_ids[0]: st for st in stretches}
        matched = by_sess["s_off_1"]
        unmatched = by_sess["s_off_2"]
        self.assertFalse(is_deterministic_fallback_card(matched))
        self.assertIn("SILENT_DROP", matched.operator_tags)
        self.assertNotIn("[事件记录", matched.slot_expectation)
        self.assertNotIn("用户：", matched.slot_expectation)
        self.assertTrue(len(matched.slot_rupture) >= 10 and len(matched.slot_operator) >= 10)
        self.assertTrue(is_deterministic_fallback_card(unmatched))

    def test_offline_structural_sleep_option_defaults_fail_closed(self) -> None:
        """TrueSpanRuntimeOptions defaults offline_structural_sleep=False and parses env opt-in."""
        from mr_mem_aml.truespan.options import TrueSpanRuntimeOptions

        opts_default = TrueSpanRuntimeOptions.from_env(
            {}, encode_fn=lambda ts: np.ones((len(ts), 4), dtype=np.float32)
        )
        self.assertFalse(opts_default.offline_structural_sleep)
        self.assertFalse(opts_default.common_kwargs()["offline_structural_sleep"])

        opts_optin = TrueSpanRuntimeOptions.from_env(
            {"MR_MEM_TRUESPAN_OFFLINE_STRUCTURAL_SLEEP": "1"},
            encode_fn=lambda ts: np.ones((len(ts), 4), dtype=np.float32),
        )
        self.assertTrue(opts_optin.offline_structural_sleep)
        self.assertTrue(opts_optin.common_kwargs()["offline_structural_sleep"])

    def test_p05_lce_temporal_unknown_and_bitemporal_contradiction_pressure(self) -> None:
        """P0.5: LCE F11 Temporal UNKNOWN boundary + real contradiction_pressure in A4R."""
        from mr_mem_aml.truespan.bitemporal_a4r import (
            BitemporalA4RRuntime,
            BitemporalBlock,
        )

        # 1. Temporal UNKNOWN: undated standalone block with no causal edges -> not process-bearing
        store = TrueSpanStore()
        rich_txt = "排查量化行情静默丢包根因并改为独立回执对账机制完成彻底修复"
        spans = [
            _mk_span(1, rich_txt, session_id="s_u1", ts=""),
            _mk_span(2, rich_txt, session_id="s_u2", ts="2026-08-01T10:00:00Z"),
        ]
        c_sbs = [
            _mk_sb("B1", ["M1.1"], rich_txt, session_id="s_u1"),
            _mk_sb("B2", ["M2.1"], rich_txt, session_id="s_u2"),
        ]
        store.ingest_window(spans, c_sbs)
        by_sess = {st.session_ids[0]: st for st in build_stretches_from_store(store)}
        self.assertFalse(by_sess["s_u1"].is_process_bearing)
        self.assertTrue(by_sess["s_u2"].is_process_bearing)

        # 2. BitemporalA4R real contradiction_pressure blocks max_contradiction=0 floor
        rt = BitemporalA4RRuntime(
            encode_matter_fn=lambda ts: np.ones((len(ts), 4), dtype=np.float32) / 2.0
        )
        rt.add_blocks(
            [
                BitemporalBlock(
                    block_id="b1",
                    session_id="s1",
                    domain="work",
                    text="采用方案甲作为默认重试策略",
                    occurred_start="2026-08-01T10:00:00Z",
                    known_at="2026-08-01T10:00:00Z",
                ),
                BitemporalBlock(
                    block_id="b2",
                    session_id="s2",
                    domain="work",
                    text="推翻方案甲并改用退避队列",
                    occurred_start="2026-08-02T10:00:00Z",
                    known_at="2026-08-02T10:00:00Z",
                    explicit_after=("b1",),
                    contradicts=("b1",),
                ),
            ]
        )
        snap = rt.snapshot_at("2026-08-05T00:00:00Z")
        self.assertEqual(len(snap.all_chains), 1)
        self.assertGreaterEqual(snap.all_chains[0].authority.contradiction_pressure, 1)
        self.assertFalse(snap.all_chains[0].authority.meets_floors(max_contradiction=0))

    def test_fallback_no_bridge_fallthrough_and_degenerate_slot_guard(self) -> None:
        """Fallback cards must not fall through into CROSS_SESSION_BRIDGE, and
        placeholder-saturated/markdown-shell slots must be excluded from analogies."""
        from mr_mem_aml.truespan.stretch import (
            _deterministic_fallback_card,
            has_degenerate_structure_card,
            is_degenerate_structure_slot,
        )

        # 1. Degenerate slot guard catches markdown/link shells & placeholder black holes
        self.assertTrue(is_degenerate_structure_slot("目标对象 在目标对象中目标对象"))
        self.assertTrue(is_degenerate_structure_slot("## 定量阈值. 目标组件 [目标组件](定量阈值"))
        self.assertTrue(is_degenerate_structure_slot("```python\nprint(1)"))
        self.assertFalse(is_degenerate_structure_slot("表层代理信号与真实状态背离导致静默漏报"))
        self.assertFalse(is_degenerate_structure_slot("目标组件 默认在 定量阈值 正常输出"))

        # 2. Cross-domain fallback cards must NOT fall through into CROSS_SESSION_BRIDGE,
        #    and placeholder-saturated cards must NOT collide in SURFACE2_ANALOGY
        store = TrueSpanStore()
        spans = [
            _mk_span(
                1, "早餐选择豆浆油条引发碳水焦虑排查记录",
                session_id="s_fb1", ts="2026-08-01T10:00:00Z",
            ),
            _mk_span(
                2, "晚餐米饭热量统计表层估算异常排查记录",
                session_id="s_fb2", ts="2026-08-10T10:00:00Z",
            ),
            _mk_span(
                3, "数据库迁移表结构遗漏核验事件",
                session_id="s_dg1", ts="2026-08-15T10:00:00Z",
            ),
            _mk_span(
                4, "前端样式模板渲染错位排查事件",
                session_id="s_dg2", ts="2026-08-20T10:00:00Z",
            ),
        ]
        c_sbs = [
            _mk_sb("B1", ["M1.1"], "早餐排查异常并复盘记录", session_id="s_fb1", facets=["饮食"]),
            _mk_sb("B2", ["M2.1"], "晚餐热量异常并复盘记录", session_id="s_fb2", facets=["饮食"]),
            _mk_sb("B3", ["M3.1"], "数据库迁移排查异常修复", session_id="s_dg1"),
            _mk_sb("B4", ["M4.1"], "前端样式错位排查修复", session_id="s_dg2"),
        ]
        store.ingest_window(spans, c_sbs)
        stretches = build_stretches_from_store(store)
        for st in stretches:
            st.is_closed = True
            st.is_process_bearing = True
        fb1, fb2, dg1, dg2 = stretches
        for st in (fb1, fb2):
            c_fb = _deterministic_fallback_card(store, st, [])
            st.arc_type, st.operator_tags = c_fb.arc_type, list(c_fb.operator_tags)
            st.slot_expectation = c_fb.slot_expectation
            st.slot_rupture = c_fb.slot_rupture
            st.slot_diagnosis = c_fb.slot_diagnosis
            st.slot_operator = c_fb.slot_operator
        for st in (dg1, dg2):
            st.arc_type = "SILENT_BLINDSPOT"
            st.operator_tags = ["SILENT_DROP"]
            st.slot_expectation = "表层正常"
            st.slot_rupture = "目标对象 在目标对象中目标对象"
            st.slot_diagnosis = "排查"
            st.slot_operator = "## 定量阈值 目标组件 [目标组件](定量阈值"
            self.assertTrue(has_degenerate_structure_card(st))

        # Orthogonal summaries (mc=0.0 < 0.35), identical slot vectors for fb1/fb2 & dg1/dg2
        basis = np.eye(4, dtype=np.float32)
        sum_map = {st.stretch_summary: basis[i] for i, st in enumerate(stretches)}

        def _enc(texts: list[str]) -> np.ndarray:
            return np.stack([sum_map.get(t, basis[0]) for t in texts], axis=0)

        cands, _ = prescreen_stretch_pairs(store, stretches, _enc, corpus_matter_mean=None)
        self.assertEqual(cands, [])

    def test_adaptive_dispersion_scale_preserves_dense_and_unblocks_sparse(self) -> None:
        """_adaptive_disp_scale keeps 1.0 on dense encoders and scales proportionally on sparse."""
        from mr_mem_aml.truespan.stretch import _adaptive_disp_scale

        # Small pool (< 10) always keeps 1.0
        small_mat = np.eye(6, dtype=np.float32)
        self.assertEqual(_adaptive_disp_scale(small_mat, list(range(6))), 1.0)

        # Dense encoder (symmetrized std >= 0.14) keeps 1.0
        rng = np.random.default_rng(7)
        dense_sim = rng.normal(0.0, 0.26, size=(24, 24)).astype(np.float32)
        dense_sim = 0.5 * (dense_sim + dense_sim.T)
        np.fill_diagonal(dense_sim, 1.0)
        self.assertEqual(_adaptive_disp_scale(dense_sim, list(range(24))), 1.0)

        # Sparse n-gram encoder (symmetrized std ~ 0.05) scales proportionally (~0.35)
        sparse_sim = rng.normal(0.0, 0.07, size=(24, 24)).astype(np.float32)
        sparse_sim = 0.5 * (sparse_sim + sparse_sim.T)
        np.fill_diagonal(sparse_sim, 1.0)
        sc = _adaptive_disp_scale(sparse_sim, list(range(24)))
        self.assertGreaterEqual(sc, 0.25)
        self.assertLess(sc, 0.55)

    def test_closeout_bridge_48h_gap_and_anti_hallucination_prompts(self) -> None:
        """Closeout guards: <48h overnight bridges blocked when n>=8; prompts guard fidelity."""
        from mr_mem_aml.truespan.stretch import (
            Stretch,
            build_pairwise_verification_prompt,
            build_stretch_extraction_prompt,
        )

        p_ext = build_stretch_extraction_prompt(
            [
                {
                    "stretch_id": "S1",
                    "needs_summary": False,
                    "member_texts": ["测试"],
                    "forbidden_terms": [],
                }
            ]
        )
        self.assertIn("事实保真", p_ext)
        self.assertIn("尚未闭环", p_ext)

        store = TrueSpanStore()
        dates = [
            "2026-08-01T10:00:00Z",
            "2026-08-02T04:00:00Z",  # 18h after #0 (overnight -> blocked!)
            "2026-08-05T10:00:00Z",  # 96h after #0 (4 days -> allowed!)
            "2026-08-10T10:00:00Z",
            "2026-08-15T10:00:00Z",
            "2026-08-20T10:00:00Z",
            "2026-08-25T10:00:00Z",
            "2026-08-30T10:00:00Z",
        ]
        spans = [
            _mk_span(i + 1, f"事件{i}", session_id=f"sg_{i}", ts=d)
            for i, d in enumerate(dates)
        ]
        c_sbs = [
            _mk_sb(f"B{i + 1}", [f"M{i + 1}.1"], f"系统事件{i}", session_id=f"sg_{i}")
            for i in range(8)
        ]
        store.ingest_window(spans, c_sbs)

        stretches: list[Stretch] = []
        vmap: dict[str, np.ndarray] = {}
        # S1, S2, S3 share same domain (mc ~ 0.72, below 0.94 verbatim-recap cap); S4..S8 orthogonal
        dom_vecs = [
            np.array([0.85, 0.5268, 0, 0, 0, 0, 0, 0], dtype=np.float32),
            np.array([0.85, 0, 0.5268, 0, 0, 0, 0, 0], dtype=np.float32),
            np.array([0.85, 0, 0, 0.5268, 0, 0, 0, 0], dtype=np.float32),
        ]
        for i, blk in enumerate(store.blocks):
            st = Stretch(
                stretch_id=f"S{i + 1}",
                stretch_sha256=f"sha_gap_{i}",
                head_sb_id=blk.global_id,
                tail_sb_id=blk.global_id,
                member_sb_ids=[blk.global_id],
                session_ids=[blk.session_id],
                occurred_start=blk.timestamp,
                occurred_end=blk.timestamp,
                known_at=blk.timestamp,
                is_closed=True,
                is_process_bearing=True,
                stretch_summary=f"GAP_SUM_{i}",
                arc_type="SILENT_BLINDSPOT",
                operator_tags=["STATE_STALENESS"],
                slot_expectation=f"E_{i}",
                slot_rupture=f"R_{i}",
                slot_diagnosis=f"D_{i}",
                slot_operator=f"O_{i}",
            )
            stretches.append(st)
            if i < 3:
                vec = dom_vecs[i]
            else:
                vec = np.zeros(8, dtype=np.float32)
                vec[i] = 1.0
            vmap[st.stretch_summary] = vec
            for prefix in ("E_", "R_", "D_", "O_"):
                vmap[f"{prefix}{i}"] = vec

        cands, _ = prescreen_stretch_pairs(
            store,
            stretches,
            lambda ts: np.stack([vmap[t] for t in ts], axis=0),
            corpus_matter_mean=None,
        )
        bridge_pairs = {
            (c["stretch_a"].stretch_id, c["stretch_b"].stretch_id)
            for c in cands
            if c["link_kind"] == "CROSS_SESSION_BRIDGE"
        }
        self.assertNotIn(("S1", "S2"), bridge_pairs)  # 18h overnight blocked
        self.assertIn(("S1", "S3"), bridge_pairs)  # 96h multi-day allowed
        p_ver = build_pairwise_verification_prompt(cands[:1])
        self.assertIn("隔日顺延", p_ver)


if __name__ == "__main__":
    unittest.main()
