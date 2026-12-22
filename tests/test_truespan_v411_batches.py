"""Batch-by-Batch Verification Suite for TrueSpan v4.1.1 Parallel Tracks (Batch 1: Compiler/Segmenter, Batch 2: Runtime/Readout, Batch 3: SQLite WAL & Migration)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np


def _deterministic_vec_encoder(dim: int = 32):
    vocab = [
        "gateway",
        "port",
        "8080",
        "9090",
        "cert",
        "tls",
        "quant",
        "backtest",
        "sqlite",
        "wal",
        "lock",
        "essay",
        "抽象",
        "现实",
        "网关",
        "证书",
        "超时",
        "回测",
        "账单",
        "冲突",
        "目录",
        "密钥",
    ]

    def _enc(texts: list[str]) -> np.ndarray:
        mat = np.zeros((len(texts), dim), dtype=np.float32)
        for i, t in enumerate(texts):
            tl = (t or "").lower()
            for j, w in enumerate(vocab[: dim - 4]):
                if w in tl:
                    mat[i, j] = 1.0
            h = sum(ord(ch) * ((idx % 7) + 1) for idx, ch in enumerate(tl))
            mat[i, -3] = ((h % 97) + 1) / 100.0
            mat[i, -2] = (((h // 7) % 89) + 1) / 100.0
            mat[i, -1] = 0.15
            nrm = float(np.linalg.norm(mat[i]))
            if nrm > 1e-8:
                mat[i] /= nrm
        return mat

    return _enc


class Batch1CompilerAndSegmenterTests(unittest.TestCase):
    """Gate 1: Track A (`segmenter.py` + `contract.py`) verification."""

    def test_batch1_01_kv_prefix_cache_100pct_byte_identical_across_calls(self) -> None:
        from mr_mem_aml.truespan.contract import (
            STATIC_SYSTEM_PREFIX_END,
            build_window_prompt,
            split_static_dynamic_prompt,
        )
        from mr_mem_aml.truespan.segmenter import presegment_messages

        sp_a = presegment_messages(
            [
                {
                    "session_id": "S1",
                    "role": "user",
                    "timestamp": "2026-09-01T10:00:00Z",
                    "content": "排查网关健康探针超时原因",
                }
            ]
        )
        sp_b = presegment_messages(
            [
                {
                    "session_id": "S2",
                    "role": "user",
                    "timestamp": "2026-11-20T22:15:00Z",
                    "content": "更新回测滑点参数并重跑实验",
                }
            ]
        )

        for prof in ("companion", "work"):
            for mode in ("batch", "dynamic"):
                p1 = build_window_prompt(
                    sp_a,
                    compile_profile=prof,
                    mode=mode,
                    existing_facets=[],
                    open_frontier=[],
                    active_steps=[],
                    reference_timestamp="2026-09-01T10:00:00Z",
                )
                p2 = build_window_prompt(
                    sp_b,
                    compile_profile=prof,
                    mode=mode,
                    existing_facets=["定时任务故障", "网关健康探针", "量化数据管线"],
                    open_frontier=["N1 [S2 | 2026-11-20]: 正在调整回测滑点"],
                    pending_frontier_spans=sp_a,
                    active_steps=["N0 [S1]: 早期网关配置"],
                    reference_timestamp="2026-11-20T22:15:00Z",
                )
                self.assertIn(STATIC_SYSTEM_PREFIX_END, p1)
                self.assertIn(STATIC_SYSTEM_PREFIX_END, p2)
                static1, dyn1 = split_static_dynamic_prompt(p1)
                static2, dyn2 = split_static_dynamic_prompt(p2)
                self.assertEqual(
                    static1, static2, f"KV static prefix drifted for profile={prof}, mode={mode}"
                )
                self.assertNotEqual(dyn1, dyn2)
                self.assertIn("EXISTING_CANONICAL_FACETS", dyn2)

        # Atomic batch prompt must also keep 100% frozen static prefix
        ap1 = build_window_prompt(
            sp_a, compile_profile="work", atomic_truespan=True, existing_facets=[]
        )
        ap2 = build_window_prompt(
            sp_b,
            compile_profile="work",
            atomic_truespan=True,
            existing_facets=["量化数据管线"],
            reference_timestamp="2026-12-01",
        )
        self.assertEqual(split_static_dynamic_prompt(ap1)[0], split_static_dynamic_prompt(ap2)[0])

    def test_batch1_02_source_kind_pasted_external_tool_log_and_mutation_shield(self) -> None:
        from mr_mem_aml.truespan.contract import CompiledSB, parse_and_lock_window
        from mr_mem_aml.truespan.segmenter import Span, presegment_messages

        # Backward compatibility with cached JSON dicts lacking new fields
        legacy_sp = Span(
            **{
                "span_id": "M1.1",
                "msg_id": "M1",
                "msg_idx": 1,
                "part_idx": 1,
                "session_id": "S1",
                "role": "user",
                "speaker": "User",
                "timestamp": "2026-09-01",
                "kind": "prose",
                "full_text": "历史缓存切片反序列化测试",
            }
        )
        self.assertEqual(legacy_sp.source_kind, "user_authored")
        legacy_sb = CompiledSB(
            **{
                "id": "B1",
                "session_id": "S1",
                "spans": ["M1.1"],
                "text": "历史缓存记忆块反序列化兼容测试",
            }
        )
        self.assertIsNone(legacy_sb.occurred_at_hint)
        self.assertEqual(legacy_sb.contradicts, [])

        msgs = [
            {
                "session_id": "S1",
                "role": "user",
                "timestamp": "2026-10-01T09:00:00Z",
                "content": (
                    "> 第三方公告称默认超时已经统一改成 90 秒\n"
                    "> 建议所有客户端立即废弃旧连接池\n"
                    "> 并切换到无状态短连接模式\n\n"
                    "我先把这段外部帖子记下来备查，我们线上先保持原样不动。"
                ),
            },
            {
                "session_id": "S1",
                "role": "user",
                "timestamp": "2026-10-01T09:02:00Z",
                "content": (
                    "Traceback (most recent call last):\n"
                    '  File "/srv/app/worker.py", line 84, in run\n'
                    '  File "/srv/app/db.py", line 41, in connect\n'
                    "RuntimeError: pool exhausted"
                ),
            },
        ]
        spans = presegment_messages(msgs)
        kinds = [sp.source_kind for sp in spans]
        self.assertIn("pasted_external", kinds)
        self.assertIn("user_authored", kinds)
        self.assertIn("tool_log", kinds)

        pasted_sid = next(sp.span_id for sp in spans if sp.source_kind == "pasted_external")
        authored_sid = next(sp.span_id for sp in spans if sp.source_kind == "user_authored")
        log_sid = next(sp.span_id for sp in spans if sp.source_kind == "tool_log")

        # 1) Skipping pasted_external & tool_log must NOT fail companion >=88% user coverage when user_authored is bound
        # 2) If a block binds ONLY pasted_external and tries `updates: ["N1"]`, validator must downgrade `updates -> after`!
        raw_out = (
            "ANALYSIS:\n"
            f"{pasted_sid} -> B1 | external quote reference\n"
            f"{authored_sid} -> B2 | user decision to keep current pool\n"
            f"{log_sid} -> SKIP | raw stack dump\n\n"
            "JSON:\n"
            "["
            '{"id": "B1", "text": "摘录外部帖子关于废弃旧连接池改无状态短连接的建议", "standing": false, "facets": [], "after": [], "updates": ["N1"], "forgets": []},'
            '{"id": "B2", "text": "用户决定线上连接池暂不改动仅保留外部建议备查", "standing": false, "facets": [], "after": ["B1"], "updates": [], "forgets": []}'
            "]\n"
        )
        c_sbs, _ = parse_and_lock_window(
            raw_out,
            spans,
            prior_step_ids={"N1"},
            compile_profile="companion",
        )
        self.assertEqual(
            c_sbs[0].updates,
            [],
            "External pasted quote alone must NOT overwrite user state via updates",
        )
        self.assertIn("N1", c_sbs[0].after)

    def test_batch1_03_pr19_longform_essay_segmentation_and_thesis_chain(self) -> None:
        from mr_mem_aml.truespan.contract import parse_and_lock_window
        from mr_mem_aml.truespan.segmenter import chunk_exchange_windows, presegment_messages

        sec1 = "# 一、问题的提出：抽象层为何脱离物理约束\n\n" + (
            "在复杂系统演进中，符号抽象往往比底层经验反馈跑得更快，导致架构假设与真实负载脱节。"
            * 24
        )
        sec2 = "\n\n## 二、中层机制：双时间轴与可证伪锚点\n\n" + (
            "只有将每次认知修正锚定在可回溯的原始观测切片上，才能区分真正的范式演进与事后诸葛亮式的叙事涂抹。"
            * 22
        )
        sec3 = "\n\n## 三、工程落点：单层指针与零冗余图结构\n\n" + (
            "当底层原文已经完整承载数值与细节时，索引层的职责是维持高辨识度路由与有向因果拓扑，而非重复抄写全文。"
            * 22
        )
        essay_text = sec1 + sec2 + sec3
        self.assertGreaterEqual(len(essay_text), 2500)

        spans = presegment_messages(
            [{"session_id": "S_ESSAY", "role": "user", "content": essay_text}]
        )
        self.assertTrue(all(sp.source_kind == "longform_essay" for sp in spans))
        self.assertGreaterEqual(len(spans), 3)

        wins = chunk_exchange_windows(spans, max_window_chars=1800)
        self.assertGreaterEqual(len(wins), 2)

        w0 = wins[0]
        sids_0 = ", ".join(sp.span_id for sp in w0[:2])
        sids_1 = ", ".join(sp.span_id for sp in w0[2:]) if len(w0) > 2 else w0[-1].span_id
        if len(w0) > 2:
            raw_essay = (
                "ANALYSIS:\n"
                f"{sids_0} -> B1 | 章节一核心论点提出\n"
                f"{sids_1} -> B2 | 论点展开递进\n\n"
                "JSON:\n"
                "["
                '{"id": "B1", "text": "提出复杂系统符号抽象超前于底层物理反馈导致架构失真的核心命题", "standing": false, "facets": [], "after": [], "updates": [], "forgets": []},'
                '{"id": "B2", "text": "展开论述符号抽象脱离经验负载后的具体结构表现", "standing": false, "facets": [], "after": ["B1"], "updates": [], "forgets": []}'
                "]\n"
            )
        else:
            raw_essay = (
                "ANALYSIS:\n"
                f"{', '.join(sp.span_id for sp in w0)} -> B1 | 章节一核心论点提出\n\n"
                "JSON:\n"
                '[{"id": "B1", "text": "提出复杂系统符号抽象超前于底层物理反馈导致架构失真的核心命题", "standing": false, "facets": [], "after": [], "updates": [], "forgets": []}]\n'
            )
        c_sbs, _ = parse_and_lock_window(
            raw_essay, w0, compile_profile="work", atomic_truespan=True
        )
        self.assertGreaterEqual(len(c_sbs), 1)

    def test_batch1_04_bitemporal_occurred_at_hint_and_contradicts_validation(self) -> None:
        from mr_mem_aml.truespan.contract import ContractViolation, parse_and_lock_window
        from mr_mem_aml.truespan.segmenter import presegment_messages

        spans = presegment_messages(
            [
                {
                    "session_id": "S1",
                    "role": "user",
                    "timestamp": "2026-10-15T10:00:00Z",
                    "content": "补记一下之前八月中旬那次网关断流其实是上游证书链过期，但这和陈涛监控日志说连接池耗尽互相矛盾，两边还没定论。",
                },
                {
                    "session_id": "S1",
                    "role": "assistant",
                    "timestamp": "2026-10-15T10:00:20Z",
                    "content": "已记录该回溯时间线索及与陈涛监控日志之间的未决归因冲突。",
                },
            ]
        )
        sids = ", ".join(sp.span_id for sp in spans)
        valid_raw = (
            "ANALYSIS:\n"
            f"{sids} -> B1 | retroactive certificate finding conflicting with N2\n\n"
            "JSON:\n"
            '[{"id": "B1", "text": "回溯补记网关断流归因于上游证书链过期，与陈涛监控日志连接池耗尽结论存在未决冲突", '
            '"standing": false, "facets": ["网关健康探针"], "after": [], "updates": [], "forgets": [], '
            '"contradicts": ["N2"], "occurred_at_hint": "2026-08-15"}]\n'
        )
        c_sbs, _ = parse_and_lock_window(
            valid_raw, spans, prior_step_ids={"N2"}, compile_profile="work"
        )
        self.assertEqual(c_sbs[0].occurred_at_hint, "2026-08-15")
        self.assertEqual(c_sbs[0].contradicts, ["N2"])

        # Bad occurred_at_hint format must fail validation
        bad_date_raw = valid_raw.replace('"2026-08-15"', '"八月十五日"')
        with self.assertRaises(ContractViolation):
            parse_and_lock_window(
                bad_date_raw, spans, prior_step_ids={"N2"}, compile_profile="work"
            )

        # Simultaneous updates + contradicts on same target N2 must fail validation
        bad_dual_raw = valid_raw.replace('"updates": []', '"updates": ["N2"]')
        with self.assertRaises(ContractViolation):
            parse_and_lock_window(
                bad_dual_raw, spans, prior_step_ids={"N2"}, compile_profile="work"
            )

        # Extending a rolled-over prior ID outside open_frontier_ids must fail validation
        rolled_raw = (
            "ANALYSIS:\n"
            f"{sids} -> N2 | illegal extend on rolled over block\n\n"
            "JSON:\n"
            '[{"id": "N2", "text": "试图在已封口的前沿块上继续原地扩展", "standing": false, "facets": [], "after": [], "updates": [], "forgets": []}]\n'
        )
        with self.assertRaises(ContractViolation):
            parse_and_lock_window(
                rolled_raw,
                spans,
                prior_step_ids={"N2"},
                open_frontier_ids=set(),
                compile_profile="work",
            )


if __name__ == "__main__":
    unittest.main()


class Batch2RuntimeAndReadoutTests(unittest.TestCase):
    """Gate 2: Track B (`engine.py` + `runtime_modes.py`) verification."""

    def test_batch2_01_open_frontier_rollover_and_cumulative_16_span_fork(self) -> None:
        from mr_mem_aml.truespan.contract import CompiledSB
        from mr_mem_aml.truespan.engine import TrueSpanStore
        from mr_mem_aml.truespan.runtime_modes import DynamicSessionRuntime
        from mr_mem_aml.truespan.segmenter import Span

        enc = _deterministic_vec_encoder(32)
        rt = DynamicSessionRuntime(
            enc,
            domain="rd",
            compile_profile="work",
            max_open_frontier_spans=12,
            max_spans_per_sb=16,
        )
        # Micro-Window 1A (6 spans -> B1/N1, still < 12 spans so N1 stays in OPEN_FRONTIER)
        msgs_w1a = [
            {
                "session_id": "S_LONG",
                "role": "user" if i % 2 == 1 else "assistant",
                "timestamp": f"2026-09-01T10:{i:02d}:00Z",
                "content": f"步骤 {i} 排查 lines.sqlite WAL 写锁队列重构与事务吞吐验证项 item_{i}",
            }
            for i in range(1, 7)
        ]
        prep1a = rt.prepare_micro_window(msgs_w1a)
        sids_1a = [sp.span_id for sp in prep1a["spans"]]
        rt.commit_micro_window(
            prep1a,
            f"ANALYSIS:\n{', '.join(sids_1a)} -> B1 | first 6 spans\n\nJSON:\n"
            '[{"id": "B1", "text": "启动 lines.sqlite WAL 写锁队列重构与前半程吞吐验证", "standing": false, "facets": [], "after": [], "updates": [], "forgets": []}]\n',
        )
        # Micro-Window 1B: N1 (< 12 spans) is in OPEN_FRONTIER; extend N1 in-place to >= 12 spans!
        msgs_w1b = [
            {
                "session_id": "S_LONG",
                "role": "user" if i % 2 == 1 else "assistant",
                "timestamp": f"2026-09-01T10:{i:02d}:00Z",
                "content": f"步骤 {i} 继续验证 lines.sqlite WAL 单写者队列并发压测项 item_{i}",
            }
            for i in range(7, 13)
        ]
        prep1b = rt.prepare_micro_window(msgs_w1b)
        self.assertIn(
            "N1", prep1b["frontier_ids"], "N1 (<12 spans) must remain open for in-place extend"
        )
        sids_1b = [sp.span_id for sp in prep1b["spans"]]
        rt.commit_micro_window(
            prep1b,
            f"ANALYSIS:\n{', '.join(sids_1b)} -> N1 | extend N1 to 12 spans\n\nJSON:\n"
            '[{"id": "N1", "text": "完成 lines.sqlite WAL 写锁队列第一阶段十二步吞吐排查", "standing": false, "facets": [], "after": [], "updates": [], "forgets": []}]\n',
        )
        self.assertGreaterEqual(len(rt.store.block_by_id["N1"].spans), 12)

        # Window 2: N1 has >= 12 spans, so it MUST roll over out of OPEN_FRONTIER into RETRIEVED_HISTORY_CANDIDATES!
        prep2 = rt.prepare_micro_window(
            [
                {
                    "session_id": "S_LONG",
                    "role": "user",
                    "timestamp": "2026-09-01T10:30:00Z",
                    "content": "继续推进下一阶段跨进程崩溃恢复压测",
                },
                {
                    "session_id": "S_LONG",
                    "role": "assistant",
                    "timestamp": "2026-09-01T10:30:20Z",
                    "content": "已完成跨进程崩溃恢复压测，确认 window_sha256 幂等重放零丢包。",
                },
            ]
        )
        self.assertNotIn(
            "N1", prep2["frontier_ids"], "N1 (>=12 spans) must be sealed from OPEN_FRONTIER"
        )
        self.assertIn("N1", prep2["rolled_over_ids"])
        self.assertIn("N1", prep2["woken_ids"])
        self.assertIn("ROLLED_OVER_FRONTIER", prep2["prompt"])

        sids2 = ", ".join(sp.span_id for sp in prep2["spans"])
        raw2 = (
            "ANALYSIS:\n"
            f"{sids2} -> B1 | stage 2 continuation after rolled over N1\n\n"
            "JSON:\n"
            '[{"id": "B1", "text": "推进跨进程崩溃恢复压测并确认幂等重放零丢包", "standing": false, "facets": [], "after": ["N1"], "updates": [], "forgets": []}]\n'
        )
        rt.commit_micro_window(prep2, raw2)
        self.assertIn("N1", rt.store.block_by_id["N2"].after)
        self.assertIn("N2", rt.store.block_by_id["N1"].continued_by)

        # Direct store-level cumulative > 16 guard test on `op="extend"`
        st = TrueSpanStore()
        sp_10 = [
            Span(f"M{i}.1", f"M{i}", i, 1, "S1", "user", "U", "2026-09-01", "prose", f"seg {i}")
            for i in range(1, 11)
        ]
        st.ingest_window(
            sp_10,
            [CompiledSB("B1", "S1", [s.span_id for s in sp_10], "第一阶段十切片汇总记录")],
            max_cumulative_spans=16,
        )
        sp_8 = [
            Span(f"M{i}.1", f"M{i}", i, 1, "S1", "user", "U", "2026-09-01", "prose", f"seg {i}")
            for i in range(11, 19)
        ]
        touched = st.ingest_window(
            sp_8,
            [
                CompiledSB(
                    "N1", "S1", [s.span_id for s in sp_8], "超十六片自动分叉续接记录", op="extend"
                )
            ],
            max_cumulative_spans=16,
        )
        self.assertEqual(touched, ["N2"])
        self.assertEqual(len(st.block_by_id["N1"].spans), 10)
        self.assertEqual(len(st.block_by_id["N2"].spans), 8)
        self.assertIn("N1", st.block_by_id["N2"].after)

    def test_batch2_02_contradicts_dual_alive_symmetric_readout_vs_updates(self) -> None:
        from mr_mem_aml.truespan.contract import CompiledSB
        from mr_mem_aml.truespan.engine import TrueSpanReadout, TrueSpanStore
        from mr_mem_aml.truespan.segmenter import Span

        enc = _deterministic_vec_encoder(32)
        store = TrueSpanStore()
        spans = [
            Span(
                "M1.1",
                "M1",
                1,
                1,
                "S1",
                "user",
                "User",
                "2026-09-05T10:00:00Z",
                "prose",
                "运维组日志报告称网关闪断根因是下游连接池耗尽（pool_max=32 满载）。",
            ),
            Span(
                "M2.1",
                "M2",
                2,
                1,
                "S2",
                "user",
                "User",
                "2026-09-08T14:00:00Z",
                "prose",
                "抓包审计却显示同一时刻连接池仅用 7 个槽位，实际报错是上游 TLS 证书链过期，与运维组结论直接冲突。",
            ),
            Span(
                "M3.1",
                "M3",
                3,
                1,
                "S3",
                "user",
                "User",
                "2026-09-09T09:00:00Z",
                "prose",
                "记录周末采购咖啡豆与手冲滤纸清单。",
            ),
        ]
        sbs = [
            CompiledSB("B1", "S1", ["M1.1"], "运维组日志将网关闪断归因于下游连接池满载耗尽"),
            CompiledSB(
                "B2",
                "S2",
                ["M2.1"],
                "抓包审计指明网关闪断系上游 TLS 证书链过期且连接池未满，与早期日志归因冲突",
                contradicts=["B1"],
            ),
            CompiledSB("B3", "S3", ["M3.1"], "记录周末采购咖啡豆与手冲滤纸日常清单"),
        ]
        store.ingest_window(spans, sbs, compile_profile="work")
        self.assertEqual(
            store.block_by_id["N1"].updated_by, [], "contradicts must NOT fold N1 into updated_by"
        )
        self.assertEqual(store.block_by_id["N1"].contradicted_by, ["N2"])
        self.assertEqual(store.block_by_id["N2"].contradicts, ["N1"])

        ro = TrueSpanReadout(store, enc, compile_profile="work")
        # Query targeting ONLY N1's vocabulary ("pool_max=32 连接池满载耗尽") must symmetrically pull N2 and its span M2.1!
        res = ro.retrieve_pure_mechanism("pool_max=32 下游连接池满载耗尽", z_sig=0.8)
        hit_sbs = {store.blocks[i].global_id for i in res["sb_indices"]}
        hit_spans = {store.spans[i].span_id for i in res["span_indices"]}
        self.assertIn("N1", hit_sbs)
        self.assertIn("N2", hit_sbs)
        self.assertIn("M1.1", hit_spans)
        self.assertIn("M2.1", hit_spans)
        self.assertIn(("N1", "N2"), res["conflict_pairs"])

        bud = ro.format_readout_at_budget("pool_max=32 下游连接池满载耗尽", char_budget=2400)
        self.assertIn("CONFLICT_WITH: N2", bud["text"])
        self.assertIn("CONFLICT_WITH: N1", bud["text"])

    def test_batch2_03_bitemporal_occurred_at_hint_in_consolidate_sleep(self) -> None:
        from mr_mem_aml.truespan.runtime_modes import DynamicSessionRuntime

        enc = _deterministic_vec_encoder(32)
        rt = DynamicSessionRuntime(enc, domain="rd", compile_profile="work")

        p1 = rt.prepare_micro_window(
            [
                {
                    "session_id": "S1",
                    "role": "user",
                    "timestamp": "2026-09-10T10:00:00Z",
                    "content": "排查网关 TLS 证书告警",
                },
                {
                    "session_id": "S1",
                    "role": "assistant",
                    "timestamp": "2026-09-10T10:00:15Z",
                    "content": "定位到边缘网关证书自动续签脚本未挂载成功。",
                },
            ]
        )
        s1 = ", ".join(sp.span_id for sp in p1["spans"])
        rt.commit_micro_window(
            p1,
            f"ANALYSIS:\n{s1} -> B1 | cert script\n\nJSON:\n"
            '[{"id": "B1", "text": "定位边缘网关 TLS 证书自动续签脚本未挂载问题", "standing": false, "facets": [], "after": [], "updates": [], "forgets": []}]\n',
        )

        p2 = rt.prepare_micro_window(
            [
                {
                    "session_id": "S2",
                    "role": "user",
                    "timestamp": "2026-11-20T18:00:00Z",
                    "content": "复盘八月十五号那次最早的网关断流，其实就是证书续签目录权限变更埋下的根因。",
                },
                {
                    "session_id": "S2",
                    "role": "assistant",
                    "timestamp": "2026-11-20T18:00:20Z",
                    "content": "已按回溯发生日期归档该早期网关证书权限变更事件。",
                },
            ]
        )
        s2 = ", ".join(sp.span_id for sp in p2["spans"])
        rt.commit_micro_window(
            p2,
            f"ANALYSIS:\n{s2} -> B1 | retroactive aug 15 root cause\n\nJSON:\n"
            '[{"id": "B1", "text": "回溯确认早期网关断流源自证书续签目录权限变更", "standing": false, "facets": [], "after": [], "updates": [], "forgets": [], "occurred_at_hint": "2026-08-15"}]\n',
        )
        rep = rt.consolidate_sleep()
        self.assertEqual(rep["off_diagonal_bitemporal_blocks"], 1)

    def test_batch2_04_sync_incremental_o_delta_parity_and_tombstone_rebuild(self) -> None:
        from mr_mem_aml.truespan.engine import TrueSpanReadout
        from mr_mem_aml.truespan.runtime_modes import DynamicSessionRuntime

        base_enc = _deterministic_vec_encoder(32)
        enc_calls: list[int] = []

        def counted_enc(texts: list[str]) -> np.ndarray:
            enc_calls.append(len(texts))
            return base_enc(texts)

        rt = DynamicSessionRuntime(counted_enc, domain="rd", compile_profile="work")
        # Commit Window 1 (2 spans, 1 SB)
        p1 = rt.prepare_micro_window(
            [
                {
                    "session_id": "S1",
                    "role": "user",
                    "timestamp": "2026-09-01T09:00:00Z",
                    "content": "初始化 quant 回测引擎滑点配置",
                },
                {
                    "session_id": "S1",
                    "role": "assistant",
                    "timestamp": "2026-09-01T09:00:10Z",
                    "content": "已设置默认双边滑点 2 bps 并写入回测配置表。",
                },
            ]
        )
        rt.commit_micro_window(
            p1,
            f"ANALYSIS:\n{p1['spans'][0].span_id}, {p1['spans'][1].span_id} -> B1 | init\n\nJSON:\n"
            '[{"id": "B1", "text": "初始化 quant 回测引擎双边滑点配置表", "standing": false, "facets": ["量化数据管线"], "after": [], "updates": [], "forgets": []}]\n',
        )
        rt.readout()
        self.assertEqual(rt._last_sync_telemetry["mode"], "initial_build")

        enc_calls.clear()
        # Commit Window 2 (2 new spans, 1 new SB -> untouched Window 1 spans & N1 must NOT be re-encoded!)
        p2 = rt.prepare_micro_window(
            [
                {
                    "session_id": "S2",
                    "role": "user",
                    "timestamp": "2026-09-02T09:00:00Z",
                    "content": "检查 sqlite WAL 检查点刷盘延迟",
                },
                {
                    "session_id": "S2",
                    "role": "assistant",
                    "timestamp": "2026-09-02T09:00:10Z",
                    "content": "实测 wal_checkpoint 耗时稳定在 14ms。",
                },
            ]
        )
        # `prepare_micro_window` probed queries; clear counter right before commit -> incremental sync
        enc_calls.clear()
        rt.commit_micro_window(
            p2,
            f"ANALYSIS:\n{p2['spans'][0].span_id}, {p2['spans'][1].span_id} -> B1 | wal check\n\nJSON:\n"
            '[{"id": "B1", "text": "核查 sqlite WAL 检查点刷盘延迟达标", "standing": false, "facets": [], "after": [], "updates": [], "forgets": []}]\n',
        )
        ro_inc = rt.readout()
        self.assertEqual(rt._last_sync_telemetry["mode"], "incremental")
        self.assertEqual(rt._last_sync_telemetry["encoded_spans"], len(p2["spans"]))
        self.assertEqual(rt._last_sync_telemetry["encoded_sbs"], 1)

        # Verify exact numerical parity against a fresh full rebuild
        ro_fresh = TrueSpanReadout(rt.store, base_enc, domain="rd", compile_profile="work")
        self.assertTrue(np.allclose(ro_inc.v_spans_iso, ro_fresh.v_spans_iso, atol=1e-5))
        self.assertTrue(np.allclose(ro_inc.v_sbs_iso, ro_fresh.v_sbs_iso, atol=1e-5))
        self.assertTrue(
            np.allclose(
                ro_inc.bm_spans.score("sqlite WAL 14ms"),
                ro_fresh.bm_spans.score("sqlite WAL 14ms"),
                atol=1e-5,
            )
        )
        self.assertTrue(
            np.allclose(
                ro_inc.sat_bm_sbs.raw_score("quant 回测滑点"),
                ro_fresh.sat_bm_sbs.raw_score("quant 回测滑点"),
                atol=1e-5,
            )
        )

        # Window 3: forgets N2 -> must trigger safe full_rebuild and seal N2 spans
        p3 = rt.prepare_micro_window(
            [
                {
                    "session_id": "S2",
                    "role": "user",
                    "timestamp": "2026-09-03T09:00:00Z",
                    "content": "把昨天那条 sqlite WAL 检查点延迟记录彻底删掉遗忘。",
                }
            ]
        )
        rt.commit_micro_window(
            p3,
            f"ANALYSIS:\n{p3['spans'][0].span_id} -> B1 | forget N2\n\nJSON:\n"
            '[{"id": "B1", "text": "按指令彻底遗忘 WAL 检查点延迟记录", "standing": false, "facets": [], "after": [], "updates": [], "forgets": ["N2"]}]\n',
        )
        rt.readout()
        self.assertEqual(rt._last_sync_telemetry["mode"], "full_rebuild")
        q_sealed = rt.query_pure_mechanism("wal_checkpoint 14ms")
        leaked = {rt.store.spans[i].span_id for i in q_sealed["span_indices"]} & {
            sp.span_id for sp in p2["spans"]
        }
        self.assertEqual(leaked, set())

    def test_batch2_05_fast_library_builder_end_to_end_coldstart_pipeline(self) -> None:
        from mr_mem_aml.truespan.runtime_modes import FastLibraryBuilder

        enc = _deterministic_vec_encoder(32)
        msgs = [
            {
                "session_id": "SA",
                "role": "user",
                "timestamp": "2026-08-01T10:00:00Z",
                "content": "设置 gateway 端口超时阈值为 30s 并上线观察",
            },
            {
                "session_id": "SA",
                "role": "assistant",
                "timestamp": "2026-08-01T10:00:20Z",
                "content": "已完成 gateway timeout=30s 配置发布。",
            },
            {
                "session_id": "SB",
                "role": "user",
                "timestamp": "2026-08-05T11:00:00Z",
                "content": "把 gateway 端口超时阈值从 30s 改成 15s 快速熔断",
            },
            {
                "session_id": "SB",
                "role": "assistant",
                "timestamp": "2026-08-05T11:00:20Z",
                "content": "已更新 gateway timeout=15s 并验证快速熔断生效。",
            },
        ]

        def mock_plan_llm(_prompt: str) -> str:
            return json.dumps(
                {
                    "canonical_facets": ["网关健康探针"],
                    "facet_aliases": {"网关探针": "网关健康探针"},
                    "session_profiles": {"SA": "work", "SB": "work"},
                    "topic_switch_sessions": [],
                },
                ensure_ascii=False,
            )

        call_idx = {"n": 0}

        def mock_compile_llm(prompt: str) -> str:
            call_idx["n"] += 1
            m_ids = []
            in_win = False
            for ln in prompt.splitlines():
                if ln.startswith("## WINDOW_SPANS"):
                    in_win = True
                    continue
                if in_win and ln.startswith("[M"):
                    m_ids.append(ln.split("|")[0].lstrip("[").strip())
            # Inject a forbidden decimal on first attempt of shard 1 to exercise automatic repair loop!
            if (
                call_idx["n"] == 1
                and "failed deterministic TrueSpan contract validation" not in prompt
            ):
                return (
                    f"ANALYSIS:\n{', '.join(m_ids)} -> B1 | bad decimal test\n\n"
                    'JSON:\n[{"id": "B1", "text": "配置 gateway 端口超时阈值指标 30.5 观察运行", "standing": false, "facets": ["网关探针"], "after": [], "updates": [], "forgets": []}]\n'
                )
            txt = (
                "上线 gateway 端口初始超时阈值配置并观察"
                if "SA" in prompt.split("## WINDOW_SPANS")[1]
                else "收紧 gateway 端口超时阈值实现快速熔断"
            )
            return (
                f"ANALYSIS:\n{', '.join(m_ids)} -> B1 | atomic step\n\n"
                f'JSON:\n[{{"id": "B1", "text": "{txt}", "standing": false, "facets": ["网关探针"], "after": [], "updates": [], "forgets": []}}]\n'
            )

        def mock_gate2_llm(_prompt: str) -> str:
            return '[{"later_id": "N2", "earlier_id": "N1", "edge": "updates"}]'

        res = FastLibraryBuilder.run_coldstart_pipeline(
            msgs,
            compile_llm_fn=mock_compile_llm,
            encode_fn=enc,
            plan_llm_fn=mock_plan_llm,
            gate2_llm_fn=mock_gate2_llm,
            isolate_sessions=True,
        )
        store = res["store"]
        self.assertEqual(res["shard_count"], 2)
        self.assertEqual(len(store.blocks), 2)
        self.assertEqual(store.block_by_id["N1"].facets, ["网关健康探针"])
        self.assertIn("N1", store.block_by_id["N2"].updates)
        self.assertIn("N2", store.block_by_id["N1"].updated_by)


class Batch3SQLiteWALAndMigrationTests(unittest.TestCase):
    """Gate 3: Track C (`truespan_engine/storage_sqlite.py`) WAL persistence, crash idempotency & Gen-1 migration verification."""

    def test_batch3_01_sqlite_wal_crash_idempotent_commit_and_lossless_roundtrip(self) -> None:
        from mr_mem_aml.truespan.contract import CompiledSB
        from mr_mem_aml.truespan.engine import TrueSpanStore
        from mr_mem_aml.truespan.segmenter import Span
        from mr_mem_aml.truespan.storage_sqlite import SQLiteTrueSpanRepository

        enc = _deterministic_vec_encoder(32)
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = Path(tmpdir) / "truespan_v41.sqlite"
            repo = SQLiteTrueSpanRepository(db_file)

            # Verify WAL journal mode is active
            conn = repo._connect()
            j_mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
            conn.close()
            self.assertEqual(str(j_mode).lower(), "wal")

            store = TrueSpanStore()
            w1_spans = [
                Span(
                    "M1.1",
                    "M1",
                    1,
                    1,
                    "S1",
                    "user",
                    "User",
                    "2026-09-01T10:00:00Z",
                    "prose",
                    "配置网关默认连接池上限 pool_max=32",
                ),
                Span(
                    "M2.1",
                    "M2",
                    2,
                    1,
                    "S1",
                    "assistant",
                    "Assistant",
                    "2026-09-01T10:00:10Z",
                    "prose",
                    "已写入 gateway.toml pool_max=32。",
                ),
                Span(
                    "M3.1",
                    "M3",
                    3,
                    1,
                    "S1",
                    "user",
                    "User",
                    "2026-09-01T10:05:00Z",
                    "prose",
                    "例行健康检查全绿无异常",
                ),
            ]
            w1_sbs = [
                CompiledSB(
                    "B1",
                    "S1",
                    ["M1.1", "M2.1"],
                    "配置网关默认连接池上限参数并落盘",
                    facets=["网关健康探针"],
                ),
            ]
            c1 = repo.commit_window(
                store,
                w1_spans,
                w1_sbs,
                noop_span_ids=["M3.1"],
                window_id="W_01",
                mode="dynamic",
                compile_profile="work",
                encode_fn=enc,
            )
            self.assertFalse(c1["idempotent_hit"])
            self.assertEqual(c1["touched_ids"], ["N1"])

            # Crash-replay idempotency: re-committing the identical window MUST NOT allocate N2!
            c1_replay = repo.commit_window(
                store,
                w1_spans,
                w1_sbs,
                noop_span_ids=["M3.1"],
                window_id="W_01_RETRY",
                mode="dynamic",
                compile_profile="work",
                encode_fn=enc,
            )
            self.assertTrue(c1_replay["idempotent_hit"])
            self.assertEqual(c1_replay["window_id"], "W_01")
            self.assertEqual(len(store.blocks), 1)

            # Window 2: dual-alive `contradicts`, `occurred_at_hint`, `pasted_external`, plus secret block to forget in W3
            w2_spans = [
                Span(
                    "M4.1",
                    "M4",
                    4,
                    1,
                    "S2",
                    "user",
                    "User",
                    "2026-10-10T12:00:00Z",
                    "prose",
                    "回溯八月十五日抓包记录显示连接池上限其实是 64，与 gateway.toml 记录矛盾。",
                    source_kind="user_authored",
                ),
                Span(
                    "M5.1",
                    "M5",
                    5,
                    1,
                    "S2",
                    "user",
                    "User",
                    "2026-10-10T12:02:00Z",
                    "prose",
                    "临时测试私钥 sk-secret-88219",
                    source_kind="user_authored",
                ),
            ]
            w2_sbs = [
                CompiledSB(
                    "B1",
                    "S2",
                    ["M4.1"],
                    "回溯抓包记录显示连接池上限与配置文件记录存在未决冲突",
                    contradicts=["N1"],
                    occurred_at_hint="2026-08-15",
                ),
                CompiledSB("B2", "S2", ["M5.1"], "记录临时测试私钥待清理"),
            ]
            repo.commit_window(
                store,
                w2_spans,
                w2_sbs,
                window_id="W_02",
                mode="dynamic",
                compile_profile="work",
                encode_fn=enc,
            )

            # Window 3: forget N3 (sealing M5.1)
            w3_spans = [
                Span(
                    "M6.1",
                    "M6",
                    6,
                    1,
                    "S2",
                    "user",
                    "User",
                    "2026-10-10T12:05:00Z",
                    "prose",
                    "彻底删掉并遗忘刚才那条临时测试私钥",
                ),
            ]
            w3_sbs = [
                CompiledSB("B1", "S2", ["M6.1"], "按指令彻底遗忘临时测试私钥记录", forgets=["N3"]),
            ]
            repo.commit_window(
                store,
                w3_spans,
                w3_sbs,
                window_id="W_03",
                mode="dynamic",
                compile_profile="work",
                encode_fn=enc,
            )

            # All 5 SQL invariant audits must return 0
            audit = repo.verify_integrity()
            self.assertEqual(sum(audit.values()), 0)

            # Lossless reload from SQLite
            loaded_store, _ = repo.load_store()
            self.assertEqual(len(loaded_store.spans), len(store.spans))
            self.assertEqual(len(loaded_store.blocks), len(store.blocks))
            self.assertEqual(loaded_store.noop_span_ids, {"M3.1"})
            self.assertIn("M5.1", loaded_store.sealed_span_ids)
            self.assertIn("M6.1", loaded_store.sealed_span_ids)
            self.assertEqual(loaded_store.block_by_id["N2"].occurred_at_hint, "2026-08-15")
            self.assertEqual(loaded_store.block_by_id["N2"].contradicts, ["N1"])
            self.assertEqual(loaded_store.block_by_id["N1"].contradicted_by, ["N2"])

    def test_batch3_02_runtime_frontier_persistence_zero_reencode_hydration_and_backup(
        self,
    ) -> None:
        from mr_mem_aml.truespan.runtime_modes import DynamicSessionRuntime
        from mr_mem_aml.truespan.storage_sqlite import SQLiteTrueSpanRepository

        enc = _deterministic_vec_encoder(32)
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = Path(tmpdir) / "runtime_v41.sqlite"
            repo = SQLiteTrueSpanRepository(db_file)

            rt = DynamicSessionRuntime(
                enc,
                domain="rd",
                compile_profile="work",
                canonical_facets=["量化数据管线", "网关健康探针"],
            )
            rt.register_canonical_facets(["定时任务故障"], alias_map={"Cron异常": "定时任务故障"})
            p1 = rt.prepare_micro_window(
                [
                    {
                        "session_id": "S_ALPHA",
                        "role": "user",
                        "timestamp": "2026-09-01T10:00:00Z",
                        "content": "排查 quant 回测定时任务延迟",
                    },
                    {
                        "session_id": "S_ALPHA",
                        "role": "assistant",
                        "timestamp": "2026-09-01T10:00:15Z",
                        "content": "定位到 cron 并发锁竞争耗时 340ms。",
                    },
                ]
            )
            rt.commit_micro_window(
                p1,
                f"ANALYSIS:\n{p1['spans'][0].span_id}, {p1['spans'][1].span_id} -> B1 | cron lock\n\nJSON:\n"
                '[{"id": "B1", "text": "定位 quant 回测定时任务并发锁竞争根因", "standing": false, "facets": ["Cron异常"], "after": [], "updates": [], "forgets": []}]\n',
            )
            rt.consolidate_sleep()
            repo.save_runtime_state(rt, persist_vectors=True)
            self.assertEqual(sum(repo.verify_integrity().values()), 0)

            # Restore using a guard wrapper that forbids re-encoding corpus spans/SBs during restore_runtime()!
            corpus_encode_calls = {"n": 0}

            def guard_enc(texts: list[str]) -> np.ndarray:
                corpus_encode_calls["n"] += 1
                return enc(texts)

            restored = repo.restore_runtime(guard_enc)
            # Only surface3 facet labels (`len <= 2`) may encode on init; 0 span/SB corpus texts re-encoded!
            self.assertLessEqual(corpus_encode_calls["n"], 2)
            self.assertEqual(restored.normalize_facet_label("Cron异常"), "定时任务故障")
            q_hit = restored.query_pure_mechanism("cron 并发锁竞争 340ms", z_sig=0.5)
            self.assertGreaterEqual(len(q_hit["span_indices"]), 1)

            # Online VACUUM INTO consistent snapshot backup check
            snap_path = repo.backup_snapshot(Path(tmpdir) / "backup_snap.sqlite")
            self.assertTrue(snap_path.exists())
            snap_repo = SQLiteTrueSpanRepository(snap_path)
            self.assertEqual(sum(snap_repo.verify_integrity().values()), 0)

    def test_batch3_03_gen1_zero_downtime_shadow_migration_and_tombstone_sealing(self) -> None:
        from mr_mem_aml.truespan.engine import TrueSpanReadout
        from mr_mem_aml.truespan.storage_sqlite import SQLiteTrueSpanRepository

        enc = _deterministic_vec_encoder(32)
        gen1_turns = [
            {
                "turn_id": "T1",
                "session_id": "SG1",
                "role": "user",
                "content": "初始回测目录放在 /data/v1_runs",
                "created_at": "2026-05-01T08:00:00Z",
            },
            {
                "turn_id": "T2",
                "session_id": "SG1",
                "role": "user",
                "content": "把回测目录迁移到 /data/app/northshore/v2_runs",
                "created_at": "2026-06-01T08:00:00Z",
            },
            {
                "turn_id": "T3",
                "session_id": "SG1",
                "role": "user",
                "content": "旧服务器临时密码 pass_99412 已作废删除",
                "created_at": "2026-06-02T08:00:00Z",
            },
        ]
        gen1_nodes = [
            {
                "node_id": "G1",
                "session_id": "SG1",
                "turn_ids": ["T1"],
                "text": "设定初始回测产物存放目录",
                "created_at": "2026-05-01T08:00:00Z",
            },
            {
                "node_id": "G2",
                "session_id": "SG1",
                "turn_ids": ["T2"],
                "text": "将回测产物目录迁移至新存储卷",
                "updates": ["G1"],
                "created_at": "2026-06-01T08:00:00Z",
            },
            {
                "node_id": "G3",
                "session_id": "SG1",
                "turn_ids": ["T3"],
                "text": "作废并删除旧服务器临时密码",
                "deleted": True,
                "created_at": "2026-06-02T08:00:00Z",
            },
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            repo = SQLiteTrueSpanRepository(Path(tmpdir) / "migrated_v41.sqlite")
            rep = repo.migrate_from_gen1_records(gen1_turns, gen1_nodes, encode_fn=enc)
            self.assertEqual(rep["migrated_spans"], 3)
            self.assertEqual(rep["migrated_sbs"], 3)
            self.assertEqual(sum(rep["integrity"].values()), 0)

            st, _ = repo.load_store()
            v_sp, v_sb = repo.load_precomputed_vectors()
            ro = TrueSpanReadout(
                st,
                enc,
                compile_profile="companion",
                precomputed_v_spans=v_sp,
                precomputed_v_sbs=v_sb,
            )
            res_secret = ro.retrieve_pure_mechanism(
                "pass_99412 临时密码", z_sig=0.5, raw_fallback_z=0.5
            )
            leaked_ids = {st.spans[i].span_id for i in res_secret["span_indices"]}
            self.assertNotIn("M3.1", leaked_ids)
