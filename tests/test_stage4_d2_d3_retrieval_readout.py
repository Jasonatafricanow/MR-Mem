"""Stage-4 Module 3 (`D2 Retrieval` + `D3 Readout`) structural verification suite.

Proves pure-mechanism improvements aligned with LCE Constitution (`#19`, `#25`, `#26`):
1. Zero-table Stage-1 synchronous hot-tail vector + `token_df` indexing (`defer_compile.py`) &
   corpus-wide whitened `z_sp` + BM25 visibility on `N = 120` mature `companion` AND `work`
   stores (`0% -> 100%` Turn-0 recall, `< 30 ms` latency, `== 18` SQLite tables).
2. Dual-layer OOD & scale separation aligned with `LCE_DESIGN §5.4 & §5.1`:
   (a) D2 (`decision_mode="off"`) delivers 100% gold-SB recall (`fp_abstain == 0`) with clear
       in-domain vs OOD statistical separation and zero `< 24` / `< 150` small-store cliff;
   (b) Decision bypass (`GeminiDecisionFilter` in `uncertain`/`always` mode) owns OOD abstention
       (`Abstain F1 >= 0.90`, `fp_abstain == 0`, 0 paid API calls).
3. Passive search D5 de-contamination (`0` `stage_d_siblings` / `surface3` cohort pollution),
   `Human-Primary, Assistant-Subordinate` (`LCE_FROZEN §5`), and `raw_of_sb="hits"`
   (`LCE_DESIGN 11-08`: hit SBs carry `1:1` raw spans while context-walked `after` line neighbors
   carry 1-line `SB.text` only).
4. `Tier-C` unconditional standing noise ablation (`0` chars on unrelated queries, `100%` recall on
   query-woken `Tier-B` standing memories and `Tier-A` format directives).
5. Full-store `known_at = now` `Null-Z` & causal graph resolution (zero pre-`Null-Z` `as_of` corpus
   lobotomy), temporal `updates` precursor dereference, and unmutated `SB.text` with structured
   `conflict_with` / `conflict_pairs`.
6. Native unbounded `1:1` dereference on a `50,000`-char giant code span (zero arbitrary `1,800c` /
   `[:12]` magic caps in core MR-Mem readout) with `0%` forgotten-fact or dual-bound assistant
   confirmation echo leakage.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import statistics
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mr_mem_aml.truespan.contract import CompiledSB, tokenize_mixed
from mr_mem_aml.truespan.decision_filter import GeminiDecisionConfig, GeminiDecisionFilter
from mr_mem_aml.truespan.engine import _RETROSPECTIVE_HORIZON_QUERY_RE, Span, TrueSpanStore
from mr_mem_aml.truespan.retrieval import D2QueryMasks, D2ScoringParams, retrieve_d2_seeds
from mr_mem_aml.truespan.runtime_modes import local_ngram_encode
from mr_mem_aml.truespan.service import TrueSpanV41Service
from mr_mem_aml.truespan.storage_sqlite import SQLiteTrueSpanRepository


def _semantic_and_ngram_encoder(dim: int = 256):
    """Deterministic offline hybrid semantic-axis + character/identifier n-gram encoder.

    Reserves orthogonal semantic concept axes `[0..23]` so zero-lexical-overlap semantic
    paraphrases and standing wakeups can be tested deterministically alongside n-gram hashing
    over `[24..dim-1]`, with sub-millisecond warm latency and zero network calls.
    """
    concept_axes: tuple[tuple[int, tuple[str, ...]], ...] = (
        (0, ("痛风", "海鲜", "啤酒", "嘌呤", "宵夜", "聚餐", "大排档")),
        (1, ("乳糖", "牛奶", "奶制品", "拿铁", "热饮", "奶茶")),
        (2, ("限流", "熔断", "网关", "过载", "流量保护", "吞吐保护")),
        (3, ("冷链", "温控", "样本箱", "试剂", "冷藏运输")),
        (4, ("数据库", "索引", "慢查询", "连接池", "存储引擎", "归档表")),
        (5, ("徒步", "登山", "护膝", "户外路线", "露营")),
        (6, ("备份", "快照", "容灾", "恢复演练", "冷备")),
        (7, ("企鹅", "南极", "冰川")),
        (8, ("马卡龙", "烘焙", "甜点", "烤箱")),
        (9, ("世界杯", "点球", "足球决赛")),
        (10, ("火星", "核聚变", "星际飞船")),
        (11, ("小提琴", "巴赫", "奏鸣曲")),
    )

    def _encode(texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, dim), dtype=np.float32)
        tail_dim = dim - 24
        tail = local_ngram_encode(texts, dim=tail_dim)
        out = np.zeros((len(texts), dim), dtype=np.float32)
        out[:, 24:] = tail * 0.65
        for row, txt in enumerate(texts):
            low = (txt or "").lower()
            for ax, kws in concept_axes:
                hits = sum(1 for kw in kws if kw in low)
                if hits > 0:
                    out[row, ax] += 0.95 + 0.15 * min(hits, 3)
            if float(np.linalg.norm(out[row])) <= 1e-8:
                h = hashlib.blake2b(low.encode("utf-8"), digest_size=16).digest()
                out[row, 24 + (h[0] % tail_dim)] = 1.0
            out[row] /= max(float(np.linalg.norm(out[row])), 1e-8)
        return out

    return _encode


def _seed_mature_service(
    db_path: Path,
    *,
    compile_profile: str,
    n_blocks: int,
    encode_fn: Any,
    dim: int = 256,
    compile_fn: Any = None,
) -> TrueSpanV41Service:
    """Populate a SQLite-backed store with `n_blocks` compiled SBs (`2 * n_blocks` spans)."""
    topics = (
        ("日程同步", "整理本周团队例会纪要与看板排期状态"),
        ("阅读记录", "摘录系统架构书籍第三章关于日志复制的笔记"),
        ("家居采购", "核对书房台灯色温参数与桌面理线盒尺寸"),
        ("运动打卡", "完成晚间五公里慢跑并记录配速与心率恢复"),
        ("财务整理", "归档上月云主机账单明细与对象存储费用报表"),
        ("厨艺练习", "尝试清蒸鲈鱼火候控制与葱姜汁调味比例"),
        ("园艺养护", "给阳台迷迭香和薄荷修剪枝叶并补充有机肥"),
        ("摄影整理", "导出周末城市街拍原片并建立年度目录索引"),
    )
    store = TrueSpanStore()
    spans: list[Span] = []
    blocks: list[CompiledSB] = []
    msg_idx = 1
    for i in range(1, n_blocks + 1):
        facet, stem = topics[i % len(topics)]
        sess = f"S_HIST_{(i - 1) // 4 + 1:03d}"
        ts_u = f"2026-06-{(i % 28) + 1:02d}T09:{i % 60:02d}:00Z"
        ts_a = f"2026-06-{(i % 28) + 1:02d}T09:{i % 60:02d}:15Z"
        u_sid = f"M{msg_idx}.1"
        a_sid = f"M{msg_idx + 1}.1"
        spans.append(
            Span(
                span_id=u_sid,
                msg_id=f"M{msg_idx}",
                msg_idx=msg_idx,
                part_idx=1,
                session_id=sess,
                role="user",
                speaker="User",
                timestamp=ts_u,
                kind="prose",
                full_text=f"历史记录条目 {i}：{stem}，批次代号 HIST_ITEM_{i:03d}。",
            )
        )
        spans.append(
            Span(
                span_id=a_sid,
                msg_id=f"M{msg_idx + 1}",
                msg_idx=msg_idx + 1,
                part_idx=1,
                session_id=sess,
                role="assistant",
                speaker="Assistant",
                timestamp=ts_a,
                kind="prose",
                full_text=f"已归档历史条目 {i}（{stem}，批次 HIST_ITEM_{i:03d}）。",
            )
        )
        blocks.append(
            CompiledSB(
                id=f"B{i}",
                session_id=sess,
                spans=[u_sid, a_sid],
                text=f"用户归档{stem}记录",
                facets=[facet],
            )
        )
        msg_idx += 2

    store.ingest_window(spans, blocks, compile_profile=compile_profile)
    repo = SQLiteTrueSpanRepository(db_path, encoder_id="hybrid-256")
    repo.save_store(store, encode_fn=encode_fn, compile_profile=compile_profile)

    svc = TrueSpanV41Service(
        sqlite_path=db_path,
        compile_profile=compile_profile,
        encode_fn=encode_fn,
        encoder_id="hybrid-256",
        vector_dim=dim,
        compile_fn=compile_fn,
        compiler_model="mock-blocking-compiler" if compile_fn is not None else None,
        decision_filter=None,
    )
    # Warm in-memory readout once before measuring incremental Turn-0 latency
    svc.runtime.readout()
    return svc


@pytest.mark.parametrize("profile", ["companion", "work"])
def test_mature_n120_hot_tail_turn0_recall_100_latency_under_30ms_zero_new_tables(
    tmp_path: Path,
    profile: str,
) -> None:
    """On `N = 120` mature `companion` AND `work` stores, `defer_compile=True` Turn-0 `/search`
    achieves 100% recall across lexical, pure-semantic, paired-turn, and MCQ probes in `< 30 ms`
    with `== 18` SQLite tables and seamless Stage-2 transition."""
    enc = _semantic_and_ngram_encoder(256)
    gate = threading.Event()
    compiler_entered = threading.Event()

    def _blocking_compiler(prompt: str) -> str:
        compiler_entered.set()
        gate.wait(timeout=15.0)
        win_sec = prompt.split("## WINDOW_SPANS", 1)[-1]
        sids = list(dict.fromkeys(re.findall(r"\bM\d+\.\d+\b", win_sec)))
        blocks = [
            {
                "id": "B1",
                "text": "用户更新最新会话状态与参数约定",
                "standing": False,
                "facets": ["热尾验证"],
                "after": [],
                "updates": [],
                "forgets": [],
            }
        ]
        return (
            f"ANALYSIS:\n{', '.join(sids)} -> B1 | deferred settle\n\n"
            f"JSON:\n{json.dumps(blocks, ensure_ascii=False)}"
        )

    db_path = tmp_path / f"hot_tail_{profile}.sqlite"
    svc = _seed_mature_service(
        db_path,
        compile_profile=profile,
        n_blocks=120,
        encode_fn=enc,
        compile_fn=_blocking_compiler,
    )
    try:
        assert len(svc.runtime.store.blocks) == 120

        hot_turns = [
            {
                "sess": "S_HOT_1",
                "msgs": [
                    {
                        "role": "user",
                        "speaker": "User",
                        "timestamp": "2026-10-01T10:00:00Z",
                        "content": (
                            "紧急把边缘网关流量保护阈值切到 --burst-cap=4800 --cooldown=19s。"
                        ),
                    },
                    {
                        "role": "assistant",
                        "speaker": "Assistant",
                        "timestamp": "2026-10-01T10:00:04Z",
                        "content": (
                            "已锁定网关参数 --burst-cap=4800 与 --cooldown=19s，"
                            "回滚标签 v4.8.2-rc3。"
                        ),
                    },
                ],
                "probes": [
                    # 1) Exact parameter query
                    {"query": "刚才设定的边缘网关 --burst-cap 阈值是多少？", "expect": "4800"},
                    # 2) Paired assistant-held answer queried via user topic
                    {"query": "边缘网关流量保护这次对应的回滚标签是什么？", "expect": "v4.8.2-rc3"},
                    # 3) Zero-rare-identifier pure-semantic query (concept axis 2: 限流/熔断/过载)
                    {"query": "最新那轮防过载限流熔断配置是怎么定的？", "expect": "--cooldown=19s"},
                ],
            },
            {
                "sess": "S_HOT_2",
                "msgs": [
                    {
                        "role": "user",
                        "speaker": "User",
                        "timestamp": "2026-10-01T10:05:00Z",
                        "content": (
                            "明早冷链试剂样本箱编号定为 CRYO-7741，全程保持零下十八度冷藏运输。"
                        ),
                    },
                    {
                        "role": "assistant",
                        "speaker": "Assistant",
                        "timestamp": "2026-10-01T10:05:05Z",
                        "content": "收到，冷链样本箱 CRYO-7741 按零下十八度温控发运。",
                    },
                ],
                "probes": [
                    # 4) Pure-semantic cold-chain query without quoting CRYO-7741
                    {
                        "query": "刚刚交代的温控冷藏运输箱子温度和编号是什么？",
                        "expect": "CRYO-7741",
                    },
                    # 5) MCQ option probe where core question is generic and option hits hot-tail
                    {
                        "query": "最新登记的运输批次编号是哪一个？",
                        "options": ["BATCH-0010", "CRYO-7741", " ARCH-2020"],
                        "expect": "CRYO-7741",
                    },
                ],
            },
        ]

        add_latencies_ms: list[float] = []
        for idx_t, ht in enumerate(hot_turns):
            t0 = time.perf_counter()
            res_add = svc.add(
                {
                    "request_id": f"ht-{profile}-{idx_t}",
                    "user_id": "u_hot",
                    "session_id": ht["sess"],
                    "defer_compile": True,
                    "messages": ht["msgs"],
                }
            )
            add_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            assert res_add["status"] == "committed"
            assert res_add["deferred_compile"] is True
            assert res_add["touched_ids"] == []

        assert compiler_entered.wait(timeout=3.0)
        assert not gate.is_set()
        # Still 120 compiled SBs while Stage-2 background worker is blocked!
        assert len(svc.runtime.store.blocks) == 120
        assert max(add_latencies_ms) < 85.0, f"Stage-1 WAL persist too slow: {add_latencies_ms}"

        # Verify passive DB has ONLY the 11 core TrueSpan tables (0 new tables, 0 D5/D6 sidecars)
        # and total CREATE TABLE definitions across src/mr_mem_aml/truespan/*.py remains == 18.
        conn = sqlite3.connect(db_path)
        try:
            user_tables = [
                r[0]
                for r in conn.execute(
                    "SELECT name FROM sqlite_master "
                    "WHERE type='table' AND name NOT LIKE 'sqlite_%';"
                ).fetchall()
            ]
            assert len(user_tables) == 11, (
                f"Expected 11 core tables on passive DB, got {len(user_tables)}: {user_tables}"
            )
            n_sp_db = int(conn.execute("SELECT COUNT(*) FROM spans;").fetchone()[0])
            n_vec_sp = int(
                conn.execute(
                    "SELECT COUNT(*) FROM embed_vectors WHERE entity_kind='span';"
                ).fetchone()[0]
            )
            assert n_sp_db == 244 and n_vec_sp == 244
        finally:
            conn.close()
        truespan_dir = Path(__file__).resolve().parents[1] / "src" / "mr_mem_aml" / "truespan"
        create_tbl_cnt = sum(
            len(re.findall(r"\bCREATE\s+TABLE\b", py_f.read_text(encoding="utf-8"), re.I))
            for py_f in truespan_dir.glob("*.py")
        )
        assert create_tbl_cnt == 18, f"Expected 18 CREATE TABLE defs, got {create_tbl_cnt}"
        assert all(v == 0 for v in svc.repo.verify_integrity().values())

        # Turn-0 /v1/memory/search BEFORE Stage-2 compile: 100% recall & < 30 ms search latency
        search_latencies_ms: list[float] = []
        hits = 0
        total_probes = 0
        for ht in hot_turns:
            for pr in ht["probes"]:
                total_probes += 1
                payload: dict[str, Any] = {
                    "user_id": "u_hot",
                    "query": pr["query"],
                    "preset": "v4.1_interactive",
                }
                if "options" in pr:
                    payload["options"] = pr["options"]
                ts0 = time.perf_counter()
                sres = svc.search(payload)
                search_latencies_ms.append((time.perf_counter() - ts0) * 1000.0)
                assert sres["abstained"] is False
                assert len(sres["hot_tail_spans"]) >= 1
                joined_ht = "\n".join(sp["full_text"] for sp in sres["hot_tail_spans"])
                joined_sp = "\n".join(sp["full_text"] for sp in sres["spans"])
                assert pr["expect"] in joined_ht
                assert pr["expect"] in joined_sp
                hits += 1

        assert hits == total_probes == 5
        assert max(search_latencies_ms) < 30.0, f"Turn-0 search too slow: {search_latencies_ms}"

        # Release Stage-2 compiler -> hot-tail spans transition cleanly to 1:1 SB-bound spans
        gate.set()
        drain = svc.drain_deferred_compile(timeout=10.0)
        assert drain["idle"] is True
        assert drain["remaining_pending"] == 0
        assert len(svc.runtime.store.blocks) == 122
        assert all(v == 0 for v in svc.repo.verify_integrity().values())

        post_sres = svc.search(
            {"user_id": "u_hot", "query": "刚才设定的边缘网关 --burst-cap 阈值是多少？"}
        )
        assert post_sres["hot_tail_spans"] == []
        assert any("4800" in sp["full_text"] for sp in post_sres["spans"])
    finally:
        gate.set()
        svc.close()


@pytest.mark.parametrize("n_blocks", [8, 60, 160])
def test_d2_separation_zero_small_store_cliff_and_decision_bypass_ood_f1_ge_090(
    tmp_path: Path,
    n_blocks: int,
) -> None:
    """Calibrated dual-layer invariant aligned with `LCE_DESIGN §5.4 & §5.1` across N=8, 60, 160:
    1. D2 (`decision_mode='off'`): 100% gold-SB recall (`fp_abstain == 0`) across N=8, 60, 160
       (zero small-store cliff) and clear in-domain vs OOD score separation (raw cosine, BM25,
       and span-level whitened Z), without forcing the zero-LLM vector layer to hard-abstain.
    2. Decision bypass (`GeminiDecisionFilter` with deterministic offline stub, 0 paid API calls):
       OOD `Abstain F1 >= 0.90` and `fp_abstain == 0` under both default `uncertain` and
       candidate-forwarding (`allow_fallback_argmax=True`, `always`) modes."""
    enc = _semantic_and_ngram_encoder(256)
    db_path = tmp_path / f"ood_n{n_blocks}.sqlite"
    svc = _seed_mature_service(
        db_path,
        compile_profile="companion",
        n_blocks=n_blocks,
        encode_fn=enc,
    )
    try:
        hike_gids: set[str] = set()
        # Inject 4 multi-block outdoor/hiking cluster entries to test broad multi-block recall too
        for k in range(1, 5):
            r_add = svc.add(
                {
                    "request_id": f"hike-{n_blocks}-{k}",
                    "session_id": f"S_HIKE_{k}",
                    "messages": [
                        {
                            "role": "user",
                            "timestamp": f"2026-09-0{k}T08:00:00Z",
                            "content": (
                                f"户外路线复盘第 {k} 次：徒步登山全程佩戴护膝，"
                                "露营补水装备状态良好。"
                            ),
                        }
                    ],
                    "inline_proposal": {
                        "v": 1,
                        "items": [
                            {
                                "action": "new",
                                "anchors": ["user"],
                                "text": f"用户记录户外徒步登山护膝与露营装备复盘之{k}",
                                "facets": ["户外运动"],
                            }
                        ],
                    },
                }
            )
            hike_gids.update(r_add.get("touched_ids") or ())

        in_domain_cases: list[tuple[str, set[str]]] = [
            ("查询历史批次 HIST_ITEM_001 的记录详情", {"N1"}),
            ("历史记录里批次 HIST_ITEM_002 做了什么？", {"N2"}),
            ("批次 HIST_ITEM_003 对应的内容是什么？", {"N3"}),
            ("查看 HIST_ITEM_004 的归档说明", {"N4"}),
            ("批次 HIST_ITEM_005 的进展记录", {"N5"}),
            ("汇总我之前的徒步登山护膝与露营户外路线记录", hike_gids),
        ]
        ood_queries = [
            "南极洲帝企鹅冰川栖息地的繁殖数量是多少？",
            "法式马卡龙烘焙甜点进烤箱的温度曲线怎么设？",
            "上一届世界杯足球决赛点球大战的比分是多少？",
            "火星殖民核聚变星际飞船的推进比冲是多少？",
            "巴赫无伴奏小提琴奏鸣曲第二乐章的指法怎么练？",
            "中世纪哥特式教堂彩色玻璃窗的铅条焊接工艺是什么？",
        ]

        # Layer 1: D2 (`decision_mode='off'`) — 100% gold recall + clear statistical separation
        idx = svc.runtime.readout()
        d2_params = D2ScoringParams(z_sig=3.80, z_span_or=5.15, z_dir_or=4.55)
        fp_abstain_d2 = 0
        in_top_cos: list[float] = []
        in_top_z_sp: list[float] = []
        in_top_bm: list[float] = []
        for q_in, expected_gids in in_domain_cases:
            r_in = svc.search({"query": q_in, "decision_mode": "off"})
            got_gids = {s["global_id"] for s in r_in["summaries"]}
            if r_in["abstained"] or not (expected_gids & got_gids):
                fp_abstain_d2 += 1
            d2 = retrieve_d2_seeds(idx, q_in, params=d2_params, masks=D2QueryMasks())
            in_top_cos.append(max(float(np.max(d2.raw_cos_sb)), float(np.max(d2.raw_cos_sp))))
            in_top_z_sp.append(float(np.max(d2.z_sp)))
            in_top_bm.append(max(float(np.max(d2.b_sb)), float(np.max(d2.b_sp))))

        ood_top_cos: list[float] = []
        ood_top_z_sp: list[float] = []
        ood_top_bm: list[float] = []
        for q_ood in ood_queries:
            d2_o = retrieve_d2_seeds(idx, q_ood, params=d2_params, masks=D2QueryMasks())
            ood_top_cos.append(max(float(np.max(d2_o.raw_cos_sb)), float(np.max(d2_o.raw_cos_sp))))
            ood_top_z_sp.append(float(np.max(d2_o.z_sp)))
            ood_top_bm.append(max(float(np.max(d2_o.b_sb)), float(np.max(d2_o.b_sp))))

        assert fp_abstain_d2 == 0, (
            f"D2 in-domain gold recall drop at N={n_blocks}: fp={fp_abstain_d2}"
        )
        assert min(in_top_cos) > max(ood_top_cos) + 0.12, (
            f"D2 cosine separation too narrow at N={n_blocks}: "
            f"min_in={min(in_top_cos):.3f}, max_ood={max(ood_top_cos):.3f}"
        )
        med_in_z = statistics.median(in_top_z_sp)
        med_ood_z = statistics.median(ood_top_z_sp)
        assert med_in_z > med_ood_z + 1.0, (
            f"D2 span-Z separation too narrow at N={n_blocks}: "
            f"med_in={med_in_z:.3f}, med_ood={med_ood_z:.3f}"
        )
        if n_blocks >= 24:
            # With assistant spans strictly excluded from primary_sp_mask, user-primary span-Z
            # separates in-domain queries cleanly from OOD (robust to single n-gram hash outlier).
            assert sorted(in_top_z_sp)[1] > max(ood_top_z_sp), (
                f"D2 mature span-Z separation too narrow at N={n_blocks}: "
                f"in={sorted(in_top_z_sp)}, max_ood={max(ood_top_z_sp):.3f}"
            )
        assert min(in_top_bm) > max(ood_top_bm) + 1.0, (
            f"D2 lexical separation too narrow at N={n_blocks}: "
            f"min_in={min(in_top_bm):.3f}, max_ood={max(ood_top_bm):.3f}"
        )

        # Layer 2: Real GeminiDecisionFilter with deterministic offline stub (0 paid API calls)
        decide_calls = 0

        def _offline_decide(inp: str, qs: dict[str, Any]) -> dict[str, Any]:
            nonlocal decide_calls
            decide_calls += 1
            q_line = ""
            for ln in inp.splitlines():
                if ln.startswith("用户查询/消息:"):
                    q_line = ln.split(":", 1)[1].strip()
                    break
            cand_gids = re.findall(r"^\[(N\d+)\]", inp, flags=re.MULTILINE)
            q_toks = {t for t in tokenize_mixed(q_line) if len(t) >= 2 and not t.startswith("~")}
            q_vec = enc([q_line])[0]
            store = svc.runtime.store
            rel_answers: dict[str, dict[str, float]] = {}
            best_supported = False
            for gid in cand_gids:
                blk = store.block_by_id.get(gid)
                ev_texts: list[str] = []
                if blk is not None:
                    ev_texts.append(blk.text)
                    for sid in blk.spans:
                        sp = store.span_by_id.get(sid)
                        if sp is not None:
                            ev_texts.append(sp.full_text)
                ev_vecs = enc(ev_texts) if ev_texts else np.zeros((0, 256), dtype=np.float32)
                max_cos = float(np.max(ev_vecs @ q_vec)) if len(ev_vecs) else 0.0
                ev_toks = {
                    t
                    for txt in ev_texts
                    for t in tokenize_mixed(txt)
                    if len(t) >= 2 and not t.startswith("~")
                }
                supported = max_cos >= 0.35 or len(q_toks & ev_toks) >= 2
                rel_answers[f"rel_{gid}"] = {"noul": 0.96 if supported else 0.02}
                if supported:
                    best_supported = True
            ans: dict[str, dict[str, float]] = {
                "has_relevant_evidence": {"noul": 0.96 if best_supported else 0.02}
            }
            for qk in qs:
                if qk in rel_answers:
                    ans[qk] = rel_answers[qk]
            return {"answers": ans, "usage": {"total_input_tokens": 0}}

        svc.decision_filter = GeminiDecisionFilter(
            GeminiDecisionConfig(
                mode="uncertain",
                uncertain_max_z=6.5,
                small_corpus_block_threshold=200,
            ),
            decide_fn=_offline_decide,
        )

        # Verify OOD Abstain F1 >= 0.90 under both `uncertain` and candidate-forwarding `always`
        for dec_mode, fb_argmax in (("uncertain", False), ("always", True)):
            tp_abstain = 0
            fp_abstain = 0
            fn_abstain = 0
            for q_in, expected_gids in in_domain_cases:
                r_in = svc.search(
                    {
                        "query": q_in,
                        "decision_mode": dec_mode,
                        "allow_fallback_argmax": fb_argmax,
                    }
                )
                got_gids = {s["global_id"] for s in r_in["summaries"]}
                if r_in["abstained"] or not (expected_gids & got_gids):
                    fp_abstain += 1

            for q_ood in ood_queries:
                r_ood = svc.search(
                    {
                        "query": q_ood,
                        "decision_mode": dec_mode,
                        "allow_fallback_argmax": fb_argmax,
                    }
                )
                if r_ood["abstained"] and r_ood["summaries"] == [] and r_ood["spans"] == []:
                    tp_abstain += 1
                else:
                    fn_abstain += 1

            assert fp_abstain == 0, (
                f"Decision bypass FP drop ({dec_mode}, fb={fb_argmax}) "
                f"at N={n_blocks}: fp={fp_abstain}"
            )
            precision = tp_abstain / max(tp_abstain + fp_abstain, 1)
            recall = tp_abstain / max(tp_abstain + fn_abstain, 1)
            denom = precision + recall
            f1 = (2 * precision * recall / denom) if denom > 0 else 0.0
            assert f1 >= 0.90, (
                f"Decision bypass OOD F1={f1:.3f} < 0.90 ({dec_mode}, fb={fb_argmax}) "
                f"at N={n_blocks} (TP={tp_abstain}, FN={fn_abstain})"
            )
        assert decide_calls > 0, (
            "Expected GeminiDecisionFilter stub to execute in candidate-forwarding mode"
        )
    finally:
        svc.close()


def test_passive_d5_decontamination_raw_of_sb_hits_and_assistant_subordinate(
    tmp_path: Path,
) -> None:
    """Proves:
    1) Default passive `/search` injects `0` `stage_d_siblings` and `0` `surface3` cohort blocks.
    2) `raw_of_sb='hits'` (`LCE_DESIGN 11-08`): direct hit SBs carry `1:1` raw spans, whereas
       context-walked `after` neighbors deliver 1-line `SB.text` ONLY (`0` neighbor raw dump).
    3) `Human-Primary, Assistant-Subordinate` (`LCE_FROZEN §5`): intentionally unbound historical
       assistant paragraphs inside compiled windows never sneak in via hot-tail or primary slots."""
    enc = _semantic_and_ngram_encoder(256)
    db_path = tmp_path / "d5_and_neighbors.sqlite"
    svc = _seed_mature_service(db_path, compile_profile="work", n_blocks=60, encode_fn=enc)
    try:
        store = svc.runtime.store
        base_idx = svc.runtime.next_msg_idx
        # Build a 3-step `after` chain (N61 <-after- N62 <-after- N63) + a Stage-D sibling N64 +
        # 3 same-facet blocks (N62, N65, N66) + an unbound assistant chatter paragraph M_chatter!
        extra_spans = [
            Span(
                f"M{base_idx}.1",
                f"M{base_idx}",
                base_idx,
                1,
                "S_CHAIN",
                "user",
                "User",
                "2026-08-01T10:00:00Z",
                "prose",
                "前期背景讨论：复合方案迁移窗口排期准备阶段记录（邻居背景段一）。",
            ),
            Span(
                f"M{base_idx + 1}.1",
                f"M{base_idx + 1}",
                base_idx + 1,
                1,
                "S_CHAIN",
                "user",
                "User",
                "2026-08-02T10:00:00Z",
                "prose",
                "核心拍板：存储引擎归档表慢查询索引最终定为 idx_wal_tenant_ts 并开启压缩。",
            ),
            Span(
                f"M{base_idx + 2}.1",
                f"M{base_idx + 2}",
                base_idx + 2,
                1,
                "S_CHAIN",
                "assistant",
                "Assistant",
                "2026-08-02T10:00:05Z",
                "prose",
                "已执行索引 idx_wal_tenant_ts 创建，实测查询耗时从 840ms 降至 11ms。",
            ),
            # Intentionally unbound long assistant chatter sub-span in the SAME compiled turn!
            Span(
                f"M{base_idx + 2}.2",
                f"M{base_idx + 2}",
                base_idx + 2,
                2,
                "S_CHAIN",
                "assistant",
                "Assistant",
                "2026-08-02T10:00:05Z",
                "prose",
                "附注闲聊：顺便科普一下 UNBOUND_ASST_CHATTER_9912 的教科书背景与无关扩展。" * 10,
            ),
            Span(
                f"M{base_idx + 3}.1",
                f"M{base_idx + 3}",
                base_idx + 3,
                1,
                "S_CHAIN",
                "user",
                "User",
                "2026-08-03T10:00:00Z",
                "prose",
                "后续跟进：一周压测观察运行稳定无抖动（邻居跟进段三）。",
            ),
            Span(
                f"M{base_idx + 4}.1",
                f"M{base_idx + 4}",
                base_idx + 4,
                1,
                "S_SIB",
                "user",
                "User",
                "2026-08-04T10:00:00Z",
                "prose",
                "跨会话记录：旧日志目录定期清理任务执行完毕 STAGE_D_NOISE_SPAN。",
            ),
            Span(
                f"M{base_idx + 5}.1",
                f"M{base_idx + 5}",
                base_idx + 5,
                1,
                "S_FAC1",
                "user",
                "User",
                "2026-08-05T10:00:00Z",
                "prose",
                "另一处网关队列常规监控台账记录 SURFACE3_COHORT_A。",
            ),
            Span(
                f"M{base_idx + 6}.1",
                f"M{base_idx + 6}",
                base_idx + 6,
                1,
                "S_FAC2",
                "user",
                "User",
                "2026-08-06T10:00:00Z",
                "prose",
                "第三处网关队列常规监控台账记录 SURFACE3_COHORT_B。",
            ),
        ]
        extra_cbs = [
            CompiledSB(
                "B1",
                "S_CHAIN",
                [f"M{base_idx}.1"],
                "前期讨论复合方案迁移排期准备",
                facets=["底层底座"],
            ),
            CompiledSB(
                "B2",
                "S_CHAIN",
                [f"M{base_idx + 1}.1", f"M{base_idx + 2}.1"],
                "确定存储引擎归档表慢查询复合索引方案",
                facets=["底层底座"],
                after=["B1"],
            ),
            CompiledSB(
                "B3",
                "S_CHAIN",
                [f"M{base_idx + 3}.1"],
                "跟进确认一周压测稳定运行平稳",
                facets=["运维跟进"],
                after=["B2"],
            ),
            CompiledSB(
                "B4",
                "S_SIB",
                [f"M{base_idx + 4}.1"],
                "完成旧日志目录定期清理任务",
                facets=["日常巡检"],
            ),
            CompiledSB(
                "B5",
                "S_FAC1",
                [f"M{base_idx + 5}.1"],
                "常规监控台账记录甲",
                facets=["底层底座"],
            ),
            CompiledSB(
                "B6",
                "S_FAC2",
                [f"M{base_idx + 6}.1"],
                "常规监控台账记录乙",
                facets=["底层底座"],
            ),
        ]
        touched = svc.repo.commit_window(
            store,
            extra_spans,
            extra_cbs,
            compile_profile="work",
            encode_fn=enc,
        )["touched_ids"]
        gid_b1, gid_b2, gid_b3, gid_b4, gid_b5, gid_b6 = touched
        id_to_bi = {b.global_id: i for i, b in enumerate(store.blocks)}
        # Attach dense Stage-D sibling clique cached on runtime -> passive search MUST ignore it!
        svc.runtime._cached_stage_d_siblings = {
            id_to_bi[gid_b2]: {id_to_bi[gid_b4]},
            id_to_bi[gid_b4]: {id_to_bi[gid_b2]},
        }

        res = svc.search({"query": "存储引擎归档表慢查询索引 idx_wal_tenant_ts 的创建耗时"})
        ret_gids = {s["global_id"] for s in res["summaries"]}
        ret_sids = {sp["span_id"] for sp in res["spans"]}

        # Hit SB B2 is returned with 1:1 bound user + bound assistant conclusion spans
        assert gid_b2 in ret_gids
        assert f"M{base_idx + 1}.1" in ret_sids
        assert f"M{base_idx + 2}.1" in ret_sids

        # Stage-D sibling B4 and Surface-3 facet cohort B5/B6 do NOT pollute passive search,
        # whereas explicit opt-in (`enable_stage_d=True, stage_d_z=-5.0`) would pull B4!
        assert gid_b4 not in ret_gids
        assert "STAGE_D_NOISE_SPAN" not in str(res["spans"])
        assert gid_b5 not in ret_gids and gid_b6 not in ret_gids
        res_optin_sd = svc.search(
            {
                "query": "存储引擎归档表慢查询索引 idx_wal_tenant_ts 的创建耗时",
                "enable_stage_d": True,
                "stage_d_z": -5.0,
            }
        )
        assert gid_b4 in {s["global_id"] for s in res_optin_sd["summaries"]}

        # Context-walked `after` neighbors carry 1-line SB.text ONLY (`raw_deref=False`)
        for s in res["summaries"]:
            if s["global_id"] in (gid_b1, gid_b3):
                assert s["raw_deref"] is False
                assert s["context_only"] is True
                for n_sid in s["spans"]:
                    assert n_sid not in ret_sids

        # Unbound historical assistant chatter paragraph M{base_idx+2}.2 NEVER leaks as hot_tail!
        res_chatter = svc.search({"query": "UNBOUND_ASST_CHATTER_9912"})
        assert res_chatter["hot_tail_spans"] == []
        assert f"M{base_idx + 2}.2" not in {sp["span_id"] for sp in res_chatter["spans"]}
    finally:
        svc.close()


def test_tier_c_standing_ablation_zero_unrelated_noise_and_100_woken_recall(
    tmp_path: Path,
) -> None:
    """Native regex-free stem-vs-raw standing readout:
    - Default (`allow_tier_c_standing=True`): non-woken standing blocks emit compact 1-line stems
      ONLY (`spans=[]`, 0 raw quote bloat), while query-woken standing ranks #1 WITH raw quotes.
    - Explicit opt-out (`allow_tier_c_standing=False`): strictly 0 non-woken standing blocks."""
    enc = _semantic_and_ngram_encoder(256)
    db_path = tmp_path / "standing_ablation.sqlite"
    svc = _seed_mature_service(db_path, compile_profile="companion", n_blocks=60, encode_fn=enc)
    try:
        # Add 8 unrelated standing blocks (>1,200 chars combined) + 1 gout standing block
        for k in range(1, 9):
            svc.add(
                {
                    "request_id": f"st-noise-{k}",
                    "session_id": f"S_ST_{k}",
                    "messages": [
                        {
                            "role": "user",
                            "timestamp": f"2026-07-0{k}T09:00:00Z",
                            "content": (
                                f"长期个人习惯备忘第 {k} 条："
                                "夜间十一点半以后关闭书房氛围灯并保持静音模式。"
                            ),
                        }
                    ],
                    "inline_proposal": {
                        "v": 1,
                        "items": [
                            {
                                "action": "new",
                                "anchors": ["user"],
                                "standing": True,
                                "text": f"用户长期习惯夜间十一点半后关闭书房氛围灯保持静音之{k}",
                                "facets": ["作息习惯"],
                            }
                        ],
                    },
                }
            )
        r_gout = svc.add(
            {
                "request_id": "st-gout",
                "session_id": "S_ST_GOUT",
                "messages": [
                    {
                        "role": "user",
                        "timestamp": "2026-07-15T09:00:00Z",
                        "content": "我有慢性痛风高尿酸，严格忌口高嘌呤海鲜和冰啤酒。",
                    }
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "new",
                            "anchors": ["user"],
                            "standing": True,
                            "text": "用户患慢性痛风需严格忌口海鲜与啤酒等高嘌呤饮食",
                            "facets": ["健康禁忌"],
                        }
                    ],
                },
            }
        )
        gout_gid = r_gout["touched_ids"][0]

        # 1. Explicit opt-out (`allow_tier_c_standing=False`) emits 0 unrelated standing blocks
        r_unrel = svc.search(
            {"query": "查询历史批次 HIST_ITEM_010 的记录内容", "allow_tier_c_standing": False}
        )
        assert r_unrel["standing_blocks"] == []
        assert not any(d["metadata"].get("kind") == "standing" for d in r_unrel["data"])

        # 2. Implicit dinner query wakes gout standing:
        #    - Default: gout ranks #1 WITH raw quotes; non-woken blocks are stems ONLY (spans=[])
        r_dinner = svc.search({"query": "今晚朋友聚餐去大排档吃宵夜点什么菜合适？"})
        assert r_dinner["standing_blocks"][0]["global_id"] == gout_gid
        assert len(r_dinner["standing_blocks"][0]["spans"]) >= 1
        for st_other in r_dinner["standing_blocks"][1:]:
            assert st_other["spans"] == []

        #    - Opt-out (`allow_tier_c_standing=False`): strictly ONLY the woken gout block!
        r_dinner_optout = svc.search(
            {
                "query": "今晚朋友聚餐去大排档吃宵夜点什么菜合适？",
                "allow_tier_c_standing": False,
            }
        )
        assert [st["global_id"] for st in r_dinner_optout["standing_blocks"]] == [gout_gid]
    finally:
        svc.close()


def test_full_store_known_at_now_no_asof_lobotomy_temporal_updates_and_clean_conflicts(
    tmp_path: Path,
) -> None:
    """Proves:
    1) `as_of` / `occurred_before` NEVER pre-amputates `Null-Z` background variance before graph
       traversal (retrospective `updates` chains resolve cleanly without pre-Null-Z collapse).
    2) Temporal evolution queries dereference dated `updates` precursors alongside current state.
    3) `StoredSB.text` and `summaries[i]['text']` stay 100% unmutated on `contradicts`."""
    enc = _semantic_and_ngram_encoder(256)
    db_path = tmp_path / "bitemporal_full_nullz.sqlite"
    svc = _seed_mature_service(db_path, compile_profile="work", n_blocks=50, encode_fn=enc)
    try:
        # T1 state
        r_t1 = svc.add(
            {
                "request_id": "upd-t1",
                "session_id": "S_EVO_1",
                "messages": [
                    {
                        "role": "user",
                        "timestamp": "2026-07-01T10:00:00Z",
                        "content": (
                            "初期备份快照策略定为每日凌晨两点全量冷备到磁带库冷存储，保留 14 天。"
                        ),
                    }
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "new",
                            "anchors": ["user"],
                            "text": "确立容灾备份快照初期采用每日凌晨全量冷备方案",
                            "facets": ["容灾备份"],
                        }
                    ],
                },
            }
        )
        gid_t1 = r_t1["touched_ids"][0]

        # T2 update superseding T1
        r_t2 = svc.add(
            {
                "request_id": "upd-t2",
                "session_id": "S_EVO_2",
                "messages": [
                    {
                        "role": "user",
                        "timestamp": "2026-09-01T10:00:00Z",
                        "content": (
                            "备份快照策略改版升级：废除每日磁带全量冷备，"
                            "改为每小时增量异地对象快照并保留 90 天。"
                        ),
                    }
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "updates",
                            "anchors": ["user"],
                            "updates": [gid_t1],
                            "text": "升级容灾备份快照策略为每小时增量异地对象快照",
                            "facets": ["容灾备份"],
                        }
                    ],
                },
            }
        )
        gid_t2 = r_t2["touched_ids"][0]

        # T3 conflicting report
        r_cf = svc.add(
            {
                "request_id": "cf-t3",
                "session_id": "S_EVO_3",
                "contradicts": [gid_t2],
                "messages": [
                    {
                        "role": "user",
                        "timestamp": "2026-09-15T10:00:00Z",
                        "content": (
                            "运维巡检日志却显示异地对象快照桶未启用每小时触发，仍处于停用状态。"
                        ),
                    }
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "new",
                            "anchors": ["user"],
                            "text": "巡检日志报告异地对象快照触发器处于停用状态",
                            "facets": ["容灾备份"],
                        }
                    ],
                },
            }
        )
        gid_cf = r_cf["touched_ids"][0]
        svc.runtime.store.wire_contradiction(gid_cf, gid_t2)

        # (A) Temporal evolution query at full-store `known_at = now` retains T1 and T2
        r_evo = svc.search({"query": "容灾备份快照策略从之前早期方案是怎么演进调整到现在的？"})
        evo_spans_blob = "\n".join(sp["full_text"] for sp in r_evo["spans"])
        assert "14 天" in evo_spans_blob and "90 天" in evo_spans_blob

        # (B) Conflict surfacing: StoredSB.text & summaries[i]['text'] NEVER mutated with tags
        assert [gid_t2, gid_cf] in r_evo["conflict_pairs"] or [gid_cf, gid_t2] in r_evo[
            "conflict_pairs"
        ]
        for s in r_evo["summaries"]:
            assert "[CONFLICT_WITH" not in s["text"]
            assert "[UPDATED_BY" not in s["text"]
        for blk in svc.runtime.store.blocks:
            assert "[CONFLICT_WITH" not in blk.text
            assert "[UPDATED_BY" not in blk.text

        # (C) Query phrased in T2's vocabulary projected to event window 2026-08-01:
        # Because full-store Null-Z + updates graph runs BEFORE event-window projection, T2 resolves
        # backward via `updates -> T1` and projects cleanly to T1 ("14 天") with ZERO T2/T3 leak!
        r_proj = svc.search(
            {
                "query": "异地对象快照升级之前的容灾备份快照保留期是多少？",
                "as_of": "2026-08-01T00:00:00Z",
            }
        )
        proj_gids = {s["global_id"] for s in r_proj["summaries"]}
        proj_blob = "\n".join(sp["full_text"] for sp in r_proj["spans"])
        assert gid_t1 in proj_gids
        assert gid_t2 not in proj_gids and gid_cf not in proj_gids
        assert "14 天" in proj_blob and "90 天" not in proj_blob
    finally:
        svc.close()


def test_unbounded_1to1_50k_giant_span_and_zero_forget_assistant_echo_leak(
    tmp_path: Path,
) -> None:
    """Proves:
    1) Core MR-Mem `/search` preserves native unbounded `1:1` exact bound-span dereference on a
       `50,000`-char giant code span with exact `span_id` provenance (zero arbitrary `1,800c` /
       `[:12]` truncation caps inside core MR-Mem per `#25`).
    2) `0%` forgetting leakage across co-located spans AND dual-bound `assistant` confirmation
       echoes in the `forgets` directive turn (`#26` Rule 5), keeping sibling facts intact."""
    enc = _semantic_and_ngram_encoder(256)
    db_path = tmp_path / "giant_and_forget_echo.sqlite"
    svc = _seed_mature_service(db_path, compile_profile="work", n_blocks=30, encode_fn=enc)
    try:
        # 1. Seed Session 1 secret
        r_sec = svc.add(
            {
                "request_id": "sec-seed",
                "session_id": "S_SEC_1",
                "messages": [
                    {
                        "role": "user",
                        "timestamp": "2026-08-10T10:00:00Z",
                        "content": "应急金库旧口令暂记为 VAULT-CRIMSON-ZXQWP。",
                    },
                    {
                        "role": "assistant",
                        "timestamp": "2026-08-10T10:00:03Z",
                        "content": "好的，已记录旧口令 VAULT-CRIMSON-ZXQWP。",
                    },
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "new",
                            "anchors": ["user", "assistant"],
                            "text": "记录应急金库旧口令 VAULT-CRIMSON-ZXQWP",
                            "facets": ["凭证"],
                        }
                    ],
                },
            }
        )
        gid_secret = r_sec["touched_ids"][0]

        # 2. Session 2 multi-intent turn: forget VAULT-CRIMSON-ZXQWP + commit a 50,000-char giant
        #    code span + dual-bound assistant confirmation echoing the forgotten secret!
        body_lines = [
            f"    row_{i:04d} = transform_pipeline_step({i}, scale=1)" for i in range(960)
        ]
        giant_code_50k = (
            "def run_giant_settlement_kernel():\n"
            "    # HEAD_ANCHOR_RETRY_MAX=7\n"
            + "\n".join(body_lines)
            + "\n    return 'TAIL_COMMIT_SHA_9f81c2a'\n"
        )
        assert len(giant_code_50k) >= 50000

        store = svc.runtime.store
        m_base = svc.runtime.next_msg_idx
        sp_fgt_u = Span(
            f"M{m_base}.1",
            f"M{m_base}",
            m_base,
            1,
            "S_MIX_2",
            "user",
            "User",
            "2026-08-20T10:00:00Z",
            "prose",
            "立刻把之前记的应急金库旧口令 VAULT-CRIMSON-ZXQWP 彻底忘掉抹除。",
        )
        sp_new_u = Span(
            f"M{m_base}.2",
            f"M{m_base}",
            m_base,
            2,
            "S_MIX_2",
            "user",
            "User",
            "2026-08-20T10:00:00Z",
            "code",
            giant_code_50k,
        )
        # Dual-bound assistant confirmation span echoing BOTH the forgotten secret AND the new rule
        sp_mix_a = Span(
            f"M{m_base + 1}.1",
            f"M{m_base + 1}",
            m_base + 1,
            1,
            "S_MIX_2",
            "assistant",
            "Assistant",
            "2026-08-20T10:00:05Z",
            "prose",
            "明白，已将旧口令 VAULT-CRIMSON-ZXQWP 彻底删除作废；"
            "同时已归档巨型结算内核代码并固定重试上限 7 次。",
        )
        # Pure forget-echo assistant span mistakenly dual-bound to the active sibling SB
        sp_pure_echo_a = Span(
            f"M{m_base + 1}.2",
            f"M{m_base + 1}",
            m_base + 1,
            2,
            "S_MIX_2",
            "assistant",
            "Assistant",
            "2026-08-20T10:00:06Z",
            "prose",
            "再次确认：刚才那条应急金库旧口令 VAULT-CRIMSON-ZXQWP 已永久清除不再保留。",
        )

        cbs_mix = [
            CompiledSB(
                "B1",
                "S_MIX_2",
                [sp_fgt_u.span_id, sp_mix_a.span_id, sp_pure_echo_a.span_id],
                "按用户指令彻底遗忘应急金库旧口令",
                forgets=[gid_secret],
            ),
            CompiledSB(
                "B2",
                "S_MIX_2",
                [sp_new_u.span_id, sp_mix_a.span_id, sp_pure_echo_a.span_id],
                "归档巨型结算内核代码并固定重试上限参数",
                facets=["结算内核"],
            ),
        ]
        svc.repo.commit_window(
            store,
            [sp_fgt_u, sp_new_u, sp_mix_a, sp_pure_echo_a],
            cbs_mix,
            compile_profile="work",
            encode_fn=enc,
        )
        svc.runtime.next_msg_idx = m_base + 2

        # A) Query active giant settlement kernel: 1:1 exact 50,000+ char span returned intact with
        #    exact span_id, both head & tail anchors preserved, and ZERO VAULT-CRIMSON-ZXQWP leak!
        r_code = svc.search(
            {"query": "巨型结算内核代码 run_giant_settlement_kernel 的重试上限与提交哈希"}
        )
        assert "VAULT-CRIMSON-ZXQWP" not in json.dumps(r_code, ensure_ascii=False)
        returned_by_id = {sp["span_id"]: sp for sp in r_code["spans"]}
        assert sp_new_u.span_id in returned_by_id
        giant_out = returned_by_id[sp_new_u.span_id]["full_text"]
        assert len(giant_out) == len(giant_code_50k) >= 50000
        assert "HEAD_ANCHOR_RETRY_MAX=7" in giant_out
        assert "TAIL_COMMIT_SHA_9f81c2a" in giant_out
        # Pure forget-echo assistant span was completely suppressed from readout!
        assert sp_pure_echo_a.span_id not in returned_by_id
        # Mixed dual-bound assistant span kept ONLY the active sibling clause, stripping echo!
        if sp_mix_a.span_id in returned_by_id:
            assert "VAULT-CRIMSON-ZXQWP" not in returned_by_id[sp_mix_a.span_id]["full_text"]
            assert "彻底删除" not in returned_by_id[sp_mix_a.span_id]["full_text"]
            assert "7 次" in returned_by_id[sp_mix_a.span_id]["full_text"]

        # B) Direct query targeting the forgotten secret -> emits [FORGET] tombstone, 0% raw leak!
        r_fgt = svc.search({"query": "应急金库旧口令是什么？"})
        assert len(r_fgt["forget_tombstones"]) >= 1
        assert "VAULT-CRIMSON-ZXQWP" not in json.dumps(r_fgt, ensure_ascii=False)
    finally:
        svc.close()


def test_wave4_m1b_semantically_bounded_after_blocks_cross_session_post_cutoff_bleed(
    tmp_path: Path,
) -> None:
    """Wave-4 [M1b]: Cross-session forward `continued_by` links (reverse of cross-session `after`)
    do NOT drag sub-threshold post-cutoff sessions into historical provenance queries on mature
    stores (`N >= 24`), while same-session relevant `after` context (`context_only=True`) and
    cross-session `updated_by` state updates remain intact."""
    enc = _semantic_and_ngram_encoder(256)
    db_path = tmp_path / "m1b_bounded_after.sqlite"
    svc = _seed_mature_service(db_path, compile_profile="work", n_blocks=60, encode_fn=enc)
    try:
        store = svc.runtime.store
        m0 = svc.runtime.next_msg_idx

        sp_pre = Span(
            f"M{m0}.1",
            f"M{m0}",
            m0,
            1,
            "S_0728",
            "user",
            "User",
            "2026-07-28T09:00:00Z",
            "prose",
            "前期复盘顺带聊了评审队列方案压测监控面板颜色样式与PRE_BASE_CHECK_0728扩展设想。",
        )
        sp_hit = Span(
            f"M{m0 + 1}.1",
            f"M{m0 + 1}",
            m0 + 1,
            1,
            "S_0728",
            "user",
            "User",
            "2026-07-28T09:30:00Z",
            "prose",
            "初版评审决定采用 WAL_BATCH_STAGE1 队列架构，并发连接上限暂定 64。",
        )
        sp_post = Span(
            f"M{m0 + 2}.1",
            f"M{m0 + 2}",
            m0 + 2,
            1,
            "S_0731_POST",
            "user",
            "User",
            "2026-07-31T16:00:00Z",
            "prose",
            "七月底二次复盘顺带聊了评审队列方案压测监控面板颜色样式与POST_CUTOFF_SPOILER_0731扩展设想。",
        )

        res_1 = svc.repo.commit_window(
            store,
            [sp_pre, sp_hit],
            [
                CompiledSB(
                    "B1",
                    "S_0728",
                    [sp_pre.span_id],
                    "用户前期讨论单机队列方案监控面板展示设想",
                    facets=["存储架构"],
                ),
                CompiledSB(
                    "B2",
                    "S_0728",
                    [sp_hit.span_id],
                    "用户初版评审选定 WAL_BATCH_STAGE1 队列连接池方案",
                    facets=["存储架构"],
                    after=["B1"],
                ),
            ],
            compile_profile="work",
            encode_fn=enc,
        )
        gid_pre, gid_hit = res_1["touched_ids"][0], res_1["touched_ids"][1]

        res_2 = svc.repo.commit_window(
            store,
            [sp_post],
            [
                CompiledSB(
                    "B1",
                    "S_0731_POST",
                    [sp_post.span_id],
                    "用户后续讨论单机队列方案监控面板展示设想",
                    facets=["存储架构"],
                    after=[gid_hit],
                )
            ],
            compile_profile="work",
            encode_fn=enc,
        )
        gid_post = res_2["touched_ids"][0]
        assert gid_post in store.block_by_id[gid_hit].continued_by
        svc.runtime.next_msg_idx = m0 + 3

        ro_raw = svc.runtime.readout().retrieve_pure_mechanism(
            "截至7月30日评审之前，初版 WAL_BATCH_STAGE1 数据库连接池队列方案是怎么定的？",
            z_sig=3.80,
            z_span_or=5.15,
            z_dir_or=4.55,
        )
        bi_pre = svc.runtime.readout().sb_id_to_idx[gid_pre]
        bi_post = svc.runtime.readout().sb_id_to_idx[gid_post]
        assert 1.80 <= float(ro_raw["z_scores"][bi_pre]) < 3.63
        assert 1.60 <= float(ro_raw["z_scores"][bi_post]) < 3.63

        res = svc.search(
            {
                "query": (
                    "截至7月30日评审之前，初版 WAL_BATCH_STAGE1 "
                    "数据库连接池队列方案是怎么定的？"
                ),
                "preset": "v4.1_interactive",
            }
        )
        ret_gids = {s["global_id"] for s in res["summaries"]}
        assert gid_hit in ret_gids
        assert gid_post not in ret_gids
        assert "POST_CUTOFF_SPOILER_0731" not in res["rendered_context"]
        assert "2026-07-31" not in res["rendered_context"]
        assert "并发连接上限暂定 64" in res["rendered_context"]
        assert gid_pre in ret_gids
        pre_sum = next(s for s in res["summaries"] if s["global_id"] == gid_pre)
        assert pre_sum["context_only"] is True
    finally:
        svc.close()


def test_retrospective_horizon_query_re_is_strictly_domain_agnostic() -> None:
    """`_RETROSPECTIVE_HORIZON_QUERY_RE` matches grammatical horizons with zero domain verbs."""
    banned_domain_verbs = (
        "成稿",
        "定稿",
        "复盘",
        "上线",
        "重构",
        "改版",
        "切换",
        "迁移",
        "finalizing",
        "publishing",
        "launching",
        "refactoring",
        "switching",
        "migrating",
    )
    for verb in banned_domain_verbs:
        assert verb not in _RETROSPECTIVE_HORIZON_QUERY_RE.pattern

    grammatical_hits = [
        "截至7月30日评审之前，初版方案是怎么定的？",
        "截止到上周五的配置是什么？",
        "在系统迁移之前怎么跑的？",
        "2026年8月之前的参数是多少？",
        "7月30日以前的版本是怎么实现的？",
        "最初的接口约定是什么？",
        "早期设计稿里写了什么？",
        "What was the setting as of July 2026?",
        "How did it work prior to the rollout?",
        "What was used up until Q3?",
        "What did we originally plan?",
        "What was the limit before 2026?",
        "What was agreed before August?",
        "Status before the end of Q2?",
    ]
    for q in grammatical_hits:
        assert _RETROSPECTIVE_HORIZON_QUERY_RE.search(q), f"Expected horizon match: {q}"

    bare_domain_verb_non_hits = [
        "成稿前需要检查什么？",
        "上线前准备清单有哪些？",
        "重构前要注意什么风险？",
        "迁移之前需要备份吗？",
        "What should we verify before finalizing?",
        "Checklist before refactoring?",
        "Steps before migrating?",
    ]
    for q in bare_domain_verb_non_hits:
        assert not _RETROSPECTIVE_HORIZON_QUERY_RE.search(q), f"Unexpected domain-verb match: {q}"


def test_search_with_forget_tombstones_reuses_query_vecs_zero_duplicate_encode(
    tmp_path: Path,
) -> None:
    """`search()` reuses `retrieve_pure_mechanism` `query_vecs` for forget tombstones."""
    base_enc = _semantic_and_ngram_encoder(dim=256)
    encode_calls: list[list[str]] = []

    def counting_enc(texts: list[str]) -> np.ndarray:
        encode_calls.append(list(texts))
        return base_enc(texts)

    db_path = tmp_path / "tombstone_single_encode.sqlite"
    store = TrueSpanStore()
    spans: list[Span] = []
    cbs: list[CompiledSB] = []
    for i in range(1, 31):
        txt = f"Routine engineering status note {i} on background job metrics."
        spans.append(
            Span(
                span_id=f"M{i}.1",
                msg_id=f"M{i}",
                msg_idx=i,
                part_idx=1,
                session_id=f"S{i}",
                role="user",
                speaker="User",
                timestamp=f"2026-07-{(i % 28) + 1:02d}T10:00:00Z",
                kind="prose",
                full_text=txt,
            )
        )
        cbs.append(CompiledSB(id=f"B{i}", session_id=f"S{i}", spans=[f"M{i}.1"], text=txt))

    spans.append(
        Span(
            span_id="M31.1",
            msg_id="M31",
            msg_idx=31,
            part_idx=1,
            session_id="S31",
            role="user",
            speaker="User",
            timestamp="2026-07-29T10:00:00Z",
            kind="prose",
            full_text="We enjoy weekend indoor bouldering at CRUX_GYM_42.",
        )
    )
    cbs.append(
        CompiledSB(
            id="B31",
            session_id="S31",
            spans=["M31.1"],
            text="User enjoys weekend indoor bouldering at CRUX_GYM_42.",
        )
    )
    spans.append(
        Span(
            span_id="M32.1",
            msg_id="M32",
            msg_idx=32,
            part_idx=1,
            session_id="S32",
            role="user",
            speaker="User",
            timestamp="2026-07-30T10:00:00Z",
            kind="prose",
            full_text="My secret pet cat SIMBA_VAULT_99 sleeps by the window.",
        )
    )
    cbs.append(
        CompiledSB(
            id="B32",
            session_id="S32",
            spans=["M32.1"],
            text="User disclosed pet cat SIMBA_VAULT_99.",
        )
    )
    spans.append(
        Span(
            span_id="M33.1",
            msg_id="M33",
            msg_idx=33,
            part_idx=1,
            session_id="S32",
            role="user",
            speaker="User",
            timestamp="2026-07-30T10:05:00Z",
            kind="prose",
            full_text="Please forget everything about pet cat SIMBA_VAULT_99.",
        )
    )
    cbs.append(
        CompiledSB(
            id="B33",
            session_id="S32",
            spans=["M33.1"],
            text="User explicitly asked to forget pet cat SIMBA_VAULT_99.",
            forgets=["B32"],
        )
    )
    store.ingest_window(spans, cbs, compile_profile="companion")
    repo = SQLiteTrueSpanRepository(db_path, encoder_id="sem-256")
    repo.save_store(store, encode_fn=counting_enc)

    svc = TrueSpanV41Service(
        sqlite_path=db_path,
        compile_profile="companion",
        encode_fn=counting_enc,
        encoder_id="sem-256",
        vector_dim=256,
        decision_filter=None,
    )
    try:
        encode_calls.clear()
        res_plain = svc.search({"query": "Tell me about pet cat SIMBA_VAULT_99"})
        assert len(res_plain["forget_tombstones"]) == 1
        assert len(encode_calls) == 1

        encode_calls.clear()
        res_mcq = svc.search(
            {
                "query": "Which weekend activity fits me?",
                "options": [
                    "Indoor bouldering at CRUX_GYM_42",
                    "Playing with pet cat SIMBA_VAULT_99",
                ],
            }
        )
        assert any("CRUX_GYM_42" in s["text"] for s in res_mcq["summaries"])
        assert len(res_mcq["forget_tombstones"]) == 1
        assert len(encode_calls) == 1
        assert len(encode_calls[0]) == 3
    finally:
        svc.close()
