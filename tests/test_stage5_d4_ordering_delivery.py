"""Stage-5 D4 Ordering & Formatting for Answering LLM — Contract & Structural Improvement Tests.

Verifies `mr_mem_aml.truespan.context_renderer` against `docs/LCE_FROZEN.md` (§4, §4.1, §5)
and the user's core readout design intent:
- Native `Null-Z` admission + `1:1` exact verbatim bound-span dereference (zero artificial
  `1,800c / [:12] / cap=3` magic hard caps in core MR-Mem or benchmark profiles);
- Clean two-axis message time (`[timestamp]` / `[t_start..t_end]`, zero fabricated timestamps,
  zero 3rd `event_time` header axis);
- Strict section ordering: `[FORGET] -> [STANDING] -> [CONFLICT] -> [HISTORY] -> [HOT_TAIL]`;
- Chronological + causal topological ordering (`T1 -> T2`) with indented dated raw spans nested
  immediately beneath each SB summary (`0` detached span soup, `0` `[UPDATED_BY:]` pollution);
- Active dual-alive `[CONFLICT]` pairing with timestamps and verbatim raw span quotes;
- `[FORGET]` abstention isolation (`0` raw leak) and `[STANDING]` non-eviction of `top_k` history.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from mr_mem_aml.truespan.context_renderer import (
    BENCHMARK_STRUCTURED_OPTIONS,
    NATIVE_UNBOUNDED_OPTIONS,
    D4RenderOptions,
    format_speaker_header,
    render_evidence_for_llm,
)


@dataclass
class _StubSpanObj:
    span_id: str
    msg_idx: int
    part_idx: int
    session_id: str
    role: str
    speaker: str
    timestamp: str
    source_kind: str
    full_text: str


@dataclass
class _StubBlockObj:
    global_id: str
    session_id: str
    text: str
    timestamp: str
    spans: list[str] = field(default_factory=list)
    updates: list[str] = field(default_factory=list)
    updated_by: list[str] = field(default_factory=list)
    after: list[str] = field(default_factory=list)
    continued_by: list[str] = field(default_factory=list)
    contradicts: list[str] = field(default_factory=list)
    contradicted_by: list[str] = field(default_factory=list)
    facets: list[str] = field(default_factory=list)
    standing: bool = False
    z_score: float = 0.0


@dataclass
class _StubReadoutBundle:
    blocks: list[_StubBlockObj]
    spans: list[_StubSpanObj]
    hot_tail_spans: list[_StubSpanObj] = field(default_factory=list)
    standing_blocks: list[dict[str, Any]] = field(default_factory=list)
    forget_tombstones: list[dict[str, Any]] = field(default_factory=list)
    conflict_pairs: list[list[str]] = field(default_factory=list)
    abstained: bool = False


def test_section_order_chronological_nesting_and_zero_updated_by_pollution() -> None:
    """Selected SBs sort chronologically (T1 -> T2) with nested spans and zero [UPDATED_BY:]."""
    search_payload: dict[str, Any] = {
        "engine_mode": "truespan_v41",
        "abstained": False,
        "standing_blocks": [
            {
                "global_id": "N1",
                "session_id": "s0",
                "timestamp": "2026-09-01T08:00:00Z",
                "text": "[STANDING] 输出技术结论时保留精确提交哈希与端口号。",
                "facets": ["response_style"],
            }
        ],
        "forget_tombstones": [
            {
                "global_id": "N9",
                "session_id": "s1",
                "timestamp": "2026-09-10T12:00:00Z",
                "text": "[FORGET] 用户已要求撤回并抹除旧临时调试凭据说明。",
                "target_ids": ["N4"],
            }
        ],
        # Intentionally feed summaries in z_score-descending (anti-chronological) order with
        # legacy pollution markers to verify clean chronological restoration & scrubbing.
        "summaries": [
            {
                "global_id": "N5",
                "session_id": "s2",
                "timestamp": "2026-09-05T15:30:00Z",
                "occurred_at_hint": "2026-09-05",
                "text": (
                    "[2026-09-05T15:30:00Z | occurred: 2026-09-05] "
                    "用户根据压测瓶颈上调网关连接池上限 [confirmed; after]"
                ),
                "spans": ["M8.1", "M8.2"],
                "updates": ["N2"],
                "updated_by": [],
                "z_score": 9.1,
            },
            {
                "global_id": "N2",
                "session_id": "s1",
                "timestamp": "2026-09-02T10:00:00Z",
                "occurred_at_hint": "2026-09-02",
                "text": (
                    "用户初始设定网关连接池上限 (已被 N5 更新) "
                    "[UPDATED_BY: N5] (later settled, see N5)"
                ),
                "spans": ["M2.1"],
                "updates": [],
                "updated_by": ["N5"],
                "z_score": 5.4,
            },
        ],
        "spans": [
            {
                "span_id": "M8.2",
                "msg_idx": 8,
                "part_idx": 2,
                "session_id": "s2",
                "role": "assistant",
                "speaker": "Assistant",
                "timestamp": "2026-09-05T15:30:08Z",
                "source_kind": "assistant",
                "full_text": "已在提交 c286e49 将 pool_max_size 调至 512，端口维持 :8882。",
                "raw_fallback": False,
            },
            {
                "span_id": "M2.1",
                "msg_idx": 2,
                "part_idx": 1,
                "session_id": "s1",
                "role": "user",
                "speaker": "User",
                "timestamp": "2026-09-02T10:00:00Z",
                "source_kind": "user_authored",
                "full_text": "先把网关 pool_max_size 设成 128，版本 v0.4.6 先跑基准。",
                "raw_fallback": False,
            },
            {
                "span_id": "M8.1",
                "msg_idx": 8,
                "part_idx": 1,
                "session_id": "s2",
                "role": "user",
                "speaker": "User",
                "timestamp": "2026-09-05T15:30:00Z",
                "source_kind": "user_authored",
                "full_text": "并发压测出现排队，把 pool_max_size 改成 512。",
                "raw_fallback": False,
            },
            {
                "span_id": "M12.1",
                "msg_idx": 12,
                "part_idx": 1,
                "session_id": "s3",
                "role": "user",
                "speaker": "User",
                "timestamp": "2026-09-11T09:15:00Z",
                "source_kind": "user_authored",
                "full_text": "刚刚补测 p99 延迟降到了 18.4ms，尚未触发后台编译。",
                "raw_fallback": True,
            },
        ],
        "conflict_pairs": [],
    }

    rendered = render_evidence_for_llm(search_payload, query="pool_max_size 演进")
    text = rendered.text

    # 1. Exact canonical section ordering: [FORGET] -> [STANDING] -> [HISTORY] -> [HOT_TAIL]
    pos_forget = text.index("[FORGET]")
    pos_standing = text.index("[STANDING]")
    pos_history = text.index("[HISTORY]")
    pos_hot_tail = text.index("[HOT_TAIL]")
    assert pos_forget < pos_standing < pos_history < pos_hot_tail

    # 2. Zero internal state-tag / supersession / 3rd-axis header pollution
    for forbidden in (
        "[UPDATED_BY",
        "已被 N5 更新",
        "updated by",
        "later settled",
        "[confirmed;",
        "occurred:",
    ):
        assert forbidden not in text

    # Structured metadata still retains `updated_by` for programmatic consumers
    n2_item = next(it for it in rendered.items if it.item_id == "sb:N2")
    assert n2_item.metadata["updated_by"] == ["N5"]

    # 3. Chronological T1 -> T2 order with each SB immediately followed by its own dated spans
    pos_n2 = text.index("(N2)")
    pos_m2_1 = text.index("[M2.1]")
    pos_n5 = text.index("(N5)")
    pos_m8_1 = text.index("[M8.1]")
    pos_m8_2 = text.index("[M8.2]")
    assert pos_n2 < pos_m2_1 < pos_n5 < pos_m8_1 < pos_m8_2

    # N5 spans span two timestamps -> message-time range [t_start..t_end] on N5 header
    assert "[2026-09-05T15:30:00Z..2026-09-05T15:30:08Z] (N5)" in text
    # All exact empirical numbers, SHAs, versions, ports, latencies survive 100% verbatim
    for literal in ("128", "v0.4.6", "512", "c286e49", ":8882", "18.4ms"):
        assert literal in text


def test_native_unbounded_1_to_1_dereference_has_zero_magic_caps() -> None:
    """Native & benchmark profiles impose zero 1,800c / [:12] / cap=3 truncation on long SBs."""
    assert NATIVE_UNBOUNDED_OPTIONS.host_max_item_chars is None
    assert NATIVE_UNBOUNDED_OPTIONS.host_max_total_chars is None
    assert BENCHMARK_STRUCTURED_OPTIONS.host_max_item_chars is None
    assert BENCHMARK_STRUCTURED_OPTIONS.host_max_total_chars is None

    # Build an SB with 20 bound spans (> 12) and > 6,000 total characters (>> 1,800c / 2,400c)
    span_ids = [f"M1.{i}" for i in range(1, 21)]
    spans = [
        {
            "span_id": f"M1.{i}",
            "msg_idx": 1,
            "part_idx": i,
            "session_id": "s_dense",
            "role": "user" if i % 2 == 1 else "assistant",
            "speaker": "User" if i % 2 == 1 else "Assistant",
            "timestamp": f"2026-10-01T10:00:{i:02d}Z",
            "source_kind": "user_authored" if i % 2 == 1 else "assistant",
            "full_text": f"ANCHOR_TOKEN_{i:02d}_SHA_{i:02d}a9f3c " + ("详细架构讨论记录内容 " * 28),
        }
        for i in range(1, 21)
    ]
    payload = {
        "summaries": [
            {
                "global_id": "N10",
                "session_id": "s_dense",
                "timestamp": "2026-10-01T10:00:01Z",
                "text": "围绕核心模块重构进行的二十轮连续参数核对与确认",
                "spans": span_ids,
                "z_score": 7.8,
            }
        ],
        "spans": spans,
    }

    for prof in ("native_unbounded", "benchmark_structured"):
        res = render_evidence_for_llm(payload, profile=prof)
        assert res.stats["nested_span_count"] == 20
        assert res.stats["host_guarded_span_count"] == 0
        assert res.stats["total_chars"] > 6000
        for i in range(1, 21):
            assert f"ANCHOR_TOKEN_{i:02d}_SHA_{i:02d}a9f3c" in res.text
            assert f"[M1.{i}]" in res.text


def test_conflict_peers_forget_abstention_standing_non_eviction_and_raw_of_sb_hits() -> None:
    """Conflict peers sort chronologically without editorial stamps; context_only is 1-line."""
    payload = {
        "abstained": False,
        "standing_blocks": [
            {
                "global_id": "N1",
                "text": "常驻规则一：保持简洁",
                "timestamp": "2026-08-01T00:00:00Z",
            },
            {
                "global_id": "N2",
                "text": "常驻规则二：标注来源",
                "timestamp": "2026-08-01T00:00:00Z",
            },
        ],
        "summaries": [
            {
                "global_id": "N7",
                "text": "运维台账记录故障转移切换配置 [CONFLICT_WITH: N3]",
                "timestamp": "2026-08-05T11:00:00Z",
                "spans": ["M7.1"],
                "conflict_with": ["N3"],
                "z_score": 8.5,
            },
            {
                "global_id": "N3",
                "text": "架构文档声明故障转移切换配置",
                "timestamp": "2026-08-03T09:00:00Z",
                "spans": ["M3.1"],
                "conflict_with": ["N7"],
                "z_score": 2.1,  # pulled via conflict_pairs / conflict_with DAG closure!
            },
            {
                "global_id": "N6",
                "text": "前序背景讨论：梳理高可用演练范围",
                "timestamp": "2026-08-04T09:00:00Z",
                "spans": ["M6.1"],
                # raw_of_sb="hits": context-walked neighbor carries 1-line SB only
                "context_only": True,
                "z_score": 7.4,
            },
            {
                "global_id": "N8",
                "text": "无时间戳历史导入记录核验",
                "timestamp": "",
                "spans": ["M8.1"],
                "z_score": 7.2,
            },
        ],
        "spans": [
            {
                "span_id": "M7.1",
                "speaker": "OpsLead",
                "timestamp": "2026-08-05T11:00:00Z",
                "full_text": "线上真实 failover_timeout=10s。",
            },
            {
                "span_id": "M3.1",
                "speaker": "ArchDoc",
                "timestamp": "2026-08-03T09:00:00Z",
                "full_text": "设计规范要求 failover_timeout=30s。",
            },
            {
                "span_id": "M6.1",
                "speaker": "User",
                "timestamp": "2026-08-04T09:00:00Z",
                "full_text": "这段背景闲聊不该在 context_only=True 时展开成大段原文。",
            },
            {
                "span_id": "M8.1",
                "speaker": "User",
                "timestamp": "",
                "full_text": "这条旧导入原文没有自带时间戳。",
            },
        ],
        "conflict_pairs": [["N3", "N7"]],
    }

    # top_k=4 keeps ALL 4 SBs despite 2 standing blocks; N3 (z=2.1) is pulled via N7 conflict pair
    res = render_evidence_for_llm(payload, top_k=4)
    assert res.stats["standing_count"] == 2
    assert res.stats["conflict_sb_count"] == 2
    assert res.stats["history_sb_count"] == 2
    assert res.text.index("[STANDING]") < res.text.index("[CONFLICT]") < res.text.index("[HISTORY]")
    conflict_sec = res.sections["CONFLICT"]
    hist = res.sections["HISTORY"]
    # Contradicting peers render side-by-side chronologically in [CONFLICT] without duplication
    assert conflict_sec.index("(N3)") < conflict_sec.index("(N7)")
    assert "failover_timeout=30s" in conflict_sec
    assert "failover_timeout=10s" in conflict_sec
    assert "(N3)" not in hist and "(N7)" not in hist
    # Non-conflicting SBs stay in clean chronological order in [HISTORY]: N6 (08-04) -> N8 (no ts)
    assert hist.index("(N6)") < hist.index("(N8)")
    # Zero synthetic editorial stamps (`[CONFLICT_WITH:]`, `Conflict Pair`, `[SUPERSEDED]`, etc.)
    assert "[CONFLICT_WITH" not in res.text
    assert "Conflict Pair" not in res.text
    assert "[SUPERSEDED" not in res.text
    assert "[UPDATED_BY" not in res.text
    # Context-only neighbor N6 renders its 1-line SB summary without dumping M6.1 raw chatter
    assert "前序背景讨论：梳理高可用演练范围" in hist
    assert "这段背景闲聊不该在 context_only=True 时展开成大段原文" not in res.text
    # Missing timestamp is never fabricated (LCE §4: 数据没给消息时间时，不编造)
    assert "- (N8) 无时间戳历史导入记录核验" in hist
    assert "    User: 这条旧导入原文没有自带时间戳。 [M8.1]" in hist

    # Abstained=True suppresses everything except [FORGET]
    abs_payload = {
        **payload,
        "abstained": True,
        "forget_tombstones": [
            {
                "global_id": "N99",
                "timestamp": "2026-08-09T10:00:00Z",
                "text": "[FORGET] 已按要求遗忘该敏感配置",
                "target_ids": ["N3"],
            }
        ],
    }
    res_abs = render_evidence_for_llm(abs_payload)
    assert res_abs.abstained is True
    assert list(res_abs.sections) == ["FORGET"]
    assert "已按要求遗忘该敏感配置" in res_abs.text
    assert "failover_timeout" not in res_abs.text
    assert "常驻规则" not in res_abs.text


def test_structured_bundle_and_explicit_host_guard_option() -> None:
    """Supports structured dataclass ReadoutBundle inputs and optional host transport item guard."""
    giant_code = (
        "def deploy_release():\n    commit_sha = 'a1b2c3d4'\n"
        + ("    x = compute_step()\n" * 2600)
        + "    return {'exit_code': 0, 'p99_ms': 14.2}\n"
    )
    assert len(giant_code) > 50000

    bundle = _StubReadoutBundle(
        blocks=[
            _StubBlockObj(
                global_id="N1",
                session_id="s1",
                text="提交部署脚本并验证返回指标",
                timestamp="2026-11-01T10:00:00Z",
                spans=["M1.1"],
                z_score=8.0,
            )
        ],
        spans=[
            _StubSpanObj(
                span_id="M1.1",
                msg_idx=1,
                part_idx=1,
                session_id="s1",
                role="user",
                speaker="User",
                timestamp="2026-11-01T10:00:00Z",
                source_kind="code",
                full_text=giant_code,
            )
        ],
    )

    # 1. Core default (native_unbounded): 100% verbatim even on 50K span
    unbounded = render_evidence_for_llm(bundle)
    assert unbounded.stats["host_guarded_span_count"] == 0
    assert len(unbounded.text) > 50000

    # 2. Explicit host safety limit (e.g. host adapter protecting a 32K buffer)
    guarded = render_evidence_for_llm(
        bundle,
        profile=D4RenderOptions(profile="host_32k_guard", host_max_item_chars=4000),
    )
    assert guarded.stats["host_guarded_span_count"] == 1
    assert len(guarded.text) <= 4100
    assert "a1b2c3d4" in guarded.text
    assert "14.2" in guarded.text
    assert "span_id=M1.1" in guarded.text


def test_quantitative_structural_improvement_vs_t0_detached_dump() -> None:
    """Quantify structural D4 gains over T0's scrambled summary-top / detached-span-bottom dump."""
    # 6 chronological events retrieved in scrambled z_score order with updates
    events = [
        (
            "N1",
            "2026-07-01T09:00:00Z",
            4.1,
            "立项确定存储引擎选型",
            "M1.1",
            "选定 SQLite WAL，批量刷盘间隔 200ms。",
        ),
        (
            "N2",
            "2026-07-03T11:00:00Z",
            8.9,
            "调整刷盘参数并记录压测吞吐",
            "M2.1",
            "把刷盘间隔改成 50ms，TPS 升至 4200，提交 7f3a91c。",
        ),
        (
            "N3",
            "2026-07-05T14:00:00Z",
            3.8,
            "补充冷备快照压缩算法设置",
            "M3.1",
            "快照改用 zstd level=3，单包体积降至 18MB。",
        ),
        (
            "N4",
            "2026-07-08T16:30:00Z",
            9.4,
            "修复高并发连接泄漏缺陷",
            "M4.1",
            "定位 pool.py L142 未释放游标，补丁 9e0d2b4 清零泄漏。",
        ),
        (
            "N5",
            "2026-07-10T10:15:00Z",
            6.2,
            "上线双机热备心跳探针",
            "M5.1",
            "探针间隔定为 5s，连续 3 次超时触发告警。",
        ),
        (
            "N6",
            "2026-07-12T18:00:00Z",
            7.7,
            "确认最终生产连接数配额",
            "M6.1",
            "最终锁定 max_conns=256，内存水位稳定在 61.5%。",
        ),
    ]
    # Simulate z-descending order + T0 [UPDATED_BY:] pollution + detached spans
    z_sorted = sorted(events, key=lambda e: e[2], reverse=True)
    payload = {
        "summaries": [
            {
                "global_id": gid,
                "timestamp": ts,
                "z_score": z,
                "text": f"{summary} [UPDATED_BY: N6]" if gid == "N1" else summary,
                "spans": [sid],
                "updated_by": ["N6"] if gid == "N1" else [],
            }
            for gid, ts, z, summary, sid, _ in z_sorted
        ],
        "spans": [
            {
                "span_id": sid,
                "speaker": "User",
                "timestamp": ts,
                "full_text": raw_txt,
            }
            for _, ts, _, _, sid, raw_txt in z_sorted
        ],
    }

    # T0 flat `data`: all summaries first (input order), all spans detached at bottom
    t0_lines = [f"sb:{s['global_id']} {s['text']}" for s in payload["summaries"]] + [
        f"span:{sp['span_id']} {sp['full_text']}" for sp in payload["spans"]
    ]
    t0_intervening = []
    for gid, _, _, _, sid, _ in events:
        sb_idx = next(i for i, ln in enumerate(t0_lines) if f"sb:{gid}" in ln)
        sp_idx = next(i for i, ln in enumerate(t0_lines) if f"span:{sid}" in ln)
        t0_intervening.append(sp_idx - sb_idx - 1)
    assert min(t0_intervening) >= 5

    # D4 rendered representation
    d4 = render_evidence_for_llm(payload)
    d4_lines = [ln for ln in d4.sections["HISTORY"].splitlines() if ln.strip() != "[HISTORY]"]

    # Every SB summary at line 2*k is IMMEDIATELY followed by its bound span (distance == 0)
    d4_intervening = []
    observed_gids = []
    for gid, _, _, _, sid, _ in events:
        sb_idx = next(i for i, ln in enumerate(d4_lines) if f"({gid})" in ln)
        sp_idx = next(i for i, ln in enumerate(d4_lines) if f"[{sid}]" in ln)
        d4_intervening.append(sp_idx - sb_idx - 1)
        observed_gids.append((sb_idx, gid))

    assert d4_intervening == [0, 0, 0, 0, 0, 0]
    assert [g for _, g in sorted(observed_gids)] == ["N1", "N2", "N3", "N4", "N5", "N6"]
    assert "[UPDATED_BY:" not in d4.text


def test_wave4_m3_non_generic_human_and_persona_speaker_preservation() -> None:
    """Wave-4 [M3] (`LCE_FROZEN.md` §5): Non-generic human participant & assistant persona names
    are preserved in span headers across [STANDING], [HISTORY], and [HOT_TAIL] (including `name`/
    `author`/`meta.speaker` fallbacks), while generic `User`/`Assistant` remain clean."""
    assert format_speaker_header("User", "user") == "User"
    assert format_speaker_header("Assistant", "assistant") == "Assistant"
    assert format_speaker_header("OpsLead", "") == "OpsLead"
    assert format_speaker_header("陈默", "user") == "User (陈默)"
    assert format_speaker_header("Nova", "assistant") == "Assistant (Nova)"

    payload = {
        "abstained": False,
        "standing_blocks": [
            {
                "global_id": "N1",
                "timestamp": "2026-06-10T09:00:00Z",
                "text": "用户约定门店采取线上优先、实体托底策略",
                "spans": [
                    {
                        "span_id": "M1.1",
                        "role": "user",
                        "speaker": "陈默",
                        "timestamp": "2026-06-10T09:00:00Z",
                        "full_text": "我们线下实体店绝不彻底关门，改成线上接单优先、门店体验托底。",
                    }
                ],
            }
        ],
        "summaries": [
            {
                "global_id": "N2",
                "timestamp": "2026-07-05T14:00:00Z",
                "text": "参与者讨论门店履约分工",
                "spans": ["M2.1", "M2.2"],
                "z_score": 6.4,
            }
        ],
        "spans": [
            {
                "span_id": "M2.1",
                "msg_idx": 2,
                "part_idx": 1,
                "role": "user",
                "speaker": "User",
                "author": "陈默",
                "timestamp": "2026-07-05T14:00:00Z",
                "full_text": "下周开始把同城闪送仓并回老店后厨。",
            },
            {
                "span_id": "M2.2",
                "msg_idx": 2,
                "part_idx": 2,
                "role": "assistant",
                "speaker": "Nova",
                "timestamp": "2026-07-05T14:00:05Z",
                "full_text": "已按线上优先、门店托底更新履约动线。",
            },
        ],
        "hot_tail_spans": [
            {
                "span_id": "M3.1",
                "msg_idx": 3,
                "part_idx": 1,
                "role": "user",
                "meta": {"speaker": "苏晴"},
                "timestamp": "2026-07-06T10:00:00Z",
                "full_text": "周六门店体验区预约已经排满。",
            }
        ],
    }

    res = render_evidence_for_llm(payload)
    hist_sec = res.sections["HISTORY"]
    ht_sec = res.sections["HOT_TAIL"]
    assert "User (陈默): 我们线下实体店绝不彻底关门" in res.sections["STANDING"]
    assert (
        "[2026-07-05T14:00:00Z] User (陈默): 下周开始把同城闪送仓并回老店后厨。 [M2.1]"
        in hist_sec
    )
    assert (
        "[2026-07-05T14:00:05Z] Assistant (Nova): 已按线上优先、门店托底更新履约动线。 [M2.2]"
        in hist_sec
    )
    assert (
        "- [2026-07-06T10:00:00Z] User (苏晴): 周六门店体验区预约已经排满。 [M3.1]" in ht_sec
    )
