"""Unit & 16-step Wave-7 Haystack replay tests for TrueSpan v4.3 Body inline proposals."""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from mr_mem_aml.config import RuntimeConfig
from mr_mem_aml.server import build_truespan_v41_server
from mr_mem_aml.truespan.body_proposal import (
    ADMISSION_PATH_FALLBACK,
    ADMISSION_PATH_FAST,
    ADMISSION_PATH_REPAIRED,
    PIGGYBACK_STATIC_PREFIX_END,
    PROPOSAL_CLOSE_TAG,
    PROPOSAL_OPEN_TAG,
    BodyProposalItem,
    BodySemanticProposal,
    admit_or_fallback,
    build_body_piggyback_instruction,
    estimate_prompt_tokens,
    extract_and_strip_body_proposal,
    proposal_from_compiled_wire,
    split_body_piggyback_instruction,
)
from mr_mem_aml.truespan.contract import lint_sb_text
from mr_mem_aml.truespan.segmenter import Span, presegment_messages
from mr_mem_aml.truespan.service import TrueSpanV41Service


def _http_json(
    url: str,
    payload: dict[str, Any] | None = None,
    *,
    headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    hdrs = {"Accept": "application/json", **(headers or {})}
    data: bytes | None = None
    method = "GET"
    if payload is not None:
        method = "POST"
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        hdrs["Content-Type"] = "application/json; charset=utf-8"
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    with urllib.request.urlopen(req, timeout=15) as resp:
        assert resp.status == 200
        return json.loads(resp.read().decode("utf-8"))


def test_piggyback_instruction_under_350_tokens_and_static_prefix_cache_stable() -> None:
    frontier_a = [
        "N11 [S5 | 2026-09-20 | spans=4/16]: 实盘归档底座 astra_vault 落盘压缩切换为轻量档位",
        "N12 [S5 | 2026-09-21 | spans=3/16]: 夜盘黄金策略疑似停报事故 INC-03 待核查",
    ]
    cands_a = [
        "N1 [S1 | 2026-09-01]: 实盘归档底座 astra_vault 初始契约 parquet_zstd Ed25519",
        "N2 [S1 | 2026-09-01] [standing]: 容器安全常驻死规矩严禁挂载 docker.sock",
        "N3 [S1 | 2026-09-01]: 节点存活监控 pulse_daemon.py 与 heartbeat_db.sqlite",
    ]
    frontier_b = [
        {
            "global_id": "N30",
            "text": "无状态节点存活探针 herd_watch.py 参数防抖调优中",
            "facets": ["节点监控"],
        },
    ]
    cands_b = [
        {"global_id": "N16", "text": "第二代租约心跳服务 lease_beacon.py 架构演进记录"},
        {"global_id": "N8", "text": "检索排序主干 rank_core.py 采用 CSLS 方案基线"},
    ]

    for prof in ("work", "companion"):
        inst_a = build_body_piggyback_instruction(
            prof, frontier_a, cands_a, canonical_facets=["实盘事故", "策略回测复盘"]
        )
        inst_b = build_body_piggyback_instruction(
            prof, frontier_b, cands_b, canonical_facets=["网关排障"]
        )
        assert PIGGYBACK_STATIC_PREFIX_END in inst_a
        assert PIGGYBACK_STATIC_PREFIX_END in inst_b
        head_a, tail_a = split_body_piggyback_instruction(inst_a)
        head_b, tail_b = split_body_piggyback_instruction(inst_b)
        assert head_a == head_b, f"Static prompt-cache prefix drifted for profile={prof}"
        assert tail_a != tail_b
        assert estimate_prompt_tokens(inst_a) < 350
        assert estimate_prompt_tokens(inst_b) < 350
        assert "N11" in tail_a and "N1" in tail_a
        assert "N30" in tail_b and "N16" in tail_b


def test_extract_and_strip_body_proposal_hides_100pct_of_internal_tags() -> None:
    payload_dict = {
        "v": 1,
        "items": [
            {
                "action": "new",
                "anchors": ["user"],
                "text": "确立实盘归档底座 astra_vault 核心落盘与签名契约",
                "facets": ["核心基础设施"],
            }
        ],
    }
    raw_reply = (
        "好的，已经按你的要求把 `astra_vault` 的四项核心契约写入配置了。\n\n"
        f"{PROPOSAL_OPEN_TAG}{json.dumps(payload_dict, ensure_ascii=False)}{PROPOSAL_CLOSE_TAG}"
    )
    ext = extract_and_strip_body_proposal(raw_reply)
    assert ext.present is True
    assert ext.parse_error is None
    assert ext.proposal is not None
    assert ext.proposal.items[0].action == "new"
    assert PROPOSAL_OPEN_TAG not in ext.clean_reply
    assert PROPOSAL_CLOSE_TAG not in ext.clean_reply
    assert "astra_vault" in ext.clean_reply

    # Markdown fenced JSON inside tag
    fenced_reply = (
        "已处理完毕。\n"
        f"{PROPOSAL_OPEN_TAG}\n```json\n{json.dumps(payload_dict, ensure_ascii=False)}\n```\n"
        f"{PROPOSAL_CLOSE_TAG}"
    )
    ext_fenced = extract_and_strip_body_proposal(fenced_reply)
    assert ext_fenced.proposal is not None
    assert ext_fenced.clean_reply == "已处理完毕。"

    # Unclosed trailing tag (e.g. max_tokens truncation): 100% stripped, fail-soft None
    unclosed = (
        "已收到你的修改意见，立刻执行。\n"
        '<mr_mem_proposal>{"v":1,"items":[{"action":"new"'
    )
    ext_unclosed = extract_and_strip_body_proposal(unclosed)
    assert ext_unclosed.present is True
    assert ext_unclosed.proposal is None
    assert ext_unclosed.parse_error == "unclosed_proposal_tag"
    assert "<mr_mem_proposal>" not in ext_unclosed.clean_reply
    assert ext_unclosed.clean_reply == "已收到你的修改意见，立刻执行。"

    # Malformed JSON / duplicate key: stripped 100%, fail-soft None
    bad_json = '正文不受影响。\n<mr_mem_proposal>{"v":1,"v":2}</mr_mem_proposal>'
    ext_bad = extract_and_strip_body_proposal(bad_json)
    assert ext_bad.present is True
    assert ext_bad.proposal is None
    assert ext_bad.parse_error is not None
    assert "<mr_mem_proposal>" not in ext_bad.clean_reply
    assert ext_bad.clean_reply == "正文不受影响。"

    # Plain reply with zero tags stays untouched
    plain = "普通回复不包含任何内部语义标签。"
    ext_plain = extract_and_strip_body_proposal(plain)
    assert ext_plain.present is False
    assert ext_plain.proposal is None
    assert ext_plain.clean_reply == plain


def test_tier1_fast_path_zero_llm_orphan_closure_extend_contradicts_updates_and_512d(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "tier1_fast.sqlite"
    compiler_calls: list[str] = []

    def fail_if_called(prompt: str) -> str:
        compiler_calls.append(prompt)
        raise AssertionError("Online LLM compiler must NOT be called on Tier 1 fast-path")

    svc = TrueSpanV41Service(
        sqlite_path=db_path,
        compile_profile="work",
        compile_fn=fail_if_called,
        compiler_model="gemini-4-hydrogen-low",
    )

    # 1. `new` with anchor `["user"]` + `occurred_at_hint` + `facets`.
    r1 = svc.add(
        {
            "user_id": "work:u1",
            "session_id": "sess_1",
            "messages": [
                {
                    "role": "user",
                    "timestamp": "2026-10-15T10:00:00Z",
                    "content": (
                        "补记一下八月中旬那次网关探针 `gateway_probe.py` 闪断故障，"
                        "帮我查下根因日志。"
                    ),
                },
                {
                    "role": "assistant",
                    "timestamp": "2026-10-15T10:00:20Z",
                    "content": (
                        "定位 `gateway_probe.py` 闪断根因为上游 TLS 证书链过期"
                        "（错误码 ERR_CERT_EXPIRED，重试耗时 420ms）。"
                    ),
                },
            ],
            "inline_proposal": {
                "v": 1,
                "items": [
                    {
                        "action": "new",
                        "anchors": ["user"],
                        "text": (
                            "回溯记录网关探针 `gateway_probe.py` 闪断故障排查，"
                            "定位为上游证书链过期触发重试"
                        ),
                        "facets": ["网关健康探针"],
                        "occurred_at_hint": "2026-08-15",
                    }
                ],
            },
        }
    )
    assert r1["admission_path"] == ADMISSION_PATH_FAST
    assert r1["compiler_used"] == "body_inline"
    assert r1["compiler_llm_calls"] == 0
    assert r1["fallback_reason"] is None
    assert r1["touched_ids"] == ["N1"]
    assert len(compiler_calls) == 0

    n1 = svc.runtime.store.block_by_id["N1"]
    assert n1.occurred_at_hint == "2026-08-15"
    assert n1.facets == ["网关健康探针"]
    # Orphan assistant evidence closure MUST attach assistant reply span M2.1 automatically.
    assert "M2.1" in n1.spans

    # Verify 512-dim float32 vectors persisted cleanly in SQLite
    with sqlite3.connect(str(db_path)) as conn:
        dims = [
            (r[0], r[1])
            for r in conn.execute("SELECT dim, length(vec_f32) FROM embed_vectors;").fetchall()
        ]
    assert dims and all(d == 512 and ln == 512 * 4 for d, ln in dims)

    # 2. `extend` on OPEN_FRONTIER block N1 (0 LLM)
    r2 = svc.add(
        {
            "user_id": "work:u1",
            "session_id": "sess_1",
            "messages": [
                {
                    "role": "user",
                    "timestamp": "2026-10-15T10:10:00Z",
                    "content": "补充检查一下 `gateway_probe.py` 的自动续签定时任务配置。",
                },
                {
                    "role": "assistant",
                    "timestamp": "2026-10-15T10:10:15Z",
                    "content": "核查确认 `cert_renew.timer` 未启用重载钩子，已补充自动热加载。",
                },
            ],
            "inline_proposal": {
                "v": 1,
                "items": [
                    {
                        "action": "extend",
                        "target_id": "N1",
                        "message_indices": [0],
                        "text": (
                            "回溯排查网关探针 `gateway_probe.py` 闪断归因于证书链过期"
                            "并补齐 `cert_renew.timer` 热加载钩子"
                        ),
                        "facets": ["网关健康探针"],
                    }
                ],
            },
        }
    )
    assert r2["admission_path"] == ADMISSION_PATH_FAST
    assert r2["compiler_llm_calls"] == 0
    assert r2["touched_ids"] == ["N2"]
    assert svc.runtime.store.block_by_id["N2"].after == ["N1"]

    # 3. `contradicts` dual-alive conflict against N1 using `quotes` anchor (0 LLM)
    r3 = svc.add(
        {
            "user_id": "work:u1",
            "session_id": "sess_2",
            "messages": [
                {
                    "role": "user",
                    "timestamp": "2026-10-18T11:00:00Z",
                    "content": (
                        "运维组另一份审计报告称 `gateway_probe.py` 当天证书正常，"
                        "真正瓶颈是下游连接池耗尽，目前两边说法互相冲突还没定论。"
                    ),
                },
                {
                    "role": "assistant",
                    "timestamp": "2026-10-18T11:00:10Z",
                    "content": (
                        "已记录该份与证书过期结论相互冲突的连接池耗尽审计报告，"
                        "双方保留待核验。"
                    ),
                },
            ],
            "inline_proposal": {
                "v": 1,
                "items": [
                    {
                        "action": "contradicts",
                        "target_id": "N1",
                        "quotes": ["真正瓶颈是下游连接池耗尽"],
                        "text": (
                            "运维组审计报告指称 `gateway_probe.py` 故障根因为下游连接池耗尽"
                            "而非证书过期，与既有归因未决冲突"
                        ),
                    }
                ],
            },
        }
    )
    assert r3["admission_path"] == ADMISSION_PATH_FAST
    assert r3["compiler_llm_calls"] == 0
    assert r3["touched_ids"] == ["N3"]
    assert "N1" in svc.runtime.store.block_by_id["N3"].contradicts
    assert "N3" in svc.runtime.store.block_by_id["N1"].contradicted_by

    s_res = svc.search(
        {"query": "gateway_probe.py 连接池耗尽 证书过期", "small_corpus_min_cos": 0.1}
    )
    assert ["N1", "N3"] in s_res["conflict_pairs"]

    # 4. `updates` superseding N3 (0 LLM)
    r4 = svc.add(
        {
            "user_id": "work:u1",
            "session_id": "sess_3",
            "messages": [
                {
                    "role": "user",
                    "timestamp": "2026-10-20T09:00:00Z",
                    "content": (
                        "最终抓包定论了：把连接池耗尽的猜想正式订正改用证书监控告警为主，"
                        "并锁定 `cert_watchdog.py` 巡检策略。"
                    ),
                },
                {
                    "role": "assistant",
                    "timestamp": "2026-10-20T09:00:15Z",
                    "content": (
                        "已用抓包定论更新替代连接池耗尽猜想，并锁定 `cert_watchdog.py` 巡检策略。"
                    ),
                },
            ],
            "inline_proposal": {
                "v": 1,
                "items": [
                    {
                        "action": "updates",
                        "target_id": "N3",
                        "anchors": ["user"],
                        "text": (
                            "最终抓包订正并取代连接池耗尽猜想，"
                            "确立以 `cert_watchdog.py` 证书监控巡检为核心防线"
                        ),
                        "standing": True,
                    }
                ],
            },
        }
    )
    assert r4["admission_path"] == ADMISSION_PATH_FAST
    assert r4["compiler_llm_calls"] == 0
    assert "N3" in svc.runtime.store.block_by_id["N4"].updates
    assert len(compiler_calls) == 0

    integrity = svc.repo.verify_integrity()
    assert all(v == 0 for v in integrity.values())
    svc.close()


def test_tier2_auto_repair_unwraps_markdown_fences_without_destructive_numeric_rewriting(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "tier2_repair.sqlite"
    compiler_calls: list[str] = []

    def fail_if_called(prompt: str) -> str:
        compiler_calls.append(prompt)
        raise AssertionError(
            "Online LLM compiler must NOT be called on Tier 1/Tier 2 zero-LLM paths"
        )

    svc = TrueSpanV41Service(
        sqlite_path=db_path,
        compile_profile="work",
        compile_fn=fail_if_called,
        compiler_model="gemini-4-hydrogen-low",
    )

    # 1. Clean proposal with version/file/line/metric anchors passes Tier 1 (0 rewriting)
    res_fast = svc.add(
        {
            "user_id": "work:u1",
            "session_id": "sess_repair",
            "messages": [
                {
                    "role": "user",
                    "timestamp": "2026-10-22T14:00:00Z",
                    "content": (
                        "复盘回测 BT-01：`gap_hunter_v1` 在 `signal_filter.py` L746 处"
                        "夏普只有 0.42，延迟 450ms。"
                    ),
                },
                {
                    "role": "assistant",
                    "timestamp": "2026-10-22T14:00:10Z",
                    "content": (
                        "已记录 `gap_hunter_v1`（`signal_filter.py` L746，夏普 0.42，"
                        "延迟 450ms）的失败归因。"
                    ),
                },
            ],
            "inline_proposal": {
                "v": 1,
                "items": [
                    {
                        "action": "new",
                        "anchors": ["user"],
                        "text": (
                            "复盘量化策略 `gap_hunter_v1` 在 `signal_filter.py` L746 处"
                            "样本外夏普仅 0.42 且耗时 450ms 的失败归因"
                        ),
                        "facets": ["策略回测复盘"],
                    }
                ],
            },
        }
    )
    assert res_fast["admission_path"] == ADMISSION_PATH_FAST
    assert res_fast["compiler_used"] == "body_inline"
    assert res_fast["compiler_llm_calls"] == 0
    blk1 = svc.runtime.store.block_by_id["N1"]
    assert "gap_hunter_v1" in blk1.text and "signal_filter.py" in blk1.text
    assert "L746" in blk1.text and "0.42" in blk1.text and "450ms" in blk1.text
    assert all(w not in blk1.text for w in ("实测数值", "实测指标", "对应代码处"))

    # 2. Markdown code-fence slip triggers Tier 2 non-destructive repair (0 LLM, anchors intact)
    res = svc.add(
        {
            "user_id": "work:u1",
            "session_id": "sess_repair",
            "messages": [
                {
                    "role": "user",
                    "timestamp": "2026-10-22T14:15:00Z",
                    "content": "补充排查 `gateway_router.py` v0.4.6 超时 320ms 抖动原因。",
                },
                {
                    "role": "assistant",
                    "timestamp": "2026-10-22T14:15:10Z",
                    "content": "已记录 `gateway_router.py` v0.4.6 超时 320ms 抖动排查结论。",
                },
            ],
            "inline_proposal": {
                "v": 1,
                "items": [
                    {
                        "action": "new",
                        "anchors": ["user"],
                        "text": "```text\n排查 gateway_router.py v0.4.6 超时 320ms 抖动原因\n```",
                    }
                ],
            },
        }
    )
    assert res["admission_path"] == ADMISSION_PATH_REPAIRED
    assert res["compiler_used"] == "body_inline"
    assert res["compiler_llm_calls"] == 0
    assert res["repaired_block_ids"] == ["B1"]
    assert len(compiler_calls) == 0

    blk = svc.runtime.store.block_by_id["N2"]
    assert "```" not in blk.text
    assert "gateway_router.py" in blk.text
    assert "v0.4.6" in blk.text
    assert "320ms" in blk.text
    assert lint_sb_text(blk.text, domain="rd", expect_cjk=True) == []

    telem = svc.proposal_telemetry()
    assert telem["body_inline_zero_llm"] == 1
    assert telem["body_inline_repaired_zero_llm"] == 1
    assert telem["compiler_llm_calls"] == 0
    assert all(v == 0 for v in svc.repo.verify_integrity().values())
    svc.close()


def test_tier3_fail_safe_compiler_fallback_guards_and_telemetry(tmp_path: Path) -> None:
    db_path = tmp_path / "tier3_fallback.sqlite"
    fallback_prompts: list[str] = []

    def fake_online_compiler(prompt: str) -> str:
        fallback_prompts.append(prompt)
        win_sec = prompt.split("## WINDOW_SPANS", 1)[1]
        sids = re.findall(r"\[(M\d+\.\d+)\s*\|", win_sec)
        assert sids, "Expected spans in WINDOW_SPANS"
        return (
            "ANALYSIS:\n"
            f"{', '.join(sids)} -> B1 | fallback online compiler commit\n\n"
            "JSON:\n"
            '[{"id": "B1", "text": "在线微窗编译器兜底记录当前轮次架构参数与状态变更实证", '
            '"standing": false, "facets": [], "after": [], "updates": [], '
            '"forgets": [], "contradicts": []}]'
        )

    svc = TrueSpanV41Service(
        sqlite_path=db_path,
        compile_profile="work",
        compile_fn=fake_online_compiler,
        compiler_model="gemini-4-hydrogen-low",
    )

    # Case A: No inline_proposal supplied -> seamless fallback (1 LLM call)
    r_none = svc.add(
        {
            "user_id": "work:u1",
            "session_id": "s_fb",
            "messages": [
                {"role": "user", "content": "先确立默认队列采用 `wal_queue.py` 单写者模式。"},
                {"role": "assistant", "content": "已确立 `wal_queue.py` 单写者模式。"},
            ],
        }
    )
    assert r_none["admission_path"] == ADMISSION_PATH_FALLBACK
    assert r_none["compiler_used"] == "online_llm"
    assert r_none["compiler_llm_calls"] == 1
    assert r_none["fallback_reason"] == "no_inline_proposal"
    assert r_none["touched_ids"] == ["N1"]

    # Case B: Malicious / lazy NOOP on a turn containing mandatory commit verb ("改成")
    r_lazy_noop = svc.add(
        {
            "user_id": "work:u1",
            "session_id": "s_fb",
            "messages": [
                {
                    "role": "user",
                    "content": "把实盘归档底座 `astra_vault` 压缩格式正式改成 `zstd_fast` 档位！",
                },
                {
                    "role": "assistant",
                    "content": "已将 `astra_vault` 压缩格式切换为 `zstd_fast`。",
                },
            ],
            "inline_proposal": {"action": "noop"},
        }
    )
    assert r_lazy_noop["admission_path"] == ADMISSION_PATH_FALLBACK
    assert r_lazy_noop["compiler_llm_calls"] == 1
    assert r_lazy_noop["fallback_reason"] == "noop_forbidden_commit_violation"
    assert len(r_lazy_noop["touched_ids"]) == 1  # Zero data lost

    # Case C: Referencing nonexistent historical block N999
    r_bad_ref = svc.add(
        {
            "user_id": "work:u1",
            "session_id": "s_fb",
            "messages": [
                {"role": "user", "content": "把监控心跳超时策略更新为三次连续失败再摘流。"},
                {"role": "assistant", "content": "已更新监控心跳超时摘流防抖策略。"},
            ],
            "inline_proposal": {
                "v": 1,
                "items": [
                    {
                        "action": "updates",
                        "target_id": "N999",
                        "anchors": ["user"],
                        "text": "将监控心跳超时策略更新为连续失败三次后再触发节点摘流",
                    }
                ],
            },
        }
    )
    assert r_bad_ref["admission_path"] == ADMISSION_PATH_FALLBACK
    assert r_bad_ref["compiler_llm_calls"] == 1
    assert r_bad_ref["fallback_reason"] == "unknown_prior_sb_reference"

    # Case D: Simultaneous updates + contradicts collision on N1
    r_collision = svc.add(
        {
            "user_id": "work:u1",
            "session_id": "s_fb",
            "messages": [
                {"role": "user", "content": "我对 `wal_queue.py` 队列策略既想更新又觉得冲突。"},
                {"role": "assistant", "content": "收到，请确认取代还是保留双活冲突。"},
            ],
            "inline_proposal": {
                "v": 1,
                "items": [
                    {
                        "action": "new",
                        "anchors": ["user"],
                        "text": "评估 `wal_queue.py` 写队列并发策略的取代与冲突边界",
                        "updates": ["N1"],
                        "contradicts": ["N1"],
                    }
                ],
            },
        }
    )
    assert r_collision["admission_path"] == ADMISSION_PATH_FALLBACK
    assert r_collision["fallback_reason"] == "updates_contradicts_collision"

    # Case E: `allows_state_mutation` general curiosity question trying `updates`
    r_curiosity = svc.add(
        {
            "user_id": "work:u1",
            "session_id": "s_fb",
            "messages": [
                {"role": "user", "content": "Why do people prefer WAL queues over mutex locks?"},
                {
                    "role": "assistant",
                    "content": "WAL queues reduce contention between readers and writers.",
                },
            ],
            "inline_proposal": {
                "v": 1,
                "items": [
                    {
                        "action": "updates",
                        "target_id": "N1",
                        "anchors": ["user"],
                        "text": (
                            "General technical question asking why people prefer WAL queues"
                        ),
                    }
                ],
            },
        }
    )
    assert r_curiosity["admission_path"] == ADMISSION_PATH_FALLBACK
    assert r_curiosity["fallback_reason"] == "state_mutation_guard_violation"

    # Case F: Rolled-over block outside `open_frontier_ids`, self-loop, and pasted_external shield
    dummy_spans = presegment_messages(
        [{"session_id": "s_fb", "role": "user", "content": "继续推进下一阶段压力测试与校验。"}]
    )
    rolled_adm = admit_or_fallback(
        {
            "v": 1,
            "items": [
                {
                    "action": "extend",
                    "target_id": "N1",
                    "anchors": ["user"],
                    "text": "试图原地扩展已经封口滚出前沿区的历史块记录",
                }
            ],
        },
        dummy_spans,
        prior_step_ids={"N1"},
        open_frontier_ids=set(),
        compile_profile="work",
    )
    assert rolled_adm.admitted is True
    assert rolled_adm.compiled_sbs[0].op == "new"
    assert rolled_adm.compiled_sbs[0].after == ["N1"]

    self_loop_adm = admit_or_fallback(
        {
            "v": 1,
            "items": [
                {
                    "action": "extend",
                    "target_id": "N1",
                    "anchors": ["user"],
                    "after": ["N1"],
                    "text": "在前沿块原地扩展时错误添加指向自身的自环边",
                }
            ],
        },
        dummy_spans,
        prior_step_ids={"N1"},
        open_frontier_ids={"N1"},
        compile_profile="work",
    )
    assert self_loop_adm.admitted is False
    assert self_loop_adm.fallback_reason == "self_loop_edge_violation"

    pasted_spans = presegment_messages(
        [
            {
                "session_id": "s_fb",
                "role": "user",
                "content": (
                    "> 第三方帖子宣称默认超时统一改成短连接模式\n"
                    "> 建议所有服务立即废弃旧连接池架构"
                ),
            }
        ]
    )
    pasted_adm = admit_or_fallback(
        {
            "v": 1,
            "items": [
                {
                    "action": "updates",
                    "target_id": "N1",
                    "anchors": ["user"],
                    "text": "外部转发帖子建议立即废弃旧连接池并改为无状态短连接",
                }
            ],
        },
        pasted_spans,
        prior_step_ids={"N1"},
        compile_profile="work",
    )
    assert pasted_adm.admitted is False
    assert pasted_adm.fallback_reason == "state_mutation_guard_violation"

    telem = svc.health()["proposal_telemetry"]
    assert telem["compiler_fallback"] == 5
    assert telem["compiler_llm_calls"] == 5
    assert telem["fallback_reasons"]["no_inline_proposal"] == 1
    assert telem["fallback_reasons"]["noop_forbidden_commit_violation"] == 1
    assert telem["fallback_reasons"]["unknown_prior_sb_reference"] == 1
    assert telem["fallback_reasons"]["updates_contradicts_collision"] == 1
    assert telem["fallback_reasons"]["state_mutation_guard_violation"] == 1
    assert all(v == 0 for v in svc.repo.verify_integrity().values())
    svc.close()


def test_forgets_physical_sealing_zero_leakage_and_self_forgets(tmp_path: Path) -> None:
    db_path = tmp_path / "forgets_seal.sqlite"
    svc = TrueSpanV41Service(
        sqlite_path=db_path,
        compile_profile="work",
        compile_fn=lambda _p: (_ for _ in ()).throw(AssertionError("Must stay 0-LLM")),
    )

    # 1. Admit false-alarm incident N1 via fast-path
    r1 = svc.add(
        {
            "user_id": "work:u1",
            "session_id": "s_fgt",
            "messages": [
                {
                    "role": "user",
                    "timestamp": "2026-09-23T21:00:00Z",
                    "content": "顺便记一下夜盘黄金策略疑似停报事故 INC-03（phantom_gold_halt）。",
                },
                {
                    "role": "assistant",
                    "timestamp": "2026-09-23T21:00:10Z",
                    "content": "已登记夜盘黄金停报事故 INC-03（phantom_gold_halt）。",
                },
            ],
            "inline_proposal": {
                "v": 1,
                "items": [
                    {
                        "action": "new",
                        "anchors": ["user"],
                        "text": "记录夜盘黄金策略疑似停报事故 `INC-03` 与关联异常现象待核查",
                        "facets": ["实盘事故"],
                    }
                ],
            },
        }
    )
    assert r1["admission_path"] == ADMISSION_PATH_FAST
    assert r1["touched_ids"] == ["N1"]

    # 2. Retract N1 via `action="forgets"` (0 LLM) — seals both user + assistant spans
    r2 = svc.add(
        {
            "user_id": "work:u1",
            "session_id": "s_fgt",
            "messages": [
                {
                    "role": "user",
                    "timestamp": "2026-09-25T10:15:00Z",
                    "content": "把夜盘黄金停报 INC-03（phantom_gold_halt）乌龙误报彻底删掉遗忘！",
                },
                {
                    "role": "assistant",
                    "timestamp": "2026-09-25T10:15:10Z",
                    "content": "已彻底封存并遗忘误报 INC-03（phantom_gold_halt）。",
                },
            ],
            "inline_proposal": {
                "v": 1,
                "items": [
                    {
                        "action": "forgets",
                        "target_id": "N1",
                        "text": "核实夜盘黄金停报 `INC-03` 实为模拟网演练误报，彻底删除遗忘",
                    }
                ],
            },
        }
    )
    assert r2["admission_path"] == ADMISSION_PATH_FAST
    assert r2["compiler_llm_calls"] == 0

    # 3. Same-turn `forgets: ["SELF"]` mention + retraction (0 LLM)
    r3 = svc.add(
        {
            "user_id": "work:u1",
            "session_id": "s_fgt",
            "messages": [
                {
                    "role": "user",
                    "timestamp": "2026-09-26T08:00:00Z",
                    "content": "原本想记临时口令 temp_self_erase_xyz，立刻作废删掉别记入记忆。",
                },
                {
                    "role": "assistant",
                    "timestamp": "2026-09-26T08:00:05Z",
                    "content": "好的，已立即作废封存该条临时口令记录。",
                },
            ],
            "inline_proposal": {
                "v": 1,
                "items": [
                    {
                        "action": "forgets",
                        "target_id": "SELF",
                        "text": "同轮提及并立即作废撤回临时口令记录并物理封存",
                    }
                ],
            },
        }
    )
    assert r3["admission_path"] == ADMISSION_PATH_FAST

    # Search MUST return ZERO summaries and ZERO spans for both forgotten secrets
    s_inc03 = svc.search({"query": "phantom_gold_halt INC-03", "small_corpus_min_cos": 0.05})
    assert s_inc03["summaries"] == []
    assert s_inc03["spans"] == []

    s_self = svc.search({"query": "temp_self_erase_xyz 临时口令", "small_corpus_min_cos": 0.05})
    assert s_self["summaries"] == []
    assert s_self["spans"] == []

    # Verify SQLite is_sealed = 1 on all 6 spans and all 5 SQL invariants == 0
    with sqlite3.connect(str(db_path)) as conn:
        unsealed = conn.execute("SELECT COUNT(*) FROM spans WHERE is_sealed = 0;").fetchone()[0]
    assert unsealed == 0
    assert all(v == 0 for v in svc.repo.verify_integrity().values())
    svc.close()


def test_window_sha256_crash_replay_idempotency_across_restart(tmp_path: Path) -> None:
    db_path = tmp_path / "idem_replay.sqlite"
    llm_calls = 0

    def counting_compiler(_p: str) -> str:
        nonlocal llm_calls
        llm_calls += 1
        raise AssertionError("Should never be invoked on fast-path or idempotent replay")

    payload = {
        "request_id": "req-idem-001",
        "user_id": "work:u1",
        "session_id": "sess_idem",
        "messages": [
            {
                "role": "user",
                "timestamp": "2026-10-01T09:00:00Z",
                "content": "锁定容器安全常驻规矩：所有业务容器严禁挂载 `/var/run/docker.sock`。",
            },
            {
                "role": "assistant",
                "timestamp": "2026-10-01T09:00:05Z",
                "content": "已写入容器准入安全常驻规则，禁止挂载 `/var/run/docker.sock`。",
            },
        ],
        "inline_proposal": {
            "v": 1,
            "items": [
                {
                    "action": "new",
                    "anchors": ["user"],
                    "text": "确立集群容器安全常驻死规矩：业务容器严禁挂载 `/var/run/docker.sock`",
                    "standing": True,
                }
            ],
        },
    }

    svc1 = TrueSpanV41Service(
        sqlite_path=db_path, compile_profile="work", compile_fn=counting_compiler
    )
    r1 = svc1.add(payload)
    assert r1["status"] == "committed"
    assert r1["idempotent_hit"] is False
    assert r1["admission_path"] == ADMISSION_PATH_FAST
    assert r1["compiler_llm_calls"] == 0

    # Immediate replay (with proposal)
    r2 = svc1.add(payload)
    assert r2["status"] == "duplicate_replayed"
    assert r2["idempotent_hit"] is True
    assert r2["admission_path"] == "idempotent_replay"
    assert r2["window_sha256"] == r1["window_sha256"]
    assert r2["touched_ids"] == r1["touched_ids"]
    assert r2["compiler_llm_calls"] == 0

    # Replay WITHOUT inline_proposal (simulating crash retry dropping proposal envelope)
    payload_no_prop = {k: v for k, v in payload.items() if k != "inline_proposal"}
    r3 = svc1.add(payload_no_prop)
    assert r3["status"] == "duplicate_replayed"
    assert r3["idempotent_hit"] is True
    assert r3["window_sha256"] == r1["window_sha256"]
    svc1.close()

    # Restart from SQLite WAL: zero re-encode calls + idempotency still hits
    svc2 = TrueSpanV41Service(
        sqlite_path=db_path, compile_profile="work", compile_fn=counting_compiler
    )
    assert svc2.health()["startup_encode_calls"] == 0
    r4 = svc2.add(payload)
    assert r4["status"] == "duplicate_replayed"
    assert r4["idempotent_hit"] is True
    assert r4["window_sha256"] == r1["window_sha256"]
    assert len(svc2.runtime.store.blocks) == 1
    assert len(svc2.runtime.store.spans) == 2
    assert llm_calls == 0
    assert all(v == 0 for v in svc2.repo.verify_integrity().values())
    svc2.close()


def test_http_v1_memory_inline_proposal_fast_path_and_preturn_context(tmp_path: Path) -> None:
    db_path = tmp_path / "http_v43.sqlite"
    svc = TrueSpanV41Service(
        sqlite_path=db_path,
        compile_profile="work",
        compile_fn=lambda _p: (_ for _ in ()).throw(AssertionError("0-LLM expected")),
    )
    cfg = RuntimeConfig(
        data_dir=tmp_path / "data",
        compiler={"type": "command", "argv": ["true"]},
        host="127.0.0.1",
        port=0,
        engine_mode="truespan_v41",
        sqlite_path=str(db_path),
        compile_profile="work",
    )
    server, _ = build_truespan_v41_server(cfg, service=svc)
    port = server.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        # Turn 1 pre-turn on empty store still returns <350-token piggyback instruction
        pre1 = _http_json(
            f"{base_url}/v1/memory/search",
            {
                "user_id": "work:u1",
                "session_id": "sess_http",
                "query": "初始化 astra_vault 契约",
                "include_proposal_context": True,
            },
        )
        assert pre1["open_frontier"] == []
        assert pre1["wakeup_candidates"] == []
        assert estimate_prompt_tokens(pre1["body_piggyback_instruction"]) < 350

        # Turn 1 post-turn with inline_proposal -> 0 LLM fast-path
        add1 = _http_json(
            f"{base_url}/v1/memory/add",
            {
                "request_id": "http-turn-1",
                "user_id": "work:u1",
                "session_id": "sess_http",
                "messages": [
                    {
                        "role": "user",
                        "timestamp": "2026-09-01T09:30:00Z",
                        "content": (
                            "把实盘归档底座 `astra_vault` 定死："
                            "格式 `parquet_zstd`，签名 `Ed25519`。"
                        ),
                    },
                    {
                        "role": "assistant",
                        "timestamp": "2026-09-01T09:30:10Z",
                        "content": "已生成 `astra_vault.toml` 初始配置（`parquet_zstd`）。",
                    },
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "new",
                            "anchors": ["user"],
                            "text": (
                                "确立实盘归档底座 `astra_vault` 契约："
                                "采用 `parquet_zstd` 落盘与 `Ed25519` 签名"
                            ),
                        }
                    ],
                },
            },
        )
        assert add1["admission_path"] == ADMISSION_PATH_FAST
        assert add1["compiler_llm_calls"] == 0
        assert add1["touched_ids"] == ["N1"]

        # Turn 2 pre-turn pulls N1 into `open_frontier` with identical static prefix
        pre2 = _http_json(
            f"{base_url}/v1/memory/search",
            {
                "user_id": "work:u1",
                "session_id": "sess_http",
                "query": "调整 astra_vault 压缩配置",
                "include_proposal_context": True,
            },
        )
        assert any(f["global_id"] == "N1" for f in pre2["open_frontier"])
        assert pre2["body_piggyback_static_prefix"] == pre1["body_piggyback_static_prefix"]
        assert estimate_prompt_tokens(pre2["body_piggyback_instruction"]) < 350

        health = _http_json(f"{base_url}/health")
        assert health["proposal_telemetry"]["body_inline_zero_llm"] == 1
        assert health["proposal_telemetry"]["compiler_llm_calls"] == 0
    finally:
        server.shutdown()
        server.server_close()
        svc.close()


def _build_wave7_16_step_self_contained_stream() -> list[dict[str, Any]]:
    """Self-contained 16-step Wave-7 Haystack micro-window stream covering all 3 tiers."""
    return [
        # Step 1: Initial contracts + INC-01 (Tier 1)
        {
            "step": 1,
            "session_id": "S1",
            "expected_path": ADMISSION_PATH_FAST,
            "messages": [
                {
                    "role": "user",
                    "timestamp": "2026-09-01T09:30:00Z",
                    "content": (
                        "把实盘归档底座 `astra_vault` 定死：格式 `parquet_zstd`，"
                        "通信 `/run/astra/vault.sock`，签名 `Ed25519`，冷备 Cloudflare `R2`。"
                    ),
                },
                {
                    "role": "assistant",
                    "timestamp": "2026-09-01T09:30:15Z",
                    "content": "已生成 `astra_vault.toml` 初始配置并通过 42 项序列化检查。",
                },
                {
                    "role": "user",
                    "timestamp": "2026-09-01T14:20:00Z",
                    "content": (
                        "顺便记一下港股早盘实盘事故 INC-01：`hk_quote_feed` 因 "
                        "`ring_buffer` 阻塞互斥锁丢包，已改无锁环形缓冲区。"
                    ),
                },
                {
                    "role": "assistant",
                    "timestamp": "2026-09-01T14:20:15Z",
                    "content": "已记录 INC-01 `hk_quote_feed` 无锁环形缓冲区修复并通过压测。",
                },
            ],
            "proposal": {
                "v": 1,
                "items": [
                    {
                        "action": "new",
                        "message_indices": [0],
                        "text": (
                            "确立归档底座 `astra_vault` 初始契约：`parquet_zstd` 落盘、"
                            "`/run/astra/vault.sock`、`Ed25519` 签名与 Cloudflare `R2` 冷备"
                        ),
                    },
                    {
                        "action": "new",
                        "message_indices": [2],
                        "text": (
                            "港股早盘实盘事故 `INC-01`：`hk_quote_feed` 因 `ring_buffer` "
                            "互斥锁丢包，已切换无锁覆盖环形缓冲区修复"
                        ),
                        "facets": ["实盘事故"],
                    },
                ],
            },
        },
        # Step 2: Routine all-green ops check -> NOOP (Tier 1)
        {
            "step": 2,
            "session_id": "S2",
            "expected_path": ADMISSION_PATH_FAST,
            "messages": [
                {
                    "role": "user",
                    "timestamp": "2026-09-04T09:05:00Z",
                    "content": "早盘前例行巡检一下 `astra_vault` 昨晚冷备上传有没有积压或报错？",
                },
                {
                    "role": "assistant",
                    "timestamp": "2026-09-04T09:05:10Z",
                    "content": "全部绿灯通过，零积压零报错，配置未发生任何变动。",
                },
            ],
            "proposal": {"action": "noop"},
        },
        # Step 3: Node monitor pulse_daemon.py + INC-02 (Tier 1)
        {
            "step": 3,
            "session_id": "S3",
            "expected_path": ADMISSION_PATH_FAST,
            "messages": [
                {
                    "role": "user",
                    "timestamp": "2026-09-08T10:00:00Z",
                    "content": (
                        "上线节点存活监控 `pulse_daemon.py`，"
                        "定时往共享库 `heartbeat_db.sqlite` 刷存活心跳。"
                    ),
                },
                {
                    "role": "assistant",
                    "timestamp": "2026-09-08T10:00:10Z",
                    "content": "`pulse_daemon.py` 与 `heartbeat_db.sqlite` 已部署上线。",
                },
                {
                    "role": "user",
                    "timestamp": "2026-09-08T15:30:00Z",
                    "content": (
                        "另外记第二起实盘事故 INC-02：美股夜盘路由 `us_order_router` "
                        "遭遇连接池泄漏，已加空闲超时回收。"
                    ),
                },
                {
                    "role": "assistant",
                    "timestamp": "2026-09-08T15:30:10Z",
                    "content": "已归档实盘事故 INC-02 与 `us_order_router` 连接池空闲回收补丁。",
                },
            ],
            "proposal": {
                "v": 1,
                "items": [
                    {
                        "action": "new",
                        "message_indices": [0],
                        "text": (
                            "部署第一代节点存活监控 `pulse_daemon.py`，"
                            "定时向共享库 `heartbeat_db.sqlite` 写入节点心跳"
                        ),
                    },
                    {
                        "action": "new",
                        "message_indices": [2],
                        "text": (
                            "美股夜盘实盘事故 `INC-02`：`us_order_router` 连接池泄漏，"
                            "已补充空闲连接超时回收机制修复"
                        ),
                        "facets": ["实盘事故"],
                    },
                ],
            },
        },
        # Step 4: Routine all-green check -> NOOP (Tier 1)
        {
            "step": 4,
            "session_id": "S4",
            "expected_path": ADMISSION_PATH_FAST,
            "messages": [
                {
                    "role": "user",
                    "timestamp": "2026-09-12T09:10:00Z",
                    "content": "周度例行核对一下风控守卫进程状态，不改动任何参数配置。",
                },
                {
                    "role": "assistant",
                    "timestamp": "2026-09-12T09:10:08Z",
                    "content": "巡检全绿，所有风控阈值与上周完全一致。",
                },
            ],
            "proposal": {"action": "noop"},
        },
        # Step 5: Update astra_vault (N1) + false-alarm INC-03 (N6) + BT-01 (N7) (Tier 1)
        {
            "step": 5,
            "session_id": "S5",
            "expected_path": ADMISSION_PATH_FAST,
            "messages": [
                {
                    "role": "user",
                    "timestamp": "2026-09-20T11:00:00Z",
                    "content": (
                        "`astra_vault` 压缩占 CPU 偏高，把落盘格式改成 `parquet_lz4`，"
                        "其余三项契约一字不动。"
                    ),
                },
                {
                    "role": "assistant",
                    "timestamp": "2026-09-20T11:00:12Z",
                    "content": "已将 `astra_vault` 落盘压缩更新为 `parquet_lz4`，其余契约不变。",
                },
                {
                    "role": "user",
                    "timestamp": "2026-09-23T21:00:00Z",
                    "content": (
                        "顺便记一起疑似夜盘黄金停报事故 INC-03（drill_gold_halt_phantom），"
                        "稍后再复核。"
                    ),
                },
                {
                    "role": "assistant",
                    "timestamp": "2026-09-23T21:00:10Z",
                    "content": "已暂记疑似夜盘黄金停报 INC-03（drill_gold_halt_phantom）。",
                },
                {
                    "role": "user",
                    "timestamp": "2026-09-24T10:00:00Z",
                    "content": (
                        "另外记一份回测复盘 BT-01：科创板跳空策略 `gap_hunter_v1` "
                        "没过滤巨量假突破导致失效。"
                    ),
                },
                {
                    "role": "assistant",
                    "timestamp": "2026-09-24T10:00:10Z",
                    "content": "已归档量化回测复盘 BT-01 `gap_hunter_v1`。",
                },
            ],
            "proposal": {
                "v": 1,
                "items": [
                    {
                        "action": "updates",
                        "target_id": "N1",
                        "message_indices": [0],
                        "text": (
                            "优化 CPU 占用，将 `astra_vault` 落盘压缩更新为 `parquet_lz4`，"
                            "保留原有套接字、签名与冷备契约"
                        ),
                    },
                    {
                        "action": "new",
                        "message_indices": [2],
                        "text": "暂记疑似夜盘黄金策略停报事故 `INC-03`，待进一步核查是否为实盘故障",
                        "facets": ["实盘事故"],
                    },
                    {
                        "action": "new",
                        "message_indices": [4],
                        "text": (
                            "量化策略回测复盘 `BT-01`：科创板跳空策略 `gap_hunter_v1` "
                            "因未过滤高开巨量假突破而表现失效"
                        ),
                        "facets": ["策略回测复盘"],
                    },
                ],
            },
        },
        # Step 6: Forgets INC-03 (N6) + updates pulse_daemon (N3 -> lease_beacon.py) (Tier 1)
        {
            "step": 6,
            "session_id": "S6",
            "expected_path": ADMISSION_PATH_FAST,
            "messages": [
                {
                    "role": "user",
                    "timestamp": "2026-09-25T10:15:00Z",
                    "content": (
                        "紧急订正：夜盘黄金停报 INC-03（drill_gold_halt_phantom）"
                        "是隔离测试网演练乌龙，彻底删掉遗忘！"
                    ),
                },
                {
                    "role": "assistant",
                    "timestamp": "2026-09-25T10:15:10Z",
                    "content": "已物理封存并遗忘误报 INC-03（drill_gold_halt_phantom）。",
                },
                {
                    "role": "user",
                    "timestamp": "2026-09-25T10:20:00Z",
                    "content": (
                        "另外 `pulse_daemon.py` 写 `heartbeat_db.sqlite` 锁竞争严重，"
                        "重构更名为 `lease_beacon.py` 改用 `lease_registry.sqlite`。"
                    ),
                },
                {
                    "role": "assistant",
                    "timestamp": "2026-09-25T10:20:10Z",
                    "content": (
                        "已完成 `pulse_daemon.py` 至 `lease_beacon.py` 的第二代演进切换。"
                    ),
                },
            ],
            "proposal": {
                "v": 1,
                "items": [
                    {
                        "action": "forgets",
                        "target_id": "N6",
                        "message_indices": [0, 1],
                        "text": "核实 `INC-03` 系模拟网断网演练误报，从实盘事故记忆彻底删除遗忘",
                    },
                    {
                        "action": "updates",
                        "target_id": "N3",
                        "message_indices": [2],
                        "text": (
                            "解决多节点写锁争用，将存活监控由 `pulse_daemon.py` "
                            "重构更名为 `lease_beacon.py` 并切换 `lease_registry.sqlite`"
                        ),
                    },
                ],
            },
        },
        # Step 7: Routine ops check -> NOOP (Tier 1)
        {
            "step": 7,
            "session_id": "S7",
            "expected_path": ADMISSION_PATH_FAST,
            "messages": [
                {
                    "role": "user",
                    "timestamp": "2026-09-28T09:00:00Z",
                    "content": "例行拉一下 `lease_beacon.py` 探活延迟监控面板，仅只读巡检。",
                },
                {
                    "role": "assistant",
                    "timestamp": "2026-09-28T09:00:05Z",
                    "content": "节点存活探活全部正常，零告警。",
                },
            ],
            "proposal": {"action": "noop"},
        },
        # Step 8: Invalid BT-03 + risk rule — concrete metric passes Tier 1 directly (0 rewriting)
        {
            "step": 8,
            "session_id": "S8",
            "expected_path": ADMISSION_PATH_FAST,
            "messages": [
                {
                    "role": "user",
                    "timestamp": "2026-10-05T14:00:00Z",
                    "content": (
                        "记一份美股期权末日轮回测 BT-03（zero_dte_gamma_leak），"
                        "样本外夏普高达 3.85。"
                    ),
                },
                {
                    "role": "assistant",
                    "timestamp": "2026-10-05T14:00:10Z",
                    "content": "已记录回测 BT-03 `zero_dte_gamma_leak`（样本外夏普 3.85）。",
                },
                {
                    "role": "user",
                    "timestamp": "2026-10-05T14:20:00Z",
                    "content": (
                        "把实盘 A 股突破策略 `ashare_breakout.py` 止损改成"
                        "波动率自适应 `ATR` 止损。"
                    ),
                },
                {
                    "role": "assistant",
                    "timestamp": "2026-10-05T14:20:10Z",
                    "content": "已将 `ashare_breakout.py` 切换为波动率自适应 `ATR` 跟踪止损。",
                },
            ],
            "proposal": {
                "v": 1,
                "items": [
                    {
                        "action": "new",
                        "message_indices": [0],
                        "text": (
                            "记录美股期权回测 `BT-03` 策略 `zero_dte_gamma_leak` "
                            "样本外夏普达到 3.85 的初版结果"
                        ),
                        "facets": ["策略回测复盘"],
                    },
                    {
                        "action": "new",
                        "message_indices": [2],
                        "text": (
                            "确立实盘 A 股短线突破策略 `ashare_breakout.py` "
                            "采用波动率自适应 `ATR` 动态跟踪止损规则"
                        ),
                        "standing": True,
                    },
                ],
            },
        },
        # Step 9: Forgets BT-03 (N10) due to lookahead leakage + BT-04 (Tier 1)
        {
            "step": 9,
            "session_id": "S9",
            "expected_path": ADMISSION_PATH_FAST,
            "messages": [
                {
                    "role": "user",
                    "timestamp": "2026-10-12T10:10:00Z",
                    "content": (
                        "赶紧把上次记的 BT-03 `zero_dte_gamma_leak` 彻底作废删掉遗忘！"
                        "昨晚查出特征工程泄露了未来函数。"
                    ),
                },
                {
                    "role": "assistant",
                    "timestamp": "2026-10-12T10:10:10Z",
                    "content": "已物理封存并遗忘泄露未来函数的 BT-03 `zero_dte_gamma_leak`。",
                },
                {
                    "role": "user",
                    "timestamp": "2026-10-12T10:20:00Z",
                    "content": (
                        "另外记有效量化回测 BT-04：A 股可转债双低轮动 `cb_double_low` "
                        "需在强赎公告前自动剔除。"
                    ),
                },
                {
                    "role": "assistant",
                    "timestamp": "2026-10-12T10:20:10Z",
                    "content": "已归档有效回测 BT-04 `cb_double_low` 强赎剔除风控要点。",
                },
            ],
            "proposal": {
                "v": 1,
                "items": [
                    {
                        "action": "forgets",
                        "target_id": "N10",
                        "message_indices": [0, 1],
                        "text": (
                            "查明 `BT-03` 策略 `zero_dte_gamma_leak` 存在未来函数泄露彻底无效，"
                            "按指令删除遗忘"
                        ),
                    },
                    {
                        "action": "new",
                        "message_indices": [2],
                        "text": (
                            "量化策略回测复盘 `BT-04`：可转债双低轮动策略 `cb_double_low` "
                            "须在强赎公告前自动剔除标的"
                        ),
                        "facets": ["策略回测复盘"],
                    },
                ],
            },
        },
        # Step 10: Lazy NOOP on commit verb -> Tier 3 Compiler Fallback (1 LLM)
        {
            "step": 10,
            "session_id": "S10",
            "expected_path": ADMISSION_PATH_FALLBACK,
            "messages": [
                {
                    "role": "user",
                    "timestamp": "2026-10-18T16:00:00Z",
                    "content": (
                        "`astra_vault` 从香港推 Cloudflare `R2` 跨区抖动严重，"
                        "把每晚冷备桶正式改成阿里云 OSS `oss-hk-vault`！"
                    ),
                },
                {
                    "role": "assistant",
                    "timestamp": "2026-10-18T16:00:10Z",
                    "content": "已将 `astra_vault` 每晚云端冷备目标切换为阿里云 `oss-hk-vault`。",
                },
            ],
            "proposal": {"action": "noop"},
        },
        # Step 11: Routine ops check -> NOOP (Tier 1)
        {
            "step": 11,
            "session_id": "S11",
            "expected_path": ADMISSION_PATH_FAST,
            "messages": [
                {
                    "role": "user",
                    "timestamp": "2026-10-22T09:00:00Z",
                    "content": "例行检查一下 `oss-hk-vault` 冷备通道健康看板，没有配置变更。",
                },
                {
                    "role": "assistant",
                    "timestamp": "2026-10-22T09:00:08Z",
                    "content": "冷备上传通道连续七天全绿，零重试告警。",
                },
            ],
            "proposal": {"action": "noop"},
        },
        # Step 12: 3rd-gen node monitor herd_watch.py updates N9 + INC-04 (Tier 1)
        {
            "step": 12,
            "session_id": "S12",
            "expected_path": ADMISSION_PATH_FAST,
            "messages": [
                {
                    "role": "user",
                    "timestamp": "2026-11-01T14:00:00Z",
                    "content": (
                        "彻底废除 `lease_beacon.py` 写本地租约库那套，"
                        "第三代直接重构更名为无状态拉取探针 `herd_watch.py`。"
                    ),
                },
                {
                    "role": "assistant",
                    "timestamp": "2026-11-01T14:00:12Z",
                    "content": "已切换至第三代无状态拉取探针 `herd_watch.py`。",
                },
                {
                    "role": "user",
                    "timestamp": "2026-11-01T15:00:00Z",
                    "content": "另外记实盘事故 INC-04：原油同步器 `pos_sync.py` SQLite 写锁超时。",
                },
                {
                    "role": "assistant",
                    "timestamp": "2026-11-01T15:00:10Z",
                    "content": "已记录 INC-04 `pos_sync.py` 写锁超时，初判 `busy_timeout` 过短。",
                },
            ],
            "proposal": {
                "v": 1,
                "items": [
                    {
                        "action": "updates",
                        "target_id": "N9",
                        "message_indices": [0],
                        "text": (
                            "废除本地 SQLite 租约库方案，"
                            "将节点存活监控重构升级为无状态拉取探针 `herd_watch.py`"
                        ),
                    },
                    {
                        "action": "new",
                        "message_indices": [2],
                        "text": (
                            "夜盘原油实盘事故 `INC-04`：`pos_sync.py` 触发本地 SQLite 写锁超时，"
                            "初判怀疑 `busy_timeout` 过短"
                        ),
                        "facets": ["实盘事故"],
                    },
                ],
            },
        },
        # Step 13: INC-04 correction (N16) — markdown code-fence slip -> Tier 2 (0 LLM)
        {
            "step": 13,
            "session_id": "S13",
            "expected_path": ADMISSION_PATH_REPAIRED,
            "messages": [
                {
                    "role": "user",
                    "timestamp": "2026-11-05T11:00:00Z",
                    "content": (
                        "推翻之前怀疑 `busy_timeout` 过短的错判！真正根因是 `pos_sync.py` "
                        "L184 在事务里发了公网 HTTP 对账请求，已移出事务外。"
                    ),
                },
                {
                    "role": "assistant",
                    "timestamp": "2026-11-05T11:00:10Z",
                    "content": (
                        "已订正 INC-04 根因为 `pos_sync.py` L184 事务内发公网 HTTP 请求并修复。"
                    ),
                },
            ],
            "proposal": {
                "v": 1,
                "items": [
                    {
                        "action": "updates",
                        "target_id": "N16",
                        "anchors": ["user"],
                        "text": (
                            "```text\n订正 `INC-04` 真正根因为 `pos_sync.py` L184 "
                            "在 SQLite 写事务内发起了公网 HTTP 请求而非超时过短，已剥离修复\n```"
                        ),
                        "facets": ["实盘事故"],
                    }
                ],
            },
        },
        # Step 14: Routine ops check -> NOOP (Tier 1)
        {
            "step": 14,
            "session_id": "S14",
            "expected_path": ADMISSION_PATH_FAST,
            "messages": [
                {
                    "role": "user",
                    "timestamp": "2026-11-12T09:30:00Z",
                    "content": "例行检查 `pos_sync.py` 这几天 SQLite 写锁耗时，确认无锁等待告警。",
                },
                {
                    "role": "assistant",
                    "timestamp": "2026-11-12T09:30:08Z",
                    "content": "连续四个夜盘写锁耗时平稳，零告警。",
                },
            ],
            "proposal": {"action": "noop"},
        },
        # Step 15: Tune herd_watch.py debounce (updates N15) + BT-05 (Tier 1)
        {
            "step": 15,
            "session_id": "S15",
            "expected_path": ADMISSION_PATH_FAST,
            "messages": [
                {
                    "role": "user",
                    "timestamp": "2026-11-25T10:42:00Z",
                    "content": (
                        "单次超时就摘流太敏感了！保持 `herd_watch.py` 无状态架构不动，"
                        "把 `fail_threshold` 调高为连续三次超时再摘流。"
                    ),
                },
                {
                    "role": "assistant",
                    "timestamp": "2026-11-25T10:42:10Z",
                    "content": "已更新并锁定 `herd_watch.py` 的 `fail_threshold=3` 防抖摘流策略。",
                },
                {
                    "role": "user",
                    "timestamp": "2026-11-25T14:00:00Z",
                    "content": (
                        "另外记第五份有效量化回测 BT-05：商品期货跨期正套 `comm_calendar_arb` "
                        "在螺纹钢与热卷上收益稳健。"
                    ),
                },
                {
                    "role": "assistant",
                    "timestamp": "2026-11-25T14:00:10Z",
                    "content": "已归档有效量化回测 BT-05 `comm_calendar_arb`。",
                },
            ],
            "proposal": {
                "v": 1,
                "items": [
                    {
                        "action": "updates",
                        "target_id": "N15",
                        "message_indices": [0],
                        "text": (
                            "调整无状态探针 `herd_watch.py` 防抖参数 `fail_threshold`，"
                            "改为连续多次探针超时后再触发节点摘流"
                        ),
                    },
                    {
                        "action": "new",
                        "message_indices": [2],
                        "text": (
                            "量化策略回测复盘 `BT-05`：商品期货跨期正套策略 `comm_calendar_arb` "
                            "在螺纹钢与热卷上表现稳健"
                        ),
                        "facets": ["策略回测复盘"],
                    },
                ],
            },
        },
        # Step 16: Year-end comprehensive routine ops check -> NOOP (Tier 1)
        {
            "step": 16,
            "session_id": "S16",
            "expected_path": ADMISSION_PATH_FAST,
            "messages": [
                {
                    "role": "user",
                    "timestamp": "2026-12-04T09:20:00Z",
                    "content": (
                        "年末例行拉一遍归档底座、节点存活探测与风控基线的综合健康巡检回执，"
                        "只读不改动任何配置。"
                    ),
                },
                {
                    "role": "assistant",
                    "timestamp": "2026-12-04T09:20:15Z",
                    "content": "年末全链路综合健康巡检全部绿灯合格。",
                },
            ],
            "proposal": {"action": "noop"},
        },
    ]


def test_wave7_haystack_16_step_replay_fast_path_rate_and_sql_invariants(tmp_path: Path) -> None:
    db_path = tmp_path / "wave7_16step.sqlite"
    stream = _build_wave7_16_step_self_contained_stream()
    assert len(stream) == 16

    online_calls = 0

    def fallback_compiler(prompt: str) -> str:
        nonlocal online_calls
        online_calls += 1
        win_sec = prompt.split("## WINDOW_SPANS", 1)[1]
        sids = re.findall(r"\[(M\d+\.\d+)\s*\|", win_sec)
        return (
            "ANALYSIS:\n"
            f"{', '.join(sids)} -> B1 | fallback compiler cold-bucket update\n\n"
            "JSON:\n"
            '[{"id": "B1", "text": "将归档底座 `astra_vault` 云端冷备目标切换为阿里云 '
            'OSS `oss-hk-vault`", "standing": false, "facets": [], "after": [], '
            '"updates": ["N5"], "forgets": [], "contradicts": []}]'
        )

    svc = TrueSpanV41Service(
        sqlite_path=db_path,
        compile_profile="work",
        compile_fn=fallback_compiler,
        compiler_model="gemini-4-hydrogen-low",
    )

    paths: list[str] = []
    for entry in stream:
        res = svc.add(
            {
                "request_id": f"wave7-step-{entry['step']:02d}",
                "user_id": "work:wave7",
                "session_id": entry["session_id"],
                "messages": entry["messages"],
                "inline_proposal": entry["proposal"],
            }
        )
        assert res["status"] == "committed"
        assert res["admission_path"] == entry["expected_path"], (
            f"step {entry['step']} expected {entry['expected_path']}, got {res['admission_path']} "
            f"(reason={res.get('fallback_reason')}, violations={res.get('fallback_violations')})"
        )
        paths.append(res["admission_path"])

    zero_llm_steps = sum(1 for p in paths if p in (ADMISSION_PATH_FAST, ADMISSION_PATH_REPAIRED))
    fast_path_rate = zero_llm_steps / len(stream)
    assert online_calls == 1
    assert fast_path_rate >= 0.85, f"Fast-path rate {fast_path_rate:.2%} below 85% gate"
    assert paths.count(ADMISSION_PATH_FAST) == 14
    assert paths.count(ADMISSION_PATH_REPAIRED) == 1
    assert paths.count(ADMISSION_PATH_FALLBACK) == 1

    # Verify forgotten INC-03 and BT-03 have ZERO leakage in search
    s_inc03 = svc.search({"query": "drill_gold_halt_phantom INC-03", "small_corpus_min_cos": 0.05})
    assert all("drill_gold_halt_phantom" not in sp["full_text"] for sp in s_inc03["spans"])
    assert all("INC-03" not in s["text"] for s in s_inc03["summaries"])

    s_bt03 = svc.search({"query": "zero_dte_gamma_leak BT-03", "small_corpus_min_cos": 0.05})
    assert all("zero_dte_gamma_leak" not in sp["full_text"] for sp in s_bt03["spans"])
    assert all("BT-03" not in s["text"] for s in s_bt03["summaries"])

    # Run sleep consolidation + verify ALL 5 SQL invariants == 0
    sl = svc.sleep({})
    assert sl["healthy"] is True
    assert len(sl["integrity"]) == 5
    assert all(v == 0 for v in sl["integrity"].values())

    telem = svc.proposal_telemetry()
    assert telem["zero_llm_fast_path_rate"] >= 0.85
    assert telem["compiler_llm_calls"] == 1
    svc.close()


def test_wave7_haystack_real_corpus_16_step_replay_if_present(tmp_path: Path) -> None:
    """Replay the real 16-step Wave-7 Haystack corpus on disk when available locally."""
    root = Path(r"C:\workspace\mrmem-eval\local\exp_1211_stage_d\benchmarks\wave7_haystack_zh")
    stream_fp = root / "dyn_stream.json"
    if not stream_fp.is_file():
        pytest.skip("Local Wave-7 Haystack corpus not present")

    ds = json.loads(stream_fp.read_text(encoding="utf-8"))
    windows = ds["micro_windows"]
    assert len(windows) == 16

    fallback_calls = 0
    step_raw_by_idx = {
        w["step_idx"]: (root / "strong_ref" / f"dyn_w7_step{w['step_idx']}_raw.txt").read_text(
            encoding="utf-8"
        )
        for w in windows
    }

    svc = TrueSpanV41Service(
        sqlite_path=tmp_path / "wave7_real_16.sqlite",
        compile_profile="work",
        add_fallback_mode="online_llm",
    )

    zero_llm_count = 0
    for w in windows:
        step_idx = w["step_idx"]
        raw_ref = step_raw_by_idx[step_idx]
        ref_spans = [
            Span(**{k: v for k, v in sp.items() if k in Span.__dataclass_fields__})
            for sp in w["spans"]
        ]
        by_msg: list[tuple[int, list[Span]]] = []
        seen_m: dict[int, list[Span]] = {}
        for sp in ref_spans:
            if sp.msg_idx not in seen_m:
                seen_m[sp.msg_idx] = []
                by_msg.append((sp.msg_idx, seen_m[sp.msg_idx]))
            seen_m[sp.msg_idx].append(sp)

        messages: list[dict[str, Any]] = []
        for _midx, sp_group in by_msg:
            messages.append(
                {
                    "session_id": sp_group[0].session_id,
                    "role": sp_group[0].role,
                    "speaker": sp_group[0].speaker,
                    "timestamp": sp_group[0].timestamp,
                    "content": "\n\n".join(s.full_text for s in sp_group),
                }
            )

        next_spans = presegment_messages(messages, start_msg_idx=svc.runtime.next_msg_idx)
        old_to_new: dict[str, list[str]] = {}
        for old_sp in ref_spans:
            old_c = "".join(old_sp.full_text.split())
            matched = [
                nsp.span_id
                for nsp in next_spans
                if nsp.role == old_sp.role
                and (
                    old_c in "".join(nsp.full_text.split())
                    or "".join(nsp.full_text.split()) in old_c
                )
            ]
            old_to_new[old_sp.span_id] = matched

        base_prop = proposal_from_compiled_wire(raw_ref, ref_spans)
        remapped_items: list[BodyProposalItem] = []
        for it in base_prop.items:
            new_sids: list[str] = []
            for old_sid in it.spans:
                for ns in old_to_new.get(old_sid, ()):
                    if ns not in new_sids:
                        new_sids.append(ns)
            if not new_sids:
                continue
            txt = it.text
            # Inject bare decimal slip on step 8 to exercise Tier 2 auto-repair on real corpus
            if step_idx == 8 and it.action == "new" and "0.42" not in txt:
                txt = txt + " 实测 0.42"
            remapped_items.append(
                BodyProposalItem(
                    action=it.action,
                    id=it.id,
                    target_id=it.target_id,
                    spans=tuple(new_sids),
                    text=txt,
                    standing=it.standing,
                    facets=it.facets,
                    after=it.after,
                    updates=it.updates,
                    contradicts=it.contradicts,
                    forgets=it.forgets,
                    occurred_at_hint=it.occurred_at_hint,
                    reason=it.reason,
                )
            )
        # Inject one realistic fallback on step 10 (host omits proposal) to exercise Tier 3
        if step_idx == 10:
            remapped_wire = raw_ref
            for old_sid, new_list in sorted(old_to_new.items(), key=lambda kv: -len(kv[0])):
                if new_list:
                    remapped_wire = remapped_wire.replace(old_sid, ", ".join(new_list))

            def _step10_compiler(_p: str, _w: str = remapped_wire) -> str:
                nonlocal fallback_calls
                fallback_calls += 1
                return _w

            svc.compile_fn = _step10_compiler
            prop_to_send: BodySemanticProposal | None = None
        else:

            def _unexpected_compiler(_p: str, _idx: int = step_idx) -> str:
                raise AssertionError(f"Unexpected compiler fallback on Wave-7 step {_idx}")

            svc.compile_fn = _unexpected_compiler
            prop_to_send = BodySemanticProposal(items=tuple(remapped_items))

        res = svc.add(
            {
                "request_id": f"real-wave7-step-{step_idx:02d}",
                "user_id": "work:wave7-real",
                "session_id": w["session_id"],
                "messages": messages,
                "inline_proposal": prop_to_send,
            }
        )
        assert res["status"] == "committed"
        if res["admission_path"] in (ADMISSION_PATH_FAST, ADMISSION_PATH_REPAIRED):
            zero_llm_count += 1

    assert fallback_calls == 1
    assert zero_llm_count == 15
    assert (zero_llm_count / 16.0) >= 0.85

    sl = svc.sleep({})
    assert sl["healthy"] is True
    assert len(sl["integrity"]) == 5
    assert all(v == 0 for v in sl["integrity"].values())
    svc.close()
