"""Contract and regression tests for MR-Mem v0.4.2 TrueSpan full-managed capabilities:

1. Small-corpus (< 150 active blocks) adaptive `b_floor` in `compute_whitened_null_z`
   and `N >= 150` bit-identical invariance.
2. Small-corpus Gate 0 guard: never locally blind-abstain when `active_block_count < 150`;
   forward candidates to Gemini Decisions 1 for actual semantic review.
3. Independent low-budget `STANDING` pinned slot (`<= 1200c`), immune to query mismatch
   and `decision_filter` pruning, with zero pink-elephant leak and `abstract_only` redaction.
4. On-demand third-person `[FORGET]` tombstones with 0 sealed raw span / unrelated leak.
5. `/v1/memory/search` native `include_spans`, `time_from`/`time_to` episodic time-window replay,
   and macro `ProjectTree` / `Stretch` chronological overview routing (plus MCP pass-through).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mr_mem.mcp_server import MrMemMcpServer, _TrueSpanV41EmbeddedBackend
from mr_mem_aml.truespan.decision_filter import GeminiDecisionConfig, GeminiDecisionFilter
from mr_mem_aml.truespan.engine import (
    SMALL_CORPUS_N_THRESHOLD,
    compute_whitened_null_z,
)
from mr_mem_aml.truespan.runtime_modes import local_ngram_encode
from mr_mem_aml.truespan.security import InvalidRequest
from mr_mem_aml.truespan.service import TrueSpanV41Service


def _make_scripted_compiler(specs: list[dict[str, Any]]):
    """Return a mock compiler that binds every span ID in WINDOW_SPANS to the scripted SB."""
    import json as _json

    it = iter(specs)

    def _compile(prompt: str) -> str:
        spec = dict(next(it))
        w_part = prompt.split("## WINDOW_SPANS", 1)[-1]
        sids = list(dict.fromkeys(re.findall(r"\bM\d+\.\d+\b", w_part)))
        analysis = "\n".join(f"- {sid} -> B1" for sid in sids)
        sb = {
            "id": "B1",
            "text": spec["text"],
            "standing": bool(spec.get("standing", False)),
            "facets": list(spec.get("facets") or ()),
            "after": list(spec.get("after") or ()),
            "updates": list(spec.get("updates") or ()),
            "forgets": list(spec.get("forgets") or ()),
        }
        return f"ANALYSIS:\n{analysis}\nJSON:\n{_json.dumps([sb], ensure_ascii=False)}"

    return _compile


def test_adaptive_b_floor_boosts_small_corpus_and_preserves_large_corpus_invariance() -> None:
    rng = np.random.default_rng(42)

    # Small corpus (N = 40 < 150): weak BM25 hit gets higher Z than hardcoded b_floor=4.0
    n_small = 40
    c_small = rng.normal(0.0, 0.05, size=n_small).astype(np.float32)
    c_small[0] = 0.08  # modest positive cosine
    b_small = np.zeros(n_small, dtype=np.float32)
    b_small[0] = 3.2  # realistic small-corpus rare-term BM25 hit
    mask_small = np.ones(n_small, dtype=np.float32)
    z_small_adapt = compute_whitened_null_z(c_small, b_small, mask_small, b_floor=4.0)

    # Compute exact reference with unscaled b_floor=4.0 on same inputs
    med_c = float(np.median(c_small))
    mad_c = float(np.median(np.abs(c_small - med_c))) * 1.4826 + 1e-6
    zc = (c_small - med_c) / mad_c
    zb_fixed = (b_small - float(np.mean(b_small))) / max(float(np.std(b_small)), 4.0)
    rho = max(0.0, float(np.corrcoef(zc, zb_fixed)[0, 1]))
    zj_f = (0.60 * zc + 0.40 * zb_fixed) / (0.36 + 0.16 + 2 * 0.24 * rho) ** 0.5
    med_j = float(np.median(zj_f))
    mad_j = max(float(np.median(np.abs(zj_f - med_j))) * 1.4826, 0.5 * float(np.std(zj_f)), 1e-4)
    z_fixed_0 = float((zj_f[0] - med_j) / mad_j)
    assert float(z_small_adapt[0]) > z_fixed_0 + 0.3

    # Large corpus (N = SMALL_CORPUS_N_THRESHOLD = 150): strictly unchanged b_floor=4.0
    n_big = SMALL_CORPUS_N_THRESHOLD
    c_big = rng.normal(0.0, 0.1, size=n_big).astype(np.float32)
    b_big = np.zeros(n_big, dtype=np.float32)
    b_big[3] = 18.0
    mask_big = np.ones(n_big, dtype=np.float32)
    z1 = compute_whitened_null_z(c_big, b_big, mask_big, b_floor=4.0)
    med_cb = float(np.median(c_big))
    mad_cb = float(np.median(np.abs(c_big - med_cb))) * 1.4826 + 1e-6
    zcb = (c_big - med_cb) / mad_cb
    zbb = (b_big - float(np.mean(b_big))) / max(float(np.std(b_big)), 4.0)
    rhob = max(0.0, float(np.corrcoef(zcb, zbb)[0, 1]))
    zjb = (0.60 * zcb + 0.40 * zbb) / (0.36 + 0.16 + 2 * 0.24 * rhob) ** 0.5
    med_jb = float(np.median(zjb))
    mad_jb = max(float(np.median(np.abs(zjb - med_jb))) * 1.4826, 0.5 * float(np.std(zjb)), 1e-4)
    z_ref_big = ((zjb - med_jb) / mad_jb).astype(np.float32)
    assert np.allclose(z1, z_ref_big, atol=1e-6)


def test_small_corpus_disables_gate0_blind_abstain_and_forwards_to_decisions() -> None:
    calls: list[str] = []

    def fake_decide(inp: str, _qs: dict[str, Any]) -> dict[str, Any]:
        calls.append(inp)
        if "火星" in inp:
            return {"answers": {"has_relevant_evidence": {"noul": 0.04}}}
        return {
            "answers": {
                "has_relevant_evidence": {"noul": 0.92},
                "rel_N1": {"noul": 0.88},
            }
        }

    flt = GeminiDecisionFilter(
        GeminiDecisionConfig(
            mode="uncertain", uncertain_max_z=6.5, small_corpus_block_threshold=150
        ),
        decide_fn=fake_decide,
    )
    summaries = [
        {"global_id": "N1", "text": "WorkBench 发布流水", "z_score": 3.1, "spans": ["M1.1"]}
    ]
    spans = [{"span_id": "M1.1", "full_text": "昨天刚发了 v0.4.1"}]

    # 1. Small corpus (44 < 150) + fallback_argmax_used=True -> forwards to Decisions 1
    out_keep = flt.filter_readout(
        query="昨天发了什么版本",
        summaries=summaries,
        spans=spans,
        conflict_pairs=[],
        fallback_argmax_used=True,
        active_block_count=44,
    )
    assert len(calls) == 1
    assert out_keep["meta"]["short_circuited"] is False
    assert out_keep["meta"]["small_corpus_guard"] is True
    assert out_keep["meta"]["trigger_reason"] == "small_corpus_fallback_argmax"
    assert out_keep["abstained"] is False
    assert [s["global_id"] for s in out_keep["summaries"]] == ["N1"]

    # 2. Small corpus + fake query -> Decisions 1 inspects and cleanly abstains
    out_abs = flt.filter_readout(
        query="火星机票",
        summaries=summaries,
        spans=spans,
        conflict_pairs=[],
        fallback_argmax_used=True,
        active_block_count=44,
    )
    assert len(calls) == 2
    assert out_abs["meta"]["short_circuited"] is False
    assert out_abs["abstained"] is True
    assert out_abs["summaries"] == []

    # 3. Large corpus (200 >= 150) + fallback_argmax_used=True -> Gate 0 0ms short-circuit
    calls_before = len(calls)
    out_big = flt.filter_readout(
        query="完全无关的词",
        summaries=summaries,
        spans=spans,
        conflict_pairs=[],
        fallback_argmax_used=True,
        active_block_count=200,
    )
    assert len(calls) == calls_before
    assert out_big["meta"]["short_circuited"] is True
    assert out_big["meta"]["small_corpus_guard"] is False
    assert out_big["abstained"] is True


def test_standing_pinned_slot_survives_zero_overlap_and_decision_pruning(tmp_path: Path) -> None:
    compiler = _make_scripted_compiler(
        [
            {
                "text": "用户严重乳糖不耐且要求回复永远不要使用表格",
                "standing": True,
                "facets": ["长期偏好"],
            },
            {
                "text": "讨论周末去西湖边徒步散心与查看近期天气预报",
                "standing": False,
                "facets": ["出行"],
            },
        ]
    )
    # Decision filter aggressively prunes episodic summaries
    flt = GeminiDecisionFilter(
        GeminiDecisionConfig(mode="always"),
        decide_fn=lambda _inp, _qs: {"answers": {"has_relevant_evidence": {"noul": 0.05}}},
    )
    svc = TrueSpanV41Service(
        sqlite_path=tmp_path / "standing.sqlite",
        compile_profile="companion",
        encode_fn=local_ngram_encode,
        encoder_id="test-ngram",
        vector_dim=512,
        compile_fn=compiler,
        compiler_model="mock",
        decision_filter=flt,
    )
    svc.add(
        {
            "request_id": "r1",
            "user_id": "u1",
            "session_id": "s1",
            "messages": [
                {
                    "role": "user",
                    "content": "记住我严重乳糖不耐受，而且你以后回答我永远不要用表格。",
                    "timestamp": "2026-12-01T10:00:00Z",
                },
                {
                    "role": "assistant",
                    "content": "记下啦，以后避免奶制品推荐且不使用表格。",
                    "timestamp": "2026-12-01T10:01:00Z",
                },
            ],
        }
    )
    svc.add(
        {
            "request_id": "r2",
            "user_id": "u1",
            "session_id": "s2",
            "messages": [
                {
                    "role": "user",
                    "content": "周末想出去散散心看天气。",
                    "timestamp": "2026-12-10T10:00:00Z",
                },
                {
                    "role": "assistant",
                    "content": "周末晴天适合去西湖边走走。",
                    "timestamp": "2026-12-10T10:01:00Z",
                },
            ],
        }
    )

    # Zero-lexical-overlap query + aggressive Decisions 1 pruning: standing slot survives!
    res = svc.search({"user_id": "u1", "query": "帮我推荐一家周末餐厅"})
    assert len(res["standing_blocks"]) == 1
    assert "乳糖不耐" in res["standing_blocks"][0]["text"]
    assert any(d["metadata"].get("kind") == "standing" for d in res["data"])

    # Opt-out via include_standing=False
    res_no_st = svc.search(
        {"user_id": "u1", "query": "帮我推荐一家周末餐厅", "include_standing": False}
    )
    assert res_no_st["standing_blocks"] == []

    # abstract_only strips raw spans from standing_blocks
    res_abs = svc.search(
        {"user_id": "u1", "query": "帮我推荐一家周末餐厅"},
        enforced_read_tier="abstract_only",
    )
    assert res_abs["spans"] == []
    assert len(res_abs["standing_blocks"]) == 1
    assert res_abs["standing_blocks"][0]["spans"] == []
    svc.close()


def test_on_demand_forget_tombstone_zero_raw_leak_and_no_pink_elephant(tmp_path: Path) -> None:
    compiler = _make_scripted_compiler(
        [
            {
                "text": "用户提到自己在旧金山湾区买了帆船俱乐部的会员",
                "facets": ["爱好"],
            },
            {
                "text": "用户明确要求遗忘此前关于帆船俱乐部会员的记录",
                "forgets": ["N1"],
            },
            {
                "text": "用户讨论今天中午在杭州吃招牌面",
                "facets": ["饮食"],
            },
        ]
    )
    svc = TrueSpanV41Service(
        sqlite_path=tmp_path / "forget.sqlite",
        compile_profile="companion",
        encode_fn=local_ngram_encode,
        encoder_id="test-ngram",
        vector_dim=512,
        compile_fn=compiler,
        compiler_model="mock",
    )
    svc.add(
        {
            "request_id": "f1",
            "user_id": "u1",
            "session_id": "s1",
            "messages": [
                {
                    "role": "user",
                    "content": "我之前在旧金山湾区买了个帆船俱乐部 VIP 秘密码 99812。",
                    "timestamp": "2026-12-01T10:00:00Z",
                },
                {
                    "role": "assistant",
                    "content": "收到，记下了旧金山帆船俱乐部。",
                    "timestamp": "2026-12-01T10:01:00Z",
                },
            ],
        }
    )
    svc.add(
        {
            "request_id": "f2",
            "user_id": "u1",
            "session_id": "s2",
            "messages": [
                {
                    "role": "user",
                    "content": "请彻底忘掉我之前说的帆船俱乐部会员这件事。",
                    "timestamp": "2026-12-05T10:00:00Z",
                },
                {
                    "role": "assistant",
                    "content": "好的，已经彻底忘掉帆船俱乐部相关记录。",
                    "timestamp": "2026-12-05T10:01:00Z",
                },
            ],
        }
    )
    svc.add(
        {
            "request_id": "f3",
            "user_id": "u1",
            "session_id": "s3",
            "messages": [
                {
                    "role": "user",
                    "content": "今天中午在杭州吃了一碗招牌面。",
                    "timestamp": "2026-12-10T12:00:00Z",
                },
                {
                    "role": "assistant",
                    "content": "听起来很香。",
                    "timestamp": "2026-12-10T12:01:00Z",
                },
            ],
        }
    )

    # 1. Targeted query about forgotten topic -> emits [FORGET] tombstone, ZERO raw leak!
    res_f = svc.search({"user_id": "u1", "query": "我之前在帆船俱乐部买了什么会员？"})
    assert len(res_f["forget_tombstones"]) == 1
    assert res_f["forget_tombstones"][0]["text"].startswith("[FORGET]")
    assert res_f["forget_tombstones"][0]["spans"] == []
    # Sealed raw text ("99812") must NEVER leak anywhere in spans or summaries or data
    blob = str(res_f)
    assert "99812" not in blob

    # 2. Unrelated query -> ZERO pink-elephant tombstones
    res_u = svc.search({"user_id": "u1", "query": "中午在杭州吃了什么面"})
    assert res_u["forget_tombstones"] == []
    assert "99812" not in str(res_u)

    # 3. Historical as_of BEFORE forget directive -> no future tombstone leak
    res_past = svc.search(
        {"user_id": "u1", "query": "帆船俱乐部会员", "as_of": "2026-12-02T00:00:00Z"}
    )
    assert res_past["forget_tombstones"] == []
    svc.close()


def test_time_window_replay_include_spans_and_macro_overview_routing(tmp_path: Path) -> None:
    compiler = _make_scripted_compiler(
        [
            {
                "text": "凌晨四点排查数据库 WAL 检查点刷盘延迟并定位后台备份锁",
                "facets": ["运维"],
            },
            {
                "text": "上午十点上线缓存预热脚本并完成全量校验绿灯通过",
                "facets": ["运维"],
                "after": ["N1"],
            },
        ]
    )
    # Aggressive decision filter always returns 0.01; time_window & macro_overview survive.
    flt = GeminiDecisionFilter(
        GeminiDecisionConfig(mode="always"),
        decide_fn=lambda _inp, _qs: {"answers": {"has_relevant_evidence": {"noul": 0.01}}},
    )
    svc = TrueSpanV41Service(
        sqlite_path=tmp_path / "tw.sqlite",
        compile_profile="work",
        encode_fn=local_ngram_encode,
        encoder_id="test-ngram",
        vector_dim=512,
        compile_fn=compiler,
        compiler_model="mock",
        decision_filter=flt,
    )
    svc.add(
        {
            "request_id": "t1",
            "user_id": "u1",
            "session_id": "s-early",
            "messages": [
                {
                    "role": "user",
                    "content": "四点十分的时候发现 WAL 检查点卡住了。",
                    "timestamp": "2026-12-15T04:10:00Z",
                },
                {
                    "role": "assistant",
                    "content": "已确认是后台备份锁导致的延迟。",
                    "timestamp": "2026-12-15T04:12:00Z",
                },
            ],
        }
    )
    svc.add(
        {
            "request_id": "t2",
            "user_id": "u1",
            "session_id": "s-late",
            "messages": [
                {
                    "role": "user",
                    "content": "十点钟把缓存预热脚本发上去了。",
                    "timestamp": "2026-12-15T10:00:00Z",
                },
                {
                    "role": "assistant",
                    "content": "校验全部绿灯。",
                    "timestamp": "2026-12-15T10:02:00Z",
                },
            ],
        }
    )

    # 1. Episodic time-window replay ("before 04:30") with empty query -> exact chronological spans!
    res_tw = svc.search(
        {
            "user_id": "u1",
            "query": "",
            "time_from": "2026-12-15T00:00:00Z",
            "time_to": "2026-12-15T04:30:00Z",
        }
    )
    assert res_tw["retrieval_mode"] == "time_window"
    assert res_tw["abstained"] is False
    assert len(res_tw["spans"]) == 2
    assert "四点十分" in res_tw["spans"][0]["full_text"]
    assert all("十点钟" not in sp["full_text"] for sp in res_tw["spans"])
    assert res_tw["time_window"]["matched_spans"] == 2

    # 2. include_spans=False strips raw spans cleanly
    res_nosp = svc.search(
        {
            "user_id": "u1",
            "time_from": "2026-12-15T00:00:00Z",
            "time_to": "2026-12-15T04:30:00Z",
            "include_spans": False,
        }
    )
    assert res_nosp["include_spans"] is False
    assert res_nosp["spans"] == []
    assert len(res_nosp["summaries"]) == 1
    assert all(d["metadata"].get("kind") != "span" for d in res_nosp["data"])

    # 3. Invalid time_from > time_to rejected cleanly
    with pytest.raises(InvalidRequest):
        svc.search(
            {
                "user_id": "u1",
                "time_from": "2026-12-15T12:00:00Z",
                "time_to": "2026-12-15T04:00:00Z",
            }
        )

    # 4. Macro overview auto-routing on global chronological summary query
    res_macro = svc.search(
        {"user_id": "u1", "query": "按时间顺序总结一下今天发生的所有事情"}
    )
    assert res_macro["retrieval_mode"] == "macro_overview"
    assert res_macro["abstained"] is False
    assert "macro_overview" in res_macro
    tl = res_macro["macro_overview"]["timeline"]
    assert [m["global_id"] for m in tl] == ["N1", "N2"]
    assert "Chronological Timeline Milestones:" in res_macro["macro_overview"]["rendered_text"]
    assert any(d["metadata"].get("kind") == "macro_overview" for d in res_macro["data"])

    # 5. overview_mode="off" disables macro overview
    res_no_macro = svc.search(
        {"user_id": "u1", "query": "按时间顺序总结一下今天发生的所有事情", "overview_mode": "off"}
    )
    assert "macro_overview" not in res_no_macro

    # 6. MCP memory_search exposes time_from/time_to/include_spans/overview_mode seamlessly
    svc.close()
    backend = _TrueSpanV41EmbeddedBackend(
        sqlite_path=str(tmp_path / "tw.sqlite"),
        compile_profile="work",
    )
    mcp = MrMemMcpServer(backend, user_id="u1")
    mcp_res = mcp._call_tool(
        "memory_search",
        {
            "time_from": "2026-12-15T00:00:00Z",
            "time_to": "2026-12-15T04:30:00Z",
            "include_spans": True,
        },
    )
    assert mcp_res["retrieval_mode"] == "time_window"
    assert len(mcp_res["spans"]) == 2
    backend.close()
