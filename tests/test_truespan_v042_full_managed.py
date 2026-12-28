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
    assert float(z_small_adapt[0]) > z_fixed_0 + 0.15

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
    # Decision filter prunes episodic summaries (0.05) while recognizing standing preference (0.90)
    def _standing_decide(inp: str, qs: dict[str, Any]) -> dict[str, Any]:
        ans = {k: {"noul": 0.05} for k in qs}
        if "乳糖不耐" in inp and "rel_standing" in qs:
            ans["has_relevant_evidence"] = {"noul": 0.88}
            ans["rel_standing"] = {"noul": 0.90}
        return {"answers": ans}

    flt = GeminiDecisionFilter(
        GeminiDecisionConfig(mode="always"),
        decide_fn=_standing_decide,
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
    # Decision filter:
    # - returns 0.01 for fabricated queries ("直升机驾照"),
    # - returns high rel_macro (0.90) when MACRO_OVERVIEW holds real timeline milestones.
    def _tw_decide(inp: str, qs: dict[str, Any]) -> dict[str, Any]:
        if "直升机" in inp:
            ans = {k: {"noul": 0.01} for k in qs}
            return {"answers": ans}
        ans = {k: {"noul": 0.01} for k in qs}
        if "MACRO_OVERVIEW" in inp and "rel_macro" in qs:
            ans["has_relevant_evidence"] = {"noul": 0.88}
            ans["rel_macro"] = {"noul": 0.90}
        return {"answers": ans}

    flt = GeminiDecisionFilter(
        GeminiDecisionConfig(mode="always"),
        decide_fn=_tw_decide,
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

    # 4. Passive search defaults to overview_mode="off" (0 synchronous D5/D6 hooks);
    #    explicit overview_mode="auto" activates macro overview routing.
    res_passive = svc.search(
        {"user_id": "u1", "query": "按时间顺序总结一下今天发生的所有事情"}
    )
    assert "macro_overview" not in res_passive

    res_macro = svc.search(
        {
            "user_id": "u1",
            "query": "按时间顺序总结一下今天发生的所有事情",
            "overview_mode": "auto",
        }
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


def test_v042_audit_fixes_continuity_abstain_standing_and_include_noop(tmp_path: Path) -> None:
    """Verify all 4 post-audit fixes:
    1. Smooth N=149->150 b_floor continuity + 1<=N<150 day-1 top-3 fallback;
    2. Tightened macro regex & abstained=True clears macro_overview + non-tombstone data_items;
    3. standing_blocks visible to decision_filter; abstains emit zero residual standing;
    4. Time-window include_noop=True reads daily noop spans (sealing is_sealed=1) & YYYY-MM-DD.
    """
    import json as _json

    # 1. Smooth continuity at N=149 -> N=150 (no +38% jump!)
    c_149 = np.zeros(149, dtype=np.float32)
    b_149 = np.zeros(149, dtype=np.float32)
    b_149[0] = 8.0
    z_149 = compute_whitened_null_z(c_149, b_149, np.ones(149, dtype=np.float32))

    c_150 = np.zeros(150, dtype=np.float32)
    b_150 = np.zeros(150, dtype=np.float32)
    b_150[0] = 8.0
    z_150 = compute_whitened_null_z(c_150, b_150, np.ones(150, dtype=np.float32))
    assert abs(float(z_149[0]) - float(z_150[0])) / max(abs(float(z_150[0])), 1.0) < 0.01

    # 2 & 3 & 4. Integrated service test with standing, noop, forget, and Decisions 1
    captured_inputs: list[str] = []

    def _audit_decide(inp: str, qs: dict[str, Any]) -> dict[str, Any]:
        captured_inputs.append(inp)
        ans = {k: {"noul": 0.02} for k in qs}
        if "周末推荐喝什么" in inp and "常驻偏好与长期约束" in inp and "乳糖不耐" in inp:
            ans["has_relevant_evidence"] = {"noul": 0.85}
            ans["rel_standing"] = {"noul": 0.92}
        return {"answers": ans}

    flt = GeminiDecisionFilter(GeminiDecisionConfig(mode="always"), decide_fn=_audit_decide)
    def _scripted_compile(prompt: str) -> str:
        w_part = prompt.split("## WINDOW_SPANS", 1)[-1]
        sids = list(dict.fromkeys(re.findall(r"\bM\d+\.\d+\b", w_part)))
        if "晚安宝宝" in w_part:
            analysis = "\n".join(f"- {sid} -> NOOP" for sid in sids)
            return f"ANALYSIS:\n{analysis}\nJSON:\n[]"
        analysis = "\n".join(f"- {sid} -> B1" for sid in sids)
        if "乳糖不耐" in w_part:
            sb = {
                "id": "B1",
                "text": "用户严重乳糖不耐且长期要求回复不要使用表格",
                "standing": True,
                "facets": ["饮食偏好"],
                "after": [],
                "updates": [],
                "forgets": [],
            }
        elif "私密暗号" in w_part:
            sb = {
                "id": "B1",
                "text": "用户在对话中提及私密暗号翡翠钥匙的具体口令",
                "standing": False,
                "facets": ["隐私"],
                "after": [],
                "updates": [],
                "forgets": [],
            }
        else:
            sb = {
                "id": "B1",
                "text": "用户明确要求永久遗忘关于翡翠钥匙的全部历史记录",
                "standing": False,
                "facets": ["隐私"],
                "after": [],
                "updates": [],
                "forgets": ["N2"],
            }
        return f"ANALYSIS:\n{analysis}\nJSON:\n{_json.dumps([sb], ensure_ascii=False)}"

    svc = TrueSpanV41Service(
        sqlite_path=tmp_path / "audit4.sqlite",
        compile_profile="companion",
        encode_fn=local_ngram_encode,
        encoder_id="test-ngram",
        vector_dim=512,
        compile_fn=_scripted_compile,
        compiler_model="mock",
        decision_filter=flt,
    )
    try:
        svc.add(
            {
                "request_id": "a1",
                "user_id": "u1",
                "session_id": "s1",
                "messages": [
                    {
                        "role": "user",
                        "content": "记住我严重乳糖不耐，绝对不喝牛奶。",
                        "timestamp": "2026-12-15T01:00:00Z",
                    },
                ],
            }
        )
        svc.add(
            {
                "request_id": "a2",
                "user_id": "u1",
                "session_id": "s1",
                "messages": [
                    {
                        "role": "user",
                        "content": "晚安宝宝，晚安宝宝。",
                        "timestamp": "2026-12-15T02:15:00Z",
                    },
                ],
            }
        )
        svc.add(
            {
                "request_id": "a3",
                "user_id": "u1",
                "session_id": "s3",
                "messages": [
                    {
                        "role": "user",
                        "content": "私密暗号是翡翠钥匙778899。",
                        "timestamp": "2026-12-15T03:00:00Z",
                    },
                ],
            }
        )
        svc.add(
            {
                "request_id": "a4",
                "user_id": "u1",
                "session_id": "s4",
                "messages": [
                    {
                        "role": "user",
                        "content": "忘掉我说的翡翠钥匙，不要再提。",
                        "timestamp": "2026-12-15T03:30:00Z",
                    },
                ],
            }
        )

        # (2a) Unqualified Chinese phrase must NOT trigger macro_overview & MUST abstain cleanly
        res_fake1 = svc.search({"user_id": "u1", "query": "聊过哪些考直升机驾照的事"})
        assert res_fake1["abstained"] is True
        assert "macro_overview" not in res_fake1
        assert res_fake1["standing_blocks"] == []
        assert res_fake1["data"] == []

        # (2b) Even WITH global scope words, Decisions 1 abstention MUST NOT be overridden
        res_fake2 = svc.search(
            {
                "user_id": "u1",
                "query": "按时间顺序总结全部考直升机驾照的事",
                "overview_mode": "auto",
            }
        )
        assert res_fake2["abstained"] is True
        assert "macro_overview" not in res_fake2
        assert res_fake2["standing_blocks"] == []
        assert all(d["metadata"].get("kind") == "forget_tombstone" for d in res_fake2["data"])

        # (3a) Implicit preference query answered solely by standing_blocks survives Decisions 1
        res_pref = svc.search({"user_id": "u1", "query": "周末推荐喝什么热饮？"})
        assert res_pref["abstained"] is False
        assert len(res_pref["standing_blocks"]) == 1
        assert any(d["metadata"].get("kind") == "standing" for d in res_pref["data"])
        assert any("常驻偏好与长期约束" in ci for ci in captured_inputs)

        # (3b) Abstained forget query preserves ONLY forget_tombstone, zero residual standing
        res_fg = svc.search({"user_id": "u1", "query": "我之前说的翡翠钥匙是什么？"})
        assert res_fg["abstained"] is True
        assert res_fg["standing_blocks"] == []
        assert len(res_fg["forget_tombstones"]) == 1
        assert [d["metadata"]["kind"] for d in res_fg["data"]] == ["forget_tombstone"]
        assert "778899" not in str(res_fg)

        # (4a) include_noop=True without time_from/time_to rejected cleanly
        with pytest.raises(InvalidRequest):
            svc.search({"user_id": "u1", "query": "晚安", "include_noop": True})

        # (4b) Default time_window omits noop & sealed spans; YYYY-MM-DD time_to covers full day
        res_tw_default = svc.search(
            {"user_id": "u1", "time_from": "2026-12-15", "time_to": "2026-12-15"}
        )
        assert res_tw_default["retrieval_mode"] == "time_window"
        assert res_tw_default["time_window"]["include_noop"] is False
        assert all("晚安宝宝" not in sp["full_text"] for sp in res_tw_default["spans"])
        assert "778899" not in str(res_tw_default)

        # (4c) time_window with include_noop=True returns noop dialogue spans; is_sealed=1 sealed
        res_tw_noop = svc.search(
            {
                "user_id": "u1",
                "time_from": "2026-12-15",
                "time_to": "2026-12-15",
                "include_noop": True,
            }
        )
        assert res_tw_noop["time_window"]["include_noop"] is True
        assert any(
            "晚安宝宝" in sp["full_text"] and sp.get("is_noop") is True
            for sp in res_tw_noop["spans"]
        )
        assert "778899" not in str(res_tw_noop)
    finally:
        svc.close()


def test_offline_reembed_vectors_zero_llm_and_invariants_zero(tmp_path: Path) -> None:
    """Offline reembed_vectors switches encoder dim (128->256) with 0 LLM calls and 0 invariants."""
    db_path = tmp_path / "reembed.sqlite"
    compiler = _make_scripted_compiler(
        [
            {"text": "讨论多语种向量编码器迁移与零重编译重算流程", "facets": ["检索"]},
        ]
    )
    svc = TrueSpanV41Service(
        sqlite_path=db_path,
        compile_profile="work",
        encode_fn=lambda texts: local_ngram_encode(texts, dim=128),
        encoder_id="ngram-128",
        vector_dim=128,
        compile_fn=compiler,
        compiler_model="mock",
    )
    try:
        svc.add(
            {
                "request_id": "re1",
                "user_id": "u1",
                "session_id": "s1",
                "messages": [
                    {
                        "role": "user",
                        "content": "我们准备测试离线重算向量并切换 256 维编码器。",
                        "timestamp": "2026-12-15T05:00:00Z",
                    }
                ],
            }
        )
    finally:
        svc.close()

    from mr_mem_aml.truespan.storage_sqlite import SQLiteTrueSpanRepository

    repo = SQLiteTrueSpanRepository(db_path)
    stats = repo.reembed_vectors(
        lambda texts: local_ngram_encode(texts, dim=256),
        encoder_id="ngram-256-multilingual",
        batch_size=16,
    )
    assert stats["llm_calls"] == 0
    assert stats["vector_dim"] == 256
    assert stats["spans_reembedded"] == 1
    assert stats["sbs_reembedded"] == 1
    assert stats["integrity_ok"] is True
    assert sum(stats["integrity"].values()) == 0

    # Reload with new 256-dim encoder and confirm zero startup re-encoding & clean search!
    svc2 = TrueSpanV41Service(
        sqlite_path=db_path,
        compile_profile="work",
        encode_fn=lambda texts: local_ngram_encode(texts, dim=256),
        encoder_id="ngram-256-multilingual",
        vector_dim=256,
    )
    try:
        assert svc2.startup_encode_calls == 0
        res = svc2.search({"user_id": "u1", "query": "离线重算向量"})
        assert len(res["summaries"]) == 1
        assert svc2.runtime.readout().v_sbs.shape[1] == 256
    finally:
        svc2.close()


def test_passive_search_zero_sidecar_load_unless_explicit_overview(tmp_path: Path) -> None:
    """Default passive point-query /v1/memory/search executes 0 D5/D6 sidecar hooks
    unless explicit overview_mode='always'."""
    compiler = _make_scripted_compiler(
        [
            {"text": "周二上午完成网关证书轮换与压测验收", "facets": ["运维"]},
            {"text": "周三下午上线读写分离配置并校验延迟指标", "facets": ["运维"], "after": ["N1"]},
        ]
    )
    svc = TrueSpanV41Service(
        sqlite_path=tmp_path / "passive_no_sidecar.sqlite",
        compile_profile="work",
        encode_fn=local_ngram_encode,
        encoder_id="test-ngram",
        vector_dim=512,
        compile_fn=compiler,
        compiler_model="mock",
    )
    try:
        for idx, (ts, text) in enumerate(
            (
                ("2026-12-10T09:00:00Z", "周二上午完成网关证书轮换与压测验收。"),
                ("2026-12-11T15:00:00Z", "周三下午上线读写分离配置并校验延迟指标。"),
            ),
            start=1,
        ):
            svc.add(
                {
                    "request_id": f"ps-{idx}",
                    "user_id": "u1",
                    "session_id": f"s-{idx}",
                    "messages": [{"role": "user", "content": text, "timestamp": ts}],
                }
            )
        assert svc._sidecar is None

        # Default passive point query MUST NOT instantiate or invoke D5/D6 sidecar
        res_passive = svc.search(
            {
                "user_id": "u1",
                "query": "网关证书轮换的结果是什么",
            }
        )
        assert svc._sidecar is None
        assert "macro_overview" not in res_passive
        assert len(res_passive["summaries"]) >= 1

        # Explicit overview_mode="always" opts into D5 macro overview lazily
        res_opt_in = svc.search(
            {
                "user_id": "u1",
                "query": "按时间顺序总结一下这两天网关证书轮换与读写分离配置做了哪些事情",
                "overview_mode": "always",
            }
        )
        assert svc._sidecar is not None
        assert "macro_overview" in res_opt_in
    finally:
        svc.close()


def test_as_of_and_occurred_before_preserve_full_null_z_background_without_pre_masking(
    tmp_path: Path,
) -> None:
    """retrieve_pure_mechanism runs at full known_at=now store (0 pre-Null-Z as_of lobotomy),
    while as_of / occurred_before project strictly post-Null-Z onto returned evidence."""
    compiler = _make_scripted_compiler(
        [
            {"text": "主数据库读写端口定为 5432 并启用连接池", "facets": ["数据库"]},
            {
                "text": "主数据库读写端口从 5432 切换为 6432 PgBouncer 端口",
                "facets": ["数据库"],
                "updates": ["N1"],
            },
        ]
    )
    svc = TrueSpanV41Service(
        sqlite_path=tmp_path / "post_null_z_asof.sqlite",
        compile_profile="work",
        encode_fn=local_ngram_encode,
        encoder_id="test-ngram",
        vector_dim=512,
        compile_fn=compiler,
        compiler_model="mock",
    )
    try:
        svc.add(
            {
                "request_id": "az-1",
                "user_id": "u1",
                "session_id": "s1",
                "messages": [
                    {
                        "role": "user",
                        "content": "主数据库读写端口定为 5432 并启用连接池。",
                        "timestamp": "2026-12-01T10:00:00Z",
                    }
                ],
            }
        )
        svc.add(
            {
                "request_id": "az-2",
                "user_id": "u1",
                "session_id": "s2",
                "messages": [
                    {
                        "role": "user",
                        "content": "主数据库读写端口从 5432 切换为 6432 PgBouncer 端口。",
                        "timestamp": "2026-12-10T10:00:00Z",
                    }
                ],
            }
        )

        ro = svc.runtime.readout()
        orig_retrieve = ro.retrieve_pure_mechanism
        observed_masks: list[tuple[Any, Any]] = []

        def _spy_retrieve(*args: Any, **kwargs: Any) -> dict[str, Any]:
            observed_masks.append(
                (kwargs.get("active_sb_mask"), kwargs.get("visible_span_mask"))
            )
            return orig_retrieve(*args, **kwargs)

        ro.retrieve_pure_mechanism = _spy_retrieve  # type: ignore[method-assign]

        # Historical query before the Dec 10 update:
        # 1) Null-Z runs against full store (single-tenant => both masks None, 0 corpus lobotomy)
        # 2) Post-Null-Z projection restores ancestor N1 (5432) and hides future N2 (6432)
        res_hist = svc.search(
            {
                "user_id": "u1",
                "query": "主数据库读写端口是多少",
                "occurred_before": "2026-12-05T00:00:00Z",
            }
        )
        assert len(observed_masks) == 1
        assert observed_masks[0] == (None, None)
        summary_texts = " ".join(s["text"] for s in res_hist["summaries"])
        span_texts = " ".join(sp["full_text"] for sp in res_hist["spans"])
        assert "5432" in summary_texts
        assert "6432" not in summary_texts
        assert "6432" not in span_texts
    finally:
        svc.close()
