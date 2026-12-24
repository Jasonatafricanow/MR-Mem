"""Offline tests for TrueSpan v4.1+ Gemini Decisions 1 abstain & DAG-safe noise filter."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from mr_mem_aml.truespan.decision_filter import (
    GeminiDecisionConfig,
    GeminiDecisionFilter,
)
from mr_mem_aml.truespan.runtime_modes import local_ngram_encode
from mr_mem_aml.truespan.service import TrueSpanV41Service


def _make_summary(
    gid: str,
    *,
    z_score: float,
    text: str = "测试记忆摘要内容",
    timestamp: str = "2026-12-10T12:00:00Z",
    spans: list[str] | None = None,
    updates: list[str] | None = None,
    updated_by: list[str] | None = None,
    after: list[str] | None = None,
    continued_by: list[str] | None = None,
    conflict_with: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "global_id": gid,
        "session_id": "s1",
        "text": text,
        "timestamp": timestamp,
        "occurred_at_hint": timestamp[:10],
        "facets": ["test"],
        "spans": spans if spans is not None else [f"sp_{gid}"],
        "updates": updates or [],
        "updated_by": updated_by or [],
        "after": after or [],
        "continued_by": continued_by or [],
        "conflict_with": conflict_with or [],
        "z_score": z_score,
    }


def _make_span(gid: str, *, raw_fallback: bool = False) -> dict[str, Any]:
    return {
        "span_id": f"sp_{gid}",
        "msg_id": f"m_{gid}",
        "msg_idx": 1,
        "part_idx": 0,
        "session_id": "s1",
        "role": "user",
        "speaker": "Alice",
        "timestamp": "2026-12-10T12:00:00Z",
        "kind": "utterance",
        "source_kind": "chat",
        "full_text": f"raw text for {gid}",
        "raw_fallback": raw_fallback,
    }


def test_uncertain_mode_skips_crisp_single_point_high_z_keyword_hit() -> None:
    """Crisp high-z keyword hit (even with n=2) skips cloud call with 0 ms overhead."""
    called = 0

    def fake_decide(_inp: str, _qs: dict[str, Any]) -> dict[str, Any]:
        nonlocal called
        called += 1
        return {"answers": {"has_relevant_evidence": {"noul": 0.01}}}

    cfg = GeminiDecisionConfig(mode="uncertain", uncertain_max_z=6.5)
    flt = GeminiDecisionFilter(cfg, decide_fn=fake_decide)

    summaries = [_make_summary("N2386", z_score=10.71), _make_summary("N1668", z_score=3.58)]
    spans = [_make_span("N2386"), _make_span("N1668")]

    out = flt.filter_readout(
        query="青川 手工面",
        summaries=summaries,
        spans=spans,
        conflict_pairs=[],
        fallback_argmax_used=False,
    )
    assert called == 0
    assert out["abstained"] is False
    assert out["meta"]["triggered"] is False
    assert out["meta"]["outcome"] == "skipped"
    assert len(out["summaries"]) == 2
    assert len(out["spans"]) == 2


def test_fallback_argmax_short_circuits_locally_in_uncertain_and_always() -> None:
    """fallback_argmax_used=True abstains locally with ZERO cloud calls in uncertain/always."""
    called = 0

    def fake_decide(_inp: str, _qs: dict[str, Any]) -> dict[str, Any]:
        nonlocal called
        called += 1
        return {"answers": {"has_relevant_evidence": {"noul": 0.99}}}

    for mode in ("uncertain", "always"):
        cfg = GeminiDecisionConfig(mode=mode)
        flt = GeminiDecisionFilter(cfg, decide_fn=fake_decide)
        summaries = [_make_summary("N1", z_score=3.72), _make_summary("N2", z_score=2.47)]
        spans = [_make_span("N1"), _make_span("N2")]

        out = flt.filter_readout(
            query="早安呀",
            summaries=summaries,
            spans=spans,
            conflict_pairs=[],
            fallback_argmax_used=True,
        )
        assert called == 0
        assert out["abstained"] is True
        assert out["summaries"] == []
        assert out["spans"] == []
        assert out["meta"]["triggered"] is False
        assert out["meta"]["short_circuited"] is True
        assert out["meta"]["outcome"] == "short_circuit_abstain"
        assert out["meta"]["input_tokens"] == 0
        health = flt.health()
        assert health["short_circuited"] == 1
        assert health["abstained"] == 1
        assert health["pruned_blocks"] == 2


def test_high_z_temporal_or_question_anchor_still_triggers_abstain() -> None:
    """Wrong-month / wrong-location question triggers even when max_z >= 9.0."""
    called = 0

    def fake_decide(_inp: str, _qs: dict[str, Any]) -> dict[str, Any]:
        nonlocal called
        called += 1
        return {
            "answers": {"has_relevant_evidence": {"noul": 0.06}},
            "usage": {"total_input_tokens": 420},
        }

    cfg = GeminiDecisionConfig(mode="uncertain", uncertain_max_z=6.5)
    flt = GeminiDecisionFilter(cfg, decide_fn=fake_decide)
    summaries = [
        _make_summary("N2192", z_score=9.45, timestamp="2026-11-13T20:55:00Z"),
        _make_summary("N2178", z_score=8.10, timestamp="2026-11-12T19:15:00Z"),
    ]
    spans = [_make_span("N2192"), _make_span("N2178")]

    out = flt.filter_readout(
        query="2026年8月工作室乔迁当天我们吃的菌菇炖鸡吗",
        summaries=summaries,
        spans=spans,
        conflict_pairs=[],
        fallback_argmax_used=False,
    )
    assert called == 1
    assert out["abstained"] is True
    assert out["summaries"] == []
    assert out["spans"] == []
    assert "question_or_anchor_cue" in (out["meta"]["trigger_reason"] or "")


def test_uncertain_mode_triggers_on_moderate_max_z_entity_collision() -> None:
    """High-cardinality fake query (e.g. n=15, max_z=5.7) still triggers via uncertain_max_z."""

    def fake_decide(_inp: str, _qs: dict[str, Any]) -> dict[str, Any]:
        return {
            "answers": {"has_relevant_evidence": {"noul": 0.09}},
            "usage": {"total_input_tokens": 800},
        }

    cfg = GeminiDecisionConfig(mode="uncertain", low_hit_threshold=8, uncertain_max_z=6.5)
    flt = GeminiDecisionFilter(cfg, decide_fn=fake_decide)
    summaries = [_make_summary(f"N{i}", z_score=5.7 - i * 0.1) for i in range(1, 16)]
    spans = [_make_span(f"N{i}") for i in range(1, 16)]

    out = flt.filter_readout(
        query="小助手考过潜水教练证和直升机驾照吗",
        summaries=summaries,
        spans=spans,
        conflict_pairs=[],
        fallback_argmax_used=False,
    )
    assert out["abstained"] is True
    assert out["summaries"] == []
    assert "uncertain_z" in (out["meta"]["trigger_reason"] or "")


def test_prunes_unlinked_tail_and_orphan_spans_while_protecting_full_dag_closure() -> None:
    """Gate 2 drops unlinked tail blocks & orphan spans, while protecting full DAG closure."""

    def fake_decide(_inp: str, qs: dict[str, Any]) -> dict[str, Any]:
        # Only top-2 by z_score (N20, N99) enter eval_cands
        assert set(qs.keys()) == {"has_relevant_evidence", "rel_N20", "rel_N99"}
        return {
            "answers": {
                "has_relevant_evidence": {"noul": 0.91},
                "rel_N20": {"noul": 0.94},
                "rel_N99": {"noul": 0.05},  # evaluated noise -> pruned
            },
            "usage": {"total_input_tokens": 520},
        }

    cfg = GeminiDecisionConfig(
        mode="always",
        max_eval_candidates=2,
        abstain_threshold=0.35,
        prune_threshold=0.20,
    )
    flt = GeminiDecisionFilter(cfg, decide_fn=fake_decide)
    summaries = [
        # Outside eval_cands, linked to N20 via after/continued_by -> MUST be DAG-protected!
        _make_summary("N10", z_score=2.10, continued_by=["N20"]),
        _make_summary("N20", z_score=8.90, after=["N10"], continued_by=["N30"]),
        # 2-hop / tail partner outside eval_cands -> MUST be DAG-protected!
        _make_summary("N30", z_score=2.40, after=["N20"]),
        # Evaluated noise -> pruned
        _make_summary("N99", z_score=5.10),
        # Unlinked tail block outside eval_cands -> MUST NOT leak through!
        _make_summary("N88", z_score=1.90),
    ]
    spans = [
        _make_span("N10"),
        _make_span("N20"),
        _make_span("N30"),
        _make_span("N99"),
        _make_span("N88"),
    ]

    out = flt.filter_readout(
        query="策略路由模块和回测仪表盘是怎么一步步改过来的",
        summaries=summaries,
        spans=spans,
        conflict_pairs=[],
    )
    kept_gids = [s["global_id"] for s in out["summaries"]]
    assert out["abstained"] is False
    assert kept_gids == ["N10", "N20", "N30"]
    assert out["meta"]["pruned_sb_ids"] == ["N99", "N88"]
    assert out["meta"]["dag_protected_sb_ids"] == ["N10", "N30"]
    # Orphan spans from pruned blocks N99 and N88 must be removed
    assert [sp["span_id"] for sp in out["spans"]] == ["sp_N10", "sp_N20", "sp_N30"]


def test_fail_soft_on_timeout_and_cloud_egress_secret_scrubbing() -> None:
    seen_inputs: list[str] = []

    def boom_decide(inp: str, _qs: dict[str, Any]) -> dict[str, Any]:
        seen_inputs.append(inp)
        raise TimeoutError("simulated upstream timeout")

    cfg = GeminiDecisionConfig(mode="always", scrub_egress=True)
    flt = GeminiDecisionFilter(cfg, decide_fn=boom_decide)
    summaries = [
        _make_summary(
            "N1",
            z_score=4.5,
            text="用户保存了临时 token sk-1234567890abcdefghijklmnop 用于测试",
        )
    ]
    spans = [_make_span("N1")]

    out = flt.filter_readout(
        query="Bearer secret_token_abcdef1234567890",
        summaries=summaries,
        spans=spans,
        conflict_pairs=[],
    )
    assert out["abstained"] is False
    assert len(out["summaries"]) == 1
    assert out["meta"]["outcome"] == "timeout"
    assert flt.health()["timeouts"] == 1
    assert flt.health()["status"] == "degraded"
    assert seen_inputs
    assert "sk-1234567890abcdefghijklmnop" not in seen_inputs[0]
    assert "secret_token_abcdef1234567890" not in seen_inputs[0]


def test_truespan_service_search_integrates_decision_filter_and_mode_override(
    tmp_path: Path,
) -> None:
    calls: list[str] = []

    def fake_decide(inp: str, _qs: dict[str, Any]) -> dict[str, Any]:
        calls.append(inp)
        if "火星殖民" in inp:
            return {"answers": {"has_relevant_evidence": {"noul": 0.02}}}
        return {"answers": {"has_relevant_evidence": {"noul": 0.95}}}

    cfg = GeminiDecisionConfig(mode="uncertain", low_hit_threshold=8, uncertain_max_z=6.5)
    flt = GeminiDecisionFilter(cfg, decide_fn=fake_decide)

    svc = TrueSpanV41Service(
        sqlite_path=tmp_path / "ts.sqlite",
        compile_profile="companion",
        encode_fn=local_ngram_encode,
        encoder_id="test-ngram",
        vector_dim=512,
        compile_fn=None,
        decision_filter=flt,
    )
    svc.add(
        {
            "request_id": "req-1",
            "user_id": "demo:companion",
            "session_id": "s1",
            "messages": [
                {
                    "role": "user",
                    "content": "11月13日工作室乔迁当天我们吃了菌菇炖鸡和抹茶布丁，特别开心。",
                    "timestamp": "2026-11-13T12:00:00Z",
                },
                {
                    "role": "assistant",
                    "content": "记住啦，工作室乔迁当天的菌菇炖鸡和抹茶布丁！",
                    "timestamp": "2026-11-13T12:01:00Z",
                },
            ],
        }
    )

    # 1. Force evaluation via decision_mode="always" on fake query -> abstains cleanly
    r_fake = svc.search(
        {"user_id": "demo:companion", "query": "乔迁 菌菇炖鸡 火星殖民", "decision_mode": "always"}
    )
    if r_fake["decision_filter"]["triggered"]:
        assert r_fake["abstained"] is True
        assert r_fake["summaries"] == []
        assert r_fake["data"] == []

    # 2. Explicit decision_mode="off" bypasses filter for A/B benchmark comparison
    before_calls = len(calls)
    r_off = svc.search(
        {"user_id": "demo:companion", "query": "乔迁 菌菇炖鸡", "decision_mode": "off"}
    )
    assert len(calls) == before_calls
    assert r_off["abstained"] is False
    if "decision_filter" in r_off:
        assert r_off["decision_filter"]["triggered"] is False

    # 3. Health exposes decision telemetry
    h = svc.health()
    assert h["decision"]["configured"] is True
    assert h["decision"]["mode"] == "uncertain"
    svc.close()


def test_config_from_env_resolves_compiler_api_key_fallback() -> None:
    from mr_mem_aml.truespan.security import PrivacyPolicy

    cfg = GeminiDecisionConfig.from_env(
        {
            "MR_MEM_TRUESPAN_DECISION_MODE": "uncertain",
            "MR_MEM_TRUESPAN_COMPILER_API_KEY": "test-paid-tier-key",
            "MR_MEM_TRUESPAN_DECISION_LOW_HIT_MAX": "6",
            "MR_MEM_TRUESPAN_DECISION_ABSTAIN_THRESHOLD": "0.35",
        },
        privacy=PrivacyPolicy(egress_scrub=True, egress_redact_pii=True),
    )
    assert cfg is not None
    assert cfg.mode == "uncertain"
    assert cfg.api_key == "test-paid-tier-key"
    assert cfg.low_hit_threshold == 6
    assert cfg.abstain_threshold == 0.35
    assert cfg.scrub_egress is True
    assert cfg.redact_pii is True
    assert GeminiDecisionConfig.from_env({}) is None


def test_eval_abstain_decisions_bypass_three_arm_metrics(tmp_path: Path) -> None:
    import importlib.util

    script_path = (
        Path(__file__).resolve().parents[1] / "scripts" / "eval_abstain_decisions_bypass.py"
    )
    spec = importlib.util.spec_from_file_location("eval_abstain_decisions_bypass", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    ds_file = tmp_path / "bench.jsonl"
    ds_file.write_text(
        "\n".join(
            [
                '{"id":"q1","query":"真实问题","answerable":true,"expected_gids":["N10"]}',
                '{"id":"q2","query":"编造问题","answerable":false}',
            ]
        ),
        encoding="utf-8",
    )
    dataset = mod.load_dataset(ds_file)
    assert len(dataset) == 2

    def fake_search(item: dict[str, Any], arm: str) -> dict[str, Any]:
        if arm == "off":
            return {
                "abstained": False,
                "summaries": [{"global_id": "N10", "z_score": 8.0}],
                "decision_filter": {"triggered": False, "outcome": "skipped"},
            }
        if not item["answerable"]:
            return {
                "abstained": True,
                "summaries": [],
                "decision_filter": {
                    "triggered": True,
                    "has_evidence_prob": 0.05,
                    "pruned_sb_ids": ["N1", "N2"],
                    "dag_protected_sb_ids": [],
                    "input_tokens": 500,
                    "outcome": "ok",
                },
            }
        return {
            "abstained": False,
            "summaries": [{"global_id": "N10", "z_score": 8.0}],
            "decision_filter": {
                "triggered": arm == "always",
                "has_evidence_prob": 0.95 if arm == "always" else None,
                "pruned_sb_ids": [],
                "dag_protected_sb_ids": ["N9"] if arm == "always" else [],
                "input_tokens": 600 if arm == "always" else 0,
                "outcome": "ok" if arm == "always" else "skipped",
            },
        }

    report = mod.evaluate_arms(dataset, fake_search)
    assert report["summary"]["off"]["unanswerable_abstain_rate"] == 0.0
    assert report["summary"]["uncertain"]["unanswerable_abstain_rate"] == 1.0
    assert report["summary"]["uncertain"]["answerable_retention_rate"] == 1.0
    assert report["summary"]["uncertain"]["expected_gid_hit_rate"] == 1.0
    assert report["summary"]["uncertain"]["trigger_rate"] == 0.5
    assert report["summary"]["always"]["trigger_rate"] == 1.0
    assert report["summary"]["always"]["total_dag_protected_blocks"] == 1
    md = mod.format_markdown_table(report)
    assert "`uncertain`" in md and "`always`" in md


def test_decision_prompt_preserves_counter_evidence_for_false_premise() -> None:
    seen_qs: list[dict[str, Any]] = []

    def capture_decide(_inp: str, qs: dict[str, Any]) -> dict[str, Any]:
        seen_qs.append(qs)
        return {
            "answers": {
                "has_relevant_evidence": {"noul": 0.99},
                "rel_N1": {"noul": 0.99},
            }
        }

    flt = GeminiDecisionFilter(GeminiDecisionConfig(mode="always"), decide_fn=capture_decide)
    out = flt.filter_readout(
        query="我上次部署的 VictoriaMetrics 现在监控指标正常吗？",
        summaries=[
            _make_summary("N1", z_score=5.2, text="用户否决了 VictoriaMetrics，改在 SQLite 落盘")
        ],
        spans=[_make_span("N1")],
        conflict_pairs=[],
    )
    assert out["abstained"] is False
    assert seen_qs
    has_ev_instr = seen_qs[0]["has_relevant_evidence"]["instructions"]
    rel_instr = seen_qs[0]["rel_N1"]["instructions"]
    assert "反证" in has_ev_instr and "错误前提" in has_ev_instr
    assert "反证" in rel_instr and "错误前提" in rel_instr


def test_collect_standing_blocks_returns_empty_when_all_eligible_are_cold_tier_c(
    monkeypatch: Any,
) -> None:
    import types

    import numpy as np

    from mr_mem_aml.truespan import memory_metabolism as mm
    from mr_mem_aml.truespan import read_queries as rq

    blk = types.SimpleNamespace(
        global_id="N1",
        standing=True,
        lifecycle="active",
        forgets=[],
        updated_by=[],
        text="普通长期记录",
        session_id="s1",
        timestamp="2026-01-01T00:00:00Z",
        spans=["sp1"],
        facets=[],
    )
    store = types.SimpleNamespace(blocks=[blk], spans=[])
    svc = types.SimpleNamespace(runtime=types.SimpleNamespace(store=store))

    monkeypatch.setattr(mm, "load_blocked_provisional_for_service", lambda *_a, **_k: set())
    monkeypatch.setattr(
        mm,
        "filter_standing_blocks_for_metabolism",
        lambda *_args, **_kwargs: ([0], {0}),
    )

    res = rq.collect_standing_blocks_locked(
        svc,
        eff_sb_mask=np.array([1.0], dtype=np.float32),
        full_sb_vis=np.array([1.0], dtype=np.float32),
        eff_sp_mask=np.array([], dtype=np.float32),
        z_scores=None,
        as_of_ep=None,
    )
    assert res == []
