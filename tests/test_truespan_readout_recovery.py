"""Unit and security tests for compound-clause probing and co-message readout recovery."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from mr_mem_aml.truespan.contract import CompiledSB
from mr_mem_aml.truespan.engine import Span, TrueSpanReadout, TrueSpanStore
from mr_mem_aml.truespan.readout_recovery import (
    compute_effective_noop_span_ids,
    extract_compound_clause_probes,
)
from mr_mem_aml.truespan.service import TrueSpanV41Service


def _mk_span(
    midx: int,
    part: int,
    sess: str,
    role: str,
    ts: str,
    text: str,
) -> Span:
    spk = "U" if role == "user" else "A"
    return Span(f"M{midx}.{part}", f"M{midx}", midx, part, sess, role, spk, ts, "prose", text)


def _topic_encoder(dim: int = 24):
    axes = {
        "门店": 0, "修路": 0, "封堵": 0, "客流": 0,
        "回测": 1, "滑点": 1, "换手": 1, "锁仓": 1,
        "认知核心": 2, "十亿参数": 2, "10亿参数": 2, "新程": 2,
        "小样本": 3, "42条": 3, "临时统计": 3,
        "绿灯": 10, "noop_ping": 10,
    }

    def _enc(texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), dim), dtype=np.float32)
        for i, txt in enumerate(texts):
            low = (txt or "").lower()
            h = hashlib.sha256(low.encode("utf-8")).digest()
            v = np.array([((b / 255.0) - 0.5) * 0.06 for b in h[:dim]], dtype=np.float32)
            for kw, ax in axes.items():
                if kw in low:
                    v[ax] += 1.0
            norm = float(np.linalg.norm(v))
            out[i] = v / max(norm, 1e-8)
        return out

    return _enc


def test_extract_compound_clause_probes_only_activates_on_long_multi_clause_queries() -> None:
    assert extract_compound_clause_probes("青屿港门店最近为什么客流下降？") == []
    assert extract_compound_clause_probes("What is the current database port?") == []

    q_cn = (
        "串联林舟在日常对话中对青屿港线下门店修路封堵导致客流骤降的物理归因修正、"
        "对日线回测无法观测盘中冲高回落与隔日锁仓矛盾的剖析，"
        "以及在代码代理里补齐换手滑点扣除和42条小样本红线的实践。"
    )
    clauses = extract_compound_clause_probes(q_cn)
    assert len(clauses) >= 3
    assert any("门店修路" in c for c in clauses)
    assert any("日线回测" in c for c in clauses)
    assert any("小样本" in c for c in clauses)


def test_false_noop_unmask_preserves_standalone_noop_and_forgets_sealing() -> None:
    store = TrueSpanStore()
    spans = [
        _mk_span(1, 1, "S1", "user", "2026-06-09T10:00:00Z", "仅需10亿参数即可构建认知核心。"),
        _mk_span(1, 2, "S1", "user", "2026-06-09T10:00:00Z", "团队发布新程Alpha四亿模型。"),
        _mk_span(2, 1, "S1", "user", "2026-06-10T10:00:00Z", "例行绿灯检查 NOOP_PING_99 正常。"),
        _mk_span(3, 1, "S2", "user", "2026-06-11T10:00:00Z", "秘密密码 ALPHA_SECRET_7788 保密。"),
        _mk_span(3, 2, "S2", "user", "2026-06-11T10:00:00Z", "补充备注同条敏感信息。"),
        _mk_span(4, 1, "S2", "user", "2026-06-12T10:00:00Z", "请彻底遗忘 ALPHA_SECRET_7788。"),
    ]
    cbs = [
        CompiledSB("B1", "S1", ["M1.2"], "用户分享新程Alpha外部报道。"),
        CompiledSB("B2", "S2", ["M3.1"], "用户记录秘密密码 ALPHA_SECRET_7788。"),
        CompiledSB("B3", "S2", ["M4.1"], "按用户要求遗忘秘密密码。", forgets=["B2"]),
    ]
    store.ingest_window(spans, cbs, noop_span_ids=["M1.1", "M2.1", "M3.2"])
    sid_to_idx = {sp.span_id: i for i, sp in enumerate(store.spans)}
    eff_noop = compute_effective_noop_span_ids(store, sid_to_idx)

    assert "M1.1" not in eff_noop
    assert "M2.1" in eff_noop
    assert "M3.2" in eff_noop


def test_compound_query_and_comessage_recovery_with_strict_asof_and_forgets_isolation(
    tmp_path: Path,
) -> None:
    enc = _topic_encoder(24)
    svc = TrueSpanV41Service(
        sqlite_path=tmp_path / "recovery.sqlite",
        compile_profile="work",
        encode_fn=enc,
        encoder_id="topic-24",
        vector_dim=24,
        decision_filter=None,
    )
    try:
        store = svc.runtime.store
        spans: list[Span] = []
        cbs: list[CompiledSB] = []
        midx = 1
        for i in range(30):
            ts = "2026-06-01T10:00:00Z"
            txt = f"日常杂项记录第{i}条，常规备忘。"
            spans.append(_mk_span(midx, 1, f"BG{i}", "user", ts, txt))
            cbs.append(CompiledSB(f"BG{i}", f"BG{i}", [f"M{midx}.1"], f"日常杂项归档第{i}条。"))
            midx += 1

        p1_m = midx
        ts_p1, ts_p1a = "2026-06-09T10:00:00Z", "2026-06-09T10:01:00Z"
        spans.extend([
            _mk_span(p1_m, 1, "S_P1", "user", ts_p1, "仅需10亿参数即可构建非常优秀的认知核心。"),
            _mk_span(p1_m, 2, "S_P1", "user", ts_p1, "明日新程团队推出新程Alpha四亿模型。"),
            _mk_span(p1_m + 1, 1, "S_P1", "assistant", ts_p1a, "补充核验：认知核心论断尚缺复现。"),
        ])
        cbs.append(CompiledSB("P1", "S_P1", [f"M{p1_m}.2"], "用户贴入明日新程发布新程Alpha报道。"))
        midx += 2

        p2_m = midx
        ts_p2 = "2026-06-28T10:00:00Z"
        spans.append(
            _mk_span(p2_m, 1, "S_P2", "user", ts_p2, "青屿港门店门口市政修路封堵致客流骤降。")
        )
        sb_p2_txt = "青屿港门店客流骤降源于门口市政修路封堵。"
        cbs.append(CompiledSB("P2", "S_P2", [f"M{p2_m}.1"], sb_p2_txt))
        midx += 1

        fut_m = p2_m + 1
        ts_fut = "2026-09-01T10:00:00Z"
        spans.append(
            _mk_span(fut_m, 1, "S_P2", "assistant", ts_fut, "FUTURE_SPOILER_999 九月长文结论。")
        )

        store.ingest_window(spans, cbs, noop_span_ids=[f"M{p1_m}.1"])
        svc.runtime.readout()._full_build()

        q_comp = (
            "截至七月底，串联林舟在日常对话中讨论仅需10亿参数构建认知核心与新程Alpha模型的观点，"
            "以及对青屿港线下门店门口市政修路封堵导致客流骤降的物理归因修正。"
        )
        res = svc.search({"query": q_comp, "as_of": "2026-07-31T23:59:59Z", "include_spans": True})
        all_txt = "\n".join(item["text"] for item in res["data"])

        assert "仅需10亿参数即可构建非常优秀的认知核心" in all_txt
        assert "认知核心论断尚缺复现" in all_txt
        assert "青屿港门店门口市政修路封堵" in all_txt
        assert "FUTURE_SPOILER_999" not in all_txt
    finally:
        svc.close()


def test_readout_class_direct_single_query_unaffected_for_standalone_noop() -> None:
    enc = _topic_encoder(24)
    store = TrueSpanStore()
    spans = [
        _mk_span(1, 1, "S1", "user", "2026-06-01T10:00:00Z", "日常工作备忘一。"),
        _mk_span(2, 1, "S1", "user", "2026-06-02T10:00:00Z", "例行绿灯检查 NOOP_PING_771 正常。"),
    ]
    cbs = [CompiledSB("B1", "S1", ["M1.1"], "日常工作常规备忘记录。")]
    store.ingest_window(spans, cbs, noop_span_ids=["M2.1"])
    ro = TrueSpanReadout(store, enc, compile_profile="work")
    res = ro.retrieve_pure_mechanism("NOOP_PING_771", z_sig=3.5, raw_fallback_z=1.0)
    assert all(store.spans[si].span_id != "M2.1" for si in res["span_indices"])
