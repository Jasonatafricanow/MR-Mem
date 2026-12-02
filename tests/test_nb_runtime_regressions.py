"""Natural breakpoints and evidence ownership through the runtime's public entry points."""

import json

import pytest

from mr_mem_aml import moves
from mr_mem_aml.compiler import SemanticCompiler
from mr_mem_aml.config import RuntimeConfig
from mr_mem_aml.runtime import MemoryRuntime
from tests.test_nb_compiler import FakeBackend


def step1(*rows):
    blocks = [dict(turns=turns, text=text, when="before", status="confirmed", **extra)
              for turns, text, extra in rows]
    return "ANALYSIS\nJSON:\n" + json.dumps(blocks, ensure_ascii=False)


def payload(session, request, start, *messages):
    return {"user_id": "u", "session_id": session, "request_id": request, "messages": [
        {"role": ("user", "assistant")[i % 2], "content": m,
         "timestamp": 1796112000000 + (start + i) * 60000}
        for i, m in enumerate(messages)
    ]}


def runtime(path, backend, size, **options):
    return MemoryRuntime(
        RuntimeConfig(data_dir=path, compiler={"type": "command", "argv": ["unused"]},
                      compile_window={"soft": size, "hard": size, "measure": "messages"},
                      raw_base=True, raw_pieces=True, **options),
        compiler=SemanticCompiler(backend, blocks=True, attempts=3),
    )


def test_rewrite_cross_turn_claim_before_admission(tmp_path):
    seats = ("M1-M2", "人安排座位。", {})
    budget = ("M3-M4", "人决定茶点预算。", {})
    parcel = ("M5-M6", "人取消快递。", {})
    backend = FakeBackend([
        step1(("M1-M2,M5-M6", "人安排座位并取消快递。", {}), budget),
        step1(seats, budget),  # dropping the final decision also needs correction
        step1(seats, budget, parcel),
    ])
    rt = runtime(tmp_path, backend, 6)
    try:
        result = rt.add(payload("s", "req", 0, "订座位。", "已订。", "茶点沿用旧预算。", "好。",
                                "请取消快递。", "已取消。"))
        assert result["blocks"] == 3
        assert len(backend.calls) == 3
        assert "M5" in backend.calls[-1]
        saved = rt.core.load_all()
        assert [m.content.split(" [")[0] for m in saved if "座位" in m.content] == ["人安排座位。"]
        block = next(m for m in saved if "快递" in m.content)
        assert [ref.record_id for ref in block.provenance.source_refs] == ["req:4", "req:5"]
    finally:
        rt.close()


def test_coverage_reports_short_whole_messages_and_chinese_character_gaps():
    text = "保留报表。取消快递。"
    blocks = [{"pointers": {"own": {1: [[0, 5]]}}}]
    assert moves.coverage_gaps(blocks, ["user", "user"], ["好", text]) == [
        (0, 0, 1), (1, 5, len(text))]


@pytest.mark.parametrize("keep_raw", [False, True])
def test_exhausted_cross_turn_retries_never_publish_the_bad_claim(tmp_path, keep_raw):
    wrong = step1(("M1-M2,M5-M6", "人订座并取消快递。", {}), ("M3-M4", "人谈预算。", {}))
    rt = runtime(tmp_path, FakeBackend([wrong] * 3), 6, keep_raw_on_compile_failure=keep_raw)
    try:
        assert rt.add(payload("s", "r", 0, "订座。", "好。", "预算。", "好。", "取消快递。", "好。"))["blocks"] == 0
        assert not rt.core.load_all()
        assert len(rt.source.request_messages("r")) == 6
        assert bool(rt.source.pending("u")) is (not keep_raw)
    finally:
        rt.close()


def test_shared_reply_stays_searchable_without_hanging_under_either_sb(tmp_path):
    rows = [
        ("M1,M2", "人暂缓报表。", {"from": "报表先不改。", "to": "报表先不改。"}),
        ("M1,M2", "人选择 PostgreSQL。", {"from": "数据库就用", "to": "PostgreSQL。"}),
    ]
    opts = {"raw_under_sb": True, "by_stretch": True, "sbs": 1, "raw_k": 8, "sb_k": 8}
    rt = runtime(tmp_path, FakeBackend([step1(*rows)]), 2, line_read=opts)
    try:
        rt.add(payload("s", "req", 0, "报表先不改。数据库就用 PostgreSQL。",
                       "报表编号 REPORT777。\n\n数据库编号 DATABASE999。"))
    finally:
        rt.close()


    rt = runtime(tmp_path, FakeBackend([]), 2, line_read=opts)
    try:
        found = rt.search({"user_id": "u", "query": "PostgreSQL DATABASE999"})["data"]
        lines = [item["content"] for item in found if item["id"].startswith("line:")]
        assert any("PostgreSQL" in line for line in lines)
        assert all("REPORT777" not in line for line in lines)
        assert any("DATABASE999" in item["content"] for item in found)
    finally:
        rt.close()


@pytest.mark.parametrize("legacy", [False, True])
def test_recover_incremental_window_without_finalizing_it(tmp_path, legacy):
    answer = step1(("M1-M2", "人安排座位。", {}), ("M3-M4", "人安排茶点。", {}))
    rt = runtime(tmp_path, FakeBackend([answer]), 4)
    try:
        job = rt.prepare_add(payload("s", "r", 0, "订座。", "好。", "加茶。", "好。"))
        compiled = rt.compile_job(job)
        assert compiled["tail"] is True
        if legacy:
            del compiled["tail"]
        wid, seqs, _ = job.window
        rt.source.put_window(wid, "u", seqs[0], seqs[-1], compiled)
    finally:
        rt.close()
    rt = runtime(tmp_path, FakeBackend([]), 4)
    try:
        restored = rt._window_job("u", final=False)
        assert restored.window[2] is True
        rt.finish_add(restored, rt.compile_job(restored))
        assert rt.stretch_calls == 0
        group, = rt.source.threads("u").values()
        assert len(group["members"]) == 2 and not group["summary"]
    finally:
        rt.close()
