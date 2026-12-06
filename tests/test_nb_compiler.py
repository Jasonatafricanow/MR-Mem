"""Unit tests for the Natural-Breakpoint Two-Step Compiler (0 external LLM calls)."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from mr_mem_aml import moves as move_mode
from mr_mem_aml.compiler import (
    CompiledBlock,
    LineOut,
    SemanticCompiler,
    blocks_from_json,
    blocks_to_json,
    has_natural_breakpoint,
)
from mr_mem_aml.config import RuntimeConfig
from mr_mem_aml.runtime import MemoryRuntime
from mr_mem_aml.source_store import RawMessage


class FakeBackend:
    def __init__(self, answers: list[str]) -> None:
        self._answers = list(answers)
        self.calls: list[str] = []

    def complete(self, prompt: str) -> str:
        self.calls.append(prompt)
        if not self._answers:
            raise AssertionError("FakeBackend called more times than expected")
        return self._answers.pop(0)


def _msg(idx: int, role: str, content: str, session_id: str = "s1") -> RawMessage:
    t0 = datetime(2026, 12, 1, 10, 0, tzinfo=UTC)
    return RawMessage(
        record_id=f"m:{idx}",
        user_id="u1",
        session_id=session_id,
        request_id=f"req:{idx}",
        seq=idx,
        role=role,
        content=content,
        occurred_at=t0 + timedelta(minutes=idx),
        content_hash=f"h{idx}",
        time_given=True,
    )


def test_has_natural_breakpoint_gate_rules() -> None:
    # Ongoing conversation without breaks: never triggers (even across accumulated open_sbs)
    assert has_natural_breakpoint([False], 0, flush_closed=False) is False
    assert has_natural_breakpoint([False, False, False], 0, flush_closed=False) is False
    assert has_natural_breakpoint([False, False], 3, flush_closed=False) is False

    # Break at index 0 or 1 does NOT trigger meaningless 0-SB or 1-SB stretch summary
    assert has_natural_breakpoint([True], 0, flush_closed=False) is False
    assert has_natural_breakpoint([False, True], 0, flush_closed=False) is False
    assert has_natural_breakpoint([True], 1, flush_closed=False) is False

    # Break at sequence index >= 2 closes preceding >= 2 SBs -> triggers!
    assert has_natural_breakpoint([False, False, True], 0, flush_closed=False) is True
    assert has_natural_breakpoint([True], 2, flush_closed=False) is True
    assert has_natural_breakpoint([False, True], 1, flush_closed=False) is True

    # Explicit flush_closed triggers iff total SBs >= 2
    assert has_natural_breakpoint([False], 0, flush_closed=True) is False
    assert has_natural_breakpoint([False, False], 0, flush_closed=True) is True
    assert has_natural_breakpoint([False], 1, flush_closed=True) is True


def test_compiler_stretches_zero_calls_without_breakpoint() -> None:
    backend = FakeBackend([])
    compiler = SemanticCompiler(backend, scene="chat", blocks=True, agent_steps=True)

    # Ongoing window with no break -> 0 backend calls
    res = compiler.stretches(
        "zh",
        [{"text": "人问早饭", "time": ""}, {"text": "人说喜欢面条", "time": ""}],
        open_sbs=[{"text": "人问天气", "time": ""}],
        earlier=[],
        progress=[],
        sbs_breaks=[False, False],
        flush_closed=False,
    )
    assert len(backend.calls) == 0
    assert res["stretches"] == [
        {"sbs": [0, 1], "joins_open": True, "from": None, "closed": False, "summary": ""}
    ]
    assert res["open_summary"] == ""
    assert res["settles"] == {}

    # Single SB encountering break at index 1 -> still 0 backend calls
    res2 = compiler.stretches(
        "zh",
        [{"text": "人问早饭", "time": ""}, {"text": "人换话题问代码", "time": ""}],
        open_sbs=[],
        earlier=[],
        progress=[],
        sbs_breaks=[False, True],
        flush_closed=False,
    )
    assert len(backend.calls) == 0
    assert res2["stretches"][0]["closed"] is False


def test_compiler_stretches_calls_once_on_breakpoint_or_flush() -> None:
    st_json = json.dumps(
        {
            "stretches": [
                {
                    "sbs": "s1-s2",
                    "from": None,
                    "closed": True,
                    "summary": "前因无，人与助手讨论早饭与面条，后果结束早饭话题。",
                },
                {"sbs": "s3", "from": None, "closed": False, "summary": ""},
            ],
            "settles": {},
        },
        ensure_ascii=False,
    )
    backend = FakeBackend([st_json, st_json])
    compiler = SemanticCompiler(backend, scene="chat", blocks=True)

    sbs = [
        {"text": "人聊早饭", "time": ""},
        {"text": "人说喜欢面条", "time": ""},
        {"text": "人转聊数据库选型", "time": ""},
    ]
    res = compiler.stretches(
        "zh",
        sbs,
        open_sbs=[],
        earlier=[],
        progress=[],
        sbs_breaks=[False, False, True],
        flush_closed=False,
    )
    assert len(backend.calls) == 1
    assert len(res["stretches"]) == 2
    assert res["stretches"][0]["closed"] is True
    assert res["stretches"][1]["closed"] is False

    # Flush also triggers 1 call when total >= 2
    res_flush = compiler.stretches(
        "zh",
        sbs,
        open_sbs=[],
        earlier=[],
        progress=[],
        sbs_breaks=[False, False, False],
        flush_closed=True,
    )
    assert len(backend.calls) == 2
    assert res_flush["stretches"][0]["closed"] is True


def test_parse_step1_chat_from_to_breaks_renumber_and_compiled_before() -> None:
    texts = [
        "报表先不改，下周再看。数据库就用 PostgreSQL。",
        "好的，收到。",
        "另外换个话题，去京都旅游怎么安排？",
        "我帮你整理一个行程。",
        "回到刚才的数据库，索引建好了吗？",
        "已经建好了。",
    ]
    roles = ["user", "assistant", "user", "assistant", "user", "assistant"]
    paras = [1] * len(texts)
    raw_answer = (
        "ANALYSIS\n"
        "人与助手对话。\n"
        "M1：拆：报表先不改——新：报表暂缓；数据库就用 PostgreSQL——新：数据库选型\n"
        "M3：新（断）：京都旅游\n"
        "M5：回 M1\n"
        "JSON:\n"
        "[]"
    )
    analysis_breaks = move_mode.extract_analysis_break_ms(raw_answer)
    # M1 is a split line so it is not in analysis_breaks; M3 (index 2) is!
    assert analysis_breaks == {2}

    data = [
        {
            "turns": "M1",
            "from": "报表先不改",
            "to": "下周再看",
            "text": "人决定报表先不改、下周再看。",
            "when": "before",
            "status": "confirmed",
            "standing": False,
        },
        {
            "turns": "M1,M2",
            "from": "数据库就用",
            "to": "PostgreSQL。",
            "text": "人选定使用 PostgreSQL，助手确认。",
            "when": "before",
            "status": "confirmed",
            "standing": False,
        },
        {
            "turns": "M3-M4",
            "text": "人询问京都旅游安排，助手给出行程。",
            "when": "before",
            "status": "confirmed",
            "standing": False,
            # intentionally omit JSON break to verify ANALYSIS fallback sets it
        },
        {
            "turns": "M5-M6",
            "text": "人回到数据库索引进度，助手汇报已建好。",
            "when": "before",
            "status": "confirmed",
            "standing": False,
            "after": ["b2"],
        },
    ]

    invalid: list[str] = []
    sbs = move_mode.parse_step1_chat(
        data, roles, paras, texts, n_steps=0, invalid=invalid, analysis_breaks=analysis_breaks
    )
    assert invalid == []
    assert len(sbs) == 4
    # Exact character spans located with 0 missed anchors
    assert all(sb["pointers"]["missed"] == 0 for sb in sbs)
    assert texts[0][slice(*sbs[0]["pointers"]["own"][0][0])] == "报表先不改，下周再看"
    assert texts[0][slice(*sbs[1]["pointers"]["own"][0][0])] == "数据库就用 PostgreSQL。"
    # Break flag aligned accurately
    assert [sb["break"] for sb in sbs] == [False, False, True, False]
    # b2 link intact after sorting
    assert sbs[3]["after"] == ["b2"]

    # Truncating at done=4 drops M5-M6 and preserves breaks & valid links
    kept = move_mode.compiled_before(sbs, 4)
    assert len(kept) == 3
    assert [sb["break"] for sb in kept] == [False, False, True]
    for idx, sb in enumerate(kept, 1):
        for ref in sb["after"]:
            assert ref.startswith("b") and 1 <= int(ref[1:]) < idx


def test_parse_step1_chat_guard_a_trims_outside_turn_and_non_contiguous() -> None:
    roles = ["user", "assistant", "user", "assistant", "user", "assistant"]
    texts = ["u0", "a1", "u2", "a3", "u4", "a5"]
    paras = [1] * 6

    # Case 1: SB1 wrongly merges M1 and M5 across intervening M3 belonging to SB2
    # Case 2: SB2 spills over into M6 (outside_turn past M5)
    data = [
        {
            "turns": "M1-M2,M5-M6",
            "text": "跨越中间话题误并的 SB。",
            "when": "before",
            "status": "confirmed",
        },
        {
            "turns": "M3-M4,M6",
            "text": "中间话题但越界吞了 M6。",
            "when": "before",
            "status": "confirmed",
        },
    ]
    trimmed: list[dict] = []
    sbs = move_mode.parse_step1_chat(data, roles, paras, texts, trimmed=trimmed)
    assert sbs[0]["sources"] == [0, 1]
    assert sbs[1]["sources"] == [2, 3]
    assert len(trimmed) == 2
    assert {t["reason"] for t in trimmed} == {"non_contiguous", "outside_turn"}


def test_parse_step1_chat_guard_b_shared_multi_paragraph_reply() -> None:
    roles = ["user", "assistant"]
    texts = [
        "报表先不改。数据库就用 PostgreSQL。",
        "第一段：关于报表暂缓的回复。\n\n第二段：关于 PostgreSQL 的回复。",
    ]
    paras = [len(move_mode.paragraphs(t)) for t in texts]
    assert paras[1] == 2

    # Both sub-SBs of split M1 point to whole M2 without specifying M2.1 / M2.2
    data = [
        {
            "turns": "M1,M2",
            "from": "报表先不改。",
            "to": "报表先不改。",
            "text": "人决定报表先不改，助手确认。",
            "when": "before",
            "status": "confirmed",
        },
        {
            "turns": "M1,M2",
            "from": "数据库就用",
            "to": "PostgreSQL。",
            "text": "人选定 PostgreSQL，助手确认。",
            "when": "before",
            "status": "confirmed",
        },
    ]
    sbs = move_mode.parse_step1_chat(data, roles, paras, texts)
    # Guard B clears whole ownership of shared multi-paragraph reply M2 (index 1)
    assert sbs[0]["pointers"]["own"][1] == []
    assert sbs[1]["pointers"]["own"][1] == []


def test_blocks_json_roundtrip_and_extract_json_bare_quotes() -> None:
    blocks = (
        CompiledBlock(
            content="人聊早饭 [confirmed; before]",
            source_record_ids=("m:0",),
            lines=(LineOut(thread=None, after=None, committed=True, summary=None),),
            topic_break=False,
        ),
        CompiledBlock(
            content="人转聊代码 [confirmed; before]",
            source_record_ids=("m:2",),
            lines=(LineOut(thread=None, after=None, committed=True, summary=None),),
            topic_break=True,
        ),
    )
    payload = blocks_to_json(blocks)
    assert "break" not in payload["blocks"][0]
    assert payload["blocks"][1]["break"] is True
    restored = blocks_from_json(payload)
    assert restored[0].topic_break is False
    assert restored[1].topic_break is True

    # Bare ASCII quotes inside stretch summary string are recovered by _escape_bare_quotes
    broken = '{\n  "summary": "人说 "这个方案" 通过了"\n}'
    parsed = move_mode.extract_json(broken)
    assert "这个方案" in parsed["summary"]


def test_prompts_include_nb_spec_and_from_to_rules() -> None:
    for lang in ("zh", "en"):
        prompt = move_mode.step1_prompt_topic(
            lang, [{"role": "user", "text": "hello"}], [], blocks=True, steps=[]
        )
        assert '"from"' in prompt and '"to"' in prompt
        if lang == "zh":
            assert "新（断）" in prompt
            assert '"break":true' in prompt
        else:
            assert "new (break)" in prompt
            assert '"break":true' in prompt


def test_runtime_session_boundary_triggers_stretch_and_tracks_metrics(tmp_path: Path) -> None:
    # Window 1 (session s1, 2 SBs, no break, tail=True) -> 0 stretch calls
    # Window 2 (session s2, 1 SB, no break in Step 1, tail=True) -> session switch sets
    #   break[0]=True with n_open=2 -> sequence index 2 >= 2 -> triggers 1 stretch call!
    w1_step1 = (
        "ANALYSIS\n人与助手。\nM1：新：讨论 A\nM3：新：讨论 B\nJSON:\n"
        + json.dumps(
            [
                {
                    "turns": "M1-M2",
                    "text": "人讨论事项 A，助手给出建议。",
                    "when": "before",
                    "status": "confirmed",
                    "standing": False,
                },
                {
                    "turns": "M3-M4",
                    "text": "人接着讨论事项 B，助手回答。",
                    "when": "before",
                    "status": "confirmed",
                    "standing": False,
                },
            ],
            ensure_ascii=False,
        )
        + "\nSTOP: M4"
    )
    w2_step1 = (
        "ANALYSIS\n人与助手。\nM1：新：新会话事项 C\nM3：同 M1\nJSON:\n"
        + json.dumps(
            [
                {
                    "turns": "M1-M4",
                    "text": "人开启新会话讨论并补充事项 C，助手给出说明。",
                    "when": "before",
                    "status": "confirmed",
                    "standing": False,
                }
            ],
            ensure_ascii=False,
        )
        + "\nSTOP: M4"
    )
    w2_stretch = json.dumps(
        {
            "stretches": [
                {
                    "sbs": "o1-o2",
                    "from": None,
                    "closed": True,
                    "summary": "前因无，人与助手在会话一讨论 A 与 B，后果完成初步讨论。",
                },
                {"sbs": "s1", "from": None, "closed": False, "summary": ""},
            ],
            "settles": {},
        },
        ensure_ascii=False,
    )
    backend = FakeBackend([w1_step1, w2_step1, w2_stretch])
    compiler = SemanticCompiler(backend, scene="chat", blocks=True, agent_steps=True)
    cfg = RuntimeConfig(
        data_dir=tmp_path / "data",
        compiler={"type": "command", "argv": ["true"]},
        compile_window={"soft": 4, "hard": 4, "measure": "messages"},
        raw_base=True,
        raw_pieces=True,
    )
    rt = MemoryRuntime(cfg, compiler=compiler)

    # Add Window 1 (4 messages in session s1)
    t0_ms = int(datetime(2026, 12, 1, 10, 0, tzinfo=UTC).timestamp() * 1000)
    req1 = {
        "user_id": "u1",
        "session_id": "s1",
        "request_id": "r1",
        "messages": [
            {"role": "user", "content": "我们先看事项 A", "timestamp": t0_ms},
            {
                "role": "assistant",
                "content": "好的，事项 A 的建议如下。",
                "timestamp": t0_ms + 60_000,
            },
            {"role": "user", "content": "再看事项 B", "timestamp": t0_ms + 120_000},
            {
                "role": "assistant",
                "content": "好的，事项 B 这样处理。",
                "timestamp": t0_ms + 180_000,
            },
        ],
    }
    rt.add(req1)
    assert rt.stretch_calls == 0
    assert rt.stretch_skipped_no_bp == 1
    assert len(backend.calls) == 1

    # Add Window 2 (4 messages in s2 -> compiles with tail=True; session switch sets break[0]=True)
    req2 = {
        "user_id": "u1",
        "session_id": "s2",
        "request_id": "r2",
        "messages": [
            {"role": "user", "content": "新会话，聊聊事项 C", "timestamp": t0_ms + 7_200_000},
            {"role": "assistant", "content": "收到，事项 C 如下。", "timestamp": t0_ms + 7_260_000},
            {"role": "user", "content": "事项 C 补充一点", "timestamp": t0_ms + 7_320_000},
            {"role": "assistant", "content": "明白，已补充。", "timestamp": t0_ms + 7_380_000},
        ],
    }
    rt.add(req2)
    # Session boundary triggered stretch compilation once EVEN WITHOUT flush!
    assert rt.stretch_calls == 1
    assert len(backend.calls) == 3
    report = rt.tree_report()
    assert report[0]["stretch_calls"] == 1
    assert report[0]["stretch_skipped_no_bp"] == 1
    rt.close()


def test_extract_analysis_same_merges_and_check_step1_enforces_contiguous() -> None:
    raw_zh = (
        "ANALYSIS:\n"
        "人和助手讨论架构。\n"
        "M1：新：火山向量接入\n"
        "M3：同 M1\n"
        "M5：同 M1\n"
        "M7：新（断）：换题讨论日志\n"
        "M9：拆：第一件——新：甲；第二件——同 M7\n"
        "M11：同 M7\n"
        "JSON:\n[]"
    )
    # Only contiguous non-split M3->M1 and M5->M1 are enforced; M9 split resets active group
    assert move_mode.extract_analysis_same_merges(raw_zh) == [(0, 2), (0, 4)]

    raw_en = (
        "ANALYSIS:\n"
        "Person and assistant discuss DB.\n"
        "M1: new: pick postgres\n"
        "M3: same M1\n"
        "JSON:\n[]"
    )
    assert move_mode.extract_analysis_same_merges(raw_en) == [(0, 2)]

    roles = ["user", "assistant", "user", "assistant"]
    texts = ["用 PostgreSQL。", "好。", "还要加索引。", "好的。"]
    paras = [1, 1, 1, 1]
    split_json = [
        {
            "turns": "M1-M2",
            "text": "人决定用 PostgreSQL。",
            "when": "before",
            "status": "confirmed",
        },
        {"turns": "M3-M4", "text": "人要求加索引。", "when": "before", "status": "confirmed"},
    ]
    with pytest.raises(ValueError, match="M3->M1"):
        move_mode.check_step1_chat(split_json, roles, paras, texts, analysis_same=[(0, 2)])

    merged_json = [
        {
            "turns": "M1-M4",
            "text": "人决定用 PostgreSQL 并要求加索引，助手确认。",
            "when": "before",
            "status": "confirmed",
        }
    ]
    move_mode.check_step1_chat(merged_json, roles, paras, texts, analysis_same=[(0, 2)])
