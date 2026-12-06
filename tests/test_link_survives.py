"""Step 1's cross-window links reach the tree (12-03 replay of beam100k: 9 of 47
cross-session links were lost in code, not by the model)."""

from __future__ import annotations

import glob
import json
import sqlite3
from datetime import UTC, datetime

from mr_mem_aml.compiler import CompileError, SemanticCompiler
from mr_mem_aml.config import RuntimeConfig
from mr_mem_aml.runtime import MemoryRuntime


class FakeBackend:
    def __init__(self, answers: list[str]) -> None:
        self._answers = list(answers)
        self.calls: list[str] = []

    def complete(self, prompt: str) -> str:
        self.calls.append(prompt)
        if not self._answers:
            raise AssertionError("FakeBackend called more times than expected")
        answer = self._answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


def _step1(analysis: str, sbs: list[dict]) -> str:
    return (
        f"ANALYSIS\n人与助手。\n{analysis}\nJSON:\n"
        + json.dumps(
            [
                {"when": "before", "status": "confirmed", "standing": False, **sb}
                for sb in sbs
            ],
            ensure_ascii=False,
        )
        + "\nSTOP: M4"
    )


W1 = _step1(
    "M1：新：事项 A\nM3：新：事项 B",
    [
        {"turns": "M1-M2", "text": "人讨论事项 A，助手给出建议。"},
        {"turns": "M3-M4", "text": "人接着讨论事项 B，助手回答。"},
    ],
)
W2 = _step1(
    "M1：回 N1：事项 A 的结果",
    [{"turns": "M1-M4", "text": "人回来报告事项 A 的结果，助手确认。", "after": ["N1"]}],
)
STRETCH_OK = json.dumps(
    {
        "stretches": [
            {"sbs": "o1-o2", "from": None, "closed": True, "summary": "人讨论 A 与 B。"},
            {"sbs": "s1", "from": None, "closed": False, "summary": ""},
        ],
        "settles": {},
    },
    ensure_ascii=False,
)


def _run(tmp_path, stretch, *, w1_ms, w2_ms) -> list[tuple[str, str]]:
    backend = FakeBackend([W1, W2, stretch])
    compiler = SemanticCompiler(backend, scene="chat", blocks=True, agent_steps=True)
    cfg = RuntimeConfig(
        data_dir=tmp_path / "data",
        compiler={"type": "command", "argv": ["true"]},
        compile_window={"soft": 4, "hard": 4, "measure": "messages"},
        raw_base=True,
        raw_pieces=True,
        keep_raw_on_compile_failure=True,
    )
    rt = MemoryRuntime(cfg, compiler=compiler)

    def msgs(texts, ms):
        out = []
        for i, (role, text) in enumerate(texts):
            m = {"role": role, "content": text}
            if ms is not None:
                m["timestamp"] = ms + i * 60_000
            out.append(m)
        return out

    rt.add({"user_id": "u1", "session_id": "s1", "request_id": "r1", "messages": msgs(
        [("user", "先看事项 A"), ("assistant", "A 的建议如下。"),
         ("user", "再看事项 B"), ("assistant", "B 这样处理。")], w1_ms)})
    rt.add({"user_id": "u1", "session_id": "s2", "request_id": "r2", "messages": msgs(
        [("user", "事项 A 我做完了，结果是这样"), ("assistant", "好的，结果没问题。"),
         ("user", "那就这样"), ("assistant", "明白。")], w2_ms)})
    texts = {m.memory_id: m.content.split("\n")[0] for m in rt.core.canonical.load_all()}
    rt.close()
    edges = []
    for f in glob.glob(str(tmp_path / "data" / "**" / "lines.sqlite"), recursive=True):
        con = sqlite3.connect(f)
        nb = dict(con.execute("select node_id, block_id from line_nodes"))
        edges += [(texts[nb[p]], texts[nb[c]])
                  for p, c in con.execute("select parent_node_id, child_node_id from line_edges")]
        con.close()
    return edges


def _linked(edges) -> bool:
    return any("事项 A，" in p and "报告事项 A" in c for p, c in edges)


def test_step1_links_kept_when_step2_fails(tmp_path):
    t0 = int(datetime(2026, 12, 1, 10, 0, tzinfo=UTC).timestamp() * 1000)
    assert _linked(_run(tmp_path, CompileError("model down"), w1_ms=t0, w2_ms=t0 + 7_200_000))


def test_link_kept_when_only_one_side_has_a_source_time(tmp_path):
    # the earlier window gave no times (stamped at ingest, today); the later one is dated
    # 2024: the order taken in decides, not two different clocks
    t2024 = int(datetime(2024, 5, 5, tzinfo=UTC).timestamp() * 1000)
    assert _linked(_run(tmp_path, STRETCH_OK, w1_ms=None, w2_ms=t2024))
