"""Cross-session state changes must end in dated, attributable user evidence."""

import json
from datetime import UTC, datetime, timedelta

import pytest

from mr_mem_aml import moves
from mr_mem_aml.compiler import SemanticCompiler
from mr_mem_aml.config import RuntimeConfig
from mr_mem_aml.runtime import MemoryRuntime
from mr_mem_aml.source_store import user_scope
from mr_mem.lce.path_a import TenseStore
from tests.test_nb_compiler import FakeBackend


@pytest.mark.parametrize("scene", ["chat", "work"])
def test_after_and_settles_share_original_json_numbering(scene):
    rows = [
        ("M2", "old B", {}),
        ("M8", "dropped", {}),
        ("M1", "old A", {}),
        ("M3", "B postponed", {"after": ["b1", "b2"], "settles": ["b1", "N1", "N4"]}),
    ]
    invalid = []
    if scene == "chat":
        parsed = moves.parse_step1_chat(
            [dict(turns=m, text=t, **links) for m, t, links in rows],
            ["user"] * 3, n_steps=1, invalid=invalid,
        )
    else:
        parsed = moves.parse_step1(
            {"moves": [dict(msg=m, move=t, **links) for m, t, links in rows]},
            ["user"] * 3, n_steps=1, invalid=invalid,
        )
    assert parsed[-1]["after"] == ["b2"]
    assert parsed[-1]["settles"] == ["b2", "N1"]
    assert set(invalid) == {"b2", "N4"}


def test_stopping_a_window_drops_and_remaps_both_kinds_of_refs():
    blocks = [{"sources": [4]}, {"sources": [0]},
              {"sources": [1], "after": ["b1", "b2"], "settles": ["b1", "b2", "N1"]}]
    last = moves.compiled_before(blocks, 2)[-1]
    assert last["after"] == ["b1"]
    assert last["settles"] == ["b1", "N1"]


def make_runtime(path, backend, scene="chat", *, size=2, **read):
    return MemoryRuntime(
        RuntimeConfig(
            data_dir=path, compiler={"type": "command", "argv": ["unused"]},
            compile_window={"soft": size, "hard": size, "measure": "messages"},
            scene=scene, raw_base=True, raw_pieces=True,
            line_read={"raw_k": 1, "sb_k": 1, "sbs": 1, "hit_anchors": False,
                       "by_stretch": True, "assistant": "told", "told_finds": False,
                       "sb_raw": True, "raw_of_sb": "hits", "raw_under_sb": True,
                       "marks": False, **read},
        ),
        compiler=SemanticCompiler(backend, attempts=1, scene=scene, blocks=True),
    )


def event(month, texts, *, session=None, uid="u", start=0):
    return {
        "request_id": f"r{month}-{start}", "session_id": session or f"s{month}", "user_id": uid,
        "messages": [
            {"role": role, "content": text,
             "timestamp": int(datetime(2026, month, 1, 12, tzinfo=UTC).timestamp() * 1000)
             + (i + start) * 60000}
            for i, (role, text) in enumerate(texts)
        ],
    }


def exchange(scene, month, text):
    user, agent = ("user", text), ("assistant", "收到。")
    return event(month, [user, agent] if scene == "chat" else [agent, user])


def answer(scene, rows):
    if scene == "work":
        result = {"moves": [
            {"msg": "M2", "move": text, "happened": happened, "holder": "self", **extra}
            for text, happened, extra in rows
        ]}
        return json.dumps(result, ensure_ascii=False)
    result = [
        {"turns": "M1", "text": text, "when": "before" if happened else "after",
         "status": "confirmed" if happened else "likely", "holder": "self", **extra}
        for text, happened, extra in rows
    ]
    return "ANALYSIS\nJSON:\n" + json.dumps(result, ensure_ascii=False)


def search_body(rt, *, top_k=100):
    items = rt.search({"user_id": "u", "query": "NAS", "top_k": top_k}, mode="path_a")["data"]
    return "\n".join(item["content"] for item in items)


@pytest.mark.parametrize("scene", ["chat", "work"])
def test_settlement_delivers_dated_user_span_before_and_after_restart(tmp_path, scene):
    backend = FakeBackend([
        answer(scene, [("A 迁移计划", False, {"stance": "plan"})]),
        answer(scene, [
            ("B 迁移完成", True, {"stance": "fact", "from": "B 已完成", "to": "B 已完成。"}),
            ("A 更改安排", False, {"stance": "plan", "after": ["N1"], "settles": ["N1"],
                              "from": "A 延到周五", "to": "周五。"}),
        ]),
    ])
    rt = make_runtime(tmp_path, backend, scene)
    try:
        rt.add(exchange(scene, 3, "A 服务计划迁到 NAS。"))
        rt.flush("u")
        plan = rt.core.load_all()[0].memory_id
        rt.add(exchange(scene, 4, "B 已完成。A 延到周五。"))
        assert rt.compiler.backend_calls() == {"step1": 2, "stretch": 0}
        assert "N1 [" in backend.calls[-1] and "进行中]" in backend.calls[-1]
        tree = rt.tree_for(user_scope("u"))
        change, = tree.tense.settled_by(plan, datetime(2026, 5, 1, tzinfo=UTC))
        assert tree.tense.confirmed(change, datetime(2026, 5, 1, tzinfo=UTC)) is False
        assert plan in rt._read_fns(user_scope("u"), "u", "NAS")["parents"](change, "after")
        first = search_body(rt)
        assert any("2026-04-01" in row.partition("] ")[0] and row.partition("] ")[2] == "A 延到周五。"
                   for row in first.splitlines())
        assert "B 已完成" not in first
    finally:
        rt.close()
    rt = make_runtime(tmp_path, FakeBackend([]), scene)
    try:
        assert search_body(rt) == first
        assert plan in rt._read_fns(user_scope("u"), "u", "NAS")["parents"](change, "after")
    finally:
        rt.close()


@pytest.mark.parametrize(("holder", "stance"), [
    ("self", "question"), ("self", "hypothetical"), ("self", "affect"),
    ("assistant", "fact"), ("other", "fact"), ("peer", "fact"),
])
def test_unqualified_report_cannot_settle_plan(tmp_path, holder, stance):
    backend = FakeBackend([
        answer("chat", [("A 迁移计划", False, {"stance": "plan"})]),
        answer("chat", [("A 的近况", True, {"holder": holder, "stance": stance, "settles": ["N1"]})]),
    ])
    rt = make_runtime(tmp_path, backend)
    try:
        rt.add(exchange("chat", 3, "A 服务计划迁到 NAS。"))
        rt.flush("u")
        rt.add(exchange("chat", 4, "A 迁完了吗？"))
        assert rt.tree_for(user_scope("u")).tense.conn.execute("SELECT count(*) FROM settled").fetchone() == (0,)
        assert "A 迁完了吗" not in search_body(rt)
    finally:
        rt.close()


def chat_blocks(*rows):
    return "ANALYSIS\nJSON:\n" + json.dumps([
        {"turns": turns, "text": text, "when": "before", "status": "confirmed", **extra}
        for turns, text, extra in rows
    ], ensure_ascii=False)


def six_messages(month, *people):
    return event(month, [pair for text in people for pair in (("user", text), ("assistant", "好。"))])


@pytest.mark.parametrize("closing", ["boundary_with_step2", "boundary_no_step2", "flush", "pair_flush"])
def test_singleton_and_pair_cleanup_preserve_state_changes(tmp_path, closing):
    pending = {"when": "after", "status": "likely", "stance": "plan"}
    plan = chat_blocks(("M1-M6", "计划迁 A", pending))
    pair = closing == "pair_flush"
    step2_boundary = closing == "boundary_with_step2"
    # The gated boundary and independent singleton flush must rely solely on Step 1.
    # When Step 2 runs, exercise its old o1 path independently as well.
    update = {**pending, **({} if step2_boundary or pair else {"settles": ["N1"]})}
    april = [("M1-M4" if pair else "M1-M6", "更改 A 的安排", update)]
    if pair:
        april.append(("M5-M6", "另开工单", {}))
    backend = FakeBackend([plan, chat_blocks(*april)])
    rt = make_runtime(tmp_path, backend, size=6)
    try:
        rt.add(six_messages(3, "A 服务计划迁到 NAS。", "仍按这个计划。", "先记下来。"))
        rt.flush("u")
        old = rt.core.load_all()[0].memory_id
        rt.add(six_messages(4, "A 的安排有变。", "延到周五。", "请另开工单。"))
        april_id = next(m.memory_id for m in rt.core.load_all() if "更改 A 的安排" in m.content)
        if closing.startswith("boundary"):
            if step2_boundary:
                backend._answers.extend([
                    chat_blocks(("M1-M2", "记录工单", {}), ("M3-M4", "确定负责人", {}),
                                ("M5-M6", "讨论订票", {"break": True})),
                    json.dumps({"stretches":[{"sbs":"s1-s2","closed":True,"summary":"工单安排"},
                                             {"sbs":"s3","closed":False}],
                                "settles":{"o1":["N1"]}}),
                ])
            else:
                backend._answers.append(chat_blocks(("M1-M6", "讨论工单", {})))
            rt.add(six_messages(5, "讨论工单。", "指派负责人。", "换话题，订票。"))
        else:
            if pair:
                backend._answers.append(json.dumps({
                    "stretches":[{"sbs":"o1-o2","closed":True,"summary":"延期并开票"}],
                    "settles":{"o1":["N1"]},
                }))
            rt.flush("u")
        assert rt.compiler.backend_calls()["stretch"] == int(pair or step2_boundary)
        assert rt.tree_for(user_scope("u")).tense.settled_by(
            old, datetime(2026, 6, 1, tzinfo=UTC),
        ) == [april_id]
        if not pair:
            assert all(april_id not in t["members"] for t in rt.source.threads("u").values())
        assert any("2026-04-01" in line.partition("] ")[0] and line.partition("] ")[2] == "延到周五。"
                   for line in search_body(rt).splitlines())
    finally:
        rt.close()


def test_both_stages_resolve_to_one_edge_at_the_setters_message_time(tmp_path):
    pending = {"when": "after", "status": "likely", "stance": "plan"}
    backend = FakeBackend([
        chat_blocks(("M1-M6", "计划迁 A", pending)),
        chat_blocks(("M1-M2", "A 改期", {**pending, "settles": ["N1"]}),
                    ("M3-M4", "写工单", {}), ("M5-M6", "订车票", {"break": True})),
        json.dumps({"stretches":[{"sbs":"s1-s2","closed":True,"summary":"改期并记录"}],
                    "settles":{"s1":["N1"]}}),
    ])
    rt = make_runtime(tmp_path, backend, size=6)
    try:
        rt.add(six_messages(3, "计划迁 A 到 NAS。", "确认范围。", "记下。"))
        rt.flush("u")
        april = six_messages(4, "延到周五。", "记到工单。", "换话题，订票。")
        rt.add(april)
        rt.add(april)
        rows = rt.tree_for(user_scope("u")).tense.conn.execute(
            "SELECT settled_at FROM settled"
        ).fetchall()
        assert rows == [(datetime(2026, 4, 1, 12, 1, tzinfo=UTC).isoformat(),)]
    finally:
        rt.close()


def test_historical_duplicate_edges_are_read_once_and_replay_uses_evidence_time(tmp_path):
    store = TenseStore(tmp_path / "historical.sqlite")
    t = datetime(2026, 4, 1, tzinfo=UTC)
    try:
        with store.conn:
            store.conn.executemany("INSERT INTO settled VALUES (?, ?, ?)", [
                ("a", (t + timedelta(minutes=m)).isoformat(), b)
                for m, b in [(1, "b"), (2, "c"), (4, "b")]
            ])
        assert store.settled_by("a", t + timedelta(minutes=5)) == ["b", "c"]
        store.settle("a", at=t, by="b")
        store.settle("a", at=t, by="b")
        assert store.settled_by("a", t) == ["b"]
        assert store.conn.execute("SELECT count(*) FROM settled").fetchone() == (2,)
    finally:
        store.close()
