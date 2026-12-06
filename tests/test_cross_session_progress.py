"""Cross-session state changes must end in dated, attributable user evidence."""

import json
import re
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from mr_mem.lce.path_a import BlockLines, TenseStore
from mr_mem_aml import line_read, moves
from mr_mem_aml.compiler import SemanticCompiler
from mr_mem_aml.config import RuntimeConfig
from mr_mem_aml.runtime import MemoryRuntime
from mr_mem_aml.server import RuntimeHost
from mr_mem_aml.source_store import user_scope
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
            ["user"] * 3,
            n_steps=1,
            invalid=invalid,
        )
    else:
        parsed = moves.parse_step1(
            {"moves": [dict(msg=m, move=t, **links) for m, t, links in rows]},
            ["user"] * 3,
            n_steps=1,
            invalid=invalid,
        )
    assert parsed[-1]["after"] == ["b2"]
    assert parsed[-1]["settles"] == ["b2", "N1"]
    assert set(invalid) == {"b2", "N4"}


def test_stopping_a_window_drops_and_remaps_both_kinds_of_refs():
    blocks = [
        {"sources": [4]},
        {"sources": [0]},
        {"sources": [1], "after": ["b1", "b2"], "settles": ["b1", "b2", "N1"]},
    ]
    last = moves.compiled_before(blocks, 2)[-1]
    assert last["after"] == ["b1"]
    assert last["settles"] == ["b1", "N1"]


def make_runtime(path, backend, scene="chat", *, size=2, **read):
    return MemoryRuntime(
        RuntimeConfig(
            data_dir=path,
            compiler={"type": "command", "argv": ["unused"]},
            compile_window={"soft": size, "hard": size, "measure": "messages"},
            scene=scene,
            raw_base=True,
            raw_pieces=True,
            line_read={
                "raw_k": 1,
                "sb_k": 1,
                "sbs": 1,
                "hit_anchors": False,
                "by_stretch": True,
                "assistant": "told",
                "told_finds": False,
                "sb_raw": True,
                "raw_of_sb": "hits",
                "raw_under_sb": True,
                "marks": False,
                **read,
            },
        ),
        compiler=SemanticCompiler(backend, attempts=1, scene=scene, blocks=True),
    )


def event(month, texts, *, session=None, uid="u", start=0):
    return {
        "request_id": f"r{month}-{start}",
        "session_id": session or f"s{month}",
        "user_id": uid,
        "messages": [
            {
                "role": role,
                "content": text,
                "timestamp": int(datetime(2026, month, 1, 12, tzinfo=UTC).timestamp() * 1000)
                + (i + start) * 60000,
            }
            for i, (role, text) in enumerate(texts)
        ],
    }


def exchange(scene, month, text):
    user, agent = ("user", text), ("assistant", "收到。")
    return event(month, [user, agent] if scene == "chat" else [agent, user])


def answer(scene, rows):
    if scene == "work":
        result = {
            "moves": [
                {"msg": "M2", "move": text, "happened": happened, "holder": "self", **extra}
                for text, happened, extra in rows
            ]
        }
        return json.dumps(result, ensure_ascii=False)
    result = [
        {
            "turns": "M1",
            "text": text,
            "when": "before" if happened else "after",
            "status": "confirmed" if happened else "likely",
            "holder": "self",
            **extra,
        }
        for text, happened, extra in rows
    ]
    return "ANALYSIS\nJSON:\n" + json.dumps(result, ensure_ascii=False)


def search_body(rt, *, top_k=100):
    items = rt.search({"user_id": "u", "query": "NAS", "top_k": top_k}, mode="path_a")["data"]
    return "\n".join(item["content"] for item in items)


@pytest.mark.parametrize("scene", ["chat", "work"])
@pytest.mark.parametrize("full_under", [0, 1500])
def test_settlement_delivers_dated_user_span_before_and_after_restart(tmp_path, scene, full_under):
    backend = FakeBackend(
        [
            answer(scene, [("A 迁移计划", False, {"stance": "plan"})]),
            answer(
                scene,
                [
                    (
                        "B 迁移完成",
                        True,
                        {"stance": "fact", "from": "B 已完成", "to": "B 已完成。"},
                    ),
                    (
                        "A 更改安排",
                        False,
                        {
                            "stance": "plan",
                            "after": ["N1"],
                            "settles": ["N1"],
                            "from": "A 延到周五",
                            "to": "周五。",
                        },
                    ),
                ],
            ),
        ]
    )
    rt = make_runtime(tmp_path, backend, scene, user_full_under=full_under)
    try:
        rt.add(exchange(scene, 3, "A 服务计划迁到 NAS。"))
        rt.flush("u")
        plan = rt.core.load_all()[0].memory_id
        rt.add(exchange(scene, 4, "B 已完成。A 延到周五。"))
        assert rt.compiler.backend_calls() == {"step1": 2, "stretch": 0}
        assert "N1 [" in backend.calls[-1] and "进行中]" in backend.calls[-1]
        tree = rt.tree_for(user_scope("u"))
        (change,) = tree.tense.settled_by(plan, datetime(2026, 5, 1, tzinfo=UTC))
        assert tree.tense.confirmed(change, datetime(2026, 5, 1, tzinfo=UTC)) is False
        assert plan in rt._read_fns(user_scope("u"), "u", "NAS")["parents"](change, "after")
        first = search_body(rt)
        assert any(
            "2026-04-01" in row.partition("] ")[0] and row.partition("] ")[2] == "A 延到周五。"
            for row in first.splitlines()
        )
        assert "B 已完成" not in first
        one = search_body(rt, top_k=1)
        assert "A 服务计划迁到 NAS。" in one and "A 延到周五。" in one
        assert "B 已完成" not in one
    finally:
        rt.close()
    rt = make_runtime(tmp_path, FakeBackend([]), scene, user_full_under=full_under)
    try:
        assert search_body(rt) == first
        assert search_body(rt, top_k=1) == one
        assert plan in rt._read_fns(user_scope("u"), "u", "NAS")["parents"](change, "after")
    finally:
        rt.close()


@pytest.mark.parametrize(
    ("holder", "stance"),
    [
        ("self", "question"),
        ("self", "hypothetical"),
        ("self", "affect"),
        ("assistant", "fact"),
        ("other", "fact"),
        ("peer", "fact"),
    ],
)
def test_unqualified_report_cannot_settle_plan(tmp_path, holder, stance):
    backend = FakeBackend(
        [
            answer("chat", [("A 迁移计划", False, {"stance": "plan"})]),
            answer(
                "chat",
                [("A 的近况", True, {"holder": holder, "stance": stance, "settles": ["N1"]})],
            ),
        ]
    )
    rt = make_runtime(tmp_path, backend)
    try:
        rt.add(exchange("chat", 3, "A 服务计划迁到 NAS。"))
        rt.flush("u")
        rt.add(exchange("chat", 4, "A 迁完了吗？"))
        assert rt.tree_for(user_scope("u")).tense.conn.execute(
            "SELECT count(*) FROM settled"
        ).fetchone() == (0,)
        assert "A 迁完了吗" not in search_body(rt)
    finally:
        rt.close()


def chat_blocks(*rows):
    return "ANALYSIS\nJSON:\n" + json.dumps(
        [
            {"turns": turns, "text": text, "when": "before", "status": "confirmed", **extra}
            for turns, text, extra in rows
        ],
        ensure_ascii=False,
    )


def test_assistant_only_can_never_emit_a_settlement_even_with_self_holder():
    [block] = moves.parse_step1_chat(
        [
            {
                "turns": "M1",
                "text": "任务已完成",
                "holder": "self",
                "stance": "fact",
                "after": ["N1"],
                "settles": ["N1"],
            }
        ],
        ["assistant"],
        n_steps=1,
        texts=["我已迁完。"],
    )
    assert block["after"] == ["N1"] and block["settles"] == []


def six_messages(month, *people):
    return event(
        month, [pair for text in people for pair in (("user", text), ("assistant", "好。"))]
    )


def test_same_window_settlement_only_targets_an_earlier_pending_block(tmp_path):
    pending = {"when": "after", "status": "likely", "stance": "plan"}
    backend = FakeBackend(
        [
            chat_blocks(
                ("M1-M2", "A 迁移计划", pending),
                ("M3-M4", "B 已完成", {}),
                ("M5-M6", "A 改期", {**pending, "after": ["b1"], "settles": ["b1", "b2", "b3"]}),
            )
        ]
    )
    rt = make_runtime(tmp_path, backend, size=6)
    try:
        rt.add(six_messages(3, "计划迁 A 到 NAS。", "B 已经完工。", "A 延到周五。"))
        memories = rt.core.load_all()

        def get(text):
            return next(m.memory_id for m in memories if text in m.content)

        tree = rt.tree_for(user_scope("u"))
        plan, change = get("A 迁移计划"), get("A 改期")
        edges = tree.tense.conn.execute("SELECT memory_id, by_memory_id FROM settled").fetchall()
        assert edges == [(plan, change)]
        # Reapplying via the core tree with a later batch clock keeps the evidence date.
        result = tree.apply(
            [BlockLines(change, (), ("N1",))],
            {"N1": tree.lines.nodes_for_state(plan)[0].node_id},
            datetime(2027, 1, 1, tzinfo=UTC),
            open_matters=False,
        )
        assert not result.failures
        assert tree.tense.settled_by(plan, datetime(2026, 4, 1, tzinfo=UTC)) == [change]
    finally:
        rt.close()


def test_stages_resolve_the_same_n_label_against_their_own_prompt(tmp_path):
    pending = {"when": "after", "status": "likely", "stance": "plan"}
    backend = FakeBackend(
        [
            chat_blocks(
                ("M1-M2", "ticket 已归档", {}),
                ("M3-M4", "A 计划", pending),
                ("M5-M6", "B 计划", pending),
            ),
            json.dumps({"stretches": [{"sbs": "o1-o3", "closed": True, "summary": "三月进展"}]}),
            chat_blocks(
                ("M1-M2", "A 和 B 一起改期", {**pending, "settles": ["N1", "N2"]}),
                ("M3-M4", "记下 ticket", {}),
                ("M5-M6", "讨论订票", {"break": True}),
            ),
            json.dumps(
                {
                    "stretches": [{"sbs": "s1-s2", "closed": True, "summary": "两项改期"}],
                    "settles": {"s1": ["N2"]},
                }
            ),
        ]
    )
    rt = make_runtime(tmp_path, backend, size=6)
    try:
        rt.add(six_messages(3, "ticket 已归档。", "A 计划迁到 NAS。", "B 计划上线。"))
        rt.flush("u")
        rt.add(six_messages(4, "A 和 B 都推迟。", "写进 ticket。", "换个话题，订票。"))
        # Step 1's N1 is an archived fact, N2 is A. Step 2's N2 is B.
        assert re.search(r"^N2 \[.*进行中\] A 计划", backend.calls[2], re.M)
        assert re.search(r"^N2\b.*B 计划", backend.calls[3], re.M)
        memories = {m.memory_id: m.content.split(" [")[0] for m in rt.core.load_all()}
        edges = rt.tree_for(user_scope("u")).tense.conn.execute(
            "SELECT memory_id, by_memory_id FROM settled"
        )
        assert {(memories[a], memories[b]) for a, b in edges} == {
            ("A 计划", "A 和 B 一起改期"),
            ("B 计划", "A 和 B 一起改期"),
        }
    finally:
        rt.close()


@pytest.mark.parametrize(
    "closing", ["boundary_with_step2", "boundary_no_step2", "flush", "pair_flush"]
)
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
                backend._answers.extend(
                    [
                        chat_blocks(
                            ("M1-M2", "记录工单", {}),
                            ("M3-M4", "确定负责人", {}),
                            ("M5-M6", "讨论订票", {"break": True}),
                        ),
                        json.dumps(
                            {
                                "stretches": [
                                    {"sbs": "s1-s2", "closed": True, "summary": "工单安排"},
                                    {"sbs": "s3", "closed": False},
                                ],
                                "settles": {"o1": ["N1"]},
                            }
                        ),
                    ]
                )
            else:
                backend._answers.append(chat_blocks(("M1-M6", "讨论工单", {})))
            rt.add(six_messages(5, "讨论工单。", "指派负责人。", "换话题，订票。"))
        else:
            if pair:
                backend._answers.append(
                    json.dumps(
                        {
                            "stretches": [
                                {"sbs": "o1-o2", "closed": True, "summary": "延期并开票"}
                            ],
                            "settles": {"o1": ["N1"]},
                        }
                    )
                )
            rt.flush("u")
        assert rt.compiler.backend_calls()["stretch"] == int(pair or step2_boundary)
        assert rt.tree_for(user_scope("u")).tense.settled_by(
            old,
            datetime(2026, 6, 1, tzinfo=UTC),
        ) == [april_id]
        if not pair:
            assert all(april_id not in t["members"] for t in rt.source.threads("u").values())
        assert any(
            "2026-04-01" in line.partition("] ")[0] and line.partition("] ")[2] == "延到周五。"
            for line in search_body(rt).splitlines()
        )
    finally:
        rt.close()


def test_both_stages_resolve_to_one_edge_at_the_setters_message_time(tmp_path):
    pending = {"when": "after", "status": "likely", "stance": "plan"}
    backend = FakeBackend(
        [
            chat_blocks(("M1-M6", "计划迁 A", pending)),
            chat_blocks(
                ("M1-M2", "A 改期", {**pending, "settles": ["N1"]}),
                ("M3-M4", "写工单", {}),
                ("M5-M6", "订车票", {"break": True}),
            ),
            json.dumps(
                {
                    "stretches": [{"sbs": "s1-s2", "closed": True, "summary": "改期并记录"}],
                    "settles": {"s1": ["N1"]},
                }
            ),
        ]
    )
    rt = make_runtime(tmp_path, backend, size=6)
    try:
        rt.add(six_messages(3, "计划迁 A 到 NAS。", "确认范围。", "记下。"))
        rt.flush("u")
        april = six_messages(4, "延到周五。", "记到工单。", "换话题，订票。")
        rt.add(april)
        rt.add(april)
        rows = (
            rt.tree_for(user_scope("u"))
            .tense.conn.execute("SELECT settled_at FROM settled")
            .fetchall()
        )
        assert rows == [(datetime(2026, 4, 1, 12, 1, tzinfo=UTC).isoformat(),)]
    finally:
        rt.close()


def test_historical_duplicate_edges_are_read_once_and_replay_uses_evidence_time(tmp_path):
    store = TenseStore(tmp_path / "historical.sqlite")
    t = datetime(2026, 4, 1, tzinfo=UTC)
    try:
        with store.conn:
            store.conn.executemany(
                "INSERT INTO settled VALUES (?, ?, ?)",
                [
                    ("a", (t + timedelta(minutes=m)).isoformat(), b)
                    for m, b in [(1, "b"), (2, "c"), (4, "b")]
                ],
            )
        assert store.settled_by("a", t + timedelta(minutes=5)) == ["b", "c"]
        store.settle("a", at=t, by="b")
        store.settle("a", at=t, by="b")
        assert store.settled_by("a", t) == ["b"]
        assert store.conn.execute("SELECT count(*) FROM settled").fetchone() == (2,)
    finally:
        store.close()


@pytest.mark.parametrize("legacy", [True, False])
def test_interrupted_window_replays_without_a_compile_or_a_second_edge(
    tmp_path, monkeypatch, legacy
):
    backend = FakeBackend(
        [
            answer("chat", [("A 迁移", False, {"stance": "plan"})]),
            answer("chat", [("A 改期", False, {"stance": "plan", "settles": ["N1"]})]),
        ]
    )
    rt = make_runtime(tmp_path, backend)
    try:
        rt.add(exchange("chat", 3, "A 服务计划迁到 NAS。"))
        rt.flush("u")

        def stop(*args, **kwargs):
            raise OSError("simulated interruption")

        if legacy:
            monkeypatch.setattr(rt, "_grow_moves", stop)
        else:
            monkeypatch.setattr(rt.source, "set_window_done", stop)
        with pytest.raises(OSError, match="simulated interruption"):
            rt.add(exchange("chat", 4, "A 延到周五。"))
        db = rt.source._conn
        wid, raw = db.execute(
            "SELECT window_id, compiled FROM windows WHERE status='compiled'"
        ).fetchone()
        data = json.loads(raw)
        assert data["assembly"]["open_refs"] == ["N1"]
        if legacy:
            del data["assembly"]["open_refs"]
            with db:
                db.execute(
                    "UPDATE windows SET compiled=? WHERE window_id=?", (json.dumps(data), wid)
                )
    finally:
        rt.close()
    rt = make_runtime(tmp_path, FakeBackend([]))
    try:
        rt.flush("u")
        assert rt.source.window(wid)[0] == "done"
        assert rt.tree_for(user_scope("u")).tense.conn.execute(
            "SELECT count(*) FROM settled"
        ).fetchone() == (1,)
        assert "A 延到周五。" in search_body(rt, top_k=1)
        assert rt.compiler.backend_calls() == {"step1": 0, "stretch": 0}
    finally:
        rt.close()


def test_two_hop_settlements_survive_reopen_and_leave_ordinary_after_out(tmp_path):
    class PromptBackend(FakeBackend):
        def complete(self, prompt):
            reply = super().complete(prompt)
            # N ids belong to this prompt and change as older steps are selected.
            for block in ("A 改期", "A 再次改期"):
                if f"<{block}>" in reply:
                    ref = re.search(rf"^(N\d+) \[[^\n]*进行中\] {block}$", prompt, re.M)
                    assert ref, prompt
                    reply = reply.replace(f"<{block}>", ref[1])
            return reply

    backend = PromptBackend(
        [
            answer("chat", [("A 迁移", False, {"stance": "plan"})]),
            answer("chat", [("A 改期", False, {"stance": "plan", "settles": ["N1"]})]),
        ]
    )
    rt = make_runtime(tmp_path, backend)
    try:
        rt.add(exchange("chat", 3, "A 服务计划迁到 NAS。"))
        rt.flush("u")
        (plan,) = rt.core.load_all()
        rt.add(exchange("chat", 4, "A 延到周五。"))
        rt.flush("u")
        tree = rt.tree_for(user_scope("u"))
        when = datetime(2026, 6, 1, tzinfo=UTC)
        (friday,) = tree.tense.settled_by(plan.memory_id, when)
        may = exchange("chat", 5, "A 改到周一。")
        backend._answers.append(
            answer(
                "chat",
                [
                    (
                        "A 再次改期",
                        False,
                        {
                            "stance": "plan",
                            "settles": ["<A 改期>"],
                        },
                    )
                ],
            )
        )
        rt.add(may)
        rt.flush("u")
        (monday,) = tree.tense.settled_by(friday, when)
        assert tree.tense.settled_by(plan.memory_id, when) == [friday]
        backend._answers.append(answer("chat", [("另一个任务", True, {"after": ["<A 再次改期>"]})]))
        rt.add(exchange("chat", 6, "B 在周三完成。"))
        sibling = next(m.memory_id for m in rt.core.load_all() if "另一个任务" in m.content)
        read = rt._read_fns(user_scope("u"), "u", "NAS")
        assert read["parents"](sibling, "after") == [monday]
        assert read["successors"](plan.memory_id) == [friday, monday]
        assert read["successors"](monday) == []
        assert read["successors"](sibling) == []
        before = search_body(rt, top_k=1)
        for month, sentence in [
            (3, "A 服务计划迁到 NAS。"),
            (4, "A 延到周五。"),
            (5, "A 改到周一。"),
        ]:
            assert any(
                f"2026-{month:02}-01" in row.partition("] ")[0]
                and row.partition("] ")[2] == sentence
                for row in before.splitlines()
            )
        assert "B 在周三" not in before
    finally:
        rt.close()

    host = RuntimeHost(lambda: make_runtime(tmp_path, FakeBackend([])))
    request = {"query": "NAS", "user_id": "u", "top_k": 1}
    try:
        (evidence,) = host.search(request, "path_a")["data"]
        assert evidence["content"] == before
        note = SimpleNamespace(notes=True, hits=1, note=lambda *_: "固定测试提示")
        host.call(setattr, host.runtime, "decision", note)
        (result,) = host.search(request, "path_a")["data"]
        assert (result["id"], result["content"]) == ("decision-note", "固定测试提示")
        assert host.call(host.runtime.compiler.backend_calls) == {"step1": 0, "stretch": 0}
    finally:
        host.close()
    rt = make_runtime(tmp_path, FakeBackend([]))
    try:
        assert search_body(rt, top_k=1) == before
        assert rt.compiler.backend_calls() == {"step1": 0, "stretch": 0}
    finally:
        rt.close()


@pytest.mark.parametrize("together", [True, False])
@pytest.mark.parametrize("raw_under", [True, False])
def test_tail_raw_uses_same_character_and_token_pools(together, raw_under):
    first = datetime(2026, 3, 1, 12, tzinfo=UTC)
    late = "B is done. A waits until Friday."
    steps = {
        "plan": line_read.Step("A plan", first, False, (1, 1)),
        "change": line_read.Step("A update", first + timedelta(days=31), False, (2, 1)),
    }
    raw = {
        b: line_read.RawMessage(text=t, role="user", time=steps[b].time, place=steps[b].place)
        for b, t in [("plan", "March memo " + "x" * 4000), ("change", late)]
    }
    groups = [list(steps)] if together else [[b] for b in steps]

    def render(chars, tokens=0, readout_tokens=0, raw_hits=()):
        items = line_read.compose_within(
            "NAS",
            ["plan"],
            raw_hits,
            step=steps.__getitem__,
            sources=lambda b: [b],
            message=raw.get,
            parents=lambda b: [],
            children=lambda b: [],
            successors=lambda b: ["change"] if b == "plan" else [],
            threads=lambda: {str(i): {"members": g, "summary": ""} for i, g in enumerate(groups)},
            pointers=lambda b: {
                "own": {b: [(late.index("A waits") if b == "change" else 0, len(raw[b].text))]},
                "chars": True,
                "parts": [],
            },
            blocks_of=lambda r: [r],
            lang="en",
            single_item=True,
            policy=line_read.LineReadPolicy(
                sbs=1,
                by_stretch=True,
                assistant="step",
                marks=False,
                raw_fill=0,
                raw_of_sb="hits",
                sb_raw=True,
                raw_under_sb=raw_under,
                sb_raw_chars=chars,
                sb_raw_tokens=tokens,
                readout_tokens=readout_tokens,
                user_full_under=1500,
            ),
        )
        return items[0]["content"]

    full = render(10000)
    old = next(line for line in full.splitlines() if "March memo" in line)
    charge = len(old)
    for chars, tokens in [(charge + 2, 0), (100, 0), (10000, line_read.estimate_tokens(old) + 1)]:
        output = render(chars, tokens)
        words = [row for row in output.splitlines() if "A waits" in row or "March memo" in row]
        assert len(words) == 1 and words[0].endswith("A waits until Friday.")
        assert "2026-04-01" in words[0] and "B is done" not in output
        assert sum(map(len, words)) <= chars
        assert not tokens or sum(map(line_read.estimate_tokens, words)) <= tokens
    assert "Friday" not in render(8)
    assert "Friday" not in render(10000, 2)
    assert "Friday" not in render(10000, 2, readout_tokens=10000)
    bounded = render(10000, readout_tokens=150)
    assert "Friday" in bounded and line_read.estimate_tokens(bounded) <= 150
    also_hit = render(10000, raw_hits=["change"])
    assert also_hit.count("A waits until Friday.") == 1 and "B is done" not in also_hit


def _drive_gen(gen):
    sent = None
    while True:
        try:
            call = gen.send(sent)
        except StopIteration as done:
            return done.value
        fn, *args = call
        sent = fn(*args)


def test_progress_candidates_per_anchor_dewrapped_and_split_entity_slots():
    from mr_mem_aml.runtime import _entity_tokens

    assert "A" in _entity_tokens("A 服务迁到 NAS")
    assert "a" not in _entity_tokens("have a coffee")
    assert "fnos" in _entity_tokens("冷备切到 fnOS 阵列")

    base = datetime(2026, 3, 1, tzinfo=UTC)
    recent = [f"recent_{i}" for i in range(6)]
    tree_open = SimpleNamespace(confirmed=lambda *_: False)

    # 1. Equal 4-slot check on 1A + 3B window + de-wrapped matter cache reuse (0 embed misses)
    old_1a3b = ["A_plan", "B_1", "B_2", "B_3", "B_4", "unrel"]
    keys_1 = old_1a3b + recent
    matter_of = {
        "A_plan": "A 服务迁到 NAS",
        "B_1": "B 任务一",
        "B_2": "B 任务二",
        "B_3": "B 任务三",
        "B_4": "B 任务四",
        "unrel": "无关事项",
        **{r: r for r in recent},
    }
    mem_1 = {
        k: SimpleNamespace(
            memory_id=k,
            content=f"人计划处理 {matter_of[k]}。",
            attributes=(("matter", matter_of[k]),),
            occurred_at=base + timedelta(days=i),
        )
        for i, k in enumerate(keys_1)
    }
    q_matters = ["A 延到周五", "B 进展一", "B 进展二", "B 进展三"]
    anchors_1 = [
        SimpleNamespace(content=f"人汇报 {q}。", attributes=(("matter", q),))
        for q in q_matters
    ]
    vec_1 = {matter_of[k]: (0.0, 1.0) for k in keys_1}
    vec_1.update({q: (0.0, 1.0) for q in q_matters})
    vec_1[matter_of["A_plan"]] = (1.0, 0.0)
    vec_1[matter_of["unrel"]] = (-1.0, 0.0)
    vec_1["A 延到周五"] = (1.0, 0.0)

    misses = []
    rt_1 = SimpleNamespace(
        core=SimpleNamespace(canonical=mem_1),
        embedding=True,
        _vectors=dict(vec_1),
        _embed_texts=lambda xs: misses.extend(xs) or [(0.0, 1.0) for _ in xs],
        _matter_text=MemoryRuntime._matter_text,
        _plain_sb=MemoryRuntime._plain_sb,
        _wake_lex_text=MemoryRuntime._wake_lex_text,
    )
    _, woken_4 = _drive_gen(
        MemoryRuntime._progress_candidates(
            rt_1,
            tree_open,
            {k: k for k in keys_1},
            anchors_1,
            at=base + timedelta(days=40),
            max_woken=4,
        )
    )
    assert "A_plan" in woken_4 and "unrel" not in woken_4
    assert misses == []  # de-wrapped matter hits _vectors directly without re-embedding plain_sb

    # 2. Single-char uppercase 'A' recalled at cosine 0 without matching lowercase English 'a'
    old_a = ["plan_A", "english_a", *[f"maint_{i}" for i in range(4)]]
    keys_a = old_a + recent
    texts_a = {
        "plan_A": "计划迁 A 服务",
        "english_a": "have a coffee",
        **{f"maint_{i}": f"常规巡检{i}" for i in range(4)},
        **{r: r for r in recent},
    }
    mem_a = {
        k: SimpleNamespace(
            memory_id=k,
            content=texts_a[k],
            attributes=(("matter", texts_a[k]),),
            occurred_at=base + timedelta(days=i),
        )
        for i, k in enumerate(keys_a)
    }
    vec_a = {texts_a[k]: (0.0, 1.0) for k in keys_a}
    vec_a["计划迁 A 服务"] = (1.0, 0.0)
    vec_a["have a coffee"] = (1.0, 0.0)
    q_a = "A 延到周五 and grab a snack"
    vec_a[q_a] = (0.0, 1.0)
    rt_a = SimpleNamespace(
        core=SimpleNamespace(canonical=mem_a),
        embedding=True,
        _vectors=vec_a,
        _embed_texts=lambda xs: [(0.0, 1.0) for _ in xs],
        _matter_text=MemoryRuntime._matter_text,
        _plain_sb=MemoryRuntime._plain_sb,
        _wake_lex_text=MemoryRuntime._wake_lex_text,
    )
    _, prog_a = _drive_gen(
        MemoryRuntime._progress_candidates(
            rt_a,
            tree_open,
            {k: k for k in keys_a},
            [SimpleNamespace(content=q_a, attributes=())],
            at=base + timedelta(days=40),
        )
    )
    assert "plan_A" in prog_a and "english_a" not in prog_a

    # 3. Rare entity 'fnOS' rescued via dedicated lexical slot despite 12 high-cosine competitors
    cand_13 = [f"vec_cand_{i:02d}" for i in range(12)] + ["fnos_plan"]
    keys_13 = cand_13 + recent
    texts_13 = {
        **{f"vec_cand_{i:02d}": f"高频常规任务{i:02d}" for i in range(12)},
        "fnos_plan": "冷备切到 fnOS 存储池",
        **{r: r for r in recent},
    }
    q_13 = ["fnOS 周五迁移"] + [f"锚点查询{i}" for i in range(1, 6)]
    vec_13 = {}
    for idx in range(6):
        q_vec = [0.0] * 7
        q_vec[idx] = 1.0
        vec_13[q_13[idx]] = tuple(q_vec)
        c1 = [0.0] * 7
        c1[idx], c1[6] = 0.8, 0.6
        c2 = [0.0] * 7
        c2[idx], c2[6] = 0.6, 0.8
        vec_13[texts_13[f"vec_cand_{2 * idx:02d}"]] = tuple(c1)
        vec_13[texts_13[f"vec_cand_{2 * idx + 1:02d}"]] = tuple(c2)
    vec_13[texts_13["fnos_plan"]] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    for r in recent:
        vec_13[r] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    mem_13 = {
        k: SimpleNamespace(
            memory_id=k,
            content=texts_13[k],
            attributes=(("matter", texts_13[k]),),
            occurred_at=base + timedelta(days=i),
        )
        for i, k in enumerate(keys_13)
    }
    rt_13 = SimpleNamespace(
        core=SimpleNamespace(canonical=mem_13),
        embedding=True,
        _vectors=vec_13,
        _embed_texts=lambda xs: [(0.0,) * 7 for _ in xs],
        _matter_text=MemoryRuntime._matter_text,
        _plain_sb=MemoryRuntime._plain_sb,
        _wake_lex_text=MemoryRuntime._wake_lex_text,
    )
    _, prog_13 = _drive_gen(
        MemoryRuntime._progress_candidates(
            rt_13,
            tree_open,
            {k: k for k in keys_13},
            [SimpleNamespace(content=q, attributes=(("matter", q),)) for q in q_13],
            at=base + timedelta(days=40),
            max_woken=12,
        )
    )
    woken_only = [b for b in prog_13 if b in cand_13]
    assert len(woken_only) == 12
    assert "fnos_plan" in woken_only


def test_link_steps_wakes_rare_entity_open_plan_across_sessions(tmp_path):
    rt = make_runtime(tmp_path, FakeBackend([]))
    try:
        base = datetime(2026, 3, 1, tzinfo=UTC)
        pool = {}
        # 1 older open plan on 'A' + 1 older open plan on 'fnOS' + 10 filler open plans
        items = [
            ("old_A", "计划把 A 服务迁到机房", True),
            ("old_en_a", "have a coffee break", True),
            ("old_fnos", "计划切到 fnOS 存储阵列", True),
            *[(f"open_{i}", f"常规待办事项编号{i:02d}", True) for i in range(8)],
        ]
        for idx, (eid, txt, is_open) in enumerate(items):
            pool[eid] = {
                "id": eid,
                "node": f"node:{eid}",
                "text": txt,
                "matter": txt,
                "at": base + timedelta(days=idx),
                "timed": True,
                "keys": frozenset({eid}),
                "session": f"s_{idx}",
                "mine": False,
                "open": is_open,
            }
        got = rt._link_steps(
            {
                "pool": pool,
                "sessions": {"s_now"},
                "queries": ["A 改到周五，另外 fnOS 迁完了 and grab a snack"],
                "tz": 0,
                "lang": "zh",
            }
        )
        known_nodes = set(got["known"].values())
        assert "node:old_A" in known_nodes
        assert "node:old_fnos" in known_nodes
        assert "node:old_en_a" not in known_nodes
    finally:
        rt.close()

