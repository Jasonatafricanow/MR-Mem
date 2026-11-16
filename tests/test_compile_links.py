"""Compile-time links (user 11-11, design 4.2/4.6): step 1 writes each SB's links in the same
call that cuts the SBs; the stretch layer only closes courses and summarizes. Contracts tested
here, and the real failure modes they guard against:

  - only refs to an earlier place are accepted (N ids of STEPS, b ids of earlier SBs); anything
    else is dropped and logged - no cycle is possible;
  - an SB with no links stands alone: no code joins it to its neighbour (the old default);
  - an unrelated aside ("had baozi for dinner" in the middle of development) is not linked and
    does not cut the course in two;
  - fork copies (sessions sharing the same messages) are one step: they are not candidates for
    each other and never linked to each other.
"""

import json
import re
import sqlite3
from pathlib import Path

import pytest

from mr_mem_aml.compiler import SemanticCompiler, blocks_from_json, blocks_to_json
from mr_mem_aml.config import RuntimeConfig
from mr_mem_aml.moves import compiled_before, parse_after, parse_step1_chat
from mr_mem_aml.runtime import MemoryRuntime

pytest.importorskip("lce")


# --- the ref contract (parse) ------------------------------------------------------


def test_only_earlier_refs_are_accepted():
    invalid = []
    # 3 STEPS, this SB is the 3rd of the answer: b1, b2 earlier; b3 itself and b4 later
    got = parse_after(["N1", "N3", "b1", "b2", "b3", "b4", "N4", "N0", "x2", ""], 3, 3, invalid)
    assert got == ["N1", "N3", "b1", "b2"]
    assert invalid == ["b3", "b4", "N4", "N0", "x2", ""]


def test_no_links_written_means_none():
    assert parse_after(None, 5, 2) == []
    assert parse_after([], 5, 2) == []


def test_refs_are_deduplicated_and_bare_string_accepted():
    assert parse_after(["N2", "N2", "b1"], 3, 3) == ["N2", "b1"]
    assert parse_after("N2", 3, 1) == ["N2"]


def _sb(turns, text, after=None, **kw):
    row = {"turns": turns, "text": text, "when": "before", "status": "confirmed", **kw}
    if after is not None:
        row["after"] = after
    return row


def test_b_refs_name_the_json_order_and_are_renumbered_to_the_compiled_order():
    # the prompt numbers b by the JSON as written, and the model does (real run: 24 of 57 SBs
    # sat elsewhere once sorted, so reading b in the sorted order linked the wrong SBs).
    # JSON: b1 = X (M5), b2 = Y (M2-M3), Z (M6) links to b2 = Y. Sorted: Y, X, Z.
    data = [
        _sb("M5", "X"),
        _sb("M2-M3", "Y"),
        _sb("M6", "Z", after=["b2", "N1", "b3", "b9"]),
    ]
    roles = ["user", "assistant", "user", "assistant", "user", "assistant"]
    invalid = []
    out = parse_step1_chat(data, roles, n_steps=1, invalid=invalid)
    assert [b["situation"].split(" [")[0] for b in out] == ["Y", "X", "Z"]
    assert out[2]["after"] == ["b1", "N1"]  # Y, renumbered
    assert invalid == ["b3", "b9"]  # itself; not in the output


def test_a_b_ref_that_sorts_after_its_sb_is_dropped():
    # JSON: b1 = A (M1-M9, sorted last), B (M3) links to A: earlier in the JSON, later once
    # sorted - the tree takes links to earlier places only
    data = [_sb("M1-M9", "A"), _sb("M3", "B", after=["b1"])]
    invalid = []
    out = parse_step1_chat(data, ["user", "assistant"] * 5, n_steps=0, invalid=invalid)
    assert [b["situation"].split(" [")[0] for b in out] == ["B", "A"]
    assert out[0]["after"] == []
    assert invalid == ["b1"]


def test_a_link_to_a_dropped_sb_is_dropped():
    data = [
        _sb("M1", "kept"),
        _sb("M9", "no sources here"),  # M9 does not exist: the SB is dropped
        _sb("M3", "links to the dropped one", after=["b2"]),
    ]
    invalid = []
    out = parse_step1_chat(data, ["user", "assistant", "user"], n_steps=0, invalid=invalid)
    assert len(out) == 2
    assert out[1]["after"] == []
    assert "b2" in invalid


def test_a_link_to_itself_or_later_is_dropped():
    # compiled order: "starts earlier" is b1, "spans later" is b2; b2 names itself
    data = [
        _sb("M2-M3", "spans later", after=["b2"]),
        _sb("M1-M3", "starts earlier"),
    ]
    invalid = []
    out = parse_step1_chat(data, ["user", "assistant", "user"], n_steps=0, invalid=invalid)
    assert out[0]["situation"].startswith("starts earlier")
    assert out[1]["after"] == []
    assert invalid == ["b2"]


def test_compiled_before_renumbers_links_and_drops_the_cut_ones():
    sbs = [
        {"sources": [0], "under": None, "after": ["N1"]},
        {"sources": [1], "under": None, "after": ["b1", "N2"]},
        {"sources": [2], "under": None, "after": ["b2"]},  # cut: its words are past the stop
    ]
    keep = compiled_before(sbs, 2)
    assert len(keep) == 2
    assert keep[0]["after"] == ["N1"]
    assert keep[1]["after"] == ["b1", "N2"]
    # a kept SB linking to the cut one loses that link
    sbs[1]["after"] = ["b3"]
    assert compiled_before(sbs, 2)[1]["after"] == []


def test_the_prompt_shows_the_steps_and_asks_for_links():
    from mr_mem_aml.moves import step1_prompt_topic

    prompt = step1_prompt_topic(
        "zh",
        [{"role": "user", "text": "继续做登录页"}],
        [],
        steps=["N1 [2026-11-01 10:00 其他会话] 人决定先做登录页"],
    )
    assert "STEPS" in prompt and "N1 [2026-11-01 10:00 其他会话]" in prompt
    assert "after" in prompt and "不接是正常的" in prompt
    empty = step1_prompt_topic("zh", [{"role": "user", "text": "hi"}], [])
    assert "STEPS（更早的步骤" in empty and "：\n-\n" in empty  # the section is there, empty


# --- runtime: links on the graph, no default chain ----------------------------------


class LinkBackend:
    """Step 1 answers from a script: one SB per NEW message. ``links`` maps a message text to
    the SB texts it builds on (and "N<k>" refs pass through); the b numbers are worked out from
    the answer's order, as the contract says. The stretch layer puts every SB into one open
    stretch (as the live tests do)."""

    def __init__(self, links: dict[str, list[str]] | None = None, stretches=None):
        self.links = links or {}
        self.stretches = stretches
        self.prompts: list[str] = []

    def complete(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if re.search(r"\nSBS[:：]\n", prompt):
            if self.stretches is not None:
                return json.dumps(self.stretches)
            body = re.split(r"\nSBS[:：]\n", prompt, maxsplit=1)[1]
            sbs = len(re.findall(r"^s\d+\b", body, re.M))
            opened = len(re.findall(r"^o\d+\b", body, re.M))
            first = "o1" if opened else "s1"
            return json.dumps(
                {"stretches": [{"sbs": f"{first}-s{sbs}", "from": None, "closed": False}],
                 "settles": {}}
            )
        messages = []
        for line in re.split(r"\nNEW[:：]\n", prompt, maxsplit=1)[1].split("\n"):
            m = re.match(r"^\[M(\d+)[^\]]*?\s(\S+)\] ?(.*)$", line)
            if m:
                messages.append((int(m.group(1)), m.group(3)))
        position = {text: n for n, (_, text) in enumerate(messages, 1)}
        rows = []
        for k, text in messages:
            after = [
                ref
                if ref.startswith("N") or re.fullmatch(r"b\d+", ref)
                else f"b{position[ref]}"
                for ref in self.links.get(text, [])
                if ref.startswith("N") or re.fullmatch(r"b\d+", ref) or ref in position
            ]
            rows.append(_sb(f"M{k}", text, after=after or None))
        return "ANALYSIS: test\nJSON:\n" + json.dumps(rows, ensure_ascii=False) + \
            f"\nSTOP: M{len(messages)}"


def runtime(tmp_path: Path, backend, **kw) -> MemoryRuntime:
    config = RuntimeConfig(
        data_dir=tmp_path / "data",
        compiler={"type": "command", "argv": ["x"]},
        compile_window={"soft": 100, "hard": 200},
        scene="chat",
        **kw,
    )
    return MemoryRuntime(config, compiler=SemanticCompiler(backend, scene="chat"))


def add(rt, rid, session, *texts, start_minute=0):
    messages = [
        {"role": "user" if i % 2 == 0 else "assistant", "content": t,
         "timestamp": 1_690_000_000_000 + (start_minute + i) * 60_000}
        for i, t in enumerate(texts)
    ]
    return rt.add({"request_id": rid, "user_id": "u1", "session_id": session,
                   "messages": messages})


def graph(tmp_path: Path):
    """block content -> (parents' contents, children's contents), by the stored edges."""
    path = next((tmp_path / "data" / "lce_tree").rglob("lines.sqlite"))
    db = sqlite3.connect(path)
    content = {
        m: json.loads(p)["content"].split(" [")[0]
        for m, p in sqlite3.connect(tmp_path / "data" / "memory.sqlite")
        .execute("SELECT memory_id, payload FROM canonical_memory")
    }
    block_of_node = dict(db.execute("SELECT node_id, block_id FROM line_nodes"))
    parents, children = {}, {}
    for parent, child in db.execute("SELECT parent_node_id, child_node_id FROM line_edges"):
        p, c = content[block_of_node[parent]], content[block_of_node[child]]
        parents.setdefault(c, []).append(p)
        children.setdefault(p, []).append(c)
    db.close()
    return content, parents, children


def test_written_links_are_on_the_graph_and_unwritten_ones_are_not(tmp_path):
    # two courses fork from the first step and meet again at the last one (multi-parent)
    backend = LinkBackend(
        links={
            "继续做登录页": ["先把登录页做了"],
            "顺手修了导出": ["先把登录页做了"],
            "两件事都做完了": ["继续做登录页", "顺手修了导出"],
        }
    )
    rt = runtime(tmp_path, backend)
    try:
        add(rt, "r1", "s1", "先把登录页做了", "好的", "继续做登录页", "顺手修了导出",
            "两件事都做完了", "收到")
        rt.flush()
        content, parents, children = graph(tmp_path)
        assert set(content.values()) == {"先把登录页做了", "好的", "继续做登录页", "顺手修了导出",
                                         "两件事都做完了", "收到"}
        assert parents.get("继续做登录页") == ["先把登录页做了"]
        assert parents.get("顺手修了导出") == ["先把登录页做了"]
        assert sorted(parents.get("两件事都做完了", [])) == ["继续做登录页", "顺手修了导出"]
        # the assistant's answers and the last word were given no links: they stand alone
        assert "好的" not in parents and "收到" not in parents
        assert "先把登录页做了" not in parents
        # two calls per window, no third one for linking
        assert len(backend.prompts) == 2
    finally:
        rt.close()


def test_the_stretch_order_is_not_a_link(tmp_path):
    # one stretch over all SBs, as the old code chained them; none has links written
    backend = LinkBackend()
    rt = runtime(tmp_path, backend)
    try:
        add(rt, "r1", "s1", "甲", "乙", "丙", "丁")
        rt.flush()
        _, parents, _ = graph(tmp_path)
        assert parents == {}  # the old default joined each SB to the one before it
    finally:
        rt.close()


def test_an_unrelated_aside_is_not_linked_and_does_not_cut_the_course(tmp_path):
    backend = LinkBackend(
        links={"接着把编译做完": ["开始做编译"], "编译做完了": ["接着把编译做完"]},
        stretches={
            "stretches": [
                {"sbs": "s1-s2,s4-s5", "from": None, "closed": True,
                 "summary": "前因无，人和助手，何时略，做了编译，后果完成"},
            ],
            "settles": {},
        },
    )
    rt = runtime(tmp_path, backend)
    try:
        add(rt, "r1", "s1", "开始做编译", "好", "接着把编译做完", "晚上吃了包子，肉馅的",
            "编译做完了", "收到")
        rt.flush()
        _, parents, _ = graph(tmp_path)
        assert parents.get("接着把编译做完") == ["开始做编译"]
        assert parents.get("编译做完了") == ["接着把编译做完"]
        assert "晚上吃了包子，肉馅的" not in parents  # the aside stands alone
        # the aside did not cut the course: one stretch holds the development SBs
        rows = sqlite3.connect(tmp_path / "data" / "aml_source.sqlite").execute(
            "SELECT compiled FROM windows"
        ).fetchall()
        placement = json.loads(rows[0][0])["placement"]
        members = [t for t in placement["threads"] if t]
        assert len(set(members)) == 1
    finally:
        rt.close()


def test_invalid_refs_are_dropped_and_journaled(tmp_path):
    backend = LinkBackend(links={"乙": ["b9", "N7", "甲"]})
    rt = runtime(tmp_path, backend)
    try:
        add(rt, "r1", "s1", "甲", "乙")
        rt.flush()
        _, parents, _ = graph(tmp_path)
        assert parents.get("乙") == ["甲"]  # b1 kept; b9 and N7 do not exist
        rows = sqlite3.connect(tmp_path / "data" / "aml_source.sqlite").execute(
            "SELECT compiled FROM windows"
        ).fetchall()
        assembly = json.loads(rows[0][0])["assembly"]
        assert set(assembly["invalid_refs"]) == {"b9", "N7"}
    finally:
        rt.close()


def test_candidates_come_from_earlier_windows_and_other_sessions(tmp_path):
    backend = LinkBackend(links={"接着做登录页": ["N1"]})
    rt = runtime(tmp_path, backend)
    try:
        add(rt, "r1", "s1", "先做登录页", "好")
        rt.flush()
        add(rt, "r2", "s2", "接着做登录页", "在做", start_minute=10)
        rt.flush()
        _, parents, _ = graph(tmp_path)
        assert parents.get("接着做登录页") == ["先做登录页"]  # across sessions
        # the second window's prompt showed the earlier step with its N id
        second = [p for p in backend.prompts if "接着做登录页" in p and "STEPS" in p]
        assert second and re.search(r"N1 \[[^\]]*其他会话[^\]]*\] 先做登录页", second[0])
        # the N -> node mapping is journaled, so the compile can be replayed
        rows = sqlite3.connect(tmp_path / "data" / "aml_source.sqlite").execute(
            "SELECT compiled FROM windows ORDER BY first_seq"
        ).fetchall()
        known = json.loads(rows[1][0])["assembly"]["known"]
        assert "N1" in known
    finally:
        rt.close()


def test_only_earlier_steps_are_candidates(tmp_path):
    backend = LinkBackend()
    rt = runtime(tmp_path, backend)
    try:
        add(rt, "r1", "s1", "早先的话", "早先的回答")
        rt.flush()
        add(rt, "r2", "s1", "后来的话", "后来的回答", start_minute=10)
        rt.flush()
        second = [p for p in backend.prompts if "后来的话" in p and "STEPS" in p][0]
        steps_section = second.split("STEPS", 1)[1].split("CONTEXT", 1)[0]
        assert "早先的话" in steps_section
        assert "后来的话" not in steps_section  # nothing of this window or later
    finally:
        rt.close()


def test_a_journaled_compile_replays_its_links_without_a_model_call(tmp_path):
    backend = LinkBackend(links={"乙": ["b1"]})
    rt = runtime(tmp_path / "a", backend)
    try:
        add(rt, "r1", "s1", "甲", "乙")
        rt.flush()
        rows = sqlite3.connect(tmp_path / "a" / "data" / "aml_source.sqlite").execute(
            "SELECT window_id,user_id,first_seq,last_seq,compiled FROM windows"
        ).fetchall()
    finally:
        rt.close()
    replay = LinkBackend()
    rt = runtime(tmp_path / "b", replay)
    try:
        for r in rows:
            rt.source.put_window(r[0], r[1], r[2], r[3], json.loads(r[4]))
        add(rt, "r1", "s1", "甲", "乙")
        rt.flush()
        assert replay.prompts == []  # the journal answered both steps
        _, parents, _ = graph(tmp_path / "b")
        assert parents.get("乙") == ["甲"]
    finally:
        rt.close()


def test_an_older_journal_keeps_its_placement_links(tmp_path):
    """Compiled before 11-11: the blocks carry no links, placement's "after" still applies."""
    backend = LinkBackend()
    rt = runtime(tmp_path, backend)
    try:
        add(rt, "r1", "s1", "甲", "乙")
        rt.flush()
        row = sqlite3.connect(tmp_path / "data" / "aml_source.sqlite").execute(
            "SELECT window_id, compiled FROM windows"
        ).fetchone()
        compiled = json.loads(row[1])
        for b in compiled["blocks"]:
            b.pop("after", None)
        placement = compiled["placement"]
        placement.pop("links", None)
        placement["after"] = [[], ["b1"]]
        # re-apply the edited journal in a fresh store
    finally:
        rt.close()
    replay = LinkBackend()
    rt = runtime(tmp_path / "old", replay)
    try:
        rt.source.put_window(row[0], "u1", 1, 2, compiled)
        add(rt, "r1", "s1", "甲", "乙")
        rt.flush()
        _, parents, _ = graph(tmp_path / "old")
        assert parents.get("乙") == ["甲"]  # the old placement chain still reads
    finally:
        rt.close()


def test_blocks_round_trip_their_links():
    from mr_mem_aml.compiler import CompiledBlock

    blocks = (
        CompiledBlock(content="甲", source_record_ids=("r:0",), after=("N1", "b1")),
        CompiledBlock(content="乙", source_record_ids=("r:1",)),
    )
    back = blocks_from_json(blocks_to_json(blocks))
    assert back[0].after == ("N1", "b1")
    assert back[1].after == ()


def test_settles_and_links_in_one_window_name_their_own_steps(tmp_path):
    """Step 1's candidates and the stretch layer's settles were both numbered N1.. and merged
    into one map: a report settled whatever step 1 had called N1 (here a done step), and the
    plan it reported on stayed open."""

    class Backend(LinkBackend):
        def complete(self, prompt):
            if re.search(r"\nSBS[:：]\n", prompt) and "体检做完了" in prompt:
                self.prompts.append(prompt)
                body = re.split(r"\nSBS[:：]\n", prompt, maxsplit=1)[1]
                sbs = len(re.findall(r"^s\d+\b", body, re.M))
                opened = len(re.findall(r"^o\d+\b", body, re.M))
                first = "o1" if opened else "s1"
                s = next(int(m) for m in re.findall(r"^s(\d+)\b.*体检做完了", body, re.M))
                return json.dumps({"stretches": [{"sbs": f"{first}-s{sbs}", "from": None,
                                                  "closed": False}],
                                   "settles": {f"s{s}": ["N1"]}})  # IN PROGRESS N1: the plan
            out = super().complete(prompt)
            if "JSON:\n" in out:  # the plan is said as ahead
                out = out.replace('"text": "明天去体检", "when": "before"',
                                  '"text": "明天去体检", "when": "after"')
            return out

    backend = Backend(links={"接着做登录页": ["N1"]})
    rt = runtime(tmp_path, backend)
    try:
        add(rt, "r1", "s1", "先做登录页", "好", "明天去体检", "嗯")
        rt.flush()
        add(rt, "r2", "s1", "体检做完了", "好的", "接着做登录页", "嗯", start_minute=30)
        rt.flush()
        content, parents, _ = graph(tmp_path)
        assert parents.get("接着做登录页") == ["先做登录页"]  # step 1's N1
        memory = {v: k for k, v in content.items()}
        from datetime import UTC, datetime

        from mr_mem_aml.source_store import user_scope

        tense = rt.tree_for(user_scope("u1")).tense
        far = datetime(9999, 1, 1, tzinfo=UTC)
        assert tense.confirmed(memory["明天去体检"], far) is True  # the stretch layer's N1
    finally:
        rt.close()


@pytest.mark.parametrize("lang", ["zh", "en"])
def test_the_paragraph_mode_prompt_keeps_the_link_rule(lang):
    # with numbered paragraphs rule 8 is swapped for its block form; the swap once ran to the
    # next heading and took rule 9 with it, so no SB was ever linked in that mode
    from mr_mem_aml.moves import TOPIC_BLOCKS_RULE, step1_prompt_topic

    p = step1_prompt_topic(lang, [{"role": "user", "text": "x", "time": ""}], [], True, ["N1 [t] y"])
    assert TOPIC_BLOCKS_RULE[lang].strip() in p
    assert ("9. after 写" if lang == "zh" else "9. after:") in p
    assert "N1 [t] y" in p


def test_a_window_holding_a_session_that_started_with_the_first_still_has_candidates(tmp_path):
    # backfill: s2 began as early as s1 (sessions opened together, or a fork); one window holds
    # s1's next part and s2's start, so its first message is older than s1's steps. The cut
    # used to be that first message: no earlier step was ever a candidate.
    backend = LinkBackend(links={"登录页做完了": ["N1"], "另一件事": ["N1"]})
    rt = runtime(tmp_path, backend)
    try:
        add(rt, "r1", "s1", "先做登录页", "好", start_minute=1)
        rt.flush()
        add(rt, "r2", "s1", "登录页做完了", "嗯", start_minute=5)
        add(rt, "r3", "s2", "另一件事", "行")  # s2 starts at minute 0
        rt.flush()
        rows = sqlite3.connect(tmp_path / "data" / "aml_source.sqlite").execute(
            "SELECT compiled FROM windows ORDER BY first_seq"
        ).fetchall()
        assert len(rows) == 2  # s1's next part and s2's start in one window
        assert json.loads(rows[1][0])["assembly"].get("known")  # candidates were offered
        _, parents, _ = graph(tmp_path)
        assert parents.get("登录页做完了") == ["先做登录页"]
        # s2's step at minute 0 linked to a step said at minute 1, after it: dropped
        assert "另一件事" not in parents
    finally:
        rt.close()


def test_two_sbs_cut_from_one_message_can_be_linked(tmp_path):
    # paragraphs of one message go to different SBs; by messages they look like fork copies,
    # but copies only come from forked sessions: within one session the link stands
    class Backend(LinkBackend):
        def complete(self, prompt):
            if re.search(r"\nSBS[:：]\n", prompt):
                return super().complete(prompt)
            self.prompts.append(prompt)
            rows = [_sb("M1", "先定方案"), _sb("M1", "按方案改代码", after=["b1"])]
            return "ANALYSIS: test\nJSON:\n" + json.dumps(rows, ensure_ascii=False) + "\nSTOP: M1"

    rt = runtime(tmp_path, Backend())
    try:
        add(rt, "r1", "s1", "先定方案，然后按方案改代码")
        rt.flush()
        _, parents, _ = graph(tmp_path)
        assert parents.get("按方案改代码") == ["先定方案"]
    finally:
        rt.close()


def test_a_forks_shared_start_is_compiled_once_and_the_fork_joins_the_trunk(tmp_path):
    # user 11-13: s2 repeats s1's start (same role, words, time); those messages were compiled
    # in s1, so s2 compiles only what it goes on to say, which links to s1's step - one trunk
    backend = LinkBackend(links={"新的想法": ["N1"]})
    rt = runtime(tmp_path, backend)
    try:
        add(rt, "r1", "s1", "共享的消息一", "共享的回答一")
        rt.flush()
        add(rt, "r2", "s2", "共享的消息一", "共享的回答一", "新的想法", "好")  # same timestamps
        rt.flush()
        content, parents, _ = graph(tmp_path)
        assert [c for c in content.values() if c == "共享的消息一"] == ["共享的消息一"]  # once
        step1 = [p for p in backend.prompts if not re.search(r"\nSBS[:：]\n", p)]
        new = [p.split("\nNEW", 1)[1] for p in step1]
        assert sum("共享的消息一" in n for n in new) == 1  # the copy was not sent to the model
        assert parents.get("新的想法") == ["共享的消息一"]  # the fork goes on from s1's step
        assert rt.compile_copies == 1
    finally:
        rt.close()


class FakeEmbedding:
    """Deterministic vectors, so the retrieval path of the candidates runs without a provider."""

    def embed(self, text):
        import hashlib

        h = hashlib.sha256(text.encode("utf-8")).digest()
        return [b / 255 for b in h[:16]]


def test_candidates_with_vectors_and_many_steps_in_progress(tmp_path):
    # more than 6 steps in progress, all of them this session's recent steps: the older ones
    # are ranked by their vectors though already chosen (real run: KeyError, no candidates)
    plans = [f"计划第{i}件事" for i in range(8)]

    class Backend(LinkBackend):
        def complete(self, prompt):
            out = super().complete(prompt)
            for p in plans:
                out = out.replace(f'"text": "{p}", "when": "before", "status": "confirmed"',
                                  f'"text": "{p}", "when": "after", "status": "likely"')
            return out

    backend = Backend(links={"做完第一件": ["N1"]})
    rt = runtime(tmp_path, backend)
    rt.embedding = FakeEmbedding()
    try:
        add(rt, "r0", "s0", "别的会话的一件事", "好")  # not this session's: ranked by vectors
        rt.flush()
        add(rt, "r1", "s1", *plans, start_minute=5)
        rt.flush()
        add(rt, "r2", "s1", "做完第一件", "好", start_minute=60)
        rt.flush()
        rows = sqlite3.connect(tmp_path / "data" / "aml_source.sqlite").execute(
            "SELECT compiled FROM windows ORDER BY first_seq"
        ).fetchall()
        assert json.loads(rows[-1][0])["assembly"].get("known")  # candidates were built
    finally:
        rt.close()


def test_each_message_of_the_window_wakes_its_own_steps(tmp_path):
    # a report pasted early in a window that goes on to other things: the step it is about
    # (another session, another agent) must be a candidate; one mean of the last few messages
    # lost it (real run: the Codex review of a Claude commit)
    others = [f"另一件不相干的事{i}" for i in range(30)]
    backend = LinkBackend()
    rt = runtime(tmp_path, backend)
    rt.embedding = FakeEmbedding()
    try:
        add(rt, "r0", "claude", "提交了兜底默认打开", *others)
        rt.flush()
        tail = [x for i in range(8) for x in (f"后来的话{i}", "好")]
        add(rt, "r1", "codex", "提交了兜底默认打开", "我核对一下", *tail, start_minute=100)
        rt.flush()
        last = [p for p in backend.prompts if "我核对一下" in p and "STEPS" in p][-1]
        steps = last.split("STEPS", 1)[1].split("CONTEXT", 1)[0]
        assert re.search(r"N\d+ \[[^\]]*其他会话[^\]]*\] 提交了兜底默认打开", steps)
    finally:
        rt.close()


def test_steps_show_no_time_where_the_source_gave_none(tmp_path):
    # real run (BEAM, messages without times): STEPS showed the day the message was taken in,
    # and step 1 worked "next week" out from it
    backend = LinkBackend()
    rt = runtime(tmp_path, backend)
    try:
        for rid, texts in (("r1", ("先定方案", "好")), ("r2", ("按方案改代码", "改完了"))):
            rt.add({"request_id": rid, "user_id": "u1", "session_id": "s1", "messages": [
                {"role": "user" if i % 2 == 0 else "assistant", "content": t}
                for i, t in enumerate(texts)]})
            rt.flush()
        steps = [p.split("STEPS", 1)[1].split("NEW", 1)[0] for p in backend.prompts
                 if "按方案改代码" in p and "STEPS" in p]
        assert steps and "N1 [" in steps[-1]
        assert not re.search(r"N1 \[\d{4}-", steps[-1])
    finally:
        rt.close()


def test_a_course_of_one_sb_stands_alone_until_a_stretch_takes_it_up(tmp_path):
    # user 11-15: a closed course of one SB is no stretch and gets no summary (the SB is its
    # own); offered to later windows by its own sentence, it joins the stretch that takes it up
    class Backend(LinkBackend):
        def complete(self, prompt):
            if not re.search(r"\nSBS[:：]\n", prompt):
                return super().complete(prompt)
            self.prompts.append(prompt)
            if "端口又坏了" not in prompt:  # window 1: two courses of one SB, both closed
                rows = [{"sbs": "s1", "from": None, "closed": True, "summary": "修了端口"},
                        {"sbs": "s2", "from": None, "closed": True, "summary": "聊了午饭"}]
            else:  # window 2 takes up the SB standing alone
                t = re.search(r"^(T\d+): 修端口", prompt, re.M).group(1)
                rows = [{"sbs": "s1-s2", "from": t, "closed": True, "summary": "端口又修了一次"}]
            return json.dumps({"stretches": rows, "settles": {}}, ensure_ascii=False)

    rt = runtime(tmp_path, Backend())
    rt.embedding = FakeEmbedding()
    try:
        add(rt, "r1", "s1", "修端口", "聊午饭")
        rt.flush()
        db = sqlite3.connect(tmp_path / "data" / "aml_source.sqlite")
        assert db.execute("SELECT COUNT(*) FROM thread_members").fetchone()[0] == 0
        assert db.execute("SELECT COUNT(*) FROM threads WHERE summary!=''").fetchone()[0] == 0
        add(rt, "r2", "s1", "端口又坏了", "再查端口", start_minute=30)
        rt.flush()
        content, _, _ = graph(tmp_path)
        members = {content[m] for (m,) in db.execute("SELECT memory_id FROM thread_members")}
        assert members == {"修端口", "端口又坏了", "再查端口"}  # one stretch; lunch stays alone
        assert [s for (s,) in db.execute("SELECT summary FROM threads WHERE summary!=''")] == [
            "端口又修了一次"
        ]
    finally:
        rt.close()
