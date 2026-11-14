"""The design as told on 2026-11-13 (docs/LCE_DESIGN.md 5.5): cutting the SBs cuts the raw text;
a hit piece brings its SB by the index and an SB its pieces; the readout follows the message's
nature (the person's own words; the assistant summed up; pasted text left out)."""

import json
from datetime import datetime
from pathlib import Path

import pytest

from mr_mem_aml import line_read as lr
from mr_mem_aml import moves as mv
from mr_mem_aml.compiler import SemanticCompiler
from mr_mem_aml.config import RuntimeConfig
from mr_mem_aml.raw_arm import RawArm, RawUnit
from mr_mem_aml.runtime import MemoryRuntime
from tests.aml_live_backend import _SBS, LiveBackend

pytest.importorskip("lce")

SAID = (
    "Leave the quarterly report until next week.\n\n"
    "We will move the database to PostgreSQL.\n\n"
    "Here is the vendor note: Oracle licences rise by a fifth in January."
)


def test_a_message_several_sbs_come_from_is_cut_clean_between_them():
    sbs = mv.parse_step1_chat(
        [
            {"turns": "M1", "text": "The person puts the report off", "when": "after",
             "status": "likely"},
            {"turns": "M1.2-M1.3", "pasted": "M1.3", "text": "The person picks PostgreSQL",
             "when": "before", "status": "confirmed"},
        ],
        ["user"],
        [3],
        [SAID],
    )
    by = {b["situation"].split(" [")[0]: b["pointers"] for b in sbs}
    ((s, e),) = by["The person puts the report off"]["own"][0]
    assert SAID[s:e].strip() == "Leave the quarterly report until next week."  # what is left
    picked = by["The person picks PostgreSQL"]
    assert "".join(SAID[a:b] for a, b in picked["own"][0]).startswith("We will move")
    ((a, b),) = picked["pasted"][0]
    assert SAID[a:b].startswith("Here is the vendor note")


def test_a_messages_units_can_be_taken_out_again():
    arm = RawArm(None)
    t = datetime(2026, 11, 13)
    arm.add([RawUnit("raw:r1:0", "u", "User: report and PostgreSQL", "r1", t)])
    assert [u.unit_id for u, _ in arm.search("u", "PostgreSQL", 5)] == ["raw:r1:0"]
    arm.remove_record("r1")
    assert arm.search("u", "PostgreSQL", 5) == []
    arm.add([RawUnit("piece:r1:0:0", "u", "User: PostgreSQL", "r1", t, blocks=("b",))])
    assert [u.blocks for u, _ in arm.search("u", "PostgreSQL", 5)] == [("b",)]


def test_pasted_text_is_left_out_of_the_persons_words():
    a = SAID.index("Here is the vendor note")
    text = lr.own_words(SAID, None, [(a, len(SAID))], "en")
    assert "PostgreSQL" in text and "Oracle" not in text
    assert "pasted text here" in text
    assert lr.own_words(SAID, None, [], "en") == SAID  # nothing pasted: as it is


def test_the_stretches_the_question_points_to_lift_their_sbs():
    ranked = lr.rank_blocks(["r1"], lambda r: ["a"], [], stretch_hits=[["c", "d"], ["a"]])
    assert ranked[0] == "a"  # a raw hit and a located stretch
    assert set(ranked) == {"a", "c", "d"}


class TwoThings(LiveBackend):
    """Step 1: the person's message is two things and a pasted note; the reply is one."""

    def complete(self, prompt: str) -> str:
        if _SBS.search(prompt):
            return super().complete(prompt)
        sbs = [
            {"turns": "M1.1", "text": "The person puts the quarterly report off to next week",
             "when": "after", "status": "likely", "standing": False},
            {"turns": "M1.2-M1.3", "pasted": "M1.3",
             "text": "The person decides to move the database to PostgreSQL and pastes a vendor "
                     "note on licence costs", "when": "before", "status": "confirmed",
             "standing": False},
            {"turns": "M2", "text": "The assistant lists the migration steps", "when": "before",
             "status": "confirmed", "standing": False},
        ]
        return "ANALYSIS: test\nJSON:\n" + json.dumps(sbs) + "\nSTOP: M2"


def test_a_hit_piece_brings_its_own_sb_and_the_readout_follows_the_messages_nature(tmp_path: Path):
    config = RuntimeConfig(
        data_dir=tmp_path / "data",
        compiler={"type": "command", "argv": ["x"]},
        compile_window={"soft": 2, "hard": 4},
        scene="chat",
        raw_base=True,
        raw_pieces=True,
        line_read={"raw_k": 1, "sb_k": 1, "sbs": 1, "extend": 0, "assistant": "told",
                   "raw_of_sb": "hits", "hit_anchors": True, "raw_under_sb": True, "sb_raw": True},
    )
    rt = MemoryRuntime(config, compiler=SemanticCompiler(TwoThings(), scene="chat", blocks=True))
    try:
        rt.add({"request_id": "r1", "user_id": "u1", "session_id": "s1", "messages": [
            {"role": "user", "content": SAID, "timestamp": 1_690_000_000_000},
            {"role": "assistant", "content": "Step one: dump the schema. Step two: load it.",
             "timestamp": 1_690_000_060_000},
        ]})
        rt.flush()
        # the message is indexed by its pieces, each with its SB
        units = [u for u in rt.raw._by_id.values() if u.record_id.endswith(":0")]
        assert sorted(len(u.blocks) for u in units) == [1, 1] and all(u.spans for u in units)

        def read(query):
            found = rt.search({"user_id": "u1", "query": query, "top_k": 20})["data"]
            return "\n".join(i["content"] for i in found)

        report = read("when is the quarterly report due")
        assert "puts the quarterly report off" in report
        assert "Leave the quarterly report until next week." in report
        # the other piece of the same message is not brought along with the hit
        assert "We will move the database" not in report
        database = read("which database PostgreSQL")
        assert "decides to move the database" in database
        assert "We will move the database to PostgreSQL." in database  # the person's own words
        assert "Oracle licences" not in database and "pasted text here, 68" in database
        assert "Leave the quarterly report" not in database
        steps = read("dump the schema load")
        assert "lists the migration steps" in steps  # the assistant: its SB says what it said
        assert "Step one: dump the schema" in steps  # the words the question hit, as said
        assert "Step one: dump the schema" not in database  # not hit: its SB's line only
    finally:
        rt.close()


def test_the_sbs_found_are_counted_once_and_no_step_is_walked_to(tmp_path: Path):
    config = RuntimeConfig(
        data_dir=tmp_path / "data",
        compiler={"type": "command", "argv": ["x"]},
        compile_window={"soft": 2, "hard": 4},
        scene="chat",
        raw_base=True,
        raw_pieces=True,
        line_read={"raw_k": 5, "sb_k": 5, "sbs": 1, "by_stretch": True, "assistant": "told",
                   "raw_of_sb": "hits", "raw_under_sb": True, "sb_raw": True, "marks": False},
    )
    rt = MemoryRuntime(config, compiler=SemanticCompiler(TwoThings(), scene="chat", blocks=True))
    try:
        rt.add({"request_id": "r1", "user_id": "u1", "session_id": "s1", "messages": [
            {"role": "user", "content": SAID, "timestamp": 1_690_000_000_000},
            {"role": "assistant", "content": "Step one: dump the schema. Step two: load it.",
             "timestamp": 1_690_000_060_000},
        ]})
        rt.flush()
        found = rt.search({"user_id": "u1", "query": "which database PostgreSQL", "top_k": 20})
        text = "\n".join(i["content"] for i in found["data"])
        assert "decides to move the database" in text
        assert "We will move the database to PostgreSQL." in text  # the SB brings its words
        # five pieces were searched, one SB is given: not the other SB, nor its words
        assert "puts the quarterly report off" not in text
        assert "Leave the quarterly report" not in text
    finally:
        rt.close()


def test_of_a_long_reply_only_the_paragraphs_hit_are_given_under_its_sb(tmp_path: Path):
    reply = (
        "Step one: dump the schema with pg_dump and keep the file under version control. " * 5
        + "\n\n"
        + "Step two: load it into the new cluster and compare the row counts table by table. " * 5
        + "\n\n"
        + "Aside: the zebra enclosure at the city zoo reopens in spring after the renovation. " * 5
    )
    config = RuntimeConfig(
        data_dir=tmp_path / "data",
        compiler={"type": "command", "argv": ["x"]},
        compile_window={"soft": 2, "hard": 4},
        scene="chat",
        raw_base=True,
        raw_pieces=True,
        line_read={"raw_k": 1, "sb_k": 1, "sbs": 2, "by_stretch": True, "assistant": "told",
                   "raw_of_sb": "hits", "raw_under_sb": True, "sb_raw": True, "marks": False},
    )
    rt = MemoryRuntime(config, compiler=SemanticCompiler(TwoThings(), scene="chat", blocks=True))
    try:
        rt.add({"request_id": "r1", "user_id": "u1", "session_id": "s1", "messages": [
            {"role": "user", "content": SAID, "timestamp": 1_690_000_000_000},
            {"role": "assistant", "content": reply, "timestamp": 1_690_000_060_000},
        ]})
        rt.flush()
        found = rt.search({"user_id": "u1", "query": "zebra enclosure zoo", "top_k": 20})
        text = "\n".join(i["content"] for i in found["data"])
        assert "zebra enclosure" in text  # the paragraph hit, in the assistant's words
        assert "pg_dump" not in text  # not the rest of the reply
    finally:
        rt.close()


def test_the_assistants_words_can_be_kept_from_finding_sbs(tmp_path: Path):
    config = RuntimeConfig(
        data_dir=tmp_path / "data",
        compiler={"type": "command", "argv": ["x"]},
        compile_window={"soft": 2, "hard": 4},
        scene="chat",
        raw_base=True,
        raw_pieces=True,
        line_read={"raw_k": 1, "sb_k": 1, "sbs": 1, "by_stretch": True, "told_finds": False,
                   "assistant": "told", "raw_of_sb": "hits", "raw_under_sb": True,
                   "sb_raw": True, "marks": False},
    )
    rt = MemoryRuntime(config, compiler=SemanticCompiler(TwoThings(), scene="chat", blocks=True))
    try:
        rt.add({"request_id": "r1", "user_id": "u1", "session_id": "s1", "messages": [
            {"role": "user", "content": SAID, "timestamp": 1_690_000_000_000},
            {"role": "assistant", "content": "Step one: dump the schema. Step two: load it.",
             "timestamp": 1_690_000_060_000},
        ]})
        rt.flush()
        found = rt.search({"user_id": "u1", "query": "dump the schema load", "top_k": 20})
        text = "\n".join(i["content"] for i in found["data"])
        assert "lists the migration steps" not in text  # its words alone find no SB
    finally:
        rt.close()


def test_a_question_is_placed_on_parts_and_the_parts_converging_on_them_come_along():
    # user 11-15: the parts found first, then the parts joined to them by "takes up again"
    # (either way); a part no search found and nothing joins stays out
    lists = [["t3", "t3", "sb9"], ["t3", "t7"], ["t7", "t5"]]
    taken_up_from = {"t3": "t1", "t8": "t3", "t6": "t5"}
    assert lr.converging_parts(lists, taken_up_from, locate=2) == ["t3", "t1", "t8", "t7"]
    assert lr.converging_parts(lists, taken_up_from, locate=1) == ["t3", "t1", "t8"]
