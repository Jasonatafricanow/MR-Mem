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
        # direct query hit inside the pasted vendor note brings it out with provenance framing
        vendor = read("Oracle licences rise in January")
        assert "Oracle licences rise by a fifth in January." in vendor
        assert "Attached / pasted text" in vendor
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


def test_large_stretch_does_not_evict_direct_sb_hits_in_rank_blocks():
    # Stretch #1 has 15 SBs (s0..s14); direct SB V_matter search hit b1..b5 at ranks 1..5.
    # Only the closest step(s) of Stretch #1 compete at the top; ride-alongs s3..s14 must not
    # evict b2..b5 out of top-6.
    big_stretch = [f"s{i}" for i in range(15)]
    direct_sb = ["b1", "b2", "b3", "b4", "b5"]
    ranked = lr.rank_blocks([], lambda _: [], direct_sb, stretch_hits=[big_stretch])
    top6 = set(ranked[:6])
    assert {"b1", "b2", "b3", "b4"} <= top6
    assert "s0" in top6
    assert not ({"s3", "s4", "s5", "s10", "s14"} & top6)


def test_assistant_chunks_never_crowd_human_hits_out_of_finder_pool():
    # Even when 240 assistant chunks outnumber 1 human unit past pool=200, allow= filters before
    # BM25/dense pool truncation so the human unit still ranks #1.
    class SameDirEmbedding:
        def embed(self, text: str):
            return [1.0, 0.2] if "assistant" in text.lower() else [0.95, 0.2]

        def embed_many(self, texts):
            return [self.embed(t) for t in texts]

    arm = RawArm(SameDirEmbedding(), pool=200)
    t = datetime(2026, 11, 13)
    ai_units = [
        RawUnit(
            f"piece:a{i}:0:0",
            "u",
            f"Assistant: geometry formula geometry formula chunk {i}",
            f"a{i}",
            t,
            blocks=("ai_sb",),
        )
        for i in range(240)
    ]
    human_unit = RawUnit(
        "piece:h1:0:0", "u", "User: geometry formula target", "h1", t, blocks=("human_sb",)
    )
    arm.add([*ai_units, human_unit])

    unfiltered = [u.record_id for u, _ in arm.search("u", "geometry formula", 10)]
    assert "h1" not in unfiltered

    filtered = [
        u.record_id
        for u, _ in arm.search("u", "geometry formula", 10, allow=lambda u: u.record_id == "h1")
    ]
    assert filtered == ["h1"]


def test_generic_assistant_speaker_label_does_not_masquerade_as_human_peer(tmp_path: Path):
    config = RuntimeConfig(
        data_dir=tmp_path / "data",
        compiler={"type": "command", "argv": ["x"]},
        compile_window={"soft": 2, "hard": 4},
        scene="chat",
        raw_base=True,
        raw_pieces=True,
        line_read={
            "raw_k": 1,
            "sb_k": 1,
            "sbs": 1,
            "by_stretch": True,
            "told_finds": False,
            "assistant": "told",
            "raw_of_sb": "hits",
            "raw_under_sb": True,
            "sb_raw": True,
            "marks": False,
        },
    )
    rt = MemoryRuntime(config, compiler=SemanticCompiler(TwoThings(), scene="chat", blocks=True))
    try:
        rt.add(
            {
                "request_id": "r1",
                "user_id": "u1",
                "session_id": "s1",
                "messages": [
                    {
                        "role": "user",
                        "speaker": "user",
                        "content": SAID,
                        "timestamp": 1_690_000_000_000,
                    },
                    {
                        "role": "assistant",
                        "speaker": "assistant",
                        "content": "Step one: dump the schema. Step two: load it.",
                        "timestamp": 1_690_000_060_000,
                    },
                ],
            }
        )
        rt.flush()
        found = rt.search({"user_id": "u1", "query": "dump the schema load", "top_k": 20})
        text = "\n".join(i["content"] for i in found["data"])
        assert "lists the migration steps" not in text
        db = rt.search({"user_id": "u1", "query": "which database PostgreSQL", "top_k": 20})
        db_text = "\n".join(i["content"] for i in db["data"])
        assert "Step one: dump the schema" not in db_text
    finally:
        rt.close()


def test_compressed_standing_instruction_carries_its_own_raw_words():
    t = datetime(2026, 11, 13, 10, 0)
    raw_rules = (
        "Always begin with a warm conversational sentence, insert a paragraph break, "
        "format every list as bullet points with bold key terms, avoid robotic phrasing, "
        "and end with a motivational sentence containing a relevant emoji."
    )
    msgs = {
        "r0": lr.RawMessage(raw_rules, "user", t, (1, 1)),
        "r1": lr.RawMessage("Show me the books", "user", t, (1, 2)),
    }
    steps = {
        "st": lr.Step("The person sets conversational formatting rules", t, True, (1, 1)),
        "a": lr.Step("The person asks for books", t, True, (1, 2)),
    }
    items = lr.compose(
        "books",
        ["a"],
        ["r0", "r1"],
        step=steps.__getitem__,
        sources=lambda b: ["r0"] if b == "st" else ["r1"],
        parents=lambda b: [],
        children=lambda b: [],
        message=msgs.get,
        lang="en",
        policy=lr.LineReadPolicy(sb_raw=True, raw_under_sb=True, marks=False),
        standing=["st"],
        blocks_of=lambda r: ["st"] if r == "r0" else ["a"],
    )
    assert [i["id"] for i in items] == ["standing", "line:a"]
    assert "relevant emoji" in items[0]["content"]
    assert sum("relevant emoji" in i["content"] for i in items) == 1


def test_consecutive_pasted_document_chunks_coalesce_without_mid_sentence_headers():
    msgs = {
        "c1": lr.RawMessage("Invoice #10 - 2025 posters final", "user", None, (1, 1)),
        "c2": lr.RawMessage("payment - $5,600 Sent invoice", "user", None, (1, 2)),
        "c3": lr.RawMessage("Please reconstruct the schedule.", "user", None, (1, 3)),
    }
    steps = {"doc": lr.Step("The person pastes theatre invoices", None, True, (1, 1))}
    ptr = {
        "chars": True,
        "own": {"c3": [(0, len(msgs["c3"].text))]},
        "parts": [],
        "pasted": {
            "c1": [(0, len(msgs["c1"].text))],
            "c2": [(0, len(msgs["c2"].text))],
        },
    }
    pasted_map = {
        "c1": [(0, len(msgs["c1"].text))],
        "c2": [(0, len(msgs["c2"].text))],
        "c3": [],
    }
    items = lr.compose(
        "posters final payment schedule",
        ["doc"],
        ["c1"],
        hit_chars={"c1": [(0, len(msgs["c1"].text))]},
        step=steps.__getitem__,
        sources=lambda _: ["c1", "c2", "c3"],
        parents=lambda _: [],
        children=lambda _: [],
        message=msgs.get,
        lang="en",
        policy=lr.LineReadPolicy(
            raw_of_sb="hits", sb_raw=True, raw_under_sb=True, marks=False, assistant="told"
        ),
        pointers=lambda _: ptr,
        pasted=lambda r: pasted_map.get(r, ()),
        blocks_of=lambda _: ["doc"],
        relevance=lambda _: 0.9,
    )
    content = items[0]["content"]
    assert "[S1 #1 - S1 #2 Person] [Attached / pasted text]" in content
    assert "[S1 #1 - S1 #3 Person]" not in content
    assert "Invoice #10 - 2025 posters final payment - $5,600 Sent invoice" in content
    assert "[S1 #3 Person] Please reconstruct the schedule." in content
    assert content.count("[Attached / pasted text]") == 1


def test_pasted_attachment_never_swallows_adjacent_user_correction():
    msgs = {
        "c1": lr.RawMessage("Invoice #42 total due: $40", "user", None, (1, 1)),
        "c2": lr.RawMessage("Invoice is wrong, I paid $25", "user", None, (1, 2)),
    }
    steps = {
        "inv": lr.Step("The person pastes an invoice and corrects the amount", None, True, (1, 1))
    }
    ptr = {
        "chars": True,
        "own": {"c2": [(0, len(msgs["c2"].text))]},
        "parts": [],
        "pasted": {"c1": [(0, len(msgs["c1"].text))]},
    }
    pasted_map = {"c1": [(0, len(msgs["c1"].text))], "c2": []}
    items = lr.compose(
        "invoice paid $40 $25",
        ["inv"],
        ["c1", "c2"],
        hit_chars={"c1": [(0, len(msgs["c1"].text))], "c2": [(0, len(msgs["c2"].text))]},
        step=steps.__getitem__,
        sources=lambda _: ["c1", "c2"],
        parents=lambda _: [],
        children=lambda _: [],
        message=msgs.get,
        lang="en",
        policy=lr.LineReadPolicy(
            raw_of_sb="hits", sb_raw=True, raw_under_sb=True, marks=False, assistant="told"
        ),
        pointers=lambda _: ptr,
        pasted=lambda r: pasted_map.get(r, ()),
        blocks_of=lambda _: ["inv"],
        relevance=lambda _: 0.9,
    )
    content = items[0]["content"]
    assert "[S1 #1 Person] [Attached / pasted text]\nInvoice #42 total due: $40" in content
    assert "[S1 #2 Person] Invoice is wrong, I paid $25" in content
    assert "[S1 #1 - S1 #2 Person]" not in content
    assert content.count("[Attached / pasted text]") == 1


def test_blank_summary_stretch_uses_plain_line_header_instead_of_empty_part_summary():
    t1 = datetime(2026, 1, 10, 9, 0)
    msgs = {"r1": lr.RawMessage("Distance formula question", "user", t1, (1, 2))}
    steps = {"b1": lr.Step("The person asks about distance", t1, True, (1, 2))}
    threads = {"t_solo": {"summary": "", "members": ["b1"]}}
    items = lr.compose(
        "distance",
        ["b1"],
        ["r1"],
        step=steps.__getitem__,
        sources=lambda _: ["r1"],
        parents=lambda _: [],
        children=lambda _: [],
        message=msgs.get,
        lang="en",
        policy=lr.LineReadPolicy(
            by_stretch=True, sbs=1, sb_raw=True, raw_under_sb=True, marks=False, assistant="told"
        ),
        threads=lambda: threads,
        blocks_of=lambda _: ["b1"],
    )
    assert len(items) == 1
    assert items[0]["content"].startswith("[A line]\n")
    assert "[A part of a line" not in items[0]["content"]


@pytest.mark.parametrize(
    ("holder", "stance", "ai_given"),
    [
        ("self", "hypothetical", False),
        ("assistant", "claim", False),
        ("other", "claim", False),
        ("self", "critique", True),
        ("self", "claim", True),
    ],
)
def test_holder_and_stance_suppress_subordinate_assistant_raw_on_hypothetical_or_other_sbs(
    tmp_path: Path, holder: str, stance: str, ai_given: bool
):
    class StanceCompiler(LiveBackend):
        """Step 1: the person's message and the reply are one SB of the given holder/stance."""

        def complete(self, prompt: str) -> str:
            if _SBS.search(prompt):
                return super().complete(prompt)
            sbs = [
                {
                    "turns": "M1-M2",
                    "text": "The person poses a contact form case; the assistant names a tier",
                    "matter": "Contact form setup",
                    "logic": None,
                    "holder": holder,
                    "stance": stance,
                    "when": "before",
                    "status": "confirmed",
                    "standing": False,
                }
            ]
            return "ANALYSIS: test\nJSON:\n" + json.dumps(sbs) + "\nSTOP: M2"

    config = RuntimeConfig(
        data_dir=tmp_path / "data",
        compiler={"type": "command", "argv": ["x"]},
        compile_window={"soft": 2, "hard": 4},
        scene="chat",
        raw_base=True,
        raw_pieces=True,
        line_read={
            "raw_k": 5,
            "sb_k": 5,
            "sbs": 2,
            "by_stretch": True,
            "told_finds": False,
            "assistant": "told",
            "raw_of_sb": "hits",
            "raw_under_sb": True,
            "sb_raw": True,
            "marks": False,
        },
    )
    rt = MemoryRuntime(
        config, compiler=SemanticCompiler(StanceCompiler(), scene="chat", blocks=True)
    )
    try:
        rt.add(
            {
                "request_id": "r1",
                "user_id": "u1",
                "session_id": "s1",
                "messages": [
                    {
                        "role": "user",
                        "content": "Suppose hypothetically we tested a contact form workflow.",
                        "timestamp": 1_690_000_000_000,
                    },
                    {
                        "role": "assistant",
                        "content": "You could subscribe to the Formspree Gold enterprise tier.",
                        "timestamp": 1_690_000_060_000,
                    },
                ],
            }
        )
        rt.flush()
        res = rt.search({"user_id": "u1", "query": "contact form Formspree tier", "top_k": 20})
        text = "\n".join(i["content"] for i in res["data"])
        assert "Suppose hypothetically" in text
        # a hypothetical/other SB keeps the assistant's words out; critique/claim still gives them
        assert ("Formspree Gold enterprise tier" in text) is ai_given
        _, d_hits, _ = rt.decision_hits(
            {"user_id": "u1", "query": "contact form Formspree tier"}
        )
        d_text = "\n".join(h.content for h in d_hits)
        assert ("Formspree Gold enterprise tier" in d_text) is ai_given
    finally:
        rt.close()


def test_joint_assistant_unique_token_ranks_into_top_k_while_pure_ai_stays_silent(tmp_path: Path):
    import re

    class JointAndNoiseCompiler(LiveBackend):
        def complete(self, prompt: str) -> str:
            if _SBS.search(prompt):
                return super().complete(prompt)
            if "记住偏好：所有报表用表格输出" in prompt:
                sbs = [
                    {
                        "turns": "M1",
                        "text": "人要求所有报表默认使用表格格式输出",
                        "holder": "self",
                        "stance": "plan",
                        "when": "before",
                        "status": "confirmed",
                        "standing": True,
                    }
                ]
                return "ANALYSIS: st\nJSON:\n" + json.dumps(sbs, ensure_ascii=False) + "\nSTOP: M1"
            if "好，按这个费率和权限执行" in prompt:
                sbs = [
                    {
                        "turns": "M1-M2",
                        "text": "人确认采用助手建议的通道结算方案",
                        "holder": "self",
                        "stance": "plan",
                        "when": "before",
                        "status": "confirmed",
                        "standing": False,
                    },
                    {
                        "turns": "M3",
                        "text": "助手单独补充了内部测试档位",
                        "holder": "assistant",
                        "stance": "claim",
                        "when": "before",
                        "status": "confirmed",
                        "standing": False,
                    },
                ]
                return "ANALYSIS: ok\nJSON:\n" + json.dumps(sbs, ensure_ascii=False) + "\nSTOP: M3"
            m = re.search(r"干扰讨论#(\d+)", prompt)
            idx = m.group(1) if m else "0"
            sbs = [
                {
                    "turns": "M1",
                    "text": f"人提到日常费率接口方案杂项#{idx}",
                    "holder": "self",
                    "stance": "claim",
                    "when": "before",
                    "status": "confirmed",
                    "standing": False,
                }
            ]
            return "ANALYSIS: n\nJSON:\n" + json.dumps(sbs, ensure_ascii=False) + "\nSTOP: M1"

    config = RuntimeConfig(
        data_dir=tmp_path / "data",
        compiler={"type": "command", "argv": ["x"]},
        compile_window={"soft": 1, "hard": 2, "measure": "messages"},
        scene="chat",
        raw_base=True,
        raw_pieces=True,
        line_read={
            "raw_k": 30,
            "sb_k": 30,
            "sbs": 16,
            "by_stretch": True,
            "told_finds": False,
            "assistant": "told",
            "raw_of_sb": "hits",
            "hit_anchors": True,
            "raw_under_sb": True,
            "sb_raw": True,
            "marks": False,
        },
    )
    rt = MemoryRuntime(
        config, compiler=SemanticCompiler(JointAndNoiseCompiler(), scene="chat", blocks=True)
    )
    try:
        base_ts = 1_700_000_000_000
        # Standing instruction occupying slot 0
        rt.add(
            {
                "request_id": "req-st",
                "user_id": "u1",
                "session_id": "sess-st",
                "messages": [
                    {
                        "role": "user",
                        "content": "记住偏好：所有报表用表格输出",
                        "timestamp": base_ts,
                    }
                ],
            }
        )
        # 16 human distractor sessions sharing generic words ("费率", "接口", "方案")
        for i in range(16):
            rt.add(
                {
                    "request_id": f"req-noise-{i}",
                    "user_id": "u1",
                    "session_id": f"sess-noise-{i}",
                    "messages": [
                        {
                            "role": "user",
                            "content": f"干扰讨论#{i}：普通费率与接口方案例行复盘说明。",
                            "timestamp": base_ts + (i + 1) * 60_000,
                        }
                    ],
                }
            )
        # Joint SB: only assistant mentions "0.12‰" and "只读"; M3 is pure-assistant SB
        rt.add(
            {
                "request_id": "req-target",
                "user_id": "u1",
                "session_id": "sess-target",
                "messages": [
                    {
                        "role": "user",
                        "content": "好，按这个费率和权限执行",
                        "timestamp": base_ts + 20 * 60_000,
                    },
                    {
                        "role": "assistant",
                        "content": "已确认：通道手续费率 0.12‰，生产查询接口设为只读。",
                        "timestamp": base_ts + 20 * 60_000 + 10_000,
                    },
                    {
                        "role": "assistant",
                        "content": "纯助手补充：测试环境虚设费率 9.99‰。",
                        "timestamp": base_ts + 20 * 60_000 + 20_000,
                    },
                ],
            }
        )
        rt.flush()

        res = rt.search({"user_id": "u1", "query": "费率 接口 0.12‰ 只读", "top_k": 8})
        assert len(res["data"]) <= 8
        assert res["data"][0]["id"] == "standing"
        text = "\n".join(i["content"] for i in res["data"])
        assert "0.12‰" in text and "只读" in text

        # Pure-assistant SB alone stays silent even on its exact token
        pure_res = rt.search({"user_id": "u1", "query": "9.99‰ 虚设费率", "top_k": 8})
        pure_text = "\n".join(i["content"] for i in pure_res["data"])
        assert "9.99‰" not in pure_text
    finally:
        rt.close()


def test_sub_ai_fetches_orphan_adjacent_assistant_reply_without_crossing_owned_sb(tmp_path: Path):
    class OrphanReplyCompiler(LiveBackend):
        def complete(self, prompt: str) -> str:
            if _SBS.search(prompt):
                return super().complete(prompt)
            # M1 (user question) compiled alone; M2 (assistant reply) left orphan (no SB)!
            # M3 (user) and M4 (assistant) each have their own distinct SB.
            sbs = [
                {
                    "turns": "M1",
                    "text": "人询问缓存熔断阈值配置",
                    "holder": "self",
                    "stance": "question",
                    "when": "before",
                    "status": "confirmed",
                    "standing": False,
                },
                {
                    "turns": "M3",
                    "text": "人确认数据库迁移排期",
                    "holder": "self",
                    "stance": "plan",
                    "when": "before",
                    "status": "confirmed",
                    "standing": False,
                },
                {
                    "turns": "M4",
                    "text": "助手列出迁移校验脚本清单",
                    "holder": "assistant",
                    "stance": "fact",
                    "when": "before",
                    "status": "confirmed",
                    "standing": False,
                },
            ]
            return "ANALYSIS: o\nJSON:\n" + json.dumps(sbs, ensure_ascii=False) + "\nSTOP: M4"

    config = RuntimeConfig(
        data_dir=tmp_path / "data",
        compiler={"type": "command", "argv": ["x"]},
        compile_window={"soft": 4, "hard": 8, "measure": "messages"},
        scene="chat",
        raw_base=True,
        raw_pieces=True,
        line_read={
            "raw_k": 5,
            "sb_k": 5,
            "sbs": 2,
            "by_stretch": True,
            "told_finds": False,
            "assistant": "told",
            "raw_of_sb": "hits",
            "hit_anchors": True,
            "raw_under_sb": True,
            "sb_raw": True,
            "marks": False,
        },
    )
    rt = MemoryRuntime(
        config, compiler=SemanticCompiler(OrphanReplyCompiler(), scene="chat", blocks=True)
    )
    try:
        rt.add(
            {
                "request_id": "req-o",
                "user_id": "u1",
                "session_id": "s1",
                "messages": [
                    {
                        "role": "user",
                        "content": "缓存熔断阈值具体定在多少？",
                        "timestamp": 1_700_000_000_000,
                    },
                    {
                        "role": "assistant",
                        "content": "缓存熔断阈值定为 3.5%，触发后自动降级。",
                        "timestamp": 1_700_000_060_000,
                    },
                    {
                        "role": "user",
                        "content": "数据库迁移排期定在周五晚。",
                        "timestamp": 1_700_000_120_000,
                    },
                    {
                        "role": "assistant",
                        "content": "数据库迁移校验脚本：运行 verify_schema.py 检查索引。",
                        "timestamp": 1_700_000_180_000,
                    },
                ],
            }
        )
        rt.flush()

        # Orphan seq+1 assistant reply is fetched under human question SB via sub_ai
        q_res = rt.search({"user_id": "u1", "query": "缓存熔断阈值", "top_k": 10})
        q_text = "\n".join(i["content"] for i in q_res["data"])
        assert "缓存熔断阈值定为 3.5%" in q_text

        # Owned independent assistant SB (M4) is NOT cross-pulled onto M3
        db_res = rt.search({"user_id": "u1", "query": "数据库迁移排期", "top_k": 10})
        db_text = "\n".join(i["content"] for i in db_res["data"])
        assert "数据库迁移排期定在周五晚" in db_text
        assert "verify_schema.py" not in db_text
    finally:
        rt.close()


def test_search_per_request_include_standing_and_readout_tokens_override(tmp_path: Path):
    from mr_mem_aml.runtime import InvalidRequest

    class StandingAndWorkCompiler(LiveBackend):
        def complete(self, prompt: str) -> str:
            if _SBS.search(prompt):
                return super().complete(prompt)
            if "偏好使用深色主题和等宽字体" in prompt:
                sbs = [
                    {
                        "turns": "M1",
                        "text": "人偏好编辑器使用深色主题与等宽字体",
                        "holder": "self",
                        "stance": "plan",
                        "when": "before",
                        "status": "confirmed",
                        "standing": True,
                    }
                ]
                return "ANALYSIS: st\nJSON:\n" + json.dumps(sbs, ensure_ascii=False) + "\nSTOP: M1"
            sbs = [
                {
                    "turns": "M1",
                    "text": "人记录服务压测与容量评估细节",
                    "holder": "self",
                    "stance": "fact",
                    "when": "before",
                    "status": "confirmed",
                    "standing": False,
                }
            ]
            return "ANALYSIS: w\nJSON:\n" + json.dumps(sbs, ensure_ascii=False) + "\nSTOP: M1"

    config = RuntimeConfig(
        data_dir=tmp_path / "data",
        compiler={"type": "command", "argv": ["x"]},
        compile_window={"soft": 1, "hard": 2, "measure": "messages"},
        scene="chat",
        raw_base=True,
        raw_pieces=True,
        line_read={
            "raw_k": 10,
            "sb_k": 10,
            "sbs": 4,
            "by_stretch": True,
            "told_finds": False,
            "assistant": "told",
            "raw_of_sb": "hits",
            "hit_anchors": True,
            "raw_under_sb": True,
            "sb_raw": True,
            "marks": False,
            "readout_tokens": 110000,
        },
    )
    rt = MemoryRuntime(
        config, compiler=SemanticCompiler(StandingAndWorkCompiler(), scene="chat", blocks=True)
    )
    try:
        base_ts = 1_700_000_000_000
        rt.add(
            {
                "request_id": "req-st",
                "user_id": "u1",
                "session_id": "s-st",
                "messages": [
                    {
                        "role": "user",
                        "content": "以后默认偏好使用深色主题和等宽字体来排版代码。",
                        "timestamp": base_ts,
                    }
                ],
            }
        )
        for i in range(4):
            rt.add(
                {
                    "request_id": f"req-w{i}",
                    "user_id": "u1",
                    "session_id": f"s-w{i}",
                    "messages": [
                        {
                            "role": "user",
                            "content": f"压测批次#{i}：服务压测与容量评估详细日志，"
                            + "记录各节点并发吞吐与内存水位基线数据。" * 15,
                            "timestamp": base_ts + (i + 1) * 60_000,
                        }
                    ],
                }
            )
        rt.flush()

        # Default includes standing at slot 0
        default_res = rt.search({"user_id": "u1", "query": "服务压测容量评估", "top_k": 5})
        assert any(i["id"] == "standing" for i in default_res["data"])

        # Per-request include_standing=False & readout_tokens=1200 omits standing and bounds tokens
        off_res = rt.search(
            {
                "user_id": "u1",
                "query": "服务压测容量评估",
                "top_k": 5,
                "include_standing": False,
                "readout_tokens": 1200,
            }
        )
        assert all(i["id"] != "standing" for i in off_res["data"])
        total_toks = sum(lr.estimate_tokens(i["content"]) for i in off_res["data"])
        assert total_toks <= 1400

        # Directly querying the preference still recalls it as a normal line: item
        pref_res = rt.search(
            {
                "user_id": "u1",
                "query": "深色主题 等宽字体",
                "top_k": 5,
                "include_standing": False,
                "readout_tokens": 1200,
            }
        )
        assert all(i["id"] != "standing" for i in pref_res["data"])
        line_items = [i for i in pref_res["data"] if i["id"].startswith("line:")]
        assert any("深色主题" in i["content"] for i in line_items)

        # Invalid types raise InvalidRequest (HTTP 400)
        with pytest.raises(InvalidRequest, match="include_standing"):
            rt.search({"user_id": "u1", "query": "q", "include_standing": "no"})
        with pytest.raises(InvalidRequest, match="readout_tokens"):
            rt.search({"user_id": "u1", "query": "q", "readout_tokens": -1})
        with pytest.raises(InvalidRequest, match="readout_tokens"):
            rt.search({"user_id": "u1", "query": "q", "readout_tokens": True})
    finally:
        rt.close()




