"""Stage 3B readout conversion upgrades:
1. Scoped chronological ordering (inside stretches and across explicit settled_by/after/origin
   causal chains, without global-sort distractor promotion on point queries; auto timeline mode
   only when the query explicitly asks for chronological event ordering).
2. Cross-stretch submodular MMR anchor diversity (preventing verbose single-stretch monopoly and
   unsettled >0.88 near-duplicate redundancy while preserving top-2 hits and settled updates).
3. Memory-side forget_scope raw sealing gate (with later user re-affirmation un-sealing and
   intact physical AMLSourceStore) + unadopted (holder='self', stance='question') assistant raw
   tightening.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from mr_mem_aml import line_read as lr
from mr_mem_aml.compiler import SemanticCompiler
from mr_mem_aml.config import RuntimeConfig
from mr_mem_aml.runtime import MemoryRuntime
from tests.aml_live_backend import _SBS, LiveBackend

pytest.importorskip("lce")


def test_policy_validates_stage3b_fields():
    pol = lr.LineReadPolicy.of({})
    assert pol.chronology == "auto"
    assert pol.mmr_lambda == pytest.approx(0.72)
    assert pol.mmr_dup_sim == pytest.approx(0.88)
    assert pol.tight_question_ai is True

    with pytest.raises(ValueError, match="chronology"):
        lr.LineReadPolicy.of({"chronology": "invalid"})
    with pytest.raises(ValueError, match="mmr_lambda"):
        lr.LineReadPolicy.of({"mmr_lambda": 0.0})
    with pytest.raises(ValueError, match="mmr_lambda"):
        lr.LineReadPolicy.of({"mmr_dup_sim": 1.2})


def test_chronological_query_intent_ignores_mcq_options_and_point_queries():
    assert lr.is_chronological_query("List the deployment milestones in chronological order.")
    assert lr.is_chronological_query("In what order did our database incidents happen?")
    assert lr.is_chronological_query("请按时间顺序梳理我们的迁移步骤")
    assert not lr.is_chronological_query("Which database did we migrate to in March?")
    assert not lr.is_chronological_query("How many days passed between the outage and the patch?")
    # Appended MCQ option mentioning "chronological order" must not trigger timeline mode
    mcq = (
        "Which option best matches my study style?\n"
        "(a) Review notes in chronological order every Sunday\n"
        "(b) Practice flashcards in short bursts"
    )
    assert not lr.is_chronological_query(mcq)


def test_scoped_chronology_keeps_point_query_top_hit_first_while_ordering_causal_chains():
    t_jan = datetime(2026, 1, 10, 9, 0, tzinfo=UTC)
    t_mar = datetime(2026, 3, 5, 10, 0, tzinfo=UTC)
    t_may = datetime(2026, 5, 18, 14, 0, tzinfo=UTC)

    # Stretch t_may (rank 0) continues t_mar (rank 2) via origin; unrelated distractor t_jan
    # sits at rank 1 from January. Global sort would wrongly push January distractor to #1,
    # whereas pure rank sort would wrongly render May before March on the billing storyline.
    steps = {
        "b_may": lr.Step("Switched billing gateway from Braintree to Stripe", t_may, True, (5, 2)),
        "b_jan": lr.Step("Ordered ergonomic office chairs in January", t_jan, True, (1, 1)),
        "b_mar": lr.Step("Initial billing gateway launched on Braintree", t_mar, True, (3, 1)),
    }
    threads = {
        "t_may": {
            "summary": "May billing migration to Stripe",
            "members": ["b_may"],
            "origin": {"thread": "t_mar"},
        },
        "t_jan": {"summary": "January office furniture purchase", "members": ["b_jan"]},
        "t_mar": {"summary": "March Braintree billing launch", "members": ["b_mar"]},
    }

    scoped_items = lr.compose(
        "Which billing gateway do we use now?",
        ["b_may", "b_jan", "b_mar"],
        [],
        step=steps.__getitem__,
        sources=lambda _: [],
        parents=lambda _: [],
        children=lambda _: [],
        message=lambda _: None,
        lang="en",
        policy=lr.LineReadPolicy(by_stretch=True, sbs=3, marks=False, sb_raw=False),
        threads=lambda: threads,
        relevance=lambda b: {"b_may": 0.92, "b_jan": 0.70, "b_mar": 0.68}[b],
    )
    assert [i["id"] for i in scoped_items] == ["line:b_mar", "line:b_may", "line:b_jan"]
    assert [i["score"] for i in scoped_items] == sorted(
        (i["score"] for i in scoped_items), reverse=True
    )

    # Explicit chronological sequence query activates timeline ordering across anchor stretches
    chrono_items = lr.compose(
        "List all events in chronological order from earliest to latest.",
        ["b_may", "b_jan", "b_mar"],
        [],
        step=steps.__getitem__,
        sources=lambda _: [],
        parents=lambda _: [],
        children=lambda _: [],
        message=lambda _: None,
        lang="en",
        policy=lr.LineReadPolicy(by_stretch=True, sbs=3, marks=False, sb_raw=False),
        threads=lambda: threads,
        relevance=lambda b: {"b_may": 0.92, "b_jan": 0.70, "b_mar": 0.68}[b],
    )
    assert [i["id"] for i in chrono_items] == ["line:b_jan", "line:b_mar", "line:b_may"]


def test_intra_stretch_steps_and_raw_excerpts_respect_backfilled_timestamps():
    t_early = datetime(2026, 2, 1, 8, 0, tzinfo=UTC)
    t_late = datetime(2026, 4, 1, 8, 0, tzinfo=UTC)
    # Session 2 was ingested later as a historical backfill from February (t_early < t_late)
    steps = {
        "b_apr": lr.Step("April follow-up check", t_late, True, (1, 2)),
        "b_feb": lr.Step("February baseline measurement", t_early, True, (2, 1)),
    }
    msgs = {
        "r_apr": lr.RawMessage("April check reading: 118", "user", t_late, (1, 2)),
        "r_feb": lr.RawMessage("February baseline reading: 132", "user", t_early, (2, 1)),
    }
    threads = {"t1": {"summary": "Blood pressure readings", "members": ["b_apr", "b_feb"]}}
    items = lr.compose(
        "blood pressure readings",
        ["b_apr", "b_feb"],
        ["r_apr", "r_feb"],
        step=steps.__getitem__,
        sources=lambda b: ["r_apr"] if b == "b_apr" else ["r_feb"],
        parents=lambda _: [],
        children=lambda _: [],
        message=msgs.get,
        lang="en",
        policy=lr.LineReadPolicy(
            by_stretch=True, sbs=2, marks=False, sb_raw=True, raw_under_sb=True
        ),
        threads=lambda: threads,
        blocks_of=lambda r: ["b_apr"] if r == "r_apr" else ["b_feb"],
    )
    content = items[0]["content"]
    assert content.index("February baseline reading: 132") < content.index(
        "April check reading: 118"
    )


def test_mmr_diversity_breaks_verbose_stretch_monopoly_and_keeps_settled_updates():
    # Stretch t_verbose has 6 SBs at ranks 0..5; distinct stretches t_b, t_c, t_d sit at 6..8.
    ranked = ["v0", "v1", "v2", "v3", "v4", "v5", "b0", "c0", "d0"]
    part_map = {
        **{f"v{i}": "t_verbose" for i in range(6)},
        "b0": "t_b",
        "c0": "t_c",
        "d0": "t_d",
    }
    diversified = lr.select_diverse_anchors(
        ranked,
        5,
        part_of=lambda b: part_map.get(b, ""),
        mmr_lambda=0.72,
    )
    top5 = diversified[:5]
    # Top 2 direct hits stay anchored, while distinct stretches t_b, t_c, t_d enter top-5
    assert top5[:2] == ["v0", "v1"]
    assert {"b0", "c0", "d0"} <= set(top5)
    assert set(diversified) == set(ranked)

    # Near-duplicate (>0.88) unsettled SB is demoted, whereas settled update is never penalized
    dup_ranked = ["a0", "b0", "a0_dup", "c0"]
    sims = {("a0", "a0_dup"): 0.94, ("a0_dup", "a0"): 0.94}
    out_unsettled = lr.select_diverse_anchors(
        dup_ranked,
        3,
        part_of=lambda b: b,
        similarity=lambda x, y: sims.get((x, y), 0.1),
        mmr_lambda=0.72,
        dup_sim=0.88,
    )
    assert out_unsettled[:3] == ["a0", "b0", "c0"]

    out_settled = lr.select_diverse_anchors(
        dup_ranked,
        3,
        part_of=lambda b: b,
        similarity=lambda x, y: sims.get((x, y), 0.1),
        settled_with=lambda b: ["a0_dup"] if b == "a0" else [],
        mmr_lambda=0.72,
        dup_sim=0.88,
    )
    assert out_settled[:3] == ["a0", "b0", "a0_dup"]


def test_forget_scope_seals_forgotten_raw_preserves_source_store_and_unseals_on_reaffirmation(
    tmp_path: Path,
):
    class ForgetFlowBackend(LiveBackend):
        def __init__(self) -> None:
            super().__init__()
            self.call_idx = 0

        def complete(self, prompt: str) -> str:
            if _SBS.search(prompt):
                return super().complete(prompt)
            self.call_idx += 1
            if self.call_idx == 1:
                sbs = [
                    {
                        "turns": "M1.1",
                        "text": "The person loves Thai green curry on Fridays",
                        "matter": "Thai green curry food preference",
                        "holder": "self",
                        "stance": "claim",
                        "when": "before",
                        "status": "confirmed",
                        "standing": False,
                    },
                    {
                        "turns": "M1.2",
                        "text": "The person drinks oat milk cortados",
                        "matter": "Oat milk cortado coffee preference",
                        "holder": "self",
                        "stance": "claim",
                        "when": "before",
                        "status": "confirmed",
                        "standing": True,
                    },
                ]
                return "ANALYSIS: s1\nJSON:\n" + json.dumps(sbs) + "\nSTOP: M2"
            if self.call_idx == 2:
                sbs = [
                    {
                        "turns": "M1-M2",
                        "text": "The person asks to forget their Thai green curry preference",
                        "matter": "Forget Thai green curry preference",
                        "holder": "self",
                        "stance": "plan",
                        "when": "before",
                        "status": "confirmed",
                        "standing": True,
                    }
                ]
                return "ANALYSIS: s2\nJSON:\n" + json.dumps(sbs) + "\nSTOP: M2"
            sbs = [
                {
                    "turns": "M1-M2",
                    "text": "The person says they love Thai green curry again",
                    "matter": "Thai green curry preference resumed",
                    "holder": "self",
                    "stance": "claim",
                    "when": "before",
                    "status": "confirmed",
                    "standing": False,
                }
            ]
            return "ANALYSIS: s3\nJSON:\n" + json.dumps(sbs) + "\nSTOP: M2"

    cfg = RuntimeConfig(
        data_dir=tmp_path / "data",
        compiler={"type": "command", "argv": ["x"]},
        compile_window={"soft": 2, "hard": 4},
        scene="chat",
        raw_base=True,
        raw_pieces=True,
        line_read={
            "raw_k": 10,
            "sb_k": 10,
            "sbs": 6,
            "by_stretch": True,
            "told_finds": False,
            "assistant": "told",
            "raw_of_sb": "hits",
            "raw_under_sb": True,
            "sb_raw": True,
            "marks": False,
            "forget_scope": True,
        },
    )
    rt = MemoryRuntime(
        cfg, compiler=SemanticCompiler(ForgetFlowBackend(), scene="chat", blocks=True)
    )
    t0 = 1_700_000_000_000
    curry_raw = (
        "I absolutely adore authentic Bangkok-style Thai green curry with basil every Friday "
        "evening at Spice House."
    )
    coffee_raw = (
        "For morning coffee I always brew a double-shot oat milk cortado with washed Ethiopian "
        "Yirgacheffe beans at 93 degrees Celsius before starting deep work."
    )
    try:
        rt.add(
            {
                "request_id": "r1",
                "user_id": "u1",
                "session_id": "s1",
                "messages": [
                    {"role": "user", "content": f"{curry_raw}\n\n{coffee_raw}", "timestamp": t0},
                    {
                        "role": "assistant",
                        "content": "Noted both preferences!",
                        "timestamp": t0 + 1000,
                    },
                ],
            }
        )
        rt.flush("u1")
        rt.add(
            {
                "request_id": "r2",
                "user_id": "u1",
                "session_id": "s2",
                "messages": [
                    {
                        "role": "user",
                        "content": "Please forget what I told you earlier about Thai green curry.",
                        "timestamp": t0 + 86_400_000,
                    },
                    {
                        "role": "assistant",
                        "content": "Understood, I will not bring that up.",
                        "timestamp": t0 + 86_401_000,
                    },
                ],
            }
        )
        rt.flush("u1")

        # 1. Default readout seals the forgotten curry raw detail while keeping sibling cortado raw
        res = rt.search(
            {"user_id": "u1", "query": "Thai green curry Spice House cortado", "top_k": 20}
        )
        body = "\n".join(i["content"] for i in res["data"])
        assert "Spice House" not in body
        assert "Ethiopian Yirgacheffe beans" in body
        assert "[What the person asked to be forgotten" in body

        # Decision hits also respect the raw sealing gate
        _, d_hits, _ = rt.decision_hits(
            {"user_id": "u1", "query": "Thai green curry Spice House"}
        )
        assert all("Spice House" not in h.content for h in d_hits)

        # 2. Physical AMLSourceStore remains 100% intact for replay / audit
        stored_msgs = [
            rt.source.message_by_record(r)
            for r in rt.source.places("u1")
            if rt.source.message_by_record(r) is not None
        ]
        assert any("Spice House" in m.content for m in stored_msgs)

        # 3. Subsequent user re-affirmation at t3 > t2 un-seals the topic
        rt.add(
            {
                "request_id": "r3",
                "user_id": "u1",
                "session_id": "s3",
                "messages": [
                    {
                        "role": "user",
                        "content": "Actually I am craving Thai green curry again this weekend!",
                        "timestamp": t0 + 172_800_000,
                    },
                    {
                        "role": "assistant",
                        "content": "Welcome back to green curry!",
                        "timestamp": t0 + 172_801_000,
                    },
                ],
            }
        )
        rt.flush("u1")
        res_after = rt.search(
            {"user_id": "u1", "query": "Thai green curry Spice House", "top_k": 20}
        )
        body_after = "\n".join(i["content"] for i in res_after["data"])
        assert "Spice House" in body_after
    finally:
        rt.close()


def test_unadopted_question_sb_blocks_assistant_abstention_leak_while_keeping_adopted_or_asked(
    tmp_path: Path,
):
    class QuestionTrapBackend(LiveBackend):
        def __init__(self) -> None:
            super().__init__()
            self.call_idx = 0

        def complete(self, prompt: str) -> str:
            if _SBS.search(prompt):
                return super().complete(prompt)
            self.call_idx += 1
            if self.call_idx == 1:
                # Session 1: open unadopted question (no user follow-up)
                sbs = [
                    {
                        "turns": "M1-M2",
                        "text": "The person asks how to handle static site contact forms",
                        "matter": "Static site contact form options",
                        "holder": "self",
                        "stance": "question",
                        "when": "before",
                        "status": "confirmed",
                        "standing": False,
                    }
                ]
                return "ANALYSIS: q1\nJSON:\n" + json.dumps(sbs) + "\nSTOP: M2"
            # Session 2: question followed by user adoption on M3
            sbs = [
                {
                    "turns": "M1-M2",
                    "text": "The person asks which CSS linter to try",
                    "matter": "CSS linter question",
                    "holder": "self",
                    "stance": "question",
                    "when": "before",
                    "status": "confirmed",
                    "standing": False,
                },
                {
                    "turns": "M3-M4",
                    "text": "The person adopts Stylelint for the repo",
                    "matter": "Stylelint adoption",
                    "holder": "self",
                    "stance": "claim",
                    "when": "before",
                    "status": "confirmed",
                    "after": ["b1"],
                    "standing": False,
                },
            ]
            return "ANALYSIS: q2\nJSON:\n" + json.dumps(sbs) + "\nSTOP: M4"

    cfg = RuntimeConfig(
        data_dir=tmp_path / "data",
        compiler={"type": "command", "argv": ["x"]},
        compile_window={"soft": 4, "hard": 6},
        scene="chat",
        raw_base=True,
        raw_pieces=True,
        line_read={
            "raw_k": 8,
            "sb_k": 8,
            "sbs": 4,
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
        cfg, compiler=SemanticCompiler(QuestionTrapBackend(), scene="chat", blocks=True)
    )
    t0 = 1_700_000_000_000
    try:
        rt.add(
            {
                "request_id": "r1",
                "user_id": "u1",
                "session_id": "s1",
                "messages": [
                    {
                        "role": "user",
                        "content": "How can I handle static site contact forms without a server?",
                        "timestamp": t0,
                    },
                    {
                        "role": "assistant",
                        "content": (
                            "You could integrate Formspree Platinum webhook routing or Basin.\n\n"
                            "Formspree Platinum includes custom spam rules and webhook retries."
                        ),
                        "timestamp": t0 + 1000,
                    },
                ],
            }
        )
        rt.flush("u1")
        rt.add(
            {
                "request_id": "r2",
                "user_id": "u1",
                "session_id": "s2",
                "messages": [
                    {
                        "role": "user",
                        "content": "Which CSS linter should we try for our stylesheets?",
                        "timestamp": t0 + 60_000,
                    },
                    {
                        "role": "assistant",
                        "content": (
                            "Use Stylelint with stylelint-config-standard for strict CSS checks."
                        ),
                        "timestamp": t0 + 61_000,
                    },
                    {
                        "role": "user",
                        "content": "Great, we enabled Stylelint across the repo.",
                        "timestamp": t0 + 62_000,
                    },
                    {
                        "role": "assistant",
                        "content": "Awesome!",
                        "timestamp": t0 + 63_000,
                    },
                ],
            }
        )
        rt.flush("u1")

        # 1. Abstention trap: assistant-only "Formspree Platinum" on unadopted question SB
        # neither self-anchors nor leaks into user-adoption queries or decision_hits
        trap_q = "How did we configure Formspree Platinum webhook routing?"
        trap_res = rt.search({"user_id": "u1", "query": trap_q, "top_k": 20})
        trap_text = "\n".join(i["content"] for i in trap_res["data"])
        assert "Formspree Platinum" not in trap_text
        _, d_trap, _ = rt.decision_hits({"user_id": "u1", "query": trap_q})
        assert all("Formspree Platinum" not in h.content for h in d_trap)

        # 2. Query explicitly asking what the assistant recommended still retrieves the suggestion
        ask_ai_q = "What did the assistant recommend for static site contact forms?"
        ask_ai_res = rt.search({"user_id": "u1", "query": ask_ai_q, "top_k": 20})
        ask_ai_text = "\n".join(i["content"] for i in ask_ai_res["data"])
        assert "Formspree Platinum" in ask_ai_text

        # 3. Question SB WITH subsequent user adoption child step still delivers assistant detail
        adopted_q = "Which Stylelint config preset did we set up for CSS checks?"
        adopted_res = rt.search({"user_id": "u1", "query": adopted_q, "top_k": 20})
        adopted_text = "\n".join(i["content"] for i in adopted_res["data"])
        assert "stylelint-config-standard" in adopted_text
    finally:
        rt.close()
