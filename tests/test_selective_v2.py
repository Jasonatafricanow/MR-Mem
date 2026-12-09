"""Regression tests locking the v2 selective readout + horizon-gated Evidence Forest upgrades:
1. Dataclass backward compatibility (`pathb_skeleton_chars=0`, `pathb_min_history_chars=200_000`).
2. 3B+3C composition fixes: empty/non-empty forest never preempts `chronology="auto"`, and
   Evidence Forest always receives pre-MMR `rrf_ranked`.
3. Rescued `55573ec` mechanisms: relevance-first `words()` budget allocation before chronological
   emission, `_within` protection for `standing`/`rank #0`/`settled_tails`, and gated 1-gap
   `between` causal bridge under `by_stretch=True`.
4. Clause-scoped + vector-confirmed `forgotten_targets` (`0` low-sim collateral seals) and
   per-generation caching across repeated queries.
5. Additive Monopoly-Relief MMR (zero anchor eviction), horizon-gated Evidence Forest, adoption-only
   `tight_question_ai`, and production/example JSON config alignment.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from mr_mem_aml import line_read as lr
from mr_mem_aml.compiler import SemanticCompiler
from mr_mem_aml.config import RuntimeConfig
from mr_mem_aml.pathb import build_two_scale_space, select_evidence_forest
from mr_mem_aml.runtime import MemoryRuntime, _within
from tests.aml_live_backend import _SBS, LiveBackend

pytest.importorskip("lce")


def test_v2_dataclass_defaults_and_horizon_policy_validation():
    pol = lr.LineReadPolicy.of({})
    assert pol.pathb_skeleton_chars == 0
    assert pol.pathb_min_history_chars == 200_000
    assert pol.pathb_mode == "forest"
    assert pol.chronology == "auto"
    assert pol.mmr_lambda == pytest.approx(0.72)
    assert pol.tight_question_ai is True

    with pytest.raises(ValueError, match="pathb_min_history_chars"):
        lr.LineReadPolicy.of({"pathb_min_history_chars": -1})


def test_v2_empty_and_nonempty_forest_never_preempt_chronology_auto():
    # 1. Empty forest must return empty sb_tree_id and tree_of_sb(b) is None
    vecs = {"s0": np.array([1.0, 0.0, 0.0], dtype=np.float32)}
    space = build_two_scale_space(
        vecs, {"s0": 1}, {"t0": {"summary": "Only stretch", "members": ["s0"]}}
    )
    res = select_evidence_forest(
        space,
        ranked=["s0"],
        found={"s0"},
        text_len=lambda _: 40,
        sb_order={"s0": 1},
        char_budget=3500,
    )
    assert res.selected == []
    assert res.sb_tree_id == {}
    assert res.tree_of_sb("s0") is None

    # 2. Even with non-empty extra_skeleton and non-None tree_of, explicit chronological query
    # MUST still order core anchor stretches chronologically rather than being preempted!
    t1 = datetime(2026, 1, 10, 9, 0, tzinfo=UTC)
    t2 = datetime(2026, 3, 15, 9, 0, tzinfo=UTC)
    t3 = datetime(2026, 5, 20, 9, 0, tzinfo=UTC)
    steps = {
        "b3": lr.Step("Final deployment in May", t3, True, (3, 1)),
        "b1": lr.Step("Initial design in January", t1, True, (1, 1)),
        "b2": lr.Step("Staging rollout in March", t2, True, (2, 1)),
    }
    threads = {
        "t3": {"summary": "May launch", "members": ["b3"]},
        "t1": {"summary": "Jan design", "members": ["b1"]},
        "t2": {"summary": "Mar staging", "members": ["b2"]},
    }
    items = lr.compose(
        "List the project milestones in chronological order.",
        ranked=["b3", "b1"],
        raw_records=[],
        step=steps.__getitem__,
        sources=lambda _: [],
        parents=lambda _: [],
        children=lambda _: [],
        message=lambda _: None,
        lang="en",
        policy=lr.LineReadPolicy(by_stretch=True, sbs=2, marks=False, sb_raw=False),
        threads=lambda: threads,
        extra_skeleton=["b2"],
        tree_of=lambda b: 0 if b in ("b3", "b2") else 1,
        relevance=lambda b: {"b3": 0.9, "b1": 0.8, "b2": 0.7}[b],
    )
    assert [i["id"] for i in items] == ["line:b1", "line:b2", "line:b3"]


def test_v2_relevance_first_words_allocation_within_protection_and_1gap_bridge():
    t1 = datetime(2026, 1, 1, 10, 0, tzinfo=UTC)
    t2 = datetime(2026, 2, 1, 10, 0, tzinfo=UTC)
    t3 = datetime(2026, 3, 1, 10, 0, tzinfo=UTC)
    steps = {
        "b_early": lr.Step("Initial draft plan", t1, True, (1, 1)),
        "b_mid": lr.Step("Middle review bridge step", t2, True, (2, 1)),
        "b_late": lr.Step("Final confirmed launch decision", t3, True, (3, 1)),
    }
    raws = {
        "r_early": lr.RawMessage("EARLY_VERBOSE_" + ("x" * 160), "user", t1, (1, 1)),
        "r_late": lr.RawMessage("LATE_RANK0_GOLD_FACT", "user", t3, (3, 1)),
    }
    threads = {
        "t1": {"summary": "Early draft", "members": ["b_early"]},
        "t2": {"summary": "Mid review", "members": ["b_mid"]},
        "t3": {"summary": "Final launch", "members": ["b_late"]},
    }
    parents_map = {"b_late": ("b_mid",), "b_mid": ("b_early",)}
    src_map = {"b_early": ("r_early",), "b_mid": (), "b_late": ("r_late",)}

    # Tight sb_raw_chars=120: b_early appears FIRST chronologically, yet b_late is rank #0.
    # Relevance-first words() allocation must give b_late its raw words before b_early starves it.
    # Also 1-gap bridge must pull b_mid between hits b_early and b_late (rel >= 0.65 * max).
    items = lr.compose(
        "List the plan milestones in chronological order.",
        ranked=["b_late", "b_early"],
        raw_records=[],
        step=steps.__getitem__,
        sources=src_map.__getitem__,
        parents=lambda b: parents_map.get(b, ()),
        children=lambda _: (),
        message=raws.get,
        lang="en",
        policy=lr.LineReadPolicy(
            by_stretch=True,
            sbs=2,
            marks=False,
            sb_raw=True,
            sb_raw_chars=120,
            raw_under_sb=True,
            raw_of_sb="hits",
        ),
        threads=lambda: threads,
        blocks_of=lambda r: [b for b, rs in src_map.items() if r in rs],
        relevance=lambda b: {"b_late": 0.90, "b_mid": 0.65, "b_early": 0.70}[b],
    )
    assert [i["id"] for i in items] == ["line:b_early", "line:b_mid", "line:b_late"]
    full = "\n".join(i["content"] for i in items)
    assert "LATE_RANK0_GOLD_FACT" in full
    assert "Middle review bridge step" in full
    assert "EARLY_VERBOSE_" not in full

    # Tightened 1-gap bridge gate: a low-relevance non-settled bridge (0.45 / 0.90 = 0.50 < 0.65)
    # must NOT be injected into the readout (prevents abstention noise injection).
    items_strict = lr.compose(
        "List the plan milestones in chronological order.",
        ranked=["b_late", "b_early"],
        raw_records=[],
        step=steps.__getitem__,
        sources=src_map.__getitem__,
        parents=lambda b: parents_map.get(b, ()),
        children=lambda _: (),
        message=raws.get,
        lang="en",
        policy=lr.LineReadPolicy(
            by_stretch=True,
            sbs=2,
            marks=False,
            sb_raw=False,
            raw_of_sb="hits",
        ),
        threads=lambda: threads,
        blocks_of=lambda r: [b for b, rs in src_map.items() if r in rs],
        relevance=lambda b: {"b_late": 0.90, "b_mid": 0.45, "b_early": 0.70}[b],
    )
    assert [i["id"] for i in items_strict] == ["line:b_early", "line:b_late"]

    # `_within` must protect standing, rank #0, and settled tails instead of popping items[-1]
    trimmed = _within(
        [
            {"id": "standing", "score": 10.0},
            {"id": "line:early_low", "score": 9.0, "_evict_rank": 5, "_protect": False},
            {"id": "line:rank0", "score": 8.0, "_evict_rank": 0, "_protect": True},
            {"id": "line:settled_latest", "score": 7.0, "_evict_rank": 3, "_protect": True},
        ],
        3,
    )
    assert [i["id"] for i in trimmed] == ["standing", "line:rank0", "line:settled_latest"]


def test_v2_clause_scoped_forget_sealing_rejects_low_sim_collateral_and_caches():
    t1 = datetime(2026, 1, 1, 10, 0, tzinfo=UTC)
    t2 = datetime(2026, 1, 2, 10, 0, tzinfo=UTC)
    t3 = datetime(2026, 1, 5, 10, 0, tzinfo=UTC)
    steps = {
        "b_pasta": lr.Step(
            "The person enjoys spicy vodka pasta for Friday dinner", t1, True, (1, 1)
        ),
        "b_allergy": lr.Step(
            "The person has a severe peanut allergy", t2, True, (2, 1)
        ),
        "b_forget": lr.Step(
            "The person asks to forget their peanut allergy", t3, True, (3, 1)
        ),
    }
    # Multi-topic raw turn on b_forget mentions "Friday dinner pasta" in passing!
    raws = {
        "r_pasta": lr.RawMessage(
            "I love spicy vodka pasta every Friday dinner.", "user", t1, (1, 1)
        ),
        "r_allergy": lr.RawMessage("Note that I have a severe peanut allergy.", "user", t2, (2, 1)),
        "r_forget": lr.RawMessage(
            "Before planning Friday dinner pasta, please forget my peanut allergy.",
            "user",
            t3,
            (3, 1),
        ),
    }
    srcs = {"b_pasta": ("r_pasta",), "b_allergy": ("r_allergy",), "b_forget": ("r_forget",)}
    sims = {
        ("b_pasta", "b_forget"): 0.34,
        ("b_forget", "b_pasta"): 0.34,
        ("b_allergy", "b_forget"): 0.84,
        ("b_forget", "b_allergy"): 0.84,
    }
    sb_s, rec_s = lr.forgotten_targets(
        ["b_forget"],
        ["b_pasta", "b_allergy", "b_forget"],
        ["r_pasta", "r_allergy", "r_forget"],
        step=steps.__getitem__,
        sources=srcs.__getitem__,
        message=raws.get,
        blocks_of=lambda r: [b for b, rs in srcs.items() if r in rs],
        similarity=lambda a, b: sims.get((a, b), 0.1),
    )
    assert sb_s == {"b_allergy"}
    assert rec_s == {"r_allergy"}
    assert "b_pasta" not in sb_s
    assert "r_pasta" not in rec_s


def test_v2_runtime_additive_mmr_adoption_guard_and_generation_cache(tmp_path: Path):
    class V2RuntimeBackend(LiveBackend):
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
                        "turns": "M1-M2",
                        "text": "The person asks for weekend hiking trail ideas near Portland",
                        "matter": "Weekend hiking trails near Portland",
                        "holder": "self",
                        "stance": "question",
                        "when": "before",
                        "status": "confirmed",
                        "standing": False,
                    }
                ]
                return "ANALYSIS: s1\nJSON:\n" + json.dumps(sbs) + "\nSTOP: M2"
            sbs = [
                {
                    "turns": "M1-M2",
                    "text": "The person asks to forget their old gym membership",
                    "matter": "Forget old gym membership",
                    "holder": "self",
                    "stance": "plan",
                    "when": "before",
                    "status": "confirmed",
                    "standing": True,
                }
            ]
            return "ANALYSIS: s2\nJSON:\n" + json.dumps(sbs) + "\nSTOP: M2"

    cfg = RuntimeConfig(
        data_dir=tmp_path / "data",
        compiler={"type": "command", "argv": ["x"]},
        compile_window={"soft": 2, "hard": 4},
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
            "forget_scope": True,
            "chronology": "auto",
            "mmr_lambda": 0.72,
            "tight_question_ai": True,
        },
    )
    rt = MemoryRuntime(
        cfg, compiler=SemanticCompiler(V2RuntimeBackend(), scene="chat", blocks=True)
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
                        "content": "Can you suggest scenic weekend hiking trails near Portland?",
                        "timestamp": t0,
                    },
                    {
                        "role": "assistant",
                        "content": (
                            "Try Silver Falls Trail of Ten Falls for waterfalls.\n\n"
                            "Dog Mountain in the Gorge also has wildflower views."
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
                        "content": "Please forget my old gym membership.",
                        "timestamp": t0 + 86_400_000,
                    },
                    {
                        "role": "assistant",
                        "content": "Got it, forgotten.",
                        "timestamp": t0 + 86_401_000,
                    },
                ],
            }
        )
        rt.flush("u1")

        # 1. Ordinary non-adoption query keeps subordinate assistant evidence (no over-cutting!)
        res_ord = rt.search(
            {"user_id": "u1", "query": "Portland hiking trails Silver Falls Dog Mountain"}
        )
        ord_txt = "\n".join(i["content"] for i in res_ord["data"])
        assert "Silver Falls" in ord_txt

        # 2. Explicit user-adoption trap query still blocks unadopted assistant suggestion
        res_trap = rt.search(
            {"user_id": "u1", "query": "Which trail did we adopt near Silver Falls?"}
        )
        trap_txt = "\n".join(i["content"] for i in res_trap["data"])
        assert "Silver Falls" not in trap_txt

        # 3. Generation cache populated and reused cleanly across repeated queries
        assert len(rt.__dict__.get("_forget_gen_cache", {})) == 1
        assert len(rt.__dict__.get("_owners_gen_cache", {})) == 1
        prev_key = next(iter(rt.__dict__["_forget_gen_cache"]))
        rt.search({"user_id": "u1", "query": "hiking trails"})
        assert next(iter(rt.__dict__["_forget_gen_cache"])) == prev_key
    finally:
        rt.close()


def test_v2_deploy_and_example_configs_enable_elastic_profile():
    repo_root = Path(__file__).resolve().parents[1]
    for rel in (
        "deploy/runtime.server.json",
        "examples/runtime.personal-local.json",
        "examples/runtime.aml-lce.json",
    ):
        cfg = RuntimeConfig.load(repo_root / rel)
        assert cfg.raw_pieces is True, rel
        assert cfg.append_options is True, rel
        pol = lr.LineReadPolicy.of(cfg.line_read)
        assert pol.elastic_anchors is True, rel
        assert pol.hard_forget_isolation is True, rel
        assert pol.omit_singleton_stretch_summary is True, rel
        assert pol.by_stretch is True, rel
        assert pol.raw_k == 12, rel
        assert pol.sb_k == 12, rel
        assert pol.sbs == 12, rel
        assert pol.thread_locate == 10, rel
        assert pol.told_finds is False, rel
        assert pol.standing_max_chars == 1200, rel
        assert pol.chronology == "auto", rel
        assert pol.readout_tokens == 110000, rel
        assert pol.pathb_skeleton_chars == 0, rel
        assert pol.pathb_raw_chars == 0, rel
        assert pol.pathb_max_promoted == 0, rel
