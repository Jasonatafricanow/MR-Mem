"""Stage 1 deterministic correctness, concurrency, replay, and host contract regression tests."""

from __future__ import annotations

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from threading import Event
from unittest.mock import patch

import numpy as np
import pytest

from mr_mem.memory.embedding import EmbeddingIdentity
from mr_mem_aml.compiler import CompileError, SemanticCompiler
from mr_mem_aml.config import RuntimeConfig
from mr_mem_aml.decision import DecisionBypass, Message
from mr_mem_aml.pathb import cross_domain_logic_pairs
from mr_mem_aml.runtime import ConflictingReplay, MemoryRuntime
from mr_mem_aml.server import RuntimeHost
from mr_mem_aml.source_store import payload_hash, user_scope

REPO_ROOT = Path(__file__).resolve().parents[1]


class _Answers:
    def __init__(self, fn) -> None:
        self.fn = fn
        self.prompts: list[str] = []

    def complete(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.fn(prompt)


class _DeterministicEmbedding:
    identity = EmbeddingIdentity("test", "stage1-4d", 4, "1")
    bad_text: str | None = None

    def embed(self, text: str) -> tuple[float, ...]:
        if text == self.bad_text:
            raise RuntimeError("simulated logic embedding failure")
        low = text.lower()
        if "amber" in low:
            return (1.0, 0.0, 0.0, 0.0)
        if "opal" in low:
            return (0.0, 1.0, 0.0, 0.0)
        if "shared-logic" in low:
            return (0.0, 0.0, 0.0, 1.0)
        v = [0.2, 0.1, 0.1, 0.1]
        v[sum(text.encode()) % 4] += 1.0
        return tuple(v)


def _cfg(path: Path, size: int = 32, **overrides) -> RuntimeConfig:
    base = {
        "data_dir": path,
        "compiler": {"type": "command", "argv": ["unused"]},
        "raw_base": True,
        "raw_pieces": True,
        "scene": "chat",
        "compile_window": {"soft": size, "hard": size, "measure": "messages"},
        "line_read": {
            "raw_k": 10,
            "sb_k": 10,
            "sbs": 6,
            "by_stretch": True,
            "told_finds": False,
            "hit_anchors": True,
            "raw_of_sb": "hits",
            "raw_under_sb": True,
            "sb_raw": True,
            "raw_fill": 0,
        },
    }
    return RuntimeConfig(**(base | overrides))


def _msg(i: int, role: str, content: str, speaker: str | None = None) -> dict:
    item: dict = {
        "role": role,
        "content": content,
        "timestamp": 1_700_000_000_000 + i * 60_000,
    }
    if speaker is not None:
        item["speaker"] = speaker
    return item


def _sb_json(*rows: dict) -> str:
    return "ANALYSIS: test\nJSON:\n" + json.dumps(rows) + f"\nSTOP: M{len(rows) * 2}"


def test_deploy_and_aml_example_configs_enable_raw_pieces() -> None:
    for rel in ("deploy/runtime.server.json", "examples/runtime.aml-lce.json"):
        cfg = RuntimeConfig.load(REPO_ROOT / rel)
        assert cfg.raw_base is True
        assert cfg.raw_pieces is True
        assert cfg.line_read is not None
        assert cfg.line_read.get("told_finds") is False


def test_multi_speaker_raw_dedup_decision_formatting_and_cross_session_fork(
    tmp_path: Path,
) -> None:
    # 1. DecisionBypass._shown preserves named human speakers instead of relabeling as Assistant
    assert DecisionBypass._shown(Message("assistant", "I approve.", speaker="Alice")) == (
        "Alice: I approve."
    )
    assert DecisionBypass._shown(Message("assistant", "I approve.")) == "Assistant: I approve."

    # 2. Same-Add raw indexing keeps both Alice and Bob when they say identical confirmations
    backend = _Answers(
        lambda _: "ANALYSIS: group\nJSON:\n"
        + json.dumps(
            [
                {
                    "turns": "M1-M2",
                    "text": "Alice and Bob both confirm the invoice.",
                    "when": "before",
                    "status": "confirmed",
                }
            ]
        )
        + "\nSTOP: M2"
    )
    rt = MemoryRuntime(
        _cfg(tmp_path / "group", raw_pieces=False),
        compiler=SemanticCompiler(backend, blocks=True, scene="chat", attempts=1),
    )
    try:
        rt.add(
            {
                "request_id": "req-group",
                "user_id": "u1",
                "session_id": "s-group",
                "messages": [
                    _msg(1, "assistant", "I approve the invoice.", speaker="Alice"),
                    _msg(1, "assistant", "I approve the invoice.", speaker="Bob"),
                ],
            }
        )
        raw_hits = rt.raw.search("u1", "approve invoice", 10)
        assert {u.record_id for u, _ in raw_hits} == {"req-group:0", "req-group:1"}
        _, d_hits, _ = rt.decision_hits({"user_id": "u1", "query": "approve invoice"})
        assert [DecisionBypass._shown(h) for h in d_hits] == [
            "Alice: I approve the invoice.",
            "Bob: I approve the invoice.",
        ]
    finally:
        rt.close()

    # 3. Cross-session fork check keeps distinct named speakers at identical timestamp,
    #    while still deduplicating same-speaker session forks
    for name, second_spk, expected_calls, expected_copies in [
        ("distinct", "Bob", 2, 0),
        ("same", "Alice", 1, 1),
    ]:
        ans = _Answers(
            lambda _: "ANALYSIS: test\nJSON:\n"
            + json.dumps(
                [
                    {
                        "turns": "M1",
                        "text": "Named participant approves invoice.",
                        "when": "before",
                        "status": "confirmed",
                    }
                ]
            )
            + "\nSTOP: M1"
        )
        rt2 = MemoryRuntime(
            _cfg(tmp_path / name),
            compiler=SemanticCompiler(ans, blocks=True, scene="chat", attempts=1),
        )
        try:
            for sess, spk in [("s-a", "Alice"), ("s-b", second_spk)]:
                rt2.add(
                    {
                        "request_id": sess,
                        "user_id": "u1",
                        "session_id": sess,
                        "messages": [_msg(1, "assistant", "I approve the invoice.", speaker=spk)],
                    }
                )
                rt2.flush("u1")
            assert len(ans.prompts) == expected_calls
            assert rt2.compile_copies == expected_copies
        finally:
            rt2.close()


def test_compile_failure_fallback_window_retains_assistant_raw_across_later_windows_and_reopen(
    tmp_path: Path,
) -> None:
    calls = {"n": 0}

    def sometimes_fail(_prompt: str) -> str:
        calls["n"] += 1
        if calls["n"] == 1:
            raise CompileError("temporary outage on first window")
        return _sb_json(
            {
                "turns": "M1-M2",
                "text": "The person checks a later shipment.",
                "when": "before",
                "status": "confirmed",
            }
        )

    cfg = _cfg(tmp_path / "fb", keep_raw_on_compile_failure=True)
    rt = MemoryRuntime(
        cfg,
        compiler=SemanticCompiler(_Answers(sometimes_fail), blocks=True, scene="chat", attempts=1),
    )
    try:
        rt.add(
            {
                "request_id": "r1",
                "user_id": "u1",
                "session_id": "s1",
                "messages": [
                    _msg(1, "user", "Please look up the tracking reference."),
                    _msg(2, "assistant", "The tracking reference is quartz4817."),
                ],
            }
        )
        rt.flush("u1")
        assert rt.compile_failed_kept_raw == 1

        # Compile a second window that succeeds so last_compiled_seq advances past window 1
        rt.add(
            {
                "request_id": "r2",
                "user_id": "u1",
                "session_id": "s2",
                "messages": [
                    _msg(10, "user", "Did the second parcel arrive?"),
                    _msg(11, "assistant", "Yes, delivered at noon."),
                ],
            }
        )
        rt.flush("u1")
        found = rt.search({"user_id": "u1", "query": "quartz4817"})["data"]
        assert any("quartz4817" in item["content"] for item in found)
    finally:
        rt.close()

    rt_reopen = MemoryRuntime(
        cfg,
        compiler=SemanticCompiler(_Answers(sometimes_fail), blocks=True, scene="chat", attempts=1),
    )
    try:
        found2 = rt_reopen.search({"user_id": "u1", "query": "quartz4817"})["data"]
        assert any("quartz4817" in item["content"] for item in found2)
    finally:
        rt_reopen.close()


def test_backdated_settlement_guard_and_evidence_timestamp(tmp_path: Path) -> None:
    plan_txt = "They plan to deliver a report."
    done_txt = "They delivered a report."

    for label, report_t, expect_settled in [("earlier", 10, False), ("later", 210, True)]:

        def answer(prompt: str) -> str:
            if "\nSBS:\n" in prompt:
                return json.dumps(
                    {
                        "stretches": [
                            {"sbs": "o1-o2", "closed": True, "summary": "Earlier."},
                            {"sbs": "s1-s2", "closed": True, "summary": "Delivery."},
                        ],
                        "settles": {"s1": ["N1"]} if "N1:" in prompt else {},
                    }
                )
            if "plan to deliver" in prompt.split("\nNEW:\n")[-1]:
                return _sb_json(
                    {"turns": "M1-M2", "text": plan_txt, "when": "after", "status": "likely"},
                    {
                        "turns": "M3-M4",
                        "text": "They noted the date.",
                        "when": "before",
                        "status": "confirmed",
                    },
                )
            return _sb_json(
                {"turns": "M1-M2", "text": done_txt, "when": "before", "status": "confirmed"},
                {
                    "turns": "M3-M4",
                    "text": "They filed the invoice.",
                    "when": "before",
                    "status": "confirmed",
                },
            )

        rt = MemoryRuntime(
            _cfg(tmp_path / label, size=4),
            compiler=SemanticCompiler(_Answers(answer), blocks=True, scene="chat", attempts=1),
        )
        try:
            for sess, t0, m_a, m_b in [
                ("plan", 100, "We plan to deliver a report.", "We noted the date."),
                ("rep", report_t, "We delivered a report.", "We filed the invoice."),
            ]:
                rt.add(
                    {
                        "request_id": sess,
                        "user_id": "u1",
                        "session_id": sess,
                        "messages": [
                            _msg(t0, "user", m_a),
                            _msg(t0 + 1, "assistant", "Okay."),
                            _msg(t0 + 2, "user", m_b),
                            _msg(t0 + 3, "assistant", "Thanks."),
                        ],
                    }
                )
            rt.flush("u1")
            by_text = {m.content.split(" [", 1)[0]: m for m in rt.core.load_all()}
            plan_id = by_text[plan_txt].memory_id
            rep_id = by_text[done_txt].memory_id
            tree = rt.tree_for(user_scope("u1"))
            at_evidence = datetime.fromtimestamp(
                (1_700_000_000_000 + (report_t + 1) * 60_000) / 1000, UTC
            )
            assert tree.tense.confirmed(plan_id, at_evidence) is expect_settled
            settled = tree.tense.settled_by(plan_id, datetime(2099, 1, 1, tzinfo=UTC))
            assert (rep_id in settled) is expect_settled
        finally:
            rt.close()


def test_optional_v_logic_fault_isolation_and_recovery(tmp_path: Path) -> None:
    pytest.importorskip("qdrant_client")
    bad_logic = "Scarce resource scheduled by priority."
    emb = _DeterministicEmbedding()

    def answer(prompt: str) -> str:
        if "apples" in prompt.split("\nNEW:\n")[-1]:
            return (
                "ANALYSIS: a\nJSON:\n"
                + json.dumps(
                    [
                        {
                            "turns": "M1",
                            "text": "The orchard booked a slot.",
                            "matter": "Orchard booking",
                            "logic": bad_logic,
                            "when": "before",
                            "status": "confirmed",
                        }
                    ]
                )
                + "\nSTOP: M1"
            )
        return (
            "ANALYSIS: b\nJSON:\n"
            + json.dumps(
                [
                    {
                        "turns": "M1",
                        "text": "The library sent a book.",
                        "matter": "Library parcel",
                        "when": "before",
                        "status": "confirmed",
                    }
                ]
            )
            + "\nSTOP: M1"
        )

    ans = _Answers(answer)
    with patch("mr_mem_aml.runtime.build_embedding", return_value=emb):
        host = RuntimeHost(
            lambda: MemoryRuntime(
                _cfg(tmp_path / "proj", embedding={"type": "openai", "model": "x", "dimension": 4}),
                compiler=SemanticCompiler(ans, blocks=True, scene="chat", attempts=1),
            )
        )
    try:
        host.add(
            {
                "request_id": "ra",
                "user_id": "a",
                "session_id": "sa",
                "messages": [_msg(1, "user", "We scheduled apples.")],
            }
        )
        host.add(
            {
                "request_id": "rb",
                "user_id": "b",
                "session_id": "sb",
                "messages": [_msg(2, "user", "We posted a book.")],
            }
        )
        emb.bad_text = bad_logic
        assert host.flush("a") == {"status": "ok", "windows": 1}
        assert host.flush("b") == {"status": "ok", "windows": 1}
        far = datetime(2099, 1, 1, tzinfo=UTC)
        assert host.call(lambda: len(host.runtime.tree_for(user_scope("a")).nodes(far))) == 1
        assert host.call(lambda: len(host.runtime.tree_for(user_scope("b")).nodes(far))) == 1
        assert (
            host.call(lambda: len(host.runtime.index.logic_vectors_for_scope(user_scope("a")))) == 0
        )

        emb.bad_text = None
        assert host.flush("a") == {"status": "ok", "windows": 0}
        assert (
            host.call(lambda: len(host.runtime.index.logic_vectors_for_scope(user_scope("a")))) == 1
        )
        assert len(ans.prompts) == 2
    finally:
        host.close()


def test_legacy_request_hash_replay_compatibility_and_conflict_detection(tmp_path: Path) -> None:
    ans = _Answers(
        lambda _: "ANALYSIS: r\nJSON:\n"
        + json.dumps(
            [{"turns": "M1", "text": "Parcel ready.", "when": "before", "status": "confirmed"}]
        )
        + "\nSTOP: M1"
    )
    cfg = _cfg(tmp_path / "replay")
    rt = MemoryRuntime(cfg, compiler=SemanticCompiler(ans, blocks=True, scene="chat", attempts=1))
    try:
        req_named = {
            "request_id": "legacy-699236e",
            "user_id": "u1",
            "session_id": "s1",
            "messages": [_msg(1, "assistant", "Parcel ready.", speaker="Alice")],
        }
        req_generic = {
            "request_id": "legacy-9614b2b",
            "user_id": "u1",
            "session_id": "s1",
            "messages": [_msg(2, "assistant", "Parcel ready.", speaker="assistant")],
        }
        rt.add(req_named)
        rt.add(req_generic)
        # Simulate unversioned legacy hashes in sqlite (699236e no speaker; 9614b2b "assistant")
        h_699236e = payload_hash(
            {
                "user_id": "u1",
                "session_id": "s1",
                "messages": [_msg(1, "assistant", "Parcel ready.")],
            }
        )
        h_9614b2b = payload_hash(
            {
                "user_id": "u1",
                "session_id": "s1",
                "messages": [_msg(2, "assistant", "Parcel ready.", speaker="assistant")],
            }
        )
        with sqlite3.connect(cfg.data_dir / "aml_source.sqlite") as conn:
            conn.execute(
                "UPDATE requests SET payload_hash=? WHERE request_id=?",
                (h_699236e, "legacy-699236e"),
            )
            conn.execute(
                "UPDATE requests SET payload_hash=? WHERE request_id=?",
                (h_9614b2b, "legacy-9614b2b"),
            )
            conn.commit()
        assert rt.add(req_named)["replayed"] is True
        assert rt.add(req_generic)["replayed"] is True

        mutated = dict(req_named)
        mutated["messages"] = [_msg(1, "assistant", "Tampered text.", speaker="Alice")]
        with pytest.raises(ConflictingReplay):
            rt.add(mutated)
    finally:
        rt.close()


def test_per_user_pathb_cache_invalidation_and_discover_bound_plus_sb_card_provenance(
    tmp_path: Path,
) -> None:
    pytest.importorskip("qdrant_client")
    entered, release = Event(), Event()

    def answer(prompt: str) -> str:
        if "\nSBS:\n" in prompt:
            entered.set()
            release.wait(10)
            return json.dumps(
                {
                    "stretches": [
                        {"sbs": "s1-s2", "closed": True, "summary": "Dispatch steps."}
                    ],
                    "settles": {},
                }
            )
        return (
            "ANALYSIS: x\nJSON:\n"
            + json.dumps(
                [
                    {
                        "turns": "M1",
                        "text": "The amber label was printed.",
                        "matter": "Amber label",
                        "logic": "shared-logic principle",
                        "when": "before",
                        "status": "confirmed",
                    },
                    {
                        "turns": "M2",
                        "text": "The opal receipt was filed.",
                        "matter": "Opal receipt",
                        "logic": "shared-logic principle",
                        "when": "before",
                        "status": "confirmed",
                    },
                ]
            )
            + "\nSTOP: M2"
        )

    cfg = _cfg(
        tmp_path / "pathb",
        embedding={"type": "openai", "model": "x", "dimension": 4},
    )
    cfg.line_read.update(
        {
            "pathb_skeleton_chars": 3000,
            "pathb_backfill": False,
            "sbs": 1,
            "sb_k": 1,
            "raw_k": 1,
            "hit_anchors": False,
            "thread_locate": 0,
        }
    )
    with patch("mr_mem_aml.runtime.build_embedding", return_value=_DeterministicEmbedding()):
        host = RuntimeHost(
            lambda: MemoryRuntime(
                cfg, compiler=SemanticCompiler(_Answers(answer), blocks=True, scene="chat")
            )
        )
    try:
        host.add(
            {
                "request_id": "ru",
                "user_id": "u",
                "session_id": "su",
                "messages": [
                    _msg(1, "user", "I printed the amber label."),
                    _msg(2, "user", "I filed the opal receipt."),
                ],
            }
        )
        with ThreadPoolExecutor(1) as pool:
            fut = pool.submit(host.flush, "u")
            assert entered.wait(10)
            mid_read = json.dumps(host.search({"user_id": "u", "query": "amber label"}, None))
            assert "amber label" in mid_read.lower()
            release.set()
            fut.result(timeout=10)

        # Post-stretch invalidation replaces the ungrouped cache entry so opal is returned
        after_read = json.dumps(host.search({"user_id": "u", "query": "amber label"}, None))
        assert "amber label" in after_read.lower()
        assert "opal receipt" in after_read.lower()
        u_keys_before = host.call(
            lambda: [k for k in host.runtime._pathb_cache if k[0] == "u"]
        )
        assert len(u_keys_before) == 1

        # Writing to another user "v" must NOT invalidate or duplicate user "u"'s cache entry
        entered.clear()
        release.set()
        host.add(
            {
                "request_id": "rv",
                "user_id": "v",
                "session_id": "sv",
                "messages": [
                    _msg(1, "user", "I printed the amber label."),
                    _msg(2, "user", "I filed the opal receipt."),
                ],
            }
        )
        host.flush("v")
        host.search({"user_id": "u", "query": "amber label"}, None)
        u_keys_after = host.call(
            lambda: [k for k in host.runtime._pathb_cache if k[0] == "u"]
        )
        assert u_keys_after == u_keys_before

        # Verify _sb_card host provenance fields (`source_refs` and `own_spans`)
        q_disc = host.discover(
            {"user_id": "u", "query": "shared-logic", "min_logic_sim": 0.5, "max_matter_sim": 0.99}
        )
        assert len(q_disc["data"]) >= 1
        card = q_disc["data"][0]
        assert isinstance(card["source_refs"], list) and len(card["source_refs"]) == 1
        sref = card["source_refs"][0]
        assert sref["source_namespace"] == "aml"
        assert sref["session_id"] == "su"
        assert sref["record_id"].startswith("ru:")
        assert isinstance(card["own_spans"], dict) and sref["record_id"] in card["own_spans"]
    finally:
        host.close()

    # Verify bounded pairwise matrix cap on cross_domain_logic_pairs
    rng = np.random.default_rng(7)
    big_m = {f"m{i:04d}": rng.normal(size=4).astype(np.float32) for i in range(700)}
    big_l = {f"m{i:04d}": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32) for i in range(700)}
    order = {f"m{i:04d}": i for i in range(700)}
    capped = cross_domain_logic_pairs(
        big_m, big_l, sb_order=order, min_logic_sim=0.9, max_matter_sim=0.99, top_k=5, max_nodes=64
    )
    assert len(capped) == 5
    for pair in capped:
        assert int(pair.left_id[1:]) >= 700 - 64
        assert int(pair.right_id[1:]) >= 700 - 64
