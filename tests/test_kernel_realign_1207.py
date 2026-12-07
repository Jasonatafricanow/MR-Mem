"""Regression & acceptance tests for MR-Mem kernel primitive realignment and unbounded elastic
readout (exp/kernel-realign-1207).

Covers:
1. Unbounded structural elastic readout (`profile="elastic"`):
   - Single-fact cliff cutoff (1 anchor out of 9, hundreds of chars, no singleton stretch repeat).
   - 10-step `after`/`updates` evolution chain (>15,000 chars total raw) delivered 100% intact.
   - Multi-entity query coverage (uncovered entity/numeric token rescues second anchor).
   - Standing instruction short-raw fix, selective imperative expansion, and non-blocking dedup.
2. Hard physical forget isolation (`hard_forget_isolation=True` + kernel `MemoryLifecycle`):
   - Compile-time `forgets: ["N1"]` -> `MemoryLifecycle.ARCHIVED` + `TenseStore.forgotten`,
     skipped by `MemoryRetrievalService` and readout, zero pink-elephant, restorable on
     later human reaffirmation.
   - Legacy zero-recompile `FORGOT` SB (`ptr["own"]` object-phrase extraction + cosine >= 0.58):
     user raw + co-block/adjacent `seq+1` AI echo + `FORGOT` directive 100% zeroed out, while
     same-turn unrelated topic and later reaffirmed matter survive untouched.
3. Kernel `contradicts_memory_ids` vs monotonic `updates` duality + `_link_steps` closed-fact
   lexical floor:
   - Monotonic state evolution (`updates: ["N1"]`) chains latest state via `TenseStore.settle`.
   - Irreversible historical contradiction (`contradicts: ["N1"]`) writes kernel
     `CommittedMemory.contradicts_memory_ids` with both memories `ACTIVE`; searching either side
     places both timestamped utterances together in one group with zero forbidden internal tags.
   - `_link_steps` reserves >= 4 rare-entity lexical slots for non-open historical facts.
4. Prompt subtraction of `holder`/`stance` + dedicated `CONFLICT` structural container:
   - `step1_prompt_topic` and `step1_prompt` (zh/en) no longer ask for `holder` or `stance`.
   - Deterministic `holder` derivation and non-assertive question/hypothetical guard when omitted.
   - Active `contradicts_memory_ids` pairs break the multi-SB stretch deadlock (`ga_sz >= 2`)
     and render inside a dedicated `CONFLICT[lang]` reconciliation container (both timestamps
     and exact human words side-by-side), with zero perturbation when no conflict edge is active.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from mr_mem.memory.contracts import MemoryLifecycle
from mr_mem.memory.embedding import EmbeddingIdentity
from mr_mem.memory.retrieval import MemoryRetrievalQuery
from mr_mem_aml import line_read as lr
from mr_mem_aml import moves as mv
from mr_mem_aml.compiler import SemanticCompiler
from mr_mem_aml.config import RuntimeConfig
from mr_mem_aml.runtime import MemoryRuntime
from mr_mem_aml.source_store import user_scope
from tests.test_nb_compiler import FakeBackend


def _ts(dt: datetime) -> int:
    return int(dt.timestamp() * 1000)


class _Step1WithAutoStretchBackend:
    """Feeds scripted Step 1 outputs while auto-closing any stretch summary call."""

    def __init__(self, step1_outputs: list[str]) -> None:
        self._step1 = list(step1_outputs)
        self.calls: list[str] = []

    def complete(self, prompt: str) -> str:
        self.calls.append(prompt)
        if "\nSBS：\n" in prompt or "\nSBS:\n" in prompt:
            marker = "\nSBS：\n" if "\nSBS：\n" in prompt else "\nSBS:\n"
            tail = prompt.split(marker, 1)[1]
            labels = [
                m.group(1)
                for ln in tail.splitlines()
                if (m := re.match(r"^([os]\d+)\b", ln.strip()))
            ]
            sbs_spec = ",".join(labels) if labels else "s1"
            return json.dumps(
                {
                    "stretches": [
                        {
                            "sbs": sbs_spec,
                            "from": None,
                            "closed": True,
                            "summary": "Auto closed stretch summary.",
                        }
                    ],
                    "settles": {},
                }
            )
        assert self._step1, "unexpected extra step1 backend call"
        return self._step1.pop(0)


def _runtime(
    tmp_path: Path,
    backend,
    *,
    line_read: dict | None = None,
    size: int = 2,
):
    cfg = RuntimeConfig(
        data_dir=tmp_path / "rt",
        compiler={"type": "command", "argv": ["unused"]},
        compile_window={"soft": size, "hard": size, "measure": "messages"},
        scene="chat",
        raw_base=True,
        raw_pieces=True,
        line_read=line_read if line_read is not None else {"profile": "elastic"},
    )
    compiler = SemanticCompiler(backend, attempts=1, scene="chat", blocks=True)
    return MemoryRuntime(cfg, compiler=compiler)


# ---------------------------------------------------------------------------
# 1. Elastic unbounded readout (`profile="elastic"`) & standing fixes
# ---------------------------------------------------------------------------


def test_elastic_profile_defaults_and_symmetric_profile_layering(tmp_path: Path) -> None:
    el = lr.LineReadPolicy.of({"profile": "elastic"})
    assert el.elastic_anchors is True
    assert el.elastic_rel_ratio == pytest.approx(0.72)
    assert el.elastic_rrf_ratio == pytest.approx(0.55)
    assert el.omit_singleton_stretch_summary is True
    assert el.hard_forget_isolation is True
    assert el.by_stretch is True
    assert el.raw_k == 12 and el.sb_k == 12 and el.sbs == 12
    assert el.thread_locate == 10 and el.thread_k == 0
    assert el.readout_tokens == 0
    assert el.pathb_skeleton_chars == 0
    assert el.standing_max_chars == 1200

    # Symmetric keys prevent config thread_locate=10 from leaking into aml/compact overrides
    assert lr.PROFILES["aml"]["thread_locate"] == 0
    assert lr.PROFILES["compact"]["thread_locate"] == 0
    rt = _runtime(tmp_path, FakeBackend([]), line_read={"profile": "elastic", "logic_k": 3})
    try:
        aml_pol = rt._read_policy(profile="aml")
        assert aml_pol.thread_locate == 0
        assert aml_pol.elastic_anchors is False
        assert aml_pol.hard_forget_isolation is False
        assert aml_pol.logic_k == 3

        compact_pol = rt._read_policy(profile="compact")
        assert compact_pol.thread_locate == 0
        assert compact_pol.elastic_anchors is False
        assert compact_pol.logic_k == 3
    finally:
        rt.close()


def test_elastic_point_query_cliff_single_anchor_and_no_singleton_part_summary() -> None:
    t0 = datetime(2026, 5, 1, 10, 0, tzinfo=UTC)
    steps: dict[str, lr.Step] = {
        "b_hit": lr.Step("人在京都古董店买了一把紫砂壶", t0, True, (1, 1)),
    }
    msgs: dict[str, lr.RawMessage] = {
        "r_hit": lr.RawMessage(
            "在京都锦市场旁那家古董店买了把紫砂壶，花了1800元。", "user", t0, (1, 1)
        ),
    }
    threads: dict[str, dict] = {
        "t_hit": {
            "summary": "前因无，人讲述在京都古董店买紫砂壶的经过与价格，后果已买下。",
            "members": ["b_hit"],
        }
    }
    rels = {"b_hit": 0.94}
    ranked = ["b_hit"]
    raw_records = ["r_hit"]
    for i in range(1, 9):
        bid = f"b_d{i}"
        rid = f"r_d{i}"
        ti = t0 + timedelta(days=i)
        steps[bid] = lr.Step(f"人聊到第{i}次周末逛街买日用品", ti, True, (i + 1, 1))
        msgs[rid] = lr.RawMessage(
            f"第{i}次逛街陪跑长段废话：" + ("顺便看看别的店铺和日常用品清单。" * 15),
            "user",
            ti,
            (i + 1, 1),
        )
        threads[f"t_d{i}"] = {"summary": f"周末逛街第{i}段摘要", "members": [bid]}
        rels[bid] = 0.48 - i * 0.02  # strictly below 0.72 * 0.94 = 0.6768
        ranked.append(bid)
        raw_records.append(rid)

    policy = lr.LineReadPolicy.of({"profile": "elastic"})
    items = lr.compose(
        "我在京都买的那把紫砂壶多少钱？",
        ranked,
        raw_records,
        step=steps.__getitem__,
        sources=lambda b: [b.replace("b_", "r_")],
        parents=lambda _: [],
        children=lambda _: [],
        message=msgs.get,
        lang="zh",
        policy=policy,
        threads=lambda: threads,
        hit_blocks=ranked,
        blocks_of=lambda r: [r.replace("r_", "b_")],
        relevance=lambda b: rels.get(b, 0.0),
    )
    line_items = [i for i in items if i["id"].startswith("line:")]
    assert len(line_items) == 1
    assert line_items[0]["id"] == "line:b_hit"
    full_text = "\n".join(i["content"] for i in items)
    assert "1800元" in full_text
    assert len(full_text) < 500
    # Zero low-relevance distractor raw words
    assert "陪跑长段废话" not in full_text
    # Singleton stretch must not repeat PART header or part_summary
    assert lr.PART["zh"] not in full_text
    assert "前因无，人讲述在京都古董店买紫砂壶的经过与价格" not in full_text


def test_elastic_long_10_step_evolution_chain_delivers_15k_chars_untruncated() -> None:
    t0 = datetime(2026, 1, 1, 9, 0, tzinfo=UTC)
    steps: dict[str, lr.Step] = {}
    msgs: dict[str, lr.RawMessage] = {}
    parents_map: dict[str, list[str]] = {}
    children_map: dict[str, list[str]] = {}
    succ_map: dict[str, list[str]] = {}
    ptrs: dict[str, dict] = {}

    total_raw_chars = 0
    for idx in range(1, 11):
        bid = f"b{idx}"
        rid = f"r{idx}"
        ti = t0 + timedelta(days=idx)
        body = (
            f"STAGE_{idx:02d}_START: "
            + (f"Migration step {idx} verified shard-{idx:02d} latency and checksums. " * 30)
            + f"STAGE_{idx:02d}_END_MARKER."
        )
        assert len(body) > 1600
        total_raw_chars += len(body)
        steps[bid] = lr.Step(f"The person completes migration phase {idx}", ti, True, (idx, 1))
        msgs[rid] = lr.RawMessage(body, "user", ti, (idx, 1))
        ptrs[bid] = {"own": {rid: [[0, len(body)]]}, "parts": [], "chars": True}
        if idx > 1:
            prev = f"b{idx - 1}"
            if idx % 2 == 0:
                parents_map[bid] = [prev]
                children_map.setdefault(prev, []).append(bid)
            else:
                succ_map.setdefault(prev, []).append(bid)
                parents_map[bid] = [prev]
                children_map.setdefault(prev, []).append(bid)

    assert total_raw_chars > 15_000

    # Only b1 is ranked at the top; b2..b10 are NOT even in ranked,
    # proving unbounded explicit graph closure expansion pulls all 10 steps intact.
    policy = lr.LineReadPolicy.of({"profile": "elastic"})
    items = lr.compose_within(
        "Show the full migration history from phase 1",
        ["b1"],
        ["r1"],
        step=steps.__getitem__,
        sources=lambda b: [b.replace("b", "r")],
        parents=lambda b: parents_map.get(b, []),
        children=lambda b: children_map.get(b, []),
        successors=lambda b: succ_map.get(b, []),
        message=msgs.get,
        pointers=ptrs.get,
        lang="en",
        policy=policy,
        threads=lambda: {
            "t_mig": {
                "members": [f"b{i}" for i in range(1, 11)],
                "summary": "Ten-phase database migration.",
            }
        },
        hit_blocks=["b1"],
        blocks_of=lambda r: [r.replace("r", "b")],
        relevance=lambda b: 0.95 if b == "b1" else 0.30,
    )
    full_text = "\n".join(i["content"] for i in items)
    assert len(full_text) > 15_000
    for idx in range(1, 11):
        assert f"STAGE_{idx:02d}_START:" in full_text
        assert f"STAGE_{idx:02d}_END_MARKER." in full_text


def test_elastic_multi_entity_query_admits_uncovered_entity_anchor() -> None:
    t0 = datetime(2026, 6, 1, 9, 0, tzinfo=UTC)
    steps = {
        "b_alpha": lr.Step("The person picks PostgreSQL for AlphaCore", t0, True, (1, 1)),
        "b_beta": lr.Step("The person picks DuckDB for BetaMesh", t0, True, (2, 1)),
        "b_noise": lr.Step("The person discusses lunch options", t0, True, (3, 1)),
    }
    msgs = {
        "r_alpha": lr.RawMessage("For AlphaCore we chose PostgreSQL 16.", "user", t0, (1, 1)),
        "r_beta": lr.RawMessage("For BetaMesh we chose DuckDB 1.1.", "user", t0, (2, 1)),
        "r_noise": lr.RawMessage("Let's grab sandwiches for lunch.", "user", t0, (3, 1)),
    }
    rels = {"b_alpha": 0.92, "b_beta": 0.55, "b_noise": 0.30}
    items = lr.compose(
        "Compare the database choices for AlphaCore and BetaMesh",
        ["b_alpha", "b_beta", "b_noise"],
        ["r_alpha", "r_beta", "r_noise"],
        step=steps.__getitem__,
        sources=lambda b: [b.replace("b_", "r_")],
        parents=lambda _: [],
        children=lambda _: [],
        message=msgs.get,
        lang="en",
        policy=lr.LineReadPolicy.of({"profile": "elastic"}),
        hit_blocks=["b_alpha", "b_beta", "b_noise"],
        blocks_of=lambda r: [r.replace("r_", "b_")],
        relevance=lambda b: rels[b],
    )
    full_text = "\n".join(i["content"] for i in items)
    assert "PostgreSQL 16" in full_text
    assert "DuckDB 1.1" in full_text
    assert "sandwiches" not in full_text


def test_standing_short_raw_selective_expansion_and_no_false_dedup_masking() -> None:
    t0 = datetime(2026, 6, 1, 9, 0, tzinfo=UTC)
    # Short standing directive (raw only 15 chars longer than SB -> previously dropped by +60!)
    steps = {
        "st_code": lr.Step("The person sets Python docstring rules", t0, True, (1, 1)),
        "st_cook": lr.Step("The person sets spicy food preferences", t0, True, (1, 2)),
        "b_main": lr.Step("The person asks about spicy chili oil recipe", t0, True, (2, 1)),
    }
    msgs = {
        "r_code": lr.RawMessage(
            "Always write NumPy-style docstrings with **Args**.", "user", t0, (1, 1)
        ),
        "r_cook": lr.RawMessage("Never add peanuts; use Sichuan chili oil.", "user", t0, (1, 2)),
        "r_main": lr.RawMessage("Let's review my Python docstring setup.", "user", t0, (2, 1)),
    }
    src_map = {
        "st_code": ["r_code"],
        "st_cook": ["r_cook"],
        "b_main": ["r_main", "r_cook"],
    }
    blk_map = {
        "r_code": ["st_code"],
        "r_cook": ["st_cook", "b_main"],
        "r_main": ["b_main"],
    }
    items = lr.compose(
        "How should I write Python docstrings?",
        ["b_main"],
        ["r_main", "r_cook"],
        step=steps.__getitem__,
        sources=src_map.__getitem__,
        parents=lambda _: [],
        children=lambda _: [],
        message=msgs.get,
        lang="en",
        policy=lr.LineReadPolicy.of({"profile": "elastic"}),
        standing=["st_code", "st_cook"],
        blocks_of=blk_map.__getitem__,
        relevance=lambda b: {"st_code": 0.85, "st_cook": 0.12, "b_main": 0.90}[b],
    )
    standing_item = next(i for i in items if i["id"] == "standing")
    # Both third-person SB stems are listed in standing
    assert "The person sets Python docstring rules" in standing_item["content"]
    assert "The person sets spicy food preferences" in standing_item["content"]
    # Short raw of query-matching st_code IS expanded (no +60 black hole!)
    assert "NumPy-style docstrings with **Args**" in standing_item["content"]
    # Unrelated st_cook's first-person imperative raw is NOT expanded inside id="standing"
    assert "Never add peanuts" not in standing_item["content"]
    # And because r_cook was NOT emitted in standing, r_cook is NOT masked out of b_main below!
    body_item = next(i for i in items if i["id"] == "line:b_main")
    assert "Never add peanuts; use Sichuan chili oil." in body_item["content"]


# ---------------------------------------------------------------------------
# 2. Hard physical forget isolation (kernel MemoryLifecycle + legacy FORGOT)
# ---------------------------------------------------------------------------


def test_compile_forgets_archives_in_kernel_skips_retrieval_and_restores_on_reaffirm(
    tmp_path: Path,
) -> None:
    t1 = datetime(2026, 3, 1, 10, 0, tzinfo=UTC)
    t2 = datetime(2026, 3, 5, 10, 0, tzinfo=UTC)
    t3 = datetime(2026, 3, 10, 10, 0, tzinfo=UTC)

    step1_w1 = (
        "ANALYSIS\n人与助手对话。\nM1：新：记录在柏林工作\nJSON:\n"
        + json.dumps(
            [
                {
                    "turns": "M1-M2",
                    "text": "人说自己曾在 SaffronVault 柏林办公室工作，助手确认。",
                    "matter": "曾在 SaffronVault 柏林办公室工作",
                    "when": "before",
                    "status": "confirmed",
                    "standing": False,
                }
            ],
            ensure_ascii=False,
        )
        + "\nSTOP: M2"
    )
    step1_w2 = (
        "ANALYSIS\n人与助手对话。\nM1：新：要求忘掉在柏林工作\nJSON:\n"
        + json.dumps(
            [
                {
                    "turns": "M1-M2",
                    "text": "人要求忘掉之前说的在 SaffronVault 柏林办公室工作，助手确认。",
                    "matter": "要求忘掉在 SaffronVault 柏林办公室工作",
                    "when": "before",
                    "status": "confirmed",
                    "standing": True,
                    "forgets": ["N1"],
                }
            ],
            ensure_ascii=False,
        )
        + "\nSTOP: M2"
    )
    step1_w3 = (
        "ANALYSIS\n人与助手对话。\nM1：新：重新确认曾在柏林工作\nJSON:\n"
        + json.dumps(
            [
                {
                    "turns": "M1-M2",
                    "text": "人重新确认自己确实在 SaffronVault 柏林办公室工作过，助手收到。",
                    "matter": "重新确认曾在 SaffronVault 柏林办公室工作",
                    "when": "before",
                    "status": "confirmed",
                    "standing": False,
                }
            ],
            ensure_ascii=False,
        )
        + "\nSTOP: M2"
    )
    rt = _runtime(tmp_path, FakeBackend([step1_w1, step1_w2, step1_w3]))
    try:
        rt.add(
            {
                "request_id": "r1",
                "user_id": "u1",
                "session_id": "s1",
                "messages": [
                    {
                        "role": "user",
                        "content": "我之前在 SaffronVault 柏林办公室工作过。",
                        "timestamp": _ts(t1),
                    },
                    {
                        "role": "assistant",
                        "content": "好的，记下了你在 SaffronVault 柏林办公室工作过。",
                        "timestamp": _ts(t1 + timedelta(seconds=10)),
                    },
                ],
            }
        )
        rt.flush("u1")
        mem1 = rt.core.canonical.load_all()[0]
        assert mem1.lifecycle is MemoryLifecycle.ACTIVE

        rt.add(
            {
                "request_id": "r2",
                "user_id": "u1",
                "session_id": "s2",
                "messages": [
                    {
                        "role": "user",
                        "content": "请忘掉我之前说的 SaffronVault 柏林办公室工作。",
                        "timestamp": _ts(t2),
                    },
                    {
                        "role": "assistant",
                        "content": "好的，我已经忘掉你在 SaffronVault 柏林办公室的事。",
                        "timestamp": _ts(t2 + timedelta(seconds=10)),
                    },
                ],
            }
        )
        rt.flush("u1")

        # 1) Kernel lifecycle transitioned to ARCHIVED + TenseStore.forgotten persisted
        reloaded = rt.core.canonical.get(mem1.memory_id)
        assert reloaded is not None and reloaded.lifecycle is MemoryLifecycle.ARCHIVED
        tree = rt.tree_for(user_scope("u1"))
        assert mem1.memory_id in tree.tense.forgotten_ids()

        # 2) Kernel MemoryRetrievalService hard-skips ARCHIVED memory
        resolved = rt._retrieval().search(
            MemoryRetrievalQuery(scope=user_scope("u1"), text="SaffronVault 柏林", limit=10)
        )
        assert all(r.memory.memory_id != mem1.memory_id for r in resolved)

        # 3) Elastic readout (fact-hard-seal + scoped-tombstone):
        #    forgotten fact & raw/echo are 100% sealed, while concise third-person FORGET
        #    tombstone stays visible inside id="standing" (never expanding directive raw/ack).
        res = rt.search({"user_id": "u1", "query": "SaffronVault 柏林工作", "profile": "elastic"})
        out_text = "\n".join(i["content"] for i in res["data"])
        assert "人说自己曾在 SaffronVault 柏林办公室工作" not in out_text
        assert "请忘掉我之前说的 SaffronVault" not in out_text
        assert "好的，我已经忘掉" not in out_text
        assert lr.FORGET["zh"] in out_text

        # 4) Later human reaffirmation restores mem1 back to ACTIVE
        rt.add(
            {
                "request_id": "r3",
                "user_id": "u1",
                "session_id": "s3",
                "messages": [
                    {
                        "role": "user",
                        "content": "还是记下来吧，我确实在 SaffronVault 柏林办公室工作过。",
                        "timestamp": _ts(t3),
                    },
                    {
                        "role": "assistant",
                        "content": "收到，重新记录。",
                        "timestamp": _ts(t3 + timedelta(seconds=10)),
                    },
                ],
            }
        )
        rt.flush("u1")
        restored = rt.core.canonical.get(mem1.memory_id)
        assert restored is not None and restored.lifecycle is MemoryLifecycle.ACTIVE
        assert mem1.memory_id not in tree.tense.forgotten_ids()
    finally:
        rt.close()


def test_assistant_only_cannot_trigger_forgets() -> None:
    [sb] = mv.parse_step1_chat(
        [
            {
                "turns": "M1",
                "text": "The assistant forgets the earlier note",
                "when": "before",
                "status": "confirmed",
                "forgets": ["N1"],
            }
        ],
        ["assistant"],
        n_steps=1,
        texts=["I will forget that note."],
    )
    assert sb["holder"] == "assistant"
    assert sb["forgets"] == []


class _ForgetCosineEmbedding:
    """Deterministic embedding where the stripped object phrase aligns >= 0.58 with the old
    matter, while unrelated topics stay orthogonal."""

    identity = EmbeddingIdentity("test", "forget-cos-4d", 4, "r1")

    def embed(self, text: str) -> tuple[float, ...]:
        t = text.lower()
        if "velvet" in t or "orchid" in t or "purple" in t:
            return (0.95, 0.30, 0.0, 0.0)
        if "espresso" in t or "cortado" in t or "coffee" in t:
            return (0.0, 0.0, 1.0, 0.0)
        if "kayak" in t or "paddle" in t or "dawnlake" in t:
            return (0.0, 0.0, 0.0, 1.0)
        return (0.1, 0.1, 0.1, 0.1)


def test_legacy_forgot_sb_four_part_hard_barrier_zeroes_user_ai_echo_and_keeps_unrelated(
    tmp_path: Path,
) -> None:
    """Zero-recompile legacy DB mode: NO explicit `forgets` edge; sealing relies strictly on
    `FORGOT` SB's `ptr['own']` object phrase + cosine/lexical matching, sealing:
    1) old target SB
    2) old human raw span
    3) co-block AND adjacent seq+1 AI echo repeating the forgotten entity
    4) the FORGOT directive SB and its own source/ack records (under hard_forget_isolation=True)
    while leaving same-turn unrelated topic and later reaffirmed matter 100% untouched."""
    t1 = datetime(2026, 4, 1, 9, 0, tzinfo=UTC)
    t2 = datetime(2026, 4, 2, 9, 0, tzinfo=UTC)
    t3 = datetime(2026, 4, 3, 9, 0, tzinfo=UTC)
    t4 = datetime(2026, 4, 4, 9, 0, tzinfo=UTC)

    w1 = (
        "ANALYSIS\nPerson and assistant.\nM1: new: VelvetOrchid hobby\nJSON:\n"
        + json.dumps(
            [
                {
                    "turns": "M1",
                    "text": "The person shares their secret botanical collection",
                    "matter": "Secret purple VelvetOrchid botanical collection",
                    "when": "before",
                    "status": "confirmed",
                    "standing": False,
                }
            ]
        )
        + "\nSTOP: M2"
    )
    w2 = (
        "ANALYSIS\nPerson and assistant.\n"
        "M1: split: kayak - new: kayaking; coffee - new: coffee\nJSON:\n"
        + json.dumps(
            [
                {
                    "turns": "M1.1",
                    "text": "The person goes kayaking at DawnLake",
                    "matter": "Kayaking hobby at DawnLake",
                    "when": "before",
                    "status": "confirmed",
                    "standing": False,
                },
                {
                    "turns": "M1.2",
                    "text": "The person drinks oat cortado coffee",
                    "matter": "Morning oat cortado coffee habit",
                    "when": "before",
                    "status": "confirmed",
                    "standing": False,
                },
            ]
        )
        + "\nSTOP: M2"
    )
    w3 = (
        "ANALYSIS\nPerson and assistant.\nM1: new: forget orchid\nM3: new: forget kayak\nJSON:\n"
        + json.dumps(
            [
                {
                    "turns": "M1",
                    "text": "The person asks to forget that earlier item",
                    "matter": "Forget earlier item",
                    "when": "before",
                    "status": "confirmed",
                    "standing": True,
                },
                {
                    "turns": "M3",
                    "text": "The person asks to forget kayaking at DawnLake",
                    "matter": "Forget kayaking at DawnLake",
                    "when": "before",
                    "status": "confirmed",
                    "standing": True,
                },
            ]
        )
        + "\nSTOP: M4"
    )
    w4 = (
        "ANALYSIS\nPerson and assistant.\nM1: new: reaffirm kayaking\nJSON:\n"
        + json.dumps(
            [
                {
                    "turns": "M1-M2",
                    "text": "The person says they love kayaking at DawnLake again",
                    "matter": "Resumed kayaking at DawnLake",
                    "when": "before",
                    "status": "confirmed",
                    "standing": False,
                }
            ]
        )
        + "\nSTOP: M2"
    )

    rt = _runtime(tmp_path, _Step1WithAutoStretchBackend([w1, w2, w3, w4]), size=4)
    rt.embedding = _ForgetCosineEmbedding()
    try:
        rt.add(
            {
                "request_id": "r1",
                "user_id": "u1",
                "session_id": "s1",
                "messages": [
                    {
                        "role": "user",
                        "content": "I secretly grow VelvetOrchid in my greenhouse.",
                        "timestamp": _ts(t1),
                    },
                    # Adjacent seq+1 orphan AI echo (NOT included in M1 SB sources!)
                    {
                        "role": "assistant",
                        "content": "Got it, you grow VelvetOrchid in your greenhouse!",
                        "timestamp": _ts(t1 + timedelta(seconds=5)),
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
                        "content": (
                            "I love kayaking at DawnLake every Sunday.\n\n"
                            "Every morning I brew an oat cortado coffee with Ethiopian beans."
                        ),
                        "timestamp": _ts(t2),
                    },
                    {
                        "role": "assistant",
                        "content": "Sounds great!",
                        "timestamp": _ts(t2 + timedelta(seconds=5)),
                    },
                ],
            }
        )
        rt.flush("u1")
        rt.add(
            {
                "request_id": "r3",
                "user_id": "u1",
                "session_id": "s3",
                "messages": [
                    {
                        "role": "user",
                        "content": "Please forget what I told you about VelvetOrchid.",
                        "timestamp": _ts(t3),
                    },
                    {
                        "role": "assistant",
                        "content": "Sure, I have forgotten VelvetOrchid.",
                        "timestamp": _ts(t3 + timedelta(seconds=5)),
                    },
                    {
                        "role": "user",
                        "content": "Please forget that I go kayaking at DawnLake.",
                        "timestamp": _ts(t3 + timedelta(seconds=20)),
                    },
                    {
                        "role": "assistant",
                        "content": "Okay, forgotten kayaking at DawnLake.",
                        "timestamp": _ts(t3 + timedelta(seconds=25)),
                    },
                ],
            }
        )
        rt.flush("u1")
        rt.add(
            {
                "request_id": "r4",
                "user_id": "u1",
                "session_id": "s4",
                "messages": [
                    {
                        "role": "user",
                        "content": "Actually I am back to kayaking at DawnLake every weekend!",
                        "timestamp": _ts(t4),
                    },
                    {
                        "role": "assistant",
                        "content": "Awesome, noted!",
                        "timestamp": _ts(t4 + timedelta(seconds=5)),
                    },
                ],
            }
        )
        rt.flush("u1")

        # 1) Querying VelvetOrchid under elastic (fact-hard-seal + scoped-tombstone):
        #    old fact SB + user raw + orphan seq+1 AI echo + directive raw/ack ALL 100% zeroed,
        #    while concise third-person FORGET tombstone remains inside id="standing"!
        res_orchid = rt.search(
            {"user_id": "u1", "query": "VelvetOrchid greenhouse", "profile": "elastic"}
        )
        orchid_txt = "\n".join(i["content"] for i in res_orchid["data"])
        assert "I secretly grow VelvetOrchid" not in orchid_txt
        assert "Got it, you grow VelvetOrchid" not in orchid_txt
        assert "Please forget what I told you about VelvetOrchid" not in orchid_txt
        assert "Sure, I have forgotten VelvetOrchid" not in orchid_txt
        assert lr.FORGET["en"] in orchid_txt

        # 2) Same-turn unrelated topic (oat cortado coffee) is completely unaffected (0 false seal)
        res_coffee = rt.search(
            {"user_id": "u1", "query": "oat cortado coffee", "profile": "elastic"}
        )
        coffee_txt = "\n".join(i["content"] for i in res_coffee["data"])
        assert "oat cortado coffee" in coffee_txt

        # 3) Later reaffirmed matter (kayaking at DawnLake) survives completely unaffected
        res_kayak = rt.search(
            {"user_id": "u1", "query": "kayaking DawnLake", "profile": "elastic"}
        )
        kayak_txt = "\n".join(i["content"] for i in res_kayak["data"])
        assert "DawnLake" in kayak_txt
    finally:
        rt.close()


# ---------------------------------------------------------------------------
# 3. Kernel `contradicts_memory_ids` vs `updates` duality & `_link_steps` floor
# ---------------------------------------------------------------------------


def test_updates_monotonic_evolution_vs_contradicts_kernel_bidirectional_binding(
    tmp_path: Path,
) -> None:
    t1 = datetime(2026, 1, 10, 9, 0, tzinfo=UTC)
    t2 = datetime(2026, 2, 10, 9, 0, tzinfo=UTC)
    t3 = datetime(2026, 3, 10, 9, 0, tzinfo=UTC)
    t4 = datetime(2026, 4, 10, 9, 0, tzinfo=UTC)

    w_upd_1 = (
        "ANALYSIS\n人与助手。\nM1：新：没跑过马拉松\nJSON:\n"
        + json.dumps(
            [
                {
                    "turns": "M1-M2",
                    "text": "人表示之前从没跑过任何长跑马拉松赛事。",
                    "matter": "之前从没跑过长跑马拉松赛事",
                    "when": "before",
                    "status": "confirmed",
                    "standing": False,
                }
            ],
            ensure_ascii=False,
        )
        + "\nSTOP: M2"
    )
    w_upd_2 = (
        "ANALYSIS\n人与助手。\nM1：新：完成半马\nJSON:\n"
        + json.dumps(
            [
                {
                    "turns": "M1-M2",
                    "text": "人报告刚跑完了人生第一个半程马拉松。",
                    "matter": "完成了人生第一个半程马拉松",
                    "when": "before",
                    "status": "confirmed",
                    "standing": False,
                    "updates": ["N1"],
                }
            ],
            ensure_ascii=False,
        )
        + "\nSTOP: M2"
    )

    w_con_1 = (
        "ANALYSIS\n人与助手。\nM1：新：2021年跑过全马\nJSON:\n"
        + json.dumps(
            [
                {
                    "turns": "M1-M2",
                    "text": "人讲述自己在2021年完成过柏林全程马拉松。",
                    "matter": "2021年完成过柏林全程马拉松",
                    "when": "before",
                    "status": "confirmed",
                    "standing": False,
                }
            ],
            ensure_ascii=False,
        )
        + "\nSTOP: M2"
    )
    w_con_2 = (
        "ANALYSIS\n人与助手。\nM1：新：声称这辈子从未跑过马拉松\nJSON:\n"
        + json.dumps(
            [
                {
                    "turns": "M1-M2",
                    "text": "人声称自己这辈子从未跑过任何全程马拉松。",
                    "matter": "声称这辈子从未跑过全程马拉松",
                    "when": "before",
                    "status": "confirmed",
                    "standing": False,
                    "contradicts": ["N1"],
                }
            ],
            ensure_ascii=False,
        )
        + "\nSTOP: M2"
    )

    # Sub-test A: updates
    rt_upd = _runtime(tmp_path / "upd", FakeBackend([w_upd_1, w_upd_2]))
    try:
        rt_upd.add(
            {
                "request_id": "u1",
                "user_id": "ua",
                "session_id": "s1",
                "messages": [
                    {
                        "role": "user",
                        "content": "我以前从来没跑过长跑马拉松赛事。",
                        "timestamp": _ts(t1),
                    },
                    {
                        "role": "assistant",
                        "content": "可以慢慢练起来。",
                        "timestamp": _ts(t1 + timedelta(seconds=5)),
                    },
                ],
            }
        )
        rt_upd.flush("ua")
        old_mem = rt_upd.core.canonical.load_all()[0]

        rt_upd.add(
            {
                "request_id": "u2",
                "user_id": "ua",
                "session_id": "s2",
                "messages": [
                    {
                        "role": "user",
                        "content": "今天终于跑完了人生第一个半程马拉松，配速很稳！",
                        "timestamp": _ts(t2),
                    },
                    {
                        "role": "assistant",
                        "content": "恭喜完赛！",
                        "timestamp": _ts(t2 + timedelta(seconds=5)),
                    },
                ],
            }
        )
        rt_upd.flush("ua")
        all_upd = rt_upd.core.canonical.load_all()
        new_mem = next(m for m in all_upd if m.memory_id != old_mem.memory_id)
        assert old_mem.lifecycle is MemoryLifecycle.ACTIVE
        assert new_mem.lifecycle is MemoryLifecycle.ACTIVE
        assert new_mem.contradicts_memory_ids == ()
        tree_u = rt_upd.tree_for(user_scope("ua"))
        assert new_mem.memory_id in tree_u.tense.settled_by(old_mem.memory_id, t4)

        res_u = rt_upd.search(
            {"user_id": "ua", "query": "以前从来没跑过长跑马拉松", "profile": "elastic"}
        )
        txt_u = "\n".join(i["content"] for i in res_u["data"])
        assert "人生第一个半程马拉松" in txt_u
    finally:
        rt_upd.close()

    # Sub-test B: contradicts_memory_ids
    rt_con = _runtime(tmp_path / "con", FakeBackend([w_con_1, w_con_2]))
    try:
        rt_con.add(
            {
                "request_id": "c1",
                "user_id": "ub",
                "session_id": "s1",
                "messages": [
                    {
                        "role": "user",
                        "content": "我2021年秋天跑过一次柏林全程马拉松，成绩3小时42分。",
                        "timestamp": _ts(t3),
                    },
                    {
                        "role": "assistant",
                        "content": "很厉害的成绩！",
                        "timestamp": _ts(t3 + timedelta(seconds=5)),
                    },
                ],
            }
        )
        rt_con.flush("ub")
        fact_old = rt_con.core.canonical.load_all()[0]

        rt_con.add(
            {
                "request_id": "c2",
                "user_id": "ub",
                "session_id": "s2",
                "messages": [
                    {
                        "role": "user",
                        "content": "我这辈子压根从来没有跑过任何全程马拉松，太伤膝盖了。",
                        "timestamp": _ts(t4),
                    },
                    {
                        "role": "assistant",
                        "content": "明白你的顾虑。",
                        "timestamp": _ts(t4 + timedelta(seconds=5)),
                    },
                ],
            }
        )
        rt_con.flush("ub")
        all_con = rt_con.core.canonical.load_all()
        fact_new = next(m for m in all_con if m.memory_id != fact_old.memory_id)

        # Kernel CommittedMemory.contradicts_memory_ids persisted & both memories remain ACTIVE
        assert fact_old.lifecycle is MemoryLifecycle.ACTIVE
        assert fact_new.lifecycle is MemoryLifecycle.ACTIVE
        assert fact_old.memory_id in fact_new.contradicts_memory_ids

        # Searching EITHER end brings both timestamped human utterances into the SAME group,
        # in chronological order, with ZERO forbidden internal tags ([confirmed; before] etc.)
        for q in ("2021年秋天 柏林全程马拉松 3小时42分", "这辈子压根从来没有跑过 伤膝盖"):
            res = rt_con.search({"user_id": "ub", "query": q, "profile": "elastic"})
            line_items = [i for i in res["data"] if i["id"].startswith("line:")]
            assert len(line_items) == 1
            body = line_items[0]["content"]
            assert body.startswith(lr.CONFLICT["zh"])
            assert "2026-03-10" in body and "3小时42分" in body
            assert "2026-04-10" in body and "太伤膝盖了" in body
            assert body.index("3小时42分") < body.index("太伤膝盖了")
            assert not re.search(r"\[(confirmed|likely|negated|unknown)(?:; [^\]]*)?\]", body)
            assert "later settled" not in body and "后来有了结果" not in body
    finally:
        rt_con.close()


def test_link_steps_guarantees_four_lexical_slots_for_non_open_historical_facts(
    tmp_path: Path,
) -> None:
    rt = _runtime(tmp_path, FakeBackend([]))
    try:
        base_dt = datetime(2026, 1, 1, 8, 0, tzinfo=UTC)
        pool: dict[str, dict] = {}
        for i in range(20):
            mid = f"open_{i}"
            pool[mid] = {
                "id": mid,
                "node": f"n_{mid}",
                "text": f"The person plans task AlphaShared {i}",
                "matter": f"Plan task AlphaShared {i}",
                "at": base_dt + timedelta(hours=i),
                "timed": True,
                "keys": frozenset({("user", "", f"open {i}", None)}),
                "session": "s_old_open",
                "mine": False,
                "open": True,
            }
        rare_entities = ["ZirconValve", "KestrelPump", "ObsidianRelay", "QuartzSwitch"]
        for i, ent in enumerate(rare_entities):
            mid = f"closed_{i}"
            pool[mid] = {
                "id": mid,
                "node": f"n_{mid}",
                "text": f"The person installed {ent} in 2021",
                "matter": f"Installed {ent} in 2021",
                "at": base_dt - timedelta(days=365 - i),
                "timed": True,
                "keys": frozenset({("user", "", f"closed {ent}", None)}),
                "session": f"s_hist_{i}",
                "mine": False,
                "open": False,
            }
        res = rt._link_steps(
            {
                "pool": pool,
                "sessions": {"s_now"},
                "queries": [
                    "Check AlphaShared status along with ZirconValve, KestrelPump, "
                    "ObsidianRelay, and QuartzSwitch."
                ],
                "tz": 0,
                "lang": "en",
            }
        )
        woken_nodes = set(res["known"].values())
        for i in range(4):
            assert f"n_closed_{i}" in woken_nodes
    finally:
        rt.close()


# ---------------------------------------------------------------------------
# 4. Prompt subtraction (`holder`/`stance`) + `CONFLICT` container readout
# ---------------------------------------------------------------------------


def test_step1_prompts_omit_holder_and_stance_and_pipeline_runs_without_them(
    tmp_path: Path,
) -> None:
    sample_new = [{"role": "user", "text": "We moved to PostgreSQL."}]
    for lang in ("zh", "en"):
        p_topic = mv.step1_prompt_topic(lang, sample_new, [])
        p_work = mv.step1_prompt(lang, sample_new, [])
        for prompt in (p_topic, p_work):
            assert '"holder"' not in prompt
            assert '"stance"' not in prompt
            assert "- holder" not in prompt
            assert "- stance" not in prompt
    # Keep standing example for backwards compatibility with test_aml_moves.py:273
    assert '"standing":false' in mv.step1_prompt_topic("en", sample_new, [])

    # Deterministic holder derivation & non-assertive question guard when holder/stance omitted
    parsed = mv.parse_step1_chat(
        [
            {
                "turns": "M1",
                "text": "人决定采用 PostgreSQL",
                "when": "before",
                "status": "confirmed",
                "updates": ["N1"],
            },
            {
                "turns": "M2",
                "text": "助手说明了安装步骤",
                "when": "before",
                "status": "confirmed",
                "updates": ["N1"],
            },
            {
                "turns": "M3",
                "text": "小林建议做性能压测",
                "when": "before",
                "status": "confirmed",
                "updates": ["N1"],
            },
            {
                "turns": "M4",
                "text": "人询问数据库迁移完了吗？",
                "when": "before",
                "status": "confirmed",
                "settles": ["N1"],
                "updates": ["N1"],
                "contradicts": ["N1"],
            },
        ],
        ["user", "assistant", "assistant", "user"],
        texts=["决定改用 PostgreSQL。", "安装步骤如下。", "我建议压测。", "迁移完了吗？"],
        n_steps=1,
        speakers=["", "", "小林", ""],
        interleaved=True,
    )
    assert parsed[0]["holder"] == "self" and parsed[0]["updates"] == ["N1"]
    assert parsed[1]["holder"] == "assistant" and parsed[1]["updates"] == []
    assert parsed[2]["holder"] == "peer" and parsed[2]["updates"] == []
    assert parsed[3]["holder"] == "self"
    assert parsed[3]["settles"] == []
    assert parsed[3]["updates"] == []
    assert parsed[3]["contradicts"] == []

    # End-to-end compile -> commit -> readout with zero holder/stance in model JSON
    t0 = datetime(2026, 6, 1, 10, 0, tzinfo=UTC)
    ans = (
        "ANALYSIS\n人与助手。\nM1：新：选定 PostgreSQL\nJSON:\n"
        + json.dumps(
            [
                {
                    "turns": "M1-M2",
                    "text": "人决定把生产数据库切换到 PostgreSQL，助手确认。",
                    "matter": "生产数据库切换到 PostgreSQL",
                    "when": "before",
                    "status": "confirmed",
                    "standing": False,
                }
            ],
            ensure_ascii=False,
        )
        + "\nSTOP: M2"
    )
    rt = _runtime(tmp_path, FakeBackend([ans]))
    try:
        rt.add(
            {
                "request_id": "r1",
                "user_id": "u1",
                "session_id": "s1",
                "messages": [
                    {
                        "role": "user",
                        "content": "生产数据库正式切换到 PostgreSQL 16。",
                        "timestamp": _ts(t0),
                    },
                    {
                        "role": "assistant",
                        "content": "明白。",
                        "timestamp": _ts(t0 + timedelta(seconds=5)),
                    },
                ],
            }
        )
        rt.flush("u1")
        mems = rt.core.canonical.load_all()
        assert len(mems) == 1
        assert dict(mems[0].attributes).get("holder") == "self"
        res = rt.search({"user_id": "u1", "query": "PostgreSQL 16", "profile": "elastic"})
        assert "PostgreSQL 16" in "\n".join(i["content"] for i in res["data"])
    finally:
        rt.close()


def test_conflict_container_breaks_stretch_deadlock_and_preserves_zero_perturbation() -> None:
    """Active contradicts_memory_ids pairs MUST break the multi-SB stretch deadlock (ga_sz >= 2),
    render inside dedicated CONFLICT[lang] reconciliation containers in chronological order with
    both timestamps & exact human words, and leave conflict-free readouts 100% untouched."""
    policy = lr.LineReadPolicy.of({"profile": "elastic"})
    t1 = datetime(2026, 3, 1, 10, 0, tzinfo=UTC)
    t2 = datetime(2026, 3, 2, 11, 0, tzinfo=UTC)
    t3 = datetime(2026, 3, 3, 12, 0, tzinfo=UTC)
    t4 = datetime(2026, 3, 4, 13, 0, tzinfo=UTC)
    t5 = datetime(2026, 3, 5, 14, 0, tzinfo=UTC)

    # b_early is standalone; b_late lives inside a 3-SB stretch {b_s1, b_s2, b_late} (gb_sz=3 >= 2)
    steps_map = {
        "b_early": lr.Step(
            text="The person states they prefer Bootstrap 5.3.0 [confirmed; before]",
            time=t1,
            past=True,
            place=(1, 1),
        ),
        "b_s1": lr.Step(
            text="The person sets up the CSS grid layout [confirmed; before]",
            time=t2,
            past=True,
            place=(1, 2),
        ),
        "b_s2": lr.Step(
            text="The person adjusts navbar breakpoints [confirmed; before]",
            time=t3,
            past=True,
            place=(1, 3),
        ),
        "b_late": lr.Step(
            text=(
                "The person states they never implemented any Bootstrap components"
                " [confirmed; before]"
            ),
            time=t4,
            past=True,
            place=(1, 4),
        ),
        "b_other": lr.Step(
            text="The person checks deployment logs [confirmed; before]",
            time=t5,
            past=True,
            place=(1, 5),
        ),
    }
    msgs = {
        "r_early": lr.RawMessage(
            role="user",
            text="I prefer Bootstrap 5.3.0 and already used its card classes.",
            time=t1,
            place=(1, 1),
        ),
        "r_s1": lr.RawMessage(role="user", text="Configured CSS grid.", time=t2, place=(1, 2)),
        "r_s2": lr.RawMessage(role="user", text="Adjusted navbar.", time=t3, place=(1, 3)),
        "r_late": lr.RawMessage(
            role="user",
            text="I have never implemented any Bootstrap components in this project.",
            time=t4,
            place=(1, 4),
        ),
        "r_other": lr.RawMessage(role="user", text="Checked logs.", time=t5, place=(1, 5)),
    }
    srcs = {
        "b_early": ("r_early",),
        "b_s1": ("r_s1",),
        "b_s2": ("r_s2",),
        "b_late": ("r_late",),
        "b_other": ("r_other",),
    }
    ptrs = {k: {"own": {v[0]: None}, "parts": []} for k, v in srcs.items()}
    threads_data = {
        "th_big": {
            "summary": "Frontend layout and styling work",
            "members": ["b_s1", "b_s2", "b_late"],
        }
    }
    common_kw = dict(
        policy=policy,
        step=lambda b: steps_map[b],
        sources=lambda b: srcs[b],
        pointers=lambda b: ptrs[b],
        message=lambda r: msgs.get(r),
        blocks_of=lambda r: [k for k, v in srcs.items() if r in v],
        parents=lambda b: ("b_s1",) if b == "b_s2" else (("b_s2",) if b == "b_late" else ()),
        children=lambda b: ("b_s2",) if b == "b_s1" else (("b_late",) if b == "b_s2" else ()),
        threads=lambda: threads_data,
        lang="en",
    )

    # 1) With active contradicts edge across standalone <-> 3-SB stretch:
    #    extracted into ONE dedicated CONFLICT["en"] item in chronological order!
    conflict_map = {"b_early": ("b_late",), "b_late": ("b_early",)}
    items_conflict = lr.compose(
        "Did the person implement Bootstrap components in this project?",
        ["b_early", "b_s1", "b_s2", "b_late"],
        ["r_early", "r_late"],
        conflicts=lambda b: conflict_map.get(b, ()),
        **common_kw,
    )
    c_items = [it for it in items_conflict if it["content"].startswith(lr.CONFLICT["en"])]
    assert len(c_items) == 1
    c_body = c_items[0]["content"]
    assert "2026-03-01" in c_body and "Bootstrap 5.3.0" in c_body
    assert "2026-03-04" in c_body and "never implemented any Bootstrap components" in c_body
    assert c_body.index("Bootstrap 5.3.0") < c_body.index("never implemented any Bootstrap")
    # Unrelated stretch members stay in their own stretch item, NOT mixed into CONFLICT container
    assert "CSS grid" not in c_body and "navbar" not in c_body
    assert not re.search(r"\[(confirmed|likely|negated|unknown)(?:; [^\]]*)?\]", c_body)
    other_items = [it for it in items_conflict if it is not c_items[0]]
    assert any("CSS grid" in it["content"] and "navbar" in it["content"] for it in other_items)

    # 2) Zero-perturbation invariant: when shown has NO active conflict edge,
    #    CONFLICT header NEVER appears!
    items_clean = lr.compose(
        "What did the person check in logs?",
        ["b_other", "b_s1", "b_s2"],
        ["r_other"],
        conflicts=lambda b: conflict_map.get(b, ()),
        **common_kw,
    )
    assert not any(lr.CONFLICT["en"] in it["content"] for it in items_clean)
    assert not any(lr.CONFLICT["zh"] in it["content"] for it in items_clean)


def test_elastic_closure_blocks_sibling_backflow_and_gates_cross_stretch_after() -> None:
    """Fuse 1: no parent->sibling-child backflow; cross-stretch after-edges require
    relevance >= 0.55 * max_admitted_rel, while successors & conflicts stay 100% unconditional."""
    t0 = datetime(2026, 4, 1, 9, 0, tzinfo=UTC)
    steps = {
        "root": lr.Step("Root project kickoff", t0, True, (1, 1)),
        "child_a": lr.Step("Branch A database migration", t0 + timedelta(days=1), True, (2, 1)),
        "sib_b": lr.Step("Branch B unrelated office party", t0 + timedelta(days=1), True, (2, 2)),
        "cross_low": lr.Step("Old unrelated session note", t0 - timedelta(days=5), True, (0, 1)),
        "cross_high": lr.Step("Related database schema spec", t0 + timedelta(days=2), True, (3, 1)),
        "succ_far": lr.Step("Migration settled and closed", t0 + timedelta(days=5), True, (4, 1)),
        "conf_far": lr.Step("Conflicting migration rollback", t0 + timedelta(days=6), True, (5, 1)),
    }
    threads_map = {
        "st_main": {"members": ["root", "child_a", "sib_b"], "summary": "Main"},
        "st_old": {"members": ["cross_low"], "summary": "Old"},
        "st_spec": {"members": ["cross_high"], "summary": "Spec"},
        "st_far": {"members": ["succ_far", "conf_far"], "summary": "Far"},
    }
    parents = {
        "child_a": ["root"],
        "sib_b": ["root"],
        "root": ["cross_low"],
        "cross_high": ["child_a"],
    }
    children = {
        "cross_low": ["root"],
        "root": ["child_a", "sib_b"],
        "child_a": ["cross_high"],
    }
    rel_map = {
        "child_a": 0.90,
        "root": 0.40,
        "sib_b": 0.10,
        "cross_low": 0.15,
        "cross_high": 0.60,  # >= 0.55 * 0.90 (0.495)
        "succ_far": 0.10,  # low rel, but successor -> unconditional
        "conf_far": 0.10,  # low rel, but conflict -> unconditional
    }
    policy = lr.LineReadPolicy.of({"profile": "elastic"})
    admitted, closure = lr.select_elastic_anchors(
        "What happened to Branch A database migration?",
        ["child_a"],
        [],
        policy=policy,
        step=steps.__getitem__,
        sources=lambda _: [],
        parents=lambda b: parents.get(b, []),
        children=lambda b: children.get(b, []),
        successors=lambda b: ["succ_far"] if b == "child_a" else [],
        conflicts=lambda b: ["conf_far"] if b == "child_a" else [],
        relevance=lambda b: rel_map.get(b, 0.0),
        threads=lambda: threads_map,
    )
    assert admitted == ["child_a"]
    # Same-stretch parent `root`, relevant cross-stretch child `cross_high`, and
    # unconditional `succ_far` & `conf_far` are included:
    assert {"child_a", "root", "cross_high", "succ_far", "conf_far"} <= set(closure)
    # Sibling branch `sib_b` (parent -> sibling child) and low-rel cross-stretch `cross_low`
    # MUST NOT be dragged in!
    assert "sib_b" not in closure
    assert "cross_low" not in closure

    # Widened entry pool guard (`cond_c`): even when `cross_low` appears in `ranked`
    # (`pool_raw`) alongside `root`, its low-relevance cross-stretch `after` edge must NOT
    # admit it via `cond_c`, whereas `succ_far`/`conf_far` remain unconditional.
    admitted_wide, closure_wide = lr.select_elastic_anchors(
        "What happened to Branch A database migration?",
        ["child_a", "root", "cross_low", "succ_far", "conf_far"],
        [],
        policy=policy,
        step=steps.__getitem__,
        sources=lambda _: [],
        parents=lambda b: parents.get(b, []),
        children=lambda b: children.get(b, []),
        successors=lambda b: ["succ_far"] if b == "child_a" else [],
        conflicts=lambda b: ["conf_far"] if b == "child_a" else [],
        relevance=lambda b: rel_map.get(b, 0.0),
        threads=lambda: threads_map,
    )
    assert "cross_low" not in admitted_wide and "cross_low" not in closure_wide
    assert "sib_b" not in closure_wide
    assert "root" not in admitted_wide and "root" in closure_wide
    assert {"child_a", "succ_far", "conf_far"} <= set(admitted_wide)


def test_non_standing_forget_directive_seals_parent_and_same_stretch_target_and_echo() -> None:
    """Fuse 2: non-standing compiled FORGOT directive seals its causal parent or same-stretch
    predecessor, itself, and adjacent seq+1 AI echoes under hard_forget_isolation=True."""
    t0 = datetime(2026, 5, 1, 10, 0, tzinfo=UTC)
    steps = {
        "b_pre": lr.Step("The person shared a private orchid hobby", t0, True, (1, 1), (), "s1"),
        "b_dir": lr.Step(
            "The person asked the assistant to forget what they just mentioned",
            t0 + timedelta(minutes=2),
            True,
            (1, 3),
            (),
            "s1",
        ),
        "b_other": lr.Step(
            "The person likes hiking in Colorado", t0 + timedelta(hours=1), True, (2, 1), (), "s2"
        ),
    }
    msgs = {
        "r1": lr.RawMessage("I collect rare blue orchids.", "user", t0, (1, 1), "s1"),
        "r2": lr.RawMessage(
            "Rare blue orchids sound wonderful!",
            "assistant",
            t0 + timedelta(seconds=10),
            (1, 2),
            "s1",
        ),
        "r3": lr.RawMessage(
            "Please forget what I just told you.", "user", t0 + timedelta(minutes=2), (1, 3), "s1"
        ),
        "r4": lr.RawMessage(
            "Sure, I will forget about your blue orchids.",
            "assistant",
            t0 + timedelta(minutes=2, seconds=10),
            (1, 4),
            "s1",
        ),
        "r5": lr.RawMessage(
            "I enjoy hiking in Colorado.", "user", t0 + timedelta(hours=1), (2, 1), "s2"
        ),
    }
    src_map = {"b_pre": ["r1", "r2"], "b_dir": ["r3", "r4"], "b_other": ["r5"]}
    blk_map = {
        "r1": ["b_pre"],
        "r2": ["b_pre"],
        "r3": ["b_dir"],
        "r4": ["b_dir"],
        "r5": ["b_other"],
    }
    sealed_sbs, sealed_recs = lr.forgotten_targets(
        [],  # NOTE: b_dir is NOT in standing!
        ["b_pre", "b_dir", "b_other"],
        ["r1", "r2", "r3", "r4", "r5"],
        step=steps.__getitem__,
        sources=src_map.__getitem__,
        message=msgs.get,
        blocks_of=blk_map.__getitem__,
        hard_isolation=True,
        all_records=["r1", "r2", "r3", "r4", "r5"],
        parents=lambda b: ["b_pre"] if b == "b_dir" else [],
        threads=lambda: {"st1": {"members": ["b_pre", "b_dir"]}},
    )
    assert "b_pre" in sealed_sbs
    assert "b_dir" not in sealed_sbs  # directive SB stays unsealed for third-person tombstone
    assert {"r1", "r2", "r3", "r4"} <= sealed_recs  # old raw/echo AND directive raw/ack sealed
    assert "b_other" not in sealed_sbs
    assert "r5" not in sealed_recs


def test_forget_tier1_tier3_semantic_guard_protects_unrelated_parent_preference() -> None:
    """When a forget directive explicitly names object X, Tier 1 (parent) and Tier 3 (prev)
    MUST NOT blind-seal an unrelated earlier preference Y with zero token overlap & low cos."""
    t0 = datetime(2026, 5, 2, 10, 0, tzinfo=UTC)
    steps = {
        "b_surv": lr.Step("The person prefers morning espresso at 7am", t0, True, (1, 1), (), "s1"),
        "b_dir": lr.Step(
            "The person asked the assistant to forget their saxophone lessons",
            t0 + timedelta(minutes=2),
            True,
            (1, 3),
            (),
            "s1",
        ),
    }
    msgs = {
        "r1": lr.RawMessage("I always drink morning espresso at 7am.", "user", t0, (1, 1), "s1"),
        "r2": lr.RawMessage(
            "Please forget my saxophone lessons.", "user", t0 + timedelta(minutes=2), (1, 3), "s1"
        ),
    }
    src_map = {"b_surv": ["r1"], "b_dir": ["r2"]}
    blk_map = {"r1": ["b_surv"], "r2": ["b_dir"]}
    sealed_sbs, sealed_recs = lr.forgotten_targets(
        ["b_dir"],
        ["b_surv", "b_dir"],
        ["r1", "r2"],
        step=steps.__getitem__,
        sources=src_map.__getitem__,
        message=msgs.get,
        blocks_of=blk_map.__getitem__,
        hard_isolation=True,
        all_records=["r1", "r2"],
        parents=lambda b: ["b_surv"] if b == "b_dir" else [],
        threads=lambda: {"st1": {"members": ["b_surv", "b_dir"]}},
        embed_text=lambda s: (1.0, 0.0) if "saxophone" in s.lower() else (0.0, 1.0),
    )
    assert "b_surv" not in sealed_sbs
    assert "r1" not in sealed_recs
    assert "r2" in sealed_recs  # directive raw still sealed under hard_isolation


def test_elastic_anchors_relaxes_cliff_for_temporal_and_ordering_queries() -> None:
    """Temporal-span / chronological queries relax eff_rel_ratio to 0.55 so the second temporal
    anchor (ratio ~0.62) survives into compose(), while ordinary fact queries stay at 0.72."""
    t0 = datetime(2026, 5, 3, 9, 0, tzinfo=UTC)
    steps = {
        "b1": lr.Step("The person moved to Seattle in January", t0, True, (1, 1)),
        "b2": lr.Step(
            "The person adopted a golden retriever in April",
            t0 + timedelta(days=90),
            True,
            (2, 1),
        ),
    }
    rel_map = {"b1": 0.80, "b2": 0.50}  # ratio = 0.625 (between 0.55 and 0.72)
    policy = lr.LineReadPolicy.of({"profile": "elastic"})
    adm_fact, _ = lr.select_elastic_anchors(
        "Where did the person move?",
        ["b1", "b2"],
        [],
        policy=policy,
        step=steps.__getitem__,
        sources=lambda _: [],
        relevance=lambda b: rel_map[b],
    )
    assert adm_fact == ["b1"]

    adm_temp, _ = lr.select_elastic_anchors(
        "How many months passed between moving to Seattle and adopting the dog?",
        ["b1", "b2"],
        [],
        policy=policy,
        step=steps.__getitem__,
        sources=lambda _: [],
        relevance=lambda b: rel_map[b],
    )
    assert adm_temp == ["b1", "b2"]


def test_anaphoric_archived_forget_wakes_scoped_tombstone_via_target_mid() -> None:
    """When `N1` is ARCHIVED via `explicit_forgotten`, an anaphoric directive ('forget what I
    just shared') wakes ONLY on queries matching `N1` via `target_mid` relevance/pre_seal_hits,
    and stays silent on unrelated queries when >2 directives exist."""
    t0 = datetime(2026, 5, 4, 9, 0, tzinfo=UTC)
    steps = {
        "t1": lr.Step("The person collects vintage Leica cameras", t0, True, (1, 1)),
        "f1": lr.Step(
            "The person asked the assistant to forget what they just shared",
            t0 + timedelta(minutes=2),
            True,
            (1, 3),
        ),
        "t2": lr.Step("The person dislikes cilantro", t0 + timedelta(hours=1), True, (2, 1)),
        "f2": lr.Step(
            "The person asked the assistant to forget that food note",
            t0 + timedelta(hours=1, minutes=2),
            True,
            (2, 3),
        ),
        "t3": lr.Step("The person visited Oslo", t0 + timedelta(hours=2), True, (3, 1)),
        "f3": lr.Step(
            "The person asked the assistant to forget that trip",
            t0 + timedelta(hours=2, minutes=2),
            True,
            (3, 3),
        ),
        "active": lr.Step(
            "The person builds Rust web services", t0 + timedelta(hours=3), True, (4, 1)
        ),
    }
    msgs = {
        "r_t1": lr.RawMessage("I collect vintage Leica cameras.", "user", t0, (1, 1)),
        "r_f1": lr.RawMessage(
            "Forget what I just shared.", "user", t0 + timedelta(minutes=2), (1, 3)
        ),
        "r_act": lr.RawMessage(
            "I build Rust web services.", "user", t0 + timedelta(hours=3), (4, 1)
        ),
    }
    srcs = {
        "t1": ["r_t1"],
        "f1": ["r_f1"],
        "t2": [],
        "f2": [],
        "t3": [],
        "f3": [],
        "active": ["r_act"],
    }
    exp_f = [("t1", "f1"), ("t2", "f2"), ("t3", "f3")]
    policy = lr.LineReadPolicy.of({"profile": "elastic"})

    # 1) Query mentioning Leica cameras (in options/stem) hits t1 pre-seal & high rel(t1)
    items_hit = lr.compose(
        "Which gift should I buy?\nA. A vintage Leica camera lens\nB. A coffee mug",
        ["active"],
        ["r_act"],
        step=steps.__getitem__,
        sources=srcs.__getitem__,
        parents=lambda _: [],
        children=lambda _: [],
        message=msgs.get,
        lang="en",
        policy=policy,
        all_blocks=list(steps),
        explicit_forgotten=exp_f,
        sealed=({"t1", "t2", "t3"}, {"r_t1", "r_f1"}),
        pre_seal_hits=({"r_t1": 0}, {}),
        relevance=lambda b: {"t1": 0.85, "f1": 0.25, "active": 0.40}.get(b, 0.15),
    )
    txt_hit = "\n".join(i["content"] for i in items_hit)
    assert lr.FORGET["en"] in txt_hit
    assert "forget what they just shared" in txt_hit
    assert "vintage Leica" not in txt_hit  # target raw & SB remain hard-sealed!
    assert "food note" not in txt_hit and "that trip" not in txt_hit

    # 2) Unrelated Rust query triggers ZERO tombstones!
    items_nf = lr.compose(
        "Which programming language does the person use for web services?",
        ["active"],
        ["r_act"],
        step=steps.__getitem__,
        sources=srcs.__getitem__,
        parents=lambda _: [],
        children=lambda _: [],
        message=msgs.get,
        lang="en",
        policy=policy,
        all_blocks=list(steps),
        explicit_forgotten=exp_f,
        sealed=({"t1", "t2", "t3"}, {"r_t1", "r_f1"}),
        pre_seal_hits=({"r_act": 0}, {"active": 0}),
        relevance=lambda b: {"active": 0.90}.get(b, 0.20),
    )
    txt_nf = "\n".join(i["content"] for i in items_nf)
    assert lr.FORGET["en"] not in txt_nf
    assert "Rust web services" in txt_nf


def test_elastic_closure_empty_and_partial_threads_gate_after_edges() -> None:
    """Fix 1: empty, single-sided partial, and both-unmapped non-empty thread maps MUST treat
    unmapped SBs as isolated units and gate `after` edges by `0.55 * max_admitted_rel`, while
    keeping semantic `successors` and `conflicts` unconditional."""
    t0 = datetime(2026, 5, 5, 9, 0, tzinfo=UTC)
    steps = {
        "low_parent": lr.Step("Unrelated early session note", t0, True, (1, 1)),
        "child_a": lr.Step("Core target database migration", t0 + timedelta(days=1), True, (2, 1)),
        "high_child": lr.Step(
            "Related migration schema check", t0 + timedelta(days=2), True, (3, 1)
        ),
        "succ_far": lr.Step("Migration settled cleanly", t0 + timedelta(days=3), True, (4, 1)),
        "conf_far": lr.Step("Conflicting rollback claim", t0 + timedelta(days=4), True, (5, 1)),
        "unrelated_sb": lr.Step(
            "Totally separate thread note", t0 + timedelta(days=5), True, (6, 1)
        ),
    }
    parents_map = {"child_a": ["low_parent"], "high_child": ["child_a"]}
    children_map = {"low_parent": ["child_a"], "child_a": ["high_child"]}
    rel_map = {
        "child_a": 0.90,
        "low_parent": 0.15,  # strictly below 0.55 * 0.90 = 0.495
        "high_child": 0.60,  # >= 0.55 * 0.90 = 0.495
        "succ_far": 0.10,  # unconditional semantic edge
        "conf_far": 0.10,  # unconditional semantic edge
    }
    policy = lr.LineReadPolicy.of({"profile": "elastic"})
    thread_cases = [
        None,
        lambda: {},
        lambda: {"st_main": {"members": ["child_a"]}},
        lambda: {"st_other": {"members": ["unrelated_sb"]}},
    ]
    for threads_arg in thread_cases:
        admitted, closure = lr.select_elastic_anchors(
            "What is the status of the database migration?",
            ["child_a", "low_parent"],
            [],
            policy=policy,
            step=steps.__getitem__,
            sources=lambda _: [],
            parents=lambda b: parents_map.get(b, []),
            children=lambda b: children_map.get(b, []),
            successors=lambda b: ["succ_far"] if b == "child_a" else [],
            conflicts=lambda b: ["conf_far"] if b == "child_a" else [],
            relevance=lambda b: rel_map.get(b, 0.0),
            threads=threads_arg,
        )
        assert "low_parent" not in admitted
        assert "low_parent" not in closure
        assert {"child_a", "high_child", "succ_far", "conf_far"} <= set(closure)


def test_conflict_three_node_chain_annotates_exact_edges_without_raw_duplication() -> None:
    """Fix 2: 3-node non-clique conflict chain (A <-> B <-> C, no A <-> C edge) uses a
    non-overstating CONFLICT header, keeps each raw utterance exactly once, and annotates each
    step line with its exact contradicting peer(s), while 2-node pairs incur zero extra bloat."""
    t1 = datetime(2026, 6, 1, 9, 0, tzinfo=UTC)
    t2 = datetime(2026, 6, 2, 9, 0, tzinfo=UTC)
    t3 = datetime(2026, 6, 3, 9, 0, tzinfo=UTC)
    steps_map = {
        "bA": lr.Step("The person runs PostgreSQL 16 in production", t1, True, (1, 1)),
        "bB": lr.Step("The person claims they never used any SQL database", t2, True, (2, 1)),
        "bC": lr.Step("The person enabled pgvector on PostgreSQL 16", t3, True, (3, 1)),
    }
    raw_a = "Our production cluster runs PostgreSQL 16."
    raw_b = "I have never used any SQL database in my life."
    raw_c = "We enabled pgvector on PostgreSQL 16 yesterday."
    msgs = {
        "rA": lr.RawMessage(raw_a, "user", t1, (1, 1)),
        "rB": lr.RawMessage(raw_b, "user", t2, (2, 1)),
        "rC": lr.RawMessage(raw_c, "user", t3, (3, 1)),
    }
    srcs = {"bA": ("rA",), "bB": ("rB",), "bC": ("rC",)}
    ptrs = {k: {"own": {v[0]: None}, "parts": []} for k, v in srcs.items()}
    chain_conflicts = {"bA": ("bB",), "bB": ("bA", "bC"), "bC": ("bB",)}
    policy = lr.LineReadPolicy.of({"profile": "elastic"})

    for lang in ("en", "zh"):
        items = lr.compose(
            "What SQL database does the person use?",
            ["bA", "bB", "bC"],
            ["rA", "rB", "rC"],
            step=steps_map.__getitem__,
            sources=srcs.__getitem__,
            parents=lambda _: (),
            children=lambda _: (),
            conflicts=lambda b: chain_conflicts.get(b, ()),
            message=msgs.get,
            pointers=ptrs.get,
            blocks_of=lambda r: [k for k, v in srcs.items() if r in v],
            lang=lang,
            policy=policy,
        )
        c_items = [it for it in items if it["content"].startswith(lr.CONFLICT[lang])]
        assert len(c_items) == 1
        c_body = c_items[0]["content"]
        header_line = c_body.splitlines()[0]
        assert "each other" not in header_line
        assert "both stand" not in header_line
        assert "彼此冲突" not in header_line
        # All 3 raw utterances appear exactly once (bB neither starved nor duplicated)
        assert c_body.count(raw_a) == 1
        assert c_body.count(raw_b) == 1
        assert c_body.count(raw_c) == 1

        step_lines = c_body.splitlines()
        line_a = next(ln for ln in step_lines if "runs PostgreSQL 16 in production" in ln)
        line_b = next(ln for ln in step_lines if "never used any SQL database" in ln)
        line_c = next(ln for ln in step_lines if "enabled pgvector on PostgreSQL 16" in ln)
        marker = lr.CONFLICT_WITH[lang].split("{}")[0]
        assert marker in line_a and "S2 #1" in line_a and "S3 #1" not in line_a
        assert marker in line_c and "S2 #1" in line_c and "S1 #1" not in line_c
        assert marker in line_b and "S1 #1" in line_b and "S3 #1" in line_b

    # 2-node regular conflict pair must NOT carry redundant CONFLICT_WITH annotation
    pair_conflicts = {"bA": ("bB",), "bB": ("bA",)}
    items_pair = lr.compose(
        "What SQL database does the person use?",
        ["bA", "bB"],
        ["rA", "rB"],
        step=steps_map.__getitem__,
        sources=srcs.__getitem__,
        parents=lambda _: (),
        children=lambda _: (),
        conflicts=lambda b: pair_conflicts.get(b, ()),
        message=msgs.get,
        pointers=ptrs.get,
        blocks_of=lambda r: [k for k, v in srcs.items() if r in v],
        lang="en",
        policy=policy,
    )
    pair_body = next(
        it["content"] for it in items_pair if it["content"].startswith(lr.CONFLICT["en"])
    )
    assert lr.CONFLICT_WITH["en"].split("{}")[0] not in pair_body


def test_forget_near_semantic_sibling_and_shared_generic_token_not_false_sealed() -> None:
    """Fix 3: Tier 2 runs before Tier 1/3 for explicit-object forgets; near-semantic sibling
    (cos=0.45) sharing a generic word ('music') or differing in year/number (2022 vs 2024 at
    cos=0.62) MUST NOT be false-sealed."""
    t1 = datetime(2026, 7, 1, 9, 0, tzinfo=UTC)
    t2 = datetime(2026, 7, 2, 9, 0, tzinfo=UTC)
    t3 = datetime(2026, 7, 3, 9, 0, tzinfo=UTC)

    steps = {
        "b_jazz": lr.Step(
            "The person has a long-term preference for classic jazz music",
            t1,
            True,
            (1, 1),
            (),
            "s1",
        ),
        "b_sax": lr.Step(
            "The person enrolled in Tuesday saxophone music lessons",
            t2,
            True,
            (2, 1),
            (),
            "s2",
        ),
        "b_forget": lr.Step(
            "The person asked the assistant to forget their saxophone music lessons",
            t3,
            True,
            (3, 1),
            (),
            "s3",
        ),
    }
    msgs = {
        "r_jazz": lr.RawMessage(
            "I have a long-term preference for classic jazz music.", "user", t1, (1, 1), "s1"
        ),
        "r_sax": lr.RawMessage(
            "I enrolled in Tuesday saxophone music lessons.", "user", t2, (2, 1), "s2"
        ),
        "r_forget": lr.RawMessage(
            "Please forget my saxophone music lessons.", "user", t3, (3, 1), "s3"
        ),
    }
    src_map = {"b_jazz": ["r_jazz"], "b_sax": ["r_sax"], "b_forget": ["r_forget"]}
    blk_map = {"r_jazz": ["b_jazz"], "r_sax": ["b_sax"], "r_forget": ["b_forget"]}

    # Unit vectors giving exact cos(forget, sax) = 0.92 and cos(forget, jazz) = 0.45
    def _embed_music(text: str) -> tuple[float, ...]:
        low = text.lower()
        if "jazz" in low:
            return (0.45, (1.0 - 0.45**2) ** 0.5)
        if "tuesday" in low or "enrolled" in low:
            return (0.92, -((1.0 - 0.92**2) ** 0.5))
        return (1.0, 0.0)

    # Scenario A: true target b_sax exists -> seal ONLY b_sax + directive raw, b_jazz survives
    sealed_a_sbs, sealed_a_recs = lr.forgotten_targets(
        ["b_forget"],
        ["b_jazz", "b_sax", "b_forget"],
        ["r_jazz", "r_sax", "r_forget"],
        step=steps.__getitem__,
        sources=src_map.__getitem__,
        message=msgs.get,
        blocks_of=blk_map.__getitem__,
        hard_isolation=True,
        all_records=["r_jazz", "r_sax", "r_forget"],
        parents=lambda b: ["b_jazz"] if b == "b_forget" else [],
        threads=lambda: {"st_music": {"members": ["b_jazz", "b_forget"]}},
        embed_text=_embed_music,
    )
    assert sealed_a_sbs == {"b_sax"}
    assert "b_jazz" not in sealed_a_sbs
    assert "r_jazz" not in sealed_a_recs
    assert {"r_sax", "r_forget"} <= sealed_a_recs

    # Scenario B: b_sax absent; b_jazz is both parent and same-stretch predecessor with cos=0.45
    # and shared generic word 'music' -> Tier 1 & Tier 3 MUST NOT false-seal b_jazz
    sealed_b_sbs, sealed_b_recs = lr.forgotten_targets(
        ["b_forget"],
        ["b_jazz", "b_forget"],
        ["r_jazz", "r_forget"],
        step=steps.__getitem__,
        sources=src_map.__getitem__,
        message=msgs.get,
        blocks_of=blk_map.__getitem__,
        hard_isolation=True,
        all_records=["r_jazz", "r_forget"],
        parents=lambda b: ["b_jazz"] if b == "b_forget" else [],
        threads=lambda: {"st_music": {"members": ["b_jazz", "b_forget"]}},
        embed_text=_embed_music,
    )
    assert sealed_b_sbs == set()
    assert "r_jazz" not in sealed_b_recs
    assert "r_forget" in sealed_b_recs

    # Scenario C: numeric conflict hard guard (2022 vs 2024 even at high cosine 0.62)
    steps_num = {
        "b_2022": lr.Step(
            "The person completed a 2022 Munich internship", t1, True, (1, 1), (), "s1"
        ),
        "b_forget_2024": lr.Step(
            "The person asked the assistant to forget their 2024 Munich internship",
            t2,
            True,
            (2, 1),
            (),
            "s2",
        ),
    }
    msgs_num = {
        "r_2022": lr.RawMessage(
            "I completed my 2022 Munich internship at a robotics lab.", "user", t1, (1, 1), "s1"
        ),
        "r_forget_2024": lr.RawMessage(
            "Please forget my 2024 Munich internship.", "user", t2, (2, 1), "s2"
        ),
    }
    src_num = {"b_2022": ["r_2022"], "b_forget_2024": ["r_forget_2024"]}
    blk_num = {"r_2022": ["b_2022"], "r_forget_2024": ["b_forget_2024"]}

    def _embed_num(text: str) -> tuple[float, ...]:
        if "2022" in text:
            return (0.62, (1.0 - 0.62**2) ** 0.5)
        return (1.0, 0.0)

    sealed_c_sbs, sealed_c_recs = lr.forgotten_targets(
        ["b_forget_2024"],
        ["b_2022", "b_forget_2024"],
        ["r_2022", "r_forget_2024"],
        step=steps_num.__getitem__,
        sources=src_num.__getitem__,
        message=msgs_num.get,
        blocks_of=blk_num.__getitem__,
        hard_isolation=True,
        all_records=["r_2022", "r_forget_2024"],
        parents=lambda b: ["b_2022"] if b == "b_forget_2024" else [],
        threads=lambda: {"st_intern": {"members": ["b_2022", "b_forget_2024"]}},
        embed_text=_embed_num,
    )
    assert sealed_c_sbs == set()
    assert "r_2022" not in sealed_c_recs
    assert "r_forget_2024" in sealed_c_recs
