"""Unit tests for dual-subspace SB positioning (V_matter + sparse V_logic + epistemic frame)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mr_mem.memory.embedding import EmbeddingIdentity
from mr_mem.memory.retrieval import MemoryRetrievalQuery
from mr_mem_aml import moves as mv
from mr_mem_aml.compiler import (
    SemanticCompiler,
    blocks_from_json,
    blocks_to_json,
)
from mr_mem_aml.config import RuntimeConfig
from mr_mem_aml.pathb import cross_domain_logic_pairs
from mr_mem_aml.runtime import MemoryRuntime
from mr_mem_aml.source_store import user_scope


class _SubspaceTestEmbedding:
    """Deterministic orthogonal subspace embedding for testing matter vs. logic separation."""

    identity = EmbeddingIdentity("test", "subspace-4d", 4, "r1")

    def embed(self, text: str) -> tuple[float, ...]:
        t = text.lower()
        # Axis 0: housing domain; Axis 1: AI/API gateway domain; Axis 2: food/daily; Axis 3: logic
        v0 = 1.0 if ("看车" in t or "二手车" in t or "车商" in t or "车主" in t) else 0.0
        v1 = 1.0 if ("网关" in t or "api" in t or "套壳" in t or "算力" in t) else 0.0
        v2 = 1.0 if ("拉面" in t or "午饭" in t or "咖喱" in t) else 0.0
        v3 = (
            1.0
            if ("垄断" in t or "双向抽成" in t or "渠道信息差" in t or "真实履约" in t)
            else 0.0
        )
        if v0 == v1 == v2 == v3 == 0.0:
            return (0.1, 0.1, 0.1, 0.1)
        return (v0, v1, v2, v3)


class _FakeCompilerBackend:
    def __init__(self, outputs: list[str]) -> None:
        self._outputs = list(outputs)

    def complete(self, prompt: str) -> str:
        assert self._outputs, "unexpected extra compiler call"
        return self._outputs.pop(0)


def test_parse_step1_chat_preserves_dual_coordinates_and_null_logic_sparsity() -> None:
    raw = [
        {
            "turns": "M1-M2",
            "text": "人质疑看车收费和车商垄断信息双向收费，但愿为实际服务付费，小林回应。",
            "matter": "反对看车收费及二手车商垄断车源信息双向收费，认可为实际服务付费",
            "logic": "反对凭借渠道信息差垄断进行无增值双向抽成，认可为真实履约服务付费",
            "holder": "self",
            "stance": "critique",
            "when": "before",
            "status": "confirmed",
            "standing": False,
        },
        {
            "turns": "M3-M4",
            "text": "人说中午吃了番茄炒蛋配拉面，小林回复。",
            "matter": "中午吃了番茄炒蛋配拉面",
            "logic": None,
            "holder": "self",
            "stance": "fact",
            "when": "before",
            "status": "confirmed",
            "standing": False,
            "break": True,
        },
        {
            "turns": "M5",
            "text": "人复述门卫说看车就该交车商服务费。",
            "matter": "车行门卫规训看车人应当向车商付费",
            "logic": "null",
            "holder": "other",
            "stance": "claim",
            "when": "before",
            "status": "confirmed",
            "standing": False,
        },
    ]
    roles = ["user", "peer", "user", "peer", "user"]
    sbs = mv.parse_step1_chat(raw, roles, [1] * 5, interleaved=True)
    assert len(sbs) == 3
    assert sbs[0]["matter"].startswith("反对看车收费")
    assert sbs[0]["logic"].startswith("反对凭借渠道信息差")
    assert sbs[0]["holder"] == "self"
    assert sbs[0]["stance"] == "critique"
    # Sparse rule: null / "null" logic normalizes to ""
    assert sbs[1]["logic"] == ""
    assert sbs[2]["logic"] == ""
    assert sbs[2]["holder"] == "other"


def test_qdrant_dual_subspace_and_cross_domain_logic_discovery(tmp_path: Path) -> None:
    pytest.importorskip("qdrant_client")

    step1_out = (
        "ANALYSIS\n"
        "人与助手对话。\n"
        "M1：新：质疑车商垄断双向收费\n"
        "M3：新（断）：午饭拉面记录\n"
        "M5：新（断）：批评套壳API网关加价\n"
        "JSON:\n"
        + json.dumps(
            [
                {
                    "turns": "M1-M2",
                    "text": "人质疑二手车商靠垄断车源收双向费，愿为真服务付费，助手回应。",
                    "matter": "质疑二手车商靠车源独家信息收看车与成交双向费，愿为找车服务付费",
                    "logic": "反对凭借渠道信息差垄断进行双向抽成，认可按真实履约价值付费",
                    "holder": "self",
                    "stance": "critique",
                    "when": "before",
                    "status": "confirmed",
                    "standing": False,
                },
                {
                    "turns": "M3-M4",
                    "text": "人说今天午饭吃了拉面，助手回应。",
                    "matter": "午饭吃了拉面",
                    "logic": None,
                    "holder": "self",
                    "stance": "fact",
                    "when": "before",
                    "status": "confirmed",
                    "standing": False,
                    "break": True,
                },
                {
                    "turns": "M5-M6",
                    "text": (
                        "人批评套壳 API 网关不提供算力调度却抽成，愿为真实网关容灾付费，助手同意。"
                    ),
                    "matter": "批评套壳 API 网关无算力增值却加价抽成，愿为网关高可用调度付费",
                    "logic": "反对凭借渠道信息差垄断进行双向抽成，认可按真实履约价值付费",
                    "holder": "self",
                    "stance": "critique",
                    "when": "before",
                    "status": "confirmed",
                    "standing": False,
                    "break": True,
                },
            ],
            ensure_ascii=False,
        )
        + "\nSTOP: M6"
    )
    stretch_out = json.dumps(
        {
            "stretches": [
                {
                    "sbs": "s1",
                    "from": None,
                    "closed": True,
                    "summary": "前因无，人质疑车商垄断收费。",
                },
                {
                    "sbs": "s2",
                    "from": None,
                    "closed": True,
                    "summary": "前因无，人记录午饭。",
                },
                {
                    "sbs": "s3",
                    "from": None,
                    "closed": True,
                    "summary": "前因无，人批评套壳API网关。",
                },
            ],
            "settles": {},
        },
        ensure_ascii=False,
    )

    backend = _FakeCompilerBackend([step1_out, stretch_out])
    compiler = SemanticCompiler(backend, scene="chat", blocks=True)
    cfg_path = tmp_path / "runtime.json"
    cfg_path.write_text(
        json.dumps(
            {
                "data_dir": str(tmp_path / "rt"),
                "compiler": {"type": "command", "argv": ["echo"]},
                "scene": "chat",
                "raw_base": True,
            }
        ),
        encoding="utf-8",
    )
    cfg = RuntimeConfig.load(cfg_path)
    rt = MemoryRuntime(cfg, compiler=compiler)
    # Attach our deterministic subspace embedding + Qdrant index
    from mr_mem.memory.providers.qdrant import open_qdrant_index

    emb = _SubspaceTestEmbedding()
    rt.embedding = emb
    rt.index = open_qdrant_index(
        index_root=tmp_path / "rt" / "index",
        canonical_path=rt.canonical_path,
        namespace="aml",
        embedding=emb,
        create=True,
    )
    rt.core.canonical.projection_queue().register_projection_target(rt.index.target)
    try:
        rt.add(
            {
                "request_id": "r1",
                "user_id": "u1",
                "session_id": "s1",
                "messages": [
                    {
                        "role": "user",
                        "content": "看车还要收费，车商垄断信息两头吃，真服务我愿给钱",
                        "timestamp": 1700000000000,
                    },
                    {
                        "role": "assistant",
                        "content": "确实信息不对称。",
                        "timestamp": 1700000001000,
                    },
                    {"role": "user", "content": "中午去吃了一碗拉面。", "timestamp": 1700000100000},
                    {"role": "assistant", "content": "挺好。", "timestamp": 1700000101000},
                    {
                        "role": "user",
                        "content": "那些套壳API网关没算力调度还抽水，真做容灾我愿付费",
                        "timestamp": 1700000200000,
                    },
                    {"role": "assistant", "content": "同意。", "timestamp": 1700000201000},
                ],
            }
        )
        rt.flush("u1")

        scope = user_scope("u1")
        matter_vecs = rt.index.vectors_for_scope(scope)
        logic_vecs = rt.index.logic_vectors_for_scope(scope)
        # All 3 SBs have V_matter; only the 2 principle-bearing SBs have V_logic (ramen excluded)
        assert len(matter_vecs) == 3
        assert len(logic_vecs) == 2

        # Check round-trip JSON helpers too
        all_mems = rt.core.canonical.load_all()
        attrs_by_id = {m.memory_id: dict(m.attributes) for m in all_mems}
        assert sum(1 for a in attrs_by_id.values() if "logic" in a) == 2

        # Cross-domain discovery finds (housing SB, API gateway SB) with logic_sim=1.0, matter=0.0
        bridges = cross_domain_logic_pairs(
            matter_vecs, logic_vecs, min_logic_sim=0.8, max_matter_sim=0.3
        )
        assert len(bridges) == 1
        b = bridges[0]
        assert b.logic_sim > 0.99
        assert b.matter_sim == pytest.approx(0.0, abs=1e-5)

        # Direct logic-subspace query finds both cross-domain SBs without hitting the ramen SB
        hits = rt.index.search_logic(
            MemoryRetrievalQuery(scope=scope, text="渠道信息差垄断双向抽成与真实履约付费", limit=5)
        )
        assert len(hits) == 2
        assert {h.memory_id for h in hits} == set(logic_vecs.keys())
    finally:
        rt.close()


def test_blocks_json_roundtrip_with_dual_fields() -> None:
    from mr_mem_aml.compiler import CompiledBlock

    blk = CompiledBlock(
        content="人质疑车商收费 [confirmed; before]",
        source_record_ids=("r1",),
        matter="质疑二手车商双向收费",
        logic="反对渠道垄断无增值抽成",
        holder="self",
        stance="critique",
    )
    restored = blocks_from_json(blocks_to_json((blk,)))[0]
    assert restored.matter == "质疑二手车商双向收费"
    assert restored.logic == "反对渠道垄断无增值抽成"
    assert restored.holder == "self"
    assert restored.stance == "critique"


def test_parse_step1_work_scene_dual_fields_and_sparsity() -> None:
    data = {
        "moves": [
            {
                "msg": "M2",
                "about": ["M1"],
                "situation": "Agent 汇报网关加了一层代理转发导致延迟翻倍",
                "move": "人决定砍掉无增值代理层，直连上游节点",
                "happened": True,
                "stance": "critique",
                "matter": "砍掉导致延迟翻倍的无增值代理转发层，改为直连上游",
                "logic": "反对无实质增值的中间转发层增加系统损耗",
            },
            {
                "msg": "M4",
                "about": ["M3"],
                "situation": "Agent 询问导出文件名格式",
                "move": "人定下按日期命名 CSV",
                "happened": True,
                "stance": "claim",
                "matter": "导出 CSV 文件按日期命名",
                "logic": None,
            },
        ]
    }
    sbs = mv.parse_step1(data, ["assistant", "user", "assistant", "user"])
    assert len(sbs) == 2
    assert sbs[0]["holder"] == "self"
    assert sbs[0]["stance"] == "critique"
    assert "直连上游" in sbs[0]["matter"]
    assert "中间转发层" in sbs[0]["logic"]
    assert sbs[1]["holder"] == "self"
    assert sbs[1]["logic"] == ""


def test_cross_domain_pairs_skip_same_stretch_and_discover_endpoint_plus_logic_k(
    tmp_path: Path,
) -> None:
    pytest.importorskip("qdrant_client")
    from mr_mem.memory.providers.qdrant import open_qdrant_index
    from mr_mem_aml.server import RuntimeHost

    # Unit check on `unit_of` intra-stretch filtering first
    m_vecs = {
        "a1": [1.0, 0.0, 0.0, 0.0],
        "a2": [0.9, 0.1, 0.0, 0.0],
        "b1": [0.0, 1.0, 0.0, 0.0],
    }
    l_vecs = {
        "a1": [0.0, 0.0, 0.0, 1.0],
        "a2": [0.0, 0.0, 0.0, 1.0],
        "b1": [0.0, 0.0, 0.0, 1.0],
    }
    units = {"a1": "stretch-A", "a2": "stretch-A", "b1": "stretch-B"}
    pairs = cross_domain_logic_pairs(
        m_vecs, l_vecs, unit_of=units, min_logic_sim=0.8, max_matter_sim=0.95
    )
    # (a1, a2) is inside stretch-A and must be excluded; only cross-stretch pairs remain
    assert {(p.left_id, p.right_id) for p in pairs} == {("a1", "b1"), ("a2", "b1")}

    # End-to-end check on `discover_logic`, `RuntimeHost.discover`, and `line_read.logic_k`
    step1_out = (
        "ANALYSIS\n"
        "人与助手对话。\n"
        "M1：新：质疑车商垄断双向收费\n"
        "M3：新（断）：午饭拉面记录\n"
        "JSON:\n"
        + json.dumps(
            [
                {
                    "turns": "M1-M2",
                    "text": "人质疑二手车商靠垄断车源收双向费，愿为真服务付费，助手回应。",
                    "matter": "质疑二手车商靠车源独家信息收看车与成交双向费，愿为找车服务付费",
                    "logic": "反对凭借渠道信息差垄断进行双向抽成，认可按真实履约价值付费",
                    "holder": "self",
                    "stance": "critique",
                    "when": "before",
                    "status": "confirmed",
                    "standing": False,
                },
                {
                    "turns": "M3-M4",
                    "text": "人说今天午饭吃了拉面，助手回应。",
                    "matter": "午饭吃了拉面",
                    "logic": None,
                    "holder": "self",
                    "stance": "fact",
                    "when": "before",
                    "status": "confirmed",
                    "standing": False,
                    "break": True,
                },
            ],
            ensure_ascii=False,
        )
        + "\nSTOP: M4"
    )
    step1_out_s2 = (
        "ANALYSIS\n"
        "人与助手对话。\n"
        "M1：新：批评套壳API网关加价\n"
        "JSON:\n"
        + json.dumps(
            [
                {
                    "turns": "M1-M2",
                    "text": (
                        "人批评套壳 API 网关不提供算力调度却抽成，愿为真实网关容灾付费，助手同意。"
                    ),
                    "matter": "批评套壳 API 网关无算力增值却加价抽成，愿为网关高可用调度付费",
                    "logic": "反对凭借渠道信息差垄断进行双向抽成，认可按真实履约价值付费",
                    "holder": "self",
                    "stance": "critique",
                    "when": "before",
                    "status": "confirmed",
                    "standing": False,
                }
            ],
            ensure_ascii=False,
        )
        + "\nSTOP: M2"
    )

    cfg_path = tmp_path / "runtime_discover.json"
    cfg_path.write_text(
        json.dumps(
            {
                "data_dir": str(tmp_path / "rt2"),
                "compiler": {"type": "command", "argv": ["echo"]},
                "scene": "chat",
                "raw_base": True,
                "raw_pieces": True,
                "line_read": {
                    "by_stretch": True,
                    "raw_under_sb": True,
                    "told_finds": False,
                    "raw_k": 5,
                    "sb_k": 5,
                    "sbs": 2,
                    "logic_k": 5,
                },
            }
        ),
        encoding="utf-8",
    )

    def _build_rt() -> MemoryRuntime:
        backend = _FakeCompilerBackend([step1_out, step1_out_s2])
        compiler = SemanticCompiler(backend, scene="chat", blocks=True)
        r = MemoryRuntime(RuntimeConfig.load(cfg_path), compiler=compiler)
        emb = _SubspaceTestEmbedding()
        r.embedding = emb
        r.index = open_qdrant_index(
            index_root=tmp_path / "rt2" / "index",
            canonical_path=r.canonical_path,
            namespace="aml",
            embedding=emb,
            create=True,
        )
        r.core.canonical.projection_queue().register_projection_target(r.index.target)
        return r

    host = RuntimeHost(_build_rt)
    try:
        host.add(
            {
                "request_id": "req-s1",
                "user_id": "u1",
                "session_id": "sess-housing",
                "messages": [
                    {
                        "role": "user",
                        "content": "看车还要收费，二手车商靠车源独家两头吃",
                        "timestamp": 1700000000000,
                    },
                    {"role": "assistant", "content": "确实。", "timestamp": 1700000001000},
                    {"role": "user", "content": "中午去吃了一碗拉面。", "timestamp": 1700000100000},
                    {"role": "assistant", "content": "好吃吗？", "timestamp": 1700000101000},
                ],
            }
        )
        host.flush("u1")

        # Cross-domain search BEFORE sess-gateway even exists: query phrased in API/channel terms
        # lifts the housing SB via `logic_k=5` even though raw/V_matter has zero API words!
        res_search = host.search(
            {"user_id": "u1", "query": "渠道信息差垄断双向抽成与真实履约付费", "top_k": 10},
            mode="path_a",
        )
        joined_readout = "\n".join(x["content"] for x in res_search["data"])
        assert "二手车商" in joined_readout

        # Now add sess-gateway and test `/discover` in both bridges and query modes
        host.add(
            {
                "request_id": "req-s2",
                "user_id": "u1",
                "session_id": "sess-gateway",
                "messages": [
                    {
                        "role": "user",
                        "content": "套壳API网关无算力调度还加价抽水",
                        "timestamp": 1700000200000,
                    },
                    {"role": "assistant", "content": "同意。", "timestamp": 1700000201000},
                ],
            }
        )
        host.flush("u1")

        bridges_resp = host.discover(
            {"user_id": "u1", "min_logic_sim": 0.8, "max_matter_sim": 0.3, "top_k": 5}
        )
        assert bridges_resp["mode"] == "bridges"
        assert len(bridges_resp["data"]) == 1
        bridge = bridges_resp["data"][0]
        assert bridge["logic_sim"] > 0.99
        assert bridge["matter_sim"] == pytest.approx(0.0, abs=1e-4)
        assert {bridge["left"]["session_id"], bridge["right"]["session_id"]} == {
            "sess-housing",
            "sess-gateway",
        }

        query_resp = host.discover(
            {
                "user_id": "u1",
                "query": "渠道信息差垄断双向抽成",
                "min_logic_sim": 0.8,
                "max_matter_sim": 0.5,
                "top_k": 5,
            }
        )
        assert query_resp["mode"] == "query"
        assert len(query_resp["data"]) == 2
        inspected = host.call(host.runtime.tree_report)
        assert inspected[0]["logic_blocks"] == 2
    finally:
        host.close()
