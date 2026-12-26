"""Tests for MR-Mem ProjectTree <-> Stretch/StretchLink fusion and /v1/memory/export_timeline."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mr_mem_aml.config import RuntimeConfig
from mr_mem_aml.server import build_truespan_v41_server
from mr_mem_aml.truespan.contract import CompiledSB
from mr_mem_aml.truespan.engine import TrueSpanStore
from mr_mem_aml.truespan.project_tree import ProjectTreeConfig, build_emergent_project_trees
from mr_mem_aml.truespan.security import AuditLedger
from mr_mem_aml.truespan.segmenter import Span
from mr_mem_aml.truespan.service import TrueSpanV41Service
from mr_mem_aml.truespan.stretch import SQLiteStretchStore, Stretch, StretchLink


def _make_encoder(dim: int = 48):
    axes = [
        ("alpha_bridge", ("workdesk", "合流", "桥接", "memory_links", "槽位", "叠版", "任务合单")),
        ("beta_coldchain", ("冷链", "冷库", "温控", "冷媒", "霜冻", "物流", "冷链仓")),
        ("gamma_finance", ("财报", "券商", "分红", "股息", "估值", "资产负债", "净利率")),
        ("delta_marine", ("海港", "潮汐", "浮标", "声呐", "航道", "码头", "风浪")),
        ("eps_medical", ("体检", "血脂", "血糖", "诊所", "复查", "心电图", "用药")),
        ("zeta_audio", ("音频", "降噪", "麦克风", "混音", "采样率", "均衡器", "声卡")),
    ]

    def _enc(texts: Sequence[str]) -> np.ndarray:
        mat = np.zeros((len(texts), dim), dtype=np.float32)
        for row, txt in enumerate(texts):
            low = (txt or "").lower()
            hit = False
            for idx, (_, kws) in enumerate(axes):
                cnt = sum(1 for kw in kws if kw in low)
                if cnt > 0:
                    mat[row, idx * 2] += 1.0 + 0.15 * cnt
                    mat[row, idx * 2 + 1] += 0.35
                    hit = True
            h = sum(ord(c) * ((i % 13) + 1) for i, c in enumerate(low))
            mat[row, -3] = ((h % 29) - 14) / 250.0
            mat[row, -2] = (((h // 7) % 23) - 11) / 250.0
            if not hit:
                mat[row, -1] = 1.0
            n = float(np.linalg.norm(mat[row]))
            if n > 1e-8:
                mat[row] /= n
        return mat

    return _enc


def _ingest_sb(
    store: TrueSpanStore,
    *,
    session_id: str,
    msg_idx: int,
    timestamp: str,
    text: str,
    raw_text: str | None = None,
    after: list[str] | None = None,
    updates: list[str] | None = None,
) -> str:
    sid = f"M{msg_idx}.1"
    sp = Span(
        span_id=sid,
        msg_id=f"M{msg_idx}",
        msg_idx=msg_idx,
        part_idx=1,
        session_id=session_id,
        role="user",
        speaker="WorkBot",
        timestamp=timestamp,
        kind="prose",
        full_text=raw_text or text,
    )
    cb = CompiledSB(
        id=f"B{msg_idx}",
        session_id=session_id,
        spans=[sid],
        text=text,
        after=list(after or []),
        updates=list(updates or []),
    )
    return store.ingest_window([sp], [cb])[0]


def _http_post(
    port: int, path: str, body: dict[str, Any], token: str
) -> tuple[int, dict[str, Any]]:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=8) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        return exc.code, json.loads(raw) if raw else {"error": exc.code}


def test_cross_session_bridge_fuses_project_tree_while_analogy_never_merges_projects() -> None:
    """CROSS_SESSION_BRIDGE bridges drifted sessions; SURFACE2_ANALOGY stays cross-tree."""
    store = TrueSpanStore()
    enc = _make_encoder()
    idx = 1

    # Alpha session 1 (uses "workdesk / 槽位 / 叠版")
    a1 = _ingest_sb(
        store,
        session_id="sess-alpha-1",
        msg_idx=idx,
        timestamp="2026-12-01T10:00:00Z",
        text="workdesk 槽位 叠版 设计初稿，排查重复草稿单问题。",
    )
    idx += 1
    a2 = _ingest_sb(
        store,
        session_id="sess-alpha-1",
        msg_idx=idx,
        timestamp="2026-12-01T10:20:00Z",
        text="workdesk 槽位 叠版 落地自动升版并淘汰旧审单。",
        after=[a1],
    )
    idx += 1

    # Alpha session 2 (vocabulary drifted: zero exact anchor overlap with a1/a2)
    a3 = _ingest_sb(
        store,
        session_id="sess-alpha-2",
        msg_idx=idx,
        timestamp="2026-12-10T10:00:00Z",
        text="任务合单 后 memory_links 桥接 补齐跨单因果边。",
    )
    idx += 1
    a4 = _ingest_sb(
        store,
        session_id="sess-alpha-2",
        msg_idx=idx,
        timestamp="2026-12-10T10:20:00Z",
        text="合流 桥接 经由 memory_links 保留源任务溯源链。",
        after=[a3],
    )
    idx += 1

    # Beta project (completely distinct domain: cold-chain logistics)
    b1 = _ingest_sb(
        store,
        session_id="sess-beta-1",
        msg_idx=idx,
        timestamp="2026-12-03T10:00:00Z",
        text="冷链 冷库 温控 探针异常引发冷链仓静默漏报。",
    )
    idx += 1
    b2 = _ingest_sb(
        store,
        session_id="sess-beta-1",
        msg_idx=idx,
        timestamp="2026-12-03T10:30:00Z",
        text="冷链 冷库 温控 改用下游独立回执核验消除漏报。",
        after=[b1],
    )
    idx += 1

    # Background orthogonal domains so Alpha (4 SBs) stays <= 20% capacity redline (total >= 22 SBs)
    bg_specs = [
        ("gamma", "财报 券商 分红 估值 净利率 季度复盘"),
        ("delta", "海港 潮汐 浮标 声呐 航道 监测校准"),
        ("eps", "体检 血脂 血糖 诊所 复查 指标跟踪"),
        ("zeta", "音频 降噪 麦克风 混音 采样率 声卡调优"),
    ]
    for d_idx, (dname, dtxt) in enumerate(bg_specs):
        for rep in range(2):
            p = _ingest_sb(
                store,
                session_id=f"sess-{dname}-{rep}",
                msg_idx=idx,
                timestamp=f"2026-12-{12 + d_idx:02d}T0{rep}:00:00Z",
                text=f"{dtxt} 阶段初查_{dname}_{rep}",
            )
            idx += 1
            _ingest_sb(
                store,
                session_id=f"sess-{dname}-{rep}",
                msg_idx=idx,
                timestamp=f"2026-12-{12 + d_idx:02d}T0{rep}:30:00Z",
                text=f"{dtxt} 阶段验收_{dname}_{rep}",
                after=[p],
            )
            idx += 1

    cfg = ProjectTreeConfig(max_tree_share=0.25)

    # Baseline without stretch_links: Alpha S1 & S2 stay split (zero exact shared anchors)
    base_forest = build_emergent_project_trees(store, enc, config=cfg)
    base_t_a1 = set(base_forest.sb_to_tree_ids.get(a1, ()))
    base_t_a3 = set(base_forest.sb_to_tree_ids.get(a3, ()))
    assert base_t_a1 and base_t_a3
    assert base_t_a1.isdisjoint(base_t_a3)

    st_a1 = Stretch(
        stretch_id="S1",
        stretch_sha256="sha-s1",
        head_sb_id=a1,
        tail_sb_id=a2,
        member_sb_ids=[a1, a2],
        session_ids=["sess-alpha-1"],
        stretch_summary="WorkBench 槽位叠版落地",
        arc_type="ASSUMPTION_FALSIFIED",
        slot_expectation="单次提交即终稿",
        slot_rupture="草稿重复裂变多张审单",
        slot_diagnosis="缺少同槽位自动升版",
        slot_operator="引入 artifact_slot 自动升版并 supersede 旧审单",
        occurred_start="2026-12-01T10:00:00Z",
        occurred_end="2026-12-01T10:20:00Z",
        known_at="2026-12-01T10:25:00Z",
    )
    st_a2 = Stretch(
        stretch_id="S2",
        stretch_sha256="sha-s2",
        head_sb_id=a3,
        tail_sb_id=a4,
        member_sb_ids=[a3, a4],
        session_ids=["sess-alpha-2"],
        stretch_summary="合单后补齐 memory_links 桥接",
        arc_type="SILENT_BLINDSPOT",
        slot_expectation="SQL 合单即完成全链合流",
        slot_rupture="MR-Mem 中记忆块仍散落无边",
        slot_diagnosis="未落盘 task_id 与 SB ID 映射",
        slot_operator="落盘 task_memory_links 并在合单时写 after 桥接块",
        occurred_start="2026-12-10T10:00:00Z",
        occurred_end="2026-12-10T10:20:00Z",
        known_at="2026-12-10T10:25:00Z",
    )
    st_b = Stretch(
        stretch_id="S3",
        stretch_sha256="sha-s3",
        head_sb_id=b1,
        tail_sb_id=b2,
        member_sb_ids=[b1, b2],
        session_ids=["sess-beta-1"],
        stretch_summary="冷链温控改用独立回执对账",
        arc_type="SILENT_BLINDSPOT",
        slot_expectation="表层探针信号可靠",
        slot_rupture="温控状态假绿引发静默漏报",
        slot_diagnosis="缺乏下游独立回执核验",
        slot_operator="增加下游回执对账守卫",
        occurred_start="2026-12-03T10:00:00Z",
        occurred_end="2026-12-03T10:30:00Z",
        known_at="2026-12-03T10:35:00Z",
    )
    link_bridge = StretchLink(
        link_id="L_BR_1",
        stretch_a_id="S1",
        stretch_b_id="S2",
        link_kind="CROSS_SESSION_BRIDGE",
        confidence=0.91,
        rationale="同一 WorkBench 反碎片化合流工程的连续演进",
        derived_known_at="2026-12-10T12:00:00Z",
    )
    link_analogy = StretchLink(
        link_id="L_AN_1",
        stretch_a_id="S2",
        stretch_b_id="S3",
        link_kind="SURFACE2_ANALOGY",
        confidence=0.95,
        slot_alignment={"rupture": "表层成功掩盖下游静默断链"},
        rationale="跨项目结构同构：均用独立下游回执/映射表消除静默盲区",
        derived_known_at="2026-12-10T12:05:00Z",
    )

    fused = build_emergent_project_trees(
        store,
        enc,
        config=cfg,
        stretches=[st_a1, st_a2, st_b],
        stretch_links=[link_bridge, link_analogy],
    )
    assert fused.bridge_edges_injected >= 1

    # 1. Alpha S1 and S2 unify in ONE ProjectNode with chronological stretches & bridge_link_ids
    t_a1 = set(fused.sb_to_tree_ids.get(a1, ()))
    t_a3 = set(fused.sb_to_tree_ids.get(a3, ()))
    shared_alpha = t_a1 & t_a3
    assert shared_alpha, "CROSS_SESSION_BRIDGE should fuse Alpha sessions into one tree"
    alpha_tid = next(iter(shared_alpha))
    alpha_node = next(t for t in fused.trees if t.tree_id == alpha_tid)
    assert alpha_node.stretch_ids == ("S1", "S2")
    assert "L_BR_1" in alpha_node.bridge_link_ids

    # 2. Beta MUST remain in a distinct tree (SURFACE2_ANALOGY never collapses unrelated projects!)
    t_b1 = set(fused.sb_to_tree_ids.get(b1, ()))
    assert t_b1
    assert t_b1.isdisjoint(shared_alpha), "SURFACE2_ANALOGY must never merge distinct projects"

    # 3. SURFACE2_ANALOGY is preserved cleanly on Forest.cross_tree_analogies
    assert len(fused.cross_tree_analogies) == 1
    an = fused.cross_tree_analogies[0]
    assert an["link_id"] == "L_AN_1"
    assert alpha_tid in an["tree_a_ids"]
    assert next(iter(t_b1)) in an["tree_b_ids"]

    # 4. Bitemporal `as_of` cutoff before bridge derivation leaks ZERO future bridges or analogies
    past_forest = build_emergent_project_trees(
        store,
        enc,
        config=cfg,
        stretches=[st_a1, st_a2, st_b],
        stretch_links=[link_bridge, link_analogy],
        as_of="2026-12-05T00:00:00Z",
    )
    assert past_forest.bridge_edges_injected == 0
    assert past_forest.cross_tree_analogies == ()
    assert set(past_forest.sb_to_tree_ids.get(a1, ())).isdisjoint(
        set(past_forest.sb_to_tree_ids.get(a3, ()))
    )


def test_http_export_timeline_exact_sb_ids_stretches_spans_as_of_and_abstract_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify POST /v1/memory/export_timeline returns exact blocks, scrubbed raw spans, 4-slot
    stretches, fused project trees, respects as_of, and enforces abstract_only / scope ACL."""
    full_tok = "export-full-token-001"
    abs_tok = "export-abstract-token-002"
    other_tok = "export-other-scope-003"
    scoped = {
        full_tok: {
            "principal_id": "reader_full",
            "user_ids": ["work:wb1"],
            "allowed_scopes": ["*"],
            "capabilities": ["memory.read", "memory.write"],
            "read_tier": "full",
        },
        abs_tok: {
            "principal_id": "reader_abs",
            "user_ids": ["work:wb1"],
            "allowed_scopes": ["*"],
            "capabilities": ["memory.read"],
            "read_tier": "abstract_only",
        },
        other_tok: {
            "principal_id": "reader_other",
            "user_ids": ["personal:life"],
            "allowed_scopes": ["personal"],
            "capabilities": ["memory.read"],
            "read_tier": "full",
        },
    }
    monkeypatch.setenv("MR_MEM_SCOPED_TOKENS_JSON", json.dumps(scoped))
    monkeypatch.delenv("MR_MEM_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("MR_MEM_ADMIN_TOKEN", raising=False)

    db_path = tmp_path / "export_tl.sqlite"
    svc = TrueSpanV41Service(
        sqlite_path=db_path,
        compile_profile="work",
        encode_fn=_make_encoder(),
        vector_dim=48,
        add_fallback_mode="deterministic",
        compile_fn=None,
        sleep_llm_fn=None,
    )
    audit_path = tmp_path / "audit.sqlite"
    audit_ledger = AuditLedger(audit_path)
    svc.audit = audit_ledger
    cfg = RuntimeConfig(
        data_dir=tmp_path / "srv_data",
        compiler={"type": "command", "argv": ["true"]},
        host="127.0.0.1",
        port=0,
        engine_mode="truespan_v41",
        compile_profile="work",
    )
    server, _ = build_truespan_v41_server(cfg, service=svc)
    port = server.server_address[1]
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        # Ingest 2 causally linked work SBs (with commit SHA, line number, and secret to scrub)
        r1 = svc.add(
            {
                "user_id": "work:wb1",
                "session_id": "task-sess-1",
                "request_id": "req-1",
                "source_kind": "user_authored",
                "messages": [
                    {
                        "role": "user",
                        "speaker": "WorkBot",
                        "timestamp": "2026-12-18T10:00:00Z",
                        "source_kind": "user_authored",
                        "content": (
                            "排查 memory_bridge.py L130 提交 a4f6f14 时发现意外贴入密钥 "
                            "sk-abcdefghijklmnopqrstuvwxyz123456，需脱敏保留行号与 SHA。"
                        ),
                    }
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "new",
                            "anchors": ["user"],
                            "text": "排查工作台记忆桥接对应代码位置与目标提交并要求脱敏保留证据。",
                            "facets": ["工程避坑"],
                            "occurred_at_hint": "2026-12-18",
                        }
                    ],
                },
            }
        )
        n1 = r1["touched_ids"][0]

        r2 = svc.add(
            {
                "user_id": "work:wb1",
                "session_id": "task-sess-1",
                "request_id": "req-2",
                "source_kind": "user_authored",
                "messages": [
                    {
                        "role": "user",
                        "speaker": "WorkBot",
                        "timestamp": "2026-12-19T11:00:00Z",
                        "source_kind": "user_authored",
                        "content": (
                            "完成 task_memory_links 落盘并在合单时写入 after 桥接块，"
                            "单测耗时 120ms 全绿。"
                        ),
                    }
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "new",
                            "anchors": ["user"],
                            "after": [n1],
                            "text": "完成任务记忆映射表落盘并在合单时写入因果桥接块且单测全绿。",
                            "facets": ["任务合流"],
                            "occurred_at_hint": "2026-12-19",
                        }
                    ],
                },
            }
        )
        n2 = r2["touched_ids"][0]

        # Add orthogonal background blocks so corpus size >= 12 (ProjectTree <=20% cap >= 2)
        bg_topics = [
            ("bg-1", "冷链 温控 仓库巡检校准流程记录完毕。"),
            ("bg-2", "海港 潮汐 浮标传感器校验正常完成。"),
            ("bg-3", "财报 券商 分红估值模型年度复核完毕。"),
            ("bg-4", "体检 血脂 血糖指标随访计划已确认。"),
            ("bg-5", "音频 降噪 麦克风混音采样配置归档。"),
        ]
        for b_idx, (bsess, btxt) in enumerate(bg_topics, start=1):
            p1 = svc.add(
                {
                    "user_id": "work:wb1",
                    "session_id": bsess,
                    "request_id": f"bg-{b_idx}-a",
                    "source_kind": "user_authored",
                    "messages": [
                        {
                            "role": "user",
                            "speaker": "WorkBot",
                            "timestamp": f"2026-12-1{b_idx}T08:00:00Z",
                            "source_kind": "user_authored",
                            "content": f"背景记录首段：{btxt}",
                        }
                    ],
                    "inline_proposal": {
                        "v": 1,
                        "items": [
                            {"action": "new", "anchors": ["user"], "text": f"背景首段：{btxt}"}
                        ],
                    },
                }
            )["touched_ids"][0]
            svc.add(
                {
                    "user_id": "work:wb1",
                    "session_id": bsess,
                    "request_id": f"bg-{b_idx}-b",
                    "source_kind": "user_authored",
                    "messages": [
                        {
                            "role": "user",
                            "speaker": "WorkBot",
                            "timestamp": f"2026-12-1{b_idx}T09:00:00Z",
                            "source_kind": "user_authored",
                            "content": f"背景记录续段：{btxt}",
                        }
                    ],
                    "inline_proposal": {
                        "v": 1,
                        "items": [
                            {
                                "action": "new",
                                "anchors": ["user"],
                                "after": [p1],
                                "text": f"背景续段：{btxt}",
                            }
                        ],
                    },
                }
            )

        # Persist a rich 4-slot Stretch covering [n1, n2]
        st_repo = SQLiteStretchStore(db_path)
        st_repo.upsert_stretches(
            [
                Stretch(
                    stretch_id="S10",
                    stretch_sha256="sha-s10",
                    head_sb_id=n1,
                    tail_sb_id=n2,
                    member_sb_ids=[n1, n2],
                    session_ids=["task-sess-1"],
                    is_closed=True,
                    is_process_bearing=True,
                    stretch_summary="补齐 task_memory_links 映射与合单因果桥接",
                    arc_type="SILENT_BLINDSPOT",
                    operator_tags=["INDEPENDENT_RECEIPT_AUDIT"],
                    slot_expectation="客户端内联写入后自然归入任务线",
                    slot_rupture="未持久化 touched_ids 导致合单断链",
                    slot_diagnosis="缺少任务与全局块 ID 映射表",
                    slot_operator="落盘 task_memory_links 并在合单时补发 after 桥接块",
                    occurred_start="2026-12-18T10:00:00Z",
                    occurred_end="2026-12-19T11:00:00Z",
                    known_at="2026-12-19T11:05:00Z",
                )
            ]
        )

        # 1. Exact lookup by [n1] (expand_hops=1) pulls [n1, n2], scrubbed spans, stretch & tree
        st, body = _http_post(
            port,
            "/v1/memory/export_timeline",
            {
                "user_id": "work:wb1",
                "sb_ids": [n1],
                "include_spans": True,
                "include_stretches": True,
                "include_project_tree": True,
                "expand_hops": 1,
            },
            full_tok,
        )
        assert st == 200, body
        got_ids = [b["global_id"] for b in body["blocks"]]
        assert got_ids == [n1, n2]
        assert body["blocks"][0]["is_seed"] is True
        assert body["blocks"][1]["is_seed"] is False
        assert len(body["spans"]) >= 2
        span_joined = " ".join(sp["full_text"] for sp in body["spans"])
        assert "a4f6f14" in span_joined and "L130" in span_joined
        assert "sk-abcdefghijklmnopqrstuvwxyz123456" not in span_joined
        assert len(body["stretches"]) == 1
        assert body["stretches"][0]["stretch_id"] == "S10"
        assert body["stretches"][0]["slot_operator"].startswith("落盘 task_memory_links")
        assert body["project_trees"]
        assert "S10" in body["project_trees"][0]["stretch_ids"]

        # 2. Historical as_of hides n2, Stretch S10, AND future-SB project_trees (zero future leak!)
        st_past, body_past = _http_post(
            port,
            "/v1/memory/export_timeline",
            {
                "user_id": "work:wb1",
                "sb_ids": [n1, n2],
                "as_of": "2026-12-18T12:00:00Z",
            },
            full_tok,
        )
        assert st_past == 200
        assert [b["global_id"] for b in body_past["blocks"]] == [n1]
        assert all(s["stretch_id"] != "S10" for s in body_past["stretches"])
        for tr in body_past["project_trees"]:
            assert tr["active_sb_count"] <= 1 or n2 not in tr.get("member_ids", [])
            assert "S10" not in tr.get("stretch_ids", [])
        # Specifically n1 alone on 2026-12-18 cannot form a 2-SB tree with 2026-12-19's n2
        assert body_past["project_trees"] == []

        # 3. abstract_only token MUST receive zero raw spans even if include_spans=True
        st_abs, body_abs = _http_post(
            port,
            "/v1/memory/export_timeline",
            {"user_id": "work:wb1", "sb_ids": [n1], "include_spans": True},
            abs_tok,
        )
        assert st_abs == 200
        assert body_abs["read_tier"] == "abstract_only"
        assert body_abs["spans"] == []
        assert len(body_abs["blocks"]) >= 1

        # 4. Unauthorized scope token MUST be rejected with 403
        st_forb, _ = _http_post(
            port,
            "/v1/memory/export_timeline",
            {"user_id": "work:wb1", "sb_ids": [n1]},
            other_tok,
        )
        assert st_forb == 403
        assert audit_ledger.verify_chain()[0] is True
    finally:
        server.shutdown()
        server.server_close()
        svc.close()
        audit_ledger.close()


def test_export_timeline_enforces_colocated_redaction_sealed_spans_and_project_tree_as_of(
    tmp_path: Path,
) -> None:
    """Adversarial P1 regressions:
    1) Co-located forgotten subject inside a shared active Span MUST be redacted in export_timeline
       (matching `search()`), and sealed spans MUST never appear in `spans` or `blocks[].spans`.
    2) `build_emergent_project_trees(..., as_of=...)` MUST filter future `store.blocks` so
       historical `as_of` queries leak zero future SB counts, signatures, or stretches.
    """
    db_path = tmp_path / "p1_guard.sqlite"
    svc = TrueSpanV41Service(
        sqlite_path=db_path,
        compile_profile="work",
        encode_fn=_make_encoder(),
        vector_dim=48,
        add_fallback_mode="deterministic",
        compile_fn=None,
        sleep_llm_fn=None,
    )
    try:
        # Ingest one span containing BOTH a retained engineering fact AND a private subject
        r_mix = svc.add(
            {
                "user_id": "work:wb1",
                "session_id": "sess-red",
                "request_id": "red-1",
                "source_kind": "user_authored",
                "messages": [
                    {
                        "role": "user",
                        "speaker": "WorkBot",
                        "timestamp": "2026-12-18T10:00:00Z",
                        "source_kind": "user_authored",
                        "content": (
                            "保留工程事实：网关监听本地回环端口。"
                            "合规删除敏感主体：张某私人住址在某某小区九号楼。"
                        ),
                    }
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "id": "B1",
                            "action": "new",
                            "anchors": ["user"],
                            "text": "网关服务默认仅监听本地回环端口保证隔离安全。",
                        },
                        {
                            "id": "B2",
                            "action": "new",
                            "anchors": ["user"],
                            "text": "记录张某私人住址位于某某小区九号楼的个人地址信息。",
                        },
                    ],
                },
            }
        )
        sb_keep, sb_sensitive = r_mix["touched_ids"][0], r_mix["touched_ids"][1]

        # Forget the sensitive SB (archives sb_sensitive while sb_keep remains active on same span)
        svc.add(
            {
                "user_id": "work:wb1",
                "session_id": "sess-red",
                "request_id": "red-2",
                "source_kind": "user_authored",
                "messages": [
                    {
                        "role": "user",
                        "speaker": "WorkBot",
                        "timestamp": "2026-12-18T10:05:00Z",
                        "source_kind": "user_authored",
                        "content": "请彻底遗忘并删除张某私人住址相关信息，以后不要再提。",
                    }
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "forgets",
                            "target_id": sb_sensitive,
                            "forgets": [sb_sensitive],
                            "anchors": ["user"],
                            "text": "按合规要求永久删除张某私人住址信息。",
                        }
                    ],
                },
            }
        )

        # Ingest a sealed-only SB and forget it so its span lands in store.sealed_span_ids
        r_seal = svc.add(
            {
                "user_id": "work:wb1",
                "session_id": "sess-red",
                "request_id": "red-3",
                "source_kind": "user_authored",
                "messages": [
                    {
                        "role": "user",
                        "speaker": "WorkBot",
                        "timestamp": "2026-12-18T10:10:00Z",
                        "source_kind": "user_authored",
                        "content": "私密孤立记录：王某银行卡尾号信息必须整体封存。",
                    }
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "new",
                            "anchors": ["user"],
                            "text": "记录王某银行卡尾号的敏感孤立条目。",
                        }
                    ],
                },
            }
        )
        sb_seal = r_seal["touched_ids"][0]
        svc.add(
            {
                "user_id": "work:wb1",
                "session_id": "sess-red",
                "request_id": "red-4",
                "source_kind": "user_authored",
                "messages": [
                    {
                        "role": "user",
                        "speaker": "WorkBot",
                        "timestamp": "2026-12-18T10:12:00Z",
                        "source_kind": "user_authored",
                        "content": "删除王某银行卡尾号敏感记录。",
                    }
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "forgets",
                            "target_id": sb_seal,
                            "forgets": [sb_seal],
                            "anchors": ["user"],
                            "text": "彻底遗忘王某银行卡尾号信息。",
                        }
                    ],
                },
            }
        )

        exp = svc.export_timeline(
            {
                "user_id": "work:wb1",
                "sb_ids": [sb_keep, sb_sensitive, sb_seal],
                "include_spans": True,
                "include_stretches": True,
                "include_project_tree": True,
            }
        )
        assert [b["global_id"] for b in exp["blocks"]] == [sb_keep]
        exported_span_text = " ".join(sp["full_text"] for sp in exp["spans"])
        assert "网关监听本地回环端口" in exported_span_text
        assert "张某私人住址" not in exported_span_text
        assert "王某银行卡" not in exported_span_text
        sealed = svc.runtime.store.sealed_span_ids
        assert all(sp["span_id"] not in sealed for sp in exp["spans"])
        for blk in exp["blocks"]:
            assert all(sid not in sealed for sid in blk["spans"])

        # Verify build_emergent_project_trees direct as_of filtering blocks future SBs
        store = TrueSpanStore()
        enc = _make_encoder()
        t_early = _ingest_sb(
            store,
            session_id="s-asof",
            msg_idx=1,
            timestamp="2026-12-18T09:00:00Z",
            text="workdesk 槽位 叠版 初稿实现。",
        )
        t_future = _ingest_sb(
            store,
            session_id="s-asof",
            msg_idx=2,
            timestamp="2026-12-20T09:00:00Z",
            text="workdesk 槽位 叠版 未来次日合单升级。",
            after=[t_early],
        )
        # Background domains so full forest forms a 2-SB tree for [t_early, t_future]
        idx = 3
        for tag, txt in (
            ("c1", "冷链 温控 仓库巡检校准"),
            ("c2", "海港 潮汐 浮标传感器校验"),
            ("c3", "财报 券商 分红估值模型"),
            ("c4", "体检 血脂 血糖随访计划"),
            ("c5", "音频 降噪 麦克风混音采样"),
        ):
            p = _ingest_sb(
                store,
                session_id=f"s-{tag}",
                msg_idx=idx,
                timestamp="2026-12-17T08:00:00Z",
                text=f"{txt} 阶段一",
            )
            idx += 1
            _ingest_sb(
                store,
                session_id=f"s-{tag}",
                msg_idx=idx,
                timestamp="2026-12-17T09:00:00Z",
                text=f"{txt} 阶段二",
                after=[p],
            )
            idx += 1

        cfg = ProjectTreeConfig(max_tree_share=0.25)
        full_forest = build_emergent_project_trees(store, enc, config=cfg)
        assert t_future in full_forest.sb_to_tree_ids
        past_forest = build_emergent_project_trees(
            store, enc, config=cfg, as_of="2026-12-18T12:00:00Z"
        )
        assert t_future not in past_forest.sb_to_tree_ids
        for tr in past_forest.trees:
            assert t_future not in tr.active_sb_ids
    finally:
        svc.close()
