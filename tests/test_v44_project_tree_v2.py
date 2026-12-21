"""ProjectTree v2 contract & regression test suite (Slices PT-1 .. PT-5)."""

from __future__ import annotations

from pathlib import Path

from mr_mem_aml.truespan import (
    ProjectNode,
    ProjectTreeConfig,
    ProjectTreeForest,
    ScarRecord,
    SubLineNode,
    Surface3DiscoveryConfig,
    Surface3DiscoveryResult,
    TrueSpanStore,
    TrueSpanV41Service,
    UnlabeledSurface3Cohort,
    build_emergent_project_trees,
    classify_domain_surface_orthogonality,
    discover_unlabeled_surface3_cohorts,
    extract_event_frame,
    merge_surface3_groups,
)
from mr_mem_aml.truespan._utils import format_tentative_branch_facet
from mr_mem_aml.truespan.body_proposal import _format_candidate_line
from mr_mem_aml.truespan.runtime_modes import DynamicSessionRuntime, local_ngram_encode
from mr_mem_aml.truespan.segmenter import Span
from mr_mem_aml.truespan.stretch import Stretch


def _enc(texts: list[str]):
    return local_ngram_encode(texts, dim=256)


def test_pt1_module_split_exports_and_line_budget() -> None:
    """PT-1: project_tree split preserves all public exports and keeps every module < 1050 LOC."""
    truespan_dir = (
        Path(__file__).resolve().parents[1] / "src" / "mr_mem_aml" / "truespan"
    )
    for fname in ("tree_anchors.py", "project_tree.py", "surface3_cohorts.py"):
        lines = (truespan_dir / fname).read_text(encoding="utf-8").splitlines()
        assert len(lines) < 1050, f"{fname} exceeded 1050 lines ({len(lines)})"

    # Backward-compatible re-exports on both mr_mem_aml.truespan and project_tree
    from mr_mem_aml.truespan import project_tree as pt_mod
    from mr_mem_aml.truespan import surface3_cohorts as s3_mod
    from mr_mem_aml.truespan import tree_anchors as ta_mod

    assert pt_mod.extract_event_frame is ta_mod.extract_event_frame is extract_event_frame
    assert (
        pt_mod.Surface3DiscoveryConfig is s3_mod.Surface3DiscoveryConfig is Surface3DiscoveryConfig
    )
    assert (
        pt_mod.Surface3DiscoveryResult is s3_mod.Surface3DiscoveryResult is Surface3DiscoveryResult
    )
    assert (
        pt_mod.UnlabeledSurface3Cohort is s3_mod.UnlabeledSurface3Cohort is UnlabeledSurface3Cohort
    )
    assert (
        pt_mod.classify_domain_surface_orthogonality
        is s3_mod.classify_domain_surface_orthogonality
        is classify_domain_surface_orthogonality
    )
    assert (
        pt_mod.discover_unlabeled_surface3_cohorts
        is s3_mod.discover_unlabeled_surface3_cohorts
        is discover_unlabeled_surface3_cohorts
    )
    assert pt_mod.merge_surface3_groups is s3_mod.merge_surface3_groups is merge_surface3_groups
    assert all(
        sym is not None
        for sym in (
            ProjectNode,
            ProjectTreeConfig,
            ProjectTreeForest,
            SubLineNode,
            build_emergent_project_trees,
        )
    )


def test_pt1_same_text_contradicts_and_facets_not_swallowed_by_dedup(tmp_path: Path) -> None:
    """PT-1: Same-session same-text commit carrying `contradicts` or `facets` (with no request_id
    and default span_dedup_enabled=True) must NOT be swallowed by window_commits or span_dedup,
    while exact replay of the governance commit remains idempotent."""
    db_path = tmp_path / "pt1_dedup_guard.sqlite"
    svc = TrueSpanV41Service(
        sqlite_path=db_path,
        compile_profile="work",
        encode_fn=_enc,
        vector_dim=256,
    )
    assert svc.span_dedup_enabled is True

    base_msg = [
        {
            "role": "user",
            "timestamp": "2026-12-20T10:00:00Z",
            "content": (
                "在 `truespan/service.py` 缓存路径里直接按默认 `open_wal_sqlite` 删除派生表。"
            ),
        }
    ]
    r1 = svc.add({"user_id": "work_u1", "session_id": "sess_pt1", "messages": base_msg})
    assert r1["status"] == "committed"
    assert len(r1["touched_ids"]) == 1
    n1_id = r1["touched_ids"][0]

    # Same text, same session, NO request_id, now carrying explicit `contradicts=[n1_id]`
    r2 = svc.add(
        {
            "user_id": "work_u1",
            "session_id": "sess_pt1",
            "messages": base_msg,
            "contradicts": [n1_id],
        }
    )
    assert r2["status"] == "committed"
    assert r2["idempotent_hit"] is False
    assert r2["window_sha256"] != r1["window_sha256"]
    assert len(r2["touched_ids"]) == 1
    n2_id = r2["touched_ids"][0]
    assert n2_id != n1_id
    assert n1_id in svc.runtime.store.block_by_id[n2_id].contradicts
    assert n2_id in svc.runtime.store.block_by_id[n1_id].contradicted_by

    # Exact replay of the governance commit hits window_commits idempotently (no duplicate N3)
    r2_replay = svc.add(
        {
            "user_id": "work_u1",
            "session_id": "sess_pt1",
            "messages": base_msg,
            "contradicts": [n1_id],
        }
    )
    assert r2_replay["status"] == "duplicate_replayed"
    assert r2_replay["idempotent_hit"] is True
    assert r2_replay["window_sha256"] == r2["window_sha256"]
    assert r2_replay["touched_ids"] == [n2_id]

    # Same text with explicit `facets` (branch tag) is also not swallowed
    r3 = svc.add(
        {
            "user_id": "work_u1",
            "session_id": "sess_pt1",
            "messages": base_msg,
            "facets": ["br:x"],
        }
    )
    assert r3["status"] == "committed"
    assert r3["window_sha256"] not in (r1["window_sha256"], r2["window_sha256"])
    n3_id = r3["touched_ids"][0]
    assert "br:x" in svc.runtime.store.block_by_id[n3_id].facets

    # Same text with inline_proposal carrying `contradicts` is also not swallowed
    r4 = svc.add(
        {
            "user_id": "work_u1",
            "session_id": "sess_pt1",
            "messages": base_msg,
            "inline_proposal": {
                "v": 1,
                "items": [
                    {
                        "action": "new",
                        "anchors": ["user"],
                        "text": (
                            "证伪直接用默认 open_wal_sqlite 删除派生表：必须显式开启 secure_delete"
                        ),
                        "contradicts": [n1_id],
                    }
                ],
            },
        }
    )
    assert r4["status"] == "committed"
    n4_id = r4["touched_ids"][0]
    assert n1_id in svc.runtime.store.block_by_id[n4_id].contradicts
    assert n4_id in svc.runtime.store.block_by_id[n1_id].contradicted_by

    assert all(v == 0 for v in svc.repo.verify_integrity().values())
    svc.close()


def _add_raw_sb(
    store: TrueSpanStore,
    *,
    session_id: str,
    msg_idx: int,
    text: str,
    timestamp: str,
    standing: bool = False,
    facets: list[str] | None = None,
    after: list[str] | None = None,
    updates: list[str] | None = None,
    contradicts: list[str] | None = None,
    scope_index: dict[str, dict[str, str]] | None = None,
    scope: str | None = None,
) -> str:
    sid = f"M{msg_idx}.1"
    sp = Span(
        span_id=sid,
        session_id=session_id,
        msg_idx=msg_idx,
        part_idx=1,
        msg_id=f"M{msg_idx}",
        role="user",
        speaker="u",
        timestamp=timestamp,
        kind="short",
        full_text=text,
    )
    if scope_index is not None and scope is not None:
        scope_index[sid] = {"sc": scope}
    from mr_mem_aml.truespan.contract import CompiledSB

    cb = CompiledSB(
        id=f"B{msg_idx}",
        session_id=session_id,
        spans=[sid],
        text=text,
        standing=standing,
        facets=list(facets or ()),
        after=list(after or ()),
        updates=list(updates or ()),
        contradicts=list(contradicts or ()),
    )
    touched = store.ingest_window([sp], [cb])
    return touched[0]


def test_pt2_work_profile_single_repo_exempt_from_20pct_and_3level_tree() -> None:
    """PT-2: work profile keeps a repo occupying >50% SBs in ONE root tree with stable_key and
    recursively splits Depth-2 module branches, unaffected by unrelated side-project additions."""
    store = TrueSpanStore()
    scope_idx: dict[str, dict[str, str]] = {}
    m = 1

    # 8 SBs in `work:mr-mem` across two modules (truespan/security.py and host/http_server.py)
    sec_1 = _add_raw_sb(
        store,
        session_id="S_sec1",
        msg_idx=m,
        timestamp="2026-12-01T10:00:00Z",
        text="src/mr_mem_aml/truespan/security.py 锁定 fail-closed 鉴权基线",
        standing=True,
        scope_index=scope_idx,
        scope="work:mr-mem",
    )
    m += 1
    sec_2 = _add_raw_sb(
        store,
        session_id="S_sec1",
        msg_idx=m,
        timestamp="2026-12-01T10:10:00Z",
        text="src/mr_mem_aml/truespan/security.py 补齐 PrincipalAuthPolicy capability 校验",
        after=[sec_1],
        scope_index=scope_idx,
        scope="work:mr-mem",
    )
    m += 1
    sec_3 = _add_raw_sb(
        store,
        session_id="S_sec2",
        msg_idx=m,
        timestamp="2026-12-02T10:00:00Z",
        text="src/mr_mem_aml/truespan/security.py 增加 abstract_only 二次脱敏投影",
        scope_index=scope_idx,
        scope="work:mr-mem",
    )
    m += 1
    sec_4 = _add_raw_sb(
        store,
        session_id="S_sec2",
        msg_idx=m,
        timestamp="2026-12-02T10:10:00Z",
        text="src/mr_mem_aml/truespan/security.py 审计日志记录 tree_mount 事件",
        after=[sec_3],
        scope_index=scope_idx,
        scope="work:mr-mem",
    )
    m += 1
    srv_1 = _add_raw_sb(
        store,
        session_id="S_srv1",
        msg_idx=m,
        timestamp="2026-12-03T10:00:00Z",
        text="src/mr_mem_aml/host/http_server.py 注册表驱动 POST 路由分发",
        standing=True,
        scope_index=scope_idx,
        scope="work:mr-mem",
    )
    m += 1
    srv_2 = _add_raw_sb(
        store,
        session_id="S_srv1",
        msg_idx=m,
        timestamp="2026-12-03T10:10:00Z",
        text="src/mr_mem_aml/host/http_server.py 统一 401/403/422 错误码映射",
        after=[srv_1],
        scope_index=scope_idx,
        scope="work:mr-mem",
    )
    m += 1
    srv_3 = _add_raw_sb(
        store,
        session_id="S_srv2",
        msg_idx=m,
        timestamp="2026-12-04T10:00:00Z",
        text="src/mr_mem_aml/host/http_server.py 挂载 /v1/memory/tree 接口",
        scope_index=scope_idx,
        scope="work:mr-mem",
    )
    m += 1
    srv_4 = _add_raw_sb(
        store,
        session_id="S_srv2",
        msg_idx=m,
        timestamp="2026-12-04T10:10:00Z",
        text="src/mr_mem_aml/host/http_server.py 验证 Prefix-Cache 对齐块字节序",
        after=[srv_3],
        scope_index=scope_idx,
        scope="work:mr-mem",
    )
    m += 1

    # Only 2 SBs in another repo (`work:side-app`), so mr-mem occupies 8/10 = 80% > 20%!
    side_1 = _add_raw_sb(
        store,
        session_id="S_side",
        msg_idx=m,
        timestamp="2026-12-05T10:00:00Z",
        text="src/side_app/billing.py 初始化账单对账任务",
        scope_index=scope_idx,
        scope="work:side-app",
    )
    m += 1
    _add_raw_sb(
        store,
        session_id="S_side",
        msg_idx=m,
        timestamp="2026-12-05T10:10:00Z",
        text="src/side_app/billing.py 补齐账单导出脚本",
        after=[side_1],
        scope_index=scope_idx,
        scope="work:side-app",
    )
    m += 1

    cfg = ProjectTreeConfig.for_work_profile()
    forest1 = build_emergent_project_trees(store, _enc, config=cfg, scope_index=scope_idx)
    mr_nodes = [t for t in forest1.trees if t.stable_key == "pt_work_mr_mem"]
    assert len(mr_nodes) == 1
    mr = mr_nodes[0]
    assert mr.active_sb_share >= 0.79
    assert set(mr.active_sb_ids) == {sec_1, sec_2, sec_3, sec_4, srv_1, srv_2, srv_3, srv_4}
    assert mr.depth == 3
    assert len(mr.children) == 2
    child_keys = {c.stable_key for c in mr.children}
    assert child_keys == {"pt_work_mr_mem__truespan", "pt_work_mr_mem__host"}
    assert all(c.parent_key == "pt_work_mr_mem" for c in mr.children)
    assert sec_1 in mr.contracts and srv_1 in mr.contracts
    assert sec_2 in mr.frontier and srv_4 in mr.frontier

    # Adding a HUGE unrelated side project that changes tree size rank must NOT drift stable_key
    for k in range(12):
        _add_raw_sb(
            store,
            session_id=f"S_big_{k}",
            msg_idx=m,
            timestamp=f"2026-12-06T10:{k:02d}:00Z",
            text=f"src/mega_erp/ledger.py 批次记账模块实现_{k}",
            scope_index=scope_idx,
            scope="work:mega-erp",
        )
        m += 1

    forest2 = build_emergent_project_trees(store, _enc, config=cfg, scope_index=scope_idx)
    mr2 = next(t for t in forest2.trees if t.stable_key == "pt_work_mr_mem")
    assert mr2.contracts == mr.contracts
    assert {c.stable_key for c in mr2.children} == child_keys
    assert mr2.tree_id != mr.tree_id  # rank shifted, yet stable_key stayed invariant!


def test_pt2_four_slots_contradicts_scars_anchor_gate_and_branch_isolation() -> None:
    """PT-2: falsified blocks go to scars (never contracts), abandoned branches go to scars,
    tentative drafts stay isolated from contracts/frontier & prompt facets, and trivial
    small-talk stretches are filtered by the Anchor gate."""
    store = TrueSpanStore()
    scope_idx: dict[str, dict[str, str]] = {}

    b_ok = _add_raw_sb(
        store,
        session_id="S1",
        msg_idx=1,
        timestamp="2026-12-10T09:00:00Z",
        text="src/mr_mem_aml/truespan/purge.py 强制在 purge 写事务内启用 secure_delete",
        standing=True,
        scope_index=scope_idx,
        scope="work:mr-mem",
    )
    b_wrong = _add_raw_sb(
        store,
        session_id="S1",
        msg_idx=2,
        timestamp="2026-12-10T09:10:00Z",
        text="src/mr_mem_aml/truespan/purge.py 允许在 checkpoint_truncate 之后异步清理派生表",
        standing=True,
        scope_index=scope_idx,
        scope="work:mr-mem",
    )
    b_refute = _add_raw_sb(
        store,
        session_id="S2",
        msg_idx=3,
        timestamp="2026-12-10T09:20:00Z",
        text=(
            "证伪 src/mr_mem_aml/truespan/purge.py 异步清理方案："
            "局部 purge 不执行 VACUUM 会留明文残影"
        ),
        standing=True,
        contradicts=[b_wrong],
        scope_index=scope_idx,
        scope="work:mr-mem",
    )
    draft_tag = format_tentative_branch_facet("run-very-long-uuid-1234567890-abcdef")
    assert len(draft_tag) <= 17
    b_draft = _add_raw_sb(
        store,
        session_id="S3",
        msg_idx=4,
        timestamp="2026-12-10T09:30:00Z",
        text="src/mr_mem_aml/truespan/purge.py 草稿猜想：跳过 WAL 截断以加速",
        standing=True,
        facets=["工程避坑", draft_tag],
        scope_index=scope_idx,
        scope="work:mr-mem",
    )
    b_aband = _add_raw_sb(
        store,
        session_id="S3",
        msg_idx=5,
        timestamp="2026-12-10T09:40:00Z",
        text="src/mr_mem_aml/truespan/purge.py 已废弃方案：跳过校验直接删库",
        standing=True,
        facets=["工程避坑", "br:x"],
        scope_index=scope_idx,
        scope="work:mr-mem",
    )

    st_hard = Stretch(
        stretch_id="S_HARD",
        stretch_sha256="sha-hard",
        head_sb_id=b_ok,
        tail_sb_id=b_refute,
        member_sb_ids=[b_ok, b_refute],
        arc_type="ASSUMPTION_FALSIFIED",
        slot_rupture="purge.py 局部删除未开 secure_delete 导致磁盘残影",
        slot_operator="强制 open_wal_sqlite(secure_delete=True) 并在同事务清理",
        known_at="2026-12-10T10:00:00Z",
    )
    st_fluff = Stretch(
        stretch_id="S_FLUFF",
        stretch_sha256="sha-fluff",
        head_sb_id=b_ok,
        tail_sb_id=b_ok,
        member_sb_ids=[],
        arc_type="ROUTINE_LINEAR",
        slot_rupture="今天沟通节奏稍微有点散",
        slot_operator="以后继续保持良好沟通心态",
        known_at="2026-12-10T10:00:00Z",
    )
    # Attach fluff stretch to a synthetic non-code SB to verify Anchor filter drops small-talk
    b_fluff = _add_raw_sb(
        store,
        session_id="S4",
        msg_idx=6,
        timestamp="2026-12-10T09:50:00Z",
        text="今日例会气氛不错，大家聊得很开心",
        scope_index=scope_idx,
        scope="work:mr-mem",
    )
    st_fluff.member_sb_ids = [b_fluff]

    forest = build_emergent_project_trees(
        store,
        _enc,
        config=ProjectTreeConfig.for_work_profile(),
        stretches=[st_hard, st_fluff],
        scope_index=scope_idx,
    )
    mr = next(t for t in forest.trees if t.stable_key == "pt_work_mr_mem")

    # Contracts exclude falsified, tentative, and abandoned blocks
    assert b_ok in mr.contracts
    assert b_refute in mr.contracts
    assert b_wrong not in mr.contracts
    assert b_draft not in mr.contracts
    assert b_aband not in mr.contracts

    # Tentative draft isolated strictly to tentative_sb_ids
    assert mr.tentative_sb_ids == (b_draft,)
    assert b_draft not in mr.frontier

    # Scars contain contradiction pair, abandoned branch, and hard rupture stretch — NOT fluff!
    scar_by_id = {s.scar_id: s for s in mr.scars}
    assert f"scar_c_{b_wrong}" in scar_by_id
    sc_c: ScarRecord = scar_by_id[f"scar_c_{b_wrong}"]
    assert sc_c.falsified_sb_id == b_wrong
    assert sc_c.refuting_sb_ids == (b_refute,)
    assert f"scar_x_{b_aband}" in scar_by_id
    assert "scar_s_S_HARD" in scar_by_id
    assert "scar_s_S_FLUFF" not in scar_by_id

    # Control facets must not leak into controlled_facets_for_prompt or candidate prompt line
    rt = DynamicSessionRuntime(
        encode_fn=_enc,
        compile_profile="work",
        canonical_facets=["工程避坑"],
    )
    rt.store = store
    assert rt.normalize_facet_label(draft_tag) == draft_tag
    assert rt.normalize_facet_label("br:x") == "br:x"
    prompt_facets = rt.controlled_facets_for_prompt()
    assert "工程避坑" in prompt_facets
    assert draft_tag not in prompt_facets
    assert "br:x" not in prompt_facets

    cand_line = _format_candidate_line(
        {"global_id": b_draft, "text": "草稿测试", "facets": ["工程避坑", draft_tag]},
        max_chars=120,
    )
    assert draft_tag not in cand_line
    assert "工程避坑" in cand_line
