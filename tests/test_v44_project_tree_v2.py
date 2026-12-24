"""ProjectTree v2 contract & regression test suite (Slices PT-1 .. PT-5)."""

from __future__ import annotations

from pathlib import Path

from mr_mem_aml.truespan import (
    ModuleSOP,
    ProjectNode,
    ProjectTreeConfig,
    ProjectTreeForest,
    ScarRecord,
    SQLiteProjectTreeStore,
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


def test_pt3_dirty_path_local_refresh_o1_cache_and_as_of_isolation(tmp_path: Path) -> None:
    """PT-3: O(1) gen cache hit, O(k) dirty-path refresh leaving sibling tree untouched,
    and as_of time-travel bypassing latest cache with zero future leak."""
    svc = TrueSpanV41Service(
        sqlite_path=tmp_path / "pt3_dirty.sqlite",
        compile_profile="work",
        encode_fn=_enc,
        vector_dim=256,
    )
    r1 = svc.add(
        {
            "user_id": "u_work",
            "scope": "work:mr-mem",
            "session_id": "s_mr1",
            "messages": [
                {
                    "role": "user",
                    "timestamp": "2026-12-01T10:00:00Z",
                    "content": "src/mr_mem_aml/truespan/security.py 锁定默认 fail-closed 权限规则",
                }
            ],
        }
    )
    r2 = svc.add(
        {
            "user_id": "u_work",
            "scope": "work:mr-mem",
            "session_id": "s_mr1",
            "messages": [
                {
                    "role": "user",
                    "timestamp": "2026-12-01T10:10:00Z",
                    "content": "src/mr_mem_aml/truespan/security.py 补充 token 作用域匹配单测",
                }
            ],
        }
    )
    svc.add(
        {
            "user_id": "u_work",
            "scope": "work:side-app",
            "session_id": "s_side1",
            "messages": [
                {
                    "role": "user",
                    "timestamp": "2026-12-01T11:00:00Z",
                    "content": "src/side_app/billing.py 初始化对账服务主契约",
                }
            ],
        }
    )
    svc.add(
        {
            "user_id": "u_work",
            "scope": "work:side-app",
            "session_id": "s_side1",
            "messages": [
                {
                    "role": "user",
                    "timestamp": "2026-12-01T11:10:00Z",
                    "content": "src/side_app/billing.py 补齐对账回执落库逻辑",
                }
            ],
        }
    )

    f1 = svc.get_or_build_project_forest(profile_mode="work")
    f1_again = svc.get_or_build_project_forest(profile_mode="work")
    assert f1 is f1_again  # O(1) exact cache hit

    side_before = next(t for t in f1.trees if t.stable_key == "pt_work_side_app")
    n2_id = r2["touched_ids"][0]

    # Add a new block routed strictly into work:mr-mem
    r3 = svc.add(
        {
            "user_id": "u_work",
            "scope": "work:mr-mem",
            "session_id": "s_mr2",
            "messages": [
                {
                    "role": "user",
                    "timestamp": "2026-12-05T10:00:00Z",
                    "content": "src/mr_mem_aml/truespan/security.py 证伪旧校验分支",
                }
            ],
            "contradicts": [n2_id],
        }
    )
    n3_id = r3["touched_ids"][0]

    # Verify ONLY pt_work_mr_mem is marked dirty=1 in SQLite; sibling stays clean (dirty=0)
    tree_store = svc.get_project_tree_store()
    nodes_by_key = {n.stable_key: n for n in tree_store.load_nodes("work")}
    assert nodes_by_key["pt_work_mr_mem"].dirty is True
    assert nodes_by_key["pt_work_side_app"].dirty is False

    # O(k) refresh updates mr-mem and leaves sibling ProjectNode identical (zero jitter)
    f2 = svc.get_or_build_project_forest(profile_mode="work")
    mr_after = next(t for t in f2.trees if t.stable_key == "pt_work_mr_mem")
    side_after = next(t for t in f2.trees if t.stable_key == "pt_work_side_app")
    assert side_after is side_before
    assert n3_id in mr_after.active_sb_ids
    assert any(s.falsified_sb_id == n2_id for s in mr_after.scars)
    assert tree_store.load_nodes("work", dirty_only=True) == []

    # Historical as_of before Dec 5 must NOT leak n3_id
    f_past = svc.get_or_build_project_forest(
        profile_mode="work", as_of="2026-12-02T00:00:00Z"
    )
    assert n3_id not in {g for t in f_past.trees for g in t.active_sb_ids}
    assert r1["touched_ids"][0] in {g for t in f_past.trees for g in t.active_sb_ids}
    svc.close()


def test_pt3_defer_compile_invalidates_tree_cache(tmp_path: Path) -> None:
    """PT-3: asynchronous defer_compile commits bump `_store_gen` and refresh the tree."""
    svc = TrueSpanV41Service(
        sqlite_path=tmp_path / "pt3_defer.sqlite",
        compile_profile="work",
        encode_fn=_enc,
        vector_dim=256,
    )
    for k in range(2):
        svc.add(
            {
                "user_id": "u_def",
                "scope": "work:mr-mem",
                "session_id": "s_def",
                "messages": [
                    {
                        "role": "user",
                        "timestamp": f"2026-12-01T10:0{k}:00Z",
                        "content": f"src/mr_mem_aml/truespan/tree_store.py 基础模块_{k}",
                    }
                ],
            }
        )
    f_before = svc.get_or_build_project_forest(profile_mode="work")
    gen_before = svc._store_gen

    svc.add(
        {
            "user_id": "u_def",
            "scope": "work:mr-mem",
            "session_id": "s_def",
            "messages": [
                {
                    "role": "user",
                    "timestamp": "2026-12-02T10:00:00Z",
                    "content": "src/mr_mem_aml/truespan/tree_store.py 延迟编译落库验证",
                }
            ],
        },
        defer_compile=True,
    )
    svc.drain_deferred_compile(timeout=10.0, allow_deterministic_fallback=True)
    assert svc._store_gen > gen_before

    f_after = svc.get_or_build_project_forest(profile_mode="work")
    mr_after = next(t for t in f_after.trees if t.stable_key == "pt_work_mr_mem")
    assert len(mr_after.active_sb_ids) == len(f_before.trees[0].active_sb_ids) + 1
    svc.close()


def test_pt3_fine_grained_purge_cascade_and_binary_zero_residual(tmp_path: Path) -> None:
    """PT-3: fine-grained span_ids purge (non-VACUUM path) cascades into project_tree_* tables
    inside the same secure_delete=ON transaction before checkpoint_truncate -> zero binary leaks."""
    db_path = tmp_path / "pt3_purge.sqlite"
    svc = TrueSpanV41Service(
        sqlite_path=db_path,
        compile_profile="work",
        encode_fn=_enc,
        vector_dim=256,
    )
    canary = "CANARY_PT3_ZERO_RESIDUAL_987654"
    r_canary = svc.add(
        {
            "user_id": "u_purge",
            "scope": "work:mr-mem",
            "session_id": "s_mix",
            "messages": [
                {
                    "role": "user",
                    "timestamp": "2026-12-01T10:00:00Z",
                    "content": f"src/mr_mem_aml/truespan/purge.py 敏感记录 {canary}",
                }
            ],
        }
    )
    r_keep1 = svc.add(
        {
            "user_id": "u_purge",
            "scope": "work:mr-mem",
            "session_id": "s_mix",
            "messages": [
                {
                    "role": "user",
                    "timestamp": "2026-12-01T10:10:00Z",
                    "content": "src/mr_mem_aml/truespan/purge.py 常规事务保留记录",
                }
            ],
        }
    )
    svc.add(
        {
            "user_id": "u_purge",
            "scope": "work:mr-mem",
            "session_id": "s_mix",
            "messages": [
                {
                    "role": "user",
                    "timestamp": "2026-12-01T10:20:00Z",
                    "content": "src/mr_mem_aml/truespan/purge.py 另一条保留校验记录",
                }
            ],
        }
    )
    canary_sb = r_canary["touched_ids"][0]
    canary_span = r_canary["span_ids"][0]
    keep_sb = r_keep1["touched_ids"][0]

    # Build & persist tree + store an SOP whose support includes the canary SB and text
    svc.get_or_build_project_forest(profile_mode="work")
    tree_store = svc.get_project_tree_store()
    tree_store.upsert_sops(
        [
            ModuleSOP(
                sop_id="SOP_CANARY",
                sop_sha256="sha_canary_sop_1",
                stable_key="pt_work_mr_mem",
                module_glob="truespan/purge.py",
                trigger_condition="fine-grained purge",
                anti_pattern=f"leaked token {canary}",
                required_guard="enable secure_delete in purge tx",
                ratchet_candidate=False,
                recurrence_count=2,
                support_sb_ids=(canary_sb, keep_sb),
                known_at="2026-12-01T12:00:00Z",
            )
        ]
    )
    assert len(tree_store.load_sops(stable_key="pt_work_mr_mem")) == 1

    # Fine-grained single-span purge (NOT whole-tenant, NOT whole-session -> non-VACUUM path!)
    p_res = svc.purge({"user_id": "u_purge", "span_ids": [canary_span]})
    assert p_res["purged_sbs"] == 1
    assert p_res["purged_tree_bindings"] >= 1
    assert p_res["purged_tree_sops"] == 1
    assert tree_store.load_sops(stable_key="pt_work_mr_mem") == []
    assert all(v == 0 for v in svc.repo.verify_integrity().values())

    # Verify raw SQLite DB + WAL bytes on disk contain ZERO plaintext canary residual
    svc.close()
    raw_bytes = db_path.read_bytes()
    wal_path = Path(str(db_path) + "-wal")
    if wal_path.exists():
        raw_bytes += wal_path.read_bytes()
    assert canary.encode("utf-8") not in raw_bytes

    # Confirm SQLiteProjectTreeStore itself uses secure_delete=ON
    chk_store = SQLiteProjectTreeStore(db_path)
    conn = chk_store._connect()
    try:
        assert int(conn.execute("PRAGMA secure_delete;").fetchone()[0]) == 1
    finally:
        conn.close()


def test_pt4_offline_sleep_induces_sop_and_triggers_ratchet_at_3(tmp_path: Path) -> None:
    """PT-4: 0-LLM sleep() induces a single canonical ModuleSOP at 2 scars and upgrades
    in-place to ratchet_candidate=True at recurrence_count=3 (paid_api: forbidden)."""
    svc = TrueSpanV41Service(
        sqlite_path=tmp_path / "pt4_sleep_sop.sqlite",
        compile_profile="work",
        encode_fn=_enc,
        vector_dim=256,
        compile_fn=None,
        sleep_llm_fn=None,
    )

    def _add_pitfall(idx: int, wrong_txt: str, fix_txt: str) -> None:
        r_w = svc.add(
            {
                "user_id": "u_sop",
                "scope": "work:mr-mem",
                "session_id": f"s_pit_{idx}",
                "messages": [
                    {
                        "role": "user",
                        "timestamp": f"2026-12-0{idx}T10:00:00Z",
                        "content": wrong_txt,
                    }
                ],
            }
        )
        wid = r_w["touched_ids"][0]
        svc.add(
            {
                "user_id": "u_sop",
                "scope": "work:mr-mem",
                "session_id": f"s_pit_{idx}",
                "messages": [
                    {
                        "role": "user",
                        "timestamp": f"2026-12-0{idx}T10:15:00Z",
                        "content": fix_txt,
                    }
                ],
                "contradicts": [wid],
            }
        )

    _add_pitfall(
        1,
        "src/mr_mem_aml/truespan/purge.py 踩坑一：删行后未开 secure_delete 留下残影",
        "证伪 src/mr_mem_aml/truespan/purge.py 踩坑一：必须开启 secure_delete=True",
    )
    _add_pitfall(
        2,
        "src/mr_mem_aml/truespan/purge.py 踩坑二：在 checkpoint_truncate 之后再删树表",
        "证伪 src/mr_mem_aml/truespan/purge.py 踩坑二：必须在同一写事务内先清树表",
    )

    s1 = svc.sleep({"discover_inspirations": False, "discover_tree_sops": True})
    rep1 = s1["tree_sop_report"]
    assert rep1["discovered_sops"] == 1
    assert rep1["ratchet_candidates"] == 0
    sops_after_2 = svc.get_project_tree_store().load_sops(stable_key="pt_work_mr_mem")
    assert len(sops_after_2) == 1
    sop2 = sops_after_2[0]
    assert sop2.recurrence_count == 2
    assert sop2.ratchet_candidate is False
    assert "purge" in sop2.module_glob

    # 3rd recurrence on the same module upgrades the SAME SOP in place to ratchet_candidate=True
    _add_pitfall(
        3,
        "src/mr_mem_aml/truespan/purge.py 踩坑三：漏清 trimmed_sbs 关联的 SOP 缓存",
        "证伪 src/mr_mem_aml/truespan/purge.py 踩坑三：trimmed_sbs 与 purged_sb_ids 均需级联清理",
    )
    s2 = svc.sleep({"discover_inspirations": False, "discover_tree_sops": True})
    rep2 = s2["tree_sop_report"]
    assert rep2["discovered_sops"] == 1
    assert rep2["ratchet_candidates"] == 1
    sops_after_3 = svc.get_project_tree_store().load_sops(stable_key="pt_work_mr_mem")
    assert len(sops_after_3) == 1
    sop3 = sops_after_3[0]
    assert sop3.sop_id == sop2.sop_id
    assert sop3.recurrence_count == 3
    assert sop3.ratchet_candidate is True
    svc.close()


def test_pt4_sleep_prepare_readonly_and_commit_rejects_stale_support(tmp_path: Path) -> None:
    """PT-4: sleep_prepare emits scrubbed `tree_scar_sop` tasks with zero write side effects;
    sleep_commit persists refined JSON and rejects tasks whose support was archived/purged."""
    import json

    svc = TrueSpanV41Service(
        sqlite_path=tmp_path / "pt4_protocol.sqlite",
        compile_profile="work",
        encode_fn=_enc,
        vector_dim=256,
    )
    r1 = svc.add(
        {
            "user_id": "u_proto",
            "scope": "work:mr-mem",
            "session_id": "s_p1",
            "messages": [
                {
                    "role": "user",
                    "timestamp": "2026-12-01T10:00:00Z",
                    "content": (
                        "src/mr_mem_aml/truespan/security.py 错误方案一："
                        "联系 ops@example.com 允许未鉴权放行"
                    ),
                }
            ],
        }
    )
    svc.add(
        {
            "user_id": "u_proto",
            "scope": "work:mr-mem",
            "session_id": "s_p1",
            "messages": [
                {
                    "role": "user",
                    "timestamp": "2026-12-01T10:10:00Z",
                    "content": (
                        "证伪 src/mr_mem_aml/truespan/security.py 未鉴权放行：必须 fail-closed"
                    ),
                }
            ],
            "contradicts": [r1["touched_ids"][0]],
        }
    )
    r2 = svc.add(
        {
            "user_id": "u_proto",
            "scope": "work:mr-mem",
            "session_id": "s_p2",
            "messages": [
                {
                    "role": "user",
                    "timestamp": "2026-12-02T10:00:00Z",
                    "content": (
                        "src/mr_mem_aml/truespan/security.py 错误方案二：abstract_only 返回原 span"
                    ),
                }
            ],
        }
    )
    svc.add(
        {
            "user_id": "u_proto",
            "scope": "work:mr-mem",
            "session_id": "s_p2",
            "messages": [
                {
                    "role": "user",
                    "timestamp": "2026-12-02T10:10:00Z",
                    "content": (
                        "证伪 src/mr_mem_aml/truespan/security.py 原 span 返回：必须脱敏投影"
                    ),
                }
            ],
            "contradicts": [r2["touched_ids"][0]],
        }
    )

    prep = svc.sleep_prepare(
        {"discover_inspirations": False, "discover_tree_sops": True, "run_phase1": True}
    )
    assert prep["stage"] == "tree_scar_sop"
    assert len(prep["tasks"]) == 1
    task = prep["tasks"][0]
    assert task["task_type"] == "tree_scar_sop"
    assert "ops@example.com" not in task["prompt"]
    # Strict read-only prepare: ZERO rows written to project_tree_sops yet!
    assert svc.get_project_tree_store().load_sops() == []

    commit = svc.sleep_commit(
        {
            "job_id": prep["job_id"],
            "results": [
                {
                    "task_id": task["task_id"],
                    "output": json.dumps(
                        {
                            "trigger_condition": (
                                "Editing truespan/security.py auth or readout projection"
                            ),
                            "anti_pattern": (
                                "Bypassing fail-closed auth or returning raw spans to abstract_only"
                            ),
                            "required_guard": (
                                "Enforce PrincipalAuthPolicy and project_tree_abstract_only"
                            ),
                        },
                        ensure_ascii=False,
                    ),
                }
            ],
        }
    )
    assert commit["stage"] == "tree_scar_sop"
    assert commit["committed_sops"] == 1
    sops = svc.get_project_tree_store().load_sops(stable_key="pt_work_mr_mem")
    assert len(sops) == 1
    assert sops[0].required_guard == "Enforce PrincipalAuthPolicy and project_tree_abstract_only"

    # Add 3rd scar, prepare upgrade job, then purge one support span BEFORE commit -> must drop!
    r3 = svc.add(
        {
            "user_id": "u_proto",
            "scope": "work:mr-mem",
            "session_id": "s_p3",
            "messages": [
                {
                    "role": "user",
                    "timestamp": "2026-12-03T10:00:00Z",
                    "content": "src/mr_mem_aml/truespan/security.py 错误方案三：跳过审计事件注册",
                }
            ],
        }
    )
    svc.add(
        {
            "user_id": "u_proto",
            "scope": "work:mr-mem",
            "session_id": "s_p3",
            "messages": [
                {
                    "role": "user",
                    "timestamp": "2026-12-03T10:10:00Z",
                    "content": (
                        "证伪 src/mr_mem_aml/truespan/security.py 跳过审计：必须注册 tree_mount"
                    ),
                }
            ],
            "contradicts": [r3["touched_ids"][0]],
        }
    )
    prep2 = svc.sleep_prepare(
        {"discover_inspirations": False, "discover_tree_sops": True, "run_phase1": False}
    )
    assert prep2["stage"] == "tree_scar_sop"
    svc.purge({"user_id": "u_proto", "span_ids": [r3["span_ids"][0]]})

    commit2 = svc.sleep_commit(
        {
            "job_id": prep2["job_id"],
            "results": [{"task_id": prep2["tasks"][0]["task_id"], "output": "USE_DRAFT"}],
        }
    )
    assert commit2["committed_sops"] == 0
    assert commit2["stale_support_dropped"] == 1
    svc.close()


def test_pt5_http_tree_mount_auth_abstract_only_redaction_and_prefix_cache(
    tmp_path: Path,
) -> None:
    """PT-5: POST /v1/memory/tree enforces 401/403/scope ACL, abstract_only URI+PII redaction,
    forgets [REDACTED] masking, empty-tenant safety, MCP memory_tree, and 10-way prefix-cache
    byte alignment (2-segment across modules, 3-segment within same module)."""
    import http.client
    import json
    import threading
    from http.server import ThreadingHTTPServer

    from mr_mem.mcp_server import MrMemMcpServer, _TrueSpanV41EmbeddedBackend
    from mr_mem_aml.server import make_handler
    from mr_mem_aml.truespan import (
        AuditLedger,
        PrincipalAuthPolicy,
        TenantTrueSpanPool,
        tenant_sqlite_path,
    )

    audit = AuditLedger(tmp_path / "audit.sqlite")
    pool = TenantTrueSpanPool(
        data_dir=tmp_path / "tenants",
        tenant_isolation="per_user",
        compile_profile="work",
        encode_fn=_enc,
        vector_dim=256,
        audit_ledger=audit,
    )
    policy = PrincipalAuthPolicy(
        scoped_tokens={
            "tok-mr-full": {
                "principal_id": "mr-full",
                "user_ids": ["u_swarm"],
                "allowed_scopes": ["work:mr-mem"],
                "capabilities": ["memory.read", "memory.write", "memory.sleep"],
                "read_tier": "full",
            },
            "tok-mr-abstract": {
                "principal_id": "mr-abstract",
                "user_ids": ["u_swarm"],
                "allowed_scopes": ["work:mr-mem"],
                "capabilities": ["memory.read"],
                "read_tier": "abstract_only",
            },
            "tok-write-only": {
                "principal_id": "write-only",
                "user_ids": ["u_swarm"],
                "allowed_scopes": ["work:mr-mem"],
                "capabilities": ["memory.write"],
                "read_tier": "full",
            },
            "tok-other-scope": {
                "principal_id": "other-scope",
                "user_ids": ["u_swarm"],
                "allowed_scopes": ["work:other-proj"],
                "capabilities": ["memory.read", "memory.write"],
                "read_tier": "full",
            },
            "tok-ghost": {
                "principal_id": "ghost-user",
                "user_ids": ["u_nonexistent"],
                "allowed_scopes": ["*"],
                "capabilities": ["memory.read"],
                "read_tier": "full",
            },
        }
    )

    # Seed work:mr-mem (contracts, scars across 2 modules, 2 subagent tentative drafts, forgets)
    r_c1 = pool.add(
        {
            "user_id": "u_swarm",
            "scope": "work:mr-mem",
            "session_id": "s_init",
            "messages": [
                {
                    "role": "user",
                    "timestamp": "2026-12-01T09:00:00Z",
                    "content": (
                        "src/mr_mem_aml/truespan/security.py 契约：鉴权默认 fail-closed，"
                        "参考 https://internal.corp/spec 联系 sec@example.com"
                    ),
                }
            ],
            "inline_proposal": {
                "v": 1,
                "items": [
                    {
                        "action": "new",
                        "anchors": ["user"],
                        "text": (
                            "src/mr_mem_aml/truespan/security.py 契约：鉴权默认 fail-closed，"
                            "参考 https://internal.corp/spec 联系 sec@example.com"
                        ),
                        "standing": True,
                    }
                ],
            },
        }
    )
    assert r_c1["status"] == "committed"

    r_w_sec = pool.add(
        {
            "user_id": "u_swarm",
            "scope": "work:mr-mem",
            "session_id": "s_sec",
            "messages": [
                {
                    "role": "user",
                    "timestamp": "2026-12-01T10:00:00Z",
                    "content": "src/mr_mem_aml/truespan/security.py 错路：跳过 scope 校验直接放行",
                }
            ],
        }
    )
    pool.add(
        {
            "user_id": "u_swarm",
            "scope": "work:mr-mem",
            "session_id": "s_sec",
            "messages": [
                {
                    "role": "user",
                    "timestamp": "2026-12-01T10:10:00Z",
                    "content": (
                        "证伪 src/mr_mem_aml/truespan/security.py 跳过校验：强制 match_scope"
                    ),
                }
            ],
            "contradicts": [r_w_sec["touched_ids"][0]],
        }
    )

    r_w_srv = pool.add(
        {
            "user_id": "u_swarm",
            "scope": "work:mr-mem",
            "session_id": "s_srv",
            "messages": [
                {
                    "role": "user",
                    "timestamp": "2026-12-01T11:00:00Z",
                    "content": "src/mr_mem_aml/server.py 错路：绕过 _TRUESPAN_POST_ROUTES 手写路由",
                }
            ],
        }
    )
    pool.add(
        {
            "user_id": "u_swarm",
            "scope": "work:mr-mem",
            "session_id": "s_srv",
            "messages": [
                {
                    "role": "user",
                    "timestamp": "2026-12-01T11:10:00Z",
                    "content": "证伪 src/mr_mem_aml/server.py 手写路由：统一走路由表并核对审计事件",
                }
            ],
            "contradicts": [r_w_srv["touched_ids"][0]],
        }
    )

    # Two parallel subagent tentative drafts (must never bleed into each other!)
    pool.add(
        {
            "user_id": "u_swarm",
            "scope": "work:mr-mem",
            "session_id": "s_sub_a",
            "messages": [
                {
                    "role": "user",
                    "timestamp": "2026-12-02T10:00:00Z",
                    "content": "src/mr_mem_aml/truespan/security.py Subagent-A 本地草稿 A_ONLY",
                }
            ],
            "facets": [format_tentative_branch_facet("run_alpha")],
        }
    )
    pool.add(
        {
            "user_id": "u_swarm",
            "scope": "work:mr-mem",
            "session_id": "s_sub_b",
            "messages": [
                {
                    "role": "user",
                    "timestamp": "2026-12-02T10:05:00Z",
                    "content": "src/mr_mem_aml/server.py Subagent-B 本地草稿 B_ONLY",
                }
            ],
            "facets": [format_tentative_branch_facet("run_beta")],
        }
    )

    # Seed another scope under the SAME tenant to verify strict cross-scope zero leak
    pool.add(
        {
            "user_id": "u_swarm",
            "scope": "work:other-proj",
            "session_id": "s_other",
            "messages": [
                {
                    "role": "user",
                    "timestamp": "2026-12-02T12:00:00Z",
                    "content": "src/other_proj/secret.py 绝密项目 OTHER_PROJ_SECRET 契约",
                }
            ],
        }
    )

    # Seed a forgotten entity + active block mentioning it to verify text-level [REDACTED] masking
    r_fgt_target = pool.add(
        {
            "user_id": "u_swarm",
            "scope": "work:mr-mem",
            "session_id": "s_fgt",
            "messages": [
                {
                    "role": "user",
                    "timestamp": "2026-12-02T13:00:00Z",
                    "content": "临时记下废弃调试暗语 ZEBRA_FORGET_TOKEN 备用",
                }
            ],
        }
    )
    fgt_tid = r_fgt_target["touched_ids"][0]
    pool.add(
        {
            "user_id": "u_swarm",
            "scope": "work:mr-mem",
            "session_id": "s_fgt",
            "messages": [
                {
                    "role": "user",
                    "timestamp": "2026-12-02T13:05:00Z",
                    "content": (
                        "src/mr_mem_aml/truespan/security.py 保留活跃守卫并顺带提及 "
                        "ZEBRA_FORGET_TOKEN"
                    ),
                }
            ],
        }
    )
    pool.add(
        {
            "user_id": "u_swarm",
            "scope": "work:mr-mem",
            "session_id": "s_fgt",
            "messages": [
                {
                    "role": "user",
                    "timestamp": "2026-12-02T13:10:00Z",
                    "content": "请彻底遗忘 ZEBRA_FORGET_TOKEN",
                }
            ],
            "inline_proposal": {
                "v": 1,
                "items": [
                    {
                        "action": "forgets",
                        "forgets": [fgt_tid],
                        "anchors": ["user"],
                        "text": "用户要求遗忘废弃调试暗语 ZEBRA_FORGET_TOKEN",
                    }
                ],
            },
        }
    )

    handler_cls = make_handler(None, None, truespan_service=pool, auth_policy=policy)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    port = httpd.server_address[1]
    t_srv = threading.Thread(target=httpd.serve_forever, daemon=True)
    t_srv.start()

    def _post(path: str, body: dict, token: str | None) -> tuple[int, dict]:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        hdrs = {"Content-Type": "application/json"}
        if token is not None:
            hdrs["Authorization"] = f"Bearer {token}"
        conn.request("POST", path, body=json.dumps(body).encode("utf-8"), headers=hdrs)
        resp = conn.getresponse()
        data = json.loads(resp.read().decode("utf-8"))
        conn.close()
        return resp.status, data

    try:
        base_req = {"user_id": "u_swarm", "scope": "work:mr-mem", "profile_mode": "work"}
        # 1. 401 unauthenticated
        st_401, _ = _post("/v1/memory/tree", base_req, None)
        assert st_401 == 401
        # 2. 403 missing memory.read capability
        st_403_cap, _ = _post("/v1/memory/tree", base_req, "tok-write-only")
        assert st_403_cap == 403
        # 3. 403 cross-scope access denied
        st_403_sc, _ = _post("/v1/memory/tree", base_req, "tok-other-scope")
        assert st_403_sc == 403

        # 4. Non-existent tenant returns clean empty mount without creating SQLite file
        st_empty, empty_body = _post(
            "/v1/memory/tree",
            {"user_id": "u_nonexistent", "scope": "work:mr-mem"},
            "tok-ghost",
        )
        assert st_empty == 200
        assert empty_body["matched"] is False
        assert not tenant_sqlite_path(tmp_path / "tenants", "u_nonexistent").exists()

        # 5. Full read: cross-scope zero leak + forgets [REDACTED] masking
        st_ok, full_body = _post(
            "/v1/memory/tree",
            {**base_req, "module_hints": ["src/mr_mem_aml/truespan/security.py"]},
            "tok-mr-full",
        )
        assert st_ok == 200
        assert full_body["matched"] is True
        assert full_body["stable_key"] == "pt_work_mr_mem"
        raw_full_dump = json.dumps(full_body, ensure_ascii=False)
        assert "OTHER_PROJ_SECRET" not in raw_full_dump
        assert "ZEBRA_FORGET_TOKEN" not in raw_full_dump
        assert "[REDACTED]" in raw_full_dump
        assert "A_ONLY" not in raw_full_dump and "B_ONLY" not in raw_full_dump

        # 6. abstract_only principal: strips URIs, emails, raw paths & sets read_tier=abstract_only
        st_abs, abs_body = _post("/v1/memory/tree", base_req, "tok-mr-abstract")
        assert st_abs == 200
        assert abs_body["read_tier"] == "abstract_only"
        raw_abs_dump = json.dumps(abs_body, ensure_ascii=False)
        assert "https://internal.corp/spec" not in raw_abs_dump
        assert "sec@example.com" not in raw_abs_dump
        assert "[REDACTED_URI]" in raw_abs_dump

        # 7. 10 concurrent cross-module queries share byte-identical Block 0 + Block 1
        cross_prefix_b0: set[bytes] = set()
        cross_prefix_b1: set[bytes] = set()
        for idx in range(10):
            hint = (
                ["src/mr_mem_aml/truespan/security.py"]
                if idx % 2 == 0
                else ["src/mr_mem_aml/server.py"]
            )
            run_id = "run_alpha" if idx % 2 == 0 else "run_beta"
            st_i, body_i = _post(
                "/v1/memory/tree",
                {
                    **base_req,
                    "module_hints": hint,
                    "query": f"dynamic subagent question #{idx}",
                    "include_tentative_run_id": run_id,
                },
                "tok-mr-full",
            )
            assert st_i == 200
            blocks = body_i["cache_aligned_blocks"]
            assert [b["section"] for b in blocks] == [
                "trunk_contracts",
                "repo_guardrails_and_analogies",
                "module_guardrails",
                "active_frontier",
            ]
            cross_prefix_b0.add(blocks[0]["text"].encode("utf-8"))
            cross_prefix_b1.add(blocks[1]["text"].encode("utf-8"))
            tent_dump = json.dumps(body_i["tentative_drafts"], ensure_ascii=False)
            if idx % 2 == 0:
                assert "A_ONLY" in tent_dump and "B_ONLY" not in tent_dump
            else:
                assert "B_ONLY" in tent_dump and "A_ONLY" not in tent_dump
        assert len(cross_prefix_b0) == 1
        assert len(cross_prefix_b1) == 1

        # 8. 10 same-module queries share byte-identical Block 0 + Block 1 + Block 2
        same_mod_prefix: set[bytes] = set()
        for idx in range(10):
            st_i, body_i = _post(
                "/v1/memory/tree",
                {
                    **base_req,
                    "module_hints": ["src/mr_mem_aml/truespan/security.py"],
                    "query": f"same-module subagent query #{idx}",
                },
                "tok-mr-full",
            )
            assert st_i == 200
            blocks = body_i["cache_aligned_blocks"]
            joined_3 = "\n---\n".join(blocks[k]["text"] for k in range(3)).encode("utf-8")
            same_mod_prefix.add(joined_3)
        assert len(same_mod_prefix) == 1

        # 9. Audit ledger recorded tree_mount with valid hash chain
        chain_ok, total_entries, chain_err = audit.verify_chain()
        assert chain_ok is True, f"audit chain invalid: {chain_err}"
        assert total_entries > 0
        rows = audit._conn.execute(
            "SELECT event_type, status_code FROM audit_events"
        ).fetchall()
        assert any(ev == "tree_mount" and st == 200 for ev, st in rows)
    finally:
        httpd.shutdown()
        httpd.server_close()
        pool.close()
        audit.close()

    # 10. MCP read-only `memory_tree` tool smoke test on embedded backend
    mcp_db = tmp_path / "mcp_tree.sqlite"
    backend = _TrueSpanV41EmbeddedBackend(sqlite_path=str(mcp_db), compile_profile="work")
    try:
        mcp = MrMemMcpServer(backend, user_id="u_mcp")
        tool_names = {t["name"]: t for t in mcp._tool_definitions()}
        assert "memory_tree" in tool_names
        assert tool_names["memory_tree"]["annotations"]["readOnlyHint"] is True
        mcp._call_tool(
            "memory_add",
            {
                "session_id": "s_mcp",
                "content": "src/mr_mem_aml/truespan/tree_mount.py 注册 MCP memory_tree 只读工具",
            },
        )
        mcp._call_tool(
            "memory_add",
            {
                "session_id": "s_mcp",
                "content": "src/mr_mem_aml/truespan/tree_mount.py 校验 4 段前缀缓存块输出",
            },
        )
        res_mcp = mcp._call_tool("memory_tree", {"profile_mode": "work"})
        assert res_mcp["matched"] is True
        assert len(res_mcp["cache_aligned_blocks"]) == 4
    finally:
        backend.close()


def test_pt5_tentative_draft_promotion_and_refutation_lifecycle(tmp_path: Path) -> None:
    """Tentative `br:t:*` drafts move to `contracts` on `updates` promotion and to `scars`
    on `contradicts` rejection, exiting `tentative_sb_ids` in both cases."""
    svc = TrueSpanV41Service(
        sqlite_path=tmp_path / "tent_lifecycle.sqlite",
        compile_profile="work",
        encode_fn=_enc,
        vector_dim=256,
    )
    try:
        r_a = svc.add(
            {
                "scope": "work:wb",
                "session_id": "s_sub_a",
                "source_kind": "tool_log",
                "messages": [
                    {
                        "role": "user",
                        "timestamp": "2026-12-05T10:00:00Z",
                        "source_kind": "tool_log",
                        "content": "src/workdesk/memory_bridge.py 草案A：准备放行 br:t 控制标签",
                    }
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "new",
                            "anchors": ["user"],
                            "text": "src/workdesk/memory_bridge.py 草案A：准备放行 br:t 控制标签",
                            "facets": ["工程避坑", "br:t:runa"],
                        }
                    ],
                },
            }
        )
        r_b = svc.add(
            {
                "scope": "work:wb",
                "session_id": "s_sub_b",
                "source_kind": "tool_log",
                "messages": [
                    {
                        "role": "user",
                        "timestamp": "2026-12-05T10:05:00Z",
                        "source_kind": "tool_log",
                        "content": "src/workdesk/http_api.py 草案B：打算同步阻塞等待 MR-Mem",
                    }
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "new",
                            "anchors": ["user"],
                            "text": "src/workdesk/http_api.py 草案B：打算同步阻塞等待 MR-Mem",
                            "facets": ["工程避坑", "br:t:runb"],
                        }
                    ],
                },
            }
        )
        sb_a = r_a["touched_ids"][0]
        sb_b = r_b["touched_ids"][0]

        # Promote draft A into trunk contract via user_authored + updates
        ok_txt = "src/workdesk/memory_bridge.py 验收契约：放行 br:t/br:x 控制标签"
        r_ok = svc.add(
            {
                "scope": "work:wb",
                "session_id": "s_owner_ok",
                "source_kind": "user_authored",
                "messages": [
                    {
                        "role": "user",
                        "timestamp": "2026-12-05T10:10:00Z",
                        "source_kind": "user_authored",
                        "content": ok_txt,
                    }
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "updates",
                            "target_id": sb_a,
                            "updates": [sb_a],
                            "anchors": ["user"],
                            "text": ok_txt,
                            "facets": ["验收契约"],
                            "standing": True,
                        }
                    ],
                },
            }
        )
        sb_ok = r_ok["touched_ids"][0]

        # Reject draft B via contradicts -> automatically surfaces as a scar!
        rej_txt = "src/workdesk/http_api.py 打回：MR-Mem 离线时必须软降级绝不阻塞派单"
        svc.add(
            {
                "scope": "work:wb",
                "session_id": "s_rev_rej",
                "source_kind": "user_authored",
                "messages": [
                    {
                        "role": "user",
                        "timestamp": "2026-12-05T10:15:00Z",
                        "source_kind": "user_authored",
                        "content": rej_txt,
                    }
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "contradicts",
                            "target_id": sb_b,
                            "contradicts": [sb_b],
                            "anchors": ["user"],
                            "text": rej_txt,
                            "facets": ["审单避坑"],
                        }
                    ],
                },
            }
        )

        mount = svc.tree_mount(
            {
                "scope": "work:wb",
                "profile_mode": "work",
                "include_tentative_run_id": "runa",
            }
        )
        assert mount["matched"] is True
        contract_ids = {c["global_id"] for c in mount["trunk_contracts"]}
        assert sb_ok in contract_ids
        assert not mount["tentative_drafts"]
        scar_falsified = {s["falsified_sb_id"] for s in mount["module_guardrails"]["scars"]}
        assert sb_b in scar_falsified
    finally:
        svc.close()


def test_pt4_sleep_and_prepare_prune_stale_sops_safely(tmp_path: Path) -> None:
    """Unfiltered sleep() & sleep_prepare() prune persisted SOPs whose support SBs were forgotten;
    filtered as_of sleep preserves them."""
    svc = TrueSpanV41Service(
        sqlite_path=tmp_path / "pt4_sop_gc.sqlite",
        compile_profile="work",
        encode_fn=_enc,
        vector_dim=256,
        add_fallback_mode="deterministic",
        sleep_llm_fn=None,
    )
    try:
        r1 = svc.add(
            {
                "scope": "work:mr-mem",
                "session_id": "s_sop_1",
                "source_kind": "user_authored",
                "messages": [
                    {
                        "role": "user",
                        "timestamp": "2026-12-01T10:00:00Z",
                        "content": "src/mr_mem_aml/truespan/tree_store.py 伤疤一",
                    }
                ],
            }
        )
        sb1 = r1["touched_ids"][0]
        tree_store = svc.get_project_tree_store()
        tree_store.upsert_sops(
            [
                ModuleSOP(
                    sop_id="SOP_STALE_1",
                    sop_sha256="sha_stale_sop_1",
                    stable_key="pt_work_mr_mem",
                    module_glob="truespan/tree_store.py",
                    trigger_condition="editing tree_store",
                    anti_pattern="stale sop remains",
                    required_guard="prune on unfiltered sleep",
                    ratchet_candidate=False,
                    recurrence_count=2,
                    support_sb_ids=(sb1,),
                    known_at="2026-12-01T12:00:00Z",
                )
            ]
        )
        # Forget sb1 so SOP_STALE_1 loses live support
        fgt_txt = "用户要求遗忘旧记录伤疤一并物理封存"
        r_fgt = svc.add(
            {
                "scope": "work:mr-mem",
                "session_id": "s_sop_2",
                "source_kind": "user_authored",
                "messages": [
                    {
                        "role": "user",
                        "timestamp": "2026-12-02T10:00:00Z",
                        "content": fgt_txt,
                    }
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "forgets",
                            "forgets": [sb1],
                            "anchors": ["user"],
                            "text": fgt_txt,
                        }
                    ],
                },
            }
        )
        assert r_fgt["admission_path"] == "body_inline_zero_llm"
        # Historical as_of sleep MUST NOT prune persisted SOP rows
        rep_filtered = svc.sleep(
            {"as_of": "2026-12-01T23:59:59Z", "discover_inspirations": False}
        )
        assert rep_filtered["tree_sop_report"]["pruned_stale_sops"] == 0
        assert len(tree_store.load_sops()) == 1

        # Unfiltered sleep() MUST prune stale persisted SOP rows
        rep_full = svc.sleep({"discover_inspirations": False})
        assert rep_full["tree_sop_report"]["pruned_stale_sops"] == 1
        assert tree_store.load_sops() == []

        # Re-insert stale SOP and confirm sleep_prepare() also prunes on unfiltered full-store run
        tree_store.upsert_sops(
            [
                ModuleSOP(
                    sop_id="SOP_STALE_2",
                    sop_sha256="sha_stale_sop_2",
                    stable_key="pt_work_mr_mem",
                    module_glob="truespan/tree_store.py",
                    trigger_condition="editing tree_store",
                    anti_pattern="stale sop remains",
                    required_guard="prune on sleep_prepare",
                    ratchet_candidate=False,
                    recurrence_count=2,
                    support_sb_ids=(sb1,),
                    known_at="2026-12-01T12:00:00Z",
                )
            ]
        )
        assert len(tree_store.load_sops()) == 1
        svc.sleep_prepare({})
        assert tree_store.load_sops() == []
    finally:
        svc.close()


def test_p05_lce_pareto_scar_authority_and_contradiction_blocks_ratchet(tmp_path: Path) -> None:
    """P0.5: LCE F07/F08 independent-support folding + 5D Pareto convergence + B1+M4->B2."""
    svc = TrueSpanV41Service(
        sqlite_path=tmp_path / "p05_pareto_sop.sqlite",
        compile_profile="work",
        encode_fn=_enc,
        vector_dim=256,
        compile_fn=None,
        sleep_llm_fn=None,
    )
    try:

        def _add_scar(sess: str, ts: str, wrong: str, fix: str) -> str:
            rw = svc.add(
                {
                    "user_id": "u_p05",
                    "scope": "work:mr-mem",
                    "session_id": sess,
                    "messages": [{"role": "user", "timestamp": ts, "content": wrong}],
                }
            )
            wid = rw["touched_ids"][0]
            rf = svc.add(
                {
                    "user_id": "u_p05",
                    "scope": "work:mr-mem",
                    "session_id": sess,
                    "messages": [{"role": "user", "timestamp": ts, "content": fix}],
                    "contradicts": [wid],
                }
            )
            return rf["touched_ids"][0]

        # 3 scars in the SAME session -> folded to independent_support=1 -> NOT ratchet_candidate
        g1 = _add_scar(
            "s_same",
            "2026-12-01T10:00:00Z",
            "src/mr_mem_aml/truespan/purge.py 同场踩坑一：未删WAL残影",
            "证伪 src/mr_mem_aml/truespan/purge.py 同场踩坑一：需开 secure_delete",
        )
        _add_scar(
            "s_same",
            "2026-12-01T10:10:00Z",
            "src/mr_mem_aml/truespan/purge.py 同场踩坑二：漏清派生表",
            "证伪 src/mr_mem_aml/truespan/purge.py 同场踩坑二：事务内联清派生表",
        )
        _add_scar(
            "s_same",
            "2026-12-01T10:20:00Z",
            "src/mr_mem_aml/truespan/purge.py 同场踩坑三：顺序颠倒",
            "证伪 src/mr_mem_aml/truespan/purge.py 同场踩坑三：先清再 truncate",
        )

        s1 = svc.sleep({"discover_inspirations": False, "discover_tree_sops": True})
        assert s1["tree_sop_report"]["discovered_sops"] == 1
        assert s1["tree_sop_report"]["ratchet_candidates"] == 0
        sop1 = svc.get_project_tree_store().load_sops(stable_key="pt_work_mr_mem")[0]
        assert sop1.recurrence_count == 1
        assert sop1.ratchet_candidate is False
        assert sop1.revision_num == 1

        # Idempotent repeat sleep without new scars does NOT bump revision_num
        s1_rep = svc.sleep({"discover_inspirations": False, "discover_tree_sops": True})
        assert s1_rep["tree_sop_report"]["discovered_sops"] == 0

        # 2 new independent sessions -> independent_support=3 -> Pareto CONVERGED + rev 2
        _add_scar(
            "s_ind2",
            "2026-12-02T10:00:00Z",
            "src/mr_mem_aml/truespan/purge.py 独立场次踩坑四：漏清 trimmed",
            "证伪 src/mr_mem_aml/truespan/purge.py 独立场次踩坑四：补齐 trimmed 清理",
        )
        _add_scar(
            "s_ind3",
            "2026-12-03T10:00:00Z",
            "src/mr_mem_aml/truespan/purge.py 独立场次踩坑五：未更新索引",
            "证伪 src/mr_mem_aml/truespan/purge.py 独立场次踩坑五：同步重建索引",
        )
        s2 = svc.sleep({"discover_inspirations": False, "discover_tree_sops": True})
        assert s2["tree_sop_report"]["ratchet_candidates"] == 1
        sop2 = svc.get_project_tree_store().load_sops(stable_key="pt_work_mr_mem")[0]
        assert sop2.sop_id == sop1.sop_id
        assert sop2.recurrence_count == 3
        assert sop2.ratchet_candidate is True
        assert sop2.revision_num == 2
        assert sop2.parent_sop_sha256 != ""

        # Active contradiction against guard SB -> contradiction_pressure>=1 -> demotes ratchet
        svc.add(
            {
                "user_id": "u_p05",
                "scope": "work:mr-mem",
                "session_id": "s_contra",
                "messages": [
                    {
                        "role": "user",
                        "timestamp": "2026-12-04T10:00:00Z",
                        "content": "src/mr_mem_aml/truespan/purge.py 质疑旧守卫会拖慢归档吞吐",
                    }
                ],
                "contradicts": [g1],
            }
        )
        s3 = svc.sleep({"discover_inspirations": False, "discover_tree_sops": True})
        assert s3["tree_sop_report"]["ratchet_candidates"] == 0
        sop3 = svc.get_project_tree_store().load_sops(stable_key="pt_work_mr_mem")[0]
        assert sop3.ratchet_candidate is False
    finally:
        svc.close()


def test_p05_lce_b1_m4_prompt_unknown_rebuild_gate_and_purge_receipt(tmp_path: Path) -> None:
    """P0.5: B1+M4->B2 prompt, Semantic UNKNOWN, PR #59 rebuild_in_progress gate, purge receipt."""
    from mr_mem_aml.truespan.tree_store import (
        build_tree_scar_sop_prompt,
        parse_tree_scar_sop_response,
    )

    prev = ModuleSOP(
        sop_id="SOP_1",
        sop_sha256="sha_1",
        stable_key="pt_work_mr_mem",
        module_glob="purge.py",
        trigger_condition="editing purge.py",
        anti_pattern="old bug",
        required_guard="old guard",
        revision_num=1,
    )
    draft = ModuleSOP(
        sop_id="SOP_1",
        sop_sha256="sha_1",
        stable_key="pt_work_mr_mem",
        module_glob="purge.py",
        trigger_condition="editing purge.py",
        anti_pattern="old + new bug",
        required_guard="new guard",
        revision_num=2,
        parent_sop_sha256="parent_sha",
    )
    scar = ScarRecord(
        scar_id="sc1",
        kind="contradicted",
        falsified_sb_id="N1",
        refuting_sb_ids=("N2",),
        stretch_id=None,
        module_ids=("purge.py",),
        rupture_summary="leak",
        guard_summary="zero bytes",
    )
    prompt = build_tree_scar_sop_prompt(draft, [scar], previous_sop=prev)
    assert "Previous Accepted SOP (B1 rev=1)" in prompt
    assert parse_tree_scar_sop_response("UNKNOWN", draft) is None
    assert parse_tree_scar_sop_response('{"status": "UNKNOWN"}', draft) is None
    assert parse_tree_scar_sop_response("USE_DRAFT", draft) == draft

    svc = TrueSpanV41Service(
        sqlite_path=tmp_path / "p05_gate_receipt.sqlite",
        compile_profile="work",
        encode_fn=_enc,
        vector_dim=256,
        compile_fn=None,
        sleep_llm_fn=None,
    )
    try:
        r1 = svc.add(
            {
                "user_id": "u_gate",
                "scope": "work:mr-mem",
                "session_id": "s_g1",
                "messages": [
                    {
                        "role": "user",
                        "timestamp": "2026-12-01T10:00:00Z",
                        "content": "src/mr_mem_aml/truespan/purge.py 踩坑一：删行漏清缓存",
                    }
                ],
            }
        )
        svc.add(
            {
                "user_id": "u_gate",
                "scope": "work:mr-mem",
                "session_id": "s_g1",
                "messages": [
                    {
                        "role": "user",
                        "timestamp": "2026-12-01T10:10:00Z",
                        "content": "证伪 src/mr_mem_aml/truespan/purge.py 踩坑一：必须清缓存",
                    }
                ],
                "contradicts": [r1["touched_ids"][0]],
            }
        )
        r3 = svc.add(
            {
                "user_id": "u_gate",
                "scope": "work:mr-mem",
                "session_id": "s_g2",
                "messages": [
                    {
                        "role": "user",
                        "timestamp": "2026-12-02T10:00:00Z",
                        "content": "src/mr_mem_aml/truespan/purge.py 踩坑二：漏清派生表",
                    }
                ],
            }
        )
        svc.add(
            {
                "user_id": "u_gate",
                "scope": "work:mr-mem",
                "session_id": "s_g2",
                "messages": [
                    {
                        "role": "user",
                        "timestamp": "2026-12-02T10:10:00Z",
                        "content": "证伪 src/mr_mem_aml/truespan/purge.py 踩坑二：事务内联清理",
                    }
                ],
                "contradicts": [r3["touched_ids"][0]],
            }
        )

        # Sleep prepare + commit UNKNOWN -> 0 committed, 1 unknown_sops
        prep = svc.sleep_prepare(
            {"discover_inspirations": False, "discover_tree_sops": True, "run_phase1": True}
        )
        assert prep["stage"] == "tree_scar_sop" and len(prep["tasks"]) == 1
        tid = prep["tasks"][0]["task_id"]
        comm = svc.sleep_commit(
            {"job_id": prep["job_id"], "results": [{"task_id": tid, "output": "UNKNOWN"}]}
        )
        assert comm["committed_sops"] == 0
        assert comm["unknown_sops"] == 1
        assert svc.get_project_tree_store().load_sops() == []

        # LCE PR #59 crash gate: dirty rebuild_in_progress forces full rebuild & clears flag
        f1 = svc.get_or_build_project_forest(profile_mode="work")
        ts = svc.get_project_tree_store()
        assert ts.is_rebuild_in_progress() is False
        ts.set_rebuild_in_progress(True)
        assert ts.is_rebuild_in_progress() is True
        f2 = svc.get_or_build_project_forest(profile_mode="work")
        assert f2 is not f1
        assert ts.is_rebuild_in_progress() is False

        # Unified invalidation_receipt on purge()
        p_res = svc.purge({"user_id": "u_gate", "span_ids": [r1["span_ids"][0]]})
        receipt = p_res["invalidation_receipt"]
        assert receipt["purged_sbs"] == 1
        assert set(receipt.keys()) == {
            "purged_sbs",
            "trimmed_sbs",
            "dirtied_tree_nodes",
            "purged_tree_sops",
            "invalidated_inspirations",
        }
    finally:
        svc.close()


def test_p1_unlabeled_surface3_live_wiring_work_profile_and_macro_sops(tmp_path: Path) -> None:
    """P1: live unlabeled Surface-3 overlay, work-profile macro_overview with SOPs/scars,
    and MCP memory_sleep optional flags."""
    from mr_mem.mcp_server import MrMemMcpServer, _TrueSpanV41EmbeddedBackend

    svc = TrueSpanV41Service(
        sqlite_path=tmp_path / "p1_wiring.sqlite",
        compile_profile="work",
        encode_fn=_enc,
        vector_dim=256,
        compile_fn=None,
        sleep_llm_fn=None,
    )
    try:
        # 4 distinct-session recurring unlabeled cron incidents (0 facets)
        for i in range(1, 5):
            svc.add(
                {
                    "user_id": "u_p1",
                    "scope": "work:mr-mem",
                    "session_id": f"s_cron_{i}",
                    "messages": [
                        {
                            "role": "user",
                            "timestamp": f"2026-12-0{i}T09:00:00Z",
                            "content": (
                                f"定时任务 cron 调度批次_{i} 执行失败并触发超时告警需要排查重试"
                            ),
                        }
                    ],
                }
            )
        # 2 distinct-session scars on purge.py to induce an SOP
        for idx in (1, 2):
            rw = svc.add(
                {
                    "user_id": "u_p1",
                    "scope": "work:mr-mem",
                    "session_id": f"s_sc_{idx}",
                    "messages": [
                        {
                            "role": "user",
                            "timestamp": f"2026-12-1{idx}T10:00:00Z",
                            "content": (
                                f"src/mr_mem_aml/truespan/purge.py 踩坑_{idx}：删除遗留残影"
                            ),
                        }
                    ],
                }
            )
            svc.add(
                {
                    "user_id": "u_p1",
                    "scope": "work:mr-mem",
                    "session_id": f"s_sc_{idx}",
                    "messages": [
                        {
                            "role": "user",
                            "timestamp": f"2026-12-1{idx}T10:15:00Z",
                            "content": (
                                f"证伪 src/mr_mem_aml/truespan/purge.py 踩坑_{idx}：必须先清树表"
                            ),
                        }
                    ],
                    "contradicts": [rw["touched_ids"][0]],
                }
            )

        svc.sleep({"discover_inspirations": False, "discover_tree_sops": True})
        assert hasattr(svc.runtime, "_cached_stage_d_directed_edges")

        res = svc.search(
            {
                "user_id": "u_p1",
                "scope": "work:mr-mem",
                "query": "定时任务 cron 调度失败排查",
                "overview_mode": "always",
            }
        )
        # Unlabeled Surface-3 overlay populated live readout without raw facets
        ro = svc.runtime.readout()
        assert getattr(ro, "_unlabeled_s3_gen", -1) == svc._store_gen
        mo = res["macro_overview"]
        assert any(t["stable_key"] == "pt_work_mr_mem" for t in mo["trees"])
        assert all("scar_count" in t and "contract_count" in t for t in mo["trees"])
        assert len(mo.get("sops", [])) == 1

        exp = svc.export_timeline({"user_id": "u_p1", "scope": "work:mr-mem"})
        assert any(t["stable_key"] == "pt_work_mr_mem" for t in exp["project_trees"])
    finally:
        svc.close()

    # MCP memory_sleep forwards optional flags while keeping exact 6 default tool names
    mcp_db = tmp_path / "p1_mcp_sleep.sqlite"
    backend = _TrueSpanV41EmbeddedBackend(sqlite_path=str(mcp_db), compile_profile="work")
    try:
        mcp = MrMemMcpServer(backend, user_id="u_mcp")
        assert [t["name"] for t in mcp._tool_definitions()] == [
            "memory_add",
            "memory_search",
            "memory_sleep",
            "memory_status",
            "memory_session_search",
            "memory_tree",
        ]
        sl = mcp._call_tool(
            "memory_sleep",
            {
                "discover_inspirations": True,
                "inspiration_mode": "daydream",
                "discover_tree_sops": True,
                "offline_structural_sleep": True,
            },
        )
        assert sl["status"] == "ok"
        assert sl["inspiration_report"]["mode"] == "daydream"
    finally:
        backend.close()


def test_project_tree_v2_module_loc_ratchet() -> None:
    """Anti-entropy LOC ratchet: every active TrueSpan module has a tight monotonic ceiling."""
    truespan_dir = Path(__file__).resolve().parents[1] / "src" / "mr_mem_aml" / "truespan"
    budgets = {
        "__init__.py": 226,
        "_utils.py": 184,
        "bitemporal_a4r.py": 985,
        "body_proposal.py": 1612,
        "cognition_compiler.py": 1068,
        "cognition_readout.py": 975,
        "cognition_store.py": 1240,
        "colocated_redaction.py": 420,
        "compiler_backends.py": 1019,
        "consensus_pool.py": 805,
        "consensus_store.py": 1915,
        "contract.py": 1358,
        "decision_filter.py": 819,
        "defer_compile.py": 1005,
        "engine.py": 2200,
        "epistemic_classifier.py": 1005,
        "epistemic_store.py": 870,
        "inspiration_store.py": 980,
        "inspiration_trigger.py": 1986,
        "line_projection.py": 920,
        "memory_metabolism.py": 870,
        "metabolism_store.py": 705,
        "migration.py": 1191,
        "options.py": 198,
        "project_tree.py": 957,
        "providers.py": 736,
        "purge.py": 860,
        "read_queries.py": 1752,
        "readout_recovery.py": 340,
        "runtime_modes.py": 1489,
        "security.py": 1775,
        "segmenter.py": 453,
        "semantic_frame.py": 880,
        "service.py": 1560,
        "service_compile.py": 425,
        "service_consolidation.py": 350,
        "service_guards.py": 719,
        "service_ingest.py": 762,
        "session_search.py": 1240,
        "sleep_protocol.py": 1572,
        "storage_sqlite.py": 1930,
        "stretch.py": 2863,
        "surface3_cohorts.py": 983,
        "tenant_pool.py": 1270,
        "thread_modes.py": 845,
        "timeline_export.py": 615,
        "tree_anchors.py": 955,
        "tree_mount.py": 693,
        "tree_slots.py": 490,
        "tree_store.py": 990,
    }
    actual = {p.name for p in truespan_dir.glob("*.py")}
    assert actual == set(budgets), f"Unbudgeted/missing truespan modules: {actual ^ set(budgets)}"
    for fname, ceiling in budgets.items():
        lines = (truespan_dir / fname).read_text(encoding="utf-8").splitlines()
        assert len(lines) <= ceiling, f"{fname} grew to {len(lines)} LOC (ceiling <= {ceiling})"
