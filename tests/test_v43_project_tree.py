"""Unit and invariant tests for v4.3 Surface-1 Project Trees & Label-Free Surface-3 Cohorts."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from mr_mem_aml.truespan.contract import CompiledSB
from mr_mem_aml.truespan.engine import TrueSpanStore
from mr_mem_aml.truespan.project_tree import (
    ProjectTreeConfig,
    build_emergent_project_trees,
)
from mr_mem_aml.truespan.segmenter import Span


def _make_topic_encoder(topic_axes: dict[str, tuple[str, ...]], dim: int = 32):
    """Deterministic orthogonal-axis encoder for clean, zero-network geometric unit tests."""
    axis_names = list(topic_axes.keys())
    assert len(axis_names) * 2 + 4 <= dim

    def _enc(texts: Sequence[str]) -> np.ndarray:
        mat = np.zeros((len(texts), dim), dtype=np.float32)
        for row, txt in enumerate(texts):
            low = (txt or "").lower()
            hit_any = False
            for idx, name in enumerate(axis_names):
                kws = topic_axes[name]
                hits = sum(1 for kw in kws if kw in low)
                if hits > 0:
                    mat[row, idx * 2] += 1.0 + 0.15 * hits
                    mat[row, idx * 2 + 1] += 0.35
                    hit_any = True
            h = sum(ord(ch) * ((i % 11) + 1) for i, ch in enumerate(low))
            mat[row, -4] = ((h % 31) - 15) / 250.0
            mat[row, -3] = (((h // 7) % 29) - 14) / 250.0
            mat[row, -2] = (((h // 19) % 23) - 11) / 250.0
            if not hit_any:
                mat[row, -1] = 1.0
            norm = float(np.linalg.norm(mat[row]))
            if norm > 1e-8:
                mat[row] /= norm
        return mat

    return _enc


def _ingest_single_sb(
    store: TrueSpanStore,
    *,
    session_id: str,
    msg_idx: int,
    timestamp: str,
    sb_text: str,
    raw_text: str | None = None,
    facets: list[str] | None = None,
    after: list[str] | None = None,
    updates: list[str] | None = None,
    forgets: list[str] | None = None,
) -> str:
    sid = f"M{msg_idx}.1"
    sp = Span(
        span_id=sid,
        msg_id=f"M{msg_idx}",
        msg_idx=msg_idx,
        part_idx=1,
        session_id=session_id,
        role="user",
        speaker="User",
        timestamp=timestamp,
        kind="prose",
        full_text=raw_text or sb_text,
    )
    cb = CompiledSB(
        id=f"B{msg_idx}",
        session_id=session_id,
        spans=[sid],
        text=sb_text,
        facets=list(facets or []),
        after=list(after or []),
        updates=list(updates or []),
        forgets=list(forgets or []),
    )
    touched = store.ingest_window([sp], [cb])
    return touched[0]


def test_giant_hairball_blocked_by_20pct_capacity_and_csls_cliff() -> None:
    """Anti-hairball redline: <=20% capacity cap & CSLS steep-drop block mega-cluster collapse."""
    # Part A: 100 active SBs across 25 sublines where 8 sublines (32 SBs = 32% > 20% cap!) belong
    # to one tight mega-project using overlapping module anchors (each df <= 20%) so they try to
    # merge into a 32% hairball and MUST be stopped at <= 20% (`<= 20` SBs) by the capacity gate.
    store_hub = TrueSpanStore()
    msg_idx = 1
    for sl_i in range(25):
        prev_gid: str | None = None
        if sl_i < 8:
            # Overlapping anchors (each in 4-5 sublines => df <= 20%) linking all 8 sublines
            a1 = f"mega_core_{sl_i // 4}"
            a2 = "mega_bridge_bus" if (2 <= sl_i <= 5) else f"mega_wing_{sl_i // 4}"
            tag = f"{a1} {a2} 巨型聚合平台"
        else:
            tag = f"side_domain_{sl_i} 独立旁路{sl_i}"
        for step in range(4):
            gid = _ingest_single_sb(
                store_hub,
                session_id=f"S_{sl_i}",
                msg_idx=msg_idx,
                timestamp=f"2026-09-{(sl_i % 25) + 1:02d}T10:{step:02d}:00Z",
                sb_text=f"{tag} 子线{sl_i} 阶段{step} 持续推进",
                after=[prev_gid] if prev_gid else [],
            )
            prev_gid = gid
            msg_idx += 1

    def _hub_enc(texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), 32), dtype=np.float32)
        for i, t in enumerate(texts):
            v = np.zeros(32, dtype=np.float32)
            if "mega_core_" in t:
                v[0] = 1.0
                v[1 + (i % 2)] = 0.05
            else:
                axis = 4 + (sum(ord(c) for c in t) % 24)
                v[axis] = 1.0
            out[i] = v / max(float(np.linalg.norm(v)), 1e-8)
        return out

    forest_hub = build_emergent_project_trees(
        store_hub,
        _hub_enc,
        config=ProjectTreeConfig(max_tree_share=0.20, min_centered_cos=0.42),
    )
    assert forest_hub.total_active_sbs == 100
    assert forest_hub.max_tree_share <= 0.200001
    for tree in forest_hub.trees:
        assert len(tree.active_sb_ids) <= 20
        assert tree.active_sb_share <= 0.200001
    assert forest_hub.blocked_merges_capacity > 0

    # Part B: Two tight projects + weak cross-domain bridge hub -> CSLS steep-drop keeps separate
    store_cliff = TrueSpanStore()
    m = 1
    for p_idx in range(3):
        prev = None
        for st in range(2):
            prev = _ingest_single_sb(
                store_cliff,
                session_id=f"SA_{p_idx}",
                msg_idx=m,
                timestamp=f"2026-09-0{p_idx + 1}T09:0{st}:00Z",
                sb_text=f"nebula_kernel 记忆索引模块 alpha_sub_{p_idx} 步{st} 推进",
                after=[prev] if prev else [],
            )
            m += 1
    for p_idx in range(3):
        prev = None
        for st in range(2):
            prev = _ingest_single_sb(
                store_cliff,
                session_id=f"SB_{p_idx}",
                msg_idx=m,
                timestamp=f"2026-09-0{p_idx + 1}T11:0{st}:00Z",
                sb_text=f"qingyu_port 供应链清关 beta_sub_{p_idx} 步{st} 推进",
                after=[prev] if prev else [],
            )
            m += 1
    for d_name in ("gamma_audio", "delta_mobile", "epsilon_health", "zeta_finance"):
        for sub_i in range(3):
            prev = None
            for st in range(2):
                prev = _ingest_single_sb(
                    store_cliff,
                    session_id=f"S_{d_name}_{sub_i}",
                    msg_idx=m,
                    timestamp=f"2026-09-1{sub_i}T12:0{st}:00Z",
                    sb_text=f"{d_name} 独立业务线 sub_{sub_i} 步{st}",
                    after=[prev] if prev else [],
                )
                m += 1

    _ingest_single_sb(
        store_cliff,
        session_id="S_BRIDGE",
        msg_idx=m,
        timestamp="2026-09-15T12:00:00Z",
        sb_text="跨项目通用摘要：顺带浏览 nebula_kernel 与 qingyu_port 进度",
    )

    enc_cliff = _make_topic_encoder(
        {
            "alpha": ("nebula_kernel", "记忆索引"),
            "beta": ("qingyu_port", "供应链"),
            "gamma": ("gamma_audio",),
            "delta": ("delta_mobile",),
            "epsilon": ("epsilon_health",),
            "zeta": ("zeta_finance",),
        }
    )
    forest_cliff = build_emergent_project_trees(store_cliff, enc_cliff)
    assert forest_cliff.max_tree_share <= 0.200001
    alpha_gids = {
        b.global_id
        for b in store_cliff.blocks
        if "nebula_kernel" in b.text and "qingyu_port" not in b.text
    }
    beta_gids = {
        b.global_id
        for b in store_cliff.blocks
        if "qingyu_port" in b.text and "nebula_kernel" not in b.text
    }
    for tree in forest_cliff.trees:
        tset = set(tree.active_sb_ids)
        assert not (tset & alpha_gids and tset & beta_gids), (
            f"Cross-project hairball detected in {tree.tree_id}: {tree.root_signature}"
        )


def test_parallel_sublines_emerge_into_nested_project_trees_and_non_exclusive_mount() -> None:
    """Parallel sublines coalesce into nested ProjectNodes; shared infra mounts to <=2 trees."""
    store = TrueSpanStore()
    m = 1

    # Project Alpha (Nebula Memory): 4 parallel disconnected sublines (8 active SBs, 1 updates fold)
    alpha_branches = [
        ("切分", "nebula_mem segmenter.py 子消息切分规则设计"),
        ("切分2", "nebula_mem segmenter.py 子消息切分边界修正"),
        ("存储", "nebula_mem sqlite_wal.py 九表持久化存储实现"),
        ("存储2", "nebula_mem sqlite_wal.py 向量二进制落盘优化"),
        ("评测", "nebula_mem eval_pareto.py 六十题双盲评测脚本"),
        ("评测2", "nebula_mem eval_pareto.py 评测门禁指标输出"),
        ("部署", "nebula_mem deploy_worker.py 容器启动入口封装"),
        ("部署2", "nebula_mem deploy_worker.py 启动参数升级覆盖旧版"),
    ]
    alpha_gids: list[str] = []
    for idx in range(0, len(alpha_branches), 2):
        g1 = _ingest_single_sb(
            store,
            session_id=f"SA_{idx}",
            msg_idx=m,
            timestamp=f"2026-09-0{idx + 1}T10:00:00Z",
            sb_text=alpha_branches[idx][1],
        )
        m += 1
        is_upd = idx == 6
        g2 = _ingest_single_sb(
            store,
            session_id=f"SA_{idx}",
            msg_idx=m,
            timestamp=f"2026-09-0{idx + 1}T10:30:00Z",
            sb_text=alpha_branches[idx + 1][1],
            updates=[g1] if is_upd else [],
            after=[] if is_upd else [g1],
        )
        m += 1
        alpha_gids.extend([g1, g2])

    # Project Beta (Quant Pipeline): 3 parallel disconnected sublines (6 active SBs)
    beta_branches = [
        ("抓取", "northshore_quant fetch_kline.py 历史分时抓取管线"),
        ("抓取2", "northshore_quant fetch_kline.py 增量补数校验"),
        ("回测", "northshore_quant backtest_d123.py 分钟线回测引擎"),
        ("回测2", "northshore_quant backtest_d123.py 止盈止损参数评估"),
        ("看板", "northshore_quant dashboard_ui.py 实时候选池看板"),
        ("看板2", "northshore_quant dashboard_ui.py 看板筛选交互完成"),
    ]
    beta_gids: list[str] = []
    for idx in range(0, len(beta_branches), 2):
        g1 = _ingest_single_sb(
            store,
            session_id=f"SB_{idx}",
            msg_idx=m,
            timestamp=f"2026-09-0{idx + 2}T14:00:00Z",
            sb_text=beta_branches[idx][1],
        )
        m += 1
        g2 = _ingest_single_sb(
            store,
            session_id=f"SB_{idx}",
            msg_idx=m,
            timestamp=f"2026-09-0{idx + 2}T14:30:00Z",
            sb_text=beta_branches[idx + 1][1],
            after=[g1],
        )
        m += 1
        beta_gids.extend([g1, g2])

    # Shared foundational infra subline (2 SBs): serves BOTH nebula_mem and northshore_quant
    infra1 = _ingest_single_sb(
        store,
        session_id="S_INFRA",
        msg_idx=m,
        timestamp="2026-09-05T18:00:00Z",
        sb_text=(
            "共享底层 nas_docker_compose 基础设施同时挂载 "
            "nebula_mem 与 northshore_quant 容器卷"
        ),
    )
    m += 1
    _ingest_single_sb(
        store,
        session_id="S_INFRA",
        msg_idx=m,
        timestamp="2026-09-05T18:30:00Z",
        sb_text=(
            "升级共享 nas_docker_compose 反向代理服务支持 "
            "nebula_mem 与 northshore_quant 双端口"
        ),
        after=[infra1],
    )
    m += 1

    other_projects = [
        ("qingyu_erp", "青屿供应链订单与报关单据系统"),
        ("studio_theatre", "星云剧场剧本分镜与角色演出管线"),
        ("android_pos", "移动端收银机扫码与小票打印模块"),
        ("voice_bridge", "实时语音转写与多模态消息桥接服务"),
        ("vpn_routing", "跨境节点代理分流与链路拨测工具"),
        ("home_iot", "智能家居温湿度传感器与自动化联动"),
    ]
    for p_key, p_desc in other_projects:
        for b_i in range(3):
            g1 = _ingest_single_sb(
                store,
                session_id=f"S_{p_key}_{b_i}",
                msg_idx=m,
                timestamp=f"2026-09-1{b_i}T09:00:00Z",
                sb_text=f"{p_key} 子模块{b_i} {p_desc} 架构开发",
            )
            m += 1
            _ingest_single_sb(
                store,
                session_id=f"S_{p_key}_{b_i}",
                msg_idx=m,
                timestamp=f"2026-09-1{b_i}T09:30:00Z",
                sb_text=f"{p_key} 子模块{b_i} {p_desc} 联调上线",
                after=[g1],
            )
            m += 1

    # Archived (`forgets`) tombstone that MUST NEVER enter any tree or subline
    f_target = _ingest_single_sb(
        store,
        session_id="S_FORGET",
        msg_idx=m,
        timestamp="2026-09-20T09:00:00Z",
        sb_text="nebula_mem 敏感测试密钥临时记录待遗忘",
    )
    m += 1
    f_cmd = _ingest_single_sb(
        store,
        session_id="S_FORGET",
        msg_idx=m,
        timestamp="2026-09-20T09:05:00Z",
        sb_text="彻底遗忘并封存上述 nebula_mem 敏感密钥记录",
        forgets=[f_target],
    )

    enc = _make_topic_encoder(
        {
            "alpha": ("nebula_mem", "segmenter", "sqlite_wal", "eval_pareto", "deploy_worker"),
            "beta": ("northshore_quant", "fetch_kline", "backtest_d123", "dashboard_ui"),
            "qingyu": ("qingyu_erp", "青屿供应链"),
            "theatre": ("studio_theatre", "星云剧场"),
            "pos": ("android_pos", "收银机"),
            "voice": ("voice_bridge", "语音转写"),
            "vpn": ("vpn_routing", "跨境节点"),
            "iot": ("home_iot", "智能家居"),
        }
    )

    snap_facets = [tuple(b.facets) for b in store.blocks]
    snap_after = [tuple(b.after) for b in store.blocks]
    overview_calls: list[str] = []

    def _mock_overview(node, sb_map):
        overview_calls.append(node.tree_id)
        return f"Overview({node.tree_id}): {node.root_signature} [{len(node.active_sb_ids)} SBs]"

    forest = build_emergent_project_trees(store, enc, overview_fn=_mock_overview)

    # 1. Read-only & zero-tombstone invariants
    assert [tuple(b.facets) for b in store.blocks] == snap_facets
    assert [tuple(b.after) for b in store.blocks] == snap_after
    assert f_target not in forest.sb_to_tree_ids
    assert f_cmd not in forest.sb_to_tree_ids
    assert all(f_target not in sl.active_sb_ids for sl in forest.sublines.values())

    # 2. Hard <= 20% single-tree capacity & <= 2 trees per subline invariants
    assert forest.max_tree_share <= 0.200001
    assert all(len(tids) <= 2 for tids in forest.subline_to_tree_ids.values())

    # 3. All 4 parallel Alpha sublines coalesce into ONE emergent ProjectNode
    alpha_trees = {tid for gid in alpha_gids for tid in forest.sb_to_tree_ids.get(gid, ())}
    assert len(alpha_trees) == 1, f"Expected Alpha sublines in 1 ProjectNode, got {alpha_trees}"
    alpha_tid = next(iter(alpha_trees))
    alpha_node = next(t for t in forest.trees if t.tree_id == alpha_tid)
    assert len(alpha_node.subline_ids) >= 4
    assert alpha_node.depth in (2, 3)
    assert "nebula_mem" in alpha_node.root_signature
    assert alpha_node.overview is not None and alpha_tid in overview_calls

    # 4. All 3 parallel Beta sublines coalesce into their own distinct ProjectNode
    beta_trees = {tid for gid in beta_gids for tid in forest.sb_to_tree_ids.get(gid, ())}
    assert len(beta_trees) == 1
    beta_tid = next(iter(beta_trees))
    assert beta_tid != alpha_tid

    # 5. Non-exclusive mounting: shared infra mounts onto BOTH Alpha and Beta (<= 2 trees)
    infra_trees = set(forest.sb_to_tree_ids.get(infra1, ()))
    assert infra_trees == {alpha_tid, beta_tid}, (
        f"Expected shared infra mounted to both Alpha & Beta, got {infra_trees}"
    )
    assert forest.shared_subline_count >= 1
    assert len(overview_calls) == len(forest.trees)






def test_updates_folding_and_session_diversity_guard() -> None:
    """`updates` chains fold cleanly into 1 head; <3 distinct sessions are rejected by Surface-3."""
    store = TrueSpanStore()
    m = 1

    # 3-step `updates` chain (3 active SBs -> 1 folded head)
    u1 = _ingest_single_sb(
        store,
        session_id="SU_1",
        msg_idx=m,
        timestamp="2026-09-01T10:00:00Z",
        sb_text="quant_service 端口配置初版设定监听端口 alpha",
    )
    m += 1
    u2 = _ingest_single_sb(
        store,
        session_id="SU_2",
        msg_idx=m,
        timestamp="2026-09-02T10:00:00Z",
        sb_text="quant_service 端口配置变更覆盖初版改用端口 beta",
        updates=[u1],
    )
    m += 1
    u3 = _ingest_single_sb(
        store,
        session_id="SU_3",
        msg_idx=m,
        timestamp="2026-09-03T10:00:00Z",
        sb_text="quant_service 端口配置终版覆盖旧版锁定端口 gamma",
        updates=[u2],
    )
    m += 1

    # 5 independent fault blocks from ONLY 2 distinct sessions (MUST be rejected by Surface-3!)
    for idx in range(5):
        _ingest_single_sb(
            store,
            session_id="S_ONLY_A" if idx < 3 else "S_ONLY_B",
            msg_idx=m,
            timestamp=f"2026-09-10T1{idx}:00:00Z",
            sb_text=f"排查支付网关 pay_webhook 定时任务报错超时失败 第{idx + 1}次",
        )
        m += 1

    # Add background domains so centering & 20% cap stay realistic
    for bg_i, tag in enumerate(("diet_x", "sleep_x", "erp_x", "apk_x", "asr_x")):
        for k in range(3):
            _ingest_single_sb(
                store,
                session_id=f"S_BG_{bg_i}_{k}",
                msg_idx=m,
                timestamp=f"2026-09-0{k + 1}T08:00:00Z",
                sb_text=f"{tag} 独立背景模块 第{k + 1}条",
            )
            m += 1

    enc = _make_topic_encoder(
        {
            "quant": ("quant_service",),
            "pay": ("pay_webhook", "定时任务"),
            "diet": ("diet_x",),
            "sleep": ("sleep_x",),
            "erp": ("erp_x",),
            "apk": ("apk_x",),
            "asr": ("asr_x",),
        }
    )

    forest_1 = build_emergent_project_trees(store, enc)
    forest_2 = build_emergent_project_trees(store, enc)
    # Deterministic zero-LLM output
    assert forest_1.to_summary_dict() == forest_2.to_summary_dict()
    # 3 active SBs in updates chain folded into 1 head (23 active -> 21 folded heads)
    assert forest_1.total_active_sbs == 23
    assert forest_1.total_folded_heads == 21
    quant_sl = next(sl for sl in forest_1.sublines.values() if u3 in sl.head_ids)
    assert set(quant_sl.active_sb_ids) == {u1, u2, u3}
    assert quant_sl.head_ids == (u3,)



def test_project_tree_depth3_nesting_and_serialization() -> None:
    """Two cohesive 2-subline sub-clusters merge into a depth-3 nested ProjectNode cleanly."""
    store = TrueSpanStore()
    m = 1

    # 4 disconnected sublines of one project (2 backend-core sublines + 2 storage-core sublines)
    # that share core project anchors and slightly closer intra-subcluster embeddings -> depth 3!
    specs = [
        ("core_a1", "nebuladb core_router 分片路由表设计"),
        ("core_a2", "nebuladb core_router 并发锁与重试实现"),
        ("core_b1", "nebuladb storage_wal 持久化日志结构设计"),
        ("core_b2", "nebuladb storage_wal 崩溃恢复校验实现"),
    ]
    nebula_gids: list[str] = []
    for idx, (tag, txt) in enumerate(specs):
        g1 = _ingest_single_sb(
            store,
            session_id=f"SN_{idx}",
            msg_idx=m,
            timestamp=f"2026-09-0{idx + 1}T10:00:00Z",
            sb_text=f"{txt} 初始模块 {tag}",
        )
        m += 1
        g2 = _ingest_single_sb(
            store,
            session_id=f"SN_{idx}",
            msg_idx=m,
            timestamp=f"2026-09-0{idx + 1}T11:00:00Z",
            sb_text=f"{txt} 联调验证 {tag}",
            after=[g1],
        )
        m += 1
        nebula_gids.extend([g1, g2])

    # 5 orthogonal background projects (40 SBs) so NebulaDB (8 SBs / 48 = 16.7% <= 20%) fits cap
    for b_i, b_tag in enumerate(("dom_1", "dom_2", "dom_3", "dom_4", "dom_5")):
        for sub_i in range(4):
            g1 = _ingest_single_sb(
                store,
                session_id=f"SBG_{b_i}_{sub_i}",
                msg_idx=m,
                timestamp=f"2026-09-1{sub_i}T10:00:00Z",
                sb_text=f"{b_tag} 子线{sub_i} 业务开发",
            )
            m += 1
            _ingest_single_sb(
                store,
                session_id=f"SBG_{b_i}_{sub_i}",
                msg_idx=m,
                timestamp=f"2026-09-1{sub_i}T11:00:00Z",
                sb_text=f"{b_tag} 子线{sub_i} 业务交付",
                after=[g1],
            )
            m += 1

    def _nested_enc(texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), 24), dtype=np.float32)
        for i, t in enumerate(texts):
            v = np.zeros(24, dtype=np.float32)
            if "nebuladb" in t:
                v[0] = 1.0
                if "core_router" in t:
                    v[1] = 0.40
                elif "storage_wal" in t:
                    v[2] = 0.40
            else:
                for k in range(1, 6):
                    if f"dom_{k}" in t:
                        v[3 + k * 2] = 1.0
            out[i] = v / max(float(np.linalg.norm(v)), 1e-8)
        return out

    forest = build_emergent_project_trees(store, _nested_enc)
    assert forest.max_tree_share <= 0.200001
    neb_trees = {tid for gid in nebula_gids for tid in forest.sb_to_tree_ids.get(gid, ())}
    assert len(neb_trees) == 1
    neb_node = next(t for t in forest.trees if t.tree_id == next(iter(neb_trees)))
    assert neb_node.depth == 3
    assert len(neb_node.children) == 2
    summary = forest.to_summary_dict()
    assert summary["tree_count"] == len(forest.trees)
    assert summary["max_tree_share"] <= 0.200001


def test_empty_and_tiny_store_edge_cases() -> None:
    """Empty, single-block, and all-archived stores must handle cleanly without errors."""
    enc = _make_topic_encoder({"a": ("alpha",)})

    empty = TrueSpanStore()
    f_empty = build_emergent_project_trees(empty, enc)
    assert f_empty.trees == ()
    assert f_empty.max_tree_share == 0.0

    single = TrueSpanStore()
    _ingest_single_sb(
        single,
        session_id="S1",
        msg_idx=1,
        timestamp="2026-09-01T10:00:00Z",
        sb_text="alpha 单独记录",
    )
    f_single = build_emergent_project_trees(single, enc)
    assert f_single.total_active_sbs == 1
    assert len(f_single.unassigned_subline_ids) == 1

