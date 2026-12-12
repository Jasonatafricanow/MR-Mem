"""Unit and invariant tests for v4.3 Surface-1 Project Trees & Label-Free Surface-3 Cohorts."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from mr_mem_aml.truespan.contract import CompiledSB
from mr_mem_aml.truespan.engine import TrueSpanReadout, TrueSpanStore
from mr_mem_aml.truespan.project_tree import (
    ProjectTreeConfig,
    Surface3DiscoveryConfig,
    build_emergent_project_trees,
    classify_domain_surface_orthogonality,
    discover_unlabeled_surface3_cohorts,
    merge_surface3_groups,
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


def test_surface1_vs_surface3_orthogonality_routing() -> None:
    """Unlinked module progression -> Surface-1; independent recurring incidents -> Surface-3."""
    store = TrueSpanStore()
    m = 1

    # Group A: Unlinked upstream/downstream module progression (NO after/updates, 4 sessions)
    grp_a = [
        _ingest_single_sb(
            store,
            session_id="SA_1",
            msg_idx=m,
            timestamp="2026-09-01T10:00:00Z",
            sb_text="atlas_engine 架构设计方案：草拟 parser_spec.py 契约与输入规范",
        ),
        _ingest_single_sb(
            store,
            session_id="SA_2",
            msg_idx=m + 1,
            timestamp="2026-09-03T10:00:00Z",
            sb_text="atlas_engine 模块实现：编写 segmenter_core.py 切分器与重构接口",
        ),
        _ingest_single_sb(
            store,
            session_id="SA_3",
            msg_idx=m + 2,
            timestamp="2026-09-06T10:00:00Z",
            sb_text="atlas_engine 存储迁移：落盘 sqlite_storage.py 建表索引与适配器接线",
        ),
        _ingest_single_sb(
            store,
            session_id="SA_4",
            msg_idx=m + 3,
            timestamp="2026-09-09T10:00:00Z",
            sb_text=(
                "atlas_engine 容器部署与评测：构建 docker 镜像上线并运行 "
                "benchmark_eval.py 压测"
            ),
        ),
    ]
    m += 4

    # Group B: Explicit causal `after` chain across 4 sessions (MUST be Surface-1)
    grp_b: list[str] = []
    prev_b = None
    for idx in range(4):
        prev_b = _ingest_single_sb(
            store,
            session_id=f"SB_{idx + 1}",
            msg_idx=m,
            timestamp=f"2026-09-1{idx}T10:00:00Z",
            sb_text=f"gateway_cluster 链路升级连续推进步骤{idx + 1}：报错超时定位修复",
            after=[prev_b] if prev_b else [],
        )
        grp_b.append(prev_b)
        m += 1

    # Group C: Independent recurring cron fault incidents across 4 sessions, ZERO causal edges
    grp_c = [
        _ingest_single_sb(
            store,
            session_id="SC_1",
            msg_idx=m,
            timestamp="2026-09-02T08:00:00Z",
            sb_text="排查每日新闻 cron 定时任务执行失败漏推：配额耗尽导致报错超时",
        ),
        _ingest_single_sb(
            store,
            session_id="SC_2",
            msg_idx=m + 1,
            timestamp="2026-09-12T08:00:00Z",
            sb_text="排查盘中监控 cron 定时任务执行失败漏报：网关限流拦截导致静默漏推",
        ),
        _ingest_single_sb(
            store,
            session_id="SC_3",
            msg_idx=m + 2,
            timestamp="2026-09-22T08:00:00Z",
            sb_text="排查健康巡检 cron 定时任务故障报错：脚本参数解析异常导致暂停失败",
        ),
        _ingest_single_sb(
            store,
            session_id="SC_4",
            msg_idx=m + 3,
            timestamp="2026-10-02T08:00:00Z",
            sb_text="排查凌晨同步 cron 定时任务静默漏推失败：上游连接掉线重试超时报错",
        ),
    ]
    m += 4

    bg_tags = ("diet_log", "sleep_log", "supply_erp", "mobile_apk", "audio_asr")
    for bg_i, bg_tag in enumerate(bg_tags):
        for step in range(4):
            _ingest_single_sb(
                store,
                session_id=f"BG_{bg_i}_{step}",
                msg_idx=m,
                timestamp=f"2026-09-0{step + 1}T15:00:00Z",
                sb_text=f"{bg_tag} 独立业务背景记录 第{step + 1}条",
            )
            m += 1

    enc = _make_topic_encoder(
        {
            "atlas": (
                "atlas_engine",
                "parser_spec",
                "segmenter_core",
                "sqlite_storage",
                "benchmark_eval",
            ),
            "gw_chain": ("gateway_cluster",),
            "cron_fault": ("cron", "定时任务", "漏推", "漏报"),
            "diet": ("diet_log",),
            "sleep": ("sleep_log",),
            "supply": ("supply_erp",),
            "mobile": ("mobile_apk",),
            "audio": ("audio_asr",),
        }
    )

    forest = build_emergent_project_trees(store, enc)
    ortho_a = classify_domain_surface_orthogonality(store, grp_a, project_forest=forest)
    ortho_b = classify_domain_surface_orthogonality(store, grp_b, project_forest=forest)
    ortho_c = classify_domain_surface_orthogonality(store, grp_c, project_forest=forest)

    assert ortho_a["surface"] == "surface1_project_tree"
    assert ortho_a["reason"] == "unlinked_upstream_downstream_module_progression"
    assert ortho_b["surface"] == "surface1_project_tree"
    assert ortho_b["has_causal_edges"] is True
    assert ortho_c["surface"] == "surface3_recurring_cohort"
    assert ortho_c["has_causal_edges"] is False
    assert ortho_c["distinct_sessions"] == 4

    a_trees = {tid for gid in grp_a for tid in forest.sb_to_tree_ids.get(gid, ())}
    assert len(a_trees) == 1

    s3 = discover_unlabeled_surface3_cohorts(
        store,
        enc,
        config=Surface3DiscoveryConfig(min_centered_cos=0.52, min_distinct_sessions=3),
        project_forest=forest,
    )
    assert len(s3.cohorts) >= 1
    cron_cohorts = [c for c in s3.cohorts if set(grp_c).issubset(set(c.member_sb_ids))]
    assert len(cron_cohorts) == 1
    assert cron_cohorts[0].mean_centroid_cos >= 0.52
    assert len(cron_cohorts[0].session_ids) == 4
    assert cron_cohorts[0].event_class == "fault_incident"

    for coh in s3.cohorts:
        mset = set(coh.member_sb_ids)
        assert len(mset & set(grp_a)) == 0, f"Surface-1 progression leaked into Surface-3: {coh}"
        assert len(mset & set(grp_b)) <= 1, f"Causal chain leaked into Surface-3: {coh}"


def test_blind_facet_erasure_surface3_recovery_and_readout_integration() -> None:
    """Blind facet erasure + unlabeled geometric Surface-3 recovers missed items with 0 leaks."""

    def _build_pair(with_facets: bool) -> tuple[TrueSpanStore, list[str], str]:
        st = TrueSpanStore()
        m = 1
        incident_gids: list[str] = []
        incidents = [
            (
                "S_CRON_1",
                "2026-06-10T09:00:00Z",
                "排查每日财经 cron 定时任务执行失败漏推：搜索配额耗尽报错",
                ["定时任务故障"],
            ),
            (
                "S_CRON_2",
                "2026-07-05T09:00:00Z",
                "排查南湾早报 cron 定时任务执行失败漏推：轻量模型未调工具报错",
                ["定时任务故障"],
            ),
            (
                "S_CRON_3",
                "2026-08-01T09:00:00Z",
                "排查健康巡检 cron 定时任务执行失败报错：脚本字段不支持带参",
                ["定时任务故障"],
            ),
            (
                "S_CRON_4",
                "2026-09-12T09:00:00Z",
                "排查盘中观察池 cron 定时任务长期暂停且推送遇网关连接失败",
                ["定时任务故障"],
            ),
            # 5th incident: unlabeled even in labeled store (simulates early unlabeled event)
            (
                "S_CRON_5",
                "2026-10-18T09:00:00Z",
                "核查凌晨例行 cron 定时调度作业被代理异常中断且静默未送达",
                [],
            ),
        ]
        for sess, ts, txt, fcs in incidents:
            gid = _ingest_single_sb(
                st,
                session_id=sess,
                msg_idx=m,
                timestamp=ts,
                sb_text=txt,
                facets=(fcs if with_facets else []),
            )
            incident_gids.append(gid)
            m += 1

        tomb_target = _ingest_single_sb(
            st,
            session_id="S_TOMB",
            msg_idx=m,
            timestamp="2026-09-20T10:00:00Z",
            sb_text="临时废弃测试 cron 定时任务密钥凭证记录",
            facets=(["定时任务故障"] if with_facets else []),
        )
        m += 1
        _ingest_single_sb(
            st,
            session_id="S_TOMB",
            msg_idx=m,
            timestamp="2026-09-20T10:05:00Z",
            sb_text="遗忘并封存上述测试 cron 定时任务密钥凭证记录",
            forgets=[tomb_target],
        )
        m += 1

        bg_topics = [
            ("diet_meal", "记录午间港口海鲜简餐与米饭热量摄入"),
            ("sleep_log", "记录晚间入睡与清晨醒来的完整睡眠时长"),
            ("supply_chain", "青屿港口海运提单与清关单据核对归档"),
            ("mobile_apk", "移动端安卓安装包签名与扫码枪兼容调试"),
            ("quant_backtest", "北岸量化日内均线移动止盈策略回测分析"),
            ("voice_asr", "本地语音识别模型推理延迟优化与桥接"),
        ]
        for ti, (tag, desc) in enumerate(bg_topics):
            for k in range(4):
                _ingest_single_sb(
                    st,
                    session_id=f"S_BG_{ti}_{k}",
                    msg_idx=m,
                    timestamp=f"2026-07-{ti * 3 + k + 1:02d}T12:00:00Z",
                    sb_text=f"{tag} 第{k + 1}次 {desc}",
                )
                m += 1
        return st, incident_gids, tomb_target

    store_labeled, inc_labeled, tomb_l = _build_pair(with_facets=True)
    store_blind, inc_blind, tomb_b = _build_pair(with_facets=False)
    assert all(len(b.facets) == 0 for b in store_blind.blocks)

    enc = _make_topic_encoder(
        {
            "cron": ("cron", "定时任务", "定时调度"),
            "diet": ("diet_meal", "热量"),
            "sleep": ("sleep_log", "睡眠"),
            "supply": ("supply_chain", "清关"),
            "mobile": ("mobile_apk", "安装包"),
            "quant": ("quant_backtest", "回测"),
            "voice": ("voice_asr", "语音"),
        }
    )

    query = "盘点全部定时任务（cron）执行失败、被拦截或静默漏推的故障记录"

    ro_blind = TrueSpanReadout(store_blind, enc, domain="rd", compile_profile="work")
    assert ro_blind.surface3_groups == []
    res_blind0 = ro_blind.retrieve_pure_mechanism(query, z_sig=3.5, z_span_or=4.8, z_dir_or=4.4)
    hit_blind0 = {store_blind.blocks[bi].global_id for bi in res_blind0["sb_indices"]}

    s3_blind = discover_unlabeled_surface3_cohorts(store_blind, enc)
    assert len(s3_blind.cohorts) >= 1
    assert any(set(inc_blind).issubset(set(c.member_sb_ids)) for c in s3_blind.cohorts)
    assert all(tomb_b not in c.member_sb_ids for c in s3_blind.cohorts)

    ro_blind.surface3_groups = merge_surface3_groups([], s3_blind.cohorts, encode_fn=enc)
    res_blind_rec = ro_blind.retrieve_pure_mechanism(query, z_sig=3.5, z_span_or=4.8, z_dir_or=4.4)
    hit_blind_rec = {store_blind.blocks[bi].global_id for bi in res_blind_rec["sb_indices"]}

    assert set(inc_blind).issubset(hit_blind_rec), (
        f"Expected all 5 recurring cron incidents recovered, got {hit_blind_rec & set(inc_blind)}"
    )
    assert len(hit_blind_rec & set(inc_blind)) >= len(hit_blind0 & set(inc_blind))
    assert tomb_b not in hit_blind_rec

    # Hybrid overlay: existing facet group (4 items) + unlabeled cohort rescues the 5th item
    ro_labeled = TrueSpanReadout(store_labeled, enc, domain="rd", compile_profile="work")
    base_cron_members = {
        store_labeled.blocks[bi].global_id
        for g in ro_labeled.surface3_groups
        for bi in g["member_bis"]
    }
    assert inc_labeled[4] not in base_cron_members

    s3_hybrid_disc = discover_unlabeled_surface3_cohorts(store_labeled, enc)
    hybrid_groups = merge_surface3_groups(
        ro_labeled.surface3_groups, s3_hybrid_disc.cohorts, encode_fn=enc
    )
    hybrid_cron_members = {
        store_labeled.blocks[bi].global_id for g in hybrid_groups for bi in g["member_bis"]
    }
    assert inc_labeled[4] in hybrid_cron_members, (
        "Hybrid overlay should rescue the unlabeled 5th incident!"
    )
    assert tomb_l not in hybrid_cron_members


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

    # Surface-3 must reject the 5 pay_webhook blocks because they only span 2 distinct sessions
    s3 = discover_unlabeled_surface3_cohorts(store, enc)
    assert all(
        not any("pay_webhook" in store.block_by_id[g].text for g in c.member_sb_ids)
        for c in s3.cohorts
    )
    # Superseded ancestors u1/u2 must never enter Surface-3
    assert all(u1 not in c.member_sb_ids and u2 not in c.member_sb_ids for c in s3.cohorts)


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
    s3_empty = discover_unlabeled_surface3_cohorts(empty, enc)
    assert f_empty.trees == ()
    assert f_empty.max_tree_share == 0.0
    assert s3_empty.cohorts == ()

    single = TrueSpanStore()
    _ingest_single_sb(
        single,
        session_id="S1",
        msg_idx=1,
        timestamp="2026-09-01T10:00:00Z",
        sb_text="alpha 单独记录",
    )
    f_single = build_emergent_project_trees(single, enc)
    s3_single = discover_unlabeled_surface3_cohorts(single, enc)
    assert f_single.total_active_sbs == 1
    assert len(f_single.unassigned_subline_ids) == 1
    assert s3_single.cohorts == ()
