"""Surface-1 Emergent Nested Project Trees & Label-Free Surface-3 Recurring Event Cohorts (v4.3).

Strictly read-only over `TrueSpanStore` (zero mutation of `store.blocks` / `store.spans`, zero LLM
calls in default mode, optional single-call slow-path tree overview hook).

Key Mechanisms:
1. `build_emergent_project_trees`:
   - Reads active `StoredSB`s (strictly excluding `archived`/`forgets` tombstones), folds `updates`
     chains into terminal heads, and extracts directed `after`-DAG `SubLineNode` branches plus
     independent active blocks.
   - Represents each `SubLineNode` in corpus-mean-centered isotropic `V_matter` space together with
     spatially concentrated high-IDF domain entity anchors (0 LLM, no `facets` label reading) and
     temporal span `[start_ts, end_ts]`.
   - Runs bottom-up hierarchical agglomeration with hard September Anti-Hairball Redlines:
     (a) `centered_matter_cos >= 0.42` + shared high-IDF domain anchors + anti-chaining floor;
     (b) hard max single-tree capacity guardrail (`active_sb_share <= 20%` of active corpus);
     (c) dynamic CSLS anti-hubness mutual-kNN & steep-drop blocking gate (local neighbor cliff +
         merge cohesion steep-drop barrier).
   - Supports non-exclusive secondary mounting of shared foundational/infrastructure sublines onto
     at most `<= 2` related `ProjectNode` trees, and deterministic zero-LLM root signature synthesis.

2. `discover_unlabeled_surface3_cohorts`:
   - Scans active blocks completely independent of compile-time `facets` labels to discover
     recurring independent event cohorts satisfying:
     (a) high centered `V_matter` affinity (`centered_matter_cos >= 0.52`);
     (b) consistent action-verb / event-structure frame;
     (c) provenance across `>= 3` distinct `session_id`s;
     (d) zero direct or multi-hop `after` / `updates` causal evolution edges between members.
   - Enforces Surface-1 vs Surface-3 orthogonality: unlinked engineering/research progression chains
     with upstream/downstream module-division stages are blocked from Surface-3 and attributed to
     Surface-1 Project Trees instead.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict, deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .bitemporal_a4r import parse_iso_utc
from .engine import StoredSB, TrueSpanStore, tokenize_mixed

# ---------------------------------------------------------------------------
# Lexical, Entity-Anchor & Event-Structure Primitives (Bilingual CN+EN, 0 LLM)
# ---------------------------------------------------------------------------

_STRUCTURED_ID_RE = re.compile(
    r"(?:[A-Za-z0-9_-]+/)+[A-Za-z0-9_.-]+"
    r"|[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z0-9_]+)+"
    r"|[A-Za-z]+_[A-Za-z0-9_]+"
    r"|[A-Za-z]+-[A-Za-z0-9-]+"
    r"|[A-Za-z]+[0-9]+[A-Za-z0-9_]*"
    r"|\b[A-Z][a-z]+[A-Z][A-Za-z0-9]*\b"
    r"|\b[A-Z]{2,}[a-z0-9]+[A-Za-z0-9]*\b"
    r"|\b[a-z]+[A-Z][A-Za-z0-9]*\b",
)
_ASCII_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9_.-]{1,40}")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]{2,}")

_BARE_EXTENSIONS: frozenset[str] = frozenset(
    {
        "py", "js", "ts", "tsx", "jsx", "md", "sh", "db", "go", "rs", "io",
        "txt", "log", "csv", "yml", "yaml", "json", "toml", "ini", "cfg",
        "html", "css", "sql", "xml", "pdf", "png", "jpg", "jpeg", "mp4",
        "zip", "tar", "gz", "apk", "exe", "dll", "so", "whl",
    }
)

_GENERIC_STOPWORDS: frozenset[str] = frozenset(
    {
        # English discourse & generic engineering glue
        "the", "and", "for", "with", "from", "that", "this", "have", "has", "had",
        "will", "would", "should", "could", "into", "over", "after", "before",
        "user", "assistant", "system", "update", "updated", "check", "checked",
        "confirm", "confirmed", "found", "note", "notes", "issue", "problem",
        "result", "results", "status", "state", "task", "tasks", "step", "steps",
        "file", "files", "data", "run", "runs", "test", "tests", "true", "false",
        "none", "null", "info", "http", "https", "localhost", "default", "config",
        # Chinese discourse & generic verbs/pronouns
        "用户", "助手", "确认", "明确", "表示", "提到", "指出", "说明", "要求",
        "认为", "决定", "继续", "完成", "进行", "处理", "执行", "查看", "检查",
        "核查", "核实", "发现", "查明", "通过", "验证", "测试", "修改", "调整",
        "更新", "新增", "补充", "保留", "保持", "避免", "防止", "确保", "支持",
        "实现", "使用", "采用", "改为", "转为", "切换", "启动", "运行", "恢复",
        "目前", "当前", "之前", "之后", "同时", "随后", "后续", "已经", "尚未",
        "没有", "不是", "可以", "需要", "应该", "必须", "相关", "具体", "所有",
        "全部", "整体", "方案", "方式", "问题", "情况", "内容", "信息", "结果",
        "状态", "时间", "历史", "记录", "目录", "文件", "接口", "系统", "服务",
        "配置", "参数", "规则", "逻辑", "流程", "机制", "结构", "版本", "环境",
        "本地", "线上", "远端", "自动", "手动", "直接", "独立", "统一", "完整",
        "默认", "首次", "再次", "重新", "临时", "长期", "近期", "当日", "次日",
        "今天", "昨天", "明天", "凌晨", "上午", "下午", "晚上", "夜间", "早间",
        "清晨", "晚间", "午间", "两日", "本机", "准备", "安排",
    }
)

_CJK_BOUNDARY_PARTICLES: frozenset[str] = frozenset(
    "的了在是与和及为对将被把从到中上下前后并且或以按向由给用于内外等每各已未无不非很再还就也都而但因所被让使"
)
_CJK_EDGE_GLUE_CHARS: frozenset[str] = _CJK_BOUNDARY_PARTICLES | frozenset(
    "取提供合录记查核写做建起开停关改调补加减带含遇获称指说问看"
)

# Bare action verbs / generic modifiers that describe an event class rather than a domain subject;
# excluded as standalone Path-B anchor seeds so cohorts seed on real subjects/subsystems/entities.
_GENERIC_ACTION_SEED_TOKENS: frozenset[str] = frozenset(
    {
        "报错", "失败", "故障", "修复", "定位", "异常", "冲突", "触发", "返回",
        "移除", "覆盖", "清理", "取消", "加载", "定义", "复现", "漏记", "重复",
        "暂停", "重启", "拦截", "阻塞", "缺失", "引发", "拉起", "绕过", "兼容",
        "解析", "统计", "测算", "对比", "排序", "阶段", "全量", "架构", "分层",
        "读取", "写入", "传入", "脚本", "代码", "核心", "确立", "交叉", "错误",
        "提醒", "反馈", "质疑", "指出", "说明", "核实", "补齐", "剔除", "推送",
        "fail", "failed", "error", "fix", "fixed", "retry", "restart", "cancel",
        "remove", "clean", "load", "reload", "check", "update", "conflict",
    }
)

# General cognitive action-verb / event-structure frames (domain-agnostic, bilingual CN+EN)
_EVENT_ACTION_PATTERNS: dict[str, tuple[str, ...]] = {
    "fault_incident": (
        "故障", "报错", "失败", "漏报", "漏推", "断更", "无响应", "掉线", "超时",
        "中断", "崩溃", "异常", "冲突", "卡住", "卡死", "拦截", "限流", "重启",
        "暂停", "丢包", "阻塞", "失联", "挂掉", "误杀", "误报", "少算", "没报",
        "吞没", "死循环", "排查", "排障", "死锁", "重试", "长轮询", "重连",
        "fail", "failed", "failure", "error", "timeout", "crash", "outage",
        "disconnect", "dropped", "blocked", "unresponsive", "restart", "incident",
        "conflict", "stalled", "throttl", "rate limit", "missed alert",
    ),
    "correction_audit": (
        "纠偏", "纠正", "抓获", "抓出", "编造", "臆造", "幻觉", "误判", "看错",
        "错算", "漏记", "误把", "虚构", "打假", "假装", "估算偏差", "口头应答",
        "未落库", "逐字核对", "当场", "核对偏差", "瞎编", "胡说", "未查时间",
        "倒计时", "口头禅", "错乱", "漏录",
        "hallucinat", "fabricat", "misjudg", "miscount", "debunk", "corrected",
        "correction", "made up", "false memory", "wrongly",
    ),
    "routine_log": (
        "入睡", "醒来", "睡眠", "作息", "午休", "早醒", "熬夜", "失眠", "整觉",
        "早餐", "午餐", "晚餐", "夜宵", "加餐", "外卖", "热量", "卡路里", "体重",
        "饮食", "食材", "冰箱", "库存", "维生素", "做饭", "主菜", "米饭", "吐司",
        "三明治", "面条", "咖啡", "日记", "三联归档", "打卡", "补录",
        "sleep", "slept", "woke", "nap", "insomnia", "meal", "breakfast", "lunch",
        "dinner", "calorie", "calories", "weight", "diet", "grocery", "diary",
    ),
    "social_interaction": (
        "聚餐", "见面", "夜谈", "吐槽", "吵架", "往来", "分食", "返乡", "老友",
        "合伙人", "室友", "亲友", "朋友", "父母", "家人", "做客", "请客", "约饭",
        "倾诉", "情绪波动", "自我复盘", "独处", "心态", "安慰", "交集", "帮忙",
        "dinner with", "met with", "friend", "partner", "roommate", "family",
        "argued", "hangout", "chat with", "visit",
    ),
    "shutdown_cancel": (
        "退订", "停用", "关停", "注销", "下线", "取消订阅", "清理环境", "停止播报",
        "废弃", "关闭服务", "卸载", "撤回", "清退", "停掉", "删掉", "禁用",
        "取消", "停止", "清理", "移除",
        "unsubscribe", "cancel", "shutdown", "decommission", "disable", "teardown",
        "terminate", "revoke", "purge", "stop service",
    ),
    "transaction_market": (
        "买入", "卖出", "持仓", "止盈", "止损", "开仓", "平仓", "减仓", "加仓",
        "涨停", "突破", "观察池", "候选池", "回撤", "成交额", "抽查", "仲裁",
        "法务", "税务", "账务", "预算", "排期", "购票", "订票", "下单", "核销",
        "trade", "position", "buy", "sell", "stop-loss", "take-profit", "booking",
        "ticket", "tax", "audit", "arbitration", "invoice", "budget",
    ),
    "dev_progression": (
        "设计", "架构", "规划", "实现", "编写", "开发", "重构", "迁移", "切分",
        "封装", "合入", "提交", "部署", "构建", "编译", "评测", "压测", "上线",
        "升级", "原型", "脚手架", "适配", "接线", "落盘", "索引", "管线", "模块",
        "引擎", "持久化", "适配器", "工作区", "分支", "补丁", "代码", "回测",
        "design", "architect", "implement", "refactor", "migrate", "schema",
        "deploy", "benchmark", "pipeline", "module", "adapter", "endpoint",
        "merge", "commit", "release", "build", "compile", "scaffold", "ingest",
    ),
}

# Ordered software/research lifecycle stages used for Surface-1 vs Surface-3 orthogonality guard
_DEV_STAGE_PATTERNS: dict[str, tuple[str, ...]] = {
    "stage_design": (
        "设计", "架构", "规划", "提案", "方案设计", "契约", "规范", "需求", "草拟",
        "design", "architect", "spec", "rfc", "proposal", "plan", "contract",
    ),
    "stage_implement": (
        "实现", "编写", "开发", "切分", "封装", "重构", "补齐", "新建", "模块", "补丁",
        "implement", "code", "write", "refactor", "parser", "segmenter", "builder",
    ),
    "stage_storage_integrate": (
        "存储", "落盘", "迁移", "数据库", "建表", "索引", "接线", "适配", "合入", "持久化",
        "sqlite", "storage", "migrate", "schema", "index", "adapter", "wire", "merge",
    ),
    "stage_deploy_ops": (
        "部署", "容器", "镜像", "上线", "发布", "端口", "灰度", "构建镜像",
        "deploy", "docker", "container", "release", "rollout", "staging", "nas",
    ),
    "stage_eval_bench": (
        "评测", "基准", "消融", "回测", "压测", "对照", "盲评", "验收", "门禁",
        "benchmark", "eval", "ablation", "backtest", "metrics", "pareto", "pytest",
    ),
}

_NON_DEV_RECURRING_CLASSES: frozenset[str] = frozenset(
    {
        "fault_incident",
        "correction_audit",
        "routine_log",
        "social_interaction",
        "shutdown_cancel",
        "transaction_market",
    }
)

# Concise action-frame tokens appended to compound Surface-3 labels when needed to ensure >= 3 tokens
_EVENT_CLASS_LABEL_HINT: dict[str, str] = {
    "fault_incident": "故障",
    "correction_audit": "纠偏",
    "routine_log": "记录",
    "social_interaction": "往来",
    "shutdown_cancel": "停用",
    "transaction_market": "信号",
}


# ---------------------------------------------------------------------------
# Public Configuration & Output Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProjectTreeConfig:
    """Configuration for Surface-1 bottom-up emergent nested Project Tree construction."""

    min_centered_cos: float = 0.42
    max_tree_share: float = 0.20
    min_csls: float = 0.04
    csls_k: int = 10
    mutual_k: int = 10
    csls_steep_drop_abs: float = 0.22
    csls_steep_drop_ratio: float = 0.52
    min_complete_cos: float = 0.10
    min_shared_anchors: int = 1
    min_anchor_cos: float = 0.04
    max_trees_per_subline: int = 2
    secondary_mount_cos: float = 0.42
    secondary_mount_rel_ratio: float = 0.78
    temporal_decay_days: float = 45.0
    max_subline_nodes: int = 36
    branch_weak_edge_cos: float = 0.14
    max_depth: int = 3
    min_tree_sbs: int = 2
    center_corpus_mean: bool = True


@dataclass(frozen=True)
class Surface3DiscoveryConfig:
    """Configuration for label-free geometric Surface-3 recurring independent event cohort discovery."""

    min_centered_cos: float = 0.52
    min_distinct_sessions: int = 3
    max_cohort_size: int = 28
    max_cohort_share: float = 0.08
    min_intra_mean_cos: float = 0.26
    min_pair_cos_floor: float = 0.20
    enable_anchor_frame_expansion: bool = True
    max_causal_hops: int = 3
    reject_project_progression: bool = True
    center_corpus_mean: bool = True


@dataclass(frozen=True)
class SubLineNode:
    """A directed Line branch (after `updates` folding) or independent active block."""

    subline_id: str
    head_ids: tuple[str, ...]
    active_sb_ids: tuple[str, ...]
    folded_map: dict[str, tuple[str, ...]]
    session_ids: tuple[str, ...]
    is_singleton: bool
    start_ts: float | None
    end_ts: float | None
    top_anchors: tuple[str, ...]
    event_classes: tuple[str, ...]
    dev_stages: tuple[str, ...]
    module_ids: tuple[str, ...]
    internal_edges: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "subline_id": self.subline_id,
            "head_ids": list(self.head_ids),
            "active_sb_ids": list(self.active_sb_ids),
            "session_count": len(self.session_ids),
            "is_singleton": self.is_singleton,
            "top_anchors": list(self.top_anchors),
            "event_classes": list(self.event_classes),
            "dev_stages": list(self.dev_stages),
            "internal_edges": self.internal_edges,
        }


@dataclass(frozen=True)
class ProjectNode:
    """Emergent nested Surface-1 Project Tree node (`ProjectNode -> [ChildProjectNodes] -> SubLineNodes -> SBs`)."""

    tree_id: str
    depth: int
    root_signature: str
    root_anchors: tuple[str, ...]
    children: tuple[ProjectNode, ...]
    subline_ids: tuple[str, ...]
    shared_subline_ids: tuple[str, ...]
    active_sb_ids: tuple[str, ...]
    active_sb_share: float
    mean_cohesion: float
    start_ts: float | None
    end_ts: float | None
    overview: str | None = None
    stretch_ids: tuple[str, ...] = ()
    bridge_link_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "tree_id": self.tree_id,
            "depth": self.depth,
            "root_signature": self.root_signature,
            "root_anchors": list(self.root_anchors),
            "child_count": len(self.children),
            "children": [c.to_dict() for c in self.children],
            "subline_ids": list(self.subline_ids),
            "shared_subline_ids": list(self.shared_subline_ids),
            "active_sb_count": len(self.active_sb_ids),
            "active_sb_share": round(self.active_sb_share, 4),
            "mean_cohesion": round(self.mean_cohesion, 4),
            "overview": self.overview,
            "stretch_ids": list(self.stretch_ids),
            "bridge_link_ids": list(self.bridge_link_ids),
        }


@dataclass(frozen=True)
class ProjectTreeForest:
    """Complete Surface-1 emergent forest over a read-only `TrueSpanStore`."""

    trees: tuple[ProjectNode, ...]
    sublines: dict[str, SubLineNode]
    unassigned_subline_ids: tuple[str, ...]
    subline_to_tree_ids: dict[str, tuple[str, ...]]
    sb_to_tree_ids: dict[str, tuple[str, ...]]
    total_active_sbs: int
    total_folded_heads: int
    max_tree_share: float
    shared_subline_count: int
    blocked_merges_capacity: int
    blocked_merges_csls_cliff: int
    bridge_edges_injected: int = 0
    cross_tree_analogies: tuple[dict[str, Any], ...] = ()

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "tree_count": len(self.trees),
            "subline_count": len(self.sublines),
            "unassigned_subline_count": len(self.unassigned_subline_ids),
            "total_active_sbs": self.total_active_sbs,
            "total_folded_heads": self.total_folded_heads,
            "max_tree_share": round(self.max_tree_share, 4),
            "shared_subline_count": self.shared_subline_count,
            "blocked_merges_capacity": self.blocked_merges_capacity,
            "blocked_merges_csls_cliff": self.blocked_merges_csls_cliff,
            "bridge_edges_injected": self.bridge_edges_injected,
            "cross_tree_analogies": list(self.cross_tree_analogies),
            "trees": [t.to_dict() for t in self.trees],
        }


@dataclass(frozen=True)
class UnlabeledSurface3Cohort:
    """A label-free geometric Surface-3 recurring independent event cohort."""

    cohort_id: str
    signature: str
    all_labels: tuple[str, ...]
    event_class: str
    member_sb_ids: tuple[str, ...]
    member_bis: tuple[int, ...]
    session_ids: tuple[str, ...]
    mean_centroid_cos: float
    mean_pairwise_cos: float
    discovery_source: str
    vec: np.ndarray | None = field(default=None, repr=False)

    def to_readout_group(
        self,
        encode_fn: Callable[[list[str]], np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Convert to exact dict schema consumed by `TrueSpanReadout.surface3_groups`."""
        desc = " ".join(self.all_labels) if self.all_labels else self.signature
        vec = self.vec
        if vec is None and encode_fn is not None:
            vec = encode_fn([desc])[0].astype(np.float32)
        return {
            "label": self.signature,
            "all_labels": list(self.all_labels),
            "desc": desc,
            "member_bis": list(self.member_bis),
            "vec": vec,
            "unlabeled_cohort_id": self.cohort_id,
            "event_class": self.event_class,
            "discovery_source": self.discovery_source,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "cohort_id": self.cohort_id,
            "signature": self.signature,
            "all_labels": list(self.all_labels),
            "event_class": self.event_class,
            "member_count": len(self.member_sb_ids),
            "member_sb_ids": list(self.member_sb_ids),
            "session_count": len(self.session_ids),
            "mean_centroid_cos": round(self.mean_centroid_cos, 4),
            "mean_pairwise_cos": round(self.mean_pairwise_cos, 4),
            "discovery_source": self.discovery_source,
        }


@dataclass(frozen=True)
class Surface3DiscoveryResult:
    """Result bundle for label-free geometric Surface-3 cohort discovery."""

    cohorts: tuple[UnlabeledSurface3Cohort, ...]
    rejected_causal_candidates: int
    rejected_project_progression: int
    rejected_session_diversity: int
    rejected_verb_inconsistency: int

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "cohort_count": len(self.cohorts),
            "total_covered_sbs": len({gid for c in self.cohorts for gid in c.member_sb_ids}),
            "rejected_causal_candidates": self.rejected_causal_candidates,
            "rejected_project_progression": self.rejected_project_progression,
            "rejected_session_diversity": self.rejected_session_diversity,
            "rejected_verb_inconsistency": self.rejected_verb_inconsistency,
            "cohorts": [c.to_dict() for c in self.cohorts],
        }


# ---------------------------------------------------------------------------
# Internal Read-Only Helpers: Timestamps, Vectors, Anchors & Event Frames
# ---------------------------------------------------------------------------


def _block_timestamp_bounds(
    store: TrueSpanStore,
    block: StoredSB,
    span_timestamps: Mapping[str, str] | None = None,
) -> tuple[float | None, float | None]:
    """Read-only timestamp range `[start_ep, end_ep]` from `occurred_at_hint`, bound spans, or `block.timestamp`."""
    epochs: list[float] = []
    if block.occurred_at_hint:
        dt = parse_iso_utc(block.occurred_at_hint)
        if dt is not None:
            epochs.append(dt.timestamp())
    for sid in block.spans:
        ts_str = span_timestamps.get(sid) if span_timestamps is not None else None
        if not ts_str:
            sp = store.span_by_id.get(sid)
            ts_str = sp.timestamp if sp is not None else ""
        if ts_str:
            dt = parse_iso_utc(ts_str)
            if dt is not None:
                epochs.append(dt.timestamp())
    if not epochs and block.timestamp:
        dt = parse_iso_utc(block.timestamp)
        if dt is not None:
            epochs.append(dt.timestamp())
    if not epochs:
        return None, None
    return min(epochs), max(epochs)


def _encode_active_blocks_centered(
    store: TrueSpanStore,
    active_blocks: Sequence[StoredSB],
    encode_fn: Callable[[list[str]], np.ndarray],
    *,
    precomputed_sb_vecs: Mapping[str, np.ndarray] | np.ndarray | None = None,
    corpus_mean_vec: np.ndarray | None = None,
    center_corpus_mean: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(raw_unit_vecs, centered_unit_vecs)` over active blocks' pure `text` (never reading `facets`)."""
    n = len(active_blocks)
    if n == 0:
        empty = np.zeros((0, 1), dtype=np.float32)
        return empty, empty

    if isinstance(precomputed_sb_vecs, np.ndarray):
        if len(precomputed_sb_vecs) == len(store.blocks):
            id_to_bi = {b.global_id: idx for idx, b in enumerate(store.blocks)}
            raw = np.stack(
                [precomputed_sb_vecs[id_to_bi[b.global_id]] for b in active_blocks],
                axis=0,
            ).astype(np.float32)
        elif len(precomputed_sb_vecs) == n:
            raw = precomputed_sb_vecs.astype(np.float32, copy=True)
        else:
            raw = encode_fn([b.text for b in active_blocks]).astype(np.float32)
    elif isinstance(precomputed_sb_vecs, Mapping):
        missing = [b.text for b in active_blocks if b.global_id not in precomputed_sb_vecs]
        enc_missing = encode_fn(missing).astype(np.float32) if missing else None
        rows: list[np.ndarray] = []
        miss_idx = 0
        for b in active_blocks:
            if b.global_id in precomputed_sb_vecs:
                rows.append(np.asarray(precomputed_sb_vecs[b.global_id], dtype=np.float32))
            else:
                assert enc_missing is not None
                rows.append(enc_missing[miss_idx])
                miss_idx += 1
        raw = np.stack(rows, axis=0)
    else:
        raw = encode_fn([b.text for b in active_blocks]).astype(np.float32)

    raw_norms = np.linalg.norm(raw, axis=1, keepdims=True)
    raw_unit = (raw / np.maximum(raw_norms, 1e-8)).astype(np.float32)

    if center_corpus_mean and n >= 4:
        if corpus_mean_vec is not None:
            mu = np.asarray(corpus_mean_vec, dtype=np.float32).reshape(1, -1)
            if mu.shape[1] != raw_unit.shape[1]:
                mu = np.mean(raw_unit, axis=0, keepdims=True)
        else:
            mu = np.mean(raw_unit, axis=0, keepdims=True)
        centered = raw_unit - mu
        c_norms = np.linalg.norm(centered, axis=1, keepdims=True)
        if float(np.median(c_norms)) > 1e-4:
            centered_unit = (centered / np.maximum(c_norms, 1e-8)).astype(np.float32)
        else:
            centered_unit = raw_unit.copy()
    else:
        centered_unit = raw_unit.copy()
    return raw_unit, centered_unit


def _extract_module_identifiers(text: str) -> tuple[str, ...]:
    """Extract code files, paths, snake_case/CamelCase modules, and repo/service identifiers."""
    if not text:
        return ()
    seen: dict[str, None] = {}
    for m in _STRUCTURED_ID_RE.finditer(text):
        tok = m.group(0).strip("./:-").lower()
        if len(tok) < 3 or tok in _GENERIC_STOPWORDS or tok in _BARE_EXTENSIONS:
            continue
        if tok.replace(".", "").replace("-", "").replace("_", "").isdigit():
            continue
        seen[tok] = None
    return tuple(seen.keys())


def extract_event_frame(text: str) -> dict[str, Any]:
    """Deterministic bilingual action-verb / event-structure & dev-stage fingerprint."""
    low = (text or "").lower()
    verb_classes: list[str] = []
    class_hits: dict[str, int] = {}
    for cls, pats in _EVENT_ACTION_PATTERNS.items():
        hits = sum(1 for p in pats if p in low)
        if hits > 0:
            verb_classes.append(cls)
            class_hits[cls] = hits

    dev_stages: list[str] = []
    for stg, pats in _DEV_STAGE_PATTERNS.items():
        if any(p in low for p in pats):
            dev_stages.append(stg)

    module_ids = _extract_module_identifiers(text)
    return {
        "verb_classes": tuple(verb_classes),
        "class_hits": class_hits,
        "dev_stages": tuple(dev_stages),
        "module_ids": module_ids,
    }


def _extract_candidate_anchor_tokens(text: str) -> list[tuple[str, bool]]:
    """Extract `(token, is_structured_symbol)` candidates for high-IDF domain entity anchors."""
    if not text:
        return []
    out: dict[str, bool] = {}

    for sym in _extract_module_identifiers(text):
        out[sym] = True

    for m in _ASCII_WORD_RE.finditer(text):
        w = m.group(0).strip(".-_").lower()
        if (
            len(w) >= 2
            and w not in _GENERIC_STOPWORDS
            and w not in _BARE_EXTENSIONS
            and not w.isdigit()
        ):
            is_struct = any(c in w for c in (".", "_", "-", "/")) or (
                any(c.isalpha() for c in w) and any(c.isdigit() for c in w)
            )
            out[w] = out.get(w, False) or is_struct

    # CJK 2-grams, 3-grams, and 4-grams filtered for grammatical/glue boundary characters
    for m in _CJK_RUN_RE.finditer(text):
        run = m.group(0)
        rlen = len(run)
        for span_len in (2, 3, 4):
            if rlen < span_len:
                continue
            for i in range(rlen - span_len + 1):
                ng = run[i : i + span_len]
                if (
                    ng not in _GENERIC_STOPWORDS
                    and ng[0] not in _CJK_BOUNDARY_PARTICLES
                    and ng[-1] not in _CJK_BOUNDARY_PARTICLES
                ):
                    if span_len >= 3 and (
                        ng[0] in _CJK_EDGE_GLUE_CHARS or ng[-1] in _CJK_EDGE_GLUE_CHARS
                    ):
                        continue
                    out.setdefault(ng, False)
    return list(out.items())


def _build_corpus_anchor_index(
    active_blocks: Sequence[StoredSB],
    centered_vecs: np.ndarray,
) -> tuple[list[dict[str, float]], dict[str, float], dict[str, int], dict[str, float]]:
    """
    Build spatially concentrated high-IDF domain entity weights per active SB.

    Uses resultant length `R(t) = ||mean_{i in D(t)} v_tilde_i||_2` in centered `V_matter` space to
    suppress corpus-wide protagonist names & generic discourse verbs without hardcoding any domain
    names, while preserving true localized project/person/system anchors.
    """
    n = len(active_blocks)
    if n == 0:
        return [], {}, {}, {}

    postings: dict[str, list[int]] = defaultdict(list)
    is_struct_tok: dict[str, bool] = {}
    per_doc_tf: list[Counter[str]] = []

    for i, blk in enumerate(active_blocks):
        tf: Counter[str] = Counter()
        for tok, is_struct in _extract_candidate_anchor_tokens(blk.text):
            tf[tok] += 1
            is_struct_tok[tok] = is_struct_tok.get(tok, False) or is_struct
        per_doc_tf.append(tf)
        for tok in tf:
            postings[tok].append(i)

    max_df_ratio = 0.22 if n >= 20 else 0.75
    ubiquitous_cjk_bigrams: set[str] = (
        {
            tok
            for tok, idxs in postings.items()
            if len(tok) == 2 and _CJK_RUN_RE.fullmatch(tok) and (len(idxs) / n) > max_df_ratio
        }
        if n >= 20
        else set()
    )
    token_idf: dict[str, float] = {}
    token_df: dict[str, int] = {}
    token_R: dict[str, float] = {}

    for tok, idxs in postings.items():
        df = len(idxs)
        if df < 2 and n >= 6:
            continue
        if n >= 20 and df / n > max_df_ratio:
            continue
        if (
            ubiquitous_cjk_bigrams
            and len(tok) >= 3
            and _CJK_RUN_RE.fullmatch(tok)
            and any(tok[k : k + 2] in ubiquitous_cjk_bigrams for k in range(len(tok) - 1))
        ):
            continue
        if n >= 10 and df >= 2:
            mean_v = np.mean(centered_vecs[idxs], axis=0)
            r_val = float(np.linalg.norm(mean_v))
        else:
            r_val = 1.0

        is_struct = is_struct_tok.get(tok, False)
        if n >= 20:
            if df / n > 0.10 and r_val < 0.30:
                continue
            if df >= 6 and not is_struct and r_val < 0.27:
                continue
            if df >= 6 and is_struct and r_val < 0.18:
                continue

        idf = math.log(1.0 + (n + 1.0) / (df + 0.5))
        boost = 1.25 if is_struct else (1.15 if len(tok) == 4 else (1.08 if len(tok) == 3 else 1.0))
        conc_factor = 0.5 + 0.5 * r_val
        token_idf[tok] = idf * boost * conc_factor
        token_df[tok] = df
        token_R[tok] = r_val

    doc_weights: list[dict[str, float]] = []
    for tf in per_doc_tf:
        wmap: dict[str, float] = {}
        for tok, cnt in tf.items():
            w_idf = token_idf.get(tok)
            if w_idf is not None:
                wmap[tok] = (1.0 + math.log(cnt)) * w_idf
        doc_weights.append(wmap)
    return doc_weights, token_idf, token_df, token_R


def _shares_cjk_bigram(a: str, b: str) -> bool:
    if len(a) < 2 or len(b) < 2:
        return False
    bg_a = {a[i : i + 2] for i in range(len(a) - 1) if "\u4e00" <= a[i] <= "\u9fff"}
    if not bg_a:
        return False
    bg_b = {b[i : i + 2] for i in range(len(b) - 1) if "\u4e00" <= b[i] <= "\u9fff"}
    return bool(bg_a & bg_b)


def _merge_overlapping_cjk_phrases(
    ranked_tokens: Sequence[tuple[str, float]],
    sample_texts: Sequence[str],
    *,
    max_terms: int = 4,
) -> list[str]:
    """
    Synthesize clean, non-redundant human-readable anchor terms without an external tokenizer.
    Prefers clean 2-to-4-char CJK phrases and structured identifiers, suppressing glue-clipped
    fragments and near-duplicate overlapping bigrams.
    """
    if not ranked_tokens:
        return []
    top_pool = [
        (t, s)
        for t, s in ranked_tokens[:32]
        if not (
            _CJK_RUN_RE.fullmatch(t)
            and (t[0] in _CJK_EDGE_GLUE_CHARS or t[-1] in _CJK_EDGE_GLUE_CHARS)
        )
    ] or list(ranked_tokens[:24])
    score_map = dict(top_pool)

    # Prefer verified longer phrases present across cluster texts
    stitched: dict[str, float] = {}
    cjk_cands = [t for t, _ in top_pool[:16] if _CJK_RUN_RE.fullmatch(t) and len(t) <= 3]
    for t1 in cjk_cands:
        for t2 in cjk_cands:
            if t1 == t2:
                continue
            cand = None
            if len(t1) >= 2 and len(t2) >= 2 and t1[-1] == t2[0]:
                cand = t1 + t2[1:]
            elif len(t1) == 2 and len(t2) == 2:
                cand = t1 + t2
            if (
                cand
                and 3 <= len(cand) <= 4
                and cand not in stitched
                and cand[0] not in _CJK_EDGE_GLUE_CHARS
                and cand[-1] not in _CJK_EDGE_GLUE_CHARS
            ):
                hits = sum(1 for txt in sample_texts if cand in txt)
                min_hits = max(2, int(0.20 * len(sample_texts))) if len(sample_texts) >= 4 else 1
                if hits >= min_hits:
                    stitched[cand] = (score_map[t1] + score_map[t2]) * 0.72

    combined = list(stitched.items()) + top_pool
    combined.sort(key=lambda kv: (-kv[1], -len(kv[0]), kv[0]))

    chosen: list[str] = []
    for tok, _ in combined:
        if any(
            tok in prev or prev in tok or _shares_cjk_bigram(tok, prev) for prev in chosen
        ):
            continue
        chosen.append(tok)
        if len(chosen) >= max_terms:
            break
    return chosen


def _compute_csls(sim_mat: np.ndarray, csls_k: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute anti-hubness CSLS(u, v) = 2*sim(u, v) - r_K(u) - r_K(v) over a symmetric similarity matrix."""
    m = sim_mat.shape[0]
    if m <= 2 or csls_k <= 0:
        return sim_mat.copy(), np.zeros(m, dtype=np.float32)
    work = np.asarray(sim_mat, dtype=np.float32).copy()
    np.fill_diagonal(work, -2.0)
    kk = min(csls_k, m - 1)
    top_part = np.partition(work, m - kk, axis=1)[:, m - kk :]
    rk = np.mean(np.maximum(top_part, 0.0), axis=1, dtype=np.float32)
    csls = 2.0 * work - rk[:, None] - rk[None, :]
    np.fill_diagonal(csls, -9.0)
    return csls, rk


def _temporal_affinity(
    a_bounds: tuple[float | None, float | None],
    b_bounds: tuple[float | None, float | None],
    decay_days: float,
) -> float:
    """Return temporal overlap/continuity score in [0.15, 1.0] (1.0 when overlapping)."""
    a0, a1 = a_bounds
    b0, b1 = b_bounds
    if a0 is None or a1 is None or b0 is None or b1 is None:
        return 0.55
    if a0 <= b1 and b0 <= a1:
        return 1.0
    gap_sec = max(b0 - a1, a0 - b1, 0.0)
    gap_days = gap_sec / 86400.0
    return float(max(0.15, math.exp(-gap_days / max(decay_days, 1.0))))


def _anchor_cosine(w1: Mapping[str, float], w2: Mapping[str, float]) -> tuple[float, list[str]]:
    """Compute weighted cosine and shared high-IDF anchor list between two token weight maps."""
    if not w1 or not w2:
        return 0.0, []
    shared = [k for k in w1 if k in w2]
    if not shared:
        return 0.0, []
    dot = sum(w1[k] * w2[k] for k in shared)
    n1 = math.sqrt(sum(v * v for v in w1.values()))
    n2 = math.sqrt(sum(v * v for v in w2.values()))
    if n1 <= 1e-8 or n2 <= 1e-8:
        return 0.0, []
    shared.sort(key=lambda k: -(w1[k] * w2[k]))
    return float(dot / (n1 * n2)), shared


# ---------------------------------------------------------------------------
# Step 1: Updates Folding & Directed SubLine Branch Extraction (Read-Only)
# ---------------------------------------------------------------------------


def _fold_updates_and_extract_sublines(
    store: TrueSpanStore,
    active_blocks: Sequence[StoredSB],
    centered_vecs: np.ndarray,
    doc_anchor_weights: Sequence[dict[str, float]],
    config: ProjectTreeConfig,
    span_timestamps: Mapping[str, str] | None = None,
) -> tuple[list[SubLineNode], np.ndarray, list[dict[str, float]], dict[str, set[str]]]:
    """
    Read-only extraction of `updates`-folded directed `Line` branches (`SubLineNode`) and independent
    active blocks.

    - Preserves every active SB (zero data loss, zero mutation of `store`).
    - Splits oversized multi-branch DAG components along weak semantic cross-topic edges and fork
      boundaries so no single `SubLineNode` starts out as a hairball exceeding `max_tree_share`.
    """
    n_active = len(active_blocks)
    if n_active == 0:
        return [], np.zeros((0, 1), dtype=np.float32), [], {}

    active_ids = {b.global_id for b in active_blocks}
    id_to_idx = {b.global_id: i for i, b in enumerate(active_blocks)}
    max_tree_cap = max(1, int(math.floor(config.max_tree_share * n_active)))
    effective_subline_cap = min(max_tree_cap, max(4, config.max_subline_nodes))

    # 1. Fold `updates` chains into terminal active heads
    head_of: dict[str, str] = {}
    for b in active_blocks:
        cur = b.global_id
        seen = {cur}
        while True:
            nxts = [
                u for u in store.block_by_id[cur].updated_by if u in active_ids and u not in seen
            ]
            if not nxts:
                break
            cur = nxts[-1]
            seen.add(cur)
        head_of[b.global_id] = cur

    folded_members: dict[str, list[str]] = defaultdict(list)
    for b in active_blocks:
        folded_members[head_of[b.global_id]].append(b.global_id)

    head_bounds: dict[str, tuple[float | None, float | None]] = {}
    head_vec: dict[str, np.ndarray] = {}
    for h, gids in folded_members.items():
        ts_starts: list[float] = []
        ts_ends: list[float] = []
        for g in gids:
            s0, s1 = _block_timestamp_bounds(store, store.block_by_id[g], span_timestamps)
            if s0 is not None:
                ts_starts.append(s0)
            if s1 is not None:
                ts_ends.append(s1)
        head_bounds[h] = (min(ts_starts), max(ts_ends)) if ts_starts else (None, None)

        w_sum = np.zeros(centered_vecs.shape[1], dtype=np.float32)
        for g in gids:
            w = 1.0 if g == h else 0.45
            w_sum += w * centered_vecs[id_to_idx[g]]
        norm = float(np.linalg.norm(w_sum))
        head_vec[h] = (w_sum / max(norm, 1e-8)).astype(np.float32)

    # 2. Lift directed `after` edges onto folded heads
    out_adj: dict[str, set[str]] = defaultdict(set)
    in_adj: dict[str, set[str]] = defaultdict(set)
    u_adj: dict[str, set[str]] = defaultdict(set)
    for b in active_blocks:
        hb = head_of[b.global_id]
        for a in b.after:
            if a in active_ids:
                ha = head_of[a]
                if ha != hb:
                    out_adj[ha].add(hb)
                    in_adj[hb].add(ha)
                    u_adj[ha].add(hb)
                    u_adj[hb].add(ha)

    # 3. Extract weakly connected components of folded heads
    all_heads = sorted(folded_members.keys(), key=lambda h: id_to_idx[h])
    visited: set[str] = set()
    raw_components: list[list[str]] = []
    for h in all_heads:
        if h in visited:
            continue
        q = deque([h])
        visited.add(h)
        comp: list[str] = []
        while q:
            cur = q.popleft()
            comp.append(cur)
            for nb in sorted(u_adj[cur], key=lambda x: id_to_idx[x]):
                if nb not in visited:
                    visited.add(nb)
                    q.append(nb)
        comp.sort(key=lambda x: (head_bounds[x][0] or 0.0, id_to_idx[x]))
        raw_components.append(comp)

    # 4. Decompose oversized / multi-branch components into cohesive directed Line branches
    def _split_component_into_branches(comp_heads: list[str]) -> list[list[str]]:
        tot_sbs = sum(len(folded_members[h]) for h in comp_heads)
        if len(comp_heads) <= 1 or (
            len(comp_heads) <= effective_subline_cap and tot_sbs <= max_tree_cap
        ):
            return [comp_heads]

        comp_set = set(comp_heads)
        strong_in: dict[str, list[tuple[float, str]]] = defaultdict(list)
        for u in comp_heads:
            for v in out_adj[u]:
                if v not in comp_set:
                    continue
                ecos = float(np.dot(head_vec[u], head_vec[v]))
                if ecos >= config.branch_weak_edge_cos:
                    strong_in[v].append((ecos, u))

        best_parent: dict[str, str] = {}
        children_of: dict[str, list[str]] = defaultdict(list)
        for v in comp_heads:
            cands = strong_in.get(v)
            if not cands:
                continue
            cands_sorted = sorted(cands, key=lambda x: (-x[0], id_to_idx[x[1]]))
            p = cands_sorted[0][1]
            anc = p
            cycle = False
            steps = 0
            while anc in best_parent and steps < len(comp_heads):
                anc = best_parent[anc]
                steps += 1
                if anc == v:
                    cycle = True
                    break
            if not cycle:
                best_parent[v] = p
                children_of[p].append(v)

        branch_roots = [h for h in comp_heads if h not in best_parent]
        branches: list[list[str]] = []
        assigned: set[str] = set()

        def _trace_from(start_node: str) -> None:
            stack = [start_node]
            while stack:
                root = stack.pop()
                if root in assigned:
                    continue
                cur_branch: list[str] = []
                cur_sbs = 0
                cur: str | None = root
                while cur is not None and cur not in assigned:
                    node_sbs = len(folded_members[cur])
                    if cur_branch and (
                        len(cur_branch) >= effective_subline_cap
                        or cur_sbs + node_sbs > max_tree_cap
                    ):
                        stack.append(cur)
                        break
                    cur_branch.append(cur)
                    cur_sbs += node_sbs
                    assigned.add(cur)

                    kids = [k for k in children_of.get(cur, ()) if k not in assigned]
                    if not kids:
                        cur = None
                    else:
                        kids.sort(
                            key=lambda k: (
                                -float(np.dot(head_vec[cur], head_vec[k])),
                                id_to_idx[k],
                            )
                        )
                        cur = kids[0]
                        for sibling_kid in reversed(kids[1:]):
                            stack.append(sibling_kid)
                if cur_branch:
                    branches.append(cur_branch)

        for r in branch_roots:
            _trace_from(r)
        for h in comp_heads:
            if h not in assigned:
                _trace_from(h)

        # Re-attach small <=3-node twigs onto their highest-affinity `after`-neighbor branch
        # (prevents shredding cohesive project lines into tiny confetti while keeping weak-edge cuts)
        if len(branches) > 1:
            changed = True
            while changed:
                changed = False
                node_to_br = {h: bi for bi, br in enumerate(branches) for h in br}
                br_vecs = []
                for br in branches:
                    v = np.sum([head_vec[h] for h in br], axis=0)
                    br_vecs.append(v / max(float(np.linalg.norm(v)), 1e-8))
                merged_away: set[int] = set()
                for bi in sorted(range(len(branches)), key=lambda i: len(branches[i])):
                    if bi in merged_away or len(branches[bi]) > 3:
                        continue
                    br = branches[bi]
                    br_sbs = sum(len(folded_members[x]) for x in br)
                    best_target = None
                    best_sim = config.branch_weak_edge_cos
                    for h in br:
                        for nb in u_adj[h]:
                            if nb not in comp_set:
                                continue
                            tbi = node_to_br.get(nb)
                            if tbi is None or tbi == bi or tbi in merged_away:
                                continue
                            t_sbs = sum(len(folded_members[x]) for x in branches[tbi])
                            if (
                                len(branches[tbi]) + len(br) > effective_subline_cap
                                or t_sbs + br_sbs > max_tree_cap
                            ):
                                continue
                            sim = max(
                                float(np.dot(head_vec[h], head_vec[nb])),
                                float(np.dot(br_vecs[bi], br_vecs[tbi])),
                            )
                            if sim > best_sim:
                                best_sim = sim
                                best_target = tbi
                    if best_target is not None:
                        branches[best_target].extend(br)
                        for h in br:
                            node_to_br[h] = best_target
                        merged_away.add(bi)
                        changed = True
                if merged_away:
                    branches = [br for bi, br in enumerate(branches) if bi not in merged_away]
            for br in branches:
                br.sort(key=lambda x: (head_bounds[x][0] or 0.0, id_to_idx[x]))
        return branches

    # 5. Materialize `SubLineNode` objects + centroids + high-IDF anchor profiles
    sublines: list[SubLineNode] = []
    subline_vecs: list[np.ndarray] = []
    subline_anchors: list[dict[str, float]] = []
    head_to_subline: dict[str, str] = {}

    for comp in raw_components:
        for br in _split_component_into_branches(comp):
            sid = f"SL{len(sublines) + 1:03d}"
            for h in br:
                head_to_subline[h] = sid

            act_sbs: list[str] = []
            fmap: dict[str, tuple[str, ...]] = {}
            for h in br:
                members = sorted(folded_members[h], key=lambda g: id_to_idx[g])
                fmap[h] = tuple(members)
                act_sbs.extend(members)

            c_acc = np.zeros(centered_vecs.shape[1], dtype=np.float32)
            for h in br:
                c_acc += head_vec[h]
            c_norm = float(np.linalg.norm(c_acc))
            centroid = (c_acc / max(c_norm, 1e-8)).astype(np.float32)

            agg_w: dict[str, float] = defaultdict(float)
            ev_counts: Counter[str] = Counter()
            stg_set: set[str] = set()
            mod_set: set[str] = set()
            sess_set: list[str] = []
            ts_starts: list[float] = []
            ts_ends: list[float] = []

            for gid in act_sbs:
                idx = id_to_idx[gid]
                blk = active_blocks[idx]
                if blk.session_id and blk.session_id not in sess_set:
                    sess_set.append(blk.session_id)
                for tok, w in doc_anchor_weights[idx].items():
                    agg_w[tok] += w
                frame = extract_event_frame(blk.text)
                for vc in frame["verb_classes"]:
                    ev_counts[vc] += 1
                stg_set.update(frame["dev_stages"])
                mod_set.update(frame["module_ids"])
                s0, s1 = _block_timestamp_bounds(store, blk, span_timestamps)
                if s0 is not None:
                    ts_starts.append(s0)
                if s1 is not None:
                    ts_ends.append(s1)

            ranked_a = sorted(agg_w.items(), key=lambda kv: (-kv[1], kv[0]))[:28]
            trimmed_w = dict(ranked_a)
            top_a_names = tuple(k for k, _ in ranked_a[:8])

            br_set = set(br)
            internal_edges = sum(1 for u in br for v in out_adj[u] if v in br_set)
            is_singleton = len(br) == 1 and len(act_sbs) == 1 and internal_edges == 0

            sl = SubLineNode(
                subline_id=sid,
                head_ids=tuple(br),
                active_sb_ids=tuple(act_sbs),
                folded_map=fmap,
                session_ids=tuple(sess_set),
                is_singleton=is_singleton,
                start_ts=min(ts_starts) if ts_starts else None,
                end_ts=max(ts_ends) if ts_ends else None,
                top_anchors=top_a_names,
                event_classes=tuple(k for k, _ in ev_counts.most_common()),
                dev_stages=tuple(sorted(stg_set)),
                module_ids=tuple(sorted(mod_set)),
                internal_edges=internal_edges,
            )
            sublines.append(sl)
            subline_vecs.append(centroid)
            subline_anchors.append(trimmed_w)

    cross_sl_links: dict[str, set[str]] = defaultdict(set)
    for u, vs in out_adj.items():
        su = head_to_subline[u]
        for v in vs:
            sv = head_to_subline[v]
            if su != sv:
                cross_sl_links[su].add(sv)
                cross_sl_links[sv].add(su)

    mat = np.stack(subline_vecs, axis=0) if subline_vecs else np.zeros((0, 1), dtype=np.float32)
    return sublines, mat, subline_anchors, cross_sl_links


# ---------------------------------------------------------------------------
# Public API 1: Surface-1 Bottom-Up Emergent Nested Project Tree Builder
# ---------------------------------------------------------------------------


@dataclass
class _ClusterState:
    cid: int
    subline_indices: list[int]
    active_sb_set: set[str]
    children: list[_ClusterState]
    merge_cohesions: list[float]
    depth: int


def build_emergent_project_trees(
    store: TrueSpanStore,
    encode_fn: Callable[[list[str]], np.ndarray],
    *,
    config: ProjectTreeConfig | None = None,
    precomputed_sb_vecs: Mapping[str, np.ndarray] | np.ndarray | None = None,
    corpus_mean_vec: np.ndarray | None = None,
    span_timestamps: Mapping[str, str] | None = None,
    overview_fn: Callable[[ProjectNode, Mapping[str, StoredSB]], str] | None = None,
    stretches: Sequence[Any] | None = None,
    stretch_links: Sequence[Any] | None = None,
    as_of: str | None = None,
    min_bridge_confidence: float = 0.72,
) -> ProjectTreeForest:
    """
    Build bottom-up emergent Surface-1 nested Project Trees (`ProjectNode -> SubLineNodes -> SBs`)
    strictly read-only over `TrueSpanStore` with zero LLM calls and hard September anti-hairball redlines.

    Optional read-only cognitive overlay (`stretches`, `stretch_links`, `as_of`):
    - Strictly filters stretches (`known_at <= as_of`) and links (`derived_known_at <= as_of`) so
      historical `as_of` views never leak future sleep consolidations.
    - Injects ONLY verified `CROSS_SESSION_BRIDGE` edges (`confidence >= min_bridge_confidence`)
      into agglomeration while keeping hard `<=20%` capacity and cohesion steep-drop guardrails intact.
    - NEVER feeds `SURFACE2_ANALOGY` cross-domain links into clustering; instead preserves them on
      `ProjectTreeForest.cross_tree_analogies` and mounts chronological `stretch_ids` onto each `ProjectNode`.
    """
    cfg = config or ProjectTreeConfig()

    # Filter active blocks, stretches & stretch_links by bitemporal `as_of` cutoff (zero future leak).
    as_of_ep: float | None = None
    if as_of:
        dt_ao = parse_iso_utc(as_of)
        if dt_ao is not None:
            as_of_ep = dt_ao.timestamp()

    def _visible_at_as_of(iso_ts: str | None) -> bool:
        if as_of_ep is None or not iso_ts:
            return True
        dt = parse_iso_utc(str(iso_ts))
        return dt is None or dt.timestamp() <= as_of_ep + 1e-6

    def _block_visible_at_as_of(blk: StoredSB) -> bool:
        if as_of_ep is None:
            return True
        if blk.timestamp:
            return _visible_at_as_of(blk.timestamp)
        for sid in blk.spans:
            sp = store.span_by_id.get(sid)
            if sp is not None and sp.timestamp and not _visible_at_as_of(sp.timestamp):
                return False
        return True

    active_blocks = [
        b
        for b in store.blocks
        if b.lifecycle == "active" and not b.forgets and _block_visible_at_as_of(b)
    ]
    n_active = len(active_blocks)
    if n_active == 0:
        return ProjectTreeForest(
            trees=(),
            sublines={},
            unassigned_subline_ids=(),
            subline_to_tree_ids={},
            sb_to_tree_ids={},
            total_active_sbs=0,
            total_folded_heads=0,
            max_tree_share=0.0,
            shared_subline_count=0,
            blocked_merges_capacity=0,
            blocked_merges_csls_cliff=0,
            bridge_edges_injected=0,
            cross_tree_analogies=(),
        )

    active_ids_as_of = {b.global_id for b in active_blocks}
    visible_stretches: list[Any] = []
    stretch_by_id: dict[str, Any] = {}
    if stretches:
        for st in stretches:
            sid = str(getattr(st, "stretch_id", "") or "").strip()
            if not sid:
                continue
            if not _visible_at_as_of(getattr(st, "known_at", None)):
                continue
            mids = getattr(st, "member_sb_ids", ())
            if mids and not any(m in active_ids_as_of for m in mids):
                continue
            visible_stretches.append(st)
            stretch_by_id[sid] = st

    visible_links: list[Any] = []
    if stretch_links:
        for lk in stretch_links:
            if not _visible_at_as_of(getattr(lk, "derived_known_at", None)):
                continue
            visible_links.append(lk)

    _, centered_vecs = _encode_active_blocks_centered(
        store,
        active_blocks,
        encode_fn,
        precomputed_sb_vecs=precomputed_sb_vecs,
        corpus_mean_vec=corpus_mean_vec,
        center_corpus_mean=cfg.center_corpus_mean,
    )
    doc_anchor_weights, _, _, _ = _build_corpus_anchor_index(active_blocks, centered_vecs)
    sublines, sl_vecs, sl_anchors, cross_sl_links = _fold_updates_and_extract_sublines(
        store,
        active_blocks,
        centered_vecs,
        doc_anchor_weights,
        cfg,
        span_timestamps=span_timestamps,
    )

    m = len(sublines)
    total_folded_heads = sum(len(sl.head_ids) for sl in sublines)
    max_tree_cap = max(1, int(math.floor(cfg.max_tree_share * n_active)))

    cos_mat = np.clip(sl_vecs @ sl_vecs.T, -1.0, 1.0)
    np.fill_diagonal(cos_mat, -2.0)

    clusters: dict[int, _ClusterState] = {
        i: _ClusterState(
            cid=i,
            subline_indices=[i],
            active_sb_set=set(sublines[i].active_sb_ids),
            children=[],
            merge_cohesions=[],
            depth=1,
        )
        for i in range(m)
    }

    def _cluster_centroid(idxs: Sequence[int]) -> np.ndarray:
        weights = np.array(
            [math.sqrt(len(sublines[k].active_sb_ids)) for k in idxs], dtype=np.float32
        )
        v = np.sum(sl_vecs[list(idxs)] * weights[:, None], axis=0)
        return (v / max(float(np.linalg.norm(v)), 1e-8)).astype(np.float32)

    def _cluster_anchor_map(idxs: Sequence[int]) -> dict[str, float]:
        acc: dict[str, float] = defaultdict(float)
        for k in idxs:
            for tok, w in sl_anchors[k].items():
                acc[tok] += w
        return acc

    def _cluster_time_bounds(idxs: Sequence[int]) -> tuple[float | None, float | None]:
        s_vals = [sublines[k].start_ts for k in idxs if sublines[k].start_ts is not None]
        e_vals = [sublines[k].end_ts for k in idxs if sublines[k].end_ts is not None]
        if not s_vals or not e_vals:
            return None, None
        return min(s_vals), max(e_vals)

    # Bottom-up hierarchical agglomeration with dynamic CSLS mutual-kNN & steep-drop gating
    next_cid = m
    blocked_capacity = 0
    blocked_csls_cliff = 0
    recorded_cap_pairs: set[tuple[frozenset[int], frozenset[int]]] = set()
    recorded_cliff_pairs: set[tuple[frozenset[int], frozenset[int]]] = set()

    active_cids: list[int] = list(range(m))
    if m > 0:
        cen_mat = np.stack([_cluster_centroid([i]) for i in range(m)], axis=0).astype(np.float32)
        c_cos = np.clip(cen_mat @ cen_mat.T, -1.0, 1.0).astype(np.float32)
        np.fill_diagonal(c_cos, -2.0)
    else:
        cen_mat = np.zeros((0, sl_vecs.shape[1] if sl_vecs.ndim == 2 else 1), dtype=np.float32)
        c_cos = np.zeros((0, 0), dtype=np.float32)

    anchor_cache: dict[int, dict[str, float]] = {i: dict(sl_anchors[i]) for i in range(m)}
    anchor_norm_cache: dict[int, float] = {
        i: math.sqrt(sum(v * v for v in sl_anchors[i].values())) for i in range(m)
    }
    time_cache: dict[int, tuple[float | None, float | None]] = {
        i: _cluster_time_bounds([i]) for i in range(m)
    }
    sl_id_to_idx = {sublines[i].subline_id: i for i in range(m)}
    sb_to_sl_idx: dict[str, int] = {}
    for i, sl in enumerate(sublines):
        for gid in sl.active_sb_ids:
            sb_to_sl_idx[gid] = i

    explicit_adj: dict[int, set[int]] = defaultdict(set)
    for i in range(m):
        for nb_sl_id in cross_sl_links.get(sublines[i].subline_id, ()):
            j_idx = sl_id_to_idx.get(nb_sl_id)
            if j_idx is not None and j_idx != i:
                explicit_adj[i].add(j_idx)
                explicit_adj[j_idx].add(i)

    # Inject ONLY verified same-domain `CROSS_SESSION_BRIDGE` stretch_links into `bridge_adj`
    # (never `SURFACE2_ANALOGY`, which is strictly cross-project Surface-2).
    bridge_adj: dict[int, set[int]] = defaultdict(set)
    bridge_edges_injected = 0
    if visible_links and stretch_by_id:
        for lk in visible_links:
            if str(getattr(lk, "link_kind", "") or "") != "CROSS_SESSION_BRIDGE":
                continue
            if float(getattr(lk, "confidence", 0.0) or 0.0) < float(min_bridge_confidence):
                continue
            sa = stretch_by_id.get(str(getattr(lk, "stretch_a_id", "") or ""))
            sb = stretch_by_id.get(str(getattr(lk, "stretch_b_id", "") or ""))
            if sa is None or sb is None:
                continue
            sls_a = {sb_to_sl_idx[g] for g in getattr(sa, "member_sb_ids", ()) if g in sb_to_sl_idx}
            sls_b = {sb_to_sl_idx[g] for g in getattr(sb, "member_sb_ids", ()) if g in sb_to_sl_idx}
            for ia in sls_a:
                for ib in sls_b:
                    if ia != ib and ib not in bridge_adj[ia]:
                        bridge_adj[ia].add(ib)
                        bridge_adj[ib].add(ia)
                        explicit_adj[ia].add(ib)
                        explicit_adj[ib].add(ia)
                        bridge_edges_injected += 1

    def _fast_anchor_cos(cid1: int, cid2: int) -> tuple[float, int]:
        w1 = anchor_cache[cid1]
        w2 = anchor_cache[cid2]
        if not w1 or not w2:
            return 0.0, 0
        n1 = anchor_norm_cache[cid1]
        n2 = anchor_norm_cache[cid2]
        if n1 <= 1e-8 or n2 <= 1e-8:
            return 0.0, 0
        if len(w1) > len(w2):
            w1, w2 = w2, w1
        dot = 0.0
        shared_cnt = 0
        for k, v1 in w1.items():
            v2 = w2.get(k)
            if v2 is not None:
                dot += v1 * v2
                shared_cnt += 1
        if shared_cnt == 0:
            return 0.0, 0
        return float(dot / (n1 * n2)), shared_cnt

    while len(clusters) > 1:
        k_cur = len(active_cids)
        c_csls, _ = _compute_csls(c_cos, cfg.csls_k)
        apply_csls = k_cur > 4

        # Vectorized top-K candidate extraction via np.argpartition (O(k^2) C-speed, O(k*mutual_k) Python)
        if apply_csls:
            cand_mask = (c_cos >= cfg.min_centered_cos) & (c_csls >= cfg.min_csls)
            score_mat = np.where(cand_mask, c_csls, -9.0)
        else:
            cand_mask = c_cos >= cfg.min_centered_cos
            score_mat = np.where(cand_mask, c_cos, -9.0)

        kk = min(cfg.mutual_k, k_cur - 1)
        top_cols = np.argpartition(score_mat, k_cur - kk, axis=1)[:, k_cur - kk :]
        row_arange = np.arange(k_cur)[:, None]
        top_valid = cand_mask[row_arange, top_cols]
        top_s_arr = score_mat[row_arange, top_cols]
        top_c_arr = c_cos[row_arange, top_cols]
        active_rows = np.flatnonzero(np.any(top_valid, axis=1))

        # Build dynamic CSLS mutual-kNN + steep-drop neighbor sets over active clusters
        admissible: list[set[int]] = [set() for _ in range(k_cur)]
        for i in active_rows.tolist():
            cols_i = top_cols[i].tolist()
            val_i = top_valid[i].tolist()
            s_i = top_s_arr[i].tolist()
            c_i = top_c_arr[i].tolist()
            cands = [
                (s_i[p], c_i[p], cols_i[p]) for p in range(kk) if val_i[p]
            ]
            if not cands:
                continue
            cands.sort(key=lambda x: (-x[0], -x[1], x[2]))
            top_s = cands[0][0]
            kept: list[tuple[float, float, int]] = []
            for rank, (sij, cij, j) in enumerate(cands):
                if rank > 0:
                    prev_s = kept[-1][0]
                    abs_drop = prev_s - sij
                    rel_ratio = sij / max(top_s, 1e-6) if top_s > 0 else 1.0
                    if abs_drop >= cfg.csls_steep_drop_abs or rel_ratio < cfg.csls_steep_drop_ratio:
                        ka = frozenset(clusters[active_cids[i]].subline_indices)
                        for _, _, dropped_j in cands[rank:]:
                            kb = frozenset(clusters[active_cids[dropped_j]].subline_indices)
                            pair_sig = (ka, kb) if min(ka) < min(kb) else (kb, ka)
                            if pair_sig not in recorded_cliff_pairs:
                                recorded_cliff_pairs.add(pair_sig)
                                blocked_csls_cliff += 1
                        break
                kept.append((sij, cij, j))
            admissible[i] = {j for _, _, j in kept}

        cid_to_pos = {c: pos for pos, c in enumerate(active_cids)}
        # Collect all valid guarded merge candidates; exact 1-by-1 for k_cur <= 200,
        # greedy disjoint top-band matching for large graphs (k_cur > 200) to avoid O(N^3) blowup.
        valid_pairs: list[tuple[float, int, int, int, int, float]] = []

        min_bridge_cos = min(cfg.min_centered_cos, 0.25)
        for i in range(k_cur):
            cid_i = active_cids[i]
            adm_i = admissible[i]
            exp_nbs = explicit_adj.get(cid_i)
            br_nbs = bridge_adj.get(cid_i)
            cand_js: set[int] = {j for j in adm_i if j > i and i in admissible[j]}
            if exp_nbs:
                for nb_cid in exp_nbs:
                    j_pos = cid_to_pos.get(nb_cid)
                    if j_pos is not None and j_pos > i:
                        cand_js.add(j_pos)
            if not cand_js:
                continue

            ca = clusters[cid_i]
            tb_i = time_cache[cid_i]
            for j in sorted(cand_js):
                cid_j = active_cids[j]
                has_explicit = bool(exp_nbs and cid_j in exp_nbs)
                has_bridge = bool(br_nbs and cid_j in br_nbs)
                cij = float(c_cos[i, j])
                eff_min_cos = min_bridge_cos if has_bridge else cfg.min_centered_cos
                if cij < eff_min_cos:
                    continue
                cb = clusters[cid_j]

                # Hard <= 20% single-tree capacity guardrail
                if len(ca.active_sb_set | cb.active_sb_set) > max_tree_cap:
                    ka = frozenset(ca.subline_indices)
                    kb = frozenset(cb.subline_indices)
                    pair_sig = (ka, kb) if min(ka) < min(kb) else (kb, ka)
                    if pair_sig not in recorded_cap_pairs:
                        recorded_cap_pairs.add(pair_sig)
                        blocked_capacity += 1
                    continue

                # Anti-chaining / anti-snake floor across constituent sublines
                if len(ca.subline_indices) == 1 and len(cb.subline_indices) == 1:
                    c_val = float(cos_mat[ca.subline_indices[0], cb.subline_indices[0]])
                    min_cos = c_val
                    avg_cos = c_val
                else:
                    cross_sub = cos_mat[np.ix_(ca.subline_indices, cb.subline_indices)]
                    min_cos = float(np.min(cross_sub))
                    avg_cos = float(np.mean(cross_sub))
                if min_cos < cfg.min_complete_cos and not has_explicit:
                    continue

                # High-IDF domain entity anchor sharing gate (verified CROSS_SESSION_BRIDGE may bridge vocabulary drift)
                a_cos, shared_cnt = _fast_anchor_cos(cid_i, cid_j)
                if not has_bridge and (shared_cnt < cfg.min_shared_anchors or a_cos < cfg.min_anchor_cos):
                    continue

                # Merge cohesion steep-drop gate (blocks bridging two distinct tight projects)
                if ca.merge_cohesions and cb.merge_cohesions:
                    int_coh = min(
                        float(np.mean(ca.merge_cohesions)), float(np.mean(cb.merge_cohesions))
                    )
                    if (int_coh - cij) >= cfg.csls_steep_drop_abs or (
                        int_coh > 0 and cij < cfg.csls_steep_drop_ratio * int_coh
                    ):
                        ka = frozenset(ca.subline_indices)
                        kb = frozenset(cb.subline_indices)
                        pair_sig = (ka, kb) if min(ka) < min(kb) else (kb, ka)
                        if pair_sig not in recorded_cliff_pairs:
                            recorded_cliff_pairs.add(pair_sig)
                            blocked_csls_cliff += 1
                        continue

                t_aff = _temporal_affinity(tb_i, time_cache[cid_j], cfg.temporal_decay_days)
                sij_bonus = 0.05 * max(float(c_csls[i, j]), 0.0) if apply_csls else 0.0
                exp_bonus = 0.05 if has_explicit else 0.0
                score = (
                    0.56 * cij + 0.22 * a_cos + 0.14 * t_aff + 0.08 * max(avg_cos, 0.0)
                    + sij_bonus + exp_bonus
                )
                valid_pairs.append((score, cid_i, cid_j, i, j, cij))

        if not valid_pairs:
            break

        valid_pairs.sort(key=lambda x: (-x[0], x[1], x[2]))
        if k_cur <= 200:
            merges_this_pass = [valid_pairs[0]]
        else:
            top_score_pass = valid_pairs[0][0]
            min_batch_score = top_score_pass * 0.88
            used_cids: set[int] = set()
            merges_this_pass = []
            for vp in valid_pairs:
                sc, c_a, c_b, _, _, _ = vp
                if merges_this_pass and sc < min_batch_score:
                    break
                if c_a in used_cids or c_b in used_cids:
                    continue
                used_cids.add(c_a)
                used_cids.add(c_b)
                merges_this_pass.append(vp)

        removed_pos: set[int] = set()
        new_cids_batch: list[int] = []
        new_cens_batch: list[np.ndarray] = []

        for _, cid_a, cid_b, ia, ib, best_cen_cos in merges_this_pass:
            removed_pos.add(ia)
            removed_pos.add(ib)
            ca = clusters.pop(cid_a)
            cb = clusters.pop(cid_b)
            merged_indices = sorted(ca.subline_indices + cb.subline_indices)
            merged_sbs = ca.active_sb_set | cb.active_sb_set
            merged_cohs = ca.merge_cohesions + cb.merge_cohesions + [best_cen_cos]

            if len(ca.subline_indices) >= 2 and len(cb.subline_indices) >= 2:
                wrapped: list[_ClusterState] = []
                for ch in (ca, cb):
                    if ch.depth >= cfg.max_depth and ch.children:
                        wrapped.extend(ch.children)
                    else:
                        wrapped.append(ch)
                new_children = wrapped
                new_depth = min(cfg.max_depth, 3)
            else:
                new_children = ca.children + cb.children
                new_depth = max(2, ca.depth, cb.depth)

            clusters[next_cid] = _ClusterState(
                cid=next_cid,
                subline_indices=merged_indices,
                active_sb_set=merged_sbs,
                children=new_children,
                merge_cohesions=merged_cohs,
                depth=new_depth,
            )
            new_cids_batch.append(next_cid)
            new_cens_batch.append(_cluster_centroid(merged_indices))

            amap_a = anchor_cache.pop(cid_a)
            amap_b = anchor_cache.pop(cid_b)
            anchor_norm_cache.pop(cid_a, None)
            anchor_norm_cache.pop(cid_b, None)
            new_amap = dict(amap_a)
            for tok, w in amap_b.items():
                new_amap[tok] = new_amap.get(tok, 0.0) + w
            anchor_cache[next_cid] = new_amap
            anchor_norm_cache[next_cid] = math.sqrt(sum(v * v for v in new_amap.values()))

            tba = time_cache.pop(cid_a)
            tbb = time_cache.pop(cid_b)
            starts = [x for x in (tba[0], tbb[0]) if x is not None]
            ends = [x for x in (tba[1], tbb[1]) if x is not None]
            time_cache[next_cid] = (min(starts), max(ends)) if (starts and ends) else (None, None)

            nb_a = explicit_adj.pop(cid_a, set())
            nb_b = explicit_adj.pop(cid_b, set())
            merged_nbs = (nb_a | nb_b) - {cid_a, cid_b}
            for nb in merged_nbs:
                explicit_adj[nb].discard(cid_a)
                explicit_adj[nb].discard(cid_b)
                explicit_adj[nb].add(next_cid)
            if merged_nbs:
                explicit_adj[next_cid] = merged_nbs

            br_a = bridge_adj.pop(cid_a, set())
            br_b = bridge_adj.pop(cid_b, set())
            merged_br = (br_a | br_b) - {cid_a, cid_b}
            for nb in merged_br:
                bridge_adj[nb].discard(cid_a)
                bridge_adj[nb].discard(cid_b)
                bridge_adj[nb].add(next_cid)
            if merged_br:
                bridge_adj[next_cid] = merged_br

            next_cid += 1

        # Incrementally update centroid & cosine matrices for all merges in this pass
        keep = np.ones(k_cur, dtype=bool)
        for rp in removed_pos:
            keep[rp] = False
        cen_kept = cen_mat[keep]
        new_cen_mat = np.stack(new_cens_batch, axis=0).astype(np.float32)
        n_kept = cen_kept.shape[0]
        n_new = new_cen_mat.shape[0]
        k_new = n_kept + n_new
        next_cos = np.empty((k_new, k_new), dtype=np.float32)
        if n_kept > 0:
            next_cos[:n_kept, :n_kept] = c_cos[np.ix_(keep, keep)]
            cross_new = np.clip(cen_kept @ new_cen_mat.T, -1.0, 1.0).astype(np.float32)
            next_cos[:n_kept, n_kept:] = cross_new
            next_cos[n_kept:, :n_kept] = cross_new.T
        new_self = np.clip(new_cen_mat @ new_cen_mat.T, -1.0, 1.0).astype(np.float32)
        np.fill_diagonal(new_self, -2.0)
        next_cos[n_kept:, n_kept:] = new_self
        c_cos = next_cos
        cen_mat = np.vstack([cen_kept, new_cen_mat]) if n_kept > 0 else new_cen_mat
        active_cids = [c for idx_c, c in enumerate(active_cids) if idx_c not in removed_pos]
        active_cids.extend(new_cids_batch)

    # Partition into emergent top-level trees vs unassigned isolated singletons
    primary_clusters: list[_ClusterState] = []
    unassigned_sl_indices: list[int] = []
    for cl in clusters.values():
        if len(cl.active_sb_set) >= cfg.min_tree_sbs:
            primary_clusters.append(cl)
        else:
            unassigned_sl_indices.extend(cl.subline_indices)

    primary_clusters.sort(key=lambda c: (-len(c.active_sb_set), c.subline_indices[0]))

    # Phase 2: Non-Exclusive Secondary Mounting (`<= max_trees_per_subline`, default 2)
    sl_to_primary_tidx: dict[int, int] = {}
    for tidx, cl in enumerate(primary_clusters):
        for sl_idx in cl.subline_indices:
            sl_to_primary_tidx[sl_idx] = tidx

    tree_sublines: list[list[int]] = [list(cl.subline_indices) for cl in primary_clusters]
    tree_shared_sublines: list[list[int]] = [[] for _ in primary_clusters]
    tree_active_sbs: list[set[str]] = [set(cl.active_sb_set) for cl in primary_clusters]

    if cfg.max_trees_per_subline >= 2 and len(primary_clusters) >= 2:
        tree_centroids = [_cluster_centroid(idxs) for idxs in tree_sublines]
        tree_anchor_maps = [_cluster_anchor_map(idxs) for idxs in tree_sublines]
        tree_sl_sets = [set(idxs) for idxs in tree_sublines]

        max_shared_sl_sbs = max(3, int(0.08 * n_active))
        mounted_counts: dict[int, int] = {
            sl_idx: (1 if sl_idx in sl_to_primary_tidx else 0) for sl_idx in range(m)
        }

        for sl_idx in range(m):
            if mounted_counts[sl_idx] >= cfg.max_trees_per_subline:
                continue
            sl = sublines[sl_idx]
            if len(sl.active_sb_ids) > max_shared_sl_sbs:
                continue
            primary_tidx = sl_to_primary_tidx.get(sl_idx)
            if primary_tidx is not None:
                # Leave-one-out primary centroid prevents self-inflation bias on shared infra sublines
                other_primary = [k for k in tree_sublines[primary_tidx] if k != sl_idx]
                primary_ref = (
                    _cluster_centroid(other_primary)
                    if other_primary
                    else tree_centroids[primary_tidx]
                )
                primary_cos = float(np.dot(sl_vecs[sl_idx], primary_ref))
            else:
                primary_cos = 0.0

            sec_cands: list[tuple[float, int]] = []
            for tidx in range(len(primary_clusters)):
                if tidx == primary_tidx or sl_idx in tree_sl_sets[tidx]:
                    continue
                if len(tree_active_sbs[tidx] | set(sl.active_sb_ids)) > max_tree_cap:
                    continue
                t_cos = float(np.dot(sl_vecs[sl_idx], tree_centroids[tidx]))
                if t_cos < cfg.secondary_mount_cos:
                    continue
                a_cos, shared_a = _anchor_cosine(sl_anchors[sl_idx], tree_anchor_maps[tidx])
                if len(shared_a) < cfg.min_shared_anchors or a_cos < cfg.min_anchor_cos:
                    continue

                has_x_link = any(
                    sublines[other_i].subline_id in cross_sl_links.get(sl.subline_id, ())
                    for other_i in tree_sl_sets[tidx]
                )
                if primary_tidx is not None and not has_x_link:
                    if t_cos < cfg.secondary_mount_rel_ratio * max(primary_cos, 1e-6):
                        continue
                min_to_tree = float(np.min(cos_mat[sl_idx, list(tree_sl_sets[tidx])]))
                if min_to_tree < cfg.min_complete_cos and not has_x_link:
                    continue
                sec_cands.append((0.65 * t_cos + 0.35 * a_cos, tidx))

            sec_cands.sort(reverse=True)
            for _, tidx in sec_cands:
                if mounted_counts[sl_idx] >= cfg.max_trees_per_subline:
                    break
                if len(tree_active_sbs[tidx] | set(sl.active_sb_ids)) > max_tree_cap:
                    continue
                tree_sublines[tidx].append(sl_idx)
                tree_shared_sublines[tidx].append(sl_idx)
                tree_sl_sets[tidx].add(sl_idx)
                tree_active_sbs[tidx].update(sl.active_sb_ids)
                mounted_counts[sl_idx] += 1

        unassigned_sl_indices = [i for i in unassigned_sl_indices if mounted_counts[i] == 0]

    # Deterministic zero-LLM root signature synthesis & ProjectNode hierarchy materialization
    sb_by_id = {b.global_id: b for b in active_blocks}

    def _synthesize_signature(sl_idxs: Sequence[int]) -> tuple[str, tuple[str, ...]]:
        sl_cov: Counter[str] = Counter()
        total_w: dict[str, float] = defaultdict(float)
        for k in sl_idxs:
            for tok, w in sl_anchors[k].items():
                sl_cov[tok] += 1
                total_w[tok] += w
        n_sl = len(sl_idxs)
        scored: list[tuple[str, float]] = []
        for tok, w in total_w.items():
            cov_mult = (1.0 + 0.65 * (sl_cov[tok] - 1)) if n_sl >= 2 else 1.0
            scored.append((tok, w * cov_mult))
        scored.sort(key=lambda kv: (-kv[1], kv[0]))
        sample_texts = [
            sb_by_id[gid].text
            for k in sl_idxs
            for gid in sublines[k].active_sb_ids
            if gid in sb_by_id
        ]
        terms = _merge_overlapping_cjk_phrases(scored, sample_texts, max_terms=4)
        if not terms:
            first_gid = sublines[sl_idxs[0]].head_ids[0]
            terms = [
                t for t in tokenize_mixed(sb_by_id[first_gid].text) if len(t) >= 2 and not t.startswith("~")
            ][:3] or [
                first_gid
            ]
        return " · ".join(terms), tuple(terms)

    def _mean_cohesion(sl_idxs: Sequence[int]) -> float:
        if len(sl_idxs) <= 1:
            return 1.0
        sub = cos_mat[np.ix_(list(sl_idxs), list(sl_idxs))]
        tri = sub[np.triu_indices(len(sl_idxs), k=1)]
        return float(np.mean(tri)) if len(tri) else 1.0

    def _build_node(
        node_id: str,
        sl_idxs: Sequence[int],
        shared_idxs: Sequence[int],
        child_states: Sequence[_ClusterState],
        *,
        is_root: bool,
    ) -> ProjectNode:
        uniq_sbs = sorted(
            {gid for k in sl_idxs for gid in sublines[k].active_sb_ids},
            key=lambda g: (
                store.block_by_id[g].timestamp if g in store.block_by_id else "",
                g,
            ),
        )
        sig, root_anchors = _synthesize_signature(sl_idxs)
        t0, t1 = _cluster_time_bounds(sl_idxs)
        child_nodes: list[ProjectNode] = []
        if is_root and child_states:
            valid_children = [ch for ch in child_states if len(ch.subline_indices) >= 2]
            if len(valid_children) >= 2:
                for c_idx, ch in enumerate(
                    sorted(
                        valid_children,
                        key=lambda c: (-len(c.active_sb_set), c.subline_indices[0]),
                    )
                ):
                    child_nodes.append(
                        _build_node(
                            f"{node_id}.{c_idx + 1}",
                            ch.subline_indices,
                            (),
                            (),
                            is_root=False,
                        )
                    )
        depth = 3 if child_nodes else 2
        uniq_sb_set = set(uniq_sbs)
        matched_stretches = [
            st
            for st in visible_stretches
            if any(gid in uniq_sb_set for gid in getattr(st, "member_sb_ids", ()))
        ]
        matched_stretches.sort(
            key=lambda s: (
                str(getattr(s, "occurred_start", "") or ""),
                str(getattr(s, "occurred_end", "") or ""),
                str(getattr(s, "stretch_id", "") or ""),
            )
        )
        node_stretch_ids = tuple(str(getattr(s, "stretch_id", "")) for s in matched_stretches)
        node_st_set = set(node_stretch_ids)
        node_bridge_ids = tuple(
            str(getattr(lk, "link_id", ""))
            for lk in visible_links
            if str(getattr(lk, "link_kind", "") or "") == "CROSS_SESSION_BRIDGE"
            and str(getattr(lk, "stretch_a_id", "") or "") in node_st_set
            and str(getattr(lk, "stretch_b_id", "") or "") in node_st_set
        )
        node = ProjectNode(
            tree_id=node_id,
            depth=depth,
            root_signature=sig,
            root_anchors=root_anchors,
            children=tuple(child_nodes),
            subline_ids=tuple(sublines[k].subline_id for k in sl_idxs),
            shared_subline_ids=tuple(sublines[k].subline_id for k in shared_idxs),
            active_sb_ids=tuple(uniq_sbs),
            active_sb_share=len(uniq_sbs) / max(n_active, 1),
            mean_cohesion=_mean_cohesion(sl_idxs),
            start_ts=t0,
            end_ts=t1,
            overview=None,
            stretch_ids=node_stretch_ids,
            bridge_link_ids=node_bridge_ids,
        )
        if is_root and overview_fn is not None:
            ov = overview_fn(node, sb_by_id)
            node = ProjectNode(
                tree_id=node.tree_id,
                depth=node.depth,
                root_signature=node.root_signature,
                root_anchors=node.root_anchors,
                children=node.children,
                subline_ids=node.subline_ids,
                shared_subline_ids=node.shared_subline_ids,
                active_sb_ids=node.active_sb_ids,
                active_sb_share=node.active_sb_share,
                mean_cohesion=node.mean_cohesion,
                start_ts=node.start_ts,
                end_ts=node.end_ts,
                overview=ov,
                stretch_ids=node.stretch_ids,
                bridge_link_ids=node.bridge_link_ids,
            )
        return node

    trees: list[ProjectNode] = []
    sl_to_trees: dict[str, list[str]] = defaultdict(list)
    sb_to_trees: dict[str, list[str]] = defaultdict(list)

    for tidx, cl in enumerate(primary_clusters):
        tid = f"PT{tidx + 1:02d}"
        node = _build_node(
            tid,
            tree_sublines[tidx],
            tree_shared_sublines[tidx],
            cl.children,
            is_root=True,
        )
        trees.append(node)
        for sl_id in node.subline_ids:
            sl_to_trees[sl_id].append(tid)
        for gid in node.active_sb_ids:
            sb_to_trees[gid].append(tid)

    # Project `SURFACE2_ANALOGY` links as cross-tree annotations (strictly outside tree clustering).
    stretch_to_trees: dict[str, list[str]] = {}
    for st in visible_stretches:
        sid = str(getattr(st, "stretch_id", "") or "")
        t_list: list[str] = []
        for gid in getattr(st, "member_sb_ids", ()):
            for tid in sb_to_trees.get(gid, ()):
                if tid not in t_list:
                    t_list.append(tid)
        if t_list:
            stretch_to_trees[sid] = t_list

    cross_tree_analogies: list[dict[str, Any]] = []
    for lk in visible_links:
        if str(getattr(lk, "link_kind", "") or "") != "SURFACE2_ANALOGY":
            continue
        sa_id = str(getattr(lk, "stretch_a_id", "") or "")
        sb_id = str(getattr(lk, "stretch_b_id", "") or "")
        ta = stretch_to_trees.get(sa_id, [])
        tb = stretch_to_trees.get(sb_id, [])
        cross_tree_analogies.append(
            {
                "link_id": str(getattr(lk, "link_id", "") or ""),
                "stretch_a_id": sa_id,
                "stretch_b_id": sb_id,
                "tree_a_ids": ta,
                "tree_b_ids": tb,
                "confidence": round(float(getattr(lk, "confidence", 0.0) or 0.0), 4),
                "slot_alignment": dict(getattr(lk, "slot_alignment", None) or {}),
                "rationale": str(getattr(lk, "rationale", "") or ""),
                "derived_known_at": str(getattr(lk, "derived_known_at", "") or ""),
            }
        )

    max_share = max((t.active_sb_share for t in trees), default=0.0)
    shared_count = sum(1 for tids in sl_to_trees.values() if len(tids) >= 2)

    return ProjectTreeForest(
        trees=tuple(trees),
        sublines={sl.subline_id: sl for sl in sublines},
        unassigned_subline_ids=tuple(
            sublines[i].subline_id for i in sorted(unassigned_sl_indices)
        ),
        subline_to_tree_ids={k: tuple(v) for k, v in sl_to_trees.items()},
        sb_to_tree_ids={k: tuple(v) for k, v in sb_to_trees.items()},
        total_active_sbs=n_active,
        total_folded_heads=total_folded_heads,
        max_tree_share=max_share,
        shared_subline_count=shared_count,
        blocked_merges_capacity=blocked_capacity,
        blocked_merges_csls_cliff=blocked_csls_cliff,
        bridge_edges_injected=bridge_edges_injected,
        cross_tree_analogies=tuple(cross_tree_analogies),
    )


# ---------------------------------------------------------------------------
# Surface-1 vs Surface-3 Boundary Orthogonality Classifier
# ---------------------------------------------------------------------------


def _build_causal_reachability(
    store: TrueSpanStore,
    active_ids: set[str],
    max_hops: int,
) -> dict[str, set[str]]:
    """
    Build symmetric reachability map over `after` and `updates` edges up to `max_hops`.
    Any pair `(u, v)` with `v in reach[u]` has a causal/evolutionary relationship and MUST NOT
    co-exist in a Surface-3 independent recurring event cohort.
    """
    fwd: dict[str, set[str]] = defaultdict(set)
    bwd: dict[str, set[str]] = defaultdict(set)
    for gid in active_ids:
        b = store.block_by_id[gid]
        for prev in b.after + b.updates:
            if prev in active_ids and prev != gid:
                fwd[prev].add(gid)
                bwd[gid].add(prev)
        for nxt in b.continued_by + b.updated_by:
            if nxt in active_ids and nxt != gid:
                fwd[gid].add(nxt)
                bwd[nxt].add(gid)

    reach: dict[str, set[str]] = defaultdict(set)
    for start in active_ids:
        q: deque[tuple[str, int]] = deque([(start, 0)])
        seen = {start}
        while q:
            cur, d = q.popleft()
            if d >= max_hops:
                continue
            for nb in fwd.get(cur, ()):
                if nb not in seen:
                    seen.add(nb)
                    reach[start].add(nb)
                    reach[nb].add(start)
                    q.append((nb, d + 1))
        for nb in bwd.get(start, ()):
            reach[start].add(nb)
            reach[nb].add(start)
    return reach


def classify_domain_surface_orthogonality(
    store: TrueSpanStore,
    sb_ids: Sequence[str],
    *,
    project_forest: ProjectTreeForest | None = None,
    max_causal_hops: int = 3,
    precomputed_reach: Mapping[str, set[str]] | None = None,
) -> dict[str, Any]:
    """
    Classify whether a same-domain set of active SBs belongs to `surface1_project_tree`
    (causal evolution or upstream/downstream module-division progression) vs
    `surface3_recurring_cohort` (independent recurring events across >= 3 sessions).
    """
    active_ids = {b.global_id for b in store.blocks if b.lifecycle == "active"}
    valid_ids = [gid for gid in sb_ids if gid in active_ids]
    if len(valid_ids) < 2:
        return {
            "surface": "insufficient",
            "reason": "fewer_than_2_active_sbs",
            "has_causal_edges": False,
            "causal_pairs": 0,
            "distinct_sessions": len({store.block_by_id[g].session_id for g in valid_ids}),
            "dominant_event_class": "",
            "dev_stage_spread": 0,
            "unique_module_ratio": 0.0,
        }

    reach = (
        precomputed_reach
        if precomputed_reach is not None
        else _build_causal_reachability(store, active_ids, max_causal_hops)
    )
    causal_pairs = 0
    for i, u in enumerate(valid_ids):
        for v in valid_ids[i + 1 :]:
            if v in reach.get(u, ()):
                causal_pairs += 1

    sessions = {
        store.block_by_id[g].session_id for g in valid_ids if store.block_by_id[g].session_id
    }
    frames = [extract_event_frame(store.block_by_id[g].text) for g in valid_ids]

    non_dev_counts: Counter[str] = Counter()
    dev_hits = 0
    all_stages: set[str] = set()
    staged_blocks = 0
    mod_doc_freq: Counter[str] = Counter()
    blocks_with_mods = 0

    for fr in frames:
        vcs = set(fr["verb_classes"])
        for c in vcs & _NON_DEV_RECURRING_CLASSES:
            non_dev_counts[c] += 1
        if "dev_progression" in vcs:
            dev_hits += 1
        if fr["dev_stages"]:
            staged_blocks += 1
            all_stages.update(fr["dev_stages"])
        if fr["module_ids"]:
            blocks_with_mods += 1
            for m_id in set(fr["module_ids"]):
                mod_doc_freq[m_id] += 1

    n = len(valid_ids)
    unique_mods = sum(1 for _, cnt in mod_doc_freq.items() if cnt == 1)
    total_mods = max(len(mod_doc_freq), 1)
    unique_mod_ratio = unique_mods / total_mods if mod_doc_freq else 0.0

    best_non_dev_cls, best_non_dev_cnt = (
        non_dev_counts.most_common(1)[0] if non_dev_counts else ("", 0)
    )
    non_dev_consistency = best_non_dev_cnt / n
    dev_ratio = dev_hits / n
    stage_ratio = staged_blocks / n

    same_tree_ratio = 0.0
    distinct_sublines_in_tree = 0
    if project_forest is not None:
        tree_votes: Counter[str] = Counter()
        for gid in valid_ids:
            for tid in project_forest.sb_to_tree_ids.get(gid, ()):
                tree_votes[tid] += 1
        if tree_votes:
            top_tid, top_tcnt = tree_votes.most_common(1)[0]
            same_tree_ratio = top_tcnt / n
            sl_hits: set[str] = set()
            for sl_id, sl in project_forest.sublines.items():
                if top_tid in project_forest.subline_to_tree_ids.get(sl_id, ()):
                    if any(g in sl.active_sb_ids for g in valid_ids):
                        sl_hits.add(sl_id)
            distinct_sublines_in_tree = len(sl_hits)

    if causal_pairs > 0:
        return {
            "surface": "surface1_project_tree",
            "reason": "explicit_causal_after_or_updates_edges",
            "has_causal_edges": True,
            "causal_pairs": causal_pairs,
            "distinct_sessions": len(sessions),
            "dominant_event_class": best_non_dev_cls or ("dev_progression" if dev_hits else ""),
            "dev_stage_spread": len(all_stages),
            "unique_module_ratio": round(unique_mod_ratio, 4),
        }

    # Unlinked engineering/research progression: upstream/downstream module division or lifecycle
    # stages without a pure non-engineering recurring event frame (correction/routine/social/shutdown).
    pure_non_eng_cls = best_non_dev_cls in {
        "correction_audit",
        "routine_log",
        "social_interaction",
        "shutdown_cancel",
    }
    is_module_division_progression = (
        dev_ratio >= 0.50
        and not (pure_non_eng_cls and non_dev_consistency >= 0.65)
        and (
            (len(all_stages) >= 2 and stage_ratio >= 0.50 and (non_dev_consistency < 0.65 or dev_ratio >= 0.70))
            or (blocks_with_mods >= max(2, int(0.50 * n)) and unique_mod_ratio >= 0.50 and dev_ratio >= 0.65)
            or (same_tree_ratio >= 0.65 and distinct_sublines_in_tree >= 2 and non_dev_consistency < 0.65)
        )
    )
    if is_module_division_progression:
        return {
            "surface": "surface1_project_tree",
            "reason": "unlinked_upstream_downstream_module_progression",
            "has_causal_edges": False,
            "causal_pairs": 0,
            "distinct_sessions": len(sessions),
            "dominant_event_class": "dev_progression",
            "dev_stage_spread": len(all_stages),
            "unique_module_ratio": round(unique_mod_ratio, 4),
        }

    if len(sessions) < 3:
        return {
            "surface": "insufficient",
            "reason": "fewer_than_3_distinct_sessions",
            "has_causal_edges": False,
            "causal_pairs": 0,
            "distinct_sessions": len(sessions),
            "dominant_event_class": best_non_dev_cls,
            "dev_stage_spread": len(all_stages),
            "unique_module_ratio": round(unique_mod_ratio, 4),
        }

    return {
        "surface": "surface3_recurring_cohort",
        "reason": "independent_cross_session_recurring_events",
        "has_causal_edges": False,
        "causal_pairs": 0,
        "distinct_sessions": len(sessions),
        "dominant_event_class": best_non_dev_cls or "recurring_episode",
        "dev_stage_spread": len(all_stages),
        "unique_module_ratio": round(unique_mod_ratio, 4),
    }


# ---------------------------------------------------------------------------
# Public API 2: Label-Free Geometric Surface-3 Recurring Event Cohort Discovery
# ---------------------------------------------------------------------------


def _build_safe_readout_labels(
    sig_terms: Sequence[str],
    event_cls: str,
    anchor_hint: str | None = None,
) -> tuple[str, tuple[str, ...]]:
    """
    Build deterministic signature & high-precision `all_labels` for `TrueSpanReadout`
    (`best_lbl_ov >= 0.50`).

    Enforces two anti-false-trigger invariants on every emitted label:
    1. Contains at least 3 `>= 2`-char tokens in `tokenize_mixed` (so `>= 0.50` always requires
       matching `>= 2` tokens).
    2. Never lets a single constituent term dominate `> 50%` of the label's tokens (so a single
       4-char CJK entity noun alone cannot satisfy `best_lbl_ov >= 0.50` without co-occurring
       context or event-class cues).
    """
    clean_terms = list(dict.fromkeys(t for t in sig_terms if t))
    if not clean_terms:
        clean_terms = [event_cls]
    signature = " ".join(clean_terms[:3])

    def _toks(s: str) -> set[str]:
        return {t for t in tokenize_mixed(s) if len(t) >= 2 and not t.startswith("~")}

    def _is_balanced_label(parts: Sequence[str]) -> bool:
        uniq_parts = [p for p in dict.fromkeys(parts) if p]
        if len(uniq_parts) < 2:
            return False
        full_t = _toks(" ".join(uniq_parts))
        if len(full_t) < 3:
            return False
        max_part_t = max((len(_toks(p)) for p in uniq_parts), default=0)
        return (max_part_t / len(full_t)) <= 0.50 + 1e-9

    cands: list[str] = []
    if _is_balanced_label(clean_terms[:3]):
        cands.append(signature)

    cls_hint = _EVENT_CLASS_LABEL_HINT.get(event_cls, "")
    hint_clean = (
        anchor_hint
        if (
            anchor_hint
            and len(_toks(anchor_hint)) >= 1
            and not (
                _CJK_RUN_RE.fullmatch(anchor_hint)
                and (
                    anchor_hint[0] in _CJK_EDGE_GLUE_CHARS
                    or anchor_hint[-1] in _CJK_EDGE_GLUE_CHARS
                )
            )
        )
        else ""
    )
    lead = hint_clean or clean_terms[0]
    if lead:
        sec = next((t for t in clean_terms if t != lead and t != cls_hint), "")
        if cls_hint and cls_hint not in lead:
            if sec and _is_balanced_label([lead, sec, cls_hint]):
                cands.append(f"{lead} {sec} {cls_hint}")
            elif _is_balanced_label([lead, cls_hint]):
                cands.append(f"{lead} {cls_hint}")
        elif sec and _is_balanced_label([lead, sec]):
            cands.append(f"{lead} {sec}")

    if not cands:
        padded = f"{signature} {cls_hint}".strip() if (cls_hint and cls_hint not in signature) else signature
        cands.append(padded)

    return signature, tuple(dict.fromkeys(cands[:2]))


def discover_unlabeled_surface3_cohorts(
    store: TrueSpanStore,
    encode_fn: Callable[[list[str]], np.ndarray],
    *,
    config: Surface3DiscoveryConfig | None = None,
    project_forest: ProjectTreeForest | None = None,
    existing_surface3_groups: Sequence[Mapping[str, Any]] | None = None,
    precomputed_sb_vecs: Mapping[str, np.ndarray] | np.ndarray | None = None,
    corpus_mean_vec: np.ndarray | None = None,
) -> Surface3DiscoveryResult:
    """
    Discover label-free geometric Surface-3 recurring independent event cohorts strictly read-only
    over `TrueSpanStore` (never reads `StoredSB.facets`).

    Every admitted cohort strictly satisfies:
    1. `centered_matter_cos(member, cohort_centroid) >= config.min_centered_cos` (default `0.52`).
    2. Consistent non-dev action-verb / event-structure frame across members.
    3. `>= config.min_distinct_sessions` (default `3`) independent `session_id`s.
    4. Zero direct or `<= max_causal_hops` `after` / `updates` causal edges between any two members.
    5. Passes Surface-1 vs Surface-3 orthogonality guard (blocks unlinked project progression chains).
    """
    cfg = config or Surface3DiscoveryConfig()
    active_blocks = [b for b in store.blocks if b.lifecycle == "active"]
    n_active = len(active_blocks)
    if n_active < cfg.min_distinct_sessions:
        return Surface3DiscoveryResult((), 0, 0, 0, 0)

    active_ids = {b.global_id for b in active_blocks}
    store_id_to_bi = {b.global_id: idx for idx, b in enumerate(store.blocks)}

    # Anchor concentration R(t) is computed in zero-mean SB space; similarity uses corpus_mean_vec
    raw_vecs, sb_zero_cen = _encode_active_blocks_centered(
        store,
        active_blocks,
        encode_fn,
        precomputed_sb_vecs=precomputed_sb_vecs,
        corpus_mean_vec=None,
        center_corpus_mean=cfg.center_corpus_mean,
    )
    if corpus_mean_vec is not None and cfg.center_corpus_mean and n_active >= 4:
        _, centered_vecs = _encode_active_blocks_centered(
            store,
            active_blocks,
            encode_fn,
            precomputed_sb_vecs=raw_vecs,
            corpus_mean_vec=corpus_mean_vec,
            center_corpus_mean=True,
        )
    else:
        centered_vecs = sb_zero_cen

    doc_anchor_weights, token_idf, token_df, token_R = _build_corpus_anchor_index(
        active_blocks, sb_zero_cen
    )

    # Scan all active blocks (strictly excluding `archived`/tombstones). Do NOT pre-drop blocks
    # that later received a resolution `updates` edge (e.g. a recurring fault episode later fixed
    # in a follow-up block); `_causal_free_subset` strictly enforces zero `after / updates` edges
    # between any two members admitted to the same Surface-3 cohort.
    cand_indices = list(range(n_active))
    if len(cand_indices) < cfg.min_distinct_sessions:
        return Surface3DiscoveryResult((), 0, 0, 0, 0)

    term_vecs = centered_vecs[cand_indices]
    cos_mat = np.clip(term_vecs @ term_vecs.T, -1.0, 1.0)
    np.fill_diagonal(cos_mat, -2.0)

    reach = _build_causal_reachability(store, active_ids, cfg.max_causal_hops)
    frames = [extract_event_frame(active_blocks[i].text) for i in cand_indices]
    terminal_indices = cand_indices

    max_size = min(
        cfg.max_cohort_size,
        max(12, int(cfg.max_cohort_share * n_active)) if n_active >= 50 else cfg.max_cohort_size,
    )

    rejected_causal = 0
    rejected_proj_prog = 0
    rejected_sessions = 0
    rejected_verbs = 0

    def _verb_compatible(ti: int, tj: int) -> tuple[bool, str]:
        """Require a consistent non-dev recurring event-action frame between two terminal blocks."""
        ci = set(frames[ti]["verb_classes"])
        cj = set(frames[tj]["verb_classes"])
        shared_non_dev = (ci & cj) & _NON_DEV_RECURRING_CLASSES
        if shared_non_dev:
            best = max(
                shared_non_dev,
                key=lambda c: (
                    frames[ti]["class_hits"].get(c, 0) + frames[tj]["class_hits"].get(c, 0),
                    c,
                ),
            )
            return True, best
        return False, ""

    def _causal_free_subset(
        ranked_members: Sequence[int],
        target_cls: str,
    ) -> list[int]:
        """Greedily pick a maximal causally-independent subset respecting `max_size`."""
        picked: list[int] = []
        picked_gids: set[str] = set()
        for t_idx in ranked_members:
            if len(picked) >= max_size:
                break
            gid = active_blocks[terminal_indices[t_idx]].global_id
            if any(pg in reach.get(gid, ()) for pg in picked_gids):
                nonlocal rejected_causal
                rejected_causal += 1
                continue
            vcs = set(frames[t_idx]["verb_classes"])
            if target_cls != "recurring_episode" and target_cls not in vcs:
                if "dev_progression" in vcs and not (vcs & _NON_DEV_RECURRING_CLASSES):
                    continue
            picked.append(t_idx)
            picked_gids.add(gid)
        return picked

    def _validate_and_finalize_candidate(
        cand_t_idxs: Sequence[int],
        event_cls: str,
        source_tag: str,
        anchor_hint: str | None = None,
    ) -> UnlabeledSurface3Cohort | None:
        nonlocal rejected_causal, rejected_proj_prog, rejected_sessions, rejected_verbs

        if len(cand_t_idxs) < cfg.min_distinct_sessions:
            rejected_sessions += 1
            return None

        # Iterative trimmed centroid so EVERY member strictly meets `>= min_centered_cos (0.52)`
        cur = list(dict.fromkeys(cand_t_idxs))
        for _ in range(3):
            if len(cur) < cfg.min_distinct_sessions:
                break
            cen = np.mean(term_vecs[cur], axis=0)
            cen /= max(float(np.linalg.norm(cen)), 1e-8)
            to_cen = {t: float(np.dot(term_vecs[t], cen)) for t in cur}
            kept = [t for t in cur if to_cen[t] >= cfg.min_centered_cos]
            if len(kept) == len(cur):
                break
            cur = kept

        if len(cur) < cfg.min_distinct_sessions:
            rejected_sessions += 1
            return None

        cen = np.mean(term_vecs[cur], axis=0)
        cen /= max(float(np.linalg.norm(cen)), 1e-8)
        cur.sort(key=lambda t: (-float(np.dot(term_vecs[t], cen)), terminal_indices[t]))
        cur = _causal_free_subset(cur, event_cls)
        if len(cur) < cfg.min_distinct_sessions:
            rejected_sessions += 1
            return None

        cen = np.mean(term_vecs[cur], axis=0)
        cen /= max(float(np.linalg.norm(cen)), 1e-8)
        mem_cen_cos = [float(np.dot(term_vecs[t], cen)) for t in cur]
        if min(mem_cen_cos) < cfg.min_centered_cos:
            cur = [t for t, c in zip(cur, mem_cen_cos, strict=True) if c >= cfg.min_centered_cos]
            if len(cur) < cfg.min_distinct_sessions:
                rejected_sessions += 1
                return None
            cen = np.mean(term_vecs[cur], axis=0)
            cen /= max(float(np.linalg.norm(cen)), 1e-8)
            mem_cen_cos = [float(np.dot(term_vecs[t], cen)) for t in cur]

        sessions = tuple(
            dict.fromkeys(
                active_blocks[terminal_indices[t]].session_id
                for t in cur
                if active_blocks[terminal_indices[t]].session_id
            )
        )
        if len(sessions) < cfg.min_distinct_sessions:
            rejected_sessions += 1
            return None

        sub = cos_mat[np.ix_(cur, cur)]
        tri = sub[np.triu_indices(len(cur), k=1)]
        mean_pw = float(np.mean(tri)) if len(tri) else 1.0
        # Exact unit-hypersphere pairwise floor corresponding to mean centroid cosine `target_cen`:
        # `mean_pw = (m * s^2 - 1) / (m - 1)` — prevents size-blind rejection of compact 4-5 member
        # recurring cohorts while tightening cohesion on larger cohorts (`m >= 10`).
        target_cen = min(0.95, cfg.min_centered_cos + 0.07)
        sphere_floor = (len(cur) * (target_cen**2) - 1.0) / max(len(cur) - 1, 1)
        req_pw = max(cfg.min_intra_mean_cos, sphere_floor)
        if mean_pw < req_pw:
            return None

        if event_cls != "recurring_episode":
            cls_match = sum(1 for t in cur if event_cls in frames[t]["verb_classes"])
            if cls_match / len(cur) < 0.60:
                rejected_verbs += 1
                return None

        member_gids = [active_blocks[terminal_indices[t]].global_id for t in cur]
        if cfg.reject_project_progression:
            ortho = classify_domain_surface_orthogonality(
                store,
                member_gids,
                project_forest=project_forest,
                max_causal_hops=cfg.max_causal_hops,
                precomputed_reach=reach,
            )
            if ortho["surface"] != "surface3_recurring_cohort":
                if ortho["reason"] == "unlinked_upstream_downstream_module_progression":
                    rejected_proj_prog += 1
                elif ortho["has_causal_edges"]:
                    rejected_causal += 1
                return None

        # Deterministic zero-LLM cohort signature & safe readout labels
        agg_w: dict[str, float] = defaultdict(float)
        tok_cov: Counter[str] = Counter()
        for t in cur:
            wmap = doc_anchor_weights[terminal_indices[t]]
            for tok, w in wmap.items():
                agg_w[tok] += w
                tok_cov[tok] += 1
        ranked_toks = sorted(
            [
                (tok, w * (1.0 + 0.7 * tok_cov[tok]))
                for tok, w in agg_w.items()
                if tok_cov[tok] >= 2 or tok == anchor_hint
            ],
            key=lambda kv: (-kv[1], kv[0]),
        )
        sample_texts = [active_blocks[terminal_indices[t]].text for t in cur]
        sig_terms = _merge_overlapping_cjk_phrases(ranked_toks, sample_texts, max_terms=3)
        if anchor_hint and not any(
            anchor_hint in term or term in anchor_hint for term in sig_terms
        ):
            sig_terms = [anchor_hint] + sig_terms[:2]
        signature, all_labels = _build_safe_readout_labels(
            sig_terms, event_cls, anchor_hint=anchor_hint
        )

        ordered_pairs = sorted(
            zip(member_gids, [store_id_to_bi[g] for g in member_gids], strict=True),
            key=lambda x: x[1],
        )
        ordered_gids = tuple(g for g, _ in ordered_pairs)
        ordered_bis = tuple(bi for _, bi in ordered_pairs)

        return UnlabeledSurface3Cohort(
            cohort_id="",
            signature=signature,
            all_labels=all_labels,
            event_class=event_cls,
            member_sb_ids=ordered_gids,
            member_bis=ordered_bis,
            session_ids=sessions,
            mean_centroid_cos=float(np.mean(mem_cen_cos)),
            mean_pairwise_cos=mean_pw,
            discovery_source=source_tag,
            vec=None,
        )

    raw_cohorts: list[UnlabeledSurface3Cohort] = []
    n_term = len(terminal_indices)

    # ------------------------------------------------------------------
    # Path A: Direct Pure-Vector Compact Cohort Discovery (`centered_matter_cos >= 0.52`)
    # ------------------------------------------------------------------
    adj_ge: dict[int, list[tuple[float, int, str]]] = defaultdict(list)
    for i in range(n_term):
        gi = active_blocks[terminal_indices[i]].global_id
        si = active_blocks[terminal_indices[i]].session_id
        js = np.where(cos_mat[i] >= cfg.min_centered_cos)[0]
        for j in js.tolist():
            if j <= i:
                continue
            gj = active_blocks[terminal_indices[j]].global_id
            sj = active_blocks[terminal_indices[j]].session_id
            if gj in reach.get(gi, ()):
                rejected_causal += 1
                continue
            if si and sj and si == sj:
                continue
            ok_v, v_cls = _verb_compatible(i, j)
            if not ok_v:
                rejected_verbs += 1
                continue
            cij = float(cos_mat[i, j])
            adj_ge[i].append((cij, j, v_cls))
            adj_ge[j].append((cij, i, v_cls))

    seed_order = sorted(
        [i for i, nbrs in adj_ge.items() if len(nbrs) >= 2],
        key=lambda i: (-len(adj_ge[i]), -sum(x[0] for x in adj_ge[i]), i),
    )
    used_in_path_a: set[int] = set()

    for seed in seed_order:
        if seed in used_in_path_a:
            continue
        by_cls: dict[str, list[tuple[float, int]]] = defaultdict(list)
        for cij, nb, v_cls in adj_ge[seed]:
            by_cls[v_cls].append((cij, nb))
        best_cls, cls_nbrs = max(
            by_cls.items(),
            key=lambda kv: (len(kv[1]), sum(x[0] for x in kv[1]), kv[0]),
        )
        cls_nbrs.sort(reverse=True)

        core = [seed]
        for _, nb in cls_nbrs:
            if len(core) >= max_size:
                break
            nb_gid = active_blocks[terminal_indices[nb]].global_id
            if any(
                active_blocks[terminal_indices[c]].global_id in reach.get(nb_gid, ()) for c in core
            ):
                continue
            if min(float(cos_mat[nb, c]) for c in core) >= cfg.min_pair_cos_floor:
                core.append(nb)

        if len(core) < cfg.min_distinct_sessions:
            continue

        core_cen = np.mean(term_vecs[core], axis=0)
        core_cen /= max(float(np.linalg.norm(core_cen)), 1e-8)
        sims_to_cen = term_vecs @ core_cen
        expanded = list(core)
        exp_set = set(expanded)
        cand_extra = np.where(sims_to_cen >= cfg.min_centered_cos)[0]
        extra_ranked = sorted(
            [int(x) for x in cand_extra if int(x) not in exp_set],
            key=lambda x: (-float(sims_to_cen[x]), x),
        )
        for x in extra_ranked:
            if len(expanded) >= max_size:
                break
            if best_cls not in frames[x]["verb_classes"]:
                continue
            if float(np.min(cos_mat[x, core])) < cfg.min_pair_cos_floor:
                continue
            expanded.append(x)

        coh = _validate_and_finalize_candidate(expanded, best_cls, "direct_geometric")
        if coh is not None:
            raw_cohorts.append(coh)
            gid_to_t = {active_blocks[terminal_indices[t]].global_id: t for t in expanded}
            for gid in coh.member_sb_ids:
                if gid in gid_to_t:
                    used_in_path_a.add(gid_to_t[gid])

    # ------------------------------------------------------------------
    # Path B: Zero-Label `(High-IDF Spatial Anchor, Event-Action Frame)` Medoid-Centroid Cohorts
    # Uses medoid-centered sub-core selection inside each `(anchor, event_class)` bucket so mixed
    # sub-tasks don't dilute the recurring-event direction, while still strictly enforcing
    # `centered_matter_cos(b, cohort_centroid) >= 0.52`, `>= 3` sessions, zero causal edges,
    # and Surface-1 orthogonality!
    # ------------------------------------------------------------------
    if cfg.enable_anchor_frame_expansion:
        bucket_members: dict[tuple[str, str], list[int]] = defaultdict(list)
        max_seed_df = max(12, int(0.08 * n_active)) if n_active >= 50 else n_active
        for t_idx in range(n_term):
            act_i = terminal_indices[t_idx]
            vcs = set(frames[t_idx]["verb_classes"]) & _NON_DEV_RECURRING_CLASSES
            if not vcs:
                continue
            for tok, w in doc_anchor_weights[act_i].items():
                if w < 1.8 or tok in _GENERIC_ACTION_SEED_TOKENS:
                    continue
                if _CJK_RUN_RE.fullmatch(tok) and (
                    tok[0] in _CJK_EDGE_GLUE_CHARS or tok[-1] in _CJK_EDGE_GLUE_CHARS
                ):
                    continue
                if n_active >= 20 and token_df.get(tok, 0) < cfg.min_distinct_sessions:
                    continue
                if n_active >= 50 and token_df.get(tok, 0) > max_seed_df:
                    continue
                if n_active >= 20 and token_R.get(tok, 0.0) < 0.28:
                    continue
                for vc in vcs:
                    bucket_members[(tok, vc)].append(t_idx)

        scored_buckets: list[tuple[float, str, str, list[int]]] = []
        for (tok, vc), members in bucket_members.items():
            uniq = list(dict.fromkeys(members))
            if len(uniq) < cfg.min_distinct_sessions:
                continue
            sess_cnt = len({active_blocks[terminal_indices[t]].session_id for t in uniq})
            if sess_cnt < cfg.min_distinct_sessions:
                continue
            # Prefer clean, longer domain/entity anchors (e.g. `定时任务`, `星云网关`, `观察池`, `cron`)
            len_bonus = 1.35 if len(tok) >= 4 else (1.15 if len(tok) == 3 else 1.0)
            sc = token_idf.get(tok, 1.0) * token_R.get(tok, 0.5) * math.log1p(sess_cnt) * len_bonus
            scored_buckets.append((sc, tok, vc, uniq))

        scored_buckets.sort(key=lambda x: (-x[0], x[1], x[2]))
        for _, tok, vc, members in scored_buckets:
            sub_cos = cos_mat[np.ix_(members, members)]
            if len(members) >= 4:
                medoid_pos = int(np.argmax(np.sum(np.maximum(sub_cos, 0.0), axis=1)))
                med_sims = sub_cos[medoid_pos].copy()
                med_sims[medoid_pos] = 1.0
                top_local = [
                    members[p]
                    for p in np.argsort(-med_sims)[: min(len(members), 12)]
                    if med_sims[p] >= cfg.min_pair_cos_floor
                ]
            else:
                top_local = list(members)
            if len(top_local) < cfg.min_distinct_sessions:
                top_local = list(members)

            cen = np.mean(term_vecs[top_local], axis=0)
            cen /= max(float(np.linalg.norm(cen)), 1e-8)
            in_bucket = [
                t for t in members if float(np.dot(term_vecs[t], cen)) >= cfg.min_centered_cos
            ]
            if len(in_bucket) < cfg.min_distinct_sessions:
                continue

            core_cen = np.mean(term_vecs[in_bucket], axis=0)
            core_cen /= max(float(np.linalg.norm(core_cen)), 1e-8)
            all_sims = term_vecs @ core_cen
            in_set = set(in_bucket)
            extras = [
                int(x)
                for x in np.where(all_sims >= cfg.min_centered_cos + 0.03)[0].tolist()
                if int(x) not in in_set and vc in frames[int(x)]["verb_classes"]
            ]
            cand_all = in_bucket + extras
            coh = _validate_and_finalize_candidate(
                cand_all, vc, "anchor_frame_centroid", anchor_hint=tok
            )
            if coh is not None:
                raw_cohorts.append(coh)

    # Consolidate cohesive sibling cohorts of the same event class so fragmented shards of one
    # recurring event type (e.g. cron faults or gateway drops) coalesce into one compact cohort
    gid_to_tidx = {active_blocks[terminal_indices[t]].global_id: t for t in range(n_term)}
    raw_cohorts.sort(
        key=lambda c: (
            len(c.session_ids),
            len(c.member_sb_ids),
            1 if c.discovery_source == "direct_geometric" else 0,
            c.mean_centroid_cos,
        ),
        reverse=True,
    )

    consolidated: list[UnlabeledSurface3Cohort] = []
    consumed: set[int] = set()
    for i, base_c in enumerate(raw_cohorts):
        if i in consumed:
            continue
        base_t = [gid_to_tidx[g] for g in base_c.member_sb_ids if g in gid_to_tidx]
        if not base_t:
            continue
        base_cen = np.mean(term_vecs[base_t], axis=0)
        base_cen /= max(float(np.linalg.norm(base_cen)), 1e-8)
        merged_t = list(base_t)
        merged_set = set(merged_t)
        merged_any = False

        for j in range(i + 1, len(raw_cohorts)):
            if j in consumed:
                continue
            oth = raw_cohorts[j]
            if oth.event_class != base_c.event_class:
                continue
            oth_t = [gid_to_tidx[g] for g in oth.member_sb_ids if g in gid_to_tidx]
            if not oth_t:
                continue
            oth_cen = np.mean(term_vecs[oth_t], axis=0)
            oth_cen /= max(float(np.linalg.norm(oth_cen)), 1e-8)
            cen_sim = float(np.dot(base_cen, oth_cen))
            inter = len(merged_set & set(oth_t))
            jacc = inter / max(len(merged_set | set(oth_t)), 1)
            if cen_sim >= 0.65 or jacc >= 0.35:
                # Only unify & consume `oth` when the merged centroid genuinely retains >=60% of `oth`
                # AND >=75% of current `merged_t` (prevents swallowing a distinct cohort over 2 shared items!)
                trial = list(dict.fromkeys(merged_t + oth_t))
                if len(trial) <= max_size:
                    trial_coh = _validate_and_finalize_candidate(
                        trial,
                        base_c.event_class,
                        base_c.discovery_source,
                        anchor_hint=base_c.signature.split()[0],
                    )
                    if trial_coh is not None:
                        kept_t = [
                            gid_to_tidx[g] for g in trial_coh.member_sb_ids if g in gid_to_tidx
                        ]
                        kept_set = set(kept_t)
                        ret_base = len(kept_set & merged_set) / max(len(merged_set), 1)
                        ret_oth = len(kept_set & set(oth_t)) / max(len(oth_t), 1)
                        if ret_base >= 0.75 and ret_oth >= 0.60:
                            merged_t = kept_t
                            merged_set = kept_set
                            base_cen = np.mean(term_vecs[merged_t], axis=0)
                            base_cen /= max(float(np.linalg.norm(base_cen)), 1e-8)
                            consumed.add(j)
                            merged_any = True

        if merged_any:
            rebuilt = _validate_and_finalize_candidate(
                merged_t,
                base_c.event_class,
                base_c.discovery_source,
                anchor_hint=base_c.signature.split()[0],
            )
            if rebuilt is not None:
                base_c = UnlabeledSurface3Cohort(
                    cohort_id="",
                    signature=rebuilt.signature,
                    all_labels=rebuilt.all_labels,
                    event_class=rebuilt.event_class,
                    member_sb_ids=rebuilt.member_sb_ids,
                    member_bis=rebuilt.member_bis,
                    session_ids=rebuilt.session_ids,
                    mean_centroid_cos=rebuilt.mean_centroid_cos,
                    mean_pairwise_cos=rebuilt.mean_pairwise_cos,
                    discovery_source=rebuilt.discovery_source,
                    vec=None,
                )
        consolidated.append(base_c)

    # Filter out low-support 3-member fragments on large corpora (`N_active >= 100`) & final dedup
    consolidated.sort(
        key=lambda c: (
            len(c.session_ids),
            len(c.member_sb_ids),
            1 if c.discovery_source == "direct_geometric" else 0,
            c.mean_centroid_cos,
        ),
        reverse=True,
    )
    deduped: list[UnlabeledSurface3Cohort] = []
    for cand in consolidated:
        if (
            n_active >= 100
            and len(cand.member_sb_ids) < 4
            and cand.discovery_source != "direct_geometric"
        ):
            continue
        cset = set(cand.member_sb_ids)
        duplicate = False
        for kept in deduped:
            kset = set(kept.member_sb_ids)
            inter = len(cset & kset)
            if inter == 0:
                continue
            jacc = inter / max(len(cset | kset), 1)
            contain = inter / max(min(len(cset), len(kset)), 1)
            same_cls = cand.event_class == kept.event_class
            if jacc >= (0.30 if same_cls else 0.45) or contain >= (0.55 if same_cls else 0.75):
                duplicate = True
                break
        if not duplicate:
            deduped.append(cand)

    descs = [" ".join(c.all_labels) for c in deduped]
    vecs = encode_fn(descs).astype(np.float32) if descs else np.zeros((0, 1), dtype=np.float32)

    final_cohorts: list[UnlabeledSurface3Cohort] = []
    for idx, c in enumerate(deduped):
        cid = f"US3_{idx + 1:02d}"
        final_cohorts.append(
            UnlabeledSurface3Cohort(
                cohort_id=cid,
                signature=c.signature,
                all_labels=c.all_labels,
                event_class=c.event_class,
                member_sb_ids=c.member_sb_ids,
                member_bis=c.member_bis,
                session_ids=c.session_ids,
                mean_centroid_cos=c.mean_centroid_cos,
                mean_pairwise_cos=c.mean_pairwise_cos,
                discovery_source=c.discovery_source,
                vec=vecs[idx],
            )
        )

    _ = existing_surface3_groups

    return Surface3DiscoveryResult(
        cohorts=tuple(final_cohorts),
        rejected_causal_candidates=rejected_causal,
        rejected_project_progression=rejected_proj_prog,
        rejected_session_diversity=rejected_sessions,
        rejected_verb_inconsistency=rejected_verbs,
    )


def merge_surface3_groups(
    existing_groups: Sequence[Mapping[str, Any]],
    unlabeled_cohorts: Sequence[UnlabeledSurface3Cohort],
    *,
    encode_fn: Callable[[list[str]], np.ndarray] | None = None,
    dedup_jaccard: float = 0.35,
    dedup_containment: float = 0.40,
    max_augment_per_group: int = 6,
    max_cohort_size: int = 28,
) -> list[dict[str, Any]]:
    """
    Overlay discovered label-free `UnlabeledSurface3Cohort`s onto existing `TrueSpanReadout.surface3_groups`
    without mutating existing groups or breaching volume ceilings.
    """
    merged: list[dict[str, Any]] = [
        {
            "label": g["label"],
            "all_labels": list(g.get("all_labels") or [g["label"]]),
            "desc": g.get("desc", g["label"]),
            "member_bis": list(g["member_bis"]),
            "vec": g.get("vec"),
        }
        for g in existing_groups
    ]
    n_existing = len(merged)
    augmented_counts = [0] * n_existing

    for coh in unlabeled_cohorts:
        c_bis = set(coh.member_bis)
        if len(c_bis) < 3:
            continue

        best_idx = -1
        best_jacc = 0.0
        best_contain = 0.0
        for gi, g in enumerate(merged):
            g_bis = set(g["member_bis"])
            inter = len(c_bis & g_bis)
            if inter == 0:
                continue
            jacc = inter / max(len(c_bis | g_bis), 1)
            # Szymkiewicz-Simpson overlap coefficient catches both subset and superset duplicates
            contain = inter / max(min(len(c_bis), len(g_bis)), 1)
            score = max(jacc, contain)
            if score > max(best_jacc, best_contain) or (
                score == max(best_jacc, best_contain) and jacc > best_jacc
            ):
                best_jacc = jacc
                best_contain = contain
                best_idx = gi

        if best_idx >= 0 and (best_jacc >= dedup_jaccard or best_contain >= dedup_containment):
            g = merged[best_idx]
            cur_bis = set(g["member_bis"])
            extra = sorted(c_bis - cur_bis)
            room = max(0, max_cohort_size - len(cur_bis))
            if best_idx < n_existing:
                room = min(room, max(0, max_augment_per_group - augmented_counts[best_idx]))
            if extra and room > 0:
                to_add = extra[:room]
                g["member_bis"] = sorted(cur_bis | set(to_add))
                if best_idx < n_existing:
                    augmented_counts[best_idx] += len(to_add)
        else:
            merged.append(coh.to_readout_group(encode_fn=encode_fn))
    return merged


__all__ = [
    "ProjectNode",
    "ProjectTreeConfig",
    "ProjectTreeForest",
    "SubLineNode",
    "Surface3DiscoveryConfig",
    "Surface3DiscoveryResult",
    "UnlabeledSurface3Cohort",
    "build_emergent_project_trees",
    "classify_domain_surface_orthogonality",
    "discover_unlabeled_surface3_cohorts",
    "extract_event_frame",
    "merge_surface3_groups",
]
