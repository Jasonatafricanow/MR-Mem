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
from dataclasses import dataclass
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


# Concise action-frame tokens appended to compound Surface-3 labels when needed to ensure >= 3 tokens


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


__all__ = [
    "ProjectNode",
    "ProjectTreeConfig",
    "ProjectTreeForest",
    "SubLineNode",
    "build_emergent_project_trees",
    "extract_event_frame",
]
