"""Lexical, Entity-Anchor, Event-Frame, CSLS & Vector-Centering Primitives (Bilingual CN+EN, 0 LLM).

Shared read-only building blocks used by both Surface-1 emergent Project Trees
(`project_tree.py`) and label-free Surface-3 recurring event cohort discovery
(`surface3_cohorts.py`).
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict, deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from .bitemporal_a4r import parse_iso_utc
from .engine import StoredSB, TrueSpanStore

if TYPE_CHECKING:
    from .project_tree import ProjectTreeConfig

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
    """Build spatially concentrated high-IDF domain entity weights per active SB.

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
    """Synthesize clean, non-redundant human-readable anchor terms without an external tokenizer.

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


def _fold_updates_and_extract_sublines(
    store: TrueSpanStore,
    active_blocks: Sequence[StoredSB],
    centered_vecs: np.ndarray,
    doc_anchor_weights: Sequence[dict[str, float]],
    config: ProjectTreeConfig,
    span_timestamps: Mapping[str, str] | None = None,
    *,
    include_contradicts_links: bool = False,
) -> tuple[list[SubLineNode], np.ndarray, list[dict[str, float]], dict[str, set[str]]]:
    """Read-only extraction of `updates`-folded directed `Line` branches (`SubLineNode`) and
    independent active blocks.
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

    if include_contradicts_links:
        for b in active_blocks:
            sb_sl = head_to_subline.get(head_of[b.global_id])
            if not sb_sl:
                continue
            for cid in b.contradicts:
                if cid in active_ids:
                    tgt_sl = head_to_subline.get(head_of[cid])
                    if tgt_sl and tgt_sl != sb_sl:
                        cross_sl_links[sb_sl].add(tgt_sl)
                        cross_sl_links[tgt_sl].add(sb_sl)

    mat = np.stack(subline_vecs, axis=0) if subline_vecs else np.zeros((0, 1), dtype=np.float32)
    return sublines, mat, subline_anchors, cross_sl_links


__all__ = [
    "SubLineNode",
    "extract_event_frame",
]
