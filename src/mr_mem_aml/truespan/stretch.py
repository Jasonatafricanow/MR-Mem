"""Gen-2 `Line -> Stretch` Cognitive Projection, Dynamic-Banned 4-Slot Cards & Sleep Pairwise Linking.

1. Deterministic graph stretch cutting (`build_stretches_from_store`) over active `after`/`updates`
   edges with strict bitemporal `known_at` bounds and `OPEN_FRONTIER` / `Unit-Stretch` preservation.
2. Three incremental derived SQLite WAL tables (`stretches`, `stretch_links`, `rejected_stretch_pairs`).
3. Dual-track Stage-D card extraction (LLM or explicit opt-in zero-skeleton `offline_structural=True`)
   and bounded 2-hop anti-percolation pairwise linking (`SURFACE2_ANALOGY` & `CROSS_SESSION_BRIDGE`).
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
import threading
from collections import defaultdict, deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from mr_mem_aml.redaction import scrub_egress_text
from mr_mem_aml.truespan._utils import (
    extract_json_array as _extract_json_array,
)
from mr_mem_aml.truespan._utils import (
    sha256_text as _sha256_text,
)
from mr_mem_aml.truespan._utils import (
    utc_now_iso as _utc_now_iso,
)
from mr_mem_aml.truespan.bitemporal_a4r import parse_iso_utc
from mr_mem_aml.truespan.engine import (
    SaturatedBM25,
    StoredSB,
    TrueSpanStore,
    compute_whitened_null_z,
    tokenize_mixed,
)
from mr_mem_aml.truespan.storage_sqlite import open_wal_sqlite, sqlite_write_tx

ARC_TYPES: tuple[str, ...] = (
    "ROUTINE_LINEAR",
    "ASSUMPTION_FALSIFIED",
    "SILENT_BLINDSPOT",
    "OVER_STRICT_GUARD",
    "LOCAL_GAIN_GLOBAL_LOSS",
    "DRIFTED_CHAIN",
)

OPERATOR_TAGS: tuple[str, ...] = (
    "PROXY_STATE_DIVERGENCE",
    "SILENT_DROP",
    "THRESHOLD_CLIPPING",
    "UNCONDITIONAL_EXTRAPOLATION",
    "RESOURCE_CONTENTION",
    "STATE_STALENESS",
    "ASYMMETRIC_GUARD",
    "CASCADE_AMPLIFICATION",
    "ROLLBACK_PRUNING",
    "INDEPENDENT_RECEIPT_AUDIT",
    "CORRELATED_FAILURE_DOMAIN",
    "CONSTRAINT_PRESERVING_RECOMPUTE",
)

# Universal abstract structural-role vocabulary prescribed by the 4-slot schema itself.
# Never banned by the dynamic self-anchor linter even on tiny corpora (N < 30).
_ABSTRACT_ROLE_ALLOWLIST: frozenset[str] = frozenset(
    {
        "主链", "链路", "表层", "探针", "代理", "信号", "真实", "状态", "守卫", "门禁",
        "下游", "上游", "消费", "回执", "审计", "对照", "外部", "内部", "独立", "异构",
        "同源", "约束", "刚性", "硬约", "边界", "前提", "使能", "条件", "外推", "跨层",
        "重算", "回滚", "裁剪", "静默", "丢弃", "漏报", "拦截", "误判", "失真", "盲区",
        "假阳", "假阴", "偏离", "背离", "失效", "证伪", "反例", "假设", "预期", "现实",
        "规则", "机制", "算子", "策略", "阈值", "截断", "放宽", "收紧", "补发", "兜底",
        "备份", "隔离", "耦合", "级联", "放大", "漂移", "陈旧", "延迟", "竞争", "冲突",
        "权衡", "局部", "全局", "长期", "短期", "常态", "极端", "异常", "故障", "恢复",
        "韧性", "根因", "排查", "诊断", "修补", "修复", "核验", "校验", "验证", "监测",
        "监控", "触发", "覆盖", "依赖", "系统", "流程", "逻辑", "因果", "目标", "组件",
        "对象", "环节", "实体", "变量", "模型", "框架", "接口", "封装", "抽象", "底座",
        "证据", "结果", "过程", "输出", "输入", "数据", "记录", "参数", "配置", "能力",
        "效率", "成本", "风险", "稳定", "一致", "变更", "迁移", "同步", "异步", "重试",
        "超时", "限流", "队列", "缓存", "任务", "节点", "路径", "结构", "层次", "维度",
        "行为", "动作", "判断", "决策", "方案", "执行", "反馈", "闭环", "保护", "容错",
        "降级", "切换", "通道", "双轨", "对账", "复盘", "纠偏", "保留", "删去", "省略",
        "忽略", "掩盖", "暴露", "揭穿", "锁定", "落地", "建立", "引入", "剥离", "替换",
        "升级", "重构", "调整", "优化", "增强", "下降", "上升", "恶化", "改善", "导致",
        "引发", "造成", "避免", "防止", "确保", "确认", "发现", "查明", "识别", "定位",
        "区分", "分离", "切分", "合并", "叠加", "累积", "扩散", "传播", "吞没", "阻断",
        "绕过", "穿透", "对齐", "匹配", "不匹", "缺失", "不足", "过高", "过严", "过宽",
        "过松", "隐性", "显性", "单一", "多重", "跨期", "动态", "静态", "直接", "间接",
        "强制", "默认", "自动", "人工", "主动", "被动", "真实状态", "表层探针", "守卫门禁",
        "下游消费端", "独立回执", "主链路", "目标组件", "目标对象", "业务实体", "后台",
        "进程", "时间", "窗口", "分段", "重播", "增设", "核对", "过滤", "补报", "误报",
        "漏推", "频控", "落盘", "批次", "转移", "核心", "辅助", "等价", "映射", "防重",
        "写入", "读取", "调度", "守护", "存活", "健康", "检查", "告警", "指标", "日志",
        "索引", "缓冲", "周期", "频率", "吞吐", "容量", "配额", "预算", "开销", "体积",
        "精度", "召回", "纯度",
    }
)

# Universal generic system compound nouns protected from cross-word 2-gram slicing during lint/sanitize.
_GENERIC_SYSTEM_COMPOUNDS: frozenset[str] = frozenset(
    {
        "后台进程",
        "时间窗口",
        "目标对象",
        "状态转移",
        "触发条件",
        "目标组件",
        "主链路",
        "表层探针",
        "真实状态",
        "守卫门禁",
        "下游消费端",
        "独立回执",
        "回执审计",
        "业务实体",
        "业务对象",
        "刚性约束",
        "使能前提",
        "外部对照",
        "异构备份",
        "条件重算",
        "定量阈值",
        "代理信号",
        "静默丢弃",
        "静默失效",
        "静默漏报",
        "局部最优",
        "全局退化",
        "状态机",
        "进程存活",
        "守护进程",
        "任务调度",
        "边界条件",
        "时间分段",
        "触发记录",
        "防重播守卫",
        "健康检查",
        "链路失效",
        "写入拦截",
        "核心约束",
        "辅助证据",
        "等价替换",
        "等价映射",
        "验证入库",
        "持久化落盘",
        "目标环境",
        "扫描任务",
        "环境变量",
        "检索依赖",
        "状态同步",
        "异常捕获",
        "限流策略",
        "容错机制",
        "重试机制",
        "降级策略",
        "缓冲队列",
        "监控指标",
        "告警规则",
        "数据一致性",
        "结构映射",
        "单点故障",
        "级联失效",
        "资源竞争",
        "阈值截断",
        "状态漂移",
        "状态陈旧",
        "滑动窗口",
        "批处理",
        "定时任务",
        "异步回调",
        "同步阻塞",
        "缓存失效",
        "索引重建",
        "日志审计",
        "上下文",
        "时间轴",
        "生命周期",
        "置信度",
        "跨会话",
        "跨领域",
        "并发冲突",
        "依赖关系",
        "去重机制",
        "防重放",
        "非对称守卫",
        "刚性校验",
        "独立核验",
        "表层入口",
        "表层交互",
    }
)
_SORTED_SYSTEM_COMPOUNDS: tuple[str, ...] = tuple(
    sorted(_GENERIC_SYSTEM_COMPOUNDS, key=lambda s: (-len(s), s))
)
_CJK_FUNCTION_SPLIT_RE = re.compile(
    r"(?:通过|进行|使用|采用|存在|发生|出现|导致|引发|造成|实现|完成|改为|改用|增加|新增|引入|"
    r"保留|删除|删去|省略|基于|针对|关于|以及|但是|然而|因为|由于|所以|因此|如果|虽然|尽管|"
    r"同时|之后|之前|期间|阶段|方面|问题|情况|方式|方法|"
    r"[的了在是与和及或把将被对从到向由以为而但却因于后前中上下内外不无未已正再仍才就也都并且如若按经])"
)
_ASCII_IDENT_RE = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z][A-Za-z0-9_-]{2,}(?![A-Za-z0-9_])")

# Generic code/path/number/date detectors (100% corpus-agnostic)
_CODE_PATH_RE = re.compile(
    r"(?:https?://\S+|(?:/[A-Za-z0-9._-]+){2,}|"
    r"\b[A-Za-z0-9_-]+\.(?:py|sqlite|db|json|jsonl|md|yaml|yml|toml|ts|tsx|js|jsx|sh|bat|sql|csv|tsv|txt|log|env|ini|cfg|onnx|npz|npy|zip|tar|gz|whl|apk)\b|"
    r"(?<![A-Za-z0-9])[A-Za-z]+_[A-Za-z0-9_]+(?![A-Za-z0-9])|"
    r":[0-9]{2,5}\b)",
    re.IGNORECASE,
)
_NUMBER_OR_DATE_RE = re.compile(
    r"(?:\b20\d{2}[-/.]\d{1,2}(?:[-/.]\d{1,2})?\b|\b\d{1,2}:\d{2}(?::\d{2})?\b|"
    r"\bv?\d+(?:\.\d+)+[A-Za-z]?\b|\b\d+(?:\.\d+)?%|\b\d+(?:\.\d+)?(?:ms|s|kb|mb|gb|tb|px|tok|c|k|m)?\b)",
    re.IGNORECASE,
)
_CJK_PROCESS_CUE_RE = re.compile(
    r"(?:因为|由于|导致|但是|然而|却|反而|其实|实际|排查|查明|发现|定位|复盘|证伪|回滚|"
    r"放弃|改用|改为|修复|修补|拦截|漏报|失败|报错|异常|超时|崩溃|冲突|退化|失效|盲区|"
    r"误标|误判|限流|卡死|吞没|外推|删去|省略|约束|边界|重算|兜底|回执|对账|切换|"
    r"because|caused|however|instead|rollback|fixed|resolved|failed|silent|dropped|"
    r"blocked|falsified|extrapolat|constraint|recomput|diagnos|root\s+cause)",
    re.IGNORECASE,
)
_CROSS_EXPERIENCE_INTENT_RE = re.compile(
    r"(?:不同(?:领域|项目|系统|模块|场景|阶段|地方)|跨(?:领域|系统|项目|场景|模块|经历|场)|"
    r"(?:共同|相同|类似|相似|一样|同一类?)(?:的)?(?:模式|机制|规律|原因|根因|问题|错误|教训|盲区|陷阱|做法|结构|逻辑|共性|漏洞|失误)|"
    r"同构|共性|共通之处|如出一辙|反复出现|都(?:出现|犯|遇到|踩|存在|暴露|体现)|"
    r"有哪些(?:类似|相似|共同)|对比.*(?:共同|类似|模式|机制|规律|教训|问题)|"
    r"复盘.*(?:规律|共性|模式|教训|盲区|根因)|总结.*(?:规律|共性|模式|教训)|"
    r"across\s+domains?|common\s+(?:pattern|failure|mechanism|mistake|blindspot|lesson)|"
    r"same\s+(?:underlying\s+)?(?:pattern|mechanism|failure\s+mode)|recurring\s+(?:pattern|mechanism|mistake)|"
    r"isomorphic|structural\s+analogy)",
    re.IGNORECASE,
)


def _parse_iso_epoch(ts: str | None) -> float:
    dt = parse_iso_utc(ts)
    return dt.timestamp() if dt is not None else 0.0


def _max_iso(timestamps: Sequence[str]) -> str:
    valid = [t.strip() for t in timestamps if t and t.strip()]
    if not valid:
        return ""
    return max(valid, key=lambda t: (_parse_iso_epoch(t), t))


def _min_iso(timestamps: Sequence[str]) -> str:
    valid = [t.strip() for t in timestamps if t and t.strip()]
    if not valid:
        return ""
    return min(valid, key=lambda t: (_parse_iso_epoch(t), t))


def compute_pair_sha256(sha_a: str, sha_b: str) -> str:
    """Order-independent canonical SHA-256 for an unordered pair of Stretch content hashes."""
    lo, hi = sorted((sha_a.strip(), sha_b.strip()))
    return _sha256_text(f"{lo}|{hi}")


def has_cross_experience_intent(query: str) -> bool:
    """Generic linguistic detector for cross-experience / structural-pattern comparison queries (0 domain words)."""
    return bool(_CROSS_EXPERIENCE_INTENT_RE.search(query or ""))


@dataclass
class Stretch:
    stretch_id: str
    stretch_sha256: str
    head_sb_id: str
    tail_sb_id: str
    member_sb_ids: list[str]
    revises_sb_ids: list[str] = field(default_factory=list)
    session_ids: list[str] = field(default_factory=list)
    is_closed: bool = True
    is_process_bearing: bool = True
    stretch_summary: str = ""
    arc_type: str = ""
    operator_tags: list[str] = field(default_factory=list)
    slot_expectation: str = ""
    slot_rupture: str = ""
    slot_diagnosis: str = ""
    slot_operator: str = ""
    occurred_start: str = ""
    occurred_end: str = ""
    known_at: str = ""

    @property
    def is_unit_stretch(self) -> bool:
        return len(self.member_sb_ids) == 1

    @property
    def is_eligible_for_linking(self) -> bool:
        return (
            self.is_closed
            and self.is_process_bearing
            and self.arc_type not in ("", "ROUTINE_LINEAR")
            and bool(self.slot_rupture.strip())
            and bool(self.slot_operator.strip())
        )

    def combined_slots_text(self) -> str:
        parts = [
            self.slot_expectation.strip(),
            self.slot_rupture.strip(),
            self.slot_diagnosis.strip(),
            self.slot_operator.strip(),
        ]
        return " | ".join(p for p in parts if p)


@dataclass
class StretchStructureCard:
    stretch_id: str
    stretch_summary: str = ""
    arc_type: str = "ROUTINE_LINEAR"
    operator_tags: list[str] = field(default_factory=list)
    slot_expectation: str = ""
    slot_rupture: str = ""
    slot_diagnosis: str = ""
    slot_operator: str = ""


@dataclass
class StretchLink:
    link_id: str
    stretch_a_id: str
    stretch_b_id: str
    link_kind: str  # "SURFACE2_ANALOGY" | "CROSS_SESSION_BRIDGE"
    confidence: float
    slot_alignment: dict[str, Any] = field(default_factory=dict)
    rationale: str = ""
    derived_known_at: str = ""


@dataclass
class RejectedStretchPair:
    pair_sha256: str
    stretch_a_sha256: str
    stretch_b_sha256: str
    reject_reason: str = ""
    checked_at: str = ""


def _resolve_sb_timestamps(
    store: TrueSpanStore,
    b: StoredSB,
    span_timestamps: Mapping[str, Mapping[str, str]] | None = None,
) -> tuple[str, str, str]:
    """Return `(occurred_start, occurred_end, known_at)` ISO strings for an SB."""
    occ_list: list[str] = []
    known_list: list[str] = []
    for sid in b.spans:
        meta = span_timestamps.get(sid) if span_timestamps is not None else None
        if meta:
            if meta.get("occurred_at"):
                occ_list.append(str(meta["occurred_at"]))
            if meta.get("known_at"):
                known_list.append(str(meta["known_at"]))
        elif sid in store.span_by_id and store.span_by_id[sid].timestamp:
            ts = store.span_by_id[sid].timestamp
            occ_list.append(ts)
            known_list.append(ts)

    if b.occurred_at_hint:
        occ_start = b.occurred_at_hint
        occ_end = b.occurred_at_hint
    else:
        occ_start = _min_iso(occ_list) if occ_list else (b.timestamp or "")
        occ_end = _max_iso(occ_list) if occ_list else occ_start

    known_at = _max_iso(known_list) if known_list else (b.timestamp or occ_end)
    return occ_start, occ_end, known_at


def _has_governance_edge(sb: StoredSB, visible_ids: set[str] | None = None) -> bool:
    """True iff `sb` participates in any visible `updates/updated_by/contradicts/contradicted_by` edge."""
    refs = (*sb.updates, *sb.updated_by, *sb.contradicts, *sb.contradicted_by)
    if not refs:
        return False
    if visible_ids is None:
        return True
    return any(rid in visible_ids for rid in refs)


def _is_unit_stretch_process_bearing(
    sb: StoredSB,
    revises_sb_ids: Sequence[str],
    *,
    visible_ids: set[str] | None = None,
) -> bool:
    """Determine whether a closed Unit-Stretch (`len == 1`) carries non-trivial process/causal evolution.

    v4.3.1 fix: any stretch with `revises_sb_ids >= 1` or participating in governance edges
    (`updates/updated_by/contradicts/contradicted_by`) represents rule/state revision and is
    unconditionally process-bearing even if `standing=True`. Only static singleton standing
    blocks with zero revision/conflict edges are marked `False`.
    """
    if len(revises_sb_ids) >= 1 or _has_governance_edge(sb, visible_ids):
        return True
    if sb.standing:
        return False
    txt = (sb.text or "").strip()
    if len(txt) < 22:
        return False
    if _CJK_PROCESS_CUE_RE.search(txt):
        return True
    # Multi-turn episode condensed into a single rich SB (`len(spans) >= 2` and substantial clause structure)
    if len(sb.spans) >= 2 and len(txt) >= 34:
        return True
    return False


def _transitive_reduction_dag(
    nodes: Sequence[str],
    out_edges: Mapping[str, set[str]],
) -> dict[str, set[str]]:
    """Hasse transitive reduction on a DAG so redundant shortcuts `A -> C` don't break linear chain `A -> B -> C`."""
    reduced: dict[str, set[str]] = {u: set() for u in nodes}
    for u in nodes:
        direct = out_edges.get(u, set())
        if len(direct) <= 1:
            reduced[u].update(direct)
            continue
        # For each neighbor v in direct, check if v is reachable from u via another neighbor w != v
        for v in direct:
            reachable_via_other = False
            q = deque(w for w in direct if w != v)
            seen = set(q)
            while q:
                cur = q.popleft()
                if cur == v:
                    reachable_via_other = True
                    break
                for nxt in out_edges.get(cur, ()):
                    if nxt == v:
                        reachable_via_other = True
                        break
                    if nxt not in seen:
                        seen.add(nxt)
                        q.append(nxt)
                if reachable_via_other:
                    break
            if not reachable_via_other:
                reduced[u].add(v)
    return reduced


def _creates_cycle(
    src: str,
    dst: str,
    out_edges: Mapping[str, set[str]],
) -> bool:
    """True iff adding `src -> dst` introduces a cycle (i.e. `src` is already reachable from `dst`)."""
    if src == dst:
        return True
    q = deque([dst])
    seen = {dst}
    while q:
        cur = q.popleft()
        for nxt in out_edges.get(cur, ()):
            if nxt == src:
                return True
            if nxt not in seen:
                seen.add(nxt)
                q.append(nxt)
    return False


def build_stretches_from_store(
    store: TrueSpanStore,
    *,
    open_frontier_ids: set[str] | None = None,
    open_session_ids: set[str] | None = None,
    stage_d_directed_edges: Sequence[tuple[str, str]] | None = None,
    span_timestamps: Mapping[str, Mapping[str, str]] | None = None,
    as_of: str | None = None,
    existing_by_sha: Mapping[str, Stretch] | None = None,
) -> list[Stretch]:
    """Deterministically project `TrueSpanStore`'s `Line` DAG into `Stretch` segments (0 LLM calls).

    Rules:
    1. Only `lifecycle == "active"` SBs (and `known_at <= as_of` if `as_of` is provided) enter.
    2. Pre-fold `updates` state-revision chains onto their terminal active SB (`revises_sb_ids`).
    3. Build transitively-reduced active `after` (+ optional high-confidence Stage D directed) DAG.
    4. Cut naturally at topology forks/merges (`out_degree > 1` or `in_degree > 1`) into maximal
       unbranched paths `[head_sb_id .. tail_sb_id]`.
    5. Mark chains touching `open_frontier_ids` or `open_session_ids` as `is_closed = False`
       (`Open Tail`, empty summary).
    6. Closed `Unit-Stretch` (`len == 1`) directly reuses `SB.text` as `stretch_summary` (`0` LLM cost).
    7. Assign strict bitemporal timestamps `occurred_start = min(occ)`, `occurred_end = max(occ)`,
       `known_at = max(member.known_at)` and idempotent `stretch_sha256`.
    """
    open_front = set(open_frontier_ids or ())
    open_sess = set(open_session_ids or ())
    as_of_ep = _parse_iso_epoch(as_of) if as_of else None

    sb_ord = {b.global_id: idx for idx, b in enumerate(store.blocks)}
    sb_ts: dict[str, tuple[str, str, str]] = {}
    visible_active: list[StoredSB] = []
    for b in store.blocks:
        if b.lifecycle != "active":
            continue
        occ_s, occ_e, k_at = _resolve_sb_timestamps(store, b, span_timestamps)
        if as_of_ep is not None and k_at and _parse_iso_epoch(k_at) > as_of_ep + 1e-6:
            continue
        sb_ts[b.global_id] = (occ_s, occ_e, k_at)
        visible_active.append(b)

    if not visible_active:
        return []

    vis_by_id = {b.global_id: b for b in visible_active}
    vis_ids = set(vis_by_id.keys())

    # 1. Pre-fold `updates` chains onto their visible active terminal SBs
    vis_updated_by: dict[str, list[str]] = defaultdict(list)
    for b in visible_active:
        for uid in b.updates:
            if uid in vis_ids and uid != b.global_id:
                vis_updated_by[uid].append(b.global_id)

    terminal_sbs = [b for b in visible_active if not vis_updated_by.get(b.global_id)]
    term_ids = {b.global_id for b in terminal_sbs}
    revises_by_term: dict[str, list[str]] = {}
    folded_owner: dict[str, str] = {}

    for b in sorted(terminal_sbs, key=lambda x: (_parse_iso_epoch(sb_ts[x.global_id][0]), sb_ord[x.global_id])):
        ancs: set[str] = set()
        q = deque(uid for uid in b.updates if uid in vis_ids and uid != b.global_id)
        while q:
            cur = q.popleft()
            if cur in ancs or cur == b.global_id:
                continue
            ancs.add(cur)
            for p_uid in vis_by_id[cur].updates:
                if p_uid in vis_ids and p_uid not in ancs and p_uid != b.global_id:
                    q.append(p_uid)
        ordered_ancs = sorted(ancs, key=lambda gid: (_parse_iso_epoch(sb_ts[gid][0]), sb_ord[gid]))
        revises_by_term[b.global_id] = ordered_ancs
        folded_owner[b.global_id] = b.global_id
        for anc in ordered_ancs:
            folded_owner[anc] = b.global_id

    # 2. Build active `after` DAG over folded terminal nodes (guaranteeing acyclicity)
    out_edges: dict[str, set[str]] = {tid: set() for tid in term_ids}

    def _can_precede(u: str, v: str) -> bool:
        if u == v or u not in term_ids or v not in term_ids:
            return False
        eu, ev = _parse_iso_epoch(sb_ts[u][0]), _parse_iso_epoch(sb_ts[v][0])
        if eu > ev + 1e-6:
            return False
        if abs(eu - ev) <= 1e-6 and sb_ord[u] >= sb_ord[v]:
            return False
        return True

    # Sort edges deterministically before adding
    explicit_pairs: list[tuple[str, str]] = []
    for b in terminal_sbs:
        tid = b.global_id
        raw_afters = list(b.after)
        for anc in revises_by_term[tid]:
            raw_afters.extend(vis_by_id[anc].after)
        for a_raw in raw_afters:
            u = folded_owner.get(a_raw, a_raw)
            if _can_precede(u, tid):
                explicit_pairs.append((u, tid))

    for u, v in sorted(set(explicit_pairs), key=lambda p: (sb_ord[p[0]], sb_ord[p[1]])):
        if not _creates_cycle(u, v, out_edges):
            out_edges[u].add(v)

    # Optionally integrate high-confidence same-domain Stage D directed continuation edges
    if stage_d_directed_edges:
        sd_pairs: list[tuple[str, str]] = []
        for u_raw, v_raw in stage_d_directed_edges:
            u = folded_owner.get(u_raw, u_raw)
            v = folded_owner.get(v_raw, v_raw)
            if _can_precede(u, v) and _parse_iso_epoch(sb_ts[u][0]) < _parse_iso_epoch(sb_ts[v][0]) - 1e-6:
                sd_pairs.append((u, v))
        for u, v in sorted(set(sd_pairs), key=lambda p: (sb_ord[p[0]], sb_ord[p[1]])):
            if v not in out_edges[u] and not _creates_cycle(u, v, out_edges):
                out_edges[u].add(v)

    # 3. Transitive reduction (Hasse pruning) so shortcuts don't spuriously fracture linear chains
    ordered_term_ids = sorted(term_ids, key=lambda gid: (_parse_iso_epoch(sb_ts[gid][0]), sb_ord[gid]))
    red_out = _transitive_reduction_dag(ordered_term_ids, out_edges)
    red_in: dict[str, set[str]] = {tid: set() for tid in ordered_term_ids}
    for u, vs in red_out.items():
        for v in vs:
            red_in[v].add(u)

    # 4. Natural topology cutting: internal edge iff out_degree(u) == 1 AND in_degree(v) == 1
    internal_next: dict[str, str] = {}
    internal_prev: dict[str, str] = {}
    for u in ordered_term_ids:
        if len(red_out[u]) == 1:
            v = next(iter(red_out[u]))
            if len(red_in[v]) == 1:
                internal_next[u] = v
                internal_prev[v] = u

    chains: list[list[str]] = []
    visited_nodes: set[str] = set()
    for u in ordered_term_ids:
        if u in internal_prev or u in visited_nodes:
            continue
        chain = [u]
        visited_nodes.add(u)
        cur = u
        while cur in internal_next:
            nxt = internal_next[cur]
            if nxt in visited_nodes:
                break
            chain.append(nxt)
            visited_nodes.add(nxt)
            cur = nxt
        chains.append(chain)

    # Defensive sweep (should never trigger on a DAG, guarantees 100% node partition)
    for u in ordered_term_ids:
        if u not in visited_nodes:
            chains.append([u])
            visited_nodes.add(u)

    chains.sort(key=lambda ch: (_parse_iso_epoch(sb_ts[ch[0]][0]), sb_ord[ch[0]]))

    # 5. Materialize Stretch objects with strict bitemporal bounds & idempotent SHA-256
    stretches: list[Stretch] = []
    for idx, ch in enumerate(chains, start=1):
        sid = f"S{idx}"
        head_id, tail_id = ch[0], ch[-1]
        revises_all: list[str] = []
        sess_order: list[str] = []
        occ_starts: list[str] = []
        occ_ends: list[str] = []
        knowns: list[str] = []

        sha_rows = []
        for mid in ch:
            blk = vis_by_id[mid]
            rev_m = revises_by_term.get(mid, [])
            revises_all.extend(rev_m)
            if blk.session_id and blk.session_id not in sess_order:
                sess_order.append(blk.session_id)
            os_m, oe_m, kn_m = sb_ts[mid]
            occ_starts.append(os_m)
            occ_ends.append(oe_m)
            knowns.append(kn_m)
            for anc_id in rev_m:
                knowns.append(sb_ts[anc_id][2])
            sha_rows.append(
                {
                    "id": mid,
                    "text": blk.text,
                    "facets": list(blk.facets),
                    "revises": list(rev_m),
                }
            )

        stretch_sha = _sha256_text(
            json.dumps(sha_rows, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        )
        tail_blk = vis_by_id[tail_id]
        is_open = any(mid in open_front for mid in ch) or (tail_blk.session_id in open_sess)
        is_closed = not is_open

        if not is_closed:
            is_process = False
            summary = ""
        elif len(ch) >= 2:
            # v4.3.1 fix: any closed multi-SB stretch (`len >= 2`) represents multi-step progression
            # or rule revision and is ALWAYS process-bearing regardless of member `standing` flags.
            is_process = True
            summary = ""
        else:
            blk0 = vis_by_id[ch[0]]
            # LCE F11 Temporal UNKNOWN boundary: blocks with no timestamp and no explicit causal
            # ordering remain ordinary reference units (never longitudinal trajectory claims).
            temporal_unknown = (
                not any(occ_starts)
                and not any(knowns)
                and not blk0.after
                and not blk0.updates
                and not revises_all
            )
            is_process = (
                False
                if temporal_unknown
                else _is_unit_stretch_process_bearing(blk0, revises_all, visible_ids=vis_ids)
            )
            summary = blk0.text

        st = Stretch(
            stretch_id=sid,
            stretch_sha256=stretch_sha,
            head_sb_id=head_id,
            tail_sb_id=tail_id,
            member_sb_ids=list(ch),
            revises_sb_ids=list(dict.fromkeys(revises_all)),
            session_ids=sess_order,
            is_closed=is_closed,
            is_process_bearing=is_process,
            stretch_summary=summary,
            occurred_start=_min_iso(occ_starts),
            occurred_end=_max_iso(occ_ends),
            known_at=_max_iso(knowns),
        )

        # Idempotent reuse of previously extracted frozen artifacts when content hash matches
        if existing_by_sha and stretch_sha in existing_by_sha:
            prev = existing_by_sha[stretch_sha]
            if st.is_closed and prev.is_closed:
                if prev.stretch_summary and (len(st.member_sb_ids) >= 2 or not st.stretch_summary):
                    st.stretch_summary = prev.stretch_summary
                st.arc_type = prev.arc_type
                st.operator_tags = list(prev.operator_tags)
                st.slot_expectation = prev.slot_expectation
                st.slot_rupture = prev.slot_rupture
                st.slot_diagnosis = prev.slot_diagnosis
                st.slot_operator = prev.slot_operator

        stretches.append(st)

    return stretches


# ==============================================================================
# Phase 1.2: Three New Incremental SQLite WAL Derived Tables (0 changes to v4.1.1 tables)
# ==============================================================================


class SQLiteStretchStore:
    """Incremental derived projection persistence for `stretches`, `stretch_links`, and `rejected_stretch_pairs`.

    Shares the same SQLite WAL database file as `SQLiteTrueSpanRepository` while leaving all
    existing v4.1.1 tables 100% untouched (0 DDL / column changes) and allowing full rebuilds
    at any time.
    """

    DDL_STATEMENTS: tuple[str, ...] = (
        """
        CREATE TABLE IF NOT EXISTS stretches (
            stretch_id          TEXT PRIMARY KEY,
            stretch_sha256      TEXT NOT NULL UNIQUE,
            head_sb_id          TEXT NOT NULL,
            tail_sb_id          TEXT NOT NULL,
            member_sb_ids_json  TEXT NOT NULL,
            revises_sb_ids_json TEXT NOT NULL DEFAULT '[]',
            session_ids_json    TEXT NOT NULL DEFAULT '[]',
            is_closed           INTEGER NOT NULL CHECK (is_closed IN (0, 1)),
            is_process_bearing  INTEGER NOT NULL CHECK (is_process_bearing IN (0, 1)),
            stretch_summary     TEXT NOT NULL DEFAULT '',
            arc_type            TEXT NOT NULL DEFAULT '',
            operator_tags_json  TEXT NOT NULL DEFAULT '[]',
            slot_expectation    TEXT NOT NULL DEFAULT '',
            slot_rupture        TEXT NOT NULL DEFAULT '',
            slot_diagnosis      TEXT NOT NULL DEFAULT '',
            slot_operator       TEXT NOT NULL DEFAULT '',
            occurred_start      TEXT NOT NULL DEFAULT '',
            occurred_end        TEXT NOT NULL DEFAULT '',
            known_at            TEXT NOT NULL DEFAULT ''
        );
        """,
        "CREATE INDEX IF NOT EXISTS idx_stretches_known_at ON stretches(known_at);",
        "CREATE INDEX IF NOT EXISTS idx_stretches_closed_proc ON stretches(is_closed, is_process_bearing);",
        """
        CREATE TABLE IF NOT EXISTS stretch_links (
            link_id             TEXT PRIMARY KEY,
            stretch_a_id        TEXT NOT NULL REFERENCES stretches(stretch_id) ON DELETE CASCADE,
            stretch_b_id        TEXT NOT NULL REFERENCES stretches(stretch_id) ON DELETE CASCADE,
            link_kind           TEXT NOT NULL CHECK (link_kind IN ('SURFACE2_ANALOGY', 'CROSS_SESSION_BRIDGE')),
            confidence          REAL NOT NULL,
            slot_alignment_json TEXT NOT NULL DEFAULT '{}',
            rationale           TEXT NOT NULL DEFAULT '',
            derived_known_at    TEXT NOT NULL DEFAULT '',
            CHECK (stretch_a_id <> stretch_b_id),
            UNIQUE (stretch_a_id, stretch_b_id, link_kind)
        );
        """,
        "CREATE INDEX IF NOT EXISTS idx_stretch_links_known ON stretch_links(derived_known_at);",
        "CREATE INDEX IF NOT EXISTS idx_stretch_links_a ON stretch_links(stretch_a_id, link_kind);",
        "CREATE INDEX IF NOT EXISTS idx_stretch_links_b ON stretch_links(stretch_b_id, link_kind);",
        """
        CREATE TABLE IF NOT EXISTS rejected_stretch_pairs (
            pair_sha256         TEXT PRIMARY KEY,
            stretch_a_sha256    TEXT NOT NULL,
            stretch_b_sha256    TEXT NOT NULL,
            reject_reason       TEXT NOT NULL DEFAULT '',
            checked_at          TEXT NOT NULL
        );
        """,
    )

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._write_lock = threading.RLock()
        self.init_schema()

    def _connect(self) -> sqlite3.Connection:
        return open_wal_sqlite(self.db_path)

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        with sqlite_write_tx(self._connect, self._write_lock) as conn:
            yield conn

    def init_schema(self) -> None:
        with self._tx() as conn:
            for stmt in self.DDL_STATEMENTS:
                conn.execute(stmt)

    def clear_derived_tables(self, *, keep_rejected: bool = True) -> None:
        """Clear rebuildable derived projection tables (optionally keeping permanent rejection ledger)."""
        with self._tx() as conn:
            conn.execute("DELETE FROM stretch_links;")
            conn.execute("DELETE FROM stretches;")
            if not keep_rejected:
                conn.execute("DELETE FROM rejected_stretch_pairs;")

    def upsert_stretches(self, stretches: Sequence[Stretch], *, replace_all: bool = False) -> None:
        with self._tx() as conn:
            if replace_all:
                conn.execute("DELETE FROM stretch_links;")
                conn.execute("DELETE FROM stretches;")
            for st in stretches:
                if not replace_all:
                    # Avoid dual-UNIQUE collision when a mutated stretch keeps the same stretch_id
                    # with a new stretch_sha256 (or vice versa) across incremental sleep() rounds.
                    conn.execute(
                        "DELETE FROM stretches WHERE stretch_id = ? AND stretch_sha256 <> ?;",
                        (st.stretch_id, st.stretch_sha256),
                    )
                conn.execute(
                    """
                    INSERT INTO stretches(
                        stretch_id, stretch_sha256, head_sb_id, tail_sb_id,
                        member_sb_ids_json, revises_sb_ids_json, session_ids_json,
                        is_closed, is_process_bearing, stretch_summary, arc_type,
                        operator_tags_json, slot_expectation, slot_rupture,
                        slot_diagnosis, slot_operator, occurred_start, occurred_end, known_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(stretch_sha256) DO UPDATE SET
                        stretch_id = excluded.stretch_id,
                        head_sb_id = excluded.head_sb_id,
                        tail_sb_id = excluded.tail_sb_id,
                        member_sb_ids_json = excluded.member_sb_ids_json,
                        revises_sb_ids_json = excluded.revises_sb_ids_json,
                        session_ids_json = excluded.session_ids_json,
                        is_closed = excluded.is_closed,
                        is_process_bearing = excluded.is_process_bearing,
                        stretch_summary = excluded.stretch_summary,
                        arc_type = excluded.arc_type,
                        operator_tags_json = excluded.operator_tags_json,
                        slot_expectation = excluded.slot_expectation,
                        slot_rupture = excluded.slot_rupture,
                        slot_diagnosis = excluded.slot_diagnosis,
                        slot_operator = excluded.slot_operator,
                        occurred_start = excluded.occurred_start,
                        occurred_end = excluded.occurred_end,
                        known_at = excluded.known_at;
                    """,
                    (
                        st.stretch_id,
                        st.stretch_sha256,
                        st.head_sb_id,
                        st.tail_sb_id,
                        json.dumps(st.member_sb_ids, ensure_ascii=False),
                        json.dumps(st.revises_sb_ids, ensure_ascii=False),
                        json.dumps(st.session_ids, ensure_ascii=False),
                        1 if st.is_closed else 0,
                        1 if st.is_process_bearing else 0,
                        st.stretch_summary,
                        st.arc_type,
                        json.dumps(st.operator_tags, ensure_ascii=False),
                        st.slot_expectation,
                        st.slot_rupture,
                        st.slot_diagnosis,
                        st.slot_operator,
                        st.occurred_start,
                        st.occurred_end,
                        st.known_at,
                    ),
                )

    def load_stretches(self, *, as_of: str | None = None) -> list[Stretch]:
        as_ep = _parse_iso_epoch(as_of) if as_of else None
        conn = self._connect()
        try:
            rows = conn.execute("SELECT * FROM stretches ORDER BY rowid ASC;").fetchall()
            out: list[Stretch] = []
            for r in rows:
                k_at = str(r["known_at"])
                if as_ep is not None and k_at and _parse_iso_epoch(k_at) > as_ep + 1e-6:
                    continue
                out.append(
                    Stretch(
                        stretch_id=str(r["stretch_id"]),
                        stretch_sha256=str(r["stretch_sha256"]),
                        head_sb_id=str(r["head_sb_id"]),
                        tail_sb_id=str(r["tail_sb_id"]),
                        member_sb_ids=list(json.loads(r["member_sb_ids_json"])),
                        revises_sb_ids=list(json.loads(r["revises_sb_ids_json"])),
                        session_ids=list(json.loads(r["session_ids_json"])),
                        is_closed=bool(int(r["is_closed"]) == 1),
                        is_process_bearing=bool(int(r["is_process_bearing"]) == 1),
                        stretch_summary=str(r["stretch_summary"]),
                        arc_type=str(r["arc_type"]),
                        operator_tags=list(json.loads(r["operator_tags_json"])),
                        slot_expectation=str(r["slot_expectation"]),
                        slot_rupture=str(r["slot_rupture"]),
                        slot_diagnosis=str(r["slot_diagnosis"]),
                        slot_operator=str(r["slot_operator"]),
                        occurred_start=str(r["occurred_start"]),
                        occurred_end=str(r["occurred_end"]),
                        known_at=k_at,
                    )
                )
            return out
        finally:
            conn.close()

    def upsert_stretch_links(self, links: Sequence[StretchLink]) -> None:
        if not links:
            return
        with self._tx() as conn:
            for lk in links:
                conn.execute(
                    """
                    INSERT INTO stretch_links(
                        link_id, stretch_a_id, stretch_b_id, link_kind,
                        confidence, slot_alignment_json, rationale, derived_known_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(stretch_a_id, stretch_b_id, link_kind) DO UPDATE SET
                        link_id = excluded.link_id,
                        confidence = excluded.confidence,
                        slot_alignment_json = excluded.slot_alignment_json,
                        rationale = excluded.rationale,
                        derived_known_at = excluded.derived_known_at;
                    """,
                    (
                        lk.link_id,
                        lk.stretch_a_id,
                        lk.stretch_b_id,
                        lk.link_kind,
                        float(lk.confidence),
                        json.dumps(lk.slot_alignment, ensure_ascii=False),
                        lk.rationale,
                        lk.derived_known_at,
                    ),
                )

    def load_stretch_links(self, *, as_of: str | None = None) -> list[StretchLink]:
        as_ep = _parse_iso_epoch(as_of) if as_of else None
        conn = self._connect()
        try:
            rows = conn.execute("SELECT * FROM stretch_links ORDER BY rowid ASC;").fetchall()
            out: list[StretchLink] = []
            for r in rows:
                dk = str(r["derived_known_at"])
                if as_ep is not None and dk and _parse_iso_epoch(dk) > as_ep + 1e-6:
                    continue
                out.append(
                    StretchLink(
                        link_id=str(r["link_id"]),
                        stretch_a_id=str(r["stretch_a_id"]),
                        stretch_b_id=str(r["stretch_b_id"]),
                        link_kind=str(r["link_kind"]),
                        confidence=float(r["confidence"]),
                        slot_alignment=dict(json.loads(r["slot_alignment_json"] or "{}")),
                        rationale=str(r["rationale"]),
                        derived_known_at=dk,
                    )
                )
            return out
        finally:
            conn.close()

    def record_rejected_pairs(self, pairs: Sequence[RejectedStretchPair]) -> None:
        if not pairs:
            return
        now = _utc_now_iso()
        with self._tx() as conn:
            for p in pairs:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO rejected_stretch_pairs(
                        pair_sha256, stretch_a_sha256, stretch_b_sha256, reject_reason, checked_at
                    ) VALUES (?, ?, ?, ?, ?);
                    """,
                    (
                        p.pair_sha256,
                        p.stretch_a_sha256,
                        p.stretch_b_sha256,
                        p.reject_reason,
                        p.checked_at or now,
                    ),
                )

    def load_rejected_pair_shas(self) -> set[str]:
        conn = self._connect()
        try:
            return {
                str(r["pair_sha256"])
                for r in conn.execute("SELECT pair_sha256 FROM rejected_stretch_pairs;").fetchall()
            }
        finally:
            conn.close()

    def load_rejected_pairs(self) -> list[RejectedStretchPair]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT * FROM rejected_stretch_pairs ORDER BY checked_at ASC, pair_sha256 ASC;"
            ).fetchall()
            return [
                RejectedStretchPair(
                    pair_sha256=str(r["pair_sha256"]),
                    stretch_a_sha256=str(r["stretch_a_sha256"]),
                    stretch_b_sha256=str(r["stretch_b_sha256"]),
                    reject_reason=str(r["reject_reason"]),
                    checked_at=str(r["checked_at"]),
                )
                for r in rows
            ]
        finally:
            conn.close()


# ==============================================================================
# Phase 2.1: Dynamic Self-Anchor Banned-Word Linter & Dual-Artifact Extraction
# ==============================================================================


def _stretch_source_text(store: TrueSpanStore, st: Stretch) -> str:
    chunks: list[str] = []
    for mid in st.member_sb_ids:
        b = store.block_by_id.get(mid)
        if b is not None:
            chunks.append(b.text)
            if b.facets:
                chunks.append(" ".join(b.facets))
    return " ".join(chunks)


def build_stretch_bm25(store: TrueSpanStore, stretches: Sequence[Stretch]) -> SaturatedBM25:
    """Build corpus-wide `SaturatedBM25` over all active Stretches for dynamic self-anchor IDF extraction."""
    docs = [_stretch_source_text(store, st) for st in stretches]
    return SaturatedBM25(docs, max_df_ratio=0.15)


def _protected_compound_spans(text: str) -> list[tuple[int, int]]:
    """Locate character intervals `[start, end)` of universal generic system compounds in `text`."""
    spans: list[tuple[int, int]] = []
    if not text:
        return spans
    for comp in _SORTED_SYSTEM_COMPOUNDS:
        start = 0
        while True:
            idx = text.find(comp, start)
            if idx == -1:
                break
            spans.append((idx, idx + len(comp)))
            start = idx + len(comp)
    return spans


def _overlaps_protected(start: int, end: int, protected: Sequence[tuple[int, int]]) -> bool:
    for p_s, p_e in protected:
        if start < p_e and end > p_s:
            return True
    return False


def _replace_unprotected_cjk(text: str, term: str, replacement: str) -> str:
    """Replace occurrences of CJK `term` in `text` ONLY outside protected system compound spans."""
    if not term or term not in text:
        return text
    protected = _protected_compound_spans(text)
    out_parts: list[str] = []
    cursor = 0
    tlen = len(term)
    while True:
        idx = text.find(term, cursor)
        if idx == -1:
            out_parts.append(text[cursor:])
            break
        if _overlaps_protected(idx, idx + tlen, protected):
            out_parts.append(text[cursor : idx + 1])
            cursor = idx + 1
        else:
            out_parts.append(text[cursor:idx])
            out_parts.append(replacement)
            cursor = idx + tlen
    return "".join(out_parts)


def extract_self_anchor_banned_terms(
    store: TrueSpanStore,
    st: Stretch,
    bm25: SaturatedBM25,
    *,
    idf_threshold: float = 5.5,
    max_prompt_terms: int = 24,
) -> list[str]:
    """Automatically derive a Stretch's own self-anchor entity ban-list from corpus `SaturatedBM25` (zero hardcoded domain lists).

    v4.3.1 lexical-boundary discipline:
    1. Code/file/path identifiers (`*.py`, `*.sqlite`, `snake_case`, URLs, ports).
    2. Facet tags attached to this Stretch's member SBs (excluding abstract/system allowlists).
    3. Complete boundary-delimited ASCII identifiers (`len >= 3`, `idf >= eff_idf`).
    4. Complete lexical CJK tokens (standalone boundary-delimited 2-char nouns) or `>= 3`-char
       high-IDF proper entity phrases ONLY — NEVER sliding-window cross-word 2-grams sliced out
       of multi-character words, and NEVER substrings of generic system compounds (`后台进程`,
       `时间窗口`, `目标对象`, `状态转移`, `触发条件`, etc.).
    """
    src_text = _stretch_source_text(store, st)
    if not src_text.strip():
        return []

    n_docs = max(bm25.n, 1)
    eff_idf = (
        idf_threshold
        if n_docs >= 150
        else max(1.35, min(idf_threshold, 0.78 * math.log(1.0 + n_docs)))
    )

    scored: dict[str, float] = {}

    # 1. Code/file/path identifiers
    for m in _CODE_PATH_RE.finditer(src_text):
        tok = m.group(0).strip()
        if len(tok) >= 3:
            scored[tok] = max(scored.get(tok, 0.0), 100.0)

    # 2. Facet labels of this stretch's member SBs
    for mid in st.member_sb_ids:
        blk = store.block_by_id.get(mid)
        if blk is None:
            continue
        for fc in blk.facets:
            fc_s = fc.strip()
            if (
                len(fc_s) >= 2
                and fc_s not in _ABSTRACT_ROLE_ALLOWLIST
                and fc_s not in _GENERIC_SYSTEM_COMPOUNDS
            ):
                scored[fc_s] = max(scored.get(fc_s, 0.0), 90.0)

    # 3. Complete boundary-delimited ASCII identifiers (len >= 3)
    for m in _ASCII_IDENT_RE.finditer(src_text):
        tok = m.group(0).strip()
        tok_low = tok.lower()
        if tok_low.isdigit() or tok_low in _ABSTRACT_ROLE_ALLOWLIST:
            continue
        idf_val = bm25.idf.get(tok_low, 0.0)
        if idf_val >= eff_idf:
            scored[tok] = max(scored.get(tok, 0.0), idf_val)

    # 4. Complete lexical CJK tokens & >= 3-char high-IDF entity phrases (never cross-word 2-grams)
    masked_src = src_text
    for comp in _SORTED_SYSTEM_COMPOUNDS:
        if comp in masked_src:
            masked_src = masked_src.replace(comp, " ")

    for run in re.findall(r"[\u4e00-\u9fff]{2,}", masked_src):
        for seg in _CJK_FUNCTION_SPLIT_RE.split(run):
            seg = seg.strip()
            if len(seg) < 2 or seg in _ABSTRACT_ROLE_ALLOWLIST or seg in _GENERIC_SYSTEM_COMPOUNDS:
                continue
            if len(seg) == 2:
                idf_val = bm25.idf.get(seg, 0.0)
                if idf_val >= eff_idf:
                    scored[seg] = max(scored.get(seg, 0.0), idf_val)
                continue
            # len(seg) >= 3: extract only >= 3-char proper entity phrases from high-IDF bigrams
            bgs = [seg[k : k + 2] for k in range(len(seg) - 1)]
            bg_idfs = [
                0.0 if bg in _ABSTRACT_ROLE_ALLOWLIST else bm25.idf.get(bg, 0.0)
                for bg in bgs
            ]
            max_bg = max(bg_idfs, default=0.0)
            if max_bg < eff_idf:
                continue
            mean_bg = sum(bg_idfs) / max(len(bg_idfs), 1)
            if len(seg) <= 6 and mean_bg >= 0.72 * eff_idf:
                scored[seg] = max(scored.get(seg, 0.0), max_bg)
                continue
            # Otherwise merge maximal contiguous runs of >= 2 high-IDF bigrams (>= 3 chars)
            k = 0
            while k < len(bgs):
                if bg_idfs[k] >= eff_idf:
                    end_k = k
                    while end_k + 1 < len(bgs) and bg_idfs[end_k + 1] >= eff_idf * 0.85:
                        end_k += 1
                    if end_k - k + 1 >= 2:
                        phrase = seg[k : min(end_k + 2, k + 8)]
                        if (
                            len(phrase) >= 3
                            and phrase not in _ABSTRACT_ROLE_ALLOWLIST
                            and phrase not in _GENERIC_SYSTEM_COMPOUNDS
                        ):
                            scored[phrase] = max(
                                scored.get(phrase, 0.0),
                                max(bg_idfs[k : end_k + 1]),
                            )
                    k = end_k + 1
                else:
                    k += 1

    ranked = sorted(scored.items(), key=lambda kv: (-kv[1], -len(kv[0]), kv[0]))
    return [w for w, _ in ranked[:max_prompt_terms]]


def lint_structure_card(
    card: StretchStructureCard,
    banned_terms: Sequence[str],
) -> list[str]:
    """Validate that a `StretchStructureCard`'s 4 relational slots contain ZERO self-anchor entities, code paths, or bare numbers."""
    if card.arc_type == "ROUTINE_LINEAR":
        return []
    violations: list[str] = []
    slot_map = {
        "slot_expectation": card.slot_expectation,
        "slot_rupture": card.slot_rupture,
        "slot_diagnosis": card.slot_diagnosis,
        "slot_operator": card.slot_operator,
    }
    banned_clean = [
        t.strip()
        for t in banned_terms
        if t
        and len(t.strip()) >= 2
        and t.strip() not in _ABSTRACT_ROLE_ALLOWLIST
        and t.strip() not in _GENERIC_SYSTEM_COMPOUNDS
    ]
    for s_name, s_val in slot_map.items():
        val = (s_val or "").strip()
        if not val:
            violations.append(f"{s_name}: empty slot for non-routine arc_type={card.arc_type}")
            continue
        for m in _CODE_PATH_RE.finditer(val):
            violations.append(f"{s_name}: code/path identifier {m.group(0)!r}")
        for m in _NUMBER_OR_DATE_RE.finditer(val):
            violations.append(f"{s_name}: numeric/date literal {m.group(0)!r}")
        prot_spans = _protected_compound_spans(val)
        for bt in banned_clean:
            is_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in bt)
            if is_cjk:
                if bt in val:
                    for m in re.finditer(re.escape(bt), val):
                        if not _overlaps_protected(m.start(), m.end(), prot_spans):
                            violations.append(f"{s_name}: self-anchor entity {bt!r}")
                            break
            else:
                if re.search(rf"(?i)(?<![A-Za-z0-9_]){re.escape(bt)}(?![A-Za-z0-9_])", val):
                    violations.append(f"{s_name}: self-anchor identifier {bt!r}")
    return violations


def sanitize_structure_card(
    card: StretchStructureCard,
    banned_terms: Sequence[str],
) -> StretchStructureCard:
    """Deterministic safety-net replacement ensuring 0 self-anchor entity tokens survive without chopping compound words."""
    if card.arc_type == "ROUTINE_LINEAR":
        return card
    banned_sorted = sorted(
        {
            t.strip()
            for t in banned_terms
            if t
            and len(t.strip()) >= 2
            and t.strip() not in _ABSTRACT_ROLE_ALLOWLIST
            and t.strip() not in _GENERIC_SYSTEM_COMPOUNDS
        },
        key=lambda x: (-len(x), x),
    )

    def _clean_slot(text: str, fallback: str) -> str:
        s = (text or "").strip()
        s = _CODE_PATH_RE.sub("目标组件", s)
        s = _NUMBER_OR_DATE_RE.sub("定量阈值", s)
        for bt in banned_sorted:
            is_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in bt)
            if is_cjk:
                if bt in s:
                    s = _replace_unprotected_cjk(s, bt, "目标对象")
            else:
                s = re.sub(
                    rf"(?i)(?<![A-Za-z0-9_]){re.escape(bt)}(?![A-Za-z0-9_])",
                    "目标组件",
                    s,
                )
        s = re.sub(r"(?:目标对象){2,}", "目标对象", s)
        s = re.sub(r"(?:目标组件){2,}", "目标组件", s)
        s = re.sub(r"(?:定量阈值){2,}", "定量阈值", s)
        s = " ".join(s.split()).strip()
        return s if len(s) >= 6 else fallback

    return StretchStructureCard(
        stretch_id=card.stretch_id,
        stretch_summary=card.stretch_summary,
        arc_type=card.arc_type,
        operator_tags=list(card.operator_tags),
        slot_expectation=_clean_slot(card.slot_expectation, "主链路默认依赖既有表层代理信号与前置假设维持运转"),
        slot_rupture=_clean_slot(card.slot_rupture, "表层信号与真实状态背离或删去使能约束引发静默失效"),
        slot_diagnosis=_clean_slot(card.slot_diagnosis, "通过外部独立对照或反例核验揭穿真实根因与盲区"),
        slot_operator=_clean_slot(card.slot_operator, "引入保留刚性约束与独立回执核验的结构性修补算子"),
    )


def build_stretch_extraction_prompt(
    batch_items: Sequence[dict[str, Any]],
    *,
    retry_feedback: Mapping[str, list[str]] | None = None,
) -> str:
    """Build compact dual-artifact slow-path prompt (`stretch_summary` + 4-slot relational skeleton).

    Inputs are pre-scrubbed via `scrub_egress_text`. Strictly domain-agnostic.
    """
    arc_list = ", ".join(ARC_TYPES)
    op_list = ", ".join(OPERATOR_TAGS)
    lines = [
        "你是认知结构投影抽取器。请为下面每个已收口的经历段（Stretch）产出双产物 JSON 数组：",
        "",
        "## 规则",
        "1. `stretch_summary`：仅当 `needs_summary=true`（多块链段）时生成 1–2 句凝练总结（按“起因 → 阻碍/转折 → 定论”），保留模块名与业务辨识锚点，严禁出现裸度量小数或行号；当 `needs_summary=false`（单块 Unit-Stretch）时输出空字符串 `\"\"`。",
        f"2. `arc_type`：必须从以下枚举选一：[{arc_list}]。",
        "   - 若全段仅为常规按部就班推进、静态配置记录、资料整理或顺延微调，**无任何预期违背、盲区暴露、静默失真、过严拦截、权衡折返、反例证伪或方案回滚**，必须标为 `\"ROUTINE_LINEAR\"`，且 `operator_tags=[]`、四个槽位全部留空 `\"\"`。",
        "   - 否则从其余非平庸演化类型中选最贴切的一类。",
        f"3. `operator_tags`：对非 `ROUTINE_LINEAR` 段，从以下通用系统关系算子中选 1–2 个：[{op_list}]。",
        "4. **四槽位纯关系骨架**（仅对非 `ROUTINE_LINEAR` 段填写，每槽 1 句精炼中文，15–45 字）：",
        "   - `slot_expectation`：原定假设、依赖的表层代理信号或守卫方式；",
        "   - `slot_rupture`：实际失真、静默漏报、被删前提或失效的因果机制；",
        "   - `slot_diagnosis`：揭穿盲区、撞上硬边界或锁定根因的外部对照动作；",
        "   - `slot_operator`：最终落地的结构性修补算子或边界重算规约。",
        "   - **绝对脱域禁词铁律**：四个槽位中只允许使用抽象角色变量（如“主链路、表层探针、真实状态、守卫门禁、下游消费端、独立回执、外部对照、刚性约束、使能前提、跨层外推、异构备份、目标组件、业务对象”），**严禁出现任何具体业务名词、领域实体、文件名/代码标识符、数字或日期**，尤其严禁出现每段列出的 `forbidden_terms`！",
        "   - **反套话铁律**：严禁对不同经历段复用相同的固定模板句式（如反复套用同一开头或结尾），每段的四槽位必须精准刻画该段独有的因果失真与修补机制。",
        "   - **事实保真与禁止脑补铁律**：`slot_diagnosis` 与 `slot_operator` 必须严格忠实于输入步骤中**已实际发生、已验证或已落地执行**的排查与修补，严禁把未证实的请求、半途中断的测试或理想化口号脑补成“已落地门禁/已收口”；若全段尚无明确闭环或仅停留在待验证提问，必须标为 `ROUTINE_LINEAR`，或在 `slot_operator` 如实写明“尚未闭环、停留在待验证阶段”。",
        "",
        '仅输出严格 JSON 数组：`[{"stretch_id":"S1","stretch_summary":"...","arc_type":"...","operator_tags":["..."],"slot_expectation":"...","slot_rupture":"...","slot_diagnosis":"...","slot_operator":"..."}]`',
        "",
        "## 待处理段列表",
    ]
    for item in batch_items:
        sid = str(item["stretch_id"])
        clean_steps = [
            scrub_egress_text(
                str(t), trust_zone="cloud", redact_credentials=True, redact_pii=False
            )
            for t in item["member_texts"]
        ]
        fb_terms = list(item.get("forbidden_terms") or ())
        lines.append(
            f"- {sid} | needs_summary={str(bool(item['needs_summary'])).lower()} | "
            f"forbidden_terms={json.dumps(fb_terms, ensure_ascii=False)}"
        )
        for idx_s, stxt in enumerate(clean_steps, start=1):
            lines.append(f"  Step {idx_s}: {stxt}")
        if retry_feedback and sid in retry_feedback:
            lines.append(f"  [上次违规，务必改写为纯抽象角色变量]: {'; '.join(retry_feedback[sid][:6])}")
    return "\n".join(lines)


def parse_stretch_extraction_response(
    raw_output: str,
    valid_stretch_ids: set[str],
) -> dict[str, StretchStructureCard]:
    """Parse LLM JSON array into `{stretch_id: StretchStructureCard}`."""
    items = _extract_json_array(raw_output)
    out: dict[str, StretchStructureCard] = {}
    valid_arcs = set(ARC_TYPES)
    valid_ops = set(OPERATOR_TAGS)
    for row in items:
        sid = str(row.get("stretch_id") or "").strip()
        if sid not in valid_stretch_ids:
            continue
        arc = str(row.get("arc_type") or "ROUTINE_LINEAR").strip().upper()
        if arc not in valid_arcs:
            arc = "DRIFTED_CHAIN" if row.get("slot_rupture") else "ROUTINE_LINEAR"
        ops = [
            str(t).strip().upper()
            for t in (row.get("operator_tags") or ())
            if str(t).strip().upper() in valid_ops
        ][:2]
        if arc == "ROUTINE_LINEAR":
            card = StretchStructureCard(
                stretch_id=sid,
                stretch_summary=str(row.get("stretch_summary") or "").strip(),
                arc_type="ROUTINE_LINEAR",
                operator_tags=[],
                slot_expectation="",
                slot_rupture="",
                slot_diagnosis="",
                slot_operator="",
            )
        else:
            card = StretchStructureCard(
                stretch_id=sid,
                stretch_summary=str(row.get("stretch_summary") or "").strip(),
                arc_type=arc,
                operator_tags=list(dict.fromkeys(ops)),
                slot_expectation=str(row.get("slot_expectation") or "").strip(),
                slot_rupture=str(row.get("slot_rupture") or "").strip(),
                slot_diagnosis=str(row.get("slot_diagnosis") or "").strip(),
                slot_operator=str(row.get("slot_operator") or "").strip(),
            )
        out[sid] = card
    return out


_FALLBACK_SLOT_EXPECTATION = "主链路依据局部验证结果或表层信号假定既有条件持续成立"
_FALLBACK_SLOT_RUPTURE = "真实状态受隐性刚性约束或静默漏报影响导致原假设失真失效"
_FALLBACK_SLOT_DIAGNOSIS = "通过外部反例核验或独立对照排查暴露盲区并锁定根因"
_FALLBACK_SLOT_OPERATOR = "引入显式保留刚性约束与独立核验的结构性修补并重算边界"


def is_deterministic_fallback_card(st: Stretch) -> bool:
    """Return True if a closed process-bearing stretch still holds the zero-LLM template card."""
    if not st.is_process_bearing:
        return False
    rup = (st.slot_rupture or "").strip()
    op = (st.slot_operator or "").strip()
    exp = (st.slot_expectation or "").strip()
    return (
        rup == _FALLBACK_SLOT_RUPTURE
        or op == _FALLBACK_SLOT_OPERATOR
        or exp == _FALLBACK_SLOT_EXPECTATION
    )


def _deterministic_fallback_card(
    store: TrueSpanStore,
    st: Stretch,
    banned_terms: Sequence[str],
) -> StretchStructureCard:
    """Zero-LLM deterministic fallback card for offline tests / parse gaps."""
    member_texts = [
        store.block_by_id[mid].text for mid in st.member_sb_ids if mid in store.block_by_id
    ]
    summary = (
        st.stretch_summary
        if st.stretch_summary
        else (
            member_texts[0]
            if len(member_texts) == 1
            else f"{member_texts[0]} → {member_texts[-1]}"
        )
    )
    joined = " ".join(member_texts)
    if not st.is_process_bearing or not _CJK_PROCESS_CUE_RE.search(joined):
        return StretchStructureCard(
            stretch_id=st.stretch_id,
            stretch_summary=summary,
            arc_type="ROUTINE_LINEAR",
        )
    card = StretchStructureCard(
        stretch_id=st.stretch_id,
        stretch_summary=summary,
        arc_type="ASSUMPTION_FALSIFIED" if re.search(r"外推|证伪|删去|假设|约束", joined) else "DRIFTED_CHAIN",
        operator_tags=["CONSTRAINT_PRESERVING_RECOMPUTE"],
        slot_expectation=_FALLBACK_SLOT_EXPECTATION,
        slot_rupture=_FALLBACK_SLOT_RUPTURE,
        slot_diagnosis=_FALLBACK_SLOT_DIAGNOSIS,
        slot_operator=_FALLBACK_SLOT_OPERATOR,
    )
    return sanitize_structure_card(card, banned_terms)


_SB_HEADER_OR_ROLE_RE = re.compile(
    r"\[(?:常驻规则|事件记录|状态更新)[^\]\n]{0,80}\]|(?:用户|助手|系统)\s*[:：]"
)
_OFFLINE_OPERATOR_RULES: tuple[tuple[str, str], ...] = (
    ("SILENT_DROP", r"(?:静默|无报错|看似正常|漏报|吞掉|未触发|空返回|未发出|没收到|漏写|断更)"),
    ("PROXY_STATE_DIVERGENCE", r"(?:表层|假活|假阳|误判|错位|背离|混计|同名|不等于|并非真实|遮蔽|幻觉)"),
    ("THRESHOLD_CLIPPING", r"(?:截断|上限|硬编码|越界|过滤|一刀切|样本过少|饱和|封顶)"),
    ("RESOURCE_CONTENTION", r"(?:过热|打满|强杀|死锁|跨线程|配额|耗尽|限流|显存|带宽|瓶颈|单点故障)"),
    ("STATE_STALENESS", r"(?:滞后|停留在|未同步|未清理|残留|陈旧|版本冲突|漂移|不同步|未更新)"),
    ("UNCONDITIONAL_EXTRAPOLATION", r"(?:外推|泛化失真|高估|堆砌|盲目|超前假设|未经验证|局部样本|假定)"),
    ("INDEPENDENT_RECEIPT_AUDIT", r"(?:复审|独立|门禁|审计|拦截|对账|回执|未获授权|只读|阻断)"),
    ("ROLLBACK_PRUNING", r"(?:回退|回滚|撤回|停用|暂停|删除|精简|收敛|隔离|放弃)"),
    ("CORRELATED_FAILURE_DOMAIN", r"(?:共用|连带|宿主级|继承|全局共享|同源|一并|牵连)"),
    ("ASYMMETRIC_GUARD", r"(?:过严|误伤|白名单|空表|越界拦截|拒绝|只拦)"),
    ("CASCADE_AMPLIFICATION", r"(?:复利|放大|连环|死循环|反复重启|雪崩)"),
)


def _match_offline_operators(joined: str) -> tuple[list[str], str] | None:
    """Rank all 11 domain-agnostic operator rules by distinct hit count and assign arc_type."""
    scored: list[tuple[int, int, str]] = []
    for r_idx, (tag, pat) in enumerate(_OFFLINE_OPERATOR_RULES):
        distinct_hits = {m.group(0) for m in re.finditer(pat, joined)}
        if distinct_hits:
            scored.append((len(distinct_hits), -r_idx, tag))
    if not scored:
        return None
    scored.sort(reverse=True)
    matched_ops = [r[2] for r in scored[:2]]
    if "SILENT_DROP" in matched_ops or "PROXY_STATE_DIVERGENCE" in matched_ops:
        arc = "SILENT_BLINDSPOT"
    elif "ASYMMETRIC_GUARD" in matched_ops:
        arc = "OVER_STRICT_GUARD"
    elif "THRESHOLD_CLIPPING" in matched_ops or "RESOURCE_CONTENTION" in matched_ops:
        arc = "LOCAL_GAIN_GLOBAL_LOSS"
    elif re.search(r"证伪|推翻|反证|并非|误报|其实不是", joined):
        arc = "ASSUMPTION_FALSIFIED"
    else:
        arc = "DRIFTED_CHAIN"
    return matched_ops, arc


_PLACEHOLDER_TOKENS: tuple[str, ...] = ("定量阈值", "目标组件", "目标对象")
_DEGENERATE_SHELL_RE = re.compile(
    r"(?:```|(?:^|\s)#{1,6}\s|\|[\s:-]{2,}\||\[[^\]]{1,60}\]\(|\]\([^\)]*$|"
    r"</?mr_mem_[a-z_]+|TEST\s+RESULTS|\bYou are\s)",
    re.IGNORECASE,
)


def is_degenerate_structure_slot(text: str) -> bool:
    """True if a 4-slot string is markdown/shell noise or placeholder-saturated boilerplate."""
    s = (text or "").strip()
    if not s or _DEGENERATE_SHELL_RE.search(s):
        return True
    ph_hits = sum(s.count(tok) for tok in _PLACEHOLDER_TOKENS)
    if ph_hits >= 3:
        return True
    if ph_hits >= 1:
        rem = s
        for tok in _PLACEHOLDER_TOKENS:
            rem = rem.replace(tok, "")
        rem_chars = len(re.findall(r"[\u4e00-\u9fffA-Za-z0-9]", rem))
        if (ph_hits >= 2 and rem_chars < 6) or rem_chars < 4:
            return True
    return False


def has_degenerate_structure_card(st: Stretch) -> bool:
    """True if a process-bearing stretch holds placeholder-saturated or shell-noise core slots."""
    return is_degenerate_structure_slot(st.slot_rupture) or is_degenerate_structure_slot(
        st.slot_operator
    )


def _offline_structural_card(
    store: TrueSpanStore,
    st: Stretch,
    banned_terms: Sequence[str],
) -> StretchStructureCard:
    """Domain-agnostic zero-LLM 4-slot structural extractor with zero template skeletons."""
    member_texts = [
        store.block_by_id[mid].text for mid in st.member_sb_ids if mid in store.block_by_id
    ]
    if not member_texts or not st.is_process_bearing:
        return _deterministic_fallback_card(store, st, banned_terms)
    clean_texts = [
        t
        for t in (
            re.sub(r"\s+", " ", _SB_HEADER_OR_ROLE_RE.sub(" ", raw)).strip()
            for raw in member_texts
        )
        if t
    ]
    joined = " ".join(clean_texts)
    if not joined or not _CJK_PROCESS_CUE_RE.search(joined):
        return _deterministic_fallback_card(store, st, banned_terms)
    matched = _match_offline_operators(joined)
    clauses = [
        c.strip()
        for c in re.split(r"[。；;！!？?\n|]+", joined)
        if len(c.strip()) >= 12 and not _DEGENERATE_SHELL_RE.search(c.strip())
    ]
    if matched is None or len(clauses) < 2:
        return _deterministic_fallback_card(store, st, banned_terms)
    matched_ops, arc = matched
    summary = st.stretch_summary or (
        member_texts[0] if len(member_texts) == 1 else f"{member_texts[0]} → {member_texts[-1]}"
    )
    exp_c = clauses[0][:96]
    rup_c = next(
        (c[:96] for c in clauses if re.search(r"(?:但|却|结果|导致|报错|失败|漏|误|冲突|阻塞|卡在|缺失|反证|超时|异常)", c)),
        clauses[1][:96],
    )
    dia_c = next(
        (c[:96] for c in clauses if re.search(r"(?:排查|核查|实测|复审|发现|根因|真因|对比|验证|定位|查明|查清|原因|核对|测试)", c) and c[:96] != exp_c),
        clauses[min(len(clauses) - 1, max(1, len(clauses) // 2))][:96],
    )
    op_c = next(
        (c[:96] for c in reversed(clauses) if re.search(r"(?:改为|修复|确立|保留|暂停|回退|采用|定为|隔离|补齐|原则|切回|收口)", c) and c[:96] != rup_c),
        clauses[-1][:96],
    )
    if not rup_c or not op_c or rup_c == op_c:
        return _deterministic_fallback_card(store, st, banned_terms)
    clean_card = sanitize_structure_card(
        StretchStructureCard(
            stretch_id=st.stretch_id,
            stretch_summary=summary,
            arc_type=arc,
            operator_tags=matched_ops,
            slot_expectation=exp_c,
            slot_rupture=rup_c,
            slot_diagnosis=dia_c,
            slot_operator=op_c,
        ),
        banned_terms,
    )
    if (
        lint_structure_card(clean_card, banned_terms)
        or len(clean_card.slot_rupture.strip()) < 10
        or len(clean_card.slot_operator.strip()) < 10
        or is_degenerate_structure_slot(clean_card.slot_rupture)
        or is_degenerate_structure_slot(clean_card.slot_operator)
    ):
        return _deterministic_fallback_card(store, st, banned_terms)
    return clean_card


def extract_stretch_cards(
    store: TrueSpanStore,
    stretches: list[Stretch],
    *,
    llm_fn: Callable[[str], str] | None = None,
    bm25: SaturatedBM25 | None = None,
    batch_size: int = 12,
    max_workers: int = 1,
    idf_threshold: float = 5.5,
    max_lint_retries: int = 1,
    offline_structural: bool = False,
) -> dict[str, Any]:
    """Extract frozen dual artifacts (`stretch_summary` + dynamic-banned 4-slot `StretchStructureCard`) in place.

    - Skips open stretches (`is_closed=False`).
    - Skips stretches that already hold frozen artifacts (idempotent incremental execution).
    - `Unit-Stretch` (`len == 1`) reuses `SB.text` for `stretch_summary` (`0` summary cost).
    - Runs `lint_structure_card` against each stretch's auto-extracted self-anchor ban-list,
      triggering targeted retry then deterministic sanitization so 0 self-anchor tokens leak.
    """
    eff_bm25 = bm25 or build_stretch_bm25(store, stretches)
    todo: list[Stretch] = []
    for st in stretches:
        if not st.is_closed:
            continue
        needs_sum = len(st.member_sb_ids) >= 2 and not st.stretch_summary.strip()
        needs_card = st.is_process_bearing and (
            not st.arc_type.strip()
            or ((llm_fn is not None or offline_structural) and is_deterministic_fallback_card(st))
        )
        if needs_sum or needs_card:
            todo.append(st)

    if not todo:
        return {
            "processed": 0,
            "llm_calls": 0,
            "lint_retries": 0,
            "sanitized_count": 0,
            "non_routine_count": sum(1 for s in stretches if s.is_eligible_for_linking),
        }

    banned_by_sid: dict[str, list[str]] = {
        st.stretch_id: extract_self_anchor_banned_terms(
            store, st, eff_bm25, idf_threshold=idf_threshold
        )
        for st in todo
    }
    st_by_id = {st.stretch_id: st for st in todo}

    if llm_fn is None:
        card_fn = _offline_structural_card if offline_structural else _deterministic_fallback_card
        for st in todo:
            card = card_fn(store, st, banned_by_sid[st.stretch_id])
            if len(st.member_sb_ids) >= 2 and card.stretch_summary:
                st.stretch_summary = card.stretch_summary
            if st.is_process_bearing:
                st.arc_type = card.arc_type
                st.operator_tags = list(card.operator_tags)
                st.slot_expectation = card.slot_expectation
                st.slot_rupture = card.slot_rupture
                st.slot_diagnosis = card.slot_diagnosis
                st.slot_operator = card.slot_operator
        return {
            "processed": len(todo),
            "llm_calls": 0,
            "lint_retries": 0,
            "sanitized_count": 0,
            "non_routine_count": sum(1 for s in stretches if s.is_eligible_for_linking),
        }

    batches = [todo[i : i + batch_size] for i in range(0, len(todo), batch_size)]
    stats_lock = threading.Lock()
    stats = {"llm_calls": 0, "lint_retries": 0, "sanitized_count": 0}

    def _run_batch(batch: list[Stretch]) -> dict[str, StretchStructureCard]:
        items = [
            {
                "stretch_id": st.stretch_id,
                "needs_summary": len(st.member_sb_ids) >= 2,
                "member_texts": [
                    store.block_by_id[mid].text
                    for mid in st.member_sb_ids
                    if mid in store.block_by_id
                ],
                "forbidden_terms": banned_by_sid[st.stretch_id],
            }
            for st in batch
        ]
        valid_ids = {st.stretch_id for st in batch}
        prompt = build_stretch_extraction_prompt(items)
        raw = llm_fn(prompt)
        with stats_lock:
            stats["llm_calls"] += 1
        parsed = parse_stretch_extraction_response(raw, valid_ids)

        # Dynamic self-anchor banned-word lint + targeted retry
        for _ in range(max_lint_retries):
            bad_feedback: dict[str, list[str]] = {}
            for st in batch:
                c = parsed.get(st.stretch_id)
                if c is None:
                    bad_feedback[st.stretch_id] = ["missing from JSON output"]
                    continue
                if st.is_process_bearing:
                    viols = lint_structure_card(c, banned_by_sid[st.stretch_id])
                    if viols:
                        bad_feedback[st.stretch_id] = viols
            if not bad_feedback:
                break
            retry_items = [it for it in items if it["stretch_id"] in bad_feedback]
            retry_prompt = build_stretch_extraction_prompt(
                retry_items, retry_feedback=bad_feedback
            )
            retry_raw = llm_fn(retry_prompt)
            with stats_lock:
                stats["llm_calls"] += 1
                stats["lint_retries"] += 1
            retry_parsed = parse_stretch_extraction_response(retry_raw, set(bad_feedback.keys()))
            parsed.update(retry_parsed)

        # Final deterministic safety net so 0 banned tokens ever survive
        final_cards: dict[str, StretchStructureCard] = {}
        for st in batch:
            c = parsed.get(st.stretch_id)
            if c is None:
                c = _deterministic_fallback_card(store, st, banned_by_sid[st.stretch_id])
            elif st.is_process_bearing and lint_structure_card(c, banned_by_sid[st.stretch_id]):
                c = sanitize_structure_card(c, banned_by_sid[st.stretch_id])
                with stats_lock:
                    stats["sanitized_count"] += 1
            final_cards[st.stretch_id] = c
        return final_cards

    if max_workers > 1 and len(batches) > 1:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            batch_results = list(pool.map(_run_batch, batches))
    else:
        batch_results = [_run_batch(b) for b in batches]

    for res_map in batch_results:
        for sid, card in res_map.items():
            st = st_by_id[sid]
            if len(st.member_sb_ids) >= 2:
                if card.stretch_summary.strip():
                    st.stretch_summary = card.stretch_summary.strip()
                elif not st.stretch_summary.strip():
                    m_txts = [
                        store.block_by_id[m].text
                        for m in st.member_sb_ids
                        if m in store.block_by_id
                    ]
                    st.stretch_summary = f"{m_txts[0]} → {m_txts[-1]}" if len(m_txts) >= 2 else (m_txts[0] if m_txts else "")
            if st.is_process_bearing:
                st.arc_type = card.arc_type
                st.operator_tags = list(card.operator_tags)
                st.slot_expectation = card.slot_expectation
                st.slot_rupture = card.slot_rupture
                st.slot_diagnosis = card.slot_diagnosis
                st.slot_operator = card.slot_operator

    return {
        "processed": len(todo),
        "llm_calls": stats["llm_calls"],
        "lint_retries": stats["lint_retries"],
        "sanitized_count": stats["sanitized_count"],
        "non_routine_count": sum(1 for s in stretches if s.is_eligible_for_linking),
    }


# ==============================================================================
# Phase 2.2: Deep-Sleep Vector-First Pre-Screening & Side-by-Side Pairwise Verification
# ==============================================================================


def _adaptive_disp_scale(sim_mat: np.ndarray, idx: Sequence[int], ref_std: float = 0.14) -> float:
    """Scale raw cosine thresholds proportionally for low-dispersion sparse/n-gram encoders.

    Dense semantic encoders (off-diagonal std >= 0.14) and small test pools (< 10) keep 1.0.
    """
    if len(idx) < 10:
        return 1.0
    sub = sim_mat[np.ix_(idx, idx)]
    iu = np.triu_indices(len(idx), k=1)
    sd = float(np.std(sub[iu]))
    return max(0.25, min(1.0, sd / ref_std)) if sd > 1e-6 else 1.0


def _center_and_normalize(
    vecs: np.ndarray,
    *,
    mean_vec: np.ndarray | None = None,
    shrink_alpha: float = 1.0,
) -> np.ndarray:
    if len(vecs) == 0:
        return vecs.astype(np.float32, copy=False)
    v = vecs.astype(np.float32, copy=False)
    if shrink_alpha > 0.0:
        mu = mean_vec if mean_vec is not None else np.mean(v, axis=0, keepdims=True)
        v = v - float(shrink_alpha) * mu
    norms = np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-8)
    return (v / norms).astype(np.float32)


def _build_stretch_rare_idf_weights(
    store: TrueSpanStore,
    stretches: Sequence[Stretch],
    bm25: SaturatedBM25,
) -> list[dict[str, float]]:
    """Build sparse rare-entity IDF weight vectors per stretch for cross-session bridge overlap."""
    n_docs = max(bm25.n, 1)
    min_idf = 2.0 if n_docs >= 40 else max(0.8, 0.35 * math.log(1.0 + n_docs))
    out: list[dict[str, float]] = []
    for st in stretches:
        src = _stretch_source_text(store, st)
        w: dict[str, float] = {}
        for m in _CODE_PATH_RE.finditer(src):
            tok = m.group(0).strip().lower()
            if len(tok) >= 3:
                w[tok] = max(w.get(tok, 0.0), max(bm25.idf.get(tok, min_idf), min_idf + 1.5))
        for mid in st.member_sb_ids:
            blk = store.block_by_id.get(mid)
            if blk is None:
                continue
            for fc in blk.facets:
                fc_low = fc.strip().lower()
                if len(fc_low) >= 2 and fc.strip() not in _ABSTRACT_ROLE_ALLOWLIST:
                    w[f"facet:{fc_low}"] = max(w.get(f"facet:{fc_low}", 0.0), min_idf + 1.2)
        for tok in set(tokenize_mixed(src)):
            if len(tok) < 2 or tok.isdigit():
                continue
            if tok in _ABSTRACT_ROLE_ALLOWLIST or tok in _GENERIC_SYSTEM_COMPOUNDS:
                continue
            idf_v = bm25.idf.get(tok, 0.0)
            if idf_v >= min_idf:
                w[tok] = max(w.get(tok, 0.0), idf_v)
        out.append(w)
    return out


def _rare_idf_cosine(wa: Mapping[str, float], wb: Mapping[str, float]) -> float:
    if not wa or not wb:
        return 0.0
    if len(wa) > len(wb):
        wa, wb = wb, wa
    dot = sum(val * wb[k] for k, val in wa.items() if k in wb)
    if dot <= 0.0:
        return 0.0
    na = math.sqrt(sum(v * v for v in wa.values()))
    nb = math.sqrt(sum(v * v for v in wb.values()))
    return dot / max(na * nb, 1e-8)


def prescreen_stretch_pairs(
    store: TrueSpanStore,
    stretches: Sequence[Stretch],
    encode_fn: Callable[[list[str]], np.ndarray],
    *,
    existing_links: Sequence[StretchLink] = (),
    rejected_pair_shas: set[str] | None = None,
    corpus_matter_mean: np.ndarray | None = None,
    matter_analogy_max_cos: float = 0.35,
    matter_bridge_max_cos: float = 1.01,
    rupture_min_cos: float = 0.12,
    operator_min_cos: float = 0.12,
    bridge_rupture_min_cos: float = 0.10,
    bridge_operator_min_cos: float = 0.10,
    max_analogy_pairs: int = 32,
    max_bridge_pairs: int = 18,
    max_total_pairs: int = 50,
    max_per_stretch: int = 5,
    min_bridge_gap_hours: float = 48.0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """v4.3.1 Dual-Lane Vector-First Pre-Screening (0 LLM calls, strictly `<= 50` pairs budget).

    Over all closed `is_process_bearing=True` stretches with `arc_type != 'ROUTINE_LINEAR'`:
    - **Lane 1 (`SURFACE2_ANALOGY`, quota `<= 32`, per-stretch degree `<= 5`)**:
      Cross-domain (`centered_matter_cos < 0.35`, no direct causal edge / disconnected DAG).
      `score_iso = max(min(z_R, z_O), 0.35 * z_R + 0.65 * z_O + 0.35 * mech_overlap)`,
      rescuing cross-arc same-operator pairs (e.g. `SILENT_BLINDSPOT` <-> `OVER_STRICT_GUARD`
      sharing `INDEPENDENT_RECEIPT_AUDIT` or `THRESHOLD_CLIPPING`) while still rejecting
      single-slot orthogonal pairs with zero mechanism overlap.
    - **Lane 2 (`CROSS_SESSION_BRIDGE`, quota `<= 18`, per-stretch degree `<= 5`)**:
      Same-domain (`centered_matter_cos >= 0.35`, disjoint `session_id`, no existing `after/updates`
      DAG path). Combines stretch-level rare-entity IDF overlap with chronological head-tail
      continuity `max(cos(O_early, P_late), cos(R_early, R_late), cos(summary_early, summary_late))`.
    - Frontier selection is computed before filtering `existing_links | rejected_pair_shas`,
      guaranteeing strict `<= max_total_pairs` (`50`) budget and `0` re-submitted pairs on
      idempotent re-runs.
    """
    _ = (bridge_rupture_min_cos, bridge_operator_min_cos)
    eligible = [s for s in stretches if s.is_eligible_for_linking]
    n_elig = len(eligible)
    if n_elig < 2:
        return [], {
            "eligible_pool": n_elig,
            "skipped_existing_or_rejected": 0,
            "analogy_candidates": 0,
            "bridge_candidates": 0,
        }

    st_by_id = {s.stretch_id: s for s in stretches}
    skip_shas = set(rejected_pair_shas or ())
    for lk in existing_links:
        sa = st_by_id.get(lk.stretch_a_id)
        sb = st_by_id.get(lk.stretch_b_id)
        if sa is not None and sb is not None:
            skip_shas.add(compute_pair_sha256(sa.stretch_sha256, sb.stretch_sha256))

    # Matter vectors centered over ALL closed stretches (or corpus mean) so domain orthogonality holds
    all_closed = [s for s in stretches if s.is_closed and s.stretch_summary.strip()]
    if corpus_matter_mean is None and len(all_closed) >= 4:
        all_m_vecs = encode_fn([s.stretch_summary for s in all_closed])
        eff_matter_mean = np.mean(all_m_vecs, axis=0, keepdims=True).astype(np.float32)
    else:
        eff_matter_mean = corpus_matter_mean

    v_mat = _center_and_normalize(
        encode_fn([s.stretch_summary for s in eligible]),
        mean_vec=eff_matter_mean,
        shrink_alpha=1.0 if eff_matter_mean is not None else 0.0,
    )

    # Shrinkage-stabilized slot centering over REAL (non-fallback, non-degenerate) cards so
    # boilerplate or placeholder-saturated cards cannot hijack the centroid or flood Lane 1/2.
    is_fallback = [is_deterministic_fallback_card(s) for s in eligible]
    is_degenerate = [is_fallback[i] or has_degenerate_structure_card(s) for i, s in enumerate(eligible)]
    real_idx = [i for i, deg in enumerate(is_degenerate) if not deg]
    n_slot_base = len(real_idx) if len(real_idx) >= 2 else n_elig
    slot_alpha = min(1.0, max(0.0, (n_slot_base - 10) / 20.0))
    raw_exp = encode_fn([s.slot_expectation for s in eligible])
    raw_rup = encode_fn([s.slot_rupture for s in eligible])
    raw_dia = encode_fn([s.slot_diagnosis for s in eligible])
    raw_op = encode_fn([s.slot_operator for s in eligible])

    if len(real_idx) >= 4:
        v_exp = _center_and_normalize(
            raw_exp,
            mean_vec=np.mean(raw_exp[real_idx], axis=0, keepdims=True).astype(np.float32),
            shrink_alpha=slot_alpha,
        )
        v_rup = _center_and_normalize(
            raw_rup,
            mean_vec=np.mean(raw_rup[real_idx], axis=0, keepdims=True).astype(np.float32),
            shrink_alpha=slot_alpha,
        )
        v_dia = _center_and_normalize(
            raw_dia,
            mean_vec=np.mean(raw_dia[real_idx], axis=0, keepdims=True).astype(np.float32),
            shrink_alpha=slot_alpha,
        )
        v_op = _center_and_normalize(
            raw_op,
            mean_vec=np.mean(raw_op[real_idx], axis=0, keepdims=True).astype(np.float32),
            shrink_alpha=slot_alpha,
        )
        shared_op_exp_mean = np.mean(
            np.vstack([raw_op[real_idx], raw_exp[real_idx]]), axis=0, keepdims=True
        ).astype(np.float32)
    else:
        v_exp = _center_and_normalize(raw_exp, shrink_alpha=slot_alpha)
        v_rup = _center_and_normalize(raw_rup, shrink_alpha=slot_alpha)
        v_dia = _center_and_normalize(raw_dia, shrink_alpha=slot_alpha)
        v_op = _center_and_normalize(raw_op, shrink_alpha=slot_alpha)
        shared_op_exp_mean = np.mean(
            np.vstack([raw_op, raw_exp]), axis=0, keepdims=True
        ).astype(np.float32)

    v_op_sh = _center_and_normalize(raw_op, mean_vec=shared_op_exp_mean, shrink_alpha=slot_alpha)
    v_exp_sh = _center_and_normalize(raw_exp, mean_vec=shared_op_exp_mean, shrink_alpha=slot_alpha)

    m_sim = (v_mat @ v_mat.T).astype(np.float32)
    exp_sim = (v_exp @ v_exp.T).astype(np.float32)
    rup_sim = (v_rup @ v_rup.T).astype(np.float32)
    dia_sim = (v_dia @ v_dia.T).astype(np.float32)
    op_sim = (v_op @ v_op.T).astype(np.float32)
    op_to_exp_sim = (v_op_sh @ v_exp_sh.T).astype(np.float32)

    # Respect caller negative overrides (e.g. unit tests forcing submission), else smooth floor
    # calibrated to encoder dispersion so sparse n-gram encoders do not suffer 0-recall blackout
    # on clean non-template semantic cards while dense neural encoders keep exact 1.0 thresholds.
    scale_r = _adaptive_disp_scale(rup_sim, real_idx) if slot_alpha >= 0.5 else 1.0
    scale_o = _adaptive_disp_scale(op_sim, real_idx) if slot_alpha >= 0.5 else 1.0
    scale_m = _adaptive_disp_scale(m_sim, real_idx) if slot_alpha >= 0.5 else 1.0
    scale_iso = min(scale_r, scale_o)
    eff_matter_max = matter_analogy_max_cos * scale_m
    eff_bridge_cont_min = 0.25 * scale_m
    eff_bridge_mc_min = 0.45 * scale_m
    if rupture_min_cos < 0.0 or operator_min_cos < 0.0:
        eff_an_rup = rupture_min_cos
        eff_an_op = operator_min_cos
        eff_iso_floor = min(rupture_min_cos, operator_min_cos)
    else:
        eff_an_rup = (1.0 - slot_alpha) * 0.45 + slot_alpha * (rupture_min_cos * scale_r)
        eff_an_op = (1.0 - slot_alpha) * 0.45 + slot_alpha * (operator_min_cos * scale_o)
        eff_iso_floor = (1.0 - slot_alpha) * 0.55 + slot_alpha * (0.22 * scale_iso)

    # Bounded 2-hop local causal neighborhood over `after + updates` (prevents O(N) global
    # giant-component percolation across multi-month stores while still blocking 1- and 2-hop chains).
    undir_adj: dict[str, set[str]] = defaultdict(set)
    for _b in store.blocks:
        if _b.lifecycle != "active":
            continue
        for _nb in _b.after + _b.updates:
            if _nb in store.block_by_id and store.block_by_id[_nb].lifecycle == "active":
                undir_adj[_b.global_id].add(_nb)
                undir_adj[_nb].add(_b.global_id)
    stretch_members = [
        {mid for mid in (*s.member_sb_ids, *s.revises_sb_ids) if mid in store.block_by_id}
        for s in eligible
    ]
    stretch_nb1 = [
        set(mset) | {nb for mid in mset for nb in undir_adj.get(mid, ())}
        for mset in stretch_members
    ]
    stretch_sess = [set(s.session_ids) for s in eligible]
    stretch_ws_prefixes = [
        {
            sid.rsplit(":", 1)[0]
            for sid in s.session_ids
            if sid.count(":") >= 2 and sid.rsplit(":", 1)[0].strip()
        }
        for s in eligible
    ]
    stretch_tags = [set(s.operator_tags) for s in eligible]
    stretch_time_key = [
        (
            _parse_iso_epoch(s.occurred_start),
            _parse_iso_epoch(s.occurred_end),
            _parse_iso_epoch(s.known_at),
            s.stretch_id,
        )
        for s in eligible
    ]

    def _intervals_overlap_and_gap(
        a_start: float, a_end: float, b_start: float, b_end: float
    ) -> tuple[bool, float]:
        """Detect forked/nested overlapping time windows and compute temporal gap in seconds."""
        if a_start <= 0.0 or b_start <= 0.0:
            return False, float("inf")
        ae = a_end if a_end > 0.0 else a_start
        be = b_end if b_end > 0.0 else b_start
        a0, a1 = (a_start, ae) if a_start <= ae else (ae, a_start)
        b0, b1 = (b_start, be) if b_start <= be else (be, b_start)
        dur_a = max(0.0, a1 - a0)
        dur_b = max(0.0, b1 - b0)
        gap = max(0.0, max(a0, b0) - min(a1, b1))
        if dur_a < 1.0 and dur_b < 1.0:
            return abs(a0 - b0) <= 5.0, gap
        if dur_a < 1.0:
            return (b0 - 5.0 <= a0 <= b1 + 5.0), gap
        if dur_b < 1.0:
            return (a0 - 5.0 <= b0 <= a1 + 5.0), gap
        inter = max(0.0, min(a1, b1) - max(a0, b0))
        if inter <= 0.0:
            return False, gap
        containment = inter / min(dur_a, dur_b)
        return (containment >= 0.50 or abs(a0 - b0) <= 60.0), gap

    bm25_st = build_stretch_bm25(store, stretches)
    rare_idf_vecs = _build_stretch_rare_idf_weights(store, eligible, bm25_st)

    analogy_raw: list[dict[str, Any]] = []
    bridge_raw: list[dict[str, Any]] = []
    filtered_same_session = 0
    filtered_time_overlap = 0
    filtered_analogy_same_domain = 0

    for i in range(n_elig):
        si = eligible[i]
        ti = stretch_time_key[i]
        for j in range(i + 1, n_elig):
            sj = eligible[j]
            dag_disconnected = stretch_nb1[i].isdisjoint(stretch_nb1[j])
            if not dag_disconnected:
                continue

            disjoint_sess = stretch_sess[i].isdisjoint(stretch_sess[j])
            if not disjoint_sess:
                filtered_same_session += 1
                continue

            tj = stretch_time_key[j]
            is_time_overlap, time_gap_sec = _intervals_overlap_and_gap(ti[0], ti[1], tj[0], tj[1])
            if is_time_overlap:
                filtered_time_overlap += 1
                continue

            p_sha = compute_pair_sha256(si.stretch_sha256, sj.stretch_sha256)
            mc = float(m_sim[i, j])
            rc = float(rup_sim[i, j])
            oc = float(op_sim[i, j])
            ec = float(exp_sim[i, j])
            dc = float(dia_sim[i, j])
            tag_ov = len(stretch_tags[i] & stretch_tags[j])
            mech_overlap = 1.0 if tag_ov > 0 else 0.0
            idf_ov = _rare_idf_cosine(rare_idf_vecs[i], rare_idf_vecs[j])
            same_ws = bool(
                stretch_ws_prefixes[i]
                and stretch_ws_prefixes[j]
                and not stretch_ws_prefixes[i].isdisjoint(stretch_ws_prefixes[j])
            )

            is_same_domain = (mc >= eff_matter_max) or (scale_m < 0.7 and idf_ov >= 0.10)
            if not is_same_domain and not is_degenerate[i] and not is_degenerate[j]:
                # Suppress same-project/same-day incident echoes in SURFACE2_ANALOGY so genuinely
                # cross-domain structural isomorphisms win the top frontier slots.
                if time_gap_sec < 7200.0 and (same_ws or idf_ov >= 0.08):
                    filtered_analogy_same_domain += 1
                    continue
                if n_elig >= 8 and idf_ov >= 0.28:
                    filtered_analogy_same_domain += 1
                    continue

                eff_mech_bonus = (0.06 * scale_iso) if slot_alpha >= 0.5 else 0.35
                score_iso = max(
                    min(rc, oc),
                    0.45 * rc + 0.55 * oc + eff_mech_bonus * mech_overlap,
                )
                # On centered multi-session stores (slot_alpha >= 0.5), require BOTH rupture & operator
                # to clear floor and cap tag tie-breaker so cross-rule dual-slot analogies compete fairly.
                slot_ok = (
                    (rc >= eff_an_rup and oc >= eff_an_op)
                    if slot_alpha >= 0.5
                    else ((oc >= eff_an_op) if mech_overlap > 0.0 else (rc >= eff_an_rup and oc >= eff_an_op))
                )
                if slot_ok and score_iso >= eff_iso_floor:
                    domain_factor = 1.0
                    if n_elig >= 8 and idf_ov > 0.08:
                        domain_factor *= max(0.55, 1.0 - 1.5 * (idf_ov - 0.08))
                    if same_ws and time_gap_sec < 86400.0:
                        domain_factor *= 0.85
                    analogy_raw.append(
                        {
                            "pair_sha256": p_sha,
                            "link_kind": "SURFACE2_ANALOGY",
                            "stretch_a": si,
                            "stretch_b": sj,
                            "matter_cos": round(mc, 4),
                            "rupture_cos": round(rc, 4),
                            "operator_cos": round(oc, 4),
                            "expectation_cos": round(ec, 4),
                            "diagnosis_cos": round(dc, 4),
                            "idf_overlap": round(idf_ov, 4),
                            "tag_overlap": tag_ov,
                            "score": round(domain_factor * (score_iso + 0.02 * scale_iso * max(0, tag_ov - 1)), 4),
                        }
                    )
            elif (
                is_same_domain
                and mc <= matter_bridge_max_cos
                and not is_fallback[i]
                and not is_fallback[j]
            ):
                if (
                    n_elig >= 8
                    and min_bridge_gap_hours > 0.0
                    and time_gap_sec < min_bridge_gap_hours * 3600.0
                ):
                    continue
                if ti <= tj:
                    early_idx, late_idx = i, j
                else:
                    early_idx, late_idx = j, i
                cont_sim = max(
                    float(op_to_exp_sim[early_idx, late_idx]),
                    float(rup_sim[early_idx, late_idx]),
                    float(m_sim[early_idx, late_idx]),
                )
                if cont_sim >= eff_bridge_cont_min and (idf_ov >= 0.05 or mc >= eff_bridge_mc_min):
                    # Skip near-verbatim duplicate recaps (e.g. adjacent wake-* status clones)
                    # and gently discount high-overlap recaps so genuine multi-day evolutions win.
                    if mc >= 0.94:
                        continue
                    dup_discount = 0.55 if mc > 0.88 else 1.0
                    time_bonus = 1.05 if time_gap_sec >= 3600.0 else 1.0
                    score_bridge = dup_discount * time_bonus * (0.45 * idf_ov + 0.55 * cont_sim)
                    bridge_raw.append(
                        {
                            "pair_sha256": p_sha,
                            "link_kind": "CROSS_SESSION_BRIDGE",
                            "stretch_a": eligible[early_idx],
                            "stretch_b": eligible[late_idx],
                            "matter_cos": round(mc, 4),
                            "rupture_cos": round(rc, 4),
                            "operator_cos": round(oc, 4),
                            "expectation_cos": round(ec, 4),
                            "diagnosis_cos": round(dc, 4),
                            "head_tail_sim": round(cont_sim, 4),
                            "idf_overlap": round(idf_ov, 4),
                            "tag_overlap": tag_ov,
                            "score": round(score_bridge, 4),
                        }
                    )

    analogy_raw.sort(
        key=lambda x: (-x["score"], -x["tag_overlap"], x["stretch_a"].stretch_id, x["stretch_b"].stretch_id)
    )
    bridge_raw.sort(
        key=lambda x: (-x["score"], -x["idf_overlap"], x["stretch_a"].stretch_id, x["stretch_b"].stretch_id)
    )

    def _select_frontier(
        items: list[dict[str, Any]], cap: int, deg_cap: int
    ) -> tuple[list[dict[str, Any]], int, int]:
        selected: list[dict[str, Any]] = []
        deg: dict[str, int] = defaultdict(int)
        skipped = 0
        unscreened_beyond_cap = 0
        for it in items:
            if it["pair_sha256"] in skip_shas:
                skipped += 1
                continue
            aid = it["stretch_a"].stretch_id
            bid = it["stretch_b"].stretch_id
            if len(selected) >= cap:
                unscreened_beyond_cap += 1
                continue
            if deg[aid] >= deg_cap or deg[bid] >= deg_cap:
                continue
            selected.append(it)
            deg[aid] += 1
            deg[bid] += 1
        return selected, skipped, unscreened_beyond_cap

    sel_analogy, skip_a, rem_a = _select_frontier(analogy_raw, max_analogy_pairs, max_per_stretch)
    sel_bridge, skip_b, rem_b = _select_frontier(bridge_raw, max_bridge_pairs, max_per_stretch)
    skipped_checked = skip_a + skip_b

    combined = sel_analogy + sel_bridge
    if len(combined) > max_total_pairs:
        a_take = min(len(sel_analogy), max_analogy_pairs, max_total_pairs)
        b_take = max(0, max_total_pairs - a_take)
        combined = sel_analogy[:a_take] + sel_bridge[:b_take]

    for idx, item in enumerate(combined, start=1):
        item["pair_id"] = f"P{idx}"

    return combined, {
        "eligible_pool": n_elig,
        "fallback_excluded_from_analogy": sum(1 for fb in is_fallback if fb),
        "filtered_same_session": filtered_same_session,
        "filtered_time_overlap": filtered_time_overlap,
        "filtered_analogy_same_domain": filtered_analogy_same_domain,
        "skipped_existing_or_rejected": skipped_checked,
        "analogy_raw_count": len(analogy_raw),
        "bridge_raw_count": len(bridge_raw),
        "remaining_analogy_unscreened": rem_a,
        "remaining_bridge_unscreened": rem_b,
        "analogy_candidates": sum(1 for c in combined if c["link_kind"] == "SURFACE2_ANALOGY"),
        "bridge_candidates": sum(1 for c in combined if c["link_kind"] == "CROSS_SESSION_BRIDGE"),
    }


def build_pairwise_verification_prompt(batch_pairs: Sequence[dict[str, Any]]) -> str:
    """Build side-by-side pairwise verification prompt (5-10 pairs/batch, pre-scrubbed via `scrub_egress_text`)."""
    lines = [
        "你是深睡眠期认知结构成对核验器。下面列出若干候选段对（每对并排给出 Stretch_A 与 Stretch_B 的摘要与四槽位关系骨架），请逐对严格裁决是否成立：",
        "",
        "## 裁决标准（宁缺毋滥）",
        "1. 当 `candidate_kind = SURFACE2_ANALOGY`（跨域结构同构）：",
        "   - 仅当 A 与 B 属于**不同具体事项/领域**，且两者在“预期与表层探针如何掩盖真相（Expectation + Rupture）”以及“如何核验并落地结构修补（Diagnosis + Operator）”上存在**清晰、非平庸的因果关系同构**时，判 `ACCEPT`（confidence >= 0.72）。",
        "   - 若只是泛泛的“都修了 bug / 都调了参数 / 都做了排查优化”而缺乏可逐槽对齐的深层失真与修补机制同构，或某侧槽位疑为脑补未落地口号而与摘要事实不符，必须判 `REJECT`。",
        "2. 当 `candidate_kind = CROSS_SESSION_BRIDGE`（同域跨场断链桥接）：",
        "   - 仅当 A 与 B 跨越不同会话且存在明确的多日延迟根因合龙、同类缺陷复发回溯或跨阶段架构演化因果链（而非隔日顺延推进常规工单）时，判 `ACCEPT`（confidence >= 0.72）。",
        "   - 若只是同属一个技术栈、常规隔日续做或并非同一具体根因链的延续，必须判 `REJECT`。",
        "",
        '仅输出严格 JSON 数组：`[{"pair_id":"P1","verdict":"ACCEPT"|"REJECT","confidence":0.88,"slot_alignment":{"expectation":"...","rupture":"...","diagnosis":"...","operator":"..."},"rationale":"1句简明依据"}]`',
        "",
        "## 候选段对",
    ]
    for cand in batch_pairs:
        sa: Stretch = cand["stretch_a"]
        sb: Stretch = cand["stretch_b"]
        sum_a = scrub_egress_text(
            sa.stretch_summary, trust_zone="cloud", redact_credentials=True, redact_pii=False
        )
        sum_b = scrub_egress_text(
            sb.stretch_summary, trust_zone="cloud", redact_credentials=True, redact_pii=False
        )
        lines.extend(
            [
                f"### {cand['pair_id']} | candidate_kind={cand['link_kind']} | matter_cos={cand['matter_cos']} | rup_cos={cand['rupture_cos']} | op_cos={cand['operator_cos']}",
                f"[Stretch_A {sa.stretch_id} | {sa.occurred_start}..{sa.occurred_end} | arc={sa.arc_type} | tags={sa.operator_tags}]",
                f"  摘要: {sum_a}",
                f"  Expectation: {sa.slot_expectation}",
                f"  Rupture:     {sa.slot_rupture}",
                f"  Diagnosis:   {sa.slot_diagnosis}",
                f"  Operator:    {sa.slot_operator}",
                f"[Stretch_B {sb.stretch_id} | {sb.occurred_start}..{sb.occurred_end} | arc={sb.arc_type} | tags={sb.operator_tags}]",
                f"  摘要: {sum_b}",
                f"  Expectation: {sb.slot_expectation}",
                f"  Rupture:     {sb.slot_rupture}",
                f"  Diagnosis:   {sb.slot_diagnosis}",
                f"  Operator:    {sb.slot_operator}",
            ]
        )
    return "\n".join(lines)


def parse_pairwise_verification_response(
    raw_output: str,
    valid_pair_ids: set[str],
) -> dict[str, dict[str, Any]]:
    items = _extract_json_array(raw_output)
    out: dict[str, dict[str, Any]] = {}
    for row in items:
        pid = str(row.get("pair_id") or "").strip()
        if pid not in valid_pair_ids:
            continue
        verdict = str(row.get("verdict") or "REJECT").strip().upper()
        if verdict not in ("ACCEPT", "REJECT"):
            verdict = "REJECT"
        try:
            conf = float(row.get("confidence", 0.0))
        except (TypeError, ValueError):
            conf = 0.0
        conf = max(0.0, min(1.0, conf))
        align = row.get("slot_alignment")
        if not isinstance(align, dict):
            align = {}
        out[pid] = {
            "verdict": verdict,
            "confidence": conf,
            "slot_alignment": align,
            "rationale": str(row.get("rationale") or "").strip(),
        }
    return out


def consolidate_sleep_stretches(
    store: TrueSpanStore,
    stretches: Sequence[Stretch],
    encode_fn: Callable[[list[str]], np.ndarray],
    *,
    llm_fn: Callable[[str], str] | None = None,
    stretch_repo: SQLiteStretchStore | None = None,
    existing_links: Sequence[StretchLink] | None = None,
    rejected_pair_shas: set[str] | None = None,
    corpus_matter_mean: np.ndarray | None = None,
    batch_size: int = 8,
    max_workers: int = 1,
    min_accept_conf: float = 0.72,
    max_analogy_pairs: int = 32,
    max_bridge_pairs: int = 18,
    max_total_pairs: int = 50,
    max_per_stretch: int = 5,
    rupture_min_cos: float = 0.12,
    operator_min_cos: float = 0.12,
    bridge_rupture_min_cos: float = 0.10,
    bridge_operator_min_cos: float = 0.10,
    allow_deterministic_offline: bool = False,
) -> dict[str, Any]:
    """Deep-Sleep `Vector-first, LLM-last` Stretch consolidation pipeline.

    1. Loads existing `stretch_links` & permanent `rejected_stretch_pairs` (from `stretch_repo` if supplied).
    2. Runs millisecond dual-lane pre-screening (`<= 50` candidate pairs total: `<= 32` analogy + `<= 18` bridge).
    3. Verifies candidates in side-by-side batches (5-10 pairs/call, pre-scrubbed).
    4. Writes accepted pairs to `stretch_links` with `derived_known_at = max(A.known_at, B.known_at)`,
       and rejected pairs permanently to `rejected_stretch_pairs`.
    """
    cur_links = list(existing_links) if existing_links is not None else (
        stretch_repo.load_stretch_links() if stretch_repo is not None else []
    )
    cur_rejected = set(rejected_pair_shas) if rejected_pair_shas is not None else (
        stretch_repo.load_rejected_pair_shas() if stretch_repo is not None else set()
    )

    candidates, pre_stats = prescreen_stretch_pairs(
        store,
        stretches,
        encode_fn,
        existing_links=cur_links,
        rejected_pair_shas=cur_rejected,
        corpus_matter_mean=corpus_matter_mean,
        rupture_min_cos=rupture_min_cos,
        operator_min_cos=operator_min_cos,
        bridge_rupture_min_cos=bridge_rupture_min_cos,
        bridge_operator_min_cos=bridge_operator_min_cos,
        max_analogy_pairs=max_analogy_pairs,
        max_bridge_pairs=max_bridge_pairs,
        max_total_pairs=max_total_pairs,
        max_per_stretch=max_per_stretch,
    )

    new_links: list[StretchLink] = []
    new_rejected: list[RejectedStretchPair] = []
    now = _utc_now_iso()
    llm_calls = 0
    skipped_no_llm = 0
    omitted_pairs = 0

    if candidates:
        if llm_fn is None:
            if allow_deterministic_offline:
                # Deterministic offline verifier for unit tests: accept pairs passing strict joint threshold
                for cand in candidates:
                    sa: Stretch = cand["stretch_a"]
                    sb: Stretch = cand["stretch_b"]
                    ok = (
                        cand["link_kind"] == "SURFACE2_ANALOGY"
                        and cand["rupture_cos"] >= 0.27
                        and cand["operator_cos"] >= 0.27
                        and cand.get("score", 0.0) >= 0.31
                    ) or (
                        cand["link_kind"] == "CROSS_SESSION_BRIDGE"
                        and cand.get("score", 0.0) >= 0.38
                        and (cand.get("idf_overlap", 0.0) >= 0.16 or cand.get("matter_cos", 0.0) >= 0.58)
                    )
                    if ok:
                        dk = _max_iso([sa.known_at, sb.known_at])
                        raw_conf = (
                            0.5 * (cand["rupture_cos"] + cand["operator_cos"])
                            if cand["link_kind"] == "SURFACE2_ANALOGY"
                            else float(cand.get("score", 0.0))
                        )
                        new_links.append(
                            StretchLink(
                                link_id=f"SL_{cand['pair_sha256'][:12]}",
                                stretch_a_id=sa.stretch_id,
                                stretch_b_id=sb.stretch_id,
                                link_kind=cand["link_kind"],
                                confidence=round(min(0.99, max(0.0, raw_conf)), 4),
                                slot_alignment={
                                    "rupture_cos": cand["rupture_cos"],
                                    "operator_cos": cand["operator_cos"],
                                },
                                rationale="deterministic_offline_dual_slot_match",
                                derived_known_at=dk,
                            )
                        )
                    else:
                        new_rejected.append(
                            RejectedStretchPair(
                                pair_sha256=cand["pair_sha256"],
                                stretch_a_sha256=sa.stretch_sha256,
                                stretch_b_sha256=sb.stretch_sha256,
                                reject_reason="deterministic_offline_below_accept_floor",
                                checked_at=now,
                            )
                        )
            else:
                skipped_no_llm = len(candidates)
        else:
            batches = [
                candidates[i : i + batch_size] for i in range(0, len(candidates), batch_size)
            ]

            def _verify_batch(b_cands: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
                prompt = build_pairwise_verification_prompt(b_cands)
                raw = llm_fn(prompt)
                return parse_pairwise_verification_response(
                    raw, {c["pair_id"] for c in b_cands}
                )

            if max_workers > 1 and len(batches) > 1:
                with ThreadPoolExecutor(max_workers=max_workers) as pool:
                    verdict_maps = list(pool.map(_verify_batch, batches))
            else:
                verdict_maps = [_verify_batch(b) for b in batches]
            llm_calls = len(batches)

            all_verdicts: dict[str, dict[str, Any]] = {}
            for vm in verdict_maps:
                all_verdicts.update(vm)

            for cand in candidates:
                sa = cand["stretch_a"]
                sb = cand["stretch_b"]
                v = all_verdicts.get(cand["pair_id"])
                if v is None:
                    # HTTP 200 truncation or omitted pair_id: skip without poisoning rejected_stretch_pairs
                    omitted_pairs += 1
                    continue
                if v["verdict"] == "ACCEPT" and v["confidence"] >= min_accept_conf:
                    dk = _max_iso([sa.known_at, sb.known_at])
                    new_links.append(
                        StretchLink(
                            link_id=f"SL_{cand['pair_sha256'][:12]}",
                            stretch_a_id=sa.stretch_id,
                            stretch_b_id=sb.stretch_id,
                            link_kind=cand["link_kind"],
                            confidence=round(float(v["confidence"]), 4),
                            slot_alignment=dict(v.get("slot_alignment") or {}),
                            rationale=str(v.get("rationale") or ""),
                            derived_known_at=dk,
                        )
                    )
                else:
                    reason = (
                        v["rationale"]
                        if v.get("rationale")
                        else f"low_confidence:{v['confidence']}"
                    )
                    new_rejected.append(
                        RejectedStretchPair(
                            pair_sha256=cand["pair_sha256"],
                            stretch_a_sha256=sa.stretch_sha256,
                            stretch_b_sha256=sb.stretch_sha256,
                            reject_reason=reason,
                            checked_at=now,
                        )
                    )

    if stretch_repo is not None:
        if new_links:
            stretch_repo.upsert_stretch_links(new_links)
        if new_rejected:
            stretch_repo.record_rejected_pairs(new_rejected)

    all_links = cur_links + new_links
    return {
        "new_links": new_links,
        "all_links": all_links,
        "new_rejected": new_rejected,
        "sent_to_llm_pairs": 0 if skipped_no_llm else len(candidates),
        "skipped_no_llm": skipped_no_llm,
        "omitted_pairs": omitted_pairs,
        "llm_calls": llm_calls,
        "pre_screen_stats": pre_stats,
    }


# ==============================================================================
# Phase 3: Zero-LLM Query-Time Stretch & Structured-Link Index
# ==============================================================================


class StretchQueryIndex:
    """Zero-LLM query-time index over `Stretch` projections and verified `StretchLink` edges.

    Provides:
    - O(1) `sb_id -> Stretch` lookup (including folded `revises_sb_ids`).
    - Strict `as_of` bitemporal visibility checks (`stretch.known_at <= as_of`, `link.derived_known_at <= as_of`).
    - Precomputed centered 4-slot vectors + `SaturatedBM25` for zero-LLM sparse cold-start /
      cross-experience query matching (`score_query_slots`).
    - 1-hop `CROSS_SESSION_BRIDGE` & `SURFACE2_ANALOGY` adjacency traversal.
    """

    def __init__(
        self,
        store: TrueSpanStore,
        stretches: Sequence[Stretch],
        links: Sequence[StretchLink],
        encode_fn: Callable[[list[str]], np.ndarray],
    ) -> None:
        self.store = store
        self.stretches: list[Stretch] = list(stretches)
        self.links: list[StretchLink] = list(links)
        self.encode_fn = encode_fn

        self.stretch_by_id: dict[str, Stretch] = {s.stretch_id: s for s in self.stretches}
        self.stretch_idx_by_id: dict[str, int] = {
            s.stretch_id: i for i, s in enumerate(self.stretches)
        }
        self.stretch_known_ep: np.ndarray = np.array(
            [_parse_iso_epoch(s.known_at) for s in self.stretches], dtype=np.float64
        )
        self.link_known_ep: list[float] = [_parse_iso_epoch(lk.derived_known_at) for lk in self.links]

        self.id_to_bi: dict[str, int] = {b.global_id: idx for idx, b in enumerate(store.blocks)}
        self.sb_id_to_stretch_id: dict[str, str] = {}
        self.bi_to_stretch_id: dict[int, str] = {}
        self.stretch_member_bis: dict[str, list[int]] = {}
        for s in self.stretches:
            m_bis = [self.id_to_bi[mid] for mid in s.member_sb_ids if mid in self.id_to_bi]
            self.stretch_member_bis[s.stretch_id] = m_bis
            for mid in s.member_sb_ids:
                self.sb_id_to_stretch_id[mid] = s.stretch_id
                if mid in self.id_to_bi:
                    self.bi_to_stretch_id[self.id_to_bi[mid]] = s.stretch_id
            for rid in s.revises_sb_ids:
                self.sb_id_to_stretch_id.setdefault(rid, s.stretch_id)
                if rid in self.id_to_bi:
                    self.bi_to_stretch_id.setdefault(self.id_to_bi[rid], s.stretch_id)

        # Build link adjacency by kind
        self.bridge_adj: dict[str, list[tuple[str, int]]] = defaultdict(list)
        self.analogy_adj: dict[str, list[tuple[str, int]]] = defaultdict(list)
        for li, lk in enumerate(self.links):
            if lk.stretch_a_id not in self.stretch_by_id or lk.stretch_b_id not in self.stretch_by_id:
                continue
            if lk.link_kind == "CROSS_SESSION_BRIDGE":
                self.bridge_adj[lk.stretch_a_id].append((lk.stretch_b_id, li))
                self.bridge_adj[lk.stretch_b_id].append((lk.stretch_a_id, li))
            elif lk.link_kind == "SURFACE2_ANALOGY":
                self.analogy_adj[lk.stretch_a_id].append((lk.stretch_b_id, li))
                self.analogy_adj[lk.stretch_b_id].append((lk.stretch_a_id, li))

        # Precompute 4-slot centered vectors + BM25 over non-routine closed stretches
        self.slot_eligible_sidxs: list[int] = [
            i for i, s in enumerate(self.stretches) if s.is_eligible_for_linking
        ]
        n_el = len(self.slot_eligible_sidxs)
        self._slot_alpha = min(1.0, max(0.0, (n_el - 10) / 20.0))
        if n_el > 0:
            rup_txts = [self.stretches[i].slot_rupture for i in self.slot_eligible_sidxs]
            op_txts = [self.stretches[i].slot_operator for i in self.slot_eligible_sidxs]
            comb_txts = [self.stretches[i].combined_slots_text() for i in self.slot_eligible_sidxs]

            raw_rup = encode_fn(rup_txts).astype(np.float32, copy=False)
            raw_op = encode_fn(op_txts).astype(np.float32, copy=False)
            raw_comb = encode_fn(comb_txts).astype(np.float32, copy=False)

            self._rup_mean = np.mean(raw_rup, axis=0, keepdims=True).astype(np.float32)
            self._op_mean = np.mean(raw_op, axis=0, keepdims=True).astype(np.float32)
            self._comb_mean = np.mean(raw_comb, axis=0, keepdims=True).astype(np.float32)

            self.v_rup_iso = _center_and_normalize(
                raw_rup, mean_vec=self._rup_mean, shrink_alpha=self._slot_alpha
            )
            self.v_op_iso = _center_and_normalize(
                raw_op, mean_vec=self._op_mean, shrink_alpha=self._slot_alpha
            )
            self.v_comb_iso = _center_and_normalize(
                raw_comb, mean_vec=self._comb_mean, shrink_alpha=self._slot_alpha
            )
            self.bm_slots = SaturatedBM25(comb_txts, k_sat=6.0, max_df_ratio=0.35)
        else:
            self._rup_mean = np.zeros((1, 1), dtype=np.float32)
            self._op_mean = np.zeros((1, 1), dtype=np.float32)
            self._comb_mean = np.zeros((1, 1), dtype=np.float32)
            self.v_rup_iso = np.zeros((0, 1), dtype=np.float32)
            self.v_op_iso = np.zeros((0, 1), dtype=np.float32)
            self.v_comb_iso = np.zeros((0, 1), dtype=np.float32)
            self.bm_slots = SaturatedBM25([])

    def is_stretch_summary_visible(
        self,
        stretch_id: str,
        *,
        as_of_ep: float | None = None,
        sb_full_vis: np.ndarray | None = None,
    ) -> bool:
        """True iff Stretch is closed, strictly known at `as_of`, and has zero `forgets`-sealed members."""
        st = self.stretch_by_id.get(stretch_id)
        if st is None or not st.is_closed:
            return False
        sidx = self.stretch_idx_by_id[stretch_id]
        if as_of_ep is not None and self.stretch_known_ep[sidx] > as_of_ep + 1e-6:
            return False
        m_bis = self.stretch_member_bis.get(stretch_id, ())
        if not m_bis:
            return False
        for bi in m_bis:
            blk = self.store.blocks[bi]
            if blk.lifecycle != "active" or blk.forgets:
                return False
            if sb_full_vis is not None and float(sb_full_vis[bi]) <= 0.0:
                return False
        return True

    def is_link_visible(
        self,
        link_idx: int,
        *,
        as_of_ep: float | None = None,
        sb_full_vis: np.ndarray | None = None,
    ) -> bool:
        lk = self.links[link_idx]
        if as_of_ep is not None and self.link_known_ep[link_idx] > as_of_ep + 1e-6:
            return False
        return self.is_stretch_summary_visible(
            lk.stretch_a_id, as_of_ep=as_of_ep, sb_full_vis=sb_full_vis
        ) and self.is_stretch_summary_visible(
            lk.stretch_b_id, as_of_ep=as_of_ep, sb_full_vis=sb_full_vis
        )

    def score_query_slots(
        self,
        core_q: str,
        q_raw: np.ndarray,
        *,
        as_of_ep: float | None = None,
        sb_full_vis: np.ndarray | None = None,
    ) -> list[tuple[str, float, float, float]]:
        """Score a query against visible non-routine Stretches' 4-slot relational skeletons (0 LLM calls).

        Returns sorted list of `(stretch_id, z_fused, z_rupture, z_operator)`.
        """
        n_el = len(self.slot_eligible_sidxs)
        if n_el == 0:
            return []

        valid_mask = np.array(
            [
                1.0
                if self.is_stretch_summary_visible(
                    self.stretches[sidx].stretch_id, as_of_ep=as_of_ep, sb_full_vis=sb_full_vis
                )
                else 0.0
                for sidx in self.slot_eligible_sidxs
            ],
            dtype=np.float32,
        )
        if float(np.sum(valid_mask)) <= 0:
            return []

        def _proj(q: np.ndarray, mu: np.ndarray) -> np.ndarray:
            if q.shape[0] == mu.shape[1] and self._slot_alpha > 0.0:
                qc = q - self._slot_alpha * mu[0]
                return (qc / (float(np.linalg.norm(qc)) + 1e-12)).astype(np.float32)
            nrm = float(np.linalg.norm(q))
            return (q / (nrm + 1e-12)).astype(np.float32)

        q_rup = _proj(q_raw, self._rup_mean)
        q_op = _proj(q_raw, self._op_mean)
        q_comb = _proj(q_raw, self._comb_mean)

        c_rup = (self.v_rup_iso @ q_rup).astype(np.float32)
        c_op = (self.v_op_iso @ q_op).astype(np.float32)
        c_comb = (self.v_comb_iso @ q_comb).astype(np.float32)
        b_comb = self.bm_slots.raw_score(core_q)

        # Robust Z-score over slot pool (when pool >= 8), else raw cosine scaling
        if float(np.sum(valid_mask)) >= 8:
            z_comb = compute_whitened_null_z(c_comb, b_comb, valid_mask, w_c=0.75, w_b=0.25, b_floor=3.0)
            z_rup = compute_whitened_null_z(c_rup, np.zeros_like(c_rup), valid_mask, w_c=1.0, w_b=0.0)
            z_op = compute_whitened_null_z(c_op, np.zeros_like(c_op), valid_mask, w_c=1.0, w_b=0.0)
            z_fused = (0.50 * z_comb + 0.25 * z_rup + 0.25 * z_op).astype(np.float32)
        else:
            z_rup = (c_rup * 6.0).astype(np.float32)
            z_op = (c_op * 6.0).astype(np.float32)
            z_fused = ((0.50 * c_comb + 0.25 * c_rup + 0.25 * c_op) * 6.0).astype(np.float32)

        results: list[tuple[str, float, float, float]] = []
        for idx, sidx in enumerate(self.slot_eligible_sidxs):
            if valid_mask[idx] > 0:
                results.append(
                    (
                        self.stretches[sidx].stretch_id,
                        float(z_fused[idx]),
                        float(z_rup[idx]),
                        float(z_op[idx]),
                    )
                )
        results.sort(key=lambda x: (-x[1], x[0]))
        return results
