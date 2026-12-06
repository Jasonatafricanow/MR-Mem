"""Path B two-scale spatial geometry and Query-Conditioned Evidence Forest (0 LLM calls).

Upgrades static global connected-component trees with:
1. CSLS (Cross-Domain Similarity Local Scaling) anti-hubness metric before mutual-kNN so
   generic hub stretches/SBs stop bridging long single-domain histories into hairballs.
2. Query-conditioned bounded 2-hop candidate expansion (|C_q| <= 60) over:
   (a) explicit settled_by / after / stretch-origin links,
   (b) CSLS fine SB and coarse Stretch mutual-kNN edges, and
   (c) sparse rare-identifier co-occurrence edges via entity_tokens,
   strictly excluding FORGOT-sealed units from cross-unit expansion.
3. Specificity-Weighted PPR (P = D^-1 W) + 3rd-Surface Redundancy Suppression (cos > 0.88
   without direct/indirect after/settles path) + deterministic 1-swap & Kruskal Maximum-Weight
   Evidence Forest optimization with decoupled cross-stretch quota.
"""

from __future__ import annotations

import collections
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from mr_mem.memory.providers.bm25 import entity_tokens

_BACKTICK_ID_RE = re.compile(r"`([A-Za-z0-9_./:-]{2,64})`")
_PATH_OR_DOTTED_RE = re.compile(
    r"(?<![A-Za-z0-9_/-])(?:[A-Za-z0-9_-]+/)+[A-Za-z0-9_.-]+"
    r"|(?<![A-Za-z0-9_])[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+(?![A-Za-z0-9_])"
)
_CAMEL_RE = re.compile(
    r"\b(?:[a-z]+[A-Z][A-Za-z0-9]*|[A-Z]{2,}[a-z0-9]+[A-Za-z0-9]*|[A-Z][a-z]+[A-Z][A-Za-z0-9]*)\b"
)
_ACRONYM_RE = re.compile(r"(?<![A-Za-z0-9_'-])[A-Z][A-Z0-9]{1,9}(?![A-Za-z0-9_'-])")
_ALNUM_ID_RE = re.compile(r"\b(?:[A-Za-z]+[0-9]+[A-Za-z0-9_-]*|[0-9]+[A-Za-z]{2,}[A-Za-z0-9_-]*)\b")
_YEAR_RE = re.compile(r"^(?:19|20)\d{2}$")
_ORDINAL_RE = re.compile(r"^\d+(?:st|nd|rd|th|am|pm|ms|px|kb|mb|gb|tb|hr|hrs|min|mins|sec|s)$")
_COMMON_DISCOURSE = frozenset(
    {
        "about", "after", "again", "also", "another", "answer", "answered", "answers", "around",
        "asked", "asking", "asks", "assistant", "based", "because", "before", "between", "both",
        "building", "called", "change", "changed", "changes", "check", "checked", "chose",
        "clarified", "confirmed", "context", "continued", "conversation", "could", "course",
        "created", "current", "decided", "decision", "default", "described", "detail", "details",
        "different", "discussed", "discusses", "discussion", "doing", "done", "during", "each",
        "earlier", "example", "explained", "explains", "fact", "find", "first", "follow",
        "following", "found", "from", "further", "gave", "general", "given", "gives", "going",
        "good", "group", "have", "having", "help", "helped", "here", "history", "however",
        "idea", "implement", "implemented", "important", "include", "included", "includes",
        "information", "initial", "instead", "into", "issue", "item", "items", "just", "keep",
        "kept", "know", "later", "learned", "like", "likely", "line", "list", "listed", "local",
        "look", "looked", "made", "main", "make", "making", "many", "matter", "means", "mentioned",
        "message", "messages", "method", "might", "model", "more", "most", "much", "must", "name",
        "named", "need", "needed", "needs", "next", "none", "note", "noted", "notes", "number",
        "only", "open", "option", "options", "order", "other", "others", "overall", "over", "page",
        "part", "parts", "past", "people", "person", "plan", "planned", "plans", "point", "points",
        "possible", "prefer", "preference", "preferences", "prefers", "previous", "problem",
        "problems", "process", "project", "projects", "provided", "provides", "question",
        "questions", "rather", "read", "reason", "recent", "recommended", "related", "replied",
        "reply", "reported", "request", "requested", "result", "results", "review", "reviewed",
        "right", "said", "same", "says", "second", "section", "seem", "seems", "selected",
        "session", "several", "shared", "shares", "should", "show", "showed", "shown", "shows",
        "side", "similar", "since", "small", "solution", "solved", "some", "something", "specific",
        "start", "started", "starting", "state", "stated", "states", "status", "step", "steps",
        "still", "suggested", "suggests", "summary", "sure", "system", "take", "taken", "taking",
        "talk", "talked", "task", "tasks", "team", "tell", "tested", "testing", "text", "than",
        "that", "their", "them", "then", "there", "these", "they", "thing", "things", "think",
        "thinking", "third", "this", "those", "three", "through", "time", "times", "today",
        "together", "told", "topic", "total", "tried", "true", "turn", "turns", "under", "unknown",
        "until", "update", "updated", "updates", "used", "user", "users", "using", "usual",
        "usually", "value", "values", "various", "version", "very", "want", "wanted", "wants",
        "week", "well", "were", "what", "when", "where", "whether", "which", "while", "with",
        "within", "without", "word", "words", "work", "worked", "working", "works", "would",
        "write", "writing", "written", "wrote", "year", "years",
        "一个", "一些", "一直", "一起", "不是", "不同", "不会", "不能", "之后", "之前", "事情",
        "他们", "以及", "以后", "以前", "但是", "使用", "修改", "内容", "决定", "出来", "分析",
        "助手", "可以", "可能", "同意", "同时", "后面", "因为", "回答", "回复", "如果", "开始",
        "当前", "情况", "我们", "所以", "提出", "提到", "提供", "方案", "方式", "方面", "时候",
        "时间", "明确", "是否", "最后", "更新", "没有", "测试", "消息", "然后", "现在", "用户",
        "由于", "直接", "相关", "确定", "确认", "继续", "考虑", "自己", "表示", "讨论", "认为",
        "计划", "记录", "详细", "说明", "请求", "调整", "这个问题", "进行", "进一步", "选择",
        "部分", "问题", "需要", "项目",
    }
)

# Edge activation costs c_e (lower = higher structural certainty) and PPR base conductances
_EDGE_COSTS: dict[str, float] = {
    "settle": 0.02,
    "after": 0.09,
    "same_unit": 0.12,
    "origin": 0.15,
    "entity": 0.19,
    "sb_mknn": 0.24,
    "stretch_mknn": 0.29,
}
_EDGE_PRIORITY: dict[str, int] = {
    "settle": 0,
    "after": 1,
    "same_unit": 2,
    "origin": 3,
    "entity": 4,
    "sb_mknn": 5,
    "stretch_mknn": 6,
}


@dataclass(frozen=True, slots=True)
class TwoScaleSpace:
    """Two-scale spatial structure + multi-relational base graph over one user's SBs & stretches."""

    sb_adj: dict[str, dict[str, float]]
    unit_of: dict[str, str]
    unit_members: dict[str, list[str]]
    stretch_adj: dict[str, dict[str, float]]
    unit_tree_id: dict[str, int]
    tree_members: dict[int, list[str]]
    vecs: dict[str, np.ndarray] = field(default_factory=dict)
    unit_vecs: dict[str, np.ndarray] = field(default_factory=dict)
    sb_rk: dict[str, float] = field(default_factory=dict)
    unit_rk: dict[str, float] = field(default_factory=dict)
    entity_adj: dict[str, dict[str, float]] = field(default_factory=dict)
    sb_parents: dict[str, tuple[str, ...]] = field(default_factory=dict)
    sb_children: dict[str, tuple[str, ...]] = field(default_factory=dict)
    sb_settled_by: dict[str, tuple[str, ...]] = field(default_factory=dict)
    unit_origins: dict[str, tuple[str, ...]] = field(default_factory=dict)
    sealed_sbs: frozenset[str] = frozenset()
    sealed_units: frozenset[str] = frozenset()
    global_degree: dict[str, float] = field(default_factory=dict)

    def tree_of_sb(self, memory_id: str) -> int | None:
        unit = self.unit_of.get(memory_id)
        if unit is None:
            return None
        return self.unit_tree_id.get(unit)


@dataclass(frozen=True, slots=True)
class EvidenceForestResult:
    """Output of query-conditioned 2-hop Specificity-PPR + Kruskal Evidence Forest optimization."""

    selected: list[str]
    cross_selected: list[str]
    intra_selected: list[str]
    promoted_raw: list[str]
    forest_edges: tuple[tuple[str, str, str], ...]
    sb_tree_id: dict[str, int]
    candidate_pool_size: int
    active_trees: int

    def tree_of_sb(self, memory_id: str) -> int | None:
        if not self.selected:
            return None
        return self.sb_tree_id.get(memory_id)


def csls_scores(
    cos: np.ndarray,
    *,
    csls_k: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute CSLS(u, v) = 2*cos(u, v) - r_K(u) - r_K(v) and local mean r_K(u) in pure numpy."""
    n = cos.shape[0]
    if n <= 2 or csls_k <= 0:
        return cos.copy(), np.zeros(n, dtype=np.float32)
    work = np.asarray(cos, dtype=np.float32)
    orig_diag = work.diagonal().copy()
    np.fill_diagonal(work, -2.0)
    kk = min(csls_k, n - 1)
    top_part = np.partition(work, n - kk, axis=1)[:, n - kk :]
    rk = np.mean(top_part, axis=1, dtype=np.float32)
    csls = 2.0 * work - rk[:, None] - rk[None, :]
    np.fill_diagonal(csls, -2.0)
    np.fill_diagonal(work, orig_diag)
    return csls, rk


def mutual_knn(
    ids: Sequence[str],
    vecs: Mapping[str, np.ndarray],
    *,
    k: int,
    min_sim: float,
    csls_k: int = 10,
    min_csls: float = 0.02,
) -> dict[str, dict[str, float]]:
    """CSLS-scaled mutual-kNN graph over unit-normalized vectors.

    Suppresses generic hub nodes via CSLS(u, v) = 2*cos(u, v) - r_K(u) - r_K(v) before
    selecting top-k mutual neighbors, while keeping raw cosine >= min_sim as an absolute floor.
    """
    valid = [i for i in ids if i in vecs]
    n = len(valid)
    if n < 2 or k < 1:
        return {}
    mat = np.stack([vecs[i] for i in valid], axis=0)
    cos = mat @ mat.T
    np.fill_diagonal(cos, -2.0)
    if csls_k > 0 and n > 2:
        csls, _ = csls_scores(cos, csls_k=csls_k)
    else:
        csls = cos
    apply_csls_floor = csls_k > 0 and n > csls_k

    topk: dict[str, dict[str, float]] = {}
    for idx, uid in enumerate(valid):
        row_cos = cos[idx]
        row_csls = csls[idx]
        mask = row_cos >= min_sim
        if apply_csls_floor:
            mask = mask & (row_csls >= min_csls)
        cand = np.where(mask)[0]
        if len(cand) == 0:
            topk[uid] = {}
            continue
        # Primary rank by anti-hubness CSLS margin; break ties by raw cosine
        order = cand[np.lexsort((-row_cos[cand], -row_csls[cand]))][:k]
        topk[uid] = {valid[int(j)]: float(row_cos[int(j)]) for j in order}

    adj: dict[str, dict[str, float]] = collections.defaultdict(dict)
    for u, nbrs in topk.items():
        for v, sc in nbrs.items():
            if u in topk.get(v, {}):
                w = min(sc, topk[v][u])
                adj[u][v] = w
                adj[v][u] = w
    return dict(adj)


def rare_identifier_tokens(text: str) -> tuple[tuple[str, bool], ...]:
    """Extract (identifier_token, is_structured_symbol) pairs using entity_tokens + code regexes.

    Structured symbols (paths, dotted/snake/kebab/camelCase code identifiers, uppercase acronyms,
    backticked tokens, and course/module alphanumeric IDs) are distinguished from rare lexical
    entities so high-precision symbol matches work even on compact histories.
    """
    if not text:
        return ()
    structured: dict[str, bool] = {}
    for m in _BACKTICK_ID_RE.finditer(text):
        tok = m.group(1).strip().casefold()
        if len(tok) >= 2 and tok not in _COMMON_DISCOURSE and not tok.isdigit():
            structured[tok] = True
    for m in _PATH_OR_DOTTED_RE.finditer(text):
        tok = m.group(0).strip("./").casefold()
        if len(tok) >= 3 and not tok.replace(".", "").isdigit():
            structured[tok] = True
    for m in _CAMEL_RE.finditer(text):
        tok = m.group(0).casefold()
        if len(tok) >= 3 and tok not in _COMMON_DISCOURSE:
            structured[tok] = True
    for m in _ACRONYM_RE.finditer(text):
        raw = m.group(0)
        if raw not in {"AI", "OK", "AM", "PM", "ID", "UI", "US", "UK"}:
            structured[f"acr:{raw}"] = True
    for m in _ALNUM_ID_RE.finditer(text):
        tok = m.group(0).casefold()
        if not _ORDINAL_RE.match(tok) and not _YEAR_RE.match(tok):
            structured[tok] = True

    for tok in entity_tokens(text):
        if len(tok) == 1 and tok.isupper():
            structured[f"id1:{tok}"] = True
            continue
        low = tok.casefold()
        if low in _COMMON_DISCOURSE or low.isdigit() or _YEAR_RE.match(low):
            continue
        if ("_" in low or "-" in low) and any(c.isalpha() for c in low):
            structured[low] = True
        elif any(c.isalpha() for c in low) and any(c.isdigit() for c in low):
            if not _ORDINAL_RE.match(low):
                structured[low] = True
        elif len(low) >= 4 and low not in structured:
            structured[low] = False
    return tuple(structured.items())


def build_entity_cooccurrence(
    ids: Sequence[str],
    sb_texts: Mapping[str, str],
    *,
    sealed_sbs: set[str] | frozenset[str] = frozenset(),
    max_neighbors: int = 4,
) -> dict[str, dict[str, float]]:
    """Build sparse rare-identifier co-occurrence graph (0 LLM calls)."""
    live = [mid for mid in ids if mid not in sealed_sbs and sb_texts.get(mid)]
    n = len(live)
    if n < 2 or max_neighbors < 1:
        return {}

    per_sb: dict[str, dict[str, bool]] = {}
    df: dict[str, int] = collections.Counter()
    for mid in live:
        toks = dict(rare_identifier_tokens(sb_texts[mid]))
        if toks:
            per_sb[mid] = toks
            for tok in toks:
                df[tok] += 1

    max_struct_df = max(3, min(8, n // 15))
    max_lex_df = min(3, max(2, n // 40)) if n >= 20 else 0
    postings: dict[str, list[str]] = collections.defaultdict(list)
    idf: dict[str, float] = {}
    for mid, toks in per_sb.items():
        for tok, is_struct in toks.items():
            cnt = df[tok]
            if cnt < 2:
                continue
            cap = max_struct_df if is_struct else max_lex_df
            if cnt <= cap:
                postings[tok].append(mid)
                if tok not in idf:
                    idf[tok] = math.log((n + 1.0) / (cnt + 0.5)) * (1.25 if is_struct else 0.75)

    raw_pair: dict[str, dict[str, float]] = collections.defaultdict(
        lambda: collections.defaultdict(float)
    )
    for tok, members in postings.items():
        w = idf[tok]
        if w <= 0.0:
            continue
        for i, u in enumerate(members):
            for v in members[i + 1 :]:
                raw_pair[u][v] += w
                raw_pair[v][u] += w

    if not raw_pair:
        return {}

    # Convert IDF sum to bounded confidence in (0, 1] and keep top neighbors per SB
    ref_idf = max(1.5, math.log(n + 1.0))
    topk: dict[str, dict[str, float]] = {}
    for u, nbrs in raw_pair.items():
        ranked_v = sorted(nbrs.items(), key=lambda kv: (-kv[1], kv[0]))[:max_neighbors]
        topk[u] = {v: float(min(1.0, sc / (sc + ref_idf))) for v, sc in ranked_v if sc > 0.0}

    adj: dict[str, dict[str, float]] = collections.defaultdict(dict)
    for u, nbrs in topk.items():
        for v, sc in nbrs.items():
            # Symmetric union of sparse rare-ID top-k so exact 2-instance symbols always link
            w = max(sc, topk.get(v, {}).get(u, sc))
            adj[u][v] = w
            adj[v][u] = w
    return dict(adj)


def _components(nodes: Sequence[str], adj: Mapping[str, Mapping[str, float]]) -> list[list[str]]:
    seen: set[str] = set()
    comps: list[list[str]] = []
    for n in nodes:
        if n in seen:
            continue
        stack = [n]
        seen.add(n)
        comp = []
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nb in adj.get(cur, ()):
                if nb not in seen:
                    seen.add(nb)
                    stack.append(nb)
        comps.append(comp)
    return comps


def _local_density_map(
    ids: Sequence[str],
    vecs: Mapping[str, np.ndarray],
    *,
    csls_k: int,
) -> dict[str, float]:
    valid = [i for i in ids if i in vecs]
    if len(valid) <= 2 or csls_k <= 0:
        return dict.fromkeys(valid, 0.0)
    mat = np.stack([vecs[i] for i in valid], axis=0)
    cos = mat @ mat.T
    _, rk = csls_scores(cos, csls_k=csls_k)
    return {uid: float(rk[idx]) for idx, uid in enumerate(valid)}


def build_two_scale_space(
    raw_vecs: Mapping[str, Sequence[float] | np.ndarray],
    sb_order: Mapping[str, int],
    threads: Mapping[str, Mapping[str, object]],
    *,
    sb_k: int = 4,
    sb_min_sim: float = 0.68,
    stretch_k: int = 4,
    stretch_min_sim: float = 0.72,
    csls_k: int = 10,
    min_csls: float = 0.02,
    sb_texts: Mapping[str, str] | None = None,
    sb_parents: Mapping[str, Sequence[str]] | None = None,
    sb_settled_by: Mapping[str, Sequence[str]] | None = None,
    sealed_sbs: set[str] | frozenset[str] = frozenset(),
) -> TwoScaleSpace:
    """Build CSLS fine SB mKNN + coarse Stretch mKNN + explicit/entity base graphs."""
    vecs: dict[str, np.ndarray] = {}
    for mid, raw in raw_vecs.items():
        v = np.asarray(raw, dtype=np.float32)
        n = float(np.linalg.norm(v))
        if n > 0.0:
            vecs[mid] = v / n

    sealed_sb_set = frozenset(m for m in sealed_sbs if m in vecs or (sb_texts and m in sb_texts))
    ids = sorted(vecs, key=lambda m: (sb_order.get(m, 0), m))
    live_ids = [m for m in ids if m not in sealed_sb_set]
    sb_adj = mutual_knn(
        live_ids, vecs, k=sb_k, min_sim=sb_min_sim, csls_k=csls_k, min_csls=min_csls
    )
    sb_rk = _local_density_map(live_ids, vecs, csls_k=csls_k)

    closed_of: dict[str, str] = {}
    for tid, info in threads.items():
        summary = str(info.get("summary") or "").strip()
        if not summary:
            continue
        for mid in info.get("members") or ():
            if mid in vecs and mid not in closed_of:
                closed_of[mid] = tid

    unit_of: dict[str, str] = {}
    unit_members: dict[str, list[str]] = collections.defaultdict(list)
    sealed_units_mut: set[str] = set()
    for mid in ids:
        u = closed_of.get(mid, f"solo:{mid}")
        unit_of[mid] = u
        unit_members[u].append(mid)
        if mid in sealed_sb_set:
            sealed_units_mut.add(u)
    sealed_units = frozenset(sealed_units_mut)

    unit_vecs: dict[str, np.ndarray] = {}
    for u, mids in unit_members.items():
        mids.sort(key=lambda m: (sb_order.get(m, 0), m))
        clean_mids = [m for m in mids if m not in sealed_sb_set] or mids
        centroid = np.mean([vecs[m] for m in clean_mids], axis=0)
        n = float(np.linalg.norm(centroid))
        if n > 0.0:
            unit_vecs[u] = centroid / n

    unit_ids = sorted(unit_vecs, key=lambda u: (sb_order.get(unit_members[u][0], 0), u))
    live_unit_ids = [u for u in unit_ids if u not in sealed_units]
    stretch_adj = mutual_knn(
        live_unit_ids,
        unit_vecs,
        k=stretch_k,
        min_sim=stretch_min_sim,
        csls_k=csls_k,
        min_csls=min_csls,
    )
    unit_rk = _local_density_map(live_unit_ids, unit_vecs, csls_k=csls_k)

    unit_tree_id: dict[str, int] = {}
    tree_members: dict[int, list[str]] = collections.defaultdict(list)
    for cid, comp in enumerate(_components(unit_ids, stretch_adj)):
        comp.sort(key=lambda u: (sb_order.get(unit_members[u][0], 0), u))
        for u in comp:
            unit_tree_id[u] = cid
            tree_members[cid].extend(unit_members[u])
        tree_members[cid].sort(key=lambda m: (sb_order.get(m, 0), m))

    parents_norm: dict[str, tuple[str, ...]] = {}
    children_mut: dict[str, list[str]] = collections.defaultdict(list)
    if sb_parents:
        for mid, ps in sb_parents.items():
            if mid not in unit_of:
                continue
            valid_ps = tuple(dict.fromkeys(p for p in ps if p in unit_of and p != mid))
            if valid_ps:
                parents_norm[mid] = valid_ps
                for p in valid_ps:
                    children_mut[p].append(mid)
    children_norm = {m: tuple(dict.fromkeys(cs)) for m, cs in children_mut.items()}

    settled_norm: dict[str, tuple[str, ...]] = {}
    if sb_settled_by:
        for mid, ss in sb_settled_by.items():
            if mid not in unit_of:
                continue
            valid_ss = tuple(dict.fromkeys(s for s in ss if s in unit_of and s != mid))
            if valid_ss:
                settled_norm[mid] = valid_ss

    origins_mut: dict[str, list[str]] = collections.defaultdict(list)
    for tid, info in threads.items():
        if tid not in unit_members or tid in sealed_units:
            continue
        orig_obj = info.get("origin")
        orig_tid = orig_obj.get("thread") if isinstance(orig_obj, Mapping) else None
        if (
            isinstance(orig_tid, str)
            and orig_tid in unit_members
            and orig_tid != tid
            and orig_tid not in sealed_units
        ):
            origins_mut[tid].append(orig_tid)
            origins_mut[orig_tid].append(tid)
    origins_norm = {u: tuple(dict.fromkeys(os)) for u, os in origins_mut.items()}

    entity_adj = (
        build_entity_cooccurrence(ids, sb_texts, sealed_sbs=sealed_sb_set) if sb_texts else {}
    )

    # Precompute global degree per SB across all typed channels for Specificity-Weighted PPR
    global_deg: dict[str, float] = {}
    for mid in ids:
        u = unit_of[mid]
        deg = 0.0
        deg += sum(sb_adj.get(mid, {}).values()) * 0.70
        deg += sum(entity_adj.get(mid, {}).values()) * 0.78
        deg += len(parents_norm.get(mid, ())) * 0.90
        deg += len(children_norm.get(mid, ())) * 0.90
        deg += len(settled_norm.get(mid, ())) * 1.00
        deg += max(0, len(unit_members.get(u, ())) - 1) * 0.45
        deg += sum(stretch_adj.get(u, {}).values()) * 0.60
        deg += len(origins_norm.get(u, ())) * 0.80
        global_deg[mid] = max(1.0, deg)

    return TwoScaleSpace(
        sb_adj=sb_adj,
        unit_of=unit_of,
        unit_members=dict(unit_members),
        stretch_adj=stretch_adj,
        unit_tree_id=unit_tree_id,
        tree_members=dict(tree_members),
        vecs=vecs,
        unit_vecs=unit_vecs,
        sb_rk=sb_rk,
        unit_rk=unit_rk,
        entity_adj=entity_adj,
        sb_parents=parents_norm,
        sb_children=children_norm,
        sb_settled_by=settled_norm,
        unit_origins=origins_norm,
        sealed_sbs=sealed_sb_set,
        sealed_units=sealed_units,
        global_degree=global_deg,
    )


def _causal_reachability(
    nodes: set[str],
    space: TwoScaleSpace,
    *,
    max_hops: int = 8,
) -> dict[str, set[str]]:
    """Bounded forward reachability along explicit Step-1 after and settled_by edges."""
    settled_rev: dict[str, list[str]] = collections.defaultdict(list)
    for src, targets in space.sb_settled_by.items():
        for dst in targets:
            settled_rev[dst].append(src)

    reach: dict[str, set[str]] = {}
    for start in nodes:
        visited = {start}
        frontier = [start]
        for _ in range(max_hops):
            nxt: list[str] = []
            for cur in frontier:
                step_out = (
                    *space.sb_children.get(cur, ()),
                    *space.sb_settled_by.get(cur, ()),
                    *settled_rev.get(cur, ()),
                )
                for nb in step_out:
                    if nb not in visited:
                        visited.add(nb)
                        nxt.append(nb)
            if not nxt:
                break
            frontier = nxt
        reach[start] = visited
    return reach


def select_evidence_forest(
    space: TwoScaleSpace,
    ranked: Sequence[str],
    found: set[str],
    text_len: Callable[[str], int],
    sb_order: Mapping[str, int],
    *,
    char_budget: int,
    max_candidates: int = 60,
    cross_share: float = 0.60,
    redundancy_cos: float = 0.88,
    edge_lambda: float = 0.65,
    tree_kappa: float = 0.16,
    unrooted_gamma: float = 0.24,
    ppr_alpha: float = 0.60,
    max_promoted: int = 4,
    promote_min_utility: float = 0.26,
    unit_header_len: Callable[[str], int] | None = None,
    relevance: Callable[[str], float] | None = None,
) -> EvidenceForestResult:
    """Query-conditioned 2-hop Specificity-PPR + 1-swap Kruskal Evidence Forest (0 LLM calls)."""
    empty = EvidenceForestResult(
        selected=[],
        cross_selected=[],
        intra_selected=[],
        promoted_raw=[],
        forest_edges=(),
        sb_tree_id={},
        candidate_pool_size=0,
        active_trees=0,
    )
    if char_budget <= 0 or not space.unit_of:
        return empty

    mrank = {b: idx for idx, b in enumerate(ranked)}
    rel_cache: dict[str, float] = {}

    def q_rel(mid: str) -> float:
        if mid not in rel_cache:
            rel_cache[mid] = float(relevance(mid)) if relevance is not None else 0.0
        return rel_cache[mid]

    # 1. Seed anchors A_q (exclude FORGOT-sealed SBs/units from cross-unit graph seeding)
    found_in_space = [b for b in ranked if b in found and b in space.unit_of]
    for b in sorted(found, key=lambda x: (sb_order.get(x, 0), x)):
        if b in space.unit_of and b not in found_in_space:
            found_in_space.append(b)
    seeds = [
        b
        for b in found_in_space
        if b not in space.sealed_sbs and space.unit_of.get(b) not in space.sealed_units
    ][:12]
    if not seeds:
        seeds = [
            b
            for b in ranked
            if b in space.unit_of
            and b not in space.sealed_sbs
            and space.unit_of.get(b) not in space.sealed_units
        ][:4]
    if not seeds:
        return empty

    seed_set = set(seeds)
    hit_units = {space.unit_of[b] for b in found if b in space.unit_of}
    settled_rev: dict[str, list[str]] = collections.defaultdict(list)
    for src, targets in space.sb_settled_by.items():
        for dst in targets:
            settled_rev[dst].append(src)

    def _can_cross(u_src: str, u_dst: str, dst_sb: str) -> bool:
        if dst_sb in space.sealed_sbs:
            return False
        if u_src == u_dst:
            return u_dst not in space.sealed_units
        return u_src not in space.sealed_units and u_dst not in space.sealed_units

    def _unit_rep_sbs(src_sb: str, target_unit: str, limit: int = 3) -> list[str]:
        members = [m for m in space.unit_members.get(target_unit, ()) if m not in space.sealed_sbs]
        if len(members) <= limit:
            return members
        v_src = space.vecs.get(src_sb)

        def rep_key(m: str) -> tuple[float, float, int]:
            sim = float(v_src @ space.vecs[m]) if (v_src is not None and m in space.vecs) else 0.0
            return (-(0.6 * sim + 0.4 * max(0.0, q_rel(m))), mrank.get(m, 9999), sb_order.get(m, 0))

        return sorted(members, key=rep_key)[:limit]

    # Collect typed edges incident to a node: list of (nbr, etype, conductance, cost)
    def _incident_edges(u_sb: str) -> list[tuple[str, str, float, float]]:
        u_unit = space.unit_of.get(u_sb, "")
        out: list[tuple[str, str, float, float]] = []
        # (a) Explicit settled_by / after / same_unit / stretch-origin
        for nb in (*space.sb_settled_by.get(u_sb, ()), *settled_rev.get(u_sb, ())):
            if _can_cross(u_unit, space.unit_of.get(nb, ""), nb):
                out.append((nb, "settle", 1.00, _EDGE_COSTS["settle"]))
        for nb in (*space.sb_parents.get(u_sb, ()), *space.sb_children.get(u_sb, ())):
            if _can_cross(u_unit, space.unit_of.get(nb, ""), nb):
                out.append((nb, "after", 0.90, _EDGE_COSTS["after"]))
        if u_unit and u_unit not in space.sealed_units:
            mems = space.unit_members.get(u_unit, ())
            if len(mems) > 1:
                try:
                    pos = mems.index(u_sb)
                except ValueError:
                    pos = 0
                for idx, nb in enumerate(mems):
                    if nb != u_sb and nb not in space.sealed_sbs:
                        prox = 1.0 / (1.0 + 0.20 * abs(idx - pos))
                        out.append((nb, "same_unit", 0.78 * prox, _EDGE_COSTS["same_unit"]))
            for orig_u in space.unit_origins.get(u_unit, ()):
                if orig_u not in space.sealed_units:
                    for nb in _unit_rep_sbs(u_sb, orig_u, limit=3):
                        out.append((nb, "origin", 0.82, _EDGE_COSTS["origin"]))
        # (b) CSLS fine SB mKNN & coarse Stretch mKNN
        for nb, sim in space.sb_adj.get(u_sb, {}).items():
            if _can_cross(u_unit, space.unit_of.get(nb, ""), nb):
                cost = _EDGE_COSTS["sb_mknn"] + 0.22 * max(0.0, 1.0 - sim)
                out.append((nb, "sb_mknn", 0.70 * sim, cost))
        if u_unit and u_unit not in space.sealed_units:
            for nb_unit, u_sim in space.stretch_adj.get(u_unit, {}).items():
                if nb_unit not in space.sealed_units:
                    for nb in _unit_rep_sbs(u_sb, nb_unit, limit=3):
                        cost = _EDGE_COSTS["stretch_mknn"] + 0.25 * max(0.0, 1.0 - u_sim)
                        out.append((nb, "stretch_mknn", 0.62 * u_sim, cost))
        # (c) Rare entity_tokens co-occurrence
        for nb, e_sim in space.entity_adj.get(u_sb, {}).items():
            if _can_cross(u_unit, space.unit_of.get(nb, ""), nb):
                cost = _EDGE_COSTS["entity"] + 0.16 * max(0.0, 1.0 - e_sim)
                out.append((nb, "entity", 0.76 * e_sim, cost))
        return out

    # 2. Bounded 2-hop candidate expansion (|C_q| <= max_candidates) with multi-channel &
    # cross-stretch protection so one dense edge type cannot starve rare entity / mKNN bridges
    prelim_score: dict[str, float] = {}
    cand_channel: dict[str, str] = {}
    hop1_nodes: list[str] = []
    for s_idx, s_sb in enumerate(seeds):
        seed_w = 1.0 / (1.0 + 0.25 * s_idx)
        for nb, etype, cond, _cost in _incident_edges(s_sb):
            if nb in found or nb in seed_set:
                continue
            sc = seed_w * cond + 0.45 * max(0.0, q_rel(nb))
            if sc > prelim_score.get(nb, -1.0):
                if nb not in prelim_score:
                    hop1_nodes.append(nb)
                prelim_score[nb] = sc
                cand_channel[nb] = etype

    hop1_sorted = sorted(
        hop1_nodes,
        key=lambda m: (-prelim_score[m], mrank.get(m, 9999), sb_order.get(m, 0)),
    )
    for h1 in hop1_sorted[:24]:
        base_w = 0.55 * prelim_score[h1]
        for nb, etype, cond, _cost in _incident_edges(h1):
            if nb in found or nb in seed_set:
                continue
            sc = base_w * cond + 0.35 * max(0.0, q_rel(nb))
            if etype == "stretch_mknn":
                sc *= 0.85
            if sc > prelim_score.get(nb, -1.0):
                prelim_score[nb] = sc
                cand_channel.setdefault(nb, etype)

    if not prelim_score:
        return empty

    all_cands_sorted = sorted(
        prelim_score,
        key=lambda m: (-prelim_score[m], mrank.get(m, 9999), sb_order.get(m, 0)),
    )
    cross_all = [m for m in all_cands_sorted if space.unit_of.get(m) not in hit_units]
    intra_all = [m for m in all_cands_sorted if space.unit_of.get(m) in hit_units]

    cross_cap = max(1, int(round(max_candidates * max(0.5, cross_share))))
    intra_cap = max(0, max_candidates - cross_cap)
    # Guarantee multi-channel representation across (a) explicit, (b) CSLS mKNN, (c) entity_tokens
    per_chan_quota = max(1, cross_cap // 4)
    taken_cross: list[str] = []
    seen_cross: set[str] = set()
    for chan_group in (
        {"settle", "after", "origin"},
        {"entity"},
        {"sb_mknn", "stretch_mknn"},
    ):
        chan_cands = [m for m in cross_all if cand_channel.get(m) in chan_group]
        for m in chan_cands[:per_chan_quota]:
            if len(taken_cross) < cross_cap and m not in seen_cross:
                taken_cross.append(m)
                seen_cross.add(m)
    for m in cross_all:
        if len(taken_cross) >= cross_cap:
            break
        if m not in seen_cross:
            taken_cross.append(m)
            seen_cross.add(m)

    taken_intra = intra_all[:intra_cap]
    rem_slots = max_candidates - len(taken_cross) - len(taken_intra)
    if rem_slots > 0:
        for m in cross_all:
            if rem_slots <= 0:
                break
            if m not in seen_cross:
                taken_cross.append(m)
                seen_cross.add(m)
                rem_slots -= 1
    if rem_slots > 0:
        taken_intra.extend(intra_all[len(taken_intra) : len(taken_intra) + rem_slots])

    cand_pool = taken_cross + taken_intra
    cand_set = set(cand_pool)
    vq_nodes = list(dict.fromkeys([*seeds, *cand_pool]))
    vq_idx = {m: i for i, m in enumerate(vq_nodes)}
    nv = len(vq_nodes)

    # 3. Build induced multi-relational graph on V_q and run Specificity-Weighted PPR
    w_mat = np.zeros((nv, nv), dtype=np.float32)
    best_edge: dict[tuple[int, int], tuple[float, str]] = {}
    for u_i, u_sb in enumerate(vq_nodes):
        for nb, etype, cond, cost in _incident_edges(u_sb):
            v_i = vq_idx.get(nb)
            if v_i is None or v_i == u_i:
                continue
            if cond > w_mat[u_i, v_i]:
                w_mat[u_i, v_i] = cond
            if cond > w_mat[v_i, u_i]:
                w_mat[v_i, u_i] = cond
            ekey = (min(u_i, v_i), max(u_i, v_i))
            prev = best_edge.get(ekey)
            if prev is None or (cost, _EDGE_PRIORITY[etype]) < (prev[0], _EDGE_PRIORITY[prev[1]]):
                best_edge[ekey] = (cost, etype)

    row_sums = np.sum(w_mat, axis=1)
    deg = np.array(
        [
            max(float(row_sums[i]), space.global_degree.get(vq_nodes[i], 1.0), 1.0)
            for i in range(nv)
        ],
        dtype=np.float32,
    )
    p_trans = w_mat / deg[:, None]

    teleport = np.zeros(nv, dtype=np.float32)
    for s_idx, s_sb in enumerate(seeds):
        teleport[vq_idx[s_sb]] = (1.0 / (1.0 + 0.3 * s_idx)) + max(0.0, q_rel(s_sb))
    t_sum = float(np.sum(teleport))
    if t_sum > 0.0:
        teleport /= t_sum

    pi = teleport.copy()
    for _ in range(15):
        pi = (1.0 - ppr_alpha) * teleport + ppr_alpha * (p_trans.T @ pi)

    pi_ref = 0.10 / max(1, len(seeds))

    # 4. 3rd-Surface Redundancy Suppression & Node Utility p_i(q)
    causal_reach = _causal_reachability(set(vq_nodes), space, max_hops=8)

    def has_causal_path(a: str, b: str) -> bool:
        ua, ub = space.unit_of.get(a, ""), space.unit_of.get(b, "")
        if ua and ua == ub and not ua.startswith("solo:"):
            return True
        if ua and ub and ub in space.unit_origins.get(ua, ()):
            return True
        return b in causal_reach.get(a, ()) or a in causal_reach.get(b, ())

    has_any_rel = any(q_rel(m) > 0.0 for m in vq_nodes)
    node_util: dict[str, float] = {}
    for m in cand_pool:
        idx = vq_idx[m]
        ppr_sig = float(pi[idx] / (pi_ref + pi[idx]))
        raw_r = max(0.0, q_rel(m))
        rk_m = space.sb_rk.get(m, 0.0)
        # Hubness-calibrated query relevance: penalize generic single-domain drift when r_K is high
        cal_r = (
            0.45 * raw_r + 0.55 * max(0.0, raw_r - 0.60 * max(0.0, rk_m - 0.50))
            if has_any_rel
            else 0.35
        )
        rrf_sig = 1.0 / (1.0 + mrank[m] / 8.0) if m in mrank else 0.0
        util = 0.52 * ppr_sig + 0.32 * cal_r + 0.16 * rrf_sig

        # 3rd-surface check against query anchors A_q (cos > 0.88 without after/settles path)
        v_m = space.vecs.get(m)
        if v_m is not None:
            max_dup_sim = 0.0
            for anc in seeds:
                if anc in space.vecs and not has_causal_path(anc, m):
                    sim = float(v_m @ space.vecs[anc])
                    if sim > max_dup_sim:
                        max_dup_sim = sim
            if max_dup_sim > redundancy_cos:
                util -= 0.70 + 2.0 * (max_dup_sim - redundancy_cos)
        node_util[m] = util

    # Precompute pairwise 3rd-surface redundancy among candidate pairs
    cand_dup_pairs: dict[str, list[tuple[str, float]]] = collections.defaultdict(list)
    for i_idx, m1 in enumerate(cand_pool):
        v1 = space.vecs.get(m1)
        if v1 is None:
            continue
        for m2 in cand_pool[i_idx + 1 :]:
            v2 = space.vecs.get(m2)
            if v2 is None or has_causal_path(m1, m2):
                continue
            sim = float(v1 @ v2)
            if sim > redundancy_cos:
                pen = 0.50 + 1.5 * (sim - redundancy_cos)
                cand_dup_pairs[m1].append((m2, pen))
                cand_dup_pairs[m2].append((m1, pen))

    # Pre-sort all induced edges by Kruskal activation cost ascending
    sorted_edges: list[tuple[float, int, int, str]] = [
        (edge_lambda * cost, u_i, v_i, etype)
        for (u_i, v_i), (cost, etype) in best_edge.items()
    ]
    sorted_edges.sort(key=lambda e: (e[0], _EDGE_PRIORITY[e[3]], e[1], e[2]))
    seed_indices = [vq_idx[s] for s in seeds]
    seed_idx_set = set(seed_indices)

    def evaluate_forest(
        subset: set[str],
    ) -> tuple[float, list[tuple[str, str, str]], dict[str, int], int]:
        if not subset:
            return 0.0, [], {b: i for i, b in enumerate(seeds)}, 0

        sub_indices = {vq_idx[m] for m in subset}
        active_mask = seed_idx_set | sub_indices

        parent = {idx: idx for idx in active_mask}
        has_cand = {idx: (idx in sub_indices) for idx in active_mask}
        has_anc = {idx: (idx in seed_idx_set) for idx in active_mask}
        cand_cnt = {idx: (1 if idx in sub_indices else 0) for idx in active_mask}

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def comp_penalty(hc: bool, ha: bool) -> float:
            if not hc:
                return 0.0
            return tree_kappa if ha else (tree_kappa + unrooted_gamma)

        edge_cost_sum = 0.0
        chosen_edges: list[tuple[str, str, str]] = []
        for w_cost, u_i, v_i, etype in sorted_edges:
            if u_i not in active_mask or v_i not in active_mask:
                continue
            ru, rv = find(u_i), find(v_i)
            if ru == rv:
                continue
            before = comp_penalty(has_cand[ru], has_anc[ru]) + comp_penalty(
                has_cand[rv], has_anc[rv]
            )
            after_hc = has_cand[ru] or has_cand[rv]
            after_ha = has_anc[ru] or has_anc[rv]
            after = comp_penalty(after_hc, after_ha)
            # Also allow low-cost explicit causal/settle bridges between anchors when connected
            saving = before - after
            if saving > w_cost or (etype in ("settle", "after") and w_cost <= 0.06):
                parent[rv] = ru
                has_cand[ru] = after_hc
                has_anc[ru] = after_ha
                cand_cnt[ru] += cand_cnt[rv]
                edge_cost_sum += w_cost
                chosen_edges.append((vq_nodes[u_i], vq_nodes[v_i], etype))

        roots = {find(idx) for idx in active_mask}
        struct_pen = 0.0
        active_trees = 0
        for r in roots:
            if has_cand[r]:
                active_trees += 1
                struct_pen += comp_penalty(has_cand[r], has_anc[r])
                # Smooth concavity against giant single-tree sprawl (no hard SB cliff)
                if cand_cnt[r] > 6:
                    struct_pen += 0.035 * float((cand_cnt[r] - 6) ** 2)

        util_sum = sum(node_util[m] for m in subset)
        dup_pen = 0.0
        for m in subset:
            for nb_dup, pen in cand_dup_pairs.get(m, ()):
                if nb_dup in subset and m < nb_dup:
                    dup_pen += pen

        # Mild per-unit concavity so one verbose stretch does not monopolize the forest
        unit_counts: dict[str, int] = collections.Counter(space.unit_of[m] for m in subset)
        unit_pen = sum(0.05 * float((cnt - 2) ** 2) for cnt in unit_counts.values() if cnt > 2)

        total_obj = util_sum - dup_pen - unit_pen - edge_cost_sum - struct_pen

        # Deterministic tree ID assignment ordered by best seed/member rank
        comp_members: dict[int, list[str]] = collections.defaultdict(list)
        for idx in active_mask:
            comp_members[find(idx)].append(vq_nodes[idx])
        ordered_roots = sorted(
            comp_members,
            key=lambda r: (
                min(mrank.get(b, 9999) for b in comp_members[r]),
                min(sb_order.get(b, 0) for b in comp_members[r]),
            ),
        )
        sb_tree: dict[str, int] = {}
        for tid, r in enumerate(ordered_roots):
            for b in comp_members[r]:
                sb_tree[b] = tid
        return total_obj, chosen_edges, sb_tree, active_trees

    # 5. Budget accounting & decoupled cross-stretch + intra-stretch optimization with 1-swap
    base_len = {m: max(0, text_len(m)) for m in cand_pool}
    cand_pool = [m for m in cand_pool if base_len[m] > 0]
    cand_set = set(cand_pool)
    if not cand_pool:
        return empty

    hdr_cache: dict[str, int] = {}

    def hdr_cost(unit_id: str) -> int:
        if unit_id in hit_units or unit_header_len is None:
            return 0
        if unit_id not in hdr_cache:
            hdr_cache[unit_id] = max(0, unit_header_len(unit_id))
        return hdr_cache[unit_id]

    def subset_char_cost(subset: set[str]) -> int:
        total = sum(base_len[m] for m in subset)
        opened = {space.unit_of[m] for m in subset if space.unit_of[m] not in hit_units}
        total += sum(hdr_cost(u) for u in opened)
        return total

    def optimize_pool(
        pool: Sequence[str],
        initial: set[str],
        budget: int,
        *,
        locked: set[str] | None = None,
    ) -> set[str]:
        fixed = set(locked or ())
        current = set(initial) | fixed
        cur_obj, _, _, _ = evaluate_forest(current)

        # Greedy forward pass by marginal objective per character
        improved = True
        while improved:
            improved = False
            best_cand: str | None = None
            best_density = 0.0
            best_new_obj = cur_obj
            cur_cost = subset_char_cost(current)
            for m in pool:
                if m in current:
                    continue
                trial = current | {m}
                new_cost = subset_char_cost(trial)
                if new_cost > budget:
                    continue
                new_obj, _, _, _ = evaluate_forest(trial)
                gain = new_obj - cur_obj
                if gain > 1e-4:
                    dcost = max(1, new_cost - cur_cost)
                    density = gain / dcost
                    if density > best_density:
                        best_density = density
                        best_cand = m
                        best_new_obj = new_obj
            if best_cand is not None:
                current.add(best_cand)
                cur_obj = best_new_obj
                improved = True

        # Deterministic 1-swap local search (replace x in current\fixed with y in pool\current,
        # or prune any x whose removal strictly improves objective)
        for _ in range(10):
            changed = False
            for x in sorted(current - fixed, key=lambda b: (sb_order.get(b, 0), b)):
                without_x = current - {x}
                obj_wo, _, _, _ = evaluate_forest(without_x)
                if obj_wo > cur_obj + 1e-5:
                    current = without_x
                    cur_obj = obj_wo
                    changed = True
                    break
                best_y: str | None = None
                best_swap_obj = cur_obj
                for y in pool:
                    if y in current:
                        continue
                    trial = without_x | {y}
                    if subset_char_cost(trial) > budget:
                        continue
                    t_obj, _, _, _ = evaluate_forest(trial)
                    if t_obj > best_swap_obj + 1e-4:
                        best_swap_obj = t_obj
                        best_y = y
                if best_y is not None:
                    current = without_x | {best_y}
                    cur_obj = best_swap_obj
                    changed = True
                    break
            if not changed:
                break
        return current

    cross_cands = [m for m in cand_pool if space.unit_of[m] not in hit_units]
    intra_cands = [m for m in cand_pool if space.unit_of[m] in hit_units]

    intra_max_need = sum(base_len[m] for m in intra_cands if node_util.get(m, 0.0) > 0.05)
    cross_budget = max(int(char_budget * cross_share), char_budget - intra_max_need)
    cross_budget = min(char_budget, max(0, cross_budget))

    # Stage A: Dedicated cross-stretch Evidence Forest optimization
    chosen_cross = optimize_pool(cross_cands, set(), cross_budget) if cross_cands else set()
    # Stage B: Intra-stretch completion within remaining budget (preserving chosen_cross)
    chosen_all = optimize_pool(intra_cands, chosen_cross, char_budget, locked=chosen_cross)
    # Stage C: Roll any leftover intra budget back to cross-stretch candidates + joint 1-swap
    if cross_cands and subset_char_cost(chosen_all) < char_budget:
        chosen_all = optimize_pool(cross_cands, chosen_all, char_budget, locked=chosen_all)

    _, final_edges, sb_tree_id, active_trees = evaluate_forest(chosen_all)

    ordered_selected = sorted(
        chosen_all,
        key=lambda m: (
            sb_tree_id.get(m, 9999),
            sb_order.get(m, 0),
            mrank.get(m, 9999),
            m,
        ),
    )
    cross_selected = [m for m in ordered_selected if space.unit_of[m] not in hit_units]
    intra_selected = [m for m in ordered_selected if space.unit_of[m] in hit_units]

    # High-confidence promoted cross-stretch SBs eligible for compact pointed user raw spans
    promoted_candidates = [
        m for m in cross_selected if node_util.get(m, 0.0) >= promote_min_utility
    ]
    promoted_candidates.sort(
        key=lambda m: (-node_util[m], mrank.get(m, 9999), sb_order.get(m, 0), m)
    )
    promoted_raw = promoted_candidates[: max(0, max_promoted)]

    if not ordered_selected:
        return EvidenceForestResult(
            selected=[],
            cross_selected=[],
            intra_selected=[],
            promoted_raw=[],
            forest_edges=(),
            sb_tree_id={},
            candidate_pool_size=len(cand_set),
            active_trees=0,
        )

    return EvidenceForestResult(
        selected=ordered_selected,
        cross_selected=cross_selected,
        intra_selected=intra_selected,
        promoted_raw=promoted_raw,
        forest_edges=tuple(final_edges),
        sb_tree_id=sb_tree_id,
        candidate_pool_size=len(cand_set),
        active_trees=active_trees,
    )


def select_skeleton(
    space: TwoScaleSpace,
    ranked: Sequence[str],
    found: set[str],
    text_len: Callable[[str], int],
    sb_order: Mapping[str, int],
    *,
    char_budget: int,
    tree_seeds: int = 2,
    fine_seeds: int = 5,
    backfill_ranked: bool = False,
    hit_units_first: bool = True,
    unit_header_len: Callable[[str], int] | None = None,
    relevance: Callable[[str], float] | None = None,
    mode: str = "legacy",
    cross_share: float = 0.60,
) -> list[str]:
    """Select compact skeleton steps (`select_evidence_forest` powers `mode='forest'`)."""
    if char_budget <= 0 or not ranked:
        return []
    if mode == "forest" and not backfill_ranked:
        res = select_evidence_forest(
            space,
            ranked,
            found,
            text_len,
            sb_order,
            char_budget=char_budget,
            cross_share=cross_share,
            unit_header_len=unit_header_len,
            relevance=relevance,
        )
        return res.selected

    # Legacy static TwoScaleSpace selector preserved for explicit ablation (`mode='legacy'`)
    mrank = {b: i for i, b in enumerate(ranked)}
    found_ranked = [b for b in ranked if b in found]
    hit_units = {space.unit_of[b] for b in found if b in space.unit_of}
    hit_trees = list(
        dict.fromkeys(
            tid
            for b in found_ranked[:tree_seeds]
            if (tid := space.tree_of_sb(b)) is not None
        )
    )
    fine_nbrs = {v for u in found_ranked[:fine_seeds] for v in space.sb_adj.get(u, ())}
    top_units = {space.unit_of[b] for b in found_ranked[:fine_seeds] if b in space.unit_of}

    cands_list: list[str] = []
    seen_c: set[str] = set(found)
    if hit_units_first:
        for b in ranked:
            if b not in found:
                continue
            u = space.unit_of.get(b)
            if u is None:
                continue
            for m in space.unit_members.get(u, ()):
                if m not in seen_c:
                    cands_list.append(m)
                    seen_c.add(m)
    for tc in hit_trees:
        for m in space.tree_members.get(tc, ()):
            if m not in seen_c:
                cands_list.append(m)
                seen_c.add(m)
    for m in fine_nbrs:
        if m not in seen_c:
            cands_list.append(m)
            seen_c.add(m)

    def sort_key(m: str) -> tuple:
        u = space.unit_of.get(m)
        in_hit = 0 if (hit_units_first and u in hit_units) else 1
        in_near = 0 if (m in fine_nbrs or u in top_units) else 1
        rel = -relevance(m) if relevance is not None else 0.0
        return (in_hit, in_near, rel, mrank.get(m, len(ranked) + 100), sb_order.get(m, 0))

    cands_list.sort(key=sort_key)
    pool = cands_list
    if backfill_ranked:
        pool = cands_list + [b for b in ranked if b not in seen_c]

    chosen: list[str] = []
    used = 0
    opened_units = set(hit_units)
    for b in pool:
        cost = text_len(b)
        if cost <= 0:
            continue
        u = space.unit_of.get(b)
        hdr = 0
        if unit_header_len is not None and u is not None and u not in opened_units:
            hdr = max(0, unit_header_len(u))
        total_cost = cost + hdr
        if used + total_cost > char_budget:
            if hdr > 0:
                continue
            break
        chosen.append(b)
        used += total_cost
        if u is not None:
            opened_units.add(u)
    return chosen


@dataclass(frozen=True, slots=True)
class LogicBridgeCandidate:
    """Cross-domain structural resonance between two SBs in dual-subspace coordinates."""

    left_id: str
    right_id: str
    logic_sim: float
    matter_sim: float
    separation_gain: float


MAX_DISCOVER_NODES = 512


def cross_domain_logic_pairs(
    matter_vecs: Mapping[str, Sequence[float] | np.ndarray],
    logic_vecs: Mapping[str, Sequence[float] | np.ndarray],
    *,
    unit_of: Mapping[str, str] | None = None,
    sb_order: Mapping[str, int] | None = None,
    min_logic_sim: float = 0.40,
    max_matter_sim: float = 0.58,
    top_k: int = 20,
    max_nodes: int = MAX_DISCOVER_NODES,
) -> list[LogicBridgeCandidate]:
    """Find SB pairs with strong alignment in V_logic yet distinct surface domains in V_matter."""
    ids = sorted(i for i in logic_vecs if i in matter_vecs)
    if max_nodes > 0 and len(ids) > max_nodes:
        if sb_order is not None:
            ids = sorted(ids, key=lambda i: (sb_order.get(i, 0), i))[-max_nodes:]
        else:
            ids = ids[-max_nodes:]
        ids.sort()
    if len(ids) < 2 or top_k < 1:
        return []

    def _norm_mat(source: Mapping[str, Sequence[float] | np.ndarray]) -> np.ndarray:
        mat = np.stack([np.asarray(source[i], dtype=np.float32) for i in ids], axis=0)
        norms = np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-12)
        return mat / norms

    l_mat = _norm_mat(logic_vecs)
    m_mat = _norm_mat(matter_vecs)
    l_sim = l_mat @ l_mat.T
    m_sim = m_mat @ m_mat.T

    mask = np.triu((l_sim >= min_logic_sim) & (m_sim <= max_matter_sim), k=1)
    ii, jj = np.nonzero(mask)
    cands: list[LogicBridgeCandidate] = []
    for i_idx, j_idx in zip(ii.tolist(), jj.tolist(), strict=True):
        ua = unit_of.get(ids[i_idx], "") if unit_of is not None else ""
        if ua and unit_of is not None and ua == unit_of.get(ids[j_idx], ""):
            continue
        ls = float(l_sim[i_idx, j_idx])
        ms = float(m_sim[i_idx, j_idx])
        cands.append(
            LogicBridgeCandidate(
                left_id=ids[i_idx],
                right_id=ids[j_idx],
                logic_sim=ls,
                matter_sim=ms,
                separation_gain=ls - ms,
            )
        )
    cands.sort(key=lambda c: (-c.logic_sim, -c.separation_gain, c.left_id, c.right_id))
    return cands[:top_k]
