"""Bilingual Epistemic Stance, 1-Level Deadline Parser, Dual-Axis Evolution & Path B Gates.

Strictly honors `docs/LCE_FROZEN.md` (§3, §4, §4.1) and `docs/LCE_DESIGN.md` (§3.1, §4.5, §4.8):
- 1-level content deadline parsing anchored to message `occurred_at` (never invents a 3rd time
  axis and never drills into nested embedded relative times like "三年前我说十年前去过冰岛").
- Explicit caller/compiler/`inline_proposal` annotations always take precedence over deterministic
  classification; legacy stores backfill idempotently without modifying canonical truth tables.
- Separates `STATE_CHANGE` (world/decision changed; prior state valid historically) from
  `CORRECTION_RETRACTION` (prior claim misstated/falsified; retracted at `as_of >= src.known_at`).
- Enforces Path B evidence eligibility for `discover_sleep_inspirations()` and
  `cognition_compiler` while keeping terminator fields 100% memory-side (0 leakage to QA readout).
"""

from __future__ import annotations

import calendar
import re
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from mr_mem.memory.semantic_contracts import EpistemicStatus, TemporalScope

from ._utils import parse_epoch, utc_now_iso
from .contract import CompiledSB
from .engine import StoredSB, TrueSpanStore
from .epistemic_store import (
    EvolutionEdgeRecord,
    EvolutionKind,
    SBEpistemicRecord,
    SettleRecord,
    SQLiteEpistemicStore,
    StretchEpistemicVerdict,
    TerminatorSide,
    parse_epistemic_status,
    parse_evolution_kind,
    parse_temporal_scope,
)
from .segmenter import Span

EXPLICIT_ADD_EPISTEMIC_KEYS: tuple[str, ...] = (
    "epistemic_status",
    "temporal_scope",
    "happened",
    "stated_deadline_iso",
    "settles",
    "evolution_kind",
    "update_kind",
)

# ---------------------------------------------------------------------------
# Deterministic Bilingual Classification Patterns
# ---------------------------------------------------------------------------

_NESTED_SPEECH_TIME_RE = re.compile(
    r"(?:(?:[一二两三四五六七八九十\d]+\s*(?:年前|个月前|周前|天前|小时前))\s*[^。；;\n]{0,16}"
    r"(?:说过|提到过|讲过|写过|说)\s*[^。；;\n]{0,20}(?:年前|个月前|周前|天前|明[天早晚]|后天|下周|下个月|月底)"
    r"|\b\d+\s+(?:years?|months?|weeks?|days?)\s+ago\b[^.;\n]{0,30}\b(?:said|mentioned|told)\b"
    r"[^.;\n]{0,30}\b(?:\d+\s+(?:years?|months?|weeks?|days?)\s+(?:ago|earlier|before)|tomorrow|next\s+(?:week|month))\b)",
    re.IGNORECASE,
)

_COUNTERFACTUAL_RE = re.compile(
    r"(?:如果当初|要是当初|假如当初|要是当时|假如当时|早知道当初|若当初|反事实"
    r"|\b(?:counterfactual|would\s+have\s+(?:been|failed|worked|avoided)|"
    r"had\s+(?:we|i|they)\s+(?:not\s+)?\w+ed|if\s+only\s+(?:we|i)\s+had)\b)",
    re.IGNORECASE,
)

_REPORTED_CUE_RE = re.compile(
    r"(?:原文转贴|外部转贴|转贴如下|需求文档原文|提示词原文|摘录自|别人说|据称|据说|引用外部"
    r"|\b(?:pasted\s+(?:spec|prompt|excerpt|article)|quoted\s+from|according\s+to\s+(?:the\s+)?(?:doc|article|report)|"
    r"external\s+(?:prompt|spec|quote)|reported\s+that)\b)",
    re.IGNORECASE,
)

_HYPOTHETICAL_RE = re.compile(
    r"(?:假设性|纯假设|假定|猜想|设想|疑似|待验证|尚待验证|未经验证|未证实|推测可能"
    r"|\b(?:hypothetical(?:ly)?|unverified\s+hypothesis|speculat(?:e|ion|ive)|what\s+if\s+we|suppose\s+we)\b)",
    re.IGNORECASE,
)

_UNCERTAIN_RE = re.compile(
    r"(?:不确定|不清楚|说不准|没把握|存疑|待确认|尚不明确|可能吧|大概吧"
    r"|\b(?:uncertain|unsure|not\s+sure|tbd|to\s+be\s+confirmed|unclear\s+whether)\b)",
    re.IGNORECASE,
)

_PLANNED_OR_OPEN_RE = re.compile(
    r"(?:计划|打算|准备|安排|约了|排期|待办|草案|提案|提议|尚未开发|尚未落地|尚未实施|未落地|未实施|"
    r"还未执行|还没做|想买|想去|想要|希望(?:去|买|做)|准备明天|明天去|后天去|下周去|下周做|正在跑|正在推进|进行中|尚在进行|"
    r"(?:明[天早晚]|后天|今晚|今天下午|下周|月底)[^。；;\n]{0,14}(?:去|吃|见|开会|飞|赶|做|发|上线|发布|提交|聊|面)|"
    r"\b(?:proposed|proposal|draft\s+(?:adr|rfc|spec|plan)|adr\s+draft|rfc\s+draft|"
    r"plan(?:ning)?\s+to|intend(?:ing)?\s+to|want\s+to\s+(?:buy|go|visit|build|try)|"
    r"going\s+to|scheduled\s+(?:for|to)|todo|in\s+progress|"
    r"not\s+yet\s+(?:implemented|executed|deployed|verified)|"
    r"will\s+(?:implement|migrate|build|deploy|run|catch|fly|meet))\b)",
    re.IGNORECASE,
)

_EXECUTED_OR_COMPLETED_RE = re.compile(
    r"(?:已完成|已落地|已上线|已合并|已执行|已修复|已解决|已验证|已跑通|已部署|已发布|已通过|"
    r"实测(?:发现|显示|结果|通过|验证)|跑通了|上线了|合并了|修好了|发生了|报错|崩溃|失败了|"
    r"没赶上|取消了|放弃了|不买了|决定(?:采用|定为|锁死|确立|立规矩|切换|回滚|改为|改用|停用)|"
    r"\b(?:completed|finished|shipped|merged|deployed|implemented|executed|verified|"
    r"empirically\s+(?:confirmed|observed|tested)|observed|crashed|failed|fixed|resolved|"
    r"missed\s+(?:the\s+)?flight|cancelled|canceled|decided\s+(?:to\s+adopt|not\s+to)|"
    r"locked\s+in|switched\s+to|rolled\s+back)\b)",
    re.IGNORECASE,
)

_UNEXECUTED_EXPLICIT_NEG_RE = re.compile(
    r"(?:尚未(?:开发|落地|实施|执行|验证|上线|完成)|还未(?:开发|落地|实施|执行|完成)|"
    r"还没(?:开始|落地|实施|执行|做完|完成)|仅(?:为)?(?:提案|草案|设想)|未(?:实际)?(?:执行|实施)|"
    r"仍为\s*PROPOSED|不代表实现|"
    r"\b(?:not\s+yet\s+(?:implemented|executed|deployed|verified|run|completed)|"
    r"still\s+proposed|unimplemented|unexecuted|proposal\s+only|draft\s+only)\b)",
    re.IGNORECASE,
)

_ONGOING_UNRESOLVED_RE = re.compile(
    r"(?:尚未修复|还没修复|未修复|还没定位|未定位|还在排查|正在排查|尚未解决|未解决|仍卡在|"
    r"\b(?:still\s+investigating|not\s+yet\s+(?:fixed|resolved|root-caused)|unresolved\s+bug)\b)",
    re.IGNORECASE,
)

_CORRECTION_STRONG_RE = re.compile(
    r"(?:正式订正|订正|更正|纠正|勘误|记错了|说错了|写错了|搞错了|弄错了|"
    r"路径错了|路径有误|目录错了|目录有误|找错目录|找错路径|走错路径|地址错了|"
    r"之前说错|之前记错|原记录有误|原文有误|先前说法有误|其实不是|并非真实|撤回原说法|"
    r"从来没|压根没|证伪原|推翻原结论|假阳性记录|数据造假|"
    r"\b(?:correction|corrected|retract(?:ed|ion)?|misstated|misrecorded|misreported|"
    r"wrong\s+(?:path|dir|directory|file)|incorrect\s+(?:path|dir|directory)|"
    r"mistakenly\s+(?:said|recorded|stated|logged)|wrongly\s+(?:said|recorded|stated)|"
    r"erroneous(?:ly)?|typo\s+in\s+prior|actually\s+(?:it\s+was|never|not)|"
    r"falsified\s+prior\s+claim|debunked)\b)",
    re.IGNORECASE,
)

_STATE_CHANGE_STRONG_RE = re.compile(
    r"(?:改成|改为|换成|改用|切换(?:到|为|回)|升级(?:到|为|成)|迁移(?:到|至)|回滚(?:到|至)|"
    r"延期(?:到|至)|改签|没赶上|取消了|搬(?:到|去|家)|离职|入职|暂停|恢复|解冻|临时冻结|"
    r"弃用|不再使用|调高(?:到|为)|调低(?:到|为)|扩容|缩容|"
    r"\b(?:switched\s+to|changed\s+to|moved\s+to|migrated\s+to|upgraded\s+to|"
    r"rolled\s+back|rescheduled|postponed|missed\s+(?:the\s+)?flight|cancelled|canceled|"
    r"deprecated|replaced\s+with|bumped\s+to|lowered\s+to|paused|resumed)\b)",
    re.IGNORECASE,
)

_SETTLE_OUTCOME_RE = re.compile(
    r"(?:已完成|完成(?:修复|验证|迁移|改造|开发|上线|测试)|验证通过|修复完成|已落地|已合并|已上线|已执行|已修复|已解决|已通过|搞定了|做完了|落地了|"
    r"没赶上|赶上了|改签了|取消了|不买了|放弃了|不去了|结果(?:是|为)|实测(?:通过|失败|结果)|"
    r"\b(?:completed|done|finished|shipped|merged|executed|resolved|fixed|"
    r"caught\s+the\s+flight|missed\s+(?:the\s+)?flight|cancelled|canceled|"
    r"decided\s+not\s+to|abandoned|outcome)\b)",
    re.IGNORECASE,
)

_SETTLE_CANCELLED_RE = re.compile(
    r"(?:没赶上|取消了|不买了|放弃了|不去了|改签了|推迟了|作废了|误报|假警报|"
    r"\b(?:missed\s+(?:the\s+)?flight|cancelled|canceled|decided\s+not\s+to|abandoned|false\s+alarm)\b)",
    re.IGNORECASE,
)
_EXPLICIT_EPISTEMIC_FIELD_KEYS = ("epistemic_status", "temporal_scope", "happened", "stated_deadline_iso")
_ISO_DEADLINE_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})(?:[ T](\d{2}):(\d{2}))?\b")
_ZH_FULL_DATE_RE = re.compile(
    r"(?:(\d{4})\s*年\s*)?(\d{1,2})\s*月\s*(\d{1,2})\s*[日号](?:\s*(\d{1,2})[:：](\d{2}))?"
)
_ZH_WEEKDAY_MAP = {"一": 0, "二": 1, "三": 2, "四": 3, "五": 4, "六": 5, "日": 6, "天": 6}
_EN_WEEKDAY_MAP = {
    "monday": 0,
    "tuesday": 1,
    "wednesday": 2,
    "thursday": 3,
    "friday": 4,
    "saturday": 5,
    "sunday": 6,
}


def _parse_utc_dt(ts: str | None) -> datetime | None:
    ep = parse_epoch(ts)
    if ep is None:
        return None
    return datetime.fromtimestamp(ep, tz=UTC)


def _fmt_iso_utc(dt: datetime) -> str:
    return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _extract_explicit_date_candidates(
    text: str, anchor_dt: datetime | None
) -> list[datetime]:
    out: list[datetime] = []
    for m in _ISO_DEADLINE_RE.finditer(text):
        y, mo, d, hh, mm = m.groups()
        try:
            if hh is None:
                out.append(datetime(int(y), int(mo), int(d), 23, 59, 59, tzinfo=UTC))
            else:
                out.append(datetime(int(y), int(mo), int(d), int(hh), int(mm), 0, tzinfo=UTC))
        except ValueError:
            continue
    for m in _ZH_FULL_DATE_RE.finditer(text):
        y_s, mo_s, d_s, hh, mm = m.groups()
        if y_s is None and anchor_dt is None:
            continue
        year = int(y_s) if y_s else (anchor_dt.year if anchor_dt else 0)
        try:
            if hh is None:
                cand = datetime(year, int(mo_s), int(d_s), 23, 59, 59, tzinfo=UTC)
            else:
                cand = datetime(year, int(mo_s), int(d_s), int(hh), int(mm), 0, tzinfo=UTC)
            # If month/day lacked a year and already passed > 180d ago, roll to next year
            if y_s is None and anchor_dt is not None and (anchor_dt - cand).days > 180:
                cand = cand.replace(year=year + 1)
            out.append(cand)
        except ValueError:
            continue
    return out


def _apply_optional_clock(base_day: datetime, text: str) -> datetime:
    m = re.search(r"(?<!\d)([01]?\d|2[0-3])[:：]([0-5]\d)(?!\d)", text)
    if not m:
        return base_day
    return base_day.replace(hour=int(m.group(1)), minute=int(m.group(2)), second=0, microsecond=0)


def _extract_relative_future_deadline(text: str, anchor_dt: datetime) -> datetime | None:
    """Resolve 1-level relative future plan deadlines strictly anchored to message time."""
    day_end = anchor_dt.replace(hour=23, minute=59, second=59, microsecond=0)
    low = text.lower()
    if re.search(r"后天|\bday\s+after\s+tomorrow\b", low):
        return _apply_optional_clock(day_end + timedelta(days=2), text)
    if re.search(r"明天|明早|明晚|\btomorrow\b", low):
        return _apply_optional_clock(day_end + timedelta(days=1), text)
    if re.search(r"今晚|今天下午|今天晚上|今日内|\btonight\b|\bthis\s+(?:afternoon|evening)\b", low):
        return _apply_optional_clock(day_end, text)

    m_zh_wk = re.search(r"(本|这|下)周([一二三四五六日天])", text)
    if m_zh_wk:
        is_next = m_zh_wk.group(1) == "下"
        target_wd = _ZH_WEEKDAY_MAP[m_zh_wk.group(2)]
        delta = target_wd - anchor_dt.weekday()
        if is_next:
            delta += 7
        elif delta < 0:
            delta += 7
        return day_end + timedelta(days=delta)

    m_en_wk = re.search(
        r"\b(this|next)\s+(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", low
    )
    if m_en_wk:
        is_next = m_en_wk.group(1) == "next"
        target_wd = _EN_WEEKDAY_MAP[m_en_wk.group(2)]
        delta = target_wd - anchor_dt.weekday()
        if is_next:
            delta += 7
        elif delta < 0:
            delta += 7
        return day_end + timedelta(days=delta)

    if re.search(r"下周|\bnext\s+week\b", low):
        days_to_next_sun = (6 - anchor_dt.weekday()) + 7
        return day_end + timedelta(days=days_to_next_sun)
    if re.search(r"月底|本月底|\bend\s+of\s+(?:the\s+)?month\b", low):
        last_d = calendar.monthrange(anchor_dt.year, anchor_dt.month)[1]
        return day_end.replace(day=last_d)
    return None


def extract_stated_deadline_iso(
    text: str, anchor_timestamp: str | None, *, is_future_plan: bool = True, tz_minutes: int = 0
) -> str | None:
    """1-level content deadline parser (`LCE_FROZEN.md` §4), storing canonical UTC `Z`."""
    if not is_future_plan or not (text or "").strip() or _NESTED_SPEECH_TIME_RE.search(text):
        return None
    tz_delta = timedelta(minutes=int(tz_minutes))
    anchor_utc = _parse_utc_dt(anchor_timestamp)
    anchor_local = (anchor_utc + tz_delta) if anchor_utc is not None else None
    explicit_dates = _extract_explicit_date_candidates(text, anchor_local)
    if explicit_dates:
        if anchor_local is not None:
            anchor_floor = anchor_local.replace(hour=0, minute=0, second=0, microsecond=0)
            future_dates = [d for d in explicit_dates if d >= anchor_floor]
            return _fmt_iso_utc(max(future_dates) - tz_delta) if future_dates else None
        return _fmt_iso_utc(max(explicit_dates) - tz_delta)
    if anchor_local is None:
        return None
    rel_dt = _extract_relative_future_deadline(text, anchor_local)
    return _fmt_iso_utc(rel_dt - tz_delta) if rel_dt is not None else None


def _collect_bound_spans(blk: StoredSB, store: TrueSpanStore) -> list[Span]:
    return [store.span_by_id[sid] for sid in blk.spans if sid in store.span_by_id]


def _infer_scope(
    status: EpistemicStatus, combined: str, *, standing: bool, ongoing_unresolved: bool
) -> TemporalScope:
    if status is EpistemicStatus.COUNTERFACTUAL:
        return TemporalScope.PAST
    if ongoing_unresolved or status in (EpistemicStatus.HYPOTHETICAL, EpistemicStatus.UNCERTAIN):
        return TemporalScope.CURRENT
    if status is EpistemicStatus.PLANNED:
        return (
            TemporalScope.CURRENT
            if re.search(r"正在|进行中|\bin\s+progress\b", combined, re.IGNORECASE)
            else TemporalScope.FUTURE
        )
    if status is EpistemicStatus.REPORTED:
        return TemporalScope.UNKNOWN
    return TemporalScope.ATEMPORAL if standing else TemporalScope.PAST


def _infer_status_and_scope(
    blk: StoredSB, combined: str, user_spans: Sequence[Span], *,
    parsed_status: EpistemicStatus | None, parsed_scope: TemporalScope | None,
    explicit_happened: bool | None,
) -> tuple[EpistemicStatus, TemporalScope, bool]:
    all_pasted = bool(user_spans) and all(sp.source_kind == "pasted_external" for sp in user_spans)
    unexec = bool(_UNEXECUTED_EXPLICIT_NEG_RE.search(combined))
    has_exec = bool(_EXECUTED_OR_COMPLETED_RE.search(combined)) and not unexec
    if parsed_status is not None:
        status = parsed_status
    elif unexec:
        status = EpistemicStatus.PLANNED
    elif all_pasted or (_REPORTED_CUE_RE.search(combined) and not has_exec):
        status = EpistemicStatus.REPORTED
    elif _COUNTERFACTUAL_RE.search(combined):
        status = EpistemicStatus.COUNTERFACTUAL
    elif _HYPOTHETICAL_RE.search(combined) and not has_exec:
        status = EpistemicStatus.HYPOTHETICAL
    elif _UNCERTAIN_RE.search(combined) and not has_exec:
        status = EpistemicStatus.UNCERTAIN
    elif bool(_PLANNED_OR_OPEN_RE.search(combined)) and not has_exec and not blk.standing:
        status = EpistemicStatus.PLANNED
    else:
        status = EpistemicStatus.ASSERTED

    ongoing = bool(_ONGOING_UNRESOLVED_RE.search(combined)) and not re.search(
        r"已修复|已解决|修好了|已跑通|已验证|\b(?:fixed|resolved|verified)\b", combined, re.IGNORECASE
    )
    said_happened = (
        bool(explicit_happened)
        if explicit_happened is not None
        else (status is EpistemicStatus.ASSERTED and not ongoing)
    )
    t_scope = (
        parsed_scope
        if parsed_scope is not None
        else _infer_scope(status, combined, standing=blk.standing, ongoing_unresolved=ongoing)
    )
    return status, t_scope, said_happened


def classify_sb_epistemic(
    blk: StoredSB,
    *,
    spans: Sequence[Span] = (),
    explicit_status: str | EpistemicStatus | None = None,
    explicit_temporal_scope: str | TemporalScope | None = None,
    explicit_happened: bool | None = None,
    explicit_deadline_iso: str | None = None,
    source_origin: str | None = None,
) -> SBEpistemicRecord:
    """Classify one SB's memory-side `EpistemicStatus`, `TemporalScope`, `said_happened`, and deadline."""
    known_at = str(blk.timestamp or "").strip()
    user_spans = [sp for sp in spans if sp.role == "user"]
    combined = " ".join(
        part
        for part in (blk.text, *(sp.full_text for sp in user_spans[:4]))
        if part and part.strip()
    )
    parsed_status = parse_epistemic_status(explicit_status)
    parsed_scope = parse_temporal_scope(explicit_temporal_scope)
    has_explicit = any(
        x is not None
        for x in (parsed_status, parsed_scope, explicit_happened, explicit_deadline_iso)
    )
    eff_origin = source_origin or ("explicit" if has_explicit else "classifier")
    status, t_scope, said_happened = _infer_status_and_scope(
        blk,
        combined,
        user_spans,
        parsed_status=parsed_status,
        parsed_scope=parsed_scope,
        explicit_happened=explicit_happened,
    )
    if explicit_deadline_iso is not None and str(explicit_deadline_iso).strip():
        deadline_iso: str | None = str(explicit_deadline_iso).strip()
    else:
        deadline_iso = extract_stated_deadline_iso(
            combined,
            known_at,
            is_future_plan=(
                not said_happened
                and status in (EpistemicStatus.PLANNED, EpistemicStatus.UNCERTAIN)
            ),
        )
    return SBEpistemicRecord(
        global_id=blk.global_id,
        epistemic_status=status,
        temporal_scope=t_scope,
        said_happened=said_happened,
        stated_deadline_iso=deadline_iso,
        source_origin=eff_origin,
        known_at=known_at,
        updated_at=utc_now_iso(),
    )


def classify_evolution_kind(
    src_blk: StoredSB,
    dst_blk: StoredSB | None,
    *,
    src_spans: Sequence[Span] = (),
    explicit_kind: str | EvolutionKind | None = None,
) -> tuple[EvolutionKind, str]:
    """Classify an `updates` edge (`src_blk -> dst_blk`) into `STATE_CHANGE` vs `CORRECTION_RETRACTION`."""
    parsed = parse_evolution_kind(explicit_kind)
    if parsed is not None:
        return parsed, "explicit"

    user_texts = [sp.full_text[:320] for sp in src_spans if sp.role == "user"][:3]
    summary_text = src_blk.text or ""
    corr_match = _CORRECTION_STRONG_RE.search(summary_text)
    if corr_match is None and user_texts:
        corr_match = _CORRECTION_STRONG_RE.search(" ".join(user_texts))
    combined = " ".join(p for p in (summary_text, *user_texts) if p and p.strip())
    state_match = _STATE_CHANGE_STRONG_RE.search(combined)

    if corr_match:
        return EvolutionKind.CORRECTION_RETRACTION, f"cue:{corr_match.group(0)[:32]}"
    if state_match:
        return EvolutionKind.STATE_CHANGE, f"cue:{state_match.group(0)[:32]}"

    # If src strictly post-dates dst on occurred_at/timestamp without retraction cue -> STATE_CHANGE
    if dst_blk is not None:
        src_ep = parse_epoch(src_blk.occurred_at_hint or src_blk.timestamp)
        dst_ep = parse_epoch(dst_blk.occurred_at_hint or dst_blk.timestamp)
        if src_ep is not None and dst_ep is not None and src_ep > dst_ep:
            return EvolutionKind.STATE_CHANGE, "temporal_progression"
    return EvolutionKind.UNSPECIFIED, "default_conservative"


def _extract_item_hints(
    payload: Mapping[str, Any] | None,
    inline_proposal: Any,
    touched_ids: Sequence[str],
    compiled_sbs: Sequence[CompiledSB],
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Extract optional explicit epistemic/evolution hints from `payload` and `inline_proposal`."""
    global_hint: dict[str, Any] = {}
    if isinstance(payload, Mapping):
        for k in EXPLICIT_ADD_EPISTEMIC_KEYS:
            if payload.get(k) is not None:
                global_hint[k] = payload.get(k)
        if "evolution_kind" not in global_hint and "update_kind" in global_hint:
            global_hint["evolution_kind"] = global_hint["update_kind"]

    per_sb: dict[str, dict[str, Any]] = {}
    raw_items: list[Any] = []
    if isinstance(inline_proposal, Mapping) and isinstance(inline_proposal.get("items"), list):
        raw_items = list(inline_proposal["items"])
    if raw_items:
        # Map non-noop/skip proposal items positionally onto touched_ids when lengths align
        active_items = [
            it
            for it in raw_items
            if isinstance(it, Mapping)
            and str(it.get("action") or "new").strip().lower() not in ("noop", "skip")
        ]
        for idx, gid in enumerate(touched_ids):
            if idx >= len(active_items):
                break
            it = active_items[idx]
            h = {k: it[k] for k in EXPLICIT_ADD_EPISTEMIC_KEYS if it.get(k) is not None}
            if "evolution_kind" not in h and "update_kind" in h:
                h["evolution_kind"] = h["update_kind"]
            if h:
                per_sb[gid] = h
    del compiled_sbs
    return per_sb, global_hint


def _extract_auto_settles_for_sb(
    blk: StoredSB, rec: SBEpistemicRecord, store: TrueSpanStore, epistemic_store: SQLiteEpistemicStore,
    *, explicit_settles: Sequence[str] = (), src_spans: Sequence[Span] = (),
    origin: str = "classifier", allowed_sb_ids: set[str] | frozenset[str] | None = None,
) -> list[SettleRecord]:
    out: list[SettleRecord] = []
    settled_at = str(blk.timestamp or utc_now_iso())
    seen: set[str] = set()
    combined = " ".join(p for p in (blk.text, *(sp.full_text for sp in src_spans if sp.role == "user")) if p)
    outcome = "cancelled_or_negated" if _SETTLE_CANCELLED_RE.search(combined) else "executed"

    for tid in explicit_settles:
        t_clean = str(tid or "").strip()
        if (
            t_clean and t_clean != blk.global_id and t_clean in store.block_by_id
            and t_clean not in seen and (allowed_sb_ids is None or t_clean in allowed_sb_ids)
        ):
            seen.add(t_clean)
            out.append(SettleRecord(t_clean, blk.global_id, settled_at, "explicit" if origin != "inline_proposal" else "inline_proposal", outcome))

    if not (rec.said_happened and rec.epistemic_status is EpistemicStatus.ASSERTED) or not _SETTLE_OUTCOME_RE.search(combined):
        return out

    for target_id in (*blk.updates, *blk.after):
        if target_id in seen or target_id == blk.global_id or target_id not in store.block_by_id:
            continue
        if allowed_sb_ids is not None and target_id not in allowed_sb_ids:
            continue
        prior = epistemic_store.get_epistemic(target_id)
        if prior is not None and not prior.said_happened:
            seen.add(target_id)
            out.append(SettleRecord(target_id, blk.global_id, settled_at, "classifier", outcome))
    return out


def has_explicit_epistemic_payload(payload: Mapping[str, Any] | None) -> bool:
    if not isinstance(payload, Mapping):
        return False
    return any(payload.get(k) is not None for k in EXPLICIT_ADD_EPISTEMIC_KEYS)


def add_epistemic_keys_to_window_canon(
    canon_obj: dict[str, Any], payload: Mapping[str, Any] | None
) -> None:
    """Include explicit Slice-1 epistemic/evolution keys in `window_sha256` ONLY when present."""
    if not isinstance(payload, Mapping):
        return
    for k in EXPLICIT_ADD_EPISTEMIC_KEYS:
        val = payload.get(k)
        if val is not None:
            canon_obj[k] = sorted(set(val)) if isinstance(val, list) else val


def record_window_epistemic_and_evolution(
    store: TrueSpanStore, epistemic_store: SQLiteEpistemicStore, *,
    touched_ids: Sequence[str], compiled_sbs: Sequence[CompiledSB] = (),
    payload: Mapping[str, Any] | None = None, inline_proposal: Any = None,
    allowed_sb_ids: set[str] | frozenset[str] | None = None,
) -> dict[str, int]:
    """Persist epistemic states, settles, and dual-axis evolution edges for a committed window."""
    if not touched_ids:
        return {"epistemic_written": 0, "settles_written": 0, "evolution_written": 0}
    per_sb_hints, global_hint = _extract_item_hints(payload, inline_proposal, touched_ids, compiled_sbs)
    scope_allowed = (set(allowed_sb_ids) | set(touched_ids)) if allowed_sb_ids is not None else None
    ep_recs, settle_recs, evo_recs = [], [], []

    for gid in touched_ids:
        blk = store.block_by_id.get(gid)
        if blk is None:
            continue
        spans = _collect_bound_spans(blk, store)
        hint = {**global_hint, **per_sb_hints.get(gid, {})}
        has_inline_ep = any(per_sb_hints.get(gid, {}).get(k) is not None for k in _EXPLICIT_EPISTEMIC_FIELD_KEYS)
        has_global_ep = any(global_hint.get(k) is not None for k in _EXPLICIT_EPISTEMIC_FIELD_KEYS)
        ep_origin = "inline_proposal" if has_inline_ep else ("explicit" if has_global_ep else "classifier")
        origin = "inline_proposal" if gid in per_sb_hints else ("explicit" if global_hint else "classifier")
        rec = classify_sb_epistemic(
            blk, spans=spans, explicit_status=hint.get("epistemic_status"),
            explicit_temporal_scope=hint.get("temporal_scope"),
            explicit_happened=hint.get("happened"), explicit_deadline_iso=hint.get("stated_deadline_iso"),
            source_origin=ep_origin,
        )
        ep_recs.append(rec)

        raw_settles = hint.get("settles") or ()
        explicit_settles = [str(x).strip() for x in raw_settles if str(x).strip()] if isinstance(raw_settles, (list, tuple)) else []
        settle_recs.extend(
            _extract_auto_settles_for_sb(
                blk, rec, store, epistemic_store, explicit_settles=explicit_settles,
                src_spans=spans, origin=origin, allowed_sb_ids=scope_allowed,
            )
        )

        explicit_evo = hint.get("evolution_kind")
        for dst_id in blk.updates:
            if dst_id == gid or (scope_allowed is not None and dst_id not in scope_allowed):
                continue
            dst_blk = store.block_by_id.get(dst_id)
            kind, rationale = classify_evolution_kind(blk, dst_blk, src_spans=spans, explicit_kind=explicit_evo)
            evo_recs.append(EvolutionEdgeRecord(gid, dst_id, kind, rationale, origin if explicit_evo is not None else "classifier", str(blk.timestamp or "")))

    ep_n = epistemic_store.upsert_epistemic(ep_recs, preserve_explicit=True)
    st_n = epistemic_store.record_settles(settle_recs)
    ev_n = epistemic_store.upsert_evolution_edges(evo_recs, preserve_explicit=True)
    return {"epistemic_written": ep_n, "settles_written": st_n, "evolution_written": ev_n}


def ensure_store_epistemic_backfilled(
    store: TrueSpanStore,
    epistemic_store: SQLiteEpistemicStore,
) -> int:
    """Idempotently backfill pre-Slice-1 canonical SBs and `updates` edges without clobbering explicit rows."""
    existing_ep = epistemic_store.load_all_epistemic()
    existing_evo = {(e.src_id, e.dst_id) for e in epistemic_store.load_all_evolution_edges()}

    new_ep: list[SBEpistemicRecord] = []
    for blk in store.blocks:
        if blk.global_id in existing_ep:
            continue
        spans = _collect_bound_spans(blk, store)
        rec = classify_sb_epistemic(blk, spans=spans, source_origin="backfill")
        new_ep.append(rec)
    if new_ep:
        epistemic_store.upsert_epistemic(new_ep, preserve_explicit=True)

    new_evo: list[EvolutionEdgeRecord] = []
    new_settles: list[SettleRecord] = []
    all_ep = epistemic_store.load_all_epistemic() if new_ep else existing_ep
    for blk in store.blocks:
        spans = _collect_bound_spans(blk, store)
        ep_rec = all_ep.get(blk.global_id)
        for dst_id in blk.updates:
            if dst_id == blk.global_id or (blk.global_id, dst_id) in existing_evo:
                continue
            kind, rationale = classify_evolution_kind(
                blk, store.block_by_id.get(dst_id), src_spans=spans
            )
            new_evo.append(
                EvolutionEdgeRecord(
                    blk.global_id, dst_id, kind, rationale, "backfill", str(blk.timestamp or "")
                )
            )
        if ep_rec is not None and (blk.updates or blk.after):
            new_settles.extend(
                _extract_auto_settles_for_sb(
                    blk, ep_rec, store, epistemic_store, src_spans=spans, origin="backfill"
                )
            )
    if new_evo:
        epistemic_store.upsert_evolution_edges(new_evo, preserve_explicit=True)
    if new_settles:
        epistemic_store.record_settles(new_settles)
    return len(new_ep) + len(new_evo)


# ---------------------------------------------------------------------------
# Path B Evidence Eligibility Gates (Inspiration Trigger & Cognition Compiler)
# ---------------------------------------------------------------------------


def evaluate_stretch_epistemic(
    stretch: Any,
    store: TrueSpanStore,
    epistemic_store: SQLiteEpistemicStore,
    *,
    now: str | datetime | None = None,
    as_of: str | None = None,
) -> StretchEpistemicVerdict:
    """Aggregate memory-side epistemic & terminator verdict for one process stretch."""
    eff_now = now if now is not None else (as_of or utc_now_iso())
    members = [m for m in getattr(stretch, "member_sb_ids", ()) if m in store.block_by_id]
    if not members:
        return StretchEpistemicVerdict(
            stretch_id=str(getattr(stretch, "stretch_id", "")), side=TerminatorSide.PAST,
            member_count=0, confirmed_fact_count=0, open_day_count=0, retracted_count=0,
            non_factual_count=0, eligible_as_executed_precedent=False,
            eligible_as_open_target=False, retracted_member_ids=(), reason="empty_stretch",
        )

    confirmed_cnt = open_day_cnt = non_factual_cnt = reported_or_cf_cnt = 0
    retracted_ids: list[str] = []
    verdicts_by_id: dict[str, Any] = {}
    for mid in members:
        v = epistemic_store.evaluate_sb(mid, now=eff_now, as_of=as_of, store=store)
        if v is None and epistemic_store.get_epistemic(mid) is None:
            blk = store.block_by_id[mid]
            rec = classify_sb_epistemic(blk, spans=_collect_bound_spans(blk, store), source_origin="backfill")
            epistemic_store.upsert_epistemic([rec], preserve_explicit=True)
            v = epistemic_store.evaluate_sb(mid, now=eff_now, as_of=as_of, store=store)
        if v is None:
            continue
        verdicts_by_id[mid] = v
        if v.retracted_by_correction:
            retracted_ids.append(mid)
            continue
        if v.eligible_as_executed_fact:
            confirmed_cnt += 1
        else:
            non_factual_cnt += 1
        if v.eligible_as_open_target:
            open_day_cnt += 1
        if v.epistemic_status in (EpistemicStatus.REPORTED, EpistemicStatus.COUNTERFACTUAL):
            reported_or_cf_cnt += 1

    all_retracted = len(retracted_ids) == len(members)
    eligible_precedent = (not all_retracted) and confirmed_cnt >= 1
    is_structurally_open = not bool(getattr(stretch, "is_closed", True))
    tail_id = str(getattr(stretch, "tail_sb_id", "") or members[-1])
    tail_verdict = verdicts_by_id.get(tail_id)
    tail_closed_fact = (
        not is_structurally_open
        and tail_verdict is not None
        and tail_verdict.eligible_as_executed_fact
    )
    eff_open_day = 0 if tail_closed_fact else open_day_cnt
    eligible_open = (not all_retracted) and (
        eff_open_day >= 1
        or (is_structurally_open and reported_or_cf_cnt < len(members))
    )
    side = TerminatorSide.DAY if eff_open_day >= 1 else TerminatorSide.PAST
    if all_retracted:
        reason = f"all_retracted:{','.join(retracted_ids)}"
    elif eligible_precedent and eligible_open:
        reason = "mixed_confirmed_and_bright_thread"
    elif eligible_precedent:
        reason = "confirmed_executed_precedent"
    elif eligible_open:
        reason = "bright_open_thread_only"
    else:
        reason = "unconfirmed_non_factual_stretch"

    return StretchEpistemicVerdict(
        stretch_id=str(getattr(stretch, "stretch_id", "")), side=side, member_count=len(members),
        confirmed_fact_count=confirmed_cnt, open_day_count=eff_open_day,
        retracted_count=len(retracted_ids), non_factual_count=non_factual_cnt,
        eligible_as_executed_precedent=eligible_precedent, eligible_as_open_target=eligible_open,
        retracted_member_ids=tuple(retracted_ids), reason=reason,
    )


def refine_h1_retraction_reason(
    sb_id: str, why: str, store: TrueSpanStore,
    epistemic_store: SQLiteEpistemicStore | None, *, as_of: str | None = None,
) -> str:
    """Promote generic `superseded_by` H1 failure to `retracted_by_correction` when applicable."""
    if epistemic_store is None or not why.startswith("superseded_by:"):
        return why
    ensure_store_epistemic_backfilled(store, epistemic_store)
    ret, r_by = epistemic_store.is_retracted_by_correction(sb_id, as_of=as_of, store=store)
    return f"retracted_by_correction:{sb_id}:{','.join(r_by)}" if ret else why


def check_candidate_epistemic_gate(
    candidate: Any,
    store: TrueSpanStore,
    epistemic_store: SQLiteEpistemicStore,
    *,
    now: str | datetime | None = None,
    as_of: str | None = None,
) -> tuple[bool, str | None, str]:
    """Enforce Path B epistemic & correction-retraction eligibility for an InspirationCandidate.

    Returns `(passed, failed_gate, reason)` compatible with `HardGateResult` (`H1` or `H2`).
    """
    eff_now = now if now is not None else (as_of or utc_now_iso())
    ensure_store_epistemic_backfilled(store, epistemic_store)
    for sb_id in getattr(candidate, "support_sb_ids", ()):
        retracted, by_ids = epistemic_store.is_retracted_by_correction(
            sb_id, as_of=as_of, store=store
        )
        if retracted:
            return False, "H1", f"retracted_by_correction:{sb_id}:{','.join(by_ids)}"
    stretches = getattr(candidate, "stretches", ())
    if not stretches:
        return True, None, ""
    trigger_kind = str(getattr(candidate, "trigger_kind", "")).upper()
    if trigger_kind == "PREFIX_HAZARD_CHECK" and len(stretches) >= 2:
        v_cur = evaluate_stretch_epistemic(stretches[0], store, epistemic_store, now=eff_now, as_of=as_of)
        v_hist = evaluate_stretch_epistemic(stretches[1], store, epistemic_store, now=eff_now, as_of=as_of)
        if not v_hist.eligible_as_executed_precedent:
            return False, "H2", f"epistemic_unconfirmed_history:{v_hist.stretch_id}:{v_hist.reason}"
        if not v_cur.eligible_as_open_target:
            return False, "H2", f"epistemic_closed_or_non_target:{v_cur.stretch_id}:{v_cur.reason}"
        return True, None, ""
    for st in stretches:
        v = evaluate_stretch_epistemic(st, store, epistemic_store, now=eff_now, as_of=as_of)
        if not v.eligible_as_executed_precedent:
            return False, "H2", f"epistemic_unconfirmed_precedent:{v.stretch_id}:{v.reason}"
    return True, None, ""


def is_stretch_bright_open_target(
    stretch: Any,
    store: TrueSpanStore,
    epistemic_store: SQLiteEpistemicStore | None,
    *,
    now: str | datetime | None = None,
    as_of: str | None = None,
) -> bool:
    """True when a stretch carries an active bright-side (`DAY` / Thread) SB suitable for hazard warning."""
    if epistemic_store is None:
        return not bool(getattr(stretch, "is_closed", True))
    v = evaluate_stretch_epistemic(stretch, store, epistemic_store, now=now, as_of=as_of)
    return v.open_day_count >= 1


def filter_cognition_eligible_sbs(
    eligible_sbs: Sequence[StoredSB],
    store: TrueSpanStore,
    epistemic_store: SQLiteEpistemicStore,
    *,
    now: str | datetime | None = None,
    as_of: str | None = None,
) -> list[StoredSB]:
    """Filter cognition candidate SBs: drop `CORRECTION_RETRACTION`-retracted & non-factual SBs."""
    eff_now = now if now is not None else (as_of or utc_now_iso())
    ensure_store_epistemic_backfilled(store, epistemic_store)
    kept: list[StoredSB] = []
    for blk in eligible_sbs:
        v = epistemic_store.evaluate_sb(blk.global_id, now=eff_now, as_of=as_of, store=store)
        if v is None or v.eligible_as_executed_fact:
            kept.append(blk)
    return kept


def check_cognition_support_epistemic(
    sb_ids: Sequence[str],
    store: TrueSpanStore,
    epistemic_store: SQLiteEpistemicStore,
    *,
    now: str | datetime | None = None,
    as_of: str | None = None,
) -> tuple[bool, str]:
    """Verify compiled cognition support contains zero retracted SBs and >=1 confirmed asserted fact."""
    eff_now = now if now is not None else (as_of or utc_now_iso())
    ensure_store_epistemic_backfilled(store, epistemic_store)
    confirmed_facts = 0
    for gid in sb_ids:
        v = epistemic_store.evaluate_sb(gid, now=eff_now, as_of=as_of, store=store)
        if v is None:
            continue
        if v.retracted_by_correction:
            return False, f"retracted_by_correction:{gid}:{','.join(v.retracted_by_ids)}"
        if v.eligible_as_executed_fact:
            confirmed_facts += 1
    if confirmed_facts == 0:
        return False, "epistemic_no_confirmed_fact_support"
    return True, ""


def build_epistemic_snapshot(
    service: Any,
    payload: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Memory-side audit snapshot of SB epistemic stances, terminator sides & dual-axis evolution."""
    req = payload if isinstance(payload, Mapping) else {}
    as_of_raw, now_raw, raw_scope = req.get("as_of"), req.get("now"), req.get("scope")
    as_of = str(as_of_raw).strip() if isinstance(as_of_raw, str) and as_of_raw.strip() else None
    eff_now = (
        str(now_raw).strip() if isinstance(now_raw, str) and now_raw.strip() else (as_of or utc_now_iso())
    )
    tz_minutes = int(req.get("tz_minutes", 0) or 0)
    req_scope = str(raw_scope).strip() if isinstance(raw_scope, str) and raw_scope.strip() else None
    from .security import extract_explicit_user_id

    explicit_uid, as_of_ep = extract_explicit_user_id(req), parse_epoch(as_of)

    with service._state_lock:
        store = service.runtime.store
        ep_store = service.get_epistemic_store()
        ensure_store_epistemic_backfilled(store, ep_store)
        _, _, allowed_sb_ids = service._resolve_tenant_scope_filter_locked(
            explicit_user_id=explicit_uid, scope=req_scope
        )
        blocks_out: list[dict[str, Any]] = []
        counts = {"day": 0, "past": 0, "confirmed_fact": 0, "retracted": 0}
        vis_ids: set[str] = set()
        for blk in store.blocks:
            if blk.lifecycle != "active":
                continue
            if allowed_sb_ids is not None and blk.global_id not in allowed_sb_ids:
                continue
            if as_of_ep is not None and blk.timestamp:
                b_ep = parse_epoch(blk.timestamp)
                if b_ep is not None and b_ep > as_of_ep + 1e-6:
                    continue
            vis_ids.add(blk.global_id)
            rec = ep_store.get_epistemic(blk.global_id)
            verdict = ep_store.evaluate_sb(
                blk.global_id, now=eff_now, as_of=as_of, tz_minutes=tz_minutes, store=store
            )
            if rec is None or verdict is None:
                continue
            counts[verdict.side.value] += 1
            if verdict.eligible_as_executed_fact:
                counts["confirmed_fact"] += 1
            if verdict.retracted_by_correction:
                counts["retracted"] += 1
            blocks_out.append({**rec.to_dict(), "verdict": verdict.to_dict()})
        evo_edges = [
            e.to_dict()
            for e in ep_store.load_all_evolution_edges(as_of=as_of)
            if e.src_id in vis_ids and e.dst_id in vis_ids
        ]
    return {
        "ok": True, "as_of": as_of, "now": eff_now, "tz_minutes": tz_minutes,
        "counts": counts, "blocks": blocks_out, "evolution_edges": evo_edges,
    }


_EXPLICIT_EVO_ORIGINS = frozenset({"explicit", "inline_proposal", "compiler"})


def _load_evolution_edges_ro(
    db_path: str | Path, dst_ids: Sequence[str], *, as_of: str | None = None
) -> dict[str, dict[str, tuple[EvolutionKind, str]]]:
    """Strictly read-only lookup of persisted `sb_evolution_edges` (0 DDL on read-only mounts)."""
    from .metabolism_store import open_readonly_sqlite

    conn = open_readonly_sqlite(db_path) if dst_ids else None
    if conn is None:
        return {}
    try:
        q_tbl = "SELECT 1 FROM sqlite_master WHERE type='table' AND name='sb_evolution_edges';"
        if conn.execute(q_tbl).fetchone() is None:
            return {}
        qm = ",".join("?" for _ in dst_ids)
        rows = conn.execute(
            "SELECT src_id, dst_id, evolution_kind, origin, known_at "
            f"FROM sb_evolution_edges WHERE dst_id IN ({qm});",
            list(dst_ids),
        ).fetchall()
    finally:
        conn.close()
    cutoff = parse_epoch(as_of)
    out: dict[str, dict[str, tuple[EvolutionKind, str]]] = {}
    for r in rows:
        if cutoff is not None and r["known_at"]:
            if (parse_epoch(str(r["known_at"])) or 0.0) > cutoff + 1e-6:
                continue
        kind = parse_evolution_kind(str(r["evolution_kind"] or "")) or EvolutionKind.UNSPECIFIED
        out.setdefault(str(r["dst_id"]), {})[str(r["src_id"])] = (kind, str(r["origin"] or ""))
    return out


def resolve_readout_supersession_and_retractions(
    svc: Any, ro: Any, eff_sb_mask: Any,
    summaries: list[dict[str, Any]], spans_out: list[dict[str, Any]],
    *, as_of: str | None = None, blocked_prov: AbstractSet[str] = frozenset(),
    suppress_explicit: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, list[str]], set[str]]:
    """Filter `updated_by` by `as_of` & `blocked_prov` and inspect persisted retractions."""
    vis_u_map: dict[str, list[str]] = {}
    for s in summaries:
        vis_u = [
            uid for uid in (s.get("updated_by") or ())
            if uid not in blocked_prov
            and (ubi := ro.sb_id_to_idx.get(uid)) is not None
            and float(eff_sb_mask[ubi]) > 0.0
        ]
        s["updated_by"] = vis_u
        if vis_u:
            vis_u_map[str(s["global_id"])] = vis_u
    if not vis_u_map:
        return summaries, spans_out, {}, set()

    sum_ids = {str(s["global_id"]) for s in summaries}
    evo_by_dst = _load_evolution_edges_ro(svc.sqlite_path, list(vis_u_map), as_of=as_of)
    suppressed, demoted, superseded_map = set(), set(), {}
    for gid, vis_u in vis_u_map.items():
        edges = evo_by_dst.get(gid, {})
        exp_ret = cls_ret = False
        if suppress_explicit:
            for uid in vis_u:
                rec = edges.get(uid) if uid in sum_ids else None
                if rec is not None and rec[0] is EvolutionKind.CORRECTION_RETRACTION:
                    if rec[1] in _EXPLICIT_EVO_ORIGINS:
                        exp_ret = True
                        break
                    cls_ret = True
        if exp_ret:
            suppressed.add(gid)
        else:
            superseded_map[gid] = vis_u
            if cls_ret:
                demoted.add(gid)
    if suppressed:
        raw_sp = {str(s["global_id"]): set(s.get("spans") or ()) for s in summaries}
        summaries = [s for s in summaries if str(s["global_id"]) not in suppressed]
        if spans_out:
            keep_sp = {sid for s in summaries for sid in (s.get("spans") or ())}
            drop_sp = {sid for g in suppressed for sid in raw_sp.get(g, ())} - keep_sp
            spans_out = [
                sp for sp in spans_out
                if sp.get("raw_fallback") or sp["span_id"] not in drop_sp
            ]
    return summaries, spans_out, superseded_map, demoted


__all__ = [
    "EXPLICIT_ADD_EPISTEMIC_KEYS", "add_epistemic_keys_to_window_canon",
    "build_epistemic_snapshot", "check_candidate_epistemic_gate",
    "check_cognition_support_epistemic", "classify_evolution_kind", "classify_sb_epistemic",
    "ensure_store_epistemic_backfilled", "evaluate_stretch_epistemic",
    "extract_stated_deadline_iso", "filter_cognition_eligible_sbs",
    "has_explicit_epistemic_payload", "is_stretch_bright_open_target",
    "record_window_epistemic_and_evolution", "refine_h1_retraction_reason",
    "resolve_readout_supersession_and_retractions",
]
