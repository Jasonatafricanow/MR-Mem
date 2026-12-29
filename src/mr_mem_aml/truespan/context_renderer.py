"""D4 Ordering & Formatting for Answering LLM — Clean Nested Chronological Renderer.

Single-source-of-truth (SSOT) renderer turning D3 readout payloads (`/v1/memory/search`
dicts or structured readout bundles) into chronologically ordered, nested
`SB -> 1:1 bound verbatim dated spans` evidence blocks for answering LLMs.

Frozen architectural invariants (`docs/LCE_FROZEN.md` §1, §4, §4.1, §5 & `docs/LCE_DESIGN.md` §5.2, §5.5):
1. Native `Null-Z` Admission + `1:1` Exact Dereference: core MR-Mem readout and benchmark
   rendering impose ZERO arbitrary hard character/span caps (`no 1,800c / [:12] / cap=3`
   truncation). Hit SBs (plus `updates`/conflict peers) dereference 100% of their `1:1`
   bound unsealed spans verbatim; context-walked narrative neighbor SBs marked
   `context_only=True` or `dereference_spans=False` (`raw_of_sb="hits"`) emit their crisp
   1-line `SB.text` summary without dumping neighbor raw paragraphs.
2. Subtraction-First, Zero Synthetic Editorial Stamps (`LCE_FROZEN.md` §4.1 & `LCE_DESIGN.md` §5.2):
   no `[UPDATED_BY: ...]`, `(已被 N<k> 更新)`, `[CONFLICT_WITH: ...]`, `[confirmed; before]`,
   or `(later settled, see ...)` tags are injected inside SB or span text. Active dual-alive
   contradicting SBs (`contradicts` clusters with `>= 2` visible peers and at least one
   direct-seed anchor) are grouped into the first-class `[CONFLICT]` reconciliation section
   with a neutral factual header (`T1 -> T2` per connected cluster, prioritizing user-authored
   raw spans over bulky assistant boilerplate) so the answering LLM reads both sides' dated
   verbatim quotes side by side without duplicating them in `[HISTORY]`; non-anchor background
   conflict pairs and all other SBs render in one clean chronological `[HISTORY]` timeline.
3. Clean Two-Axis Message Time (`LCE_FROZEN.md` §4): only message timestamps (`occurred_at`
   when the message was said; `known_at = now` full-store retrieval stance) are rendered on
   axes. Missing message timestamps (`timestamp == ""` or `time_given == False`) are never
   fabricated, and no 3rd `event_time` header axis is invented.
4. `[FORGET]` tombstones render first whenever matched; `abstained=True` suppresses all
   non-tombstone sections (`0` raw leak).
5. Canonical section order is `[FORGET] -> [STANDING] -> [CONFLICT] -> [HISTORY] -> [HOT_TAIL]`;
   `[STANDING]` woken standing directives render before `[CONFLICT]` / `[HISTORY]` without
   evicting `top_k` history hits, and `[HOT_TAIL]` renders uncompiled recent spans chronologically.
"""

from __future__ import annotations

import heapq
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any


@dataclass(frozen=True)
class D4RenderOptions:
    """Configuration for D4 LLM evidence rendering.

    By default (`NATIVE_UNBOUNDED_OPTIONS`), all artificial character and span caps are
    disabled (`None`), preserving 100% `1:1` verbatim bound-span dereference.
    """

    profile: str = "native_unbounded"
    host_max_item_chars: int | None = None
    host_max_total_chars: int | None = None
    standing_max_slots: int | None = None


NATIVE_UNBOUNDED_OPTIONS = D4RenderOptions(profile="native_unbounded")
BENCHMARK_STRUCTURED_OPTIONS = D4RenderOptions(profile="benchmark_structured")

D4_RENDER_PROFILES: dict[str, D4RenderOptions] = {
    "native_unbounded": NATIVE_UNBOUNDED_OPTIONS,
    "default": NATIVE_UNBOUNDED_OPTIONS,
    "benchmark_structured": BENCHMARK_STRUCTURED_OPTIONS,
}


@dataclass(frozen=True)
class RenderedClusterItem:
    """Single evidence cluster produced by D4 rendering."""

    section: str
    item_id: str
    timestamp: str
    text: str
    span_ids: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RenderedEvidenceContext:
    """Structured output of `render_evidence_for_llm`."""

    text: str
    profile: str
    abstained: bool
    sections: dict[str, str]
    items: tuple[RenderedClusterItem, ...]
    stats: dict[str, int]


_EDITORIAL_BRACKET_RE = re.compile(
    r"\s*\[(?:UPDATED_BY|CONFLICT_WITH|superseded)\s*(?::[^\]]*)?\]",
    re.IGNORECASE,
)
_EDITORIAL_PAREN_EN_RE = re.compile(
    r"\s*\((?:updated\s+by|later\s+settled,\s*see)\s+[^)]*\)",
    re.IGNORECASE,
)
_EDITORIAL_PAREN_ZH_RE = re.compile(r"\s*[（(]已被\s*[^)）]*更新[)）]")
_TWILIGHT_STATUS_TAG_RE = re.compile(
    r"\s*\[(?:confirmed|likely|tentative|settled)\s*;\s*[^\]]*\]",
    re.IGNORECASE,
)
_LEADING_BITEMPORAL_RE = re.compile(
    r"^\[(?:\d{4}-\d{2}-\d{2}[^|\]]*(?:\|\s*occurred:\s*[^\]]+)?|occurred:\s*[^\]]+)\]\s*",
    re.IGNORECASE,
)
_LEADING_SECTION_TAG_RE = re.compile(r"^\[(?:STANDING|FORGET)\]\s*", re.IGNORECASE)
CONFLICT_SECTION_HEADER = (
    "[CONFLICT] (Unresolved conflicting statements — both sides remain active; "
    "check dates and wording carefully)"
)
FORGET_SECTION_HEADER = (
    "[FORGET] (Each request below covers ONLY the specific item it names — "
    "do not mention, assume, or suggest that forgotten item; other unforgotten details still hold)"
)
PASTED_SPAN_SPEAKER_LABEL = "[Attached / pasted text]"
_GLOBAL_ID_NUM_RE = re.compile(r"^[A-Za-z]+(\d+)$")
_SPAN_ID_RE = re.compile(r"^M(\d+)\.(\d+)$", re.IGNORECASE)
_GENERIC_ROLE_SPEAKERS: frozenset[str] = frozenset(
    {"user", "assistant", "system", "tool", "speaker", "ai", "agent", "bot", "model"}
)


def format_speaker_header(speaker: str, role: str = "") -> str:
    """Format span speaker label preserving non-generic human/persona names (`LCE_FROZEN.md` §5)."""
    spk = str(speaker or "").strip()
    rl = str(role or "").strip().lower()
    role_label = (
        "Assistant"
        if rl == "assistant"
        else ("User" if rl == "user" else (rl.capitalize() if rl else ""))
    )
    if not spk:
        return role_label or "Speaker"
    if spk.lower() in _GENERIC_ROLE_SPEAKERS or not role_label or spk.lower() == role_label.lower():
        return spk
    if "(" in spk or "（" in spk:
        return spk
    return f"{role_label} ({spk})"


def resolve_d4_options(
    profile: str | D4RenderOptions = "native_unbounded",
) -> D4RenderOptions:
    """Resolve named D4 render options (unbounded by default)."""
    if isinstance(profile, D4RenderOptions):
        return profile
    key = str(profile or "native_unbounded").strip().lower()
    if key in D4_RENDER_PROFILES:
        return D4_RENDER_PROFILES[key]
    raise ValueError(
        f"Unsupported D4 render profile {profile!r}; expected one of {tuple(D4_RENDER_PROFILES)}"
    )


def _get_field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _parse_ts_epoch(raw: Any) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        val = float(raw)
        return val / 1000.0 if val > 1e12 else val
    s = str(raw).strip()
    if not s:
        return None
    if s.isdigit():
        val = float(s)
        return val / 1000.0 if val > 1e12 else val
    iso = s[:-1] + "+00:00" if s.endswith("Z") else s
    try:
        dt = datetime.fromisoformat(iso)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.timestamp()


def _gid_num(gid: str) -> int:
    m = _GLOBAL_ID_NUM_RE.match(gid.strip())
    return int(m.group(1)) if m else 10**9


def _span_pos(sp: Mapping[str, Any]) -> tuple[int, int]:
    msg_idx = sp.get("msg_idx")
    part_idx = sp.get("part_idx")
    if isinstance(msg_idx, int) and isinstance(part_idx, int):
        return (msg_idx, part_idx)
    sid = str(sp.get("span_id") or "").strip()
    m = _SPAN_ID_RE.match(sid)
    if m:
        return (int(m.group(1)), int(m.group(2)))
    return (10**9, 10**9)


def clean_sb_summary_text(raw_text: str) -> str:
    """Strip internal lifecycle/supersession/twilight stamps from SB summary text."""
    t = str(raw_text or "").strip()
    if not t:
        return ""
    t = _LEADING_SECTION_TAG_RE.sub("", t)
    t = _LEADING_BITEMPORAL_RE.sub("", t)
    t = _EDITORIAL_BRACKET_RE.sub("", t)
    t = _EDITORIAL_PAREN_EN_RE.sub("", t)
    t = _EDITORIAL_PAREN_ZH_RE.sub("", t)
    t = _TWILIGHT_STATUS_TAG_RE.sub("", t)
    return re.sub(r"[ \t]{2,}", " ", t).strip()


def format_message_time_range(
    sb_timestamp: str,
    bound_spans: Sequence[Mapping[str, Any]],
) -> str:
    """Format message-time `[t_start..t_end]` or `[timestamp]` without fabricating missing times (LCE §4)."""
    span_timestamps = [
        str(sp.get("timestamp") or "").strip()
        for sp in bound_spans
        if sp.get("time_given", True) is not False and str(sp.get("timestamp") or "").strip()
    ]
    if span_timestamps:
        first_ts = span_timestamps[0]
        last_ts = span_timestamps[-1]
        return f"[{first_ts}]" if first_ts == last_ts else f"[{first_ts}..{last_ts}]"
    if bound_spans and all(sp.get("time_given", True) is False for sp in bound_spans):
        return ""
    ts = str(sb_timestamp or "").strip()
    return f"[{ts}]" if ts else ""


def guard_span_for_host_limit(
    full_text: str,
    *,
    span_id: str,
    max_chars: int | None,
) -> tuple[str, bool]:
    """Return verbatim `full_text` when `max_chars is None`; otherwise apply balanced `head+tail` + `span_id`."""
    raw = str(full_text or "").strip()
    if not raw or max_chars is None or len(raw) <= max_chars:
        return (raw, False)

    sid = span_id.strip() or "unknown"
    omitted_est = max(1, len(raw) - max(0, max_chars - 48))
    marker = f" ... [span_id={sid}; {omitted_est}c omitted] ... "
    if max_chars <= len(marker) + 16:
        compact = f" [span_id={sid}]"
        keep = max(0, max_chars - len(compact))
        if keep <= 0:
            return (compact[:max_chars], True)
        return (raw[:keep].rstrip() + compact, True)

    avail = max_chars - len(marker)
    head_len = (avail + 1) // 2
    tail_len = avail - head_len
    omitted = len(raw) - (head_len + tail_len)
    marker = f" ... [span_id={sid}; {omitted}c omitted] ... "
    if len(marker) + head_len + tail_len > max_chars:
        tail_len = max(8, tail_len - ((len(marker) + head_len + tail_len) - max_chars))
    return (f"{raw[:head_len].rstrip()}{marker}{raw[len(raw) - tail_len :].lstrip()}", True)


def _normalize_span_dict(sp: Any) -> dict[str, Any] | None:
    sid = str(_get_field(sp, "span_id", "") or _get_field(sp, "id", "") or "").strip()
    if sid.startswith("span:"):
        sid = sid[5:]
    full_text = str(_get_field(sp, "full_text", "") or _get_field(sp, "text", "") or "").strip()
    if not full_text:
        return None
    role = str(_get_field(sp, "role", "") or "").strip()
    speaker = str(_get_field(sp, "speaker", "") or "").strip()
    if not speaker or speaker.lower() in _GENERIC_ROLE_SPEAKERS:
        alt_spk = str(
            _get_field(sp, "name", "") or _get_field(sp, "author", "") or ""
        ).strip()
        if not alt_spk:
            meta_obj = _get_field(sp, "meta", None)
            if isinstance(meta_obj, Mapping):
                alt_spk = str(
                    meta_obj.get("speaker")
                    or meta_obj.get("name")
                    or meta_obj.get("author")
                    or ""
                ).strip()
        if alt_spk and alt_spk.lower() not in _GENERIC_ROLE_SPEAKERS:
            speaker = alt_spk
    if not speaker:
        speaker = (
            "Assistant"
            if role.lower() == "assistant"
            else ("User" if role.lower() == "user" else (role.capitalize() if role else "Speaker"))
        )
    raw_ts = str(_get_field(sp, "timestamp", "") or "").strip()
    raw_tg = _get_field(sp, "time_given", None)
    time_given = bool(raw_ts) if raw_tg is None else (bool(raw_tg) and bool(raw_ts))
    return {
        "span_id": sid,
        "msg_idx": _get_field(sp, "msg_idx", None),
        "part_idx": _get_field(sp, "part_idx", None),
        "session_id": str(_get_field(sp, "session_id", "") or ""),
        "role": role,
        "speaker": speaker,
        "timestamp": raw_ts if time_given else "",
        "time_given": time_given,
        "source_kind": str(_get_field(sp, "source_kind", "") or "").strip(),
        "full_text": full_text,
        "raw_fallback": bool(_get_field(sp, "raw_fallback", False)),
    }


def _normalize_sb_dict(sb: Any) -> dict[str, Any] | None:
    gid = str(_get_field(sb, "global_id", "") or _get_field(sb, "id", "") or "").strip()
    if gid.startswith("sb:"):
        gid = gid[3:]
    raw_text = _get_field(sb, "text", None)
    if raw_text is None:
        raw_text = _get_field(sb, "summary", "")
    clean_txt = clean_sb_summary_text(str(raw_text or ""))
    if not gid or not clean_txt:
        return None
    contradicts = list(_get_field(sb, "contradicts", ()) or ())
    contradicted_by = list(_get_field(sb, "contradicted_by", ()) or ())
    cf_raw = list(_get_field(sb, "conflict_with", ()) or ())
    cf_merged: list[str] = []
    for c in (*cf_raw, *contradicts, *contradicted_by):
        cs = str(c or "").strip()
        if cs and cs != gid and cs not in cf_merged:
            cf_merged.append(cs)

    raw_spans = _get_field(sb, "spans", ()) or ()
    span_ids: list[str] = []
    embedded_spans: list[dict[str, Any]] = []
    for item in raw_spans:
        if isinstance(item, str):
            s_id = item.strip()
            if s_id:
                span_ids.append(s_id)
        else:
            norm_sp = _normalize_span_dict(item)
            if norm_sp is not None:
                if norm_sp["span_id"]:
                    span_ids.append(norm_sp["span_id"])
                embedded_spans.append(norm_sp)

    z_val = 0.0
    for zk in ("z_score", "score", "relevance"):
        zv = _get_field(sb, zk, None)
        if isinstance(zv, (int, float)) and not isinstance(zv, bool):
            z_val = float(zv)
            break

    context_only = bool(_get_field(sb, "context_only", False)) or (
        _get_field(sb, "dereference_spans", True) is False
    )
    raw_direct_seed = _get_field(sb, "direct_seed", None)
    direct_seed = (not context_only) if raw_direct_seed is None else bool(raw_direct_seed)

    return {
        "global_id": gid,
        "session_id": str(_get_field(sb, "session_id", "") or ""),
        "text": clean_txt,
        "timestamp": str(_get_field(sb, "timestamp", "") or "").strip(),
        "facets": [str(f) for f in (_get_field(sb, "facets", ()) or ()) if str(f).strip()],
        "spans": span_ids,
        "_embedded_spans": embedded_spans,
        "context_only": context_only,
        "direct_seed": direct_seed,
        "updates": [str(u).strip() for u in (_get_field(sb, "updates", ()) or ()) if str(u).strip()],
        "updated_by": [
            str(u).strip() for u in (_get_field(sb, "updated_by", ()) or ()) if str(u).strip()
        ],
        "after": [str(a).strip() for a in (_get_field(sb, "after", ()) or ()) if str(a).strip()],
        "continued_by": [
            str(c).strip() for c in (_get_field(sb, "continued_by", ()) or ()) if str(c).strip()
        ],
        "conflict_with": cf_merged,
        "standing": bool(_get_field(sb, "standing", False)),
        "z_score": z_val,
        "decision_prob": _get_field(sb, "decision_prob", None),
    }


def _format_span_line(
    sp: Mapping[str, Any],
    *,
    text: str,
    indent: str,
) -> str:
    ts = "" if sp.get("time_given", True) is False else str(sp.get("timestamp") or "").strip()
    source_kind = str(sp.get("source_kind") or "").strip().lower()
    if source_kind == "pasted_external":
        speaker = PASTED_SPAN_SPEAKER_LABEL
    else:
        speaker = format_speaker_header(
            str(sp.get("speaker") or ""),
            str(sp.get("role") or ""),
        )
    sid = str(sp.get("span_id") or "").strip()
    ts_part = f"[{ts}] " if ts else ""
    sid_suffix = ""
    if sid and f"span_id={sid}" not in text:
        sid_suffix = f" [{sid}]"
    return f"{indent}{ts_part}{speaker}: {text}{sid_suffix}"


def _is_assistant_span(sp: Mapping[str, Any]) -> bool:
    role = str(sp.get("role") or "").strip().lower()
    if role:
        return role == "assistant"
    source_kind = str(sp.get("source_kind") or "").strip().lower()
    if source_kind == "assistant":
        return True
    return str(sp.get("speaker") or "").strip().lower() == "assistant"


def render_sb_cluster(
    sb: Mapping[str, Any],
    spans_by_id: Mapping[str, Mapping[str, Any]],
    *,
    options: D4RenderOptions = NATIVE_UNBOUNDED_OPTIONS,
    header_indent: str = "",
    span_indent: str = "    ",
    conflict_user_primary: bool = False,
) -> tuple[str, tuple[str, ...], int, int]:
    """Render one SB summary + its `1:1` bound dated raw spans in chronological order.

    Honors `raw_of_sb="hits"` (`LCE_DESIGN.md` 11-08): when `sb["context_only"]` is True,
    renders the 1-line SB summary without raw spans. When `conflict_user_primary=True`,
    prefers non-assistant user raw spans if any are present so bulky assistant boilerplate
    does not drown out contradicting user statements (falling back to assistant spans only
    when the SB has zero user spans).
    """
    resolved_spans: list[dict[str, Any]] = []
    if not sb.get("context_only", False):
        seen_sids: set[str] = set()
        for emb in sb.get("_embedded_spans") or ():
            sid = emb["span_id"]
            if not sid or sid not in seen_sids:
                if sid:
                    seen_sids.add(sid)
                resolved_spans.append(dict(emb))
        for sid in sb.get("spans") or ():
            if sid not in seen_sids and sid in spans_by_id:
                seen_sids.add(sid)
                resolved_spans.append(dict(spans_by_id[sid]))

    if conflict_user_primary and resolved_spans:
        user_primary_spans = [sp_d for sp_d in resolved_spans if not _is_assistant_span(sp_d)]
        if user_primary_spans:
            resolved_spans = user_primary_spans

    def _bound_span_chrono_key(
        item: tuple[int, dict[str, Any]],
    ) -> tuple[int, float, int, int, int]:
        ord_i, sp_d = item
        ep = _parse_ts_epoch(sp_d.get("timestamp"))
        m_i, p_i = _span_pos(sp_d)
        return (0 if ep is not None else 1, ep if ep is not None else 0.0, m_i, p_i, ord_i)

    ordered_spans = [
        sp_d for _, sp_d in sorted(enumerate(resolved_spans), key=_bound_span_chrono_key)
    ]

    gid = str(sb["global_id"])
    ts_tag = format_message_time_range(sb.get("timestamp") or "", ordered_spans)
    ts_part = f"{ts_tag} " if ts_tag else ""
    header = f"{header_indent}- {ts_part}({gid}) {sb['text']}"

    if not ordered_spans:
        return (header, (), 0, 0)

    per_span_cap: int | None = None
    if options.host_max_item_chars is not None:
        avail_for_spans = max(64, options.host_max_item_chars - len(header) - 1)
        per_span_cap = max(64, avail_for_spans // max(1, len(ordered_spans)))

    lines = [header]
    sids_out: list[str] = []
    guarded_cnt = 0
    for sp_d in ordered_spans:
        body, was_guarded = guard_span_for_host_limit(
            sp_d["full_text"],
            span_id=sp_d["span_id"],
            max_chars=per_span_cap,
        )
        if was_guarded:
            guarded_cnt += 1
        lines.append(_format_span_line(sp_d, text=body, indent=span_indent))
        if sp_d["span_id"]:
            sids_out.append(sp_d["span_id"])

    return ("\n".join(lines), tuple(sids_out), len(ordered_spans), guarded_cnt)


def _sb_chrono_tuple(
    sb: Mapping[str, Any],
    spans_by_id: Mapping[str, Mapping[str, Any]],
    orig_idx: int,
) -> tuple[int, float, int, int, int, int]:
    """Chronological sort key using message timestamps (`LCE_FROZEN.md` §4)."""
    min_ep: float | None = None
    min_msg, min_part = 10**9, 10**9
    for sid in sb.get("spans") or ():
        sp = spans_by_id.get(sid)
        m_i, p_i = _span_pos(sp) if sp is not None else _span_pos({"span_id": sid})
        if (m_i, p_i) < (min_msg, min_part):
            min_msg, min_part = m_i, p_i
        if sp is not None:
            sp_ep = _parse_ts_epoch(sp.get("timestamp"))
            if sp_ep is not None and (min_ep is None or sp_ep < min_ep):
                min_ep = sp_ep
    if min_ep is None:
        min_ep = _parse_ts_epoch(sb.get("timestamp"))
    return (
        0 if min_ep is not None else 1,
        min_ep if min_ep is not None else 0.0,
        min_msg,
        min_part,
        _gid_num(str(sb["global_id"])),
        orig_idx,
    )


def sort_sbs_chronologically(
    sbs: Sequence[tuple[int, dict[str, Any]]],
    spans_by_id: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Sort SBs strictly chronologically (`T1 -> T2`) while honoring causal `updates`/`after` edges."""
    if len(sbs) <= 1:
        return [sb for _, sb in sbs]

    by_gid: dict[str, tuple[int, dict[str, Any]]] = {
        sb["global_id"]: (idx, sb) for idx, sb in sbs
    }
    chrono_keys: dict[str, tuple[int, float, int, int, int, int]] = {
        gid: _sb_chrono_tuple(sb, spans_by_id, idx) for gid, (idx, sb) in by_gid.items()
    }

    succs: dict[str, set[str]] = {gid: set() for gid in by_gid}
    indeg: dict[str, int] = {gid: 0 for gid in by_gid}

    def _add_causal_edge(pred: str, succ: str) -> None:
        if pred == succ or pred not in by_gid or succ not in by_gid or succ in succs[pred]:
            return
        stack = [succ]
        visited: set[str] = set()
        while stack:
            cur = stack.pop()
            if cur == pred:
                return
            if cur in visited:
                continue
            visited.add(cur)
            stack.extend(succs.get(cur, ()))
        succs[pred].add(succ)
        indeg[succ] += 1

    for gid, (_, sb) in by_gid.items():
        for prev_id in (*sb.get("updates", ()), *sb.get("after", ())):
            _add_causal_edge(prev_id, gid)
        for next_id in (*sb.get("updated_by", ()), *sb.get("continued_by", ())):
            _add_causal_edge(gid, next_id)

    heap: list[tuple[tuple[int, float, int, int, int, int], str]] = [
        (chrono_keys[gid], gid) for gid, deg in indeg.items() if deg == 0
    ]
    heapq.heapify(heap)

    ordered: list[dict[str, Any]] = []
    seen: set[str] = set()
    while heap:
        _, gid = heapq.heappop(heap)
        if gid in seen:
            continue
        seen.add(gid)
        ordered.append(by_gid[gid][1])
        for nxt in succs[gid]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                heapq.heappush(heap, (chrono_keys[nxt], nxt))

    if len(ordered) < len(by_gid):
        ordered.extend(
            by_gid[gid][1]
            for gid in sorted((g for g in by_gid if g not in seen), key=lambda g: chrono_keys[g])
        )
    return ordered


def _select_top_k_sbs_with_dag(
    indexed_sbs: Sequence[tuple[int, dict[str, Any]]],
    *,
    conflict_pairs: Sequence[Any] = (),
    top_k: int | None,
) -> list[tuple[int, dict[str, Any]]]:
    """Rank SBs by relevance with structural `updates`/`updated_by` terminal priority
    and pull `updates`/conflict/after peers when `top_k` is set."""
    if not indexed_sbs:
        return []
    by_gid: dict[str, tuple[int, dict[str, Any]]] = {
        sb["global_id"]: (idx, sb) for idx, sb in indexed_sbs
    }
    adj: dict[str, list[str]] = {}
    upd_succs: dict[str, set[str]] = {gid: set() for gid in by_gid}

    def _link(a: str, b: str) -> None:
        if a == b or a not in by_gid or b not in by_gid:
            return
        lst = adj.setdefault(a, [])
        if b not in lst:
            lst.append(b)

    for pair in conflict_pairs:
        if isinstance(pair, (list, tuple)) and len(pair) >= 2:
            a_id, b_id = str(pair[0]).strip(), str(pair[1]).strip()
            _link(a_id, b_id)
            _link(b_id, a_id)

    for _, sb in indexed_sbs:
        gid = sb["global_id"]
        for prev_id in sb.get("updates", ()):
            if prev_id != gid and prev_id in by_gid:
                upd_succs[prev_id].add(gid)
        for next_id in sb.get("updated_by", ()):
            if next_id != gid and next_id in by_gid:
                upd_succs[gid].add(next_id)
        for nb in (
            *sb.get("conflict_with", ()),
            *sb.get("updates", ()),
            *sb.get("updated_by", ()),
            *sb.get("after", ()),
            *sb.get("continued_by", ()),
        ):
            _link(gid, nb)
            _link(nb, gid)

    own_scores: dict[str, float] = {}
    for gid, (_, sb) in by_gid.items():
        score = float(sb.get("z_score") or 0.0)
        dec_p = sb.get("decision_prob")
        if isinstance(dec_p, (int, float)) and not isinstance(dec_p, bool):
            score += 1.5 * float(dec_p)
        own_scores[gid] = score

    # Pure structural `updates`/`updated_by` propagation: a visible terminal SB inherits the
    # peak relevance of its superseded predecessors so latest active states naturally outrank
    # superseded ones under `top_k` truncation without any query-intent regex.
    superseded_in_pool: set[str] = {gid for gid, succs in upd_succs.items() if succs}
    eff_scores: dict[str, float] = dict(own_scores)
    for start_gid, start_score in own_scores.items():
        if not upd_succs.get(start_gid):
            continue
        stack = list(upd_succs[start_gid])
        seen_fwd: set[str] = {start_gid}
        while stack:
            nxt = stack.pop()
            if nxt in seen_fwd:
                continue
            seen_fwd.add(nxt)
            if start_score > eff_scores[nxt]:
                eff_scores[nxt] = start_score
            stack.extend(upd_succs.get(nxt, ()))

    def _rank_key(pair: tuple[int, dict[str, Any]]) -> tuple[float, int, int, float, int]:
        idx, sb = pair
        gid = sb["global_id"]
        return (
            eff_scores[gid],
            0 if gid in superseded_in_pool else 1,
            0 if sb.get("updated_by") else 1,
            own_scores[gid],
            idx,
        )

    ranked = sorted(indexed_sbs, key=_rank_key, reverse=True)
    if top_k is None or top_k <= 0:
        return ranked

    chosen_gids: list[str] = []
    chosen_set: set[str] = set()
    for _, sb in ranked:
        if len(chosen_gids) >= top_k:
            break
        gid = sb["global_id"]
        if gid in chosen_set:
            continue
        chosen_set.add(gid)
        chosen_gids.append(gid)
        frontier = list(adj.get(gid, ()))
        f_idx = 0
        while f_idx < len(frontier) and len(chosen_gids) < top_k:
            nb = frontier[f_idx]
            f_idx += 1
            if nb not in chosen_set:
                chosen_set.add(nb)
                chosen_gids.append(nb)
                for nb2 in adj.get(nb, ()):
                    if nb2 not in chosen_set and nb2 not in frontier:
                        frontier.append(nb2)

    return [by_gid[g] for g in chosen_gids]


def render_evidence_for_llm(
    payload: Any,
    *,
    query: str = "",
    profile: str | D4RenderOptions = "native_unbounded",
    top_k: int | None = None,
) -> RenderedEvidenceContext:
    """Render `/v1/memory/search` dict or readout bundle into clean nested chronological D4 evidence."""
    options = resolve_d4_options(profile)
    abstained = bool(_get_field(payload, "abstained", False))

    # 1. [FORGET] tombstones first (sole section emitted when abstained=True)
    raw_tombstones = _get_field(payload, "forget_tombstones", ()) or ()
    forget_items: list[RenderedClusterItem] = []
    forget_lines: list[str] = []
    for ft in raw_tombstones:
        gid = str(_get_field(ft, "global_id", "") or "").strip()
        raw_txt = str(_get_field(ft, "text", "") or "").strip()
        if not raw_txt:
            continue
        clean_ft = _LEADING_SECTION_TAG_RE.sub("", raw_txt).strip()
        ts = str(_get_field(ft, "timestamp", "") or "").strip()
        ts_part = f"[{ts}] " if ts else ""
        gid_part = f"({gid}) " if gid else ""
        line = f"- {ts_part}{gid_part}{clean_ft}"
        forget_lines.append(line)
        forget_items.append(
            RenderedClusterItem(
                section="forget",
                item_id=f"forget:{gid}" if gid else f"forget:{len(forget_items) + 1}",
                timestamp=ts,
                text=line,
                metadata={
                    "kind": "forget_tombstone",
                    "global_id": gid,
                    "target_ids": list(_get_field(ft, "target_ids", ()) or ()),
                },
            )
        )

    sections: dict[str, str] = {}
    if forget_lines:
        sections["FORGET"] = f"{FORGET_SECTION_HEADER}\n" + "\n".join(forget_lines)

    if abstained:
        txt_abs = sections.get("FORGET", "")
        return RenderedEvidenceContext(
            text=txt_abs,
            profile=options.profile,
            abstained=True,
            sections=sections,
            items=tuple(forget_items),
            stats={
                "total_chars": len(txt_abs),
                "forget_count": len(forget_items),
                "standing_count": 0,
                "history_sb_count": 0,
                "conflict_sb_count": 0,
                "hot_tail_span_count": 0,
                "nested_span_count": 0,
                "host_guarded_span_count": 0,
            },
        )

    # Normalize spans (`spans` + `hot_tail_spans`)
    raw_spans_seq = _get_field(payload, "spans", ()) or ()
    raw_hot_tail_seq = _get_field(payload, "hot_tail_spans", ()) or ()
    spans_by_id: dict[str, dict[str, Any]] = {}
    ordered_input_spans: list[dict[str, Any]] = []
    explicit_hot_tail_ids: set[str] = set()

    for sp_raw in raw_spans_seq:
        nsp = _normalize_span_dict(sp_raw)
        if nsp is not None:
            if nsp["span_id"]:
                spans_by_id[nsp["span_id"]] = nsp
            ordered_input_spans.append(nsp)

    for ht_raw in raw_hot_tail_seq:
        nsp = _normalize_span_dict(ht_raw)
        if nsp is not None:
            nsp["raw_fallback"] = True
            if nsp["span_id"]:
                explicit_hot_tail_ids.add(nsp["span_id"])
                spans_by_id.setdefault(nsp["span_id"], nsp)
            ordered_input_spans.append(nsp)

    # Normalize summaries / blocks
    raw_summaries_seq = _get_field(payload, "summaries", None)
    if raw_summaries_seq is None:
        raw_summaries_seq = _get_field(payload, "blocks", ()) or ()

    all_sbs: list[tuple[int, dict[str, Any]]] = []
    inline_standing_sbs: list[dict[str, Any]] = []
    all_bound_span_ids: set[str] = set()
    for idx, sb_raw in enumerate(raw_summaries_seq or ()):
        nsb = _normalize_sb_dict(sb_raw)
        if nsb is None:
            continue
        for sid in nsb["spans"]:
            all_bound_span_ids.add(sid)
        for emb in nsb["_embedded_spans"]:
            if emb["span_id"]:
                all_bound_span_ids.add(emb["span_id"])
                spans_by_id.setdefault(emb["span_id"], emb)
        if nsb["standing"] and not _get_field(sb_raw, "standing_semantic_hit", False):
            inline_standing_sbs.append(nsb)
        else:
            all_sbs.append((idx, nsb))

    # 2. [STANDING] woken standing directives (never consuming top_k history slots)
    raw_standing = list(_get_field(payload, "standing_blocks", ()) or ())
    if not raw_standing and inline_standing_sbs:
        raw_standing = inline_standing_sbs

    standing_items: list[RenderedClusterItem] = []
    standing_lines: list[str] = []
    seen_standing_gids: set[str] = set()
    for st_raw in raw_standing:
        if (
            options.standing_max_slots is not None
            and len(standing_items) >= options.standing_max_slots
        ):
            break
        gid = str(_get_field(st_raw, "global_id", "") or "").strip()
        if gid and gid in seen_standing_gids:
            continue
        txt = clean_sb_summary_text(str(_get_field(st_raw, "text", "") or ""))
        if not txt:
            continue
        st_quote_parts: list[str] = []
        for q in _get_field(st_raw, "spans", ()) or ():
            if isinstance(q, str):
                all_bound_span_ids.add(q)
                if q in spans_by_id:
                    qsp = spans_by_id[q]
                    q_lbl = format_speaker_header(
                        str(qsp.get("speaker") or ""),
                        str(qsp.get("role") or ""),
                    )
                    st_quote_parts.append(f"{q_lbl}: {qsp['full_text']}")
            else:
                nq = _normalize_span_dict(q)
                if nq is not None:
                    if nq["span_id"]:
                        all_bound_span_ids.add(nq["span_id"])
                    nq_lbl = format_speaker_header(
                        str(nq.get("speaker") or ""),
                        str(nq.get("role") or ""),
                    )
                    st_quote_parts.append(f"{nq_lbl}: {nq['full_text']}")
        ts = str(_get_field(st_raw, "timestamp", "") or "").strip()
        ts_part = f"[{ts}] " if ts else ""
        gid_part = f"({gid}) " if gid else ""
        line = f"- {ts_part}{gid_part}{txt}"
        if st_quote_parts:
            line = line + "\n    " + "\n    ".join(st_quote_parts)
        standing_lines.append(line)
        if gid:
            seen_standing_gids.add(gid)
        standing_items.append(
            RenderedClusterItem(
                section="standing",
                item_id=f"standing:{gid}" if gid else f"standing:{len(standing_items) + 1}",
                timestamp=ts,
                text=line,
                metadata={
                    "kind": "standing",
                    "global_id": gid,
                    "facets": list(_get_field(st_raw, "facets", ()) or ()),
                },
            )
        )

    if standing_lines:
        sections["STANDING"] = "[STANDING]\n" + "\n".join(standing_lines)

    # 3. [CONFLICT] & [HISTORY]: Select SBs (including updates & conflict peers).
    # Connected conflict components with >= 2 visible contradicting SBs AND at least one
    # direct-seed anchor render side-by-side in chronological order inside the dedicated
    # [CONFLICT] peer section (neutral factual header, user-evidence priority, ZERO editorial
    # stamps in SB/span text, ZERO duplication in [HISTORY]); non-anchor background conflict
    # pairs and orphan conflict SBs remain chronologically in [HISTORY].
    raw_conflict_pairs = _get_field(payload, "conflict_pairs", ()) or ()
    ranked_selected_sbs = _select_top_k_sbs_with_dag(
        all_sbs,
        conflict_pairs=raw_conflict_pairs,
        top_k=top_k,
    )

    by_gid_selected: dict[str, tuple[int, dict[str, Any]]] = {
        sb["global_id"]: (idx, sb) for idx, sb in ranked_selected_sbs
    }
    conflict_peer_map: dict[str, set[str]] = {}
    for pair in raw_conflict_pairs:
        if isinstance(pair, (list, tuple)) and len(pair) >= 2:
            a_id, b_id = str(pair[0]).strip(), str(pair[1]).strip()
            if a_id and b_id and a_id != b_id:
                conflict_peer_map.setdefault(a_id, set()).add(b_id)
                conflict_peer_map.setdefault(b_id, set()).add(a_id)
    for _, sb in ranked_selected_sbs:
        for peer in sb.get("conflict_with", ()):
            p_str = str(peer).strip()
            if p_str and p_str != sb["global_id"]:
                conflict_peer_map.setdefault(sb["global_id"], set()).add(p_str)
                conflict_peer_map.setdefault(p_str, set()).add(sb["global_id"])

    visible_conflict_adj: dict[str, set[str]] = {}
    for gid in by_gid_selected:
        vis_peers = {
            p for p in conflict_peer_map.get(gid, ()) if p in by_gid_selected and p != gid
        }
        if vis_peers:
            visible_conflict_adj[gid] = vis_peers

    conflict_components: list[list[dict[str, Any]]] = []
    visited_cf: set[str] = set()
    for gid in sorted(visible_conflict_adj, key=_gid_num):
        if gid in visited_cf:
            continue
        comp_gids: list[str] = []
        stack = [gid]
        visited_cf.add(gid)
        while stack:
            cur = stack.pop()
            comp_gids.append(cur)
            for nb in visible_conflict_adj.get(cur, ()):
                if nb not in visited_cf:
                    visited_cf.add(nb)
                    stack.append(nb)
        if len(comp_gids) >= 2:
            comp_indexed = [by_gid_selected[g] for g in comp_gids]
            if any(
                bool(sb.get("direct_seed", not sb.get("context_only", False)))
                for _, sb in comp_indexed
            ):
                conflict_components.append(sort_sbs_chronologically(comp_indexed, spans_by_id))

    conflict_components.sort(
        key=lambda comp: _sb_chrono_tuple(
            comp[0], spans_by_id, by_gid_selected[comp[0]["global_id"]][0]
        )
    )
    conflict_gid_set: set[str] = {
        sb["global_id"] for comp in conflict_components for sb in comp
    }
    history_selected_sbs = [
        (idx, sb) for idx, sb in ranked_selected_sbs if sb["global_id"] not in conflict_gid_set
    ]

    # Collect uncompiled [HOT_TAIL] spans
    hot_tail_spans: list[dict[str, Any]] = []
    seen_ht_keys: set[str] = set()
    for idx, sp_d in enumerate(ordered_input_spans):
        sid = sp_d["span_id"]
        is_ht = (
            bool(sp_d.get("raw_fallback"))
            or (sid in explicit_hot_tail_ids)
            or (not sid)
            or (sid not in all_bound_span_ids)
        )
        if not is_ht:
            continue
        dedup_k = sid if sid else f"anon:{idx}:{sp_d['full_text'][:48]}"
        if dedup_k in seen_ht_keys:
            continue
        seen_ht_keys.add(dedup_k)
        hot_tail_spans.append(sp_d)

    all_items: list[RenderedClusterItem] = [*forget_items, *standing_items]
    nested_span_total = 0
    guarded_span_total = 0
    conflict_sb_total = 0

    if conflict_components:
        conflict_blocks: list[str] = []
        for comp_idx, comp_sbs in enumerate(conflict_components):
            comp_clusters: list[str] = []
            for sb in comp_sbs:
                gid = sb["global_id"]
                c_txt, sids, sp_cnt, gd_cnt = render_sb_cluster(
                    sb,
                    spans_by_id,
                    options=options,
                    conflict_user_primary=True,
                )
                comp_clusters.append(c_txt)
                nested_span_total += sp_cnt
                guarded_span_total += gd_cnt
                conflict_sb_total += 1
                vis_cf_peers = sorted(visible_conflict_adj.get(gid, ()), key=_gid_num)
                all_items.append(
                    RenderedClusterItem(
                        section="conflict",
                        item_id=f"conflict:{gid}",
                        timestamp=sb.get("timestamp", ""),
                        text=c_txt,
                        span_ids=sids,
                        metadata={
                            "kind": "conflict",
                            "global_id": gid,
                            "session_id": sb.get("session_id", ""),
                            "facets": list(sb.get("facets", ())),
                            "updates": list(sb.get("updates", ())),
                            "updated_by": list(sb.get("updated_by", ())),
                            "after": list(sb.get("after", ())),
                            "continued_by": list(sb.get("continued_by", ())),
                            "conflict_with": vis_cf_peers,
                            "conflict_cluster": comp_idx,
                            "context_only": bool(sb.get("context_only", False)),
                            "z_score": sb.get("z_score", 0.0),
                        },
                    )
                )
            conflict_blocks.append("\n".join(comp_clusters))
        sections["CONFLICT"] = f"{CONFLICT_SECTION_HEADER}\n" + "\n\n".join(conflict_blocks)

    if history_selected_sbs:
        ordered_hist_sbs = sort_sbs_chronologically(history_selected_sbs, spans_by_id)
        hist_clusters: list[str] = []
        for sb in ordered_hist_sbs:
            gid = sb["global_id"]
            c_txt, sids, sp_cnt, gd_cnt = render_sb_cluster(
                sb,
                spans_by_id,
                options=options,
            )
            hist_clusters.append(c_txt)
            nested_span_total += sp_cnt
            guarded_span_total += gd_cnt
            cf_peers = sorted(conflict_peer_map.get(gid, ()), key=_gid_num)
            all_items.append(
                RenderedClusterItem(
                    section="history",
                    item_id=f"sb:{gid}",
                    timestamp=sb.get("timestamp", ""),
                    text=c_txt,
                    span_ids=sids,
                    metadata={
                        "kind": "summary",
                        "global_id": gid,
                        "session_id": sb.get("session_id", ""),
                        "facets": list(sb.get("facets", ())),
                        "updates": list(sb.get("updates", ())),
                        "updated_by": list(sb.get("updated_by", ())),
                        "after": list(sb.get("after", ())),
                        "continued_by": list(sb.get("continued_by", ())),
                        "conflict_with": cf_peers,
                        "context_only": bool(sb.get("context_only", False)),
                        "z_score": sb.get("z_score", 0.0),
                    },
                )
            )
        sections["HISTORY"] = "[HISTORY]\n" + "\n".join(hist_clusters)

    # 4. [HOT_TAIL] uncompiled recent spans in chronological order
    if hot_tail_spans:
        def _ht_chrono_key(item: tuple[int, dict[str, Any]]) -> tuple[int, float, int, int, int]:
            ht_i, sp_d = item
            ep = _parse_ts_epoch(sp_d.get("timestamp"))
            m_i, p_i = _span_pos(sp_d)
            return (0 if ep is not None else 1, ep if ep is not None else 0.0, m_i, p_i, ht_i)

        ordered_ht = [sp_d for _, sp_d in sorted(enumerate(hot_tail_spans), key=_ht_chrono_key)]
        ht_lines: list[str] = []
        for ht_i, sp_d in enumerate(ordered_ht):
            body, was_guarded = guard_span_for_host_limit(
                sp_d["full_text"],
                span_id=sp_d["span_id"],
                max_chars=options.host_max_item_chars,
            )
            if was_guarded:
                guarded_span_total += 1
            line = _format_span_line(sp_d, text=body, indent="- ")
            ht_lines.append(line)
            sid = sp_d["span_id"] or f"ht_{ht_i + 1}"
            all_items.append(
                RenderedClusterItem(
                    section="hot_tail",
                    item_id=f"hot_tail:{sid}",
                    timestamp=sp_d.get("timestamp", ""),
                    text=line,
                    span_ids=(sp_d["span_id"],) if sp_d["span_id"] else (),
                    metadata={
                        "kind": "hot_tail_span",
                        "span_id": sp_d["span_id"],
                        "session_id": sp_d.get("session_id", ""),
                        "role": sp_d.get("role", ""),
                        "source_kind": sp_d.get("source_kind", ""),
                    },
                )
            )
        sections["HOT_TAIL"] = "[HOT_TAIL]\n" + "\n".join(ht_lines)

    ordered_section_texts = [
        sections[sec_name]
        for sec_name in ("FORGET", "STANDING", "CONFLICT", "HISTORY", "HOT_TAIL")
        if sec_name in sections
    ]
    full_text = "\n\n".join(ordered_section_texts)
    if options.host_max_total_chars is not None and len(full_text) > options.host_max_total_chars:
        full_text = full_text[: max(0, options.host_max_total_chars - 1)].rstrip() + "…"

    return RenderedEvidenceContext(
        text=full_text,
        profile=options.profile,
        abstained=False,
        sections=sections,
        items=tuple(all_items),
        stats={
            "total_chars": len(full_text),
            "forget_count": len(forget_items),
            "standing_count": len(standing_items),
            "history_sb_count": len(history_selected_sbs),
            "conflict_sb_count": conflict_sb_total,
            "hot_tail_span_count": len(hot_tail_spans),
            "nested_span_count": nested_span_total,
            "host_guarded_span_count": guarded_span_total,
        },
    )


@dataclass(frozen=True)
class SearchPresentation:
    """Final D4 presentation output combining rendered text, sections, `data` items, and hot-tail spans."""

    rendered_context: str
    rendered_sections: dict[str, str]
    data_items: list[dict[str, Any]]
    hot_tail_spans: list[dict[str, Any]]


def assemble_search_presentation(
    *, abstained: bool, include_spans: bool, query: str,
    summaries: Sequence[Mapping[str, Any]], spans: Sequence[Mapping[str, Any]],
    standing_blocks: Sequence[Mapping[str, Any]], forget_tombstones: Sequence[Mapping[str, Any]],
    conflict_pairs: Sequence[Sequence[str]], macro_overview: Mapping[str, Any] | None = None,
    top_k: int | None = None,
) -> SearchPresentation:
    """Render D3 evidence into D4 LLM context, structured sections, and OpenAI/MCP `data` items."""
    hot_tail_spans_out = [dict(sp_d) for sp_d in spans if sp_d.get("hot_tail")] if (include_spans and not abstained) else []
    d4_ctx = render_evidence_for_llm(
        {
            "abstained": abstained, "forget_tombstones": forget_tombstones, "standing_blocks": standing_blocks,
            "summaries": summaries, "spans": spans if include_spans else [],
            "hot_tail_spans": hot_tail_spans_out if include_spans else [], "conflict_pairs": conflict_pairs,
        },
        query=query.strip(),
        top_k=top_k,
    )
    summary_by_gid = {str(s["global_id"]): s for s in summaries}
    standing_by_gid = {str(sb_st["global_id"]): sb_st for sb_st in standing_blocks}
    data_items: list[dict[str, Any]] = []
    macro_inserted = False
    macro_item: dict[str, Any] | None = None
    if not abstained and macro_overview is not None and macro_overview.get("rendered_text"):
        macro_txt = str(macro_overview["rendered_text"])
        macro_item = {
            "id": "macro:overview", "text": macro_txt, "content": macro_txt, "timestamp": "",
            "metadata": {
                "kind": "macro_overview",
                "tree_count": len(macro_overview.get("trees") or ()),
                "stretch_count": len(macro_overview.get("stretches") or ()),
                "timeline_count": len(macro_overview.get("timeline") or ()),
            },
        }
    for it in d4_ctx.items:
        meta_d: dict[str, Any] = dict(it.metadata)
        kind = str(meta_d.get("kind") or "")
        if macro_item is not None and not macro_inserted and kind in ("conflict", "summary", "hot_tail_span"):
            data_items.append(macro_item)
            macro_inserted = True
        if it.span_ids:
            meta_d["span_ids"] = list(it.span_ids)
        if kind == "standing":
            meta_d["pinned_standing"] = True
            st_orig = standing_by_gid.get(str(meta_d.get("global_id") or ""))
            if st_orig is not None and "session_id" in st_orig:
                meta_d.setdefault("session_id", st_orig["session_id"])
        elif kind in ("summary", "conflict"):
            s_orig = summary_by_gid.get(str(meta_d.get("global_id") or ""))
            if s_orig is not None:
                if s_orig.get("occurred_at_hint"):
                    meta_d["occurred_at_hint"] = s_orig["occurred_at_hint"]
                if "decision_prob" in s_orig:
                    meta_d["decision_prob"] = s_orig["decision_prob"]
        elif kind == "hot_tail_span":
            meta_d["hot_tail"] = True
        data_items.append({"id": it.item_id, "text": it.text, "content": it.text, "timestamp": it.timestamp, "metadata": meta_d})
    if macro_item is not None and not macro_inserted:
        data_items.append(macro_item)

    rendered_sections = dict(d4_ctx.sections)
    rendered_context = d4_ctx.text
    if macro_item is not None:
        macro_sec = f"[MACRO_OVERVIEW]\n{macro_item['text']}"
        rendered_sections["MACRO_OVERVIEW"] = macro_sec
        rendered_context = f"{macro_sec}\n\n{rendered_context}" if rendered_context else macro_sec
    return SearchPresentation(rendered_context, rendered_sections, data_items, hot_tail_spans_out)


__all__ = [
    "BENCHMARK_STRUCTURED_OPTIONS",
    "CONFLICT_SECTION_HEADER",
    "D4RenderOptions",
    "D4_RENDER_PROFILES",
    "NATIVE_UNBOUNDED_OPTIONS",
    "RenderedClusterItem",
    "RenderedEvidenceContext",
    "SearchPresentation",
    "assemble_search_presentation",
    "clean_sb_summary_text",
    "format_message_time_range",
    "format_speaker_header",
    "guard_span_for_host_limit",
    "render_evidence_for_llm",
    "render_sb_cluster",
    "resolve_d4_options",
    "sort_sbs_chronologically",
]
