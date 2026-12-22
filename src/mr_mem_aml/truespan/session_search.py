"""Native MR-Mem TrueSpan raw-span session_search engine (zero-LLM, warm-layer verbatim recall).

Provides first-class verbatim, keyword/BM25, regex, coordinate-range, and warm-tail
retrieval directly over unsealed ``TrueSpanStore`` raw spans (``is_sealed == 0``),
explicitly covering both ``is_noop == 1`` daily dialogue turns and orphan spans not
bound to any active semantic block.

Absolute security invariants:
1. ``is_sealed == 1`` forgotten spans are 100% physically excluded in every query mode,
   coordinate replay, warm-tail fetch, and ``±context_turns`` neighbor expansion.
2. Every unsealed span passes through ``colocated_redaction.build_colocated_span_redactor``
   BEFORE matching, scoring, or rendering (zero existence-oracle leak for forgotten phrases
   co-located with active siblings).
3. ``as_of`` temporal cutoff and ``scope`` filtering are enforced across hits, context
   expansion, and warm-tail readout.
4. ``read_tier == "abstract_only"`` (or ``disallow_raw_spans=True``) fails closed with
   ``ForbiddenRequest`` (``PermissionError`` / HTTP 403).
"""

from __future__ import annotations

import hashlib
import re
import threading
import weakref
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from .colocated_redaction import build_colocated_span_redactor
from .engine import SaturatedBM25, TrueSpanStore
from .security import (
    ForbiddenRequest,
    InvalidRequest,
    extract_explicit_user_id,
    span_matches_tenant_and_scope,
)
from .segmenter import Span

VALID_MATCH_MODES: frozenset[str] = frozenset({"hybrid", "literal", "regex"})
VALID_ROLES: frozenset[str] = frozenset({"user", "assistant", "system", "tool"})

DEFAULT_LIMIT: int = 12
MAX_LIMIT: int = 100
DEFAULT_MAX_CHARS: int = 8000
MIN_MAX_CHARS: int = 200
MAX_MAX_CHARS: int = 64000
MAX_CONTEXT_TURNS: int = 3
MAX_RECENT_TURNS: int = 200
MAX_QUERY_LEN: int = 2048
MAX_REGEX_LEN: int = 256
MAX_REGEX_QUANTIFIERS: int = 16
MAX_REGEX_UNBOUNDED_WILDCARDS: int = 2
MAX_REGEX_UNBOUNDED_TOTAL: int = 6
MAX_REGEX_REPEAT_BOUND: int = 100
MAX_REGEX_NESTING: int = 5

_MSG_COORD_RE = re.compile(r"^[mM]?(\d+)(?:\.\d+)?$")
_BACKREF_RE = re.compile(r"(?<!\\)(?:\\\\)*(\\[1-9]|\(\?P=)")
_LOOKAROUND_RE = re.compile(r"(?<!\\)(?:\\\\)*\(\?(?:=|!|<=|<!)")
_REPEAT_BOUND_RE = re.compile(r"\{(\d+)(?:,(\d*))?\}")

_BM25_CACHE_LOCK = threading.Lock()
_BM25_CACHE: weakref.WeakKeyDictionary[TrueSpanStore, tuple[tuple[Any, ...], SaturatedBM25]] = (
    weakref.WeakKeyDictionary()
)


@dataclass(frozen=True, slots=True)
class SessionSearchParams:
    query: str
    match_mode: str
    session_id: str | None
    scope: str | None
    time_from_raw: str | None
    time_to_raw: str | None
    time_from_ep: float | None
    time_to_ep: float | None
    msg_from_raw: str | int | None
    msg_to_raw: str | int | None
    msg_from_idx: int | None
    msg_to_idx: int | None
    recent_turns: int | None
    context_turns: int
    roles: frozenset[str] | None
    as_of_raw: str | None
    as_of_ep: float | None
    limit: int
    max_chars: int
    explicit_user_id: str | None = None


@dataclass(slots=True)
class _TurnSlot:
    session_id: str
    msg_idx: int
    pos_in_session: int
    visible: bool
    msg_id: str = ""
    role: str = ""
    speaker: str = ""
    timestamp: str = ""
    timestamp_ep: float | None = None
    span_ids: tuple[str, ...] = ()
    span_ords: tuple[int, ...] = ()
    safe_texts: tuple[str, ...] = ()
    joined_text: str = ""
    is_noop: bool = False
    asset_refs: tuple[dict[str, Any], ...] = ()


def _parse_iso_epoch(ts: str | None, *, end_of_day: bool = True) -> float | None:
    if not ts or not str(ts).strip():
        return None
    raw = str(ts).strip()
    if len(raw) == 10 and raw[4] == "-" and raw[7] == "-":
        raw = raw + ("T23:59:59.999999+00:00" if end_of_day else "T00:00:00+00:00")
    dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.timestamp()


def _parse_msg_coord(raw: Any, field_name: str) -> tuple[str | int | None, int | None]:
    if raw is None:
        return None, None
    if isinstance(raw, bool):
        raise InvalidRequest(f"{field_name} must be an integer or message ID string")
    if isinstance(raw, int):
        if raw < 0:
            raise InvalidRequest(f"{field_name} must be >= 0")
        return raw, raw
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return None, None
        m = _MSG_COORD_RE.match(s)
        if m:
            return s, int(m.group(1))
        return s, None
    raise InvalidRequest(f"{field_name} must be an integer or message ID string")


def _is_wildcard_char_class(body: str) -> bool:
    return body in (r"\s\S", r"\S\s", r"\w\W", r"\W\w", r"\d\D", r"\D\d")


def _atoms_may_overlap(atom_a: str, wild_a: bool, atom_b: str, wild_b: bool) -> bool:
    if wild_a or wild_b:
        return True
    if atom_a == atom_b:
        return True
    if atom_a.startswith("(") or atom_b.startswith("("):
        return True
    if r"\w" in (atom_a, atom_b):
        other = atom_b if atom_a == r"\w" else atom_a
        if other in (r"\w", r"\d", r"\S") or other.startswith("[") or (len(other) == 1 and (other.isalnum() or other == "_")):
            return True
    if r"\S" in (atom_a, atom_b) or r"\D" in (atom_a, atom_b) or r"\W" in (atom_a, atom_b):
        return True
    return False


def _validate_and_compile_regex(pattern: str) -> re.Pattern[str]:
    """Compile a user regex with strict length, construct, and ReDoS complexity guards."""
    if not pattern:
        raise InvalidRequest("regex query must be nonempty")
    if len(pattern) > MAX_REGEX_LEN:
        raise InvalidRequest(f"regex query exceeds maximum length of {MAX_REGEX_LEN} chars")
    if _BACKREF_RE.search(pattern):
        raise InvalidRequest("regex backreferences are not permitted")
    if _LOOKAROUND_RE.search(pattern):
        raise InvalidRequest("regex lookarounds are not permitted")

    for bm in _REPEAT_BOUND_RE.finditer(pattern):
        lo = int(bm.group(1))
        hi = int(bm.group(2)) if bm.group(2) else lo
        if lo > MAX_REGEX_REPEAT_BOUND or hi > MAX_REGEX_REPEAT_BOUND:
            raise InvalidRequest(
                f"regex repetition bound exceeds maximum of {MAX_REGEX_REPEAT_BOUND}"
            )

    # Structural scan: detect nested quantifiers, alternation-in-quantified-group (at any depth),
    # optional-in-quantified-group, deep grouping, quantifier flooding, and overlapping unbounded
    # quantifiers (polynomial/exponential backtracking).
    in_char_class = False
    cc_start = -1
    quantifier_count = 0
    unbounded_wildcard_count = 0
    unbounded_total_count = 0
    # Each stack frame records [has_quantifier_inside, has_alternation_inside, start_idx]
    group_stack: list[list[Any]] = []
    last_atom_start = -1
    last_atom_text = ""
    last_atom_is_wildcard = False
    last_unbounded_end = -1
    last_unbounded_atom = ""
    last_unbounded_is_wildcard = False
    prev_was_quantifier = False
    n = len(pattern)
    i = 0
    while i < n:
        ch = pattern[i]
        if in_char_class:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == "]":
                in_char_class = False
                last_atom_start = cc_start
                last_atom_text = pattern[cc_start : i + 1]
                last_atom_is_wildcard = _is_wildcard_char_class(pattern[cc_start + 1 : i])
                prev_was_quantifier = False
            i += 1
            continue
        if ch == "\\":
            if i + 1 < n:
                last_atom_start = i
                last_atom_text = pattern[i : i + 2]
                last_atom_is_wildcard = False
                prev_was_quantifier = False
                i += 2
            else:
                i += 1
            continue
        if ch == "[":
            in_char_class = True
            cc_start = i
            prev_was_quantifier = False
            i += 1
            continue
        if ch == "(":
            group_stack.append([False, False, i])
            if len(group_stack) > MAX_REGEX_NESTING:
                raise InvalidRequest(
                    f"regex group nesting exceeds maximum depth of {MAX_REGEX_NESTING}"
                )
            prev_was_quantifier = False
            i += 1
            continue
        if ch == "|":
            if group_stack:
                group_stack[-1][1] = True
            prev_was_quantifier = False
            i += 1
            continue
        if ch == ")":
            frame = group_stack.pop() if group_stack else [False, False, i]
            # Check if this closed group is immediately quantified
            nxt = pattern[i + 1] if i + 1 < n else ""
            group_quantified = nxt in ("*", "+", "{")
            if group_quantified and (frame[0] or frame[1]):
                raise InvalidRequest(
                    "unsafe regex rejected: quantified group containing quantifier or alternation"
                )
            if group_stack:
                if frame[0] or group_quantified:
                    group_stack[-1][0] = True
                if frame[1]:
                    group_stack[-1][1] = True
            last_atom_start = int(frame[2])
            last_atom_text = pattern[last_atom_start : i + 1]
            last_atom_is_wildcard = False
            prev_was_quantifier = False
            i += 1
            continue
        if ch in ("*", "+", "?", "{"):
            is_repeat = ch in ("*", "+")
            is_unbounded = ch in ("*", "+")
            q_end = i + 1
            if ch == "?":
                # Ignore group-extension prefixes `(?...` and lazy modifiers (`*?`, `+?`, `??`, `}?)`
                if (i > 0 and pattern[i - 1] == "(") or prev_was_quantifier:
                    prev_was_quantifier = False
                    i += 1
                    continue
                # Optional quantifier (e.g. `a?` inside `(a?a)+$`) makes enclosing group variable-length
                if group_stack:
                    group_stack[-1][0] = True
                prev_was_quantifier = True
                i += 1
                continue
            if ch == "{":
                m_rep = _REPEAT_BOUND_RE.match(pattern, i)
                if m_rep:
                    is_repeat = True
                    q_end = m_rep.end()
                    lo_v = int(m_rep.group(1))
                    hi_s = m_rep.group(2)
                    if hi_s is None and lo_v <= 1:
                        is_repeat = False
                    elif hi_s == "":
                        is_unbounded = True
                else:
                    last_atom_start = i
                    last_atom_text = ch
                    last_atom_is_wildcard = False
                    prev_was_quantifier = False
                    i += 1
                    continue
            if is_repeat:
                quantifier_count += 1
                if quantifier_count > MAX_REGEX_QUANTIFIERS:
                    raise InvalidRequest(
                        f"regex contains too many quantifiers (max {MAX_REGEX_QUANTIFIERS})"
                    )
                if group_stack:
                    group_stack[-1][0] = True
                # Reject immediately stacked quantifiers like a++ or a*+ (except lazy ??)
                nxt = pattern[q_end] if q_end < n else ""
                if ch in ("*", "+") and nxt in ("*", "+"):
                    raise InvalidRequest("unsafe regex rejected: stacked quantifiers")
            if is_unbounded:
                unbounded_total_count += 1
                if unbounded_total_count > MAX_REGEX_UNBOUNDED_TOTAL:
                    raise InvalidRequest(
                        f"unsafe regex rejected: too many unbounded quantifiers "
                        f"(max {MAX_REGEX_UNBOUNDED_TOTAL})"
                    )
                if last_atom_is_wildcard:
                    unbounded_wildcard_count += 1
                    if unbounded_wildcard_count > MAX_REGEX_UNBOUNDED_WILDCARDS:
                        raise InvalidRequest(
                            f"unsafe regex rejected: too many unbounded wildcard quantifiers "
                            f"(max {MAX_REGEX_UNBOUNDED_WILDCARDS})"
                        )
                if (
                    last_unbounded_end >= 0
                    and last_atom_start == last_unbounded_end
                    and _atoms_may_overlap(
                        last_unbounded_atom,
                        last_unbounded_is_wildcard,
                        last_atom_text,
                        last_atom_is_wildcard,
                    )
                ):
                    raise InvalidRequest(
                        "unsafe regex rejected: adjacent overlapping unbounded quantifiers"
                    )
                adj_end = q_end + 1 if (q_end < n and pattern[q_end] == "?") else q_end
                last_unbounded_end = adj_end
                last_unbounded_atom = last_atom_text
                last_unbounded_is_wildcard = last_atom_is_wildcard
            prev_was_quantifier = is_repeat
            i = q_end
            continue
        last_atom_start = i
        last_atom_text = ch
        last_atom_is_wildcard = ch == "."
        prev_was_quantifier = False
        i += 1

    try:
        return re.compile(pattern, re.IGNORECASE)
    except re.error as exc:
        raise InvalidRequest(f"invalid regex pattern: {exc}") from exc


def enforce_session_search_access(
    payload: Mapping[str, Any],
    *,
    enforced_read_tier: str | None = None,
) -> None:
    """Fail closed with ``ForbiddenRequest`` (HTTP 403) for abstract-only callers."""
    if enforced_read_tier == "abstract_only" or bool(payload.get("disallow_raw_spans", False)):
        raise ForbiddenRequest(
            "forbidden: abstract_only / disallow_raw_spans cannot access session_search"
        )


def parse_session_search_params(
    payload: Mapping[str, Any],
    *,
    enforced_read_tier: str | None = None,
) -> SessionSearchParams:
    if not isinstance(payload, Mapping):
        raise InvalidRequest("JSON object required")

    enforce_session_search_access(payload, enforced_read_tier=enforced_read_tier)

    raw_query = payload.get("query", "")
    if raw_query is None:
        query = ""
    elif isinstance(raw_query, str):
        query = raw_query.strip()
    else:
        raise InvalidRequest("query must be a string")
    if len(query) > MAX_QUERY_LEN:
        raise InvalidRequest(f"query exceeds maximum length of {MAX_QUERY_LEN} chars")

    raw_mode = payload.get("match_mode", "hybrid")
    if raw_mode is None:
        match_mode = "hybrid"
    elif isinstance(raw_mode, str) and raw_mode.strip():
        match_mode = raw_mode.strip().lower()
    else:
        raise InvalidRequest("match_mode must be a nonempty string")
    if match_mode not in VALID_MATCH_MODES:
        raise InvalidRequest(
            f"Unsupported match_mode {match_mode!r}; expected one of {sorted(VALID_MATCH_MODES)}"
        )

    raw_sid = payload.get("session_id")
    if raw_sid is None:
        raw_sid = payload.get("filter_session_id")
    if raw_sid is not None and not isinstance(raw_sid, str):
        raise InvalidRequest("session_id must be a string")
    session_id = raw_sid.strip() if isinstance(raw_sid, str) and raw_sid.strip() else None

    explicit_user_id = extract_explicit_user_id(payload)

    raw_scope = payload.get("scope")
    if raw_scope is not None and not isinstance(raw_scope, str):
        raise InvalidRequest("scope must be a string")
    scope = raw_scope.strip() if isinstance(raw_scope, str) and raw_scope.strip() else None

    time_from_raw = payload.get("time_from")
    time_to_raw = payload.get("time_to")
    if time_from_raw is not None and not isinstance(time_from_raw, str):
        raise InvalidRequest("time_from must be an ISO-8601 string")
    if time_to_raw is not None and not isinstance(time_to_raw, str):
        raise InvalidRequest("time_to must be an ISO-8601 string")
    time_from_s = (
        time_from_raw.strip() if isinstance(time_from_raw, str) and time_from_raw.strip() else None
    )
    time_to_s = (
        time_to_raw.strip() if isinstance(time_to_raw, str) and time_to_raw.strip() else None
    )
    try:
        time_from_ep = _parse_iso_epoch(time_from_s, end_of_day=False) if time_from_s else None
        time_to_ep = _parse_iso_epoch(time_to_s, end_of_day=True) if time_to_s else None
    except ValueError as exc:
        raise InvalidRequest(f"Invalid time_from/time_to ISO-8601 timestamp: {exc}") from exc
    if time_from_ep is not None and time_to_ep is not None and time_from_ep > time_to_ep:
        raise InvalidRequest("time_from must be <= time_to")

    as_of_raw = payload.get("as_of")
    if as_of_raw is not None and not isinstance(as_of_raw, str):
        raise InvalidRequest("as_of must be an ISO-8601 string")
    as_of_s = as_of_raw.strip() if isinstance(as_of_raw, str) and as_of_raw.strip() else None
    try:
        as_of_ep = _parse_iso_epoch(as_of_s, end_of_day=True) if as_of_s else None
    except ValueError as exc:
        raise InvalidRequest(f"Invalid as_of ISO-8601 timestamp: {exc}") from exc

    msg_from_raw, msg_from_idx = _parse_msg_coord(payload.get("msg_from"), "msg_from")
    msg_to_raw, msg_to_idx = _parse_msg_coord(payload.get("msg_to"), "msg_to")
    if msg_from_idx is not None and msg_to_idx is not None and msg_from_idx > msg_to_idx:
        raise InvalidRequest("msg_from must be <= msg_to")

    raw_recent = payload.get("recent_turns")
    recent_turns: int | None = None
    if raw_recent is not None:
        if isinstance(raw_recent, bool) or not isinstance(raw_recent, int):
            raise InvalidRequest("recent_turns must be an integer")
        if raw_recent < 1 or raw_recent > MAX_RECENT_TURNS:
            raise InvalidRequest(f"recent_turns must be between 1 and {MAX_RECENT_TURNS}")
        recent_turns = raw_recent

    raw_ctx = payload.get("context_turns", 1)
    if raw_ctx is None:
        context_turns = 1
    elif isinstance(raw_ctx, bool) or not isinstance(raw_ctx, int):
        raise InvalidRequest("context_turns must be an integer")
    elif raw_ctx < 0 or raw_ctx > MAX_CONTEXT_TURNS:
        raise InvalidRequest(f"context_turns must be between 0 and {MAX_CONTEXT_TURNS}")
    else:
        context_turns = raw_ctx

    raw_roles = payload.get("roles")
    roles: frozenset[str] | None = None
    if raw_roles is not None:
        if not isinstance(raw_roles, (list, tuple)):
            raise InvalidRequest("roles must be a list of role strings")
        cleaned_roles: list[str] = []
        for r in raw_roles:
            if not isinstance(r, str) or not r.strip():
                raise InvalidRequest("each role must be a nonempty string")
            rn = r.strip().lower()
            if rn not in VALID_ROLES:
                raise InvalidRequest(
                    f"Unsupported role {r!r}; expected subset of {sorted(VALID_ROLES)}"
                )
            cleaned_roles.append(rn)
        if cleaned_roles:
            roles = frozenset(cleaned_roles)

    raw_limit = payload.get("limit", DEFAULT_LIMIT)
    if raw_limit is None:
        limit = DEFAULT_LIMIT
    elif isinstance(raw_limit, bool) or not isinstance(raw_limit, int):
        raise InvalidRequest("limit must be an integer")
    elif raw_limit < 1 or raw_limit > MAX_LIMIT:
        raise InvalidRequest(f"limit must be between 1 and {MAX_LIMIT}")
    else:
        limit = raw_limit

    raw_max_chars = payload.get("max_chars", DEFAULT_MAX_CHARS)
    if raw_max_chars is None:
        max_chars = DEFAULT_MAX_CHARS
    elif isinstance(raw_max_chars, bool) or not isinstance(raw_max_chars, int):
        raise InvalidRequest("max_chars must be an integer")
    elif raw_max_chars < MIN_MAX_CHARS or raw_max_chars > MAX_MAX_CHARS:
        raise InvalidRequest(
            f"max_chars must be between {MIN_MAX_CHARS} and {MAX_MAX_CHARS}"
        )
    else:
        max_chars = raw_max_chars

    has_coord = any(
        x is not None for x in (session_id, time_from_s, time_to_s, msg_from_raw, msg_to_raw)
    )
    if not query and recent_turns is None and not has_coord:
        raise InvalidRequest(
            "session_search requires a nonempty query, recent_turns, or at least one "
            "coordinate filter (session_id, time_from, time_to, msg_from, msg_to)"
        )

    if query and match_mode == "regex":
        _validate_and_compile_regex(query)

    return SessionSearchParams(
        query=query,
        match_mode=match_mode,
        session_id=session_id,
        scope=scope,
        time_from_raw=time_from_s,
        time_to_raw=time_to_s,
        time_from_ep=time_from_ep,
        time_to_ep=time_to_ep,
        msg_from_raw=msg_from_raw,
        msg_to_raw=msg_to_raw,
        msg_from_idx=msg_from_idx,
        msg_to_idx=msg_to_idx,
        recent_turns=recent_turns,
        context_turns=context_turns,
        roles=roles,
        as_of_raw=as_of_s,
        as_of_ep=as_of_ep,
        limit=limit,
        max_chars=max_chars,
        explicit_user_id=explicit_user_id,
    )


def empty_session_search_response(params: SessionSearchParams) -> dict[str, Any]:
    mode = (
        "query"
        if params.query
        else ("recent_turns" if params.recent_turns is not None else "coordinate_window")
    )
    return {
        "engine_mode": "truespan_v41",
        "mode": mode,
        "match_mode": params.match_mode,
        "query": params.query,
        "as_of": params.as_of_raw,
        "total_hits": 0,
        "total_windows": 0,
        "returned_turns": 0,
        "truncated": False,
        "windows": [],
    }


def _safe_parse_iso_epoch(ts: str | None, *, end_of_day: bool = True) -> float | None:
    try:
        return _parse_iso_epoch(ts, end_of_day=end_of_day)
    except ValueError:
        return None


def _get_or_build_unsealed_bm25(
    cache_key: Any,
    spans: Sequence[Span],
    excluded_ids: frozenset[str],
    safe_texts_by_ord: list[str],
) -> SaturatedBM25:
    """Build or reuse a per-store BM25 index strictly over unsealed visible redacted spans."""
    span_sig = hashlib.sha256(
        "\x00".join(
            f"{sp.span_id}:{len(safe_texts_by_ord[i])}"
            for i, sp in enumerate(spans)
            if sp.span_id not in excluded_ids
        ).encode("utf-8")
    ).hexdigest()[:16]
    redacted_digest = hashlib.sha256(
        "\x00".join(
            f"{i}:{safe_texts_by_ord[i]}"
            for i, sp in enumerate(spans)
            if sp.span_id not in excluded_ids and safe_texts_by_ord[i] != sp.full_text
        ).encode("utf-8")
    ).hexdigest()[:16]
    sealed_digest = hashlib.sha256(",".join(sorted(excluded_ids)).encode("utf-8")).hexdigest()[:16]
    sig = (len(spans), len(excluded_ids), span_sig, sealed_digest, redacted_digest)

    with _BM25_CACHE_LOCK:
        cached = _BM25_CACHE.get(cache_key) if cache_key is not None else None
        if cached is not None and cached[0] == sig:
            return cached[1]

    # Sealed / invisible spans get empty text so they never contribute DF/postings or scores.
    # SaturatedBM25 indexes tokens with len >= 2 (eliminating single-char CJK noise).
    docs = [
        "" if spans[i].span_id in excluded_ids else safe_texts_by_ord[i] for i in range(len(spans))
    ]
    bm25 = SaturatedBM25(docs, max_df_ratio=0.50)
    if cache_key is not None:
        with _BM25_CACHE_LOCK:
            try:
                _BM25_CACHE[cache_key] = (sig, bm25)
            except TypeError:
                pass
    return bm25


def _crop_centered(text: str, budget: int, center_offset: int | None = None) -> str:
    if len(text) <= budget:
        return text
    if budget <= 3:
        return text[:budget]
    if center_offset is None or center_offset <= 0:
        return text[: budget - 1].rstrip() + "…"
    half = (budget - 2) // 2
    start = max(0, center_offset - half)
    end = start + (budget - 2)
    if end > len(text):
        end = len(text)
        start = max(0, end - (budget - 2))
    prefix = "…" if start > 0 else ""
    suffix = "…" if end < len(text) else ""
    room = budget - len(prefix) - len(suffix)
    return prefix + text[start : start + max(1, room)] + suffix


def _format_turn_dict(
    slot: _TurnSlot,
    *,
    is_hit: bool,
    text_override: str | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "msg_id": slot.msg_id,
        "msg_idx": slot.msg_idx,
        "role": slot.role,
        "speaker": slot.speaker,
        "timestamp": slot.timestamp,
        "text": slot.joined_text if text_override is None else text_override,
        "span_ids": list(slot.span_ids),
        "is_hit": is_hit,
        "is_noop": slot.is_noop,
    }
    if slot.asset_refs:
        out["asset_refs"] = [dict(a) for a in slot.asset_refs]
    return out


def _resolve_non_numeric_msg_coord(
    raw_val: str | int | None,
    numeric_idx: int | None,
    spans: Sequence[Span],
) -> int | None:
    if numeric_idx is not None:
        return numeric_idx
    if not isinstance(raw_val, str) or not raw_val:
        return None
    for sp in spans:
        if sp.msg_id == raw_val or sp.span_id == raw_val:
            return sp.msg_idx
    return None


def execute_session_search(
    store: Any,
    payload: Mapping[str, Any],
    *,
    enforced_read_tier: str | None = None,
    scope_index: Mapping[str, Mapping[str, Any]] | None = None,
    redact_fn: Callable[[Span], str] | None = None,
    enforce_user: bool = False,
    bm25_cache_key: Any = None,
) -> dict[str, Any]:
    """Execute native zero-LLM raw-span ``session_search`` over a store or immutable snapshot."""
    params = parse_session_search_params(payload, enforced_read_tier=enforced_read_tier)
    spans = tuple(store.spans)
    if not spans:
        return empty_session_search_response(params)

    sealed_ids = frozenset(store.sealed_span_ids)
    noop_ids = frozenset(getattr(store, "noop_span_ids", ()))
    redactor = redact_fn if redact_fn is not None else build_colocated_span_redactor(store)

    filter_tenant_or_scope = enforce_user or params.scope is not None
    excluded_ids: frozenset[str]
    if filter_tenant_or_scope:
        excluded_ids = frozenset(
            sp.span_id
            for sp in spans
            if sp.span_id in sealed_ids
            or not span_matches_tenant_and_scope(
                sp.span_id,
                scope_index,
                user_id=params.explicit_user_id,
                scope=params.scope,
                enforce_user=enforce_user,
            )
        )
    else:
        excluded_ids = sealed_ids

    # Pre-compute redacted texts for all visible unsealed spans ONCE before any matching/scoring.
    safe_texts: list[str] = [
        "" if sp.span_id in excluded_ids else redactor(sp) for sp in spans
    ]

    coord_spans: Sequence[Span] = (
        tuple(sp for sp in spans if sp.span_id not in excluded_ids)
        if filter_tenant_or_scope
        else spans
    )
    msg_from_idx = _resolve_non_numeric_msg_coord(
        params.msg_from_raw, params.msg_from_idx, coord_spans
    )
    msg_to_idx = _resolve_non_numeric_msg_coord(
        params.msg_to_raw, params.msg_to_idx, coord_spans
    )
    if (
        (params.msg_from_raw is not None and msg_from_idx is None)
        or (params.msg_to_raw is not None and msg_to_idx is None)
    ):
        return empty_session_search_response(params)
    if msg_from_idx is not None and msg_to_idx is not None and msg_from_idx > msg_to_idx:
        raise InvalidRequest("msg_from must be <= msg_to")

    eff_time_to_ep = params.time_to_ep
    if params.as_of_ep is not None:
        eff_time_to_ep = (
            params.as_of_ep
            if eff_time_to_ep is None
            else min(eff_time_to_ep, params.as_of_ep)
        )

    # Step 1: Group ALL spans per session_id -> ordered msg slots.
    # Sealed / future / out-of-scope / cross-tenant slots remain with visible=False
    # so ±context_turns preserves exact turn distances while guaranteeing 0 leakage.
    by_sess_msg: dict[str, dict[int, list[int]]] = {}
    for ord_i, sp in enumerate(spans):
        by_sess_msg.setdefault(sp.session_id, {}).setdefault(sp.msg_idx, []).append(ord_i)

    session_timelines: dict[str, list[_TurnSlot]] = {}
    span_ord_to_slot: dict[int, _TurnSlot] = {}
    visible_span_ords: set[int] = set()

    for sess_id, msg_map in by_sess_msg.items():
        timeline: list[_TurnSlot] = []
        for pos, msg_idx in enumerate(sorted(msg_map.keys())):
            raw_ords = sorted(msg_map[msg_idx], key=lambda idx: (spans[idx].part_idx, idx))
            vis_ords: list[int] = []
            for oi in raw_ords:
                sp = spans[oi]
                if sp.span_id in excluded_ids:
                    continue
                if params.as_of_ep is not None:
                    sp_ep = _safe_parse_iso_epoch(sp.timestamp, end_of_day=True)
                    if sp_ep is not None and sp_ep > params.as_of_ep + 1e-6:
                        continue
                vis_ords.append(oi)

            if not vis_ords:
                timeline.append(
                    _TurnSlot(
                        session_id=sess_id,
                        msg_idx=msg_idx,
                        pos_in_session=pos,
                        visible=False,
                    )
                )
                continue

            first_sp = spans[vis_ords[0]]
            ts_ep: float | None = None
            try:
                ts_ep = _parse_iso_epoch(first_sp.timestamp, end_of_day=False)
            except ValueError:
                ts_ep = None
            s_texts = tuple(safe_texts[oi] for oi in vis_ords)
            s_ids = tuple(spans[oi].span_id for oi in vis_ords)
            span_assets_map = getattr(store, "span_assets", None) or {}
            slot_assets: list[dict[str, Any]] = []
            for sid in s_ids:
                if sid in sealed_ids:
                    continue
                for asset in span_assets_map.get(sid, ()):
                    if not getattr(asset, "is_sealed", False):
                        slot_assets.append(asset.to_dict(abstract_only=False))
            slot = _TurnSlot(
                session_id=sess_id,
                msg_idx=msg_idx,
                pos_in_session=pos,
                visible=True,
                msg_id=first_sp.msg_id,
                role=first_sp.role,
                speaker=first_sp.speaker,
                timestamp=first_sp.timestamp,
                timestamp_ep=ts_ep,
                span_ids=s_ids,
                span_ords=tuple(vis_ords),
                safe_texts=s_texts,
                joined_text="\n".join(s_texts),
                is_noop=all(sid in noop_ids for sid in s_ids),
                asset_refs=tuple(slot_assets),
            )
            timeline.append(slot)
            for oi in vis_ords:
                visible_span_ords.add(oi)
                span_ord_to_slot[oi] = slot
        session_timelines[sess_id] = timeline

    def _slot_passes_filters(slot: _TurnSlot) -> bool:
        if not slot.visible:
            return False
        if params.session_id is not None and slot.session_id != params.session_id:
            return False
        if params.roles is not None and slot.role.lower() not in params.roles:
            return False
        if msg_from_idx is not None and slot.msg_idx < msg_from_idx:
            return False
        if msg_to_idx is not None and slot.msg_idx > msg_to_idx:
            return False
        if params.time_from_ep is not None or params.time_to_ep is not None:
            if slot.timestamp_ep is None:
                return False
            if params.time_from_ep is not None and slot.timestamp_ep < params.time_from_ep - 1e-6:
                return False
            if eff_time_to_ep is not None and slot.timestamp_ep > eff_time_to_ep + 1e-6:
                return False
        return True

    # Step 2: Build candidate windows according to operating mode.
    raw_windows: list[dict[str, Any]] = []
    total_hits = 0

    if params.query:
        mode = "query"
        q_str = params.query
        q_low = q_str.lower()
        compiled_re = (
            _validate_and_compile_regex(q_str) if params.match_mode == "regex" else None
        )
        cache_key = bm25_cache_key if bm25_cache_key is not None else store
        bm_scores = (
            _get_or_build_unsealed_bm25(cache_key, spans, excluded_ids, safe_texts).raw_score(q_str)
            if params.match_mode == "hybrid"
            else None
        )
        hybrid_terms = (
            [t for t in re.split(r"\s+", q_low) if len(t) >= 2]
            if params.match_mode == "hybrid"
            else []
        )

        # Score each eligible visible turn
        hit_turns: list[tuple[float, _TurnSlot, list[str], int | None]] = []
        for timeline in session_timelines.values():
            for slot in timeline:
                if not _slot_passes_filters(slot):
                    continue
                best_turn_score = 0.0
                hit_sids: list[str] = []
                best_offset: int | None = None

                for oi, stxt in zip(slot.span_ords, slot.safe_texts, strict=True):
                    sp_score = 0.0
                    sp_offset: int | None = None
                    if params.match_mode == "literal":
                        low = stxt.lower()
                        pos_hit = low.find(q_low)
                        if pos_hit >= 0:
                            cnt = low.count(q_low)
                            exact_bonus = 1.0 if q_str in stxt else 0.0
                            density = len(q_low) / max(len(stxt), 1)
                            sp_score = 10.0 + min(cnt, 5) + exact_bonus + density
                            sp_offset = pos_hit
                    elif params.match_mode == "regex":
                        assert compiled_re is not None
                        matches = list(compiled_re.finditer(stxt))
                        if matches:
                            sp_score = (
                                10.0
                                + min(len(matches), 5)
                                + len(matches[0].group(0)) / max(len(stxt), 1)
                            )
                            sp_offset = matches[0].start()
                    else:
                        low = stxt.lower()
                        lit_sc = 0.0
                        pos_hit = low.find(q_low)
                        if pos_hit >= 0:
                            lit_sc = 8.0 + 0.5 * min(low.count(q_low), 4)
                            sp_offset = pos_hit
                        elif len(hybrid_terms) >= 2:
                            matched_terms = [t for t in hybrid_terms if t in low]
                            if matched_terms:
                                lit_sc = 3.0 * (len(matched_terms) / len(hybrid_terms))
                                sp_offset = low.find(matched_terms[0])
                        bm_val = float(bm_scores[oi]) if bm_scores is not None else 0.0
                        if lit_sc > 0.0 or bm_val > 0.0:
                            sp_score = lit_sc + bm_val
                            if sp_offset is None and bm_val > 0.0 and hybrid_terms:
                                for t in hybrid_terms:
                                    p_t = low.find(t)
                                    if p_t >= 0:
                                        sp_offset = p_t
                                        break

                    if sp_score > 0.0:
                        hit_sids.append(spans[oi].span_id)
                        total_hits += 1
                        if sp_score > best_turn_score:
                            best_turn_score = sp_score
                            best_offset = sp_offset

                # Cross-span phrase fallback for multi-part messages
                if not hit_sids and len(slot.span_ords) > 1:
                    if params.match_mode in ("literal", "hybrid"):
                        jlow = slot.joined_text.lower()
                        pos_j = jlow.find(q_low)
                        if pos_j >= 0:
                            best_turn_score = 9.0
                            hit_sids = list(slot.span_ids)
                            best_offset = pos_j
                            total_hits += len(hit_sids)
                    elif params.match_mode == "regex" and compiled_re is not None:
                        m_j = compiled_re.search(slot.joined_text)
                        if m_j:
                            best_turn_score = 9.0
                            hit_sids = list(slot.span_ids)
                            best_offset = m_j.start()
                            total_hits += len(hit_sids)

                if hit_sids and best_turn_score > 0.0:
                    hit_turns.append((best_turn_score, slot, hit_sids, best_offset))

        if not hit_turns:
            return empty_session_search_response(params)

        hit_turns.sort(key=lambda item: (-item[0], -item[1].span_ords[-1]))
        seed_cap = max(params.limit * 4, 48)
        selected_seeds = hit_turns[:seed_cap]

        # Expand ±context_turns within each session and merge overlapping/adjacent intervals
        by_sess_intervals: dict[str, list[tuple[int, int, float, list[str], dict[int, int | None]]]] = (
            {}
        )
        for score, slot, hit_sids, hit_offset in selected_seeds:
            tl = session_timelines[slot.session_id]
            lo = max(0, slot.pos_in_session - params.context_turns)
            hi = min(len(tl) - 1, slot.pos_in_session + params.context_turns)
            by_sess_intervals.setdefault(slot.session_id, []).append(
                (lo, hi, score, list(hit_sids), {slot.pos_in_session: hit_offset})
            )

        for sess_id, ivs in by_sess_intervals.items():
            tl = session_timelines[sess_id]
            ivs.sort(key=lambda x: (x[0], x[1]))
            merged: list[list[Any]] = []
            for lo, hi, sc, sids, offsets in ivs:
                if merged and lo <= merged[-1][1] + 1:
                    merged[-1][1] = max(merged[-1][1], hi)
                    merged[-1][2] = max(merged[-1][2], sc)
                    for sid in sids:
                        if sid not in merged[-1][3]:
                            merged[-1][3].append(sid)
                    merged[-1][4].update(offsets)
                else:
                    merged.append([lo, hi, sc, list(sids), dict(offsets)])

            for lo, hi, sc, sids, offsets in merged:
                win_slots: list[_TurnSlot] = []
                for pos in range(lo, hi + 1):
                    cand = tl[pos]
                    if not cand.visible:
                        continue
                    if params.roles is not None and cand.role.lower() not in params.roles:
                        continue
                    win_slots.append(cand)
                if not win_slots:
                    continue
                raw_windows.append(
                    {
                        "session_id": sess_id,
                        "slots": win_slots,
                        "hit_span_ids": sids,
                        "hit_positions": set(offsets.keys()),
                        "hit_offsets": offsets,
                        "score": round(float(sc), 4),
                        "sort_ord": win_slots[-1].span_ords[-1],
                    }
                )

        raw_windows.sort(key=lambda w: (-w["score"], -w["sort_ord"]))
    else:
        # Coordinate window replay or warm-tail recent_turns readout
        mode = "recent_turns" if params.recent_turns is not None else "coordinate_window"
        matched_slots: list[_TurnSlot] = [
            slot
            for tl in session_timelines.values()
            for slot in tl
            if _slot_passes_filters(slot)
        ]
        if not matched_slots:
            return empty_session_search_response(params)

        if params.recent_turns is not None:
            matched_slots.sort(
                key=lambda s: (
                    s.timestamp_ep if s.timestamp_ep is not None else -1.0,
                    s.span_ords[-1],
                ),
                reverse=True,
            )
            chosen_slots = list(reversed(matched_slots[: params.recent_turns]))
        else:
            matched_slots.sort(
                key=lambda s: (
                    s.timestamp_ep if s.timestamp_ep is not None else 0.0,
                    s.span_ords[0],
                )
            )
            chosen_slots = matched_slots

        total_hits = sum(len(s.span_ids) for s in chosen_slots)

        # Group contiguous same-session runs into structured windows
        grouped_runs: list[list[_TurnSlot]] = []
        for sl in chosen_slots:
            if grouped_runs and grouped_runs[-1][0].session_id == sl.session_id:
                grouped_runs[-1].append(sl)
            else:
                grouped_runs.append([sl])

        for run in grouped_runs:
            raw_windows.append(
                {
                    "session_id": run[0].session_id,
                    "slots": run,
                    "hit_span_ids": [],
                    "hit_positions": set(),
                    "hit_offsets": {},
                    "score": 0.0,
                    "sort_ord": run[-1].span_ords[-1],
                }
            )

    total_windows = len(raw_windows)
    truncated = False
    if total_windows > params.limit:
        truncated = True
        if mode == "recent_turns":
            raw_windows = raw_windows[-params.limit :]
        else:
            raw_windows = raw_windows[: params.limit]

    # Step 3: Enforce max_chars budget preserving hit-window integrity.
    final_windows: list[dict[str, Any]] = []
    used_chars = 0
    returned_turns = 0

    iter_windows = list(reversed(raw_windows)) if mode == "recent_turns" else raw_windows
    for w in iter_windows:
        slots: list[_TurnSlot] = w["slots"]
        hit_pos: set[int] = w["hit_positions"]
        hit_offsets: dict[int, int | None] = w["hit_offsets"]
        win_chars = sum(len(s.joined_text) for s in slots)
        rem = params.max_chars - used_chars

        chosen_turn_dicts: list[dict[str, Any]] = []
        chosen_slots_for_meta: list[_TurnSlot] = []

        if win_chars <= rem:
            for sl in slots:
                chosen_turn_dicts.append(_format_turn_dict(sl, is_hit=(sl.pos_in_session in hit_pos)))
                chosen_slots_for_meta.append(sl)
            used_chars += win_chars
        elif rem >= 60:
            truncated = True
            if mode == "query":
                # Keep hit turns first, then expand outward symmetrically to preserve context
                ordered_indices: list[int] = [
                    i for i, sl in enumerate(slots) if sl.pos_in_session in hit_pos
                ]
                non_hit = [i for i, sl in enumerate(slots) if sl.pos_in_session not in hit_pos]
                if ordered_indices:
                    anchor = ordered_indices[0]
                    non_hit.sort(key=lambda idx: abs(idx - anchor))
                ordered_indices.extend(non_hit)

                picked: dict[int, tuple[_TurnSlot, str]] = {}
                local_rem = rem
                for idx in ordered_indices:
                    sl = slots[idx]
                    txt = sl.joined_text
                    if len(txt) <= local_rem:
                        picked[idx] = (sl, txt)
                        local_rem -= len(txt)
                    elif sl.pos_in_session in hit_pos and local_rem >= 60:
                        cropped = _crop_centered(
                            txt, local_rem, hit_offsets.get(sl.pos_in_session)
                        )
                        picked[idx] = (sl, cropped)
                        local_rem -= len(cropped)
                    if local_rem < 40:
                        break
                for idx in sorted(picked.keys()):
                    sl, txt = picked[idx]
                    chosen_turn_dicts.append(
                        _format_turn_dict(
                            sl, is_hit=(sl.pos_in_session in hit_pos), text_override=txt
                        )
                    )
                    chosen_slots_for_meta.append(sl)
                    used_chars += len(txt)
            elif mode == "recent_turns":
                picked_rev: list[tuple[_TurnSlot, str]] = []
                local_rem = rem
                for sl in reversed(slots):
                    txt = sl.joined_text
                    if len(txt) <= local_rem:
                        picked_rev.append((sl, txt))
                        local_rem -= len(txt)
                    elif not picked_rev and local_rem >= 60:
                        cropped = _crop_centered(txt, local_rem, len(txt))
                        picked_rev.append((sl, cropped))
                        local_rem -= len(cropped)
                        break
                    else:
                        break
                for sl, txt in reversed(picked_rev):
                    chosen_turn_dicts.append(
                        _format_turn_dict(sl, is_hit=False, text_override=txt)
                    )
                    chosen_slots_for_meta.append(sl)
                    used_chars += len(txt)
            else:
                local_rem = rem
                for sl in slots:
                    txt = sl.joined_text
                    if len(txt) <= local_rem:
                        chosen_turn_dicts.append(
                            _format_turn_dict(sl, is_hit=False, text_override=txt)
                        )
                        chosen_slots_for_meta.append(sl)
                        local_rem -= len(txt)
                        used_chars += len(txt)
                    elif not chosen_turn_dicts and local_rem >= 60:
                        cropped = _crop_centered(txt, local_rem, 0)
                        chosen_turn_dicts.append(
                            _format_turn_dict(sl, is_hit=False, text_override=cropped)
                        )
                        chosen_slots_for_meta.append(sl)
                        used_chars += len(cropped)
                        break
                    else:
                        break
        else:
            truncated = True
            break

        if not chosen_turn_dicts:
            truncated = True
            continue

        returned_turns += len(chosen_turn_dicts)
        kept_span_ids = {sid for sl in chosen_slots_for_meta for sid in sl.span_ids}
        win_hit_sids = [sid for sid in w["hit_span_ids"] if sid in kept_span_ids]
        first_sl = chosen_slots_for_meta[0]
        last_sl = chosen_slots_for_meta[-1]
        win_asset_refs: list[dict[str, Any]] = []
        seen_win_assets: set[tuple[str, str, int]] = set()
        for sl in chosen_slots_for_meta:
            for ad in sl.asset_refs:
                akey = (str(ad.get("span_id") or ""), str(ad.get("sha256") or ""), int(ad.get("asset_ord", 0)))
                if akey not in seen_win_assets:
                    seen_win_assets.add(akey)
                    win_asset_refs.append(dict(ad))
        win_entry: dict[str, Any] = {
            "session_id": w["session_id"],
            "msg_range": [first_sl.msg_id, last_sl.msg_id],
            "msg_idx_range": [first_sl.msg_idx, last_sl.msg_idx],
            "time_range": [first_sl.timestamp, last_sl.timestamp],
            "hit_span_ids": win_hit_sids,
            "score": w["score"],
            "turns": chosen_turn_dicts,
        }
        if win_asset_refs:
            win_entry["asset_refs"] = win_asset_refs
        final_windows.append(win_entry)

    if mode == "recent_turns":
        final_windows.reverse()

    top_asset_refs: list[dict[str, Any]] = []
    seen_top_assets: set[tuple[str, str, int]] = set()
    for win_entry in final_windows:
        for ad in win_entry.get("asset_refs") or ():
            akey = (str(ad.get("span_id") or ""), str(ad.get("sha256") or ""), int(ad.get("asset_ord", 0)))
            if akey not in seen_top_assets:
                seen_top_assets.add(akey)
                top_asset_refs.append(dict(ad))

    resp: dict[str, Any] = {
        "engine_mode": "truespan_v41",
        "mode": mode,
        "match_mode": params.match_mode,
        "query": params.query,
        "as_of": params.as_of_raw,
        "total_hits": total_hits,
        "total_windows": total_windows,
        "returned_turns": returned_turns,
        "truncated": truncated,
        "windows": final_windows,
    }
    if top_asset_refs:
        resp["asset_refs"] = top_asset_refs
    return resp


__all__ = [
    "DEFAULT_LIMIT",
    "DEFAULT_MAX_CHARS",
    "MAX_CONTEXT_TURNS",
    "VALID_MATCH_MODES",
    "VALID_ROLES",
    "SessionSearchParams",
    "empty_session_search_response",
    "enforce_session_search_access",
    "execute_session_search",
    "parse_session_search_params",
]
