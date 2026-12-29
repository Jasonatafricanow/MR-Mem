"""Forward Immutable SB JSON Contract, KV-Prefix-Cache Frozen Prompt, Range Span Pointers & Governance Validation."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from .segmenter import Span, render_spans_for_prompt

STATIC_SYSTEM_PREFIX_END = "<!-- STATIC_SYSTEM_PREFIX_END -->"


class ContractViolation(ValueError):
    """Raised when compiler output violates Forward Immutable SB structural or governance invariants."""

    def __init__(self, errors: list[str]):
        self.errors = errors
        super().__init__("TrueSpan Contract Violations:\n- " + "\n- ".join(errors))


VALID_HAPPENED_STATES: tuple[str, ...] = ("past", "open", "unknown")


@dataclass
class CompiledSB:
    id: str  # "B1".."Bm" for immutable blocks
    session_id: str
    spans: list[str]
    text: str
    op: str = "new"  # Always "new" under append-only immutable SB contract
    standing: bool = False
    facets: list[str] = field(default_factory=list)
    after: list[str] = field(default_factory=list)
    updates: list[str] = field(default_factory=list)
    forgets: list[str] = field(default_factory=list)
    occurred_at_hint: str | None = None
    contradicts: list[str] = field(default_factory=list)
    happened: str = "unknown"  # Memory-side terminator: "past" | "open" | "unknown"
    settles: list[str] = field(default_factory=list)
    retracts: list[str] = field(default_factory=list)
    pasted: list[str] = field(default_factory=list)  # Span IDs of third-party/external pasted text

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_ISO_DATE_OR_DT_RE = re.compile(
    r"^\d{4}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01])"
    r"(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:\d{2})?)?$"
)

_RAW_TRACEBACK_IN_SB_RE = re.compile(
    r"(?:Traceback \(most recent call last\):|\n\s*File \".+\", line \d+)",
    re.IGNORECASE,
)
_STEP_LIST_IN_SB_RE = re.compile(
    r"(?:^|[\s；;])1[.)、]\s*\S+.*[\s；;]2[.)、]\s*\S+.*[\s；;]3[.)、]\s*\S+"
)
_FORMULA_IN_SB_RE = re.compile(
    r"[A-Za-z0-9_)\]]\s*=\s*[A-Za-z0-9_(\[-]+\s*[+*/]\s*[A-Za-z0-9_(\[]+"
)
_FORGET_ECHO_CONFIRM_RE = re.compile(
    r"(?:\b(?:forgot|forgotten|erased|deleted|removed|retracted)\b"
    r"|已(?:彻底)?(?:封存|遗忘|忘掉|抹除|抹掉|删除|作废)|不再记住)",
    re.IGNORECASE,
)

_GREETING_RE = re.compile(
    r"^(?:hi|hello|hey|thanks|thank you|ok|okay|got it|sure|bye|good morning|warmly|warm regards|best|好的|收到|谢谢|好|明白|没问题)[,!.，。！？\s]*$",
    re.IGNORECASE,
)

_FIRST_PERSON_OR_ACTION_RE = re.compile(
    r"\b(?:i|i'm|i've|i'd|my|me|mine|we|we're|we've|our|us|let's|lets|switch|switched|change|changed|update|updated|"
    r"replace|replaced|roll\s*back|rolled\s*back|bump|bumped|lower|lowered|set|lock|consolidate|consolidated|move|moved|"
    r"drop|dropped|stop|stopped|quit|no\s+longer|instead\s+of|tested)\b|"
    r"(?:我|我们|改成|换成|回滚|调高|调低|合并|弃用|不再|改用|定为|恢复|暂停|锁死|按你说的|按上面|订正)",
    re.IGNORECASE,
)
_GENERAL_CURIOSITY_Q_RE = re.compile(
    r"^\s*(?:why\s+do(?:es)?|how\s+do(?:es)?|what\s+makes\s+people|in\s+general|if\s+a\s+person|when\s+people)\b",
    re.IGNORECASE,
)

_NOOP_FORBIDDEN_COMMIT_RE = re.compile(
    r"(?:改成|换成|改用|升级成|升级为|回滚|毙掉|废除|重构更名|定死|立条.*规矩|严禁|特批|"
    r"彻底删掉|删除遗忘|作废删掉|正式订正|临时冻结|解除.*冻结|单独记|顺便记|另外记|"
    r"\b(?:switched\s+to|changed\s+to|rolled\s+back|upgraded\s+to|deprecated|forget\s+that|delete\s+from\s+memory)\b)",
    re.IGNORECASE,
)
FORGET_DIRECTIVE_GUARD_RE = re.compile(
    r"(?:\b(?:forget|forgot|erase|delete|remove|drop|stop\s+remembering|never\s+mention)\b"
    r"|遗忘|忘掉|忘记|抹掉|抹除|不再记住|删除.*记录)",
    re.IGNORECASE,
)
_EXPLICIT_NO_CHANGE_RE = re.compile(
    r"(?:不改(?:动)?任何|一个字不动|一字不动|只做例行|未被新提交误触|no\s+config\s+change|read-only\s+check)",
    re.IGNORECASE,
)

_LEGACY_ANALYSIS_LINE_RE = re.compile(
    r"^\s*[-*]?\s*(M\d+(?:\.\d+)?(?:\s*(?:[-–—~～]|\.\.)\s*M?\d+(?:\.\d+)?)?(?:\s*,\s*M\d+(?:\.\d+)?(?:\s*(?:[-–—~～]|\.\.)\s*M?\d+(?:\.\d+)?)?)*)\s*(?:->|→|:)\s*(B\d+|N\d+|NOOP|SKIP)\b",
    re.IGNORECASE,
)
_VALID_EDGE_ID_RE = re.compile(r"^(?:B\d+|N\d+|SELF)$")

_PTR_SINGLE_RE = re.compile(r"^M(\d+)(?:\.(\d+))?$", re.IGNORECASE)
_PTR_SUBSPAN_RANGE_RE = re.compile(
    r"^M(\d+)\.(\d+)\s*(?:[-–—~～]|\.\.)\s*(?:M(\d+)\.)?(\d+)$",
    re.IGNORECASE,
)
_PTR_MSG_RANGE_RE = re.compile(
    r"^M(\d+)\s*(?:[-–—~～]|\.\.)\s*M?(\d+)$",
    re.IGNORECASE,
)
_CARRY_FROM_RE = re.compile(r"^M?(\d+)(?:\.\d+)?$", re.IGNORECASE)

COMPILE_PROFILES: tuple[str, ...] = ("companion", "work")

_WORK_CONTINUATION_ACK_RE = re.compile(
    r"^(?:继续|接着(?:写|改|跑|做|弄)?|往下(?:写|推进)?|好[，, ]*继续|行[，, ]*继续|可以[，, ]*继续|按这个(?:来|改|推进)|"
    r"go ahead|continue|proceed|keep going|looks good,? continue|lgtm,? continue|run (?:it|tests)|next)[,!.，。！？\s]*$",
    re.IGNORECASE,
)


def split_static_dynamic_prompt(prompt: str) -> tuple[str, str]:
    """Split a compiled window prompt into `(frozen_static_system_prefix, dynamic_window_footer)` for KV prefix caching."""
    if STATIC_SYSTEM_PREFIX_END in prompt:
        head, tail = prompt.split(STATIC_SYSTEM_PREFIX_END, 1)
        return head.rstrip(), tail.lstrip()
    return prompt, ""


def resolve_compile_profile(
    compile_profile: str | None = None,
    *,
    domain: str = "chat",
    scene: str = "human_assistant",
) -> str:
    """Resolve effective compile profile ('companion' vs 'work'). Defaults to 'companion'."""
    if compile_profile is not None:
        cp = compile_profile.strip().lower()
        if cp in ("work", "build", "coding", "writing"):
            return "work"
        if cp in ("companion", "chat", "life", "personal"):
            return "companion"
        raise ValueError(
            f"Unsupported compile_profile {compile_profile!r}; expected one of {COMPILE_PROFILES}"
        )
    if scene == "work":
        return "work"
    return "companion"


def _unwrap_sb_markdown_formatting(text: str) -> str:
    """Non-destructively unwrap accidental markdown code fences & multi-line whitespace (0 numeric rewriting)."""
    t = (text or "").strip()
    if not t:
        return t
    if "```" in t:
        t = re.sub(r"```[a-zA-Z0-9_+-]*\s*([\s\S]*?)\s*```", r" \1 ", t)
        t = t.replace("```", " ")
    return re.sub(r"\s+", " ", t).strip()


def strip_reasoning_think_tags(raw_output: str) -> str:
    """Strip `<think>...</think>` blocks emitted by reasoning models."""
    return re.sub(
        r"<think>.*?(?:</think>|(?=\bANALYSIS\s*:)|(?=\{)|(?=\[))",
        "",
        raw_output or "",
        flags=re.DOTALL | re.IGNORECASE,
    ).strip()


def _span_sort_key(span_id: str) -> tuple[int, int]:
    m = _PTR_SINGLE_RE.match(span_id.strip())
    if not m or m.group(2) is None:
        return (10**9, 10**9)
    return int(m.group(1)), int(m.group(2))


def expand_span_pointers(
    raw_pointers: Any,
    span_map: dict[str, Span],
) -> tuple[list[str], list[str]]:
    """Deterministically expand Forward SB span pointers into canonical sorted `M<k>.<p>` IDs.

    Supported pointer forms:
    - `"M5"`: all spans of message `M5` present in `span_map`
    - `"M5-M7"` / `"M5-7"`: all spans of messages `M5..M7` inclusive in `span_map`
    - `"M5.1-3"` / `"M5.1-M5.3"` / `"M5.2-M6.1"`: all spans between `(5, 1)` and `(5, 3)` (or `(6, 1)`) inclusive
    - `"M5.2"`: single span `"M5.2"`
    - Comma-separated tokens inside strings (`"M1, M2.1-2"`)
    """
    if raw_pointers is None:
        return [], []
    if isinstance(raw_pointers, str):
        tokens = [x.strip() for x in raw_pointers.split(",") if x.strip()]
    elif isinstance(raw_pointers, Sequence):
        tokens = []
        for entry in raw_pointers:
            if not isinstance(entry, str):
                return [], [f"span pointer {entry!r} must be a string"]
            for sub in entry.split(","):
                if sub.strip():
                    tokens.append(sub.strip())
    else:
        return [], [f"spans field must be a list of pointer strings, got {type(raw_pointers).__name__}"]

    by_msg: dict[int, list[str]] = {}
    coord_list: list[tuple[tuple[int, int], str]] = []
    for sid, sp in span_map.items():
        by_msg.setdefault(sp.msg_idx, []).append(sid)
        coord_list.append(((sp.msg_idx, sp.part_idx), sid))
    for m_k in by_msg:
        by_msg[m_k].sort(key=_span_sort_key)
    coord_list.sort(key=lambda pair: pair[0])

    resolved: list[str] = []
    seen: set[str] = set()
    errs: list[str] = []

    def _add_many(sids: Sequence[str]) -> None:
        for s in sids:
            if s not in seen:
                seen.add(s)
                resolved.append(s)

    for tok in tokens:
        up = tok.strip().upper()
        if not up:
            continue
        m_single = _PTR_SINGLE_RE.match(up)
        if m_single:
            m_idx = int(m_single.group(1))
            if m_single.group(2) is not None:
                cand = f"M{m_idx}.{int(m_single.group(2))}"
                if cand in span_map:
                    _add_many([cand])
                else:
                    errs.append(f"unknown span pointer '{tok}'")
            else:
                matched = by_msg.get(m_idx, [])
                if matched:
                    _add_many(matched)
                else:
                    errs.append(f"whole-message pointer '{tok}' matched no spans in window")
            continue

        m_sub_rng = _PTR_SUBSPAN_RANGE_RE.match(up)
        if m_sub_rng:
            m1, p1 = int(m_sub_rng.group(1)), int(m_sub_rng.group(2))
            m2 = int(m_sub_rng.group(3)) if m_sub_rng.group(3) is not None else m1
            p2 = int(m_sub_rng.group(4))
            lo_c, hi_c = ((m1, p1), (m2, p2)) if (m1, p1) <= (m2, p2) else ((m2, p2), (m1, p1))
            matched = [sid for coord, sid in coord_list if lo_c <= coord <= hi_c]
            if matched:
                _add_many(matched)
            else:
                errs.append(f"span range pointer '{tok}' matched no spans in window")
            continue

        m_msg_rng = _PTR_MSG_RANGE_RE.match(up)
        if m_msg_rng:
            m1, m2 = int(m_msg_rng.group(1)), int(m_msg_rng.group(2))
            lo_m, hi_m = (m1, m2) if m1 <= m2 else (m2, m1)
            matched = [
                sid
                for m_i in range(lo_m, hi_m + 1)
                for sid in by_msg.get(m_i, ())
            ]
            if matched:
                _add_many(matched)
            else:
                errs.append(f"message range pointer '{tok}' matched no spans in window")
            continue

        errs.append(f"invalid span pointer syntax '{tok}'")

    return sorted(resolved, key=_span_sort_key), errs


def extract_noop_span_ids(raw_output: str, window_spans: Sequence[Span]) -> set[str]:
    """Backward-compatible helper: returns empty set for Forward Immutable SB JSON,
    or parses explicit legacy `-> NOOP` lines if a legacy replay fixture supplied `ANALYSIS:`."""
    cleaned = strip_reasoning_think_tags(raw_output)
    if "ANALYSIS:" not in cleaned.upper():
        return set()
    span_map = {sp.span_id: sp for sp in window_spans}
    json_pos = -1
    for marker in ("JSON:", "```json"):
        pos = cleaned.find(marker)
        if pos != -1 and (json_pos == -1 or pos < json_pos):
            json_pos = pos
    analysis_text = cleaned[:json_pos] if json_pos != -1 else cleaned
    noop_sids: set[str] = set()
    for line in analysis_text.splitlines():
        m = _LEGACY_ANALYSIS_LINE_RE.match(line)
        if not m:
            continue
        lhs, rhs = m.group(1), m.group(2).upper()
        if rhs == "NOOP":
            sids, _ = expand_span_pointers(lhs, span_map)
            noop_sids.update(sids)
    return noop_sids


def allows_state_mutation(user_texts: Sequence[str]) -> bool:
    """Return False when bound user words are purely a 3rd-person/general curiosity question with zero state-change commitment."""
    joined = " ".join(t.strip() for t in user_texts if t and t.strip())
    if not joined:
        return False
    is_question = "?" in joined or "？" in joined
    if is_question and not _FIRST_PERSON_OR_ACTION_RE.search(joined):
        return False
    if (
        is_question
        and _GENERAL_CURIOSITY_Q_RE.search(joined)
        and not re.search(r"\b(?:i|my|we|our)\b", joined, re.IGNORECASE)
    ):
        return False
    return True


def lint_sb_text(
    text: str, *, domain: str = "chat", expect_cjk: bool = False, is_tombstone: bool = False
) -> list[str]:
    """Enforce lightweight structural `SB.text` guardrails per `LCE_FROZEN.md §1`:
    - Preserves proper entity/model/version/status/numeric anchors intact without destructive rewriting.
    - Rejects language drift, `>340c` bloat, raw fenced code blocks, multi-line tracebacks,
      numbered step lists, and mathematical formulas that belong in bound raw spans."""
    del domain  # Retained in signature for compatibility; structural lint is domain-uniform.
    violations: list[str] = []
    t = (text or "").strip()
    cjk_cnt = sum(1 for ch in t if "\u4e00" <= ch <= "\u9fff")
    if expect_cjk and cjk_cnt < 4:
        violations.append(
            "CJK source spans must compile to Chinese-primary SB text (preserving exact English/code identifiers); English drift rejected"
        )
    min_sb_len = 6 if is_tombstone else (10 if cjk_cnt >= 6 else 14)
    if len(t) < min_sb_len or len(t) > 340:
        violations.append(f"text length {len(t)}c outside [{min_sb_len}, 340]")
    if "```" in t:
        violations.append("forbidden raw fenced code block in SB text")
    elif t.count("\n") >= 2 or _RAW_TRACEBACK_IN_SB_RE.search(t):
        violations.append("forbidden multi-line raw code/log block in SB text")
    if _STEP_LIST_IN_SB_RE.search(t):
        violations.append("forbidden numbered step list in SB text")
    if _FORMULA_IN_SB_RE.search(t):
        violations.append("forbidden mathematical formula in SB text")
    return violations


_COMPILE_TOK_RE = re.compile(r"[a-z0-9]+(?:[._/-][a-z0-9]+)*|[\u4e00-\u9fff]+", re.IGNORECASE)
_EN_VOWELS = frozenset("aeiou")


def en_light_stem(word: str) -> str | None:
    """Zero-dependency lightweight English morphological stemmer for pure prose words (len >= 4)."""
    w = word
    if len(w) < 4:
        return None
    if len(w) >= 5 and w.endswith(("ies", "ied")):
        w = w[:-3] + "y"
    elif len(w) >= 6 and w.endswith(("shes", "ches", "xes", "zes", "sses")):
        w = w[:-2]
    elif len(w) >= 5 and w.endswith("es") and not w.endswith(("ees", "ies", "ses", "zes")):
        w = w[:-1]
    elif len(w) >= 4 and w.endswith("s") and not w.endswith(("ss", "us", "is", "as")):
        w = w[:-1]

    for suf, min_len in (
        ("ation", 9),
        ("ating", 9),
        ("ated", 8),
        ("ical", 8),
        ("ate", 7),
        ("ist", 7),
        ("al", 7),
        ("ing", 6),
        ("ic", 6),
        ("ed", 5),
        ("er", 6),
        ("ly", 6),
    ):
        if len(w) >= min_len and w.endswith(suf):
            cand = w[: -len(suf)]
            if (
                suf in ("ing", "ed", "er")
                and len(cand) >= 4
                and cand[-1] == cand[-2]
                and cand[-1] not in "lsz"
            ):
                cand = cand[:-1]
            if len(cand) >= 3:
                w = cand
                break
    else:
        if len(w) >= 6 and w.endswith("y") and w[-2] not in _EN_VOWELS:
            w = w[:-1]

    if len(w) >= 6 and w.endswith("e") and w[-2] not in _EN_VOWELS and not w.endswith("ee"):
        w = w[:-1]
    return w if len(w) >= 3 else None


def tokenize_mixed(text: str) -> list[str]:
    """Tokenize prose, code identifiers (`lines.sqlite` -> `lines.sqlite`, `lines`, `sqlite`),
    CJK unigrams+bigrams, and namespaced lightweight English stems (`~<root>`)."""
    out: list[str] = []
    for m in _COMPILE_TOK_RE.finditer(text or ""):
        raw = m.group(0)
        tok = raw.lower()
        if "\u4e00" <= tok[0] <= "\u9fff":
            out.extend(list(tok))
            if len(tok) >= 2:
                out.extend(tok[i : i + 2] for i in range(len(tok) - 1))
        elif any(sep in tok for sep in (".", "_", "/", "-")):
            if any(c.isalpha() for c in tok):
                out.append(tok)
            for sub in re.split(r"[._/-]+", tok):
                if len(sub) >= 1 and sub.isalnum():
                    out.append(sub)
        else:
            out.append(tok)
            if len(raw) >= 4 and raw.isascii() and raw.isalpha() and raw.islower():
                stem = en_light_stem(tok)
                if stem:
                    out.append(f"~{stem}")
    return out


def _extract_json_payload(text: str) -> tuple[Any, str]:
    """Extract primary JSON object `{"blocks": ...}` or array `[...]` from raw compiler output."""
    fenced = re.findall(r"```(?:json)?\s*([\s\S]*?)\s*```", text, flags=re.IGNORECASE)
    candidates: list[str] = list(reversed(fenced))

    if "JSON:" in text:
        after_marker = text.split("JSON:", 1)[1]
        if "STOP:" in after_marker:
            after_marker = after_marker.split("STOP:", 1)[0]
        candidates.append(after_marker.strip())

    candidates.append(text.strip())
    decoder = json.JSONDecoder()
    last_exc: Exception | None = None

    for cand in candidates:
        s = cand.strip()
        if not s:
            continue
        try:
            return json.loads(s), text
        except (ValueError, TypeError) as exc:
            last_exc = exc
        for idx, ch in enumerate(s):
            if ch not in ("{", "["):
                continue
            try:
                obj, _ = decoder.raw_decode(s[idx:])
                if isinstance(obj, (dict, list)):
                    return obj, text
            except (ValueError, TypeError) as exc:
                last_exc = exc
                continue

    detail = f"Invalid or missing JSON payload: {last_exc}" if last_exc else "Empty compiler output."
    raise ContractViolation([detail])


def _parse_carry_from_msg_idx(raw_carry: Any) -> int | None:
    if raw_carry is None or isinstance(raw_carry, bool):
        return None
    if isinstance(raw_carry, int):
        return raw_carry
    s = str(raw_carry).strip()
    if not s or s.lower() in ("null", "none", "eof", "end"):
        return None
    m = _CARRY_FROM_RE.match(s)
    if not m:
        raise ContractViolation(
            [f"Invalid carry_from cursor {raw_carry!r}; expected 'M<k>' or null."]
        )
    return int(m.group(1))


def _seal_forgets_echo_spans(
    compiled_sbs: list[CompiledSB],
    active_spans: Sequence[Span],
    active_span_map: dict[str, Span],
) -> list[CompiledSB]:
    """Deterministic Gate-2 co-message & adjacent-turn `forgets` span sealing:
    - Seals forgotten target spans + assistant/tool confirmation echoes with ZERO leak.
    - Detaches dual-bound assistant forget-confirmation sub-spans from active sibling SBs
      (when the sibling SB retains its own clean spans) so confirmation echoes never pass through raw.
    - Never collateral-seals (`粗暴连坐`) innocent co-located sibling sub-spans (`M<k>.2`)."""
    if not compiled_sbs or not any(cb.forgets for cb in compiled_sbs):
        return compiled_sbs

    cb_by_id = {cb.id: cb for cb in compiled_sbs}
    forget_block_ids: set[str] = set()
    for cb in compiled_sbs:
        if cb.forgets:
            forget_block_ids.add(cb.id)
            for ref in cb.forgets:
                if ref in cb_by_id:
                    forget_block_ids.add(ref)

    active_siblings = [cb for cb in compiled_sbs if cb.id not in forget_block_ids]

    by_sess_msgs: dict[str, list[tuple[int, str, list[str]]]] = {}
    msg_bucket: dict[tuple[str, int], list[Span]] = {}
    for sp in active_spans:
        msg_bucket.setdefault((sp.session_id, sp.msg_idx), []).append(sp)
    for (sess_id, m_idx), sp_list in sorted(msg_bucket.items()):
        by_sess_msgs.setdefault(sess_id, []).append(
            (m_idx, sp_list[0].role, [x.span_id for x in sp_list])
        )

    # Detach assistant forget-confirmation sub-spans from active sibling blocks if the sibling block
    # accidentally swept whole-message `M<k+1>` on a co-located forget+sibling turn.
    forget_turn_msgs = {
        (active_span_map[sid].session_id, active_span_map[sid].msg_idx)
        for f_id in forget_block_ids
        for sid in cb_by_id[f_id].spans
        if sid in active_span_map
    }
    detached_echo_by_msg: dict[tuple[str, int], set[str]] = {}
    for acb in active_siblings:
        removable = [
            sid
            for sid in acb.spans
            if sid in active_span_map
            and active_span_map[sid].role in ("assistant", "tool")
            and (
                (active_span_map[sid].session_id, active_span_map[sid].msg_idx) in forget_turn_msgs
                or (active_span_map[sid].session_id, active_span_map[sid].msg_idx - 1) in forget_turn_msgs
            )
            and _FORGET_ECHO_CONFIRM_RE.search(active_span_map[sid].full_text)
        ]
        if removable and len(acb.spans) > len(removable):
            rem_set = set(removable)
            acb.spans = [s for s in acb.spans if s not in rem_set]
            for r_sid in removable:
                sp_r = active_span_map[r_sid]
                detached_echo_by_msg.setdefault((sp_r.session_id, sp_r.msg_idx), set()).add(r_sid)

    active_non_forget_bound = {
        sid for acb in active_siblings for sid in acb.spans
    }
    active_sibling_msgs = {
        (active_span_map[sid].session_id, active_span_map[sid].msg_idx)
        for sid in active_non_forget_bound
        if sid in active_span_map
    }

    for f_bid in sorted(forget_block_ids):
        fcb = cb_by_id[f_bid]
        owned_msgs = {
            (active_span_map[sid].session_id, active_span_map[sid].msg_idx)
            for sid in fcb.spans
            if sid in active_span_map
        }
        extra_sids: set[str] = set()
        for sess_id, msg_rows in by_sess_msgs.items():
            follow_pure_forget = False
            follow_colocated_forget = False
            for m_idx, role_r, sids_r in msg_rows:
                has_active_sib_in_msg = (sess_id, m_idx) in active_sibling_msgs
                if (sess_id, m_idx) in owned_msgs:
                    if not has_active_sib_in_msg:
                        for s_i in sids_r:
                            if s_i not in active_non_forget_bound:
                                extra_sids.add(s_i)
                    if role_r == "user":
                        follow_pure_forget = not has_active_sib_in_msg
                        follow_colocated_forget = has_active_sib_in_msg
                    continue
                if role_r == "user":
                    follow_pure_forget = False
                    follow_colocated_forget = False
                elif role_r in ("assistant", "tool", "system"):
                    if follow_pure_forget and not has_active_sib_in_msg:
                        for s_i in sids_r:
                            if s_i not in active_non_forget_bound:
                                extra_sids.add(s_i)
                    elif follow_pure_forget or follow_colocated_forget:
                        for s_i in sids_r:
                            if s_i in active_non_forget_bound:
                                continue
                            sp_i = active_span_map.get(s_i)
                            if (
                                s_i in detached_echo_by_msg.get((sess_id, m_idx), set())
                                or (sp_i is not None and _FORGET_ECHO_CONFIRM_RE.search(sp_i.full_text))
                            ):
                                extra_sids.add(s_i)
        if extra_sids:
            fcb.spans = sorted(set(fcb.spans) | extra_sids, key=_span_sort_key)

    return compiled_sbs


def parse_and_lock_window(
    raw_output: str,
    window_spans: Sequence[Span],
    *,
    prior_step_ids: set[str] | None = None,
    open_frontier_ids: set[str] | None = None,
    pending_frontier_spans: Sequence[Span] = (),
    domain: str = "chat",
    scene: str = "human_assistant",
    compile_profile: str | None = None,
    min_user_coverage: float | None = None,
    allow_final_retry_markdown_unwrap: bool = True,
    allow_final_retry_numeric_scrub: bool | None = None,
    atomic_truespan: bool = False,
) -> tuple[list[CompiledSB], int | None]:
    """Parse and deterministically validate Forward Immutable SB JSON (plus legacy replay fixtures).

    Returns `(compiled_sbs, stop_msg_idx)` where `stop_msg_idx` is the last compiled `msg_idx`
    when `"carry_from": "M<k>"` defers tail messages (`msg_idx >= k`, clamped strictly to `k > first_msg_idx`
    so streaming windows never stall), or `None` when the full window is consumed.
    """
    cleaned = strip_reasoning_think_tags(raw_output)
    profile = resolve_compile_profile(compile_profile, domain=domain, scene=scene)
    effective_domain = "rd" if (profile == "work" and domain == "chat") else domain
    if min_user_coverage is None:
        if atomic_truespan:
            min_user_coverage = 0.90
        else:
            min_user_coverage = 0.0 if profile == "work" else 0.88

    prior_ids = set(prior_step_ids or ())
    if open_frontier_ids:
        prior_ids |= set(open_frontier_ids)
    pending_map = {sp.span_id: sp for sp in pending_frontier_spans}
    full_span_map = {**pending_map, **{sp.span_id: sp for sp in window_spans}}
    errors: list[str] = []

    parsed_json, _ = _extract_json_payload(cleaned)
    raw_carry: Any = None
    if isinstance(parsed_json, dict):
        raw_carry = parsed_json.get("carry_from")
        raw_items = parsed_json.get("blocks")
        if raw_items is None and "items" in parsed_json:
            raw_items = parsed_json.get("items")
        if raw_items is None:
            raise ContractViolation(["Forward SB JSON object must contain a 'blocks' array."])
    elif isinstance(parsed_json, list):
        raw_items = parsed_json
    else:
        raise ContractViolation(["Compiler output JSON must be an object {'blocks': [...]} or a list [...]."])

    if not isinstance(raw_items, list):
        raise ContractViolation(["'blocks' must be a JSON list of SB objects."])

    carry_msg_idx = _parse_carry_from_msg_idx(raw_carry)
    if carry_msg_idx is None:
        stop_matches = re.findall(r"STOP:\s*M(\d+)", cleaned)
        if stop_matches:
            carry_msg_idx = int(stop_matches[-1]) + 1

    # Legacy fixture fallback: only used when a replay mock supplied `ANALYSIS:` and omitted `spans` in JSON.
    is_legacy_analysis = "ANALYSIS:" in cleaned.upper() and any(
        isinstance(it, dict) and "spans" not in it and "turns" not in it and "span_ids" not in it
        for it in raw_items
    )
    legacy_groups: dict[str, list[str]] = {}
    legacy_noop_spans: set[str] = set()
    legacy_skip_spans: set[str] = set()
    if "ANALYSIS:" in cleaned.upper():
        json_pos = -1
        for marker in ("JSON:", "```json"):
            pos = cleaned.find(marker)
            if pos != -1 and (json_pos == -1 or pos < json_pos):
                json_pos = pos
        analysis_sec = cleaned[:json_pos] if json_pos != -1 else cleaned
        for line in analysis_sec.splitlines():
            m = _LEGACY_ANALYSIS_LINE_RE.match(line)
            if not m:
                continue
            lhs, rhs = m.group(1), m.group(2).upper()
            sids_l, l_errs = expand_span_pointers(lhs, full_span_map)
            if l_errs:
                errors.extend(l_errs)
                continue
            if rhs == "NOOP":
                for sid_n in sids_l:
                    sp_n = full_span_map[sid_n]
                    sk_n = getattr(sp_n, "source_kind", "user_authored")
                    if sp_n.role == "user" and sk_n == "user_authored":
                        cm = _NOOP_FORBIDDEN_COMMIT_RE.search(sp_n.full_text)
                        if cm and not _EXPLICIT_NO_CHANGE_RE.search(sp_n.full_text):
                            errors.append(
                                f"User span {sid_n} contains explicit durable commitment/mutation ({cm.group(0)!r}) and cannot be marked NOOP."
                            )
                            continue
                    legacy_noop_spans.add(sid_n)
            elif rhs == "SKIP":
                legacy_skip_spans.update(sids_l)
            else:
                grp = legacy_groups.setdefault(rhs, [])
                for sid_g in sids_l:
                    if sid_g not in grp:
                        grp.append(sid_g)

    # First resolve spans per JSON block so anti-stall carry_from clamping respects any explicitly bound turns
    prelim_blocks: list[tuple[str, str | None, list[str], dict[str, Any]]] = []
    seen_raw_ids: set[str] = set()
    auto_b_num = 1
    existing_b_nums = {
        int(str(it["id"]).strip()[1:])
        for it in raw_items
        if isinstance(it, dict)
        and isinstance(it.get("id"), str)
        and re.match(r"^B\d+$", str(it["id"]).strip(), re.IGNORECASE)
    }

    def _alloc_local_b() -> str:
        nonlocal auto_b_num
        while auto_b_num in existing_b_nums or f"B{auto_b_num}" in seen_raw_ids:
            auto_b_num += 1
        bid_new = f"B{auto_b_num}"
        existing_b_nums.add(auto_b_num)
        auto_b_num += 1
        return bid_new

    for idx_it, item in enumerate(raw_items):
        if not isinstance(item, dict):
            errors.append(f"blocks[{idx_it}] must be a JSON object, got {item!r}")
            continue
        raw_id_str = str(item.get("id") or "").strip().upper()
        if not raw_id_str:
            raw_id_str = _alloc_local_b()
        if raw_id_str in seen_raw_ids:
            errors.append(f"Duplicate block id '{raw_id_str}' in JSON blocks.")
            continue
        seen_raw_ids.add(raw_id_str)

        converted_from_prior: str | None = None
        if re.match(r"^N\d+$", raw_id_str):
            if raw_id_str not in prior_ids:
                errors.append(f"Block references unknown prior step '{raw_id_str}'.")
                continue
            converted_from_prior = raw_id_str
            local_bid = _alloc_local_b()
        elif re.match(r"^B\d+$", raw_id_str):
            local_bid = raw_id_str
        else:
            errors.append(f"Invalid block id '{raw_id_str}'; expected 'B<j>'.")
            continue

        raw_sp_field = (
            item.get("spans")
            if item.get("spans") is not None
            else (item.get("turns") if item.get("turns") is not None else item.get("span_ids"))
        )
        if raw_sp_field is not None:
            sids, ptr_errs = expand_span_pointers(raw_sp_field, full_span_map)
            for pe in ptr_errs:
                errors.append(f"{local_bid}.spans: {pe}")
        elif raw_id_str in legacy_groups:
            sids = sorted(legacy_groups[raw_id_str], key=_span_sort_key)
        else:
            errors.append(f"{local_bid} is missing required non-empty 'spans' pointer list.")
            sids = []

        if not sids and not errors:
            errors.append(f"{local_bid}.spans resolved to empty span list.")
        prelim_blocks.append((local_bid, converted_from_prior, sids, item))

    if is_legacy_analysis:
        j_orig_ids = {
            str(it.get("id") or "").strip().upper()
            for it in raw_items
            if isinstance(it, dict) and it.get("id")
        }
        a_ids = set(legacy_groups.keys())
        if a_ids != j_orig_ids:
            errors.append(
                f"ANALYSIS <-> JSON bijection mismatch: ANALYSIS={sorted(a_ids)} vs JSON={sorted(j_orig_ids)}."
            )

    # Anti-stall natural frontier cursor clamping:
    # Clamp `carry_from` strictly to `k > first_msg_idx` (`k >= second_msg_idx`, so `k > 1` on M1..Mn windows)
    ordered_msgs = sorted({sp.msg_idx for sp in window_spans})
    stop_msg_idx: int | None = None
    if carry_msg_idx is not None and len(ordered_msgs) >= 2:
        second_m = ordered_msgs[1]
        last_m = ordered_msgs[-1]
        win_sid_set = {sp.span_id for sp in window_spans}
        max_bound_win_m = max(
            (
                full_span_map[sid].msg_idx
                for _, _, sids_b, _ in prelim_blocks
                for sid in sids_b
                if sid in win_sid_set
            ),
            default=-1,
        )
        clamped_k = max(carry_msg_idx, second_m)
        if max_bound_win_m >= clamped_k:
            clamped_k = max_bound_win_m + 1
        if clamped_k <= last_m:
            stop_msg_idx = clamped_k - 1

    active_spans = [
        sp for sp in window_spans if stop_msg_idx is None or sp.msg_idx <= stop_msg_idx
    ]
    active_span_map = {**pending_map, **{sp.span_id: sp for sp in active_spans}}
    window_has_user = any(sp.role == "user" for sp in active_spans)

    if errors:
        raise ContractViolation(errors)

    # Sort blocks by earliest bound span coordinate while maintaining deterministic tie-order
    prelim_blocks.sort(
        key=lambda row: min((_span_sort_key(s) for s in row[2]), default=(10**9, 10**9))
    )

    valid_local_so_far: set[str] = set()
    compiled_sbs: list[CompiledSB] = []
    bound_all: set[str] = set()

    effective_markdown_unwrap = (
        bool(allow_final_retry_numeric_scrub)
        if allow_final_retry_numeric_scrub is not None
        else bool(allow_final_retry_markdown_unwrap)
    )

    for local_bid, converted_prior, sids_all, item in prelim_blocks:
        sids = [s for s in sids_all if s in active_span_map]
        if not sids:
            errors.append(f"{local_bid} binds zero active spans before carry_from cutoff.")
            continue
        bound_all.update(sids)
        txt = str(item.get("text") or "").strip()

        blk_cjk_chars = sum(
            1
            for sid in sids
            for ch in active_span_map[sid].full_text
            if "\u4e00" <= ch <= "\u9fff"
        )
        expect_cjk_flag = blk_cjk_chars >= 12
        is_tomb = bool(item.get("forgets"))
        lint_errs = lint_sb_text(
            txt, domain=effective_domain, expect_cjk=expect_cjk_flag, is_tombstone=is_tomb
        )
        if lint_errs and effective_markdown_unwrap:
            unwrapped = _unwrap_sb_markdown_formatting(txt)
            re_errs = lint_sb_text(
                unwrapped, domain=effective_domain, expect_cjk=expect_cjk_flag, is_tombstone=is_tomb
            )
            if not re_errs:
                txt = unwrapped
                lint_errs = []
        for v in lint_errs:
            errors.append(f"{local_bid} ({txt!r}): {v}")

        raw_occ = item.get("occurred_at_hint")
        occ_hint: str | None = None
        if raw_occ is not None and str(raw_occ).strip():
            occ_s = str(raw_occ).strip()
            if not _ISO_DATE_OR_DT_RE.match(occ_s):
                errors.append(
                    f"{local_bid}.occurred_at_hint '{occ_s}' must be ISO-8601 'YYYY-MM-DD' or 'YYYY-MM-DDTHH:MM:SSZ' (or null)."
                )
            else:
                occ_hint = occ_s.replace(" ", "T")

        raw_hap = item.get("happened")
        if raw_hap is None or not str(raw_hap).strip():
            happened_val = "unknown"
        else:
            hap_norm = str(raw_hap).strip().lower()
            if hap_norm not in VALID_HAPPENED_STATES:
                errors.append(
                    f"{local_bid}.happened '{raw_hap}' must be one of {VALID_HAPPENED_STATES}."
                )
                happened_val = "unknown"
            else:
                happened_val = hap_norm

        raw_facets = item.get("facets") or []
        clean_facets: list[str] = []
        if not isinstance(raw_facets, list):
            errors.append(f"{local_bid}.facets must be a list of 0-2 short strings.")
        else:
            for fc in raw_facets[:2]:
                fc_s = str(fc).strip()
                if fc_s and len(fc_s) <= 32 and fc_s not in clean_facets:
                    clean_facets.append(fc_s)

        authored_user_texts_in_block = [
            active_span_map[sid].full_text
            for sid in sids
            if active_span_map[sid].role == "user"
            and getattr(active_span_map[sid], "source_kind", "user_authored")
            not in ("pasted_external", "tool_log")
        ]
        has_pasted_or_log_user = any(
            active_span_map[sid].role == "user"
            and getattr(active_span_map[sid], "source_kind", "user_authored")
            in ("pasted_external", "tool_log")
            for sid in sids
        )
        has_asst_outcome = any(active_span_map[sid].role == "assistant" for sid in sids)

        if (
            has_pasted_or_log_user
            and not authored_user_texts_in_block
            and not (profile == "work" and has_asst_outcome)
        ):
            can_mutate = False
        else:
            can_mutate = (
                profile == "work"
                or converted_prior is not None
                or not window_has_user
                or allows_state_mutation(authored_user_texts_in_block)
            )

        edges: dict[str, list[str]] = {}
        for ef in ("after", "updates", "forgets", "contradicts", "settles", "retracts"):
            raw_e = item.get(ef) or []
            if not isinstance(raw_e, list):
                errors.append(f"{local_bid}.{ef} must be a list.")
                edges[ef] = []
                continue
            clean_e: list[str] = []
            for ref in raw_e:
                r_str = str(ref).strip().upper()
                if not _VALID_EDGE_ID_RE.match(r_str):
                    errors.append(f"{local_bid}.{ef} has invalid ID format '{r_str}'.")
                elif r_str == "SELF":
                    if ef != "forgets":
                        errors.append(
                            f"{local_bid}.{ef} cannot use 'SELF' (only valid in `forgets: [\"SELF\"]`)."
                        )
                    elif "SELF" not in clean_e:
                        clean_e.append("SELF")
                elif r_str == local_bid or (converted_prior and r_str == converted_prior and ef == "forgets"):
                    if ef == "forgets":
                        target_f = converted_prior if converted_prior else "SELF"
                        if target_f not in clean_e:
                            clean_e.append(target_f)
                    else:
                        errors.append(f"{local_bid}.{ef} cannot self-reference '{r_str}'.")
                elif r_str.startswith("B"):
                    if r_str not in valid_local_so_far:
                        errors.append(
                            f"{local_bid}.{ef} references '{r_str}' which is not an earlier block in this window ({sorted(valid_local_so_far)})."
                        )
                    elif r_str not in clean_e:
                        clean_e.append(r_str)
                elif r_str.startswith("N"):
                    if r_str not in prior_ids:
                        errors.append(f"{local_bid}.{ef} references unknown prior step '{r_str}'.")
                    elif r_str not in clean_e:
                        clean_e.append(r_str)
            if ef in ("updates", "retracts") and clean_e and not can_mutate:
                for downgraded in clean_e:
                    if downgraded not in edges.get("after", []):
                        edges.setdefault("after", []).append(downgraded)
                clean_e = []
            edges[ef] = clean_e

        # Append-only immutability: if an item originally targeted `N<k>` as extend, wire `after: ["N<k>"]`
        if converted_prior is not None:
            if (
                converted_prior not in edges["after"]
                and converted_prior not in edges["updates"]
                and converted_prior not in edges["contradicts"]
                and converted_prior not in edges["forgets"]
                and converted_prior not in edges["settles"]
                and converted_prior not in edges["retracts"]
            ):
                edges["after"].insert(0, converted_prior)

        overlap_upd_con = (set(edges["updates"]) | set(edges["retracts"])) & set(
            edges["contradicts"]
        )
        if overlap_upd_con:
            errors.append(
                f"{local_bid} cannot simultaneously `updates`/`retracts` and `contradicts` (keep dual-alive) the same target {sorted(overlap_upd_con)}."
            )

        raw_pasted = item.get("pasted")
        pasted_sids: list[str] = []
        if raw_pasted:
            p_resolved, _ = expand_span_pointers(raw_pasted, active_span_map)
            pasted_sids = [sid for sid in p_resolved if sid in active_span_map]

        win_sids_in_blk = [s for s in sids if s in {sp.span_id for sp in active_spans}]
        first_sp = active_span_map[(win_sids_in_blk or sids)[0]]
        compiled_sbs.append(
            CompiledSB(
                id=local_bid,
                session_id=first_sp.session_id,
                spans=sids,
                text=txt,
                op="new",
                standing=bool(item.get("standing") is True),
                facets=clean_facets,
                after=edges["after"],
                updates=edges["updates"],
                forgets=edges["forgets"],
                occurred_at_hint=occ_hint,
                contradicts=edges["contradicts"],
                happened=happened_val,
                settles=edges["settles"],
                retracts=edges["retracts"],
                pasted=pasted_sids,
            )
        )
        valid_local_so_far.add(local_bid)

    substantive_user = {
        sp.span_id
        for sp in active_spans
        if sp.role == "user"
        and sp.kind == "prose"
        and getattr(sp, "source_kind", "user_authored") not in ("pasted_external", "tool_log")
        and (
            len(sp.full_text.strip()) > 25
            or sum(1 for ch in sp.full_text if "\u4e00" <= ch <= "\u9fff") >= 8
        )
        and not _GREETING_RE.match(sp.full_text.strip())
        and not (profile == "work" and _WORK_CONTINUATION_ACK_RE.match(sp.full_text.strip()))
    }
    if substantive_user and min_user_coverage > 0.0:
        accounted_user = substantive_user & (bound_all | legacy_noop_spans)
        u_cov = len(accounted_user) / len(substantive_user)
        if u_cov < min_user_coverage:
            missing = sorted((substantive_user - (bound_all | legacy_noop_spans)), key=_span_sort_key)[:10]
            errors.append(
                f"Substantive user span coverage {u_cov:.1%} < {min_user_coverage:.0%}; unbound user spans: {missing} (bind every substantive exchange into a B<j> block)."
            )

    if atomic_truespan and "ANALYSIS:" not in cleaned.upper():
        substantive_msgs: dict[tuple[str, int], str] = {}
        for sp_a in active_spans:
            if sp_a.role not in ("user", "assistant"):
                continue
            if getattr(sp_a, "source_kind", "user_authored") in ("pasted_external", "tool_log"):
                continue
            txt_a = sp_a.full_text.strip()
            if not txt_a or txt_a.startswith(("<｜", "<|tool", "```tool")):
                continue
            if _GREETING_RE.match(txt_a):
                continue
            if profile == "work" and sp_a.role == "user" and _WORK_CONTINUATION_ACK_RE.match(txt_a):
                continue
            cjk_a = sum(1 for ch in txt_a if "\u4e00" <= ch <= "\u9fff")
            if len(txt_a) > 20 or cjk_a >= 6:
                substantive_msgs.setdefault((sp_a.session_id, sp_a.msg_idx), f"M{sp_a.msg_idx}")

        if len(substantive_msgs) >= 4:
            bound_msgs = {
                (active_span_map[sid].session_id, active_span_map[sid].msg_idx)
                for sid in bound_all
                if sid in active_span_map
            }
            t_cov = len(set(substantive_msgs.keys()) & bound_msgs) / len(substantive_msgs)
            if t_cov < 0.92:
                missing_m = [
                    m_lbl
                    for k_m, m_lbl in sorted(substantive_msgs.items())
                    if k_m not in bound_msgs
                ][:24]
                errors.append(
                    f"Substantive turn binding coverage {t_cov:.1%} < 92.0%; unbound substantive turns: {missing_m}. "
                    "Every substantive user message, paired assistant reply (bind its decisive conclusion/analysis sub-span M<k>.<p>), "
                    "and autonomous multi-step assistant investigation/hypothesis/execution turn must have >= 1 span bound to a B<j> block."
                )

    if errors:
        raise ContractViolation(errors)

    compiled_sbs = _seal_forgets_echo_spans(compiled_sbs, active_spans, active_span_map)
    return compiled_sbs, stop_msg_idx


def _render_dynamic_context_footer(
    window_spans: Sequence[Span],
    *,
    mode: str,
    active_steps: Sequence[str] = (),
    open_frontier: Sequence[str] = (),
    pending_frontier_spans: Sequence[Span] = (),
    existing_facets: Sequence[str] = (),
    reference_timestamp: str = "",
) -> str:
    """Render ALL dynamic per-call state strictly BELOW `STATIC_SYSTEM_PREFIX_END` so the static system
    instruction prefix remains 100% byte-identical across windows/sessions for KV prefix caching."""
    parts: list[str] = [STATIC_SYSTEM_PREFIX_END]
    ref_ts = (reference_timestamp or "").strip() or "(unspecified)"
    parts.append(f"## REFERENCE_KNOWN_AT:\n{ref_ts}")

    facets_list = list(existing_facets) if existing_facets else []
    facets_txt = json.dumps(facets_list, ensure_ascii=False) if facets_list else "(none)"
    parts.append(
        f"## EXISTING_CANONICAL_FACETS (Reuse exact label when same recurring category):\n{facets_txt}"
    )

    if mode == "dynamic":
        f_txt = "\n".join(open_frontier) if open_frontier else "(none)"
        pend_txt = ""
        if pending_frontier_spans:
            pend_rendered = render_spans_for_prompt(pending_frontier_spans)
            pend_txt = (
                "\n### PENDING_CARRIED_SPANS (Uncompiled spans carried from preceding turn — bind into new immutable B<j> blocks when resolved):\n"
                f"{pend_rendered}"
            )
        parts.append(
            "## RECENT_SESSION_FRONTIER (Recent active SBs in this session — never mutate in-place; continue via new `B<j>` with `\"after\": [\"N<x>\"]` or supersede via `\"updates\": [\"N<x>\"]`):\n"
            f"{f_txt}{pend_txt}"
        )

    steps_label = (
        "RETRIEVED_HISTORY_CANDIDATES (Active historical SBs woken up from store, for `after` / `updates` / `forgets` / `contradicts` linking)"
        if mode == "dynamic"
        else "ACTIVE_STEPS (Earlier immutable blocks, for `after` / `updates` / `forgets` / `contradicts` linking)"
    )
    steps_block = "\n".join(active_steps) if active_steps else "(none)"
    parts.append(f"## {steps_label}:\n{steps_block}")

    spans_block = render_spans_for_prompt(window_spans)
    parts.append(f"## WINDOW_SPANS (Compile these spans into Forward Immutable SB JSON):\n{spans_block}\n")
    return "\n\n".join(parts)


def build_window_prompt(
    window_spans: Sequence[Span],
    *,
    active_steps: Sequence[str] = (),
    open_frontier: Sequence[str] = (),
    pending_frontier_spans: Sequence[Span] = (),
    existing_facets: Sequence[str] = (),
    reference_timestamp: str = "",
    domain: str = "chat",
    scene: str = "human_assistant",
    compile_profile: str | None = None,
    mode: str = "batch",
    atomic_truespan: bool = False,
) -> str:
    """Build Forward Immutable SB JSON compilation prompt with 100% frozen static KV prefix above `STATIC_SYSTEM_PREFIX_END`."""
    profile = resolve_compile_profile(compile_profile, domain=domain, scene=scene)
    if atomic_truespan:
        return _build_atomic_truespan_prompt(
            window_spans,
            profile=profile,
            active_steps=active_steps,
            existing_facets=existing_facets,
            reference_timestamp=reference_timestamp,
        )
    if profile == "work":
        return _build_work_profile_prompt(
            window_spans,
            active_steps=active_steps,
            open_frontier=open_frontier,
            pending_frontier_spans=pending_frontier_spans,
            existing_facets=existing_facets,
            reference_timestamp=reference_timestamp,
            mode=mode,
        )

    carry_rule = (
        'In streaming mode, set `"carry_from": null` when all messages in `WINDOW_SPANS` are compiled, or set `"carry_from": "M<k>"` (with `k` strictly greater than the first message index in `WINDOW_SPANS`) ONLY when trailing message(s) `M<k>..` start an unfinished mid-thought exchange awaiting a reply.'
        if mode == "dynamic"
        else 'In batch mode, compile through the end of `WINDOW_SPANS` and set `"carry_from": null`.'
    )
    footer = _render_dynamic_context_footer(
        window_spans,
        mode=mode,
        active_steps=active_steps,
        open_frontier=open_frontier,
        pending_frontier_spans=pending_frontier_spans,
        existing_facets=existing_facets,
        reference_timestamp=reference_timestamp,
    )

    return f"""You are the TrueSpan Forward Immutable Semantic Block Compiler (mode={mode}, domain={domain}, scene={scene}).
Output ONLY a valid JSON object matching the Forward Immutable SB schema below (zero markdown prose, zero ANALYSIS section).

## Core Compilation Principles (LCE Frozen Definition)
1. **SB Is the Specific Matter Being Discussed (Append-Only Immutable, Cohesive Granularity)**:
   - Every block `B1`, `B2`, ... is an append-only immutable semantic unit (`op="new"`). Never overwrite or re-emit earlier `N<x>` IDs.
   - Keep back-and-forth turns around the SAME specific claim, question-and-answer, direct agreement/objection, or micro-event in ONE `B<j>`. Start a new `B<j>` whenever the conversation moves to a new independent argument, concrete case/experience, causal explanation, decision, or incidental personal/health/preference disclosure.
   - **Pasted / Third-Party Material (`pasted`)**: text pasted in, forwarded, or handed to the assistant to polish/rewrite/translate that is **someone else's** draft, story, article, log, or rule (including `SRC=PASTED_EXTERNAL` spans or third-party originals repeated by the assistant such as `"Original by <other person>"`) is NOT the user's own preference or account: list those span IDs in `"pasted": ["M<k>.<p>"]` (`[]` otherwise), summarize in one concise line noting it is third-party/forwarded material (e.g. `"User asks to polish a third-party passage by <Name> about ..."`), and never mark it `standing: true` or emit `updates`. **Exception**: if a draft to polish is explicitly about the user's own life, experience, health, or plans, it IS the user's own account — leave `"pasted": []`. For `SRC=LONGFORM_ESSAY`, compile section-level thesis progression blocks.
2. **Human-Primary, Assistant-Subordinate Span Binding (`>= 92%` Substantive User Coverage)**:
   - Readout dereferences `SB.spans` 1:1 with zero adjacent-turn expansion. Bind `>= 92%` of substantive `user_authored` spans (omitting only pure one-word greetings or empty filler).
   - Assistant speech is subordinate: do NOT lazily bind entire multi-paragraph assistant walls of chatter or tutorials via whole-message `"M<k>"` when `"M<k>"` has multiple sub-spans; bind the user's spans (`"M<u>"` or `"M<u>.<p>"`) plus ONLY the specific relevant assistant conclusion, answer, or decisive result paragraph (`"M<k>.<p>"` or `"M<k>.<a>-<b>"`).
3. **Subject + Predicate + Object Sentence Trunk (`text`, 12-160 chars, Same Primary Language, Human-Primary Subject, Zero Raw Measurements)**:
   - Write `text` in the same primary natural language as the user's messages as a clean human-primary Subject + Predicate + Object understanding (`主语 + 谓语 + 宾语`, specific enough to identify WHICH matter is discussed). Frame `SB.text` from the user's action, request, decision, or experience rather than starting with `"Assistant provides..."` (use an assistant/system subject only when a turn is purely an autonomous system/assistant event with no user message).
   - When a user's episodic request (such as writing help, editing, translation, Q&A, or brainstorming) incidentally reveals a personal preference, taste, dislike, health/medical history, hobby, family/cultural background, or personal boundary, `text` MUST explicitly capture that personal disclosure rather than summarizing the turn as a generic task-only wrapper.
   - Preserve proper entity/product/module/version identifiers that name the subject (`PostgreSQL`, `TrueSpan v4`, `Python 3.12`, `Stage-1`, `gateway_router.py`), while STRICTLY EXCLUDING concrete numeric values, measurements (`ms`, `KB`, `%`, `$`), dates/timestamps, clock times, commit hashes, line numbers, formulas, step lists, and code blocks from `text` (all concrete numbers, code, and dates live in the bound raw `spans`).
   - Set `"occurred_at_hint": "YYYY-MM-DD"` only when a turn explicitly states a past real-world event date earlier than `REFERENCE_KNOWN_AT` (`null` otherwise).
4. **Five Governance Primitives (`after`, `updates`, `contradicts`, `forgets`, `standing`) & Anti-Greedy-Snake Rule**:
   - **Rule 9 (`after` Anti-Greedy-Snake)**: emit `"after": ["N<x>"]` or `["B<y>"]` ONLY when advancing or revisiting the EXACT SAME concrete matter. NEVER link `after` merely because turns are adjacent, overlap in time, or belong to the same broad project or course (unrelated remarks and distinct sub-topics MUST leave `"after": []`).
   - `updates` vs `retracts`: emit `"updates": ["N<x>"]` when real-world state, preference, plan, diagnosis, or rule evolved over time (e.g. moved or switched from A to B); emit `"retracts": ["N<x>"]` when an earlier claim or assumption is explicitly withdrawn or corrected as mistaken (e.g. "actually I misspoke earlier, it was not X" — keeps history active rather than sealing it like `forgets`).
   - `happened` / `settles`: memory-side terminator fields (`"happened": "past" | "open" | "unknown"`). Use `"past"` as the DEFAULT for almost all blocks — including already-uttered requests, questions, decisions, completed actions, reported experiences, facts, preferences, and narrative present-tense summaries of what occurred in this turn (`"User asks..."`, `"User implements..."`, `"User prefers..."` are ALL `"past"`). Reserve `"open"` STRICTLY for uncompleted future plans, pending intentions, or unexecuted commitments explicitly awaiting a future outcome (e.g. `"User plans to visit Kyoto next month"`, `"User intends to migrate database after Q3"`). Emit `"settles": ["N<x>"]` when a block records that an earlier `[open]` plan or intent was completed, cancelled, or resolved.
   - `contradicts`: emit `"contradicts": ["N<x>"]` or `["B<y>"]` ONLY when this turn itself directly conflicts with an earlier un-retracted active fact (link to the `1-2` most direct contradicting block(s)). NEVER emit `contradicts` from ordinary later work/continuation turns back onto an earlier denial block.
   - `forgets`: earlier `N<x>` or `B<y>` explicitly ordered forgotten or deleted by the user — list concrete same-window `B<y>` or prior `N<x>` IDs directly (including `standing: true` blocks AND the immediately preceding turn block if that turn prompted the forget request); use `["SELF"]` strictly when no block holds the forgotten item; bind ONLY the forget sub-span and assistant forget-confirmation sub-span onto the `forgets` block without sweeping co-located unrelated sibling facts.
   - `standing`: set `"standing": true` STRICTLY for explicit durable cross-session instructions, core persona/identity declarations, chronic medical conditions/allergies/dietary taboos, or persistent communication/formatting rules meant to hold across future sessions (`"always..."`, `"whenever..., do..."`, `"never..."`, `"I prefer..."`); set `"standing": false` for episodic tasks, proofreading/translation drafts, casual Q&A, repeated anecdotes, or transient plans.
   - `facets`: `0-2` short category labels only for countable recurring episode classes (reusing `EXISTING_CANONICAL_FACETS` when matching; `[]` otherwise).
5. **Streaming Frontier Cursor (`carry_from`)**:
   - {carry_rule}

## Required JSON Output Schema
{{
  "blocks": [
    {{
      "id": "B1",
      "spans": ["M1", "M2.2"],
      "text": "...",
      "standing": true,
      "happened": "past",
      "facets": [],
      "after": [],
      "updates": [],
      "settles": [],
      "retracts": [],
      "forgets": [],
      "contradicts": [],
      "pasted": [],
      "occurred_at_hint": null
    }},
    {{
      "id": "B2",
      "spans": ["M3.1", "M4.1"],
      "text": "...",
      "standing": false,
      "happened": "open",
      "facets": [],
      "after": [],
      "updates": [],
      "settles": [],
      "retracts": [],
      "forgets": [],
      "contradicts": [],
      "pasted": [],
      "occurred_at_hint": null
    }}
  ],
  "carry_from": null
}}

{footer}"""


def build_repair_prompt(errors: Sequence[str]) -> str:
    joined = "\n".join(f"- {e}" for e in errors)
    return (
        "CONTRACT VIOLATION — Your previous output failed TrueSpan validation:\n"
        f"{joined}\n\n"
        'Fix ALL violations above and re-emit ONLY the complete valid JSON object `{"blocks": [...], "carry_from": null}`.'
    )


def _build_work_profile_prompt(
    window_spans: Sequence[Span],
    *,
    active_steps: Sequence[str] = (),
    open_frontier: Sequence[str] = (),
    pending_frontier_spans: Sequence[Span] = (),
    existing_facets: Sequence[str] = (),
    reference_timestamp: str = "",
    mode: str = "batch",
) -> str:
    """Forward Immutable SB `work` Compile Profile (Coding/Build, Architecture, Debugging & Long-Form Writing)."""
    carry_rule = (
        'In streaming mode, set `"carry_from": null` when all messages in `WINDOW_SPANS` are compiled, or `"carry_from": "M<k>"` (with `k` strictly greater than the first message index) only when trailing message(s) open an unfinished mid-thought step.'
        if mode == "dynamic"
        else 'In batch mode, compile through the end of `WINDOW_SPANS` and set `"carry_from": null`.'
    )
    footer = _render_dynamic_context_footer(
        window_spans,
        mode=mode,
        active_steps=active_steps,
        open_frontier=open_frontier,
        pending_frontier_spans=pending_frontier_spans,
        existing_facets=existing_facets,
        reference_timestamp=reference_timestamp,
    )

    return f"""You are the TrueSpan Forward Immutable Semantic Block Compiler (`compile_profile=work`, mode={mode}) for Engineering, Debugging, Architecture & Writing.
Output ONLY a valid JSON object matching the Forward Immutable SB schema below (zero markdown commentary, zero ANALYSIS section).

## Core Work Compilation Principles (LCE Frozen Definition)
1. **Append-Only Immutable Blocks Along Two Work Axes (Cohesive Per-Matter Granularity)**:
   - Every block `B1`, `B2`, ... is append-only immutable (`op="new"`). Never mutate earlier `N<x>` blocks in-place.
   - **Axis A (Work Progression)**: compile each distinct concrete investigation matter, root-cause diagnosis, falsified hypothesis, architectural/config fix, or manuscript section into its own cohesive `B<j>` (never merge a multi-phase session into one giant mega-block).
   - **Axis B (Human Decisions & Provenance)**: split distinct human decisions, standing engineering/editorial redlines, and incidental personal/workflow disclosures into standalone `B<j>` blocks. For pasted/forwarded third-party material (`SRC=PASTED_EXTERNAL`, someone else's document/draft/log/article, or an external original repeated by the assistant), list those span IDs in `"pasted": ["M<k>.<p>"]` (`[]` otherwise) and summarize in one concise line noting it is quoted/forwarded rather than treating pasted text as user speech, `standing`, or `updates`.
2. **Human-Primary + Autonomous-Step Evidence Binding (`>= 92%` Substantive Turn Coverage)**:
   - Readout dereferences `SB.spans` 1:1 with zero adjacent-turn expansion. Bind `>= 92%` of substantive `user_authored` spans and substantive turns (omitting only bare one-word greetings or empty filler).
   - Conversational replies: do NOT lazily bind huge multi-paragraph assistant messages in full via `"M<k>"` when `"M<k>"` contains tutorials, chatter, or bulky intermediate dumps; bind the user's spans (`"M<u>"` or `"M<u>.<p>"`) plus ONLY the specific decisive assistant diagnosis, conclusion, or result sub-span(s) (`"M<k>.<p>"` or `"M<k>.<a>-<b>"`).
   - Autonomous multi-step agent runs: when consecutive `assistant` messages (`M<a>..M<b>`) autonomously inspect code/data, test hypotheses, propose designs, or execute steps without user interruption, compile each coherent autonomous investigation/proposal/execution phase into its own `B<j>` block (`"M<a>.1"` or `"M<a>-M<b>"`) so zero autonomous findings or trial outcomes are skipped.
3. **Subject + Predicate + Object Sentence Trunk (`text`, 14-160 chars, Same Primary Language, Human-Primary Subject, Proper Names Kept, Zero Measurements)**:
   - Write `text` in the same primary natural language as the user's turns as a concise human-primary Subject + Predicate + Object understanding (`主语 + 谓语 + 宾语`, specific enough to identify WHICH module/decision/issue is discussed). Frame `SB.text` from the user's action, request, diagnosis, or decision rather than starting with `"Assistant provides..."` (use an assistant/system subject only when a turn is purely an autonomous system/assistant event with no user message).
   - Keep proper entity/module/file/table/model/version names (`PostgreSQL`, `TrueSpan v4`, `Python 3.12`, `Stage-1`, `lines.sqlite`, `gateway_router.py`), while STRICTLY EXCLUDING concrete numeric measurements (`ms`, `KB`, `QPS`, `%`, `$`), bare decimal scores, git commit hex SHAs, source line numbers (`L746`), dates/timestamps, formulas, step lists, and fenced code blocks from `text` (all concrete numbers, SHAs, dates, and code remain in bound `spans`).
   - Set `"occurred_at_hint": "YYYY-MM-DD"` only when a turn explicitly reports a past real-world event date earlier than `REFERENCE_KNOWN_AT` (`null` otherwise).
4. **Five Governance Primitives (`after`, `updates`, `contradicts`, `forgets`, `standing`) & Anti-Greedy-Snake Rule**:
   - **Rule 9 (`after` Anti-Greedy-Snake)**: emit `"after": ["N<x>"]` or `["B<y>"]` ONLY when advancing or revisiting the EXACT SAME concrete task/matter (e.g. executing a prior decision or falsifying a specific prior hypothesis). NEVER link `after` merely because turns are adjacent, overlap in time, or belong to the same broad project (project-level grouping belongs to Tree; independent tasks and side-remarks MUST keep `"after": []`).
   - `updates` vs `retracts`: emit `"updates": ["N<x>"]` when real-world state, parameter, schema, draft thesis, or decision evolved over time (e.g. moved or switched from A to B); emit `"retracts": ["N<x>"]` when an earlier claim or assumption is explicitly withdrawn or corrected as mistaken (e.g. "actually I misspoke earlier, it was not X" — keeps history active rather than sealing it like `forgets`).
   - `happened` / `settles`: memory-side terminator fields (`"happened": "past" | "open" | "unknown"`). Use `"past"` as the DEFAULT for almost all blocks — including already-uttered requests, questions, decisions, completed actions, reported experiences, facts, preferences, and narrative present-tense summaries of what occurred in this turn (`"User asks..."`, `"User implements..."`, `"User prefers..."` are ALL `"past"`). Reserve `"open"` STRICTLY for uncompleted future plans, pending intentions, or unexecuted commitments explicitly awaiting a future outcome (e.g. `"User plans to visit Kyoto next month"`, `"User intends to migrate database after Q3"`). Emit `"settles": ["N<x>"]` when a block records that an earlier `[open]` plan or intent was completed, cancelled, or resolved.
   - `contradicts`: emit `"contradicts": ["N<x>"]` or `["B<y>"]` ONLY when this turn itself directly conflicts with an earlier un-retracted active fact or evidence (link to the `1-2` most direct contradicting block(s)). NEVER emit `contradicts` from ordinary later work/continuation turns back onto an earlier denial block.
   - `forgets`: earlier `N<x>` or `B<y>` explicitly ordered forgotten or deleted from memory — list concrete same-window `B<y>` or prior `N<x>` IDs directly (including `standing: true` blocks AND the immediately preceding turn block if that turn prompted the forget request); use `["SELF"]` strictly when no block holds the forgotten item; bind ONLY the forget sub-span and assistant forget-confirmation sub-span onto the `forgets` block without sweeping co-located unrelated sibling facts.
   - `standing`: set `"standing": true` only for durable cross-session architectural invariants, engineering/review/release redlines, editorial mandates, or persistent personal/workflow rules; set `"standing": false` for single build steps or episodic debugging runs.
   - `facets`: `0-2` short category tags for countable recurring episode classes (reusing `EXISTING_CANONICAL_FACETS` when matching; `[]` otherwise).
5. **Streaming Frontier Cursor (`carry_from`)**:
   - {carry_rule}

## Required JSON Output Schema
{{
  "blocks": [
    {{
      "id": "B1",
      "spans": ["M1", "M2.2"],
      "text": "...",
      "standing": true,
      "happened": "past",
      "facets": [],
      "after": [],
      "updates": [],
      "settles": [],
      "retracts": [],
      "forgets": [],
      "contradicts": [],
      "pasted": [],
      "occurred_at_hint": null
    }},
    {{
      "id": "B2",
      "spans": ["M3.1"],
      "text": "...",
      "standing": false,
      "happened": "open",
      "facets": [],
      "after": [],
      "updates": [],
      "settles": [],
      "retracts": [],
      "forgets": [],
      "contradicts": [],
      "pasted": [],
      "occurred_at_hint": null
    }}
  ],
  "carry_from": null
}}

{footer}"""


def _build_atomic_truespan_prompt(
    window_spans: Sequence[Span],
    *,
    profile: str,
    active_steps: Sequence[str] = (),
    existing_facets: Sequence[str] = (),
    reference_timestamp: str = "",
) -> str:
    """Batch Cold-Start Forward Immutable SB Compilation Prompt (100% Frozen Static KV Prefix above `STATIC_SYSTEM_PREFIX_END`)."""
    standing_rule = (
        'Set `"standing": true` only for durable cross-session engineering/architecture invariants, '
        'review/release/safety redlines, editorial/formatting mandates, or persistent personal/workflow rules; '
        'set `"standing": false` for episodic investigations, single task steps, or transient status.'
        if profile == "work"
        else 'Set `"standing": true` STRICTLY for explicit durable cross-session instructions, '
        'core persona/identity declarations, chronic medical conditions/allergies/dietary taboos, '
        'or persistent communication/formatting rules meant to hold across future sessions '
        '("always...", "whenever..., do...", "never...", "I prefer..."); '
        'set `"standing": false` for episodic tasks, proofreading/translation drafts, casual Q&A, '
        'repeated anecdotes, transient plans, or superseded states.'
    )
    incidental_rule = (
        ""
        if profile == "work"
        else "\n   - When a user's episodic request (such as writing help, editing, translation, Q&A, or brainstorming) "
        "incidentally reveals a personal preference, taste, dislike, health/medical history, hobby, "
        "family/cultural background, or personal boundary, `text` MUST explicitly capture that personal disclosure "
        "rather than summarizing the turn as a generic task-only wrapper."
    )
    footer = _render_dynamic_context_footer(
        window_spans,
        mode="batch",
        active_steps=active_steps,
        existing_facets=existing_facets,
        reference_timestamp=reference_timestamp,
    )
    return f"""You are the TrueSpan Forward Immutable Semantic Block Batch Compiler (`compile_profile={profile}`).
Output ONLY a valid JSON object matching the Forward Immutable SB schema below (zero prose outside JSON, zero ANALYSIS section).

## First Principle: `SB.spans` Is a `1:1` Exact Evidence Pointer (LCE Frozen Definition)
At query time, readout outputs ONLY the exact `M<k>.<p>` spans bound to each retrieved SB (`1:1` direct dereferencing with zero adjacent-turn expansion). Obey four structural invariants:

1. **Cohesive Per-Matter Granularity (Split Independent Arguments, Cases, Decisions & Side-Facts)**:
   - Keep turns around the SAME specific claim, question-and-answer, direct agreement/objection, or micro-event in ONE `B<j>`. Whenever the conversation advances to a new independent argument, new concrete case/experience, new causal explanation, or new action decision — or whenever the user incidentally discloses an ongoing personal state, health/medical or therapy background, or durable workflow/formatting preference inside a task or draft — start a new standalone `B<j>` (never collapse an entire multi-phase session into one mega-block).
   - **Pasted / Third-Party Material (`pasted`)**: for `SRC=PASTED_EXTERNAL` or any pasted/forwarded third-party draft, story, article, or log handed to the assistant to polish/rewrite (including `"Original by <other person>"` repeated by the assistant) that is NOT about the user themselves, list those span IDs in `"pasted": ["M<k>.<p>"]` (`[]` otherwise), summarize in one concise line noting it is third-party/forwarded material, and never mark it `standing: true` or emit `updates` (drafts explicitly about the user's own life/experience/health leave `"pasted": []`). For `SRC=LONGFORM_ESSAY` manuscripts, compile section-level thesis progression blocks.

2. **Human-Primary + Autonomous-Step Turn Coverage (`>= 92%` of Substantive `user` AND `assistant` Turns Bound)**:
   - Bind `>= 92%` of ALL substantive messages (`M<k>`, both `user` and `assistant`) across `WINDOW_SPANS` (omitting only pure one-word greetings or empty protocol headers).
   - **Conversational Exchanges**: whenever a block binds a user turn `M<u>`, ALSO bind the decisive `assistant` conclusion/diagnosis/answer sub-span(s) `M<u+1>.<p>` (never leave a substantive assistant reply turn completely unbound; within a long multi-paragraph assistant turn `M<k>`, bind ONLY the relevant conclusion/result sub-span `M<k>.<p>` rather than sweeping bulky chatter/tutorial sub-spans via whole-message `"M<k>"`).
   - **Autonomous Multi-Step Agent Runs**: when `WINDOW_SPANS` contains consecutive `assistant` messages (`M<a>..M<b>`) where an agent autonomously inspects files, tests hypotheses, proposes designs, falsifies trials, or executes steps without user interruption, compile each coherent autonomous investigation/proposal/execution phase into its own `B<j>` block (binding `"M<a>.1"` or `"M<a>-M<b>"` across those agent turns so zero autonomous steps, intermediate proposals, or findings are skipped).

3. **Subject + Predicate + Object Sentence Trunk (`text`, 14-160 chars, Same Primary Language, Human-Primary Subject, Proper Names Kept, Zero Measurements)**:
   - Write `text` in the same primary natural language as the user's messages as a clean human-primary Subject + Predicate + Object sentence trunk (`主语 + 谓语 + 宾语`, specific enough to identify WHICH matter/module/entity is discussed). Frame `SB.text` from the user's action, request, decision, or experience rather than starting with `"Assistant provides..."` (use an assistant/system subject only when a turn is purely an autonomous system/assistant event with no user message).{incidental_rule}
   - Preserve proper entity/person/product/module/table/model/version names (`PostgreSQL`, `TrueSpan v4`, `Python 3.12`, `Stage-1`, `bge-small-zh-v1.5`, `gateway_router.py`), while STRICTLY EXCLUDING concrete numeric measurements (`ms`, `KB`, `QPS`, `%`, `$`), bare decimal scores, git commit hex SHAs, source line numbers (`L746`), calendar dates/timestamps, clock times, formulas, step lists, and fenced code blocks from `text` (all concrete numbers, SHAs, dates, and code stay losslessly inside the bound `spans`).
   - Set `"occurred_at_hint": "YYYY-MM-DD"` only when a turn explicitly states a past real-world event date earlier than `REFERENCE_KNOWN_AT` (`null` otherwise).

4. **Five Governance Primitives (`updates`, `after`, `forgets`, `contradicts`, `standing`) & Anti-Greedy-Snake Rule**:
   - **Rule 9 (`after` Anti-Greedy-Snake)**: emit `"after": ["B<y>"]` or `["N<x>"]` ONLY when advancing or revisiting the EXACT SAME concrete matter. NEVER link `after` merely because turns are adjacent in dialogue, overlap in time, or belong to the same broad project or course (project-level grouping belongs to Tree; independent matters and standalone remarks MUST keep `"after": []`).
   - `updates` vs `retracts`: emit `"updates": ["N<x>"]` (or `["B<y>"]`) when real-world state, parameter, todo, diagnosis, or rule evolved over time (e.g. moved or switched from A to B); emit `"retracts": ["N<x>"]` (or `["B<y>"]`) when an earlier claim or assumption is explicitly withdrawn or corrected as mistaken (e.g. "actually I misspoke earlier, it was not X" — keeps history active rather than sealing it like `forgets`).
   - `happened` / `settles`: memory-side terminator fields (`"happened": "past" | "open" | "unknown"`). Use `"past"` as the DEFAULT for almost all blocks — including already-uttered requests, questions, decisions, completed actions, reported experiences, facts, preferences, and narrative present-tense summaries of what occurred in this turn (`"User asks..."`, `"User implements..."`, `"User prefers..."` are ALL `"past"`). Reserve `"open"` STRICTLY for uncompleted future plans, pending intentions, or unexecuted commitments explicitly awaiting a future outcome (e.g. `"User plans to visit Kyoto next month"`, `"User intends to migrate database after Q3"`). Emit `"settles": ["B<y>"]` or `["N<x>"]` when a block records that an earlier `[open]` plan or intent was completed, cancelled, or resolved.
   - `contradicts`: emit `"contradicts": ["B<y>"]` or `["N<x>"]` ONLY when this turn itself directly conflicts with an earlier un-retracted active fact or evidence (link to the `1-2` most direct contradicting block(s)). NEVER emit `contradicts` from ordinary later work/continuation turns back onto an earlier denial block.
   - `forgets`: earlier `B<y>` or `N<x>` explicitly ordered forgotten, deleted, or retracted from memory — list concrete same-window `B<y>` or prior `N<x>` IDs directly (including `standing: true` blocks AND the immediately preceding turn block if that turn prompted the forget request); use `["SELF"]` strictly when no block holds the forgotten item; bind ONLY the forget sub-span and assistant forget-confirmation sub-span onto the `forgets` block without sweeping co-located unrelated sibling facts.
   - `standing`: {standing_rule}
   - `facets`: `0-2` concrete recurring subsystem/event category names only for countable recurring episodes (reusing `EXISTING_CANONICAL_FACETS` below when matching; `[]` otherwise).
   - Set `"carry_from": null` to compile the entire batch window.

## Required JSON Output Schema
{{
  "blocks": [
    {{
      "id": "B1",
      "spans": ["M1", "M2.2"],
      "text": "...",
      "standing": false,
      "happened": "past",
      "facets": ["量化数据管线"],
      "after": [],
      "updates": [],
      "settles": [],
      "retracts": [],
      "forgets": [],
      "contradicts": [],
      "pasted": [],
      "occurred_at_hint": null
    }},
    {{
      "id": "B2",
      "spans": ["M3", "M4.1"],
      "text": "...",
      "standing": false,
      "happened": "open",
      "facets": [],
      "after": [],
      "updates": ["B1"],
      "settles": [],
      "retracts": [],
      "forgets": [],
      "contradicts": [],
      "pasted": [],
      "occurred_at_hint": null
    }},
    {{
      "id": "B3",
      "spans": ["M5.1"],
      "text": "...",
      "standing": true,
      "happened": "past",
      "facets": [],
      "after": [],
      "updates": [],
      "settles": [],
      "retracts": [],
      "forgets": [],
      "contradicts": [],
      "occurred_at_hint": null
    }}
  ],
  "carry_from": null
}}

{footer}"""
