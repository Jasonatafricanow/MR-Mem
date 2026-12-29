"""Host Body inline semantic proposal protocol, prompt piggyback builder, reply stripper, and 3-tier deterministic guard (ADR-0034 / TrueSpan v4.3)."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from .contract import (
    _EXPLICIT_NO_CHANGE_RE,
    _NOOP_FORBIDDEN_COMMIT_RE,
    VALID_HAPPENED_STATES,
    CompiledSB,
    ContractViolation,
    allows_state_mutation,
    expand_span_pointers,
    extract_noop_span_ids,
    parse_and_lock_window,
    resolve_compile_profile,
)
from .segmenter import Span

PROPOSAL_SCHEMA_VERSION = "truespan_body_proposal_v1"
PROPOSAL_OPEN_TAG = "<mr_mem_proposal>"
PROPOSAL_CLOSE_TAG = "</mr_mem_proposal>"
PIGGYBACK_STATIC_PREFIX_END = "<!-- MR_MEM_BODY_PROPOSAL_STATIC_PREFIX_END -->"

ADMISSION_PATH_FAST = "body_inline_zero_llm"
ADMISSION_PATH_REPAIRED = "body_inline_repaired_zero_llm"
ADMISSION_PATH_FALLBACK = "compiler_fallback"

VALID_PROPOSAL_ACTIONS: tuple[str, ...] = (
    "new",
    "extend",
    "updates",
    "retracts",
    "settles",
    "contradicts",
    "forgets",
    "noop",
    "skip",
)

_ACTION_ALIASES: dict[str, str] = {
    "new": "new",
    "create": "new",
    "extend": "extend",
    "updates": "updates",
    "update": "updates",
    "supersede": "updates",
    "retracts": "retracts",
    "retract": "retracts",
    "settles": "settles",
    "settle": "settles",
    "contradicts": "contradicts",
    "contradict": "contradicts",
    "conflict": "contradicts",
    "forgets": "forgets",
    "forget": "forgets",
    "noop": "noop",
    "skip": "skip",
}

_PROPOSAL_TAG_RE = re.compile(
    r"<mr_mem_proposal>\s*(.*?)\s*</mr_mem_proposal>",
    re.DOTALL | re.IGNORECASE,
)
_UNCLOSED_OPEN_TAG_RE = re.compile(r"<mr_mem_proposal\b[\s\S]*$", re.IGNORECASE)
_STRAY_CLOSE_TAG_RE = re.compile(r"</mr_mem_proposal>", re.IGNORECASE)
_JSON_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*([\s\S]*?)\s*```\s*$", re.IGNORECASE)
_SPAN_ID_RE = re.compile(r"^M(\d+)\.(\d+)$", re.IGNORECASE)
_MSG_ID_RE = re.compile(r"^M(\d+)$", re.IGNORECASE)
_REL_MSG_ANCHOR_RE = re.compile(r"^(msg|user|assistant):(\d+)$", re.IGNORECASE)
_GLOBAL_SB_ID_RE = re.compile(r"^N\d+$", re.IGNORECASE)
_LOCAL_SB_ID_RE = re.compile(r"^B\d+$", re.IGNORECASE)
_TOKEN_SPLIT_RE = re.compile(r"[\u4e00-\u9fff]|[A-Za-z0-9_./:-]+|[^\sA-Za-z0-9_\u4e00-\u9fff]")
_REPAIRABLE_LINT_RE = re.compile(
    r"^[BN]\d+\s+\(.*\):\s+forbidden\s+(?:raw fenced code block|multi-line raw code/log block)\s+in SB text$",
    re.DOTALL,
)


def estimate_prompt_tokens(text: str) -> int:
    """Conservative upper-bound token estimator (CJK ~= 1 tok/char, ASCII ~= 1 tok/3.5 chars)."""
    if not text:
        return 0
    total = 0.0
    for m in _TOKEN_SPLIT_RE.finditer(text):
        tok = m.group(0)
        if "\u4e00" <= tok[0] <= "\u9fff":
            total += 1.0
        elif tok[0].isascii() and (tok[0].isalnum() or tok[0] == "_"):
            total += max(1.0, len(tok) / 3.5)
        else:
            total += 0.75
    return int(math.ceil(total))


def _truncate_chars(text: str, max_chars: int) -> str:
    clean = " ".join((text or "").split())
    if len(clean) <= max_chars:
        return clean
    if max_chars <= 3:
        return clean[:max_chars]
    return clean[: max_chars - 1].rstrip(" ,;，；、") + "…"


def _format_candidate_line(item: str | Mapping[str, Any], *, max_chars: int) -> str:
    if isinstance(item, Mapping):
        gid = str(item.get("global_id") or item.get("id") or "").strip().upper()
        txt = str(item.get("text") or "").strip()
        facets = item.get("facets") or ()
        fc_str = ""
        if isinstance(facets, (list, tuple)) and facets:
            fc_clean = [str(f).strip() for f in facets if str(f).strip()][:2]
            if fc_clean:
                fc_str = f"[{','.join(fc_clean)}] "
        prefix = f"{gid}: {fc_str}" if gid else fc_str
        body_budget = max(12, max_chars - len(prefix))
        return f"- {prefix}{_truncate_chars(txt, body_budget)}"

    raw = " ".join(str(item or "").split())
    if not raw:
        return ""
    # Preserve leading `N<k>` ID even when the input line carries verbose metadata brackets.
    m = re.match(r"^(N\d+)\b(?:\s*\[[^\]]*\])*\s*:\s*(.*)$", raw)
    if m:
        gid, body = m.group(1), m.group(2)
        prefix = f"{gid}: "
        body_budget = max(12, max_chars - len(prefix))
        return f"- {prefix}{_truncate_chars(body, body_budget)}"
    return f"- {_truncate_chars(raw, max_chars)}"


def build_body_piggyback_static_prefix(compile_profile: str | None = None) -> str:
    """Return a 100% turn-invariant static prefix for the Host Body inline proposal channel."""
    prof = resolve_compile_profile(compile_profile)
    return (
        f"[MR-Mem Proposal|{prof}]\n"
        "Append hidden trailer after reply (stripped; never mention):\n"
        f"{PROPOSAL_OPEN_TAG}"
        '{"v":1,"items":[{"action":"new|extend|updates|retracts|settles|contradicts|forgets|noop",'
        '"target_id":"N<k>","anchors":["user"],"text":"..."}]}'
        f"{PROPOSAL_CLOSE_TAG}\n"
        "Opt keys: spans,facets,after,updates,retracts,settles,contradicts,forgets,standing,happened(past|open|unknown),occurred_at_hint(YYYY-MM-DD).\n"
        "Rules: user lang S-P-O trunk, no code blocks/lists/formulas; "
        "extend=append SB after N<k>; updates/retracts disjoint from contradicts; "
        "forgets=prior N<k> (SELF if same-turn); "
        "standing=true only for durable rules (false=episodic); "
        "noop=ack only (never state commits).\n"
        f"{PIGGYBACK_STATIC_PREFIX_END}"
    )


def _format_inspiration_piggyback_block(
    inspiration_candidate: Mapping[str, Any] | Any,
    *,
    max_block_tokens: int = 90,
) -> str:
    """Format a single `[INSPIRATION_CANDIDATE id=insp_xxx]` block strictly within `<= 90` tokens."""
    if isinstance(inspiration_candidate, Mapping):
        mat_id = str(
            inspiration_candidate.get("material_id") or inspiration_candidate.get("id") or ""
        ).strip()
        content = str(inspiration_candidate.get("content") or "").strip()
    else:
        mat_id = str(getattr(inspiration_candidate, "material_id", "") or "").strip()
        content = str(getattr(inspiration_candidate, "content", "") or "").strip()
    if not mat_id or not content:
        return ""

    header = f"[INSPIRATION_CANDIDATE id={mat_id}]"
    guide = "(仅自然切题时以探讨口吻顺带提及，不切题静默忽略；提及/否决记入consumed_inspiration_ids/dismissed_inspiration_ids)"
    cap = max(32, min(int(max_block_tokens), 90))
    clean_body = " ".join(content.split())

    def _assemble(body: str) -> str:
        return f"{header}\n{body}\n{guide}"

    block = _assemble(clean_body)
    if estimate_prompt_tokens(block) <= cap:
        return block

    # Binary search longest clean prefix of content fitting strictly within `cap` tokens
    lo, hi = 8, len(clean_body)
    best = _assemble(_truncate_chars(clean_body, 8))
    while lo <= hi:
        mid = (lo + hi) // 2
        cand_block = _assemble(_truncate_chars(clean_body, mid))
        if estimate_prompt_tokens(cand_block) <= cap:
            best = cand_block
            lo = mid + 1
        else:
            hi = mid - 1
    if estimate_prompt_tokens(best) <= cap:
        return best

    # Ultra-short fallback if `mat_id` itself is unusually long
    short_guide = "(仅自然切题时探讨提及，否则静默忽略)"
    lo, hi = 6, len(clean_body)
    best_short = f"{header}\n{_truncate_chars(clean_body, 6)}\n{short_guide}"
    while lo <= hi:
        mid = (lo + hi) // 2
        cand_block = f"{header}\n{_truncate_chars(clean_body, mid)}\n{short_guide}"
        if estimate_prompt_tokens(cand_block) <= cap:
            best_short = cand_block
            lo = mid + 1
        else:
            hi = mid - 1
    return best_short


def build_body_piggyback_instruction(
    compile_profile: str | None = None,
    open_frontier: Sequence[str | Mapping[str, Any]] = (),
    awakened_candidates: Sequence[str | Mapping[str, Any]] = (),
    *,
    canonical_facets: Sequence[str] = (),
    inspiration_candidate: Mapping[str, Any] | Any | None = None,
    max_tokens: int | None = None,
    max_frontier_items: int = 3,
    max_candidate_items: int = 5,
    max_item_chars: int = 48,
) -> str:
    """
    Build a compact Body system/context trailer for inline semantic proposals.

    - Without ``inspiration_candidate``: strictly ``< 350`` tokens (default ``max_tokens=340``).
    - With ``inspiration_candidate``: ``open_frontier`` + ``awakened_candidates`` get budget
      priority first, followed by a single ``[INSPIRATION_CANDIDATE id=insp_xxx]`` block
      (``<= 90`` tokens), keeping total strictly ``<= 420`` tokens.

    Everything above `PIGGYBACK_STATIC_PREFIX_END` depends solely on normalized `compile_profile`
    (`work` vs `companion`) so Host prompt-prefix caching stays 100% byte-identical across turns.
    """
    insp_block = (
        _format_inspiration_piggyback_block(inspiration_candidate, max_block_tokens=90)
        if inspiration_candidate is not None
        else ""
    )
    has_insp = bool(insp_block)
    if has_insp:
        total_cap = max(240, min(int(max_tokens) if max_tokens is not None else 420, 420))
        insp_toks = estimate_prompt_tokens(insp_block) + 1
        effective_cap = max(180, min(330, total_cap - insp_toks))
    else:
        total_cap = max(180, min(int(max_tokens) if max_tokens is not None else 340, 349))
        effective_cap = total_cap

    static_prefix = build_body_piggyback_static_prefix(compile_profile)
    static_toks = estimate_prompt_tokens(static_prefix)

    dyn_sections: list[str] = []
    used_toks = static_toks
    remaining_total = max(0, effective_cap - static_toks)

    frontier_lines = [
        _format_candidate_line(item, max_chars=max_item_chars)
        for item in list(open_frontier)[:max_frontier_items]
    ]
    frontier_lines = [ln for ln in frontier_lines if ln]

    awakened_lines = [
        _format_candidate_line(item, max_chars=max_item_chars)
        for item in list(awakened_candidates)[:max_candidate_items]
    ]
    awakened_lines = [ln for ln in awakened_lines if ln]

    clean_facets = [str(fc).strip() for fc in canonical_facets if str(fc).strip()][:6]

    def _try_add_section(header: str, lines: list[str], section_cap: int) -> None:
        nonlocal used_toks
        if not lines or section_cap <= 0:
            return
        max_allowed_end = min(effective_cap, used_toks + section_cap)
        header_toks = estimate_prompt_tokens(header) + 1
        if used_toks + header_toks >= max_allowed_end:
            return
        kept: list[str] = []
        sec_toks = header_toks
        for ln in lines:
            if not ln:
                continue
            lt = estimate_prompt_tokens(ln) + 1
            if used_toks + sec_toks + lt <= max_allowed_end:
                kept.append(ln)
                sec_toks += lt
            else:
                tight = _truncate_chars(ln, max(20, max_item_chars // 2))
                tt = estimate_prompt_tokens(tight) + 1
                if used_toks + sec_toks + tt <= max_allowed_end:
                    kept.append(tight)
                    sec_toks += tt
                else:
                    break
        if kept:
            dyn_sections.append(header + "\n" + "\n".join(kept))
            used_toks += sec_toks

    facet_reserve = 22 if clean_facets else 0
    cand_reserve = int((remaining_total - facet_reserve) * 0.55) if awakened_lines else 0
    frontier_budget = max(0, remaining_total - facet_reserve - cand_reserve)
    _try_add_section("OPEN_FRONTIER:", frontier_lines, frontier_budget)

    awakened_budget = max(0, effective_cap - used_toks - facet_reserve)
    _try_add_section("AWAKENED:", awakened_lines, awakened_budget)

    if clean_facets:
        facet_line = "FACETS: " + ", ".join(clean_facets)
        ft = estimate_prompt_tokens(facet_line) + 1
        if used_toks + ft <= effective_cap:
            dyn_sections.append(facet_line)
            used_toks += ft

    if has_insp:
        # Ensure combined prompt strictly respects `<= total_cap` (<= 420 tok)
        base_text = static_prefix + ("\n" + "\n".join(dyn_sections) if dyn_sections else "")
        avail_for_insp = min(90, max(0, total_cap - estimate_prompt_tokens(base_text) - 1))
        if avail_for_insp >= 32:
            fitted_insp = _format_inspiration_piggyback_block(
                inspiration_candidate, max_block_tokens=avail_for_insp
            )
            if fitted_insp and estimate_prompt_tokens(base_text + "\n" + fitted_insp) <= total_cap:
                dyn_sections.append(fitted_insp)

    if not dyn_sections:
        return static_prefix
    return static_prefix + "\n" + "\n".join(dyn_sections)


def split_body_piggyback_instruction(instruction: str) -> tuple[str, str]:
    """Split a piggyback instruction into `(frozen_static_prefix, dynamic_turn_context)`."""
    if PIGGYBACK_STATIC_PREFIX_END in instruction:
        head, tail = instruction.split(PIGGYBACK_STATIC_PREFIX_END, 1)
        return head + PIGGYBACK_STATIC_PREFIX_END, tail.lstrip("\n")
    return instruction, ""


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate JSON key: {k!r}")
        out[k] = v
    return out


def _reject_non_json_constant(token: str) -> Any:
    raise ValueError(f"non-JSON constant: {token!r}")


def _strict_json_loads(raw: str) -> Any:
    return json.loads(
        raw,
        object_pairs_hook=_reject_duplicate_keys,
        parse_constant=_reject_non_json_constant,
    )


def _normalize_str_tuple(raw: Any, *, field_name: str, upper: bool = False) -> tuple[str, ...]:
    if raw is None:
        return ()
    if isinstance(raw, str):
        val = raw.strip()
        if not val:
            return ()
        return (val.upper() if upper else val,)
    if not isinstance(raw, (list, tuple)):
        raise ValueError(f"{field_name} must be a list of strings")
    out: list[str] = []
    for elem in raw:
        if not isinstance(elem, str):
            raise ValueError(f"{field_name} entries must be strings")
        val = elem.strip()
        if not val:
            continue
        norm = val.upper() if upper else val
        if norm not in out:
            out.append(norm)
    return tuple(out)


def _normalize_int_tuple(raw: Any, *, field_name: str) -> tuple[int, ...]:
    if raw is None:
        return ()
    if isinstance(raw, int) and not isinstance(raw, bool):
        return (raw,)
    if not isinstance(raw, (list, tuple)):
        raise ValueError(f"{field_name} must be a list of integers")
    out: list[int] = []
    for elem in raw:
        if isinstance(elem, bool) or not isinstance(elem, int):
            raise ValueError(f"{field_name} entries must be integers")
        if elem not in out:
            out.append(elem)
    return tuple(out)


@dataclass(frozen=True)
class BodyProposalItem:
    """Single structured semantic action emitted inline by the Host Body LLM."""

    action: str  # "new" | "extend" | "updates" | "retracts" | "settles" | "contradicts" | "forgets" | "noop" | "skip"
    id: str | None = None
    target_id: str | None = None
    spans: tuple[str, ...] = ()
    anchors: tuple[str, ...] = ()
    message_indices: tuple[int, ...] = ()
    quotes: tuple[str, ...] = ()
    text: str = ""
    standing: bool = False
    facets: tuple[str, ...] = ()
    after: tuple[str, ...] = ()
    updates: tuple[str, ...] = ()
    contradicts: tuple[str, ...] = ()
    forgets: tuple[str, ...] = ()
    occurred_at_hint: str | None = None
    happened: str = "unknown"
    settles: tuple[str, ...] = ()
    retracts: tuple[str, ...] = ()
    reason: str = ""

    def __post_init__(self) -> None:
        norm_act = _ACTION_ALIASES.get((self.action or "").strip().lower())
        if norm_act is None:
            raise ValueError(
                f"Unsupported proposal action {self.action!r}; valid: {VALID_PROPOSAL_ACTIONS}"
            )
        object.__setattr__(self, "action", norm_act)
        if self.id is not None:
            cleaned_id = str(self.id).strip().upper() or None
            object.__setattr__(self, "id", cleaned_id)
        if self.target_id is not None:
            cleaned_tid = str(self.target_id).strip().upper() or None
            object.__setattr__(self, "target_id", cleaned_tid)
        if self.occurred_at_hint is not None:
            cleaned_occ = str(self.occurred_at_hint).strip() or None
            object.__setattr__(self, "occurred_at_hint", cleaned_occ)
        hap = str(self.happened or "unknown").strip().lower()
        if hap not in VALID_HAPPENED_STATES:
            raise ValueError(
                f"Unsupported proposal happened {self.happened!r}; valid: {VALID_HAPPENED_STATES}"
            )
        object.__setattr__(self, "happened", hap)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BodyProposalItem:
        if not isinstance(data, Mapping):
            raise ValueError("proposal item must be a JSON object")
        raw_action = data.get("action")
        if raw_action is None:
            # Infer action when caller omits `action` on a block dict carrying `op` or edge fields.
            raw_op = str(data.get("op") or "").strip().lower()
            if raw_op == "extend":
                raw_action = "extend"
            elif data.get("forgets"):
                raw_action = "forgets"
            elif data.get("contradicts"):
                raw_action = "contradicts"
            elif data.get("retracts"):
                raw_action = "retracts"
            elif data.get("settles"):
                raw_action = "settles"
            elif data.get("updates"):
                raw_action = "updates"
            else:
                raw_action = "new"
        if not isinstance(raw_action, str) or not raw_action.strip():
            raise ValueError("proposal item 'action' must be a nonempty string")

        raw_id = data.get("id")
        if raw_id is not None and not isinstance(raw_id, str):
            raise ValueError("proposal item 'id' must be a string")
        raw_target = data.get("target_id")
        if raw_target is not None and not isinstance(raw_target, str):
            raise ValueError("proposal item 'target_id' must be a string")

        raw_text = data.get("text", "")
        if raw_text is None:
            raw_text = ""
        if not isinstance(raw_text, str):
            raise ValueError("proposal item 'text' must be a string")

        raw_standing = data.get("standing", False)
        if not isinstance(raw_standing, bool):
            raise ValueError("proposal item 'standing' must be a boolean")

        raw_occ = data.get("occurred_at_hint")
        if raw_occ is not None and not isinstance(raw_occ, str):
            raise ValueError("proposal item 'occurred_at_hint' must be a string or null")

        raw_hap = data.get("happened")
        if raw_hap is not None and not isinstance(raw_hap, str):
            raise ValueError("proposal item 'happened' must be a string or null")

        raw_reason = data.get("reason", "")
        if raw_reason is None:
            raw_reason = ""
        if not isinstance(raw_reason, str):
            raise ValueError("proposal item 'reason' must be a string")

        return cls(
            action=raw_action,
            id=raw_id,
            target_id=raw_target,
            spans=_normalize_str_tuple(data.get("spans"), field_name="spans", upper=True),
            anchors=_normalize_str_tuple(data.get("anchors"), field_name="anchors", upper=False),
            message_indices=_normalize_int_tuple(
                data.get("message_indices"), field_name="message_indices"
            ),
            quotes=_normalize_str_tuple(data.get("quotes"), field_name="quotes", upper=False),
            text=raw_text.strip(),
            standing=raw_standing,
            facets=_normalize_str_tuple(data.get("facets"), field_name="facets", upper=False),
            after=_normalize_str_tuple(data.get("after"), field_name="after", upper=True),
            updates=_normalize_str_tuple(data.get("updates"), field_name="updates", upper=True),
            contradicts=_normalize_str_tuple(
                data.get("contradicts"), field_name="contradicts", upper=True
            ),
            forgets=_normalize_str_tuple(data.get("forgets"), field_name="forgets", upper=True),
            occurred_at_hint=raw_occ,
            happened=raw_hap if raw_hap is not None else "unknown",
            settles=_normalize_str_tuple(data.get("settles"), field_name="settles", upper=True),
            retracts=_normalize_str_tuple(data.get("retracts"), field_name="retracts", upper=True),
            reason=raw_reason.strip(),
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"action": self.action}
        if self.id is not None:
            out["id"] = self.id
        if self.target_id is not None:
            out["target_id"] = self.target_id
        if self.spans:
            out["spans"] = list(self.spans)
        if self.anchors:
            out["anchors"] = list(self.anchors)
        if self.message_indices:
            out["message_indices"] = list(self.message_indices)
        if self.quotes:
            out["quotes"] = list(self.quotes)
        if self.text:
            out["text"] = self.text
        if self.standing:
            out["standing"] = True
        if self.facets:
            out["facets"] = list(self.facets)
        if self.after:
            out["after"] = list(self.after)
        if self.updates:
            out["updates"] = list(self.updates)
        if self.contradicts:
            out["contradicts"] = list(self.contradicts)
        if self.forgets:
            out["forgets"] = list(self.forgets)
        if self.occurred_at_hint is not None:
            out["occurred_at_hint"] = self.occurred_at_hint
        if self.happened != "unknown":
            out["happened"] = self.happened
        if self.settles:
            out["settles"] = list(self.settles)
        if self.retracts:
            out["retracts"] = list(self.retracts)
        if self.reason:
            out["reason"] = self.reason
        return out


@dataclass(frozen=True)
class BodySemanticProposal:
    """Host-supplied inline semantic proposal envelope for one micro-window or turn."""

    items: tuple[BodyProposalItem, ...] = ()
    schema_version: str = PROPOSAL_SCHEMA_VERSION
    noop_spans: tuple[str, ...] = ()
    skip_spans: tuple[str, ...] = ()
    window_action: str | None = None
    consumed_inspiration_ids: tuple[str, ...] = ()
    dismissed_inspiration_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.window_action is not None:
            norm = _ACTION_ALIASES.get(self.window_action.strip().lower())
            if norm not in ("noop", "skip"):
                raise ValueError(
                    f"Unsupported window_action {self.window_action!r}; expected 'noop' or 'skip'"
                )
            object.__setattr__(self, "window_action", norm)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BodySemanticProposal:
        if not isinstance(data, Mapping):
            raise ValueError("inline_proposal must be a JSON object")

        raw_ver = data.get("schema_version")
        if raw_ver is None and data.get("v") is not None:
            raw_ver = PROPOSAL_SCHEMA_VERSION if int(data["v"]) == 1 else str(data["v"])
        schema_version = str(raw_ver or PROPOSAL_SCHEMA_VERSION).strip() or PROPOSAL_SCHEMA_VERSION

        noop_spans = _normalize_str_tuple(
            data.get("noop_spans"), field_name="noop_spans", upper=True
        )
        skip_spans = _normalize_str_tuple(
            data.get("skip_spans"), field_name="skip_spans", upper=True
        )
        consumed_insp_ids = _normalize_str_tuple(
            data.get("consumed_inspiration_ids"),
            field_name="consumed_inspiration_ids",
            upper=False,
        )
        dismissed_insp_ids = _normalize_str_tuple(
            data.get("dismissed_inspiration_ids"),
            field_name="dismissed_inspiration_ids",
            upper=False,
        )

        raw_win_action = data.get("window_action")
        if raw_win_action is not None and not isinstance(raw_win_action, str):
            raise ValueError("window_action must be a string")

        raw_items = data.get("items")
        if raw_items is None and "blocks" in data:
            raw_items = data.get("blocks")

        items: list[BodyProposalItem] = []
        if raw_items is None:
            # Allow concise single-item shorthand: {"action": "noop"} or {"action": "new", ...}
            if "action" in data:
                top_act = str(data.get("action") or "").strip().lower()
                if top_act in ("noop", "skip") and not any(
                    data.get(k) for k in ("spans", "anchors", "message_indices", "quotes")
                ):
                    raw_win_action = top_act
                else:
                    items.append(BodyProposalItem.from_dict(data))
            elif (
                raw_win_action is None
                and not noop_spans
                and not skip_spans
                and not consumed_insp_ids
                and not dismissed_insp_ids
            ):
                raise ValueError("inline_proposal must contain 'items' (or shorthand 'action')")
        else:
            if not isinstance(raw_items, list):
                raise ValueError("inline_proposal.items must be a list")
            for idx, entry in enumerate(raw_items):
                if not isinstance(entry, Mapping):
                    raise ValueError(f"inline_proposal.items[{idx}] must be an object")
                items.append(BodyProposalItem.from_dict(entry))

        return cls(
            items=tuple(items),
            schema_version=schema_version,
            noop_spans=noop_spans,
            skip_spans=skip_spans,
            window_action=raw_win_action,
            consumed_inspiration_ids=consumed_insp_ids,
            dismissed_inspiration_ids=dismissed_insp_ids,
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "schema_version": self.schema_version,
            "v": 1,
            "items": [it.to_dict() for it in self.items],
        }
        if self.noop_spans:
            out["noop_spans"] = list(self.noop_spans)
        if self.skip_spans:
            out["skip_spans"] = list(self.skip_spans)
        if self.window_action is not None:
            out["window_action"] = self.window_action
        if self.consumed_inspiration_ids:
            out["consumed_inspiration_ids"] = list(self.consumed_inspiration_ids)
        if self.dismissed_inspiration_ids:
            out["dismissed_inspiration_ids"] = list(self.dismissed_inspiration_ids)
        return out


@dataclass(frozen=True)
class ExtractedBodyProposal:
    """Result of stripping hidden `<mr_mem_proposal>` tags from a raw Body LLM reply."""

    clean_reply: str
    proposal: BodySemanticProposal | None
    present: bool
    parse_error: str | None = None
    raw_tag_payload: str | None = None

    @property
    def prose(self) -> str:
        """Alias for `clean_reply` aligning with Mind-Runtime's `ExtractedBodyResponse.prose`."""
        return self.clean_reply

    @property
    def proposal_dict(self) -> dict[str, Any] | None:
        return self.proposal.to_dict() if self.proposal is not None else None


def parse_body_proposal(
    raw: BodySemanticProposal | Mapping[str, Any] | str,
) -> BodySemanticProposal:
    """Parse a `BodySemanticProposal` from a dataclass, JSON mapping, raw JSON string, or tagged string."""
    if isinstance(raw, BodySemanticProposal):
        return raw
    if isinstance(raw, Mapping):
        return BodySemanticProposal.from_dict(raw)
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            raise ValueError("empty inline_proposal string")
        m_tag = list(_PROPOSAL_TAG_RE.finditer(text))
        if m_tag:
            text = m_tag[-1].group(1).strip()
        m_fence = _JSON_FENCE_RE.match(text)
        if m_fence:
            text = m_fence.group(1).strip()
        parsed = _strict_json_loads(text)
        if not isinstance(parsed, Mapping):
            raise ValueError("inline_proposal JSON root must be an object")
        return BodySemanticProposal.from_dict(parsed)
    raise ValueError(f"unsupported inline_proposal type: {type(raw).__name__}")


def extract_and_strip_body_proposal(raw_reply: str) -> ExtractedBodyProposal:
    """
    Extract structured `BodySemanticProposal` from `<mr_mem_proposal>...</mr_mem_proposal>`
    and guarantee 100% removal of all internal proposal tags from `clean_reply`.
    """
    text = raw_reply if isinstance(raw_reply, str) else str(raw_reply or "")
    matches = list(_PROPOSAL_TAG_RE.finditer(text))

    if matches:
        last_payload = matches[-1].group(1).strip()
        # Strip ALL closed blocks, plus any stray/unclosed trailing tags, so zero tags ever leak.
        cleaned = _PROPOSAL_TAG_RE.sub("", text)
        cleaned = _UNCLOSED_OPEN_TAG_RE.sub("", cleaned)
        cleaned = _STRAY_CLOSE_TAG_RE.sub("", cleaned)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
        try:
            proposal = parse_body_proposal(last_payload)
            return ExtractedBodyProposal(
                clean_reply=cleaned,
                proposal=proposal,
                present=True,
                parse_error=None,
                raw_tag_payload=last_payload,
            )
        except (ValueError, RecursionError) as exc:
            return ExtractedBodyProposal(
                clean_reply=cleaned,
                proposal=None,
                present=True,
                parse_error=str(exc),
                raw_tag_payload=last_payload,
            )

    if _UNCLOSED_OPEN_TAG_RE.search(text):
        cleaned = _UNCLOSED_OPEN_TAG_RE.sub("", text)
        cleaned = _STRAY_CLOSE_TAG_RE.sub("", cleaned).rstrip()
        return ExtractedBodyProposal(
            clean_reply=cleaned,
            proposal=None,
            present=True,
            parse_error="unclosed_proposal_tag",
            raw_tag_payload=None,
        )

    if _STRAY_CLOSE_TAG_RE.search(text):
        cleaned = _STRAY_CLOSE_TAG_RE.sub("", text).rstrip()
        return ExtractedBodyProposal(
            clean_reply=cleaned,
            proposal=None,
            present=True,
            parse_error="stray_close_proposal_tag",
            raw_tag_payload=None,
        )

    return ExtractedBodyProposal(
        clean_reply=text,
        proposal=None,
        present=False,
        parse_error=None,
        raw_tag_payload=None,
    )


@dataclass(frozen=True)
class AdmissionResult:
    """Outcome of the 3-tier deterministic admission guard (`admit_or_fallback`)."""

    admitted: bool
    admission_path: str  # "body_inline_zero_llm" | "body_inline_repaired_zero_llm" | "compiler_fallback"
    llm_calls: int
    compiled_sbs: list[CompiledSB] = field(default_factory=list)
    noop_span_ids: tuple[str, ...] = ()
    raw_wire_output: str = ""
    fallback_reason: str | None = None
    violations: tuple[str, ...] = ()
    repaired_block_ids: tuple[str, ...] = ()


def _normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip().lower()


def _span_sort_key(span_id: str) -> tuple[int, int]:
    m = _SPAN_ID_RE.match(span_id)
    if not m:
        return (10**9, 10**9)
    return int(m.group(1)), int(m.group(2))


def _is_repairable_numeric_lint_error(err: str) -> bool:
    return bool(_REPAIRABLE_LINT_RE.match((err or "").strip()))


def _render_canonical_wire(
    compiled_sbs: Sequence[CompiledSB],
    noop_sids: Sequence[str],
    skip_sids: Sequence[str],
) -> str:
    del noop_sids, skip_sids
    json_items = [
        {
            "id": cb.id,
            "spans": list(cb.spans),
            "text": cb.text,
            "standing": cb.standing,
            "facets": list(cb.facets),
            "after": list(cb.after),
            "updates": list(cb.updates),
            "forgets": list(cb.forgets),
            "contradicts": list(cb.contradicts),
            "occurred_at_hint": cb.occurred_at_hint,
            "happened": cb.happened,
            "settles": list(cb.settles),
            "retracts": list(cb.retracts),
        }
        for cb in compiled_sbs
    ]
    return json.dumps({"blocks": json_items, "carry_from": None}, ensure_ascii=False)


def _resolve_proposal_wire(
    proposal: BodySemanticProposal,
    window_spans: Sequence[Span],
    *,
    pending_frontier_spans: Sequence[Span] = (),
) -> tuple[str, list[dict[str, Any]], set[str], set[str], list[str], str | None]:
    """
    Deterministically resolve a `BodySemanticProposal` onto `window_spans` (`M<k>.<p>`),
    returning `(raw_wire, block_specs, explicit_noop_sids, explicit_skip_sids, errors, primary_reason)`.
    """
    errors: list[str] = []
    primary_reason: str | None = None

    def _fail(reason_code: str, detail: str) -> None:
        nonlocal primary_reason
        if primary_reason is None:
            primary_reason = reason_code
        errors.append(detail)

    all_known_spans: dict[str, Span] = {sp.span_id: sp for sp in pending_frontier_spans}
    for sp in window_spans:
        all_known_spans[sp.span_id] = sp

    spans_by_msg_id: dict[str, list[str]] = {}
    ordered_msg_idxs: list[int] = []
    user_msg_idxs: list[int] = []
    asst_msg_idxs: list[int] = []
    spans_by_msg_idx: dict[int, list[str]] = {}
    for sp in window_spans:
        spans_by_msg_id.setdefault(sp.msg_id.upper(), []).append(sp.span_id)
        spans_by_msg_idx.setdefault(sp.msg_idx, []).append(sp.span_id)
        if sp.msg_idx not in ordered_msg_idxs:
            ordered_msg_idxs.append(sp.msg_idx)
        if sp.role == "user" and sp.msg_idx not in user_msg_idxs:
            user_msg_idxs.append(sp.msg_idx)
        if sp.role == "assistant" and sp.msg_idx not in asst_msg_idxs:
            asst_msg_idxs.append(sp.msg_idx)

    all_window_sids = [sp.span_id for sp in window_spans]
    all_user_sids = [sp.span_id for sp in window_spans if sp.role == "user"]
    all_authored_user_sids = [
        sp.span_id
        for sp in window_spans
        if sp.role == "user"
        and getattr(sp, "source_kind", "user_authored") not in ("pasted_external", "tool_log")
    ]
    all_asst_sids = [sp.span_id for sp in window_spans if sp.role == "assistant"]

    analysis_lines: list[str] = []
    block_specs: list[dict[str, Any]] = []
    explicit_noop_sids: set[str] = set()
    explicit_skip_sids: set[str] = set()
    bound_sids_all: set[str] = set()
    used_block_ids: set[str] = set()
    next_b_num = 1

    # Window-level shorthand (`window_action="noop"|"skip"`)
    if proposal.window_action == "noop":
        if all_window_sids:
            explicit_noop_sids.update(all_window_sids)
            analysis_lines.append(f"{', '.join(all_window_sids)} -> NOOP | window_action=noop")
    elif proposal.window_action == "skip":
        if all_window_sids:
            explicit_skip_sids.update(all_window_sids)
            analysis_lines.append(f"{', '.join(all_window_sids)} -> SKIP | window_action=skip")

    for sid in proposal.noop_spans:
        if sid not in all_known_spans:
            _fail("unknown_span_id", f"noop_spans references unknown span_id '{sid}'")
        else:
            explicit_noop_sids.add(sid)
            analysis_lines.append(f"{sid} -> NOOP | top-level noop_spans")

    for sid in proposal.skip_spans:
        if sid not in all_known_spans:
            _fail("unknown_span_id", f"skip_spans references unknown span_id '{sid}'")
        else:
            explicit_skip_sids.add(sid)
            analysis_lines.append(f"{sid} -> SKIP | top-level skip_spans")

    durable_items = [it for it in proposal.items if it.action not in ("noop", "skip")]

    def _resolve_item_spans(item: BodyProposalItem, item_idx: int) -> list[str]:
        resolved: list[str] = []

        def _add_sid(s: str) -> None:
            if s not in resolved:
                resolved.append(s)

        if item.spans:
            exp_sids, exp_errs = expand_span_pointers(list(item.spans), all_known_spans)
            if exp_errs:
                for ee in exp_errs:
                    _fail("unknown_span_id", f"items[{item_idx}].spans {ee}")
            else:
                for s in exp_sids:
                    _add_sid(s)

        for midx_rel in item.message_indices:
            if 0 <= midx_rel < len(ordered_msg_idxs):
                for s in spans_by_msg_idx[ordered_msg_idxs[midx_rel]]:
                    _add_sid(s)
            else:
                _fail(
                    "invalid_message_index",
                    f"items[{item_idx}].message_indices out of bounds: {midx_rel} (messages={len(ordered_msg_idxs)})",
                )

        for anchor in item.anchors:
            anc = anchor.strip()
            anc_low = anc.lower()
            if anc_low == "user":
                for s in all_user_sids:
                    _add_sid(s)
            elif anc_low == "assistant":
                for s in all_asst_sids:
                    _add_sid(s)
            elif anc_low in ("turn", "all", "window"):
                for s in all_window_sids:
                    _add_sid(s)
            elif _SPAN_ID_RE.match(anc) or _MSG_ID_RE.match(anc) or re.match(r"^M\d+", anc, re.IGNORECASE):
                exp_a, err_a = expand_span_pointers([anc], all_known_spans)
                if err_a:
                    code_a = "unknown_msg_anchor" if _MSG_ID_RE.match(anc) else "unknown_span_id"
                    _fail(code_a, f"items[{item_idx}].anchors references unknown '{anc.upper()}'")
                else:
                    for s in exp_a:
                        _add_sid(s)
            else:
                m_rel = _REL_MSG_ANCHOR_RE.match(anc_low)
                if m_rel:
                    kind_r, idx_r = m_rel.group(1), int(m_rel.group(2))
                    pool = (
                        ordered_msg_idxs
                        if kind_r == "msg"
                        else (user_msg_idxs if kind_r == "user" else asst_msg_idxs)
                    )
                    if 0 <= idx_r < len(pool):
                        for s in spans_by_msg_idx[pool[idx_r]]:
                            _add_sid(s)
                    else:
                        _fail(
                            "invalid_message_index",
                            f"items[{item_idx}].anchors '{anc}' out of bounds (available={len(pool)})",
                        )
                else:
                    _fail("unknown_anchor", f"items[{item_idx}].anchors contains unsupported anchor '{anc}'")

        for quote in item.quotes:
            q_clean = quote.strip()
            if len("".join(q_clean.split())) < 2:
                _fail("ungrounded_quote", f"items[{item_idx}].quotes entry too short: {quote!r}")
                continue
            q_low = q_clean.lower()
            q_norm = _normalize_ws(q_clean)
            q_compact = "".join(q_low.split())
            matched = [sp.span_id for sp in window_spans if q_clean in sp.full_text]
            if not matched:
                matched = [sp.span_id for sp in window_spans if q_low in sp.full_text.lower()]
            if not matched:
                matched = [sp.span_id for sp in window_spans if q_norm in _normalize_ws(sp.full_text)]
            if not matched:
                matched = [
                    sp.span_id
                    for sp in window_spans
                    if q_compact in "".join(sp.full_text.lower().split())
                ]
            if not matched:
                _fail(
                    "ungrounded_quote",
                    f"items[{item_idx}].quotes {quote!r} did not match any span in current window",
                )
            else:
                for s in matched:
                    _add_sid(s)

        # Safe default anchor resolution when all explicit anchor fields were omitted on a single-turn proposal
        has_explicit_anchor = bool(item.spans or item.anchors or item.message_indices or item.quotes)
        if not has_explicit_anchor:
            if item.action == "noop" and len(proposal.items) == 1:
                resolved.extend(all_window_sids)
            elif item.action == "skip" and len(proposal.items) == 1:
                resolved.extend(all_asst_sids or all_window_sids)
            elif len(durable_items) == 1 and len(user_msg_idxs) <= 1:
                if item.action == "forgets":
                    # Seal both user retraction and assistant acknowledgement in single-turn forgets.
                    resolved.extend(all_window_sids)
                else:
                    resolved.extend(all_authored_user_sids or all_user_sids or all_window_sids)
                    for asid in all_asst_sids:
                        asp = all_known_spans.get(asid)
                        if (
                            asp is not None
                            and asid not in explicit_noop_sids
                            and asid not in explicit_skip_sids
                            and not asp.full_text.lstrip().startswith(("<｜", "<|tool", "```tool"))
                        ):
                            _add_sid(asid)
            else:
                _fail(
                    "missing_span_anchors",
                    f"items[{item_idx}] ({item.action}) omitted spans/anchors/message_indices/quotes in a multi-item or multi-turn window",
                )
        elif (
            item.action not in ("noop", "skip")
            and len(durable_items) == 1
            and len(user_msg_idxs) == 1
            and len(asst_msg_idxs) == 1
            and not item.spans
            and not item.quotes
            and tuple(a.lower() for a in item.anchors) in (("user",), ())
        ):
            # Deterministic single-exchange turn pairing: bind paired assistant reply alongside user turn
            for asid in all_asst_sids:
                asp = all_known_spans.get(asid)
                if (
                    asp is not None
                    and asid not in explicit_noop_sids
                    and asid not in explicit_skip_sids
                    and not asp.full_text.lstrip().startswith(("<｜", "<|tool", "```tool"))
                ):
                    _add_sid(asid)
        return sorted(set(resolved), key=_span_sort_key)

    for idx, item in enumerate(proposal.items):
        sids = _resolve_item_spans(item, idx)
        if not sids:
            if not errors:
                _fail("empty_span_binding", f"items[{idx}] ({item.action}) resolved to zero spans")
            continue

        if item.action == "noop":
            explicit_noop_sids.update(sids)
            note = item.reason or "body inline noop"
            analysis_lines.append(f"{', '.join(sids)} -> NOOP | {note}")
            continue

        if item.action == "skip":
            explicit_skip_sids.update(sids)
            note = item.reason or "body inline skip"
            analysis_lines.append(f"{', '.join(sids)} -> SKIP | {note}")
            continue

        # Durable action: new | extend (-> append-only new + after) | updates | retracts | settles | contradicts | forgets
        after_list = list(item.after)
        updates_list = list(item.updates)
        contradicts_list = list(item.contradicts)
        forgets_list = list(item.forgets)
        settles_list = list(item.settles)
        retracts_list = list(item.retracts)
        extend_target_id: str | None = None

        if item.action == "extend":
            target_tid = (item.target_id or item.id or "").strip().upper()
            extend_target_id = target_tid
            if not _GLOBAL_SB_ID_RE.match(target_tid):
                _fail(
                    "invalid_extend_target",
                    f"items[{idx}] action='extend' requires target_id 'N<k>', got {target_tid!r}",
                )
                continue
            for ef_name, ef_vals in (
                ("after", after_list),
                ("updates", updates_list),
                ("contradicts", contradicts_list),
                ("settles", settles_list),
                ("retracts", retracts_list),
            ):
                if target_tid in ef_vals:
                    _fail(
                        "self_loop_edge_violation",
                        f"extend target '{target_tid}' cannot explicitly self-reference '{target_tid}' in {ef_name}",
                    )
            while f"B{next_b_num}" in used_block_ids:
                next_b_num += 1
            bid = f"B{next_b_num}"
            next_b_num += 1
            if (
                target_tid not in after_list
                and target_tid not in updates_list
                and target_tid not in contradicts_list
                and target_tid not in forgets_list
                and target_tid not in settles_list
                and target_tid not in retracts_list
            ):
                after_list.insert(0, target_tid)
        else:
            if item.id and _LOCAL_SB_ID_RE.match(item.id):
                bid = item.id
            elif item.id:
                _fail(
                    "invalid_block_id",
                    f"items[{idx}] action={item.action!r} has invalid local block id {item.id!r}; expected 'B<j>'",
                )
                continue
            else:
                while f"B{next_b_num}" in used_block_ids:
                    next_b_num += 1
                bid = f"B{next_b_num}"
                next_b_num += 1

            if item.action == "updates":
                if item.target_id and item.target_id not in updates_list:
                    updates_list.append(item.target_id)
                if not updates_list:
                    _fail(
                        "missing_updates_target",
                        f"items[{idx}] action='updates' requires nonempty target_id or updates list",
                    )
                    continue
            elif item.action == "retracts":
                if item.target_id and item.target_id not in retracts_list:
                    retracts_list.append(item.target_id)
                if not retracts_list:
                    _fail(
                        "missing_retracts_target",
                        f"items[{idx}] action='retracts' requires nonempty target_id or retracts list",
                    )
                    continue
            elif item.action == "settles":
                if item.target_id and item.target_id not in settles_list:
                    settles_list.append(item.target_id)
                if not settles_list:
                    _fail(
                        "missing_settles_target",
                        f"items[{idx}] action='settles' requires nonempty target_id or settles list",
                    )
                    continue
            elif item.action == "contradicts":
                if item.target_id and item.target_id not in contradicts_list:
                    contradicts_list.append(item.target_id)
                if not contradicts_list:
                    _fail(
                        "missing_contradicts_target",
                        f"items[{idx}] action='contradicts' requires nonempty target_id or contradicts list",
                    )
                    continue
            elif item.action == "forgets":
                if item.target_id and item.target_id not in forgets_list:
                    forgets_list.append(item.target_id)
                if not forgets_list:
                    _fail(
                        "missing_forgets_target",
                        f"items[{idx}] action='forgets' requires nonempty target_id or forgets list",
                    )
                    continue

        if bid in used_block_ids:
            _fail("duplicate_block_id", f"Duplicate block target id '{bid}' in inline_proposal")
            continue
        used_block_ids.add(bid)

        # Reject explicit self-loops on non-forgets edges.
        for ef_name, ef_vals in (
            ("after", after_list),
            ("updates", updates_list),
            ("contradicts", contradicts_list),
            ("settles", settles_list),
            ("retracts", retracts_list),
        ):
            if bid in ef_vals:
                _fail(
                    "self_loop_edge_violation",
                    f"{bid}.{ef_name} cannot self-reference '{bid}'",
                )

        bound_sids_all.update(sids)
        note = item.reason or f"body inline {item.action}"
        analysis_lines.append(f"{', '.join(sids)} -> {bid} | {note}")
        block_specs.append(
            {
                "id": bid,
                "extend_target_id": extend_target_id,
                "action": item.action,
                "spans": sids,
                "text": item.text,
                "standing": item.standing,
                "facets": list(item.facets),
                "after": after_list,
                "updates": updates_list,
                "forgets": forgets_list,
                "contradicts": contradicts_list,
                "occurred_at_hint": item.occurred_at_hint,
                "happened": item.happened,
                "settles": settles_list,
                "retracts": retracts_list,
            }
        )

    # Guard against span collisions between durable bindings and NOOP, or between forgets and active blocks.
    bound_noop_overlap = bound_sids_all & explicit_noop_sids
    if bound_noop_overlap:
        _fail(
            "span_bound_and_noop_collision",
            f"Spans cannot be simultaneously bound to an SB and marked NOOP: {sorted(bound_noop_overlap)}",
        )
    forgets_sids = {s for blk in block_specs if blk["forgets"] for s in blk["spans"]}
    active_sids = {s for blk in block_specs if not blk["forgets"] for s in blk["spans"]}
    forgets_overlap = forgets_sids & active_sids
    if forgets_overlap:
        _fail(
            "forgets_active_span_overlap",
            f"Spans in a `forgets` tombstone cannot also be bound to an active SB: {sorted(forgets_overlap)}",
        )

    json_payload = [
        {
            "id": blk["id"],
            "spans": blk["spans"],
            "text": blk["text"],
            "standing": blk["standing"],
            "facets": blk["facets"],
            "after": blk["after"],
            "updates": blk["updates"],
            "forgets": blk["forgets"],
            "contradicts": blk["contradicts"],
            "occurred_at_hint": blk["occurred_at_hint"],
            "happened": blk["happened"],
            "settles": blk["settles"],
            "retracts": blk["retracts"],
        }
        for blk in block_specs
    ]
    raw_wire = json.dumps({"blocks": json_payload, "carry_from": None}, ensure_ascii=False)
    return raw_wire, block_specs, explicit_noop_sids, explicit_skip_sids, errors, primary_reason


def _classify_contract_violation_reason(errors: Sequence[str]) -> str:
    joined = " | ".join(errors)
    if "cannot be marked NOOP" in joined:
        return "noop_forbidden_commit_violation"
    if "unknown prior step" in joined:
        return "unknown_prior_sb_reference"
    if "not in OPEN_FRONTIER" in joined:
        return "rolled_over_frontier_extend_violation"
    if "simultaneously `updates`" in joined and "`contradicts`" in joined:
        return "updates_contradicts_collision"
    if "bijection mismatch" in joined:
        return "contract_bijection_violation"
    if "Substantive user span coverage" in joined:
        return "insufficient_user_span_coverage"
    if "atomic ceiling" in joined:
        return "oversized_atomic_sb_violation"
    if "occurred_at_hint" in joined:
        return "invalid_occurred_at_hint"
    if "Pure-assistant SBs are forbidden" in joined:
        return "pure_assistant_sb_violation"
    return "contract_validation_failed"


def admit_or_fallback(
    proposal: BodySemanticProposal | Mapping[str, Any] | str | None,
    window_spans: Sequence[Span],
    *,
    prior_step_ids: set[str] | None = None,
    open_frontier_ids: set[str] | None = None,
    pending_frontier_spans: Sequence[Span] = (),
    existing_blocks_by_id: Mapping[str, Any] | None = None,
    domain: str = "chat",
    scene: str = "human_assistant",
    compile_profile: str | None = None,
    max_spans_per_sb: int = 16,
    fallback_compile_fn: Callable[[], tuple[list[CompiledSB], set[str] | list[str], str]] | None = None,
) -> AdmissionResult:
    """
    3-tier deterministic admission guard for Host Body inline proposals (ADR-0034):

    1. Fast-Path (`admission_path="body_inline_zero_llm"`, 0 LLM calls):
       Passes full `contract.py` static validation, `_NOOP_FORBIDDEN_COMMIT_RE` anti-omission guard,
       `allows_state_mutation` general-curiosity guard, and `updates`/`contradicts` disjointness.
    2. Auto-Repair (`admission_path="body_inline_repaired_zero_llm"`, 0 LLM calls):
       Structurally & edge-valid proposal whose ONLY violations are lossless-scrubbable forbidden
       numeric/line-number/date/SHA/currency literals in `SB.text`; scrubbed deterministically.
    3. Fail-Safe Compiler Fallback (`admission_path="compiler_fallback"`, 1 compiler call when wired):
       Missing proposal or violation of any core state/structural guardrail; falls back to
       `fallback_compile_fn` (when supplied) or returns `admitted=False` with telemetry `fallback_reason`.
    """

    def _fallback(reason: str, violations: Sequence[str] = ()) -> AdmissionResult:
        if fallback_compile_fn is not None:
            c_sbs, n_sids, raw_out = fallback_compile_fn()
            return AdmissionResult(
                admitted=True,
                admission_path=ADMISSION_PATH_FALLBACK,
                llm_calls=1,
                compiled_sbs=list(c_sbs),
                noop_span_ids=tuple(sorted(set(n_sids), key=_span_sort_key)),
                raw_wire_output=raw_out,
                fallback_reason=reason,
                violations=tuple(violations),
            )
        return AdmissionResult(
            admitted=False,
            admission_path=ADMISSION_PATH_FALLBACK,
            llm_calls=0,
            fallback_reason=reason,
            violations=tuple(violations),
        )

    if proposal is None:
        return _fallback("no_inline_proposal")

    try:
        parsed_proposal = parse_body_proposal(proposal)
    except (ValueError, RecursionError) as exc:
        return _fallback("invalid_proposal_schema", [str(exc)])

    profile = resolve_compile_profile(compile_profile, domain=domain, scene=scene)
    eff_domain = "rd" if (profile == "work" and domain == "chat") else domain
    prior_ids = set(prior_step_ids or ())
    frontier_ids = set(open_frontier_ids) if open_frontier_ids is not None else set(prior_ids)

    raw_wire, block_specs, explicit_noop_sids, explicit_skip_sids, resolve_errs, resolve_reason = (
        _resolve_proposal_wire(
            parsed_proposal,
            window_spans,
            pending_frontier_spans=pending_frontier_spans,
        )
    )
    if resolve_errs:
        return _fallback(resolve_reason or "proposal_resolution_failed", resolve_errs)

    span_map = {sp.span_id: sp for sp in (*pending_frontier_spans, *window_spans)}
    window_has_user = any(sp.role == "user" for sp in window_spans)
    bound_sids_all = {sid for blk in block_specs for sid in blk["spans"]}

    # Core State Guardrail 1: NO user_authored span with a mandatory commit verb may be left unbound, NOOP, or SKIP.
    omitted_commit_errs: list[str] = []
    for sp in window_spans:
        if sp.role != "user":
            continue
        if getattr(sp, "source_kind", "user_authored") != "user_authored":
            continue
        if sp.span_id in bound_sids_all:
            continue
        cm = _NOOP_FORBIDDEN_COMMIT_RE.search(sp.full_text)
        if cm and not _EXPLICIT_NO_CHANGE_RE.search(sp.full_text):
            omitted_commit_errs.append(
                f"User span {sp.span_id} contains mandatory state-change verb ({cm.group(0)!r}) "
                "and cannot be omitted, SKIPped, or marked NOOP."
            )
    if omitted_commit_errs:
        return _fallback("noop_forbidden_commit_violation", omitted_commit_errs)

    # Core State Guardrail 2: `allows_state_mutation` & external-source provenance shield on `updates` / `retracts` / `forgets`.
    state_mut_errs: list[str] = []
    for blk in block_specs:
        bid = str(blk["id"])
        has_mutation = bool(blk["updates"] or blk["forgets"] or blk["retracts"])
        if not has_mutation:
            continue
        sids = blk["spans"]
        authored_u_texts = [
            span_map[sid].full_text
            for sid in sids
            if sid in span_map
            and span_map[sid].role == "user"
            and getattr(span_map[sid], "source_kind", "user_authored")
            not in ("pasted_external", "tool_log")
        ]
        if window_has_user:
            if not authored_u_texts:
                state_mut_errs.append(
                    f"{bid} attempts state mutation (updates/retracts/forgets) without any user_authored span."
                )
            elif not allows_state_mutation(authored_u_texts):
                state_mut_errs.append(
                    f"{bid} attempts state mutation (updates/retracts/forgets) on a general curiosity question "
                    "rejected by `allows_state_mutation`."
                )

    if state_mut_errs:
        return _fallback("state_mutation_guard_violation", state_mut_errs)

    # Core State Guardrail 3: Cross-window `updates`/`retracts` vs `contradicts` collision on extended frontier blocks.
    if existing_blocks_by_id:
        ext_col_errs: list[str] = []
        for blk in block_specs:
            bid = str(blk.get("extend_target_id") or blk["id"])
            if not bid.startswith("N") or bid not in existing_blocks_by_id:
                continue
            existing = existing_blocks_by_id[bid]
            all_upd = (
                set(getattr(existing, "updates", ()))
                | set(getattr(existing, "retracts", ()))
                | set(blk["updates"])
                | set(blk["retracts"])
            )
            all_con = (
                set(getattr(existing, "contradicts", ()))
                | set(getattr(existing, "contradicted_by", ()))
                | set(blk["contradicts"])
            )
            overlap = all_upd & all_con
            if overlap:
                ext_col_errs.append(
                    f"{bid} extend causes updates/contradicts collision on {sorted(overlap)}."
                )
        if ext_col_errs:
            return _fallback("updates_contradicts_collision", ext_col_errs)

    min_u_cov = (
        0.0
        if (not block_specs and (explicit_noop_sids or explicit_skip_sids))
        else (0.90 if profile == "work" else 0.88)
    )

    # Tier 1: Strict zero-LLM Fast-Path
    try:
        compiled_sbs, _ = parse_and_lock_window(
            raw_wire,
            window_spans,
            prior_step_ids=prior_ids,
            open_frontier_ids=frontier_ids,
            pending_frontier_spans=pending_frontier_spans,
            domain=eff_domain,
            scene=scene,
            compile_profile=profile,
            min_user_coverage=min_u_cov,
            allow_final_retry_markdown_unwrap=False,
        )
        noop_sids = extract_noop_span_ids(raw_wire, window_spans) | explicit_noop_sids
        canonical_wire = _render_canonical_wire(
            compiled_sbs,
            sorted(noop_sids, key=_span_sort_key),
            sorted(explicit_skip_sids, key=_span_sort_key),
        )
        return AdmissionResult(
            admitted=True,
            admission_path=ADMISSION_PATH_FAST,
            llm_calls=0,
            compiled_sbs=compiled_sbs,
            noop_span_ids=tuple(sorted(noop_sids, key=_span_sort_key)),
            raw_wire_output=canonical_wire,
            fallback_reason=None,
            violations=(),
            repaired_block_ids=(),
        )
    except ContractViolation as strict_exc:
        strict_errors = list(strict_exc.errors)

    # Tier 2: Auto-Repair zero-LLM path — ONLY when ALL violations are repairable code-fence/whitespace lint errors.
    if strict_errors and all(_is_repairable_numeric_lint_error(e) for e in strict_errors):
        extend_target_by_bid = {
            str(blk["id"]).upper(): str(blk["extend_target_id"]).upper()
            for blk in block_specs
            if blk.get("extend_target_id")
        }
        repaired_ids = tuple(
            dict.fromkeys(
                extend_target_by_bid.get(
                    e.split(" ", 1)[0].strip().upper(),
                    e.split(" ", 1)[0].strip().upper(),
                )
                for e in strict_errors
                if e.strip()
            )
        )
        try:
            repaired_sbs, _ = parse_and_lock_window(
                raw_wire,
                window_spans,
                prior_step_ids=prior_ids,
                open_frontier_ids=frontier_ids,
                pending_frontier_spans=pending_frontier_spans,
                domain=eff_domain,
                scene=scene,
                compile_profile=profile,
                min_user_coverage=min_u_cov,
                allow_final_retry_markdown_unwrap=True,
            )
            noop_sids = extract_noop_span_ids(raw_wire, window_spans) | explicit_noop_sids
            canonical_wire = _render_canonical_wire(
                repaired_sbs,
                sorted(noop_sids, key=_span_sort_key),
                sorted(explicit_skip_sids, key=_span_sort_key),
            )
            return AdmissionResult(
                admitted=True,
                admission_path=ADMISSION_PATH_REPAIRED,
                llm_calls=0,
                compiled_sbs=repaired_sbs,
                noop_span_ids=tuple(sorted(noop_sids, key=_span_sort_key)),
                raw_wire_output=canonical_wire,
                fallback_reason=None,
                violations=tuple(strict_errors),
                repaired_block_ids=repaired_ids,
            )
        except ContractViolation as repair_exc:
            return _fallback("auto_repair_failed", repair_exc.errors)

    # Tier 3: Fail-Safe Compiler Fallback
    return _fallback(_classify_contract_violation_reason(strict_errors), strict_errors)


def proposal_from_compiled_wire(
    raw_wire: str,
    window_spans: Sequence[Span],
) -> BodySemanticProposal:
    """
    Convert a Forward Immutable SB JSON (or legacy `ANALYSIS + JSON`) wire string into a `BodySemanticProposal`.
    """
    span_map = {sp.span_id: sp for sp in window_spans}
    stripped = (raw_wire or "").strip()
    if "ANALYSIS:" not in stripped.upper():
        parsed = json.loads(stripped)
        raw_blocks = parsed["blocks"] if isinstance(parsed, dict) and "blocks" in parsed else parsed
        if not isinstance(raw_blocks, list):
            raise ValueError("Expected JSON object with 'blocks' list or JSON array")
        items_fwd: list[BodyProposalItem] = []
        for idx_b, obj in enumerate(raw_blocks, start=1):
            if not isinstance(obj, dict):
                continue
            bid = str(obj.get("id") or f"B{idx_b}").strip().upper()
            sids, errs = expand_span_pointers(obj.get("spans") or (), span_map)
            if errs:
                raise ValueError("; ".join(errs))
            updates = tuple(str(x).strip().upper() for x in (obj.get("updates") or ()) if str(x).strip())
            retracts = tuple(
                str(x).strip().upper() for x in (obj.get("retracts") or ()) if str(x).strip()
            )
            settles = tuple(
                str(x).strip().upper() for x in (obj.get("settles") or ()) if str(x).strip()
            )
            contradicts = tuple(
                str(x).strip().upper() for x in (obj.get("contradicts") or ()) if str(x).strip()
            )
            forgets = tuple(str(x).strip().upper() for x in (obj.get("forgets") or ()) if str(x).strip())
            after = tuple(str(x).strip().upper() for x in (obj.get("after") or ()) if str(x).strip())
            facets = tuple(str(x).strip() for x in (obj.get("facets") or ()) if str(x).strip())
            action = (
                "forgets"
                if forgets
                else (
                    "contradicts"
                    if contradicts
                    else (
                        "retracts"
                        if retracts
                        else ("settles" if settles else ("updates" if updates else "new"))
                    )
                )
            )
            items_fwd.append(
                BodyProposalItem(
                    action=action,
                    id=bid if bid.startswith("B") else None,
                    target_id=bid if bid.startswith("N") else None,
                    spans=tuple(sids),
                    text=str(obj.get("text") or "").strip(),
                    standing=bool(obj.get("standing") is True),
                    facets=facets,
                    after=after,
                    updates=updates,
                    contradicts=contradicts,
                    forgets=forgets,
                    occurred_at_hint=obj.get("occurred_at_hint"),
                    happened=str(obj.get("happened") or "unknown"),
                    settles=settles,
                    retracts=retracts,
                )
            )
        return BodySemanticProposal(items=tuple(items_fwd))

    json_pos = -1
    for marker in ("JSON:", "```json"):
        pos = raw_wire.find(marker)
        if pos != -1 and (json_pos == -1 or pos < json_pos):
            json_pos = pos
    if json_pos == -1:
        raise ValueError("Missing 'JSON:' section marker in wire output")

    analysis_text = raw_wire[:json_pos]
    json_section = raw_wire[json_pos:]
    if "STOP:" in json_section:
        json_section = json_section.split("STOP:")[0]
    lo, hi = json_section.find("["), json_section.rfind("]")
    if lo == -1 or hi < lo:
        raise ValueError("Missing JSON array in wire output")
    raw_items = json.loads(json_section[lo : hi + 1])
    json_by_id = {str(it["id"]).strip().upper(): it for it in raw_items if isinstance(it, dict) and "id" in it}

    valid_sids = {sp.span_id for sp in window_spans}
    line_re = re.compile(
        r"^\s*[-*]?\s*(M\d+\.\d+(?:\s*,\s*M\d+\.\d+)*)\s*(?:->|→|:)\s*(B\d+|N\d+|NOOP|SKIP)\b(?:\s*\|\s*(.*))?$",
        re.IGNORECASE,
    )
    groups: dict[str, list[str]] = {}
    reasons: dict[str, str] = {}
    noop_sids: list[str] = []
    skip_sids: list[str] = []
    for line in analysis_text.splitlines():
        m = line_re.match(line)
        if not m:
            continue
        lhs, rhs, note = m.group(1), m.group(2).upper(), (m.group(3) or "").strip()
        sids = [x.strip().upper() for x in lhs.split(",") if x.strip() and x.strip().upper() in valid_sids]
        if rhs == "NOOP":
            for s in sids:
                if s not in noop_sids:
                    noop_sids.append(s)
        elif rhs == "SKIP":
            for s in sids:
                if s not in skip_sids:
                    skip_sids.append(s)
        else:
            for s in sids:
                if s not in groups.setdefault(rhs, []):
                    groups[rhs].append(s)
            if note and rhs not in reasons:
                reasons[rhs] = note

    items: list[BodyProposalItem] = []
    ordered_bids = sorted(groups.keys(), key=lambda b: min(_span_sort_key(s) for s in groups[b]))
    for bid in ordered_bids:
        obj = json_by_id.get(bid, {})
        updates = tuple(str(x).strip().upper() for x in (obj.get("updates") or ()) if str(x).strip())
        contradicts = tuple(
            str(x).strip().upper() for x in (obj.get("contradicts") or ()) if str(x).strip()
        )
        forgets = tuple(str(x).strip().upper() for x in (obj.get("forgets") or ()) if str(x).strip())
        after = tuple(str(x).strip().upper() for x in (obj.get("after") or ()) if str(x).strip())
        facets = tuple(str(x).strip() for x in (obj.get("facets") or ()) if str(x).strip())
        if bid.startswith("N"):
            action = "extend"
            item_id = None
            target_id = bid
        elif forgets:
            action = "forgets"
            item_id = bid
            target_id = None
        elif contradicts:
            action = "contradicts"
            item_id = bid
            target_id = None
        elif updates:
            action = "updates"
            item_id = bid
            target_id = None
        else:
            action = "new"
            item_id = bid
            target_id = None
        items.append(
            BodyProposalItem(
                action=action,
                id=item_id,
                target_id=target_id,
                spans=tuple(sorted(groups[bid], key=_span_sort_key)),
                text=str(obj.get("text") or "").strip(),
                standing=bool(obj.get("standing") is True),
                facets=facets,
                after=after,
                updates=updates,
                contradicts=contradicts,
                forgets=forgets,
                occurred_at_hint=obj.get("occurred_at_hint"),
                reason=reasons.get(bid, ""),
            )
        )

    if noop_sids:
        items.append(BodyProposalItem(action="noop", spans=tuple(sorted(noop_sids, key=_span_sort_key))))
    if skip_sids:
        items.append(BodyProposalItem(action="skip", spans=tuple(sorted(skip_sids, key=_span_sort_key))))

    return BodySemanticProposal(items=tuple(items))


INLINE_PROPOSAL_CANONICAL_REASONS: tuple[str, ...] = (
    "no_inline_proposal",
    "invalid_proposal_schema",
    "noop_forbidden_commit_violation",
    "contract_bijection_violation",
)


def build_inline_proposal_telemetry(proposal_telemetry: Mapping[str, Any]) -> dict[str, Any]:
    """Build structured ``telemetry.inline_proposal`` observability snapshot for ``GET /health``."""
    admitted_fast = int(proposal_telemetry.get("body_inline_zero_llm", 0))
    admitted_repair = int(proposal_telemetry.get("body_inline_repaired_zero_llm", 0))
    fallback_total = int(proposal_telemetry.get("compiler_fallback", 0))
    raw_reasons = proposal_telemetry.get("fallback_reasons") or {}
    by_reason: dict[str, int] = {k: 0 for k in INLINE_PROPOSAL_CANONICAL_REASONS}
    for raw_k, raw_v in raw_reasons.items():
        key = str(raw_k).strip()
        if not key:
            continue
        if key == "analysis_json_bijection_mismatch":
            key = "contract_bijection_violation"
        by_reason[key] = int(by_reason.get(key, 0)) + int(raw_v)
    denom = admitted_fast + admitted_repair + fallback_total
    fast_rate = round((admitted_fast + admitted_repair) / denom, 4) if denom > 0 else 0.0
    return {
        "admitted_fast_path": admitted_fast,
        "admitted_auto_repair": admitted_repair,
        "fallback_total": fallback_total,
        "fast_path_rate": fast_rate,
        "by_reason": by_reason,
    }


__all__ = [
    "ADMISSION_PATH_FALLBACK",
    "ADMISSION_PATH_FAST",
    "ADMISSION_PATH_REPAIRED",
    "INLINE_PROPOSAL_CANONICAL_REASONS",
    "PIGGYBACK_STATIC_PREFIX_END",
    "PROPOSAL_CLOSE_TAG",
    "PROPOSAL_OPEN_TAG",
    "PROPOSAL_SCHEMA_VERSION",
    "VALID_PROPOSAL_ACTIONS",
    "AdmissionResult",
    "BodyProposalItem",
    "BodySemanticProposal",
    "ExtractedBodyProposal",
    "admit_or_fallback",
    "build_body_piggyback_instruction",
    "build_body_piggyback_static_prefix",
    "build_inline_proposal_telemetry",
    "estimate_prompt_tokens",
    "extract_and_strip_body_proposal",
    "parse_body_proposal",
    "proposal_from_compiled_wire",
    "split_body_piggyback_instruction",
]
