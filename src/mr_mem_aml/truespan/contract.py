"""Single-Pass `ANALYSIS -> JSON` Bijection Contract, KV-Prefix-Cache Frozen Prompt, Bitemporal `occurred_at_hint` & Dual-Alive `contradicts` (v4.1.1)."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from ._utils import is_branch_control_facet
from .segmenter import Span, render_spans_for_prompt

STATIC_SYSTEM_PREFIX_END = "<!-- STATIC_SYSTEM_PREFIX_END -->"


class ContractViolation(ValueError):
    """Raised when compiler output violates structural bijection or Truck-vs-Sports-Car lint."""

    def __init__(self, errors: list[str]):
        self.errors = errors
        super().__init__("TrueSpan Contract Violations:\n- " + "\n- ".join(errors))


@dataclass
class CompiledSB:
    id: str  # "B1".."Bm" for new blocks, or "N<x>" when `op == "extend"` on an OPEN_FRONTIER block
    session_id: str
    spans: list[str]
    text: str
    op: str = "new"  # "new" | "extend"
    standing: bool = False
    facets: list[str] = field(
        default_factory=list
    )  # Non-exclusive Surface-3 recurring event classes (0-2 short labels)
    after: list[str] = field(default_factory=list)
    updates: list[str] = field(default_factory=list)
    forgets: list[str] = field(default_factory=list)
    occurred_at_hint: str | None = (
        None  # Optional ISO-8601 date/datetime when real-world event predates known_at
    )
    contradicts: list[str] = field(default_factory=list)  # Unresolved dual-alive conflict edges

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_ISO_DATE_OR_DT_RE = re.compile(
    r"^\d{4}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01])"
    r"(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:\d{2})?)?$"
)

_COMMON_FORBIDDEN: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"[$€£¥]\s*\d"), "currency amount"),
    (re.compile(r"(?<!\d)\d{1,2}:\d{2}(?!\d)"), "clock/stopwatch time"),
    (re.compile(r"(?<!\d)\d+(?:\.\d+)?\s*%"), "percentage"),
    (re.compile(r"(?<![A-Za-z0-9_-])(?:19|20)\d{2}(?!\d)"), "4-digit year/date"),
    (re.compile(r"(?<![A-Za-z0-9_-])\d{5,}(?![A-Za-z0-9_-])"), "5+ digit number/zip/count"),
    (
        re.compile(
            r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2}(?!\d)",
            re.IGNORECASE,
        ),
        "calendar date",
    ),
    (re.compile(r"(?<!\d)\d{1,2}\s*月\s*\d{1,2}\s*[日号]"), "Chinese calendar date"),
]

_RD_EXTRA_FORBIDDEN: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"(?<!\d)\d+\.\d+(?!\d)"), "decimal score/threshold/metric"),
    (
        re.compile(
            r"(?<![0-9a-zA-Z_])(?=[0-9a-f]{7,40}(?![0-9a-zA-Z_]))(?:[0-9]+[a-f]|[a-f]+[0-9])[0-9a-f]*"
        ),
        "git commit SHA",
    ),
    (
        re.compile(r"(?:\b(?:L\d{2,5}|lines?\s+\d{1,5})\b|第\s*\d{1,5}\s*行)", re.IGNORECASE),
        "source line number",
    ),
    (
        re.compile(
            r"(?<!\d)\d+\s*(?:ms|msec|sec|seconds|MB|GB|KB|chars|tokens|毫秒|秒|字符)(?![a-zA-Z])",
            re.IGNORECASE,
        ),
        "latency/size/token measurement",
    ),
]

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

_RANGE_SWEEP_RE = re.compile(r"\bM\d+(?:\.\d+)?\s*[-–~～至]\s*M?\d+", re.IGNORECASE)
_ANALYSIS_LINE_RE = re.compile(
    r"^\s*[-*]?\s*(M\d+\.\d+(?:\s*,\s*M\d+\.\d+)*)\s*(?:->|→|:)\s*(B\d+|N\d+|NOOP|SKIP)\b",
    re.IGNORECASE,
)
_VALID_EDGE_ID_RE = re.compile(r"^(?:B\d+|N\d+|SELF)$")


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
    """Resolve effective compile profile ('companion' vs 'work'). Defaults to 'companion' for full v3.2 compatibility."""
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


def sanitize_sb_text_numbers(text: str, *, domain: str = "chat") -> str:
    """
    Lossless final-retry sanitizer: deterministically scrub forbidden measurement/date/line literals from SB.text
    while keeping surrounding identifiers, module names, and topology edges intact.
    """
    t = (text or "").strip()
    if not t:
        return t
    replacements: list[tuple[re.Pattern[str], str]] = [
        (re.compile(r"[$€£¥]\s*\d+(?:,\d{3})*(?:\.\d+)?"), "若干金额"),
        (re.compile(r"(?<!\d)\d{1,2}:\d{2}(?!\d)"), "特定时刻"),
        (re.compile(r"(?<!\d)\d+(?:\.\d+)?\s*%"), "一定比例"),
        (
            re.compile(r"(?:(?:19|20)\d{2}\s*年\s*)?(?<!\d)\d{1,2}\s*月\s*\d{1,2}\s*[日号]"),
            "此前日期",
        ),
        (
            re.compile(
                r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2}(?:,\s*(?:19|20)\d{2})?(?!\d)",
                re.IGNORECASE,
            ),
            "earlier date",
        ),
        (re.compile(r"(?<![A-Za-z0-9_-])(?:19|20)\d{2}\s*年?"), ""),
        (re.compile(r"(?<![A-Za-z0-9_-])\d{5,}(?![A-Za-z0-9_-])"), "多位数"),
    ]
    if domain in ("rd", "work"):
        replacements.extend(
            [
                (
                    re.compile(
                        r"(?<!\d)\d+(?:\.\d+)?\s*(?:ms|msec|sec|seconds|MB|GB|KB|chars|tokens|毫秒|秒|字符)(?![a-zA-Z])",
                        re.IGNORECASE,
                    ),
                    "实测开销",
                ),
                (
                    re.compile(
                        r"(?:\b(?:L\d{2,5}|lines?\s+\d{1,5})\b|第\s*\d{1,5}\s*行)", re.IGNORECASE
                    ),
                    "对应代码处",
                ),
                (
                    re.compile(
                        r"(?<![0-9a-zA-Z_])(?=[0-9a-f]{7,40}(?![0-9a-zA-Z_]))(?:[0-9]+[a-f]|[a-f]+[0-9])[0-9a-f]*"
                    ),
                    "目标提交",
                ),
                (re.compile(r"(?<!\d)\d+\.\d+(?!\d)"), "实测指标"),
            ]
        )
    for pat, rep in replacements:
        t = pat.sub(rep, t)
    t = re.sub(r"\s{2,}", " ", t).strip(" ，,、;；")
    return t


def strip_reasoning_think_tags(raw_output: str) -> str:
    """Strip `<think>...</think>` blocks emitted by local reasoning models."""
    return re.sub(
        r"<think>.*?(?:</think>|(?=\bANALYSIS\s*:))",
        "",
        raw_output or "",
        flags=re.DOTALL | re.IGNORECASE,
    ).strip()


def extract_noop_span_ids(raw_output: str, window_spans: Sequence[Span]) -> set[str]:
    """Extract span IDs explicitly classified as `-> NOOP` (ephemeral read-only all-green status checks) in `ANALYSIS`."""
    cleaned = strip_reasoning_think_tags(raw_output)
    stop_match = re.findall(r"STOP:\s*M(\d+)", cleaned)
    stop_msg_idx: int | None = int(stop_match[-1]) if stop_match else None
    valid_sids = {
        sp.span_id for sp in window_spans if stop_msg_idx is None or sp.msg_idx <= stop_msg_idx
    }

    json_pos = -1
    for marker in ("JSON:", "```json"):
        pos = cleaned.find(marker)
        if pos != -1 and (json_pos == -1 or pos < json_pos):
            json_pos = pos
    analysis_text = cleaned[:json_pos] if json_pos != -1 else cleaned

    noop_sids: set[str] = set()
    for line in analysis_text.splitlines():
        m = _ANALYSIS_LINE_RE.match(line)
        if not m:
            continue
        lhs, rhs = m.group(1), m.group(2).upper()
        if rhs == "NOOP":
            for sid in (x.strip().upper() for x in lhs.split(",") if x.strip()):
                if sid in valid_sids:
                    noop_sids.add(sid)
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
        and not re.search(
            r"\b(?:i\s+(?:switched|stopped|quit|dropped|changed|no\s+longer)|we\s+(?:switched|changed|rolled\s+back))\b",
            joined,
            re.IGNORECASE,
        )
    ):
        if not re.search(r"\b(?:i|my|we|our)\b", joined, re.IGNORECASE):
            return False
    return True


def lint_sb_text(
    text: str, *, domain: str = "chat", expect_cjk: bool = False, is_tombstone: bool = False
) -> list[str]:
    """Enforce the 'Truck vs. Sports Car' discriminative rule and source-language consistency on SB summary text."""
    violations: list[str] = []
    t = (text or "").strip()
    cjk_cnt = sum(1 for ch in t if "\u4e00" <= ch <= "\u9fff")
    if expect_cjk and cjk_cnt < 4:
        violations.append(
            "CJK source spans must compile to Chinese-primary SB text (preserving exact English/code identifiers); English drift rejected"
        )
    min_sb_len = 8 if is_tombstone else (14 if cjk_cnt >= 8 else 18)
    if len(t) < min_sb_len or len(t) > 340:
        violations.append(f"text length {len(t)}c outside [{min_sb_len}, 340]")
    patterns = list(_COMMON_FORBIDDEN)
    if domain in ("rd", "work"):
        patterns.extend(_RD_EXTRA_FORBIDDEN)
    for pat, label in patterns:
        m = pat.search(t)
        if m:
            violations.append(f"forbidden {label} '{m.group(0)}' in SB text")
    return violations


def _span_sort_key(span_id: str) -> tuple[int, int]:
    m_part, p_part = span_id[1:].split(".")
    return int(m_part), int(p_part)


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
    CJK unigrams+bigrams, and namespaced lightweight English stems (`~<root>`) for lowercase
    natural-language alphabetic words (len >= 4)."""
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


_tokenize_for_envelope = tokenize_mixed


def _has_empirical_or_path_payload(sp: Span, domain: str) -> bool:
    if sp.kind == "code":
        return True
    txt = sp.full_text
    if any(ch in txt for ch in ("/", "_", "`")):
        return True
    pats = _COMMON_FORBIDDEN + (_RD_EXTRA_FORBIDDEN if domain == "rd" else [])
    return any(p.search(txt) for p, _ in pats)


def close_orphan_assistant_evidence(
    window_spans: Sequence[Span],
    compiled_sbs: Sequence[CompiledSB],
    noop_span_ids: set[str] | Sequence[str] = (),
    *,
    domain: str = "rd",
    max_msg_dist: int = 8,
    min_idf_gain: float = 9.0,
    min_cov_ratio: float = 0.10,
    max_span_chars: int = 1800,
    max_spans_per_sb: int = 16,
) -> list[CompiledSB]:
    """
    Deterministic Compile-Layer Episode Evidence Closure (v4.1.1):
    - Excludes shared root user prompts (bound to `>= 2` SBs) when computing an SB's local episode turn bracket.
    - Attaches unowned direct replies (`dist == 1`, `<= 320` chars) to a uniquely bound user trigger turn.
    - Attaches unbound non-NOOP empirical assistant spans (`<= max_span_chars`, carrying stripped numbers/code/paths)
      within `max_msg_dist` turns to the SINGLE highest-affinity active SB when rare-token IDF specificity and
      novel information gain (`>= 2` novel specific tokens, incrementally updated) both hold, respecting `max_spans_per_sb`.
    - Never touches `forgets` / tombstoned blocks or `noop_span_ids`.
    """
    if not window_spans or not compiled_sbs:
        return list(compiled_sbs)
    noop_set = set(noop_span_ids)
    sp_by_id = {sp.span_id: sp for sp in window_spans}
    bound_all = {sid for cb in compiled_sbs for sid in cb.spans}
    sealed_bids = {cb.id for cb in compiled_sbs if cb.forgets} | {
        r for cb in compiled_sbs for r in cb.forgets
    }

    msg_sb_owners: dict[tuple[str, int], set[str]] = {}
    for cb in compiled_sbs:
        if cb.id in sealed_bids:
            continue
        for sid in cb.spans:
            if sid in sp_by_id:
                sp = sp_by_id[sid]
                msg_sb_owners.setdefault((sp.session_id, sp.msg_idx), set()).add(cb.id)

    doc_df: dict[str, int] = {}
    n_docs = max(1, len(window_spans))
    for sp in window_spans:
        for t in set(_tokenize_for_envelope(sp.full_text)):
            if len(t) >= 2:
                doc_df[t] = doc_df.get(t, 0) + 1

    import math as _math

    def tok_idf(t: str) -> float:
        df = doc_df.get(t, 0)
        if n_docs >= 30 and df > int(0.18 * n_docs):
            return 0.0
        return _math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))

    def _effective_overlap_idf(a_toks: set[str], b_toks: set[str]) -> float:
        ov = a_toks & b_toks
        covered_stems: set[str] = set()
        total = 0.0
        for t in ov:
            if not t.startswith("~"):
                total += tok_idf(t)
                if len(t) >= 4 and t.isascii() and t.isalpha() and (st := en_light_stem(t)):
                    covered_stems.add(f"~{st}")
        for t in ov:
            if t.startswith("~") and t not in covered_stems:
                total += 0.85 * tok_idf(t)
        return total

    active_cbs = [cb for cb in compiled_sbs if cb.id not in sealed_bids]
    sb_spec_midxs: dict[str, dict[str, list[int]]] = {}
    sb_summary_toks: dict[str, set[str]] = {}
    sb_full_toks: dict[str, set[str]] = {}
    sb_sum_idf_tot: dict[str, float] = {}
    sb_bound_toks: dict[str, set[str]] = {}

    for cb in active_cbs:
        spec_m: dict[str, list[int]] = {}
        all_m: dict[str, list[int]] = {}
        b_parts = [cb.text] + list(cb.facets)
        for sid in cb.spans:
            if sid in sp_by_id:
                sp = sp_by_id[sid]
                all_m.setdefault(sp.session_id, []).append(sp.msg_idx)
                b_parts.append(sp.full_text)
                if not (
                    sp.role == "user"
                    and len(msg_sb_owners.get((sp.session_id, sp.msg_idx), ())) >= 2
                ):
                    spec_m.setdefault(sp.session_id, []).append(sp.msg_idx)
        for s, vals in all_m.items():
            if not spec_m.get(s):
                spec_m[s] = list(vals)
        sb_spec_midxs[cb.id] = spec_m
        sum_toks = {
            t
            for t in _tokenize_for_envelope(cb.text + " " + " ".join(cb.facets))
            if len(t) >= 2 and tok_idf(t) > 0.8
        }
        full_toks = {
            t for t in _tokenize_for_envelope(" ".join(b_parts)) if len(t) >= 2 and tok_idf(t) > 0.8
        }
        sb_summary_toks[cb.id] = sum_toks
        sb_full_toks[cb.id] = full_toks
        sb_sum_idf_tot[cb.id] = max(
            1.0, sum(tok_idf(t) for t in sum_toks if not t.startswith("~"))
        )
        sb_bound_toks[cb.id] = set(full_toks)

    additions: dict[str, set[str]] = {}
    for sp in window_spans:
        if sp.role != "assistant" or sp.span_id in bound_all or sp.span_id in noop_set:
            continue
        txt = sp.full_text.strip()
        if len(txt) < 4 or len(txt) > max_span_chars or txt.startswith(("<｜", "```tool")):
            continue
        sess, midx = sp.session_id, sp.msg_idx
        prev_owners = msg_sb_owners.get((sess, midx - 1), set())
        cur_owners = msg_sb_owners.get((sess, midx), set())
        prev_is_user = any(
            x.role == "user" for x in window_spans if x.session_id == sess and x.msg_idx == midx - 1
        )

        if not cur_owners and len(prev_owners) == 1 and prev_is_user and len(txt) <= 320:
            only_bid = next(iter(prev_owners))
            cb_obj = next((c for c in active_cbs if c.id == only_bid), None)
            if (
                cb_obj is not None
                and len(cb_obj.spans) + len(additions.get(only_bid, ())) < max_spans_per_sb
            ):
                additions.setdefault(only_bid, set()).add(sp.span_id)
                continue

        if not _has_empirical_or_path_payload(sp, domain):
            continue

        sp_tok_set = {t for t in _tokenize_for_envelope(txt) if len(t) >= 2 and tok_idf(t) > 0.8}
        best_bid: str | None = None
        best_sc = -1e9
        for cb in active_cbs:
            if len(cb.spans) + len(additions.get(cb.id, ())) >= max_spans_per_sb:
                continue
            sm = sb_spec_midxs[cb.id].get(sess)
            if not sm:
                continue
            lo, hi = min(sm), max(sm)
            in_b = (lo <= midx <= hi) and (hi - lo <= 10)
            dist = 0 if in_b else min(abs(midx - m) for m in sm)
            if dist > max_msg_dist:
                continue

            idf_full = _effective_overlap_idf(sp_tok_set, sb_full_toks[cb.id])
            idf_sum = _effective_overlap_idf(sp_tok_set, sb_summary_toks[cb.id])
            cov_ratio = idf_sum / sb_sum_idf_tot[cb.id]
            novel = {t for t in (sp_tok_set - sb_bound_toks[cb.id]) if not t.startswith("~")}
            if len(novel) < 2:
                continue

            eff_idf_req = min_idf_gain * (0.72 if (in_b or dist <= 1) else 1.15)
            if idf_full >= eff_idf_req and (
                cov_ratio >= min_cov_ratio or (in_b and idf_full >= min_idf_gain)
            ):
                sc = idf_full + 4.0 * cov_ratio + (1.5 if in_b else 0.0) - 0.40 * dist
                if sc > best_sc:
                    best_sc = sc
                    best_bid = cb.id
        if best_bid is not None:
            additions.setdefault(best_bid, set()).add(sp.span_id)
            sb_bound_toks[best_bid].update(sp_tok_set)

    return [
        cb
        if not additions.get(cb.id)
        else CompiledSB(
            id=cb.id,
            session_id=cb.session_id,
            spans=sorted(set(cb.spans) | additions[cb.id], key=_span_sort_key),
            text=cb.text,
            standing=cb.standing,
            facets=list(cb.facets),
            after=list(cb.after),
            updates=list(cb.updates),
            forgets=list(cb.forgets),
            op=cb.op,
            occurred_at_hint=cb.occurred_at_hint,
            contradicts=list(cb.contradicts),
        )
        for cb in compiled_sbs
    ]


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
    max_asst_bound_ratio: float | None = None,
    allow_final_retry_numeric_scrub: bool = False,
    atomic_truespan: bool = False,
    max_spans_per_sb: int | None = None,
    auto_close_orphan_evidence: bool | None = None,
) -> tuple[list[CompiledSB], int | None]:
    """Deterministically lock `ANALYSIS (M_k.p -> B_j | N_open | NOOP | SKIP)` onto `JSON` with 1-to-1 ID bijection."""
    raw_output = strip_reasoning_think_tags(raw_output)
    profile = resolve_compile_profile(compile_profile, domain=domain, scene=scene)
    effective_domain = "rd" if (profile == "work" and domain == "chat") else domain
    if min_user_coverage is None:
        if atomic_truespan:
            min_user_coverage = 0.90
        else:
            min_user_coverage = 0.0 if profile == "work" else 0.88
    if max_asst_bound_ratio is None:
        if atomic_truespan:
            max_asst_bound_ratio = 0.95 if profile == "work" else 0.85
        elif profile == "work":
            max_asst_bound_ratio = 0.88
        else:
            max_asst_bound_ratio = 0.72 if domain == "rd" else 0.55
    if max_spans_per_sb is None and atomic_truespan:
        max_spans_per_sb = 16
    prior_ids = prior_step_ids or set()
    frontier_ids = open_frontier_ids if open_frontier_ids is not None else prior_ids
    pending_map = {sp.span_id: sp for sp in pending_frontier_spans}
    span_map = {**pending_map, **{sp.span_id: sp for sp in window_spans}}
    errors: list[str] = []

    stop_match = re.findall(r"STOP:\s*M(\d+)", raw_output)
    stop_msg_idx: int | None = int(stop_match[-1]) if stop_match else None

    active_spans = [sp for sp in window_spans if stop_msg_idx is None or sp.msg_idx <= stop_msg_idx]
    active_span_map = {**pending_map, **{sp.span_id: sp for sp in active_spans}}
    window_has_user = any(sp.role == "user" for sp in active_spans)

    json_pos = -1
    for marker in ("JSON:", "```json"):
        pos = raw_output.find(marker)
        if pos != -1 and (json_pos == -1 or pos < json_pos):
            json_pos = pos
    if json_pos == -1:
        raise ContractViolation(["Missing 'JSON:' section marker after ANALYSIS."])

    analysis_text = raw_output[:json_pos]
    json_section = raw_output[json_pos:]
    if "STOP:" in json_section:
        json_section = json_section.split("STOP:")[0]

    for line in analysis_text.splitlines():
        if "->" in line or "→" in line:
            rm = _RANGE_SWEEP_RE.search(line)
            if rm:
                errors.append(
                    f"Forbidden range shorthand '{rm.group(0)}' in ANALYSIS line '{line.strip()}'; enumerate explicit M<k>.<p> IDs only."
                )

    analysis_groups: dict[str, list[str]] = {}
    skipped_spans: set[str] = set()
    noop_spans: set[str] = set()
    for line in analysis_text.splitlines():
        m = _ANALYSIS_LINE_RE.match(line)
        if not m:
            continue
        lhs, rhs = m.group(1), m.group(2).upper()
        sids = [x.strip().upper() for x in lhs.split(",") if x.strip()]
        for sid in sids:
            if sid not in active_span_map:
                if sid in span_map:
                    continue
                errors.append(f"ANALYSIS references unknown span_id '{sid}'.")
                continue
            if rhs == "SKIP":
                skipped_spans.add(sid)
            elif rhs == "NOOP":
                sp_obj = active_span_map[sid]
                sk_sp = getattr(sp_obj, "source_kind", "user_authored")
                if sp_obj.role == "user" and sk_sp == "user_authored":
                    cm = _NOOP_FORBIDDEN_COMMIT_RE.search(sp_obj.full_text)
                    if cm and not _EXPLICIT_NO_CHANGE_RE.search(sp_obj.full_text):
                        errors.append(
                            f"User span {sid} contains explicit durable commitment/mutation ({cm.group(0)!r}) and cannot be marked NOOP; compile a durable B<j> or N<x>."
                        )
                        continue
                noop_spans.add(sid)
            elif rhs.startswith("N"):
                if rhs not in frontier_ids and rhs not in prior_ids:
                    errors.append(f"ANALYSIS extends unknown prior step '{rhs}'.")
                elif open_frontier_ids is not None and rhs not in frontier_ids:
                    errors.append(
                        f"ANALYSIS attempts in-place extend on rolled-over/closed prior step '{rhs}' not in OPEN_FRONTIER; "
                        f'create a new B<j> block and link via `"after": ["{rhs}"]` or `"updates": ["{rhs}"]`.'
                    )
                elif sid not in analysis_groups.setdefault(rhs, []):
                    analysis_groups[rhs].append(sid)
            else:
                if sid not in analysis_groups.setdefault(rhs, []):
                    analysis_groups[rhs].append(sid)

    has_authored_user = any(
        sp.role == "user"
        and getattr(sp, "source_kind", "user_authored") not in ("pasted_external", "tool_log")
        for sp in active_spans
    )
    if not analysis_groups and has_authored_user and not noop_spans:
        if not (profile == "work" and skipped_spans):
            errors.append("No valid `M<k>.<p> -> B<j> | N<x> | NOOP` mappings found in ANALYSIS.")

    arr_start = json_section.find("[")
    arr_end = json_section.rfind("]")
    if arr_start == -1 or arr_end == -1 or arr_end < arr_start:
        raise ContractViolation(errors + ["Could not locate JSON array '[...]' in JSON section."])
    try:
        raw_items = json.loads(json_section[arr_start : arr_end + 1])
    except json.JSONDecodeError as exc:
        raise ContractViolation(errors + [f"Invalid JSON syntax: {exc}"]) from exc

    if not isinstance(raw_items, list):
        raise ContractViolation(errors + ["JSON section must be a list of SB objects."])

    json_by_id: dict[str, dict[str, Any]] = {}
    for item in raw_items:
        if not isinstance(item, dict) or "id" not in item:
            errors.append(f"Malformed JSON object missing 'id': {item!r}")
            continue
        bid = str(item["id"]).strip().upper()
        if bid in json_by_id:
            errors.append(f"Duplicate block id '{bid}' in JSON.")
        json_by_id[bid] = item

    a_ids = set(analysis_groups.keys())
    j_ids = set(json_by_id.keys())
    if a_ids != j_ids:
        only_a = sorted(a_ids - j_ids)
        only_j = sorted(j_ids - a_ids)
        errors.append(
            f"ANALYSIS <-> JSON bijection mismatch! In ANALYSIS only: {only_a}; in JSON only: {only_j}. Every B<j> or extended N<x> in ANALYSIS must appear exactly once in JSON (and NOOP/SKIP must NOT appear in JSON)."
        )

    if errors:
        raise ContractViolation(errors)

    ordered_bids = sorted(
        analysis_groups.keys(),
        key=lambda bid: min(_span_sort_key(s) for s in analysis_groups[bid]),
    )
    valid_local_so_far: set[str] = set()
    compiled_sbs: list[CompiledSB] = []
    bound_all: set[str] = set()

    for bid in ordered_bids:
        is_extend = bid.startswith("N")
        sids = sorted(analysis_groups[bid], key=_span_sort_key)
        bound_all.update(sids)
        item = json_by_id[bid]
        txt = str(item.get("text") or "").strip()

        if profile != "work" and scene in ("human_assistant", "rd") and not is_extend:
            has_user = any(active_span_map[sid].role == "user" for sid in sids)
            if not has_user:
                if window_has_user:
                    errors.append(
                        f"{bid} binds ONLY assistant spans {sids} (0 user spans). Pure-assistant SBs are forbidden: attach to the user's matter block (B<j> or N<x>) or mark boilerplate SKIP."
                    )
                else:
                    linked_prior = any(
                        str(r).strip().upper() in prior_ids
                        for ef in ("after", "updates", "contradicts")
                        for r in (item.get(ef) or [])
                    )
                    if not linked_prior:
                        errors.append(
                            f"Zero-user tool-burst window block {bid} must extend N<x> directly or link via `after`/`updates`."
                        )

        blk_cjk_chars = sum(
            1 for sid in sids for ch in active_span_map[sid].full_text if "\u4e00" <= ch <= "\u9fff"
        )
        expect_cjk_flag = blk_cjk_chars >= 12
        is_tomb = bool(item.get("forgets"))
        lint_errs = lint_sb_text(
            txt, domain=effective_domain, expect_cjk=expect_cjk_flag, is_tombstone=is_tomb
        )
        if (
            lint_errs
            and allow_final_retry_numeric_scrub
            and any(e.startswith("forbidden ") for e in lint_errs)
        ):
            scrubbed = sanitize_sb_text_numbers(txt, domain=effective_domain)
            re_errs = lint_sb_text(
                scrubbed, domain=effective_domain, expect_cjk=expect_cjk_flag, is_tombstone=is_tomb
            )
            if not re_errs:
                txt = scrubbed
                lint_errs = []
        for v in lint_errs:
            errors.append(f"{bid} ({txt!r}): {v}")

        # Optional Bitemporal `occurred_at_hint` validation (strict ISO-8601 date or datetime)
        raw_occ = item.get("occurred_at_hint")
        occ_hint: str | None = None
        if raw_occ is not None and str(raw_occ).strip():
            occ_s = str(raw_occ).strip()
            if not _ISO_DATE_OR_DT_RE.match(occ_s):
                errors.append(
                    f"{bid}.occurred_at_hint '{occ_s}' must be ISO-8601 'YYYY-MM-DD' or 'YYYY-MM-DDTHH:MM:SSZ' (or null)."
                )
            else:
                occ_hint = occ_s.replace(" ", "T")

        raw_facets = item.get("facets") or []
        clean_facets: list[str] = []
        if not isinstance(raw_facets, list):
            errors.append(f"{bid}.facets must be a list of 0-2 short strings.")
        else:
            biz_count = 0
            ctrl_count = 0
            for fc in raw_facets:
                fc_s = str(fc).strip()
                if not fc_s or fc_s in clean_facets:
                    continue
                if is_branch_control_facet(fc_s):
                    if ctrl_count < 1 and len(fc_s) <= 48:
                        clean_facets.append(fc_s)
                        ctrl_count += 1
                elif biz_count < 2 and len(fc_s) <= 32:
                    clean_facets.append(fc_s)
                    biz_count += 1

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
                or is_extend
                or not window_has_user
                or allows_state_mutation(authored_user_texts_in_block)
            )

        edges: dict[str, list[str]] = {}
        for ef in ("after", "updates", "forgets", "contradicts"):
            raw_e = item.get(ef) or []
            if not isinstance(raw_e, list):
                errors.append(f"{bid}.{ef} must be a list.")
                edges[ef] = []
                continue
            clean_e: list[str] = []
            for ref in raw_e:
                r_str = str(ref).strip().upper()
                if not _VALID_EDGE_ID_RE.match(r_str):
                    errors.append(f"{bid}.{ef} has invalid ID format '{r_str}'.")
                elif r_str == "SELF":
                    if ef != "forgets":
                        errors.append(
                            f"{bid}.{ef} cannot use 'SELF' (only valid in `forgets: [\"SELF\"]`)."
                        )
                    elif "SELF" not in clean_e:
                        clean_e.append("SELF")
                elif r_str == bid:
                    if ef == "forgets":
                        if "SELF" not in clean_e:
                            clean_e.append("SELF")
                    elif not is_extend:
                        errors.append(f"{bid}.{ef} cannot self-reference '{bid}'.")
                elif r_str.startswith("B") and r_str not in valid_local_so_far:
                    errors.append(
                        f"{bid}.{ef} references '{r_str}' which is not an earlier block in this window ({sorted(valid_local_so_far)})."
                    )
                elif r_str.startswith("N") and r_str not in prior_ids:
                    errors.append(f"{bid}.{ef} references unknown prior step '{r_str}'.")
                elif r_str not in clean_e:
                    clean_e.append(r_str)
            if ef == "updates" and clean_e and not can_mutate:
                for downgraded in clean_e:
                    if downgraded not in edges.get("after", []):
                        edges.setdefault("after", []).append(downgraded)
                clean_e = []
            edges[ef] = clean_e

        overlap_upd_con = set(edges["updates"]) & set(edges["contradicts"])
        if overlap_upd_con:
            errors.append(
                f"{bid} cannot simultaneously `updates` (supersede) and `contradicts` (keep dual-alive) the same target {sorted(overlap_upd_con)}."
            )

        win_sids_in_blk = [s for s in sids if s in {sp.span_id for sp in active_spans}]
        first_sp = active_span_map[(win_sids_in_blk or sids)[0]]
        compiled_sbs.append(
            CompiledSB(
                id=bid,
                session_id=first_sp.session_id,
                spans=sids,
                text=txt,
                op="extend" if is_extend else "new",
                standing=bool(item.get("standing") is True),
                facets=clean_facets,
                after=edges["after"],
                updates=edges["updates"],
                forgets=edges["forgets"],
                occurred_at_hint=occ_hint,
                contradicts=edges["contradicts"],
            )
        )
        if not is_extend:
            valid_local_so_far.add(bid)

    substantive_user = {
        sp.span_id
        for sp in active_spans
        if sp.role == "user"
        and getattr(sp, "source_kind", "user_authored") not in ("pasted_external", "tool_log")
        and (
            len(sp.full_text.strip()) > 25
            or sum(1 for ch in sp.full_text if "\u4e00" <= ch <= "\u9fff") >= 8
        )
        and not _GREETING_RE.match(sp.full_text.strip())
        and not (profile == "work" and _WORK_CONTINUATION_ACK_RE.match(sp.full_text.strip()))
    }
    if substantive_user:
        accounted_user = substantive_user & (bound_all | noop_spans)
        u_cov = len(accounted_user) / len(substantive_user)
        if u_cov < min_user_coverage:
            missing = sorted((substantive_user - (bound_all | noop_spans)), key=_span_sort_key)[:10]
            errors.append(
                f"Substantive user span coverage {u_cov:.1%} < {min_user_coverage:.0%}; unbound user spans: {missing} (map durable matters to B<j>/N<x>, or pure read-only all-green status checks to NOOP)."
            )

    asst_spans = {sp.span_id for sp in active_spans if sp.role == "assistant"}
    if scene in ("human_assistant", "rd") and len(asst_spans) >= 6:
        a_ratio = len(asst_spans & bound_all) / len(asst_spans)
        if a_ratio > max_asst_bound_ratio:
            errors.append(
                f"Assistant span binding ratio {a_ratio:.1%} > {max_asst_bound_ratio:.0%}; prune generic coaching/greetings/green-telemetry to SKIP."
            )

    if max_spans_per_sb is not None:
        for cb in compiled_sbs:
            if len(cb.spans) > max_spans_per_sb:
                errors.append(
                    f"{cb.id}: bound {len(cb.spans)} spans > atomic ceiling {max_spans_per_sb} ({cb.spans[:6]}...); "
                    "split multi-stage debugging/events into separate atomic B<j> blocks linked by `after`/`updates`, "
                    "and route verbose boilerplate/chatter spans to NOOP."
                )

    if atomic_truespan:
        by_sess_msg: dict[tuple[str, int], list[Span]] = {}
        for sp_a in active_spans:
            by_sess_msg.setdefault((sp_a.session_id, sp_a.msg_idx), []).append(sp_a)
        trigger_cue_re = re.compile(
            r"[?？]|(?:查|看|跑|测|修|排查|核查|验证|统计|对比|检查|分析|怎么|为什么|多少|哪)"
        )
        orphan_outcome_sbs: list[str] = []
        for cb in compiled_sbs:
            if cb.forgets:
                continue
            cb_sp_objs = [active_span_map[sid] for sid in cb.spans if sid in active_span_map]
            if not cb_sp_objs:
                continue
            has_asst = any(sp_o.role == "assistant" for sp_o in cb_sp_objs)
            if has_asst:
                continue
            u_txt = " ".join(sp_o.full_text.strip() for sp_o in cb_sp_objs if sp_o.role == "user")
            if len(u_txt) <= 120 and trigger_cue_re.search(u_txt):
                for sp_o in cb_sp_objs:
                    nxt_asst = [
                        x
                        for x in by_sess_msg.get((sp_o.session_id, sp_o.msg_idx + 1), ())
                        if x.role == "assistant"
                        and len(x.full_text.strip()) > 60
                        and not x.full_text.lstrip().startswith(("<｜", "```tool"))
                        and x.span_id not in bound_all
                    ]
                    if nxt_asst:
                        orphan_outcome_sbs.append(
                            f"{cb.id} (trigger {sp_o.span_id}, unbound reply {nxt_asst[0].span_id})"
                        )
                        break
        if len(orphan_outcome_sbs) >= 3:
            errors.append(
                f"Atomic TrueSpan Incomplete Pointer on {orphan_outcome_sbs[:5]}: bound user question/trigger without binding "
                "its decisive assistant outcome sub-span(s). Because readout dereferences `SB.spans` 1:1 without ±1 turn expansion, "
                "every SB must bind the decisive empirical outcome/answer sub-span(s) alongside the trigger!"
            )

    if errors:
        raise ContractViolation(errors)

    do_close = (
        atomic_truespan if auto_close_orphan_evidence is None else bool(auto_close_orphan_evidence)
    )
    if do_close:
        compiled_sbs = close_orphan_assistant_evidence(
            active_spans,
            compiled_sbs,
            noop_spans,
            domain=effective_domain,
            max_spans_per_sb=max_spans_per_sb or 16,
        )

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
    """
    Render ALL dynamic per-call state strictly BELOW `STATIC_SYSTEM_PREFIX_END` so the entire system instruction
    prefix remains 100% byte-identical across windows/sessions (guaranteeing 100% KV Prefix Cache hit rate).
    """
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
                "\n### PENDING_FRONTIER_ASSISTANT_SPANS (Unbound assistant options/diagnostics/scores from the immediately preceding turn — "
                "if adopted, falsified, or continued in WINDOW_SPANS, map decisive `M<k>.<p> -> N<x> | B<j>` in ANALYSIS):\n"
                f"{pend_rendered}"
            )
        parts.append(
            "## OPEN_FRONTIER (Open SBs with `< 12` spans — extend ongoing investigation/task in-place via `M<k>.<p> -> N<x>` up to `<= 16` cumulative spans):\n"
            f"{f_txt}{pend_txt}"
        )

    steps_label = (
        "RETRIEVED_HISTORY_CANDIDATES (Active historical & rolled-over SBs woken up from store, for `after` / `updates` / `forgets` / `contradicts` linking)"
        if mode == "dynamic"
        else "ACTIVE_STEPS (Earlier blocks, for `after` / `updates` / `forgets` / `contradicts` linking)"
    )
    steps_block = "\n".join(active_steps) if active_steps else "(none)"
    parts.append(f"## {steps_label}:\n{steps_block}")

    spans_block = render_spans_for_prompt(window_spans)
    parts.append(f"## WINDOW_SPANS (Compile these spans):\n{spans_block}\n")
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
    """
    Build unified v4.1.1 compilation prompt tailored to `compile_profile` ('companion' vs 'work') and `mode` ('batch' vs 'dynamic').
    Guarantees 100% byte-identical static prefix above `STATIC_SYSTEM_PREFIX_END` for KV prefix caching.
    """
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
    if domain == "rd":
        domain_rule = (
            "- **R&D / Technical Mode ('Truck vs. Sports Car')**: KEEP module names, filenames, SQLite table/field names, "
            "socket/bucket names, incident/experiment codes, algorithm/operator names, and qualitative outcomes "
            "(e.g. `lines.sqlite`, `Ed25519`, `CSLS vs RRF`, `INC-01`, `degree_cap`). "
            "STRICTLY FORBID raw decimal scores/thresholds (`63.02`, `0.62`), git commit hex SHAs (`0aa42b7`), source line numbers (`L746`, `line 120`), "
            "latencies/byte/duration units (`450ms`, `42秒`, `32KB`), currency, percentages (`70%`), and calendar dates/4-digit years (`2026`, `11月12日`) in `text`."
        )
        asst_rule = (
            "   - **Self-Contained Trigger + Empirical Outcome Binding (`1:1` Dereferencing, HARD CEILING `<= 16` spans/SB)**: Because readout dereferences `SB.spans` 1:1 without ±1 turn expansion and `text` forbids numbers/scores/latencies, you MUST bind assistant spans "
            "that carry **decisive outcomes, empirical measurements, benchmark score tables, coredump/stack-trace diagnostics, or candidate config parameters** "
            "onto their corresponding investigation/decision block (`B<j>` or `N<x>`). "
            "Mark generic textbook explanations, greetings, routine all-green monitoring outputs, and repetitive summaries `-> SKIP`."
        )
    else:
        domain_rule = (
            "- **Chat / Persona Mode ('Truck vs. Sports Car')**: KEEP identity/intent-distinguishing nouns, entities, models, places, "
            "personal habits/symptoms, and qualitative change directions (e.g. driving truck vs sports car, charity 5K PB improved). "
            "STRICTLY FORBID currency amounts (`$350,000`), clock/stopwatch times (`25:50`), percentages (`30%`), 4-digit years or calendar dates (`2023`, `May 7`), "
            "and 5+ digit zip codes/counts in `text`."
        )
        asst_rule = "   - **Self-Contained Trigger + Decisive Outcome Closure (`1:1` Dereferencing, HARD CEILING `<= 16` spans/SB)**: Whenever a block binds a user question/check, ALSO bind the decisive `assistant` outcome sub-span(s) stating the concrete answer/numbers/facts; leave generic assistant coaching, greetings, how-to lists, and boilerplate `-> SKIP`."

    extend_rule = (
        '   - **ONLINE ANTI-FRAGMENTATION (`M<k>.<p> -> N<x>`, Rollover at `12` Spans)**: When `OPEN_FRONTIER` below lists an active block `N<x>` and new spans continue that exact ongoing investigation/trial (staying `<= 16` cumulative spans), map `M<k>.<p> -> N<x>` (plus relevant `PENDING_FRONTIER_ASSISTANT_SPANS`) in `ANALYSIS` and emit `{"id": "N<x>", "text": "<refreshed summary>", ...}` in `JSON`. If an earlier frontier block was rolled over into `RETRIEVED_HISTORY_CANDIDATES`, emit a new `B<j>` with `"after": ["N<x>"]`.\n'
        if mode == "dynamic"
        else ""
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

    return f"""You are the Single-Layer TrueSpan Semantic Compiler (mode={mode}, domain={domain}, scene={scene}).

## Five Orthogonal Compilation Rules
1. **One Atomic Matter = One Self-Contained Single-Layer SB (`<= 16` Spans) + Split Side-Facts**:
   - At query time, readout outputs ONLY the exact `M<k>.<p>` sub-spans bound to each retrieved SB (`1:1` dereferencing, zero ±1 turn expansion). Merge turns of the **same atomic episode (`trigger -> diagnosis -> outcome`)** into ONE block (`2..12` spans, hard ceiling `<= 16` spans; split multi-phase investigations into sequential `B1`, `B2` linked by `after`/`updates`).
{extend_rule}   - **SIDE-FACT & PROVENANCE SPLIT**: Split distinct side-facts into their own `B<j>`. Whenever the user incidentally discloses an ongoing personal condition, health/medical or therapy/counseling background, or stable preference inside a task request, email/message draft, or follow-up question, ALWAYS extract it into its own standalone atomic `B<j>` (setting `"standing": true` when durably active) — NEVER allow it to be swallowed by the main task block or dropped into `NOOP`. Spans tagged `SRC=PASTED_EXTERNAL` or `SRC=TOOL_LOG` are external reference material (not user commitments: exclude noise to `SKIP`, and NEVER let external quotes alone trigger `updates`). For `SRC=LONGFORM_ESSAY`, compile section-by-section thesis blocks `B1 -> B2` linked by `after`.
2. **Surgical Sub-Message Span Mapping in `ANALYSIS` (`M<k>.<p> -> B<j>` | `N<x>` | `NOOP` | `SKIP`)**:
   - Explicitly account for `>= 90%` of substantive `user_authored` spans in `ANALYSIS`. NEVER use cross-message ranges like `M1-M3`.
   - **Ephemeral All-Green Ops/Status Checks (`M<k>.<p> -> NOOP`)**: Pure read-only health/status checks with all-green output and zero state/fact changes map to `-> NOOP` (emit `JSON:\n[]` if the entire window is `NOOP`/`SKIP`).
{asst_rule}
3. **Discriminative Summary (`text`, 14-35 words, Same Primary Language, ZERO Measurement Payload Stuffing) & Bitemporal `occurred_at_hint`**:
   - Write `text` in the **same primary natural language** as the user's messages (never translate Chinese turns into pure-English summaries).
   {domain_rule}
   - **Retroactive Event Date (`occurred_at_hint`)**: Keep `text` free of dates; if a turn explicitly states a past real-world occurrence date earlier than `REFERENCE_KNOWN_AT`, emit optional `"occurred_at_hint": "YYYY-MM-DD"` in JSON (omit or set `null` otherwise).
4. **Longitudinal Governance Edges (`after`, `updates`, `forgets`, `contradicts`) & Durable Standing Constraints (`standing`)**:
   - `updates`: earlier `N<x>`/`B<y>` whose mutable state, parameter, file/repo path, command, diagnosis, or rule is **superseded, patched, rolled back, or corrected as erroneous/wrong-path**.
   - `contradicts`: earlier `N<x>`/`B<y>` that **factually conflicts** with new evidence while BOTH claims remain unresolved/dual-alive (do NOT use `updates` when conflict is unresolved).
   - `forgets`: earlier `N<x>`/`B<y>` explicitly ordered deleted/forgotten from memory. When the user retracts or asks to forget a fact recorded in an earlier block `N<x>`/`B<y>`, you MUST list that earlier block ID in `"forgets": ["B<y>"]` or `["N<x>"]` (NEVER emit `["SELF"]` alone when the target fact is in a visible earlier block; reserve `["SELF"]` strictly for same-turn mention+retraction or when the target fact occurred in an unseen earlier shard).
   - `after`: earlier `N<x>`/`B<y>` continued, tested against, or serving as causal predecessor step.
   - `standing`: set `"standing": true` ONLY for durable cross-session personal or operational constraints that should govern future decisions — chronic health/medical conditions, allergies or intolerances, dietary/lifestyle taboos and persistent dislikes, durable personal/family/interpersonal boundaries, and persistent schedule/communication/formatting/collaboration rules. Set `"standing": false` for one-off episodic events, transient task progress, temporary plans, or superseded states.
5. **Non-Exclusive `Surface-3` Recurrence Facets (`facets`: 0-2 short category tags)**:
   - ONLY when a block records a countable **recurring independent episode** of a repeated event class, tag `"facets": ["<类别名>"]` (reusing exact labels from `EXISTING_CANONICAL_FACETS` below when matching). Leave `"facets": []` for one-off discussions.

## Required Output Format (Exact 1-to-1 Bijection Between ANALYSIS Target B<j>/N<x> IDs and JSON IDs)
ANALYSIS:
M1.1, M2.2 -> B1 | durable personal allergy or persistent collaboration rule
M3.2 -> B2 | recurring independent incident split
M4.1 -> B3 | user explicitly asks to forget earlier fact in N12
M5.1 -> NOOP | routine read-only all-green health check with zero state change

JSON:
[
  {{"id": "B1", "text": "...", "standing": true, "facets": [], "after": [], "updates": [], "forgets": [], "contradicts": [], "occurred_at_hint": null}},
  {{"id": "B2", "text": "...", "standing": false, "facets": ["实盘事故"], "after": [], "updates": [], "forgets": [], "contradicts": [], "occurred_at_hint": "2026-08-15"}},
  {{"id": "B3", "text": "...", "standing": false, "facets": [], "after": [], "updates": [], "forgets": ["N12"], "contradicts": [], "occurred_at_hint": null}}
]

{footer}"""


def build_repair_prompt(errors: Sequence[str]) -> str:
    joined = "\n".join(f"- {e}" for e in errors)
    return (
        "Your previous output failed deterministic TrueSpan contract validation:\n"
        f"{joined}\n\n"
        "Fix ALL violations above and re-emit the complete `ANALYSIS:` and `JSON:` sections with exact 1-to-1 ID bijection."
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
    """
    Unified v4.1.1 Lean 2-Axis `work` Compile Profile (Coding `Build` + Writing `文字类工作` + PR #19 Long-Form Essay):
    - Enforces `<= 16` atomic self-contained span ceiling & 100% static frozen KV prefix above `STATIC_SYSTEM_PREFIX_END`.
    """
    extend_rule = (
        '   - **In-Place Work Continuation (`M<k>.<p> -> N<x>`, Rollover at `12` Spans)**: When `OPEN_FRONTIER` below lists an active task `N<x>` and the user says \'继续\' or assistant advances that task (staying `<= 16` cumulative spans), extend `N<x>` in-place. Once a frontier task rolls over into `RETRIEVED_HISTORY_CANDIDATES`, open a new atomic `B<j>` linked via `"after": ["N<x>"]`.\n'
        if mode == "dynamic"
        else ""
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

    return f"""You are the Single-Layer TrueSpan Semantic Compiler (`compile_profile=work`, mode={mode}) for Coding (`Build`) & Writing (`文字类工作`).
At query time, readout dereferences `SB.spans` 1:1 without ±1 adjacent-turn expansion, while raw sub-spans (`M<k>.<p>`) remain searchable in `raw_base`. Crystallize the self-contained structural skeleton (`2..12` spans/SB, HARD CEILING `<= 16` spans/SB) along TWO orthogonal axes:

## Two Orthogonal Work Axes & Unified Atomic Rules
1. **Axis A - Objective Work Progression (`完成了什么 -> 遇到了什么真问题/如何解决或证伪 -> 当前停在哪`, `<= 16` Spans/SB)**:
   - Capture concrete completed artifacts/modules/sections, genuine blockers or empirical falsifications, the actual resolution or rollback, and the current parking point; split multi-phase sessions into sequential atomic blocks `B1 -> B2` (`<= 16` spans each) rather than one giant mega-block.
   - **Self-Contained Trigger + Empirical Outcome Closure**: Whenever a block binds a user question/command or `"继续"` / `"go ahead"`, ALSO bind the exact decisive assistant outcome/measurement/path sub-span(s) (even if 0 user spans carry content). For `SRC=LONGFORM_ESSAY` manuscripts, compile section-level thesis progression blocks `B1 -> B2` linked by `after`.
{extend_rule}2. **Axis B - Human Decisions, Architecture/Editorial Design & Provenance Hygiene**:
   - Capture every explicit human trade-off, architectural constraint, structural framing decision, rejected route, standing redline (`"standing": true`), or first-principles thesis. Whenever the user incidentally discloses an ongoing personal condition, health/counseling background, or stable workflow/formatting preference inside a task, draft, or follow-up, split it into a standalone atomic `B<j>` (`"standing": true` if durable) rather than letting it be swallowed into the main task block or `NOOP`.
   - Spans marked `SRC=PASTED_EXTERNAL` or `SRC=TOOL_LOG` are external quotes/logs: bind only decisive diagnostic lines and NEVER allow external pasted quotes alone to trigger `updates`. Collapse `"继续"` pings, intermediate retries, and routine all-green checks into `-> NOOP` (user) or `-> SKIP` (assistant).
3. **Discriminative Summary (`text`, 14-35 words, Same Primary Language, Keep Identifiers, Strip Raw Numbers) & `occurred_at_hint`**:
   - Keep module/file/table/operator names, thesis concepts, and qualitative direction (`lines.sqlite`, `CSLS`, `A4-R`, `当抽象开始跑在现实前面`).
   - STRICTLY FORBID raw decimal metrics (`63.02`, `0.62`), commit SHAs, line numbers (`L746`), latencies/sizes (`450ms`, `32KB`), currency, percentages (`70%`), and calendar dates/4-digit years (`2026`, `11月12日`) in `text` (bind the empirical span so raw numbers stay attached via `spans`).
   - If a turn explicitly reports a past real-world event date earlier than `REFERENCE_KNOWN_AT`, emit optional `"occurred_at_hint": "YYYY-MM-DD"` in JSON (`null` otherwise).
4. **Strict Separation of `updates` vs `after` vs `contradicts` vs `forgets` & Durable `standing` Redlines**:
   - `updates`: earlier `N<x>`/`B<y>` whose decision, draft thesis, file/repo path, command, parameter, or diagnosis is **superseded, rolled back, replaced, or corrected as erroneous/wrong-path**.
   - `after`: earlier `N<x>`/`B<y>` serving as the **causal predecessor step** (`hypothesis -> falsification -> architectural pivot`).
   - `contradicts`: earlier `N<x>`/`B<y>` that **factually conflicts** with new evidence while BOTH claims remain unresolved/dual-alive.
   - `forgets`: earlier `N<x>`/`B<y>` explicitly ordered deleted/forgotten from memory. When retracting a fact in an earlier block `N<x>`/`B<y>`, MUST list that earlier ID in `"forgets": ["N<x>"]` (NEVER emit `["SELF"]` alone when the target fact is in a visible earlier block; use `["SELF"]` only for same-turn mention+retraction or unseen earlier shards).
   - `standing`: set `"standing": true` ONLY for durable cross-session architectural invariants, engineering/review/release redlines, formatting/editorial mandates, or persistent personal/workflow rules; set `"standing": false` for one-off build steps, single debugging runs, or transient progress.
5. **Non-Exclusive `Surface-3` Recurrence Facets (`facets`: 0-2 short tags)**:
   - Tag countable recurring independent episodes (reusing exact labels from `EXISTING_CANONICAL_FACETS` below when matching), leaving `"facets": []` for normal build/writing steps.

## Required Output Format (Exact 1-to-1 Bijection Between ANALYSIS B<j>/N<x> Targets and JSON IDs; NO M1-M3 Ranges)
ANALYSIS:
M1.1 -> NOOP | user '继续' ack; actual progression captured in M2.2
M2.2, M3.1 -> B1 | completed module refactor, hit SQLite lock falsification, human decided WAL + single-writer queue
M4.1 -> B2 | standing release/review redline locked across future sessions

JSON:
[
  {{"id": "B1", "text": "...", "standing": false, "facets": [], "after": [], "updates": [], "forgets": [], "contradicts": [], "occurred_at_hint": null}},
  {{"id": "B2", "text": "...", "standing": true, "facets": [], "after": [], "updates": [], "forgets": [], "contradicts": [], "occurred_at_hint": null}}
]

{footer}"""


def _build_atomic_truespan_prompt(
    window_spans: Sequence[Span],
    *,
    profile: str,
    active_steps: Sequence[str] = (),
    existing_facets: Sequence[str] = (),
    reference_timestamp: str = "",
) -> str:
    """
    v4.1.1 Exact Atomic TrueSpan Batch Compilation Prompt (with 100% Frozen Static KV Prefix above `STATIC_SYSTEM_PREFIX_END`).
    """
    num_rule = (
        "STRICTLY FORBID raw decimal metrics (`63.02`, `0.62`), git commit hex SHAs (`0aa42b7`), source line numbers (`L746`), "
        "latencies/sizes (`450ms`, `32KB`), currency (`¥300`), percentages (`70%`), 5+ digit counts (`15033`), and calendar dates/4-digit years (`2026`, `9月2日`) in `text`."
        if profile == "work"
        else "STRICTLY FORBID currency amounts (`$350`, `¥50`), clock times (`08:30`), percentages (`30%`), 4-digit years or calendar dates (`2026`, `9月2日`), and 5+ digit numbers in `text`."
    )
    standing_rule = (
        "Set `\"standing\": true` ONLY for durable cross-session engineering/architecture invariants, "
        "review/release/safety redlines, editorial/formatting mandates, or persistent personal/workflow rules; "
        "set `\"standing\": false` for one-off investigations, single task steps, or transient status."
        if profile == "work"
        else "Set `\"standing\": true` ONLY for durable cross-session personal profile constraints: "
        "chronic health/medical conditions, allergies/intolerances, therapy/psychological background, "
        "dietary/lifestyle taboos and persistent preferences/dislikes, family/interpersonal boundaries, "
        "and persistent schedule/communication/work-formatting rules; "
        "set `\"standing\": false` for one-off episodic events, transient plans, or superseded states."
    )
    footer = _render_dynamic_context_footer(
        window_spans,
        mode="batch",
        active_steps=active_steps,
        existing_facets=existing_facets,
        reference_timestamp=reference_timestamp,
    )
    return f"""You are the v4.1 Exact Atomic TrueSpan Semantic Compiler (`compile_profile={profile}`).

## CRITICAL FIRST PRINCIPLE: `SB.spans` IS A 1:1 EXACT TRUESPAN POINTER
At query time, when an SB is retrieved, the readout engine outputs **ONLY the exact `M<k>.<p>` sub-spans bound to that SB (`1:1` direct dereferencing — ZERO `±1` adjacent-turn blind expansion, ZERO sub-sampling)**.
Therefore, your `ANALYSIS` mapping MUST obey four hard deterministic invariants enforced by the validator:

1. **Self-Contained Atomic Evidence (`2..12` spans per SB, HARD CEILING `<= 16` spans per SB — ZERO Mega-Blocks)**:
   - **Never dump an entire multi-phase session into one giant block.** If an investigation goes through `Initial Symptom/Hypothesis -> Falsified Trial -> Root Cause Identified -> Final Fix/Rule Locked`, split it into sequential atomic blocks `B1`, `B2`, `B3` (`2–6` exact sub-spans each) linked via `"after": ["B1"]` (trajectory progression) or `"updates": ["B1"]` (when a parameter, diagnosis, draft, or rule supersedes/rolls back an earlier state).
   - **Self-Contained Trigger + Decisive Outcome Closure**: Whenever a `B<j>` binds a user question, troubleshooting command, backtest check, or diet/life query, you **MUST ALSO bind the exact decisive `assistant` sub-span(s) `M<k+1>.<p>`** that state the concrete root cause, exact numbers/calories/counts, exact config/field/file/port names, or final verdict.
   - **Multi-Step Autonomous Chain & Long-Form Manuscript Completeness**: Bind ALL sub-spans introducing distinct empirical findings, file/directory paths, database names, or config metrics (`<= 16` sub-spans). For `SRC=LONGFORM_ESSAY` manuscripts, compile section-level thesis progression `B1 -> B2` via `after`. Spans tagged `SRC=PASTED_EXTERNAL` cannot trigger `updates` without an explicit `user_authored` commitment.

2. **Abolish the Unaccounted Black Hole (`>= 90%` Substantive User Accounting via `B<j>` or `NOOP`)**:
   - Account for `>= 90%` of substantive `user_authored` spans explicitly in `ANALYSIS` (NEVER use range shorthands like `M1-M5`).
   - Map every turn carrying a fact, personal detail/background, side-note, config exclusion, architectural rule, anomaly, experiment, todo state, or correction to an atomic `B<j>`. Whenever the user incidentally discloses an ongoing personal state, health/medical or therapy/counseling background, or stable preference inside a task request, email/message draft, or follow-up question, extract it into a separate standalone atomic `B<j>` (setting `"standing": true` when durably active) — NEVER allow it to be swallowed into the main task block or routed to `NOOP`.
   - Map PURE routine read-only all-green health pings, bare `"继续/好的/收到"` acknowledgments, and zero-information filler to `-> NOOP`.

3. **Discriminative Summary (`text`, 14–35 words / 16–45 Chinese chars, Same Primary Language, Exact Identifiers, ZERO Forbidden Numbers) & `occurred_at_hint`**:
   - Write `text` in the **same primary natural language** as the user's messages (concise Chinese for Chinese turns, concise English for English turns — never translate English companion conversations into Chinese or vice versa), preserving ALL exact entity names, person/company names, module/table/field/config names, port/service roles, and qualitative change direction.
   - {num_rule} (All exact numbers remain losslessly preserved inside the bound `M<k>.<p>` spans.)
   - If a turn explicitly states a past real-world occurrence date earlier than `REFERENCE_KNOWN_AT`, emit optional `"occurred_at_hint": "YYYY-MM-DD"` in JSON (`null` otherwise).

4. **Governance Edges (`updates`, `after`, `forgets`, `contradicts`), Durable `standing` Constraints & Grounded Cohort Facets (`facets`: 0–2 Tags)**:
   - `updates`: earlier `B<y>`/`N<x>` whose mutable state, parameter, file/repo path, command, todo, diagnosis, or rule is superseded, corrected as wrong-path/erroneous, or rolled back.
   - `after`: earlier `B<y>`/`N<x>` that is the direct causal predecessor step in the same multi-step build/investigation chain.
   - `contradicts`: earlier `B<y>`/`N<x>` that factually conflicts with new evidence while BOTH claims remain unresolved/dual-alive.
   - `forgets`: earlier `B<y>`/`N<x>` explicitly ordered forgotten/deleted/retracted from memory. **CRITICAL**: when the user orders forgetting/deleting a fact already compiled into an earlier block `B<y>` or `N<x>`, you **MUST** emit `"forgets": ["B<y>"]` (or `["N<x>"]`) so the earlier fact block is archived and sealed — NEVER emit `["SELF"]` alone when the retracted fact resides in a visible earlier block; emit `["SELF"]` ONLY for same-turn mention+retraction or when the target fact appeared in an earlier unseen shard (so cross-shard Gate-2 can link and seal it).
   - `standing`: {standing_rule}
   - `facets`: tag `0–2` **concrete recurring subject/subsystem slot names** ONLY for countable recurring episodes (reusing exact labels from `EXISTING_CANONICAL_FACETS` below when matching). NEVER use vague meta-labels like `"助手失误"` or `"日常对话"`.

## Required Output Format (Exact 1-to-1 ID Bijection Between `ANALYSIS` `B<j>` Targets and `JSON` Array)
ANALYSIS:
M1.1, M2.2 -> B1 | user trigger + decisive assistant root-cause & metric span
M3.1 -> NOOP | bare ack with zero new state
M4.1, M5.1, M5.3 -> B2 | follow-up fix superseding B1 diagnosis
M6.1 -> B3 | durable personal health/allergy constraint or standing engineering redline
M7.1, M8.1 -> B4 | private fact disclosed by user
M9.1, M10.1 -> B5 | user explicitly asks to forget/erase the fact in B4

JSON:
[
  {{"id": "B1", "text": "...", "standing": false, "facets": ["量化数据管线"], "after": [], "updates": [], "forgets": [], "contradicts": [], "occurred_at_hint": null}},
  {{"id": "B2", "text": "...", "standing": false, "facets": [], "after": [], "updates": ["B1"], "forgets": [], "contradicts": [], "occurred_at_hint": null}},
  {{"id": "B3", "text": "...", "standing": true, "facets": [], "after": [], "updates": [], "forgets": [], "contradicts": [], "occurred_at_hint": null}},
  {{"id": "B4", "text": "...", "standing": false, "facets": [], "after": [], "updates": [], "forgets": [], "contradicts": [], "occurred_at_hint": null}},
  {{"id": "B5", "text": "...", "standing": false, "facets": [], "after": [], "updates": [], "forgets": ["B4"], "contradicts": [], "occurred_at_hint": null}}
]

{footer}"""
