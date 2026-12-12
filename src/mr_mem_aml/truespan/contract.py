"""Single-pass ANALYSIS -> JSON bijection contract & v4.1 orphan assistant evidence closure."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from mr_mem.contracts.compile_profile import scrub_forbidden_numbers_lossless
from mr_mem_aml.truespan.segmenter import Span, render_spans_for_prompt


class ContractViolation(ValueError):
    """Raised when compiler output violates structural bijection or Truck-vs-Sports-Car lint."""

    def __init__(self, errors: list[str]) -> None:
        self.errors = errors
        super().__init__("TrueSpan Contract Violations:\n- " + "\n- ".join(errors))


@dataclass
class CompiledSB:
    id: str  # "B1".."Bm" for new blocks, or "N<x>" when op == "extend" on an OPEN_FRONTIER block
    session_id: str
    spans: list[str]
    text: str
    op: str = "new"  # "new" | "extend"
    standing: bool = False
    facets: list[str] = field(default_factory=list)
    after: list[str] = field(default_factory=list)
    updates: list[str] = field(default_factory=list)
    forgets: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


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
    r"^(?:hi|hello|hey|thanks|thank you|ok|okay|got it|sure|bye|good morning|warmly|"
    r"warm regards|best|好的|收到|谢谢|好|明白|没问题)[,!.，。！？\s]*$",
    re.IGNORECASE,
)

_FIRST_PERSON_OR_ACTION_RE = re.compile(
    r"\b(?:i|i'm|i've|i'd|my|me|mine|we|we're|we've|our|us|let's|lets|switch|switched|change|"
    r"changed|update|updated|replace|replaced|roll\s*back|rolled\s*back|bump|bumped|lower|"
    r"lowered|set|lock|consolidate|consolidated|move|moved|drop|dropped|stop|stopped|quit|"
    r"no\s+longer|instead\s+of|tested)\b|"
    r"(?:我|我们|改成|换成|回滚|调高|调低|合并|弃用|不再|改用|定为|恢复|暂停|锁死|按你说的|按上面|订正)",
    re.IGNORECASE,
)
_GENERAL_CURIOSITY_Q_RE = re.compile(
    r"^\s*(?:why\s+do(?:es)?|how\s+do(?:es)?|what\s+makes\s+people|in\s+general|"
    r"if\s+a\s+person|when\s+people)\b",
    re.IGNORECASE,
)

_NOOP_FORBIDDEN_COMMIT_RE = re.compile(
    r"(?:改成|换成|改用|升级成|升级为|回滚|毙掉|废除|重构更名|定死|立条.*规矩|严禁|特批|"
    r"彻底删掉|删除遗忘|作废删掉|正式订正|临时冻结|解除.*冻结|单独记|顺便记|另外记|"
    r"\b(?:switched\s+to|changed\s+to|rolled\s+back|upgraded\s+to|deprecated|"
    r"forget\s+that|delete\s+from\s+memory)\b)",
    re.IGNORECASE,
)
_EXPLICIT_NO_CHANGE_RE = re.compile(
    r"(?:不改(?:动)?任何|一个字不动|一字不动|只做例行|未被新提交误触|"
    r"no\s+config\s+change|read-only\s+check)",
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
    r"^(?:继续|接着(?:写|改|跑|做|弄)?|往下(?:写|推进)?|"
    r"好[，, ]*继续|行[，, ]*继续|可以[，, ]*继续|"
    r"按这个(?:来|改|推进)|go ahead|continue|proceed|keep going|looks good,? continue|"
    r"lgtm,? continue|run (?:it|tests)|next)[,!.，。！？\s]*$",
    re.IGNORECASE,
)

_TOOL_PROTOCOL_PREFIXES: tuple[str, ...] = ("<｜", "<|", "```tool", "tool_call")

_COMPILE_TOK_RE = re.compile(r"[a-z0-9]+(?:[._/-][a-z0-9]+)*|[\u4e00-\u9fff]+", re.IGNORECASE)


def resolve_compile_profile(
    compile_profile: str | None = None,
    *,
    domain: str = "chat",
    scene: str = "human_assistant",
) -> str:
    """Resolve effective TrueSpan compile profile ('companion' vs 'work')."""
    if compile_profile is not None:
        cp = compile_profile.strip().lower()
        if cp in ("work", "build", "coding", "writing"):
            return "work"
        if cp in ("companion", "chat", "life", "personal", "legacy", "aml"):
            return "companion"
        raise ValueError(
            f"Unsupported compile_profile {compile_profile!r}; expected one of {COMPILE_PROFILES}"
        )
    if scene == "work":
        return "work"
    return "companion"


def sanitize_sb_text_numbers(text: str, *, domain: str = "chat") -> str:
    """Lossless final-retry sanitizer preserving identifiers and topology edges."""
    return scrub_forbidden_numbers_lossless(text, technical=(domain in ("rd", "work")))


def strip_reasoning_think_tags(raw_output: str) -> str:
    """Strip <think>...</think> blocks emitted by local reasoning models."""
    return re.sub(
        r"<think>.*?(?:</think>|(?=\bANALYSIS\s*:))",
        "",
        raw_output or "",
        flags=re.DOTALL | re.IGNORECASE,
    ).strip()


def extract_noop_span_ids(raw_output: str, window_spans: Sequence[Span]) -> set[str]:
    """Extract span IDs explicitly classified as -> NOOP in ANALYSIS."""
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
    """Return False when bound user words are purely a 3rd-person general curiosity question."""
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
            r"\b(?:i\s+(?:switched|stopped|quit|dropped|changed|no\s+longer)|"
            r"we\s+(?:switched|changed|rolled\s+back))\b",
            joined,
            re.IGNORECASE,
        )
    ):
        if not re.search(r"\b(?:i|my|we|our)\b", joined, re.IGNORECASE):
            return False
    return True


def lint_sb_text(
    text: str,
    *,
    domain: str = "chat",
    expect_cjk: bool = False,
    is_tombstone: bool = False,
) -> list[str]:
    """Enforce the 'Truck vs. Sports Car' discriminative rule and source-language consistency."""
    violations: list[str] = []
    t = (text or "").strip()
    cjk_cnt = sum(1 for ch in t if "\u4e00" <= ch <= "\u9fff")
    if expect_cjk and cjk_cnt < 4:
        violations.append(
            "CJK source spans must compile to Chinese-primary SB text "
            "(preserving exact English/code identifiers); English drift rejected"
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


def _tokenize_for_envelope(text: str) -> list[str]:
    out: list[str] = []
    for m in _COMPILE_TOK_RE.finditer((text or "").lower()):
        tok = m.group(0)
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
    return out


_STRUCTURED_EMPIRICAL_RE = re.compile(
    r"(?:\|[^|\n]+\||\b[A-Za-z_][A-Za-z0-9_]*\s*[:=]\s*\S|"
    r"[:：=]\s*-?\d+(?:\.\d+)?|"
    r"\d+(?:\.\d+)?\s*(?:条|笔|个|次|项|行|页|轮|场|块|片|天|小时|分钟|%|ms|MB|GB|KB))",
    re.IGNORECASE,
)


def _has_empirical_or_path_payload(sp: Span, domain: str) -> bool:
    if sp.kind == "code":
        return True
    txt = sp.full_text
    if any(ch in txt for ch in ("/", "_", "`")):
        return True
    pats = _COMMON_FORBIDDEN + (_RD_EXTRA_FORBIDDEN if domain == "rd" else [])
    return any(p.search(txt) for p, _ in pats)


def _has_structured_empirical_payload(sp: Span, domain: str) -> bool:
    """Domain-agnostic check for paths, identifiers, key-value pairs, tables, or numeric counts."""
    if _has_empirical_or_path_payload(sp, domain):
        return True
    return bool(_STRUCTURED_EMPIRICAL_RE.search(sp.full_text))


def close_orphan_assistant_evidence(
    window_spans: Sequence[Span],
    compiled_sbs: Sequence[CompiledSB],
    noop_span_ids: set[str] | Sequence[str] = (),
    *,
    domain: str = "rd",
    max_msg_dist: int = 8,
    min_idf_gain: float = 9.0,
    min_cov_ratio: float = 0.10,
    max_span_chars: int = 620,
    enable_topo_claim: bool = False,
    explicit_skip_span_ids: set[str] | Sequence[str] = (),
    topo_max_spans_per_sb: int = 16,
) -> list[CompiledSB]:
    """Deterministic compile-layer episode evidence closure (v4.1).

    Rescues unbound empirical assistant spans (<= max_span_chars) while:
    - Excluding shared root user prompts (bound to >= 2 SBs) from local episode turn brackets.
    - Requiring rare-token IDF specificity (>= min_idf_gain), summary coverage (>= min_cov_ratio),
      and >= 2 incrementally tracked novel specific tokens.
    - Strictly skipping forgets/tombstoned blocks & their paired messages, NOOP/SKIP spans,
      tool-call protocol headers, and any caller-masked trailing unconfirmed assistant replies.
    """
    if not window_spans or not compiled_sbs:
        return list(compiled_sbs)
    noop_set = set(noop_span_ids) | set(explicit_skip_span_ids)
    sp_by_id = {sp.span_id: sp for sp in window_spans}
    bound_all = {sid for cb in compiled_sbs for sid in cb.spans}
    sealed_bids = {cb.id for cb in compiled_sbs if cb.forgets} | {
        r for cb in compiled_sbs for r in cb.forgets
    }

    msg_sb_owners: dict[tuple[str, int], set[str]] = {}
    sealed_msg_keys: set[tuple[str, int]] = set()
    for cb in compiled_sbs:
        if cb.id in sealed_bids:
            for sid in cb.spans:
                if sid in sp_by_id:
                    sp_s = sp_by_id[sid]
                    sealed_msg_keys.add((sp_s.session_id, sp_s.msg_idx))
            continue
        for sid in cb.spans:
            if sid in sp_by_id:
                sp = sp_by_id[sid]
                msg_sb_owners.setdefault((sp.session_id, sp.msg_idx), set()).add(cb.id)

    # Also seal the immediate assistant acknowledgement turn after a tombstoned message
    # unless explicitly owned by an active SB.
    for sess, midx in list(sealed_msg_keys):
        nxt_key = (sess, midx + 1)
        if nxt_key not in msg_sb_owners:
            sealed_msg_keys.add(nxt_key)

    doc_df: dict[str, int] = {}
    n_docs = max(1, len(window_spans))
    for sp in window_spans:
        for t in set(_tokenize_for_envelope(sp.full_text)):
            if len(t) >= 2:
                doc_df[t] = doc_df.get(t, 0) + 1

    def tok_idf(t: str) -> float:
        df = doc_df.get(t, 0)
        if n_docs >= 30 and df > int(0.18 * n_docs):
            return 0.0
        return math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))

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
        sb_sum_idf_tot[cb.id] = max(1.0, sum(tok_idf(t) for t in sum_toks))
        sb_bound_toks[cb.id] = set(full_toks)

    specific_msg_owners: dict[tuple[str, int], set[str]] = {}
    for cb in compiled_sbs:
        for sid in cb.spans:
            if sid not in sp_by_id:
                continue
            sp_o = sp_by_id[sid]
            is_shared_root = (
                sp_o.role == "user"
                and len(msg_sb_owners.get((sp_o.session_id, sp_o.msg_idx), ())) >= 2
            )
            if not is_shared_root:
                specific_msg_owners.setdefault((sp_o.session_id, sp_o.msg_idx), set()).add(cb.id)

    cb_base_span_cnt = {cb.id: len(cb.spans) for cb in compiled_sbs}
    additions: dict[str, set[str]] = {}
    for sp in window_spans:
        if sp.role != "assistant" or sp.span_id in bound_all or sp.span_id in noop_set:
            continue
        if (sp.session_id, sp.msg_idx) in sealed_msg_keys:
            continue
        txt = sp.full_text.strip()
        if len(txt) < 4 or len(txt) > max_span_chars or txt.startswith(_TOOL_PROTOCOL_PREFIXES):
            continue
        sess, midx = sp.session_id, sp.msg_idx
        prev_owners = msg_sb_owners.get((sess, midx - 1), set())
        cur_owners = msg_sb_owners.get((sess, midx), set())
        prev_is_user = any(
            x.role == "user" for x in window_spans if x.session_id == sess and x.msg_idx == midx - 1
        )

        if not cur_owners and len(prev_owners) == 1 and prev_is_user and len(txt) <= 320:
            only_bid = next(iter(prev_owners))
            additions.setdefault(only_bid, set()).add(sp.span_id)
            continue

        matched_by_idf = False
        if _has_empirical_or_path_payload(sp, domain):
            sp_tok_set = {
                t for t in _tokenize_for_envelope(txt) if len(t) >= 2 and tok_idf(t) > 0.8
            }
            best_bid: str | None = None
            best_sc = -1e9
            for cb in active_cbs:
                sm = sb_spec_midxs[cb.id].get(sess)
                if not sm:
                    continue
                lo, hi = min(sm), max(sm)
                in_b = (lo <= midx <= hi) and (hi - lo <= 10)
                dist = 0 if in_b else min(abs(midx - m) for m in sm)
                if dist > max_msg_dist:
                    continue

                ov_full = sp_tok_set & sb_full_toks[cb.id]
                ov_sum = sp_tok_set & sb_summary_toks[cb.id]
                idf_full = sum(tok_idf(t) for t in ov_full)
                idf_sum = sum(tok_idf(t) for t in ov_sum)
                cov_ratio = idf_sum / sb_sum_idf_tot[cb.id]
                novel = sp_tok_set - sb_bound_toks[cb.id]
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
                matched_by_idf = True

        # H-TopoClaim: Exclusive single-owner turn-bracket topological claim
        if (
            enable_topo_claim
            and not matched_by_idf
            and len(txt) >= 12
            and not _GREETING_RE.match(txt)
            and _has_structured_empirical_payload(sp, domain)
        ):
            topo_candidates: list[str] = []
            for cb in active_cbs:
                sm = sb_spec_midxs[cb.id].get(sess)
                if not sm:
                    continue
                non_shared_sm = [m for m in sm if cb.id in specific_msg_owners.get((sess, m), ())]
                if not non_shared_sm:
                    continue
                b_lo, b_hi = min(non_shared_sm) - 2, max(non_shared_sm)
                if not (b_lo <= midx <= b_hi):
                    continue
                exclusive_single_owner = True
                for m_chk in range(b_lo, b_hi + 1):
                    owners_m = specific_msg_owners.get((sess, m_chk))
                    if owners_m and any(o != cb.id for o in owners_m):
                        exclusive_single_owner = False
                        break
                if exclusive_single_owner:
                    topo_candidates.append(cb.id)
            if len(topo_candidates) == 1:
                owner_bid = topo_candidates[0]
                cur_cnt = cb_base_span_cnt[owner_bid] + len(additions.get(owner_bid, ()))
                if cur_cnt < topo_max_spans_per_sb:
                    additions.setdefault(owner_bid, set()).add(sp.span_id)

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
    """Deterministically lock ANALYSIS (M_k.p -> B_j | N_open | NOOP | SKIP) onto JSON."""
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
    frontier_ids = open_frontier_ids or prior_ids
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
                    f"Forbidden range shorthand '{rm.group(0)}' in ANALYSIS line "
                    f"'{line.strip()}'; enumerate explicit M<k>.<p> IDs only."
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
                if sp_obj.role == "user":
                    cm = _NOOP_FORBIDDEN_COMMIT_RE.search(sp_obj.full_text)
                    if cm and not _EXPLICIT_NO_CHANGE_RE.search(sp_obj.full_text):
                        errors.append(
                            f"User span {sid} contains explicit durable commitment/mutation "
                            f"({cm.group(0)!r}) and cannot be marked NOOP; compile a durable "
                            "B<j> or N<x>."
                        )
                        continue
                noop_spans.add(sid)
            elif rhs.startswith("N"):
                if rhs not in frontier_ids and rhs not in prior_ids:
                    errors.append(f"ANALYSIS extends unknown prior step '{rhs}'.")
                elif sid not in analysis_groups.setdefault(rhs, []):
                    analysis_groups[rhs].append(sid)
            else:
                if sid not in analysis_groups.setdefault(rhs, []):
                    analysis_groups[rhs].append(sid)

    if not analysis_groups and window_has_user and not noop_spans:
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
            f"ANALYSIS <-> JSON bijection mismatch! In ANALYSIS only: {only_a}; "
            f"in JSON only: {only_j}. Every B<j> or extended N<x> in ANALYSIS must appear "
            "exactly once in JSON (and NOOP/SKIP must NOT appear in JSON)."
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
                        f"{bid} binds ONLY assistant spans {sids} (0 user spans). "
                        "Pure-assistant SBs are forbidden: attach to the user's matter block "
                        "(B<j> or N<x>) or mark boilerplate SKIP."
                    )
                else:
                    linked_prior = any(
                        str(r).strip().upper() in prior_ids
                        for ef in ("after", "updates")
                        for r in (item.get(ef) or [])
                    )
                    if not linked_prior:
                        errors.append(
                            f"Zero-user tool-burst window block {bid} must extend N<x> directly "
                            "or link via `after`/`updates`."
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

        raw_facets = item.get("facets") or []
        clean_facets: list[str] = []
        if not isinstance(raw_facets, list):
            errors.append(f"{bid}.facets must be a list of 0-2 short strings.")
        else:
            for fc in raw_facets[:2]:
                fc_s = str(fc).strip()
                if fc_s and len(fc_s) <= 32 and fc_s not in clean_facets:
                    clean_facets.append(fc_s)

        user_texts_in_block = [
            active_span_map[sid].full_text for sid in sids if active_span_map[sid].role == "user"
        ]
        can_mutate = (
            profile == "work"
            or is_extend
            or not window_has_user
            or allows_state_mutation(user_texts_in_block)
        )

        edges: dict[str, list[str]] = {}
        for ef in ("after", "updates", "forgets"):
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
                        f"{bid}.{ef} references '{r_str}' which is not an earlier block "
                        f"in this window ({sorted(valid_local_so_far)})."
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
            )
        )
        if not is_extend:
            valid_local_so_far.add(bid)

    substantive_user = {
        sp.span_id
        for sp in active_spans
        if sp.role == "user"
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
                f"Substantive user span coverage {u_cov:.1%} < {min_user_coverage:.0%}; "
                f"unbound user spans: {missing} (map durable matters to B<j>/N<x>, or pure "
                "read-only all-green status checks to NOOP)."
            )

    asst_spans = {sp.span_id for sp in active_spans if sp.role == "assistant"}
    if scene in ("human_assistant", "rd") and len(asst_spans) >= 6:
        a_ratio = len(asst_spans & bound_all) / len(asst_spans)
        if a_ratio > max_asst_bound_ratio:
            errors.append(
                f"Assistant span binding ratio {a_ratio:.1%} > {max_asst_bound_ratio:.0%}; "
                "prune generic coaching/greetings/green-telemetry to SKIP."
            )

    if max_spans_per_sb is not None:
        for cb in compiled_sbs:
            if len(cb.spans) > max_spans_per_sb:
                errors.append(
                    f"{cb.id}: bound {len(cb.spans)} spans > atomic ceiling {max_spans_per_sb} "
                    f"({cb.spans[:6]}...); split multi-stage debugging/events into separate "
                    "atomic B<j> blocks linked by `after`/`updates`, and route verbose "
                    "boilerplate/chatter spans to NOOP."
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
            if any(sp_o.role == "assistant" for sp_o in cb_sp_objs):
                continue
            u_txt = " ".join(sp_o.full_text.strip() for sp_o in cb_sp_objs if sp_o.role == "user")
            if len(u_txt) <= 120 and trigger_cue_re.search(u_txt):
                for sp_o in cb_sp_objs:
                    nxt_asst = [
                        x
                        for x in by_sess_msg.get((sp_o.session_id, sp_o.msg_idx + 1), ())
                        if x.role == "assistant"
                        and len(x.full_text.strip()) > 60
                        and not x.full_text.lstrip().startswith(_TOOL_PROTOCOL_PREFIXES)
                        and x.span_id not in bound_all
                    ]
                    if nxt_asst:
                        orphan_outcome_sbs.append(
                            f"{cb.id} (trigger {sp_o.span_id}, unbound reply {nxt_asst[0].span_id})"
                        )
                        break
        if len(orphan_outcome_sbs) >= 3:
            errors.append(
                f"Atomic TrueSpan Incomplete Pointer on {orphan_outcome_sbs[:5]}: bound user "
                "question/trigger without binding its decisive assistant outcome sub-span(s)."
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
            noop_spans | skipped_spans,
            domain=effective_domain,
        )

    return compiled_sbs, stop_msg_idx


def build_window_prompt(
    window_spans: Sequence[Span],
    *,
    active_steps: Sequence[str] = (),
    open_frontier: Sequence[str] = (),
    pending_frontier_spans: Sequence[Span] = (),
    existing_facets: Sequence[str] = (),
    domain: str = "chat",
    scene: str = "human_assistant",
    compile_profile: str | None = None,
    mode: str = "batch",
    atomic_truespan: bool = False,
) -> str:
    """Build compilation prompt tailored to compile_profile and mode ('batch' vs 'dynamic')."""
    profile = resolve_compile_profile(compile_profile, domain=domain, scene=scene)
    if atomic_truespan:
        return _build_atomic_truespan_prompt(
            window_spans,
            profile=profile,
            active_steps=active_steps,
            existing_facets=existing_facets,
        )
    if profile == "work":
        return _build_work_profile_prompt(
            window_spans,
            active_steps=active_steps,
            open_frontier=open_frontier,
            pending_frontier_spans=pending_frontier_spans,
            existing_facets=existing_facets,
            mode=mode,
        )
    if domain == "rd":
        domain_rule = (
            "- **R&D / Technical Mode ('Truck vs. Sports Car')**: KEEP module names, filenames, "
            "SQLite table/field names, socket/bucket names, incident/experiment codes, algorithm "
            "names, and qualitative outcomes. STRICTLY FORBID raw decimal scores/thresholds, git "
            "commit hex SHAs, source line numbers, latencies/byte/duration units, currency, "
            "percentages, and calendar dates/4-digit years in `text`!"
        )
        asst_rule = (
            "   - **R&D Empirical Evidence Span Binding**: Bind assistant spans carrying "
            "empirical measurements, benchmark score tables, stack-trace diagnostics, or config "
            "parameters onto their corresponding investigation/decision block (`B<j>` or `N<x>`). "
            "Mark generic explanations, greetings, and all-green monitoring outputs `-> SKIP`."
        )
    else:
        domain_rule = (
            "- **Chat / Persona Mode ('Truck vs. Sports Car')**: KEEP identity/intent nouns, "
            "entities, models, places, personal habits/symptoms, and qualitative change "
            "directions. STRICTLY FORBID currency amounts, clock times, percentages, 4-digit "
            "years or calendar dates, and 5+ digit counts in `text`!"
        )
        asst_rule = (
            "   - For `assistant` spans, map ONLY decisive outcome conclusions OR assistant spans "
            "that echo/state a specific personal fact about the user; leave boilerplate `-> SKIP`."
        )

    frontier_block = ""
    extend_rule = ""
    if mode == "dynamic" and (open_frontier or pending_frontier_spans):
        f_txt = "\n".join(open_frontier) if open_frontier else "(none)"
        pend_txt = ""
        if pending_frontier_spans:
            pend_rendered = render_spans_for_prompt(pending_frontier_spans)
            pend_txt = f"\n### PENDING_FRONTIER_ASSISTANT_SPANS:\n{pend_rendered}\n"
        frontier_block = f"\n## OPEN_FRONTIER:\n{f_txt}\n{pend_txt}"
        extend_rule = (
            "   - **ONLINE ANTI-FRAGMENTATION (`M<k>.<p> -> N<x>`)**: Extend ongoing tasks in "
            "`OPEN_FRONTIER` in-place via `M<k>.<p> -> N<x>`.\n"
        )

    facet_hint = (
        f" Existing facets in store: {list(existing_facets)} "
        "(reuse exact label when same recurring category!)."
        if existing_facets
        else ""
    )
    steps_label = (
        "RETRIEVED_HISTORY_CANDIDATES"
        if mode == "dynamic"
        else "ACTIVE_STEPS (Earlier steps, for `after` / `updates` / `forgets` linking)"
    )
    steps_block = "\n".join(active_steps) if active_steps else "(none)"
    spans_block = render_spans_for_prompt(window_spans)

    return (
        f"You are the Single-Layer TrueSpan Semantic Compiler "
        f"(mode={mode}, domain={domain}, scene={scene}).\n\n"
        "## Five Orthogonal Compilation Rules\n"
        "1. **One Matter = One Single-Layer SB + Split Side-Facts**:\n"
        "   - Merge turns discussing the same concrete matter into ONE block.\n"
        f"{extend_rule}"
        "   - Split distinct side-facts into their own `B<j>`.\n"
        "2. **Surgical Sub-Message Span Mapping in `ANALYSIS` "
        "(`M<k>.<p> -> B<j>` | `N<x>` | `NOOP` | `SKIP`)**:\n"
        "   - Explicitly account for `>= 92%` of substantive `user` spans. "
        "NEVER use range shorthands like `M1-M3`.\n"
        "   - Map routine read-only all-green health checks with zero state change `-> NOOP`.\n"
        f"{asst_rule}\n"
        "3. **Discriminative Summary (`text`, 14-35 words, Same Primary Language, "
        "ZERO Measurement Stuffing)**:\n"
        f"   {domain_rule}\n"
        "4. **Longitudinal Governance Edges (`after`, `updates`, `forgets`)**:\n"
        "   - `updates` for superseded/rolled-back states; `forgets` for explicit deletion "
        '(`["SELF"]` for same-turn); `after` for causal progression.\n'
        f"5. **Non-Exclusive `Surface-3` Recurrence Facets (`facets`: 0-2 short tags)**:"
        f"{facet_hint}\n\n"
        "## Required Output Format (Exact 1-to-1 Bijection)\n"
        "ANALYSIS:\n"
        "M1.1, M2.2 -> B1 | brief reason\n"
        "M5.1 -> NOOP | routine all-green health check\n\n"
        "JSON:\n"
        "[\n"
        '  {"id": "B1", "text": "...", "standing": false, "facets": [], '
        '"after": [], "updates": [], "forgets": []}\n'
        "]\n"
        f"{frontier_block}\n"
        f"## {steps_label}:\n"
        f"{steps_block}\n\n"
        "## WINDOW_SPANS:\n"
        f"{spans_block}\n"
    )


def build_repair_prompt(errors: Sequence[str]) -> str:
    joined = "\n".join(f"- {e}" for e in errors)
    return (
        "Your previous output failed deterministic TrueSpan contract validation:\n"
        f"{joined}\n\n"
        "Fix ALL violations above and re-emit the complete `ANALYSIS:` and `JSON:` sections "
        "with exact 1-to-1 ID bijection."
    )


def _build_work_profile_prompt(
    window_spans: Sequence[Span],
    *,
    active_steps: Sequence[str] = (),
    open_frontier: Sequence[str] = (),
    pending_frontier_spans: Sequence[Span] = (),
    existing_facets: Sequence[str] = (),
    mode: str = "batch",
) -> str:
    """Lean 2-axis work compile profile unifying Coding (Build) and Writing."""
    frontier_block = ""
    extend_rule = ""
    if mode == "dynamic" and (open_frontier or pending_frontier_spans):
        f_txt = "\n".join(open_frontier) if open_frontier else "(none)"
        pend_txt = ""
        if pending_frontier_spans:
            pend_rendered = render_spans_for_prompt(pending_frontier_spans)
            pend_txt = f"\n### PENDING_FRONTIER_ASSISTANT_SPANS:\n{pend_rendered}\n"
        frontier_block = (
            f"\n## OPEN_FRONTIER (Extend ongoing task via `M<k>.<p> -> N<x>`):\n{f_txt}\n{pend_txt}"
        )
        extend_rule = (
            "   - **In-Place Work Continuation (`M<k>.<p> -> N<x>`)**: Extend ongoing open tasks "
            "in-place rather than fragmenting into new blocks.\n"
        )

    facet_hint = f" Existing facets: {list(existing_facets)}." if existing_facets else ""
    steps_label = (
        "RETRIEVED_HISTORY_CANDIDATES"
        if mode == "dynamic"
        else "ACTIVE_STEPS (Earlier blocks for `after` / `updates` / `forgets`)"
    )
    steps_block = "\n".join(active_steps) if active_steps else "(none)"
    spans_block = render_spans_for_prompt(window_spans)

    return (
        f"You are the Single-Layer TrueSpan Semantic Compiler "
        f"(`compile_profile=work`, mode={mode}) for Coding (`Build`) & Writing.\n"
        "Raw sub-spans (`M<k>.<p>`) remain searchable in the `raw_base` safety-net index.\n\n"
        "## Two Orthogonal Work Axes & Rules\n"
        "1. **Axis A - Objective Work Progression**:\n"
        "   - Capture completed artifacts, genuine blockers/falsifications, resolutions, "
        "and current parking point.\n"
        '   - When the user says `"继续"` / `"go ahead"`, bind the decisive assistant '
        "outcome span(s) (0 user spans allowed).\n"
        f"{extend_rule}"
        "2. **Axis B - Human Decisions, Architecture/Editorial Design & Original Thinking**:\n"
        "   - Capture explicit human trade-offs, architectural constraints, rejected routes, "
        "and standing redlines.\n"
        "   - Collapse continuation acks, wording churn, and routine all-green checks "
        "to `-> NOOP` / `-> SKIP`.\n"
        "3. **Discriminative Summary (`text`, Keep Identifiers, Strip Raw Numbers)**:\n"
        "   - Keep module/file/table/operator names; forbid raw decimal metrics, commit SHAs, "
        "line numbers, latencies/sizes, currency, percentages, and dates.\n"
        "4. **Strict Separation of `updates` vs `after` vs `forgets`**.\n"
        f"5. **Non-Exclusive `Surface-3` Recurrence Facets (`facets`: 0-2 short tags)**."
        f"{facet_hint}\n\n"
        "## Required Output Format (Exact 1-to-1 Bijection; NO M1-M3 Ranges!)\n"
        "ANALYSIS:\n"
        "M1.1 -> NOOP | user '继续' ack\n"
        "M2.2, M3.1 -> B1 | completed refactor and locked decision\n\n"
        "JSON:\n"
        "[\n"
        '  {"id": "B1", "text": "...", "standing": false, "facets": [], '
        '"after": [], "updates": [], "forgets": []}\n'
        "]\n"
        f"{frontier_block}\n"
        f"## {steps_label}:\n"
        f"{steps_block}\n\n"
        "## WINDOW_SPANS:\n"
        f"{spans_block}\n"
    )


def _build_atomic_truespan_prompt(
    window_spans: Sequence[Span],
    *,
    profile: str,
    active_steps: Sequence[str] = (),
    existing_facets: Sequence[str] = (),
) -> str:
    """v4.1 Atomic TrueSpan prompt enforcing <= 16 spans/SB and 1:1 SB.spans indexing."""
    steps_block = "\n".join(active_steps) if active_steps else "(none)"
    spans_block = render_spans_for_prompt(window_spans)
    facet_hint = f" Existing facets: {list(existing_facets)}." if existing_facets else ""
    num_rule = (
        "STRICTLY FORBID raw decimal metrics, commit SHAs, line numbers, latencies/sizes, "
        "currency, percentages, 5+ digit counts, and calendar dates/4-digit years in `text`!"
        if profile == "work"
        else "STRICTLY FORBID currency amounts, clock times, percentages, 4-digit years or "
        "calendar dates, and 5+ digit numbers in `text`!"
    )
    return (
        f"You are the v4.1 Exact Atomic TrueSpan Semantic Compiler "
        f"(`compile_profile={profile}`).\n\n"
        "## CRITICAL FIRST PRINCIPLE: `SB.spans` IS A 1:1 EXACT TRUESPAN POINTER!\n"
        "1. **Self-Contained Atomic Evidence (`2..12` spans per SB, "
        "HARD CEILING `<= 16` spans per SB)**:\n"
        "   - Split multi-phase investigations into sequential atomic `B<j>` blocks "
        "linked via `after`/`updates`.\n"
        "   - Bind decisive assistant empirical outcome sub-spans alongside user triggers.\n"
        "2. **Abolish the Unaccounted Black Hole (`>= 90%` Substantive User Accounting "
        "via `B<j>` or `NOOP`)**.\n"
        "3. **Discriminative Summary (`text`, Preserve Exact Identifiers, "
        "ZERO Forbidden Numbers)**:\n"
        f"   - {num_rule}\n"
        "4. **Governance Edges (`updates`, `after`, `forgets`) & Grounded Cohort "
        f"Facets (`facets`)**.{facet_hint}\n\n"
        "## Required Output Format (Exact 1-to-1 ID Bijection)\n"
        "ANALYSIS:\n"
        "M1.1, M2.2 -> B1 | user trigger + decisive assistant outcome span\n"
        "M3.1 -> NOOP | bare ack with zero new state\n\n"
        "JSON:\n"
        "[\n"
        '  {"id": "B1", "text": "...", "standing": false, "facets": [], '
        '"after": [], "updates": [], "forgets": []}\n'
        "]\n\n"
        "## ACTIVE_STEPS:\n"
        f"{steps_block}\n\n"
        "## WINDOW_SPANS:\n"
        f"{spans_block}\n"
    )
