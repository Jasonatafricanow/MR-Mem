"""Readout-time local redaction for unsealed spans co-located with forgotten targets.

When a single raw user turn or assistant confirmation span references two distinct
entities (one subsequently archived via ``forgets`` and a sibling still bound by an
active semantic block), ``TrueSpanStore`` keeps the shared span unsealed so the
active sibling retains verbatim provenance. This module masks only forgotten-only
entity phrases in the readout copy of such co-located spans with ``[REDACTED]``,
leaving raw storage, ``segmenter.py`` boundaries, and active sibling text untouched.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

_ASCII_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/@-]{2,}")
_ENGLISH_PROPER_PHRASE_RE = re.compile(
    r"\b[A-Z][a-zA-Z0-9'-]+(?:\s+(?:(?:of|the|and|for|in|on|at|to|de|la|du|van|von)\s+)?[A-Z][a-zA-Z0-9'-]+)+\b"
)
_CJK_CHAR_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u3040-\u30ff\uac00-\ud7af]")
_CLAUSE_SPLIT_RE = re.compile(r"[\s，。；：、？\uff01,.;:()（）【】\[\]「」『』“”\"'<>]+")
_EDGE_PARTICLES = "为叫是的了与和及在于把将对给从到中上下这那某名号称改设作留存记暂"

_GENERIC_STOPWORDS: frozenset[str] = frozenset(
    {
        "临时",
        "备忘",
        "临时备忘",
        "记录",
        "临时记录",
        "旧版",
        "旧的",
        "历史",
        "先前",
        "之前",
        "已经",
        "已暂存",
        "暂存",
        "删除",
        "遗忘",
        "清除",
        "作废",
        "抹掉",
        "用户",
        "助手",
        "合作方",
        "我们",
        "你们",
        "他们",
        "这个",
        "那个",
        "这些",
        "那些",
        "一条",
        "两条",
        "几条",
        "还有",
        "另外",
        "以及",
        "或者",
        "并且",
        "因为",
        "所以",
        "如果",
        "需要",
        "要求",
        "确认",
        "以后",
        "不再",
        "保留",
        "规则",
        "账号",
        "域名",
        "名称",
        "名字",
        "内容",
        "信息",
        "配置",
        "参数",
        "方案",
        "项目",
        "问题",
        "the",
        "and",
        "for",
        "with",
        "from",
        "that",
        "this",
        "old",
        "temp",
        "test",
        "user",
        "note",
        "record",
        "item",
    }
)

_PROPER_PHRASE_LEADING_STOP: frozenset[str] = frozenset(
    {"user", "assistant", "system", "the", "this", "that", "please", "remember", "forget"}
)


def _is_ascii_word_char(ch: str) -> bool:
    return ch.isascii() and (ch.isalnum() or ch in "._-")


def _contains_cjk(text: str) -> bool:
    return bool(_CJK_CHAR_RE.search(text))


def _cjk_char_count(text: str) -> int:
    return len(_CJK_CHAR_RE.findall(text))


def _is_technical_ascii_identifier(tok: str) -> bool:
    """Return True only for structured/technical ASCII identifiers, never plain English words.

    Matches tokens such as ``api_v1``, ``PHANTOM_VAULT_991``, ``user@host.com``,
    ``secret.example.com``, ``rule-42``, ``v2.1``, ``CamelCaseId``, or ``ALLCAPS`` (>=3).
    Rejects ordinary lowercase/TitleCase English words like ``you``, ``but``, ``drums``,
    ``practice``, ``User``, or sentence-ending punctuation like ``practice.``.
    """
    cleaned = tok.rstrip(".,;:!?")
    if len(cleaned) < 3 or not cleaned.isascii():
        return False
    if cleaned.lower() in _GENERIC_STOPWORDS:
        return False
    # Structured punctuation or digits inside the identifier (excluding trailing sentence dot)
    if any(ch.isdigit() or ch in "_:/@-" for ch in cleaned):
        return True
    if "." in cleaned and not cleaned.startswith(".") and not cleaned.endswith("."):
        return True
    # Pure alphabetic: accept only ALL_CAPS (>=3) or internal CamelCase (e.g. TrueSpan, MyApp)
    if cleaned.isalpha():
        if cleaned.isupper() and len(cleaned) >= 3:
            return True
        if any(ch.isupper() for ch in cleaned[1:]) and any(ch.islower() for ch in cleaned):
            return True
    return False


def _extract_technical_identifiers(text: str) -> list[str]:
    out: list[str] = []
    for raw in _ASCII_TOKEN_RE.findall(text):
        cleaned = raw.rstrip(".,;:!?")
        if _is_technical_ascii_identifier(cleaned):
            out.append(cleaned)
    return out


def _extract_proper_noun_phrases(text: str) -> list[str]:
    out: list[str] = []
    for phrase in _ENGLISH_PROPER_PHRASE_RE.findall(text):
        words = phrase.split()
        if len(words) < 2:
            continue
        if words[0].lower() in _PROPER_PHRASE_LEADING_STOP:
            continue
        out.append(phrase)
    return out


def _strip_edge_particles(text: str) -> str:
    s = text.strip()
    while s and s[0] in _EDGE_PARTICLES:
        s = s[1:].strip()
    while s and s[-1] in _EDGE_PARTICLES:
        s = s[:-1].strip()
    return s


def _maximal_common_substrings(span_text: str, ref_text: str, *, min_len: int = 2) -> list[str]:
    """Return maximal contiguous CJK/mixed substrings shared by ``span_text`` and ``ref_text``.

    Pure-ASCII clauses are skipped because character-level DP on space-delimited Latin text
    produces meaningless fragments (e.g. ``tion``, ``ing``, ``but``, ``you``).
    """
    if not span_text or not ref_text:
        return []
    found: set[str] = set()
    ref_clauses = [
        c for c in _CLAUSE_SPLIT_RE.split(ref_text) if len(c) >= min_len and _contains_cjk(c)
    ]
    if not ref_clauses:
        return []
    sp_clauses = [
        c for c in _CLAUSE_SPLIT_RE.split(span_text) if len(c) >= min_len and _contains_cjk(c)
    ]
    if not sp_clauses:
        return []
    for sc in sp_clauses:
        n = len(sc)
        for rc in ref_clauses:
            m = len(rc)
            prev = [0] * (m + 1)
            for i in range(1, n + 1):
                cur = [0] * (m + 1)
                ch = sc[i - 1]
                for j in range(1, m + 1):
                    if ch == rc[j - 1]:
                        length = prev[j - 1] + 1
                        cur[j] = length
                        is_end = (i == n) or (j == m) or (sc[i] != rc[j])
                        if is_end and length >= min_len:
                            sub = sc[i - length : i]
                            if _cjk_char_count(sub) >= 2 or (
                                _contains_cjk(sub) and any(c.isdigit() for c in sub)
                            ):
                                found.add(sub)
                prev = cur
    return sorted(found, key=len, reverse=True)


def _find_occurrences(text: str, term: str) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    if not term:
        return out
    is_ascii = term.isascii()
    start = 0
    tlen = len(term)
    while True:
        idx = text.find(term, start)
        if idx < 0:
            break
        end = idx + tlen
        if is_ascii:
            left_ok = idx == 0 or not _is_ascii_word_char(text[idx - 1])
            right_ok = end == len(text) or not _is_ascii_word_char(text[end])
            if not (left_ok and right_ok):
                start = idx + 1
                continue
        out.append((idx, end))
        start = end
    return out


def _overlaps_any(iv: tuple[int, int], protected: list[tuple[int, int]]) -> bool:
    s, e = iv
    for ps, pe in protected:
        if s < pe and ps < e:
            return True
    return False


def _extract_protected_intervals(span_text: str, active_protected_text: str) -> list[tuple[int, int]]:
    intervals: list[tuple[int, int]] = []
    if not active_protected_text:
        return intervals
    for tok in _extract_technical_identifiers(active_protected_text):
        intervals.extend(_find_occurrences(span_text, tok))
    for phrase in _extract_proper_noun_phrases(active_protected_text):
        intervals.extend(_find_occurrences(span_text, phrase))
    for sub in _maximal_common_substrings(span_text, active_protected_text, min_len=2):
        cleaned = _strip_edge_particles(sub)
        if len(cleaned) < 2 or cleaned in _GENERIC_STOPWORDS or cleaned.lower() in _GENERIC_STOPWORDS:
            continue
        if not _contains_cjk(cleaned):
            continue
        intervals.extend(_find_occurrences(span_text, cleaned))
    return intervals


def _extract_forgotten_terms(
    span_text: str,
    forgotten_source_text: str,
    active_protected_text: str,
) -> list[str]:
    candidates: list[str] = []
    active_lower = active_protected_text.lower()

    # 1. Exact ASCII/mixed technical identifiers (usernames, domains, rule IDs, slugs, CamelCase/ALLCAPS)
    for tok in _extract_technical_identifiers(forgotten_source_text):
        tl = tok.lower()
        if tl in _GENERIC_STOPWORDS or _find_occurrences(active_lower, tl):
            continue
        if _find_occurrences(span_text, tok):
            candidates.append(tok)

    # 2. Multi-word capitalized Latin proper noun phrases unique to the forgotten target
    for phrase in _extract_proper_noun_phrases(forgotten_source_text):
        pl = phrase.lower()
        if _find_occurrences(active_lower, pl):
            continue
        if _find_occurrences(span_text, phrase):
            candidates.append(phrase)

    # 3. Maximal shared CJK / mixed-script phrases unique to the forgotten target
    for sub in _maximal_common_substrings(span_text, forgotten_source_text, min_len=2):
        cleaned = _strip_edge_particles(sub)
        if len(cleaned) < 2 or not _contains_cjk(cleaned):
            continue
        if _cjk_char_count(cleaned) < 2 and not any(ch.isdigit() for ch in cleaned):
            continue
        if cleaned in _GENERIC_STOPWORDS or cleaned.lower() in _GENERIC_STOPWORDS:
            continue
        if _find_occurrences(active_protected_text, cleaned) or _find_occurrences(
            active_lower, cleaned.lower()
        ):
            continue
        candidates.append(cleaned)

    # Deduplicate preserving longest-first priority
    uniq = sorted(set(candidates), key=lambda x: (-len(x), x))
    return uniq


def _mask_span_text(
    span_text: str,
    forgotten_source_text: str,
    active_protected_text: str,
) -> str:
    terms = _extract_forgotten_terms(span_text, forgotten_source_text, active_protected_text)
    if not terms:
        return span_text
    protected = _extract_protected_intervals(span_text, active_protected_text)
    mask_intervals: list[tuple[int, int]] = []
    for term in terms:
        for iv in _find_occurrences(span_text, term):
            if _overlaps_any(iv, protected):
                continue
            if _overlaps_any(iv, mask_intervals):
                continue
            mask_intervals.append(iv)
    if not mask_intervals:
        return span_text
    mask_intervals.sort()
    pieces: list[str] = []
    cursor = 0
    for s, e in mask_intervals:
        if s > cursor:
            pieces.append(span_text[cursor:s])
        if not pieces or pieces[-1] != "[REDACTED]":
            pieces.append("[REDACTED]")
        cursor = e
    if cursor < len(span_text):
        pieces.append(span_text[cursor:])
    return "".join(pieces)


def build_colocated_span_redactor(store: Any) -> Callable[[Any], str]:
    """Return a fast readout-time text redactor for unsealed spans co-located with forgets targets.

    Returns an identity accessor (``lambda sp: sp.full_text``) with zero overhead when the store
    contains no archived ``forgets`` target blocks or no co-located active spans.
    """
    forgotten_ids: list[str] = []
    seen_fids: set[str] = set()
    for blk in store.blocks:
        for tid in getattr(blk, "forgets", ()):
            if tid in store.block_by_id and tid not in seen_fids:
                tb = store.block_by_id[tid]
                if tb.lifecycle == "archived":
                    seen_fids.add(tid)
                    forgotten_ids.append(tid)

    if not forgotten_ids:
        return lambda sp: sp.full_text

    active_by_span: dict[str, list[Any]] = {}
    for blk in store.blocks:
        if blk.lifecycle == "active":
            for sid in blk.spans:
                active_by_span.setdefault(sid, []).append(blk)

    if not active_by_span:
        return lambda sp: sp.full_text

    # Map each unsealed co-located span_id -> list of archived forgotten target blocks sharing its turn
    colocated_forgotten_by_span: dict[str, list[Any]] = {}
    for fid in forgotten_ids:
        fb = store.block_by_id[fid]
        fb_sids = set(fb.spans)
        fb_turns: set[tuple[str, int]] = set()
        fb_turn_roles: set[tuple[str, int, str]] = set()
        for sid in fb_sids:
            sp_ref = store.span_by_id.get(sid)
            if sp_ref is not None:
                fb_turns.add((sp_ref.session_id, sp_ref.msg_idx))
                fb_turn_roles.add((sp_ref.session_id, sp_ref.msg_idx, sp_ref.role))
        for sp in store.spans:
            if sp.span_id in store.sealed_span_ids:
                continue
            if sp.span_id not in active_by_span:
                continue
            is_colocated = (
                sp.span_id in fb_sids
                or (sp.session_id, sp.msg_idx) in fb_turns
                or (sp.role == "assistant" and (sp.session_id, sp.msg_idx - 1, "user") in fb_turn_roles)
                or (sp.role == "user" and (sp.session_id, sp.msg_idx + 1, "assistant") in fb_turn_roles)
            )
            if is_colocated:
                colocated_forgotten_by_span.setdefault(sp.span_id, []).append(fb)

    if not colocated_forgotten_by_span:
        return lambda sp: sp.full_text

    redacted_cache: dict[str, str] = {}
    for sid, fblocks in colocated_forgotten_by_span.items():
        sp = store.span_by_id.get(sid)
        if sp is None:
            continue
        active_siblings = active_by_span.get(sid, ())
        active_protected = "\n".join(
            f"{ab.text} {' '.join(getattr(ab, 'facets', ()))}" for ab in active_siblings
        )
        f_parts: list[str] = []
        for fb in fblocks:
            if fb.text:
                f_parts.append(fb.text)
            for fsid in fb.spans:
                if fsid in store.sealed_span_ids and fsid in store.span_by_id:
                    f_parts.append(store.span_by_id[fsid].full_text)
        forgotten_src = "\n".join(f_parts)
        masked = _mask_span_text(sp.full_text, forgotten_src, active_protected)
        if masked != sp.full_text:
            redacted_cache[sid] = masked

    if not redacted_cache:
        return lambda sp: sp.full_text

    return lambda sp: redacted_cache.get(sp.span_id, sp.full_text)
