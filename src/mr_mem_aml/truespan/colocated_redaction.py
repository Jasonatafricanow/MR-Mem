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

_ASCII_IDENT_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/@-]{2,}")
_CLAUSE_SPLIT_RE = re.compile(r"[\s，。；：、？\uff01,.;:()（）【】\[\]「」『』“”\"'<>]+")
_EDGE_PARTICLES = "为叫是的了与和及在于把将对给从到中上下这那某名号称改设作留存记暂"

_GENERIC_STOPWORDS: frozenset[str] = frozenset(
    {
        "临时", "备忘", "临时备忘", "记录", "临时记录", "旧版", "旧的", "历史",
        "先前", "之前", "已经", "已暂存", "暂存", "删除", "遗忘", "清除",
        "作废", "抹掉", "用户", "助手", "合作方", "我们", "你们", "他们",
        "这个", "那个", "这些", "那些", "一条", "两条", "几条", "还有",
        "另外", "以及", "或者", "并且", "因为", "所以", "如果", "需要",
        "要求", "确认", "以后", "不再", "保留", "规则", "规则名", "账号",
        "测试账号", "域名", "调试域名", "暗语", "联络暗语", "小区", "口号",
        "活动口号", "名称", "名字", "内容", "信息", "配置", "参数", "方案",
        "项目", "问题",
        "the", "and", "for", "with", "from", "that", "this", "old", "temp",
        "test", "user", "note", "record", "item",
    }
)


_SHORT_NUMERIC_FRAG_RE = re.compile(r"^[\d.,:%+-]+$")


def _is_ascii_word_char(ch: str) -> bool:
    return ch.isascii() and (ch.isalnum() or ch in "._-")


def _strip_edge_particles(text: str) -> str:
    s = text.strip()
    while s and s[0] in _EDGE_PARTICLES:
        s = s[1:].strip()
    while s and s[-1] in _EDGE_PARTICLES:
        s = s[:-1].strip()
    return s


def _maximal_common_substrings(span_text: str, ref_text: str, *, min_len: int = 2) -> list[str]:
    """Return maximal contiguous substrings shared by ``span_text`` and ``ref_text`` within clauses."""
    if not span_text or not ref_text:
        return []
    found: set[str] = set()
    ref_clauses = [c for c in _CLAUSE_SPLIT_RE.split(ref_text) if len(c) >= min_len]
    sp_clauses = [c for c in _CLAUSE_SPLIT_RE.split(span_text) if len(c) >= min_len]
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
                            found.add(sc[i - length : i])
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
    for tok in _ASCII_IDENT_RE.findall(active_protected_text):
        if tok.lower() in _GENERIC_STOPWORDS:
            continue
        intervals.extend(_find_occurrences(span_text, tok))
    for sub in _maximal_common_substrings(span_text, active_protected_text, min_len=2):
        cleaned = _strip_edge_particles(sub)
        if len(cleaned) < 2 or cleaned in _GENERIC_STOPWORDS or cleaned.lower() in _GENERIC_STOPWORDS:
            continue
        if cleaned.isascii():
            if len(cleaned) < 3 or not _find_occurrences(active_protected_text, cleaned):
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

    # 1. Exact ASCII/mixed technical identifiers (usernames, domains, rule IDs, slugs)
    for tok in _ASCII_IDENT_RE.findall(forgotten_source_text):
        tl = tok.lower()
        if tl in _GENERIC_STOPWORDS or _find_occurrences(active_lower, tl):
            continue
        if _find_occurrences(span_text, tok):
            candidates.append(tok)

    # 2. Maximal shared CJK / mixed-script phrases unique to the forgotten target
    for sub in _maximal_common_substrings(span_text, forgotten_source_text, min_len=2):
        cleaned = _strip_edge_particles(sub)
        if len(cleaned) < 2:
            continue
        if cleaned.isascii() and len(cleaned) < 3:
            continue
        if _SHORT_NUMERIC_FRAG_RE.fullmatch(cleaned) and (
            len(cleaned) < 4 or cleaned.startswith(".") or cleaned.endswith(".")
        ):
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
        for sid in fb_sids:
            sp_ref = store.span_by_id.get(sid)
            if sp_ref is not None:
                fb_turns.add((sp_ref.session_id, sp_ref.msg_idx))
        for sp in store.spans:
            if sp.span_id in store.sealed_span_ids:
                continue
            if sp.span_id not in active_by_span:
                continue
            is_colocated = (
                sp.span_id in fb_sids
                or (sp.session_id, sp.msg_idx) in fb_turns
                or (sp.role == "assistant" and (sp.session_id, sp.msg_idx - 1) in fb_turns)
                or (sp.role == "user" and (sp.session_id, sp.msg_idx + 1) in fb_turns)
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
            sealed_fb_spans = [
                store.span_by_id[fsid]
                for fsid in fb.spans
                if fsid in store.sealed_span_ids and fsid in store.span_by_id
            ]
            has_non_assistant_src = bool(fb.text) or any(
                fsp.role != "assistant" for fsp in sealed_fb_spans
            )
            for fsp in sealed_fb_spans:
                if (
                    fsp.role == "assistant"
                    and sp.role == "user"
                    and sp.span_id not in fb.spans
                    and has_non_assistant_src
                ):
                    continue
                f_parts.append(fsp.full_text)
        forgotten_src = "\n".join(f_parts)
        masked = _mask_span_text(sp.full_text, forgotten_src, active_protected)
        if masked != sp.full_text:
            redacted_cache[sid] = masked

    if not redacted_cache:
        return lambda sp: sp.full_text

    return lambda sp: redacted_cache.get(sp.span_id, sp.full_text)


def build_forgets_text_redactor(store: Any) -> Callable[[str], str]:
    """Return a fast text-level redactor masking forgotten-only entity phrases with `[REDACTED]`.

    Used by derived tree summaries, scars, and SOPs (whereas `build_colocated_span_redactor`
    operates on `Span` objects). Zero overhead when the store has no archived `forgets` targets.
    """
    forgotten_pairs: list[tuple[Any, Any]] = []
    seen_pairs: set[tuple[str, str]] = set()
    for blk in store.blocks:
        for tid in getattr(blk, "forgets", ()):
            if tid in store.block_by_id:
                tb = store.block_by_id[tid]
                if tb.lifecycle == "archived" and (tid, blk.global_id) not in seen_pairs:
                    seen_pairs.add((tid, blk.global_id))
                    forgotten_pairs.append((tb, blk))

    if not forgotten_pairs:
        return lambda txt: txt

    f_parts: list[str] = []
    explicit_terms: list[str] = []
    seen_fids: set[str] = set()
    for fb, cmd_blk in forgotten_pairs:
        fb_chunks: list[str] = []
        if fb.text:
            fb_chunks.append(fb.text)
        for fsid in fb.spans:
            if fsid in store.sealed_span_ids and fsid in store.span_by_id:
                txt = store.span_by_id[fsid].full_text
                if txt:
                    fb_chunks.append(txt)
        fb_src = "\n".join(fb_chunks)
        if fb.global_id not in seen_fids:
            seen_fids.add(fb.global_id)
            if fb_src:
                f_parts.append(fb_src)

        cmd_chunks: list[str] = []
        if cmd_blk.text:
            cmd_chunks.append(cmd_blk.text)
        for csid in cmd_blk.spans:
            sp = store.span_by_id.get(csid)
            if sp is not None and sp.full_text:
                cmd_chunks.append(sp.full_text)
        cmd_src = "\n".join(cmd_chunks)
        if fb_src and cmd_src:
            explicit_terms.extend(_extract_forgotten_terms(fb_src, cmd_src, ""))

    forgotten_src = "\n".join(f_parts)
    explicit_src = "\n".join(sorted(set(explicit_terms), key=lambda x: (-len(x), x)))
    if not forgotten_src.strip() and not explicit_src.strip():
        return lambda txt: txt

    active_protected = "\n".join(
        f"{b.text} {' '.join(b.facets)}"
        for b in store.blocks
        if b.lifecycle == "active" and not b.forgets
    )
    standing_protected = "\n".join(
        f"{b.text} {' '.join(b.facets)}"
        for b in store.blocks
        if b.lifecycle == "active" and b.standing and not b.forgets
    )

    def _redact(text: str) -> str:
        if not text:
            return text
        out = text
        if explicit_src:
            out = _mask_span_text(out, explicit_src, standing_protected)
        if forgotten_src:
            out = _mask_span_text(out, forgotten_src, active_protected)
        return out

    return _redact
