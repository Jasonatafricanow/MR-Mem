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
from collections.abc import Callable, Sequence
from typing import Any

from .contract import en_light_stem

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

_FORGET_PREFIX_STRIP_RE = re.compile(
    r"^\s*(?:(?:\[FORGET\]\s*)?(?:the\s+)?(?:user|person)\s+"
    r"(?:explicitly\s+)?(?:requests?|asks?|asked|instructs?|instructed|wants?|wanted)\s+"
    r"(?:(?:the\s+)?assistant\s+to\s+)?"
    r"(?:forgetting|forget|erase|delete|remove|drop|retract)\s+"
    r"(?:the\s+(?:detail|preference|fact|memory|info|information|note|record)\s+(?:about|that)\s+)?"
    r"(?:(?:that|about)\s+)?(?:(?:they|he|she|i|me|my|their|his|her)\s+)?|"
    r"(?:please\s+|kindly\s+|can\s+you\s+|could\s+you\s+)?"
    r"(?:forget|erase|delete|remove|drop|retract|stop\s+remembering)\s+"
    r"(?:the\s+(?:detail|preference|fact|memory|info|information|note|record)\s+(?:about|that)\s+)?"
    r"(?:(?:that|about)\s+)?(?:(?:i|me|my|we|our)\s+)?|"
    r"(?:请|麻烦|帮忙)?(?:立刻|彻底|永久)?(?:忘掉|忘记|遗忘|删除|删掉|抹除|抹掉|清除|不再记住)"
    r"(?:之前|此前|先前)?(?:关于|有关)?(?:我|本人|用户)?(?:有|的)?)",
    re.IGNORECASE,
)
_FORGET_SUFFIX_STRIP_RE = re.compile(
    r"(?:,?\s+and\s+(?:the\s+)?assistant\s+(?:confirms?|agrees?|acknowledges?)\.?|\s*[。.]\s*)$",
    re.IGNORECASE,
)
_EN_WORD_RE = re.compile(r"\b[A-Za-z][A-Za-z'-]{2,}\b")
_CLAUSE_SEP_RE = re.compile(r"([,;；，。！？!?]+|\n)")
_JSON_KV_LINE_RE = re.compile(r'^(\s*"[^"]+"\s*:\s*")([^"]*)(".*)$')

_PARTIAL_FORGET_EN_STOPWORDS: frozenset[str] = frozenset(
    {
        "about", "after", "again", "against", "almost", "also", "always", "among", "another",
        "around", "asked", "assistant", "avoid", "back", "became", "because", "become", "been",
        "before", "being", "between", "both", "came", "come", "confirm", "confirmed", "confirms",
        "conscious", "could", "daily", "delete", "deleted", "detail", "details", "does", "doing",
        "done", "down", "during", "each", "earlier", "enjoy", "enjoyed", "enjoying", "enjoys",
        "erase", "erased", "even", "evening", "ever", "every", "everything", "fact", "family",
        "feel", "feeling", "feelings", "feels", "felt", "find", "first", "forget", "forgetting",
        "forgot", "forgotten", "friend", "friends", "from", "front", "general", "getting", "give",
        "going", "good", "great", "habit", "habits", "have", "having", "help", "here", "high",
        "hobby", "home", "info", "information", "instruct", "instructed", "instructs", "into",
        "just", "keep", "kept", "kind", "know", "last", "later", "life", "like", "liked", "likes",
        "little", "live", "lived", "living", "long", "look", "looking", "made", "make", "making",
        "many", "maybe", "memory", "mention", "mentioned", "might", "minor", "more", "morning",
        "most", "much", "must", "need", "never", "next", "night", "note", "noted", "often",
        "only", "other", "others", "over", "part", "past", "people", "person", "personal",
        "play", "played", "playing", "plays", "please", "prefer", "preference", "preferences",
        "preferred", "previous", "prior", "public", "really", "record", "remember", "remove",
        "removed", "request", "requested", "requests", "retract", "retracted", "said", "same",
        "school", "self", "self-conscious", "setting", "settings", "several", "share", "shared",
        "short", "should", "since", "slight", "slightly", "small", "social", "some", "something",
        "sometimes", "speak", "speaking", "spoken", "still", "stop", "such", "sure", "take",
        "taking", "talk", "talking", "tell", "tend", "than", "that", "their", "them", "then",
        "there", "these", "they", "thing", "things", "think", "this", "those", "though", "through",
        "time", "times", "told", "topic", "tried", "trying", "under", "until", "used", "user",
        "using", "usually", "very", "visit", "visited", "visiting", "visits", "want", "wanted",
        "wants", "watch", "watching", "week",
        "weekend", "weekly", "well", "were", "what", "when", "where", "which", "while", "with",
        "within", "without", "work", "working", "would", "write", "writing", "year", "years",
        "your",
    }
)


def _strip_forget_directive_prefix(text: str) -> str:
    s = (text or "").strip()
    if not s:
        return ""
    s = _FORGET_SUFFIX_STRIP_RE.sub("", s).strip()
    for _ in range(2):
        nxt = _FORGET_PREFIX_STRIP_RE.sub("", s).strip()
        if nxt == s:
            break
        s = nxt
    return s.strip(" .,:;。，：；\"'")


def _en_content_stem(word: str) -> str:
    low = word.lower().strip("'-")
    if len(low) < 4 or low in _PARTIAL_FORGET_EN_STOPWORDS:
        return ""
    if "-" in low:
        parts = [p for p in low.split("-") if p]
        if all(p in _PARTIAL_FORGET_EN_STOPWORDS for p in parts):
            return ""
        return low
    st = en_light_stem(low) if low.isalpha() else low
    cand = st or low
    if len(cand) < 4 or cand in _PARTIAL_FORGET_EN_STOPWORDS:
        return ""
    return cand


def _split_object_head_clause(clause: str) -> str:
    """Return the primary forgotten-object head before a situational modifier (`during`/`when`/`while`)."""
    low = clause.lower()
    cut = len(clause)
    for sep in (" during ", " when ", " while "):
        idx = low.find(sep)
        if 0 < idx < cut:
            cut = idx
    return clause[:cut].strip()


def _build_partial_forget_spec(
    forget_blocks: Sequence[Any], store: Any
) -> tuple[str, set[str], set[tuple[str, str]], set[str]]:
    """Extract `(object_src, object_en_stems, object_en_bigrams, head_en_stems)` from narrow forget directives."""
    obj_clauses: list[str] = []
    for fb in forget_blocks:
        if getattr(fb, "text", ""):
            c = _strip_forget_directive_prefix(fb.text)
            if c:
                obj_clauses.append(c)
        for sid in getattr(fb, "spans", ()):
            sp = store.span_by_id.get(sid)
            if sp is not None and sp.role != "assistant":
                c = _strip_forget_directive_prefix(sp.full_text)
                if c:
                    obj_clauses.append(c)
    obj_src = "\n".join(obj_clauses)
    en_stems: set[str] = set()
    head_stems: set[str] = set()
    en_bigrams: set[tuple[str, str]] = set()
    for clause in obj_clauses:
        words = _EN_WORD_RE.findall(clause)
        low_words = [w.lower().strip("'-") for w in words]
        for w in words:
            st = _en_content_stem(w)
            if st:
                en_stems.add(st)
        head_clause = _split_object_head_clause(clause)
        for w in _EN_WORD_RE.findall(head_clause):
            st = _en_content_stem(w)
            if st:
                head_stems.add(st)
        for i in range(len(low_words) - 1):
            w1, w2 = low_words[i], low_words[i + 1]
            st1, st2 = _en_content_stem(w1), _en_content_stem(w2)
            if st2 and (st1 or w1 in {"slight", "mild", "severe", "chronic", "minor", "heavy"}):
                en_bigrams.add((w1, st2))
            elif st1 and st2:
                en_bigrams.add((st1, st2))
    return obj_src, en_stems, en_bigrams, (head_stems or set(en_stems))


def _redact_partial_forget_text(
    text: str,
    spec: tuple[str, set[str], set[tuple[str, str]], set[str]] | tuple[str, set[str], set[tuple[str, str]]],
) -> str:
    """Surgically redact narrow forgotten sub-attributes from an active multi-attribute standing SB."""
    if not text:
        return text
    if len(spec) == 4:
        obj_src, en_stems, en_bigrams, head_stems = spec
    else:
        obj_src, en_stems, en_bigrams = spec
        head_stems = en_stems
    # 1. Mask technical ASCII IDs, proper noun phrases, and CJK phrases from the forget object clause
    out = _mask_span_text(text, obj_src, "") if obj_src else text
    if not en_stems:
        return out

    # Compute per-stem clause prevalence to guard against redacting pervasive persona words;
    # prefer primary forgotten-object head stems (excluding situational `during/when/while` context)
    # for standalone inline masking while retaining full `en_stems` for multi-stem clause matches.
    lines = out.splitlines()
    stem_line_hits: dict[str, int] = {}
    for ln in lines:
        ln_stems = {st for w in _EN_WORD_RE.findall(ln) if (st := _en_content_stem(w))}
        for st in ln_stems & en_stems:
            stem_line_hits[st] = stem_line_hits.get(st, 0) + 1
    inline_pool = head_stems if head_stems else en_stems
    distinctive_stems = {
        st
        for st in inline_pool
        if (len(inline_pool) == 1 or len(st) >= 5)
        and (len(lines) <= 2 or stem_line_hits.get(st, 0) <= 2)
    }

    def _mask_prose_segment(seg: str) -> str:
        # Check clause-level multi-stem hits ONLY for subordinate clauses inside multi-clause
        # segments; never wipe an entire single-clause SB.text trunk (>60% of the full segment).
        parts = _CLAUSE_SEP_RE.split(seg)
        non_empty_clauses = sum(1 for i, p in enumerate(parts) if i % 2 == 0 and p.strip())
        seg_len = len(seg.strip())
        rebuilt: list[str] = []
        for idx_p, part in enumerate(parts):
            if idx_p % 2 == 1 or not part.strip():
                rebuilt.append(part)
                continue
            words_with_pos = [(m.start(), m.end(), m.group(0)) for m in _EN_WORD_RE.finditer(part)]
            part_stems = {st for _, _, w in words_with_pos if (st := _en_content_stem(w))}
            shared = part_stems & en_stems
            part_len = len(part.strip())
            if (
                len(shared) >= 2
                and part_len <= 160
                and non_empty_clauses > 1
                and part_len <= 0.60 * seg_len
            ):
                lead = part[: len(part) - len(part.lstrip())]
                trail = part[len(part.rstrip()) :]
                rebuilt.append(f"{lead}[REDACTED]{trail}")
                continue
            # Inline bigram or distinctive single-stem masking (preserves surrounding attributes!)
            intervals: list[tuple[int, int]] = []
            for wi, (ws, we, w) in enumerate(words_with_pos):
                st = _en_content_stem(w)
                if not st:
                    continue
                ms, me = ws, we
                matched = st in distinctive_stems
                if wi > 0:
                    ps, _, pw = words_with_pos[wi - 1]
                    pl = pw.lower().strip("'-")
                    pst = _en_content_stem(pw)
                    if (pl, st) in en_bigrams or (pst and (pst, st) in en_bigrams):
                        ms = ps
                        matched = True
                if not matched:
                    continue
                if wi + 1 < len(words_with_pos):
                    _, ne, nw = words_with_pos[wi + 1]
                    nst = _en_content_stem(nw)
                    if nst and (
                        (w.lower().strip("'-"), nst) in en_bigrams or (st, nst) in en_bigrams
                    ):
                        me = ne
                intervals.append((ms, me))
            if not intervals:
                rebuilt.append(part)
                continue
            intervals.sort()
            merged: list[tuple[int, int]] = []
            for s_i, e_i in intervals:
                if merged and s_i <= merged[-1][1]:
                    merged[-1] = (merged[-1][0], max(merged[-1][1], e_i))
                else:
                    merged.append((s_i, e_i))
            chunks: list[str] = []
            cur = 0
            for s_i, e_i in merged:
                if s_i > cur:
                    chunks.append(part[cur:s_i])
                if not chunks or chunks[-1] != "[REDACTED]":
                    chunks.append("[REDACTED]")
                cur = e_i
            if cur < len(part):
                chunks.append(part[cur:])
            rebuilt.append("".join(chunks))
        return "".join(rebuilt)

    out_lines: list[str] = []
    for ln in out.splitlines():
        m_kv = _JSON_KV_LINE_RE.match(ln)
        if m_kv:
            prefix, val, suffix = m_kv.group(1), m_kv.group(2), m_kv.group(3)
            val_stems = {st for w in _EN_WORD_RE.findall(val) if (st := _en_content_stem(w))}
            if len(val_stems & en_stems) >= 2:
                out_lines.append(f"{prefix}[REDACTED]{suffix}")
            else:
                out_lines.append(f"{prefix}{_mask_prose_segment(val)}{suffix}")
        else:
            out_lines.append(_mask_prose_segment(ln))
    return "\n".join(out_lines)


def build_partial_forget_redactors(
    store: Any,
) -> tuple[Callable[[Any], str], Callable[[Any, str], str]]:
    """Build readout-time `(redact_span_fn, redact_sb_text_fn)` for active SBs targeted by narrow `forgets`."""
    fblocks_by_active_gid: dict[str, list[Any]] = {}
    for blk in store.blocks:
        for tid in getattr(blk, "forgets", ()):
            if tid == blk.global_id:
                continue
            tb = store.block_by_id.get(tid)
            if tb is not None and tb.lifecycle == "active":
                bucket = fblocks_by_active_gid.setdefault(tid, [])
                if blk not in bucket:
                    bucket.append(blk)
    if not fblocks_by_active_gid:
        return (lambda sp: sp.full_text), (lambda _blk, txt: txt)

    cache_sig = (
        len(store.blocks),
        len(store.spans),
        tuple(
            (gid, tuple(fb.global_id for fb in fbs))
            for gid, fbs in sorted(fblocks_by_active_gid.items())
        ),
    )
    cached = getattr(store, "_partial_forget_redactor_cache", None)
    if cached is not None and cached[0] == cache_sig:
        sp_map_c, sb_specs_c = cached[1], cached[2]
        return (
            lambda sp: sp_map_c.get(sp.span_id, sp.full_text),
            lambda blk, txt: _redact_partial_forget_text(txt, sb_specs_c[blk.global_id])
            if blk.global_id in sb_specs_c
            else txt,
        )

    specs_by_gid = {
        gid: _build_partial_forget_spec(fbs, store)
        for gid, fbs in fblocks_by_active_gid.items()
    }
    fblocks_by_sid: dict[str, list[Any]] = {}
    for gid, fbs in fblocks_by_active_gid.items():
        tb = store.block_by_id[gid]
        for sid in tb.spans:
            if sid in store.sealed_span_ids:
                continue
            bucket = fblocks_by_sid.setdefault(sid, [])
            for fb in fbs:
                if fb not in bucket:
                    bucket.append(fb)

    span_overrides: dict[str, str] = {}
    for sid, fbs in fblocks_by_sid.items():
        sp = store.span_by_id.get(sid)
        if sp is None:
            continue
        sp_spec = _build_partial_forget_spec(fbs, store)
        masked = _redact_partial_forget_text(sp.full_text, sp_spec)
        if masked != sp.full_text:
            span_overrides[sid] = masked

    store._partial_forget_redactor_cache = (cache_sig, span_overrides, specs_by_gid)
    return (
        lambda sp: span_overrides.get(sp.span_id, sp.full_text),
        lambda blk, txt: _redact_partial_forget_text(txt, specs_by_gid[blk.global_id])
        if blk.global_id in specs_by_gid
        else txt,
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
