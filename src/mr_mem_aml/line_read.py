"""Readout by the upward index (design 5.3, 5.5; round 11 of the ten-day test, 2026-10-26).

What was reasoned once is not reasoned again: the answerer gets the compiled Lines, and the raw text
the chosen SBs point to, for the details an SB leaves there.

  1. raw search (P1: BM25 + dense, RRF) gives the raw hits; each hit's record leads up to the SBs
     compiled from it (route 1), and the question against SB texts gives a second list (route 2);
     an SB is scored by reciprocal rank over both: two routes agreeing only raise its rank, they are
     not two pieces of evidence;
  2. the top SBs are the anchors (relay): with them the steps along the Line nearest the question
     (``reach``, ``extend``), and the steps on the Line between two of them by their first line
     (design 5.3), in time order: bounded by the anchors, however long the Line;
  3. by the downward index, the raw the chosen SBs were compiled from: the paragraphs each points
     to, or the whole message when it points to all of it, in message order. Nothing is cut to a
     character budget: the cutting was done when the SBs were cut and pointed, so what is given is
     bounded by how many SBs are chosen and how far their Lines are walked. Raw hits only rank SBs.

Pure functions over callables, so the graph, the stores and the searches stay with the runtime."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from difflib import SequenceMatcher, unified_diff

from mr_mem.memory.providers.bm25 import lexical_tokens
from mr_mem_aml.moves import code_lines, is_code, paragraphs, span_key

SIDE = {
    "zh": {"past": "已发生", "day": "未确认"},
    "en": {"past": "happened", "day": "not confirmed"},
}
WHO = {"zh": {"user": "用户", "assistant": "助手"}, "en": {"user": "Person", "assistant": "Agent"}}
HEAD = {"zh": ("【一段】", "【原文片段】"), "en": ("[A line]", "[Raw excerpts]")}
CARRIED = {"zh": "【这些步骤的原话】", "en": "[The words of these steps]"}
# pasted text in a person's message is not their own words: it is left out of the readout, the
# SB above it says what it is about (user 11-13)
PASTED = {
    "zh": "〔这里有贴进来的文字 {} 字，没有带出〕",
    "en": "[pasted text here, {} characters, left out]",
}
PASTED_HEAD = {
    "zh": "〔附带／贴入文本〕",
    "en": "[Attached / pasted text]",
}
_QUERY_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by", "can", "could",
        "did", "do", "does", "for", "from", "had", "has", "have", "he", "her", "here", "him",
        "his", "how", "i", "if", "in", "into", "is", "it", "its", "just", "me", "might", "more",
        "my", "no", "not", "of", "on", "or", "our", "out", "over", "s", "she", "should", "so",
        "some", "such", "t", "than", "that", "the", "their", "them", "then", "there", "these",
        "they", "this", "to", "too", "up", "us", "very", "was", "we", "were", "what", "when",
        "where", "which", "who", "whom", "why", "will", "with", "would", "you", "your",
        "的", "了", "是", "在", "我", "你", "他", "她", "它", "我们", "你们", "他们",
        "什么", "怎么", "为什么", "哪", "哪个", "哪些", "吗", "呢", "吧", "啊", "和", "与",
        "或", "及", "把", "被", "让", "给", "对", "从", "到", "有", "没有", "这", "那",
        "这个", "那个", "这些", "那些",
    }
)
THREAD = {
    "zh": "【问题所在的一段：总结，以及其中和问题最相关的步骤】",
    "en": "[The stretch the question is on: its summary, and its steps nearest the question]",
}
PART = {
    "zh": (
        "【一条线上的一截：先是这一截的概述（帮助理解，不是证据），"
        "然后是检索到的步骤和人的原话（原话才是证据）】"
    ),
    "en": "[A part of a line: first what happened in it in short (to understand, not evidence), "
    "then the steps found and the person's own words (the words are the evidence)]",
}
FILL = {
    "zh": "【检索到、上面没有覆盖的其他原文】",
    "en": "[Other raw messages the search found, not covered above]",
}
STANDING = {"zh": "【长期指令和偏好】", "en": "[Standing instructions and preferences]"}
FORGET = {
    "zh": "【人要求忘掉的事：每条只管它说的那一件，人说过的其它事照旧】",
    "en": (
        "[What the person asked to be forgotten: each request covers only the one thing it"
        " names; everything else the person has said still holds]"
    ),
}
FORGOT = re.compile(
    r"\bforget\b|\bforgotten\b|忘掉|忘记|忘了", re.I
)  # an SB written as a request to forget
CHANGES = {"zh": "相对 {} 的改动（- 删去，+ 新增）", "en": "changes from {} (- removed, + added)"}
STAMP = re.compile(
    r"\[(confirmed|likely|negated|unknown)(?:; [^\]]*)?\]\s*$"
)  # the status a chat SB was said with
TOLD = {"zh": "助手对人说", "en": "Agent told the person"}
LATER = {"zh": "（后来有了结果，见 {}）", "en": "(later settled, see {})"}

PROFILES: dict[str, dict[str, object]] = {
    "aml": {
        "by_stretch": False,
        "raw_k": 30,
        "sb_k": 30,
        "sbs": 16,
        "code_diff": True,
        "reach": 3,
        "extend": 32,
        "assistant": "told",
        "raw_fill": 0,
        "thread_k": 60,
        "thread_sbs": 0,
        "marks": False,
        "raw_of_sb": "hits",
        "hit_anchors": True,
        "hit_anchor_k": 0,
        "told_finds": False,
        "ai_rare_finds": False,
        "thread_span": True,
        "forget_scope": True,
        "standing_mode": "all",
        "standing_max_chars": 1800,
        "adopted_ai_max_chars": 360,
        "pathb_skeleton_chars": 0,
        "pathb_raw_max_chars": 0,
        "sb_raw": True,
        "raw_under_sb": True,
        "readout_tokens": 110000,
    },
    "compact": {
        "by_stretch": True,
        "raw_k": 20,
        "sb_k": 20,
        "sbs": 6,
        "reach": 3,
        "extend": 16,
        "raw_fill": 0,
        "thread_k": 0,
        "thread_sbs": 0,
        "hit_anchors": True,
        "hit_anchor_k": 6,
        "assistant": "told",
        "told_finds": False,
        "ai_rare_finds": True,
        "marks": False,
        "raw_of_sb": "hits",
        "sb_raw": True,
        "raw_under_sb": True,
        "thread_span": True,
        "forget_scope": True,
        "standing_mode": "relevant",
        "standing_max_chars": 800,
        "code_diff": True,
        "adopted_ai_max_chars": 360,
        "pathb_skeleton_chars": 1200,
        "pathb_raw_max_chars": 240,
        "readout_tokens": 1800,
    },
}


@dataclass(frozen=True, slots=True)
class LineReadPolicy:
    raw_k: int = 30  # raw hits taken from the raw search
    raw_near: float = 0.0  # >0: the raw hits are every message whose vector score is at least
    # this share of the best one, however many (no raw_k); 0: the raw_k best
    # >0: the anchors are the SBs whose two routes together score at least this share of the best
    # one: the best vector score of its messages and of its first line against the question, each
    # over the question's best, averaged (design 5.5: hits on both routes rank first); raw hits
    # only under them (their parts hit at this share too); no raw_k, sbs or hit_anchors
    fuse_near: float = 0.0
    anchors: str = "ranked"  # "hits": only the raw hits' SBs anchor, no sbs from the fused ranking
    sb_k: int = 30  # SBs taken from the question against SB texts
    sbs: int = 4  # anchor SBs: the SBs the fused ranking puts first
    rrf_k: int = 60
    tz_minutes: int = (
        0  # times are shown at this offset from UTC (480 = Beijing): the person's dates
    )
    raw_fill: int = (
        0  # P1 where the Lines do not reach: after them and the raw they point to, this many
    )
    # raw hits (search order, whole) that no SB given here comes from
    # which raw the fill takes as already given: "shown", only the words shown; "single", those
    # and the source of an SB over one message; "sources", every source of an SB shown. Compared
    # on the same cached vectors (2026-10-31, BEAM 100k/500k, PM2 32k, LoCoMo): "shown" best on
    # three, above "sources" on all four
    fill_skip: str = "shown"
    # the terminator's marks on the steps shown (as said, "later settled", happened / in progress);
    # False: none, the answer model gets only the two time axes (docs/LCE_FROZEN.md, 2026-10-31)
    marks: bool = True
    # the raw an SB shown brings: "all" its words; "hits" only those the raw search hit
    raw_of_sb: str = "all"
    # every raw hit brings its SB (of a message's SBs the one the question is about) as an anchor,
    # past ``sbs``: without a fill a hit whose SB ranks below ``sbs`` was lost (2026-10-31, BEAM:
    # 128 of the person's 1800 top-30 hits, 12 in the top 10; 2026-12-04 Hydrogen 100k/500k)
    hit_anchors: bool = True
    # >0: cap how many raw-hit SBs from ``hit_blocks`` are promoted as raw-carrying anchors; the
    # remaining ``raw_k`` hits still participate in ``rank_blocks`` RRF ranking (0 = uncapped).
    hit_anchor_k: int = 0
    # >0: the stretches whose summaries are nearest the question lift their SBs (design: the
    # summary is for finding where in the history to look); this many stretches
    thread_locate: int = 0
    # the scale of the readout is held by the line's local projection (design 5.5, user 11-14):
    # the SBs found are given with their words under the summary of the part of the line they
    # are in; no step is added by walking the Line (reach, extend, gap do nothing), and the SBs
    # found are counted once (``sbs``), whatever search found them
    by_stretch: bool = False
    # with by_stretch: the question is placed on parts of the line, not on SBs (user 11-15). The
    # three searches rank the parts (a hit on an SB or on its words counts for its part, a
    # summary for itself); the first ``thread_locate`` parts bring the parts they take up again
    # and the parts that take them up (the parts converging on one matter), and the SBs of all
    # of those are the readout: ``sbs`` does not cut it
    converge: bool = False
    # off: where pieces are indexed, a hit on the assistant's words finds no SB (the person's
    # words, the SB texts and the summaries do); its paragraphs hit are hung under an SB found
    # (production configs set told_finds=false; dataclass default stays True for piece tests)
    told_finds: bool = True
    # True: when told_finds=False, unlock upward penetration for compiled assistant pieces that
    # hit a query content/numeric/rare token appearing 0 times in human finder hits (excluding
    # hypothetical/other SBs), weighting them 1.0x in rank_blocks and taking only the hit piece.
    ai_rare_finds: bool = False
    # each SB shown carries the words it projects (its pointers' paragraphs or characters) inside
    # its own item, beside the raw hits: an SB is a projection, not a record, and the details a
    # question asks for stay in the words (BEAM holdout 11-02: 91% of the gold messages reached an
    # SB, 44% reached the answer as words). Inside the item, not as raw items, so the top_k count
    # holds; ``sb_raw_chars`` caps the words carried in all, the furthest SBs' first (AML cuts the
    # answer input at 117,760 tokens from the end)
    sb_raw: bool = True
    sb_raw_chars: int = 300_000
    # with assistant "told" the assistant's words stay behind the index, carried here too unless
    # asked for: they doubled the readout and buried the person's (BEAM holdout, 11-05)
    sb_raw_assistant: bool = False
    # docs/LCE_FROZEN.md §5: a raw hit is given under the SB it belongs to, with its message time,
    # not in a list of its own. Same messages, same words; only where they sit. A hit with no SB
    # in the Lines (uncompiled, its SB among the standing ones) stays a raw item
    raw_under_sb: bool = True
    # set by compose_within from ``readout_tokens``: the words ``sb_raw`` carries stop within this
    # estimate of tokens
    sb_raw_tokens: int = 0
    # > 0: the whole readout within this estimate of tokens: what ``sb_raw`` carries gets what the
    # rest leaves (AML cuts the answer input from the tail; a fixed cap on the words alone cannot
    # know how long the rest is, nor Chinese from English)
    readout_tokens: int = 0
    # the projection (relay): the anchors, then the steps along the Line nearest the question, and
    # the steps between two of them
    gap: int = 3  # the longest run of steps shown between two anchors
    reach: int = 3  # how far along the Line (either way) from an anchor a step may be
    extend: int = 16  # how many such steps join the anchors, the most relevant first
    # the stretches the anchors are in (the course the found SBs sit in), at most this many, in
    # the anchors' order: each by its summary and its ``thread_sbs`` SBs nearest the question. Not
    # a search of its own: the 60 summaries nearest the question by likeness alone were most of
    # what misled the answer model (2026-11-08, dev set 37.1 -> 43.1 with sb_raw below)
    thread_k: int = 0
    thread_sbs: int = 12
    # each stretch summary given with where it sits, its first and last step (session, position,
    # message time): a stretch carries the time range of its messages, so that the course can be
    # put on the time line (docs/LCE_FROZEN.md 4); without it an old value in one summary and the
    # new one in another could not be told apart
    thread_span: bool = False
    # the person's requests to forget, given apart from the other standing instructions under a
    # line saying each covers only what it names
    forget_scope: bool = False
    # standing block cap and filter: standing_max_chars=0 disables the cap; standing_mode is
    # "all" (always include), "relevant" (only query-matching rest items; forget always kept),
    # or "off" (omit id="standing").
    standing_max_chars: int = 1800
    standing_mode: str = "all"
    # > 0 with a decision model configured: it keeps the raw hits it is at least this sure hold
    # something for the question, however many (none kept: the search's best). For the low end
    # only: its scores sit in 0.1-0.88, and above 0.2 it drops evidence (11-08, LCE_OPEN_ITEMS 5.38)
    judge: float = 0.0
    assistant: str = (
        "step"  # the assistant's SBs: "step" as steps like the person's; "told": by their first
    )
    # line, under the person's step they answer, as what the person was told (the
    # person decides, design 1.2), their raw not given; "told_raw": so, raw given
    code_diff: bool = (
        False  # code seen in an earlier excerpt is given as its changed lines (git-like)
    )
    # Path B two-scale spatial readout (>0 chars): adds compact SB-only skeleton steps from hit
    # Stretch-centroid Project Trees & fine SB mutual-kNN inline into their stretch timelines,
    # keeping raw excerpts strictly on search-found anchors.
    pathb_skeleton_chars: int = 0
    pathb_sb_k: int = 4
    pathb_sb_min_sim: float = 0.68
    pathb_stretch_k: int = 4
    pathb_stretch_min_sim: float = 0.72
    pathb_tree_seeds: int = 2
    pathb_backfill: bool = False
    # >0: allow Path B spatial skeleton human SBs (``extra_skeleton``) to carry a short human raw
    # quote up to this many characters per SB (total across the query <= pathb_skeleton_chars // 2)
    # so cross-week figures/details omitted from SB stems still survive readout (0 = skeleton only).
    pathb_raw_max_chars: int = 0
    # >0: optional legacy safety net keeping short/medium user messages whole (still stripping
    # pasted blocks) instead of slicing to own-spans; default 0 preserves strict fragment readout.
    user_full_under: int = 0
    # >0: opt-in cross-domain V_logic dense retrieval arm from Qdrant `memory_logic`, contributing
    # SBs whose underlying relational pattern matches the query (above `logic_min_sim`) via RRF.
    logic_k: int = 0
    logic_min_sim: float = 0.45
    # >0: under assistant="told" (without sb_raw_assistant), allow a found human decision/plan/
    # fact/claim/critique SB (holder in ("self", "peer")) to carry at most one adopted assistant
    # excerpt up to this many characters (0 disables).
    adopted_ai_max_chars: int = 360

    @classmethod
    def of(cls, value: dict | None) -> LineReadPolicy:
        raw = dict(value or {})
        profile = raw.pop("profile", None)
        if profile is not None:
            if profile not in PROFILES:
                raise ValueError("line_read profile must be 'aml' or 'compact'")
            raw = {**PROFILES[profile], **raw}
        policy = cls(**raw)
        if min(policy.raw_k, policy.sb_k, policy.sbs) < 1:
            raise ValueError("line_read needs positive raw_k, sb_k, sbs")
        if policy.logic_k < 0 or not 0.0 <= policy.logic_min_sim < 1.0:
            raise ValueError("line_read needs logic_k >= 0 and logic_min_sim in [0, 1)")
        if policy.adopted_ai_max_chars < 0:
            raise ValueError("line_read adopted_ai_max_chars must be >= 0")
        if policy.hit_anchor_k < 0 or policy.pathb_raw_max_chars < 0:
            raise ValueError("line_read hit_anchor_k and pathb_raw_max_chars must be >= 0")
        if policy.assistant not in ("step", "told", "told_raw"):
            raise ValueError("line_read assistant must be 'step', 'told' or 'told_raw'")
        if policy.anchors not in ("ranked", "hits"):
            raise ValueError("line_read anchors must be 'ranked' or 'hits'")
        if not (0 <= policy.raw_near < 1 and 0 <= policy.judge < 1 and 0 <= policy.fuse_near < 1):
            raise ValueError("line_read raw_near, judge and fuse_near must be in [0, 1)")
        if policy.standing_max_chars < 0:
            raise ValueError("line_read standing_max_chars must be >= 0")
        if policy.standing_mode not in ("all", "relevant", "off"):
            raise ValueError("line_read standing_mode must be 'all', 'relevant' or 'off'")
        return policy


@dataclass(frozen=True, slots=True)
class Step:
    text: str
    time: datetime | None  # None when the source gave no message time
    past: bool
    place: tuple[int, int] | None = None  # (session, message number) of its first source: the order
    later: tuple[tuple[int, int], ...] = ()  # places of the later steps that settled it
    session: datetime | None = None  # no message time: the time the source gave its session so far
    holder: str = ""
    stance: str = ""


@dataclass(frozen=True, slots=True)
class RawMessage:
    text: str
    role: str
    time: datetime | None
    place: tuple[int, int] | None = None
    session: datetime | None = None  # as Step.session
    speaker: str = ""


def rank_blocks(
    raw_records: Sequence[str],
    blocks_for_record: Callable[[str], Sequence[str]],
    sb_hits: Sequence[str],
    rrf_k: int = 60,
    closest: Callable[[Sequence[str]], str] | None = None,
    stretch_hits: Sequence[Sequence[str]] = (),
    logic_hits: Sequence[str] = (),
    stretch_step: int = 4,
    assistant_records: Sequence[str] = (),
    assistant_weight: float = 0.35,
    assistant_blocks: Callable[[str], Sequence[str]] | None = None,
) -> list[str]:
    """SB ids by reciprocal rank over route 1 (raw hit -> its SBs), route 2 (SB V_matter search),
    route 3 (stretch summaries with intra-stretch step-down), and optional route 4 (V_logic)."""
    score: dict[str, float] = {}
    for rank, record in enumerate(raw_records, 1):
        blocks = list(blocks_for_record(record))
        for block in [closest(blocks)] if closest and len(blocks) > 1 else blocks:
            score[block] = score.get(block, 0.0) + 1 / (rrf_k + rank)
    if assistant_records and assistant_weight > 0:
        afn = assistant_blocks or blocks_for_record
        for rank, record in enumerate(assistant_records, 1):
            blocks = list(afn(record))
            for block in [closest(blocks)] if closest and len(blocks) > 1 else blocks:
                score[block] = score.get(block, 0.0) + assistant_weight / (rrf_k + rank)
    for rank, block in enumerate(sb_hits, 1):
        score[block] = score.get(block, 0.0) + 1 / (rrf_k + rank)
    # route 3: located stretches lift closest steps first without flat-flooding large stretches
    step_stride = max(0, stretch_step)
    for rank, members in enumerate(stretch_hits, 1):
        for m_idx, block in enumerate(members):
            score[block] = score.get(block, 0.0) + 1 / (rrf_k + rank + m_idx * step_stride)
    # route 4 (opt-in): SBs whose de-topicalized V_logic matches the query
    for rank, block in enumerate(logic_hits, 1):
        score[block] = score.get(block, 0.0) + 1 / (rrf_k + rank)
    afn_first = assistant_blocks or blocks_for_record
    first = {
        b: i
        for i, b in enumerate(
            dict.fromkeys(
                [
                    *(b for r in raw_records for b in blocks_for_record(r)),
                    *sb_hits,
                    *(b for members in stretch_hits for b in members),
                    *(b for r in assistant_records for b in afn_first(r)),
                    *logic_hits,
                ]
            )
        )
    }
    return sorted(score, key=lambda b: (-score[b], first[b]))


def converging_parts(
    lists: Sequence[Sequence[str]],
    taken_up_from: dict[str, str],
    locate: int,
    rrf_k: int = 60,
) -> list[str]:
    """The parts of the line a question is placed on. ``lists``: parts in the order each search
    found them (a part may repeat; its first place counts). The first ``locate`` by reciprocal
    rank, each followed by the parts joined to it by "takes up again" (either way, any depth)."""
    score: dict[str, float] = {}
    first: dict[str, int] = {}
    for found in lists:
        for rank, part in enumerate(dict.fromkeys(found), 1):
            score[part] = score.get(part, 0.0) + 1 / (rrf_k + rank)
            first.setdefault(part, len(first))
    joined: dict[str, set[str]] = {}
    for later, earlier in taken_up_from.items():
        joined.setdefault(later, set()).add(earlier)
        joined.setdefault(earlier, set()).add(later)
    out: list[str] = []
    for seed in sorted(score, key=lambda t: (-score[t], first[t]))[:locate]:
        frontier = [seed]
        while frontier:
            part = frontier.pop(0)
            if part not in out:
                out.append(part)
                frontier.extend(sorted(joined.get(part, ())))
    return out


def between(hits: set[str], parents: Callable[[str], Sequence[str]], gap: int) -> set[str]:
    """The steps on the Line between two hit steps: going up from a hit, those passed on the way to
    another hit at most ``gap`` steps up. The projection is bounded by the hits, not by the Line."""
    out: set[str] = set()
    for hit in hits:
        frontier = [(hit, ())]
        for _ in range(gap + 1):
            nxt = []
            for node, path in frontier:
                for p in parents(node):
                    if p in hits:
                        out.update(path)
                    elif p not in path:
                        nxt.append((p, (*path, p)))
            frontier = nxt
    return out


def near(
    anchors: Sequence[str],
    parents: Callable[[str], Sequence[str]],
    children: Callable[[str], Sequence[str]],
    reach: int,
) -> set[str]:
    """The steps at most ``reach`` edges from an anchor, up or down the Line, anchors excluded."""
    seen, frontier = set(anchors), list(anchors)
    for _ in range(reach):
        frontier = [x for f in frontier for x in (*parents(f), *children(f)) if x not in seen]
        seen.update(frontier)
    return seen - set(anchors)


def pieces(steps: set[str], parents: Callable[[str], Sequence[str]]) -> list[set[str]]:
    """The steps grouped by the Line edges among them."""
    group = {s: {s} for s in steps}
    for s in steps:
        for p in parents(s):
            if p in steps and group[p] is not group[s]:
                merged = group[p] | group[s]
                for x in merged:
                    group[x] = merged
    return list({id(g): g for g in group.values()}.values())


def cut_chars(text: str, spans) -> str:
    """The character spans of a message, in order, joined; "…" where something is left out."""
    if spans is None:
        return text.strip()
    out, last = [], None
    for s, e in sorted(spans):
        if last is not None and s < last:  # overlaps the one before
            if e > last:
                out[-1] += text[last:e]
                last = e
            continue
        piece = text[s:e].strip()
        if piece:
            if out and text[last:s].strip():
                out.append("…")
            out.append(piece)
            last = e
    return "\n".join(out) or text.strip()


def _split_own_and_pasted(
    text: str, spans, pasted_spans
) -> tuple[list[tuple[int, int]], list[tuple[int, int]], int]:
    """Split ``spans`` into (own_non_pasted_spans, pasted_in_spans, pasted_char_count)."""
    spans_norm = [(0, len(text))] if spans is None else sorted({tuple(x) for x in spans})
    cut_out = sorted(tuple(x) for x in (pasted_spans or ()))
    if not cut_out:
        return spans_norm, [], 0
    left: list[tuple[int, int]] = []
    pasted_in: list[tuple[int, int]] = []
    gone = 0
    for s, e in spans_norm:
        pieces = [(s, e)]
        for c, d in cut_out:
            os_, oe = max(s, c), min(e, d)
            if os_ < oe and text[os_:oe].strip():
                pasted_in.append((os_, oe))
            nxt = []
            for a, b in pieces:
                gone += max(0, min(b, d) - max(a, c))
                if a < c:
                    nxt.append((a, min(b, c)))
                if b > d:
                    nxt.append((max(a, d), b))
            pieces = nxt
        left += [p for p in pieces if text[p[0] : p[1]].strip()]
    return left, sorted(set(pasted_in)), gone


def _query_hits_pasted(
    question: str,
    own_text: str,
    pasted_text: str,
    *,
    has_embedding: bool = False,
    sb_relevant: bool = True,
) -> bool:
    """Whether a direct raw hit matched inside ``pasted_text`` rather than only ``own_text``."""
    if not pasted_text.strip():
        return False
    q_terms = {t for t in lexical_tokens(question) if len(t) > 1 and t not in _QUERY_STOPWORDS}
    if not own_text.strip():
        if has_embedding:
            return sb_relevant
        return bool(q_terms & set(lexical_tokens(pasted_text)))
    if not q_terms:
        return False
    own_ov = q_terms & set(lexical_tokens(own_text))
    pasted_ov = q_terms & set(lexical_tokens(pasted_text))
    unique_pasted = pasted_ov - own_ov
    min_unique = 2 if len(pasted_text) > 400 else 1
    return len(unique_pasted) >= min_unique and (not own_ov or len(pasted_ov) > len(own_ov))


def own_words(
    text: str, spans, pasted_spans, lang: str, *, include_pasted: bool = False
) -> str:
    """The spans of a person's message without the pasted text in them; a fixed note says how
    much was left out (the SB it hangs under says what the pasted text is about). When
    ``include_pasted`` is True (e.g. a direct raw hit inside the pasted material, or a pure
    pasted document under a chosen anchor SB), the pasted spans are included under an explicit
    provenance header so they are never mistaken for the person's own spoken claim."""
    left, pasted_in, gone = _split_own_and_pasted(text, spans, pasted_spans)
    if not gone:
        spans_norm = [(0, len(text))] if spans is None else sorted({tuple(x) for x in spans})
        return cut_chars(text, spans_norm)
    if include_pasted and pasted_in:
        pasted_block = f"{PASTED_HEAD[lang]}\n{cut_chars(text, pasted_in)}"
        return f"{cut_chars(text, left)}\n{pasted_block}" if left else pasted_block
    note = PASTED[lang].format(gone)
    return (cut_chars(text, left) + "\n" + note) if left else note


def cut(text: str, keep: set | None) -> str:
    """The parts ``keep`` of a message, as step 1 numbered them: paragraphs k (1-based) and
    (k, first line, last line) of a code paragraph ("…" where something is left out); the whole
    message for None or when none of them is there."""
    if keep is None:
        return text.strip()
    paras, out, last = paragraphs(text), [], None
    for item in sorted(keep, key=span_key):
        k = item if isinstance(item, int) else item[0]
        if not 1 <= k <= len(paras):
            continue
        if isinstance(item, int):
            piece, at = paras[k - 1], (k, 0)
        else:
            lines = code_lines(paras[k - 1]) if is_code(paras[k - 1]) else paras[k - 1].split("\n")
            piece, at = "\n".join(lines[max(item[1], 1) - 1 : item[2]]), (k, item[1])
        if not piece:
            continue
        if out and last is not None and not (at[0] == last + 1 and at[1] <= 1):
            out.append("…")
        out.append(piece)
        last = k
    return "\n".join(out) or text.strip()


SESSION_FROM = {"zh": "会话始于 {}", "en": "session began {}"}


def _when(
    t: datetime | None,
    tz_minutes: int = 0,
    place: tuple[int, int] | None = None,
    session: datetime | None = None,
    lang: str = "en",
) -> str:
    """The message time when the source gave one, then where it sits: session and message number.
    With no message time, the date the source gave its session, said as the session's, not the
    step's."""
    at = "" if t is None else (t + timedelta(minutes=tz_minutes)).strftime("%Y-%m-%d %H:%M")
    where = "" if place is None else f"S{place[0]} #{place[1]}"
    if t is None and session is not None:
        where += ("，" if lang == "zh" else ", ") + SESSION_FROM[lang].format(
            (session + timedelta(minutes=tz_minutes)).strftime("%Y-%m-%d")
        )
    return " ".join(x for x in (at, where.lstrip("，, ")) if x)


def estimate_tokens(text: str) -> int:
    """About what a model counts: four characters of English, one and a half of Chinese."""
    wide = sum(ord(c) > 127 for c in text)
    return int((len(text) - wide) / 4 + wide / 1.5)


def _order(s: Step) -> tuple:
    return (s.place is None, s.place or (0, 0), s.time is None, s.time or datetime.min)


def compose(
    question: str,
    ranked: Sequence[str],
    raw_records: Sequence[str],
    *,
    fill_records: Sequence[str] | None = None,
    uncompiled_records: Sequence[str] = (),
    step: Callable[[str], Step],
    sources: Callable[[str], Sequence[str]],
    parents: Callable[[str], Sequence[str]],
    children: Callable[[str], Sequence[str]],
    message: Callable[[str], RawMessage | None],
    lang: str,
    policy: LineReadPolicy,
    standing: Sequence[str] = (),
    span: Callable[[str, str], Sequence[int] | None] = lambda block, record: None,
    relevance: Callable[[str], float] = lambda block: 0.0,
    pointers: Callable[[str], dict | None] = lambda block: None,
    threads: Callable[[], dict[str, dict]] = dict,
    hit_blocks: Sequence[str] = (),
    blocks_of: Callable[[str], Sequence[str]] = lambda record: (),
    hit_parts: dict[str, set[int] | None] | None = None,
    successors: Callable[[str], Sequence[str]] = lambda block: (),
    hit_chars: dict[str, list | None] | None = None,
    pasted: Callable[[str], Sequence] = lambda record: (),
    extra_skeleton: Sequence[str] = (),
    tree_of: Callable[[str], int | None] | None = None,
    single_item: bool = False,
) -> list[dict]:
    """Evidence items: the person's standing instructions and preferences first, whatever the
    question (they apply to what is asked, not to what it is about), then Line pieces ("line"),
    then the raw the chosen SBs point to ("source"). ``span(block, record)``: the paragraphs of
    that source message the block points to, None for the whole message. ``relevance(block)``:
    how close a step is to the question. ``pointers(block)``: the fragments of the words it comes
    from ({"own": {record: spans | None}, "parts": [...]}), None for the old spans."""
    side, who, (line_head, raw_head) = SIDE[lang], WHO[lang], HEAD[lang]

    def at_b(b: str) -> str:  # where and when a step sits
        s = step(b)
        return _when(s.time, policy.tz_minutes, s.place, s.session, lang)

    def at_m(m: RawMessage) -> str:  # where and when a message sits
        return _when(m.time, policy.tz_minutes, m.place, m.session, lang)

    top = list(ranked[: policy.sbs]) if policy.anchors == "ranked" or not hit_blocks else []
    # ``hit_blocks``: the SB of each raw hit, in raw-search order
    if policy.hit_anchors or policy.anchors == "hits":
        hb = (
            list(dict.fromkeys(hit_blocks))[: policy.hit_anchor_k]
            if policy.hit_anchor_k > 0 and policy.anchors != "hits"
            else hit_blocks
        )
        top = list(dict.fromkeys([*top, *hb]))
    # an earlier version stays findable but is not to be applied (user 11-10): a step later
    # settled (done, called off, replaced by a new arrangement) brings the step that settled it,
    # as one the search found, so the two are read together in the order they were said
    anchors = set(top)
    settlements = {b: [s for s in successors(b) if s != b and step(s).text] for b in top}
    settled_tails = {s for updates in settlements.values() for s in updates}
    top = list(dict.fromkeys(
        x for b in top for x in (b, *(s for s in settlements[b] if s not in anchors))
    ))
    # A short message can report several subjects. A settlement brings only the
    # user's part that updated this subject, unless another anchor found that message too.
    tail_spans: dict[str, list] = {}
    other_anchors = anchors - settled_tails
    for block in settled_tails:
        ptr = pointers(block)
        if ptr and ptr.get("chars"):
            for r, spans in ptr["own"].items():
                if spans and other_anchors.isdisjoint(blocks_of(r)):
                    tail_spans.setdefault(r, []).extend(spans)
    items, seen = [], set()

    def unmarked(text: str) -> str:  # the terminator is the memory side's own (docs/LCE_FROZEN.md)
        first = text.split("\n")[0]
        return text if policy.marks else STAMP.sub("", first).rstrip() + text[len(first) :]

    from mr_mem_aml.source_store import named_speaker

    def who_of(m: RawMessage) -> str:
        if m.role == "user":
            return who["user"]
        return named_speaker(m.speaker) or who.get(m.role, m.role)

    def is_human(m: RawMessage) -> bool:
        return m.role == "user" or bool(named_speaker(m.speaker)) or m.role not in (
            "assistant",
            "system",
        )

    standing_raw_records: set[str] = set()
    if standing and policy.standing_mode != "off":
        chain = sorted(standing, key=lambda b: (*_order(step(b)), b))
        q_st_terms = {
            t for t in lexical_tokens(question) if len(t) > 1 and t not in _QUERY_STOPWORDS
        }

        def _st_has_overlap(b: str) -> bool:
            if not q_st_terms:
                return False
            if q_st_terms & set(lexical_tokens(unmarked(step(b).text))):
                return True
            for r in sources(b):
                mh = message(r)
                if mh is not None and is_human(mh):
                    if q_st_terms & set(lexical_tokens(mh.text)):
                        return True
            return False

        def said_as(b: str) -> str:
            return f"[{at_b(b)}] {unmarked(step(b).text)}".replace("[ ", "[", 1).replace(
                "[] ", "", 1
            )

        # a request to forget is scoped to the one thing it names: given apart and said so, as
        # listed among the standing instructions it read as "keep away from all of this"
        # (PersonaMem: related preferences never asked to be forgotten were avoided too)
        forget = [
            b for b in chain if policy.forget_scope and FORGOT.search(step(b).text.split("\n")[0])
        ]
        all_rest = [b for b in chain if b not in forget]
        if policy.standing_mode == "relevant":
            rest = [
                b for b in all_rest if _st_has_overlap(b) or float(relevance(b) or 0.0) >= 0.38
            ]
        else:
            rest = list(all_rest)

        if rest or forget:
            standing_raw_entries: list[tuple[set[str], str]] = []
            if rest and policy.sb_raw and policy.raw_under_sb:
                st_spans: dict[str, list | None] = {}
                st_sb_chars: dict[str, int] = {}
                st_owners: dict[str, set[str]] = {}
                for b in rest:
                    b_len = len(unmarked(step(b).text))
                    ptr = pointers(b)
                    if ptr is None:
                        for r in sources(b):
                            st_spans[r] = None
                            st_sb_chars[r] = st_sb_chars.get(r, 0) + b_len
                            st_owners.setdefault(r, set()).add(b)
                        continue
                    for d in [ptr["own"], *ptr["parts"]]:
                        for r, p in d.items():
                            st_sb_chars[r] = st_sb_chars.get(r, 0) + b_len
                            st_owners.setdefault(r, set()).add(b)
                            if p is None or st_spans.get(r, []) is None or not ptr.get("chars"):
                                st_spans[r] = None
                            else:
                                st_spans.setdefault(r, []).extend(tuple(x) for x in p)
                st_msgs = sorted(
                    (
                        (r, m)
                        for r in st_spans
                        if (m := message(r)) is not None and is_human(m)
                    ),
                    key=lambda x: (
                        x[1].place is None,
                        x[1].place or (0, 0),
                        x[1].time or datetime.min,
                    ),
                )
                for r, m in st_msgs:
                    p_sp = pasted(r) if m.role == "user" else ()
                    sp_r = st_spans[r]
                    if sp_r is not None and m.text:
                        cov = 0
                        cur_s, cur_e = -1, -1
                        for a, b_ in sorted(tuple(x) for x in sp_r):
                            if a <= cur_e:
                                cur_e = max(cur_e, b_)
                            else:
                                if cur_e > cur_s:
                                    cov += cur_e - cur_s
                                cur_s, cur_e = a, b_
                        if cur_e > cur_s:
                            cov += cur_e - cur_s
                        if cov * 20 >= len(m.text) * 17:
                            sp_r = None
                    given_st = own_words(m.text, sp_r, p_sp, lang)
                    if len(given_st) > st_sb_chars.get(r, 0) + 60:
                        standing_raw_entries.append(
                            (
                                st_owners.get(r, set()),
                                f"[{at_m(m)} {who_of(m)}] {given_st}".replace("[ ", "[", 1),
                            )
                        )

            def _render_st(k_rest: list[str], k_raw: list[str]) -> str:
                return "\n".join(
                    [
                        *([STANDING[lang], *map(said_as, k_rest), *k_raw] if k_rest else []),
                        *([FORGET[lang], *map(said_as, forget)] if forget else []),
                    ]
                )

            emitted_rest = list(rest)
            standing_raw_lines = [ln for _, ln in standing_raw_entries]
            text = _render_st(emitted_rest, standing_raw_lines)
            cap = policy.standing_max_chars
            if cap > 0 and len(text) > cap:
                forget_txt = (
                    "\n".join([FORGET[lang], *map(said_as, forget)]) if forget else ""
                )
                order_idx = {b: idx for idx, b in enumerate(rest)}
                ranked_rest = sorted(
                    rest,
                    key=lambda b: (
                        int(_st_has_overlap(b)),
                        float(relevance(b) or 0.0),
                        order_idx[b],
                    ),
                    reverse=True,
                )
                kept_rest_set: set[str] = set()
                base_overhead = len(forget_txt) + (1 if forget_txt else 0)
                used = base_overhead + (len(STANDING[lang]) if ranked_rest else 0)
                for b in ranked_rest:
                    s_line = said_as(b)
                    add = 1 + len(s_line)
                    if used + add <= cap:
                        kept_rest_set.add(b)
                        used += add
                emitted_rest = [b for b in rest if b in kept_rest_set]
                kept_raw: list[str] = []
                if emitted_rest:
                    used = len(_render_st(emitted_rest, []))
                    for owners_b, raw_ln in standing_raw_entries:
                        if not (owners_b & kept_rest_set):
                            continue
                        if used + 1 + len(raw_ln) <= cap:
                            kept_raw.append(raw_ln)
                            used += 1 + len(raw_ln)
                text = _render_st(emitted_rest, kept_raw)
                if len(text) > cap:
                    text = text[: max(1, cap - 1)].rstrip() + "…"
            emitted_standing = [*emitted_rest, *forget]
            if emitted_standing and text.strip():
                for b in emitted_rest:
                    for r in sources(b):
                        if message(r) is not None:
                            standing_raw_records.add(r)
                items.append(
                    {
                        "id": "standing",
                        "kind": "line",
                        "content": text,
                        "score": float(len(top) + 1),
                        "occurred_at": step(emitted_standing[-1]).time,
                    }
                )
                seen = set(emitted_standing)

    def line(
        b: str, whole: bool = True
    ) -> str:  # a step between two hits gives its first line only
        text = step(b).text if whole else step(b).text.split("\n")[0]
        if not policy.marks:
            return f"[{at_b(b)}] {unmarked(text)}".replace("[ ", "[", 1).replace("[] ", "", 1)
        stamp = STAMP.search(text.split("\n")[0])
        if stamp:  # it carries its own status as said; the Line adds only what came later
            later = (
                f" {LATER[lang].format(', '.join(f'S{a} #{n}' for a, n in step(b).later))}"
                if step(b).later
                else ""
            )
            return f"[{at_b(b)}] {text}{later}".replace("[ ", "[", 1).replace("[] ", "", 1)
        return f"[{at_b(b)} {side['past' if step(b).past else 'day']}] {text}".replace("[ ", "[", 1)

    said = lambda b: (  # noqa: E731
        step(b).holder not in ("assistant",)
        and any((m := message(r)) is not None and is_human(m) for r in sources(b))
    )

    def show(
        chain: list[str],
        whole: Callable[[str], bool] = lambda b: True,
        hung: Callable[[str], Sequence[str]] = lambda b: (),
    ) -> str:
        """The steps in order; with "told", each SB of the assistant by its first line under the
        person's step it answers (the nearest step of the person above it here), or where it is.
        ``hung``: the raw hits given right under their step."""
        if policy.assistant == "step":
            return "\n".join(x for b in chain for x in (line(b, whole(b)), *hung(b)))
        here, under = set(chain), {}
        for b in chain:
            if said(b):
                continue
            host, front, met = None, [b], {b}
            while front and host is None:
                front = [x for f in front for x in parents(f) if x not in met]
                met.update(front)
                host = next((x for x in front if x in here and said(x)), None)
            under.setdefault(host, []).append(b)

        def told(b: str, indent: str) -> str:
            text = STAMP.sub("", step(b).text.split("\n")[0]).rstrip()
            return f"{indent}[{at_b(b)} {TOLD[lang]}] {text}".replace("[ ", "[", 1)

        out = []
        for b in chain:
            if said(b):
                out += [
                    line(b, whole(b)),
                    *hung(b),
                    *(x for a in under.get(b, ()) for x in (told(a, "  - "), *hung(a))),
                ]
            elif b in under.get(None, ()):
                out += [told(b, ""), *hung(b)]
        return "\n".join(out)

    def _rel(b: str) -> float:
        return float(relevance(b) or 0.0)

    # the fused search finds anchors; the Line around them finds the rest
    around = sorted(
        near(top, parents, children, policy.reach) - seen, key=lambda b: (-_rel(b), b)
    )
    found = set(top)  # what the search found; the Line adds the rest
    max_found_rel = max((_rel(b) for b in found), default=0.0)
    has_emb = max_found_rel > 0.0

    def _pasted_sb_relevant(b: str) -> bool:
        if not has_emb:
            return True
        rb = _rel(b)
        return rb >= 0.25 and rb >= 0.75 * max_found_rel
    top = [*top, *([] if policy.by_stretch else around[: policy.extend])]
    if (
        policy.thread_k and not policy.by_stretch
    ):  # the stretches the anchors are in: each with its steps nearest the question
        known = threads()
        of_block = {b: t for t, x in known.items() for b in x["members"]}
        thread_hits = list(dict.fromkeys(of_block[b] for b in top if b in found and b in of_block))
        thread_hits = thread_hits[: policy.thread_k]
        for n, t in enumerate(x for x in thread_hits if x in known):
            mine = [b for b in known[t]["members"] if step(b).text and b not in seen]
            near_ = sorted(
                sorted(mine, key=lambda b: (-_rel(b), b))[: policy.thread_sbs],
                key=lambda b: (*_order(step(b)), b),
            )
            seen |= set(near_)
            at_span = ""
            if policy.thread_span:  # where the stretch sits: its first and its last step
                here = sorted(
                    (b for b in known[t]["members"] if step(b).text),
                    key=lambda b: (*_order(step(b)), b),
                )
                if here:
                    a, z = at_b(here[0]), at_b(here[-1])
                    at_span = f"[{a}{' - ' + z if z != a else ''}] "
            items.append(
                {
                    "id": f"thread:{t}",
                    "kind": "line",
                    "score": float(len(top)) + 0.4 - n / 100,
                    "occurred_at": step(near_[0]).time if near_ else None,
                    "content": THREAD[lang]
                    + "\n"
                    + at_span
                    + known[t]["summary"]
                    + ("\n" + show(near_) if near_ else ""),
                }
            )

    def downward() -> list[tuple[str, RawMessage, str]]:
        """The raw given: (record, message, its line), in message order."""
        # downward index: what the chosen SBs point to, whether or not the raw search hit it; a
        # message one SB points to whole is given whole
        keep: dict[str, set[int] | None] = {}
        chars: dict[str, list | None] = {}  # fragments: character spans cut with the SB

        def merge(record: str, p) -> None:
            have = keep.get(record, set())
            keep[record] = None if p is None or have is None else have | set(p)

        def merge_chars(record: str, p) -> None:
            have = chars.get(record, [])
            chars[record] = None if p is None or have is None else have + [tuple(x) for x in p]

        # "hits": of an SB's words only the messages the raw search hit (an SB over a whole talk
        # would pour all its messages out and crowd the hits out of the budget; 2026-10-31, LoCoMo)
        hit = set(raw_records) if policy.raw_of_sb == "hits" else None

        def hit_keep(record: str) -> set[int] | None:  # what of a hit the search hit (raw_split)
            return (hit_parts or {}).get(record)

        def take_hit(record: str) -> None:  # the piece that was hit, where pieces are indexed
            if hit_chars is not None and record in hit_chars:
                merge_chars(record, hit_chars[record])
            else:
                merge(record, hit_keep(record))

        for block in top:
            if policy.assistant == "told" and not said(
                block
            ):  # what the person was told: by its index only
                # where pieces are indexed, the paragraphs of it the question hit are given too
                for record in sources(block) if hit_chars else ():
                    if record in hit_chars and record in set(raw_records):
                        take_hit(record)
                continue
            # a message the raw search hit is given whole: the search matched the message, not the
            # part of it this SB points to, and a message cut into several SBs would otherwise show
            # only the part of the SB chosen for it
            if (ptr := pointers(block)) is None:
                for record in sources(block):
                    if hit is None:
                        merge(record, span(block, record))
                    elif record in hit:
                        take_hit(record)
                continue
            own = {
                r: p for r, p in ptr["own"].items() if not any(r in d for d in ptr["parts"])
            }  # a part points into it
            pasted_map = ptr.get("pasted") or {}
            for d in [own, pasted_map, *ptr["parts"]]:
                for record, p in d.items():
                    if hit is not None and record not in hit:
                        continue
                    if hit is not None:
                        take_hit(record)
                    elif ptr.get("chars"):
                        merge_chars(record, p)
                    else:
                        merge(
                            record,
                            None
                            if p is None
                            else [tuple(x) if isinstance(x, list) else x for x in p],
                        )
        # A raw hit without a usable SB must survive even when optional fill is off.
        for record in uncompiled_records:
            take_hit(record)
        # Orphan adjacent assistant replies hosted by a chosen anchor SB via sub_ai.
        if hit_chars is not None:
            top_set = set(top)
            for record in raw_records:
                if (
                    record in hit_chars
                    and record not in chars
                    and record not in keep
                    and any(b in top_set for b in blocks_of(record))
                ):
                    take_hit(record)
        # by the structure (fuse_near) under "told": an SB brings the person's words it points
        # to; of the assistant's only the parts the question hit inside the chosen SBs (the
        # person's own text can sit only there, e.g. their email repeated before it is polished;
        # 11-09: whole replies were 3/4 of the readout)
        no_told_raw = (
            policy.fuse_near and policy.assistant == "told" and not policy.sb_raw_assistant
        )
        hits_here = set(raw_records) | set(uncompiled_records)
        records_found = [
            (r, m)
            for r in dict.fromkeys([*keep, *chars])
            if (m := message(r)) is not None
            and not (no_told_raw and not is_human(m) and r not in hits_here)
        ]
        if no_told_raw:  # by paragraphs or by character spans, the assistant's give the hit
            for r, m in records_found:
                if not is_human(m):
                    chars.pop(r, None)
                    keep[r] = hit_keep(r)
        records_found.sort(
            key=lambda x: (
                x[1].place is None,
                x[1].place or (0, 0),
                x[1].time is None,
                x[1].time or datetime.min,
            )
        )
        earlier: list[tuple[str, list[str]]] = []  # code already given: (where, its lines)

        def changes(text: str, where: str) -> str:  # code seen before: only its changed lines
            def one(m: re.Match) -> str:
                body = m.group(2).split("\n")
                near = max(
                    earlier, key=lambda e: SequenceMatcher(None, e[1], body).ratio(), default=None
                )
                earlier.append((where, body))
                if near is None or SequenceMatcher(None, near[1], body).ratio() < 0.5:
                    return m.group(0)
                diff = [
                    x
                    for x in unified_diff(near[1], body, lineterm="", n=0)
                    if x[:1] in "+-" and not x.startswith(("+++", "---"))
                ]
                return (
                    f"{m.group(1)}\n# {CHANGES[lang].format(near[0])}\n" + "\n".join(diff) + "\n```"
                )

            return re.sub(r"(```[^\n]*)\n(.*?)\n?```", one, text, flags=re.S)

        given_ = []
        for record, m in records_found:
            if m.role == "user" and record in tail_spans:
                chars[record] = tail_spans[record]
            full_user = (
                m.role == "user"
                and record not in tail_spans
                and policy.user_full_under > 0
                and len(m.text) <= policy.user_full_under
            )
            p_spans = pasted(record) if m.role == "user" else ()
            rec_sb_ok = any(
                _pasted_sb_relevant(b) for b in blocks_of(record) if b in found
            ) or (not blocks_of(record) and not has_emb)
            doc_pasted_ok = any(
                _pasted_sb_relevant(b)
                and len((pointers(b) or {}).get("pasted") or {}) >= 2
                for b in blocks_of(record)
                if b in found
            )
            if record in chars:
                if m.role == "user":
                    use_spans = None if full_user else chars[record]
                    inc_pasted = False
                    if p_spans and (record in hits_here or rec_sb_ok):
                        left_sp, pst_sp, _ = _split_own_and_pasted(m.text, use_spans, p_spans)
                        if doc_pasted_ok:
                            inc_pasted = True
                        elif record in hits_here:
                            inc_pasted = _query_hits_pasted(
                                question,
                                cut_chars(m.text, left_sp) if left_sp else "",
                                cut_chars(m.text, pst_sp) if pst_sp else "",
                                has_embedding=has_emb,
                                sb_relevant=rec_sb_ok,
                            )
                        else:
                            inc_pasted = not left_sp and rec_sb_ok
                    text = own_words(
                        m.text, use_spans, p_spans, lang, include_pasted=inc_pasted
                    )
                else:
                    text = cut_chars(m.text, chars[record])
            elif full_user:
                inc_pasted = False
                if p_spans and (record in hits_here or rec_sb_ok):
                    left_sp, pst_sp, _ = _split_own_and_pasted(m.text, None, p_spans)
                    if record in hits_here:
                        inc_pasted = _query_hits_pasted(
                            question,
                            cut_chars(m.text, left_sp) if left_sp else "",
                            cut_chars(m.text, pst_sp) if pst_sp else "",
                            has_embedding=has_emb,
                            sb_relevant=rec_sb_ok,
                        )
                    else:
                        inc_pasted = not left_sp and rec_sb_ok
                text = own_words(m.text, None, p_spans, lang, include_pasted=inc_pasted)
            else:
                text = cut(m.text, keep[record])
            if policy.code_diff:
                text = changes(text, _when(None, 0, m.place) or record)
            given_.append(
                (record, m, f"[{at_m(m)} {who_of(m)}] {text}".replace("[ ", "[", 1))
            )
        return given_

    given: list[tuple[str, RawMessage, str]] | None = None
    under_sb: set[str] = set(standing_raw_records)
    carried_budget = [policy.sb_raw_chars]
    carried_tokens = [policy.sb_raw_tokens]
    reserve_chars = min(800, policy.sb_raw_chars // 3)
    reserve_tokens = policy.sb_raw_tokens // 3
    hanging: dict[str, list[tuple[RawMessage, str]]] = {}

    def hang(blocks: Sequence[str], m: RawMessage, text: str) -> bool:
        """Under the closest of ``blocks`` (the SB a hit's rank goes to, rank_blocks); under "told"
        an assistant's step gives its first line only, so a person's step holds it."""
        at = [
            b
            for b in blocks
            if policy.assistant != "told" or said(b) or (hit_chars is not None and not is_human(m))
        ]
        if at:
            hanging.setdefault(max(at, key=_rel), []).append((m, text))
        return bool(at)

    def _join_consecutive(body0: str, body1: str) -> str:
        b0 = body0.rstrip(" ")
        b1 = body1.lstrip(" ")
        if not b0:
            return b1
        if not b1:
            return b0
        if b0.endswith("\n") or b1.startswith(("#", "- ", "* ", "|", ">", "```")):
            return b0.rstrip("\n") + "\n" + b1
        return b0 + " " + b1

    def hung_under(b: str) -> list[str]:  # what hangs under a step, in message order
        ordered = sorted(
            hanging.get(b, ()),
            key=lambda x: (x[0].place is None, x[0].place or (0, 0), x[0].time or datetime.min),
        )
        if len(ordered) <= 1:
            return [text for _, text in ordered]
        pasted_tag = PASTED_HEAD[lang] + "\n"
        groups: list[list[tuple[RawMessage, str, str | None]]] = []
        for m, text in ordered:
            prefix = f"[{at_m(m)} {who_of(m)}] ".replace("[ ", "[", 1)
            body = text[len(prefix) :] if text.startswith(prefix) else None
            can_merge = (
                body is not None
                and body.startswith(pasted_tag)
                and is_human(m)
                and m.place is not None
                and "pasted text here," not in body
                and "贴进来的文字" not in body
            )
            if (
                can_merge
                and groups
                and groups[-1][0][2] is not None
                and groups[-1][0][2].startswith(pasted_tag)
                and groups[-1][-1][2] is not None
                and who_of(groups[-1][-1][0]) == who_of(m)
                and groups[-1][-1][0].place is not None
                and groups[-1][-1][0].place[0] == m.place[0]
                and groups[-1][-1][0].place[1] + 1 == m.place[1]
            ):
                groups[-1].append((m, text, body))
            else:
                groups.append([(m, text, body if can_merge else None)])
        merged_out: list[str] = []
        for g in groups:
            if len(g) == 1 or g[0][2] is None:
                merged_out.extend(t for _, t, _ in g)
                continue
            m_first, m_last = g[0][0], g[-1][0]
            span_at = f"{at_m(m_first)} - {at_m(m_last)}"
            head = f"[{span_at} {who_of(m_first)}] ".replace("[ ", "[", 1)
            has_pasted = any((b_ or "").startswith(pasted_tag) for _, _, b_ in g)
            acc = ""
            for _, _, b_ in g:
                chunk = (b_ or "")
                if chunk.startswith(pasted_tag):
                    chunk = chunk[len(pasted_tag) :]
                acc = _join_consecutive(acc, chunk) if acc else chunk
            if has_pasted:
                acc = pasted_tag + acc
            merged_out.append(head + acc)
        return merged_out

    carried: set[str] = set(raw_records) | standing_raw_records  # raw hits given anyway
    adopted_ai_sbs: set[str] = set()
    if single_item and policy.by_stretch and policy.sb_raw and not policy.raw_under_sb:
        # A separately listed raw hit would be clipped after the sole line item.
        carried.difference_update(
            r for b in settled_tails for r in sources(b) if r not in standing_raw_records
        )

    def _trim_chars(text: str, limit: int) -> str:
        s = text.strip()
        if len(s) <= limit:
            return s
        return s[: max(1, limit - 1)].rstrip() + "…"

    def _is_adopted_anchor(b: str) -> bool:
        if b not in found:
            return False
        s = step(b)
        return s.holder in ("self", "peer") and s.stance in ("fact", "claim", "plan", "critique")

    def _sb_human_chars(b: str) -> int:
        ptr = pointers(b)
        total = 0
        seen_r: set[str] = set()
        if ptr is not None:
            for d in [ptr["own"], *ptr["parts"]]:
                for r, p in d.items():
                    if r in seen_r or p == []:
                        continue
                    mh = message(r)
                    if mh is None or not is_human(mh):
                        continue
                    seen_r.add(r)
                    p_sp = pasted(r) if mh.role == "user" else ()
                    if p is None:
                        txt = (
                            own_words(mh.text, None, p_sp, lang)
                            if mh.role == "user"
                            else mh.text.strip()
                        )
                    elif ptr.get("chars"):
                        txt = (
                            own_words(mh.text, p, p_sp, lang)
                            if mh.role == "user"
                            else cut_chars(mh.text, p)
                        )
                    else:
                        txt = cut(mh.text, {tuple(x) if isinstance(x, list) else x for x in p})
                    total += len(txt)
        else:
            for r in sources(b):
                if r in seen_r:
                    continue
                mh = message(r)
                if mh is None or not is_human(mh):
                    continue
                seen_r.add(r)
                p_sp = pasted(r) if mh.role == "user" else ()
                sp = span(b, r)
                if sp is None:
                    txt = (
                        own_words(mh.text, None, p_sp, lang)
                        if mh.role == "user"
                        else mh.text.strip()
                    )
                else:
                    txt = cut(mh.text, set(sp))
                total += len(txt)
        return total

    def _pick_adopted_paragraph(sb_text: str, ai_text: str, limit: int) -> str:
        paras = paragraphs(ai_text)
        if len(paras) <= 1:
            return _trim_chars(ai_text, limit)
        sb_terms = {
            t for t in lexical_tokens(sb_text) if len(t) > 1 and t not in _QUERY_STOPWORDS
        }
        best_p = paras[-1]
        best_key = (-1, -1)
        for idx, p in enumerate(paras):
            ov = len(sb_terms & set(lexical_tokens(p))) if sb_terms else 0
            key = (ov, idx)
            if key > best_key:
                best_key = key
                best_p = p
        return _trim_chars(best_p, limit)

    def words(chain: list[str]) -> str:
        """policy.sb_raw: the words the steps of ``chain`` point to, in message order, each
        message once in the readout, within what is left of ``sb_raw_chars``. With
        ``raw_under_sb`` each goes under its step and nothing is returned."""
        nonlocal reserve_chars, reserve_tokens
        want: dict[str, list] = {}
        pointed: dict[str, list[str]] = {}
        for block in chain:
            if (ptr := pointers(block)) is None:
                for record in sources(block):
                    want.setdefault(record, []).append(("keep", span(block, record)))
                    pointed.setdefault(record, []).append(block)
                continue
            maps = [ptr["own"], *ptr["parts"]]
            if ptr.get("pasted") and _pasted_sb_relevant(block):
                maps.append(ptr["pasted"])
            for d in maps:
                for record, p in d.items():
                    if p == []:
                        continue
                    want.setdefault(record, []).append(("chars" if ptr.get("chars") else "keep", p))
                    pointed.setdefault(record, []).append(block)
        got = sorted(
            (
                (r, m)
                for r in want
                if r not in carried
                and (m := message(r)) is not None
                and (
                    policy.sb_raw_assistant
                    or policy.assistant != "told"
                    or is_human(m)
                    or (
                        policy.adopted_ai_max_chars > 0
                        and any(_is_adopted_anchor(b) for b in pointed.get(r, ()))
                    )
                )
            ),
            key=lambda x: (x[1].place is None, x[1].place or (0, 0), x[1].time or datetime.min),
        )
        raw_hit_set = set(raw_records)
        out = []
        for record, m in got:
            is_adopted_ai = (
                policy.assistant == "told" and not policy.sb_raw_assistant and not is_human(m)
            )
            adopter: str | None = None
            is_tail = bool(settled_tails.intersection(pointed[record]))
            if is_adopted_ai:
                adopters = [
                    b
                    for b in pointed.get(record, ())
                    if _is_adopted_anchor(b) and b not in adopted_ai_sbs
                ]
                if not adopters:
                    continue
                adopter = max(adopters, key=_rel)
                b_ptr = pointers(adopter)
                limit = policy.adopted_ai_max_chars
                given_ai: str | None = None
                if b_ptr is not None:
                    own_map = b_ptr.get("own") or {}
                    has_sub = False
                    sub_spans: list = []
                    is_chars = bool(b_ptr.get("chars"))
                    if record in own_map:
                        p_val = own_map[record]
                        if p_val == []:
                            continue
                        if p_val is not None:
                            has_sub = True
                            sub_spans.extend(p_val)
                    if not has_sub:
                        for d in b_ptr.get("parts") or ():
                            if record in d and d[record] is not None and d[record] != []:
                                has_sub = True
                                sub_spans.extend(d[record])
                    if has_sub:
                        raw_ex = (
                            cut_chars(m.text, [tuple(x) for x in sub_spans])
                            if is_chars
                            else cut(
                                m.text,
                                {tuple(x) if isinstance(x, list) else x for x in sub_spans},
                            )
                        )
                        given_ai = _trim_chars(raw_ex, limit)
                    else:
                        whole_txt = m.text.strip()
                        if len(whole_txt) <= limit:
                            given_ai = whole_txt
                        elif _sb_human_chars(adopter) < 120:
                            given_ai = _pick_adopted_paragraph(
                                unmarked(step(adopter).text), m.text, limit
                            )
                else:
                    sp = span(adopter, record)
                    if sp is not None:
                        given_ai = _trim_chars(cut(m.text, set(sp)), limit)
                    else:
                        whole_txt = m.text.strip()
                        if len(whole_txt) <= limit:
                            given_ai = whole_txt
                        elif _sb_human_chars(adopter) < 120:
                            given_ai = _pick_adopted_paragraph(
                                unmarked(step(adopter).text), m.text, limit
                            )
                if not given_ai:
                    continue
                given = given_ai
            else:
                ps = want[record]
                if m.role == "user" and record in tail_spans:
                    ps = [("chars", tail_spans[record])]
                full_user = (
                    m.role == "user"
                    and record not in tail_spans
                    and policy.user_full_under > 0
                    and len(m.text) <= policy.user_full_under
                )
                p_spans = pasted(record) if m.role == "user" else ()
                sb_pasted_ok = bool(p_spans) and any(
                    _pasted_sb_relevant(b)
                    and (has_emb or any(r in raw_hit_set for r in sources(b)))
                    for b in pointed.get(record, ())
                )
                doc_pasted_ok = bool(p_spans) and any(
                    _pasted_sb_relevant(b)
                    and len((pointers(b) or {}).get("pasted") or {}) >= 2
                    and (has_emb or any(r in raw_hit_set for r in sources(b)))
                    for b in pointed.get(record, ())
                )
                if any(p is None for _, p in ps):
                    if m.role == "user" and p_spans:
                        left_sp, _, _ = _split_own_and_pasted(m.text, None, p_spans)
                        given = own_words(
                            m.text,
                            None,
                            p_spans,
                            lang,
                            include_pasted=doc_pasted_ok or (not left_sp and sb_pasted_ok),
                        )
                    else:
                        given = m.text.strip()
                elif full_user:
                    left_sp, _, _ = _split_own_and_pasted(m.text, None, p_spans)
                    given = own_words(
                        m.text,
                        None,
                        p_spans,
                        lang,
                        include_pasted=doc_pasted_ok or (not left_sp and sb_pasted_ok),
                    )
                elif all(kind == "chars" for kind, _ in ps):
                    use_spans = [tuple(x) for _, p in ps for x in p]
                    left_sp, _, _ = _split_own_and_pasted(m.text, use_spans, p_spans)
                    given = own_words(
                        m.text,
                        use_spans,
                        p_spans,
                        lang,
                        include_pasted=doc_pasted_ok or (not left_sp and sb_pasted_ok),
                    )
                else:
                    given = cut(
                        m.text,
                        {
                            tuple(x) if isinstance(x, list) else x
                            for kind, p in ps
                            if kind == "keep"
                            for x in p
                        },
                    )
            line = f"[{at_m(m)} {who_of(m)}] {given}".replace("[ ", "[", 1)
            cost = estimate_tokens(line)
            protect = bool(tails_left) and not is_tail
            chars_left = carried_budget[0] - (reserve_chars if protect else 0)
            tokens_left = carried_tokens[0] - (reserve_tokens if protect else 0)
            if len(line) > chars_left or (policy.sb_raw_tokens and cost > tokens_left):
                if tails_left:
                    continue
                break
            carried_budget[0] -= len(line)
            carried_tokens[0] -= cost
            if is_tail:
                reserve_chars = max(0, reserve_chars - len(line))
                reserve_tokens = max(0, reserve_tokens - cost)
            carried.add(record)
            if is_adopted_ai and adopter is not None:
                adopted_ai_sbs.add(adopter)
            if policy.raw_under_sb:
                if is_adopted_ai and adopter is not None:
                    hanging.setdefault(adopter, []).append((m, line))
                else:
                    hang(pointed[record], m, line)
            else:
                out.append(line)
                if single_item and is_tail:
                    under_sb.add(record)
        tails_left.difference_update(chain)
        return ("\n" + CARRIED[lang] + "\n" + "\n".join(out)) if out else ""

    def part_summary(t: str) -> str:  # where the part sits, and what happened in it
        here = sorted(
            (b for b in known_parts[t]["members"] if step(b).text),
            key=lambda b: (*_order(step(b)), b),
        )
        a, z = (at_b(here[0]), at_b(here[-1])) if here else ("", "")
        at_span = f"[{a}{' - ' + z if z != a else ''}] " if a else ""
        return at_span + (known_parts[t].get("summary") or "")

    hits = [b for b in top if b not in seen]
    rank = {b: n for n, b in enumerate(hits)}
    extra = [b for b in extra_skeleton if b not in seen and b not in found and step(b).text]
    extra_set = set(extra)
    pathb_raw_budget = [
        policy.pathb_skeleton_chars // 2
        if policy.pathb_skeleton_chars > 0
        else policy.sb_raw_chars
    ]

    def pathb_words(extra_chain: list[str]) -> str:
        """Carry short human raw quotes for Path B spatial skeleton SBs when enabled."""
        if not extra_chain or policy.pathb_raw_max_chars <= 0 or pathb_raw_budget[0] <= 0:
            return ""
        out_lines: list[str] = []
        for b in extra_chain:
            if pathb_raw_budget[0] <= 0:
                break
            ptr = pointers(b)
            rec_entries: list[tuple[str, str, object]] = []
            if ptr is None:
                for r in sources(b):
                    rec_entries.append((r, "keep", span(b, r)))
            else:
                for d in [ptr["own"], *ptr["parts"]]:
                    for r, p in d.items():
                        if p == []:
                            continue
                        rec_entries.append((r, "chars" if ptr.get("chars") else "keep", p))
            picked: list[tuple[str, RawMessage, str]] = []
            seen_r: set[str] = set()
            for r, kind, p in rec_entries:
                if r in seen_r or r in carried:
                    continue
                m = message(r)
                if m is None or not is_human(m):
                    continue
                seen_r.add(r)
                p_spans = pasted(r) if m.role == "user" else ()
                if p is None:
                    if m.role == "user" and p_spans:
                        left_sp, _, _ = _split_own_and_pasted(m.text, None, p_spans)
                        if not left_sp:
                            continue
                        txt = cut_chars(m.text, left_sp)
                    else:
                        txt = m.text.strip()
                elif kind == "chars":
                    if m.role == "user" and p_spans:
                        left_sp, _, _ = _split_own_and_pasted(m.text, p, p_spans)
                        if not left_sp:
                            continue
                        txt = cut_chars(m.text, left_sp)
                    else:
                        txt = cut_chars(m.text, p)
                else:
                    txt = cut(m.text, {tuple(x) if isinstance(x, list) else x for x in p})
                txt = txt.strip()
                if txt:
                    picked.append((r, m, txt))
            if not picked:
                continue
            picked.sort(
                key=lambda x: (x[1].place is None, x[1].place or (0, 0), x[1].time or datetime.min)
            )
            sb_left = policy.pathb_raw_max_chars
            for r, m, txt in picked:
                if sb_left <= 0 or pathb_raw_budget[0] <= 0:
                    break
                cap = min(sb_left, pathb_raw_budget[0])
                snippet = _trim_chars(txt, cap)
                line_txt = f"[{at_m(m)} {who_of(m)}] {snippet}".replace("[ ", "[", 1)
                cost = estimate_tokens(line_txt)
                if (
                    len(snippet) > pathb_raw_budget[0]
                    or len(line_txt) > carried_budget[0]
                    or (policy.sb_raw_tokens and cost > carried_tokens[0])
                ):
                    continue
                pathb_raw_budget[0] -= len(snippet)
                sb_left -= len(snippet)
                carried_budget[0] -= len(line_txt)
                carried_tokens[0] -= cost
                carried.add(r)
                if policy.raw_under_sb:
                    hanging.setdefault(b, []).append((m, line_txt))
                else:
                    out_lines.append(line_txt)
        return "\n".join(out_lines)
    shown = (
        set(hits)
        | set(extra)
        | (set() if policy.by_stretch else between(set(hits), parents, policy.gap))
    ) - seen
    tails_left = shown & settled_tails
    if policy.raw_under_sb:
        given = downward()
        for record, m, text in given:
            owners_here = [b for b in blocks_of(record) if b in shown]
            found_here = [b for b in owners_here if b in found]
            if hang(found_here or owners_here, m, text):
                under_sb.add(record)
                carried.add(record)
    part_of: dict[str, str] = {}
    known_parts: dict[str, dict] = {}
    if policy.by_stretch:  # the SBs found, by the part of the line they are in
        known_parts = threads()
        part_of = {b: t for t, x in known_parts.items() for b in x["members"] if b in shown}
        groups = [{b for b in shown if part_of.get(b) == t} for t in set(part_of.values())]
        groups += [{b} for b in shown if b not in part_of]
    else:
        groups = pieces(shown, parents)
    if tree_of is not None:
        tree_rank: dict[int, int] = {}
        for g in groups:
            g_rank = min(rank.get(b, len(hits)) for b in g)
            for b in g:
                if (tid := tree_of(b)) is not None:
                    tree_rank[tid] = min(tree_rank.get(tid, len(hits)), g_rank)

        def group_order(g: set[str]) -> tuple:
            tids = sorted({tid for b in g if (tid := tree_of(b)) is not None})
            best_t = min(tids, key=lambda t: (tree_rank.get(t, len(hits)), t)) if tids else None
            g_rank = min(rank.get(b, len(hits)) for b in g)
            first_ord = min(_order(step(b)) for b in g)
            return (
                tree_rank.get(best_t, g_rank) if best_t is not None else g_rank,
                best_t if best_t is not None else -1,
                first_ord,
                g_rank,
            )

        ordered_groups = sorted(groups, key=group_order)
    else:
        ordered_groups = sorted(groups, key=lambda g: min(rank.get(b, len(hits)) for b in g))
    # At top_k=1 attach the first group's explicit updates to the same result, even
    # for two standalone SBs. Leave unrelated members of later stretches in place.
    inline: set[str] = set()
    if single_item and policy.by_stretch and ordered_groups:
        first = ordered_groups[0]
        inline = {s for b in first & anchors for s in settlements[b] if s in shown} - first
    for idx, group in enumerate(ordered_groups):
        group = group - inline
        if not group:
            continue
        chain = sorted(group, key=lambda b: (*_order(step(b)), b))
        best = min(rank.get(b, len(hits)) for b in group)
        head = (
            hits[best] if best < len(hits) else chain[0]
        )  # only steps between hits given elsewhere
        # only the SBs the search found carry their words; the steps the Line adds around them give
        # their own line (11-08: 50-70 SBs a question carried all their words, 80% of the readout)
        listed = words([b for b in chain if b in found]) if policy.sb_raw else ""
        if policy.sb_raw and policy.pathb_raw_max_chars > 0 and pathb_raw_budget[0] > 0:
            extra_listed = pathb_words([b for b in chain if b in extra_set and said(b)])
            if extra_listed:
                listed = (
                    f"{listed}\n{extra_listed}"
                    if listed
                    else f"\n{CARRIED[lang]}\n{extra_listed}"
                )
        # a stretch with no summary yet reads as a plain line, not an empty part header
        pid = part_of.get(chain[0])
        has_part_sum = bool(pid and (known_parts[pid].get("summary") or "").strip())
        items.append(
            {
                "id": f"line:{head}",
                "kind": "line",
                "content": (
                    PART[lang] + "\n" + part_summary(pid)
                    if has_part_sum
                    else line_head
                )
                + "\n"
                + show(chain, lambda b: b in rank, hung_under)
                + listed,
                "score": float(len(top) - best),
                "occurred_at": step(head).time,
            }
        )
        if idx == 0 and inline:
            updates = sorted(inline, key=lambda b: (*_order(step(b)), b))
            update_words = words(updates) if policy.sb_raw else ""
            items[-1]["content"] += "\n" + show(updates, hung=hung_under) + update_words
    if given is None:
        given = downward()
    rest = [g for g in given if g[0] not in under_sb]
    for n, (record, m, text) in enumerate(rest):
        items.append(
            {
                "id": f"raw:{record}",
                "kind": "source",
                "content": (raw_head + "\n" if n == 0 else "") + text,
                "score": -float(n),
                "occurred_at": m.time,
            }
        )
    if policy.raw_fill:  # fusion: the raw search fills in what the compiled Lines do not cover
        # an SB shows a summary, not the words it comes from: under "sources" an assistant's long
        # answer told in one line, or a LoCoMo nickname in a talk, never reached the answer
        stand_in = {
            r
            for b in {*top, *seen}
            if policy.fill_skip == "sources"
            or (policy.fill_skip == "single" and len(sources(b)) == 1)
            for r in sources(b)
        }
        covered = {*(g[0] for g in given), *stand_in}
        pool = (
            raw_records if fill_records is None else fill_records
        )  # P1's own list, as deep as it goes
        extra = [(r, m) for r in pool if r not in covered and (m := message(r)) is not None][
            : policy.raw_fill
        ]
        for k, (record, m) in enumerate(extra):
            text = (
                FILL[lang] + "\n" if k == 0 else ""
            ) + f"[{at_m(m)} {who_of(m)}] {m.text}".replace("[ ", "[", 1)
            items.append(
                {
                    "id": f"raw:{record}",
                    "kind": "source",
                    "content": text,
                    "score": -float(len(rest) + k),
                    "occurred_at": m.time,
                }
            )
    return items


def compose_within(question: str, ranked: Sequence[str], raw_records: Sequence[str], **kw) -> list:
    """compose; with ``readout_tokens``, the readout without the carried words is measured first,
    and they get what it leaves."""
    policy = kw.pop("policy")
    if not (policy.readout_tokens and policy.sb_raw):
        return compose(question, ranked, raw_records, policy=policy, **kw)
    rest = compose(question, ranked, raw_records, policy=replace(policy, sb_raw=False), **kw)
    used = sum(estimate_tokens(i["content"]) for i in rest)
    left = max(1, policy.readout_tokens - used)  # 0 would mean no cap
    if policy.sb_raw_tokens:
        left = min(left, policy.sb_raw_tokens)
    return compose(question, ranked, raw_records, policy=replace(policy, sb_raw_tokens=left), **kw)
