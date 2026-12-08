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

import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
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
CONFLICT = {
    "zh": (
        "【人在不同时间给出的冲突陈述：以下记录间存在显式矛盾关系且均未撤回，"
        "列出各自时间与原话供核对】"
    ),
    "en": (
        "[Conflicting statements by the person at different times: explicit unresolved"
        " contradiction links exist among the records below — review timestamps and exact words]"
    ),
}
CONFLICT_WITH = {
    "zh": "（与 {} 显式冲突）",
    "en": "(explicitly contradicts {})",
}
META_FORGOTTEN_TOMBSTONE = {
    "zh": (
        "【记忆库状态：与当前问题相关的历史记录已按用户此前的遗忘指令封存；"
        "请勿提及、复述或追问已要求遗忘的事项】"
    ),
    "en": (
        "[Memory status: Matching historical records were sealed per the person's earlier "
        "forget request; do not mention, reconstruct, or ask follow-up questions about "
        "forgotten items]"
    ),
}
META_NO_RECORDED_EVIDENCE = {
    "zh": (
        "【记忆库状态：当前用户的历史记录中未检索到与该问题相关的已存证据；"
        "请勿凭空编造未记录的过往事实】"
    ),
    "en": (
        "[Memory status: No recorded evidence matching this query was found in the person's "
        "history; do not fabricate unrecorded past facts]"
    ),
}


def policy_meta_item(kind: str, lang: str) -> dict:
    """Build a zero-score production_assistant status item (never emitted in aml_benchmark)."""
    loc = "zh" if lang == "zh" else "en"
    if kind == "forgotten_tombstone":
        return {
            "id": "meta:forgotten_tombstone",
            "content": META_FORGOTTEN_TOMBSTONE[loc],
            "score": 0.0,
        }
    if kind == "no_recorded_evidence":
        return {
            "id": "meta:no_recorded_evidence",
            "content": META_NO_RECORDED_EVIDENCE[loc],
            "score": 0.0,
        }
    raise ValueError(f"unknown policy meta kind: {kind}")
FORGOT = re.compile(
    r"\bforget\b|\bforgotten\b|忘掉|忘记|忘了", re.I
)  # an SB written as a request to forget
FORGOT_DIRECTIVE_SB_RE = re.compile(
    r"(?:"
    r"(?:ask(?:ed|s|ing)?|request(?:ed|s|ing)?|instruct(?:ed|s|ing)?|tell(?:s|ing)?|told"
    r"|want(?:ed|s)?|prefer(?:s|red)?|direct(?:ed|s)?)"
    r"[^.\n;]{0,60}\b(?:forget|disregard|ignore|erase|delete|remove|drop"
    r"|not\s+(?:remember|retain|store|use|mention|bring\s+up)|stop\s+remembering)\b"
    r"|(?:要求|让|请|嘱咐|告知)[^。\n；]{0,25}"
    r"(?:忘掉|忘记|忘了|删除|忽略|不要记住|别记住|别再提)"
    r")",
    re.I,
)
_FORGET_SHELL_RE = re.compile(
    r"\b(?:please\s+|kindly\s+)?"
    r"(?:(?:can|could|would)\s+you\s+(?:please\s+)?"
    r"|i(?:'d|\s+would|\s+want)?\s+(?:like\s+)?(?:you\s+)?to\s+)?"
    r"(?:forget|erase|delete|remove|drop|disregard|ignore|stop\s+remembering"
    r"|don'?t\s+(?:remember|bring\s+up|mention)|do\s+not\s+(?:remember|bring\s+up|mention))"
    r"(?:\s+(?:about|that|my|the|any|all|everything|anything"
    r"|what\s+i\s+(?:said|told\s+you|mentioned)"
    r"|i\s+(?:said|mentioned|told\s+you)|we\s+(?:talked|discussed)\s+about))*\b"
    r"|(?:请|帮我|麻烦)?(?:忘掉|忘记|忘了|删除|忽略|不要记住|别记住|别再提)"
    r"(?:关于|我之前说的|刚才说的|我的)?",
    re.I,
)
CHANGES = {"zh": "相对 {} 的改动（- 删去，+ 新增）", "en": "changes from {} (- removed, + added)"}
STAMP = re.compile(
    r"\[(confirmed|likely|negated|unknown|tentative|unconfirmed)(?:; [^\]]*)?\]\s*$"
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
        "thread_locate": 0,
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
        "elastic_anchors": False,
        "elastic_rel_ratio": 0.72,
        "elastic_rrf_ratio": 0.55,
        "origin_after_rel_ratio": 0.55,
        "stretch_drill_k": 0,
        "omit_singleton_stretch_summary": False,
        "hard_forget_isolation": False,
        "chronology": "auto",
        "mmr_lambda": 0.72,
        "tight_question_ai": True,
        "standing_mode": "all",
        "standing_max_chars": 1800,
        "adopted_ai_max_chars": 360,
        "pathb_skeleton_chars": 0,
        "pathb_mode": "forest",
        "pathb_min_history_chars": 200_000,
        "pathb_cross_share": 0.60,
        "pathb_raw_chars": 2400,
        "pathb_max_promoted": 4,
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
        "thread_locate": 0,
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
        "elastic_anchors": False,
        "elastic_rel_ratio": 0.72,
        "elastic_rrf_ratio": 0.55,
        "origin_after_rel_ratio": 0.55,
        "stretch_drill_k": 0,
        "omit_singleton_stretch_summary": False,
        "hard_forget_isolation": False,
        "chronology": "auto",
        "mmr_lambda": 0.72,
        "tight_question_ai": True,
        "standing_mode": "relevant",
        "standing_max_chars": 800,
        "code_diff": True,
        "adopted_ai_max_chars": 360,
        "pathb_skeleton_chars": 1200,
        "pathb_mode": "legacy",
        "pathb_min_history_chars": 0,
        "pathb_cross_share": 0.60,
        "pathb_raw_chars": 0,
        "pathb_max_promoted": 0,
        "pathb_raw_max_chars": 240,
        "readout_tokens": 1800,
    },
    "elastic": {
        "by_stretch": True,
        "raw_k": 12,
        "sb_k": 12,
        "sbs": 12,
        "reach": 3,
        "extend": 32,
        "raw_fill": 0,
        "thread_locate": 10,
        "thread_k": 0,
        "thread_sbs": 0,
        "hit_anchors": True,
        "hit_anchor_k": 0,
        "assistant": "told",
        "told_finds": False,
        "ai_rare_finds": False,
        "marks": False,
        "raw_of_sb": "hits",
        "sb_raw": True,
        "raw_under_sb": True,
        "thread_span": True,
        "forget_scope": True,
        "elastic_anchors": True,
        "elastic_rel_ratio": 0.72,
        "elastic_rrf_ratio": 0.55,
        "origin_after_rel_ratio": 0.55,
        "stretch_drill_k": 0,
        "omit_singleton_stretch_summary": True,
        "hard_forget_isolation": True,
        "chronology": "auto",
        "mmr_lambda": 0.72,
        "tight_question_ai": True,
        "standing_mode": "all",
        "standing_max_chars": 1200,
        "code_diff": True,
        "adopted_ai_max_chars": 360,
        "pathb_skeleton_chars": 0,
        "pathb_mode": "forest",
        "pathb_min_history_chars": 200_000,
        "pathb_cross_share": 0.60,
        "pathb_raw_chars": 0,
        "pathb_max_promoted": 0,
        "pathb_raw_max_chars": 0,
        "readout_tokens": 0,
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
    # scoped chronological ordering: "scoped" keeps independent stretches in relevance order while
    # ordering steps inside a stretch and across linked settled_by/after/origin chains in time
    # order; "global" orders anchor stretches chronologically; "auto" enables "global" only when
    # the question explicitly asks for chronological sequence; "rank" keeps pure rank group order
    chronology: str = "auto"
    # submodular cross-stretch MMR diversity on secondary SB anchors (< 1.0 enables diminishing
    # returns past 2 SBs of one stretch and > mmr_dup_sim unsettled near-duplicates; 1.0 disables)
    mmr_lambda: float = 0.72
    mmr_dup_sim: float = 0.88
    # tighten subordinate assistant raw on unadopted (holder="self", stance="question") SBs
    tight_question_ai: bool = True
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
    pathb_mode: str = "forest"
    pathb_cross_share: float = 0.60
    pathb_raw_chars: int = 2400
    pathb_max_promoted: int = 4
    # Horizon-adaptive gate (>0): when pathb_skeleton_chars > 0 and pathb_mode == "forest",
    # activate cross-stretch Evidence Forest once user history reaches this char horizon
    # (~50K tokens), or on explicit chronological queries / sparse direct anchor hits (< 5 SBs).
    # Set to 0 to run Evidence Forest unconditionally regardless of history length.
    pathb_min_history_chars: int = 200_000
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
    # Unbounded structural elastic readout: admit only anchors above the relevance/RRF cliff,
    # covering uncovered query entities, or connected via explicit graph edges, then expand their
    # full explicit closure with no per-record or total-token truncation.
    elastic_anchors: bool = False
    elastic_rel_ratio: float = 0.72
    elastic_rrf_ratio: float = 0.55
    # Relevance threshold ratio (relative to max_admitted_rel) when following `after` edges across
    # two stretches linked by an explicit `origin` edge. Default 0.55 matches normal cross-stretch
    # `after` gating; values < 0.55 relax crossing linked stretches.
    origin_after_rel_ratio: float = 0.55
    # >0 with elastic_anchors and thread_locate: drill top-k query-relevant active SBs from up to
    # the top-2 high-confidence compact closed stretches (members <= 12, sim >= 0.75 * best_sim)
    # as additional elastic anchor seeds when rel >= 0.55 * max_admitted_rel (0 = disabled).
    stretch_drill_k: int = 0
    # When True and a by_stretch group in `shown` holds only 1 SB, omit the repeated PART header
    # and part_summary(pid) and emit the SB and its raw words directly.
    omit_singleton_stretch_summary: bool = False
    # Hard forget isolation: physically seal FORGOT directive SBs and their source records too,
    # omitting FORGET[lang] from id="standing" (zero pink-elephant leakage).
    hard_forget_isolation: bool = False

    @classmethod
    def of(cls, value: dict | None) -> LineReadPolicy:
        raw = dict(value or {})
        profile = raw.pop("profile", None)
        if profile is not None:
            if profile not in PROFILES:
                raise ValueError("line_read profile must be 'aml', 'compact' or 'elastic'")
            raw = {**PROFILES[profile], **raw}
        policy = cls(**raw)
        if min(policy.raw_k, policy.sb_k, policy.sbs) < 1:
            raise ValueError("line_read needs positive raw_k, sb_k, sbs")
        if not (0.0 < policy.elastic_rel_ratio <= 1.0 and 0.0 < policy.elastic_rrf_ratio <= 1.0):
            raise ValueError(
                "line_read elastic_rel_ratio and elastic_rrf_ratio must be in (0, 1]"
            )
        if not (0.0 < policy.origin_after_rel_ratio <= 1.0):
            raise ValueError("line_read origin_after_rel_ratio must be in (0, 1]")
        if policy.logic_k < 0 or not 0.0 <= policy.logic_min_sim < 1.0:
            raise ValueError("line_read needs logic_k >= 0 and logic_min_sim in [0, 1)")
        if policy.adopted_ai_max_chars < 0:
            raise ValueError("line_read adopted_ai_max_chars must be >= 0")
        if policy.hit_anchor_k < 0 or policy.pathb_raw_max_chars < 0:
            raise ValueError("line_read hit_anchor_k and pathb_raw_max_chars must be >= 0")
        if policy.stretch_drill_k < 0:
            raise ValueError("line_read stretch_drill_k must be >= 0")
        if policy.assistant not in ("step", "told", "told_raw"):
            raise ValueError("line_read assistant must be 'step', 'told' or 'told_raw'")
        if policy.anchors not in ("ranked", "hits"):
            raise ValueError("line_read anchors must be 'ranked' or 'hits'")
        if policy.chronology not in ("auto", "scoped", "global", "rank"):
            raise ValueError("line_read chronology must be 'auto', 'scoped', 'global' or 'rank'")
        if not (0.0 < policy.mmr_lambda <= 1.0 and 0.0 < policy.mmr_dup_sim <= 1.0):
            raise ValueError("line_read mmr_lambda and mmr_dup_sim must be in (0, 1]")
        if not (0 <= policy.raw_near < 1 and 0 <= policy.judge < 1 and 0 <= policy.fuse_near < 1):
            raise ValueError("line_read raw_near, judge and fuse_near must be in [0, 1)")
        if policy.pathb_mode not in ("forest", "legacy"):
            raise ValueError("line_read pathb_mode must be 'forest' or 'legacy'")
        if not 0.0 <= policy.pathb_cross_share <= 1.0:
            raise ValueError("line_read pathb_cross_share must be in [0, 1]")
        if policy.pathb_raw_chars < 0 or policy.pathb_max_promoted < 0:
            raise ValueError("line_read pathb_raw_chars and pathb_max_promoted must be >= 0")
        if policy.pathb_min_history_chars < 0:
            raise ValueError("line_read pathb_min_history_chars must be >= 0")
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


def rank_blocks_scored(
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
) -> tuple[list[str], dict[str, float]]:
    """SB ids and RRF scores over route 1 (raw hit -> its SBs), route 2 (SB V_matter search),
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
    return sorted(score, key=lambda b: (-score[b], first[b])), score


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
    return rank_blocks_scored(
        raw_records,
        blocks_for_record,
        sb_hits,
        rrf_k=rrf_k,
        closest=closest,
        stretch_hits=stretch_hits,
        logic_hits=logic_hits,
        stretch_step=stretch_step,
        assistant_records=assistant_records,
        assistant_weight=assistant_weight,
        assistant_blocks=assistant_blocks,
    )[0]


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


def _norm_dt(dt: datetime) -> datetime:
    return dt.astimezone(UTC).replace(tzinfo=None) if dt.tzinfo is not None else dt


def _order(s: Step) -> tuple:
    eff = s.time if s.time is not None else s.session
    if eff is not None:
        return (0, _norm_dt(eff), s.place is None, s.place or (0, 0))
    return (1, datetime.min, s.place is None, s.place or (0, 0))


def _msg_order(m: RawMessage) -> tuple:
    eff = m.time if m.time is not None else m.session
    if eff is not None:
        return (0, _norm_dt(eff), m.place is None, m.place or (0, 0))
    return (1, datetime.min, m.place is None, m.place or (0, 0))


def _chrono_strictly_before(early: Step, late: Step) -> bool:
    e_eff = early.time if early.time is not None else early.session
    l_eff = late.time if late.time is not None else late.session
    if e_eff is not None and l_eff is not None:
        en, ln = _norm_dt(e_eff), _norm_dt(l_eff)
        if en != ln:
            return en < ln
        if early.place is not None and late.place is not None:
            return early.place < late.place
        return False
    if early.place is not None and late.place is not None:
        return early.place < late.place
    return False


_OPTION_LINE_RE = re.compile(r"^\s*(?:\([a-hA-H1-8]\)|[a-hA-H1-8][.)])\s+")
_CHRONO_QUERY_RE = re.compile(
    r"\bchronological(?:ly)?\b"
    r"|\b(?:in\s+)?what\s+order\s+(?:did|were|was|do|have|had)\b"
    r"|\b(?:order|sequence)\s+of\s+(?:the\s+|my\s+|our\s+)?events\b"
    r"|\bfrom\s+(?:earliest|oldest|first)\s+to\s+(?:latest|newest|most\s+recent|last)\b"
    r"|\bfrom\s+(?:latest|newest|most\s+recent|last)\s+to\s+(?:earliest|oldest|first)\b"
    r"|\b(?:order|arrange|sort|list)\s+(?:these|the|all|my|our)\s+events\b"
    r"|按时间顺序|时间先后顺序|先后顺序|发生顺序|按先后排列|时间线顺序",
    re.I,
)
_TEMPORAL_SPAN_QUERY_RE = re.compile(
    r"\b(?:how\s+(?:long|many\s+(?:days?|weeks?|months?|years?|hours?|minutes?|times?))"
    r"|(?:days?|weeks?|months?|years?|hours?)\s+(?:between|apart|after|before|later|earlier)"
    r"|before\s+or\s+after|earlier\s+or\s+later"
    r"|which\s+(?:came|happened|occurred)\s+(?:first|earlier|later|before|after)"
    r"|between\s+.{1,60}\s+and\s+|elapsed|duration|time\s+(?:span|gap|passed|between)"
    r"|when\s+did|what\s+date|how\s+much\s+time|timeline|order\s+in\s+which)\b"
    r"|(?:多久|几天|几周|几个月|几年|间隔|相隔|先后|哪件事先|什么时候|哪一天|日期)",
    re.I,
)
_ASKS_ASSISTANT_RE = re.compile(
    r"\b(?:assistant|chatbot|ai)\s+(?:recommend|suggest|explain|advise|propose|mention|list"
    r"|provide|tell|told|gave|give|show|wrote|write|said|say)"
    r"|\b(?:what|which)\s+(?:(?:\w+\s+){0,3})did\s+(?:the\s+)?(?:assistant|ai|you)\s+"
    r"(?:recommend|suggest|explain|advise|propose|mention|list|provide|tell|give|show|write|say)\b"
    r"|\bdid\s+(?:the\s+)?(?:assistant|ai|you)\s+"
    r"(?:recommend|suggest|explain|advise|propose|mention|list|provide|tell|give|show|write|say)\b"
    r"|\b(?:your|assistant'?s)\s+"
    r"(?:recommendations?|suggestions?|explanations?|advice)\b"
    r"|\byou\s+(?:recommended|suggested|explained|advised|proposed|listed|provided"
    r"|told\s+me|gave\s+me|showed\s+me)\b"
    r"|助手.*(?:建议|推荐|解释|提到|给出|提供|说|列举)"
    r"|你(?:当时|之前|曾)?(?:建议|推荐|解释|给出|提供|列举)",
    re.I,
)
_ASKS_USER_ADOPTION_RE = re.compile(
    r"\b(?:did\s+(?:i|we)|which\s+(?:\w+\s+){0,3}did\s+(?:i|we)"
    r"|what\s+(?:\w+\s+){0,3}did\s+(?:i|we)|how\s+did\s+(?:i|we))\b"
    r"[^?\n]{0,80}\b(?:choose|chose|decide|decided|adopt|adopted|pick|picked|select|selected"
    r"|end\s+up\s+(?:using|with|choosing)|settle\s+on|go\s+with|went\s+with"
    r"|configure|configured|integrate|integrated|implement|implemented"
    r"|install|installed|subscribe|subscribed)\b"
    r"|\bdo\s+(?:i|we)\s+(?:currently\s+)?(?:use|subscribe\s+to)\b"
    r"|(?:我|我们)(?:最终|后来|到底|有没有|是否)?(?:选择|选用|决定用|采用|配置|接入|安装|订阅)",
    re.I,
)
_QUESTION_FILLER_WORDS = frozenset(
    {
        "use", "used", "using", "choose", "chose", "chosen", "decide", "decided", "pick",
        "picked", "adopt", "adopted", "select", "selected", "summarize", "summary", "discussion",
        "discussed", "conversation", "chat", "talk", "talked", "history", "session", "sessions",
        "tell", "explain", "describe", "overview", "recap", "main", "key", "points", "details",
        "based", "according", "configure", "configured", "setup", "set", "end", "ended",
    }
)
_FORGET_META_WORDS = _QUERY_STOPWORDS | frozenset(
    {
        "person", "user", "assistant", "agent", "speaker", "ask", "asks", "asked", "asking",
        "request", "requests", "requested", "tell", "tells", "told", "say", "says", "said",
        "mention", "mentions", "mentioned", "share", "shares", "shared", "note", "notes", "noted",
        "state", "states", "stated", "forget", "forgets", "forgot", "forgotten", "forgetting",
        "ignore", "ignoring", "disregard", "erase", "delete", "remove", "drop", "omit", "avoid",
        "stop", "bring", "bringing", "earlier", "previous", "previously", "prior", "before",
        "anymore", "longer", "never", "dont", "don", "please", "want", "wants", "wanted", "like",
        "likes", "liked", "love", "loves", "loved", "prefer", "prefers", "preferred", "preference",
        "preferences", "detail", "details", "information", "info", "fact", "facts", "thing",
        "things", "topic", "topics", "about", "regarding", "concerning", "related", "confirmed",
        "likely", "unknown", "negated", "happened", "remember", "remembering", "keep", "keeping",
        "用户", "助手", "要求", "请求", "请", "忘掉", "忘记", "忘了", "忽略", "删除", "抹掉",
        "不要", "别再", "不再", "以前", "之前", "先前", "刚才", "提到", "说过", "告诉", "喜欢",
        "偏好", "习惯", "事情", "信息", "细节", "内容", "关于", "相关", "记住",
    }
)


def question_stem(question: str) -> str:
    """Return the question text without appended multiple-choice option blocks."""
    lines: list[str] = []
    for idx, line in enumerate(question.splitlines()):
        if idx > 0 and _OPTION_LINE_RE.match(line):
            break
        lines.append(line)
    return "\n".join(lines)[:600]


def is_chronological_query(question: str) -> bool:
    """True only when the question stem explicitly asks for chronological/event ordering."""
    return bool(_CHRONO_QUERY_RE.search(question_stem(question)))


def _is_temporal_or_order_query(question: str) -> bool:
    """True for chronological ordering or temporal-span / comparison queries."""
    stem = question_stem(question)
    return bool(_CHRONO_QUERY_RE.search(stem) or _TEMPORAL_SPAN_QUERY_RE.search(stem))


def query_asks_assistant(question: str) -> bool:
    """True when the question stem asks what the assistant recommended, suggested, or explained."""
    return bool(_ASKS_ASSISTANT_RE.search(question_stem(question)))


def query_asks_user_adoption(question: str) -> bool:
    """True when the question stem asks what the user chose/adopted/configured (not assistant)."""
    stem = question_stem(question)
    if _ASKS_ASSISTANT_RE.search(stem):
        return False
    return bool(_ASKS_USER_ADOPTION_RE.search(stem))


def substantive_query_tokens(question: str, *, stem_only: bool = True) -> set[str]:
    src = question_stem(question) if stem_only else question[:4096]
    return {
        t
        for t in lexical_tokens(src)
        if len(t) > 1 and t not in _QUERY_STOPWORDS and t not in _QUESTION_FILLER_WORDS
    }


def select_diverse_anchors(
    ranked: Sequence[str],
    k: int,
    *,
    part_of: Callable[[str], str] = lambda _: "",
    step_text: Callable[[str], str] = lambda _: "",
    similarity: Callable[[str, str], float] | None = None,
    settled_with: Callable[[str], Sequence[str]] = lambda _: (),
    mmr_lambda: float = 0.72,
    dup_sim: float = 0.88,
    rrf_k: int = 60,
    head: int = 2,
) -> list[str]:
    """Reorder ``ranked`` so ``ranked[:k]`` balances relevance with cross-stretch submodular
    diversity, keeping the top ``head`` hits and never penalizing settled updates."""
    items = list(dict.fromkeys(ranked))
    if mmr_lambda >= 1.0 or k <= 1 or len(items) <= max(head, 2):
        return items
    pool_n = min(len(items), max(k * 3, 24))
    pool = items[:pool_n]
    rest_tail = items[pool_n:]
    keep_head = min(head, k, len(pool))
    selected = list(pool[:keep_head])
    remaining = list(enumerate(pool[keep_head:], start=keep_head))
    linked: dict[str, set[str]] = {b: set(settled_with(b)) - {b} for b in pool}
    tok_cache: dict[str, set[str]] = {}

    def _is_linked(a: str, b: str) -> bool:
        return b in linked.get(a, ()) or a in linked.get(b, ())

    def _lex_sim(a: str, b: str) -> float:
        for x in (a, b):
            if x not in tok_cache:
                first = STAMP.sub("", (step_text(x) or "").split("\n")[0])
                tok_cache[x] = {
                    t for t in lexical_tokens(first) if len(t) > 1 and t not in _QUERY_STOPWORDS
                }
        ta, tb = tok_cache[a], tok_cache[b]
        if len(ta) < 4 or len(tb) < 4:
            return 0.0
        return len(ta & tb) / math.sqrt(len(ta) * len(tb))

    def _sim(a: str, b: str) -> float:
        if similarity is not None:
            return float(similarity(a, b))
        return _lex_sim(a, b)

    stretch_counts: dict[str, int] = {}
    for s in selected:
        if st := part_of(s):
            stretch_counts[st] = stretch_counts.get(st, 0) + 1

    while len(selected) < k and remaining:
        best_pos = 0
        best_key = (-1e9, 0)
        for pos, (orig_idx, cand) in enumerate(remaining):
            base = (rrf_k + 1.0) / (rrf_k + orig_idx + 1.0)
            if any(_is_linked(cand, s) for s in selected):
                red = 0.0
            else:
                st = part_of(cand)
                c = stretch_counts.get(st, 0) if st else 0
                red_stretch = (
                    0.0 if c == 0 else (0.10 if c == 1 else min(1.0, 0.75 + 0.12 * (c - 2)))
                )
                max_sim = max(
                    (_sim(cand, s) for s in selected if not _is_linked(cand, s)), default=0.0
                )
                red_dup = 1.0 if max_sim > dup_sim else 0.0
                red = max(red_stretch, red_dup)
            score = mmr_lambda * base - (1.0 - mmr_lambda) * red
            cand_key = (score, -orig_idx)
            if cand_key > best_key:
                best_key = cand_key
                best_pos = pos
        _, chosen = remaining.pop(best_pos)
        selected.append(chosen)
        if st := part_of(chosen):
            stretch_counts[st] = stretch_counts.get(st, 0) + 1
    return [*selected, *(c for _, c in remaining), *rest_tail]


_STANDING_FORMAT_SYM_RE = re.compile(
    r"[`*_#|>{}\[\]•→✓✗✅❌]|^\s*[-*]\s",
    re.M,
)
_ELASTIC_GENERIC_WORDS = frozenset(
    {
        "name", "named", "called", "price", "cost", "much", "many", "date", "time", "day",
        "month", "year", "status", "result", "reason", "detail", "details", "info",
        "information", "list", "compare", "comparison", "both", "all", "current", "currently",
        "latest", "recent", "first", "last", "final", "history", "step", "steps", "event",
        "events", "plan", "plans", "preference", "preferences", "rule", "rules", "change",
        "changed", "update", "updated", "difference", "between", "about", "regarding",
        "多少", "几个", "哪里", "哪儿", "何时", "哪天", "什么时候", "什么", "怎么", "如何",
        "是否", "有没有", "名字", "名称", "叫什么", "价格", "多少钱", "费用", "时间", "日期",
        "结果", "原因", "情况", "问题", "内容", "信息", "细节", "过程", "经过", "清单",
        "列表", "全部", "所有", "比较", "对比", "总结", "列举", "请问", "一下", "目前",
        "现在", "最新", "最初", "最后", "最终", "之前", "以前", "后来", "变化", "进展",
        "状态", "安排", "计划", "偏好", "习惯", "规则", "决定", "区别", "分别",
    }
)
_FORGET_PREFIX_EN_RE = re.compile(
    r"^(?:(?:please|kindly|hey|hi|ok(?:ay)?|also|and)\s+)*"
    r"(?:(?:can|could|would|will)\s+you\s+(?:please\s+)?)?"
    r"(?:i(?:'d|\s+would)?\s+(?:like|want)\s+you\s+to\s+)?"
    r"(?:the\s+person\s+(?:asks|requests|tells)\s+(?:the\s+assistant\s+)?to\s+)?"
    r"(?:(?:please\s+)?(?:do\s+not|don'?t|never|stop)\s+(?:remember(?:ing)?|keep(?:ing)?|mention(?:ing)?|bring(?:ing)?\s+up)\s+"
    r"|(?:please\s+)?(?:forget|erase|delete|remove|drop|disregard|ignore)\s+)"
    r"(?:everything\s+)?(?:about\s+|regarding\s+|concerning\s+)?"
    r"(?:what\s+i\s+(?:said|told\s+you|mentioned|shared|noted)\s+(?:earlier\s+|before\s+|previously\s+)?"
    r"(?:about\s+|regarding\s+)?|the\s+fact\s+that\s+|that\s+|my\s+(?:earlier|previous|prior|old)\s+|their\s+(?:earlier|previous|prior|old)\s+)?",
    re.I,
)
_FORGET_PREFIX_ZH_RE = re.compile(
    r"^(?:(?:请|麻烦|帮我|还有|另外|顺便|人(?:要求|请求|让)(?:助手)?)\s*)*"
    r"(?:(?:能不能|可不可以|可以)?(?:帮我)?)?"
    r"(?:忘掉|忘记|忘了|抹掉|删掉|删除|忽略|不要再记(?:住|得)?|别再记(?:住|得)?|不再记(?:住|得)?|不要记(?:住|得)?)"
    r"(?:掉)?(?:我(?:之前|以前|先前|刚才|上次)?(?:说的|提过的|提到的|告诉你的|讲的)?|关于|有关|之前(?:说的|提到的)?|以前(?:说的|提到的)?)?",
    re.I,
)


def _is_forget_directive_sb(sb_text: str, *, is_standing: bool) -> bool:
    """True when an SB expresses a user directive to forget/erase/ignore something (avoiding
    ordinary statements like 'I forgot my keys')."""
    if not sb_text:
        return False
    first = STAMP.sub("", sb_text.split("\n")[0])
    if is_standing and FORGOT.search(first):
        return True
    return bool(FORGOT_DIRECTIVE_SB_RE.search(first))


def _strip_forget_prefix(text: str) -> str:
    """Strip leading English/Chinese imperative forget prefixes and shells to isolate target."""
    if not text:
        return ""
    sents = re.split(r"(?<=[.!?。！？\n])\s+", text.strip())
    f_sents = [s for s in sents if FORGOT.search(s) or FORGOT_DIRECTIVE_SB_RE.search(s)]
    cleaned = (" ".join(f_sents) if f_sents else text).strip()
    for _ in range(3):
        prev = cleaned
        cleaned = _FORGET_PREFIX_EN_RE.sub("", cleaned).strip(" \t\r\n.,;:!?\"'“”‘’。，；：！？")
        cleaned = _FORGET_PREFIX_ZH_RE.sub("", cleaned).strip(" \t\r\n.,;:!?\"'“”‘’。，；：！？")
        cleaned = _FORGET_SHELL_RE.sub(" ", cleaned).strip(" \t\r\n.,;:!?\"'“”‘’。，；：！？")
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        if cleaned == prev:
            break
    return cleaned


def _extract_proper_or_numeric_tokens(text: str) -> set[str]:
    """Extract numeric tokens, quoted identifiers, acronyms, and non-initial capitalized words."""
    out: set[str] = set()
    for m in re.finditer(r"\d+(?:[.,:/-]\d+)*[%‰℃°]?", text):
        for tok in lexical_tokens(m.group(0)):
            if tok:
                out.add(tok)
    for m in re.finditer(r"[「『\"'“‘`]\s*([^「『\"'”’`]{1,32}?)\s*[」』\"'”’`]", text):
        for tok in lexical_tokens(m.group(1)):
            if len(tok) > 1 and tok not in _QUERY_STOPWORDS:
                out.add(tok)
    for m in re.finditer(
        r"(?<![A-Za-z0-9_])[A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)+(?![A-Za-z0-9_])", text
    ):
        for tok in lexical_tokens(m.group(0)):
            if len(tok) > 1 and tok not in _QUERY_STOPWORDS:
                out.add(tok)
    # Capitalized proper nouns / acronyms (skip index-0 word unless all-caps acronym or CamelCase)
    for m in re.finditer(r"\b([A-Z][A-Za-z0-9]*)\b", text):
        w = m.group(1)
        is_start = m.start() == 0 or text[: m.start()].rstrip().endswith((".", "!", "?", "\n"))
        is_acronym_or_camel = (len(w) >= 2 and w.isupper()) or any(c.isupper() for c in w[1:])
        if (not is_start or is_acronym_or_camel) and len(w) >= 2:
            low = w.casefold()
            if low not in _QUERY_STOPWORDS and low not in _QUESTION_FILLER_WORDS:
                out.add(low)
    return out


def select_elastic_anchors(
    question: str,
    ranked: Sequence[str],
    hit_blocks: Sequence[str],
    *,
    policy: LineReadPolicy,
    step: Callable[[str], Step],
    sources: Callable[[str], Sequence[str]],
    pointers: Callable[[str], dict | None] = lambda _: None,
    message: Callable[[str], RawMessage | None] = lambda _: None,
    parents: Callable[[str], Sequence[str]] = lambda _: (),
    children: Callable[[str], Sequence[str]] = lambda _: (),
    successors: Callable[[str], Sequence[str]] = lambda _: (),
    conflicts: Callable[[str], Sequence[str]] = lambda _: (),
    relevance: Callable[[str], float] = lambda _: 0.0,
    rrf_scores: dict[str, float] | None = None,
    priority_anchors: Sequence[str] = (),
    sealed_blocks: set[str] | frozenset[str] = frozenset(),
    threads: Callable[[], dict[str, dict]] | None = None,
    drill_candidates: Sequence[str] = (),
) -> tuple[list[str], list[str]]:
    """Unbounded structural elastic anchor selection:
    1) Unconditionally admit rank-1 anchor (`ranked[0]`) and rank-1 `priority_anchors`.
    2) Admit subsequent candidates only if above the relevance/RRF cliff, covering an uncovered
       specific entity/numeric query token, or explicitly linked via parents/children/successors/
       conflicts to an already-admitted anchor.
    3) Expand the full unbounded explicit graph closure (parents, children, successors, conflicts)
       around `admitted` (excluding `sealed_blocks`)."""
    from collections import deque

    from mr_mem_aml.source_store import named_speaker

    def _is_human_msg(m: RawMessage) -> bool:
        return m.role == "user" or bool(named_speaker(m.speaker)) or m.role not in (
            "assistant",
            "system",
        )

    def _ok(b: str) -> bool:
        return b not in sealed_blocks and bool(step(b).text)

    pool_raw = [
        b
        for b in dict.fromkeys([*ranked[: policy.sbs], *hit_blocks])
        if _ok(b)
    ]
    if not pool_raw:
        return [], []

    admitted: list[str] = []
    admitted_set: set[str] = set()
    first_ranked = next((b for b in ranked if _ok(b)), None)
    if first_ranked is not None:
        admitted.append(first_ranked)
        admitted_set.add(first_ranked)
    else:
        admitted.append(pool_raw[0])
        admitted_set.add(pool_raw[0])
    for pa in priority_anchors:
        if _ok(pa) and pa not in admitted_set:
            admitted.append(pa)
            admitted_set.add(pa)

    def _block_tokens(b: str) -> set[str]:
        toks = set(lexical_tokens(STAMP.sub("", step(b).text.split("\n")[0])))
        ptr = pointers(b)
        if ptr and ptr.get("chars") and isinstance(ptr.get("own"), dict):
            for r, sp in ptr["own"].items():
                if sp == []:
                    continue
                if (m := message(r)) is not None and _is_human_msg(m):
                    toks.update(lexical_tokens(cut_chars(m.text, sp)))
        else:
            for r in sources(b):
                if (m := message(r)) is not None and _is_human_msg(m):
                    toks.update(lexical_tokens(m.text))
        return toks

    cand_toks: dict[str, set[str]] = {
        b: _block_tokens(b) for b in dict.fromkeys([*admitted, *pool_raw])
    }
    stem = question_stem(question)
    q_subst = substantive_query_tokens(question, stem_only=True) - _ELASTIC_GENERIC_WORDS
    proper_num = _extract_proper_or_numeric_tokens(stem) - _ELASTIC_GENERIC_WORDS
    df: dict[str, int] = {}
    for b in pool_raw:
        for t in cand_toks[b]:
            if t in q_subst:
                df[t] = df.get(t, 0) + 1
    rare_cap = 1 if len(pool_raw) <= 4 else 2
    q_specific = {
        t
        for t in (q_subst | proper_num)
        if any(c.isdigit() for c in t)
        or t in proper_num
        or (0 < df.get(t, 0) <= rare_cap and len(t) >= 2)
    }

    covered_tokens: set[str] = set()
    for a in admitted:
        covered_tokens.update(cand_toks[a])

    rel_cache: dict[str, float] = {b: float(relevance(b) or 0.0) for b in cand_toks}
    max_admitted_rel = max((rel_cache[a] for a in admitted), default=0.0)
    has_emb = max_admitted_rel > 0.0 or any(v > 0.0 for v in rel_cache.values())
    top_rrf = float(rrf_scores.get(admitted[0], 0.0)) if rrf_scores else 0.0

    sb_to_part: dict[str, str] = {}
    linked_stretches: set[tuple[str, str]] = set()
    if threads is not None:
        for tid, info in (threads() or {}).items():
            for mb in info.get("members") or ():
                sb_to_part[mb] = tid
            orig = info.get("origin")
            if isinstance(orig, dict):
                orig_tid = orig.get("thread")
                if isinstance(orig_tid, str) and orig_tid and orig_tid != tid:
                    linked_stretches.add((tid, orig_tid))
                    linked_stretches.add((orig_tid, tid))

    def _same_stretch(a: str, b: str) -> bool:
        pa = sb_to_part.get(a)
        return bool(pa and pa == sb_to_part.get(b))

    def _edge_connected(b: str) -> bool:
        # Only admit unconditional semantic kernel edges (`updates`/`settles`, `contradicts`)
        # into `admitted` (`"both"`-mode BFS seeds). Leave `after` (`parents`/`children`) edges
        # strictly to the directional closure below so a low-relevance parent in `pool_raw` can
        # never become a `"both"`-mode hub that backflows into unrelated sibling branches or
        # cross-Stretch chains.
        b_strong = set(successors(b)) | set(conflicts(b))
        if b_strong & admitted_set:
            return True
        return any(b in successors(a) or b in conflicts(a) for a in admitted_set)

    eff_rel_ratio = (
        min(policy.elastic_rel_ratio, 0.55)
        if _is_temporal_or_order_query(question)
        else policy.elastic_rel_ratio
    )
    for b in pool_raw:
        if b in admitted_set:
            continue
        cond_a = (
            (rel_cache[b] >= eff_rel_ratio * max_admitted_rel)
            if has_emb and max_admitted_rel > 0.0
            else (
                bool(rrf_scores)
                and top_rrf > 0.0
                and float(rrf_scores.get(b, 0.0)) >= policy.elastic_rrf_ratio * top_rrf
            )
        )
        uncovered = q_specific - covered_tokens
        cond_b = bool(uncovered and (uncovered & cand_toks[b]))
        cond_c = _edge_connected(b)
        if cond_a or cond_b or cond_c:
            admitted.append(b)
            admitted_set.add(b)
            covered_tokens.update(cand_toks[b])
            if rel_cache[b] > max_admitted_rel:
                max_admitted_rel = rel_cache[b]

    # Explicit graph closure around admitted anchors:
    # - `successors` (updates/settles) & `conflicts` (contradicts): 100% unconditional full closure.
    # - `parents` / `children` (`after` edges): directional (no parent->sibling-child backflow);
    #   within the same Stretch traverse freely along the unidirectional chain, while cross-Stretch
    #   hops require relevance >= 0.55 * max_admitted_rel (or direct 1-hop from admitted when no
    #   embedding model is configured) to prevent multi-session hairball explosions.
    def _rel_of(b: str) -> float:
        if b not in rel_cache:
            rel_cache[b] = float(relevance(b) or 0.0)
        return rel_cache[b]

    if policy.stretch_drill_k > 0 and drill_candidates:
        for b in drill_candidates:
            if b in admitted_set or not _ok(b):
                continue
            if has_emb and max_admitted_rel > 0.0 and _rel_of(b) < 0.55 * max_admitted_rel:
                continue
            admitted.append(b)
            admitted_set.add(b)

    def _can_follow_after(cur: str, nxt: str) -> bool:
        if _same_stretch(cur, nxt):
            return True
        if has_emb and max_admitted_rel > 0.0:
            pa, pb = sb_to_part.get(cur), sb_to_part.get(nxt)
            if (
                policy.origin_after_rel_ratio < 0.55
                and pa
                and pb
                and (pa, pb) in linked_stretches
            ):
                return _rel_of(nxt) >= policy.origin_after_rel_ratio * max_admitted_rel
            return _rel_of(nxt) >= 0.55 * max_admitted_rel
        return cur in admitted_set

    closure = list(admitted)
    closure_set = set(admitted)
    visited_modes: dict[str, set[str]] = {a: {"both"} for a in admitted}
    queue: deque[tuple[str, str]] = deque((a, "both") for a in admitted)

    def _enqueue(nxt: str, mode: str) -> None:
        if not _ok(nxt):
            return
        if nxt not in closure_set:
            closure_set.add(nxt)
            closure.append(nxt)
        modes = visited_modes.setdefault(nxt, set())
        if mode not in modes:
            modes.add(mode)
            queue.append((nxt, mode))

    while queue:
        cur, mode = queue.popleft()
        # 1) Unconditional full closure over settlements/updates and conflicts
        for nxt in (*successors(cur), *conflicts(cur)):
            _enqueue(nxt, "rel")
        # 2) Directional after-edges (never climb parent then descend into sibling child)
        if mode in ("both", "rel", "up"):
            for nxt in parents(cur):
                if _can_follow_after(cur, nxt):
                    _enqueue(nxt, "up")
        if mode in ("both", "rel", "down"):
            for nxt in children(cur):
                if _can_follow_after(cur, nxt):
                    _enqueue(nxt, "down")
    return admitted, closure


def forgotten_targets(
    standing: Sequence[str],
    candidate_blocks: Sequence[str],
    candidate_records: Sequence[str] = (),
    *,
    step: Callable[[str], Step],
    sources: Callable[[str], Sequence[str]],
    pointers: Callable[[str], dict | None] = lambda _: None,
    message: Callable[[str], RawMessage | None] = lambda _: None,
    blocks_of: Callable[[str], Sequence[str]] = lambda _: (),
    similarity: Callable[[str, str], float] | None = None,
    explicit_forgotten: Sequence[tuple[str, str]] = (),
    hard_isolation: bool = False,
    embed_text: Callable[[str], Sequence[float]] | None = None,
    matter_text: Callable[[str], str] | None = None,
    all_records: Sequence[str] = (),
    parents: Callable[[str], Sequence[str]] = lambda _: (),
    threads: Callable[[], dict[str, dict]] | None = None,
) -> tuple[set[str], set[str]]:
    """Identify earlier SBs and records whose raw words are sealed by an un-reaffirmed forget
    directive (explicit `forgets` / ARCHIVED lifecycle or compiled/standing `FORGOT` SB).
    When ``hard_isolation`` is True, also seal FORGOT directive SBs and their source/ack records
    for zero pink-elephant readout. Physical stores remain untouched."""
    from mr_mem_aml.source_store import named_speaker

    standing_set = set(standing)
    all_blocks = [
        b
        for b in dict.fromkeys([*standing, *candidate_blocks])
        if (st := step(b)) is not None and st.text
    ]
    forget_sbs = sorted(
        [
            b
            for b in all_blocks
            if (st := step(b)) is not None
            and _is_forget_directive_sb(st.text, is_standing=(b in standing_set))
        ],
        key=lambda b: (*_order(step(b)), b),
    )
    explicit_pairs = [
        (t, by) for t, by in explicit_forgotten if t
    ]
    if not forget_sbs and not explicit_pairs:
        return set(), set()
    forget_set = set(forget_sbs) | {by for _, by in explicit_pairs if by}

    def _is_human_msg(m: RawMessage) -> bool:
        return m.role == "user" or bool(named_speaker(m.speaker)) or m.role not in (
            "assistant",
            "system",
        )

    def _subst_tokens(text: str) -> set[str]:
        return {t for t in lexical_tokens(text) if len(t) > 1 and t not in _FORGET_META_WORDS}

    line_tok_cache: dict[str, set[str]] = {}
    cand_tok_cache: dict[str, set[str]] = {}
    vec_cache: dict[str, tuple[float, ...]] = {}

    def _cos_text(a: str, b: str) -> float:
        if embed_text is None or not a.strip() or not b.strip():
            return 0.0
        for s in (a, b):
            if s not in vec_cache:
                vec_cache[s] = tuple(float(x) for x in embed_text(s))
        va, vb = vec_cache[a], vec_cache[b]
        if not va or len(va) != len(vb):
            return 0.0
        dot = sum(x * y for x, y in zip(va, vb, strict=False))
        na = math.sqrt(sum(x * x for x in va))
        nb = math.sqrt(sum(y * y for y in vb))
        return dot / (na * nb) if na > 0.0 and nb > 0.0 else 0.0

    def _line_tokens(b: str) -> set[str]:
        """Target tokens strictly from the SB's compiled first-line person clause (never pooling
        unrelated sentences from a multi-topic raw turn)."""
        if b in line_tok_cache:
            return line_tok_cache[b]
        st = step(b)
        if st is None or not st.text:
            line_tok_cache[b] = set()
            return set()
        first = STAMP.sub("", st.text.split("\n")[0])
        person_clause = first.split("; the assistant")[0].split("，助手")[0]
        toks = _subst_tokens(person_clause)
        line_tok_cache[b] = toks
        return toks

    def _forget_object_phrase(f_sb: str) -> str:
        """Extract the forgotten object phrase strictly from `f_sb`'s own human raw span
        (`ptr['own']`), stripping English/Chinese imperative forget prefixes."""
        parts: list[str] = []
        ptr = pointers(f_sb)
        if ptr and ptr.get("chars") and isinstance(ptr.get("own"), dict):
            for r, sp in ptr["own"].items():
                if sp == []:
                    continue
                if (m := message(r)) is not None and _is_human_msg(m):
                    seg = cut_chars(m.text, sp).strip()
                    if seg:
                        parts.append(_strip_forget_prefix(seg))
        elif ptr is None:
            for r in sources(f_sb):
                if (m := message(r)) is not None and _is_human_msg(m):
                    seg = m.text.strip()
                    if seg:
                        parts.append(_strip_forget_prefix(seg))
        raw_obj = " ".join(p for p in parts if p).strip()
        if raw_obj:
            return raw_obj
        st = step(f_sb)
        if st is not None and st.text:
            first = STAMP.sub("", st.text.split("\n")[0])
            person_clause = first.split("; the assistant")[0].split("，助手")[0]
            return _strip_forget_prefix(person_clause)
        return ""

    def _cand_tokens(b: str) -> set[str]:
        if b in cand_tok_cache:
            return cand_tok_cache[b]
        toks = set(_line_tokens(b))
        ptr = pointers(b)
        if ptr and ptr.get("chars") and isinstance(ptr.get("own"), dict):
            for r, sp in ptr["own"].items():
                if sp == []:
                    continue
                if (m := message(r)) is not None and _is_human_msg(m):
                    toks |= _subst_tokens(cut_chars(m.text, sp))
        else:
            for r in sources(b):
                if (m := message(r)) is not None and _is_human_msg(m):
                    toks |= _subst_tokens(m.text)
        cand_tok_cache[b] = toks
        return toks

    def _cand_matter(b: str) -> str:
        if matter_text is not None:
            mt = matter_text(b)
            if mt:
                return mt
        st = step(b)
        return STAMP.sub("", st.text.split("\n")[0]).strip() if st and st.text else ""

    sealed_blocks: set[str] = {t for t, _ in explicit_pairs}
    sealed_records: set[str] = set()
    stretch_members_by_sb: dict[str, list[str]] = {}
    if threads is not None:
        for _tid, info in (threads() or {}).items():
            mems = [
                b for b in (info.get("members") or ()) if (st := step(b)) is not None and st.text
            ]
            if len(mems) >= 2:
                ordered = sorted(mems, key=lambda b: (*_order(step(b)), b))
                for b in ordered:
                    stretch_members_by_sb[b] = ordered

    def _is_long_proper(t: str) -> bool:
        return (len(t) >= 4) or (len(t) >= 2 and any(ord(c) > 127 for c in t))

    def _matches_toks(
        target_toks: set[str],
        cand_toks: set[str],
        cand_b: str | None = None,
    ) -> bool:
        if not target_toks:
            return False
        shared = target_toks & cand_toks
        if not shared:
            return False
        cov = len(shared) / len(target_toks)
        if len(target_toks) >= 2:
            return len(shared) >= 2 and cov >= 0.55
        single = next(iter(target_toks))
        if _is_long_proper(single):
            return single in cand_toks
        return cand_b is not None and bool(target_toks & _line_tokens(cand_b))

    def _num_conflict(o_toks: set[str], l_toks: set[str], ctoks: set[str]) -> bool:
        o_nums = {t for t in (o_toks | l_toks) if any(ch.isdigit() for ch in t)}
        return bool(o_nums and not (o_nums <= ctoks))

    def _matches(
        obj_phrase: str,
        obj_toks: set[str],
        line_toks: set[str],
        f_sb: str,
        cand_toks: set[str],
        cand_b: str | None = None,
    ) -> bool:
        if _num_conflict(obj_toks, line_toks, cand_toks):
            return False
        if _matches_toks(obj_toks, cand_toks, cand_b) or _matches_toks(
            line_toks, cand_toks, cand_b
        ):
            return True
        if cand_b is not None and embed_text is not None and obj_phrase:
            if _cos_text(obj_phrase, _cand_matter(cand_b)) >= 0.58:
                return True
        if cand_b is not None and similarity is not None:
            union_toks = obj_toks | line_toks
            shared = union_toks & cand_toks
            if shared:
                sim = similarity(cand_b, f_sb)
                if len(union_toks) >= 2:
                    cov = len(shared) / len(union_toks)
                    if len(shared) >= 2 and cov >= 0.55 and sim >= 0.58:
                        return True
                    return len(shared) >= 1 and sim >= 0.85
                return len(shared) >= 1 and sim >= 0.82
        return False

    def _is_reaffirmed(
        f_step: Step,
        f_sb: str,
        obj_phrase: str,
        obj_toks: set[str],
        line_toks: set[str],
        target_b: str | None = None,
    ) -> bool:
        union_toks = obj_toks | line_toks
        for b in all_blocks:
            if b in forget_set or b == target_b:
                continue
            bs = step(b)
            if bs is None or _is_forget_directive_sb(bs.text, is_standing=(b in standing_set)):
                continue
            if bs.holder in ("assistant", "other") or bs.stance in ("hypothetical", "question"):
                continue
            if not _chrono_strictly_before(f_step, bs):
                continue
            ctoks = _cand_tokens(b)
            if _matches_toks(obj_toks, ctoks, b) or _matches_toks(line_toks, ctoks, b):
                return True
            if embed_text is not None and obj_phrase:
                cos_v = _cos_text(obj_phrase, _cand_matter(b))
                if (cos_v >= 0.72 and bool(union_toks & ctoks)) or cos_v >= 0.82:
                    return True
            if target_b is not None and similarity is not None and similarity(b, target_b) >= 0.86:
                return True
        return False

    def _tier_sem_ok(
        cand_b: str,
        *,
        f_sb_id: str,
        usable: bool,
        o_toks: set[str],
        l_toks: set[str],
        o_phrase: str,
    ) -> bool:
        """Guard Tier 1 / Tier 3 structural fallbacks against sealing a near-semantic sibling or
        unrelated preference when the forget directive explicitly names an object."""
        if not usable:
            return True
        ctoks = _cand_tokens(cand_b)
        if _num_conflict(o_toks, l_toks, ctoks):
            return False
        if _matches_toks(o_toks, ctoks, cand_b) or _matches_toks(l_toks, ctoks, cand_b):
            return True
        if embed_text is not None and o_phrase:
            if _cos_text(o_phrase, _cand_matter(cand_b)) >= 0.54:
                return True
        if similarity is not None and similarity(cand_b, f_sb_id) >= 0.58:
            return True
        return False

    for f_sb in forget_sbs:
        f_step = step(f_sb)
        if f_step is None:
            continue
        obj_phrase = _forget_object_phrase(f_sb)
        obj_toks = _subst_tokens(obj_phrase) if obj_phrase else set()
        line_toks = _line_tokens(f_sb)
        union_toks = obj_toks | line_toks
        has_usable_toks = len(union_toks) >= 2 or any(_is_long_proper(t) for t in union_toks)

        if has_usable_toks and _is_reaffirmed(f_step, f_sb, obj_phrase, obj_toks, line_toks):
            continue

        matched_for_f: set[str] = set()

        # Tier 2 first when the directive explicitly names an object: unwrapped target-object
        # lexical + dense alignment across earlier SBs, preventing Tier 1 parent collateral seal
        # when the true target exists elsewhere in history.
        if has_usable_toks:
            for b in all_blocks:
                if b in forget_set or b in matched_for_f:
                    continue
                bs = step(b)
                if bs is not None and _chrono_strictly_before(bs, f_step):
                    if _matches(obj_phrase, obj_toks, line_toks, f_sb, _cand_tokens(b), b):
                        matched_for_f.add(b)

        # Tier 1: Explicit compiled causal parent edge (f_sb --after--> retracted SB),
        # only when Tier 2 found no target or the directive is purely anaphoric.
        if not matched_for_f:
            for p in parents(f_sb):
                if p == f_sb or p in forget_set:
                    continue
                ps = step(p)
                if ps is None or not ps.text:
                    continue
                if (
                    _chrono_strictly_before(ps, f_step)
                    and _tier_sem_ok(
                        p,
                        f_sb_id=f_sb,
                        usable=has_usable_toks,
                        o_toks=obj_toks,
                        l_toks=line_toks,
                        o_phrase=obj_phrase,
                    )
                    and not _is_reaffirmed(
                        f_step,
                        f_sb,
                        obj_phrase if has_usable_toks else "",
                        obj_toks if has_usable_toks else set(),
                        line_toks if has_usable_toks else set(),
                        p,
                    )
                ):
                    matched_for_f.add(p)

        # Tier 3: Same-stretch immediate predecessor fallback (when compiler placed f_sb right
        # after the retracted turn in the same stretch without an explicit parent edge)
        if not matched_for_f and f_sb in stretch_members_by_sb:
            ordered = stretch_members_by_sb[f_sb]
            try:
                f_idx = ordered.index(f_sb)
            except ValueError:
                f_idx = -1
            if f_idx > 0:
                prev_b = ordered[f_idx - 1]
                prev_s = step(prev_b)
                if (
                    prev_b not in forget_set
                    and prev_s is not None
                    and prev_s.text
                    and _chrono_strictly_before(prev_s, f_step)
                    and _tier_sem_ok(
                        prev_b,
                        f_sb_id=f_sb,
                        usable=has_usable_toks,
                        o_toks=obj_toks,
                        l_toks=line_toks,
                        o_phrase=obj_phrase,
                    )
                    and not _is_reaffirmed(
                        f_step,
                        f_sb,
                        obj_phrase if has_usable_toks else "",
                        obj_toks if has_usable_toks else set(),
                        line_toks if has_usable_toks else set(),
                        prev_b,
                    )
                ):
                    matched_for_f.add(prev_b)

        sealed_blocks.update(matched_for_f)

        if has_usable_toks:
            for r in candidate_records:
                if blocks_of(r):
                    continue
                m = message(r)
                if m is None:
                    continue
                m_step = Step(m.text, m.time, True, m.place, (), m.session)
                if _chrono_strictly_before(m_step, f_step) and _matches(
                    obj_phrase, obj_toks, line_toks, f_sb, _subst_tokens(m.text), None
                ):
                    sealed_records.add(r)

    # Fact-hard-seal + scoped-tombstone:
    # Keep `sealed_blocks` strictly for forgotten target facts (never blind-sealing the
    # forget directive SB itself, so a concise third-person FORGET tombstone stays available).
    # Under `hard_isolation`, also seal raw human & AI records owned by forget directives
    # (and their adjacent seq+1 AI acks) so directive raw text never leaks or pollutes readout.
    rec_seal_blocks = (sealed_blocks | forget_set) if hard_isolation else sealed_blocks
    rec_pool = (
        set(candidate_records)
        | set(all_records)
        | {r for b in rec_seal_blocks for r in sources(b)}
    )
    if rec_seal_blocks:
        for r in rec_pool:
            owners = [
                b for b in blocks_of(r) if (st := step(b)) is not None and st.text
            ] or [b for b in rec_seal_blocks if r in sources(b)]
            if (
                owners
                and (hard_isolation or not (set(owners) & forget_set))
                and all(b in rec_seal_blocks for b in owners)
            ):
                sealed_records.add(r)
        # Collateral sealing 1: AI records co-occurring inside any sealed SB (unless owned by an
        # unsealed independent SB).
        for b in rec_seal_blocks:
            for r in sources(b):
                if r in sealed_records:
                    continue
                m = message(r)
                if m is None or _is_human_msg(m):
                    continue
                ai_owners = [
                    ob for ob in blocks_of(r) if (st := step(ob)) is not None and st.text
                ]
                if not ai_owners or all(ob in rec_seal_blocks for ob in ai_owners):
                    sealed_records.add(r)
    # Collateral sealing 2: adjacent same-session seq+1 assistant echo right after a sealed human
    # message (closes u_hit=0 / a_hit=1 leakage without touching unrelated human topics).
    if sealed_records:
        place_to_rec = {
            m.place: r
            for r in rec_pool
            if (m := message(r)) is not None and m.place is not None
        }
        for r_h in list(sealed_records):
            m_h = message(r_h)
            if m_h is None or not _is_human_msg(m_h) or m_h.place is None:
                continue
            r_next = place_to_rec.get((m_h.place[0], m_h.place[1] + 1))
            if r_next is None or r_next in sealed_records:
                continue
            m_next = message(r_next)
            if m_next is None or _is_human_msg(m_next):
                continue
            next_owners = [
                ob for ob in blocks_of(r_next) if (st := step(ob)) is not None and st.text
            ]
            if not next_owners or all(ob in sealed_blocks for ob in next_owners):
                sealed_records.add(r_next)
            else:
                has_indep_human = any(
                    ob not in sealed_blocks
                    and any(
                        sr != r_h
                        and sr not in sealed_records
                        and (sm := message(sr)) is not None
                        and _is_human_msg(sm)
                        for sr in sources(ob)
                    )
                    for ob in next_owners
                )
                if not has_indep_human:
                    sealed_records.add(r_next)
    return sealed_blocks, sealed_records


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
    conflicts: Callable[[str], Sequence[str]] = lambda block: (),
    hit_chars: dict[str, list | None] | None = None,
    pasted: Callable[[str], Sequence] = lambda record: (),
    extra_skeleton: Sequence[str] = (),
    promoted_raw_sbs: Sequence[str] = (),
    tree_of: Callable[[str], int | None] | None = None,
    single_item: bool = False,
    similarity: Callable[[str, str], float] | None = None,
    all_blocks: Sequence[str] = (),
    diversified: bool = False,
    sealed: tuple[set[str] | frozenset[str], set[str] | frozenset[str]] | None = None,
    rrf_scores: dict[str, float] | None = None,
    priority_anchors: Sequence[str] = (),
    elastic_applied: bool = False,
    explicit_forgotten: Sequence[tuple[str, str]] = (),
    embed_text: Callable[[str], Sequence[float]] | None = None,
    matter_text: Callable[[str], str] | None = None,
    all_records: Sequence[str] = (),
    pre_seal_hits: tuple[dict[str, int], dict[str, int]] | None = None,
    policy_profile: str = "aml_benchmark",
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

    known_threads: dict[str, dict] | None = None

    def _threads_cached() -> dict[str, dict]:
        nonlocal known_threads
        if known_threads is None:
            known_threads = threads()
        return known_threads

    if (
        not diversified
        and not policy.elastic_anchors
        and policy.anchors == "ranked"
        and 0.0 < policy.mmr_lambda < 1.0
    ):
        t_map = _threads_cached() if policy.by_stretch else {}
        b_to_t = {b: t for t, x in t_map.items() for b in x.get("members", ())}
        ranked = select_diverse_anchors(
            ranked,
            policy.sbs,
            part_of=lambda b: b_to_t.get(b, ""),
            step_text=lambda b: st.text if (st := step(b)) is not None else "",
            similarity=similarity,
            settled_with=successors,
            mmr_lambda=policy.mmr_lambda,
            dup_sim=policy.mmr_dup_sim,
            rrf_k=policy.rrf_k,
        )

    sealed_blocks: set[str] = set()
    sealed_records: set[str] = set()
    if sealed is not None:
        sealed_blocks, sealed_records = set(sealed[0]), set(sealed[1])
    elif (policy.forget_scope or policy.hard_forget_isolation) and (
        standing or explicit_forgotten or all_blocks or ranked or hit_blocks
    ):
        sealed_blocks, sealed_records = forgotten_targets(
            standing,
            [*all_blocks, *ranked, *hit_blocks],
            [*raw_records, *uncompiled_records, *(fill_records or ())],
            step=step,
            sources=sources,
            pointers=pointers,
            message=message,
            blocks_of=blocks_of,
            similarity=similarity,
            explicit_forgotten=explicit_forgotten,
            hard_isolation=policy.hard_forget_isolation,
            embed_text=embed_text,
            matter_text=matter_text,
            all_records=all_records,
            parents=parents,
            threads=threads,
        )
    if sealed_records:
        raw_records = [r for r in raw_records if r not in sealed_records]
        uncompiled_records = [r for r in uncompiled_records if r not in sealed_records]
        if fill_records is not None:
            fill_records = [r for r in fill_records if r not in sealed_records]

    standing_set = set(standing)
    all_forget_pool: list[str] = []
    if policy.hard_forget_isolation:
        cand_f = list(
            dict.fromkeys(
                [
                    *standing,
                    *all_blocks,
                    *ranked,
                    *hit_blocks,
                    *(by for _, by in explicit_forgotten if by),
                ]
            )
        )
        explicit_bys = {by for _, by in explicit_forgotten if by}
        all_forget_pool = sorted(
            [
                b
                for b in cand_f
                if b not in sealed_blocks
                and (st := step(b)) is not None
                and st.text
                and (
                    b in explicit_bys
                    or _is_forget_directive_sb(st.text, is_standing=(b in standing_set))
                )
            ],
            key=lambda b: (*_order(step(b)), b),
        )
    all_forget_set = set(all_forget_pool)
    active_cands_for_forget = (
        set(ranked[: max(policy.sbs, 16)]) | set(hit_blocks)
    )

    if policy.elastic_anchors:
        if elastic_applied:
            top = [
                b
                for b in dict.fromkeys([*ranked, *hit_blocks])
                if b not in sealed_blocks and b not in all_forget_set
            ]
        else:
            _, top = select_elastic_anchors(
                question,
                ranked,
                hit_blocks if (policy.hit_anchors or policy.anchors == "hits") else (),
                policy=policy,
                step=step,
                sources=sources,
                pointers=pointers,
                message=message,
                parents=parents,
                children=children,
                successors=successors,
                conflicts=conflicts,
                relevance=relevance,
                rrf_scores=rrf_scores,
                priority_anchors=priority_anchors,
                sealed_blocks=sealed_blocks | all_forget_set,
                threads=threads,
            )
    else:
        top = list(ranked[: policy.sbs]) if policy.anchors == "ranked" or not hit_blocks else []
        # ``hit_blocks``: the SB of each raw hit, in raw-search order
        if policy.hit_anchors or policy.anchors == "hits":
            hb = (
                list(dict.fromkeys(hit_blocks))[: policy.hit_anchor_k]
                if policy.hit_anchor_k > 0 and policy.anchors != "hits"
                else hit_blocks
            )
            top = list(dict.fromkeys([*top, *hb]))
        if sealed_blocks or all_forget_set:
            top = [b for b in top if b not in sealed_blocks and b not in all_forget_set]
    # an earlier version stays findable but is not to be applied (user 11-10): a step later
    # settled (done, called off, replaced by a new arrangement) brings the step that settled it,
    # as one the search found, so the two are read together in the order they were said
    anchors = set(top)
    settlements = {
        b: [s for s in successors(b) if s != b and s not in sealed_blocks and step(s).text]
        for b in top
    }
    settled_tails = {s for updates in settlements.values() for s in updates}
    conflict_pairs = {
        b: [c for c in conflicts(b) if c != b and c not in sealed_blocks and step(c).text]
        for b in top
    }
    conflict_tails = {c for cs in conflict_pairs.values() for c in cs}
    top = list(
        dict.fromkeys(
            x
            for b in top
            for x in (
                b,
                *(s for s in settlements[b] if s not in anchors),
                *(c for c in conflict_pairs[b] if c not in anchors),
            )
        )
    )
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
    if (standing or all_forget_pool) and policy.standing_mode != "off":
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

        def said_as_first(b: str) -> str:
            first = unmarked(step(b).text).split("\n")[0].strip()
            return f"[{at_b(b)}] {first}".replace("[ ", "[", 1).replace("[] ", "", 1)

        # a request to forget is scoped to the one thing it names: given apart and said so, as
        # listed among the standing instructions it read as "keep away from all of this"
        # (PersonaMem: related preferences never asked to be forgotten were avoided too).
        # Under hard_forget_isolation (fact-hard-seal + scoped-tombstone): forgotten facts and
        # echoes are physically sealed (`u_hit=0, a_hit=0`), while concise third-person FORGET
        # tombstone lines stay available on-demand (never expanding raw directive/ack text).
        # Because upstream retrieval strips sealed/ARCHIVED targets before compose(), align full
        # `question` (stem + options) AND pre-filter raw/SB hits against BOTH `f_sb` and its
        # bound sealed/ARCHIVED target `target_mid` (readable via canonical.get).
        if policy.hard_forget_isolation:
            q_full_terms = substantive_query_tokens(question, stem_only=False)
            pre_raw_rk, pre_sb_rk = pre_seal_hits if pre_seal_hits is not None else ({}, {})
            explicit_by_to_targets: dict[str, list[str]] = {}
            for t_mid, by_mid in explicit_forgotten:
                if by_mid and t_mid:
                    explicit_by_to_targets.setdefault(by_mid, []).append(t_mid)

            st_prev_map: dict[str, str] = {}
            for _tid, info in (_threads_cached() or {}).items():
                mems = [b for b in (info.get("members") or ()) if (st_o := step(b)) and st_o.text]
                if len(mems) >= 2:
                    ordered = sorted(mems, key=lambda b: (*_order(step(b)), b))
                    for idx in range(1, len(ordered)):
                        st_prev_map[ordered[idx]] = ordered[idx - 1]

            def _forget_obj_terms(fb: str) -> set[str]:
                first = STAMP.sub("", step(fb).text.split("\n")[0])
                clause = first.split("; the assistant")[0].split("，助手")[0]
                return {
                    t
                    for t in lexical_tokens(_strip_forget_prefix(clause))
                    if len(t) > 1 and t not in _FORGET_META_WORDS
                }

            def _target_cand_terms(t_mid: str) -> set[str]:
                toks: set[str] = set()
                st_t = step(t_mid)
                if st_t is not None and st_t.text:
                    first = STAMP.sub("", st_t.text.split("\n")[0])
                    toks |= {
                        t
                        for t in lexical_tokens(first)
                        if len(t) > 1 and t not in _FORGET_META_WORDS
                    }
                ptr_t = pointers(t_mid)
                if ptr_t and ptr_t.get("chars") and isinstance(ptr_t.get("own"), dict):
                    for r, sp in ptr_t["own"].items():
                        if sp == []:
                            continue
                        if (m := message(r)) is not None and is_human(m):
                            toks |= {
                                t
                                for t in lexical_tokens(cut_chars(m.text, sp))
                                if len(t) > 1 and t not in _FORGET_META_WORDS
                            }
                else:
                    for r in sources(t_mid):
                        if (m := message(r)) is not None and is_human(m):
                            toks |= {
                                t
                                for t in lexical_tokens(m.text)
                                if len(t) > 1 and t not in _FORGET_META_WORDS
                            }
                return toks

            if (
                len(all_forget_pool) <= 2
                and sum(len(said_as_first(fb)) for fb in all_forget_pool) <= 360
            ):
                forget = list(all_forget_pool)
            else:
                top_nf_rel = max(
                    (float(relevance(b) or 0.0) for b in top[:3]),
                    default=0.0,
                )
                scored_forget: list[tuple[tuple[int, float, int, int], float, str]] = []
                for fb in all_forget_pool:
                    linked_targets: list[str] = list(
                        dict.fromkeys(
                            [
                                *explicit_by_to_targets.get(fb, ()),
                                *(p for p in parents(fb) if p in sealed_blocks),
                                *(
                                    [st_prev_map[fb]]
                                    if fb in st_prev_map and st_prev_map[fb] in sealed_blocks
                                    else []
                                ),
                            ]
                        )
                    )
                    fb_and_targets = [fb, *linked_targets]
                    rk_raw = min(
                        (
                            pre_raw_rk[r]
                            for b in fb_and_targets
                            for r in sources(b)
                            if r in pre_raw_rk
                        ),
                        default=99,
                    )
                    rk_sb = min(
                        (pre_sb_rk[b] for b in fb_and_targets if b in pre_sb_rk),
                        default=99,
                    )
                    direct_hit = int(
                        fb in active_cands_for_forget or rk_raw <= 6 or rk_sb <= 3
                    )
                    r_max = max(
                        (float(relevance(b) or 0.0) for b in fb_and_targets),
                        default=0.0,
                    )
                    union_terms = _forget_obj_terms(fb)
                    for t_mid in linked_targets:
                        union_terms |= _target_cand_terms(t_mid)
                    q_ov = len(q_full_terms & union_terms) if (q_full_terms and union_terms) else 0
                    if top_nf_rel > 0.0:
                        admit = (
                            (direct_hit or r_max >= 0.95 * top_nf_rel)
                            and r_max >= 0.75 * top_nf_rel
                        )
                    else:
                        admit = bool(direct_hit or q_ov >= 2)
                    if admit:
                        scored_forget.append(
                            ((direct_hit, r_max, -rk_raw, q_ov), r_max, fb)
                        )
                scored_forget.sort(key=lambda x: x[0], reverse=True)
                if scored_forget:
                    best_r = scored_forget[0][1]
                    chosen_f = [
                        fb
                        for _, r_m, fb in scored_forget[:2]
                        if best_r <= 0.0 or r_m >= 0.85 * best_r
                    ]
                    forget = sorted(chosen_f, key=lambda b: (*_order(step(b)), b))
                else:
                    forget = []
            all_rest = [
                b
                for b in chain
                if b not in sealed_blocks and b not in all_forget_set
            ]
        else:
            forget = [
                b
                for b in chain
                if policy.forget_scope and FORGOT.search(step(b).text.split("\n")[0])
            ]
            all_rest = [b for b in chain if b not in forget and b not in sealed_blocks]
        if policy.standing_mode == "relevant":
            rest = [
                b for b in all_rest if _st_has_overlap(b) or float(relevance(b) or 0.0) >= 0.38
            ]
        else:
            rest = list(all_rest)

        if rest or forget:
            standing_raw_entries: list[tuple[str, set[str], str]] = []
            if rest and policy.sb_raw and policy.raw_under_sb:
                # When multiple standing instructions compete and the question carries query terms,
                # list every third-person SB stem but expand first-person imperative raw words only
                # for standing directives overlapping the query or with relevance >= 0.38.
                raw_eligible_rest = (
                    [
                        b
                        for b in rest
                        if _st_has_overlap(b) or float(relevance(b) or 0.0) >= 0.38
                    ]
                    if (
                        len(rest) > 1
                        and q_st_terms
                        and (policy.standing_max_chars > 0 or policy.elastic_anchors)
                    )
                    else list(rest)
                )
                st_spans: dict[str, list | None] = {}
                st_owners: dict[str, set[str]] = {}
                for b in raw_eligible_rest:
                    ptr = pointers(b)
                    if ptr is None:
                        for r in sources(b):
                            if r not in sealed_records:
                                st_spans[r] = None
                                st_owners.setdefault(r, set()).add(b)
                        continue
                    for d in [ptr["own"], *ptr["parts"]]:
                        for r, p in d.items():
                            if r in sealed_records or p == []:
                                continue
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
                    key=lambda x: _msg_order(x[1]),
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
                    sb_toks: set[str] = set()
                    for ob in st_owners.get(r, ()):
                        sb_toks.update(lexical_tokens(unmarked(step(ob).text)))
                    raw_toks = set(lexical_tokens(given_st))
                    has_extra_detail = bool(raw_toks - sb_toks) or bool(
                        _STANDING_FORMAT_SYM_RE.search(given_st)
                    )
                    if given_st.strip() and has_extra_detail:
                        standing_raw_entries.append(
                            (
                                r,
                                st_owners.get(r, set()),
                                f"[{at_m(m)} {who_of(m)}] {given_st}".replace("[ ", "[", 1),
                            )
                        )

            forget_fmt = said_as_first if policy.hard_forget_isolation else said_as

            def _render_st(
                k_rest: list[str], k_raw: list[str], k_forget: list[str]
            ) -> str:
                return "\n".join(
                    [
                        *([STANDING[lang], *map(said_as, k_rest), *k_raw] if k_rest else []),
                        *([FORGET[lang], *map(forget_fmt, k_forget)] if k_forget else []),
                    ]
                )

            emitted_rest = list(rest)
            emitted_forget = [] if policy_profile == "production_assistant" else list(forget)
            standing_raw_lines = [ln for _, _, ln in standing_raw_entries]
            kept_raw_records: set[str] = {r for r, _, _ in standing_raw_entries}
            text = _render_st(emitted_rest, standing_raw_lines, emitted_forget)
            cap = policy.standing_max_chars
            if cap > 0 and len(text) > cap:
                if emitted_forget:
                    f_budget = max(240, int(cap * 0.45)) if rest else cap
                    kept_f: list[str] = []
                    f_used = len(FORGET[lang])
                    for fb in emitted_forget:
                        s_ln = forget_fmt(fb)
                        if f_used + 1 + len(s_ln) <= f_budget or not kept_f:
                            kept_f.append(fb)
                            f_used += 1 + len(s_ln)
                    emitted_forget = kept_f
                forget_txt = (
                    "\n".join([FORGET[lang], *map(forget_fmt, emitted_forget)])
                    if emitted_forget
                    else ""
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
                kept_raw_records = set()
                if emitted_rest:
                    used = len(_render_st(emitted_rest, [], emitted_forget))
                    for rec_id, owners_b, raw_ln in standing_raw_entries:
                        if not (owners_b & kept_rest_set):
                            continue
                        if used + 1 + len(raw_ln) <= cap:
                            kept_raw.append(raw_ln)
                            kept_raw_records.add(rec_id)
                            used += 1 + len(raw_ln)
                text = _render_st(emitted_rest, kept_raw, emitted_forget)
                if len(text) > cap:
                    text = text[: max(1, cap - 1)].rstrip() + "…"
            emitted_standing = [*emitted_rest, *emitted_forget]
            if emitted_standing and text.strip():
                standing_raw_records.update(kept_raw_records)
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
        notes: dict[str, str] | None = None,
    ) -> str:
        """The steps in order; with "told", each SB of the assistant by its first line under the
        person's step it answers (the nearest step of the person above it here), or where it is.
        ``hung``: the raw hits given right under their step."""
        if policy.assistant == "step":
            return "\n".join(
                x
                for b in chain
                for x in (line(b, whole(b)) + (notes.get(b, "") if notes else ""), *hung(b))
            )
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
                    line(b, whole(b)) + (notes.get(b, "") if notes else ""),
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
        near(top, parents, children, policy.reach) - seen - sealed_blocks,
        key=lambda b: (-_rel(b), b),
    )
    found = set(top)  # what the search found; the Line adds the rest
    max_found_rel = max((_rel(b) for b in found), default=0.0)
    has_emb = max_found_rel > 0.0

    def _pasted_sb_relevant(b: str) -> bool:
        if not has_emb:
            return True
        rb = _rel(b)
        return rb >= 0.25 and rb >= 0.75 * max_found_rel

    top = [
        *top,
        *([] if (policy.by_stretch or policy.elastic_anchors) else around[: policy.extend]),
    ]
    if (
        policy.thread_k and not policy.by_stretch
    ):  # the stretches the anchors are in: each with its steps nearest the question
        known = _threads_cached()
        of_block = {b: t for t, x in known.items() for b in x["members"]}
        thread_hits = list(dict.fromkeys(of_block[b] for b in top if b in found and b in of_block))
        thread_hits = thread_hits[: policy.thread_k]
        for n, t in enumerate(x for x in thread_hits if x in known):
            mine = [
                b
                for b in known[t]["members"]
                if step(b).text and b not in seen and b not in sealed_blocks
            ]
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
            if block in sealed_blocks:
                continue
            if policy.assistant == "told" and not said(
                block
            ):  # what the person was told: by its index only
                # where pieces are indexed, the paragraphs of it the question hit are given too
                for record in sources(block) if hit_chars else ():
                    if (
                        record not in sealed_records
                        and record in hit_chars
                        and record in set(raw_records)
                    ):
                        take_hit(record)
                continue
            # a message the raw search hit is given whole: the search matched the message, not the
            # part of it this SB points to, and a message cut into several SBs would otherwise show
            # only the part of the SB chosen for it
            if (ptr := pointers(block)) is None:
                for record in sources(block):
                    if record in sealed_records:
                        continue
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
                    if record in sealed_records or (hit is not None and record not in hit):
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
                    record not in sealed_records
                    and record in hit_chars
                    and record not in chars
                    and record not in keep
                    and any(b in top_set and b not in sealed_blocks for b in blocks_of(record))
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
        records_found.sort(key=lambda x: _msg_order(x[1]))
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
    promoted_budget = [max(0, policy.pathb_raw_chars)]
    reserve_chars = min(800, policy.sb_raw_chars // 3)
    reserve_tokens = policy.sb_raw_tokens // 3
    anchor_reserve_chars = min(2400, policy.sb_raw_chars // 2)
    anchor_reserve_tokens = policy.sb_raw_tokens // 2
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
        ordered = sorted(hanging.get(b, ()), key=lambda x: _msg_order(x[0]))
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
            if block in sealed_blocks:
                continue
            is_prom_only_block = block in promoted_set and block not in found
            if (ptr := pointers(block)) is None:
                for record in sources(block):
                    if record not in sealed_records:
                        want.setdefault(record, []).append(("keep", span(block, record)))
                        pointed.setdefault(record, []).append(block)
                continue
            maps = [ptr["own"]] if is_prom_only_block else [ptr["own"], *ptr["parts"]]
            if not is_prom_only_block and ptr.get("pasted") and _pasted_sb_relevant(block):
                maps.append(ptr["pasted"])
            for d in maps:
                for record, p in d.items():
                    if p == [] or record in sealed_records:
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
                    is_human(m)
                    if not found.intersection(pointed[r])
                    else (
                        policy.sb_raw_assistant
                        or policy.assistant != "told"
                        or is_human(m)
                        or (
                            policy.adopted_ai_max_chars > 0
                            and any(_is_adopted_anchor(b) for b in pointed.get(r, ()))
                        )
                    )
                )
            ),
            key=lambda x: _msg_order(x[1]),
        )
        raw_hit_set = set(raw_records)
        out = []
        for record, m in got:
            is_prom_rec = not bool(found.intersection(pointed[record]))
            is_adopted_ai = (
                not is_prom_rec
                and policy.assistant == "told"
                and not policy.sb_raw_assistant
                and not is_human(m)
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
                    not is_prom_rec
                    and m.role == "user"
                    and record not in tail_spans
                    and policy.user_full_under > 0
                    and len(m.text) <= policy.user_full_under
                )
                p_spans = pasted(record) if m.role == "user" else ()
                sb_pasted_ok = (
                    not is_prom_rec
                    and bool(p_spans)
                    and any(
                        _pasted_sb_relevant(b)
                        and (has_emb or any(r in raw_hit_set for r in sources(b)))
                        for b in pointed.get(record, ())
                    )
                )
                doc_pasted_ok = (
                    not is_prom_rec
                    and bool(p_spans)
                    and any(
                        _pasted_sb_relevant(b)
                        and len((pointers(b) or {}).get("pasted") or {}) >= 2
                        and (has_emb or any(r in raw_hit_set for r in sources(b)))
                        for b in pointed.get(record, ())
                    )
                )
                if any(p is None for _, p in ps):
                    if m.role == "user" and p_spans:
                        left_sp, _, _ = _split_own_and_pasted(m.text, None, p_spans)
                        if is_prom_rec and not left_sp:
                            continue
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
                    if is_prom_rec and p_spans and not left_sp:
                        continue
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
                if is_prom_rec:
                    if not given.strip():
                        continue
                    if len(given) > 650:
                        cut_pos = given.rfind(" ", 420, 650)
                        head_txt = given[:cut_pos] if cut_pos > 0 else given[:650]
                        given = head_txt.rstrip() + "…"
            line = f"[{at_m(m)} {who_of(m)}] {given}".replace("[ ", "[", 1)
            cost = estimate_tokens(line)
            protect = bool(tails_left) and not is_tail
            protect_anc = is_prom_rec and bool(found_left - set(chain))
            chars_left = (
                carried_budget[0]
                - (reserve_chars if protect else 0)
                - (anchor_reserve_chars if protect_anc else 0)
            )
            tokens_left = (
                carried_tokens[0]
                - (reserve_tokens if protect else 0)
                - (anchor_reserve_tokens if protect_anc else 0)
            )
            uncapped_raw = policy.elastic_anchors and policy.readout_tokens == 0
            if (
                (is_prom_rec and len(line) > promoted_budget[0])
                or (not uncapped_raw and len(line) > chars_left)
                or (policy.sb_raw_tokens and cost > tokens_left)
            ):
                if tails_left or is_prom_rec:
                    continue
                break
            if is_prom_rec:
                promoted_budget[0] -= len(line)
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
        found_left.difference_update(chain)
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
    promoted_set = {
        b
        for b in promoted_raw_sbs
        if b not in seen
        and b not in found
        and b not in sealed_blocks
        and step(b).text
        and said(b)
        and step(b).stance not in ("hypothetical",)
        and not FORGOT.search(step(b).text.split("\n")[0])
    }
    extra = [
        b
        for b in dict.fromkeys([*extra_skeleton, *promoted_raw_sbs])
        if b not in seen and b not in found and step(b).text
    ]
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
            if b in sealed_blocks or b in promoted_set:
                continue
            if pathb_raw_budget[0] <= 0:
                break
            ptr = pointers(b)
            rec_entries: list[tuple[str, str, object]] = []
            if ptr is None:
                for r in sources(b):
                    if r not in sealed_records:
                        rec_entries.append((r, "keep", span(b, r)))
            else:
                for d in [ptr["own"], *ptr["parts"]]:
                    for r, p in d.items():
                        if p == [] or r in sealed_records:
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
            picked.sort(key=lambda x: _msg_order(x[1]))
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

    bridge_1gap = (
        {
            b
            for b in between(set(hits), parents, 1)
            if b not in seen
            and b not in sealed_blocks
            and step(b).text
            and not FORGOT.search(step(b).text.split("\n")[0])
            and (
                b in settled_tails
                or any(b in settlements.get(h, ()) for h in hits)
                or not has_emb
                or _rel(b) >= 0.65 * max_found_rel
            )
        }
        if policy.by_stretch
        else between(set(hits), parents, policy.gap)
    )
    shown = (set(hits) | set(extra) | bridge_1gap) - seen - sealed_blocks
    tails_left = shown & (settled_tails | conflict_tails)
    found_left = shown & found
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
    active_conflict_adj: dict[str, set[str]] = {}
    if conflict_tails or any(conflicts(b) for b in shown):
        for b in shown:
            for c in (*conflict_pairs.get(b, ()), *conflicts(b)):
                if c != b and c in shown:
                    active_conflict_adj.setdefault(b, set()).add(c)
                    active_conflict_adj.setdefault(c, set()).add(b)
    conflict_members: set[str] = set(active_conflict_adj)
    conflict_groups: list[set[str]] = []
    if conflict_members:
        seen_c: set[str] = set()
        for b in sorted(
            conflict_members, key=lambda x: (rank.get(x, len(hits)), *_order(step(x)), x)
        ):
            if b in seen_c:
                continue
            comp: set[str] = set()
            stack = [b]
            while stack:
                cur = stack.pop()
                if cur in seen_c:
                    continue
                seen_c.add(cur)
                comp.add(cur)
                stack.extend(active_conflict_adj[cur] - seen_c)
            conflict_groups.append(comp)
    non_conflict = shown - conflict_members if conflict_members else shown
    if policy.by_stretch:  # the SBs found, by the part of the line they are in
        known_parts = _threads_cached()
        part_of = {b: t for t, x in known_parts.items() for b in x["members"] if b in non_conflict}
        groups = [{b for b in non_conflict if part_of.get(b) == t} for t in set(part_of.values())]
        groups += [{b} for b in non_conflict if b not in part_of]
        if conflict_groups:
            groups.extend(conflict_groups)
    else:
        groups = pieces(non_conflict, lambda b: [*parents(b), *conflicts(b)])
        if conflict_groups:
            groups.extend(conflict_groups)
    has_tree_edges = tree_of is not None and bool(extra)
    if single_item or len(groups) <= 1:
        ordered_groups = sorted(groups, key=lambda g: min(rank.get(b, len(hits)) for b in g))
    elif policy.chronology == "rank":
        if has_tree_edges:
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
    else:
        def _g_rank(g: set[str]) -> int:
            return min(rank.get(b, len(hits)) for b in g)

        def _g_chrono(g: set[str]) -> tuple:
            return min((_order(step(b)), b) for b in g)

        use_global = policy.chronology == "global" or (
            policy.chronology == "auto" and is_chronological_query(question)
        )
        if use_global:
            core_groups = [
                g
                for g in groups
                if _g_rank(g) < policy.sbs
                or bool(g & settled_tails)
                or not has_emb
                or max((_rel(b) for b in g), default=0.0) >= 0.55 * max_found_rel
            ]
            if len(core_groups) <= 1:
                core_groups = [g for g in groups if _g_rank(g) < max(policy.sbs, 6)]
            core_ids = {id(g) for g in core_groups}
            tail_groups = [g for g in groups if id(g) not in core_ids]
            ordered_groups = [
                *sorted(core_groups, key=lambda g: (_g_chrono(g), _g_rank(g))),
                *sorted(tail_groups, key=lambda g: (_g_rank(g), _g_chrono(g))),
            ]
        else:
            # Scoped chronological ordering: explicitly linked causal chains (settled_by, after,
            # stretch origin, and explicit non-empty forest tree ids when provided) order
            # chronologically inside their component while independent stretches stay in relevance
            # rank order (avoiding the global-sort distractor trap).
            g_of_b = {b: idx for idx, g in enumerate(groups) for b in g}
            tid_to_g: dict[str, int] = {}
            for idx, g in enumerate(groups):
                for b in g:
                    if b in part_of:
                        tid_to_g[part_of[b]] = idx
                        break
            uf = list(range(len(groups)))

            def _find(x: int) -> int:
                while uf[x] != x:
                    uf[x] = uf[uf[x]]
                    x = uf[x]
                return x

            def _union(a: int, b: int) -> None:
                ra, rb = _find(a), _find(b)
                if ra != rb:
                    uf[rb] = ra

            tree_first_g: dict[int, int] = {}
            conflict_g_idxs = (
                {i for i, g in enumerate(groups) if g <= conflict_members}
                if conflict_members
                else set()
            )
            for idx, g in enumerate(groups):
                if idx in conflict_g_idxs:
                    continue
                for b in g:
                    if has_tree_edges and (ftid := tree_of(b)) is not None:
                        if ftid in tree_first_g:
                            _union(idx, tree_first_g[ftid])
                        else:
                            tree_first_g[ftid] = idx
                    linked_bs = [
                        *settlements.get(b, ()),
                        *successors(b),
                        *conflict_pairs.get(b, ()),
                        *conflicts(b),
                        *parents(b),
                        *children(b),
                    ]
                    for p in parents(b):
                        linked_bs.extend(parents(p))
                    for lb in linked_bs:
                        if lb in g_of_b and g_of_b[lb] not in conflict_g_idxs:
                            _union(idx, g_of_b[lb])
                    if b in part_of and known_parts:
                        cur = part_of[b]
                        seen_t = {cur}
                        for _ in range(4):
                            orig = (known_parts.get(cur) or {}).get("origin") or {}
                            nxt = orig.get("thread") if isinstance(orig, dict) else None
                            if not nxt or nxt in seen_t:
                                break
                            seen_t.add(nxt)
                            if nxt in tid_to_g:
                                _union(idx, tid_to_g[nxt])
                            cur = nxt
            comps: dict[int, list[int]] = {}
            for idx in range(len(groups)):
                comps.setdefault(_find(idx), []).append(idx)
            for comp in comps.values():
                comp.sort(key=lambda i: (_g_chrono(groups[i]), _g_rank(groups[i])))
            sorted_comps = sorted(
                comps.values(),
                key=lambda comp: (
                    min(_g_rank(groups[i]) for i in comp),
                    _g_chrono(groups[comp[0]]),
                ),
            )
            ordered_groups = [groups[i] for comp in sorted_comps for i in comp]
    # At top_k=1 attach the first group's explicit updates to the same result, even
    # for two standalone SBs. Leave unrelated members of later stretches in place.
    inline: set[str] = set()
    if single_item and policy.by_stretch and ordered_groups:
        first = ordered_groups[0]
        inline = {
            s
            for b in first & anchors
            for s in (*settlements[b], *conflict_pairs[b])
            if s in shown
        } - first
    score_top = max(len(top), len(ordered_groups))
    for i_prev in items:
        if i_prev["id"] == "standing":
            i_prev["score"] = float(score_top + 1)
        elif str(i_prev["id"]).startswith("thread:"):
            i_prev["score"] = float(score_top) + (i_prev["score"] - float(len(top)))
    prepared: list[tuple[int, set[str], list[str], int, str]] = []
    for idx, group in enumerate(ordered_groups):
        g_clean = group - inline
        if not g_clean:
            continue
        chain = sorted(g_clean, key=lambda b: (*_order(step(b)), b))
        best = min(rank.get(b, len(hits)) for b in g_clean)
        head = hits[best] if best < len(hits) else chain[0]
        prepared.append((idx, g_clean, chain, best, head))
    # Relevance-first words() budget allocation: allocate carried raw budget in rank priority
    # order before chronological emission so earlier steps never starve rank-#0 hits.
    listed_by_idx: dict[int, str] = {}
    if policy.sb_raw:
        for idx, g_clean, chain, _best, _head in sorted(prepared, key=lambda p: (p[3], p[0])):
            is_conflict_grp = bool(conflict_members and g_clean <= conflict_members)
            listed_piece = words(
                [b for b in chain if b in found or b in promoted_set or is_conflict_grp]
            )
            if policy.pathb_raw_max_chars > 0 and pathb_raw_budget[0] > 0:
                extra_listed = pathb_words([b for b in chain if b in extra_set and said(b)])
                if extra_listed:
                    listed_piece = (
                        f"{listed_piece}\n{extra_listed}"
                        if listed_piece
                        else f"\n{CARRIED[lang]}\n{extra_listed}"
                    )
            listed_by_idx[idx] = listed_piece
    inline_words = ""
    if inline and policy.sb_raw:
        updates = sorted(inline, key=lambda b: (*_order(step(b)), b))
        inline_words = words(updates)
    for idx, g_clean, chain, best, head in prepared:
        listed = listed_by_idx.get(idx, "")
        is_conflict_grp = bool(conflict_members and g_clean <= conflict_members)
        conflict_notes: dict[str, str] | None = None
        if is_conflict_grp:
            hdr = CONFLICT[lang]
            if len(g_clean) >= 3 and any(
                len(active_conflict_adj.get(cb, set()) & g_clean) < len(g_clean) - 1
                for cb in g_clean
            ):
                conflict_notes = {}
                for cb in chain:
                    peers = sorted(
                        active_conflict_adj.get(cb, set()) & g_clean,
                        key=lambda pb: (*_order(step(pb)), pb),
                    )
                    if peers:
                        tags = ", ".join(f"[{t}]" if (t := at_b(pb)) else pb for pb in peers)
                        conflict_notes[cb] = f" {CONFLICT_WITH[lang].format(tags)}"
        else:
            # a stretch with no summary yet reads as a plain line, not an empty part header
            pid = part_of.get(chain[0])
            same_part = bool(pid and all(part_of.get(x) == pid for x in chain))
            has_part_sum = bool(same_part and (known_parts[pid].get("summary") or "").strip())
            if (
                policy.omit_singleton_stretch_summary
                and len(chain) == 1
                and not (idx == 0 and inline)
            ):
                has_part_sum = False
            hdr = PART[lang] + "\n" + part_summary(pid) if has_part_sum else line_head
        items.append(
            {
                "id": f"line:{head}",
                "kind": "line",
                "content": hdr
                + "\n"
                + show(
                    chain,
                    lambda b, _ic=is_conflict_grp: b in rank or _ic,
                    hung_under,
                    conflict_notes,
                )
                + listed,
                "score": float(score_top - idx),
                "occurred_at": step(head).time,
                "_evict_rank": best,
                "_protect": bool(
                    is_conflict_grp
                    or best == 0
                    or (g_clean & settled_tails)
                    or (g_clean & conflict_tails)
                ),
            }
        )
        if idx == 0 and inline:
            updates = sorted(inline, key=lambda b: (*_order(step(b)), b))
            items[-1]["content"] += "\n" + show(updates, hung=hung_under) + inline_words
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
    if (
        kw.get("sealed") is None
        and (policy.forget_scope or policy.hard_forget_isolation)
        and (
            kw.get("standing")
            or kw.get("explicit_forgotten")
            or kw.get("all_blocks")
            or ranked
            or kw.get("hit_blocks")
        )
    ):
        kw = {
            **kw,
            "sealed": forgotten_targets(
                kw.get("standing", ()),
                [*kw.get("all_blocks", ()), *ranked, *kw.get("hit_blocks", ())],
                [
                    *raw_records,
                    *kw.get("uncompiled_records", ()),
                    *(kw.get("fill_records") or ()),
                ],
                step=kw["step"],
                sources=kw["sources"],
                pointers=kw.get("pointers", lambda _: None),
                message=kw.get("message", lambda _: None),
                blocks_of=kw.get("blocks_of", lambda _: ()),
                similarity=kw.get("similarity"),
                explicit_forgotten=kw.get("explicit_forgotten", ()),
                hard_isolation=policy.hard_forget_isolation,
                embed_text=kw.get("embed_text"),
                matter_text=kw.get("matter_text"),
                all_records=kw.get("all_records", ()),
                parents=kw.get("parents", lambda _: ()),
                threads=kw.get("threads"),
            ),
        }
    if not (policy.readout_tokens and policy.sb_raw):
        return compose(question, ranked, raw_records, policy=policy, **kw)
    rest = compose(question, ranked, raw_records, policy=replace(policy, sb_raw=False), **kw)
    used = sum(estimate_tokens(i["content"]) for i in rest)
    left = max(1, policy.readout_tokens - used)  # 0 would mean no cap
    if policy.sb_raw_tokens:
        left = min(left, policy.sb_raw_tokens)
    return compose(question, ranked, raw_records, policy=replace(policy, sb_raw_tokens=left), **kw)
