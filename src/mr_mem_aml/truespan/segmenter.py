"""Deterministic Code-Safe, Source-Aware & Long-Form Essay Sub-Message Span Pre-Segmenter (`M<k>.<p>`, v4.1.1)."""

from __future__ import annotations

import os
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

_CODE_FENCE_RE = re.compile(r"(```[\s\S]*?```)", re.MULTILINE)
_BLANK_PARA_RE = re.compile(r"\n\s*\n+")
_MD_HEADING_SPLIT_RE = re.compile(r"(?m)(?=^\s*#{1,4}\s+\S)")
_MD_HEADING_LINE_RE = re.compile(r"(?m)^\s*#{1,4}\s+\S")
_BULLET_LINE_SPLIT_RE = re.compile(r"\n(?=\s*(?:[-*•]|\d+[.)])\s+)")
_SENT_SPLIT_RE = re.compile(
    r"(?:(?<=[.!?])|(?<=;))\s+(?=[A-Z0-9\"'“‘(\[\u4e00-\u9fff])|(?<=[。！？；])\s*(?=[^\s。！？；”’)\]])"
)
_PIVOT_HEAD_RE = re.compile(
    r"^(?:另外|顺便|此外|还有|再记|顺带|同时|除此之外|对了|接下来|下一步|"
    r"By the way|Also\b|Separately|On another note|Meanwhile|In addition)",
    re.IGNORECASE,
)
_FORGET_CLAUSE_RE = re.compile(
    r"(?:\b(?:forget|forgot|erase|erased|delete|deleted|remove|retract|retracted|stop\s+remembering|never\s+mention)\b"
    r"|遗忘|忘掉|忘记|抹掉|抹除|作废|不再记住|删除.*记录|彻底删|已封存|已遗忘|已抹除)",
    re.IGNORECASE,
)

_PASTED_HEADER_RE = re.compile(
    r"^\s*(?:转发自[:：]|摘自[:：]|以下是外部(?:文章|资料|邮件|公告)[:：]?|外部粘贴[:：]|"
    r"Forwarded message:|Begin forwarded message:|---\s*Original Message\s*---|"
    r"From:\s+.+\n(?:Sent|Date):\s+)",
    re.IGNORECASE | re.MULTILINE,
)
_TRACEBACK_OR_LOG_LINE_RE = re.compile(
    r"(?:^\s*Traceback \(most recent call last\):|^\s*File \".+\", line \d+|"
    r"^\s*\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?\s+(?:INFO|WARN|WARNING|ERROR|DEBUG|CRITICAL)\b)",
    re.MULTILINE,
)

VALID_SOURCE_KINDS: tuple[str, ...] = (
    "user_authored",
    "pasted_external",
    "tool_log",
    "longform_essay",
)


@dataclass(frozen=True)
class Span:
    span_id: str
    msg_id: str
    msg_idx: int
    part_idx: int
    session_id: str
    role: str
    speaker: str
    timestamp: str
    kind: str  # "prose" | "code"
    full_text: str
    source_kind: str = (
        "user_authored"  # "user_authored" | "pasted_external" | "tool_log" | "longform_essay"
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def classify_piece_source_kind(
    piece: str,
    *,
    role: str,
    kind: str,
    explicit_override: str | None = None,
    is_longform_essay: bool = False,
) -> str:
    """Classify span provenance so external pastes and raw logs never masquerade as user commitments."""
    if explicit_override and explicit_override in VALID_SOURCE_KINDS:
        return explicit_override
    if is_longform_essay:
        return "longform_essay"
    stripped = (piece or "").strip()
    if role in ("tool", "system") or stripped.startswith(("<｜", "```tool")):
        return "tool_log"
    log_hits = len(_TRACEBACK_OR_LOG_LINE_RE.findall(stripped))
    if log_hits >= 2 or stripped.startswith("Traceback (most recent call last):"):
        return "tool_log"
    if role == "user":
        non_empty_lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
        quote_lines = [ln for ln in non_empty_lines if ln.startswith(">")]
        if len(quote_lines) >= 2 and len(quote_lines) >= int(0.75 * len(non_empty_lines)):
            return "pasted_external"
        if _PASTED_HEADER_RE.search(stripped):
            return "pasted_external"
    return "user_authored"


def _split_mixed_blockquote_paragraph(para: str) -> list[str]:
    """Separate contiguous `>` blockquote runs from user-authored commentary within the same paragraph."""
    lines = para.splitlines()
    if len(lines) < 2:
        return [para]
    has_quote = any(ln.lstrip().startswith(">") for ln in lines if ln.strip())
    has_non_quote = any(not ln.lstrip().startswith(">") for ln in lines if ln.strip())
    if not (has_quote and has_non_quote):
        return [para]
    groups: list[list[str]] = []
    cur_is_q: bool | None = None
    for ln in lines:
        if not ln.strip():
            if groups:
                groups[-1].append(ln)
            continue
        is_q = ln.lstrip().startswith(">")
        if cur_is_q is None or is_q != cur_is_q:
            groups.append([ln])
            cur_is_q = is_q
        else:
            groups[-1].append(ln)
    # Only split if the quoted block has >= 2 lines (avoid splitting single-line markdown callouts)
    if any(sum(1 for x in g if x.lstrip().startswith(">")) >= 2 for g in groups):
        return ["\n".join(g).strip() for g in groups if "\n".join(g).strip()]
    return [para]


def _pack_units(
    units: list[str], min_chars: int, max_chars: int, *, sep: str = " ", respect_pivots: bool = True
) -> list[str]:
    """Pack sentences or bullet items up to `max_chars` without gluing across discourse pivots
    or co-located `forgets` clauses (preventing collateral over-sealing of sibling facts)."""
    cleaned = [s.strip() for s in units if s and s.strip()]
    if not cleaned:
        return []
    has_forget_mix = (
        len(cleaned) > 1
        and any(_FORGET_CLAUSE_RE.search(u) for u in cleaned)
        and any(not _FORGET_CLAUSE_RE.search(u) for u in cleaned)
    )
    chunks: list[str] = []
    buf = ""
    buf_is_forget = False
    tiny_floor = max(10, min_chars // 2)
    for unit in cleaned:
        is_pivot = respect_pivots and bool(_PIVOT_HEAD_RE.match(unit))
        unit_is_forget = bool(_FORGET_CLAUSE_RE.search(unit))
        forget_boundary = has_forget_mix and bool(buf) and (unit_is_forget != buf_is_forget)
        if not buf:
            buf = unit
            buf_is_forget = unit_is_forget
        elif not is_pivot and not forget_boundary and (
            len(buf) < tiny_floor or (len(buf) + len(sep) + len(unit) <= max_chars)
        ):
            buf = f"{buf}{sep}{unit}"
        else:
            chunks.append(buf)
            buf = unit
            buf_is_forget = unit_is_forget
    if buf:
        last_is_forget = bool(chunks and _FORGET_CLAUSE_RE.search(chunks[-1]))
        if (
            chunks
            and not (respect_pivots and _PIVOT_HEAD_RE.match(buf))
            and not (has_forget_mix and (buf_is_forget != last_is_forget))
            and len(buf) < tiny_floor
            and len(chunks[-1]) + len(sep) + len(buf) <= max_chars + 80
        ):
            chunks[-1] = f"{chunks[-1]}{sep}{buf}"
        else:
            chunks.append(buf)
    return chunks


def is_longform_essay_text(text: str, *, doc_mode: str | None = None) -> bool:
    """Detect PR #19 single-author long-form essay / manuscript input."""
    if doc_mode == "longform_essay":
        return True
    if doc_mode is not None and doc_mode != "auto":
        return False
    t = (text or "").strip()
    if len(t) < 2500:
        return False
    headings = _MD_HEADING_LINE_RE.findall(t)
    return len(headings) >= 3


def segment_single_message(
    content: str,
    role: str,
    *,
    msg_idx: int,
    session_id: str = "S1",
    speaker: str = "",
    timestamp: str = "",
    doc_mode: str | None = None,
    source_kind_override: str | None = None,
) -> list[Span]:
    """
    Deterministically split a single message into `M<k>.<p>` prose and atomic code spans.
    - Preserves compact structured bullet tables/options (`<= max_c`) together with their lead-in line.
    - Separates multi-line `>` external pasted quotes (`pasted_external`) and raw stack traces (`tool_log`) from user-authored prose.
    - Supports `longform_essay` section-aware segmentation for single-author long-form manuscripts (`PR #19`).
    """
    text = (content or "").strip()
    msg_id = f"M{msg_idx}"
    eff_speaker = speaker or ("User" if role == "user" else "Assistant")
    if not text:
        return []

    cjk_count = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    has_cjk = cjk_count >= 8
    essay_flag = is_longform_essay_text(text, doc_mode=doc_mode)

    if essay_flag:
        min_c = 140 if has_cjk else 200
        max_c = 460 if has_cjk else 680
        split_thresh = 360 if has_cjk else 540
        list_max_c = 540 if has_cjk else 760
    else:
        min_c = 110 if has_cjk else 180
        max_c = 360 if has_cjk else 560
        split_thresh = 320 if has_cjk else 480
        list_max_c = 480 if has_cjk else 680

    raw_pieces: list[tuple[str, str]] = []
    for token in _CODE_FENCE_RE.split(text):
        if not token or not token.strip():
            continue
        if token.lstrip().startswith("```") and token.rstrip().endswith("```"):
            raw_pieces.append(("code", token.strip()))
            continue

        sec_blocks = _MD_HEADING_SPLIT_RE.split(token) if essay_flag else [token]
        for sec in sec_blocks:
            if not sec or not sec.strip():
                continue
            for raw_para in _BLANK_PARA_RE.split(sec):
                p0 = raw_para.strip()
                if not p0:
                    continue
                for p in _split_mixed_blockquote_paragraph(p0) if not essay_flag else [p0]:
                    # Keep contiguous external pastes & stack/tool logs intact per paragraph
                    # so Span.full_text stays 100% lossless while prompt rendering digests giant blocks.
                    p_src = classify_piece_source_kind(
                        p,
                        role=role,
                        kind="prose",
                        explicit_override=source_kind_override,
                        is_longform_essay=essay_flag,
                    )
                    if p_src in ("pasted_external", "tool_log"):
                        raw_pieces.append(("prose", p))
                        continue

                    bullet_parts = _BULLET_LINE_SPLIT_RE.split(p)
                    if len(bullet_parts) > 1:
                        has_bullet_pivot = (
                            not essay_flag
                            and any(_PIVOT_HEAD_RE.match(bp.strip()) for bp in bullet_parts[1:])
                        )
                        has_bullet_forget_mix = (
                            any(_FORGET_CLAUSE_RE.search(bp) for bp in bullet_parts)
                            and any(not _FORGET_CLAUSE_RE.search(bp) for bp in bullet_parts)
                        )
                        if len(p) <= list_max_c and not has_bullet_pivot and not has_bullet_forget_mix:
                            raw_pieces.append(("prose", p))
                        else:
                            for b_chunk in _pack_units(
                                bullet_parts,
                                min_c,
                                list_max_c,
                                sep="\n",
                                respect_pivots=(not essay_flag),
                            ):
                                raw_pieces.append(("prose", b_chunk))
                        continue

                    if len(p) <= split_thresh:
                        sents_chk = _SENT_SPLIT_RE.split(p) if not essay_flag else [p]
                        has_sent_pivot = (
                            not essay_flag
                            and len(sents_chk) > 1
                            and any(_PIVOT_HEAD_RE.match(s.strip()) for s in sents_chk[1:])
                        )
                        has_sent_forget_mix = (
                            not essay_flag
                            and len(sents_chk) > 1
                            and any(_FORGET_CLAUSE_RE.search(s) for s in sents_chk)
                            and any(not _FORGET_CLAUSE_RE.search(s) for s in sents_chk)
                        )
                        if has_sent_pivot or has_sent_forget_mix:
                            for chunk in _pack_units(
                                sents_chk, min_c, max_c, sep=" ", respect_pivots=True
                            ):
                                raw_pieces.append(("prose", chunk))
                        else:
                            raw_pieces.append(("prose", p))
                    else:
                        sents = _SENT_SPLIT_RE.split(p)
                        if len(sents) <= 1:
                            lines_only = [ln.strip() for ln in p.splitlines() if ln.strip()]
                            packed = (
                                _pack_units(
                                    lines_only,
                                    min_c,
                                    max_c,
                                    sep="\n",
                                    respect_pivots=(not essay_flag),
                                )
                                if len(lines_only) > 1
                                else [p]
                            )
                        else:
                            packed = _pack_units(
                                sents,
                                min_c,
                                max_c,
                                sep=" ",
                                respect_pivots=(not essay_flag),
                            )
                        for chunk in packed:
                            raw_pieces.append(("prose", chunk))

    merged_pieces: list[tuple[str, str, str]] = []
    pack_limit = (260 if has_cjk else 400) if not essay_flag else (380 if has_cjk else 560)
    for kind, piece in raw_pieces:
        sk_cur = classify_piece_source_kind(
            piece,
            role=role,
            kind=kind,
            explicit_override=source_kind_override,
            is_longform_essay=essay_flag,
        )
        if merged_pieces:
            prev_kind, prev_piece, prev_sk = merged_pieces[-1]
            cjk_prev = sum(1 for ch in prev_piece if "\u4e00" <= ch <= "\u9fff")
            tiny_prev = len(prev_piece) < (16 if cjk_prev >= 6 else 42) or (
                prev_piece.lstrip().startswith("#") and "\n" not in prev_piece.strip() and len(prev_piece) < 90
            )
            starts_new_heading = piece.lstrip().startswith("#") and not prev_piece.lstrip().startswith("#")
            can_pack_short_paras = (
                prev_kind == "prose"
                and kind == "prose"
                and prev_sk == sk_cur
                and sk_cur in ("user_authored", "longform_essay")
                and not starts_new_heading
                and not _PIVOT_HEAD_RE.match(piece)
                and (
                    bool(_FORGET_CLAUSE_RE.search(prev_piece))
                    == bool(_FORGET_CLAUSE_RE.search(piece))
                )
                and (
                    (tiny_prev and len(prev_piece) + 1 + len(piece) <= pack_limit + 140)
                    or (len(prev_piece) + 1 + len(piece) <= pack_limit)
                )
            )
            if can_pack_short_paras:
                sep = "\n" if (essay_flag and prev_piece.lstrip().startswith("#")) or "\n" in prev_piece or "\n" in piece else " "
                merged_pieces[-1] = ("prose", f"{prev_piece}{sep}{piece}", sk_cur)
                continue
        merged_pieces.append((kind, piece, sk_cur))

    return [
        Span(
            span_id=f"{msg_id}.{p_idx}",
            msg_id=msg_id,
            msg_idx=msg_idx,
            part_idx=p_idx,
            session_id=session_id,
            role=role,
            speaker=eff_speaker,
            timestamp=timestamp,
            kind=kind,
            full_text=piece,
            source_kind=sk,
        )
        for p_idx, (kind, piece, sk) in enumerate(merged_pieces, start=1)
    ]


def presegment_messages(
    messages: Sequence[dict[str, Any]],
    start_msg_idx: int = 1,
    *,
    doc_mode: str | None = None,
) -> list[Span]:
    """Pre-segment a sequence of message dicts into ordered `Span` objects."""
    all_spans: list[Span] = []
    for offset, msg in enumerate(messages):
        m_idx = start_msg_idx + offset
        all_spans.extend(
            segment_single_message(
                str(msg.get("content") or msg.get("text") or ""),
                str(msg.get("role") or "user"),
                msg_idx=m_idx,
                session_id=str(msg.get("session_id") or "S1"),
                speaker=str(msg.get("speaker") or ""),
                timestamp=str(msg.get("timestamp") or ""),
                doc_mode=str(msg["doc_mode"]) if msg.get("doc_mode") else doc_mode,
                source_kind_override=str(msg["source_kind"]) if msg.get("source_kind") else None,
            )
        )
    return all_spans


def render_spans_for_prompt(
    spans: Sequence[Span],
    *,
    assistant_span_budget: int = 2000,
    user_span_budget: int = 2000,
    heavy_payload_budget: int = 1200,
) -> str:
    """Render numbered `M<k>.<p>` spans for compiler prompt WITHOUT collapsing span numbering.

    Substantive `user` and `assistant` prose spans are preserved up to ~2,000 chars so
    conclusions, decisions, and root causes are never choked, while huge `code`,
    `tool_log`, and `pasted_external` spans are digested to a 1,200-char `head + tail`
    preview so 50K stack traces cannot drown surrounding dialogue.
    """
    lines: list[str] = []
    for sp in spans:
        meta = f"{sp.span_id} | {sp.role}:{sp.speaker} | {sp.session_id}"
        if sp.timestamp:
            meta += f" | {sp.timestamp}"
        if sp.kind == "code":
            meta += " | CODE"
        sk = getattr(sp, "source_kind", "user_authored") or "user_authored"
        if sk != "user_authored":
            meta += f" | SRC={sk.upper()}"
        is_heavy = sp.kind == "code" or sk in ("tool_log", "pasted_external")
        body = (
            sp.full_text.strip()
            if sp.kind == "code"
            else re.sub(r"\s+", " ", sp.full_text).strip()
        )
        if is_heavy:
            budget = max(64, int(heavy_payload_budget))
        elif sp.role == "user":
            budget = max(64, int(user_span_budget))
        else:
            budget = max(64, int(assistant_span_budget))
        if len(body) > budget:
            sep = " … "
            usable = max(16, budget - len(sep))
            tail = usable // 3
            head = usable - tail
            body = f"{body[:head].rstrip()}{sep}{body[-tail:].lstrip()}"
        lines.append(f"[{meta}] {body}")
    return "\n".join(lines)


DEFAULT_MAX_WINDOW_CHARS: int = 80000


def resolve_max_window_chars(max_window_chars: int | None = None) -> int:
    """Resolve exchange-window soft ceiling (`max_window_chars`, `MR_MEM_TRUESPAN_MAX_WINDOW_CHARS`, or 80K default)."""
    if max_window_chars is not None:
        return max(1, int(max_window_chars))
    raw_env = (os.environ.get("MR_MEM_TRUESPAN_MAX_WINDOW_CHARS") or "").strip()
    if raw_env:
        try:
            return max(1, int(raw_env))
        except ValueError:
            pass
    return DEFAULT_MAX_WINDOW_CHARS


def chunk_exchange_windows(
    spans: Sequence[Span], max_window_chars: int | None = None
) -> list[list[Span]]:
    """Split spans into causal sliding windows strictly at user-exchange boundaries (or section boundaries for longform essays).
    Defaults to an 80K prompt-estimated window ceiling (configurable via `MR_MEM_TRUESPAN_MAX_WINDOW_CHARS`)
    so multi-turn sessions compile without 32K micro-chopping or ultra-wide multi-topic coarsening."""
    eff_max_window_chars = resolve_max_window_chars(max_window_chars)
    has_asst = any(sp.role == "assistant" for sp in spans)
    is_essay_stream = (
        bool(spans)
        and not has_asst
        and all(getattr(sp, "source_kind", "") == "longform_essay" for sp in spans)
    )
    if is_essay_stream:
        windows: list[list[Span]] = []
        cur_w: list[Span] = []
        cur_c = 0
        for sp in spans:
            sp_c = len(sp.full_text)
            is_heading_start = sp.full_text.lstrip().startswith("#")
            if cur_w and (
                cur_c + sp_c > eff_max_window_chars
                or (is_heading_start and cur_c >= int(0.65 * eff_max_window_chars))
            ):
                windows.append(cur_w)
                cur_w = [sp]
                cur_c = sp_c
            else:
                cur_w.append(sp)
                cur_c += sp_c
        if cur_w:
            windows.append(cur_w)
        return windows

    def _est_prompt_span_chars(s: Span) -> int:
        header_c = 48 + len(s.session_id) + len(s.timestamp)
        is_heavy = s.kind == "code" or getattr(s, "source_kind", "user_authored") in (
            "tool_log",
            "pasted_external",
        )
        body_c = min(len(s.full_text), 1200 if is_heavy else 2000)
        return header_c + body_c

    exchanges: list[list[Span]] = []
    cur_ex: list[Span] = []
    cur_ex_chars = 0
    burst_cap = max(2400, min(12000, eff_max_window_chars // 4))
    seen_msg_role: dict[int, str] = {}
    for sp in spans:
        is_new_msg = sp.msg_idx not in seen_msg_role
        seen_msg_role[sp.msg_idx] = sp.role
        sp_est = _est_prompt_span_chars(sp)
        if is_new_msg and cur_ex and (
            (sp.role == "user" and any(x.role == "assistant" for x in cur_ex))
            or (cur_ex_chars + sp_est > burst_cap)
        ):
            exchanges.append(cur_ex)
            cur_ex = [sp]
            cur_ex_chars = sp_est
        else:
            cur_ex.append(sp)
            cur_ex_chars += sp_est
    if cur_ex:
        exchanges.append(cur_ex)

    windows = []
    cur_win: list[Span] = []
    cur_c = 0
    for ex in exchanges:
        ex_c = sum(_est_prompt_span_chars(s) for s in ex)
        if cur_win and cur_c + ex_c > eff_max_window_chars:
            windows.append(cur_win)
            cur_win = list(ex)
            cur_c = ex_c
        else:
            cur_win.extend(ex)
            cur_c += ex_c
    if cur_win:
        windows.append(cur_win)
    return windows
