"""Deterministic Code-Safe, Source-Aware & Long-Form Essay Sub-Message Span Pre-Segmenter (`M<k>.<p>`, v4.1.1)."""

from __future__ import annotations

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
    r"^(?:另外|顺便|此外|还有|再记|顺带|同时把|By the way|Also,|Separately,|On another note)",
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
    """Pack fine sentences or bullet items up to `max_chars` without gluing across discourse pivots."""
    cleaned = [s.strip() for s in units if s and s.strip()]
    if not cleaned:
        return []
    chunks: list[str] = []
    buf = ""
    tiny_floor = max(10, min_chars // 2)
    for unit in cleaned:
        is_pivot = respect_pivots and bool(_PIVOT_HEAD_RE.match(unit))
        if not buf:
            buf = unit
        elif not is_pivot and (
            len(buf) < tiny_floor or (len(buf) + len(sep) + len(unit) <= max_chars)
        ):
            buf = f"{buf}{sep}{unit}"
        else:
            chunks.append(buf)
            buf = unit
    if buf:
        if (
            chunks
            and not (respect_pivots and _PIVOT_HEAD_RE.match(buf))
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

    is_user = role == "user"
    cjk_count = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    has_cjk = cjk_count >= 8
    essay_flag = is_longform_essay_text(text, doc_mode=doc_mode)

    if essay_flag:
        min_c = 110 if has_cjk else 180
        max_c = 420 if has_cjk else 640
        split_thresh = 340 if has_cjk else 520
    else:
        min_c = (24 if has_cjk else 55) if is_user else (90 if has_cjk else 140)
        max_c = (72 if has_cjk else 195) if is_user else (290 if has_cjk else 380)
        split_thresh = (48 if has_cjk else 135) if is_user else (240 if has_cjk else 320)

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
                    # Keep multi-line external blockquote intact up to 520 chars so quote context isn't shredded
                    p_src = classify_piece_source_kind(
                        p,
                        role=role,
                        kind="prose",
                        explicit_override=source_kind_override,
                        is_longform_essay=essay_flag,
                    )
                    if p_src in ("pasted_external", "tool_log") and len(p) <= 520:
                        raw_pieces.append(("prose", p))
                        continue

                    bullet_parts = _BULLET_LINE_SPLIT_RE.split(p)
                    if len(bullet_parts) > 1:
                        if len(p) <= max_c:
                            raw_pieces.append(("prose", p))
                        else:
                            for b_chunk in _pack_units(
                                bullet_parts,
                                min_c,
                                max_c,
                                sep="\n",
                                respect_pivots=(is_user and not essay_flag),
                            ):
                                raw_pieces.append(("prose", b_chunk))
                        continue

                    if len(p) <= split_thresh:
                        sents_chk = _SENT_SPLIT_RE.split(p) if (is_user and not essay_flag) else [p]
                        if (
                            is_user
                            and not essay_flag
                            and len(sents_chk) > 1
                            and any(_PIVOT_HEAD_RE.match(s.strip()) for s in sents_chk[1:])
                        ):
                            for chunk in _pack_units(
                                sents_chk, min_c, max_c, sep=" ", respect_pivots=True
                            ):
                                raw_pieces.append(("prose", chunk))
                        else:
                            raw_pieces.append(("prose", p))
                    else:
                        sents = _SENT_SPLIT_RE.split(p)
                        if len(sents) <= 1:
                            sub_clauses = re.split(r"(?<=[,:])\s+|(?<=[，：])\s*|\n+", p)
                            packed = (
                                _pack_units(
                                    sub_clauses,
                                    min_c,
                                    max_c,
                                    sep=" ",
                                    respect_pivots=(is_user and not essay_flag),
                                )
                                if len(sub_clauses) > 1
                                else [p]
                            )
                        else:
                            packed = _pack_units(
                                sents,
                                min_c,
                                max_c,
                                sep=" ",
                                respect_pivots=(is_user and not essay_flag),
                            )
                        for chunk in packed:
                            raw_pieces.append(("prose", chunk))

    merged_pieces: list[tuple[str, str, str]] = []
    i = 0
    while i < len(raw_pieces):
        kind, piece = raw_pieces[i]
        sk_cur = classify_piece_source_kind(
            piece,
            role=role,
            kind=kind,
            explicit_override=source_kind_override,
            is_longform_essay=essay_flag,
        )
        cjk_p = sum(1 for ch in piece if "\u4e00" <= ch <= "\u9fff")
        if (
            kind == "prose"
            and len(piece) < (16 if cjk_p >= 6 else 42)
            and i + 1 < len(raw_pieces)
            and raw_pieces[i + 1][0] == "prose"
            and not _PIVOT_HEAD_RE.match(raw_pieces[i + 1][1])
        ):
            sk_nxt = classify_piece_source_kind(
                raw_pieces[i + 1][1],
                role=role,
                kind=raw_pieces[i + 1][0],
                explicit_override=source_kind_override,
                is_longform_essay=essay_flag,
            )
            if sk_cur == sk_nxt:
                sep = "\n" if essay_flag and piece.lstrip().startswith("#") else " "
                merged_pieces.append(("prose", f"{piece}{sep}{raw_pieces[i + 1][1]}", sk_cur))
                i += 2
                continue
        merged_pieces.append((kind, piece, sk_cur))
        i += 1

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


def render_spans_for_prompt(spans: Sequence[Span], *, assistant_span_budget: int = 380) -> str:
    """Render numbered `M<k>.<p>` spans for compiler prompt WITHOUT collapsing span numbering."""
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
        body = re.sub(r"\s+", " ", sp.full_text).strip() if sp.kind == "prose" else sp.full_text
        budget = (
            640 if sk == "longform_essay" else (560 if sp.role == "user" else assistant_span_budget)
        )
        if len(body) > budget:
            tail = budget // 3
            head = budget - tail
            body = f"{body[:head].rstrip()} … {body[-tail:].lstrip()}"
        lines.append(f"[{meta}] {body}")
    return "\n".join(lines)


def chunk_exchange_windows(
    spans: Sequence[Span], max_window_chars: int = 36000
) -> list[list[Span]]:
    """Split spans into causal sliding windows strictly at user-exchange boundaries (or section boundaries for longform essays)."""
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
                cur_c + sp_c > max_window_chars
                or (is_heading_start and cur_c >= int(0.65 * max_window_chars))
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

    exchanges: list[list[Span]] = []
    cur_ex: list[Span] = []
    seen_msg_role: dict[int, str] = {}
    for sp in spans:
        is_new_msg = sp.msg_idx not in seen_msg_role
        seen_msg_role[sp.msg_idx] = sp.role
        if (
            is_new_msg
            and sp.role == "user"
            and cur_ex
            and any(x.role == "assistant" for x in cur_ex)
        ):
            exchanges.append(cur_ex)
            cur_ex = [sp]
        else:
            cur_ex.append(sp)
    if cur_ex:
        exchanges.append(cur_ex)

    windows = []
    cur_win: list[Span] = []
    cur_c = 0
    for ex in exchanges:
        ex_c = sum(len(s.full_text) for s in ex)
        if cur_win and cur_c + ex_c > max_window_chars:
            windows.append(cur_win)
            cur_win = list(ex)
            cur_c = ex_c
        else:
            cur_win.extend(ex)
            cur_c += ex_c
    if cur_win:
        windows.append(cur_win)
    return windows
