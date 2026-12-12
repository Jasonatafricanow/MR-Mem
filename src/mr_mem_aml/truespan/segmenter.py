"""Deterministic code-safe & cohesive-bullet sub-message span pre-segmenter (M<k>.<p>)."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

_CODE_FENCE_RE = re.compile(r"(```[\s\S]*?```)", re.MULTILINE)
_BLANK_PARA_RE = re.compile(r"\n\s*\n+")
_BULLET_LINE_SPLIT_RE = re.compile(r"\n(?=\s*(?:[-*•]|\d+[.)])\s+)")
_SENT_SPLIT_RE = re.compile(
    r"(?:(?<=[.!?])|(?<=;))\s+(?=[A-Z0-9\"'“‘(\[\u4e00-\u9fff])"
    r"|(?<=[。！？；])\s*(?=[^\s。！？；”’)\]])"
)
_PIVOT_HEAD_RE = re.compile(
    r"^(?:另外|顺便|此外|还有|再记|顺带|同时把|By the way|Also,|Separately,|On another note)",
    re.IGNORECASE,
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

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _pack_units(
    units: list[str],
    min_chars: int,
    max_chars: int,
    *,
    sep: str = " ",
    respect_pivots: bool = True,
) -> list[str]:
    """Pack fine sentences or bullet items up to max_chars without gluing across pivots."""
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


def segment_single_message(
    content: str,
    role: str,
    *,
    msg_idx: int,
    session_id: str = "S1",
    speaker: str = "",
    timestamp: str = "",
) -> list[Span]:
    """Deterministically split a single message into M<k>.<p> prose and atomic code spans."""
    text = (content or "").strip()
    msg_id = f"M{msg_idx}"
    eff_speaker = speaker or ("User" if role == "user" else "Assistant")
    if not text:
        return []

    is_user = role == "user"
    cjk_count = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    has_cjk = cjk_count >= 8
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
        for para in _BLANK_PARA_RE.split(token):
            p = para.strip()
            if not p:
                continue
            bullet_parts = _BULLET_LINE_SPLIT_RE.split(p)
            if len(bullet_parts) > 1:
                if len(p) <= max_c:
                    raw_pieces.append(("prose", p))
                else:
                    for b_chunk in _pack_units(
                        bullet_parts, min_c, max_c, sep="\n", respect_pivots=is_user
                    ):
                        raw_pieces.append(("prose", b_chunk))
                continue

            if len(p) <= split_thresh:
                sents_chk = _SENT_SPLIT_RE.split(p) if is_user else [p]
                if (
                    is_user
                    and len(sents_chk) > 1
                    and any(_PIVOT_HEAD_RE.match(s.strip()) for s in sents_chk[1:])
                ):
                    for chunk in _pack_units(sents_chk, min_c, max_c, sep=" ", respect_pivots=True):
                        raw_pieces.append(("prose", chunk))
                else:
                    raw_pieces.append(("prose", p))
            else:
                sents = _SENT_SPLIT_RE.split(p)
                if len(sents) <= 1:
                    sub_clauses = re.split(r"(?<=[,:])\s+|(?<=[，：])\s*|\n+", p)
                    packed = (
                        _pack_units(sub_clauses, min_c, max_c, sep=" ", respect_pivots=is_user)
                        if len(sub_clauses) > 1
                        else [p]
                    )
                else:
                    packed = _pack_units(sents, min_c, max_c, sep=" ", respect_pivots=is_user)
                for chunk in packed:
                    raw_pieces.append(("prose", chunk))

    merged_pieces: list[tuple[str, str]] = []
    i = 0
    while i < len(raw_pieces):
        kind, piece = raw_pieces[i]
        cjk_p = sum(1 for ch in piece if "\u4e00" <= ch <= "\u9fff")
        if (
            kind == "prose"
            and len(piece) < (16 if cjk_p >= 6 else 42)
            and i + 1 < len(raw_pieces)
            and raw_pieces[i + 1][0] == "prose"
            and not _PIVOT_HEAD_RE.match(raw_pieces[i + 1][1])
        ):
            merged_pieces.append(("prose", f"{piece} {raw_pieces[i + 1][1]}"))
            i += 2
        else:
            merged_pieces.append((kind, piece))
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
        )
        for p_idx, (kind, piece) in enumerate(merged_pieces, start=1)
    ]


def presegment_messages(messages: Sequence[dict[str, Any]], start_msg_idx: int = 1) -> list[Span]:
    """Pre-segment a sequence of message dicts into ordered Span objects."""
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
            )
        )
    return all_spans


def render_spans_for_prompt(spans: Sequence[Span], *, assistant_span_budget: int = 380) -> str:
    """Render numbered M<k>.<p> spans for compiler prompt without collapsing span numbering."""
    lines: list[str] = []
    for sp in spans:
        meta = f"{sp.span_id} | {sp.role}:{sp.speaker} | {sp.session_id}"
        if sp.timestamp:
            meta += f" | {sp.timestamp}"
        if sp.kind == "code":
            meta += " | CODE"
        body = re.sub(r"\s+", " ", sp.full_text).strip() if sp.kind == "prose" else sp.full_text
        budget = 560 if sp.role == "user" else assistant_span_budget
        if len(body) > budget:
            tail = budget // 3
            head = budget - tail
            body = f"{body[:head].rstrip()} … {body[-tail:].lstrip()}"
        lines.append(f"[{meta}] {body}")
    return "\n".join(lines)


def chunk_exchange_windows(
    spans: Sequence[Span], max_window_chars: int = 36000
) -> list[list[Span]]:
    """Split spans into causal sliding windows strictly at user-exchange boundaries."""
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

    windows: list[list[Span]] = []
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
