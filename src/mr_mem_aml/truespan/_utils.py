"""Shared leaf helpers for TrueSpan timestamps, hashing, and LLM JSON-array extraction."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import UTC, datetime
from typing import Any

from mr_mem_aml.truespan.bitemporal_a4r import parse_iso_utc

_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", re.IGNORECASE)


def utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def parse_epoch(ts: str | None) -> float | None:
    if not ts or not str(ts).strip():
        return None
    dt = parse_iso_utc(str(ts).strip())
    return dt.timestamp() if dt is not None else None


def extract_json_array(raw_output: str) -> list[dict[str, Any]]:
    text = (raw_output or "").strip()
    if not text:
        return []
    m_fence = _FENCE_RE.search(text)
    if m_fence:
        text = m_fence.group(1).strip()
    lo = text.find("[")
    hi = text.rfind("]")
    if lo == -1 or hi < lo:
        return []
    try:
        parsed = json.loads(text[lo : hi + 1])
    except json.JSONDecodeError:
        return []
    if not isinstance(parsed, list):
        return []
    return [row for row in parsed if isinstance(row, dict)]
