"""Shared leaf helpers for TrueSpan timestamps, hashing, and LLM JSON-array extraction."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", re.IGNORECASE)
_SLUG_SAFE_RE = re.compile(r"[^a-z0-9]+")
_GENERIC_PATH_ROOTS: frozenset[str] = frozenset(
    {"src", "lib", "app", "pkg", "packages", "tests", "test", "scripts", "internal", "cmd"}
)
_GENERIC_SCOPE_REPOS: frozenset[str] = frozenset(
    {"", "default", "work", "general", "misc", "all", "*", "companion", "main"}
)
_CODE_EXTS: frozenset[str] = frozenset(
    {
        "py", "js", "ts", "tsx", "jsx", "md", "sh", "db", "go", "rs",
        "json", "toml", "yml", "yaml", "sql", "html", "css", "mjs", "cjs",
    }
)


def is_branch_control_facet(facet: str) -> bool:
    """Return True for internal branch lifecycle tags (`br:t:*`, `br:x`, `branch:*`)."""
    low = (facet or "").strip().lower()
    return (
        low == "br:x"
        or low == "branch:abandoned"
        or low.startswith("br:t:")
        or low.startswith("branch:tentative:")
    )


def normalize_branch_run_key(run_id: str) -> str:
    """Compact deterministic run key (<= 12 chars) so `br:t:<key>` stays well under 32 chars."""
    clean = (run_id or "").strip()
    if not clean:
        return "anon"
    if len(clean) <= 12 and re.fullmatch(r"[A-Za-z0-9_-]+", clean):
        return clean.lower()
    return sha256_text(clean)[:10]


def format_tentative_branch_facet(run_id: str) -> str:
    """Format compact tentative branch facet (`br:t:<run_key>`, <= 17 chars)."""
    return f"br:t:{normalize_branch_run_key(run_id)}"


def parse_branch_state(facets: Sequence[str]) -> tuple[str | None, str | None]:
    """Return `(state, run_key)` where state is `'abandoned'`, `'tentative'`, or `None`."""
    tentative_key: str | None = None
    for raw in facets:
        s = str(raw or "").strip()
        low = s.lower()
        if low in ("br:x", "branch:abandoned"):
            return "abandoned", None
        if low.startswith("br:t:"):
            tentative_key = normalize_branch_run_key(s[5:])
        elif low.startswith("branch:tentative:"):
            tentative_key = normalize_branch_run_key(s[17:])
    if tentative_key is not None:
        return "tentative", tentative_key
    return None, None


def filter_business_facets(facets: Sequence[str]) -> list[str]:
    """Return non-control user/domain facets preserving order."""
    return [f for f in facets if f and not is_branch_control_facet(f)]


def slugify_tree_key(raw: str, *, max_len: int = 28) -> str:
    """Normalize a repo/module/anchor label into a lowercase `[a-z0-9_]` slug."""
    s = (raw or "").strip().lower()
    slug = _SLUG_SAFE_RE.sub("_", s).strip("_")
    if not slug:
        return sha256_text(s or "empty")[:8]
    if len(slug) > max_len:
        return f"{slug[: max_len - 7].rstrip('_')}_{sha256_text(s)[:6]}"
    return slug


def extract_scope_repo_slug(scope: str | None) -> str | None:
    """Extract explicit project/repo slug from concrete scopes like `work:mr-mem` or `proj:wb`."""
    raw = (scope or "").strip().lower()
    if ":" not in raw:
        return None
    _, rest = raw.split(":", 1)
    repo_part = rest.split("/", 1)[0].strip()
    if repo_part in _GENERIC_SCOPE_REPOS:
        return None
    return slugify_tree_key(repo_part, max_len=28)


_API_ROUTE_PREFIXES: frozenset[str] = frozenset({"v1", "v2", "v3", "api", "admin", "http", "https"})


def extract_path_repo_and_module(identifier: str) -> tuple[str | None, str | None]:
    """Parse a structured code identifier/path into `(repo_or_pkg_slug, module_key)`."""
    tok = (identifier or "").strip().strip("./:").lower()
    if not tok:
        return None, None
    if "/" in tok:
        parts = [p for p in tok.split("/") if p]
        if not parts or all(p.isdigit() for p in parts):
            return None, None
        if parts[0] in _API_ROUTE_PREFIXES and not any(
            "." in parts[-1] and parts[-1].rsplit(".", 1)[-1] in _CODE_EXTS for _ in (0,)
        ):
            return None, None
        while len(parts) > 1 and parts[0] in _GENERIC_PATH_ROOTS:
            parts = parts[1:]
        if not parts or all(p.isdigit() for p in parts):
            return None, None
        last = parts[-1]
        if "." in last:
            stem, ext = last.rsplit(".", 1)
            if ext in _CODE_EXTS and stem:
                parts[-1] = stem
        if len(parts) >= 2:
            repo = slugify_tree_key(parts[0], max_len=24)
            mod_parts = parts[1:]
            mod = ".".join(slugify_tree_key(p, max_len=20) for p in mod_parts[:2])
            return repo, mod
        return None, slugify_tree_key(parts[0], max_len=24)
    if "." in tok:
        parts = [p for p in tok.split(".") if p]
        if all(p.isdigit() for p in parts):
            return None, None
        if len(parts) >= 2 and parts[-1] in _CODE_EXTS:
            stem = ".".join(parts[:-1])
            return None, slugify_tree_key(stem, max_len=24) if stem else None
        if len(parts) >= 2:
            return None, ".".join(slugify_tree_key(p, max_len=20) for p in parts[:2])
    return None, None


def sb_num_sort_key(global_id: str) -> tuple[int, str]:
    """Deterministic `(sb_num, global_id)` ascending sort key for prefix-cache stability."""
    g = (global_id or "").strip()
    if g.startswith("N") and g[1:].isdigit():
        return int(g[1:]), g
    return 10**9, g


def utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def parse_epoch(ts: str | None) -> float | None:
    if not ts or not str(ts).strip():
        return None
    from mr_mem_aml.truespan.bitemporal_a4r import parse_iso_utc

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
