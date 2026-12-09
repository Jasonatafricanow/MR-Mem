"""Read-only export projections (/v1/export/{memories,segments,evidence}).

Replaces direct downstream SQLite file access (facetide-mcp, Atlas) with
multi-tenant, bitemporal (as_of), policy-profile, and SHA-256 fingerprint-
verified projections executed on the RuntimeHost owner thread.
"""

from __future__ import annotations

import hashlib
import re
from datetime import UTC, date, datetime, time
from typing import TYPE_CHECKING, Any

from mr_mem_aml.config import POLICY_PROFILES
from mr_mem_aml.source_store import user_scope

if TYPE_CHECKING:
    from mr_mem_aml.runtime import MemoryRuntime

_DATE_ONLY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
MAX_EXPORT_LIMIT = 200
DEFAULT_EXPORT_LIMIT = 50
MAX_EVIDENCE_RECORDS = 50


def _invalid(msg: str) -> Exception:
    from mr_mem_aml.runtime import InvalidRequest

    return InvalidRequest(msg)


def _require_user_id(payload: object) -> str:
    if not isinstance(payload, dict):
        raise _invalid("JSON object required")
    user_id = payload.get("user_id")
    if not isinstance(user_id, str) or not user_id.strip():
        raise _invalid("user_id must be a nonempty string")
    return user_id


def _parse_iso_as_of(value: object, *, field: str = "as_of") -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise _invalid(f"{field} must be a timezone-aware ISO-8601 string")
    try:
        dt = datetime.fromisoformat(value.strip())
    except ValueError as exc:
        raise _invalid(f"{field} must be a valid ISO-8601 timestamp") from exc
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise _invalid(f"{field} must include timezone")
    return dt.astimezone(UTC)


def _parse_bound(value: object, *, field: str, is_end: bool) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise _invalid(f"{field} must be a YYYY-MM-DD date or timezone-aware ISO-8601 timestamp")
    raw = value.strip()
    if _DATE_ONLY_RE.match(raw):
        try:
            d = date.fromisoformat(raw)
        except ValueError as exc:
            raise _invalid(f"{field} must be a valid YYYY-MM-DD date") from exc
        if is_end:
            return datetime.combine(d, time.max, tzinfo=UTC)
        return datetime.combine(d, time.min, tzinfo=UTC)
    return _parse_iso_as_of(raw, field=field)


def _parse_pagination(payload: dict[str, Any]) -> tuple[int, int]:
    offset = payload.get("offset", 0)
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        raise _invalid("offset must be an integer >= 0")
    limit = payload.get("limit", DEFAULT_EXPORT_LIMIT)
    if (
        isinstance(limit, bool)
        or not isinstance(limit, int)
        or not (1 <= limit <= MAX_EXPORT_LIMIT)
    ):
        raise _invalid(f"limit must be an integer in [1, {MAX_EXPORT_LIMIT}]")
    return offset, limit


def _resolve_policy_profile(policy_profile: str | None, default_profile: str) -> str:
    if policy_profile is None:
        return default_profile
    cleaned = policy_profile.strip()
    if cleaned not in POLICY_PROFILES:
        raise _invalid(
            "X-MRMem-Policy-Profile must be 'aml_benchmark' or 'production_assistant'"
        )
    return cleaned


def _content_sha256(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _load_thread_rows(
    runtime: MemoryRuntime, user_id: str, max_seq: int
) -> tuple[dict[str, dict[str, Any]], dict[str, list[str]]]:
    """Read threads (latest version <= max_seq) and all thread_members for user_id."""
    source = runtime.source
    with source._lock:
        versions = source._conn.execute(
            "SELECT thread_id, window_id, last_seq, summary FROM threads "
            "WHERE user_id=? AND last_seq<=? ORDER BY last_seq, rowid",
            (user_id, max_seq),
        ).fetchall()
        members = source._conn.execute(
            "SELECT memory_id, thread_id FROM thread_members WHERE user_id=? ORDER BY rowid",
            (user_id,),
        ).fetchall()
    latest: dict[str, dict[str, Any]] = {}
    for thread_id, window_id, last_seq, summary in versions:
        latest[str(thread_id)] = {
            "thread_id": str(thread_id),
            "window_id": str(window_id),
            "last_seq": int(last_seq),
            "summary": str(summary or ""),
        }
    by_thread: dict[str, list[str]] = {}
    for memory_id, thread_id in members:
        by_thread.setdefault(str(thread_id), []).append(str(memory_id))
    return latest, by_thread


def validate_export_memories(
    payload: object,
    *,
    default_policy_profile: str,
    policy_profile: str | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    user_id = _require_user_id(payload)
    assert isinstance(payload, dict)
    effective_profile = _resolve_policy_profile(policy_profile, default_policy_profile)
    raw_as_of = payload.get("as_of")
    cutoff = _parse_iso_as_of(raw_as_of) if raw_as_of is not None else (now or datetime.now(UTC))
    occurred_from = (
        _parse_bound(payload["occurred_from"], field="occurred_from", is_end=False)
        if payload.get("occurred_from") is not None
        else None
    )
    occurred_to = (
        _parse_bound(payload["occurred_to"], field="occurred_to", is_end=True)
        if payload.get("occurred_to") is not None
        else None
    )
    memory_ids_raw = payload.get("memory_ids")
    memory_ids: set[str] | None = None
    if memory_ids_raw is not None:
        if (
            not isinstance(memory_ids_raw, list)
            or any(not isinstance(m, str) or not m.strip() for m in memory_ids_raw)
        ):
            raise _invalid("memory_ids must be a list of nonempty strings")
        memory_ids = set(memory_ids_raw)
    active_only = payload.get("active_only", True)
    if not isinstance(active_only, bool):
        raise _invalid("active_only must be a boolean")
    include_segments = payload.get("include_segments", False)
    if not isinstance(include_segments, bool):
        raise _invalid("include_segments must be a boolean")
    offset, limit = _parse_pagination(payload)
    return {
        "user_id": user_id,
        "cutoff": cutoff.astimezone(UTC),
        "policy_profile": effective_profile,
        "occurred_from": occurred_from,
        "occurred_to": occurred_to,
        "memory_ids": memory_ids,
        "active_only": active_only,
        "include_segments": include_segments,
        "offset": offset,
        "limit": limit,
    }


def validate_export_segments(
    payload: object,
    *,
    default_policy_profile: str,
    policy_profile: str | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    user_id = _require_user_id(payload)
    assert isinstance(payload, dict)
    effective_profile = _resolve_policy_profile(policy_profile, default_policy_profile)
    raw_as_of = payload.get("as_of")
    cutoff = _parse_iso_as_of(raw_as_of) if raw_as_of is not None else (now or datetime.now(UTC))
    offset, limit = _parse_pagination(payload)
    return {
        "user_id": user_id,
        "cutoff": cutoff.astimezone(UTC),
        "policy_profile": effective_profile,
        "offset": offset,
        "limit": limit,
    }


def validate_export_evidence(
    payload: object,
    *,
    default_policy_profile: str,
    policy_profile: str | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    user_id = _require_user_id(payload)
    assert isinstance(payload, dict)
    effective_profile = _resolve_policy_profile(policy_profile, default_policy_profile)
    raw_as_of = payload.get("as_of")
    cutoff = _parse_iso_as_of(raw_as_of) if raw_as_of is not None else (now or datetime.now(UTC))

    has_records = payload.get("record_ids") is not None
    has_memory = payload.get("memory_id") is not None or payload.get("ref_index") is not None
    if has_records == has_memory:
        raise _invalid("specify either record_ids or (memory_id, ref_index)")

    if has_records:
        raw_ids = payload.get("record_ids")
        if (
            not isinstance(raw_ids, list)
            or not raw_ids
            or len(raw_ids) > MAX_EVIDENCE_RECORDS
            or any(not isinstance(r, str) or not r.strip() for r in raw_ids)
        ):
            raise _invalid(
                f"record_ids must be a list of 1..{MAX_EVIDENCE_RECORDS} nonempty strings"
            )
        expected_fps_raw = payload.get("expected_fingerprints")
        expected_fps: dict[str, str] = {}
        if expected_fps_raw is not None:
            if not isinstance(expected_fps_raw, dict) or any(
                not isinstance(k, str) or not isinstance(v, str)
                for k, v in expected_fps_raw.items()
            ):
                raise _invalid("expected_fingerprints must be a mapping of string to string")
            expected_fps = dict(expected_fps_raw)
        return {
            "mode": "record_ids",
            "user_id": user_id,
            "cutoff": cutoff.astimezone(UTC),
            "policy_profile": effective_profile,
            "record_ids": list(dict.fromkeys(raw_ids)),
            "expected_fingerprints": expected_fps,
        }

    memory_id = payload.get("memory_id")
    ref_index = payload.get("ref_index")
    if not isinstance(memory_id, str) or not memory_id.strip():
        raise _invalid("memory_id must be a nonempty string")
    if isinstance(ref_index, bool) or not isinstance(ref_index, int) or ref_index < 0:
        raise _invalid("ref_index must be an integer >= 0")
    expected_fp = payload.get("expected_fingerprint")
    if expected_fp is not None and (not isinstance(expected_fp, str) or not expected_fp.strip()):
        raise _invalid("expected_fingerprint must be a nonempty string")
    return {
        "mode": "memory_ref",
        "user_id": user_id,
        "cutoff": cutoff.astimezone(UTC),
        "policy_profile": effective_profile,
        "memory_id": memory_id,
        "ref_index": ref_index,
        "expected_fingerprint": expected_fp,
    }


def _collect_visible_segments(
    runtime: MemoryRuntime,
    user_id: str,
    max_seq: int,
    allowed_memory_ids: set[str],
) -> list[dict[str, Any]]:
    latest, by_thread = _load_thread_rows(runtime, user_id, max_seq)
    segments: list[dict[str, Any]] = []
    for thread_id, info in latest.items():
        if not info["summary"].strip():
            continue
        member_ids = by_thread.get(thread_id, [])
        if not member_ids:
            continue
        if not all(mid in allowed_memory_ids for mid in member_ids):
            continue
        segments.append(
            {
                "thread_id": info["thread_id"],
                "window_id": info["window_id"],
                "last_seq": info["last_seq"],
                "summary": info["summary"],
                "member_ids": list(member_ids),
            }
        )
    segments.sort(key=lambda item: (-item["last_seq"], item["thread_id"]))
    return segments


def export_memories(
    runtime: MemoryRuntime,
    payload: object,
    *,
    policy_profile: str | None = None,
) -> dict[str, Any]:
    req = validate_export_memories(
        payload,
        default_policy_profile=runtime.config.policy_profile,
        policy_profile=policy_profile,
        now=runtime._clock.now(),
    )
    user_id: str = req["user_id"]
    cutoff: datetime = req["cutoff"]
    effective_profile: str = req["policy_profile"]
    scope = user_scope(user_id)
    ctx = runtime._cutoff_context(scope, user_id, cutoff)
    visible_records: set[str] = ctx["visible_records"]
    active_ids: set[str] = ctx["active_ids"]
    forgotten_ids: set[str] = ctx["forgotten_ids"]

    all_mems = runtime.core.canonical.load_all()
    segments_by_memory: dict[str, list[dict[str, Any]]] = {}
    if req["include_segments"]:
        allowed_for_segments = {
            m.memory_id
            for m in all_mems
            if m.scope == scope
            and m.known_at <= cutoff
            and m.memory_id not in forgotten_ids
            and all(ref.record_id in visible_records for ref in m.provenance.source_refs)
        }
        for seg in _collect_visible_segments(
            runtime, user_id, ctx["max_seq"], allowed_for_segments
        ):
            for mid in seg["member_ids"]:
                segments_by_memory.setdefault(mid, []).append(seg)

    items: list[dict[str, Any]] = []
    for mem in all_mems:
        if mem.scope != scope or mem.known_at > cutoff:
            continue
        if req["memory_ids"] is not None and mem.memory_id not in req["memory_ids"]:
            continue
        if not all(ref.record_id in visible_records for ref in mem.provenance.source_refs):
            continue
        if effective_profile == "production_assistant" and mem.memory_id in forgotten_ids:
            continue
        if req["active_only"] and mem.memory_id not in active_ids:
            continue

        # Fail-closed SHA-256 verification for every SourceRef
        verified_refs: list[dict[str, Any]] = []
        given_times: list[datetime] = []
        valid = True
        for ref in mem.provenance.source_refs:
            msg = runtime.source.message_for(ref)
            if msg is None:
                valid = False
                break
            if _content_sha256(msg.content) != ref.fingerprint:
                valid = False
                break
            tg = runtime.source.time_given(ref.record_id)
            if tg:
                occ_utc = msg.occurred_at.astimezone(UTC)
                given_times.append(occ_utc)
                ref_occ: str | None = occ_utc.isoformat()
            else:
                ref_occ = None
            verified_refs.append(
                {
                    "record_id": ref.record_id,
                    "session_id": ref.session_id,
                    "fingerprint": ref.fingerprint,
                    "occurred_at": ref_occ,
                    "time_given": tg,
                }
            )
        if not valid:
            continue

        occurred_dt = min(given_times) if given_times else None
        if req["occurred_from"] is not None or req["occurred_to"] is not None:
            if occurred_dt is None:
                continue
            if req["occurred_from"] is not None and occurred_dt < req["occurred_from"]:
                continue
            if req["occurred_to"] is not None and occurred_dt > req["occurred_to"]:
                continue

        occurred_iso = occurred_dt.isoformat() if occurred_dt is not None else None
        items.append(
            {
                "memory_id": mem.memory_id,
                "content": mem.content,
                "lifecycle": mem.lifecycle.value,
                "occurred_at": occurred_iso,
                "known_at": mem.known_at.astimezone(UTC).isoformat(),
                "compiler_version": mem.provenance.extractor_version,
                "attributes": dict(mem.attributes),
                "supports_memory_ids": list(mem.supports_memory_ids),
                "contradicts_memory_ids": list(mem.contradicts_memory_ids),
                "source_refs": verified_refs,
                "segments": segments_by_memory.get(mem.memory_id, [])
                if req["include_segments"]
                else [],
            }
        )

    items.sort(
        key=lambda item: (
            item["occurred_at"] is None,
            item["occurred_at"] or "",
            item["memory_id"],
        )
    )
    total = len(items)
    offset = req["offset"]
    limit = req["limit"]
    return {
        "user_id": user_id,
        "as_of": cutoff.isoformat(),
        "policy_profile": effective_profile,
        "total": total,
        "offset": offset,
        "limit": limit,
        "data": items[offset : offset + limit],
    }


def export_segments(
    runtime: MemoryRuntime,
    payload: object,
    *,
    policy_profile: str | None = None,
) -> dict[str, Any]:
    req = validate_export_segments(
        payload,
        default_policy_profile=runtime.config.policy_profile,
        policy_profile=policy_profile,
        now=runtime._clock.now(),
    )
    user_id: str = req["user_id"]
    cutoff: datetime = req["cutoff"]
    effective_profile: str = req["policy_profile"]
    scope = user_scope(user_id)
    ctx = runtime._cutoff_context(scope, user_id, cutoff)
    visible_records: set[str] = ctx["visible_records"]
    forgotten_ids: set[str] = ctx["forgotten_ids"]

    allowed_memory_ids = {
        m.memory_id
        for m in runtime.core.canonical.load_all()
        if m.scope == scope
        and m.known_at <= cutoff
        and m.memory_id not in forgotten_ids
        and all(ref.record_id in visible_records for ref in m.provenance.source_refs)
    }
    segments = _collect_visible_segments(runtime, user_id, ctx["max_seq"], allowed_memory_ids)
    total = len(segments)
    offset = req["offset"]
    limit = req["limit"]
    return {
        "user_id": user_id,
        "as_of": cutoff.isoformat(),
        "policy_profile": effective_profile,
        "total": total,
        "offset": offset,
        "limit": limit,
        "data": segments[offset : offset + limit],
    }


def export_evidence(
    runtime: MemoryRuntime,
    payload: object,
    *,
    policy_profile: str | None = None,
) -> dict[str, Any]:
    req = validate_export_evidence(
        payload,
        default_policy_profile=runtime.config.policy_profile,
        policy_profile=policy_profile,
        now=runtime._clock.now(),
    )
    user_id: str = req["user_id"]
    cutoff: datetime = req["cutoff"]
    effective_profile: str = req["policy_profile"]
    scope = user_scope(user_id)
    ctx = runtime._cutoff_context(scope, user_id, cutoff)
    visible_records: set[str] = ctx["visible_records"]
    active_ids: set[str] = ctx["active_ids"]
    forgotten_ids: set[str] = ctx["forgotten_ids"]

    # Build forgotten-only record set for production_assistant bypass prevention
    blocked_records: set[str] = set()
    if effective_profile == "production_assistant" and forgotten_ids:
        forgotten_refs: set[str] = set()
        active_refs: set[str] = set()
        for mem in runtime.core.canonical.load_all():
            if mem.scope != scope:
                continue
            if mem.memory_id in forgotten_ids:
                for ref in mem.provenance.source_refs:
                    forgotten_refs.add(ref.record_id)
            if mem.memory_id in active_ids:
                for ref in mem.provenance.source_refs:
                    active_refs.add(ref.record_id)
        blocked_records = forgotten_refs - active_refs

    targets: list[tuple[str, str | None]] = []
    if req["mode"] == "record_ids":
        expected_fps: dict[str, str] = req["expected_fingerprints"]
        for rid in req["record_ids"]:
            targets.append((rid, expected_fps.get(rid)))
    else:
        mem = runtime.core.canonical.get(req["memory_id"])
        if (
            mem is not None
            and mem.scope == scope
            and mem.known_at <= cutoff
            and all(ref.record_id in visible_records for ref in mem.provenance.source_refs)
            and not (effective_profile == "production_assistant" and mem.memory_id in forgotten_ids)
        ):
            refs = mem.provenance.source_refs
            idx = req["ref_index"]
            if 0 <= idx < len(refs):
                ref = refs[idx]
                exp_fp = req["expected_fingerprint"]
                if exp_fp is None or exp_fp == ref.fingerprint:
                    targets.append((ref.record_id, exp_fp or ref.fingerprint))

    items: list[dict[str, Any]] = []
    for record_id, expected_fp in targets:
        if record_id not in visible_records:
            continue
        if record_id in blocked_records:
            continue
        msg = runtime.source.message_by_record(record_id)
        if msg is None or msg.user_id != user_id:
            continue
        actual_fp = _content_sha256(msg.content)
        if actual_fp != msg.fingerprint:
            continue
        if expected_fp is not None and actual_fp != expected_fp:
            continue
        tg = runtime.source.time_given(record_id)
        items.append(
            {
                "record_id": msg.record_id,
                "session_id": msg.session_id,
                "role": msg.role,
                "speaker": msg.speaker,
                "content": msg.content,
                "occurred_at": msg.occurred_at.astimezone(UTC).isoformat() if tg else None,
                "time_given": tg,
                "fingerprint": msg.fingerprint,
                "verification": "source_fingerprint_matched",
            }
        )

    return {
        "user_id": user_id,
        "as_of": cutoff.isoformat(),
        "policy_profile": effective_profile,
        "total": len(items),
        "data": items,
    }
