"""Stateless ingest normalization, span deduplication keys, and block compilation helpers."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace as dc_replace
from datetime import UTC, datetime
from typing import Any

from mr_mem.contracts.compile_profile import CompileProfile, scrub_forbidden_numbers_lossless
from mr_mem_aml.truespan._utils import utc_now_iso as _utc_now_iso
from mr_mem_aml.truespan.contract import (
    CompiledSB,
    ContractViolation,
    close_orphan_assistant_evidence,
    extract_noop_span_ids,
    lint_sb_text,
    parse_and_lock_window,
)
from mr_mem_aml.truespan.engine import normalize_span_asset
from mr_mem_aml.truespan.segmenter import VALID_SOURCE_KINDS, Span

_GOV_ACTIONS = frozenset(
    {
        "updates",
        "update",
        "revise",
        "forgets",
        "forget",
        "retract",
        "contradicts",
        "contradict",
        "extend",
    }
)
_GOV_LIST_FIELDS = (("contradicts", True), ("updates", True), ("forgets", True), ("facets", False))
_INBOUND_SOURCE_KIND_ALIASES: dict[str, str] = {
    "engineering_note": "user_authored",
    "agent_note": "user_authored",
}
_VALID_ROLES = frozenset({"user", "assistant", "system", "tool"})


def span_content_sha256(text: str) -> str:
    """Canonical SHA-256 of normalized span text for (session_id, role, content_sha256) dedup."""
    normalized = (text or "").replace("\r\n", "\n").strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def span_dedup_key(session_id: str, role: str, text: str) -> tuple[str, str, str]:
    """Build canonical span-level incremental deduplication key."""
    return (
        str(session_id or "").strip(),
        str(role or "").strip(),
        span_content_sha256(text),
    )


def extract_inline_governance_ops(inline_proposal: Any) -> list[dict[str, Any]]:
    """Extract canonical governance-mutating directives from an inline_proposal payload."""
    if not isinstance(inline_proposal, Mapping):
        return []
    raw_items = inline_proposal.get("items")
    if not isinstance(raw_items, Sequence) or isinstance(raw_items, (str, bytes)):
        return []
    ops: list[dict[str, Any]] = []
    for item in raw_items:
        if not isinstance(item, Mapping):
            continue
        act = str(item.get("action") or "").strip().lower()
        op: dict[str, Any] = {}
        for key, upper in _GOV_LIST_FIELDS:
            vals = sorted(
                {
                    (s.upper() if upper else s)
                    for x in (item.get(key) or ())
                    if (s := str(x).strip())
                }
            )
            if vals:
                op[key] = vals
        for key, upper in (("target_id", True), ("occurred_at_hint", False)):
            raw_v = str(item.get(key) or "").strip()
            if raw_v:
                op[key] = raw_v.upper() if upper else raw_v
        if op or act in _GOV_ACTIONS:
            op["action"] = act
            ops.append(op)
    return ops


def renumber_spans(spans: Sequence[Span], *, start_msg_idx: int) -> list[Span]:
    """Renumber surviving spans contiguously from ``start_msg_idx`` while preserving message grouping."""
    if not spans:
        return []
    out: list[Span] = []
    cur_orig_msg_idx: int | None = None
    next_midx = int(start_msg_idx) - 1
    part_idx = 0
    for sp in spans:
        if sp.msg_idx != cur_orig_msg_idx:
            cur_orig_msg_idx = sp.msg_idx
            next_midx += 1
            part_idx = 1
        else:
            part_idx += 1
        msg_id = f"M{next_midx}"
        out.append(
            dc_replace(
                sp,
                span_id=f"{msg_id}.{part_idx}",
                msg_id=msg_id,
                msg_idx=next_midx,
                part_idx=part_idx,
            )
        )
    return out


def normalize_timestamp_str(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        sec = float(val) / 1000.0 if abs(float(val)) > 1e11 else float(val)
        return datetime.fromtimestamp(sec, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    return str(val).strip()


def build_deterministic_summary(spans: Sequence[Span], *, technical: bool) -> str:
    """Create a contract-valid, number-scrubbed atomic SB summary when running zero-key."""
    user_texts = [sp.full_text.strip() for sp in spans if sp.role == "user" and sp.full_text.strip()]
    base_texts = user_texts or [sp.full_text.strip() for sp in spans if sp.full_text.strip()]
    joined = "；".join(t.replace("\n", " ") for t in base_texts[:4])
    cleaned = scrub_forbidden_numbers_lossless(joined, technical=technical)
    cleaned = " ".join(cleaned.split())
    if len(cleaned) > 220:
        cleaned = cleaned[:220].rstrip(" ，,、;；")
    if len(cleaned) < 18:
        prefix = "研发工作推进与实证记录：" if technical else "会话记录与关键要点整理："
        cleaned = prefix + (cleaned or "已归档当前轮次内容摘要")
    if len(cleaned) < 18:
        cleaned = cleaned + "并保留完整原始切片引用"
    if lint_sb_text(cleaned, domain=("rd" if technical else "chat")):
        cleaned = (
            "记录当前工作会话关键决策、排查步骤与对应实证片段引用"
            if technical
            else "记录当前日常会话核心事项、偏好变更与对应原文片段引用"
        )
    return cleaned


def normalize_inbound_source_kind(raw_sk: object, *, field_label: str) -> tuple[str, str | None]:
    sk = str(raw_sk).strip()
    if sk in VALID_SOURCE_KINDS:
        return sk, None
    mapped = _INBOUND_SOURCE_KIND_ALIASES.get(sk.lower())
    if mapped is not None:
        return mapped, sk
    raise ValueError(f"{field_label} invalid: {sk!r}; valid: {sorted(VALID_SOURCE_KINDS)}")


def _coerce_raw_messages(
    payload: Mapping[str, Any],
    *,
    session_id: str,
    top_sk_raw: Any,
) -> list[Any]:
    raw_msgs = payload.get("messages")
    if raw_msgs is not None:
        if not isinstance(raw_msgs, list) or not raw_msgs:
            raise ValueError("messages must be a nonempty list")
        return raw_msgs
    content = payload.get("content")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("either 'messages' or nonempty 'content' is required")
    role = str(payload.get("role") or "user").strip()
    if role not in _VALID_ROLES:
        raise ValueError(f"unsupported role {role!r}")
    single: dict[str, Any] = {
        "role": role,
        "content": content,
        "session_id": session_id,
        "timestamp": normalize_timestamp_str(payload.get("timestamp")) or _utc_now_iso(),
    }
    if payload.get("speaker"):
        single["speaker"] = str(payload["speaker"]).strip()
    if top_sk_raw is not None:
        single["source_kind"] = top_sk_raw
    if isinstance(payload.get("meta"), Mapping):
        single["meta"] = dict(payload["meta"])
    if payload.get("attachments") is not None:
        single["attachments"] = payload["attachments"]
    return [single]


def _validate_message_attachments(raw_atts: Any, *, idx: int) -> list[dict[str, Any]]:
    if raw_atts is None:
        return []
    if not isinstance(raw_atts, list):
        raise ValueError(f"messages[{idx}].attachments must be a list of metadata dicts")
    clean_atts: list[dict[str, Any]] = []
    for a_i, raw_a in enumerate(raw_atts):
        # Validate zero-binary + schema eagerly before any persistence
        ref = normalize_span_asset("_validate", raw_a, default_ord=a_i)
        att_dict = ref.to_dict(abstract_only=False)
        att_dict.pop("span_id", None)
        if isinstance(raw_a, Mapping) and raw_a.get("part_idx") is not None:
            att_dict["part_idx"] = int(raw_a["part_idx"])
        clean_atts.append(att_dict)
    return clean_atts


def _normalize_single_message(
    item: Any,
    *,
    idx: int,
    session_id: str,
    top_sk: str | None,
    top_orig_sk: str | None,
) -> tuple[dict[str, Any], str | None, list[dict[str, Any]]]:
    if not isinstance(item, dict):
        raise ValueError(f"messages[{idx}] must be an object")
    content = item.get("content")
    if not isinstance(content, str) or not content.strip():
        raise ValueError(f"messages[{idx}].content must be a nonempty string")
    role = str(item.get("role") or "user").strip()
    if role not in _VALID_ROLES:
        raise ValueError(f"messages[{idx}].role unsupported: {role!r}")
    msg_sk, orig_sk = top_sk, top_orig_sk
    if item.get("source_kind") is not None:
        msg_sk, orig_sk = normalize_inbound_source_kind(
            item["source_kind"], field_label=f"messages[{idx}].source_kind"
        )
    clean_atts = _validate_message_attachments(item.get("attachments"), idx=idx)
    msg_obj: dict[str, Any] = {
        "session_id": str(item.get("session_id") or session_id).strip() or session_id,
        "role": role,
        "speaker": str(
            item.get("speaker") or ("User" if role == "user" else "Assistant")
        ).strip(),
        "timestamp": normalize_timestamp_str(item.get("timestamp")) or _utc_now_iso(),
        "content": content,
    }
    if msg_sk is not None:
        msg_obj["source_kind"] = msg_sk
    if orig_sk is not None:
        meta_d = dict(item["meta"]) if isinstance(item.get("meta"), Mapping) else {}
        meta_d["original_source_kind"] = orig_sk
        msg_obj["meta"] = meta_d
    return msg_obj, msg_sk, clean_atts


def normalize_add_messages(
    payload: Mapping[str, Any],
    *,
    session_id: str,
) -> tuple[list[dict[str, Any]], dict[int, str], dict[int, list[dict[str, Any]]]]:
    top_sk_raw = payload.get("source_kind")
    top_sk: str | None = None
    top_orig_sk: str | None = None
    if top_sk_raw is not None:
        top_sk, top_orig_sk = normalize_inbound_source_kind(
            top_sk_raw, field_label="Unsupported source_kind"
        )
    raw_msgs = _coerce_raw_messages(payload, session_id=session_id, top_sk_raw=top_sk_raw)
    normalized: list[dict[str, Any]] = []
    explicit_sk_by_idx: dict[int, str] = {}
    attachments_by_idx: dict[int, list[dict[str, Any]]] = {}
    for idx, item in enumerate(raw_msgs):
        msg_obj, msg_sk, clean_atts = _normalize_single_message(
            item, idx=idx, session_id=session_id, top_sk=top_sk, top_orig_sk=top_orig_sk
        )
        if msg_sk is not None:
            explicit_sk_by_idx[idx] = msg_sk
        if clean_atts:
            attachments_by_idx[idx] = clean_atts
        normalized.append(msg_obj)
    return normalized, explicit_sk_by_idx, attachments_by_idx


def deterministic_compile_blocks(
    spans: Sequence[Span],
    *,
    session_id: str,
    resolved_profile: CompileProfile,
    frontier_ids: Sequence[str],
    max_spans_per_sb: int,
    contradicts: Sequence[str] = (),
    occurred_at_hint: str | None = None,
    facets: Sequence[str] = (),
) -> tuple[list[CompiledSB], list[str], str]:
    """Zero-LLM atomic micro-window compiler honoring <= 16 spans/SB and source_kind rules."""
    technical = resolved_profile is CompileProfile.WORK
    cap = max_spans_per_sb
    compiled: list[CompiledSB] = []
    noop_sids: list[str] = []
    prior_ref = frontier_ids[-1] if frontier_ids else None
    chunks = [list(spans[i : i + cap]) for i in range(0, len(spans), cap)]
    prev_local_id: str | None = None
    for idx, chunk in enumerate(chunks):
        bid = f"B{idx + 1}"
        after_refs: list[str] = []
        if prev_local_id is not None:
            after_refs.append(prev_local_id)
        elif prior_ref is not None:
            after_refs.append(prior_ref)
        summary = build_deterministic_summary(chunk, technical=technical)
        cb = CompiledSB(
            id=bid,
            session_id=chunk[0].session_id if chunk else session_id,
            spans=[sp.span_id for sp in chunk],
            text=summary,
            standing=False,
            facets=list(facets),
            after=after_refs,
            updates=[],
            forgets=[],
            op="new",
            occurred_at_hint=occurred_at_hint,
            contradicts=list(contradicts) if idx == 0 else [],
        )
        compiled.append(cb)
        prev_local_id = bid

    analysis_lines = [
        f"{', '.join(cb.spans)} -> {cb.id} | atomic deterministic commit" for cb in compiled
    ]
    raw_json = json.dumps(
        [
            {
                "id": cb.id,
                "text": cb.text,
                "standing": cb.standing,
                "facets": cb.facets,
                "after": cb.after,
                "updates": cb.updates,
                "forgets": cb.forgets,
                "occurred_at_hint": cb.occurred_at_hint,
                "contradicts": cb.contradicts,
            }
            for cb in compiled
        ],
        ensure_ascii=False,
    )
    raw_resp = "ANALYSIS:\n" + "\n".join(analysis_lines) + "\n\nJSON:\n" + raw_json
    return compiled, noop_sids, raw_resp


def run_online_compiler_unlocked(
    eff_compiler_fn: Callable[[str], str],
    *,
    prep: Mapping[str, Any],
    spans: list[Span],
    engine_profile: str,
    eff_domain: str,
    max_spans_per_sb: int,
) -> tuple[list[Span], list[CompiledSB], set[str], str, int]:
    """Run external LLM compiler retries strictly outside ``service._state_lock``."""
    prompt_text = str(prep["prompt"])
    last_err: Exception | None = None
    raw_out = ""
    compiled_sbs: list[CompiledSB] = []
    llm_calls = 0
    for attempt in range(3):
        call_prompt = (
            prompt_text
            if attempt == 0
            else (
                prompt_text
                + "\n\n[VALIDATION_ERROR_RETRY — FIX STRICTLY AND OUTPUT COMPLETE ANALYSIS + JSON]\n"
                + str(last_err)
            )
        )
        llm_calls += 1
        raw_out = eff_compiler_fn(call_prompt)
        try:
            compiled_sbs, _ = parse_and_lock_window(
                raw_out,
                spans,
                prior_step_ids=prep["all_visible_prior_ids"],
                open_frontier_ids=prep["frontier_ids"],
                pending_frontier_spans=prep.get("pending_spans", ()),
                domain=eff_domain,
                compile_profile=engine_profile,
                allow_final_retry_numeric_scrub=(attempt >= 1),
                max_asst_bound_ratio=(0.95 if engine_profile == "work" else 0.85),
                max_spans_per_sb=max_spans_per_sb,
                auto_close_orphan_evidence=False,
            )
            last_err = None
            break
        except (ValueError, ContractViolation) as exc:
            last_err = exc
    if last_err is not None:
        raise last_err
    noop_sids = extract_noop_span_ids(raw_out, spans)
    explicit_skip_sids: set[str] = set()
    for m_sk in re.finditer(
        r"^\s*[-*]?\s*(M\d+\.\d+(?:\s*,\s*M\d+\.\d+)*)\s*(?:->|→|:)\s*SKIP\b",
        raw_out,
        re.MULTILINE,
    ):
        for tok_s in m_sk.group(1).split(","):
            explicit_skip_sids.add(tok_s.strip())
    max_msg_by_sess: dict[str, int] = {}
    for sp_w in spans:
        max_msg_by_sess[sp_w.session_id] = max(
            max_msg_by_sess.get(sp_w.session_id, -1), sp_w.msg_idx
        )
    trailing_unconfirmed = {
        sp_w.span_id
        for sp_w in spans
        if sp_w.role == "assistant" and sp_w.msg_idx == max_msg_by_sess.get(sp_w.session_id)
    }
    compiled_sbs = close_orphan_assistant_evidence(
        list(prep.get("pending_spans", ())) + list(spans),
        compiled_sbs,
        set(noop_sids) | explicit_skip_sids | trailing_unconfirmed,
        domain=eff_domain,
        max_spans_per_sb=max_spans_per_sb,
    )
    return spans, compiled_sbs, noop_sids, raw_out, llm_calls
