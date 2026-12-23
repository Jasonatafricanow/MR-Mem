"""Thin production HTTP/MCP service adapter over TrueSpan v4.1.1 (SQLite WAL + DynamicSessionRuntime)."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
from collections.abc import Callable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import replace as dc_replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from mr_mem.contracts.compile_profile import (
    CompileProfile,
    parse_compile_profile,
    resolve_scope_compile_profile,
    scrub_forbidden_numbers_lossless,
)
from mr_mem_aml.truespan._utils import utc_now_iso as _utc_now_iso
from mr_mem_aml.truespan.body_proposal import (
    ADMISSION_PATH_FALLBACK,
    ADMISSION_PATH_FAST,
    ADMISSION_PATH_REPAIRED,
    admit_or_fallback,
    build_body_piggyback_instruction,
    build_inline_proposal_telemetry,
    parse_body_proposal,
    split_body_piggyback_instruction,
)
from mr_mem_aml.truespan.contract import (
    FORGET_DIRECTIVE_GUARD_RE,
    CompiledSB,
    ContractViolation,
    close_orphan_assistant_evidence,
    extract_noop_span_ids,
    lint_sb_text,
    parse_and_lock_window,
)
from mr_mem_aml.truespan.decision_filter import (
    GeminiDecisionFilter,
)
from mr_mem_aml.truespan.engine import (
    SpanAssetRef,
    StoredSB,
    TrueSpanStore,
    normalize_span_asset,
)
from mr_mem_aml.truespan.inspiration_trigger import (
    SQLiteInspirationStore,
    _is_sb_live_canonical,
    discover_sleep_inspirations,
    revalidate_pending_inspirations,
    select_preturn_inspiration_piggyback,
    settle_inspiration_feedback,
)
from mr_mem_aml.truespan.options import (  # noqa: F401
    _UNSET,
    _UNSET_DECISION_FILTER,
    VALID_ADD_FALLBACK_MODES,
    TrueSpanRuntimeOptions,
    _resolve_add_fallback_mode,
)
from mr_mem_aml.truespan.project_tree import (
    ProjectTreeConfig,
    ProjectTreeForest,
    build_emergent_project_trees,
)
from mr_mem_aml.truespan.providers import (  # noqa: F401
    _build_single_sleep_llm,
    _is_local_http_url,
    _make_bge_onnx_encoder,
    _make_cloud_embedding_encoder,
    _make_fastembed_encoder,
    _make_online_compiler,
    _make_sleep_llm,
    _parse_gemini_model_and_thinking,
    _resolve_encoder,
    _split_prompt_for_egress,
)
from mr_mem_aml.truespan.purge import purge_truespan_store
from mr_mem_aml.truespan.read_queries import (  # noqa: F401
    DEFAULT_MACRO_OVERVIEW_MAX_CHARS,
    DEFAULT_STANDING_MAX_CHARS,
    DEFAULT_TIME_WINDOW_MAX_SPANS,
    READOUT_PRESETS,
    VALID_OVERVIEW_MODES,
    _format_bitemporal_text,
    _parse_iso_epoch,
    _tombstone_content_keys,
    build_macro_overview_locked,
    collect_forget_tombstones_locked,
    collect_standing_blocks_locked,
    execute_service_search,
    execute_service_session_search,
)
from mr_mem_aml.truespan.security import (
    AuditLedger,
    ForbiddenRequest,
    InvalidRequest,
    PrivacyPolicy,
    block_matches_tenant_and_scope,
    extract_explicit_user_id,
    parse_env_bool,
    redact_pii_text,
    redact_secrets,
    sanitize_log_text,
    scrub_ingest_payload,
    should_enforce_shared_user_filter,
    span_matches_tenant_and_scope,
)
from mr_mem_aml.truespan.segmenter import VALID_SOURCE_KINDS, Span, presegment_messages
from mr_mem_aml.truespan.storage_sqlite import SCHEMA_VERSION, SQLiteTrueSpanRepository
from mr_mem_aml.truespan.tenant_pool import extract_tenant_id
from mr_mem_aml.truespan.tree_slots import StretchLinkOverlay, StretchOverlay
from mr_mem_aml.truespan.tree_store import (
    ORPHAN_REBUILD_THRESHOLD,
    SQLiteProjectTreeStore,
    induce_tree_sops_offline,
)

log = logging.getLogger(__name__)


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


_GOV_ACTIONS = frozenset(
    {"updates", "update", "revise", "forgets", "forget", "retract", "contradicts", "contradict", "extend"}
)
_GOV_LIST_FIELDS = (("contradicts", True), ("updates", True), ("forgets", True), ("facets", False))


def _extract_inline_governance_ops(inline_proposal: Any) -> list[dict[str, Any]]:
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


def _renumber_spans(spans: Sequence[Span], *, start_msg_idx: int) -> list[Span]:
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




_FORGET_DIRECTIVE_GUARD_RE = FORGET_DIRECTIVE_GUARD_RE


def _normalize_timestamp_str(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        sec = float(val) / 1000.0 if abs(float(val)) > 1e11 else float(val)
        return datetime.fromtimestamp(sec, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    return str(val).strip()


def _build_deterministic_summary(spans: Sequence[Span], *, technical: bool) -> str:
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


def _snapshot_truespan_store(store: TrueSpanStore) -> TrueSpanStore:
    """Create an isolated read-only snapshot of a ``TrueSpanStore`` under ``_state_lock``."""
    snap = TrueSpanStore()
    snap.spans = list(store.spans)
    snap.span_by_id = dict(store.span_by_id)
    snap.sealed_span_ids = set(store.sealed_span_ids)
    snap.noop_span_ids = set(store.noop_span_ids)
    snap.span_assets = {
        sid: [dc_replace(a) for a in assets] for sid, assets in store.span_assets.items()
    }
    blocks_copy: list[StoredSB] = []
    for b in store.blocks:
        bc = StoredSB(
            global_id=b.global_id,
            session_id=b.session_id,
            spans=list(b.spans),
            text=b.text,
            timestamp=b.timestamp,
            standing=bool(b.standing),
            facets=list(b.facets),
            lifecycle=b.lifecycle,
            after=list(b.after),
            updates=list(b.updates),
            forgets=list(b.forgets),
            updated_by=list(b.updated_by),
            continued_by=list(b.continued_by),
            occurred_at_hint=b.occurred_at_hint,
            compile_profile=b.compile_profile,
            contradicts=list(b.contradicts),
            contradicted_by=list(b.contradicted_by),
        )
        blocks_copy.append(bc)
        snap.block_by_id[bc.global_id] = bc
    snap.blocks = blocks_copy
    return snap


_INBOUND_SOURCE_KIND_ALIASES: dict[str, str] = {
    "engineering_note": "user_authored",
    "agent_note": "user_authored",
}


def _normalize_inbound_source_kind(raw_sk: object, *, field_label: str) -> tuple[str, str | None]:
    sk = str(raw_sk).strip()
    if sk in VALID_SOURCE_KINDS:
        return sk, None
    mapped = _INBOUND_SOURCE_KIND_ALIASES.get(sk.lower())
    if mapped is not None:
        return mapped, sk
    raise ValueError(f"{field_label} invalid: {sk!r}; valid: {sorted(VALID_SOURCE_KINDS)}")


class TrueSpanV41Service:
    """Thread-safe production service facade over `SQLiteTrueSpanRepository` + `DynamicSessionRuntime`.

    Uses three orthogonal locks to keep outbound LLM I/O completely outside the state lock:
    - ``_state_lock`` (``RLock``): protects in-memory ``store / readout / telemetry`` snapshots
      and short local SQLite WAL commits; never held during external network or LLM calls.
    - ``_compile_lock`` (``Lock``): serializes online ``add()`` compilation windows for
      ``OPEN_FRONTIER`` order consistency without blocking concurrent ``search()`` or ``sleep()``.
    - ``_sleep_lock`` (``Lock``): serializes background ``sleep()`` consolidation and inspiration
      discovery without blocking concurrent ``search()`` or ``add()`` commits.
    """

    def __init__(
        self,
        *,
        sqlite_path: str | Path,
        compile_profile: str | CompileProfile | None = None,
        scope_compile_profiles: Mapping[str, str] | None = None,
        encode_fn: Callable[[list[str]], np.ndarray] | None = None,
        encoder_id: str | None = None,
        vector_dim: int = 512,
        compile_fn: Callable[[str], str] | None = None,
        compiler_model: str | None = None,
        add_fallback_mode: str | None = None,
        sleep_llm_fn: Callable[[str], str] | None = _UNSET,
        sleep_llm_model: str | None = None,
        offline_structural_sleep: bool | None = None,
        span_dedup_enabled: bool | None = None,
        canonical_facets: Sequence[str] = (),
        max_open_frontier_spans: int = 12,
        max_spans_per_sb: int = 16,
        privacy: PrivacyPolicy | Mapping[str, Any] | None = None,
        audit_ledger: AuditLedger | None = None,
        tenant_isolation: str = "shared",
        decision_filter: GeminiDecisionFilter | None = _UNSET_DECISION_FILTER,
    ) -> None:
        self._state_lock = threading.RLock()
        self._compile_lock = threading.Lock()
        self._sleep_lock = threading.Lock()
        self._encode_count_lock = threading.Lock()
        self.sqlite_path = Path(sqlite_path).expanduser().resolve()
        self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        self.tenant_isolation = tenant_isolation
        self.audit: AuditLedger | None = audit_ledger
        self._dirty = False
        if isinstance(privacy, PrivacyPolicy):
            self.privacy = privacy
        elif isinstance(privacy, Mapping):
            self.privacy = PrivacyPolicy.from_env(env={}, privacy=privacy)
        else:
            self.privacy = PrivacyPolicy()
        self.default_compile_profile: str = parse_compile_profile(
            compile_profile, default=CompileProfile.LEGACY
        ).value
        self.scope_compile_profiles: dict[str, str] = {
            str(k): parse_compile_profile(v).value
            for k, v in (scope_compile_profiles or {}).items()
        }
        if encode_fn is None:
            raw_encode_fn, resolved_enc_id, resolved_dim = _resolve_encoder()
        else:
            raw_encode_fn = encode_fn
            resolved_enc_id = encoder_id or "custom-encoder"
            resolved_dim = int(vector_dim)
        self.encoder_id: str = encoder_id or resolved_enc_id
        self.vector_dim: int = int(resolved_dim)
        self._encode_calls: int = 0

        def _counted_encode(texts: list[str]) -> np.ndarray:
            if texts:
                with self._encode_count_lock:
                    self._encode_calls += 1
            return raw_encode_fn(texts)

        self.encode_fn = _counted_encode
        explicit_compile_fn = compile_fn is not None
        if compile_fn is None:
            env_compile_fn, env_compiler_model = _make_online_compiler()
            self.compile_fn = env_compile_fn
            self.compiler_model = compiler_model or env_compiler_model
        else:
            self.compile_fn = compile_fn
            self.compiler_model = compiler_model or "custom-compiler"
        self.add_fallback_mode: str = _resolve_add_fallback_mode(
            add_fallback_mode,
            explicit_compile_fn=explicit_compile_fn,
        )
        if sleep_llm_fn is _UNSET:
            env_sleep_fn, env_sleep_model = _make_sleep_llm()
            if env_sleep_fn is not None:
                self.sleep_llm_fn: Callable[[str], str] | None = env_sleep_fn
                self.sleep_llm_model: str | None = sleep_llm_model or env_sleep_model
            elif explicit_compile_fn:
                self.sleep_llm_fn = self.compile_fn
                self.sleep_llm_model = sleep_llm_model or self.compiler_model
            else:
                self.sleep_llm_fn = None
                self.sleep_llm_model = sleep_llm_model
        else:
            self.sleep_llm_fn = sleep_llm_fn
            self.sleep_llm_model = (
                (sleep_llm_model or "custom-sleep-llm") if sleep_llm_fn is not None else None
            )
        self.offline_structural_sleep: bool = (
            bool(offline_structural_sleep)
            if offline_structural_sleep is not None
            else parse_env_bool(os.environ.get("MR_MEM_TRUESPAN_OFFLINE_STRUCTURAL_SLEEP"), default=False, name="MR_MEM_TRUESPAN_OFFLINE_STRUCTURAL_SLEEP")
        )
        self.span_dedup_enabled: bool = (
            bool(span_dedup_enabled)
            if span_dedup_enabled is not None
            else parse_env_bool(os.environ.get("MR_MEM_TRUESPAN_SPAN_DEDUP"), default=True, name="MR_MEM_TRUESPAN_SPAN_DEDUP")
        )
        if decision_filter is _UNSET_DECISION_FILTER:
            self.decision_filter: GeminiDecisionFilter | None = GeminiDecisionFilter.from_env(
                privacy=self.privacy
            )
        else:
            self.decision_filter = decision_filter
        self.max_open_frontier_spans = int(max_open_frontier_spans)
        self.max_spans_per_sb = int(max_spans_per_sb)

        self.repo = SQLiteTrueSpanRepository(self.sqlite_path, encoder_id=self.encoder_id)
        self.runtime = self.repo.restore_runtime(
            self.encode_fn,
            expected_dim=self.vector_dim if encode_fn is None else None,
        )
        self.startup_encode_calls: int = self._encode_calls
        self.runtime.max_open_frontier_spans = self.max_open_frontier_spans
        self.runtime.max_spans_per_sb = self.max_spans_per_sb
        if canonical_facets:
            self.runtime.register_canonical_facets(canonical_facets)
        if not self.runtime.store.spans and not self.runtime.store.blocks:
            self.runtime.compile_profile = (
                "work" if self.default_compile_profile == "work" else "companion"
            )
            self.runtime.domain = "rd" if self.default_compile_profile == "work" else "chat"
        elif not self.runtime.compile_profile:
            self.runtime.compile_profile = (
                "work" if self.default_compile_profile == "work" else "companion"
            )
        self._proposal_telemetry: dict[str, Any] = {
            "total_adds": 0,
            "idempotent_hits": 0,
            "span_dedup_hits": 0,
            "span_dedup_partial_hits": 0,
            "deduped_spans_total": 0,
            "body_inline_zero_llm": 0,
            "body_inline_repaired_zero_llm": 0,
            "compiler_fallback": 0,
            "override": 0,
            "compiler_llm_calls": 0,
            "fallback_reasons": {},
        }
        self._inspiration_store: SQLiteInspirationStore | None = None
        self._project_tree_store: SQLiteProjectTreeStore | None = None
        self._store_gen: int = 0
        self._tree_forest_cache: dict[tuple[str, str, bool], tuple[int, ProjectTreeForest]] = {}
        self._tree_orphan_writes: int = 0
        self._tree_full_rebuild_needed: bool = False
        self._deferred_compile_queue: Any | None = None
        self._in_flight_max_msg_idx: int = 0
        self._closed: bool = False
        self._span_dedup_index: dict[tuple[str, str, str], str] = {}
        self._span_dedup_index_sig: tuple[int, str, str] | None = None

    def _invalidate_span_dedup_index_locked(self) -> None:
        self._span_dedup_index.clear()
        self._span_dedup_index_sig = None

    def _get_span_dedup_index_locked(self) -> dict[tuple[str, str, str], str]:
        spans = self.runtime.store.spans
        sig = (
            len(spans),
            spans[0].span_id if spans else "",
            spans[-1].span_id if spans else "",
        )
        if self._span_dedup_index_sig != sig:
            idx: dict[tuple[str, str, str], str] = {}
            for sp in spans:
                key = span_dedup_key(sp.session_id, sp.role, sp.full_text)
                if key not in idx:
                    idx[key] = sp.span_id
            self._span_dedup_index = idx
            self._span_dedup_index_sig = sig
        return self._span_dedup_index

    def _register_spans_in_dedup_index_locked(self, committed_spans: Sequence[Span]) -> None:
        if self._span_dedup_index_sig is None:
            return
        for sp in committed_spans:
            key = span_dedup_key(sp.session_id, sp.role, sp.full_text)
            if key not in self._span_dedup_index:
                self._span_dedup_index[key] = sp.span_id
        spans = self.runtime.store.spans
        self._span_dedup_index_sig = (
            len(spans),
            spans[0].span_id if spans else "",
            spans[-1].span_id if spans else "",
        )

    def get_inspiration_store(self) -> SQLiteInspirationStore:
        """Lazily initialize derived SQLite inspiration pool & negative ledger on the same WAL DB."""
        with self._state_lock:
            if self._inspiration_store is None:
                self._inspiration_store = SQLiteInspirationStore(self.sqlite_path)
            return self._inspiration_store

    def get_project_tree_store(self) -> SQLiteProjectTreeStore:
        """Lazily initialize rebuildable ProjectTree v2 SQLite overlay (`secure_delete=True`)."""
        with self._state_lock:
            if self._project_tree_store is None:
                self._project_tree_store = SQLiteProjectTreeStore(self.sqlite_path)
            return self._project_tree_store

    def _read_scope_index_locked(self) -> dict[str, dict[str, str]]:
        conn = self.repo._connect()
        try:
            return self.repo.read_scope_index(conn)
        finally:
            conn.close()

    def _default_tree_profile_mode(self, scope: str | None = None) -> str:
        sc = (scope or "").strip().lower()
        is_work = sc.startswith("work:") or self.runtime.compile_profile == "work" or self.default_compile_profile == "work"
        return "work" if is_work else "companion"

    def _collect_open_frontier_ids_locked(self) -> set[str]:
        out: set[str] = set()
        sessions = {
            b.session_id
            for b in self.runtime.store.blocks
            if b.lifecycle == "active" and b.session_id
        }
        for sess_id in sessions:
            _, open_ids, _, _ = self.runtime._partition_frontier_blocks(sess_id)
            out.update(open_ids)
        return out

    def _resolve_tenant_scope_filter_locked(
        self,
        *,
        explicit_user_id: str | None,
        scope: str | None,
    ) -> tuple[dict[str, dict[str, str]] | None, bool, set[str] | None]:
        """Return ``(scope_index, enforce_user, allowed_sb_ids)`` under ``_state_lock``.

        ``allowed_sb_ids`` is ``None`` when no tenant/scope filter is active; otherwise it is the
        exact set of active non-forget block IDs owned by ``(explicit_user_id, scope)``.
        """
        need_idx = scope is not None or (
            self.tenant_isolation == "shared" and explicit_user_id is not None
        )
        if not need_idx:
            return None, False, None
        s_idx = self._read_scope_index_locked()
        enforce_user = should_enforce_shared_user_filter(
            self.tenant_isolation, explicit_user_id, s_idx
        )
        if not enforce_user and scope is None:
            return s_idx, False, None
        allowed_sbs = {
            b.global_id
            for b in self.runtime.store.blocks
            if b.lifecycle == "active"
            and not b.forgets
            and block_matches_tenant_and_scope(
                b,
                s_idx,
                user_id=explicit_user_id,
                scope=scope,
                enforce_user=enforce_user,
            )
        }
        return s_idx, enforce_user, allowed_sbs

    @staticmethod
    def _filter_store_by_scope(
        store: TrueSpanStore,
        scope_index: Mapping[str, Mapping[str, Any]],
        scope: str | None,
        *,
        user_id: str | None = None,
        enforce_user: bool = False,
    ) -> TrueSpanStore:
        """Return a shallow read-only `TrueSpanStore` view restricted to `(user_id, scope)`."""
        view = TrueSpanStore()
        vis_spans = [
            sp
            for sp in store.spans
            if span_matches_tenant_and_scope(
                sp.span_id,
                scope_index,
                user_id=user_id,
                scope=scope,
                enforce_user=enforce_user,
            )
        ]
        view.spans = vis_spans
        view.span_by_id = {sp.span_id: sp for sp in vis_spans}
        vis_blocks = [
            b
            for b in store.blocks
            if block_matches_tenant_and_scope(
                b,
                scope_index,
                user_id=user_id,
                scope=scope,
                enforce_user=enforce_user,
            )
        ]
        view.blocks = vis_blocks
        view.block_by_id = {b.global_id: b for b in vis_blocks}
        view.sealed_span_ids = {sid for sid in store.sealed_span_ids if sid in view.span_by_id}
        view.noop_span_ids = {sid for sid in store.noop_span_ids if sid in view.span_by_id}
        return view

    def bump_tree_gen(
        self,
        *,
        new_sb_ids: Sequence[str] = (),
        scope_index: Mapping[str, Mapping[str, Any]] | None = None,
        force_full_invalidate: bool = False,
    ) -> None:
        """Advance `_store_gen` across ALL write paths and apply O(k) dirty-path routing."""
        with self._state_lock:
            self._store_gen += 1
            if force_full_invalidate:
                self._tree_forest_cache.clear()
                self._tree_orphan_writes = 0
                self._tree_full_rebuild_needed = True
                return
            # Scoped/user-filtered sub-caches always drop on mutation so filtered views stay fail-closed
            for k in [
                ck
                for ck in self._tree_forest_cache
                if ck[1] != "*" or (len(ck) >= 4 and ck[2] != "*")
            ]:
                self._tree_forest_cache.pop(k, None)
            if not new_sb_ids:
                return
            if self._project_tree_store is None and not self._tree_forest_cache:
                self._tree_full_rebuild_needed = True
                return
            new_blocks = [
                self.runtime.store.block_by_id[g]
                for g in new_sb_ids
                if g in self.runtime.store.block_by_id
            ]
            if not new_blocks:
                return
            s_idx = scope_index if scope_index is not None else self._read_scope_index_locked()
            dirtied, orphans = self.get_project_tree_store().route_and_mark_dirty(
                new_blocks,
                scope_index=s_idx,
                bound_gen=self._store_gen,
            )
            self._tree_orphan_writes += orphans
            if self._tree_orphan_writes >= ORPHAN_REBUILD_THRESHOLD or (
                not dirtied and orphans > 0
            ):
                self._tree_forest_cache.clear()
                self._tree_full_rebuild_needed = True

    def get_or_build_project_forest(
        self,
        *,
        profile_mode: str = "companion",
        scope: str | None = None,
        user_id: str | None = None,
        as_of: str | None = None,
        stretches: Sequence[StretchOverlay] | None = None,
        stretch_links: Sequence[StretchLinkOverlay] | None = None,
        precomputed_sb_vecs: Mapping[str, np.ndarray] | np.ndarray | None = None,
        open_frontier_ids: AbstractSet[str] | None = None,
        persist: bool = True,
    ) -> ProjectTreeForest:
        """O(1) generation-cached / O(k) dirty-path refreshed ProjectTreeForest accessor."""
        mode = "work" if str(profile_mode or "").strip().lower() == "work" else "companion"
        cfg = ProjectTreeConfig.for_work_profile() if mode == "work" else ProjectTreeConfig()
        clean_scope = scope.strip() if isinstance(scope, str) and scope.strip() else None
        clean_user = user_id.strip() if isinstance(user_id, str) and user_id.strip() else None
        clean_as_of = as_of.strip() if isinstance(as_of, str) and as_of.strip() else None

        with self._state_lock:
            store = self.runtime.store
            need_idx = (
                clean_scope is not None
                or mode == "work"
                or (self.tenant_isolation == "shared" and clean_user is not None)
            )
            s_idx = self._read_scope_index_locked() if need_idx else None
            enforce_user = should_enforce_shared_user_filter(
                self.tenant_isolation, clean_user, s_idx
            )
            is_filtered = enforce_user or clean_scope is not None
            eff_open = (
                open_frontier_ids
                if open_frontier_ids is not None
                else self._collect_open_frontier_ids_locked()
            )
            eff_store = (
                self._filter_store_by_scope(
                    store,
                    s_idx or {},
                    clean_scope,
                    user_id=clean_user,
                    enforce_user=enforce_user,
                )
                if is_filtered
                else store
            )
            if is_filtered and eff_open:
                eff_open = {gid for gid in eff_open if gid in eff_store.block_by_id}

            # Historical time-travel ALWAYS bypasses mutable caches & SQLite persistence
            if clean_as_of is not None:
                return build_emergent_project_trees(
                    eff_store,
                    self.encode_fn,
                    config=cfg,
                    precomputed_sb_vecs=precomputed_sb_vecs,
                    stretches=stretches,
                    stretch_links=stretch_links,
                    as_of=clean_as_of,
                    scope_index=s_idx,
                    open_frontier_ids=eff_open,
                )

            cache_key = (
                mode,
                clean_scope or "*",
                clean_user if enforce_user else "*",
                bool(stretches or stretch_links),
            )
            if not is_filtered and self.sqlite_path.exists() and self.get_project_tree_store().is_rebuild_in_progress():
                self._tree_full_rebuild_needed = True
            cached = self._tree_forest_cache.get(cache_key)
            if cached is not None and not self._tree_full_rebuild_needed:
                cached_gen, cached_forest = cached
                if cached_gen == self._store_gen:
                    return cached_forest
                if not is_filtered and self._tree_orphan_writes < ORPHAN_REBUILD_THRESHOLD:
                    patched = self.get_project_tree_store().refresh_dirty_nodes_in_forest(
                        cached_forest,
                        store=eff_store,
                        stretches=stretches,
                        open_frontier_ids=eff_open,
                        built_gen=self._store_gen,
                    )
                    self._tree_forest_cache[cache_key] = (self._store_gen, patched)
                    return patched

            if precomputed_sb_vecs is None and eff_store.blocks:
                ro = self.runtime.readout()
                precomputed_sb_vecs = {
                    b.global_id: ro.v_sbs[bi]
                    for bi, b in enumerate(store.blocks)
                    if bi < len(ro.v_sbs) and b.global_id in eff_store.block_by_id
                }

            forest = build_emergent_project_trees(
                eff_store,
                self.encode_fn,
                config=cfg,
                precomputed_sb_vecs=precomputed_sb_vecs,
                stretches=stretches,
                stretch_links=stretch_links,
                as_of=None,
                scope_index=s_idx,
                open_frontier_ids=eff_open,
            )
            if persist and not is_filtered and self.sqlite_path.exists():
                self.get_project_tree_store().persist_forest(forest, built_gen=self._store_gen)
                self._tree_orphan_writes = 0
                self._tree_full_rebuild_needed = False
            self._tree_forest_cache[cache_key] = (self._store_gen, forest)
            return forest

    @staticmethod
    def _extract_inspiration_settlement_ids(
        inline_proposal: Any,
        payload: Mapping[str, Any],
    ) -> tuple[list[str], list[str]]:
        consumed: list[str] = []
        dismissed: list[str] = []

        def _extend_clean(dst: list[str], raw: Any) -> None:
            if isinstance(raw, str) and raw.strip():
                val = raw.strip()
                if val not in dst:
                    dst.append(val)
            elif isinstance(raw, (list, tuple)):
                for elem in raw:
                    if isinstance(elem, str) and elem.strip():
                        val = elem.strip()
                        if val not in dst:
                            dst.append(val)

        if inline_proposal is not None:
            try:
                parsed = parse_body_proposal(inline_proposal)
                _extend_clean(consumed, parsed.consumed_inspiration_ids)
                _extend_clean(dismissed, parsed.dismissed_inspiration_ids)
            except ValueError:
                if isinstance(inline_proposal, Mapping):
                    _extend_clean(consumed, inline_proposal.get("consumed_inspiration_ids"))
                    _extend_clean(dismissed, inline_proposal.get("dismissed_inspiration_ids"))

        _extend_clean(consumed, payload.get("consumed_inspiration_ids"))
        _extend_clean(dismissed, payload.get("dismissed_inspiration_ids"))
        return consumed, dismissed

    def _settle_inline_inspirations(
        self,
        inline_proposal: Any,
        payload: Mapping[str, Any],
        *,
        allowed_sb_ids: AbstractSet[str] | None = None,
    ) -> dict[str, Any] | None:
        consumed_ids, dismissed_ids = self._extract_inspiration_settlement_ids(
            inline_proposal, payload
        )
        if not consumed_ids and not dismissed_ids:
            return None
        insp_store = self.get_inspiration_store()
        dismissed_set = set(dismissed_ids)
        settled_dismissed = [
            settle_inspiration_feedback(
                insp_store,
                mid,
                "DISMISSED",
                reason="turn_proposal_dismissed",
                store=self.runtime.store,
                allowed_sb_ids=allowed_sb_ids,
            )
            for mid in dismissed_ids
        ]
        settled_consumed = [
            settle_inspiration_feedback(
                insp_store,
                mid,
                "CONSUMED",
                reason="turn_proposal_consumed",
                allowed_sb_ids=allowed_sb_ids,
            )
            for mid in consumed_ids
            if mid not in dismissed_set
        ]
        return {"consumed": settled_consumed, "dismissed": settled_dismissed}

    @classmethod
    def from_env(
        cls,
        env: Mapping[str, str] | None = None,
        *,
        data_dir: str | Path | None = None,
        compile_profile: str | None = None,
        scope_compile_profiles: Mapping[str, str] | None = None,
        encode_fn: Callable[[list[str]], np.ndarray] | None = None,
        compile_fn: Callable[[str], str] | None = None,
        add_fallback_mode: str | None = None,
        sleep_llm_fn: Callable[[str], str] | None = _UNSET,
        sleep_llm_model: str | None = None,
        offline_structural_sleep: bool | None = None,
        span_dedup_enabled: bool | None = None,
        privacy: PrivacyPolicy | Mapping[str, Any] | None = None,
        audit_ledger: AuditLedger | None = None,
        decision_filter: GeminiDecisionFilter | None = _UNSET_DECISION_FILTER,
    ) -> TrueSpanV41Service:
        opts = TrueSpanRuntimeOptions.from_env(
            env,
            data_dir=data_dir, compile_profile=compile_profile, scope_compile_profiles=scope_compile_profiles,
            encode_fn=encode_fn, compile_fn=compile_fn, add_fallback_mode=add_fallback_mode,
            sleep_llm_fn=sleep_llm_fn, sleep_llm_model=sleep_llm_model,
            offline_structural_sleep=offline_structural_sleep, span_dedup_enabled=span_dedup_enabled,
            privacy=privacy, decision_filter=decision_filter,
        )
        db_path = opts.sqlite_path or (opts.data_dir / "truespan_v41.sqlite")
        return cls(
            sqlite_path=db_path,
            audit_ledger=audit_ledger,
            **opts.common_kwargs(),
        )

    def _resolve_profile(
        self,
        *,
        user_id: str,
        request_override: str | None,
        scope: str | None = None,
    ) -> CompileProfile:
        if scope and not request_override and self.scope_compile_profiles:
            scope_pol = resolve_scope_compile_profile(
                user_id=scope,
                request_override=None,
                scope_compile_profiles=self.scope_compile_profiles,
                store_default=self.default_compile_profile,
            )
            if scope_pol.profile.value != self.default_compile_profile:
                return scope_pol.profile
        policy = resolve_scope_compile_profile(
            user_id=user_id,
            request_override=request_override,
            scope_compile_profiles=self.scope_compile_profiles or None,
            store_default=self.default_compile_profile,
        )
        return policy.profile

    def _normalize_add_messages(
        self, payload: Mapping[str, Any], *, session_id: str
    ) -> tuple[list[dict[str, Any]], dict[int, str], dict[int, list[dict[str, Any]]]]:
        top_sk_raw = payload.get("source_kind")
        top_sk: str | None = None
        top_orig_sk: str | None = None
        if top_sk_raw is not None:
            top_sk, top_orig_sk = _normalize_inbound_source_kind(
                top_sk_raw, field_label="Unsupported source_kind"
            )

        raw_msgs = payload.get("messages")
        if raw_msgs is None:
            content = payload.get("content")
            if not isinstance(content, str) or not content.strip():
                raise ValueError("either 'messages' or nonempty 'content' is required")
            role = str(payload.get("role") or "user").strip()
            if role not in ("user", "assistant", "system", "tool"):
                raise ValueError(f"unsupported role {role!r}")
            single: dict[str, Any] = {
                "role": role,
                "content": content,
                "session_id": session_id,
                "timestamp": _normalize_timestamp_str(payload.get("timestamp")) or _utc_now_iso(),
            }
            if payload.get("speaker"):
                single["speaker"] = str(payload["speaker"]).strip()
            if top_sk_raw is not None:
                single["source_kind"] = top_sk_raw
            if isinstance(payload.get("meta"), Mapping):
                single["meta"] = dict(payload["meta"])
            if payload.get("attachments") is not None:
                single["attachments"] = payload["attachments"]
            raw_msgs = [single]

        if not isinstance(raw_msgs, list) or not raw_msgs:
            raise ValueError("messages must be a nonempty list")

        normalized: list[dict[str, Any]] = []
        explicit_sk_by_idx: dict[int, str] = {}
        attachments_by_idx: dict[int, list[dict[str, Any]]] = {}
        for idx, item in enumerate(raw_msgs):
            if not isinstance(item, dict):
                raise ValueError(f"messages[{idx}] must be an object")
            content = item.get("content")
            if not isinstance(content, str) or not content.strip():
                raise ValueError(f"messages[{idx}].content must be a nonempty string")
            role = str(item.get("role") or "user").strip()
            if role not in ("user", "assistant", "system", "tool"):
                raise ValueError(f"messages[{idx}].role unsupported: {role!r}")
            has_item_sk = item.get("source_kind") is not None
            msg_sk: str | None = None
            orig_sk: str | None = None
            if has_item_sk:
                msg_sk, orig_sk = _normalize_inbound_source_kind(
                    item["source_kind"], field_label=f"messages[{idx}].source_kind"
                )
            elif top_sk is not None:
                msg_sk, orig_sk = top_sk, top_orig_sk
            if msg_sk is not None:
                explicit_sk_by_idx[idx] = msg_sk
            raw_atts = item.get("attachments")
            if raw_atts is not None:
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
                if clean_atts:
                    attachments_by_idx[idx] = clean_atts
            msg_obj: dict[str, Any] = {
                "session_id": str(item.get("session_id") or session_id).strip() or session_id,
                "role": role,
                "speaker": str(
                    item.get("speaker") or ("User" if role == "user" else "Assistant")
                ).strip(),
                "timestamp": _normalize_timestamp_str(item.get("timestamp")) or _utc_now_iso(),
                "content": content,
            }
            if msg_sk is not None:
                msg_obj["source_kind"] = msg_sk
            if orig_sk is not None:
                meta_d = dict(item["meta"]) if isinstance(item.get("meta"), Mapping) else {}
                meta_d["original_source_kind"] = orig_sk
                msg_obj["meta"] = meta_d
            normalized.append(msg_obj)
        return normalized, explicit_sk_by_idx, attachments_by_idx

    def _deterministic_compile_blocks(
        self,
        spans: Sequence[Span],
        *,
        session_id: str,
        resolved_profile: CompileProfile,
        frontier_ids: Sequence[str],
        contradicts: Sequence[str] = (),
        occurred_at_hint: str | None = None,
        facets: Sequence[str] = (),
    ) -> tuple[list[CompiledSB], list[str], str]:
        """Zero-LLM atomic micro-window compiler honoring <= 16 spans/SB and source_kind rules."""
        technical = resolved_profile is CompileProfile.WORK
        cap = self.max_spans_per_sb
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
            summary = _build_deterministic_summary(chunk, technical=technical)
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

    def _run_online_compiler_unlocked(
        self,
        *,
        prep: Mapping[str, Any],
        spans: list[Span],
        engine_profile: str,
        eff_domain: str,
        compiler_fn: Callable[[str], str] | None = None,
    ) -> tuple[list[Span], list[CompiledSB], set[str], str, int]:
        """Run external LLM compiler retries strictly outside ``self._state_lock``."""
        eff_compiler_fn = compiler_fn if compiler_fn is not None else self.compile_fn
        assert eff_compiler_fn is not None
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
                    max_spans_per_sb=self.max_spans_per_sb,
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
            max_spans_per_sb=self.max_spans_per_sb,
        )
        return spans, compiled_sbs, noop_sids, raw_out, llm_calls

    def _run_online_compiler(
        self,
        *,
        messages: list[dict[str, Any]],
        start_idx: int,
        explicit_sk: dict[int, str],
        doc_mode: str | None,
        engine_profile: str,
        eff_domain: str,
    ) -> tuple[list[Span], list[CompiledSB], set[str], str, int]:
        with self._state_lock:
            self.runtime.compile_profile = engine_profile
            self.runtime.domain = eff_domain
            prep = self.runtime.prepare_micro_window(messages, doc_mode=doc_mode)
            spans = list(prep["spans"])
            if explicit_sk:
                spans = [
                    dc_replace(sp, source_kind=explicit_sk[sp.msg_idx - start_idx])
                    if (sp.msg_idx - start_idx) in explicit_sk
                    else sp
                    for sp in spans
                ]
        return self._run_online_compiler_unlocked(
            prep=prep,
            spans=spans,
            engine_profile=engine_profile,
            eff_domain=eff_domain,
        )

    def _record_fallback_reason(self, reason: str | None) -> None:
        if not reason:
            return
        reasons: dict[str, int] = self._proposal_telemetry["fallback_reasons"]
        reasons[reason] = int(reasons.get(reason, 0)) + 1

    def proposal_telemetry(self) -> dict[str, Any]:
        """Thread-safe snapshot of inline-proposal admission and compiler-fallback telemetry."""
        with self._state_lock:
            snap = dict(self._proposal_telemetry)
            snap["fallback_reasons"] = dict(self._proposal_telemetry["fallback_reasons"])
            non_idem = max(
                0,
                int(snap["body_inline_zero_llm"])
                + int(snap["body_inline_repaired_zero_llm"])
                + int(snap["compiler_fallback"]),
            )
            zero_llm_hits = int(snap["body_inline_zero_llm"]) + int(
                snap["body_inline_repaired_zero_llm"]
            )
            snap["zero_llm_fast_path_rate"] = (
                round(zero_llm_hits / non_idem, 4) if non_idem > 0 else 0.0
            )
            return snap

    def inline_proposal_telemetry(self) -> dict[str, Any]:
        """Thread-safe structured ``telemetry.inline_proposal`` summary for ``GET /health``."""
        return build_inline_proposal_telemetry(self.proposal_telemetry())

    def _build_turn_proposal_context_locked(
        self,
        *,
        user_id: str,
        session_id: str,
        query: str,
        resolved: CompileProfile,
        max_frontier: int = 3,
        max_candidates: int = 5,
        include_inspiration_piggyback: bool = False,
        as_of: str | None = None,
        query_sb_z_scores: np.ndarray | None = None,
        matched_sb_ids: Sequence[str] = (),
        scope: str | None = None,
        explicit_user_id: str | None = None,
    ) -> dict[str, Any]:
        engine_profile = "work" if resolved is CompileProfile.WORK else "companion"
        eff_uid = explicit_user_id if explicit_user_id is not None else (
            user_id.strip() if isinstance(user_id, str) and user_id.strip() and user_id.strip() != "default" else None
        )
        s_idx, enforce_user, allowed_sb_ids = self._resolve_tenant_scope_filter_locked(
            explicit_user_id=eff_uid,
            scope=scope,
        )
        is_filtered = allowed_sb_ids is not None

        open_lines, open_ids, rolled_lines, rolled_ids = self.runtime._partition_frontier_blocks(
            session_id
        )
        if is_filtered:
            assert allowed_sb_ids is not None
            open_ids = {gid for gid in open_ids if gid in allowed_sb_ids}
            rolled_ids = {gid for gid in rolled_ids if gid in allowed_sb_ids}
            open_lines = [
                f"{gid}: {self.runtime.store.block_by_id[gid].text}"
                for gid in sorted(open_ids, key=lambda g: int(g[1:]) if g[1:].isdigit() else 0)
                if gid in self.runtime.store.block_by_id
            ]
            rolled_lines = [
                f"{gid}: {self.runtime.store.block_by_id[gid].text}"
                for gid in sorted(rolled_ids, key=lambda g: int(g[1:]) if g[1:].isdigit() else 0)
                if gid in self.runtime.store.block_by_id
            ]

        probe_spans = (
            presegment_messages(
                [
                    {
                        "session_id": session_id,
                        "role": "user",
                        "speaker": "User",
                        "content": query.strip(),
                    }
                ],
                start_msg_idx=self.runtime.next_msg_idx,
            )
            if query.strip()
            else []
        )
        pending_spans = self.runtime._pending_frontier_spans(session_id)
        if is_filtered:
            pending_spans = [
                sp
                for sp in pending_spans
                if span_matches_tenant_and_scope(
                    sp.span_id,
                    s_idx,
                    user_id=eff_uid,
                    scope=scope,
                    enforce_user=enforce_user,
                )
            ]
        anaph_ctx = [sp.full_text for sp in pending_spans[-2:]] + (
            open_lines[-1:] or rolled_lines[-1:]
        )
        exclude_ids = set(open_ids | rolled_ids)
        if is_filtered:
            assert allowed_sb_ids is not None
            exclude_ids.update(
                b.global_id
                for b in self.runtime.store.blocks
                if b.global_id not in allowed_sb_ids
            )
        woken_lines, woken_ids = self.runtime.wakeup_historical_candidates(
            probe_spans,
            exclude_ids=exclude_ids,
            anaphora_context=anaph_ctx,
        )
        if is_filtered:
            assert allowed_sb_ids is not None
            woken_ids = {gid for gid in woken_ids if gid in allowed_sb_ids}
            woken_lines = [
                f"{gid}: {self.runtime.store.block_by_id[gid].text}"
                for gid in sorted(woken_ids, key=lambda g: int(g[1:]) if g[1:].isdigit() else 0)
                if gid in self.runtime.store.block_by_id
            ]
        combined_woken_lines = rolled_lines + woken_lines
        if is_filtered:
            assert allowed_sb_ids is not None
            scoped_facets: list[str] = list(getattr(self.runtime, "canonical_facets", ()) or ())
            seen_f = set(scoped_facets)
            for gid in sorted(allowed_sb_ids, key=lambda g: int(g[1:]) if g[1:].isdigit() else 0):
                blk_f = self.runtime.store.block_by_id.get(gid)
                if blk_f is None:
                    continue
                for fc in blk_f.facets:
                    nf = self.runtime.normalize_facet_label(fc)
                    if nf and nf not in seen_f:
                        seen_f.add(nf)
                        scoped_facets.append(nf)
            canonical_facets = scoped_facets
        else:
            canonical_facets = self.runtime.controlled_facets_for_prompt()

        open_frontier_cards: list[dict[str, Any]] = []
        for gid in sorted(open_ids, key=lambda g: int(g[1:]) if g[1:].isdigit() else 0):
            blk = self.runtime.store.block_by_id.get(gid)
            if blk is None:
                continue
            open_frontier_cards.append(
                {
                    "global_id": blk.global_id,
                    "session_id": blk.session_id,
                    "span_count": len(blk.spans),
                    "max_spans": self.max_spans_per_sb,
                    "facets": list(blk.facets),
                    "text": blk.text,
                }
            )
        open_frontier_cards = open_frontier_cards[-max(1, int(max_frontier)) :]

        ordered_woken_ids = sorted(
            rolled_ids | woken_ids,
            key=lambda g: int(g[1:]) if g[1:].isdigit() else 0,
        )
        wakeup_cards: list[dict[str, Any]] = []
        for gid in ordered_woken_ids[: max(1, int(max_candidates))]:
            blk = self.runtime.store.block_by_id.get(gid)
            if blk is None:
                continue
            wakeup_cards.append(
                {
                    "global_id": blk.global_id,
                    "session_id": blk.session_id,
                    "standing": bool(blk.standing),
                    "rolled_over": gid in rolled_ids,
                    "facets": list(blk.facets),
                    "conflict_with": sorted(set(blk.contradicts) | set(blk.contradicted_by)),
                    "text": blk.text,
                }
            )

        selected_insp: dict[str, str] | None = None
        if include_inspiration_piggyback:
            insp_store = self.get_inspiration_store()
            pending_recs = insp_store.list_materials(
                statuses=("PENDING",),
                allowed_sb_ids=allowed_sb_ids,
            )
            need_forest = any(bool(r.anchor_tree_ids) for r in pending_recs)
            forest = None
            matched_trees: list[str] = []
            ro_for_insp = self.runtime.readout() if self.runtime.store.blocks else None
            if need_forest and self.runtime.store.blocks and ro_for_insp is not None:
                pre_vecs = {
                    b.global_id: ro_for_insp.v_sbs[bi]
                    for bi, b in enumerate(self.runtime.store.blocks)
                    if bi < len(ro_for_insp.v_sbs)
                    and (allowed_sb_ids is None or b.global_id in allowed_sb_ids)
                }
                forest = self.get_or_build_project_forest(
                    profile_mode=self._default_tree_profile_mode(scope),
                    scope=scope,
                    user_id=(eff_uid if enforce_user else None),
                    as_of=as_of,
                    precomputed_sb_vecs=pre_vecs,
                )
                for mid in matched_sb_ids:
                    if allowed_sb_ids is not None and mid not in allowed_sb_ids:
                        continue
                    for tid in forest.sb_to_tree_ids.get(mid, ()):
                        if tid not in matched_trees:
                            matched_trees.append(tid)
            mat, _ = select_preturn_inspiration_piggyback(
                query.strip(),
                inspiration_store=insp_store,
                store=self.runtime.store,
                readout=ro_for_insp,
                project_forest=forest,
                matched_tree_ids=matched_trees,
                query_sb_z_scores=query_sb_z_scores,
                as_of=as_of,
                allowed_sb_ids=allowed_sb_ids,
            )
            if mat is not None:
                selected_insp = mat.to_dict()

        instruction = build_body_piggyback_instruction(
            engine_profile,
            open_lines[-max(1, int(max_frontier)) :],
            combined_woken_lines[: max(1, int(max_candidates))],
            canonical_facets=canonical_facets,
            inspiration_candidate=selected_insp,
            max_frontier_items=max(1, int(max_frontier)),
            max_candidate_items=max(1, int(max_candidates)),
        )
        static_prefix, dynamic_tail = split_body_piggyback_instruction(instruction)
        ctx_out: dict[str, Any] = {
            "engine_mode": "truespan_v41",
            "user_id": user_id,
            "session_id": session_id,
            "compile_profile": resolved.value,
            "next_msg_idx": int(self.runtime.next_msg_idx),
            "open_frontier": open_frontier_cards,
            "wakeup_candidates": wakeup_cards,
            "canonical_facets": list(canonical_facets),
            "body_piggyback_instruction": instruction,
            "body_piggyback_static_prefix": static_prefix,
            "body_piggyback_dynamic_tail": dynamic_tail,
        }
        if include_inspiration_piggyback:
            ctx_out["inspiration_piggyback"] = selected_insp
        return ctx_out

    def prepare_turn_context(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Pre-turn context loader returning `open_frontier + wakeup_candidates + body_piggyback_instruction`."""
        if not isinstance(payload, Mapping):
            raise ValueError("JSON object required")
        explicit_user_id = extract_explicit_user_id(payload)
        user_id = explicit_user_id or "default"
        session_id = str(payload.get("session_id") or "default").strip() or "default"
        query = str(payload.get("query") or payload.get("message") or "").strip()
        req_profile = payload.get("compile_profile")
        if req_profile is not None and not isinstance(req_profile, str):
            raise ValueError("compile_profile must be a string")
        raw_scope = payload.get("scope")
        if raw_scope is not None and not isinstance(raw_scope, str):
            raise InvalidRequest("scope must be a string")
        scope = raw_scope.strip() if isinstance(raw_scope, str) and raw_scope.strip() else None
        resolved = self._resolve_profile(
            user_id=user_id, request_override=req_profile, scope=scope
        )
        max_frontier = int(payload.get("max_frontier") or 3)
        max_candidates = int(payload.get("max_candidates") or 5)
        include_insp = bool(payload.get("include_inspiration_piggyback", False))
        as_of_raw = payload.get("as_of")
        as_of = str(as_of_raw).strip() if as_of_raw is not None and str(as_of_raw).strip() else None
        with self._state_lock:
            return self._build_turn_proposal_context_locked(
                user_id=user_id,
                session_id=session_id,
                query=query,
                resolved=resolved,
                max_frontier=max_frontier,
                max_candidates=max_candidates,
                include_inspiration_piggyback=include_insp,
                as_of=as_of,
                scope=scope,
                explicit_user_id=explicit_user_id,
            )

    def add(
        self,
        payload: Mapping[str, Any],
        *,
        defer_compile: bool = False,
        _already_scrubbed: bool = False,
    ) -> dict[str, Any]:
        """POST /v1/memory/add & MCP memory_add: idempotent WAL commit with ingest gate, inline-proposal fast-path & compiler fallback."""
        if not isinstance(payload, Mapping):
            raise InvalidRequest("JSON object required")
        from mr_mem_aml.truespan.defer_compile import (
            fast_persist_deferred_spans,
            lookup_window_span_coords,
            parse_defer_compile_flag,
        )

        eff_defer_compile = parse_defer_compile_flag(payload, defer_compile)
        if not _already_scrubbed:
            payload = scrub_ingest_payload(
                payload,
                ingest_mode=self.privacy.ingest_mode,
                reject_on_secret=self.privacy.reject_on_secret,
            )
        explicit_user_id = extract_explicit_user_id(payload)
        user_id = extract_tenant_id(payload, tenant_isolation=self.tenant_isolation)
        raw_scope = payload.get("scope")
        if raw_scope is not None and not isinstance(raw_scope, str):
            raise InvalidRequest("scope must be a string")
        scope = raw_scope.strip() if isinstance(raw_scope, str) and raw_scope.strip() else None
        session_id = str(payload.get("session_id") or "default").strip() or "default"
        req_profile = payload.get("compile_profile")
        if req_profile is not None and not isinstance(req_profile, str):
            raise ValueError("compile_profile must be a string")
        resolved = self._resolve_profile(
            user_id=user_id, request_override=req_profile, scope=scope
        )
        engine_profile = "work" if resolved is CompileProfile.WORK else "companion"
        eff_domain = "rd" if resolved is CompileProfile.WORK else "chat"
        doc_mode = str(payload.get("doc_mode") or "").strip() or None
        raw_compiler_override = payload.get("raw_compiler_output")
        inline_proposal = payload.get("inline_proposal")
        facets = [str(f).strip() for f in (payload.get("facets") or ()) if str(f).strip()]
        contradicts = [str(c).strip() for c in (payload.get("contradicts") or ()) if str(c).strip()]
        occurred_at_hint = payload.get("occurred_at_hint")
        if occurred_at_hint is not None:
            occurred_at_hint = str(occurred_at_hint).strip() or None

        messages, explicit_sk, attachments_by_idx = self._normalize_add_messages(
            payload, session_id=session_id
        )

        inline_gov_ops = _extract_inline_governance_ops(inline_proposal)
        req_sha_override = payload.get("window_sha256")
        if req_sha_override is not None and str(req_sha_override).strip():
            win_sha = str(req_sha_override).strip()
        else:
            canon_obj: dict[str, Any] = {
                "user_id": user_id,
                "session_id": session_id,
                "compile_profile": resolved.value,
                "request_id": payload.get("request_id"),
                "doc_mode": doc_mode,
                "messages": messages,
            }
            if attachments_by_idx:
                canon_obj["attachments"] = attachments_by_idx
            if scope is not None:
                canon_obj["scope"] = scope
            if contradicts:
                canon_obj["contradicts"] = sorted(set(contradicts))
            if facets:
                canon_obj["facets"] = sorted(set(facets))
            if occurred_at_hint is not None:
                canon_obj["occurred_at_hint"] = occurred_at_hint
            if inline_gov_ops:
                canon_obj["inline_governance_ops"] = inline_gov_ops
            elif payload.get("request_id") is None and isinstance(inline_proposal, Mapping):
                canon_obj["inline_proposal"] = inline_proposal
            canon = json.dumps(
                canon_obj,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            win_sha = hashlib.sha256(canon.encode("utf-8")).hexdigest()

        if eff_defer_compile:
            return fast_persist_deferred_spans(
                self,
                user_id=user_id,
                scope=scope,
                session_id=session_id,
                resolved=resolved,
                engine_profile=engine_profile,
                eff_domain=eff_domain,
                doc_mode=doc_mode,
                messages=messages,
                explicit_sk=explicit_sk,
                attachments_by_idx=attachments_by_idx,
                win_sha=win_sha,
                facets=facets,
                contradicts=contradicts,
                occurred_at_hint=occurred_at_hint,
                inline_proposal=inline_proposal,
                payload=payload,
            )

        # Serialize online compilation windows via _compile_lock while releasing _state_lock
        # across outbound LLM requests so concurrent search() and sleep() are never blocked.
        with self._compile_lock:
            need_online_llm = False
            online_prep: dict[str, Any] | None = None
            compiled_sbs: list[CompiledSB] = []
            noop_sids: set[str] | list[str] = []
            raw_out = ""
            compiler_used = "deterministic"
            admission_path = ADMISSION_PATH_FALLBACK
            compiler_llm_calls = 0
            fallback_reason: str | None = None
            fallback_violations: list[str] = []
            repaired_block_ids: list[str] = []
            spans: list[Span] = []
            deduped_span_count = 0
            deduped_existing_span_ids: list[str] = []

            with self._state_lock:
                self._proposal_telemetry["total_adds"] += 1
                # Fast crash-idempotent check before advancing next_msg_idx or calling any LLM
                conn = self.repo._connect()
                try:
                    row = conn.execute(
                        "SELECT window_id, touched_sb_ids_json, span_count FROM window_commits WHERE window_sha256 = ?;",
                        (win_sha,),
                    ).fetchone()
                finally:
                    conn.close()
                if row is not None:
                    self._proposal_telemetry["idempotent_hits"] += 1
                    wid_rep = str(row["window_id"])
                    rep_sids, rep_msg_range = lookup_window_span_coords(self.repo, wid_rep)
                    return {
                        "status": "duplicate_replayed",
                        "idempotent_hit": True,
                        "deferred_compile": False,
                        "engine_mode": "truespan_v41",
                        "admission_path": "idempotent_replay",
                        "compiler_llm_calls": 0,
                        "fallback_reason": None,
                        "user_id": user_id,
                        "session_id": session_id,
                        "compile_profile": resolved.value,
                        "window_id": wid_rep,
                        "window_sha256": win_sha,
                        "span_count": int(row["span_count"]),
                        "span_ids": rep_sids,
                        "msg_range": rep_msg_range,
                        "deduped_span_count": 0,
                        "touched_ids": json.loads(row["touched_sb_ids_json"]),
                    }

                start_idx = self.runtime.next_msg_idx
                spans = presegment_messages(messages, start_msg_idx=start_idx, doc_mode=doc_mode)
                orig_rel_by_sid: dict[str, int] = {
                    sp.span_id: sp.msg_idx - start_idx for sp in spans
                }
                if explicit_sk:
                    adjusted: list[Span] = []
                    for sp in spans:
                        rel_idx = sp.msg_idx - start_idx
                        sk = explicit_sk.get(rel_idx)
                        adjusted.append(dc_replace(sp, source_kind=sk) if sk else sp)
                    spans = adjusted

                s_idx_add, enforce_user_add, allowed_sb_ids_add = (
                    self._resolve_tenant_scope_filter_locked(
                        explicit_user_id=explicit_user_id,
                        scope=scope,
                    )
                )
                skip_span_dedup = bool(payload.get("skip_span_dedup", False))
                has_gov_mutation = bool(contradicts or facets or inline_gov_ops)
                if self.span_dedup_enabled and not skip_span_dedup and spans:
                    existing_dedup = self._get_span_dedup_index_locked()
                    seen_in_batch: set[tuple[str, str, str]] = set()
                    kept_raw: list[Span] = []
                    for sp in spans:
                        dkey = span_dedup_key(sp.session_id, sp.role, sp.full_text)
                        existing_sid = existing_dedup.get(dkey)
                        if existing_sid is not None and (
                            not (enforce_user_add or scope is not None)
                            or span_matches_tenant_and_scope(
                                existing_sid,
                                s_idx_add,
                                user_id=explicit_user_id,
                                scope=scope,
                                enforce_user=enforce_user_add,
                            )
                        ):
                            deduped_span_count += 1
                            if existing_sid not in deduped_existing_span_ids:
                                deduped_existing_span_ids.append(existing_sid)
                            continue
                        if dkey in seen_in_batch:
                            deduped_span_count += 1
                            continue
                        seen_in_batch.add(dkey)
                        kept_raw.append(sp)

                    if deduped_span_count > 0:
                        if not kept_raw and has_gov_mutation:
                            # Do not swallow explicit conflict/facet/governance mutations via span dedup
                            deduped_span_count = 0
                            deduped_existing_span_ids = []
                        else:
                            self._proposal_telemetry["deduped_spans_total"] += deduped_span_count
                            if not kept_raw:
                                self._proposal_telemetry["span_dedup_hits"] += 1
                                self._proposal_telemetry["idempotent_hits"] += 1
                                insp_settlement = self._settle_inline_inspirations(
                                    inline_proposal,
                                    payload,
                                    allowed_sb_ids=allowed_sb_ids_add,
                                )
                                skip_resp: dict[str, Any] = {
                                    "status": "duplicate_replayed",
                                    "idempotent_hit": True,
                                    "span_dedup_hit": True,
                                    "deduped_span_count": deduped_span_count,
                                    "deduped_existing_span_ids": deduped_existing_span_ids,
                                    "engine_mode": "truespan_v41",
                                    "compiler_used": "none",
                                    "admission_path": "span_dedup_skip",
                                    "compiler_llm_calls": 0,
                                    "fallback_reason": None,
                                    "user_id": user_id,
                                    "session_id": session_id,
                                    "compile_profile": resolved.value,
                                    "window_id": "",
                                    "window_sha256": win_sha,
                                    "span_count": 0,
                                    "touched_ids": [],
                                    "active_sbs_total": sum(
                                        1
                                        for b in self.runtime.store.blocks
                                        if b.lifecycle == "active"
                                    ),
                                }
                                if insp_settlement is not None:
                                    skip_resp["inspiration_settlement"] = insp_settlement
                                return skip_resp
                            self._proposal_telemetry["span_dedup_partial_hits"] += 1
                            kept_orig_rels = [
                                orig_rel_by_sid.get(sp.span_id, sp.msg_idx - start_idx)
                                for sp in kept_raw
                            ]
                            spans = _renumber_spans(kept_raw, start_msg_idx=start_idx)
                            orig_rel_by_sid = {
                                sp.span_id: rel_i
                                for sp, rel_i in zip(spans, kept_orig_rels, strict=True)
                            }

                sessions_in_batch = list(dict.fromkeys(sp.session_id for sp in spans)) or [session_id]
                frontier_ids_set: set[str] = set()
                pending_spans: list[Span] = []
                for sess_i in sessions_in_batch:
                    _, f_ids, _, _ = self.runtime._partition_frontier_blocks(sess_i)
                    frontier_ids_set.update(f_ids)
                    pending_spans.extend(self.runtime._pending_frontier_spans(sess_i))
                all_visible_prior_ids = {
                    b.global_id for b in self.runtime.store.blocks if b.lifecycle == "active"
                }
                if allowed_sb_ids_add is not None:
                    frontier_ids_set &= allowed_sb_ids_add
                    all_visible_prior_ids &= allowed_sb_ids_add
                    pending_spans = [
                        sp
                        for sp in pending_spans
                        if span_matches_tenant_and_scope(
                            sp.span_id,
                            s_idx_add,
                            user_id=explicit_user_id,
                            scope=scope,
                            enforce_user=enforce_user_add,
                        )
                    ]
                frontier_ids = sorted(frontier_ids_set)

                if isinstance(raw_compiler_override, str) and raw_compiler_override.strip():
                    compiler_used = "override"
                    admission_path = "override"
                    raw_out = raw_compiler_override
                    compiled_sbs, _ = parse_and_lock_window(
                        raw_out,
                        spans,
                        prior_step_ids=all_visible_prior_ids,
                        open_frontier_ids=frontier_ids_set,
                        pending_frontier_spans=pending_spans,
                        domain=eff_domain,
                        compile_profile=engine_profile,
                        allow_final_retry_numeric_scrub=True,
                        max_asst_bound_ratio=(0.95 if engine_profile == "work" else 0.85),
                        max_spans_per_sb=self.max_spans_per_sb,
                        auto_close_orphan_evidence=False,
                    )
                    noop_sids = extract_noop_span_ids(raw_out, spans)
                    compiled_sbs = close_orphan_assistant_evidence(
                        list(pending_spans) + list(spans),
                        compiled_sbs,
                        noop_sids,
                        domain=eff_domain,
                        max_spans_per_sb=self.max_spans_per_sb,
                    )
                    self._proposal_telemetry["override"] += 1
                else:
                    adm = admit_or_fallback(
                        inline_proposal,
                        spans,
                        prior_step_ids=all_visible_prior_ids,
                        open_frontier_ids=frontier_ids_set,
                        pending_frontier_spans=pending_spans,
                        existing_blocks_by_id=self.runtime.store.block_by_id,
                        domain=eff_domain,
                        compile_profile=engine_profile,
                        max_spans_per_sb=self.max_spans_per_sb,
                    )
                    if adm.admitted and adm.admission_path in (
                        ADMISSION_PATH_FAST,
                        ADMISSION_PATH_REPAIRED,
                    ):
                        admission_path = adm.admission_path
                        compiler_used = "body_inline"
                        compiled_sbs = adm.compiled_sbs
                        noop_sids = list(adm.noop_span_ids)
                        raw_out = adm.raw_wire_output
                        repaired_block_ids = list(adm.repaired_block_ids)
                        self._proposal_telemetry[admission_path] += 1
                    else:
                        admission_path = ADMISSION_PATH_FALLBACK
                        fallback_reason = adm.fallback_reason or "no_inline_proposal"
                        fallback_violations = list(adm.violations)
                        self._proposal_telemetry["compiler_fallback"] += 1
                        self._record_fallback_reason(fallback_reason)
                        if self.add_fallback_mode == "online_llm" and self.compile_fn is not None:
                            compiler_used = "online_llm"
                            self.runtime.compile_profile = engine_profile
                            self.runtime.domain = eff_domain
                            online_prep = self.runtime.prepare_micro_window(
                                messages,
                                doc_mode=doc_mode,
                                presegmented_spans=spans,
                            )
                            spans = list(online_prep["spans"])
                            need_online_llm = True
                            self._in_flight_max_msg_idx = max(
                                self._in_flight_max_msg_idx,
                                max((sp.msg_idx for sp in spans), default=0),
                            )
                        else:
                            compiler_used = "deterministic"
                            compiled_sbs, noop_sids, raw_out = self._deterministic_compile_blocks(
                                spans,
                                session_id=session_id,
                                resolved_profile=resolved,
                                frontier_ids=frontier_ids,
                                contradicts=contradicts,
                                occurred_at_hint=occurred_at_hint,
                                facets=facets,
                            )

            # Outbound LLM compilation runs completely outside self._state_lock.
            if need_online_llm:
                assert online_prep is not None
                try:
                    spans, compiled_sbs, noop_sids, raw_out, compiler_llm_calls = (
                        self._run_online_compiler_unlocked(
                            prep=online_prep,
                            spans=spans,
                            engine_profile=engine_profile,
                            eff_domain=eff_domain,
                        )
                    )
                except Exception:
                    with self._state_lock:
                        self._in_flight_max_msg_idx = 0
                    raise

            with self._state_lock:
                self._in_flight_max_msg_idx = 0
                if compiler_llm_calls > 0:
                    self._proposal_telemetry["compiler_llm_calls"] += compiler_llm_calls

                for cb in compiled_sbs:
                    if cb.facets:
                        normed: list[str] = []
                        for fc in cb.facets:
                            nf = self.runtime.normalize_facet_label(fc)
                            if nf and nf not in normed:
                                normed.append(nf)
                        cb.facets = normed

                self.runtime.resolve_orphan_self_forgets(compiled_sbs, spans)

                span_assets_by_sid: dict[str, list[SpanAssetRef]] = {}
                if attachments_by_idx and spans:
                    for sp in spans:
                        rel_idx = orig_rel_by_sid.get(sp.span_id, sp.msg_idx - start_idx)
                        att_list = attachments_by_idx.get(rel_idx)
                        if not att_list:
                            continue
                        refs_for_sp: list[SpanAssetRef] = []
                        for a_ord, att in enumerate(att_list):
                            target_part = att.get("part_idx")
                            if target_part is not None and int(target_part) != sp.part_idx:
                                continue
                            refs_for_sp.append(
                                normalize_span_asset(sp.span_id, att, default_ord=a_ord)
                            )
                        if refs_for_sp:
                            span_assets_by_sid[sp.span_id] = refs_for_sp

                safe_raw_out = redact_secrets(raw_out)
                if self.privacy.ingest_mode == "strict_pii":
                    safe_raw_out = redact_pii_text(safe_raw_out)

                commit_res = self.repo.commit_window(
                    self.runtime.store,
                    spans,
                    compiled_sbs,
                    noop_span_ids=noop_sids,
                    window_sha256=win_sha,
                    mode="dynamic",
                    compile_profile=engine_profile,
                    raw_compiler_response=safe_raw_out,
                    max_cumulative_spans=self.max_spans_per_sb,
                    encode_fn=self.encode_fn,
                    span_assets=span_assets_by_sid or None,
                )
                s_idx_after: dict[str, dict[str, str]] | None = None
                if spans:
                    self._register_spans_in_dedup_index_locked(spans)
                    with self.repo.write_transaction() as scope_conn:
                        s_idx = self.repo.read_scope_index(scope_conn)
                        for sp in spans:
                            s_idx[sp.span_id] = {"u": user_id, "sc": scope or ""}
                        self.repo.write_scope_index(scope_conn, s_idx)
                        s_idx_after = s_idx
                    self.runtime.next_msg_idx = max(
                        self.runtime.next_msg_idx, max(sp.msg_idx for sp in spans) + 1
                    )
                    for sp in spans:
                        self.runtime._session_last_msg_idx[sp.session_id] = max(
                            self.runtime._session_last_msg_idx.get(sp.session_id, 0), sp.msg_idx
                        )
                self.repo.save_runtime_state(
                    self.runtime,
                    sync_store=False,
                    touched_sessions=sessions_in_batch,
                )
                self.bump_tree_gen(
                    new_sb_ids=commit_res["touched_ids"],
                    scope_index=s_idx_after,
                )

                _, _, allowed_sb_ids_post = self._resolve_tenant_scope_filter_locked(
                    explicit_user_id=explicit_user_id,
                    scope=scope,
                )
                insp_settlement = self._settle_inline_inspirations(
                    inline_proposal,
                    payload,
                    allowed_sb_ids=allowed_sb_ids_post,
                )

                resp: dict[str, Any] = {
                    "status": "committed",
                    "idempotent_hit": bool(commit_res["idempotent_hit"]),
                    "deferred_compile": False,
                    "engine_mode": "truespan_v41",
                    "compiler_used": compiler_used,
                    "admission_path": admission_path,
                    "compiler_llm_calls": compiler_llm_calls,
                    "fallback_reason": fallback_reason,
                    "user_id": user_id,
                    "session_id": session_id,
                    "compile_profile": resolved.value,
                    "window_id": commit_res["window_id"],
                    "window_sha256": commit_res["window_sha256"],
                    "span_count": len(spans),
                    "span_ids": [sp.span_id for sp in spans],
                    "msg_range": [spans[0].msg_id, spans[-1].msg_id] if spans else [],
                    "deduped_span_count": deduped_span_count,
                    "source_kinds": [sp.source_kind for sp in spans],
                    "touched_ids": commit_res["touched_ids"],
                    "active_sbs_total": sum(
                        1 for b in self.runtime.store.blocks if b.lifecycle == "active"
                    ),
                }
                orig_sk_meta = [
                    {
                        "msg_index": idx,
                        "original_source_kind": m["meta"]["original_source_kind"],
                        "mapped_source_kind": m.get("source_kind", "user_authored"),
                    }
                    for idx, m in enumerate(messages)
                    if isinstance(m.get("meta"), Mapping) and m["meta"].get("original_source_kind")
                ]
                if orig_sk_meta:
                    resp["source_kind_metadata"] = orig_sk_meta
                if deduped_span_count > 0:
                    resp["span_dedup_partial"] = True
                    if deduped_existing_span_ids:
                        resp["deduped_existing_span_ids"] = deduped_existing_span_ids
                if repaired_block_ids:
                    resp["repaired_block_ids"] = repaired_block_ids
                if fallback_violations:
                    resp["fallback_violations"] = fallback_violations
                if insp_settlement is not None:
                    resp["inspiration_settlement"] = insp_settlement
                return resp

    def _collect_standing_blocks_locked(self, **kwargs: Any) -> list[dict[str, Any]]:
        return collect_standing_blocks_locked(self, **kwargs)

    def _collect_forget_tombstones_locked(self, **kwargs: Any) -> list[dict[str, Any]]:
        return collect_forget_tombstones_locked(self, **kwargs)

    def _build_macro_overview_locked(self, **kwargs: Any) -> dict[str, Any] | None:
        return build_macro_overview_locked(self, **kwargs)

    def search(
        self,
        payload: Mapping[str, Any],
        *,
        enforced_read_tier: str | None = None,
        options: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """POST /v1/memory/search & MCP memory_search: whitened Null-Z, time-window, standing & macro overview."""
        return execute_service_search(
            self,
            payload,
            enforced_read_tier=enforced_read_tier,
            options=options,
        )

    def purge(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """POST /v1/memory/purge & /admin/purge: fine-grained physical cascade deletion & zeroing."""
        if not isinstance(payload, Mapping):
            raise InvalidRequest("JSON object required")
        uid = extract_tenant_id(payload, tenant_isolation="per_user")
        with self._compile_lock, self._state_lock:
            res = purge_truespan_store(
                self.repo, self.runtime, user_id=uid, scope=payload.get("scope"),
                session_id=payload.get("session_id"), msg_ids=payload.get("msg_ids"),
                span_ids=payload.get("span_ids"),
                strict_retract_contaminated_sb=bool(payload.get("strict_retract_contaminated_sb", True)),
                tenant_isolation=self.tenant_isolation,
            )
            self._invalidate_span_dedup_index_locked()
            self.bump_tree_gen(force_full_invalidate=True)
            if payload.get("include_invalidation_receipt") or any(
                int(res.get(k, 0)) for k in ("purged_tree_bindings", "purged_tree_nodes", "dirtied_tree_nodes", "purged_tree_sops", "purged_inspirations")
            ):
                res["invalidation_receipt"] = {
                    "purged_sbs": int(res.get("purged_sbs", 0)), "trimmed_sbs": int(res.get("trimmed_sbs", 0)),
                    "dirtied_tree_nodes": int(res.get("dirtied_tree_nodes", 0)), "purged_tree_sops": int(res.get("purged_tree_sops", 0)),
                    "invalidated_inspirations": int(res.get("purged_inspirations", 0)),
                }
            return res

    @staticmethod
    def _enforce_inspiration_access(
        payload: Mapping[str, Any],
        *,
        enforced_read_tier: str | None = None,
    ) -> None:
        if enforced_read_tier == "abstract_only" or bool(payload.get("disallow_raw_spans", False)):
            raise ForbiddenRequest(
                "forbidden: abstract_only / disallow_raw_spans cannot access inspirations"
            )

    def reserve_inspiration(
        self,
        payload: Mapping[str, Any],
        *,
        enforced_read_tier: str | None = None,
    ) -> dict[str, Any]:
        """POST /v1/memory/inspirations/reserve: atomically lease 1 PENDING material for wake_id."""
        if not isinstance(payload, Mapping):
            raise InvalidRequest("JSON object required")
        self._enforce_inspiration_access(payload, enforced_read_tier=enforced_read_tier)
        explicit_user_id = extract_explicit_user_id(payload)
        raw_scope = payload.get("scope")
        if raw_scope is not None and not isinstance(raw_scope, str):
            raise InvalidRequest("scope must be a string")
        req_scope = raw_scope.strip() if isinstance(raw_scope, str) and raw_scope.strip() else None
        wake_id = payload.get("wake_id")
        if not isinstance(wake_id, str) or not wake_id.strip():
            raise InvalidRequest("wake_id must be a nonempty string")
        raw_ttl = payload.get("lease_ttl_minutes", 30)
        if isinstance(raw_ttl, bool) or not isinstance(raw_ttl, int) or raw_ttl < 1:
            raise InvalidRequest("lease_ttl_minutes must be a positive integer")
        now_val = payload.get("now")
        as_of_raw = payload.get("as_of")
        as_of_str = str(as_of_raw).strip() if isinstance(as_of_raw, str) and as_of_raw.strip() else None
        with self._state_lock:
            _, _, allowed_sb_ids = self._resolve_tenant_scope_filter_locked(
                explicit_user_id=explicit_user_id,
                scope=req_scope,
            )
            insp_store = self.get_inspiration_store()
            mat = insp_store.reserve_next(
                wake_id.strip(),
                now=now_val,
                lease_ttl_minutes=raw_ttl,
                store=self.runtime.store,
                as_of=as_of_str,
                allowed_sb_ids=allowed_sb_ids,
            )
            return {
                "ok": True,
                "material": mat.to_dict() if mat is not None else None,
            }

    def consume_inspiration(
        self,
        payload: Mapping[str, Any],
        *,
        enforced_read_tier: str | None = None,
    ) -> dict[str, Any]:
        """POST /v1/memory/inspirations/consume: atomically revalidate H1 support and consume RESERVED lease."""
        if not isinstance(payload, Mapping):
            raise InvalidRequest("JSON object required")
        self._enforce_inspiration_access(payload, enforced_read_tier=enforced_read_tier)
        explicit_user_id = extract_explicit_user_id(payload)
        raw_scope = payload.get("scope")
        if raw_scope is not None and not isinstance(raw_scope, str):
            raise InvalidRequest("scope must be a string")
        req_scope = raw_scope.strip() if isinstance(raw_scope, str) and raw_scope.strip() else None
        wake_id = payload.get("wake_id")
        if not isinstance(wake_id, str) or not wake_id.strip():
            raise InvalidRequest("wake_id must be a nonempty string")
        now_val = payload.get("now")
        as_of_raw = payload.get("as_of")
        as_of_str = str(as_of_raw).strip() if isinstance(as_of_raw, str) and as_of_raw.strip() else None
        verify_only = bool(payload.get("verify_only", False))
        with self._state_lock:
            _, _, allowed_sb_ids = self._resolve_tenant_scope_filter_locked(
                explicit_user_id=explicit_user_id,
                scope=req_scope,
            )
            insp_store = self.get_inspiration_store()
            detail = insp_store.consume_for_wake(
                wake_id.strip(),
                now=now_val,
                store=self.runtime.store,
                as_of=as_of_str,
                verify_only=verify_only,
                return_detail=True,
                allowed_sb_ids=allowed_sb_ids,
            )
            resp: dict[str, Any] = {
                "ok": True,
                "consumed": bool(detail["consumed"]),
                "valid": bool(detail.get("valid", detail["consumed"])),
                "invalidated_by_support": bool(detail["invalidated_by_support"]),
                "material_id": detail["material_id"],
                "status": detail["status"],
                "reason": detail["reason"],
            }
            if detail.get("rejected_material_id"):
                resp["rejected_material_id"] = detail["rejected_material_id"]
            return resp

    def release_inspiration(
        self,
        payload: Mapping[str, Any],
        *,
        enforced_read_tier: str | None = None,
    ) -> dict[str, Any]:
        """POST /v1/memory/inspirations/release: return RESERVED lease back to PENDING."""
        if not isinstance(payload, Mapping):
            raise InvalidRequest("JSON object required")
        self._enforce_inspiration_access(payload, enforced_read_tier=enforced_read_tier)
        explicit_user_id = extract_explicit_user_id(payload)
        raw_scope = payload.get("scope")
        if raw_scope is not None and not isinstance(raw_scope, str):
            raise InvalidRequest("scope must be a string")
        req_scope = raw_scope.strip() if isinstance(raw_scope, str) and raw_scope.strip() else None
        wake_id = payload.get("wake_id")
        if not isinstance(wake_id, str) or not wake_id.strip():
            raise InvalidRequest("wake_id must be a nonempty string")
        with self._state_lock:
            _, _, allowed_sb_ids = self._resolve_tenant_scope_filter_locked(
                explicit_user_id=explicit_user_id,
                scope=req_scope,
            )
            insp_store = self.get_inspiration_store()
            mat_id = insp_store.release_for_wake(
                wake_id.strip(),
                allowed_sb_ids=allowed_sb_ids,
            )
            return {
                "ok": True,
                "material_id": mat_id,
            }

    def dismiss_inspiration(
        self, payload: Mapping[str, Any], *, enforced_read_tier: str | None = None
    ) -> dict[str, Any]:
        """POST /v1/memory/inspirations/dismiss: dismiss PENDING/RESERVED/CONSUMED (broad or narrow)."""
        if not isinstance(payload, Mapping):
            raise InvalidRequest("JSON object required")
        self._enforce_inspiration_access(payload, enforced_read_tier=enforced_read_tier)
        explicit_user_id = extract_explicit_user_id(payload)
        raw_scope = payload.get("scope")
        if raw_scope is not None and not isinstance(raw_scope, str):
            raise InvalidRequest("scope must be a string")
        req_scope = raw_scope.strip() if isinstance(raw_scope, str) and raw_scope.strip() else None
        material_id = payload.get("material_id")
        if not isinstance(material_id, str) or not material_id.strip():
            raise InvalidRequest("material_id must be a nonempty string")
        raw_reason = payload.get("reason")
        reason = raw_reason.strip() if isinstance(raw_reason, str) and raw_reason.strip() else "user_dismissed"
        raw_outcome = payload.get("outcome")
        if raw_outcome is not None and not isinstance(raw_outcome, str):
            raise InvalidRequest("outcome must be a string")
        outcome = "REJECTED_DERIVATION" if bool(payload.get("narrow_only", False)) else (
            raw_outcome.strip().upper() if isinstance(raw_outcome, str) and raw_outcome.strip() else "DISMISSED"
        )
        with self._state_lock:
            _, _, allowed_sb_ids = self._resolve_tenant_scope_filter_locked(
                explicit_user_id=explicit_user_id, scope=req_scope
            )
            try:
                res = settle_inspiration_feedback(
                    self.get_inspiration_store(), material_id.strip(), outcome,
                    reason=reason, store=self.runtime.store, now=payload.get("now"),
                    allowed_sb_ids=allowed_sb_ids,
                )
            except ValueError as exc:
                raise InvalidRequest(str(exc)) from exc
            dismissed = bool(res.get("found") and res.get("dismissed"))
            out: dict[str, Any] = {
                "ok": True, "dismissed": dismissed,
                "pair_sig": str(res["pair_sig"]) if dismissed and res.get("pair_sig") else None,
                "rejected_recorded": bool(res.get("rejected_recorded", False)),
            }
            if res.get("derivation_rejection_id"):
                out["derivation_rejection_id"] = str(res["derivation_rejection_id"])
            return out

    def reopen_inspiration_rejection(
        self, payload: Mapping[str, Any], *, enforced_read_tier: str | None = None
    ) -> dict[str, Any]:
        """POST /v1/memory/inspirations/reopen: lift a narrow derivation rejection preserving audit."""
        if not isinstance(payload, Mapping):
            raise InvalidRequest("JSON object required")
        self._enforce_inspiration_access(payload, enforced_read_tier=enforced_read_tier)
        rej_id = payload.get("rejection_id")
        if not isinstance(rej_id, str) or not rej_id.strip():
            raise InvalidRequest("rejection_id must be a nonempty string")
        auth_ref = str(payload.get("authority_ref") or "user").strip() or "user"
        with self._state_lock:
            reopened = self.get_inspiration_store().reopen_derivation_rejection(
                rej_id.strip(), authority_ref=auth_ref, now=payload.get("now")
            )
            return {"ok": True, "reopened": reopened, "rejection_id": rej_id.strip()}

    def _consolidate_phase1_unlocked(
        self,
        *,
        as_of: str,
        auto_wire: bool = False,
        explicit_user_id: str | None = None,
        scope: str | None = None,
    ) -> dict[str, Any]:
        """Run deterministic Phase-1 Stage-D consolidation + WAL patch (caller holds `_sleep_lock`)."""
        from collections import defaultdict

        from mr_mem_aml.truespan.bitemporal_a4r import BitemporalA4RRuntime, BitemporalBlock
        from mr_mem_aml.truespan.runtime_modes import _normalize_iso_timestamp

        # Phase 1A: Brief read-only snapshot under _state_lock
        with self._state_lock:
            s_idx, enforce_user, allowed_sb_ids = self._resolve_tenant_scope_filter_locked(
                explicit_user_id=explicit_user_id,
                scope=scope,
            )
            is_filtered = allowed_sb_ids is not None
            ro = self.runtime.readout() if self.runtime.store.blocks else None
            if is_filtered:
                filtered_view = self._filter_store_by_scope(
                    self.runtime.store,
                    s_idx or {},
                    scope,
                    user_id=explicit_user_id,
                    enforce_user=enforce_user,
                )
                store_snap = _snapshot_truespan_store(filtered_view)
            else:
                store_snap = _snapshot_truespan_store(self.runtime.store)
            last_cons_idx = 0 if is_filtered else int(self.runtime._last_consolidated_sb_idx)
            cached_vec_by_text: dict[str, np.ndarray] = {}
            if ro is not None and len(ro.v_sbs) == len(self.runtime.store.blocks):
                for bi, b in enumerate(self.runtime.store.blocks):
                    if allowed_sb_ids is not None and b.global_id not in allowed_sb_ids:
                        continue
                    if b.text not in cached_vec_by_text:
                        cached_vec_by_text[b.text] = ro.v_sbs[bi].copy()

        # Phase 1B: Heavy BitemporalA4R trajectory computation outside _state_lock
        b_blocks: list[BitemporalBlock] = []
        off_diagonal_count = 0
        for b in store_snap.blocks:
            if b.lifecycle != "active":
                continue
            known_ts = _normalize_iso_timestamp(b.timestamp)
            if b.occurred_at_hint:
                occ_ts = _normalize_iso_timestamp(b.occurred_at_hint, fallback=known_ts)
                if occ_ts != known_ts:
                    off_diagonal_count += 1
            else:
                occ_ts = known_ts
            b_blocks.append(
                BitemporalBlock(
                    block_id=b.global_id, text=b.text,
                    domain=("companion" if (self.runtime.compile_profile == "companion" or self.default_compile_profile == "companion") else "work"),
                    session_id=b.session_id, raw_span_ids=tuple(b.spans),
                    occurred_start=occ_ts, occurred_end=occ_ts, known_at=known_ts,
                    explicit_after=tuple(b.after), updates=tuple(b.updates),
                    contradicts=tuple(b.contradicts), forgets=tuple(b.forgets),
                    facets=tuple(b.facets), standing=b.standing,
                )
            )

        mature_lines_ids: list[tuple[str, tuple[str, ...]]] = []
        directed_edges_a4r: list[tuple[str, str]] = []
        if len(b_blocks) >= 2:
            def _cached_encode_matter(texts: list[str]) -> np.ndarray:
                if not texts:
                    return np.zeros((0, self.vector_dim), dtype=np.float32)
                missing = [t for t in texts if t not in cached_vec_by_text]
                if missing:
                    enc = self.encode_fn(missing)
                    for t, v in zip(missing, enc, strict=True):
                        cached_vec_by_text[t] = v
                return np.vstack([cached_vec_by_text[t] for t in texts]).astype(np.float32)

            rt_a4r = BitemporalA4RRuntime(encode_matter_fn=_cached_encode_matter)
            rt_a4r.add_blocks(b_blocks)
            snap_a4r = rt_a4r.snapshot_at(as_of)
            directed_edges_a4r = [(u, v) for u, v, _ in snap_a4r.directed_edges]
            mature_lines_ids = [(ln.line_id, tuple(ln.block_ids)) for ln in snap_a4r.mature_lines]

        # Phase 1C: Brief commit under _state_lock (facets + Stage D siblings + WAL patch)
        with self._state_lock:
            store = self.runtime.store
            s_idx_c, enforce_user_c, allowed_sb_ids_c = self._resolve_tenant_scope_filter_locked(
                explicit_user_id=explicit_user_id,
                scope=scope,
            )
            is_filtered_c = allowed_sb_ids_c is not None
            facets_snapped = 0
            mutated_sb_ids: list[str] = []
            for b in store.blocks:
                if b.lifecycle != "active" or not b.facets:
                    continue
                if allowed_sb_ids_c is not None and b.global_id not in allowed_sb_ids_c:
                    continue
                new_fcs: list[str] = []
                changed_fc = False
                for fc in b.facets:
                    nf = self.runtime.normalize_facet_label(fc)
                    if nf != fc:
                        facets_snapped += 1
                        changed_fc = True
                    if nf and nf not in new_fcs:
                        new_fcs.append(nf)
                if changed_fc or new_fcs != b.facets:
                    b.facets = new_fcs
                    mutated_sb_ids.append(b.global_id)

            id_to_bi = {b.global_id: idx for idx, b in enumerate(store.blocks)}
            sibs: dict[int, set[int]] = defaultdict(set)
            uncovered_drift_pairs: list[dict[str, Any]] = []
            existing_edges = {
                tuple(sorted((b.global_id, r)))
                for b in store.blocks
                for r in (b.after + b.updates + b.forgets + b.contradicts)
            }
            seen_pairs = set(existing_edges)
            for line_id, block_ids in mature_lines_ids:
                live_block_ids = [
                    nid
                    for nid in block_ids
                    if nid in id_to_bi
                    and store.blocks[id_to_bi[nid]].lifecycle == "active"
                    and (allowed_sb_ids_c is None or nid in allowed_sb_ids_c)
                ]
                bis = [id_to_bi[nid] for nid in live_block_ids]
                for bi in bis:
                    sibs[bi].update(bis)
                    sibs[bi].discard(bi)
                for idx_b in range(len(live_block_ids) - 1):
                    u_id, v_id = live_block_ids[idx_b], live_block_ids[idx_b + 1]
                    u_bi, v_bi = id_to_bi[u_id], id_to_bi[v_id]
                    if max(u_bi, v_bi) < last_cons_idx:
                        continue
                    bu, bv = store.blocks[u_bi], store.blocks[v_bi]
                    if bu.session_id == bv.session_id:
                        continue
                    key = tuple(sorted((u_id, v_id)))
                    if key not in seen_pairs:
                        seen_pairs.add(key)
                        uncovered_drift_pairs.append({
                            "earlier_id": u_id, "earlier_session": bu.session_id, "earlier_text": bu.text,
                            "later_id": v_id, "later_session": bv.session_id, "later_text": bv.text, "line_id": line_id,
                        })
                        if auto_wire and u_id not in bv.after and u_id not in bv.updates:
                            bv.after.append(u_id)
                            if v_id not in bu.continued_by:
                                bu.continued_by.append(v_id)
                            if bv.global_id not in mutated_sb_ids:
                                mutated_sb_ids.append(bv.global_id)

            prev_idx = self.runtime._last_consolidated_sb_idx
            if is_filtered_c:
                merged_sibs = {k: set(v) for k, v in (self.runtime._cached_stage_d_siblings or {}).items()}
                for k, v in sibs.items():
                    merged_sibs[k] = set(v)
                self.runtime._cached_stage_d_siblings = merged_sibs
            else:
                self.runtime._cached_stage_d_siblings = dict(sibs)
                self.runtime._cached_stage_d_directed_edges = list(directed_edges_a4r)
                self.runtime._last_consolidated_sb_idx = len(store.blocks)
            if self.runtime._readout_cache is not None and mutated_sb_ids:
                self.runtime._last_sync_telemetry = self.runtime._readout_cache.sync_incremental()
            consol = {
                "consolidated_from_sb_idx": prev_idx, "consolidated_to_sb_idx": self.runtime._last_consolidated_sb_idx,
                "facets_snapped": facets_snapped, "off_diagonal_bitemporal_blocks": off_diagonal_count,
                "mature_lines": len(mature_lines_ids), "uncovered_cross_session_drift_pairs": uncovered_drift_pairs,
            }
            self.repo.save_sleep_patch(
                store, window_id="W_SLEEP_CONSOLIDATE",
                compile_profile=self.runtime.compile_profile or "companion",
                mutated_sb_ids=mutated_sb_ids, encode_fn=self.encode_fn,
                stage_d_siblings=self.runtime._cached_stage_d_siblings or None,
            )
            self.repo.save_runtime_state(
                self.runtime,
                sync_store=False,
                touched_sessions=(),
            )
            self.bump_tree_gen(force_full_invalidate=True)
            integrity = self.repo.verify_integrity()
            healthy = all(v == 0 for v in integrity.values())
            if is_filtered_c:
                assert allowed_sb_ids_c is not None
                vis_spans_cnt = sum(
                    1
                    for sp in store.spans
                    if span_matches_tenant_and_scope(
                        sp.span_id,
                        s_idx_c,
                        user_id=explicit_user_id,
                        scope=scope,
                        enforce_user=enforce_user_c,
                    )
                )
                vis_sealed_cnt = sum(
                    1
                    for sid in store.sealed_span_ids
                    if span_matches_tenant_and_scope(
                        sid,
                        s_idx_c,
                        user_id=explicit_user_id,
                        scope=scope,
                        enforce_user=enforce_user_c,
                    )
                )
                vis_noop_cnt = sum(
                    1
                    for sid in store.noop_span_ids
                    if span_matches_tenant_and_scope(
                        sid,
                        s_idx_c,
                        user_id=explicit_user_id,
                        scope=scope,
                        enforce_user=enforce_user_c,
                    )
                )
                store_stats_out = {
                    "spans": vis_spans_cnt,
                    "blocks": len(allowed_sb_ids_c),
                    "active_blocks": len(allowed_sb_ids_c),
                    "sealed_spans": vis_sealed_cnt,
                    "noop_spans": vis_noop_cnt,
                }
            else:
                store_stats_out = {
                    "spans": len(store.spans),
                    "blocks": len(store.blocks),
                    "active_blocks": sum(1 for b in store.blocks if b.lifecycle == "active"),
                    "sealed_spans": len(store.sealed_span_ids),
                    "noop_spans": len(store.noop_span_ids),
                }
            return {
                "status": "ok" if healthy else "degraded",
                "healthy": healthy,
                "engine_mode": "truespan_v41",
                "schema_version": SCHEMA_VERSION,
                "integrity": integrity,
                "consolidation": consol,
                "store_stats": store_stats_out,
            }

    def sleep(self, payload: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """POST /v1/memory/sleep & MCP memory_sleep: unlocked slow-path consolidation + optimistic revalidated WAL commit."""
        req = payload if isinstance(payload, Mapping) else {}
        explicit_user_id = extract_explicit_user_id(req)
        raw_scope = req.get("scope")
        if raw_scope is not None and not isinstance(raw_scope, str):
            raise InvalidRequest("scope must be a string")
        req_scope = raw_scope.strip() if isinstance(raw_scope, str) and raw_scope.strip() else None
        explicit_as_of = req.get("as_of")
        as_of = str(explicit_as_of or "2099-12-31T23:59:59Z").strip()
        auto_wire = bool(req.get("auto_wire_high_conf_after", False))
        discover_insp = bool(req.get("discover_inspirations", False))
        discover_tree_sops = bool(req.get("discover_tree_sops", True))
        insp_mode_raw = str(req.get("inspiration_mode") or "dream").strip().lower()
        if discover_insp and insp_mode_raw not in ("daydream", "dream"):
            raise InvalidRequest(
                f"Unsupported inspiration_mode {insp_mode_raw!r}; expected 'daydream' or 'dream'"
            )

        # Serialize overlapping sleep() jobs via _sleep_lock without blocking search() or add().
        with self._sleep_lock:
            from mr_mem_aml.truespan.defer_compile import drain_deferred_compile as _drain_deferred

            with self._state_lock:
                _, enforce_user_drain, _ = self._resolve_tenant_scope_filter_locked(
                    explicit_user_id=explicit_user_id,
                    scope=req_scope,
                )
            if self.tenant_isolation == "shared" and explicit_user_id is not None:
                enforce_user_drain = True

            deferred_report = _drain_deferred(
                self,
                timeout=30.0,
                allow_deterministic_fallback=True,
                user_id=explicit_user_id,
                scope=req_scope,
                enforce_user=enforce_user_drain,
            )
            body = self._consolidate_phase1_unlocked(
                as_of=as_of,
                auto_wire=auto_wire,
                explicit_user_id=explicit_user_id,
                scope=req_scope,
            )
            body["deferred_compile"] = deferred_report

            # Phase 1.5: Offline zero-LLM Trace2Skill SOP induction from recurring tree scars
            if discover_tree_sops and self.runtime.store.blocks:
                eff_as_of = (
                    str(explicit_as_of).strip()
                    if isinstance(explicit_as_of, str) and explicit_as_of.strip()
                    else None
                )
                eff_tree_mode = (
                    "work"
                    if (
                        self.runtime.compile_profile == "work"
                        or self.default_compile_profile == "work"
                    )
                    else "companion"
                )
                from mr_mem_aml.truespan.stretch import SQLiteStretchStore

                st_repo = SQLiteStretchStore(self.sqlite_path)
                st_list = st_repo.load_stretches()
                lk_list = st_repo.load_stretch_links()
                with self._state_lock:
                    _, enforce_user_sop, allowed_sb_ids_sop = (
                        self._resolve_tenant_scope_filter_locked(
                            explicit_user_id=explicit_user_id,
                            scope=req_scope,
                        )
                    )
                is_filtered_sop = allowed_sb_ids_sop is not None
                if is_filtered_sop:
                    assert allowed_sb_ids_sop is not None
                    st_list = [
                        st
                        for st in st_list
                        if st.member_sb_ids
                        and all(mid in allowed_sb_ids_sop for mid in st.member_sb_ids)
                    ]
                    kept_st = {st.stretch_id for st in st_list}
                    lk_list = [
                        lk
                        for lk in lk_list
                        if lk.stretch_a_id in kept_st and lk.stretch_b_id in kept_st
                    ]
                tree_forest = self.get_or_build_project_forest(
                    profile_mode=eff_tree_mode,
                    scope=req_scope,
                    user_id=(explicit_user_id if enforce_user_sop else None),
                    as_of=eff_as_of,
                    stretches=st_list or None,
                    stretch_links=lk_list or None,
                    persist=(not is_filtered_sop),
                )
                live_sop_sb_ids = None
                if not is_filtered_sop and eff_as_of is None:
                    with self._state_lock:
                        live_sop_sb_ids = self._live_sop_sb_ids_locked()
                body["tree_sop_report"] = induce_tree_sops_offline(
                    tree_forest,
                    self.get_project_tree_store(),
                    known_at=eff_as_of or _utc_now_iso(),
                    live_sb_ids=live_sop_sb_ids,
                    store=self.runtime.store,
                )

            # Phase 2: Unlocked inspiration discovery + optimistic live H1 commit
            if discover_insp:
                body["inspiration_report"] = self._run_incremental_inspiration_discovery_unlocked(
                    mode=insp_mode_raw,
                    as_of=(str(explicit_as_of).strip() if isinstance(explicit_as_of, str) and explicit_as_of.strip() else None),
                    now=req.get("now"), explicit_user_id=explicit_user_id, scope=req_scope,
                    offline_structural=(bool(req["offline_structural_sleep"]) if req.get("offline_structural_sleep") is not None else self.offline_structural_sleep),
                )
            return body

    def _live_sop_sb_ids_locked(self) -> set[str]:
        st = self.runtime.store
        sealed = st.sealed_span_ids
        return {
            b.global_id for b in st.blocks
            if b.lifecycle == "active" and not b.forgets and not (b.spans and all(s in sealed for s in b.spans))
        }

    def sleep_prepare(self, payload: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """POST /v1/memory/sleep/prepare: agent-driven pull packet for sleep curation (0 LLM)."""
        from mr_mem_aml.truespan.sleep_protocol import sleep_prepare as _sleep_prepare

        return _sleep_prepare(self, payload)

    def sleep_commit(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """POST /v1/memory/sleep/commit: validate & commit agent-curated sleep decisions."""
        from mr_mem_aml.truespan.sleep_protocol import sleep_commit as _sleep_commit

        return _sleep_commit(self, payload)

    def _run_incremental_inspiration_discovery_unlocked(
        self, *, mode: str, as_of: str | None = None, now: Any = None,
        explicit_user_id: str | None = None, scope: str | None = None,
        offline_structural: bool | None = None,
    ) -> dict[str, Any]:
        """Watermark-gated sleep inspiration discovery with unlocked LLM I/O and optimistic H1 commit."""
        eff_offline = self.offline_structural_sleep if offline_structural is None else bool(offline_structural)
        eff_now = now if now is not None else datetime.now(UTC)
        as_of_ep = _parse_iso_epoch(as_of)

        # Step 1: Brief read-only snapshot under _state_lock
        with self._state_lock:
            store_live = self.runtime.store
            insp_store = self.get_inspiration_store()
            s_idx, enforce_user, allowed_sb_ids = self._resolve_tenant_scope_filter_locked(
                explicit_user_id=explicit_user_id,
                scope=scope,
            )
            is_filtered = allowed_sb_ids is not None
            if is_filtered:
                assert allowed_sb_ids is not None
                active_sb_ids_snap = sorted(allowed_sb_ids)
            else:
                active_sb_ids_snap = sorted(
                    b.global_id for b in store_live.blocks if b.lifecycle == "active"
                )
            prev_watermark = insp_store.get_discovery_watermark_sb_ids()
            new_active_sbs = [gid for gid in active_sb_ids_snap if gid not in prev_watermark]
            prev_stretch_wm = insp_store.get_stretch_consolidation_watermark_sb_ids()
            need_stretch_consolidation = (
                self.sleep_llm_fn is not None
                and len(active_sb_ids_snap) >= 2
                and any(gid not in prev_stretch_wm for gid in active_sb_ids_snap)
            )
            if not new_active_sbs and not need_stretch_consolidation:
                if is_filtered:
                    with insp_store._tx() as conn:
                        insp_store._revalidate_in_tx(
                            conn,
                            store=store_live,
                            now_ep=eff_now.timestamp() if isinstance(eff_now, datetime) else datetime.now(UTC).timestamp(),
                            as_of_ep=as_of_ep,
                            allowed_sb_ids=allowed_sb_ids,
                        )
                else:
                    revalidate_pending_inspirations(
                        insp_store,
                        store_live,
                        now=eff_now,
                        as_of=as_of,
                    )
                pending_count = len(
                    insp_store.list_materials(
                        statuses=("PENDING",),
                        allowed_sb_ids=allowed_sb_ids,
                    )
                )
                return {
                    "mode": mode,
                    "new_active_sbs": 0,
                    "discovered_materials": 0,
                    "pending_materials": pending_count,
                    "stale_support_dropped": 0,
                    "stale_stretches_dropped": 0,
                    "stretch_links_created": 0,
                    "stretch_pairs_rejected": 0,
                    "stretch_pairs_sent_to_llm": 0,
                    "stretch_llm_calls": 0,
                    "skipped_no_llm": 0,
                    "sleep_llm_configured": self.sleep_llm_fn is not None,
                    "sleep_llm_model": self.sleep_llm_model,
                }
            if is_filtered:
                filtered_view = self._filter_store_by_scope(
                    store_live,
                    s_idx or {},
                    scope,
                    user_id=explicit_user_id,
                    enforce_user=enforce_user,
                )
                store_snap = _snapshot_truespan_store(filtered_view)
            else:
                store_snap = _snapshot_truespan_store(store_live)
            pre_vecs: dict[str, np.ndarray] = {}
            if store_live.blocks:
                ro = self.runtime.readout()
                pre_vecs = {
                    b.global_id: ro.v_sbs[bi].copy()
                    for bi, b in enumerate(store_live.blocks)
                    if bi < len(ro.v_sbs)
                    and (allowed_sb_ids is None or b.global_id in allowed_sb_ids)
                }

        # Step 2: Stretch extraction, link consolidation, ProjectTree discovery, and LLM calls unlocked
        from mr_mem_aml.truespan.stretch import (
            SQLiteStretchStore,
            build_stretches_from_store,
            consolidate_sleep_stretches,
            extract_stretch_cards,
            is_deterministic_fallback_card,
        )

        stretch_repo = SQLiteStretchStore(self.sqlite_path)
        stored_stretches = stretch_repo.load_stretches()
        stored_links = stretch_repo.load_stretch_links()
        stored_rejected_shas = stretch_repo.load_rejected_pair_shas()
        live_stored = [
            st
            for st in stored_stretches
            if st.member_sb_ids
            and (allowed_sb_ids is None or all(mid in allowed_sb_ids for mid in st.member_sb_ids))
            and all(
                _is_sb_live_canonical(mid, store_snap, as_of_ep=as_of_ep)[0]
                for mid in st.member_sb_ids
            )
        ]
        if is_filtered:
            kept_live_st_ids = {st.stretch_id for st in live_stored}
            stored_links = [
                lk
                for lk in stored_links
                if lk.stretch_a_id in kept_live_st_ids and lk.stretch_b_id in kept_live_st_ids
            ]
        covered_shas = {st.stretch_sha256 for st in stored_stretches}
        covered_member_sets = {frozenset(st.member_sb_ids) for st in stored_stretches}

        built = [
            st
            for st in build_stretches_from_store(
                store_snap, as_of=as_of,
                stage_d_directed_edges=getattr(self.runtime, "_cached_stage_d_directed_edges", None) or None,
            )
            if st.member_sb_ids
            and all(_is_sb_live_canonical(mid, store_snap, as_of_ep=as_of_ep)[0] for mid in st.member_sb_ids)
        ]
        fresh = [
            st
            for st in built
            if st.stretch_sha256 not in covered_shas
            and frozenset(st.member_sb_ids) not in covered_member_sets
        ]
        if fresh:
            from mr_mem_aml.truespan.sleep_protocol import _allocate_noncolliding_stretch_ids

            _allocate_noncolliding_stretch_ids(fresh, stored_stretches)
            if self.sleep_llm_fn is not None:
                try:
                    extract_stretch_cards(store_snap, fresh, llm_fn=self.sleep_llm_fn)
                except Exception as exc:  # noqa: BLE001 — fail-soft to deterministic cards
                    log.warning("sleep extract_stretch_cards LLM failed; falling back to deterministic: %s", sanitize_log_text(str(exc), limit=200))
                    extract_stretch_cards(store_snap, fresh, llm_fn=None, offline_structural=eff_offline)
            else:
                extract_stretch_cards(store_snap, fresh, llm_fn=None, offline_structural=eff_offline)
        upgraded_fallback: list[Any] = []
        if self.sleep_llm_fn is not None or eff_offline:
            fb_candidates = [st for st in live_stored if st.is_closed and is_deterministic_fallback_card(st)][:36]
            if fb_candidates:
                try:
                    extract_stretch_cards(store_snap, fb_candidates, llm_fn=self.sleep_llm_fn, offline_structural=(self.sleep_llm_fn is None and eff_offline))
                    upgraded_fallback = [st for st in fb_candidates if not is_deterministic_fallback_card(st)]
                except Exception as exc:  # noqa: BLE001 — fail-soft on legacy card upgrade
                    log.warning("sleep fallback-card re-extraction failed (fail-soft): %s", sanitize_log_text(str(exc), limit=200))
        effective_stretches = [*live_stored, *fresh] if fresh else live_stored

        new_stretch_links = []
        new_rejected_pairs = []
        stretch_sent_to_llm = 0
        stretch_llm_calls = 0
        stretch_consol_ok = False
        effective_links = list(stored_links)
        if self.sleep_llm_fn is not None or eff_offline:
            if len(effective_stretches) >= 2:
                try:
                    consol_res = consolidate_sleep_stretches(
                        store_snap, effective_stretches, self.encode_fn,
                        llm_fn=self.sleep_llm_fn, stretch_repo=None,
                        existing_links=stored_links, rejected_pair_shas=stored_rejected_shas,
                        allow_deterministic_offline=(self.sleep_llm_fn is None and eff_offline),
                    )
                    new_stretch_links = list(consol_res["new_links"])
                    new_rejected_pairs = list(consol_res["new_rejected"])
                    effective_links = list(consol_res["all_links"])
                    stretch_sent_to_llm = int(consol_res["sent_to_llm_pairs"])
                    stretch_llm_calls = int(consol_res["llm_calls"])
                    stretch_consol_ok = True
                except Exception as exc:  # noqa: BLE001 — fail-soft on sleep stretch consolidation
                    log.warning("sleep consolidate_sleep_stretches failed (fail-soft): %s", sanitize_log_text(str(exc), limit=200))
            else:
                stretch_consol_ok = True

        project_forest = None
        if store_snap.blocks:
            pt_cfg = (
                ProjectTreeConfig.for_work_profile()
                if self._default_tree_profile_mode(scope) == "work"
                else ProjectTreeConfig()
            )
            project_forest = build_emergent_project_trees(
                store_snap, self.encode_fn, config=pt_cfg, precomputed_sb_vecs=pre_vecs,
                stretches=effective_stretches, stretch_links=effective_links, as_of=as_of,
            )

        disc = discover_sleep_inspirations(
            store_snap,
            effective_stretches,
            inspiration_store=insp_store,
            stretch_links=effective_links,
            stretch_repo=stretch_repo,
            project_forest=project_forest,
            encode_fn=self.encode_fn,
            llm_fn=self.sleep_llm_fn,
            mode=mode.upper(),
            as_of=as_of,
            now=eff_now,
            revalidation_lock=self._state_lock,
            live_store_fn=lambda: self.runtime.store,
            skip_initial_revalidation=True,
        )

        # Step 3: Optimistic H1 revalidation for fresh stretches + stretch links + pending sweep + watermarks
        stale_stretches_dropped = 0
        validated_new_links = []
        validated_new_rejected = []
        with self._state_lock:
            live_store_now = self.runtime.store
            live_valid_stretch_ids: set[str] = set()
            live_valid_stretch_shas: set[str] = set()
            for st in live_stored:
                if st.member_sb_ids and all(
                    _is_sb_live_canonical(mid, live_store_now, as_of_ep=as_of_ep)[0]
                    for mid in st.member_sb_ids
                ):
                    live_valid_stretch_ids.add(st.stretch_id)
                    live_valid_stretch_shas.add(st.stretch_sha256)
            to_persist_stretches = [*fresh, *upgraded_fallback]
            if to_persist_stretches:
                validated_fresh = []
                for st in to_persist_stretches:
                    if st.member_sb_ids and all(
                        _is_sb_live_canonical(mid, live_store_now, as_of_ep=as_of_ep)[0]
                        for mid in st.member_sb_ids
                    ):
                        validated_fresh.append(st)
                        live_valid_stretch_ids.add(st.stretch_id)
                        live_valid_stretch_shas.add(st.stretch_sha256)
                    else:
                        stale_stretches_dropped += 1
                if validated_fresh:
                    stretch_repo.upsert_stretches(validated_fresh)
            validated_new_links = [
                lk
                for lk in new_stretch_links
                if lk.stretch_a_id in live_valid_stretch_ids
                and lk.stretch_b_id in live_valid_stretch_ids
            ]
            if validated_new_links:
                stretch_repo.upsert_stretch_links(validated_new_links)
            validated_new_rejected = [
                rp
                for rp in new_rejected_pairs
                if rp.stretch_a_sha256 in live_valid_stretch_shas
                and rp.stretch_b_sha256 in live_valid_stretch_shas
            ]
            if validated_new_rejected:
                stretch_repo.record_rejected_pairs(validated_new_rejected)
            if is_filtered:
                with insp_store._tx() as conn:
                    insp_store._revalidate_in_tx(
                        conn,
                        store=live_store_now,
                        now_ep=eff_now.timestamp() if isinstance(eff_now, datetime) else datetime.now(UTC).timestamp(),
                        as_of_ep=as_of_ep,
                        allowed_sb_ids=allowed_sb_ids,
                    )
            else:
                revalidate_pending_inspirations(
                    insp_store,
                    live_store_now,
                    now=eff_now,
                    as_of=as_of,
                )
                if self.sleep_llm_fn is not None:
                    insp_store.set_discovery_watermark_sb_ids(active_sb_ids_snap, now=eff_now)
                    if stretch_consol_ok:
                        insp_store.set_stretch_consolidation_watermark_sb_ids(
                            active_sb_ids_snap, now=eff_now
                        )
            pending_count = len(
                insp_store.list_materials(
                    statuses=("PENDING",),
                    allowed_sb_ids=allowed_sb_ids,
                )
            )

        funnel = disc.get("funnel") or {}
        return {
            "mode": mode,
            "new_active_sbs": len(new_active_sbs),
            "discovered_materials": len(disc["materials"]),
            "pending_materials": pending_count,
            "stale_support_dropped": int(funnel.get("stale_support_dropped", 0)),
            "stale_stretches_dropped": stale_stretches_dropped,
            "stretch_links_created": len(validated_new_links),
            "stretch_links_total": len(stored_links) + len(validated_new_links),
            "stretch_pairs_rejected": len(validated_new_rejected),
            "stretch_pairs_sent_to_llm": stretch_sent_to_llm,
            "stretch_llm_calls": stretch_llm_calls,
            "skipped_no_llm": int(funnel.get("skipped_no_llm", 0)),
            "sleep_llm_configured": self.sleep_llm_fn is not None,
            "sleep_llm_model": self.sleep_llm_model,
        }

    def health(self) -> dict[str, Any]:
        with self._state_lock:
            integrity = self.repo.verify_integrity()
            healthy = all(v == 0 for v in integrity.values())
            store = self.runtime.store
            prop_telem = self.proposal_telemetry()
            body: dict[str, Any] = {
                "status": "ok" if healthy else "degraded",
                "healthy": healthy,
                "engine_mode": "truespan_v41",
                "schema_version": SCHEMA_VERSION,
                "tenant_isolation": self.tenant_isolation,
                "encoder_id": self.encoder_id,
                "vector_dim": self.vector_dim,
                "compiler_configured": self.compile_fn is not None,
                "compiler_model": self.compiler_model,
                "add_fallback_mode": self.add_fallback_mode,
                "span_dedup_enabled": self.span_dedup_enabled,
                "sleep_llm_configured": self.sleep_llm_fn is not None,
                "sleep_llm_model": self.sleep_llm_model,
                "startup_encode_calls": self.startup_encode_calls,
                "encode_calls_since_start": self._encode_calls,
                "compile_profile": self.default_compile_profile,
                "scope_compile_profiles": dict(self.scope_compile_profiles),
                "spans": len(store.spans),
                "blocks": len(store.blocks),
                "active_blocks": sum(1 for b in store.blocks if b.lifecycle == "active"),
                "integrity": integrity,
                "proposal_telemetry": prop_telem,
                "telemetry": {
                    "inline_proposal": build_inline_proposal_telemetry(prop_telem),
                },
                "decision": (
                    self.decision_filter.health()
                    if self.decision_filter is not None
                    else {"configured": False, "status": "disabled", "mode": "off"}
                ),
            }
            from mr_mem_aml.truespan.defer_compile import get_deferred_compile_status

            body["deferred_compile"] = get_deferred_compile_status(self)
            if self.audit is not None:
                body["audit"] = self.audit.health_summary()
            return body

    def close(self) -> None:
        self._closed = True
        q = getattr(self, "_deferred_compile_queue", None)
        if q is not None:
            q.close()
        with self._state_lock:
            if (
                self._dirty
                and self.sqlite_path.exists()
                and (self.runtime.store.spans or self.runtime.store.blocks)
            ):
                self.repo.save_runtime_state(self.runtime)
                self._dirty = False

    def session_search(
        self,
        payload: Mapping[str, Any],
        *,
        enforced_read_tier: str | None = None,
    ) -> dict[str, Any]:
        """POST /v1/memory/session_search & MCP memory_session_search: zero-LLM raw-span recall."""
        return execute_service_session_search(
            self,
            payload,
            enforced_read_tier=enforced_read_tier,
        )

    def export_timeline(
        self,
        payload: Mapping[str, Any],
        *,
        enforced_read_tier: str | None = None,
    ) -> dict[str, Any]:
        """POST /v1/memory/export_timeline: zero-LLM, non-truncated read-only timeline export."""
        from mr_mem_aml.truespan.timeline_export import export_timeline_for_service

        return export_timeline_for_service(
            self,
            payload,
            enforced_read_tier=enforced_read_tier,
        )

    def tree_mount(
        self,
        payload: Mapping[str, Any],
        *,
        enforced_read_tier: str | None = None,
    ) -> dict[str, Any]:
        """POST /v1/memory/tree & MCP memory_tree: prefix-cache-aligned subtree mount (0 LLM)."""
        from mr_mem_aml.truespan.tree_mount import execute_tree_mount

        return execute_tree_mount(
            self,
            payload,
            enforced_read_tier=enforced_read_tier,
        )

    def drain_deferred_compile(
        self,
        *,
        timeout: float = 30.0,
        allow_deterministic_fallback: bool = False,
    ) -> dict[str, Any]:
        """Wait for queued background deferred SB compilations and settle pending windows."""
        from mr_mem_aml.truespan.defer_compile import drain_deferred_compile as _drain_deferred

        return _drain_deferred(
            self,
            timeout=timeout,
            allow_deterministic_fallback=allow_deterministic_fallback,
        )
