"""Thin production HTTP/MCP service adapter over TrueSpan v4.1.1 (SQLite WAL + DynamicSessionRuntime)."""

from __future__ import annotations

import logging
import os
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
)
from mr_mem_aml.truespan._utils import utc_now_iso as _utc_now_iso
from mr_mem_aml.truespan.body_proposal import build_inline_proposal_telemetry
from mr_mem_aml.truespan.contract import CompiledSB
from mr_mem_aml.truespan.decision_filter import (
    GeminiDecisionFilter,
)
from mr_mem_aml.truespan.engine import TrueSpanStore
from mr_mem_aml.truespan.inspiration_trigger import (
    SQLiteInspirationStore,
    _is_sb_live_canonical,
    discover_sleep_inspirations,
    revalidate_pending_inspirations,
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
    InvalidRequest,
    PrivacyPolicy,
    extract_explicit_user_id,
    parse_env_bool,
    sanitize_log_text,
    should_enforce_shared_user_filter,
)
from mr_mem_aml.truespan.segmenter import Span
from mr_mem_aml.truespan.service_compile import (  # noqa: F401
    deterministic_compile_blocks,
    normalize_add_messages,
    run_online_compiler_unlocked,
    span_content_sha256,
    span_dedup_key,
)
from mr_mem_aml.truespan.service_consolidation import consolidate_phase1_unlocked
from mr_mem_aml.truespan.service_guards import (
    build_turn_proposal_context_locked,
    enforce_inspiration_access,
    execute_consume_inspiration,
    execute_dismiss_inspiration,
    execute_prepare_turn_context,
    execute_release_inspiration,
    execute_reopen_inspiration_rejection,
    execute_reserve_inspiration,
    extract_inspiration_settlement_ids,
    filter_store_by_scope,
    resolve_tenant_scope_filter_locked,
    settle_inline_inspirations,
)
from mr_mem_aml.truespan.service_guards import (
    snapshot_truespan_store as _snapshot_truespan_store,
)
from mr_mem_aml.truespan.service_ingest import execute_service_add
from mr_mem_aml.truespan.storage_sqlite import SCHEMA_VERSION, SQLiteTrueSpanRepository
from mr_mem_aml.truespan.tenant_pool import extract_tenant_id
from mr_mem_aml.truespan.tree_slots import StretchLinkOverlay, StretchOverlay
from mr_mem_aml.truespan.tree_store import (
    ORPHAN_REBUILD_THRESHOLD,
    SQLiteProjectTreeStore,
    induce_tree_sops_offline,
)

log = logging.getLogger(__name__)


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
            else parse_env_bool(
                os.environ.get("MR_MEM_TRUESPAN_OFFLINE_STRUCTURAL_SLEEP"),
                default=False,
                name="MR_MEM_TRUESPAN_OFFLINE_STRUCTURAL_SLEEP",
            )
        )
        self.span_dedup_enabled: bool = (
            bool(span_dedup_enabled)
            if span_dedup_enabled is not None
            else parse_env_bool(
                os.environ.get("MR_MEM_TRUESPAN_SPAN_DEDUP"),
                default=True,
                name="MR_MEM_TRUESPAN_SPAN_DEDUP",
            )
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
        self._cognition_store: Any | None = None
        self._epistemic_store: Any | None = None
        self._line_splice_store: Any | None = None
        self._metabolism_store: Any | None = None
        self._store_gen: int = 0
        self._tree_forest_cache: dict[
            tuple[str, str, str | None, bool], tuple[int, ProjectTreeForest]
        ] = {}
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

    def get_cognition_store(self) -> Any:
        """Lazily initialize derived Compiled Cognition & Universal Rejection store."""
        from mr_mem_aml.truespan.cognition_store import SQLiteCognitionStore
        with self._state_lock:
            if self._cognition_store is None:
                self._cognition_store = SQLiteCognitionStore(self.sqlite_path)
            return self._cognition_store

    def get_epistemic_store(self) -> Any:
        """Lazily initialize memory-side Epistemic, Terminator & Dual-Axis Evolution store."""
        from mr_mem_aml.truespan.epistemic_store import SQLiteEpistemicStore
        with self._state_lock:
            if self._epistemic_store is None:
                self._epistemic_store = SQLiteEpistemicStore(self.sqlite_path)
            return self._epistemic_store

    def epistemic_snapshot(self, payload: Mapping[str, Any] | None = None) -> dict[str, Any]:
        from mr_mem_aml.truespan.epistemic_classifier import build_epistemic_snapshot
        return build_epistemic_snapshot(self, payload)

    def get_line_splice_store(self) -> Any:
        from mr_mem_aml.truespan.line_projection import SQLiteLineSpliceStore
        with self._state_lock:
            if self._line_splice_store is None:
                self._line_splice_store = SQLiteLineSpliceStore(self.sqlite_path)
            return self._line_splice_store

    def splice_late_arrival(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        from mr_mem_aml.truespan.line_projection import execute_service_splice
        return execute_service_splice(self, payload)

    def project_local_line(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        from mr_mem_aml.truespan.line_projection import execute_service_project_line
        return execute_service_project_line(self, payload)

    def active_threads(self, payload: Mapping[str, Any] | None = None) -> dict[str, Any]:
        from mr_mem_aml.truespan.thread_modes import execute_service_active_threads
        return execute_service_active_threads(self, payload)

    def get_metabolism_store(self) -> Any:
        from mr_mem_aml.truespan.memory_metabolism import SQLiteMetabolismStore
        with self._state_lock:
            if self._metabolism_store is None:
                self._metabolism_store = SQLiteMetabolismStore(self.sqlite_path)
            return self._metabolism_store

    def metabolism_audit(self, payload: Mapping[str, Any] | None = None) -> dict[str, Any]:
        from mr_mem_aml.truespan.memory_metabolism import execute_service_metabolism_audit
        return execute_service_metabolism_audit(self, payload)

    def promote_provisional_sb(self, payload: Mapping[str, Any], *, enforced_read_tier: str | None = None) -> dict[str, Any]:
        from mr_mem_aml.truespan.memory_metabolism import execute_service_promote_provisional
        return execute_service_promote_provisional(self, payload, enforced_read_tier=enforced_read_tier)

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
        """Return ``(scope_index, enforce_user, allowed_sb_ids)`` under ``_state_lock``."""
        return resolve_tenant_scope_filter_locked(
            self, explicit_user_id=explicit_user_id, scope=scope
        )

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
        return filter_store_by_scope(
            store, scope_index, scope, user_id=user_id, enforce_user=enforce_user
        )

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
                mode, clean_scope or "*", clean_user if enforce_user else "*",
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
        return extract_inspiration_settlement_ids(inline_proposal, payload)

    def _settle_inline_inspirations(
        self,
        inline_proposal: Any,
        payload: Mapping[str, Any],
        *,
        allowed_sb_ids: AbstractSet[str] | None = None,
    ) -> dict[str, Any] | None:
        return settle_inline_inspirations(
            self, inline_proposal, payload, allowed_sb_ids=allowed_sb_ids
        )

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
            env, data_dir=data_dir, compile_profile=compile_profile,
            scope_compile_profiles=scope_compile_profiles, encode_fn=encode_fn,
            compile_fn=compile_fn, add_fallback_mode=add_fallback_mode,
            sleep_llm_fn=sleep_llm_fn, sleep_llm_model=sleep_llm_model,
            offline_structural_sleep=offline_structural_sleep,
            span_dedup_enabled=span_dedup_enabled, privacy=privacy, decision_filter=decision_filter,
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
        return normalize_add_messages(payload, session_id=session_id)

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
        return deterministic_compile_blocks(
            spans,
            session_id=session_id,
            resolved_profile=resolved_profile,
            frontier_ids=frontier_ids,
            max_spans_per_sb=self.max_spans_per_sb,
            contradicts=contradicts,
            occurred_at_hint=occurred_at_hint,
            facets=facets,
        )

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
        return run_online_compiler_unlocked(
            eff_compiler_fn,
            prep=prep,
            spans=spans,
            engine_profile=engine_profile,
            eff_domain=eff_domain,
            max_spans_per_sb=self.max_spans_per_sb,
        )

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
        return build_turn_proposal_context_locked(
            self,
            user_id=user_id,
            session_id=session_id,
            query=query,
            resolved=resolved,
            max_frontier=max_frontier,
            max_candidates=max_candidates,
            include_inspiration_piggyback=include_inspiration_piggyback,
            as_of=as_of,
            query_sb_z_scores=query_sb_z_scores,
            matched_sb_ids=matched_sb_ids,
            scope=scope,
            explicit_user_id=explicit_user_id,
        )

    def prepare_turn_context(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Pre-turn context loader returning `open_frontier + wakeup_candidates + body_piggyback_instruction`."""
        return execute_prepare_turn_context(self, payload)

    def add(
        self,
        payload: Mapping[str, Any],
        *,
        defer_compile: bool = False,
        _already_scrubbed: bool = False,
    ) -> dict[str, Any]:
        """POST /v1/memory/add & MCP memory_add: idempotent WAL commit with ingest gate, inline-proposal fast-path & compiler fallback."""
        return execute_service_add(
            self,
            payload,
            defer_compile=defer_compile,
            _already_scrubbed=_already_scrubbed,
        )

    def _collect_standing_blocks_locked(self, **kwargs: Any) -> list[dict[str, Any]]:
        return collect_standing_blocks_locked(self, **kwargs)

    def _collect_forget_tombstones_locked(self, **kwargs: Any) -> list[dict[str, Any]]:
        return collect_forget_tombstones_locked(self, **kwargs)

    def _build_macro_overview_locked(self, **kwargs: Any) -> dict[str, Any] | None:
        return build_macro_overview_locked(self, **kwargs)

    def set_privacy_cascade_hooks(
        self,
        *,
        pre_commit_purge_hook: Callable[[str, set[str], set[str], bool], None] | None = None,
        post_commit_purge_drain: Callable[[], None] | None = None,
        pre_commit_forgets_hook: Callable[[Any, set[str], str | None], None] | None = None,
        post_commit_forgets_drain: Callable[[], None] | None = None,
    ) -> None:
        self._pre_commit_purge_hook = pre_commit_purge_hook
        self._post_commit_purge_drain = post_commit_purge_drain
        self.repo._pre_commit_forgets_hook = pre_commit_forgets_hook  # type: ignore[attr-defined]
        self.repo._post_commit_forgets_drain = post_commit_forgets_drain  # type: ignore[attr-defined]

    def is_sb_live(
        self,
        sb_id: str,
        *,
        expected_user_id: str | None = None,
        allowed_scopes: Sequence[str] | None = None,
    ) -> bool:
        """Check under `_state_lock` whether `sb_id` is active, unsealed, and owned by `expected_user_id`."""
        from .security import block_matches_tenant_and_scope, match_scope

        gid = str(sb_id or "").strip()
        if not gid:
            return False
        with self._state_lock:
            sb = self.runtime.store.block_by_id.get(gid)
            if sb is None or sb.lifecycle != "active":
                return False
            if sb.spans and all(s in self.runtime.store.sealed_span_ids for s in sb.spans):
                return False
            need_user_check = self.tenant_isolation == "shared" and bool(expected_user_id)
            eff_scopes = (
                allowed_scopes
                if (allowed_scopes is not None and "*" not in allowed_scopes)
                else None
            )
            if need_user_check or eff_scopes is not None:
                conn = self.repo._connect()
                try:
                    s_idx = self.repo.read_scope_index(conn)
                finally:
                    conn.close()
                if need_user_check and not block_matches_tenant_and_scope(
                    sb, s_idx, user_id=expected_user_id, enforce_user=True
                ):
                    return False
                if eff_scopes is not None:
                    if not sb.spans:
                        return False
                    for sid in sb.spans:
                        meta = s_idx.get(sid)
                        rec_sc = str(meta.get("sc") or "").strip() if isinstance(meta, Mapping) else ""
                        if not match_scope(rec_sc, eff_scopes):
                            return False
            return True

    def search(
        self,
        payload: Mapping[str, Any],
        *,
        enforced_read_tier: str | None = None,
        options: Sequence[str] | None = None,
        principal: Any = None,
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
        pre_hook = getattr(self, "_pre_commit_purge_hook", None)
        bound_pre_hook = (
            (lambda p_ids, t_ids, whole: pre_hook(uid, p_ids, t_ids, whole))
            if callable(pre_hook)
            else None
        )
        with self._sleep_lock, self._compile_lock, self._state_lock:
            res = purge_truespan_store(
                self.repo, self.runtime, user_id=uid, scope=payload.get("scope"),
                session_id=payload.get("session_id"), msg_ids=payload.get("msg_ids"),
                span_ids=payload.get("span_ids"),
                strict_retract_contaminated_sb=bool(payload.get("strict_retract_contaminated_sb", True)),
                tenant_isolation=self.tenant_isolation,
                pre_commit_hook=bound_pre_hook,
            )
            self._invalidate_span_dedup_index_locked()
            self.bump_tree_gen(force_full_invalidate=True)
            if payload.get("include_invalidation_receipt") or any(
                int(res.get(k, 0)) for k in (
                    "purged_tree_bindings", "purged_tree_nodes", "dirtied_tree_nodes",
                    "purged_tree_sops", "purged_inspirations",
                    "purged_cognition_baselines", "purged_cognition_drafts", "purged_derived_rejections",
                )
            ):
                rec = {
                    "purged_sbs": int(res.get("purged_sbs", 0)), "trimmed_sbs": int(res.get("trimmed_sbs", 0)),
                    "dirtied_tree_nodes": int(res.get("dirtied_tree_nodes", 0)), "purged_tree_sops": int(res.get("purged_tree_sops", 0)),
                    "invalidated_inspirations": int(res.get("purged_inspirations", 0)),
                }
                if any(int(res.get(k, 0)) for k in ("purged_cognition_baselines", "purged_cognition_drafts", "purged_derived_rejections")):
                    rec.update({
                        "purged_cognition_baselines": int(res.get("purged_cognition_baselines", 0)),
                        "purged_cognition_drafts": int(res.get("purged_cognition_drafts", 0)),
                        "purged_derived_rejections": int(res.get("purged_derived_rejections", 0)),
                    })
                res["invalidation_receipt"] = rec
        post_drain = getattr(self, "_post_commit_purge_drain", None)
        if callable(post_drain):
            post_drain()
        return res

    @staticmethod
    def _enforce_inspiration_access(
        payload: Mapping[str, Any],
        *,
        enforced_read_tier: str | None = None,
    ) -> None:
        enforce_inspiration_access(payload, enforced_read_tier=enforced_read_tier)

    def reserve_inspiration(
        self,
        payload: Mapping[str, Any],
        *,
        enforced_read_tier: str | None = None,
    ) -> dict[str, Any]:
        """POST /v1/memory/inspirations/reserve: atomically lease 1 PENDING material for wake_id."""
        return execute_reserve_inspiration(self, payload, enforced_read_tier=enforced_read_tier)

    def consume_inspiration(
        self,
        payload: Mapping[str, Any],
        *,
        enforced_read_tier: str | None = None,
    ) -> dict[str, Any]:
        """POST /v1/memory/inspirations/consume: atomically revalidate H1 support and consume RESERVED lease."""
        return execute_consume_inspiration(self, payload, enforced_read_tier=enforced_read_tier)

    def release_inspiration(
        self,
        payload: Mapping[str, Any],
        *,
        enforced_read_tier: str | None = None,
    ) -> dict[str, Any]:
        """POST /v1/memory/inspirations/release: return RESERVED lease back to PENDING."""
        return execute_release_inspiration(self, payload, enforced_read_tier=enforced_read_tier)

    def dismiss_inspiration(
        self, payload: Mapping[str, Any], *, enforced_read_tier: str | None = None
    ) -> dict[str, Any]:
        """POST /v1/memory/inspirations/dismiss: dismiss PENDING/RESERVED/CONSUMED (broad or narrow)."""
        return execute_dismiss_inspiration(self, payload, enforced_read_tier=enforced_read_tier)

    def reopen_inspiration_rejection(self, payload: Mapping[str, Any], *, enforced_read_tier: str | None = None) -> dict[str, Any]:
        """POST /v1/memory/inspirations/reopen: lift a narrow derivation rejection preserving audit."""
        return execute_reopen_inspiration_rejection(self, payload, enforced_read_tier=enforced_read_tier)

    def retract_derivation(self, payload: Mapping[str, Any], *, enforced_read_tier: str | None = None) -> dict[str, Any]:
        from mr_mem_aml.truespan.cognition_readout import execute_retract_derivation
        return execute_retract_derivation(self, payload, enforced_read_tier=enforced_read_tier)

    def reopen_derivation(self, payload: Mapping[str, Any], *, enforced_read_tier: str | None = None) -> dict[str, Any]:
        from mr_mem_aml.truespan.cognition_readout import execute_reopen_derivation
        return execute_reopen_derivation(self, payload, enforced_read_tier=enforced_read_tier)

    def cognition_history(self, payload: Mapping[str, Any], *, enforced_read_tier: str | None = None) -> dict[str, Any]:
        from mr_mem_aml.truespan.cognition_readout import execute_cognition_history
        return execute_cognition_history(self, payload, enforced_read_tier=enforced_read_tier)

    def commit_cognition(self, payload: Mapping[str, Any], *, enforced_read_tier: str | None = None) -> dict[str, Any]:
        from mr_mem_aml.truespan.cognition_readout import execute_commit_explicit_cognition
        return execute_commit_explicit_cognition(self, payload, enforced_read_tier=enforced_read_tier)

    def _consolidate_phase1_unlocked(
        self, *, as_of: str, auto_wire: bool = False,
        explicit_user_id: str | None = None, scope: str | None = None,
    ) -> dict[str, Any]:
        """Run deterministic Phase-1 Stage-D consolidation + WAL patch (caller holds `_sleep_lock`)."""
        return consolidate_phase1_unlocked(
            self, as_of=as_of, auto_wire=auto_wire, explicit_user_id=explicit_user_id, scope=scope,
        )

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
        if discover_insp and insp_mode_raw not in ("introspective", "daydream", "dream"):
            raise InvalidRequest(
                f"Unsupported inspiration_mode {insp_mode_raw!r}; expected 'introspective', 'daydream', or 'dream'"
            )
        if insp_mode_raw == "introspective" and (discover_insp or bool(req.get("run_introspection", False))):
            from mr_mem_aml.truespan.thread_modes import execute_service_introspection
            with self._sleep_lock:
                eff_as_of = str(explicit_as_of).strip() if isinstance(explicit_as_of, str) and explicit_as_of.strip() else None
                intro = execute_service_introspection(
                    self, as_of=eff_as_of, now=req.get("now"),
                    explicit_user_id=explicit_user_id, scope=req_scope,
                    dormant_after_days=float(req.get("dormant_after_days", 14.0)),
                )
            return {
                "status": "ok", "healthy": True, "engine_mode": "truespan_v41",
                "introspection_report": intro,
                "inspiration_report": {"mode": "introspective", "discovered_materials": 0, "canonical_writes": 0, "non_factual_only": True},
            }

        # Serialize overlapping sleep() jobs via _sleep_lock without blocking search() or add().
        with self._sleep_lock:
            from mr_mem_aml.truespan.defer_compile import drain_deferred_compile as _drain_deferred

            with self._state_lock:
                _, enforce_user_drain, _ = self._resolve_tenant_scope_filter_locked(explicit_user_id=explicit_user_id, scope=req_scope)
            if self.tenant_isolation == "shared" and explicit_user_id is not None:
                enforce_user_drain = True

            deferred_report = _drain_deferred(
                self, timeout=30.0, allow_deterministic_fallback=True,
                user_id=explicit_user_id, scope=req_scope, enforce_user=enforce_user_drain,
            )
            body = self._consolidate_phase1_unlocked(
                as_of=as_of, auto_wire=auto_wire, explicit_user_id=explicit_user_id, scope=req_scope,
            )
            body["deferred_compile"] = deferred_report

            # Phase 1.5: Offline zero-LLM Trace2Skill SOP induction from recurring tree scars
            if discover_tree_sops and self.runtime.store.blocks:
                eff_as_of = str(explicit_as_of).strip() if isinstance(explicit_as_of, str) and explicit_as_of.strip() else None
                eff_tree_mode = "work" if (self.runtime.compile_profile == "work" or self.default_compile_profile == "work") else "companion"
                from mr_mem_aml.truespan.stretch import SQLiteStretchStore

                st_repo = SQLiteStretchStore(self.sqlite_path)
                st_list, lk_list = st_repo.load_stretches(), st_repo.load_stretch_links()
                with self._state_lock:
                    _, enforce_user_sop, allowed_sb_ids_sop = self._resolve_tenant_scope_filter_locked(explicit_user_id=explicit_user_id, scope=req_scope)
                is_filtered_sop = allowed_sb_ids_sop is not None
                if is_filtered_sop:
                    assert allowed_sb_ids_sop is not None
                    st_list = [st for st in st_list if st.member_sb_ids and all(mid in allowed_sb_ids_sop for mid in st.member_sb_ids)]
                    kept_st = {st.stretch_id for st in st_list}
                    lk_list = [lk for lk in lk_list if lk.stretch_a_id in kept_st and lk.stretch_b_id in kept_st]
                tree_forest = self.get_or_build_project_forest(
                    profile_mode=eff_tree_mode, scope=req_scope,
                    user_id=(explicit_user_id if enforce_user_sop else None), as_of=eff_as_of,
                    stretches=st_list or None, stretch_links=lk_list or None, persist=(not is_filtered_sop),
                )
                live_sop_sb_ids = self._live_sop_sb_ids_locked() if (not is_filtered_sop and eff_as_of is None) else None
                body["tree_sop_report"] = induce_tree_sops_offline(
                    tree_forest, self.get_project_tree_store(),
                    known_at=eff_as_of or _utc_now_iso(),
                    live_sb_ids=live_sop_sb_ids, store=self.runtime.store,
                )

            # Phase 2: Unlocked inspiration discovery + optimistic live H1 commit
            if discover_insp:
                body["inspiration_report"] = self._run_incremental_inspiration_discovery_unlocked(
                    mode=insp_mode_raw,
                    as_of=(str(explicit_as_of).strip() if isinstance(explicit_as_of, str) and explicit_as_of.strip() else None),
                    now=req.get("now"), explicit_user_id=explicit_user_id, scope=req_scope,
                    offline_structural=(bool(req["offline_structural_sleep"]) if req.get("offline_structural_sleep") is not None else self.offline_structural_sleep),
                )
            if bool(req.get("compile_cognition", False)) and self.runtime.store.blocks:
                from mr_mem_aml.truespan.cognition_compiler import run_sleep_cognition_compilation
                body["cognition_report"] = run_sleep_cognition_compilation(
                    self, as_of=(str(explicit_as_of).strip() if isinstance(explicit_as_of, str) and explicit_as_of.strip() else None),
                    now=(str(req.get("now")).strip() if req.get("now") else None),
                    explicit_user_id=explicit_user_id, scope=req_scope,
                    offline_deterministic=bool(req.get("offline_cognition_deterministic", False)),
                    force_scan=bool(req.get("force_scan", False)),
                )
            if bool(req.get("run_metabolism_audit", False)):
                eff_as_of_m = str(explicit_as_of).strip() if isinstance(explicit_as_of, str) and explicit_as_of.strip() else None
                body["metabolism_report"] = self.metabolism_audit(
                    {"user_id": explicit_user_id, "scope": req_scope, "as_of": eff_as_of_m, "now": req.get("now"), "persist_decay_states": True}
                )
            return body

    def _live_sop_sb_ids_locked(self) -> set[str]:
        with self._state_lock:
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
            pt_cfg = ProjectTreeConfig.for_work_profile() if self._default_tree_profile_mode(scope) == "work" else ProjectTreeConfig()
            project_forest = build_emergent_project_trees(
                store_snap, self.encode_fn, config=pt_cfg, precomputed_sb_vecs=pre_vecs,
                stretches=effective_stretches, stretch_links=effective_links, as_of=as_of,
            )

        disc = discover_sleep_inspirations(
            store_snap, effective_stretches, inspiration_store=insp_store,
            stretch_links=effective_links, stretch_repo=stretch_repo, project_forest=project_forest,
            encode_fn=self.encode_fn, llm_fn=self.sleep_llm_fn, mode=mode.upper(),
            as_of=as_of, now=eff_now, revalidation_lock=self._state_lock,
            live_store_fn=lambda: self.runtime.store, skip_initial_revalidation=True,
            epistemic_store=self.get_epistemic_store(), metabolism_store=self.get_metabolism_store(),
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

    def session_search(self, payload: Mapping[str, Any], *, enforced_read_tier: str | None = None) -> dict[str, Any]:
        """POST /v1/memory/session_search & MCP memory_session_search: zero-LLM raw-span recall."""
        return execute_service_session_search(self, payload, enforced_read_tier=enforced_read_tier)

    def export_timeline(self, payload: Mapping[str, Any], *, enforced_read_tier: str | None = None) -> dict[str, Any]:
        """POST /v1/memory/export_timeline: zero-LLM, non-truncated read-only timeline export."""
        from mr_mem_aml.truespan.timeline_export import export_timeline_for_service
        return export_timeline_for_service(self, payload, enforced_read_tier=enforced_read_tier)

    def tree_mount(self, payload: Mapping[str, Any], *, enforced_read_tier: str | None = None) -> dict[str, Any]:
        """POST /v1/memory/tree & MCP memory_tree: prefix-cache-aligned subtree mount (0 LLM)."""
        from mr_mem_aml.truespan.tree_mount import execute_tree_mount
        return execute_tree_mount(self, payload, enforced_read_tier=enforced_read_tier)

    def drain_deferred_compile(self, *, timeout: float = 30.0, allow_deterministic_fallback: bool = False) -> dict[str, Any]:
        """Wait for queued background deferred SB compilations and settle pending windows."""
        from mr_mem_aml.truespan.defer_compile import drain_deferred_compile as _drain_deferred
        return _drain_deferred(self, timeout=timeout, allow_deterministic_fallback=allow_deterministic_fallback)
