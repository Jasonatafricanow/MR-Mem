"""Physical per-user SQLite sharding & lease-safe LRU tenant pool for TrueSpan v4.3.

Guarantees:
1. Path-safe deterministic tenant directory ``<data_dir>/tenants/<slug>_<sha256_16>/truespan_v41.sqlite``
   blocking path traversal (``../../etc/passwd``) and case collisions (``Alice`` vs ``alice``).
2. Independent SQLite WAL store, ``TrueSpanStore``, ``DynamicSessionRuntime``, and ``TrueSpanReadout``
   (isolated ``corpus_mean_f32``, ``token_df``, ``embed_vectors``) per tenant in ``per_user`` mode.
3. Single shared read-only embedding encoder instance, shared compile concurrency semaphore,
   and single top-level tamper-evident ``audit.sqlite`` ledger across all tenants.
4. Thread-safe ``max_loaded_tenants`` LRU pool with per-slot ``active_leases`` reference counting
   (evicts ONLY idle ``active_leases == 0`` tenants; allows temporary soft overflow when all
   slots are leased and reclaims on release; synchronizes eviction closes against concurrent reopens).
"""

from __future__ import annotations

import hashlib
import os
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .body_proposal import build_inline_proposal_telemetry
from .consensus_pool import ConsensusPoolManager
from .decision_filter import GeminiDecisionFilter
from .options import (
    _UNSET,
    _UNSET_DECISION_FILTER,
    TrueSpanRuntimeOptions,
    _resolve_add_fallback_mode,
)
from .providers import (
    _make_online_compiler,
    _make_sleep_llm,
    _resolve_encoder,
)
from .security import (
    AuditLedger,
    ForbiddenRequest,
    InvalidRequest,
    Principal,
    PrivacyPolicy,
    parse_env_bool,
    project_search_abstract_only,
    scrub_ingest_payload,
    set_secure_permissions,
)

if TYPE_CHECKING:
    import numpy as np

    from .service import TrueSpanV41Service

VALID_TENANT_ISOLATION_MODES = ("shared", "per_user")
DEFAULT_MAX_LOADED_TENANTS = 16


def tenant_dir(data_dir: Path | str, user_id: str) -> Path:
    """Deterministic, traversal-safe per-user directory under ``data_dir / 'tenants'``."""
    if not isinstance(user_id, str) or not user_id.strip():
        raise InvalidRequest("user_id must be a nonempty string")
    uid = user_id.strip()
    cleaned = "".join(
        ch for ch in uid if ch.isascii() and (ch.isalnum() or ch in ("_", "-"))
    )[:24]
    slug = cleaned or "u"
    digest = hashlib.sha256(uid.encode("utf-8")).hexdigest()[:16]
    tenants_root = Path(data_dir).expanduser() / "tenants"
    target = tenants_root / f"{slug}_{digest}"
    if target.resolve().parent != tenants_root.resolve():
        raise ValueError("invalid tenant path")
    return target


def tenant_sqlite_path(data_dir: Path | str, user_id: str) -> Path:
    """Return the physical SQLite database path for a tenant in ``per_user`` mode."""
    return tenant_dir(data_dir, user_id) / "truespan_v41.sqlite"


def extract_tenant_id(
    payload: Mapping[str, Any],
    *,
    tenant_isolation: str = "shared",
) -> str:
    """Extract target tenant identifier with strict ``per_user`` fail-closed validation.

    Priority:
    1. Explicit ``user_id`` or ``tenant_id`` (conflicting values raise ``InvalidRequest``).
    2. If omitted in ``per_user`` mode (even when ``scope`` is supplied), raise ``InvalidRequest``
       (HTTP 400) so requests never silently fall into a shared default store.
    3. In ``shared`` mode, default to ``"default"`` for backward compatibility.
    """
    if not isinstance(payload, Mapping):
        raise InvalidRequest("JSON object required")
    raw_uid = payload.get("user_id")
    raw_tid = payload.get("tenant_id")
    if raw_uid is not None and not isinstance(raw_uid, str):
        raise InvalidRequest("user_id must be a string")
    if raw_tid is not None and not isinstance(raw_tid, str):
        raise InvalidRequest("tenant_id must be a string")

    uid = raw_uid.strip() if isinstance(raw_uid, str) else ""
    tid = raw_tid.strip() if isinstance(raw_tid, str) else ""
    if uid and tid and uid != tid:
        raise InvalidRequest("conflicting user_id and tenant_id in request")

    resolved = uid or tid
    if resolved:
        return resolved

    if tenant_isolation == "per_user":
        raise InvalidRequest("user_id (or tenant_id) is required in per_user tenant isolation mode")
    return "default"


@dataclass
class _TenantSlot:
    user_id: str
    db_path: Path
    service: TrueSpanV41Service
    active_leases: int = 0
    last_used: float = 0.0


class TenantTrueSpanPool:
    """Unified multi-tenant TrueSpan v4.3 router with lease-safe LRU pool."""

    def __init__(
        self,
        *,
        data_dir: str | Path,
        tenant_isolation: str = "shared",
        sqlite_path: str | Path | None = None,
        max_loaded_tenants: int = DEFAULT_MAX_LOADED_TENANTS,
        compile_concurrency: int = 4,
        compile_profile: str | None = None,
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
        enable_audit: bool = True,
        decision_filter: GeminiDecisionFilter | None = _UNSET_DECISION_FILTER,
        consensus_bindings: Mapping[str, Sequence[str]] | str | None = None,
    ) -> None:
        from .service import TrueSpanV41Service

        if tenant_isolation not in VALID_TENANT_ISOLATION_MODES:
            raise ValueError(
                f"tenant_isolation must be one of {VALID_TENANT_ISOLATION_MODES}, "
                f"got {tenant_isolation!r}"
            )
        if type(max_loaded_tenants) is not int or max_loaded_tenants < 1:
            raise ValueError("max_loaded_tenants must be an integer >= 1")
        if type(compile_concurrency) is not int or compile_concurrency < 1:
            raise ValueError("compile_concurrency must be an integer >= 1")

        self.data_dir = Path(data_dir).expanduser().resolve()
        root_existed = self.data_dir.exists()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        if not root_existed:
            set_secure_permissions(self.data_dir, is_dir=True)

        self.tenant_isolation = tenant_isolation
        self.max_loaded_tenants = max_loaded_tenants
        self.compile_concurrency = compile_concurrency
        self.compile_semaphore = threading.Semaphore(compile_concurrency)
        self.default_compile_profile = compile_profile or "legacy"
        self.scope_compile_profiles = dict(scope_compile_profiles or {})
        self.canonical_facets = tuple(canonical_facets)
        self.max_open_frontier_spans = int(max_open_frontier_spans)
        self.max_spans_per_sb = int(max_spans_per_sb)

        if isinstance(privacy, PrivacyPolicy):
            self.privacy = privacy
        elif isinstance(privacy, Mapping):
            self.privacy = PrivacyPolicy.from_env(env={}, privacy=privacy)
        else:
            self.privacy = PrivacyPolicy()

        if decision_filter is _UNSET_DECISION_FILTER:
            self.decision_filter: GeminiDecisionFilter | None = GeminiDecisionFilter.from_env(
                privacy=self.privacy
            )
        else:
            self.decision_filter = decision_filter

        # Single shared read-only encoder instance across all tenants
        if encode_fn is None:
            resolved_encode, resolved_enc_id, resolved_dim = _resolve_encoder()
        else:
            resolved_encode = encode_fn
            resolved_enc_id = encoder_id or "custom-encoder"
            resolved_dim = int(vector_dim)
        self.encode_fn = resolved_encode
        self.encoder_id = encoder_id or resolved_enc_id
        self.vector_dim = int(resolved_dim)

        # Shared compile concurrency gate around the online compiler
        explicit_compile_fn = compile_fn is not None
        if compile_fn is None:
            raw_compile_fn, resolved_compiler_model = _make_online_compiler()
            self.compiler_model = compiler_model or resolved_compiler_model
        else:
            raw_compile_fn = compile_fn
            self.compiler_model = compiler_model or "custom-compiler"

        if raw_compile_fn is not None:
            sem = self.compile_semaphore

            def _slotted_compile(prompt: str) -> str:
                with sem:
                    return raw_compile_fn(prompt)

            self.compile_fn: Callable[[str], str] | None = _slotted_compile
        else:
            self.compile_fn = None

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

        # Top-level shared audit ledger
        self._owns_audit = False
        if audit_ledger is not None:
            self.audit: AuditLedger | None = audit_ledger
        elif enable_audit:
            self.audit = AuditLedger(self.data_dir / "audit.sqlite")
            self._owns_audit = True
        else:
            self.audit = None

        self._guard = threading.Lock()
        self._closed = False
        self._slots: OrderedDict[str, _TenantSlot] = OrderedDict()
        self._init_locks: dict[str, threading.Lock] = {}
        self._closing_users: dict[str, threading.Event] = {}
        self._eviction_count = 0
        self._evicted_proposal_telemetry: dict[str, Any] = {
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

        self.consensus = ConsensusPoolManager.from_env(
            data_dir=self.data_dir,
            bindings=consensus_bindings,
        )

        self._shared_service: TrueSpanV41Service | None = None
        if self.tenant_isolation == "shared":
            shared_db = (
                Path(sqlite_path).expanduser().resolve()
                if sqlite_path is not None
                else (self.data_dir / "truespan_v41.sqlite")
            )
            self.sqlite_path: Path | None = shared_db
            self._shared_service = TrueSpanV41Service(
                sqlite_path=shared_db,
                compile_profile=self.default_compile_profile, scope_compile_profiles=self.scope_compile_profiles,
                encode_fn=self.encode_fn, encoder_id=self.encoder_id, vector_dim=self.vector_dim,
                compile_fn=self.compile_fn, compiler_model=self.compiler_model,
                add_fallback_mode=self.add_fallback_mode, sleep_llm_fn=self.sleep_llm_fn,
                sleep_llm_model=self.sleep_llm_model, offline_structural_sleep=self.offline_structural_sleep,
                span_dedup_enabled=self.span_dedup_enabled, canonical_facets=self.canonical_facets,
                max_open_frontier_spans=self.max_open_frontier_spans, max_spans_per_sb=self.max_spans_per_sb,
                privacy=self.privacy, audit_ledger=self.audit, tenant_isolation="shared",
                decision_filter=self.decision_filter,
            )
            self._attach_privacy_cascade_hooks(self._shared_service, tenant_id=None)
        else:
            self.sqlite_path = None
            tenants_root = self.data_dir / "tenants"
            root_t_existed = tenants_root.exists()
            tenants_root.mkdir(parents=True, exist_ok=True)
            if not root_t_existed:
                set_secure_permissions(tenants_root, is_dir=True)

    @classmethod
    def from_env(
        cls,
        env: Mapping[str, str] | None = None,
        *,
        data_dir: str | Path | None = None,
        tenant_isolation: str | None = None,
        max_loaded_tenants: int | None = None,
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
        enable_audit: bool = True,
        decision_filter: GeminiDecisionFilter | None = _UNSET_DECISION_FILTER,
        consensus_bindings: Mapping[str, Sequence[str]] | str | None = None,
    ) -> TenantTrueSpanPool:
        src = os.environ if env is None else env
        opts = TrueSpanRuntimeOptions.from_env(
            src,
            data_dir=data_dir, compile_profile=compile_profile, scope_compile_profiles=scope_compile_profiles,
            encode_fn=encode_fn, compile_fn=compile_fn, add_fallback_mode=add_fallback_mode,
            sleep_llm_fn=sleep_llm_fn, sleep_llm_model=sleep_llm_model,
            offline_structural_sleep=offline_structural_sleep, span_dedup_enabled=span_dedup_enabled,
            privacy=privacy, decision_filter=decision_filter,
        )
        env_iso = (src.get("MR_MEM_TENANT_ISOLATION") or "").strip().lower()
        if tenant_isolation is not None:
            iso = tenant_isolation.strip().lower() or "shared"
        elif env_iso:
            iso = env_iso
        elif (src.get("MR_MEM_SCOPED_TOKENS_JSON") or "").strip() and opts.sqlite_path is None:
            iso = "per_user"
        else:
            iso = "shared"
        if max_loaded_tenants is None:
            raw_max = (src.get("MR_MEM_MAX_LOADED_TENANTS") or "").strip()
            eff_max = int(raw_max) if raw_max else DEFAULT_MAX_LOADED_TENANTS
        else:
            eff_max = int(max_loaded_tenants)

        raw_conc = (src.get("MRMEM_COMPILE_CONCURRENCY") or "").strip()
        compile_conc = int(raw_conc) if raw_conc else 4

        return cls(
            data_dir=opts.data_dir,
            tenant_isolation=iso,
            sqlite_path=opts.sqlite_path,
            max_loaded_tenants=eff_max,
            compile_concurrency=compile_conc,
            audit_ledger=audit_ledger,
            enable_audit=enable_audit,
            consensus_bindings=(
                consensus_bindings
                if consensus_bindings is not None
                else src.get("MR_MEM_CONSENSUS_BINDINGS_JSON")
            ),
            **opts.common_kwargs(),
        )

    def _attach_privacy_cascade_hooks(
        self, svc: TrueSpanV41Service, *, tenant_id: str | None
    ) -> None:
        def _pre_purge(
            uid: str, purged_sb_ids: set[str], trimmed_sb_ids: set[str], is_whole: bool
        ) -> None:
            eff_uid = tenant_id or uid
            affected = purged_sb_ids | trimmed_sb_ids
            self.consensus.enqueue_privacy_purge(
                origin_tenant=eff_uid,
                origin_sb_ids=sorted(affected),
                is_whole_tenant=is_whole,
            )

        def _pre_forgets(conn: Any, archived_ids: set[str], origin_tenant: str | None) -> None:
            if not archived_ids:
                return
            if tenant_id is not None:
                self.consensus.enqueue_privacy_purge(
                    origin_tenant=tenant_id,
                    origin_sb_ids=sorted(archived_ids),
                    is_whole_tenant=False,
                )
            else:
                # Shared mode: read scope index directly on the active write `conn` (ZERO nested tx / ZERO deadlock!)
                s_idx = svc.repo.read_scope_index(conn)
                by_tenant: dict[str, set[str]] = {}
                fallback_owner = (origin_tenant or "").strip() or "default"
                for gid in archived_ids:
                    sb = svc.runtime.store.block_by_id.get(gid)
                    owners: set[str] = set()
                    if sb is not None:
                        for sid in sb.spans:
                            meta = s_idx.get(sid)
                            if isinstance(meta, Mapping) and str(meta.get("u") or "").strip():
                                owners.add(str(meta["u"]).strip())
                    if not owners:
                        owners.add(fallback_owner)
                    for ow in owners:
                        by_tenant.setdefault(ow, set()).add(gid)
                for ow, gids in by_tenant.items():
                    self.consensus.enqueue_privacy_purge(
                        origin_tenant=ow,
                        origin_sb_ids=sorted(gids),
                        is_whole_tenant=False,
                    )

        def _drain() -> None:
            self.consensus.drain_purge_outbox()

        svc.set_privacy_cascade_hooks(
            pre_commit_purge_hook=_pre_purge,
            post_commit_purge_drain=_drain,
            pre_commit_forgets_hook=_pre_forgets,
            post_commit_forgets_drain=_drain,
        )

    def _create_tenant_service(self, user_id: str, db_path: Path) -> TrueSpanV41Service:
        from .service import TrueSpanV41Service

        tdir = db_path.parent
        existed = tdir.exists()
        tdir.mkdir(parents=True, exist_ok=True)
        if not existed:
            set_secure_permissions(tdir, is_dir=True)
        svc = TrueSpanV41Service(
            sqlite_path=db_path,
            compile_profile=self.default_compile_profile, scope_compile_profiles=self.scope_compile_profiles,
            encode_fn=self.encode_fn, encoder_id=self.encoder_id, vector_dim=self.vector_dim,
            compile_fn=self.compile_fn, compiler_model=self.compiler_model,
            add_fallback_mode=self.add_fallback_mode, sleep_llm_fn=self.sleep_llm_fn,
            sleep_llm_model=self.sleep_llm_model, offline_structural_sleep=self.offline_structural_sleep,
            span_dedup_enabled=self.span_dedup_enabled, canonical_facets=self.canonical_facets,
            max_open_frontier_spans=self.max_open_frontier_spans, max_spans_per_sb=self.max_spans_per_sb,
            privacy=self.privacy, audit_ledger=None, tenant_isolation="per_user",
            decision_filter=self.decision_filter,
        )
        self._attach_privacy_cascade_hooks(svc, tenant_id=user_id)
        return svc

    def _collect_evictions_locked(self) -> list[tuple[_TenantSlot, threading.Event]]:
        """Collect LRU idle slots (`active_leases == 0`) exceeding ``max_loaded_tenants``.

        Caller MUST hold ``self._guard``.
        """
        to_close: list[tuple[_TenantSlot, threading.Event]] = []
        if len(self._slots) <= self.max_loaded_tenants:
            return to_close
        for uid in list(self._slots.keys()):
            if len(self._slots) <= self.max_loaded_tenants:
                break
            slot = self._slots[uid]
            if slot.active_leases == 0:
                self._slots.pop(uid)
                ev = threading.Event()
                self._closing_users[uid] = ev
                self._eviction_count += 1
                to_close.append((slot, ev))
        return to_close

    @staticmethod
    def _merge_telemetry_into(target: dict[str, Any], source: Mapping[str, Any]) -> None:
        for key in (
            "total_adds",
            "idempotent_hits",
            "span_dedup_hits",
            "span_dedup_partial_hits",
            "deduped_spans_total",
            "body_inline_zero_llm",
            "body_inline_repaired_zero_llm",
            "compiler_fallback",
            "override",
            "compiler_llm_calls",
        ):
            target[key] = int(target.get(key, 0)) + int(source.get(key, 0))
        dst_reasons: dict[str, int] = target["fallback_reasons"]
        for reason, cnt in (source.get("fallback_reasons") or {}).items():
            dst_reasons[str(reason)] = int(dst_reasons.get(str(reason), 0)) + int(cnt)

    def _finalize_closed_slots(self, to_close: Sequence[tuple[_TenantSlot, threading.Event]]) -> None:
        for slot, ev in to_close:
            snap = slot.service.proposal_telemetry()
            try:
                slot.service.close()
            finally:
                with self._guard:
                    self._merge_telemetry_into(self._evicted_proposal_telemetry, snap)
                    self._closing_users.pop(slot.user_id, None)
                ev.set()

    def _acquire_slot(self, user_id: str) -> _TenantSlot:
        uid = user_id.strip()
        if not uid:
            raise InvalidRequest("user_id must be a nonempty string")

        while True:
            with self._guard:
                if self._closed:
                    raise RuntimeError("TenantTrueSpanPool is closed")
                closing_ev = self._closing_users.get(uid)
                if closing_ev is None:
                    existing = self._slots.get(uid)
                    if existing is not None:
                        existing.active_leases += 1
                        existing.last_used = time.monotonic()
                        self._slots.move_to_end(uid)
                        return existing
                    init_lock = self._init_locks.setdefault(uid, threading.Lock())
                else:
                    init_lock = None

            if closing_ev is not None:
                closing_ev.wait()
                continue

            assert init_lock is not None
            with init_lock:
                with self._guard:
                    if self._closed:
                        raise RuntimeError("TenantTrueSpanPool is closed")
                    closing_ev2 = self._closing_users.get(uid)
                    if closing_ev2 is None:
                        existing2 = self._slots.get(uid)
                        if existing2 is not None:
                            existing2.active_leases += 1
                            existing2.last_used = time.monotonic()
                            self._slots.move_to_end(uid)
                            return existing2
                if closing_ev2 is not None:
                    closing_ev2.wait()
                    continue

                db_path = tenant_sqlite_path(self.data_dir, uid)
                svc = self._create_tenant_service(uid, db_path)
                slot = _TenantSlot(
                    user_id=uid,
                    db_path=db_path,
                    service=svc,
                    active_leases=1,
                    last_used=time.monotonic(),
                )
                to_close: list[tuple[_TenantSlot, threading.Event]] = []
                with self._guard:
                    if self._closed:
                        abort_close = True
                    else:
                        abort_close = False
                        self._slots[uid] = slot
                        self._slots.move_to_end(uid)
                        to_close = self._collect_evictions_locked()
                if abort_close:
                    svc.close()
                    raise RuntimeError("TenantTrueSpanPool is closed")
                if to_close:
                    self._finalize_closed_slots(to_close)
                return slot

    def _release_slot(self, slot: _TenantSlot) -> None:
        to_close: list[tuple[_TenantSlot, threading.Event]] = []
        with self._guard:
            slot.active_leases = max(0, slot.active_leases - 1)
            slot.last_used = time.monotonic()
            to_close = self._collect_evictions_locked()
        if to_close:
            self._finalize_closed_slots(to_close)

    @contextmanager
    def lease(self, user_id: str) -> Iterator[TrueSpanV41Service]:
        """Acquire a lease-protected tenant ``TrueSpanV41Service`` (immune to LRU eviction while held)."""
        if self.tenant_isolation == "shared":
            assert self._shared_service is not None
            yield self._shared_service
            return
        slot = self._acquire_slot(user_id)
        try:
            yield slot.service
        finally:
            self._release_slot(slot)

    def _tenant_exists(self, user_id: str) -> bool:
        uid = user_id.strip()
        with self._guard:
            if uid in self._slots:
                return True
        return tenant_sqlite_path(self.data_dir, uid).is_file()

    def _unload_and_remove_tenant_if_idle(self, user_id: str) -> bool:
        uid = user_id.strip()
        ev: threading.Event | None = None
        slot: _TenantSlot | None = None
        with self._guard:
            existing = self._slots.get(uid)
            if existing is not None:
                if existing.active_leases > 0:
                    return False
                slot = self._slots.pop(uid)
                ev = threading.Event()
                self._closing_users[uid] = ev
        try:
            if slot is not None:
                snap = slot.service.proposal_telemetry()
                slot.service.close()
                with self._guard:
                    self._merge_telemetry_into(self._evicted_proposal_telemetry, snap)
            db_path = tenant_sqlite_path(self.data_dir, uid)
            for suffix in ("", "-wal", "-shm"):
                p = Path(str(db_path) + suffix)
                if p.exists():
                    try:
                        p.unlink()
                    except OSError:
                        pass
            tdir = db_path.parent
            if tdir.is_dir():
                try:
                    tdir.rmdir()
                except OSError:
                    pass
            return True
        finally:
            if ev is not None:
                with self._guard:
                    self._closing_users.pop(uid, None)
                ev.set()

    def loaded_tenant_ids(self) -> list[str]:
        with self._guard:
            return list(self._slots.keys())

    def add(self, payload: Mapping[str, Any], *, defer_compile: bool = False) -> dict[str, Any]:
        if not isinstance(payload, Mapping):
            raise InvalidRequest("JSON object required")
        if self.tenant_isolation == "shared":
            assert self._shared_service is not None
            return self._shared_service.add(payload, defer_compile=defer_compile)

        uid = extract_tenant_id(payload, tenant_isolation="per_user")
        # Run pre-persistence ingest gate BEFORE creating any tenant DB directory/file
        scrubbed = scrub_ingest_payload(
            payload,
            ingest_mode=self.privacy.ingest_mode,
            reject_on_secret=self.privacy.reject_on_secret,
        )
        scrubbed["user_id"] = uid
        with self.lease(uid) as svc:
            return svc.add(scrubbed, defer_compile=defer_compile, _already_scrubbed=True)

    def _is_source_sb_live(
        self,
        origin_tenant: str,
        origin_sb_id: str,
        allowed_scopes: Sequence[str] | None = None,
    ) -> bool:
        if self.tenant_isolation == "shared":
            assert self._shared_service is not None
            return self._shared_service.is_sb_live(
                origin_sb_id,
                expected_user_id=origin_tenant,
                allowed_scopes=allowed_scopes,
            )
        if not self._tenant_exists(origin_tenant):
            return False
        with self.lease(origin_tenant) as svc:
            return svc.is_sb_live(
                origin_sb_id,
                expected_user_id=origin_tenant,
                allowed_scopes=allowed_scopes,
            )

    def consensus_observe(
        self, payload: Mapping[str, Any], *, principal: Principal | None = None
    ) -> dict[str, Any]:
        return self.consensus.observe(
            payload,
            principal=principal,
            source_liveness_checker=self._is_source_sb_live,
        )

    def consensus_resolve(
        self, payload: Mapping[str, Any], *, principal: Principal | None = None
    ) -> dict[str, Any]:
        return self.consensus.resolve(
            payload,
            principal=principal,
            source_liveness_checker=self._is_source_sb_live,
        )

    def consensus_alias(
        self, payload: Mapping[str, Any], *, principal: Principal | None = None
    ) -> dict[str, Any]:
        return self.consensus.alias(payload, principal=principal)

    def consensus_view(
        self,
        payload: Mapping[str, Any],
        *,
        principal: Principal | None = None,
        enforced_read_tier: str | None = None,
    ) -> dict[str, Any]:
        return self.consensus.view(
            payload, principal=principal, enforced_read_tier=enforced_read_tier
        )

    def _attach_consensus_overlay(
        self,
        res: dict[str, Any],
        payload: Mapping[str, Any],
        *,
        target_user_id: str | None,
        principal: Principal | None,
        enforced_read_tier: str | None,
    ) -> dict[str, Any]:
        overlay = self.consensus.build_search_overlay(
            payload,
            target_user_id=target_user_id,
            principal=principal,
            enforced_read_tier=enforced_read_tier,
        )
        if overlay is not None:
            res = dict(res)
            res["consensus_view"] = overlay
        return res

    def search(
        self,
        payload: Mapping[str, Any],
        *,
        enforced_read_tier: str | None = None,
        options: Sequence[str] | None = None,
        principal: Principal | None = None,
    ) -> dict[str, Any]:
        if not isinstance(payload, Mapping):
            raise InvalidRequest("JSON object required")
        if self.tenant_isolation == "shared":
            assert self._shared_service is not None
            uid = extract_tenant_id(payload, tenant_isolation="shared")
            res = self._shared_service.search(
                payload, enforced_read_tier=enforced_read_tier, options=options
            )
            return self._attach_consensus_overlay(
                res,
                payload,
                target_user_id=uid,
                principal=principal,
                enforced_read_tier=enforced_read_tier,
            )

        uid = extract_tenant_id(payload, tenant_isolation="per_user")
        has_time_window = bool(
            (isinstance(payload.get("time_from"), str) and payload["time_from"].strip())
            or (isinstance(payload.get("time_to"), str) and payload["time_to"].strip())
        )
        query = payload.get("query")
        if not has_time_window and (not isinstance(query, str) or not query.strip()):
            raise InvalidRequest("query must be a nonempty string")
        if has_time_window and query is not None and not isinstance(query, str):
            raise InvalidRequest("query must be a string")

        if not self._tenant_exists(uid):
            preset = str(payload.get("preset") or "v4.1_interactive").strip()
            empty: dict[str, Any] = {
                "engine_mode": "truespan_v41",
                "preset": preset,
                "as_of": payload.get("as_of"),
                "summaries": [],
                "spans": [],
                "conflict_pairs": [],
                "data": [],
            }
            is_abstract_only = (enforced_read_tier == "abstract_only") or bool(
                payload.get("disallow_raw_spans", False)
            )
            if is_abstract_only:
                empty = project_search_abstract_only(empty)
                return self._attach_consensus_overlay(
                    empty,
                    payload,
                    target_user_id=uid,
                    principal=principal,
                    enforced_read_tier="abstract_only",
                )
            if payload.get("include_proposal_context") or payload.get("include_frontier"):
                from .body_proposal import (
                    build_body_piggyback_instruction,
                    split_body_piggyback_instruction,
                )

                req_prof = payload.get("compile_profile")
                eff_prof = (
                    req_prof.strip().lower()
                    if isinstance(req_prof, str) and req_prof.strip()
                    else self.default_compile_profile
                )
                engine_prof = "work" if eff_prof == "work" else "companion"
                instruction = build_body_piggyback_instruction(
                    engine_prof,
                    (),
                    (),
                    canonical_facets=self.canonical_facets,
                )
                static_prefix, dynamic_tail = split_body_piggyback_instruction(instruction)
                empty.update(
                    {
                        "open_frontier": [],
                        "wakeup_candidates": [],
                        "canonical_facets": list(self.canonical_facets),
                        "next_msg_idx": 1,
                        "body_piggyback_instruction": instruction,
                        "body_piggyback_static_prefix": static_prefix,
                        "body_piggyback_dynamic_tail": dynamic_tail,
                    }
                )
            return self._attach_consensus_overlay(
                empty,
                payload,
                target_user_id=uid,
                principal=principal,
                enforced_read_tier=enforced_read_tier,
            )

        with self.lease(uid) as svc:
            res = svc.search(payload, enforced_read_tier=enforced_read_tier, options=options)
        return self._attach_consensus_overlay(
            res,
            payload,
            target_user_id=uid,
            principal=principal,
            enforced_read_tier=enforced_read_tier,
        )

    def _dispatch_tenant_call(
        self,
        call_fn: Callable[[TrueSpanV41Service, Any], dict[str, Any]],
        payload: Mapping[str, Any] | None,
        *,
        require_mapping: bool = True,
        precheck_fn: Callable[[Mapping[str, Any]], Any] | None = None,
        empty_fn: Callable[[str, Mapping[str, Any]], dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        if require_mapping and not isinstance(payload, Mapping):
            raise InvalidRequest("JSON object required")
        req = payload if isinstance(payload, Mapping) else {}
        if precheck_fn is not None:
            precheck_fn(req)
        if self.tenant_isolation == "shared":
            assert self._shared_service is not None
            return call_fn(self._shared_service, payload)
        uid = extract_tenant_id(req, tenant_isolation="per_user")
        if empty_fn is not None and not self._tenant_exists(uid):
            return empty_fn(uid, req)
        with self.lease(uid) as svc:
            return call_fn(svc, payload if require_mapping else req)

    def prepare_turn_context(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self._dispatch_tenant_call(lambda svc, r: svc.prepare_turn_context(r), payload)

    def proposal_telemetry(self) -> dict[str, Any]:
        if self.tenant_isolation == "shared":
            assert self._shared_service is not None
            return self._shared_service.proposal_telemetry()
        with self._guard:
            agg: dict[str, Any] = {
                "total_adds": int(self._evicted_proposal_telemetry["total_adds"]),
                "idempotent_hits": int(self._evicted_proposal_telemetry["idempotent_hits"]),
                "span_dedup_hits": int(self._evicted_proposal_telemetry["span_dedup_hits"]),
                "span_dedup_partial_hits": int(
                    self._evicted_proposal_telemetry["span_dedup_partial_hits"]
                ),
                "deduped_spans_total": int(
                    self._evicted_proposal_telemetry["deduped_spans_total"]
                ),
                "body_inline_zero_llm": int(
                    self._evicted_proposal_telemetry["body_inline_zero_llm"]
                ),
                "body_inline_repaired_zero_llm": int(
                    self._evicted_proposal_telemetry["body_inline_repaired_zero_llm"]
                ),
                "compiler_fallback": int(self._evicted_proposal_telemetry["compiler_fallback"]),
                "override": int(self._evicted_proposal_telemetry["override"]),
                "compiler_llm_calls": int(self._evicted_proposal_telemetry["compiler_llm_calls"]),
                "fallback_reasons": dict(self._evicted_proposal_telemetry["fallback_reasons"]),
            }
            slots = list(self._slots.values())
        for slot in slots:
            self._merge_telemetry_into(agg, slot.service.proposal_telemetry())
        non_idem = max(
            0,
            int(agg["body_inline_zero_llm"])
            + int(agg["body_inline_repaired_zero_llm"])
            + int(agg["compiler_fallback"]),
        )
        zero_llm_hits = int(agg["body_inline_zero_llm"]) + int(
            agg["body_inline_repaired_zero_llm"]
        )
        agg["zero_llm_fast_path_rate"] = (
            round(zero_llm_hits / non_idem, 4) if non_idem > 0 else 0.0
        )
        return agg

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

    @staticmethod
    def _require_wake_id(req: Mapping[str, Any], *, check_ttl: bool = False) -> None:
        wake_id = req.get("wake_id")
        if not isinstance(wake_id, str) or not wake_id.strip():
            raise InvalidRequest("wake_id must be a nonempty string")
        if check_ttl:
            raw_ttl = req.get("lease_ttl_minutes", 30)
            if isinstance(raw_ttl, bool) or not isinstance(raw_ttl, int) or raw_ttl < 1:
                raise InvalidRequest("lease_ttl_minutes must be a positive integer")

    @staticmethod
    def _empty_wake_settlement() -> dict[str, Any]:
        return {
            "ok": True,
            "consumed": False,
            "valid": False,
            "invalidated_by_support": False,
            "material_id": None,
            "status": None,
            "reason": "tenant_not_found",
        }

    def reserve_inspiration(self, payload: Mapping[str, Any], *, enforced_read_tier: str | None = None) -> dict[str, Any]:
        return self._dispatch_tenant_call(
            lambda svc, r: svc.reserve_inspiration(r, enforced_read_tier=enforced_read_tier), payload,
            precheck_fn=lambda r: (self._enforce_inspiration_access(r, enforced_read_tier=enforced_read_tier), self._require_wake_id(r, check_ttl=True)),
            empty_fn=lambda _u, _r: {"ok": True, "material": None},
        )

    def consume_inspiration(self, payload: Mapping[str, Any], *, enforced_read_tier: str | None = None) -> dict[str, Any]:
        return self._dispatch_tenant_call(
            lambda svc, r: svc.consume_inspiration(r, enforced_read_tier=enforced_read_tier), payload,
            precheck_fn=lambda r: (self._enforce_inspiration_access(r, enforced_read_tier=enforced_read_tier), self._require_wake_id(r)),
            empty_fn=lambda _u, _r: self._empty_wake_settlement(),
        )

    def release_inspiration(self, payload: Mapping[str, Any], *, enforced_read_tier: str | None = None) -> dict[str, Any]:
        return self._dispatch_tenant_call(
            lambda svc, r: svc.release_inspiration(r, enforced_read_tier=enforced_read_tier), payload,
            precheck_fn=lambda r: (self._enforce_inspiration_access(r, enforced_read_tier=enforced_read_tier), self._require_wake_id(r)),
            empty_fn=lambda _u, _r: self._empty_wake_settlement(),
        )

    def dismiss_inspiration(self, payload: Mapping[str, Any], *, enforced_read_tier: str | None = None) -> dict[str, Any]:
        def _check(r: Mapping[str, Any]) -> None:
            self._enforce_inspiration_access(r, enforced_read_tier=enforced_read_tier)
            if not isinstance(r.get("material_id"), str) or not str(r.get("material_id")).strip():
                raise InvalidRequest("material_id must be a nonempty string")

        return self._dispatch_tenant_call(
            lambda svc, r: svc.dismiss_inspiration(r, enforced_read_tier=enforced_read_tier), payload,
            precheck_fn=_check, empty_fn=lambda _u, _r: {"ok": True, "dismissed": False, "pair_sig": None},
        )

    def reopen_inspiration_rejection(self, payload: Mapping[str, Any], *, enforced_read_tier: str | None = None) -> dict[str, Any]:
        def _check(r: Mapping[str, Any]) -> None:
            self._enforce_inspiration_access(r, enforced_read_tier=enforced_read_tier)
            if not isinstance(r.get("rejection_id"), str) or not str(r.get("rejection_id")).strip():
                raise InvalidRequest("rejection_id must be a nonempty string")

        return self._dispatch_tenant_call(
            lambda svc, r: svc.reopen_inspiration_rejection(r, enforced_read_tier=enforced_read_tier), payload,
            precheck_fn=_check, empty_fn=lambda _u, r: {"ok": True, "reopened": False, "rejection_id": str(r.get("rejection_id") or "")},
        )

    def retract_derivation(self, payload: Mapping[str, Any], *, enforced_read_tier: str | None = None) -> dict[str, Any]:
        return self._dispatch_tenant_call(
            lambda svc, r: svc.retract_derivation(r, enforced_read_tier=enforced_read_tier), payload,
            precheck_fn=lambda r: self._enforce_inspiration_access(r, enforced_read_tier=enforced_read_tier),
            empty_fn=lambda _u, _r: {"ok": True, "retracted": False, "effective_baseline_after": None},
        )

    def reopen_derivation(self, payload: Mapping[str, Any], *, enforced_read_tier: str | None = None) -> dict[str, Any]:
        return self._dispatch_tenant_call(
            lambda svc, r: svc.reopen_derivation(r, enforced_read_tier=enforced_read_tier), payload,
            precheck_fn=lambda r: self._enforce_inspiration_access(r, enforced_read_tier=enforced_read_tier),
            empty_fn=lambda _u, r: {"ok": True, "reopened": False, "rejection_id": str(r.get("rejection_id") or "")},
        )

    def cognition_history(self, payload: Mapping[str, Any], *, enforced_read_tier: str | None = None) -> dict[str, Any]:
        return self._dispatch_tenant_call(
            lambda svc, r: svc.cognition_history(r, enforced_read_tier=enforced_read_tier), payload,
            empty_fn=lambda _u, _r: {"ok": True, "as_of": None, "compiled_cognition": [], "histories": {}, "cognition_drafts": [], "rejections": []},
        )

    def commit_cognition(self, payload: Mapping[str, Any], *, enforced_read_tier: str | None = None) -> dict[str, Any]:
        return self._dispatch_tenant_call(
            lambda svc, r: svc.commit_cognition(r, enforced_read_tier=enforced_read_tier), payload,
            precheck_fn=lambda r: self._enforce_inspiration_access(r, enforced_read_tier=enforced_read_tier),
            empty_fn=lambda _u, _r: {"ok": True, "promoted": False, "reason": "tenant_not_found"},
        )

    def sleep(self, payload: Mapping[str, Any] | None = None) -> dict[str, Any]:
        if self.tenant_isolation == "shared":
            assert self._shared_service is not None
            return self._shared_service.sleep(payload)

        req = payload if isinstance(payload, Mapping) else {}
        uid = extract_tenant_id(req, tenant_isolation="per_user")
        discover_insp = bool(req.get("discover_inspirations", False))
        insp_mode_raw = str(req.get("inspiration_mode") or "dream").strip().lower()
        if discover_insp and insp_mode_raw not in ("introspective", "daydream", "dream"):
            raise InvalidRequest(
                f"Unsupported inspiration_mode {insp_mode_raw!r}; expected 'introspective', 'daydream', or 'dream'"
            )
        if not self._tenant_exists(uid):
            empty_sleep: dict[str, Any] = {
                "status": "ok", "healthy": True, "engine_mode": "truespan_v41", "user_id": uid,
                "integrity": {
                    "leaked_active_bindings": 0, "oversized_atomic_sbs": 0, "illegal_self_loops": 0,
                    "updates_contradicts_collision": 0, "corrupted_vector_blobs": 0,
                },
                "consolidation": {
                    "consolidated_from_sb_idx": 0, "consolidated_to_sb_idx": 0, "facets_snapped": 0,
                    "off_diagonal_bitemporal_blocks": 0, "mature_lines": 0, "uncovered_cross_session_drift_pairs": [],
                },
                "store_stats": {"spans": 0, "blocks": 0, "active_blocks": 0, "sealed_spans": 0, "noop_spans": 0},
            }
            if discover_insp:
                empty_sleep["inspiration_report"] = {"mode": insp_mode_raw, "new_active_sbs": 0, "discovered_materials": 0, "pending_materials": 0}
            if insp_mode_raw == "introspective" and (discover_insp or bool(req.get("run_introspection", False))):
                empty_sleep["introspection_report"] = {"mode": "introspective", "non_factual_only": True, "canonical_writes": 0, "inspiration_pool_writes": 0, "baseline_writes": 0, "created_count": 0, "open_reflections_total": 0, "created_reflections": []}
            return empty_sleep
        with self.lease(uid) as svc:
            return svc.sleep(req)

    def sleep_prepare(self, payload: Mapping[str, Any] | None = None) -> dict[str, Any]:
        return self._dispatch_tenant_call(
            lambda svc, r: svc.sleep_prepare(r),
            payload,
            require_mapping=False,
            empty_fn=lambda uid, _r: {
                "ok": True,
                "stage": "done",
                "healthy": True,
                "user_id": uid,
                "tasks": [],
            },
        )

    def sleep_commit(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        def _missing(uid: str, _r: Mapping[str, Any]) -> dict[str, Any]:
            raise InvalidRequest(f"Unknown tenant for sleep_commit: {uid!r}")

        return self._dispatch_tenant_call(lambda svc, r: svc.sleep_commit(r), payload, empty_fn=_missing)

    def purge(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, Mapping):
            raise InvalidRequest("JSON object required")
        if self.tenant_isolation == "shared":
            assert self._shared_service is not None
            return self._shared_service.purge(payload)

        uid = extract_tenant_id(payload, tenant_isolation="per_user")
        is_whole_tenant = (
            payload.get("scope") is None
            and payload.get("session_id") is None
            and payload.get("msg_ids") is None
            and payload.get("span_ids") is None
        )
        if not self._tenant_exists(uid):
            if is_whole_tenant:
                self.consensus.enqueue_privacy_purge(origin_tenant=uid, is_whole_tenant=True)
                self.consensus.drain_purge_outbox()
            return {
                "status": "ok",
                "user_id": uid,
                "purged_spans": 0,
                "purged_sbs": 0,
                "trimmed_sbs": 0,
            }

        with self.lease(uid) as svc:
            res = svc.purge({**dict(payload), "user_id": uid})
            is_empty = len(svc.runtime.store.spans) == 0 and len(svc.runtime.store.blocks) == 0

        if is_whole_tenant and is_empty:
            self._unload_and_remove_tenant_if_idle(uid)
        return res

    def _count_disk_tenants(self) -> int:
        tenants_root = self.data_dir / "tenants"
        if not tenants_root.is_dir():
            return 0
        count = 0
        for entry in tenants_root.iterdir():
            if entry.is_dir() and (entry / "truespan_v41.sqlite").is_file():
                count += 1
        return count

    def health(self) -> dict[str, Any]:
        from .storage_sqlite import SCHEMA_VERSION

        if self.tenant_isolation == "shared":
            assert self._shared_service is not None
            body = self._shared_service.health()
            body["tenant_isolation"] = "shared"
            if self.audit is not None:
                body["audit"] = self.audit.health_summary()
            body["consensus"] = self.consensus.health_summary()
            return body

        with self._guard:
            loaded = len(self._slots)
            evictions = self._eviction_count
        prop_telem = self.proposal_telemetry()
        body = {
            "status": "ok",
            "healthy": True,
            "engine_mode": "truespan_v41",
            "schema_version": SCHEMA_VERSION,
            "tenant_isolation": "per_user",
            "max_loaded_tenants": self.max_loaded_tenants,
            "loaded_tenants": loaded,
            "tenants": self._count_disk_tenants(),
            "evictions": evictions,
            "encoder_id": self.encoder_id,
            "vector_dim": self.vector_dim,
            "compiler_configured": self.compile_fn is not None,
            "compiler_model": self.compiler_model,
            "add_fallback_mode": self.add_fallback_mode,
            "span_dedup_enabled": self.span_dedup_enabled,
            "sleep_llm_configured": self.sleep_llm_fn is not None,
            "sleep_llm_model": self.sleep_llm_model,
            "compile_profile": self.default_compile_profile,
            "scope_compile_profiles": dict(self.scope_compile_profiles),
            "proposal_telemetry": prop_telem,
            "telemetry": {
                "inline_proposal": build_inline_proposal_telemetry(prop_telem),
            },
        }
        if self.audit is not None:
            body["audit"] = self.audit.health_summary()
        body["consensus"] = self.consensus.health_summary()
        return body

    def close(self) -> None:
        if self.tenant_isolation == "shared":
            if self._shared_service is not None:
                self._shared_service.close()
            self.consensus.close()
            if self._owns_audit and self.audit is not None:
                self.audit.close()
            return

        with self._guard:
            self._closed = True
            slots = list(self._slots.values())
            self._slots.clear()
        for slot in slots:
            slot.service.close()
        self.consensus.close()
        if self._owns_audit and self.audit is not None:
            self.audit.close()

    def session_search(
        self, payload: Mapping[str, Any], *, enforced_read_tier: str | None = None
    ) -> dict[str, Any]:
        """Multi-tenant router for POST /v1/memory/session_search (zero-LLM raw-span recall)."""
        from .session_search import empty_session_search_response, parse_session_search_params

        params = parse_session_search_params(payload, enforced_read_tier=enforced_read_tier)
        return self._dispatch_tenant_call(
            lambda svc, r: svc.session_search(r, enforced_read_tier=enforced_read_tier),
            payload,
            empty_fn=lambda _u, _r: empty_session_search_response(params),
        )

    def export_timeline(
        self, payload: Mapping[str, Any], *, enforced_read_tier: str | None = None
    ) -> dict[str, Any]:
        """Multi-tenant router for POST /v1/memory/export_timeline (zero-LLM structured timeline export)."""
        from .timeline_export import empty_timeline_export_response

        return self._dispatch_tenant_call(
            lambda svc, r: svc.export_timeline(r, enforced_read_tier=enforced_read_tier),
            payload,
            empty_fn=lambda uid, req: empty_timeline_export_response(
                uid, req, enforced_read_tier=enforced_read_tier
            ),
        )

    def tree_mount(self, payload: Mapping[str, Any], *, enforced_read_tier: str | None = None) -> dict[str, Any]:
        from .tree_mount import TreeMountRequest, empty_tree_mount_response
        parsed_req = TreeMountRequest.from_payload(payload, enforced_read_tier=enforced_read_tier)
        return self._dispatch_tenant_call(
            lambda svc, r: svc.tree_mount(r, enforced_read_tier=enforced_read_tier),
            payload, empty_fn=lambda _u, _r: empty_tree_mount_response(parsed_req),
        )

    def epistemic_snapshot(self, payload: Mapping[str, Any] | None = None) -> dict[str, Any]:
        return self._dispatch_tenant_call(lambda svc, r: svc.epistemic_snapshot(r), payload, require_mapping=False, empty_fn=lambda _u, _r: {"ok": True, "counts": {"day": 0, "past": 0, "confirmed_fact": 0, "retracted": 0}, "blocks": [], "evolution_edges": []})

    def splice_late_arrival(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self._dispatch_tenant_call(lambda svc, r: svc.splice_late_arrival(r), payload, empty_fn=lambda _u, _r: {"ok": False, "spliced": False, "reason": "unknown_tenant"})

    def project_local_line(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self._dispatch_tenant_call(lambda svc, r: svc.project_local_line(r), payload, empty_fn=lambda _u, _r: {"ok": True, "seed_sb_ids": [], "node_ids": [], "hop_distances": {}, "edges": [], "omitted_ancestor_count": 0, "omitted_descendant_count": 0, "truncated": False})

    def active_threads(self, payload: Mapping[str, Any] | None = None) -> dict[str, Any]:
        return self._dispatch_tenant_call(lambda svc, r: svc.active_threads(r), payload, require_mapping=False, empty_fn=lambda _u, _r: {"ok": True, "active_count": 0, "dormant_count": 0, "settled_count": 0, "expired_unconfirmed_count": 0, "active_threads": [], "dormant_threads": [], "settled_sb_ids": [], "expired_unconfirmed_sb_ids": []})

    def metabolism_audit(self, payload: Mapping[str, Any] | None = None) -> dict[str, Any]:
        return self._dispatch_tenant_call(lambda svc, r: svc.metabolism_audit(r), payload, require_mapping=False, empty_fn=lambda _u, _r: {"ok": True, "standing_decay": {"warm_count": 0, "cold_count": 0, "warm": [], "cold": []}, "noop_rescan": {"scanned_noop_user_spans": 0, "created_count": 0, "open_total": 0, "canonical_writes": 0}, "provenance": {"total_tracked": 0, "provisional_count": 0, "promoted_count": 0, "rejected_count": 0, "records": []}})

    def promote_provisional_sb(self, payload: Mapping[str, Any], *, enforced_read_tier: str | None = None) -> dict[str, Any]:
        return self._dispatch_tenant_call(lambda svc, r: svc.promote_provisional_sb(r, enforced_read_tier=enforced_read_tier), payload, empty_fn=lambda _u, _r: {"ok": False, "updated": False, "reason": "unknown_tenant"})
