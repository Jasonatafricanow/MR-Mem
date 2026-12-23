"""Multi-pool Defeasible Consensus Manager, strict lane-split ACL enforcement & search overlay."""

from __future__ import annotations

import json
import os
import threading
import uuid
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .consensus_store import (
    DEFAULT_BOUNDED_DECAY_HOURS,
    DEFAULT_COOLDOWN_SECONDS,
    DEFAULT_MIN_RECURRENCE_SECONDS,
    ConsensusPurgeLedger,
    SQLiteConsensusStore,
    consensus_sqlite_path,
    normalize_pool_id,
    now_utc_ms,
    resolve_lane,
)
from .security import (
    ForbiddenRequest,
    InvalidRequest,
    Principal,
    match_scope,
    match_user_id,
    scrub_abstract_only_text,
    set_secure_permissions,
)

DEFAULT_CONSENSUS_MAX_CHARS: int = 2400
DEFAULT_CONSENSUS_MAX_STEADY: int = 12
DEFAULT_CONSENSUS_MAX_BOUNDED: int = 8


def _parse_int_opt(raw: Any, *, name: str, default: int, minimum: int = 0) -> int:
    if raw is None:
        return default
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise InvalidRequest(f"{name} must be an integer >= {minimum}")
    if raw < minimum:
        raise InvalidRequest(f"{name} must be >= {minimum}")
    return raw


def match_consensus_pool(target_pool_id: str | None, allowed_pools: Sequence[str]) -> bool:
    if not isinstance(target_pool_id, str) or not target_pool_id.strip():
        return False
    tp = target_pool_id.strip()
    if "*" in allowed_pools:
        return True
    for pat in allowed_pools:
        p = str(pat).strip()
        if p == "*" or p == tp:
            return True
        if p.endswith("*") and len(p) > 1 and tp.startswith(p[:-1]):
            return True
    return False


def parse_consensus_bindings(raw: str | Mapping[str, Any] | None) -> dict[str, tuple[str, ...]]:
    if raw is None:
        return {}
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return {}
        try:
            data = json.loads(s)
        except json.JSONDecodeError as exc:
            raise ValueError("MR_MEM_CONSENSUS_BINDINGS_JSON must be valid JSON") from exc
    elif isinstance(raw, Mapping):
        data = dict(raw)
    else:
        raise ValueError("consensus bindings must be a JSON string or mapping")

    if not isinstance(data, Mapping):
        raise ValueError("consensus bindings must be a JSON object mapping pattern -> [pool_ids]")
    out: dict[str, tuple[str, ...]] = {}
    for pat, pools in data.items():
        if not isinstance(pat, str) or not pat.strip():
            raise ValueError("consensus binding pattern must be a nonempty string")
        if not isinstance(pools, (list, tuple)) or not all(
            isinstance(p, str) and p.strip() for p in pools
        ):
            raise ValueError(f"consensus binding for {pat!r} must be a list of nonempty pool_ids")
        out[pat.strip()] = tuple(normalize_pool_id(p) for p in pools)
    return out


def derive_origin_channel(principal: Principal | None) -> str:
    """Strictly derive `origin_channel` server-side from the authenticated Principal."""
    if principal is None:
        return "agent_observed"
    explicit = getattr(principal, "consensus_channel", None)
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()
    if principal.kind in ("admin", "none") or "consensus.admin" in principal.capabilities:
        return "owner_explicit"
    return "agent_observed"


def scrub_consensus_view_abstract_only(view: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(view)
    for key in ("steady", "active_bounded"):
        clean_list: list[dict[str, Any]] = []
        for item in view.get(key) or ():
            if not isinstance(item, Mapping):
                continue
            c = dict(item)
            for tk in ("summary", "subject_label", "scope_constraint"):
                if isinstance(c.get(tk), str):
                    c[tk] = scrub_abstract_only_text(c[tk])
            c.pop("traces", None)
            clean_list.append(c)
        out[key] = clean_list
    return out


class ConsensusPoolManager:
    """Manages physically isolated consensus pools under `<data_dir>/commons/` and privacy purge cascade."""

    def __init__(
        self,
        *,
        data_dir: Path | str,
        bindings: Mapping[str, Sequence[str]] | str | None = None,
        personal_pool_prefixes: Sequence[str] = ("jason:", "personal:"),
        default_decay_hours: float = DEFAULT_BOUNDED_DECAY_HOURS,
        cooldown_seconds: float = DEFAULT_COOLDOWN_SECONDS,
        min_recurrence_seconds: float = DEFAULT_MIN_RECURRENCE_SECONDS,
        clock_fn: Callable[[], int] = now_utc_ms,
    ) -> None:
        self.data_dir = Path(data_dir).expanduser().resolve()
        self.commons_root = self.data_dir / "commons"
        existed = self.commons_root.exists()
        self.commons_root.mkdir(parents=True, exist_ok=True)
        if not existed:
            set_secure_permissions(self.commons_root, is_dir=True)

        self.bindings = parse_consensus_bindings(bindings)
        self.personal_pool_prefixes = tuple(str(p).strip() for p in personal_pool_prefixes if str(p).strip())
        self.default_decay_hours = float(default_decay_hours)
        self.cooldown_seconds = float(cooldown_seconds)
        self.min_recurrence_seconds = float(min_recurrence_seconds)
        self._clock_fn = clock_fn

        self._lock = threading.RLock()
        self._stores: dict[str, SQLiteConsensusStore] = {}
        self._closed = False
        self.purge_ledger = ConsensusPurgeLedger(self.data_dir / "consensus_purge_links.sqlite")
        self.drain_purge_outbox()

    @classmethod
    def from_env(
        cls,
        *,
        data_dir: Path | str,
        env: Mapping[str, str] | None = None,
        bindings: Mapping[str, Sequence[str]] | str | None = None,
        clock_fn: Callable[[], int] = now_utc_ms,
    ) -> ConsensusPoolManager:
        src = os.environ if env is None else env
        eff_bindings = bindings if bindings is not None else src.get("MR_MEM_CONSENSUS_BINDINGS_JSON")
        raw_decay = (src.get("MR_MEM_CONSENSUS_DEFAULT_DECAY_HOURS") or "").strip()
        decay_h = float(raw_decay) if raw_decay else DEFAULT_BOUNDED_DECAY_HOURS
        raw_cool = (src.get("MR_MEM_CONSENSUS_COOLDOWN_SECONDS") or "").strip()
        cool_s = float(raw_cool) if raw_cool else DEFAULT_COOLDOWN_SECONDS
        raw_rec = (src.get("MR_MEM_CONSENSUS_MIN_RECURRENCE_SECONDS") or "").strip()
        rec_s = float(raw_rec) if raw_rec else DEFAULT_MIN_RECURRENCE_SECONDS
        return cls(
            data_dir=data_dir,
            bindings=eff_bindings,
            default_decay_hours=decay_h,
            cooldown_seconds=cool_s,
            min_recurrence_seconds=rec_s,
            clock_fn=clock_fn,
        )

    def _pool_policy(self, pool_id: str) -> str:
        return "personal" if any(pool_id.startswith(pf) for pf in self.personal_pool_prefixes) else "engineering"

    def _pool_exists(self, pool_id: str) -> bool:
        pid = normalize_pool_id(pool_id)
        with self._lock:
            if pid in self._stores:
                return True
        return consensus_sqlite_path(self.data_dir, pid).is_file()

    def _get_or_open_store(self, pool_id: str) -> SQLiteConsensusStore:
        pid = normalize_pool_id(pool_id)
        with self._lock:
            if self._closed:
                raise RuntimeError("ConsensusPoolManager is closed")
            existing = self._stores.get(pid)
            if existing is not None:
                return existing
            store = SQLiteConsensusStore(
                pool_id=pid,
                db_path=consensus_sqlite_path(self.data_dir, pid),
                pool_policy=self._pool_policy(pid),
                default_decay_hours=self.default_decay_hours,
                cooldown_seconds=self.cooldown_seconds,
                min_recurrence_seconds=self.min_recurrence_seconds,
                clock_fn=self._clock_fn,
            )
            self._stores[pid] = store
            return store

    def _delete_traces_in_pool(self, pool_id: str, trace_ids: Sequence[str]) -> dict[str, Any]:
        if not self._pool_exists(pool_id):
            return {"deleted_traces": 0, "rebuilt_subjects": 0, "deleted_projections": 0}
        return self._get_or_open_store(pool_id).physical_delete_traces(trace_ids)

    def enqueue_privacy_purge(
        self, *, origin_tenant: str, origin_sb_ids: Sequence[str] = (), is_whole_tenant: bool = False
    ) -> str | None:
        return self.purge_ledger.enqueue_outbox(
            origin_tenant=origin_tenant, origin_sb_ids=origin_sb_ids, is_whole_tenant=is_whole_tenant
        )

    def drain_purge_outbox(self) -> dict[str, int]:
        return self.purge_ledger.drain_outbox(self._delete_traces_in_pool)

    def _drain_if_pending(self) -> None:
        if self.purge_ledger.has_pending:
            self.drain_purge_outbox()

    @staticmethod
    def _is_consensus_admin(principal: Principal | None) -> bool:
        """NEW-P0-3 fix: strictly require `kind in ('none','admin')` or `consensus.admin` (NEVER global legacy `admin`)."""
        if principal is None or principal.kind in ("none", "admin"):
            return True
        return "consensus.admin" in principal.capabilities

    @classmethod
    def _check_pool_access(
        cls, principal: Principal | None, pool_id: str, required_caps: Sequence[str]
    ) -> None:
        if principal is None or principal.kind == "none":
            return
        if cls._is_consensus_admin(principal):
            if principal.kind != "scoped" or match_consensus_pool(pool_id, principal.allowed_consensus_pools):
                return
            raise ForbiddenRequest(f"forbidden: principal not authorized for consensus pool {pool_id!r}")
        if not any(c in principal.capabilities for c in required_caps):
            raise ForbiddenRequest(f"forbidden: requires one of {list(required_caps)}")
        if principal.kind == "scoped" and not match_consensus_pool(pool_id, principal.allowed_consensus_pools):
            raise ForbiddenRequest(f"forbidden: principal not authorized for consensus pool {pool_id!r}")

    def _authorize_observe_lane_and_kind(
        self,
        *,
        pool_id: str,
        lane: str,
        cat: str,
        raw_kind: str,
        principal: Principal | None,
    ) -> None:
        if raw_kind == "retraction":
            raise InvalidRequest("use /v1/consensus/resolve for retraction")
        if lane in ("steady_fact", "steady_boundary"):
            self._check_pool_access(principal, pool_id, ("consensus.admin",))
            if not self._is_consensus_admin(principal):
                raise ForbiddenRequest("forbidden: steady facts and boundaries require consensus.admin")
            if raw_kind not in ("fact", "boundary", "state_change"):
                raise InvalidRequest(f"steady lane does not accept kind {raw_kind!r}")
            return
        self._check_pool_access(principal, pool_id, ("consensus.observe", "consensus.admin"))
        allowed_b = ("fact", "state_change") if cat == "trip_or_phase" else ("failure", "probe_ok")
        if raw_kind not in allowed_b:
            raise InvalidRequest(
                f"bounded {cat} observe accepts kind in {allowed_b}, got {raw_kind!r}"
            )

    @staticmethod
    def _validate_origin_provenance(
        orig_prov: Any,
        *,
        principal: Principal | None,
        caller_scopes: Sequence[str] | None,
        source_liveness_checker: Callable[[str, str, Sequence[str] | None], bool] | None,
    ) -> tuple[str | None, str | None]:
        if orig_prov is None:
            return None, None
        if not isinstance(orig_prov, Mapping):
            raise InvalidRequest("origin_provenance must be a JSON object")
        ot, osb = orig_prov.get("origin_tenant"), orig_prov.get("origin_sb_id")
        if not isinstance(ot, str) or not ot.strip() or not isinstance(osb, str) or not osb.strip():
            raise InvalidRequest("origin_provenance requires nonempty origin_tenant and origin_sb_id")
        orig_tenant, orig_sb_id = ot.strip(), osb.strip()
        if principal is not None and principal.kind == "scoped":
            if "memory.read" not in principal.capabilities or not match_user_id(
                orig_tenant, principal.user_ids
            ):
                raise ForbiddenRequest("forbidden: caller lacks memory.read on origin_tenant")
        if source_liveness_checker is not None and not source_liveness_checker(
            orig_tenant, orig_sb_id, caller_scopes
        ):
            raise InvalidRequest(
                f"origin_provenance rejected: {orig_tenant}/{orig_sb_id} is not live/authorized"
            )
        return orig_tenant, orig_sb_id

    def _record_trace_with_provenance(
        self,
        *,
        pool_id: str,
        payload: Mapping[str, Any],
        principal: Principal | None,
        source_liveness_checker: Callable[[str, str, Sequence[str] | None], bool] | None,
        trace_kwargs: Mapping[str, Any],
    ) -> dict[str, Any]:
        caller_scopes = (
            principal.allowed_scopes if (principal is not None and principal.kind == "scoped") else None
        )
        orig_tenant, orig_sb_id = self._validate_origin_provenance(
            payload.get("origin_provenance"),
            principal=principal,
            caller_scopes=caller_scopes,
            source_liveness_checker=source_liveness_checker,
        )

        pre_trace_id = f"tr_{uuid.uuid4().hex[:16]}"
        if orig_tenant and orig_sb_id:
            self.purge_ledger.record_link(
                origin_tenant=orig_tenant, origin_sb_id=orig_sb_id, pool_id=pool_id, trace_id=pre_trace_id
            )

        store = self._get_or_open_store(pool_id)
        try:
            res = store.record_trace(**dict(trace_kwargs), trace_id=pre_trace_id)
        except BaseException:
            if orig_tenant and orig_sb_id:
                self.purge_ledger.delete_link_by_trace(pool_id=pool_id, trace_id=pre_trace_id)
            raise

        if orig_tenant and orig_sb_id:
            self._finalize_origin_link(
                pool_id=pool_id,
                orig_tenant=orig_tenant,
                orig_sb_id=orig_sb_id,
                pre_trace_id=pre_trace_id,
                actual_tid=str(res["trace_id"]),
                caller_scopes=caller_scopes,
                source_liveness_checker=source_liveness_checker,
            )
        return res

    def observe(
        self,
        payload: Mapping[str, Any],
        *,
        principal: Principal | None = None,
        source_liveness_checker: Callable[[str, str, Sequence[str] | None], bool] | None = None,
        now_ms_override: int | None = None,
    ) -> dict[str, Any]:
        """Write a public trace with strict lane-split ACL, write-ahead purge link & H1 liveness."""
        if not isinstance(payload, Mapping):
            raise InvalidRequest("JSON object required")
        pool_id = normalize_pool_id(payload.get("pool_id"))
        lane, stab, cat = resolve_lane(
            lane=payload.get("lane"),
            stability_class=payload.get("stability_class"),
            category=payload.get("category"),
        )
        default_kind = (
            "boundary"
            if lane == "steady_boundary"
            else ("fact" if lane == "steady_fact" or cat == "trip_or_phase" else "failure")
        )
        raw_kind = str(payload.get("kind") or default_kind).strip().lower()
        self._authorize_observe_lane_and_kind(
            pool_id=pool_id, lane=lane, cat=cat, raw_kind=raw_kind, principal=principal
        )
        actor_id = principal.principal_id if principal is not None else "anonymous"
        return self._record_trace_with_provenance(
            pool_id=pool_id,
            payload=payload,
            principal=principal,
            source_liveness_checker=source_liveness_checker,
            trace_kwargs={
                "subject_key": payload.get("subject_key", ""),
                "lane": lane,
                "stability_class": stab,
                "category": cat,
                "kind": raw_kind,
                "summary": payload.get("summary"),
                "recorded_by_principal_id": actor_id,
                "origin_channel": derive_origin_channel(principal),
                "subject_label": str(payload.get("subject_label") or ""),
                "device_id": str(payload.get("device_id") or ""),
                "method_profile": payload.get("method_profile"),
                "scope_constraint": str(payload.get("scope_constraint") or ""),
                "outcome_code": str(payload.get("outcome_code") or ""),
                "observed_at": payload.get("observed_at"),
                "effective_from": payload.get("effective_from"),
                "expected_until": payload.get("expected_until"),
                "decay_hours": payload.get("decay_hours"),
                "idempotency_key": payload.get("idempotency_key"),
                "now_ms_override": now_ms_override,
            },
        )

    def _finalize_origin_link(
        self,
        *,
        pool_id: str,
        orig_tenant: str,
        orig_sb_id: str,
        pre_trace_id: str,
        actual_tid: str,
        caller_scopes: Sequence[str] | None,
        source_liveness_checker: Callable[[str, str, Sequence[str] | None], bool] | None,
    ) -> None:
        if actual_tid != pre_trace_id:
            self.purge_ledger.record_link(
                origin_tenant=orig_tenant, origin_sb_id=orig_sb_id, pool_id=pool_id, trace_id=actual_tid
            )
            self.purge_ledger.delete_link_by_trace(pool_id=pool_id, trace_id=pre_trace_id)
        if source_liveness_checker is not None and not source_liveness_checker(
            orig_tenant, orig_sb_id, caller_scopes
        ):
            self.enqueue_privacy_purge(origin_tenant=orig_tenant, origin_sb_ids=[orig_sb_id])
            self.drain_purge_outbox()
            raise InvalidRequest(
                f"origin_provenance invalidated concurrently during consensus write: {orig_tenant}/{orig_sb_id}"
            )

    def _infer_bounded_resolve_category(
        self, *, pool_id: str, payload: Mapping[str, Any], default_cat: str
    ) -> str:
        if payload.get("category") is not None or not self._pool_exists(pool_id):
            return default_cat
        existing = self._get_or_open_store(pool_id).get_lane_category(
            payload.get("subject_key", ""), "bounded"
        )
        return existing if existing in ("trip_or_phase", "incident") else default_cat

    def resolve(
        self,
        payload: Mapping[str, Any],
        *,
        principal: Principal | None = None,
        source_liveness_checker: Callable[[str, str, Sequence[str] | None], bool] | None = None,
        now_ms_override: int | None = None,
    ) -> dict[str, Any]:
        if not isinstance(payload, Mapping):
            raise InvalidRequest("JSON object required")
        pool_id = normalize_pool_id(payload.get("pool_id"))
        lane, stab, cat = resolve_lane(
            lane=payload.get("lane"),
            stability_class=payload.get("stability_class"),
            category=payload.get("category"),
        )
        evo = str(payload.get("evolution_kind") or "none").strip().lower()
        if evo not in ("none", "state_change", "correction_retraction"):
            raise InvalidRequest(f"invalid evolution_kind: {evo!r}")

        if lane in ("steady_fact", "steady_boundary"):
            self._check_pool_access(principal, pool_id, ("consensus.admin",))
            if not self._is_consensus_admin(principal):
                raise ForbiddenRequest("forbidden: mutating or retracting steady lanes requires consensus.admin")
        else:
            self._check_pool_access(principal, pool_id, ("consensus.resolve", "consensus.admin"))
            cat = self._infer_bounded_resolve_category(pool_id=pool_id, payload=payload, default_cat=cat)

        raw_kind = str(payload.get("kind") or "").strip().lower()
        if not raw_kind:
            raw_kind = (
                "retraction"
                if evo == "correction_retraction"
                else ("state_change" if evo == "state_change" else "recovery")
            )
        if raw_kind not in ("recovery", "state_change", "retraction"):
            raise InvalidRequest(f"invalid resolve kind: {raw_kind!r}")
        if lane in ("steady_fact", "steady_boundary") and raw_kind == "recovery":
            raise InvalidRequest("steady lanes require 'state_change' or 'retraction'")
        if lane == "bounded" and cat == "incident" and raw_kind == "state_change":
            raise InvalidRequest("bounded incident resolve accepts 'recovery' or 'retraction'")

        actor_id = principal.principal_id if principal is not None else "anonymous"
        return self._record_trace_with_provenance(
            pool_id=pool_id,
            payload=payload,
            principal=principal,
            source_liveness_checker=source_liveness_checker,
            trace_kwargs={
                "subject_key": payload.get("subject_key", ""),
                "lane": lane,
                "stability_class": stab,
                "category": cat,
                "kind": raw_kind,
                "summary": payload.get("summary") or payload.get("reason") or "resolved",
                "recorded_by_principal_id": actor_id,
                "origin_channel": derive_origin_channel(principal),
                "subject_label": str(payload.get("subject_label") or ""),
                "device_id": str(payload.get("device_id") or ""),
                "method_profile": payload.get("method_profile"),
                "scope_constraint": str(payload.get("scope_constraint") or ""),
                "outcome_code": str(payload.get("outcome_code") or ""),
                "observed_at": payload.get("observed_at"),
                "effective_from": payload.get("effective_from"),
                "expected_until": payload.get("expected_until"),
                "decay_hours": payload.get("decay_hours"),
                "target_trace_id": payload.get("target_trace_id"),
                "idempotency_key": payload.get("idempotency_key"),
                "rejection_reason": payload.get("reason"),
                "rejection_scope": payload.get("rejection_scope"),
                "rejection_support_signature": str(payload.get("support_signature") or ""),
                "now_ms_override": now_ms_override,
            },
        )

    def alias(
        self, payload: Mapping[str, Any], *, principal: Principal | None = None
    ) -> dict[str, Any]:
        if not isinstance(payload, Mapping):
            raise InvalidRequest("JSON object required")
        pool_id = normalize_pool_id(payload.get("pool_id"))
        self._check_pool_access(principal, pool_id, ("consensus.admin",))
        if not self._is_consensus_admin(principal):
            raise ForbiddenRequest("forbidden: /v1/consensus/alias requires consensus.admin")
        actor_id = principal.principal_id if principal is not None else "anonymous"
        return self._get_or_open_store(pool_id).add_alias(
            alias_key=payload.get("alias_key", ""),
            canonical_subject_key=payload.get("canonical_subject_key", ""),
            created_by=actor_id,
        )

    @staticmethod
    def _pack_consensus_view(
        *,
        pools: Sequence[str],
        ranked_items: Sequence[tuple[bool, int, dict[str, Any]]],
        max_chars: int,
        max_steady: int,
        max_bounded: int,
    ) -> dict[str, Any]:
        """Priority-tiered budget packing (NEW-P1-4 fix: prefix hits always packed before unrelated boundaries!)."""

        def _tier_key(entry: tuple[bool, int, dict[str, Any]]) -> tuple[int, int, str]:
            is_pf, q_hits, it = entry
            ln = str(it.get("lane") or "")
            if is_pf and ln == "steady_boundary":
                tier = 7
            elif is_pf and ln == "bounded":
                tier = 6
            elif is_pf:
                tier = 5
            elif q_hits > 0 and ln == "steady_boundary":
                tier = 4
            elif q_hits > 0 and ln == "bounded":
                tier = 3
            elif ln == "steady_boundary":
                tier = 2
            elif ln == "bounded":
                tier = 1
            else:
                tier = 0
            return (tier, q_hits, str(it.get("last_confirmed_at") or ""))

        ordered = sorted(ranked_items, key=_tier_key, reverse=True)
        selected_steady: list[dict[str, Any]] = []
        selected_bounded: list[dict[str, Any]] = []
        used_chars = 0
        omitted_steady = 0
        omitted_bounded = 0

        for _, _, it in ordered:
            is_steady = str(it.get("lane") or "").startswith("steady")
            cost = len(json.dumps(it, ensure_ascii=False, separators=(",", ":")))
            if is_steady:
                if len(selected_steady) < max_steady and (
                    used_chars + cost <= max_chars or (not selected_steady and not selected_bounded)
                ):
                    selected_steady.append(it)
                    used_chars += cost
                else:
                    omitted_steady += 1
            else:
                if len(selected_bounded) < max_bounded and (
                    used_chars + cost <= max_chars or (not selected_steady and not selected_bounded)
                ):
                    selected_bounded.append(it)
                    used_chars += cost
                else:
                    omitted_bounded += 1

        out: dict[str, Any] = {
            "pools": list(pools),
            "steady": selected_steady,
            "active_bounded": selected_bounded,
        }
        if omitted_steady > 0 or omitted_bounded > 0:
            out["truncated"] = True
            out["omitted_steady"] = omitted_steady
            out["omitted_bounded"] = omitted_bounded
        return out

    @staticmethod
    def _parse_pool_list(payload: Mapping[str, Any]) -> list[str]:
        raw_pool = payload.get("pool_id")
        raw_pools = payload.get("pool_ids") if "pool_ids" in payload else payload.get("consensus_pools")
        pool_list: list[str] = []
        if raw_pool is not None:
            pool_list.append(normalize_pool_id(raw_pool))
        if raw_pools is not None:
            if not isinstance(raw_pools, (list, tuple)):
                raise InvalidRequest("pool_ids must be a list of pool_id strings")
            for p in raw_pools:
                pid = normalize_pool_id(p)
                if pid not in pool_list:
                    pool_list.append(pid)
        if not pool_list:
            raise InvalidRequest("pool_id (or pool_ids) is required")
        return pool_list

    def view(
        self,
        payload: Mapping[str, Any],
        *,
        principal: Principal | None = None,
        enforced_read_tier: str | None = None,
        now_ms_override: int | None = None,
    ) -> dict[str, Any]:
        if not isinstance(payload, Mapping):
            raise InvalidRequest("JSON object required")
        self._drain_if_pending()
        pool_list = self._parse_pool_list(payload)

        for pid in pool_list:
            self._check_pool_access(principal, pid, ("consensus.read", "consensus.admin"))

        raw_prefixes = payload.get("subject_prefixes")
        if raw_prefixes is None:
            raw_prefixes = payload.get("consensus_subject_prefixes")
        if raw_prefixes is None:
            prefixes: list[str] = []
        elif isinstance(raw_prefixes, (list, tuple)):
            prefixes = [str(p).strip() for p in raw_prefixes if isinstance(p, str) and p.strip()]
        else:
            raise InvalidRequest("subject_prefixes must be a list of strings")

        is_abstract = (enforced_read_tier == "abstract_only") or bool(payload.get("disallow_raw_spans", False))
        raw_mc = payload["max_chars"] if "max_chars" in payload else payload.get("consensus_max_chars")
        raw_ms = payload["max_steady"] if "max_steady" in payload else payload.get("consensus_max_steady")
        raw_mb = payload["max_bounded"] if "max_bounded" in payload else payload.get("consensus_max_bounded")
        max_chars = _parse_int_opt(raw_mc, name="max_chars", default=DEFAULT_CONSENSUS_MAX_CHARS, minimum=200)
        max_steady = _parse_int_opt(raw_ms, name="max_steady", default=DEFAULT_CONSENSUS_MAX_STEADY, minimum=0)
        max_bounded = _parse_int_opt(raw_mb, name="max_bounded", default=DEFAULT_CONSENSUS_MAX_BOUNDED, minimum=0)

        ranked_all: list[tuple[bool, int, dict[str, Any]]] = []
        for pid in pool_list:
            if not self._pool_exists(pid):
                continue
            res = self._get_or_open_store(pid).query_projections(
                subject_prefixes=prefixes,
                query=str(payload.get("query") or ""),
                caller_device_id=str(payload.get("device_id") or ""),
                as_of=payload.get("as_of"),
                now_ms_override=now_ms_override,
                include_scheduled=bool(payload.get("include_scheduled", False)),
                include_resolved=bool(payload.get("include_resolved", False)),
                abstract_only=is_abstract,
            )
            ranked_all.extend(res["ranked_items"])

        view = self._pack_consensus_view(
            pools=pool_list,
            ranked_items=ranked_all,
            max_chars=max_chars,
            max_steady=max_steady,
            max_bounded=max_bounded,
        )
        if is_abstract:
            view = scrub_consensus_view_abstract_only(view)
        return {"ok": True, "consensus_view": view}

    def resolve_overlay_pools(
        self,
        *,
        target_user_id: str | None,
        explicit_pools: Sequence[str] | None,
        principal: Principal | None,
    ) -> list[str]:
        candidates: list[str] = []
        if explicit_pools is not None:
            for p in explicit_pools:
                pid = normalize_pool_id(p)
                if pid not in candidates:
                    candidates.append(pid)
        elif target_user_id and self.bindings:
            uid = target_user_id.strip()
            for pat, pool_ids in self.bindings.items():
                if match_scope(uid, (pat,)):
                    for pid in pool_ids:
                        if pid not in candidates:
                            candidates.append(pid)
        if not candidates:
            return []

        authorized: list[str] = []
        for pid in candidates:
            try:
                self._check_pool_access(principal, pid, ("consensus.read", "consensus.admin"))
                authorized.append(pid)
            except ForbiddenRequest:
                if explicit_pools is not None:
                    raise
        return authorized

    def build_search_overlay(
        self,
        payload: Mapping[str, Any],
        *,
        target_user_id: str | None,
        principal: Principal | None = None,
        enforced_read_tier: str | None = None,
        now_ms_override: int | None = None,
    ) -> dict[str, Any] | None:
        if payload.get("include_consensus") is False:
            return None
        if payload.get("as_of") and not bool(payload.get("include_consensus_as_of", False)):
            return None

        raw_explicit = payload.get("consensus_pools")
        explicit_pools: Sequence[str] | None = None
        if raw_explicit is not None:
            if not isinstance(raw_explicit, (list, tuple)) or any(
                not isinstance(p, str) or not p.strip() for p in raw_explicit
            ):
                raise InvalidRequest("consensus_pools must be a list of nonempty pool_id strings")
            explicit_pools = list(raw_explicit)

        pools = self.resolve_overlay_pools(
            target_user_id=target_user_id, explicit_pools=explicit_pools, principal=principal
        )
        if not pools:
            return None

        self._drain_if_pending()
        view_req: dict[str, Any] = {
            "pool_ids": pools,
            "query": str(payload.get("query") or ""),
            "subject_prefixes": payload.get("consensus_subject_prefixes"),
            "device_id": str(payload.get("device_id") or ""),
            "as_of": payload.get("as_of"),
            "disallow_raw_spans": bool(payload.get("disallow_raw_spans", False)),
        }
        for k_src, k_dst in (
            ("consensus_max_chars", "max_chars"),
            ("consensus_max_steady", "max_steady"),
            ("consensus_max_bounded", "max_bounded"),
        ):
            if k_src in payload and payload[k_src] is not None:
                view_req[k_dst] = payload[k_src]
        return self.view(
            view_req,
            principal=principal,
            enforced_read_tier=enforced_read_tier,
            now_ms_override=now_ms_override,
        )["consensus_view"]

    def health_summary(self) -> dict[str, Any]:
        with self._lock:
            loaded = len(self._stores)
        disk_pools = (
            sum(1 for e in self.commons_root.iterdir() if e.is_dir() and (e / "consensus.sqlite").is_file())
            if self.commons_root.is_dir()
            else 0
        )
        return {
            "loaded_pools": loaded,
            "disk_pools": disk_pools,
            "pending_purge_outbox": self.purge_ledger.has_pending,
        }

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            stores = list(self._stores.values())
            self._stores.clear()
        for st in stores:
            st.close()
        self.purge_ledger.close()
