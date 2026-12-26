"""Two-stage deferred compilation & fast WAL span persistence for TrueSpan v4.1+.

Eliminates 30-second blocking timeouts during pre-compaction flushes (`POST /v1/memory/add`
with `defer_compile=True`) by splitting ingestion into two safe, idempotent stages:

1. **Stage 1 (Synchronous Fast Persist, < 50 ms, 0 LLM calls)**:
   - Deterministic message pre-segmentation (`presegment_messages`).
   - Atomic SQLite WAL commit of raw spans (`compiled_blocks=[]`, `encode_fn=None`) +
     `scope_index` + crash-recoverable pending job record in `schema_meta`.
   - Immediate visibility to `TrueSpanV41Service.session_search` (100% verbatim recall of
     newly persisted spans the instant `add()` returns) without waiting on `_compile_lock`.
   - Returns immediate commit receipt carrying `span_ids`, `msg_range`, `deferred_compile=True`,
     and `compile_status` (`"queued"` when an online compiler is configured, or `"pending_batch"`
     for subsequent `sleep()` / batch compilation).

2. **Stage 2 (Non-Blocking Background / Batch Compilation)**:
   - Runs outside `_state_lock` (serialized by `_compile_lock`) on already-persisted,
     still-unsealed, still-unbound spans without duplicating any row in `spans`.
   - Commits newly compiled `CompiledSB`s via crash-idempotent derived `window_sha256`
     (`deferred_compile:<win_sha>`) and backfills missing `embed_vectors` + `corpus_mean_f32`
     so all 5 SQLite `verify_integrity()` invariants stay at 0 and restart vector hydration
     remains intact.
"""

from __future__ import annotations

import hashlib
import json
import logging
import queue
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from dataclasses import replace as dc_replace
from datetime import UTC, datetime
from typing import Any

import numpy as np

from mr_mem.contracts.compile_profile import CompileProfile, parse_compile_profile
from mr_mem_aml.truespan.contract import CompiledSB, build_window_prompt
from mr_mem_aml.truespan.engine import SpanAssetRef, TrueSpanReadout, normalize_span_asset
from mr_mem_aml.truespan.security import (
    InvalidRequest,
    redact_pii_text,
    redact_secrets,
    sanitize_log_text,
)
from mr_mem_aml.truespan.segmenter import Span, presegment_messages

log = logging.getLogger(__name__)

PENDING_DEFERRED_META_KEY = "deferred_compile_pending_json"


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def parse_defer_compile_flag(payload: Mapping[str, Any], explicit_flag: bool = False) -> bool:
    """Validate and merge `defer_compile` from kwarg and request JSON payload."""
    if not isinstance(explicit_flag, bool):
        raise InvalidRequest("defer_compile must be a boolean")
    raw = payload.get("defer_compile")
    if raw is not None and not isinstance(raw, bool):
        raise InvalidRequest("defer_compile must be a boolean")
    return bool(explicit_flag or raw)


def lookup_window_span_coords(repo: Any, window_id: str) -> tuple[list[str], list[str]]:
    """Fetch `(span_ids, msg_range)` for an already-committed `window_id`."""
    conn = repo._connect()
    try:
        rows = conn.execute(
            "SELECT span_id, msg_id FROM spans WHERE window_id = ? ORDER BY span_ord ASC;",
            (str(window_id),),
        ).fetchall()
    finally:
        conn.close()
    if not rows:
        return [], []
    span_ids = [str(r["span_id"]) for r in rows]
    msg_range = [str(rows[0]["msg_id"]), str(rows[-1]["msg_id"])]
    return span_ids, msg_range


@dataclass(frozen=True)
class DeferredCompileJob:
    """Serializable descriptor for a fast-persisted raw span window awaiting SB compilation."""

    window_id: str
    window_sha256: str
    user_id: str
    session_id: str
    scope: str | None
    compile_profile: str
    engine_profile: str
    eff_domain: str
    span_ids: tuple[str, ...]
    facets: tuple[str, ...] = ()
    contradicts: tuple[str, ...] = ()
    occurred_at_hint: str | None = None
    enqueued_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "window_id": self.window_id,
            "window_sha256": self.window_sha256,
            "user_id": self.user_id,
            "session_id": self.session_id,
            "scope": self.scope,
            "compile_profile": self.compile_profile,
            "engine_profile": self.engine_profile,
            "eff_domain": self.eff_domain,
            "span_ids": list(self.span_ids),
            "facets": list(self.facets),
            "contradicts": list(self.contradicts),
            "occurred_at_hint": self.occurred_at_hint,
            "enqueued_at": self.enqueued_at,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> DeferredCompileJob | None:
        win_sha = str(raw.get("window_sha256") or "").strip()
        win_id = str(raw.get("window_id") or "").strip()
        sids = tuple(str(s).strip() for s in (raw.get("span_ids") or ()) if str(s).strip())
        if not win_sha or not win_id or not sids:
            return None
        prof = str(raw.get("compile_profile") or "companion").strip() or "companion"
        eng = str(raw.get("engine_profile") or ("work" if prof == "work" else "companion")).strip()
        dom = str(raw.get("eff_domain") or ("rd" if eng == "work" else "chat")).strip()
        raw_scope = raw.get("scope")
        scope = str(raw_scope).strip() if isinstance(raw_scope, str) and raw_scope.strip() else None
        raw_occ = raw.get("occurred_at_hint")
        occ = str(raw_occ).strip() if isinstance(raw_occ, str) and raw_occ.strip() else None
        return cls(
            window_id=win_id,
            window_sha256=win_sha,
            user_id=str(raw.get("user_id") or "default").strip() or "default",
            session_id=str(raw.get("session_id") or "default").strip() or "default",
            scope=scope,
            compile_profile=prof,
            engine_profile=eng,
            eff_domain=dom,
            span_ids=sids,
            facets=tuple(str(f).strip() for f in (raw.get("facets") or ()) if str(f).strip()),
            contradicts=tuple(
                str(c).strip() for c in (raw.get("contradicts") or ()) if str(c).strip()
            ),
            occurred_at_hint=occ,
            enqueued_at=str(raw.get("enqueued_at") or ""),
        )


def _read_pending_jobs_conn(conn: Any) -> list[dict[str, Any]]:
    row = conn.execute(
        "SELECT meta_value FROM schema_meta WHERE meta_key = ?;",
        (PENDING_DEFERRED_META_KEY,),
    ).fetchone()
    if row is None or not row["meta_value"]:
        return []
    try:
        parsed = json.loads(str(row["meta_value"]))
    except (TypeError, ValueError):
        return []
    return [dict(item) for item in parsed if isinstance(item, Mapping)]


def _write_pending_jobs_conn(conn: Any, jobs: Sequence[Mapping[str, Any]]) -> None:
    now = _utc_now_iso()
    if not jobs:
        conn.execute(
            "DELETE FROM schema_meta WHERE meta_key = ?;",
            (PENDING_DEFERRED_META_KEY,),
        )
        return
    conn.execute(
        "INSERT OR REPLACE INTO schema_meta(meta_key, meta_value, meta_blob, updated_at) "
        "VALUES (?, ?, NULL, ?);",
        (
            PENDING_DEFERRED_META_KEY,
            json.dumps(list(jobs), ensure_ascii=False),
            now,
        ),
    )


def read_pending_deferred_jobs(repo: Any) -> list[DeferredCompileJob]:
    """Read crash-persisted pending deferred compile jobs from `schema_meta`."""
    conn = repo._connect()
    try:
        raw_list = _read_pending_jobs_conn(conn)
    finally:
        conn.close()
    out: list[DeferredCompileJob] = []
    for item in raw_list:
        job = DeferredCompileJob.from_dict(item)
        if job is not None:
            out.append(job)
    return out


def _remove_pending_job(repo: Any, window_sha256: str) -> None:
    with repo.write_transaction() as conn:
        existing = _read_pending_jobs_conn(conn)
        kept = [j for j in existing if str(j.get("window_sha256") or "") != window_sha256]
        if len(kept) != len(existing):
            _write_pending_jobs_conn(conn, kept)


def backfill_missing_span_vectors(
    service: Any,
    span_ids: Sequence[str] | None = None,
) -> int:
    """Backfill `embed_vectors` rows & `corpus_mean_f32` for spans persisted without encoding."""
    target_set = set(span_ids) if span_ids is not None else None
    missing_items: list[tuple[str, str]] = []
    with service._state_lock:
        if getattr(service, "_closed", False):
            return 0
        conn = service.repo._connect()
        try:
            present = {
                str(r["entity_id"])
                for r in conn.execute(
                    "SELECT entity_id FROM embed_vectors WHERE entity_kind = 'span';"
                ).fetchall()
            }
        finally:
            conn.close()
        for sp in service.runtime.store.spans:
            if target_set is not None and sp.span_id not in target_set:
                continue
            if sp.span_id not in present:
                missing_items.append((sp.span_id, TrueSpanReadout._format_span_text(sp)))

    if not missing_items:
        return 0

    # Encode strictly outside _state_lock
    vecs = np.asarray(
        service.encode_fn([fmt_t for _, fmt_t in missing_items]),
        dtype="<f4",
    )
    if vecs.ndim != 2 or len(vecs) != len(missing_items):
        return 0
    dim = int(vecs.shape[1])
    now = _utc_now_iso()

    written = 0
    with service._state_lock:
        if getattr(service, "_closed", False):
            return 0
        ord_by_id = {sp.span_id: idx for idx, sp in enumerate(service.runtime.store.spans)}
        with service.repo.write_transaction() as conn:
            for (sid, fmt_t), vec in zip(missing_items, vecs, strict=True):
                ord_i = ord_by_id.get(sid)
                if ord_i is None:
                    continue
                conn.execute(
                    "INSERT OR REPLACE INTO embed_vectors("
                    "entity_kind, entity_id, entity_ord, dim, text_sha256, vec_f32"
                    ") VALUES ('span', ?, ?, ?, ?, ?);",
                    (sid, ord_i, dim, _sha256_text(fmt_t), vec.astype("<f4", copy=False).tobytes()),
                )
                written += 1
            if written > 0:
                sp_rows = conn.execute(
                    "SELECT vec_f32 FROM embed_vectors "
                    "WHERE entity_kind = 'span' ORDER BY entity_ord ASC;"
                ).fetchall()
                if sp_rows:
                    mat = np.vstack([np.frombuffer(r["vec_f32"], dtype="<f4") for r in sp_rows])
                    mean_vec = np.mean(mat, axis=0, keepdims=True).astype("<f4")
                    conn.execute(
                        "INSERT OR REPLACE INTO schema_meta("
                        "meta_key, meta_value, meta_blob, updated_at"
                        ") VALUES ('vector_dim', ?, NULL, ?);",
                        (str(dim), now),
                    )
                    conn.execute(
                        "INSERT OR REPLACE INTO schema_meta("
                        "meta_key, meta_value, meta_blob, updated_at"
                        ") VALUES ('corpus_mean_f32', 'float32_le', ?, ?);",
                        (mean_vec.tobytes(), now),
                    )
    return written


def _build_deferred_window_prep_locked(
    service: Any,
    job: DeferredCompileJob,
    *,
    need_llm_prompt: bool = False,
) -> tuple[list[Span], dict[str, Any] | None, list[str], list[str]]:
    """Build compilation context for already-persisted spans (caller holds `_state_lock`)."""
    store = service.runtime.store
    active_bound = {sid for b in store.blocks if b.lifecycle == "active" for sid in b.spans}
    target_spans: list[Span] = []
    for sid in job.span_ids:
        sp = store.span_by_id.get(sid)
        if sp is None:
            continue
        if sid in store.sealed_span_ids or sid in store.noop_span_ids or sid in active_bound:
            continue
        target_spans.append(sp)

    if not target_spans:
        return [], None, [], []

    sessions_in_batch = list(dict.fromkeys(sp.session_id for sp in target_spans)) or [
        job.session_id
    ]
    target_sid_set = {sp.span_id for sp in target_spans}
    frontier_lines: list[str] = []
    frontier_ids: set[str] = set()
    rolled_lines: list[str] = []
    rolled_ids: set[str] = set()
    pending_spans: list[Span] = []
    for sess_id in sessions_in_batch:
        f_ln, f_id, r_ln, r_id = service.runtime._partition_frontier_blocks(sess_id)
        frontier_lines.extend(f_ln)
        frontier_ids.update(f_id)
        rolled_lines.extend(r_ln)
        rolled_ids.update(r_id)
        for psp in service.runtime._pending_frontier_spans(sess_id):
            if psp.span_id not in target_sid_set:
                pending_spans.append(psp)

    if not need_llm_prompt:
        return target_spans, None, sorted(frontier_ids), sessions_in_batch

    service.runtime.compile_profile = job.engine_profile
    service.runtime.domain = job.eff_domain
    anaph_ctx = [sp.full_text for sp in pending_spans[-2:]] + (
        frontier_lines[-1:] or rolled_lines[-1:]
    )
    woken_lines, woken_ids = service.runtime.wakeup_historical_candidates(
        target_spans,
        exclude_ids=(frontier_ids | rolled_ids),
        anaphora_context=anaph_ctx,
    )
    combined_history_lines = rolled_lines + woken_lines
    combined_woken_ids = rolled_ids | woken_ids
    ref_ts = next((sp.timestamp for sp in reversed(target_spans) if sp.timestamp), "")
    prompt = build_window_prompt(
        target_spans,
        active_steps=combined_history_lines,
        open_frontier=frontier_lines,
        pending_frontier_spans=pending_spans,
        existing_facets=service.runtime.controlled_facets_for_prompt(),
        reference_timestamp=ref_ts,
        domain=service.runtime.domain,
        scene=service.runtime.scene,
        compile_profile=service.runtime.compile_profile,
        mode="dynamic",
    )
    prep: dict[str, Any] = {
        "spans": target_spans,
        "sessions_in_batch": sessions_in_batch,
        "pending_spans": pending_spans,
        "frontier_ids": frontier_ids,
        "rolled_over_ids": rolled_ids,
        "woken_ids": combined_woken_ids,
        "all_visible_prior_ids": {
            b.global_id for b in store.blocks if b.lifecycle == "active"
        },
        "reference_timestamp": ref_ts,
        "prompt": prompt,
        "prompt_chars": len(prompt),
    }
    return target_spans, prep, sorted(frontier_ids), sessions_in_batch


def compile_deferred_job(
    service: Any,
    job: DeferredCompileJob,
    *,
    allow_deterministic_fallback: bool = False,
) -> dict[str, Any]:
    """Execute Stage-2 SB compilation for an already-persisted deferred span window."""
    if getattr(service, "_closed", False):
        return {"status": "aborted_closed", "touched_ids": [], "compiler_llm_calls": 0}

    compile_sha = _sha256_text(f"deferred_compile:{job.window_sha256}")
    compile_wid = f"W_DEF_{job.window_sha256[:12]}"

    with service._compile_lock:
        if getattr(service, "_closed", False):
            return {"status": "aborted_closed", "touched_ids": [], "compiler_llm_calls": 0}

        compiled_sbs: list[CompiledSB] = []
        noop_sids: set[str] | list[str] = []
        raw_out = ""
        compiler_llm_calls = 0
        chosen_llm_fn: Callable[[str], str] | None = None
        compiler_used = "deterministic"
        online_prep: dict[str, Any] | None = None
        target_spans: list[Span] = []
        frontier_ids: list[str] = []
        sessions_in_batch: list[str] = [job.session_id]

        with service._state_lock:
            if getattr(service, "_closed", False):
                return {"status": "aborted_closed", "touched_ids": [], "compiler_llm_calls": 0}

            # Crash-idempotent check: if Stage-2 compile already committed, just clean up metadata
            conn = service.repo._connect()
            try:
                existing_row = conn.execute(
                    "SELECT touched_sb_ids_json FROM window_commits WHERE window_sha256 = ?;",
                    (compile_sha,),
                ).fetchone()
            finally:
                conn.close()
            if existing_row is not None:
                _remove_pending_job(service.repo, job.window_sha256)
                return {
                    "status": "already_compiled",
                    "touched_ids": json.loads(existing_row["touched_sb_ids_json"]),
                    "compiler_llm_calls": 0,
                }

            can_use_online_llm = (
                service.compile_fn is not None
                and getattr(service, "add_fallback_mode", "online_llm") == "online_llm"
            )
            can_use_sleep_llm = (
                allow_deterministic_fallback
                and getattr(service, "sleep_llm_fn", None) is not None
            )
            if can_use_online_llm:
                chosen_llm_fn = service.compile_fn
                compiler_used = "online_llm"
            elif can_use_sleep_llm:
                chosen_llm_fn = service.sleep_llm_fn
                compiler_used = "sleep_llm"

            target_spans, online_prep, frontier_ids, sessions_in_batch = (
                _build_deferred_window_prep_locked(
                    service,
                    job,
                    need_llm_prompt=(chosen_llm_fn is not None),
                )
            )
            if not target_spans:
                _remove_pending_job(service.repo, job.window_sha256)
                return {"status": "noop_no_pending_spans", "touched_ids": [], "compiler_llm_calls": 0}

            if chosen_llm_fn is None:
                if (
                    allow_deterministic_fallback
                    and getattr(service, "add_fallback_mode", "pending") == "deterministic"
                ):
                    resolved = parse_compile_profile(
                        job.compile_profile, default=CompileProfile.COMPANION
                    )
                    compiled_sbs, noop_sids, raw_out = service._deterministic_compile_blocks(
                        target_spans,
                        session_id=job.session_id,
                        resolved_profile=resolved,
                        frontier_ids=(),
                        contradicts=list(job.contradicts),
                        occurred_at_hint=job.occurred_at_hint,
                        facets=list(job.facets),
                    )
                    compiler_used = "deterministic"
                else:
                    # Never fabricate fake 220c [deterministic] SBs into semantic_blocks when no LLM compiler
                    # is available; leave raw spans intact in pending_span_ids until a real compiler runs.
                    service.runtime.record_pending_spans(target_spans)
                    service.repo.save_runtime_state(
                        service.runtime,
                        sync_store=False,
                        touched_sessions=sessions_in_batch,
                    )
                    return {"status": "pending_batch", "touched_ids": [], "compiler_llm_calls": 0}

        compile_meta: dict[str, Any] = {}
        if chosen_llm_fn is not None:
            assert online_prep is not None
            try:
                _, compiled_sbs, noop_sids, raw_out, compiler_llm_calls = (
                    service._run_online_compiler_unlocked(
                        prep=online_prep,
                        spans=target_spans,
                        engine_profile=job.engine_profile,
                        eff_domain=job.eff_domain,
                        compiler_fn=chosen_llm_fn,
                        out_meta=compile_meta,
                    )
                )
            except (RuntimeError, ValueError, OSError, TimeoutError) as exc:
                if compiler_used != "sleep_llm" or not allow_deterministic_fallback:
                    raise
                if getattr(service, "add_fallback_mode", "pending") == "deterministic":
                    log.warning(
                        "deferred compile sleep_llm failed; explicit deterministic mode fallback: %s",
                        sanitize_log_text(str(exc), limit=200),
                    )
                    resolved = parse_compile_profile(
                        job.compile_profile, default=CompileProfile.COMPANION
                    )
                    compiled_sbs, noop_sids, raw_out = service._deterministic_compile_blocks(
                        target_spans,
                        session_id=job.session_id,
                        resolved_profile=resolved,
                        frontier_ids=(),
                        contradicts=list(job.contradicts),
                        occurred_at_hint=job.occurred_at_hint,
                        facets=list(job.facets),
                    )
                    compiler_used = "deterministic_fallback"
                else:
                    log.warning(
                        "deferred compile sleep_llm failed; retaining spans in pending_span_ids without fake SBs: %s",
                        sanitize_log_text(str(exc), limit=200),
                    )
                    with service._state_lock:
                        if not getattr(service, "_closed", False):
                            service.runtime.record_pending_spans(target_spans)
                            service.repo.save_runtime_state(
                                service.runtime,
                                sync_store=False,
                                touched_sessions=sessions_in_batch,
                            )
                    return {
                        "status": "pending_batch",
                        "touched_ids": [],
                        "compiler_llm_calls": compiler_llm_calls,
                    }

        stop_msg_idx = compile_meta.get("stop_msg_idx")
        consumed_spans = (
            [sp for sp in target_spans if sp.msg_idx <= stop_msg_idx]
            if stop_msg_idx is not None
            else list(target_spans)
        )
        carried_spans = (
            [sp for sp in target_spans if sp.msg_idx > stop_msg_idx]
            if stop_msg_idx is not None
            else []
        )

        with service._state_lock:
            if getattr(service, "_closed", False):
                return {
                    "status": "aborted_closed",
                    "touched_ids": [],
                    "compiler_llm_calls": compiler_llm_calls,
                }

            if compiler_llm_calls > 0:
                service._proposal_telemetry["compiler_llm_calls"] += compiler_llm_calls

            for cb in compiled_sbs:
                if cb.facets:
                    normed: list[str] = []
                    for fc in cb.facets:
                        nf = service.runtime.normalize_facet_label(fc)
                        if nf and nf not in normed:
                            normed.append(nf)
                    cb.facets = normed

            service.runtime.resolve_orphan_self_forgets(compiled_sbs, consumed_spans)

            safe_raw_out = redact_secrets(raw_out)
            if service.privacy.ingest_mode == "strict_pii":
                safe_raw_out = redact_pii_text(safe_raw_out)

            # Commit SBs against ALREADY-persisted spans (window_spans=[] -> 0 duplicate spans)
            commit_res = service.repo.commit_window(
                service.runtime.store,
                [],
                compiled_sbs,
                noop_span_ids=noop_sids,
                window_id=compile_wid,
                window_sha256=compile_sha,
                mode="dynamic",
                compile_profile=job.engine_profile,
                raw_compiler_response=safe_raw_out,
                max_cumulative_spans=None,
                encode_fn=service.encode_fn,
            )
            service.runtime.settle_compiled_spans(
                list(online_prep.get("pending_spans", ())) + consumed_spans,
                carried_spans,
            )
            service.repo.save_runtime_state(
                service.runtime,
                sync_store=False,
                touched_sessions=sessions_in_batch,
            )
            if carried_spans:
                rem_sids = tuple(sp.span_id for sp in carried_spans)
                rem_sha = _sha256_text(f"{job.window_sha256}:carry:{','.join(rem_sids)}")
                rem_job = dc_replace(
                    job,
                    window_id=f"W_CARRY_{rem_sha[:12]}",
                    window_sha256=rem_sha,
                    span_ids=rem_sids,
                )
                with service.repo.write_transaction() as conn:
                    existing_jobs = [
                        j
                        for j in _read_pending_jobs_conn(conn)
                        if str(j.get("window_sha256") or "") != job.window_sha256
                    ]
                    if not any(str(j.get("window_sha256") or "") == rem_sha for j in existing_jobs):
                        existing_jobs.append(rem_job.to_dict())
                    _write_pending_jobs_conn(conn, existing_jobs)
            else:
                _remove_pending_job(service.repo, job.window_sha256)

    # Backfill span embed_vectors outside _compile_lock / _state_lock so restart hydration stays intact
    backfill_missing_span_vectors(service, job.span_ids)
    return {
        "status": "compiled",
        "window_id": commit_res["window_id"],
        "touched_ids": list(commit_res["touched_ids"]),
        "compiler_llm_calls": compiler_llm_calls,
        "compiler_used": compiler_used,
    }


class DeferredCompileQueue:
    """Lazy non-blocking background queue compiling deferred raw-span windows into SBs."""

    def __init__(self, service: Any) -> None:
        self._service = service
        self._lock = threading.Lock()
        self._queue: queue.Queue[DeferredCompileJob | None] = queue.Queue()
        self._worker: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._in_flight: int = 0
        self._idle_cond = threading.Condition(self._lock)
        self._enqueued: int = 0
        self._completed: int = 0
        self._failed: int = 0
        self._last_error: str | None = None
        self._queued_shas: set[str] = set()

    def _ensure_worker_locked(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        t = threading.Thread(
            target=self._run_loop,
            name=f"truespan-defer-compile-{id(self._service)}",
            daemon=True,
        )
        self._worker = t
        t.start()

    def enqueue(self, job: DeferredCompileJob) -> bool:
        with self._lock:
            if self._stop_event.is_set() or getattr(self._service, "_closed", False):
                return False
            if job.window_sha256 in self._queued_shas:
                return False
            self._queued_shas.add(job.window_sha256)
            self._enqueued += 1
            self._queue.put(job)
            self._ensure_worker_locked()
            return True

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                job = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if job is None:
                self._queue.task_done()
                break
            with self._lock:
                self._in_flight += 1
            try:
                if not self._stop_event.is_set() and not getattr(self._service, "_closed", False):
                    res = compile_deferred_job(
                        self._service,
                        job,
                        allow_deterministic_fallback=False,
                    )
                    if res.get("status") in ("compiled", "already_compiled", "noop_no_pending_spans"):
                        with self._lock:
                            self._completed += 1
            except Exception as exc:  # noqa: BLE001 — background worker must never crash
                log.warning(
                    "Deferred SB compilation failed for window=%s: %s",
                    job.window_id,
                    exc,
                )
                with self._lock:
                    self._failed += 1
                    self._last_error = str(exc)[:240]
            finally:
                with self._lock:
                    self._in_flight = max(0, self._in_flight - 1)
                    self._queued_shas.discard(job.window_sha256)
                    self._idle_cond.notify_all()
                self._queue.task_done()

    def wait_idle(self, timeout: float = 30.0) -> bool:
        deadline = time.monotonic() + max(0.05, float(timeout))
        with self._lock:
            while (not self._queue.empty() or self._in_flight > 0) and not self._stop_event.is_set():
                rem = deadline - time.monotonic()
                if rem <= 0:
                    return False
                self._idle_cond.wait(timeout=min(0.1, rem))
            return self._queue.empty() and self._in_flight == 0

    def status(self) -> dict[str, Any]:
        with self._lock:
            queued_in_mem = self._queue.qsize()
            in_flight = self._in_flight
            enqueued = self._enqueued
            completed = self._completed
            failed = self._failed
            last_error = self._last_error
        return {
            "queued_in_memory": int(queued_in_mem),
            "in_flight": int(in_flight),
            "enqueued": int(enqueued),
            "completed": int(completed),
            "failed": int(failed),
            "last_error": last_error,
        }

    def close(self, wait_timeout: float = 1.5) -> None:
        with self._lock:
            self._stop_event.set()
            worker = self._worker
            self._idle_cond.notify_all()
        if worker is not None and worker.is_alive():
            try:
                self._queue.put_nowait(None)
            except Exception:
                pass
            worker.join(timeout=max(0.1, float(wait_timeout)))


def get_deferred_compile_status(service: Any) -> dict[str, Any]:
    """Return lightweight telemetry for deferred compilation queue + persisted pending jobs."""
    pending_persisted = len(read_pending_deferred_jobs(service.repo))
    q = getattr(service, "_deferred_compile_queue", None)
    if q is None:
        return {
            "pending_persisted": pending_persisted,
            "queued_in_memory": 0,
            "in_flight": 0,
            "enqueued": 0,
            "completed": 0,
            "failed": 0,
            "last_error": None,
        }
    st = q.status()
    st["pending_persisted"] = pending_persisted
    return st


def drain_deferred_compile(
    service: Any,
    *,
    timeout: float = 30.0,
    allow_deterministic_fallback: bool = False,
) -> dict[str, Any]:
    """Wait for queued background jobs and settle any persisted pending deferred windows."""
    q = getattr(service, "_deferred_compile_queue", None)
    idle = True
    if q is not None:
        idle = q.wait_idle(timeout=timeout)

    pending_jobs = read_pending_deferred_jobs(service.repo)
    compiled_windows = 0
    compiled_via_llm = 0
    compiled_via_deterministic = 0
    touched_ids: list[str] = []
    skipped = 0
    for job in pending_jobs:
        res = compile_deferred_job(
            service,
            job,
            allow_deterministic_fallback=allow_deterministic_fallback,
        )
        st = res.get("status")
        if st == "compiled":
            compiled_windows += 1
            if res.get("compiler_used") in ("online_llm", "sleep_llm"):
                compiled_via_llm += 1
            else:
                compiled_via_deterministic += 1
            touched_ids.extend(res.get("touched_ids") or ())
        elif st == "pending_batch":
            skipped += 1

    # Ensure any previously persisted unencoded spans also have embed_vectors backfilled
    # when draining during sleep() / batch consolidation.
    if allow_deterministic_fallback or compiled_windows > 0:
        backfill_missing_span_vectors(service, None)

    return {
        "idle": bool(idle),
        "compiled_windows": compiled_windows,
        "compiled_via_llm": compiled_via_llm,
        "compiled_via_deterministic": compiled_via_deterministic,
        "touched_ids": touched_ids,
        "remaining_pending": len(read_pending_deferred_jobs(service.repo)),
        "skipped_no_compiler": skipped,
    }


def fast_persist_deferred_spans(
    service: Any,
    *,
    user_id: str,
    scope: str | None,
    session_id: str,
    resolved: CompileProfile,
    engine_profile: str,
    eff_domain: str,
    doc_mode: str | None,
    messages: list[dict[str, Any]],
    explicit_sk: dict[int, str],
    win_sha: str,
    facets: list[str],
    contradicts: list[str],
    occurred_at_hint: str | None,
    inline_proposal: Any,
    payload: Mapping[str, Any],
    attachments_by_idx: Mapping[int, Sequence[Mapping[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Stage-1 synchronous fast WAL persist (`< 50ms`, 0 LLM calls, non-blocking on `_compile_lock`)."""
    with service._state_lock:
        service._proposal_telemetry["total_adds"] += 1
        conn = service.repo._connect()
        try:
            row = conn.execute(
                "SELECT window_id, touched_sb_ids_json, span_count "
                "FROM window_commits WHERE window_sha256 = ?;",
                (win_sha,),
            ).fetchone()
        finally:
            conn.close()
        if row is not None:
            service._proposal_telemetry["idempotent_hits"] += 1
            wid = str(row["window_id"])
            rep_sids, rep_msg_range = lookup_window_span_coords(service.repo, wid)
            return {
                "status": "duplicate_replayed",
                "idempotent_hit": True,
                "deferred_compile": True,
                "compile_status": "replayed",
                "engine_mode": "truespan_v41",
                "admission_path": "idempotent_replay",
                "compiler_llm_calls": 0,
                "fallback_reason": None,
                "user_id": user_id,
                "session_id": session_id,
                "compile_profile": resolved.value,
                "window_id": wid,
                "window_sha256": win_sha,
                "span_count": int(row["span_count"]),
                "span_ids": rep_sids,
                "msg_range": rep_msg_range,
                "touched_ids": json.loads(row["touched_sb_ids_json"]),
            }

        in_flight_max = int(getattr(service, "_in_flight_max_msg_idx", 0))
        start_idx = max(int(service.runtime.next_msg_idx), in_flight_max + 1)
        spans = presegment_messages(messages, start_msg_idx=start_idx, doc_mode=doc_mode)
        if explicit_sk:
            adjusted: list[Span] = []
            for sp in spans:
                rel_idx = sp.msg_idx - start_idx
                sk = explicit_sk.get(rel_idx)
                adjusted.append(dc_replace(sp, source_kind=sk) if sk else sp)
            spans = adjusted

        sessions_in_batch = list(dict.fromkeys(sp.session_id for sp in spans)) or [session_id]
        span_ids = [sp.span_id for sp in spans]
        msg_range = [spans[0].msg_id, spans[-1].msg_id] if spans else []

        span_assets_by_sid: dict[str, list[SpanAssetRef]] = {}
        if attachments_by_idx and spans:
            for sp in spans:
                rel_idx = sp.msg_idx - start_idx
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

        # Stage-1 synchronous incremental vector + token_df persistence (<15ms, 0 new SQLite tables).
        # Memoize batch encoding once so SQLite embed_vectors write and in-memory TrueSpanReadout
        # incremental sync share the exact same float32 embeddings without double encoding.
        stage1_memo: dict[tuple[str, ...], Any] = {}

        def _stage1_encode(txts: list[str]) -> Any:
            key = tuple(txts)
            cached = stage1_memo.get(key)
            if cached is None:
                cached = service.encode_fn(txts)
                stage1_memo[key] = cached
            return cached

        commit_res = service.repo.commit_window(
            service.runtime.store,
            spans,
            [],
            noop_span_ids=(),
            window_sha256=win_sha,
            mode="dynamic",
            compile_profile=engine_profile,
            raw_compiler_response="",
            max_cumulative_spans=service.max_spans_per_sb,
            encode_fn=_stage1_encode if spans else None,
            span_assets=span_assets_by_sid or None,
        )
        if spans and hasattr(service, "_register_spans_in_dedup_index_locked"):
            service._register_spans_in_dedup_index_locked(spans)
        if spans and getattr(service.runtime, "_readout_cache", None) is not None:
            ro_cache = service.runtime._readout_cache
            orig_ro_enc = ro_cache.encode_fn
            ro_cache.encode_fn = _stage1_encode
            try:
                service.runtime.readout()
            finally:
                ro_cache.encode_fn = orig_ro_enc

        job = DeferredCompileJob(
            window_id=str(commit_res["window_id"]),
            window_sha256=str(commit_res["window_sha256"]),
            user_id=user_id,
            session_id=session_id,
            scope=scope,
            compile_profile=resolved.value,
            engine_profile=engine_profile,
            eff_domain=eff_domain,
            span_ids=tuple(span_ids),
            facets=tuple(facets),
            contradicts=tuple(contradicts),
            occurred_at_hint=occurred_at_hint,
            enqueued_at=_utc_now_iso(),
        )

        if spans:
            service.runtime.record_pending_spans(spans)
            service.runtime.next_msg_idx = max(
                service.runtime.next_msg_idx, max(sp.msg_idx for sp in spans) + 1
            )
            for sp in spans:
                service.runtime._session_last_msg_idx[sp.session_id] = max(
                    service.runtime._session_last_msg_idx.get(sp.session_id, 0), sp.msg_idx
                )

            now_iso = _utc_now_iso()
            rt = service.runtime
            rt_meta = {
                "domain": rt.domain,
                "scene": rt.scene,
                "compile_profile": rt.compile_profile,
                "max_frontier": rt.max_frontier,
                "max_open_frontier_spans": rt.max_open_frontier_spans,
                "max_spans_per_sb": rt.max_spans_per_sb,
                "wakeup_z_sig": rt.wakeup_z_sig,
                "canonical_facets": rt.canonical_facets,
                "facet_alias_map": rt.facet_alias_map,
                "next_msg_idx": rt.next_msg_idx,
                "last_consolidated_sb_idx": rt._last_consolidated_sb_idx,
            }
            frontier_rows: list[tuple[str, int, str, str, str, str]] = []
            for sid in sessions_in_batch:
                _, open_ids = rt._open_frontier_blocks(sid)
                pend_ids = [sp.span_id for sp in rt._pending_frontier_spans(sid)]
                rolled_ids = list(rt._rolled_over_by_session.get(sid, ()))
                last_midx = int(rt._session_last_msg_idx.get(sid, 0))
                frontier_rows.append(
                    (
                        sid,
                        last_midx,
                        json.dumps(sorted(open_ids), ensure_ascii=False),
                        json.dumps(rolled_ids, ensure_ascii=False),
                        json.dumps(pend_ids, ensure_ascii=False),
                        now_iso,
                    )
                )

            # Single atomic WAL transaction for scope_index + pending job + runtime frontiers
            with service.repo.write_transaction() as meta_conn:
                s_idx = service.repo.read_scope_index(meta_conn)
                for sp in spans:
                    s_idx[sp.span_id] = {"u": user_id, "sc": scope or ""}
                service.repo.write_scope_index(meta_conn, s_idx)
                pending = _read_pending_jobs_conn(meta_conn)
                if not any(
                    str(j.get("window_sha256") or "") == job.window_sha256 for j in pending
                ):
                    pending.append(job.to_dict())
                    _write_pending_jobs_conn(meta_conn, pending)
                meta_conn.execute(
                    "INSERT OR REPLACE INTO schema_meta("
                    "meta_key, meta_value, meta_blob, updated_at"
                    ") VALUES ('runtime_config_json', ?, NULL, ?);",
                    (json.dumps(rt_meta, ensure_ascii=False), now_iso),
                )
                for frow in frontier_rows:
                    meta_conn.execute(
                        "INSERT OR REPLACE INTO session_frontiers("
                        "session_id, last_msg_idx, open_frontier_ids_json, "
                        "rolled_over_ids_json, pending_span_ids_json, updated_at"
                        ") VALUES (?, ?, ?, ?, ?, ?);",
                        frow,
                    )
        else:
            service.repo.save_runtime_state(
                service.runtime,
                sync_store=False,
                touched_sessions=sessions_in_batch,
            )

        has_compiler = (
            service.compile_fn is not None
            and getattr(service, "add_fallback_mode", "online_llm") == "online_llm"
        )
        if has_compiler and spans:
            q = getattr(service, "_deferred_compile_queue", None)
            if q is None:
                q = DeferredCompileQueue(service)
                service._deferred_compile_queue = q
            q.enqueue(job)
            compile_status = "queued"
            compiler_used = "deferred_online_llm"
        else:
            compile_status = "pending_batch" if spans else "empty"
            compiler_used = "deferred"

        resp: dict[str, Any] = {
            "status": "committed",
            "idempotent_hit": bool(commit_res["idempotent_hit"]),
            "deferred_compile": True,
            "compile_status": compile_status,
            "engine_mode": "truespan_v41",
            "compiler_used": compiler_used,
            "admission_path": "deferred_fast_persist",
            "compiler_llm_calls": 0,
            "fallback_reason": None,
            "user_id": user_id,
            "session_id": session_id,
            "compile_profile": resolved.value,
            "window_id": commit_res["window_id"],
            "window_sha256": commit_res["window_sha256"],
            "span_count": len(spans),
            "span_ids": span_ids,
            "msg_range": msg_range,
            "source_kinds": [sp.source_kind for sp in spans],
            "touched_ids": [],
            "active_sbs_total": sum(
                1 for b in service.runtime.store.blocks if b.lifecycle == "active"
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
        return resp
