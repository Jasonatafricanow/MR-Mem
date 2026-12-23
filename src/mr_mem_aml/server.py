"""AML-style HTTP surface: POST /add, POST /search, POST /admin/flush, GET /health.

Concurrency model:

- One owner thread holds the runtime: every store (canonical SQLite, raw source,
  LCE, Qdrant) is only ever touched from that thread, in arrival order.
- HTTP requests are served by a thread pool. Add is split in three phases:
  prepare (owner) -> model compile (request thread, in parallel) -> finish (owner).
  The model call dominates Add latency, so different users compile concurrently,
  bounded by ``compile_concurrency``.
- Requests of one ``user_id`` are serialized end to end, so each chunk compiles
  with the context and known lines its predecessors produced. A backlog that spans several
  episodes (session changes, long pauses) is compiled episode by episode side by side, at most
  ``compile_concurrency`` at once (a sliding wave): each episode runs its whole step 1 + step 2,
  its own windows in order.

``X-MRMem-Search-Mode: baseline|path_a`` overrides the configured read mode per
request, so one compiled dataset can be evaluated in both modes.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import logging
import os
import sqlite3
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from mr_mem_aml.audit import AuditLedger
from mr_mem_aml.config import POLICY_PROFILES, RuntimeConfig, tenant_data_dir
from mr_mem_aml.redaction import sanitize_log_text
from mr_mem_aml.runtime import (
    CompileFailed,
    CompileTransient,
    ConflictingReplay,
    InvalidRequest,
    MemoryRuntime,
    RetryableError,
)
from mr_mem_aml.truespan.consensus_store import ConsensusConflictError
from mr_mem_aml.truespan.security import (
    VALID_CAPABILITIES as VALID_CAPABILITIES,
)
from mr_mem_aml.truespan.security import VALID_EVENT_TYPES as _VALID_AUDIT_EVENTS
from mr_mem_aml.truespan.security import (
    ForbiddenRequest,
    Principal,
    PrincipalAuthPolicy,
    PrivacyPolicy,
    project_legacy_discover_abstract_only,
    project_legacy_export_memories_abstract_only,
    project_legacy_export_segments_abstract_only,
    project_legacy_search_abstract_only,
)

log = logging.getLogger("mr_mem_aml.http")
MAX_BODY = 64 * 1024 * 1024


class RuntimeHost:
    """Owns a MemoryRuntime on one dedicated thread and serializes store access.

    When ``tenant_isolation == 'per_user'``, lazily manages one isolated child
    ``RuntimeHost`` per ``user_id`` under ``data_dir / 'tenants' / <slug>_<hash>``
    while sharing ``_compile_slots`` and the top-level ``audit.sqlite`` ledger.
    """

    def __init__(
        self,
        factory,
        *,
        config: RuntimeConfig | None = None,
        _compile_slots: threading.Semaphore | None = None,
        _is_tenant_child: bool = False,
    ) -> None:
        self._factory = factory
        self._is_tenant_child = _is_tenant_child
        self._guard = threading.Lock()
        self._closing = False
        self._tenants: dict[str, RuntimeHost] = {}
        self._tenant_dirs: dict[Path, str] = {}
        self._user_locks: dict[str, threading.Lock] = {}
        self._bg: dict[str, dict] = {}
        self._bg_pool: ThreadPoolExecutor | None = None
        self.audit: AuditLedger | None = None

        if (
            config is not None
            and not _is_tenant_child
            and getattr(config, "tenant_isolation", "shared") == "per_user"
        ):
            self._init_per_user(config, _compile_slots)
            return

        self._owner: ThreadPoolExecutor | None = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="mr-mem-owner"
        )
        self.runtime: MemoryRuntime | None = self._owner.submit(
            self._invoke_root_factory, config
        ).result()
        self.config: RuntimeConfig = self.runtime.config

        if (
            not _is_tenant_child
            and getattr(self.config, "tenant_isolation", "shared") == "per_user"
        ):
            cfg = self.config
            try:
                self._owner.submit(self.runtime.close).result()
            finally:
                self._owner.shutdown(wait=True)
            self._owner = None
            self.runtime = None
            self._init_per_user(cfg, _compile_slots)
            return

        self._tenant_isolation = "shared"
        concurrency = getattr(self.config, "compile_concurrency", 1)
        self._compile_slots = _compile_slots or threading.Semaphore(max(1, concurrency))
        # background compile (config background_compile): Add returns once the raw text is
        # stored and searchable; a user's due windows compile here, one user at a time per user
        self._background = getattr(self.config, "background_compile", None)
        self._bg_pool = (
            ThreadPoolExecutor(max(2, 2 * concurrency), thread_name_prefix="mr-mem-compile")
            if self._background
            else None
        )
        if not _is_tenant_child:
            self.audit = AuditLedger(Path(self.config.data_dir) / "audit.sqlite")
        if self._background:
            # after a restart nothing would kick a user whose Adds are all in: what was left to
            # compile waited for that user's first Search, which then found only raw hits
            for user in self.call(self.runtime.source.users_with_pending):
                self._kick(user)

    def _invoke_root_factory(self, config: RuntimeConfig | None) -> MemoryRuntime:
        if config is not None and self._factory_accepts_config():
            return self._factory(config)
        return self._factory()

    def _factory_accepts_config(self) -> bool:
        try:
            sig = inspect.signature(self._factory)
        except (TypeError, ValueError):
            return False
        params = [
            p
            for p in sig.parameters.values()
            if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        ]
        if params:
            return True
        return any(p.kind == p.VAR_POSITIONAL for p in sig.parameters.values())

    def _init_per_user(
        self, config: RuntimeConfig, _compile_slots: threading.Semaphore | None
    ) -> None:
        self._tenant_isolation = "per_user"
        self.config = config
        self._owner = None
        self.runtime = None
        concurrency = getattr(config, "compile_concurrency", 1)
        self._compile_slots = _compile_slots or threading.Semaphore(max(1, concurrency))
        self._background = getattr(config, "background_compile", None)
        root = Path(config.data_dir)
        existed = root.exists()
        root.mkdir(parents=True, exist_ok=True)
        if not existed and os.name != "nt":
            os.chmod(root, 0o700)
        self.audit = AuditLedger(root / "audit.sqlite")

    def _build_tenant_runtime(self, tenant_cfg: RuntimeConfig) -> MemoryRuntime:
        if self._factory_accepts_config():
            return self._factory(tenant_cfg)
        return MemoryRuntime(tenant_cfg)

    def _open_tenant_dir(self, user_id: str, tdir: Path) -> RuntimeHost:
        tenants_root = Path(self.config.data_dir) / "tenants"
        if not tenants_root.exists():
            tenants_root.mkdir(parents=True, exist_ok=True)
            if os.name != "nt":
                os.chmod(tenants_root, 0o700)
        existed = tdir.exists()
        tdir.mkdir(parents=True, exist_ok=True)
        if not existed and os.name != "nt":
            os.chmod(tdir, 0o700)
        tcfg = replace(self.config, data_dir=tdir, tenant_isolation="shared")
        child = RuntimeHost(
            lambda c=tcfg: self._build_tenant_runtime(c),
            _compile_slots=self._compile_slots,
            _is_tenant_child=True,
        )
        self._tenants[user_id] = child
        self._tenant_dirs[tdir.resolve()] = user_id
        return child

    def _tenant_host(self, user_id: str) -> RuntimeHost:
        if self._tenant_isolation != "per_user":
            return self
        if not isinstance(user_id, str) or not user_id.strip():
            raise InvalidRequest("user_id must be a nonempty string")
        with self._guard:
            if self._closing:
                raise RuntimeError("RuntimeHost is closing")
            child = self._tenants.get(user_id)
            if child is not None:
                return child
            tdir = tenant_data_dir(self.config.data_dir, user_id)
            return self._open_tenant_dir(user_id, tdir)

    def _tenant_host_if_exists(self, user_id: str) -> RuntimeHost | None:
        if self._tenant_isolation != "per_user":
            return self
        if not isinstance(user_id, str) or not user_id.strip():
            raise InvalidRequest("user_id must be a nonempty string")
        with self._guard:
            if self._closing:
                raise RuntimeError("RuntimeHost is closing")
            child = self._tenants.get(user_id)
            if child is not None:
                return child
            tdir = tenant_data_dir(self.config.data_dir, user_id)
            if not tdir.is_dir():
                return None
            if not (
                (tdir / "aml_source.sqlite").is_file()
                or (tdir / "memory.sqlite").is_file()
            ):
                return None
            return self._open_tenant_dir(user_id, tdir)

    def _discover_existing_tenants(self) -> list[RuntimeHost]:
        if self._tenant_isolation != "per_user":
            return [self]
        tenants_root = Path(self.config.data_dir) / "tenants"
        if tenants_root.is_dir():
            for entry in sorted(tenants_root.iterdir()):
                if not entry.is_dir():
                    continue
                if not (
                    (entry / "aml_source.sqlite").is_file()
                    or (entry / "memory.sqlite").is_file()
                ):
                    continue
                resolved = entry.resolve()
                with self._guard:
                    if self._closing or resolved in self._tenant_dirs:
                        continue
                    uid = self._probe_tenant_user_id(entry) or entry.name
                    if uid in self._tenants:
                        self._tenant_dirs[resolved] = uid
                        continue
                    self._open_tenant_dir(uid, entry)
        with self._guard:
            return list(self._tenants.values())

    @staticmethod
    def _probe_tenant_user_id(tdir: Path) -> str | None:
        src = tdir / "aml_source.sqlite"
        if not src.is_file():
            return None
        try:
            con = sqlite3.connect(src.resolve().as_uri() + "?mode=ro", uri=True)
            try:
                for table in ("messages", "requests"):
                    row = con.execute(f"SELECT user_id FROM {table} LIMIT 1").fetchone()
                    if row and isinstance(row[0], str) and row[0].strip():
                        return row[0]
            finally:
                con.close()
        except (sqlite3.Error, OSError):
            return None
        return None

    def call(self, fn, *args, **kwargs):
        assert self._owner is not None
        return self._owner.submit(fn, *args, **kwargs).result()

    def _user_lock(self, payload: object) -> threading.Lock:
        user = str(payload.get("user_id")) if isinstance(payload, dict) else ""
        with self._guard:
            return self._user_locks.setdefault(user, threading.Lock())

    def add(self, payload: object) -> dict:
        if self._tenant_isolation == "per_user":
            if not isinstance(payload, dict):
                raise InvalidRequest("JSON object required")
            return self._tenant_host(payload.get("user_id")).add(payload)
        runtime = self.runtime
        arrived = time.monotonic()
        self._warm_add(payload)
        if self._background:
            # stored and searchable before this returns (AML's Add contract); the compile of the
            # windows now due goes on in the background (a 20-second gateway cut synchronous Adds)
            job = self.call(runtime.prepare_add, payload)
            request = job if isinstance(job, dict) else job.request
            if isinstance(payload, dict) and isinstance(payload.get("user_id"), str):
                self._kick(payload["user_id"])
                self._backpressure(payload["user_id"], arrived)
            if isinstance(job, dict):
                return job
            from mr_mem_aml.runtime import _echo

            return {**_echo(request), "blocks": 0}
        with self._user_lock(payload):
            job = self.call(runtime.prepare_add, payload)
            if isinstance(job, dict):
                return job
            # as MemoryRuntime.add: every window now due, in turn; the raw text is stored and
            # searchable already, so a window that fails is counted and left to the next Add or
            # the flush, and Add still answers as AML's contract asks
            from mr_mem_aml.runtime import _echo

            request, blocks = job.request, 0
            if self._run_episodes(request["user_id"], final=False):
                # the episodes took the backlog: what is due now starts after them
                job = self.call(
                    runtime._window_job, request["user_id"], final=False, request=request
                )
            while job is not None:
                try:
                    with self._compile_slots:
                        compiled = runtime.compile_job(job)
                    blocks += self._finish(job, compiled)["blocks"]
                except CompileTransient:
                    raise  # 503 with Retry-After; never 200 over a window left half done
                except CompileFailed as exc:
                    runtime.window_failures += 1
                    log.warning(
                        "window %s not compiled yet: %s",
                        job.window[0],
                        sanitize_log_text(exc, limit=300),
                    )
                    break
                job = self.call(
                    runtime._window_job, request["user_id"], final=False, request=request
                )
            return {**_echo(request), "blocks": blocks}

    def _finish(self, job, compiled) -> dict:
        """runtime.finish_steps: its store work on the owner thread, its model calls (step 2,
        threads, summaries) off it, each under a compile slot, so users place in parallel and
        calls that need nothing of each other go together."""
        return self._drive_steps(self.runtime.finish_steps(job, compiled))

    def _run_episodes(self, user: str, final: bool) -> int:
        """A backlog of two or more episodes (runtime.plan_episodes): each episode compiled on
        its own, whole step 1 + step 2, its windows in order, strictly serially in chronological
        order for the same user so each later episode sees the cross-session STEPS, settles,
        updates, contradicts, and forgets stored by earlier episodes. Different users still
        compile concurrently via `self._compile_slots`. Called under the user's lock. Returns
        the number of windows compiled."""
        runtime = self.runtime
        episodes = self.call(runtime.plan_episodes, user, final)
        if len(episodes) < 2:
            return 0

        def run(episode) -> int:
            done = 0
            while (
                job := self.call(
                    runtime._window_job, user, final=True, archive=True,
                    within=episode, parallel=True,
                )
            ) is not None:
                with self._compile_slots:
                    compiled = runtime.compile_job(job)
                self._finish(job, compiled)
                done += 1
            return done

        windows = 0
        # oldest first, strictly serial per user so cross-session causal visibility is 100% intact
        ordered = sorted(episodes, key=lambda e: e[0])
        for episode in ordered:
            try:
                windows += run(episode)
            except CompileTransient:
                raise
            except CompileFailed as exc:
                # raw stays searchable; the episode's rest goes to the next pass
                runtime.window_failures += 1
                log.warning(
                    "episode of %s not compiled yet: %s", user, sanitize_log_text(exc, limit=300)
                )
        return windows

    def _drive_steps(self, steps):
        sent, thrown = None, None
        while True:
            try:
                call = (
                    self.call(steps.throw, thrown)
                    if thrown is not None
                    else self.call(steps.send, sent)
                )
            except StopIteration as done:
                return done.value
            try:
                if isinstance(call, list):
                    with ThreadPoolExecutor(len(call)) as pool:
                        sent = [f.result() for f in [pool.submit(self._slotted, c) for c in call]]
                else:
                    sent = self._slotted(call)
                thrown = None
            except Exception as exc:  # noqa: BLE001 - handed back to the step that asked
                sent, thrown = None, exc

    def _slotted(self, call):
        with self._compile_slots:
            return call[0](*call[1:])

    def _backpressure(self, user: str, arrived: float) -> None:
        """background_compile.max_backlog: while more than this many characters of the user's
        history wait for a compile window, the Add (already stored) waits until add_wait seconds
        after it arrived and then answers 503 (counted from the arrival: counted from the store,
        an Add whose store took 10 seconds ran past the gateway's 20); AML retries it (Add: up to
        32 attempts), the retry replays as done.
        Ingestion so keeps the pace of compiling, as when Add compiled itself: otherwise a long
        history was all written in minutes, and its Searches came while most of it was still
        uncompiled (a window takes ~20 s; a 1M-token history has ~60)."""
        limit = (self._background or {}).get("max_backlog")
        if not limit:
            return
        # in messages as well: short messages close windows at max_messages long before the
        # characters reach the limit
        cap = 2 * int(self.runtime.config.compile_window.get("max_messages") or 10**9)
        deadline = arrived + float(self._background.get("add_wait", 12))

        def over() -> bool:
            chars, count = self.call(self.runtime.source.pending_size, user)
            return chars > limit or count > cap

        while over():
            if time.monotonic() >= deadline:
                raise RetryableError("compiling this user's earlier history; retry the Add")
            time.sleep(0.5)

    def _warm_add(self, payload: object) -> None:
        """The vectors of an Add's raw units, fetched on this request thread into the embedding
        cache before the store runs on the owner thread: there the embedding call held every
        other user's Add and Search behind it (Smoke: Adds up to 27 seconds, cut by the gateway)."""
        embedding = self.runtime.embedding
        if self.runtime.raw is None or embedding is None or not hasattr(embedding, "embed_many"):
            return
        from mr_mem_aml.raw_arm import unit_texts
        from mr_mem_aml.runtime import validate_add

        try:
            texts = unit_texts(
                validate_add(payload, privacy=self.runtime.config.privacy)["messages"]
            )
        except InvalidRequest:
            return  # the store answers it
        try:
            embedding.embed_many(texts)
        except Exception as exc:  # noqa: BLE001 - the store embeds it itself
            log.warning("add vectors not prefetched: %s", type(exc).__name__)

    def _warm(self, payload: object) -> None:
        """The query's vector, fetched on this request thread into the embedding cache before
        the Search runs on the owner thread (which then reads it locally): one embedding call
        on the owner thread held every other user's Search and Add behind it."""
        embedding = self.runtime.embedding
        if (
            embedding is None
            or not hasattr(embedding, "embed_many")
            or not isinstance(payload, dict)
        ):
            return
        query, options = payload.get("query"), payload.get("options")
        if not isinstance(query, str) or not query.strip():
            return
        text = query.strip()
        if self.runtime.config.append_options and isinstance(options, list) and options:
            text = text + "\n" + "\n".join(str(o) for o in options)
        try:
            embedding.embed_many([text[:4096]])
        except Exception as exc:  # noqa: BLE001 - the Search embeds it itself
            log.warning("query vector not prefetched: %s", type(exc).__name__)

    def _kick(self, user: str, final: bool = False) -> threading.Event:
        """Have the user's due windows compiled in the background (``final``: the tail too, as
        flush does); returns the event set when the user's compiling is idle again. An Add with
        no Add after it for ``idle_tail`` seconds has the tail compiled, so a Search seldom
        finds anything left to compile."""
        with self._guard:
            if self._closing:  # nothing new is scheduled once the host is closing
                done = threading.Event()
                done.set()
                return done
            state = self._bg.setdefault(
                user,
                {
                    "running": False,
                    "again": False,
                    "final": False,
                    "idle": threading.Event(),
                    "timer": None,
                },
            )
            if state["timer"] is not None and not final:
                state["timer"].cancel()
                state["timer"] = None
            state["final"] = state["final"] or final
            if state["running"]:
                state["again"] = True
                return state["idle"]
            state["running"] = True
            state["idle"].clear()
        self._bg_pool.submit(self._drain, user)
        return state["idle"]

    def _compiling(self, user: str) -> threading.Event | None:
        """The event set when the compiling under way for the user ends; None when there is none."""
        with self._guard:
            state = self._bg.get(user)
            return state["idle"] if state is not None and state["running"] else None

    def _drain(self, user: str) -> None:
        runtime, state = self.runtime, self._bg[user]
        while True:
            with self._guard:
                final, state["final"], state["again"] = state["final"], False, False
            try:
                with self._user_lock({"user_id": user}):
                    self._run_episodes(user, final)
                    while (
                        job := self.call(runtime._window_job, user, final=final, archive=False)
                    ) is not None:
                        with self._compile_slots:
                            compiled = runtime.compile_job(job)
                        self._finish(job, compiled)
            except Exception as exc:  # noqa: BLE001 - raw stays searchable; the next kick retries
                runtime.window_failures += 1
                log.warning(
                    "background compile of %s stopped: %s", user, sanitize_log_text(exc, limit=300)
                )
            with self._guard:
                if state["again"] or state["final"]:
                    continue
                state["running"] = False
                state["idle"].set()
                if not final and not self._closing:  # no Add for a while: compile the tail
                    timer = threading.Timer(
                        float(self._background.get("idle_tail", 30)), self._kick, (user, True)
                    )
                    timer.daemon = True
                    state["timer"] = timer
                    timer.start()
                return

    def search(
        self,
        payload: object,
        mode: str | None,
        *,
        policy_profile: str | None = None,
        abstract_only: bool = False,
    ) -> dict:
        if policy_profile is not None:
            policy_profile = policy_profile.strip()
            if policy_profile not in POLICY_PROFILES:
                raise InvalidRequest(
                    "X-MRMem-Policy-Profile must be 'aml_benchmark' or 'production_assistant'"
                )
        if self._tenant_isolation == "per_user":
            if not isinstance(payload, dict):
                raise InvalidRequest("JSON object required")
            return self._tenant_host(payload.get("user_id")).search(
                payload, mode, policy_profile=policy_profile, abstract_only=abstract_only
            )
        runtime = self.runtime
        if (
            runtime.config.compile_before_search
            and isinstance(payload, dict)
            and isinstance(payload.get("user_id"), str)
        ):
            if self._background:  # answer within search_wait
                # closing the tail is the natural breakpoint's business (idle_tail), not a
                # Search's: a stream of Add and Search cut every window to a few messages. The
                # tail not compiled yet is found by the raw search
                if self._background.get("search_closes_tail", True):
                    idle = self._kick(payload["user_id"], final=True)
                else:
                    idle = self._compiling(payload["user_id"])
                if idle is not None:
                    idle.wait(float(self._background.get("search_wait", 15)))
            else:
                self.flush(payload["user_id"])  # nothing to do once the history is compiled
        self._warm(payload)
        found = self.call(
            runtime.search,
            payload,
            mode=mode,
            policy_profile=policy_profile,
            abstract_only=abstract_only,
        )
        if (
            not abstract_only
            and runtime.decision is not None
            and runtime.decision.notes
            and (mode or runtime.config.search_mode) == "path_a"
        ):
            data = found.get("data") or []
            only_meta = bool(data) and all(
                str(item.get("id") or "").startswith("meta:") for item in data
            )
            if not only_meta:
                # the decision model's calls off the owner thread; the hits read on it
                question, hits, lang = self.call(runtime.decision_hits, payload)
                if hits:
                    note = runtime.decision.note(question, hits, lang)
                    if note:
                        from mr_mem_aml.runtime import _within

                        first = data[0]["score"] if data else 0.0
                        # within top_k, the furthest stretch summary out first
                        found["data"] = _within(
                            [
                                {
                                    "id": "decision-note",
                                    "content": note,
                                    "score": float(first) + 1.0,
                                },
                                *data,
                            ],
                            payload.get("top_k", 100),
                        )
        return found

    def discover(self, payload: object) -> dict:
        if self._tenant_isolation == "per_user":
            if not isinstance(payload, dict):
                raise InvalidRequest("JSON object required")
            return self._tenant_host(payload.get("user_id")).discover(payload)
        runtime = self.runtime
        if (
            runtime.config.compile_before_search
            and isinstance(payload, dict)
            and isinstance(payload.get("user_id"), str)
        ):
            if self._background:
                idle = (
                    self._kick(payload["user_id"], final=True)
                    if self._background.get("search_closes_tail", True)
                    else self._compiling(payload["user_id"])
                )
                if idle is not None:
                    idle.wait(float(self._background.get("search_wait", 15)))
            else:
                self.flush(payload["user_id"])
        self._warm(payload)
        return self.call(runtime.discover_logic, payload)

    def consolidate_sleep(self, payload: object) -> dict:
        """Zero-LLM background Stage D sleep consolidation for one tenant."""
        if not isinstance(payload, dict):
            raise InvalidRequest("JSON object required")
        user_id = payload.get("user_id")
        if not isinstance(user_id, str) or not user_id.strip():
            raise InvalidRequest("user_id must be a nonempty string")
        if self._tenant_isolation == "per_user":
            child = self._tenant_host_if_exists(user_id)
            if child is None:
                return {
                    "status": "ok",
                    "user_id": user_id.strip(),
                    "as_of": str(payload.get("as_of") or "2099-12-31T23:59:59+00:00"),
                    "active_blocks": 0,
                    "mature_lines": 0,
                    "stage_d_sibling_nodes": 0,
                    "uncovered_cross_session_drift_pairs": [],
                }
            return child.consolidate_sleep(payload)
        return self.call(self.runtime.consolidate_sleep, payload)

    def export_memories(
        self, payload: object, *, policy_profile: str | None = None
    ) -> dict:
        if self._tenant_isolation == "per_user":
            from mr_mem_aml.export_api import validate_export_memories

            req = validate_export_memories(
                payload,
                default_policy_profile=self.config.policy_profile,
                policy_profile=policy_profile,
            )
            child = self._tenant_host_if_exists(req["user_id"])
            if child is None:
                return {
                    "user_id": req["user_id"],
                    "as_of": req["cutoff"].isoformat(),
                    "policy_profile": req["policy_profile"],
                    "total": 0,
                    "offset": req["offset"],
                    "limit": req["limit"],
                    "data": [],
                }
            return child.export_memories(payload, policy_profile=policy_profile)
        return self.call(
            self.runtime.export_memories, payload, policy_profile=policy_profile
        )

    def export_segments(
        self, payload: object, *, policy_profile: str | None = None
    ) -> dict:
        if self._tenant_isolation == "per_user":
            from mr_mem_aml.export_api import validate_export_segments

            req = validate_export_segments(
                payload,
                default_policy_profile=self.config.policy_profile,
                policy_profile=policy_profile,
            )
            child = self._tenant_host_if_exists(req["user_id"])
            if child is None:
                return {
                    "user_id": req["user_id"],
                    "as_of": req["cutoff"].isoformat(),
                    "policy_profile": req["policy_profile"],
                    "total": 0,
                    "offset": req["offset"],
                    "limit": req["limit"],
                    "data": [],
                }
            return child.export_segments(payload, policy_profile=policy_profile)
        return self.call(
            self.runtime.export_segments, payload, policy_profile=policy_profile
        )

    def export_evidence(
        self, payload: object, *, policy_profile: str | None = None
    ) -> dict:
        if self._tenant_isolation == "per_user":
            from mr_mem_aml.export_api import validate_export_evidence

            req = validate_export_evidence(
                payload,
                default_policy_profile=self.config.policy_profile,
                policy_profile=policy_profile,
            )
            child = self._tenant_host_if_exists(req["user_id"])
            if child is None:
                return {
                    "user_id": req["user_id"],
                    "as_of": req["cutoff"].isoformat(),
                    "policy_profile": req["policy_profile"],
                    "total": 0,
                    "data": [],
                }
            return child.export_evidence(payload, policy_profile=policy_profile)
        return self.call(
            self.runtime.export_evidence, payload, policy_profile=policy_profile
        )

    def purge(self, payload: object) -> dict:
        """Six-layer physical cascade purge for a user, session, or specific record_ids."""
        if not isinstance(payload, dict):
            raise InvalidRequest("JSON object required")
        user_id = payload.get("user_id")
        if not isinstance(user_id, str) or not user_id.strip():
            raise InvalidRequest("user_id must be a nonempty string")
        if self._tenant_isolation == "per_user":
            return self._tenant_host(user_id).purge(payload)
        session_id = payload.get("session_id")
        record_ids = payload.get("record_ids")
        with self._user_lock({"user_id": user_id}):
            return self.call(
                self.runtime.purge,
                user_id,
                session_id=session_id,
                record_ids=record_ids,
            )

    def flush(self, user_id: str | None = None) -> dict:
        """Compile what is left of one user's history (or every user's), tail included: as Add does,
        under that user's lock with the model call off the owner thread, so a user still adding
        is never compiled from two threads at once."""
        if self._tenant_isolation == "per_user":
            if user_id:
                return self._tenant_host(user_id).flush(user_id)
            windows = 0
            for child in self._discover_existing_tenants():
                windows += int(child.flush().get("windows", 0))
            return {"status": "ok", "windows": windows}
        runtime = self.runtime
        users = [user_id] if user_id else list(self.call(runtime.source.users_to_flush))
        windows = 0
        for user in users:
            with self._user_lock({"user_id": user}):
                windows += self._run_episodes(user, final=True)
                while (
                    job := self.call(runtime._window_job, user, final=True, archive=True)
                ) is not None:
                    with self._compile_slots:
                        compiled = runtime.compile_job(job)
                    self._finish(job, compiled)
                    windows += 1
                self._drive_steps(runtime.close_open_stretches(user))
                if runtime.index is not None:
                    from mr_mem_aml.source_store import user_scope

                    self.call(runtime.index.retry_pending_logic, user_scope(user))
        return {"status": "ok", "windows": windows}

    def health(self) -> dict:
        audit_info = None
        if self.audit is not None:
            chain_ok, entries, _ = self.audit.verify_chain()
            audit_info = {"entries": entries, "chain_ok": chain_ok}
        if self._tenant_isolation == "per_user":
            tenants = self._discover_existing_tenants()
            sub_healths = [child.health() for child in tenants]
            bg_info = (
                {
                    "users_compiling": sum(
                        int((h.get("background_compile") or {}).get("users_compiling", 0))
                        for h in sub_healths
                    ),
                    "window_failures": sum(
                        int((h.get("background_compile") or {}).get("window_failures", 0))
                        for h in sub_healths
                    ),
                }
                if self._background
                else {"configured": False}
            )
            body = {
                "status": "ok",
                "search_mode": self.config.search_mode,
                "policy_profile": self.config.policy_profile,
                "dense": self.config.embedding is not None,
                "hyde": self.config.hyde,
                "compile_concurrency": self.config.compile_concurrency,
                "tenant_isolation": "per_user",
                "tenants": len(tenants),
                "windows_deferred": sum(int(h.get("windows_deferred", 0)) for h in sub_healths),
                "compile_failed_kept_raw": sum(
                    int(h.get("compile_failed_kept_raw", 0)) for h in sub_healths
                ),
                "compile_rejected": sum(int(h.get("compile_rejected", 0)) for h in sub_healths),
                "compile_capped": sum(int(h.get("compile_capped", 0)) for h in sub_healths),
                "stretch_calls": sum(int(h.get("stretch_calls", 0)) for h in sub_healths),
                "stretch_skipped_no_bp": sum(
                    int(h.get("stretch_skipped_no_bp", 0)) for h in sub_healths
                ),
                "decision": {"configured": bool(self.config.decision)},
                "background_compile": bg_info,
            }
            if audit_info is not None:
                body["audit"] = audit_info
            return body
        runtime = self.runtime
        config = runtime.config
        deferred = self.call(runtime.source.deferred_windows)
        body = {
            "status": "ok",
            "search_mode": config.search_mode,
            "policy_profile": config.policy_profile,
            "dense": runtime.index is not None,
            "hyde": config.hyde,
            "compile_concurrency": config.compile_concurrency,
            "tenant_isolation": "shared",
            # windows refused or failing validation, passed over until `mr-mem-aml backfill`
            "windows_deferred": len(deferred),
            # compiles that failed after their retries (e.g. output cut at max_tokens) and kept
            # only their raw text, and those the endpoint refused: 0 window_failures alone hid them
            "compile_failed_kept_raw": runtime.compile_failed_kept_raw,
            "compile_rejected": runtime.compile_rejected,
            "compile_capped": runtime.compile_capped,
            "stretch_calls": runtime.stretch_calls,
            "stretch_skipped_no_bp": runtime.stretch_skipped_no_bp,
            "decision": runtime.decision.health() if runtime.decision else {"configured": False},
            "background_compile": (
                {
                    "users_compiling": sum(s["running"] for s in list(self._bg.values())),
                    "window_failures": runtime.window_failures,
                }
                if self._background
                else {"configured": False}
            ),
        }
        if audit_info is not None:
            body["audit"] = audit_info
        return body

    def close(self) -> None:
        if self._tenant_isolation == "per_user":
            with self._guard:
                self._closing = True
                children = list(self._tenants.values())
                self._tenants.clear()
                self._tenant_dirs.clear()
            for child in children:
                child.close()
            if self.audit is not None:
                self.audit.close()
            return
        if self._bg_pool is not None:
            with self._guard:
                self._closing = True
                for state in self._bg.values():
                    if state["timer"] is not None:
                        state["timer"].cancel()
            # a window cut short recompiles from its journal at the next start
            self._bg_pool.shutdown(wait=False, cancel_futures=True)
        try:
            if self.runtime is not None and self._owner is not None:
                self.call(self.runtime.close)
        finally:
            if self._owner is not None:
                self._owner.shutdown(wait=True)
            if self.audit is not None:
                self.audit.close()


def _query_sha16(payload: object) -> str:
    raw_q = payload.get("query", "") if isinstance(payload, dict) else ""
    return hashlib.sha256(str(raw_q).encode("utf-8")).hexdigest()[:16]


def _int_field(res: Mapping[str, object], key: str) -> int:
    val = res.get(key, 0)
    return int(val) if isinstance(val, (int, float, str)) and not isinstance(val, bool) else 0


def _len_field(res: Mapping[str, object], key: str) -> int:
    val = res.get(key)
    if isinstance(val, (Sequence, Mapping)) and not isinstance(val, (str, bytes)):
        return len(val)
    return 0


def _material_id_field(res: Mapping[str, object]) -> str:
    mat = res.get("material")
    return str(mat.get("material_id") or "") if isinstance(mat, Mapping) else ""


@dataclass(frozen=True)
class _TrueSpanRouteSpec:
    dispatch: Callable[..., dict[str, Any]]
    audit_event: str
    forbid_abstract_only: bool = False
    forbid_disallow_raw_spans: bool = False
    fallback_audit_user_from_res: bool = False
    pass_principal: bool = False
    audit_target_pool: bool = False
    audit_meta_fn: Callable[[object, Mapping[str, object], str, int], dict[str, object]] = (
        lambda _p, _r, _rt, ms: {"ms": ms}
    )


def _consensus_pool_field(p: object, res: Mapping[str, object]) -> str:
    raw_p = p.get("pool_id") if isinstance(p, dict) else ""
    return str(res.get("pool_id") or raw_p or "")


def _dispatch_truespan_search(svc: Any, p: Any, rt: str, pr: Principal) -> dict[str, Any]:
    sig = inspect.signature(svc.search)
    if "principal" in sig.parameters or any(
        param.kind == inspect.Parameter.VAR_KEYWORD for param in sig.parameters.values()
    ):
        return svc.search(p, enforced_read_tier=rt, principal=pr)
    return svc.search(p, enforced_read_tier=rt)


_TRUESPAN_POST_ROUTES: dict[str, _TrueSpanRouteSpec] = {
    "/v1/memory/add": _TrueSpanRouteSpec(
        dispatch=lambda svc, p, _rt: svc.add(p),
        audit_event="add",
        fallback_audit_user_from_res=True,
        audit_meta_fn=lambda _p, res, _rt, ms: {
            "window_id": str(res.get("window_id") or ""),
            "span_count": _int_field(res, "span_count"),
            "idempotent_hit": bool(res.get("idempotent_hit", False)),
            "deferred_compile": bool(res.get("deferred_compile", False)),
            "admission_path": str(res.get("admission_path") or ""),
            "compiler_llm_calls": _int_field(res, "compiler_llm_calls"),
            "ms": ms,
        },
    ),
    "/v1/memory/search": _TrueSpanRouteSpec(
        dispatch=_dispatch_truespan_search,
        audit_event="search",
        pass_principal=True,
        audit_meta_fn=lambda p, res, rt, ms: {
            "summary_count": _len_field(res, "summaries"),
            "span_count": _len_field(res, "spans"),
            "query_sha256_16": _query_sha16(p),
            "read_tier": str(res.get("read_tier") or rt),
            **(
                {"consensus_pools": list((res.get("consensus_view") or {}).get("pools") or ())}
                if isinstance(res.get("consensus_view"), Mapping)
                else {}
            ),
            "ms": ms,
        },
    ),
    "/v1/memory/session_search": _TrueSpanRouteSpec(
        dispatch=lambda svc, p, rt: svc.session_search(p, enforced_read_tier=rt),
        audit_event="search",
        audit_meta_fn=lambda p, res, rt, ms: {
            "mode": "session_search",
            "window_count": _len_field(res, "windows"),
            "returned_turns": _int_field(res, "returned_turns"),
            "query_sha256_16": _query_sha16(p),
            "read_tier": rt,
            "ms": ms,
        },
    ),
    "/v1/memory/export_timeline": _TrueSpanRouteSpec(
        dispatch=lambda svc, p, rt: svc.export_timeline(p, enforced_read_tier=rt),
        audit_event="export_timeline",
        audit_meta_fn=lambda _p, res, rt, ms: {
            "block_count": _len_field(res, "blocks"),
            "span_count": _len_field(res, "spans"),
            "stretch_count": _len_field(res, "stretches"),
            "tree_count": _len_field(res, "project_trees"),
            "read_tier": rt,
            "ms": ms,
        },
    ),
    "/v1/memory/tree": _TrueSpanRouteSpec(
        dispatch=lambda svc, p, rt: svc.tree_mount(p, enforced_read_tier=rt),
        audit_event="tree_mount",
        audit_meta_fn=lambda _p, res, rt, ms: {
            "stable_key": str(res.get("stable_key") or ""),
            "contract_count": _len_field(res, "trunk_contracts"),
            "frontier_count": _len_field(res, "active_frontier"),
            "read_tier": str(res.get("read_tier") or rt),
            "ms": ms,
        },
    ),
    "/v1/memory/sleep": _TrueSpanRouteSpec(
        dispatch=lambda svc, p, _rt: svc.sleep(p),
        audit_event="sleep",
        audit_meta_fn=lambda _p, res, _rt, ms: {
            "healthy": bool(res.get("healthy", True)),
            "ms": ms,
        },
    ),
    "/v1/memory/sleep/prepare": _TrueSpanRouteSpec(
        dispatch=lambda svc, p, _rt: svc.sleep_prepare(p),
        audit_event="sleep_prepare",
        forbid_abstract_only=True,
        audit_meta_fn=lambda _p, res, _rt, ms: {
            "stage": str(res.get("stage") or ""),
            "task_count": _len_field(res, "tasks"),
            "ms": ms,
        },
    ),
    "/v1/memory/sleep/commit": _TrueSpanRouteSpec(
        dispatch=lambda svc, p, _rt: svc.sleep_commit(p),
        audit_event="sleep_commit",
        forbid_abstract_only=True,
        audit_meta_fn=lambda _p, res, _rt, ms: {
            "stage": str(res.get("stage") or ""),
            "ok": bool(res.get("ok", False)),
            "ms": ms,
        },
    ),
    "/v1/memory/purge": _TrueSpanRouteSpec(
        dispatch=lambda svc, p, _rt: svc.purge(p),
        audit_event="purge",
        fallback_audit_user_from_res=True,
        audit_meta_fn=lambda _p, res, _rt, ms: {
            "purged_spans": _int_field(res, "purged_spans"),
            "purged_sbs": _int_field(res, "purged_sbs"),
            "trimmed_sbs": _int_field(res, "trimmed_sbs"),
            "ms": ms,
        },
    ),
    "/v1/memory/inspirations/reserve": _TrueSpanRouteSpec(
        dispatch=lambda svc, p, rt: svc.reserve_inspiration(p, enforced_read_tier=rt),
        audit_event="inspiration_reserve",
        forbid_abstract_only=True,
        forbid_disallow_raw_spans=True,
        audit_meta_fn=lambda p, res, _rt, ms: {
            "wake_id": str(p.get("wake_id") or "") if isinstance(p, dict) else "",
            "reserved": res.get("material") is not None,
            "material_id": _material_id_field(res),
            "ms": ms,
        },
    ),
    "/v1/memory/inspirations/consume": _TrueSpanRouteSpec(
        dispatch=lambda svc, p, rt: svc.consume_inspiration(p, enforced_read_tier=rt),
        audit_event="inspiration_consume",
        forbid_abstract_only=True,
        forbid_disallow_raw_spans=True,
        audit_meta_fn=lambda p, res, _rt, ms: {
            "wake_id": str(p.get("wake_id") or "") if isinstance(p, dict) else "",
            "material_id": str(res.get("material_id") or ""),
            "ms": ms,
        },
    ),
    "/v1/memory/inspirations/release": _TrueSpanRouteSpec(
        dispatch=lambda svc, p, rt: svc.release_inspiration(p, enforced_read_tier=rt),
        audit_event="inspiration_release",
        forbid_abstract_only=True,
        forbid_disallow_raw_spans=True,
        audit_meta_fn=lambda p, res, _rt, ms: {
            "wake_id": str(p.get("wake_id") or "") if isinstance(p, dict) else "",
            "material_id": str(res.get("material_id") or ""),
            "ms": ms,
        },
    ),
    "/v1/memory/inspirations/dismiss": _TrueSpanRouteSpec(
        dispatch=lambda svc, p, rt: svc.dismiss_inspiration(p, enforced_read_tier=rt),
        audit_event="inspiration_dismiss",
        forbid_abstract_only=True,
        forbid_disallow_raw_spans=True,
        audit_meta_fn=lambda p, res, _rt, ms: {
            "material_id": str(p.get("material_id") or "") if isinstance(p, dict) else "",
            "dismissed": bool(res.get("dismissed", False)),
            "pair_sig": str(res.get("pair_sig") or ""),
            "ms": ms,
        },
    ),
    "/v1/memory/inspirations/reopen": _TrueSpanRouteSpec(
        dispatch=lambda svc, p, rt: svc.reopen_inspiration_rejection(p, enforced_read_tier=rt),
        audit_event="inspiration_reopen",
        forbid_abstract_only=True,
        forbid_disallow_raw_spans=True,
        audit_meta_fn=lambda p, res, _rt, ms: {
            "rejection_id": str(p.get("rejection_id") or "") if isinstance(p, dict) else "",
            "reopened": bool(res.get("reopened", False)),
            "ms": ms,
        },
    ),
    "/v1/memory/derivations/retract": _TrueSpanRouteSpec(
        dispatch=lambda svc, p, rt: svc.retract_derivation(p, enforced_read_tier=rt),
        audit_event="derivation_retract",
        forbid_abstract_only=True,
        forbid_disallow_raw_spans=True,
        audit_meta_fn=lambda p, res, _rt, ms: {
            "artifact_kind": str(p.get("artifact_kind") or "") if isinstance(p, dict) else "",
            "retracted": bool(res.get("retracted", False)),
            "ms": ms,
        },
    ),
    "/v1/memory/derivations/reopen": _TrueSpanRouteSpec(
        dispatch=lambda svc, p, rt: svc.reopen_derivation(p, enforced_read_tier=rt),
        audit_event="derivation_reopen",
        forbid_abstract_only=True,
        forbid_disallow_raw_spans=True,
        audit_meta_fn=lambda p, res, _rt, ms: {
            "rejection_id": str(p.get("rejection_id") or "") if isinstance(p, dict) else "",
            "reopened": bool(res.get("reopened", False)),
            "ms": ms,
        },
    ),
    "/v1/memory/cognition/history": _TrueSpanRouteSpec(
        dispatch=lambda svc, p, rt: svc.cognition_history(p, enforced_read_tier=rt),
        audit_event="cognition_history",
        audit_meta_fn=lambda p, res, _rt, ms: {
            "lineage_id": str(p.get("lineage_id") or "") if isinstance(p, dict) else "",
            "count": len(res.get("compiled_cognition") or ()),
            "ms": ms,
        },
    ),
    "/v1/memory/cognition/commit": _TrueSpanRouteSpec(
        dispatch=lambda svc, p, rt: svc.commit_cognition(p, enforced_read_tier=rt),
        audit_event="cognition_commit",
        forbid_abstract_only=True,
        forbid_disallow_raw_spans=True,
        audit_meta_fn=lambda p, res, _rt, ms: {
            "lineage_id": str(p.get("lineage_id") or "") if isinstance(p, dict) else "",
            "promoted": bool(res.get("promoted", False)),
            "ms": ms,
        },
    ),
    "/v1/consensus/observe": _TrueSpanRouteSpec(
        dispatch=lambda svc, p, _rt, pr: svc.consensus_observe(p, principal=pr),
        audit_event="consensus_observe",
        pass_principal=True,
        audit_target_pool=True,
        audit_meta_fn=lambda p, res, _rt, ms: {
            "pool_id": _consensus_pool_field(p, res),
            "subject_key": str(res.get("canonical_subject_key") or ""),
            "lane": str(res.get("lane") or ""),
            "idempotent_hit": bool(res.get("idempotent_hit", False)),
            "coalesced": bool(res.get("coalesced", False)),
            "ms": ms,
        },
    ),
    "/v1/consensus/resolve": _TrueSpanRouteSpec(
        dispatch=lambda svc, p, _rt, pr: svc.consensus_resolve(p, principal=pr),
        audit_event="consensus_resolve",
        pass_principal=True,
        audit_target_pool=True,
        audit_meta_fn=lambda p, res, _rt, ms: {
            "pool_id": _consensus_pool_field(p, res),
            "subject_key": str(res.get("canonical_subject_key") or ""),
            "lane": str(res.get("lane") or ""),
            "ms": ms,
        },
    ),
    "/v1/consensus/alias": _TrueSpanRouteSpec(
        dispatch=lambda svc, p, _rt, pr: svc.consensus_alias(p, principal=pr),
        audit_event="consensus_alias",
        pass_principal=True,
        audit_target_pool=True,
        audit_meta_fn=lambda p, res, _rt, ms: {
            "pool_id": _consensus_pool_field(p, res),
            "alias_key": str(res.get("alias_key") or ""),
            "canonical_subject_key": str(res.get("canonical_subject_key") or ""),
            "ms": ms,
        },
    ),
    "/v1/consensus/view": _TrueSpanRouteSpec(
        dispatch=lambda svc, p, rt, pr: svc.consensus_view(p, principal=pr, enforced_read_tier=rt),
        audit_event="consensus_view",
        pass_principal=True,
        audit_target_pool=True,
        audit_meta_fn=lambda p, res, rt, ms: {
            "pools": list((res.get("consensus_view") or {}).get("pools") or ()),
            "steady_count": len((res.get("consensus_view") or {}).get("steady") or ()),
            "bounded_count": len((res.get("consensus_view") or {}).get("active_bounded") or ()),
            "read_tier": rt,
            "ms": ms,
        },
    ),
}

_LEGACY_POST_ROUTES: frozenset[str] = frozenset(
    {
        "/add",
        "/search",
        "/discover",
        "/consolidate_sleep",
        "/admin/consolidate_sleep",
        "/admin/flush",
        "/admin/purge",
        "/v1/export/memories",
        "/v1/export/segments",
        "/v1/export/evidence",
    }
)
_ALL_KNOWN_POST_ROUTES: frozenset[str] = (
    frozenset(_TRUESPAN_POST_ROUTES.keys()) | _LEGACY_POST_ROUTES
)

if not ({spec.audit_event for spec in _TRUESPAN_POST_ROUTES.values()} <= _VALID_AUDIT_EVENTS):
    raise AssertionError("Unregistered AuditLedger event in _TRUESPAN_POST_ROUTES")


def _extract_consensus_pool_ids(payload: object) -> tuple[list[str] | None, str | None]:
    if not isinstance(payload, dict):
        return None, None
    raw_pool = payload.get("pool_id")
    if raw_pool is not None and not isinstance(raw_pool, str):
        return None, "pool_id must be a nonempty string"
    merged: list[str] = []
    for key in ("consensus_pools", "pool_ids"):
        raw = payload.get(key)
        if raw is None:
            continue
        if not isinstance(raw, list) or any(not isinstance(p, str) or not p.strip() for p in raw):
            return None, f"{key} must be a list of nonempty strings"
        for p in raw:
            ps = p.strip()
            if ps not in merged:
                merged.append(ps)
    return (merged if merged else None), None


def make_handler(
    host: RuntimeHost | None,
    token: str | None,
    *,
    admin_token: str | None = None,
    scoped_tokens: dict[str, dict] | None = None,
    truespan_service: object | None = None,
    auth_policy: PrincipalAuthPolicy | None = None,
):
    policy = auth_policy or PrincipalAuthPolicy(
        auth_token=token,
        admin_token=admin_token,
        scoped_tokens=scoped_tokens,
        host="127.0.0.1",
    )

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):  # route through logging
            log.info("%s - %s", self.address_string(), fmt % args)

        def _send(self, status: int, body: dict, headers: dict | None = None) -> None:
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            for key, value in (headers or {}).items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(data)

        def _presented_token(self) -> str | None:
            # AML auth schemes: "Bearer <t>", "Token <t>", or "X-Api-Key: <t>".
            header = self.headers.get("Authorization", "")
            scheme, _, value = header.partition(" ")
            if scheme.lower() in ("bearer", "token") and value.strip():
                return value.strip()
            api_key = self.headers.get("X-Api-Key", "")
            return api_key if api_key else None

        def _authenticate(self) -> Principal | None:
            return policy.authenticate(self._presented_token())

        def _authorized(self) -> bool:
            return self._authenticate() is not None

        def do_GET(self):  # noqa: N802
            if self.path.rstrip("/") != "/health":
                return self._send(404, {"error": "not found"})
            raw_health = (
                truespan_service.health()
                if (host is None and truespan_service is not None)
                else host.health()
            )
            safe_health = dict(raw_health) if isinstance(raw_health, Mapping) else {}
            safe_health.pop("sqlite_path", None)
            safe_health.pop("windows_deferred_list", None)
            self._send(200, safe_health)

        def _audit(
            self,
            event_type: str,
            principal_id: str,
            target_user_id: str,
            status_code: int,
            meta: dict | None = None,
        ) -> None:
            ledger = (
                host.audit
                if (host is not None and host.audit is not None)
                else getattr(truespan_service, "audit", None)
            )
            if ledger is not None:
                ledger.record(
                    event_type=event_type,
                    principal_id=principal_id,
                    target_user_id=target_user_id,
                    status_code=status_code,
                    meta=meta,
                )

        def do_POST(self):  # noqa: N802
            route = self.path.rstrip("/")
            principal = self._authenticate()
            if principal is None:
                log.warning(
                    "auth_denied route=%s principal=%s target_user=%s status=%d",
                    route,
                    "anonymous",
                    "",
                    401,
                )
                self._audit("auth_denied", "anonymous", "", 401, {"route": route})
                return self._send(401, {"error": "unauthorized"})
            length = int(self.headers.get("Content-Length") or 0)
            if length == 0 and route in (
                "/admin/flush",
                "/v1/memory/sleep",
                "/v1/memory/sleep/prepare",
            ):
                payload = {}
            elif length <= 0 or length > MAX_BODY:
                return self._send(400, {"error": "missing or oversized body"})
            else:
                try:
                    payload = json.loads(self.rfile.read(length).decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    return self._send(400, {"error": "invalid JSON"})
            started = time.monotonic()
            raw_uid = payload.get("user_id") if isinstance(payload, dict) else None
            raw_tid = payload.get("tenant_id") if isinstance(payload, dict) else None
            uid_s = raw_uid.strip() if isinstance(raw_uid, str) else ""
            tid_s = raw_tid.strip() if isinstance(raw_tid, str) else ""
            if uid_s and tid_s and uid_s != tid_s:
                return self._send(400, {"error": "conflicting user_id and tenant_id in request"})
            user = raw_uid if (isinstance(raw_uid, str) and raw_uid.strip()) else raw_tid
            user_str = uid_s or tid_s
            raw_scope = payload.get("scope") if isinstance(payload, dict) else None
            scope_str = raw_scope.strip() if isinstance(raw_scope, str) else ""
            raw_pool = payload.get("pool_id") if isinstance(payload, dict) else None
            pool_ids_list, pool_err = _extract_consensus_pool_ids(payload)
            if pool_err is not None:
                return self._send(400, {"error": pool_err})
            pool_str = raw_pool.strip() if isinstance(raw_pool, str) else ""

            if route not in _ALL_KNOWN_POST_ROUTES:
                return self._send(404, {"error": "not found"})

            auth_res = policy.authorize(
                principal,
                route=route,
                target_user_id=user_str or None,
                target_scope=scope_str or None,
                target_pool_id=pool_str or None,
                target_pool_ids=pool_ids_list,
            )
            allowed, deny_reason = auth_res
            eff_scope = getattr(auth_res, "effective_scope", None)
            if not allowed:
                log.warning(
                    "auth_denied route=%s principal=%s target_user=%s status=%d",
                    route,
                    principal.principal_id,
                    sanitize_log_text(user if user is not None else "", limit=64),
                    403,
                )
                deny_meta: dict[str, object] = {"route": route}
                if scope_str or eff_scope:
                    deny_meta["scope"] = scope_str or str(eff_scope)
                if pool_str or pool_ids_list:
                    deny_meta["pools"] = [pool_str] if pool_str else list(pool_ids_list or ())
                deny_target = (
                    pool_str or (pool_ids_list[0] if pool_ids_list else "")
                    if route.startswith("/v1/consensus/")
                    else user_str
                )
                self._audit(
                    "auth_denied",
                    principal.principal_id,
                    deny_target,
                    403,
                    deny_meta,
                )
                return self._send(
                    403,
                    {"error": deny_reason or "forbidden: scope or capability denied"},
                )
            if eff_scope and not scope_str and isinstance(payload, dict):
                payload = {**payload, "scope": eff_scope}
                scope_str = eff_scope

            def done(body: dict) -> None:  # one line per request: who, how long, what came back
                elapsed_ms = int((time.monotonic() - started) * 1000)
                kinds = ""
                if route == "/search":
                    count: dict[str, int] = {}
                    for item in body.get("data", []):
                        i = str(item.get("id", ""))
                        k = (
                            "thread"
                            if i.startswith("thread:")
                            else "raw"
                            if i.startswith("raw:")
                            else "meta"
                            if i.startswith("meta:")
                            else i
                            if i in ("standing", "decision-note")
                            else "line"
                        )
                        count[k] = count.get(k, 0) + 1
                    kinds = " " + " ".join(f"{k}={v}" for k, v in sorted(count.items()))
                log.info(
                    "%s user=%s status=200 ms=%d%s",
                    route,
                    user,
                    elapsed_ms,
                    kinds,
                )
                if route == "/add":
                    msgs = payload.get("messages") if isinstance(payload, dict) else None
                    self._audit(
                        "add",
                        principal.principal_id,
                        user_str,
                        200,
                        {
                            "request_id": body.get("request_id", ""),
                            "messages": len(msgs) if isinstance(msgs, list) else 0,
                            "blocks": int(body.get("blocks", 0)),
                            "ms": elapsed_ms,
                        },
                    )
                elif route in ("/search", "/discover"):
                    raw_q = payload.get("query", "") if isinstance(payload, dict) else ""
                    q_hash = hashlib.sha256(str(raw_q).encode("utf-8")).hexdigest()[:16]
                    self._audit(
                        "search" if route == "/search" else "discover",
                        principal.principal_id,
                        user_str,
                        200,
                        {
                            "result_count": len(body.get("data", [])),
                            "query_sha256_16": q_hash,
                            "ms": elapsed_ms,
                        },
                    )
                elif route in (
                    "/v1/export/memories",
                    "/v1/export/segments",
                    "/v1/export/evidence",
                ):
                    event_name = {
                        "/v1/export/memories": "export_memories",
                        "/v1/export/segments": "export_segments",
                        "/v1/export/evidence": "export_evidence",
                    }[route]
                    self._audit(
                        event_name,
                        principal.principal_id,
                        user_str,
                        200,
                        {
                            "result_count": len(body.get("data", [])),
                            "total": int(body.get("total", 0)),
                            "ms": elapsed_ms,
                        },
                    )
                self._send(200, body)

            try:
                is_admin_ts_purge = (
                    route == "/admin/purge" and host is None and truespan_service is not None
                )
                ts_spec = _TRUESPAN_POST_ROUTES.get(route) or (
                    _TRUESPAN_POST_ROUTES["/v1/memory/purge"] if is_admin_ts_purge else None
                )
                if ts_spec is not None:
                    if truespan_service is None:
                        return self._send(
                            404,
                            {"error": "truespan_v41 engine mode is not enabled on this server"},
                        )
                    disallow_raw = ts_spec.forbid_disallow_raw_spans and (
                        isinstance(payload, dict) and bool(payload.get("disallow_raw_spans", False))
                    )
                    if (
                        ts_spec.forbid_abstract_only and principal.read_tier == "abstract_only"
                    ) or disallow_raw:
                        deny_info: dict[str, object] = {
                            "route": route,
                            "read_tier": principal.read_tier,
                        }
                        if ts_spec.forbid_disallow_raw_spans:
                            deny_info["disallow_raw_spans"] = disallow_raw
                        self._audit(
                            "auth_denied", principal.principal_id, user_str, 403, deny_info
                        )
                        err_msg = (
                            (
                                "forbidden: abstract_only / disallow_raw_spans "
                                "cannot access inspirations"
                            )
                            if ts_spec.forbid_disallow_raw_spans
                            else "forbidden: abstract_only cannot access sleep protocol"
                        )
                        return self._send(403, {"error": err_msg})
                    if route == "/v1/memory/add":
                        cp_hdr = self.headers.get("X-MRMem-Compile-Profile")
                        if (
                            cp_hdr is not None
                            and isinstance(payload, dict)
                            and not payload.get("compile_profile")
                        ):
                            payload = {**payload, "compile_profile": cp_hdr}
                        req_defer = (
                            payload["defer_compile"]
                            if isinstance(payload, dict)
                            and isinstance(payload.get("defer_compile"), bool)
                            else False
                        )
                        res = truespan_service.add(payload, defer_compile=req_defer)
                    else:
                        if ts_spec.audit_target_pool and not hasattr(
                            truespan_service, "consensus_observe"
                        ):
                            return self._send(
                                404,
                                {"error": "consensus pool endpoints require TenantTrueSpanPool"},
                            )
                        if ts_spec.pass_principal:
                            res = ts_spec.dispatch(
                                truespan_service, payload, principal.read_tier, principal
                            )
                        else:
                            res = ts_spec.dispatch(truespan_service, payload, principal.read_tier)
                    elapsed_ms = int((time.monotonic() - started) * 1000)
                    if ts_spec.audit_target_pool:
                        audit_uid = pool_str or (pool_ids_list[0] if pool_ids_list else "")
                    else:
                        audit_uid = (
                            user_str or str(res.get("user_id") or "")
                            if ts_spec.fallback_audit_user_from_res
                            else user_str
                        )
                    self._audit(
                        ts_spec.audit_event,
                        principal.principal_id,
                        audit_uid,
                        200,
                        ts_spec.audit_meta_fn(payload, res, principal.read_tier, elapsed_ms),
                    )
                    return self._send(200, res)
                if host is None:
                    return self._send(404, {"error": "not found"})
                if route == "/add":
                    cp_hdr = self.headers.get("X-MRMem-Compile-Profile")
                    if (
                        cp_hdr is not None
                        and isinstance(payload, dict)
                        and not payload.get("compile_profile")
                    ):
                        payload = {**payload, "compile_profile": cp_hdr}
                    return done(host.add(payload))
                legacy_abstract_only = principal.read_tier == "abstract_only" or (
                    isinstance(payload, dict) and bool(payload.get("disallow_raw_spans", False))
                )
                if route == "/search":
                    policy_hdr = self.headers.get("X-MRMem-Policy-Profile")
                    search_mode = self.headers.get("X-MRMem-Search-Mode")
                    if legacy_abstract_only:
                        if policy_hdr is None:
                            res = host.search(payload, search_mode, abstract_only=True)
                        else:
                            res = host.search(
                                payload,
                                search_mode,
                                policy_profile=policy_hdr,
                                abstract_only=True,
                            )
                        res = project_legacy_search_abstract_only(res)
                    elif policy_hdr is None:
                        res = host.search(payload, search_mode)
                    else:
                        res = host.search(payload, search_mode, policy_profile=policy_hdr)
                    return done(res)
                if route == "/discover":
                    res = host.discover(payload)
                    if legacy_abstract_only:
                        res = project_legacy_discover_abstract_only(res)
                    return done(res)
                if route in ("/consolidate_sleep", "/admin/consolidate_sleep"):
                    res = host.consolidate_sleep(payload)
                    elapsed_ms = int((time.monotonic() - started) * 1000)
                    self._audit(
                        "consolidate_sleep",
                        principal.principal_id,
                        user_str,
                        200,
                        {
                            "active_blocks": int(res.get("active_blocks", 0)),
                            "mature_lines": int(res.get("mature_lines", 0)),
                            "ms": elapsed_ms,
                        },
                    )
                    return self._send(200, res)
                if route == "/v1/export/memories":
                    policy_hdr = self.headers.get("X-MRMem-Policy-Profile")
                    res = host.export_memories(payload, policy_profile=policy_hdr)
                    if legacy_abstract_only:
                        res = project_legacy_export_memories_abstract_only(res)
                    return done(res)
                if route == "/v1/export/segments":
                    policy_hdr = self.headers.get("X-MRMem-Policy-Profile")
                    res = host.export_segments(payload, policy_profile=policy_hdr)
                    if legacy_abstract_only:
                        res = project_legacy_export_segments_abstract_only(res)
                    return done(res)
                if route == "/v1/export/evidence":
                    if legacy_abstract_only:
                        self._audit(
                            "auth_denied",
                            principal.principal_id,
                            user_str,
                            403,
                            {"route": route, "read_tier": principal.read_tier},
                        )
                        return self._send(
                            403,
                            {
                                "error": (
                                    "forbidden: abstract_only read_tier cannot export raw evidence"
                                )
                            },
                        )
                    policy_hdr = self.headers.get("X-MRMem-Policy-Profile")
                    return done(host.export_evidence(payload, policy_profile=policy_hdr))
                if route == "/admin/flush":
                    target_uid = user if isinstance(user, str) and user.strip() else None
                    res = host.flush(target_uid)
                    elapsed_ms = int((time.monotonic() - started) * 1000)
                    self._audit(
                        "flush",
                        principal.principal_id,
                        target_uid or "",
                        200,
                        {"windows": int(res.get("windows", 0)), "ms": elapsed_ms},
                    )
                    return self._send(200, res)
                if route == "/admin/purge":
                    res = host.purge(payload)
                    elapsed_ms = int((time.monotonic() - started) * 1000)
                    self._audit(
                        "purge",
                        principal.principal_id,
                        user_str,
                        200,
                        {
                            "purged_records": int(res.get("purged_records", 0)),
                            "purged_memories": int(res.get("purged_memories", 0)),
                            "trimmed_memories": int(res.get("trimmed_memories", 0)),
                            "ms": elapsed_ms,
                        },
                    )
                    return self._send(200, res)
                return self._send(404, {"error": "not found"})
            except ForbiddenRequest as exc:
                deny_target = (
                    pool_str or (pool_ids_list[0] if pool_ids_list else "")
                    if route.startswith("/v1/consensus/")
                    else user_str
                )
                self._audit(
                    "auth_denied",
                    principal.principal_id,
                    deny_target,
                    403,
                    {"route": route, "read_tier": principal.read_tier},
                )
                return self._send(403, {"error": sanitize_log_text(exc, limit=300)})
            except ConsensusConflictError as exc:
                return self._send(409, {"error": sanitize_log_text(exc, limit=300)})
            except ConflictingReplay as exc:
                # 409 is retried by AML; a payload conflict is permanent.
                return self._send(422, {"error": sanitize_log_text(exc, limit=300)})
            except (InvalidRequest, ValueError) as exc:
                return self._send(400, {"error": sanitize_log_text(exc, limit=300)})
            except RetryableError as exc:
                safe = sanitize_log_text(exc, limit=300)
                log.warning(
                    "%s user=%s status=503 ms=%d: %s",
                    route,
                    user,
                    (time.monotonic() - started) * 1000,
                    safe,
                )
                return self._send(503, {"error": safe}, {"Retry-After": "10"})
            except Exception as exc:  # noqa: BLE001 - HTTP boundary
                log.error(
                    "unhandled failure on %s: %s: %s",
                    route,
                    type(exc).__name__,
                    sanitize_log_text(exc, limit=500),
                )
                return self._send(500, {"error": f"{type(exc).__name__}: internal server error"})

    return Handler


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 256


def build_server(
    config: RuntimeConfig,
    host: RuntimeHost | None,
    *,
    truespan_service: object | None = None,
) -> _Server:
    auth_policy = PrincipalAuthPolicy.from_env(
        host=config.host,
        auth_token_env=config.auth_token_env,
        admin_token_env=config.admin_token_env,
        scoped_tokens_env=config.scoped_tokens_env,
        fallback_default_env_names=(truespan_service is not None),
    )
    return _Server(
        (config.host, config.port),
        make_handler(
            host,
            auth_policy.auth_token,
            admin_token=auth_policy.admin_token,
            scoped_tokens=auth_policy.scoped_tokens,
            truespan_service=truespan_service,
            auth_policy=auth_policy,
        ),
    )


def build_truespan_v41_server(
    config: RuntimeConfig,
    *,
    service: object | None = None,
) -> tuple[_Server, object]:
    """Build an HTTP server backed by TrueSpan v4.1/v4.3 (`/v1/memory/{add,search,sleep,purge}`)."""
    owned_service = service is None
    if service is None:
        from mr_mem_aml.truespan.tenant_pool import (
            DEFAULT_MAX_LOADED_TENANTS,
            TenantTrueSpanPool,
        )

        env_iso = (os.environ.get("MR_MEM_TENANT_ISOLATION") or "").strip().lower()
        has_scoped_tokens = bool(
            config.scoped_tokens_env
            or (os.environ.get("MR_MEM_SCOPED_TOKENS_JSON") or "").strip()
        )
        if config.tenant_isolation == "per_user":
            tenant_iso = "per_user"
        elif env_iso:
            tenant_iso = env_iso
        elif has_scoped_tokens and not config.sqlite_path:
            tenant_iso = "per_user"
        else:
            tenant_iso = config.tenant_isolation
        raw_max_loaded = (os.environ.get("MR_MEM_MAX_LOADED_TENANTS") or "").strip()
        max_loaded = int(raw_max_loaded) if raw_max_loaded else DEFAULT_MAX_LOADED_TENANTS
        db_path = (
            Path(config.sqlite_path)
            if config.sqlite_path
            else (Path(config.data_dir) / "truespan_v41.sqlite")
        )
        privacy = PrivacyPolicy.from_env(privacy=config.privacy)
        service = TenantTrueSpanPool(
            data_dir=config.data_dir,
            tenant_isolation=tenant_iso,
            sqlite_path=db_path if tenant_iso == "shared" else None,
            max_loaded_tenants=max_loaded,
            compile_concurrency=config.compile_concurrency,
            compile_profile=config.compile_profile or "legacy",
            scope_compile_profiles=config.scope_compile_profiles,
            privacy=privacy,
            enable_audit=True,
        )
    try:
        server = build_server(config, None, truespan_service=service)
    except Exception:
        if owned_service and hasattr(service, "close"):
            service.close()
        raise
    return server, service


def serve(config: RuntimeConfig) -> None:
    if getattr(config, "engine_mode", "legacy") == "truespan_v41":
        server, svc = build_truespan_v41_server(config)
        log.info(
            "MR-Mem TrueSpan v4.1.1 listening on http://%s:%s (sqlite=%s, profile=%s)",
            config.host,
            config.port,
            getattr(svc, "sqlite_path", ""),
            getattr(svc, "default_compile_profile", "legacy"),
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            svc.close()
        return

    host = RuntimeHost(MemoryRuntime, config=config)
    server = build_server(config, host)
    log.info(
        "MR-Mem Path A listening on http://%s:%s (mode=%s, compile_concurrency=%s)",
        config.host,
        config.port,
        config.search_mode,
        config.compile_concurrency,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        host.close()
