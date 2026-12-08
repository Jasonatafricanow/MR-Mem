"""In-process unified host seam and minimal write/search Agent tool facade.

Aligns with:
- docs/WORKBENCH_HOST_CONTRACT.md & docs/WORKBENCH_DESIGN_RATIONALE.md
  (raw text stays host-owned; online Agents see only write and search;
   reauthorize every access; reject operational receipts; memory is never
   an execution/delegation credential).
- Mind-Runtime ADR-0036 Decision 3 & Step P
  (in-process seam with Scope, get_by_id, invalidate_source, and zero-LCE
   out-of-the-box support).
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from mr_mem.contracts import Scope
from mr_mem.contracts.common import require_non_empty
from mr_mem.integrations.path_a_ingest import (
    BlockSignals,
    CommitSignal,
    ThreadSignal,
    apply_block_signals,
)
from mr_mem.integrations.path_a_read import (
    Embed,
    EvidenceItem,
    PathAReader,
    ReadPolicy,
    SearchMode,
)
from mr_mem.integrations.workbench_host import (
    BoundUserContext,
    HostRecordResolver,
    RoutingHostSourceReader,
    UserContextAuthorizer,
    UserContextBinder,
    WorkbenchEventResolver,
    WorkbenchEventSourceReader,
    assert_experiential_source,
    wrap_workbench_resolver,
)
from mr_mem.memory.contracts import (
    CommittedMemory,
    MemoryLifecycle,
    SemanticMemoryCandidate,
)
from mr_mem.memory.core import MemoryCore
from mr_mem.memory.providers.bm25 import BM25RetrievalProvider
from mr_mem.memory.providers.hybrid import HybridRRFProvider, RetrievalArm
from mr_mem.memory.retrieval import (
    MemoryRetrievalService,
    RetrievalProvider,
)
from mr_mem.memory.semantic_admission import SemanticAdmissionService
from mr_mem.memory.source import Clock, SourceRef
from mr_mem.memory.store import CanonicalMemoryStore

_WRITE_ALLOWED_KEYS = frozenset(
    {
        "content",
        "source_refs",
        "semantic_id",
        "compiler_version",
        "attributes",
        "supports_memory_ids",
        "contradicts_memory_ids",
        "supersedes_memory_id",
        "thread_signal",
        "commit_signal",
    }
)
_SEARCH_ALLOWED_KEYS = frozenset({"query", "limit", "mode", "as_of"})
_SOURCE_REF_ALLOWED_KEYS = frozenset(
    {
        "source_namespace",
        "session_id",
        "record_id",
        "occurred_at",
        "revision",
        "fingerprint",
    }
)
_THREAD_SIGNAL_ALLOWED_KEYS = frozenset({"action", "question", "summary", "mature"})
_COMMIT_SIGNAL_ALLOWED_KEYS = frozenset({"question", "summary"})


class _UtcSystemClock:
    """Default wall clock emitting aware UTC datetimes."""

    def now(self) -> datetime:
        return datetime.now(UTC)


def _parse_as_of(value: datetime | str | int | float) -> datetime:
    """Parse as_of cutoff into an aware UTC datetime; reject bool, naive, or non-finite values."""
    if isinstance(value, bool):
        raise ValueError(
            "as_of must be an aware datetime, ISO-8601 string with timezone, or Unix milliseconds"
        )
    if isinstance(value, datetime):
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("as_of datetime must include timezone")
        return value.astimezone(UTC)
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            raise ValueError("as_of must be a nonempty ISO-8601 string with timezone")
        try:
            dt = datetime.fromisoformat(raw)
        except ValueError as exc:
            raise ValueError("as_of must be a valid ISO-8601 timestamp") from exc
        if dt.tzinfo is None or dt.utcoffset() is None:
            raise ValueError("as_of must include timezone")
        return dt.astimezone(UTC)
    if isinstance(value, (int, float)):
        if not math.isfinite(value):
            raise ValueError("as_of must be finite Unix milliseconds")
        try:
            return datetime.fromtimestamp(value / 1000.0, tz=UTC)
        except (OverflowError, OSError, ValueError) as exc:
            raise ValueError("as_of timestamp out of range") from exc
    raise ValueError(
        "as_of must be an aware datetime, ISO-8601 string with timezone, or Unix milliseconds"
    )


def _parse_iso_utc(value: object, field: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a nonempty ISO-8601 string with timezone")
    try:
        dt = datetime.fromisoformat(value.strip())
    except ValueError as exc:
        raise ValueError(f"{field} must be a valid ISO-8601 timestamp") from exc
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError(f"{field} must include timezone")
    return dt.astimezone(UTC)


class _AsOfCanonicalReader:
    """Read-only historical slice exposing memories that were ACTIVE at cutoff."""

    def __init__(self, store: CanonicalMemoryStore, allowed_ids: set[str]) -> None:
        self._store = store
        self._allowed_ids = allowed_ids

    def get(self, memory_id: str) -> CommittedMemory | None:
        if memory_id not in self._allowed_ids:
            return None
        memory = self._store.get(memory_id)
        if memory is None:
            return None
        if memory.lifecycle is MemoryLifecycle.ACTIVE:
            return memory
        return replace(memory, lifecycle=MemoryLifecycle.ACTIVE)


@dataclass(frozen=True, slots=True)
class WriteReceipt:
    """Immutable receipt returned by BoundMemorySession.write."""

    memory_id: str
    scope: Scope
    committed_at: datetime
    source_keys: tuple[str, ...]
    thread_questions: tuple[str, ...] = ()
    thread_failed: bool = False
    promotion_failures: int = 0


class HostMemoryEngine:
    """Single-DB in-process MR-Mem container aligned with ADR-0020 & ADR-0036."""

    def __init__(
        self,
        canonical_path: Path | str,
        *,
        origin_runtime_id: str = "host-seam",
        clock: Clock | None = None,
        lce: Any | None = None,
        lce_factory: Callable[[Scope], Any] | None = None,
        embed: Embed | None = None,
        extra_retrieval: RetrievalProvider | None = None,
        read_policy: ReadPolicy | None = None,
    ) -> None:
        require_non_empty(origin_runtime_id, "origin_runtime_id")
        self.canonical_path = Path(canonical_path)
        self.origin_runtime_id = origin_runtime_id
        self.clock: Clock = clock if clock is not None else _UtcSystemClock()
        self.lce = lce
        self._lce_factory = lce_factory
        self._scoped_lce: dict[Scope, Any] = {}
        self.embed = embed
        self.extra_retrieval = extra_retrieval
        self.read_policy = (
            read_policy
            if read_policy is not None
            else ReadPolicy(
                include_source_text=True,
                source_text_for_hits=True,
                projection_shape="matter",
            )
        )
        self._core = MemoryCore(self.canonical_path)
        self._generation: int = 0
        self._bm25_generation: int = -1
        self._bm25_snapshot: BM25RetrievalProvider | None = None

    @property
    def core(self) -> MemoryCore:
        return self._core

    @property
    def generation(self) -> int:
        return self._generation

    def _bump_generation(self) -> None:
        self._generation += 1

    def _current_lexical_provider(self) -> BM25RetrievalProvider:
        if self._bm25_snapshot is None or self._bm25_generation != self._generation:
            self._bm25_snapshot = BM25RetrievalProvider(self._core.canonical.load_all())
            self._bm25_generation = self._generation
        return self._bm25_snapshot

    def _build_provider(self, lexical: RetrievalProvider) -> RetrievalProvider:
        if self.extra_retrieval is None:
            return lexical
        return HybridRRFProvider(
            (
                RetrievalArm("bm25", lexical),
                RetrievalArm("extra", self.extra_retrieval),
            ),
            rrf_k=60,
        )

    def bind_session(
        self,
        *,
        binder: UserContextBinder,
        authorizer: UserContextAuthorizer,
        resolvers: Mapping[str, HostRecordResolver] | WorkbenchEventResolver,
        authenticated_principal_id: str,
        workspace_id: str,
        target_user_id: str,
        capability: str = "memory.read",
    ) -> BoundMemorySession:
        context = binder.bind(
            authenticated_principal_id=authenticated_principal_id,
            workspace_id=workspace_id,
            target_user_id=target_user_id,
            capability=capability,
        )
        if isinstance(resolvers, Mapping):
            reader = RoutingHostSourceReader(
                context=context,
                authorizer=authorizer,
                resolvers=resolvers,
            )
        else:
            reader = RoutingHostSourceReader(
                context=context,
                authorizer=authorizer,
                resolvers={
                    WorkbenchEventSourceReader.NAMESPACE: wrap_workbench_resolver(resolvers)
                },
                enforce_workspace_session=True,
            )
        return BoundMemorySession(
            engine=self,
            context=context,
            authorizer=authorizer,
            reader=reader,
        )

    def lce_for_scope(self, scope: Scope) -> Any | None:
        """Return the scope-isolated LCE instance for ``scope``."""
        if self._lce_factory is not None:
            instance = self._scoped_lce.get(scope)
            if instance is None:
                instance = self._lce_factory(scope)
                self._scoped_lce[scope] = instance
            if instance is not None:
                lce_scope = getattr(instance, "scope", None)
                if lce_scope is not None and lce_scope != scope:
                    raise PermissionError("LCE instance scope mismatch")
            return instance
        if self.lce is not None:
            lce_scope = getattr(self.lce, "scope", None)
            if lce_scope is not None and lce_scope != scope:
                raise PermissionError("LCE instance scope mismatch")
        return self.lce

    def close(self) -> None:
        for instance in self._scoped_lce.values():
            closer = getattr(instance, "close", None)
            if callable(closer):
                closer()
        self._scoped_lce.clear()
        self._core.close()

    def __enter__(self) -> HostMemoryEngine:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()


class BoundMemorySession:
    """Server-bound per-principal/per-user memory session with per-call reauthorization."""

    def __init__(
        self,
        *,
        engine: HostMemoryEngine,
        context: BoundUserContext,
        authorizer: UserContextAuthorizer,
        reader: RoutingHostSourceReader,
    ) -> None:
        self._engine = engine
        self._context = context
        self._authorizer = authorizer
        self._reader = reader

    @property
    def context(self) -> BoundUserContext:
        return self._context

    @property
    def scope(self) -> Scope:
        return self._context.scope

    @property
    def reader(self) -> RoutingHostSourceReader:
        return self._reader

    def _assert_capability(self, required: str) -> None:
        if self._context.capability != required:
            raise PermissionError(
                f"session capability {self._context.capability!r} does not allow {required!r}"
            )
        self._authorizer.assert_allowed(
            principal_id=self._context.principal_id,
            workspace_id=self._context.workspace_id,
            user_id=self._context.user_id,
            action=required,
        )

    def get_by_id(self, memory_id: str) -> CommittedMemory | None:
        """ADR-0036 Step P host governance lookup; cross-scope IDs return None."""
        self._assert_capability("memory.read")
        if not isinstance(memory_id, str) or not memory_id.strip():
            return None
        memory = self._engine.core.canonical.get(memory_id)
        if memory is None or memory.scope != self._context.scope:
            return None
        return memory

    def invalidate_source(
        self, ref: SourceRef, *, deleted: bool = False
    ) -> tuple[str, ...]:
        """ADR-0036 Step P host notification when a native source changes or is deleted."""
        self._assert_capability("memory.write")
        if not isinstance(ref, SourceRef):
            raise ValueError("ref must be a SourceRef")
        changed = self._engine.core.canonical.invalidate_source(
            self._context.scope,
            ref,
            deleted=deleted,
            at=self._engine.clock.now(),
        )
        if changed:
            self._engine._bump_generation()
        return changed

    def write(
        self,
        *,
        content: str,
        source_refs: Sequence[SourceRef],
        semantic_id: str | None = None,
        compiler_version: str = "host-agent-write-v1",
        attributes: Sequence[tuple[str, str]] = (),
        supports_memory_ids: Sequence[str] = (),
        contradicts_memory_ids: Sequence[str] = (),
        supersedes_memory_id: str | None = None,
        thread_signal: ThreadSignal | None = None,
        commit_signal: CommitSignal | None = None,
    ) -> WriteReceipt:
        """Admit an Agent's in-turn semantic understanding anchored to native SourceRefs."""
        self._assert_capability("memory.write")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("content must be a nonempty string")
        clean_content = content.strip()
        if isinstance(source_refs, (str, bytes)) or not source_refs:
            raise ValueError("source_refs must be a nonempty sequence of SourceRef")
        refs_tuple = tuple(source_refs)
        if any(not isinstance(ref, SourceRef) for ref in refs_tuple):
            raise ValueError("every source_ref must be a SourceRef")

        attrs_list: list[tuple[str, str]] = []
        for pair in attributes:
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise ValueError("attributes must contain (key, value) string pairs")
            k, v = pair
            if not isinstance(k, str) or not isinstance(v, str):
                raise ValueError("attribute keys and values must be strings")
            attrs_list.append((k, v))
        attrs_tuple = tuple(attrs_list)

        assert_experiential_source(refs_tuple, attrs_tuple)

        if semantic_id is None:
            sorted_keys = sorted(ref.source_key for ref in refs_tuple)
            payload = json.dumps([clean_content, sorted_keys], ensure_ascii=False)
            resolved_semantic_id = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        else:
            require_non_empty(semantic_id, "semantic_id")
            resolved_semantic_id = semantic_id

        candidate = SemanticMemoryCandidate(
            semantic_id=resolved_semantic_id,
            scope=self._context.scope,
            content=clean_content,
            source_refs=refs_tuple,
            compiler_version=compiler_version,
            attributes=attrs_tuple,
            supports_memory_ids=tuple(supports_memory_ids),
            contradicts_memory_ids=tuple(contradicts_memory_ids),
            supersedes_memory_id=supersedes_memory_id,
        )
        admission = SemanticAdmissionService(
            store=self._engine.core.canonical,
            sources=self._reader,
            clock=self._engine.clock,
            origin_runtime_id=self._engine.origin_runtime_id,
        )
        memory = admission.admit(candidate)
        self._engine._bump_generation()

        thread_questions: tuple[str, ...] = ()
        thread_failed = False
        promotion_failures = 0
        if thread_signal is not None or commit_signal is not None:
            ingest = apply_block_signals(
                canonical=self._engine.core.canonical,
                products=self._engine.core.products,
                lce=self._engine.lce_for_scope(self._context.scope),
                scope=self._context.scope,
                blocks=(
                    BlockSignals(
                        memory_id=memory.memory_id,
                        content=memory.content,
                        thread=thread_signal,
                        commit=commit_signal,
                    ),
                ),
                at=self._engine.clock.now(),
            )
            thread_questions = ingest.questions
            thread_failed = ingest.thread_failed
            promotion_failures = ingest.promotion_failures

        return WriteReceipt(
            memory_id=memory.memory_id,
            scope=memory.scope,
            committed_at=memory.committed_at,
            source_keys=tuple(ref.source_key for ref in memory.provenance.source_refs),
            thread_questions=thread_questions,
            thread_failed=thread_failed,
            promotion_failures=promotion_failures,
        )

    def search(
        self,
        query: str,
        *,
        limit: int = 10,
        mode: SearchMode = "path_a",
        as_of: datetime | str | int | float | None = None,
    ) -> tuple[EvidenceItem, ...]:
        """Return compiled SBs together with reauthorized host source passages in one call."""
        self._assert_capability("memory.read")

        if as_of is not None:
            cutoff = _parse_as_of(as_of)
            allowed_ids = self._engine.core.canonical.active_ids_at(
                self._context.scope, cutoff
            )
            historical_memories = tuple(
                replace(memory, lifecycle=MemoryLifecycle.ACTIVE)
                if memory.lifecycle is not MemoryLifecycle.ACTIVE
                else memory
                for memory in self._engine.core.canonical.load_all()
                if memory.memory_id in allowed_ids
            )
            lexical = BM25RetrievalProvider(historical_memories)
            provider = self._engine._build_provider(lexical)
            retrieval = MemoryRetrievalService(
                store=_AsOfCanonicalReader(self._engine.core.canonical, allowed_ids),
                provider=provider,
            )

            def _as_of_render_source(ref: SourceRef) -> str | None:
                if ref.occurred_at > cutoff:
                    return None
                return self._reader.render_source(self._context.scope, ref)

            reader = PathAReader(
                canonical_path=self._engine.canonical_path,
                retrieval=retrieval,
                lce=self._engine.lce_for_scope(self._context.scope),
                policy=self._engine.read_policy,
                render_source=_as_of_render_source,
                embed=self._engine.embed,
            )
            return reader.search(
                self._context.scope,
                query,
                limit=limit,
                mode=mode,
                allowed_memory_ids=allowed_ids,
            )

        lexical = self._engine._current_lexical_provider()
        provider = self._engine._build_provider(lexical)
        retrieval = MemoryRetrievalService(
            store=self._engine.core.canonical,
            provider=provider,
        )

        def _live_render_source(ref: SourceRef) -> str | None:
            return self._reader.render_source(self._context.scope, ref)

        reader = PathAReader(
            canonical_path=self._engine.canonical_path,
            retrieval=retrieval,
            lce=self._engine.lce_for_scope(self._context.scope),
            policy=self._engine.read_policy,
            render_source=_live_render_source,
            embed=self._engine.embed,
        )
        return reader.search(
            self._context.scope,
            query,
            limit=limit,
            mode=mode,
        )


def agent_memory_tool_schemas() -> tuple[dict[str, Any], dict[str, Any]]:
    """Export the exact two online-Agent tool schemas (memory_write, memory_search).

    Identity and scope parameters (user_id, principal_id, workspace_id, scope,
    capability) are strictly forbidden from the schemas; they are bound only
    server-side in BoundMemorySession.
    """
    write_schema: dict[str, Any] = {
        "name": "memory_write",
        "description": (
            "Write a semantic understanding block produced during the current turn, "
            "anchored to host-owned SourceRef pointers (never raw transcript copies)."
        ),
        "parameters": {
            "type": "object",
            "additionalProperties": False,
            "required": ["content", "source_refs"],
            "properties": {
                "content": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Compiled semantic block summarizing what was understood.",
                },
                "source_refs": {
                    "type": "array",
                    "minItems": 1,
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": [
                            "source_namespace",
                            "session_id",
                            "record_id",
                            "occurred_at",
                        ],
                        "properties": {
                            "source_namespace": {"type": "string", "minLength": 1},
                            "session_id": {"type": "string", "minLength": 1},
                            "record_id": {"type": "string", "minLength": 1},
                            "occurred_at": {
                                "type": "string",
                                "minLength": 1,
                                "description": "ISO-8601 timestamp with explicit timezone.",
                            },
                            "revision": {"type": "string", "minLength": 1},
                            "fingerprint": {"type": "string", "minLength": 1},
                        },
                    },
                },
                "semantic_id": {"type": "string", "minLength": 1},
                "compiler_version": {"type": "string", "minLength": 1},
                "attributes": {
                    "type": "array",
                    "items": {
                        "type": "array",
                        "minItems": 2,
                        "maxItems": 2,
                        "items": {"type": "string", "minLength": 1},
                    },
                },
                "supports_memory_ids": {
                    "type": "array",
                    "items": {"type": "string", "minLength": 1},
                },
                "contradicts_memory_ids": {
                    "type": "array",
                    "items": {"type": "string", "minLength": 1},
                },
                "supersedes_memory_id": {"type": "string", "minLength": 1},
                "thread_signal": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["action", "question"],
                    "properties": {
                        "action": {"type": "string", "minLength": 1},
                        "question": {"type": "string", "minLength": 1},
                        "summary": {"type": "string", "minLength": 1},
                        "mature": {"type": "boolean"},
                    },
                },
                "commit_signal": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["question", "summary"],
                    "properties": {
                        "question": {"type": "string", "minLength": 1},
                        "summary": {"type": "string", "minLength": 1},
                    },
                },
            },
        },
    }
    search_schema: dict[str, Any] = {
        "name": "memory_search",
        "description": (
            "Search the bound user's semantic memory and receive compiled semantic "
            "blocks together with reauthorized host source passages in one call."
        ),
        "parameters": {
            "type": "object",
            "additionalProperties": False,
            "required": ["query"],
            "properties": {
                "query": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Natural-language search query.",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 100,
                },
                "mode": {
                    "type": "string",
                    "enum": ["path_a", "baseline"],
                },
                "as_of": {
                    "oneOf": [
                        {"type": "string", "minLength": 1},
                        {"type": "number"},
                    ],
                    "description": "Optional knowledge cutoff (ISO-8601 with tz or Unix ms).",
                },
            },
        },
    }
    return (write_schema, search_schema)


def _reject_extra_keys(
    mapping: Mapping[str, Any], allowed: frozenset[str], context_name: str
) -> None:
    extra = sorted(set(mapping.keys()) - allowed)
    if extra:
        raise ValueError(f"unexpected fields for {context_name}: {', '.join(extra)}")


def _parse_source_ref_dict(item: object) -> SourceRef:
    if not isinstance(item, Mapping):
        raise ValueError("each source_ref must be an object")
    _reject_extra_keys(item, _SOURCE_REF_ALLOWED_KEYS, "source_ref")
    for required in ("source_namespace", "session_id", "record_id", "occurred_at"):
        if required not in item:
            raise ValueError(f"source_ref missing required field: {required}")
    occurred_at = _parse_iso_utc(item["occurred_at"], "source_ref.occurred_at")
    return SourceRef(
        source_namespace=item["source_namespace"],
        session_id=item["session_id"],
        record_id=item["record_id"],
        occurred_at=occurred_at,
        revision=item.get("revision"),
        fingerprint=item.get("fingerprint"),
    )


def _parse_thread_signal(item: object) -> ThreadSignal:
    if not isinstance(item, Mapping):
        raise ValueError("thread_signal must be an object")
    _reject_extra_keys(item, _THREAD_SIGNAL_ALLOWED_KEYS, "thread_signal")
    for required in ("action", "question"):
        if required not in item:
            raise ValueError(f"thread_signal missing required field: {required}")
    mature = item.get("mature", False)
    if type(mature) is not bool:
        raise ValueError("thread_signal.mature must be a boolean")
    return ThreadSignal(
        action=item["action"],
        question=item["question"],
        summary=item.get("summary"),
        mature=mature,
    )


def _parse_commit_signal(item: object) -> CommitSignal:
    if not isinstance(item, Mapping):
        raise ValueError("commit_signal must be an object")
    _reject_extra_keys(item, _COMMIT_SIGNAL_ALLOWED_KEYS, "commit_signal")
    for required in ("question", "summary"):
        if required not in item:
            raise ValueError(f"commit_signal missing required field: {required}")
    return CommitSignal(question=item["question"], summary=item["summary"])


def dispatch_agent_memory_tool(
    session: BoundMemorySession,
    tool_name: str,
    arguments: Mapping[str, Any],
) -> dict[str, Any]:
    """Dispatch a validated Agent tool call strictly against a server-bound session."""
    if not isinstance(session, BoundMemorySession):
        raise TypeError("session must be a BoundMemorySession")
    if not isinstance(arguments, Mapping):
        raise ValueError("arguments must be a mapping")

    if tool_name == "memory_write":
        _reject_extra_keys(arguments, _WRITE_ALLOWED_KEYS, "memory_write")
        if "content" not in arguments or "source_refs" not in arguments:
            raise ValueError("memory_write requires 'content' and 'source_refs'")
        raw_refs = arguments["source_refs"]
        if isinstance(raw_refs, (str, bytes)) or not isinstance(raw_refs, Sequence):
            raise ValueError("source_refs must be a list of source_ref objects")
        refs = tuple(_parse_source_ref_dict(entry) for entry in raw_refs)

        raw_attrs = arguments.get("attributes", ())
        if isinstance(raw_attrs, (str, bytes)) or not isinstance(raw_attrs, Sequence):
            raise ValueError("attributes must be a sequence of [key, value] pairs")
        attrs = tuple(tuple(pair) for pair in raw_attrs)

        thread_sig = (
            _parse_thread_signal(arguments["thread_signal"])
            if "thread_signal" in arguments and arguments["thread_signal"] is not None
            else None
        )
        commit_sig = (
            _parse_commit_signal(arguments["commit_signal"])
            if "commit_signal" in arguments and arguments["commit_signal"] is not None
            else None
        )

        receipt = session.write(
            content=arguments["content"],
            source_refs=refs,
            semantic_id=arguments.get("semantic_id"),
            compiler_version=arguments.get("compiler_version", "host-agent-write-v1"),
            attributes=attrs,
            supports_memory_ids=tuple(arguments.get("supports_memory_ids", ())),
            contradicts_memory_ids=tuple(arguments.get("contradicts_memory_ids", ())),
            supersedes_memory_id=arguments.get("supersedes_memory_id"),
            thread_signal=thread_sig,
            commit_signal=commit_sig,
        )
        return {
            "memory_id": receipt.memory_id,
            "committed_at": receipt.committed_at.isoformat(),
            "source_keys": list(receipt.source_keys),
            "thread_questions": list(receipt.thread_questions),
            "thread_failed": receipt.thread_failed,
            "promotion_failures": receipt.promotion_failures,
        }

    if tool_name == "memory_search":
        _reject_extra_keys(arguments, _SEARCH_ALLOWED_KEYS, "memory_search")
        if "query" not in arguments:
            raise ValueError("memory_search requires 'query'")
        limit = arguments.get("limit", 10)
        mode = arguments.get("mode", "path_a")
        as_of = arguments.get("as_of")
        items = session.search(
            arguments["query"],
            limit=limit,
            mode=mode,
            as_of=as_of,
        )
        return {
            "items": [
                {
                    "item_id": item.item_id,
                    "kind": item.kind,
                    "content": item.content,
                    "score": item.score,
                    "occurred_at": (
                        item.occurred_at.isoformat() if item.occurred_at is not None else None
                    ),
                    "parent_id": item.parent_id,
                }
                for item in items
            ]
        }

    raise ValueError(f"unsupported memory tool: {tool_name!r}")
