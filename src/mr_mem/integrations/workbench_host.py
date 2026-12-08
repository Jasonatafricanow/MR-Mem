"""Optional WorkBench host/source adapter; no business state or Agent Run ownership.

The host authenticates principals and authorizes scopes. A cached BoundUserContext
is not an irrevocable grant: every source read rechecks current permissions.
"""
from __future__ import annotations

import inspect
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from mr_mem.contracts import Scope, ScopeDomain
from mr_mem.memory.source import SourceRef, SourceRefReader


def _nonblank(value: str, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be nonempty")
    return value


def _accepts_expected_ref(fn: object) -> bool:
    try:
        sig = inspect.signature(fn)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False
    for name, param in sig.parameters.items():
        if name == "expected_ref" or param.kind is inspect.Parameter.VAR_KEYWORD:
            return True
    return False


class UserContextAuthorizer(Protocol):
    """Implemented by the host's current ACL/identity service."""

    def assert_allowed(
        self, *, principal_id: str, workspace_id: str, user_id: str, action: str
    ) -> None: ...


@dataclass(frozen=True, slots=True)
class BoundUserContext:
    principal_id: str
    workspace_id: str
    user_id: str
    scope: Scope
    capability: str = "memory.read"


class UserContextBinder:
    """Bind the authenticated principal to a specific USER scope, fail closed."""

    def __init__(self, authorizer: UserContextAuthorizer) -> None:
        self._authorizer = authorizer

    def bind(
        self,
        *,
        authenticated_principal_id: str,
        workspace_id: str,
        target_user_id: str,
        capability: str = "memory.read",
    ) -> BoundUserContext:
        principal = _nonblank(authenticated_principal_id, "authenticated_principal_id")
        workspace = _nonblank(workspace_id, "workspace_id")
        target = _nonblank(target_user_id, "target_user_id")
        if capability not in ("memory.read", "memory.write"):
            raise PermissionError("unsupported memory capability")
        self._authorizer.assert_allowed(
            principal_id=principal,
            workspace_id=workspace,
            user_id=target,
            action=capability,
        )
        return BoundUserContext(
            principal_id=principal,
            workspace_id=workspace,
            user_id=target,
            scope=Scope(ScopeDomain.USER, user_id=target),
            capability=capability,
        )


class WorkbenchEventResolver(Protocol):
    """Host-owned SQL resolver; it MUST enforce task/event-level visibility.

    The context is a verified, immutable identity binding. Host SQL must
    still check event ownership/visibility against it, including at hydration.
    """

    def current_event_ref(
        self, *, context: BoundUserContext, event_id: str
    ) -> SourceRef | None: ...

    def render_event(
        self,
        *,
        context: BoundUserContext,
        event_id: str,
        expected_ref: SourceRef | None = None,
    ) -> str | None: ...


class WorkbenchEventSourceReader(SourceRefReader):
    """Check exact provenance AND current host ACL before serving event evidence.

    A previously authorized context becomes invalid immediately after grant
    revocation. Permission errors fail closed, not as an empty source override.
    """

    NAMESPACE = "agent-workbench.task-event"

    def __init__(
        self,
        context: BoundUserContext,
        resolver: WorkbenchEventResolver,
        authorizer: UserContextAuthorizer,
    ) -> None:
        self._context = context
        self._resolver = resolver
        self._authorizer = authorizer

    def _matches(self, scope: Scope, ref: SourceRef) -> bool:
        return (
            scope == self._context.scope
            and ref.source_namespace == self.NAMESPACE
            and ref.session_id == self._context.workspace_id
            and bool(ref.record_id)
        )

    def current_ref(self, scope: Scope, ref: SourceRef) -> SourceRef | None:
        if not self._matches(scope, ref):
            return None
        self._authorizer.assert_allowed(
            principal_id=self._context.principal_id,
            workspace_id=self._context.workspace_id,
            user_id=self._context.user_id,
            action=self._context.capability,
        )
        current = self._resolver.current_event_ref(
            context=self._context, event_id=ref.record_id
        )
        return current if current == ref else None

    def render_source(self, scope: Scope, ref: SourceRef) -> str | None:
        if self.current_ref(scope, ref) is None:
            return None
        # A second check prevents a grant revoked during ref resolution from
        # allowing event hydration. SQL event visibility is checked by resolver.
        self._authorizer.assert_allowed(
            principal_id=self._context.principal_id,
            workspace_id=self._context.workspace_id,
            user_id=self._context.user_id,
            action=self._context.capability,
        )
        if _accepts_expected_ref(self._resolver.render_event):
            return self._resolver.render_event(
                context=self._context, event_id=ref.record_id, expected_ref=ref
            )
        text = self._resolver.render_event(
            context=self._context, event_id=ref.record_id
        )
        if text is None:
            return None
        if self.current_ref(scope, ref) != ref:
            return None
        return text


OPERATIONAL_NAMESPACE_SUFFIXES: tuple[str, ...] = (
    ".op-receipt",
    ".delivery-ack",
    ".run-status",
    ".timer-tick",
)
OPERATIONAL_SOURCE_KINDS: frozenset[str] = frozenset(
    {
        "operational_receipt",
        "delivery_ack",
        "tool_status",
        "run_outcome",
        "timer_tick",
    }
)
_OPERATIONAL_EXACT_NAMESPACES: frozenset[str] = frozenset(
    suffix.lstrip(".") for suffix in OPERATIONAL_NAMESPACE_SUFFIXES
)


class HostRecordResolver(Protocol):
    """Generalized host-owned resolver for multi-namespace native sources."""

    def current_record_ref(
        self,
        *,
        context: BoundUserContext,
        source_namespace: str,
        session_id: str,
        record_id: str,
    ) -> SourceRef | None: ...

    def render_record(
        self,
        *,
        context: BoundUserContext,
        source_namespace: str,
        session_id: str,
        record_id: str,
        expected_ref: SourceRef | None = None,
    ) -> str | None: ...


class _WrappedWorkbenchResolver:
    """Adapt single-namespace WorkbenchEventResolver into HostRecordResolver."""

    def __init__(self, resolver: WorkbenchEventResolver) -> None:
        self._resolver = resolver

    def _matches(
        self, context: BoundUserContext, source_namespace: str, session_id: str
    ) -> bool:
        return (
            source_namespace == WorkbenchEventSourceReader.NAMESPACE
            and session_id == context.workspace_id
        )

    def current_record_ref(
        self,
        *,
        context: BoundUserContext,
        source_namespace: str,
        session_id: str,
        record_id: str,
    ) -> SourceRef | None:
        if not self._matches(context, source_namespace, session_id):
            return None
        return self._resolver.current_event_ref(context=context, event_id=record_id)

    def render_record(
        self,
        *,
        context: BoundUserContext,
        source_namespace: str,
        session_id: str,
        record_id: str,
        expected_ref: SourceRef | None = None,
    ) -> str | None:
        if not self._matches(context, source_namespace, session_id):
            return None
        if _accepts_expected_ref(self._resolver.render_event):
            return self._resolver.render_event(
                context=context, event_id=record_id, expected_ref=expected_ref
            )
        text = self._resolver.render_event(context=context, event_id=record_id)
        if text is None:
            return None
        if expected_ref is not None:
            current = self._resolver.current_event_ref(context=context, event_id=record_id)
            if current != expected_ref:
                return None
        return text


def wrap_workbench_resolver(resolver: WorkbenchEventResolver) -> HostRecordResolver:
    """Wrap a WorkbenchEventResolver for RoutingHostSourceReader."""
    return _WrappedWorkbenchResolver(resolver)


class RoutingHostSourceReader(SourceRefReader):
    """Multi-namespace native source reader with fail-closed per-access reauthorization."""

    def __init__(
        self,
        context: BoundUserContext,
        authorizer: UserContextAuthorizer,
        resolvers: Mapping[str, HostRecordResolver],
        *,
        enforce_workspace_session: bool = False,
    ) -> None:
        if type(enforce_workspace_session) is not bool:
            raise ValueError("enforce_workspace_session must be bool")
        self._context = context
        self._authorizer = authorizer
        self._resolvers: dict[str, HostRecordResolver] = {
            _nonblank(ns, "source_namespace"): resolver for ns, resolver in resolvers.items()
        }
        self._enforce_workspace_session = enforce_workspace_session

    def _lookup_resolver(self, scope: Scope, ref: SourceRef) -> HostRecordResolver | None:
        if scope != self._context.scope or not ref.record_id:
            return None
        if self._enforce_workspace_session and ref.session_id != self._context.workspace_id:
            return None
        return self._resolvers.get(ref.source_namespace)

    def _assert_authorized(self) -> None:
        self._authorizer.assert_allowed(
            principal_id=self._context.principal_id,
            workspace_id=self._context.workspace_id,
            user_id=self._context.user_id,
            action=self._context.capability,
        )

    def current_ref(self, scope: Scope, ref: SourceRef) -> SourceRef | None:
        resolver = self._lookup_resolver(scope, ref)
        if resolver is None:
            return None
        self._assert_authorized()
        current = resolver.current_record_ref(
            context=self._context,
            source_namespace=ref.source_namespace,
            session_id=ref.session_id,
            record_id=ref.record_id,
        )
        return current if current == ref else None

    def render_source(self, scope: Scope, ref: SourceRef) -> str | None:
        resolver = self._lookup_resolver(scope, ref)
        if resolver is None:
            return None
        if self.current_ref(scope, ref) is None:
            return None
        # Recheck authorization after ref verification to close revocation races.
        self._assert_authorized()
        if _accepts_expected_ref(resolver.render_record):
            return resolver.render_record(
                context=self._context,
                source_namespace=ref.source_namespace,
                session_id=ref.session_id,
                record_id=ref.record_id,
                expected_ref=ref,
            )
        text = resolver.render_record(
            context=self._context,
            source_namespace=ref.source_namespace,
            session_id=ref.session_id,
            record_id=ref.record_id,
        )
        if text is None:
            return None
        if self.current_ref(scope, ref) != ref:
            return None
        return text


def assert_experiential_source(
    refs: Sequence[SourceRef],
    attributes: Sequence[tuple[str, str]] = (),
) -> None:
    """Reject operational receipts/acknowledgements from entering semantic memory."""
    message = "operational receipts cannot be admitted as experiential semantic memory"
    for ref in refs:
        ns = ref.source_namespace.strip().casefold()
        if (
            ns in _OPERATIONAL_EXACT_NAMESPACES
            or ns in OPERATIONAL_NAMESPACE_SUFFIXES
            or any(ns.endswith(suffix) for suffix in OPERATIONAL_NAMESPACE_SUFFIXES)
        ):
            raise ValueError(message)
    for pair in attributes:
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            continue
        key, value = pair
        if (
            key == "source_kind"
            and isinstance(value, str)
            and value.strip().casefold() in OPERATIONAL_SOURCE_KINDS
        ):
            raise ValueError(message)
