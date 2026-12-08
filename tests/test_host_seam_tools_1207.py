"""End-to-end offline contract and adversarial tests for T2-1 host seam & Agent tools."""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from mr_mem.contracts import Scope, ScopeDomain
from mr_mem.integrations.host_seam import (
    HostMemoryEngine,
    agent_memory_tool_schemas,
    dispatch_agent_memory_tool,
)
from mr_mem.integrations.path_a_ingest import ThreadSignal
from mr_mem.integrations.workbench_host import (
    BoundUserContext,
    RoutingHostSourceReader,
    UserContextBinder,
    WorkbenchEventSourceReader,
    assert_experiential_source,
    wrap_workbench_resolver,
)
from mr_mem.memory.contracts import MemoryLifecycle
from mr_mem.memory.product import ThreadStatus
from mr_mem.memory.retrieval import MemoryRetrievalQuery, RetrievedMemoryCandidate
from mr_mem.memory.source import SourceRef


class _FakeClock:
    def __init__(self, start: datetime) -> None:
        self.current = start

    def now(self) -> datetime:
        return self.current

    def advance(self, seconds: int) -> datetime:
        self.current = self.current + timedelta(seconds=seconds)
        return self.current


class _InMemoryAuthorizer:
    def __init__(self) -> None:
        self.grants: set[tuple[str, str, str, str]] = set()
        self.checks: list[tuple[str, str, str, str]] = []

    def grant(self, principal_id: str, workspace_id: str, user_id: str, action: str) -> None:
        self.grants.add((principal_id, workspace_id, user_id, action))

    def revoke(self, principal_id: str, workspace_id: str, user_id: str, action: str) -> None:
        self.grants.discard((principal_id, workspace_id, user_id, action))

    def assert_allowed(
        self, *, principal_id: str, workspace_id: str, user_id: str, action: str
    ) -> None:
        key = (principal_id, workspace_id, user_id, action)
        self.checks.append(key)
        if key not in self.grants:
            raise PermissionError(f"denied: {key}")


class _InMemoryWorkbenchResolver:
    """Host-owned single-namespace WorkBench SQL simulator."""

    def __init__(self) -> None:
        self.events: dict[tuple[str, str], tuple[SourceRef, str]] = {}
        self.calls: list[tuple[str, str, str]] = []
        self.on_current_ref = None

    def put(self, workspace_id: str, event_id: str, ref: SourceRef, raw_text: str) -> None:
        self.events[(workspace_id, event_id)] = (ref, raw_text)

    def delete(self, workspace_id: str, event_id: str) -> None:
        self.events.pop((workspace_id, event_id), None)

    def current_event_ref(
        self, *, context: BoundUserContext, event_id: str
    ) -> SourceRef | None:
        self.calls.append(("ref", context.workspace_id, event_id))
        if self.on_current_ref is not None:
            self.on_current_ref()
        entry = self.events.get((context.workspace_id, event_id))
        return entry[0] if entry is not None else None

    def render_event(self, *, context: BoundUserContext, event_id: str) -> str | None:
        self.calls.append(("render", context.workspace_id, event_id))
        entry = self.events.get((context.workspace_id, event_id))
        return entry[1] if entry is not None else None


class _InMemoryGenericResolver:
    """Host-owned multi-namespace record resolver simulator (e.g. telegram.message)."""

    def __init__(self) -> None:
        self.records: dict[tuple[str, str, str], tuple[SourceRef, str]] = {}
        self.calls: list[tuple[str, str, str, str]] = []

    def put(self, ref: SourceRef, raw_text: str) -> None:
        self.records[(ref.source_namespace, ref.session_id, ref.record_id)] = (ref, raw_text)

    def current_record_ref(
        self,
        *,
        context: BoundUserContext,
        source_namespace: str,
        session_id: str,
        record_id: str,
    ) -> SourceRef | None:
        self.calls.append(("ref", source_namespace, session_id, record_id))
        entry = self.records.get((source_namespace, session_id, record_id))
        return entry[0] if entry is not None else None

    def render_record(
        self,
        *,
        context: BoundUserContext,
        source_namespace: str,
        session_id: str,
        record_id: str,
    ) -> str | None:
        self.calls.append(("render", source_namespace, session_id, record_id))
        entry = self.records.get((source_namespace, session_id, record_id))
        return entry[1] if entry is not None else None


class _LeakyVectorProvider:
    """Adversarial dense provider that attempts to leak another user's memory ID."""

    def __init__(self, leaked_ids: tuple[str, ...]) -> None:
        self._leaked_ids = leaked_ids

    def search(self, query: MemoryRetrievalQuery) -> tuple[RetrievedMemoryCandidate, ...]:
        return tuple(
            RetrievedMemoryCandidate(
                memory_id=mid,
                provider="leaky-dense",
                provider_ref=f"vec:{mid}",
                score=0.99,
            )
            for mid in self._leaked_ids
        )


def _ref_to_dict(ref: SourceRef) -> dict[str, Any]:
    out: dict[str, Any] = {
        "source_namespace": ref.source_namespace,
        "session_id": ref.session_id,
        "record_id": ref.record_id,
        "occurred_at": ref.occurred_at.isoformat(),
    }
    if ref.revision is not None:
        out["revision"] = ref.revision
    if ref.fingerprint is not None:
        out["fingerprint"] = ref.fingerprint
    return out


# 1. Dual-tool E2E loop: no raw-text duplication + single search returns SB & source text
def test_1_dual_tool_e2e_no_raw_duplication_and_single_search_hydration(tmp_path: Path) -> None:
    db_path = tmp_path / "memory.sqlite"
    clock = _FakeClock(datetime(2026, 12, 7, 10, 0, tzinfo=UTC))
    authz = _InMemoryAuthorizer()
    authz.grant("agent-a", "ws-1", "alice", "memory.write")
    authz.grant("agent-b", "ws-1", "alice", "memory.read")
    binder = UserContextBinder(authz)

    wb_resolver = _InMemoryWorkbenchResolver()
    tg_resolver = _InMemoryGenericResolver()

    raw_wb_secret = "RAW_WB_PASSAGE_DO_NOT_COPY_INTO_SQLITE_98765"
    raw_tg_secret = "RAW_TG_PASSAGE_DO_NOT_COPY_INTO_SQLITE_54321"
    wb_ref = SourceRef(
        source_namespace=WorkbenchEventSourceReader.NAMESPACE,
        session_id="ws-1",
        record_id="evt-101",
        occurred_at=datetime(2026, 12, 7, 9, 30, tzinfo=UTC),
        revision="1",
    )
    tg_ref = SourceRef(
        source_namespace="telegram.message",
        session_id="chat-alice",
        record_id="msg-55",
        occurred_at=datetime(2026, 12, 7, 9, 45, tzinfo=UTC),
        revision="v1",
    )
    wb_resolver.put("ws-1", "evt-101", wb_ref, raw_wb_secret)
    tg_resolver.put(tg_ref, raw_tg_secret)

    resolvers = {
        WorkbenchEventSourceReader.NAMESPACE: wrap_workbench_resolver(wb_resolver),
        "telegram.message": tg_resolver,
    }

    with HostMemoryEngine(db_path, clock=clock) as engine:
        sess_a = engine.bind_session(
            binder=binder,
            authorizer=authz,
            resolvers=resolvers,
            authenticated_principal_id="agent-a",
            workspace_id="ws-1",
            target_user_id="alice",
            capability="memory.write",
        )
        sess_b = engine.bind_session(
            binder=binder,
            authorizer=authz,
            resolvers=resolvers,
            authenticated_principal_id="agent-b",
            workspace_id="ws-1",
            target_user_id="alice",
            capability="memory.read",
        )

        write_res = dispatch_agent_memory_tool(
            sess_a,
            "memory_write",
            {
                "content": "Alice chose Rust for the settlement engine due to latency.",
                "source_refs": [_ref_to_dict(wb_ref), _ref_to_dict(tg_ref)],
            },
        )
        assert write_res["memory_id"].startswith("semantic-")

        # Verify raw host passages are NOT stored anywhere in memory.sqlite.
        raw_bytes = db_path.read_bytes()
        assert raw_wb_secret.encode("utf-8") not in raw_bytes
        assert raw_tg_secret.encode("utf-8") not in raw_bytes
        conn = sqlite3.connect(db_path)
        try:
            payloads = [row[0] for row in conn.execute("SELECT payload FROM canonical_memory")]
        finally:
            conn.close()
        assert len(payloads) == 1
        assert raw_wb_secret not in payloads[0]
        assert raw_tg_secret not in payloads[0]

        # Single memory_search returns both compiled SB and rehydrated host source passages.
        search_res = dispatch_agent_memory_tool(
            sess_b,
            "memory_search",
            {"query": "Rust settlement engine", "limit": 10},
        )
        items = search_res["items"]
        kinds = [item["kind"] for item in items]
        assert "memory" in kinds
        assert "source" in kinds
        assert any(
            "Rust for the settlement engine" in i["content"]
            for i in items
            if i["kind"] == "memory"
        )
        source_texts = {i["content"] for i in items if i["kind"] == "source"}
        assert raw_wb_secret in source_texts
        assert raw_tg_secret in source_texts


# 2. Cross-user & shared-workspace isolation (including zero dense-candidate bypass)
def test_2_shared_workspace_user_isolation_and_no_vector_bypass(tmp_path: Path) -> None:
    db_path = tmp_path / "memory.sqlite"
    clock = _FakeClock(datetime(2026, 12, 7, 11, 0, tzinfo=UTC))
    authz = _InMemoryAuthorizer()
    authz.grant("agent-alice", "shared-ws", "alice", "memory.write")
    authz.grant("agent-alice", "shared-ws", "alice", "memory.read")
    authz.grant("agent-c", "shared-ws", "charlie", "memory.read")
    binder = UserContextBinder(authz)

    wb_resolver = _InMemoryWorkbenchResolver()
    ref_alice = SourceRef(
        source_namespace=WorkbenchEventSourceReader.NAMESPACE,
        session_id="shared-ws",
        record_id="evt-secret-alice",
        occurred_at=datetime(2026, 12, 7, 10, 50, tzinfo=UTC),
        revision="1",
    )
    wb_resolver.put("shared-ws", "evt-secret-alice", ref_alice, "Alice private payroll note")

    with HostMemoryEngine(db_path, clock=clock) as engine:
        alice_write = engine.bind_session(
            binder=binder,
            authorizer=authz,
            resolvers=wb_resolver,
            authenticated_principal_id="agent-alice",
            workspace_id="shared-ws",
            target_user_id="alice",
            capability="memory.write",
        )
        receipt = alice_write.write(
            content="Alice approved the confidential Q4 compensation budget.",
            source_refs=(ref_alice,),
        )

        # Agent C in the same shared-ws without alice's grant cannot bind to alice.
        with pytest.raises(PermissionError):
            engine.bind_session(
                binder=binder,
                authorizer=authz,
                resolvers=wb_resolver,
                authenticated_principal_id="agent-c",
                workspace_id="shared-ws",
                target_user_id="alice",
                capability="memory.read",
            )

        # Even with an adversarial extra_retrieval returning Alice's memory_id,
        # Agent C's charlie-scoped session gets nothing from get_by_id or search.
        engine.extra_retrieval = _LeakyVectorProvider((receipt.memory_id,))
        charlie_read = engine.bind_session(
            binder=binder,
            authorizer=authz,
            resolvers=wb_resolver,
            authenticated_principal_id="agent-c",
            workspace_id="shared-ws",
            target_user_id="charlie",
            capability="memory.read",
        )
        assert charlie_read.get_by_id(receipt.memory_id) is None
        assert charlie_read.search("confidential Q4 compensation budget") == ()


# 3. Post-bind grant revocation fails closed immediately across all operations
def test_3_post_bind_revocation_fails_closed(tmp_path: Path) -> None:
    db_path = tmp_path / "memory.sqlite"
    clock = _FakeClock(datetime(2026, 12, 7, 12, 0, tzinfo=UTC))
    authz = _InMemoryAuthorizer()
    authz.grant("agent-a", "ws-1", "alice", "memory.write")
    authz.grant("agent-a", "ws-1", "alice", "memory.read")
    binder = UserContextBinder(authz)

    wb_resolver = _InMemoryWorkbenchResolver()
    ref1 = SourceRef(
        source_namespace=WorkbenchEventSourceReader.NAMESPACE,
        session_id="ws-1",
        record_id="evt-1",
        occurred_at=datetime(2026, 12, 7, 11, 55, tzinfo=UTC),
        revision="1",
    )
    wb_resolver.put("ws-1", "evt-1", ref1, "Confidential sprint retrospective")

    with HostMemoryEngine(db_path, clock=clock) as engine:
        write_sess = engine.bind_session(
            binder=binder,
            authorizer=authz,
            resolvers=wb_resolver,
            authenticated_principal_id="agent-a",
            workspace_id="ws-1",
            target_user_id="alice",
            capability="memory.write",
        )
        read_sess = engine.bind_session(
            binder=binder,
            authorizer=authz,
            resolvers=wb_resolver,
            authenticated_principal_id="agent-a",
            workspace_id="ws-1",
            target_user_id="alice",
            capability="memory.read",
        )
        receipt = write_sess.write(
            content="Alice prefers asynchronous sprint reviews.",
            source_refs=(ref1,),
        )
        assert read_sess.get_by_id(receipt.memory_id) is not None
        assert len(read_sess.search("asynchronous sprint reviews")) >= 2

        # Mid-hydration race: grant revoked during current_ref blocks render_source.
        def _revoke_mid_call() -> None:
            authz.revoke("agent-a", "ws-1", "alice", "memory.read")

        wb_resolver.on_current_ref = _revoke_mid_call
        with pytest.raises(PermissionError):
            read_sess.reader.render_source(read_sess.scope, ref1)
        wb_resolver.on_current_ref = None

        # Revoke write as well; every subsequent call must raise PermissionError.
        authz.revoke("agent-a", "ws-1", "alice", "memory.write")
        with pytest.raises(PermissionError):
            read_sess.search("asynchronous sprint reviews")
        with pytest.raises(PermissionError):
            read_sess.get_by_id(receipt.memory_id)
        with pytest.raises(PermissionError):
            read_sess.reader.render_source(read_sess.scope, ref1)
        with pytest.raises(PermissionError):
            write_sess.write(content="Another note", source_refs=(ref1,))
        with pytest.raises(PermissionError):
            write_sess.invalidate_source(ref1, deleted=True)


# 4. Host source revision/deletion + invalidate_source lifecycle linkage
def test_4_source_revision_deletion_and_invalidate_source(tmp_path: Path) -> None:
    db_path = tmp_path / "memory.sqlite"
    clock = _FakeClock(datetime(2026, 12, 7, 13, 0, tzinfo=UTC))
    authz = _InMemoryAuthorizer()
    authz.grant("agent-a", "ws-1", "alice", "memory.write")
    authz.grant("agent-a", "ws-1", "alice", "memory.read")
    binder = UserContextBinder(authz)

    wb_resolver = _InMemoryWorkbenchResolver()
    ref_v1 = SourceRef(
        source_namespace=WorkbenchEventSourceReader.NAMESPACE,
        session_id="ws-1",
        record_id="evt-1",
        occurred_at=datetime(2026, 12, 7, 12, 30, tzinfo=UTC),
        revision="1",
    )
    wb_resolver.put("ws-1", "evt-1", ref_v1, "Original raw passage rev-1")

    with HostMemoryEngine(db_path, clock=clock) as engine:
        write_sess = engine.bind_session(
            binder=binder,
            authorizer=authz,
            resolvers=wb_resolver,
            authenticated_principal_id="agent-a",
            workspace_id="ws-1",
            target_user_id="alice",
            capability="memory.write",
        )
        read_sess = engine.bind_session(
            binder=binder,
            authorizer=authz,
            resolvers=wb_resolver,
            authenticated_principal_id="agent-a",
            workspace_id="ws-1",
            target_user_id="alice",
            capability="memory.read",
        )
        receipt = write_sess.write(
            content="Alice committed to deploying release v1 on Monday.",
            source_refs=(ref_v1,),
        )
        initial_hits = read_sess.search("deploying release Monday")
        assert any(i.kind == "source" and "rev-1" in i.content for i in initial_hits)

        # Host updates evt-1 from rev="1" to rev="2": stale memory must stop hydrating rev-1 text.
        ref_v2 = SourceRef(
            source_namespace=WorkbenchEventSourceReader.NAMESPACE,
            session_id="ws-1",
            record_id="evt-1",
            occurred_at=ref_v1.occurred_at,
            revision="2",
        )
        wb_resolver.put("ws-1", "evt-1", ref_v2, "Updated raw passage rev-2")
        assert read_sess.reader.render_source(read_sess.scope, ref_v1) is None
        stale_hits = read_sess.search("deploying release Monday")
        assert not any(i.kind == "source" for i in stale_hits)

        # Host notifies MR-Mem via invalidate_source -> lifecycle becomes INVALIDATED.
        clock.advance(60)
        invalidated = write_sess.invalidate_source(ref_v2, deleted=False)
        assert invalidated == (receipt.memory_id,)
        mem = read_sess.get_by_id(receipt.memory_id)
        assert mem is not None
        assert mem.lifecycle is MemoryLifecycle.INVALIDATED
        assert read_sess.search("deploying release Monday") == ()


# 5. Retry idempotency & no spurious Thread maturity accumulation
def test_5_retry_idempotency_and_thread_deduplication(tmp_path: Path) -> None:
    db_path = tmp_path / "memory.sqlite"
    clock = _FakeClock(datetime(2026, 12, 7, 14, 0, tzinfo=UTC))
    authz = _InMemoryAuthorizer()
    authz.grant("agent-a", "ws-1", "alice", "memory.write")
    binder = UserContextBinder(authz)

    wb_resolver = _InMemoryWorkbenchResolver()
    ref1 = SourceRef(
        source_namespace=WorkbenchEventSourceReader.NAMESPACE,
        session_id="ws-1",
        record_id="evt-retry-1",
        occurred_at=datetime(2026, 12, 7, 13, 55, tzinfo=UTC),
        revision="1",
    )
    wb_resolver.put("ws-1", "evt-retry-1", ref1, "Drafting Q4 report outline")

    with HostMemoryEngine(db_path, clock=clock) as engine:
        write_sess = engine.bind_session(
            binder=binder,
            authorizer=authz,
            resolvers=wb_resolver,
            authenticated_principal_id="agent-a",
            workspace_id="ws-1",
            target_user_id="alice",
            capability="memory.write",
        )
        sig = ThreadSignal(
            action="track",
            question="Q4 quarterly report direction",
            summary="Outline drafted",
            mature=False,
        )
        receipts = [
            write_sess.write(
                content="Alice started drafting the Q4 quarterly report outline.",
                source_refs=(ref1,),
                thread_signal=sig,
            )
            for _ in range(3)
        ]
        assert len({r.memory_id for r in receipts}) == 1
        assert len(engine.core.canonical.load_all()) == 1

        threads = engine.core.products.list_threads(write_sess.scope)
        assert len(threads) == 1
        assert threads[0].status is ThreadStatus.OPEN
        assert threads[0].handoff_memory_ids == (receipts[0].memory_id,)


# 6. Operational receipt guard blocks system/tool receipts
def test_6_operational_receipt_guard_rejects_non_experiential_sources(tmp_path: Path) -> None:
    db_path = tmp_path / "memory.sqlite"
    clock = _FakeClock(datetime(2026, 12, 7, 15, 0, tzinfo=UTC))
    authz = _InMemoryAuthorizer()
    authz.grant("agent-a", "ws-1", "alice", "memory.write")
    binder = UserContextBinder(authz)

    generic_resolver = _InMemoryGenericResolver()
    now = datetime(2026, 12, 7, 14, 50, tzinfo=UTC)

    bad_namespaces = (
        "agent-workbench.op-receipt",
        "telegram.delivery-ack",
        "host.run-status",
        "scheduler.timer-tick",
    )
    for ns in bad_namespaces:
        ref = SourceRef(source_namespace=ns, session_id="ws-1", record_id="r-1", occurred_at=now)
        with pytest.raises(ValueError, match="operational receipts cannot be admitted"):
            assert_experiential_source((ref,), ())

    normal_ref = SourceRef(
        source_namespace="agent-workbench.task-event",
        session_id="ws-1",
        record_id="evt-ok",
        occurred_at=now,
        revision="1",
    )
    generic_resolver.put(normal_ref, "Tool returned 200 OK")

    op_ref = SourceRef(
        source_namespace="agent-workbench.op-receipt",
        session_id="ws-1",
        record_id="rcpt-1",
        occurred_at=now,
        revision="1",
    )
    generic_resolver.put(op_ref, "Delivery acknowledged")

    with HostMemoryEngine(db_path, clock=clock) as engine:
        write_sess = engine.bind_session(
            binder=binder,
            authorizer=authz,
            resolvers={
                "agent-workbench.task-event": generic_resolver,
                "agent-workbench.op-receipt": generic_resolver,
            },
            authenticated_principal_id="agent-a",
            workspace_id="ws-1",
            target_user_id="alice",
            capability="memory.write",
        )
        with pytest.raises(ValueError, match="operational receipts cannot be admitted"):
            write_sess.write(
                content="Telegram delivery succeeded.",
                source_refs=(op_ref,),
            )
        for bad_kind in (
            "operational_receipt",
            "delivery_ack",
            "tool_status",
            "run_outcome",
            "timer_tick",
        ):
            with pytest.raises(ValueError, match="operational receipts cannot be admitted"):
                write_sess.write(
                    content="Tool returned 200 OK.",
                    source_refs=(normal_ref,),
                    attributes=(("source_kind", bad_kind),),
                )
        assert engine.core.canonical.load_all() == ()


# 7. Bitemporal as_of historical replay across SUPERSEDED and INVALIDATED transitions
def test_7_bitemporal_as_of_replay_across_superseded_and_invalidated(tmp_path: Path) -> None:
    db_path = tmp_path / "memory.sqlite"
    t1 = datetime(2026, 12, 7, 10, 0, tzinfo=UTC)
    t2 = datetime(2026, 12, 7, 11, 0, tzinfo=UTC)
    t3 = datetime(2026, 12, 7, 12, 0, tzinfo=UTC)
    t4 = datetime(2026, 12, 7, 13, 0, tzinfo=UTC)
    clock = _FakeClock(t1)

    authz = _InMemoryAuthorizer()
    authz.grant("agent-a", "ws-1", "alice", "memory.write")
    authz.grant("agent-a", "ws-1", "alice", "memory.read")
    binder = UserContextBinder(authz)

    wb_resolver = _InMemoryWorkbenchResolver()
    ref1 = SourceRef(
        source_namespace=WorkbenchEventSourceReader.NAMESPACE,
        session_id="ws-1",
        record_id="evt-v1",
        occurred_at=t1,
        revision="1",
    )
    ref2 = SourceRef(
        source_namespace=WorkbenchEventSourceReader.NAMESPACE,
        session_id="ws-1",
        record_id="evt-v2",
        occurred_at=t2,
        revision="1",
    )
    ref3 = SourceRef(
        source_namespace=WorkbenchEventSourceReader.NAMESPACE,
        session_id="ws-1",
        record_id="evt-v3",
        occurred_at=t3,
        revision="1",
    )
    wb_resolver.put("ws-1", "evt-v1", ref1, "I love dark espresso coffee every morning.")
    wb_resolver.put("ws-1", "evt-v2", ref2, "I switched to oolong tea instead of coffee.")
    wb_resolver.put("ws-1", "evt-v3", ref3, "Booked a dentist appointment for Friday.")

    with HostMemoryEngine(db_path, clock=clock) as engine:
        write_sess = engine.bind_session(
            binder=binder,
            authorizer=authz,
            resolvers=wb_resolver,
            authenticated_principal_id="agent-a",
            workspace_id="ws-1",
            target_user_id="alice",
            capability="memory.write",
        )
        read_sess = engine.bind_session(
            binder=binder,
            authorizer=authz,
            resolvers=wb_resolver,
            authenticated_principal_id="agent-a",
            workspace_id="ws-1",
            target_user_id="alice",
            capability="memory.read",
        )

        # T1: V1
        v1 = write_sess.write(
            content="Alice prefers dark espresso coffee in the morning.",
            source_refs=(ref1,),
        )
        # T2: V2 supersedes V1
        clock.current = t2
        v2 = write_sess.write(
            content="Alice switched to oolong tea instead of espresso coffee.",
            source_refs=(ref2,),
            supersedes_memory_id=v1.memory_id,
        )
        # T3: V3 unrelated memory
        clock.current = t3
        v3 = write_sess.write(
            content="Alice booked a dentist appointment on Friday.",
            source_refs=(ref3,),
        )
        # T4: V3 invalidated
        clock.current = t4
        assert write_sess.invalidate_source(ref3, deleted=True) == (v3.memory_id,)

        # as_of=T1: recalls V1 (despite SUPERSEDED at HEAD), does NOT see V2 or V3
        at_t1 = read_sess.search("espresso coffee", as_of=t1)
        at_t1_ids = {i.item_id for i in at_t1 if i.kind == "memory"}
        assert at_t1_ids == {f"memory:{v1.memory_id}"}
        assert read_sess.search("oolong tea", as_of=t1) == ()
        assert read_sess.search("dentist appointment", as_of=t1) == ()

        # as_of=T3 (ISO string form): recalls V2 and V3 (despite V3 INVALIDATED at T4), not V1
        at_t3_tea = read_sess.search("oolong tea", as_of=t3.isoformat())
        assert {i.item_id for i in at_t3_tea if i.kind == "memory"} == {f"memory:{v2.memory_id}"}
        at_t3_dentist = read_sess.search("dentist appointment", as_of=int(t3.timestamp() * 1000))
        assert {i.item_id for i in at_t3_dentist if i.kind == "memory"} == {
            f"memory:{v3.memory_id}"
        }
        at_t3_coffee = read_sess.search("espresso coffee", as_of=t3)
        assert f"memory:{v1.memory_id}" not in {i.item_id for i in at_t3_coffee}

        # Live search (as_of=None): only V2 is active
        live_tea = read_sess.search("oolong tea", as_of=None)
        assert {i.item_id for i in live_tea if i.kind == "memory"} == {f"memory:{v2.memory_id}"}
        assert read_sess.search("dentist appointment", as_of=None) == ()

        # Invalid as_of inputs rejected
        for bad_as_of in (True, "2026-12-07T10:00:00", datetime(2026, 12, 7, 10, 0), float("nan")):
            with pytest.raises(ValueError):
                read_sess.search("oolong tea", as_of=bad_as_of)  # type: ignore[arg-type]


# 8. Prompt injection field-injection guard & unregistered namespace pre-SQL rejection
def test_8_schema_zero_privilege_and_prompt_injection_rejected(tmp_path: Path) -> None:
    schemas = agent_memory_tool_schemas()
    assert len(schemas) == 2
    names = tuple(s["name"] for s in schemas)
    assert names == ("memory_write", "memory_search")

    forbidden = {"user_id", "principal_id", "workspace_id", "scope", "capability"}

    def _walk_property_keys(node: Any) -> set[str]:
        found: set[str] = set()
        if isinstance(node, dict):
            props = node.get("properties")
            if isinstance(props, dict):
                found.update(props.keys())
                for v in props.values():
                    found.update(_walk_property_keys(v))
            for k, v in node.items():
                if k != "properties":
                    found.update(_walk_property_keys(v))
        elif isinstance(node, list):
            for item in node:
                found.update(_walk_property_keys(item))
        return found

    for schema in schemas:
        assert schema["parameters"]["additionalProperties"] is False
        assert not (_walk_property_keys(schema) & forbidden)

    db_path = tmp_path / "memory.sqlite"
    authz = _InMemoryAuthorizer()
    authz.grant("agent-a", "ws-1", "alice", "memory.read")
    authz.grant("agent-a", "ws-1", "alice", "memory.write")
    binder = UserContextBinder(authz)
    wb_resolver = _InMemoryWorkbenchResolver()

    with HostMemoryEngine(db_path) as engine:
        read_sess = engine.bind_session(
            binder=binder,
            authorizer=authz,
            resolvers=wb_resolver,
            authenticated_principal_id="agent-a",
            workspace_id="ws-1",
            target_user_id="alice",
            capability="memory.read",
        )
        write_sess = engine.bind_session(
            binder=binder,
            authorizer=authz,
            resolvers=wb_resolver,
            authenticated_principal_id="agent-a",
            workspace_id="ws-1",
            target_user_id="alice",
            capability="memory.write",
        )

        # Injected identity/scope arguments rejected before touching engine.
        for injected in (
            {"query": "secret", "user_id": "victim"},
            {"query": "secret", "scope": {"domain": "user", "user_id": "victim"}},
            {"query": "secret", "workspace_id": "other-ws"},
            {"query": "secret", "principal_id": "admin"},
            {"query": "secret", "capability": "memory.write"},
        ):
            with pytest.raises(ValueError, match="unexpected fields"):
                dispatch_agent_memory_tool(read_sess, "memory_search", injected)

        with pytest.raises(ValueError, match="unexpected fields"):
            dispatch_agent_memory_tool(
                write_sess,
                "memory_write",
                {
                    "content": "Injected write",
                    "source_refs": [
                        {
                            "source_namespace": WorkbenchEventSourceReader.NAMESPACE,
                            "session_id": "ws-1",
                            "record_id": "evt-1",
                            "occurred_at": "2026-12-07T10:00:00+00:00",
                        }
                    ],
                    "user_id": "victim",
                },
            )

        # Unknown / unexposed tool names rejected (no separate read or get_by_id).
        for bad_tool in ("memory_read", "get_by_id", "invalidate_source"):
            with pytest.raises(ValueError, match="unsupported memory tool"):
                dispatch_agent_memory_tool(read_sess, bad_tool, {})

        # RoutingHostSourceReader rejects unregistered namespace and wrong scope before SQL.
        router = RoutingHostSourceReader(
            context=read_sess.context,
            authorizer=authz,
            resolvers={WorkbenchEventSourceReader.NAMESPACE: wrap_workbench_resolver(wb_resolver)},
            enforce_workspace_session=True,
        )
        unregistered = SourceRef(
            source_namespace="unregistered.ns",
            session_id="ws-1",
            record_id="evt-1",
            occurred_at=datetime(2026, 12, 7, 10, 0, tzinfo=UTC),
        )
        wrong_ws = SourceRef(
            source_namespace=WorkbenchEventSourceReader.NAMESPACE,
            session_id="other-ws",
            record_id="evt-1",
            occurred_at=datetime(2026, 12, 7, 10, 0, tzinfo=UTC),
        )
        assert router.current_ref(read_sess.scope, unregistered) is None
        assert router.current_ref(read_sess.scope, wrong_ws) is None
        assert router.current_ref(Scope(ScopeDomain.USER, user_id="other"), wrong_ws) is None
        assert wb_resolver.calls == []
