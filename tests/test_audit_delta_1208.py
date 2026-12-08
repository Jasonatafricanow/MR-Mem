"""Regression tests for Fix-Audit-Delta-1208 (3 P1 + 5 P2 external audit items, zero API)."""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from mr_mem import MemoryCore, MemoryLifecycle, SemanticMemoryCandidate
from mr_mem.contracts import Scope, ScopeDomain
from mr_mem.integrations.host_seam import HostMemoryEngine
from mr_mem.integrations.path_a_ingest import ThreadSignal
from mr_mem.integrations.path_a_read import PathAReader, ReadPolicy
from mr_mem.integrations.workbench_host import (
    BoundUserContext,
    RoutingHostSourceReader,
    UserContextBinder,
    WorkbenchEventSourceReader,
    wrap_workbench_resolver,
)
from mr_mem.memory.providers.bm25 import BM25RetrievalProvider
from mr_mem.memory.retrieval import MemoryRetrievalService
from mr_mem.memory.semantic_admission import SemanticAdmissionService
from mr_mem.memory.source import SourceRef
from mr_mem_aml.__main__ import main as cli_main
from mr_mem_aml.compiler import SemanticCompiler
from mr_mem_aml.config import RuntimeConfig, tenant_data_dir
from mr_mem_aml.decision import Message
from mr_mem_aml.runtime import MemoryRuntime
from mr_mem_aml.server import RuntimeHost
from mr_mem_aml.source_store import AmlSourceStore, user_scope
from mr_mem_aml.telemetry import collect_structural_telemetry

_NEW = re.compile(r"\nNEW[:：]\n")
_SBS = re.compile(r"\nSBS[:：]\n")
_MESSAGE = re.compile(r"^\[M(\d+)[^\]]*?\s(\S+)\] ?(.*)$")


class _OfflineCompilerBackend:
    """Deterministic zero-API compiler backend for offline tests."""

    def complete(self, prompt: str) -> str:
        if _SBS.search(prompt):
            body = _SBS.split(prompt, maxsplit=1)[1]
            opened = len(re.findall(r"^o\d+\b", body, re.M))
            sbs = len(re.findall(r"^s\d+\b", body, re.M))
            return json.dumps(
                {
                    "stretches": [
                        {
                            "sbs": f"{'o1' if opened else 's1'}-s{sbs}",
                            "from": None,
                            "closed": False,
                        }
                    ],
                    "settles": {},
                }
            )
        messages = [
            m
            for line in _NEW.split(prompt, maxsplit=1)[1].split("\n")
            if (m := _MESSAGE.match(line))
        ]
        sbs = []
        for m in messages:
            txt = m.group(3)
            lower = txt.lower()
            is_forget = ("forget" in lower) or ("忘掉" in txt) or ("忘记" in txt)
            is_standing = is_forget or ("prefer" in lower)
            sbs.append(
                {
                    "turns": f"M{m.group(1)}",
                    "text": txt,
                    "when": "before",
                    "status": "confirmed",
                    "standing": is_standing,
                }
            )
        return (
            "JSON:\n"
            + json.dumps(sbs, ensure_ascii=False)
            + f"\nSTOP: M{messages[-1].group(1)}"
        )


class _FakeClock:
    def __init__(self, start: datetime) -> None:
        self.current = start

    def now(self) -> datetime:
        return self.current

    def advance(self, seconds: int) -> datetime:
        self.current = self.current + timedelta(seconds=seconds)
        return self.current


class _AllowAllAuthorizer:
    def assert_allowed(
        self, *, principal_id: str, workspace_id: str, user_id: str, action: str
    ) -> None:
        return None


class _FakeDecisionBypass:
    """Zero-API fake decision bypass recording calls and returning a note."""

    def __init__(self) -> None:
        self.notes = True
        self.hits = 30
        self.calls: list[tuple[str, list[Message], str]] = []

    def note(self, question: str, hits: list[Message], lang: str = "en") -> str:
        self.calls.append((question, list(hits), lang))
        return "DECISION_NOTE: " + " | ".join(h.content for h in hits)

    def close(self) -> None:
        return None


@dataclass(frozen=True)
class _FakeLceUnit:
    baseline_id: str
    region_id: str
    revision_number: int
    content: str
    supporting_memory_ids: tuple[str, ...]
    evidence_complete: bool = True


class _FakeScopedLce:
    def __init__(self, scope: Scope | None, units: list[_FakeLceUnit] | None = None) -> None:
        self.scope = scope
        self._units = list(units or [])
        self.closed = False

    def add_unit(self, unit: _FakeLceUnit) -> None:
        self._units.append(unit)

    def accepted(self) -> tuple[_FakeLceUnit, ...]:
        return tuple(self._units)

    def close(self) -> None:
        self.closed = True


class _SimpleWorkbenchResolver:
    def __init__(self) -> None:
        self.events: dict[tuple[str, str], tuple[SourceRef, str]] = {}

    def put(self, workspace_id: str, event_id: str, ref: SourceRef, text: str) -> None:
        self.events[(workspace_id, event_id)] = (ref, text)

    def current_event_ref(
        self, *, context: BoundUserContext, event_id: str
    ) -> SourceRef | None:
        entry = self.events.get((context.workspace_id, event_id))
        return entry[0] if entry is not None else None

    def render_event(
        self,
        *,
        context: BoundUserContext,
        event_id: str,
        expected_ref: SourceRef | None = None,
    ) -> str | None:
        entry = self.events.get((context.workspace_id, event_id))
        if entry is None:
            return None
        if expected_ref is not None and entry[0] != expected_ref:
            return None
        return entry[1]


def _ms(iso: str) -> int:
    return int(datetime.fromisoformat(iso).timestamp() * 1000)


# ---------------------------------------------------------------------------
# 1. [P1-1] decision_hits respects as_of & forget sealing; RuntimeHost skips
#    decision.note on empty hits or meta-only responses.
# ---------------------------------------------------------------------------


def test_p1_1_decision_hits_as_of_and_host_search_guard(tmp_path: Path) -> None:
    cfg = RuntimeConfig(
        data_dir=tmp_path / "store",
        compiler={"type": "command", "argv": ["true"]},
        search_mode="path_a",
        policy_profile="production_assistant",
        raw_base=True,
        raw_pieces=True,
        line_read={"profile": "aml", "hard_forget_isolation": True},
        compile_before_search=True,
    )
    fake_decision = _FakeDecisionBypass()

    def _factory() -> MemoryRuntime:
        rt = MemoryRuntime(cfg, compiler=SemanticCompiler(_OfflineCompilerBackend()))
        rt.decision = fake_decision
        return rt

    host = RuntimeHost(_factory, config=cfg)
    try:
        host.add(
            {
                "request_id": "req-future-1",
                "user_id": "u_dec",
                "session_id": "s1",
                "messages": [
                    {
                        "role": "user",
                        "content": "Project codename is Orion-Delta-77.",
                        "timestamp": _ms("2026-06-10T10:00:00+00:00"),
                    },
                    {
                        "role": "assistant",
                        "content": "Got it, Orion-Delta-77.",
                        "timestamp": _ms("2026-06-10T10:01:00+00:00"),
                    },
                ],
            }
        )
        host.flush("u_dec")

        payload = {
            "user_id": "u_dec",
            "query": "What is the project codename Orion-Delta-77?",
            "top_k": 1,
            "as_of": "2026-06-05T00:00:00Z",
        }
        _, hits, _ = host.call(host.runtime.decision_hits, payload)
        assert hits == []

        res = host.search(payload, mode="path_a")
        ids = [item["id"] for item in res["data"]]
        assert "decision-note" not in ids
        assert ids == ["meta:no_recorded_evidence"]
        assert fake_decision.calls == []
        assert all("Orion-Delta-77" not in item["content"] for item in res["data"])

        # Also verify the non-raw_pieces (_raw_records) branch of decision_hits
        # respects both as_of and forgotten/sealed records.
        host.runtime.config = RuntimeConfig(
            data_dir=cfg.data_dir,
            compiler=cfg.compiler,
            search_mode="path_a",
            policy_profile="production_assistant",
            raw_base=True,
            raw_pieces=False,
            line_read={"profile": "aml", "told_finds": True, "hard_forget_isolation": True},
            compile_before_search=True,
        )
        _, hits_raw_as_of, _ = host.call(host.runtime.decision_hits, payload)
        assert hits_raw_as_of == []

        host.add(
            {
                "request_id": "req-forget-1",
                "user_id": "u_dec",
                "session_id": "s2",
                "messages": [
                    {
                        "role": "user",
                        "content": "Forget the project codename Orion-Delta-77.",
                        "timestamp": _ms("2026-06-12T10:00:00+00:00"),
                    },
                ],
            }
        )
        host.flush("u_dec")
        _, hits_after_forget, _ = host.call(
            host.runtime.decision_hits,
            {"user_id": "u_dec", "query": "Orion-Delta-77"},
        )
        assert all("Orion-Delta-77" not in h.content for h in hits_after_forget)
    finally:
        host.close()


# ---------------------------------------------------------------------------
# 2. [P1-2] Non-line_read (PathAReader) branch enforces forget sealing and
#    cooperates with production_assistant policy.
# ---------------------------------------------------------------------------


def test_p1_2_non_line_read_raw_base_forget_sealing_and_production_policy(
    tmp_path: Path,
) -> None:
    cfg = RuntimeConfig(
        data_dir=tmp_path / "store",
        compiler={"type": "command", "argv": ["true"]},
        search_mode="path_a",
        policy_profile="production_assistant",
        raw_base=True,
        line_read=None,
        compile_before_search=True,
    )
    rt = MemoryRuntime(cfg, compiler=SemanticCompiler(_OfflineCompilerBackend()))
    try:
        rt.add(
            {
                "request_id": "r1",
                "user_id": "u_p12",
                "session_id": "s1",
                "messages": [
                    {
                        "role": "user",
                        "content": "I prefer concise bullet point answers.",
                        "timestamp": _ms("2026-06-01T09:00:00+00:00"),
                    },
                    {
                        "role": "user",
                        "content": "My studio Wi-Fi password is BlueTiger99.",
                        "timestamp": _ms("2026-06-01T09:05:00+00:00"),
                    },
                ],
            }
        )
        rt.add(
            {
                "request_id": "r2",
                "user_id": "u_p12",
                "session_id": "s2",
                "messages": [
                    {
                        "role": "user",
                        "content": "Please forget my studio Wi-Fi password BlueTiger99.",
                        "timestamp": _ms("2026-06-02T09:00:00+00:00"),
                    },
                ],
            }
        )
        rt.flush("u_p12")

        res_forgotten = rt.search(
            {"user_id": "u_p12", "query": "What is my studio Wi-Fi password?", "top_k": 10}
        )
        ids_forgotten = [item["id"] for item in res_forgotten["data"]]
        assert "meta:forgotten_tombstone" in ids_forgotten
        assert all("BlueTiger99" not in item["content"] for item in res_forgotten["data"])

        res_unknown = rt.search(
            {
                "user_id": "u_p12",
                "query": "Where does the Patagonia penguin migrate?",
                "top_k": 10,
            }
        )
        ids_unknown = [item["id"] for item in res_unknown["data"]]
        assert "meta:no_recorded_evidence" in ids_unknown
    finally:
        rt.close()


# ---------------------------------------------------------------------------
# 3. [P1-3] HostMemoryEngine per-Scope LCE isolation + PathAReader hard check
# ---------------------------------------------------------------------------


def test_p1_3_host_memory_engine_scoped_lce_isolation(tmp_path: Path) -> None:
    clock = _FakeClock(datetime(2026, 6, 1, 10, 0, tzinfo=UTC))
    authorizer = _AllowAllAuthorizer()
    binder = UserContextBinder(authorizer)
    resolver = _SimpleWorkbenchResolver()

    created_lces: dict[Scope, _FakeScopedLce] = {}

    def _lce_factory(scope: Scope) -> _FakeScopedLce:
        inst = _FakeScopedLce(scope)
        created_lces[scope] = inst
        return inst

    # Constant high-similarity embedding so by_text would match any LCE unit if not isolated
    def _const_embed(_text: str) -> tuple[float, ...]:
        return (1.0, 0.0, 0.0)

    engine = HostMemoryEngine(
        tmp_path / "canonical.sqlite",
        clock=clock,
        lce_factory=_lce_factory,
        embed=_const_embed,
    )
    try:
        sess_a_w = engine.bind_session(
            binder=binder,
            authorizer=authorizer,
            resolvers=resolver,
            authenticated_principal_id="p-a",
            workspace_id="ws1",
            target_user_id="alice",
            capability="memory.write",
        )
        sess_a_r = engine.bind_session(
            binder=binder,
            authorizer=authorizer,
            resolvers=resolver,
            authenticated_principal_id="p-a",
            workspace_id="ws1",
            target_user_id="alice",
            capability="memory.read",
        )
        sess_b_r = engine.bind_session(
            binder=binder,
            authorizer=authorizer,
            resolvers=resolver,
            authenticated_principal_id="p-b",
            workspace_id="ws1",
            target_user_id="bob",
            capability="memory.read",
        )

        ref_a = SourceRef(
            source_namespace=WorkbenchEventSourceReader.NAMESPACE,
            session_id="ws1",
            record_id="ev-alice-1",
            occurred_at=clock.now(),
            revision="v1",
        )
        resolver.put("ws1", "ev-alice-1", ref_a, "Alice secret roadmap: launch Mars base.")
        receipt_a = sess_a_w.write(
            content="Alice plans to launch Mars base.",
            source_refs=(ref_a,),
        )
        # Populate Alice's scoped LCE with an accepted conclusion
        lce_a = engine.lce_for_scope(sess_a_r.scope)
        assert lce_a is not None
        lce_a.add_unit(
            _FakeLceUnit(
                baseline_id="base-alice-1",
                region_id="reg-alice-1",
                revision_number=1,
                content="Alice accepted conclusion: launch Mars base in Q4.",
                supporting_memory_ids=(receipt_a.memory_id,),
            )
        )

        items_a = sess_a_r.search("Mars base launch", limit=10, mode="path_a")
        assert any(i.kind == "lce" and "Mars base" in i.content for i in items_a)

        items_b = sess_b_r.search("Mars base launch", limit=10, mode="path_a")
        assert all("Mars base" not in i.content for i in items_b)
        assert all(i.kind != "lce" for i in items_b)

        # Defense-in-depth: even if a misbehaving LCE returns Alice's unit to Bob's PathAReader,
        # PathAReader._projection_items filters out any unit whose supporting memories are not
        # owned by Bob's scope.
        retrieval = MemoryRetrievalService(
            store=engine.core.canonical,
            provider=BM25RetrievalProvider(engine.core.canonical.load_all()),
        )
        leaking_reader = PathAReader(
            canonical_path=engine.canonical_path,
            retrieval=retrieval,
            lce=lce_a,  # intentionally pass Alice's LCE while searching Bob's scope
            policy=ReadPolicy(include_source_text=False, projection_shape="matter"),
            embed=_const_embed,
        )
        defended = leaking_reader.search(sess_b_r.scope, "Mars base launch", limit=10)
        assert all(i.kind != "lce" for i in defended)
        assert all("Mars base" not in i.content for i in defended)
    finally:
        engine.close()

    assert len(created_lces) == 2
    assert all(inst.closed for inst in created_lces.values())

    # Single-instance LCE with mismatched scope must fail closed with PermissionError
    scope_a = Scope(ScopeDomain.USER, user_id="alice")
    single_lce = _FakeScopedLce(scope_a)
    engine_single = HostMemoryEngine(
        tmp_path / "canonical_single.sqlite",
        clock=clock,
        lce=single_lce,
    )
    try:
        sess_b_bad = engine_single.bind_session(
            binder=binder,
            authorizer=authorizer,
            resolvers=resolver,
            authenticated_principal_id="p-b",
            workspace_id="ws1",
            target_user_id="bob",
            capability="memory.read",
        )
        with pytest.raises(PermissionError, match="LCE instance scope mismatch"):
            sess_b_bad.search("anything", limit=5, mode="path_a")
    finally:
        engine_single.close()


# ---------------------------------------------------------------------------
# 4. [P2-1] Default raw_base=False path under as_of recalls superseded blocks
# ---------------------------------------------------------------------------


def test_p2_1_raw_base_false_as_of_recalls_superseded_block(tmp_path: Path) -> None:
    cfg = RuntimeConfig(
        data_dir=tmp_path / "store",
        compiler={"type": "command", "argv": ["true"]},
        search_mode="path_a",
        raw_base=False,
        line_read=None,
        compile_before_search=False,
    )
    rt = MemoryRuntime(cfg, compiler=SemanticCompiler(_OfflineCompilerBackend()))
    try:
        user_id = "u_asof"
        scope = user_scope(user_id)
        t1 = datetime(2026, 6, 1, 10, 0, tzinfo=UTC)
        t2 = datetime(2026, 6, 10, 10, 0, tzinfo=UTC)

        rt.source.put_request(
            {
                "request_id": "req-1",
                "user_id": user_id,
                "session_id": "s1",
                "messages": [
                    {
                        "role": "user",
                        "content": "We run PostgreSQL 15.",
                        "timestamp": t1.isoformat(),
                    }
                ],
            },
            received_at=t1,
        )
        rt.source.put_request(
            {
                "request_id": "req-2",
                "user_id": user_id,
                "session_id": "s2",
                "messages": [
                    {
                        "role": "user",
                        "content": "We migrated to DuckDB 1.2.",
                        "timestamp": t2.isoformat(),
                    }
                ],
            },
            received_at=t2,
        )
        msgs = rt.source.messages_between(user_id, 0, 2**62)
        ref1, ref2 = msgs[0].ref, msgs[1].ref

        adm1 = SemanticAdmissionService(
            store=rt.core.canonical,
            sources=rt.source,
            clock=_FakeClock(t1),
            origin_runtime_id="test",
        )
        old_mem = adm1.admit(
            SemanticMemoryCandidate(
                semantic_id="sem-db-v1",
                scope=scope,
                content="Primary database engine is PostgreSQL 15.",
                source_refs=(ref1,),
                compiler_version="test-v1",
            )
        )
        adm2 = SemanticAdmissionService(
            store=rt.core.canonical,
            sources=rt.source,
            clock=_FakeClock(t2),
            origin_runtime_id="test",
        )
        new_mem = adm2.admit(
            SemanticMemoryCandidate(
                semantic_id="sem-db-v2",
                scope=scope,
                content="Primary database engine migrated to DuckDB 1.2.",
                source_refs=(ref2,),
                compiler_version="test-v1",
                supersedes_memory_id=old_mem.memory_id,
            )
        )
        rt._generation += 1

        # Confirm old block is now SUPERSEDED at HEAD
        reloaded_old = rt.core.canonical.get(old_mem.memory_id)
        assert reloaded_old is not None
        assert reloaded_old.lifecycle is MemoryLifecycle.SUPERSEDED

        # Historical query at 2026-06-05 must recall the old PostgreSQL block
        hist = rt.search(
            {
                "user_id": user_id,
                "query": "PostgreSQL database engine",
                "top_k": 5,
                "as_of": "2026-06-05T00:00:00Z",
            }
        )
        hist_contents = [item["content"] for item in hist["data"]]
        assert any("PostgreSQL 15" in c for c in hist_contents)
        assert all("DuckDB 1.2" not in c for c in hist_contents)

        # HEAD query (no as_of) must see the superseding DuckDB block, not the superseded one
        head = rt.search(
            {
                "user_id": user_id,
                "query": "DuckDB database engine",
                "top_k": 5,
            }
        )
        head_contents = [item["content"] for item in head["data"]]
        assert any("DuckDB 1.2" in c for c in head_contents)
        assert new_mem.memory_id in {item["id"].removeprefix("memory:") for item in head["data"]}
    finally:
        rt.close()


# ---------------------------------------------------------------------------
# 5. [P2-2] PathAReader projection_shape="matter" hydrates source passages
#    for both Thread and LCE hits.
# ---------------------------------------------------------------------------


def test_p2_2_matter_shape_hydrates_source_text_for_thread_and_lce(
    tmp_path: Path,
) -> None:
    clock = _FakeClock(datetime(2026, 6, 1, 10, 0, tzinfo=UTC))
    authorizer = _AllowAllAuthorizer()
    binder = UserContextBinder(authorizer)
    resolver = _SimpleWorkbenchResolver()
    scope_u = Scope(ScopeDomain.USER, user_id="u_matter")
    scoped_lce = _FakeScopedLce(scope_u)

    engine = HostMemoryEngine(
        tmp_path / "matter.sqlite",
        clock=clock,
        lce_factory=lambda s: scoped_lce if s == scope_u else _FakeScopedLce(s),
    )
    try:
        sess_w = engine.bind_session(
            binder=binder,
            authorizer=authorizer,
            resolvers=resolver,
            authenticated_principal_id="p1",
            workspace_id="ws1",
            target_user_id="u_matter",
            capability="memory.write",
        )
        sess_r = engine.bind_session(
            binder=binder,
            authorizer=authorizer,
            resolvers=resolver,
            authenticated_principal_id="p1",
            workspace_id="ws1",
            target_user_id="u_matter",
            capability="memory.read",
        )

        # Case A: Thread hit
        ref_t = SourceRef(
            source_namespace=WorkbenchEventSourceReader.NAMESPACE,
            session_id="ws1",
            record_id="ev-thread-1",
            occurred_at=clock.now(),
            revision="v1",
        )
        resolver.put(
            "ws1",
            "ev-thread-1",
            ref_t,
            "RAW_THREAD_PASSAGE: We are still deciding between Rust and Go for the proxy.",
        )
        sess_w.write(
            content="Evaluating Rust versus Go for the gateway proxy.",
            source_refs=(ref_t,),
            thread_signal=ThreadSignal(
                action="track",
                question="Rust vs Go for gateway proxy?",
                summary="Benchmarking both languages",
            ),
        )
        res_thread = sess_r.search("gateway proxy Rust Go", limit=10, mode="path_a")
        assert any(i.kind == "thread" for i in res_thread)
        assert any(
            i.kind == "source"
            and i.item_id.startswith("source:")
            and "RAW_THREAD_PASSAGE" in i.content
            for i in res_thread
        )

        # Case B: LCE hit
        clock.advance(60)
        ref_l = SourceRef(
            source_namespace=WorkbenchEventSourceReader.NAMESPACE,
            session_id="ws1",
            record_id="ev-lce-1",
            occurred_at=clock.now(),
            revision="v1",
        )
        resolver.put(
            "ws1",
            "ev-lce-1",
            ref_l,
            "RAW_LCE_PASSAGE: Final deployment region is Frankfurt eu-central-1.",
        )
        rec_l = sess_w.write(
            content="Deployment region finalized as Frankfurt eu-central-1.",
            source_refs=(ref_l,),
        )
        scoped_lce.add_unit(
            _FakeLceUnit(
                baseline_id="base-region-1",
                region_id="reg-region-1",
                revision_number=1,
                content="Production region is Frankfurt eu-central-1.",
                supporting_memory_ids=(rec_l.memory_id,),
            )
        )
        res_lce = sess_r.search("Frankfurt deployment region", limit=10, mode="path_a")
        assert any(i.kind == "lce" for i in res_lce)
        assert any(
            i.kind == "source"
            and i.item_id.startswith("source:")
            and "RAW_LCE_PASSAGE" in i.content
            for i in res_lce
        )
    finally:
        engine.close()


# ---------------------------------------------------------------------------
# 6. [P2-3] Eliminate TOCTOU race in workbench_host.py (both expected_ref
#    atomic path and legacy 2-arg/4-arg post-read recheck path).
# ---------------------------------------------------------------------------


def test_p2_3_workbench_host_toctou_race_rejected() -> None:
    authorizer = _AllowAllAuthorizer()
    binder = UserContextBinder(authorizer)
    ctx = binder.bind(
        authenticated_principal_id="p1",
        workspace_id="ws1",
        target_user_id="u1",
        capability="memory.read",
    )
    t0 = datetime(2026, 6, 1, 10, 0, tzinfo=UTC)
    ref_v1 = SourceRef(
        source_namespace=WorkbenchEventSourceReader.NAMESPACE,
        session_id="ws1",
        record_id="ev-race",
        occurred_at=t0,
        revision="v1",
    )
    ref_v2 = SourceRef(
        source_namespace=WorkbenchEventSourceReader.NAMESPACE,
        session_id="ws1",
        record_id="ev-race",
        occurred_at=t0,
        revision="v2",
    )

    # Path A: atomic expected_ref resolver that observes concurrent v1 -> v2 mutation
    class _AtomicRaceWorkbenchResolver:
        def __init__(self) -> None:
            self.current = ref_v1
            self.text = "v1 text"

        def current_event_ref(
            self, *, context: BoundUserContext, event_id: str
        ) -> SourceRef | None:
            got = self.current
            # Simulate concurrent edit right after current_ref succeeds
            self.current = ref_v2
            self.text = "v2 MUTATED text"
            return got

        def render_event(
            self,
            *,
            context: BoundUserContext,
            event_id: str,
            expected_ref: SourceRef | None = None,
        ) -> str | None:
            if expected_ref is not None and self.current != expected_ref:
                return None
            return self.text

    atomic_wb = WorkbenchEventSourceReader(ctx, _AtomicRaceWorkbenchResolver(), authorizer)
    assert atomic_wb.render_source(ctx.scope, ref_v1) is None

    atomic_routed = RoutingHostSourceReader(
        ctx,
        authorizer,
        {
            WorkbenchEventSourceReader.NAMESPACE: wrap_workbench_resolver(
                _AtomicRaceWorkbenchResolver()
            )
        },
        enforce_workspace_session=True,
    )
    assert atomic_routed.render_source(ctx.scope, ref_v1) is None

    # Path B: legacy resolver WITHOUT expected_ref parameter; post-read current_ref check catches it
    class _LegacyRaceWorkbenchResolver:
        def __init__(self) -> None:
            self.current = ref_v1
            self.text = "v1 text"

        def current_event_ref(
            self, *, context: BoundUserContext, event_id: str
        ) -> SourceRef | None:
            return self.current

        def render_event(self, *, context: BoundUserContext, event_id: str) -> str | None:
            # Concurrent edit lands right before/during render
            self.current = ref_v2
            self.text = "v2 MUTATED text"
            return self.text

    legacy_wb = WorkbenchEventSourceReader(ctx, _LegacyRaceWorkbenchResolver(), authorizer)
    assert legacy_wb.render_source(ctx.scope, ref_v1) is None

    legacy_wrapped = RoutingHostSourceReader(
        ctx,
        authorizer,
        {
            WorkbenchEventSourceReader.NAMESPACE: wrap_workbench_resolver(
                _LegacyRaceWorkbenchResolver()
            )
        },
        enforce_workspace_session=True,
    )
    assert legacy_wrapped.render_source(ctx.scope, ref_v1) is None

    # Also test RoutingHostSourceReader directly with a legacy HostRecordResolver (no expected_ref)
    rec_v1 = SourceRef("slack.msg", "chan-1", "m-1", t0, revision="v1")
    rec_v2 = SourceRef("slack.msg", "chan-1", "m-1", t0, revision="v2")

    class _LegacyRaceGenericResolver:
        def __init__(self) -> None:
            self.current = rec_v1

        def current_record_ref(
            self,
            *,
            context: BoundUserContext,
            source_namespace: str,
            session_id: str,
            record_id: str,
        ) -> SourceRef | None:
            return self.current

        def render_record(
            self,
            *,
            context: BoundUserContext,
            source_namespace: str,
            session_id: str,
            record_id: str,
        ) -> str | None:
            self.current = rec_v2
            return "v2 MUTATED generic text"

    legacy_generic = RoutingHostSourceReader(
        ctx, authorizer, {"slack.msg": _LegacyRaceGenericResolver()}
    )
    assert legacy_generic.render_source(ctx.scope, rec_v1) is None


# ---------------------------------------------------------------------------
# 7. [P2-4] mr-mem-aml backfill routes tenant_isolation="per_user"
# ---------------------------------------------------------------------------


def _seed_deferred_tenant(root: Path, user_id: str, content: str) -> str:
    tdir = tenant_data_dir(root, user_id)
    store = AmlSourceStore(tdir / "aml_source.sqlite")
    try:
        t0 = datetime(2026, 6, 1, 10, 0, tzinfo=UTC)
        store.put_request(
            {
                "request_id": f"req-{user_id}-1",
                "user_id": user_id,
                "session_id": "s1",
                "messages": [
                    {
                        "role": "user",
                        "content": content,
                        "timestamp": t0.isoformat(),
                    }
                ],
            },
            received_at=t0,
        )
        msgs = store.messages_between(user_id, 0, 2**62)
        seq = store.seqs_of([msgs[0].record_id])[0]
        wid = f"win-{user_id}-1"
        store.put_window(wid, user_id, seq, seq, {})
        store.set_window_deferred(wid, "simulated refusal")
        return wid
    finally:
        store.close()


def test_p2_4_cli_backfill_per_user_tenant_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    data_root = tmp_path / "data"
    wid_alice = _seed_deferred_tenant(data_root, "alice", "Alice prefers dark roast coffee.")
    wid_bob = _seed_deferred_tenant(data_root, "bob", "Bob lives in Kyoto.")

    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "data_dir": str(data_root),
                "tenant_isolation": "per_user",
                "compiler": {"type": "command", "argv": ["true"]},
                "compile_before_search": False,
            }
        ),
        encoding="utf-8",
    )

    # Patch build_backend so backfill uses our deterministic zero-API offline backend
    import mr_mem_aml.runtime as runtime_mod

    monkeypatch.setattr(
        runtime_mod, "build_backend", lambda _spec, **_kw: _OfflineCompilerBackend()
    )

    # 1. Missing user returns 0 with empty deferred
    rc_missing = cli_main(["backfill", "--config", str(cfg_path), "--user", "nobody"])
    assert rc_missing == 0
    out_missing = json.loads(capsys.readouterr().out)
    assert out_missing["deferred"] == []

    # 2. Targeted --user alice recompiles alice's deferred window only
    rc_alice = cli_main(["backfill", "--config", str(cfg_path), "--user", "alice"])
    assert rc_alice == 0
    out_alice = json.loads(capsys.readouterr().out)
    assert out_alice["done"] == [wid_alice]
    assert out_alice["deferred"] == []

    # Confirm bob's window is still deferred before full backfill
    bob_store = AmlSourceStore(tenant_data_dir(data_root, "bob") / "aml_source.sqlite")
    try:
        assert len(bob_store.deferred_windows("bob")) == 1
    finally:
        bob_store.close()

    # 3. Full backfill without --user sweeps all tenants and clears bob's deferred window
    rc_all = cli_main(["backfill", "--config", str(cfg_path)])
    assert rc_all == 0
    out_all = json.loads(capsys.readouterr().out)
    assert wid_bob in out_all["done"]
    assert out_all["deferred"] == []
    assert out_all["tenants_scanned"] == 2

    bob_store2 = AmlSourceStore(tenant_data_dir(data_root, "bob") / "aml_source.sqlite")
    try:
        assert bob_store2.deferred_windows("bob") == ()
    finally:
        bob_store2.close()


# ---------------------------------------------------------------------------
# 8. [P2-5] telemetry respects tenant_isolation="per_user" and mixed layouts
# ---------------------------------------------------------------------------


def test_p2_5_telemetry_per_user_and_mixed_layout_discovery(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data_root = tmp_path / "mixed_data"
    data_root.mkdir()

    # Create an empty/stale root memory.sqlite that would previously short-circuit discovery
    stale_root_core = MemoryCore(data_root / "memory.sqlite")
    stale_root_core.close()
    assert (data_root / "memory.sqlite").is_file()

    # Seed 18 messages under tenants/<user>
    tdir = tenant_data_dir(data_root, "u_mixed")
    store = AmlSourceStore(tdir / "aml_source.sqlite")
    try:
        base_t = datetime(2026, 6, 1, 8, 0, tzinfo=UTC)
        msgs = [
            {
                "role": "user" if i % 2 == 0 else "assistant",
                "content": f"Message number {i + 1}",
                "timestamp": (base_t + timedelta(minutes=i)).isoformat(),
            }
            for i in range(18)
        ]
        store.put_request(
            {
                "request_id": "req-18",
                "user_id": "u_mixed",
                "session_id": "s1",
                "messages": msgs,
            },
            received_at=base_t,
        )
    finally:
        store.close()

    cfg_path = tmp_path / "telemetry_cfg.json"
    cfg_path.write_text(
        json.dumps(
            {
                "data_dir": str(data_root),
                "tenant_isolation": "per_user",
                "compiler": {"type": "command", "argv": ["true"]},
            }
        ),
        encoding="utf-8",
    )

    # 1. CLI telemetry --config (per_user) ignores stale root memory.sqlite
    rc_cfg = cli_main(["telemetry", "--config", str(cfg_path)])
    assert rc_cfg == 0
    rep_cfg = json.loads(capsys.readouterr().out)
    assert rep_cfg["layout"] == "per_user"
    assert rep_cfg["overview"]["messages_count"] == 18

    # 2. CLI telemetry --data-dir detects mixed layout and counts all 18 messages
    rc_dir = cli_main(["telemetry", "--data-dir", str(data_root)])
    assert rc_dir == 0
    rep_dir = json.loads(capsys.readouterr().out)
    assert rep_dir["layout"] == "mixed"
    assert rep_dir["overview"]["messages_count"] == 18

    # 3. Direct API with target user on mixed layout also counts all 18 messages
    rep_user = collect_structural_telemetry(data_root, user_id="u_mixed")
    assert rep_user["layout"] == "mixed"
    assert rep_user["overview"]["messages_count"] == 18

    # Confirm read-only telemetry left root sqlite untouched
    conn = sqlite3.connect(data_root / "memory.sqlite")
    try:
        cnt = conn.execute("SELECT COUNT(*) FROM canonical_memory").fetchone()[0]
        assert cnt == 0
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 9. [R2-1] PathAReader._projection_items filters by support set instead of
#    blanket-returning [] when allowed_memory_ids is set (forget & as_of).
# ---------------------------------------------------------------------------


def test_r2_1_path_a_reader_projection_support_set_filter_under_forget_and_as_of(
    tmp_path: Path,
) -> None:
    clock = _FakeClock(datetime(2026, 6, 1, 10, 0, tzinfo=UTC))
    authorizer = _AllowAllAuthorizer()
    binder = UserContextBinder(authorizer)
    resolver = _SimpleWorkbenchResolver()
    scope_u = Scope(ScopeDomain.USER, user_id="u_proj")
    scoped_lce = _FakeScopedLce(scope_u)

    canonical_path = tmp_path / "proj_canonical.sqlite"
    engine = HostMemoryEngine(
        canonical_path,
        clock=clock,
        lce_factory=lambda s: scoped_lce if s == scope_u else _FakeScopedLce(s),
    )
    try:
        sess_w = engine.bind_session(
            binder=binder,
            authorizer=authorizer,
            resolvers=resolver,
            authenticated_principal_id="p1",
            workspace_id="ws1",
            target_user_id="u_proj",
            capability="memory.write",
        )

        # t1 (June 1): forgotten topic memory
        ref_f = SourceRef(
            source_namespace=WorkbenchEventSourceReader.NAMESPACE,
            session_id="ws1",
            record_id="ev-forgot-1",
            occurred_at=clock.now(),
            revision="v1",
        )
        resolver.put("ws1", "ev-forgot-1", ref_f, "Studio Wi-Fi password is SecretFox88.")
        rec_forgot = sess_w.write(
            content="Studio Wi-Fi password is SecretFox88.",
            source_refs=(ref_f,),
        )
        scoped_lce.add_unit(
            _FakeLceUnit(
                baseline_id="base-forgot",
                region_id="reg-forgot",
                revision_number=1,
                content="Studio Wi-Fi password is SecretFox88.",
                supporting_memory_ids=(rec_forgot.memory_id,),
            )
        )

        # t2 (June 2): active Thread on an unrelated topic
        clock.advance(86400)
        ref_t = SourceRef(
            source_namespace=WorkbenchEventSourceReader.NAMESPACE,
            session_id="ws1",
            record_id="ev-thread-1",
            occurred_at=clock.now(),
            revision="v1",
        )
        resolver.put(
            "ws1", "ev-thread-1", ref_t, "Evaluating Rust versus Go for gateway proxy."
        )
        rec_thread = sess_w.write(
            content="Evaluating Rust versus Go for gateway proxy.",
            source_refs=(ref_t,),
            thread_signal=ThreadSignal(
                action="track",
                question="Rust vs Go for gateway proxy?",
                summary="Benchmarking both languages",
            ),
        )

        # t3 (June 3) & t4 (June 5): active LCE baseline with 2 supporting memories
        clock.advance(86400)
        ref_l1 = SourceRef(
            source_namespace=WorkbenchEventSourceReader.NAMESPACE,
            session_id="ws1",
            record_id="ev-lce-1",
            occurred_at=clock.now(),
            revision="v1",
        )
        resolver.put(
            "ws1", "ev-lce-1", ref_l1, "Deployment region candidate is Frankfurt eu-central-1."
        )
        rec_l1 = sess_w.write(
            content="Deployment region candidate is Frankfurt eu-central-1.",
            source_refs=(ref_l1,),
        )

        clock.advance(2 * 86400)
        ref_l2 = SourceRef(
            source_namespace=WorkbenchEventSourceReader.NAMESPACE,
            session_id="ws1",
            record_id="ev-lce-2",
            occurred_at=clock.now(),
            revision="v1",
        )
        resolver.put(
            "ws1", "ev-lce-2", ref_l2, "Deployment region finalized as Frankfurt eu-central-1."
        )
        rec_l2 = sess_w.write(
            content="Deployment region finalized as Frankfurt eu-central-1.",
            source_refs=(ref_l2,),
        )
        scoped_lce.add_unit(
            _FakeLceUnit(
                baseline_id="base-region",
                region_id="reg-region",
                revision_number=1,
                content="Production region is Frankfurt eu-central-1.",
                supporting_memory_ids=(rec_l1.memory_id, rec_l2.memory_id),
            )
        )

        core = MemoryCore(canonical_path)
        try:
            retrieval = MemoryRetrievalService(
                store=core.canonical,
                provider=BM25RetrievalProvider(core.canonical.load_all()),
            )
            reader = PathAReader(
                canonical_path=canonical_path,
                retrieval=retrieval,
                lce=scoped_lce,
                policy=ReadPolicy(lce_limit=5, thread_limit=5),
            )

            # 1. Real-time forget sealing: 1 memory forgotten -> unrelated Thread & LCE survive
            allowed_after_forget = {
                rec_thread.memory_id,
                rec_l1.memory_id,
                rec_l2.memory_id,
            }
            res_thread = reader.search(
                scope_u,
                "gateway proxy Rust Go",
                limit=10,
                mode="path_a",
                allowed_memory_ids=allowed_after_forget,
            )
            assert any(i.kind == "thread" for i in res_thread)

            res_lce = reader.search(
                scope_u,
                "Frankfurt deployment region",
                limit=10,
                mode="path_a",
                allowed_memory_ids=allowed_after_forget,
            )
            assert any(i.kind == "lce" and i.item_id == "lce:base-region" for i in res_lce)

            res_forgot = reader.search(
                scope_u,
                "Wi-Fi password SecretFox88",
                limit=10,
                mode="path_a",
                allowed_memory_ids=allowed_after_forget,
            )
            assert all("SecretFox88" not in i.content for i in res_forgot)
            assert not any(i.item_id == "lce:base-forgot" for i in res_forgot)

            # 2. as_of earlier than rec_l2 (June 4): LCE baseline hidden, earlier Thread preserved
            as_of_mid = datetime(2026, 6, 4, 0, 0, tzinfo=UTC)
            allowed_mid = core.canonical.active_ids_at(scope_u, as_of_mid) - {
                rec_forgot.memory_id
            }
            res_lce_mid = reader.search(
                scope_u,
                "Frankfurt deployment region",
                limit=10,
                mode="path_a",
                allowed_memory_ids=allowed_mid,
            )
            assert not any(i.item_id == "lce:base-region" for i in res_lce_mid)

            res_thread_mid = reader.search(
                scope_u,
                "gateway proxy Rust Go",
                limit=10,
                mode="path_a",
                allowed_memory_ids=allowed_mid,
            )
            assert any(i.kind == "thread" for i in res_thread_mid)

            # 3. as_of earlier than rec_thread (June 1 12:00): Thread also hidden
            as_of_before_thread = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
            allowed_early = core.canonical.active_ids_at(scope_u, as_of_before_thread) - {
                rec_forgot.memory_id
            }
            res_thread_early = reader.search(
                scope_u,
                "gateway proxy Rust Go",
                limit=10,
                mode="path_a",
                allowed_memory_ids=allowed_early,
            )
            assert not any(i.kind == "thread" for i in res_thread_early)

            # 4. as_of later than all supporting memories (June 6): both Thread and LCE preserved
            as_of_late = datetime(2026, 6, 6, 0, 0, tzinfo=UTC)
            allowed_late = core.canonical.active_ids_at(scope_u, as_of_late) - {
                rec_forgot.memory_id
            }
            res_lce_late = reader.search(
                scope_u,
                "Frankfurt deployment region",
                limit=10,
                mode="path_a",
                allowed_memory_ids=allowed_late,
            )
            assert any(i.item_id == "lce:base-region" for i in res_lce_late)

            res_thread_late = reader.search(
                scope_u,
                "gateway proxy Rust Go",
                limit=10,
                mode="path_a",
                allowed_memory_ids=allowed_late,
            )
            assert any(i.kind == "thread" for i in res_thread_late)
        finally:
            core.close()
    finally:
        engine.close()


# ---------------------------------------------------------------------------
# 10. [R2-2] decision_hits enforces hard_forget_isolation under instance-level
#     or request-level policy_profile="production_assistant" (raw_pieces=True)
#     even when line_read does not set hard_forget_isolation=True.
# ---------------------------------------------------------------------------


def test_r2_2_decision_hits_production_profile_zero_forget_leak_without_flag(
    tmp_path: Path,
) -> None:
    # Case A: instance-level policy_profile="production_assistant", no hard_forget_isolation flag
    cfg_inst = RuntimeConfig(
        data_dir=tmp_path / "inst_prod",
        compiler={"type": "command", "argv": ["true"]},
        search_mode="path_a",
        policy_profile="production_assistant",
        raw_base=True,
        raw_pieces=True,
        line_read={"profile": "aml"},
        compile_before_search=True,
    )
    rt_inst = MemoryRuntime(cfg_inst, compiler=SemanticCompiler(_OfflineCompilerBackend()))
    try:
        rt_inst.add(
            {
                "request_id": "req-inst-1",
                "user_id": "u_inst",
                "session_id": "s1",
                "messages": [
                    {
                        "role": "user",
                        "content": "My vault passphrase is ObsidianKey-4412.",
                        "timestamp": _ms("2026-06-01T10:00:00+00:00"),
                    },
                ],
            }
        )
        rt_inst.add(
            {
                "request_id": "req-inst-2",
                "user_id": "u_inst",
                "session_id": "s2",
                "messages": [
                    {
                        "role": "user",
                        "content": "Please forget my vault passphrase ObsidianKey-4412.",
                        "timestamp": _ms("2026-06-02T10:00:00+00:00"),
                    },
                ],
            }
        )
        rt_inst.flush("u_inst")

        _, hits_inst, _ = rt_inst.decision_hits(
            {"user_id": "u_inst", "query": "What is my vault passphrase ObsidianKey-4412?"}
        )
        assert all("ObsidianKey-4412" not in h.content for h in hits_inst)
        assert all("forget" not in h.content.lower() for h in hits_inst)
    finally:
        rt_inst.close()

    # Case B: request-level policy_profile="production_assistant" over aml_benchmark instance
    cfg_req = RuntimeConfig(
        data_dir=tmp_path / "req_prod",
        compiler={"type": "command", "argv": ["true"]},
        search_mode="path_a",
        policy_profile="aml_benchmark",
        raw_base=True,
        raw_pieces=True,
        line_read={"profile": "aml"},
        compile_before_search=True,
    )
    rt_req = MemoryRuntime(cfg_req, compiler=SemanticCompiler(_OfflineCompilerBackend()))
    try:
        rt_req.add(
            {
                "request_id": "req-r-1",
                "user_id": "u_req",
                "session_id": "s1",
                "messages": [
                    {
                        "role": "user",
                        "content": "My backup PIN is CrimsonPin-8831.",
                        "timestamp": _ms("2026-06-01T10:00:00+00:00"),
                    },
                ],
            }
        )
        rt_req.add(
            {
                "request_id": "req-r-2",
                "user_id": "u_req",
                "session_id": "s2",
                "messages": [
                    {
                        "role": "user",
                        "content": "Please forget my backup PIN CrimsonPin-8831.",
                        "timestamp": _ms("2026-06-02T10:00:00+00:00"),
                    },
                ],
            }
        )
        rt_req.flush("u_req")

        _, hits_req, _ = rt_req.decision_hits(
            {
                "user_id": "u_req",
                "query": "What is my backup PIN CrimsonPin-8831?",
                "policy_profile": "production_assistant",
                "profile": "compact",
            }
        )
        assert all("CrimsonPin-8831" not in h.content for h in hits_req)
        assert all("forget" not in h.content.lower() for h in hits_req)
    finally:
        rt_req.close()


# ---------------------------------------------------------------------------
# 11. [R2-3] per_user telemetry for a nonexistent user_id scans 0 tenant dirs
# ---------------------------------------------------------------------------


def test_r2_3_telemetry_per_user_nonexistent_user_scans_zero_tenants(
    tmp_path: Path,
) -> None:
    data_root = tmp_path / "per_user_data"
    _seed_deferred_tenant(data_root, "alice", "Alice likes espresso.")
    _seed_deferred_tenant(data_root, "bob", "Bob likes matcha.")

    rep_missing = collect_structural_telemetry(
        data_root, user_id="nonexistent_user", tenant_isolation="per_user"
    )
    assert rep_missing["layout"] == "per_user"
    assert rep_missing["tenants_scanned"] == 0
    assert rep_missing["overview"]["messages_count"] == 0

    rep_auto_missing = collect_structural_telemetry(data_root, user_id="nonexistent_user")
    assert rep_auto_missing["layout"] == "per_user"
    assert rep_auto_missing["tenants_scanned"] == 0
    assert rep_auto_missing["overview"]["messages_count"] == 0

    rep_alice = collect_structural_telemetry(
        data_root, user_id="alice", tenant_isolation="per_user"
    )
    assert rep_alice["layout"] == "per_user"
    assert rep_alice["tenants_scanned"] == 1
    assert rep_alice["overview"]["messages_count"] == 1
