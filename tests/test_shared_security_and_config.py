"""Live unit & regression tests for kept shared modules and Topology-A core invariants.

Covers:
1. mr_mem_aml.redaction: CJK-adjacent Bearer/API secrets, strict_pii Luhn bank cards vs
   Snowflake/Unix timestamps, and sanitize_log_text.
2. mr_mem_aml.audit: Tamper-evident SHA-256 hash chain, payload tamper & row-deletion detection.
3. mr_mem_aml.config: RuntimeConfig validation, engine_mode='truespan_v41' default + 'legacy'
   compat, tenant_data_dir traversal/case-collision defense, and loading deploy/ & examples/.
4. mr_mem_aml.embedding & mr_mem_aml._http: cloud egress redaction, _VectorCache scrubbed key
   hashing & PRAGMA secure_delete=ON, local loopback passthrough, DashScope autodetect, certifi.
5. mr_mem_aml.server: HTTP 500 responses never leak raw exception text or credentials.
6. mr_mem.memory.store.CanonicalMemoryStore: double-cycle lifecycle replay & invalidated/superseded
   bitemporal active_ids_at.
7. mr_mem.integrations.{host_seam,workbench_host,path_a_read}: scoped LCE isolation, matter-shape
   source hydration, TOCTOU race rejection, and PathAReader support-set filtering.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import ssl
import sys
import threading
import types
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from mr_mem import MemoryCore, MemoryLifecycle, SemanticMemoryCandidate
from mr_mem.contracts import Scope, ScopeDomain, SyncFields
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
from mr_mem.memory.contracts import CommittedMemory, MemoryProvenance
from mr_mem.memory.providers.bm25 import BM25RetrievalProvider
from mr_mem.memory.retrieval import MemoryRetrievalService
from mr_mem.memory.source import SourceRef
from mr_mem.memory.store import CanonicalMemoryStore
from mr_mem_aml import _http
from mr_mem_aml.audit import AuditLedger
from mr_mem_aml.config import RuntimeConfig, tenant_data_dir
from mr_mem_aml.embedding import OpenAICompatibleEmbedding, _VectorCache
from mr_mem_aml.redaction import (
    _is_probable_bank_card,
    contains_secret,
    infer_trust_zone,
    redact_pii_text,
    redact_secrets,
    sanitize_log_text,
    scrub_ingest_text,
)
from mr_mem_aml.server import build_server

REPO_ROOT = Path(__file__).resolve().parents[1]


class _FakeHTTPResponse:
    def __init__(self, payload: dict) -> None:
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, *args) -> None:
        return None


class _MutableClock:
    def __init__(self, start: datetime) -> None:
        self.current = start

    def now(self) -> datetime:
        return self.current

    def set(self, ts: datetime) -> None:
        self.current = ts

    def advance(self, seconds: int) -> datetime:
        self.current = self.current + timedelta(seconds=seconds)
        return self.current


class _AllowAllAuthorizer:
    def assert_allowed(
        self, *, principal_id: str, workspace_id: str, user_id: str, action: str
    ) -> None:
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


def _make_memory(
    memory_id: str,
    scope: Scope,
    content: str,
    *,
    source_refs: tuple[SourceRef, ...],
    at: datetime,
) -> CommittedMemory:
    return CommittedMemory(
        memory_id=memory_id,
        scope=scope,
        sync=SyncFields(
            scope=scope,
            origin_runtime_id="test",
            object_id=memory_id,
            version=1,
            idempotency_key=f"idem:{memory_id}",
        ),
        content=content,
        lifecycle=MemoryLifecycle.ACTIVE,
        committed_at=at,
        origin_runtime_id="test",
        provenance=MemoryProvenance(
            evidence_refs=(),
            source_refs=source_refs,
            extractor_version="test-v1",
        ),
    )


# ---------------------------------------------------------------------------
# 1. Redaction & Log Sanitization
# ---------------------------------------------------------------------------


def test_redaction_cjk_bearer_strict_pii_luhn_and_sanitize_log() -> None:
    jwt = ".".join(("ey" + "JhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9", "payload", "sig"))
    cjk_bearer = f"密钥Bearer {jwt}"
    assert contains_secret(cjk_bearer) is True
    assert redact_secrets(cjk_bearer) == "密钥[REDACTED_SECRET]"
    assert scrub_ingest_text(cjk_bearer, mode="credentials") == "密钥[REDACTED_SECRET]"

    snowflake_18 = "123456789012345678"
    snowflake_19 = "1829374650192837465"
    unix_ms_13 = "1733598600123"
    unix_us_16 = "1733598600123456"
    all_zeros = "0000000000000000"
    valid_card = "4532015112830366"

    assert _is_probable_bank_card(snowflake_18) is False
    assert _is_probable_bank_card(snowflake_19) is False
    assert _is_probable_bank_card(unix_us_16) is False
    assert _is_probable_bank_card(all_zeros) is False
    assert _is_probable_bank_card(valid_card) is True

    sample = (
        f"订单号 {snowflake_18} 追踪 {snowflake_19} 时间 {unix_ms_13} / {unix_us_16} "
        f"占位 {all_zeros} 卡号 {valid_card}"
    )
    redacted = redact_pii_text(sample)
    assert snowflake_18 in redacted
    assert snowflake_19 in redacted
    assert unix_ms_13 in redacted
    assert unix_us_16 in redacted
    assert all_zeros in redacted
    assert valid_card not in redacted
    assert "[BANK_CARD]" in redacted

    syn_bearer = "sk-test-synthetic-" + "9999999999999999"
    syn_qkey = "secret" + "12345678"
    raw_err = (
        f"Upstream failed: Authorization: Bearer {syn_bearer} "
        f"url=https://api.example.com/v1?api_key={syn_qkey}"
    )
    cleaned = sanitize_log_text(raw_err, limit=500)
    assert syn_bearer not in cleaned
    assert syn_qkey not in cleaned
    assert "[REDACTED_SECRET]" in cleaned


# ---------------------------------------------------------------------------
# 2. AuditLedger Hash-Chain & Tamper Detection
# ---------------------------------------------------------------------------


def test_audit_ledger_hash_chain_tamper_and_row_deletion(tmp_path: Path) -> None:
    db_path = tmp_path / "audit.sqlite"
    ledger = AuditLedger(db_path)
    try:
        for ev in ("add", "search", "auth_denied", "purge"):
            ledger.record(
                event_type=ev,
                principal_id="p1",
                target_user_id="alice",
                status_code=403 if ev == "auth_denied" else 200,
                meta={"step": ev},
            )
        assert ledger.verify_chain() == (True, 4, None)

        con = sqlite3.connect(db_path)
        try:
            con.execute(
                "UPDATE audit_events SET meta_json=? WHERE seq=2",
                ('{"tampered":true}',),
            )
            con.commit()
        finally:
            con.close()
        ok, _, reason = ledger.verify_chain()
        assert ok is False and reason is not None
    finally:
        ledger.close()

    del_path = tmp_path / "audit_del.sqlite"
    ledger2 = AuditLedger(del_path)
    try:
        for ev in ("add", "search", "auth_denied", "purge"):
            ledger2.record(
                event_type=ev,
                principal_id="p1",
                target_user_id="alice",
                status_code=200,
                meta={"step": ev},
            )
        assert ledger2.verify_chain() == (True, 4, None)
        con = sqlite3.connect(del_path)
        try:
            con.execute("DELETE FROM audit_events WHERE seq=2")
            con.commit()
        finally:
            con.close()
        ok, _, reason = ledger2.verify_chain()
        assert ok is False and reason is not None
    finally:
        ledger2.close()


# ---------------------------------------------------------------------------
# 3. RuntimeConfig Validation, tenant_data_dir, & Public JSON Config Loading
# ---------------------------------------------------------------------------


def test_config_tenant_data_dir_and_load_all_public_configs(tmp_path: Path) -> None:
    trav = tenant_data_dir(tmp_path, "../../etc/passwd")
    assert trav.parent == tmp_path / "tenants"
    assert ".." not in trav.name
    assert tenant_data_dir(tmp_path, "Alice") != tenant_data_dir(tmp_path, "alice")

    # Default engine_mode is truespan_v41; legacy JSON configs remain accepted
    default_cfg = RuntimeConfig(data_dir=tmp_path / "d1", compiler={"type": "command", "argv": []})
    assert default_cfg.engine_mode == "truespan_v41"
    legacy_cfg = RuntimeConfig(
        data_dir=tmp_path / "d2",
        compiler={"type": "command", "argv": []},
        engine_mode="legacy",
    )
    assert legacy_cfg.engine_mode == "legacy"

    with pytest.raises(ValueError, match="tenant_isolation"):
        RuntimeConfig(
            data_dir=tmp_path / "bad",
            compiler={"type": "command", "argv": ["unused"]},
            tenant_isolation="invalid",
        )
    with pytest.raises(ValueError, match="line_read profile"):
        RuntimeConfig(
            data_dir=tmp_path / "bad_lr",
            compiler={"type": "command", "argv": ["unused"]},
            raw_base=True,
            line_read={"profile": "bogus"},
        )

    # All public deploy/ and examples/ runtime configs load cleanly without Gen-1 imports
    json_files = sorted(
        list((REPO_ROOT / "examples").glob("runtime.*.json"))
        + [REPO_ROOT / "deploy" / "runtime.server.json"]
    )
    assert len(json_files) >= 5
    for cfg_path in json_files:
        loaded = RuntimeConfig.load(cfg_path)
        assert loaded.engine_mode == "truespan_v41"


# ---------------------------------------------------------------------------
# 4. Embedding Cloud Egress Redaction, _VectorCache, DashScope, & _http SSL
# ---------------------------------------------------------------------------


def test_embedding_cloud_egress_redaction_local_passthrough_and_secure_delete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    syn_ghp = "ghp_" + "A1B2C3D4E5F6G7H8I9J0K1L2"
    syn_phone = "13800138000"
    syn_id = "110101199001011234"
    sample = f"联系人示例用户 手机{syn_phone} 身份证{syn_id} 令牌{syn_ghp}"

    assert infer_trust_zone("https://api.example.com/v1") == "cloud"
    assert infer_trust_zone("http://127.0.0.1:11434/v1") == "local"
    assert infer_trust_zone("http://localhost:11434/v1") == "local"

    captured_embed_bodies: list[dict] = []

    def fake_embed_urlopen(req, timeout=None):
        body = json.loads(req.data.decode("utf-8"))
        captured_embed_bodies.append(body)
        inp = body["input"]
        n = len(inp) if isinstance(inp, list) else 1
        return _FakeHTTPResponse(
            {"data": [{"index": i, "embedding": [0.1, 0.2, 0.3, 0.4]} for i in range(n)]}
        )

    import mr_mem_aml.embedding as emb_mod

    monkeypatch.setattr(emb_mod, "_urlopen", fake_embed_urlopen)

    cache_file = tmp_path / "cloud_vec.sqlite"
    cloud_emb = OpenAICompatibleEmbedding(
        base_url="https://api.example.com/v1",
        model="emb-test",
        dimension=4,
        cache_path=cache_file,
        redact_credentials=True,
        redact_pii=True,
    )
    cloud_emb.embed(sample)
    sent_emb_text = captured_embed_bodies[-1]["input"]
    assert syn_ghp not in sent_emb_text
    assert syn_phone not in sent_emb_text
    assert syn_id not in sent_emb_text
    assert "示例用户" in sent_emb_text

    raw_key = hashlib.sha256(f"emb-test|4|{sample}".encode()).hexdigest()
    scrubbed_key = hashlib.sha256(f"emb-test|4|{sent_emb_text}".encode()).hexdigest()
    con = sqlite3.connect(cache_file)
    try:
        keys = {row[0] for row in con.execute("SELECT k FROM vec").fetchall()}
    finally:
        con.close()
    assert raw_key not in keys
    assert scrubbed_key in keys

    local_emb = OpenAICompatibleEmbedding(
        base_url="http://127.0.0.1:11434/v1",
        model="local-emb",
        dimension=4,
        redact_credentials=True,
        redact_pii=True,
    )
    local_emb.embed(sample)
    assert captured_embed_bodies[-1]["input"] == sample

    vec_cache = _VectorCache(tmp_path / "vec_sec.sqlite", "m1", 4)
    try:
        assert vec_cache._db.execute("PRAGMA secure_delete").fetchone()[0] == 1
    finally:
        vec_cache._db.close()

    # DashScope API key auto-detection
    monkeypatch.setenv("DASHSCOPE_API_KEY", "sk-dash-test-123")
    dash_emb = OpenAICompatibleEmbedding(
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        model="text-embedding-v3",
        dimension=1024,
    )
    assert dash_emb._auth_headers()["Authorization"] == "Bearer sk-dash-test-123"


def test_ssl_context_certifi_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)
    seen_cafile: list[str | None] = []

    class _EmptyCtx:
        def cert_store_stats(self):
            return {"x509_ca": 0}

    class _CertifiCtx:
        def cert_store_stats(self):
            return {"x509_ca": 140}

    def fake_create_default_context(*, cafile=None, **_kw):
        seen_cafile.append(cafile)
        return _CertifiCtx() if cafile else _EmptyCtx()

    fake_certifi = types.SimpleNamespace(where=lambda: "/fake/certifi/cacert.pem")
    monkeypatch.setattr(ssl, "create_default_context", fake_create_default_context)
    monkeypatch.setitem(sys.modules, "certifi", fake_certifi)

    ctx = _http._ssl_context()
    assert isinstance(ctx, _CertifiCtx)
    assert seen_cafile == [None, "/fake/certifi/cacert.pem"]


# ---------------------------------------------------------------------------
# 5. Server HTTP 500 Secret Redaction
# ---------------------------------------------------------------------------


def test_server_http_500_redacts_secrets(tmp_path: Path) -> None:
    syn_bearer = "sk-test-synthetic-" + "9999999999999999"
    syn_qkey = "secret" + "12345678"

    class _ExplodingService:
        def search(self, payload, *, enforced_read_tier=None):
            raise RuntimeError(
                f"provider crash Bearer {syn_bearer} https://api.example.com?api_key={syn_qkey}"
            )

        def health(self):
            return {"status": "ok"}

    cfg = RuntimeConfig(
        data_dir=tmp_path / "srv500",
        compiler={"type": "command", "argv": ["unused"]},
        host="127.0.0.1",
        port=0,
    )
    server = build_server(cfg, None, truespan_service=_ExplodingService())
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/memory/search",
            data=json.dumps({"user_id": "u1", "query": "boom"}).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(req, timeout=10)
        assert exc_info.value.code == 500
        body = json.loads(exc_info.value.read().decode("utf-8"))
        assert body == {"error": "RuntimeError: internal server error"}
        serialized = json.dumps(body)
        assert syn_bearer not in serialized
        assert syn_qkey not in serialized
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)


# ---------------------------------------------------------------------------
# 6. CanonicalMemoryStore Lifecycle Replay & Bitemporal Invariants
# ---------------------------------------------------------------------------


def test_canonical_store_double_cycle_invalidated_and_superseded_as_of(tmp_path: Path) -> None:
    store = CanonicalMemoryStore(tmp_path / "memory.sqlite")
    try:
        scope = Scope(ScopeDomain.USER, user_id="u_cycle")
        t1 = datetime(2026, 6, 1, 10, 0, tzinfo=UTC)
        t2 = t1 + timedelta(hours=1)
        t3 = t1 + timedelta(hours=2)
        t3_5 = t1 + timedelta(hours=2, minutes=30)
        t4 = t1 + timedelta(hours=3)

        ref = SourceRef("aml", "s1", "req1:0", t1, fingerprint="fp1")
        mem = _make_memory("mem_cycle_1", scope, "user likes matcha", source_refs=(ref,), at=t1)
        store._commit((mem,))

        assert store.is_active_at(store.get("mem_cycle_1"), t1) is True
        assert "mem_cycle_1" in store.active_ids_at(scope, t1)

        with store._transaction():
            store._set_lifecycle(store.get("mem_cycle_1"), MemoryLifecycle.ARCHIVED, at=t2)
        assert store.is_active_at(store.get("mem_cycle_1"), t1) is True
        assert store.is_active_at(store.get("mem_cycle_1"), t2) is False
        assert "mem_cycle_1" not in store.active_ids_at(scope, t2)

        with store._transaction():
            store._set_lifecycle(store.get("mem_cycle_1"), MemoryLifecycle.ACTIVE, at=t3)
        assert store._transition_map().get("mem_cycle_1") is None
        assert store.is_active_at(store.get("mem_cycle_1"), t3_5) is True

        with store._transaction():
            store._set_lifecycle(store.get("mem_cycle_1"), MemoryLifecycle.ARCHIVED, at=t4)
        assert store._transition_map()["mem_cycle_1"] == t4
        assert store.is_active_at(store.get("mem_cycle_1"), t3_5) is True
        assert store.is_active_at(store.get("mem_cycle_1"), t4) is False
    finally:
        store.close()

    # Invalidation & supersession bitemporal snapshots
    t1 = datetime(2026, 6, 1, 8, 0, tzinfo=UTC)
    t2 = datetime(2026, 6, 10, 8, 0, tzinfo=UTC)
    t3 = datetime(2026, 6, 20, 8, 0, tzinfo=UTC)
    scope2 = Scope(ScopeDomain.USER, user_id="u_canon")
    core = MemoryCore(tmp_path / "canonical.sqlite")

    class _SimpleSource:
        def __init__(self) -> None:
            self.refs: dict[str, SourceRef] = {}

        def current_ref(self, _scope: Scope, ref: SourceRef) -> SourceRef | None:
            return self.refs.get(ref.source_key)

    src = _SimpleSource()
    ref1 = SourceRef("aml", "s1", "r1:0", t1, fingerprint="fp1")
    ref2 = SourceRef("aml", "s2", "r2:0", t2, fingerprint="fp2")
    src.refs[ref1.source_key] = ref1
    src.refs[ref2.source_key] = ref2

    clock = _MutableClock(t1)
    admission = core.semantic_admission(sources=src, clock=clock, origin_runtime_id="test")
    try:
        m1 = admission.admit(
            SemanticMemoryCandidate(
                semantic_id="s:1",
                scope=scope2,
                content="Original address is Berlin.",
                source_refs=(ref1,),
                compiler_version="v1",
            )
        )
        m_inv = admission.admit(
            SemanticMemoryCandidate(
                semantic_id="s:inv",
                scope=scope2,
                content="Temporary note to be invalidated at T3.",
                source_refs=(ref1,),
                compiler_version="v1",
            )
        )
        clock.set(t2)
        m2 = admission.admit(
            SemanticMemoryCandidate(
                semantic_id="s:2",
                scope=scope2,
                content="Updated address is Munich.",
                source_refs=(ref2,),
                compiler_version="v1",
                supersedes_memory_id=m1.memory_id,
            )
        )
        core.canonical.invalidate_source(scope2, ref1, deleted=True, at=t3)

        assert core.canonical.active_ids_at(scope2, t1) == {m1.memory_id, m_inv.memory_id}
        assert core.canonical.active_ids_at(scope2, t2) == {m2.memory_id, m_inv.memory_id}
        assert core.canonical.active_ids_at(scope2, t3) == {m2.memory_id}
    finally:
        core.close()


# ---------------------------------------------------------------------------
# 7. Topology-A Host Seam, Workbench TOCTOU, & PathAReader Support-Set Filter
# ---------------------------------------------------------------------------


def test_host_seam_scoped_lce_toctou_and_path_a_support_set_filter(tmp_path: Path) -> None:
    clock = _MutableClock(datetime(2026, 6, 1, 10, 0, tzinfo=UTC))
    authorizer = _AllowAllAuthorizer()
    binder = UserContextBinder(authorizer)
    resolver = _SimpleWorkbenchResolver()

    created_lces: dict[Scope, _FakeScopedLce] = {}

    def _lce_factory(scope: Scope) -> _FakeScopedLce:
        inst = _FakeScopedLce(scope)
        created_lces[scope] = inst
        return inst

    def _const_embed(_text: str) -> tuple[float, ...]:
        return (1.0, 0.0, 0.0)

    engine = HostMemoryEngine(
        tmp_path / "canonical_seam.sqlite",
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
        resolver.put("ws1", "ev-alice-1", ref_a, "RAW_PASSAGE: Alice plans Mars base.")
        receipt_a = sess_a_w.write(
            content="Alice plans to launch Mars base.",
            source_refs=(ref_a,),
            thread_signal=ThreadSignal(
                action="track",
                question="Mars base launch?",
                summary="Evaluating launch window",
            ),
        )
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
        assert any(i.kind == "source" and "RAW_PASSAGE" in i.content for i in items_a)

        items_b = sess_b_r.search("Mars base launch", limit=10, mode="path_a")
        assert all("Mars base" not in i.content for i in items_b)

        # Defense-in-depth PathAReader support-set filter blocks leaked LCE & filtered memory IDs
        retrieval = MemoryRetrievalService(
            store=engine.core.canonical,
            provider=BM25RetrievalProvider(engine.core.canonical.load_all()),
        )
        leaking_reader = PathAReader(
            canonical_path=engine.canonical_path,
            retrieval=retrieval,
            lce=lce_a,
            policy=ReadPolicy(include_source_text=False, projection_shape="matter"),
            embed=_const_embed,
        )
        defended = leaking_reader.search(sess_b_r.scope, "Mars base launch", limit=10)
        assert all(i.kind != "lce" for i in defended)

        filtered = leaking_reader.search(
            sess_a_r.scope,
            "Mars base launch",
            limit=10,
            mode="path_a",
            allowed_memory_ids=set(),
        )
        assert not any(i.item_id == "lce:base-alice-1" for i in filtered)
    finally:
        engine.close()

    assert len(created_lces) == 2
    assert all(inst.closed for inst in created_lces.values())

    # TOCTOU race check in WorkbenchEventSourceReader & RoutingHostSourceReader
    ctx = binder.bind(
        authenticated_principal_id="p1",
        workspace_id="ws1",
        target_user_id="u1",
        capability="memory.read",
    )
    t0 = datetime(2026, 6, 1, 10, 0, tzinfo=UTC)
    ref_v1 = SourceRef(WorkbenchEventSourceReader.NAMESPACE, "ws1", "ev-race", t0, revision="v1")
    ref_v2 = SourceRef(WorkbenchEventSourceReader.NAMESPACE, "ws1", "ev-race", t0, revision="v2")

    class _LegacyRaceResolver:
        def __init__(self) -> None:
            self.current = ref_v1

        def current_event_ref(
            self, *, context: BoundUserContext, event_id: str
        ) -> SourceRef | None:
            return self.current

        def render_event(self, *, context: BoundUserContext, event_id: str) -> str | None:
            self.current = ref_v2
            return "v2 MUTATED text"

    assert (
        WorkbenchEventSourceReader(ctx, _LegacyRaceResolver(), authorizer).render_source(
            ctx.scope, ref_v1
        )
        is None
    )
    assert (
        RoutingHostSourceReader(
            ctx,
            authorizer,
            {
                WorkbenchEventSourceReader.NAMESPACE: wrap_workbench_resolver(
                    _LegacyRaceResolver()
                )
            },
            enforce_workspace_session=True,
        ).render_source(ctx.scope, ref_v1)
        is None
    )
