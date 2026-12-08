"""Phase 2 security hardening & audit polish tests (feat/phase2-security-and-polish-1207).

Covers:
1. Double-cycle lifecycle replay: T1(ACTIVE) -> T2(ARCHIVED) -> T3(ACTIVE) -> T4(ARCHIVED).
2. Redaction boundary polish: CJK-adjacent Bearer tokens and strict_pii Luhn bank card check.
3. Per-user physical directory isolation (tenant_isolation="per_user") and path safety.
4. Fine-grained 6-layer physical cascade purge & multi-source SB Support-Delta trimming.
5. Whole-user purge & HTTP /admin/purge capability/scope authorization enforcement.
6. Tamper-evident hash-chain audit ledger (add -> search -> auth_denied -> purge)
   and tamper detection.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import urllib.error
import urllib.request
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from mr_mem.contracts import Scope, ScopeDomain, SyncFields
from mr_mem.lce.path_a import Attachment, BlockLines
from mr_mem.lce.path_a import scope_root as lce_scope_root
from mr_mem.memory.contracts import CommittedMemory, MemoryLifecycle, MemoryProvenance
from mr_mem.memory.embedding import EmbeddingIdentity
from mr_mem.memory.providers.qdrant import open_qdrant_index
from mr_mem.memory.source import SourceRef
from mr_mem.memory.store import CanonicalMemoryStore
from mr_mem_aml.audit import AuditLedger
from mr_mem_aml.compiler import SemanticCompiler
from mr_mem_aml.config import RuntimeConfig, tenant_data_dir
from mr_mem_aml.redaction import (
    _is_probable_bank_card,
    contains_secret,
    redact_pii_text,
    redact_secrets,
    scrub_ingest_text,
)
from mr_mem_aml.runtime import MemoryRuntime
from mr_mem_aml.server import RuntimeHost, build_server
from mr_mem_aml.source_store import NAMESPACE, user_scope
from tests.test_nb_compiler import FakeBackend


class _DeterministicEmbedding:
    """Pure-local deterministic embedding provider for offline Qdrant tests."""

    def __init__(self, dim: int = 8) -> None:
        self.identity = EmbeddingIdentity(
            provider="local-test", model_id="det-hash", dimension=dim, revision="v1"
        )
        self._dim = dim

    def embed(self, text: str) -> tuple[float, ...]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        vals = [((digest[i] / 255.0) * 2.0 - 1.0) for i in range(self._dim)]
        if all(v == 0.0 for v in vals):
            vals[0] = 1.0
        return tuple(vals)

    def embed_many(self, texts: list[str]) -> list[tuple[float, ...]]:
        return [self.embed(t) for t in texts]


def _http_req(
    port: int,
    method: str,
    path: str,
    body: dict | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict]:
    data = (
        json.dumps(body, ensure_ascii=False).encode("utf-8")
        if body is not None
        else None
    )
    req_headers = dict(headers or {})
    if data is not None:
        req_headers.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=data,
        method=method,
        headers=req_headers,
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def _make_memory(
    memory_id: str,
    scope: Scope,
    content: str,
    *,
    source_refs: tuple[SourceRef, ...],
    at: datetime,
    attributes: tuple[tuple[str, str], ...] = (),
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
        attributes=attributes,
    )


def _start_server(
    host: RuntimeHost,
    cfg: RuntimeConfig,
) -> tuple[object, threading.Thread, int]:
    server = build_server(cfg, host)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, port


# ---------------------------------------------------------------------------
# 1. Double-cycle lifecycle replay
# ---------------------------------------------------------------------------


def test_double_cycle_lifecycle_replay_as_of(tmp_path: Path) -> None:
    store = CanonicalMemoryStore(tmp_path / "memory.sqlite")
    try:
        scope = Scope(ScopeDomain.USER, user_id="u_cycle")
        t1 = datetime(2026, 6, 1, 10, 0, tzinfo=UTC)
        t2 = t1 + timedelta(hours=1)
        t3 = t1 + timedelta(hours=2)
        t3_5 = t1 + timedelta(hours=2, minutes=30)
        t4 = t1 + timedelta(hours=3)

        ref = SourceRef(NAMESPACE, "s1", "req1:0", t1, fingerprint="fp1")
        mem = _make_memory("mem_cycle_1", scope, "user likes matcha", source_refs=(ref,), at=t1)
        store._commit((mem,))

        # T1(ACTIVE)
        assert store.is_active_at(store.get("mem_cycle_1"), t1) is True
        assert "mem_cycle_1" in store.active_ids_at(scope, t1)

        # T1 -> T2(ARCHIVED)
        with store._transaction():
            store._set_lifecycle(store.get("mem_cycle_1"), MemoryLifecycle.ARCHIVED, at=t2)
        assert store.is_active_at(store.get("mem_cycle_1"), t1) is True
        assert store.is_active_at(store.get("mem_cycle_1"), t2) is False
        assert "mem_cycle_1" not in store.active_ids_at(scope, t2)

        # T2 -> T3(ACTIVE): transition row must be cleared
        with store._transaction():
            store._set_lifecycle(store.get("mem_cycle_1"), MemoryLifecycle.ACTIVE, at=t3)
        assert store._transition_map().get("mem_cycle_1") is None
        assert store.is_active_at(store.get("mem_cycle_1"), t3_5) is True

        # T3 -> T4(ARCHIVED): latest terminal transition (T4) must overwrite, not old T2
        with store._transaction():
            store._set_lifecycle(store.get("mem_cycle_1"), MemoryLifecycle.ARCHIVED, at=t4)
        assert store._transition_map()["mem_cycle_1"] == t4
        assert store.is_active_at(store.get("mem_cycle_1"), t1) is True
        assert store.is_active_at(store.get("mem_cycle_1"), t3_5) is True
        assert "mem_cycle_1" in store.active_ids_at(scope, t3_5)
        assert store.is_active_at(store.get("mem_cycle_1"), t4) is False
        assert "mem_cycle_1" not in store.active_ids_at(scope, t4)
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 2. Redaction boundary polish (CJK-adjacent Bearer & Luhn bank cards)
# ---------------------------------------------------------------------------


def test_redaction_cjk_bearer_and_strict_pii_luhn() -> None:
    jwt = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9"
    cjk_bearer = f"密钥Bearer {jwt}"
    assert contains_secret(cjk_bearer) is True
    assert redact_secrets(cjk_bearer) == "密钥[REDACTED_SECRET]"
    assert scrub_ingest_text(cjk_bearer, mode="credentials") == "密钥[REDACTED_SECRET]"

    # Non-Luhn 18/19-digit Snowflake IDs and Unix millisecond/microsecond timestamps stay intact.
    snowflake_18 = "123456789012345678"  # Luhn sum != 0
    snowflake_19 = "1829374650192837465"  # Luhn sum != 0
    unix_ms_13 = "1733598600123"
    unix_us_16 = "1733598600123456"
    all_zeros = "0000000000000000"
    valid_card = "4532015112830366"  # Standard Luhn-valid Visa test PAN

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


# ---------------------------------------------------------------------------
# 3. Single-tenant physical directory isolation (tenant_isolation="per_user")
# ---------------------------------------------------------------------------


def test_per_user_tenant_physical_isolation(tmp_path: Path) -> None:
    # Config validation
    with pytest.raises(ValueError, match="tenant_isolation"):
        RuntimeConfig(
            data_dir=tmp_path / "bad",
            compiler={"type": "command", "argv": ["unused"]},
            tenant_isolation="invalid",
        )

    # Path traversal & case-collision safety
    trav = tenant_data_dir(tmp_path, "../../etc/passwd")
    assert trav.parent == tmp_path / "tenants"
    assert ".." not in trav.name
    assert tenant_data_dir(tmp_path, "Alice") != tenant_data_dir(tmp_path, "alice")

    cfg = RuntimeConfig(
        data_dir=tmp_path / "root",
        compiler={"type": "command", "argv": ["unused"]},
        compile_window={"soft": 1000, "hard": 2000, "measure": "messages"},
        raw_base=True,
        tenant_isolation="per_user",
    )
    host = RuntimeHost(
        lambda tcfg: MemoryRuntime(
            tcfg, compiler=SemanticCompiler(FakeBackend([]), scene="chat")
        ),
        config=cfg,
    )
    try:
        alice_secret = "ALICE_UNIQUE_MARKER_9911"  # gitleaks:allow
        bob_secret = "BOB_UNIQUE_MARKER_8822"  # gitleaks:allow
        ts_ms = int(datetime(2026, 6, 2, 10, 0, tzinfo=UTC).timestamp() * 1000)

        host.add(
            {
                "request_id": "req-a1",
                "user_id": "alice",
                "session_id": "s-a",
                "messages": [
                    {"role": "user", "content": f"hello {alice_secret}", "timestamp": ts_ms}
                ],
            }
        )
        host.add(
            {
                "request_id": "req-b1",
                "user_id": "bob",
                "session_id": "s-b",
                "messages": [
                    {"role": "user", "content": f"hello {bob_secret}", "timestamp": ts_ms}
                ],
            }
        )

        alice_dir = tenant_data_dir(cfg.data_dir, "alice")
        bob_dir = tenant_data_dir(cfg.data_dir, "bob")
        assert alice_dir.is_dir()
        assert bob_dir.is_dir()
        assert alice_dir != bob_dir

        health = host.health()
        assert health["tenant_isolation"] == "per_user"
        assert health["tenants"] == 2
        assert health["audit"]["chain_ok"] is True
    finally:
        host.close()

    # Check raw binary SQLite files on disk for zero cross-tenant byte leakage
    for fname in ("memory.sqlite", "aml_source.sqlite"):
        alice_bytes = (alice_dir / fname).read_bytes()
        bob_bytes = (bob_dir / fname).read_bytes()
        assert bob_secret.encode("utf-8") not in alice_bytes
        assert alice_secret.encode("utf-8") not in bob_bytes

    # Restart host and verify health discovers existing tenant dirs from disk
    host2 = RuntimeHost(
        lambda tcfg: MemoryRuntime(
            tcfg, compiler=SemanticCompiler(FakeBackend([]), scene="chat")
        ),
        config=cfg,
    )
    try:
        h2 = host2.health()
        assert h2["tenants"] == 2
        assert h2["tenant_isolation"] == "per_user"
    finally:
        host2.close()


# ---------------------------------------------------------------------------
# 4. Fine-grained 6-layer Purge & multi-source SB Support-Delta
# ---------------------------------------------------------------------------


def test_fine_grained_purge_and_multisource_support_delta(tmp_path: Path) -> None:
    cfg = RuntimeConfig(
        data_dir=tmp_path / "purge_rt",
        compiler={"type": "command", "argv": ["unused"]},
        compile_window={"soft": 1000, "hard": 2000, "measure": "messages"},
        raw_base=True,
        raw_pieces=True,
    )
    rt = MemoryRuntime(cfg, compiler=SemanticCompiler(FakeBackend([]), scene="chat"))
    emb = _DeterministicEmbedding(dim=8)
    rt.embedding = emb
    rt.index = open_qdrant_index(
        index_root=cfg.data_dir / "index",
        canonical_path=rt.canonical_path,
        namespace="aml",
        embedding=emb,
        create=True,
    )
    rt.core.canonical.projection_queue().register_projection_target(rt.index.target)
    try:
        t1 = datetime(2026, 6, 3, 10, 0, tzinfo=UTC)
        t2 = t1 + timedelta(minutes=5)
        sensitive_token = "ULTRA_SENSITIVE_PHRASE_X9Z7"  # gitleaks:allow
        surviving_token = "SURVIVING_PROJECT_ALPHA_42"

        rt.add(
            {
                "request_id": "req-p1",
                "user_id": "alice",
                "session_id": "s1",
                "messages": [
                    {
                        "role": "user",
                        "content": f"Secret note: {sensitive_token}",
                        "timestamp": int(t1.timestamp() * 1000),
                    }
                ],
            }
        )
        rt.add(
            {
                "request_id": "req-p2",
                "user_id": "alice",
                "session_id": "s1",
                "messages": [
                    {
                        "role": "user",
                        "content": f"Project update: {surviving_token}",
                        "timestamp": int(t2.timestamp() * 1000),
                    }
                ],
            }
        )
        # Also add a bob record to ensure cross-user record_id cannot be deleted by alice's purge
        rt.add(
            {
                "request_id": "req-bob1",
                "user_id": "bob",
                "session_id": "sb1",
                "messages": [
                    {
                        "role": "user",
                        "content": "Bob private data stays untouched",
                        "timestamp": int(t2.timestamp() * 1000),
                    }
                ],
            }
        )

        rec_1 = "req-p1:0"
        rec_2 = "req-p2:0"
        bob_rec = "req-bob1:0"
        msg_1 = rt.source.message_by_record(rec_1)
        msg_2 = rt.source.message_by_record(rec_2)
        assert msg_1 is not None and msg_2 is not None

        scope = user_scope("alice")
        m_single = _make_memory(
            "mem_single",
            scope,
            f"Single-source fact about {sensitive_token}",
            source_refs=(msg_1.ref,),
            at=t1,
            attributes=(
                ("matter", f"Single-source fact about {sensitive_token}"),
                ("logic", "isolated single premise"),
                ("pointers", json.dumps({"own": {rec_1: [[0, 10]]}, "chars": True})),
            ),
        )
        m_multi = _make_memory(
            "mem_multi",
            scope,
            f"Dual-source fact about {surviving_token}",
            source_refs=(msg_1.ref, msg_2.ref),
            at=t2,
            attributes=(
                ("matter", f"Dual-source fact about {surviving_token}"),
                ("logic", "shared dual premise"),
                (
                    "pointers",
                    json.dumps(
                        {"own": {rec_1: [[0, 5]], rec_2: [[0, 12]]}, "chars": True}
                    ),
                ),
            ),
        )
        rt.core.canonical._commit((m_single, m_multi))
        rt._link_blocks(m_single)
        rt._link_blocks(m_multi)

        # Populate Layer 1 products (attention & thread)
        rt.core.products.set_attention("mem_single", importance=9)
        rt.core.products.set_attention("mem_multi", importance=8)

        # Populate Layer 2 LCE tree (lines, tense, rejections)
        tree = rt.tree_for(scope)
        tree.apply(
            [
                BlockLines("mem_single", (Attachment(None, None, True, "single line"),)),
                BlockLines("mem_multi", (Attachment(None, None, True, "multi line"),)),
            ],
            {},
            t2,
        )
        tree.rejections.reject(
            region_id="reg-single",
            content="denied inference from rec_1",
            source_refs=("mem_single",),
            authority_ref="mem_single",
            rejected_at=t2,
        )

        # Populate Layer 3 windows & thread_members in aml_source.sqlite
        rt.source.put_window("w1", "alice", 1, 1, {"blocks": [sensitive_token]})
        rt.source.put_threads(
            "alice", "w1", 1, {"mem_single": "th_single", "mem_multi": "th_multi"},
            {"th_single": sensitive_token, "th_multi": surviving_token},
        )

        # Populate Layer 4 Qdrant (both memory and memory_logic collections)
        queue = rt.core.canonical.projection_queue()
        writer = rt.index.writer()
        for intent in queue.pending(10, target=rt.index.target):
            mem = rt.core.canonical.get(intent.memory_id)
            assert mem is not None
            writer.upsert(mem, intent=intent)

        assert "mem_single" in rt.index.vectors_for_scope(scope)
        assert "mem_single" in rt.index.logic_vectors_for_scope(scope)

        # Execute fine-grained purge on rec_1 (also attempt cross-user bob_rec!)
        res = rt.purge("alice", record_ids=[rec_1, bob_rec])
        assert res == {
            "status": "ok",
            "user_id": "alice",
            "purged_records": 1,
            "purged_memories": 1,
            "trimmed_memories": 1,
        }

        # Bob's data must be completely untouched
        assert rt.source.message_by_record(bob_rec) is not None

        # Layer 1 (memory.sqlite): M_single gone, M_multi trimmed to rec_2 only
        assert rt.core.canonical.get("mem_single") is None
        kept = rt.core.canonical.get("mem_multi")
        assert kept is not None
        assert [r.record_id for r in kept.provenance.source_refs] == [rec_2]
        assert rec_1 not in (rt._pointers.get("mem_multi") or {}).get("own", {})
        assert rec_2 in (rt._pointers.get("mem_multi") or {}).get("own", {})

        # Layer 2 (lce_tree): M_single gone from tense, lines, rejections; M_multi intact
        assert tree.tense.said_happened("mem_single") is None
        assert tree.lines.lines_for_block("mem_single") == ()
        assert tree.rejections.list() == ()
        assert tree.tense.said_happened("mem_multi") is True
        assert len(tree.lines.lines_for_block("mem_multi")) == 1

        # Layer 3 (aml_source.sqlite): rec_1 & its window/thread gone; binary file zeroed
        assert rt.source.message_by_record(rec_1) is None
        assert rt.source.message_by_record(rec_2) is not None
        src_bytes = (cfg.data_dir / "aml_source.sqlite").read_bytes()
        assert sensitive_token.encode("utf-8") not in src_bytes
        wal_path = cfg.data_dir / "aml_source.sqlite-wal"
        if wal_path.exists():
            assert sensitive_token.encode("utf-8") not in wal_path.read_bytes()

        # Layer 4 (Qdrant): M_single deleted from both memory and memory_logic; M_multi kept
        assert "mem_single" not in rt.index.vectors_for_scope(scope)
        assert "mem_single" not in rt.index.logic_vectors_for_scope(scope)
        assert "mem_multi" in rt.index.vectors_for_scope(scope)
        assert "mem_multi" in rt.index.logic_vectors_for_scope(scope)

        # Layer 5 (in-memory & search): M_single gone, M_multi searchable
        assert "mem_single" not in rt._pointers
        assert rec_1 not in rt._blocks_by_record
        hits_dead = rt.search({"user_id": "alice", "query": sensitive_token, "top_k": 5})
        assert all(sensitive_token not in item["content"] for item in hits_dead["data"])
        hits_alive = rt.search({"user_id": "alice", "query": surviving_token, "top_k": 5})
        assert any(surviving_token in item["content"] for item in hits_alive["data"])
    finally:
        rt.close()


# ---------------------------------------------------------------------------
# 5. Whole-user Purge & HTTP /admin/purge authorization
# ---------------------------------------------------------------------------


def test_whole_user_purge_and_auth_enforcement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TEST_P2_GLOBAL_TOK", "global-tok-xyz")
    monkeypatch.setenv("TEST_P2_ADMIN_TOK", "admin-tok-xyz")
    monkeypatch.setenv(
        "TEST_P2_SCOPED_TOKS",
        json.dumps(
            {
                "alice-rw-tok": {
                    "principal_id": "p_alice_rw",
                    "user_ids": ["alice"],
                    "capabilities": ["memory.read", "memory.write"],
                },
                "alice-purge-tok": {
                    "principal_id": "p_alice_purge",
                    "user_ids": ["alice"],
                    "capabilities": ["memory.read", "memory.write", "memory.purge"],
                },
            }
        ),
    )

    cfg = RuntimeConfig(
        data_dir=tmp_path / "srv",
        compiler={"type": "command", "argv": ["unused"]},
        compile_window={"soft": 1000, "hard": 2000, "measure": "messages"},
        raw_base=True,
        host="127.0.0.1",
        port=0,
        auth_token_env="TEST_P2_GLOBAL_TOK",
        admin_token_env="TEST_P2_ADMIN_TOK",
        scoped_tokens_env="TEST_P2_SCOPED_TOKS",
    )
    host = RuntimeHost(
        lambda: MemoryRuntime(cfg, compiler=SemanticCompiler(FakeBackend([]), scene="chat"))
    )
    server, _thread, port = _start_server(host, cfg)
    try:
        ts_ms = int(datetime(2026, 6, 4, 10, 0, tzinfo=UTC).timestamp() * 1000)
        st, _ = _http_req(
            port,
            "POST",
            "/add",
            {
                "request_id": "req-u1",
                "user_id": "alice",
                "session_id": "s1",
                "messages": [
                    {"role": "user", "content": "Alice secret project Helios", "timestamp": ts_ms}
                ],
            },
            headers={"Authorization": "Bearer alice-rw-tok"},
        )
        assert st == 200

        # Ensure LCE scope dir exists for alice
        host.call(host.runtime.tree_for, user_scope("alice"))
        sroot = lce_scope_root(cfg.data_dir / "lce_tree", user_scope("alice"))
        assert sroot.is_dir()

        # 1) Scoped token without memory.purge -> 403
        st, _ = _http_req(
            port,
            "POST",
            "/admin/purge",
            {"user_id": "alice"},
            headers={"Authorization": "Bearer alice-rw-tok"},
        )
        assert st == 403

        # 2) Scoped token with memory.purge for alice trying to purge bob -> 403
        st, _ = _http_req(
            port,
            "POST",
            "/admin/purge",
            {"user_id": "bob"},
            headers={"Authorization": "Bearer alice-purge-tok"},
        )
        assert st == 403

        # 3) Global token (when admin_token is set) -> 403
        st, _ = _http_req(
            port,
            "POST",
            "/admin/purge",
            {"user_id": "alice"},
            headers={"Authorization": "Bearer global-tok-xyz"},
        )
        assert st == 403

        # 4) Authorized scoped purge token for alice -> 200
        st, body = _http_req(
            port,
            "POST",
            "/admin/purge",
            {"user_id": "alice"},
            headers={"Authorization": "Bearer alice-purge-tok"},
        )
        assert st == 200
        assert body["status"] == "ok"
        assert body["purged_records"] == 1

        # Search returns empty, LCE scope dir removed, zero disk residue
        st, found = _http_req(
            port,
            "POST",
            "/search",
            {"user_id": "alice", "query": "Helios", "top_k": 5},
            headers={"Authorization": "Bearer alice-rw-tok"},
        )
        assert st == 200
        assert found["data"] == []
        assert not sroot.exists()
        assert b"Helios" not in (cfg.data_dir / "aml_source.sqlite").read_bytes()

        # Verify audit recorded the 3 auth_denied events + add + purge + search
        ok, count, err = host.audit.verify_chain()
        assert (ok, count, err) == (True, 6, None)
    finally:
        server.shutdown()
        server.server_close()
        host.close()


# ---------------------------------------------------------------------------
# 6. Tamper-evident hash-chain audit ledger self-check
# ---------------------------------------------------------------------------


def test_audit_hash_chain_and_tamper_detection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TEST_P2_AUDIT_ADMIN", "audit-admin-secret")
    monkeypatch.setenv(
        "TEST_P2_AUDIT_SCOPED",
        json.dumps(
            {
                "alice-tok": {
                    "principal_id": "p_alice",
                    "user_ids": ["alice"],
                    "capabilities": ["memory.read", "memory.write"],
                }
            }
        ),
    )

    cfg = RuntimeConfig(
        data_dir=tmp_path / "audit_srv",
        compiler={"type": "command", "argv": ["unused"]},
        compile_window={"soft": 1000, "hard": 2000, "measure": "messages"},
        raw_base=True,
        host="127.0.0.1",
        port=0,
        admin_token_env="TEST_P2_AUDIT_ADMIN",
        scoped_tokens_env="TEST_P2_AUDIT_SCOPED",
    )
    host = RuntimeHost(
        lambda: MemoryRuntime(cfg, compiler=SemanticCompiler(FakeBackend([]), scene="chat"))
    )
    server, _thread, port = _start_server(host, cfg)
    audit_db = cfg.data_dir / "audit.sqlite"
    try:
        ts_ms = int(datetime(2026, 6, 5, 10, 0, tzinfo=UTC).timestamp() * 1000)
        secret_msg = "CONFIDENTIAL_MSG_PLAINTEXT_777"
        secret_query = "CONFIDENTIAL_QUERY_PLAINTEXT_888"

        # 1: add
        st, _ = _http_req(
            port,
            "POST",
            "/add",
            {
                "request_id": "req-aud-1",
                "user_id": "alice",
                "session_id": "s1",
                "messages": [{"role": "user", "content": secret_msg, "timestamp": ts_ms}],
            },
            headers={"Authorization": "Bearer alice-tok"},
        )
        assert st == 200

        # 2: search
        st, _ = _http_req(
            port,
            "POST",
            "/search",
            {"user_id": "alice", "query": secret_query, "top_k": 5},
            headers={"Authorization": "Bearer alice-tok"},
        )
        assert st == 200

        # 3: auth_denied
        st, _ = _http_req(
            port,
            "POST",
            "/admin/purge",
            {"user_id": "alice"},
            headers={"Authorization": "Bearer alice-tok"},
        )
        assert st == 403

        # 4: purge
        st, _ = _http_req(
            port,
            "POST",
            "/admin/purge",
            {"user_id": "alice"},
            headers={"Authorization": "Bearer audit-admin-secret"},
        )
        assert st == 200

        # Chain intact with exactly 4 events
        assert host.audit.verify_chain() == (True, 4, None)

        # /health exposes audit status
        st, health = _http_req(port, "GET", "/health")
        assert st == 200
        assert health["audit"] == {"entries": 4, "chain_ok": True}

        # Zero plaintext / token leakage in audit.sqlite
        con = sqlite3.connect(audit_db)
        try:
            all_rows = con.execute("SELECT * FROM audit_events ORDER BY seq").fetchall()
            blob = json.dumps(all_rows, ensure_ascii=False)
            assert secret_msg not in blob
            assert secret_query not in blob
            assert "alice-tok" not in blob
            assert "audit-admin-secret" not in blob

            # Tamper test A: modify meta_json on seq=2
            con.execute(
                "UPDATE audit_events SET meta_json=? WHERE seq=2",
                ('{"tampered":true}',),
            )
            con.commit()
        finally:
            con.close()

        ok, _, reason = host.audit.verify_chain()
        assert ok is False
        assert reason is not None
        st, health_bad = _http_req(port, "GET", "/health")
        assert st == 200
        assert health_bad["audit"]["chain_ok"] is False
    finally:
        server.shutdown()
        server.server_close()
        host.close()

    # Tamper test B: middle-row deletion detected on a fresh AuditLedger
    ledger = AuditLedger(tmp_path / "audit_del.sqlite")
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
        con = sqlite3.connect(tmp_path / "audit_del.sqlite")
        try:
            con.execute("DELETE FROM audit_events WHERE seq=2")
            con.commit()
        finally:
            con.close()
        ok, _, reason = ledger.verify_chain()
        assert ok is False
        assert reason is not None
    finally:
        ledger.close()
