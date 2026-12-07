"""Phase 1 production security hardening regression tests (feat/phase1-security-hardening-1207).

Covers:
1. Ingest redaction (CJK-adjacent credentials, ADR-0011 name preservation, ptr['own'] zero-shift
   alignment) and fail-closed `reject_on_secret=True` (HTTP 400, zero SQLite writes).
2. Cloud egress redaction (`trust_zone="cloud"` for external hosts; compiler, embedding HTTP body,
   and `_VectorCache` SQLite key all scrubbed) vs local loopback passthrough (`trust_zone="local"`).
3. Scoped Principal Token IDOR prevention, capability enforcement, Admin Token separation, and
   startup fail-closed validation.
4. `PRAGMA secure_delete = ON` across all writable SQLite stores (`memory.sqlite`,
   `aml_source.sqlite`, LCE stores, `_VectorCache`) and zero secret leakage in `sanitize_log_text`,
   `requests.error`, and unhandled HTTP 500 responses.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

import pytest

from mr_mem_aml.compiler import OpenAICompatibleBackend, SemanticCompiler
from mr_mem_aml.config import RuntimeConfig
from mr_mem_aml.embedding import OpenAICompatibleEmbedding, _VectorCache
from mr_mem_aml.line_read import cut_chars
from mr_mem_aml.redaction import infer_trust_zone, sanitize_log_text
from mr_mem_aml.runtime import MemoryRuntime
from mr_mem_aml.server import RuntimeHost, build_server
from mr_mem_aml.source_store import user_scope
from tests.test_nb_compiler import FakeBackend


def _http_post(
    port: int, path: str, body: dict, headers: dict[str, str] | None = None
) -> tuple[int, dict]:
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=data,
        method="POST",
        headers={"Content-Type": "application/json", **(headers or {})},
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


# ---------------------------------------------------------------------------
# 1. Ingest redaction, ptr['own'] zero-shift alignment, & reject_on_secret
# ---------------------------------------------------------------------------


def test_ingest_redaction_cjk_adjacent_preserves_name_and_aligns_pointers(tmp_path: Path) -> None:
    syn_key = "sk-test-synthetic-" + "1234567890abcdef"
    raw_input = f"请帮我保存密钥{syn_key}并继续开发示例用户模块"
    step1_out = (
        "ANALYSIS\n人与助手对话。\nM1：新：继续开发示例用户模块\nJSON:\n"
        + json.dumps(
            [
                {
                    "turns": "M1",
                    "text": "人要求继续开发示例用户模块",
                    "matter": "继续开发示例用户模块",
                    "when": "before",
                    "status": "confirmed",
                    "standing": False,
                }
            ],
            ensure_ascii=False,
        )
        + "\nSTOP: M1"
    )
    cfg = RuntimeConfig(
        data_dir=tmp_path / "rt",
        compiler={"type": "command", "argv": ["unused"]},
        compile_window={"soft": 1, "hard": 1, "measure": "messages"},
        scene="chat",
        raw_base=True,
        raw_pieces=True,
        privacy={"ingest_mode": "credentials", "reject_on_secret": False},
    )
    rt = MemoryRuntime(cfg, compiler=SemanticCompiler(FakeBackend([step1_out]), scene="chat"))
    try:
        ts_ms = int(datetime(2026, 6, 1, 10, 0, tzinfo=UTC).timestamp() * 1000)
        rt.add(
            {
                "request_id": "req-red-1",
                "user_id": "u_red",
                "session_id": "s1",
                "messages": [{"role": "user", "content": raw_input, "timestamp": ts_ms}],
            }
        )
        rt.flush("u_red")

        # Raw SQLite messages.content must NOT contain the synthetic key, MUST keep name "示例用户"
        con = sqlite3.connect(tmp_path / "rt" / "aml_source.sqlite")
        try:
            stored_texts = [r[0] for r in con.execute("SELECT content FROM messages").fetchall()]
        finally:
            con.close()
        assert len(stored_texts) == 1
        stored = stored_texts[0]
        assert syn_key not in stored
        assert "[REDACTED_SECRET]" in stored
        assert "示例用户" in stored

        # Compiled SB character-span pointer ptr['own'] must align with scrubbed text (zero shift)
        mems = rt.core.canonical.load_all()
        assert len(mems) == 1
        ptr = rt._pointers[mems[0].memory_id]
        assert ptr["own"]
        for rec_id, spans in ptr["own"].items():
            msg = rt.source.message_by_record(rec_id)
            assert msg is not None
            sliced = cut_chars(msg.content, spans) if spans is not None else msg.content
            assert sliced == stored
            assert syn_key not in sliced
            assert "示例用户" in sliced
    finally:
        rt.close()


def test_ingest_reject_on_secret_returns_400_with_zero_sqlite_writes(tmp_path: Path) -> None:
    syn_key = "sk-test-synthetic-" + "fedcba0987654321"
    cfg = RuntimeConfig(
        data_dir=tmp_path / "rt_reject",
        compiler={"type": "command", "argv": ["unused"]},
        host="127.0.0.1",
        port=0,
        privacy={"ingest_mode": "off", "reject_on_secret": True},
    )
    step1_alice = (
        "ANALYSIS\nPerson and assistant.\nM1: new: oolong tea preference\nJSON:\n"
        + json.dumps(
            [
                {
                    "turns": "M1",
                    "text": "The person likes oolong tea",
                    "matter": "Likes oolong tea",
                    "when": "before",
                    "status": "confirmed",
                    "standing": False,
                }
            ]
        )
        + "\nSTOP: M1"
    )
    host = RuntimeHost(
        lambda: MemoryRuntime(cfg, compiler=SemanticCompiler(FakeBackend([step1_alice])))
    )
    server = build_server(cfg, host)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        status, body = _http_post(
            port,
            "/add",
            {
                "request_id": "req-rej-1",
                "user_id": "u_rej",
                "session_id": "s1",
                "messages": [{"role": "user", "content": f"my key is {syn_key}"}],
            },
        )
        assert status == 400
        assert "sensitive credential" in body["error"]
        assert syn_key not in body["error"]
    finally:
        server.shutdown()
        server.server_close()
        host.close()
        thread.join(5)

    con = sqlite3.connect(tmp_path / "rt_reject" / "aml_source.sqlite")
    try:
        req_count = con.execute("SELECT COUNT(*) FROM requests").fetchone()[0]
        msg_count = con.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
    finally:
        con.close()
    assert req_count == 0
    assert msg_count == 0


# ---------------------------------------------------------------------------
# 2. Cloud egress redaction vs local loopback passthrough
# ---------------------------------------------------------------------------


class _FakeHTTPResponse:
    def __init__(self, payload: dict) -> None:
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, *args) -> None:
        return None


def test_cloud_egress_redacts_compiler_embedding_and_cache_while_local_passthroughs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    syn_ghp = "ghp_" + "A1B2C3D4E5F6G7H8I9J0K1L2"
    syn_phone = "13800138000"
    syn_id = "110101199001011234"
    sample = f"联系人示例用户 手机{syn_phone} 身份证{syn_id} 令牌{syn_ghp}"

    assert infer_trust_zone("https://api.example.com/v1") == "cloud"
    assert infer_trust_zone("http://127.0.0.1:11434/v1") == "local"
    assert infer_trust_zone("http://localhost:11434/v1") == "local"

    captured_compiler_bodies: list[dict] = []
    captured_embed_bodies: list[dict] = []

    def fake_compiler_urlopen(req, timeout=None):
        captured_compiler_bodies.append(json.loads(req.data.decode("utf-8")))
        return _FakeHTTPResponse({"choices": [{"message": {"content": "ok"}}]})

    def fake_embed_urlopen(req, timeout=None):
        body = json.loads(req.data.decode("utf-8"))
        captured_embed_bodies.append(body)
        inp = body["input"]
        n = len(inp) if isinstance(inp, list) else 1
        return _FakeHTTPResponse(
            {"data": [{"index": i, "embedding": [0.1, 0.2, 0.3, 0.4]} for i in range(n)]}
        )

    import mr_mem_aml.compiler as comp_mod
    import mr_mem_aml.embedding as emb_mod

    monkeypatch.setattr(comp_mod, "_urlopen", fake_compiler_urlopen)
    monkeypatch.setattr(emb_mod, "_urlopen", fake_embed_urlopen)

    # Cloud endpoint: credentials & PII scrubbed from both HTTP payload AND _VectorCache key
    cloud_comp = OpenAICompatibleBackend(
        base_url="https://api.example.com/v1",
        model="gpt-test",
        redact_credentials=True,
        redact_pii=True,
    )
    cloud_comp.complete(sample)
    sent_prompt = captured_compiler_bodies[-1]["messages"][0]["content"]
    assert syn_ghp not in sent_prompt
    assert syn_phone not in sent_prompt
    assert syn_id not in sent_prompt
    assert "示例用户" in sent_prompt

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

    # Verify _VectorCache stored the hash of the SCRUBBED text, NOT the raw text
    raw_key = hashlib.sha256(f"emb-test|4|{sample}".encode()).hexdigest()
    scrubbed_key = hashlib.sha256(f"emb-test|4|{sent_emb_text}".encode()).hexdigest()
    con = sqlite3.connect(cache_file)
    try:
        keys = {row[0] for row in con.execute("SELECT k FROM vec").fetchall()}
    finally:
        con.close()
    assert raw_key not in keys
    assert scrubbed_key in keys

    # Local loopback endpoint: trust_zone="local" -> private text passes through unmodified
    local_comp = OpenAICompatibleBackend(
        base_url="http://127.0.0.1:11434/v1",
        model="local-test",
        redact_credentials=True,
        redact_pii=True,
    )
    local_comp.complete(sample)
    local_prompt = captured_compiler_bodies[-1]["messages"][0]["content"]
    assert local_prompt == sample

    local_emb = OpenAICompatibleEmbedding(
        base_url="http://127.0.0.1:11434/v1",
        model="local-emb",
        dimension=4,
        redact_credentials=True,
        redact_pii=True,
    )
    local_emb.embed(sample)
    assert captured_embed_bodies[-1]["input"] == sample


# ---------------------------------------------------------------------------
# 3. Scoped Principal Token IDOR guard & Admin Token separation
# ---------------------------------------------------------------------------


def test_scoped_principal_token_idor_and_admin_token_separation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tok_global = "global-tok-synth-" + "111111"
    tok_admin = "admin-tok-synth-" + "222222"
    tok_alice_rw = "alice-rw-synth-" + "333333"
    tok_alice_ro = "alice-ro-synth-" + "444444"

    monkeypatch.setenv("TEST_AUTH_TOK", tok_global)
    monkeypatch.setenv("TEST_ADMIN_TOK", tok_admin)
    monkeypatch.setenv(
        "TEST_SCOPED_TOKS",
        json.dumps(
            {
                tok_alice_rw: {
                    "principal_id": "svc-alice-rw",
                    "user_ids": ["alice"],
                    "capabilities": ["memory.read", "memory.write"],
                },
                tok_alice_ro: {
                    "principal_id": "svc-alice-ro",
                    "user_ids": ["alice"],
                    "capabilities": ["memory.read"],
                },
            }
        ),
    )

    cfg = RuntimeConfig(
        data_dir=tmp_path / "rt_auth",
        compiler={"type": "command", "argv": ["unused"]},
        compile_window={"soft": 10, "hard": 10, "measure": "messages"},
        host="127.0.0.1",
        port=0,
        raw_base=True,
        auth_token_env="TEST_AUTH_TOK",
        admin_token_env="TEST_ADMIN_TOK",
        scoped_tokens_env="TEST_SCOPED_TOKS",
    )
    step1_alice = (
        "ANALYSIS\nPerson and assistant.\nM1: new: oolong tea preference\nJSON:\n"
        + json.dumps(
            [
                {
                    "turns": "M1",
                    "text": "The person likes oolong tea",
                    "matter": "Likes oolong tea",
                    "when": "before",
                    "status": "confirmed",
                    "standing": False,
                }
            ]
        )
        + "\nSTOP: M1"
    )
    host = RuntimeHost(
        lambda: MemoryRuntime(cfg, compiler=SemanticCompiler(FakeBackend([step1_alice])))
    )
    server = build_server(cfg, host)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        # Unauthenticated -> 401
        st, _ = _http_post(port, "/search", {"user_id": "alice", "query": "tea"})
        assert st == 401

        # Alice RW token -> own /add and /search succeed (200)
        st, body = _http_post(
            port,
            "/add",
            {
                "request_id": "r-a1",
                "user_id": "alice",
                "session_id": "s1",
                "messages": [{"role": "user", "content": "Alice likes oolong tea"}],
            },
            {"Authorization": f"Bearer {tok_alice_rw}"},
        )
        assert st == 200 and body["success"] is True

        st, _ = _http_post(
            port,
            "/search",
            {"user_id": "alice", "query": "oolong tea", "top_k": 5},
            {"Authorization": f"Bearer {tok_alice_rw}"},
        )
        assert st == 200

        # IDOR attempt: Alice RW token targeting bob -> 403
        st, body = _http_post(
            port,
            "/add",
            {
                "request_id": "r-b1",
                "user_id": "bob",
                "session_id": "s1",
                "messages": [{"role": "user", "content": "forged"}],
            },
            {"Authorization": f"Bearer {tok_alice_rw}"},
        )
        assert st == 403 and "scope or capability denied" in body["error"]

        st, body = _http_post(
            port,
            "/search",
            {"user_id": "bob", "query": "oolong", "top_k": 5},
            {"Authorization": f"Bearer {tok_alice_rw}"},
        )
        assert st == 403 and "scope or capability denied" in body["error"]

        # Read-only scoped token -> /search 200, /add 403
        st, _ = _http_post(
            port,
            "/search",
            {"user_id": "alice", "query": "oolong", "top_k": 5},
            {"Authorization": f"Bearer {tok_alice_ro}"},
        )
        assert st == 200

        st, body = _http_post(
            port,
            "/add",
            {
                "request_id": "r-a2",
                "user_id": "alice",
                "session_id": "s1",
                "messages": [{"role": "user", "content": "should fail"}],
            },
            {"Authorization": f"Bearer {tok_alice_ro}"},
        )
        assert st == 403 and "scope or capability denied" in body["error"]

        # Admin separation: global token & scoped token denied on /admin/flush (403); admin -> 200
        st, body = _http_post(
            port, "/admin/flush", {}, {"Authorization": f"Bearer {tok_global}"}
        )
        assert st == 403 and "admin capability required" in body["error"]

        st, body = _http_post(
            port, "/admin/flush", {}, {"Authorization": f"Bearer {tok_alice_rw}"}
        )
        assert st == 403 and "admin capability required" in body["error"]

        st, body = _http_post(
            port, "/admin/flush", {}, {"Authorization": f"Bearer {tok_admin}"}
        )
        assert st == 200 and body["status"] == "ok"
    finally:
        server.shutdown()
        server.server_close()
        host.close()
        thread.join(5)

    # Startup fail-closed checks
    monkeypatch.delenv("MISSING_ADMIN_ENV", raising=False)
    monkeypatch.delenv("MISSING_SCOPED_ENV", raising=False)
    host2 = RuntimeHost(
        lambda: MemoryRuntime(
            RuntimeConfig(data_dir=tmp_path / "rt_fc", compiler={"type": "command", "argv": ["x"]}),
            compiler=SemanticCompiler(FakeBackend([])),
        )
    )
    try:
        with pytest.raises(ValueError, match="admin_token_env"):
            build_server(
                RuntimeConfig(
                    data_dir=tmp_path / "rt_fc",
                    compiler={"type": "command", "argv": ["x"]},
                    admin_token_env="MISSING_ADMIN_ENV",
                ),
                host2,
            )
        with pytest.raises(ValueError, match="scoped_tokens_env"):
            build_server(
                RuntimeConfig(
                    data_dir=tmp_path / "rt_fc",
                    compiler={"type": "command", "argv": ["x"]},
                    scoped_tokens_env="MISSING_SCOPED_ENV",
                ),
                host2,
            )
        with pytest.raises(ValueError, match="non-loopback"):
            build_server(
                RuntimeConfig(
                    data_dir=tmp_path / "rt_fc",
                    compiler={"type": "command", "argv": ["x"]},
                    host="0.0.0.0",
                ),
                host2,
            )
    finally:
        host2.close()


# ---------------------------------------------------------------------------
# 4. PRAGMA secure_delete=ON & zero secret leakage in logs / DB / HTTP 500
# ---------------------------------------------------------------------------


def test_sqlite_secure_delete_and_zero_secret_leak_in_logs_db_and_500(tmp_path: Path) -> None:
    cfg = RuntimeConfig(
        data_dir=tmp_path / "rt_sec",
        compiler={"type": "command", "argv": ["unused"]},
        host="127.0.0.1",
        port=0,
    )
    rt = MemoryRuntime(cfg, compiler=SemanticCompiler(FakeBackend([])))
    vec_cache = _VectorCache(tmp_path / "vec_sec.sqlite", "m1", 4)
    try:
        tree = rt.tree_for(user_scope("u_sec"))
        conns = [
            rt.core.canonical._conn,
            rt.core.products._conn,
            rt.source._conn,
            tree.tense.conn,
            tree.lines.conn,
            tree.rejections._conn,
            vec_cache._db,
        ]
        for conn in conns:
            val = conn.execute("PRAGMA secure_delete").fetchone()[0]
            assert val == 1

        # Secret sanitization in sanitize_log_text & requests.error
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

        rt.source.put_request(
            {
                "request_id": "req-err-1",
                "user_id": "u_sec",
                "session_id": "s1",
                "messages": [{"role": "user", "content": "hello"}],
            },
            received_at=datetime.now(UTC),
        )
        rt.source.set_error("req-err-1", raw_err)
        stored_err = rt.source._conn.execute(
            "SELECT error FROM requests WHERE request_id=?", ("req-err-1",)
        ).fetchone()[0]
        assert syn_bearer not in stored_err
        assert syn_qkey not in stored_err
        assert "[REDACTED_SECRET]" in stored_err
    finally:
        vec_cache._db.close()
        rt.close()

    # Unhandled HTTP 500 must NEVER leak raw exception / secrets to HTTP clients
    syn_bearer = "sk-test-synthetic-" + "9999999999999999"
    syn_qkey = "secret" + "12345678"

    class _ExplodingHost:
        def search(self, payload, mode):
            raise RuntimeError(
                f"provider crash Bearer {syn_bearer} https://api.example.com?api_key={syn_qkey}"
            )

        def health(self):
            return {"status": "ok"}

    server = build_server(cfg, _ExplodingHost())  # type: ignore[arg-type]
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        status, body = _http_post(port, "/search", {"user_id": "u1", "query": "boom"})
        assert status == 500
        assert body == {"error": "RuntimeError: internal server error"}
        serialized = json.dumps(body)
        assert syn_bearer not in serialized
        assert syn_qkey not in serialized
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)
