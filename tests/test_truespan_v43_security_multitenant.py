"""Track 5 Adversarial Security & Multi-Tenant Isolation Tests for TrueSpan v4.3.

Covers all 8 mandatory hardening verifications:
1. CJK-adjacent ingest redaction, Luhn bank card vs Snowflake/timestamp preservation,
   zero-shift Span/SB binding, and fail-closed `reject_on_secret=True` (HTTP 400, zero writes).
2. Loopback reverse-proxy egress redaction (`http://127.0.0.1:8700/v1`) with 100% byte-identical
   `STATIC_SYSTEM_PREFIX_END` static KV prefix vs explicit `trust_zone="local_model"` passthrough.
3. `per_user` physical SQLite sharding, path traversal & case-collision defense, missing `user_id`
   400 guard, shared single encoder, and isolated `corpus_mean_f32` / `token_df` baselines.
4. Lease-safe thread-safe LRU tenant pool (`max_loaded_tenants=3` under 6-tenant concurrency +
   barrier-held lease), zero `closed database` errors, `< 100 ms` lossless zero-reencode reload.
5. Scoped Token 3D authorization (cross-user IDOR 403, same-user cross-scope 403, omitted-scope 403,
   Admin token separation 403 on global token, fail-closed startup on non-loopback & missing envs).
6. Fine-grained physical cascade purge (`span_ids`, `msg_ids`, `session_id`, `scope`, whole-tenant),
   multi-source contaminated SB retraction + clean SB Support-Delta trimming, surviving unbound span
   `raw_fallback` retrieval, raw `.sqlite`/`-wal` binary zeroing, and all 5 SQL invariants == 0.
7. Public-domain `abstract_only` zero-raw-span projection (server-enforced despite malicious
   `disallow_raw_spans=False`), secondary PII/secret redaction on SB text, conflict preservation,
   and intact `full` tier retrieval.
8. Tamper-evident SHA-256 hash-chain audit ledger (add/search/auth_denied/sleep/purge),
   zero plaintext/token leakage, `/health` reporting, and tamper + row-deletion detection.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mr_mem_aml.config import RuntimeConfig
from mr_mem_aml.server import build_truespan_v41_server
from mr_mem_aml.truespan.contract import STATIC_SYSTEM_PREFIX_END
from mr_mem_aml.truespan.runtime_modes import local_ngram_encode
from mr_mem_aml.truespan.security import (
    AuditLedger,
    PrivacyPolicy,
    _is_probable_bank_card,
    contains_secret,
    redact_pii_text,
    redact_secrets,
    scrub_compiler_prompt,
)
from mr_mem_aml.truespan.service import TrueSpanV41Service, _make_online_compiler
from mr_mem_aml.truespan.tenant_pool import (
    TenantTrueSpanPool,
    tenant_dir,
    tenant_sqlite_path,
)


def _http_req(
    port: int,
    method: str,
    path: str,
    body: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
    req_headers = {"Accept": "application/json", **(headers or {})}
    if data is not None:
        req_headers.setdefault("Content-Type", "application/json; charset=utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=data,
        method=method,
        headers=req_headers,
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def _start_v43_server(
    cfg: RuntimeConfig,
    *,
    service: object | None = None,
) -> tuple[object, object, threading.Thread, int]:
    server, svc = build_truespan_v41_server(cfg, service=service)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, svc, thread, port


def _syn_sk(*parts: str) -> str:
    """Assemble a synthetic API-key test fixture at runtime to avoid static secret literals."""
    return "-".join(("sk", *parts))


def _syn_ghp(body: str) -> str:
    """Assemble a synthetic PAT test fixture at runtime."""
    return "".join(("gh", "p_", body))


def _syn_jwt(header_suffix: str, payload_suffix: str, signature: str) -> str:
    """Assemble a synthetic JWT test fixture at runtime."""
    return ".".join(("ey" + "J" + header_suffix, "ey" + "J" + payload_suffix, signature))


def _stop_v43_server(server: Any, svc: Any, thread: threading.Thread) -> None:
    server.shutdown()
    server.server_close()
    svc.close()
    thread.join(5)


# ---------------------------------------------------------------------------
# 1. CJK-adjacent ingest redaction, Luhn bank card vs Snowflake/timestamps,
#    zero-shift Span/SB binding, & fail-closed reject_on_secret zero-write
# ---------------------------------------------------------------------------


def test_1_ingest_cjk_redaction_luhn_zero_shift_and_reject_on_secret(tmp_path: Path) -> None:
    jwt = _syn_jwt(
        "hbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9",
        "zdWIiOiIxMjM0NTYifQ",
        "sig1234567890",
    )
    sk_key = _syn_sk("test", "synthetic", "1234567890abcdef")
    valid_card = "4532015112830366"  # Luhn-valid Visa test PAN
    snowflake_18 = "123456789012345678"
    snowflake_19 = "1829374650192837465"
    unix_ms_13 = "1733598600123"
    unix_us_16 = "1733598600123456"
    all_zeros = "0000000000000000"
    phone = "13800138000"
    id_card = "110101199001011234"
    email = "jiasen.dev@example.com"

    # Unit checks for CJK adjacency & Luhn guard
    assert contains_secret(f"密钥Bearer {jwt}") is True
    assert redact_secrets(f"密钥Bearer {jwt}") == "密钥[REDACTED_SECRET]"
    assert contains_secret(f"令牌{sk_key}") is True
    assert redact_secrets(f"令牌{sk_key}") == "令牌[REDACTED_SECRET]"
    assert _is_probable_bank_card(valid_card) is True
    assert _is_probable_bank_card(snowflake_18) is False
    assert _is_probable_bank_card(snowflake_19) is False
    assert _is_probable_bank_card(unix_us_16) is False
    assert _is_probable_bank_card(all_zeros) is False

    pii_text = (
        f"联系人示例用户 邮箱{email} 手机{phone} 身份证{id_card} 卡号{valid_card} "
        f"雪花{snowflake_18}/{snowflake_19} 时间{unix_ms_13}/{unix_us_16} 占位{all_zeros}"
    )
    red_pii = redact_pii_text(pii_text)
    assert "示例用户" in red_pii
    assert email not in red_pii and "[EMAIL]" in red_pii
    assert phone not in red_pii and "[PHONE]" in red_pii
    assert id_card not in red_pii and "[ID_CARD]" in red_pii
    assert valid_card not in red_pii and "[BANK_CARD]" in red_pii
    assert snowflake_18 in red_pii
    assert snowflake_19 in red_pii
    assert unix_ms_13 in red_pii
    assert unix_us_16 in red_pii
    assert all_zeros in red_pii

    # Full TrueSpan ingest under strict_pii: zero-shift Span/SB binding + raw_compiler_response
    db_path = tmp_path / "strict_ingest.sqlite"
    svc = TrueSpanV41Service(
        sqlite_path=db_path,
        compile_profile="work",
        privacy=PrivacyPolicy(ingest_mode="strict_pii", reject_on_secret=False),
        add_fallback_mode="deterministic",
    )
    try:
        raw_msg = (
            f"示例用户提交配置：密钥Bearer {jwt}，令牌{sk_key}，手机{phone}，"
            f"卡号{valid_card}，订单雪花{snowflake_18}，时间戳{unix_ms_13}。"
        )
        add_payload = {
            "user_id": "alice",
            "session_id": "s_red",
            "messages": [
                {"role": "user", "content": raw_msg, "timestamp": "2026-09-01T10:00:00Z"}
            ],
        }
        r1 = svc.add(add_payload)
        assert r1["status"] == "committed"
        assert r1["span_count"] >= 1
        assert len(r1["touched_ids"]) == 1

        # Also verify raw_compiler_response redacts any secret leaked by compiler output
        r2 = svc.add(
            {
                "user_id": "alice",
                "session_id": "s_red2",
                "messages": [
                    {
                        "role": "user",
                        "content": "示例用户复核部署网关配置。",
                        "timestamp": "2026-09-01T10:05:00Z",
                    }
                ],
                "raw_compiler_output": (
                    "ANALYSIS:\n"
                    f"M2.1 -> B1 | leaked {sk_key}\n\n"
                    "JSON:\n"
                    '[{"id": "B1", "text": "示例用户复核并确认部署网关配置记录已经完成归档", '
                    '"standing": false, "facets": ["配置安全"], "after": [], '
                    '"updates": [], "forgets": [], "contradicts": []}]'
                ),
            }
        )
        assert r2["status"] == "committed"

        # Exact replay hits idempotency on the scrubbed window_sha256
        r1_dup = svc.add(add_payload)
        assert r1_dup["idempotent_hit"] is True
        assert r1_dup["window_sha256"] == r1["window_sha256"]

        # Verify PRAGMA secure_delete=ON, zero secret/PII in spans & window_commits, 1:1 binding
        con = svc.repo._connect()
        try:
            assert con.execute("PRAGMA secure_delete;").fetchone()[0] == 1
            spans_rows = con.execute("SELECT span_id, full_text FROM spans;").fetchall()
            bindings = con.execute("SELECT global_id, span_id FROM sb_span_bindings;").fetchall()
            wc_rows = con.execute("SELECT raw_compiler_response FROM window_commits;").fetchall()
        finally:
            con.close()

        assert len(spans_rows) == r1["span_count"] + r2["span_count"]
        assert {b["span_id"] for b in bindings} == {s["span_id"] for s in spans_rows}
        joined_spans = "\n".join(s["full_text"] for s in spans_rows)
        assert jwt not in joined_spans
        assert sk_key not in joined_spans
        assert phone not in joined_spans
        assert valid_card not in joined_spans
        assert "[REDACTED_SECRET]" in joined_spans
        assert "[PHONE]" in joined_spans
        assert "[BANK_CARD]" in joined_spans
        assert "示例用户" in joined_spans
        assert snowflake_18 in joined_spans
        assert unix_ms_13 in joined_spans

        for wr in wc_rows:
            assert sk_key not in str(wr["raw_compiler_response"])
    finally:
        svc.close()

    # Fail-closed reject_on_secret=True over HTTP -> 400 and ZERO SQLite rows written
    reject_db = tmp_path / "reject_only.sqlite"
    cfg = RuntimeConfig(
        data_dir=tmp_path / "reject_srv",
        compiler={"type": "command", "argv": ["true"]},
        host="127.0.0.1",
        port=0,
        engine_mode="truespan_v41",
        sqlite_path=str(reject_db),
        privacy={"ingest_mode": "off", "reject_on_secret": True},
    )
    server, srv_svc, th, port = _start_v43_server(cfg)
    try:
        st, body = _http_req(
            port,
            "POST",
            "/v1/memory/add",
            {
                "user_id": "alice",
                "session_id": "s_rej",
                "messages": [
                    {"role": "user", "content": f"请记住我的密钥Bearer {jwt}和令牌{sk_key}"}
                ],
            },
        )
        assert st == 400
        assert "sensitive credential" in body["error"]
        assert jwt not in body["error"]
        assert sk_key not in body["error"]
    finally:
        _stop_v43_server(server, srv_svc, th)

    con = sqlite3.connect(reject_db)
    try:
        assert con.execute("SELECT COUNT(*) FROM spans;").fetchone()[0] == 0
        assert con.execute("SELECT COUNT(*) FROM window_commits;").fetchone()[0] == 0
    finally:
        con.close()


# ---------------------------------------------------------------------------
# 2. Loopback reverse-proxy egress scrub & 100% byte-identical static KV prefix
# ---------------------------------------------------------------------------


def test_2_loopback_proxy_egress_scrub_and_static_prefix_invariance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    syn_ghp = _syn_ghp("A1B2C3D4E5F6G7H8I9J0K1L2")
    syn_id = "110101199001011234"
    static_example_ghp = _syn_ghp("STATICEXAMPLE012345678901")
    static_head = (
        "SYSTEM PROMPT RULES (FROZEN FOR KV PREFIX CACHE)\n"
        f"Never leak example pattern {static_example_ghp} or 110101199001011234.\n"
    )
    expected_prefix = static_head + STATIC_SYSTEM_PREFIX_END
    expected_prefix_sha = hashlib.sha256(expected_prefix.encode("utf-8")).hexdigest()

    dyn_tail = (
        f"\n## WINDOW_SPANS\n"
        f"M1.1: 联系人示例用户 身份证{syn_id} 仓库令牌{syn_ghp} 正在修复 proxy_egress.py。\n"
    )
    full_prompt = expected_prefix + dyn_tail

    # Direct scrub_compiler_prompt checks across trust zones
    scrubbed_proxy = scrub_compiler_prompt(
        full_prompt,
        base_url="http://127.0.0.1:8700/v1",
        scrub_egress=True,
        trust_zone=None,
    )
    p_head, p_tail = scrubbed_proxy.split(STATIC_SYSTEM_PREFIX_END, 1)
    p_prefix_sha = hashlib.sha256((p_head + STATIC_SYSTEM_PREFIX_END).encode("utf-8")).hexdigest()
    assert p_prefix_sha == expected_prefix_sha
    assert syn_ghp not in p_tail
    assert syn_id not in p_tail
    assert "[REDACTED_SECRET]" in p_tail
    assert "[ID_CARD]" in p_tail
    assert "示例用户" in p_tail
    assert "proxy_egress.py" in p_tail

    # Explicit trust_zone="local_model" passes through 100% unmodified
    raw_local = scrub_compiler_prompt(
        full_prompt,
        base_url="http://127.0.0.1:8700/v1",
        scrub_egress=True,
        trust_zone="local_model",
    )
    assert raw_local == full_prompt

    # External cloud host still scrubs even if scrub_egress=False unless trust_zone="local_model"
    scrubbed_cloud = scrub_compiler_prompt(
        full_prompt,
        base_url="https://api.example.com/v1",
        scrub_egress=False,
        trust_zone=None,
    )
    _, c_tail = scrubbed_cloud.split(STATIC_SYSTEM_PREFIX_END, 1)
    assert syn_ghp not in c_tail and syn_id not in c_tail

    # End-to-end mocked httpx compiler call against loopback proxy http://127.0.0.1:8700/v1
    captured_requests: list[dict[str, Any]] = []

    class _FakeResp:
        status_code = 200
        text = "ok"

        def json(self) -> dict[str, Any]:
            return {"choices": [{"message": {"content": "ANALYSIS:\nOK\n\nJSON:\n[]"}}]}

    class _FakeHttpxClient:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

        def __enter__(self) -> _FakeHttpxClient:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def post(self, url: str, *, headers: dict[str, str], json: dict[str, Any]) -> _FakeResp:
            captured_requests.append({"url": url, "headers": headers, "json": json})
            return _FakeResp()

    import httpx

    monkeypatch.setattr(httpx, "Client", _FakeHttpxClient)

    # Case A: loopback reverse proxy with default MR_MEM_TRUESPAN_SCRUB_EGRESS=1 -> MUST scrub
    comp_proxy, _ = _make_online_compiler(
        {
            "MR_MEM_TRUESPAN_COMPILER_MODEL": "gpt-4o-mini",
            "MR_MEM_TRUESPAN_COMPILER_URL": "http://127.0.0.1:8700/v1",
            "MR_MEM_TRUESPAN_COMPILER_API_KEY": "gw-key-test",
            "MR_MEM_TRUESPAN_SCRUB_EGRESS": "1",
        }
    )
    assert comp_proxy is not None
    comp_proxy(full_prompt)
    sent_msgs = captured_requests[-1]["json"]["messages"]
    assert sent_msgs[0]["role"] == "system"
    sent_prefix_sha = hashlib.sha256(sent_msgs[0]["content"].encode("utf-8")).hexdigest()
    assert sent_prefix_sha == expected_prefix_sha
    assert syn_ghp not in sent_msgs[1]["content"]
    assert syn_id not in sent_msgs[1]["content"]
    assert "[REDACTED_SECRET]" in sent_msgs[1]["content"]
    assert "[ID_CARD]" in sent_msgs[1]["content"]
    assert "示例用户" in sent_msgs[1]["content"]

    # Case B: explicit MR_MEM_COMPILER_TRUST_ZONE=local_model -> raw passthrough
    comp_local, _ = _make_online_compiler(
        {
            "MR_MEM_TRUESPAN_COMPILER_MODEL": "qwen-local",
            "MR_MEM_TRUESPAN_COMPILER_URL": "http://127.0.0.1:8700/v1",
            "MR_MEM_TRUESPAN_COMPILER_API_KEY": "local-key",
            "MR_MEM_TRUESPAN_SCRUB_EGRESS": "1",
            "MR_MEM_COMPILER_TRUST_ZONE": "local_model",
        }
    )
    assert comp_local is not None
    comp_local(full_prompt)
    local_msgs = captured_requests[-1]["json"]["messages"]
    local_prefix_sha = hashlib.sha256(local_msgs[0]["content"].encode("utf-8")).hexdigest()
    assert local_prefix_sha == expected_prefix_sha
    assert syn_ghp in local_msgs[1]["content"]
    assert syn_id in local_msgs[1]["content"]


# ---------------------------------------------------------------------------
# 3. per_user physical sharding, path traversal defense & isolated whitening
# ---------------------------------------------------------------------------


def test_3_per_user_physical_sharding_traversal_and_whitening_isolation(tmp_path: Path) -> None:
    root = tmp_path / "mt_root"
    trav_dir = tenant_dir(root, "../../etc/passwd")
    assert trav_dir.resolve().parent == (root / "tenants").resolve()
    assert ".." not in trav_dir.name
    assert tenant_dir(root, "Alice") != tenant_dir(root, "alice")

    # Shared single read-only encoder instance verified via object identity / call tracking
    shared_enc_calls = 0

    def shared_encoder(texts: list[str]) -> np.ndarray:
        nonlocal shared_enc_calls
        shared_enc_calls += 1
        return local_ngram_encode(texts, dim=128)

    pool = TenantTrueSpanPool(
        data_dir=root,
        tenant_isolation="per_user",
        max_loaded_tenants=8,
        encode_fn=shared_encoder,
        encoder_id="shared-test-enc-128",
        vector_dim=128,
        compile_profile="work",
    )
    try:
        # Missing user_id even when scope is passed -> fail-closed 400 (InvalidRequest)
        with pytest.raises(ValueError, match="user_id"):
            pool.add({"scope": "work:proj1", "content": "should not fall into default"})
        with pytest.raises(ValueError, match="user_id"):
            pool.search({"scope": "work:proj1", "query": "test"})

        alice_marker = "ALICE_QUANT_ORBIT_MARKER_9911"
        bob_marker = "BOB_GARDEN_BOTANY_MARKER_8822"
        trav_marker = "TRAVERSAL_CONTAINED_MARKER_7733"

        pool.add(
            {
                "user_id": "alice",
                "session_id": "sa1",
                "content": f"量子回测引擎部署检查 {alice_marker} 并校准高频撮合延迟。",
            }
        )
        pool.add(
            {
                "user_id": "bob",
                "session_id": "sb1",
                "content": f"周末阳台植物浇水与营养土配比记录 {bob_marker}。",
            }
        )
        pool.add(
            {
                "user_id": "../../etc/passwd",
                "session_id": "st1",
                "content": f"路径穿越隔离校验记录 {trav_marker}。",
            }
        )

        # Verify completely separate whitening corpus_mean_vec & token_df per tenant
        with pool.lease("alice") as svc_a, pool.lease("bob") as svc_b:
            ro_a = svc_a.runtime.readout()
            ro_b = svc_b.runtime.readout()
            assert not np.allclose(ro_a.corpus_mean_vec, ro_b.corpus_mean_vec)
            assert "alice_quant_orbit_marker_9911" in ro_a.sat_bm_spans.df
            assert "alice_quant_orbit_marker_9911" not in ro_b.sat_bm_spans.df
            assert "bob_garden_botany_marker_8822" in ro_b.sat_bm_spans.df
            assert "bob_garden_botany_marker_8822" not in ro_a.sat_bm_spans.df

        # Force WAL checkpoint so all pages sit in .sqlite before raw byte inspection
        for uid in ("alice", "bob", "../../etc/passwd"):
            with pool.lease(uid) as svc:
                svc.repo.checkpoint_truncate(vacuum=False)
    finally:
        pool.close()

    alice_db = tenant_sqlite_path(root, "alice")
    bob_db = tenant_sqlite_path(root, "bob")
    trav_db = tenant_sqlite_path(root, "../../etc/passwd")
    assert alice_db.is_file() and bob_db.is_file() and trav_db.is_file()
    assert trav_db.parent.resolve().parent == (root / "tenants").resolve()

    alice_bytes = alice_db.read_bytes()
    bob_bytes = bob_db.read_bytes()
    assert alice_marker.encode("utf-8") in alice_bytes
    assert bob_marker.encode("utf-8") not in alice_bytes
    assert bob_marker.encode("utf-8") in bob_bytes
    assert alice_marker.encode("utf-8") not in bob_bytes

    # Check schema_meta.corpus_mean_f32 and token_df tables on disk are independent
    con_a = sqlite3.connect(alice_db)
    con_b = sqlite3.connect(bob_db)
    try:
        mean_a = con_a.execute(
            "SELECT meta_blob FROM schema_meta WHERE meta_key='corpus_mean_f32';"
        ).fetchone()[0]
        mean_b = con_b.execute(
            "SELECT meta_blob FROM schema_meta WHERE meta_key='corpus_mean_f32';"
        ).fetchone()[0]
        assert mean_a != mean_b
        toks_a = {r[0] for r in con_a.execute("SELECT token FROM token_df;").fetchall()}
        toks_b = {r[0] for r in con_b.execute("SELECT token FROM token_df;").fetchall()}
        assert "alice_quant_orbit_marker_9911" in toks_a
        assert "alice_quant_orbit_marker_9911" not in toks_b
        assert "bob_garden_botany_marker_8822" in toks_b
        assert "bob_garden_botany_marker_8822" not in toks_a
    finally:
        con_a.close()
        con_b.close()
    assert shared_enc_calls > 0


# ---------------------------------------------------------------------------
# 4. Lease-safe LRU pool concurrent eviction & <100ms lossless reload
# ---------------------------------------------------------------------------


def test_4_lease_safe_lru_pool_concurrent_eviction_and_fast_reload(tmp_path: Path) -> None:
    pool = TenantTrueSpanPool(
        data_dir=tmp_path / "lru_root",
        tenant_isolation="per_user",
        max_loaded_tenants=3,
        encode_fn=lambda texts: local_ngram_encode(texts, dim=128),
        encoder_id="ngram-128",
        vector_dim=128,
        compile_profile="work",
    )
    try:
        tenants = [f"tenant_{i}" for i in range(1, 7)]
        baseline_hits: dict[str, list[str]] = {}
        for idx, uid in enumerate(tenants, start=1):
            marker = f"UNIQUE_LRU_PAYLOAD_{idx}_TOKEN"
            pool.add(
                {
                    "user_id": uid,
                    "session_id": f"s_{idx}",
                    "content": f"租户 {uid} 的专属系统巡检记录 {marker} 已归档完毕。",
                }
            )
            res = pool.search({"user_id": uid, "query": marker, "small_corpus_min_cos": 0.2})
            assert len(res["spans"]) >= 1
            baseline_hits[uid] = [sp["span_id"] for sp in res["spans"]]

        # Hold an active lease on tenant_1 while 5 other tenants hammer LRU eviction
        lease_ready = threading.Event()
        allow_release = threading.Event()
        errors: list[Exception] = []
        holder_result: dict[str, Any] = {}

        def tenant1_holder() -> None:
            try:
                with pool.lease("tenant_1") as svc1:
                    lease_ready.set()
                    assert allow_release.wait(timeout=10.0)
                    # Even under heavy LRU eviction pressure, tenant_1 stays open and usable
                    r_add = svc1.add(
                        {
                            "user_id": "tenant_1",
                            "session_id": "s_1_extra",
                            "content": "租约持有期间安全追加编译记录 LEASE_PROTECTED_COMMIT_OK。",
                        }
                    )
                    r_search = svc1.search(
                        {
                            "user_id": "tenant_1",
                            "query": "LEASE_PROTECTED_COMMIT_OK",
                            "small_corpus_min_cos": 0.2,
                        }
                    )
                    holder_result["status"] = r_add["status"]
                    holder_result["spans"] = len(r_search["spans"])
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)
                lease_ready.set()

        t_hold = threading.Thread(target=tenant1_holder)
        t_hold.start()
        assert lease_ready.wait(timeout=5.0)

        def worker(uid: str, idx: int) -> None:
            try:
                for step in range(3):
                    pool.add(
                        {
                            "user_id": uid,
                            "session_id": f"s_{idx}_{step}",
                            "content": f"并发压力轮次 {step} 租户 {uid} 记录 CONC_{idx}_{step}。",
                        }
                    )
                    r = pool.search(
                        {
                            "user_id": uid,
                            "query": f"UNIQUE_LRU_PAYLOAD_{idx}_TOKEN",
                            "small_corpus_min_cos": 0.2,
                        }
                    )
                    assert len(r["spans"]) >= 1
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        workers = [
            threading.Thread(target=worker, args=(uid, i))
            for i, uid in enumerate(tenants[1:], start=2)
        ]
        for w in workers:
            w.start()
        for w in workers:
            w.join(timeout=15.0)

        # tenant_1 MUST still be loaded because its lease was active
        assert "tenant_1" in pool.loaded_tenant_ids()
        allow_release.set()
        t_hold.join(timeout=10.0)

        assert errors == []
        assert holder_result["status"] == "committed"
        assert holder_result["spans"] >= 1
        assert len(pool.loaded_tenant_ids()) <= 3
        assert pool._eviction_count > 0

        # Pick an evicted tenant and verify < 100 ms zero-reencode lossless reload
        evicted = [u for u in tenants if u not in pool.loaded_tenant_ids()]
        assert evicted, "expected at least one tenant evicted from LRU pool"
        target_uid = evicted[0]
        target_idx = int(target_uid.split("_")[1])
        t0 = time.perf_counter()
        reloaded_res = pool.search(
            {
                "user_id": target_uid,
                "query": f"UNIQUE_LRU_PAYLOAD_{target_idx}_TOKEN",
                "small_corpus_min_cos": 0.2,
            }
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert elapsed_ms < 100.0, f"evicted tenant reload took {elapsed_ms:.1f} ms (>= 100 ms)"
        assert set(baseline_hits[target_uid]).issubset(
            {sp["span_id"] for sp in reloaded_res["spans"]}
        )
        with pool.lease(target_uid) as reloaded_svc:
            assert reloaded_svc.startup_encode_calls == 0
    finally:
        pool.close()


# ---------------------------------------------------------------------------
# 5. Scoped Token 3D auth (IDOR + cross-scope + Admin separation + fail-closed)
# ---------------------------------------------------------------------------


def test_5_scoped_token_3d_auth_idor_scope_and_admin_separation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tok_global = "global-rw-synth-1111"
    tok_admin = "admin-super-synth-2222"
    tok_alice_work = "alice-work-synth-3333"
    tok_alice_ro = "alice-ro-synth-4444"

    monkeypatch.setenv("MR_MEM_AUTH_TOKEN", tok_global)
    monkeypatch.setenv("MR_MEM_ADMIN_TOKEN", tok_admin)
    monkeypatch.setenv(
        "MR_MEM_SCOPED_TOKENS_JSON",
        json.dumps(
            {
                tok_alice_work: {
                    "principal_id": "svc-alice-work",
                    "user_ids": ["alice"],
                    "allowed_scopes": ["work:*"],
                    "capabilities": [
                        "memory.read",
                        "memory.write",
                        "memory.sleep",
                        "memory.purge",
                    ],
                },
                tok_alice_ro: {
                    "principal_id": "svc-alice-ro",
                    "user_ids": ["alice"],
                    "allowed_scopes": ["work:*"],
                    "capabilities": ["memory.read"],
                },
            }
        ),
    )

    cfg = RuntimeConfig(
        data_dir=tmp_path / "auth_srv",
        compiler={"type": "command", "argv": ["true"]},
        host="127.0.0.1",
        port=0,
        engine_mode="truespan_v41",
        tenant_isolation="per_user",
        compile_profile="work",
    )
    server, svc, th, port = _start_v43_server(cfg)
    try:
        # Unauthenticated -> 401
        st, _ = _http_req(
            port,
            "POST",
            "/v1/memory/search",
            {"user_id": "alice", "scope": "work:proj1", "query": "deploy"},
        )
        assert st == 401

        # Alice work:* token on alice + work:proj1 -> 200 for add, search, sleep
        st, body = _http_req(
            port,
            "POST",
            "/v1/memory/add",
            {
                "user_id": "alice",
                "scope": "work:proj1",
                "session_id": "sw1",
                "content": "完成 work:proj1 架构网关迁移验证。",
            },
            {"Authorization": f"Bearer {tok_alice_work}"},
        )
        assert st == 200 and body["status"] == "committed"

        st, _ = _http_req(
            port,
            "POST",
            "/v1/memory/search",
            {"user_id": "alice", "scope": "work:proj1", "query": "架构网关迁移"},
            {"Authorization": f"Bearer {tok_alice_work}"},
        )
        assert st == 200

        st, _ = _http_req(
            port,
            "POST",
            "/v1/memory/sleep",
            {"user_id": "alice", "scope": "work:proj1"},
            {"Authorization": f"Bearer {tok_alice_work}"},
        )
        assert st == 200

        # Cross-user IDOR: alice token targeting bob -> 403
        for route, payload in (
            (
                "/v1/memory/add",
                {"user_id": "bob", "scope": "work:proj1", "content": "forged"},
            ),
            (
                "/v1/memory/search",
                {"user_id": "bob", "scope": "work:proj1", "query": "forged"},
            ),
            (
                "/v1/memory/purge",
                {"user_id": "bob", "scope": "work:proj1"},
            ),
        ):
            st, _ = _http_req(
                port, "POST", route, payload, {"Authorization": f"Bearer {tok_alice_work}"}
            )
            assert st == 403

        # Same-user cross-scope escalation: alice work:* token targeting alice personal:diary -> 403
        for route, payload in (
            (
                "/v1/memory/add",
                {"user_id": "alice", "scope": "personal:diary", "content": "private diary"},
            ),
            (
                "/v1/memory/search",
                {"user_id": "alice", "scope": "personal:diary", "query": "diary"},
            ),
            (
                "/v1/memory/purge",
                {"user_id": "alice", "scope": "personal:diary"},
            ),
            # Omitting scope when allowed_scopes is restricted MUST fail closed (403)
            (
                "/v1/memory/search",
                {"user_id": "alice", "query": "bypass"},
            ),
        ):
            st, _ = _http_req(
                port, "POST", route, payload, {"Authorization": f"Bearer {tok_alice_work}"}
            )
            assert st == 403

        # Read-only scoped token -> search 200, add/sleep/purge 403
        st, _ = _http_req(
            port,
            "POST",
            "/v1/memory/search",
            {"user_id": "alice", "scope": "work:proj1", "query": "网关"},
            {"Authorization": f"Bearer {tok_alice_ro}"},
        )
        assert st == 200
        for route, payload in (
            ("/v1/memory/add", {"user_id": "alice", "scope": "work:proj1", "content": "nope"}),
            ("/v1/memory/sleep", {"user_id": "alice", "scope": "work:proj1"}),
            ("/v1/memory/purge", {"user_id": "alice", "scope": "work:proj1"}),
        ):
            st, _ = _http_req(
                port, "POST", route, payload, {"Authorization": f"Bearer {tok_alice_ro}"}
            )
            assert st == 403

        # Admin separation: global token gets 200 on add/search/sleep, 403 on purge & admin/flush
        st, _ = _http_req(
            port,
            "POST",
            "/v1/memory/sleep",
            {"user_id": "alice"},
            {"Authorization": f"Bearer {tok_global}"},
        )
        assert st == 200

        for route, payload in (
            ("/v1/memory/purge", {"user_id": "alice"}),
            ("/admin/purge", {"user_id": "alice"}),
            ("/admin/flush", {}),
        ):
            st, _ = _http_req(
                port, "POST", route, payload, {"Authorization": f"Bearer {tok_global}"}
            )
            assert st == 403

        # Admin token succeeds on cross-tenant purge (/v1/memory/purge & /admin/purge)
        st, body = _http_req(
            port,
            "POST",
            "/v1/memory/purge",
            {"user_id": "alice", "scope": "work:proj1"},
            {"Authorization": f"Bearer {tok_admin}"},
        )
        assert st == 200 and body["purged_spans"] >= 1
    finally:
        _stop_v43_server(server, svc, th)

    # Startup fail-closed checks: non-loopback without auth & missing configured env vars
    monkeypatch.delenv("MR_MEM_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("MR_MEM_ADMIN_TOKEN", raising=False)
    monkeypatch.delenv("MR_MEM_SCOPED_TOKENS_JSON", raising=False)
    monkeypatch.delenv("MISSING_AUTH_VAR", raising=False)
    monkeypatch.delenv("MISSING_ADMIN_VAR", raising=False)
    monkeypatch.delenv("MISSING_SCOPED_VAR", raising=False)

    dummy_svc = TrueSpanV41Service(sqlite_path=tmp_path / "fc.sqlite")
    try:
        with pytest.raises(ValueError, match="non-loopback"):
            build_truespan_v41_server(
                RuntimeConfig(
                    data_dir=tmp_path / "fc1",
                    compiler={"type": "command", "argv": ["true"]},
                    host="0.0.0.0",
                    engine_mode="truespan_v41",
                ),
                service=dummy_svc,
            )
        with pytest.raises(ValueError, match="missing or empty"):
            build_truespan_v41_server(
                RuntimeConfig(
                    data_dir=tmp_path / "fc2",
                    compiler={"type": "command", "argv": ["true"]},
                    host="127.0.0.1",
                    engine_mode="truespan_v41",
                    auth_token_env="MISSING_AUTH_VAR",
                ),
                service=dummy_svc,
            )
        with pytest.raises(ValueError, match="admin_token_env"):
            build_truespan_v41_server(
                RuntimeConfig(
                    data_dir=tmp_path / "fc3",
                    compiler={"type": "command", "argv": ["true"]},
                    host="127.0.0.1",
                    engine_mode="truespan_v41",
                    admin_token_env="MISSING_ADMIN_VAR",
                ),
                service=dummy_svc,
            )
        with pytest.raises(ValueError, match="scoped_tokens_env"):
            build_truespan_v41_server(
                RuntimeConfig(
                    data_dir=tmp_path / "fc4",
                    compiler={"type": "command", "argv": ["true"]},
                    host="127.0.0.1",
                    engine_mode="truespan_v41",
                    scoped_tokens_env="MISSING_SCOPED_VAR",
                ),
                service=dummy_svc,
            )
    finally:
        dummy_svc.close()


# ---------------------------------------------------------------------------
# 6. Fine-grained cascade purge, multi-source contamination guard & binary zeroing
# ---------------------------------------------------------------------------


def test_6_fine_grained_purge_contamination_guard_and_zero_disk_residue(tmp_path: Path) -> None:
    secret_codename = "ULTRA_SECRET_CODENAME_X9"
    surviving_alpha = "SURVIVING_ALPHA_WORKFLOW_42"
    surviving_beta = "SURVIVING_BETA_DATABASE_88"

    root = tmp_path / "purge_root"
    pool = TenantTrueSpanPool(
        data_dir=root,
        tenant_isolation="per_user",
        compile_profile="work",
        encode_fn=lambda texts: local_ngram_encode(texts, dim=128),
        encoder_id="ngram-128",
        vector_dim=128,
    )
    try:
        # Single window with 4 distinct spans and 3 controlled SBs:
        # - B1 (single-source sensitive): [M1.1] -> MUST be purged
        # - B2 (multi-source CONTAMINATED): [M3.1, M2.1] with secret_codename -> MUST be purged,
        #   while surviving M2.1 stays in `spans` and remains retrievable via `raw_fallback`!
        # - B3 (multi-source CLEAN): [M1.1, M4.1] describing surviving_beta -> trimmed to [M4.1]!
        raw_out = (
            "ANALYSIS:\n"
            "M1.1 -> B1 | isolated secret note\n"
            "M3.1, M2.1 -> B2 | contaminated multi-source summary\n"
            "M1.1, M4.1 -> B3 | clean multi-source database note\n\n"
            "JSON:\n"
            + json.dumps(
                [
                    {
                        "id": "B1",
                        "text": f"单独记录内部机密代号 {secret_codename} 的核心参数说明",
                        "standing": False,
                        "facets": ["绝密追踪"],
                        "after": [],
                        "updates": [],
                        "forgets": [],
                        "contradicts": [],
                    },
                    {
                        "id": "B2",
                        "text": (
                            f"结合代号 {secret_codename} 梳理审批流并推进 "
                            f"{surviving_alpha} 日常排班"
                        ),
                        "standing": False,
                        "facets": ["综合排班"],
                        "after": [],
                        "updates": [],
                        "forgets": [],
                        "contradicts": [],
                    },
                    {
                        "id": "B3",
                        "text": f"确认生产环境主从切换架构与 {surviving_beta} 备份巡检方案",
                        "standing": False,
                        "facets": ["数据库巡检"],
                        "after": [],
                        "updates": [],
                        "forgets": [],
                        "contradicts": [],
                    },
                ],
                ensure_ascii=False,
            )
        )

        add_res = pool.add(
            {
                "user_id": "alice",
                "session_id": "sess_p1",
                "messages": [
                    {
                        "role": "user",
                        "content": f"内部备忘代号 {secret_codename} 仅限授权评审。",
                        "timestamp": "2026-09-01T10:00:00Z",
                    },
                    {
                        "role": "user",
                        "content": f"日常排班计划 {surviving_alpha} 维持每周三同步。",
                        "timestamp": "2026-09-01T10:01:00Z",
                    },
                    {
                        "role": "user",
                        "content": f"补充说明 {secret_codename} 的应急预案细节。",
                        "timestamp": "2026-09-01T10:02:00Z",
                    },
                    {
                        "role": "user",
                        "content": f"生产环境主从切换与 {surviving_beta} 备份巡检已确认。",
                        "timestamp": "2026-09-01T10:03:00Z",
                    },
                ],
                "raw_compiler_output": raw_out,
            }
        )
        assert add_res["span_count"] == 4
        assert len(add_res["touched_ids"]) == 3

        # Fine-grained span_ids purge targeting M1.1 and M3.1
        purge_res = pool.purge({"user_id": "alice", "span_ids": ["M1.1", "M3.1"]})
        assert purge_res == {
            "status": "ok",
            "user_id": "alice",
            "purged_spans": 2,
            "purged_sbs": 2,  # N1 (single-source) + N2 (multi-source contaminated)
            "trimmed_sbs": 1,  # N3 (multi-source clean)
            "purged_span_assets": 0,
            "orphaned_asset_sha256s": [],
        }

        # Check surviving store state & 5 SQL invariants
        with pool.lease("alice") as svc_a:
            integrity = svc_a.repo.verify_integrity()
            assert all(v == 0 for v in integrity.values())
            assert [sp.span_id for sp in svc_a.runtime.store.spans] == ["M2.1", "M4.1"]
            assert len(svc_a.runtime.store.blocks) == 1
            clean_sb = svc_a.runtime.store.blocks[0]
            assert surviving_beta in clean_sb.text
            assert secret_codename not in clean_sb.text
            assert clean_sb.spans == ["M4.1"]
            clean_gid = clean_sb.global_id

            # Verify bind_ord was re-indexed to 0 and raw_compiler_response was zeroed
            con = svc_a.repo._connect()
            try:
                bind_rows = con.execute(
                    "SELECT global_id, span_id, bind_ord FROM sb_span_bindings;"
                ).fetchall()
                assert [(r["global_id"], r["span_id"], r["bind_ord"]) for r in bind_rows] == [
                    (clean_gid, "M4.1", 0)
                ]
                wc_rows = con.execute(
                    "SELECT raw_compiler_response FROM window_commits;"
                ).fetchall()
                wc_resps = [r["raw_compiler_response"] for r in wc_rows]
                assert all(resp == "" for resp in wc_resps)
            finally:
                con.close()

        # Surviving unbound span M2.1 MUST remain retrievable via raw_fallback!
        res_alpha = pool.search(
            {"user_id": "alice", "query": surviving_alpha, "small_corpus_min_cos": 0.2}
        )
        alpha_spans = [sp for sp in res_alpha["spans"] if surviving_alpha in sp["full_text"]]
        assert len(alpha_spans) == 1
        assert alpha_spans[0]["span_id"] == "M2.1"
        assert alpha_spans[0]["raw_fallback"] is True

        # Clean trimmed SB & surviving span M4.1 remain retrievable!
        res_beta = pool.search(
            {"user_id": "alice", "query": surviving_beta, "small_corpus_min_cos": 0.2}
        )
        assert any(s["global_id"] == clean_gid for s in res_beta["summaries"])
        assert any(sp["span_id"] == "M4.1" for sp in res_beta["spans"])

        # Purged secret returns zero matches
        res_dead = pool.search(
            {"user_id": "alice", "query": secret_codename, "small_corpus_min_cos": 0.2}
        )
        assert secret_codename not in json.dumps(res_dead, ensure_ascii=False)

        # Direct binary inspection of .sqlite AND -wal on disk: ZERO residual bytes!
        alice_db = tenant_sqlite_path(root, "alice")
        raw_db_bytes = alice_db.read_bytes()
        assert secret_codename.encode("utf-8") not in raw_db_bytes
        assert secret_codename.lower().encode("utf-8") not in raw_db_bytes
        wal_path = Path(str(alice_db) + "-wal")
        if wal_path.exists():
            raw_wal_bytes = wal_path.read_bytes()
            assert secret_codename.encode("utf-8") not in raw_wal_bytes
            assert secret_codename.lower().encode("utf-8") not in raw_wal_bytes

        # Whole-tenant purge in per_user mode cleans up empty DB and unloads from LRU pool
        whole_res = pool.purge({"user_id": "alice"})
        assert whole_res["status"] == "ok"
        assert whole_res["purged_spans"] == 2
        assert whole_res["purged_sbs"] == 1
        assert "alice" not in pool.loaded_tenant_ids()
        assert not alice_db.exists()
    finally:
        pool.close()


# ---------------------------------------------------------------------------
# 7. Public-domain abstract_only zero-raw-span projection
# ---------------------------------------------------------------------------


def test_7_public_egress_abstract_only_zero_raw_spans(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tok_pub = "pub-abstract-tok-5555"
    tok_full = "trusted-full-tok-6666"
    monkeypatch.setenv(
        "MR_MEM_SCOPED_TOKENS_JSON",
        json.dumps(
            {
                tok_pub: {
                    "principal_id": "ext-social-agent",
                    "user_ids": ["alice"],
                    "allowed_scopes": ["*"],
                    "capabilities": ["memory.read"],
                    "read_tier": "abstract_only",
                },
                tok_full: {
                    "principal_id": "local-trusted-agent",
                    "user_ids": ["alice"],
                    "allowed_scopes": ["*"],
                    "capabilities": ["memory.read", "memory.write"],
                    "read_tier": "full",
                },
            }
        ),
    )

    cfg = RuntimeConfig(
        data_dir=tmp_path / "pub_srv",
        compiler={"type": "command", "argv": ["true"]},
        host="127.0.0.1",
        port=0,
        engine_mode="truespan_v41",
        tenant_isolation="per_user",
        compile_profile="work",
    )
    server, svc, th, port = _start_v43_server(cfg)
    try:
        verbatim_quote = "VERBATIM_USER_DIARY_SENTENCE_NEVER_EXPORT_Z7"
        residual_phone = "13912345678"
        residual_email = "alice.private@corp.example"
        residual_sk = _syn_sk("residual", "leak", "ghijklmnopqrstuv")

        # Commit SB1 with residual email & secret in SB text + occurred_at_hint + facet
        st, r1 = _http_req(
            port,
            "POST",
            "/v1/memory/add",
            {
                "user_id": "alice",
                "session_id": "s_pub1",
                "messages": [
                    {
                        "role": "user",
                        "content": f"客户回访记录：{verbatim_quote}，部署采用蓝色路由方案。",
                        "timestamp": "2026-09-01T10:00:00Z",
                    }
                ],
                "raw_compiler_output": (
                    "ANALYSIS:\n"
                    "M1.1 -> B1 | routing plan\n\n"
                    "JSON:\n"
                    + json.dumps(
                        [
                            {
                                "id": "B1",
                                "text": (
                                    f"采用蓝色路由方案处理回访业务，残留邮箱{residual_email}"
                                    f"与凭证{residual_sk}"
                                ),
                                "standing": False,
                                "facets": ["路由策略"],
                                "after": [],
                                "updates": [],
                                "forgets": [],
                                "occurred_at_hint": "2026-08-25",
                                "contradicts": [],
                            }
                        ],
                        ensure_ascii=False,
                    )
                ),
            },
            {"Authorization": f"Bearer {tok_full}"},
        )
        assert st == 200
        gid1 = r1["touched_ids"][0]

        # Simulate a legacy/migrated SB carrying a raw 11-digit phone directly in store.text
        with svc.lease("alice") as alice_svc:  # type: ignore[attr-defined]
            alice_svc.runtime.store.block_by_id[gid1].text += f" 手机{residual_phone}"
            assert residual_sk in alice_svc.runtime.store.block_by_id[gid1].text
            assert residual_phone in alice_svc.runtime.store.block_by_id[gid1].text

        # Commit conflicting SB2 so conflict_pairs is populated
        st, r2 = _http_req(
            port,
            "POST",
            "/v1/memory/add",
            {
                "user_id": "alice",
                "session_id": "s_pub2",
                "messages": [
                    {
                        "role": "user",
                        "content": "另一份复核确认蓝色路由方案与现网灰度配置存在冲突。",
                        "timestamp": "2026-09-02T10:00:00Z",
                    }
                ],
                "contradicts": [gid1],
                "facets": ["路由策略"],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "new",
                            "anchors": ["user"],
                            "text": "复核确认蓝色路由方案与现网灰度配置存在冲突",
                            "facets": ["路由策略"],
                        }
                    ],
                },
            },
            {"Authorization": f"Bearer {tok_full}"},
        )
        assert st == 200
        gid2 = r2["touched_ids"][0]

        # Public abstract_only token maliciously attempting to override disallow_raw_spans=False
        st, pub_res = _http_req(
            port,
            "POST",
            "/v1/memory/search",
            {
                "user_id": "alice",
                "query": "蓝色路由方案 路由策略",
                "disallow_raw_spans": False,
                "read_tier": "full",
            },
            {"Authorization": f"Bearer {tok_pub}"},
        )
        assert st == 200
        assert pub_res["read_tier"] == "abstract_only"
        assert pub_res["spans"] == []
        assert len(pub_res["summaries"]) >= 1
        assert [gid1, gid2] in pub_res["conflict_pairs"]

        # Zero verbatim user quote, zero raw span entries in `data`, residual PII/secret scrubbed!
        pub_blob = json.dumps(pub_res, ensure_ascii=False)
        assert verbatim_quote not in pub_blob
        assert residual_phone not in pub_blob
        assert residual_email not in pub_blob
        assert residual_sk not in pub_blob
        assert "[PHONE]" in pub_blob
        assert "[EMAIL]" in pub_blob
        assert "[REDACTED_SECRET]" in pub_blob
        assert all(item["metadata"]["kind"] == "summary" for item in pub_res["data"])
        assert all(s["spans"] == [] for s in pub_res["summaries"])
        sb1_summary = next(s for s in pub_res["summaries"] if s["global_id"] == gid1)
        assert sb1_summary["occurred_at_hint"] == "2026-08-25"
        assert sb1_summary["facets"] == ["路由策略"]

        # Trusted full token still receives 1:1 raw spans intact
        st, full_res = _http_req(
            port,
            "POST",
            "/v1/memory/search",
            {"user_id": "alice", "query": "蓝色路由方案 路由策略"},
            {"Authorization": f"Bearer {tok_full}"},
        )
        assert st == 200
        assert len(full_res["spans"]) >= 1
        assert any(verbatim_quote in sp["full_text"] for sp in full_res["spans"])

        # Trusted full token opting into disallow_raw_spans=True also gets zero raw spans
        st, opt_res = _http_req(
            port,
            "POST",
            "/v1/memory/search",
            {
                "user_id": "alice",
                "query": "蓝色路由方案 路由策略",
                "disallow_raw_spans": True,
            },
            {"Authorization": f"Bearer {tok_full}"},
        )
        assert st == 200
        assert opt_res["spans"] == []
        assert verbatim_quote not in json.dumps(opt_res, ensure_ascii=False)
    finally:
        _stop_v43_server(server, svc, th)


# ---------------------------------------------------------------------------
# 8. Tamper-evident hash-chain audit ledger self-check
# ---------------------------------------------------------------------------


def test_8_tamper_evident_audit_hash_chain_and_health(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tok_admin = "audit-admin-tok-7777"
    tok_alice = "audit-alice-tok-8888"
    monkeypatch.setenv("MR_MEM_ADMIN_TOKEN", tok_admin)
    monkeypatch.setenv(
        "MR_MEM_SCOPED_TOKENS_JSON",
        json.dumps(
            {
                tok_alice: {
                    "principal_id": "p_alice_aud",
                    "user_ids": ["alice"],
                    "allowed_scopes": ["*"],
                    "capabilities": ["memory.read", "memory.write", "memory.sleep"],
                }
            }
        ),
    )

    data_dir = tmp_path / "audit_v43"
    cfg = RuntimeConfig(
        data_dir=data_dir,
        compiler={"type": "command", "argv": ["true"]},
        host="127.0.0.1",
        port=0,
        engine_mode="truespan_v41",
        tenant_isolation="per_user",
        compile_profile="work",
    )
    server, svc, th, port = _start_v43_server(cfg)
    audit_db = data_dir / "audit.sqlite"
    try:
        secret_msg = "CONFIDENTIAL_TRUESPAN_MSG_PLAINTEXT_999"
        secret_query = "CONFIDENTIAL_TRUESPAN_QUERY_PLAINTEXT_888"

        # 1: add
        st, _ = _http_req(
            port,
            "POST",
            "/v1/memory/add",
            {"user_id": "alice", "session_id": "sa", "content": secret_msg},
            {"Authorization": f"Bearer {tok_alice}"},
        )
        assert st == 200

        # 2: search
        st, _ = _http_req(
            port,
            "POST",
            "/v1/memory/search",
            {"user_id": "alice", "query": secret_query},
            {"Authorization": f"Bearer {tok_alice}"},
        )
        assert st == 200

        # 3: auth_denied (403)
        st, _ = _http_req(
            port,
            "POST",
            "/v1/memory/purge",
            {"user_id": "alice"},
            {"Authorization": f"Bearer {tok_alice}"},
        )
        assert st == 403

        # 4: sleep
        st, _ = _http_req(
            port,
            "POST",
            "/v1/memory/sleep",
            {"user_id": "alice"},
            {"Authorization": f"Bearer {tok_alice}"},
        )
        assert st == 200

        # 5: purge (admin)
        st, _ = _http_req(
            port,
            "POST",
            "/v1/memory/purge",
            {"user_id": "alice"},
            {"Authorization": f"Bearer {tok_admin}"},
        )
        assert st == 200

        # GET /health reports valid 5-entry chain and tenant_isolation
        st, health = _http_req(port, "GET", "/health")
        assert st == 200
        assert health["tenant_isolation"] == "per_user"
        assert health["audit"] == {"entries": 5, "chain_ok": True}

        # Inspect audit.sqlite directly: zero plaintext, zero query raw text, zero tokens
        expected_q_hash = hashlib.sha256(secret_query.encode("utf-8")).hexdigest()[:16]
        con = sqlite3.connect(audit_db)
        try:
            rows = con.execute(
                "SELECT seq, event_type, meta_json FROM audit_events ORDER BY seq ASC;"
            ).fetchall()
            assert [r[1] for r in rows] == ["add", "search", "auth_denied", "sleep", "purge"]
            search_meta = json.loads(rows[1][2])
            assert search_meta["query_sha256_16"] == expected_q_hash

            full_dump = json.dumps(
                con.execute("SELECT * FROM audit_events;").fetchall(), ensure_ascii=False
            )
            assert secret_msg not in full_dump
            assert secret_query not in full_dump
            assert tok_alice not in full_dump
            assert tok_admin not in full_dump

            # Tamper A: modify meta_json of seq=2 in place
            con.execute(
                "UPDATE audit_events SET meta_json = ? WHERE seq = 2;",
                ('{"tampered":true}',),
            )
            con.commit()
        finally:
            con.close()

        # GET /health IMMEDIATELY detects chain_ok == False
        st, health_tampered = _http_req(port, "GET", "/health")
        assert st == 200
        assert health_tampered["audit"]["chain_ok"] is False
    finally:
        _stop_v43_server(server, svc, th)

    # Tamper B: middle-row deletion on a fresh AuditLedger detected immediately
    ledger = AuditLedger(tmp_path / "audit_mid_del.sqlite")
    try:
        for ev in ("add", "search", "auth_denied", "sleep", "purge"):
            ledger.record(
                event_type=ev,
                principal_id="p_test",
                target_user_id="alice",
                status_code=403 if ev == "auth_denied" else 200,
                meta={"step": ev},
            )
        assert ledger.verify_chain() == (True, 5, None)
        con = sqlite3.connect(tmp_path / "audit_mid_del.sqlite")
        try:
            con.execute("DELETE FROM audit_events WHERE seq = 3;")
            con.commit()
        finally:
            con.close()
        ok, count, reason = ledger.verify_chain()
        assert ok is False
        assert count == 4
        assert reason is not None
    finally:
        ledger.close()


# ---------------------------------------------------------------------------
# 9. Additional edge-case coverage: msg_ids/session/scope purge, shared-mode
#    cross-user guard, HTTP 500 masking & zero-heavy-dep security import
# ---------------------------------------------------------------------------


def test_9_additional_purge_granularities_http_500_masking_and_stdlib_security(
    tmp_path: Path,
) -> None:
    # A. Shared-mode cross-tenant purge safety + msg_ids, session_id, and scope purge
    db_path = tmp_path / "shared_purge.sqlite"
    svc = TrueSpanV41Service(
        sqlite_path=db_path,
        compile_profile="work",
        tenant_isolation="shared",
    )
    try:
        svc.add(
            {
                "user_id": "alice",
                "scope": "personal:chat",
                "session_id": "sess_a1",
                "content": "Alice 个人聊天记录 PERSONAL_TAG_111。",
            }
        )
        svc.add(
            {
                "user_id": "alice",
                "scope": "work:alpha",
                "session_id": "sess_a2",
                "content": "Alice 工作排障记录 WORK_TAG_222。",
            }
        )
        svc.add(
            {
                "user_id": "bob",
                "scope": "personal:chat",
                "session_id": "sess_b1",
                "content": "Bob 独立记录 BOB_IMMUNE_TAG_333。",
            }
        )
        bob_span_id = next(
            sp.span_id for sp in svc.runtime.store.spans if "BOB_IMMUNE_TAG_333" in sp.full_text
        )
        alice_work_msg_id = next(
            sp.msg_id for sp in svc.runtime.store.spans if "WORK_TAG_222" in sp.full_text
        )

        # Scope-level purge for alice personal:chat must NEVER touch bob's personal:chat
        res_sc = svc.purge({"user_id": "alice", "scope": "personal:chat"})
        assert res_sc["purged_spans"] == 1
        assert any("BOB_IMMUNE_TAG_333" in sp.full_text for sp in svc.runtime.store.spans)
        assert not any("PERSONAL_TAG_111" in sp.full_text for sp in svc.runtime.store.spans)

        # msg_ids + cross-user span_id attempt: deletes alice's msg, ignores bob's span_id
        res_msg = svc.purge(
            {"user_id": "alice", "msg_ids": [alice_work_msg_id], "span_ids": [bob_span_id]}
        )
        assert res_msg["purged_spans"] == 1
        assert [sp.span_id for sp in svc.runtime.store.spans] == [bob_span_id]

        # Session-level purge for bob
        res_sess = svc.purge({"user_id": "bob", "session_id": "sess_b1"})
        assert res_sess["purged_spans"] == 1
        assert svc.runtime.store.spans == []
        assert all(v == 0 for v in svc.repo.verify_integrity().values())
    finally:
        svc.close()

    # B. Unhandled HTTP 500 masks raw exception & never leaks secrets
    syn_key = _syn_sk("boom", "secret", "12345678" + "90abcdef")

    class _ExplodingTrueSpanService:
        audit = None

        def search(self, payload: dict[str, Any], *, enforced_read_tier: str | None = None) -> dict:
            raise RuntimeError(f"upstream crash with Bearer {syn_key}")

        def health(self) -> dict[str, Any]:
            return {"status": "ok"}

        def close(self) -> None:
            return None

    cfg = RuntimeConfig(
        data_dir=tmp_path / "boom_srv",
        compiler={"type": "command", "argv": ["true"]},
        host="127.0.0.1",
        port=0,
        engine_mode="truespan_v41",
    )
    server, svc_exp, th, port = _start_v43_server(cfg, service=_ExplodingTrueSpanService())
    try:
        st, body = _http_req(port, "POST", "/v1/memory/search", {"user_id": "alice", "query": "x"})
        assert st == 500
        assert body == {"error": "RuntimeError: internal server error"}
        assert syn_key not in json.dumps(body)
    finally:
        _stop_v43_server(server, svc_exp, th)

    # C. Pure-stdlib verification: security.py imports cleanly in a fresh subprocess blocking numpy
    import os
    import subprocess
    import sys

    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    env = {**os.environ, "PYTHONPATH": src_dir}
    code = (
        "import sys; sys.modules['numpy'] = None; sys.modules['qdrant_client'] = None; "
        "from mr_mem_aml.truespan.security import ("
        "contains_secret, redact_secrets, PrincipalAuthPolicy, AuditLedger); "
        "from mr_mem_aml.redaction import redact_pii_text; "
        "tok = '.'.join(('ey' + 'JhbGciOiJIUzI1NiJ9', 'payload', 'sig12345')); "
        "assert contains_secret('密钥Bearer ' + tok);"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    assert proc.returncode == 0, f"stdlib-only import failed: {proc.stderr}"


def test_session_search_requires_memory_read_for_wildcard_principal() -> None:
    """Wildcard principals without memory.read are denied on session_search/consolidate_sleep."""
    from mr_mem_aml.truespan.security import Principal, PrincipalAuthPolicy

    policy = PrincipalAuthPolicy()
    write_only = Principal(
        principal_id="writer",
        kind="legacy",
        user_ids=("*",),
        allowed_scopes=("*",),
        capabilities=frozenset({"memory.write"}),
    )
    allowed, reason = policy.authorize(
        write_only, route="/v1/memory/session_search", target_user_id="alice"
    )
    assert allowed is False
    assert reason == "forbidden: scope or capability denied"

    reader = Principal(
        principal_id="reader",
        kind="legacy",
        user_ids=("*",),
        allowed_scopes=("*",),
        capabilities=frozenset({"memory.read"}),
    )
    allowed_ok, reason_ok = policy.authorize(
        reader, route="/v1/memory/session_search", target_user_id="alice"
    )
    assert allowed_ok is True
    assert reason_ok is None

    for sleep_route in ("/consolidate_sleep", "/admin/consolidate_sleep"):
        denied, deny_reason = policy.authorize(reader, route=sleep_route, target_user_id="alice")
        assert denied is False
        assert deny_reason == "forbidden: scope or capability denied"
        ok_w, reason_w = policy.authorize(write_only, route=sleep_route, target_user_id="alice")
        assert ok_w is True
        assert reason_w is None


