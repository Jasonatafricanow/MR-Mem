"""Targeted security regression tests for P0-04, P1-17, P1-18, and P3 hardening."""

from __future__ import annotations

import http.server
import json
import os
import threading
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from mr_mem.client import MrMemError, MrMemValidationError
from mr_mem.mcp_server import _TrueSpanV41RemoteBackend
from mr_mem_aml.compiler import SemanticCompiler
from mr_mem_aml.config import RuntimeConfig
from mr_mem_aml.runtime import MemoryRuntime
from mr_mem_aml.server import RuntimeHost, build_server, build_truespan_v41_server
from mr_mem_aml.truespan import read_queries as rq_mod
from mr_mem_aml.truespan.inspiration_store import InspirationRecord
from mr_mem_aml.truespan.runtime_modes import local_ngram_encode
from mr_mem_aml.truespan.security import (
    AuthorizationResult,
    ForbiddenRequest,
    InvalidRequest,
    Principal,
    PrincipalAuthPolicy,
    project_legacy_export_segments_abstract_only,
)
from mr_mem_aml.truespan.service import TrueSpanV41Service
from mr_mem_aml.truespan.session_search import _validate_and_compile_regex
from mr_mem_aml.truespan.stretch import SQLiteStretchStore, Stretch, StretchLink
from mr_mem_aml.truespan.tenant_pool import TenantTrueSpanPool


class _FakeBackend:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)

    def complete(self, prompt: str) -> str:
        return self._responses.pop(0) if self._responses else ""


def _http_req(
    port: int,
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
    *,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    hdrs = {"Accept": "application/json", **(headers or {})}
    if data is not None:
        hdrs["Content-Type"] = "application/json; charset=utf-8"
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=data,
        headers=hdrs,
        method=method,
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=15) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw)
        except json.JSONDecodeError:
            body = {"raw": raw}
        return exc.code, body


# ---------------------------------------------------------------------------
# P0-04: Cross-tenant (user_id) & cross-scope isolation
# ---------------------------------------------------------------------------


def test_p0_04_shared_mode_cross_user_isolation_all_surfaces(tmp_path: Path) -> None:
    """In shared mode, explicit user_id isolates search, session_search, timeline, tree,
    proposal context, span dedup, inspirations, and sleep/sleep_protocol."""
    db_path = tmp_path / "shared_mt.sqlite"
    svc = TrueSpanV41Service(
        sqlite_path=db_path,
        compile_profile="work",
        encode_fn=lambda texts: local_ngram_encode(texts, dim=128),
        encoder_id="test-ngram-128",
        vector_dim=128,
        tenant_isolation="shared",
    )
    try:
        alice_secret = "ALICE_VAULT_BLUEPRINT_9412"
        bob_secret = "BOB_PUBLIC_NOTES_7731"
        shared_text = "Shared identical standup note in default session."

        r_a = svc.add(
            {
                "request_id": "req-a1",
                "user_id": "alice",
                "session_id": "shared_sess",
                "messages": [
                    {
                        "role": "user",
                        "content": f"Alice private record {alice_secret} for repo alpha.",
                        "timestamp": "2026-11-01T10:00:00Z",
                    }
                ],
                "facets": ["alice_private_facet"],
            }
        )
        alice_sb = r_a["touched_ids"][0]

        r_a_dup = svc.add(
            {
                "request_id": "req-a2",
                "user_id": "alice",
                "session_id": "shared_sess",
                "messages": [
                    {
                        "role": "user",
                        "content": shared_text,
                        "timestamp": "2026-11-01T10:05:00Z",
                    }
                ],
            }
        )
        assert r_a_dup["span_count"] == 1

        # Span dedup must NOT swallow Bob's identical message or leak Alice's span ID
        r_b_same = svc.add(
            {
                "request_id": "req-b0",
                "user_id": "bob",
                "session_id": "shared_sess",
                "messages": [
                    {
                        "role": "user",
                        "content": shared_text,
                        "timestamp": "2026-11-01T10:06:00Z",
                    }
                ],
            }
        )
        assert r_b_same["span_count"] == 1
        assert r_b_same.get("span_dedup_hit") is not True

        r_b = svc.add(
            {
                "request_id": "req-b1",
                "user_id": "bob",
                "session_id": "shared_sess",
                "messages": [
                    {
                        "role": "user",
                        "content": f"Bob regular note {bob_secret} for repo beta.",
                        "timestamp": "2026-11-01T10:10:00Z",
                    }
                ],
                "facets": ["bob_facet"],
            }
        )
        bob_sb = r_b["touched_ids"][0]

        # Seed an inspiration material supported strictly by Alice's SB
        insp_store = svc.get_inspiration_store()
        insp_store.insert_material(
            InspirationRecord(
                material_id="insp_alice_only",
                pair_sig="sig_alice_only",
                trigger_kind="PREFIX_HAZARD_CHECK",
                content=f"Alice inspiration about {alice_secret}",
                anchor_tree_ids=(),
                support_sb_ids=(alice_sb,),
                created_at="2026-11-01T11:00:00Z",
                expires_at="2027-11-01T11:00:00Z",
                status="PENDING",
                priority_score=0.95,
            )
        )

        # 1. search (including proposal context, macro overview, inspiration piggyback)
        s_bob = svc.search(
            {
                "user_id": "bob",
                "session_id": "shared_sess",
                "query": alice_secret,
                "overview_mode": "always",
                "include_proposal_context": True,
                "include_inspiration_piggyback": True,
            }
        )
        assert alice_secret not in json.dumps(s_bob, ensure_ascii=False)
        assert "alice_private_facet" not in json.dumps(s_bob, ensure_ascii=False)

        # 2. session_search (literal + recent_turns)
        ss_lit = svc.session_search(
            {"user_id": "bob", "query": alice_secret, "match_mode": "literal"}
        )
        assert ss_lit["total_hits"] == 0
        assert ss_lit["windows"] == []
        ss_rec = svc.session_search({"user_id": "bob", "recent_turns": 20})
        assert alice_secret not in json.dumps(ss_rec, ensure_ascii=False)
        assert bob_secret in json.dumps(ss_rec, ensure_ascii=False)

        # 3. export_timeline
        tl_bob = svc.export_timeline({"user_id": "bob"})
        assert alice_secret not in json.dumps(tl_bob, ensure_ascii=False)
        assert bob_sb in [b["global_id"] for b in tl_bob["blocks"]]
        assert alice_sb not in [b["global_id"] for b in tl_bob["blocks"]]

        # 4. tree_mount
        tm_bob = svc.tree_mount({"user_id": "bob", "profile_mode": "companion"})
        assert alice_secret not in json.dumps(tm_bob, ensure_ascii=False)

        # 5. prepare_turn_context
        pctx_bob = svc.prepare_turn_context(
            {
                "user_id": "bob",
                "session_id": "shared_sess",
                "query": alice_secret,
                "include_inspiration_piggyback": True,
            }
        )
        assert alice_secret not in json.dumps(pctx_bob, ensure_ascii=False)
        assert "alice_private_facet" not in pctx_bob["canonical_facets"]

        # 6. inspirations reserve / consume / release / dismiss isolation
        res_bob_insp = svc.reserve_inspiration({"user_id": "bob", "wake_id": "wake-bob-1"})
        assert res_bob_insp["material"] is None
        dis_bob = svc.dismiss_inspiration(
            {"user_id": "bob", "material_id": "insp_alice_only"}
        )
        assert dis_bob["dismissed"] is False
        # Alice can still reserve her own inspiration
        res_alice_insp = svc.reserve_inspiration(
            {"user_id": "alice", "wake_id": "wake-alice-1"}
        )
        assert res_alice_insp["material"] is not None
        assert res_alice_insp["material"]["material_id"] == "insp_alice_only"
        # Bob cannot release or consume Alice's wake_id lease
        rel_bob = svc.release_inspiration({"user_id": "bob", "wake_id": "wake-alice-1"})
        assert rel_bob["material_id"] is None
        cons_bob = svc.consume_inspiration({"user_id": "bob", "wake_id": "wake-alice-1"})
        assert cons_bob["consumed"] is False

        # 7. sleep & sleep_prepare/sleep_commit isolation + cross-user job hijack 403
        svc.add(
            {
                "request_id": "req-a-def",
                "user_id": "alice",
                "session_id": "alice_def_sess",
                "messages": [
                    {
                        "role": "user",
                        "content": f"Deferred window for {alice_secret}.",
                        "timestamp": "2026-11-02T10:00:00Z",
                    }
                ],
                "defer_compile": True,
            },
            defer_compile=True,
        )
        # Bob's sleep_prepare must NOT see Alice's deferred job
        prep_bob = svc.sleep_prepare(
            {"user_id": "bob", "discover_inspirations": False, "discover_tree_sops": False}
        )
        assert prep_bob["stage"] == "done"
        assert alice_secret not in json.dumps(prep_bob, ensure_ascii=False)

        # Alice prepares deferred job; Bob commit gets ForbiddenRequest without consuming it
        prep_alice = svc.sleep_prepare({"user_id": "alice"})
        assert prep_alice["stage"] == "deferred_compile"
        alice_job_id = prep_alice["job_id"]
        with pytest.raises(ForbiddenRequest):
            svc.sleep_commit({"user_id": "bob", "job_id": alice_job_id, "results": []})
        # Alice's job still exists (not popped by Bob's rejected commit)
        with pytest.raises(ForbiddenRequest):
            svc.sleep_commit({"job_id": alice_job_id, "results": []})
    finally:
        svc.close()


def test_p0_04_auth_effective_scope_injection_and_cross_scope_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PrincipalAuthPolicy.authorize returns effective_scope and server.py injects it into
    payload so legacy `namespace:name` user_id requests omitting `scope` cannot bypass filtering."""
    # Direct unit test on AuthorizationResult backward-compatible 2-tuple unpacking
    p_scoped = Principal(
        principal_id="p_work",
        kind="scoped",
        user_ids=("work:proj1",),
        allowed_scopes=("work:*",),
        capabilities=frozenset({"memory.read", "memory.write", "memory.sleep", "memory.purge"}),
        read_tier="full",
    )
    auth_res = PrincipalAuthPolicy.authorize(
        p_scoped,
        route="/v1/memory/search",
        target_user_id="work:proj1",
        target_scope=None,
    )
    assert isinstance(auth_res, AuthorizationResult)
    allowed, reason = auth_res
    assert allowed is True and reason is None
    assert auth_res.effective_scope == "work:proj1"

    tok_all = "tok-all-p004"
    tok_work = "tok-work-p004"
    tok_personal = "tok-personal-p004"
    scoped_json = json.dumps(
        {
            tok_all: {
                "principal_id": "p_all",
                "user_ids": ["*"],
                "allowed_scopes": ["*"],
                "capabilities": ["memory.read", "memory.write", "memory.sleep", "memory.purge"],
                "read_tier": "full",
            },
            tok_work: {
                "principal_id": "p_work",
                "user_ids": ["work:proj1", "alice"],
                "allowed_scopes": ["work:*"],
                "capabilities": ["memory.read", "memory.write", "memory.sleep"],
                "read_tier": "full",
            },
            tok_personal: {
                "principal_id": "p_personal",
                "user_ids": ["work:proj1", "alice"],
                "allowed_scopes": ["personal:*"],
                "capabilities": ["memory.read", "memory.write", "memory.sleep"],
                "read_tier": "full",
            },
        }
    )
    monkeypatch.setenv("TEST_P004_SCOPED", scoped_json)

    # Explicitly test shared DB with two scopes under the SAME user_id="work:proj1"
    db_path = tmp_path / "shared_scope.sqlite"
    svc = TrueSpanV41Service(
        sqlite_path=db_path,
        compile_profile="work",
        encode_fn=lambda texts: local_ngram_encode(texts, dim=128),
        encoder_id="test-ngram-128",
        vector_dim=128,
        tenant_isolation="shared",
    )
    cfg = RuntimeConfig(
        data_dir=tmp_path / "srv",
        compiler={"type": "command", "argv": ["true"]},
        host="127.0.0.1",
        port=0,
        engine_mode="truespan_v41",
        sqlite_path=str(db_path),
        scoped_tokens_env="TEST_P004_SCOPED",
    )
    server, _ = build_truespan_v41_server(cfg, service=svc)
    port = server.server_address[1]
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        work_canary = "WORK_SCOPE_CANARY_3141"
        pers_canary = "PERSONAL_PRIVATE_CANARY_9876"

        st1, _ = _http_req(
            port,
            "POST",
            "/v1/memory/add",
            {
                "request_id": "sc-1",
                "user_id": "work:proj1",
                "scope": "work:proj1",
                "session_id": "s1",
                "messages": [{"role": "user", "content": f"Work item {work_canary}"}],
            },
            headers={"Authorization": f"Bearer {tok_all}"},
        )
        assert st1 == 200
        st2, _ = _http_req(
            port,
            "POST",
            "/v1/memory/add",
            {
                "request_id": "sc-2",
                "user_id": "work:proj1",
                "scope": "personal:secret",
                "session_id": "s1",
                "messages": [{"role": "user", "content": f"Personal item {pers_canary}"}],
            },
            headers={"Authorization": f"Bearer {tok_all}"},
        )
        assert st2 == 200

        # Request with tok_work OMITTING `scope` (relying on legacy user_id="work:proj1")
        for ep, body in (
            ("/v1/memory/search", {"user_id": "work:proj1", "query": pers_canary}),
            (
                "/v1/memory/session_search",
                {"user_id": "work:proj1", "query": pers_canary, "match_mode": "literal"},
            ),
            ("/v1/memory/session_search", {"user_id": "work:proj1", "recent_turns": 20}),
            ("/v1/memory/export_timeline", {"user_id": "work:proj1"}),
            ("/v1/memory/tree", {"user_id": "work:proj1", "profile_mode": "companion"}),
        ):
            code, resp = _http_req(
                port,
                "POST",
                ep,
                body,
                headers={"Authorization": f"Bearer {tok_work}"},
            )
            assert code == 200, (ep, code, resp)
            resp_no_echo = {k: v for k, v in resp.items() if k != "query"}
            dumped = json.dumps(resp_no_echo, ensure_ascii=False)
            assert pers_canary not in dumped, f"Cross-scope leak on {ep}: {dumped}"

        # Confirm work_canary IS visible on export_timeline when scope is injected
        code_tl, resp_tl = _http_req(
            port,
            "POST",
            "/v1/memory/export_timeline",
            {"user_id": "work:proj1"},
            headers={"Authorization": f"Bearer {tok_work}"},
        )
        assert code_tl == 200
        assert work_canary in json.dumps(resp_tl, ensure_ascii=False)

        # Cross-scope sleep_prepare / sleep_commit hijack -> 403
        st_def, _ = _http_req(
            port,
            "POST",
            "/v1/memory/add",
            {
                "request_id": "sc-def-pers",
                "user_id": "alice",
                "scope": "personal:secret",
                "session_id": "s_pers",
                "messages": [{"role": "user", "content": f"Deferred {pers_canary}"}],
                "defer_compile": True,
            },
            headers={"Authorization": f"Bearer {tok_personal}"},
        )
        assert st_def == 200
        st_p, resp_p = _http_req(
            port,
            "POST",
            "/v1/memory/sleep/prepare",
            {"user_id": "alice", "scope": "personal:secret"},
            headers={"Authorization": f"Bearer {tok_personal}"},
        )
        assert st_p == 200 and resp_p["stage"] == "deferred_compile"
        st_hijack, _ = _http_req(
            port,
            "POST",
            "/v1/memory/sleep/commit",
            {
                "user_id": "alice",
                "scope": "work:proj1",
                "job_id": resp_p["job_id"],
                "results": [],
            },
            headers={"Authorization": f"Bearer {tok_work}"},
        )
        assert st_hijack == 403
    finally:
        server.shutdown()
        server.server_close()
        svc.close()
        th.join(5)


def test_p0_04_purge_fails_closed_without_scope_index_ownership(tmp_path: Path) -> None:
    """In shared mode, purge must fail closed when scope_index lacks ownership for a span."""
    db_path = tmp_path / "purge_fc.sqlite"
    svc = TrueSpanV41Service(
        sqlite_path=db_path,
        compile_profile="work",
        encode_fn=lambda texts: local_ngram_encode(texts, dim=128),
        encoder_id="test-ngram-128",
        vector_dim=128,
        tenant_isolation="shared",
    )
    try:
        svc.add(
            {
                "request_id": "p-1",
                "user_id": "alice",
                "scope": "work:proj1",
                "session_id": "s1",
                "messages": [{"role": "user", "content": "Alice protected record"}],
            }
        )
        # Clear scope_index to simulate unindexed legacy rows
        with svc.repo.write_transaction() as conn:
            svc.repo.write_scope_index(conn, {})

        # Non-default user & scoped purge MUST fail closed (0 purged)
        res_bob = svc.purge({"user_id": "bob"})
        assert res_bob["purged_spans"] == 0
        res_scoped = svc.purge({"user_id": "alice", "scope": "work:proj1"})
        assert res_scoped["purged_spans"] == 0
        assert len(svc.runtime.store.spans) == 1
    finally:
        svc.close()


def test_p0_04_scoped_tokens_default_to_per_user_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When scoped_tokens are configured without explicit sqlite_path or MR_MEM_TENANT_ISOLATION,
    build_truespan_v41_server and TenantTrueSpanPool.from_env default to per_user isolation."""
    tok_json = json.dumps(
        {
            "tok-u1": {
                "principal_id": "u1",
                "user_ids": ["alice"],
                "allowed_scopes": ["*"],
                "capabilities": ["memory.read"],
                "read_tier": "full",
            }
        }
    )
    monkeypatch.delenv("MR_MEM_TENANT_ISOLATION", raising=False)
    monkeypatch.delenv("MR_MEM_SQLITE_PATH", raising=False)
    monkeypatch.setenv("MR_MEM_SCOPED_TOKENS_JSON", tok_json)

    pool = TenantTrueSpanPool.from_env(data_dir=tmp_path / "pool_auto")
    try:
        assert pool.tenant_isolation == "per_user"
    finally:
        pool.close()

    cfg = RuntimeConfig(
        data_dir=tmp_path / "srv_auto",
        compiler={"type": "command", "argv": ["true"]},
        host="127.0.0.1",
        port=0,
        engine_mode="truespan_v41",
        scoped_tokens_env="MR_MEM_SCOPED_TOKENS_JSON",
    )
    server, svc = build_truespan_v41_server(cfg)
    try:
        assert getattr(svc, "tenant_isolation", None) == "per_user"
    finally:
        server.server_close()
        svc.close()


# ---------------------------------------------------------------------------
# P1-17: abstract_only enforcement on legacy routes & timeline_export
# ---------------------------------------------------------------------------


def test_p1_17_legacy_routes_enforce_abstract_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Legacy export, search, and discover routes enforce abstract_only projection."""
    secret_val = "sk-test-abstract1234567890"
    email_val = "private.user@example.com"
    phone_val = "13800138000"
    uri_val = "https://internal.example.com/vault/secret"

    step1 = (
        "ANALYSIS\nUser shared sensitive details.\nM1: new: vault summary\nJSON:\n"
        + json.dumps(
            [
                {
                    "turns": "M1",
                    "text": (
                        f"Summary citing {secret_val} email {email_val} "
                        f"phone {phone_val} uri {uri_val}"
                    ),
                    "matter": f"Vault note {email_val}",
                    "when": "before",
                    "status": "confirmed",
                    "standing": False,
                }
            ],
            ensure_ascii=False,
        )
        + "\nSTOP: M1"
    )
    tok_abs = "tok-legacy-abs"
    tok_full = "tok-legacy-full"
    monkeypatch.setenv(
        "TEST_LEGACY_ABS_TOKENS",
        json.dumps(
            {
                tok_abs: {
                    "principal_id": "public_abs",
                    "user_ids": ["u1"],
                    "allowed_scopes": ["*"],
                    "capabilities": ["memory.read"],
                    "read_tier": "abstract_only",
                },
                tok_full: {
                    "principal_id": "owner_full",
                    "user_ids": ["u1"],
                    "allowed_scopes": ["*"],
                    "capabilities": ["memory.read", "memory.write"],
                    "read_tier": "full",
                },
            }
        ),
    )
    cfg = RuntimeConfig(
        data_dir=tmp_path / "legacy_abs",
        compiler={"type": "command", "argv": ["unused"]},
        compile_window={"soft": 1, "hard": 1, "measure": "messages"},
        scene="chat",
        raw_base=True,
        raw_pieces=True,
        host="127.0.0.1",
        port=0,
        scoped_tokens_env="TEST_LEGACY_ABS_TOKENS",
    )
    host = RuntimeHost(
        lambda: MemoryRuntime(cfg, compiler=SemanticCompiler(_FakeBackend([step1]), scene="chat"))
    )
    server = build_server(cfg, host)
    port = server.server_address[1]
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        ts_ms = int(datetime(2026, 6, 1, 10, 0, tzinfo=UTC).timestamp() * 1000)
        st_add, _ = _http_req(
            port,
            "POST",
            "/add",
            {
                "request_id": "leg-1",
                "user_id": "u1",
                "session_id": "s1",
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            f"RAW_ONLY_MARKER_555 key {secret_val} "
                            f"email {email_val} phone {phone_val} url {uri_val}"
                        ),
                        "timestamp": ts_ms,
                    }
                ],
            },
            headers={"Authorization": f"Bearer {tok_full}"},
        )
        assert st_add == 200

        # 1. /v1/export/evidence -> HTTP 403 for abstract_only
        st_ev, _ = _http_req(
            port,
            "POST",
            "/v1/export/evidence",
            {"user_id": "u1", "record_ids": ["r1"]},
            headers={"Authorization": f"Bearer {tok_abs}"},
        )
        assert st_ev == 403

        # 2. /v1/export/memories -> 200, source_refs=[], secrets/PII/URI scrubbed
        st_mem, body_mem = _http_req(
            port,
            "POST",
            "/v1/export/memories",
            {"user_id": "u1"},
            headers={"Authorization": f"Bearer {tok_abs}"},
        )
        assert st_mem == 200
        assert body_mem["read_tier"] == "abstract_only"
        assert body_mem["data"]
        for item in body_mem["data"]:
            assert item["source_refs"] == []
            assert "pointers" not in item["attributes"]
        dumped_mem = json.dumps(body_mem, ensure_ascii=False)
        for forbidden in (secret_val, email_val, phone_val, uri_val, "RAW_ONLY_MARKER_555"):
            assert forbidden not in dumped_mem

        # 3. /v1/export/segments -> 200 with abstract_only (403 if raw snippet present)
        st_seg, body_seg = _http_req(
            port,
            "POST",
            "/v1/export/segments",
            {"user_id": "u1"},
            headers={"Authorization": f"Bearer {tok_abs}"},
        )
        assert st_seg == 200
        assert body_seg["read_tier"] == "abstract_only"
        with pytest.raises(ForbiddenRequest):
            project_legacy_export_segments_abstract_only(
                {"data": [{"thread_id": "t1", "raw_snippets": ["raw line"]}]}
            )

        # 4. /search (even forcing baseline mode) -> 0 raw items, secrets/PII/URI scrubbed
        st_srch, body_srch = _http_req(
            port,
            "POST",
            "/search",
            {"user_id": "u1", "query": "vault summary"},
            headers={
                "Authorization": f"Bearer {tok_abs}",
                "X-MRMem-Search-Mode": "baseline",
            },
        )
        assert st_srch == 200
        assert body_srch["read_tier"] == "abstract_only"
        assert not any(
            str(it.get("id") or "").startswith(("raw:", "msg:", "span:"))
            for it in body_srch["data"]
        )
        dumped_srch = json.dumps(body_srch, ensure_ascii=False)
        for forbidden in (secret_val, email_val, phone_val, uri_val, "RAW_ONLY_MARKER_555"):
            assert forbidden not in dumped_srch

        # 5. /discover -> 200, read_tier=abstract_only
        st_disc, body_disc = _http_req(
            port,
            "POST",
            "/discover",
            {"user_id": "u1"},
            headers={"Authorization": f"Bearer {tok_abs}"},
        )
        assert st_disc == 200
        assert body_disc["read_tier"] == "abstract_only"
    finally:
        server.shutdown()
        server.server_close()
        host.close()
        th.join(5)


def test_p1_17_export_timeline_abstract_only_and_disallow_raw_spans(tmp_path: Path) -> None:
    """export_timeline clears blocks[].spans and scrubs secrets/PII/URIs across blocks,
    stretches, links, and project_trees for both abstract_only and disallow_raw_spans."""
    db_path = tmp_path / "tl_abs.sqlite"
    svc = TrueSpanV41Service(
        sqlite_path=db_path,
        compile_profile="work",
        encode_fn=lambda texts: local_ngram_encode(texts, dim=128),
        encoder_id="test-ngram-128",
        vector_dim=128,
    )
    try:
        secret_val = "sk-test-timeline1234567890"
        email_val = "owner.tl@example.com"
        uri_val = "https://priv.example.com/repo/config.yaml"
        r1 = svc.add(
            {
                "request_id": "tl-1",
                "user_id": "alice",
                "session_id": "s1",
                "messages": [
                    {
                        "role": "user",
                        "content": f"Config {secret_val} contact {email_val} at {uri_val}",
                        "timestamp": "2026-11-01T10:00:00Z",
                    }
                ],
                "facets": [f"facet_{email_val}"],
            }
        )
        sb1 = r1["touched_ids"][0]
        r2 = svc.add(
            {
                "request_id": "tl-2",
                "user_id": "alice",
                "session_id": "s2",
                "messages": [
                    {
                        "role": "user",
                        "content": f"Followup on {uri_val} with {secret_val}",
                        "timestamp": "2026-11-02T10:00:00Z",
                    }
                ],
            }
        )
        sb2 = r2["touched_ids"][0]

        st_repo = SQLiteStretchStore(db_path)
        st_repo.upsert_stretches(
            [
                Stretch(
                    stretch_id="S1",
                    head_sb_id=sb1,
                    tail_sb_id=sb1,
                    member_sb_ids=(sb1,),
                    session_ids=("s1",),
                    is_closed=True,
                    is_process_bearing=True,
                    stretch_summary=f"Stretch summary {secret_val} {email_val} {uri_val}",
                    arc_type="DEBUG_LOOP",
                    slot_expectation=f"Expect {uri_val}",
                    slot_rupture=f"Rupture {secret_val}",
                    slot_diagnosis=f"Diag {email_val}",
                    slot_operator="Fix",
                    occurred_start="2026-11-01T10:00:00Z",
                    occurred_end="2026-11-01T10:00:00Z",
                    known_at="2026-11-01T10:00:00Z",
                    stretch_sha256="sha_s1",
                ),
                Stretch(
                    stretch_id="S2",
                    head_sb_id=sb2,
                    tail_sb_id=sb2,
                    member_sb_ids=(sb2,),
                    session_ids=("s2",),
                    is_closed=True,
                    is_process_bearing=True,
                    stretch_summary=f"Second stretch {email_val}",
                    arc_type="DEBUG_LOOP",
                    occurred_start="2026-11-02T10:00:00Z",
                    occurred_end="2026-11-02T10:00:00Z",
                    known_at="2026-11-02T10:00:00Z",
                    stretch_sha256="sha_s2",
                ),
            ]
        )
        st_repo.upsert_stretch_links(
            [
                StretchLink(
                    link_id="SL1",
                    stretch_a_id="S1",
                    stretch_b_id="S2",
                    link_kind="CROSS_SESSION_BRIDGE",
                    confidence=0.9,
                    slot_alignment={"note": f"align {uri_val}"},
                    rationale=f"Link rationale {secret_val} {email_val}",
                    derived_known_at="2026-11-02T12:00:00Z",
                )
            ]
        )

        for kwargs in (
            {
                "payload": {
                    "user_id": "alice",
                    "include_spans": True,
                    "disallow_raw_spans": False,
                },
                "enforced_read_tier": "abstract_only",
            },
            {
                "payload": {
                    "user_id": "alice",
                    "include_spans": True,
                    "disallow_raw_spans": True,
                },
                "enforced_read_tier": "full",
            },
        ):
            res = svc.export_timeline(**kwargs)
            assert res["read_tier"] == "abstract_only"
            assert res["spans"] == []
            assert res["blocks"]
            for blk in res["blocks"]:
                assert blk["spans"] == []
            dumped = json.dumps(res, ensure_ascii=False)
            assert secret_val not in dumped
            assert email_val not in dumped
            assert uri_val not in dumped
    finally:
        svc.close()


# ---------------------------------------------------------------------------
# P1-18: ReDoS guard & lock-free session_search
# ---------------------------------------------------------------------------


def test_p1_18_redos_guard_rejects_nested_alternation_optional_and_overlapping_unbounded() -> None:
    """ReDoS guard propagates alternation across nested groups, catches optional-in-quantified
    groups, and blocks sequential/adjacent overlapping unbounded quantifiers."""
    for bad in (
        r"((a|aa))+$",
        r"(?:(?:foo|foobar))+",
        r"(a?a)+$",
        r"([a-z]?[a-z])+",
        r"a.*b.*c.*d",
        r".*.*x",
        r"\w+\w+x",
        r"[a-z]+[a-z]+x",
        r"([a-z]{1,5})+",
        r"(a)+(aa)+",
    ):
        with pytest.raises(InvalidRequest, match="unsafe regex|too many"):
            _validate_and_compile_regex(bad)

    for good in (
        r"--wal-sync-timeout=\d+ms",
        r"foo.*bar.*baz",
        r"[A-Z]+\d+",
        r"(?:foo|bar)",
        r"(?:abc)+",
        r"\d{4}-\d{2}-\d{2}",
    ):
        pat = _validate_and_compile_regex(good)
        assert pat is not None


def test_p1_18_session_search_runs_outside_state_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """execute_service_session_search snapshots under _state_lock and executes matching outside."""
    svc = TrueSpanV41Service(
        sqlite_path=tmp_path / "lockfree.sqlite",
        compile_profile="work",
        encode_fn=lambda texts: local_ngram_encode(texts, dim=128),
        encoder_id="test-ngram-128",
        vector_dim=128,
    )
    try:
        svc.add(
            {
                "request_id": "lf-1",
                "user_id": "alice",
                "session_id": "s1",
                "messages": [{"role": "user", "content": "lockfree test payload"}],
            }
        )
        orig_exec = rq_mod.execute_session_search
        entered = threading.Event()
        release = threading.Event()

        def slow_exec(*args: Any, **kwargs: Any) -> dict[str, Any]:
            entered.set()
            assert release.wait(timeout=5.0), "timed out waiting for release"
            return orig_exec(*args, **kwargs)

        monkeypatch.setattr(rq_mod, "execute_session_search", slow_exec)

        result_holder: dict[str, Any] = {}

        def _worker() -> None:
            result_holder["res"] = svc.session_search(
                {"user_id": "alice", "query": "lockfree", "match_mode": "literal"}
            )

        t = threading.Thread(target=_worker, daemon=True)
        t.start()
        assert entered.wait(timeout=3.0)

        # While slow_exec runs, another thread MUST acquire _state_lock / health() immediately!
        health_done = threading.Event()

        def _check_health() -> None:
            h = svc.health()
            assert h["status"] == "ok"
            health_done.set()

        t_health = threading.Thread(target=_check_health, daemon=True)
        t_health.start()
        assert health_done.wait(timeout=2.0), "session_search starved _state_lock!"
        release.set()
        t.join(timeout=5.0)
        t_health.join(timeout=5.0)
        assert result_holder["res"]["total_hits"] == 1
    finally:
        svc.close()


# ---------------------------------------------------------------------------
# P3: MCP remote backend URL/redirect guard & unauthenticated /health leak
# ---------------------------------------------------------------------------


def test_p3_mcp_remote_backend_rejects_bad_urls_and_redirects() -> None:
    """_TrueSpanV41RemoteBackend validates base_url and refuses HTTP redirects."""
    with pytest.raises(MrMemValidationError):
        _TrueSpanV41RemoteBackend(url="file:///etc/passwd")
    with pytest.raises(MrMemValidationError):
        _TrueSpanV41RemoteBackend(url="http://user:pass@127.0.0.1:8765")
    with pytest.raises(MrMemValidationError):
        _TrueSpanV41RemoteBackend(url="http://127.0.0.1:8765?leak=1")

    redirect_hits = 0

    class _RedirectHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            nonlocal redirect_hits
            redirect_hits += 1
            self.send_response(302)
            self.send_header("Location", "http://198.51.100.99/steal")
            self.end_headers()

        def log_message(self, fmt: str, *args: Any) -> None:
            return None

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _RedirectHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        os.environ["TEST_P3_MCP_TOK"] = "secret-bearer-token"
        try:
            backend = _TrueSpanV41RemoteBackend(
                url=f"http://127.0.0.1:{port}",
                token_env="TEST_P3_MCP_TOK",
                timeout=5.0,
            )
            with pytest.raises(MrMemError, match="redirect"):
                backend.health()
            assert redirect_hits == 1
        finally:
            os.environ.pop("TEST_P3_MCP_TOK", None)
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(5)


def test_p3_unauthenticated_health_strips_sqlite_path_and_deferred_list(tmp_path: Path) -> None:
    """GET /health must not leak absolute sqlite_path or windows_deferred_list details."""
    # 1. TrueSpan v4.1 server
    db_path = tmp_path / "secret_dir" / "truespan.sqlite"
    cfg_ts = RuntimeConfig(
        data_dir=tmp_path / "secret_dir",
        compiler={"type": "command", "argv": ["true"]},
        host="127.0.0.1",
        port=0,
        engine_mode="truespan_v41",
        sqlite_path=str(db_path),
    )
    srv_ts, svc_ts = build_truespan_v41_server(cfg_ts)
    port_ts = srv_ts.server_address[1]
    th_ts = threading.Thread(target=srv_ts.serve_forever, daemon=True)
    th_ts.start()
    try:
        st, body = _http_req(port_ts, "GET", "/health")
        assert st == 200
        assert body["status"] == "ok"
        assert body["engine_mode"] == "truespan_v41"
        assert "sqlite_path" not in body
        assert "windows_deferred_list" not in body
        assert str(db_path) not in json.dumps(body, ensure_ascii=False)
    finally:
        srv_ts.shutdown()
        srv_ts.server_close()
        svc_ts.close()
        th_ts.join(5)

    # 2. Legacy RuntimeHost server
    cfg_leg = RuntimeConfig(
        data_dir=tmp_path / "legacy_health",
        compiler={"type": "command", "argv": ["unused"]},
        host="127.0.0.1",
        port=0,
    )
    host = RuntimeHost(lambda: MemoryRuntime(cfg_leg, compiler=SemanticCompiler(_FakeBackend([]))))
    srv_leg = build_server(cfg_leg, host)
    port_leg = srv_leg.server_address[1]
    th_leg = threading.Thread(target=srv_leg.serve_forever, daemon=True)
    th_leg.start()
    try:
        st, body = _http_req(port_leg, "GET", "/health")
        assert st == 200
        assert body["status"] == "ok"
        assert isinstance(body["windows_deferred"], int)
        assert "windows_deferred_list" not in body
        assert "sqlite_path" not in body
    finally:
        srv_leg.shutdown()
        srv_leg.server_close()
        host.close()
        th_leg.join(5)
