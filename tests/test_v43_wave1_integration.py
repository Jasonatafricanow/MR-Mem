"""Wave-1 cross-track integration tests (Track 5 + Track 2 + Track 4)."""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from mr_mem_aml.config import RuntimeConfig
from mr_mem_aml.server import build_truespan_v41_server
from mr_mem_aml.truespan.security import PrivacyPolicy
from mr_mem_aml.truespan.tenant_pool import TenantTrueSpanPool, tenant_sqlite_path


def _http_req(
    port: int,
    method: str,
    path: str,
    body: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, Any]]:
    url = f"http://127.0.0.1:{port}{path}"
    data = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
    req_headers = {"Content-Type": "application/json"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = {"raw": raw}
        return exc.code, parsed


def _start_server(
    tmp_path: Path,
    *,
    tenant_isolation: str = "per_user",
    privacy: PrivacyPolicy | None = None,
    scoped_tokens: dict[str, dict[str, Any]] | None = None,
    admin_token: str = "wave1-admin-token-9999",
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Any, TenantTrueSpanPool, threading.Thread, int, Path]:
    data_dir = tmp_path / "wave1_data"
    monkeypatch.setenv("MR_MEM_ADMIN_TOKEN", admin_token)
    if scoped_tokens is not None:
        monkeypatch.setenv("MR_MEM_SCOPED_TOKENS_JSON", json.dumps(scoped_tokens))
    else:
        monkeypatch.delenv("MR_MEM_SCOPED_TOKENS_JSON", raising=False)
    monkeypatch.delenv("MR_MEM_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("MR_MEM_TRUESPAN_COMPILER_MODEL", raising=False)

    pool = TenantTrueSpanPool(
        data_dir=data_dir,
        tenant_isolation=tenant_isolation,
        compile_profile="work",
        privacy=privacy or PrivacyPolicy(),
        enable_audit=True,
    )
    cfg = RuntimeConfig(
        data_dir=data_dir,
        compiler={"type": "command", "argv": ["true"]},
        host="127.0.0.1",
        port=0,
        engine_mode="truespan_v41",
        tenant_isolation=tenant_isolation,
    )
    server, svc = build_truespan_v41_server(cfg, service=pool)
    port = server.server_address[1]
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    return server, svc, th, port, data_dir


def _stop_server(server: Any, svc: TenantTrueSpanPool, th: threading.Thread) -> None:
    server.shutdown()
    server.server_close()
    svc.close()
    th.join(timeout=5)


def _valid_proposal_tag(summary_text: str, *, facets: list[str] | None = None) -> str:
    payload = {
        "v": 1,
        "items": [
            {
                "action": "new",
                "anchors": ["user"],
                "text": summary_text,
                "facets": facets or ["architecture"],
            }
        ],
    }
    return f"<mr_mem_proposal>{json.dumps(payload, ensure_ascii=False)}</mr_mem_proposal>"


def _syn_sk(*parts: str) -> str:
    """Assemble a synthetic API-key test fixture at runtime to avoid static secret literals."""
    return "-".join(("sk", *parts))


def test_wave1_seam_a_ingest_scrub_and_reject_before_inline_proposal_fast_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Case 1: Valid <mr_mem_proposal> cannot bypass reject_on_secret or credentials redaction."""
    secret_key = _syn_sk("proj", "wave1SecretKey" + "9876543210ABCDEF")
    admin_tok = "wave1-admin-seam-a"

    # Part A: reject_on_secret=True -> 400 and 0 rows written even with a valid <mr_mem_proposal>
    server, svc, th, port, data_dir = _start_server(
        tmp_path / "reject_case",
        tenant_isolation="per_user",
        privacy=PrivacyPolicy(ingest_mode="credentials", reject_on_secret=True),
        admin_token=admin_tok,
        monkeypatch=monkeypatch,
    )
    try:
        valid_tag = _valid_proposal_tag(
            "确认网关鉴权采用本地环境变量注入并在启动时校验配置有效性"
        )
        st, body = _http_req(
            port,
            "POST",
            "/v1/memory/add",
            {
                "user_id": "alice",
                "session_id": "s_reject",
                "messages": [
                    {
                        "role": "user",
                        "content": f"我们上线时把主密钥设为 {secret_key} 并开启本地配置校验。",
                    },
                    {
                        "role": "assistant",
                        "content": "好的，已记录启动配置校验方案。",
                    },
                ],
                "inline_proposal": valid_tag,
            },
            {"Authorization": f"Bearer {admin_tok}"},
        )
        assert st == 400
        assert secret_key not in json.dumps(body, ensure_ascii=False)
        # Zero writes: per_user tenant SQLite file must not even be created
        assert not tenant_sqlite_path(data_dir, "alice").exists()

        # Also reject if secret is hidden inside inline_proposal itself
        bad_prop_tag = _valid_proposal_tag(f"记录生产环境主密钥为 {secret_key} 以备后续排障")
        st2, body2 = _http_req(
            port,
            "POST",
            "/v1/memory/add",
            {
                "user_id": "alice",
                "session_id": "s_reject2",
                "messages": [
                    {"role": "user", "content": "请记录今天部署检查的结论。"},
                    {"role": "assistant", "content": "好的，已整理部署检查结论。"},
                ],
                "inline_proposal": bad_prop_tag,
            },
            {"Authorization": f"Bearer {admin_tok}"},
        )
        assert st2 == 400
        assert secret_key not in json.dumps(body2, ensure_ascii=False)
        assert not tenant_sqlite_path(data_dir, "alice").exists()
    finally:
        _stop_server(server, svc, th)

    # Part B: ingest_mode="credentials" -> fast-path zero-LLM commit with redacted spans
    server2, svc2, th2, port2, data_dir2 = _start_server(
        tmp_path / "redact_case",
        tenant_isolation="per_user",
        privacy=PrivacyPolicy(ingest_mode="credentials", reject_on_secret=False),
        admin_token=admin_tok,
        monkeypatch=monkeypatch,
    )
    try:
        valid_tag = _valid_proposal_tag(
            "确认网关鉴权方案采用安全密钥脱敏入库并保留完整排查上下文"
        )
        st, body = _http_req(
            port2,
            "POST",
            "/v1/memory/add",
            {
                "user_id": "alice",
                "session_id": "s_redact",
                "messages": [
                    {
                        "role": "user",
                        "content": f"我们上线时临时排查用到密钥 {secret_key}，现在改走脱敏入库。",
                    },
                    {
                        "role": "assistant",
                        "content": "收到，网关鉴权已切换到脱敏入库方案。",
                    },
                ],
                "inline_proposal": valid_tag,
            },
            {"Authorization": f"Bearer {admin_tok}"},
        )
        assert st == 200, body
        assert body["admission_path"] == "body_inline_zero_llm"
        assert body["compiler_llm_calls"] == 0
        assert body["compiler_used"] == "body_inline"

        # Verify SQLite spans.full_text is redacted on disk
        db_path = tenant_sqlite_path(data_dir2, "alice")
        assert db_path.is_file()
        con = sqlite3.connect(db_path)
        try:
            full_texts = [r[0] for r in con.execute("SELECT full_text FROM spans;").fetchall()]
            assert full_texts
            joined = "\n".join(full_texts)
            assert secret_key not in joined
            assert "[REDACTED_SECRET]" in joined
        finally:
            con.close()

        # Seam C: AuditLedger records admission_path & compiler_llm_calls (zero plaintext)
        audit_con = sqlite3.connect(data_dir2 / "audit.sqlite")
        try:
            rows = audit_con.execute(
                "SELECT event_type, meta_json FROM audit_events ORDER BY seq ASC;"
            ).fetchall()
            assert len(rows) == 1
            assert rows[0][0] == "add"
            meta = json.loads(rows[0][1])
            assert meta["admission_path"] == "body_inline_zero_llm"
            assert meta["compiler_llm_calls"] == 0
            assert secret_key not in rows[0][1]
        finally:
            audit_con.close()

        # Seam C: GET /health outputs Track 5 tenant_isolation/audit AND Track 2 proposal_telemetry
        st_h, health = _http_req(port2, "GET", "/health")
        assert st_h == 200
        assert health["tenant_isolation"] == "per_user"
        assert health["audit"] == {"entries": 1, "chain_ok": True}
        assert health["proposal_telemetry"]["total_adds"] == 1
        assert health["proposal_telemetry"]["body_inline_zero_llm"] == 1
        assert health["proposal_telemetry"]["compiler_llm_calls"] == 0
        assert health["proposal_telemetry"]["zero_llm_fast_path_rate"] == 1.0
    finally:
        _stop_server(server2, svc2, th2)


def test_wave1_seam_b_abstract_only_blocks_proposal_context_and_open_frontier(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Case 2: abstract_only Scoped Token with include_proposal_context=True leaks no raw data."""
    admin_tok = "wave1-admin-seam-b"
    full_tok = "wave1-full-alice-tok"
    public_tok = "wave1-public-abstract-tok"
    scoped = {
        full_tok: {
            "principal_id": "alice_private",
            "user_ids": ["alice"],
            "allowed_scopes": ["*"],
            "capabilities": ["memory.read", "memory.write"],
            "read_tier": "full",
        },
        public_tok: {
            "principal_id": "wechat_public_bot",
            "user_ids": ["alice"],
            "allowed_scopes": ["*"],
            "capabilities": ["memory.read"],
            "read_tier": "abstract_only",
        },
    }

    server, svc, th, port, _ = _start_server(
        tmp_path / "seam_b",
        tenant_isolation="per_user",
        scoped_tokens=scoped,
        admin_token=admin_tok,
        monkeypatch=monkeypatch,
    )
    try:
        raw_verbatim_sentinel = "PRIVATE_UNSEALED_RAW_SENTINEL_XYZ"
        # Seed open frontier block via fast-path
        st_add, add_res = _http_req(
            port,
            "POST",
            "/v1/memory/add",
            {
                "user_id": "alice",
                "session_id": "sess_frontier",
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            f"项目 Phoenix 架构评审决定迁往 TrueSpan SQLite WAL，"
                            f"未封口备注 {raw_verbatim_sentinel} 仅内部可见。"
                        ),
                    },
                    {
                        "role": "assistant",
                        "content": "已记录 Phoenix 架构迁移决策。",
                    },
                ],
                "inline_proposal": _valid_proposal_tag(
                    "项目 Phoenix 架构评审决定迁往 TrueSpan SQLite WAL 持久化方案",
                    facets=["phoenix_arch"],
                ),
            },
            {"Authorization": f"Bearer {full_tok}"},
        )
        assert st_add == 200, add_res
        assert add_res["admission_path"] == "body_inline_zero_llm"

        # 1) Public abstract_only token requests include_proposal_context + include_frontier
        st_pub, pub_res = _http_req(
            port,
            "POST",
            "/v1/memory/search",
            {
                "user_id": "alice",
                "session_id": "sess_frontier",
                "query": "Phoenix 架构迁移方案",
                "include_proposal_context": True,
                "include_frontier": True,
            },
            {"Authorization": f"Bearer {public_tok}"},
        )
        assert st_pub == 200, pub_res
        assert pub_res["read_tier"] == "abstract_only"
        assert pub_res["spans"] == []
        for forbidden_key in (
            "open_frontier",
            "wakeup_candidates",
            "canonical_facets",
            "body_piggyback_instruction",
            "body_piggyback_static_prefix",
            "body_piggyback_dynamic_tail",
            "proposal_context",
        ):
            assert forbidden_key not in pub_res
        assert raw_verbatim_sentinel not in json.dumps(pub_res, ensure_ascii=False)
        assert all(item["metadata"]["kind"] == "summary" for item in pub_res["data"])

        # 2) Same check on an empty/nonexistent tenant with abstract_only token
        st_empty, empty_res = _http_req(
            port,
            "POST",
            "/v1/memory/search",
            {
                "user_id": "alice",
                "session_id": "sess_nonexistent",
                "query": "Phoenix",
                "include_proposal_context": True,
                "disallow_raw_spans": True,
            },
            {"Authorization": f"Bearer {full_tok}"},
        )
        assert st_empty == 200
        assert empty_res["read_tier"] == "abstract_only"
        assert empty_res["spans"] == []
        assert "open_frontier" not in empty_res
        assert "body_piggyback_instruction" not in empty_res

        # 3) Control: full-tier token with include_proposal_context DOES get proposal context
        st_full, full_res = _http_req(
            port,
            "POST",
            "/v1/memory/search",
            {
                "user_id": "alice",
                "session_id": "sess_frontier",
                "query": "Phoenix 架构迁移方案",
                "include_proposal_context": True,
            },
            {"Authorization": f"Bearer {full_tok}"},
        )
        assert st_full == 200, full_res
        assert "open_frontier" in full_res
        assert len(full_res["open_frontier"]) >= 1
        assert "wakeup_candidates" in full_res
        assert "body_piggyback_instruction" in full_res
        assert "<mr_mem_proposal>" in full_res["body_piggyback_instruction"]
    finally:
        _stop_server(server, svc, th)


def test_wave1_per_user_concurrent_fast_path_project_tree_and_purge_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Case 3: per_user concurrent fast-path adds, Project Trees & purge stay fully isolated."""
    from mr_mem_aml.truespan import build_emergent_project_trees

    admin_tok = "wave1-admin-seam-c"
    server, svc, th, port, data_dir = _start_server(
        tmp_path / "seam_c_iso",
        tenant_isolation="per_user",
        admin_token=admin_tok,
        monkeypatch=monkeypatch,
    )
    try:
        alpha_turns = [
            (
                "s_a1",
                "Alpha 团队正在推进星海卫星遥测管道重建，需要统一解析帧头校验逻辑。",
                "Alpha 星海卫星遥测管道重建并统一解析帧头校验逻辑",
                ["alpha_telemetry"],
            ),
            (
                "s_a2",
                "星海卫星遥测管道已完成字节序解码模块改造并通过本地回放验证。",
                "Alpha 星海卫星遥测管道完成字节序解码模块改造与本地回放验证",
                ["alpha_telemetry"],
            ),
            (
                "s_a3",
                "星海卫星遥测管道下一步准备接入双路热备写入与断线续传队列。",
                "Alpha 星海卫星遥测管道规划双路热备写入与断线续传队列",
                ["alpha_telemetry"],
            ),
        ]
        beta_turns = [
            (
                "s_b1",
                "Beta 厨房烘焙实验室决定研发低温发酵酸种吐司配方并记录面团状态。",
                "Beta 烘焙实验室立项低温发酵酸种吐司配方研发与面团观察",
                ["beta_bakery"],
            ),
            (
                "s_b2",
                "低温发酵酸种吐司已改用黑麦天然酵种并优化了折叠整形手法。",
                "Beta 低温发酵酸种吐司切换黑麦天然酵种并优化折叠整形手法",
                ["beta_bakery"],
            ),
            (
                "s_b3",
                "低温发酵酸种吐司准备测试石板蒸汽烘烤以提升外壳酥脆度。",
                "Beta 低温发酵酸种吐司计划测试石板蒸汽烘烤提升外壳酥脆度",
                ["beta_bakery"],
            ),
        ]

        def _commit_tenant_turns(
            user_id: str, turns: list[tuple[str, str, str, list[str]]]
        ) -> list[dict[str, Any]]:
            receipts: list[dict[str, Any]] = []
            for idx, (sess, u_txt, sb_txt, fcs) in enumerate(turns):
                st, res = _http_req(
                    port,
                    "POST",
                    "/v1/memory/add",
                    {
                        "request_id": f"{user_id}-req-{idx}",
                        "user_id": user_id,
                        "session_id": sess,
                        "messages": [
                            {"role": "user", "content": u_txt},
                            {"role": "assistant", "content": "明白，已同步记录该阶段进展。"},
                        ],
                        "inline_proposal": _valid_proposal_tag(sb_txt, facets=fcs),
                    },
                    {"Authorization": f"Bearer {admin_tok}"},
                )
                assert st == 200, res
                receipts.append(res)
            return receipts

        with ThreadPoolExecutor(max_workers=2) as pool_ex:
            fut_a = pool_ex.submit(_commit_tenant_turns, "tenant_alpha", alpha_turns)
            fut_b = pool_ex.submit(_commit_tenant_turns, "tenant_beta", beta_turns)
            rec_a = fut_a.result()
            rec_b = fut_b.result()

        assert all(r["admission_path"] == "body_inline_zero_llm" for r in rec_a)
        assert all(r["admission_path"] == "body_inline_zero_llm" for r in rec_b)
        assert all(r["compiler_llm_calls"] == 0 for r in rec_a + rec_b)

        # Physical isolation check: distinct SQLite files
        db_alpha = tenant_sqlite_path(data_dir, "tenant_alpha")
        db_beta = tenant_sqlite_path(data_dir, "tenant_beta")
        assert db_alpha.is_file() and db_beta.is_file()
        assert db_alpha != db_beta

        # Build emergent Project Trees per tenant: strict tenant isolation
        with svc.lease("tenant_alpha") as svc_a:
            forest_a = build_emergent_project_trees(svc_a.runtime.store, svc_a.encode_fn)
            texts_a = " ".join(b.text for b in svc_a.runtime.store.blocks)
            integrity_a = svc_a.repo.verify_integrity()
            assert forest_a.total_active_sbs == 3
            assert "星海卫星" in texts_a
            assert "酸种吐司" not in texts_a
            assert all(v == 0 for v in integrity_a.values())
            assert len(integrity_a) == 5

        with svc.lease("tenant_beta") as svc_b:
            forest_b = build_emergent_project_trees(svc_b.runtime.store, svc_b.encode_fn)
            texts_b = " ".join(b.text for b in svc_b.runtime.store.blocks)
            integrity_b = svc_b.repo.verify_integrity()
            assert forest_b.total_active_sbs == 3
            assert "酸种吐司" in texts_b
            assert "星海卫星" not in texts_b
            assert all(v == 0 for v in integrity_b.values())
            assert len(integrity_b) == 5

        # Partial session purge on tenant_alpha -> 5 SQL invariants stay 0, tenant_beta untouched
        st_p1, p1 = _http_req(
            port,
            "POST",
            "/v1/memory/purge",
            {"user_id": "tenant_alpha", "session_id": "s_a1"},
            {"Authorization": f"Bearer {admin_tok}"},
        )
        assert st_p1 == 200, p1
        assert p1["purged_spans"] >= 1
        with svc.lease("tenant_alpha") as svc_a:
            integrity_a_after = svc_a.repo.verify_integrity()
            assert all(v == 0 for v in integrity_a_after.values())
            assert len(integrity_a_after) == 5
            forest_a_after = build_emergent_project_trees(svc_a.runtime.store, svc_a.encode_fn)
            assert forest_a_after.total_active_sbs == 2

        # Whole-tenant purge on tenant_alpha -> physical DB removed; tenant_beta completely intact
        st_p2, p2 = _http_req(
            port,
            "POST",
            "/v1/memory/purge",
            {"user_id": "tenant_alpha"},
            {"Authorization": f"Bearer {admin_tok}"},
        )
        assert st_p2 == 200, p2
        assert not db_alpha.exists()
        assert db_beta.is_file()

        with svc.lease("tenant_beta") as svc_b:
            integrity_b_final = svc_b.repo.verify_integrity()
            assert all(v == 0 for v in integrity_b_final.values())
            assert len(integrity_b_final) == 5
            forest_b_final = build_emergent_project_trees(svc_b.runtime.store, svc_b.encode_fn)
            assert forest_b_final.total_active_sbs == 3

        # Health endpoint preserves aggregated proposal_telemetry + audit chain across purge
        st_h, health = _http_req(port, "GET", "/health")
        assert st_h == 200
        assert health["tenant_isolation"] == "per_user"
        assert health["audit"]["chain_ok"] is True
        assert health["proposal_telemetry"]["total_adds"] == 6
        assert health["proposal_telemetry"]["body_inline_zero_llm"] == 6
        assert health["proposal_telemetry"]["compiler_llm_calls"] == 0
    finally:
        _stop_server(server, svc, th)


def test_wave1_seam_d_lazy_exports_and_no_numpy_security_import() -> None:
    """Seam D: lazy-export body_proposal + project_tree while security imports without numpy."""
    import mr_mem_aml.truespan as ts

    assert callable(ts.admit_or_fallback)
    assert callable(ts.build_body_piggyback_instruction)
    assert callable(ts.build_emergent_project_trees)
    assert callable(ts.discover_unlabeled_surface3_cohorts)
    assert ts.TenantTrueSpanPool is TenantTrueSpanPool

    # Subprocess with numpy blocked: importing mr_mem_aml.truespan.security must succeed
    code = (
        "import sys; sys.modules['numpy'] = None; "
        "import mr_mem_aml.truespan as ts; "
        "from mr_mem_aml.truespan.security import ("
        "AuditLedger, PrincipalAuthPolicy, scrub_ingest_payload); "
        "assert 'numpy' not in sys.modules or sys.modules['numpy'] is None; "
        "assert 'admit_or_fallback' in ts.__all__; "
        "assert 'build_emergent_project_trees' in ts.__all__; "
        "print('NO_NUMPY_OK')"
    )
    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    env = dict(os.environ)
    env["PYTHONPATH"] = src_dir + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "NO_NUMPY_OK" in proc.stdout
