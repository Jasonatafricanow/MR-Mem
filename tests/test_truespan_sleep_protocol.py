"""Tests for agent-initiated pull/commit sleep protocol (`POST /v1/memory/sleep/{prepare,commit}`).

Covers:
1. Full HTTP multi-stage loop with zero server-side LLM calls (`sleep_llm_fn=None`):
   `deferred_compile` (preserving `standing`/`updates`) -> Phase-1 `stage_d_sibling` ->
   `stretch_cards` (with self-anchor sanitization) -> `stretch_links` (accepting structured list
   output + propagating newly minted links to Stage 4) -> `inspirations` -> `done` -> idempotent
   repeat `done`.
2. Fail-closed validation & live H1 race safety:
   - Unparseable/malformed output on `deferred_compile`, `stretch_cards`, `stretch_links`, and
     `inspirations` returns `ok=False`, keeps `job_id` retryable, avoids fallback-card overwrite,
     and never poisons `rejected_stretch_pairs` or `rejected_inspirations`.
   - Concurrent `forgets` between `sleep/prepare` and `sleep/commit` drops stale links via live H1.
3. Security boundaries & audit ledger:
   - `abstract_only` token -> 403; read-only token -> 403; unknown/reused `job_id` -> 400.
   - Audit ledger logs `sleep_prepare` and `sleep_commit` with valid SHA-256 hash chain and zero
     plaintext or token leakage.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mr_mem_aml.config import RuntimeConfig
from mr_mem_aml.server import build_truespan_v41_server
from mr_mem_aml.truespan.runtime_modes import local_ngram_encode
from mr_mem_aml.truespan.security import AuditLedger
from mr_mem_aml.truespan.service import TrueSpanV41Service
from mr_mem_aml.truespan.stretch import SQLiteStretchStore, Stretch


def _enc(texts: list[str]) -> np.ndarray:
    return local_ngram_encode(texts, dim=256)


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


def _inline_add(
    svc: TrueSpanV41Service,
    *,
    req_id: str,
    session_id: str,
    text: str,
    ts: str,
    summary: str | None = None,
    forgets: list[str] | None = None,
    after: list[str] | None = None,
) -> dict[str, Any]:
    item: dict[str, Any] = {
        "action": "new",
        "anchors": ["user"],
        "text": summary or text,
    }
    if forgets:
        item["forgets"] = forgets
    if after:
        item["after"] = after
    return svc.add(
        {
            "user_id": "jason",
            "session_id": session_id,
            "request_id": req_id,
            "messages": [{"role": "user", "content": text, "timestamp": ts}],
            "inline_proposal": {"v": 1, "items": [item]},
        }
    )


def _make_process_stretch(
    *,
    stretch_id: str,
    sb_id: str,
    session_id: str,
    ts: str,
    summary: str,
    rupture: str,
    operator: str,
    sha: str,
) -> Stretch:
    return Stretch(
        stretch_id=stretch_id,
        head_sb_id=sb_id,
        tail_sb_id=sb_id,
        member_sb_ids=(sb_id,),
        session_ids=(session_id,),
        occurred_start=ts,
        occurred_end=ts,
        known_at=ts,
        is_closed=True,
        is_process_bearing=True,
        stretch_summary=summary,
        arc_type="SILENT_BLINDSPOT",
        operator_tags=("INDEPENDENT_RECEIPT_AUDIT",),
        slot_expectation="表层探针信号与下游真实消费状态保持一致",
        slot_rupture=rupture,
        slot_diagnosis="单一代理探针未穿透下游终端消费回执",
        slot_operator=operator,
        stretch_sha256=sha,
    )


def _start_server(
    cfg: RuntimeConfig,
    *,
    service: TrueSpanV41Service | None = None,
) -> tuple[Any, Any, threading.Thread, int]:
    server, svc = build_truespan_v41_server(cfg, service=service)
    port = server.server_address[1]
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    return server, svc, th, port


def _stop_server(server: Any, svc: Any, th: threading.Thread) -> None:
    server.shutdown()
    server.server_close()
    svc.close()
    th.join(5)


def test_http_sleep_protocol_full_multistage_loop_and_idempotency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise deferred_compile -> stretch_cards -> stretch_links -> inspirations -> done."""
    tok = "sleep-specialist-synth-001"
    monkeypatch.setenv("MR_MEM_AUTH_TOKEN", tok)
    monkeypatch.delenv("MR_MEM_ADMIN_TOKEN", raising=False)
    monkeypatch.delenv("MR_MEM_SCOPED_TOKENS_JSON", raising=False)
    hdrs = {"Authorization": f"Bearer {tok}"}

    db_path = tmp_path / "sleep_proto_e2e.sqlite"
    svc = TrueSpanV41Service(
        sqlite_path=db_path,
        compile_profile="work",
        encode_fn=_enc,
        vector_dim=256,
        add_fallback_mode="deterministic",
        compile_fn=None,
        sleep_llm_fn=None,
    )
    cfg = RuntimeConfig(
        data_dir=tmp_path / "srv_data",
        compiler={"type": "command", "argv": ["true"]},
        host="127.0.0.1",
        port=0,
        engine_mode="truespan_v41",
        compile_profile="work",
    )
    server, _, th, port = _start_server(cfg, service=svc)
    try:
        # Seed two distinct-domain process-bearing sessions + 1 deferred_compile update
        r1 = _inline_add(
            svc,
            req_id="seed-1",
            session_id="sess-port",
            text="海港潮汐监测浮标声呐链路探针失真导致静默漏报，后来改用独立回执对账修好。",
            ts="2026-12-01T10:00:00Z",
        )
        r2 = _inline_add(
            svc,
            req_id="seed-2",
            session_id="sess-port",
            text="浮标终端回执对账上线后连续两周零漏报，并补了告警降噪阈值。",
            ts="2026-12-01T10:30:00Z",
            after=r1["touched_ids"],
        )
        r3 = _inline_add(
            svc,
            req_id="seed-3",
            session_id="sess-cold",
            text="冷链仓储温控清算队列状态码假绿引发静默丢单，最终加了下游独立回执核验。",
            ts="2026-12-05T10:00:00Z",
        )
        r4 = _inline_add(
            svc,
            req_id="seed-4",
            session_id="sess-cold",
            text="冷链独立回执核验稳定运行后清零了静默丢单风险。",
            ts="2026-12-05T10:30:00Z",
            after=r3["touched_ids"],
        )
        sb_pref = _inline_add(
            svc,
            req_id="seed-pref",
            session_id="sess-pref",
            text="团队默认日志采样率为 100%。",
            ts="2026-12-06T09:00:00Z",
        )["touched_ids"][0]
        assert r2["touched_ids"] and r4["touched_ids"]

        # Queue a deferred_compile turn updating sb_pref
        r_def = svc.add(
            {
                "user_id": "jason",
                "session_id": "sess-pref",
                "request_id": "seed-pref-defer",
                "defer_compile": True,
                "messages": [
                    {
                        "role": "user",
                        "timestamp": "2026-12-07T09:00:00Z",
                        "content": (
                            "以后生产环境长期改为 10% 动态日志采样，替代原来的全量采样规则。"
                        ),
                    }
                ],
            }
        )
        assert r_def["compile_status"] == "pending_batch"

        # Pre-seed an old discovery watermark covering older SBs to verify newly minted
        # stretch_links still trigger Stage 4 inspirations even if discovery watermark was stale
        svc.get_inspiration_store().set_discovery_watermark_sb_ids(
            [b.global_id for b in svc.runtime.store.blocks],
            now="2026-12-07T09:05:00Z",
        )

        # ---- Stage 1: deferred_compile ----
        st, prep1 = _http_req(
            port,
            "POST",
            "/v1/memory/sleep/prepare",
            {"discover_inspirations": True, "now": "2026-12-09T03:00:00Z"},
            hdrs,
        )
        assert st == 200
        assert prep1["stage"] == "deferred_compile"
        assert len(prep1["tasks"]) == 1
        t_def = prep1["tasks"][0]
        win_sec = t_def["prompt"].split("## WINDOW_SPANS", 1)[-1]
        sids = list(dict.fromkeys(re.findall(r"\bM\d+\.\d+\b", win_sec)))
        assert sids

        # First try malformed output -> ok=False, job remains retryable!
        st, bad_def = _http_req(
            port,
            "POST",
            "/v1/memory/sleep/commit",
            {
                "job_id": prep1["job_id"],
                "results": [{"task_id": t_def["task_id"], "output": "not valid compiler output"}],
            },
            hdrs,
        )
        assert st == 200
        assert bad_def["ok"] is False
        assert bad_def["next_action"] == "retry_commit"

        # Retry same job_id with valid structured governance compile
        valid_def_out = (
            f"ANALYSIS:\n{', '.join(sids)} -> B1 | standing update\n\nJSON:\n"
            + json.dumps(
                [
                    {
                        "id": "B1",
                        "text": "生产环境长期采用 10% 动态日志采样，替代旧全量采样规则",
                        "spans": sids,
                        "standing": True,
                        "after": [],
                        "updates": [sb_pref],
                        "forgets": [],
                        "contradicts": [],
                        "facets": ["ops"],
                    }
                ],
                ensure_ascii=False,
            )
        )
        st, c_def = _http_req(
            port,
            "POST",
            "/v1/memory/sleep/commit",
            {
                "job_id": prep1["job_id"],
                "results": [{"task_id": t_def["task_id"], "output": valid_def_out}],
            },
            hdrs,
        )
        assert st == 200
        assert c_def["ok"] is True
        assert c_def["compiled_windows"] == 1
        new_sb = svc.runtime.store.block_by_id[c_def["touched_ids"][0]]
        assert new_sb.standing is True
        assert sb_pref in new_sb.updates

        # Reusing an already-committed job_id MUST return 400
        st, err_reuse = _http_req(
            port,
            "POST",
            "/v1/memory/sleep/commit",
            {"job_id": prep1["job_id"], "results": []},
            hdrs,
        )
        assert st == 400
        assert "job_id" in err_reuse["error"]

        # ---- Stage 2: stretch_cards (also runs Phase 1 Stage-D) ----
        st, prep2 = _http_req(
            port,
            "POST",
            "/v1/memory/sleep/prepare",
            {"discover_inspirations": True, "run_phase1": True, "now": "2026-12-09T03:00:00Z"},
            hdrs,
        )
        assert st == 200
        assert prep2["stage"] == "stretch_cards"
        assert prep2["consolidation"] is not None
        t_sc = prep2["tasks"][0]

        # Malformed stretch_cards output -> fail-closed (no fallback overwrite), job retryable
        st, bad_sc = _http_req(
            port,
            "POST",
            "/v1/memory/sleep/commit",
            {
                "job_id": prep2["job_id"],
                "results": [{"task_id": t_sc["task_id"], "output": "broken"}],
            },
            hdrs,
        )
        assert st == 200
        assert bad_sc["ok"] is False
        assert bad_sc["next_action"] == "retry_commit"
        assert SQLiteStretchStore(db_path).load_stretches() == []

        # Commit valid cards as native JSON list (testing list output normalization)
        cards_out = [
            {
                "stretch_id": sid,
                "stretch_summary": f"经历段 {sid} 发现表层探针失真并改用独立回执对账",
                "arc_type": "SILENT_BLINDSPOT",
                "operator_tags": ["INDEPENDENT_RECEIPT_AUDIT"],
                "slot_expectation": "表层探针信号与下游真实消费状态保持一致",
                "slot_rupture": "表层代理探针与真实下游积压状态脱节引发静默漏报",
                "slot_diagnosis": "单一代理探针未穿透下游终端消费回执",
                "slot_operator": "引入下游独立回执对账守卫拦截假健康信号",
            }
            for sid in t_sc["stretch_ids"]
        ]
        st, c_sc = _http_req(
            port,
            "POST",
            "/v1/memory/sleep/commit",
            {
                "job_id": prep2["job_id"],
                "results": [{"task_id": t_sc["task_id"], "output": cards_out}],
            },
            hdrs,
        )
        assert st == 200
        assert c_sc["ok"] is True
        assert c_sc["persisted_stretches"] == len(t_sc["stretch_ids"])

        # ---- Stage 3: stretch_links ----
        st, prep3 = _http_req(
            port,
            "POST",
            "/v1/memory/sleep/prepare",
            {"discover_inspirations": True, "run_phase1": False, "now": "2026-12-09T03:00:00Z"},
            hdrs,
        )
        assert st == 200
        assert prep3["stage"] == "stretch_links"
        t_sl = prep3["tasks"][0]
        assert t_sl["pair_ids"]

        # Malformed stretch_links output -> fail-closed, ZERO rejection-ledger poisoning!
        st, bad_sl = _http_req(
            port,
            "POST",
            "/v1/memory/sleep/commit",
            {
                "job_id": prep3["job_id"],
                "results": [{"task_id": t_sl["task_id"], "output": "not json"}],
            },
            hdrs,
        )
        assert st == 200
        assert bad_sl["ok"] is False
        assert SQLiteStretchStore(db_path).load_rejected_pair_shas() == set()

        # Commit valid ACCEPT verdicts for all pairs
        verdicts_out = [
            {
                "pair_id": pid,
                "verdict": "ACCEPT",
                "confidence": 0.92,
                "slot_alignment": {
                    "expectation": "同依赖表层探针",
                    "rupture": "同出现静默漏报",
                    "diagnosis": "同经由下游对账暴露",
                    "operator": "同落地独立回执守卫",
                },
                "rationale": "两个异构系统共享完整的代理探针失真与独立回执修补同构",
            }
            for pid in t_sl["pair_ids"]
        ]
        st, c_sl = _http_req(
            port,
            "POST",
            "/v1/memory/sleep/commit",
            {
                "job_id": prep3["job_id"],
                "results": [{"task_id": t_sl["task_id"], "output": verdicts_out}],
            },
            hdrs,
        )
        assert st == 200
        assert c_sl["ok"] is True
        assert c_sl["links_created"] >= 1
        assert len(SQLiteStretchStore(db_path).load_stretch_links()) >= 1

        # ---- Stage 4: inspirations (triggered because links were minted) ----
        st, prep4 = _http_req(
            port,
            "POST",
            "/v1/memory/sleep/prepare",
            {"discover_inspirations": True, "run_phase1": False, "now": "2026-12-09T03:00:00Z"},
            hdrs,
        )
        assert st == 200
        assert prep4["stage"] == "inspirations"
        t_in = prep4["tasks"][0]
        assert t_in["cand_ids"]

        # Malformed inspirations output -> fail-closed, ZERO rejection-ledger poisoning!
        st, bad_in = _http_req(
            port,
            "POST",
            "/v1/memory/sleep/commit",
            {
                "job_id": prep4["job_id"],
                "results": [{"task_id": t_in["task_id"], "output": "invalid"}],
            },
            hdrs,
        )
        assert st == 200
        assert bad_in["ok"] is False
        assert svc.get_inspiration_store().load_rejected_sigs() == set()

        insp_out = [
            {
                "cand_id": cid,
                "verdict": "ACCEPT",
                "content": "海港浮标与冷链队列都曾因表层探针失真静默漏报，可复用独立回执对账守卫。",
                "reason": "跨域结构同构成立",
            }
            for cid in t_in["cand_ids"]
        ]
        st, c_in = _http_req(
            port,
            "POST",
            "/v1/memory/sleep/commit",
            {
                "job_id": prep4["job_id"],
                "results": [{"task_id": t_in["task_id"], "output": insp_out}],
            },
            hdrs,
        )
        assert st == 200
        assert c_in["ok"] is True
        assert c_in["discovered_materials"] >= 1
        assert c_in["pending_materials"] >= 1

        # ---- Stage 5: done + idempotent repeat ----
        st, prep5 = _http_req(
            port,
            "POST",
            "/v1/memory/sleep/prepare",
            {"discover_inspirations": True, "run_phase1": False, "now": "2026-12-09T03:00:00Z"},
            hdrs,
        )
        assert st == 200
        assert prep5["stage"] == "done"
        assert prep5["healthy"] is True
        assert all(v == 0 for v in prep5["integrity"].values())
        assert prep5["summary"]["stretch_links_total"] >= 1
        assert prep5["summary"]["pending_materials"] >= 1

        # Repeat prepare with empty body -> immediate done with 0 tasks
        st, prep6 = _http_req(port, "POST", "/v1/memory/sleep/prepare", None, hdrs)
        assert st == 200
        assert prep6["stage"] == "done"
        assert prep6["tasks"] == []
    finally:
        _stop_server(server, svc, th)


def test_sleep_protocol_live_h1_forgets_race_drops_stale_stretch_link(tmp_path: Path) -> None:
    """If an SB is forgotten between sleep_prepare and sleep_commit, H1 drops the stale link."""
    db_path = tmp_path / "sleep_proto_h1_race.sqlite"
    svc = TrueSpanV41Service(
        sqlite_path=db_path,
        compile_profile="work",
        encode_fn=_enc,
        vector_dim=256,
        add_fallback_mode="deterministic",
        compile_fn=None,
        sleep_llm_fn=None,
    )
    try:
        sb1 = _inline_add(
            svc,
            req_id="h1-1",
            session_id="sess-h1-a",
            text="海港潮汐监测浮标声呐链路探针失真并采用独立回执对账。",
            ts="2026-12-01T10:00:00Z",
        )["touched_ids"][0]
        sb2 = _inline_add(
            svc,
            req_id="h1-2",
            session_id="sess-h1-b",
            text="冷链仓储温控清算队列状态码失真并采用独立回执对账。",
            ts="2026-12-05T10:00:00Z",
        )["touched_ids"][0]
        stretch_repo = SQLiteStretchStore(db_path)
        stretch_repo.upsert_stretches(
            [
                _make_process_stretch(
                    stretch_id="ST_H1_A",
                    sb_id=sb1,
                    session_id="sess-h1-a",
                    ts="2026-12-01T10:00:00Z",
                    summary="海港浮标探针失真并采用独立回执对账",
                    rupture="表层代理探针与真实下游积压状态脱节引发静默漏报",
                    operator="引入下游独立回执对账守卫拦截假健康信号",
                    sha="sha_h1_a",
                ),
                _make_process_stretch(
                    stretch_id="ST_H1_B",
                    sb_id=sb2,
                    session_id="sess-h1-b",
                    ts="2026-12-05T10:00:00Z",
                    summary="冷链仓储状态码失真并采用独立回执对账",
                    rupture="表层代理探针与真实下游积压状态脱节引发静默漏报",
                    operator="引入下游独立回执对账守卫拦截假健康信号",
                    sha="sha_h1_b",
                ),
            ]
        )

        prep = svc.sleep_prepare(
            {"discover_inspirations": True, "run_phase1": False, "now": "2026-12-08T00:00:00Z"}
        )
        assert prep["stage"] == "stretch_links"
        task = prep["tasks"][0]

        # Forget sb1 before specialist commits!
        _inline_add(
            svc,
            req_id="h1-forget",
            session_id="sess-h1-a",
            text="请忘掉那条海港浮标记录。",
            ts="2026-12-08T01:00:00Z",
            forgets=[sb1],
        )

        comm = svc.sleep_commit(
            {
                "job_id": prep["job_id"],
                "results": [
                    {
                        "task_id": task["task_id"],
                        "output": [
                            {
                                "pair_id": pid,
                                "verdict": "ACCEPT",
                                "confidence": 0.96,
                                "slot_alignment": {},
                                "rationale": "matched before concurrent forget",
                            }
                            for pid in task["pair_ids"]
                        ],
                    }
                ],
            }
        )
        assert comm["ok"] is True
        assert comm["links_created"] == 0
        assert stretch_repo.load_stretch_links() == []
    finally:
        svc.close()


def test_sleep_protocol_auth_boundaries_and_zero_plaintext_audit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Enforce scoped auth, abstract_only 403, invalid job 400, and zero-plaintext audit trail."""
    tok_full = "tok-full-sleep-001"
    tok_ro = "tok-ro-sleep-002"
    tok_abs = "tok-abs-sleep-003"
    secret_marker = "PRIVATE_MEMORY_PLAINTEXT_DO_NOT_AUDIT_9981"

    monkeypatch.delenv("MR_MEM_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("MR_MEM_ADMIN_TOKEN", raising=False)
    monkeypatch.setenv(
        "MR_MEM_SCOPED_TOKENS_JSON",
        json.dumps(
            {
                tok_full: {
                    "principal_id": "svc-sleep-full",
                    "user_ids": ["alice"],
                    "allowed_scopes": ["work:*"],
                    "capabilities": ["memory.read", "memory.write", "memory.sleep"],
                    "read_tier": "full",
                },
                tok_ro: {
                    "principal_id": "svc-sleep-ro",
                    "user_ids": ["alice"],
                    "allowed_scopes": ["work:*"],
                    "capabilities": ["memory.read"],
                    "read_tier": "full",
                },
                tok_abs: {
                    "principal_id": "svc-sleep-abs",
                    "user_ids": ["alice"],
                    "allowed_scopes": ["work:*"],
                    "capabilities": ["memory.read", "memory.sleep"],
                    "read_tier": "abstract_only",
                },
            }
        ),
    )

    data_dir = tmp_path / "sec_srv"
    cfg = RuntimeConfig(
        data_dir=data_dir,
        compiler={"type": "command", "argv": ["true"]},
        host="127.0.0.1",
        port=0,
        engine_mode="truespan_v41",
        tenant_isolation="per_user",
        compile_profile="work",
    )
    server, svc, th, port = _start_server(cfg)
    try:
        # Unauthenticated -> 401
        for route in ("/v1/memory/sleep/prepare", "/v1/memory/sleep/commit"):
            st, _ = _http_req(port, "POST", route, {"user_id": "alice", "scope": "work:a"})
            assert st == 401

        # Read-only & abstract_only -> 403 on both routes
        for bad_tok in (tok_ro, tok_abs):
            for route, body in (
                ("/v1/memory/sleep/prepare", {"user_id": "alice", "scope": "work:a"}),
                (
                    "/v1/memory/sleep/commit",
                    {
                        "user_id": "alice",
                        "scope": "work:a",
                        "job_id": "sleepjob_missing",
                        "results": [],
                    },
                ),
            ):
                st, _ = _http_req(
                    port, "POST", route, body, {"Authorization": f"Bearer {bad_tok}"}
                )
                assert st == 403

        # Full-tier authorized write + prepare + invalid job_id 400
        st, _ = _http_req(
            port,
            "POST",
            "/v1/memory/add",
            {
                "user_id": "alice",
                "scope": "work:a",
                "session_id": "s1",
                "content": f"敏感测试文本 {secret_marker}",
            },
            {"Authorization": f"Bearer {tok_full}"},
        )
        assert st == 200

        st, prep = _http_req(
            port,
            "POST",
            "/v1/memory/sleep/prepare",
            {"user_id": "alice", "scope": "work:a", "discover_inspirations": False},
            {"Authorization": f"Bearer {tok_full}"},
        )
        assert st == 200
        assert prep["stage"] in ("deferred_compile", "done")

        st, err = _http_req(
            port,
            "POST",
            "/v1/memory/sleep/commit",
            {
                "user_id": "alice",
                "scope": "work:a",
                "job_id": "sleepjob_nonexistent",
                "results": [],
            },
            {"Authorization": f"Bearer {tok_full}"},
        )
        assert st == 400
        assert "Unknown" in err["error"]

        # Verify audit ledger chain integrity and zero plaintext/token leakage
        audit_db = data_dir / "audit.sqlite"
        assert audit_db.exists()
        ledger = AuditLedger(audit_db)
        chain_ok, _, _ = ledger.verify_chain()
        assert chain_ok is True
        con = sqlite3.connect(audit_db)
        try:
            rows = con.execute("SELECT event_type, meta_json FROM audit_events;").fetchall()
        finally:
            con.close()
        event_types = {r[0] for r in rows}
        assert "sleep_prepare" in event_types
        dumped = json.dumps(rows, ensure_ascii=False)
        assert secret_marker not in dumped
        assert tok_full not in dumped
        wal_path = Path(str(audit_db) + "-wal")
        raw_bytes = audit_db.read_bytes() + (wal_path.read_bytes() if wal_path.exists() else b"")
        assert secret_marker.encode("utf-8") not in raw_bytes
        assert tok_full.encode("utf-8") not in raw_bytes
    finally:
        _stop_server(server, svc, th)


def test_sleep_protocol_excludes_superseded_and_avoids_stretch_id_domino_eviction(
    tmp_path: Path,
) -> None:
    """Superseded stretches are excluded before Stage 2, and colliding S<k> IDs are reallocated."""
    db_path = tmp_path / "sleep_proto_no_domino.sqlite"
    svc = TrueSpanV41Service(
        sqlite_path=db_path,
        compile_profile="work",
        encode_fn=_enc,
        vector_dim=256,
        add_fallback_mode="deterministic",
        compile_fn=None,
        sleep_llm_fn=None,
    )
    try:
        sb_old = _inline_add(
            svc,
            req_id="dom-1",
            session_id="sess-old",
            text="旧策略：表层心跳返回 200 就认为链路健康，结果静默丢单。",
            ts="2026-12-01T10:00:00Z",
        )["touched_ids"][0]
        # Supersede sb_old with an updates edge so sb_old is non-canonical under H1
        sb_new = svc.add(
            {
                "user_id": "jason",
                "session_id": "sess-new",
                "request_id": "dom-2",
                "messages": [
                    {
                        "role": "user",
                        "timestamp": "2026-12-02T10:00:00Z",
                        "content": "改用下游独立回执对账，替代旧表层心跳策略并修复静默丢单。",
                    }
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "new",
                            "anchors": ["user"],
                            "text": "改用下游独立回执对账，替代旧表层心跳策略并修复静默丢单。",
                            "updates": [sb_old],
                        }
                    ],
                },
            }
        )["touched_ids"][0]
        sb_c = _inline_add(
            svc,
            req_id="dom-3",
            session_id="sess-c",
            text="仓储清点模块同样暴露假绿探针盲区，后续补齐独立回执校验。",
            ts="2026-12-03T10:00:00Z",
        )["touched_ids"][0]

        # Pre-seed an existing stretch occupying stretch_id="S1" for sb_c (so fresh stretch for
        # sb_new built as "S1" would collide if not reassigned!)
        stretch_repo = SQLiteStretchStore(db_path)
        stretch_repo.upsert_stretches(
            [
                _make_process_stretch(
                    stretch_id="S1",
                    sb_id=sb_c,
                    session_id="sess-c",
                    ts="2026-12-03T10:00:00Z",
                    summary="仓储清点假绿探针盲区修复",
                    rupture="表层探针与下游状态脱节",
                    operator="独立回执校验守卫",
                    sha="sha_existing_s1",
                )
            ]
        )

        prep1 = svc.sleep_prepare(
            {"discover_inspirations": True, "run_phase1": False, "now": "2026-12-09T00:00:00Z"}
        )
        assert prep1["stage"] == "stretch_cards"
        t1 = prep1["tasks"][0]
        # Only sb_new should be extracted (sb_old is superseded and excluded; S1 is already taken!)
        assert len(t1["stretch_ids"]) == 1
        allocated_sid = t1["stretch_ids"][0]
        assert allocated_sid != "S1"
        assert sb_new in svc.runtime.store.block_by_id

        comm1 = svc.sleep_commit(
            {
                "job_id": prep1["job_id"],
                "results": [
                    {
                        "task_id": t1["task_id"],
                        "output": [
                            {
                                "stretch_id": allocated_sid,
                                "stretch_summary": "",
                                "arc_type": "SILENT_BLINDSPOT",
                                "operator_tags": ["INDEPENDENT_RECEIPT_AUDIT"],
                                "slot_expectation": "表层心跳反映真实状态",
                                "slot_rupture": "表层心跳与真实消费脱节导致静默漏报",
                                "slot_diagnosis": "下游对账揭穿假健康信号",
                                "slot_operator": "落地独立回执对账守卫",
                            }
                        ],
                    }
                ],
            }
        )
        assert comm1["ok"] is True
        assert comm1["persisted_stretches"] == 1
        # Existing S1 must NOT be evicted — both stretches must coexist!
        all_after = stretch_repo.load_stretches()
        assert len(all_after) == 2
        assert {st.stretch_id for st in all_after} == {"S1", allocated_sid}

        # Next prepare MUST NOT repeat stretch_cards (no domino loop!)
        prep2 = svc.sleep_prepare(
            {"discover_inspirations": True, "run_phase1": False, "now": "2026-12-09T00:00:00Z"}
        )
        assert prep2["stage"] != "stretch_cards"
    finally:
        svc.close()


def test_omitted_ids_under_http_200_never_poison_rejection_ledgers_and_tail_purge_monotonic(
    tmp_path: Path,
) -> None:
    """Verify Review Items 2 & 3a:
    1. Partial HTTP-200 LLM responses omitting a pair_id/cand_id skip without poisoning negative
       ledgers (both `consolidate_sleep_stretches` / `discover_sleep_inspirations` and
       `sleep_commit`).
    2. Default sleep LLM max_tokens is raised to 8192.
    3. Hard-purging the tail `N_max` and reloading from SQLite never reuses `N_max`.
    """
    import inspect

    from mr_mem_aml.truespan.service import _build_single_sleep_llm
    from mr_mem_aml.truespan.stretch import consolidate_sleep_stretches

    # 1) Default sleep max_tokens == 8192

    assert '"8192"' in inspect.getsource(_build_single_sleep_llm)
    fn_none, model_none = _build_single_sleep_llm({}, prefix="MR_MEM_TRUESPAN_SLEEP_LLM_")
    assert fn_none is None and model_none is None

    db_path = tmp_path / "omit_and_tail.sqlite"
    svc = TrueSpanV41Service(
        sqlite_path=db_path,
        compile_profile="work",
        encode_fn=_enc,
        vector_dim=256,
        add_fallback_mode="deterministic",
        compile_fn=None,
        sleep_llm_fn=None,
    )
    try:
        sb1 = _inline_add(
            svc,
            req_id="om-1",
            session_id="sess-om-1",
            text="海港潮汐监测浮标声呐链路探针失真并采用独立回执对账。",
            ts="2026-12-01T10:00:00Z",
        )["touched_ids"][0]
        sb2 = _inline_add(
            svc,
            req_id="om-2",
            session_id="sess-om-2",
            text="冷链仓储温控清算队列状态码失真并采用独立回执对账。",
            ts="2026-12-05T10:00:00Z",
        )["touched_ids"][0]
        sb3 = _inline_add(
            svc,
            req_id="om-3",
            session_id="sess-om-3",
            text="矿井通风传感网关状态探针失真并采用独立回执对账。",
            ts="2026-12-06T10:00:00Z",
        )["touched_ids"][0]
        assert (sb1, sb2, sb3) == ("N1", "N2", "N3")

        stretch_repo = SQLiteStretchStore(db_path)
        stretches = [
            _make_process_stretch(
                stretch_id="ST_OM1",
                sb_id=sb1,
                session_id="sess-om-1",
                ts="2026-12-01T10:00:00Z",
                summary="海港浮标探针失真并采用独立回执对账",
                rupture="表层代理探针与真实下游积压状态脱节引发静默漏报",
                operator="引入下游独立回执对账守卫拦截假健康信号",
                sha="sha_om_1",
            ),
            _make_process_stretch(
                stretch_id="ST_OM2",
                sb_id=sb2,
                session_id="sess-om-2",
                ts="2026-12-05T10:00:00Z",
                summary="冷链仓储状态码失真并采用独立回执对账",
                rupture="表层代理探针与真实下游积压状态脱节引发静默漏报",
                operator="引入下游独立回执对账守卫拦截假健康信号",
                sha="sha_om_2",
            ),
            _make_process_stretch(
                stretch_id="ST_OM3",
                sb_id=sb3,
                session_id="sess-om-3",
                ts="2026-12-06T10:00:00Z",
                summary="矿井通风探针失真并采用独立回执对账",
                rupture="表层代理探针与真实下游积压状态脱节引发静默漏报",
                operator="引入下游独立回执对账守卫拦截假健康信号",
                sha="sha_om_3",
            ),
        ]
        stretch_repo.upsert_stretches(stretches)

        # Simulated HTTP 200 truncated response: returns verdict ONLY for P1, omitting P2/P3
        res_trunc = consolidate_sleep_stretches(
            svc.runtime.store,
            stretches,
            _enc,
            llm_fn=lambda _p: json.dumps(
                [
                    {
                        "pair_id": "P1",
                        "verdict": "ACCEPT",
                        "confidence": 0.9,
                        "slot_alignment": {},
                        "rationale": "valid analogy",
                    }
                ]
            ),
            stretch_repo=None,
        )
        assert len(res_trunc["new_links"]) == 1
        assert res_trunc["omitted_pairs"] >= 1
        assert res_trunc["new_rejected"] == []

        # Same zero-poisoning check through sleep_protocol.sleep_commit (partial verdicts)
        prep = svc.sleep_prepare(
            {"discover_inspirations": True, "run_phase1": False, "now": "2026-12-09T00:00:00Z"}
        )
        assert prep["stage"] == "stretch_links"
        t_sl = prep["tasks"][0]
        assert len(t_sl["pair_ids"]) >= 2
        only_first = t_sl["pair_ids"][0]
        comm = svc.sleep_commit(
            {
                "job_id": prep["job_id"],
                "results": [
                    {
                        "task_id": t_sl["task_id"],
                        "output": [
                            {
                                "pair_id": only_first,
                                "verdict": "ACCEPT",
                                "confidence": 0.91,
                                "slot_alignment": {},
                                "rationale": "only first pair emitted before truncation",
                            }
                        ],
                    }
                ],
            }
        )
        assert comm["ok"] is True
        assert comm["links_created"] == 1
        assert comm["pairs_omitted"] == len(t_sl["pair_ids"]) - 1
        assert comm["pairs_rejected"] == 0
        assert stretch_repo.load_rejected_pair_shas() == set()

        # 3) Tail purge of N3 + reload from SQLite MUST allocate N4 (never reuse N3)
        svc.purge({"user_id": "jason", "session_id": "sess-om-3"})
        assert "N3" not in svc.runtime.store.block_by_id
    finally:
        svc.close()

    svc2 = TrueSpanV41Service(
        sqlite_path=db_path,
        compile_profile="work",
        encode_fn=_enc,
        vector_dim=256,
        add_fallback_mode="deterministic",
        compile_fn=None,
        sleep_llm_fn=None,
    )
    try:
        r_after = _inline_add(
            svc2,
            req_id="om-4",
            session_id="sess-om-4",
            text="重启后新增条目，不得复用已删除的尾部编号 N3。",
            ts="2026-12-10T10:00:00Z",
        )
        assert r_after["touched_ids"] == ["N4"]
    finally:
        svc2.close()


def test_fallback_cards_excluded_from_analogy_frontier_not_starved_and_reextracted(
    tmp_path: Path,
) -> None:
    """Verify historical discovery root-cause fixes:
    1. Deterministic placeholder fallback cards are excluded from Lane 1 SURFACE2_ANALOGY
       and SURFACE3_RECURRENCE_UPGRADE (no cos=1.0 boilerplate hijack).
    2. `_select_frontier` skips `skip_shas` BEFORE applying `cap` (zero frontier starvation).
    3. `sleep_prepare` queues stored fallback cards for LLM re-extraction while preserving
       `stretch_id`/`stretch_sha256`, then triggers Stage 3 once upgraded.
    """
    from mr_mem_aml.truespan.stretch import (
        _deterministic_fallback_card,
        is_deterministic_fallback_card,
        prescreen_stretch_pairs,
    )

    db_path = tmp_path / "fallback_and_frontier.sqlite"
    svc = TrueSpanV41Service(
        sqlite_path=db_path,
        compile_profile="work",
        encode_fn=_enc,
        vector_dim=256,
        add_fallback_mode="deterministic",
        compile_fn=None,
        sleep_llm_fn=None,
    )
    try:
        sb_ids = []
        topics = [
            "海港浮标声呐链路探针失真导致静默漏报，后来改用独立回执对账修好。",
            "冷链温控清算队列状态码假绿引发静默丢单，最终加了下游独立回执核验。",
            "矿井通风传感网关假绿探针静默丢数据，采用独立回执对账修补门禁。",
            "机场行李分拣扫码探针漏报阻塞，引入独立回执对账拦截假健康。",
        ]
        for idx, txt in enumerate(topics, start=1):
            sb_ids.append(
                _inline_add(
                    svc,
                    req_id=f"fb-{idx}",
                    session_id=f"sess-fb-{idx}",
                    text=txt,
                    ts=f"2026-12-0{idx}T10:00:00Z",
                )["touched_ids"][0]
            )

        # Build 2 real cards + 2 legacy deterministic fallback placeholder cards
        st_real_1 = _make_process_stretch(
            stretch_id="ST_REAL_1",
            sb_id=sb_ids[0],
            session_id="sess-fb-1",
            ts="2026-12-01T10:00:00Z",
            summary="海港浮标探针失真采用独立回执对账",
            rupture="表层代理探针与真实下游积压状态脱节引发静默漏报",
            operator="引入下游独立回执对账守卫拦截假健康信号",
            sha="sha_real_1",
        )
        st_real_2 = _make_process_stretch(
            stretch_id="ST_REAL_2",
            sb_id=sb_ids[1],
            session_id="sess-fb-2",
            ts="2026-12-02T10:00:00Z",
            summary="冷链仓储队列假绿采用独立回执核验",
            rupture="表层代理探针与真实下游积压状态脱节引发静默漏报",
            operator="引入下游独立回执对账守卫拦截假健康信号",
            sha="sha_real_2",
        )
        st_fb_1 = _make_process_stretch(
            stretch_id="ST_FB_1",
            sb_id=sb_ids[2],
            session_id="sess-fb-3",
            ts="2026-12-03T10:00:00Z",
            summary="矿井通风探针排查",
            rupture="x",
            operator="y",
            sha="sha_fb_1",
        )
        st_fb_2 = _make_process_stretch(
            stretch_id="ST_FB_2",
            sb_id=sb_ids[3],
            session_id="sess-fb-4",
            ts="2026-12-04T10:00:00Z",
            summary="机场分拣探针排查",
            rupture="x",
            operator="y",
            sha="sha_fb_2",
        )
        for st_fb in (st_fb_1, st_fb_2):
            c_fb = _deterministic_fallback_card(svc.runtime.store, st_fb, [])
            st_fb.arc_type = c_fb.arc_type
            st_fb.operator_tags = list(c_fb.operator_tags)
            st_fb.slot_expectation = c_fb.slot_expectation
            st_fb.slot_rupture = c_fb.slot_rupture
            st_fb.slot_diagnosis = c_fb.slot_diagnosis
            st_fb.slot_operator = c_fb.slot_operator
            assert is_deterministic_fallback_card(st_fb) is True
        assert is_deterministic_fallback_card(st_real_1) is False

        # 1) Fallback cards MUST NOT enter Lane 1 SURFACE2_ANALOGY
        cands, stats = prescreen_stretch_pairs(
            svc.runtime.store,
            [st_real_1, st_real_2, st_fb_1, st_fb_2],
            _enc,
            rupture_min_cos=-1.0,
            operator_min_cos=-1.0,
        )
        assert stats["fallback_excluded_from_analogy"] == 2
        analogy_pairs = [
            (c["stretch_a"].stretch_id, c["stretch_b"].stretch_id)
            for c in cands
            if c["link_kind"] == "SURFACE2_ANALOGY"
        ]
        assert analogy_pairs == [("ST_REAL_1", "ST_REAL_2")]

        # 2) Frontier starvation test: with 3 real stretches -> 3 pairs; cap=1; rejecting pair #1
        # MUST let pair #2 enter the frontier on the next call!
        st_real_3 = _make_process_stretch(
            stretch_id="ST_REAL_3",
            sb_id=sb_ids[2],
            session_id="sess-fb-3",
            ts="2026-12-03T10:00:00Z",
            summary="矿井通风传感网关假绿探针静默丢数据采用独立回执对账",
            rupture="表层代理探针与真实下游积压状态脱节引发静默漏报",
            operator="引入下游独立回执对账守卫拦截假健康信号",
            sha="sha_real_3",
        )
        c1, st1 = prescreen_stretch_pairs(
            svc.runtime.store,
            [st_real_1, st_real_2, st_real_3],
            _enc,
            max_analogy_pairs=1,
            max_total_pairs=1,
            rupture_min_cos=-1.0,
            operator_min_cos=-1.0,
        )
        assert len(c1) == 1
        assert st1["remaining_analogy_unscreened"] >= 1
        c2, _ = prescreen_stretch_pairs(
            svc.runtime.store,
            [st_real_1, st_real_2, st_real_3],
            _enc,
            rejected_pair_shas={c1[0]["pair_sha256"]},
            max_analogy_pairs=1,
            max_total_pairs=1,
            rupture_min_cos=-1.0,
            operator_min_cos=-1.0,
        )
        assert len(c2) == 1
        assert c2[0]["pair_sha256"] != c1[0]["pair_sha256"]

        # 3) sleep_prepare queues stored fallback cards for re-extraction preserving stretch_id
        stretch_repo = SQLiteStretchStore(db_path)
        stretch_repo.upsert_stretches([st_real_1, st_real_2, st_fb_1, st_fb_2])
        svc.get_inspiration_store().set_stretch_consolidation_watermark_sb_ids(
            sb_ids, now="2026-12-05T00:00:00Z"
        )
        prep = svc.sleep_prepare(
            {"discover_inspirations": True, "run_phase1": False, "now": "2026-12-09T00:00:00Z"}
        )
        assert prep["stage"] == "stretch_cards"
        assert prep["fallback_cards_pending"] == 2
        assert set(prep["tasks"][0]["stretch_ids"]) == {"ST_FB_1", "ST_FB_2"}
    finally:
        svc.close()
