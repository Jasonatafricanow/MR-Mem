"""Comprehensive unit & integration tests for MR-Mem native TrueSpan session_search."""

from __future__ import annotations

import io
import json
import re
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from mr_mem.mcp_server import (
    MrMemMcpServer,
    _TrueSpanV41EmbeddedBackend,
    _TrueSpanV41RemoteBackend,
)
from mr_mem_aml.config import RuntimeConfig
from mr_mem_aml.server import build_truespan_v41_server
from mr_mem_aml.truespan.security import ForbiddenRequest, InvalidRequest
from mr_mem_aml.truespan.service import TrueSpanV41Service
from mr_mem_aml.truespan.tenant_pool import TenantTrueSpanPool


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


def _run_mcp(server: MrMemMcpServer, msgs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    stdin = io.StringIO("\n".join(json.dumps(m, ensure_ascii=False) for m in msgs) + "\n")
    stdout = io.StringIO()
    assert server.serve_stdio(stdin, stdout) == 0
    return [json.loads(line) for line in stdout.getvalue().splitlines() if line.strip()]


def test_session_search_recalls_noop_and_orphan_spans_across_modes_and_merges_context(
    tmp_path: Path,
) -> None:
    """Warm details in is_noop=1 and unbound orphan spans are recalled via literal/hybrid/regex."""
    svc = TrueSpanV41Service(
        sqlite_path=tmp_path / "warm_recall.sqlite",
        compile_profile="work",
    )
    try:
        # Turn 1-2: compiled as NOOP (daily status check with exact CLI flag)
        r1 = svc.add(
            {
                "request_id": "req-noop-1",
                "session_id": "sess_ops",
                "messages": [
                    {
                        "role": "user",
                        "speaker": "User",
                        "timestamp": "2026-10-01T08:00:00Z",
                        "content": (
                            "顺手跑一下 rg --max-columns 300 --max-filesize 2M 检查一下日志。"
                        ),
                    },
                    {
                        "role": "assistant",
                        "speaker": "Assistant",
                        "timestamp": "2026-10-01T08:00:10Z",
                        "content": "全部绿灯，没发现 ERR_WAL_LOCK_904 异常。",
                    },
                ],
                "inline_proposal": {"v": 1, "items": [{"action": "noop"}]},
            }
        )
        assert r1["status"] == "committed"
        assert len(svc.runtime.store.noop_span_ids) >= 2

        # Turn 3-4: compiler marks M4.1 -> SKIP so M4.1 stays an UNBOUND ORPHAN
        # (is_noop=0, not bound to any active SB).
        r2 = svc.add(
            {
                "request_id": "req-orphan-2",
                "session_id": "sess_ops",
                "messages": [
                    {
                        "role": "user",
                        "speaker": "User",
                        "timestamp": "2026-10-01T08:05:00Z",
                        "content": "确认备份目录切换到冷备卷。",
                    },
                    {
                        "role": "assistant",
                        "speaker": "Assistant",
                        "timestamp": "2026-10-01T08:05:15Z",
                        "content": (
                            "已确认；顺便提一句，刚才临时测试用的命令参数是 "
                            "--wal-sync-timeout=1750ms 和端口 19482，口头备注叫蓝鲸暗号。"
                        ),
                    },
                ],
                "raw_compiler_output": (
                    "ANALYSIS:\n"
                    "M3.1 -> B1 | confirm backup volume switch\n"
                    "M4.1 -> SKIP | ephemeral side note left unbound\n\n"
                    "JSON:\n"
                    '[{"id":"B1","text":"正式确认将生产备份目录切换到冷备卷方案",'
                    '"standing":false,"facets":[],"after":[],"updates":[],'
                    '"forgets":[],"contradicts":[]}]'
                ),
            }
        )
        assert r2["status"] == "committed"

        # Verify assistant span from turn 4 is NOT bound by any active SB and NOT noop
        # (detach if auto-closed by close_orphan_assistant_evidence).
        for blk in svc.runtime.store.blocks:
            blk.spans = [sid for sid in blk.spans if sid != "M4.1"]
        bound_sids = {
            sid
            for blk in svc.runtime.store.blocks
            if blk.lifecycle == "active"
            for sid in blk.spans
        }
        orphan_asst_spans = [
            sp
            for sp in svc.runtime.store.spans
            if "1750ms" in sp.full_text
            and sp.span_id not in bound_sids
            and sp.span_id not in svc.runtime.store.noop_span_ids
        ]
        assert len(orphan_asst_spans) == 1

        # Turn 5-6: adjacent follow-up turn to verify ±context_turns expansion and interval merging
        svc.add(
            {
                "request_id": "req-tail-3",
                "session_id": "sess_ops",
                "messages": [
                    {
                        "role": "user",
                        "speaker": "User",
                        "timestamp": "2026-10-01T08:10:00Z",
                        "content": "好，蓝鲸暗号那条先放着，等会儿复核。",
                    },
                    {
                        "role": "assistant",
                        "speaker": "Assistant",
                        "timestamp": "2026-10-01T08:10:10Z",
                        "content": "收到，蓝鲸暗号和冷备复核项都在这里。",
                    },
                ],
                "inline_proposal": {"v": 1, "items": [{"action": "noop"}]},
            }
        )

        # 1) Literal match on NOOP span + ±1 context turns pulls matching assistant reply
        res_lit = svc.session_search(
            {
                "query": "--max-columns 300",
                "match_mode": "literal",
                "context_turns": 1,
            }
        )
        assert res_lit["mode"] == "query"
        assert res_lit["total_hits"] >= 1
        assert len(res_lit["windows"]) == 1
        win = res_lit["windows"][0]
        assert win["session_id"] == "sess_ops"
        assert win["msg_range"] == ["M1", "M2"]
        assert any("--max-columns 300" in t["text"] for t in win["turns"])
        assert any("ERR_WAL_LOCK_904" in t["text"] for t in win["turns"])

        # 2) Regex match on unbound orphan assistant span with context_turns=1 pulls user question
        res_re = svc.session_search(
            {
                "query": r"--wal-sync-timeout=\d+ms",
                "match_mode": "regex",
                "context_turns": 1,
            }
        )
        assert len(res_re["windows"]) == 1
        turns_re = res_re["windows"][0]["turns"]
        assert [t["msg_id"] for t in turns_re] == ["M3", "M4", "M5"]
        assert any("1750ms" in t["text"] for t in turns_re)

        # 3) Hybrid match hitting M4, M5, M6 merges overlapping ±1 intervals into ONE window
        res_hyb = svc.session_search(
            {
                "query": "蓝鲸暗号",
                "match_mode": "hybrid",
                "context_turns": 1,
            }
        )
        assert len(res_hyb["windows"]) == 1
        msg_ids = [t["msg_id"] for t in res_hyb["windows"][0]["turns"]]
        assert len(msg_ids) == len(set(msg_ids))
        assert "M4" in msg_ids and "M5" in msg_ids and "M6" in msg_ids

        # 4) roles filter restricts returned turns
        res_user_only = svc.session_search(
            {
                "query": "蓝鲸暗号",
                "match_mode": "literal",
                "roles": ["user"],
                "context_turns": 1,
            }
        )
        assert all(
            t["role"] == "user"
            for w in res_user_only["windows"]
            for t in w["turns"]
        )

        # 5) Regex complexity guard rejects ReDoS nested quantifiers and lookarounds
        for bad_regex in (
            r"(a+)+$",
            r"([a-z]+\s*)+",
            r"(foo|foobar)+",
            r"(?=secret)foo",
            r"(abc)\1",
            r"a{1,500}",
            "a" * 300,
        ):
            with pytest.raises(InvalidRequest):
                svc.session_search({"query": bad_regex, "match_mode": "regex"})
    finally:
        svc.close()


def test_session_search_sealed_zero_leak_colocated_redaction_and_as_of_enforcement(
    tmp_path: Path,
) -> None:
    """Sealed spans are 0% visible even via ±context_turns; co-located siblings mask [REDACTED]."""
    svc = TrueSpanV41Service(
        sqlite_path=tmp_path / "security_redlines.sqlite",
        compile_profile="work",
    )
    try:
        # Turn 1-2: innocent turn immediately before a turn that will be forgotten
        svc.add(
            {
                "request_id": "turn-before",
                "session_id": "s_sec",
                "messages": [
                    {
                        "role": "user",
                        "speaker": "User",
                        "timestamp": "2026-10-01T09:00:00Z",
                        "content": "今天上午先核对前置锚点 ALPHA_ANCHOR。",
                    },
                    {
                        "role": "assistant",
                        "speaker": "Assistant",
                        "timestamp": "2026-10-01T09:00:05Z",
                        "content": "好的，前置锚点 ALPHA_ANCHOR 已记录。",
                    },
                ],
                "inline_proposal": {"v": 1, "items": [{"action": "noop"}]},
            }
        )

        # Turn 3-4: pure secret turn that will be completely forgotten (is_sealed=1)
        r_secret = svc.add(
            {
                "request_id": "turn-secret",
                "session_id": "s_sec",
                "messages": [
                    {
                        "role": "user",
                        "speaker": "User",
                        "timestamp": "2026-10-01T09:05:00Z",
                        "content": "临时记下机密口令 PHANTOM_VAULT_991。",
                    },
                    {
                        "role": "assistant",
                        "speaker": "Assistant",
                        "timestamp": "2026-10-01T09:05:05Z",
                        "content": "已暂存机密口令 PHANTOM_VAULT_991。",
                    },
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "new",
                            "anchors": ["user", "assistant"],
                            "text": "临时记录机密口令 PHANTOM_VAULT_991",
                        }
                    ],
                },
            }
        )
        secret_gid = r_secret["touched_ids"][0]

        # Turn 5-6: co-located dual entity turn (one will be forgotten, sibling stays active)
        r_coloc = svc.add(
            {
                "request_id": "turn-coloc",
                "session_id": "s_sec",
                "messages": [
                    {
                        "role": "user",
                        "speaker": "User",
                        "timestamp": "2026-10-01T09:10:00Z",
                        "content": "临时记录两条：备用小区叫翠竹苑东区，保留活动口号叫疾风计划。",
                    },
                    {
                        "role": "assistant",
                        "speaker": "Assistant",
                        "timestamp": "2026-10-01T09:10:05Z",
                        "content": "已记下翠竹苑东区与疾风计划。",
                    },
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "new",
                            "anchors": ["user"],
                            "text": "备用租房小区备忘临时记录为翠竹苑东区",
                        },
                        {
                            "action": "new",
                            "anchors": ["user", "assistant"],
                            "text": "保留活动口号备忘正式记录为疾风计划",
                        },
                    ],
                },
            }
        )
        assert r_coloc["admission_path"] == "body_inline_zero_llm"
        assert len(r_coloc["touched_ids"]) == 2
        coloc_forget_gid = r_coloc["touched_ids"][0]

        # Turn 7-8: future turn after as_of boundary
        svc.add(
            {
                "request_id": "turn-future",
                "session_id": "s_sec",
                "messages": [
                    {
                        "role": "user",
                        "speaker": "User",
                        "timestamp": "2026-10-05T12:00:00Z",
                        "content": "未来的锚点 FUTURE_MARKER_777 也跟 ALPHA_ANCHOR 相关。",
                    },
                    {
                        "role": "assistant",
                        "speaker": "Assistant",
                        "timestamp": "2026-10-05T12:00:05Z",
                        "content": "收到 FUTURE_MARKER_777。",
                    },
                ],
                "inline_proposal": {"v": 1, "items": [{"action": "noop"}]},
            }
        )

        # Forget both secret_gid and coloc_forget_gid
        svc.add(
            {
                "request_id": "turn-forget",
                "session_id": "s_fgt",
                "messages": [
                    {
                        "role": "user",
                        "speaker": "User",
                        "timestamp": "2026-10-02T10:00:00Z",
                        "content": "彻底忘掉机密口令 PHANTOM_VAULT_991 和备用小区翠竹苑东区。",
                    },
                    {
                        "role": "assistant",
                        "speaker": "Assistant",
                        "timestamp": "2026-10-02T10:00:05Z",
                        "content": "好的，已彻底删除遗忘。",
                    },
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "forgets",
                            "anchors": ["user"],
                            "forgets": [secret_gid, coloc_forget_gid],
                            "text": "按指令彻底遗忘机密口令与备用小区记录",
                        }
                    ],
                },
            }
        )

        # 1) Direct search for sealed secret returns 0 hits in all 3 match modes
        for mode in ("literal", "hybrid", "regex"):
            res = svc.session_search({"query": "PHANTOM_VAULT_991", "match_mode": mode})
            assert res["windows"] == []
            assert res["total_hits"] == 0

        # 2) Direct search for forgotten co-located phrase yields 0 hits (no existence oracle)
        for mode in ("literal", "hybrid", "regex"):
            res_col_fgt = svc.session_search({"query": "翠竹苑东区", "match_mode": mode})
            assert res_col_fgt["windows"] == []

        # 3) Neighbor expansion (±3 turns) around ALPHA_ANCHOR must NEVER leak sealed text
        #    and must redact 翠竹苑东区 in co-located turn while keeping 疾风计划 intact!
        res_ctx = svc.session_search(
            {
                "query": "ALPHA_ANCHOR",
                "match_mode": "literal",
                "session_id": "s_sec",
                "context_turns": 3,
            }
        )
        all_txt = "\n".join(t["text"] for w in res_ctx["windows"] for t in w["turns"])
        assert "ALPHA_ANCHOR" in all_txt
        assert "PHANTOM_VAULT_991" not in all_txt
        assert "翠竹苑东区" not in all_txt
        assert "疾风计划" in all_txt
        assert "[REDACTED]" in all_txt

        # 4) Coordinate replay over entire s_sec also leaks 0 sealed text and applies [REDACTED]
        res_all = svc.session_search({"session_id": "s_sec"})
        all_replay = "\n".join(t["text"] for w in res_all["windows"] for t in w["turns"])
        assert "PHANTOM_VAULT_991" not in all_replay
        assert "翠竹苑东区" not in all_replay
        assert "疾风计划" in all_replay
        assert "[REDACTED]" in all_replay

        # 5) as_of cutoff strictly hides future turns (2026-10-05) across all modes
        res_asof = svc.session_search(
            {
                "query": "FUTURE_MARKER_777",
                "as_of": "2026-10-02T00:00:00Z",
            }
        )
        assert res_asof["windows"] == []

        res_recent_asof = svc.session_search(
            {
                "session_id": "s_sec",
                "recent_turns": 10,
                "as_of": "2026-10-02T00:00:00Z",
            }
        )
        recent_txt = "\n".join(t["text"] for w in res_recent_asof["windows"] for t in w["turns"])
        assert "FUTURE_MARKER_777" not in recent_txt
        assert "PHANTOM_VAULT_991" not in recent_txt
        assert "疾风计划" in recent_txt
    finally:
        svc.close()


def test_session_search_compacted_window_reconstruction_recent_turns_and_max_chars(
    tmp_path: Path,
) -> None:
    """Reconstruct exact [COMPACTED_SPAN_WINDOW] coordinates verbatim and enforce max_chars."""
    svc = TrueSpanV41Service(
        sqlite_path=tmp_path / "compacted_coords.sqlite",
        compile_profile="work",
    )
    try:
        for i in range(1, 5):
            svc.add(
                {
                    "request_id": f"comp-turn-{i}",
                    "session_id": "sess_c1",
                    "messages": [
                        {
                            "role": "user",
                            "speaker": "User",
                            "timestamp": f"2026-11-01T10:0{i}:00Z",
                            "content": f"第{i}轮原话：执行脚本 step_{i}.py --batch={i * 100}",
                        },
                        {
                            "role": "assistant",
                            "speaker": "Assistant",
                            "timestamp": f"2026-11-01T10:0{i}:30Z",
                            "content": f"第{i}轮确认：step_{i}.py --batch={i * 100} 完成。",
                        },
                    ],
                    "inline_proposal": {"v": 1, "items": [{"action": "noop"}]},
                }
            )

        # Parse coordinates directly from a [COMPACTED_SPAN_WINDOW ...] header
        header = (
            '[COMPACTED_SPAN_WINDOW session="sess_c1" '
            'time="2026-11-01T10:01:00Z..2026-11-01T10:02:30Z" msg_range="M1..M4"]'
        )
        m = re.search(
            r'session="([^"]+)"\s+time="([^"]+)\.\.([^"]+)"\s+msg_range="([^"]+)\.\.([^"]+)"',
            header,
        )
        assert m is not None
        sess_id, t_from, t_to, msg_from, msg_to = m.groups()

        res_coord = svc.session_search(
            {
                "session_id": sess_id,
                "time_from": t_from,
                "time_to": t_to,
                "msg_from": msg_from,
                "msg_to": msg_to,
            }
        )
        assert res_coord["mode"] == "coordinate_window"
        assert res_coord["truncated"] is False
        assert len(res_coord["windows"]) == 1
        win = res_coord["windows"][0]
        assert win["session_id"] == "sess_c1"
        assert win["msg_range"] == ["M1", "M4"]
        assert [t["msg_id"] for t in win["turns"]] == ["M1", "M2", "M3", "M4"]
        assert "--batch=100" in win["turns"][0]["text"]
        assert "--batch=200" in win["turns"][3]["text"]

        # Warm-tail recent_turns returns latest 3 turns in ascending chronological order
        res_recent = svc.session_search({"session_id": "sess_c1", "recent_turns": 3})
        assert res_recent["mode"] == "recent_turns"
        assert len(res_recent["windows"]) == 1
        assert [t["msg_id"] for t in res_recent["windows"][0]["turns"]] == ["M6", "M7", "M8"]

        # max_chars budget enforces truncation and marks truncated=True
        res_trunc = svc.session_search({"session_id": "sess_c1", "max_chars": 200})
        assert res_trunc["truncated"] is True
        total_chars = sum(
            len(t["text"]) for w in res_trunc["windows"] for t in w["turns"]
        )
        assert total_chars <= 200
    finally:
        svc.close()


def test_session_search_abstract_only_403_scoped_auth_per_user_and_mcp_dual_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify HTTP 403 on abstract_only & IDOR, per-user isolation, and MCP embedded+HTTP."""
    scoped_tokens = {
        "tok-alice-full": {
            "principal_id": "alice_full",
            "user_ids": ["alice"],
            "allowed_scopes": ["*"],
            "capabilities": ["memory.read", "memory.write"],
            "read_tier": "full",
        },
        "tok-alice-abstract": {
            "principal_id": "alice_public",
            "user_ids": ["alice"],
            "allowed_scopes": ["*"],
            "capabilities": ["memory.read"],
            "read_tier": "abstract_only",
        },
        "tok-bob-full": {
            "principal_id": "bob_full",
            "user_ids": ["bob"],
            "allowed_scopes": ["*"],
            "capabilities": ["memory.read", "memory.write"],
            "read_tier": "full",
        },
    }
    monkeypatch.setenv("MR_MEM_SCOPED_TOKENS_JSON", json.dumps(scoped_tokens))

    pool = TenantTrueSpanPool(
        data_dir=tmp_path / "pool_data",
        tenant_isolation="per_user",
    )
    cfg = RuntimeConfig(
        data_dir=tmp_path / "pool_data",
        compiler={"type": "command", "argv": ["true"]},
        host="127.0.0.1",
        port=0,
        engine_mode="truespan_v41",
        tenant_isolation="per_user",
        scoped_tokens_env="MR_MEM_SCOPED_TOKENS_JSON",
    )
    server, _ = build_truespan_v41_server(cfg, service=pool)
    port = server.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        # Direct service-level abstract_only raises ForbiddenRequest (PermissionError)
        with pytest.raises(ForbiddenRequest):
            pool.session_search(
                {"user_id": "alice", "query": "test"},
                enforced_read_tier="abstract_only",
            )
        with pytest.raises(PermissionError):
            pool.session_search(
                {"user_id": "alice", "query": "test", "disallow_raw_spans": True},
            )

        # Seed Alice's unsealed noop span over HTTP
        st_add, _ = _http_req(
            port,
            "POST",
            "/v1/memory/add",
            {
                "user_id": "alice",
                "session_id": "alice_s1",
                "messages": [
                    {
                        "role": "user",
                        "timestamp": "2026-12-01T09:00:00Z",
                        "content": "运行诊断命令 diag_check --strict-wal=true。",
                    },
                    {
                        "role": "assistant",
                        "timestamp": "2026-12-01T09:00:05Z",
                        "content": "diag_check --strict-wal=true 执行通过。",
                    },
                ],
                "inline_proposal": {"v": 1, "items": [{"action": "noop"}]},
            },
            headers={"Authorization": "Bearer tok-alice-full"},
        )
        assert st_add == 200

        # 1) abstract_only token MUST be denied with HTTP 403
        st_abs, body_abs = _http_req(
            port,
            "POST",
            "/v1/memory/session_search",
            {"user_id": "alice", "query": "--strict-wal=true", "match_mode": "literal"},
            headers={"Authorization": "Bearer tok-alice-abstract"},
        )
        assert st_abs == 403
        assert "abstract_only" in body_abs["error"]

        # 2) Cross-tenant IDOR (Bob querying Alice) MUST be denied with HTTP 403
        st_idor, _ = _http_req(
            port,
            "POST",
            "/v1/memory/session_search",
            {"user_id": "alice", "query": "--strict-wal=true"},
            headers={"Authorization": "Bearer tok-bob-full"},
        )
        assert st_idor == 403

        # 3) Bob querying his own nonexistent tenant returns empty without creating SQLite
        st_bob_empty, body_bob = _http_req(
            port,
            "POST",
            "/v1/memory/session_search",
            {"user_id": "bob", "query": "--strict-wal=true"},
            headers={"Authorization": "Bearer tok-bob-full"},
        )
        assert st_bob_empty == 200
        assert body_bob["windows"] == []

        # 4) Alice full token gets exact verbatim hit
        st_ok, body_ok = _http_req(
            port,
            "POST",
            "/v1/memory/session_search",
            {"user_id": "alice", "query": "--strict-wal=true", "match_mode": "literal"},
            headers={"Authorization": "Bearer tok-alice-full"},
        )
        assert st_ok == 200
        assert len(body_ok["windows"]) == 1
        assert "--strict-wal=true" in body_ok["windows"][0]["turns"][0]["text"]

        # 5) Remote HTTP MCP server exposes memory_session_search with required description & works
        monkeypatch.setenv("TEST_MCP_ALICE_TOK", "tok-alice-full")
        remote_mcp = MrMemMcpServer(
            _TrueSpanV41RemoteBackend(url=base_url, token_env="TEST_MCP_ALICE_TOK"),
            user_id="alice",
        )
        rem_replies = _run_mcp(
            remote_mcp,
            [
                {"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {
                        "name": "memory_session_search",
                        "arguments": {
                            "query": "--strict-wal=true",
                            "match_mode": "literal",
                            "context_turns": 1,
                        },
                    },
                },
            ],
        )
        tools_by_name = {t["name"]: t for t in rem_replies[0]["result"]["tools"]}
        assert "memory_session_search" in tools_by_name
        ss_desc = tools_by_name["memory_session_search"]["description"]
        assert "无需外部宿主另备本地会话搜索" in ss_desc
        assert rem_replies[1]["result"]["isError"] is False
        rem_body = json.loads(rem_replies[1]["result"]["content"][0]["text"])
        assert len(rem_body["windows"]) == 1
        assert "--strict-wal=true" in rem_body["windows"][0]["turns"][0]["text"]

        # Audit ledger integrity check
        assert pool.audit is not None
        chain_ok, entries, err = pool.audit.verify_chain()
        assert chain_ok is True, err
        assert entries >= 4
    finally:
        server.shutdown()
        server.server_close()
        pool.close()
        th.join(5)

    # 6) Embedded MCP mode roundtrip for memory_session_search
    emb_backend = _TrueSpanV41EmbeddedBackend(
        sqlite_path=str(tmp_path / "mcp_embedded_ss.sqlite"),
        compile_profile="work",
    )
    emb_mcp = MrMemMcpServer(emb_backend, user_id="u_emb")
    emb_replies = _run_mcp(
        emb_mcp,
        [
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "memory_add",
                    "arguments": {
                        "session_id": "emb_s1",
                        "messages": [
                            {
                                "role": "user",
                                "timestamp": "2026-12-02T11:00:00Z",
                                "content": "记录一下嵌入模式参数 --embed-batch=64。",
                            },
                            {
                                "role": "assistant",
                                "timestamp": "2026-12-02T11:00:05Z",
                                "content": "已收到 --embed-batch=64。",
                            },
                        ],
                    },
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "memory_session_search",
                    "arguments": {
                        "query": "--embed-batch=64",
                        "match_mode": "literal",
                        "session_id": "emb_s1",
                    },
                },
            },
        ],
    )
    assert emb_replies[0]["result"]["isError"] is False
    assert emb_replies[1]["result"]["isError"] is False
    emb_ss = json.loads(emb_replies[1]["result"]["content"][0]["text"])
    assert len(emb_ss["windows"]) == 1
    assert "--embed-batch=64" in emb_ss["windows"][0]["turns"][0]["text"]
