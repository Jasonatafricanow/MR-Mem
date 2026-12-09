"""Offline tests for /v1/export/{memories,segments,evidence}."""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import urllib.error
import urllib.request
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from mr_mem_aml.compiler import SemanticCompiler
from mr_mem_aml.config import RuntimeConfig, tenant_data_dir
from mr_mem_aml.runtime import MemoryRuntime
from mr_mem_aml.server import RuntimeHost, build_server
from mr_mem_aml.source_store import user_scope

_NEW = re.compile(r"\nNEW[:：]\n")
_SBS = re.compile(r"\nSBS[:：]\n")
_MESSAGE = re.compile(r"^\[M(\d+)[^\]]*?\s(\S+)\] ?(.*)$")


class _StubCompiler:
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
        sbs = [
            {
                "turns": f"M{m.group(1)}",
                "text": m.group(3),
                "when": "before",
                "status": "confirmed",
                "standing": False,
            }
            for m in messages
        ]
        return "JSON:\n" + json.dumps(sbs) + f"\nSTOP: M{messages[-1].group(1)}"


@contextmanager
def _run_server(config: RuntimeConfig):
    host = RuntimeHost(
        lambda cfg=config: MemoryRuntime(cfg, compiler=SemanticCompiler(_StubCompiler())),
        config=config,
    )
    server = build_server(config, host)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def post(route: str, payload: dict, *, token: str | None = None, headers: dict | None = None):
        hdrs = {"Content-Type": "application/json"}
        if token:
            hdrs["Authorization"] = f"Bearer {token}"
        if headers:
            hdrs.update(headers)
        req = urllib.request.Request(
            base + route,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=hdrs,
            method="POST",
        )
        with opener.open(req, timeout=15) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))

    try:
        yield host, post
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()
        host.close()


def test_per_user_export_has_no_disk_side_effect_for_unknown_user(tmp_path: Path) -> None:
    cfg = RuntimeConfig(
        data_dir=tmp_path,
        compiler={"type": "command", "argv": ["unused"]},
        host="127.0.0.1",
        port=0,
        tenant_isolation="per_user",
        policy_profile="production_assistant",
        raw_base=True,
    )
    with _run_server(cfg) as (_host, post):
        for route, body in (
            ("/v1/export/memories", {"user_id": "ghost-user"}),
            ("/v1/export/segments", {"user_id": "ghost-user"}),
            ("/v1/export/evidence", {"user_id": "ghost-user", "record_ids": ["r1"]}),
        ):
            status, res = post(route, body)
            assert status == 200
            assert res["total"] == 0
            assert res["data"] == []

        tdir = tenant_data_dir(tmp_path, "ghost-user")
        assert not tdir.exists()
        assert not (tmp_path / "tenants").exists()

        # Even after a real user creates tenants/, querying another unknown user creates 0 dirs.
        status, _ = post(
            "/add",
            {
                "request_id": "req-real",
                "user_id": "real-user",
                "session_id": "s1",
                "messages": [{"role": "user", "content": "Real user note."}],
            },
        )
        assert status == 200
        tenants_before = sorted(p.name for p in (tmp_path / "tenants").iterdir())
        assert len(tenants_before) == 1

        for route, body in (
            ("/v1/export/memories", {"user_id": "ghost-user-2"}),
            ("/v1/export/segments", {"user_id": "ghost-user-2"}),
            ("/v1/export/evidence", {"user_id": "ghost-user-2", "record_ids": ["r1"]}),
        ):
            status, res = post(route, body)
            assert status == 200
            assert res["total"] == 0
            assert res["data"] == []

        tenants_after = sorted(p.name for p in (tmp_path / "tenants").iterdir())
        assert tenants_after == tenants_before
        assert not tenant_data_dir(tmp_path, "ghost-user-2").exists()


def test_export_evidence_allows_coreferenced_record_but_blocks_forgotten_only(
    tmp_path: Path,
) -> None:
    """A record_id referenced ONLY by a forgotten memory is blocked in production_assistant,
    whereas a record_id co-referenced by an active memory remains accessible."""
    cfg = RuntimeConfig(
        data_dir=tmp_path,
        compiler={"type": "command", "argv": ["unused"]},
        host="127.0.0.1",
        port=0,
        tenant_isolation="per_user",
        policy_profile="production_assistant",
        raw_base=True,
        compile_window={"soft": 1, "hard": 1, "measure": "messages"},
    )
    with _run_server(cfg) as (host, post):
        post(
            "/add",
            {
                "request_id": "req-shared",
                "user_id": "carol",
                "session_id": "s1",
                "messages": [
                    {"role": "user", "content": "Carol works in Berlin and plays chess."}
                ],
            },
        )
        post(
            "/add",
            {
                "request_id": "req-only-forgotten",
                "user_id": "carol",
                "session_id": "s2",
                "messages": [{"role": "user", "content": "Carol private secret token 999."}],
            },
        )
        host.flush("carol")

        _, all_mems = post("/v1/export/memories", {"user_id": "carol"})
        m_shared = next(i for i in all_mems["data"] if "Berlin" in i["content"])
        m_priv = next(i for i in all_mems["data"] if "999" in i["content"])
        shared_rec = m_shared["source_refs"][0]["record_id"]
        priv_rec = m_priv["source_refs"][0]["record_id"]

        # Admit a second active memory pointing at the SAME shared_rec, then forget m_shared
        # and m_priv: shared_rec still has an active memory, priv_rec has none.
        child = host._tenant_host("carol")

        def _coref_and_forget():
            from mr_mem import SemanticAdmissionService, SemanticMemoryCandidate

            rt = child.runtime
            assert rt is not None
            scope = user_scope("carol")
            msg = rt.source.message_by_record(shared_rec)
            assert msg is not None
            svc = SemanticAdmissionService(
                store=rt.core.canonical,
                sources=rt.source,
                clock=rt._clock,
                origin_runtime_id="test-coref",
            )
            svc.admit(
                SemanticMemoryCandidate(
                    semantic_id="sem-coref-active",
                    scope=scope,
                    content="Carol plays chess regularly.",
                    source_refs=(msg.ref,),
                    compiler_version="test-v1",
                )
            )
            tree = rt.tree_for(scope)
            now = datetime.now(UTC)
            tree.tense.forget(m_shared["memory_id"], at=now, by="")
            tree.tense.forget(m_priv["memory_id"], at=now, by="")

        child.call(_coref_and_forget)

        _, ev = post(
            "/v1/export/evidence",
            {"user_id": "carol", "record_ids": [shared_rec, priv_rec]},
        )
        assert [item["record_id"] for item in ev["data"]] == [shared_rec]


def test_export_time_given_as_of_forget_and_evidence_redline(tmp_path: Path) -> None:
    cfg = RuntimeConfig(
        data_dir=tmp_path,
        compiler={"type": "command", "argv": ["unused"]},
        host="127.0.0.1",
        port=0,
        tenant_isolation="per_user",
        policy_profile="production_assistant",
        raw_base=True,
        compile_window={"soft": 1, "hard": 1, "measure": "messages"},
    )
    with _run_server(cfg) as (host, post):
        # 1) Add one message WITH timestamp and one WITHOUT timestamp (time_given=False)
        ts_2025 = int(datetime(2025, 5, 10, 12, 0, tzinfo=UTC).timestamp() * 1000)
        status, _ = post(
            "/add",
            {
                "request_id": "req-1",
                "user_id": "alice",
                "session_id": "s1",
                "messages": [
                    {
                        "role": "user",
                        "content": "Alice likes green tea in Kyoto.",
                        "timestamp": ts_2025,
                    }
                ],
            },
        )
        assert status == 200
        host.flush("alice")

        import time

        t_between = datetime.now(UTC).isoformat()
        time.sleep(0.05)

        status, _ = post(
            "/add",
            {
                "request_id": "req-2",
                "user_id": "alice",
                "session_id": "s2",
                "messages": [
                    {
                        "role": "user",
                        "content": "Alice bought a secret diary password XYZ.",
                    }
                ],
            },
        )
        assert status == 200
        host.flush("alice")

        # Naive as_of must be rejected with 400
        try:
            post("/v1/export/memories", {"user_id": "alice", "as_of": "2026-12-09T10:00:00"})
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
        else:
            raise AssertionError("expected 400 for naive as_of")

        # Export all active memories: req-2 has time_given=False -> occurred_at MUST be None
        _, all_res = post("/v1/export/memories", {"user_id": "alice"})
        assert all_res["total"] == 2
        m_tea = next(i for i in all_res["data"] if "green tea" in i["content"])
        m_secret = next(i for i in all_res["data"] if "secret diary" in i["content"])
        assert m_tea["occurred_at"] is not None
        assert m_tea["occurred_at"].startswith("2025-05-10T12:00:00")
        assert m_secret["occurred_at"] is None  # iron rule: never fake with known_at

        # Bounded occurred_from/occurred_to must exclude occurred_at=None entries
        _, ranged = post(
            "/v1/export/memories",
            {
                "user_id": "alice",
                "occurred_from": "2025-05-01",
                "occurred_to": "2025-05-31",
            },
        )
        assert [item["memory_id"] for item in ranged["data"]] == [m_tea["memory_id"]]

        # as_of slicing before req-2 only sees m_tea
        _, sliced = post(
            "/v1/export/memories",
            {"user_id": "alice", "as_of": t_between},
        )
        assert [item["memory_id"] for item in sliced["data"]] == [m_tea["memory_id"]]

        # Insert a synthetic segment referencing m_secret, and forget m_secret via tree.tense
        child = host._tenant_host("alice")

        def _setup_segment_and_forget():
            rt = child.runtime
            assert rt is not None
            with rt.source._lock, rt.source._conn:
                rt.source._conn.execute(
                    "INSERT INTO threads(user_id, thread_id, window_id, last_seq, summary) "
                    "VALUES (?, ?, ?, ?, ?)",
                    ("alice", "th-secret", "w-1", 2, "Secret thread summary"),
                )
                rt.source._conn.execute(
                    "INSERT INTO thread_members(memory_id, user_id, thread_id) VALUES (?, ?, ?)",
                    (m_secret["memory_id"], "alice", "th-secret"),
                )
                rt.source._conn.execute(
                    "INSERT INTO threads(user_id, thread_id, window_id, last_seq, summary) "
                    "VALUES (?, ?, ?, ?, ?)",
                    ("alice", "th-tea", "w-0", 1, "Tea thread summary"),
                )
                rt.source._conn.execute(
                    "INSERT INTO thread_members(memory_id, user_id, thread_id) VALUES (?, ?, ?)",
                    (m_tea["memory_id"], "alice", "th-tea"),
                )
            tree = rt.tree_for(user_scope("alice"))
            tree.tense.forget(
                m_secret["memory_id"],
                at=datetime.now(UTC),
                by="",
            )

        child.call(_setup_segment_and_forget)

        # Under production_assistant:
        # 1. /v1/export/memories MUST exclude m_secret even with active_only=False
        _, after_forget = post(
            "/v1/export/memories",
            {"user_id": "alice", "active_only": False},
        )
        assert [item["memory_id"] for item in after_forget["data"]] == [m_tea["memory_id"]]

        # 2. /v1/export/segments MUST exclude th-secret and keep th-tea
        _, segs = post("/v1/export/segments", {"user_id": "alice"})
        assert [s["thread_id"] for s in segs["data"]] == ["th-tea"]

        # 3. /v1/export/evidence MUST refuse forgotten-only record_id AND forgotten memory_id
        secret_rec_id = m_secret["source_refs"][0]["record_id"]
        tea_rec_id = m_tea["source_refs"][0]["record_id"]
        _, ev_batch = post(
            "/v1/export/evidence",
            {"user_id": "alice", "record_ids": [secret_rec_id, tea_rec_id]},
        )
        assert [e["record_id"] for e in ev_batch["data"]] == [tea_rec_id]
        assert ev_batch["data"][0]["verification"] == "source_fingerprint_matched"
        assert (
            ev_batch["data"][0]["fingerprint"]
            == hashlib.sha256(b"Alice likes green tea in Kyoto.").hexdigest()
        )

        _, ev_by_mem = post(
            "/v1/export/evidence",
            {"user_id": "alice", "memory_id": m_secret["memory_id"], "ref_index": 0},
        )
        assert ev_by_mem["total"] == 0
        assert ev_by_mem["data"] == []

        # Verify audit ledger recorded export_* events and hash chain is intact
        assert host.audit is not None
        ok, count, err = host.audit.verify_chain()
        assert ok is True, err
        assert count > 0


def test_export_scoped_token_auth(tmp_path: Path, monkeypatch) -> None:
    env_name = "MRMEM_TEST_EXPORT_SCOPED"
    monkeypatch.setenv(
        env_name,
        json.dumps(
            {
                "tok-alice-read": {
                    "principal_id": "p-alice",
                    "user_ids": ["alice"],
                    "capabilities": ["memory.read"],
                },
                "tok-alice-write-only": {
                    "principal_id": "p-writer",
                    "user_ids": ["alice"],
                    "capabilities": ["memory.write"],
                },
            }
        ),
    )
    cfg = RuntimeConfig(
        data_dir=tmp_path,
        compiler={"type": "command", "argv": ["unused"]},
        host="127.0.0.1",
        port=0,
        tenant_isolation="per_user",
        scoped_tokens_env=env_name,
    )
    with _run_server(cfg) as (_host, post):
        status, res = post(
            "/v1/export/memories", {"user_id": "alice"}, token="tok-alice-read"
        )
        assert status == 200
        assert res["total"] == 0

        # Cross-tenant denied
        try:
            post("/v1/export/memories", {"user_id": "bob"}, token="tok-alice-read")
        except urllib.error.HTTPError as exc:
            assert exc.code == 403
        else:
            raise AssertionError("expected 403 for cross-tenant read")

        # Write-only token denied on export
        try:
            post("/v1/export/memories", {"user_id": "alice"}, token="tok-alice-write-only")
        except urllib.error.HTTPError as exc:
            assert exc.code == 403
        else:
            raise AssertionError("expected 403 for write-only token")
    os.environ.pop(env_name, None)
