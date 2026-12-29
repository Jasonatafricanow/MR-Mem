"""Offline tests for zero-dependency Python SDK (mr_mem.client)."""

from __future__ import annotations

import json
import threading
from datetime import UTC, datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from mr_mem.client import (
    MrMemAuthError,
    MrMemClient,
    MrMemValidationError,
    normalize_timestamp_ms,
)


def test_normalize_timestamp_ms_variants() -> None:
    assert normalize_timestamp_ms(None) is None
    assert normalize_timestamp_ms(1704067200000) == 1704067200000
    assert normalize_timestamp_ms(1704067200000.9) == 1704067200000

    dt = datetime(2026, 12, 9, 13, 4, 11, tzinfo=timezone(timedelta(hours=2)))
    expected = int(dt.astimezone(UTC).timestamp() * 1000)
    assert normalize_timestamp_ms(dt) == expected
    assert normalize_timestamp_ms("2026-12-09T13:04:11+02:00") == expected
    assert normalize_timestamp_ms("2026-12-09T11:04:11Z") == expected

    with pytest.raises(ValueError):
        normalize_timestamp_ms(True)
    with pytest.raises(ValueError):
        normalize_timestamp_ms(float("nan"))
    with pytest.raises(ValueError):
        normalize_timestamp_ms(datetime(2026, 12, 9, 13, 4, 11))  # naive
    with pytest.raises(ValueError):
        normalize_timestamp_ms("2026-12-09T13:04:11")  # naive ISO


def test_sdk_contracts_profile_tokens_meta_and_proxy_bypass(monkeypatch) -> None:
    captured: list[dict] = []

    class _MockHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return None

        def _send(self, code: int, body: dict) -> None:
            raw = json.dumps(body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):  # noqa: N802
            if self.path == "/health":
                return self._send(200, {"status": "ok"})
            return self._send(404, {"error": "not found"})

        def do_POST(self):  # noqa: N802
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
            captured.append(
                {
                    "path": self.path,
                    "auth": self.headers.get("Authorization"),
                    "mode": self.headers.get("X-MRMem-Search-Mode"),
                    "policy": self.headers.get("X-MRMem-Policy-Profile"),
                    "body": body,
                }
            )
            if self.path == "/add":
                return self._send(
                    200,
                    {
                        "success": True,
                        "request_id": body["request_id"],
                        "user_id": body["user_id"],
                        "session_id": body["session_id"],
                        "blocks": 1,
                    },
                )
            if self.path == "/search":
                return self._send(
                    200,
                    {
                        "data": [
                            {"id": "meta:no_recorded_evidence", "content": "empty", "score": 0.0},
                            {
                                "id": "meta:forgotten_tombstone",
                                "content": "forgotten",
                                "score": 1.0,
                            },
                            {"id": "line:1", "content": "real hit", "score": 0.9},
                        ]
                    },
                )
            if self.path == "/discover":
                return self._send(200, {"data": [{"id": "logic:1", "content": "cause"}]})
            if self.path in ("/admin/purge", "/admin/flush"):
                if self.headers.get("Authorization") == "Bearer bad-tok":
                    return self._send(403, {"error": "forbidden"})
                return self._send(200, {"status": "ok"})
            if self.path.startswith("/v1/export/"):
                return self._send(200, {"total": 0, "data": []})
            return self._send(404, {"error": "not found"})

    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_port}"

    # Poison host proxy env vars to prove loopback bypass works!
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
    monkeypatch.setenv("TEST_MAIN_TOKEN", "main-tok")
    monkeypatch.setenv("TEST_ADMIN_TOKEN", "admin-tok")

    try:
        client = MrMemClient(
            base_url,
            user_id="alice",
            token_env="TEST_MAIN_TOKEN",
            admin_token_env="TEST_ADMIN_TOKEN",
        )
        assert client.health()["status"] == "ok"

        # add: ISO -> ms, None -> omitted
        receipt = client.add(
            session_id="s1",
            messages=[
                {
                    "role": "user",
                    "content": "hello",
                    "timestamp": "2026-12-09T13:04:11+02:00",
                },
                {"role": "assistant", "content": "hi", "timestamp": None},
            ],
        )
        assert receipt["success"] is True
        add_req = captured[-1]
        assert add_req["auth"] == "Bearer main-tok"
        assert isinstance(add_req["body"]["messages"][0]["timestamp"], int)
        assert "timestamp" not in add_req["body"]["messages"][1]

        # search (path_a) injects profile="elastic", frontier as_of omitted, filters empty meta
        res = client.search_clean("hello")
        search_req = captured[-1]
        assert search_req["body"]["profile"] == "elastic"
        assert "as_of" not in search_req["body"]
        assert search_req["mode"] == "path_a"
        assert search_req["policy"] == "production_assistant"
        ids = [item["id"] for item in res["data"]]
        assert "meta:no_recorded_evidence" not in ids
        assert "meta:forgotten_tombstone" in ids
        assert "line:1" in ids

        # search (baseline) does NOT inject profile
        client.search("hello", search_mode="baseline")
        assert "profile" not in captured[-1]["body"]

        # discover NEVER injects profile
        client.discover("why did it fail")
        assert "profile" not in captured[-1]["body"]

        # admin_token preferred on /admin/purge and /admin/flush
        client.purge(session_id="s1")
        assert captured[-1]["auth"] == "Bearer admin-tok"
        client.flush()
        assert captured[-1]["auth"] == "Bearer admin-tok"

        # Graceful fallback to main token when admin_token not configured
        fallback_client = MrMemClient(
            base_url, user_id="alice", token="main-only", exclusive_instance=False
        )
        fallback_client.purge(session_id="s1")
        assert captured[-1]["auth"] == "Bearer main-only"

        # flush() without user_id requires exclusive_instance=True
        no_user_client = MrMemClient(base_url, token="main-only", exclusive_instance=False)
        with pytest.raises(MrMemValidationError):
            no_user_client.flush()

        # 403 maps to MrMemAuthError
        bad_client = MrMemClient(base_url, user_id="alice", token="bad-tok")
        with pytest.raises(MrMemAuthError):
            bad_client.purge(session_id="s1")

        # Export methods hit /v1/export/*
        assert client.export_memories()["total"] == 0
        assert captured[-1]["path"] == "/v1/export/memories"
        assert client.export_segments()["total"] == 0
        assert captured[-1]["path"] == "/v1/export/segments"
        assert client.export_evidence(record_ids=["r1"])["total"] == 0
        assert captured[-1]["path"] == "/v1/export/evidence"
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()


def test_sdk_end_to_end_iso_and_omitted_timestamp_roundtrip() -> None:
    """Verify SDK add() ISO-8601 vs omitted timestamp serialization, X-MRMem-Compile-Profile
    header passthrough, consolidate_sleep, search_clean, and export_memories/export_evidence."""
    stored: list[dict] = []
    seen_headers: list[dict[str, str | None]] = []

    class _ContractHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return None

        def _send(self, code: int, body: dict) -> None:
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self):  # noqa: N802
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
            seen_headers.append(
                {
                    "path": self.path,
                    "compile_profile": self.headers.get("X-MRMem-Compile-Profile"),
                }
            )
            if self.path == "/add":
                for idx, msg in enumerate(body["messages"]):
                    ts = msg.get("timestamp")
                    occ = (
                        datetime.fromtimestamp(ts / 1000, tz=UTC).isoformat()
                        if ts is not None
                        else None
                    )
                    stored.append(
                        {
                            "memory_id": f"mem-{len(stored) + 1}",
                            "content": msg["content"],
                            "occurred_at": occ,
                            "source_refs": [
                                {
                                    "record_id": f"{body['request_id']}:{idx}",
                                    "time_given": ts is not None,
                                    "fingerprint": f"fp-{len(stored) + 1}",
                                }
                            ],
                        }
                    )
                return self._send(
                    200,
                    {
                        "success": True,
                        "request_id": body["request_id"],
                        "user_id": body["user_id"],
                        "session_id": body["session_id"],
                        "blocks": len(body["messages"]),
                    },
                )
            if self.path == "/admin/flush":
                return self._send(200, {"status": "ok", "windows": len(stored)})
            if self.path == "/consolidate_sleep":
                return self._send(
                    200,
                    {
                        "status": "ok",
                        "user_id": body["user_id"],
                        "as_of": body.get("as_of"),
                    },
                )
            if self.path == "/v1/export/memories":
                return self._send(200, {"total": len(stored), "data": list(stored)})
            if self.path == "/search":
                q = str(body.get("query", "")).lower()
                hits = [
                    {"id": m["memory_id"], "content": m["content"], "score": 0.95}
                    for m in stored
                    if any(tok in m["content"].lower() for tok in q.split())
                ]
                return self._send(200, {"data": hits})
            if self.path == "/v1/export/evidence":
                mem = next(m for m in stored if m["memory_id"] == body["memory_id"])
                ref = mem["source_refs"][body["ref_index"]]
                assert ref["fingerprint"] == body["expected_fingerprint"]
                return self._send(
                    200,
                    {
                        "total": 1,
                        "data": [
                            {
                                "occurred_at": mem["occurred_at"],
                                "time_given": ref["time_given"],
                            }
                        ],
                    },
                )
            return self._send(404, {"error": "not found"})

    http_server = ThreadingHTTPServer(("127.0.0.1", 0), _ContractHandler)
    thread = threading.Thread(target=http_server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{http_server.server_port}"

    try:
        client = MrMemClient(base_url, user_id="sdk-e2e-user")

        client.add(
            session_id="sess-ts",
            compile_profile="work",
            messages=[
                {
                    "role": "user",
                    "content": "Scheduled deployment at Berlin office.",
                    "timestamp": "2026-12-09T13:04:11+02:00",
                }
            ],
        )
        assert seen_headers[-1]["compile_profile"] == "work"

        client.add(
            session_id="sess-nots",
            messages=[
                {
                    "role": "user",
                    "content": "Timeless note about architecture principles.",
                }
            ],
        )
        client.flush()
        sleep_res = client.consolidate_sleep(as_of="2026-12-10T00:00:00Z")
        assert sleep_res["status"] == "ok" and sleep_res["user_id"] == "sdk-e2e-user"

        exported = client.export_memories()
        assert exported["total"] == 2
        m_dated = next(i for i in exported["data"] if "Berlin office" in i["content"])
        m_undated = next(i for i in exported["data"] if "architecture principles" in i["content"])

        assert m_dated["occurred_at"] == "2026-12-09T11:04:11+00:00"
        assert m_dated["source_refs"][0]["time_given"] is True

        assert m_undated["occurred_at"] is None
        assert m_undated["source_refs"][0]["time_given"] is False

        hits = client.search_clean("Berlin office", top_k=5)
        assert any("Berlin" in str(item.get("content", "")) for item in hits["data"])

        ev = client.export_evidence(
            memory_id=m_dated["memory_id"],
            ref_index=0,
            expected_fingerprint=m_dated["source_refs"][0]["fingerprint"],
        )
        assert ev["total"] == 1
        assert ev["data"][0]["occurred_at"] == "2026-12-09T11:04:11+00:00"
        assert ev["data"][0]["time_given"] is True
    finally:
        http_server.shutdown()
        thread.join(timeout=5)
        http_server.server_close()
