from __future__ import annotations

import io
import json
import threading
import urllib.error
import urllib.request
from datetime import UTC, datetime, timedelta
from typing import Any

from mr_mem import (
    CommittedMemory,
    MemoryProvenance,
    Scope,
    ScopeDomain,
    SyncFields,
)


class FakeClock:
    """Mutable deterministic clock shared across unit and integration tests."""

    def __init__(self, start: datetime) -> None:
        self.current = start

    def now(self) -> datetime:
        return self.current

    def set(self, dt: datetime) -> None:
        self.current = dt

    def advance(self, seconds: int) -> datetime:
        self.current = self.current + timedelta(seconds=seconds)
        return self.current


def _http_request_json(
    url: str,
    method: str,
    body: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    *,
    timeout: float = 15.0,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
    req_headers = {"Accept": "application/json", **(headers or {})}
    if data is not None:
        req_headers.setdefault("Content-Type", "application/json; charset=utf-8")
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        if not raw:
            return exc.code, {"error": exc.code}
        try:
            return exc.code, json.loads(raw)
        except json.JSONDecodeError:
            return exc.code, {"raw": raw}


def http_req(
    port: int,
    method: str,
    path: str,
    body: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    *,
    timeout: float = 15.0,
) -> tuple[int, dict[str, Any]]:
    return _http_request_json(
        f"http://127.0.0.1:{port}{path}", method, body, headers, timeout=timeout
    )


def http_post(
    port: int,
    path: str,
    body: dict[str, Any],
    headers: dict[str, str] | None = None,
    *,
    token: str | None = None,
    timeout: float = 15.0,
) -> tuple[int, dict[str, Any]]:
    merged = dict(headers or {})
    if token is not None:
        merged.setdefault("Authorization", f"Bearer {token}")
    return http_req(port, "POST", path, body, merged, timeout=timeout)


def http_post_url(
    url: str,
    payload: dict[str, Any],
    *,
    token: str = "dev-tok",
    timeout: float = 10.0,
) -> tuple[int, dict[str, Any]]:
    return _http_request_json(
        url, "POST", payload, {"Authorization": f"Bearer {token}"}, timeout=timeout
    )


def http_json(
    url: str,
    payload: dict[str, Any] | None = None,
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 15.0,
) -> dict[str, Any]:
    hdrs = {"Accept": "application/json", **(headers or {})}
    data: bytes | None = None
    method = "GET"
    if payload is not None:
        method = "POST"
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        hdrs["Content-Type"] = "application/json; charset=utf-8"
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        assert resp.status == 200
        return json.loads(resp.read().decode("utf-8"))


def start_truespan_server(
    cfg: Any,
    *,
    service: Any | None = None,
) -> tuple[Any, Any, threading.Thread, int]:
    from mr_mem_aml.server import build_truespan_v41_server

    server, svc = build_truespan_v41_server(cfg, service=service)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, svc, thread, port


def stop_truespan_server(
    server: Any, svc: Any, thread: threading.Thread, *, timeout: float = 5.0
) -> None:
    server.shutdown()
    server.server_close()
    svc.close()
    thread.join(timeout=timeout)


def start_runtime_server(
    host: Any,
    cfg: Any,
) -> tuple[Any, threading.Thread, int]:
    from mr_mem_aml.server import build_server

    server = build_server(cfg, host)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, port


def run_mcp_stdio(server: Any, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    stdin = io.StringIO("\n".join(json.dumps(m, ensure_ascii=False) for m in messages) + "\n")
    stdout = io.StringIO()
    assert server.serve_stdio(stdin, stdout) == 0
    return [json.loads(line) for line in stdout.getvalue().splitlines() if line.strip()]


def memory(
    memory_id: str = "memory-1",
    *,
    content: str = "The user prefers quiet coastal towns.",
    user_id: str = "user-1",
    interaction_id: str = "interaction-1",
) -> CommittedMemory:
    scope = Scope(ScopeDomain.USER, user_id=user_id)
    return CommittedMemory(
        memory_id=memory_id,
        scope=scope,
        content=content,
        provenance=MemoryProvenance(
            evidence_refs=(f"evidence-{memory_id}",),
            observation_id=f"observation-{memory_id}",
            extractor_version="test-v1",
            interaction_id=interaction_id,
        ),
        origin_runtime_id="test-runtime",
        committed_at=datetime(2026, 9, 29, tzinfo=UTC),
        sync=SyncFields(
            scope=scope,
            origin_runtime_id="test-runtime",
            object_id=memory_id,
            version=1,
            idempotency_key=f"idem-{memory_id}",
        ),
    )
