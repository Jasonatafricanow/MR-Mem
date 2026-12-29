"""Offline TrueSpan smoke test: synthetic input, temporary SQLite, zero provider calls."""

from __future__ import annotations

import json
import os
import secrets
import tempfile
import threading
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path

from mr_mem_aml.config import RuntimeConfig
from mr_mem_aml.server import build_truespan_v41_server
from mr_mem_aml.truespan.runtime_modes import local_ngram_encode
from mr_mem_aml.truespan.tenant_pool import TenantTrueSpanPool


@contextmanager
def running(config: RuntimeConfig, token: str):
    pool = TenantTrueSpanPool(
        data_dir=config.data_dir,
        tenant_isolation=config.tenant_isolation,
        compile_profile=config.compile_profile or "work",
        encode_fn=local_ngram_encode,
        encoder_id="offline-smoke-ngram",
        vector_dim=512,
        compile_fn=None,
        add_fallback_mode="deterministic",
        enable_audit=True,
    )
    server, svc = build_truespan_v41_server(config, service=pool)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"

    def post(route: str, payload: dict, scheme: str | None = "Bearer") -> dict:
        headers = {"Content-Type": "application/json; charset=utf-8"}
        if scheme == "X-Api-Key":
            headers[scheme] = token
        elif scheme:
            headers["Authorization"] = f"{scheme} {token}"
        request = urllib.request.Request(
            base + route,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=10) as response:
            return json.loads(response.read().decode("utf-8"))

    try:
        with urllib.request.urlopen(base + "/health", timeout=5) as response:
            assert response.status == 200
            health = json.loads(response.read().decode("utf-8"))
            assert health["status"] == "ok"
            assert health["engine_mode"] == "truespan_v41"
        yield post
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()
        svc.close()


def main() -> None:
    token = secrets.token_urlsafe(24)
    env_name = "MRMEM_OFFLINE_SMOKE_TOKEN"
    previous = os.environ.get(env_name)
    os.environ[env_name] = token
    try:
        with tempfile.TemporaryDirectory(prefix="mrmem-smoke-") as tmp:
            config = RuntimeConfig(
                data_dir=Path(tmp),
                compiler={"type": "command", "argv": ["unused"]},
                host="127.0.0.1",
                port=0,
                tenant_isolation="per_user",
                compile_profile="work",
                auth_token_env=env_name,
            )
            payload = {
                "user_id": "demo-user",
                "session_id": "demo",
                "messages": [
                    {
                        "role": "user",
                        "content": "The demo garden has blue flowers.",
                        "timestamp": "2024-01-01T00:00:00Z",
                    }
                ],
            }
            with running(config, token) as post:
                try:
                    post("/v1/memory/add", payload, scheme=None)
                except urllib.error.HTTPError as exc:
                    assert exc.code == 401
                else:
                    raise AssertionError("Unauthenticated Add was accepted")

                first = post("/v1/memory/add", payload, scheme="Bearer")
                assert first["status"] == "committed" and first["idempotent_hit"] is False
                replay = post("/v1/memory/add", payload, scheme="Token")
                assert replay["idempotent_hit"] is True

                found = post(
                    "/v1/memory/search",
                    {"user_id": "demo-user", "query": "blue flowers", "decision_mode": "off"},
                    scheme="X-Api-Key",
                )
                assert any("blue flowers" in sp["full_text"] for sp in found["spans"])
                isolated = post(
                    "/v1/memory/search",
                    {"user_id": "other-user", "query": "blue flowers", "decision_mode": "off"},
                )
                assert isolated["spans"] == []

            with running(config, token) as post:
                reloaded = post(
                    "/v1/memory/search",
                    {"user_id": "demo-user", "query": "blue flowers", "decision_mode": "off"},
                )
                assert any("blue flowers" in sp["full_text"] for sp in reloaded["spans"])

                purged = post("/v1/memory/purge", {"user_id": "demo-user"})
                assert purged["status"] == "ok" and purged["purged_spans"] >= 1
                after = post(
                    "/v1/memory/search",
                    {"user_id": "demo-user", "query": "blue flowers", "decision_mode": "off"},
                )
                assert after["spans"] == []

            print(
                "OFFLINE SMOKE OK: TrueSpan /health, 401 gate, add/replay, search, "
                "isolation, restart, purge; zero provider calls."
            )
    finally:
        if previous is None:
            os.environ.pop(env_name, None)
        else:
            os.environ[env_name] = previous


if __name__ == "__main__":
    main()
