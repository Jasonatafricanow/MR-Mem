"""TrueSpan HTTP surface: GET /health, POST /v1/memory/*, POST /admin/purge."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from mr_mem_aml.config import RuntimeConfig
from mr_mem_aml.redaction import sanitize_log_text
from mr_mem_aml.truespan.security import (
    VALID_CAPABILITIES as VALID_CAPABILITIES,
)
from mr_mem_aml.truespan.security import (
    ForbiddenRequest,
    InvalidRequest,
    Principal,
    PrincipalAuthPolicy,
    PrivacyPolicy,
    parse_scoped_tokens,
)

log = logging.getLogger("mr_mem_aml.http")
MAX_BODY = 64 * 1024 * 1024

_parse_scoped_tokens = parse_scoped_tokens


def make_handler(
    host: object | None = None,
    auth_token: str | None = None,
    *,
    admin_token: str | None = None,
    scoped_tokens: dict[str, dict] | None = None,
    truespan_service: object | None = None,
    auth_policy: PrincipalAuthPolicy | None = None,
):
    del host
    policy = auth_policy or PrincipalAuthPolicy(
        auth_token=auth_token,
        admin_token=admin_token,
        scoped_tokens=scoped_tokens,
        host="127.0.0.1",
    )

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):  # route through logging
            log.info("%s - %s", self.address_string(), fmt % args)

        def _send(self, status: int, body: dict, headers: dict | None = None) -> None:
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            for key, value in (headers or {}).items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(data)

        def _presented_token(self) -> str | None:
            # Auth schemes: "Bearer <t>", "Token <t>", or "X-Api-Key: <t>".
            header = self.headers.get("Authorization", "")
            scheme, _, value = header.partition(" ")
            if scheme.lower() in ("bearer", "token") and value.strip():
                return value.strip()
            api_key = self.headers.get("X-Api-Key", "")
            return api_key if api_key else None

        def _authenticate(self) -> Principal | None:
            return policy.authenticate(self._presented_token())

        def _authorized(self) -> bool:
            return self._authenticate() is not None

        def do_GET(self):  # noqa: N802
            if self.path.rstrip("/") != "/health":
                return self._send(404, {"error": "not found"})
            if truespan_service is None:
                return self._send(404, {"error": "truespan_v41 service is not configured"})
            return self._send(200, truespan_service.health())

        def _audit(
            self,
            event_type: str,
            principal_id: str,
            target_user_id: str,
            status_code: int,
            meta: dict | None = None,
        ) -> None:
            ledger = getattr(truespan_service, "audit", None)
            if ledger is not None:
                ledger.record(
                    event_type=event_type,
                    principal_id=principal_id,
                    target_user_id=target_user_id,
                    status_code=status_code,
                    meta=meta,
                )

        _EMPTY_BODY_ROUTES = frozenset({"/v1/memory/sleep", "/v1/memory/sleep/prepare"})
        _TRUESPAN_ROUTES = frozenset(
            {
                "/v1/memory/add",
                "/v1/memory/search",
                "/v1/memory/sleep",
                "/v1/memory/sleep/prepare",
                "/v1/memory/sleep/commit",
                "/v1/memory/purge",
                "/admin/purge",
                "/v1/memory/inspirations/reserve",
                "/v1/memory/inspirations/consume",
                "/v1/memory/inspirations/release",
                "/v1/memory/inspirations/dismiss",
                "/v1/memory/session_search",
                "/v1/memory/export_timeline",
            }
        )

        def _parse_and_authorize_post(self, route: str):
            principal = self._authenticate()
            if principal is None:
                log.warning(
                    "auth_denied route=%s principal=%s target_user=%s status=%d",
                    route,
                    "anonymous",
                    "",
                    401,
                )
                self._audit("auth_denied", "anonymous", "", 401, {"route": route})
                self._send(401, {"error": "unauthorized"})
                return None
            length = int(self.headers.get("Content-Length") or 0)
            if length == 0 and route in self._EMPTY_BODY_ROUTES:
                payload: object = {}
            elif length <= 0 or length > MAX_BODY:
                self._send(400, {"error": "missing or oversized body"})
                return None
            else:
                try:
                    payload = json.loads(self.rfile.read(length).decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    self._send(400, {"error": "invalid JSON"})
                    return None
            is_dict = isinstance(payload, dict)
            raw_uid = payload.get("user_id") if is_dict else None
            raw_tid = payload.get("tenant_id") if is_dict else None
            uid_s = raw_uid.strip() if isinstance(raw_uid, str) else ""
            tid_s = raw_tid.strip() if isinstance(raw_tid, str) else ""
            if uid_s and tid_s and uid_s != tid_s:
                self._send(400, {"error": "conflicting user_id and tenant_id in request"})
                return None
            user = raw_uid if uid_s else raw_tid
            user_str = uid_s or tid_s
            raw_scope = payload.get("scope") if is_dict else None
            scope_str = raw_scope.strip() if isinstance(raw_scope, str) else ""
            allowed, deny_reason = policy.authorize(
                principal,
                route=route,
                target_user_id=user_str or None,
                target_scope=scope_str or None,
            )
            if not allowed:
                log.warning(
                    "auth_denied route=%s principal=%s target_user=%s status=%d",
                    route,
                    principal.principal_id,
                    sanitize_log_text(user if user is not None else "", limit=64),
                    403,
                )
                deny_meta: dict[str, object] = {"route": route}
                if scope_str:
                    deny_meta["scope"] = scope_str
                self._audit("auth_denied", principal.principal_id, user_str, 403, deny_meta)
                self._send(403, {"error": deny_reason or "forbidden: scope or capability denied"})
                return None
            return principal, payload, user, user_str, scope_str

        def _handle_truespan_inspiration(
            self,
            route: str,
            principal: Principal,
            payload: object,
            user_str: str,
            started: float,
        ) -> None:
            is_dict = isinstance(payload, dict)
            disallow_raw = is_dict and bool(payload.get("disallow_raw_spans", False))
            if principal.read_tier == "abstract_only" or disallow_raw:
                self._audit(
                    "auth_denied",
                    principal.principal_id,
                    user_str,
                    403,
                    {
                        "route": route,
                        "read_tier": principal.read_tier,
                        "disallow_raw_spans": disallow_raw,
                    },
                )
                return self._send(
                    403,
                    {
                        "error": (
                            "forbidden: abstract_only / disallow_raw_spans "
                            "cannot access inspirations"
                        )
                    },
                )
            action = route.rsplit("/", 1)[-1]
            res = getattr(truespan_service, f"{action}_inspiration")(
                payload, enforced_read_tier=principal.read_tier
            )
            elapsed_ms = int((time.monotonic() - started) * 1000)
            wake_id = str(payload.get("wake_id") or "") if is_dict else ""
            if action == "reserve":
                mat = res.get("material")
                meta = {
                    "wake_id": wake_id,
                    "reserved": mat is not None,
                    "material_id": (
                        str(mat.get("material_id") or "") if isinstance(mat, dict) else ""
                    ),
                    "ms": elapsed_ms,
                }
            elif action == "dismiss":
                meta = {
                    "material_id": str(payload.get("material_id") or "") if is_dict else "",
                    "dismissed": bool(res.get("dismissed", False)),
                    "pair_sig": str(res.get("pair_sig") or ""),
                    "ms": elapsed_ms,
                }
            else:
                meta = {
                    "wake_id": wake_id,
                    "material_id": str(res.get("material_id") or ""),
                    "ms": elapsed_ms,
                }
            self._audit(f"inspiration_{action}", principal.principal_id, user_str, 200, meta)
            self._send(200, res)

        def _handle_truespan_sleep_protocol(
            self,
            route: str,
            principal: Principal,
            payload: object,
            user_str: str,
            started: float,
        ) -> None:
            if principal.read_tier == "abstract_only":
                self._audit(
                    "auth_denied",
                    principal.principal_id,
                    user_str,
                    403,
                    {"route": route, "read_tier": principal.read_tier},
                )
                return self._send(
                    403,
                    {"error": "forbidden: abstract_only cannot access sleep protocol"},
                )
            is_prepare = route.endswith("/prepare")
            res = (
                truespan_service.sleep_prepare(payload)
                if is_prepare
                else truespan_service.sleep_commit(payload)
            )
            elapsed_ms = int((time.monotonic() - started) * 1000)
            meta = (
                {
                    "stage": str(res.get("stage") or ""),
                    "task_count": len(res.get("tasks") or ()),
                    "ms": elapsed_ms,
                }
                if is_prepare
                else {
                    "stage": str(res.get("stage") or ""),
                    "ok": bool(res.get("ok", False)),
                    "ms": elapsed_ms,
                }
            )
            self._audit(
                "sleep_prepare" if is_prepare else "sleep_commit",
                principal.principal_id,
                user_str,
                200,
                meta,
            )
            self._send(200, res)

        def _dispatch_truespan(
            self,
            route: str,
            principal: Principal,
            payload: object,
            user_str: str,
            scope_str: str,
            started: float,
        ) -> None:
            del scope_str
            if truespan_service is None:
                return self._send(
                    404,
                    {"error": "truespan_v41 engine mode is not enabled on this server"},
                )
            if route.startswith("/v1/memory/inspirations/"):
                return self._handle_truespan_inspiration(
                    route, principal, payload, user_str, started
                )
            if route in ("/v1/memory/sleep/prepare", "/v1/memory/sleep/commit"):
                return self._handle_truespan_sleep_protocol(
                    route, principal, payload, user_str, started
                )
            is_dict = isinstance(payload, dict)
            if route == "/v1/memory/add":
                cp_hdr = self.headers.get("X-MRMem-Compile-Profile")
                if cp_hdr is not None and is_dict and not payload.get("compile_profile"):
                    payload = {**payload, "compile_profile": cp_hdr}
                req_defer = (
                    payload["defer_compile"]
                    if is_dict and isinstance(payload.get("defer_compile"), bool)
                    else False
                )
                res = truespan_service.add(payload, defer_compile=req_defer)
                elapsed_ms = int((time.monotonic() - started) * 1000)
                self._audit(
                    "add",
                    principal.principal_id,
                    user_str or str(res.get("user_id") or ""),
                    200,
                    {
                        "window_id": str(res.get("window_id") or ""),
                        "span_count": int(res.get("span_count", 0)),
                        "idempotent_hit": bool(res.get("idempotent_hit", False)),
                        "deferred_compile": bool(res.get("deferred_compile", False)),
                        "admission_path": str(res.get("admission_path") or ""),
                        "compiler_llm_calls": int(res.get("compiler_llm_calls", 0)),
                        "ms": elapsed_ms,
                    },
                )
                return self._send(200, res)
            if route == "/v1/memory/search":
                res = truespan_service.search(payload, enforced_read_tier=principal.read_tier)
                elapsed_ms = int((time.monotonic() - started) * 1000)
                raw_q = payload.get("query", "") if is_dict else ""
                q_hash = hashlib.sha256(str(raw_q).encode("utf-8")).hexdigest()[:16]
                self._audit(
                    "search",
                    principal.principal_id,
                    user_str,
                    200,
                    {
                        "summary_count": len(res.get("summaries", [])),
                        "span_count": len(res.get("spans", [])),
                        "query_sha256_16": q_hash,
                        "read_tier": str(res.get("read_tier") or principal.read_tier),
                        "ms": elapsed_ms,
                    },
                )
                return self._send(200, res)
            if route == "/v1/memory/sleep":
                res = truespan_service.sleep(payload)
                elapsed_ms = int((time.monotonic() - started) * 1000)
                self._audit(
                    "sleep",
                    principal.principal_id,
                    user_str,
                    200,
                    {"healthy": bool(res.get("healthy", True)), "ms": elapsed_ms},
                )
                return self._send(200, res)
            if route == "/v1/memory/session_search":
                res = truespan_service.session_search(
                    payload, enforced_read_tier=principal.read_tier
                )
                elapsed_ms = int((time.monotonic() - started) * 1000)
                raw_q = payload.get("query", "") if is_dict else ""
                q_hash = hashlib.sha256(str(raw_q).encode("utf-8")).hexdigest()[:16]
                self._audit(
                    "search",
                    principal.principal_id,
                    user_str,
                    200,
                    {
                        "mode": "session_search",
                        "window_count": len(res.get("windows", [])),
                        "returned_turns": int(res.get("returned_turns", 0)),
                        "query_sha256_16": q_hash,
                        "read_tier": principal.read_tier,
                        "ms": elapsed_ms,
                    },
                )
                return self._send(200, res)
            if route == "/v1/memory/export_timeline":
                res = truespan_service.export_timeline(
                    payload, enforced_read_tier=principal.read_tier
                )
                elapsed_ms = int((time.monotonic() - started) * 1000)
                self._audit(
                    "export_timeline",
                    principal.principal_id,
                    user_str,
                    200,
                    {
                        "block_count": len(res.get("blocks", [])),
                        "span_count": len(res.get("spans", [])),
                        "stretch_count": len(res.get("stretches", [])),
                        "tree_count": len(res.get("project_trees", [])),
                        "read_tier": principal.read_tier,
                        "ms": elapsed_ms,
                    },
                )
                return self._send(200, res)
            res = truespan_service.purge(payload)
            elapsed_ms = int((time.monotonic() - started) * 1000)
            self._audit(
                "purge",
                principal.principal_id,
                user_str or str(res.get("user_id") or ""),
                200,
                {
                    "purged_spans": int(res.get("purged_spans", 0)),
                    "purged_sbs": int(res.get("purged_sbs", 0)),
                    "trimmed_sbs": int(res.get("trimmed_sbs", 0)),
                    "ms": elapsed_ms,
                },
            )
            return self._send(200, res)

        def do_POST(self):  # noqa: N802
            route = self.path.rstrip("/")
            started = time.monotonic()
            parsed = self._parse_and_authorize_post(route)
            if parsed is None:
                return
            principal, payload, _user, user_str, scope_str = parsed
            if route not in self._TRUESPAN_ROUTES:
                return self._send(404, {"error": "not found"})
            try:
                return self._dispatch_truespan(
                    route, principal, payload, user_str, scope_str, started
                )
            except ForbiddenRequest as exc:
                self._audit(
                    "auth_denied",
                    principal.principal_id,
                    user_str,
                    403,
                    {"route": route, "read_tier": principal.read_tier},
                )
                return self._send(403, {"error": sanitize_log_text(exc, limit=300)})
            except (InvalidRequest, ValueError) as exc:
                return self._send(400, {"error": sanitize_log_text(exc, limit=300)})
            except Exception as exc:  # noqa: BLE001 - HTTP boundary
                log.error(
                    "unhandled failure on %s: %s: %s",
                    route,
                    type(exc).__name__,
                    sanitize_log_text(exc, limit=500),
                )
                return self._send(500, {"error": f"{type(exc).__name__}: internal server error"})

    return Handler


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 256


def build_server(
    config: RuntimeConfig,
    host: object | None = None,
    *,
    truespan_service: object | None = None,
) -> _Server:
    del host
    auth_policy = PrincipalAuthPolicy.from_env(
        host=config.host,
        auth_token_env=config.auth_token_env,
        admin_token_env=config.admin_token_env,
        scoped_tokens_env=config.scoped_tokens_env,
        fallback_default_env_names=(truespan_service is not None),
    )
    return _Server(
        (config.host, config.port),
        make_handler(
            None,
            auth_policy.auth_token,
            admin_token=auth_policy.admin_token,
            scoped_tokens=auth_policy.scoped_tokens,
            truespan_service=truespan_service,
            auth_policy=auth_policy,
        ),
    )


def build_truespan_v41_server(
    config: RuntimeConfig,
    *,
    service: object | None = None,
) -> tuple[_Server, object]:
    """Build an HTTP server backed by TrueSpan v4.1/v4.3 (`/v1/memory/{add,search,sleep,purge}`)."""
    if service is None:
        from mr_mem_aml.truespan.tenant_pool import (
            DEFAULT_MAX_LOADED_TENANTS,
            TenantTrueSpanPool,
        )

        env_iso = (os.environ.get("MR_MEM_TENANT_ISOLATION") or "").strip().lower()
        tenant_iso = (
            config.tenant_isolation
            if config.tenant_isolation == "per_user"
            else (env_iso or config.tenant_isolation)
        )
        raw_max_loaded = (os.environ.get("MR_MEM_MAX_LOADED_TENANTS") or "").strip()
        max_loaded = int(raw_max_loaded) if raw_max_loaded else DEFAULT_MAX_LOADED_TENANTS
        db_path = (
            Path(config.sqlite_path)
            if config.sqlite_path
            else (Path(config.data_dir) / "truespan_v41.sqlite")
        )
        privacy = PrivacyPolicy.from_env(privacy=config.privacy)
        service = TenantTrueSpanPool(
            data_dir=config.data_dir,
            tenant_isolation=tenant_iso,
            sqlite_path=db_path if tenant_iso == "shared" else None,
            max_loaded_tenants=max_loaded,
            compile_concurrency=config.compile_concurrency,
            compile_profile=config.compile_profile or "legacy",
            scope_compile_profiles=config.scope_compile_profiles,
            privacy=privacy,
            enable_audit=True,
        )
    server = build_server(config, None, truespan_service=service)
    return server, service


def serve(config: RuntimeConfig) -> None:
    server, svc = build_truespan_v41_server(config)
    log.info(
        "MR-Mem TrueSpan listening on http://%s:%s (sqlite=%s, profile=%s)",
        config.host,
        config.port,
        getattr(svc, "sqlite_path", ""),
        getattr(svc, "default_compile_profile", "legacy"),
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        svc.close()
