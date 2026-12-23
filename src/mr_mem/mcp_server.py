"""Zero-dependency UTF-8 JSON-RPC 2.0 stdio MCP Server for MR-Mem.

Supports two operating modes:
- Remote mode (``--url`` / ``MR_MEM_URL``): proxies via ``MrMemClient`` to an
  existing ``mr-mem-aml`` HTTP server with dual-token support.
- Embedded mode (``--config`` / ``MR_MEM_CONFIG`` or ``--data-dir`` /
  ``MR_MEM_DATA_DIR``, default ``~/.mr-mem``): runs ``RuntimeHost`` in-process.
  When no compiler API key is configured, raw-base pass-through search works
  out of the box and uncompiled windows can be backfilled later.

Entrypoints: ``mr-mem-mcp`` and ``python -m mr_mem.mcp_server``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, TextIO

from mr_mem import __version__
from mr_mem.client import (
    MrMemClient,
    MrMemError,
    MrMemValidationError,
    _is_local_or_private_host,
    _NoRedirectHandler,
    _validate_base_url,
    normalize_timestamp_ms,
)
from mr_mem.contracts.compile_profile import parse_compile_profile

SUPPORTED_PROTOCOL_VERSIONS = ("2025-03-26", "2024-11-05")
DEFAULT_PROTOCOL_VERSION = "2025-03-26"
_EMPTY_META_ID = "meta:no_recorded_evidence"

log = logging.getLogger("mr_mem.mcp_server")


def _filter_empty_meta(res: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(res.get("data"), list):
        return res
    filtered = [
        item
        for item in res["data"]
        if not (isinstance(item, dict) and str(item.get("id", "")) == _EMPTY_META_ID)
    ]
    return {**res, "data": filtered}


def _normalize_messages(arguments: dict[str, Any]) -> list[dict[str, Any]]:
    raw_messages = arguments.get("messages")
    if raw_messages is None:
        content = arguments.get("content")
        if not isinstance(content, str) or not content.strip():
            raise MrMemValidationError("either 'messages' or nonempty 'content' is required")
        role = arguments.get("role", "user")
        if not isinstance(role, str) or not role.strip():
            raise MrMemValidationError("role must be a nonempty string")
        single: dict[str, Any] = {"role": role.strip(), "content": content}
        if "timestamp" in arguments and arguments["timestamp"] is not None:
            single["timestamp"] = arguments["timestamp"]
        if isinstance(arguments.get("speaker"), str) and arguments["speaker"].strip():
            single["speaker"] = arguments["speaker"].strip()
        raw_messages = [single]

    if not isinstance(raw_messages, list) or not raw_messages:
        raise MrMemValidationError("messages must be a nonempty list")

    normalized: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_messages):
        if not isinstance(item, dict):
            raise MrMemValidationError(f"messages[{idx}] must be an object")
        msg = dict(item)
        if "timestamp" in msg:
            try:
                ts_ms = normalize_timestamp_ms(msg["timestamp"])
            except ValueError as exc:
                raise MrMemValidationError(f"messages[{idx}].timestamp: {exc}") from exc
            if ts_ms is None:
                msg.pop("timestamp", None)
            else:
                msg["timestamp"] = ts_ms
        normalized.append(msg)
    return normalized


class _RemoteBackend:
    mode = "remote"

    def __init__(
        self,
        *,
        url: str,
        user_id: str,
        token_env: str | None = None,
        admin_token_env: str | None = None,
        compile_profile: str | None = None,
    ) -> None:
        self.client = MrMemClient(
            url,
            user_id=user_id,
            token_env=token_env,
            admin_token_env=admin_token_env,
            policy_profile="production_assistant",
            search_mode="path_a",
            read_profile="elastic",
        )
        self.compiler_configured: bool | None = None
        self.compile_profile: str | None = (
            parse_compile_profile(compile_profile).value if compile_profile is not None else None
        )

    def add(
        self,
        *,
        user_id: str,
        session_id: str,
        messages: list[dict[str, Any]],
        request_id: str | None = None,
        compile_profile: str | None = None,
    ) -> dict[str, Any]:
        eff_profile = compile_profile if compile_profile is not None else self.compile_profile
        return self.client.add(
            messages=messages,
            session_id=session_id,
            request_id=request_id,
            user_id=user_id,
            compile_profile=eff_profile,
        )

    def search(
        self,
        *,
        user_id: str,
        query: str,
        top_k: int = 8,
        as_of: str | None = None,
    ) -> dict[str, Any]:
        return self.client.search(
            query,
            top_k=top_k,
            as_of=as_of,
            filter_empty_meta=True,
            policy_profile="production_assistant",
            search_mode="path_a",
            read_profile="elastic",
            user_id=user_id,
        )

    def discover(
        self,
        *,
        user_id: str,
        query: str,
        top_k: int = 3,
        as_of: str | None = None,
    ) -> dict[str, Any]:
        return self.client.discover(query, top_k=top_k, as_of=as_of, user_id=user_id)

    def consolidate_sleep(
        self,
        *,
        user_id: str,
        as_of: str | None = None,
    ) -> dict[str, Any]:
        return self.client.consolidate_sleep(user_id=user_id, as_of=as_of)

    def purge(
        self,
        *,
        user_id: str,
        session_id: str | None = None,
        record_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        return self.client.purge(
            session_id=session_id,
            record_ids=record_ids,
            user_id=user_id,
        )

    def health(self) -> dict[str, Any]:
        return self.client.health()

    def close(self) -> None:
        return None


class _EmbeddedBackend:
    mode = "embedded"

    def __init__(
        self,
        *,
        config_path: str | None = None,
        data_dir: str | None = None,
        compile_profile: str | None = None,
    ) -> None:
        from dataclasses import replace as _replace

        from mr_mem_aml.config import RuntimeConfig
        from mr_mem_aml.runtime import MemoryRuntime
        from mr_mem_aml.server import RuntimeHost

        resolved_profile = (
            parse_compile_profile(compile_profile).value if compile_profile is not None else None
        )
        self.compile_profile: str | None = resolved_profile

        if config_path:
            cfg = RuntimeConfig.load(config_path)
            if resolved_profile is not None:
                cfg = _replace(cfg, compile_profile=resolved_profile)
            self.compiler_configured = True
        else:
            root = Path(data_dir).expanduser().resolve() if data_dir else (Path.home() / ".mr-mem")
            key_env = None
            for candidate in ("MR_MEM_COMPILER_API_KEY", "OPENAI_API_KEY"):
                if os.environ.get(candidate, "").strip():
                    key_env = candidate
                    break
            if key_env is not None:
                compiler_spec: dict[str, Any] = {
                    "type": "openai",
                    "base_url": os.environ.get(
                        "MR_MEM_COMPILER_BASE_URL", "https://api.openai.com/v1"
                    ),
                    "api_key_env": key_env,
                    "model": os.environ.get("MR_MEM_COMPILER_MODEL", "gpt-4o-mini"),
                }
                self.compiler_configured = True
            else:
                compiler_spec = {
                    "type": "command",
                    "argv": [sys.executable, "-c", "import sys; sys.exit(1)"],
                    "timeout": 5,
                }
                self.compiler_configured = False

            cfg = RuntimeConfig(
                data_dir=root,
                compiler=compiler_spec,
                search_mode="path_a",
                policy_profile="production_assistant",
                tenant_isolation="per_user",
                raw_base=True,
                raw_pieces=True,
                line_read={
                    "profile": "elastic",
                    "told_finds": False,
                    "readout_tokens": 110000,
                },
                keep_raw_on_compile_failure=True,
                defer_failed_windows=True,
                compile_before_search=False,
                compile_profile=resolved_profile,
            )
        self.host = RuntimeHost(MemoryRuntime, config=cfg)

    def add(
        self,
        *,
        user_id: str,
        session_id: str,
        messages: list[dict[str, Any]],
        request_id: str | None = None,
        compile_profile: str | None = None,
    ) -> dict[str, Any]:
        req_id = request_id
        if req_id is None:
            canonical = json.dumps(
                {"user_id": user_id, "session_id": session_id, "messages": messages},
                sort_keys=True,
                ensure_ascii=False,
                separators=(",", ":"),
            )
            req_id = "req-" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]
        payload: dict[str, Any] = {
            "request_id": req_id,
            "user_id": user_id,
            "session_id": session_id,
            "messages": messages,
        }
        if compile_profile is not None:
            payload["compile_profile"] = compile_profile
        return self.host.add(payload)

    def search(
        self,
        *,
        user_id: str,
        query: str,
        top_k: int = 8,
        as_of: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "user_id": user_id,
            "query": query,
            "top_k": int(top_k),
            "profile": "elastic",
        }
        if as_of is not None:
            payload["as_of"] = as_of
        res = self.host.search(payload, "path_a", policy_profile="production_assistant")
        return _filter_empty_meta(res)

    def discover(
        self,
        *,
        user_id: str,
        query: str,
        top_k: int = 3,
        as_of: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "user_id": user_id,
            "query": query,
            "top_k": int(top_k),
        }
        if as_of is not None:
            payload["as_of"] = as_of
        return self.host.discover(payload)

    def consolidate_sleep(
        self,
        *,
        user_id: str,
        as_of: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"user_id": user_id}
        if as_of is not None:
            payload["as_of"] = as_of
        return self.host.consolidate_sleep(payload)

    def purge(
        self,
        *,
        user_id: str,
        session_id: str | None = None,
        record_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"user_id": user_id}
        if session_id is not None:
            payload["session_id"] = session_id
        if record_ids is not None:
            payload["record_ids"] = list(record_ids)
        return self.host.purge(payload)

    def health(self) -> dict[str, Any]:
        return self.host.health()

    def close(self) -> None:
        self.host.close()


def _omit_none(base: dict[str, Any], **optional: Any) -> dict[str, Any]:
    return {**base, **{k: v for k, v in optional.items() if v is not None}}


def _tool_text_reply(
    req_id: Any, payload: dict[str, Any], *, is_error: bool = False
) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "result": {
            "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}],
            "isError": is_error,
        },
    }


class _TrueSpanV41BackendBase:
    """Shared TrueSpan v4.1+ payload builder & dispatch for embedded and remote MCP backends."""

    mode: str = ""
    compile_profile: str | None = None
    compiler_configured: bool | None = None

    def _dispatch(
        self,
        op: str,
        payload: dict[str, Any],
        *,
        defer_compile: bool = False,
        consensus_principal: Any = None,
    ) -> dict[str, Any]:
        raise NotImplementedError

    def add(
        self,
        *,
        user_id: str,
        session_id: str,
        messages: list[dict[str, Any]],
        request_id: str | None = None,
        compile_profile: str | None = None,
        source_kind: str | None = None,
        window_sha256: str | None = None,
        defer_compile: bool = False,
    ) -> dict[str, Any]:
        eff_prof = compile_profile if compile_profile is not None else self.compile_profile
        payload = _omit_none(
            {"user_id": user_id, "session_id": session_id, "messages": messages},
            request_id=request_id,
            compile_profile=eff_prof,
            source_kind=source_kind,
            window_sha256=window_sha256,
        )
        if defer_compile:
            payload["defer_compile"] = True
        return self._dispatch("add", payload, defer_compile=bool(defer_compile))

    def search(
        self,
        *,
        user_id: str,
        query: str,
        top_k: int = 8,
        as_of: str | None = None,
        preset: str = "v4.1_interactive",
        include_spans: bool = True,
        include_noop: bool = False,
        time_from: str | None = None,
        time_to: str | None = None,
        filter_session_id: str | None = None,
        overview_mode: str | None = None,
        include_standing: bool = True,
        standing_max_chars: int | None = None,
        include_consensus: bool | None = None,
        consensus_pools: list[str] | None = None,
        consensus_subject_prefixes: list[str] | None = None,
        consensus_max_chars: int | None = None,
        consensus_principal: Any = None,
    ) -> dict[str, Any]:
        payload = _omit_none(
            {
                "user_id": user_id,
                "query": query,
                "preset": preset,
                "include_spans": include_spans,
                "include_noop": include_noop,
                "include_standing": include_standing,
            },
            as_of=as_of,
            time_from=time_from,
            time_to=time_to,
            filter_session_id=filter_session_id,
            overview_mode=overview_mode,
            standing_max_chars=standing_max_chars,
            include_consensus=include_consensus,
            consensus_pools=consensus_pools,
            consensus_subject_prefixes=consensus_subject_prefixes,
            consensus_max_chars=consensus_max_chars,
        )
        return self._dispatch("search", payload, consensus_principal=consensus_principal)

    def sleep(
        self,
        *,
        user_id: str,
        as_of: str | None = None,
        discover_inspirations: bool | None = None,
        inspiration_mode: str | None = None,
        discover_tree_sops: bool | None = None,
        auto_wire_high_conf_after: bool | None = None,
        offline_structural_sleep: bool | None = None,
    ) -> dict[str, Any]:
        payload = _omit_none(
            {"user_id": user_id},
            as_of=as_of,
            discover_inspirations=discover_inspirations,
            inspiration_mode=inspiration_mode,
            discover_tree_sops=discover_tree_sops,
            auto_wire_high_conf_after=auto_wire_high_conf_after,
            offline_structural_sleep=offline_structural_sleep,
        )
        return self._dispatch("sleep", payload)

    def consolidate_sleep(self, *, user_id: str, as_of: str | None = None) -> dict[str, Any]:
        return self.sleep(user_id=user_id, as_of=as_of)

    def session_search(self, **kwargs: Any) -> dict[str, Any]:
        return self._dispatch("session_search", _omit_none({}, **kwargs))

    def tree(self, **kwargs: Any) -> dict[str, Any]:
        return self._dispatch("tree", _omit_none({}, **kwargs))

    def health(self) -> dict[str, Any]:
        raise NotImplementedError

    def close(self) -> None:
        return None


class _TrueSpanV41EmbeddedBackend(_TrueSpanV41BackendBase):
    """Embedded TrueSpan v4.1.1 backend over SQLiteTrueSpanRepository + DynamicSessionRuntime."""

    mode = "truespan_v41_embedded"

    def __init__(
        self,
        *,
        sqlite_path: str | None = None,
        data_dir: str | None = None,
        compile_profile: str | None = None,
        scope_compile_profiles: dict[str, str] | None = None,
        consensus_bindings: Mapping[str, Sequence[str]] | str | None = None,
        locked_user_id: str | None = None,
    ) -> None:
        from mr_mem_aml.truespan.consensus_pool import ConsensusPoolManager
        from mr_mem_aml.truespan.service import TrueSpanV41Service

        self.compiler_configured = False
        self._locked_user_id = (
            locked_user_id.strip()
            if isinstance(locked_user_id, str) and locked_user_id.strip()
            else None
        )
        if sqlite_path:
            self.service = TrueSpanV41Service(
                sqlite_path=sqlite_path,
                compile_profile=compile_profile or "legacy",
                scope_compile_profiles=scope_compile_profiles,
            )
            consensus_root = Path(sqlite_path).expanduser().resolve().parent
        else:
            self.service = TrueSpanV41Service.from_env(
                data_dir=data_dir,
                compile_profile=compile_profile,
                scope_compile_profiles=scope_compile_profiles,
            )
            consensus_root = (
                Path(data_dir).expanduser().resolve()
                if data_dir
                else self.service.repo.db_path.parent
            )
        self.consensus = ConsensusPoolManager.from_env(
            data_dir=consensus_root, bindings=consensus_bindings
        )

        def _mcp_pre_purge(uid: str, p_ids: set[str], t_ids: set[str], whole: bool) -> None:
            self.consensus.enqueue_privacy_purge(
                origin_tenant=uid, origin_sb_ids=sorted(p_ids | t_ids), is_whole_tenant=whole
            )

        def _mcp_pre_forgets(conn: Any, archived_ids: set[str], origin_tenant: str | None) -> None:
            if not archived_ids:
                return
            s_idx = self.service.repo.read_scope_index(conn)
            by_t: dict[str, set[str]] = {}
            fb = (origin_tenant or "").strip() or "default"
            for gid in archived_ids:
                sb = self.service.runtime.store.block_by_id.get(gid)
                owners = {
                    str(s_idx[sid]["u"]).strip()
                    for sid in (sb.spans if sb else ())
                    if isinstance(s_idx.get(sid), dict) and str(s_idx[sid].get("u") or "").strip()
                } or {fb}
                for ow in owners:
                    by_t.setdefault(ow, set()).add(gid)
            for ow, gids in by_t.items():
                self.consensus.enqueue_privacy_purge(origin_tenant=ow, origin_sb_ids=sorted(gids))

        self.service.set_privacy_cascade_hooks(
            pre_commit_purge_hook=_mcp_pre_purge,
            post_commit_purge_drain=self.consensus.drain_purge_outbox,
            pre_commit_forgets_hook=_mcp_pre_forgets,
            post_commit_forgets_drain=self.consensus.drain_purge_outbox,
        )

    def _build_locked_consensus_principal(self, uid: str) -> Any:
        from mr_mem_aml.truespan.security import Principal

        bound_pools = tuple(
            self.consensus.resolve_overlay_pools(
                target_user_id=uid, explicit_pools=None, principal=None
            )
        )
        return Principal(
            principal_id=f"mcp:{uid}",
            kind="scoped",
            user_ids=(uid,),
            allowed_scopes=("*",),
            capabilities=frozenset({"consensus.read"}),
            allowed_consensus_pools=bound_pools,
        )

    def _dispatch(
        self,
        op: str,
        payload: dict[str, Any],
        *,
        defer_compile: bool = False,
        consensus_principal: Any = None,
    ) -> dict[str, Any]:
        if op == "add":
            return self.service.add(payload, defer_compile=defer_compile)
        if op == "search":
            res = self.service.search(payload)
            eff_pr = consensus_principal
            if eff_pr is None and self._locked_user_id is not None:
                eff_pr = self._build_locked_consensus_principal(self._locked_user_id)
            overlay = self.consensus.build_search_overlay(
                payload,
                target_user_id=str(payload.get("user_id") or ""),
                principal=eff_pr,
            )
            if overlay is not None:
                res = dict(res)
                res["consensus_view"] = overlay
            return res
        if op == "sleep":
            return self.service.sleep(payload)
        if op == "session_search":
            return self.service.session_search(payload)
        if op == "tree":
            return self.service.tree_mount(payload)
        raise KeyError(f"unsupported truespan op: {op}")

    def health(self) -> dict[str, Any]:
        return self.service.health()

    def close(self) -> None:
        self.consensus.close()
        self.service.close()


class _TrueSpanV41RemoteBackend(_TrueSpanV41BackendBase):
    """Remote HTTP proxy targeting MR-Mem TrueSpan v4.1.1 (`/v1/memory/{add,search,sleep}`)."""

    mode = "truespan_v41_remote"

    def __init__(
        self,
        *,
        url: str,
        token_env: str | None = None,
        compile_profile: str | None = None,
        timeout: float = 30.0,
    ) -> None:
        self.base_url, self._hostname = _validate_base_url(url)
        self.token = (os.environ.get(token_env, "").strip() if token_env else "") or None
        self.compile_profile = (
            parse_compile_profile(compile_profile).value if compile_profile is not None else None
        )
        self.timeout = float(timeout)
        self.compiler_configured = None
        handlers: list[urllib.request.BaseHandler] = [_NoRedirectHandler()]
        if _is_local_or_private_host(self._hostname):
            handlers.append(urllib.request.ProxyHandler({}))
        self._opener = urllib.request.build_opener(*handlers)

    def _req(self, method: str, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        headers = {"Accept": "application/json"}
        data: bytes | None = None
        if body is not None:
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json; charset=utf-8"
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        req = urllib.request.Request(
            self.base_url + path, data=data, headers=headers, method=method
        )
        try:
            with self._opener.open(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except MrMemError:
            raise
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise MrMemError(f"HTTP {exc.code} on {path}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise MrMemError(f"Request to {path} failed: {exc.reason}") from exc

    def _dispatch(
        self,
        op: str,
        payload: dict[str, Any],
        *,
        defer_compile: bool = False,
        consensus_principal: Any = None,
    ) -> dict[str, Any]:
        return self._req("POST", f"/v1/memory/{op}", payload)

    def health(self) -> dict[str, Any]:
        return self._req("GET", "/health")


class MrMemMcpServer:
    """Line-delimited JSON-RPC 2.0 MCP server for MR-Mem."""

    def __init__(
        self,
        backend: (
            _RemoteBackend
            | _EmbeddedBackend
            | _TrueSpanV41EmbeddedBackend
            | _TrueSpanV41RemoteBackend
        ),
        *,
        user_id: str = "default",
        allow_multi_user: bool = False,
        enable_purge: bool = False,
        enable_sleep_consolidation: bool = False,
    ) -> None:
        self.backend = backend
        self.user_id = user_id
        self.allow_multi_user = bool(allow_multi_user)
        self.enable_purge = bool(enable_purge)
        self.enable_sleep_consolidation = bool(enable_sleep_consolidation)
        self._is_truespan_v41 = isinstance(backend, _TrueSpanV41BackendBase)

    def _resolve_user(self, arguments: dict[str, Any]) -> str:
        if "user_id" in arguments and arguments["user_id"] is not None:
            if not self.allow_multi_user:
                if str(arguments["user_id"]) != self.user_id:
                    raise MrMemValidationError(
                        "cross-tenant user_id override is disabled (single-tenant lock active)"
                    )
                return self.user_id
            uid = arguments["user_id"]
            if not isinstance(uid, str) or not uid.strip():
                raise MrMemValidationError("user_id must be a nonempty string")
            return uid.strip()
        return self.user_id

    def _tool_definitions(self) -> list[dict[str, Any]]:
        def _with_user(props: dict[str, Any]) -> dict[str, Any]:
            if self.allow_multi_user:
                return {
                    "user_id": {
                        "type": "string",
                        "description": f"Target tenant user_id (default: {self.user_id})",
                    },
                    **props,
                }
            return props

        if self._is_truespan_v41:
            return [
                {
                    "name": "memory_add",
                    "description": (
                        "Persist conversation turns or a single note into MR-Mem TrueSpan SQLite "
                        "WAL with scope-aware CompileProfile routing, source_kind tagging, and "
                        "idempotent window_sha256 deduplication. Supports defer_compile for "
                        "<50ms zero-LLM fast persistence immediately searchable via "
                        "memory_session_search."
                    ),
                    "annotations": {
                        "readOnlyHint": False,
                        "destructiveHint": False,
                        "idempotentHint": False,
                        "openWorldHint": False,
                    },
                    "inputSchema": {
                        "type": "object",
                        "properties": _with_user(
                            {
                                "messages": {
                                    "type": "array",
                                    "items": {"type": "object"},
                                    "description": (
                                        "Ordered list of {role, content, timestamp?, speaker?} "
                                        "turns to persist."
                                    ),
                                },
                                "content": {
                                    "type": "string",
                                    "description": (
                                        "Single-message text shortcut when omitting messages."
                                    ),
                                },
                                "role": {
                                    "type": "string",
                                    "default": "user",
                                    "description": (
                                        "Speaker role for single-message shortcut (default: user)."
                                    ),
                                },
                                "timestamp": {
                                    "description": (
                                        "Optional Unix ms integer or timezone-aware ISO-8601 "
                                        "timestamp for the single-message shortcut."
                                    )
                                },
                                "speaker": {
                                    "type": "string",
                                    "description": (
                                        "Optional named speaker label for multi-speaker chats."
                                    ),
                                },
                                "session_id": {
                                    "type": "string",
                                    "default": "mcp",
                                    "description": (
                                        "Logical conversation/session identifier (default: mcp)."
                                    ),
                                },
                                "request_id": {
                                    "type": "string",
                                    "description": "Optional caller-supplied idempotency key.",
                                },
                                "window_sha256": {
                                    "type": "string",
                                    "description": (
                                        "Optional content digest for idempotent micro-window dedup."
                                    ),
                                },
                                "compile_profile": {
                                    "type": "string",
                                    "enum": ["work", "companion", "legacy"],
                                    "description": (
                                        "Optional compile profile override "
                                        "(work, companion, legacy)."
                                    ),
                                },
                                "source_kind": {
                                    "type": "string",
                                    "enum": [
                                        "user_authored",
                                        "pasted_external",
                                        "tool_log",
                                        "longform_essay",
                                    ],
                                    "description": (
                                        "Origin classification controlling span slicing "
                                        "and provenance."
                                    ),
                                },
                                "defer_compile": {
                                    "type": "boolean",
                                    "default": False,
                                    "description": (
                                        "Fast WAL span persistence (< 50ms, 0 LLM calls) with "
                                        "immediate session_search recall and deferred compile."
                                    ),
                                },
                            }
                        ),
                        "additionalProperties": False,
                    },
                },
                {
                    "name": "memory_search",
                    "description": (
                        "Search MR-Mem TrueSpan long-term semantic memory with verbatim raw-span "
                        "grounding, whitened Null-Z scoring, standing preferences, bitemporal "
                        "as_of cutoffs, and episodic time-window replay."
                    ),
                    "annotations": {
                        "readOnlyHint": True,
                        "destructiveHint": False,
                        "idempotentHint": True,
                        "openWorldHint": False,
                    },
                    "inputSchema": {
                        "type": "object",
                        "properties": _with_user(
                            {
                                "query": {
                                    "type": "string",
                                    "description": (
                                        "Natural-language query (optional for time-window replay)."
                                    ),
                                },
                                "preset": {
                                    "type": "string",
                                    "enum": ["v4.1_benchmark", "v4.1_interactive"],
                                    "default": "v4.1_interactive",
                                    "description": (
                                        "Readout preset: v4.1_interactive (chat) "
                                        "or v4.1_benchmark (eval)."
                                    ),
                                },
                                "as_of": {
                                    "type": "string",
                                    "description": (
                                        "Optional timezone-aware ISO-8601 bitemporal cutoff."
                                    ),
                                },
                                "include_spans": {
                                    "type": "boolean",
                                    "default": True,
                                    "description": (
                                        "Return exact raw source spans alongside compiled blocks."
                                    ),
                                },
                                "include_noop": {
                                    "type": "boolean",
                                    "default": False,
                                    "description": "Include uncompiled/no-op spans during replay.",
                                },
                                "time_from": {
                                    "type": "string",
                                    "description": "Optional inclusive ISO-8601 replay start.",
                                },
                                "time_to": {
                                    "type": "string",
                                    "description": "Optional inclusive ISO-8601 replay end.",
                                },
                                "filter_session_id": {
                                    "type": "string",
                                    "description": "Restrict results to a single session_id.",
                                },
                                "overview_mode": {
                                    "type": "string",
                                    "enum": ["auto", "always", "off"],
                                    "default": "auto",
                                    "description": (
                                        "Whether to prepend a compact project/timeline overview."
                                    ),
                                },
                                "include_standing": {
                                    "type": "boolean",
                                    "default": True,
                                    "description": "Include active standing user preferences slot.",
                                },
                                "standing_max_chars": {
                                    "type": "integer",
                                    "minimum": 0,
                                    "description": (
                                        "Optional character cap for the standing preferences slot."
                                    ),
                                },
                                "include_consensus": {
                                    "type": "boolean",
                                    "default": True,
                                    "description": (
                                        "Include authorized consensus_view overlay "
                                        "slot when bound or requested."
                                    ),
                                },
                                "consensus_pools": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                    "description": "Explicit consensus pool IDs to overlay.",
                                },
                                "consensus_subject_prefixes": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                    "description": (
                                        "Deterministic subject prefixes for "
                                        "100%-recall boundary/incident lookup."
                                    ),
                                },
                                "consensus_max_chars": {
                                    "type": "integer",
                                    "minimum": 200,
                                    "description": (
                                        "Optional character budget cap for consensus_view."
                                    ),
                                },
                            }
                        ),
                        "required": [],
                        "additionalProperties": False,
                    },
                },
                {
                    "name": "memory_sleep",
                    "description": (
                        "Run zero-LLM consolidate_sleep(), persist SQLite WAL runtime state, "
                        "and execute all 5 SQL verify_integrity() checks."
                    ),
                    "annotations": {
                        "readOnlyHint": False,
                        "destructiveHint": False,
                        "idempotentHint": True,
                        "openWorldHint": False,
                    },
                    "inputSchema": {
                        "type": "object",
                        "properties": _with_user(
                            {
                                "as_of": {
                                    "type": "string",
                                    "description": (
                                        "Optional timezone-aware ISO-8601 consolidation timestamp."
                                    ),
                                },
                                "discover_inspirations": {
                                    "type": "boolean",
                                    "description": (
                                        "Run Phase-2 stretch consolidation & inspiration discovery."
                                    ),
                                },
                                "inspiration_mode": {
                                    "type": "string",
                                    "enum": ["daydream", "dream"],
                                    "description": "Inspiration discovery budget mode.",
                                },
                                "discover_tree_sops": {
                                    "type": "boolean",
                                    "description": (
                                        "Induce & prune ProjectTree ModuleSOPs during sleep."
                                    ),
                                },
                                "auto_wire_high_conf_after": {
                                    "type": "boolean",
                                    "description": (
                                        "Auto-wire high-confidence cross-session after edges."
                                    ),
                                },
                                "offline_structural_sleep": {
                                    "type": "boolean",
                                    "description": (
                                        "Opt-in zero-LLM Stage-D offline structural linking."
                                    ),
                                },
                            }
                        ),
                        "additionalProperties": False,
                    },
                },
                {
                    "name": "memory_status",
                    "description": (
                        "Inspect MR-Mem TrueSpan runtime mode (embedded or remote), active "
                        "tenant scope, SQLite WAL health, and compiler/decision gate telemetry."
                    ),
                    "annotations": {
                        "readOnlyHint": True,
                        "destructiveHint": False,
                        "idempotentHint": True,
                        "openWorldHint": False,
                    },
                    "inputSchema": {
                        "type": "object",
                        "properties": {},
                        "additionalProperties": False,
                    },
                },
                {
                    "name": "memory_session_search",
                    "description": (
                        "Zero-LLM literal, keyword, regex, time-window, or message-coordinate "
                        "search over unsealed raw session history (including uncompiled details "
                        "and recent turns) with adjacent Q&A context turns "
                        "(无需外部宿主另备本地会话搜索)."
                    ),
                    "annotations": {
                        "readOnlyHint": True,
                        "destructiveHint": False,
                        "idempotentHint": True,
                        "openWorldHint": False,
                    },
                    "inputSchema": {
                        "type": "object",
                        "properties": _with_user(
                            {
                                "query": {
                                    "type": "string",
                                    "default": "",
                                    "description": (
                                        "Substring, keyword, or regex pattern "
                                        "(empty allowed with time/recent filters)."
                                    ),
                                },
                                "match_mode": {
                                    "type": "string",
                                    "enum": ["hybrid", "literal", "regex"],
                                    "default": "hybrid",
                                    "description": (
                                        "Matching mode: hybrid (BM25 + literal), "
                                        "exact literal, or regex."
                                    ),
                                },
                                "session_id": {
                                    "type": "string",
                                    "description": "Restrict recall to a specific session_id.",
                                },
                                "time_from": {
                                    "type": "string",
                                    "description": "Optional inclusive ISO-8601 start timestamp.",
                                },
                                "time_to": {
                                    "type": "string",
                                    "description": "Optional inclusive ISO-8601 end timestamp.",
                                },
                                "msg_from": {
                                    "oneOf": [{"type": "string"}, {"type": "integer"}],
                                    "description": "Optional starting message coordinate or ID.",
                                },
                                "msg_to": {
                                    "oneOf": [{"type": "string"}, {"type": "integer"}],
                                    "description": "Optional ending message coordinate or ID.",
                                },
                                "recent_turns": {
                                    "type": "integer",
                                    "minimum": 1,
                                    "maximum": 200,
                                    "description": (
                                        "Return the N most recent raw turns for latest context."
                                    ),
                                },
                                "context_turns": {
                                    "type": "integer",
                                    "minimum": 0,
                                    "maximum": 3,
                                    "default": 1,
                                    "description": (
                                        "Adjacent turns to include before/after each match (0-3)."
                                    ),
                                },
                                "roles": {
                                    "type": "array",
                                    "items": {
                                        "type": "string",
                                        "enum": ["user", "assistant", "system", "tool"],
                                    },
                                    "description": (
                                        "Optional speaker role filter "
                                        "(user, assistant, system, tool)."
                                    ),
                                },
                                "as_of": {
                                    "type": "string",
                                    "description": (
                                        "Optional timezone-aware ISO-8601 bitemporal cutoff."
                                    ),
                                },
                                "limit": {
                                    "type": "integer",
                                    "minimum": 1,
                                    "maximum": 100,
                                    "default": 12,
                                    "description": (
                                        "Maximum matched context windows to return (default 12)."
                                    ),
                                },
                                "max_chars": {
                                    "type": "integer",
                                    "minimum": 200,
                                    "maximum": 64000,
                                    "default": 8000,
                                    "description": (
                                        "Total character budget across returned windows "
                                        "(default 8000)."
                                    ),
                                },
                            }
                        ),
                        "additionalProperties": False,
                    },
                },
                {
                    "name": "memory_tree",
                    "description": (
                        "Mount a prefix-cache-aligned ProjectTree v2 subtree for a repo/module: "
                        "trunk_contracts, repo_guardrails_and_analogies, module_guardrails "
                        "(SOPs + scars), and active_frontier (0 LLM, read-only)."
                    ),
                    "annotations": {
                        "readOnlyHint": True,
                        "destructiveHint": False,
                        "idempotentHint": True,
                        "openWorldHint": False,
                    },
                    "inputSchema": {
                        "type": "object",
                        "properties": _with_user(
                            {
                                "scope": {
                                    "type": "string",
                                    "description": (
                                        "Optional project scope filter (e.g. work:mr-mem)."
                                    ),
                                },
                                "profile_mode": {
                                    "type": "string",
                                    "enum": ["auto", "work", "companion"],
                                    "default": "auto",
                                },
                                "stable_key": {
                                    "type": "string",
                                    "description": (
                                        "Optional stable tree key (e.g. pt_work_mr_mem)."
                                    ),
                                },
                                "module_hints": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                    "description": (
                                        "File paths or symbols for module guardrail matching."
                                    ),
                                },
                                "query": {"type": "string", "default": ""},
                                "include_analogies": {"type": "boolean", "default": True},
                                "include_frontier": {"type": "boolean", "default": True},
                                "include_tentative_run_id": {"type": "string"},
                                "max_contracts": {"type": "integer", "minimum": 0, "maximum": 64},
                                "max_scars": {"type": "integer", "minimum": 0, "maximum": 64},
                                "max_frontier": {"type": "integer", "minimum": 0, "maximum": 64},
                                "as_of": {"type": "string"},
                                "disallow_raw_spans": {"type": "boolean", "default": False},
                            }
                        ),
                        "required": [],
                        "additionalProperties": False,
                    },
                },
            ]

        tools: list[dict[str, Any]] = [
            {
                "name": "memory_search",
                "description": (
                    "Search MR-Mem long-term memory for a query using elastic Path A readout. "
                    "Reads latest frontier by default (as_of omitted) and filters empty meta."
                ),
                "annotations": {
                    "readOnlyHint": True,
                    "destructiveHint": False,
                    "idempotentHint": True,
                    "openWorldHint": False,
                },
                "inputSchema": {
                    "type": "object",
                    "properties": _with_user(
                        {
                            "query": {"type": "string", "description": "Search query."},
                            "top_k": {
                                "type": "integer",
                                "default": 8,
                                "minimum": 1,
                                "maximum": 100,
                                "description": "Maximum results to return (default 8).",
                            },
                            "as_of": {
                                "type": "string",
                                "description": (
                                    "Optional timezone-aware ISO-8601 bitemporal cutoff. "
                                    "Omit to read the latest frontier."
                                ),
                            },
                        }
                    ),
                    "required": ["query"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "memory_add",
                "description": (
                    "Store new conversation messages or a single note in MR-Mem. "
                    "Accepts Unix ms or timezone-aware ISO-8601 timestamps."
                ),
                "annotations": {
                    "readOnlyHint": False,
                    "destructiveHint": False,
                    "idempotentHint": False,
                    "openWorldHint": False,
                },
                "inputSchema": {
                    "type": "object",
                    "properties": _with_user(
                        {
                            "messages": {
                                "type": "array",
                                "description": "List of {role, content, timestamp?, speaker?}.",
                                "items": {"type": "object"},
                            },
                            "content": {
                                "type": "string",
                                "description": "Shortcut for adding a single message.",
                            },
                            "role": {
                                "type": "string",
                                "default": "user",
                                "description": "Role for single-message shortcut (default: user).",
                            },
                            "timestamp": {
                                "description": (
                                    "Optional Unix ms integer or timezone-aware ISO-8601 string."
                                )
                            },
                            "speaker": {"type": "string"},
                            "session_id": {
                                "type": "string",
                                "default": "mcp",
                                "description": "Session identifier (default: mcp).",
                            },
                            "request_id": {
                                "type": "string",
                                "description": "Optional idempotency request_id.",
                            },
                            "compile_profile": {
                                "type": "string",
                                "enum": ["work", "companion", "legacy"],
                                "description": (
                                    "Optional per-request compile profile override "
                                    "(work, companion, legacy)."
                                ),
                            },
                        }
                    ),
                    "additionalProperties": False,
                },
            },
            {
                "name": "memory_discover",
                "description": (
                    "Orthogonal V_logic retrieval for troubleshooting, architecture, and "
                    "causal mechanism recall."
                ),
                "annotations": {
                    "readOnlyHint": True,
                    "destructiveHint": False,
                    "idempotentHint": True,
                    "openWorldHint": False,
                },
                "inputSchema": {
                    "type": "object",
                    "properties": _with_user(
                        {
                            "query": {"type": "string", "description": "Discovery query."},
                            "top_k": {
                                "type": "integer",
                                "default": 3,
                                "minimum": 1,
                                "maximum": 50,
                            },
                            "as_of": {
                                "type": "string",
                                "description": "Optional timezone-aware ISO-8601 cutoff.",
                            },
                        }
                    ),
                    "required": ["query"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "memory_status",
                "description": "Inspect MR-Mem connection mode, tenant scope, and runtime health.",
                "annotations": {
                    "readOnlyHint": True,
                    "destructiveHint": False,
                    "idempotentHint": True,
                    "openWorldHint": False,
                },
                "inputSchema": {
                    "type": "object",
                    "properties": {},
                    "additionalProperties": False,
                },
            },
        ]

        if self.enable_sleep_consolidation:
            tools.append(
                {
                    "name": "memory_consolidate_sleep",
                    "description": (
                        "Run zero-LLM Stage D sleep consolidation (BitemporalA4RRuntime) "
                        "to refresh cross-session trajectory siblings and surface drift pairs."
                    ),
                    "annotations": {
                        "readOnlyHint": False,
                        "destructiveHint": False,
                        "idempotentHint": True,
                        "openWorldHint": False,
                    },
                    "inputSchema": {
                        "type": "object",
                        "properties": _with_user(
                            {
                                "as_of": {
                                    "type": "string",
                                    "description": "Optional timezone-aware ISO-8601 cutoff.",
                                },
                            }
                        ),
                        "additionalProperties": False,
                    },
                }
            )
        if self.enable_purge:
            tools.append(
                {
                    "name": "memory_purge",
                    "description": (
                        "Irreversible six-layer physical cascade purge by session_id, "
                        "record_ids, or entire user (requires confirm_entire_user=true)."
                    ),
                    "annotations": {
                        "readOnlyHint": False,
                        "destructiveHint": True,
                        "idempotentHint": True,
                        "openWorldHint": False,
                    },
                    "inputSchema": {
                        "type": "object",
                        "properties": _with_user(
                            {
                                "session_id": {"type": "string"},
                                "record_ids": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                },
                                "confirm_entire_user": {
                                    "type": "boolean",
                                    "default": False,
                                    "description": (
                                        "Must be true when purging all data for a user."
                                    ),
                                },
                            }
                        ),
                        "additionalProperties": False,
                    },
                }
            )
        return tools

    @staticmethod
    def _parse_consensus_search_args(
        arguments: dict[str, Any],
    ) -> tuple[bool | None, list[str] | None, list[str] | None, int | None]:
        raw_ic = arguments.get("include_consensus")
        if raw_ic is not None and not isinstance(raw_ic, bool):
            raise MrMemValidationError("include_consensus must be a boolean")
        raw_cp = arguments.get("consensus_pools")
        cp: list[str] | None = None
        if raw_cp is not None:
            if not isinstance(raw_cp, list) or any(
                not isinstance(p, str) or not p.strip() for p in raw_cp
            ):
                raise MrMemValidationError("consensus_pools must be a list of nonempty strings")
            cp = [p.strip() for p in raw_cp]
        raw_pf = arguments.get("consensus_subject_prefixes")
        pf: list[str] | None = None
        if raw_pf is not None:
            if not isinstance(raw_pf, list) or any(
                not isinstance(p, str) or not p.strip() for p in raw_pf
            ):
                raise MrMemValidationError(
                    "consensus_subject_prefixes must be a list of nonempty strings"
                )
            pf = [p.strip() for p in raw_pf]
        raw_mc = arguments.get("consensus_max_chars")
        if raw_mc is not None and (
            isinstance(raw_mc, bool) or not isinstance(raw_mc, int) or raw_mc < 200
        ):
            raise MrMemValidationError("consensus_max_chars must be an integer >= 200")
        return raw_ic, cp, pf, raw_mc

    def _call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name == "memory_search":
            uid = self._resolve_user(arguments)
            time_from = arguments.get("time_from")
            time_to = arguments.get("time_to")
            has_tw = bool(
                (isinstance(time_from, str) and time_from.strip())
                or (isinstance(time_to, str) and time_to.strip())
            )
            query = arguments.get("query")
            if self._is_truespan_v41 and has_tw and query is None:
                query = ""
            if not isinstance(query, str) or (
                not query.strip() and not (self._is_truespan_v41 and has_tw)
            ):
                raise MrMemValidationError("query must be a nonempty string")
            as_of = arguments.get("as_of")
            if self._is_truespan_v41:
                preset = arguments.get("preset", "v4.1_interactive")
                inc_c, c_pools, c_prefixes, c_max_chars = self._parse_consensus_search_args(
                    arguments
                )
                c_principal = (
                    self.backend._build_locked_consensus_principal(uid)
                    if (
                        not self.allow_multi_user
                        and isinstance(self.backend, _TrueSpanV41EmbeddedBackend)
                    )
                    else None
                )
                return self.backend.search(
                    user_id=uid,
                    query=query,
                    as_of=as_of,
                    preset=str(preset),
                    include_spans=bool(arguments.get("include_spans", True)),
                    include_noop=bool(arguments.get("include_noop", False)),
                    time_from=str(time_from) if time_from is not None else None,
                    time_to=str(time_to) if time_to is not None else None,
                    filter_session_id=(
                        str(arguments["filter_session_id"])
                        if arguments.get("filter_session_id") is not None
                        else None
                    ),
                    overview_mode=(
                        str(arguments["overview_mode"])
                        if arguments.get("overview_mode") is not None
                        else None
                    ),
                    include_standing=bool(arguments.get("include_standing", True)),
                    standing_max_chars=(
                        int(arguments["standing_max_chars"])
                        if arguments.get("standing_max_chars") is not None
                        else None
                    ),
                    include_consensus=inc_c,
                    consensus_pools=c_pools,
                    consensus_subject_prefixes=c_prefixes,
                    consensus_max_chars=c_max_chars,
                    consensus_principal=c_principal,
                )
            top_k = arguments.get("top_k", 8)
            if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
                raise MrMemValidationError("top_k must be an integer >= 1")
            return self.backend.search(user_id=uid, query=query, top_k=top_k, as_of=as_of)

        if name == "memory_add":
            uid = self._resolve_user(arguments)
            session_id = arguments.get("session_id", "mcp")
            if not isinstance(session_id, str) or not session_id.strip():
                raise MrMemValidationError("session_id must be a nonempty string")
            request_id = arguments.get("request_id")
            if request_id is not None and (
                not isinstance(request_id, str) or not request_id.strip()
            ):
                raise MrMemValidationError("request_id must be a nonempty string")
            compile_profile = arguments.get("compile_profile")
            if compile_profile is not None:
                if not isinstance(compile_profile, str) or not compile_profile.strip():
                    raise MrMemValidationError("compile_profile must be a nonempty string")
                try:
                    compile_profile = parse_compile_profile(compile_profile).value
                except ValueError as exc:
                    raise MrMemValidationError(str(exc)) from exc
            messages = _normalize_messages(arguments)
            add_kwargs: dict[str, Any] = {
                "user_id": uid,
                "session_id": session_id,
                "messages": messages,
                "request_id": request_id,
            }
            if compile_profile is not None:
                add_kwargs["compile_profile"] = compile_profile
            if self._is_truespan_v41:
                if arguments.get("source_kind") is not None:
                    add_kwargs["source_kind"] = str(arguments["source_kind"])
                if arguments.get("window_sha256") is not None:
                    add_kwargs["window_sha256"] = str(arguments["window_sha256"])
                if arguments.get("defer_compile") is not None:
                    raw_dc = arguments["defer_compile"]
                    if not isinstance(raw_dc, bool):
                        raise MrMemValidationError("defer_compile must be a boolean")
                    add_kwargs["defer_compile"] = raw_dc
            return self.backend.add(**add_kwargs)

        if name == "memory_sleep":
            uid = self._resolve_user(arguments)
            as_of = arguments.get("as_of")
            if as_of is not None and (not isinstance(as_of, str) or not as_of.strip()):
                raise MrMemValidationError("as_of must be a nonempty ISO-8601 string")
            if hasattr(self.backend, "sleep"):
                sl_kwargs: dict[str, Any] = {"user_id": uid, "as_of": as_of}
                for key in (
                    "discover_inspirations",
                    "inspiration_mode",
                    "discover_tree_sops",
                    "auto_wire_high_conf_after",
                    "offline_structural_sleep",
                ):
                    if key in arguments and arguments[key] is not None:
                        sl_kwargs[key] = arguments[key]
                return self.backend.sleep(**sl_kwargs)
            return self.backend.consolidate_sleep(user_id=uid, as_of=as_of)

        if name == "memory_discover":
            uid = self._resolve_user(arguments)
            query = arguments.get("query")
            if not isinstance(query, str) or not query.strip():
                raise MrMemValidationError("query must be a nonempty string")
            top_k = arguments.get("top_k", 3)
            if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
                raise MrMemValidationError("top_k must be an integer >= 1")
            as_of = arguments.get("as_of")
            return self.backend.discover(user_id=uid, query=query, top_k=top_k, as_of=as_of)

        if name == "memory_consolidate_sleep":
            uid = self._resolve_user(arguments)
            as_of = arguments.get("as_of")
            if as_of is not None and (not isinstance(as_of, str) or not as_of.strip()):
                raise MrMemValidationError("as_of must be a nonempty ISO-8601 string")
            return self.backend.consolidate_sleep(user_id=uid, as_of=as_of)

        if name == "memory_status":
            return {
                "mode": self.backend.mode,
                "user_id": self.user_id,
                "allow_multi_user": self.allow_multi_user,
                "purge_enabled": self.enable_purge,
                "compiler_configured": self.backend.compiler_configured,
                "health": self.backend.health(),
            }

        if name == "memory_purge":
            if not self.enable_purge:
                raise MrMemValidationError(
                    "memory_purge is disabled; start mr-mem-mcp with --enable-purge"
                )
            uid = self._resolve_user(arguments)
            session_id = arguments.get("session_id")
            record_ids = arguments.get("record_ids")
            confirm_entire_user = arguments.get("confirm_entire_user", False)
            if session_id is None and not record_ids:
                if confirm_entire_user is not True:
                    raise MrMemValidationError(
                        "purging an entire user requires confirm_entire_user=true"
                    )
            return self.backend.purge(
                user_id=uid,
                session_id=session_id,
                record_ids=record_ids,
            )

        if name == "memory_tree":
            if not self._is_truespan_v41 or not hasattr(self.backend, "tree"):
                raise MrMemValidationError("memory_tree requires truespan_v41 engine mode")
            uid = self._resolve_user(arguments)
            tm_kwargs: dict[str, Any] = {"user_id": uid}
            for key in (
                "scope",
                "profile_mode",
                "stable_key",
                "module_hints",
                "query",
                "include_analogies",
                "include_frontier",
                "include_tentative_run_id",
                "max_contracts",
                "max_scars",
                "max_frontier",
                "as_of",
                "disallow_raw_spans",
            ):
                if key in arguments and arguments[key] is not None:
                    tm_kwargs[key] = arguments[key]
            return self.backend.tree(**tm_kwargs)

        if name == "memory_session_search":
            if not self._is_truespan_v41 or not hasattr(self.backend, "session_search"):
                raise MrMemValidationError(
                    "memory_session_search requires truespan_v41 engine mode"
                )
            uid = self._resolve_user(arguments)
            ss_kwargs: dict[str, Any] = {"user_id": uid}
            for key in (
                "query",
                "match_mode",
                "session_id",
                "time_from",
                "time_to",
                "msg_from",
                "msg_to",
                "recent_turns",
                "context_turns",
                "roles",
                "as_of",
                "limit",
                "max_chars",
            ):
                if key in arguments and arguments[key] is not None:
                    ss_kwargs[key] = arguments[key]
            return self.backend.session_search(**ss_kwargs)

        raise KeyError(f"unknown tool: {name}")

    def handle_message(self, message: dict[str, Any]) -> dict[str, Any] | None:
        if not isinstance(message, dict):
            return {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32600, "message": "Invalid Request"},
            }
        req_id = message.get("id")
        method = message.get("method")
        params = message.get("params") or {}

        # Notifications have no id and require no reply.
        if isinstance(method, str) and method.startswith("notifications/"):
            return None
        if method == "notifications/initialized":
            return None

        if not isinstance(method, str):
            if req_id is None:
                return None
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32600, "message": "Invalid Request: missing method"},
            }

        if method == "initialize":
            client_version = params.get("protocolVersion") if isinstance(params, dict) else None
            negotiated = (
                client_version
                if client_version in SUPPORTED_PROTOCOL_VERSIONS
                else DEFAULT_PROTOCOL_VERSION
            )
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": negotiated,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "mr-mem-mcp", "version": __version__},
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"tools": self._tool_definitions()},
            }

        if method == "tools/call":
            if not isinstance(params, dict):
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": "Invalid params"},
                }
            tool_name = params.get("name")
            arguments = params.get("arguments") or {}
            if not isinstance(tool_name, str) or not isinstance(arguments, dict):
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": "Invalid tool call params"},
                }
            try:
                return _tool_text_reply(req_id, self._call_tool(tool_name, arguments))
            except KeyError as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": str(exc)},
                }
            except (MrMemError, ValueError) as exc:
                return _tool_text_reply(req_id, {"error": str(exc)}, is_error=True)
            except Exception as exc:  # noqa: BLE001 - MCP tool boundary
                log.exception("tool %s failed", tool_name)
                return _tool_text_reply(
                    req_id, {"error": f"{type(exc).__name__}: {exc}"}, is_error=True
                )

        if req_id is None:
            return None
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def serve_stdio(self, stdin: TextIO, stdout: TextIO) -> int:
        try:
            for raw_line in stdin:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError as exc:
                    reply: dict[str, Any] | None = {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {"code": -32700, "message": f"Parse error: {exc}"},
                    }
                else:
                    reply = self.handle_message(msg)
                if reply is not None:
                    stdout.write(json.dumps(reply, ensure_ascii=False) + "\n")
                    stdout.flush()
            return 0
        finally:
            self.backend.close()


def _env_truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def main(argv: list[str] | None = None) -> int:
    # Lock stdio to UTF-8 and keep all logs strictly on stderr.
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(
        stream=sys.stderr,
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    parser = argparse.ArgumentParser(prog="mr-mem-mcp")
    parser.add_argument(
        "--url",
        default=os.environ.get("MR_MEM_URL"),
        help="Remote mr-mem-aml HTTP URL (env: MR_MEM_URL)",
    )
    parser.add_argument(
        "--token-env",
        default=os.environ.get("MR_MEM_TOKEN_ENV", "MR_MEM_TOKEN"),
        help="Env var name holding remote bearer token (default: MR_MEM_TOKEN)",
    )
    parser.add_argument(
        "--admin-token-env",
        default=os.environ.get("MR_MEM_ADMIN_TOKEN_ENV", "MR_MEM_ADMIN_TOKEN"),
        help="Env var name holding remote admin token (default: MR_MEM_ADMIN_TOKEN)",
    )
    parser.add_argument(
        "--config",
        default=os.environ.get("MR_MEM_CONFIG"),
        help="Embedded mode: path to RuntimeConfig JSON (env: MR_MEM_CONFIG)",
    )
    parser.add_argument(
        "--data-dir",
        default=os.environ.get("MR_MEM_DATA_DIR"),
        help="Embedded mode: data directory (default: ~/.mr-mem, env: MR_MEM_DATA_DIR)",
    )
    parser.add_argument(
        "--user-id",
        default=os.environ.get("MR_MEM_USER_ID", "default"),
        help="Locked tenant user_id (default: default, env: MR_MEM_USER_ID)",
    )
    parser.add_argument(
        "--allow-multi-user",
        action="store_true",
        help="Expose user_id parameter on MCP tools for multi-tenant operation",
    )
    parser.add_argument(
        "--compile-profile",
        choices=("work", "companion", "legacy"),
        default=(os.environ.get("MR_MEM_COMPILE_PROFILE") or "").strip().lower() or None,
        help="Compile profile override: work, companion, or legacy (env: MR_MEM_COMPILE_PROFILE)",
    )
    parser.add_argument(
        "--enable-purge",
        action="store_true",
        default=_env_truthy("MR_MEM_MCP_ENABLE_PURGE"),
        help="Expose destructive memory_purge tool (env: MR_MEM_MCP_ENABLE_PURGE=1)",
    )
    parser.add_argument(
        "--enable-sleep-consolidation",
        action="store_true",
        default=_env_truthy("MR_MEM_MCP_ENABLE_SLEEP_CONSOLIDATION"),
        help=(
            "List zero-LLM memory_consolidate_sleep tool in tools/list "
            "(env: MR_MEM_MCP_ENABLE_SLEEP_CONSOLIDATION=1)"
        ),
    )
    parser.add_argument(
        "--engine-mode",
        choices=("legacy", "truespan_v41"),
        default=(os.environ.get("MR_MEM_ENGINE_MODE") or "legacy").strip().lower(),
        help="Engine mode: legacy (default v0.2.1) or truespan_v41 (env: MR_MEM_ENGINE_MODE)",
    )
    parser.add_argument(
        "--sqlite-path",
        default=os.environ.get("MR_MEM_SQLITE_PATH"),
        help="SQLite WAL path for embedded truespan_v41 mode (env: MR_MEM_SQLITE_PATH)",
    )
    parser.add_argument(
        "--scope-profiles-json",
        default=os.environ.get("MR_MEM_SCOPE_PROFILES_JSON"),
        help="Scope-to-compile-profile JSON map (env: MR_MEM_SCOPE_PROFILES_JSON)",
    )
    args = parser.parse_args(argv)

    scope_profiles: dict[str, str] | None = None
    if args.scope_profiles_json and args.scope_profiles_json.strip():
        parsed_sp = json.loads(args.scope_profiles_json)
        if not isinstance(parsed_sp, dict):
            raise SystemExit("MR_MEM_SCOPE_PROFILES_JSON must be a JSON object")
        scope_profiles = {str(k): str(v) for k, v in parsed_sp.items()}

    if args.engine_mode == "truespan_v41":
        if args.url:
            backend: (
                _RemoteBackend
                | _EmbeddedBackend
                | _TrueSpanV41EmbeddedBackend
                | _TrueSpanV41RemoteBackend
            ) = _TrueSpanV41RemoteBackend(
                url=args.url,
                token_env=args.token_env,
                compile_profile=args.compile_profile,
            )
        else:
            backend = _TrueSpanV41EmbeddedBackend(
                sqlite_path=args.sqlite_path,
                data_dir=args.data_dir,
                compile_profile=args.compile_profile,
                scope_compile_profiles=scope_profiles,
                locked_user_id=(None if args.allow_multi_user else args.user_id),
            )
    elif args.url:
        backend = _RemoteBackend(
            url=args.url,
            user_id=args.user_id,
            token_env=args.token_env,
            admin_token_env=args.admin_token_env,
            compile_profile=args.compile_profile,
        )
    else:
        backend = _EmbeddedBackend(
            config_path=args.config,
            data_dir=args.data_dir,
            compile_profile=args.compile_profile,
        )

    server = MrMemMcpServer(
        backend,
        user_id=args.user_id,
        allow_multi_user=args.allow_multi_user,
        enable_purge=args.enable_purge,
        enable_sleep_consolidation=args.enable_sleep_consolidation,
    )
    return server.serve_stdio(sys.stdin, sys.stdout)


if __name__ == "__main__":
    sys.exit(main())
