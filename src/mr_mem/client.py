"""Official zero-dependency Python client SDK for MR-Mem.

Aligned with Mind-Runtime production contracts:
- Automatic Unix-millisecond timestamp normalization (int/float/datetime/ISO-8601)
  with omitted ``timestamp`` preserved as ``time_given=False``.
- ``read_profile="elastic"`` injected on ``/search`` under ``path_a``, never on ``/discover``.
- Frontier default reads (``as_of=None``) with optional bitemporal cutoff.
- Dual-token privilege separation (``token`` / ``admin_token`` with graceful fallback).
- Loopback / private-network proxy bypass and redirect rejection.
"""

from __future__ import annotations

import hashlib
import ipaddress
import json
import math
import os
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

_UNSET: Any = object()
_EMPTY_META_ID = "meta:no_recorded_evidence"


class MrMemError(RuntimeError):
    """Base error raised by ``MrMemClient``."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class MrMemUnavailable(MrMemError):
    """Network failure, timeout, redirect rejection, or HTTP 5xx."""


class MrMemAuthError(MrMemError):
    """Authentication or authorization failure (HTTP 401/403)."""


class MrMemValidationError(MrMemError):
    """Client-side or server-side request validation failure (HTTP 400/422)."""


def normalize_timestamp_ms(value: object) -> int | None:
    """Normalize a timestamp to Unix milliseconds ``int``, or ``None`` if omitted.

    - ``None`` -> ``None`` (omit ``timestamp`` key to keep ``time_given=False``).
    - ``int | float`` (excluding ``bool``) -> finite integer milliseconds.
    - ``datetime`` -> must be timezone-aware; converted to UTC milliseconds.
    - ``str`` -> timezone-aware ISO-8601 string (trailing ``Z`` supported).
    """
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("timestamp must not be a boolean")
    if isinstance(value, (int, float)):
        if not math.isfinite(value):
            raise ValueError("timestamp must be finite")
        return int(value)
    if isinstance(value, datetime):
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("datetime timestamp must be timezone-aware")
        return int(value.astimezone(UTC).timestamp() * 1000)
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            raise ValueError("timestamp string must be nonempty")
        try:
            dt = datetime.fromisoformat(raw)
        except ValueError as exc:
            raise ValueError(f"invalid ISO-8601 timestamp: {value!r}") from exc
        if dt.tzinfo is None or dt.utcoffset() is None:
            raise ValueError("ISO-8601 timestamp string must include timezone")
        return int(dt.astimezone(UTC).timestamp() * 1000)
    raise ValueError(f"unsupported timestamp type: {type(value).__name__}")


def _format_as_of(value: datetime | str | int | float) -> str | int:
    if isinstance(value, datetime):
        if value.tzinfo is None or value.utcoffset() is None:
            raise MrMemValidationError("as_of datetime must be timezone-aware")
        return value.astimezone(UTC).isoformat()
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            raise MrMemValidationError("as_of string must be nonempty")
        return raw
    if isinstance(value, bool):
        raise MrMemValidationError("as_of must not be a boolean")
    if isinstance(value, (int, float)):
        if not math.isfinite(value):
            raise MrMemValidationError("as_of must be finite")
        return int(value)
    raise MrMemValidationError(f"unsupported as_of type: {type(value).__name__}")


def _validate_base_url(base_url: str) -> tuple[str, str]:
    if not isinstance(base_url, str) or not base_url.strip():
        raise MrMemValidationError("base_url must be a nonempty HTTP(S) URL")
    cleaned = base_url.strip().rstrip("/")
    parsed = urllib.parse.urlsplit(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise MrMemValidationError(f"invalid MR-Mem base_url: {base_url!r}")
    if parsed.username or parsed.password:
        raise MrMemValidationError("base_url must not embed credentials")
    if parsed.query or parsed.fragment:
        raise MrMemValidationError("base_url must not contain query or fragment")
    return cleaned, parsed.hostname


def _is_local_or_private_host(hostname: str) -> bool:
    host = hostname.strip().lower().rstrip(".")
    if host in ("localhost", "host.docker.internal") or host.endswith(".local"):
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return bool(ip.is_loopback or ip.is_private or ip.is_link_local)


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D401
        raise MrMemUnavailable(
            f"HTTP redirects are forbidden (status {code})", status_code=int(code)
        )


class MrMemClient:
    """Zero-dependency HTTP client for MR-Mem AML & Export APIs."""

    def __init__(
        self,
        base_url: str,
        *,
        user_id: str | None = None,
        token: str | None = None,
        token_env: str | None = None,
        admin_token: str | None = None,
        admin_token_env: str | None = None,
        timeout: float = 120.0,
        exclusive_instance: bool = False,
        policy_profile: str = "production_assistant",
        search_mode: str = "path_a",
        read_profile: str | None = "elastic",
        bypass_local_proxy: bool = True,
    ) -> None:
        self.base_url, self._hostname = _validate_base_url(base_url)
        self.user_id = user_id
        self.token = token
        self.token_env = token_env
        self.admin_token = admin_token
        self.admin_token_env = admin_token_env
        self.timeout = float(timeout)
        self.exclusive_instance = bool(exclusive_instance)
        self.policy_profile = policy_profile
        self.search_mode = search_mode
        self.read_profile = read_profile
        self.bypass_local_proxy = bool(bypass_local_proxy)
        self._opener = self._build_opener()

    def _build_opener(self) -> urllib.request.OpenerDirector:
        handlers: list[urllib.request.BaseHandler] = [_NoRedirectHandler()]
        if self.bypass_local_proxy and _is_local_or_private_host(self._hostname):
            handlers.append(urllib.request.ProxyHandler({}))
        return urllib.request.build_opener(*handlers)

    def _resolve_token(self) -> str | None:
        if self.token and self.token.strip():
            return self.token.strip()
        if self.token_env:
            val = os.environ.get(self.token_env, "").strip()
            if val:
                return val
        return None

    def _resolve_admin_token(self) -> str | None:
        if self.admin_token and self.admin_token.strip():
            return self.admin_token.strip()
        if self.admin_token_env:
            val = os.environ.get(self.admin_token_env, "").strip()
            if val:
                return val
        return self._resolve_token()

    def _resolve_user_id(self, user_id: str | None) -> str:
        uid = user_id if user_id is not None else self.user_id
        if not isinstance(uid, str) or not uid.strip():
            raise MrMemValidationError("user_id must be a nonempty string")
        return uid

    def _request(
        self,
        method: str,
        path: str,
        *,
        payload: dict[str, Any] | None = None,
        extra_headers: Mapping[str, str] | None = None,
        use_admin_token: bool = False,
    ) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        headers: dict[str, str] = {"Accept": "application/json"}
        tok = self._resolve_admin_token() if use_admin_token else self._resolve_token()
        if tok:
            headers["Authorization"] = f"Bearer {tok}"
        if extra_headers:
            headers.update(extra_headers)
        data: bytes | None = None
        if payload is not None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json; charset=utf-8"
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with self._opener.open(req, timeout=self.timeout) as resp:
                raw = resp.read().decode("utf-8")
        except MrMemError:
            raise
        except urllib.error.HTTPError as exc:
            status = int(exc.code)
            try:
                err_body = exc.read().decode("utf-8", errors="replace")
            except Exception:  # noqa: BLE001
                err_body = str(exc.reason)
            msg = f"HTTP {status} from {path}: {err_body[:400]}"
            if status in (401, 403):
                raise MrMemAuthError(msg, status_code=status) from exc
            if status in (400, 422):
                raise MrMemValidationError(msg, status_code=status) from exc
            raise MrMemUnavailable(msg, status_code=status) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise MrMemUnavailable(f"MR-Mem request to {path} failed: {exc}") from exc

        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise MrMemUnavailable(f"invalid JSON response from {path}") from exc
        if not isinstance(parsed, dict):
            raise MrMemUnavailable(f"expected JSON object from {path}")
        return parsed

    # -- core endpoints -------------------------------------------------

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/health")

    def add(
        self,
        *,
        messages: Sequence[Mapping[str, Any]],
        session_id: str,
        request_id: str | None = None,
        user_id: str | None = None,
        compile_profile: str | None = None,
    ) -> dict[str, Any]:
        uid = self._resolve_user_id(user_id)
        if not isinstance(session_id, str) or not session_id.strip():
            raise MrMemValidationError("session_id must be a nonempty string")
        if not isinstance(messages, Sequence) or not messages:
            raise MrMemValidationError("messages must be a nonempty sequence")
        normalized: list[dict[str, Any]] = []
        for idx, raw_msg in enumerate(messages):
            if not isinstance(raw_msg, Mapping):
                raise MrMemValidationError(f"messages[{idx}] must be a mapping")
            item = dict(raw_msg)
            if "timestamp" in item:
                try:
                    ts_ms = normalize_timestamp_ms(item["timestamp"])
                except ValueError as exc:
                    raise MrMemValidationError(f"messages[{idx}].timestamp: {exc}") from exc
                if ts_ms is None:
                    item.pop("timestamp", None)
                else:
                    item["timestamp"] = ts_ms
            normalized.append(item)

        req_id = request_id
        if req_id is None:
            canonical = json.dumps(
                {"user_id": uid, "session_id": session_id, "messages": normalized},
                sort_keys=True,
                ensure_ascii=False,
                separators=(",", ":"),
            )
            req_id = "req-" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]
        elif not isinstance(req_id, str) or not req_id.strip():
            raise MrMemValidationError("request_id must be a nonempty string")

        body: dict[str, Any] = {
            "request_id": req_id,
            "user_id": uid,
            "session_id": session_id,
            "messages": normalized,
        }
        extra_headers: dict[str, str] | None = None
        if compile_profile is not None:
            from mr_mem.contracts.compile_profile import parse_compile_profile

            try:
                prof = parse_compile_profile(compile_profile)
            except ValueError as exc:
                raise MrMemValidationError(str(exc)) from exc
            body["compile_profile"] = prof.value
            extra_headers = {"X-MRMem-Compile-Profile": prof.value}
        receipt = self._request("POST", "/add", payload=body, extra_headers=extra_headers)
        if (
            receipt.get("success") is not True
            or receipt.get("request_id") != req_id
            or receipt.get("user_id") != uid
            or receipt.get("session_id") != session_id
        ):
            raise MrMemUnavailable(f"unexpected /add receipt: {receipt!r}")
        return receipt

    def add_turn(
        self,
        user_message: str,
        assistant_message: str,
        *,
        session_id: str = "default",
        turn_id: str | None = None,
        occurred_at: int | float | datetime | str | None = None,
        user_id: str | None = None,
        compile_profile: str | None = None,
    ) -> dict[str, Any]:
        if occurred_at is None:
            ts_ms: int | None = int(datetime.now(UTC).timestamp() * 1000)
        else:
            try:
                ts_ms = normalize_timestamp_ms(occurred_at)
            except ValueError as exc:
                raise MrMemValidationError(f"occurred_at: {exc}") from exc
        m_user: dict[str, Any] = {"role": "user", "content": user_message}
        m_asst: dict[str, Any] = {"role": "assistant", "content": assistant_message}
        if ts_ms is not None:
            m_user["timestamp"] = ts_ms
            m_asst["timestamp"] = ts_ms
        return self.add(
            messages=[m_user, m_asst],
            session_id=session_id,
            request_id=turn_id,
            user_id=user_id,
            compile_profile=compile_profile,
        )

    def search(
        self,
        query: str,
        *,
        top_k: int = 20,
        as_of: datetime | str | int | float | None = None,
        options: Sequence[str] | None = None,
        filter_empty_meta: bool = False,
        policy_profile: str | None = None,
        search_mode: str | None = None,
        read_profile: str | None = _UNSET,
        user_id: str | None = None,
    ) -> dict[str, Any]:
        uid = self._resolve_user_id(user_id)
        if not isinstance(query, str) or not query.strip():
            raise MrMemValidationError("query must be a nonempty string")
        effective_mode = search_mode or self.search_mode
        effective_policy = policy_profile or self.policy_profile
        effective_read_profile = (
            self.read_profile if read_profile is _UNSET else read_profile
        )
        body: dict[str, Any] = {
            "user_id": uid,
            "query": query,
            "top_k": int(top_k),
        }
        if as_of is not None:
            body["as_of"] = _format_as_of(as_of)
        if options is not None:
            body["options"] = list(options)
        if effective_mode == "path_a" and effective_read_profile:
            body["profile"] = effective_read_profile

        headers = {
            "X-MRMem-Search-Mode": effective_mode,
            "X-MRMem-Policy-Profile": effective_policy,
        }
        res = self._request("POST", "/search", payload=body, extra_headers=headers)
        if filter_empty_meta and isinstance(res.get("data"), list):
            res = dict(res)
            res["data"] = [
                item
                for item in res["data"]
                if not (isinstance(item, dict) and str(item.get("id", "")) == _EMPTY_META_ID)
            ]
        return res

    def search_clean(
        self,
        query: str,
        *,
        top_k: int = 20,
        as_of: datetime | str | int | float | None = None,
        options: Sequence[str] | None = None,
        policy_profile: str | None = None,
        search_mode: str | None = None,
        read_profile: str | None = _UNSET,
        user_id: str | None = None,
    ) -> dict[str, Any]:
        """Same as ``search(..., filter_empty_meta=True)``."""
        return self.search(
            query,
            top_k=top_k,
            as_of=as_of,
            options=options,
            filter_empty_meta=True,
            policy_profile=policy_profile,
            search_mode=search_mode,
            read_profile=read_profile,
            user_id=user_id,
        )

    def discover(
        self,
        query: str,
        *,
        top_k: int = 2,
        as_of: datetime | str | int | float | None = None,
        user_id: str | None = None,
    ) -> dict[str, Any]:
        uid = self._resolve_user_id(user_id)
        if not isinstance(query, str) or not query.strip():
            raise MrMemValidationError("query must be a nonempty string")
        body: dict[str, Any] = {
            "user_id": uid,
            "query": query,
            "top_k": int(top_k),
        }
        if as_of is not None:
            body["as_of"] = _format_as_of(as_of)
        # Never inject "profile" into /discover (V_logic orthogonal endpoint).
        return self._request("POST", "/discover", payload=body)

    def consolidate_sleep(
        self,
        *,
        as_of: datetime | str | int | float | None = None,
        user_id: str | None = None,
    ) -> dict[str, Any]:
        """Run zero-LLM Stage D background sleep consolidation for the target user."""
        uid = self._resolve_user_id(user_id)
        body: dict[str, Any] = {"user_id": uid}
        if as_of is not None:
            body["as_of"] = _format_as_of(as_of)
        return self._request("POST", "/consolidate_sleep", payload=body)

    def purge(
        self,
        *,
        session_id: str | None = None,
        record_ids: Iterable[str] | None = None,
        user_id: str | None = None,
    ) -> dict[str, Any]:
        uid = self._resolve_user_id(user_id)
        body: dict[str, Any] = {"user_id": uid}
        if session_id is not None:
            body["session_id"] = session_id
        if record_ids is not None:
            body["record_ids"] = list(record_ids)
        return self._request("POST", "/admin/purge", payload=body, use_admin_token=True)

    def flush(self, *, user_id: str | None = None) -> dict[str, Any]:
        target_uid = user_id if user_id is not None else self.user_id
        if target_uid is None:
            if not self.exclusive_instance:
                raise MrMemValidationError(
                    "flushing all users requires exclusive_instance=True or an explicit user_id"
                )
            body: dict[str, Any] = {}
        else:
            body = {"user_id": target_uid}
        return self._request("POST", "/admin/flush", payload=body, use_admin_token=True)

    # -- read-only export endpoints (/v1/export/*) ----------------------

    def export_memories(
        self,
        *,
        user_id: str | None = None,
        as_of: datetime | str | None = None,
        occurred_from: str | None = None,
        occurred_to: str | None = None,
        memory_ids: Sequence[str] | None = None,
        active_only: bool = True,
        include_segments: bool = False,
        offset: int = 0,
        limit: int = 50,
        policy_profile: str | None = None,
    ) -> dict[str, Any]:
        uid = self._resolve_user_id(user_id)
        body: dict[str, Any] = {
            "user_id": uid,
            "active_only": bool(active_only),
            "include_segments": bool(include_segments),
            "offset": int(offset),
            "limit": int(limit),
        }
        if as_of is not None:
            body["as_of"] = _format_as_of(as_of)
        if occurred_from is not None:
            body["occurred_from"] = occurred_from
        if occurred_to is not None:
            body["occurred_to"] = occurred_to
        if memory_ids is not None:
            body["memory_ids"] = list(memory_ids)
        headers = {"X-MRMem-Policy-Profile": policy_profile or self.policy_profile}
        return self._request(
            "POST", "/v1/export/memories", payload=body, extra_headers=headers
        )

    def export_segments(
        self,
        *,
        user_id: str | None = None,
        as_of: datetime | str | None = None,
        offset: int = 0,
        limit: int = 50,
        policy_profile: str | None = None,
    ) -> dict[str, Any]:
        uid = self._resolve_user_id(user_id)
        body: dict[str, Any] = {
            "user_id": uid,
            "offset": int(offset),
            "limit": int(limit),
        }
        if as_of is not None:
            body["as_of"] = _format_as_of(as_of)
        headers = {"X-MRMem-Policy-Profile": policy_profile or self.policy_profile}
        return self._request(
            "POST", "/v1/export/segments", payload=body, extra_headers=headers
        )

    def export_evidence(
        self,
        *,
        user_id: str | None = None,
        as_of: datetime | str | None = None,
        record_ids: Sequence[str] | None = None,
        expected_fingerprints: Mapping[str, str] | None = None,
        memory_id: str | None = None,
        ref_index: int | None = None,
        expected_fingerprint: str | None = None,
        policy_profile: str | None = None,
    ) -> dict[str, Any]:
        uid = self._resolve_user_id(user_id)
        body: dict[str, Any] = {"user_id": uid}
        if as_of is not None:
            body["as_of"] = _format_as_of(as_of)
        if record_ids is not None:
            body["record_ids"] = list(record_ids)
            if expected_fingerprints is not None:
                body["expected_fingerprints"] = dict(expected_fingerprints)
        else:
            if memory_id is not None:
                body["memory_id"] = memory_id
            if ref_index is not None:
                body["ref_index"] = int(ref_index)
            if expected_fingerprint is not None:
                body["expected_fingerprint"] = expected_fingerprint
        headers = {"X-MRMem-Policy-Profile": policy_profile or self.policy_profile}
        return self._request(
            "POST", "/v1/export/evidence", payload=body, extra_headers=headers
        )


__all__ = [
    "MrMemAuthError",
    "MrMemClient",
    "MrMemError",
    "MrMemUnavailable",
    "MrMemValidationError",
    "normalize_timestamp_ms",
]
