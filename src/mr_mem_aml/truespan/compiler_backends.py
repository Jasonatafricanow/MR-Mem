"""Dual-track TrueSpan compiler backends (decoupled from compilation-layer algorithms).

Provides two co-equal, pluggable compilation tracks sharing the exact same
``split_and_scrub_compiler_prompt`` contract (byte-identical static prefix +
scrubbed dynamic window footer):

Track A — Stateless API / Gemini Batch API (Large-Window + Fixed Prefix + Discard-After-Compile):
    - ``StatelessAPICompilerBackend`` (``provider="gemini" | "openai"``):
      Sends ``static_prefix`` as ``systemInstruction`` / ``role="system"`` and
      the single window's ``dynamic_footer`` as a standalone stateless user turn,
      discarding prior window text immediately after compilation so prefix cache
      stays warm without context snowballing.
    - ``GeminiBatchCompilerBackend`` (``provider="gemini_batch"``):
      Packages many independent windows into Gemini Batch API
      (``:batchGenerateContent``) ``inlinedRequests`` with byte-identical
      ``systemInstruction`` for 50%-off asynchronous bulk backfills.

Track B — Subscription AGY CLI (``provider="agy_sub"``):
    - ``AgySubscriptionCompilerBackend``:
      Reuses ``agy --conversation <cid>`` across a bounded number of turns
      (default ``max_turns=6``, ``max_workers=4`` — empirical sweet spot avoiding
      multi-replica cache bouncing while maintaining ~75–85% prefix cache hit)
      so subscription quota can be used with zero extra API billing.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import shutil
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from .security import (
    STATIC_SYSTEM_PREFIX_END as STATIC_SYSTEM_PREFIX_END,
)
from .security import (
    parse_env_bool,
    sanitize_log_text,
    split_and_scrub_compiler_prompt,
)

log = logging.getLogger("mr_mem_aml.truespan.compiler")

DEFAULT_AGY_COMPILER_PREAMBLE = (
    "You are acting ONLY as a pure-text structured JSON compiler for TrueSpan. "
    "Do NOT call any tools, do NOT inspect files, and output ONLY the requested "
    "TrueSpan JSON contract.\n\n"
)

DEFAULT_AGY_CONTINUATION_HEADER = (
    "NEW INDEPENDENT COMPILATION WINDOW (follow the exact TrueSpan JSON "
    "contract from Turn 1; compile ONLY the window below and ignore all earlier "
    "turns' raw text):\n\n"
)


def parse_gemini_model_and_thinking(model_name: str) -> tuple[str, str | None]:
    raw = model_name.strip()
    for suffix, level in (
        ("-minimal", "MINIMAL"),
        ("-low", "LOW"),
        ("-medium", "MEDIUM"),
        ("-high", "HIGH"),
    ):
        if raw.lower().endswith(suffix):
            return raw[: -len(suffix)], level
    return raw, None


def _extract_gemini_text(candidate_payload: Mapping[str, Any]) -> str:
    parts = (
        (candidate_payload.get("candidates") or [{}])[0]
        .get("content", {})
        .get("parts", [])
    )
    out_chunks = [
        str(p["text"])
        for p in parts
        if isinstance(p, dict) and "text" in p and not p.get("thought")
    ]
    if not out_chunks:
        raise RuntimeError("Gemini compiler returned empty text")
    return "".join(out_chunks)


def _extract_gemini_usage(payload: Mapping[str, Any]) -> tuple[int, int, int]:
    usage = payload.get("usageMetadata") or {}
    prompt_tok = int(usage.get("promptTokenCount") or 0)
    cached_tok = int(usage.get("cachedContentTokenCount") or 0)
    out_tok = int(usage.get("candidatesTokenCount") or 0)
    uncached_in = max(0, prompt_tok - cached_tok)
    return uncached_in, cached_tok, out_tok


def _build_gemini_request_body(
    static_prefix: str,
    dynamic_footer: str,
    *,
    thinking_level: str | None = None,
    max_output_tokens: int = 8192,
    temperature: float = 0.0,
    cached_content: str | None = None,
) -> dict[str, Any]:
    gen_cfg: dict[str, Any] = {
        "temperature": float(temperature),
        "maxOutputTokens": int(max_output_tokens),
    }
    if thinking_level:
        gen_cfg["thinkingConfig"] = {"thinkingLevel": thinking_level}
    body: dict[str, Any] = {
        "contents": [{"role": "user", "parts": [{"text": dynamic_footer}]}],
        "generationConfig": gen_cfg,
    }
    if cached_content:
        body["cachedContent"] = cached_content
    elif static_prefix:
        body["systemInstruction"] = {"parts": [{"text": static_prefix}]}
    return body


def _make_httpx_client_kwargs(
    *,
    base_url: str,
    timeout: float,
    proxy_url: str | None,
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {"timeout": float(timeout)}
    if proxy_url and not base_url.startswith(
        (
            "http://127.0.0.1",
            "http://172.",
            "http://10.",
            "http://192.168.",
            "http://localhost",
            "http://[::1]",
            "http://host.docker.internal",
        )
    ):
        kwargs["proxy"] = proxy_url
    return kwargs


class _TelemetryMixin:
    def __init__(self) -> None:
        self._telemetry_lock = threading.Lock()
        self._calls: int = 0
        self._batch_jobs: int = 0
        self._sessions_opened: int = 0
        self._uncached_input_tokens: int = 0
        self._cache_read_tokens: int = 0
        self._output_tokens: int = 0

    def _record_usage(
        self,
        *,
        calls: int = 1,
        batch_jobs: int = 0,
        sessions_opened: int = 0,
        uncached_in: int = 0,
        cache_read: int = 0,
        out_tok: int = 0,
    ) -> None:
        with self._telemetry_lock:
            self._calls += calls
            self._batch_jobs += batch_jobs
            self._sessions_opened += sessions_opened
            self._uncached_input_tokens += max(0, int(uncached_in))
            self._cache_read_tokens += max(0, int(cache_read))
            self._output_tokens += max(0, int(out_tok))

    def telemetry(self) -> dict[str, Any]:
        with self._telemetry_lock:
            total_in = self._uncached_input_tokens + self._cache_read_tokens
            hit_rate = (self._cache_read_tokens / total_in) if total_in > 0 else 0.0
            return {
                "backend": getattr(self, "backend_name", self.__class__.__name__),
                "model": getattr(self, "model_spec", ""),
                "calls": self._calls,
                "batch_jobs": self._batch_jobs,
                "sessions_opened": self._sessions_opened,
                "uncached_input_tokens": self._uncached_input_tokens,
                "cache_read_tokens": self._cache_read_tokens,
                "output_tokens": self._output_tokens,
                "cache_hit_rate": round(hit_rate, 4),
            }


class StatelessAPICompilerBackend(_TelemetryMixin):
    """Track A1: Stateless single-window API compiler (Gemini / OpenAI-compatible).

    Splits every prompt at ``STATIC_SYSTEM_PREFIX_END`` so the static rules live
    byte-identically in ``systemInstruction`` / ``role="system"`` while only the
    current window's scrubbed payload is sent as a single stateless user turn.
    Prior windows are never retained in conversation context.
    """

    def __init__(
        self,
        *,
        provider: str,
        model_spec: str,
        api_key: str,
        base_url: str | None = None,
        thinking_level: str | None = None,
        cached_content: str | None = None,
        scrub_egress: bool = True,
        redact_pii: bool = True,
        trust_zone: str | None = None,
        timeout: float = 120.0,
        proxy_url: str | None = None,
        max_output_tokens: int = 8192,
        temperature: float = 0.0,
        max_retries: int = 2,
        sleep_fn: Callable[[float], None] = time.sleep,
        http_post_fn: Callable[..., Any] | None = None,
    ) -> None:
        super().__init__()
        self.provider = provider.strip().lower()
        self.backend_name = f"api_stateless:{self.provider}"
        self.model_spec = model_spec.strip()
        self.api_key = api_key
        self.scrub_egress = scrub_egress
        self.redact_pii = redact_pii
        self.trust_zone = trust_zone
        self.timeout = float(timeout)
        self.proxy_url = proxy_url
        self.max_output_tokens = int(max_output_tokens)
        self.temperature = float(temperature)
        self.max_retries = max(0, int(max_retries))
        self._sleep_fn = sleep_fn
        self.cached_content = (cached_content or "").strip() or None
        self._http_post_fn = http_post_fn

        if self.provider == "gemini":
            self.base_url = (
                (base_url or "").strip()
                or "https://generativelanguage.googleapis.com/v1beta"
            ).rstrip("/")
            api_model, inferred_level = parse_gemini_model_and_thinking(self.model_spec)
            self.api_model = api_model
            self.thinking_level = (thinking_level or "").strip().upper() or inferred_level
        elif self.provider == "openai":
            resolved_url = (base_url or "").strip().rstrip("/")
            if not resolved_url:
                raise ValueError(
                    "MR_MEM_TRUESPAN_COMPILER_URL is required for non-gemini compiler provider"
                )
            self.base_url = resolved_url
            self.api_model = self.model_spec
            self.thinking_level = None
        else:
            raise ValueError(f"Unsupported stateless API provider: {provider!r}")

    def _post_json(self, url: str, headers: dict[str, str], body: dict[str, Any]) -> dict[str, Any]:
        if self._http_post_fn is not None:
            return self._http_post_fn(url, headers=headers, json=body, timeout=self.timeout)
        import httpx

        client_kwargs = _make_httpx_client_kwargs(
            base_url=self.base_url,
            timeout=self.timeout,
            proxy_url=self.proxy_url,
        )
        label = "Gemini" if self.provider == "gemini" else "OpenAI"
        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                with httpx.Client(**client_kwargs) as client:
                    resp = client.post(url, headers=headers, json=body)
                if resp.status_code < 400:
                    return resp.json()
                err = RuntimeError(
                    f"{label} compiler HTTP {resp.status_code}: {sanitize_log_text(resp.text, limit=300)}"
                )
                if resp.status_code not in (429, 500, 502, 503, 504) or attempt >= self.max_retries:
                    raise err
                last_err = err
            except (httpx.TransportError, httpx.TimeoutException) as exc:
                last_err = exc
                if attempt >= self.max_retries:
                    raise
            self._sleep_fn(min(10.0, 1.0 * (2**attempt)))
        assert last_err is not None
        raise last_err

    def __call__(self, prompt: str) -> str:
        static_prefix, dynamic_footer = split_and_scrub_compiler_prompt(
            prompt,
            base_url=self.base_url,
            scrub_egress=self.scrub_egress,
            trust_zone=self.trust_zone,
            redact_credentials=True,
            redact_pii=self.redact_pii,
        )
        if self.provider == "gemini":
            body = _build_gemini_request_body(
                static_prefix,
                dynamic_footer,
                thinking_level=self.thinking_level,
                max_output_tokens=self.max_output_tokens,
                temperature=self.temperature,
                cached_content=self.cached_content,
            )
            url = f"{self.base_url}/models/{self.api_model}:generateContent"
            headers = {
                "Content-Type": "application/json",
                "x-goog-api-key": self.api_key,
            }
            data = self._post_json(url, headers, body)
            uncached_in, cache_read, out_tok = _extract_gemini_usage(data)
            self._record_usage(
                calls=1,
                uncached_in=uncached_in,
                cache_read=cache_read,
                out_tok=out_tok,
            )
            return _extract_gemini_text(data)

        msgs: list[dict[str, str]] = []
        if static_prefix:
            msgs.append({"role": "system", "content": static_prefix})
        msgs.append({"role": "user", "content": dynamic_footer})
        url = (
            self.base_url
            if self.base_url.endswith("/chat/completions")
            else f"{self.base_url}/chat/completions"
        )
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req_body: dict[str, Any] = {
            "model": self.api_model,
            "messages": msgs,
            "temperature": self.temperature,
        }
        if self.max_output_tokens > 0:
            req_body["max_tokens"] = self.max_output_tokens
        data = self._post_json(url, headers, req_body)
        usage = data.get("usage") or {}
        prompt_tok = int(usage.get("prompt_tokens") or 0)
        cached_tok = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        out_tok = int(usage.get("completion_tokens") or 0)
        self._record_usage(
            calls=1,
            uncached_in=max(0, prompt_tok - cached_tok),
            cache_read=cached_tok,
            out_tok=out_tok,
        )
        content = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        if not str(content).strip():
            raise RuntimeError("OpenAI compiler returned empty content")
        return str(content)

    def compile_many(self, prompts: Sequence[str], *, max_workers: int = 4) -> list[str]:
        items = list(prompts)
        if not items:
            return []
        workers = max(1, int(max_workers))
        if workers == 1 or len(items) == 1:
            return [self(p) for p in items]
        with ThreadPoolExecutor(max_workers=min(workers, len(items))) as pool:
            return list(pool.map(self, items))


class GeminiBatchCompilerBackend(_TelemetryMixin):
    """Track A2: Gemini Batch API (``:batchGenerateContent``) stateless bulk compiler.

    Submits chunks of independent large-window requests with byte-identical
    ``systemInstruction`` (fixed compilation rules) and single-window ``contents``
    (discard-after-compile), capturing Gemini Batch API's 50% offline discount
    and high async throughput.
    """

    _DONE_STATES = frozenset({"JOB_STATE_SUCCEEDED", "BATCH_STATE_SUCCEEDED", "SUCCEEDED"})
    _FAIL_STATES = frozenset(
        {
            "JOB_STATE_FAILED",
            "JOB_STATE_CANCELLED",
            "JOB_STATE_EXPIRED",
            "BATCH_STATE_FAILED",
            "BATCH_STATE_CANCELLED",
            "BATCH_STATE_EXPIRED",
            "FAILED",
            "CANCELLED",
            "EXPIRED",
        }
    )

    def __init__(
        self,
        *,
        model_spec: str,
        api_key: str,
        base_url: str | None = None,
        thinking_level: str | None = None,
        cached_content: str | None = None,
        scrub_egress: bool = True,
        redact_pii: bool = True,
        trust_zone: str | None = None,
        batch_size: int = 256,
        poll_interval_sec: float = 5.0,
        job_timeout_sec: float = 3600.0,
        http_timeout_sec: float = 120.0,
        proxy_url: str | None = None,
        max_output_tokens: int = 8192,
        single_call_fallback: bool = True,
        http_request_fn: Callable[..., Any] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        super().__init__()
        self.backend_name = "gemini_batch"
        self.model_spec = model_spec.strip()
        self.api_key = api_key
        self.base_url = (
            (base_url or "").strip()
            or "https://generativelanguage.googleapis.com/v1beta"
        ).rstrip("/")
        api_model, inferred_level = parse_gemini_model_and_thinking(self.model_spec)
        self.api_model = api_model
        self.thinking_level = (thinking_level or "").strip().upper() or inferred_level
        self.cached_content = (cached_content or "").strip() or None
        self.scrub_egress = scrub_egress
        self.redact_pii = redact_pii
        self.trust_zone = trust_zone
        self.batch_size = max(1, int(batch_size))
        self.poll_interval_sec = max(0.01, float(poll_interval_sec))
        self.job_timeout_sec = max(1.0, float(job_timeout_sec))
        self.http_timeout_sec = float(http_timeout_sec)
        self.proxy_url = proxy_url
        self.max_output_tokens = int(max_output_tokens)
        self.single_call_fallback = bool(single_call_fallback)
        self._http_request_fn = http_request_fn
        self._sleep_fn = sleep_fn
        self._single_backend = (
            StatelessAPICompilerBackend(
                provider="gemini",
                model_spec=self.model_spec,
                api_key=self.api_key,
                base_url=self.base_url,
                thinking_level=self.thinking_level,
                cached_content=self.cached_content,
                scrub_egress=self.scrub_egress,
                redact_pii=self.redact_pii,
                trust_zone=self.trust_zone,
                timeout=self.http_timeout_sec,
                proxy_url=self.proxy_url,
                max_output_tokens=self.max_output_tokens,
            )
            if self.single_call_fallback and http_request_fn is None
            else None
        )

    def _request_json(
        self,
        method: str,
        url: str,
        *,
        body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key,
        }
        if self._http_request_fn is not None:
            return self._http_request_fn(method, url, headers=headers, json=body)
        import httpx

        client_kwargs = _make_httpx_client_kwargs(
            base_url=self.base_url,
            timeout=self.http_timeout_sec,
            proxy_url=self.proxy_url,
        )
        with httpx.Client(**client_kwargs) as client:
            resp = client.request(method, url, headers=headers, json=body)
            if resp.status_code >= 400:
                raise RuntimeError(
                    f"Gemini Batch API HTTP {resp.status_code}: "
                    f"{sanitize_log_text(resp.text, limit=300)}"
                )
            return resp.json()

    def _build_inlined_request(self, idx: int, prompt: str) -> dict[str, Any]:
        static_prefix, dynamic_footer = split_and_scrub_compiler_prompt(
            prompt,
            base_url=self.base_url,
            scrub_egress=self.scrub_egress,
            trust_zone=self.trust_zone,
            redact_credentials=True,
            redact_pii=self.redact_pii,
        )
        req_body = _build_gemini_request_body(
            static_prefix,
            dynamic_footer,
            thinking_level=self.thinking_level,
            max_output_tokens=self.max_output_tokens,
            cached_content=self.cached_content,
        )
        return {
            "request": req_body,
            "metadata": {"key": f"w-{idx}"},
        }

    def _extract_batch_responses(
        self,
        job_payload: Mapping[str, Any],
        expected_count: int,
    ) -> list[str]:
        dest = (
            job_payload.get("dest")
            or (job_payload.get("response") or {}).get("inlinedResponses")
            or job_payload.get("inlinedResponses")
            or {}
        )
        if isinstance(dest, Mapping):
            raw_list = (
                dest.get("inlinedResponses")
                or dest.get("inlined_responses")
                or []
            )
            if isinstance(raw_list, Mapping):
                raw_list = raw_list.get("inlinedResponses") or []
        elif isinstance(dest, list):
            raw_list = dest
        else:
            raw_list = []

        if len(raw_list) != expected_count:
            raise RuntimeError(
                f"Gemini Batch API response count mismatch: got {len(raw_list)}, expected {expected_count}"
            )

        ordered: list[str | None] = [None] * expected_count
        for pos, item in enumerate(raw_list):
            if not isinstance(item, Mapping):
                raise RuntimeError(f"Gemini Batch API invalid response entry at index {pos}")
            if item.get("error"):
                raise RuntimeError(
                    f"Gemini Batch API item {pos} failed: "
                    f"{sanitize_log_text(json.dumps(item['error'], ensure_ascii=False), limit=200)}"
                )
            resp_obj = item.get("response") if isinstance(item.get("response"), Mapping) else item
            key = str((item.get("metadata") or {}).get("key") or "")
            target_idx = pos
            if key.startswith("w-") and key[2:].isdigit():
                parsed_idx = int(key[2:])
                if 0 <= parsed_idx < expected_count:
                    target_idx = parsed_idx
            uncached_in, cache_read, out_tok = _extract_gemini_usage(resp_obj)
            self._record_usage(
                calls=1,
                uncached_in=uncached_in,
                cache_read=cache_read,
                out_tok=out_tok,
            )
            ordered[target_idx] = _extract_gemini_text(resp_obj)

        if any(x is None for x in ordered):
            raise RuntimeError("Gemini Batch API missing one or more keyed responses")
        return [str(x) for x in ordered]

    def _run_chunk(self, prompts: Sequence[str], display_name: str) -> list[str]:
        inlined = [self._build_inlined_request(i, p) for i, p in enumerate(prompts)]
        create_url = f"{self.base_url}/models/{self.api_model}:batchGenerateContent"
        create_body = {
            "batch": {
                "display_name": display_name,
                "input_config": {
                    "requests": {
                        "requests": inlined,
                    }
                },
            }
        }
        job = self._request_json("POST", create_url, body=create_body)
        self._record_usage(calls=0, batch_jobs=1)

        job_name = str(job.get("name") or "").strip()
        deadline = time.monotonic() + self.job_timeout_sec
        cur = job
        while True:
            state = str(
                cur.get("state")
                or (cur.get("metadata") or {}).get("state")
                or ""
            ).upper()
            done_flag = cur.get("done")
            if state in self._DONE_STATES or (done_flag is True and not cur.get("error")):
                return self._extract_batch_responses(cur, len(prompts))
            if state in self._FAIL_STATES or cur.get("error"):
                raise RuntimeError(
                    f"Gemini Batch API job {job_name or '<unnamed>'} failed "
                    f"(state={state or 'ERROR'}): "
                    f"{sanitize_log_text(json.dumps(cur.get('error') or cur, ensure_ascii=False), limit=260)}"
                )
            if not job_name:
                raise RuntimeError("Gemini Batch API create response missing job name")
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Gemini Batch API job {job_name} timed out after {self.job_timeout_sec}s"
                )
            self._sleep_fn(self.poll_interval_sec)
            poll_url = (
                job_name
                if job_name.startswith(("http://", "https://"))
                else f"{self.base_url}/{job_name.lstrip('/')}"
            )
            cur = self._request_json("GET", poll_url)

    def compile_many(self, prompts: Sequence[str], *, max_workers: int = 1) -> list[str]:
        del max_workers  # batch parallelism is handled server-side by Gemini Batch API
        items = list(prompts)
        if not items:
            return []
        outputs: list[str] = []
        stamp = int(time.time())
        for offset in range(0, len(items), self.batch_size):
            chunk = items[offset : offset + self.batch_size]
            outputs.extend(
                self._run_chunk(chunk, display_name=f"truespan-bulk-{stamp}-{offset}")
            )
        return outputs

    def __call__(self, prompt: str) -> str:
        if self._single_backend is not None:
            out = self._single_backend(prompt)
            t = self._single_backend.telemetry()
            with self._telemetry_lock:
                self._calls += 1
            del t
            return out
        return self.compile_many([prompt])[0]


class _AgyWorkerSlot:
    """Single reusable ``agy --conversation <cid>`` session slot (Track B)."""

    def __init__(
        self,
        *,
        agy_bin: str,
        model_spec: str,
        empty_cwd: Path,
        settings_file: Path,
        max_turns: int,
        timeout: float,
        scrub_egress: bool,
        redact_pii: bool,
        trust_zone: str | None,
        preamble: str,
        continuation_header: str,
        run_fn: Callable[..., subprocess.CompletedProcess[str]],
        on_usage: Callable[..., None],
    ) -> None:
        self.agy_bin = agy_bin
        self.model_spec = model_spec
        self.empty_cwd = empty_cwd
        self.settings_file = settings_file
        self.max_turns = max(1, int(max_turns))
        self.timeout = float(timeout)
        self.scrub_egress = scrub_egress
        self.redact_pii = redact_pii
        self.trust_zone = trust_zone
        self.preamble = preamble
        self.continuation_header = continuation_header
        self._run_fn = run_fn
        self._on_usage = on_usage

        self._conv_id: str | None = None
        self._turns_in_conv: int = 0
        self._sess_prev_cache: int = 0
        self._sess_prev_out: int = 0

    def reset(self) -> None:
        self._conv_id = None
        self._turns_in_conv = 0
        self._sess_prev_cache = 0
        self._sess_prev_out = 0

    def compile_one(self, prompt: str) -> str:
        if self._conv_id is not None and self._turns_in_conv >= self.max_turns:
            self.reset()

        static_prefix, dynamic_footer = split_and_scrub_compiler_prompt(
            prompt,
            base_url=None,
            scrub_egress=self.scrub_egress,
            trust_zone=self.trust_zone,
            redact_credentials=True,
            redact_pii=self.redact_pii,
        )
        scrubbed_full = (
            f"{static_prefix}\n\n{dynamic_footer}" if static_prefix else dynamic_footer
        )
        is_repair = "CONTRACT VIOLATION" in prompt or "REPAIR" in prompt[:300].upper()

        if self._conv_id is None:
            send_prompt = self.preamble + scrubbed_full
        elif is_repair:
            send_prompt = scrubbed_full
        else:
            send_prompt = self.continuation_header + dynamic_footer

        last_err = ""
        for _attempt in range(3):
            cmd = [
                self.agy_bin,
                "--model",
                self.model_spec,
                "--output-format",
                "json",
                "--disable-slash-commands",
                "--print-timeout",
                f"{int(self.timeout)}s",
                "--settings",
                str(self.settings_file),
            ]
            if self._conv_id:
                cmd.extend(["--conversation", self._conv_id])
            use_stdin = os.name == "nt" and len(send_prompt) > 24000 and self._run_fn is subprocess.run
            if not use_stdin:
                cmd.extend(["-p", send_prompt])

            try:
                run_kwargs: dict[str, Any] = {
                    "cwd": str(self.empty_cwd),
                    "capture_output": True,
                    "text": True,
                    "encoding": "utf-8",
                    "errors": "replace",
                    "timeout": self.timeout + 15.0,
                    "check": False,
                }
                if use_stdin:
                    run_kwargs["input"] = send_prompt
                proc = self._run_fn(cmd, **run_kwargs)
            except subprocess.TimeoutExpired:
                last_err = f"agy timeout after {self.timeout}s"
                self.reset()
                send_prompt = self.preamble + scrubbed_full
                continue

            if proc.returncode == 0 and (proc.stdout or "").strip():
                try:
                    data = json.loads(proc.stdout)
                except Exception as exc:
                    last_err = f"agy json parse error: {exc}"
                    self.reset()
                    send_prompt = self.preamble + scrubbed_full
                    continue
                response_text = str(data.get("response") or "").strip()
                if response_text:
                    cid = data.get("conversation_id")
                    is_new_sess = (self._conv_id is None) or (cid != self._conv_id)
                    if is_new_sess:
                        self._conv_id = str(cid) if cid else None
                        self._turns_in_conv = 1
                        self._sess_prev_cache = 0
                        self._sess_prev_out = 0
                    else:
                        self._turns_in_conv += 1

                    usage = data.get("usage") or {}
                    in_tok = int(usage.get("input_tokens") or 0)
                    cache_cum = int(usage.get("cache_read_tokens") or 0)
                    out_cum = int(usage.get("output_tokens") or 0)
                    cache_delta = (
                        cache_cum - self._sess_prev_cache
                        if cache_cum >= self._sess_prev_cache
                        else cache_cum
                    )
                    out_delta = (
                        out_cum - self._sess_prev_out
                        if out_cum >= self._sess_prev_out
                        else out_cum
                    )
                    self._sess_prev_cache = cache_cum
                    self._sess_prev_out = out_cum
                    self._on_usage(
                        calls=1,
                        sessions_opened=(1 if is_new_sess else 0),
                        uncached_in=in_tok,
                        cache_read=cache_delta,
                        out_tok=out_delta,
                    )
                    return response_text
                last_err = "agy returned empty response"
            else:
                last_err = (
                    f"agy rc={proc.returncode}: "
                    f"{sanitize_log_text((proc.stderr or proc.stdout or '')[:220], limit=220)}"
                )

            self.reset()
            send_prompt = self.preamble + scrubbed_full

        raise RuntimeError(f"agy_sub compiler failed after 3 attempts: {last_err}")


class AgySubscriptionCompilerBackend(_TelemetryMixin):
    """Track B: Subscription AGY CLI B+A session-reuse compiler pool.

    Maintains a bounded pool of reusable ``agy --conversation <cid>`` worker
    slots (default ``max_workers=4, max_turns=6``). Each slot sends the static
    rules once on Turn 0 and only the scrubbed dynamic window footer on
    Turns 1..max_turns-1, rotating cleanly after ``max_turns`` to keep context
    bounded and avoid server-side multi-replica cache bouncing.
    """

    def __init__(
        self,
        *,
        model_spec: str,
        agy_bin: str | None = None,
        max_turns: int = 6,
        max_workers: int = 4,
        timeout: float = 180.0,
        work_dir: str | Path | None = None,
        scrub_egress: bool = True,
        redact_pii: bool = True,
        trust_zone: str | None = None,
        preamble: str = DEFAULT_AGY_COMPILER_PREAMBLE,
        continuation_header: str = DEFAULT_AGY_CONTINUATION_HEADER,
        run_fn: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    ) -> None:
        super().__init__()
        self.backend_name = "agy_sub"
        self.model_spec = model_spec.strip()
        self.agy_bin = (agy_bin or "").strip() or shutil.which("agy") or "agy"
        self.max_turns = max(1, int(max_turns))
        self.max_workers = max(1, int(max_workers))
        self.timeout = float(timeout)
        self.scrub_egress = scrub_egress
        self.redact_pii = redact_pii
        self.trust_zone = trust_zone
        self.preamble = preamble
        self.continuation_header = continuation_header
        self._run_fn = run_fn

        base_dir = (
            Path(work_dir).expanduser().resolve()
            if work_dir is not None
            else Path(tempfile.mkdtemp(prefix="truespan_agy_sub_"))
        )
        self.work_dir = base_dir
        self._empty_cwd = base_dir / "_agy_empty_cwd"
        self._empty_cwd.mkdir(parents=True, exist_ok=True)
        self._settings_file = base_dir / "_agy_compiler_settings.json"
        self._settings_file.write_text(
            json.dumps(
                {
                    "enableTerminalSandbox": False,
                    "permissions": {
                        "allow": [],
                        "deny": ["command(*)", "read_file(*)", "write_file(*)", "mcp(*)"],
                    },
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        self._slots: queue.LifoQueue[_AgyWorkerSlot] = queue.LifoQueue(maxsize=self.max_workers)
        for _ in range(self.max_workers):
            self._slots.put(
                _AgyWorkerSlot(
                    agy_bin=self.agy_bin,
                    model_spec=self.model_spec,
                    empty_cwd=self._empty_cwd,
                    settings_file=self._settings_file,
                    max_turns=self.max_turns,
                    timeout=self.timeout,
                    scrub_egress=self.scrub_egress,
                    redact_pii=self.redact_pii,
                    trust_zone=self.trust_zone,
                    preamble=self.preamble,
                    continuation_header=self.continuation_header,
                    run_fn=self._run_fn,
                    on_usage=self._record_usage,
                )
            )

    def __call__(self, prompt: str) -> str:
        slot = self._slots.get()
        try:
            return slot.compile_one(prompt)
        finally:
            self._slots.put(slot)

    def compile_many(self, prompts: Sequence[str], *, max_workers: int | None = None) -> list[str]:
        items = list(prompts)
        if not items:
            return []
        workers = min(
            self.max_workers,
            max(1, int(max_workers)) if max_workers is not None else self.max_workers,
            len(items),
        )
        if workers == 1:
            return [self(p) for p in items]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(self, items))


def build_compiler_backend(
    env: Mapping[str, str] | None = None,
) -> tuple[
    StatelessAPICompilerBackend
    | GeminiBatchCompilerBackend
    | AgySubscriptionCompilerBackend
    | None,
    str | None,
]:
    """Build a dual-track TrueSpan compiler backend from environment variables.

    Supported ``MR_MEM_TRUESPAN_COMPILER_PROVIDER`` values:
        - ``gemini`` (default for ``gemini*`` models): Track A1 stateless Gemini API
        - ``openai`` (default for non-gemini models): Track A1 stateless OpenAI-compatible API
        - ``gemini_batch``: Track A2 Gemini Batch API (50%-off async bulk stateless)
        - ``agy_sub``: Track B subscription AGY CLI B+A session-reuse pool (no API key required)
    """
    src = os.environ if env is None else env
    model_spec = (src.get("MR_MEM_TRUESPAN_COMPILER_MODEL") or "").strip()
    if not model_spec:
        return None, None

    provider = (src.get("MR_MEM_TRUESPAN_COMPILER_PROVIDER") or "").strip().lower()
    if not provider:
        provider = "gemini" if model_spec.lower().startswith("gemini") else "openai"

    scrub_flag = parse_env_bool(
        src.get("MR_MEM_TRUESPAN_SCRUB_EGRESS"),
        default=True,
        name="MR_MEM_TRUESPAN_SCRUB_EGRESS",
    )
    redact_pii = parse_env_bool(
        src.get("MR_MEM_TRUESPAN_REDACT_PII"),
        default=True,
        name="MR_MEM_TRUESPAN_REDACT_PII",
    )
    compiler_trust_zone = (src.get("MR_MEM_COMPILER_TRUST_ZONE") or "").strip().lower() or None
    timeout = float((src.get("MR_MEM_TRUESPAN_COMPILER_TIMEOUT") or "120").strip())

    if provider in {"agy_sub", "agy", "agy_cli"}:
        agy_bin = (src.get("MR_MEM_TRUESPAN_AGY_BIN") or "").strip() or None
        max_turns = int((src.get("MR_MEM_TRUESPAN_AGY_MAX_TURNS") or "6").strip())
        max_workers = int((src.get("MR_MEM_TRUESPAN_AGY_MAX_WORKERS") or "4").strip())
        work_dir = (src.get("MR_MEM_TRUESPAN_AGY_WORK_DIR") or "").strip() or None
        backend = AgySubscriptionCompilerBackend(
            model_spec=model_spec,
            agy_bin=agy_bin,
            max_turns=max_turns,
            max_workers=max_workers,
            timeout=max(timeout, 60.0),
            work_dir=work_dir,
            scrub_egress=scrub_flag,
            redact_pii=redact_pii,
            trust_zone=compiler_trust_zone,
        )
        return backend, model_spec

    key_env_name = (src.get("MR_MEM_TRUESPAN_COMPILER_API_KEY_ENV") or "").strip()
    api_key = (
        (src.get("MR_MEM_TRUESPAN_COMPILER_API_KEY") or "").strip()
        or (src.get(key_env_name, "").strip() if key_env_name else "")
    )
    if not api_key:
        log.warning(
            "MR_MEM_TRUESPAN_COMPILER_MODEL=%r (provider=%s) is set without a compiler API key "
            "(MR_MEM_TRUESPAN_COMPILER_API_KEY / MR_MEM_TRUESPAN_COMPILER_API_KEY_ENV); "
            "downgrading gracefully to deterministic / raw-span ingest mode.",
            model_spec,
            provider,
        )
        return None, None

    proxy_url = (
        (src.get("MR_MEM_TRUESPAN_PROXY_URL") or "").strip()
        or (src.get("HTTPS_PROXY") or "").strip()
        or (src.get("https_proxy") or "").strip()
        or None
    )
    base_url = (src.get("MR_MEM_TRUESPAN_COMPILER_URL") or "").strip() or None
    explicit_thinking = (src.get("MR_MEM_TRUESPAN_THINKING_LEVEL") or "").strip().upper() or None
    cached_content = (src.get("MR_MEM_TRUESPAN_GEMINI_CACHED_CONTENT") or "").strip() or None
    max_output_tokens = int((src.get("MR_MEM_TRUESPAN_COMPILER_MAX_TOKENS") or "8192").strip())
    max_retries = int((src.get("MR_MEM_TRUESPAN_COMPILER_MAX_RETRIES") or "2").strip())

    if provider == "gemini_batch":
        batch_size = int((src.get("MR_MEM_TRUESPAN_BATCH_SIZE") or "256").strip())
        poll_sec = float((src.get("MR_MEM_TRUESPAN_BATCH_POLL_SEC") or "5.0").strip())
        job_timeout = float((src.get("MR_MEM_TRUESPAN_BATCH_TIMEOUT_SEC") or "3600.0").strip())
        backend = GeminiBatchCompilerBackend(
            model_spec=model_spec,
            api_key=api_key,
            base_url=base_url,
            thinking_level=explicit_thinking,
            cached_content=cached_content,
            scrub_egress=scrub_flag,
            redact_pii=redact_pii,
            trust_zone=compiler_trust_zone,
            batch_size=batch_size,
            poll_interval_sec=poll_sec,
            job_timeout_sec=job_timeout,
            http_timeout_sec=timeout,
            proxy_url=proxy_url,
            max_output_tokens=max_output_tokens,
        )
        return backend, model_spec

    backend = StatelessAPICompilerBackend(
        provider=provider,
        model_spec=model_spec,
        api_key=api_key,
        base_url=base_url,
        thinking_level=explicit_thinking,
        cached_content=cached_content,
        scrub_egress=scrub_flag,
        redact_pii=redact_pii,
        trust_zone=compiler_trust_zone,
        timeout=timeout,
        proxy_url=proxy_url,
        max_output_tokens=max_output_tokens,
        max_retries=max_retries,
    )
    return backend, model_spec
