"""Unit tests for dual-track TrueSpan compiler backends (Track A API/Batch + Track B AGY Sub)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mr_mem_aml.truespan.compiler_backends import (
    STATIC_SYSTEM_PREFIX_END,
    AgySubscriptionCompilerBackend,
    GeminiBatchCompilerBackend,
    StatelessAPICompilerBackend,
    build_compiler_backend,
)
from mr_mem_aml.truespan.runtime_modes import FastLibraryBuilder
from mr_mem_aml.truespan.service import _make_online_compiler


def _sample_prompt(window_tag: str) -> str:
    return (
        "STATIC COMPILER RULES v4.1\n"
        f"{STATIC_SYSTEM_PREFIX_END}\n\n"
        f"WINDOW_SPANS ({window_tag}):\n"
        f"[M1.1] user: contact test@example.com for {window_tag}\n"
    )


def test_track_a1_stateless_gemini_preserves_static_prefix_and_discards_context() -> None:
    captured: list[dict[str, Any]] = []

    def fake_post(url: str, *, headers: dict[str, str], json: dict[str, Any], timeout: float):
        captured.append({"url": url, "headers": headers, "body": json, "timeout": timeout})
        return {
            "candidates": [{"content": {"parts": [{"text": f"OK:{len(captured)}"}]}}],
            "usageMetadata": {
                "promptTokenCount": 1000,
                "cachedContentTokenCount": 800 if len(captured) > 1 else 0,
                "candidatesTokenCount": 120,
            },
        }

    backend = StatelessAPICompilerBackend(
        provider="gemini",
        model_spec="gemini-4-hydrogen-low",
        api_key="test-key",
        http_post_fn=fake_post,
    )
    out1 = backend(_sample_prompt("W1"))
    out2 = backend(_sample_prompt("W2"))

    assert out1 == "OK:1"
    assert out2 == "OK:2"
    assert len(captured) == 2
    assert captured[0]["url"].endswith("/models/gemini-4-hydrogen:generateContent")
    assert captured[0]["body"]["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "LOW"}
    # Static prefix is byte-identical across windows; prior window text is discarded.
    assert captured[0]["body"]["systemInstruction"] == captured[1]["body"]["systemInstruction"]
    assert "W1" not in captured[1]["body"]["contents"][0]["parts"][0]["text"]
    assert "W2" in captured[1]["body"]["contents"][0]["parts"][0]["text"]
    # PII inside dynamic footer is scrubbed while static prefix remains intact.
    assert "test@example.com" not in captured[0]["body"]["contents"][0]["parts"][0]["text"]

    tel = backend.telemetry()
    assert tel["calls"] == 2
    assert tel["uncached_input_tokens"] == 1200
    assert tel["cache_read_tokens"] == 800
    assert tel["output_tokens"] == 240
    assert tel["cache_hit_rate"] == pytest.approx(0.4)


def test_track_a2_gemini_batch_submits_polls_and_orders_responses() -> None:
    calls: list[tuple[str, str]] = []
    poll_count = 0

    def fake_request(
        method: str,
        url: str,
        *,
        headers: dict[str, str],
        json: dict[str, Any] | None = None,
    ):
        nonlocal poll_count
        del headers
        calls.append((method, url))
        if method == "POST":
            reqs = json["batch"]["input_config"]["requests"]["requests"]
            assert len(reqs) == 2
            # Both inlined requests carry the exact same static systemInstruction.
            sys0 = reqs[0]["request"]["systemInstruction"]
            sys1 = reqs[1]["request"]["systemInstruction"]
            assert sys0 == sys1
            assert reqs[0]["metadata"]["key"] == "w-0"
            assert reqs[1]["metadata"]["key"] == "w-1"
            return {"name": "batches/job-123", "state": "JOB_STATE_PENDING"}

        poll_count += 1
        if poll_count == 1:
            return {"name": "batches/job-123", "state": "JOB_STATE_RUNNING"}
        # Return out-of-order keyed responses to verify deterministic key re-ordering.
        return {
            "name": "batches/job-123",
            "state": "JOB_STATE_SUCCEEDED",
            "dest": {
                "inlinedResponses": [
                    {
                        "metadata": {"key": "w-1"},
                        "response": {
                            "candidates": [{"content": {"parts": [{"text": "OUT_W2"}]}}],
                            "usageMetadata": {
                                "promptTokenCount": 900,
                                "cachedContentTokenCount": 700,
                                "candidatesTokenCount": 80,
                            },
                        },
                    },
                    {
                        "metadata": {"key": "w-0"},
                        "response": {
                            "candidates": [{"content": {"parts": [{"text": "OUT_W1"}]}}],
                            "usageMetadata": {
                                "promptTokenCount": 950,
                                "cachedContentTokenCount": 700,
                                "candidatesTokenCount": 90,
                            },
                        },
                    },
                ]
            },
        }

    backend = GeminiBatchCompilerBackend(
        model_spec="gemini-4-neon-low",
        api_key="test-key",
        batch_size=10,
        poll_interval_sec=0.01,
        http_request_fn=fake_request,
        sleep_fn=lambda _: None,
    )
    outputs = backend.compile_many([_sample_prompt("W1"), _sample_prompt("W2")])
    assert outputs == ["OUT_W1", "OUT_W2"]
    assert len(calls) == 3  # 1 POST + 2 GET polls
    tel = backend.telemetry()
    assert tel["batch_jobs"] == 1
    assert tel["calls"] == 2
    assert tel["cache_read_tokens"] == 1400
    assert tel["uncached_input_tokens"] == 450


def test_track_b_agy_subscription_reuses_and_rotates_sessions(tmp_path: Path) -> None:
    invocations: list[list[str]] = []
    sess_counter = 0

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        nonlocal sess_counter
        del kwargs
        invocations.append(list(cmd))
        if "--conversation" in cmd:
            cid = cmd[cmd.index("--conversation") + 1]
            cache_read = 16000 * (len(invocations) % 3 or 1)
            inp = 1500
        else:
            sess_counter += 1
            cid = f"cid-{sess_counter}"
            cache_read = 0
            inp = 18000
        payload = {
            "conversation_id": cid,
            "response": f"ANALYSIS: ok\nJSON: [{len(invocations)}]",
            "usage": {
                "input_tokens": inp,
                "cache_read_tokens": cache_read,
                "output_tokens": 200,
            },
        }
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload), stderr="")

    backend = AgySubscriptionCompilerBackend(
        model_spec="gemini-4-hydrogen-low",
        agy_bin="agy",
        max_turns=2,
        max_workers=1,
        work_dir=tmp_path,
        run_fn=fake_run,
    )
    r1 = backend(_sample_prompt("W1"))
    r2 = backend(_sample_prompt("W2"))
    r3 = backend(_sample_prompt("W3"))  # rotates after max_turns=2

    assert "JSON: [1]" in r1
    assert "JSON: [2]" in r2
    assert "JSON: [3]" in r3
    # Turn 1 opens cid-1 (full); Turn 2 reuses cid-1 (delta); Turn 3 rotates to cid-2.
    assert "--conversation" not in invocations[0]
    assert STATIC_SYSTEM_PREFIX_END in invocations[0][-1]
    assert "--conversation" in invocations[1]
    assert invocations[1][invocations[1].index("--conversation") + 1] == "cid-1"
    assert STATIC_SYSTEM_PREFIX_END not in invocations[1][-1]
    assert "--conversation" not in invocations[2]

    tel = backend.telemetry()
    assert tel["calls"] == 3
    assert tel["sessions_opened"] == 2
    assert tel["cache_read_tokens"] > 0


def test_factory_and_service_make_online_compiler_support_both_tracks(tmp_path: Path) -> None:
    # Track B: agy_sub needs NO API key.
    fn_b, model_b = _make_online_compiler(
        {
            "MR_MEM_TRUESPAN_COMPILER_MODEL": "gemini-4-hydrogen-low",
            "MR_MEM_TRUESPAN_COMPILER_PROVIDER": "agy_sub",
            "MR_MEM_TRUESPAN_AGY_WORK_DIR": str(tmp_path),
            "MR_MEM_TRUESPAN_AGY_MAX_TURNS": "6",
            "MR_MEM_TRUESPAN_AGY_MAX_WORKERS": "4",
        }
    )
    assert isinstance(fn_b, AgySubscriptionCompilerBackend)
    assert model_b == "gemini-4-hydrogen-low"
    assert fn_b.max_turns == 6
    assert fn_b.max_workers == 4

    # Track A2: gemini_batch wires through build_compiler_backend / _make_online_compiler.
    fn_a2, model_a2 = build_compiler_backend(
        {
            "MR_MEM_TRUESPAN_COMPILER_MODEL": "gemini-4-neon-low",
            "MR_MEM_TRUESPAN_COMPILER_PROVIDER": "gemini_batch",
            "MR_MEM_TRUESPAN_COMPILER_API_KEY": "fake-key",
            "MR_MEM_TRUESPAN_BATCH_SIZE": "128",
        }
    )
    assert isinstance(fn_a2, GeminiBatchCompilerBackend)
    assert model_a2 == "gemini-4-neon-low"
    assert fn_a2.batch_size == 128


def test_cold_start_bulk_compiler_uses_compile_batch_fn_and_falls_back_on_repair() -> None:
    messages = [
        {
            "session_id": "S1",
            "role": "user",
            "text": "我们决定先把编译器改成双轨后端，支持 Batch API 和 AGY 订阅并行。",
            "timestamp": "2026-12-17T10:00:00Z",
        },
        {
            "session_id": "S1",
            "role": "assistant",
            "text": "收到，双轨后端与编译层算法解耦，可以先独立落地并通过单测验收。",
            "timestamp": "2026-12-17T10:01:00Z",
        },
        {
            "session_id": "S2",
            "role": "user",
            "text": "第二段会话确认保留本地断点去重，避免重复编译。",
            "timestamp": "2026-12-17T11:00:00Z",
        },
    ]

    batch_calls: list[int] = []
    single_calls: list[str] = []

    def fake_batch(prompts: list[str]) -> list[str]:
        batch_calls.append(len(prompts))
        # Valid TrueSpan output for shard 0; invalid for shard 1 to trigger repair fallback.
        valid_s1 = (
            "ANALYSIS:\n"
            "M1.1 -> B1\n"
            "M2.1 -> B1\n"
            'JSON:\n[{"id": "B1", '
            '"text": "确立双轨编译器后端架构并决定与编译层算法解耦先行落地验收", '
            '"spans": ["M1.1", "M2.1"], "facets": ["架构决策"], "standing": true}]'
        )
        return [valid_s1] + ["INVALID_NON_JSON_OUTPUT"] * (len(prompts) - 1)

    def fake_single(prompt: str) -> str:
        single_calls.append(prompt)
        return (
            "ANALYSIS:\n"
            "M3.1 -> B1\n"
            'JSON:\n[{"id": "B1", "text": "确认离线批量编译保留本地断点去重以避免重复执行", '
            '"spans": ["M3.1"], "facets": ["工程约束"], "standing": false}]'
        )

    def fake_encode(texts: list[str]) -> np.ndarray:
        return np.ones((len(texts), 8), dtype=np.float32)

    res = FastLibraryBuilder.run_coldstart_pipeline(
        messages,
        compile_llm_fn=fake_single,
        compile_batch_fn=fake_batch,
        encode_fn=fake_encode,
        default_profile="work",
        isolate_sessions=True,
    )
    assert batch_calls == [2]  # Both shards sent in 1 batch call
    assert len(single_calls) == 1  # Only shard 1 fell back to single-call repair
    assert len(res["store"].blocks) == 2
