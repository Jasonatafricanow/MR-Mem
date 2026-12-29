"""Unified paid cloud API lock + cumulative USD circuit breaker for eval scripts.

Security / anti-bypass rules:
1. Paid synchronous cloud APIs are LOCKED by default.
2. Error messages NEVER reveal the unlock environment variable name so an autonomous
   agent cannot self-unlock by reading the exception string.
3. Even when explicitly unlocked by the owner, a positive numeric USD budget cap
   is mandatory; cumulative estimated spend is tracked from every response's
   ``usageMetadata`` and hard-halts execution the instant ``spent_usd >= cap``.
"""

from __future__ import annotations

import os
import threading
from typing import Any

# Exact per-1M-token USD rates (input_uncached, cache_read, output)
_MODEL_RATES: tuple[tuple[str, tuple[float, float, float]], ...] = (
    ("carbon", (4.00, 0.20, 20.00)),
    ("neon", (3.00, 0.15, 15.00)),
    ("hydrogen", (1.50, 0.075, 7.50)),
    ("decision", (0.50, 0.05, 0.50)),
    ("embedding", (0.15, 0.0, 0.0)),
    ("flash", (0.50, 0.05, 3.00)),
)


def estimate_usd(
    model: str,
    *,
    prompt_tokens: int = 0,
    cached_tokens: int = 0,
    output_tokens: int = 0,
) -> float:
    ml = (model or "").lower()
    pi, pc, po = (1.50, 0.075, 7.50)  # conservative default
    for key, rates in _MODEL_RATES:
        if key in ml:
            pi, pc, po = rates
            break
    uncached_in = max(0, int(prompt_tokens) - int(cached_tokens))
    return (
        uncached_in * pi + max(0, int(cached_tokens)) * pc + max(0, int(output_tokens)) * po
    ) / 1e6


class PaidApiBudgetGuard:
    """Process-local thread-safe lock + cumulative USD circuit breaker."""

    def __init__(self, *, label: str = "paid-api") -> None:
        self.label = label
        self._lock = threading.Lock()
        self.spent_usd: float = 0.0
        self.calls: int = 0
        self.max_usd: float = self._require_unlock_and_cap()

    @staticmethod
    def _require_unlock_and_cap() -> float:
        unlocked = (os.environ.get("MRMEM_ALLOW_PAID_SYNC_API") or "").strip().lower() in {
            "1",
            "true",
            "yes",
        }
        if not unlocked:
            raise RuntimeError(
                "BLOCKED: Paid synchronous cloud API is locked by default to prevent "
                "accidental billing. Switch to subscription mode "
                "(MRMEM_EVAL_BACKEND=agy_sub) or GeminiBatchCompilerBackend, "
                "or stop and report to the owner."
            )
        raw_cap = (os.environ.get("MRMEM_PAID_MAX_USD") or "").strip()
        try:
            cap = float(raw_cap)
        except ValueError:
            cap = 0.0
        if cap <= 0.0:
            raise RuntimeError(
                "BLOCKED: Paid cloud API requires an explicit positive USD budget cap "
                "configured by the owner. Stop and report to the owner."
            )
        return cap

    def before_call(self) -> None:
        with self._lock:
            if self.spent_usd >= self.max_usd:
                raise RuntimeError(
                    f"CIRCUIT BREAKER TRIPPED ({self.label}): cumulative paid API spend reached "
                    f"${self.spent_usd:.4f} >= cap ${self.max_usd:.2f}. "
                    "Execution halted; report to the owner."
                )

    def record_usage(
        self,
        model: str,
        *,
        prompt_tokens: int = 0,
        cached_tokens: int = 0,
        output_tokens: int = 0,
    ) -> float:
        delta = estimate_usd(
            model,
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            output_tokens=output_tokens,
        )
        with self._lock:
            self.calls += 1
            self.spent_usd += delta
            if self.spent_usd >= self.max_usd:
                raise RuntimeError(
                    f"CIRCUIT BREAKER TRIPPED ({self.label}): cumulative paid API spend reached "
                    f"${self.spent_usd:.4f} >= cap ${self.max_usd:.2f} after {self.calls} calls. "
                    "Execution halted; report to the owner."
                )
            return self.spent_usd

    def record_usage_metadata(self, model: str, usage_metadata: dict[str, Any] | None) -> float:
        um = usage_metadata or {}
        return self.record_usage(
            model,
            prompt_tokens=int(um.get("promptTokenCount") or 0),
            cached_tokens=int(um.get("cachedContentTokenCount") or 0),
            output_tokens=int(um.get("candidatesTokenCount") or 0),
        )

    def record_embed_texts(self, model: str, texts: list[str]) -> float:
        est_tokens = sum(max(1, len(t) // 2) for t in texts)
        return self.record_usage(model, prompt_tokens=est_tokens)
