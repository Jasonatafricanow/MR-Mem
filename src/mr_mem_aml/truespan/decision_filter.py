"""Readout-time Gemini Decisions 1 sidecar abstain & noise filter for TrueSpan v4.1+.

TrueSpan v4.1 deliberately avoids fixed Top-K cutoffs and preserves low-z multi-hop DAG
neighbors (`updates`, `after`, `continued_by`, `contradicts`). However, because whitened
Null-Z is purely relative (`(z_raw - median) / MAD`) with an `argmax` fallback when no
block crosses `z_sig`, unanswerable queries, off-topic entity collisions, or short phatic
messages can still emit small or moderate-z noisy clusters.

This sidecar reuses the MR-Mem readout-bypass architecture on Google's specialized
**Gemini Decisions API** (`POST /v1beta/decisions`, model `gemini-decision-1`):
- Evaluates a global `has_relevant_evidence` (`noul`) abstain check AND per-candidate
  `rel_<global_id>` (`noul`) relevance checks in **one single forward pass** with
  **zero output tokens**.
- Trigger modes:
  - ``"off"``: pure zero-LLM TrueSpan readout (default unless enabled).
  - ``"uncertain"``: elastic trigger when the readout looks sparse or uncertain
    (`len(summaries) <= low_hit_threshold`, `max_z < uncertain_max_z`, or
    `fallback_argmax_used == True`). High-confidence rich hits pay 0 ms / $0.
  - ``"always"``: evaluate every non-empty readout (ideal for unanswerable / abstention
    benchmarks or maximum-precision production mode).
- Multi-hop DAG protection: never prunes any block connected via `updates` / `updated_by` /
  `after` / `continued_by` / `conflict_with` to a retained block, and never drops
  unevaluated elastic-tail blocks when evidence exists.
- Paid Tier 1 egress compliance: scrubs credentials (and optional PII) via `PrivacyPolicy`
  before outbound cloud requests; strictly fail-soft on timeout/error.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from mr_mem_aml.redaction import infer_trust_zone, scrub_egress_text
from mr_mem_aml.truespan.security import PrivacyPolicy, parse_env_bool, sanitize_log_text

log = logging.getLogger(__name__)

VALID_DECISION_MODES = frozenset({"off", "uncertain", "always"})
DEFAULT_GEMINI_DECISIONS_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_GEMINI_DECISION_MODEL = "gemini-decision-1"

_HAS_EVIDENCE_INSTRUCTIONS = (
    "上述候选记忆中，是否至少有一条包含与用户查询真正相关的事实、经历、偏好、演化背景或可回答线索？"
    "注意：如果用户只是泛泛寒暄（如早安/晚安/哈哈/好的收到），或候选记忆与用户询问的核心实体/事件"
    "驴唇不对马嘴（例如仅因重名或虚构设定误撞、根本没有回答依据），则判否。"
    "如果是模糊提问或多跳演变追问，只要候选里包含相关主题或前置背景线索，则判是。"
)


def _clamp_float(val: Any, default: float, lo: float, hi: float) -> float:
    try:
        parsed = float(val)
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, parsed))


def _clamp_int(val: Any, default: int, lo: int, hi: int) -> int:
    try:
        parsed = int(val)
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, parsed))


@dataclass(frozen=True)
class GeminiDecisionConfig:
    """Configuration for the TrueSpan Gemini Decisions 1 sidecar filter."""

    mode: str = "off"  # "off" | "uncertain" | "always"
    model: str = DEFAULT_GEMINI_DECISION_MODEL
    base_url: str = DEFAULT_GEMINI_DECISIONS_BASE_URL
    api_key: str = ""
    low_hit_threshold: int = 8
    uncertain_max_z: float = 6.5
    max_eval_candidates: int = 12
    abstain_threshold: float = 0.35
    prune_threshold: float = 0.20
    timeout: float = 5.0
    proxy_url: str = ""
    trust_zone: str | None = None
    scrub_egress: bool = True
    redact_pii: bool = False

    def __post_init__(self) -> None:
        norm_mode = (self.mode or "off").strip().lower()
        if norm_mode not in VALID_DECISION_MODES:
            raise ValueError(
                f"Invalid decision mode {self.mode!r}; expected one of {sorted(VALID_DECISION_MODES)}"
            )
        object.__setattr__(self, "mode", norm_mode)
        object.__setattr__(self, "base_url", (self.base_url or DEFAULT_GEMINI_DECISIONS_BASE_URL).strip().rstrip("/"))
        object.__setattr__(self, "model", (self.model or DEFAULT_GEMINI_DECISION_MODEL).strip())
        object.__setattr__(self, "low_hit_threshold", _clamp_int(self.low_hit_threshold, 8, 1, 64))
        object.__setattr__(self, "uncertain_max_z", _clamp_float(self.uncertain_max_z, 6.5, 0.0, 50.0))
        object.__setattr__(self, "max_eval_candidates", _clamp_int(self.max_eval_candidates, 12, 1, 32))
        object.__setattr__(self, "abstain_threshold", _clamp_float(self.abstain_threshold, 0.35, 0.01, 0.99))
        object.__setattr__(self, "prune_threshold", _clamp_float(self.prune_threshold, 0.20, 0.01, 0.99))
        object.__setattr__(self, "timeout", _clamp_float(self.timeout, 5.0, 0.5, 60.0))

    @classmethod
    def from_env(
        cls,
        env: Mapping[str, str] | None = None,
        *,
        privacy: PrivacyPolicy | None = None,
    ) -> GeminiDecisionConfig | None:
        src = os.environ if env is None else env
        raw_mode = (src.get("MR_MEM_TRUESPAN_DECISION_MODE") or "").strip().lower()
        if not raw_mode:
            raw_legacy = (src.get("MR_MEM_DECISION") or "").strip().lower()
            if raw_legacy in ("1", "true", "on", "yes"):
                raw_mode = "uncertain"
            elif raw_legacy in VALID_DECISION_MODES:
                raw_mode = raw_legacy
            else:
                raw_mode = "off"
        if raw_mode not in VALID_DECISION_MODES:
            raise ValueError(
                f"MR_MEM_TRUESPAN_DECISION_MODE must be one of {sorted(VALID_DECISION_MODES)}, got {raw_mode!r}"
            )
        api_key = (
            (src.get("MR_MEM_TRUESPAN_DECISION_API_KEY") or "").strip()
            or (src.get("MR_MEM_TRUESPAN_COMPILER_API_KEY") or "").strip()
            or (src.get("GEMINI_API_KEY") or "").strip()
        )
        # If mode is off and no explicit key is configured, leave filter unconfigured unless caller opts in.
        if raw_mode == "off" and not api_key:
            return None
        base_url = (
            (src.get("MR_MEM_TRUESPAN_DECISION_URL") or "").strip().rstrip("/")
            or DEFAULT_GEMINI_DECISIONS_BASE_URL
        )
        model = (
            (src.get("MR_MEM_TRUESPAN_DECISION_MODEL") or "").strip()
            or DEFAULT_GEMINI_DECISION_MODEL
        )
        proxy_url = (
            (src.get("MR_MEM_TRUESPAN_DECISION_PROXY") or "").strip()
            or (src.get("MR_MEM_TRUESPAN_COMPILER_PROXY") or "").strip()
            or (src.get("HTTPS_PROXY") or src.get("https_proxy") or "").strip()
        )
        trust_zone = (
            (src.get("MR_MEM_TRUESPAN_DECISION_TRUST_ZONE") or "").strip()
            or (src.get("MR_MEM_TRUESPAN_COMPILER_TRUST_ZONE") or "").strip()
            or None
        )
        scrub_raw = src.get("MR_MEM_TRUESPAN_SCRUB_EGRESS")
        if scrub_raw is not None and str(scrub_raw).strip():
            scrub_egress = parse_env_bool(scrub_raw, default=True)
        elif privacy is not None:
            scrub_egress = bool(getattr(privacy, "egress_scrub", True))
        else:
            scrub_egress = True
        redact_pii = (
            bool(getattr(privacy, "egress_redact_pii", False)) if privacy is not None else False
        )
        return cls(
            mode=raw_mode,
            model=model,
            base_url=base_url,
            api_key=api_key,
            low_hit_threshold=_clamp_int(src.get("MR_MEM_TRUESPAN_DECISION_LOW_HIT_MAX"), 8, 1, 64),
            uncertain_max_z=_clamp_float(src.get("MR_MEM_TRUESPAN_DECISION_UNCERTAIN_MAX_Z"), 6.5, 0.0, 50.0),
            max_eval_candidates=_clamp_int(src.get("MR_MEM_TRUESPAN_DECISION_MAX_CANDIDATES"), 12, 1, 32),
            abstain_threshold=_clamp_float(src.get("MR_MEM_TRUESPAN_DECISION_ABSTAIN_THRESHOLD"), 0.35, 0.01, 0.99),
            prune_threshold=_clamp_float(src.get("MR_MEM_TRUESPAN_DECISION_PRUNE_THRESHOLD"), 0.20, 0.01, 0.99),
            timeout=_clamp_float(src.get("MR_MEM_TRUESPAN_DECISION_TIMEOUT"), 5.0, 0.5, 60.0),
            proxy_url=proxy_url,
            trust_zone=trust_zone,
            scrub_egress=scrub_egress,
            redact_pii=redact_pii,
        )


class GeminiDecisionFilter:
    """Elastic, DAG-safe abstain & noise filter powered by Gemini Decisions 1 (`gemini-decision-1`)."""

    def __init__(
        self,
        config: GeminiDecisionConfig,
        *,
        decide_fn: Callable[[str, dict[str, dict[str, Any]]], dict[str, Any]] | None = None,
    ) -> None:
        self.config = config
        self.trust_zone = infer_trust_zone(config.base_url, config.trust_zone)
        self._decide_fn = decide_fn
        self._lock = threading.Lock()
        self._stats: dict[str, Any] = {
            "requests": 0,
            "triggered": 0,
            "abstained": 0,
            "pruned_blocks": 0,
            "failures": 0,
            "timeouts": 0,
            "total_input_tokens": 0,
            "last_outcome": "not_checked",
        }

    @property
    def is_callable(self) -> bool:
        return self._decide_fn is not None or bool(self.config.api_key)

    def health(self) -> dict[str, Any]:
        with self._lock:
            stats = dict(self._stats)
        status = (
            "disabled"
            if self.config.mode == "off"
            else "not_checked"
            if stats["last_outcome"] == "not_checked"
            else "degraded"
            if stats["last_outcome"] in ("failure", "timeout")
            else "available"
        )
        return {
            "configured": self.is_callable,
            "status": status,
            "mode": self.config.mode,
            "model": self.config.model,
            "low_hit_threshold": self.config.low_hit_threshold,
            "uncertain_max_z": self.config.uncertain_max_z,
            "abstain_threshold": self.config.abstain_threshold,
            "prune_threshold": self.config.prune_threshold,
            **stats,
        }

    def _scrub_text(self, text: str) -> str:
        if self.trust_zone == "cloud" and (self.config.scrub_egress or self.config.redact_pii):
            return scrub_egress_text(
                text,
                trust_zone=self.trust_zone,
                redact_credentials=self.config.scrub_egress,
                redact_pii=self.config.redact_pii,
            )
        return text

    def _call_decisions_api(
        self,
        shared_input: str,
        questions: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        clean_input = self._scrub_text(shared_input)
        if self._decide_fn is not None:
            return self._decide_fn(clean_input, questions)
        if not self.config.api_key:
            raise RuntimeError("Gemini Decisions API key not configured")

        import httpx

        url = f"{self.config.base_url}/decisions"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.config.api_key,
        }
        payload = {
            "model": self.config.model,
            "input": clean_input,
            "questions": questions,
        }
        client_kwargs: dict[str, Any] = {"timeout": self.config.timeout}
        if self.config.proxy_url and not self.config.base_url.startswith(
            ("http://127.0.0.1", "http://172.", "http://localhost")
        ):
            client_kwargs["proxy"] = self.config.proxy_url
        with httpx.Client(**client_kwargs) as client:
            resp = client.post(url, headers=headers, json=payload)
            if resp.status_code >= 400:
                raise RuntimeError(
                    f"Gemini Decisions HTTP {resp.status_code}: {sanitize_log_text(resp.text, limit=240)}"
                )
            data = resp.json()
        if not isinstance(data, dict) or not isinstance(data.get("answers"), dict):
            raise RuntimeError("Gemini Decisions returned malformed response")
        return data

    @staticmethod
    def _extract_noul_prob(answers: Mapping[str, Any], key: str, default: float = 0.5) -> float:
        entry = answers.get(key)
        if not isinstance(entry, Mapping):
            return default
        raw = entry.get("noul")
        if raw is None:
            raw = entry.get("probability")
        try:
            return float(raw)
        except (TypeError, ValueError):
            return default

    def _trigger_reason(
        self,
        *,
        effective_mode: str,
        summaries: Sequence[Mapping[str, Any]],
        max_z: float,
        fallback_argmax_used: bool,
    ) -> str | None:
        if effective_mode == "off" or not summaries:
            return None
        if effective_mode == "always":
            return "always"
        reasons: list[str] = []
        if fallback_argmax_used:
            reasons.append("fallback_argmax")
        if len(summaries) <= self.config.low_hit_threshold:
            reasons.append(f"low_hit(n={len(summaries)}<={self.config.low_hit_threshold})")
        if max_z < self.config.uncertain_max_z:
            reasons.append(f"uncertain_z(max_z={max_z:.2f}<{self.config.uncertain_max_z:.2f})")
        return "+".join(reasons) if reasons else None

    def filter_readout(
        self,
        *,
        query: str,
        summaries: Sequence[dict[str, Any]],
        spans: Sequence[dict[str, Any]],
        conflict_pairs: Sequence[list[str]],
        dag_neighbors: Mapping[str, set[str]] | None = None,
        fallback_argmax_used: bool = False,
        as_of: str | None = None,
        mode_override: str | None = None,
    ) -> dict[str, Any]:
        """Run optional Gemini Decisions 1 abstain & DAG-safe noise filter on a TrueSpan readout.

        Returns a dict with:
        - ``summaries``: filtered list of summary dicts (chronological order preserved)
        - ``spans``: filtered list of span dicts
        - ``conflict_pairs``: filtered conflict pairs
        - ``abstained``: bool (True if the sidecar judged the readout irrelevant/unanswerable)
        - ``meta``: structured telemetry dict suitable for response metadata & benchmarks
        """
        eff_mode = self.config.mode
        if mode_override is not None and str(mode_override).strip():
            cand_mode = str(mode_override).strip().lower()
            if cand_mode in VALID_DECISION_MODES:
                eff_mode = cand_mode

        max_z = max((float(s.get("z_score", 0.0)) for s in summaries), default=0.0)
        reason = self._trigger_reason(
            effective_mode=eff_mode,
            summaries=summaries,
            max_z=max_z,
            fallback_argmax_used=fallback_argmax_used,
        )
        with self._lock:
            self._stats["requests"] += 1

        base_meta: dict[str, Any] = {
            "mode": eff_mode,
            "model": self.config.model,
            "triggered": False,
            "trigger_reason": reason,
            "abstained": False,
            "has_evidence_prob": None,
            "evaluated_count": 0,
            "pruned_sb_ids": [],
            "dag_protected_sb_ids": [],
            "input_tokens": 0,
            "elapsed_ms": 0,
            "fallback_argmax_used": bool(fallback_argmax_used),
            "max_z_score": round(max_z, 4),
            "outcome": "skipped",
        }
        if reason is None:
            return {
                "summaries": list(summaries),
                "spans": list(spans),
                "conflict_pairs": list(conflict_pairs),
                "abstained": False,
                "meta": base_meta,
            }
        if not self.is_callable:
            base_meta["outcome"] = "unconfigured"
            return {
                "summaries": list(summaries),
                "spans": list(spans),
                "conflict_pairs": list(conflict_pairs),
                "abstained": False,
                "meta": base_meta,
            }

        # Select top candidates by z_score descending for single-forward-pass evaluation
        ranked = sorted(summaries, key=lambda s: -float(s.get("z_score", 0.0)))
        eval_cands = ranked[: self.config.max_eval_candidates]
        eval_ids = {str(s["global_id"]) for s in eval_cands}

        ref_date = (as_of or "").strip() or datetime.now(UTC).strftime("%Y-%m-%d")
        lines = [
            f"当前参考时间: {ref_date[:19]}",
            f"用户查询/消息: {query.strip()}",
            "",
            "召回的候选记忆摘要:",
        ]
        questions: dict[str, dict[str, Any]] = {
            "has_relevant_evidence": {
                "type": "noul",
                "instructions": _HAS_EVIDENCE_INSTRUCTIONS,
            }
        }
        for s in eval_cands:
            gid = str(s["global_id"])
            ts = str(s.get("occurred_at_hint") or s.get("timestamp") or "")[:19]
            txt = str(s.get("text") or "").replace("\n", " ")[:320]
            lines.append(f"[{gid}] ({ts}, z={float(s.get('z_score', 0.0)):.2f}): {txt}")
            questions[f"rel_{gid}"] = {
                "type": "noul",
                "instructions": (
                    f"记忆 [{gid}] 是否与用户查询实质相关"
                    "（包含直接答案、同主题事实偏好、或合理的多跳演化前置背景）？纯粹无关噪音则判否。"
                ),
            }

        t0 = time.monotonic()
        with self._lock:
            self._stats["triggered"] += 1
        base_meta["triggered"] = True
        base_meta["evaluated_count"] = len(eval_cands)

        try:
            response = self._call_decisions_api("\n".join(lines), questions)
        except Exception as exc:
            elapsed_ms = round((time.monotonic() - t0) * 1000)
            is_timeout = isinstance(exc, TimeoutError) or "timeout" in type(exc).__name__.lower()
            outcome = "timeout" if is_timeout else "failure"
            log.warning("truespan decision filter fail-soft (%s)", type(exc).__name__)
            with self._lock:
                self._stats["last_outcome"] = outcome
                if is_timeout:
                    self._stats["timeouts"] += 1
                else:
                    self._stats["failures"] += 1
            base_meta["elapsed_ms"] = elapsed_ms
            base_meta["outcome"] = outcome
            return {
                "summaries": list(summaries),
                "spans": list(spans),
                "conflict_pairs": list(conflict_pairs),
                "abstained": False,
                "meta": base_meta,
            }

        elapsed_ms = round((time.monotonic() - t0) * 1000)
        answers = response.get("answers") or {}
        usage = response.get("usage") or {}
        input_tokens = int(usage.get("total_input_tokens") or usage.get("total_tokens") or 0)
        has_ev_prob = self._extract_noul_prob(answers, "has_relevant_evidence", default=1.0)
        rel_probs: dict[str, float] = {
            str(s["global_id"]): self._extract_noul_prob(
                answers, f"rel_{s['global_id']}", default=1.0
            )
            for s in eval_cands
        }

        base_meta["has_evidence_prob"] = round(has_ev_prob, 4)
        base_meta["input_tokens"] = input_tokens
        base_meta["elapsed_ms"] = elapsed_ms
        base_meta["outcome"] = "ok"

        # Gate 1: Full abstain when overall evidence probability is below threshold
        if has_ev_prob < self.config.abstain_threshold:
            pruned_all = [str(s["global_id"]) for s in summaries]
            base_meta["abstained"] = True
            base_meta["pruned_sb_ids"] = pruned_all
            with self._lock:
                self._stats["last_outcome"] = "ok"
                self._stats["abstained"] += 1
                self._stats["pruned_blocks"] += len(pruned_all)
                self._stats["total_input_tokens"] += input_tokens
            return {
                "summaries": [],
                "spans": [],
                "conflict_pairs": [],
                "abstained": True,
                "meta": base_meta,
            }

        # Gate 2: Conservative per-block noise pruning with full multi-hop DAG neighbor protection
        seed_kept: set[str] = {
            gid for gid, prob in rel_probs.items() if prob >= self.config.prune_threshold
        }
        if not seed_kept and rel_probs:
            best_gid, best_prob = max(rel_probs.items(), key=lambda kv: kv[1])
            if best_prob >= 0.15:
                seed_kept.add(best_gid)
            else:
                # Every evaluated candidate scored near-zero despite marginal has_ev_prob -> abstain
                pruned_all = [str(s["global_id"]) for s in summaries]
                base_meta["abstained"] = True
                base_meta["pruned_sb_ids"] = pruned_all
                with self._lock:
                    self._stats["last_outcome"] = "ok"
                    self._stats["abstained"] += 1
                    self._stats["pruned_blocks"] += len(pruned_all)
                    self._stats["total_input_tokens"] += input_tokens
                return {
                    "summaries": [],
                    "spans": [],
                    "conflict_pairs": [],
                    "abstained": True,
                    "meta": base_meta,
                }

        # Build bidirectional DAG adjacency from passed dag_neighbors + summary metadata
        adj: dict[str, set[str]] = {}
        if dag_neighbors:
            for gid, nbs in dag_neighbors.items():
                adj.setdefault(gid, set()).update(nbs)
                for nb in nbs:
                    adj.setdefault(nb, set()).add(gid)
        for s in summaries:
            gid = str(s["global_id"])
            for nb in list(s.get("updated_by") or ()) + list(s.get("conflict_with") or ()):
                nb_s = str(nb)
                adj.setdefault(gid, set()).add(nb_s)
                adj.setdefault(nb_s, set()).add(gid)

        # Protect all DAG-linked neighbors of retained seeds (including low-z multi-hop ancestors/updates)
        dag_protected: set[str] = set()
        for gid in list(seed_kept):
            for nb in adj.get(gid, ()):
                if nb in eval_ids and nb not in seed_kept:
                    dag_protected.add(nb)

        # Keep: (a) retained seeds, (b) DAG-protected neighbors, (c) unevaluated elastic tail
        kept_ids: set[str] = set(seed_kept) | dag_protected | {
            str(s["global_id"]) for s in summaries if str(s["global_id"]) not in eval_ids
        }
        pruned_ids = [str(s["global_id"]) for s in summaries if str(s["global_id"]) not in kept_ids]

        kept_summaries: list[dict[str, Any]] = []
        allowed_span_ids: set[str] = set()
        for s in summaries:
            gid = str(s["global_id"])
            if gid not in kept_ids:
                continue
            item = dict(s)
            if gid in rel_probs:
                item["decision_prob"] = round(rel_probs[gid], 4)
            kept_summaries.append(item)
            allowed_span_ids.update(str(sid) for sid in (s.get("spans") or ()))

        kept_spans = [
            sp for sp in spans if str(sp.get("span_id")) in allowed_span_ids or bool(sp.get("raw_fallback"))
        ]
        kept_conflicts = [
            pair
            for pair in conflict_pairs
            if len(pair) == 2 and str(pair[0]) in kept_ids and str(pair[1]) in kept_ids
        ]

        base_meta["pruned_sb_ids"] = pruned_ids
        base_meta["dag_protected_sb_ids"] = sorted(dag_protected)
        with self._lock:
            self._stats["last_outcome"] = "ok"
            self._stats["pruned_blocks"] += len(pruned_ids)
            self._stats["total_input_tokens"] += input_tokens

        return {
            "summaries": kept_summaries,
            "spans": kept_spans,
            "conflict_pairs": kept_conflicts,
            "abstained": False,
            "meta": base_meta,
        }
