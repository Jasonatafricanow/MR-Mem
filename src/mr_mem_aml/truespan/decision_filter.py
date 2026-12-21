"""Readout-time Gemini Decisions 1 sidecar abstain & noise filter for TrueSpan v4.1+.

TrueSpan v4.1 deliberately avoids fixed Top-K cutoffs and preserves low-z multi-hop DAG
neighbors (`updates`, `after`, `continued_by`, `contradicts`). However, because whitened
Null-Z is purely relative (`(z_raw - median) / MAD`) with an `argmax` fallback when no
block crosses `z_sig`, unanswerable queries, off-topic entity collisions, temporal/location
mismatches, or short phatic messages can still emit noisy clusters.

This sidecar reuses the MR-Mem readout-bypass architecture on Google's specialized
**Gemini Decisions API** (`POST /v1beta/decisions`, model `gemini-decision-1`):
- Evaluates a global `has_relevant_evidence` (`noul`) abstain check AND per-candidate
  `rel_<global_id>` (`noul`) relevance checks in **one single forward pass** with
  **zero output tokens**.
- Local short-circuit: when ``fallback_argmax_used == True`` (zero blocks crossed
  `z_sig`/`z_span_or`/`z_dir_or`), ``uncertain`` and ``always`` modes immediately abstain
  locally with **0 cloud calls and 0 ms overhead**.
- Trigger modes:
  - ``"off"``: pure zero-LLM TrueSpan readout (default unless enabled).
  - ``"uncertain"``: elastic trigger when ``max_z < uncertain_max_z`` OR the query carries
    explicit verification/question or temporal/location anchor cues (catching high-z wrong-
    month / wrong-location adversarial queries while skipping crisp single-point keyword
    hits with 0 ms overhead).
  - ``"always"``: evaluate every non-short-circuited non-empty readout.
- Multi-hop DAG closure & orphan span cleanup: evaluates up to ``max_eval_candidates``
  (default 28) top-z blocks, retains ``seed_kept`` plus the full DAG-connected closure
  (``updates`` / ``updated_by`` / ``after`` / ``continued_by`` / ``conflict_with``) across
  all returned blocks, drops unlinked tail blocks, and prunes orphan spans from dropped
  blocks.
- Paid Tier 1 egress compliance: scrubs credentials (and optional PII) via `PrivacyPolicy`
  before outbound cloud requests; strictly fail-soft on timeout/error.
"""

from __future__ import annotations

import logging
import os
import re
import threading
import time
from collections import deque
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

# Triggers cloud verification in `uncertain` mode even on high-z hits when the query contains
# explicit temporal/location anchors or verification question forms (e.g. wrong-month / wrong-place
# adversarial queries whose entity keywords still spike BM25/BGE z_score).
_QUESTION_OR_ANCHOR_RE = re.compile(
    r"(?:"
    r"\d{4}\s*[-/年]\s*\d{1,2}"
    r"|\d{1,2}\s*月(?:\s*\d{1,2}\s*[日号])?"
    r"|去年|前年|上个月|上月|昨天|昨晚|昨夜|今天|今早|今晚"
    r"|吗|有没有|是否|是不是|对不对|在哪|哪儿|哪里|哪些|什么时候|哪天|哪个月"
    r"|[?？]"
    r"|\b(?:did|does|do|was|were|have|has|had|when|where|which|january|february|march|"
    r"april|may|june|july|august|september|october|november|december|20\d{2}|yesterday|"
    r"last\s+(?:week|month|year))\b"
    r")",
    flags=re.IGNORECASE,
)

_RECENCY_EVAL_RE = re.compile(
    r"(今天|昨天|昨晚|今晚|当天|刚刚|刚才|最近|截至当前|yesterday|today)", flags=re.IGNORECASE
)

_HAS_EVIDENCE_INSTRUCTIONS = (
    "判断候选记忆中是否包含能回应用户查询的真实线索。请严格按以下优先级裁定：\n"
    "1.【一票否决·错位与无关】若用户只是泛泛寒暄、问的是无关/虚构事件（例如问用户本人却只召回虚构角色），"
    "或用户明确限定了具体时间锚点（某年某月/具体日期）或具体地点（某国家/城市/商圈），"
    "而候选记忆里只有明显不同月份/年份或明显不同地点的相似事件——即便事件本身或菜名/话题相似，也必须判否。\n"
    "2.【多维综合放行】在不存在上述时间/地点矛盾的前提下，若用户提出的是长问题、多跳追问、多领域对比或枚举汇总，"
    "只要至少有一条候选记忆覆盖了其中任意真实子问题或前置演化线索，即判是。\n"
    "3.【隐式画像与常驻约束放行】在不存在上述时间/地点矛盾或虚构越界的前提下，若用户提出的是方案选择、建议咨询或偏好决策，"
    "而候选记忆或常驻约束中记录了该用户的真实健康禁忌、饮食/作息偏好、家庭人际边界或长期协作规矩，"
    "即使与查询字面关键词零重合，只要能实质影响决策或排除选项，即判是。"
)


def _has_question_or_anchor_cue(query: str) -> bool:
    return bool(_QUESTION_OR_ANCHOR_RE.search(query or ""))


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
    low_hit_threshold: int = 0  # disabled by default so crisp single-point high-z hits pay 0ms
    uncertain_max_z: float = 6.5
    max_eval_candidates: int = 28
    abstain_threshold: float = 0.35
    prune_threshold: float = 0.20
    small_corpus_block_threshold: int = 150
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
        object.__setattr__(
            self,
            "base_url",
            (self.base_url or DEFAULT_GEMINI_DECISIONS_BASE_URL).strip().rstrip("/"),
        )
        object.__setattr__(self, "model", (self.model or DEFAULT_GEMINI_DECISION_MODEL).strip())
        object.__setattr__(self, "low_hit_threshold", _clamp_int(self.low_hit_threshold, 0, 0, 64))
        object.__setattr__(self, "uncertain_max_z", _clamp_float(self.uncertain_max_z, 6.5, 0.0, 50.0))
        object.__setattr__(
            self, "max_eval_candidates", _clamp_int(self.max_eval_candidates, 28, 1, 64)
        )
        object.__setattr__(
            self, "abstain_threshold", _clamp_float(self.abstain_threshold, 0.35, 0.01, 0.99)
        )
        object.__setattr__(
            self, "prune_threshold", _clamp_float(self.prune_threshold, 0.20, 0.01, 0.99)
        )
        object.__setattr__(
            self,
            "small_corpus_block_threshold",
            _clamp_int(self.small_corpus_block_threshold, 150, 0, 10000),
        )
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
            low_hit_threshold=_clamp_int(src.get("MR_MEM_TRUESPAN_DECISION_LOW_HIT_MAX"), 0, 0, 64),
            uncertain_max_z=_clamp_float(
                src.get("MR_MEM_TRUESPAN_DECISION_UNCERTAIN_MAX_Z"), 6.5, 0.0, 50.0
            ),
            max_eval_candidates=_clamp_int(
                src.get("MR_MEM_TRUESPAN_DECISION_MAX_CANDIDATES"), 28, 1, 64
            ),
            abstain_threshold=_clamp_float(
                src.get("MR_MEM_TRUESPAN_DECISION_ABSTAIN_THRESHOLD"), 0.35, 0.01, 0.99
            ),
            prune_threshold=_clamp_float(
                src.get("MR_MEM_TRUESPAN_DECISION_PRUNE_THRESHOLD"), 0.20, 0.01, 0.99
            ),
            small_corpus_block_threshold=_clamp_int(
                src.get("MR_MEM_TRUESPAN_DECISION_SMALL_CORPUS_MAX_BLOCKS"), 150, 0, 10000
            ),
            timeout=_clamp_float(src.get("MR_MEM_TRUESPAN_DECISION_TIMEOUT"), 5.0, 0.5, 60.0),
            proxy_url=proxy_url,
            trust_zone=trust_zone,
            scrub_egress=scrub_egress,
            redact_pii=redact_pii,
        )


class GeminiDecisionFilter:
    """Elastic, DAG-safe abstain & noise filter powered by Gemini Decisions 1 (`gemini-decision-1`)."""

    @classmethod
    def from_env(
        cls,
        env: Mapping[str, str] | None = None,
        *,
        privacy: PrivacyPolicy | None = None,
    ) -> GeminiDecisionFilter | None:
        cfg = GeminiDecisionConfig.from_env(env, privacy=privacy)
        return cls(cfg) if cfg is not None else None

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
            "short_circuited": 0,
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
            "max_eval_candidates": self.config.max_eval_candidates,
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
        query: str,
        summaries: Sequence[Mapping[str, Any]],
        max_z: float,
    ) -> str | None:
        if effective_mode == "off" or not summaries:
            return None
        if effective_mode == "always":
            return "always"
        reasons: list[str] = []
        if max_z < self.config.uncertain_max_z:
            reasons.append(f"uncertain_z(max_z={max_z:.2f}<{self.config.uncertain_max_z:.2f})")
        if _has_question_or_anchor_cue(query):
            reasons.append("question_or_anchor_cue")
        if self.config.low_hit_threshold > 0 and len(summaries) <= self.config.low_hit_threshold:
            reasons.append(f"low_hit(n={len(summaries)}<={self.config.low_hit_threshold})")
        return "+".join(reasons) if reasons else None

    @staticmethod
    def _build_dag_adjacency(
        summaries: Sequence[Mapping[str, Any]],
        dag_neighbors: Mapping[str, set[str]] | None,
    ) -> dict[str, set[str]]:
        adj: dict[str, set[str]] = {}
        if dag_neighbors:
            for gid, nbs in dag_neighbors.items():
                gid_s = str(gid)
                for nb in nbs:
                    nb_s = str(nb)
                    if nb_s and nb_s != gid_s:
                        adj.setdefault(gid_s, set()).add(nb_s)
                        adj.setdefault(nb_s, set()).add(gid_s)
        for s in summaries:
            gid = str(s["global_id"])
            edges = (
                list(s.get("updates") or ())
                + list(s.get("updated_by") or ())
                + list(s.get("after") or ())
                + list(s.get("continued_by") or ())
                + list(s.get("conflict_with") or ())
            )
            for nb in edges:
                nb_s = str(nb)
                if nb_s and nb_s != gid:
                    adj.setdefault(gid, set()).add(nb_s)
                    adj.setdefault(nb_s, set()).add(gid)
        return adj

    def filter_readout(
        self,
        *,
        query: str,
        summaries: Sequence[dict[str, Any]],
        spans: Sequence[dict[str, Any]],
        conflict_pairs: Sequence[list[str]],
        dag_neighbors: Mapping[str, set[str]] | None = None,
        fallback_argmax_used: bool = False,
        active_block_count: int | None = None,
        standing_blocks: Sequence[Mapping[str, Any]] | None = None,
        has_semantic_standing_hits: bool = False,
        macro_overview_text: str | None = None,
        as_of: str | None = None,
        mode_override: str | None = None,
    ) -> dict[str, Any]:
        """Run optional Gemini Decisions 1 abstain & DAG-safe noise filter on a TrueSpan readout.

        Returns a dict with:
        - ``summaries``: filtered list of summary dicts (chronological order preserved)
        - ``spans``: filtered list of span dicts (orphan spans from dropped blocks removed)
        - ``conflict_pairs``: filtered conflict pairs
        - ``abstained``: bool (True if locally short-circuited or judged irrelevant/mismatched)
        - ``meta``: structured telemetry dict suitable for response metadata & benchmarks
        """
        eff_mode = self.config.mode
        if mode_override is not None and str(mode_override).strip():
            cand_mode = str(mode_override).strip().lower()
            if cand_mode in VALID_DECISION_MODES:
                eff_mode = cand_mode

        max_z = max((float(s.get("z_score", 0.0)) for s in summaries), default=0.0)
        with self._lock:
            self._stats["requests"] += 1

        is_small_corpus = (
            active_block_count is not None
            and self.config.small_corpus_block_threshold > 0
            and int(active_block_count) < self.config.small_corpus_block_threshold
        )
        base_meta: dict[str, Any] = {
            "mode": eff_mode,
            "model": self.config.model,
            "triggered": False,
            "short_circuited": False,
            "trigger_reason": None,
            "abstained": False,
            "has_evidence_prob": None,
            "evaluated_count": 0,
            "pruned_sb_ids": [],
            "dag_protected_sb_ids": [],
            "input_tokens": 0,
            "elapsed_ms": 0,
            "fallback_argmax_used": bool(fallback_argmax_used),
            "active_block_count": active_block_count,
            "small_corpus_guard": is_small_corpus,
            "max_z_score": round(max_z, 4),
            "outcome": "skipped",
        }

        has_extra_ctx = bool(standing_blocks) or bool((macro_overview_text or "").strip())
        if eff_mode == "off" or (not summaries and not has_extra_ctx):
            return {
                "summaries": list(summaries),
                "spans": list(spans),
                "conflict_pairs": list(conflict_pairs),
                "abstained": False,
                "meta": base_meta,
            }

        # Gate 0: Local zero-cost short-circuit abstain when TrueSpan fell back to argmax
        # (zero blocks crossed z_sig / z_span_or / z_dir_or).
        # On small corpora (< 150 active blocks) or when Tier-2 semantic standing hits exist,
        # never blind-abstain locally; forward candidates to Decisions 1 for semantic review.
        has_macro_text = bool((macro_overview_text or "").strip())
        if (
            fallback_argmax_used
            and not is_small_corpus
            and not has_semantic_standing_hits
            and not has_macro_text
        ):
            pruned_all = [str(s["global_id"]) for s in summaries]
            base_meta["short_circuited"] = True
            base_meta["trigger_reason"] = "fallback_argmax_short_circuit"
            base_meta["abstained"] = True
            base_meta["pruned_sb_ids"] = pruned_all
            base_meta["outcome"] = "short_circuit_abstain"
            with self._lock:
                self._stats["short_circuited"] += 1
                self._stats["abstained"] += 1
                self._stats["pruned_blocks"] += len(pruned_all)
                if self._stats["last_outcome"] == "not_checked":
                    self._stats["last_outcome"] = "ok"
            return {
                "summaries": [],
                "spans": [],
                "conflict_pairs": [],
                "abstained": True,
                "meta": base_meta,
            }

        if fallback_argmax_used and (
            is_small_corpus or has_semantic_standing_hits or has_macro_text
        ):
            if is_small_corpus:
                reason: str | None = "small_corpus_fallback_argmax"
            elif has_semantic_standing_hits:
                reason = "standing_semantic_verify"
            else:
                reason = "macro_overview_verify"
        elif not summaries and has_extra_ctx:
            reason = "standing_or_macro_only"
        else:
            reason = self._trigger_reason(
                effective_mode=eff_mode,
                query=query,
                summaries=summaries,
                max_z=max_z,
            )
        base_meta["trigger_reason"] = reason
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

        # Select top candidates by z_score descending for single-forward-pass evaluation;
        # for explicit recency queries, also include newest blocks so recent events aren't
        # buried behind older lexical matches.
        ranked = sorted(summaries, key=lambda s: -float(s.get("z_score", 0.0)))
        eval_cands = list(ranked[: self.config.max_eval_candidates])
        seen_eval = {str(s["global_id"]) for s in eval_cands}
        for st_hit in summaries:
            if st_hit.get("standing_semantic_hit"):
                gid_st = str(st_hit["global_id"])
                if gid_st not in seen_eval:
                    eval_cands.append(st_hit)
                    seen_eval.add(gid_st)
        if _RECENCY_EVAL_RE.search(query) and len(summaries) > len(eval_cands):
            newest = sorted(
                summaries,
                key=lambda s: str(s.get("occurred_at_hint") or s.get("timestamp") or ""),
                reverse=True,
            )[:8]
            for nb in newest:
                gid_nb = str(nb["global_id"])
                if gid_nb not in seen_eval:
                    eval_cands.append(nb)
                    seen_eval.add(gid_nb)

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
                    f"记忆 [{gid}] 是否与用户查询实质相关（包含直接答案、同主题事实、任一子问题的前置演化线索，"
                    "或能实质约束/影响当前方案选择的个人健康禁忌、饮食生活偏好与长期协作规矩），"
                    "且未与查询明确限定的月份/年份或国家/城市地点发生矛盾？"
                    "无关噪音、虚构越界或时间/地点错位必须判否。"
                ),
            }

        has_standing_ctx = bool(standing_blocks)
        if has_standing_ctx:
            lines.append("")
            lines.append("常驻偏好与长期约束 (STANDING):")
            for sb_st in standing_blocks or ():
                st_gid = str(sb_st.get("global_id") or "")
                st_txt = str(sb_st.get("text") or "").replace("\n", " ")[:240]
                q_suffix = ""
                if sb_st.get("spans"):
                    qs = " | ".join(
                        str(qsp.get("full_text") or "").replace("\n", " ")[:120]
                        for qsp in sb_st["spans"][:2]
                    )
                    if qs:
                        q_suffix = f" ({qs})"
                lines.append(f"[STANDING:{st_gid}]: {st_txt}{q_suffix}")
            questions["rel_standing"] = {
                "type": "noul",
                "instructions": (
                    "常驻偏好与长期约束 (STANDING) 中是否包含可直接回答、约束或影响当前用户查询的实质依据？"
                    "若与当前查询主题完全无关（例如虚构或未发生过的事件），必须判否。"
                ),
            }

        macro_snippet = (macro_overview_text or "").strip()
        has_macro_ctx = bool(macro_snippet)
        if has_macro_ctx:
            lines.append("")
            lines.append("全局记忆时间线概览 (MACRO_OVERVIEW):")
            lines.append(macro_snippet[:2400])
            questions["rel_macro"] = {
                "type": "noul",
                "instructions": (
                    "全局记忆时间线概览 (MACRO_OVERVIEW) 中是否包含与用户查询直接对应的真实历史事件或可总结的实质脉络？"
                    "若查询询问库中根本不存在的虚构话题或未发生过的事件，必须判否。"
                ),
            }

        t0 = time.monotonic()
        with self._lock:
            self._stats["triggered"] += 1
        base_meta["triggered"] = True
        base_meta["evaluated_count"] = len(eval_cands)

        try:
            response = self._call_decisions_api("\n".join(lines), questions)
        except Exception as exc:  # noqa: BLE001 - external decision API fail-soft fallback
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
        standing_prob = (
            self._extract_noul_prob(answers, "rel_standing", default=0.0)
            if has_standing_ctx
            else 0.0
        )
        macro_prob = (
            self._extract_noul_prob(answers, "rel_macro", default=0.0)
            if has_macro_ctx
            else 0.0
        )

        base_meta["has_evidence_prob"] = round(has_ev_prob, 4)
        if has_standing_ctx:
            base_meta["standing_prob"] = round(standing_prob, 4)
        if has_macro_ctx:
            base_meta["macro_prob"] = round(macro_prob, 4)
        base_meta["input_tokens"] = input_tokens
        base_meta["elapsed_ms"] = elapsed_ms
        base_meta["outcome"] = "ok"

        # Gate 1: Full abstain when overall evidence probability is below threshold.
        # Note: standing_blocks and macro_overview are already included inside shared_input
        # above, so Decisions 1 directly accounts for them when scoring has_relevant_evidence.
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

        # Gate 2: Seed retention + full multi-hop DAG closure across ALL returned blocks
        # (unlinked tail blocks outside eval_cands are NOT unconditionally retained).
        seed_kept: set[str] = {
            gid for gid, prob in rel_probs.items() if prob >= self.config.prune_threshold
        }
        extra_ev_kept = (
            (has_standing_ctx and standing_prob >= self.config.prune_threshold)
            or (has_macro_ctx and macro_prob >= self.config.prune_threshold)
        )
        if not seed_kept and rel_probs and not extra_ev_kept:
            best_gid, best_prob = max(rel_probs.items(), key=lambda kv: kv[1])
            if best_prob >= 0.15:
                seed_kept.add(best_gid)
            else:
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

        all_summary_ids = {str(s["global_id"]) for s in summaries}
        adj = self._build_dag_adjacency(summaries, dag_neighbors)

        # Full BFS DAG closure within returned summaries (including low-z and tail DAG neighbors)
        dag_protected: set[str] = set()
        visited = set(seed_kept)
        queue: deque[str] = deque(seed_kept)
        while queue:
            cur = queue.popleft()
            for nb in adj.get(cur, ()):
                if nb in all_summary_ids and nb not in visited:
                    visited.add(nb)
                    dag_protected.add(nb)
                    queue.append(nb)

        kept_ids: set[str] = set(seed_kept) | dag_protected
        pruned_ids = [str(s["global_id"]) for s in summaries if str(s["global_id"]) not in kept_ids]

        kept_summaries: list[dict[str, Any]] = []
        allowed_span_ids: set[str] = set()
        pruned_span_ids: set[str] = set()
        for s in summaries:
            gid = str(s["global_id"])
            sp_ids = [str(sid) for sid in (s.get("spans") or ())]
            if gid not in kept_ids:
                pruned_span_ids.update(sp_ids)
                continue
            item = dict(s)
            if gid in rel_probs:
                item["decision_prob"] = round(rel_probs[gid], 4)
            kept_summaries.append(item)
            allowed_span_ids.update(sp_ids)

        # Retain only spans bound to kept summaries (plus genuine unbound raw_fallback spans)
        kept_spans = [
            sp
            for sp in spans
            if str(sp.get("span_id")) in allowed_span_ids
            or (bool(sp.get("raw_fallback")) and str(sp.get("span_id")) not in pruned_span_ids)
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
