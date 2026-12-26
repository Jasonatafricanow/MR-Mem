"""Thin production HTTP/MCP service adapter over TrueSpan v4.1.1 (SQLite WAL + DynamicSessionRuntime)."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace as dc_replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from mr_mem.contracts.compile_profile import (
    CompileProfile,
    parse_compile_profile,
    resolve_scope_compile_profile,
    scrub_forbidden_numbers_lossless,
)
from mr_mem_aml.truespan.body_proposal import (
    ADMISSION_PATH_FALLBACK,
    ADMISSION_PATH_FAST,
    ADMISSION_PATH_REPAIRED,
    admit_or_fallback,
    build_body_piggyback_instruction,
    build_inline_proposal_telemetry,
    parse_body_proposal,
    split_body_piggyback_instruction,
)
from mr_mem_aml.truespan.colocated_redaction import build_colocated_span_redactor
from mr_mem_aml.truespan.compiler_backends import (
    build_compiler_backend,
    parse_gemini_model_and_thinking,
)
from mr_mem_aml.truespan.contract import (
    FORGET_DIRECTIVE_GUARD_RE,
    CompiledSB,
    ContractViolation,
    close_orphan_assistant_evidence,
    en_light_stem,
    extract_noop_span_ids,
    lint_sb_text,
    parse_and_lock_window,
)
from mr_mem_aml.truespan.decision_filter import (
    VALID_DECISION_MODES,
    GeminiDecisionFilter,
)
from mr_mem_aml.truespan.engine import (
    SpanAssetRef,
    StoredSB,
    TrueSpanStore,
    build_forget_safe_span_accessor,
    dewrap_query,
    normalize_span_asset,
    tokenize_mixed,
)
from mr_mem_aml.truespan.inspiration_trigger import (
    SQLiteInspirationStore,
    _is_sb_live_canonical,
    discover_sleep_inspirations,
    revalidate_pending_inspirations,
    select_preturn_inspiration_piggyback,
    settle_inspiration_feedback,
)
from mr_mem_aml.truespan.project_tree import build_emergent_project_trees
from mr_mem_aml.truespan.purge import purge_truespan_store
from mr_mem_aml.truespan.runtime_modes import local_ngram_encode
from mr_mem_aml.truespan.security import (
    AuditLedger,
    ForbiddenRequest,
    InvalidRequest,
    PrivacyPolicy,
    match_scope,
    parse_env_bool,
    project_search_abstract_only,
    redact_pii_text,
    redact_secrets,
    sanitize_log_text,
    scrub_ingest_payload,
    split_and_scrub_compiler_prompt,
)
from mr_mem_aml.truespan.segmenter import VALID_SOURCE_KINDS, Span, presegment_messages
from mr_mem_aml.truespan.storage_sqlite import SCHEMA_VERSION, SQLiteTrueSpanRepository
from mr_mem_aml.truespan.stretch import build_stretches_from_store
from mr_mem_aml.truespan.tenant_pool import extract_tenant_id

log = logging.getLogger(__name__)
_UNSET_DECISION_FILTER: Any = object()

READOUT_PRESETS: dict[str, dict[str, Any]] = {
    "v4.1_benchmark": {
        "z_sig": 4.05,
        "z_span_or": 5.45,
        "z_dir_or": 4.80,
        "dag_hop2_z": 2.10,
        "stage_d_z": None,
        "s3_struct_min_seeds": None,
        "sup_deref_z": 1.80,
        "raw_fallback_z": 5.30,
    },
    "v4.1_interactive": {
        "z_sig": 3.80,
        "z_span_or": 5.15,
        "z_dir_or": 4.55,
        "dag_hop2_z": 2.10,
        "stage_d_z": None,
        "s3_struct_min_seeds": None,
        "sup_deref_z": 1.80,
        "raw_fallback_z": 5.30,
    },
}


DEFAULT_STANDING_MAX_CHARS: int = 1200
DEFAULT_MACRO_OVERVIEW_MAX_CHARS: int = 12000
DEFAULT_TIME_WINDOW_MAX_SPANS: int = 200
VALID_OVERVIEW_MODES: frozenset[str] = frozenset({"auto", "always", "off"})
VALID_ADD_FALLBACK_MODES: tuple[str, ...] = ("deterministic", "online_llm")
_UNSET: Any = object()


def span_content_sha256(text: str) -> str:
    """Canonical SHA-256 of normalized span text for (session_id, role, content_sha256) dedup."""
    normalized = (text or "").replace("\r\n", "\n").strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def span_dedup_key(session_id: str, role: str, text: str) -> tuple[str, str, str]:
    """Build canonical span-level incremental deduplication key."""
    return (
        str(session_id or "").strip(),
        str(role or "").strip(),
        span_content_sha256(text),
    )


def _renumber_spans(spans: Sequence[Span], *, start_msg_idx: int) -> list[Span]:
    """Renumber surviving spans contiguously from ``start_msg_idx`` while preserving message grouping."""
    if not spans:
        return []
    out: list[Span] = []
    cur_orig_msg_idx: int | None = None
    next_midx = int(start_msg_idx) - 1
    part_idx = 0
    for sp in spans:
        if sp.msg_idx != cur_orig_msg_idx:
            cur_orig_msg_idx = sp.msg_idx
            next_midx += 1
            part_idx = 1
        else:
            part_idx += 1
        msg_id = f"M{next_midx}"
        out.append(
            dc_replace(
                sp,
                span_id=f"{msg_id}.{part_idx}",
                msg_id=msg_id,
                msg_idx=next_midx,
                part_idx=part_idx,
            )
        )
    return out


def _is_local_http_url(url: str) -> bool:
    """Return True when ``url`` points to a loopback or private container/LAN HTTP endpoint."""
    from urllib.parse import urlparse

    host = (urlparse(url).hostname or "").strip().lower()
    if host in {"127.0.0.1", "localhost", "::1", "host.docker.internal"}:
        return True
    return host.startswith(("172.", "10.", "192.168."))


def _resolve_add_fallback_mode(
    mode: str | None = None,
    *,
    env: Mapping[str, str] | None = None,
    explicit_compile_fn: bool = False,
) -> str:
    """Resolve `/v1/memory/add` no-inline fallback policy (`deterministic` by default for env/prod)."""
    if mode is not None:
        norm = str(mode).strip().lower()
        if norm not in VALID_ADD_FALLBACK_MODES:
            raise ValueError(
                f"add_fallback_mode must be one of {VALID_ADD_FALLBACK_MODES}, got {mode!r}"
            )
        return norm
    src = os.environ if env is None else env
    raw_mode = (src.get("MR_MEM_TRUESPAN_ADD_FALLBACK_MODE") or "").strip().lower()
    if raw_mode:
        if raw_mode not in VALID_ADD_FALLBACK_MODES:
            raise ValueError(
                "MR_MEM_TRUESPAN_ADD_FALLBACK_MODE must be one of "
                f"{VALID_ADD_FALLBACK_MODES}, got {raw_mode!r}"
            )
        return raw_mode
    raw_allow = src.get("MR_MEM_TRUESPAN_ALLOW_ONLINE_FALLBACK")
    if raw_allow is not None and str(raw_allow).strip():
        allow = parse_env_bool(
            raw_allow,
            default=False,
            name="MR_MEM_TRUESPAN_ALLOW_ONLINE_FALLBACK",
        )
        return "online_llm" if allow else "deterministic"
    if explicit_compile_fn:
        return "online_llm"
    return "deterministic"

_FORGET_DIRECTIVE_GUARD_RE = FORGET_DIRECTIVE_GUARD_RE

_STANDING_FORMAT_DIRECTIVE_RE = re.compile(
    r"(?:\b(?:output|reply|respond|response|answer|writing|communication|formatting)\s+"
    r"(?:format|style|tone|rule|guideline|preference|in\s+bullet|concisely|briefly)"
    r"|\b(?:always|never|prefer\s+to)\s+(?:reply|respond|answer|format|write|start|end|use\s+(?:bullet|markdown|tables?|json|plain))"
    r"|\b(?:bullet\s*points?|numbered\s+list|markdown|json\s+only|concise\s+(?:answers?|replies|responses?)|"
    r"no\s+emojis?|avoid\s+(?:jargon|emojis?|filler|fluff)|step-by-step\s+(?:format|explanation)|"
    r"plain\s+language|formal\s+tone|casual\s+tone|tl;dr|tldr)\b"
    r"|(?:(?:回复|回答|输出|表达|写作|沟通|交互)(?:时|一律|必须|请|要|格式|风格|语气|口吻|规范)"
    r"|(?:回复|回答|输出)[^\n，。；]{0,8}(?:不要|禁止|不用|切勿|一律|必须|永远)"
    r"|(?:不要|禁止|不用|切勿|别)(?:用|使用)(?:表格|列表|markdown|代码块|表情)"
    r"|(?:分点|要点列表|表格形式|纯中文|纯英文|双语对照|先给结论|先说结论|直接给结论|不客套|禁(?:止|用)表情|格式要求|输出规范)))",
    re.IGNORECASE,
)

_MACRO_OVERVIEW_QUERY_RE = re.compile(
    r"(?:\b(?:(?:summarize|summary\s+of|summaries\s+of|overview\s+of|recap\s+of|synthesize|synthesise)\s+"
    r"(?:the\s+|our\s+|my\s+|all\s+|key\s+|main\s+|major\s+)?(?:entire|whole|full|complete|overall|all|everything|"
    r"conversation|conversations|discussion|discussions|history|chat|chats|sessions|"
    r"events|topics|projects|milestones|story|journey|points|themes|developments|progress|interactions|exchanges)|"
    r"(?:summarize|summary|overview|recap|synthesize|synthesise)\b.{0,65}\b(?:so\s+far|over\s+time|"
    r"across\s+(?:our|all|the)\s+(?:sessions|conversations|chats|discussions)|"
    r"from\s+(?:our|all|previous|past)\s+(?:sessions|conversations|chats|discussions)|"
    r"we(?:'ve|\s+have)?\s+(?:discussed|talked\s+about|covered)|"
    r"all\s+(?:the\s+)?(?:sessions|conversations|chats|events|topics|projects|discussions))|"
    r"(?:overall|full|complete|entire|comprehensive|global)\s+(?:summary|overview|recap|timeline)|"
    r"(?:how\s+(?:has|have|did)\s+.{0,45}\s+(?:evolved|changed|progressed|developed|shifted)\s+(?:over\s+time|across|since|from))|"
    r"(?:evolution|progression|trajectory|timeline|chronology|history)\s+of\b|"
    r"(?:trace|track|walk\s+(?:me\s+)?through|review)\s+(?:the\s+|our\s+|my\s+)?(?:evolution|progression|timeline|history|changes?|journey|arc|themes?|topics?)|"
    r"(?:all|every|major|main|key|recurring)\s+(?:themes?|topics?|subjects?|interests?|projects?|areas?|patterns?)\s+(?:we(?:'ve|\s+have)?\s+|discussed|covered|talked\s+about|across|from|in\s+(?:our|the)\s+(?:chats?|conversations?|sessions?))|"
    r"(?:what|which)\s+(?:topics?|themes?|projects?|events?)\s+(?:have\s+we|did\s+we)\s+(?:discussed|talked\s+about|covered|worked\s+on)|"
    r"chronolog\w*|"
    r"in\s+(?:what|which|the|correct|proper|chronological|temporal)\s+order|"
    r"order\s+in\s+which|order\s+of\s+(?:the\s+)?(?:events|occurrences|items|steps|actions|these|those|happenings)|"
    r"order\s+(?:the\s+|all\s+|these\s+|those\s+|following\s+)(?:events|items|milestones|activities|occurrences|steps|actions|following)|"
    r"(?:what|which|correct|exact|proper)\s+order|"
    r"(?:arrange|sort|rank|put|place|list)\s+.{0,55}\s+(?:in\s+(?:chronological\s+|temporal\s+|correct\s+)?order|chronologically|by\s+(?:time|date)|from\s+(?:earliest|first|oldest)\s+to\s+(?:latest|last|newest))|"
    r"sequence\s+of|earliest\s+to\s+latest|first\s+to\s+last|oldest\s+to\s+newest|"
    r"which\s+(?:event\s+|one\s+)?(?:came|happened|occurred)\s+(?:first|earlier|last|before|after)|"
    r"in\s+order\s+from|"
    r"list\s+all\s+(?:the\s+)?(?:events|topics|projects|milestones))\b"
    r"|(?:(?:全部|整体|全程|所有|完整|全局|跨会话|多轮|一路|从头到尾|从早到晚).{0,10}(?:总结|梳理|复盘|回顾|概览|脉络|归纳|发生|聊过|主题|演变|演进|历程|盘点|排序)"
    r"|(?:总结|梳理|复盘|回顾|概览|列出|盘点|汇总|归纳).{0,10}(?:全部|所有|整体|全程|完整|主要|核心|今天所有|至今|目前为止|这些天|这段时间)"
    r"|(?:演变|演进|变化)(?:过程|脉络|历程|轨迹|盘点|梳理)"
    r"|(?:按时间|依时间|时间先后|按时间顺序|时间顺序|先后顺序|前后顺序|排列顺序|完整时间线|全部时间线|全局时间线|全程时间线|整体时间线)"
    r"|(?:先发生|后发生|谁先谁后|哪个先发生|全局概览|全程复盘|整体梳理|脉络梳理)))",
    re.IGNORECASE,
)

_TEMPORAL_EVOLUTION_QUERY_RE = re.compile(
    r"(?:\b(?:chronolog\w*|in\s+(?:what|which|the|correct|proper|chronological|temporal)\s+order|"
    r"order\s+(?:in\s+which|of\s+(?:the\s+)?(?:events|occurrences|items|steps|actions|these|those|happenings)|(?:the|all|these|those|following)\s+(?:events|items|milestones|activities|occurrences|steps|actions))|"
    r"earliest\s+to\s+latest|first\s+to\s+last|oldest\s+to\s+newest|"
    r"which\s+(?:event\s+|one\s+)?(?:came|happened|occurred)\s+(?:first|earlier|last|before|after)|"
    r"(?:evolved|evolution|progression|trajectory|timeline|history\s+of|used\s+to|originally|previously|before\s+(?:switching|changing|moving|updating)))\b"
    r"|(?:按时间|依时间|时间顺序|先后顺序|前后顺序|排列顺序|时间线|先发生|后发生|谁先谁后|哪个先发生|演变|演进|变化历程|变化脉络|最初|之前.*后来|盘点.*变化))",
    re.IGNORECASE,
)


def _format_bitemporal_text(text: str, timestamp: str, occurred_at_hint: str | None) -> str:
    """Explicitly surface dual-timeline `[timestamp | occurred: occurred_at_hint]` per LCE_FROZEN.md §4."""
    if not occurred_at_hint:
        return text
    tag = f"[{timestamp} | occurred: {occurred_at_hint}]" if timestamp else f"[occurred: {occurred_at_hint}]"
    if text.startswith(tag):
        return text
    return f"{tag} {text}"

_TOMBSTONE_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "with", "from", "that", "this", "have", "has", "had",
        "what", "when", "where", "which", "who", "how", "about", "user", "assistant",
        "asked", "explicitly", "request", "requested", "forget", "forgot", "please",
        "delete", "deleted", "erase", "erased", "remove", "removed", "retract", "retracted",
        "memory", "remember", "prior", "earlier", "previous", "topic", "details",
        "information", "mention", "mentioned", "told", "said", "personal", "preference",
        "prefer", "recommend", "recommendation", "suggest", "suggestion", "option",
        "would", "could", "should", "they", "their", "them", "your", "you", "are",
        "was", "were", "can", "will", "just", "also", "like", "know", "want",
        "some", "more", "very", "into", "make", "take", "give", "keep", "help",
        "good", "best", "great", "time", "days", "week", "work", "life", "feel",
        "feeling", "think", "need", "going", "there", "here", "been", "being",
        "other", "than", "then", "only", "even", "still", "well", "back", "much",
        "many", "something", "anything", "really", "maybe", "might", "plan",
        "用户", "助手", "要求", "请求", "遗忘", "忘记", "之前", "有关", "关于", "记录",
    }
)


def _tombstone_content_keys(text: str) -> set[str]:
    """Canonical deduplicated content tokens for tombstone matching (each word counted once)."""
    keys: set[str] = set()
    for t in tokenize_mixed(text):
        if t.startswith("~") or len(t) < 2:
            continue
        low = t.lower()
        if low in _TOMBSTONE_STOPWORDS:
            continue
        if len(low) >= 4 and low.isascii() and low.isalpha():
            st = en_light_stem(low)
            keys.add(st or low)
        else:
            keys.add(low)
    return keys


def _utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_iso_epoch(ts: str | None) -> float | None:
    if not ts or not str(ts).strip():
        return None
    raw = str(ts).strip()
    if len(raw) == 10 and raw[4] == "-" and raw[7] == "-":
        raw = raw + "T23:59:59+00:00"
    dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.timestamp()


def _normalize_timestamp_str(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        sec = float(val) / 1000.0 if abs(float(val)) > 1e11 else float(val)
        return datetime.fromtimestamp(sec, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    return str(val).strip()


def _make_bge_onnx_encoder(
    model_dir: str | Path,
    *,
    max_length: int = 512,
    stride: int = 256,
) -> Callable[[list[str]], np.ndarray]:
    """Offline CPU ONNX encoder for BGE / XLM-R models (sliding window + CLS/2D + L2 norm)."""
    import onnxruntime as ort
    from tokenizers import Tokenizer

    root = Path(model_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"BGE ONNX model directory not found: {root}")
    onnx_candidates = (
        root / "model_optimized.onnx",
        root / "model.onnx",
        root / "onnx" / "sentence_transformers_int8.onnx",
        root / "onnx" / "model_int8.onnx",
        root / "onnx" / "model_quantized.onnx",
        root / "onnx" / "model.onnx",
    )
    onnx_path = next((p for p in onnx_candidates if p.is_file()), None)
    if onnx_path is None:
        raise FileNotFoundError(f"ONNX model file not found in {root}")
    tok_path = root / "tokenizer.json"
    if not tok_path.is_file():
        raise FileNotFoundError(f"tokenizer.json not found in {root}")

    tokenizer = Tokenizer.from_file(str(tok_path))
    if hasattr(tokenizer, "no_truncation"):
        tokenizer.no_truncation()
    if hasattr(tokenizer, "no_padding"):
        tokenizer.no_padding()
    cls_id = tokenizer.token_to_id("[CLS]")
    if cls_id is None:
        cls_id = tokenizer.token_to_id("<s>")
    sep_id = tokenizer.token_to_id("[SEP]")
    if sep_id is None:
        sep_id = tokenizer.token_to_id("</s>")
    pad_id = tokenizer.token_to_id("[PAD]")
    if pad_id is None:
        pad_id = tokenizer.token_to_id("<pad>")
    if cls_id is None:
        cls_id = 101
    if sep_id is None:
        sep_id = 102
    if pad_id is None:
        pad_id = 0

    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(
        str(onnx_path),
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )
    input_names = {inp.name for inp in session.get_inputs()}
    output_names = [o.name for o in session.get_outputs()]
    out_idx = 0
    for cand_o in ("sentence_embedding", "dense_vecs", "last_hidden_state"):
        if cand_o in output_names:
            out_idx = output_names.index(cand_o)
            break
    infer_lock = threading.Lock()
    max_body = max(1, int(max_length) - 2)
    step = max(1, max_body - int(stride))

    def _run_batch(chunks: list[list[int]]) -> np.ndarray:
        max_len = max(len(c) for c in chunks)
        n = len(chunks)
        input_ids = np.full((n, max_len), pad_id, dtype=np.int64)
        attn_mask = np.zeros((n, max_len), dtype=np.int64)
        for i, seq in enumerate(chunks):
            L = len(seq)
            input_ids[i, :L] = seq
            attn_mask[i, :L] = 1
        feeds: dict[str, np.ndarray] = {
            "input_ids": input_ids,
            "attention_mask": attn_mask,
        }
        if "token_type_ids" in input_names:
            feeds["token_type_ids"] = np.zeros((n, max_len), dtype=np.int64)
        with infer_lock:
            out = session.run(None, feeds)[out_idx]
        if out.ndim == 2:
            return out.astype(np.float32, copy=False)
        return out[:, 0, :].astype(np.float32, copy=False)

    def _encode(texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 512), dtype=np.float32)
        with infer_lock:
            encs = tokenizer.encode_batch(list(texts), add_special_tokens=False)

        chunk_seqs: list[list[int]] = []
        chunk_weights: list[float] = []
        text_spans: list[tuple[int, int]] = []

        for enc in encs:
            raw_ids = list(enc.ids)
            start_idx = len(chunk_seqs)
            if len(raw_ids) <= max_body:
                seq = [cls_id, *raw_ids, sep_id]
                chunk_seqs.append(seq)
                chunk_weights.append(float(len(seq)))
            else:
                pos = 0
                while pos < len(raw_ids):
                    sub = raw_ids[pos : pos + max_body]
                    seq = [cls_id, *sub, sep_id]
                    chunk_seqs.append(seq)
                    chunk_weights.append(float(len(seq)))
                    if pos + max_body >= len(raw_ids):
                        break
                    pos += step
            text_spans.append((start_idx, len(chunk_seqs)))

        # Length-sorted micro-batching eliminates quadratic padding waste when short spans
        # share a call with long spans (up to ~40x faster on CPU ONNX, bit-exact inverse map).
        batch_size = 32
        n_chunks = len(chunk_seqs)
        order = sorted(range(n_chunks), key=lambda idx: len(chunk_seqs[idx]))
        chunk_vecs: np.ndarray | None = None
        for i in range(0, n_chunks, batch_size):
            batch_indices = order[i : i + batch_size]
            batch_out = _run_batch([chunk_seqs[idx] for idx in batch_indices])
            if chunk_vecs is None:
                chunk_vecs = np.empty((n_chunks, int(batch_out.shape[1])), dtype=np.float32)
            for local_i, orig_idx in enumerate(batch_indices):
                chunk_vecs[orig_idx] = batch_out[local_i]
        assert chunk_vecs is not None

        dim = int(chunk_vecs.shape[1])
        result = np.zeros((len(texts), dim), dtype=np.float32)
        for ti, (lo, hi) in enumerate(text_spans):
            if hi - lo == 1:
                vec = chunk_vecs[lo]
            else:
                w = np.asarray(chunk_weights[lo:hi], dtype=np.float32)[:, None]
                vec = np.sum(chunk_vecs[lo:hi] * w, axis=0) / max(float(np.sum(w)), 1e-8)
            norm = max(float(np.linalg.norm(vec)), 1e-8)
            result[ti] = (vec / norm).astype(np.float32)
        return result

    return _encode


def _make_fastembed_encoder(model_name: str = "BAAI/bge-small-zh-v1.5") -> Callable[[list[str]], np.ndarray]:
    from fastembed import TextEmbedding

    model = TextEmbedding(model_name=model_name)

    def _encode(texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 512), dtype=np.float32)
        vecs = np.asarray(list(model.embed(texts)), dtype=np.float32)
        norms = np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-8)
        return (vecs / norms).astype(np.float32)

    return _encode


def _make_cloud_embedding_encoder(
    *,
    provider: str = "dashscope",
    model: str = "qwen3.7-text-embedding-flash",
    dimension: int = 1024,
    base_url: str = "",
    api_key: str = "",
    api_key_env: str = "",
    cache_path: str | Path | None = None,
    batch_size: int = 10,
    workers: int = 8,
    timeout: float = 60.0,
    scrub_egress: bool = True,
    redact_pii: bool = False,
) -> tuple[Callable[[list[str]], np.ndarray], int]:
    """Optional cloud embedding adapter (DashScope/OpenAI-compatible or Gemini) with SQLite disk cache."""
    import urllib.error
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor

    from mr_mem_aml.embedding import OpenAICompatibleEmbedding, _VectorCache
    from mr_mem_aml.redaction import infer_trust_zone, scrub_egress_text

    prov = (provider or "dashscope").strip().lower()
    dim = max(1, int(dimension))

    if prov in ("dashscope", "openai", "openai_compatible"):
        eff_base = (
            base_url.strip()
            or (
                "https://dashscope.aliyuncs.com/compatible-mode/v1"
                if prov == "dashscope"
                else "https://api.openai.com/v1"
            )
        )
        headers: dict[str, str] = {}
        eff_key_env: str | None = api_key_env.strip() or None
        if api_key.strip():
            headers["Authorization"] = f"Bearer {api_key.strip()}"
            eff_key_env = None
        elif eff_key_env is None:
            eff_key_env = "DASHSCOPE_API_KEY" if prov == "dashscope" else "OPENAI_API_KEY"
        client = OpenAICompatibleEmbedding(
            base_url=eff_base,
            model=model,
            dimension=dim,
            api_key_env=eff_key_env,
            send_dimensions=True,
            headers=headers or None,
            timeout=timeout,
            attempts=6,
            cache_path=cache_path,
            batch=max(1, min(int(batch_size), 10 if prov == "dashscope" else 64)),
            workers=max(1, int(workers)),
            redact_credentials=bool(scrub_egress),
            redact_pii=bool(redact_pii),
        )

        def _encode_openai(texts: list[str]) -> np.ndarray:
            if not texts:
                return np.zeros((0, dim), dtype=np.float32)
            # Protect against empty/whitespace-only texts rejected by hosted endpoints
            safe_texts = [t if (t and t.strip()) else "." for t in texts]
            rows = client.embed_many(safe_texts)
            arr = np.asarray(rows, dtype=np.float32)
            if arr.ndim != 2 or int(arr.shape[1]) != dim:
                raise ValueError(
                    f"Cloud embedding dim mismatch for {model}: expected {dim}, got {arr.shape}"
                )
            norms = np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-8)
            return (arr / norms).astype(np.float32)

        return _encode_openai, dim

    if prov == "gemini":
        eff_base = (
            base_url.strip().rstrip("/") or "https://generativelanguage.googleapis.com/v1beta"
        )
        keys: list[str] = []
        if api_key.strip():
            keys.extend(k.strip() for k in re.split(r"[\s,;]+", api_key.strip()) if k.strip())
        elif api_key_env.strip() and os.environ.get(api_key_env.strip()):
            keys.extend(
                k.strip()
                for k in re.split(r"[\s,;]+", os.environ[api_key_env.strip()].strip())
                if k.strip()
            )
        elif os.environ.get("GEMINI_API_KEY"):
            keys.extend(
                k.strip()
                for k in re.split(r"[\s,;]+", os.environ["GEMINI_API_KEY"].strip())
                if k.strip()
            )
        if not keys:
            raise RuntimeError(
                "Gemini embedding API key not configured (set GEMINI_API_KEY or pass api_key)"
            )

        trust_zone = infer_trust_zone(eff_base, None)
        cache = _VectorCache(cache_path, model, dim) if cache_path else None
        key_lock = threading.Lock()
        dead_keys: set[str] = set()
        key_pos = [0]

        def _next_gkey() -> str:
            with key_lock:
                for _ in range(len(keys)):
                    k = keys[key_pos[0] % len(keys)]
                    key_pos[0] += 1
                    if k not in dead_keys:
                        return k
                raise RuntimeError("All Gemini embedding API keys are depleted")

        def _mark_gdead(k: str) -> None:
            with key_lock:
                dead_keys.add(k)

        def _req_batch(chunk: list[str]) -> list[tuple[float, ...]]:
            url = f"{eff_base}/models/{model}:batchEmbedContents"
            body = {
                "requests": [
                    {
                        "model": f"models/{model}",
                        "content": {"parts": [{"text": t}]},
                        "outputDimensionality": dim,
                    }
                    for t in chunk
                ]
            }
            payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
            last_err = ""
            for attempt in range(8):
                k = _next_gkey()
                req = urllib.request.Request(
                    url,
                    data=payload,
                    headers={"Content-Type": "application/json", "x-goog-api-key": k},
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(req, timeout=timeout) as resp:
                        data = json.loads(resp.read().decode("utf-8"))
                    embs = data.get("embeddings") or []
                    if len(embs) != len(chunk):
                        raise RuntimeError(f"Gemini batchEmbed returned {len(embs)} for {len(chunk)}")
                    vecs = [tuple(float(v) for v in e["values"]) for e in embs]
                    if any(len(v) != dim for v in vecs):
                        raise ValueError(f"Gemini embedding dim mismatch (expected {dim})")
                    return vecs
                except urllib.error.HTTPError as exc:
                    detail = sanitize_log_text(exc.read().decode("utf-8", "replace"), limit=300)
                    last_err = f"HTTP {exc.code}: {detail}"
                    dlow = detail.lower()
                    if exc.code in (401, 402, 403) or (
                        exc.code == 429 and ("limit: 0" in dlow or "billing" in dlow and "retry" not in dlow)
                    ):
                        _mark_gdead(k)
                        continue
                    if exc.code not in (429, 500, 502, 503, 504):
                        raise RuntimeError(last_err) from exc
                except Exception as exc:  # noqa: BLE001
                    last_err = f"{type(exc).__name__}: {sanitize_log_text(str(exc), limit=200)}"
                import time as _time

                _time.sleep(min(45.0, 3.0 * (1.7**attempt)))
            raise RuntimeError(f"Gemini embedding batch failed: {last_err}")

        g_bs = max(1, min(int(batch_size), 64))
        g_workers = max(1, int(workers))

        def _encode_gemini(texts: list[str]) -> np.ndarray:
            if not texts:
                return np.zeros((0, dim), dtype=np.float32)
            scrubbed = [
                scrub_egress_text(
                    t if (t and t.strip()) else ".",
                    trust_zone=trust_zone,
                    redact_credentials=bool(scrub_egress),
                    redact_pii=bool(redact_pii),
                )
                for t in texts
            ]
            out_map: dict[str, tuple[float, ...]] = {}
            missing: list[str] = []
            for t in dict.fromkeys(scrubbed):
                hit = cache.get(t) if cache is not None else None
                if hit is not None:
                    out_map[t] = hit
                else:
                    missing.append(t)
            if missing:
                chunks = [missing[i : i + g_bs] for i in range(0, len(missing), g_bs)]
                with ThreadPoolExecutor(max_workers=min(g_workers, len(chunks))) as pool:
                    for ch, vecs in zip(chunks, pool.map(_req_batch, chunks), strict=True):
                        batch_items: list[tuple[str, tuple[float, ...]]] = []
                        for t_item, vec in zip(ch, vecs, strict=True):
                            out_map[t_item] = vec
                            batch_items.append((t_item, vec))
                        if cache is not None:
                            cache.put_many(batch_items)
            arr = np.asarray([out_map[t] for t in scrubbed], dtype=np.float32)
            norms = np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-8)
            return (arr / norms).astype(np.float32)

        return _encode_gemini, dim

    raise ValueError(f"Unsupported cloud embedding provider: {provider!r}")


def _resolve_encoder(
    env: Mapping[str, str] | None = None,
) -> tuple[Callable[[list[str]], np.ndarray], str, int]:
    src = os.environ if env is None else env
    kind = (src.get("MR_MEM_TRUESPAN_ENCODER") or "ngram").strip().lower()
    if kind in ("bge-small-zh-v1.5", "baai/bge-small-zh-v1.5", "bge_onnx", "onnx"):
        model_dir = (src.get("MR_MEM_TRUESPAN_MODEL_PATH") or "/models/bge-small-zh-v1.5").strip()
        return _make_bge_onnx_encoder(model_dir), "BAAI/bge-small-zh-v1.5", 512
    if kind == "fastembed":
        model_name = (src.get("MR_MEM_TRUESPAN_EMBED_MODEL") or "BAAI/bge-small-zh-v1.5").strip()
        return _make_fastembed_encoder(model_name), model_name, 512
    if kind in ("dashscope", "openai", "openai_compatible", "gemini"):
        default_model = (
            "gemini-embedding-001" if kind == "gemini" else "qwen3.7-text-embedding-flash"
        )
        model_name = (src.get("MR_MEM_TRUESPAN_EMBED_MODEL") or default_model).strip()
        dim = int((src.get("MR_MEM_TRUESPAN_EMBED_DIM") or "1024").strip())
        cache_p = (src.get("MR_MEM_TRUESPAN_EMBED_CACHE") or "").strip() or None
        base_url = (src.get("MR_MEM_TRUESPAN_EMBED_URL") or "").strip()
        api_key = (src.get("MR_MEM_TRUESPAN_EMBED_API_KEY") or "").strip()
        api_key_env = (src.get("MR_MEM_TRUESPAN_EMBED_API_KEY_ENV") or "").strip()
        fn, eff_dim = _make_cloud_embedding_encoder(
            provider=kind,
            model=model_name,
            dimension=dim,
            base_url=base_url,
            api_key=api_key,
            api_key_env=api_key_env,
            cache_path=cache_p,
        )
        return fn, model_name, eff_dim
    return (lambda texts: local_ngram_encode(texts, dim=512)), "local-ngram-512", 512


def _default_encoder(env: Mapping[str, str] | None = None) -> Callable[[list[str]], np.ndarray]:
    fn, _, _ = _resolve_encoder(env)
    return fn


def _split_prompt_for_egress(
    prompt: str,
    *,
    scrub_egress: bool = True,
    redact_pii: bool = True,
    base_url: str | None = None,
    trust_zone: str | None = None,
) -> tuple[str, str]:
    """Preserve byte-identical static prefix above `STATIC_SYSTEM_PREFIX_END`; scrub only dynamic footer."""
    return split_and_scrub_compiler_prompt(
        prompt,
        base_url=base_url,
        scrub_egress=scrub_egress,
        trust_zone=trust_zone,
        redact_credentials=True,
        redact_pii=redact_pii,
    )


_parse_gemini_model_and_thinking = parse_gemini_model_and_thinking


def _make_online_compiler(
    env: Mapping[str, str] | None = None,
) -> tuple[Callable[[str], str] | None, str | None]:
    """Build an online micro-window LLM compiler callable via the unified compiler_backends factory."""
    return build_compiler_backend(env)


def _build_single_sleep_llm(
    src: Mapping[str, str],
    *,
    prefix: str,
) -> tuple[Callable[[str], str] | None, str | None]:
    """Build a single sleep Phase 2 LLM callable from env vars sharing ``prefix``."""
    model_spec = (src.get(f"{prefix}MODEL") or "").strip()
    if not model_spec:
        return None, None

    raw_provider = (src.get(f"{prefix}PROVIDER") or "").strip().lower()
    base_url_raw = (src.get(f"{prefix}URL") or "").strip().rstrip("/")
    if raw_provider in {"agy_sub", "agy", "agy_cli"}:
        from .compiler_backends import build_compiler_backend

        mapped_env = dict(src)
        mapped_env["MR_MEM_TRUESPAN_COMPILER_PROVIDER"] = raw_provider
        mapped_env["MR_MEM_TRUESPAN_COMPILER_MODEL"] = model_spec
        raw_to = (
            (src.get(f"{prefix}TIMEOUT") or "").strip()
            or (src.get("MR_MEM_TRUESPAN_SLEEP_LLM_TIMEOUT") or "").strip()
        )
        if raw_to:
            mapped_env["MR_MEM_TRUESPAN_COMPILER_TIMEOUT"] = raw_to
        return build_compiler_backend(mapped_env)

    if not raw_provider:
        if base_url_raw:
            provider = "openai"
        elif model_spec.lower().startswith("gemini"):
            provider = "gemini"
        else:
            provider = "openai"
    elif raw_provider in {
        "openai",
        "openai_compatible",
        "deepseek",
        "dashscope",
        "openrouter",
        "siliconflow",
        "local",
    }:
        provider = "openai"
    elif raw_provider == "gemini":
        provider = "gemini"
    else:
        raise ValueError(f"Unsupported {prefix}PROVIDER: {raw_provider!r}")

    key_env_name = (src.get(f"{prefix}API_KEY_ENV") or "").strip()
    api_key = (
        (src.get(f"{prefix}API_KEY") or "").strip()
        or (src.get(key_env_name, "").strip() if key_env_name else "")
    )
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
    trust_zone = (
        (src.get(f"{prefix}TRUST_ZONE") or "").strip().lower()
        or (src.get("MR_MEM_TRUESPAN_SLEEP_LLM_TRUST_ZONE") or "").strip().lower()
        or (src.get("MR_MEM_COMPILER_TRUST_ZONE") or "").strip().lower()
        or None
    )
    timeout = float(
        (
            src.get(f"{prefix}TIMEOUT")
            or src.get("MR_MEM_TRUESPAN_SLEEP_LLM_TIMEOUT")
            or "120"
        ).strip()
    )
    temperature = float(
        (
            src.get(f"{prefix}TEMPERATURE")
            or src.get("MR_MEM_TRUESPAN_SLEEP_LLM_TEMPERATURE")
            or "0.0"
        ).strip()
    )
    max_tokens = int(
        (
            src.get(f"{prefix}MAX_TOKENS")
            or src.get("MR_MEM_TRUESPAN_SLEEP_LLM_MAX_TOKENS")
            or "8192"
        ).strip()
    )
    proxy_url = (
        (src.get("MR_MEM_TRUESPAN_PROXY_URL") or "").strip()
        or (src.get("HTTPS_PROXY") or "").strip()
        or (src.get("https_proxy") or "").strip()
        or None
    )

    if provider == "gemini":
        if not api_key:
            raise ValueError(
                f"{prefix}MODEL is set for gemini, but sleep LLM API key is missing "
                f"(set {prefix}API_KEY or {prefix}API_KEY_ENV)"
            )
        base_url = base_url_raw or "https://generativelanguage.googleapis.com/v1beta"
        api_model, thinking_level = _parse_gemini_model_and_thinking(model_spec)
        explicit_thinking = (
            (src.get(f"{prefix}THINKING_LEVEL") or "").strip().upper()
            or (src.get("MR_MEM_TRUESPAN_SLEEP_THINKING_LEVEL") or "").strip().upper()
        )
        if explicit_thinking:
            thinking_level = explicit_thinking

        def _sleep_gemini(prompt: str) -> str:
            import httpx

            static_prefix, dynamic_footer = _split_prompt_for_egress(
                prompt,
                scrub_egress=scrub_flag,
                redact_pii=redact_pii,
                base_url=base_url,
                trust_zone=trust_zone,
            )
            gen_cfg: dict[str, Any] = {
                "temperature": temperature,
                "maxOutputTokens": max_tokens,
            }
            if thinking_level:
                gen_cfg["thinkingConfig"] = {"thinkingLevel": thinking_level}
            body: dict[str, Any] = {
                "contents": [{"role": "user", "parts": [{"text": dynamic_footer}]}],
                "generationConfig": gen_cfg,
            }
            if static_prefix:
                body["systemInstruction"] = {"parts": [{"text": static_prefix}]}
            url = f"{base_url}/models/{api_model}:generateContent"
            headers = {
                "Content-Type": "application/json",
                "x-goog-api-key": api_key,
            }
            client_kwargs: dict[str, Any] = {"timeout": timeout}
            if proxy_url and not _is_local_http_url(base_url):
                client_kwargs["proxy"] = proxy_url
            with httpx.Client(**client_kwargs) as client:
                resp = client.post(url, headers=headers, json=body)
                if resp.status_code >= 400:
                    raise RuntimeError(
                        f"Sleep Gemini LLM HTTP {resp.status_code}: "
                        f"{sanitize_log_text(resp.text, limit=300)}"
                    )
                data = resp.json()
            parts = (
                (data.get("candidates") or [{}])[0]
                .get("content", {})
                .get("parts", [])
            )
            out_chunks = [
                str(p["text"])
                for p in parts
                if isinstance(p, dict) and "text" in p and not p.get("thought")
            ]
            if not out_chunks:
                raise RuntimeError("Sleep Gemini LLM returned empty text")
            return "".join(out_chunks)

        return _sleep_gemini, model_spec

    if not base_url_raw:
        raise ValueError(
            f"{prefix}URL is required for OpenAI-compatible sleep LLM provider"
        )
    if not api_key and (key_env_name or not _is_local_http_url(base_url_raw)):
        raise ValueError(
            f"{prefix}MODEL is set, but sleep LLM API key is missing "
            f"(set {prefix}API_KEY or {prefix}API_KEY_ENV)"
        )

    def _sleep_openai(prompt: str) -> str:
        import httpx

        static_prefix, dynamic_footer = _split_prompt_for_egress(
            prompt,
            scrub_egress=scrub_flag,
            redact_pii=redact_pii,
            base_url=base_url_raw,
            trust_zone=trust_zone,
        )
        msgs: list[dict[str, str]] = []
        if static_prefix:
            msgs.append({"role": "system", "content": static_prefix})
        msgs.append({"role": "user", "content": dynamic_footer})
        url = (
            base_url_raw
            if base_url_raw.endswith("/chat/completions")
            else f"{base_url_raw}/chat/completions"
        )
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        client_kwargs: dict[str, Any] = {"timeout": timeout}
        if proxy_url and not _is_local_http_url(base_url_raw):
            client_kwargs["proxy"] = proxy_url
        with httpx.Client(**client_kwargs) as client:
            resp = client.post(
                url,
                headers=headers,
                json={
                    "model": model_spec,
                    "messages": msgs,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                },
            )
            if resp.status_code >= 400:
                raise RuntimeError(
                    f"Sleep OpenAI LLM HTTP {resp.status_code}: "
                    f"{sanitize_log_text(resp.text, limit=300)}"
                )
            data = resp.json()
        content = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        if not str(content).strip():
            raise RuntimeError("Sleep OpenAI LLM returned empty content")
        return str(content)

    return _sleep_openai, model_spec


def _make_sleep_llm(
    env: Mapping[str, str] | None = None,
) -> tuple[Callable[[str], str] | None, str | None]:
    """Build an independent LLM callable for sleep Phase 2 inspiration discovery.

    Decoupled from ``MR_MEM_TRUESPAN_COMPILER_*`` and never implicitly bound to paid Gemini keys.
    Supports low-cost OpenAI-compatible or subscription endpoints via
    ``MR_MEM_TRUESPAN_SLEEP_LLM_*`` and an optional automatic fallback via
    ``MR_MEM_TRUESPAN_SLEEP_LLM_FALLBACK_*``.
    """
    src = os.environ if env is None else env
    primary_fn, primary_model = _build_single_sleep_llm(
        src, prefix="MR_MEM_TRUESPAN_SLEEP_LLM_"
    )
    fallback_fn, fallback_model = _build_single_sleep_llm(
        src, prefix="MR_MEM_TRUESPAN_SLEEP_LLM_FALLBACK_"
    )
    if primary_fn is None and fallback_fn is None:
        return None, None
    if primary_fn is None:
        return fallback_fn, fallback_model
    if fallback_fn is None:
        return primary_fn, primary_model

    def _sleep_with_fallback(prompt: str) -> str:
        try:
            return primary_fn(prompt)
        except Exception as exc:
            log.warning(
                "Sleep LLM primary (%s) failed (%s); falling back to %s",
                primary_model,
                sanitize_log_text(str(exc), limit=200),
                fallback_model,
            )
            return fallback_fn(prompt)

    return _sleep_with_fallback, f"{primary_model} (fallback: {fallback_model})"


def _build_deterministic_summary(spans: Sequence[Span], *, technical: bool) -> str:
    """Create a contract-valid, number-scrubbed atomic SB summary when running zero-key."""
    user_texts = [sp.full_text.strip() for sp in spans if sp.role == "user" and sp.full_text.strip()]
    base_texts = user_texts or [sp.full_text.strip() for sp in spans if sp.full_text.strip()]
    joined = "；".join(t.replace("\n", " ") for t in base_texts[:4])
    cleaned = scrub_forbidden_numbers_lossless(joined, technical=technical)
    cleaned = " ".join(cleaned.split())
    if len(cleaned) > 220:
        cleaned = cleaned[:220].rstrip(" ，,、;；")
    if len(cleaned) < 18:
        prefix = "研发工作推进与实证记录：" if technical else "会话记录与关键要点整理："
        cleaned = prefix + (cleaned or "已归档当前轮次内容摘要")
    if len(cleaned) < 18:
        cleaned = cleaned + "并保留完整原始切片引用"
    if lint_sb_text(cleaned, domain=("rd" if technical else "chat")):
        cleaned = (
            "记录当前工作会话关键决策、排查步骤与对应实证片段引用"
            if technical
            else "记录当前日常会话核心事项、偏好变更与对应原文片段引用"
        )
    return cleaned


def _snapshot_truespan_store(store: TrueSpanStore) -> TrueSpanStore:
    """Create an isolated read-only snapshot of a ``TrueSpanStore`` under ``_state_lock``."""
    snap = TrueSpanStore()
    snap.spans = list(store.spans)
    snap.span_by_id = dict(store.span_by_id)
    snap.sealed_span_ids = set(store.sealed_span_ids)
    snap.noop_span_ids = set(store.noop_span_ids)
    snap.span_assets = {
        sid: [dc_replace(a) for a in assets] for sid, assets in store.span_assets.items()
    }
    blocks_copy: list[StoredSB] = []
    for b in store.blocks:
        bc = StoredSB(
            global_id=b.global_id,
            session_id=b.session_id,
            spans=list(b.spans),
            text=b.text,
            timestamp=b.timestamp,
            standing=bool(b.standing),
            facets=list(b.facets),
            lifecycle=b.lifecycle,
            after=list(b.after),
            updates=list(b.updates),
            forgets=list(b.forgets),
            updated_by=list(b.updated_by),
            continued_by=list(b.continued_by),
            occurred_at_hint=b.occurred_at_hint,
            compile_profile=b.compile_profile,
            contradicts=list(b.contradicts),
            contradicted_by=list(b.contradicted_by),
        )
        blocks_copy.append(bc)
        snap.block_by_id[bc.global_id] = bc
    snap.blocks = blocks_copy
    return snap


_INBOUND_SOURCE_KIND_ALIASES: dict[str, str] = {
    "engineering_note": "user_authored",
    "agent_note": "user_authored",
}


def _normalize_inbound_source_kind(raw_sk: object, *, field_label: str) -> tuple[str, str | None]:
    sk = str(raw_sk).strip()
    if sk in VALID_SOURCE_KINDS:
        return sk, None
    mapped = _INBOUND_SOURCE_KIND_ALIASES.get(sk.lower())
    if mapped is not None:
        return mapped, sk
    raise ValueError(f"{field_label} invalid: {sk!r}; valid: {sorted(VALID_SOURCE_KINDS)}")


class TrueSpanV41Service:
    """Thread-safe production service facade over `SQLiteTrueSpanRepository` + `DynamicSessionRuntime`.

    Uses three orthogonal locks to keep outbound LLM I/O completely outside the state lock:
    - ``_state_lock`` (``RLock``): protects in-memory ``store / readout / telemetry`` snapshots
      and short local SQLite WAL commits; never held during external network or LLM calls.
    - ``_compile_lock`` (``Lock``): serializes online ``add()`` compilation windows for
      ``OPEN_FRONTIER`` order consistency without blocking concurrent ``search()`` or ``sleep()``.
    - ``_sleep_lock`` (``Lock``): serializes background ``sleep()`` consolidation and inspiration
      discovery without blocking concurrent ``search()`` or ``add()`` commits.
    """

    def __init__(
        self,
        *,
        sqlite_path: str | Path,
        compile_profile: str | CompileProfile | None = None,
        scope_compile_profiles: Mapping[str, str] | None = None,
        encode_fn: Callable[[list[str]], np.ndarray] | None = None,
        encoder_id: str | None = None,
        vector_dim: int = 512,
        compile_fn: Callable[[str], str] | None = None,
        compiler_model: str | None = None,
        add_fallback_mode: str | None = None,
        sleep_llm_fn: Callable[[str], str] | None = _UNSET,
        sleep_llm_model: str | None = None,
        span_dedup_enabled: bool | None = None,
        canonical_facets: Sequence[str] = (),
        max_open_frontier_spans: int = 12,
        max_spans_per_sb: int = 16,
        privacy: PrivacyPolicy | Mapping[str, Any] | None = None,
        audit_ledger: AuditLedger | None = None,
        tenant_isolation: str = "shared",
        decision_filter: GeminiDecisionFilter | None = _UNSET_DECISION_FILTER,
    ) -> None:
        self._state_lock = threading.RLock()
        self._compile_lock = threading.Lock()
        self._sleep_lock = threading.Lock()
        self._encode_count_lock = threading.Lock()
        self.sqlite_path = Path(sqlite_path).expanduser().resolve()
        self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        self.tenant_isolation = tenant_isolation
        self.audit: AuditLedger | None = audit_ledger
        self._dirty = False
        if isinstance(privacy, PrivacyPolicy):
            self.privacy = privacy
        elif isinstance(privacy, Mapping):
            self.privacy = PrivacyPolicy.from_env(env={}, privacy=privacy)
        else:
            self.privacy = PrivacyPolicy()
        self.default_compile_profile: str = parse_compile_profile(
            compile_profile, default=CompileProfile.LEGACY
        ).value
        self.scope_compile_profiles: dict[str, str] = {
            str(k): parse_compile_profile(v).value
            for k, v in (scope_compile_profiles or {}).items()
        }
        if encode_fn is None:
            raw_encode_fn, resolved_enc_id, resolved_dim = _resolve_encoder()
        else:
            raw_encode_fn = encode_fn
            resolved_enc_id = encoder_id or "custom-encoder"
            resolved_dim = int(vector_dim)
        self.encoder_id: str = encoder_id or resolved_enc_id
        self.vector_dim: int = int(resolved_dim)
        self._encode_calls: int = 0

        def _counted_encode(texts: list[str]) -> np.ndarray:
            if texts:
                with self._encode_count_lock:
                    self._encode_calls += 1
            return raw_encode_fn(texts)

        self.encode_fn = _counted_encode
        explicit_compile_fn = compile_fn is not None
        if compile_fn is None:
            env_compile_fn, env_compiler_model = _make_online_compiler()
            self.compile_fn = env_compile_fn
            self.compiler_model = compiler_model or env_compiler_model
        else:
            self.compile_fn = compile_fn
            self.compiler_model = compiler_model or "custom-compiler"
        self.add_fallback_mode: str = _resolve_add_fallback_mode(
            add_fallback_mode,
            explicit_compile_fn=explicit_compile_fn,
        )
        if sleep_llm_fn is _UNSET:
            env_sleep_fn, env_sleep_model = _make_sleep_llm()
            if env_sleep_fn is not None:
                self.sleep_llm_fn: Callable[[str], str] | None = env_sleep_fn
                self.sleep_llm_model: str | None = sleep_llm_model or env_sleep_model
            elif explicit_compile_fn:
                self.sleep_llm_fn = self.compile_fn
                self.sleep_llm_model = sleep_llm_model or self.compiler_model
            else:
                self.sleep_llm_fn = None
                self.sleep_llm_model = sleep_llm_model
        else:
            self.sleep_llm_fn = sleep_llm_fn
            self.sleep_llm_model = (
                (sleep_llm_model or "custom-sleep-llm") if sleep_llm_fn is not None else None
            )
        if span_dedup_enabled is None:
            self.span_dedup_enabled: bool = parse_env_bool(
                os.environ.get("MR_MEM_TRUESPAN_SPAN_DEDUP"),
                default=True,
                name="MR_MEM_TRUESPAN_SPAN_DEDUP",
            )
        else:
            self.span_dedup_enabled = bool(span_dedup_enabled)
        if decision_filter is _UNSET_DECISION_FILTER:
            self.decision_filter: GeminiDecisionFilter | None = GeminiDecisionFilter.from_env(
                privacy=self.privacy
            )
        else:
            self.decision_filter = decision_filter
        self.max_open_frontier_spans = int(max_open_frontier_spans)
        self.max_spans_per_sb = int(max_spans_per_sb)

        self.repo = SQLiteTrueSpanRepository(self.sqlite_path, encoder_id=self.encoder_id)
        self.runtime = self.repo.restore_runtime(
            self.encode_fn,
            expected_dim=self.vector_dim if encode_fn is None else None,
        )
        self.startup_encode_calls: int = self._encode_calls
        self.runtime.max_open_frontier_spans = self.max_open_frontier_spans
        self.runtime.max_spans_per_sb = self.max_spans_per_sb
        if canonical_facets:
            self.runtime.register_canonical_facets(canonical_facets)
        if not self.runtime.store.spans and not self.runtime.store.blocks:
            self.runtime.compile_profile = (
                "work" if self.default_compile_profile == "work" else "companion"
            )
            self.runtime.domain = "rd" if self.default_compile_profile == "work" else "chat"
        elif not self.runtime.compile_profile:
            self.runtime.compile_profile = (
                "work" if self.default_compile_profile == "work" else "companion"
            )
        self._proposal_telemetry: dict[str, Any] = {
            "total_adds": 0,
            "idempotent_hits": 0,
            "span_dedup_hits": 0,
            "span_dedup_partial_hits": 0,
            "deduped_spans_total": 0,
            "body_inline_zero_llm": 0,
            "body_inline_repaired_zero_llm": 0,
            "compiler_fallback": 0,
            "override": 0,
            "compiler_llm_calls": 0,
            "fallback_reasons": {},
        }
        self._inspiration_store: SQLiteInspirationStore | None = None
        self._deferred_compile_queue: Any | None = None
        self._in_flight_max_msg_idx: int = 0
        self._closed: bool = False
        self._span_dedup_index: dict[tuple[str, str, str], str] = {}
        self._span_dedup_index_sig: tuple[int, str, str] | None = None

    def _invalidate_span_dedup_index_locked(self) -> None:
        self._span_dedup_index.clear()
        self._span_dedup_index_sig = None

    def _get_span_dedup_index_locked(self) -> dict[tuple[str, str, str], str]:
        spans = self.runtime.store.spans
        sig = (
            len(spans),
            spans[0].span_id if spans else "",
            spans[-1].span_id if spans else "",
        )
        if self._span_dedup_index_sig != sig:
            idx: dict[tuple[str, str, str], str] = {}
            for sp in spans:
                key = span_dedup_key(sp.session_id, sp.role, sp.full_text)
                if key not in idx:
                    idx[key] = sp.span_id
            self._span_dedup_index = idx
            self._span_dedup_index_sig = sig
        return self._span_dedup_index

    def _register_spans_in_dedup_index_locked(self, committed_spans: Sequence[Span]) -> None:
        if self._span_dedup_index_sig is None:
            return
        for sp in committed_spans:
            key = span_dedup_key(sp.session_id, sp.role, sp.full_text)
            if key not in self._span_dedup_index:
                self._span_dedup_index[key] = sp.span_id
        spans = self.runtime.store.spans
        self._span_dedup_index_sig = (
            len(spans),
            spans[0].span_id if spans else "",
            spans[-1].span_id if spans else "",
        )

    def get_inspiration_store(self) -> SQLiteInspirationStore:
        """Lazily initialize derived SQLite inspiration pool & negative ledger on the same WAL DB."""
        with self._state_lock:
            if self._inspiration_store is None:
                self._inspiration_store = SQLiteInspirationStore(self.sqlite_path)
            return self._inspiration_store

    @staticmethod
    def _extract_inspiration_settlement_ids(
        inline_proposal: Any,
        payload: Mapping[str, Any],
    ) -> tuple[list[str], list[str]]:
        consumed: list[str] = []
        dismissed: list[str] = []

        def _extend_clean(dst: list[str], raw: Any) -> None:
            if isinstance(raw, str) and raw.strip():
                val = raw.strip()
                if val not in dst:
                    dst.append(val)
            elif isinstance(raw, (list, tuple)):
                for elem in raw:
                    if isinstance(elem, str) and elem.strip():
                        val = elem.strip()
                        if val not in dst:
                            dst.append(val)

        if inline_proposal is not None:
            try:
                parsed = parse_body_proposal(inline_proposal)
                _extend_clean(consumed, parsed.consumed_inspiration_ids)
                _extend_clean(dismissed, parsed.dismissed_inspiration_ids)
            except ValueError:
                if isinstance(inline_proposal, Mapping):
                    _extend_clean(consumed, inline_proposal.get("consumed_inspiration_ids"))
                    _extend_clean(dismissed, inline_proposal.get("dismissed_inspiration_ids"))

        _extend_clean(consumed, payload.get("consumed_inspiration_ids"))
        _extend_clean(dismissed, payload.get("dismissed_inspiration_ids"))
        return consumed, dismissed

    @classmethod
    def from_env(
        cls,
        env: Mapping[str, str] | None = None,
        *,
        data_dir: str | Path | None = None,
        compile_profile: str | None = None,
        scope_compile_profiles: Mapping[str, str] | None = None,
        encode_fn: Callable[[list[str]], np.ndarray] | None = None,
        compile_fn: Callable[[str], str] | None = None,
        add_fallback_mode: str | None = None,
        sleep_llm_fn: Callable[[str], str] | None = _UNSET,
        sleep_llm_model: str | None = None,
        span_dedup_enabled: bool | None = None,
        privacy: PrivacyPolicy | Mapping[str, Any] | None = None,
        audit_ledger: AuditLedger | None = None,
        decision_filter: GeminiDecisionFilter | None = _UNSET_DECISION_FILTER,
    ) -> TrueSpanV41Service:
        src = os.environ if env is None else env
        raw_db = (src.get("MR_MEM_SQLITE_PATH") or "").strip()
        if raw_db:
            db_path = Path(raw_db)
        else:
            root = Path(data_dir) if data_dir is not None else Path(
                (src.get("MR_MEM_DATA_DIR") or "").strip() or (Path.home() / ".mr-mem")
            )
            db_path = root / "truespan_v41.sqlite"

        prof = compile_profile
        if prof is None:
            raw_prof = (src.get("MR_MEM_COMPILE_PROFILE") or "").strip()
            prof = raw_prof if raw_prof else "legacy"

        scopes: dict[str, str] = dict(scope_compile_profiles or {})
        raw_scopes = (src.get("MR_MEM_SCOPE_PROFILES_JSON") or "").strip()
        if raw_scopes and not scope_compile_profiles:
            parsed = json.loads(raw_scopes)
            if not isinstance(parsed, dict):
                raise ValueError("MR_MEM_SCOPE_PROFILES_JSON must be a JSON object")
            scopes = {str(k): str(v) for k, v in parsed.items()}

        if encode_fn is None:
            resolved_encode, resolved_enc_id, resolved_dim = _resolve_encoder(src)
        else:
            resolved_encode = encode_fn
            resolved_enc_id = None
            resolved_dim = 512

        if compile_fn is None:
            resolved_compile, resolved_compiler_model = _make_online_compiler(src)
        else:
            resolved_compile = compile_fn
            resolved_compiler_model = None

        eff_fallback_mode = _resolve_add_fallback_mode(
            add_fallback_mode,
            env=src,
            explicit_compile_fn=(compile_fn is not None),
        )
        if sleep_llm_fn is _UNSET:
            resolved_sleep_fn, resolved_sleep_model = _make_sleep_llm(src)
            if resolved_sleep_fn is None and compile_fn is not None:
                resolved_sleep_fn = compile_fn
                resolved_sleep_model = sleep_llm_model or "custom-compiler"
        else:
            resolved_sleep_fn = sleep_llm_fn
            resolved_sleep_model = sleep_llm_model

        eff_span_dedup = (
            bool(span_dedup_enabled)
            if span_dedup_enabled is not None
            else parse_env_bool(
                src.get("MR_MEM_TRUESPAN_SPAN_DEDUP"),
                default=True,
                name="MR_MEM_TRUESPAN_SPAN_DEDUP",
            )
        )

        eff_privacy = (
            privacy
            if isinstance(privacy, PrivacyPolicy)
            else PrivacyPolicy.from_env(src, privacy=privacy if isinstance(privacy, Mapping) else None)
        )
        eff_decision = (
            GeminiDecisionFilter.from_env(src, privacy=eff_privacy)
            if decision_filter is _UNSET_DECISION_FILTER
            else decision_filter
        )

        return cls(
            sqlite_path=db_path,
            compile_profile=prof,
            scope_compile_profiles=scopes,
            encode_fn=resolved_encode,
            encoder_id=resolved_enc_id,
            vector_dim=resolved_dim,
            compile_fn=resolved_compile,
            compiler_model=resolved_compiler_model,
            add_fallback_mode=eff_fallback_mode,
            sleep_llm_fn=resolved_sleep_fn,
            sleep_llm_model=sleep_llm_model or resolved_sleep_model,
            span_dedup_enabled=eff_span_dedup,
            privacy=eff_privacy,
            audit_ledger=audit_ledger,
            decision_filter=eff_decision,
        )

    def _resolve_profile(
        self,
        *,
        user_id: str,
        request_override: str | None,
        scope: str | None = None,
    ) -> CompileProfile:
        if scope and not request_override and self.scope_compile_profiles:
            scope_pol = resolve_scope_compile_profile(
                user_id=scope,
                request_override=None,
                scope_compile_profiles=self.scope_compile_profiles,
                store_default=self.default_compile_profile,
            )
            if scope_pol.profile.value != self.default_compile_profile:
                return scope_pol.profile
        policy = resolve_scope_compile_profile(
            user_id=user_id,
            request_override=request_override,
            scope_compile_profiles=self.scope_compile_profiles or None,
            store_default=self.default_compile_profile,
        )
        return policy.profile

    def _normalize_add_messages(
        self, payload: Mapping[str, Any], *, session_id: str
    ) -> tuple[list[dict[str, Any]], dict[int, str], dict[int, list[dict[str, Any]]]]:
        top_sk_raw = payload.get("source_kind")
        top_sk: str | None = None
        top_orig_sk: str | None = None
        if top_sk_raw is not None:
            top_sk, top_orig_sk = _normalize_inbound_source_kind(
                top_sk_raw, field_label="Unsupported source_kind"
            )

        raw_msgs = payload.get("messages")
        if raw_msgs is None:
            content = payload.get("content")
            if not isinstance(content, str) or not content.strip():
                raise ValueError("either 'messages' or nonempty 'content' is required")
            role = str(payload.get("role") or "user").strip()
            if role not in ("user", "assistant", "system", "tool"):
                raise ValueError(f"unsupported role {role!r}")
            single: dict[str, Any] = {
                "role": role,
                "content": content,
                "session_id": session_id,
                "timestamp": _normalize_timestamp_str(payload.get("timestamp")) or _utc_now_iso(),
            }
            if payload.get("speaker"):
                single["speaker"] = str(payload["speaker"]).strip()
            if top_sk_raw is not None:
                single["source_kind"] = top_sk_raw
            if isinstance(payload.get("meta"), Mapping):
                single["meta"] = dict(payload["meta"])
            if payload.get("attachments") is not None:
                single["attachments"] = payload["attachments"]
            raw_msgs = [single]

        if not isinstance(raw_msgs, list) or not raw_msgs:
            raise ValueError("messages must be a nonempty list")

        normalized: list[dict[str, Any]] = []
        explicit_sk_by_idx: dict[int, str] = {}
        attachments_by_idx: dict[int, list[dict[str, Any]]] = {}
        for idx, item in enumerate(raw_msgs):
            if not isinstance(item, dict):
                raise ValueError(f"messages[{idx}] must be an object")
            content = item.get("content")
            if not isinstance(content, str) or not content.strip():
                raise ValueError(f"messages[{idx}].content must be a nonempty string")
            role = str(item.get("role") or "user").strip()
            if role not in ("user", "assistant", "system", "tool"):
                raise ValueError(f"messages[{idx}].role unsupported: {role!r}")
            has_item_sk = item.get("source_kind") is not None
            msg_sk: str | None = None
            orig_sk: str | None = None
            if has_item_sk:
                msg_sk, orig_sk = _normalize_inbound_source_kind(
                    item["source_kind"], field_label=f"messages[{idx}].source_kind"
                )
            elif top_sk is not None:
                msg_sk, orig_sk = top_sk, top_orig_sk
            if msg_sk is not None:
                explicit_sk_by_idx[idx] = msg_sk
            raw_atts = item.get("attachments")
            if raw_atts is not None:
                if not isinstance(raw_atts, list):
                    raise ValueError(f"messages[{idx}].attachments must be a list of metadata dicts")
                clean_atts: list[dict[str, Any]] = []
                for a_i, raw_a in enumerate(raw_atts):
                    # Validate zero-binary + schema eagerly before any persistence
                    ref = normalize_span_asset("_validate", raw_a, default_ord=a_i)
                    att_dict = ref.to_dict(abstract_only=False)
                    att_dict.pop("span_id", None)
                    if isinstance(raw_a, Mapping) and raw_a.get("part_idx") is not None:
                        att_dict["part_idx"] = int(raw_a["part_idx"])
                    clean_atts.append(att_dict)
                if clean_atts:
                    attachments_by_idx[idx] = clean_atts
            msg_obj: dict[str, Any] = {
                "session_id": str(item.get("session_id") or session_id).strip() or session_id,
                "role": role,
                "speaker": str(
                    item.get("speaker") or ("User" if role == "user" else "Assistant")
                ).strip(),
                "timestamp": _normalize_timestamp_str(item.get("timestamp")) or _utc_now_iso(),
                "content": content,
            }
            if msg_sk is not None:
                msg_obj["source_kind"] = msg_sk
            if orig_sk is not None:
                meta_d = dict(item["meta"]) if isinstance(item.get("meta"), Mapping) else {}
                meta_d["original_source_kind"] = orig_sk
                msg_obj["meta"] = meta_d
            normalized.append(msg_obj)
        return normalized, explicit_sk_by_idx, attachments_by_idx

    def _deterministic_compile_blocks(
        self,
        spans: Sequence[Span],
        *,
        session_id: str,
        resolved_profile: CompileProfile,
        frontier_ids: Sequence[str],
        contradicts: Sequence[str] = (),
        occurred_at_hint: str | None = None,
        facets: Sequence[str] = (),
    ) -> tuple[list[CompiledSB], list[str], str]:
        """Zero-LLM atomic micro-window compiler honoring <= 16 spans/SB and source_kind rules."""
        technical = resolved_profile is CompileProfile.WORK
        cap = self.max_spans_per_sb
        compiled: list[CompiledSB] = []
        noop_sids: list[str] = []
        prior_ref = frontier_ids[-1] if frontier_ids else None
        chunks = [list(spans[i : i + cap]) for i in range(0, len(spans), cap)]
        prev_local_id: str | None = None
        for idx, chunk in enumerate(chunks):
            bid = f"B{idx + 1}"
            after_refs: list[str] = []
            if prev_local_id is not None:
                after_refs.append(prev_local_id)
            elif prior_ref is not None:
                after_refs.append(prior_ref)
            summary = _build_deterministic_summary(chunk, technical=technical)
            cb = CompiledSB(
                id=bid,
                session_id=chunk[0].session_id if chunk else session_id,
                spans=[sp.span_id for sp in chunk],
                text=summary,
                standing=False,
                facets=list(facets),
                after=after_refs,
                updates=[],
                forgets=[],
                op="new",
                occurred_at_hint=occurred_at_hint,
                contradicts=list(contradicts) if idx == 0 else [],
            )
            compiled.append(cb)
            prev_local_id = bid

        analysis_lines = [
            f"{', '.join(cb.spans)} -> {cb.id} | atomic deterministic commit" for cb in compiled
        ]
        raw_json = json.dumps(
            [
                {
                    "id": cb.id,
                    "text": cb.text,
                    "standing": cb.standing,
                    "facets": cb.facets,
                    "after": cb.after,
                    "updates": cb.updates,
                    "forgets": cb.forgets,
                    "occurred_at_hint": cb.occurred_at_hint,
                    "contradicts": cb.contradicts,
                }
                for cb in compiled
            ],
            ensure_ascii=False,
        )
        raw_resp = "ANALYSIS:\n" + "\n".join(analysis_lines) + "\n\nJSON:\n" + raw_json
        return compiled, noop_sids, raw_resp

    def _run_online_compiler_unlocked(
        self,
        *,
        prep: Mapping[str, Any],
        spans: list[Span],
        engine_profile: str,
        eff_domain: str,
        compiler_fn: Callable[[str], str] | None = None,
    ) -> tuple[list[Span], list[CompiledSB], set[str], str, int]:
        """Run external LLM compiler retries strictly outside ``self._state_lock``."""
        eff_compiler_fn = compiler_fn if compiler_fn is not None else self.compile_fn
        assert eff_compiler_fn is not None
        prompt_text = str(prep["prompt"])
        last_err: Exception | None = None
        raw_out = ""
        compiled_sbs: list[CompiledSB] = []
        llm_calls = 0
        for attempt in range(3):
            call_prompt = (
                prompt_text
                if attempt == 0
                else (
                    prompt_text
                    + "\n\n[VALIDATION_ERROR_RETRY — FIX STRICTLY AND OUTPUT COMPLETE ANALYSIS + JSON]\n"
                    + str(last_err)
                )
            )
            llm_calls += 1
            raw_out = eff_compiler_fn(call_prompt)
            try:
                compiled_sbs, _ = parse_and_lock_window(
                    raw_out,
                    spans,
                    prior_step_ids=prep["all_visible_prior_ids"],
                    open_frontier_ids=prep["frontier_ids"],
                    pending_frontier_spans=prep.get("pending_spans", ()),
                    domain=eff_domain,
                    compile_profile=engine_profile,
                    allow_final_retry_numeric_scrub=(attempt >= 1),
                    max_asst_bound_ratio=(0.95 if engine_profile == "work" else 0.85),
                    max_spans_per_sb=self.max_spans_per_sb,
                    auto_close_orphan_evidence=False,
                )
                last_err = None
                break
            except (ValueError, ContractViolation) as exc:
                last_err = exc
        if last_err is not None:
            raise last_err
        noop_sids = extract_noop_span_ids(raw_out, spans)
        explicit_skip_sids: set[str] = set()
        for m_sk in re.finditer(
            r"^\s*[-*]?\s*(M\d+\.\d+(?:\s*,\s*M\d+\.\d+)*)\s*(?:->|→|:)\s*SKIP\b",
            raw_out,
            re.MULTILINE,
        ):
            for tok_s in m_sk.group(1).split(","):
                explicit_skip_sids.add(tok_s.strip())
        max_msg_by_sess: dict[str, int] = {}
        for sp_w in spans:
            max_msg_by_sess[sp_w.session_id] = max(
                max_msg_by_sess.get(sp_w.session_id, -1), sp_w.msg_idx
            )
        trailing_unconfirmed = {
            sp_w.span_id
            for sp_w in spans
            if sp_w.role == "assistant" and sp_w.msg_idx == max_msg_by_sess.get(sp_w.session_id)
        }
        compiled_sbs = close_orphan_assistant_evidence(
            list(prep.get("pending_spans", ())) + list(spans),
            compiled_sbs,
            set(noop_sids) | explicit_skip_sids | trailing_unconfirmed,
            domain=eff_domain,
            max_spans_per_sb=self.max_spans_per_sb,
        )
        return spans, compiled_sbs, noop_sids, raw_out, llm_calls

    def _run_online_compiler(
        self,
        *,
        messages: list[dict[str, Any]],
        start_idx: int,
        explicit_sk: dict[int, str],
        doc_mode: str | None,
        engine_profile: str,
        eff_domain: str,
    ) -> tuple[list[Span], list[CompiledSB], set[str], str, int]:
        with self._state_lock:
            self.runtime.compile_profile = engine_profile
            self.runtime.domain = eff_domain
            prep = self.runtime.prepare_micro_window(messages, doc_mode=doc_mode)
            spans = list(prep["spans"])
            if explicit_sk:
                spans = [
                    dc_replace(sp, source_kind=explicit_sk[sp.msg_idx - start_idx])
                    if (sp.msg_idx - start_idx) in explicit_sk
                    else sp
                    for sp in spans
                ]
        return self._run_online_compiler_unlocked(
            prep=prep,
            spans=spans,
            engine_profile=engine_profile,
            eff_domain=eff_domain,
        )

    def _record_fallback_reason(self, reason: str | None) -> None:
        if not reason:
            return
        reasons: dict[str, int] = self._proposal_telemetry["fallback_reasons"]
        reasons[reason] = int(reasons.get(reason, 0)) + 1

    def proposal_telemetry(self) -> dict[str, Any]:
        """Thread-safe snapshot of inline-proposal admission and compiler-fallback telemetry."""
        with self._state_lock:
            snap = dict(self._proposal_telemetry)
            snap["fallback_reasons"] = dict(self._proposal_telemetry["fallback_reasons"])
            non_idem = max(
                0,
                int(snap["body_inline_zero_llm"])
                + int(snap["body_inline_repaired_zero_llm"])
                + int(snap["compiler_fallback"]),
            )
            zero_llm_hits = int(snap["body_inline_zero_llm"]) + int(
                snap["body_inline_repaired_zero_llm"]
            )
            snap["zero_llm_fast_path_rate"] = (
                round(zero_llm_hits / non_idem, 4) if non_idem > 0 else 0.0
            )
            return snap

    def inline_proposal_telemetry(self) -> dict[str, Any]:
        """Thread-safe structured ``telemetry.inline_proposal`` summary for ``GET /health``."""
        return build_inline_proposal_telemetry(self.proposal_telemetry())

    def _build_turn_proposal_context_locked(
        self,
        *,
        user_id: str,
        session_id: str,
        query: str,
        resolved: CompileProfile,
        max_frontier: int = 3,
        max_candidates: int = 5,
        include_inspiration_piggyback: bool = False,
        as_of: str | None = None,
        query_sb_z_scores: np.ndarray | None = None,
        matched_sb_ids: Sequence[str] = (),
    ) -> dict[str, Any]:
        engine_profile = "work" if resolved is CompileProfile.WORK else "companion"
        open_lines, open_ids, rolled_lines, rolled_ids = self.runtime._partition_frontier_blocks(
            session_id
        )
        probe_spans = (
            presegment_messages(
                [
                    {
                        "session_id": session_id,
                        "role": "user",
                        "speaker": "User",
                        "content": query.strip(),
                    }
                ],
                start_msg_idx=self.runtime.next_msg_idx,
            )
            if query.strip()
            else []
        )
        pending_spans = self.runtime._pending_frontier_spans(session_id)
        anaph_ctx = [sp.full_text for sp in pending_spans[-2:]] + (
            open_lines[-1:] or rolled_lines[-1:]
        )
        woken_lines, woken_ids = self.runtime.wakeup_historical_candidates(
            probe_spans,
            exclude_ids=(open_ids | rolled_ids),
            anaphora_context=anaph_ctx,
        )
        combined_woken_lines = rolled_lines + woken_lines
        canonical_facets = self.runtime.controlled_facets_for_prompt()

        open_frontier_cards: list[dict[str, Any]] = []
        for gid in sorted(open_ids, key=lambda g: int(g[1:]) if g[1:].isdigit() else 0):
            blk = self.runtime.store.block_by_id.get(gid)
            if blk is None:
                continue
            open_frontier_cards.append(
                {
                    "global_id": blk.global_id,
                    "session_id": blk.session_id,
                    "span_count": len(blk.spans),
                    "max_spans": self.max_spans_per_sb,
                    "facets": list(blk.facets),
                    "text": blk.text,
                }
            )
        open_frontier_cards = open_frontier_cards[-max(1, int(max_frontier)) :]

        ordered_woken_ids = sorted(
            rolled_ids | woken_ids,
            key=lambda g: int(g[1:]) if g[1:].isdigit() else 0,
        )
        wakeup_cards: list[dict[str, Any]] = []
        for gid in ordered_woken_ids[: max(1, int(max_candidates))]:
            blk = self.runtime.store.block_by_id.get(gid)
            if blk is None:
                continue
            wakeup_cards.append(
                {
                    "global_id": blk.global_id,
                    "session_id": blk.session_id,
                    "standing": bool(blk.standing),
                    "rolled_over": gid in rolled_ids,
                    "facets": list(blk.facets),
                    "conflict_with": sorted(set(blk.contradicts) | set(blk.contradicted_by)),
                    "text": blk.text,
                }
            )

        selected_insp: dict[str, str] | None = None
        if include_inspiration_piggyback:
            insp_store = self.get_inspiration_store()
            pending_recs = insp_store.list_materials(statuses=("PENDING",))
            need_forest = any(bool(r.anchor_tree_ids) for r in pending_recs)
            forest = None
            matched_trees: list[str] = []
            ro_for_insp = self.runtime.readout() if self.runtime.store.blocks else None
            if need_forest and self.runtime.store.blocks and ro_for_insp is not None:
                pre_vecs = {
                    b.global_id: ro_for_insp.v_sbs[bi]
                    for bi, b in enumerate(self.runtime.store.blocks)
                    if bi < len(ro_for_insp.v_sbs)
                }
                forest = build_emergent_project_trees(
                    self.runtime.store,
                    self.encode_fn,
                    precomputed_sb_vecs=pre_vecs,
                )
                for mid in matched_sb_ids:
                    for tid in forest.sb_to_tree_ids.get(mid, ()):
                        if tid not in matched_trees:
                            matched_trees.append(tid)
            mat, _ = select_preturn_inspiration_piggyback(
                query.strip(),
                inspiration_store=insp_store,
                store=self.runtime.store,
                readout=ro_for_insp,
                project_forest=forest,
                matched_tree_ids=matched_trees,
                query_sb_z_scores=query_sb_z_scores,
                as_of=as_of,
            )
            if mat is not None:
                selected_insp = mat.to_dict()

        instruction = build_body_piggyback_instruction(
            engine_profile,
            open_lines[-max(1, int(max_frontier)) :],
            combined_woken_lines[: max(1, int(max_candidates))],
            canonical_facets=canonical_facets,
            inspiration_candidate=selected_insp,
            max_frontier_items=max(1, int(max_frontier)),
            max_candidate_items=max(1, int(max_candidates)),
        )
        static_prefix, dynamic_tail = split_body_piggyback_instruction(instruction)
        ctx_out: dict[str, Any] = {
            "engine_mode": "truespan_v41",
            "user_id": user_id,
            "session_id": session_id,
            "compile_profile": resolved.value,
            "next_msg_idx": int(self.runtime.next_msg_idx),
            "open_frontier": open_frontier_cards,
            "wakeup_candidates": wakeup_cards,
            "canonical_facets": list(canonical_facets),
            "body_piggyback_instruction": instruction,
            "body_piggyback_static_prefix": static_prefix,
            "body_piggyback_dynamic_tail": dynamic_tail,
        }
        if include_inspiration_piggyback:
            ctx_out["inspiration_piggyback"] = selected_insp
        return ctx_out

    def prepare_turn_context(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Pre-turn context loader returning `open_frontier + wakeup_candidates + body_piggyback_instruction`."""
        if not isinstance(payload, Mapping):
            raise ValueError("JSON object required")
        user_id = str(payload.get("user_id") or "default").strip() or "default"
        session_id = str(payload.get("session_id") or "default").strip() or "default"
        query = str(payload.get("query") or payload.get("message") or "").strip()
        req_profile = payload.get("compile_profile")
        if req_profile is not None and not isinstance(req_profile, str):
            raise ValueError("compile_profile must be a string")
        raw_scope = payload.get("scope")
        scope = raw_scope.strip() if isinstance(raw_scope, str) and raw_scope.strip() else None
        resolved = self._resolve_profile(
            user_id=user_id, request_override=req_profile, scope=scope
        )
        max_frontier = int(payload.get("max_frontier") or 3)
        max_candidates = int(payload.get("max_candidates") or 5)
        include_insp = bool(payload.get("include_inspiration_piggyback", False))
        as_of_raw = payload.get("as_of")
        as_of = str(as_of_raw).strip() if as_of_raw is not None and str(as_of_raw).strip() else None
        with self._state_lock:
            return self._build_turn_proposal_context_locked(
                user_id=user_id,
                session_id=session_id,
                query=query,
                resolved=resolved,
                max_frontier=max_frontier,
                max_candidates=max_candidates,
                include_inspiration_piggyback=include_insp,
                as_of=as_of,
            )

    def add(
        self,
        payload: Mapping[str, Any],
        *,
        defer_compile: bool = False,
        _already_scrubbed: bool = False,
    ) -> dict[str, Any]:
        """POST /v1/memory/add & MCP memory_add: idempotent WAL commit with ingest gate, inline-proposal fast-path & compiler fallback."""
        if not isinstance(payload, Mapping):
            raise InvalidRequest("JSON object required")
        from mr_mem_aml.truespan.defer_compile import (
            fast_persist_deferred_spans,
            lookup_window_span_coords,
            parse_defer_compile_flag,
        )

        eff_defer_compile = parse_defer_compile_flag(payload, defer_compile)
        if not _already_scrubbed:
            payload = scrub_ingest_payload(
                payload,
                ingest_mode=self.privacy.ingest_mode,
                reject_on_secret=self.privacy.reject_on_secret,
            )
        user_id = extract_tenant_id(payload, tenant_isolation=self.tenant_isolation)
        raw_scope = payload.get("scope")
        if raw_scope is not None and not isinstance(raw_scope, str):
            raise InvalidRequest("scope must be a string")
        scope = raw_scope.strip() if isinstance(raw_scope, str) and raw_scope.strip() else None
        session_id = str(payload.get("session_id") or "default").strip() or "default"
        req_profile = payload.get("compile_profile")
        if req_profile is not None and not isinstance(req_profile, str):
            raise ValueError("compile_profile must be a string")
        resolved = self._resolve_profile(
            user_id=user_id, request_override=req_profile, scope=scope
        )
        engine_profile = "work" if resolved is CompileProfile.WORK else "companion"
        eff_domain = "rd" if resolved is CompileProfile.WORK else "chat"
        doc_mode = str(payload.get("doc_mode") or "").strip() or None
        raw_compiler_override = payload.get("raw_compiler_output")
        inline_proposal = payload.get("inline_proposal")
        facets = [str(f).strip() for f in (payload.get("facets") or ()) if str(f).strip()]
        contradicts = [str(c).strip() for c in (payload.get("contradicts") or ()) if str(c).strip()]
        occurred_at_hint = payload.get("occurred_at_hint")
        if occurred_at_hint is not None:
            occurred_at_hint = str(occurred_at_hint).strip() or None

        messages, explicit_sk, attachments_by_idx = self._normalize_add_messages(
            payload, session_id=session_id
        )

        req_sha_override = payload.get("window_sha256")
        if req_sha_override is not None and str(req_sha_override).strip():
            win_sha = str(req_sha_override).strip()
        else:
            canon_obj: dict[str, Any] = {
                "user_id": user_id,
                "session_id": session_id,
                "compile_profile": resolved.value,
                "request_id": payload.get("request_id"),
                "doc_mode": doc_mode,
                "messages": messages,
            }
            if attachments_by_idx:
                canon_obj["attachments"] = attachments_by_idx
            if scope is not None:
                canon_obj["scope"] = scope
            canon = json.dumps(
                canon_obj,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            win_sha = hashlib.sha256(canon.encode("utf-8")).hexdigest()

        if eff_defer_compile:
            return fast_persist_deferred_spans(
                self,
                user_id=user_id,
                scope=scope,
                session_id=session_id,
                resolved=resolved,
                engine_profile=engine_profile,
                eff_domain=eff_domain,
                doc_mode=doc_mode,
                messages=messages,
                explicit_sk=explicit_sk,
                attachments_by_idx=attachments_by_idx,
                win_sha=win_sha,
                facets=facets,
                contradicts=contradicts,
                occurred_at_hint=occurred_at_hint,
                inline_proposal=inline_proposal,
                payload=payload,
            )

        # Serialize online compilation windows via _compile_lock while releasing _state_lock
        # across outbound LLM requests so concurrent search() and sleep() are never blocked.
        with self._compile_lock:
            need_online_llm = False
            online_prep: dict[str, Any] | None = None
            compiled_sbs: list[CompiledSB] = []
            noop_sids: set[str] | list[str] = []
            raw_out = ""
            compiler_used = "deterministic"
            admission_path = ADMISSION_PATH_FALLBACK
            compiler_llm_calls = 0
            fallback_reason: str | None = None
            fallback_violations: list[str] = []
            repaired_block_ids: list[str] = []
            spans: list[Span] = []
            deduped_span_count = 0
            deduped_existing_span_ids: list[str] = []

            with self._state_lock:
                self._proposal_telemetry["total_adds"] += 1
                # Fast crash-idempotent check before advancing next_msg_idx or calling any LLM
                conn = self.repo._connect()
                try:
                    row = conn.execute(
                        "SELECT window_id, touched_sb_ids_json, span_count FROM window_commits WHERE window_sha256 = ?;",
                        (win_sha,),
                    ).fetchone()
                finally:
                    conn.close()
                if row is not None:
                    self._proposal_telemetry["idempotent_hits"] += 1
                    wid_rep = str(row["window_id"])
                    rep_sids, rep_msg_range = lookup_window_span_coords(self.repo, wid_rep)
                    return {
                        "status": "duplicate_replayed",
                        "idempotent_hit": True,
                        "deferred_compile": False,
                        "engine_mode": "truespan_v41",
                        "admission_path": "idempotent_replay",
                        "compiler_llm_calls": 0,
                        "fallback_reason": None,
                        "user_id": user_id,
                        "session_id": session_id,
                        "compile_profile": resolved.value,
                        "window_id": wid_rep,
                        "window_sha256": win_sha,
                        "span_count": int(row["span_count"]),
                        "span_ids": rep_sids,
                        "msg_range": rep_msg_range,
                        "deduped_span_count": 0,
                        "touched_ids": json.loads(row["touched_sb_ids_json"]),
                    }

                start_idx = self.runtime.next_msg_idx
                spans = presegment_messages(messages, start_msg_idx=start_idx, doc_mode=doc_mode)
                orig_rel_by_sid: dict[str, int] = {
                    sp.span_id: sp.msg_idx - start_idx for sp in spans
                }
                if explicit_sk:
                    adjusted: list[Span] = []
                    for sp in spans:
                        rel_idx = sp.msg_idx - start_idx
                        sk = explicit_sk.get(rel_idx)
                        adjusted.append(dc_replace(sp, source_kind=sk) if sk else sp)
                    spans = adjusted

                skip_span_dedup = bool(payload.get("skip_span_dedup", False))
                if self.span_dedup_enabled and not skip_span_dedup and spans:
                    existing_dedup = self._get_span_dedup_index_locked()
                    seen_in_batch: set[tuple[str, str, str]] = set()
                    kept_raw: list[Span] = []
                    for sp in spans:
                        dkey = span_dedup_key(sp.session_id, sp.role, sp.full_text)
                        existing_sid = existing_dedup.get(dkey)
                        if existing_sid is not None:
                            deduped_span_count += 1
                            if existing_sid not in deduped_existing_span_ids:
                                deduped_existing_span_ids.append(existing_sid)
                            continue
                        if dkey in seen_in_batch:
                            deduped_span_count += 1
                            continue
                        seen_in_batch.add(dkey)
                        kept_raw.append(sp)

                    if deduped_span_count > 0:
                        self._proposal_telemetry["deduped_spans_total"] += deduped_span_count
                        if not kept_raw:
                            self._proposal_telemetry["span_dedup_hits"] += 1
                            self._proposal_telemetry["idempotent_hits"] += 1
                            consumed_insp_ids, dismissed_insp_ids = (
                                self._extract_inspiration_settlement_ids(inline_proposal, payload)
                            )
                            insp_settlement: dict[str, Any] | None = None
                            if consumed_insp_ids or dismissed_insp_ids:
                                insp_store = self.get_inspiration_store()
                                dismissed_set = set(dismissed_insp_ids)
                                settled_dismissed = [
                                    settle_inspiration_feedback(
                                        insp_store,
                                        mid,
                                        "DISMISSED",
                                        reason="turn_proposal_dismissed",
                                        store=self.runtime.store,
                                    )
                                    for mid in dismissed_insp_ids
                                ]
                                settled_consumed = [
                                    settle_inspiration_feedback(
                                        insp_store,
                                        mid,
                                        "CONSUMED",
                                        reason="turn_proposal_consumed",
                                    )
                                    for mid in consumed_insp_ids
                                    if mid not in dismissed_set
                                ]
                                insp_settlement = {
                                    "consumed": settled_consumed,
                                    "dismissed": settled_dismissed,
                                }
                            skip_resp: dict[str, Any] = {
                                "status": "duplicate_replayed",
                                "idempotent_hit": True,
                                "span_dedup_hit": True,
                                "deduped_span_count": deduped_span_count,
                                "deduped_existing_span_ids": deduped_existing_span_ids,
                                "engine_mode": "truespan_v41",
                                "compiler_used": "none",
                                "admission_path": "span_dedup_skip",
                                "compiler_llm_calls": 0,
                                "fallback_reason": None,
                                "user_id": user_id,
                                "session_id": session_id,
                                "compile_profile": resolved.value,
                                "window_id": "",
                                "window_sha256": win_sha,
                                "span_count": 0,
                                "touched_ids": [],
                                "active_sbs_total": sum(
                                    1
                                    for b in self.runtime.store.blocks
                                    if b.lifecycle == "active"
                                ),
                            }
                            if insp_settlement is not None:
                                skip_resp["inspiration_settlement"] = insp_settlement
                            return skip_resp
                        self._proposal_telemetry["span_dedup_partial_hits"] += 1
                        kept_orig_rels = [
                            orig_rel_by_sid.get(sp.span_id, sp.msg_idx - start_idx)
                            for sp in kept_raw
                        ]
                        spans = _renumber_spans(kept_raw, start_msg_idx=start_idx)
                        orig_rel_by_sid = {
                            sp.span_id: rel_i
                            for sp, rel_i in zip(spans, kept_orig_rels, strict=True)
                        }

                sessions_in_batch = list(dict.fromkeys(sp.session_id for sp in spans)) or [session_id]
                frontier_ids_set: set[str] = set()
                pending_spans: list[Span] = []
                for sess_i in sessions_in_batch:
                    _, f_ids, _, _ = self.runtime._partition_frontier_blocks(sess_i)
                    frontier_ids_set.update(f_ids)
                    pending_spans.extend(self.runtime._pending_frontier_spans(sess_i))
                frontier_ids = sorted(frontier_ids_set)
                all_visible_prior_ids = {
                    b.global_id for b in self.runtime.store.blocks if b.lifecycle == "active"
                }

                if isinstance(raw_compiler_override, str) and raw_compiler_override.strip():
                    compiler_used = "override"
                    admission_path = "override"
                    raw_out = raw_compiler_override
                    compiled_sbs, _ = parse_and_lock_window(
                        raw_out,
                        spans,
                        prior_step_ids=all_visible_prior_ids,
                        open_frontier_ids=frontier_ids_set,
                        pending_frontier_spans=pending_spans,
                        domain=eff_domain,
                        compile_profile=engine_profile,
                        allow_final_retry_numeric_scrub=True,
                        max_asst_bound_ratio=(0.95 if engine_profile == "work" else 0.85),
                        max_spans_per_sb=self.max_spans_per_sb,
                        auto_close_orphan_evidence=False,
                    )
                    noop_sids = extract_noop_span_ids(raw_out, spans)
                    compiled_sbs = close_orphan_assistant_evidence(
                        list(pending_spans) + list(spans),
                        compiled_sbs,
                        noop_sids,
                        domain=eff_domain,
                        max_spans_per_sb=self.max_spans_per_sb,
                    )
                    self._proposal_telemetry["override"] += 1
                else:
                    adm = admit_or_fallback(
                        inline_proposal,
                        spans,
                        prior_step_ids=all_visible_prior_ids,
                        open_frontier_ids=frontier_ids_set,
                        pending_frontier_spans=pending_spans,
                        existing_blocks_by_id=self.runtime.store.block_by_id,
                        domain=eff_domain,
                        compile_profile=engine_profile,
                        max_spans_per_sb=self.max_spans_per_sb,
                    )
                    if adm.admitted and adm.admission_path in (
                        ADMISSION_PATH_FAST,
                        ADMISSION_PATH_REPAIRED,
                    ):
                        admission_path = adm.admission_path
                        compiler_used = "body_inline"
                        compiled_sbs = adm.compiled_sbs
                        noop_sids = list(adm.noop_span_ids)
                        raw_out = adm.raw_wire_output
                        repaired_block_ids = list(adm.repaired_block_ids)
                        self._proposal_telemetry[admission_path] += 1
                    else:
                        admission_path = ADMISSION_PATH_FALLBACK
                        fallback_reason = adm.fallback_reason or "no_inline_proposal"
                        fallback_violations = list(adm.violations)
                        self._proposal_telemetry["compiler_fallback"] += 1
                        self._record_fallback_reason(fallback_reason)
                        if self.add_fallback_mode == "online_llm" and self.compile_fn is not None:
                            compiler_used = "online_llm"
                            self.runtime.compile_profile = engine_profile
                            self.runtime.domain = eff_domain
                            online_prep = self.runtime.prepare_micro_window(
                                messages,
                                doc_mode=doc_mode,
                                presegmented_spans=spans,
                            )
                            spans = list(online_prep["spans"])
                            need_online_llm = True
                            self._in_flight_max_msg_idx = max(
                                self._in_flight_max_msg_idx,
                                max((sp.msg_idx for sp in spans), default=0),
                            )
                        else:
                            compiler_used = "deterministic"
                            compiled_sbs, noop_sids, raw_out = self._deterministic_compile_blocks(
                                spans,
                                session_id=session_id,
                                resolved_profile=resolved,
                                frontier_ids=frontier_ids,
                                contradicts=contradicts,
                                occurred_at_hint=occurred_at_hint,
                                facets=facets,
                            )

            # Outbound LLM compilation runs completely outside self._state_lock.
            if need_online_llm:
                assert online_prep is not None
                try:
                    spans, compiled_sbs, noop_sids, raw_out, compiler_llm_calls = (
                        self._run_online_compiler_unlocked(
                            prep=online_prep,
                            spans=spans,
                            engine_profile=engine_profile,
                            eff_domain=eff_domain,
                        )
                    )
                except Exception:
                    with self._state_lock:
                        self._in_flight_max_msg_idx = 0
                    raise

            with self._state_lock:
                self._in_flight_max_msg_idx = 0
                if compiler_llm_calls > 0:
                    self._proposal_telemetry["compiler_llm_calls"] += compiler_llm_calls

                for cb in compiled_sbs:
                    if cb.facets:
                        normed: list[str] = []
                        for fc in cb.facets:
                            nf = self.runtime.normalize_facet_label(fc)
                            if nf and nf not in normed:
                                normed.append(nf)
                        cb.facets = normed

                self.runtime.resolve_orphan_self_forgets(compiled_sbs, spans)

                span_assets_by_sid: dict[str, list[SpanAssetRef]] = {}
                if attachments_by_idx and spans:
                    for sp in spans:
                        rel_idx = orig_rel_by_sid.get(sp.span_id, sp.msg_idx - start_idx)
                        att_list = attachments_by_idx.get(rel_idx)
                        if not att_list:
                            continue
                        refs_for_sp: list[SpanAssetRef] = []
                        for a_ord, att in enumerate(att_list):
                            target_part = att.get("part_idx")
                            if target_part is not None and int(target_part) != sp.part_idx:
                                continue
                            refs_for_sp.append(
                                normalize_span_asset(sp.span_id, att, default_ord=a_ord)
                            )
                        if refs_for_sp:
                            span_assets_by_sid[sp.span_id] = refs_for_sp

                safe_raw_out = redact_secrets(raw_out)
                if self.privacy.ingest_mode == "strict_pii":
                    safe_raw_out = redact_pii_text(safe_raw_out)

                commit_res = self.repo.commit_window(
                    self.runtime.store,
                    spans,
                    compiled_sbs,
                    noop_span_ids=noop_sids,
                    window_sha256=win_sha,
                    mode="dynamic",
                    compile_profile=engine_profile,
                    raw_compiler_response=safe_raw_out,
                    max_cumulative_spans=self.max_spans_per_sb,
                    encode_fn=self.encode_fn,
                    span_assets=span_assets_by_sid or None,
                )
                if spans:
                    self._register_spans_in_dedup_index_locked(spans)
                    with self.repo.write_transaction() as scope_conn:
                        s_idx = self.repo.read_scope_index(scope_conn)
                        for sp in spans:
                            s_idx[sp.span_id] = {"u": user_id, "sc": scope or ""}
                        self.repo.write_scope_index(scope_conn, s_idx)
                    self.runtime.next_msg_idx = max(
                        self.runtime.next_msg_idx, max(sp.msg_idx for sp in spans) + 1
                    )
                    for sp in spans:
                        self.runtime._session_last_msg_idx[sp.session_id] = max(
                            self.runtime._session_last_msg_idx.get(sp.session_id, 0), sp.msg_idx
                        )
                self.repo.save_runtime_state(
                    self.runtime,
                    sync_store=False,
                    touched_sessions=sessions_in_batch,
                )

                consumed_insp_ids, dismissed_insp_ids = self._extract_inspiration_settlement_ids(
                    inline_proposal, payload
                )
                insp_settlement: dict[str, Any] | None = None
                if consumed_insp_ids or dismissed_insp_ids:
                    insp_store = self.get_inspiration_store()
                    dismissed_set = set(dismissed_insp_ids)
                    settled_dismissed: list[dict[str, Any]] = []
                    settled_consumed: list[dict[str, Any]] = []
                    for mid in dismissed_insp_ids:
                        settled_dismissed.append(
                            settle_inspiration_feedback(
                                insp_store,
                                mid,
                                "DISMISSED",
                                reason="turn_proposal_dismissed",
                                store=self.runtime.store,
                            )
                        )
                    for mid in consumed_insp_ids:
                        if mid in dismissed_set:
                            continue
                        settled_consumed.append(
                            settle_inspiration_feedback(
                                insp_store,
                                mid,
                                "CONSUMED",
                                reason="turn_proposal_consumed",
                            )
                        )
                    insp_settlement = {
                        "consumed": settled_consumed,
                        "dismissed": settled_dismissed,
                    }

                resp: dict[str, Any] = {
                    "status": "committed",
                    "idempotent_hit": bool(commit_res["idempotent_hit"]),
                    "deferred_compile": False,
                    "engine_mode": "truespan_v41",
                    "compiler_used": compiler_used,
                    "admission_path": admission_path,
                    "compiler_llm_calls": compiler_llm_calls,
                    "fallback_reason": fallback_reason,
                    "user_id": user_id,
                    "session_id": session_id,
                    "compile_profile": resolved.value,
                    "window_id": commit_res["window_id"],
                    "window_sha256": commit_res["window_sha256"],
                    "span_count": len(spans),
                    "span_ids": [sp.span_id for sp in spans],
                    "msg_range": [spans[0].msg_id, spans[-1].msg_id] if spans else [],
                    "deduped_span_count": deduped_span_count,
                    "source_kinds": [sp.source_kind for sp in spans],
                    "touched_ids": commit_res["touched_ids"],
                    "active_sbs_total": sum(
                        1 for b in self.runtime.store.blocks if b.lifecycle == "active"
                    ),
                }
                orig_sk_meta = [
                    {
                        "msg_index": idx,
                        "original_source_kind": m["meta"]["original_source_kind"],
                        "mapped_source_kind": m.get("source_kind", "user_authored"),
                    }
                    for idx, m in enumerate(messages)
                    if isinstance(m.get("meta"), Mapping) and m["meta"].get("original_source_kind")
                ]
                if orig_sk_meta:
                    resp["source_kind_metadata"] = orig_sk_meta
                if deduped_span_count > 0:
                    resp["span_dedup_partial"] = True
                    if deduped_existing_span_ids:
                        resp["deduped_existing_span_ids"] = deduped_existing_span_ids
                if repaired_block_ids:
                    resp["repaired_block_ids"] = repaired_block_ids
                if fallback_violations:
                    resp["fallback_violations"] = fallback_violations
                if insp_settlement is not None:
                    resp["inspiration_settlement"] = insp_settlement
                return resp

    def _collect_standing_blocks_locked(
        self,
        *,
        eff_sb_mask: np.ndarray,
        full_sb_vis: np.ndarray,
        eff_sp_mask: np.ndarray,
        max_chars: int = DEFAULT_STANDING_MAX_CHARS,
        include_raw_quotes: bool = True,
        standing_woken_set: set[int] | None = None,
        z_scores: np.ndarray | None = None,
        allow_tier_c_standing: bool = False,
    ) -> list[dict[str, Any]]:
        """Collect active, non-superseded `standing=True` constraints:
        Tier-A global output/interaction format directives -> Tier-B query-woken standing hits.
        Unrelated Tier-C chronological stuffing is disabled by default (`allow_tier_c_standing=False`)."""
        if max_chars <= 0:
            return []
        store = self.runtime.store
        id_to_bi = {b.global_id: idx for idx, b in enumerate(store.blocks)}
        span_id_to_idx = {sp.span_id: idx for idx, sp in enumerate(store.spans)}
        woken = standing_woken_set or set()

        eligible_bis: list[int] = []
        for bi, b in enumerate(store.blocks):
            if not b.standing or b.lifecycle != "active":
                continue
            if bi >= len(eff_sb_mask) or eff_sb_mask[bi] <= 0 or full_sb_vis[bi] <= 0:
                continue
            if b.forgets or _FORGET_DIRECTIVE_GUARD_RE.search(b.text or ""):
                continue
            if any((uid in id_to_bi and eff_sb_mask[id_to_bi[uid]] > 0) for uid in b.updated_by):
                continue
            if not (b.text or "").strip():
                continue
            eligible_bis.append(bi)

        if not eligible_bis:
            return []

        tier_a = [
            bi
            for bi in reversed(eligible_bis)
            if _STANDING_FORMAT_DIRECTIVE_RE.search(store.blocks[bi].text or "")
        ]
        tier_a_set = set(tier_a)
        tier_b = sorted(
            [bi for bi in eligible_bis if bi in woken and bi not in tier_a_set],
            key=lambda i: (
                -(float(z_scores[i]) if z_scores is not None and i < len(z_scores) else 0.0),
                -i,
            ),
        )
        if allow_tier_c_standing:
            tier_ab_set = tier_a_set | set(tier_b)
            tier_c = [bi for bi in reversed(eligible_bis) if bi not in tier_ab_set]
            prioritized = tier_a + tier_b + tier_c
        else:
            prioritized = tier_a + tier_b

        if not prioritized:
            return []

        if include_raw_quotes:
            suppressed_st_sids, redact_span_text = build_forget_safe_span_accessor(
                store, build_colocated_span_redactor(store)
            )
        else:
            suppressed_st_sids, redact_span_text = frozenset(), None
        per_block_quote_cap = (
            max_chars if len(prioritized) == 1 else max(160, max_chars // min(len(prioritized), 4))
        )
        standing_out: list[dict[str, Any]] = []
        used_chars = 0

        for bi in prioritized:
            b = store.blocks[bi]
            entry_text = (b.text or "").strip()
            if used_chars > 0 and used_chars + len(entry_text) + 2 > max_chars:
                if max_chars - used_chars < 24:
                    break
                continue
            used_chars += len(entry_text) + 2

            quote_spans: list[dict[str, Any]] = []
            if include_raw_quotes and redact_span_text is not None:
                quote_budget_left = min(max_chars - used_chars, per_block_quote_cap)
                for sid in b.spans:
                    if sid in suppressed_st_sids:
                        continue
                    si = span_id_to_idx.get(sid)
                    if si is None or si >= len(eff_sp_mask) or eff_sp_mask[si] <= 0:
                        continue
                    sp = store.spans[si]
                    if sp.role != "user":
                        continue
                    qtxt = (redact_span_text(sp) or "").strip()
                    if not qtxt or _FORGET_DIRECTIVE_GUARD_RE.search(qtxt):
                        continue
                    if quote_budget_left < 24:
                        break
                    snippet = (
                        qtxt
                        if len(qtxt) <= quote_budget_left
                        else (qtxt[: max(0, quote_budget_left - 1)].rstrip() + "…")
                    )
                    quote_spans.append(
                        {
                            "span_id": sp.span_id,
                            "speaker": sp.speaker,
                            "timestamp": sp.timestamp,
                            "full_text": snippet,
                        }
                    )
                    used_chars += len(snippet) + 2
                    quote_budget_left -= len(snippet) + 2

            standing_out.append(
                {
                    "global_id": b.global_id,
                    "session_id": b.session_id,
                    "text": entry_text,
                    "timestamp": b.timestamp,
                    "facets": list(b.facets),
                    "spans": quote_spans,
                    "pinned_standing": True,
                }
            )
            if used_chars >= max_chars:
                break

        return standing_out

    def _collect_forget_tombstones_locked(
        self,
        *,
        query: str,
        as_of_ep: float | None,
        scope_index: Mapping[str, Mapping[str, Any]] | None,
        req_scope: str | None,
        max_tombstones: int = 2,
    ) -> list[dict[str, Any]]:
        """On-demand third-person `[FORGET]` tombstones when query targets a sealed forget directive (0 raw span leak)."""
        if not query.strip() or max_tombstones <= 0:
            return []
        store = self.runtime.store
        forget_bis = [bi for bi, b in enumerate(store.blocks) if b.forgets]
        if not forget_bis:
            return []

        ro = self.runtime.readout()
        id_to_bi = {b.global_id: idx for idx, b in enumerate(store.blocks)}
        core_q, opt_probes = dewrap_query(query.strip())
        probes = [core_q] + [p.strip() for p in opt_probes if p and p.strip()]
        probe_toks_list = [_tombstone_content_keys(p) for p in probes]
        probe_isos: list[np.ndarray | None] = [None] * len(probes)
        if len(ro.v_sbs) == len(store.blocks) and len(ro.v_sbs_iso) == len(store.blocks):
            q_vecs = self.encode_fn(probes)
            for idx_p, q_vec in enumerate(q_vecs):
                if q_vec.shape[0] == ro.corpus_mean_vec.shape[1]:
                    q_c = q_vec - ro.corpus_mean_vec[0]
                    probe_isos[idx_p] = (
                        q_c / (float(np.linalg.norm(q_c)) + 1e-12)
                    ).astype(np.float32)
                else:
                    probe_isos[idx_p] = q_vec

        scored: list[tuple[float, int, Any]] = []
        for bi in forget_bis:
            b = store.blocks[bi]
            if as_of_ep is not None:
                b_ep = _parse_iso_epoch(b.timestamp)
                if b_ep is not None and b_ep > as_of_ep + 1e-6:
                    continue
            if req_scope is not None and scope_index is not None:
                cand_sids = list(b.spans)
                for tid in b.forgets:
                    tb = store.block_by_id.get(tid)
                    if tb is not None:
                        cand_sids.extend(tb.spans)
                if cand_sids and not any(
                    match_scope((scope_index.get(sid) or {}).get("sc", ""), (req_scope,))
                    for sid in cand_sids
                ):
                    continue

            # Match against compiled summary vectors/tokens ONLY (never read or output sealed spans)
            match_bis = [bi]
            for tid in b.forgets:
                tbi = id_to_bi.get(tid)
                if tbi is not None:
                    match_bis.append(tbi)

            cand_toks: set[str] = set()
            for mbi in match_bis:
                mb = store.blocks[mbi]
                cand_toks.update(_tombstone_content_keys(mb.text or ""))

            best_probe_sc = -1.0
            for idx_p, (p_toks, p_iso) in enumerate(
                zip(probe_toks_list, probe_isos, strict=True)
            ):
                max_iso = -1.0
                if p_iso is not None:
                    for mbi in match_bis:
                        if mbi < len(ro.v_sbs_iso):
                            max_iso = max(max_iso, float(np.dot(ro.v_sbs_iso[mbi], p_iso)))
                overlap = p_toks & cand_toks
                rare_hit = any(len(t) >= 4 for t in overlap)
                is_opt = idx_p > 0
                iso_hi = 0.46 if is_opt else 0.42
                iso_ov2 = 0.24 if is_opt else 0.15
                iso_rare = 0.36 if is_opt else 0.30
                if (
                    (max_iso >= iso_hi)
                    or (len(overlap) >= 2 and max_iso >= iso_ov2)
                    or (rare_hit and max_iso >= iso_rare)
                ):
                    sc = max(0.0, max_iso) + 0.12 * len(overlap)
                    if sc > best_probe_sc:
                        best_probe_sc = sc
            if best_probe_sc >= 0.0:
                scored.append((best_probe_sc, bi, b))

        scored.sort(key=lambda item: (-item[0], item[1]))
        out: list[dict[str, Any]] = []
        for _sc, _bi, b in scored[:max_tombstones]:
            directive = (b.text or "").strip()
            if not directive:
                directive = "The user explicitly asked to forget prior details on this topic."
            if not directive.startswith("[FORGET]"):
                directive = f"[FORGET] {directive}"
            out.append(
                {
                    "global_id": b.global_id,
                    "session_id": b.session_id,
                    "timestamp": b.timestamp,
                    "text": directive,
                    "target_ids": list(b.forgets),
                    "spans": [],
                }
            )
        return out

    def _build_macro_overview_locked(
        self,
        *,
        eff_sb_mask: np.ndarray,
        full_sb_vis: np.ndarray,
        as_of_raw: str | None,
        max_chars: int = DEFAULT_MACRO_OVERVIEW_MAX_CHARS,
        include_evolved_history: bool = False,
    ) -> dict[str, Any] | None:
        """Build a zero-LLM chronological ProjectTree + Stretch macro overview strictly within visible active SBs."""
        store = self.runtime.store
        ro = self.runtime.readout()
        id_to_bi = {b.global_id: idx for idx, b in enumerate(store.blocks)}

        vis_bis = [
            bi
            for bi, b in enumerate(store.blocks)
            if b.lifecycle == "active"
            and not b.forgets
            and bi < len(eff_sb_mask)
            and eff_sb_mask[bi] > 0
            and full_sb_vis[bi] > 0
        ]
        if not vis_bis:
            return None
        vis_ids = {store.blocks[bi].global_id for bi in vis_bis}

        pre_vecs = {
            store.blocks[bi].global_id: ro.v_sbs[bi]
            for bi in vis_bis
            if bi < len(ro.v_sbs)
        }
        effective_stretches: list[Any] = []
        stored_links: list[Any] = []
        try:
            from mr_mem_aml.truespan.stretch import SQLiteStretchStore

            live_built = build_stretches_from_store(store, as_of=as_of_raw)
            if self.sqlite_path.exists():
                s_repo = SQLiteStretchStore(self.sqlite_path)
                stored_st = s_repo.load_stretches(as_of=as_of_raw)
                stored_links = s_repo.load_stretch_links(as_of=as_of_raw)
                by_members = {frozenset(s.member_sb_ids): s for s in stored_st if s.member_sb_ids}
                effective_stretches = list(stored_st)
                for lb in live_built:
                    if lb.member_sb_ids and frozenset(lb.member_sb_ids) not in by_members:
                        effective_stretches.append(lb)
            else:
                effective_stretches = list(live_built)
        except Exception:
            log.debug("stretch overlay load failed during macro overview", exc_info=True)
            effective_stretches = []
            stored_links = []

        trees_out: list[dict[str, Any]] = []
        try:
            forest = build_emergent_project_trees(
                store,
                self.encode_fn,
                precomputed_sb_vecs=pre_vecs,
                stretches=effective_stretches or None,
                stretch_links=stored_links or None,
                as_of=as_of_raw,
            )
            for node in forest.trees[:12]:
                node_vis = [gid for gid in node.active_sb_ids if gid in vis_ids]
                if not node_vis:
                    continue
                trees_out.append(
                    {
                        "tree_id": node.tree_id,
                        "label": node.root_signature or ", ".join(node.root_anchors[:4]),
                        "sb_count": len(node_vis),
                        "start_ts": node.start_ts,
                        "end_ts": node.end_ts,
                        "member_ids": node_vis[:12],
                        "stretch_ids": list(node.stretch_ids),
                        "bridge_link_ids": list(node.bridge_link_ids),
                    }
                )
        except Exception:
            log.debug("build_emergent_project_trees failed during macro overview", exc_info=True)
            trees_out = []

        stretches_out: list[dict[str, Any]] = []
        try:
            for st_rec in effective_stretches:
                vis_members = [gid for gid in st_rec.member_sb_ids if gid in vis_ids]
                if len(vis_members) < 2:
                    continue
                chain_texts = [
                    store.block_by_id[gid].text
                    for gid in vis_members
                    if gid in store.block_by_id
                ]
                stretches_out.append(
                    {
                        "stretch_id": st_rec.stretch_id,
                        "session_ids": list(st_rec.session_ids),
                        "occurred_start": st_rec.occurred_start,
                        "occurred_end": st_rec.occurred_end,
                        "member_ids": vis_members,
                        "summary": st_rec.stretch_summary or " -> ".join(chain_texts[:4]),
                    }
                )
        except Exception:
            log.debug("build_stretches_from_store failed during macro overview", exc_info=True)
            stretches_out = []

        # Chronological active SB milestone timeline (strictly respecting visibility)
        def _sb_sort_key(bi: int) -> tuple[str, int]:
            blk = store.blocks[bi]
            return (str(blk.occurred_at_hint or blk.timestamp or ""), bi)

        timeline_out: list[dict[str, Any]] = []
        for bi in sorted(vis_bis, key=_sb_sort_key):
            blk = store.blocks[bi]
            active_updaters = [
                uid
                for uid in blk.updated_by
                if uid in id_to_bi and eff_sb_mask[id_to_bi[uid]] > 0
            ]
            if active_updaters and not include_evolved_history:
                continue
            evolved_from: list[str] = []
            if blk.updates:
                queue_anc = list(blk.updates)
                seen_anc: set[str] = {blk.global_id}
                while queue_anc:
                    anc_id = queue_anc.pop(0)
                    if anc_id in seen_anc or anc_id not in id_to_bi:
                        continue
                    seen_anc.add(anc_id)
                    abi = id_to_bi[anc_id]
                    if abi < len(eff_sb_mask) and eff_sb_mask[abi] > 0:
                        evolved_from.append(anc_id)
                        queue_anc.extend(store.blocks[abi].updates)
            ml_entry: dict[str, Any] = {
                "global_id": blk.global_id,
                "session_id": blk.session_id,
                "timestamp": blk.occurred_at_hint or blk.timestamp,
                "text": _format_bitemporal_text(blk.text, blk.timestamp, blk.occurred_at_hint),
            }
            if evolved_from:
                ml_entry["evolved_from"] = evolved_from
            if active_updaters:
                ml_entry["superseded_by"] = active_updaters
            timeline_out.append(ml_entry)

        lines: list[str] = ["[Macro Memory Overview (Chronological Skeleton)]"]
        used = len(lines[0])
        # Reserve >=70% of max_chars for full chronological timeline coverage (earliest -> latest)
        # so global summarization and event-ordering queries never truncate later sessions.
        aux_budget = max(400, int(max_chars * 0.30))
        if trees_out:
            hdr = "Topic / Project Trees:"
            lines.append(hdr)
            used += len(hdr) + 1
            for tr in trees_out[:8]:
                ts_r = f" ({tr['start_ts']}..{tr['end_ts']})" if tr["start_ts"] or tr["end_ts"] else ""
                row = f"- [{tr['tree_id']}]{ts_r} {tr['label']} ({tr['sb_count']} blocks)"
                if used + len(row) + 1 > aux_budget:
                    break
                lines.append(row)
                used += len(row) + 1

        if stretches_out and used < aux_budget - 80:
            hdr = "Evolution Stretches:"
            lines.append(hdr)
            used += len(hdr) + 1
            for sr in stretches_out[:12]:
                ts_r = f"[{sr['occurred_start']}..{sr['occurred_end']}] " if sr["occurred_start"] else ""
                row = f"- {ts_r}{sr['summary']}"
                if used + len(row) + 1 > aux_budget:
                    break
                lines.append(row)
                used += len(row) + 1

        if timeline_out and used < max_chars - 80:
            hdr = "Chronological Timeline Milestones:"
            lines.append(hdr)
            used += len(hdr) + 1
            rem_tl = max_chars - used
            # Estimate total timeline length; if over budget, compress per-row text & stride evenly
            # across the entire temporal span instead of dropping the tail.
            raw_rows: list[str] = []
            for ml in timeline_out:
                ts_s = f"[{ml['timestamp']}] " if ml["timestamp"] else ""
                sess_s = f"({ml['session_id']}) " if ml["session_id"] else ""
                sup_s = (
                    f"[{ml['global_id']}, superseded by {', '.join(ml['superseded_by'])}] "
                    if ml.get("superseded_by")
                    else ""
                )
                evo_s = (
                    f" (evolved from {', '.join(ml['evolved_from'])})"
                    if ml.get("evolved_from")
                    else ""
                )
                raw_rows.append(f"- {ts_s}{sess_s}{sup_s}{ml['text']}{evo_s}")
            total_tl_len = sum(len(r) + 1 for r in raw_rows)
            if total_tl_len <= rem_tl:
                for row in raw_rows:
                    lines.append(row)
                    used += len(row) + 1
            else:
                per_row_cap = max(64, (rem_tl // max(1, len(raw_rows))) - 2)
                if per_row_cap < 64:
                    step = max(1, len(raw_rows) // max(1, rem_tl // 68))
                    chosen = raw_rows[::step]
                    if chosen[-1] != raw_rows[-1]:
                        chosen.append(raw_rows[-1])
                else:
                    chosen = raw_rows
                for row in chosen:
                    r_trim = row if len(row) <= per_row_cap else (row[: per_row_cap - 1].rstrip() + "…")
                    if used + len(r_trim) + 1 > max_chars:
                        break
                    lines.append(r_trim)
                    used += len(r_trim) + 1

        return {
            "trees": trees_out,
            "stretches": stretches_out,
            "timeline": timeline_out,
            "rendered_text": "\n".join(lines),
        }

    def search(
        self,
        payload: Mapping[str, Any],
        *,
        enforced_read_tier: str | None = None,
        options: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """POST /v1/memory/search & MCP memory_search: whitened Null-Z, time-window replay, standing & macro overview."""
        if not isinstance(payload, Mapping):
            raise InvalidRequest("JSON object required")

        time_from_raw = payload.get("time_from")
        time_to_raw = payload.get("time_to")
        if time_from_raw is not None and not isinstance(time_from_raw, str):
            raise InvalidRequest("time_from must be an ISO-8601 string")
        if time_to_raw is not None and not isinstance(time_to_raw, str):
            raise InvalidRequest("time_to must be an ISO-8601 string")
        has_time_window = bool(
            (isinstance(time_from_raw, str) and time_from_raw.strip())
            or (isinstance(time_to_raw, str) and time_to_raw.strip())
        )
        time_from_ep: float | None = None
        time_to_ep: float | None = None
        try:
            if isinstance(time_from_raw, str) and time_from_raw.strip():
                raw_tf = time_from_raw.strip()
                if len(raw_tf) == 10 and raw_tf[4] == "-" and raw_tf[7] == "-":
                    raw_tf = raw_tf + "T00:00:00+00:00"
                time_from_ep = _parse_iso_epoch(raw_tf)
            if isinstance(time_to_raw, str) and time_to_raw.strip():
                raw_tt = time_to_raw.strip()
                if len(raw_tt) == 10 and raw_tt[4] == "-" and raw_tt[7] == "-":
                    raw_tt = raw_tt + "T23:59:59.999999+00:00"
                time_to_ep = _parse_iso_epoch(raw_tt)
        except ValueError as exc:
            raise InvalidRequest(f"Invalid time_from/time_to ISO-8601 timestamp: {exc}") from exc
        if time_from_ep is not None and time_to_ep is not None and time_from_ep > time_to_ep:
            raise InvalidRequest("time_from must be <= time_to")

        query_raw = payload.get("query")
        if query_raw is None and has_time_window:
            query = ""
        elif not isinstance(query_raw, str) or (not query_raw.strip() and not has_time_window):
            raise InvalidRequest("query must be a nonempty string")
        else:
            query = query_raw

        raw_options = options if options is not None else payload.get("options")
        if raw_options is not None:
            if isinstance(raw_options, (str, bytes)) or not isinstance(raw_options, Sequence):
                raise InvalidRequest("options must be a list of strings")
            clean_opts = [str(o).strip() for o in raw_options if isinstance(o, str) and o.strip()]
            if clean_opts and query.strip() and not dewrap_query(query)[1]:
                query = query.rstrip() + "\nOptions:\n" + "\n".join(f"- {o}" for o in clean_opts)

        core_q_for_routing, _ = dewrap_query(query.strip())
        is_temporal_evolution = bool(
            core_q_for_routing and _TEMPORAL_EVOLUTION_QUERY_RE.search(core_q_for_routing)
        )

        raw_scope = payload.get("scope")
        if raw_scope is not None and not isinstance(raw_scope, str):
            raise InvalidRequest("scope must be a string")
        req_scope = raw_scope.strip() if isinstance(raw_scope, str) and raw_scope.strip() else None

        filter_session_raw = payload.get("filter_session_id")
        if filter_session_raw is not None and not isinstance(filter_session_raw, str):
            raise InvalidRequest("filter_session_id must be a string")
        filter_session_id = (
            filter_session_raw.strip()
            if isinstance(filter_session_raw, str) and filter_session_raw.strip()
            else None
        )

        is_abstract_only = (enforced_read_tier == "abstract_only") or bool(
            payload.get("disallow_raw_spans", False)
        )
        raw_inc_spans = payload.get("include_spans", True)
        if not isinstance(raw_inc_spans, bool):
            raise InvalidRequest("include_spans must be a boolean")
        include_spans = (not is_abstract_only) and raw_inc_spans

        raw_inc_noop = payload.get("include_noop", False)
        if not isinstance(raw_inc_noop, bool):
            raise InvalidRequest("include_noop must be a boolean")
        if raw_inc_noop and not has_time_window:
            raise InvalidRequest("include_noop=True is only allowed when time_from or time_to is specified")
        include_noop = has_time_window and raw_inc_noop

        raw_inc_standing = payload.get("include_standing", True)
        if not isinstance(raw_inc_standing, bool):
            raise InvalidRequest("include_standing must be a boolean")
        standing_max_chars_raw = payload.get("standing_max_chars", DEFAULT_STANDING_MAX_CHARS)
        try:
            standing_max_chars = max(0, min(8000, int(standing_max_chars_raw)))
        except (TypeError, ValueError) as exc:
            raise InvalidRequest("standing_max_chars must be an integer") from exc
        if not raw_inc_standing:
            standing_max_chars = 0

        overview_mode = str(payload.get("overview_mode") or "auto").strip().lower()
        if overview_mode not in VALID_OVERVIEW_MODES:
            raise InvalidRequest(
                f"Unsupported overview_mode {overview_mode!r}; expected one of {sorted(VALID_OVERVIEW_MODES)}"
            )
        overview_max_chars_raw = payload.get("overview_max_chars", DEFAULT_MACRO_OVERVIEW_MAX_CHARS)
        try:
            overview_max_chars = max(256, min(24000, int(overview_max_chars_raw)))
        except (TypeError, ValueError) as exc:
            raise InvalidRequest("overview_max_chars must be an integer") from exc

        max_window_spans_raw = payload.get("max_window_spans", DEFAULT_TIME_WINDOW_MAX_SPANS)
        try:
            max_window_spans = max(1, min(1000, int(max_window_spans_raw)))
        except (TypeError, ValueError) as exc:
            raise InvalidRequest("max_window_spans must be an integer") from exc

        preset = str(payload.get("preset") or "v4.1_interactive").strip()
        if preset not in READOUT_PRESETS:
            raise ValueError(
                f"Unsupported preset {preset!r}; valid presets: {sorted(READOUT_PRESETS)}"
            )
        preset_cfg = dict(READOUT_PRESETS[preset])
        for opt_k in ("z_sig", "z_span_or", "z_dir_or", "dag_hop2_z", "stage_d_z", "raw_fallback_z", "sup_deref_z"):
            if payload.get(opt_k) is not None:
                preset_cfg[opt_k] = float(payload[opt_k])
        if is_temporal_evolution and payload.get("sup_deref_z") is None:
            preset_cfg["sup_deref_z"] = min(float(preset_cfg["sup_deref_z"]), 0.65)

        as_of_raw = payload.get("as_of")
        as_of_ep: float | None = None
        if as_of_raw is not None and str(as_of_raw).strip():
            as_of_ep = _parse_iso_epoch(str(as_of_raw))
        occurred_before_raw = payload.get("occurred_before")
        event_window_ep: float | None = as_of_ep
        if occurred_before_raw is not None and str(occurred_before_raw).strip():
            occ_ep = _parse_iso_epoch(str(occurred_before_raw))
            if occ_ep is not None:
                event_window_ep = occ_ep if event_window_ep is None else min(event_window_ep, occ_ep)
        replay_known_at_raw = payload.get("replay_known_at")
        replay_known_at_ep: float | None = None
        if replay_known_at_raw is not None and str(replay_known_at_raw).strip():
            replay_known_at_ep = _parse_iso_epoch(str(replay_known_at_raw))
        allow_tier_c_standing = bool(payload.get("allow_tier_c_standing", False))
        allow_fallback_argmax = bool(payload.get("allow_fallback_argmax", False))
        enable_surface3 = bool(payload.get("enable_surface3", False)) or (
            payload.get("s3_struct_min_seeds") is not None
        )
        enable_stage_d = bool(payload.get("enable_stage_d", False)) or (
            payload.get("stage_d_z") is not None
        )

        include_proposal_ctx = (not is_abstract_only) and bool(
            payload.get("include_proposal_context") or payload.get("include_frontier")
        )
        include_inspiration_piggyback = (
            (not is_abstract_only)
            and include_proposal_ctx
            and bool(payload.get("include_inspiration_piggyback", False))
        )
        req_user_id = str(payload.get("user_id") or "default").strip() or "default"
        req_session_id = str(payload.get("session_id") or "default").strip() or "default"
        req_profile = payload.get("compile_profile")
        if req_profile is not None and not isinstance(req_profile, str):
            raise ValueError("compile_profile must be a string")
        raw_decision_mode = payload.get("decision_mode")
        req_decision_mode: str | None = None
        if raw_decision_mode is not None:
            if not isinstance(raw_decision_mode, str):
                raise InvalidRequest("decision_mode must be a string")
            cand_dm = raw_decision_mode.strip().lower()
            if cand_dm:
                if cand_dm not in VALID_DECISION_MODES:
                    raise InvalidRequest(
                        f"Unsupported decision_mode {cand_dm!r}; expected one of {sorted(VALID_DECISION_MODES)}"
                    )
                req_decision_mode = cand_dm

        with self._state_lock:
            store = self.runtime.store
            if not store.blocks and not store.spans:
                empty_res: dict[str, Any] = {
                    "engine_mode": "truespan_v41",
                    "preset": preset,
                    "as_of": as_of_raw,
                    "abstained": bool(query.strip() and not has_time_window),
                    "summaries": [],
                    "spans": [],
                    "hot_tail_spans": [],
                    "conflict_pairs": [],
                    "data": [],
                }
                if is_abstract_only:
                    return project_search_abstract_only(empty_res)
                if include_proposal_ctx:
                    resolved_p = self._resolve_profile(
                        user_id=req_user_id, request_override=req_profile, scope=req_scope
                    )
                    pctx = self._build_turn_proposal_context_locked(
                        user_id=req_user_id,
                        session_id=req_session_id,
                        query=query.strip(),
                        resolved=resolved_p,
                        include_inspiration_piggyback=include_inspiration_piggyback,
                        as_of=str(as_of_raw) if as_of_raw is not None else None,
                    )
                    empty_res.update(
                        {
                            "open_frontier": pctx["open_frontier"],
                            "wakeup_candidates": pctx["wakeup_candidates"],
                            "canonical_facets": pctx["canonical_facets"],
                            "next_msg_idx": pctx["next_msg_idx"],
                            "body_piggyback_instruction": pctx["body_piggyback_instruction"],
                            "body_piggyback_static_prefix": pctx["body_piggyback_static_prefix"],
                            "body_piggyback_dynamic_tail": pctx["body_piggyback_dynamic_tail"],
                        }
                    )
                    if include_inspiration_piggyback:
                        empty_res["inspiration_piggyback"] = pctx.get("inspiration_piggyback")
                return empty_res

            ro = self.runtime.readout()
            active_sb_mask: np.ndarray | None = None
            visible_span_mask: np.ndarray | None = None
            sb_full_visible_mask: np.ndarray | None = None

            # Standard full-store /v1/memory/search operates at `known_at = now` over the full
            # ingested store (never pre-amputating Null-Z background statistics or causal graph
            # traversal on `as_of` / `occurred_before`). Only explicit offline watermark replay
            # (`replay_known_at`) masks pre-Null-Z visibility.
            if replay_known_at_ep is not None:
                sp_vis = np.ones(len(store.spans), dtype=np.float32)
                for idx, sp in enumerate(store.spans):
                    ep = _parse_iso_epoch(sp.timestamp)
                    if ep is not None and ep > replay_known_at_ep + 1e-6:
                        sp_vis[idx] = 0.0
                visible_span_mask = sp_vis

                sb_any = ro.active_sb_mask.copy()
                sb_full = ro.active_sb_mask.copy()
                for bi, b in enumerate(store.blocks):
                    if b.lifecycle != "active":
                        sb_any[bi] = 0.0
                        sb_full[bi] = 0.0
                        continue
                    sp_eps = [
                        ep
                        for sid in b.spans
                        if sid in store.span_by_id
                        and (ep := _parse_iso_epoch(store.span_by_id[sid].timestamp)) is not None
                    ]
                    if not sp_eps:
                        b_ep = _parse_iso_epoch(b.timestamp)
                        if b_ep is not None and b_ep > replay_known_at_ep + 1e-6:
                            sb_any[bi] = 0.0
                            sb_full[bi] = 0.0
                    else:
                        if min(sp_eps) > replay_known_at_ep + 1e-6:
                            sb_any[bi] = 0.0
                        if max(sp_eps) > replay_known_at_ep + 1e-6:
                            sb_full[bi] = 0.0
                active_sb_mask = sb_any
                sb_full_visible_mask = sb_full

            scope_index: Mapping[str, Mapping[str, Any]] | None = None
            if req_scope is not None:
                conn = self.repo._connect()
                try:
                    scope_index = self.repo.read_scope_index(conn)
                finally:
                    conn.close()
                sc_sp_vis = np.ones(len(store.spans), dtype=np.float32)
                for idx, sp in enumerate(store.spans):
                    rec_sc = (scope_index.get(sp.span_id) or {}).get("sc", "")
                    if not match_scope(rec_sc, (req_scope,)):
                        sc_sp_vis[idx] = 0.0
                visible_span_mask = (
                    sc_sp_vis if visible_span_mask is None else (visible_span_mask * sc_sp_vis)
                )

                sc_sb = ro.active_sb_mask.copy()
                for bi, b in enumerate(store.blocks):
                    if b.lifecycle != "active":
                        sc_sb[bi] = 0.0
                        continue
                    if not b.spans:
                        sc_sb[bi] = 0.0
                        continue
                    matched_any = any(
                        match_scope((scope_index.get(sid) or {}).get("sc", ""), (req_scope,))
                        for sid in b.spans
                    )
                    if not matched_any:
                        sc_sb[bi] = 0.0
                active_sb_mask = sc_sb if active_sb_mask is None else (active_sb_mask * sc_sb)
                sb_full_visible_mask = (
                    sc_sb if sb_full_visible_mask is None else (sb_full_visible_mask * sc_sb)
                )

            eff_sb_mask = ro.active_sb_mask if active_sb_mask is None else active_sb_mask
            eff_sp_mask = (
                ro.unsealed_span_mask
                if visible_span_mask is None
                else (ro.unsealed_span_mask * visible_span_mask)
            )
            eff_full_sb_vis = (
                eff_sb_mask
                if sb_full_visible_mask is None
                else (eff_sb_mask * sb_full_visible_mask)
            )
            n_active_vis = int(np.sum(eff_sb_mask > 0))

            retrieval_mode = "standard"
            time_window_meta: dict[str, Any] | None = None
            macro_overview: dict[str, Any] | None = None

            if has_time_window:
                # Episodic time-window replay: direct chronological readout of non-sealed spans
                # within [time_from, min(time_to, as_of)], immune to Null-Z starvation.
                # When include_noop=True, daily noop dialogue spans (is_sealed == 0) are included;
                # is_sealed == 1 forgotten spans remain strictly physically sealed.
                retrieval_mode = "time_window"
                eff_to_ep: float | None = time_to_ep
                if as_of_ep is not None:
                    eff_to_ep = as_of_ep if eff_to_ep is None else min(eff_to_ep, as_of_ep)

                if include_noop:
                    tw_sp_mask = np.array(
                        [0.0 if sp.span_id in store.sealed_span_ids else 1.0 for sp in store.spans],
                        dtype=np.float32,
                    )
                    if visible_span_mask is not None:
                        tw_sp_mask = tw_sp_mask * visible_span_mask
                else:
                    tw_sp_mask = eff_sp_mask

                matched_sp: list[tuple[float, int, int, int]] = []
                for si, sp in enumerate(store.spans):
                    if tw_sp_mask[si] <= 0:
                        continue
                    if filter_session_id is not None and sp.session_id != filter_session_id:
                        continue
                    sp_ep = _parse_iso_epoch(sp.timestamp)
                    if sp_ep is None:
                        continue
                    if time_from_ep is not None and sp_ep < time_from_ep - 1e-6:
                        continue
                    if eff_to_ep is not None and sp_ep > eff_to_ep + 1e-6:
                        continue
                    matched_sp.append((sp_ep, sp.msg_idx, sp.part_idx, si))
                matched_sp.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
                tw_truncated = len(matched_sp) > max_window_spans
                selected_span_indices = [item[3] for item in matched_sp[:max_window_spans]]
                selected_sp_id_set = {store.spans[si].span_id for si in selected_span_indices}

                visible_sb_indices = []
                for bi, b in enumerate(store.blocks):
                    if eff_sb_mask[bi] <= 0 or eff_full_sb_vis[bi] <= 0 or b.lifecycle != "active":
                        continue
                    if filter_session_id is not None and b.session_id != filter_session_id:
                        continue
                    if any(sid in selected_sp_id_set for sid in b.spans):
                        visible_sb_indices.append(bi)
                        continue
                    b_ep = _parse_iso_epoch(b.occurred_at_hint or b.timestamp)
                    if b_ep is not None:
                        in_lo = time_from_ep is None or b_ep >= time_from_ep - 1e-6
                        in_hi = eff_to_ep is None or b_ep <= eff_to_ep + 1e-6
                        if in_lo and in_hi:
                            visible_sb_indices.append(bi)

                z_scores = np.zeros(len(store.blocks), dtype=np.float32)
                conflict_notes = {}
                raw_fb_set = set()
                hot_tail_set: set[int] = set()
                raw_deref_sb_set = set(visible_sb_indices)
                standing_woken_set: set[int] = set()
                fallback_argmax_used = False
                res = {"conflict_pairs": []}
                time_window_meta = {
                    "time_from": time_from_raw,
                    "time_to": time_to_raw,
                    "filter_session_id": filter_session_id,
                    "include_noop": include_noop,
                    "matched_spans": len(matched_sp),
                    "returned_spans": len(selected_span_indices) if include_spans else 0,
                    "truncated": tw_truncated,
                }
            else:
                eff_s3_seeds = (
                    int(payload["s3_struct_min_seeds"])
                    if payload.get("s3_struct_min_seeds") is not None
                    else preset_cfg.get("s3_struct_min_seeds")
                )
                eff_stage_d_sibs = (
                    (self.runtime._cached_stage_d_siblings or None) if enable_stage_d else None
                )
                res = ro.retrieve_pure_mechanism(
                    query.strip(),
                    z_sig=preset_cfg["z_sig"],
                    z_span_or=preset_cfg["z_span_or"],
                    z_dir_or=preset_cfg["z_dir_or"],
                    sup_deref_z=preset_cfg["sup_deref_z"],
                    raw_fallback_z=preset_cfg["raw_fallback_z"],
                    dag_hop2_z=preset_cfg["dag_hop2_z"],
                    s3_struct_min_seeds=eff_s3_seeds,
                    stage_d_siblings=eff_stage_d_sibs,
                    stage_d_z=preset_cfg["stage_d_z"],
                    enable_surface3=enable_surface3,
                    allow_fallback_argmax=allow_fallback_argmax,
                    small_corpus_min_cos=float(payload.get("small_corpus_min_cos") or 0.50),
                    active_sb_mask=active_sb_mask,
                    visible_span_mask=visible_span_mask,
                    sb_full_visible_mask=sb_full_visible_mask,
                )

                z_scores = res.get("z_scores", np.zeros(0, dtype=np.float32))
                conflict_notes = dict(res.get("conflict_notes", {}))
                raw_fb_set = set(res.get("raw_fallback_span_indices", ()))
                hot_tail_set = set(res.get("hot_tail_span_indices", ()))
                standing_woken_set = set(res.get("standing_woken_sb_indices", ()))
                fallback_argmax_used = bool(res.get("fallback_argmax_used", False))
                visible_sb_indices = list(res["visible_note_sb_indices"])
                raw_deref_sb_set = set(res.get("raw_deref_sb_indices", visible_sb_indices))
                selected_span_indices = list(res["span_indices"])

                # Post-Null-Z event-window output projection (`as_of` / `occurred_before`):
                # Null-Z whitening & causal/update graph traversal ALREADY executed on the full
                # `known_at = now` store; project ONLY the target evidence output to `<= event_window_ep`.
                if event_window_ep is not None:
                    def _sb_in_event_window(bi_chk: int) -> bool:
                        blk_chk = store.blocks[bi_chk]
                        sp_eps_chk = [
                            ep_s
                            for sid_s in blk_chk.spans
                            if sid_s in store.span_by_id
                            and (ep_s := _parse_iso_epoch(store.span_by_id[sid_s].timestamp))
                            is not None
                        ]
                        if sp_eps_chk:
                            return max(sp_eps_chk) <= event_window_ep + 1e-6
                        b_ep_chk = _parse_iso_epoch(blk_chk.timestamp)
                        return b_ep_chk is None or b_ep_chk <= event_window_ep + 1e-6

                    def _sp_in_event_window(si_chk: int) -> bool:
                        sp_ep_chk = _parse_iso_epoch(store.spans[si_chk].timestamp)
                        return sp_ep_chk is None or sp_ep_chk <= event_window_ep + 1e-6

                    proj_sbs: set[int] = set()
                    proj_raw_deref_sbs: set[int] = set()
                    proj_spans: set[int] = {
                        si for si in selected_span_indices if _sp_in_event_window(si)
                    }
                    visited_back: set[int] = set()
                    back_queue: list[tuple[int, bool]] = []
                    for bi_v in visible_sb_indices:
                        is_hit_v = bi_v in raw_deref_sb_set
                        if _sb_in_event_window(bi_v):
                            proj_sbs.add(bi_v)
                            if is_hit_v:
                                proj_raw_deref_sbs.add(bi_v)
                        else:
                            back_queue.append((bi_v, is_hit_v))
                    while back_queue:
                        cur_b, cur_hit = back_queue.pop()
                        if cur_b in visited_back:
                            continue
                        visited_back.add(cur_b)
                        blk_cur = store.blocks[cur_b]
                        for prev_gid in blk_cur.updates:
                            prev_bi = ro.sb_id_to_idx.get(prev_gid)
                            if (
                                prev_bi is None
                                or eff_sb_mask[prev_bi] <= 0
                                or store.blocks[prev_bi].lifecycle != "active"
                            ):
                                continue
                            if _sb_in_event_window(prev_bi):
                                proj_sbs.add(prev_bi)
                                if cur_hit:
                                    proj_raw_deref_sbs.add(prev_bi)
                                    for si_p in ro.bound_sidxs_per_sb[prev_bi]:
                                        if eff_sp_mask[si_p] > 0 and _sp_in_event_window(si_p):
                                            proj_spans.add(si_p)
                            else:
                                back_queue.append((prev_bi, cur_hit))
                        for prev_gid in blk_cur.after:
                            prev_bi = ro.sb_id_to_idx.get(prev_gid)
                            if (
                                prev_bi is None
                                or eff_sb_mask[prev_bi] <= 0
                                or store.blocks[prev_bi].lifecycle != "active"
                            ):
                                continue
                            if _sb_in_event_window(prev_bi):
                                proj_sbs.add(prev_bi)
                            else:
                                back_queue.append((prev_bi, False))

                    visible_sb_indices = sorted(proj_sbs)
                    raw_deref_sb_set = proj_raw_deref_sbs
                    selected_span_indices = sorted(proj_spans)
                    hot_tail_set = {si for si in hot_tail_set if si in proj_spans}
                    raw_fb_set = {si for si in raw_fb_set if si in proj_spans}
                    standing_woken_set = {
                        bi for bi in standing_woken_set if _sb_in_event_window(bi)
                    }
                    vis_gids = {store.blocks[bi].global_id for bi in visible_sb_indices}
                    conflict_notes = {
                        bi: [p for p in peers if p in vis_gids]
                        for bi, peers in conflict_notes.items()
                        if bi in proj_sbs
                    }
                    conflict_notes = {bi: peers for bi, peers in conflict_notes.items() if peers}
                    res = dict(res)
                    res["conflict_pairs"] = [
                        (a, b)
                        for a, b in res.get("conflict_pairs", ())
                        if a in vis_gids and b in vis_gids
                    ]

            eff_standing_vis = eff_full_sb_vis
            if event_window_ep is not None:
                eff_standing_vis = eff_full_sb_vis.copy()
                for bi_st, blk_st in enumerate(store.blocks):
                    sp_eps_st = [
                        ep_s
                        for sid_s in blk_st.spans
                        if sid_s in store.span_by_id
                        and (ep_s := _parse_iso_epoch(store.span_by_id[sid_s].timestamp))
                        is not None
                    ]
                    if sp_eps_st and max(sp_eps_st) > event_window_ep + 1e-6:
                        eff_standing_vis[bi_st] = 0.0
                    elif not sp_eps_st:
                        b_ep_st = _parse_iso_epoch(blk_st.timestamp)
                        if b_ep_st is not None and b_ep_st > event_window_ep + 1e-6:
                            eff_standing_vis[bi_st] = 0.0

            if self.decision_filter is not None:
                df_cfg_pre = getattr(self.decision_filter, "config", None)
                eff_dec_mode_pre = req_decision_mode or (
                    getattr(df_cfg_pre, "mode", "always") if df_cfg_pre is not None else "always"
                )
            else:
                eff_dec_mode_pre = "off"
            eff_allow_tier_c = allow_tier_c_standing or (
                eff_dec_mode_pre != "off" and n_active_vis < 8
            )

            standing_blocks = self._collect_standing_blocks_locked(
                eff_sb_mask=eff_sb_mask,
                full_sb_vis=eff_standing_vis,
                eff_sp_mask=eff_sp_mask,
                max_chars=standing_max_chars,
                include_raw_quotes=include_spans,
                standing_woken_set=standing_woken_set,
                z_scores=z_scores,
                allow_tier_c_standing=eff_allow_tier_c,
            )
            forget_tombstones = (
                self._collect_forget_tombstones_locked(
                    query=query,
                    as_of_ep=as_of_ep,
                    scope_index=scope_index,
                    req_scope=req_scope,
                )
                if query.strip()
                else []
            )
            want_macro = (
                overview_mode == "always"
                or (
                    overview_mode == "auto"
                    and not has_time_window
                    and bool(core_q_for_routing)
                    and bool(_MACRO_OVERVIEW_QUERY_RE.search(core_q_for_routing))
                )
            )
            if want_macro:
                macro_overview = self._build_macro_overview_locked(
                    eff_sb_mask=eff_sb_mask,
                    full_sb_vis=eff_full_sb_vis,
                    as_of_raw=str(as_of_raw) if as_of_raw is not None else None,
                    max_chars=overview_max_chars,
                    include_evolved_history=is_temporal_evolution,
                )
                if macro_overview is not None and retrieval_mode == "standard":
                    retrieval_mode = "macro_overview"

            def _visible_asset_dicts_for_span(sid: str) -> list[dict[str, Any]]:
                if sid in store.sealed_span_ids:
                    return []
                si_chk = ro.span_id_to_idx.get(sid)
                if si_chk is None or si_chk >= len(eff_sp_mask) or eff_sp_mask[si_chk] <= 0:
                    return []
                return [
                    a.to_dict(abstract_only=False)
                    for a in store.span_assets.get(sid, ())
                    if not a.is_sealed
                ]

            summaries: list[dict[str, Any]] = []
            dag_neighbors: dict[str, set[str]] = {}
            top_asset_refs: list[dict[str, Any]] = []
            seen_top_assets: set[tuple[str, str, int]] = set()
            for bi in visible_sb_indices:
                b = store.blocks[bi]
                cf_peers = list(conflict_notes.get(bi, ()))
                nbs = set(b.updates) | set(b.updated_by) | set(b.after) | set(b.continued_by) | set(cf_peers)
                if nbs:
                    dag_neighbors[b.global_id] = nbs
                sb_assets: list[dict[str, Any]] = []
                for sid in b.spans:
                    for ad in _visible_asset_dicts_for_span(sid):
                        sb_assets.append(ad)
                        akey = (ad["span_id"], ad["sha256"], int(ad["asset_ord"]))
                        if akey not in seen_top_assets:
                            seen_top_assets.add(akey)
                            top_asset_refs.append(ad)
                sum_item: dict[str, Any] = {
                    "global_id": b.global_id,
                    "session_id": b.session_id,
                    "text": _format_bitemporal_text(b.text, b.timestamp, b.occurred_at_hint),
                    "timestamp": b.timestamp,
                    "occurred_at_hint": b.occurred_at_hint,
                    "facets": list(b.facets),
                    "spans": list(b.spans),
                    "raw_deref": bi in raw_deref_sb_set,
                    "context_only": bi not in raw_deref_sb_set,
                    "updates": list(b.updates),
                    "updated_by": list(b.updated_by),
                    "after": list(b.after),
                    "continued_by": list(b.continued_by),
                    "conflict_with": cf_peers,
                    "z_score": round(float(z_scores[bi]), 4) if bi < len(z_scores) else 0.0,
                }
                if sb_assets:
                    sum_item["asset_refs"] = sb_assets
                if bi in standing_woken_set:
                    sum_item["standing_semantic_hit"] = True
                summaries.append(sum_item)

            spans_out: list[dict[str, Any]] = []
            if include_spans:
                noop_sids_out = getattr(store, "noop_span_ids", set())
                suppressed_sids, redact_span_text = build_forget_safe_span_accessor(
                    store, build_colocated_span_redactor(store)
                )
                for si in selected_span_indices:
                    sp = store.spans[si]
                    if sp.span_id in suppressed_sids:
                        continue
                    sp_entry: dict[str, Any] = {
                        "span_id": sp.span_id,
                        "msg_id": sp.msg_id,
                        "msg_idx": sp.msg_idx,
                        "part_idx": sp.part_idx,
                        "session_id": sp.session_id,
                        "role": sp.role,
                        "speaker": sp.speaker,
                        "timestamp": sp.timestamp,
                        "kind": sp.kind,
                        "source_kind": sp.source_kind,
                        "full_text": redact_span_text(sp),
                        "raw_fallback": si in raw_fb_set,
                        "hot_tail": si in hot_tail_set,
                    }
                    sp_assets = _visible_asset_dicts_for_span(sp.span_id)
                    if sp_assets:
                        sp_entry["asset_refs"] = sp_assets
                        for ad in sp_assets:
                            akey = (ad["span_id"], ad["sha256"], int(ad["asset_ord"]))
                            if akey not in seen_top_assets:
                                seen_top_assets.add(akey)
                                top_asset_refs.append(ad)
                    if has_time_window and include_noop:
                        sp_entry["is_noop"] = sp.span_id in noop_sids_out
                    spans_out.append(sp_entry)

            conflict_pairs = [[a, b] for a, b in res.get("conflict_pairs", ())]
            pctx: dict[str, Any] | None = None
            if (not is_abstract_only) and include_proposal_ctx:
                resolved_p = self._resolve_profile(
                    user_id=req_user_id, request_override=req_profile, scope=req_scope
                )
                pctx = self._build_turn_proposal_context_locked(
                    user_id=req_user_id,
                    session_id=req_session_id,
                    query=query.strip(),
                    resolved=resolved_p,
                    include_inspiration_piggyback=include_inspiration_piggyback,
                    as_of=str(as_of_raw) if as_of_raw is not None else None,
                    query_sb_z_scores=z_scores if len(z_scores) == len(store.blocks) else None,
                    matched_sb_ids=[s["global_id"] for s in summaries],
                )

        # Run optional Gemini Decisions 1 sidecar filter OUTSIDE self._state_lock so outbound I/O never blocks /add or /search.
        # Skip decision pruning on explicit time-window replay. Standing blocks and macro overview are
        # included in the Decisions 1 evaluation view so implicit preference & overview queries survive,
        # while genuine abstentions cleanly clear macro_overview and non-tombstone data_items.
        abstained = False
        decision_meta: dict[str, Any] | None = None
        if (
            self.decision_filter is not None
            and not has_time_window
            and (summaries or spans_out or standing_blocks or macro_overview is not None)
        ):
            dec_res = self.decision_filter.filter_readout(
                query=query.strip(),
                summaries=summaries,
                spans=spans_out,
                conflict_pairs=conflict_pairs,
                dag_neighbors=dag_neighbors,
                fallback_argmax_used=fallback_argmax_used,
                active_block_count=n_active_vis,
                standing_blocks=standing_blocks if standing_blocks else None,
                has_semantic_standing_hits=bool(standing_woken_set),
                macro_overview_text=(
                    str(macro_overview.get("rendered_text") or "")
                    if macro_overview is not None
                    else None
                ),
                as_of=str(as_of_raw) if as_of_raw is not None else None,
                mode_override=req_decision_mode,
            )
            summaries = dec_res["summaries"]
            spans_out = dec_res["spans"]
            conflict_pairs = dec_res["conflict_pairs"]
            abstained = bool(dec_res["abstained"])
            decision_meta = dec_res["meta"]
            if abstained:
                macro_overview = None
                standing_blocks = []
                top_asset_refs = []
            elif top_asset_refs:
                kept_sids = {sp_d["span_id"] for sp_d in spans_out} | {
                    sid for s in summaries for sid in (s.get("spans") or ())
                }
                top_asset_refs = [ad for ad in top_asset_refs if ad["span_id"] in kept_sids]

        # Local deterministic Null-Z abstention when zero summaries, zero spans/hot-tail,
        # zero woken standing memories, and zero macro overview matched the query.
        if self.decision_filter is not None:
            df_cfg = getattr(self.decision_filter, "config", None)
            eff_dec_mode = req_decision_mode or (
                getattr(df_cfg, "mode", "always") if df_cfg is not None else "always"
            )
        else:
            eff_dec_mode = "off"
        if (
            not abstained
            and not has_time_window
            and bool(query.strip())
            and not summaries
            and not spans_out
            and not standing_woken_set
            and macro_overview is None
            and (eff_dec_mode == "off" or not standing_blocks)
        ):
            abstained = True
            standing_blocks = []
            top_asset_refs = []

        hot_tail_spans_out = (
            [sp_d for sp_d in spans_out if sp_d.get("hot_tail")]
            if (include_spans and not abstained)
            else []
        )

        data_items: list[dict[str, Any]] = []
        if not abstained:
            for sb_st in standing_blocks:
                quote_suffix = ""
                if sb_st.get("spans"):
                    quotes = " | ".join(
                        f"{qsp['speaker']}: {qsp['full_text']}" for qsp in sb_st["spans"]
                    )
                    quote_suffix = f" ({quotes})"
                data_items.append(
                    {
                        "id": f"standing:{sb_st['global_id']}",
                        "text": f"[STANDING] {sb_st['text']}{quote_suffix}",
                        "timestamp": sb_st["timestamp"],
                        "metadata": {
                            "kind": "standing",
                            "global_id": sb_st["global_id"],
                            "session_id": sb_st["session_id"],
                            "facets": sb_st["facets"],
                            "pinned_standing": True,
                        },
                    }
                )
        for ft in forget_tombstones:
            data_items.append(
                {
                    "id": f"forget:{ft['global_id']}",
                    "text": ft["text"],
                    "timestamp": ft["timestamp"],
                    "metadata": {
                        "kind": "forget_tombstone",
                        "global_id": ft["global_id"],
                        "target_ids": ft["target_ids"],
                    },
                }
            )
        if not abstained and macro_overview is not None and macro_overview.get("rendered_text"):
            data_items.append(
                {
                    "id": "macro:overview",
                    "text": macro_overview["rendered_text"],
                    "timestamp": "",
                    "metadata": {
                        "kind": "macro_overview",
                        "tree_count": len(macro_overview.get("trees") or ()),
                        "stretch_count": len(macro_overview.get("stretches") or ()),
                        "timeline_count": len(macro_overview.get("timeline") or ()),
                    },
                }
            )
        for s in summaries:
            cf_tag = (
                f" [CONFLICT_WITH: {', '.join(s['conflict_with'])}]"
                if s["conflict_with"]
                else ""
            )
            meta_d: dict[str, Any] = {
                "kind": "summary",
                "global_id": s["global_id"],
                "session_id": s["session_id"],
                "facets": s["facets"],
                "updates": s.get("updates", []),
                "updated_by": s.get("updated_by", []),
                "after": s.get("after", []),
                "continued_by": s.get("continued_by", []),
                "conflict_with": s["conflict_with"],
                "z_score": s["z_score"],
            }
            if s.get("occurred_at_hint"):
                meta_d["occurred_at_hint"] = s["occurred_at_hint"]
            if "decision_prob" in s:
                meta_d["decision_prob"] = s["decision_prob"]
            data_items.append(
                {
                    "id": f"sb:{s['global_id']}",
                    "text": f"{s['text']}{cf_tag}",
                    "timestamp": s["timestamp"],
                    "metadata": meta_d,
                }
            )
        if include_spans:
            for sp_d in spans_out:
                data_items.append(
                    {
                        "id": f"span:{sp_d['span_id']}",
                        "text": f"{sp_d['speaker']}: {sp_d['full_text']}",
                        "timestamp": sp_d["timestamp"],
                        "metadata": {
                            "kind": "span",
                            "span_id": sp_d["span_id"],
                            "session_id": sp_d["session_id"],
                            "role": sp_d["role"],
                            "source_kind": sp_d["source_kind"],
                            "raw_fallback": sp_d["raw_fallback"],
                            "hot_tail": bool(sp_d.get("hot_tail", False)),
                        },
                    }
                )

        result: dict[str, Any] = {
            "engine_mode": "truespan_v41",
            "retrieval_mode": retrieval_mode,
            "preset": preset,
            "as_of": as_of_raw,
            "abstained": abstained,
            "include_spans": include_spans,
            "summaries": summaries,
            "spans": spans_out,
            "hot_tail_spans": hot_tail_spans_out,
            "standing_blocks": standing_blocks,
            "forget_tombstones": forget_tombstones,
            "conflict_pairs": conflict_pairs,
            "data": data_items,
        }
        if top_asset_refs:
            result["asset_refs"] = top_asset_refs
        if time_window_meta is not None:
            result["time_window"] = time_window_meta
        if macro_overview is not None:
            result["macro_overview"] = macro_overview
        if decision_meta is not None:
            result["decision_filter"] = decision_meta
        if is_abstract_only:
            projected = project_search_abstract_only(result)
            projected["abstained"] = abstained
            projected["hot_tail_spans"] = []
            if decision_meta is not None:
                projected["decision_filter"] = decision_meta
            return projected
        if pctx is not None:
            result.update(
                {
                    "open_frontier": pctx["open_frontier"],
                    "wakeup_candidates": pctx["wakeup_candidates"],
                    "canonical_facets": pctx["canonical_facets"],
                    "next_msg_idx": pctx["next_msg_idx"],
                    "body_piggyback_instruction": pctx["body_piggyback_instruction"],
                    "body_piggyback_static_prefix": pctx["body_piggyback_static_prefix"],
                    "body_piggyback_dynamic_tail": pctx["body_piggyback_dynamic_tail"],
                }
            )
            if include_inspiration_piggyback:
                result["inspiration_piggyback"] = pctx.get("inspiration_piggyback")
        return result

    def purge(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """POST /v1/memory/purge & /admin/purge: fine-grained physical cascade deletion & zeroing."""
        if not isinstance(payload, Mapping):
            raise InvalidRequest("JSON object required")
        uid = extract_tenant_id(payload, tenant_isolation="per_user")
        with self._compile_lock, self._state_lock:
            res = purge_truespan_store(
                self.repo,
                self.runtime,
                user_id=uid,
                scope=payload.get("scope"),
                session_id=payload.get("session_id"),
                msg_ids=payload.get("msg_ids"),
                span_ids=payload.get("span_ids"),
                strict_retract_contaminated_sb=bool(
                    payload.get("strict_retract_contaminated_sb", True)
                ),
                tenant_isolation=self.tenant_isolation,
            )
            self._invalidate_span_dedup_index_locked()
            return res

    @staticmethod
    def _enforce_inspiration_access(
        payload: Mapping[str, Any],
        *,
        enforced_read_tier: str | None = None,
    ) -> None:
        if enforced_read_tier == "abstract_only" or bool(payload.get("disallow_raw_spans", False)):
            raise ForbiddenRequest(
                "forbidden: abstract_only / disallow_raw_spans cannot access inspirations"
            )

    def reserve_inspiration(
        self,
        payload: Mapping[str, Any],
        *,
        enforced_read_tier: str | None = None,
    ) -> dict[str, Any]:
        """POST /v1/memory/inspirations/reserve: atomically lease 1 PENDING material for wake_id."""
        if not isinstance(payload, Mapping):
            raise InvalidRequest("JSON object required")
        self._enforce_inspiration_access(payload, enforced_read_tier=enforced_read_tier)
        wake_id = payload.get("wake_id")
        if not isinstance(wake_id, str) or not wake_id.strip():
            raise InvalidRequest("wake_id must be a nonempty string")
        raw_ttl = payload.get("lease_ttl_minutes", 30)
        if isinstance(raw_ttl, bool) or not isinstance(raw_ttl, int) or raw_ttl < 1:
            raise InvalidRequest("lease_ttl_minutes must be a positive integer")
        now_val = payload.get("now")
        as_of_raw = payload.get("as_of")
        as_of_str = str(as_of_raw).strip() if isinstance(as_of_raw, str) and as_of_raw.strip() else None
        with self._state_lock:
            insp_store = self.get_inspiration_store()
            mat = insp_store.reserve_next(
                wake_id.strip(),
                now=now_val,
                lease_ttl_minutes=raw_ttl,
                store=self.runtime.store,
                as_of=as_of_str,
            )
            return {
                "ok": True,
                "material": mat.to_dict() if mat is not None else None,
            }

    def consume_inspiration(
        self,
        payload: Mapping[str, Any],
        *,
        enforced_read_tier: str | None = None,
    ) -> dict[str, Any]:
        """POST /v1/memory/inspirations/consume: atomically revalidate H1 support and consume RESERVED lease."""
        if not isinstance(payload, Mapping):
            raise InvalidRequest("JSON object required")
        self._enforce_inspiration_access(payload, enforced_read_tier=enforced_read_tier)
        wake_id = payload.get("wake_id")
        if not isinstance(wake_id, str) or not wake_id.strip():
            raise InvalidRequest("wake_id must be a nonempty string")
        now_val = payload.get("now")
        as_of_raw = payload.get("as_of")
        as_of_str = str(as_of_raw).strip() if isinstance(as_of_raw, str) and as_of_raw.strip() else None
        verify_only = bool(payload.get("verify_only", False))
        with self._state_lock:
            insp_store = self.get_inspiration_store()
            detail = insp_store.consume_for_wake(
                wake_id.strip(),
                now=now_val,
                store=self.runtime.store,
                as_of=as_of_str,
                verify_only=verify_only,
                return_detail=True,
            )
            resp: dict[str, Any] = {
                "ok": True,
                "consumed": bool(detail["consumed"]),
                "valid": bool(detail.get("valid", detail["consumed"])),
                "invalidated_by_support": bool(detail["invalidated_by_support"]),
                "material_id": detail["material_id"],
                "status": detail["status"],
                "reason": detail["reason"],
            }
            if detail.get("rejected_material_id"):
                resp["rejected_material_id"] = detail["rejected_material_id"]
            return resp

    def release_inspiration(
        self,
        payload: Mapping[str, Any],
        *,
        enforced_read_tier: str | None = None,
    ) -> dict[str, Any]:
        """POST /v1/memory/inspirations/release: return RESERVED lease back to PENDING."""
        if not isinstance(payload, Mapping):
            raise InvalidRequest("JSON object required")
        self._enforce_inspiration_access(payload, enforced_read_tier=enforced_read_tier)
        wake_id = payload.get("wake_id")
        if not isinstance(wake_id, str) or not wake_id.strip():
            raise InvalidRequest("wake_id must be a nonempty string")
        with self._state_lock:
            insp_store = self.get_inspiration_store()
            mat_id = insp_store.release_for_wake(wake_id.strip())
            return {
                "ok": True,
                "material_id": mat_id,
            }

    def dismiss_inspiration(
        self,
        payload: Mapping[str, Any],
        *,
        enforced_read_tier: str | None = None,
    ) -> dict[str, Any]:
        """POST /v1/memory/inspirations/dismiss: dismiss PENDING/RESERVED/CONSUMED and record root sig."""
        if not isinstance(payload, Mapping):
            raise InvalidRequest("JSON object required")
        self._enforce_inspiration_access(payload, enforced_read_tier=enforced_read_tier)
        material_id = payload.get("material_id")
        if not isinstance(material_id, str) or not material_id.strip():
            raise InvalidRequest("material_id must be a nonempty string")
        raw_reason = payload.get("reason")
        reason = (
            raw_reason.strip()
            if isinstance(raw_reason, str) and raw_reason.strip()
            else "user_dismissed"
        )
        now_val = payload.get("now")
        with self._state_lock:
            insp_store = self.get_inspiration_store()
            res = settle_inspiration_feedback(
                insp_store,
                material_id.strip(),
                "DISMISSED",
                reason=reason,
                store=self.runtime.store,
                now=now_val,
            )
            dismissed = bool(res.get("found") and res.get("dismissed"))
            return {
                "ok": True,
                "dismissed": dismissed,
                "pair_sig": str(res["pair_sig"]) if dismissed and res.get("pair_sig") else None,
            }

    def _consolidate_phase1_unlocked(
        self,
        *,
        as_of: str,
        auto_wire: bool = False,
    ) -> dict[str, Any]:
        """Run deterministic Phase-1 Stage-D consolidation + WAL patch (caller holds `_sleep_lock`)."""
        from collections import defaultdict

        from mr_mem_aml.truespan.bitemporal_a4r import BitemporalA4RRuntime, BitemporalBlock
        from mr_mem_aml.truespan.runtime_modes import _normalize_iso_timestamp

        # Phase 1A: Brief read-only snapshot under _state_lock
        with self._state_lock:
            ro = self.runtime.readout() if self.runtime.store.blocks else None
            store_snap = _snapshot_truespan_store(self.runtime.store)
            last_cons_idx = int(self.runtime._last_consolidated_sb_idx)
            cached_vec_by_text: dict[str, np.ndarray] = {}
            if ro is not None and len(ro.v_sbs) == len(self.runtime.store.blocks):
                for bi, b in enumerate(self.runtime.store.blocks):
                    if b.text not in cached_vec_by_text:
                        cached_vec_by_text[b.text] = ro.v_sbs[bi].copy()

        # Phase 1B: Heavy BitemporalA4R trajectory computation outside _state_lock
        b_blocks: list[BitemporalBlock] = []
        off_diagonal_count = 0
        for b in store_snap.blocks:
            if b.lifecycle != "active":
                continue
            known_ts = _normalize_iso_timestamp(b.timestamp)
            if b.occurred_at_hint:
                occ_ts = _normalize_iso_timestamp(b.occurred_at_hint, fallback=known_ts)
                if occ_ts != known_ts:
                    off_diagonal_count += 1
            else:
                occ_ts = known_ts
            b_blocks.append(
                BitemporalBlock(
                    block_id=b.global_id,
                    text=b.text,
                    domain="work",
                    session_id=b.session_id,
                    raw_span_ids=tuple(b.spans),
                    occurred_start=occ_ts,
                    occurred_end=occ_ts,
                    known_at=known_ts,
                    explicit_after=tuple(b.after),
                    updates=tuple(b.updates),
                    forgets=tuple(b.forgets),
                    facets=tuple(b.facets),
                    standing=b.standing,
                )
            )

        mature_lines_ids: list[tuple[str, tuple[str, ...]]] = []
        if len(b_blocks) >= 2:
            def _cached_encode_matter(texts: list[str]) -> np.ndarray:
                if not texts:
                    return np.zeros((0, self.vector_dim), dtype=np.float32)
                missing = [t for t in texts if t not in cached_vec_by_text]
                if missing:
                    enc = self.encode_fn(missing)
                    for t, v in zip(missing, enc, strict=True):
                        cached_vec_by_text[t] = v
                return np.vstack([cached_vec_by_text[t] for t in texts]).astype(np.float32)

            rt_a4r = BitemporalA4RRuntime(encode_matter_fn=_cached_encode_matter)
            rt_a4r.add_blocks(b_blocks)
            snap_a4r = rt_a4r.snapshot_at(as_of)
            mature_lines_ids = [
                (ln.line_id, tuple(ln.block_ids)) for ln in snap_a4r.mature_lines
            ]

        # Phase 1C: Brief commit under _state_lock (facets + Stage D siblings + WAL patch)
        with self._state_lock:
            store = self.runtime.store
            facets_snapped = 0
            mutated_sb_ids: list[str] = []
            for b in store.blocks:
                if b.lifecycle != "active" or not b.facets:
                    continue
                new_fcs: list[str] = []
                changed_fc = False
                for fc in b.facets:
                    nf = self.runtime.normalize_facet_label(fc)
                    if nf != fc:
                        facets_snapped += 1
                        changed_fc = True
                    if nf and nf not in new_fcs:
                        new_fcs.append(nf)
                if changed_fc or new_fcs != b.facets:
                    b.facets = new_fcs
                    mutated_sb_ids.append(b.global_id)

            id_to_bi = {b.global_id: idx for idx, b in enumerate(store.blocks)}
            sibs: dict[int, set[int]] = defaultdict(set)
            uncovered_drift_pairs: list[dict[str, Any]] = []
            existing_edges = {
                tuple(sorted((b.global_id, r)))
                for b in store.blocks
                for r in (b.after + b.updates + b.forgets + b.contradicts)
            }
            seen_pairs = set(existing_edges)
            for line_id, block_ids in mature_lines_ids:
                live_block_ids = [
                    nid
                    for nid in block_ids
                    if nid in id_to_bi and store.blocks[id_to_bi[nid]].lifecycle == "active"
                ]
                bis = [id_to_bi[nid] for nid in live_block_ids]
                for bi in bis:
                    sibs[bi].update(bis)
                    sibs[bi].discard(bi)
                for idx_b in range(len(live_block_ids) - 1):
                    u_id, v_id = live_block_ids[idx_b], live_block_ids[idx_b + 1]
                    u_bi, v_bi = id_to_bi[u_id], id_to_bi[v_id]
                    if max(u_bi, v_bi) < last_cons_idx:
                        continue
                    bu, bv = store.blocks[u_bi], store.blocks[v_bi]
                    if bu.session_id == bv.session_id:
                        continue
                    key = tuple(sorted((u_id, v_id)))
                    if key not in seen_pairs:
                        seen_pairs.add(key)
                        uncovered_drift_pairs.append(
                            {
                                "earlier_id": u_id,
                                "earlier_session": bu.session_id,
                                "earlier_text": bu.text,
                                "later_id": v_id,
                                "later_session": bv.session_id,
                                "later_text": bv.text,
                                "line_id": line_id,
                            }
                        )
                        if (
                            auto_wire
                            and u_id not in bv.after
                            and u_id not in bv.updates
                        ):
                            bv.after.append(u_id)
                            if v_id not in bu.continued_by:
                                bu.continued_by.append(v_id)
                            if bv.global_id not in mutated_sb_ids:
                                mutated_sb_ids.append(bv.global_id)

            self.runtime._cached_stage_d_siblings = dict(sibs)
            prev_idx = self.runtime._last_consolidated_sb_idx
            self.runtime._last_consolidated_sb_idx = len(store.blocks)
            if self.runtime._readout_cache is not None and mutated_sb_ids:
                self.runtime._last_sync_telemetry = (
                    self.runtime._readout_cache.sync_incremental()
                )
            consol = {
                "consolidated_from_sb_idx": prev_idx,
                "consolidated_to_sb_idx": self.runtime._last_consolidated_sb_idx,
                "facets_snapped": facets_snapped,
                "off_diagonal_bitemporal_blocks": off_diagonal_count,
                "mature_lines": len(mature_lines_ids),
                "uncovered_cross_session_drift_pairs": uncovered_drift_pairs,
            }
            self.repo.save_sleep_patch(
                store,
                window_id="W_SLEEP_CONSOLIDATE",
                compile_profile=self.runtime.compile_profile or "companion",
                mutated_sb_ids=mutated_sb_ids,
                encode_fn=self.encode_fn,
                stage_d_siblings=self.runtime._cached_stage_d_siblings or None,
            )
            self.repo.save_runtime_state(
                self.runtime,
                sync_store=False,
                touched_sessions=(),
            )
            integrity = self.repo.verify_integrity()
            healthy = all(v == 0 for v in integrity.values())
            return {
                "status": "ok" if healthy else "degraded",
                "healthy": healthy,
                "engine_mode": "truespan_v41",
                "schema_version": SCHEMA_VERSION,
                "sqlite_path": str(self.sqlite_path),
                "integrity": integrity,
                "consolidation": consol,
                "store_stats": {
                    "spans": len(store.spans),
                    "blocks": len(store.blocks),
                    "active_blocks": sum(1 for b in store.blocks if b.lifecycle == "active"),
                    "sealed_spans": len(store.sealed_span_ids),
                    "noop_spans": len(store.noop_span_ids),
                },
            }

    def sleep(self, payload: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """POST /v1/memory/sleep & MCP memory_sleep: unlocked slow-path consolidation + optimistic revalidated WAL commit."""
        req = payload if isinstance(payload, Mapping) else {}
        explicit_as_of = req.get("as_of")
        as_of = str(explicit_as_of or "2099-12-31T23:59:59Z").strip()
        auto_wire = bool(req.get("auto_wire_high_conf_after", False))
        discover_insp = bool(req.get("discover_inspirations", False))
        insp_mode_raw = str(req.get("inspiration_mode") or "dream").strip().lower()
        if discover_insp and insp_mode_raw not in ("daydream", "dream"):
            raise InvalidRequest(
                f"Unsupported inspiration_mode {insp_mode_raw!r}; expected 'daydream' or 'dream'"
            )

        # Serialize overlapping sleep() jobs via _sleep_lock without blocking search() or add().
        with self._sleep_lock:
            from mr_mem_aml.truespan.defer_compile import drain_deferred_compile as _drain_deferred

            deferred_report = _drain_deferred(
                self,
                timeout=30.0,
                allow_deterministic_fallback=True,
            )
            body = self._consolidate_phase1_unlocked(as_of=as_of, auto_wire=auto_wire)
            body["deferred_compile"] = deferred_report

            # Phase 2: Unlocked inspiration discovery + optimistic live H1 commit
            if discover_insp:
                body["inspiration_report"] = self._run_incremental_inspiration_discovery_unlocked(
                    mode=insp_mode_raw,
                    as_of=(
                        str(explicit_as_of).strip()
                        if isinstance(explicit_as_of, str) and explicit_as_of.strip()
                        else None
                    ),
                    now=req.get("now"),
                )
            return body

    def sleep_prepare(self, payload: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """POST /v1/memory/sleep/prepare: agent-driven pull packet for sleep curation (0 LLM)."""
        from mr_mem_aml.truespan.sleep_protocol import sleep_prepare as _sleep_prepare

        return _sleep_prepare(self, payload)

    def sleep_commit(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """POST /v1/memory/sleep/commit: validate & commit agent-curated sleep decisions."""
        from mr_mem_aml.truespan.sleep_protocol import sleep_commit as _sleep_commit

        return _sleep_commit(self, payload)

    def _run_incremental_inspiration_discovery_unlocked(
        self,
        *,
        mode: str,
        as_of: str | None = None,
        now: Any = None,
    ) -> dict[str, Any]:
        """Watermark-gated sleep inspiration discovery with unlocked LLM I/O and optimistic H1 commit."""
        eff_now = now if now is not None else datetime.now(UTC)
        as_of_ep = _parse_iso_epoch(as_of)

        # Step 1: Brief read-only snapshot under _state_lock
        with self._state_lock:
            store_live = self.runtime.store
            insp_store = self.get_inspiration_store()
            active_sb_ids_snap = sorted(
                b.global_id for b in store_live.blocks if b.lifecycle == "active"
            )
            prev_watermark = insp_store.get_discovery_watermark_sb_ids()
            new_active_sbs = [gid for gid in active_sb_ids_snap if gid not in prev_watermark]
            prev_stretch_wm = insp_store.get_stretch_consolidation_watermark_sb_ids()
            need_stretch_consolidation = (
                self.sleep_llm_fn is not None
                and len(active_sb_ids_snap) >= 2
                and any(gid not in prev_stretch_wm for gid in active_sb_ids_snap)
            )
            if not new_active_sbs and not need_stretch_consolidation:
                revalidate_pending_inspirations(
                    insp_store,
                    store_live,
                    now=eff_now,
                    as_of=as_of,
                )
                pending_count = len(insp_store.list_materials(statuses=("PENDING",)))
                return {
                    "mode": mode,
                    "new_active_sbs": 0,
                    "discovered_materials": 0,
                    "pending_materials": pending_count,
                    "stale_support_dropped": 0,
                    "stale_stretches_dropped": 0,
                    "stretch_links_created": 0,
                    "stretch_pairs_rejected": 0,
                    "stretch_pairs_sent_to_llm": 0,
                    "stretch_llm_calls": 0,
                    "skipped_no_llm": 0,
                    "sleep_llm_configured": self.sleep_llm_fn is not None,
                    "sleep_llm_model": self.sleep_llm_model,
                }
            store_snap = _snapshot_truespan_store(store_live)
            pre_vecs: dict[str, np.ndarray] = {}
            if store_live.blocks:
                ro = self.runtime.readout()
                pre_vecs = {
                    b.global_id: ro.v_sbs[bi].copy()
                    for bi, b in enumerate(store_live.blocks)
                    if bi < len(ro.v_sbs)
                }

        # Step 2: Stretch extraction, link consolidation, ProjectTree discovery, and LLM calls unlocked
        from mr_mem_aml.truespan.stretch import (
            SQLiteStretchStore,
            build_stretches_from_store,
            consolidate_sleep_stretches,
            extract_stretch_cards,
            is_deterministic_fallback_card,
        )

        stretch_repo = SQLiteStretchStore(self.sqlite_path)
        stored_stretches = stretch_repo.load_stretches()
        stored_links = stretch_repo.load_stretch_links()
        stored_rejected_shas = stretch_repo.load_rejected_pair_shas()
        live_stored = [
            st
            for st in stored_stretches
            if st.member_sb_ids
            and all(
                _is_sb_live_canonical(mid, store_snap, as_of_ep=as_of_ep)[0]
                for mid in st.member_sb_ids
            )
        ]
        covered_shas = {st.stretch_sha256 for st in stored_stretches}
        covered_member_sets = {frozenset(st.member_sb_ids) for st in stored_stretches}

        built = [
            st
            for st in build_stretches_from_store(store_snap, as_of=as_of)
            if st.member_sb_ids
            and all(
                _is_sb_live_canonical(mid, store_snap, as_of_ep=as_of_ep)[0]
                for mid in st.member_sb_ids
            )
        ]
        fresh = [
            st
            for st in built
            if st.stretch_sha256 not in covered_shas
            and frozenset(st.member_sb_ids) not in covered_member_sets
        ]
        if fresh:
            from mr_mem_aml.truespan.sleep_protocol import _allocate_noncolliding_stretch_ids

            _allocate_noncolliding_stretch_ids(fresh, stored_stretches)
            if self.sleep_llm_fn is not None:
                try:
                    extract_stretch_cards(store_snap, fresh, llm_fn=self.sleep_llm_fn)
                except Exception as exc:  # noqa: BLE001 — fail-soft to deterministic cards
                    log.warning(
                        "sleep extract_stretch_cards LLM failed; falling back to deterministic: %s",
                        sanitize_log_text(str(exc), limit=200),
                    )
                    extract_stretch_cards(store_snap, fresh, llm_fn=None)
            else:
                extract_stretch_cards(store_snap, fresh, llm_fn=None)
        upgraded_fallback: list[Any] = []
        if self.sleep_llm_fn is not None:
            fb_candidates = [
                st for st in live_stored if st.is_closed and is_deterministic_fallback_card(st)
            ][:36]
            if fb_candidates:
                try:
                    extract_stretch_cards(store_snap, fb_candidates, llm_fn=self.sleep_llm_fn)
                    upgraded_fallback = [
                        st for st in fb_candidates if not is_deterministic_fallback_card(st)
                    ]
                except Exception as exc:  # noqa: BLE001 — fail-soft on legacy card upgrade
                    log.warning(
                        "sleep fallback-card re-extraction failed (fail-soft): %s",
                        sanitize_log_text(str(exc), limit=200),
                    )
        effective_stretches = [*live_stored, *fresh] if fresh else live_stored

        new_stretch_links = []
        new_rejected_pairs = []
        stretch_sent_to_llm = 0
        stretch_llm_calls = 0
        stretch_consol_ok = False
        effective_links = list(stored_links)
        if self.sleep_llm_fn is not None:
            if len(effective_stretches) >= 2:
                try:
                    consol_res = consolidate_sleep_stretches(
                        store_snap,
                        effective_stretches,
                        self.encode_fn,
                        llm_fn=self.sleep_llm_fn,
                        stretch_repo=None,
                        existing_links=stored_links,
                        rejected_pair_shas=stored_rejected_shas,
                    )
                    new_stretch_links = list(consol_res["new_links"])
                    new_rejected_pairs = list(consol_res["new_rejected"])
                    effective_links = list(consol_res["all_links"])
                    stretch_sent_to_llm = int(consol_res["sent_to_llm_pairs"])
                    stretch_llm_calls = int(consol_res["llm_calls"])
                    stretch_consol_ok = True
                except Exception as exc:  # noqa: BLE001 — fail-soft on sleep stretch consolidation
                    log.warning(
                        "sleep consolidate_sleep_stretches failed (fail-soft): %s",
                        sanitize_log_text(str(exc), limit=200),
                    )
            else:
                stretch_consol_ok = True

        project_forest = None
        if store_snap.blocks:
            project_forest = build_emergent_project_trees(
                store_snap,
                self.encode_fn,
                precomputed_sb_vecs=pre_vecs,
                stretches=effective_stretches,
                stretch_links=effective_links,
                as_of=as_of,
            )

        disc = discover_sleep_inspirations(
            store_snap,
            effective_stretches,
            inspiration_store=insp_store,
            stretch_links=effective_links,
            stretch_repo=stretch_repo,
            project_forest=project_forest,
            encode_fn=self.encode_fn,
            llm_fn=self.sleep_llm_fn,
            mode=mode.upper(),
            as_of=as_of,
            now=eff_now,
            revalidation_lock=self._state_lock,
            live_store_fn=lambda: self.runtime.store,
            skip_initial_revalidation=True,
        )

        # Step 3: Optimistic H1 revalidation for fresh stretches + stretch links + pending sweep + watermarks
        stale_stretches_dropped = 0
        validated_new_links = []
        validated_new_rejected = []
        with self._state_lock:
            live_store_now = self.runtime.store
            live_valid_stretch_ids: set[str] = set()
            live_valid_stretch_shas: set[str] = set()
            for st in live_stored:
                if st.member_sb_ids and all(
                    _is_sb_live_canonical(mid, live_store_now, as_of_ep=as_of_ep)[0]
                    for mid in st.member_sb_ids
                ):
                    live_valid_stretch_ids.add(st.stretch_id)
                    live_valid_stretch_shas.add(st.stretch_sha256)
            to_persist_stretches = [*fresh, *upgraded_fallback]
            if to_persist_stretches:
                validated_fresh = []
                for st in to_persist_stretches:
                    if st.member_sb_ids and all(
                        _is_sb_live_canonical(mid, live_store_now, as_of_ep=as_of_ep)[0]
                        for mid in st.member_sb_ids
                    ):
                        validated_fresh.append(st)
                        live_valid_stretch_ids.add(st.stretch_id)
                        live_valid_stretch_shas.add(st.stretch_sha256)
                    else:
                        stale_stretches_dropped += 1
                if validated_fresh:
                    stretch_repo.upsert_stretches(validated_fresh)
            validated_new_links = [
                lk
                for lk in new_stretch_links
                if lk.stretch_a_id in live_valid_stretch_ids
                and lk.stretch_b_id in live_valid_stretch_ids
            ]
            if validated_new_links:
                stretch_repo.upsert_stretch_links(validated_new_links)
            validated_new_rejected = [
                rp
                for rp in new_rejected_pairs
                if rp.stretch_a_sha256 in live_valid_stretch_shas
                and rp.stretch_b_sha256 in live_valid_stretch_shas
            ]
            if validated_new_rejected:
                stretch_repo.record_rejected_pairs(validated_new_rejected)
            revalidate_pending_inspirations(
                insp_store,
                live_store_now,
                now=eff_now,
                as_of=as_of,
            )
            if self.sleep_llm_fn is not None:
                insp_store.set_discovery_watermark_sb_ids(active_sb_ids_snap, now=eff_now)
                if stretch_consol_ok:
                    insp_store.set_stretch_consolidation_watermark_sb_ids(
                        active_sb_ids_snap, now=eff_now
                    )
            pending_count = len(insp_store.list_materials(statuses=("PENDING",)))

        funnel = disc.get("funnel") or {}
        return {
            "mode": mode,
            "new_active_sbs": len(new_active_sbs),
            "discovered_materials": len(disc["materials"]),
            "pending_materials": pending_count,
            "stale_support_dropped": int(funnel.get("stale_support_dropped", 0)),
            "stale_stretches_dropped": stale_stretches_dropped,
            "stretch_links_created": len(validated_new_links),
            "stretch_links_total": len(stored_links) + len(validated_new_links),
            "stretch_pairs_rejected": len(validated_new_rejected),
            "stretch_pairs_sent_to_llm": stretch_sent_to_llm,
            "stretch_llm_calls": stretch_llm_calls,
            "skipped_no_llm": int(funnel.get("skipped_no_llm", 0)),
            "sleep_llm_configured": self.sleep_llm_fn is not None,
            "sleep_llm_model": self.sleep_llm_model,
        }

    def health(self) -> dict[str, Any]:
        with self._state_lock:
            integrity = self.repo.verify_integrity()
            healthy = all(v == 0 for v in integrity.values())
            store = self.runtime.store
            prop_telem = self.proposal_telemetry()
            body: dict[str, Any] = {
                "status": "ok" if healthy else "degraded",
                "healthy": healthy,
                "engine_mode": "truespan_v41",
                "schema_version": SCHEMA_VERSION,
                "tenant_isolation": self.tenant_isolation,
                "sqlite_path": str(self.sqlite_path),
                "encoder_id": self.encoder_id,
                "vector_dim": self.vector_dim,
                "compiler_configured": self.compile_fn is not None,
                "compiler_model": self.compiler_model,
                "add_fallback_mode": self.add_fallback_mode,
                "span_dedup_enabled": self.span_dedup_enabled,
                "sleep_llm_configured": self.sleep_llm_fn is not None,
                "sleep_llm_model": self.sleep_llm_model,
                "startup_encode_calls": self.startup_encode_calls,
                "encode_calls_since_start": self._encode_calls,
                "compile_profile": self.default_compile_profile,
                "scope_compile_profiles": dict(self.scope_compile_profiles),
                "spans": len(store.spans),
                "blocks": len(store.blocks),
                "active_blocks": sum(1 for b in store.blocks if b.lifecycle == "active"),
                "integrity": integrity,
                "proposal_telemetry": prop_telem,
                "telemetry": {
                    "inline_proposal": build_inline_proposal_telemetry(prop_telem),
                },
                "decision": (
                    self.decision_filter.health()
                    if self.decision_filter is not None
                    else {"configured": False, "status": "disabled", "mode": "off"}
                ),
            }
            from mr_mem_aml.truespan.defer_compile import get_deferred_compile_status

            body["deferred_compile"] = get_deferred_compile_status(self)
            if self.audit is not None:
                body["audit"] = self.audit.health_summary()
            return body

    def close(self) -> None:
        self._closed = True
        q = getattr(self, "_deferred_compile_queue", None)
        if q is not None:
            q.close()
        with self._state_lock:
            if (
                self._dirty
                and self.sqlite_path.exists()
                and (self.runtime.store.spans or self.runtime.store.blocks)
            ):
                self.repo.save_runtime_state(self.runtime)
                self._dirty = False

    def session_search(
        self,
        payload: Mapping[str, Any],
        *,
        enforced_read_tier: str | None = None,
    ) -> dict[str, Any]:
        """POST /v1/memory/session_search & MCP memory_session_search: zero-LLM raw-span recall."""
        from mr_mem_aml.truespan.session_search import (
            execute_session_search,
            parse_session_search_params,
        )

        params = parse_session_search_params(payload, enforced_read_tier=enforced_read_tier)
        scope_index: Mapping[str, Mapping[str, Any]] | None = None
        with self._state_lock:
            if params.scope is not None:
                conn = self.repo._connect()
                try:
                    scope_index = self.repo.read_scope_index(conn)
                finally:
                    conn.close()
            return execute_session_search(
                self.runtime.store,
                payload,
                enforced_read_tier=enforced_read_tier,
                scope_index=scope_index,
            )

    def export_timeline(
        self,
        payload: Mapping[str, Any],
        *,
        enforced_read_tier: str | None = None,
    ) -> dict[str, Any]:
        """POST /v1/memory/export_timeline: zero-LLM, non-truncated read-only export of exact SBs,
        raw spans, Stretch cognitive arcs (4-slot cards), StretchLinks, and fused ProjectTrees."""
        if not isinstance(payload, Mapping):
            raise ValueError("JSON object required")
        user_id = str(payload.get("user_id") or "default").strip() or "default"
        raw_sb_ids = payload.get("sb_ids")
        if raw_sb_ids is not None and not isinstance(raw_sb_ids, (list, tuple)):
            raise ValueError("sb_ids must be a list of SB identifiers")
        req_sb_ids: list[str] = []
        seen_req: set[str] = set()
        for raw_gid in (raw_sb_ids or ()):
            gid = str(raw_gid or "").strip().upper()
            if gid and gid not in seen_req:
                seen_req.add(gid)
                req_sb_ids.append(gid)

        tree_id_filter = str(payload.get("tree_id") or "").strip() or None
        start_ts_raw = str(payload.get("start_ts") or "").strip() or None
        end_ts_raw = str(payload.get("end_ts") or "").strip() or None
        as_of_raw = str(payload.get("as_of") or "").strip() or None
        include_spans = bool(payload.get("include_spans", True))
        if enforced_read_tier == "abstract_only":
            include_spans = False
        include_stretches = bool(payload.get("include_stretches", True))
        include_project_tree = bool(payload.get("include_project_tree", True))
        try:
            expand_hops = max(0, min(2, int(payload.get("expand_hops", 1))))
        except (TypeError, ValueError) as exc:
            raise ValueError("expand_hops must be an integer 0..2") from exc
        try:
            max_blocks = max(1, min(2000, int(payload.get("max_blocks", 500))))
        except (TypeError, ValueError) as exc:
            raise ValueError("max_blocks must be an integer 1..2000") from exc

        from mr_mem_aml.redaction import scrub_egress_text
        from mr_mem_aml.truespan.bitemporal_a4r import parse_iso_utc
        from mr_mem_aml.truespan.stretch import SQLiteStretchStore, build_stretches_from_store

        as_of_ep = parse_iso_utc(as_of_raw).timestamp() if (as_of_raw and parse_iso_utc(as_of_raw)) else None
        start_ep = parse_iso_utc(start_ts_raw).timestamp() if (start_ts_raw and parse_iso_utc(start_ts_raw)) else None
        end_ep = parse_iso_utc(end_ts_raw).timestamp() if (end_ts_raw and parse_iso_utc(end_ts_raw)) else None

        def _sb_num(gid: str) -> int:
            return int(gid[1:]) if len(gid) >= 2 and gid[0] in ("N", "n") and gid[1:].isdigit() else 10**9

        def _ts_le_as_of(ts: str | None) -> bool:
            if as_of_ep is None or not ts:
                return True
            dt = parse_iso_utc(ts)
            return dt is None or dt.timestamp() <= as_of_ep + 1e-6

        with self._state_lock:
            store = self.runtime.store
            vis_by_id: dict[str, Any] = {}
            for blk in store.blocks:
                if (
                    blk.lifecycle != "active"
                    or blk.forgets
                    or _FORGET_DIRECTIVE_GUARD_RE.search(blk.text or "")
                ):
                    continue
                if as_of_ep is not None:
                    if blk.timestamp:
                        if not _ts_le_as_of(blk.timestamp):
                            continue
                    else:
                        if any(
                            store.span_by_id[s].timestamp
                            and not _ts_le_as_of(store.span_by_id[s].timestamp)
                            for s in blk.spans
                            if s in store.span_by_id
                        ):
                            continue
                vis_by_id[blk.global_id] = blk

            pre_vecs: dict[str, np.ndarray] = {}
            if vis_by_id and (include_project_tree or tree_id_filter):
                ro = self.runtime.readout()
                for bi, blk in enumerate(store.blocks):
                    if blk.global_id in vis_by_id and bi < len(ro.v_sbs):
                        pre_vecs[blk.global_id] = ro.v_sbs[bi]

            effective_stretches: list[Any] = []
            visible_links: list[Any] = []
            if vis_by_id and (include_stretches or include_project_tree or tree_id_filter or expand_hops > 0):
                live_built = build_stretches_from_store(store, as_of=as_of_raw)
                if self.sqlite_path.exists():
                    s_repo = SQLiteStretchStore(self.sqlite_path)
                    stored_st = s_repo.load_stretches(as_of=as_of_raw)
                    visible_links = [
                        lk
                        for lk in s_repo.load_stretch_links(as_of=as_of_raw)
                        if _ts_le_as_of(lk.derived_known_at)
                    ]
                    valid_stored = [
                        st
                        for st in stored_st
                        if st.member_sb_ids
                        and _ts_le_as_of(st.known_at)
                        and any(mid in vis_by_id for mid in st.member_sb_ids)
                    ]
                    by_members = {frozenset(s.member_sb_ids): s for s in valid_stored}
                    effective_stretches = list(valid_stored)
                    for lb in live_built:
                        if (
                            lb.member_sb_ids
                            and _ts_le_as_of(lb.known_at)
                            and frozenset(lb.member_sb_ids) not in by_members
                        ):
                            effective_stretches.append(lb)
                else:
                    effective_stretches = [
                        lb
                        for lb in live_built
                        if lb.member_sb_ids and _ts_le_as_of(lb.known_at)
                    ]

            forest = None
            if vis_by_id and (include_project_tree or tree_id_filter):
                forest = build_emergent_project_trees(
                    store,
                    self.encode_fn,
                    precomputed_sb_vecs=pre_vecs,
                    stretches=effective_stretches or None,
                    stretch_links=visible_links or None,
                    as_of=as_of_raw,
                )

            seed_ids: set[str] = set()
            has_explicit_seed = bool(req_sb_ids or tree_id_filter)
            for gid in req_sb_ids:
                if gid in vis_by_id:
                    seed_ids.add(gid)

            if tree_id_filter and forest is not None:
                def _find_node(nodes):
                    for n in nodes:
                        if n.tree_id == tree_id_filter:
                            return n
                        hit = _find_node(n.children)
                        if hit is not None:
                            return hit
                    return None

                matched_node = _find_node(forest.trees)
                if matched_node is not None:
                    for gid in matched_node.active_sb_ids:
                        if gid in vis_by_id:
                            seed_ids.add(gid)

            if has_explicit_seed:
                selected_ids = set(seed_ids)
                stretch_by_id = {st.stretch_id: st for st in effective_stretches}
                sb_to_stretches: dict[str, list[Any]] = {}
                for st in effective_stretches:
                    for mid in st.member_sb_ids:
                        sb_to_stretches.setdefault(mid, []).append(st)

                frontier = set(selected_ids)
                for _ in range(expand_hops):
                    nxt: set[str] = set()
                    for gid in frontier:
                        blk = vis_by_id.get(gid)
                        if blk is None:
                            continue
                        for nb in (
                            *blk.after,
                            *blk.continued_by,
                            *blk.updates,
                            *blk.updated_by,
                            *blk.contradicts,
                            *blk.contradicted_by,
                        ):
                            if nb in vis_by_id and nb not in selected_ids:
                                nxt.add(nb)
                        for st in sb_to_stretches.get(gid, ()):
                            for mid in (*st.member_sb_ids, *st.revises_sb_ids):
                                if mid in vis_by_id and mid not in selected_ids:
                                    nxt.add(mid)
                    selected_ids.update(nxt)
                    frontier = nxt

                if expand_hops >= 1 and visible_links and stretch_by_id:
                    touched_st_ids = {
                        st.stretch_id
                        for gid in selected_ids
                        for st in sb_to_stretches.get(gid, ())
                    }
                    for lk in visible_links:
                        if lk.link_kind != "CROSS_SESSION_BRIDGE":
                            continue
                        other_id = None
                        if lk.stretch_a_id in touched_st_ids and lk.stretch_b_id not in touched_st_ids:
                            other_id = lk.stretch_b_id
                        elif lk.stretch_b_id in touched_st_ids and lk.stretch_a_id not in touched_st_ids:
                            other_id = lk.stretch_a_id
                        if other_id and other_id in stretch_by_id:
                            for mid in stretch_by_id[other_id].member_sb_ids:
                                if mid in vis_by_id:
                                    selected_ids.add(mid)
            else:
                selected_ids = set(vis_by_id.keys())

            # Optional occurred_at window filter
            if start_ep is not None or end_ep is not None:
                windowed: set[str] = set()
                for gid in selected_ids:
                    blk = vis_by_id[gid]
                    occ_str = blk.occurred_at_hint or blk.timestamp
                    dt = parse_iso_utc(occ_str) if occ_str else None
                    if dt is None:
                        windowed.add(gid)
                        continue
                    ep = dt.timestamp()
                    if start_ep is not None and ep < start_ep:
                        continue
                    if end_ep is not None and ep > end_ep:
                        continue
                    windowed.add(gid)
                selected_ids = windowed

            ordered_gids = sorted(
                selected_ids,
                key=lambda g: (
                    str(vis_by_id[g].occurred_at_hint or vis_by_id[g].timestamp or ""),
                    _sb_num(g),
                ),
            )[:max_blocks]
            ordered_set = set(ordered_gids)

            redact_span_text = build_colocated_span_redactor(store) if include_spans else None
            sealed_sids = store.sealed_span_ids
            spans_by_out_id: dict[str, dict[str, Any]] = {}
            spans_out: list[dict[str, Any]] = []
            if include_spans and redact_span_text is not None:
                seen_span_ids: set[str] = set()
                for gid in ordered_gids:
                    blk = vis_by_id[gid]
                    for sid in blk.spans:
                        if sid in seen_span_ids or sid in sealed_sids or sid not in store.span_by_id:
                            continue
                        seen_span_ids.add(sid)
                        sp = store.span_by_id[sid]
                        if as_of_ep is not None and sp.timestamp and not _ts_le_as_of(sp.timestamp):
                            continue
                        redacted_txt = (redact_span_text(sp) or "").strip()
                        if not redacted_txt or _FORGET_DIRECTIVE_GUARD_RE.search(redacted_txt):
                            continue
                        clean_txt = scrub_egress_text(
                            redacted_txt,
                            trust_zone="cloud",
                            redact_credentials=True,
                            redact_pii=False,
                        )
                        sp_entry = {
                            "span_id": sp.span_id,
                            "msg_id": sp.msg_id,
                            "session_id": sp.session_id,
                            "role": sp.role,
                            "speaker": sp.speaker,
                            "timestamp": sp.timestamp,
                            "source_kind": sp.source_kind,
                            "full_text": clean_txt,
                        }
                        spans_by_out_id[sid] = sp_entry
                        spans_out.append(sp_entry)

            blocks_out: list[dict[str, Any]] = []
            for gid in ordered_gids:
                blk = vis_by_id[gid]
                visible_blk_spans = (
                    [sid for sid in blk.spans if sid in spans_by_out_id]
                    if include_spans
                    else [sid for sid in blk.spans if sid not in sealed_sids]
                )
                blocks_out.append(
                    {
                        "global_id": blk.global_id,
                        "session_id": blk.session_id,
                        "text": blk.text,
                        "timestamp": blk.timestamp,
                        "occurred_at_hint": blk.occurred_at_hint,
                        "standing": bool(blk.standing),
                        "facets": list(blk.facets),
                        "spans": visible_blk_spans,
                        "after": [x for x in blk.after if x in vis_by_id],
                        "updates": [x for x in blk.updates if x in vis_by_id],
                        "updated_by": [x for x in blk.updated_by if x in vis_by_id],
                        "contradicts": [x for x in blk.contradicts if x in vis_by_id],
                        "contradicted_by": [x for x in blk.contradicted_by if x in vis_by_id],
                        "is_seed": gid in seed_ids,
                    }
                )

            stretches_out: list[dict[str, Any]] = []
            selected_stretch_ids: set[str] = set()
            if include_stretches:
                rel_stretches = [
                    st
                    for st in effective_stretches
                    if any(mid in ordered_set for mid in st.member_sb_ids)
                ]
                rel_stretches.sort(
                    key=lambda s: (s.occurred_start or "", s.occurred_end or "", s.stretch_id)
                )
                for st in rel_stretches:
                    selected_stretch_ids.add(st.stretch_id)
                    stretches_out.append(
                        {
                            "stretch_id": st.stretch_id,
                            "head_sb_id": st.head_sb_id,
                            "tail_sb_id": st.tail_sb_id,
                            "member_sb_ids": [m for m in st.member_sb_ids if m in vis_by_id],
                            "revises_sb_ids": [m for m in st.revises_sb_ids if m in vis_by_id],
                            "session_ids": list(st.session_ids),
                            "is_closed": bool(st.is_closed),
                            "is_process_bearing": bool(st.is_process_bearing),
                            "stretch_summary": st.stretch_summary,
                            "arc_type": st.arc_type,
                            "operator_tags": list(st.operator_tags),
                            "slot_expectation": st.slot_expectation,
                            "slot_rupture": st.slot_rupture,
                            "slot_diagnosis": st.slot_diagnosis,
                            "slot_operator": st.slot_operator,
                            "occurred_start": st.occurred_start,
                            "occurred_end": st.occurred_end,
                            "known_at": st.known_at,
                        }
                    )

            links_out: list[dict[str, Any]] = []
            if include_stretches and selected_stretch_ids:
                for lk in visible_links:
                    if lk.stretch_a_id in selected_stretch_ids or lk.stretch_b_id in selected_stretch_ids:
                        links_out.append(
                            {
                                "link_id": lk.link_id,
                                "stretch_a_id": lk.stretch_a_id,
                                "stretch_b_id": lk.stretch_b_id,
                                "link_kind": lk.link_kind,
                                "confidence": round(float(lk.confidence), 4),
                                "slot_alignment": dict(lk.slot_alignment or {}),
                                "rationale": lk.rationale,
                                "derived_known_at": lk.derived_known_at,
                            }
                        )

            trees_out: list[dict[str, Any]] = []
            cross_tree_analogies_out: list[dict[str, Any]] = []
            if include_project_tree and forest is not None:
                matched_tids: set[str] = set()
                for node in forest.trees:
                    if tree_id_filter and node.tree_id != tree_id_filter and not any(
                        c.tree_id == tree_id_filter for c in node.children
                    ):
                        continue
                    if not has_explicit_seed or any(gid in ordered_set for gid in node.active_sb_ids):
                        matched_tids.add(node.tree_id)
                        trees_out.append(node.to_dict())
                for an in forest.cross_tree_analogies:
                    if not matched_tids or any(t in matched_tids for t in (*an["tree_a_ids"], *an["tree_b_ids"])):
                        cross_tree_analogies_out.append(an)

        return {
            "engine_mode": "truespan_v41",
            "user_id": user_id,
            "as_of": as_of_raw,
            "requested_sb_ids": req_sb_ids,
            "matched_seed_count": len(seed_ids),
            "blocks": blocks_out,
            "spans": spans_out,
            "stretches": stretches_out,
            "stretch_links": links_out,
            "project_trees": trees_out,
            "cross_tree_analogies": cross_tree_analogies_out,
            "read_tier": enforced_read_tier or "full",
        }

    def drain_deferred_compile(
        self,
        *,
        timeout: float = 30.0,
        allow_deterministic_fallback: bool = False,
    ) -> dict[str, Any]:
        """Wait for queued background deferred SB compilations and settle pending windows."""
        from mr_mem_aml.truespan.defer_compile import drain_deferred_compile as _drain_deferred

        return _drain_deferred(
            self,
            timeout=timeout,
            allow_deterministic_fallback=allow_deterministic_fallback,
        )
