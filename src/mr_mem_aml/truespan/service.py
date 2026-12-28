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
from mr_mem_aml.truespan.compiler_backends import (
    build_compiler_backend,
    parse_gemini_model_and_thinking,
)
from mr_mem_aml.truespan.context_renderer import assemble_search_presentation
from mr_mem_aml.truespan.contract import (
    CompiledSB,
    ContractViolation,
    build_repair_prompt,
    extract_noop_span_ids,
    lint_sb_text,
    parse_and_lock_window,
)
from mr_mem_aml.truespan.decision_filter import (
    VALID_DECISION_MODES,
    GeminiDecisionFilter,
)
from mr_mem_aml.truespan.purge import purge_truespan_store
from mr_mem_aml.truespan.readout import (
    D3ReadoutRequest,
    execute_d3_readout,
    parse_iso_epoch,
    should_abstain_locally,
)
from mr_mem_aml.truespan.retrieval import dewrap_query
from mr_mem_aml.truespan.runtime_modes import local_ngram_encode
from mr_mem_aml.truespan.security import (
    AuditLedger,
    InvalidRequest,
    PrivacyPolicy,
    extract_tenant_id,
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
from mr_mem_aml.truespan.store import (
    SpanAssetRef,
    format_bitemporal_text,
    normalize_span_asset,
    snapshot_truespan_store,
)

log = logging.getLogger(__name__)
_UNSET_DECISION_FILTER: Any = object()

READOUT_PRESETS: dict[str, dict[str, Any]] = {
    "v4.1_benchmark": {
        "z_sig": 4.05,
        "z_span_or": 5.45,
        "z_dir_or": 4.80,
        "dag_hop2_z": 2.10,
        "stage_d_z": None,
        "sup_deref_z": 1.80,
        "raw_fallback_z": 5.30,
    },
    "v4.1_interactive": {
        "z_sig": 3.80,
        "z_span_or": 5.15,
        "z_dir_or": 4.55,
        "dag_hop2_z": 2.10,
        "stage_d_z": None,
        "sup_deref_z": 1.80,
        "raw_fallback_z": 5.30,
    },
}


DEFAULT_STANDING_MAX_CHARS: int = 1200
DEFAULT_MACRO_OVERVIEW_MAX_CHARS: int = 12000
DEFAULT_TIME_WINDOW_MAX_SPANS: int = 200
VALID_OVERVIEW_MODES: frozenset[str] = frozenset({"auto", "always", "off"})
VALID_ADD_FALLBACK_MODES: tuple[str, ...] = ("pending", "online_llm", "deterministic")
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
        return "online_llm" if allow else "pending"
    if explicit_compile_fn:
        return "online_llm"
    return "pending"

_format_bitemporal_text = format_bitemporal_text
_parse_iso_epoch = parse_iso_epoch
_snapshot_truespan_store = snapshot_truespan_store


def _utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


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
                except (urllib.error.URLError, TimeoutError, OSError, ValueError, RuntimeError) as exc:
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
    """Build a single sleep Phase 2 LLM callable via StatelessAPICompilerBackend / build_compiler_backend."""
    model_spec = (src.get(f"{prefix}MODEL") or "").strip()
    if not model_spec:
        return None, None

    raw_provider = (src.get(f"{prefix}PROVIDER") or "").strip().lower()
    base_url_raw = (src.get(f"{prefix}URL") or "").strip().rstrip("/")
    if raw_provider in {"agy_sub", "agy", "agy_cli"}:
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

    openai_aliases = {
        "openai",
        "openai_compatible",
        "deepseek",
        "dashscope",
        "openrouter",
        "siliconflow",
        "local",
    }
    if not raw_provider:
        provider = (
            "openai"
            if (base_url_raw or not model_spec.lower().startswith("gemini"))
            else "gemini"
        )
    elif raw_provider in openai_aliases or raw_provider == "gemini":
        provider = "gemini" if raw_provider == "gemini" else "openai"
    else:
        raise ValueError(f"Unsupported {prefix}PROVIDER: {raw_provider!r}")

    key_env_name = (src.get(f"{prefix}API_KEY_ENV") or "").strip()
    api_key = (src.get(f"{prefix}API_KEY") or "").strip() or (
        src.get(key_env_name, "").strip() if key_env_name else ""
    )
    if provider == "gemini" and not api_key:
        raise ValueError(
            f"{prefix}MODEL is set for gemini, but sleep LLM API key is missing "
            f"(set {prefix}API_KEY or {prefix}API_KEY_ENV)"
        )
    if provider == "openai":
        if not base_url_raw:
            raise ValueError(f"{prefix}URL is required for OpenAI-compatible sleep LLM provider")
        if not api_key and (key_env_name or not _is_local_http_url(base_url_raw)):
            raise ValueError(
                f"{prefix}MODEL is set, but sleep LLM API key is missing "
                f"(set {prefix}API_KEY or {prefix}API_KEY_ENV)"
            )

    from .compiler_backends import StatelessAPICompilerBackend

    backend = StatelessAPICompilerBackend(
        provider=provider,
        model_spec=model_spec,
        api_key=api_key,
        base_url=base_url_raw or None,
        thinking_level=(
            (src.get(f"{prefix}THINKING_LEVEL") or "").strip().upper()
            or (src.get("MR_MEM_TRUESPAN_SLEEP_THINKING_LEVEL") or "").strip().upper()
            or None
        ),
        scrub_egress=parse_env_bool(
            src.get("MR_MEM_TRUESPAN_SCRUB_EGRESS"),
            default=True,
            name="MR_MEM_TRUESPAN_SCRUB_EGRESS",
        ),
        redact_pii=parse_env_bool(
            src.get("MR_MEM_TRUESPAN_REDACT_PII"),
            default=True,
            name="MR_MEM_TRUESPAN_REDACT_PII",
        ),
        trust_zone=(
            (src.get(f"{prefix}TRUST_ZONE") or "").strip().lower()
            or (src.get("MR_MEM_TRUESPAN_SLEEP_LLM_TRUST_ZONE") or "").strip().lower()
            or (src.get("MR_MEM_COMPILER_TRUST_ZONE") or "").strip().lower()
            or None
        ),
        timeout=float(
            (src.get(f"{prefix}TIMEOUT") or src.get("MR_MEM_TRUESPAN_SLEEP_LLM_TIMEOUT") or "120").strip()
        ),
        temperature=float(
            (
                src.get(f"{prefix}TEMPERATURE")
                or src.get("MR_MEM_TRUESPAN_SLEEP_LLM_TEMPERATURE")
                or "0.0"
            ).strip()
        ),
        max_output_tokens=int(
            (
                src.get(f"{prefix}MAX_TOKENS")
                or src.get("MR_MEM_TRUESPAN_SLEEP_LLM_MAX_TOKENS")
                or "8192"
            ).strip()
        ),
        proxy_url=(
            (src.get("MR_MEM_TRUESPAN_PROXY_URL") or "").strip()
            or (src.get("HTTPS_PROXY") or "").strip()
            or (src.get("https_proxy") or "").strip()
            or None
        ),
        max_retries=0,
    )
    return backend, model_spec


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
    """Create a contract-valid atomic SB summary when running zero-key (zero destructive number rewriting)."""
    user_texts = [sp.full_text.strip() for sp in spans if sp.role == "user" and sp.full_text.strip()]
    base_texts = user_texts or [sp.full_text.strip() for sp in spans if sp.full_text.strip()]
    joined = "；".join(t.replace("\n", " ") for t in base_texts[:4])
    cleaned = re.sub(r"```[a-zA-Z0-9_+-]*\s*([\s\S]*?)\s*```", r" \1 ", joined).replace("```", " ")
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
        self._sidecar: Any | None = None
        self._deferred_compile_queue: Any | None = None
        self._in_flight_max_msg_idx: int = 0
        self._closed: bool = False
        self._span_dedup_index: dict[tuple[str, str, str], str] = {}
        self._span_dedup_index_sig: tuple[int, str, str] | None = None

    def _get_sidecar(self) -> Any:
        with self._state_lock:
            if self._sidecar is None:
                from mr_mem_aml.truespan.sidecar_coordinator import TrueSpanSidecarCoordinator

                self._sidecar = TrueSpanSidecarCoordinator(self)
            return self._sidecar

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

    def get_inspiration_store(self) -> Any:
        """Lazily initialize derived SQLite inspiration pool & negative ledger via sidecar."""
        return self._get_sidecar().get_inspiration_store()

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
            raw_top_ts = _normalize_timestamp_str(payload.get("timestamp"))
            top_tg = (
                bool(payload["time_given"]) and bool(raw_top_ts)
                if payload.get("time_given") is not None
                else bool(raw_top_ts)
            )
            single: dict[str, Any] = {
                "role": role,
                "content": content,
                "session_id": session_id,
                "timestamp": raw_top_ts if top_tg else "",
                "time_given": top_tg,
            }
            raw_top_spk = payload.get("speaker") or payload.get("name") or payload.get("author")
            if raw_top_spk and str(raw_top_spk).strip():
                single["speaker"] = str(raw_top_spk).strip()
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
            item_meta = item.get("meta") if isinstance(item.get("meta"), Mapping) else None
            raw_item_spk = (
                item.get("speaker")
                or item.get("name")
                or item.get("author")
                or (item_meta.get("speaker") if item_meta is not None else None)
                or (payload.get("speaker") if role == "user" else None)
            )
            default_role_spk = (
                "User"
                if role == "user"
                else ("Assistant" if role == "assistant" else role.capitalize())
            )
            norm_ts = _normalize_timestamp_str(item.get("timestamp"))
            item_tg = (
                bool(item["time_given"]) and bool(norm_ts)
                if item.get("time_given") is not None
                else bool(norm_ts)
            )
            msg_obj: dict[str, Any] = {
                "session_id": str(item.get("session_id") or session_id).strip() or session_id,
                "role": role,
                "speaker": str(raw_item_spk or default_role_spk).strip() or default_role_spk,
                "timestamp": norm_ts if item_tg else "",
                "time_given": item_tg,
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
        out_meta: dict[str, Any] | None = None,
    ) -> tuple[list[Span], list[CompiledSB], set[str], str, int]:
        """Run external LLM compiler retries strictly outside ``self._state_lock``."""
        eff_compiler_fn = compiler_fn if compiler_fn is not None else self.compile_fn
        assert eff_compiler_fn is not None
        prompt_text = str(prep["prompt"])
        last_err: Exception | None = None
        raw_out = ""
        compiled_sbs: list[CompiledSB] = []
        stop_msg_idx: int | None = None
        llm_calls = 0
        for attempt in range(3):
            if attempt == 0:
                call_prompt = prompt_text
            elif isinstance(last_err, ContractViolation):
                call_prompt = prompt_text + "\n\n" + build_repair_prompt(last_err.errors)
            else:
                call_prompt = (
                    prompt_text
                    + "\n\nCONTRACT VIOLATION — Fix strictly and output ONLY valid Forward SB JSON:\n"
                    + str(last_err)
                )
            llm_calls += 1
            raw_out = eff_compiler_fn(call_prompt)
            try:
                compiled_sbs, stop_msg_idx = parse_and_lock_window(
                    raw_out,
                    spans,
                    prior_step_ids=prep["all_visible_prior_ids"],
                    open_frontier_ids=prep["frontier_ids"],
                    pending_frontier_spans=prep.get("pending_spans", ()),
                    domain=eff_domain,
                    compile_profile=engine_profile,
                    atomic_truespan=True,
                    allow_final_retry_numeric_scrub=(attempt >= 1),
                )
                last_err = None
                break
            except (ValueError, ContractViolation) as exc:
                last_err = exc
        if last_err is not None:
            raise last_err
        consumed_spans = (
            [sp for sp in spans if sp.msg_idx <= stop_msg_idx]
            if stop_msg_idx is not None
            else list(spans)
        )
        noop_sids = extract_noop_span_ids(raw_out, consumed_spans)
        if out_meta is not None:
            out_meta["stop_msg_idx"] = stop_msg_idx
        return spans, compiled_sbs, noop_sids, raw_out, llm_calls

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
            selected_insp = self._get_sidecar().select_inspiration_piggyback_locked(
                query=query,
                matched_sb_ids=matched_sb_ids,
                query_sb_z_scores=query_sb_z_scores,
                as_of=as_of,
            )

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

    def _commit_compiled_window_locked(
        self, *,
        commit_spans: Sequence[Span], compiled_sbs: Sequence[CompiledSB],
        noop_span_ids: Sequence[str] | set[str], consumed_spans: Sequence[Span],
        carried_spans: Sequence[Span], prior_pending_spans: Sequence[Span],
        window_sha256: str, compile_profile: str, engine_profile: str, eff_domain: str,
        raw_compiler_response: str, sessions_in_batch: Sequence[str],
        window_id: str | None = None, compiler_llm_calls: int = 0,
        span_assets: Mapping[str, Sequence[SpanAssetRef]] | None = None,
        user_id: str = "default", session_id: str = "default", scope: str | None = None,
        facets: Sequence[str] = (), contradicts: Sequence[str] = (),
        occurred_at_hint: str | None = None, leave_all_pending: bool = False,
        register_new_spans: bool = False, replace_pending_job_sha: str | None = None,
    ) -> tuple[dict[str, Any], list[str]]:
        """Shared transactional commit for compiled windows (`add()` & `defer_compile.compile_deferred_job()`)."""
        if compiler_llm_calls > 0:
            self._proposal_telemetry["compiler_llm_calls"] += compiler_llm_calls
        for cb in compiled_sbs:
            if cb.facets:
                cb.facets = list(dict.fromkeys(nf for fc in cb.facets if (nf := self.runtime.normalize_facet_label(fc))))
        if compiled_sbs:
            self.runtime.resolve_orphan_self_forgets(list(compiled_sbs), list(consumed_spans))
        safe_raw_out = redact_secrets(raw_compiler_response)
        if self.privacy.ingest_mode == "strict_pii":
            safe_raw_out = redact_pii_text(safe_raw_out)

        commit_res = self.repo.commit_window(
            self.runtime.store, list(commit_spans), list(compiled_sbs),
            noop_span_ids=noop_span_ids, window_id=window_id, window_sha256=window_sha256,
            mode="dynamic", compile_profile=engine_profile, raw_compiler_response=safe_raw_out,
            max_cumulative_spans=None, encode_fn=self.encode_fn, span_assets=span_assets,
        )
        carried_span_ids = self.runtime.settle_compiled_spans(
            list(prior_pending_spans) + list(consumed_spans), list(carried_spans),
        )

        def _update_pending_jobs_conn(conn: Any, base_sha: str, drop_sha: str | None) -> None:
            from mr_mem_aml.truespan.defer_compile import (
                DeferredCompileJob,
                _read_pending_jobs_conn,
                _sha256_text,
                _utc_now_iso,
                _write_pending_jobs_conn,
            )

            cur_jobs = [j for j in _read_pending_jobs_conn(conn) if drop_sha is None or str(j.get("window_sha256") or "") != drop_sha]
            if carried_spans:
                pend_sids = tuple(carried_span_ids) if drop_sha is None else tuple(sp.span_id for sp in carried_spans)
                pend_sha = base_sha if leave_all_pending else _sha256_text(f"{base_sha}:carry:{','.join(pend_sids)}")
                pend_wid = str(commit_res["window_id"]) if leave_all_pending else f"W_CARRY_{pend_sha[:12]}"
                if not any(str(j.get("window_sha256") or "") == pend_sha for j in cur_jobs):
                    cur_jobs.append(DeferredCompileJob(
                        window_id=pend_wid, window_sha256=pend_sha, user_id=user_id, session_id=session_id,
                        scope=scope, compile_profile=compile_profile, engine_profile=engine_profile,
                        eff_domain=eff_domain, span_ids=pend_sids, facets=tuple(facets),
                        contradicts=tuple(contradicts), occurred_at_hint=occurred_at_hint, enqueued_at=_utc_now_iso(),
                    ).to_dict())
            _write_pending_jobs_conn(conn, cur_jobs)

        if register_new_spans and commit_spans:
            self._register_spans_in_dedup_index_locked(commit_spans)
            with self.repo.write_transaction() as scope_conn:
                s_idx = self.repo.read_scope_index(scope_conn)
                for sp in commit_spans:
                    s_idx[sp.span_id] = {"u": user_id, "sc": scope or ""}
                self.repo.write_scope_index(scope_conn, s_idx)
                if carried_spans:
                    _update_pending_jobs_conn(scope_conn, str(commit_res["window_sha256"]), None)
            self.runtime.next_msg_idx = max(self.runtime.next_msg_idx, max(sp.msg_idx for sp in commit_spans) + 1)
            for sp in commit_spans:
                self.runtime._session_last_msg_idx[sp.session_id] = max(
                    self.runtime._session_last_msg_idx.get(sp.session_id, 0), sp.msg_idx
                )
        self.repo.save_runtime_state(self.runtime, sync_store=False, touched_sessions=list(sessions_in_batch))
        if replace_pending_job_sha is not None:
            with self.repo.write_transaction() as conn:
                _update_pending_jobs_conn(conn, replace_pending_job_sha, replace_pending_job_sha)
        return commit_res, carried_span_ids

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
                                insp_settlement = self._get_sidecar().settle_turn_inspirations_locked(
                                    consumed_insp_ids, dismissed_insp_ids
                                )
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
                all_visible_prior_ids = {
                    b.global_id for b in self.runtime.store.blocks if b.lifecycle == "active"
                }

                stop_msg_idx: int | None = None
                leave_all_pending = False

                if isinstance(raw_compiler_override, str) and raw_compiler_override.strip():
                    compiler_used = "override"
                    admission_path = "override"
                    raw_out = raw_compiler_override
                    compiled_sbs, stop_msg_idx = parse_and_lock_window(
                        raw_out,
                        spans,
                        prior_step_ids=all_visible_prior_ids,
                        open_frontier_ids=frontier_ids_set,
                        pending_frontier_spans=pending_spans,
                        domain=eff_domain,
                        compile_profile=engine_profile,
                        allow_final_retry_numeric_scrub=True,
                    )
                    consumed_ovr = (
                        [sp for sp in spans if sp.msg_idx <= stop_msg_idx]
                        if stop_msg_idx is not None
                        else list(spans)
                    )
                    noop_sids = extract_noop_span_ids(raw_out, consumed_ovr)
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
                        if compiled_sbs:
                            if contradicts:
                                valid_contra = [
                                    cid
                                    for cid in contradicts
                                    if cid in all_visible_prior_ids
                                    and cid not in set(compiled_sbs[0].updates)
                                ]
                                if valid_contra:
                                    compiled_sbs[0].contradicts = list(
                                        dict.fromkeys([*compiled_sbs[0].contradicts, *valid_contra])
                                    )
                            if occurred_at_hint and not compiled_sbs[0].occurred_at_hint:
                                compiled_sbs[0].occurred_at_hint = occurred_at_hint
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
                        elif self.add_fallback_mode == "deterministic":
                            compiler_used = "deterministic"
                            compiled_sbs, noop_sids, raw_out = self._deterministic_compile_blocks(
                                spans,
                                session_id=session_id,
                                resolved_profile=resolved,
                                frontier_ids=(),
                                contradicts=contradicts,
                                occurred_at_hint=occurred_at_hint,
                                facets=facets,
                            )
                        else:
                            # Never pollute semantic_blocks with [deterministic] 220c fake SBs when no
                            # online LLM compiler runs; commit raw spans cleanly into pending_span_ids.
                            compiler_used = "pending_deferred"
                            compiled_sbs = []
                            noop_sids = []
                            raw_out = ""
                            leave_all_pending = True

            # Outbound LLM compilation runs completely outside self._state_lock.
            if need_online_llm:
                assert online_prep is not None
                online_meta: dict[str, Any] = {}
                try:
                    spans, compiled_sbs, noop_sids, raw_out, compiler_llm_calls = (
                        self._run_online_compiler_unlocked(
                            prep=online_prep,
                            spans=spans,
                            engine_profile=engine_profile,
                            eff_domain=eff_domain,
                            out_meta=online_meta,
                        )
                    )
                    stop_msg_idx = online_meta.get("stop_msg_idx")
                except Exception:
                    with self._state_lock:
                        self._in_flight_max_msg_idx = 0
                    raise

            with self._state_lock:
                self._in_flight_max_msg_idx = 0

                consumed_spans = (
                    []
                    if leave_all_pending
                    else (
                        [sp for sp in spans if sp.msg_idx <= stop_msg_idx]
                        if stop_msg_idx is not None
                        else list(spans)
                    )
                )
                carried_spans = (
                    list(spans)
                    if leave_all_pending
                    else (
                        [sp for sp in spans if sp.msg_idx > stop_msg_idx]
                        if stop_msg_idx is not None
                        else []
                    )
                )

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

                commit_res, carried_span_ids = self._commit_compiled_window_locked(
                    commit_spans=spans, compiled_sbs=compiled_sbs, noop_span_ids=noop_sids,
                    consumed_spans=consumed_spans, carried_spans=carried_spans,
                    prior_pending_spans=pending_spans, window_sha256=win_sha,
                    compile_profile=resolved.value, engine_profile=engine_profile, eff_domain=eff_domain,
                    raw_compiler_response=raw_out, sessions_in_batch=sessions_in_batch,
                    compiler_llm_calls=compiler_llm_calls, span_assets=span_assets_by_sid or None,
                    user_id=user_id, session_id=session_id, scope=scope, facets=facets,
                    contradicts=contradicts, occurred_at_hint=occurred_at_hint,
                    leave_all_pending=leave_all_pending, register_new_spans=bool(spans),
                )

                consumed_insp_ids, dismissed_insp_ids = self._extract_inspiration_settlement_ids(
                    inline_proposal, payload
                )
                insp_settlement: dict[str, Any] | None = None
                if consumed_insp_ids or dismissed_insp_ids:
                    insp_settlement = self._get_sidecar().settle_turn_inspirations_locked(
                        consumed_insp_ids, dismissed_insp_ids
                    )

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
                    "stop_msg_idx": stop_msg_idx,
                    "pending_span_ids": carried_span_ids,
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

    def _build_macro_overview_locked(
        self,
        *,
        eff_sb_mask: np.ndarray,
        full_sb_vis: np.ndarray,
        as_of_raw: str | None,
        max_chars: int = DEFAULT_MACRO_OVERVIEW_MAX_CHARS,
        include_evolved_history: bool = False,
    ) -> dict[str, Any] | None:
        return self._get_sidecar().build_macro_overview_locked(
            eff_sb_mask=eff_sb_mask,
            full_sb_vis=full_sb_vis,
            as_of_raw=as_of_raw,
            max_chars=max_chars,
            include_evolved_history=include_evolved_history,
            format_bitemporal_fn=_format_bitemporal_text,
        )

    @staticmethod
    def _attach_proposal_ctx(
        target: dict[str, Any], pctx: Mapping[str, Any], *, include_insp: bool
    ) -> None:
        for k in (
            "open_frontier", "wakeup_candidates", "canonical_facets", "next_msg_idx",
            "body_piggyback_instruction", "body_piggyback_static_prefix", "body_piggyback_dynamic_tail",
        ):
            target[k] = pctx[k]
        if include_insp:
            target["inspiration_piggyback"] = pctx.get("inspiration_piggyback")

    def search(
        self,
        payload: Mapping[str, Any],
        *,
        enforced_read_tier: str | None = None,
        options: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """POST /v1/memory/search & MCP memory_search: lock scheduler over D3 readout, optional decision filter & D4 renderer."""
        if not isinstance(payload, Mapping):
            raise InvalidRequest("JSON object required")

        def _bounded_int(key: str, default: int, lo: int, hi: int) -> int:
            try:
                return max(lo, min(hi, int(payload.get(key, default))))
            except (TypeError, ValueError) as exc:
                raise InvalidRequest(f"{key} must be an integer") from exc

        time_from_raw, time_to_raw = payload.get("time_from"), payload.get("time_to")
        if time_from_raw is not None and not isinstance(time_from_raw, str):
            raise InvalidRequest("time_from must be an ISO-8601 string")
        if time_to_raw is not None and not isinstance(time_to_raw, str):
            raise InvalidRequest("time_to must be an ISO-8601 string")
        has_time_window = bool((isinstance(time_from_raw, str) and time_from_raw.strip()) or (isinstance(time_to_raw, str) and time_to_raw.strip()))
        time_from_ep: float | None = None
        time_to_ep: float | None = None
        try:
            if isinstance(time_from_raw, str) and time_from_raw.strip():
                raw_tf = time_from_raw.strip()
                time_from_ep = _parse_iso_epoch(raw_tf + "T00:00:00+00:00" if (len(raw_tf) == 10 and raw_tf[4] == "-" and raw_tf[7] == "-") else raw_tf)
            if isinstance(time_to_raw, str) and time_to_raw.strip():
                raw_tt = time_to_raw.strip()
                time_to_ep = _parse_iso_epoch(raw_tt + "T23:59:59.999999+00:00" if (len(raw_tt) == 10 and raw_tt[4] == "-" and raw_tt[7] == "-") else raw_tt)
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

        raw_scope = payload.get("scope")
        if raw_scope is not None and not isinstance(raw_scope, str):
            raise InvalidRequest("scope must be a string")
        req_scope = raw_scope.strip() if isinstance(raw_scope, str) and raw_scope.strip() else None

        filter_session_raw = payload.get("filter_session_id")
        if filter_session_raw is not None and not isinstance(filter_session_raw, str):
            raise InvalidRequest("filter_session_id must be a string")
        filter_session_id = filter_session_raw.strip() if isinstance(filter_session_raw, str) and filter_session_raw.strip() else None

        is_abstract_only = (enforced_read_tier == "abstract_only") or bool(payload.get("disallow_raw_spans", False))
        for b_key, b_def in (("include_spans", True), ("include_noop", False), ("include_standing", True)):
            if not isinstance(payload.get(b_key, b_def), bool):
                raise InvalidRequest(f"{b_key} must be a boolean")
        include_spans = (not is_abstract_only) and bool(payload.get("include_spans", True))
        raw_inc_noop = bool(payload.get("include_noop", False))
        if raw_inc_noop and not has_time_window:
            raise InvalidRequest("include_noop=True is only allowed when time_from or time_to is specified")
        include_noop = has_time_window and raw_inc_noop
        standing_max_chars = _bounded_int("standing_max_chars", DEFAULT_STANDING_MAX_CHARS, 0, 8000) if payload.get("include_standing", True) else 0

        overview_mode = str(payload.get("overview_mode") or "off").strip().lower()
        if overview_mode not in VALID_OVERVIEW_MODES:
            raise InvalidRequest(f"Unsupported overview_mode {overview_mode!r}; expected one of {sorted(VALID_OVERVIEW_MODES)}")
        overview_max_chars = _bounded_int("overview_max_chars", DEFAULT_MACRO_OVERVIEW_MAX_CHARS, 256, 24000)
        max_window_spans = _bounded_int("max_window_spans", DEFAULT_TIME_WINDOW_MAX_SPANS, 1, 1000)

        preset = str(payload.get("preset") or "v4.1_interactive").strip()
        if preset not in READOUT_PRESETS:
            raise ValueError(f"Unsupported preset {preset!r}; valid presets: {sorted(READOUT_PRESETS)}")
        preset_cfg = dict(READOUT_PRESETS[preset])
        for opt_k in ("z_sig", "z_span_or", "z_dir_or", "dag_hop2_z", "stage_d_z", "raw_fallback_z", "sup_deref_z"):
            if payload.get(opt_k) is not None:
                preset_cfg[opt_k] = float(payload[opt_k])

        as_of_raw, occurred_before_raw = payload.get("as_of"), payload.get("occurred_before")
        cutoff_raw = occurred_before_raw if occurred_before_raw is not None else as_of_raw
        as_of_ep = _parse_iso_epoch(str(as_of_raw)) if (as_of_raw is not None and str(as_of_raw).strip()) else None
        event_window_ep = as_of_ep
        if occurred_before_raw is not None and str(occurred_before_raw).strip():
            occ_ep = _parse_iso_epoch(str(occurred_before_raw))
            if occ_ep is not None:
                event_window_ep = occ_ep if event_window_ep is None else min(event_window_ep, occ_ep)
        replay_raw = payload.get("replay_known_at")
        replay_known_at_ep = _parse_iso_epoch(str(replay_raw)) if (replay_raw is not None and str(replay_raw).strip()) else None
        enable_stage_d = bool(payload.get("enable_stage_d", False) or payload.get("include_stage_d", False) or (payload.get("stage_d_z") is not None))
        include_proposal_ctx = (not is_abstract_only) and bool(payload.get("include_proposal_context") or payload.get("include_frontier"))
        include_insp = (not is_abstract_only) and include_proposal_ctx and bool(payload.get("include_inspiration_piggyback", False))
        req_user_id = str(payload.get("user_id") or "default").strip() or "default"
        req_session_id = str(payload.get("session_id") or "default").strip() or "default"
        req_profile = payload.get("compile_profile")
        if req_profile is not None and not isinstance(req_profile, str):
            raise ValueError("compile_profile must be a string")

        req_decision_mode: str | None = None
        if (raw_dm := payload.get("decision_mode")) is not None:
            if not isinstance(raw_dm, str):
                raise InvalidRequest("decision_mode must be a string")
            if cand_dm := raw_dm.strip().lower():
                if cand_dm not in VALID_DECISION_MODES:
                    raise InvalidRequest(f"Unsupported decision_mode {cand_dm!r}; expected one of {sorted(VALID_DECISION_MODES)}")
                req_decision_mode = cand_dm
        eff_dec_mode = (
            req_decision_mode or getattr(getattr(self.decision_filter, "config", None), "mode", "always")
            if self.decision_filter is not None
            else "off"
        )
        defer_abstention = (self.decision_filter is not None) or (overview_mode != "off")

        with self._state_lock:
            store = self.runtime.store
            if not store.blocks and not store.spans:
                empty_res: dict[str, Any] = {
                    "engine_mode": "truespan_v41", "preset": preset, "as_of": as_of_raw,
                    "abstained": bool(query.strip() and not has_time_window),
                    "summaries": [], "spans": [], "hot_tail_spans": [], "conflict_pairs": [],
                    "rendered_context": "", "rendered_sections": {}, "data": [],
                }
                if is_abstract_only:
                    return project_search_abstract_only(empty_res)
                if include_proposal_ctx:
                    pctx = self._build_turn_proposal_context_locked(
                        user_id=req_user_id, session_id=req_session_id, query=query.strip(),
                        resolved=self._resolve_profile(user_id=req_user_id, request_override=req_profile, scope=req_scope),
                        include_inspiration_piggyback=include_insp, as_of=str(as_of_raw) if as_of_raw is not None else None,
                    )
                    self._attach_proposal_ctx(empty_res, pctx, include_insp=include_insp)
                return empty_res

            ro = self.runtime.readout()
            scope_index: Mapping[str, Mapping[str, Any]] | None = None
            if req_scope is not None:
                conn = self.repo._connect()
                try:
                    scope_index = self.repo.read_scope_index(conn)
                finally:
                    conn.close()

            bundle = execute_d3_readout(
                store, ro,
                D3ReadoutRequest(
                    query=query, preset_cfg=preset_cfg, include_spans=include_spans,
                    standing_max_chars=standing_max_chars,
                    allow_tier_c_standing=bool(payload.get("allow_tier_c_standing", True)),
                    allow_fallback_argmax=bool(payload.get("allow_fallback_argmax", False)),
                    small_corpus_min_cos=float(payload.get("small_corpus_min_cos") or 0.50),
                    req_scope=req_scope, filter_session_id=filter_session_id,
                    has_time_window=has_time_window, time_from_raw=time_from_raw, time_to_raw=time_to_raw,
                    time_from_ep=time_from_ep, time_to_ep=time_to_ep, include_noop=include_noop,
                    max_window_spans=max_window_spans, replay_known_at_ep=replay_known_at_ep,
                    event_window_ep=event_window_ep, effective_decision_mode=eff_dec_mode,
                    defer_abstention=defer_abstention,
                ),
                scope_index=scope_index,
                stage_d_siblings=((self.runtime._cached_stage_d_siblings or None) if enable_stage_d else None),
            )
            retrieval_mode = bundle.retrieval_mode
            macro_overview: dict[str, Any] | None = None
            if overview_mode in ("always", "auto"):
                ret_sess_cnt = len(
                    {s.get("session_id") for s in bundle.summaries if s.get("session_id")}
                )
                top1_z_val = (
                    float(np.max(bundle.z_scores[bundle.eff_sb_mask > 0]))
                    if (
                        len(bundle.z_scores) > 0
                        and len(bundle.eff_sb_mask) == len(bundle.z_scores)
                        and np.any(bundle.eff_sb_mask > 0)
                    )
                    else 0.0
                )
                if self._get_sidecar().should_build_macro_overview(
                    overview_mode=overview_mode,
                    has_time_window=has_time_window,
                    core_query=core_q_for_routing,
                    broad_multi_session=bundle.broad_multi_session,
                    active_session_count=bundle.active_session_count,
                    retrieved_session_count=ret_sess_cnt,
                    active_sb_count=bundle.n_active_vis,
                    top1_z=top1_z_val,
                    has_decision_filter=(self.decision_filter is not None),
                ):
                    macro_overview = self._build_macro_overview_locked(
                        eff_sb_mask=bundle.eff_sb_mask,
                        full_sb_vis=bundle.eff_full_sb_vis,
                        as_of_raw=str(cutoff_raw) if cutoff_raw is not None else None,
                        max_chars=overview_max_chars,
                        include_evolved_history=False,
                    )
                    if macro_overview is not None and retrieval_mode == "standard":
                        retrieval_mode = "macro_overview"

            pctx = (
                self._build_turn_proposal_context_locked(
                    user_id=req_user_id, session_id=req_session_id, query=query.strip(),
                    resolved=self._resolve_profile(user_id=req_user_id, request_override=req_profile, scope=req_scope),
                    include_inspiration_piggyback=include_insp, as_of=str(as_of_raw) if as_of_raw is not None else None,
                    query_sb_z_scores=(bundle.z_scores if len(bundle.z_scores) == len(store.blocks) else None),
                    matched_sb_ids=[s["global_id"] for s in bundle.summaries],
                )
                if ((not is_abstract_only) and include_proposal_ctx)
                else None
            )

        summaries, spans_out = bundle.summaries, bundle.spans
        standing_blocks, forget_tombstones = bundle.standing_blocks, bundle.forget_tombstones
        conflict_pairs, top_asset_refs, abstained = bundle.conflict_pairs, bundle.top_asset_refs, bundle.abstained
        decision_meta: dict[str, Any] | None = None

        if (
            self.decision_filter is not None and not has_time_window
            and (summaries or spans_out or standing_blocks or macro_overview is not None)
        ):
            dec_res = self.decision_filter.filter_readout(
                query=query.strip(), summaries=summaries, spans=spans_out, conflict_pairs=conflict_pairs,
                dag_neighbors=bundle.dag_neighbors, fallback_argmax_used=bundle.fallback_argmax_used,
                active_block_count=bundle.n_active_vis, standing_blocks=standing_blocks or None,
                has_semantic_standing_hits=bool(bundle.standing_woken_set),
                macro_overview_text=(str(macro_overview.get("rendered_text") or "") if macro_overview is not None else None),
                as_of=str(as_of_raw) if as_of_raw is not None else None, mode_override=req_decision_mode,
            )
            summaries, spans_out, conflict_pairs = dec_res["summaries"], dec_res["spans"], dec_res["conflict_pairs"]
            abstained, decision_meta = bool(dec_res["abstained"]), dec_res["meta"]
            if abstained:
                macro_overview, standing_blocks, top_asset_refs = None, [], []
            elif top_asset_refs:
                kept_sids = {sp_d["span_id"] for sp_d in spans_out} | {sid for s in summaries for sid in (s.get("spans") or ())}
                top_asset_refs = [ad for ad in top_asset_refs if ad["span_id"] in kept_sids]

        if defer_abstention and should_abstain_locally(
            already_abstained=abstained, has_time_window=has_time_window, query=query,
            summaries=summaries, spans=spans_out, standing_woken_set=bundle.standing_woken_set,
            standing_blocks=standing_blocks, has_macro_overview=(macro_overview is not None),
            effective_decision_mode=eff_dec_mode,
        ):
            abstained, standing_blocks, top_asset_refs = True, [], []

        pres = assemble_search_presentation(
            abstained=abstained, include_spans=include_spans, query=query, summaries=summaries,
            spans=spans_out, standing_blocks=standing_blocks, forget_tombstones=forget_tombstones,
            conflict_pairs=conflict_pairs, macro_overview=macro_overview,
            top_k=(int(payload["d4_top_k"]) if payload.get("d4_top_k") is not None else None),
        )
        result: dict[str, Any] = {
            "engine_mode": "truespan_v41", "retrieval_mode": retrieval_mode, "preset": preset,
            "as_of": as_of_raw, "abstained": abstained, "include_spans": include_spans,
            "summaries": summaries, "spans": spans_out, "hot_tail_spans": pres.hot_tail_spans,
            "standing_blocks": standing_blocks, "forget_tombstones": forget_tombstones,
            "conflict_pairs": conflict_pairs, "rendered_context": pres.rendered_context,
            "rendered_sections": pres.rendered_sections, "data": pres.data_items,
        }
        if top_asset_refs:
            result["asset_refs"] = top_asset_refs
        if bundle.time_window_meta is not None:
            result["time_window"] = bundle.time_window_meta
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
            self._attach_proposal_ctx(result, pctx, include_insp=include_insp)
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

    def reserve_inspiration(
        self,
        payload: Mapping[str, Any],
        *,
        enforced_read_tier: str | None = None,
    ) -> dict[str, Any]:
        return self._get_sidecar().reserve_inspiration(
            payload, enforced_read_tier=enforced_read_tier
        )

    def consume_inspiration(
        self,
        payload: Mapping[str, Any],
        *,
        enforced_read_tier: str | None = None,
    ) -> dict[str, Any]:
        return self._get_sidecar().consume_inspiration(
            payload, enforced_read_tier=enforced_read_tier
        )

    def release_inspiration(
        self,
        payload: Mapping[str, Any],
        *,
        enforced_read_tier: str | None = None,
    ) -> dict[str, Any]:
        return self._get_sidecar().release_inspiration(
            payload, enforced_read_tier=enforced_read_tier
        )

    def dismiss_inspiration(
        self,
        payload: Mapping[str, Any],
        *,
        enforced_read_tier: str | None = None,
    ) -> dict[str, Any]:
        return self._get_sidecar().dismiss_inspiration(
            payload, enforced_read_tier=enforced_read_tier
        )

    def _consolidate_phase1_unlocked(
        self,
        *,
        as_of: str,
        auto_wire: bool = False,
    ) -> dict[str, Any]:
        return self._get_sidecar().consolidate_phase1_unlocked(
            as_of=as_of,
            auto_wire=auto_wire,
            snapshot_store_fn=_snapshot_truespan_store,
        )

    def sleep(self, payload: Mapping[str, Any] | None = None) -> dict[str, Any]:
        return self._get_sidecar().sleep(
            payload,
            snapshot_store_fn=_snapshot_truespan_store,
            parse_iso_epoch_fn=_parse_iso_epoch,
        )

    def sleep_prepare(self, payload: Mapping[str, Any] | None = None) -> dict[str, Any]:
        return self._get_sidecar().sleep_prepare(payload)

    def sleep_commit(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self._get_sidecar().sleep_commit(payload)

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
        return self._get_sidecar().export_timeline(
            payload, enforced_read_tier=enforced_read_tier
        )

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
