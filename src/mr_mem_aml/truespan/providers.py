"""Embedding encoder and online/sleep LLM provider factories for TrueSpan v4.1+."""

from __future__ import annotations

import json
import logging
import os
import re
import threading
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from mr_mem_aml.truespan.compiler_backends import (
    build_compiler_backend,
    parse_gemini_model_and_thinking,
)
from mr_mem_aml.truespan.runtime_modes import local_ngram_encode
from mr_mem_aml.truespan.security import (
    parse_env_bool,
    sanitize_log_text,
    split_and_scrub_compiler_prompt,
)

log = logging.getLogger(__name__)


def _is_local_http_url(url: str) -> bool:
    """Return True when ``url`` points to a loopback or private container/LAN HTTP endpoint."""
    from urllib.parse import urlparse

    host = (urlparse(url).hostname or "").strip().lower()
    if host in {"127.0.0.1", "localhost", "::1", "host.docker.internal"}:
        return True
    return host.startswith(("172.", "10.", "192.168."))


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
