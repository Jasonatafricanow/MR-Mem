#!/usr/bin/env python3
"""Offline zero-LLM vector recomputation CLI for TrueSpan SQLite stores.

Switches the embedding encoder (e.g. from Chinese `BAAI/bge-small-zh-v1.5` to multilingual
`BAAI/bge-m3` or `intfloat/multilingual-e5-large`) on an existing compiled SQLite store by
recomputing ONLY `embed_vectors` and `corpus_mean_f32` (`schema_meta`), with 0 LLM compilation
calls, then verifies all 5 SQLite integrity invariants == 0.

Usage:
  python scripts/reembed_truespan_sqlite.py \\
      --sqlite path/to/store.sqlite \\
      --out path/to/store_bge_m3.sqlite \\
      --encoder bge_onnx \\
      --model-path /path/to/bge-m3-onnx \\
      --encoder-id BAAI/bge-m3
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from mr_mem_aml.truespan.runtime_modes import local_ngram_encode
from mr_mem_aml.truespan.service import (
    _make_bge_onnx_encoder,
    _make_cloud_embedding_encoder,
    _make_fastembed_encoder,
)
from mr_mem_aml.truespan.storage_sqlite import SQLiteTrueSpanRepository


def main() -> int:
    ap = argparse.ArgumentParser(description="Offline zero-LLM TrueSpan SQLite vector re-embedder")
    ap.add_argument("--sqlite", required=True, help="Source TrueSpan SQLite database path")
    ap.add_argument(
        "--out",
        default=None,
        help="Destination SQLite path (copies source first; omit with --in-place to mutate source)",
    )
    ap.add_argument(
        "--in-place",
        action="store_true",
        help="Re-embed source SQLite file in place (required if --out is omitted)",
    )
    ap.add_argument(
        "--encoder",
        choices=("bge_onnx", "fastembed", "ngram", "dashscope", "openai", "gemini"),
        default="bge_onnx",
        help="Encoder backend to use",
    )
    ap.add_argument("--model-path", default="", help="Local ONNX model dir for --encoder bge_onnx")
    ap.add_argument(
        "--embed-model",
        default="BAAI/bge-small-zh-v1.5",
        help="Model name for --encoder fastembed/dashscope/openai/gemini",
    )
    ap.add_argument("--embed-dim", type=int, default=1024, help="Vector dim for cloud encoders")
    ap.add_argument("--base-url", default="", help="Optional API base URL for cloud encoders")
    ap.add_argument("--api-key-env", default="", help="Optional env var name holding API key")
    ap.add_argument("--cache-path", default="", help="Optional SQLite disk vector cache path")
    ap.add_argument("--workers", type=int, default=8, help="Concurrency for cloud encoders")
    ap.add_argument("--encoder-id", default="", help="Logical encoder_id recorded in schema_meta")
    ap.add_argument("--ngram-dim", type=int, default=512, help="Vector dim for --encoder ngram")
    ap.add_argument("--max-length", type=int, default=512, help="Sliding window max_length (ONNX)")
    ap.add_argument("--stride", type=int, default=256, help="Sliding window stride (ONNX)")
    ap.add_argument("--batch-size", type=int, default=512, help="Encoding batch size")
    args = ap.parse_args()

    src = Path(args.sqlite).expanduser().resolve()
    if not src.is_file():
        raise SystemExit(f"Source SQLite file not found: {src}")

    if args.out:
        dst = Path(args.out).expanduser().resolve()
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst == src and not args.in_place:
            raise SystemExit("Refusing to overwrite source without --in-place")
        if dst != src:
            shutil.copy2(src, dst)
        target = dst
    elif args.in_place:
        target = src
    else:
        raise SystemExit("Provide either --out <dest.sqlite> or --in-place")

    if args.encoder == "bge_onnx":
        if not args.model_path:
            raise SystemExit("--model-path is required for --encoder bge_onnx")
        encode_fn = _make_bge_onnx_encoder(
            args.model_path,
            max_length=args.max_length,
            stride=args.stride,
        )
        enc_id = args.encoder_id or Path(args.model_path).name
    elif args.encoder == "fastembed":
        encode_fn = _make_fastembed_encoder(args.embed_model)
        enc_id = args.encoder_id or args.embed_model
    elif args.encoder in ("dashscope", "openai", "gemini"):
        scripts_dir = str(Path(__file__).resolve().parent)
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        from _paid_api_guard import PaidApiBudgetGuard

        model_name = args.embed_model
        if model_name == "BAAI/bge-small-zh-v1.5":
            model_name = (
                "gemini-embedding-001"
                if args.encoder == "gemini"
                else "qwen3.7-text-embedding-flash"
            )
        guard = PaidApiBudgetGuard(label=f"reembed_truespan_sqlite:{args.encoder}:{model_name}")
        raw_encode_fn, eff_dim = _make_cloud_embedding_encoder(
            provider=args.encoder,
            model=model_name,
            dimension=args.embed_dim,
            base_url=args.base_url,
            api_key_env=args.api_key_env,
            cache_path=args.cache_path or None,
            batch_size=10 if args.encoder == "dashscope" else 64,
            workers=args.workers,
        )

        def encode_fn(texts: list[str]):
            guard.before_call()
            vecs = raw_encode_fn(texts)
            guard.record_embed_texts(model_name, texts)
            return vecs

        enc_id = args.encoder_id or f"{model_name}:{eff_dim}d"
    else:
        dim_ng = int(args.ngram_dim)

        def encode_fn(texts: list[str]):
            return local_ngram_encode(texts, dim=dim_ng)

        enc_id = args.encoder_id or f"local-ngram-{dim_ng}"

    repo = SQLiteTrueSpanRepository(target)
    stats = repo.reembed_vectors(encode_fn, encoder_id=enc_id, batch_size=args.batch_size)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0 if stats["integrity_ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
