"""``mr-mem-aml serve|check`` and ``mr-mem-aml fetch-model``."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

from mr_mem_aml.config import RuntimeConfig

# fetch-model presets: local FastEmbed (ONNX) models, no hosted embedding API needed
MODEL_PRESETS = {
    "en": ("BAAI/bge-small-en-v1.5", 384),
    "zh": ("BAAI/bge-small-zh-v1.5", 512),
    "multilingual": ("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", 384),
}


def _build_embedding(spec: dict[str, Any] | None, *, privacy: dict[str, Any] | None = None):
    if not spec:
        return None
    from mr_mem_aml.embedding import (
        ArkEmbedding,
        GeminiEmbedding,
        OpenAICompatibleEmbedding,
        open_fastembed,
    )

    kind = spec["type"]
    redact_creds = bool((privacy or {}).get("cloud_redact_credentials", False))
    redact_pii = bool((privacy or {}).get("cloud_redact_pii", False))
    if kind == "fastembed":
        return open_fastembed(
            model=spec["model"],
            dimension=spec["dimension"],
            model_dir=spec["model_dir"],
        )
    if kind == "openai":
        return OpenAICompatibleEmbedding(
            base_url=spec["base_url"],
            model=spec["model"],
            dimension=spec["dimension"],
            api_key_env=spec.get("api_key_env"),
            send_dimensions=bool(spec.get("send_dimensions", False)),
            headers=spec.get("headers"),
            timeout=float(spec.get("timeout", 60)),
            attempts=int(spec.get("attempts", 4)),
            cache_path=spec.get("cache_path"),
            batch=int(spec.get("batch", 10)),
            workers=int(spec.get("workers", 4)),
            trust_zone=spec.get("trust_zone"),
            redact_credentials=redact_creds,
            redact_pii=redact_pii,
        )
    if kind == "gemini":
        return GeminiEmbedding(
            model=spec["model"],
            dimension=spec["dimension"],
            api_key_env=spec.get("api_key_env", "GEMINI_API_KEY"),
            timeout=float(spec.get("timeout", 60)),
            attempts=int(spec.get("attempts", 4)),
            trust_zone=spec.get("trust_zone"),
            redact_credentials=redact_creds,
            redact_pii=redact_pii,
        )
    if kind == "ark":
        return ArkEmbedding(
            model=spec["model"],
            dimension=spec["dimension"],
            cache_path=spec["cache_path"],
            base_url=spec.get("base_url"),
            requests_per_second=float(spec.get("requests_per_second", 4.0)),
            concurrency=int(spec.get("concurrency", 16)),
            trust_zone=spec.get("trust_zone"),
            redact_credentials=redact_creds,
            redact_pii=redact_pii,
        )
    raise ValueError(f"unsupported embedding type: {kind!r}")


def _check(config: RuntimeConfig) -> int:
    """Preflight TrueSpan runtime dependencies and configured embedding provider."""
    report: dict[str, str] = {}
    ok = True
    try:
        import lce  # noqa: F401

        report["lce"] = "external"
    except ImportError:
        try:
            from mr_mem._vendor.lce import VENDORED_LCE_COMMIT

            report["lce"] = f"vendored ({VENDORED_LCE_COMMIT[:7]})"
        except ImportError:
            report["lce"] = "MISSING"
            ok = False

    try:
        from mr_mem_aml.truespan.service import TrueSpanV41Service  # noqa: F401

        report["engine"] = "truespan_v41"
    except Exception as exc:  # noqa: BLE001 - diagnostic boundary
        report["engine"] = f"FAILED: {exc}"
        ok = False

    try:
        embedding = _build_embedding(config.embedding, privacy=config.privacy)
        if embedding is None:
            report["embedding"] = "not configured (local default)"
        else:
            vector = embedding.embed("health check")
            report["embedding"] = f"ok ({len(vector)} dims)"
            if len(vector) != embedding.identity.dimension:
                report["embedding"] += " DIMENSION MISMATCH"
                ok = False
    except Exception as exc:  # noqa: BLE001 - diagnostic boundary
        report["embedding"] = f"FAILED: {exc}"
        ok = False

    report["data_dir"] = str(config.data_dir)
    report["sqlite_path"] = str(
        Path(config.sqlite_path)
        if config.sqlite_path
        else (Path(config.data_dir) / "truespan_v41.sqlite")
    )
    print(json.dumps(report, ensure_ascii=False, indent=1))
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mr-mem-aml")
    parser.add_argument("command", choices=("serve", "check", "fetch-model"))
    parser.add_argument("--config", help="runtime JSON (serve, check)")
    parser.add_argument(
        "--model",
        default=None,
        help="fetch-model: a FastEmbed model name (overrides --preset)",
    )
    parser.add_argument(
        "--preset",
        choices=sorted(MODEL_PRESETS),
        default="en",
        help="fetch-model: en | zh | multilingual local embedding model",
    )
    parser.add_argument("--dir", help="fetch-model: target directory for model files")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)
    if args.command == "fetch-model":
        if not args.dir:
            parser.error("fetch-model needs --dir")
        from mr_mem_aml.embedding import fetch_fastembed_model

        model = args.model or MODEL_PRESETS[args.preset][0]
        dimension = None if args.model else MODEL_PRESETS[args.preset][1]
        path = fetch_fastembed_model(model, args.dir)
        print(
            json.dumps(
                {
                    "model": model,
                    "model_dir": str(path),
                    "dimension": dimension,
                    "embedding": {
                        "type": "fastembed",
                        "model": model,
                        "dimension": dimension,
                        "model_dir": str(path),
                    },
                },
                indent=1,
            )
        )
        return 0
    if not args.config:
        parser.error(f"{args.command} needs --config")
    logging.basicConfig(
        level=args.log_level, format="%(asctime)s %(levelname)s %(name)s %(message)s"
    )
    config = RuntimeConfig.load(args.config)
    if args.command == "check":
        return _check(config)
    from mr_mem_aml.server import serve

    serve(config)
    return 0


if __name__ == "__main__":
    sys.exit(main())
