#!/usr/bin/env python3
"""Formal zero-LLM migration CLI: legacy mrmem-vector -> TrueSpan SQLite + duplicate-span cleanup.

Performs 0 external LLM calls and supports:
1. Cleaning sliding-window duplicate spans in an existing TrueSpan store
   (e.g. ``--cleanup-dups-since 2026-12-15 --cleanup-dups-until 2026-12-19``).
2. Read-only reading ``aml-compiled-v1`` entries from legacy ``mrmem-vector``
   (``vectors.sqlite``, e.g. ``--scope xiyue-pi --collection memory``) and
   losslessly merging them into TrueSpan under ``mode='migration'`` /
   ``bind_origin='migration'`` with full idempotency.
3. Recomputing local embeddings with ``BAAI/bge-small-zh-v1.5`` (``bge_onnx`` or
   ``fastembed``) and verifying all 5 SQLite storage invariants == 0.

Example (NAS :8880 -> :8883 backflow + 12/15-12/19 dedup cleanup):
  python scripts/migrate_mrmem_vector_to_truespan.py \\
      --vector-db /path/to/mrmem-vector/vectors.sqlite \\
      --target-sqlite /path/to/mrmem-xiyue/truespan_v41.sqlite \\
      --scope xiyue-pi --collection memory \\
      --cleanup-dups-since 2026-12-15 --cleanup-dups-until 2026-12-19 \\
      --encoder bge_onnx --model-path /path/to/bge-small-zh-v1.5-onnx \\
      --encoder-id BAAI/bge-small-zh-v1.5 \\
      --backup-before /path/to/truespan_v41.pre_migrate.sqlite
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from mr_mem_aml.truespan.runtime_modes import local_ngram_encode  # noqa: E402
from mr_mem_aml.truespan.service import (  # noqa: E402
    _make_bge_onnx_encoder,
    _make_fastembed_encoder,
)
from mr_mem_aml.truespan.storage_sqlite import SQLiteTrueSpanRepository  # noqa: E402
from scripts._legacy_migration import (  # noqa: E402
    cleanup_duplicate_spans,
    migrate_mrmem_vector_to_truespan,
)


def _build_local_encoder(
    args: argparse.Namespace,
) -> tuple[Callable[[list[str]], np.ndarray] | None, str | None]:
    if args.encoder == "none":
        return None, None
    if args.encoder == "bge_onnx":
        if not args.model_path:
            raise SystemExit("--model-path is required for --encoder bge_onnx")
        encode_fn = _make_bge_onnx_encoder(
            args.model_path,
            max_length=args.max_length,
            stride=args.stride,
        )
        enc_id = args.encoder_id or "BAAI/bge-small-zh-v1.5"
        return encode_fn, enc_id
    if args.encoder == "fastembed":
        encode_fn = _make_fastembed_encoder(args.embed_model)
        enc_id = args.encoder_id or args.embed_model
        return encode_fn, enc_id
    dim_ng = int(args.ngram_dim)

    def _encode_ngram(texts: list[str]) -> np.ndarray:
        return local_ngram_encode(texts, dim=dim_ng)

    enc_id = args.encoder_id or f"local-ngram-{dim_ng}"
    return _encode_ngram, enc_id


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=(
            "Zero-LLM migration of legacy mrmem-vector aml-compiled-v1 entries "
            "into TrueSpan SQLite + sliding-window duplicate span cleanup"
        )
    )
    ap.add_argument(
        "--vector-db",
        default="",
        help="Read-only path to legacy mrmem-vector vectors.sqlite (unless --cleanup-only)",
    )
    ap.add_argument(
        "--target-sqlite",
        required=True,
        help="Target TrueSpan v4.1 SQLite database path",
    )
    ap.add_argument(
        "--scope",
        default="xiyue-pi",
        help="Source scope filter in vectors.sqlite (default: xiyue-pi; pass '' with --all-scopes)",
    )
    ap.add_argument(
        "--collection",
        default="memory",
        help="Source collection filter in vectors.sqlite (default: memory)",
    )
    ap.add_argument(
        "--all-scopes",
        action="store_true",
        help="Migrate across all scopes/collections instead of filtering by --scope/--collection",
    )
    ap.add_argument(
        "--kind",
        action="append",
        dest="kinds",
        default=None,
        help="Allowed metadata.kind filter (repeatable; default: aml-compiled-v1)",
    )
    ap.add_argument(
        "--since",
        default=None,
        help="Optional source occurred_at lower bound (ISO/YYYY-MM-DD)",
    )
    ap.add_argument(
        "--until",
        default=None,
        help="Optional source occurred_at upper bound (ISO/YYYY-MM-DD)",
    )
    ap.add_argument(
        "--source-db",
        default=None,
        help="Optional read-only original messages SQLite DB for raw quote verification",
    )
    ap.add_argument(
        "--compile-profile",
        default=None,
        help="Compile profile for migrated SBs (default: target store profile or companion)",
    )
    ap.add_argument(
        "--target-user-id",
        default=None,
        help="Optional scope_index user_id for migrated spans",
    )
    ap.add_argument(
        "--target-scope",
        default=None,
        help="Optional scope_index scope for migrated spans",
    )
    ap.add_argument(
        "--no-sb-text-dedup",
        action="store_true",
        help="Disable active SB normalized-text dedup (still deduplicates by ledger and span key)",
    )
    ap.add_argument(
        "--cleanup-only",
        action="store_true",
        help="Only run duplicate-span cleanup (and optional reembed) on --target-sqlite",
    )
    ap.add_argument(
        "--cleanup-dups-since",
        default=None,
        help="Clean duplicate spans on/after this UTC date/timestamp (e.g. 2026-12-15)",
    )
    ap.add_argument(
        "--cleanup-dups-until",
        default=None,
        help="Clean duplicate spans on/before this UTC date/timestamp (e.g. 2026-12-19)",
    )
    ap.add_argument(
        "--cleanup-all-dups",
        action="store_true",
        help="Clean all duplicate (session_id, role, content_sha256) spans regardless of timestamp",
    )
    ap.add_argument(
        "--encoder",
        choices=("bge_onnx", "fastembed", "ngram", "none"),
        default="bge_onnx",
        help="Local zero-API embedding backend (default: bge_onnx)",
    )
    ap.add_argument(
        "--model-path",
        default="",
        help="Local ONNX model directory for --encoder bge_onnx",
    )
    ap.add_argument(
        "--embed-model",
        default="BAAI/bge-small-zh-v1.5",
        help="FastEmbed model name for --encoder fastembed (default: BAAI/bge-small-zh-v1.5)",
    )
    ap.add_argument("--encoder-id", default="", help="Logical encoder_id stored in schema_meta")
    ap.add_argument("--ngram-dim", type=int, default=512, help="Vector dim for --encoder ngram")
    ap.add_argument("--max-length", type=int, default=512, help="ONNX tokenizer max_length")
    ap.add_argument("--stride", type=int, default=256, help="ONNX sliding-window stride")
    ap.add_argument("--batch-size", type=int, default=512, help="Embedding batch size")
    ap.add_argument(
        "--no-reembed-all",
        action="store_true",
        help="Only embed newly migrated rows instead of recomputing all embed_vectors",
    )
    ap.add_argument(
        "--backup-before",
        default=None,
        help="Atomic VACUUM INTO backup path created before any target mutation",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Inspect and report plan without mutating target DB",
    )
    ap.add_argument(
        "--vacuum",
        action="store_true",
        help="Run VACUUM + WAL checkpoint truncate after commit",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)

    target_path = Path(args.target_sqlite).expanduser().resolve()
    encode_fn, enc_id = (None, None) if args.dry_run else _build_local_encoder(args)

    if args.cleanup_only:
        repo = SQLiteTrueSpanRepository(target_path)
        if args.backup_before and not args.dry_run:
            repo.backup_snapshot(args.backup_before)
        report = cleanup_duplicate_spans(
            repo,
            since_ts=None if args.cleanup_all_dups else args.cleanup_dups_since,
            until_ts=None if args.cleanup_all_dups else args.cleanup_dups_until,
            dry_run=args.dry_run,
            vacuum=args.vacuum and encode_fn is None,
        )
        if encode_fn is not None and not args.dry_run:
            report["reembed_report"] = repo.reembed_vectors(
                encode_fn,
                encoder_id=enc_id or repo.encoder_id,
                batch_size=args.batch_size,
            )
            if args.vacuum:
                repo.checkpoint_truncate(vacuum=True)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report.get("integrity_ok") else 2

    if not args.vector_db:
        raise SystemExit("--vector-db is required unless --cleanup-only is passed")

    allowed_kinds = tuple(args.kinds) if args.kinds else ("aml-compiled-v1",)
    report = migrate_mrmem_vector_to_truespan(
        args.vector_db,
        target_path,
        scope=None if args.all_scopes else (args.scope or None),
        collection=None if args.all_scopes else (args.collection or None),
        allowed_kinds=allowed_kinds,
        since_ts=args.since,
        until_ts=args.until,
        source_db=args.source_db,
        compile_profile=args.compile_profile,
        target_user_id=args.target_user_id,
        target_scope=args.target_scope,
        dedup_by_sb_text=not args.no_sb_text_dedup,
        cleanup_dups_since=args.cleanup_dups_since,
        cleanup_dups_until=args.cleanup_dups_until,
        cleanup_all_dups=args.cleanup_all_dups,
        encode_fn=encode_fn,
        encoder_id=enc_id,
        reembed_all=not args.no_reembed_all,
        batch_size=args.batch_size,
        backup_path=args.backup_before,
        dry_run=args.dry_run,
        vacuum=args.vacuum,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report.get("integrity_ok") else 2


if __name__ == "__main__":
    raise SystemExit(main())
