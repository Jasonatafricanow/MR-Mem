"""``mr-mem-aml serve|check|backfill|telemetry`` and ``mr-mem-aml fetch-model``."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time

from mr_mem_aml.config import RuntimeConfig

# fetch-model presets: local FastEmbed (ONNX) models, no hosted embedding API needed
MODEL_PRESETS = {
    "en": ("BAAI/bge-small-en-v1.5", 384),
    "zh": ("BAAI/bge-small-zh-v1.5", 512),
    "multilingual": ("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", 384),
}


def _check(config: RuntimeConfig, *, check_decision: bool = False) -> int:
    """Preflight every working condition before a long evaluation run."""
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
    from mr_mem_aml.runtime import build_backend, build_embedding

    try:
        started = time.monotonic()
        reply = build_backend(config.compiler).complete('Return exactly this JSON: {"ok": true}')
        elapsed = time.monotonic() - started
        report["compiler"] = (
            f"ok ({elapsed:.1f}s for a trivial call)" if "ok" in reply
            else f"unexpected reply: {reply[:200]}"
        )
        if config.compiler.get("type") == "command" and elapsed > 5:
            report["compiler"] += (
                " - a command-line agent adds fixed startup cost to every Add;"
                " prefer an OpenAI-compatible endpoint for dataset runs"
            )
    except Exception as exc:  # noqa: BLE001 - diagnostic boundary
        report["compiler"] = f"FAILED: {exc}"
        ok = False
    try:
        embedding = build_embedding(config.embedding)
        if embedding is None:
            report["embedding"] = "not configured (BM25 only)"
        else:
            vector = embedding.embed("health check")
            report["embedding"] = f"ok ({len(vector)} dims)"
            if len(vector) != embedding.identity.dimension:
                report["embedding"] += " DIMENSION MISMATCH"
                ok = False
    except Exception as exc:  # noqa: BLE001 - diagnostic boundary
        report["embedding"] = f"FAILED: {exc}"
        ok = False
    if config.decision:
        from mr_mem_aml.decision import DecisionBypass, Message

        decision = DecisionBypass(config.decision)
        if check_decision:
            decision.note("Health check", [Message("user", "Health check")])
            ok = ok and decision.health()["status"] == "available"
        report["decision"] = decision.health()["status"]
    else:
        report["decision"] = "disabled"
    report["data_dir"] = str(config.data_dir)
    print(json.dumps(report, ensure_ascii=False, indent=1))
    return 0 if ok else 1


def _build_override_compiler(config: RuntimeConfig, override: str | None):
    if not override:
        return None
    from pathlib import Path

    from mr_mem_aml.compiler import SemanticCompiler
    from mr_mem_aml.runtime import build_backend

    spec = json.loads(Path(override).read_text(encoding="utf-8"))
    spec = spec.get("compiler", spec)
    ci = config.compile_input or {}
    return SemanticCompiler(
        build_backend(spec),
        scene=config.scene,
        assistant_head=ci.get("assistant_head", 0),
        agent_steps=bool(ci.get("agent_steps", True)),
        allow_interleaved=bool(ci.get("allow_interleaved", False)),
        blocks=bool(ci.get("blocks", config.scene == "chat")),
        tz_minutes=config.tz_minutes,
    )


def _has_backfill_store(directory) -> bool:
    return (directory / "aml_source.sqlite").is_file() or (directory / "memory.sqlite").is_file()


def _backfill(config: RuntimeConfig, override: str | None, user: str | None) -> int:
    """Recompile the windows deferred by refusals or failed validation (see /health)."""
    import dataclasses
    from pathlib import Path

    from mr_mem_aml.config import tenant_data_dir
    from mr_mem_aml.runtime import MemoryRuntime

    compiler = _build_override_compiler(config, override)

    if config.tenant_isolation == "per_user":
        if user is not None:
            tdir = tenant_data_dir(config.data_dir, user)
            if not tdir.is_dir() or not _has_backfill_store(tdir):
                print(
                    json.dumps(
                        {"status": "ok", "done": [], "deferred": []},
                        ensure_ascii=False,
                        indent=1,
                    )
                )
                return 0
            tenant_cfg = dataclasses.replace(
                config, data_dir=tdir, tenant_isolation="shared"
            )
            runtime = MemoryRuntime(tenant_cfg)
            try:
                result = runtime.backfill(compiler=compiler, user_id=user)
            finally:
                runtime.close()
            print(json.dumps(result, ensure_ascii=False, indent=1))
            return 0 if not result["deferred"] else 1

        tenants_root = Path(config.data_dir) / "tenants"
        tenant_dirs = (
            sorted(d for d in tenants_root.iterdir() if d.is_dir() and _has_backfill_store(d))
            if tenants_root.is_dir()
            else []
        )
        all_done: list[str] = []
        all_deferred: list[str] = []
        per_tenant: dict[str, dict] = {}
        for tdir in tenant_dirs:
            tenant_cfg = dataclasses.replace(
                config, data_dir=tdir, tenant_isolation="shared"
            )
            runtime = MemoryRuntime(tenant_cfg)
            try:
                res = runtime.backfill(compiler=compiler, user_id=None)
            finally:
                runtime.close()
            all_done.extend(res["done"])
            all_deferred.extend(res["deferred"])
            per_tenant[tdir.name] = res
        summary = {
            "status": "ok",
            "done": all_done,
            "deferred": all_deferred,
            "tenants_scanned": len(tenant_dirs),
            "tenants": per_tenant,
        }
        print(json.dumps(summary, ensure_ascii=False, indent=1))
        return 0 if not all_deferred else 1

    runtime = MemoryRuntime(config)
    try:
        result = runtime.backfill(compiler=compiler, user_id=user)
    finally:
        runtime.close()
    print(json.dumps(result, ensure_ascii=False, indent=1))
    return 0 if not result["deferred"] else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mr-mem-aml")
    parser.add_argument(
        "command", choices=("serve", "check", "fetch-model", "backfill", "telemetry")
    )
    parser.add_argument("--config", help="runtime JSON (serve, check, backfill, telemetry)")
    parser.add_argument(
        "--data-dir",
        help="telemetry: path to compiled store directory (alternative to --config)",
    )
    parser.add_argument(
        "--compiler-override",
        help="backfill: JSON with a compiler spec (or {\"compiler\": {...}}) to recompile with",
    )
    parser.add_argument("--user", help="backfill/telemetry: only this user_id")
    parser.add_argument("--model", default=None,
                        help="fetch-model: a FastEmbed model name (overrides --preset)")
    parser.add_argument("--preset", choices=sorted(MODEL_PRESETS), default="en",
                        help="fetch-model: en | zh | multilingual local embedding model")
    parser.add_argument("--dir", help="fetch-model: target directory for model files")
    parser.add_argument("--log-level", default="INFO")
    parser.add_argument("--check-decision", action="store_true",
                        help="check: also call the decision provider (may incur charges)")
    args = parser.parse_args(argv)
    if args.command == "fetch-model":
        if not args.dir:
            parser.error("fetch-model needs --dir")
        from mr_mem_aml.embedding import fetch_fastembed_model

        model = args.model or MODEL_PRESETS[args.preset][0]
        dimension = None if args.model else MODEL_PRESETS[args.preset][1]
        path = fetch_fastembed_model(model, args.dir)
        print(json.dumps(
            {"model": model, "model_dir": str(path), "dimension": dimension,
             "embedding": {"type": "fastembed", "model": model, "dimension": dimension,
                           "model_dir": str(path)}},
            indent=1,
        ))
        return 0
    if args.command == "telemetry":
        if not args.data_dir and not args.config:
            parser.error("telemetry needs --data-dir or --config")
        from mr_mem_aml.telemetry import collect_structural_telemetry

        cfg = RuntimeConfig.load(args.config) if args.config else None
        target_dir = args.data_dir if args.data_dir else cfg.data_dir
        tenant_isolation = cfg.tenant_isolation if cfg is not None else None
        report = collect_structural_telemetry(
            target_dir, user_id=args.user, tenant_isolation=tenant_isolation
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    if not args.config:
        parser.error(f"{args.command} needs --config")
    logging.basicConfig(
        level=args.log_level, format="%(asctime)s %(levelname)s %(name)s %(message)s"
    )
    config = RuntimeConfig.load(args.config)
    if args.command == "check":
        return _check(config, check_decision=args.check_decision)
    if args.command == "backfill":
        return _backfill(config, args.compiler_override, args.user)
    from mr_mem_aml.server import serve

    serve(config)
    return 0


if __name__ == "__main__":
    sys.exit(main())
