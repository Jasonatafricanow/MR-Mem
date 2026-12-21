# MR-Mem Contributor & Agent Instructions

Authority order: current source code -> executable tests & config -> [ARCHITECTURE.md](ARCHITECTURE.md) & [docs/ADR-0001-SIDECAR-MEMORY-BOUNDARY.md](docs/ADR-0001-SIDECAR-MEMORY-BOUNDARY.md) -> historical reports.

## Hard Architectural Invariants

- **`mr_mem` core has zero mandatory dependencies** (`pyproject.toml`) and **must never import `mr_mem_aml`** (except lazy embedded CLI dispatch in `mr_mem/mcp_server.py`).
- **Fail-closed privacy & bitemporal safety**: `is_sealed = 1`, `abstract_only` / `disallow_raw_spans`, and `purge()` must never silently skip records or leak raw spans. Pre-PR-#17 DBs lacking transition tables stay fail-closed.
- **HTTP status contract** (`mr_mem_aml/server.py`): `400` bad request, `401` unauthenticated, `403` forbidden, `422` conflicting replay (never `409`), `503` + `Retry-After: 10` retryable, 64 MiB cap.
- **SSOT & ADR-0036 alignment**: Preserve `mr_mem/memory/product.py` (`SurfaceMode`, `SurfaceDecision`, `MemorySurfacePolicy`) and `mr_mem/memory/` canonical contracts until Mind-Runtime ADR-0036 cutover completes.

## Branch & Gen-1 Policy

- `origin/feat/aml-20261013` is a **frozen Round 2 benchmark snapshot**; never push or rewrite it.
- Active development happens on `main`; the dedicated `aml` branch retains AML evaluation capability aligned with `main` core.
- Gen-1 AML runtime (`mr_mem_aml/{runtime,line_read,moves,pathb,compiler,source_store}.py`) is **frozen** (security/privacy bugfixes only, no speculative refactors) until cross-repo cutover retires it from `main`.

## Information Density & Anti-Entropy Ratchets

- **Untrusted boundaries**: HTTP (`server.py`), MCP (`mcp_server.py`), SQLite JSON deserialization (`storage_sqlite.py`, `store.py`, `migration.py`), and external LLM/embedding I/O (`compiler_backends.py`, `providers.py`, `decision_filter.py`). Parse once into typed structures at the boundary; keep core domain free of `dict[str, Any]` probing and defensive `getattr` armor.
- **No silent exception swallows**: `ruff check src tests` enforces `BLE001` natively via `pyproject.toml`. Only top-level request/worker/external-API fallback boundaries may use `# noqa: BLE001` with an explicit reason; never swallow errors inside `purge()` or canonical persistence.
- **Test hygiene**: Do not mock private `_methods` on core stores/services; prefer shared fixtures in `tests/conftest.py` and `pytest.mark.parametrize` over date-stamped copy-paste test files.
- **Net-LOC discipline**: Bugfixes and refactors must review `Net LOC` (prefer shrinking or neutral diff); new features must minimize abstraction layers and keep functions cohesive.
