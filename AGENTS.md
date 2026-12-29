# MR-Mem Contributor & Agent Instructions

Authority order: current source code (`src/`) -> executable tests & ratchets (`tests/`, `scripts/check_anti_entropy_ratchet.py`) -> [docs/LCE_FROZEN.md](docs/LCE_FROZEN.md) & [docs/LCE_DESIGN.md](docs/LCE_DESIGN.md) -> [ARCHITECTURE.md](ARCHITECTURE.md) & [ADR-0001..0003](docs/ADR-0003-DUAL-DEPLOYMENT-SOURCE-AUTHORITY.md) -> historical reports.

## Hard Architectural Invariants

- **`mr_mem` core has zero mandatory dependencies** (`pyproject.toml`) and **must never import `mr_mem_aml`** (except lazy embedded CLI dispatch in `src/mr_mem/mcp_server.py`).
- **Dual-topology clarity ([ADR-0003](docs/ADR-0003-DUAL-DEPLOYMENT-SOURCE-AUTHORITY.md))**: Topology A (`mr_mem` core) never copies raw transcripts; Topology B (`mr_mem_aml/truespan` managed WAL service/MCP) holds raw `spans` in per-user SQLite WAL. Neither topology ever mutates host business SQL or task state.
- **Orthogonal `truespan/` module purity (`14e98d9`)**:
  - `store.py` has **zero `numpy`** and zero locks;
  - `context_renderer.py` has **zero internal `truespan` imports** and enforces `LCE_FROZEN §4.1` (zero memory-side editorial/terminator stamps in `rendered_context`);
  - `service.py` has **zero top-level `tenant_pool` import** and **zero `_utc_now_iso()` timestamp fabrication** for missing source timestamps (`spans.time_given = 0`);
  - `readout.py` stays stateless (zero locks, zero `service` imports, zero D5/D6 sidecar imports).
- **Fail-closed privacy & bitemporal safety**: `is_sealed = 1`, `abstract_only` / `disallow_raw_spans`, `per_user` isolation, `as_of` cutoffs, and six-layer `purge()` must never silently skip records or leak raw spans. Pre-PR-#17 DBs lacking transition tables stay fail-closed.
- **HTTP status contract** (`src/mr_mem_aml/server.py`): `400` bad request, `401` unauthenticated, `403` forbidden, `422` conflicting replay (never `409`), `503` + `Retry-After: 10` retryable, 64 MiB cap.

## Anti-Overfitting, Anti-Sidecar-Bypass & Anti-Entropy Rules

All five invariants below are mechanically enforced by `python scripts/check_anti_entropy_ratchet.py` and code review:

1. **Zero benchmark/fixture overfitting in `src/`**: Never hardcode benchmark names, exam stopwords, synthetic entity nouns, or dataset-specific trigger words into production code (`src/`).
2. **No ad-hoc sidecar tables to bypass schema evolution**: `src/mr_mem_aml/truespan/*.py` is locked at **18 `CREATE TABLE` definitions** (`11` passive core tables + `1` audit table + `6` lazy sleep sidecar tables). When legitimate first-class semantics evolve, migrate core tables idempotently instead of proliferating ad-hoc sidecar tables.
3. **Zero passive D5/D6 sidecar loading**: Routine `import mr_mem_aml.truespan.service`, `add()`, and passive `search()` (`overview_mode="off"` default) must load **zero** offline/sleep D5/D6 sidecars (`project_tree`, `inspiration_trigger`, `sidecar_coordinator`, `sleep_protocol`, `bitemporal_a4r`; and `stretch` stays lazy at import time and decoupled to offline/sleep `Surface-2`).
4. **No hardcoded intent/format/epistemic regex hacks**: Never reintroduce query-intent or format-directive regex routers (such as `MACRO_OVERVIEW_QUERY_RE` or `_STANDING_FORMAT_DIRECTIVE_RE`), destructive numeric scrubbing (`sanitize_sb_text_numbers`), or regex-guessed epistemic classifiers. Express semantics explicitly in the compiler contract (`contract.py`) or use distribution-level math (`retrieval.py` / `readout.py`).
5. **No silent exception swallowers & bounded handler complexity**: `ruff check src tests` enforces `BLE001` natively; `server.py:do_POST` must keep `C901 <= 20`. Never swallow errors inside `purge()` or canonical persistence.

## Privacy, Paid API & Branch Hygiene

- **Strict [SECURITY.md](SECURITY.md) compliance**: Never commit credentials, raw conversations, evaluation datasets, prompt/response dumps, SQLite/WAL files, private local filesystem paths, private host/IP addresses, emails, or internal conversation IDs into repo files or docs.
- **Paid API safety**: Never bypass `scripts/_paid_api_guard.py` or trigger paid cloud APIs during offline verification; always clear paid API env vars when running local tests.
- **Branch policy**: `origin/feat/aml-20261013` is a frozen AML Round 2 benchmark snapshot (never push or rewrite). Active development happens on `main`; Gen-1 AML runtime (`mr_mem_aml/{runtime,line_read,moves,pathb,compiler,source_store}.py`) is frozen to security/privacy fixes only.

## Standard Offline Verification Gate

Before committing any change, run (with paid API keys unset):

```bash
ruff check src tests
python scripts/check_anti_entropy_ratchet.py
python -m pytest -q
python scripts/smoke_offline.py
```
