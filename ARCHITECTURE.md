# MR-Mem architecture (one-page map)

A short map for someone about to change the code: which module depends on which, the contracts other
code relies on, and the mistakes this repository has already made once. The full boundary rationale is
in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [ADR-0001](docs/ADR-0001-SIDECAR-MEMORY-BOUNDARY.md);
this file does not repeat it.

Checked against `main` (`v0.4.6+`, post Path B Slices 1–3 & readout hardening) on 2026-12-24.

## 1. Core module dependencies

Two packages live in `src/`. `mr_mem` is the host-neutral memory core; `mr_mem_aml` is the AML
benchmark service built on top of it. The core never imports the service.

```mermaid
flowchart TB
  subgraph core["mr_mem (library, no required dependencies)"]
    C["contracts<br/>Scope, SyncFields"]
    M["memory<br/>MemoryCore, admission, store,<br/>retrieval, Thread, providers"]
    I["integrations<br/>Path A ingest/read, WorkBench host adapter"]
    L["lce<br/>Path A line graph, rejection"]
    M --> C
    I --> M
    I --> C
    L --> I
    L --> M
  end
  subgraph aml["mr_mem_aml (AML HTTP service)"]
    S["server.py<br/>HTTP /add /search"] --> R["runtime.py"]
    R --> CP["compiler.py"] & LR["line_read.py"] & SS["source_store.py"] & RA["raw_arm.py"]
  end
  R --> M
  R --> I
  R --> L
  I -. "optional extra [lce]" .-> X["lce-core<br/>(LCE repo, pinned commit)"]
```

| Module | Owns | Imports from |
|---|---|---|
| [`contracts/`](src/mr_mem/contracts) | `Scope`, `ScopeDomain`, shared sync fields | nothing inside the repo |
| [`memory/`](src/mr_mem/memory) | `MemoryCore`, semantic admission and validation, canonical store, BM25 / vector / RRF retrieval, Threads, embedding contracts; optional Qdrant / FastEmbed providers in `memory/providers/` | `contracts` |
| [`integrations/`](src/mr_mem/integrations) | Path A ingest and read, `lce_path_a.py` (handoff to standalone LCE), `workbench_host.py` (scoped user-context adapter) | `memory`, `contracts`; `lce-core` only inside `lce_path_a.py`, imported lazily |
| [`lce/`](src/mr_mem/lce) | MR-Mem's own Path A line graph and rejection rules | `memory`, `integrations`, `contracts` |
| [`mr_mem_aml/`](src/mr_mem_aml) | AML service: raw store, window compiler (SBs, stretches), Line tree, readout, HTTP server | all of the above |

Package extras in [`pyproject.toml`](pyproject.toml): the core has **no** required dependencies;
`[vector]` adds Qdrant + FastEmbed, `[aml]` adds numpy + Qdrant, and `[lce]` is an empty compatibility extra (standalone `lce-core` is no longer a runtime dependency). See Mind-Runtime [ADR-0036](https://github.com/Jasonatafricanow/Mind-Runtime/blob/main/docs/adr/0036-memory-authority-consolidates-on-mr-mem.md) for the consolidation plan.

## 2. Interface contracts

**Library (`from mr_mem import ...`).** The public names are listed in
[`src/mr_mem/__init__.py`](src/mr_mem/__init__.py).

| Contract | Where | Rule |
|---|---|---|
| Admit semantics | `SemanticAdmissionService.admit(candidate)` in [`memory/semantic_admission.py`](src/mr_mem/memory/semantic_admission.py) | The host hands in an already accepted `SemanticMemoryCandidate` plus a `SourceRefReader` that confirms the current, scoped source. MR-Mem never receives a second copy of the raw text. Compiler and source versions are part of the immutable identity: replaying a changed interpretation under the same identity fails closed. |
| Invalidate on edit/delete | `CanonicalMemoryStore.invalidate_source(scope, ref, *, deleted=False, at=None)` in [`memory/store.py`](src/mr_mem/memory/store.py) | Only support with that source identity and a stale revision (or a tombstone) is invalidated; the transition time is first-wins and readable as `transition_known_at`. Recompilation is the host's job. |
| Read | `MemoryCore.select(...)`, `MemoryRetrievalService` | Retrieval revalidates lifecycle; an invalidated record is not surfaced. |
| WorkBench host adapter | [`integrations/workbench_host.py`](src/mr_mem/integrations/workbench_host.py), contract in [docs/WORKBENCH_HOST_CONTRACT.md](docs/WORKBENCH_HOST_CONTRACT.md) | One `Scope(USER, user_id)` and one capability (`memory.read` or `memory.write`) per binding; authorization is rechecked on every source read. Draft, not connected to a production host. |

**AML HTTP service** ([`mr_mem_aml/server.py`](src/mr_mem_aml/server.py)):

| Route | Purpose |
|---|---|
| `GET /health` | Liveness and config report; no auth |
| `POST /add` | Write messages for one `user_id` |
| `POST /search` | Readout for one question; optional header `X-MRMem-Search-Mode` |
| `POST /v1/memory/add`, `/v1/memory/search`, `/v1/memory/sleep`, `/v1/memory/purge` | Gen-2 `TrueSpan v0.4.6+` full-managed & inline `<mr_mem_proposal>` routes: supports `readout_mode="evidence_only"\|"compiled_first"`, chain-preserving `updates` active-head ordering, zero-DDL read-only search, single-track `include_guardrails`, `/v1/memory/sleep/{prepare,commit}`, `/v1/memory/session_search`, and `/v1/memory/inspirations/{reserve,consume,release,dismiss}` |
| `POST /v1/memory/export_timeline` | Zero-LLM, non-truncated read-only export of exact `SB`s (`sb_ids` / `tree_id` / time window / `as_of`), credential-scrubbed raw spans (`abstract_only` hides spans), 4-slot `Stretch` cards, `StretchLink`s, and `CROSS_SESSION_BRIDGE`-fused `ProjectTree`s |
| Path B & Cognition Sidecars (`service.py` / `truespan/`) | 8 isolated SQLite WAL sidecar tables (zero edits to `docs/LCE_FROZEN.md` or v4.1.1's 9 canonical tables, atomically purged inside `/v1/memory/purge`): compiled cognition & derivation retract/reopen (`cognition_*.py`), memory-side epistemic stance / morning-evening terminator / dual-axis evolution (`epistemic_*.py`), late-arrival edge splicing & k-hop local line projection (`line_projection.py`), bright-side threads & 3-mode cognition (`thread_modes.py`), memory metabolism / global raw-evidence closure / `subagent:*` `PROVISIONAL` isolation (`metabolism_store.py`, `memory_metabolism.py`), and structured semantic frame prototype (`semantic_frame.py`) |
| `POST /admin/flush` | Compile what is still open (legacy AML route) |

Auth: `Authorization: Bearer <t>`, `Authorization: Token <t>` or `X-Api-Key: <t>` (constant-time
compare). Status codes are part of the contract: `400` bad request, `401` unauthorized, `422` a replay
whose payload conflicts with what was stored (deliberately **not** 409, which AML retries), `503` with
`Retry-After: 10` for retryable failures, `500` otherwise. Bodies are capped at 64 MiB.

## 3. Pitfalls already hit

| What went wrong | Fix / record | Guard now |
|---|---|---|
| Path A was rewritten from scratch (PR #18); an independent audit found it re-created the state machine, widened Thread support accumulation and split the read authority, while Mind-Runtime already had a working Thread → Path A path. | Dropped; ported the existing design instead in [#20](https://github.com/Jasonatafricanow/MR-Mem/pull/20). Story in [docs/DEVLOG.md](docs/DEVLOG.md). | Rule: port existing architecture before reinventing it. |
| The offline smoke test still passed arguments removed by the one-compile-path change, so `path-a` and `docker-offline` failed on every PR; and with window compilation a single Add never closed a window, so the fake compiler never ran. | [#23](https://github.com/Jasonatafricanow/MR-Mem/pull/23): smoke speaks the current protocol and sets `compile_before_search=True`. | [`scripts/smoke_offline.py`](scripts/smoke_offline.py) in CI |
| A deadline test failed only on Windows: `time.monotonic()` there has ~15.6 ms resolution, so `(t + 0.1) - t` rounded above `0.1`. | [#24](https://github.com/Jasonatafricanow/MR-Mem/pull/24): `1e-6` tolerance on the assertion only. | `tests/test_aml_decision.py` |
| Invalidated records had no time, so an as-of replay could not tell what was valid when. | [#17](https://github.com/Jasonatafricanow/MR-Mem/pull/17): first-wins `lifecycle_transitions`; rows invalidated before this stay unknown and readers fail closed. | 3 tests that fail without the change |
| A semantic fragment or a revision of one event could look like independent support and mature a Thread early. | Support is counted by native event identity (namespace/session/record), Semantic Delta V1 [#7](https://github.com/Jasonatafricanow/MR-Mem/pull/7)–[#11](https://github.com/Jasonatafricanow/MR-Mem/pull/11). | `tests/test_threading.py`, `tests/test_native_semantics.py` |
| AML score reading: the source-attachment fix landed on `main` **after** the submitted run. 59.78 is the platform's re-score of the same submission, not the effect of that fix. | Stated in the README "Known limits". | Do not cite the fix as the cause of 59.78. |
| Historical AML (`feat/aml-20261013`) weak areas: implicit preferences and health context lived in gist-only SBs, and forget requests were split out by keyword without retrieval hard-filtering. | Addressed in `TrueSpan v0.4.2`: `forgets` sets `is_sealed = 1` physical hard filtering + on-demand `[FORGET]` tombstones; `standing=True` blocks use an independent `<= 1,200c` slot evaluated in `decision_filter`. Unmarked implicit preferences and unflagged forget turns still depend on upstream compilation coverage. | `tests/test_truespan_v411_batches.py`, `docs/GEN2_ON_GEN1_122Q_SAME_RULER_AUDIT_20261214.md` |

## 4. Rules a change must keep

- The host's store stays the authority for raw text whenever the host has one; MR-Mem keeps compiled
  semantics with SourceRefs back ([ADR-0001](docs/ADR-0001-SIDECAR-MEMORY-BOUNDARY.md)).
- No second online semantic model is introduced by default; semantics come from the host or the
  offline compiler.
- Thread and LCE are rebuildable projections over canonical semantic memory, never independent
  semantic authorities, and derived structure is never fed back as new evidence.
- `mr_mem` must not import `mr_mem_aml`.

## 中文说明

本文是 MR-Mem 的一页架构地图：`mr_mem` 是宿主无关的记忆内核（无必需依赖），`mr_mem_aml` 是建在它之上的
AML 评测服务，内核不反向依赖服务。第 2 节是对外接口约定（语义写入、来源失效、读取、WorkBench 适配器、
AML HTTP 路由和状态码），第 3 节是已经踩过的坑和对应的 PR。完整的边界说明见
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)，研发过程见 [docs/DEVLOG.md](docs/DEVLOG.md)。
