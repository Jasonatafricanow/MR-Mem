# ADR-0003 — Dual Deployment Source Authority (Topology A vs. Topology B)

- Status: ACCEPTED (2026-12-29)
- Date: 2026-12-29
- Scope: `mr_mem` core library, `mr_mem_aml/truespan` HTTP/MCP service, WorkBench & Mind-Runtime integrations
- Amends: [ADR-0001 — Sidecar Memory Boundary](ADR-0001-SIDECAR-MEMORY-BOUNDARY.md)
- Complements: [ADR-0002 — Semantic Delta V1 Native Source Admission](ADR-0002-SEMANTIC-DELTA-V1-SOURCE-ADMISSION.md)

## Context

`ADR-0001` (2026-10-01) established the sidecar boundary under the assumption that a host application runs in-process with an immutable, versioned native conversation database and supplies a row-level reauthorizing `SourceRefReader`, while treating standalone raw persistence (`AMLSourceStore`) as a benchmark-only exception.

Operational reality across production deployments demonstrated two distinct, equally valid runtime topologies:

1. **In-process coupled hosts** that already maintain an immutable, ACL-enforced native event ledger and want zero-copy `SourceRef` linkage (`mr_mem` core library / `HostMemoryEngine`).
2. **Cross-process services, context-compacting agent gateways, and standalone MCP clients** (Claude Desktop, Cursor, Claude Code, Gemini CLI, remote HTTP sidecars for multi-agent WorkBench / Mind-Runtime deployments) where the host either has no durable queryable session store, compacts/truncates conversation context, or requires cross-host memory recall, `< 50 ms` `defer_compile` WAL ingestion, zero-LLM `session_search`, `is_sealed = 1` physical forget sealing, co-located `[REDACTED]` redaction, and `1:1` verbatim span hydration after compaction.

Treating Topology B as an "unofficial exception" created recurring documentation drift between `ADR-0001` ("never store raw text") and `README.md` / `TrueSpan` ("raw human messages remain authoritative in local SQLite WAL `spans`").

## Decision

MR-Mem formally recognizes **two production-legitimate physical deployment topologies** under one shared logical authority contract.

### Topology A — Embedded `SourceRef` Zero-Copy Host Mode (`mr_mem` Core)

- **Code surface**: `src/mr_mem/` (`MemoryCore`, `SemanticAdmissionService`, `HostMemoryEngine`, `WorkbenchEventSourceReader`).
- **Source authority**: Remains strictly inside the host's native database. MR-Mem persists only compiled semantic state, provenance `SourceRef` pointers, lifecycle/transition timestamps, and rebuildable projections (Thread / LCE).
- **Admission & hydration**: Host emits Semantic Delta V1 candidates (`ADR-0002`); every raw-text hydration rechecks live host authorization and current source revision via `SourceRefReader`.
- **When to use**: In-process host integration with a durable, immutable, ACL-guarded native ledger and zero external runtime dependencies.

### Topology B — Managed SQLite WAL TrueSpan Service & MCP Mode (`mr_mem_aml/truespan` + `mr-mem-mcp`)

- **Code surface**: `src/mr_mem_aml/truespan/` (`TrueSpanV41Service`, `SQLiteTrueSpanRepository`, `TenantTrueSpanPool`), HTTP `/v1/memory/*` routes (`server.py`), stdio MCP server (`mr-mem-mcp` with `MR_MEM_ENGINE_MODE=truespan_v41`), and zero-dependency Python/JS clients (`mr_mem.client`, `@mr-mem/client`).
- **Source authority**: The host explicitly delegates long-term raw span custody (`spans`) and compiled immutable semantic projections (`semantic_blocks`, `sb_span_bindings`, `governance_edges`) to MR-Mem's local SQLite WAL vault (physically isolated via `per_user` tenant databases).
- **Admission & hydration**:
  - **Mode A (Host-Inline)**: Host LLM emits `<mr_mem_proposal>` alongside its turn reply (`body_proposal.py`) for deterministic validation and zero extra compiler LLM calls on the fast path;
  - **Mode B (Managed Compilation)**: Natural-breakpoint forward JSON compilation (`contract.py`) or `< 50 ms` WAL persistence (`defer_compile.py`) settled asynchronously by a real compiler backend (`agy_sub`, `gemini_batch`, or stateless API).
  - Verbatim `1:1` span dereference, `session_search`, `is_sealed = 1` physical forget isolation, co-located `[REDACTED]` readout redaction, and six-layer cascading `/v1/memory/purge` operate natively inside the managed SQLite WAL store.
- **When to use**: Standalone MCP clients, cross-machine multi-agent deployments, context-compacting agent runtimes, or any host that does not expose an immutable queryable raw-transcript resolver.

## Shared Non-Negotiable Invariants (Both Topologies)

Regardless of whether Topology A or Topology B is deployed, five invariants remain frozen and inviolable:

1. **Raw text is the sole factual authority; compiled blocks are append-only projections.** Numbers, code, and verbatim quotes stay in raw source (`SourceRef` target in Topology A; `spans` table in Topology B) and are never overwritten by lossy summaries.
2. **One-way authority flow — zero writeback to host business state.** MR-Mem never mutates host SQL tables, task statuses, approval ledgers, timers, or delegation policies. Business truth always overrides stale memory recall.
3. **No unprompted second online semantic LLM.** Both topologies preserve "reason once, do not pay twice": Topology A via `SemanticAdmissionService` (`ADR-0002`), Topology B via Mode A `<mr_mem_proposal>` inline admission (falling back to Mode B only when no valid proposal is supplied).
4. **Fail-closed privacy, tenant isolation, and bitemporal integrity.** `is_sealed = 1`, `abstract_only` / `disallow_raw_spans`, `per_user` database isolation, `purge()`, and `as_of` / `known_at` historical cutoffs must always fail closed.
5. **Strict package boundary.** `mr_mem` core retains zero mandatory dependencies and must never import `mr_mem_aml` (other than optional lazy embedded CLI dispatch in `mr_mem/mcp_server.py`).

## Consequences

- `ADR-0001` and `ADR-0002` remain intact as the authoritative specification for Topology A without rewriting history.
- `README.md`, `ARCHITECTURE.md`, `WORKBENCH_HOST_CONTRACT.md`, `STORAGE_SCHEMA_AND_MIGRATION_V41.md`, `DEPLOYMENT.md`, and `PRODUCT_QUICKSTART.md` explicitly distinguish Topology A (library / `SourceRef`) from Topology B (managed TrueSpan SQLite WAL service / MCP), eliminating the prior contradiction over raw-text custody.
