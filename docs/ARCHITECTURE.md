# Architecture and boundaries

[Back to README](../README.md) · [One-Page Map](../ARCHITECTURE.md)

The authority boundary of MR-Mem as a sidecar memory runtime (`v0.4.6+`, aligned with `14e98d9`):
what it owns, what stays with the host, how dual physical deployment topologies (**Topology A**
in-process `SourceRef` vs. **Topology B** managed SQLite WAL TrueSpan HTTP/MCP service) map onto
the same authority rules, and how orthogonal `D1–D4` decoupling, three-lock concurrency isolation,
system dynamics, and multi-agent boundaries are formalized.

Normative references: [ADR-0001](ADR-0001-SIDECAR-MEMORY-BOUNDARY.md),
[ADR-0002](ADR-0002-SEMANTIC-DELTA-V1-SOURCE-ADMISSION.md),
[ADR-0003](ADR-0003-DUAL-DEPLOYMENT-SOURCE-AUTHORITY.md), and [LCE_FROZEN.md](LCE_FROZEN.md).

## Overview

MR-Mem is a standalone sidecar semantic-memory runtime originally extracted from Mind Runtime.

MR-Mem does **not** replace an Agent's business/task SQL database or host session scheduler. Under
**[ADR-0003](ADR-0003-DUAL-DEPLOYMENT-SOURCE-AUTHORITY.md)**, MR-Mem operates in two production
deployment topologies that share the exact same one-way authority invariant:

- **Topology A (Embedded `SourceRef` Zero-Copy Host Mode, `src/mr_mem/`)**: When a coupled host
  already owns an immutable, ACL-guarded session/event ledger and runs in-process, raw text stays
  strictly in the host store. MR-Mem persists only compiled semantic records, `SourceRef` pointers,
  lifecycle transition times, and Thread/LCE projections.
- **Topology B (Managed SQLite WAL TrueSpan Service & MCP Mode, `src/mr_mem_aml/truespan/` +
  `mr-mem-mcp`)**: For cross-process multi-agent hosts, context-compacting gateways, and standalone
  MCP clients, the host delegates long-term raw span custody (`spans`) and immutable compiled semantic
  projections (`semantic_blocks`, `sb_span_bindings`, `governance_edges`) to MR-Mem's local SQLite
  WAL vault (`per_user` physically isolated), enabling `< 50 ms` `defer_compile` WAL ingestion,
  zero-LLM `session_search`, `is_sealed = 1` physical forgetting, co-located `[REDACTED]` readout
  redaction, and `1:1` verbatim span hydration after host compaction.

## Current boundary

### Topology A (`mr_mem` core, zero mandatory dependencies)

- provider-neutral `SourceRef` identity and ingestion/recovery metadata
- `SemanticAdmissionService.admit` and immutable compiler/source-versioned canonical identity
- structured provenance back to host-native records and `invalidate_source` first-wins transitions
- `CanonicalMemoryStore`, lexical BM25 / optional vector RRF retrieval (`FastEmbed` / `Qdrant` extras)
- bounded `Thread` maintenance and Path A `LCE` projections (`src/mr_mem/lce/`)
- `HostMemoryEngine` and `WorkbenchEventSourceReader` with per-access reauthorization (`host_seam.py`, `workbench_host.py`)

*(Historical optional HyDE and semantic reranking adapters in legacy `mr_mem.memory` are not part of the active TrueSpan retrieval pipeline.)*

### Topology B (`mr_mem_aml/truespan/`, 26 orthogonally decoupled modules)

- **L1 Canonical Graph & WAL (`store.py`, `segmenter.py`, `storage_sqlite.py`)**: Zero-`numpy`
  append-only `StoredSB` (`happened`, `settles`, `retracts`, `updates`, `contradicts`, `forgets`),
  deterministic `Span` segmentation with `time_given` (zero fabricated timestamps), and **11 passive
  core SQLite WAL tables** verified by 5 SQL invariants (`verify_integrity()`).
- **D1 Ingest & Dual-Track Compilation (`contract.py`, `body_proposal.py`, `compiler_backends.py`,
  `runtime_modes.py`, `defer_compile.py`)**: Mode A inline `<mr_mem_proposal>` fast path (0 extra
  LLM calls) and Mode B Session-Native natural-breakpoint forward immutable JSON compilation
  (`STATIC_SYSTEM_PREFIX_END` KV cache invariant, `19` structural regexes, zero destructive numeric
  rewriting), plus `< 50 ms` `defer_compile` hot-tail WAL settled by real compiler backends
  (`agy_sub`, `gemini_batch`, or stateless API).
- **D2 Elastic Retrieval (`retrieval.py`, `session_search.py`)**: Human-primary `admitted_span_mask`
  and `bound_user_sidxs_per_sb` (assistant spans never crowd primary user slots), uniform
  `subordinate_asst_sidxs_per_sb`, whitened `Null-Z` + `SaturatedBM25` elastic Top-12 (`cond_a`
  pure-semantic, `cond_b` corpus-wide, `cond_c` strong kernel), `pre_seal_data`, `broad_multi_session`,
  and zero-LLM raw `session_search`.
- **D3 Stateless Readout & Privacy (`readout.py`, `colocated_redaction.py`, `decision_filter.py`)**:
  Lock-free `execute_d3_readout()`, directed anti-backflow graph closure (unblocking cross-session
  `after`/`continued_by`), `<= 2` top-30 subordinate assistant spans nested under selected SBs,
  regex-free standing stems + on-demand raw quotes, multi-attribute `standing` surgical forget
  protection, `pre_seal_hits` on-demand `[FORGET]` tombstones, distribution-driven `context_only`
  timeline skeleton, and optional calibrated OOD abstention bypass (`GeminiDecisionFilter`, default
  `off`).
- **D4 Canonical Rendering (`context_renderer.py`, 0 internal imports)**: Canonical order
  `[FORGET] -> [STANDING] -> [CONFLICT] -> [HISTORY] -> [HOT_TAIL]` with `NATIVE_UNBOUNDED_OPTIONS`
  and strict `LCE_FROZEN §4.1` zero memory-side stamp hygiene.
- **D5/D6 Offline/Sleep Sidecars (0 passive load on routine `add()` / `search()`)**:
  `sidecar_coordinator.py` (dispersion-gated opt-in `overview_mode="auto"`, zero `MACRO_OVERVIEW_QUERY_RE`),
  `stretch.py` (offline/sleep `Stretch`/`StretchLinks` for `Surface-2` cross-domain isomorphism &
  inspiration discovery, not synchronous online RAG), `project_tree.py` (vectorized emergent trees),
  `inspiration_trigger.py` (`H1–H4` hard filters + atomic wake lease), `sleep_protocol.py`
  (`/v1/memory/sleep/{prepare,commit}`), and `bitemporal_a4r.py`.

## Source & semantic boundary (Topology A detail)

In Topology A, a host integrates through a narrow `SourceRefReader` adapter exposing incremental
discovery, stable `SourceRef` identity, live-authorized native record resolution, and
revision/deletion visibility:

```text
host-native source
        |
Body LLM / host model / offline compiler
        |
canonical semantic memory (CommittedMemory)
        |
   +----+----+
   |         |
 Thread     LCE
```

- `SemanticAdmissionService.admit` validates exact current scoped source metadata; `CommittedMemory`
  stores accepted semantics and `SourceRef` provenance. Compiler and source versions participate in
  immutable semantic identity; conflicting replays fail closed.
- `canonical.invalidate_source(scope, current_ref, deleted=...)` invalidates only affected semantic
  records with first-wins `transition_known_at` while keeping historical links auditable.
- Thread and LCE consume the same canonical substrate; independent support is counted by native
  event identity (`namespace/session/record`), never by duplicate fragments (`Repetition != Evidence`).

## Outside MR-Mem core

These remain host/integration concerns across both topologies:

- host interaction lifecycle, timers, and Run scheduling
- host business SQL (tasks, approvals, delegation policies, delivery receipts)
- Body/Host online inference
- affect, appraisal, short-lived biological-day state (`Statebar-mcp`)
- host-specific policy decisions and execution credentials

## System Dynamics Assumptions, Three-Signal Decoupling & Multi-Agent Boundary Contract

### 1. Maintenance Timing & Temporal Poisoning Boundary

- **Synchronous Path A admission settlement vs. offline/sleep Path B derivation**:
  - **Path A admission-time settlement**: In Mode A host-inline (`<mr_mem_proposal>`), `updates`,
    `retracts`, `settles`, `contradicts` dual-active tagging, `forgets` physical sealing
    (`is_sealed = 1` + multi-attribute `standing` surgical protection), and `O(Δ)` incremental
    index updates execute synchronously within the committing turn (`τ_settle ≈ 0`). In Mode B
    managed streaming, `defer_compile` persists raw turns to SQLite WAL in `< 50 ms` (immediately
    visible in `[HOT_TAIL]` and `session_search`) and settles immutable `SB`s at natural breakpoints
    via a real compiler backend (`allow_deterministic_fallback=False` by default so governance edges
    are never starved by mechanical truncation).
  - **Path B offline/sleep derivation**: `sleep()` and `sleep/{prepare,commit}` run offline with
    zero impact on passive search latency to refresh `Stretch` 4-slot cards (`Surface-2`),
    `StretchLink`s, emergent `ProjectTree`s, and `Inspiration` candidates. Every inspiration must
    pass live **`H1` Canonical Support revalidation** (`lifecycle == 'active'`, unsealed, not
    superseded, `known_at <= as_of`) before wake delivery.
- **Temporal poisoning condition**: Freshness holds while **`λ_correction · τ_settle << 1`** and
  upstream compilation / Mode A proposals capture state changes. While raw turns sit in the
  uncompiled `[HOT_TAIL]` buffer (`τ_settle > 0`), raw quotes remain visible chronologically alongside
  compiled history until the natural-breakpoint compile commits their governance edges.

### 2. Single-Agent Dual-Active Conflicts vs. Multi-Agent Isolation Boundary

- **Single-agent / single-tenant reconciliation**: `contradicts` keeps both sides `active` and
  surfaces both dated verbatim quote sets side by side inside D4 `[CONFLICT]` without writing
  `updated_by`. `Span.source_kind` prevents `pasted_external` quotes and `tool_log` traces from
  independently overriding user state via `updates`.
- **Mandatory multi-agent write isolation**: MR-Mem does **not** run Byzantine quorum voting over a
  shared writable memory pool. Multi-agent deployments must isolate write domains per agent
  (`agent:<id>:*` scope or physically disjoint `per_user` SQLite files via `TenantTrueSpanPool`).
  Cross-agent sharing must traverse read-only grants or `read_tier="abstract_only"` projections.

### 3. Salience / Ranking / Metabolism Decoupling (Zero Read-Count Self-Reinforcement)

- **Zero hit-count positive feedback**: Repeated retrieval never boosts a memory's future rank or
  survival weight.
- **Three orthogonal signals**:
  1. **Salience (`standing`, `source_kind`)**: Frozen at write/compile time; `standing` renders
     without format regexes via woken full quotes + compact 1-line stems (`<= 12` non-woken stems,
     `spans=[]`) in dedicated `[STANDING]` slots without evicting `[HISTORY]`.
  2. **Ranking (`retrieval.py` + `readout.py`)**: Pure stateless query-time scoring over
     human-primary masks, elastic Top-12 multi-anchor expansion (`cond_a/b/c`), and directed
     anti-backflow closure.
  3. **Metabolism (`updates`, `retracts`, `forgets` / `is_sealed`)**: Explicit event-driven
     lifecycle governance — no passive wall-clock decay tables or read-frequency counters; dormant
     memories simply remain unretrieved until a relevant query wakes them (`LCE_DESIGN §3`).

### 4. Empirical Evaluation Variance & Mode A / B Equivalence (`v0.4.3`)

- Pre-compilation span boundaries are purely deterministic (`segmenter.py`, `span_identity_jaccard = 1.0000` across 4 independent `SLQ-60` compilations of 18,898 spans, 5/5 SQL invariants = 0).
- **Cross-run compiler structural variance (`SLQ-60`, `K = 3` at `T = 0.0` + `1` at `T = 0.2`)**:
  Macro co-binding ARI stays high (`0.8027 ± 0.0309` at `T = 0.0`; `0.8133 ± 0.0324` vs `T = 0.2`),
  confirming cloud non-determinism dominates `ΔT = 0.2` and retrieval ablations must be compared on a
  frozen compiled store before fresh-recompile confirmation.
- **Mode A vs. Mode B equivalence (48-turn open fixture)**: On `tests/fixtures/truespan_v043_mode_ab_48turns.json`,
  Mode A (`<mr_mem_proposal>` + `admit_or_fallback`) and Mode B achieved `108/108` (`100.0%`) probe
  agreement, `12/12` (`100.0%`) recall on explicit and euphemistic updates, `6/6` (`100.0%`) terminal
  `forgets` physical sealing, `0` tag leaks, and `96.3%` (`52/54`) fast-path compiler LLM savings.

### 5. Fine-Grained Concurrency Isolation & Atomic Inspiration Delivery Interlock

- `TrueSpanV41Service` isolates concurrency with three orthogonal locks: `_state_lock` (`RLock`,
  strictly in-memory snapshots and short local SQLite WAL commits with zero outbound network/LLM I/O),
  `_compile_lock` (`Lock`, serializes `add()` commits without blocking `search()`), and `_sleep_lock`
  (`Lock`, serializes `sleep()` without blocking `search()` or `add()`).
- Read-only inspection tools open SQLite with zero disk side effects; `consume_for_wake(..., store=...,
  verify_only=...)` revalidates live `H1` support inside `BEGIN IMMEDIATE` before transitioning
  `RESERVED -> CONSUMED`, atomically flipping stale records to `INVALIDATED_BY_SUPPORT`.
- `GET /health` reports 5-invariant `verify_integrity()` status and structured `telemetry.inline_proposal`
  metrics. See [TRUESPAN_V043_CONCURRENCY_VARIANCE_EQUIVALENCE_AUDIT_20261215.md](TRUESPAN_V043_CONCURRENCY_VARIANCE_EQUIVALENCE_AUDIT_20261215.md).

## Extraction provenance

The standalone subsystem originated from Mind Runtime
`main@18d9275175ed6781962164e530efe4433e29ac7f`. Historical identities are preserved where
semantically valid under ADR-0001 and ADR-0003.
