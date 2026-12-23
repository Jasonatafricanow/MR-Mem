# Architecture and boundaries

[Back to README](../README.md)

The authority boundary of MR-Mem as a sidecar memory runtime (`v0.4.3`): what it owns, what stays with the host, how dual integration modalities (Stage 5 host-inline admission vs. full-managed `TrueSpan` engine) map onto the same authority rules, and how concurrency lock isolation, system dynamics, three-signal decoupling, and multi-agent boundaries are formalized. The frozen decision record is [ADR-0001](ADR-0001-SIDECAR-MEMORY-BOUNDARY.md); the LCE definitions are in [LCE_FROZEN.md](LCE_FROZEN.md).

## Overview

Standalone sidecar semantic-memory runtime extracted from Mind Runtime.

MR-Mem does **not** replace an Agent's native session/history database. When the
host already has durable conversation storage, that store remains the raw source
of truth. MR-Mem owns compiled semantic memory plus Thread/LCE-derived cognition
and retrieval products.

See [ADR-0001](ADR-0001-SIDECAR-MEMORY-BOUNDARY.md) for the frozen
authority boundary.

## Current boundary

MR-Mem owns:

- provider-neutral source references and ingestion/recovery metadata
- semantic-memory admission and canonical identity
- structured provenance back to host-native records
- canonical semantic-memory persistence
- semantic retrieval and rebuildable indexes
- BM25 lexical retrieval
- RRF hybrid retrieval
- HyDE as an optional sparse-recall fallback
- provider-neutral semantic reranking seam
- embedding identity/contracts
- optional FastEmbed and Qdrant providers
- attention + bounded Thread product state
- automatic Thread maintenance from accepted semantic output
- the reusable MemoryCore boundary

MR-Mem must not require a second authoritative copy of the host's complete raw
conversation history.

## Source boundary

A host integrates through a narrow source adapter. The adapter may expose:

- incremental source discovery
- stable SourceRef identity
- native-record resolution when raw text is needed
- optional raw/source retrieval for RAG
- revision/deletion visibility

Raw bodies remain in the host-native store whenever that store exists.

For hosts without durable history, an optional RawSource implementation may
supply the missing source layer. That is an adapter concern, not a mandatory
MemoryCore substrate.

## Semantic boundary

Semantic Authority belongs to the host:

```text
host-native source
        |
Body LLM / host model / offline compiler
        |
canonical semantic memory
        |
   +----+----+
   |         |
 Thread     LCE
```

MR-Mem does not silently introduce a second default online semantic model.

The native admission entry point is `SemanticAdmissionService.admit`. A host
supplies an already accepted `SemanticMemoryCandidate` and a `SourceRefReader`
that verifies exact current, scoped source metadata. Neither capability requires
MR Evidence/Observation rows or transfers raw text. `MemoryAdmissionService`
and `DurableFactReader` remain a legacy compatibility adapter only.

`CommittedMemory.content` and `attributes` contain accepted semantic output.
Its provenance carries native SourceRefs; `occurred_at` is the earliest supporting
source event time, while `known_at` aliases the persisted semantic commit time.
Compiler version and source versions participate in immutable semantic identity.
Replaying a changed interpretation under the same identity fails closed.

After receiving a native revision or deletion, the host calls
`canonical.invalidate_source(scope, current_ref, deleted=...)`. An indexed
SourceRef lookup invalidates only affected semantic records. Old support and
contradiction/supersession links remain inspectable. Retrieval and Thread
surfacing revalidate canonical lifecycle, and projection intents are requeued.
Recompilation is host-owned; this API neither rescans nor reads raw history.
Hosts must serialize source deltas against their current metadata and pass
deletion tombstones explicitly.

Thread consumes committed semantic records directly. Independent support is
counted by native event identity (namespace/session/record), so revisions or
multiple semantic fragments of one event cannot manufacture maturity.

Thread and LCE consume the same semantic substrate and retain traceability
through semantic IDs to SourceRefs.

## Retrieval

The intended retrieval surface combines three lanes:

1. raw/source retrieval for exact evidence
2. canonical semantic retrieval for meaning
3. Thread/LCE structural retrieval for active and longitudinal context

Fusion/reranking happens before selective raw hydration.

A raw-search index may cache identifiers, embeddings, lexical features and
revision metadata, but it must not become a second authoritative transcript.

## Canonical vs projection state

Canonical MR-Mem state means **compiled semantic memory**, not raw chat history.

Thread and LCE are stateful materialized projections over that semantic
substrate. They may persist evolution state and stable identities, but they do
not become independent semantic authorities.

## Quick start

```python
from pathlib import Path

from mr_mem import MemoryCore

with MemoryCore(Path("memory.sqlite")) as memory:
    rows = memory.load_all()
```

## Outside MR-Mem core

These remain host/integration concerns:

- host interaction lifecycle
- host-native session/history storage
- Body/Host online inference
- affect, appraisal, intent, policy, StateBar
- concrete SourceAdapter implementations
- host-specific context assembly
- AML HTTP/benchmark protocol

## System Dynamics Assumptions, Three-Signal Partial Decoupling & Multi-Agent Boundary Contract (v0.4.2) / 系统动力学假设、三信号部分解耦与多主体边界契约（v0.4.2）

To make the operational limits of `MR-Mem v0.4.2` explicit for architecture reviewers, this section formalizes the three structural boundaries separating **architecture design choices**, **verified runtime invariants**, and **unverified or explicitly unsupported open boundaries**.

### 1. Maintenance Timing & Temporal Poisoning Boundary（维护时序与防时间投毒边界）

- **Synchronous Path A admission settlement vs. sleep-time Path B derivation (design choice & implemented contract)**:
  - **Path A admission-time synchronous state settlement**: State-mutating edges do **not** wait for nightly batch jobs. In host-inline mode (`<mr_mem_proposal>`), `updates` forward-folding, `contradicts` dual-active tagging, `forgets` physical sealing (`is_sealed = 1` on user source spans and adjacent assistant echoes), and `O(Δ)` incremental vector/BM25 indexing execute synchronously within the committing turn (`τ_settle ≈ 0`). In full-managed `DynamicSessionRuntime` mode, settlement executes on each micro-window (`1–3` turns) or on explicit pre-compaction `flush` (`compile_before_search=true` or host compactor handshake).
  - **Path B sleep-time derivation**: `consolidate_sleep()` runs offline with zero LLM calls for canonical facet alignment, `BitemporalA4RRuntime` trajectory refresh, `Stretch` four-slot card derivation, and `Inspiration` discovery. Before any `Path B` inspiration can be delivered to a host, it must pass real-time **`H1` Live Canonical Support revalidation** (`lifecycle == 'active'`, unsealed, not superseded, `known_at <= as_of`).
- **Stability assumption against temporal poisoning**:
  - Let `λ_correction` be the arrival rate of state-superseding corrections and `τ_settle` be the settlement delay from message arrival to committed `updates` / `forgets` admission. Freshness without temporal poisoning holds under the joint prerequisite that **`λ_correction · τ_settle << 1`** **and** upstream `source_kind` slicing plus compiler state-correction / `NOOP` classification do not miss the correction (if an implicit correction is misclassified upstream as `NOOP`, `Path A` still synchronously admits and serves the stale state over incomplete input).
- **Residual open boundaries (`v0.4.2` known limits)**:
  - During the uncommitted micro-window buffer in non-inline `DynamicSessionRuntime` mode (`τ_settle > 0` until window close or explicit `flush`), uncompiled raw turns have not yet emitted `updates` or `forgets` edges.
  - Long-range cross-session implicit conflicts whose historical counterpart falls below the micro-window wakeup threshold (`wakeup_z_sig = 2.80`) are not resolved synchronously at turn admission and remain bounded by periodic `consolidate_sleep()` drift reconciliation.

### 2. Single-Agent Dual-Active Conflicts vs. Multi-Agent False Consensus Boundary（单主体双活冲突 vs 多 Agent 伪共识边界）

- **Single-agent / single-tenant reconciliation scope (design choice)**:
  - `contradicts` dual-active reconciliation (`[CONFLICT_WITH: N<k>]`, keeping both sides `active` and surfacing both raw span sets to downstream reasoning) is scoped strictly to **unresolved factual disagreement within a single agent or single tenant**.
  - `Span.source_kind` enforces write-authority provenance: `pasted_external` quotes and `tool_log` diagnostics are blocked from independently triggering `updates` state overrides (downgraded to `after` unless accompanied by `user_authored` confirmation), preventing unverified external text from poisoning canonical state.
- **Explicit non-goal for shared writable multi-agent pools (`v0.4.2` boundary)**:
  - `MR-Mem v0.4.2` does **not** implement independent-observation quorum voting, Byzantine consensus, or a machine-enforced `GLOBAL_UNRESOLVED` consumer lock over a shared writable memory pool written concurrently by multiple autonomous agents.
  - **Mandatory multi-agent deployment constraint**: Multi-agent deployments must isolate write domains per agent (`agent:<id>:*` namespace scoping or physically disjoint `per_user` SQLite files via `TenantTrueSpanPool`). Any cross-agent memory sharing must traverse a **read-only** grant or `read_tier="abstract_only"` projection so one agent cannot silently overwrite or manufacture consensus inside another agent's canonical store.

### 3. Salience / Ranking / Metabolism Partial Decoupling (Without Read-Count Self-Reinforcement) & Residual Boundaries（三信号无读计数自强化的部分解耦与残余边界）

- **Zero read-count positive feedback loop (design choice & invariant)**:
  - MR-Mem intentionally contains **no access-frequency / hit-count reinforcement counter**. Repeatedly retrieving a memory never boosts its future rank or survival probability, preventing runaway popularity bias and self-reinforcing hallucination loops.
- **Partial decoupling of the three signals**:
  1. **Salience (`standing`, `source_kind`)**: Determined and frozen at compile/admission time; never mutated by retrieval counts.
  2. **Ranking (`compute_whitened_null_z` + Star-Union DAG closure)**: A pure, stateless query-time function of corpus-centered cosine similarity, high-DF-filtered linear BM25, and `< 150`-block continuous variance-floor scaling (`max(1.0, b_floor * ln(max(N, 2)) / ln(150))`).
  3. **Metabolism (`updated_by`, `is_sealed`, `is_noop`)**: Explicit retirement is driven strictly by event edges and admission provenance, not by wall-clock hit statistics.
  - Write-time salience freezing, stateless query-time ranking, and explicit-event-driven retirement are decoupled, and `standing_blocks` are served in a dedicated low-budget slot (`standing_max_chars = 1200`) rather than competing in query-similarity ranking.
- **Residual coupling / open boundary (`v0.4.2` → `v0.4.6+` update)**:
  - As of `2026-12-24` (Path B Slice 3, `61b279a`), `standing=True` blocks now support passive 90-day wall-clock attention cooling (`cold_standing` via `standing_activity` sidecar table) without deleting underlying facts: cold standing items step down from default Tier-C working-memory pinning, immediately re-warm on explicit retrieval or updates, and honor `as_of` time-travel. When warm active `standing=True` blocks still exceed the `1,200c` budget, trimming continues to rely on tier priority and optional `decision_filter` (`rel_standing`).

### 4. Empirical Evaluation Variance & Mode A / B Equivalence (`v0.4.3`)（评测方差与模式 A/B 等价性审计）

- Pre-compilation span boundaries are produced purely deterministically by `segmenter.py` (`span_identity_jaccard = 1.0000` across all 4 independent `SLQ-60` full-corpus compilations of 18,898 spans, 5/5 SQL invariants = 0).
- **Cross-run compiler structural variance (`SLQ-60`, `K = 3` at `T = 0.0` + `1` at `T = 0.2`)**: Across 4 cold-start compilations (`gemini-4-hydrogen-low`), macro cluster co-binding ARI stays high (`0.8027 ± 0.0309` for `K = 3 T = 0.0`; `0.8383` same-day pair; `0.8133 ± 0.0324` for `T = 0.0 vs T = 0.2`), while strict pair-level co-binding Jaccard (`0.3550 ± 0.0620`) and downstream cold-start `SpRec` (`67.54% ± 3.77 pp`, `FullQ = 25.33 ± 1.15 / 60`, `perturb_t02 = 65.97%` inside the `T = 0.0` envelope) confirm that cloud non-determinism at `T = 0.0` dominates a `ΔT = 0.2` perturbation and that retrieval ablations must always be evaluated on a frozen compiled SQLite store.
- **Mode A vs. Mode B equivalence & euphemistic correction persistence (48-turn open fixture)**: On `tests/fixtures/truespan_v043_mode_ab_48turns.json`, Mode A (`<mr_mem_proposal>` + `admit_or_fallback`) and Mode B (full-managed micro-window) achieved `108/108` (`100.0%`) downstream probe agreement, `12/12` (`100.0%`) recall on both explicit and zero-hard-verb euphemistic updates, `6/6` (`100.0%`) terminal `forgets` physical sealing, `0` tag leaks, and `96.3%` (`52/54`) fast-path compiler LLM savings. In controlled Guardrail-1 NOOP-leak injection (`6/6` euphemistic turns forced to `action="noop"`), stale state persisted across `+1/+3/+6` (`100%`) until a natural follow-up re-statement healed `6/6` (`100%`).

### 5. Fine-Grained Concurrency Isolation & Atomic Inspiration Delivery Interlock (`v0.4.3`)（细粒度三锁并发与灵感投递原子闭锁）

- `TrueSpanV41Service` separates synchronization into three orthogonal locks: `_state_lock` (`RLock`, strictly memory snapshots and short local SQLite WAL commits with zero outbound network/LLM I/O), `_compile_lock` (`Lock`, serializes `add()` window commits without blocking `search()`), and `_sleep_lock` (`Lock`, serializes `sleep()` without blocking `search()` or `add()`).
- `sleep(discover_inspirations=True)` executes external LLM verification outside `_state_lock` and revalidates live `H1` canonical support inside `_state_lock` before committing any derived `Stretch` or `InspirationMaterial`; `SQLiteInspirationStore.consume_for_wake(..., store=..., verify_only=...)` revalidates live `H1` support inside `BEGIN IMMEDIATE` before transitioning `RESERVED -> CONSUMED`, atomically flipping stale records to `INVALIDATED_BY_SUPPORT` (`consumed=False, invalidated_by_support=True`).
- `GET /health` exposes structured `telemetry.inline_proposal` (`admitted_fast_path`, `admitted_auto_repair`, `fallback_total`, `fast_path_rate`, and `by_reason`) so upstream Mode A degradation is directly observable. See [TRUESPAN_V043_CONCURRENCY_VARIANCE_EQUIVALENCE_AUDIT_20261215.md](TRUESPAN_V043_CONCURRENCY_VARIANCE_EQUIVALENCE_AUDIT_20261215.md).

### 6. Path B Sidecar Substrates, Memory Metabolism & Zero-DDL Read-Only Search (`2026-12-24`)（Path B 侧车底座、记忆代谢与只读零 DDL 检索）

- **Zero-touch canonical core**: All Path B capabilities (`epistemic_store.py`, `epistemic_classifier.py`, `line_projection.py`, `thread_modes.py`, `metabolism_store.py`, `memory_metabolism.py`, `semantic_frame.py`, plus `cognition_*.py`) persist strictly in isolated WAL sidecar tables without modifying `docs/LCE_FROZEN.md` or v4.1.1's 9 canonical tables (`storage_sqlite.py`), and cascade-purge atomically inside `purge_truespan_store()`'s single SQLite write transaction.
- **Memory-side epistemic & terminator isolation (`LCE_FROZEN.md §4.1`)**: Epistemic stances, morning-evening terminator state (`when`/`status`/`settles`), and dual-axis evolution (`STATE_CHANGE` vs. `CORRECTION_RETRACTION`) remain strictly memory-side; raw spans and SB texts are never mutated with synthetic `[SUPERSEDED_BY]` / terminator text tags. Active heads surface ahead of superseded ancestors via chain-preserving `updates`-DAG score propagation (`order_readout_by_active_heads`), and only explicitly persisted retractions (`explicit`/`inline_proposal`/`compiler`) suppress old evidence (heuristic/regex retractions demote rank only).
- **Provenance isolation & zero-DDL read-only mounts**: `subagent:*` writes default to `PROVISIONAL` (`sb_provenance`) and are blocked (`blocked_prov`) from superseding human truth, polluting standing constraints, triggering `span_dedup` over verified spans, or backing `guardrails`; promotion is strictly monotonic (`PROVISIONAL -> PROMOTED`) under `as_of` anti-hindsight bounds, and `REJECTED` stays terminal while preserving provenance audit columns. All `search()` sidecar reads (`open_readonly_sqlite` / `has_readonly_tables` with `?mode=ro` and `?mode=ro&immutable=1` fallback) execute zero DDL writes on read-only mounted SQLite databases.
- **Shared multi-agent consensus remains outside current `main`**: Cross-agent defeasible consensus pools (RFC/ADR-0003) remain a separate experimental track; `main` continues to enforce per-tenant write isolation and `abstract_only` read projection (including `[REDACTED_MODULE]` scrubbing on guardrail path segments).

## Extraction provenance

The standalone subsystem originated from Mind Runtime
`main@18d9275175ed6781962164e530efe4433e29ac7f`. Historical identities should
only be preserved where they remain semantically valid under ADR-0001.
