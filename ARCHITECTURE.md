# MR-Mem architecture (one-page map)

A short map for someone about to change the code: which module depends on which, the contracts other
code relies on, and the mistakes this repository has already made once. The full boundary rationale is
in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [ADR-0001](docs/ADR-0001-SIDECAR-MEMORY-BOUNDARY.md),
and [ADR-0003](docs/ADR-0003-DUAL-DEPLOYMENT-SOURCE-AUTHORITY.md); this file does not repeat it.

Checked against `main` (`14e98d9`, post `S0 + R0 + P0–P5.1` orthogonal decoupling) on 2026-12-29.

## 1. Core module dependencies

Two packages live in `src/`. `mr_mem` is the host-neutral, zero-dependency memory core (Topology A
library + stdio MCP / client SDK); `mr_mem_aml` hosts the managed **TrueSpan** SQLite WAL engine
(`src/mr_mem_aml/truespan/`, 26 orthogonally decoupled modules) and HTTP server (Topology B), plus
the frozen Gen-1 AML runtime reference. The `mr_mem` core never imports `mr_mem_aml` (except optional
lazy embedded CLI dispatch in `mr_mem/mcp_server.py`).

```mermaid
flowchart TB
  subgraph core["mr_mem (Topology A core, 0 mandatory deps)"]
    C["contracts<br/>Scope, SyncFields"]
    M["memory<br/>MemoryCore, SemanticAdmission,<br/>CanonicalStore, Thread"]
    I["integrations<br/>HostMemoryEngine, WorkBench adapter"]
    L["lce<br/>Path A line graph, rejection"]
    SDK["client.py &amp; mcp_server.py"]
    M --> C
    I --> M & C
    L --> I & M
  end

  subgraph ts["mr_mem_aml/truespan (Topology B managed SQLite WAL, 26 modules)"]
    SRV["server.py / service.py / tenant_pool.py / security.py / purge.py"]
    D1["D1 Ingest &amp; Compile<br/>segmenter, contract, body_proposal,<br/>compiler_backends, runtime_modes, defer_compile"]
    L1["L1 Canonical Graph &amp; WAL<br/>store (0 numpy), storage_sqlite (11 core tables)"]
    D2["D2 Retrieval<br/>retrieval (human-primary, elastic Top-12), session_search"]
    D3["D3 Stateless Readout<br/>readout, colocated_redaction, decision_filter (opt-in)"]
    D4["D4 Renderer<br/>context_renderer (0 internal imports)"]
    D5["D5/D6 Offline Sleep Sidecars (0 passive load)<br/>sidecar_coordinator, stretch, project_tree,<br/>inspiration_trigger, sleep_protocol, bitemporal_a4r"]
    SRV --> D1 & D2 & D3 & D4
    D1 --> L1
    D2 --> L1
    D3 --> D2 & L1
    SRV -. "lazy sleep / export_timeline / opt-in overview" .-> D5
  end
```

| Module / Subsystem | Owns | Key Boundaries & Imports |
|---|---|---|
| [`src/mr_mem/contracts/`](src/mr_mem/contracts) | `Scope`, `ScopeDomain`, shared sync fields | zero internal imports |
| [`src/mr_mem/memory/`](src/mr_mem/memory) | `MemoryCore`, `SemanticAdmissionService`, canonical store, Threads, optional providers | `contracts` only |
| [`src/mr_mem/integrations/`](src/mr_mem/integrations) | `HostMemoryEngine` (`host_seam.py`), WorkBench `SourceRef` adapter (`workbench_host.py`), Path A ingest/read | `memory`, `contracts` |
| [`src/mr_mem/lce/`](src/mr_mem/lce) | Path A line graph and rejection ledger | `memory`, `integrations`, `contracts` |
| [`src/mr_mem/client.py`](src/mr_mem/client.py) & [`mcp_server.py`](src/mr_mem/mcp_server.py) | Zero-dependency Python HTTP client (`MrMemClient`) and stdio MCP server (`mr-mem-mcp`) | stdlib only (lazy embedded dispatch when local) |
| **TrueSpan L1**: [`store.py`](src/mr_mem_aml/truespan/store.py), [`segmenter.py`](src/mr_mem_aml/truespan/segmenter.py), [`storage_sqlite.py`](src/mr_mem_aml/truespan/storage_sqlite.py) | Zero-`numpy` immutable append-only `StoredSB` (`happened/settles/retracts`), deterministic `Span` (`time_given`), 11 passive core SQLite WAL tables & 5 `verify_integrity()` invariants | `store.py` has 0 `numpy`, 0 locks |
| **TrueSpan D1**: [`contract.py`](src/mr_mem_aml/truespan/contract.py), [`body_proposal.py`](src/mr_mem_aml/truespan/body_proposal.py), [`compiler_backends.py`](src/mr_mem_aml/truespan/compiler_backends.py), [`runtime_modes.py`](src/mr_mem_aml/truespan/runtime_modes.py), [`defer_compile.py`](src/mr_mem_aml/truespan/defer_compile.py) | Forward Immutable SB JSON contract (19 structural regexes, `STATIC_SYSTEM_PREFIX_END`), Mode A `<mr_mem_proposal>` (0-LLM fast path), `agy_sub`/`gemini_batch` backends, full-window + rare-entity wakeup, `"SELF"` forget resolution, same-session date inheritance, hot-tail WAL | no destructive numeric scrubbing; no in-place `extend` |
| **TrueSpan D2**: [`retrieval.py`](src/mr_mem_aml/truespan/retrieval.py), [`session_search.py`](src/mr_mem_aml/truespan/session_search.py) | Human-primary `admitted_span_mask` & `bound_user_sidxs_per_sb`, uniform `subordinate_asst_sidxs_per_sb`, elastic Top-12 (`cond_a` pure-semantic, `cond_b` corpus-wide, `cond_c` strong kernel), `pre_seal_data`, `broad_multi_session`, zero-LLM raw session search | frozen `D2RetrievalResult` contract |
| **TrueSpan D3**: [`readout.py`](src/mr_mem_aml/truespan/readout.py), [`colocated_redaction.py`](src/mr_mem_aml/truespan/colocated_redaction.py), [`decision_filter.py`](src/mr_mem_aml/truespan/decision_filter.py) | Stateless `execute_d3_readout()`, directed anti-backflow closure (unblocking cross-session `after`/`continued_by`), `<=2` top-30 subordinate assistant spans per selected SB, regex-free standing stems + on-demand raw quotes, multi-attr `standing` surgical forget protection + `pre_seal_hits` tombstones, distribution-driven `context_only` timeline skeleton, optional `GeminiDecisionFilter` | 0 locks, 0 `service` imports, 0 D5/D6 sidecar imports |
| **TrueSpan D4 & Service**: [`context_renderer.py`](src/mr_mem_aml/truespan/context_renderer.py), [`service.py`](src/mr_mem_aml/truespan/service.py), [`security.py`](src/mr_mem_aml/truespan/security.py), [`tenant_pool.py`](src/mr_mem_aml/truespan/tenant_pool.py), [`purge.py`](src/mr_mem_aml/truespan/purge.py), [`engine.py`](src/mr_mem_aml/truespan/engine.py) | D4 canonical order `[FORGET] -> [STANDING] -> [CONFLICT] -> [HISTORY] -> [HOT_TAIL]` (zero §4.1 stamps), 3-lock scheduler (`_state_lock`/`_compile_lock`/`_sleep_lock`, `overview_mode="off"` passive default, zero `_utc_now_iso()` timestamp fabrication), ingest secret rejection & egress scrubbing, `per_user` isolation, 6-layer physical purge | `context_renderer.py` has 0 internal `truespan` imports; `service.py` has 0 top-level `tenant_pool` import |
| **TrueSpan D5/D6 (Lazy Offline/Sleep)**: [`sidecar_coordinator.py`](src/mr_mem_aml/truespan/sidecar_coordinator.py), [`stretch.py`](src/mr_mem_aml/truespan/stretch.py), [`project_tree.py`](src/mr_mem_aml/truespan/project_tree.py), [`inspiration_trigger.py`](src/mr_mem_aml/truespan/inspiration_trigger.py), [`sleep_protocol.py`](src/mr_mem_aml/truespan/sleep_protocol.py), [`bitemporal_a4r.py`](src/mr_mem_aml/truespan/bitemporal_a4r.py) | Dispersion-gated opt-in `overview_mode="auto"` (no `MACRO_OVERVIEW_QUERY_RE`), `/v1/memory/export_timeline`, offline/sleep `Stretch`/`StretchLinks` (`Surface-2` cross-domain isomorphism & inspiration discovery), vectorized `ProjectTree`, `H1–H4` inspiration triggers, pull/commit sleep protocol | **0 passive load** during routine `add()` / `search()` (enforced by ratchet) |

Package extras in [`pyproject.toml`](pyproject.toml): `mr_mem` core has **no** required dependencies;
`[vector]` adds Qdrant + FastEmbed, `[aml]` adds numpy + Qdrant, and `[lce]` is an empty compatibility
extra (standalone `lce-core` is no longer a runtime dependency).

## 2. Interface contracts

**Topology A Library (`from mr_mem import ...`)** — public names in [`src/mr_mem/__init__.py`](src/mr_mem/__init__.py):

| Contract | Where | Rule |
|---|---|---|
| Admit semantics | `SemanticAdmissionService.admit(candidate)` in [`memory/semantic_admission.py`](src/mr_mem/memory/semantic_admission.py) | Host passes an accepted `SemanticMemoryCandidate` plus a `SourceRefReader` verifying exact current scoped source metadata. Compiler and source versions are part of immutable identity; conflicting replays fail closed. |
| Invalidate on edit/delete | `CanonicalMemoryStore.invalidate_source(scope, ref, *, deleted=False, at=None)` in [`memory/store.py`](src/mr_mem/memory/store.py) | Invalidates only support with stale revision or tombstone; transition time is first-wins (`transition_known_at`). |
| WorkBench host seam | [`integrations/host_seam.py`](src/mr_mem/integrations/host_seam.py) & [`workbench_host.py`](src/mr_mem/integrations/workbench_host.py); [docs/WORKBENCH_HOST_CONTRACT.md](docs/WORKBENCH_HOST_CONTRACT.md) | One `Scope(USER, user_id)` and one capability (`memory.read` or `memory.write`) per binding; rechecked on every source read. Offline-verified Topology A contract (production cross-process WorkBench runs Topology B HTTP sidecar). |

**Topology B Managed HTTP Service** ([`src/mr_mem_aml/server.py`](src/mr_mem_aml/server.py)):

| Route | Purpose |
|---|---|
| `GET /health` | Liveness, 5-invariant SQLite integrity check, and inline-proposal telemetry; no auth |
| `POST /v1/memory/add` | Idempotent WAL commit (Mode A `<mr_mem_proposal>` fast path, Mode B forward window compile, or `< 50 ms` `defer_compile` hot-tail WAL) |
| `POST /v1/memory/search` | Stateless D2/D3/D4 readout (`[FORGET] -> [STANDING] -> [CONFLICT] -> [HISTORY] -> [HOT_TAIL]`), `as_of` / `occurred_before`, episodic `time_from`/`time_to`, optional `decision_mode` & opt-in `overview_mode` |
| `POST /v1/memory/session_search` | Zero-LLM verbatim / hybrid / regex search over unsealed raw session spans (fail-closed on `is_sealed=1` and `abstract_only`) |
| `POST /v1/memory/sleep`, `/v1/memory/sleep/{prepare,commit}` | Offline consolidation, `Stretch` (`Surface-2`), `ProjectTree`, `Inspiration` pull/commit protocol |
| `POST /v1/memory/export_timeline` | Zero-LLM, non-truncated read-only export of `SB`s, credential-scrubbed `spans` (`abstract_only` hides spans), `Stretch` cards, `StretchLink`s, and `ProjectTree`s |
| `POST /v1/memory/inspirations/{reserve,consume,release,dismiss}` | Atomic `H1`-revalidated inspiration wake lease state machine |
| `POST /v1/memory/purge` | Irreversible six-layer physical cascade deletion & byte zeroing (supports `session_id` / `msg_ids` / `span_ids`) |
| `POST /add`, `/search`, `/discover`, `/admin/flush`, `/v1/export/{memories,segments,evidence}` | Legacy AML & read-only export routes |

Auth: `Authorization: Bearer <t>`, `Authorization: Token <t>`, or `X-Api-Key: <t>` (constant-time
compare). Status codes are part of the contract: `400` bad request, `401` unauthorized, `403` forbidden,
`422` conflicting replay (never `409`), `503` with `Retry-After: 10` for retryable failures, `500`
otherwise. Bodies are capped at 64 MiB.

## 3. Pitfalls already hit

| What went wrong | Fix / record | Guard now |
|---|---|---|
| Path A was rewritten from scratch (PR #18), duplicating the state machine and splitting read authority. | Dropped; ported existing Mind-Runtime design in [#20](https://github.com/Jasonatafricanow/MR-Mem/pull/20). See [docs/DEVLOG.md](docs/DEVLOG.md). | Port existing architecture before reinventing. |
| Invalidated records lacked transition timestamps, breaking `as_of` replay. | [#17](https://github.com/Jasonatafricanow/MR-Mem/pull/17): first-wins `lifecycle_transitions`; pre-#17 DBs fail closed. | `tests/test_native_semantics.py` |
| Hard `Null-Z` abstention thresholds + `primary_sp_mask` assistant blackout + `MACRO_OVERVIEW_QUERY_RE` / `_STANDING_FORMAT_DIRECTIVE_RE` + `sanitize_sb_text_numbers` collapsed 122Q baseline to `47.25`. | `S0 + R0 + P0–P5.1` (`496823b` → `14e98d9`): orthogonal `store/retrieval/readout/context_renderer` split, human-primary / assistant-subordinate, elastic Top-12, directed anti-backflow closure, regex-free standing & timeline skeleton, D4 `[CONFLICT]` + `time_given`, memory-side `happened/settles/retracts`; 122Q fresh-recompile recovered to **`55.97`** (`+8.72`). See [docs/MECHANISM_AUDIT_AND_REPAIR_LOG_20261228.md](docs/MECHANISM_AUDIT_AND_REPAIR_LOG_20261228.md). | `scripts/check_anti_entropy_ratchet.py` (5/5), `tests/test_s0_*`, `tests/test_p0_*`..`test_p5_1_*` |
| Ad-hoc sidecar tables & benchmark-specific stopwords crept into `src/` in earlier experiments. | Removed; hard-gated by automated semantic anti-entropy ratchet (`18` exact `CREATE TABLE` defs, `0` banned fixture literals, `0` passive D5/D6 sidecar load). | `scripts/check_anti_entropy_ratchet.py`, [AGENTS.md](AGENTS.md) |
| Missing message timestamps were silently fabricated with `_utc_now_iso()` and whole multi-attribute `standing` blocks were archived on narrow forgets. | `P2` + `P4` (`2cd2ac7`, `905d45d`): explicit `spans.time_given` (`0` when absent) + surgical partial-forget redaction protecting surviving attributes on multi-attribute `standing` blocks. | `tests/test_p2_standing_and_precision_forgets.py`, `tests/test_p4_conflict_container_and_time_given.py` |

## 4. Rules a change must keep

- **Dual-topology clarity ([ADR-0003](docs/ADR-0003-DUAL-DEPLOYMENT-SOURCE-AUTHORITY.md))**: Topology A (`mr_mem` core) never copies raw transcripts; Topology B (`truespan` managed WAL service/MCP) holds raw `spans` as an isolated local vault. Neither topology ever writes back into host business SQL.
- **No unprompted second online semantic model**: Semantics come from the host (`SemanticAdmissionService` / Mode A `<mr_mem_proposal>`) or Mode B natural-breakpoint compilation.
- **Zero passive sidecar load & strict schema discipline**: Routine `add()` / `search()` must load zero D5/D6 sidecars; `truespan/` stays locked at 18 `CREATE TABLE` definitions (11 core + 7 lazy/audit/sidecar).
- **Zero hardcoded intent/epistemic regexes or benchmark literals in `src/`**.
- **`mr_mem` must not import `mr_mem_aml`** (except lazy embedded CLI dispatch in `mcp_server.py`).

## 中文说明

本文是 MR-Mem 的一页架构地图（校准至 `14e98d9`）：`mr_mem` 是宿主无关、零必需依赖的记忆内核（拓扑 A 嵌入式 `SourceRef` 库、Python/JS 客户端与 stdio MCP 服务）；`mr_mem_aml/truespan/` 是经 `S0 + R0 + P0–P5.1` 正交解耦的 26 模块全托管 SQLite WAL 引擎（拓扑 B，热路径 `store / retrieval / readout / context_renderer / contract / service` 与离线睡眠懒加载 D5/D6 侧车严格隔离）。完整边界见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) 与 [ADR-0003](docs/ADR-0003-DUAL-DEPLOYMENT-SOURCE-AUTHORITY.md)，工程演进见 [docs/DEVLOG.md](docs/DEVLOG.md) 与 [docs/MECHANISM_AUDIT_AND_REPAIR_LOG_20261228.md](docs/MECHANISM_AUDIT_AND_REPAIR_LOG_20261228.md)。
