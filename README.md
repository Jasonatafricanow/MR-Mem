# MR-Mem

[中文说明](README.zh-CN.md)

[![quality](https://github.com/Jasonatafricanow/MR-Mem/actions/workflows/quality.yml/badge.svg?branch=main)](https://github.com/Jasonatafricanow/MR-Mem/actions/workflows/quality.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![AML 2026](https://img.shields.io/badge/AML%202026-59.78%20%C2%B7%20rank%2026-555)
[![M8ven Score](https://m8ven.ai/badge/mcp/jasonatafricanow/mr-mem)](https://m8ven.ai/mcp/jasonatafricanow/mr-mem?s=readme)
[![Official MCP Registry](https://img.shields.io/badge/MCP%20Registry-Official-0A66C2)](https://registry.modelcontextprotocol.io/v0.1/servers/io.github.Jasonatafricanow%2Fmr-mem/versions/latest)

<!-- mcp-name: io.github.Jasonatafricanow/mr-mem -->

**Local-first, source-backed long-term memory for AI agents — raw messages stay the authority, compiled memory stays a traceable projection.**

### Try it in 15 lines (Python 3.12+, zero cloud required)

```bash
git clone https://github.com/Jasonatafricanow/MR-Mem.git && cd MR-Mem
pip install .
mr-mem-mcp                          # stdio MCP server (embedded SQLite WAL, zero API keys needed for raw search)
```

Or wire directly into any MCP client (`Claude Desktop`, `Cursor`, `Claude Code`, `Antigravity`):

```json
{
  "mcpServers": {
    "mr-mem": {
      "command": "mr-mem-mcp",
      "env": { "MR_MEM_DATA_DIR": "~/.mr-mem" }
    }
  }
}
```

### Why MR-Mem? (Design & Measured Baseline)

| Dimension | Typical Cloud / Summary-Only Memory | **MR-Mem (`v0.4.4`, TrueSpan)** |
| --- | --- | --- |
| **Deployment & Privacy** | Hosted API or vector DB required | **100% local SQLite WAL** (`per_user` isolation); cloud LLM optional |
| **Source Authority** | Summaries overwrite raw context; numbers & dates drift | **Raw text stays authoritative**; bidirectional `SB ↔ raw span` pointers pull exact quotes back |
| **Conflict & Forgetting** | Silently overwrites or leaks forgotten facts in adjacent chunks | **Surfaces contradictions with both quotes**; physical sealing (`is_sealed=1`) + co-located `[REDACTED]` (`18/18` zero-leak probes) |
| **Public Benchmark & Cost** | Often opaque or per-turn heavy LLM pipelines | **AML 2026 Full track: `59.78` overall (rank 26; D1 & D2 governance tied 4th) at `¥135` total spend**; `Real-30` saves `93.36%` context tokens |
| **Honest Boundaries** | Rarely documented | Default encoder tuned for **Chinese & mixed ZH/EN** (pure-EN requires `BAAI/bge-m3` re-embed); Path B active inspiration still in silent observation |

---

### How it works

MR-Mem stores every message as raw evidence, compiles conversations into **minimal complete semantic blocks** (**SB**s — enough context to avoid taking words out of context without collapsing distinct turns of an argument into a stretch summary; secondary numbers, code and dates stay in the raw text), and projects each SB into a dual-subspace point cloud: `V_matter` (proposition stripped of conversational framing) and sparse `V_logic` (domain-agnostic causal, contractual or strategic relational patterns). Windows close at natural breakpoints, cutting progression into **stretches** summarized once as cause → who → when → what → outcome, while two-scale spatial geometry (fine SB mutual-kNN + closed stretch centroids, zero LLM calls) gathers cross-session threads. Questions are answered through **SB ↔ raw bidirectional pointers**: raw piece hits resolve upward to their SBs, hit SBs pull back exact source spans (`own`, `pasted` attachments and `standing` preferences), assistant verbosity is down-weighted before retrieval pool truncation, and named human peers in group chats stay intact.

```text
raw messages (human / named peers / down-weighted AI) ──BM25 + vectors (RRF)──▶ raw evidence (P1)
   │ compile in natural-breakpoint windows (≤ 2 calls/window), slicing spans & two-way pointers
   ▼
SB: minimal complete unit ◀──two-way index (own / pasted / standing)──▶ exact raw spans
   ├─▶ V_matter (propositional) ──▶ stretches (cause→who→when→what→outcome) ──▶ Line / Tree (Path B)
   └─▶ V_logic (sparse relational) ──▶ cross-domain structural discovery (/discover, logic_k)
```

**One example, end to end** (message text made up; field names and the note text are the real ones from [`compiler.py`](src/mr_mem_aml/compiler.py), [`line_read.py`](src/mr_mem_aml/line_read.py) and [`decision.py`](src/mr_mem_aml/decision.py)):

```text
raw      r12 [2026-03-02 10:05 Person] Test coverage is at 65% now.
         r87 [2026-03-20 16:40 Person] Up to 78% after the refactor.
compile  SB = CompiledBlock(content="Person tracks the project's test coverage",
                            source_record_ids=("r12", "r87"))    # numbers stay in the raw text
ask      "What is my test coverage now?" → raw hits r12, r87 → their SB → both lines, with times
D1       answer "78%": the newer statement wins; r12 is still stored, nothing was overwritten
ask      "Have I ever set up CI?" → r40 "I set up CI last week" · r95 "I've never set up CI"
D2       readout opens with "[Note from the memory search: … the person's own messages disagree]"
         + both quotes; memory shows the conflict and does not pick a winner
```

| | |
|---|---|
| **Where it was tested** | AML 2026 Round 2, Full track (official leaderboard 2026-11-19: overall **59.78**, rank 26; memory governance D1 and D2 both tied 4th; see [below](#aml-2026-results-and-cost)); `Synthetic-Life-Quant v1.1.1` (`n = 60`, 120-pack double-blind); frozen Gen-1 `BEAM-100K` (`n = 60`) + `PM2-32K` (`n = 62`) 2-Pass same-ruler audit; `Real-30` (`n = 3` time-cutoff directional compression check); and `Companion-18` (`n = 18` production adversarial regression probe) |
| **What is on `main` / `dev` (`v0.4.4`)** | Unified `TrueSpan v0.4.4` engine (`main == dev` at release `v0.4.4`): co-located span forgotten-entity readout redaction (`colocated_redaction.py`, masking forgotten-only phrases with `[REDACTED]` without touching `segmenter.py` or active siblings), three-lock concurrency split (`_state_lock / _compile_lock / _sleep_lock`, zero network/LLM I/O under `_state_lock`), bit-exact inverted-index BM25, `O(Δ)` incremental WAL commits, atomic `BEGIN IMMEDIATE` H1 revalidation on `consume_for_wake` (`100/100` race interception), structured `GET /health` `telemetry.inline_proposal`, dual-mode host-inline `<mr_mem_proposal>` and full-managed `Stage 1–7` HTTP/MCP service, `source_kind` slicing, `forgets -> is_sealed = 1` physical sealing + on-demand `[FORGET]` tombstones, `contradicts` dual-active reconciliation, whitened null-distribution retrieval with `< 150`-block continuous scaling, independent `standing_blocks` (`<= 1,200c`) slot, `time_from / time_to / include_noop` episodic replay, optional `gemini-decision-1` zero-output abstention bypass (default `off`), `per_user` SQLite WAL isolation, and offline `reembed_truespan_sqlite.py` |
| **How it got here** | [Research log](docs/DEVLOG.md) — what was built, what was dropped and why |
| **Design & Audits** | [Frozen definitions](docs/LCE_FROZEN.md) · [Architecture & boundaries](docs/ARCHITECTURE.md) · [Gen-2 config guide (v0.4.4)](docs/CONFIG_GUIDE_V41.md) · [v0.4.3/v0.4.4 concurrency, variance & Mode A/B audit](docs/TRUESPAN_V043_CONCURRENCY_VARIANCE_EQUIVALENCE_AUDIT_20261215.md) · [v0.4.1 sealed handover & audit](docs/TRUESPAN_V041_SEALED_HANDOVER_AND_AUDIT_REPORT_20261214.md) · [122Q same-ruler audit](docs/GEN2_ON_GEN1_122Q_SAME_RULER_AUDIT_20261214.md) · [Technical report](docs/TECHNICAL_REPORT.md) |

| Branch | What it holds |
|---|---|
| `main` | Current measured release trunk (`v0.4.4`), aligned with `dev` at release |
| `dev` | Active integration trunk (synced with `main` at `v0.4.4`; experimental switches default off) |
| `feat/aml-20261013` | Frozen AML 2026 Round 2 submission snapshot (historical baseline) |

Scores are development measurements on public data and one official run, not independent
validation.

## Product Quickstart (v0.4.4)

### Installation & optional extras

MR-Mem `v0.4.4` installs cleanly with zero git dependencies on Python 3.12+:

```bash
pip install .                # core package + MrMemClient + mr-mem-mcp
pip install ".[aml]"         # HTTP memory server (numpy + qdrant-client)
pip install ".[vector]"      # optional local vector adapters (qdrant-client + fastembed)
pip install ".[dev,aml]"     # development & test tooling (pytest + ruff)
```

### Dual integration modalities (Stage 5 inline vs. full-managed TrueSpan)

MR-Mem exposes two explicit integration modalities so hosts do not have to choose between an inline semantic authority and a standalone sidecar engine:

- **Mode A — Host-Driven Inline / Stage 5 Canonical Admission (architecture design choice)**: When a host already runs an online reasoning model (for example Mind-Runtime Body emitting `<mr_mem_proposal>` alongside its turn reply, or a host calling `SemanticAdmissionService.admit` with verified `SourceRef` metadata), the host supplies semantic proposals and MR-Mem executes deterministic `contract.py` set-bijection validation, lifecycle state settlement (`updates`, `contradicts`, `forgets`), and durable admission with zero extra compilation LLM calls on the fast path (`96.3%` fast-path hit rate and `108/108` `100%` downstream probe equivalence against Mode B on the open 48-turn fixture, with `GET /health` `telemetry.inline_proposal` reporting `admitted_fast_path / admitted_auto_repair / fallback_total / by_reason`). Failed or malformed inline proposals degrade cleanly to the incremental compiler fallback.
- **Mode B — Full-Managed TrueSpan Engine (HTTP `/v1/memory/{add,search,sleep}` & `mr-mem-mcp`)**: When mounted as a standalone sidecar service or MCP server, MR-Mem internally executes `Stage 1–7`: `segmenter.py` `source_kind` slicing (`user_authored`, `pasted_external`, `tool_log`, `longform_essay`) -> cold/hot window compilation and `close_orphan_assistant_evidence` -> SQLite WAL admission (`SQLiteTrueSpanRepository`) -> whitened null-distribution retrieval, independent `standing_blocks` (`<= 1,200c`), on-demand `[FORGET]` tombstones, and episodic time-window replay (`time_from`, `time_to`, `include_spans`, `include_noop`).
- **Upstream compilation dependency boundary (known limit)**: In Mode B, `raw_fallback_z = 5.30` provides a verbatim safety net for unsealed isolated facts that were not bound to an active SB, but broad zero-lexical-overlap user-profile coverage (such as implicit preference multiple-choice benchmarks) and implicit forget tagging remain bounded by upstream compilation contract quality.

### CLI entrypoints (`pyproject.toml`)

- **`mr-mem-aml`**: standalone HTTP memory server (container listens on `:8765`). Supports both Gen-2 `truespan_v41` routes (`POST /v1/memory/add`, `POST /v1/memory/search`, `POST /v1/memory/sleep`, `POST /v1/memory/purge`, `/v1/memory/inspirations/{reserve,consume,release,dismiss}`, `GET /health`) and backward-compatible legacy routes (`POST /add`, `POST /search`, `POST /discover`, `POST /admin/flush`, `POST /admin/purge`, and read-only export endpoints `POST /v1/export/{memories,segments,evidence}` consumed by [Atlas](https://github.com/Jasonatafricanow/Atlas) and [facetide-mcp](https://github.com/Jasonatafricanow/facetide-mcp)).
- **`mr-mem-mcp`**: standard stdio MCP server (`mr_mem.mcp_server:main`) supporting both embedded SQLite and remote HTTP `truespan_v41` modes (exposing `memory_add`, `memory_search` with `time_from / time_to / include_spans / include_noop / overview_mode`, and `memory_sleep`).

### Python & JavaScript SDKs (`MrMemClient`)

Zero-dependency official clients ship in `src/mr_mem/client.py` (Python) and `sdk/js/index.mjs` (`@mr-mem/client`, Node.js 20+):

```python
from mr_mem.client import MrMemClient

client = MrMemClient("http://127.0.0.1:8882", user_id="default", token="<token>")
client.add_turn("We moved the release window to Friday.", "Noted.", session_id="s-1")
hits = client.search("When is the release window?", top_k=5)
```

```js
import { MrMemClient } from "./sdk/js/index.mjs";

const client = new MrMemClient({ baseUrl: "http://127.0.0.1:8882", userId: "default", token: "<token>" });
await client.addTurn("We moved the release window to Friday.", "Noted.", { sessionId: "s-1" });
const hits = await client.search("When is the release window?", { topK: 5 });
```

### Docker deployment

Build and run the standalone HTTP memory service with the root `Dockerfile` (entrypoint `scripts/container_entrypoint.py`, persistent data volume `/var/lib/mrmem`, port `8765`, built-in `GET /health` healthcheck):

```bash
docker build -t mrmem-truespan:v0.4.4 .
docker run -d --name mrmem-truespan \
  -p 127.0.0.1:8882:8765 \
  -v mrmem-data:/var/lib/mrmem \
  -e MRMEM_AML_TOKEN="<token>" \
  -e MR_MEM_ENGINE_MODE="truespan_v41" \
  -e MR_MEM_SQLITE_PATH="/var/lib/mrmem/truespan_v41.sqlite" \
  -e MR_MEM_SCOPE_MODE="per_user" \
  -e MR_MEM_COMPILE_PROFILE="companion" \
  -e MR_MEM_TRUESPAN_DECISION_MODE="off" \
  -e HF_HUB_OFFLINE="1" \
  -e MR_MEM_TZ_MINUTES="480" \
  mrmem-truespan:v0.4.4
```

| Environment variable | Default / Example | Purpose |
|---|---|---|
| `MRMEM_AML_TOKEN` | *(required)* | Bearer token for HTTP API authentication |
| `MR_MEM_ENGINE_MODE` | `legacy` (`truespan_v41` for Gen-2) | Selects Gen-2 `TrueSpan v0.4.4` SQLite WAL engine or legacy AML server |
| `MR_MEM_SQLITE_PATH` | `/var/lib/mrmem/truespan_v41.sqlite` | SQLite WAL store path for `truespan_v41` mode |
| `MR_MEM_SCOPE_MODE` | `per_user` | Tenant isolation mode applied at startup before key checks (`per_user` isolates SQLite files and whitening baselines) |
| `MR_MEM_COMPILE_PROFILE` | `legacy` (`work` / `companion` / `legacy`) | Default compile profile (`work` and `companion` enforce `raw_base=true`; overridable per scope via `MR_MEM_SCOPE_PROFILES_JSON` or `X-MRMem-Compile-Profile`) |
| `MR_MEM_TRUESPAN_DECISION_MODE` | `off` (`off` / `uncertain` / `always`) | Optional `gemini-decision-1` zero-output abstention & noise filter (default `off` for 100% local zero-egress retrieval) |
| `MR_MEM_TRUESPAN_DECISION_SMALL_CORPUS_MAX_BLOCKS` | `150` | Active-block threshold below which Gate 0 local blind abstention is disabled so `gemini-decision-1` evaluates candidates directly |
| `MR_MEM_TRUESPAN_COMPILER_API_KEY` | *(optional Paid Tier key)* | Paid Tier zero-retention API key used only when cloud compilation or `decision_mode=uncertain|always` is explicitly enabled |
| `MR_MEM_POLICY_PROFILE` | `production_assistant` | Retrieval & readout policy profile (legacy AML mode) |
| `MR_MEM_LINE_PROFILE` | `elastic` | Line readout profile (`elastic` default in legacy mode) |
| `MR_MEM_COMPILE_BEFORE_SEARCH` | `true` | Flush pending compile window before serving `/search` (`true` / `false`) |
| `MR_MEM_TZ_MINUTES` | `480` | Local timezone offset in minutes (e.g. `480` for UTC+8) |

## AML 2026: results and cost

AML compares memory systems only: the platform writes conversations through Add, calls
Search per question, and answers and grades with a model and prompt it locks. Every entry
answers with the same model; what differs is the material the memory hands over, and what
it costs to produce it.

**Official leaderboard (Full track, published 2026-11-19)**

| | Score | Position |
|---|---|---|
| Overall | **59.78** | 26th; 5th place is 62.28, 2.50 ahead |
| A Explicit fact recall | 61.93 | |
| B Relations and multi-hop reasoning | 57.68 | |
| C Time and event sequence | 56.59 | |
| D1 New value overrides old | 77.6 | tied 4th |
| D2 Contradiction resolution | 76.4 | tied 4th |

The evaluation ended on 11-04 and the leaderboard came out on 11-19 after the platform
re-graded. The preliminary average shown when our run finished on 11-02 was 54.37
([technical report §4.1](docs/TECHNICAL_REPORT.md), in Chinese); the leaderboard is the
final figure.

**Cost**

| | Submitted configuration |
|---|---|
| Suite size | Textual Memory track: 6,000+ evaluation instances, about 300M tokens ([official description](https://github.com/AML-memory/agent-memory-leaderboard)) |
| Compiler | DeepSeek v4.1 flash (1017), at most 2 calls per window |
| Embeddings | qwen3.7-text-embedding-flash, cached locally |
| Spend | compiler about ¥130 + embeddings about ¥5 ≈ **¥135** (about ¥0.45 per million tokens of the suite) |
| Run | a free cloud instance (7.8 GB RAM), 31 h 39 min |

The estimate during development was ¥3,000–5,000. The saving comes from the structure,
not from doing less:

- **What was understood once is not understood again.** The understanding is kept at
  compile time (SBs, stretch summaries); Search hands over those products instead of having
  a model reread the raw text for every question.
- **An SB carries the gist; details stay in the source.** An SB says who did what about
  which matter; numbers, code and steps are not copied in but reached by two-way index.
  Compiler output stays short (BEAM held-out set: 660k input tokens produce 40k output tokens).
- **Windows close at natural breakpoints, at most two calls each.** Step 1 cuts SBs and raw
  spans; Step 2 runs only when a natural breakpoint or open-stretch soft cap is reached and
  writes each closed stretch's summary once, never rewritten.
- **Search calls no compiler model.** Readout is retrieval plus following the index;
  embeddings are cached by text hash, so restarts and repeated text cost nothing.

**Post-competition evolution: from source recovery to bidirectional precise readout (`main` → `dev`)**

Post-mortem analysis showed the main loss on explicit recall was in readout: nine in ten gold
evidence items reached the readout, but only four in ten arrived as original words
([technical report §5.2](docs/TECHNICAL_REPORT.md)). Two stages addressed this without
increasing compile cost:

1. **Source recovery and anchor precision (on `main`):** Anchor SBs return with the source
   words they point to while Line-extended steps stay single-line. Gold raw delivery rose
   from 51.8% → **89.4%** on BEAM 100K held-out (P1 top 100: 79.4%) and 65.9% → **98.2%** on
   PersonaMem-v2 32K.
2. **Dual-subspace geometry, complete two-way pointers and assistant down-weighting (on `dev`):**
   - **Structure & spatial layer:** Calibrated SBs as minimal complete semantic units,
     separated `V_matter` (removing conversational framing anisotropy) from sparse `V_logic`
     (enabling `/discover` across stretches sharing underlying causal or strategic patterns),
     added zero-LLM two-scale spatial gathering (Path B), and added multi-speaker interleaved
     conversation support.
   - **Precise readout & AI down-weighting:** Normalized generic speaker tags so assistant
     turns are pre-filtered before retrieval pool truncation, reconnected downward pointers
     for `pasted` documents (coalescing consecutive chunks cleanly) and `standing`
     preferences, and prevented defective prior AI turns from polluting document-rich human
     SBs. Across four heterogeneous dev suites (BEAM 500K, PM2 128K, CLBench, CLBench-Life;
     zero recompilations, fixed `gemini-4-hydrogen-low` reader), deterministic gold raw
     delivery reached **33/33 (100%)** (vs P1@10 63.6%, P1@30 81.8%), long-chat AI raw noise
     dropped **72%**, and E2E score reached **53.45** overall / **60.00** on clean items (vs
     P1 36.21 / 42.00).

**Known limits (historical `feat/aml-20261013` snapshot vs. current `TrueSpan v0.4.2`).** 59.78 is the platform's re-score of the frozen `feat/aml-20261013` submission; post-competition changes are not in that score. In that early `feat/aml-20261013` submission, the weakest preliminary sub-scores were personalization and care (E, 47.21: preference following 48.42, background and health 46.28) and deletion and forgetting (D3, 20.00), because forget requests in `feat/aml-20261013` were only split out by keyword rather than hard-filtered at retrieval time (see [technical report §4.1 and §6.4](docs/TECHNICAL_REPORT.md)). In current **`TrueSpan v0.4.2`**, `forgets` enforces physical hard filtering (`is_sealed = 1` on both user source spans and adjacent assistant echoes, blocked across normal retrieval, `raw_fallback_z`, and time-window replay) plus on-demand zero-verbatim third-person `[FORGET]` tombstones; explicit `standing=True` blocks are served in an independent `<= 1,200c` slot evaluated inside `decision_filter`. Unmarked implicit preferences and unflagged forget turns still depend on upstream compilation coverage (see [122Q same-ruler audit §5](docs/GEN2_ON_GEN1_122Q_SAME_RULER_AUDIT_20261214.md)).

**Reading the result.** 59.78 on AML Full is 2.5 points from the top five, and both governance
sub-scores are among the leaders; the spend is a public, reproducible number (¥135 for the
Full track, code and configuration on
[`feat/aml-20261013`](https://github.com/Jasonatafricanow/MR-Mem/tree/feat/aml-20261013)).
No cost-effectiveness optimum is claimed here — just one concrete point for comparison.


## Start here

Python 3.12+ and Git are required. From the repository root:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -e ".[aml,lce]"
python scripts/smoke_offline.py
```

Installation downloads dependencies. The smoke test uses synthetic messages, temporary
storage and loopback HTTP only: **no model calls or model charges**. It checks Add, Search
and user isolation, not semantic quality. Core-only users can install with `pip install -e .`.

To connect real providers, copy `examples/runtime.aml-lce.json` to `runtime.json`, edit the
endpoints/models for your account and set the named environment variables. `.env.example`
lists names only; `.env` files are not loaded automatically. Set `MRMEM_AML_TOKEN` to your
own service access token, then run `mr-mem-aml serve --config runtime.json`. Clients use
`Authorization: Bearer <service-token>`. Default binding is loopback.

Provider-backed Add/Search and `check` may incur charges. `check --check-decision` also
probes the optional decision provider. `/health` itself is passive. Decision failures and
the default 15-second total deadline leave the ordinary retrieval response available.
Remove `decision` from the configuration to disable that provider.

See [deployment](docs/AML_SUBMIT_LCE.md), [HTTP/configuration](docs/AML.md),
[frozen definitions](docs/LCE_FROZEN.md), and [privacy](SECURITY.md).
Reported benchmark scores are development measurements, not independent validation.

For development: `pip install -e ".[dev,aml,lce]"`, then `ruff check src tests`,
`python -m pytest tests`, and `python scripts/smoke_offline.py`.

## Repository map

| Path | What it is |
|---|---|
| `src/mr_mem/memory` | MemoryCore: canonical semantic memory, admission through SourceRefs, BM25 / vector / RRF retrieval, Threads |
| `src/mr_mem/integrations`, `src/mr_mem/lce` | Path A: mature Threads and complete cognition handed to LCE Lines; one unified read path |
| `src/mr_mem_aml` | The AML service: raw & two-way pointer store, natural-breakpoint gated compiler (dual-subspace `matter`/`logic` SBs, stretches), Line tree & two-scale spatial gathering, precise readout (`line_read.py`), HTTP server (`/add`, `/search`, `/discover`, `/admin/flush`, `/health`) |
| `tests/` | Contract and regression tests for the above |
| `docs/` | Design, decisions, reports — start from the [documentation map](docs/README.md) |

## Production Security Dataflow, Economics, Empirical Scope & Open Boundaries (Gen-2 / TrueSpan v0.4.4)

### Local vs. cloud trust boundary

1. **100% local, zero-egress baseline**: Local vector encoding (`BAAI/bge-small-zh-v1.5`, 512-dim ONNX with `HF_HUB_OFFLINE=1`), SQLite WAL persistence (`SQLiteTrueSpanRepository`), and default retrieval (`MR_MEM_TRUESPAN_DECISION_MODE=off`) execute entirely inside the local process with zero outbound network traffic.
2. **Optional cloud egress safeguards**: Outbound API requests occur only when optional cloud lightweight compilation or `MR_MEM_TRUESPAN_DECISION_MODE=uncertain|always` (`gemini-decision-1`, zero output tokens) is explicitly enabled. Every outbound and multi-tenant boundary is enforced through:
   - **`security.py`**: pre-storage ingress secret scanning (HTTP 400 rejection with zero disk persistence when `reject_on_secret=True`) and pre-egress credential/PII scrubbing (`scrub_egress_text`).
   - **`tenant_pool.py`**: `per_user` isolated SQLite databases and independent whitening baselines (`corpus_mean_blob`).
   - **`purge.py`**: `/v1/memory/purge` reference-counted cascading deletion with physical byte zeroing across SQLite and WAL.
   - **`AuditLedger`**: tamper-evident zero-plaintext SHA-256 hash-chained audit log.
   - **Paid Tier zero-retention requirement**: Any cloud compilation or `gemini-decision-1` deployment handling private conversations must bind a Paid Tier API key with zero data retention.

### `Gemini Decision 1` (`gemini-decision-1`) billing, no-caching property & break-even economics

- **Native API billing property (design fact)**: `gemini-decision-1` evaluates `has_relevant_evidence` and per-candidate `rel_<global_id>` probabilities in one forward pass with **zero output tokens** billed at **`$0.10 / 1M` input tokens**. The Decisions API does **not** support Context Caching or Batch discounts.
- **Gate 1 local high-significance bypass**: In `uncertain` mode, queries with `max_z >= 6.5` and no explicit temporal/location anchor or verification-question cue skip the cloud call completely (`0` cloud calls, `0 ms` cloud latency). For stores with `active_block_count >= 150`, `fallback_argmax_used == True` also short-circuits locally at Gate 0 (`0` cloud calls); for small stores (`< 150` active blocks), Gate 0 local blind abstention is disabled in `v0.4.2` so `gemini-decision-1` inspects candidates directly.
- **Measured billing & net break-even threshold (empirical results)**:
  - Sealed `SLQ-60` (`n = 60`, 1-pass deterministic readout, `1,061` blocks): `uncertain` retained `60/60 (100%)` answerable queries (`SpRec = 0.7425` vs `off 0.7480`, `FullQ = 30/60`) at a total gate bill of **`$0.0228 / 60` queries** (mean ~`3,800` input tok = **`$0.00038`/query**), reducing downstream readout by **`6,437` tok/query** (`19,919 -> 13,482`, `-32.3%`, `734` DAG edges preserved, `0` errors).
  - Frozen `122Q` (`n = 122`, `v0.4.2 bge-m3`, `uncertain`): total gate bill **`$0.01574 / 122` queries** (`157,369` input tok, `0` errors).
  - **Net cost break-even**: Derived from the `SLQ-60` benchmark trigger distribution (`6,437` downstream tok saved per `$0.00038` gate spend), enabling `uncertain` is net cost-saving whenever the downstream answering model's uncached input price exceeds **`$0.06 / 1M` tokens** (long-horizon live natural-traffic trigger-rate distributions are tracked separately).

### Empirical scope labels vs. unverified open boundaries (`v0.4.2`)

- **Empirical measurements (strictly scoped)**:
  - **`SLQ-60` (`n = 60`, `1,061` blocks, Chinese/bilingual)**: 120-pack double-blind independent judge `82.76%` vs `P1+ 69.64%` (`+13.12 ± 4.19 pp, t = +3.13`), `0/60` stale-claim errors; `v0.4.2` preserves 60/60 bit-identical readout on `N >= 150` stores.
  - **`Companion-18` (`n = 18`, live 2,702-block store)**: **production deterministic adversarial regression probe** (not a large-scale statistical benchmark) — `v0.4.2` `uncertain` achieves `Abstain F1 = 0.957` (`Answerable 6/6`, `OOD 6/6`, `Adversarial 5/6`; up from `0.909` in `v0.4.1`).
  - **`Real-30` (`n = 3` time cutoffs)**: **qualitative/directional compression check** (`K3` saves `93.36%` context, `28,433` vs `428,437` tok, while anti-hallucination score `12.5 vs 12.0` does not lose to full-raw stuffing). Private raw personal transcripts remain in the private local repository; only anonymized aggregate metrics and mechanism code are published.
  - **Frozen Gen-1 `122Q × 2-Pass` same-ruler audit (`BEAM-100K n = 60` + `PM2-32K n = 62`, `gemini-4-hydrogen-low`)**: zero-recompilation 3-tier attribution (`v0.4.1 ZH -> v0.4.2 ZH -> v0.4.2 BAAI/bge-m3`) raised total score from `33.00 / 30.07` to `42.49 / 41.07` (`+9.49 ± 3.56, t = +2.66` / `+11.00 ± 3.57, t = +3.08`) and `43.99 / 44.34` (`+10.99 ± 4.62, t = +2.38` / `+14.27 ± 4.38, t = +3.25`). With offline `BAAI/bge-m3` re-embedding on five hundred-block-scale English test stores, `BEAM-100K` reached `49.44 / 48.49`, a level statistically indistinguishable from the raw-text baseline `P1` (`49.26`, `|t| <= 0.17`), while the remaining `-18.68 ~ -19.03` gap (`t = -4.16 ~ -4.82`) vs `Gen-1 Arm 10b (63.02)` was isolated to `PM2-32K` broad-profile compilation breadth (`1–2` `standing` blocks / `1.7k–4.0k` chars vs `Arm 10b` `18.0k` chars).
  - **Compilation variance & coarse-grained ablation boundary**: Pre-compilation span boundaries are sliced purely deterministically by `segmenter.py` (zero segmentation sampling variance). However, both `122Q` 2-Pass and `SLQ-60` (`82.76%`) forward/reverse blind evaluations measure answering and judging variance **conditioned on a single temperature-0.0 compiled SQLite store**; cross-seed multi-run recompilation variance has not yet been quantified separately. Fine-grained sub-module ablations are anchored on deterministic `SpRec`, while end-to-end QA net gains represent coarse-grained full-package attribution.
- **Language, small-corpus & scaling open boundaries (unverified in `v0.4.2`)**:
  - Default retrieval combines `BAAI/bge-small-zh-v1.5` (sliding-window pooled 512d ONNX) with mixed CJK/ASCII BM25 (`tokenize_mixed`), tuned for Chinese and mixed Chinese/English code, engineering, and daily dialogue corpora. Pure-English or multilingual deployments must switch to a matching encoder and run full offline recomputation of `embed_vectors` and `corpus_mean_blob` (`scripts/reembed_truespan_sqlite.py`); vectors from different encoders must never be mixed in one cosine space.
  - The `v0.4.2` `< 150`-block continuous scaling (`b_floor * ln(max(N, 2)) / ln(150)`) and offline `BAAI/bge-m3` vector recomputation have so far been verified **only** on five hundred-block-scale (`89–111` active blocks) pure-English test stores (`BEAM-100K` / `PM2-32K`), bringing `BEAM-100K` to a level statistically indistinguishable from raw-text baseline `P1` (`|t| <= 0.17`) and isolating the `PM2-32K` broad-profile gap. **Not yet grid-scanned or empirically verified**: Chinese-English cross-lingual retrieval attenuation, monotonicity across the `50 -> 1,000` block transition band, and generalization across other multilingual encoders.

### Path A vs. Path B maturity status

- **Path A (trusted long-horizon evidence retrieval, bitemporal state governance & abstention gate)**: sealed and production-verified through `MR-Mem v0.4.4` (including `60/60` bit-exact `SLQ-60` zero drift, `17.8x` / `12.5x` concurrent `search` P50 speedup under slow `sleep()` LLM load, `100/100` atomic `consume_for_wake` race interception, `K=3 T=0.0` + `T=0.2` cross-run compiler variance decomposition, co-located span forgotten-entity readout redaction raising intermediate `forgets` zero-leak probes to `18/18` `100%`, and `108/108` Mode A vs. Mode B probe equivalence).
- **Path B (sleep-time cross-session cognitive growth, `Stretch` projection & active inspiration)**: hard-gated skeleton (`H1–H4` zero-LLM filters, atomic lease state machine) landed and currently in live natural-traffic silent observation.
- Formal system dynamics, temporal-poisoning assumptions, single-agent dual-active conflicts vs. multi-agent false-consensus isolation, and salience/ranking/metabolism partial decoupling (without read-count self-reinforcement) are specified in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Architecture

One-page map (module dependencies, interface contracts, pitfalls already hit): [ARCHITECTURE.md](ARCHITECTURE.md).

MR-Mem is a sidecar: when a host already keeps the conversation, the host's store stays the
authority for the raw text and MR-Mem keeps only what it compiled, with references back.
Standalone (as in AML) it keeps the raw messages itself. The boundaries — what MR-Mem owns,
how sources are admitted, how Thread and LCE consume the same semantic substrate — are in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Path A is described in
[docs/PATH_A.md](docs/PATH_A.md), the AML adapter in [docs/AML.md](docs/AML.md), server
deployment in [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

## WorkBench multi-agent integration

- [设计推导与整体框架：为什么 Sidecar 不拥有任务或 Agent Run](docs/WORKBENCH_DESIGN_RATIONALE.md)
- [Host 用户与 SourceRef 接入契约](docs/WORKBENCH_HOST_CONTRACT.md)
- [WorkBench 总体业务蓝图](https://github.com/Jasonatafricanow/Agent-WorkBench/blob/main/docs/PROJECT_BLUEPRINT.md)

In `v0.4.2`, [Agent-WorkBench](https://github.com/Jasonatafricanow/Agent-WorkBench) integrates directly with MR-Mem's `truespan_v41` (`/v1/memory/{add,search,sleep}`) and legacy (`/add`, `/search`) contracts via its grant-checked `MemoryBridge`, while [Mind-Runtime](https://github.com/Jasonatafricanow/Mind-Runtime) connects through `MrMemClient` (`api_mode="truespan_v41"`) and `TrueSpanInspirationPort` (see Mind-Runtime's [docs/mr-mem-core.md](https://github.com/Jasonatafricanow/Mind-Runtime/blob/main/docs/mr-mem-core.md)). Multi-agent deployments must isolate write namespaces (`agent:<id>:*` or dedicated `per_user` SQLite files) and use read-only or `read_tier="abstract_only"` grants for cross-agent sharing. MemoryCore's frozen architecture remains unchanged.

## Companion Suite (Full-Stack Deployment)

This repository is part of a modular 7-repository personal agent suite. Each component runs standalone, or together via the public Docker Compose stack in [Agent-WorkBench](https://github.com/Jasonatafricanow/Agent-WorkBench) (`deploy/compose.stack.yaml`):

- **Core stack**: [Agent-WorkBench](https://github.com/Jasonatafricanow/Agent-WorkBench) (task SQL authority, dashboard, outbox dispatcher, companion daemon) · [Mind-Runtime](https://github.com/Jasonatafricanow/Mind-Runtime) (wake intent & proactive ledger) · **[MR-Mem](https://github.com/Jasonatafricanow/MR-Mem)** (semantic memory & MCP)
- **Insights profile (`--profile insights`)**: [facetide-mcp](https://github.com/Jasonatafricanow/facetide-mcp) · [Atlas](https://github.com/Jasonatafricanow/Atlas)
- **Health profile (`--profile health`)**: [Statebar-mcp](https://github.com/Jasonatafricanow/Statebar-mcp) · [Nutrition-Tracker-MCP](https://github.com/Jasonatafricanow/Nutrition-Tracker-MCP)

## Status

Research code by one author, developed in the open. `main` holds the measured version;
`dev` carries work in progress behind switches that default off. What was tried, kept and
dropped is in the [research log](docs/DEVLOG.md). Released under the [MIT License](LICENSE).

---

*If MR-Mem helps your agent stay grounded without cloud lock-in, consider giving the repo a ⭐ so more builders can find it.*
