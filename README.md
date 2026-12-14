# MR-Mem

[中文说明](README.zh-CN.md)

[![quality](https://github.com/Jasonatafricanow/MR-Mem/actions/workflows/quality.yml/badge.svg?branch=main)](https://github.com/Jasonatafricanow/MR-Mem/actions/workflows/quality.yml)
[![privacy](https://github.com/Jasonatafricanow/MR-Mem/actions/workflows/privacy.yml/badge.svg?branch=main)](https://github.com/Jasonatafricanow/MR-Mem/actions/workflows/privacy.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-%E2%89%A53.12-3776AB?logo=python&logoColor=white)
![AML 2026](https://img.shields.io/badge/AML%202026-59.78%20%C2%B7%20rank%2026-555)

**A memory system that keeps what was said as the authority and what it understood as a
traceable projection.** MR-Mem stores every message as raw evidence, compiles conversations
into **minimal complete semantic blocks** (**SB**s — enough context to avoid taking words out
of context without collapsing distinct turns of an argument into a stretch summary; secondary
numbers, code and dates stay in the raw text), and projects each SB into a dual-subspace
point cloud: `V_matter` (proposition stripped of conversational framing) and sparse `V_logic`
(domain-agnostic causal, contractual or strategic relational patterns). Windows close at
natural breakpoints, cutting progression into **stretches** summarized once as
cause → who → when → what → outcome, while two-scale spatial geometry (fine SB mutual-kNN +
closed stretch centroids, zero LLM calls) gathers cross-session threads. Questions are
answered through **SB ↔ raw bidirectional pointers**: raw piece hits resolve upward to their
SBs, hit SBs pull back exact source spans (`own`, `pasted` attachments and `standing`
preferences), assistant verbosity is down-weighted before retrieval pool truncation, and
named human peers in group chats stay intact.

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
| **Where it was tested** | AML 2026 Round 2, Full track (official leaderboard 2026-11-19: overall **59.78**, rank 26; memory governance D1 and D2 both tied 4th; see [below](#aml-2026-results-and-cost)), plus public BEAM, PersonaMem-v2, CLBench and CLBench-Life locally |
| **What is on `main`** | The submitted version plus the first wave of measured post-competition gains: SBs carried with their linked steps, message years written into the readout, and precise readout (dev set 37.1 → 43.1, stable over two answer passes) |
| **What is on `dev`** | Unified LCE & bidirectional precise readout: calibrated SB granularity with `V_matter` / `V_logic` dual subspaces, `/discover` cross-domain pattern discovery, natural-breakpoint stretch gating, multi-speaker interleaved chats, two-scale spatial skeleton (Path B), and full two-way pointer completion + assistant down-weighting (**33/33 = 100%** deterministic gold raw delivery, −72% long-chat AI noise, **53.45** overall / **60.00** clean E2E on fixed `gemini-4-hydrogen-low` vs P1 36.21 / 42.00, zero recompilation) |
| **How it got here** | [Research log](docs/DEVLOG.md) — what was built, what was dropped and why |
| **Design** | [Frozen definitions](docs/LCE_FROZEN.md) · [LCE design](docs/LCE_DESIGN.md) · [technical report](docs/TECHNICAL_REPORT.md) · [v0.4.1 sealed handover & audit](docs/TRUESPAN_V041_SEALED_HANDOVER_AND_AUDIT_REPORT_20261214.md) · [Gen-2 config guide](docs/CONFIG_GUIDE_V41.md) |

| Branch | What it holds |
|---|---|
| `main` | The submitted version plus the first post-competition baseline |
| `feat/aml-20261013` | The AML submission, frozen |
| `dev` | Active trunk (dual-subspace point cloud, two-way precise readout, assistant down-weighting, spatial gathering; experimental switches default off) |

Scores are development measurements on public data and one official run, not independent
validation.

## Product Quickstart (v0.2.1)

### Installation & optional extras

MR-Mem v0.2.1 installs cleanly with zero git dependencies on Python 3.12+:

```bash
pip install .                # core package + MrMemClient + mr-mem-mcp
pip install ".[aml]"         # HTTP memory server (numpy + qdrant-client)
pip install ".[vector]"      # optional local vector adapters (qdrant-client + fastembed)
pip install ".[dev,aml]"     # development & test tooling (pytest + ruff)
```

### CLI entrypoints (`pyproject.toml`)

- **`mr-mem-aml`**: standalone HTTP memory server (container listens on `:8765`). Exposes `GET /health`, `POST /add`, `POST /search`, `POST /discover`, `POST /admin/flush`, `POST /admin/purge`, and read-only export endpoints (`POST /v1/export/memories`, `POST /v1/export/segments`, `POST /v1/export/evidence`) consumed by [Atlas](https://github.com/Jasonatafricanow/Atlas) and [facetide-mcp](https://github.com/Jasonatafricanow/facetide-mcp).
- **`mr-mem-mcp`**: standard stdio MCP server (`mr_mem.mcp_server:main`) for direct mounting into external agent hosts.

### Python & JavaScript SDKs (`MrMemClient`)

Zero-dependency official clients ship in `src/mr_mem/client.py` (Python) and `sdk/js/index.mjs` (`@mr-mem/client`, Node.js 20+):

```python
from mr_mem.client import MrMemClient

client = MrMemClient("http://127.0.0.1:8880", user_id="default", token="<token>")
client.add_turn("We moved the release window to Friday.", "Noted.", session_id="s-1")
hits = client.search("When is the release window?", top_k=5)
```

```js
import { MrMemClient } from "./sdk/js/index.mjs";

const client = new MrMemClient({ baseUrl: "http://127.0.0.1:8880", userId: "default", token: "<token>" });
await client.addTurn("We moved the release window to Friday.", "Noted.", { sessionId: "s-1" });
const hits = await client.search("When is the release window?", { topK: 5 });
```

### Docker deployment

Build and run the standalone HTTP memory service with the root `Dockerfile` (entrypoint `scripts/container_entrypoint.py`, persistent data volume `/var/lib/mrmem`, port `8765`, built-in `GET /health` healthcheck):

```bash
docker build -t mr-mem:0.2.1 .
docker run -d --name mr-mem \
  -p 127.0.0.1:8880:8765 \
  -v mrmem-data:/var/lib/mrmem \
  -e MRMEM_AML_TOKEN="<token>" \
  -e QWEN_PLAN_API_KEY="<compiler-api-key>" \
  -e DASHSCOPE_API_KEY="<embedding-api-key>" \
  -e MR_MEM_SCOPE_MODE="per_user" \
  -e MR_MEM_POLICY_PROFILE="production_assistant" \
  -e MR_MEM_LINE_PROFILE="elastic" \
  -e MR_MEM_DECISION="off" \
  -e MR_MEM_TZ_MINUTES="480" \
  mr-mem:0.2.1
```

| Environment variable | Default / Example | Purpose |
|---|---|---|
| `MRMEM_AML_TOKEN` | *(required)* | Bearer token for HTTP API authentication |
| `QWEN_PLAN_API_KEY` | *(required)* | Compiler model provider API key |
| `DASHSCOPE_API_KEY` | *(required)* | Embedding provider API key |
| `MR_MEM_SCOPE_MODE` | `per_user` | Tenant isolation mode applied at startup before key checks |
| `MR_MEM_POLICY_PROFILE` | `production_assistant` | Retrieval & readout policy profile |
| `MR_MEM_COMPILE_PROFILE` | `legacy` (`work` / `companion` / `legacy`) | Default compile profile (`work` and `companion` enforce `raw_base=true`; overridable per scope or via `X-MRMem-Compile-Profile`) |
| `MR_MEM_LINE_PROFILE` | `elastic` | Line readout profile (`elastic` default) |
| `MR_MEM_DECISION` | `off` | Optional decision reranker switch (`off` / `on`; when `on`, supports `MR_MEM_DECISION_BASE_URL`, `MR_MEM_DECISION_API_KEY_ENV`, `MR_MEM_DECISION_MODEL`) |
| `MR_MEM_COMPILE_BEFORE_SEARCH` | `true` | Flush pending compile window before serving `/search` (`true` / `false`) |
| `MR_MEM_SEARCH_CLOSES_TAIL` | `true` | Allow `/search` to close the open background tail window (`true` / `false`) |
| `MRMEM_COMPILE_CONCURRENCY` | `1` | Max concurrent background compile workers |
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

**Known limits.** 59.78 is the platform's re-score of the submitted run; the post-competition
changes above were made after the run and are not in that number, so their effect on the
answer score waits for the next AML round. The weakest areas in the preliminary sub-scores (the leaderboard does not
publish all of them) are personalization and care (E, 47.21: preference following 48.42,
background and health 46.28) and deletion and forgetting (D3, 20.00): explicit standing instructions are pinned,
but health context and implicit preferences stay in ordinary gist-only SBs (without attached
source text in the submitted run), and forget requests are only split out by keyword rather
than filtered out of retrieval. Details in [technical report §4.1 and §6.4](docs/TECHNICAL_REPORT.md).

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

## Production Security Dataflow, Trust Boundaries & Language Scope (Gen-2 / TrueSpan v0.4.1)

### Local vs. cloud trust boundary

1. **100% local, zero-egress baseline**: Local vector encoding (`BAAI/bge-small-zh-v1.5`, 512-dim ONNX with `HF_HUB_OFFLINE=1`), SQLite WAL persistence (`SQLiteTrueSpanRepository`), and default retrieval (`MR_MEM_TRUESPAN_DECISION_MODE=off`) execute entirely inside the local process with zero outbound network traffic.
2. **Optional cloud egress safeguards**: Outbound API requests occur only when optional cloud lightweight compilation or `MR_MEM_TRUESPAN_DECISION_MODE=uncertain|always` (`gemini-decision-1`, zero output tokens) is explicitly enabled. Every outbound and multi-tenant boundary is enforced through:
   - **`security.py`**: pre-storage ingress secret scanning (HTTP 400 rejection with zero disk persistence when `reject_on_secret=True`) and pre-egress credential/PII scrubbing (`scrub_egress_text`).
   - **`tenant_pool.py`**: `per_user` isolated SQLite databases and independent whitening baselines (`corpus_mean_blob`).
   - **`purge.py`**: `/v1/memory/purge` reference-counted cascading deletion with physical byte zeroing across SQLite and WAL.
   - **`AuditLedger`**: tamper-evident zero-plaintext SHA-256 hash-chained audit log.
   - **Paid Tier zero-retention requirement**: Any cloud compilation or `gemini-decision-1` deployment handling private conversations must bind a Paid Tier API key with zero data retention.

### Language & embedding model boundary

- Default retrieval combines `BAAI/bge-small-zh-v1.5` (sliding-window pooled 512d ONNX) with mixed CJK/ASCII BM25 tokenization (`tokenize_mixed`), tuned for Chinese and mixed Chinese/English code, engineering, and daily dialogue corpora.
- Deployments on pure English or multilingual corpora should replace the embedding model with a matching English or multilingual encoder and run a full recomputation of `embed_vectors` and `corpus_mean_blob` (vectors from different encoders must never be mixed in the same cosine space).

### Path A vs. Path B maturity status

- **Path A (trusted long-horizon evidence retrieval, bitemporal state governance & abstention gate)**: sealed and production-verified through `MR-Mem v0.4.1` (`TrueSpan v4.1.1 / v0.4.x`).
- **Path B (sleep-time cross-session cognitive growth, `Stretch` projection & active inspiration)**: hard-gated skeleton (`H1–H4` zero-LLM filters, atomic lease state machine) landed and currently in live natural-traffic silent observation.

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

In v0.2.1, [Agent-WorkBench](https://github.com/Jasonatafricanow/Agent-WorkBench) integrates directly with MR-Mem's `POST /add` and `POST /search` contract via its grant-checked `MemoryBridge`, and ships a unified Docker Compose stack (`deploy/compose.stack.yaml`) wiring MR-Mem alongside Mind-Runtime, WorkBench, Atlas, and Facetide. MemoryCore's frozen architecture remains unchanged.

## Companion Suite (Full-Stack Deployment)

This repository is part of a modular 7-repository personal agent suite. Each component runs standalone, or together via the public Docker Compose stack in [Agent-WorkBench](https://github.com/Jasonatafricanow/Agent-WorkBench) (`deploy/compose.stack.yaml`):

- **Core stack**: [Agent-WorkBench](https://github.com/Jasonatafricanow/Agent-WorkBench) (task SQL authority, dashboard, outbox dispatcher, companion daemon) · [Mind-Runtime](https://github.com/Jasonatafricanow/Mind-Runtime) (wake intent & proactive ledger) · **[MR-Mem](https://github.com/Jasonatafricanow/MR-Mem)** (semantic memory & MCP)
- **Insights profile (`--profile insights`)**: [facetide-mcp](https://github.com/Jasonatafricanow/facetide-mcp) · [Atlas](https://github.com/Jasonatafricanow/Atlas)
- **Health profile (`--profile health`)**: [Statebar-mcp](https://github.com/Jasonatafricanow/Statebar-mcp) · [Nutrition-Tracker-MCP](https://github.com/Jasonatafricanow/Nutrition-Tracker-MCP)

## Status

Research code by one author, developed in the open. `main` holds the measured version;
`dev` carries work in progress behind switches that default off. What was tried, kept and
dropped is in the [research log](docs/DEVLOG.md). Released under the [MIT License](LICENSE).
