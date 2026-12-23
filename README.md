# MR-Mem

[中文说明](README.zh-CN.md) · [LLM Guide](llms.txt)

[![PyPI](https://img.shields.io/pypi/v/mr-mem?style=flat-square&color=3775A9&logo=pypi&logoColor=white)](https://pypi.org/project/mr-mem/)
[![Official MCP Registry](https://img.shields.io/badge/MCP%20Registry-Official-0A66C2?style=flat-square)](https://registry.modelcontextprotocol.io/v0.1/servers/io.github.Jasonatafricanow%2Fmr-mem/versions/latest)
[![Glama](https://img.shields.io/badge/Glama-Claimed%20%C2%B7%20License%20A-2563EB?style=flat-square)](https://glama.ai/mcp/servers/@Jasonatafricanow/MR-Mem)
[![M8ven](https://img.shields.io/badge/M8ven-Directory-4F46E5?style=flat-square)](https://m8ven.ai/mcp/jasonatafricanow/mr-mem?s=readme)
[![quality](https://img.shields.io/github/actions/workflow/status/Jasonatafricanow/MR-Mem/quality.yml?branch=main&style=flat-square&label=CI)](https://github.com/Jasonatafricanow/MR-Mem/actions/workflows/quality.yml)
[![Tests](https://img.shields.io/badge/tests-761%20pytest%20%2B%205%20JS%20SDK-059669?style=flat-square)](tests/)
[![License: MIT](https://img.shields.io/badge/license-MIT-059669?style=flat-square)](LICENSE)

<!-- mcp-name: io.github.Jasonatafricanow/mr-mem -->

**Local-first MCP memory for AI agents where raw chat stays the source of truth — auditable, zero silent overwrite, no black-box RAG.**

<p align="center">
  <img src="docs/images/truespan-vs-rag.svg" alt="Lossy summary RAG vs MR-Mem TrueSpan raw SQLite WAL authority with bidirectional pointers" width="880">
</p>

Most agent memory tools rewrite your conversations into lossy summaries. Over time, numbers drift, assistant plans get misremembered as decisions you made, conflicts disappear silently, and forgotten facts leak out of adjacent chunks.

**MR-Mem keeps your original words authoritative in local SQLite WAL.** Compiled semantic blocks act only as a lightweight, traceable index with bidirectional pointers back to exact original quotes.

---

## Quick Start (30 seconds, zero cloud required)

Run directly via [`uvx`](https://docs.astral.sh/uv/) or install from PyPI (Python 3.12+):

```bash
uvx --from mr-mem mr-mem-mcp
# or: pip install mr-mem && mr-mem-mcp
```

Wire into **Claude Desktop**, **Cursor**, **Claude Code**, or **Gemini CLI**:

```json
{
  "mcpServers": {
    "mr-mem": {
      "command": "uvx",
      "args": ["--from", "mr-mem", "mr-mem-mcp"],
      "env": { "MR_MEM_DATA_DIR": "~/.mr-mem" }
    }
  }
}
```

Runs 100% locally in embedded SQLite WAL mode with zero API keys needed for raw persistence and `memory_session_search`. Configure a compiler model only if you also want background semantic compilation.

---

## What Makes MR-Mem Different

| Problem in Typical Agent Memory | How **MR-Mem (`v0.4.6`)** Handles It |
| --- | --- |
| **Lossy summaries overwrite facts** | **Raw text stays the authority.** Numbers, code, and dates are never paraphrased into summaries; compiled blocks pull back exact original spans via bidirectional pointers. |
| **Silent overwrites & hidden conflicts** | **Explicit temporal & conflict governance.** Newer statements win without deleting history (**D1**); genuine self-contradictions surface **both original quotes** with a disagreement note (**D2**). |
| **Assistant plans pollute user memory** | **Strict speaker isolation.** Assistant verbosity is down-weighted before retrieval truncation and never promoted as user fact. |
| **Forgetting leaks in adjacent chunks** | **Physical sealing & co-located redaction.** Forgotten spans are sealed (`is_sealed=1`) with inline `[REDACTED]` redaction (`18/18` zero-leak probes) and cascading byte-zeroing `/v1/memory/purge`. |
| **Black-box cloud lock-in & high LLM bills** | **100% local SQLite WAL (`per_user` isolated), zero search-time compiler calls.** Compiled once at natural breakpoints — full AML 2026 Textual track (**~300M raw input corpus tokens** across 32 data sources / 6,000+ instances, not cache-inflated API totals) cost **¥135** total (~¥0.45 / 1M raw input tokens) on one free 7.8 GB VM. |

### One Concrete Example (End to End)

```text
raw      r12 [2026-03-02 10:05 User] Test coverage is at 65% now.
         r87 [2026-03-20 16:40 User] Up to 78% after the refactor.
compile  SB = CompiledBlock(content="User tracks the project's test coverage",
                            source_record_ids=("r12", "r87"))    # numbers stay in raw text
ask      "What is my test coverage now?" → hits r12, r87 → returns both quotes with timestamps
D1       answer "78%": newer statement wins; r12 remains stored and auditable

ask      "Have I ever set up CI?" → r40 "I set up CI last week" · r95 "I've never set up CI"
D2       readout opens with "[Note from the memory search: … the person's own messages disagree]"
         + both quotes; memory surfaces the conflict instead of guessing a winner
```

---

## Gen-1 Frozen AML Snapshot vs. Gen-2 Production `main` (`TrueSpan v0.4.6+`)

> [!NOTE]
> **Do not confuse the frozen AML 2026 score with current `main`.** The official **59.78** leaderboard entry (#26 overall, **D1 `77.6` & D2 `76.4` both tied #4**) comes from the **frozen Gen-1 competition snapshot** ([`feat/aml-20261013`](https://github.com/Jasonatafricanow/MR-Mem/tree/feat/aml-20261013)), submitted under **6 documented competition constraints & implementation gaps** ([`docs/TECHNICAL_REPORT.md` §5.2–6](docs/TECHNICAL_REPORT.md)). Production `main` (`TrueSpan v0.4.6+`) is **299 commits and +132k LOC ahead** of that snapshot:

| Capability | Gen-1 Frozen AML Snapshot (`feat/aml-20261013`) | Gen-2 Production `main` (`TrueSpan v0.4.6+`, `+299 commits / +132k LOC`) |
| --- | --- | --- |
| **Storage & Runtime Engine** | Legacy AML runtime (Qdrant + split stores); `0.4.6` competition code frozen | **TrueSpan SQLite WAL engine** (`src/mr_mem_aml/truespan/`, 47 modules, zero-DDL read-only search, 5 SQL integrity invariants) |
| **Verbatim Source Recovery** | Missing span pointers; Line & stretch SBs returned without raw spans (`~44%` verbatim) | **Bidirectional span pointers & anchor precision**: BEAM 100K gold raw delivery `51.8% →` **`89.4%`**; PersonaMem-v2 32K `65.9% →` **`98.2%`** |
| **Forgetting & Zero-Leak Privacy** | Keyword-split forget turns only (**D3 = `20.0`**) | **Physical `forgets` sealing (`is_sealed=1`) + co-located `[REDACTED]`**: **`18/18` (`100%`)** adversarial & **`PM2 14/14` (`100%`)** zero raw leaks + byte-zeroing `/v1/memory/purge` |
| **Bitemporal Time Axis** | Month-day timestamps without years + session-start date bleed | **Full ISO-8601 bitemporal dates** (`as_of` cutoff & `time_from..to` episodic replay), zero session-start bleed |
| **Latency, Concurrency & Cost** | Forced tail flush on every Search (`compile_before_search=true`), causing streaming timeouts | **`< 50 ms` `defer_compile`** fast WAL write + zero-LLM **`memory_session_search`** + **`17.8×`** concurrent search P50 speedup under `sleep()` + **Mode A host-inline fast path (`-93.75%` compile calls on Wave-7, `96.3%` fast-path hit rate)** |
| **Abstention Gate** | Absence gate turned off for AML rules; preview cloud bypass | **Optional `gemini-decision-1` abstention gate** (default `off`): **`Abstain F1 = 0.957`** (`Companion-18`), **`-32.3%`** readout tokens (`SLQ-60`) at **`$0.00038`/query** |
| **Trajectory Graph Purity** | Fixed-k mutual-kNN prone to cross-project gluing | **`a4r_v2` anti-gluing** bitemporal de-coning & identifier isolation (cross-project mixed stretches `8 → 0`, false cross-project edges `43 → 0`) |
| **Compiled Cognition & Structure** | Path A only (no Path B, no `ProjectTree`, no `V_logic` discovery) | **Path B compiled cognition (`compiled_first`)**, epistemic/terminator sidecars, dual-axis evolution (`STATE_CHANGE` / `CORRECTION_RETRACTION`), **`V_logic`** cross-domain recall, & **`ProjectTree v2`** (`memory_tree`, `>110×` vectorized speedup) |

---

## Measured Results (Summary)

Full tables, methodology, ablations, billing math, and honest open boundaries are archived in **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**. For trade-offs vs. Mem0, Zep, and plain local RAG, see **[docs/COMPARISON.md](docs/COMPARISON.md)**.

| Benchmark / Audit | Scope / Branch | Key Measured Result |
| --- | --- | --- |
| **Official AML 2026 Cycle 2 (Full Track)** | Frozen Gen-1 ([`feat/aml-20261013`](https://github.com/Jasonatafricanow/MR-Mem/tree/feat/aml-20261013)) | **59.78** overall (#26, **1.44 pts** off Open-Source #1 `Resurface 61.22`, **2.50 pts** off #5 `Gedo Memory 62.28`, **4.54 pts** off #2 `AIDBS-Groundata 64.32`); **D1 `77.6` & D2 `76.4` both tied #4**; **¥135** total (~¥0.45/1M raw input tokens across **~300M** corpus tokens, 32 sources, 6,000+ instances) on one free 7.8 GB VM under the 6 competition handicaps above |
| **Verbatim Source Recovery** | Post-AML → `main` | BEAM 100K gold raw delivery `51.8% →` **`89.4%`**; PersonaMem-v2 32K `65.9% →` **`98.2%`** |
| **Double-Blind QA (`SLQ-60`, `n=60`)** | Gen-2 `TrueSpan` | **`82.76%`** vs `P1+ 69.64%` (`+13.12 ± 4.19 pp`), `0/60` stale-claim errors |
| **Zero-Leak Forgetting & Concurrency** | Gen-2 `v0.4.4–v0.4.6+` | **`18/18` (`100%`)** co-located `[REDACTED]` & **`PM2 14/14` (`100%`)** zero raw leaks; **`17.8×`** concurrent search P50 speedup under `sleep()`; **`93.36%`** context compression on `Real-30` |
| **Optional Abstention Gate (`gemini-decision-1`)** | Gen-2 (default `off`) | **`Abstain F1 = 0.957`** on `Companion-18`; **`-32.3%`** downstream readout tokens on `SLQ-60` at **`$0.00038`/query** |
| **Offline Verification Suite (`main`)** | Local CI (zero LLM calls) | **`761 passed, 1 skipped`** Python pytest ([`tests/`](tests/)) + **`5 passed`** JS SDK tests (`sdk/js/test/client.test.mjs`) + offline smoke + monotonic Ruff & Mypy gates |

> **Honest boundaries**: Default local embeddings (`BAAI/bge-small-zh-v1.5`) are tuned for Chinese and mixed ZH/EN corpora — pure-English stores should re-embed with `BAAI/bge-m3`. Path B proactive inspiration remains in silent observation. See [docs/BENCHMARKS.md §6](docs/BENCHMARKS.md#6-path-a--path-b-maturity--unverified-open-boundaries).

---

## MCP Tools, SDKs & Sidecar Server

`mr-mem-mcp` (`src/mr_mem/mcp_server.py`) exposes a mode-scoped stdio MCP surface (embedded local SQLite or remote `mr-mem-aml` HTTP proxy). Across both engine modes and opt-in admin flags, `mcp_server.py` defines **9 distinct MCP tools** (12 conditional definitions across branches, so static scanners report ~11–12 tools while a running server only registers the active mode's 4–6 tools):

### Gen-2 TrueSpan Mode (`MR_MEM_ENGINE_MODE=truespan_v41`, 6 tools)

| Tool | Role |
| --- | --- |
| `memory_add` | Persist conversation turns or notes (`< 50 ms` zero-LLM `defer_compile` fast WAL write, `source_kind`, `window_sha256` dedup) |
| `memory_search` | Retrieve compiled blocks + exact verbatim source spans, with bitemporal `as_of`, `time_from`/`time_to` replay & standing preferences |
| `memory_session_search` | Zero-LLM literal / hybrid / regex / time-window search over unsealed raw session history with surrounding turns |
| `memory_sleep` | Run zero-LLM consolidation, SQLite WAL persistence, optional Phase-2/ProjectTree SOPs, and 5 SQL integrity invariants |
| `memory_tree` | Read-only zero-LLM `ProjectTree v2` mount (`trunk_contracts`, `repo_guardrails_and_analogies`, module SOPs/scars, `active_frontier`) |
| `memory_status` | Inspect active mode, tenant scope, SQLite WAL health, and compiler/decision telemetry |

### Default Legacy Mode (`MR_MEM_ENGINE_MODE=legacy`, 4 default + 2 opt-in tools)

| Tool | Exposure | Role |
| --- | --- | --- |
| `memory_search` | Default | Elastic Path A long-term memory retrieval with optional `as_of` cutoff |
| `memory_add` | Default | Store conversation messages or a single note (Unix ms or ISO-8601 timestamps) |
| `memory_discover` | Default | Orthogonal `V_logic` retrieval for troubleshooting, architecture, and causal mechanism recall |
| `memory_status` | Default | Inspect connection mode, tenant scope, and runtime health |
| `memory_consolidate_sleep` | Opt-in (`--enable-sleep-consolidation` / `MR_MEM_MCP_ENABLE_SLEEP_CONSOLIDATION=1`) | Zero-LLM Stage D trajectory consolidation (`BitemporalA4RRuntime`) |
| `memory_purge` | Opt-in (`--enable-purge` / `MR_MEM_MCP_ENABLE_PURGE=1`, destructive) | Irreversible six-layer physical cascade purge by `session_id`, `record_ids`, or entire user (`confirm_entire_user=true`) |

### Python & JavaScript SDKs + Docker Sidecar

Zero-dependency official clients ship in `src/mr_mem/client.py` (Python) and `sdk/js/index.mjs` (`@mr-mem/client`, Node.js 20+):

```python
from mr_mem.client import MrMemClient

client = MrMemClient("http://127.0.0.1:8882", user_id="default", token="<token>")
client.add_turn("We moved the release window to Friday.", "Noted.", session_id="s-1")
hits = client.search("When is the release window?", top_k=5)
```

<details>
<summary><strong>Docker sidecar, HTTP API & environment variables (expand)</strong></summary>

```bash
pip install "mr-mem[aml]"            # standalone HTTP server (mr-mem-aml)
pip install "mr-mem[vector]"         # optional local vector adapters (qdrant-client + fastembed)
```

```bash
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
  ghcr.io/jasonatafricanow/mr-mem:0.4.6
```

Full HTTP routes (`/v1/memory/{add,search,session_search,sleep,purge,export_timeline}`), JS SDK examples, and environment variable reference live in [docs/CONFIG_GUIDE_V41.md](docs/CONFIG_GUIDE_V41.md) and [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

Offline development smoke check (`761 passed, 1 skipped` pytest + `5` JS SDK tests, zero model calls, zero charges):

```bash
git clone https://github.com/Jasonatafricanow/MR-Mem.git && cd MR-Mem
pip install -e ".[dev,aml,lce]"
ruff check src tests && python scripts/check_ruff_baseline.py && python scripts/check_mypy_baseline.py
python -m pytest && python scripts/smoke_offline.py && node --test sdk/js/test/client.test.mjs
```

</details>

---

## Deep Dive & Research Archive (`docs/`)

All paper-style methodology, internal mechanics (`V_matter` / `V_logic`, `Mode A / B`, `Stage 1–7`), ablation tables, and negative results are preserved in full under `docs/`:

- **[Benchmarks, Economics & Open Boundaries](docs/BENCHMARKS.md)** — Full AML 2026, `SLQ-60`, `122Q`, `Companion-18`, `Real-30`, concurrency audits & billing break-even math
- **[Comparison vs. Mem0 / Zep / Local RAG](docs/COMPARISON.md)** — Objective trade-offs, FAQ, and when *not* to use MR-Mem
- **[One-Page Architecture Map](ARCHITECTURE.md)** & **[Sidecar Boundary Spec](docs/ARCHITECTURE.md)**
- **[Research & Engineering DEVLOG](docs/DEVLOG.md)** — Everything tried, kept, and dropped (including rejected rewrites)
- **[Frozen LCE Definitions](docs/LCE_FROZEN.md)** · **[Gen-2 Config Guide](docs/CONFIG_GUIDE_V41.md)** · **[Technical Report (ZH)](docs/TECHNICAL_REPORT.md)** · **[Full Documentation Map](docs/README.md)** · **[Security & Privacy](SECURITY.md)**

---

## Local-First Personal Agent Stack

MR-Mem runs standalone or composes with three companion local-first MCP servers (full Docker Compose stack in [Agent-WorkBench](https://github.com/Jasonatafricanow/Agent-WorkBench)):

| Server | Role | Install / Registry |
| --- | --- | --- |
| **[MR-Mem](https://github.com/Jasonatafricanow/MR-Mem)** | Long-term source-backed semantic memory | [PyPI](https://pypi.org/project/mr-mem/) · [MCP Registry](https://registry.modelcontextprotocol.io/v0.1/servers/io.github.Jasonatafricanow%2Fmr-mem/versions/latest) |
| **[Statebar-mcp](https://github.com/Jasonatafricanow/Statebar-mcp)** | Short-lived current state (deterministic reconciler + sleep-aligned biological day) | [PyPI](https://pypi.org/project/statebar-mcp/) · [MCP Registry](https://registry.modelcontextprotocol.io/v0.1/servers/io.github.Jasonatafricanow%2Fstatebar-mcp/versions/latest) |
| **[Nutrition-Tracker-MCP](https://github.com/Jasonatafricanow/Nutrition-Tracker-MCP)** | Agent-first household SQLite nutrition & health ledger | [GitHub](https://github.com/Jasonatafricanow/Nutrition-Tracker-MCP) · [MCP Registry](https://registry.modelcontextprotocol.io/v0.1/servers/io.github.Jasonatafricanow%2Fnutrition-tracker-mcp/versions/latest) |
| **[facetide-mcp](https://github.com/Jasonatafricanow/facetide-mcp)** | Evidence-backed periodic reflection (3-tool loop + 4-view workbench) | [PyPI](https://pypi.org/project/facetide-mcp/) · [MCP Registry](https://registry.modelcontextprotocol.io/v0.1/servers/io.github.Jasonatafricanow%2Ffacetide-mcp/versions/latest) |

Released under the [MIT License](LICENSE).

---

*If MR-Mem helps your agent stay grounded without cloud lock-in, consider giving the repo a ⭐ so more builders can find it.*
