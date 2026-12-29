# MR-Mem

[中文说明](README.zh-CN.md)

[![PyPI](https://img.shields.io/pypi/v/mr-mem?color=3775A9&logo=pypi&logoColor=white)](https://pypi.org/project/mr-mem/)
[![quality](https://github.com/Jasonatafricanow/MR-Mem/actions/workflows/quality.yml/badge.svg?branch=main)](https://github.com/Jasonatafricanow/MR-Mem/actions/workflows/quality.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![AML 2026](https://img.shields.io/badge/AML%202026-59.78%20%C2%B7%20D1%2FD2%20tied%20%234-555)
[![M8ven Score](https://m8ven.ai/badge/mcp/jasonatafricanow/mr-mem)](https://m8ven.ai/mcp/jasonatafricanow/mr-mem?s=readme)
[![Official MCP Registry](https://img.shields.io/badge/MCP%20Registry-Official-0A66C2)](https://registry.modelcontextprotocol.io/v0.1/servers/io.github.Jasonatafricanow%2Fmr-mem/versions/latest)

<!-- mcp-name: io.github.Jasonatafricanow/mr-mem -->

**Local-first MCP memory for AI agents where raw chat stays the source of truth — auditable, zero silent overwrite, no black-box RAG.**

Most agent memory tools rewrite your conversations into lossy summaries. Over time, numbers drift, assistant plans get misremembered as decisions you made, conflicts disappear silently, and forgotten facts leak out of adjacent chunks.

**MR-Mem keeps your original words authoritative in local SQLite WAL** (Topology B managed service/MCP) or inside your host's native ledger via `SourceRef` (Topology A library; see [ADR-0003](docs/ADR-0003-DUAL-DEPLOYMENT-SOURCE-AUTHORITY.md)). Compiled append-only semantic blocks act only as a lightweight, traceable index with bidirectional pointers back to exact original quotes.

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
      "env": {
        "MR_MEM_ENGINE_MODE": "truespan_v41",
        "MR_MEM_DATA_DIR": "~/.mr-mem"
      }
    }
  }
}
```

Runs 100% locally in embedded SQLite WAL mode with zero API keys needed for raw persistence and `memory_session_search`. Configure a compiler backend only if you also want semantic compilation.

---

## What Makes MR-Mem Different

| Problem in Typical Agent Memory | How **MR-Mem (`v0.4.6+` TrueSpan)** Handles It |
| --- | --- |
| **Lossy summaries overwrite facts** | **Raw text stays the authority.** Measurements, code, and exact dates stay in immutable raw spans (`time_given` prevents fabricated timestamps); append-only SBs keep proper-noun anchors and pull back `1:1` original spans via bidirectional pointers. |
| **Silent overwrites & hidden conflicts** | **Explicit lifecycle governance (`updates` / `retracts` / `settles` / `contradicts`).** Newer state wins without deleting history (**D1**); unresolved self-contradictions render side by side in D4 `[CONFLICT]` with both dated original quotes (**D2**); memory-side terminator state (`happened`) never leaks editorial stamps into readout (`LCE_FROZEN §4.1`). |
| **Assistant verbosity pollutes user memory** | **Human-primary, assistant-subordinate indexing.** Bound and unbound assistant spans never enter the primary user retrieval pool; up to `2` top-relevant subordinate assistant spans nest cleanly under each selected SB. |
| **Forgetting leaks or wipes out unrelated persona** | **Physical sealing + surgical protection + on-demand tombstones.** Forgotten spans are physically sealed (`is_sealed=1`) with co-located `[REDACTED]` readout redaction (`18/18` zero-leak probes), multi-attribute `standing` surgical protection, `pre_seal_hits` on-demand `[FORGET]` tombstones, and six-layer byte-zeroing `/v1/memory/purge`. |
| **Cloud lock-in, regex hacks & heavy online sidecars** | **100% local SQLite WAL (`per_user` isolated, 11 passive core tables), zero passive sidecar load (`overview_mode="off"`).** Mode A `<mr_mem_proposal>` (0 extra LLM calls) or Mode B natural-breakpoint compilation (1 call/window), zero intent/format regexes, offline/sleep `Stretch` (`Surface-2`), and 23–29 ms hot search latency. |

### One Concrete Example (End to End)

```text
raw      r12 [2026-03-02 10:05 User] Test coverage is at 65% now.
         r87 [2026-03-20 16:40 User] Up to 78% after the refactor.
compile  SB1 = StoredSB(text="User reports baseline test coverage", spans=("r12",), happened="past")
         SB2 = StoredSB(text="User reports updated test coverage after refactor", spans=("r87",), updates=("SB1",))
ask      "What is my test coverage now?" → hits SB2 + directed closure → [HISTORY] renders both dated quotes
D1       answer "78%": newer statement wins; r12 remains stored and auditable (zero fabricated timestamps)

ask      "Have I ever set up CI?" → r40 "I set up CI last week" · r95 "I've never set up CI"
D2       D4 renders both dated quotes side by side inside [CONFLICT] (zero editorial winner-picking)
```

Canonical D4 readout order: `[FORGET] -> [STANDING] -> [CONFLICT] -> [HISTORY] -> [HOT_TAIL]`.

---

## Measured Results (Summary)

Full tables, methodology, ablations, billing math, and honest open boundaries live in **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** and **[docs/MECHANISM_AUDIT_AND_REPAIR_LOG_20261228.md](docs/MECHANISM_AUDIT_AND_REPAIR_LOG_20261228.md)**. For trade-offs vs. Mem0, Zep, and local RAG, see **[docs/COMPARISON.md](docs/COMPARISON.md)**.

| Benchmark / Audit | Key Measured Result |
| --- | --- |
| **Official AML 2026 Round 2 (Full Track)** | **59.78** overall (rank **#26**, 2.5 pts from top 5); memory governance **D1 `77.6` & D2 `76.4` both tied #4**; **¥135** total spend across ~300M tokens ([`feat/aml-20261013`](https://github.com/Jasonatafricanow/MR-Mem/tree/feat/aml-20261013)) |
| **122Q Same-Ruler Baseline (`14e98d9`, 5-store fresh recompile, 2P avg)** | **`55.97`** (`Pass 1 57.70 / Pass 2 54.23`; BEAM **`56.29`**, PM2 **`55.64`**, **`+8.72`** over pre-repair `bdd9ad2` `47.25`) at `19.0k / 9.7k` chars (`23–29 ms` hot search, `0` passive sidecars, `0` fabricated timestamps, `517/517 happened`) |
| **Double-Blind QA (`SLQ-60`, `n=60`)** | **`82.76%`** vs `P1+ 69.64%` (`+13.12 ± 4.19 pp`), `0/60` stale-claim errors |
| **Zero-Leak Forgetting & Concurrency (`v0.4.4–v0.4.6`)** | **`18/18` (`100%`)** co-located `[REDACTED]` zero-leak probes; **`17.8×`** concurrent search P50 speedup under `sleep()` load; **`93.36%`** context compression on `Real-30` |
| **Optional Abstention Gate (`gemini-decision-1`, default `off`)** | **`Abstain F1 = 0.957`** on `Companion-18`; **`-32.3%`** downstream readout tokens on `SLQ-60` at **`$0.00038`/query** |

> **Honest boundaries**: Default local embeddings (`BAAI/bge-small-zh-v1.5`) target Chinese and mixed ZH/EN corpora — pure-English stores should re-embed with `BAAI/bge-m3` or `BAAI/bge-small-en-v1.5`. Two micro-items remain open on `14e98d9` (`[REDACTED]`-only standing stub cleanup and 1/14 cross-block forget leak in PM2). Path B offline/sleep inspiration remains in silent observation. See [docs/BENCHMARKS.md §6](docs/BENCHMARKS.md#6-path-a--path-b-maturity--unverified-open-boundaries).

---

## MCP Tools, SDKs & Sidecar Server

`mr-mem-mcp` exposes a compact stdio MCP surface (works embedded with local SQLite WAL or proxied to a remote `mr-mem-aml` HTTP sidecar):

| Tool (`truespan_v41` default) | Role |
| --- | --- |
| `memory_add` | Persist conversation turns or notes (supports Mode A `<mr_mem_proposal>` and `< 50 ms` zero-LLM `defer_compile` WAL write) |
| `memory_search` | Stateless D2/D3/D4 readout with exact verbatim source spans, bitemporal `as_of` / `occurred_before`, and episodic `time_from`/`time_to` |
| `memory_session_search` | Zero-LLM verbatim / hybrid / regex search over unsealed raw session history (fail-closed on `is_sealed=1` & `abstract_only`) |
| `memory_sleep` | Run offline consolidation (`Stretch` `Surface-2`, `ProjectTree`, `Inspiration`) and 5 SQL integrity invariants |
| `memory_status` | Inspect active mode, tenant scope, and SQLite health |

*(Opt-in destructive `memory_purge` requires `--enable-purge`; legacy mode exposes `memory_discover` and opt-in `memory_consolidate_sleep`.)*

### Python & JavaScript SDKs + Docker Sidecar

Zero-dependency official clients ship in `src/mr_mem/client.py` (Python) and `sdk/js/index.mjs` (`@mr-mem/client`, Node.js 20+):

```python
from mr_mem.client import MrMemClient

client = MrMemClient("http://127.0.0.1:8882", user_id="default", token="<token>")
client.add(
    session_id="s-1",
    messages=[{"role": "user", "content": "We moved the release window to Friday."}],
)
hits = client.search("When is the release window?", top_k=5)
```

<details>
<summary><strong>Docker sidecar, HTTP API & offline verification (expand)</strong></summary>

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

Full HTTP routes (`/v1/memory/{add,search,session_search,sleep,purge,export_timeline}`), JS SDK examples, and environment variable reference live in [docs/PRODUCT_QUICKSTART.md](docs/PRODUCT_QUICKSTART.md), [docs/CONFIG_GUIDE_V41.md](docs/CONFIG_GUIDE_V41.md), and [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

Offline development smoke check (zero model calls, zero charges):

```bash
git clone https://github.com/Jasonatafricanow/MR-Mem.git && cd MR-Mem
pip install -e ".[dev,aml,lce]"
ruff check src tests && python scripts/check_anti_entropy_ratchet.py && python -m pytest && python scripts/smoke_offline.py
```

</details>

---

## Deep Dive & Research Archive (`docs/`)

All paper-style methodology, internal mechanics, ablation tables, and negative results are preserved in full under `docs/`:

- **[Benchmarks, Economics & Open Boundaries](docs/BENCHMARKS.md)** — AML 2026, `SLQ-60`, `122Q` same-ruler (`S0+R0+P0–P5.1`), `Companion-18`, `Real-30`, concurrency audits & billing math
- **[Comparison vs. Mem0 / Zep / Local RAG](docs/COMPARISON.md)** — Objective trade-offs, FAQ, and when *not* to use MR-Mem
- **[One-Page Architecture Map](ARCHITECTURE.md)** · **[Sidecar Boundary Spec](docs/ARCHITECTURE.md)** · **[ADR-0003 Dual Deployment Topologies](docs/ADR-0003-DUAL-DEPLOYMENT-SOURCE-AUTHORITY.md)**
- **[Research & Engineering DEVLOG](docs/DEVLOG.md)** & **[Mechanism Audit & Repair Log](docs/MECHANISM_AUDIT_AND_REPAIR_LOG_20261228.md)**
- **[Frozen LCE Definitions](docs/LCE_FROZEN.md)** · **[LCE Design v9](docs/LCE_DESIGN.md)** · **[Gen-2 Config Guide](docs/CONFIG_GUIDE_V41.md)** · **[Storage Schema](docs/STORAGE_SCHEMA_AND_MIGRATION_V41.md)** · **[Full Documentation Map](docs/README.md)** · **[Security & Privacy](SECURITY.md)** · **[Contributor & Agent Rules](AGENTS.md)**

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
