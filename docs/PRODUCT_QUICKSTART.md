# MR-Mem Product Quickstart (`v0.4.6+` TrueSpan SQLite WAL)

[Back to README](../README.md) · [Deployment Guide](DEPLOYMENT.md) · [Configuration Guide](CONFIG_GUIDE_V41.md) · [ADR-0003](ADR-0003-DUAL-DEPLOYMENT-SOURCE-AUTHORITY.md)

MR-Mem ships as a standalone, local-first Python package (`mr-mem`, Python 3.12+) supporting both
**Topology A** (zero-dependency in-process `SourceRef` library) and **Topology B** (managed SQLite WAL
TrueSpan HTTP sidecar & stdio MCP server):

- **Zero-dependency core & stdio MCP server** (`mr-mem-mcp`): Embedded SQLite WAL or remote HTTP proxy for Claude Desktop, Cursor, Claude Code, and Gemini CLI.
- **Official zero-dependency Client SDKs**: Python (`mr_mem.client.MrMemClient`) and Node.js/TypeScript (`@mr-mem/client` in `sdk/js/index.mjs`, Node.js 20+).
- **Orthogonal TrueSpan engine (`truespan_v41`)**: Immutable append-only SBs, `1:1` verbatim source pointers, human-primary / assistant-subordinate retrieval, physical `is_sealed = 1` forgetting + co-located `[REDACTED]`, bitemporal `as_of` / `occurred_before`, zero fabricated timestamps (`time_given`), and zero passive sidecar load.

---

## 1. Install or Run Directly

```bash
# Instant stdio MCP run via uvx (zero cloud keys required for WAL + session_search)
uvx --from mr-mem mr-mem-mcp

# Or install via pip
pip install mr-mem                  # core library + stdio MCP + Python SDK (0 mandatory deps)
pip install "mr-mem[aml]"           # standalone TrueSpan / AML HTTP server (mr-mem-aml)
pip install "mr-mem[vector]"        # optional local vector adapters (qdrant-client + fastembed)
```

---

## 2. MCP Server (`mr-mem-mcp`)

### Embedded Mode (Local SQLite WAL, Zero Cloud Required)

**Claude Desktop / Cursor / Gemini CLI (`mcp.json`)**:

```json
{
  "mcpServers": {
    "mr-mem": {
      "command": "uvx",
      "args": ["--from", "mr-mem", "mr-mem-mcp"],
      "env": {
        "MR_MEM_ENGINE_MODE": "truespan_v41",
        "MR_MEM_DATA_DIR": "~/.mr-mem",
        "MR_MEM_COMPILE_PROFILE": "companion"
      }
    }
  }
}
```

**Claude Code**:

```bash
claude mcp add mr-mem -- uvx --from mr-mem mr-mem-mcp --engine-mode truespan_v41 --data-dir ~/.mr-mem --user-id default
```

### Remote Mode (Proxy to a Running `mr-mem-aml` HTTP Sidecar)

```json
{
  "mcpServers": {
    "mr-mem": {
      "command": "uvx",
      "args": [
        "--from", "mr-mem", "mr-mem-mcp",
        "--url", "http://127.0.0.1:8882",
        "--user-id", "alice",
        "--token-env", "MR_MEM_TOKEN",
        "--admin-token-env", "MR_MEM_ADMIN_TOKEN"
      ]
    }
  }
}
```

### MCP Tool Surface & Security Defaults

- **Single-tenant lock**: `--user-id` is locked by default (`user_id` is omitted from tool schemas and cross-tenant overrides are rejected unless `--allow-multi-user` is explicitly passed).
- **`truespan_v41` default tool surface (5 tools)**:
  - `memory_add`: Idempotent WAL commit (supports Mode A `<mr_mem_proposal>` and `< 50 ms` `defer_compile`)
  - `memory_search`: Stateless D2/D3/D4 readout with `as_of`, `time_from`/`time_to`, and `include_spans`
  - `memory_session_search`: Zero-LLM verbatim / hybrid / regex search over unsealed raw session spans (fail-closed on `is_sealed=1` & `abstract_only`)
  - `memory_sleep`: Offline consolidation and 5-invariant SQLite integrity verification
  - `memory_status`: Engine mode, tenant scope, and SQLite health report
- **Opt-in / legacy tools**: Destructive `memory_purge` is hidden and rejected unless `--enable-purge` (`MR_MEM_MCP_ENABLE_PURGE=1`) is passed. Legacy mode (`--engine-mode legacy`) exposes `memory_discover` and opt-in `memory_consolidate_sleep` (`MR_MEM_MCP_ENABLE_SLEEP_CONSOLIDATION=1`).

---

## 3. Official Client SDKs (Python & Node.js)

### Python (`src/mr_mem/client.py`)

```python
from mr_mem.client import MrMemClient

client = MrMemClient(
    "http://127.0.0.1:8882",
    user_id="alice",
    token_env="MR_MEM_TOKEN",
    admin_token_env="MR_MEM_ADMIN_TOKEN",
)

# Timestamps accept ISO-8601 strings, aware datetimes, or Unix ms;
# omit timestamp to preserve time_given=0 (never fabricated).
client.add(
    session_id="sess-1",
    messages=[
        {
            "role": "user",
            "content": "We switched the database from Postgres to SQLite WAL.",
            "timestamp": "2026-12-20T10:15:00+00:00",
        }
    ],
)

# Retrieve compiled blocks + verbatim source spans
hits = client.search("What database are we using?", top_k=8)
```

### Node.js / TypeScript (`sdk/js/index.mjs`, `@mr-mem/client`)

```js
import { MrMemClient } from "@mr-mem/client";

const client = new MrMemClient("http://127.0.0.1:8882", {
  userId: "alice",
  tokenEnv: "MR_MEM_TOKEN",
  adminTokenEnv: "MR_MEM_ADMIN_TOKEN",
});

await client.addTurn(
  "I prefer dark roast coffee.",
  "Noted — dark roast coffee.",
  { sessionId: "sess-1", occurredAt: "2026-12-20T10:15:00+00:00" },
);

const res = await client.search("coffee preference", { topK: 8 });
```

---

## 4. Direct HTTP Endpoints (TrueSpan `/v1/memory/*` & Read-Only `/v1/export/*`)

Downstream readers (`facetide-mcp`, dashboards, audit scripts) should **never** bypass HTTP access
control to read raw tenant SQLite files directly, because direct reads break `per_user` isolation
and risk bypassing `is_sealed = 1` / `abstract_only` enforcement.

- **TrueSpan primary HTTP endpoints**:
  - `POST /v1/memory/add` — ingest turns, `<mr_mem_proposal>`, or `defer_compile=true` hot-tail WAL
  - `POST /v1/memory/search` — D2/D3/D4 canonical readout (`[FORGET] -> [STANDING] -> [CONFLICT] -> [HISTORY] -> [HOT_TAIL]`)
  - `POST /v1/memory/session_search` — zero-LLM verbatim/regex raw-span search
  - `POST /v1/memory/sleep` & `/v1/memory/sleep/{prepare,commit}` — offline consolidation & `Stretch` / `ProjectTree` / `Inspiration`
  - `POST /v1/memory/export_timeline` — zero-LLM, non-truncated structured timeline export (scrubbed spans; empty spans under `abstract_only`)
  - `POST /v1/memory/purge` — irreversible six-layer physical cascade deletion & byte zeroing
- **Legacy read-only export endpoints** (for Gen-1 / `mr_mem` stores): `POST /v1/export/memories`, `/v1/export/segments`, and `/v1/export/evidence` (all enforce `as_of`, forget-edge exclusion, SHA-256 verification, and zero disk side effects on unknown tenants).

---

## 5. Offline Developer Verification (Zero Model Calls, Zero Cost)

```bash
git clone https://github.com/Jasonatafricanow/MR-Mem.git && cd MR-Mem
pip install -e ".[dev,aml,lce]"
ruff check src tests
python scripts/check_anti_entropy_ratchet.py
python -m pytest -q
python scripts/smoke_offline.py
```
