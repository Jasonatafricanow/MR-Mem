# MR-Mem v0.2 Product Quickstart

MR-Mem v0.2 ships as a standalone, zero-dependency Python package (`mr-mem`) with:

- **Built-in vendored LCE Path A slice** (`mr_mem._vendor.lce`, pinned to `5228475`): no `git+https` dependency, PyPI-wheel compliant.
- **Official zero-dependency Client SDKs**: Python (`mr_mem.client.MrMemClient`) and Node.js/TypeScript (`@mr-mem/client` in `sdk/js/`).
- **Standard stdio MCP Server** (`mr-mem-mcp`): Remote or zero-config Embedded mode for Claude Desktop, Claude Code, Cursor, Codex, and Obsidian.
- **Read-only Multi-Tenant Export API** (`/v1/export/memories`, `/v1/export/segments`, `/v1/export/evidence`): replaces direct SQLite file reads with bitemporal (`as_of`), `production_assistant` forget-edge, and SHA-256 fingerprint enforcement.

---

## 1. Install

```bash
# Zero-dependency client SDK + MCP server (pure Python >= 3.12 stdlib)
pip install mr-mem

# Full AML HTTP server runtime
pip install "mr-mem[aml]"
```

---

## 2. MCP Server (`mr-mem-mcp`)

### Embedded Mode (zero-config, first-minute usable)

No API key is required to start: raw messages are stored and searchable immediately via `raw_base`, and can be compiled later with `mr-mem-aml backfill` once `MR_MEM_COMPILER_API_KEY` or `OPENAI_API_KEY` is configured.

**Claude Desktop / Cursor (`mcp.json`)**:

```json
{
  "mcpServers": {
    "mr-mem": {
      "command": "mr-mem-mcp",
      "args": ["--data-dir", "~/.mr-mem", "--user-id", "default"]
    }
  }
}
```

**Claude Code**:

```bash
claude mcp add mr-mem -- mr-mem-mcp --data-dir ~/.mr-mem --user-id default
```

### Remote Mode (connect to an existing `mr-mem-aml` container)

```json
{
  "mcpServers": {
    "mr-mem": {
      "command": "mr-mem-mcp",
      "args": [
        "--url", "http://127.0.0.1:8765",
        "--user-id", "alice",
        "--token-env", "MR_MEM_TOKEN",
        "--admin-token-env", "MR_MEM_ADMIN_TOKEN"
      ]
    }
  }
}
```

### Security Defaults

- **Single-tenant lock**: `--user-id` is locked by default; `user_id` is not exposed in tool schemas and cross-tenant overrides are rejected unless `--allow-multi-user` is explicitly passed.
- **4+1 tool surface**: exposes `memory_search`, `memory_add`, `memory_discover`, and `memory_status` by default. Irreversible six-layer physical erasure (`memory_purge`) is hidden and rejected unless `--enable-purge` (or `MR_MEM_MCP_ENABLE_PURGE=1`) is passed, and whole-user purge requires `confirm_entire_user=true`.

---

## 3. Official Client SDKs

### Python (`mr_mem.client`)

```python
from datetime import datetime, timezone
from mr_mem.client import MrMemClient

client = MrMemClient(
    "http://127.0.0.1:8765",
    user_id="alice",
    token_env="MR_MEM_TOKEN",
    admin_token_env="MR_MEM_ADMIN_TOKEN",
    policy_profile="production_assistant",
    read_profile="elastic",
)

# Timestamps accept Unix ms, timezone-aware datetime, or ISO-8601 strings;
# omit timestamp to preserve time_given=False.
client.add(
    session_id="sess-1",
    messages=[
        {
            "role": "user",
            "content": "We switched the database from Postgres to SQLite.",
            "timestamp": "2026-12-09T13:04:11+02:00",
        }
    ],
)

# Frontier read (as_of=None) with profile="elastic" under path_a
hits = client.search_clean("What database do we use?", top_k=8)

# Orthogonal V_logic discovery (never injects "profile")
logic = client.discover("database migration tradeoff", top_k=3)

# Privileged operations prefer admin_token and fall back to token
client.flush()
```

### Node.js / TypeScript (`@mr-mem/client`)

```js
import { MrMemClient } from "@mr-mem/client";

const client = new MrMemClient("http://127.0.0.1:8765", {
  userId: "alice",
  tokenEnv: "MR_MEM_TOKEN",
  adminTokenEnv: "MR_MEM_ADMIN_TOKEN",
});

await client.addTurn(
  "I prefer dark roast coffee.",
  "Noted — dark roast coffee.",
  { sessionId: "sess-1", occurredAt: "2026-12-09T13:04:11+02:00" },
);

const res = await client.searchClean("coffee preference", { topK: 8 });
```

---

## 4. Migrating Downstream SQLite Readers to `/v1/export/*`

Downstream tools (`facetide-mcp`, `Atlas`, dashboards) should **never** open `memory.sqlite` or `aml_source.sqlite` directly. Direct reads break under `tenant_isolation="per_user"` (`tenants/<slug>_<hash>/`) and bypass `tree.tense.forgotten_edges`.

Use the read-only HTTP endpoints (all require `memory.read` and are recorded in `audit.sqlite`):

| Old direct SQLite read | New HTTP endpoint | Key guarantees |
| --- | --- | --- |
| Scan `memories` table | `POST /v1/export/memories` | `as_of` cutoff, `production_assistant` forget-edge exclusion, live SHA-256 verification, `occurred_at: null` when `time_given=False` |
| Join `threads` + `thread_members` | `POST /v1/export/segments` | Returns only non-empty summaries whose members are all visible and not forgotten at `as_of` |
| Read `messages` for evidence drawer | `POST /v1/export/evidence` | Up to 50 `record_ids` or `{memory_id, ref_index}`; refuses forgotten-only records under `production_assistant` |

Under `tenant_isolation="per_user"`, querying an unknown `user_id` on `/v1/export/*` returns `{"total": 0, "data": []}` with **zero disk side effects** (no empty tenant directory or SQLite file is created).
