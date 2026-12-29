# Production Deployment Guide (TrueSpan SQLite WAL HTTP Sidecar & MCP)

[Back to README](../README.md) · [Product Quickstart](PRODUCT_QUICKSTART.md) · [Configuration Guide](CONFIG_GUIDE_V41.md) · [Storage Schema](STORAGE_SCHEMA_AND_MIGRATION_V41.md)

This guide covers deploying **MR-Mem (`v0.4.6+` / `truespan_v41`)** as a standalone, local-first
SQLite WAL HTTP sidecar (Topology B in [ADR-0003](ADR-0003-DUAL-DEPLOYMENT-SOURCE-AUTHORITY.md))
or embedded stdio MCP server.

> **Historical note**: For reproducing the frozen Gen-1 AML 2026 Round 2 submission (`feat/aml-20261013`), see [docs/AML.md](AML.md) and [docs/AML_SUBMIT_LCE.md](AML_SUBMIT_LCE.md).

---

## 1. Deployment Modes at a Glance

| Mode | Entrypoint | Best For | External Services Required |
| --- | --- | --- | --- |
| **Embedded stdio MCP** | `uvx --from mr-mem mr-mem-mcp` | Local Claude Desktop, Cursor, Claude Code, Gemini CLI | **None** (100% local SQLite WAL) |
| **Docker HTTP Sidecar (`truespan_v41`)** | `ghcr.io/jasonatafricanow/mr-mem:0.4.6` or `docker compose up -d` | Cross-process multi-agent hosts (WorkBench, Mind-Runtime), remote MCP clients | **None** for WAL storage, local embeddings (`HF_HUB_OFFLINE=1`), and `session_search`; compiler backend optional |
| **In-Process Library (Topology A)** | `from mr_mem import MemoryCore` / `HostMemoryEngine` | Coupled Python hosts with their own immutable event ledger | **None** (0 mandatory dependencies) |

---

## 2. Docker Deployment (Recommended Production Sidecar)

### Prerequisites

- Docker Engine + Docker Compose v2
- Persistent host directory or named volume for `/var/lib/mrmem`
- Single writer container per data directory (never mount the same SQLite volume into two concurrent writer containers)

### Quick Docker Run (`truespan_v41`, Loopback-Only, Zero-Cloud Default)

```bash
# Generate a strong bearer token
export MRMEM_AML_TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"

docker run -d --name mrmem-truespan \
  --init --restart unless-stopped \
  --read-only --tmpfs /tmp:rw,nosuid,noexec,size=128m,mode=1777 \
  --security-opt no-new-privileges:true --cap-drop ALL \
  -p 127.0.0.1:8882:8765 \
  -v mrmem-data:/var/lib/mrmem \
  -e MRMEM_AML_TOKEN="${MRMEM_AML_TOKEN}" \
  -e MR_MEM_ENGINE_MODE="truespan_v41" \
  -e MR_MEM_SQLITE_PATH="/var/lib/mrmem/truespan_v41.sqlite" \
  -e MR_MEM_SCOPE_MODE="per_user" \
  -e MR_MEM_COMPILE_PROFILE="companion" \
  -e MR_MEM_TRUESPAN_DECISION_MODE="off" \
  -e MR_MEM_TRUESPAN_SCRUB_EGRESS="true" \
  -e HF_HUB_OFFLINE="1" \
  ghcr.io/jasonatafricanow/mr-mem:0.4.6
```

### Build & Run from Source via Docker Compose

```bash
git clone https://github.com/Jasonatafricanow/MR-Mem.git
cd MR-Mem
cp .env.example .env
chmod 600 .env
# Edit .env: set MRMEM_AML_TOKEN, MR_MEM_ENGINE_MODE=truespan_v41,
# MR_MEM_SQLITE_PATH=/var/lib/mrmem/truespan_v41.sqlite, MR_MEM_SCOPE_MODE=per_user,
# and optional compiler credentials (never commit .env!).

docker compose build
docker compose run --rm --no-deps --entrypoint python mrmem scripts/smoke_offline.py
docker compose up -d
curl --fail http://127.0.0.1:8765/health
```

`Dockerfile` runs as non-root UID `10001` (`mrmem`) with a read-only root filesystem, writable
`/var/lib/mrmem` volume, and built-in `HEALTHCHECK` against `GET /health` (zero model calls).

---

## 3. Authentication, Reverse Proxy & Security Hardening

Follow [SECURITY.md](../SECURITY.md) strictly:

1. **Loopback bind by default**: Publish ports to `127.0.0.1` only. For cross-machine access, place an authenticated TLS reverse proxy in front (reference `deploy/nginx.conf.example`).
2. **Fail-closed bearer authentication**: Set `MRMEM_AML_TOKEN` (sent as `Authorization: Bearer <token>`, `Authorization: Token <token>`, or `X-Api-Key: <token>` via constant-time comparison). Configuring `auth_token_env` with an empty/unset variable fails closed — authentication is never silently disabled.
3. **Multi-tenant physical isolation**: Keep `MR_MEM_SCOPE_MODE=per_user` so each `user_id` receives its own isolated SQLite database and independent whitening baseline (`corpus_mean_f32`). Multi-agent deployments must isolate write domains per agent (`agent:<id>:*`) and share cross-agent memory read-only or via `read_tier="abstract_only"`.
4. **Egress & zero-retention discipline**: Keep `HF_HUB_OFFLINE=1` and `MR_MEM_TRUESPAN_DECISION_MODE=off` for zero cloud egress. If enabling a remote compiler or `decision_mode=uncertain|always` on private data, keep `MR_MEM_TRUESPAN_SCRUB_EGRESS=true` and bind a zero-retention paid tier key.

---

## 4. Production HTTP Surface & Verification

| Route | Auth | Purpose |
| --- | --- | --- |
| `GET /health` | None | Liveness, 5-invariant `verify_integrity()` status (`all == 0`), and `telemetry.inline_proposal` metrics |
| `POST /v1/memory/add` | Bearer | Idempotent WAL write (`<mr_mem_proposal>` Mode A fast path, Mode B compile, or `< 50 ms` `defer_compile`) |
| `POST /v1/memory/search` | Bearer | Stateless D2/D3/D4 readout (`overview_mode="off"` passive default; supports `as_of`, `occurred_before`, `time_from`/`time_to`, `include_spans`) |
| `POST /v1/memory/session_search` | Bearer | Zero-LLM verbatim / hybrid / regex search over unsealed raw spans |
| `POST /v1/memory/sleep` & `/v1/memory/sleep/{prepare,commit}` | Bearer | Offline consolidation, `Stretch` (`Surface-2`), `ProjectTree`, and `Inspiration` pull/commit protocol |
| `POST /v1/memory/export_timeline` | Bearer | Zero-LLM, non-truncated read-only export of SBs, scrubbed spans, Stretches, and ProjectTrees |
| `POST /v1/memory/inspirations/{reserve,consume,release,dismiss}` | Bearer | Atomic `H1`-revalidated inspiration wake lease |
| `POST /v1/memory/purge` | Bearer | Irreversible 6-layer physical cascade deletion & byte zeroing |

Status codes are part of the contract: `400` bad request, `401` unauthenticated, `403` forbidden,
`422` conflicting replay (never `409`), `503` with `Retry-After: 10` for retryable failures, `64 MiB` body cap.

---

## 5. Online Hot Backups, Re-Embedding & Operations

- **Hot backup (never copy live `.sqlite` + `-wal` files directly)**:
  ```bash
  sqlite3 /var/lib/mrmem/truespan_v41.sqlite \
    "VACUUM INTO '/var/backups/mrmem/truespan_v41_$(date +%Y%m%d).sqlite';"
  ```
- **Zero-downtime encoder switch** (e.g., switching from default `BAAI/bge-small-zh-v1.5` to `BAAI/bge-m3` for pure-English/multilingual stores):
  Run `scripts/reembed_truespan_sqlite.py --sqlite ... --out ...` offline, verify `verify_integrity()` returns all zeros, then atomically swap with `os.replace`.
- **Safe restarts & upgrades**: Never run `docker compose down -v` (which destroys the named data volume). Existing TrueSpan SQLite stores automatically run idempotent schema migrations (`spans.time_given`, `semantic_blocks.happened`, `governance_edges` CHECK) on startup.
- **Without Docker**: Install into Python 3.12 (`pip install -r requirements-server.txt`), configure your ignored `runtime.json` and environment variables, and launch `mr-mem-aml serve --config runtime.json` under your process supervisor (`systemd` / `supervisord`).
