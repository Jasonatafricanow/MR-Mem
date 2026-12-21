# How MR-Mem Compares to Other Agent Memory Approaches

[Back to README](../README.md) · [Benchmarks & Open Boundaries](BENCHMARKS.md) · [Architecture](ARCHITECTURE.md)

Every memory design makes a trade-off between setup friction, privacy, cost, and how strictly it protects factual authority over time. This page states those trade-offs plainly — including when you should **not** choose MR-Mem.

---

## Side-by-Side Comparison

| Dimension | **MR-Mem (TrueSpan `v0.4.6`)** | **Hosted Memory APIs** (e.g. Mem0 Cloud, Zep Cloud) | **Plain Local Vector RAG / SQLite FTS** | **Built-in Host Memory** (Claude / ChatGPT Memory) |
| --- | --- | --- | --- | --- |
| **Where your data lives** | **100% local SQLite WAL** (`per_user` isolated files); zero cloud required | Vendor-hosted cloud (or heavier self-hosted multi-service stack) | Local DB / vector store | Single vendor's cloud |
| **Source of truth** | **Raw human messages stay authoritative**; compiled Semantic Blocks (SBs) hold bidirectional pointers back to exact original spans | Extracted facts / summaries / knowledge graphs become primary truth | Raw chunks (no lifecycle model) | Short synthesized bullet notes |
| **Numbers, dates & code fidelity** | Kept verbatim in raw spans; never paraphrased into summaries | Can drift when summaries are rewritten across turns | Good for exact lexical match, noisy across long histories | Frequently paraphrased or dropped |
| **Updates (D1) & contradictions (D2)** | Newer value wins **without deleting old history**; genuine conflicts surface **both quotes** with an explicit disagreement note | Often silently overwrites or merges conflicting facts | Returns conflicting chunks mixed together with no temporal governance | Silently overwrites or drops older notes |
| **Assistant verbosity pollution** | Assistant text is down-weighted before retrieval pool truncation; never promoted into user fact | Varies by extractor prompt; assistant plans often leak into memory | Long assistant answers dominate chunk similarity | Vendor-managed heuristics |
| **Forgetting & redaction** | Physical sealing (`is_sealed=1`) + co-located `[REDACTED]` readout (`18/18` zero-leak probes) + cascading byte-zeroing `/v1/memory/purge` | API delete (adjacent summaries/chunks may retain echoes) | Must manually locate and delete every derived chunk | UI delete of individual note bullets |
| **Search-time LLM cost** | **Zero compiler LLM calls at search time** (optional zero-output `gemini-decision-1` gate is default `off`) | Per-turn extraction & rerank API billing | Zero LLM calls (embedding only) | Bundled into vendor subscription |
| **MCP portability** | Native stdio MCP (`uvx --from mr-mem mr-mem-mcp`) + HTTP sidecar + Python/JS SDKs | SDK / hosted MCP endpoints | Custom glue per client | Locked to one vendor client |

---

## Common Questions (FAQ)

### Why not just use SQLite FTS5 or plain local RAG?
Plain FTS/vector search works surprisingly well for small corpora and exact keyword lookups. It breaks down over months of real conversations in four specific ways:
1. **Stale updates**: Searching *"What is my test coverage?"* pulls three old turns (`45%`, `65%`, `78%`) with equal weight or worse, ranks an older verbose discussion higher than a short recent update.
2. **Assistant echo pollution**: Your assistant writes 800-word plans; later RAG retrieves the assistant's hypothetical plan and presents it as a decision you made.
3. **Co-located forgetting**: If one turn mentions two topics and you ask to forget one of them, chunk-level deletion either loses the other fact or leaves the forgotten entity leaking in the chunk.
4. **No cross-session synthesis**: Keyword search misses phrasing shifts unless you compile a lightweight semantic index alongside raw text.

MR-Mem keeps raw text as the factual anchor (like FTS/RAG) while layering lightweight bitemporal governance, bidirectional span pointers, and physical forgetting on top.

### Why not just use Mem0 or Zep?
Mem0 and Zep are mature ecosystems with polished hosted APIs, graph visualizations, and broad framework integrations. Choose MR-Mem instead if your non-negotiable requirements are:
- **Local-first SQLite ownership**: One inspectable local database per user with zero mandatory cloud dependency.
- **Verbatim provenance over summary rewriting**: Compiled blocks act strictly as navigable indexes back to original user quotes rather than replacing them.
- **Explicit conflict surfacing**: Memory shows both conflicting user statements instead of silently picking a winner behind the scenes.
- **Auditable cost & open negative results**: Reproducible benchmark cost (`¥135` across ~300M tokens on AML 2026 Full track) and publicly documented failure modes ([DEVLOG.md](DEVLOG.md), [BENCHMARKS.md](BENCHMARKS.md)).

### Does MR-Mem require an LLM API key to run?
No for local raw ingestion, SQLite WAL storage, exact/hybrid `memory_session_search`, and `defer_compile` fast persistence (`< 50ms`, 0 LLM calls). Semantic window compilation and the optional `gemini-decision-1` abstention gate only invoke a model when you explicitly configure a provider.

---

## When NOT to Use MR-Mem

Be honest about fit before adopting any stateful dependency:

- **You want a turnkey hosted SaaS with zero local files**: Use a managed memory cloud (Mem0 Cloud, Zep Cloud, or your client's built-in memory).
- **You only need a 20-line markdown scratchpad**: If `CLAUDE.md` / `MEMORY.md` + `rg` already handles your workflow cleanly, don't add a memory engine.
- **You need pure-English semantic retrieval out of the box with zero configuration**: MR-Mem's default local ONNX encoder (`BAAI/bge-small-zh-v1.5`) is tuned for Chinese and mixed ZH/EN corpora. For pure-English semantic stores, switch to `BAAI/bge-m3` (see [BENCHMARKS.md §6](BENCHMARKS.md#6-path-a--path-b-maturity--unverified-open-boundaries)).
- **You want a hosted multi-tenant SaaS control plane**: MR-Mem is engineered as a local-first MCP server and single-host/NAS sidecar with `per_user` SQLite isolation, not a distributed cloud service.
