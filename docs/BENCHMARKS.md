# MR-Mem Benchmarks, Economics, Architecture Details & Open Boundaries

[Back to README](../README.md) · [中文 README](../README.zh-CN.md) · [Comparison vs. Alternatives](COMPARISON.md) · [Documentation Map](README.md)

This document archives the full experimental methodology, measured tables, ablation bounds, internal pipeline mechanics (`V_matter` / `V_logic`, `Mode A / B`, `Stage 1–7`), cost/billing math, and unverified open boundaries for technical reviewers and researchers.

> Scores below are development measurements on public datasets and one official leaderboard run, not independent third-party audits.

---

## 1. Official AML 2026 Round 2 Leaderboard & Cost

AML compares memory systems only: the platform writes conversations through `Add`, calls `Search` per question, and answers/grades with a fixed platform model and prompt. Every entry answers with the same model; what differs is the evidence material handed over and what it costs to produce it.

### Official Leaderboard (Full Track, published 2026-11-19)

Code and frozen submission configuration live on branch [`feat/aml-20261013`](https://github.com/Jasonatafricanow/MR-Mem/tree/feat/aml-20261013).

| Dimension | Score | Position |
| --- | ---: | --- |
| **Overall** | **59.78** | 26th (5th place is 62.28, +2.50 ahead) |
| A — Explicit fact recall | 61.93 | — |
| B — Relations & multi-hop reasoning | 57.68 | — |
| C — Time & event sequence | 56.59 | — |
| **D1 — New value overrides old** | **77.6** | **tied 4th** |
| **D2 — Contradiction resolution** | **76.4** | **tied 4th** |

*Note:* The evaluation finished on 2026-11-04 and the leaderboard published on 2026-11-19 after platform re-grading. The preliminary average shown at completion on 11-02 was 54.37 ([technical report §4.1](TECHNICAL_REPORT.md)); the re-graded leaderboard figure (59.78) is final.

### Reproducible Full-Track Cost

| Item | Submitted Configuration (`feat/aml-20261013`) |
| --- | --- |
| Suite size | Textual Memory track: 6,000+ evaluation instances, ~300M tokens ([AML repo](https://github.com/AML-memory/agent-memory-leaderboard)) |
| Compiler | DeepSeek v4.1 flash (1017), at most 2 calls per window |
| Embeddings | `qwen3.7-text-embedding-flash`, locally cached by text hash |
| Total spend | Compiler ~¥130 + embeddings ~¥5 ≈ **¥135** (~¥0.45 / 1M tokens; dev estimate was ¥3,000–5,000) |
| Compute | One free cloud VM (7.8 GB RAM), 31 h 39 min |

Why the cost stays low structurally:
1. **Compile once, never re-read**: Understanding is captured at compile time into Semantic Blocks (**SB**s) and stretch summaries; `Search` never calls a compiler model.
2. **SBs carry gist; details stay in raw spans**: Numbers, code, and exact dates remain in raw text reached via bidirectional pointers (BEAM held-out: 660k input tokens produce 40k output tokens).
3. **Natural-breakpoint windows (≤ 2 calls/window)**: Step 1 slices SBs & spans; Step 2 runs only when a natural breakpoint or open-stretch soft cap closes a stretch, writing its summary once.
4. **Content-hash embedding cache**: Restarts and repeated text incur zero embedding cost.

---

## 2. Post-Competition Evolution (Gen-1 Readout Recovery → Gen-2 TrueSpan `v0.4.6`)

### Gen-1 Post-Mortem: Source Recovery & Bidirectional Precise Readout

Post-mortem analysis ([technical report §5.2](TECHNICAL_REPORT.md)) showed that 90% of gold evidence reached the readout, but only ~40% arrived verbatim as original words. Two iterations fixed this without raising compile cost:

1. **Source recovery & anchor precision**: Anchor SBs return with exact source words while Line-extended steps stay single-line.
   - **BEAM 100K held-out**: gold raw delivery **`51.8% → 89.4%`** (P1 top-100 baseline: `79.4%`).
   - **PersonaMem-v2 32K**: gold raw delivery **`65.9% → 98.2%`**.
2. **Dual-subspace geometry, complete two-way pointers & assistant down-weighting**:
   - Separated `V_matter` (propositional content stripped of conversational framing anisotropy) from sparse `V_logic` (domain-agnostic causal, contractual, or strategic structure used by `/discover` and `logic_k`).
   - Pre-filtered assistant verbosity before retrieval pool truncation, reconnected downward pointers for `pasted` attachments (coalescing consecutive chunks) and `standing` preferences, and preserved multi-speaker identities.
   - Across 4 heterogeneous dev suites (`BEAM 500K`, `PM2 128K`, `CLBench`, `CLBench-Life`; zero recompilations, fixed `gemini-4-hydrogen-low` reader): deterministic gold raw delivery reached **`33/33 (100%)`** (vs P1@10 `63.6%`, P1@30 `81.8%`), long-chat AI raw noise dropped **`72%`**, and E2E score reached **`53.45`** overall / **`60.00`** on clean items (vs P1 `36.21 / 42.00`).

### Historical Limits (`feat/aml-20261013`) vs. Current `TrueSpan v0.4.6+` (`14e98d9`)

In the frozen `feat/aml-20261013` run, weakest preliminary sub-scores were personalization/care (`E = 47.21`) and deletion/forgetting (`D3 = 20.00`) because forget turns were split by keyword rather than physically sealed.

In current **`TrueSpan v0.4.6+` (`14e98d9`, post `S0 + R0 + P0–P5.1`)**:
- **Orthogonal 26-module decoupling (`store / retrieval / readout / context_renderer`)**: Zero `numpy` in `store.py`, zero internal imports in `context_renderer.py`, zero top-level `tenant_pool` import in `service.py`, `11` passive core SQLite WAL tables (`18` exact `CREATE TABLE` defs across `truespan/`), and `0` passive D5/D6 sidecar load (`overview_mode="off"` default).
- **Human-primary, assistant-subordinate indexing & elastic Top-12 D2**: Bound and unbound assistant spans never enter the primary user retrieval pool (`admitted_span_mask`); up to `2` top-30 relevant subordinate assistant spans nest under each selected SB. Elastic multi-anchor retrieval (`cond_a` pure-semantic, `cond_b` corpus-wide, `cond_c` strong kernel) and directed anti-backflow graph closure unblock cross-session `after`/`continued_by` without threshold soup.
- **Explicit lifecycle governance & §4.1 hygiene**: Forward Immutable SB JSON contract (`19` structural regexes, `sanitize_sb_text_numbers` deleted) emits memory-side `happened` (`past|open|unknown`), `settles`, and `retracts` alongside `updates`, `contradicts`, and `forgets`. D4 renders `[FORGET] -> [STANDING] -> [CONFLICT] -> [HISTORY] -> [HOT_TAIL]` with zero editorial/terminator stamps and zero fabricated timestamps (`spans.time_given`).
- **`forgets` physical sealing, surgical standing protection & on-demand tombstones**: Sets `is_sealed = 1` on forgotten spans and adjacent echoes (including `"SELF"` forget resolution & Tier-3 predecessor isolation), protects surviving attributes of multi-attribute `standing` blocks via partial-forget redaction, applies co-located `[REDACTED]` readout redaction (`18/18` `100%` zero-leak probes), and gates `[FORGET]` tombstones via `pre_seal_hits`.
- **Regex-free standing & multi-event timeline skeleton**: Deleted `_STANDING_FORMAT_DIRECTIVE_RE` and `MACRO_OVERVIEW_QUERY_RE`; standing renders woken quotes + compact 1-line stems, and `broad_multi_session` dispersion adds `context_only` timeline skeletons without loading offline/sleep `Stretch` (`Surface-2`) sidecars.
- **Production extensions**: Zero-binary `span_assets` slots, native zero-LLM `session_search` (`POST /v1/memory/session_search`), `< 50 ms` `defer_compile` WAL fast persist, span-level dedup, pull/commit `/v1/memory/sleep/{prepare,commit}`, vectorized `project_tree` (`>110×` speedup), and `/v1/memory/export_timeline`.

---

## 3. Gen-2 TrueSpan Empirical Scope (Strictly Scoped)

| Suite / Probe | Scope & Sample Size | Measured Result |
| --- | --- | --- |
| **`SLQ-60`** (`Synthetic-Life-Quant v1.1.1`) | `n = 60`, `1,061` blocks, Chinese/bilingual, 120-pack double-blind independent judge | **`82.76%`** vs `P1+ 69.64%` (`+13.12 ± 4.19 pp, t = +3.13`), `0/60` stale-claim errors; `60/60` bit-exact readout preserved on `N >= 150` stores |
| **`Companion-18`** | `n = 18`, live `2,702`-block store (deterministic adversarial regression probe, not large-scale stat benchmark) | `uncertain` mode **`Abstain F1 = 0.957`** (`Answerable 6/6`, `OOD 6/6`, `Adversarial 5/6`; up from `0.909` in `v0.4.1`) |
| **`Real-30`** | `n = 3` time cutoffs (qualitative/directional compression check; private raw transcripts stay local) | **`93.36%`** context savings (`28,433` vs `428,437` tokens); anti-hallucination `12.5 vs 12.0` vs full-raw stuffing |
| **Frozen Gen-1 `122Q × 2-Pass`** | `BEAM-100K` (`n = 60`) + `PM2-32K` (`n = 62`), `gemini-4-hydrogen-low`, zero-recompilation 3-tier attribution | Raised `33.00 / 30.07` → `42.49 / 41.07` (`+9.49/+11.00`) → `43.99 / 44.34` (`+10.99/+14.27`); with `BAAI/bge-m3` re-embed, `BEAM-100K` reached `49.44 / 48.49` (indistinguishable from `P1 49.26`, `|t| <= 0.17`); remaining `-18.68..-19.03` gap vs `Gen-1 Arm 10b (63.02)` isolated to `PM2-32K` broad-profile compilation breadth (`1–2` standing blocks / `1.7k–4.0k` chars vs `18.0k`) |
| **Concurrency, Race & Mode A/B Audit (`v0.4.3/v0.4.4`)** | Three-lock split, `consume_for_wake`, 48-turn open fixture, `K=3` compiler variance | **`17.8× / 12.5×`** concurrent `search` P50 speedup under slow `sleep()` load; **`100/100`** atomic `consume_for_wake` race interception; **`18/18` (`100%`)** co-located `[REDACTED]` zero-leak probes; **`108/108` (`100%`)** Mode A vs Mode B equivalence (`96.3%` inline fast-path hit rate) |

### 3.1 `122Q` Same-Ruler Mechanism Repair Progression (`S0 + R0 + P0–P5.1`, 2026-12-28 – 2026-12-29)

Evaluated on the unified `122Q` lab ruler (`BEAM-100K` `n = 60` + `PM2-32K` `n = 62`, fixed `gemini-4-hydrogen-low` reader/judge, `fastembed:BAAI/bge-small-en-v1.5` 384d, D4-native `rendered_context`, `decision_mode="off"`, `overview_mode="off"`):

| Milestone / Commit | Compile Mode | `BEAM-100K` (`n=60`) | `PM2-32K` (`n=62`) | `ALL 122Q` | Mean Chars (BEAM / PM2) | Key Telemetry / Notes |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `bdd9ad2` Base (`R0`, pre-repair) | Frozen 5 stores (1P) | 41.07 | 53.23 | 47.25 | 11.3k / 4.7k | Pre-`P0` default baseline |
| `e9ed1be` (`P0–P5` zero-recompile) | Frozen 5 stores (1P) | 54.12 | 56.45 | 55.31 | 15.4k / 6.2k | `+8.06` vs Base via pure mechanism repair, `0` sidecars |
| `e9ed1be` (`P0–P5` fresh recompile) | Fresh 5 stores (2P avg) | 55.59 | 53.23 | 54.39 | 11.5k / 5.3k | Exposed 4 schema/recall/SELF-forget/date bugs fixed in `P5.1` |
| **`14e98d9` (`P5.1` fresh recompile)** | **Fresh 5 stores (2P avg)** | **56.29** | **55.64** | **55.97** | **19.0k / 9.7k** | **Pass 1 `57.70` / Pass 2 `54.23`; `+8.72` vs Base; `517/517 happened`, `48/48` concrete forgets, `0` fake timestamps, `[]` passive sidecars, `23–29 ms` hot latency** |
| *Ref:* `v0.1-aml2026` (`99a2645`) | Gen-1 frozen (2P avg) | 58.58 | 62.90 | 60.77 | 91.5k / 53.4k | Early AML baseline (`~5×` readout volume) |
| *Ref:* `v0.1.0-gen1` (`0fd31e9`) | Gen-1 sealed (2P avg) | 60.64 | 65.32 | 63.02 | 31.4k / 18.0k | Gen-1 sealed reference ruler |

> **Honest open micro-items on `14e98d9`**: Two minor defects remain tracked for follow-up: (1) cleaning up `[REDACTED]`-only standing stubs when all items inside a standing snippet are redacted, and (2) 1/14 cross-block forget leak in `PM2-32K` where a related attribute sits in a separate unlinked block. Full per-stage breakdown lives in [MECHANISM_AUDIT_AND_REPAIR_LOG_20261228.md](MECHANISM_AUDIT_AND_REPAIR_LOG_20261228.md).

Full audit reports:
- [Mechanism audit & repair log (S0/R0/P0–P5.1, 2026-12-28 – 12-29)](MECHANISM_AUDIT_AND_REPAIR_LOG_20261228.md)
- [v0.4.3/v0.4.4 concurrency, variance & Mode A/B audit](TRUESPAN_V043_CONCURRENCY_VARIANCE_EQUIVALENCE_AUDIT_20261215.md)
- [122Q same-ruler audit (2026-12-14)](GEN2_ON_GEN1_122Q_SAME_RULER_AUDIT_20261214.md)
- [v0.4.1 sealed handover & audit report](TRUESPAN_V041_SEALED_HANDOVER_AND_AUDIT_REPORT_20261214.md)
- [Technical report (AML 2026, Chinese)](TECHNICAL_REPORT.md)

---

## 4. Internal Pipeline Architecture (Orthogonal `D1–D4` Hot Path & Offline/Sleep `D5/D6`)

```text
Hot Path (online ingest & 23–29 ms passive search; 0 D5/D6 sidecars loaded):
  raw messages ──segmenter.py (source_kind, time_given)──▶ immutable Span (M<k>.<p>)
     │ Mode A (<mr_mem_proposal>, 0 LLM) or Mode B (Forward Immutable JSON, 1 LLM/window)
     ▼
  Append-Only SB (store.py / storage_sqlite.py) ◀──1:1 bidirectional pointers──▶ Span
     │ governance_edges (after / updates / retracts / settles / contradicts / forgets)
     ▼
  D2 retrieval.py (human-primary, elastic Top-12) ─▶ D3 readout.py (stateless) ─▶ D4 context_renderer.py

Offline / Sleep Sidecars (lazy-loaded on sleep / export_timeline / opt-in overview):
  active SBs ──▶ stretch.py (4-slot cards, Surface-2 isomorphism) ──▶ project_tree.py & inspiration_trigger.py
```

### Dual Integration Modalities

- **Mode A — Host-Driven Inline / Topology A Canonical Admission**: When a host already runs an online reasoning model (e.g., Mind-Runtime Body or WorkBench agent emitting `<mr_mem_proposal>` alongside its reply under Topology B, or calling `SemanticAdmissionService.admit` with verified `SourceRef` metadata under Topology A; see [ADR-0003](ADR-0003-DUAL-DEPLOYMENT-SOURCE-AUTHORITY.md)), MR-Mem executes deterministic `contract.py` validation, lifecycle settlement (`updates`, `retracts`, `settles`, `contradicts`, `forgets`), and durable admission with zero extra compilation LLM calls on the fast path (`96.3%` hit rate, `108/108` `100%` equivalence with Mode B). Malformed proposals degrade cleanly to Mode B compilation.
- **Mode B — Full-Managed TrueSpan Engine (`truespan_v41`)**: When mounted as a standalone HTTP sidecar (`/v1/memory/{add,search,session_search,sleep,export_timeline,purge}`) or MCP server (`mr-mem-mcp`), MR-Mem runs `segmenter.py` (`source_kind` + `time_given`) → Session-Native forward immutable JSON compilation (`agy_sub` / `gemini_batch` / stateless API) or `< 50 ms` `defer_compile` WAL hot-tail → SQLite WAL persistence (`11` passive core tables) → human-primary elastic D2 retrieval, stateless D3 readout (with `<= 2` subordinate assistant spans, regex-free standing stems + quotes, surgical multi-attribute forget protection, `pre_seal_hits` tombstones, `context_only` timeline skeletons), and D4 canonical rendering (`[FORGET] -> [STANDING] -> [CONFLICT] -> [HISTORY] -> [HOT_TAIL]`).

### Local vs. Cloud Security Dataflow

1. **100% local zero-egress baseline**: Local vector encoding (`BAAI/bge-small-zh-v1.5`, 512-dim ONNX with `HF_HUB_OFFLINE=1`), SQLite WAL persistence, and default retrieval (`MR_MEM_TRUESPAN_DECISION_MODE=off`) execute entirely in-process with zero outbound network traffic.
2. **Optional cloud egress safeguards** (only when cloud compilation or `decision_mode=uncertain|always` is explicitly enabled):
   - **`security.py`**: Pre-storage secret scanning (HTTP 400 zero-disk rejection when `reject_on_secret=True`) and pre-egress credential/PII scrubbing (`scrub_egress_text`).
   - **`tenant_pool.py`**: `per_user` isolated SQLite databases and independent whitening baselines (`corpus_mean_blob`).
   - **`purge.py`**: `/v1/memory/purge` reference-counted cascading deletion with physical byte zeroing across SQLite and WAL.
   - **`AuditLedger`**: Tamper-evident zero-plaintext SHA-256 hash-chained audit log.
   - **Paid Tier zero-retention requirement**: Cloud compilation or `gemini-decision-1` on private conversations must bind a Paid Tier zero-retention API key.

---

## 5. Optional `gemini-decision-1` Abstention Gate Economics

- **Native billing & no-caching property**: `gemini-decision-1` evaluates `has_relevant_evidence` and per-candidate `rel_<global_id>` probabilities in one forward pass with **zero output tokens** billed at **`$0.10 / 1M` input tokens**. The Decisions API does not support Context Caching or Batch discounts.
- **Local Gate 0 / Gate 1 bypass**: In `uncertain` mode, high-significance hits (`max_z >= 6.5` without temporal/location anchor or verification-question cue) bypass cloud calls locally (`0` calls, `0 ms`). On stores with `active_block_count >= 150`, `fallback_argmax_used == True` short-circuits locally at Gate 0; on `< 150` blocks, Gate 0 blind abstention is disabled so `gemini-decision-1` inspects candidates directly.
- **Measured spend & break-even**:
  - `SLQ-60` (`n = 60`, `1,061` blocks): `60/60 (100%)` answerable queries retained (`SpRec = 0.7425` vs `off 0.7480`), gate bill **`$0.0228 / 60` queries** (~`3,800` input tok = **`$0.00038`/query**), cutting downstream readout by **`6,437` tok/query** (`19,919 → 13,482`, **`-32.3%`**, `734` DAG edges preserved, `0` errors).
  - `122Q` (`v0.4.2 bge-m3`, `uncertain`): total gate bill **`$0.01574 / 122` queries** (`157,369` input tok, `0` errors).
  - **Net cost break-even**: Derived from the `SLQ-60` trigger distribution, enabling `uncertain` saves net cost whenever the downstream answering model's uncached input price exceeds **`$0.06 / 1M` tokens**.

---

## 6. Path A / Path B Maturity & Unverified Open Boundaries

- **Path A (long-horizon evidence retrieval, bitemporal state governance & abstention gate)**: Orthogonally decoupled (`S0 + R0 + P0–P5.1`) and verified at `14e98d9` (`728 passed, 1 skipped` pytest, `0` ruff errors, `5/5` anti-entropy ratchets, `144/144` Mind-Runtime, `18/18` Agent-WorkBench, `17/17` LCE).
- **Path B (offline/sleep `Stretch` `Surface-2` isomorphism, emergent `ProjectTree` & active inspiration)**: Strictly decoupled from synchronous passive `search()` (`0` passive sidecar load); hard-gated skeleton (`H1–H4` zero-LLM filters, atomic lease state machine) landed and under live natural-traffic silent observation.
- **Open boundaries (explicitly unverified / tracked)**:
  1. **Language encoder**: Default `BAAI/bge-small-zh-v1.5` + mixed CJK/ASCII BM25 (`tokenize_mixed`) targets Chinese and mixed ZH/EN engineering/dialogue corpora. Pure-English or multilingual deployments must switch encoders (e.g., `BAAI/bge-m3` or `BAAI/bge-small-en-v1.5`) and run full offline recomputation of `embed_vectors` and `corpus_mean_f32` (`scripts/reembed_truespan_sqlite.py`). Never mix vectors from different encoders in one cosine space.
  2. **Remaining `14e98d9` micro-items**: Two concrete micro-items remain tracked for follow-up — cleaning `[REDACTED]`-only standing stubs after partial forget redaction, and closing `1/14` cross-block forget leak in `PM2-32K` where a related attribute resides in an unlinked separate SB.
  3. **Upstream compilation boundary**: Broad zero-lexical-overlap profile coverage and implicit forget/contradiction recall remain bounded by upstream compilation quality (note `BEAM:contradiction_resolution` and `PM2` gap vs. `0fd31e9`).
  4. **Multi-seed compilation variance**: Pre-compilation span slicing (`segmenter.py`) is deterministic, while `122Q` and `SLQ-60` blind evaluations condition on single fresh-compiled stores; multi-seed recompilation variance across models is not yet separately grid-scanned.
