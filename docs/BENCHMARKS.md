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
| **Overall** | **59.78** | 26th — tight first-tier pack: **1.44 pts** off Open-Source #1 (`Resurface 61.22`), **2.50 pts** off #5 / Commercial #3 (`Gedo Memory 62.28`), **4.54 pts** off overall #2 (`AIDBS-Groundata 64.32`; only #1 `MemoraX 69.26` pulled away) |
| A — Explicit fact recall | 61.93 | — |
| B — Relations & multi-hop reasoning | 57.68 | — |
| C — Time & event sequence | 56.59 | — |
| **D1 — New value overrides old** | **77.6** | **tied 4th** |
| **D2 — Contradiction resolution** | **76.4** | **tied 4th** |

*Note:* The evaluation finished on 2026-11-04 and the leaderboard published on 2026-11-19 after platform re-grading. The preliminary average shown at completion on 11-02 was 54.37 ([technical report §4.1](TECHNICAL_REPORT.md)); the re-graded leaderboard figure (59.78) is final.

### Reproducible Full-Track Cost

| Item | Submitted Configuration (`feat/aml-20261013`) |
| --- | --- |
| Suite size | Textual Memory track (`ldbd-textual-official-suite-v1`): 6,000+ evaluation instances, 32 data sources, **~300M raw input corpus tokens** ingested via `Add` (uncached dataset scale, not prompt-cache-inflated API totals; [AML repo](https://github.com/AML-memory/agent-memory-leaderboard)) |
| Compiler | DeepSeek v4.1 flash (1017), at most 2 calls per window |
| Embeddings | `qwen3.7-text-embedding-flash`, locally cached by text hash |
| Total spend | Compiler ~¥130 + embeddings ~¥5 ≈ **¥135** (~¥0.45 / 1M raw input corpus tokens; dev estimate was ¥3,000–5,000) |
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

### Historical Limits (`feat/aml-20261013`) vs. Current `TrueSpan v0.4.6`

In the frozen `feat/aml-20261013` run, weakest preliminary sub-scores were personalization/care (`E = 47.21`) and deletion/forgetting (`D3 = 20.00`) because forget turns were split by keyword rather than physically sealed.

In current **`TrueSpan v0.4.6`**:
- **`forgets` physical sealing & co-located redaction**: Sets `is_sealed = 1` on both user source spans and adjacent assistant echoes (blocked across normal retrieval, `raw_fallback_z`, and time-window replay), applies co-located `[REDACTED]` readout redaction (`18/18` `100%` zero-leak adversarial probes), and adds `v0.4.5` Gate-2 single/same-shard forget closure (`CN-24` `0` leaks, `PM2` `13/14`).
- **Standing preferences**: Explicit `standing=True` blocks serve via an independent `<= 1,200c` slot evaluated inside `decision_filter`, plus `v0.4.5` implicit-persona standing wakeup and `Null-Z` anti-starvation.
- **`v0.4.6` production extensions**: Zero-binary `span_assets` slots, native zero-LLM `session_search` (`POST /v1/memory/session_search` & `memory_session_search`), `defer_compile` two-stage fast WAL persist (`< 50ms`, 0 LLM calls), span-level dedup, pull/commit `/v1/memory/sleep/{prepare,commit}`, vectorized `project_tree` (`>110×` speedup) fused with `Stretch` / `CROSS_SESSION_BRIDGE`, and `/v1/memory/export_timeline`.

---

## 3. Gen-2 TrueSpan Empirical Scope (Strictly Scoped)

| Suite / Probe | Scope & Sample Size | Measured Result |
| --- | --- | --- |
| **`SLQ-60`** (`Synthetic-Life-Quant v1.1.1`) | `n = 60`, `1,061` blocks, Chinese/bilingual, 120-pack double-blind independent judge | **`82.76%`** vs `P1+ 69.64%` (`+13.12 ± 4.19 pp, t = +3.13`), `0/60` stale-claim errors; `60/60` bit-exact readout preserved on `N >= 150` stores |
| **`Companion-18`** | `n = 18`, live `2,702`-block store (deterministic adversarial regression probe, not large-scale stat benchmark) | `uncertain` mode **`Abstain F1 = 0.957`** (`Answerable 6/6`, `OOD 6/6`, `Adversarial 5/6`; up from `0.909` in `v0.4.1`) |
| **`Real-30`** | `n = 3` time cutoffs (qualitative/directional compression check; private raw transcripts stay local) | **`93.36%`** context savings (`28,433` vs `428,437` tokens); anti-hallucination `12.5 vs 12.0` vs full-raw stuffing |
| **Frozen Gen-1 `122Q × 2-Pass`** | `BEAM-100K` (`n = 60`) + `PM2-32K` (`n = 62`), `gemini-4-hydrogen-low`, zero-recompilation 3-tier attribution | Raised `33.00 / 30.07` → `42.49 / 41.07` (`+9.49/+11.00`) → `43.99 / 44.34` (`+10.99/+14.27`); with `BAAI/bge-m3` re-embed, `BEAM-100K` reached `49.44 / 48.49` (indistinguishable from `P1 49.26`, `|t| <= 0.17`); remaining `-18.68..-19.03` gap vs `Gen-1 Arm 10b (63.02)` isolated to `PM2-32K` broad-profile compilation breadth (`1–2` standing blocks / `1.7k–4.0k` chars vs `18.0k`) |
| **Concurrency, Race & Mode A/B Audit (`v0.4.3/v0.4.4`)** | Three-lock split, `consume_for_wake`, 48-turn open fixture, `K=3` compiler variance | **`17.8× / 12.5×`** concurrent `search` P50 speedup under slow `sleep()` load; **`100/100`** atomic `consume_for_wake` race interception; **`18/18` (`100%`)** co-located `[REDACTED]` zero-leak probes; **`108/108` (`100%`)** Mode A vs Mode B equivalence (`96.3%` inline fast-path hit rate) |

Full audit reports:
- [v0.4.3/v0.4.4 concurrency, variance & Mode A/B audit](TRUESPAN_V043_CONCURRENCY_VARIANCE_EQUIVALENCE_AUDIT_20261215.md)
- [122Q same-ruler audit](GEN2_ON_GEN1_122Q_SAME_RULER_AUDIT_20261214.md)
- [v0.4.1 sealed handover & audit report](TRUESPAN_V041_SEALED_HANDOVER_AND_AUDIT_REPORT_20261214.md)
- [Technical report (AML 2026, Chinese)](TECHNICAL_REPORT.md)

---

## 4. Internal Pipeline Architecture (`V_matter` / `V_logic`, Mode A vs. Mode B)

```text
raw messages (human / named peers / down-weighted AI) ──BM25 + vectors (RRF)──▶ raw evidence (P1)
   │ compile in natural-breakpoint windows (≤ 2 calls/window), slicing spans & two-way pointers
   ▼
SB: minimal complete unit ◀──two-way index (own / pasted / standing)──▶ exact raw spans
   ├─▶ V_matter (propositional) ──▶ stretches (cause→who→when→what→outcome) ──▶ Line / Tree (Path B)
   └─▶ V_logic (sparse relational) ──▶ cross-domain structural discovery (/discover, logic_k)
```

### Dual Integration Modalities

- **Mode A — Host-Driven Inline / Stage 5 Canonical Admission**: When a host already runs an online reasoning model (e.g., Mind-Runtime Body emitting `<mr_mem_proposal>` alongside its reply, or calling `SemanticAdmissionService.admit` with verified `SourceRef` metadata), MR-Mem runs deterministic `contract.py` set-bijection validation, lifecycle settlement (`updates`, `contradicts`, `forgets`), and durable admission with zero extra compilation LLM calls on the fast path (`96.3%` hit rate, `108/108` `100%` equivalence with Mode B). Malformed proposals degrade cleanly to the incremental compiler fallback.
- **Mode B — Full-Managed TrueSpan Engine (`Stage 1–7`)**: When mounted as a standalone HTTP sidecar (`/v1/memory/{add,search,sleep}`) or MCP server (`mr-mem-mcp`), MR-Mem executes `segmenter.py` `source_kind` slicing (`user_authored`, `pasted_external`, `tool_log`, `longform_essay`) → cold/hot window compilation & `close_orphan_assistant_evidence` → SQLite WAL admission (`SQLiteTrueSpanRepository`) → whitened null-distribution retrieval, independent `standing_blocks` (`<= 1,200c`), on-demand `[FORGET]` tombstones, and episodic time-window replay (`time_from`, `time_to`, `include_spans`, `include_noop`).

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

- **Path A (long-horizon evidence retrieval, bitemporal state governance & abstention gate)**: Sealed and production-verified through `v0.4.6+`, hardened on `2026-12-24` (`61b279a` → `c579e53`) with `a4r_v2` bitemporal de-coning/identifier isolation (cross-project mixed stretches `8 → 0`, probe false cross-project edges `43 → 0`, high-confidence Stage-D links `4 → 8`), chain-preserving `updates` active-head ranking, zero-DDL read-only search, and single-track `compiled_first` guardrails (`760 passed, 1 skipped` across 47 LOC-ratcheted `truespan` modules).
- **Path B (compiled cognition, epistemic/terminator sidecars, splice/line projection, 3-mode cognition, memory metabolism & structured semantic frames)**:
  - **Landed on `main` (`0572cea` → `61b279a` → `c579e53`)**: Compiled cognition baselines & universal derivation rejection/reopen (`compiled_first`), memory-side epistemic stance & morning-evening terminator (`LCE_FROZEN.md §4.1` zero QA leak), dual-axis evolution (`STATE_CHANGE` / `CORRECTION_RETRACTION`), late-arrival edge splicing & k-hop local line projector, bright-side active threads & 3-mode cognition (`EXECUTION`/`DAYDREAM`/`DREAM`), Puzzle 6 memory metabolism & global raw-evidence closure (90-day non-destructive `standing` cold decay, non-destructive `NOOP` rescan candidates, `subagent:*` `PROVISIONAL` isolation + monotonic promotion), and a 3-round adversarial `autoreviewer` `PASS` (0 P0/P1/P2).
  - **Part B Structured Semantic Frame controlled `$0.00` benchmark (`SLQ-Synthesis`, `n=54` populated 4-slot stretches, local `BAAI/bge-small-zh-v1.5`)**:
    - `A` (NL 4-slot full): `domain_leakage_pearson = 0.2898`, `incoming_epistemic_contamination = 1.13%`, `external_gold_recall@5 = 0.25` (`n=4`).
    - `A2` (NL 4-slot + epistemic gate): `domain_leakage_pearson = 0.1432`, contamination **`0.0%`**, `recall@5 = 0.25`.
    - `B` (58-dim deterministic discrete frame): `domain_leakage_pearson = 0.0584` (`5.0×` cleaner), contamination **`0.0%`**, `recall@5 = 0.0` (honestly exposes coarse regex-slot recall loss).
    - `C` (Hybrid frame + de-domained NL): `domain_leakage_pearson = 0.0982` (`3.0×` cleaner), contamination **`0.0%`**, `recall@5 = 0.25`; red-team unexecuted planned probe `S807` blocked (`epistemic_compatible = false`) against executed stretches.
    - *Takeaway*: Hybrid (`C`) is the current pragmatic optimum; true pure-structural compilation requires sleep-time LLM-compiled continuous compositional semantic graphs rather than larger deterministic regex tables.
- **Open boundaries (explicitly unverified)**:
  1. **Post-audit SLQ-Suite v3.1 re-eval on `c579e53`**: Pre-audit Run-5 blind evaluation (`mrmem_prod_v047k_6k = 91.44`, `43/54` full-100 vs. `a71561b = 90.76`, `40/54`) was measured before removing `[SUPERSEDED_BY]` text tags and converging `include_guardrails` to `compiled_first`; end-to-end re-benchmarking of both `evidence_only` and `compiled_first` on `c579e53` has not yet been re-run.
  2. **Language encoder**: Default `BAAI/bge-small-zh-v1.5` + mixed CJK/ASCII BM25 (`tokenize_mixed`) is tuned for Chinese and mixed ZH/EN engineering/dialogue corpora. Pure-English or multilingual deployments must switch encoders and run full offline recomputation of `embed_vectors` and `corpus_mean_blob` (`scripts/reembed_truespan_sqlite.py`). Never mix vectors from different encoders in one cosine space.
  3. **Small-corpus & scaling band**: `< 150`-block continuous scaling (`b_floor * ln(max(N, 2)) / ln(150)`) and offline `BAAI/bge-m3` re-embedding are verified only on five ~100-block (`89–111` blocks) pure-English stores (`BEAM-100K` / `PM2-32K`). Cross-lingual ZH↔EN attenuation, `50 → 1,000` block monotonicity, and other multilingual encoders have not yet been grid-scanned.
  4. **Upstream compilation boundary**: `raw_fallback_z = 5.30` provides a verbatim safety net for unsealed isolated facts, but broad zero-lexical-overlap profile coverage and implicit forget tagging remain bounded by upstream compilation quality.
  5. **Multi-seed compilation variance**: Pre-compilation span slicing (`segmenter.py`) is deterministic, while `122Q` and `SLQ-60` blind evaluations condition on a single temperature-0.0 compiled store; cross-seed multi-run recompilation variance is not yet separately quantified.
