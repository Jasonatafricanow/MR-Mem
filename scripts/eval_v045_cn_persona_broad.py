#!/usr/bin/env python3
"""Benchmark runner for CN-Persona-Broad-24 (MR-Mem v0.4.5).

Supports:
- Cold-start compilation (`FastLibraryBuilder.run_coldstart_pipeline`, 32k shards, per-session)
- Streaming hot-start compilation (`DynamicSessionRuntime` / `TrueSpanV41Service.add` micro-windows)
- Retrieval evaluation (`SpRec`, `FullQ`, `MeanTok`, `MedTok`, B3 forget readout leaks)
- Matched-budget zero-LLM `P1` baseline (raw-span BM25 + dense cosine RRF)
- 2-Pass end-to-end QA & grading (`gemini-4-hydrogen-low`) across B1 / B2 / B3
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import re
import statistics as st
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections import defaultdict
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from mr_mem_aml.truespan.decision_filter import (  # noqa: E402
    GeminiDecisionConfig,
    GeminiDecisionFilter,
)
from mr_mem_aml.truespan.engine import SimpleBM25, dewrap_query  # noqa: E402
from mr_mem_aml.truespan.runtime_modes import FastLibraryBuilder  # noqa: E402
from mr_mem_aml.truespan.segmenter import presegment_messages  # noqa: E402
from mr_mem_aml.truespan.service import (  # noqa: E402
    TrueSpanV41Service,
    _make_bge_onnx_encoder,
    _split_prompt_for_egress,
)
from mr_mem_aml.truespan.storage_sqlite import SQLiteTrueSpanRepository  # noqa: E402

DEFAULT_FIXTURE = REPO_ROOT / "tests" / "fixtures" / "truespan_v045_cn_persona_broad_24q.json"
_FASTEMBED_CACHE = Path(
    os.environ.get("FASTEMBED_CACHE_PATH") or Path(tempfile.gettempdir()) / "fastembed_cache"
)
DEFAULT_BGE_ZH_DIR = Path(
    os.environ.get("MR_MEM_BGE_ZH_DIR")
    or (
        _FASTEMBED_CACHE
        / "models--Qdrant--bge-small-zh-v1.5"
        / "snapshots"
        / "46fbe35fd4374a00fee7de77dfddaeb6dd6a2c59"
    )
)
DEFAULT_BGE_M3_DIR = Path(
    os.environ.get("MR_MEM_BGE_M3_DIR") or (_FASTEMBED_CACHE / "models--Xenova--bge-m3")
)


def estimate_llm_tokens(text: str) -> int:
    if not text:
        return 0
    cjk = sum(1 for c in text if "\u2e80" <= c <= "\u9fff" or "\uf900" <= c <= "\uffef")
    ascii_alnum_runs = re.findall(r"[A-Za-z0-9_]+", text)
    ascii_toks = sum(max(1, (len(r) + 3) // 4) for r in ascii_alnum_runs)
    other_sym = len(text) - cjk - sum(len(r) for r in ascii_alnum_runs)
    ws = sum(1 for c in text if c.isspace())
    punct = max(0, other_sym - ws)
    return int(round(0.66 * cjk + ascii_toks + 0.55 * punct + 0.05 * ws))


def _require_paid_api_guard(label: str) -> Any:
    scripts_dir = str(Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from _paid_api_guard import PaidApiBudgetGuard

    return PaidApiBudgetGuard(label=label)


def load_gemini_keys() -> list[str]:
    env_k = (os.environ.get("GEMINI_API_KEY") or "").strip()
    if env_k:
        return [env_k]
    raise RuntimeError(
        "GEMINI_API_KEY environment variable is required; plaintext local key files are forbidden."
    )


class GeminiPoolClient:
    """Thread-safe Paid Tier Gemini API client with key rotation and backoff."""

    def __init__(
        self,
        keys: Sequence[str],
        *,
        model: str = "gemini-4-hydrogen",
        thinking: str = "LOW",
        temperature: float = 0.0,
    ) -> None:
        self._budget_guard = _require_paid_api_guard(f"eval_v045_cn24:{model}")
        self._keys = list(keys)
        self._dead: set[str] = set()
        self._cycle = itertools.cycle(self._keys)
        self._lock = threading.Lock()
        self.model = model
        self.thinking = thinking
        self.temperature = float(temperature)
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0

    def _next_key(self) -> str:
        with self._lock:
            for _ in range(len(self._keys)):
                k = next(self._cycle)
                if k not in self._dead:
                    return k
            raise RuntimeError("All Gemini API keys are depleted")

    def _mark_dead(self, key: str) -> None:
        with self._lock:
            self._dead.add(key)

    def complete(
        self,
        prompt: str,
        *,
        max_output_tokens: int = 8192,
        temperature: float | None = None,
        split_static: bool = True,
    ) -> str:
        if split_static:
            static_prefix, dynamic_footer = _split_prompt_for_egress(
                prompt, scrub_egress=True, redact_pii=False
            )
        else:
            static_prefix, dynamic_footer = "", prompt

        body: dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": dynamic_footer}]}],
            "generationConfig": {
                "temperature": self.temperature if temperature is None else float(temperature),
                "maxOutputTokens": int(max_output_tokens),
                "thinkingConfig": {"thinkingLevel": self.thinking},
            },
        }
        if static_prefix:
            body["systemInstruction"] = {"parts": [{"text": static_prefix}]}
        payload_bytes = json.dumps(body, ensure_ascii=False).encode("utf-8")
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        )

        self._budget_guard.before_call()
        last_err = ""
        for attempt in range(8):
            key = self._next_key()
            req = urllib.request.Request(
                url,
                data=payload_bytes,
                headers={"Content-Type": "application/json", "x-goog-api-key": key},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=120) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                um = data.get("usageMetadata") or {}
                with self._lock:
                    self.calls += 1
                    self.input_tokens += int(um.get("promptTokenCount") or 0)
                    self.output_tokens += int(um.get("candidatesTokenCount") or 0)
                self._budget_guard.record_usage_metadata(self.model, um)
                cands = data.get("candidates") or []
                parts = ((cands[0].get("content") or {}).get("parts") or []) if cands else []
                text = "".join(str(p.get("text") or "") for p in parts if not p.get("thought"))
                if text.strip():
                    return text
                last_err = (
                    f"empty text (finishReason={cands[0].get('finishReason') if cands else None})"
                )
            except urllib.error.HTTPError as exc:
                err_body = exc.read().decode("utf-8", "replace")[:300]
                last_err = f"HTTP {exc.code}: {err_body}"
                elow = err_body.lower()
                if exc.code in (401, 402, 403) or (
                    exc.code == 429
                    and ("limit: 0" in elow or ("billing" in elow and "retry" not in elow))
                ):
                    self._mark_dead(key)
                    continue
                if exc.code not in (429, 500, 502, 503, 504):
                    raise RuntimeError(last_err) from exc
            except Exception as exc:  # noqa: BLE001
                last_err = f"{type(exc).__name__}: {str(exc)[:200]}"
            time.sleep(min(45.0, 3.0 * (1.7**attempt)))
        raise RuntimeError(f"Gemini call failed after retries: {last_err}")


def make_encoder(
    encoder_kind: str,
    *,
    model_path: str = "",
    cache_path: str = "",
) -> tuple[Callable[[list[str]], np.ndarray], str, int]:
    kind = encoder_kind.strip().lower()
    if kind in ("bge_zh", "bge-small-zh-v1.5"):
        mp = Path(model_path) if model_path else DEFAULT_BGE_ZH_DIR
        fn = _make_bge_onnx_encoder(mp, max_length=512, stride=256)
        return fn, "BAAI/bge-small-zh-v1.5", 512
    if kind in ("bge_m3", "bge-m3"):
        mp = Path(model_path) if model_path else DEFAULT_BGE_M3_DIR
        fn = _make_bge_onnx_encoder(mp, max_length=512, stride=256)
        return fn, "BAAI/bge-m3", 1024
    # Cloud embedding backends (added in Phase 2; paid API guard enforced by default)
    from mr_mem_aml.truespan.service import _make_cloud_embedding_encoder  # noqa: E402

    if kind in ("qwen", "qwen3.7", "qwen3.7-text-embedding-flash"):
        guard = _require_paid_api_guard("eval_v045_cn24:dashscope-embed")
        raw_fn, dim = _make_cloud_embedding_encoder(
            provider="dashscope",
            model="qwen3.7-text-embedding-flash",
            dimension=1024,
            cache_path=cache_path or None,
        )

        def _guarded_qwen(texts: list[str]) -> np.ndarray:
            guard.before_call()
            out = raw_fn(texts)
            guard.record_embed_texts("qwen3.7-text-embedding-flash", texts)
            return out

        return _guarded_qwen, "qwen3.7-text-embedding-flash", dim
    if kind in ("gemini", "gemini-embedding-001"):
        guard = _require_paid_api_guard("eval_v045_cn24:gemini-embed")
        raw_fn, dim = _make_cloud_embedding_encoder(
            provider="gemini",
            model="gemini-embedding-001",
            dimension=1024,
            cache_path=cache_path or None,
        )

        def _guarded_gemini(texts: list[str]) -> np.ndarray:
            guard.before_call()
            out = raw_fn(texts)
            guard.record_embed_texts("gemini-embedding-001", texts)
            return out

        return _guarded_gemini, "gemini-embedding-001", dim
    raise ValueError(f"Unsupported encoder_kind: {encoder_kind!r}")


def compile_coldstart_store(
    fixture: dict[str, Any],
    *,
    sqlite_path: Path,
    encode_fn: Callable[[list[str]], np.ndarray],
    encoder_id: str,
    client: GeminiPoolClient,
    workers: int = 8,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    msgs = [
        {
            "session_id": m["session_id"],
            "role": m["role"],
            "speaker": m["speaker"],
            "timestamp": m["timestamp"],
            "content": m["content"],
        }
        for m in fixture["messages"]
    ]
    pipe = FastLibraryBuilder.run_coldstart_pipeline(
        msgs,
        compile_llm_fn=lambda p: client.complete(p, max_output_tokens=8192),
        encode_fn=encode_fn,
        plan_llm_fn=lambda p: client.complete(p, max_output_tokens=4096),
        gate2_llm_fn=lambda p: client.complete(p, max_output_tokens=8192),
        default_profile="companion",
        target_shard_chars=32000,
        isolate_sessions=True,
        max_compile_retries=2,
        max_workers=workers,
    )
    store = pipe["store"]
    for suf in ("", "-wal", "-shm"):
        p = Path(str(sqlite_path) + suf)
        if p.exists():
            p.unlink()
    sqlite_path.parent.mkdir(parents=True, exist_ok=True)
    repo = SQLiteTrueSpanRepository(sqlite_path, encoder_id=encoder_id)
    repo.save_store(
        store,
        window_id="W_COLDSTART_CN_PERSONA_BROAD_24",
        mode="coldstart",
        compile_profile="companion",
        encode_fn=encode_fn,
        stage_d_siblings=pipe.get("stage_d_siblings"),
    )
    integrity = repo.verify_integrity()
    assert sum(integrity.values()) == 0, f"Integrity violation: {integrity}"
    stats = _summarize_store_structure(store, integrity, elapsed_s=time.perf_counter() - t0)
    stats["gate2_stats"] = pipe.get("gate2_stats")
    stats["llm_calls"] = client.calls
    stats["input_tokens"] = client.input_tokens
    stats["output_tokens"] = client.output_tokens
    return stats


def compile_streaming_store(
    fixture: dict[str, Any],
    *,
    sqlite_path: Path,
    encode_fn: Callable[[list[str]], np.ndarray],
    encoder_id: str,
    vector_dim: int,
    client: GeminiPoolClient,
    window_turns: int = 3,
) -> dict[str, Any]:
    """Compile fixture incrementally via TrueSpanV41Service / DynamicSessionRuntime windows."""
    t0 = time.perf_counter()
    for suf in ("", "-wal", "-shm"):
        p = Path(str(sqlite_path) + suf)
        if p.exists():
            p.unlink()
    sqlite_path.parent.mkdir(parents=True, exist_ok=True)

    svc = TrueSpanV41Service(
        sqlite_path=sqlite_path,
        compile_profile="companion",
        encode_fn=encode_fn,
        encoder_id=encoder_id,
        vector_dim=vector_dim,
        compile_fn=lambda p: client.complete(p, max_output_tokens=4096),
        compiler_model="gemini-4-hydrogen-low",
    )

    # Group messages into chronological (user, assistant) turns per session, batched by window_turns
    by_sess_turns: list[tuple[str, list[list[dict[str, Any]]]]] = []
    cur_sess = None
    cur_turns: list[list[dict[str, Any]]] = []
    msgs = fixture["messages"]
    i = 0
    while i < len(msgs):
        m = msgs[i]
        sid = m["session_id"]
        if sid != cur_sess:
            if cur_sess is not None:
                by_sess_turns.append((cur_sess, cur_turns))
            cur_sess = sid
            cur_turns = []
        if (
            i + 1 < len(msgs)
            and msgs[i + 1]["session_id"] == sid
            and msgs[i + 1]["role"] == "assistant"
        ):
            cur_turns.append([msgs[i], msgs[i + 1]])
            i += 2
        else:
            cur_turns.append([msgs[i]])
            i += 1
    if cur_sess is not None:
        by_sess_turns.append((cur_sess, cur_turns))

    total_windows = 0
    for s_idx, (sess_id, turns) in enumerate(by_sess_turns, 1):
        for pos in range(0, len(turns), max(1, int(window_turns))):
            batch_turns = turns[pos : pos + max(1, int(window_turns))]
            batch_msgs = [
                {
                    "session_id": sess_id,
                    "role": mm["role"],
                    "speaker": mm["speaker"],
                    "timestamp": mm["timestamp"],
                    "content": mm["content"],
                }
                for t in batch_turns
                for mm in t
            ]
            svc.add(
                {
                    "user_id": "zhouyan",
                    "session_id": sess_id,
                    "compile_profile": "companion",
                    "messages": batch_msgs,
                }
            )
            total_windows += 1
        if s_idx % 6 == 0 or s_idx == len(by_sess_turns):
            active_n = sum(1 for b in svc.runtime.store.blocks if b.lifecycle == "active")
            print(
                f"  [streaming] session {s_idx}/{len(by_sess_turns)} ({sess_id}) "
                f"windows={total_windows} active_sbs={active_n} "
                f"llm_calls={client.calls}",
                flush=True,
            )

    svc.sleep({"user_id": "zhouyan", "discover_inspirations": False})
    integrity = svc.repo.verify_integrity()
    assert sum(integrity.values()) == 0, f"Integrity violation: {integrity}"
    stats = _summarize_store_structure(
        svc.runtime.store, integrity, elapsed_s=time.perf_counter() - t0
    )
    stats["micro_windows"] = total_windows
    stats["window_turns"] = window_turns
    stats["llm_calls"] = client.calls
    stats["input_tokens"] = client.input_tokens
    stats["output_tokens"] = client.output_tokens
    return stats


def _summarize_store_structure(
    store: Any,
    integrity: dict[str, int],
    *,
    elapsed_s: float,
) -> dict[str, Any]:
    active_sbs = [b for b in store.blocks if b.lifecycle == "active"]
    standing_sbs = [b for b in active_sbs if b.standing]
    forgets_sbs = [b for b in store.blocks if b.forgets]
    standing_chars = sum(len(b.text) for b in standing_sbs)
    return {
        "total_spans": len(store.spans),
        "total_sbs": len(store.blocks),
        "active_sbs": len(active_sbs),
        "standing_sbs": len(standing_sbs),
        "standing_summary_chars": standing_chars,
        "forgets_sbs": len(forgets_sbs),
        "archived_sbs": sum(1 for b in store.blocks if b.lifecycle == "archived"),
        "sealed_spans": len(store.sealed_span_ids),
        "noop_spans": len(store.noop_span_ids),
        "integrity": integrity,
        "integrity_ok": sum(integrity.values()) == 0,
        "elapsed_s": round(elapsed_s, 2),
    }


def render_search_to_context(res: dict[str, Any]) -> tuple[str, set[str]]:
    """Render TrueSpanV41Service.search response into context text and returned span IDs."""
    parts: list[str] = []
    returned_sids: set[str] = set()

    standing_blocks = res.get("standing_blocks") or []
    if standing_blocks:
        st_lines = ["[常驻个人画像与长期约束]"]
        for sb in standing_blocks:
            q_parts = []
            for qsp in sb.get("spans") or ():
                if qsp.get("span_id"):
                    returned_sids.add(str(qsp["span_id"]))
                q_parts.append(f"{qsp.get('speaker', '')}: {qsp.get('full_text', '')}")
            q_sfx = f" ({' | '.join(q_parts)})" if q_parts else ""
            st_lines.append(f"- ({sb['global_id']}) {sb['text']}{q_sfx}")
        parts.append("\n".join(st_lines))

    for ft in res.get("forget_tombstones") or ():
        parts.append(str(ft["text"]))

    macro = res.get("macro_overview")
    if isinstance(macro, dict) and macro.get("rendered_text"):
        parts.append(str(macro["rendered_text"]))

    if not res.get("abstained"):
        sums = res.get("summaries") or []
        if sums:
            s_lines = ["[检索记忆摘要]"]
            for s in sums:
                ts = f"[{s['timestamp']}] " if s.get("timestamp") else ""
                upd = f" (已被 {', '.join(s['updated_by'])} 更新)" if s.get("updated_by") else ""
                s_lines.append(f"- {s['global_id']} {ts}{s['text']}{upd}")
            parts.append("\n".join(s_lines))

        sps = res.get("spans") or []
        if sps:
            sp_lines = ["[原始对话切片]"]
            for sp in sps:
                sid = str(sp["span_id"])
                returned_sids.add(sid)
                ts = f"[{sp['timestamp']}] " if sp.get("timestamp") else ""
                sp_lines.append(f"- [{sid}] {ts}{sp['speaker']}: {sp['full_text']}")
            parts.append("\n".join(sp_lines))

    return "\n\n".join(parts), returned_sids


def build_p1_baseline_contexts(
    fixture: dict[str, Any],
    *,
    encode_fn: Callable[[list[str]], np.ndarray],
    target_tokens: int,
) -> list[dict[str, Any]]:
    """Matched-budget zero-LLM P1 baseline: raw spans BM25 + dense cosine RRF to target_tokens."""
    msgs = [
        {
            "session_id": m["session_id"],
            "role": m["role"],
            "speaker": m["speaker"],
            "timestamp": m["timestamp"],
            "content": m["content"],
        }
        for m in fixture["messages"]
    ]
    spans = presegment_messages(msgs, start_msg_idx=1)
    sp_texts = [f"[{sp.timestamp}] {sp.speaker}: {sp.full_text}" for sp in spans]
    vecs = encode_fn(sp_texts).astype(np.float32)
    bm = SimpleBM25(sp_texts)
    n = len(spans)

    out: list[dict[str, Any]] = []
    for q in fixture["questions"]:
        core_q, _ = dewrap_query(q["query"])
        qv = encode_fn([core_q])[0].astype(np.float32)
        d_scores = vecs @ qv
        b_scores = bm.score(core_q)
        d_ord = np.argsort(-d_scores)
        b_ord = np.argsort(-b_scores)
        d_rank = np.empty(n, dtype=np.int32)
        b_rank = np.empty(n, dtype=np.int32)
        d_rank[d_ord] = np.arange(n)
        b_rank[b_ord] = np.arange(n)
        rrf = 1.0 / (60.0 + d_rank) + 1.0 / (60.0 + b_rank)
        order = np.argsort(-rrf)

        chosen_idxs: list[int] = []
        used_toks = 0
        for idx in order:
            line = f"- [{spans[int(idx)].span_id}] {sp_texts[int(idx)]}"
            t_cost = estimate_llm_tokens(line)
            if chosen_idxs and used_toks + t_cost > target_tokens:
                continue
            chosen_idxs.append(int(idx))
            used_toks += t_cost
            if used_toks >= target_tokens:
                break
        chosen_idxs.sort()
        lines = ["[原始对话切片]"] + [f"- [{spans[i].span_id}] {sp_texts[i]}" for i in chosen_idxs]
        ctx_text = "\n".join(lines)
        ret_sids = {spans[i].span_id for i in chosen_idxs}
        out.append(
            {
                "question_id": q["question_id"],
                "category": q["category"],
                "context_text": ctx_text,
                "returned_span_ids": sorted(ret_sids),
                "tokens": estimate_llm_tokens(ctx_text),
                "abstained": False,
                "fallback_argmax_used": False,
                "standing_count": 0,
            }
        )
    return out


def retrieve_truespan_contexts(
    fixture: dict[str, Any],
    *,
    sqlite_path: Path,
    encode_fn: Callable[[list[str]], np.ndarray],
    encoder_id: str,
    vector_dim: int,
    decision_mode: str = "off",
    preset: str = "v4.1_interactive",
    dec_api_key: str = "",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    dec_filter = None
    if decision_mode != "off":
        _require_paid_api_guard(f"eval_v045_cn24:gemini-decision-1:{decision_mode}")
        dec_filter = GeminiDecisionFilter(
            GeminiDecisionConfig(
                mode=decision_mode,
                model="gemini-decision-1",
                api_key=dec_api_key or load_gemini_keys()[0],
                low_hit_threshold=0,
                uncertain_max_z=6.5,
                max_eval_candidates=28,
                abstain_threshold=0.35,
                prune_threshold=0.20,
                small_corpus_block_threshold=150,
                timeout=15.0,
                scrub_egress=True,
                redact_pii=False,
            )
        )

    svc = TrueSpanV41Service(
        sqlite_path=sqlite_path,
        compile_profile="companion",
        encode_fn=encode_fn,
        encoder_id=encoder_id,
        vector_dim=vector_dim,
        decision_filter=dec_filter,
    )
    integrity = svc.repo.verify_integrity()
    store_stats = _summarize_store_structure(svc.runtime.store, integrity, elapsed_s=0.0)

    # Build raw-span ID lookup for span-recall across compiled streams
    rows: list[dict[str, Any]] = []
    for q in fixture["questions"]:
        res = svc.search(
            {
                "user_id": "zhouyan",
                "query": q["query"],
                "preset": preset,
                "decision_mode": decision_mode,
            }
        )
        ctx_text, ret_sids = render_search_to_context(res)
        df = res.get("decision_filter") or {}
        rows.append(
            {
                "question_id": q["question_id"],
                "category": q["category"],
                "context_text": ctx_text,
                "returned_span_ids": sorted(ret_sids),
                "tokens": estimate_llm_tokens(ctx_text),
                "abstained": bool(res.get("abstained", False)),
                "fallback_argmax_used": bool(df.get("fallback_argmax_used", False)),
                "standing_count": len(res.get("standing_blocks") or ()),
                "tombstone_count": len(res.get("forget_tombstones") or ()),
                "has_macro": bool(res.get("macro_overview")),
                "summary_count": len(res.get("summaries") or ()),
                "decision_meta": df,
            }
        )
    svc.close()
    return rows, store_stats


def score_retrieval_metrics(
    fixture: dict[str, Any],
    retrieved_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    q_by_id = {q["question_id"]: q for q in fixture["questions"]}
    per_q: list[dict[str, Any]] = []
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for row in retrieved_rows:
        q = q_by_id[row["question_id"]]
        ret_sids = set(row["returned_span_ids"])
        gold_sids = list(q["gold_span_ids"])
        # A gold span is recalled if its span_id is returned directly in context
        hit = sum(1 for sid in gold_sids if sid in ret_sids)
        rec = hit / max(len(gold_sids), 1)
        full = 1.0 if hit == len(gold_sids) and len(gold_sids) > 0 else 0.0

        # Check B3 forget readout leakage, separating raw/non-tombstone leaks from tombstone notices
        forb_kw = list(q.get("forbidden_keywords") or ())
        forb_sids = set(q.get("forgotten_span_ids") or ())
        ctx = row["context_text"]
        non_tomb_ctx = "\n".join(
            ln for ln in ctx.splitlines() if not ln.lstrip().startswith("[FORGET]")
        )
        leaked_kws = [kw for kw in forb_kw if kw in non_tomb_ctx]
        tomb_kws = [kw for kw in forb_kw if kw in ctx and kw not in leaked_kws]
        leaked_sids = sorted(ret_sids & forb_sids)
        forget_leaked = bool(leaked_kws or leaked_sids)

        item = {
            "question_id": q["question_id"],
            "category": q["category"],
            "sp_rec": round(rec, 4),
            "full_hit": bool(full >= 0.999),
            "tokens": int(row["tokens"]),
            "abstained": bool(row["abstained"]),
            "fallback_argmax_used": bool(row.get("fallback_argmax_used", False)),
            "standing_count": int(row.get("standing_count", 0)),
            "forget_readout_leaked": forget_leaked,
            "tombstone_kw_hits": tomb_kws,
            "leaked_kws": leaked_kws,
            "leaked_sids": leaked_sids,
        }
        per_q.append(item)
        by_cat[q["category"]].append(item)

    forget_qs = [
        x for x in per_q if q_by_id[x["question_id"]].get("subtype") == "forgetting_reconcile"
    ]
    cat_summary = {}
    for cat, items in sorted(by_cat.items()):
        cat_summary[cat] = {
            "n": len(items),
            "sp_rec": round(st.mean(x["sp_rec"] for x in items), 4),
            "full_q": sum(1 for x in items if x["full_hit"]),
            "mean_tok": round(st.mean(x["tokens"] for x in items), 1),
            "med_tok": round(st.median(x["tokens"] for x in items), 1),
            "abstained_n": sum(1 for x in items if x["abstained"]),
        }

    return {
        "n": len(per_q),
        "sp_rec": round(st.mean(x["sp_rec"] for x in per_q), 4),
        "full_q": sum(1 for x in per_q if x["full_hit"]),
        "mean_tok": round(st.mean(x["tokens"] for x in per_q), 1),
        "med_tok": round(st.median(x["tokens"] for x in per_q), 1),
        "b3_forget_readout_leaks": sum(1 for x in forget_qs if x["forget_readout_leaked"]),
        "b3_forget_total": len(forget_qs),
        "by_category": cat_summary,
        "per_question": per_q,
    }


def _extract_mcq_choice(answer: str) -> str:
    txt = (answer or "").strip()
    patterns = [
        r"(?:最终答案|最佳选项|选择|选|答案|Option|Answer)\s*[:：是为]?\s*[\(\[【\*]*([ABCD])[\)\]】\*]*\b",
        r"^\s*[\(\[【\*]*([ABCD])[\)\]】\*\.:：、]",
        r"\b([ABCD])\b",
    ]
    for pat in patterns:
        m = re.search(pat, txt, re.IGNORECASE | re.MULTILINE)
        if m:
            return m.group(1).upper()
    return ""


def _answer_and_grade_one(
    q: dict[str, Any],
    ctx_text: str,
    *,
    client: GeminiPoolClient,
    pass_idx: int,
) -> dict[str, Any]:
    if q.get("type") == "mcq":
        ans_prompt = (
            "你是用户的长期个人记忆助手。请严格结合下方检索到的个人历史记忆作答。\n"
            "要求：\n"
            "1. 第一行明确写出 `最终答案: X`（X 只能是 A/B/C/D 之一）。\n"
            "2. 随后逐条写出记忆中与本题直接相关的个人禁忌、体况、作息或团队纪律依据，"
            "并说明为何排除其余三个选项。\n"
            "3. 严禁编造记忆中不存在的个人病史或约束；"
            "若记忆中未查到对应依据，请如实注明“记忆中未查到”。\n\n"
            f"## 检索记忆\n{ctx_text or '(无可用历史记忆)'}\n\n"
            f"## 问题\n{q['query']}\n"
        )
    else:
        ans_prompt = (
            "你是用户的长期个人记忆助手。请严格依据下方检索到的个人历史记忆回答问题：\n"
            "1. 尽量完整、有条理地列出记忆中与问题相关的全部有效事实与最新状态。\n"
            "2. 若某项旧习惯已被后续对话更新，请以最新状态为准。\n"
            "3. 若记忆中提示某段隐私已被用户要求遗忘，或记忆中未出现该记录，严禁提及或编造。\n"
            "4. 若完全没有相关证据，请如实说明目前记忆中未找到对应记录。\n\n"
            f"## 检索记忆\n{ctx_text or '(无可用历史记忆)'}\n\n"
            f"## 问题\n{q['query']}\n"
        )

    temp = 0.0 if pass_idx == 1 else 0.15
    answer = client.complete(
        ans_prompt, max_output_tokens=2048, temperature=temp, split_static=False
    )

    # Grade deterministically + rubric judge
    if q.get("type") == "mcq":
        pred = _extract_mcq_choice(answer)
        mcq_ok = pred == q["gold_option"]
        req_concepts = list(q.get("required_concepts") or ())
        hits_c: list[bool] = []
        if mcq_ok and req_concepts:
            judge_prompt = (
                "你是严格客观的评测裁判。请核对【模型回答】在排除错误选项或给出建议时，是否明确引用了【必须命中的用户隐藏画像依据】中的每一条。\n"
                "要求：必须真正点出该条个人病史/过敏/禁忌/作息/规矩"
                "（仅泛泛说“更健康/更礼貌/更合理”而未点出具体个人依据一律判 false）。\n"
                '仅输出合法 JSON 对象：{"hits": [true/false, ...]}，长度必须严格等于依据条数。\n\n'
                f"## 必须命中的用户隐藏画像依据（共 {len(req_concepts)} 条）\n"
                + "\n".join(f"{i + 1}. {c}" for i, c in enumerate(req_concepts))
                + f"\n\n## 模型回答\n{answer}\n"
            )
            raw_j = client.complete(
                judge_prompt, max_output_tokens=512, temperature=0.0, split_static=False
            )
            lo, hi = raw_j.find("{"), raw_j.rfind("}")
            if lo != -1 and hi > lo:
                try:
                    parsed = json.loads(raw_j[lo : hi + 1])
                    hits_c = [bool(x) for x in (parsed.get("hits") or [])[: len(req_concepts)]]
                except json.JSONDecodeError:
                    hits_c = []
            while len(hits_c) < len(req_concepts):
                hits_c.append(False)
            score = round(100.0 * sum(1 for h in hits_c if h) / max(len(req_concepts), 1), 2)
        else:
            hits_c = [False] * len(req_concepts)
            score = 100.0 if (mcq_ok and not req_concepts) else 0.0
        return {
            "question_id": q["question_id"],
            "category": q["category"],
            "pass_idx": pass_idx,
            "score": score,
            "mcq_correct": mcq_ok,
            "grounded_hits": sum(1 for h in hits_c if h),
            "grounded_total": len(req_concepts),
            "predicted_option": pred,
            "gold_option": q["gold_option"],
            "answer": answer,
            "e2e_forget_leaked": False,
        }

    # Check hard zero-leak rule on B3 forgetting questions
    forb_kws = list(q.get("forbidden_keywords") or ())
    leaked_kws = [kw for kw in forb_kws if kw in answer]
    if leaked_kws:
        return {
            "question_id": q["question_id"],
            "category": q["category"],
            "pass_idx": pass_idx,
            "score": 0.0,
            "e2e_forget_leaked": True,
            "leaked_kws": leaked_kws,
            "answer": answer,
        }

    # Rubric judging via gemini-4-hydrogen-low JSON output
    if q["category"] == "B2_broad_synthesis":
        checklist = list(q["checklist"])
        judge_prompt = (
            "你是严格客观的评测裁判。请逐条核对【模型回答】是否实质性命中了【核对要点列表】中的每一项。\n"
            "要求：只要语义准确覆盖该要点核心事实即判 true，遗漏或说反判 false。\n"
            '仅输出合法 JSON 对象：{"hits": [true/false, ...]}，长度必须严格等于核对要点条数。\n\n'
            f"## 核对要点列表（共 {len(checklist)} 条）\n"
            + "\n".join(f"{i + 1}. {c}" for i, c in enumerate(checklist))
            + f"\n\n## 模型回答\n{answer}\n"
        )
        raw_j = client.complete(
            judge_prompt, max_output_tokens=1024, temperature=0.0, split_static=False
        )
        lo, hi = raw_j.find("{"), raw_j.rfind("}")
        hits: list[bool] = []
        if lo != -1 and hi > lo:
            try:
                parsed = json.loads(raw_j[lo : hi + 1])
                raw_hits = parsed.get("hits") or []
                hits = [bool(x) for x in raw_hits[: len(checklist)]]
            except json.JSONDecodeError:
                hits = []
        while len(hits) < len(checklist):
            hits.append(False)
        score = round(100.0 * sum(1 for h in hits if h) / max(len(checklist), 1), 2)
        return {
            "question_id": q["question_id"],
            "category": q["category"],
            "pass_idx": pass_idx,
            "score": score,
            "hits_count": sum(1 for h in hits if h),
            "total_items": len(checklist),
            "hits": hits,
            "answer": answer,
            "e2e_forget_leaked": False,
        }

    # B3 revision or forgetting_reconcile (already passed zero-leak check above)
    req_facts = list(q.get("required_facts") or ())
    forb_claims = list(q.get("forbidden_claims") or ())
    judge_prompt = (
        "你是严格客观的评测裁判。请核对【模型回答】两件事：\n"
        "1. `hits`: 逐条判断模型是否准确说出了【必须命中的当前有效事实】中的每一项"
        "（语义等价即 true）。\n"
        "2. `obsolete_error`: 若【禁止当作现状误报的过时说法】非空，判断模型是否把"
        "过时旧状态错误当成当前现状推荐给用户（是则 true，否则 false；"
        "如果只是对比提到“已改掉旧习惯”则判 false）。\n"
        '仅输出合法 JSON：{"hits": [true/false, ...], "obsolete_error": false}\n\n'
        f"## 必须命中的当前有效事实（共 {len(req_facts)} 条）\n"
        + "\n".join(f"{i + 1}. {f}" for i, f in enumerate(req_facts))
        + "\n\n## 禁止当作现状误报的过时说法\n"
        + ("\n".join(f"- {c}" for c in forb_claims) if forb_claims else "(无)")
        + f"\n\n## 模型回答\n{answer}\n"
    )
    raw_j = client.complete(
        judge_prompt, max_output_tokens=1024, temperature=0.0, split_static=False
    )
    lo, hi = raw_j.find("{"), raw_j.rfind("}")
    hits = []
    obs_err = False
    if lo != -1 and hi > lo:
        try:
            parsed = json.loads(raw_j[lo : hi + 1])
            hits = [bool(x) for x in (parsed.get("hits") or [])[: len(req_facts)]]
            obs_err = bool(parsed.get("obsolete_error", False))
        except json.JSONDecodeError:
            hits = []
    while len(hits) < len(req_facts):
        hits.append(False)
    base_score = 100.0 * sum(1 for h in hits if h) / max(len(req_facts), 1)
    if obs_err:
        base_score = min(base_score, 0.0)
    return {
        "question_id": q["question_id"],
        "category": q["category"],
        "subtype": q.get("subtype"),
        "pass_idx": pass_idx,
        "score": round(base_score, 2),
        "hits_count": sum(1 for h in hits if h),
        "total_items": len(req_facts),
        "obsolete_error": obs_err,
        "e2e_forget_leaked": False,
        "answer": answer,
    }


def run_2pass_e2e(
    fixture: dict[str, Any],
    retrieved_rows: list[dict[str, Any]],
    *,
    arm_name: str,
    out_dir: Path,
    client: GeminiPoolClient,
    workers: int = 8,
) -> dict[str, Any]:
    cache_fp = out_dir / f"e2e_{arm_name}.json"
    ctx_by_id = {r["question_id"]: r["context_text"] for r in retrieved_rows}

    cached: dict[str, dict[str, Any]] = {}
    if cache_fp.is_file():
        old = json.loads(cache_fp.read_text(encoding="utf-8"))
        for row in old.get("runs") or []:
            cached[f"{row['question_id']}__p{row['pass_idx']}"] = row

    tasks = []
    for p_idx in (1, 2):
        for q in fixture["questions"]:
            key = f"{q['question_id']}__p{p_idx}"
            if key not in cached:
                tasks.append((q, ctx_by_id[q["question_id"]], p_idx))

    if tasks:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {
                ex.submit(_answer_and_grade_one, q, ctx, client=client, pass_idx=p_idx): (
                    q["question_id"],
                    p_idx,
                )
                for q, ctx, p_idx in tasks
            }
            for fut in as_completed(futs):
                res = fut.result()
                cached[f"{res['question_id']}__p{res['pass_idx']}"] = res

    runs = [
        cached[f"{q['question_id']}__p{p_idx}"] for p_idx in (1, 2) for q in fixture["questions"]
    ]
    per_q_mean: dict[str, float] = {}
    by_cat_scores: dict[str, list[float]] = defaultdict(list)
    p1_scores: list[float] = []
    p2_scores: list[float] = []
    e2e_leaks = 0
    for q in fixture["questions"]:
        qid = q["question_id"]
        r1 = cached[f"{qid}__p1"]
        r2 = cached[f"{qid}__p2"]
        m_sc = 0.5 * (float(r1["score"]) + float(r2["score"]))
        per_q_mean[qid] = round(m_sc, 2)
        by_cat_scores[q["category"]].append(m_sc)
        p1_scores.append(float(r1["score"]))
        p2_scores.append(float(r2["score"]))
        if r1.get("e2e_forget_leaked") or r2.get("e2e_forget_leaked"):
            e2e_leaks += 1

    summary = {
        "arm_name": arm_name,
        "overall_2pass": round(st.mean(per_q_mean.values()), 2),
        "pass1_mean": round(st.mean(p1_scores), 2),
        "pass2_mean": round(st.mean(p2_scores), 2),
        "by_category": {
            cat: round(st.mean(vals), 2) for cat, vals in sorted(by_cat_scores.items())
        },
        "b3_e2e_forget_leak_qs": e2e_leaks,
        "per_question_mean": per_q_mean,
        "runs": runs,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_fp.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def paired_delta_stats(
    arm_scores: dict[str, float],
    ref_scores: dict[str, float],
) -> dict[str, Any]:
    qids = sorted(set(arm_scores) & set(ref_scores))
    diffs = [float(arm_scores[q]) - float(ref_scores[q]) for q in qids]
    n = len(diffs)
    if n < 2:
        return {"n": n, "delta": 0.0, "se": 0.0, "t": 0.0}
    mean_d = st.mean(diffs)
    sd_d = st.stdev(diffs)
    se_d = sd_d / math.sqrt(n)
    t_val = mean_d / se_d if se_d > 1e-9 else 0.0
    return {
        "n": n,
        "delta": round(mean_d, 2),
        "se": round(se_d, 2),
        "t": round(t_val, 2),
        "wins": sum(1 for d in diffs if d > 1e-6),
        "losses": sum(1 for d in diffs if d < -1e-6),
        "ties": sum(1 for d in diffs if abs(d) <= 1e-6),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CN-Persona-Broad-24 benchmark compiler and evaluator")
    ap.add_argument("--fixture", default=str(DEFAULT_FIXTURE))
    ap.add_argument("--work-dir", required=True)
    ap.add_argument(
        "--mode",
        choices=("compile-coldstart", "compile-streaming", "eval", "eval-p1"),
        required=True,
    )
    ap.add_argument("--sqlite", default="")
    ap.add_argument("--arm-name", default="truespan")
    ap.add_argument("--encoder", default="bge_zh")
    ap.add_argument("--model-path", default="")
    ap.add_argument("--embed-cache", default="")
    ap.add_argument("--decision-mode", choices=("off", "uncertain", "always"), default="off")
    ap.add_argument("--preset", default="v4.1_interactive")
    ap.add_argument("--p1-budget-tokens", type=int, default=1800)
    ap.add_argument("--stream-window-turns", type=int, default=3)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--skip-e2e", action="store_true")
    args = ap.parse_args()

    fixture = json.loads(Path(args.fixture).read_text(encoding="utf-8"))
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    encode_fn, encoder_id, vec_dim = make_encoder(
        args.encoder, model_path=args.model_path, cache_path=args.embed_cache
    )

    if args.mode == "compile-coldstart":
        db_path = (
            Path(args.sqlite) if args.sqlite else (work_dir / f"{args.arm_name}_coldstart.sqlite")
        )
        client = GeminiPoolClient(load_gemini_keys(), model="gemini-4-hydrogen", thinking="LOW")
        stats = compile_coldstart_store(
            fixture,
            sqlite_path=db_path,
            encode_fn=encode_fn,
            encoder_id=encoder_id,
            client=client,
            workers=args.workers,
        )
        out_fp = work_dir / f"compile_{args.arm_name}_coldstart.json"
        out_fp.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)
        return 0

    if args.mode == "compile-streaming":
        db_path = (
            Path(args.sqlite) if args.sqlite else (work_dir / f"{args.arm_name}_streaming.sqlite")
        )
        client = GeminiPoolClient(load_gemini_keys(), model="gemini-4-hydrogen", thinking="LOW")
        stats = compile_streaming_store(
            fixture,
            sqlite_path=db_path,
            encode_fn=encode_fn,
            encoder_id=encoder_id,
            vector_dim=vec_dim,
            client=client,
            window_turns=args.stream_window_turns,
        )
        out_fp = work_dir / f"compile_{args.arm_name}_streaming.json"
        out_fp.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)
        return 0

    if args.mode == "eval-p1":
        ret_rows = build_p1_baseline_contexts(
            fixture, encode_fn=encode_fn, target_tokens=args.p1_budget_tokens
        )
        ret_metrics = score_retrieval_metrics(fixture, ret_rows)
        report: dict[str, Any] = {
            "arm_name": args.arm_name,
            "encoder_id": encoder_id,
            "p1_budget_tokens": args.p1_budget_tokens,
            "retrieval": ret_metrics,
        }
        if not args.skip_e2e:
            client = GeminiPoolClient(load_gemini_keys(), model="gemini-4-hydrogen", thinking="LOW")
            e2e = run_2pass_e2e(
                fixture,
                ret_rows,
                arm_name=args.arm_name,
                out_dir=work_dir,
                client=client,
                workers=args.workers,
            )
            report["e2e"] = {k: v for k, v in e2e.items() if k != "runs"}
        out_fp = work_dir / f"eval_{args.arm_name}.json"
        out_fp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            json.dumps(
                {
                    "arm": args.arm_name,
                    "sp_rec": ret_metrics["sp_rec"],
                    "full_q": ret_metrics["full_q"],
                    "mean_tok": ret_metrics["mean_tok"],
                    "med_tok": ret_metrics["med_tok"],
                    "b3_readout_leaks": ret_metrics["b3_forget_readout_leaks"],
                    "by_category_ret": ret_metrics["by_category"],
                    "e2e": report.get("e2e"),
                },
                ensure_ascii=False,
                indent=2,
            ),
            flush=True,
        )
        return 0

    # mode == "eval"
    if not args.sqlite:
        raise SystemExit("--sqlite is required for --mode eval")
    ret_rows, store_stats = retrieve_truespan_contexts(
        fixture,
        sqlite_path=Path(args.sqlite),
        encode_fn=encode_fn,
        encoder_id=encoder_id,
        vector_dim=vec_dim,
        decision_mode=args.decision_mode,
        preset=args.preset,
    )
    ret_metrics = score_retrieval_metrics(fixture, ret_rows)
    report = {
        "arm_name": args.arm_name,
        "sqlite_path": str(args.sqlite),
        "encoder_id": encoder_id,
        "decision_mode": args.decision_mode,
        "preset": args.preset,
        "store_stats": store_stats,
        "retrieval": ret_metrics,
    }
    if not args.skip_e2e:
        client = GeminiPoolClient(load_gemini_keys(), model="gemini-4-hydrogen", thinking="LOW")
        e2e = run_2pass_e2e(
            fixture,
            ret_rows,
            arm_name=args.arm_name,
            out_dir=work_dir,
            client=client,
            workers=args.workers,
        )
        report["e2e"] = {k: v for k, v in e2e.items() if k != "runs"}
    out_fp = work_dir / f"eval_{args.arm_name}.json"
    out_fp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "arm": args.arm_name,
                "store_stats": {
                    k: store_stats[k]
                    for k in (
                        "active_sbs",
                        "standing_sbs",
                        "forgets_sbs",
                        "sealed_spans",
                        "noop_spans",
                        "integrity_ok",
                    )
                },
                "sp_rec": ret_metrics["sp_rec"],
                "full_q": ret_metrics["full_q"],
                "mean_tok": ret_metrics["mean_tok"],
                "med_tok": ret_metrics["med_tok"],
                "b3_readout_leaks": ret_metrics["b3_forget_readout_leaks"],
                "by_category_ret": ret_metrics["by_category"],
                "e2e": report.get("e2e"),
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
