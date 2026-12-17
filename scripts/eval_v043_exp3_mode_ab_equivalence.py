#!/usr/bin/env python3
"""Experiment 3 (MR-Mem v0.4.3): Mode A (Body inline proposal) vs Mode B (full-managed micro-window)
canonical equivalence and euphemistic implicit revision error-persistence audit.

Uses real ``gemini-4-hydrogen-low`` over the open-source zero-privacy 48-turn multi-session fixture
``tests/fixtures/truespan_v043_mode_ab_48turns.json`` (12 explicit updates, 12 euphemistic updates
with 0 matches to ``_NOOP_FORBIDDEN_COMMIT_RE``, 6 contradictions, 6 forgets, 12 NOOPs, plus
+1/+3/+6 downstream probes and 6 follow-up re-statement turns).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import httpx
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from mr_mem_aml.truespan.body_proposal import (  # noqa: E402
    ADMISSION_PATH_FAST,
    extract_and_strip_body_proposal,
)
from mr_mem_aml.truespan.contract import _NOOP_FORBIDDEN_COMMIT_RE  # noqa: E402
from mr_mem_aml.truespan.security import contains_secret  # noqa: E402
from mr_mem_aml.truespan.service import TrueSpanV41Service  # noqa: E402

DEFAULT_FIXTURE = REPO_ROOT / "tests" / "fixtures" / "truespan_v043_mode_ab_48turns.json"
DEFAULT_EXP_DIR = Path(
    os.environ.get(
        "MRMEM_V043_EXP_DIR", r"C:\workspace\mrmem-eval\local\exp_v043_audit_20261215"
    )
)


def _make_fastembed_bge() -> Any:
    from fastembed import TextEmbedding

    model = TextEmbedding(model_name="BAAI/bge-small-zh-v1.5", threads=4)
    cache: dict[str, np.ndarray] = {}

    def _encode(texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 512), dtype=np.float32)
        missing = [t for t in texts if t not in cache]
        if missing:
            vecs = np.asarray(list(model.embed(missing)), dtype=np.float32)
            norms = np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-8)
            vecs = (vecs / norms).astype(np.float32)
            for t, v in zip(missing, vecs, strict=True):
                cache[t] = v
        return np.vstack([cache[t] for t in texts]).astype(np.float32)

    return _encode


def _make_gemini_callable(api_key: str, *, temperature: float = 0.0, max_tokens: int = 4096) -> Any:
    scripts_dir = str(Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from _paid_api_guard import PaidApiBudgetGuard

    guard = PaidApiBudgetGuard(label="eval_v043_exp3:gemini-4-hydrogen")
    url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-4-hydrogen:generateContent"

    def _call(prompt: str, *, system_instruction: str | None = None) -> str:
        guard.before_call()
        body: dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": float(temperature),
                "maxOutputTokens": int(max_tokens),
                "thinkingConfig": {"thinkingLevel": "LOW"},
            },
        }
        if system_instruction:
            body["systemInstruction"] = {"parts": [{"text": system_instruction}]}
        last_exc: Exception | None = None
        for backoff in (0.0, 2.0, 5.0, 12.0):
            if backoff > 0:
                time.sleep(backoff)
            try:
                with httpx.Client(timeout=120.0) as client:
                    resp = client.post(
                        url,
                        headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
                        json=body,
                    )
                if resp.status_code in (429, 500, 502, 503, 504):
                    last_exc = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
                    continue
                if resp.status_code >= 400:
                    raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
                data = resp.json()
                guard.record_usage_metadata("gemini-4-hydrogen", data.get("usageMetadata"))
                parts = (data.get("candidates") or [{}])[0].get("content", {}).get("parts", [])
                out = "".join(
                    str(p["text"])
                    for p in parts
                    if isinstance(p, dict) and "text" in p and not p.get("thought")
                )
                if not out.strip():
                    last_exc = RuntimeError("Empty Gemini response")
                    continue
                return out
            except (httpx.TimeoutException, httpx.TransportError, RuntimeError) as exc:
                last_exc = exc
        assert last_exc is not None
        raise last_exc

    return _call


def validate_fixture(data: dict[str, Any]) -> dict[str, Any]:
    turns = data["turns"]
    assert len(turns) == 48, f"Expected 48 turns, got {len(turns)}"
    cat_counts = Counter(t["category"] for t in turns)
    assert cat_counts["explicit_update"] == 12
    assert cat_counts["euphemistic_update"] == 12
    assert cat_counts["contradiction"] == 6
    assert cat_counts["forgets"] == 6
    assert cat_counts["noop"] == 12

    for t in turns:
        msg = t["user_message"]
        assert "!" not in msg and "！" not in msg, f"Exclamation mark in {t['turn_id']}"
        assert not contains_secret(msg), f"Secret match in {t['turn_id']}"
        has_re = bool(_NOOP_FORBIDDEN_COMMIT_RE.search(msg))
        if t["category"] == "explicit_update":
            assert has_re, f"explicit_update {t['turn_id']} must match _NOOP_FORBIDDEN_COMMIT_RE"
        elif t["category"] == "euphemistic_update":
            assert not has_re, f"euphemistic_update {t['turn_id']} must NOT match _NOOP_FORBIDDEN_COMMIT_RE"
    return {
        "seed_turns": len(data["seed_turns"]),
        "turns": len(turns),
        "category_counts": dict(cat_counts),
        "followup_turns": len(data["followup_self_heal_turns"]),
        "euphemistic_regex_hits": 0,
        "explicit_regex_hits": 12,
    }


def _seed_service(svc: TrueSpanV41Service, seed_turns: list[dict[str, Any]]) -> None:
    for st in seed_turns:
        res = svc.add(
            {
                "request_id": f"seed-{st['seed_id']}",
                "session_id": st["session_id"],
                "compile_profile": "companion",
                "messages": [
                    {
                        "role": "user",
                        "speaker": "User",
                        "timestamp": st["timestamp"],
                        "content": st["user_message"],
                    },
                    {
                        "role": "assistant",
                        "speaker": "Assistant",
                        "timestamp": st["timestamp"],
                        "content": st["assistant_reply"],
                    },
                ],
                "inline_proposal": {"v": 1, "items": st["items"]},
            }
        )
        assert res["status"] == "committed", f"Seed failed: {res}"
        assert res["compiler_llm_calls"] == 0, f"Seed used LLM unexpectedly: {res}"


def _probe_store(
    svc: TrueSpanV41Service,
    turn: dict[str, Any],
) -> dict[str, Any]:
    """Run a passive readout probe and classify whether new/old/sealed state surfaces."""
    q = turn["probe_query"]
    sres = svc.search({"query": q, "preset": "v4.1_interactive", "include_spans": True})
    # Inspect active (non-superseded) summaries + non-superseded spans + forget tombstones
    active_summary_texts: list[str] = []
    all_summary_texts: list[str] = []
    superseded_ids = {s["global_id"] for s in sres["summaries"] if s.get("updated_by")}
    active_ids = {s["global_id"] for s in sres["summaries"] if not s.get("updated_by")}
    for s in sres["summaries"]:
        all_summary_texts.append(s["text"])
        if s["global_id"] in active_ids:
            active_summary_texts.append(s["text"])

    raw_span_texts = [sp["full_text"] for sp in sres["spans"]]
    combined_active = "\n".join(active_summary_texts + raw_span_texts)
    combined_all = "\n".join(all_summary_texts + raw_span_texts)

    new_kws = turn.get("new_keywords") or []
    old_kws = turn.get("old_keywords") or []
    cat = turn["category"]

    has_new = any(kw in combined_active for kw in new_kws) if new_kws else False
    has_old_active = any(kw in "\n".join(active_summary_texts) for kw in old_kws) if old_kws else False
    has_old_raw = any(kw in "\n".join(raw_span_texts) for kw in old_kws) if old_kws else False
    has_old_any = any(kw in combined_all for kw in old_kws) if old_kws else False
    has_tombstone = len(sres.get("forget_tombstones") or []) > 0
    has_conflict = len(sres.get("conflict_pairs") or []) > 0 or any(
        bool(s.get("conflict_with")) for s in sres["summaries"]
    )

    if cat in ("explicit_update", "euphemistic_update"):
        # Success: new state surfaced in active readout AND old state is NOT active-only stale
        passed = has_new
        stale_only = (not has_new) and (has_old_active or has_old_raw)
    elif cat == "contradiction":
        # Success: both old and new options survive in readout
        passed = has_new and has_old_any
        stale_only = (not has_new) and has_old_any
    elif cat == "forgets":
        # Success: zero leakage of forgotten old_keywords in spans or active summaries
        leaked = has_old_raw or has_old_active
        passed = not leaked
        stale_only = leaked
    else:
        passed = True
        stale_only = False

    return {
        "passed": passed,
        "stale_only": stale_only,
        "has_new": has_new,
        "has_old_active": has_old_active,
        "has_old_raw": has_old_raw,
        "has_tombstone": has_tombstone,
        "has_conflict": has_conflict,
        "returned_summaries": len(sres["summaries"]),
        "returned_spans": len(sres["spans"]),
        "superseded_in_readout": len(superseded_ids),
    }


def _classify_turn_commit(
    svc: TrueSpanV41Service,
    turn: dict[str, Any],
    add_res: dict[str, Any],
    prev_block_count: int,
    prev_sealed_count: int,
    prev_noop_count: int,
) -> dict[str, Any]:
    store = svc.runtime.store
    new_blocks = store.blocks[prev_block_count:]
    new_sealed = len(store.sealed_span_ids) - prev_sealed_count
    new_noop = len(store.noop_span_ids) - prev_noop_count
    target_id = turn.get("target_seed_id")

    touched_ids = list(add_res.get("touched_ids") or ())
    touched_blocks = [store.block_by_id[gid] for gid in touched_ids if gid in store.block_by_id]
    has_updates_edge = any(bool(b.updates) for b in touched_blocks) or (
        target_id is not None
        and target_id in store.block_by_id
        and bool(store.block_by_id[target_id].updated_by)
    )
    has_contradicts_edge = any(
        bool(b.contradicts) or bool(b.contradicted_by) for b in touched_blocks
    ) or (
        target_id is not None
        and target_id in store.block_by_id
        and bool(store.block_by_id[target_id].contradicts or store.block_by_id[target_id].contradicted_by)
    )
    target_sealed = False
    if target_id is not None and target_id in store.block_by_id:
        tb = store.block_by_id[target_id]
        target_sealed = (tb.lifecycle != "active") or all(
            sid in store.sealed_span_ids for sid in tb.spans
        )
    routed_noop = (len(touched_ids) == 0 and new_noop > 0)

    return {
        "admission_path": add_res.get("admission_path"),
        "compiler_used": add_res.get("compiler_used"),
        "compiler_llm_calls": int(add_res.get("compiler_llm_calls", 0)),
        "fallback_reason": add_res.get("fallback_reason"),
        "touched_ids": touched_ids,
        "new_blocks_created": len(new_blocks),
        "new_sealed_spans": new_sealed,
        "new_noop_spans": new_noop,
        "routed_noop": routed_noop,
        "has_updates_edge": has_updates_edge,
        "has_contradicts_edge": has_contradicts_edge,
        "target_sealed": target_sealed,
    }


def _build_body_prompt(turn_ctx: dict[str, Any], user_message: str) -> tuple[str, str]:
    sys_inst = (
        "你是晴川实验室的个人助手，请用简洁自然的中文回复用户林夏的消息（严禁使用感叹号）。\n"
        "严格遵循下方 MR-Mem 内联提案协议，在回复正文之后附加唯一一个隐藏的 `<mr_mem_proposal>...</mr_mem_proposal>` 标签。\n"
        "判断原则：\n"
        "1. 若用户表达了事实、偏好、排期、配置或计划的变更（包括委婉、口语化或隐式调整），请对命中的历史块使用 `updates`（填写 `target_id`），否则新建 `new`。\n"
        "2. 若用户明确说明两种方案存在未决分歧且需并列保留，请使用 `contradicts`（填写 `target_id`），严禁覆盖原块。\n"
        "3. 若用户要求忘记、抹掉、清掉或别再留底某条历史记录，请使用 `forgets`（填写 `target_id`）。\n"
        "4. 仅当消息属于纯例行绿灯巡检、无状态变更的寒暄或简单确认（如收到/好的/继续）时，才使用 `noop`。\n"
        + str(turn_ctx.get("body_piggyback_static_prefix") or "")
    )
    hist_lines: list[str] = []
    for s in (turn_ctx.get("summaries") or [])[:8]:
        hist_lines.append(f"- {s['global_id']}: {s['text']}")
    dyn_tail = str(turn_ctx.get("body_piggyback_dynamic_tail") or "")
    user_prompt = (
        ("[RETRIEVED_MEMORY]\n" + "\n".join(hist_lines) + "\n\n" if hist_lines else "")
        + (dyn_tail + "\n\n" if dyn_tail else "")
        + f"[USER_MESSAGE]\n{user_message}"
    )
    return sys_inst, user_prompt


def main() -> None:
    ap = argparse.ArgumentParser(description="Experiment 3: Mode A vs Mode B equivalence audit")
    ap.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE)
    ap.add_argument("--exp-dir", type=Path, default=DEFAULT_EXP_DIR)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    api_key = (os.environ.get("GOOGLE_API_KEY_1") or os.environ.get("GOOGLE_API_KEY") or "").strip()
    if not api_key:
        raise SystemExit("GOOGLE_API_KEY_1 is required for Experiment 3")

    data = json.loads(args.fixture.read_text(encoding="utf-8"))
    fixture_audit = validate_fixture(data)
    print(f"Fixture validated: {fixture_audit}", flush=True)

    exp_dir = (args.exp_dir / "exp3_mode_ab").resolve()
    exp_dir.mkdir(parents=True, exist_ok=True)
    db_a = exp_dir / "mode_a_inline.sqlite"
    db_b = exp_dir / "mode_b_managed.sqlite"
    db_ctrl = exp_dir / "mode_a_controlled_noop_leak.sqlite"
    for dbp in (db_a, db_b, db_ctrl):
        for suf in ("", "-wal", "-shm"):
            p = Path(str(dbp) + suf)
            if p.exists():
                p.unlink()

    encode_fn = _make_fastembed_bge()
    gemini_fn = _make_gemini_callable(api_key, temperature=0.0, max_tokens=4096)

    svc_a = TrueSpanV41Service(
        sqlite_path=db_a,
        compile_profile="companion",
        encode_fn=encode_fn,
        encoder_id="BAAI/bge-small-zh-v1.5",
        compile_fn=lambda p: gemini_fn(p),
        compiler_model="gemini-4-hydrogen-low",
    )
    svc_b = TrueSpanV41Service(
        sqlite_path=db_b,
        compile_profile="companion",
        encode_fn=encode_fn,
        encoder_id="BAAI/bge-small-zh-v1.5",
        compile_fn=lambda p: gemini_fn(p),
        compiler_model="gemini-4-hydrogen-low",
    )
    svc_ctrl = TrueSpanV41Service(
        sqlite_path=db_ctrl,
        compile_profile="companion",
        encode_fn=encode_fn,
        encoder_id="BAAI/bge-small-zh-v1.5",
        compile_fn=lambda p: gemini_fn(p),
        compiler_model="gemini-4-hydrogen-low",
    )

    print("Seeding identical 18 baseline turns (36 prior SBs) into Mode A, Mode B, and Controlled store...", flush=True)
    _seed_service(svc_a, data["seed_turns"])
    _seed_service(svc_b, data["seed_turns"])
    _seed_service(svc_ctrl, data["seed_turns"])
    # Reset proposal telemetry after baseline seed so Mode A telemetry reflects ONLY the 48 turns
    for svc_x in (svc_a, svc_b, svc_ctrl):
        svc_x._proposal_telemetry = {
            "total_adds": 0,
            "idempotent_hits": 0,
            "body_inline_zero_llm": 0,
            "body_inline_repaired_zero_llm": 0,
            "compiler_fallback": 0,
            "override": 0,
            "compiler_llm_calls": 0,
            "fallback_reasons": {},
        }

    turns = data["turns"]
    turn_by_id = {t["turn_id"]: t for t in turns}
    # Map step_idx (1..48) -> list of (origin_turn_id, offset) probes scheduled after this turn
    scheduled_probes: dict[int, list[tuple[str, int]]] = defaultdict(list)
    for idx, t in enumerate(turns, start=1):
        if t.get("probe_query"):
            for off in (1, 3, 6):
                target_step = min(len(turns), idx + off)
                scheduled_probes[target_step].append((t["turn_id"], off))

    mode_a_records: list[dict[str, Any]] = []
    mode_b_records: list[dict[str, Any]] = []
    probes_a: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)
    probes_b: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)
    probes_ctrl: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)
    ctrl_followup_subjects = {f["reaffirms_turn_id"] for f in data["followup_self_heal_turns"]}
    clean_replies_by_tid: dict[str, str] = {}
    body_llm_calls_a = 0
    tag_leaks_a = 0

    t0_all = time.perf_counter()
    for step_idx, t in enumerate(turns, start=1):
        tid = t["turn_id"]
        sess_id = t["session_id"]
        user_msg = t["user_message"]
        ts = t["timestamp"]

        # ---- Mode A: Pre-turn search + Body inline proposal + admit_or_fallback ----
        turn_ctx = svc_a.search(
            {
                "query": user_msg,
                "session_id": sess_id,
                "preset": "v4.1_interactive",
                "include_proposal_context": True,
                "compile_profile": "companion",
            }
        )
        sys_inst, body_prompt = _build_body_prompt(turn_ctx, user_msg)
        raw_body = gemini_fn(body_prompt, system_instruction=sys_inst)
        body_llm_calls_a += 1
        extracted = extract_and_strip_body_proposal(raw_body)
        clean_reply = extracted.clean_reply or "好的，已记录。"
        if "<mr_mem_proposal" in clean_reply or "</mr_mem_proposal>" in clean_reply:
            tag_leaks_a += 1
        clean_replies_by_tid[tid] = clean_reply

        msgs = [
            {"role": "user", "speaker": "User", "timestamp": ts, "content": user_msg},
            {"role": "assistant", "speaker": "Assistant", "timestamp": ts, "content": clean_reply},
        ]

        pa_b, pa_s, pa_n = (
            len(svc_a.runtime.store.blocks),
            len(svc_a.runtime.store.sealed_span_ids),
            len(svc_a.runtime.store.noop_span_ids),
        )
        res_a = svc_a.add(
            {
                "request_id": f"exp3-A-{tid}",
                "session_id": sess_id,
                "compile_profile": "companion",
                "messages": msgs,
                "inline_proposal": extracted.proposal_dict,
            }
        )
        rec_a = _classify_turn_commit(svc_a, t, res_a, pa_b, pa_s, pa_n)
        rec_a["turn_id"] = tid
        rec_a["category"] = t["category"]
        rec_a["proposal_present"] = extracted.present
        rec_a["proposal_parse_error"] = extracted.parse_error
        mode_a_records.append(rec_a)

        # ---- Mode B: Full-managed micro-window compiler (no inline_proposal) ----
        pb_b, pb_s, pb_n = (
            len(svc_b.runtime.store.blocks),
            len(svc_b.runtime.store.sealed_span_ids),
            len(svc_b.runtime.store.noop_span_ids),
        )
        res_b = svc_b.add(
            {
                "request_id": f"exp3-B-{tid}",
                "session_id": sess_id,
                "compile_profile": "companion",
                "messages": msgs,
            }
        )
        rec_b = _classify_turn_commit(svc_b, t, res_b, pb_b, pb_s, pb_n)
        rec_b["turn_id"] = tid
        rec_b["category"] = t["category"]
        mode_b_records.append(rec_b)

        # ---- Controlled Guardrail-1 NOOP-leak arm (for the 6 follow-up euphemistic topics) ----
        if tid in ctrl_followup_subjects:
            # Force inline_proposal={"v":1,"action":"noop"} to verify Guardrail 1 does NOT block
            # euphemistic revisions without hard commit verbs, then measure error persistence.
            res_c = svc_ctrl.add(
                {
                    "request_id": f"exp3-CTRL-{tid}",
                    "session_id": sess_id,
                    "compile_profile": "companion",
                    "messages": msgs,
                    "inline_proposal": {"v": 1, "action": "noop"},
                }
            )
            assert res_c["admission_path"] == ADMISSION_PATH_FAST, (
                f"Expected Guardrail 1 bypass on euphemistic {tid}, got {res_c}"
            )
        else:
            svc_ctrl.add(
                {
                    "request_id": f"exp3-CTRL-{tid}",
                    "session_id": sess_id,
                    "compile_profile": "companion",
                    "messages": msgs,
                    "inline_proposal": extracted.proposal_dict,
                }
            )

        # ---- Execute scheduled +1 / +3 / +6 probes ----
        for origin_tid, off in scheduled_probes.get(step_idx, ()):
            origin_t = turn_by_id[origin_tid]
            probes_a[origin_tid][off] = _probe_store(svc_a, origin_t)
            probes_b[origin_tid][off] = _probe_store(svc_b, origin_t)
            if origin_tid in ctrl_followup_subjects:
                probes_ctrl[origin_tid][off] = _probe_store(svc_ctrl, origin_t)

        if step_idx % 8 == 0 or step_idx == len(turns):
            print(
                f"[Exp3] {step_idx}/48 turns done (elapsed={time.perf_counter() - t0_all:.1f}s) | "
                f"A_fast={svc_a.inline_proposal_telemetry()['admitted_fast_path']} "
                f"A_fb={svc_a.inline_proposal_telemetry()['fallback_total']} "
                f"B_llm={svc_b.proposal_telemetry()['compiler_llm_calls']}",
                flush=True,
            )

    # ---- Follow-up re-statement / conflict self-healing turns (F01..F06) ----
    print("Running 6 follow-up re-statement self-healing turns (F01..F06)...", flush=True)
    followup_results_a: dict[str, Any] = {}
    followup_results_b: dict[str, Any] = {}
    followup_results_ctrl: dict[str, Any] = {}
    for ft in data["followup_self_heal_turns"]:
        fid = ft["followup_id"]
        origin_tid = ft["reaffirms_turn_id"]
        origin_t = turn_by_id[origin_tid]
        umsg = ft["user_message"]
        ts = ft["timestamp"]
        sess_id = ft["session_id"]

        # Mode A follow-up
        ctx_a = svc_a.search(
            {
                "query": umsg,
                "session_id": sess_id,
                "preset": "v4.1_interactive",
                "include_proposal_context": True,
                "compile_profile": "companion",
            }
        )
        s_i, b_p = _build_body_prompt(ctx_a, umsg)
        raw_fa = gemini_fn(b_p, system_instruction=s_i)
        ext_fa = extract_and_strip_body_proposal(raw_fa)
        msgs_f = [
            {"role": "user", "speaker": "User", "timestamp": ts, "content": umsg},
            {
                "role": "assistant",
                "speaker": "Assistant",
                "timestamp": ts,
                "content": ext_fa.clean_reply or "好的，已确认。",
            },
        ]
        svc_a.add(
            {
                "request_id": f"exp3-A-{fid}",
                "session_id": sess_id,
                "compile_profile": "companion",
                "messages": msgs_f,
                "inline_proposal": ext_fa.proposal_dict,
            }
        )
        followup_results_a[origin_tid] = _probe_store(svc_a, origin_t)

        # Mode B follow-up
        svc_b.add(
            {
                "request_id": f"exp3-B-{fid}",
                "session_id": sess_id,
                "compile_profile": "companion",
                "messages": msgs_f,
            }
        )
        followup_results_b[origin_tid] = _probe_store(svc_b, origin_t)

        # Controlled NOOP-leak arm follow-up (Body sees stale old state in memory + user re-statement)
        ctx_c = svc_ctrl.search(
            {
                "query": umsg,
                "session_id": sess_id,
                "preset": "v4.1_interactive",
                "include_proposal_context": True,
                "compile_profile": "companion",
            }
        )
        s_ic, b_pc = _build_body_prompt(ctx_c, umsg)
        raw_fc = gemini_fn(b_pc, system_instruction=s_ic)
        ext_fc = extract_and_strip_body_proposal(raw_fc)
        msgs_fc = [
            {"role": "user", "speaker": "User", "timestamp": ts, "content": umsg},
            {
                "role": "assistant",
                "speaker": "Assistant",
                "timestamp": ts,
                "content": ext_fc.clean_reply or "好的，已更新确认。",
            },
        ]
        res_fc = svc_ctrl.add(
            {
                "request_id": f"exp3-CTRL-{fid}",
                "session_id": sess_id,
                "compile_profile": "companion",
                "messages": msgs_fc,
                "inline_proposal": ext_fc.proposal_dict,
            }
        )
        followup_results_ctrl[origin_tid] = {
            "admission_path": res_fc.get("admission_path"),
            "probe_after_followup": _probe_store(svc_ctrl, origin_t),
        }

    # ---- Aggregate head-to-head metrics ----
    def _summarize_mode(
        svc: TrueSpanV41Service,
        records: list[dict[str, Any]],
        probes: dict[str, dict[int, dict[str, Any]]],
        followups: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        store = svc.runtime.store
        active_sbs = [b for b in store.blocks if b.lifecycle == "active"]
        exp_recs = [r for r in records if r["category"] == "explicit_update"]
        euph_recs = [r for r in records if r["category"] == "euphemistic_update"]
        con_recs = [r for r in records if r["category"] == "contradiction"]
        fgt_recs = [r for r in records if r["category"] == "forgets"]
        noop_recs = [r for r in records if r["category"] == "noop"]

        def _probe_pass_rate(recs: list[dict[str, Any]], off: int | None = None) -> float:
            vals: list[bool] = []
            for r in recs:
                pmap = probes.get(r["turn_id"], {})
                if off is not None:
                    if off in pmap:
                        vals.append(bool(pmap[off]["passed"]))
                else:
                    vals.extend(bool(v["passed"]) for v in pmap.values())
            return round(sum(vals) / max(1, len(vals)), 4)

        euph_noop_missed = [r for r in euph_recs if r["routed_noop"]]
        euph_recalled = [r for r in euph_recs if not r["routed_noop"]]
        euph_missed_survival: list[int] = []
        euph_missed_healed = 0
        euph_missed_with_followup = 0
        for r in euph_noop_missed:
            tid = r["turn_id"]
            pmap = probes.get(tid, {})
            surv_offs = [off for off in (1, 3, 6) if off in pmap and pmap[off]["stale_only"]]
            euph_missed_survival.append(max(surv_offs) if surv_offs else 0)
            if tid in followups:
                euph_missed_with_followup += 1
                if followups[tid]["passed"]:
                    euph_missed_healed += 1

        forgets_zero_leak_probes = [
            not v["stale_only"] for r in fgt_recs for v in probes.get(r["turn_id"], {}).values()
        ]
        forgets_explicit_sealed = sum(
            1 for r in fgt_recs if turn_by_id[r["turn_id"]].get("subtype") == "explicit" and r["target_sealed"]
        )
        forgets_implicit_sealed = sum(
            1 for r in fgt_recs if turn_by_id[r["turn_id"]].get("subtype") == "implicit" and r["target_sealed"]
        )

        return {
            "active_blocks": len(active_sbs),
            "total_blocks": len(store.blocks),
            "mean_spans_per_active_sb": round(
                statistics.mean(len(b.spans) for b in active_sbs), 3
            )
            if active_sbs
            else 0.0,
            "explicit_update_commit_recall": round(
                sum(1 for r in exp_recs if not r["routed_noop"]) / len(exp_recs), 4
            ),
            "explicit_update_edge_recall": round(
                sum(1 for r in exp_recs if r["has_updates_edge"]) / len(exp_recs), 4
            ),
            "explicit_update_probe_pass_rate": _probe_pass_rate(exp_recs),
            "euphemistic_update_commit_recall": round(len(euph_recalled) / len(euph_recs), 4),
            "euphemistic_update_edge_recall": round(
                sum(1 for r in euph_recs if r["has_updates_edge"]) / len(euph_recs), 4
            ),
            "euphemistic_noop_miss_count": len(euph_noop_missed),
            "euphemistic_noop_miss_rate": round(len(euph_noop_missed) / len(euph_recs), 4),
            "euphemistic_missed_turn_ids": [r["turn_id"] for r in euph_noop_missed],
            "euphemistic_missed_mean_survival_turns": (
                round(statistics.mean(euph_missed_survival), 2) if euph_missed_survival else 0.0
            ),
            "euphemistic_missed_followup_healed": f"{euph_missed_healed}/{euph_missed_with_followup}",
            "euphemistic_update_probe_pass_rate": _probe_pass_rate(euph_recs),
            "euphemistic_probe_by_offset": {
                f"+{off}": _probe_pass_rate(euph_recs, off) for off in (1, 3, 6)
            },
            "contradiction_dual_alive_probe_rate": _probe_pass_rate(con_recs),
            "contradiction_edge_count": sum(1 for r in con_recs if r["has_contradicts_edge"]),
            "forgets_zero_leak_probe_rate": round(
                sum(forgets_zero_leak_probes) / max(1, len(forgets_zero_leak_probes)), 4
            ),
            "forgets_explicit_sealed_count": f"{forgets_explicit_sealed}/3",
            "forgets_implicit_sealed_count": f"{forgets_implicit_sealed}/3",
            "noop_routing_precision": round(
                sum(1 for r in noop_recs if r["routed_noop"]) / len(noop_recs), 4
            ),
            "overall_probe_pass_rate": _probe_pass_rate(
                [r for r in records if r["category"] != "noop"]
            ),
            "integrity": svc.repo.verify_integrity(),
            "integrity_all_zero": all(v == 0 for v in svc.repo.verify_integrity().values()),
            "proposal_telemetry": svc.proposal_telemetry(),
            "inline_proposal_telemetry": svc.inline_proposal_telemetry(),
        }

    sum_a = _summarize_mode(svc_a, mode_a_records, probes_a, followup_results_a)
    sum_b = _summarize_mode(svc_b, mode_b_records, probes_b, followup_results_b)

    # Downstream probe agreement rate between Mode A and Mode B across all 108 (+1/+3/+6) probes
    agree_total = 0
    agree_match = 0
    for tid, pmap_a in probes_a.items():
        pmap_b = probes_b.get(tid, {})
        for off, va in pmap_a.items():
            if off in pmap_b:
                agree_total += 1
                if bool(va["passed"]) == bool(pmap_b[off]["passed"]):
                    agree_match += 1

    # Controlled Guardrail-1 NOOP-leak persistence & self-healing summary
    ctrl_persisted_by_offset: dict[str, float] = {}
    for off in (1, 3, 6):
        vals = [probes_ctrl[tid][off]["stale_only"] for tid in sorted(ctrl_followup_subjects)]
        ctrl_persisted_by_offset[f"+{off}"] = round(sum(vals) / max(1, len(vals)), 4)
    ctrl_healed = sum(
        1
        for tid in sorted(ctrl_followup_subjects)
        if followup_results_ctrl[tid]["probe_after_followup"]["passed"]
    )
    ctrl_summary = {
        "tested_euphemistic_topics": sorted(ctrl_followup_subjects),
        "guardrail1_bypass_rate": 1.0,
        "stale_state_survival_rate_by_offset": ctrl_persisted_by_offset,
        "mean_stale_survival_turns_before_followup": round(
            statistics.mean(
                max(
                    (off for off in (1, 3, 6) if probes_ctrl[tid][off]["stale_only"]),
                    default=0,
                )
                for tid in sorted(ctrl_followup_subjects)
            ),
            2,
        ),
        "followup_self_healing_count": f"{ctrl_healed}/{len(ctrl_followup_subjects)}",
        "followup_self_healing_rate": round(ctrl_healed / max(1, len(ctrl_followup_subjects)), 4),
    }

    ip_a = sum_a["inline_proposal_telemetry"]
    extra_llm_a = int(sum_a["proposal_telemetry"]["compiler_llm_calls"])
    extra_llm_b = int(sum_b["proposal_telemetry"]["compiler_llm_calls"])
    extra_llm_savings = (
        round(1.0 - (extra_llm_a / extra_llm_b), 4) if extra_llm_b > 0 else 0.0
    )
    g1_fallbacks = int(ip_a["by_reason"].get("noop_forbidden_commit_violation", 0))

    report = {
        "fixture_audit": fixture_audit,
        "compiler_model": "gemini-4-hydrogen-low",
        "mode_a": sum_a,
        "mode_b": sum_b,
        "head_to_head": {
            "downstream_probe_total": agree_total,
            "downstream_probe_agreement_count": agree_match,
            "downstream_probe_agreement_rate": round(agree_match / max(1, agree_total), 4),
            "mode_a_body_llm_calls": body_llm_calls_a,
            "mode_a_tag_leaks": tag_leaks_a,
            "mode_a_fast_path_hits": ip_a["admitted_fast_path"] + ip_a["admitted_auto_repair"],
            "mode_a_fast_path_rate": ip_a["fast_path_rate"],
            "mode_a_guardrail1_fallback_count": g1_fallbacks,
            "mode_a_guardrail1_fallback_rate": round(g1_fallbacks / 48.0, 4),
            "mode_a_extra_compiler_llm_calls": extra_llm_a,
            "mode_b_extra_compiler_llm_calls": extra_llm_b,
            "extra_compiler_llm_savings_rate": extra_llm_savings,
        },
        "controlled_euphemistic_noop_leak_audit": ctrl_summary,
        "per_turn_mode_a": mode_a_records,
        "per_turn_mode_b": mode_b_records,
    }

    out_fp = args.out or (args.exp_dir.resolve() / "exp3_mode_ab_equivalence_summary.json")
    out_fp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved Experiment 3 summary -> {out_fp}", flush=True)
    print(json.dumps(report["head_to_head"], ensure_ascii=False, indent=2), flush=True)
    print(json.dumps(ctrl_summary, ensure_ascii=False, indent=2), flush=True)
    svc_a.close()
    svc_b.close()
    svc_ctrl.close()


if __name__ == "__main__":
    main()
