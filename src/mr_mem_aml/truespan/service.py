"""Thin production HTTP/MCP service adapter over TrueSpan v4.1.1 (SQLite WAL + DynamicSessionRuntime)."""

from __future__ import annotations

import hashlib
import json
import os
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace as dc_replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from mr_mem.contracts.compile_profile import (
    CompileProfile,
    parse_compile_profile,
    resolve_scope_compile_profile,
    scrub_forbidden_numbers_lossless,
)
from mr_mem_aml.truespan.contract import (
    CompiledSB,
    close_orphan_assistant_evidence,
    extract_noop_span_ids,
    lint_sb_text,
    parse_and_lock_window,
)
from mr_mem_aml.truespan.runtime_modes import local_ngram_encode
from mr_mem_aml.truespan.segmenter import VALID_SOURCE_KINDS, Span, presegment_messages
from mr_mem_aml.truespan.storage_sqlite import SCHEMA_VERSION, SQLiteTrueSpanRepository

READOUT_PRESETS: dict[str, dict[str, Any]] = {
    "v4.1_benchmark": {
        "z_sig": 4.05,
        "z_span_or": 5.45,
        "z_dir_or": 4.80,
        "dag_hop2_z": 2.10,
        "stage_d_z": 2.30,
        "s3_struct_min_seeds": 3,
        "sup_deref_z": 1.80,
        "raw_fallback_z": 5.30,
    },
    "v4.1_interactive": {
        "z_sig": 3.80,
        "z_span_or": 5.15,
        "z_dir_or": 4.55,
        "dag_hop2_z": 2.10,
        "stage_d_z": 2.30,
        "s3_struct_min_seeds": 3,
        "sup_deref_z": 1.80,
        "raw_fallback_z": 5.30,
    },
}


def _utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_iso_epoch(ts: str | None) -> float | None:
    if not ts or not str(ts).strip():
        return None
    raw = str(ts).strip()
    if len(raw) == 10 and raw[4] == "-" and raw[7] == "-":
        raw = raw + "T23:59:59+00:00"
    dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.timestamp()


def _normalize_timestamp_str(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        sec = float(val) / 1000.0 if abs(float(val)) > 1e11 else float(val)
        return datetime.fromtimestamp(sec, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    return str(val).strip()


def _make_fastembed_encoder(model_name: str = "BAAI/bge-small-zh-v1.5") -> Callable[[list[str]], np.ndarray]:
    from fastembed import TextEmbedding

    model = TextEmbedding(model_name=model_name)

    def _encode(texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 512), dtype=np.float32)
        vecs = np.asarray(list(model.embed(texts)), dtype=np.float32)
        norms = np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-8)
        return (vecs / norms).astype(np.float32)

    return _encode


def _default_encoder(env: Mapping[str, str] | None = None) -> Callable[[list[str]], np.ndarray]:
    src = os.environ if env is None else env
    kind = (src.get("MR_MEM_TRUESPAN_ENCODER") or "ngram").strip().lower()
    if kind == "fastembed":
        model_name = (src.get("MR_MEM_TRUESPAN_EMBED_MODEL") or "BAAI/bge-small-zh-v1.5").strip()
        return _make_fastembed_encoder(model_name)
    return lambda texts: local_ngram_encode(texts, dim=512)


def _build_deterministic_summary(spans: Sequence[Span], *, technical: bool) -> str:
    """Create a contract-valid, number-scrubbed atomic SB summary when running zero-key."""
    user_texts = [sp.full_text.strip() for sp in spans if sp.role == "user" and sp.full_text.strip()]
    base_texts = user_texts or [sp.full_text.strip() for sp in spans if sp.full_text.strip()]
    joined = "；".join(t.replace("\n", " ") for t in base_texts[:4])
    cleaned = scrub_forbidden_numbers_lossless(joined, technical=technical)
    cleaned = " ".join(cleaned.split())
    if len(cleaned) > 220:
        cleaned = cleaned[:220].rstrip(" ，,、;；")
    if len(cleaned) < 18:
        prefix = "研发工作推进与实证记录：" if technical else "会话记录与关键要点整理："
        cleaned = prefix + (cleaned or "已归档当前轮次内容摘要")
    if len(cleaned) < 18:
        cleaned = cleaned + "并保留完整原始切片引用"
    if lint_sb_text(cleaned, domain=("rd" if technical else "chat")):
        cleaned = (
            "记录当前工作会话关键决策、排查步骤与对应实证片段引用"
            if technical
            else "记录当前日常会话核心事项、偏好变更与对应原文片段引用"
        )
    return cleaned


class TrueSpanV41Service:
    """Thread-safe production service facade over `SQLiteTrueSpanRepository` + `DynamicSessionRuntime`."""

    def __init__(
        self,
        *,
        sqlite_path: str | Path,
        compile_profile: str | CompileProfile | None = None,
        scope_compile_profiles: Mapping[str, str] | None = None,
        encode_fn: Callable[[list[str]], np.ndarray] | None = None,
        compile_fn: Callable[[str], str] | None = None,
        canonical_facets: Sequence[str] = (),
        max_open_frontier_spans: int = 12,
        max_spans_per_sb: int = 16,
    ) -> None:
        self._lock = threading.RLock()
        self.sqlite_path = Path(sqlite_path).expanduser().resolve()
        self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        self.default_compile_profile: str = parse_compile_profile(
            compile_profile, default=CompileProfile.LEGACY
        ).value
        self.scope_compile_profiles: dict[str, str] = {
            str(k): parse_compile_profile(v).value
            for k, v in (scope_compile_profiles or {}).items()
        }
        self.encode_fn = encode_fn or _default_encoder()
        self.compile_fn = compile_fn
        self.max_open_frontier_spans = int(max_open_frontier_spans)
        self.max_spans_per_sb = int(max_spans_per_sb)

        self.repo = SQLiteTrueSpanRepository(self.sqlite_path)
        self.runtime = self.repo.restore_runtime(self.encode_fn)
        self.runtime.max_open_frontier_spans = self.max_open_frontier_spans
        self.runtime.max_spans_per_sb = self.max_spans_per_sb
        if canonical_facets:
            self.runtime.register_canonical_facets(canonical_facets)
        if not self.runtime.store.spans and not self.runtime.store.blocks:
            self.runtime.compile_profile = (
                "work" if self.default_compile_profile == "work" else "companion"
            )
            self.runtime.domain = "rd" if self.default_compile_profile == "work" else "chat"

    @classmethod
    def from_env(
        cls,
        env: Mapping[str, str] | None = None,
        *,
        data_dir: str | Path | None = None,
        compile_profile: str | None = None,
        scope_compile_profiles: Mapping[str, str] | None = None,
        encode_fn: Callable[[list[str]], np.ndarray] | None = None,
        compile_fn: Callable[[str], str] | None = None,
    ) -> TrueSpanV41Service:
        src = os.environ if env is None else env
        raw_db = (src.get("MR_MEM_SQLITE_PATH") or "").strip()
        if raw_db:
            db_path = Path(raw_db)
        else:
            root = Path(data_dir) if data_dir is not None else Path(
                (src.get("MR_MEM_DATA_DIR") or "").strip() or (Path.home() / ".mr-mem")
            )
            db_path = root / "truespan_v41.sqlite"

        prof = compile_profile
        if prof is None:
            raw_prof = (src.get("MR_MEM_COMPILE_PROFILE") or "").strip()
            prof = raw_prof if raw_prof else "legacy"

        scopes: dict[str, str] = dict(scope_compile_profiles or {})
        raw_scopes = (src.get("MR_MEM_SCOPE_PROFILES_JSON") or "").strip()
        if raw_scopes and not scope_compile_profiles:
            parsed = json.loads(raw_scopes)
            if not isinstance(parsed, dict):
                raise ValueError("MR_MEM_SCOPE_PROFILES_JSON must be a JSON object")
            scopes = {str(k): str(v) for k, v in parsed.items()}

        return cls(
            sqlite_path=db_path,
            compile_profile=prof,
            scope_compile_profiles=scopes,
            encode_fn=encode_fn or _default_encoder(src),
            compile_fn=compile_fn,
        )

    def _resolve_profile(self, *, user_id: str, request_override: str | None) -> CompileProfile:
        policy = resolve_scope_compile_profile(
            user_id=user_id,
            request_override=request_override,
            scope_compile_profiles=self.scope_compile_profiles or None,
            store_default=self.default_compile_profile,
        )
        return policy.profile

    def _normalize_add_messages(
        self, payload: Mapping[str, Any], *, session_id: str
    ) -> tuple[list[dict[str, Any]], dict[int, str]]:
        top_sk = payload.get("source_kind")
        if top_sk is not None:
            top_sk = str(top_sk).strip()
            if top_sk not in VALID_SOURCE_KINDS:
                raise ValueError(
                    f"Unsupported source_kind {top_sk!r}; valid: {sorted(VALID_SOURCE_KINDS)}"
                )

        raw_msgs = payload.get("messages")
        if raw_msgs is None:
            content = payload.get("content")
            if not isinstance(content, str) or not content.strip():
                raise ValueError("either 'messages' or nonempty 'content' is required")
            role = str(payload.get("role") or "user").strip()
            if role not in ("user", "assistant", "system", "tool"):
                raise ValueError(f"unsupported role {role!r}")
            single: dict[str, Any] = {
                "role": role,
                "content": content,
                "session_id": session_id,
                "timestamp": _normalize_timestamp_str(payload.get("timestamp")) or _utc_now_iso(),
            }
            if payload.get("speaker"):
                single["speaker"] = str(payload["speaker"]).strip()
            if top_sk is not None:
                single["source_kind"] = top_sk
            raw_msgs = [single]

        if not isinstance(raw_msgs, list) or not raw_msgs:
            raise ValueError("messages must be a nonempty list")

        normalized: list[dict[str, Any]] = []
        explicit_sk_by_idx: dict[int, str] = {}
        for idx, item in enumerate(raw_msgs):
            if not isinstance(item, dict):
                raise ValueError(f"messages[{idx}] must be an object")
            content = item.get("content")
            if not isinstance(content, str) or not content.strip():
                raise ValueError(f"messages[{idx}].content must be a nonempty string")
            role = str(item.get("role") or "user").strip()
            if role not in ("user", "assistant", "system", "tool"):
                raise ValueError(f"messages[{idx}].role unsupported: {role!r}")
            msg_sk = item.get("source_kind", top_sk)
            if msg_sk is not None:
                msg_sk = str(msg_sk).strip()
                if msg_sk not in VALID_SOURCE_KINDS:
                    raise ValueError(
                        f"messages[{idx}].source_kind invalid: {msg_sk!r}; "
                        f"valid: {sorted(VALID_SOURCE_KINDS)}"
                    )
                explicit_sk_by_idx[idx] = msg_sk
            msg_obj: dict[str, Any] = {
                "session_id": str(item.get("session_id") or session_id).strip() or session_id,
                "role": role,
                "speaker": str(
                    item.get("speaker") or ("User" if role == "user" else "Assistant")
                ).strip(),
                "timestamp": _normalize_timestamp_str(item.get("timestamp")) or _utc_now_iso(),
                "content": content,
            }
            if msg_sk is not None:
                msg_obj["source_kind"] = msg_sk
            normalized.append(msg_obj)
        return normalized, explicit_sk_by_idx

    def _deterministic_compile_blocks(
        self,
        spans: Sequence[Span],
        *,
        session_id: str,
        resolved_profile: CompileProfile,
        frontier_ids: Sequence[str],
        contradicts: Sequence[str] = (),
        occurred_at_hint: str | None = None,
        facets: Sequence[str] = (),
    ) -> tuple[list[CompiledSB], list[str], str]:
        """Zero-LLM atomic micro-window compiler honoring <= 16 spans/SB and source_kind rules."""
        technical = resolved_profile is CompileProfile.WORK
        cap = self.max_spans_per_sb
        compiled: list[CompiledSB] = []
        noop_sids: list[str] = []
        prior_ref = frontier_ids[-1] if frontier_ids else None
        chunks = [list(spans[i : i + cap]) for i in range(0, len(spans), cap)]
        prev_local_id: str | None = None
        for idx, chunk in enumerate(chunks):
            bid = f"B{idx + 1}"
            after_refs: list[str] = []
            if prev_local_id is not None:
                after_refs.append(prev_local_id)
            elif prior_ref is not None:
                after_refs.append(prior_ref)
            summary = _build_deterministic_summary(chunk, technical=technical)
            cb = CompiledSB(
                id=bid,
                session_id=chunk[0].session_id if chunk else session_id,
                spans=[sp.span_id for sp in chunk],
                text=summary,
                standing=False,
                facets=list(facets),
                after=after_refs,
                updates=[],
                forgets=[],
                op="new",
                occurred_at_hint=occurred_at_hint,
                contradicts=list(contradicts) if idx == 0 else [],
            )
            compiled.append(cb)
            prev_local_id = bid

        analysis_lines = [
            f"{', '.join(cb.spans)} -> {cb.id} | atomic deterministic commit" for cb in compiled
        ]
        raw_json = json.dumps(
            [
                {
                    "id": cb.id,
                    "text": cb.text,
                    "standing": cb.standing,
                    "facets": cb.facets,
                    "after": cb.after,
                    "updates": cb.updates,
                    "forgets": cb.forgets,
                    "occurred_at_hint": cb.occurred_at_hint,
                    "contradicts": cb.contradicts,
                }
                for cb in compiled
            ],
            ensure_ascii=False,
        )
        raw_resp = "ANALYSIS:\n" + "\n".join(analysis_lines) + "\n\nJSON:\n" + raw_json
        return compiled, noop_sids, raw_resp

    def add(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """POST /v1/memory/add & MCP memory_add: idempotent WAL commit with scope/profile routing."""
        if not isinstance(payload, Mapping):
            raise ValueError("JSON object required")
        user_id = str(payload.get("user_id") or "default").strip() or "default"
        session_id = str(payload.get("session_id") or "default").strip() or "default"
        req_profile = payload.get("compile_profile")
        if req_profile is not None and not isinstance(req_profile, str):
            raise ValueError("compile_profile must be a string")
        resolved = self._resolve_profile(user_id=user_id, request_override=req_profile)
        engine_profile = "work" if resolved is CompileProfile.WORK else "companion"
        eff_domain = "rd" if resolved is CompileProfile.WORK else "chat"
        doc_mode = str(payload.get("doc_mode") or "").strip() or None
        raw_compiler_override = payload.get("raw_compiler_output")
        facets = [str(f).strip() for f in (payload.get("facets") or ()) if str(f).strip()]
        contradicts = [str(c).strip() for c in (payload.get("contradicts") or ()) if str(c).strip()]
        occurred_at_hint = payload.get("occurred_at_hint")
        if occurred_at_hint is not None:
            occurred_at_hint = str(occurred_at_hint).strip() or None

        messages, explicit_sk = self._normalize_add_messages(payload, session_id=session_id)

        req_sha_override = payload.get("window_sha256")
        if req_sha_override is not None and str(req_sha_override).strip():
            win_sha = str(req_sha_override).strip()
        else:
            canon = json.dumps(
                {
                    "user_id": user_id,
                    "session_id": session_id,
                    "compile_profile": resolved.value,
                    "request_id": payload.get("request_id"),
                    "doc_mode": doc_mode,
                    "messages": messages,
                },
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            win_sha = hashlib.sha256(canon.encode("utf-8")).hexdigest()

        with self._lock:
            # Fast crash-idempotent check before advancing next_msg_idx or calling any LLM
            conn = self.repo._connect()
            try:
                row = conn.execute(
                    "SELECT window_id, touched_sb_ids_json, span_count FROM window_commits WHERE window_sha256 = ?;",
                    (win_sha,),
                ).fetchone()
            finally:
                conn.close()
            if row is not None:
                return {
                    "status": "duplicate_replayed",
                    "idempotent_hit": True,
                    "engine_mode": "truespan_v41",
                    "user_id": user_id,
                    "session_id": session_id,
                    "compile_profile": resolved.value,
                    "window_id": str(row["window_id"]),
                    "window_sha256": win_sha,
                    "span_count": int(row["span_count"]),
                    "touched_ids": json.loads(row["touched_sb_ids_json"]),
                }

            start_idx = self.runtime.next_msg_idx
            spans = presegment_messages(messages, start_msg_idx=start_idx, doc_mode=doc_mode)
            if explicit_sk:
                adjusted: list[Span] = []
                for sp in spans:
                    rel_idx = sp.msg_idx - start_idx
                    sk = explicit_sk.get(rel_idx)
                    adjusted.append(dc_replace(sp, source_kind=sk) if sk else sp)
                spans = adjusted

            _, open_ids = self.runtime._open_frontier_blocks(session_id)
            frontier_ids = sorted(open_ids)

            if isinstance(raw_compiler_override, str) and raw_compiler_override.strip():
                raw_out = raw_compiler_override
                compiled_sbs, _ = parse_and_lock_window(
                    raw_out,
                    spans,
                    prior_step_ids=set(self.runtime.store.block_by_id.keys()),
                    open_frontier_ids=set(frontier_ids),
                    domain=eff_domain,
                    compile_profile=engine_profile,
                    allow_final_retry_numeric_scrub=True,
                    max_asst_bound_ratio=(0.95 if engine_profile == "work" else 0.85),
                    max_spans_per_sb=self.max_spans_per_sb,
                    auto_close_orphan_evidence=False,
                )
                noop_sids = extract_noop_span_ids(raw_out, spans)
                compiled_sbs = close_orphan_assistant_evidence(
                    spans,
                    compiled_sbs,
                    noop_sids,
                    domain=eff_domain,
                    max_spans_per_sb=self.max_spans_per_sb,
                )
            elif self.compile_fn is not None:
                self.runtime.compile_profile = engine_profile
                self.runtime.domain = eff_domain
                prep = self.runtime.prepare_micro_window(messages, doc_mode=doc_mode)
                spans = prep["spans"]
                if explicit_sk:
                    spans = [
                        dc_replace(sp, source_kind=explicit_sk[sp.msg_idx - start_idx])
                        if (sp.msg_idx - start_idx) in explicit_sk
                        else sp
                        for sp in spans
                    ]
                raw_out = self.compile_fn(prep["prompt"])
                compiled_sbs, _ = parse_and_lock_window(
                    raw_out,
                    spans,
                    prior_step_ids=prep["all_visible_prior_ids"],
                    open_frontier_ids=prep["frontier_ids"],
                    pending_frontier_spans=prep.get("pending_spans", ()),
                    domain=eff_domain,
                    compile_profile=engine_profile,
                    allow_final_retry_numeric_scrub=True,
                    max_asst_bound_ratio=(0.95 if engine_profile == "work" else 0.85),
                    max_spans_per_sb=self.max_spans_per_sb,
                    auto_close_orphan_evidence=False,
                )
                noop_sids = extract_noop_span_ids(raw_out, spans)
                compiled_sbs = close_orphan_assistant_evidence(
                    list(prep.get("pending_spans", ())) + list(spans),
                    compiled_sbs,
                    noop_sids,
                    domain=eff_domain,
                    max_spans_per_sb=self.max_spans_per_sb,
                )
            else:
                compiled_sbs, noop_sids, raw_out = self._deterministic_compile_blocks(
                    spans,
                    session_id=session_id,
                    resolved_profile=resolved,
                    frontier_ids=frontier_ids,
                    contradicts=contradicts,
                    occurred_at_hint=occurred_at_hint,
                    facets=facets,
                )

            for cb in compiled_sbs:
                if cb.facets:
                    normed: list[str] = []
                    for fc in cb.facets:
                        nf = self.runtime.normalize_facet_label(fc)
                        if nf and nf not in normed:
                            normed.append(nf)
                    cb.facets = normed

            commit_res = self.repo.commit_window(
                self.runtime.store,
                spans,
                compiled_sbs,
                noop_span_ids=noop_sids,
                window_sha256=win_sha,
                mode="dynamic",
                compile_profile=engine_profile,
                raw_compiler_response=raw_out,
                max_cumulative_spans=self.max_spans_per_sb,
                encode_fn=self.encode_fn,
            )
            if spans:
                self.runtime.next_msg_idx = max(
                    self.runtime.next_msg_idx, max(sp.msg_idx for sp in spans) + 1
                )
                for sp in spans:
                    self.runtime._session_last_msg_idx[sp.session_id] = max(
                        self.runtime._session_last_msg_idx.get(sp.session_id, 0), sp.msg_idx
                    )
            self.repo.save_runtime_state(self.runtime)

            return {
                "status": "committed",
                "idempotent_hit": bool(commit_res["idempotent_hit"]),
                "engine_mode": "truespan_v41",
                "user_id": user_id,
                "session_id": session_id,
                "compile_profile": resolved.value,
                "window_id": commit_res["window_id"],
                "window_sha256": commit_res["window_sha256"],
                "span_count": len(spans),
                "source_kinds": [sp.source_kind for sp in spans],
                "touched_ids": commit_res["touched_ids"],
                "active_sbs_total": sum(
                    1 for b in self.runtime.store.blocks if b.lifecycle == "active"
                ),
            }

    def search(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """POST /v1/memory/search & MCP memory_search: whitened Null-Z pure-mechanism readout."""
        if not isinstance(payload, Mapping):
            raise ValueError("JSON object required")
        query = payload.get("query")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a nonempty string")

        preset = str(payload.get("preset") or "v4.1_interactive").strip()
        if preset not in READOUT_PRESETS:
            raise ValueError(
                f"Unsupported preset {preset!r}; valid presets: {sorted(READOUT_PRESETS)}"
            )
        preset_cfg = dict(READOUT_PRESETS[preset])
        for opt_k in ("z_sig", "z_span_or", "z_dir_or", "dag_hop2_z", "stage_d_z", "raw_fallback_z"):
            if payload.get(opt_k) is not None:
                preset_cfg[opt_k] = float(payload[opt_k])

        as_of_raw = payload.get("as_of")
        as_of_ep: float | None = None
        if as_of_raw is not None and str(as_of_raw).strip():
            as_of_ep = _parse_iso_epoch(str(as_of_raw))

        with self._lock:
            store = self.runtime.store
            if not store.blocks and not store.spans:
                return {
                    "engine_mode": "truespan_v41",
                    "preset": preset,
                    "as_of": as_of_raw,
                    "summaries": [],
                    "spans": [],
                    "conflict_pairs": [],
                    "data": [],
                }

            ro = self.runtime.readout()
            active_sb_mask: np.ndarray | None = None
            visible_span_mask: np.ndarray | None = None
            sb_full_visible_mask: np.ndarray | None = None

            if as_of_ep is not None:
                sp_vis = np.ones(len(store.spans), dtype=np.float32)
                for idx, sp in enumerate(store.spans):
                    ep = _parse_iso_epoch(sp.timestamp)
                    if ep is not None and ep > as_of_ep + 1e-6:
                        sp_vis[idx] = 0.0
                visible_span_mask = sp_vis

                sb_any = ro.active_sb_mask.copy()
                sb_full = ro.active_sb_mask.copy()
                for bi, b in enumerate(store.blocks):
                    if b.lifecycle != "active":
                        sb_any[bi] = 0.0
                        sb_full[bi] = 0.0
                        continue
                    sp_eps = [
                        ep
                        for sid in b.spans
                        if sid in store.span_by_id
                        and (ep := _parse_iso_epoch(store.span_by_id[sid].timestamp)) is not None
                    ]
                    if not sp_eps:
                        b_ep = _parse_iso_epoch(b.timestamp)
                        if b_ep is not None and b_ep > as_of_ep + 1e-6:
                            sb_any[bi] = 0.0
                            sb_full[bi] = 0.0
                    else:
                        if min(sp_eps) > as_of_ep + 1e-6:
                            sb_any[bi] = 0.0
                        if max(sp_eps) > as_of_ep + 1e-6:
                            sb_full[bi] = 0.0
                active_sb_mask = sb_any
                sb_full_visible_mask = sb_full

            res = ro.retrieve_pure_mechanism(
                query.strip(),
                z_sig=preset_cfg["z_sig"],
                z_span_or=preset_cfg["z_span_or"],
                z_dir_or=preset_cfg["z_dir_or"],
                sup_deref_z=preset_cfg["sup_deref_z"],
                raw_fallback_z=preset_cfg["raw_fallback_z"],
                dag_hop2_z=preset_cfg["dag_hop2_z"],
                s3_struct_min_seeds=preset_cfg["s3_struct_min_seeds"],
                stage_d_siblings=self.runtime._cached_stage_d_siblings or None,
                stage_d_z=preset_cfg["stage_d_z"],
                active_sb_mask=active_sb_mask,
                visible_span_mask=visible_span_mask,
                sb_full_visible_mask=sb_full_visible_mask,
            )

            z_scores = res.get("z_scores", np.zeros(0, dtype=np.float32))
            conflict_notes = res.get("conflict_notes", {})
            raw_fb_set = set(res.get("raw_fallback_span_indices", ()))

            summaries: list[dict[str, Any]] = []
            for bi in res["visible_note_sb_indices"]:
                b = store.blocks[bi]
                summaries.append(
                    {
                        "global_id": b.global_id,
                        "session_id": b.session_id,
                        "text": b.text,
                        "timestamp": b.timestamp,
                        "occurred_at_hint": b.occurred_at_hint,
                        "facets": list(b.facets),
                        "spans": list(b.spans),
                        "updated_by": list(b.updated_by),
                        "conflict_with": list(conflict_notes.get(bi, ())),
                        "z_score": round(float(z_scores[bi]), 4) if bi < len(z_scores) else 0.0,
                    }
                )

            spans_out: list[dict[str, Any]] = []
            for si in res["span_indices"]:
                sp = store.spans[si]
                spans_out.append(
                    {
                        "span_id": sp.span_id,
                        "msg_id": sp.msg_id,
                        "msg_idx": sp.msg_idx,
                        "part_idx": sp.part_idx,
                        "session_id": sp.session_id,
                        "role": sp.role,
                        "speaker": sp.speaker,
                        "timestamp": sp.timestamp,
                        "kind": sp.kind,
                        "source_kind": sp.source_kind,
                        "full_text": sp.full_text,
                        "raw_fallback": si in raw_fb_set,
                    }
                )

            conflict_pairs = [[a, b] for a, b in res.get("conflict_pairs", ())]
            data_items: list[dict[str, Any]] = []
            for s in summaries:
                cf_tag = (
                    f" [CONFLICT_WITH: {', '.join(s['conflict_with'])}]"
                    if s["conflict_with"]
                    else ""
                )
                data_items.append(
                    {
                        "id": f"sb:{s['global_id']}",
                        "text": f"{s['text']}{cf_tag}",
                        "timestamp": s["timestamp"],
                        "metadata": {
                            "kind": "summary",
                            "global_id": s["global_id"],
                            "session_id": s["session_id"],
                            "facets": s["facets"],
                            "conflict_with": s["conflict_with"],
                            "z_score": s["z_score"],
                        },
                    }
                )
            for sp_d in spans_out:
                data_items.append(
                    {
                        "id": f"span:{sp_d['span_id']}",
                        "text": f"{sp_d['speaker']}: {sp_d['full_text']}",
                        "timestamp": sp_d["timestamp"],
                        "metadata": {
                            "kind": "span",
                            "span_id": sp_d["span_id"],
                            "session_id": sp_d["session_id"],
                            "role": sp_d["role"],
                            "source_kind": sp_d["source_kind"],
                            "raw_fallback": sp_d["raw_fallback"],
                        },
                    }
                )

            return {
                "engine_mode": "truespan_v41",
                "preset": preset,
                "as_of": as_of_raw,
                "summaries": summaries,
                "spans": spans_out,
                "conflict_pairs": conflict_pairs,
                "data": data_items,
            }

    def sleep(self, payload: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """POST /v1/memory/sleep & MCP memory_sleep: zero-LLM consolidation + WAL state + SQL integrity."""
        req = payload if isinstance(payload, Mapping) else {}
        as_of = str(req.get("as_of") or "2099-12-31T23:59:59Z").strip()
        auto_wire = bool(req.get("auto_wire_high_conf_after", False))

        with self._lock:
            consol = self.runtime.consolidate_sleep(
                known_cutoff=as_of,
                auto_wire_high_conf_after=auto_wire,
            )
            self.repo.save_store(
                self.runtime.store,
                window_id="W_SLEEP_CONSOLIDATE",
                mode="sleep_patch",
                compile_profile=self.runtime.compile_profile,
                encode_fn=self.encode_fn,
                stage_d_siblings=self.runtime._cached_stage_d_siblings or None,
            )
            self.repo.save_runtime_state(self.runtime)
            integrity = self.repo.verify_integrity()
            healthy = all(v == 0 for v in integrity.values())
            store = self.runtime.store
            return {
                "status": "ok" if healthy else "degraded",
                "healthy": healthy,
                "engine_mode": "truespan_v41",
                "schema_version": SCHEMA_VERSION,
                "sqlite_path": str(self.sqlite_path),
                "integrity": integrity,
                "consolidation": consol,
                "store_stats": {
                    "spans": len(store.spans),
                    "blocks": len(store.blocks),
                    "active_blocks": sum(1 for b in store.blocks if b.lifecycle == "active"),
                    "sealed_spans": len(store.sealed_span_ids),
                    "noop_spans": len(store.noop_span_ids),
                },
            }

    def health(self) -> dict[str, Any]:
        with self._lock:
            integrity = self.repo.verify_integrity()
            healthy = all(v == 0 for v in integrity.values())
            store = self.runtime.store
            return {
                "status": "ok" if healthy else "degraded",
                "healthy": healthy,
                "engine_mode": "truespan_v41",
                "schema_version": SCHEMA_VERSION,
                "sqlite_path": str(self.sqlite_path),
                "compile_profile": self.default_compile_profile,
                "scope_compile_profiles": dict(self.scope_compile_profiles),
                "spans": len(store.spans),
                "blocks": len(store.blocks),
                "active_blocks": sum(1 for b in store.blocks if b.lifecycle == "active"),
                "integrity": integrity,
            }

    def close(self) -> None:
        with self._lock:
            self.repo.save_runtime_state(self.runtime)
