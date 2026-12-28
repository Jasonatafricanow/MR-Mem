"""Fine-grained physical cascade purge, multi-source SB Support-Delta trimming,
summary contamination guard, and binary zeroing for TrueSpan v4.3.
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections import defaultdict
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

from .engine import SpanAssetRef, StoredSB, TrueSpanReadout, TrueSpanStore
from .runtime_modes import DynamicSessionRuntime
from .security import (
    InvalidRequest,
    contains_secret,
    extract_pii_matches,
    extract_secret_matches,
    match_scope,
)
from .segmenter import Span
from .storage_sqlite import SQLiteTrueSpanRepository
from .store import normalize_happened

_ALNUM_ID_RE = re.compile(r"[a-z0-9]+(?:[._/-][a-z0-9]+)*", re.IGNORECASE)
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]{2,}")

# High-frequency generic framing words excluded from contamination intersection
# so uncontaminated multi-source SBs are never falsely retracted.
_CONTAMINATION_STOPWORDS: frozenset[str] = frozenset(
    {
        # English generic words
        "the",
        "and",
        "for",
        "that",
        "this",
        "with",
        "from",
        "have",
        "has",
        "had",
        "were",
        "was",
        "are",
        "not",
        "but",
        "all",
        "can",
        "will",
        "one",
        "two",
        "out",
        "into",
        "about",
        "after",
        "before",
        "also",
        "then",
        "than",
        "when",
        "what",
        "which",
        "their",
        "there",
        "they",
        "them",
        "been",
        "being",
        "user",
        "assistant",
        "system",
        "note",
        "notes",
        "record",
        "records",
        "update",
        "updated",
        "summary",
        "session",
        "confirm",
        "confirmed",
        "discuss",
        "discussed",
        "project",
        "status",
        "detail",
        "details",
        "info",
        "information",
        # Chinese generic framing words / bigrams
        "用户",
        "助手",
        "我们",
        "他们",
        "她们",
        "这个",
        "那个",
        "这些",
        "那些",
        "一个",
        "一些",
        "已经",
        "正在",
        "可以",
        "需要",
        "应该",
        "必须",
        "可能",
        "没有",
        "不是",
        "就是",
        "还是",
        "或者",
        "因为",
        "所以",
        "但是",
        "如果",
        "虽然",
        "以及",
        "关于",
        "进行",
        "完成",
        "开始",
        "继续",
        "确认",
        "记录",
        "讨论",
        "提到",
        "说明",
        "表示",
        "认为",
        "计划",
        "安排",
        "处理",
        "推进",
        "问题",
        "事项",
        "内容",
        "情况",
        "信息",
        "消息",
        "会话",
        "当前",
        "之前",
        "之后",
        "今天",
        "昨天",
        "明天",
        "刚才",
        "同时",
        "另外",
        "顺便",
        "其他",
        "相关",
        "主要",
        "具体",
        "重要",
        "关键",
        "方面",
        "部分",
        "工作",
        "日常",
        "摘要",
        "片段",
        "引用",
        "原文",
    }
)


def _utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _extract_content_tokens(text: str) -> set[str]:
    """Extract length >= 2 non-stopword content tokens & numeric identifiers."""
    if not text:
        return set()
    tokens: set[str] = set()
    lowered = text.lower()
    for m in _ALNUM_ID_RE.finditer(lowered):
        tok = m.group(0)
        if len(tok) >= 2 and tok not in _CONTAMINATION_STOPWORDS:
            tokens.add(tok)
        if any(sep in tok for sep in (".", "_", "/", "-")):
            for sub in re.split(r"[._/-]+", tok):
                if len(sub) >= 2 and sub not in _CONTAMINATION_STOPWORDS:
                    tokens.add(sub)
    for m in _CJK_RUN_RE.finditer(text):
        run = m.group(0)
        for i in range(len(run) - 1):
            bg = run[i : i + 2]
            if bg not in _CONTAMINATION_STOPWORDS:
                tokens.add(bg)
    return tokens


def is_sb_contaminated(
    sb_text: str,
    removed_texts: Sequence[str],
    surviving_texts: Sequence[str],
    *,
    sb_facets: Sequence[str] = (),
    strict: bool = True,
) -> bool:
    """Detect whether a multi-source SB summary carries information unique to purged spans.

    Returns True if ``sb_text`` (or ``sb_facets``) contains:
    - Any credential secret or PII present in ``removed_texts`` and absent from
      ``surviving_texts``; OR
    - When ``strict=True``, any length >= 2 non-stopword content token or numeric
      identifier appearing in ``removed_texts`` and absent from ``surviving_texts``.
    """
    sb_surface = " ".join([sb_text or "", *(str(f) for f in sb_facets if f)]).strip()
    if not sb_surface:
        return False

    rem_joined = "\n".join(removed_texts)
    surv_joined = "\n".join(surviving_texts)

    # 1. Secret / credential contamination (always checked, even if strict=False)
    rem_secrets = extract_secret_matches(rem_joined) - extract_secret_matches(surv_joined)
    if rem_secrets and (extract_secret_matches(sb_surface) & rem_secrets):
        return True
    if contains_secret(sb_surface) and contains_secret(rem_joined) and not contains_secret(surv_joined):
        return True

    # 2. High-sensitivity PII contamination (always checked)
    rem_pii = extract_pii_matches(rem_joined) - extract_pii_matches(surv_joined)
    if rem_pii and (extract_pii_matches(sb_surface) & rem_pii):
        return True

    if not strict:
        return False

    # 3. Content words & numeric identifiers unique to removed spans
    rem_toks = _extract_content_tokens(rem_joined)
    if not rem_toks:
        return False
    surv_toks = _extract_content_tokens(surv_joined)
    unique_removed_toks = rem_toks - surv_toks
    if not unique_removed_toks:
        return False
    sb_toks = _extract_content_tokens(sb_surface)
    return bool(sb_toks & unique_removed_toks)


def _validate_id_list(raw: Sequence[str] | None, name: str) -> set[str] | None:
    if raw is None:
        return None
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        raise InvalidRequest(f"{name} must be a list of nonempty strings")
    out: set[str] = set()
    for item in raw:
        if not isinstance(item, str) or not item.strip():
            raise InvalidRequest(f"{name} must contain only nonempty strings")
        out.add(item.strip())
    if not out:
        raise InvalidRequest(f"{name} must be a nonempty list when provided")
    return out


def _build_store_from_conn(conn: sqlite3.Connection) -> TrueSpanStore:
    store = TrueSpanStore()
    for r in conn.execute("SELECT * FROM spans ORDER BY span_ord ASC;").fetchall():
        ts_str = str(r["timestamp"])
        tg_bool = (
            bool(int(r["time_given"]) == 1)
            if "time_given" in r.keys()
            else bool(ts_str.strip())
        )
        sp = Span(
            span_id=str(r["span_id"]),
            msg_id=str(r["msg_id"]),
            msg_idx=int(r["msg_idx"]),
            part_idx=int(r["part_idx"]),
            session_id=str(r["session_id"]),
            role=str(r["role"]),
            speaker=str(r["speaker"]),
            timestamp=ts_str if tg_bool else "",
            kind=str(r["kind"]),
            full_text=str(r["full_text"]),
            source_kind=str(r["source_kind"]),
            time_given=tg_bool,
        )
        store.spans.append(sp)
        store.span_by_id[sp.span_id] = sp
        if int(r["is_noop"]) == 1:
            store.noop_span_ids.add(sp.span_id)
        if int(r["is_sealed"]) == 1:
            store.sealed_span_ids.add(sp.span_id)

    for ar in conn.execute(
        "SELECT span_id, asset_ord, sha256, mime_type, uri, page_idx, "
        "bbox_json, t_start_ms, t_end_ms, meta_json, is_sealed "
        "FROM span_assets ORDER BY span_id ASC, asset_ord ASC, sha256 ASC;"
    ).fetchall():
        sid = str(ar["span_id"])
        if sid not in store.span_by_id:
            continue
        store.span_assets.setdefault(sid, []).append(
            SpanAssetRef(
                span_id=sid,
                asset_ord=int(ar["asset_ord"]),
                sha256=str(ar["sha256"]),
                mime_type=str(ar["mime_type"]),
                uri=str(ar["uri"]),
                page_idx=int(ar["page_idx"]) if ar["page_idx"] is not None else None,
                bbox_json=str(ar["bbox_json"]) if ar["bbox_json"] is not None else None,
                t_start_ms=int(ar["t_start_ms"]) if ar["t_start_ms"] is not None else None,
                t_end_ms=int(ar["t_end_ms"]) if ar["t_end_ms"] is not None else None,
                meta_json=str(ar["meta_json"]),
                is_sealed=bool(int(ar["is_sealed"]) == 1 or sid in store.sealed_span_ids),
            )
        )

    binds_by_sb: dict[str, list[str]] = defaultdict(list)
    for r in conn.execute(
        "SELECT global_id, span_id FROM sb_span_bindings ORDER BY global_id, bind_ord ASC;"
    ).fetchall():
        binds_by_sb[str(r["global_id"])].append(str(r["span_id"]))

    facets_by_sb: dict[str, list[str]] = defaultdict(list)
    for r in conn.execute(
        "SELECT global_id, facet_label FROM sb_facets ORDER BY global_id, facet_ord ASC;"
    ).fetchall():
        facets_by_sb[str(r["global_id"])].append(str(r["facet_label"]))

    for r in conn.execute("SELECT * FROM semantic_blocks ORDER BY sb_ord ASC;").fetchall():
        gid = str(r["global_id"])
        hap_val = (
            normalize_happened(r["happened"])
            if "happened" in r.keys() and r["happened"] is not None
            else "unknown"
        )
        sb = StoredSB(
            global_id=gid,
            session_id=str(r["session_id"]),
            spans=binds_by_sb.get(gid, []),
            text=str(r["text"]),
            timestamp=str(r["timestamp"]),
            standing=bool(int(r["standing"]) == 1),
            facets=facets_by_sb.get(gid, []),
            lifecycle=str(r["lifecycle"]),
            occurred_at_hint=str(r["occurred_at_hint"])
            if r["occurred_at_hint"] is not None
            else None,
            compile_profile=str(r["compile_profile"]),
            happened=hap_val,
        )
        store.blocks.append(sb)
        store.block_by_id[gid] = sb

    for r in conn.execute(
        "SELECT src_id, dst_id, edge_kind FROM governance_edges ORDER BY src_id, edge_kind, edge_ord ASC;"
    ).fetchall():
        src = str(r["src_id"])
        dst = str(r["dst_id"])
        ek = str(r["edge_kind"])
        if src not in store.block_by_id or dst not in store.block_by_id:
            continue
        b_src = store.block_by_id[src]
        b_dst = store.block_by_id[dst]
        if ek == "after":
            if dst not in b_src.after:
                b_src.after.append(dst)
            if src not in b_dst.continued_by:
                b_dst.continued_by.append(src)
        elif ek == "updates":
            if dst not in b_src.updates:
                b_src.updates.append(dst)
            if src not in b_dst.updated_by:
                b_dst.updated_by.append(src)
        elif ek == "forgets":
            if dst not in b_src.forgets:
                b_src.forgets.append(dst)
        elif ek == "contradicts":
            store.wire_contradiction(src, dst)
        elif ek == "retracts":
            if dst not in b_src.retracts:
                b_src.retracts.append(dst)
            if src not in b_dst.retracted_by:
                b_dst.retracted_by.append(src)
        elif ek == "settles":
            if dst not in b_src.settles:
                b_src.settles.append(dst)
            if src not in b_dst.settled_by:
                b_dst.settled_by.append(src)
    return store


def _refresh_runtime_from_repo(
    repo: SQLiteTrueSpanRepository,
    runtime: DynamicSessionRuntime,
) -> None:
    """Losslessly reload in-memory TrueSpanStore, frontiers, and Readout vectors after purge."""
    store, stage_d_sibs = repo.load_store()
    v_sp, v_sb = repo.load_precomputed_vectors()

    conn = repo._connect()
    try:
        frontiers = conn.execute("SELECT * FROM session_frontiers;").fetchall()
    finally:
        conn.close()

    runtime.store = store
    runtime._cached_stage_d_siblings = stage_d_sibs
    runtime._session_last_msg_idx = {}
    runtime._rolled_over_by_session = defaultdict(list)
    for fr in frontiers:
        sid = str(fr["session_id"])
        runtime._session_last_msg_idx[sid] = int(fr["last_msg_idx"])
        runtime._rolled_over_by_session[sid] = list(json.loads(fr["rolled_over_ids_json"]))
    runtime._last_consolidated_sb_idx = min(
        runtime._last_consolidated_sb_idx, len(store.blocks)
    )

    if store.spans or store.blocks:
        runtime._readout_cache = TrueSpanReadout(
            store,
            runtime.encode_fn,
            domain=runtime.domain,
            compile_profile=runtime.compile_profile,
            precomputed_v_spans=v_sp,
            precomputed_v_sbs=v_sb,
        )
        runtime._readout_sig = (
            len(store.blocks),
            len(store.spans),
            sum(len(b.spans) for b in store.blocks),
            len(store.sealed_span_ids),
            len(store.noop_span_ids),
            sum(
                len(b.facets)
                + len(b.after)
                + len(b.updates)
                + len(b.contradicts)
                + len(b.settles)
                + len(b.retracts)
                for b in store.blocks
            ),
        )
    else:
        runtime._readout_cache = None
        runtime._readout_sig = None


def purge_truespan_store(
    repo: SQLiteTrueSpanRepository,
    runtime: DynamicSessionRuntime,
    *,
    user_id: str,
    scope: str | None = None,
    session_id: str | None = None,
    msg_ids: Sequence[str] | None = None,
    span_ids: Sequence[str] | None = None,
    strict_retract_contaminated_sb: bool = True,
    tenant_isolation: str = "shared",
) -> dict[str, Any]:
    """Execute physical cascading deletion with Support-Delta & Contamination Guard.

    Supports three granularities:
    1. Whole-tenant / whole-scope: ``user_id`` (+ optional ``scope``)
    2. Whole-session: ``user_id`` + ``session_id``
    3. Message / span fine-grained: ``user_id`` + ``msg_ids`` and/or ``span_ids``
    """
    if not isinstance(user_id, str) or not user_id.strip():
        raise InvalidRequest("user_id must be a nonempty string")
    uid = user_id.strip()

    if scope is not None:
        if not isinstance(scope, str) or not scope.strip():
            raise InvalidRequest("scope must be a nonempty string when provided")
        scope = scope.strip()

    if session_id is not None:
        if not isinstance(session_id, str) or not session_id.strip():
            raise InvalidRequest("session_id must be a nonempty string when provided")
        session_id = session_id.strip()

    msg_id_set = _validate_id_list(msg_ids, "msg_ids")
    span_id_set = _validate_id_list(span_ids, "span_ids")

    is_fine_grained = msg_id_set is not None or span_id_set is not None
    is_whole_tenant = scope is None and session_id is None and not is_fine_grained
    is_whole_session = session_id is not None and not is_fine_grained

    purged_spans_count = 0
    purged_sbs_count = 0
    trimmed_sbs_count = 0
    purged_span_assets_count = 0
    orphaned_asset_sha256s: list[str] = []
    remaining_spans = 0
    remaining_sbs = 0

    with repo.write_transaction() as conn:
        scope_index = repo.read_scope_index(conn)
        span_rows = conn.execute(
            "SELECT span_id, span_ord, msg_id, session_id, full_text, window_id "
            "FROM spans ORDER BY span_ord ASC;"
        ).fetchall()
        sb_rows = conn.execute(
            "SELECT global_id, sb_ord, session_id, text, created_window_id, last_extended_window_id "
            "FROM semantic_blocks ORDER BY sb_ord ASC;"
        ).fetchall()

        has_scope_ownership = bool(scope_index)

        def _span_owned_by_user(sid: str) -> bool:
            if tenant_isolation == "per_user":
                return True
            if not has_scope_ownership:
                return True
            meta = scope_index.get(sid)
            if meta is None:
                return False
            return meta.get("u") == uid

        span_text_by_id: dict[str, str] = {str(r["span_id"]): str(r["full_text"]) for r in span_rows}
        span_window_by_id: dict[str, str | None] = {
            str(r["span_id"]): (str(r["window_id"]) if r["window_id"] is not None else None)
            for r in span_rows
        }

        target_span_ids: set[str] = set()
        for r in span_rows:
            sid = str(r["span_id"])
            if not _span_owned_by_user(sid):
                continue
            if scope is not None:
                rec_scope = (scope_index.get(sid) or {}).get("sc", "")
                if not match_scope(rec_scope, (scope,)):
                    continue
            if session_id is not None and str(r["session_id"]) != session_id:
                continue
            if is_fine_grained:
                hit_msg = msg_id_set is not None and str(r["msg_id"]) in msg_id_set
                hit_sp = span_id_set is not None and sid in span_id_set
                if not (hit_msg or hit_sp):
                    continue
            target_span_ids.add(sid)

        binds_by_sb: dict[str, list[str]] = defaultdict(list)
        for br in conn.execute(
            "SELECT global_id, span_id FROM sb_span_bindings ORDER BY global_id, bind_ord ASC;"
        ).fetchall():
            binds_by_sb[str(br["global_id"])].append(str(br["span_id"]))

        facets_by_sb: dict[str, list[str]] = defaultdict(list)
        for fr in conn.execute(
            "SELECT global_id, facet_label FROM sb_facets ORDER BY global_id, facet_ord ASC;"
        ).fetchall():
            facets_by_sb[str(fr["global_id"])].append(str(fr["facet_label"]))

        sb_text_by_id: dict[str, str] = {str(r["global_id"]): str(r["text"]) for r in sb_rows}
        sb_windows: dict[str, tuple[str | None, str | None]] = {
            str(r["global_id"]): (
                str(r["created_window_id"]) if r["created_window_id"] is not None else None,
                str(r["last_extended_window_id"])
                if r["last_extended_window_id"] is not None
                else None,
            )
            for r in sb_rows
        }

        purged_sb_ids: set[str] = set()
        trimmed_sb_surviving: dict[str, list[str]] = {}

        if target_span_ids:
            for r in sb_rows:
                gid = str(r["global_id"])
                bound = binds_by_sb.get(gid, [])
                removed = [s for s in bound if s in target_span_ids]
                if not removed:
                    continue
                surviving = [s for s in bound if s not in target_span_ids]
                if not surviving:
                    purged_sb_ids.add(gid)
                else:
                    removed_texts = [span_text_by_id[s] for s in removed if s in span_text_by_id]
                    surviving_texts = [
                        span_text_by_id[s] for s in surviving if s in span_text_by_id
                    ]
                    if is_sb_contaminated(
                        sb_text_by_id.get(gid, ""),
                        removed_texts,
                        surviving_texts,
                        sb_facets=facets_by_sb.get(gid, ()),
                        strict=bool(strict_retract_contaminated_sb),
                    ):
                        purged_sb_ids.add(gid)
                    else:
                        trimmed_sb_surviving[gid] = surviving

        # Whole-tenant purge on a single-user DB also removes any 0-binding orphan SBs
        other_user_spans_exist = any(
            not _span_owned_by_user(str(r["span_id"])) for r in span_rows
        )
        if is_whole_tenant and not other_user_spans_exist:
            for r in sb_rows:
                gid = str(r["global_id"])
                if gid not in purged_sb_ids and gid not in trimmed_sb_surviving:
                    purged_sb_ids.add(gid)

        if not target_span_ids and not purged_sb_ids:
            remaining_spans = len(span_rows)
            remaining_sbs = len(sb_rows)
        else:
            # 1. Identify all affected windows
            affected_window_ids: set[str] = set()
            for sid in target_span_ids:
                wid = span_window_by_id.get(sid)
                if wid:
                    affected_window_ids.add(wid)
            for gid in purged_sb_ids:
                c_wid, e_wid = sb_windows.get(gid, (None, None))
                if c_wid:
                    affected_window_ids.add(c_wid)
                if e_wid:
                    affected_window_ids.add(e_wid)
            for wr in conn.execute(
                "SELECT window_id, touched_sb_ids_json, noop_span_ids_json FROM window_commits;"
            ).fetchall():
                wid = str(wr["window_id"])
                try:
                    t_ids = set(json.loads(str(wr["touched_sb_ids_json"])))
                except json.JSONDecodeError:
                    t_ids = set()
                try:
                    n_ids = set(json.loads(str(wr["noop_span_ids_json"])))
                except json.JSONDecodeError:
                    n_ids = set()
                if (t_ids & purged_sb_ids) or (n_ids & target_span_ids):
                    affected_window_ids.add(wid)

            # 2. Delete purged semantic_blocks and their dependent rows & vectors
            if purged_sb_ids:
                sb_list = sorted(purged_sb_ids)
                qmarks = ",".join("?" for _ in sb_list)
                conn.execute(
                    f"DELETE FROM embed_vectors WHERE entity_kind = 'sb' AND entity_id IN ({qmarks});",
                    sb_list,
                )
                conn.execute(
                    f"DELETE FROM sb_span_bindings WHERE global_id IN ({qmarks});",
                    sb_list,
                )
                conn.execute(
                    f"DELETE FROM sb_facets WHERE global_id IN ({qmarks});",
                    sb_list,
                )
                conn.execute(
                    f"DELETE FROM governance_edges WHERE src_id IN ({qmarks}) OR dst_id IN ({qmarks});",
                    sb_list + sb_list,
                )
                conn.execute(
                    f"DELETE FROM semantic_blocks WHERE global_id IN ({qmarks});",
                    sb_list,
                )

            # 3. Delete target spans, their bindings, assets, and vectors
            affected_asset_sha256s: set[str] = set()
            if target_span_ids:
                sp_list = sorted(target_span_ids)
                qmarks = ",".join("?" for _ in sp_list)
                asset_rows = conn.execute(
                    f"SELECT sha256 FROM span_assets WHERE span_id IN ({qmarks});",
                    sp_list,
                ).fetchall()
                purged_span_assets_count = len(asset_rows)
                affected_asset_sha256s = {str(r["sha256"]) for r in asset_rows}
                conn.execute(
                    f"DELETE FROM span_assets WHERE span_id IN ({qmarks});",
                    sp_list,
                )
                conn.execute(
                    f"DELETE FROM sb_span_bindings WHERE span_id IN ({qmarks});",
                    sp_list,
                )
                conn.execute(
                    f"DELETE FROM embed_vectors WHERE entity_kind = 'span' AND entity_id IN ({qmarks});",
                    sp_list,
                )
                conn.execute(
                    f"DELETE FROM spans WHERE span_id IN ({qmarks});",
                    sp_list,
                )

            # 4. Re-index bind_ord on trimmed multi-source SBs
            for gid, surviving_sids in trimmed_sb_surviving.items():
                for new_ord, sid in enumerate(surviving_sids):
                    conn.execute(
                        "UPDATE sb_span_bindings SET bind_ord = ? "
                        "WHERE global_id = ? AND span_id = ?;",
                        (new_ord, gid, sid),
                    )

            # 5. Scrub/remove affected window_commits rows (preserving FK integrity)
            for wid in sorted(affected_window_ids):
                rem_sp_cnt = int(
                    conn.execute(
                        "SELECT COUNT(*) AS c FROM spans WHERE window_id = ?;",
                        (wid,),
                    ).fetchone()["c"]
                )
                if rem_sp_cnt == 0:
                    conn.execute(
                        "UPDATE semantic_blocks SET created_window_id = NULL "
                        "WHERE created_window_id = ?;",
                        (wid,),
                    )
                    conn.execute(
                        "UPDATE semantic_blocks SET last_extended_window_id = NULL "
                        "WHERE last_extended_window_id = ?;",
                        (wid,),
                    )
                    conn.execute("DELETE FROM window_commits WHERE window_id = ?;", (wid,))
                else:
                    wr = conn.execute(
                        "SELECT touched_sb_ids_json, noop_span_ids_json "
                        "FROM window_commits WHERE window_id = ?;",
                        (wid,),
                    ).fetchone()
                    if wr is not None:
                        try:
                            old_touched = json.loads(str(wr["touched_sb_ids_json"]))
                        except json.JSONDecodeError:
                            old_touched = []
                        try:
                            old_noops = json.loads(str(wr["noop_span_ids_json"]))
                        except json.JSONDecodeError:
                            old_noops = []
                        new_touched = [x for x in old_touched if x not in purged_sb_ids]
                        new_noops = [x for x in old_noops if x not in target_span_ids]
                        conn.execute(
                            "UPDATE window_commits "
                            "SET raw_compiler_response = '', span_count = ?, "
                            "touched_sb_ids_json = ?, noop_span_ids_json = ? "
                            "WHERE window_id = ?;",
                            (
                                rem_sp_cnt,
                                json.dumps(new_touched, ensure_ascii=False),
                                json.dumps(new_noops, ensure_ascii=False),
                                wid,
                            ),
                        )

            # Also clear any remaining stale snapshot window_commits if DB is now completely empty
            rem_sp_rows = conn.execute(
                "SELECT span_id, session_id FROM spans ORDER BY span_ord ASC;"
            ).fetchall()
            rem_sb_rows = conn.execute(
                "SELECT global_id, session_id FROM semantic_blocks ORDER BY sb_ord ASC;"
            ).fetchall()
            remaining_spans = len(rem_sp_rows)
            remaining_sbs = len(rem_sb_rows)

            if remaining_spans == 0 and remaining_sbs == 0:
                conn.execute("DELETE FROM window_commits;")

            # 6. Contiguously re-index span_ord, sb_ord, and embed_vectors.entity_ord
            for new_ord, r in enumerate(rem_sp_rows):
                sid = str(r["span_id"])
                conn.execute(
                    "UPDATE spans SET span_ord = ? WHERE span_id = ?;",
                    (new_ord, sid),
                )
                conn.execute(
                    "UPDATE embed_vectors SET entity_ord = ? "
                    "WHERE entity_kind = 'span' AND entity_id = ?;",
                    (new_ord, sid),
                )
            for new_ord, r in enumerate(rem_sb_rows):
                gid = str(r["global_id"])
                conn.execute(
                    "UPDATE semantic_blocks SET sb_ord = ? WHERE global_id = ?;",
                    (new_ord, gid),
                )
                conn.execute(
                    "UPDATE embed_vectors SET entity_ord = ? "
                    "WHERE entity_kind = 'sb' AND entity_id = ?;",
                    (new_ord, gid),
                )

            # Remove any stale orphan vectors
            conn.execute(
                "DELETE FROM embed_vectors "
                "WHERE entity_kind = 'span' AND entity_id NOT IN (SELECT span_id FROM spans);"
            )
            conn.execute(
                "DELETE FROM embed_vectors "
                "WHERE entity_kind = 'sb' AND entity_id NOT IN (SELECT global_id FROM semantic_blocks);"
            )

            # 7. Clean session_frontiers JSON lists
            live_sessions = {str(r["session_id"]) for r in rem_sp_rows} | {
                str(r["session_id"]) for r in rem_sb_rows
            }
            now = _utc_now_iso()
            for fr in conn.execute(
                "SELECT session_id, open_frontier_ids_json, rolled_over_ids_json, pending_span_ids_json "
                "FROM session_frontiers;"
            ).fetchall():
                fsid = str(fr["session_id"])
                if fsid not in live_sessions:
                    conn.execute("DELETE FROM session_frontiers WHERE session_id = ?;", (fsid,))
                    continue
                open_ids = [
                    x for x in json.loads(str(fr["open_frontier_ids_json"])) if x not in purged_sb_ids
                ]
                rolled_ids = [
                    x for x in json.loads(str(fr["rolled_over_ids_json"])) if x not in purged_sb_ids
                ]
                pend_ids = [
                    x
                    for x in json.loads(str(fr["pending_span_ids_json"]))
                    if x not in target_span_ids
                ]
                conn.execute(
                    "UPDATE session_frontiers "
                    "SET open_frontier_ids_json = ?, rolled_over_ids_json = ?, "
                    "pending_span_ids_json = ?, updated_at = ? "
                    "WHERE session_id = ?;",
                    (
                        json.dumps(open_ids, ensure_ascii=False),
                        json.dumps(rolled_ids, ensure_ascii=False),
                        json.dumps(pend_ids, ensure_ascii=False),
                        now,
                        fsid,
                    ),
                )

            # 8. Update scope index in schema_meta
            if has_scope_ownership:
                for sid in target_span_ids:
                    scope_index.pop(sid, None)
                repo.write_scope_index(conn, scope_index)

            # 9. Recompute sealed/noop flags + token_df + corpus_mean_f32
            surviving_store = _build_store_from_conn(conn)
            surviving_store._recompute_sealed_spans()
            for sp in surviving_store.spans:
                conn.execute(
                    "UPDATE spans SET is_noop = ?, is_sealed = ? WHERE span_id = ?;",
                    (
                        1 if sp.span_id in surviving_store.noop_span_ids else 0,
                        1 if sp.span_id in surviving_store.sealed_span_ids else 0,
                        sp.span_id,
                    ),
                )
            conn.execute(
                "UPDATE span_assets SET is_sealed = (SELECT is_sealed FROM spans WHERE spans.span_id = span_assets.span_id);"
            )
            if affected_asset_sha256s:
                sha_list = sorted(affected_asset_sha256s)
                sha_qm = ",".join("?" for _ in sha_list)
                still_active = {
                    str(r["sha256"])
                    for r in conn.execute(
                        f"SELECT DISTINCT sha256 FROM span_assets WHERE is_sealed = 0 AND sha256 IN ({sha_qm});",
                        sha_list,
                    ).fetchall()
                }
                orphaned_asset_sha256s = sorted(affected_asset_sha256s - still_active)
            repo.recompute_corpus_stats(conn, surviving_store)

            purged_spans_count = len(target_span_ids)
            purged_sbs_count = len(purged_sb_ids)
            trimmed_sbs_count = len(trimmed_sb_surviving)

    # 10. Binary zeroing & WAL truncation (+ VACUUM on whole-tenant / whole-session purge)
    if purged_spans_count > 0 or purged_sbs_count > 0:
        repo.checkpoint_truncate(vacuum=(is_whole_tenant or is_whole_session))
        _refresh_runtime_from_repo(repo, runtime)
        repo.verify_integrity()

    return {
        "status": "ok",
        "user_id": uid,
        "purged_spans": purged_spans_count,
        "purged_sbs": purged_sbs_count,
        "trimmed_sbs": trimmed_sbs_count,
        "purged_span_assets": purged_span_assets_count,
        "orphaned_asset_sha256s": orphaned_asset_sha256s,
    }
