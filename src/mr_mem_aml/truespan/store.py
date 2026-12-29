"""Canonical in-memory TrueSpan graph store (`StoredSB`, `TrueSpanStore`, `SpanAssetRef`) and pure text/snapshot helpers.

Strict L1 purity invariants: zero ``numpy`` imports, zero BM25 imports, zero locks.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from dataclasses import replace as dc_replace
from typing import TYPE_CHECKING, Any

from .segmenter import Span

if TYPE_CHECKING:
    from .contract import CompiledSB

_FORBIDDEN_ASSET_BINARY_KEYS = frozenset(
    {"data", "bytes", "raw_bytes", "blob", "base64", "content_b64", "content_base64"}
)

VALID_HAPPENED_STATES: tuple[str, ...] = ("past", "open", "unknown")


def normalize_happened(raw: Any) -> str:
    """Normalize memory-side terminator state to ``'past' | 'open' | 'unknown'``."""
    s = str(raw or "").strip().lower()
    return s if s in VALID_HAPPENED_STATES else "unknown"


_FORGET_ECHO_RE = re.compile(
    r"(?:\b(?:forgot|forgotten|erased|deleted|removed|retracted)\b"
    r"|已封存|已遗忘|已忘掉|已抹除|已抹掉|已删除|已作废|不再记住)",
    re.IGNORECASE,
)

_GLOBAL_WIPE_FORGET_RE = re.compile(
    r"(?:\b(?:forget|erase|delete|wipe|clear|remove)\s+"
    r"(?:everything\s+about\s+me|all(?:\s+of)?(?:\s+my)?\s+(?:persona|profile|preferences|memories|details|info|information|history|data)"
    r"|my\s+(?:entire|whole|full)\s+(?:persona|profile|history|memory))\b"
    r"|(?:全部|所有|整个|彻底清空)(?:人设|档案|偏好|记忆|信息))",
    re.IGNORECASE,
)


def _is_global_wipe_forget(sb_text: str, user_texts: Sequence[str]) -> bool:
    """Return True only when a forget directive explicitly asks to wipe an entire profile/persona."""
    if _GLOBAL_WIPE_FORGET_RE.search(sb_text or ""):
        return True
    return any(_GLOBAL_WIPE_FORGET_RE.search(t or "") for t in user_texts)


@dataclass
class SpanAssetRef:
    span_id: str
    sha256: str
    asset_ord: int = 0
    mime_type: str = ""
    uri: str = ""
    page_idx: int | None = None
    bbox_json: str | None = None
    t_start_ms: int | None = None
    t_end_ms: int | None = None
    meta_json: str = "{}"
    is_sealed: bool = False

    def to_dict(self, *, abstract_only: bool = False) -> dict[str, Any]:
        if abstract_only:
            return {
                "sha256": self.sha256,
                "mime_type": self.mime_type,
            }
        return {
            "span_id": self.span_id,
            "asset_ord": self.asset_ord,
            "sha256": self.sha256,
            "mime_type": self.mime_type,
            "uri": self.uri,
            "page_idx": self.page_idx,
            "bbox_json": self.bbox_json,
            "t_start_ms": self.t_start_ms,
            "t_end_ms": self.t_end_ms,
            "meta_json": self.meta_json,
        }


def normalize_span_asset(
    span_id: str,
    raw: SpanAssetRef | Mapping[str, Any],
    *,
    default_ord: int = 0,
    is_sealed: bool = False,
) -> SpanAssetRef:
    """Validate and normalize a zero-binary multimodal asset reference for `span_assets`."""
    if isinstance(raw, SpanAssetRef):
        return SpanAssetRef(
            span_id=span_id,
            sha256=raw.sha256.strip(),
            asset_ord=int(raw.asset_ord),
            mime_type=str(raw.mime_type or ""),
            uri=str(raw.uri or ""),
            page_idx=int(raw.page_idx) if raw.page_idx is not None else None,
            bbox_json=raw.bbox_json,
            t_start_ms=int(raw.t_start_ms) if raw.t_start_ms is not None else None,
            t_end_ms=int(raw.t_end_ms) if raw.t_end_ms is not None else None,
            meta_json=str(raw.meta_json or "{}"),
            is_sealed=bool(is_sealed or raw.is_sealed),
        )
    if not isinstance(raw, Mapping):
        raise ValueError("attachment entry must be an object")
    for k, v in raw.items():
        if str(k).lower() in _FORBIDDEN_ASSET_BINARY_KEYS or isinstance(v, (bytes, bytearray)):
            raise ValueError(
                f"binary payload field {k!r} is forbidden in span_assets (zero-binary contract)"
            )
    sha = str(raw.get("sha256") or "").strip()
    if not sha:
        raise ValueError("attachment requires nonempty 'sha256'")
    raw_ord = raw.get("asset_ord", default_ord)
    asset_ord = int(raw_ord)
    mime_type = str(raw.get("mime_type") or "").strip()
    uri = str(raw.get("uri") or "").strip()
    page_idx = int(raw["page_idx"]) if raw.get("page_idx") is not None else None
    t_start_ms = int(raw["t_start_ms"]) if raw.get("t_start_ms") is not None else None
    t_end_ms = int(raw["t_end_ms"]) if raw.get("t_end_ms") is not None else None

    bbox_json: str | None = None
    if raw.get("bbox_json") is not None:
        bbox_json = str(raw["bbox_json"])
    elif raw.get("bbox") is not None:
        bbox = raw["bbox"]
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            raise ValueError("attachment 'bbox' must be a 4-element normalized list [x0, y0, x1, y1]")
        bbox_json = json.dumps([float(x) for x in bbox], separators=(",", ":"))

    if raw.get("meta_json") is not None:
        meta_json = str(raw["meta_json"])
    elif raw.get("meta") is not None:
        meta_json = json.dumps(raw["meta"], ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    else:
        meta_json = "{}"

    return SpanAssetRef(
        span_id=span_id,
        sha256=sha,
        asset_ord=asset_ord,
        mime_type=mime_type,
        uri=uri,
        page_idx=page_idx,
        bbox_json=bbox_json,
        t_start_ms=t_start_ms,
        t_end_ms=t_end_ms,
        meta_json=meta_json,
        is_sealed=bool(is_sealed),
    )


@dataclass
class StoredSB:
    global_id: str
    session_id: str
    spans: list[str]
    text: str
    timestamp: str = ""
    standing: bool = False
    facets: list[str] = field(default_factory=list)
    lifecycle: str = "active"  # "active" | "archived"
    after: list[str] = field(default_factory=list)
    updates: list[str] = field(default_factory=list)
    forgets: list[str] = field(default_factory=list)
    updated_by: list[str] = field(default_factory=list)
    continued_by: list[str] = field(default_factory=list)
    occurred_at_hint: str | None = None
    compile_profile: str = "companion"
    contradicts: list[str] = field(default_factory=list)
    contradicted_by: list[str] = field(default_factory=list)
    happened: str = "unknown"  # Memory-side terminator: "past" | "open" | "unknown"
    settles: list[str] = field(default_factory=list)
    settled_by: list[str] = field(default_factory=list)
    retracts: list[str] = field(default_factory=list)
    retracted_by: list[str] = field(default_factory=list)


def format_span_text(sp: Span) -> str:
    """Format a span into its canonical index/display line."""
    ts = sp.timestamp if getattr(sp, "time_given", True) else ""
    return (f"[{ts}] " if ts else "") + f"{sp.speaker}: {sp.full_text}"


def format_sb_display_text(b: StoredSB) -> str:
    """Format a stored SB with timestamp / occurred_at_hint prefix for legacy display."""
    if b.occurred_at_hint:
        ts_tag = (
            f"[{b.timestamp} | occurred: {b.occurred_at_hint}] "
            if b.timestamp
            else f"[occurred: {b.occurred_at_hint}] "
        )
        return ts_tag + b.text
    return (f"[{b.timestamp}] " if b.timestamp else "") + b.text


def format_sb_index_text(b: StoredSB) -> str:
    """Format a stored SB into its canonical vector/BM25 index string."""
    return b.text + (f" [{' '.join(b.facets)}]" if b.facets else "")


def format_bitemporal_text(text: str, timestamp: str, occurred_at_hint: str | None) -> str:
    """Explicitly surface dual-timeline `[timestamp | occurred: occurred_at_hint]` per LCE_FROZEN.md §4."""
    if not occurred_at_hint:
        return text
    tag = (
        f"[{timestamp} | occurred: {occurred_at_hint}]"
        if timestamp
        else f"[occurred: {occurred_at_hint}]"
    )
    if text.startswith(tag):
        return text
    return f"{tag} {text}"


class TrueSpanStore:
    """Causal multi-window single-layer TrueSpan memory store with `forgets` tombstoning, `contradicts` dual-alive edges, `NOOP` masking & `Surface-3` facets."""

    def __init__(self) -> None:
        self.spans: list[Span] = []
        self.span_by_id: dict[str, Span] = {}
        self.blocks: list[StoredSB] = []
        self.block_by_id: dict[str, StoredSB] = {}
        self.sealed_span_ids: set[str] = set()
        self.noop_span_ids: set[str] = set()
        self.span_assets: dict[str, list[SpanAssetRef]] = {}
        self.max_allocated_sb_num: int = 0

    @staticmethod
    def _span_key(sid: str) -> tuple[int, int]:
        m, p = sid[1:].split(".")
        return int(m), int(p)

    def active_facets(self) -> list[str]:
        seen: list[str] = []
        for b in self.blocks:
            if b.lifecycle == "active":
                for fc in b.facets:
                    if fc not in seen:
                        seen.append(fc)
        return seen

    def wire_contradiction(self, src_id: str, dst_id: str) -> bool:
        """Symmetrically wire an unresolved dual-alive contradiction edge without folding either block into `updated_by`."""
        if src_id == dst_id or src_id not in self.block_by_id or dst_id not in self.block_by_id:
            return False
        b_src = self.block_by_id[src_id]
        b_dst = self.block_by_id[dst_id]
        if (
            dst_id in b_src.updates
            or src_id in b_dst.updates
            or dst_id in b_src.retracts
            or src_id in b_dst.retracts
        ):
            return False
        added = False
        if dst_id not in b_src.contradicts:
            b_src.contradicts.append(dst_id)
            added = True
        if src_id not in b_dst.contradicted_by:
            b_dst.contradicted_by.append(src_id)
            added = True
        return added

    def _is_protected_multi_attr_standing(self, target: StoredSB, forget_sb: StoredSB) -> bool:
        """Protect multi-attribute `standing=True` persona/profile SBs from wholesale archival by narrow forgets."""
        if (
            target.global_id == forget_sb.global_id
            or not target.standing
            or target.lifecycle != "active"
            or target.forgets
        ):
            return False
        target_user_spans = [
            self.span_by_id[sid]
            for sid in target.spans
            if sid in self.span_by_id and self.span_by_id[sid].role != "assistant"
        ]
        target_user_chars = sum(len(sp.full_text) for sp in target_user_spans)
        is_multi_attr = (len(target_user_spans) >= 2 and target_user_chars >= 240) or (
            target_user_chars >= 400 and target_user_chars >= 4 * max(len(forget_sb.text), 1)
        )
        if not is_multi_attr:
            return False
        f_user_texts = [
            self.span_by_id[sid].full_text
            for sid in forget_sb.spans
            if sid in self.span_by_id and self.span_by_id[sid].role != "assistant"
        ]
        return not _is_global_wipe_forget(forget_sb.text, f_user_texts)

    def _next_global_id(self) -> str:
        """Allocate a strictly monotonic collision-free ``N<k>`` ID even after dedup/purge gaps."""
        max_n = max(len(self.blocks), int(getattr(self, "max_allocated_sb_num", 0) or 0))
        for gid in self.block_by_id:
            if gid.startswith("N") and gid[1:].isdigit():
                n = int(gid[1:])
                if n > max_n:
                    max_n = n
        nxt = max_n + 1
        while f"N{nxt}" in self.block_by_id:
            nxt += 1
        self.max_allocated_sb_num = nxt
        return f"N{nxt}"

    def ingest_window(
        self,
        window_spans: Sequence[Span],
        compiled_blocks: Sequence[CompiledSB],
        noop_span_ids: Sequence[str] = (),
        *,
        compile_profile: str = "companion",
        max_cumulative_spans: int | None = None,
        span_assets: Mapping[str, Sequence[SpanAssetRef | Mapping[str, Any]]] | None = None,
    ) -> list[str]:
        for sp in window_spans:
            if sp.span_id not in self.span_by_id:
                self.spans.append(sp)
                self.span_by_id[sp.span_id] = sp
        if span_assets:
            for sid, raw_list in span_assets.items():
                if sid not in self.span_by_id or not raw_list:
                    continue
                bucket = self.span_assets.setdefault(sid, [])
                existing_keys = {(a.sha256, a.asset_ord) for a in bucket}
                for idx, raw_a in enumerate(raw_list):
                    ref = normalize_span_asset(sid, raw_a, default_ord=idx)
                    if (ref.sha256, ref.asset_ord) not in existing_keys:
                        bucket.append(ref)
                        existing_keys.add((ref.sha256, ref.asset_ord))
                bucket.sort(key=lambda a: (a.asset_ord, a.sha256))
        if noop_span_ids:
            self.noop_span_ids.update(noop_span_ids)

        local_to_global: dict[str, str] = {}
        touched_ids: list[str] = []

        def resolve_ref(ref: str) -> str | None:
            r = ref.strip().upper()
            if r in local_to_global:
                return local_to_global[r]
            if r in self.block_by_id:
                return r
            return None

        span_idx_by_id = {sp.span_id: i for i, sp in enumerate(self.spans)}

        def _mark_pasted_spans(pasted_ids: Sequence[str]) -> None:
            for psid in pasted_ids:
                sp_cur = self.span_by_id.get(psid)
                if sp_cur is None or sp_cur.source_kind == "pasted_external":
                    continue
                updated_sp = dc_replace(sp_cur, source_kind="pasted_external")
                self.span_by_id[psid] = updated_sp
                sp_pos = span_idx_by_id.get(psid)
                if sp_pos is not None:
                    self.spans[sp_pos] = updated_sp

        for cb in compiled_blocks:
            cb_pasted = list(getattr(cb, "pasted", ()) or ())
            if cb_pasted:
                _mark_pasted_spans(cb_pasted)
            cb_occ = getattr(cb, "occurred_at_hint", None)
            cb_contra = list(getattr(cb, "contradicts", ()) or ())
            cb_happened = normalize_happened(getattr(cb, "happened", "unknown"))
            cb_settles = list(getattr(cb, "settles", ()) or ())
            cb_retracts = list(getattr(cb, "retracts", ()) or ())
            if cb.op == "extend" and cb.id in self.block_by_id:
                existing = self.block_by_id[cb.id]
                # Enforce 100% Append-Only Immutable SBs: never overwrite existing.text or existing.spans in-place.
                # Fork a fresh immutable SB chained via `after = [existing.global_id]` (or archive if `forgets`).
                delta_spans = sorted(
                    set(cb.spans) - set(existing.spans), key=self._span_key
                ) or list(cb.spans)
                gid = self._next_global_id()
                local_to_global[cb.id] = gid
                ts = next(
                    (
                        self.span_by_id[s].timestamp
                        for s in delta_spans
                        if s in self.span_by_id
                        and getattr(self.span_by_id[s], "time_given", True)
                        and self.span_by_id[s].timestamp
                    ),
                    existing.timestamp,
                )
                self_forget_ext = any(r.strip().upper() == "SELF" for r in cb.forgets)
                g_forgets_ext = [
                    x
                    for r in cb.forgets
                    if r.strip().upper() != "SELF" and (x := resolve_ref(r)) is not None
                ]
                if cb.forgets:
                    if existing.global_id not in g_forgets_ext:
                        g_forgets_ext.insert(0, existing.global_id)
                g_updates = list(
                    dict.fromkeys(
                        x for r in cb.updates if (x := resolve_ref(r)) is not None and x != gid
                    )
                )
                g_settles = list(
                    dict.fromkeys(
                        x for r in cb_settles if (x := resolve_ref(r)) is not None and x != gid
                    )
                )
                g_retracts = list(
                    dict.fromkeys(
                        x for r in cb_retracts if (x := resolve_ref(r)) is not None and x != gid
                    )
                )
                g_contra = list(
                    dict.fromkeys(
                        x
                        for r in cb_contra
                        if (x := resolve_ref(r)) is not None
                        and x != gid
                        and x not in g_updates
                        and x not in g_retracts
                        and not self.block_by_id[x].contradicts
                    )
                )[:2]
                g_after_base = (
                    []
                    if (
                        cb.forgets
                        or existing.global_id in g_updates
                        or existing.global_id in g_contra
                        or existing.global_id in g_settles
                        or existing.global_id in g_retracts
                    )
                    else [existing.global_id]
                )
                g_after = g_after_base + [
                    x
                    for r in cb.after
                    if (x := resolve_ref(r)) is not None
                    and x != existing.global_id
                    and x != gid
                    and x not in g_updates
                ]
                lifecycle_ext = "archived" if (g_forgets_ext or self_forget_ext) else "active"
                sb_fork = StoredSB(
                    global_id=gid,
                    session_id=existing.session_id,
                    spans=delta_spans,
                    text=cb.text,
                    timestamp=ts,
                    standing=cb.standing,
                    facets=list(dict.fromkeys(list(cb.facets) or list(existing.facets)))[:2],
                    lifecycle=lifecycle_ext,
                    after=g_after,
                    updates=g_updates,
                    forgets=g_forgets_ext + ([gid] if self_forget_ext else []),
                    occurred_at_hint=cb_occ,
                    compile_profile=compile_profile or existing.compile_profile,
                    contradicts=g_contra,
                    happened=cb_happened,
                    settles=g_settles,
                    retracts=g_retracts,
                )
                self.blocks.append(sb_fork)
                self.block_by_id[gid] = sb_fork
                touched_ids.append(gid)
                for aid in g_after:
                    if gid not in self.block_by_id[aid].continued_by:
                        self.block_by_id[aid].continued_by.append(gid)
                for uid in g_updates:
                    if gid not in self.block_by_id[uid].updated_by:
                        self.block_by_id[uid].updated_by.append(gid)
                for cid in g_contra:
                    if gid not in self.block_by_id[cid].contradicted_by:
                        self.block_by_id[cid].contradicted_by.append(gid)
                for sid_st in g_settles:
                    if gid not in self.block_by_id[sid_st].settled_by:
                        self.block_by_id[sid_st].settled_by.append(gid)
                for rid in g_retracts:
                    if gid not in self.block_by_id[rid].retracted_by:
                        self.block_by_id[rid].retracted_by.append(gid)
                for fid in g_forgets_ext:
                    target_ext = self.block_by_id[fid]
                    if not self._is_protected_multi_attr_standing(target_ext, sb_fork):
                        target_ext.lifecycle = "archived"
                continue

            gid = self._next_global_id()
            local_to_global[cb.id] = gid
            ts = next(
                (
                    self.span_by_id[s].timestamp
                    for s in cb.spans
                    if s in self.span_by_id
                    and getattr(self.span_by_id[s], "time_given", True)
                    and self.span_by_id[s].timestamp
                ),
                "",
            )

            g_after = list(
                dict.fromkeys(
                    x for r in cb.after if (x := resolve_ref(r)) is not None and x != gid
                )
            )
            g_updates = list(
                dict.fromkeys(
                    x for r in cb.updates if (x := resolve_ref(r)) is not None and x != gid
                )
            )
            g_settles = list(
                dict.fromkeys(
                    x for r in cb_settles if (x := resolve_ref(r)) is not None and x != gid
                )
            )
            g_retracts = list(
                dict.fromkeys(
                    x for r in cb_retracts if (x := resolve_ref(r)) is not None and x != gid
                )
            )
            g_contra = list(
                dict.fromkeys(
                    x
                    for r in cb_contra
                    if (x := resolve_ref(r)) is not None
                    and x != gid
                    and x not in g_updates
                    and x not in g_retracts
                    and not self.block_by_id[x].contradicts
                )
            )[:2]
            self_forget = any(r.strip().upper() == "SELF" for r in cb.forgets)
            g_forgets = [
                x
                for r in cb.forgets
                if r.strip().upper() != "SELF" and (x := resolve_ref(r)) is not None
            ]

            lifecycle = "archived" if (g_forgets or self_forget) else "active"
            sb = StoredSB(
                global_id=gid,
                session_id=cb.session_id,
                spans=list(cb.spans),
                text=cb.text,
                timestamp=ts,
                standing=cb.standing,
                facets=list(cb.facets),
                lifecycle=lifecycle,
                after=g_after,
                updates=g_updates,
                forgets=g_forgets + ([gid] if self_forget else []),
                occurred_at_hint=cb_occ,
                compile_profile=compile_profile,
                contradicts=g_contra,
                happened=cb_happened,
                settles=g_settles,
                retracts=g_retracts,
            )
            self.blocks.append(sb)
            self.block_by_id[gid] = sb
            touched_ids.append(gid)

            for aid in g_after:
                if gid not in self.block_by_id[aid].continued_by:
                    self.block_by_id[aid].continued_by.append(gid)
            for uid in g_updates:
                if gid not in self.block_by_id[uid].updated_by:
                    self.block_by_id[uid].updated_by.append(gid)
            for cid in g_contra:
                if gid not in self.block_by_id[cid].contradicted_by:
                    self.block_by_id[cid].contradicted_by.append(gid)
            for sid_st in g_settles:
                if gid not in self.block_by_id[sid_st].settled_by:
                    self.block_by_id[sid_st].settled_by.append(gid)
            for rid in g_retracts:
                if gid not in self.block_by_id[rid].retracted_by:
                    self.block_by_id[rid].retracted_by.append(gid)
            for fid in g_forgets:
                target = self.block_by_id[fid]
                if not self._is_protected_multi_attr_standing(target, sb):
                    target.lifecycle = "archived"

        self._recompute_sealed_spans()
        return touched_ids

    def _recompute_sealed_spans(self) -> None:
        active_bound = {
            sid for blk in self.blocks if blk.lifecycle == "active" for sid in blk.spans
        }
        self.noop_span_ids -= active_bound
        archived_bound = {
            sid for blk in self.blocks if blk.lifecycle == "archived" for sid in blk.spans
        }
        archived_sess_msgs = {
            (self.span_by_id[sid].session_id, self.span_by_id[sid].msg_idx)
            for sid in archived_bound
            if sid in self.span_by_id
        }
        active_sess_msgs = {
            (self.span_by_id[sid].session_id, self.span_by_id[sid].msg_idx)
            for sid in active_bound
            if sid in self.span_by_id
        }
        # Seal co-message spans ONLY when that message has no active sibling SB (zero collateral over-sealing),
        # AND seal contiguous paired assistant/tool echo turns following a purely archived user turn
        # (plus any assistant forget-confirmation echo sub-spans).
        by_sess_msgs: dict[str, list[tuple[int, str, list[str]]]] = {}
        msg_bucket: dict[tuple[str, int], list[Span]] = {}
        for sp in self.spans:
            msg_bucket.setdefault((sp.session_id, sp.msg_idx), []).append(sp)
        for (sess_id, m_idx), sp_list in sorted(msg_bucket.items()):
            by_sess_msgs.setdefault(sess_id, []).append(
                (m_idx, sp_list[0].role, [x.span_id for x in sp_list])
            )

        echo_chain_sids: set[str] = set()
        for sess_id, msg_rows in by_sess_msgs.items():
            sealing_follow_up = False
            co_located_forget_turn = False
            for idx_r, (m_idx, role_r, sids_r) in enumerate(msg_rows):
                in_arch = (sess_id, m_idx) in archived_sess_msgs
                in_act = (sess_id, m_idx) in active_sess_msgs
                if in_arch:
                    if not in_act:
                        echo_chain_sids.update(sids_r)
                    if role_r == "user":
                        sealing_follow_up = not in_act
                        co_located_forget_turn = in_act
                    elif role_r == "assistant" and idx_r > 0 and not in_act:
                        prev_m, prev_role, prev_sids = msg_rows[idx_r - 1]
                        if (
                            prev_role == "user"
                            and prev_m == m_idx - 1
                            and (sess_id, prev_m) not in active_sess_msgs
                        ):
                            echo_chain_sids.update(prev_sids)
                    continue
                if role_r == "user":
                    sealing_follow_up = False
                    co_located_forget_turn = False
                elif role_r in ("assistant", "tool", "system"):
                    if sealing_follow_up and not in_act:
                        echo_chain_sids.update(sids_r)
                    elif co_located_forget_turn or sealing_follow_up:
                        for s_cand in sids_r:
                            sp_c = self.span_by_id.get(s_cand)
                            if sp_c is not None and _FORGET_ECHO_RE.search(sp_c.full_text):
                                echo_chain_sids.add(s_cand)

        paired_turn_spans = {sid for sid in echo_chain_sids if sid not in active_bound}
        self.sealed_span_ids = (archived_bound | paired_turn_spans) - active_bound
        for sid, assets in self.span_assets.items():
            sealed = sid in self.sealed_span_ids
            for a in assets:
                a.is_sealed = sealed

    def active_steps_for_prompt(self, max_steps: int = 75) -> list[str]:
        """Render memory-side frontier steps for the compiler prompt (terminator tags are memory-side ONLY)."""
        candidates = [b for b in self.blocks if b.lifecycle == "active"][-max_steps:]
        out: list[str] = []
        for b in candidates:
            tags: list[str] = []
            if b.retracted_by:
                tags.append("[retracted]")
            elif b.updated_by:
                tags.append("[superseded]")
            else:
                if b.settled_by:
                    tags.append("[settled]")
                elif b.happened == "open":
                    tags.append("[open]")
                if b.standing:
                    tags.append("[standing]")
            state = (" " + " ".join(tags)) if tags else ""
            conflicts = sorted(set(b.contradicts) | set(b.contradicted_by))
            cf_str = f" [conflicts_with={','.join(conflicts)}]" if conflicts else ""
            fc_str = f" [facets={','.join(b.facets)}]" if b.facets else ""
            ts = f" | {b.timestamp}" if b.timestamp else ""
            out.append(f"{b.global_id} [{b.session_id}{ts}]{state}{cf_str}{fc_str}: {b.text}")
        return out


def snapshot_truespan_store(store: TrueSpanStore) -> TrueSpanStore:
    """Create an isolated read-only snapshot of a ``TrueSpanStore`` (lock-free pure copy)."""
    snap = TrueSpanStore()
    snap.spans = list(store.spans)
    snap.span_by_id = dict(store.span_by_id)
    snap.sealed_span_ids = set(store.sealed_span_ids)
    snap.noop_span_ids = set(store.noop_span_ids)
    snap.span_assets = {
        sid: [dc_replace(a) for a in assets] for sid, assets in store.span_assets.items()
    }
    blocks_copy: list[StoredSB] = []
    for b in store.blocks:
        bc = StoredSB(
            global_id=b.global_id,
            session_id=b.session_id,
            spans=list(b.spans),
            text=b.text,
            timestamp=b.timestamp,
            standing=bool(b.standing),
            facets=list(b.facets),
            lifecycle=b.lifecycle,
            after=list(b.after),
            updates=list(b.updates),
            forgets=list(b.forgets),
            updated_by=list(b.updated_by),
            continued_by=list(b.continued_by),
            occurred_at_hint=b.occurred_at_hint,
            compile_profile=b.compile_profile,
            contradicts=list(b.contradicts),
            contradicted_by=list(b.contradicted_by),
            happened=b.happened,
            settles=list(b.settles),
            settled_by=list(b.settled_by),
            retracts=list(b.retracts),
            retracted_by=list(b.retracted_by),
        )
        blocks_copy.append(bc)
        snap.block_by_id[bc.global_id] = bc
    snap.blocks = blocks_copy
    return snap
