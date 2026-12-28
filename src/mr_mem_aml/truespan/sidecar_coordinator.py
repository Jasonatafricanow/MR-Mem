"""Lazy-loaded D5 (Stretch / ProjectTree / MacroOverview / Timeline) & D6 (Sleep / Inspiration) Sidecar Coordinator.

Physically decoupled from passive ``TrueSpanV41Service.search`` and ``add`` hot paths:
- Imported on-demand ONLY when ``/v1/memory/sleep*``, ``/v1/memory/inspirations/*``,
  ``/v1/memory/export_timeline``, or explicit opt-in ``overview_mode in ('auto', 'always')`` /
  ``include_inspiration_piggyback=True`` is requested.
- Creates 0 additional SQLite tables (uses existing ``SQLiteStretchStore`` and ``SQLiteInspirationStore``).
- Eliminates silent ``except Exception: ... = []`` error swallowing and broad BLE001 suppressions.
"""

from __future__ import annotations

import logging
import re
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from mr_mem_aml.redaction import scrub_egress_text
from mr_mem_aml.truespan.bitemporal_a4r import (
    BitemporalA4RRuntime,
    BitemporalBlock,
    parse_iso_utc,
)
from mr_mem_aml.truespan.colocated_redaction import build_colocated_span_redactor
from mr_mem_aml.truespan.contract import FORGET_DIRECTIVE_GUARD_RE
from mr_mem_aml.truespan.engine import TrueSpanStore
from mr_mem_aml.truespan.inspiration_trigger import (
    SQLiteInspirationStore,
    _is_sb_live_canonical,
    discover_sleep_inspirations,
    revalidate_pending_inspirations,
    select_preturn_inspiration_piggyback,
    settle_inspiration_feedback,
)
from mr_mem_aml.truespan.project_tree import build_emergent_project_trees
from mr_mem_aml.truespan.runtime_modes import _normalize_iso_timestamp
from mr_mem_aml.truespan.security import (
    ForbiddenRequest,
    InvalidRequest,
    sanitize_log_text,
)
from mr_mem_aml.truespan.storage_sqlite import SCHEMA_VERSION
from mr_mem_aml.truespan.stretch import (
    SQLiteStretchStore,
    Stretch,
    StretchLink,
    build_stretches_from_store,
    consolidate_sleep_stretches,
    extract_stretch_cards,
    is_deterministic_fallback_card,
)

if TYPE_CHECKING:
    from mr_mem_aml.truespan.service import TrueSpanV41Service

log = logging.getLogger(__name__)

DEFAULT_MACRO_OVERVIEW_MAX_CHARS: int = 12000

MACRO_OVERVIEW_QUERY_RE = re.compile(
    r"(?:\b(?:(?:summarize|summary\s+of|summaries\s+of|overview\s+of|recap\s+of|synthesize|synthesise)\s+"
    r"(?:the\s+|our\s+|my\s+|all\s+|key\s+|main\s+|major\s+)?(?:entire|whole|full|complete|overall|all|everything|"
    r"conversation|conversations|discussion|discussions|history|chat|chats|sessions|"
    r"events|topics|projects|milestones|story|journey|points|themes|developments|progress|interactions|exchanges)|"
    r"(?:summarize|summary|overview|recap|synthesize|synthesise)\b.{0,65}\b(?:so\s+far|over\s+time|"
    r"across\s+(?:our|all|the)\s+(?:sessions|conversations|chats|discussions)|"
    r"from\s+(?:our|all|previous|past)\s+(?:sessions|conversations|chats|discussions)|"
    r"we(?:'ve|\s+have)?\s+(?:discussed|talked\s+about|covered)|"
    r"all\s+(?:the\s+)?(?:sessions|conversations|chats|events|topics|projects|discussions))|"
    r"(?:overall|full|complete|entire|comprehensive|global)\s+(?:summary|overview|recap|timeline)|"
    r"(?:how\s+(?:has|have|did)\s+.{0,45}\s+(?:evolved|changed|progressed|developed|shifted)\s+(?:over\s+time|across|since|from))|"
    r"(?:evolution|progression|trajectory|timeline|chronology|history)\s+of\b|"
    r"(?:trace|track|walk\s+(?:me\s+)?through|review)\s+(?:the\s+|our\s+|my\s+)?(?:evolution|progression|timeline|history|changes?|journey|arc|themes?|topics?)|"
    r"(?:all|every|major|main|key|recurring)\s+(?:themes?|topics?|subjects?|interests?|projects?|areas?|patterns?)\s+(?:we(?:'ve|\s+have)?\s+|discussed|covered|talked\s+about|across|from|in\s+(?:our|the)\s+(?:chats?|conversations?|sessions?))|"
    r"(?:what|which)\s+(?:topics?|themes?|projects?|events?)\s+(?:have\s+we|did\s+we)\s+(?:discussed|talked\s+about|covered|worked\s+on)|"
    r"chronolog\w*|"
    r"in\s+(?:what|which|the|correct|proper|chronological|temporal)\s+order|"
    r"order\s+in\s+which|order\s+of\s+(?:the\s+)?(?:events|occurrences|items|steps|actions|these|those|happenings)|"
    r"order\s+(?:the\s+|all\s+|these\s+|those\s+|following\s+)(?:events|items|milestones|activities|occurrences|steps|actions|following)|"
    r"(?:what|which|correct|exact|proper)\s+order|"
    r"(?:arrange|sort|rank|put|place|list)\s+.{0,55}\s+(?:in\s+(?:chronological\s+|temporal\s+|correct\s+)?order|chronologically|by\s+(?:time|date)|from\s+(?:earliest|first|oldest)\s+to\s+(?:latest|last|newest))|"
    r"sequence\s+of|earliest\s+to\s+latest|first\s+to\s+last|oldest\s+to\s+newest|"
    r"which\s+(?:event\s+|one\s+)?(?:came|happened|occurred)\s+(?:first|earlier|last|before|after)|"
    r"in\s+order\s+from|"
    r"list\s+all\s+(?:the\s+)?(?:events|topics|projects|milestones))\b"
    r"|(?:(?:全部|整体|全程|所有|完整|全局|跨会话|多轮|一路|从头到尾|从早到晚).{0,10}(?:总结|梳理|复盘|回顾|概览|脉络|归纳|发生|聊过|主题|演变|演进|历程|盘点|排序)"
    r"|(?:总结|梳理|复盘|回顾|概览|列出|盘点|汇总|归纳).{0,10}(?:全部|所有|整体|全程|完整|主要|核心|今天所有|至今|目前为止|这些天|这段时间)"
    r"|(?:演变|演进|变化)(?:过程|脉络|历程|轨迹|盘点|梳理)"
    r"|(?:按时间|依时间|时间先后|按时间顺序|时间顺序|先后顺序|前后顺序|排列顺序|完整时间线|全部时间线|全局时间线|全程时间线|整体时间线)"
    r"|(?:先发生|后发生|谁先谁后|哪个先发生|全局概览|全程复盘|整体梳理|脉络梳理)))",
    re.IGNORECASE,
)


def _load_merged_stretches_and_links(
    store: TrueSpanStore,
    sqlite_path: Path,
    *,
    as_of_raw: str | None = None,
    vis_ids: set[str] | None = None,
    ts_pred: Callable[[str | None], bool] | None = None,
) -> tuple[list[Stretch], list[StretchLink]]:
    """Load persisted Stretches & StretchLinks and overlay newly built live Stretches."""
    live_built = build_stretches_from_store(store, as_of=as_of_raw)
    if not sqlite_path.exists():
        eff = [
            lb
            for lb in live_built
            if lb.member_sb_ids and (ts_pred is None or ts_pred(lb.known_at))
        ]
        return eff, []

    s_repo = SQLiteStretchStore(sqlite_path)
    stored_st = s_repo.load_stretches(as_of=as_of_raw)
    stored_links = [
        lk
        for lk in s_repo.load_stretch_links(as_of=as_of_raw)
        if ts_pred is None or ts_pred(lk.derived_known_at)
    ]
    valid_stored = [
        st
        for st in stored_st
        if st.member_sb_ids
        and (ts_pred is None or ts_pred(st.known_at))
        and (vis_ids is None or any(mid in vis_ids for mid in st.member_sb_ids))
    ]
    by_members = {frozenset(s.member_sb_ids): s for s in valid_stored}
    effective = list(valid_stored)
    for lb in live_built:
        if (
            lb.member_sb_ids
            and (ts_pred is None or ts_pred(lb.known_at))
            and frozenset(lb.member_sb_ids) not in by_members
        ):
            effective.append(lb)
    return effective, stored_links


class TrueSpanSidecarCoordinator:
    """Owns offline/opt-in D5 (Stretch / ProjectTree / Timeline) and D6 (Sleep / Inspiration) flows."""

    def __init__(self, service: TrueSpanV41Service) -> None:
        self.svc = service
        self._inspiration_store: SQLiteInspirationStore | None = None

    def get_inspiration_store(self) -> SQLiteInspirationStore:
        with self.svc._state_lock:
            if self._inspiration_store is None:
                self._inspiration_store = SQLiteInspirationStore(self.svc.sqlite_path)
            return self._inspiration_store

    def settle_turn_inspirations_locked(
        self,
        consumed_ids: Sequence[str],
        dismissed_ids: Sequence[str],
    ) -> dict[str, Any]:
        insp_store = self.get_inspiration_store()
        dismissed_set = set(dismissed_ids)
        settled_dismissed = [
            settle_inspiration_feedback(
                insp_store,
                mid,
                "DISMISSED",
                reason="turn_proposal_dismissed",
                store=self.svc.runtime.store,
            )
            for mid in dismissed_ids
        ]
        settled_consumed = [
            settle_inspiration_feedback(
                insp_store,
                mid,
                "CONSUMED",
                reason="turn_proposal_consumed",
            )
            for mid in consumed_ids
            if mid not in dismissed_set
        ]
        return {"consumed": settled_consumed, "dismissed": settled_dismissed}

    def select_inspiration_piggyback_locked(
        self,
        *,
        query: str,
        matched_sb_ids: Sequence[str],
        query_sb_z_scores: np.ndarray | None,
        as_of: str | None,
    ) -> dict[str, str] | None:
        insp_store = self.get_inspiration_store()
        pending_recs = insp_store.list_materials(statuses=("PENDING",))
        need_forest = any(bool(r.anchor_tree_ids) for r in pending_recs)
        forest = None
        matched_trees: list[str] = []
        store = self.svc.runtime.store
        ro_for_insp = self.svc.runtime.readout() if store.blocks else None
        if need_forest and store.blocks and ro_for_insp is not None:
            pre_vecs = {
                b.global_id: ro_for_insp.v_sbs[bi]
                for bi, b in enumerate(store.blocks)
                if bi < len(ro_for_insp.v_sbs)
            }
            forest = build_emergent_project_trees(
                store,
                self.svc.encode_fn,
                precomputed_sb_vecs=pre_vecs,
            )
            for mid in matched_sb_ids:
                for tid in forest.sb_to_tree_ids.get(mid, ()):
                    if tid not in matched_trees:
                        matched_trees.append(tid)
        mat, _ = select_preturn_inspiration_piggyback(
            query.strip(),
            inspiration_store=insp_store,
            store=store,
            readout=ro_for_insp,
            project_forest=forest,
            matched_tree_ids=matched_trees,
            query_sb_z_scores=query_sb_z_scores,
            as_of=as_of,
        )
        return mat.to_dict() if mat is not None else None

    @staticmethod
    def should_build_macro_overview(
        *,
        overview_mode: str,
        has_time_window: bool,
        core_query: str,
    ) -> bool:
        if overview_mode == "always":
            return True
        return (
            overview_mode == "auto"
            and not has_time_window
            and bool(core_query)
            and bool(MACRO_OVERVIEW_QUERY_RE.search(core_query))
        )

    def build_macro_overview_locked(
        self,
        *,
        eff_sb_mask: np.ndarray,
        full_sb_vis: np.ndarray,
        as_of_raw: str | None,
        max_chars: int = DEFAULT_MACRO_OVERVIEW_MAX_CHARS,
        include_evolved_history: bool = False,
        format_bitemporal_fn: Callable[[str, str, str | None], str],
    ) -> dict[str, Any] | None:
        """Build a zero-LLM chronological ProjectTree + Stretch macro overview within visible active SBs."""
        store = self.svc.runtime.store
        ro = self.svc.runtime.readout()
        id_to_bi = {b.global_id: idx for idx, b in enumerate(store.blocks)}

        vis_bis = [
            bi
            for bi, b in enumerate(store.blocks)
            if b.lifecycle == "active"
            and not b.forgets
            and bi < len(eff_sb_mask)
            and eff_sb_mask[bi] > 0
            and full_sb_vis[bi] > 0
        ]
        if not vis_bis:
            return None
        vis_ids = {store.blocks[bi].global_id for bi in vis_bis}
        pre_vecs = {
            store.blocks[bi].global_id: ro.v_sbs[bi]
            for bi in vis_bis
            if bi < len(ro.v_sbs)
        }
        effective_stretches, stored_links = _load_merged_stretches_and_links(
            store,
            self.svc.sqlite_path,
            as_of_raw=as_of_raw,
        )

        forest = build_emergent_project_trees(
            store,
            self.svc.encode_fn,
            precomputed_sb_vecs=pre_vecs,
            stretches=effective_stretches or None,
            stretch_links=stored_links or None,
            as_of=as_of_raw,
        )
        trees_out: list[dict[str, Any]] = []
        for node in forest.trees[:12]:
            node_vis = [gid for gid in node.active_sb_ids if gid in vis_ids]
            if not node_vis:
                continue
            trees_out.append(
                {
                    "tree_id": node.tree_id,
                    "label": node.root_signature or ", ".join(node.root_anchors[:4]),
                    "sb_count": len(node_vis),
                    "start_ts": node.start_ts,
                    "end_ts": node.end_ts,
                    "member_ids": node_vis[:12],
                    "stretch_ids": list(node.stretch_ids),
                    "bridge_link_ids": list(node.bridge_link_ids),
                }
            )

        stretches_out: list[dict[str, Any]] = []
        for st_rec in effective_stretches:
            vis_members = [gid for gid in st_rec.member_sb_ids if gid in vis_ids]
            if len(vis_members) < 2:
                continue
            chain_texts = [
                store.block_by_id[gid].text
                for gid in vis_members
                if gid in store.block_by_id
            ]
            stretches_out.append(
                {
                    "stretch_id": st_rec.stretch_id,
                    "session_ids": list(st_rec.session_ids),
                    "occurred_start": st_rec.occurred_start,
                    "occurred_end": st_rec.occurred_end,
                    "member_ids": vis_members,
                    "summary": st_rec.stretch_summary or " -> ".join(chain_texts[:4]),
                }
            )

        def _sb_sort_key(bi: int) -> tuple[str, int]:
            blk = store.blocks[bi]
            return (str(blk.occurred_at_hint or blk.timestamp or ""), bi)

        timeline_out: list[dict[str, Any]] = []
        for bi in sorted(vis_bis, key=_sb_sort_key):
            blk = store.blocks[bi]
            active_updaters = [
                uid
                for uid in blk.updated_by
                if uid in id_to_bi and eff_sb_mask[id_to_bi[uid]] > 0
            ]
            if active_updaters and not include_evolved_history:
                continue
            evolved_from: list[str] = []
            if blk.updates:
                queue_anc = list(blk.updates)
                seen_anc: set[str] = {blk.global_id}
                while queue_anc:
                    anc_id = queue_anc.pop(0)
                    if anc_id in seen_anc or anc_id not in id_to_bi:
                        continue
                    seen_anc.add(anc_id)
                    abi = id_to_bi[anc_id]
                    if abi < len(eff_sb_mask) and eff_sb_mask[abi] > 0:
                        evolved_from.append(anc_id)
                        queue_anc.extend(store.blocks[abi].updates)
            ml_entry: dict[str, Any] = {
                "global_id": blk.global_id,
                "session_id": blk.session_id,
                "timestamp": blk.occurred_at_hint or blk.timestamp,
                "text": format_bitemporal_fn(blk.text, blk.timestamp, blk.occurred_at_hint),
            }
            if evolved_from:
                ml_entry["evolved_from"] = evolved_from
            if active_updaters:
                ml_entry["superseded_by"] = active_updaters
            timeline_out.append(ml_entry)

        lines: list[str] = ["[Macro Memory Overview (Chronological Skeleton)]"]
        used = len(lines[0])
        aux_budget = max(400, int(max_chars * 0.30))
        if trees_out:
            hdr = "Topic / Project Trees:"
            lines.append(hdr)
            used += len(hdr) + 1
            for tr in trees_out[:8]:
                ts_r = f" ({tr['start_ts']}..{tr['end_ts']})" if tr["start_ts"] or tr["end_ts"] else ""
                row = f"- [{tr['tree_id']}]{ts_r} {tr['label']} ({tr['sb_count']} blocks)"
                if used + len(row) + 1 > aux_budget:
                    break
                lines.append(row)
                used += len(row) + 1

        if stretches_out and used < aux_budget - 80:
            hdr = "Evolution Stretches:"
            lines.append(hdr)
            used += len(hdr) + 1
            for sr in stretches_out[:12]:
                ts_r = f"[{sr['occurred_start']}..{sr['occurred_end']}] " if sr["occurred_start"] else ""
                row = f"- {ts_r}{sr['summary']}"
                if used + len(row) + 1 > aux_budget:
                    break
                lines.append(row)
                used += len(row) + 1

        if timeline_out and used < max_chars - 80:
            hdr = "Chronological Timeline Milestones:"
            lines.append(hdr)
            used += len(hdr) + 1
            rem_tl = max_chars - used
            raw_rows: list[str] = []
            for ml in timeline_out:
                ts_s = f"[{ml['timestamp']}] " if ml["timestamp"] else ""
                sess_s = f"({ml['session_id']}) " if ml["session_id"] else ""
                sup_s = (
                    f"[{ml['global_id']}, superseded by {', '.join(ml['superseded_by'])}] "
                    if ml.get("superseded_by")
                    else ""
                )
                evo_s = (
                    f" (evolved from {', '.join(ml['evolved_from'])})"
                    if ml.get("evolved_from")
                    else ""
                )
                raw_rows.append(f"- {ts_s}{sess_s}{sup_s}{ml['text']}{evo_s}")
            total_tl_len = sum(len(r) + 1 for r in raw_rows)
            if total_tl_len <= rem_tl:
                for row in raw_rows:
                    lines.append(row)
                    used += len(row) + 1
            else:
                per_row_cap = max(64, (rem_tl // max(1, len(raw_rows))) - 2)
                if per_row_cap < 64:
                    step = max(1, len(raw_rows) // max(1, rem_tl // 68))
                    chosen = raw_rows[::step]
                    if chosen[-1] != raw_rows[-1]:
                        chosen.append(raw_rows[-1])
                else:
                    chosen = raw_rows
                for row in chosen:
                    r_trim = row if len(row) <= per_row_cap else (row[: per_row_cap - 1].rstrip() + "…")
                    if used + len(r_trim) + 1 > max_chars:
                        break
                    lines.append(r_trim)
                    used += len(r_trim) + 1

        return {
            "trees": trees_out,
            "stretches": stretches_out,
            "timeline": timeline_out,
            "rendered_text": "\n".join(lines),
        }

    @staticmethod
    def _enforce_inspiration_access(
        payload: Mapping[str, Any],
        *,
        enforced_read_tier: str | None = None,
    ) -> None:
        if enforced_read_tier == "abstract_only" or bool(payload.get("disallow_raw_spans", False)):
            raise ForbiddenRequest(
                "forbidden: abstract_only / disallow_raw_spans cannot access inspirations"
            )

    def reserve_inspiration(
        self,
        payload: Mapping[str, Any],
        *,
        enforced_read_tier: str | None = None,
    ) -> dict[str, Any]:
        if not isinstance(payload, Mapping):
            raise InvalidRequest("JSON object required")
        self._enforce_inspiration_access(payload, enforced_read_tier=enforced_read_tier)
        wake_id = payload.get("wake_id")
        if not isinstance(wake_id, str) or not wake_id.strip():
            raise InvalidRequest("wake_id must be a nonempty string")
        raw_ttl = payload.get("lease_ttl_minutes", 30)
        if isinstance(raw_ttl, bool) or not isinstance(raw_ttl, int) or raw_ttl < 1:
            raise InvalidRequest("lease_ttl_minutes must be a positive integer")
        as_of_raw = payload.get("as_of")
        as_of_str = str(as_of_raw).strip() if isinstance(as_of_raw, str) and as_of_raw.strip() else None
        with self.svc._state_lock:
            mat = self.get_inspiration_store().reserve_next(
                wake_id.strip(),
                now=payload.get("now"),
                lease_ttl_minutes=raw_ttl,
                store=self.svc.runtime.store,
                as_of=as_of_str,
            )
            return {"ok": True, "material": mat.to_dict() if mat is not None else None}

    def consume_inspiration(
        self,
        payload: Mapping[str, Any],
        *,
        enforced_read_tier: str | None = None,
    ) -> dict[str, Any]:
        if not isinstance(payload, Mapping):
            raise InvalidRequest("JSON object required")
        self._enforce_inspiration_access(payload, enforced_read_tier=enforced_read_tier)
        wake_id = payload.get("wake_id")
        if not isinstance(wake_id, str) or not wake_id.strip():
            raise InvalidRequest("wake_id must be a nonempty string")
        as_of_raw = payload.get("as_of")
        as_of_str = str(as_of_raw).strip() if isinstance(as_of_raw, str) and as_of_raw.strip() else None
        with self.svc._state_lock:
            detail = self.get_inspiration_store().consume_for_wake(
                wake_id.strip(),
                now=payload.get("now"),
                store=self.svc.runtime.store,
                as_of=as_of_str,
                verify_only=bool(payload.get("verify_only", False)),
                return_detail=True,
            )
            resp: dict[str, Any] = {
                "ok": True,
                "consumed": bool(detail["consumed"]),
                "valid": bool(detail.get("valid", detail["consumed"])),
                "invalidated_by_support": bool(detail["invalidated_by_support"]),
                "material_id": detail["material_id"],
                "status": detail["status"],
                "reason": detail["reason"],
            }
            if detail.get("rejected_material_id"):
                resp["rejected_material_id"] = detail["rejected_material_id"]
            return resp

    def release_inspiration(
        self,
        payload: Mapping[str, Any],
        *,
        enforced_read_tier: str | None = None,
    ) -> dict[str, Any]:
        if not isinstance(payload, Mapping):
            raise InvalidRequest("JSON object required")
        self._enforce_inspiration_access(payload, enforced_read_tier=enforced_read_tier)
        wake_id = payload.get("wake_id")
        if not isinstance(wake_id, str) or not wake_id.strip():
            raise InvalidRequest("wake_id must be a nonempty string")
        with self.svc._state_lock:
            return {
                "ok": True,
                "material_id": self.get_inspiration_store().release_for_wake(wake_id.strip()),
            }

    def dismiss_inspiration(
        self,
        payload: Mapping[str, Any],
        *,
        enforced_read_tier: str | None = None,
    ) -> dict[str, Any]:
        if not isinstance(payload, Mapping):
            raise InvalidRequest("JSON object required")
        self._enforce_inspiration_access(payload, enforced_read_tier=enforced_read_tier)
        material_id = payload.get("material_id")
        if not isinstance(material_id, str) or not material_id.strip():
            raise InvalidRequest("material_id must be a nonempty string")
        raw_reason = payload.get("reason")
        reason = (
            raw_reason.strip()
            if isinstance(raw_reason, str) and raw_reason.strip()
            else "user_dismissed"
        )
        with self.svc._state_lock:
            res = settle_inspiration_feedback(
                self.get_inspiration_store(),
                material_id.strip(),
                "DISMISSED",
                reason=reason,
                store=self.svc.runtime.store,
                now=payload.get("now"),
            )
            dismissed = bool(res.get("found") and res.get("dismissed"))
            return {
                "ok": True,
                "dismissed": dismissed,
                "pair_sig": str(res["pair_sig"]) if dismissed and res.get("pair_sig") else None,
            }

    def consolidate_phase1_unlocked(
        self,
        *,
        as_of: str,
        auto_wire: bool = False,
        snapshot_store_fn: Callable[[TrueSpanStore], TrueSpanStore],
    ) -> dict[str, Any]:
        """Run deterministic Phase-1 Stage-D consolidation + WAL patch (caller holds `_sleep_lock`)."""
        with self.svc._state_lock:
            ro = self.svc.runtime.readout() if self.svc.runtime.store.blocks else None
            store_snap = snapshot_store_fn(self.svc.runtime.store)
            last_cons_idx = int(self.svc.runtime._last_consolidated_sb_idx)
            cached_vec_by_text: dict[str, np.ndarray] = {}
            if ro is not None and len(ro.v_sbs) == len(self.svc.runtime.store.blocks):
                for bi, b in enumerate(self.svc.runtime.store.blocks):
                    if b.text not in cached_vec_by_text:
                        cached_vec_by_text[b.text] = ro.v_sbs[bi].copy()

        b_blocks: list[BitemporalBlock] = []
        off_diagonal_count = 0
        for b in store_snap.blocks:
            if b.lifecycle != "active":
                continue
            known_ts = _normalize_iso_timestamp(b.timestamp)
            if b.occurred_at_hint:
                occ_ts = _normalize_iso_timestamp(b.occurred_at_hint, fallback=known_ts)
                if occ_ts != known_ts:
                    off_diagonal_count += 1
            else:
                occ_ts = known_ts
            b_blocks.append(
                BitemporalBlock(
                    block_id=b.global_id,
                    text=b.text,
                    domain="work",
                    session_id=b.session_id,
                    raw_span_ids=tuple(b.spans),
                    occurred_start=occ_ts,
                    occurred_end=occ_ts,
                    known_at=known_ts,
                    explicit_after=tuple(b.after),
                    updates=tuple(b.updates),
                    forgets=tuple(b.forgets),
                    facets=tuple(b.facets),
                    standing=b.standing,
                )
            )

        mature_lines_ids: list[tuple[str, tuple[str, ...]]] = []
        if len(b_blocks) >= 2:
            def _cached_encode_matter(texts: list[str]) -> np.ndarray:
                if not texts:
                    return np.zeros((0, self.svc.vector_dim), dtype=np.float32)
                missing = [t for t in texts if t not in cached_vec_by_text]
                if missing:
                    enc = self.svc.encode_fn(missing)
                    for t, v in zip(missing, enc, strict=True):
                        cached_vec_by_text[t] = v
                return np.vstack([cached_vec_by_text[t] for t in texts]).astype(np.float32)

            rt_a4r = BitemporalA4RRuntime(encode_matter_fn=_cached_encode_matter)
            rt_a4r.add_blocks(b_blocks)
            snap_a4r = rt_a4r.snapshot_at(as_of)
            mature_lines_ids = [(ln.line_id, tuple(ln.block_ids)) for ln in snap_a4r.mature_lines]

        with self.svc._state_lock:
            store = self.svc.runtime.store
            facets_snapped = 0
            mutated_sb_ids: list[str] = []
            for b in store.blocks:
                if b.lifecycle != "active" or not b.facets:
                    continue
                new_fcs: list[str] = []
                changed_fc = False
                for fc in b.facets:
                    nf = self.svc.runtime.normalize_facet_label(fc)
                    if nf != fc:
                        facets_snapped += 1
                        changed_fc = True
                    if nf and nf not in new_fcs:
                        new_fcs.append(nf)
                if changed_fc or new_fcs != b.facets:
                    b.facets = new_fcs
                    mutated_sb_ids.append(b.global_id)

            id_to_bi = {b.global_id: idx for idx, b in enumerate(store.blocks)}
            sibs: dict[int, set[int]] = defaultdict(set)
            uncovered_drift_pairs: list[dict[str, Any]] = []
            seen_pairs = {
                tuple(sorted((b.global_id, r)))
                for b in store.blocks
                for r in (b.after + b.updates + b.forgets + b.contradicts)
            }
            for line_id, block_ids in mature_lines_ids:
                live_block_ids = [
                    nid
                    for nid in block_ids
                    if nid in id_to_bi and store.blocks[id_to_bi[nid]].lifecycle == "active"
                ]
                bis = [id_to_bi[nid] for nid in live_block_ids]
                for bi in bis:
                    sibs[bi].update(bis)
                    sibs[bi].discard(bi)
                for idx_b in range(len(live_block_ids) - 1):
                    u_id, v_id = live_block_ids[idx_b], live_block_ids[idx_b + 1]
                    u_bi, v_bi = id_to_bi[u_id], id_to_bi[v_id]
                    if max(u_bi, v_bi) < last_cons_idx:
                        continue
                    bu, bv = store.blocks[u_bi], store.blocks[v_bi]
                    if bu.session_id == bv.session_id:
                        continue
                    key = tuple(sorted((u_id, v_id)))
                    if key not in seen_pairs:
                        seen_pairs.add(key)
                        uncovered_drift_pairs.append(
                            {
                                "earlier_id": u_id,
                                "earlier_session": bu.session_id,
                                "earlier_text": bu.text,
                                "later_id": v_id,
                                "later_session": bv.session_id,
                                "later_text": bv.text,
                                "line_id": line_id,
                            }
                        )
                        if auto_wire and u_id not in bv.after and u_id not in bv.updates:
                            bv.after.append(u_id)
                            if v_id not in bu.continued_by:
                                bu.continued_by.append(v_id)
                            if bv.global_id not in mutated_sb_ids:
                                mutated_sb_ids.append(bv.global_id)

            self.svc.runtime._cached_stage_d_siblings = dict(sibs)
            prev_idx = self.svc.runtime._last_consolidated_sb_idx
            self.svc.runtime._last_consolidated_sb_idx = len(store.blocks)
            if self.svc.runtime._readout_cache is not None and mutated_sb_ids:
                self.svc.runtime._last_sync_telemetry = (
                    self.svc.runtime._readout_cache.sync_incremental()
                )
            consol = {
                "consolidated_from_sb_idx": prev_idx,
                "consolidated_to_sb_idx": self.svc.runtime._last_consolidated_sb_idx,
                "facets_snapped": facets_snapped,
                "off_diagonal_bitemporal_blocks": off_diagonal_count,
                "mature_lines": len(mature_lines_ids),
                "uncovered_cross_session_drift_pairs": uncovered_drift_pairs,
            }
            self.svc.repo.save_sleep_patch(
                store,
                window_id="W_SLEEP_CONSOLIDATE",
                compile_profile=self.svc.runtime.compile_profile or "companion",
                mutated_sb_ids=mutated_sb_ids,
                encode_fn=self.svc.encode_fn,
                stage_d_siblings=self.svc.runtime._cached_stage_d_siblings or None,
            )
            self.svc.repo.save_runtime_state(
                self.svc.runtime,
                sync_store=False,
                touched_sessions=(),
            )
            integrity = self.svc.repo.verify_integrity()
            healthy = all(v == 0 for v in integrity.values())
            return {
                "status": "ok" if healthy else "degraded",
                "healthy": healthy,
                "engine_mode": "truespan_v41",
                "schema_version": SCHEMA_VERSION,
                "sqlite_path": str(self.svc.sqlite_path),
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

    def sleep(
        self,
        payload: Mapping[str, Any] | None,
        *,
        snapshot_store_fn: Callable[[TrueSpanStore], TrueSpanStore],
        parse_iso_epoch_fn: Callable[[str | None], float | None],
    ) -> dict[str, Any]:
        req = payload if isinstance(payload, Mapping) else {}
        explicit_as_of = req.get("as_of")
        as_of = str(explicit_as_of or "2099-12-31T23:59:59Z").strip()
        auto_wire = bool(req.get("auto_wire_high_conf_after", False))
        discover_insp = bool(req.get("discover_inspirations", False))
        insp_mode_raw = str(req.get("inspiration_mode") or "dream").strip().lower()
        if discover_insp and insp_mode_raw not in ("daydream", "dream"):
            raise InvalidRequest(
                f"Unsupported inspiration_mode {insp_mode_raw!r}; expected 'daydream' or 'dream'"
            )

        with self.svc._sleep_lock:
            from mr_mem_aml.truespan.defer_compile import drain_deferred_compile as _drain_deferred

            deferred_report = _drain_deferred(
                self.svc,
                timeout=30.0,
                allow_deterministic_fallback=True,
            )
            body = self.consolidate_phase1_unlocked(
                as_of=as_of,
                auto_wire=auto_wire,
                snapshot_store_fn=snapshot_store_fn,
            )
            body["deferred_compile"] = deferred_report
            if discover_insp:
                body["inspiration_report"] = self.run_incremental_inspiration_discovery_unlocked(
                    mode=insp_mode_raw,
                    as_of=(
                        str(explicit_as_of).strip()
                        if isinstance(explicit_as_of, str) and explicit_as_of.strip()
                        else None
                    ),
                    now=req.get("now"),
                    snapshot_store_fn=snapshot_store_fn,
                    parse_iso_epoch_fn=parse_iso_epoch_fn,
                )
            return body

    def sleep_prepare(self, payload: Mapping[str, Any] | None = None) -> dict[str, Any]:
        from mr_mem_aml.truespan.sleep_protocol import sleep_prepare as _sleep_prepare

        return _sleep_prepare(self.svc, payload)

    def sleep_commit(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        from mr_mem_aml.truespan.sleep_protocol import sleep_commit as _sleep_commit

        return _sleep_commit(self.svc, payload)

    def run_incremental_inspiration_discovery_unlocked(
        self,
        *,
        mode: str,
        as_of: str | None = None,
        now: Any = None,
        snapshot_store_fn: Callable[[TrueSpanStore], TrueSpanStore],
        parse_iso_epoch_fn: Callable[[str | None], float | None],
    ) -> dict[str, Any]:
        """Watermark-gated sleep inspiration discovery with unlocked LLM I/O and optimistic H1 commit."""
        eff_now = now if now is not None else datetime.now(UTC)
        as_of_ep = parse_iso_epoch_fn(as_of)

        with self.svc._state_lock:
            store_live = self.svc.runtime.store
            insp_store = self.get_inspiration_store()
            active_sb_ids_snap = sorted(
                b.global_id for b in store_live.blocks if b.lifecycle == "active"
            )
            prev_watermark = insp_store.get_discovery_watermark_sb_ids()
            new_active_sbs = [gid for gid in active_sb_ids_snap if gid not in prev_watermark]
            prev_stretch_wm = insp_store.get_stretch_consolidation_watermark_sb_ids()
            need_stretch_consolidation = (
                self.svc.sleep_llm_fn is not None
                and len(active_sb_ids_snap) >= 2
                and any(gid not in prev_stretch_wm for gid in active_sb_ids_snap)
            )
            if not new_active_sbs and not need_stretch_consolidation:
                revalidate_pending_inspirations(
                    insp_store,
                    store_live,
                    now=eff_now,
                    as_of=as_of,
                )
                pending_count = len(insp_store.list_materials(statuses=("PENDING",)))
                return {
                    "mode": mode,
                    "new_active_sbs": 0,
                    "discovered_materials": 0,
                    "pending_materials": pending_count,
                    "stale_support_dropped": 0,
                    "stale_stretches_dropped": 0,
                    "stretch_links_created": 0,
                    "stretch_pairs_rejected": 0,
                    "stretch_pairs_sent_to_llm": 0,
                    "stretch_llm_calls": 0,
                    "skipped_no_llm": 0,
                    "sleep_llm_configured": self.svc.sleep_llm_fn is not None,
                    "sleep_llm_model": self.svc.sleep_llm_model,
                }
            store_snap = snapshot_store_fn(store_live)
            pre_vecs: dict[str, np.ndarray] = {}
            if store_live.blocks:
                ro = self.svc.runtime.readout()
                pre_vecs = {
                    b.global_id: ro.v_sbs[bi].copy()
                    for bi, b in enumerate(store_live.blocks)
                    if bi < len(ro.v_sbs)
                }

        stretch_repo = SQLiteStretchStore(self.svc.sqlite_path)
        stored_stretches = stretch_repo.load_stretches()
        stored_links = stretch_repo.load_stretch_links()
        stored_rejected_shas = stretch_repo.load_rejected_pair_shas()
        live_stored = [
            st
            for st in stored_stretches
            if st.member_sb_ids
            and all(
                _is_sb_live_canonical(mid, store_snap, as_of_ep=as_of_ep)[0]
                for mid in st.member_sb_ids
            )
        ]
        covered_shas = {st.stretch_sha256 for st in stored_stretches}
        covered_member_sets = {frozenset(st.member_sb_ids) for st in stored_stretches}

        built = [
            st
            for st in build_stretches_from_store(store_snap, as_of=as_of)
            if st.member_sb_ids
            and all(
                _is_sb_live_canonical(mid, store_snap, as_of_ep=as_of_ep)[0]
                for mid in st.member_sb_ids
            )
        ]
        fresh = [
            st
            for st in built
            if st.stretch_sha256 not in covered_shas
            and frozenset(st.member_sb_ids) not in covered_member_sets
        ]
        if fresh:
            from mr_mem_aml.truespan.sleep_protocol import _allocate_noncolliding_stretch_ids

            _allocate_noncolliding_stretch_ids(fresh, stored_stretches)
            if self.svc.sleep_llm_fn is not None:
                try:
                    extract_stretch_cards(store_snap, fresh, llm_fn=self.svc.sleep_llm_fn)
                except (RuntimeError, ValueError, OSError) as exc:
                    log.warning(
                        "sleep extract_stretch_cards LLM failed; falling back to deterministic: %s",
                        sanitize_log_text(str(exc), limit=200),
                    )
                    extract_stretch_cards(store_snap, fresh, llm_fn=None)
            else:
                extract_stretch_cards(store_snap, fresh, llm_fn=None)

        upgraded_fallback: list[Any] = []
        if self.svc.sleep_llm_fn is not None:
            fb_candidates = [
                st for st in live_stored if st.is_closed and is_deterministic_fallback_card(st)
            ][:36]
            if fb_candidates:
                try:
                    extract_stretch_cards(store_snap, fb_candidates, llm_fn=self.svc.sleep_llm_fn)
                    upgraded_fallback = [
                        st for st in fb_candidates if not is_deterministic_fallback_card(st)
                    ]
                except (RuntimeError, ValueError, OSError) as exc:
                    log.warning(
                        "sleep fallback-card re-extraction failed (fail-soft): %s",
                        sanitize_log_text(str(exc), limit=200),
                    )
        effective_stretches = [*live_stored, *fresh] if fresh else live_stored

        new_stretch_links = []
        new_rejected_pairs = []
        stretch_sent_to_llm = 0
        stretch_llm_calls = 0
        stretch_consol_ok = False
        effective_links = list(stored_links)
        if self.svc.sleep_llm_fn is not None:
            if len(effective_stretches) >= 2:
                try:
                    consol_res = consolidate_sleep_stretches(
                        store_snap,
                        effective_stretches,
                        self.svc.encode_fn,
                        llm_fn=self.svc.sleep_llm_fn,
                        stretch_repo=None,
                        existing_links=stored_links,
                        rejected_pair_shas=stored_rejected_shas,
                    )
                    new_stretch_links = list(consol_res["new_links"])
                    new_rejected_pairs = list(consol_res["new_rejected"])
                    effective_links = list(consol_res["all_links"])
                    stretch_sent_to_llm = int(consol_res["sent_to_llm_pairs"])
                    stretch_llm_calls = int(consol_res["llm_calls"])
                    stretch_consol_ok = True
                except (RuntimeError, ValueError, OSError) as exc:
                    log.warning(
                        "sleep consolidate_sleep_stretches failed (fail-soft): %s",
                        sanitize_log_text(str(exc), limit=200),
                    )
            else:
                stretch_consol_ok = True

        project_forest = None
        if store_snap.blocks:
            project_forest = build_emergent_project_trees(
                store_snap,
                self.svc.encode_fn,
                precomputed_sb_vecs=pre_vecs,
                stretches=effective_stretches,
                stretch_links=effective_links,
                as_of=as_of,
            )

        disc = discover_sleep_inspirations(
            store_snap,
            effective_stretches,
            inspiration_store=insp_store,
            stretch_links=effective_links,
            stretch_repo=stretch_repo,
            project_forest=project_forest,
            encode_fn=self.svc.encode_fn,
            llm_fn=self.svc.sleep_llm_fn,
            mode=mode.upper(),
            as_of=as_of,
            now=eff_now,
            revalidation_lock=self.svc._state_lock,
            live_store_fn=lambda: self.svc.runtime.store,
            skip_initial_revalidation=True,
        )

        stale_stretches_dropped = 0
        with self.svc._state_lock:
            live_store_now = self.svc.runtime.store
            live_valid_stretch_ids: set[str] = set()
            live_valid_stretch_shas: set[str] = set()
            for st in live_stored:
                if st.member_sb_ids and all(
                    _is_sb_live_canonical(mid, live_store_now, as_of_ep=as_of_ep)[0]
                    for mid in st.member_sb_ids
                ):
                    live_valid_stretch_ids.add(st.stretch_id)
                    live_valid_stretch_shas.add(st.stretch_sha256)
            to_persist_stretches = [*fresh, *upgraded_fallback]
            if to_persist_stretches:
                validated_fresh = []
                for st in to_persist_stretches:
                    if st.member_sb_ids and all(
                        _is_sb_live_canonical(mid, live_store_now, as_of_ep=as_of_ep)[0]
                        for mid in st.member_sb_ids
                    ):
                        validated_fresh.append(st)
                        live_valid_stretch_ids.add(st.stretch_id)
                        live_valid_stretch_shas.add(st.stretch_sha256)
                    else:
                        stale_stretches_dropped += 1
                if validated_fresh:
                    stretch_repo.upsert_stretches(validated_fresh)
            validated_new_links = [
                lk
                for lk in new_stretch_links
                if lk.stretch_a_id in live_valid_stretch_ids
                and lk.stretch_b_id in live_valid_stretch_ids
            ]
            if validated_new_links:
                stretch_repo.upsert_stretch_links(validated_new_links)
            validated_new_rejected = [
                rp
                for rp in new_rejected_pairs
                if rp.stretch_a_sha256 in live_valid_stretch_shas
                and rp.stretch_b_sha256 in live_valid_stretch_shas
            ]
            if validated_new_rejected:
                stretch_repo.record_rejected_pairs(validated_new_rejected)
            revalidate_pending_inspirations(
                insp_store,
                live_store_now,
                now=eff_now,
                as_of=as_of,
            )
            if self.svc.sleep_llm_fn is not None:
                insp_store.set_discovery_watermark_sb_ids(active_sb_ids_snap, now=eff_now)
                if stretch_consol_ok:
                    insp_store.set_stretch_consolidation_watermark_sb_ids(
                        active_sb_ids_snap, now=eff_now
                    )
            pending_count = len(insp_store.list_materials(statuses=("PENDING",)))

        funnel = disc.get("funnel") or {}
        return {
            "mode": mode,
            "new_active_sbs": len(new_active_sbs),
            "discovered_materials": len(disc["materials"]),
            "pending_materials": pending_count,
            "stale_support_dropped": int(funnel.get("stale_support_dropped", 0)),
            "stale_stretches_dropped": stale_stretches_dropped,
            "stretch_links_created": len(validated_new_links),
            "stretch_links_total": len(stored_links) + len(validated_new_links),
            "stretch_pairs_rejected": len(validated_new_rejected),
            "stretch_pairs_sent_to_llm": stretch_sent_to_llm,
            "stretch_llm_calls": stretch_llm_calls,
            "skipped_no_llm": int(funnel.get("skipped_no_llm", 0)),
            "sleep_llm_configured": self.svc.sleep_llm_fn is not None,
            "sleep_llm_model": self.svc.sleep_llm_model,
        }

    def export_timeline(
        self,
        payload: Mapping[str, Any],
        *,
        enforced_read_tier: str | None = None,
    ) -> dict[str, Any]:
        """POST /v1/memory/export_timeline: zero-LLM read-only export of SBs, spans, Stretches & ProjectTrees."""
        if not isinstance(payload, Mapping):
            raise ValueError("JSON object required")
        user_id = str(payload.get("user_id") or "default").strip() or "default"
        raw_sb_ids = payload.get("sb_ids")
        if raw_sb_ids is not None and not isinstance(raw_sb_ids, (list, tuple)):
            raise ValueError("sb_ids must be a list of SB identifiers")
        req_sb_ids: list[str] = []
        seen_req: set[str] = set()
        for raw_gid in (raw_sb_ids or ()):
            gid = str(raw_gid or "").strip().upper()
            if gid and gid not in seen_req:
                seen_req.add(gid)
                req_sb_ids.append(gid)

        tree_id_filter = str(payload.get("tree_id") or "").strip() or None
        start_ts_raw = str(payload.get("start_ts") or "").strip() or None
        end_ts_raw = str(payload.get("end_ts") or "").strip() or None
        as_of_raw = str(payload.get("as_of") or "").strip() or None
        include_spans = (enforced_read_tier != "abstract_only") and bool(
            payload.get("include_spans", True)
        )
        include_stretches = bool(payload.get("include_stretches", True))
        include_project_tree = bool(payload.get("include_project_tree", True))
        try:
            expand_hops = max(0, min(2, int(payload.get("expand_hops", 1))))
        except (TypeError, ValueError) as exc:
            raise ValueError("expand_hops must be an integer 0..2") from exc
        try:
            max_blocks = max(1, min(2000, int(payload.get("max_blocks", 500))))
        except (TypeError, ValueError) as exc:
            raise ValueError("max_blocks must be an integer 1..2000") from exc

        as_of_dt = parse_iso_utc(as_of_raw) if as_of_raw else None
        start_dt = parse_iso_utc(start_ts_raw) if start_ts_raw else None
        end_dt = parse_iso_utc(end_ts_raw) if end_ts_raw else None
        as_of_ep = as_of_dt.timestamp() if as_of_dt is not None else None
        start_ep = start_dt.timestamp() if start_dt is not None else None
        end_ep = end_dt.timestamp() if end_dt is not None else None

        def _sb_num(gid: str) -> int:
            return int(gid[1:]) if len(gid) >= 2 and gid[0] in ("N", "n") and gid[1:].isdigit() else 10**9

        def _ts_le_as_of(ts: str | None) -> bool:
            if as_of_ep is None or not ts:
                return True
            dt = parse_iso_utc(ts)
            return dt is None or dt.timestamp() <= as_of_ep + 1e-6

        with self.svc._state_lock:
            store = self.svc.runtime.store
            vis_by_id: dict[str, Any] = {}
            for blk in store.blocks:
                if (
                    blk.lifecycle != "active"
                    or blk.forgets
                    or FORGET_DIRECTIVE_GUARD_RE.search(blk.text or "")
                ):
                    continue
                if as_of_ep is not None:
                    if blk.timestamp:
                        if not _ts_le_as_of(blk.timestamp):
                            continue
                    elif any(
                        store.span_by_id[s].timestamp
                        and not _ts_le_as_of(store.span_by_id[s].timestamp)
                        for s in blk.spans
                        if s in store.span_by_id
                    ):
                        continue
                vis_by_id[blk.global_id] = blk

            pre_vecs: dict[str, np.ndarray] = {}
            if vis_by_id and (include_project_tree or tree_id_filter):
                ro = self.svc.runtime.readout()
                for bi, blk in enumerate(store.blocks):
                    if blk.global_id in vis_by_id and bi < len(ro.v_sbs):
                        pre_vecs[blk.global_id] = ro.v_sbs[bi]

            effective_stretches: list[Stretch] = []
            visible_links: list[StretchLink] = []
            if vis_by_id and (
                include_stretches or include_project_tree or tree_id_filter or expand_hops > 0
            ):
                effective_stretches, visible_links = _load_merged_stretches_and_links(
                    store,
                    self.svc.sqlite_path,
                    as_of_raw=as_of_raw,
                    vis_ids=set(vis_by_id),
                    ts_pred=_ts_le_as_of,
                )

            forest = None
            if vis_by_id and (include_project_tree or tree_id_filter):
                forest = build_emergent_project_trees(
                    store,
                    self.svc.encode_fn,
                    precomputed_sb_vecs=pre_vecs,
                    stretches=effective_stretches or None,
                    stretch_links=visible_links or None,
                    as_of=as_of_raw,
                )

            seed_ids = {gid for gid in req_sb_ids if gid in vis_by_id}
            has_explicit_seed = bool(req_sb_ids or tree_id_filter)

            if tree_id_filter and forest is not None:
                def _find_node(nodes):
                    for n in nodes:
                        if n.tree_id == tree_id_filter:
                            return n
                        hit = _find_node(n.children)
                        if hit is not None:
                            return hit
                    return None

                matched_node = _find_node(forest.trees)
                if matched_node is not None:
                    seed_ids.update(gid for gid in matched_node.active_sb_ids if gid in vis_by_id)

            if has_explicit_seed:
                selected_ids = set(seed_ids)
                stretch_by_id = {st.stretch_id: st for st in effective_stretches}
                sb_to_stretches: dict[str, list[Stretch]] = {}
                for st in effective_stretches:
                    for mid in st.member_sb_ids:
                        sb_to_stretches.setdefault(mid, []).append(st)

                frontier = set(selected_ids)
                for _ in range(expand_hops):
                    nxt: set[str] = set()
                    for gid in frontier:
                        blk = vis_by_id.get(gid)
                        if blk is None:
                            continue
                        for nb in (
                            *blk.after,
                            *blk.continued_by,
                            *blk.updates,
                            *blk.updated_by,
                            *blk.contradicts,
                            *blk.contradicted_by,
                        ):
                            if nb in vis_by_id and nb not in selected_ids:
                                nxt.add(nb)
                        for st in sb_to_stretches.get(gid, ()):
                            for mid in (*st.member_sb_ids, *st.revises_sb_ids):
                                if mid in vis_by_id and mid not in selected_ids:
                                    nxt.add(mid)
                    selected_ids.update(nxt)
                    frontier = nxt

                if expand_hops >= 1 and visible_links and stretch_by_id:
                    touched_st_ids = {
                        st.stretch_id
                        for gid in selected_ids
                        for st in sb_to_stretches.get(gid, ())
                    }
                    for lk in visible_links:
                        if lk.link_kind != "CROSS_SESSION_BRIDGE":
                            continue
                        other_id = (
                            lk.stretch_b_id
                            if lk.stretch_a_id in touched_st_ids and lk.stretch_b_id not in touched_st_ids
                            else (
                                lk.stretch_a_id
                                if lk.stretch_b_id in touched_st_ids and lk.stretch_a_id not in touched_st_ids
                                else None
                            )
                        )
                        if other_id and other_id in stretch_by_id:
                            selected_ids.update(
                                mid
                                for mid in stretch_by_id[other_id].member_sb_ids
                                if mid in vis_by_id
                            )
            else:
                selected_ids = set(vis_by_id.keys())

            if start_ep is not None or end_ep is not None:
                windowed: set[str] = set()
                for gid in selected_ids:
                    blk = vis_by_id[gid]
                    occ_str = blk.occurred_at_hint or blk.timestamp
                    dt = parse_iso_utc(occ_str) if occ_str else None
                    if dt is None:
                        windowed.add(gid)
                        continue
                    ep = dt.timestamp()
                    if (start_ep is None or ep >= start_ep) and (end_ep is None or ep <= end_ep):
                        windowed.add(gid)
                selected_ids = windowed

            ordered_gids = sorted(
                selected_ids,
                key=lambda g: (
                    str(vis_by_id[g].occurred_at_hint or vis_by_id[g].timestamp or ""),
                    _sb_num(g),
                ),
            )[:max_blocks]
            ordered_set = set(ordered_gids)

            redact_span_text = build_colocated_span_redactor(store) if include_spans else None
            sealed_sids = store.sealed_span_ids
            spans_by_out_id: dict[str, dict[str, Any]] = {}
            spans_out: list[dict[str, Any]] = []
            if include_spans and redact_span_text is not None:
                seen_span_ids: set[str] = set()
                for gid in ordered_gids:
                    for sid in vis_by_id[gid].spans:
                        if sid in seen_span_ids or sid in sealed_sids or sid not in store.span_by_id:
                            continue
                        seen_span_ids.add(sid)
                        sp = store.span_by_id[sid]
                        if as_of_ep is not None and sp.timestamp and not _ts_le_as_of(sp.timestamp):
                            continue
                        redacted_txt = (redact_span_text(sp) or "").strip()
                        if not redacted_txt or FORGET_DIRECTIVE_GUARD_RE.search(redacted_txt):
                            continue
                        clean_txt = scrub_egress_text(
                            redacted_txt,
                            trust_zone="cloud",
                            redact_credentials=True,
                            redact_pii=False,
                        )
                        sp_entry = {
                            "span_id": sp.span_id,
                            "msg_id": sp.msg_id,
                            "session_id": sp.session_id,
                            "role": sp.role,
                            "speaker": sp.speaker,
                            "timestamp": sp.timestamp if sp.time_given else "",
                            "time_given": bool(sp.time_given),
                            "source_kind": sp.source_kind,
                            "full_text": clean_txt,
                        }
                        spans_by_out_id[sid] = sp_entry
                        spans_out.append(sp_entry)

            blocks_out: list[dict[str, Any]] = []
            for gid in ordered_gids:
                blk = vis_by_id[gid]
                visible_blk_spans = (
                    [sid for sid in blk.spans if sid in spans_by_out_id]
                    if include_spans
                    else [sid for sid in blk.spans if sid not in sealed_sids]
                )
                blocks_out.append(
                    {
                        "global_id": blk.global_id,
                        "session_id": blk.session_id,
                        "text": blk.text,
                        "timestamp": blk.timestamp,
                        "occurred_at_hint": blk.occurred_at_hint,
                        "standing": bool(blk.standing),
                        "facets": list(blk.facets),
                        "spans": visible_blk_spans,
                        "after": [x for x in blk.after if x in vis_by_id],
                        "updates": [x for x in blk.updates if x in vis_by_id],
                        "updated_by": [x for x in blk.updated_by if x in vis_by_id],
                        "contradicts": [x for x in blk.contradicts if x in vis_by_id],
                        "contradicted_by": [x for x in blk.contradicted_by if x in vis_by_id],
                        "is_seed": gid in seed_ids,
                    }
                )

            stretches_out: list[dict[str, Any]] = []
            selected_stretch_ids: set[str] = set()
            if include_stretches:
                rel_stretches = sorted(
                    (
                        st
                        for st in effective_stretches
                        if any(mid in ordered_set for mid in st.member_sb_ids)
                    ),
                    key=lambda s: (s.occurred_start or "", s.occurred_end or "", s.stretch_id),
                )
                for st in rel_stretches:
                    selected_stretch_ids.add(st.stretch_id)
                    stretches_out.append(
                        {
                            "stretch_id": st.stretch_id,
                            "head_sb_id": st.head_sb_id,
                            "tail_sb_id": st.tail_sb_id,
                            "member_sb_ids": [m for m in st.member_sb_ids if m in vis_by_id],
                            "revises_sb_ids": [m for m in st.revises_sb_ids if m in vis_by_id],
                            "session_ids": list(st.session_ids),
                            "is_closed": bool(st.is_closed),
                            "is_process_bearing": bool(st.is_process_bearing),
                            "stretch_summary": st.stretch_summary,
                            "arc_type": st.arc_type,
                            "operator_tags": list(st.operator_tags),
                            "slot_expectation": st.slot_expectation,
                            "slot_rupture": st.slot_rupture,
                            "slot_diagnosis": st.slot_diagnosis,
                            "slot_operator": st.slot_operator,
                            "occurred_start": st.occurred_start,
                            "occurred_end": st.occurred_end,
                            "known_at": st.known_at,
                        }
                    )

            links_out: list[dict[str, Any]] = []
            if include_stretches and selected_stretch_ids:
                for lk in visible_links:
                    if (
                        lk.stretch_a_id in selected_stretch_ids
                        or lk.stretch_b_id in selected_stretch_ids
                    ):
                        links_out.append(
                            {
                                "link_id": lk.link_id,
                                "stretch_a_id": lk.stretch_a_id,
                                "stretch_b_id": lk.stretch_b_id,
                                "link_kind": lk.link_kind,
                                "confidence": round(float(lk.confidence), 4),
                                "slot_alignment": dict(lk.slot_alignment or {}),
                                "rationale": lk.rationale,
                                "derived_known_at": lk.derived_known_at,
                            }
                        )

            trees_out: list[dict[str, Any]] = []
            cross_tree_analogies_out: list[dict[str, Any]] = []
            if include_project_tree and forest is not None:
                matched_tids: set[str] = set()
                for node in forest.trees:
                    if tree_id_filter and node.tree_id != tree_id_filter and not any(
                        c.tree_id == tree_id_filter for c in node.children
                    ):
                        continue
                    if not has_explicit_seed or any(gid in ordered_set for gid in node.active_sb_ids):
                        matched_tids.add(node.tree_id)
                        trees_out.append(node.to_dict())
                for an in forest.cross_tree_analogies:
                    if not matched_tids or any(
                        t in matched_tids for t in (*an["tree_a_ids"], *an["tree_b_ids"])
                    ):
                        cross_tree_analogies_out.append(an)

        return {
            "engine_mode": "truespan_v41",
            "user_id": user_id,
            "as_of": as_of_raw,
            "requested_sb_ids": req_sb_ids,
            "matched_seed_count": len(seed_ids),
            "blocks": blocks_out,
            "spans": spans_out,
            "stretches": stretches_out,
            "stretch_links": links_out,
            "project_trees": trees_out,
            "cross_tree_analogies": cross_tree_analogies_out,
            "read_tier": enforced_read_tier or "full",
        }
