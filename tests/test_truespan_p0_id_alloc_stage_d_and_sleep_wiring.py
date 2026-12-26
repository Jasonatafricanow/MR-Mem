"""Regression tests for P0 ID allocation, Stage-D sibling preservation, and sleep Phase 2 wiring.

Covers:
1. P0-A: Strictly monotonic collision-free `N<k>` allocation across dedup/purge gaps & rollovers.
2. P0-B: Preserving `stage_d_sibling` (and incoming governance edges) across `commit_window`
   incremental updates (`ON CONFLICT DO UPDATE`) and full-sync fallback (`_sync_store_to_conn`).
3. BP-01: Wiring `consolidate_sleep_stretches()` into `sleep(discover_inspirations=True)` with
   H1-before-persist FK safety, immediate link propagation to inspiration discovery, and
   idempotent watermarked backfill.
4. BP-03: Fail-closed behavior when `sleep_llm_fn is None` (zero pseudo-accepts, zero permanent
   rejection-ledger poisoning, and no premature watermark advancement).
5. BP-02: Deferred-compile Stage-2 settlement during `sleep()` prefers zero-cash `sleep_llm_fn`
   in `deterministic` mode to retain `standing`/`updates`/`forgets` governance edges, with
   fail-soft deterministic fallback on transient LLM errors.
"""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mr_mem_aml.truespan.engine import StoredSB
from mr_mem_aml.truespan.inspiration_trigger import discover_sleep_inspirations
from mr_mem_aml.truespan.runtime_modes import local_ngram_encode
from mr_mem_aml.truespan.service import TrueSpanV41Service
from mr_mem_aml.truespan.stretch import (
    SQLiteStretchStore,
    Stretch,
    consolidate_sleep_stretches,
)


def _enc(texts: list[str]) -> np.ndarray:
    return local_ngram_encode(texts, dim=256)


def _inline_add(
    svc: TrueSpanV41Service,
    *,
    req_id: str,
    session_id: str,
    text: str,
    ts: str,
    summary: str | None = None,
    action: str = "new",
    target_id: str | None = None,
    after: list[str] | None = None,
    updates: list[str] | None = None,
    forgets: list[str] | None = None,
) -> dict[str, Any]:
    item: dict[str, Any] = {
        "action": action,
        "anchors": ["user"],
        "text": summary or text,
    }
    if target_id:
        item["target_id"] = target_id
    if after:
        item["after"] = after
    if updates:
        item["updates"] = updates
    if forgets:
        item["forgets"] = forgets
    return svc.add(
        {
            "user_id": "jason",
            "session_id": session_id,
            "request_id": req_id,
            "messages": [{"role": "user", "content": text, "timestamp": ts}],
            "inline_proposal": {"v": 1, "items": [item]},
        }
    )


def _make_process_stretch(
    *,
    stretch_id: str,
    sb_id: str,
    session_id: str,
    ts: str,
    summary: str,
    rupture: str,
    operator: str,
    sha: str,
    arc_type: str = "SILENT_BLINDSPOT",
    tags: tuple[str, ...] = ("INDEPENDENT_RECEIPT_AUDIT",),
) -> Stretch:
    return Stretch(
        stretch_id=stretch_id,
        head_sb_id=sb_id,
        tail_sb_id=sb_id,
        member_sb_ids=(sb_id,),
        session_ids=(session_id,),
        occurred_start=ts,
        occurred_end=ts,
        known_at=ts,
        is_closed=True,
        is_process_bearing=True,
        stretch_summary=summary,
        arc_type=arc_type,
        operator_tags=tags,
        slot_expectation="表层探针信号与下游真实消费状态保持一致",
        slot_rupture=rupture,
        slot_diagnosis="单一代理探针未穿透下游终端消费回执",
        slot_operator=operator,
        stretch_sha256=sha,
    )


# ---------------------------------------------------------------------------
# 1. P0-A: Monotonic collision-free global_id allocation across dedup/purge gaps
# ---------------------------------------------------------------------------


def test_global_id_allocator_skips_dedup_gaps_for_new_and_rollover(tmp_path: Path) -> None:
    """After dedup/purge creates gaps (count < max_N), new SBs and rollovers never overwrite."""
    db_path = tmp_path / "gap_alloc.sqlite"
    svc = TrueSpanV41Service(
        sqlite_path=db_path,
        compile_profile="companion",
        encode_fn=_enc,
        vector_dim=256,
        add_fallback_mode="deterministic",
        sleep_llm_fn=None,
        max_spans_per_sb=2,
    )
    try:
        for i in range(1, 6):
            res = _inline_add(
                svc,
                req_id=f"seed-{i}",
                session_id="sess-gap",
                text=f"初始记忆条目编号 {i}：保留唯一标记 TOKEN_KEEP_{i}",
                ts=f"2026-12-10T10:0{i}:00Z",
            )
            assert res["touched_ids"] == [f"N{i}"]
    finally:
        svc.close()

    # Simulate W_DEDUP removing N2 and N3 while N4 and N5 survive (count=3, max_N=5)
    conn = svc.repo._connect()
    try:
        conn.execute("BEGIN IMMEDIATE;")
        conn.execute("DELETE FROM semantic_blocks WHERE global_id IN ('N2', 'N3');")
        conn.execute(
            "DELETE FROM embed_vectors WHERE entity_kind='sb' AND entity_id IN ('N2', 'N3');"
        )
        remaining = conn.execute(
            "SELECT global_id FROM semantic_blocks ORDER BY sb_ord ASC;"
        ).fetchall()
        for new_ord, row in enumerate(remaining):
            conn.execute(
                "UPDATE semantic_blocks SET sb_ord = ? WHERE global_id = ?;",
                (new_ord, row["global_id"]),
            )
            conn.execute(
                "UPDATE embed_vectors SET entity_ord = ? "
                "WHERE entity_kind = 'sb' AND entity_id = ?;",
                (new_ord, row["global_id"]),
            )
        conn.execute("COMMIT;")
    finally:
        conn.close()

    svc2 = TrueSpanV41Service(
        sqlite_path=db_path,
        compile_profile="companion",
        encode_fn=_enc,
        vector_dim=256,
        add_fallback_mode="deterministic",
        sleep_llm_fn=None,
        max_spans_per_sb=2,
    )
    try:
        assert [b.global_id for b in svc2.runtime.store.blocks] == ["N1", "N4", "N5"]

        # New block must allocate N6 (NOT N4!) and preserve N4 & N5 intact
        r_new = _inline_add(
            svc2,
            req_id="after-gap-new",
            session_id="sess-gap",
            text="去重之后写入的新记忆 NEW_POST_GAP_BLOCK",
            ts="2026-12-11T10:00:00Z",
        )
        assert r_new["touched_ids"] == ["N6"]
        assert "TOKEN_KEEP_4" in svc2.runtime.store.block_by_id["N4"].text
        assert "TOKEN_KEEP_5" in svc2.runtime.store.block_by_id["N5"].text

        # Under Append-Only Immutable SB contract, each extend forks a new SB with after=["N4"]
        r_ext1 = _inline_add(
            svc2,
            req_id="ext-n4-1",
            session_id="sess-gap",
            text="补充 N4 的第二条证据 SPAN_TWO",
            summary="初始记忆条目编号 4：保留唯一标记 TOKEN_KEEP_4 并补充第二条证据",
            ts="2026-12-11T10:05:00Z",
            action="extend",
            target_id="N4",
        )
        assert r_ext1["touched_ids"] == ["N7"]
        assert svc2.runtime.store.block_by_id["N7"].after == ["N4"]

        r_fork = _inline_add(
            svc2,
            req_id="ext-n4-rollover",
            session_id="sess-gap",
            text="超过 max_spans_per_sb=2 触发滚动分叉的新增证据 ROLLOVER_FORK",
            summary="由 N4 滚动分叉出的新块内容",
            ts="2026-12-11T10:10:00Z",
            action="extend",
            target_id="N4",
        )
        assert r_fork["touched_ids"] == ["N8"]
        assert svc2.runtime.store.block_by_id["N8"].after == ["N4"]
        assert len(svc2.runtime.store.blocks) == 6
        assert all(v == 0 for v in svc2.repo.verify_integrity().values())
    finally:
        svc2.close()


# ---------------------------------------------------------------------------
# 2. P0-B: Preserve stage_d_sibling & incoming edges across incremental & fallback sync
# ---------------------------------------------------------------------------


def test_stage_d_sibling_preserved_on_commit_window_fallback_and_incremental_extend(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Neither incremental SB extend nor commit_window fallback may wipe stage_d_sibling."""
    db_path = tmp_path / "stage_d_preserve.sqlite"
    svc = TrueSpanV41Service(
        sqlite_path=db_path,
        compile_profile="work",
        encode_fn=_enc,
        vector_dim=256,
        add_fallback_mode="deterministic",
        sleep_llm_fn=None,
    )
    try:
        r1 = _inline_add(
            svc,
            req_id="sd-1",
            session_id="sess-1",
            text="网关超时重试第一阶段观察记录",
            ts="2026-12-01T10:00:00Z",
        )
        r2 = _inline_add(
            svc,
            req_id="sd-2",
            session_id="sess-1",
            text="网关超时重试第二阶段跟进记录",
            ts="2026-12-02T10:00:00Z",
            after=r1["touched_ids"],
        )
        r3 = _inline_add(
            svc,
            req_id="sd-3",
            session_id="sess-2",
            text="网关超时重试第三阶段跨会话结论",
            ts="2026-12-03T10:00:00Z",
            after=r2["touched_ids"],
        )
        assert (r1["touched_ids"][0], r2["touched_ids"][0], r3["touched_ids"][0]) == (
            "N1",
            "N2",
            "N3",
        )

        # Persist Stage-D sibling clique among (0, 1, 2) -> 6 directed sibling edges
        svc.runtime._cached_stage_d_siblings = {0: {1, 2}, 1: {0, 2}, 2: {0, 1}}
        svc.repo.save_sleep_patch(
            svc.runtime.store,
            window_id="W_SLEEP_CONSOLIDATE",
            compile_profile="work",
            stage_d_siblings=svc.runtime._cached_stage_d_siblings,
        )

        def _edge_counts() -> dict[str, int]:
            c = svc.repo._connect()
            try:
                return {
                    str(r["edge_kind"]): int(r["c"])
                    for r in c.execute(
                        "SELECT edge_kind, COUNT(*) AS c FROM governance_edges GROUP BY edge_kind;"
                    ).fetchall()
                }
            finally:
                c.close()

        before = _edge_counts()
        assert before["stage_d_sibling"] == 6
        assert before["after"] == 2

        # Case A: Extending N1 (which is dst_id of N2->N1 after & stage_d_sibling edges)
        # must NOT fire ON DELETE CASCADE on incoming edges.
        _inline_add(
            svc,
            req_id="sd-ext-n1",
            session_id="sess-1",
            text="补充 N1 第一阶段的超时参数细节",
            summary="网关超时重试第一阶段观察记录（已补充超时参数细节）",
            ts="2026-12-04T10:00:00Z",
            action="extend",
            target_id="N1",
        )
        after_ext = _edge_counts()
        assert after_ext["stage_d_sibling"] == 6
        assert after_ext["after"] == 3

        # Case B: Force commit_window to take the full-sync fallback (`did_inc == False`)
        monkeypatch.setattr(svc.repo, "_sync_incremental_window_to_conn", lambda *a, **kw: False)
        r4 = _inline_add(
            svc,
            req_id="sd-fallback-4",
            session_id="sess-3",
            text="触发全量回退同步的新增记忆块",
            ts="2026-12-05T10:00:00Z",
        )
        assert r4["touched_ids"] == ["N5"]

        after_fallback = _edge_counts()
        assert after_fallback["stage_d_sibling"] == 6
        assert after_fallback["after"] == 3
        assert all(v == 0 for v in svc.repo.verify_integrity().values())
    finally:
        svc.close()


# ---------------------------------------------------------------------------
# 3. BP-01: Sleep stretch consolidation wired with H1-before-persist & backfill
# ---------------------------------------------------------------------------


def test_sleep_consolidates_stretch_links_backfills_and_is_idempotent(tmp_path: Path) -> None:
    """sleep(discover_inspirations=True) runs consolidate_sleep_stretches, backfills when
    new_active_sbs==0, feeds links into inspiration discovery, and is 0-LLM on repeat."""
    db_path = tmp_path / "bp01_wiring.sqlite"
    llm_prompts: list[str] = []

    def _sleep_llm(prompt: str) -> str:
        llm_prompts.append(prompt)
        if "pair_id" in prompt or "P1" in prompt:
            return json.dumps(
                [
                    {
                        "pair_id": "P1",
                        "verdict": "ACCEPT",
                        "confidence": 0.93,
                        "slot_alignment": {
                            "rupture": "表层代理探针均掩盖下游真实停滞",
                            "operator": "独立回执对账守卫",
                        },
                        "rationale": "两处跨领域排障均通过独立回执对账消除了代理盲区",
                    }
                ],
                ensure_ascii=False,
            )
        return json.dumps(
            [
                {
                    "cand_id": "C1",
                    "verdict": "ACCEPT",
                    "content": (
                        "两处不同模块的排障都遇到了表层探针与下游状态脱节，"
                        "或许值得排查其他链路是否也缺独立回执核验？"
                    ),
                    "reason": "verified structural analogy",
                }
            ],
            ensure_ascii=False,
        )

    svc = TrueSpanV41Service(
        sqlite_path=db_path,
        compile_profile="work",
        encode_fn=_enc,
        vector_dim=256,
        add_fallback_mode="deterministic",
        compile_fn=None,
        sleep_llm_fn=_sleep_llm,
        sleep_llm_model="mock-zero-cash-sleep",
    )
    try:
        r1 = _inline_add(
            svc,
            req_id="st-1",
            session_id="sess-net",
            text="北岸海洋传感浮标声呐链路表层心跳正常但底层采样帧已停滞，改用独立回执校验修复。",
            ts="2026-12-01T10:00:00Z",
        )
        r2 = _inline_add(
            svc,
            req_id="st-2",
            session_id="sess-fin",
            text="冷链医药温控冷库清算批处理返回状态码正常但终端出库积压，引入独立回执对账守卫修复。",
            ts="2026-12-05T10:00:00Z",
        )
        sb1, sb2 = r1["touched_ids"][0], r2["touched_ids"][0]

        stretch_repo = SQLiteStretchStore(db_path)
        stretch_repo.upsert_stretches(
            [
                _make_process_stretch(
                    stretch_id="ST_NET",
                    sb_id=sb1,
                    session_id="sess-net",
                    ts="2026-12-01T10:00:00Z",
                    summary="海洋传感浮标声呐链路表层心跳失真并补建独立回执对账守卫",
                    rupture="表层代理探针与真实下游积压状态脱节引发静默漏报",
                    operator="引入下游独立回执对账守卫拦截假健康信号",
                    sha="sha_bp01_net",
                ),
                _make_process_stretch(
                    stretch_id="ST_FIN",
                    sb_id=sb2,
                    session_id="sess-fin",
                    ts="2026-12-05T10:00:00Z",
                    summary="医药冷链清算批处理状态码失真并补建独立回执对账守卫",
                    rupture="表层代理探针与真实下游积压状态脱节引发静默漏报",
                    operator="引入下游独立回执对账守卫拦截假健康信号",
                    sha="sha_bp01_fin",
                ),
            ]
        )
        assert stretch_repo.load_stretch_links() == []

        # Pre-advance ONLY discovery watermark (simulating an upgraded DB with 0 new SBs)
        svc.get_inspiration_store().set_discovery_watermark_sb_ids(
            [sb1, sb2], now="2026-12-06T00:00:00Z"
        )

        # First sleep backfills stretch_links even with new_active_sbs == 0, & discovers inspiration
        sl1 = svc.sleep(
            {
                "discover_inspirations": True,
                "inspiration_mode": "dream",
                "now": "2026-12-08T00:00:00Z",
            }
        )
        assert sl1["healthy"] is True
        rep1 = sl1["inspiration_report"]
        assert rep1["new_active_sbs"] == 0
        assert rep1["stretch_links_created"] == 1
        assert rep1["stretch_links_total"] == 1
        assert rep1["stretch_llm_calls"] == 1
        assert rep1["discovered_materials"] == 1
        assert len(stretch_repo.load_stretch_links()) == 1

        # Second repeat sleep with no new SBs must make ZERO LLM calls
        calls_after_1 = len(llm_prompts)
        sl2 = svc.sleep(
            {
                "discover_inspirations": True,
                "inspiration_mode": "dream",
                "now": "2026-12-09T00:00:00Z",
            }
        )
        rep2 = sl2["inspiration_report"]
        assert rep2["stretch_links_created"] == 0
        assert rep2["discovered_materials"] == 0
        assert len(llm_prompts) == calls_after_1
    finally:
        svc.close()


def test_sleep_stretch_links_respect_live_h1_forgets_before_persist(tmp_path: Path) -> None:
    """If an underlying SB is forgotten concurrently while sleep stretch LLM is in flight,
    the stale stretch link is dropped before SQLite upsert (0 FK errors, 0 stale links)."""
    db_path = tmp_path / "bp01_h1_race.sqlite"
    entered = threading.Event()
    release = threading.Event()

    def _blocking_sleep_llm(prompt: str) -> str:
        if "P1" in prompt:
            entered.set()
            release.wait(timeout=5.0)
            return json.dumps(
                [
                    {
                        "pair_id": "P1",
                        "verdict": "ACCEPT",
                        "confidence": 0.95,
                        "slot_alignment": {},
                        "rationale": "matched before concurrent forgets",
                    }
                ]
            )
        return "[]"

    svc = TrueSpanV41Service(
        sqlite_path=db_path,
        compile_profile="work",
        encode_fn=_enc,
        vector_dim=256,
        add_fallback_mode="deterministic",
        compile_fn=None,
        sleep_llm_fn=_blocking_sleep_llm,
    )
    try:
        r1 = _inline_add(
            svc,
            req_id="race-1",
            session_id="sess-r1",
            text="海港潮汐监测浮标声呐链路探针失真并采用独立回执对账。",
            ts="2026-12-01T10:00:00Z",
        )
        r2 = _inline_add(
            svc,
            req_id="race-2",
            session_id="sess-r2",
            text="冷链仓储温控清算队列状态码失真并采用独立回执对账。",
            ts="2026-12-05T10:00:00Z",
        )
        sb1, sb2 = r1["touched_ids"][0], r2["touched_ids"][0]
        stretch_repo = SQLiteStretchStore(db_path)
        stretch_repo.upsert_stretches(
            [
                _make_process_stretch(
                    stretch_id="ST_R1",
                    sb_id=sb1,
                    session_id="sess-r1",
                    ts="2026-12-01T10:00:00Z",
                    summary="海港浮标探针失真并采用独立回执对账",
                    rupture="表层代理探针与真实下游积压状态脱节引发静默漏报",
                    operator="引入下游独立回执对账守卫拦截假健康信号",
                    sha="sha_race_1",
                ),
                _make_process_stretch(
                    stretch_id="ST_R2",
                    sb_id=sb2,
                    session_id="sess-r2",
                    ts="2026-12-05T10:00:00Z",
                    summary="冷链仓储状态码失真并采用独立回执对账",
                    rupture="表层代理探针与真实下游积压状态脱节引发静默漏报",
                    operator="引入下游独立回执对账守卫拦截假健康信号",
                    sha="sha_race_2",
                ),
            ]
        )

        out: dict[str, Any] = {}
        err: list[BaseException] = []

        def _run() -> None:
            try:
                out.update(
                    svc.sleep(
                        {
                            "discover_inspirations": True,
                            "inspiration_mode": "dream",
                            "now": "2026-12-08T00:00:00Z",
                        }
                    )
                )
            except BaseException as exc:  # noqa: BLE001
                err.append(exc)

        th = threading.Thread(target=_run, daemon=True)
        th.start()
        assert entered.wait(timeout=5.0), "sleep stretch LLM was not invoked"

        # Concurrently forget sb1 while stretch verification is in flight
        _inline_add(
            svc,
            req_id="race-forget",
            session_id="sess-r1",
            text="请忘掉刚才那条海港浮标记录。",
            ts="2026-12-08T01:00:00Z",
            forgets=[sb1],
        )
        release.set()
        th.join(timeout=10.0)

        assert not err, f"sleep raised: {err}"
        assert out["healthy"] is True
        assert out["inspiration_report"]["stretch_links_created"] == 0
        assert stretch_repo.load_stretch_links() == []
    finally:
        release.set()
        svc.close()


# ---------------------------------------------------------------------------
# 4. BP-03: Fail-closed when sleep_llm_fn is None (0 pseudo-accept, 0 poisoning)
# ---------------------------------------------------------------------------


def test_no_sleep_llm_fail_closed_no_pseudo_accept_and_no_ledger_poisoning(
    tmp_path: Path,
) -> None:
    """When llm_fn is None (default), neither inspirations nor stretch pairs pseudo-accept
    or poison rejection ledgers, and watermarks remain unadvanced until a sleep LLM arrives."""
    db_path = tmp_path / "bp03_fail_closed.sqlite"
    svc = TrueSpanV41Service(
        sqlite_path=db_path,
        compile_profile="work",
        encode_fn=_enc,
        vector_dim=256,
        add_fallback_mode="deterministic",
        compile_fn=None,
        sleep_llm_fn=None,
    )
    try:
        r1 = _inline_add(
            svc,
            req_id="nollm-1",
            session_id="sess-a",
            text="声呐阵列采样代理探针失真导致静默丢帧，采用独立回执守卫修复。",
            ts="2026-12-01T10:00:00Z",
        )
        r2 = _inline_add(
            svc,
            req_id="nollm-2",
            session_id="sess-b",
            text="冷链出库清算队列探针失真导致静默积压，采用独立回执守卫修复。",
            ts="2026-12-03T10:00:00Z",
        )
        r3 = _inline_add(
            svc,
            req_id="nollm-3",
            session_id="sess-c",
            text="发电厂巡检遥测网关探针失真导致静默漏报，采用独立回执守卫修复。",
            ts="2026-12-05T10:00:00Z",
        )
        sb1, sb2, sb3 = r1["touched_ids"][0], r2["touched_ids"][0], r3["touched_ids"][0]
        stretch_repo = SQLiteStretchStore(db_path)
        stretches = [
            _make_process_stretch(
                stretch_id="ST_NL1",
                sb_id=sb1,
                session_id="sess-a",
                ts="2026-12-01T10:00:00Z",
                summary="声呐阵列采样代理探针失真并采用独立回执守卫",
                rupture="表层代理探针与真实下游积压状态脱节引发静默漏报",
                operator="引入下游独立回执对账守卫拦截假健康信号",
                sha="sha_nl_1",
            ),
            _make_process_stretch(
                stretch_id="ST_NL2",
                sb_id=sb2,
                session_id="sess-b",
                ts="2026-12-03T10:00:00Z",
                summary="冷链出库清算队列探针失真并采用独立回执守卫",
                rupture="表层代理探针与真实下游积压状态脱节引发静默漏报",
                operator="引入下游独立回执对账守卫拦截假健康信号",
                sha="sha_nl_2",
            ),
            _make_process_stretch(
                stretch_id="ST_NL3",
                sb_id=sb3,
                session_id="sess-c",
                ts="2026-12-05T10:00:00Z",
                summary="发电厂巡检遥测网关探针失真并采用独立回执守卫",
                rupture="表层代理探针与真实下游积压状态脱节引发静默漏报",
                operator="引入下游独立回执对账守卫拦截假健康信号",
                sha="sha_nl_3",
            ),
        ]
        stretch_repo.upsert_stretches(stretches)

        # Direct function-level checks: llm_fn=None must skip without writing links or rejections
        c_res = consolidate_sleep_stretches(
            svc.runtime.store,
            stretches,
            _enc,
            llm_fn=None,
            stretch_repo=stretch_repo,
        )
        assert c_res["new_links"] == []
        assert c_res["new_rejected"] == []
        assert c_res["skipped_no_llm"] >= 1
        assert stretch_repo.load_rejected_pair_shas() == set()

        d_res = discover_sleep_inspirations(
            svc.runtime.store,
            stretches,
            inspiration_store=svc.get_inspiration_store(),
            encode_fn=_enc,
            llm_fn=None,
            mode="DREAM",
            now="2026-12-08T00:00:00Z",
        )
        assert d_res["materials"] == []
        assert d_res["funnel"]["skipped_no_llm"] >= 1
        assert svc.get_inspiration_store().load_rejected_sigs() == set()

        # Service-level sleep with sleep_llm_fn=None must NOT pseudo-accept or advance watermarks
        sl_none = svc.sleep(
            {
                "discover_inspirations": True,
                "inspiration_mode": "dream",
                "now": "2026-12-08T00:00:00Z",
            }
        )
        rep_none = sl_none["inspiration_report"]
        assert rep_none["discovered_materials"] == 0
        assert rep_none["pending_materials"] == 0
        assert rep_none["skipped_no_llm"] >= 1
        assert svc.get_inspiration_store().get_discovery_watermark_sb_ids() == set()
        assert svc.get_inspiration_store().get_stretch_consolidation_watermark_sb_ids() == set()
    finally:
        svc.close()


# ---------------------------------------------------------------------------
# 5. BP-02: Deferred compile sleep settlement prefers sleep_llm_fn & fails soft
# ---------------------------------------------------------------------------


def test_defer_compile_sleep_prefers_sleep_llm_for_governance_edges_and_fails_soft(
    tmp_path: Path,
) -> None:
    """In add_fallback_mode='deterministic' (compile_fn=None), sleep() drains deferred windows
    through sleep_llm_fn to preserve standing/updates governance edges, and fails soft on errors."""
    db_path = tmp_path / "bp02_defer_sleep_llm.sqlite"
    sleep_calls: list[str] = []

    def _sleep_compiler(prompt: str) -> str:
        sleep_calls.append(prompt)
        win_section = prompt.split("## WINDOW_SPANS", 1)[-1]
        sids = list(dict.fromkeys(re.findall(r"\bM\d+\.\d+\b", win_section)))
        analysis = ", ".join(sids) + " -> B1 | sleep_llm governance compile"
        blocks = [
            {
                "id": "B1",
                "text": "用户已将咖啡偏好永久改为手冲浅烘，覆盖旧偏好 N1",
                "spans": sids,
                "standing": True,
                "after": [],
                "updates": ["N1"],
                "forgets": [],
                "contradicts": [],
                "facets": ["preference"],
            }
        ]
        return f"ANALYSIS:\n{analysis}\n\nJSON:\n{json.dumps(blocks, ensure_ascii=False)}"

    svc = TrueSpanV41Service(
        sqlite_path=db_path,
        compile_profile="companion",
        encode_fn=_enc,
        vector_dim=256,
        add_fallback_mode="deterministic",
        compile_fn=None,
        sleep_llm_fn=_sleep_compiler,
        sleep_llm_model="mock-sleep-primary",
    )
    try:
        r0 = _inline_add(
            svc,
            req_id="pref-old",
            session_id="sess-pref",
            text="我平时最喜欢喝深烘拿铁。",
            ts="2026-12-01T09:00:00Z",
        )
        assert r0["touched_ids"] == ["N1"]

        # Stage 1: defer_compile=True stays fast & pending_batch (0 LLM calls at add time)
        r_def = svc.add(
            {
                "user_id": "jason",
                "session_id": "sess-pref",
                "request_id": "pref-update-defer",
                "defer_compile": True,
                "messages": [
                    {
                        "role": "user",
                        "timestamp": "2026-12-10T09:00:00Z",
                        "content": "以后别再提深烘拿铁了，我现在长期只喝手冲浅烘咖啡。",
                    }
                ],
            }
        )
        assert r_def["status"] == "committed"
        assert r_def["compile_status"] == "pending_batch"
        assert len(sleep_calls) == 0

        # Stage 2 during sleep(): uses sleep_llm_fn, preserving standing=True & updates=["N1"]
        sl = svc.sleep({})
        assert sl["healthy"] is True
        def_rep = sl["deferred_compile"]
        assert def_rep["compiled_windows"] == 1
        assert def_rep["compiled_via_llm"] == 1
        assert def_rep["compiled_via_deterministic"] == 0
        assert def_rep["remaining_pending"] == 0
        assert len(sleep_calls) == 1

        new_sb: StoredSB = svc.runtime.store.block_by_id["N2"]
        assert new_sb.standing is True
        assert new_sb.updates == ["N1"]

        conn = svc.repo._connect()
        try:
            upd_rows = conn.execute(
                "SELECT src_id, dst_id FROM governance_edges WHERE edge_kind = 'updates';"
            ).fetchall()
        finally:
            conn.close()
        assert [(r["src_id"], r["dst_id"]) for r in upd_rows] == [("N2", "N1")]

        # Fail-soft: if sleep_llm_fn raises, sleep() degrades cleanly to deterministic fallback
        def _failing_sleep_llm(prompt: str) -> str:
            raise RuntimeError("primary and fallback sleep endpoints unreachable")

        svc.sleep_llm_fn = _failing_sleep_llm
        svc.add(
            {
                "user_id": "jason",
                "session_id": "sess-pref",
                "request_id": "pref-failsoft-defer",
                "defer_compile": True,
                "messages": [
                    {
                        "role": "user",
                        "timestamp": "2026-12-11T09:00:00Z",
                        "content": "顺便记一下周末去爬山带防风外套。",
                    }
                ],
            }
        )
        sl_fb = svc.sleep({})
        assert sl_fb["healthy"] is True
        assert sl_fb["deferred_compile"]["compiled_windows"] == 1
        assert sl_fb["deferred_compile"]["compiled_via_deterministic"] == 1
        assert sl_fb["deferred_compile"]["remaining_pending"] == 0
        assert all(v == 0 for v in svc.repo.verify_integrity().values())
    finally:
        svc.close()
