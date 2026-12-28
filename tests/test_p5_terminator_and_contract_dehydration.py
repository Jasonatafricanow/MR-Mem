"""Unit tests for P5: Memory-side terminator (`happened`/`settles`), `retracts` vs
`updates`/`forgets`, zero-new-table SQLite migration, `LCE_FROZEN §4.1` readout purity,
and `contract.py` dehydration."""

from __future__ import annotations

import ast
import json
import re
import sqlite3
from pathlib import Path

import pytest

from mr_mem_aml.truespan import contract as contract_mod
from mr_mem_aml.truespan.body_proposal import (
    ADMISSION_PATH_FAST,
    admit_or_fallback,
    build_body_piggyback_instruction,
    estimate_prompt_tokens,
)
from mr_mem_aml.truespan.contract import (
    STATIC_SYSTEM_PREFIX_END,
    CompiledSB,
    ContractViolation,
    build_window_prompt,
    lint_sb_text,
    parse_and_lock_window,
    split_static_dynamic_prompt,
)
from mr_mem_aml.truespan.purge import _build_store_from_conn
from mr_mem_aml.truespan.runtime_modes import local_ngram_encode
from mr_mem_aml.truespan.segmenter import Span, presegment_messages
from mr_mem_aml.truespan.service import TrueSpanV41Service
from mr_mem_aml.truespan.storage_sqlite import SQLiteTrueSpanRepository
from mr_mem_aml.truespan.store import snapshot_truespan_store

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
TRUESPAN_ROOT = SRC_ROOT / "mr_mem_aml" / "truespan"

_FORBIDDEN_TERMINATOR_STAMPS = (
    "[OPEN]",
    "[PAST]",
    "[SETTLED]",
    "[RETRACTED]",
    "[open]",
    "[past]",
    "[settled]",
    "[retracted]",
)


def _mk_span(
    idx: int,
    text: str,
    *,
    sess: str = "S1",
    role: str = "user",
    ts: str = "2026-12-01T10:00:00Z",
) -> Span:
    return Span(
        span_id=f"M{idx}.1",
        msg_id=f"M{idx}",
        msg_idx=idx,
        part_idx=1,
        session_id=sess,
        role=role,
        speaker="User" if role == "user" else "Assistant",
        timestamp=ts,
        kind="prose",
        full_text=text,
        source_kind="user_authored",
        time_given=bool(ts),
    )


def test_p5_terminator_settles_and_retracts_sqlite_roundtrip_d2_d3_and_readout_purity(
    tmp_path: Path,
) -> None:
    """Verify `happened` (`open -> past`), `settles`, and `retracts` vs `updates`/`forgets`:
    - Round-trip via `save_store`, `commit_window`, `load_store`, `snapshot`, and `purge`.
    - Surface memory-side tags (`[open]`, `[settled]`, `[retracted]`) in compiler prompts.
    - Trigger D2/D3 strong kernel closure + `raw_deref` and exclude `retracted_by` standing.
    - Emit ZERO `[OPEN]`/`[PAST]`/`[SETTLED]`/`[RETRACTED]` stamps in D4 readout (§4.1).
    """
    db_path = tmp_path / "p5_roundtrip.sqlite"
    svc = TrueSpanV41Service(
        sqlite_path=db_path,
        compile_profile="work",
        encode_fn=local_ngram_encode,
        encoder_id="p5-ngram",
        vector_dim=512,
        decision_filter=None,
    )
    try:
        # Window 1: open intent (N1), standing rule to retract (N2), baseline standing rule (N3)
        r1 = svc.add(
            {
                "request_id": "p5-w1",
                "user_id": "u1",
                "session_id": "S1",
                "messages": [
                    {
                        "role": "user",
                        "timestamp": "2026-12-01T09:00:00Z",
                        "content": "我计划下个月把核心队列服务 aurora_broker 迁移到无锁环形通道。",
                    },
                    {
                        "role": "user",
                        "timestamp": "2026-12-01T09:05:00Z",
                        "content": "另外记一条常驻规则：所有批处理任务一律禁用并发压缩线程。",
                    },
                    {
                        "role": "user",
                        "timestamp": "2026-12-01T09:10:00Z",
                        "content": "另一条常驻规矩：发布前必须通过全量单测与静态检查。",
                    },
                ],
                "raw_compiler_output": json.dumps(
                    {
                        "blocks": [
                            {
                                "id": "B1",
                                "spans": ["M1.1"],
                                "text": "用户计划下个月将核心队列 aurora_broker 迁移至无锁环形通道",
                                "happened": "open",
                            },
                            {
                                "id": "B2",
                                "spans": ["M2.1"],
                                "text": "用户要求所有批处理任务禁用并发压缩线程",
                                "standing": True,
                                "happened": "past",
                            },
                            {
                                "id": "B3",
                                "spans": ["M3.1"],
                                "text": "用户确立发布前必须通过全量单测与静态检查的常驻规矩",
                                "standing": True,
                                "happened": "past",
                            },
                        ],
                        "carry_from": None,
                    },
                    ensure_ascii=False,
                ),
            }
        )
        assert r1["touched_ids"] == ["N1", "N2", "N3"]
        steps_before = "\n".join(svc.runtime.store.active_steps_for_prompt())
        assert "N1 " in steps_before and "[open]" in steps_before

        # Window 2: settle N1 & retract N2 via inline proposal fast-path (0 LLM calls)
        r2 = svc.add(
            {
                "request_id": "p5-w2",
                "user_id": "u1",
                "session_id": "S2",
                "messages": [
                    {
                        "role": "user",
                        "timestamp": "2026-12-15T14:00:00Z",
                        "content": "aurora_broker 无锁环形通道迁移已经正式上线完成验收。",
                    },
                    {
                        "role": "user",
                        "timestamp": "2026-12-15T14:10:00Z",
                        "content": "撤回之前那条禁用并发压缩线程的错误假设，实测并发压缩完全安全。",
                    },
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "settles",
                            "target_id": "N1",
                            "message_indices": [0],
                            "text": "用户确认 aurora_broker 无锁环形通道迁移已正式上线验收",
                            "happened": "past",
                        },
                        {
                            "action": "retracts",
                            "target_id": "N2",
                            "message_indices": [1],
                            "text": "用户撤回此前禁用并发压缩线程的错误假设并确认并发压缩安全",
                            "happened": "past",
                        },
                    ],
                },
            }
        )
        assert r2["admission_path"] == ADMISSION_PATH_FAST
        assert r2["compiler_llm_calls"] == 0
        assert r2["touched_ids"] == ["N4", "N5"]

        # Verify in-memory graph, snapshot, and compiler frontier tags
        st_mem = svc.runtime.store
        assert st_mem.block_by_id["N1"].happened == "open"
        assert st_mem.block_by_id["N1"].settled_by == ["N4"]
        assert st_mem.block_by_id["N4"].happened == "past"
        assert st_mem.block_by_id["N4"].settles == ["N1"]
        # Retracted N2 stays active in history (NOT sealed/archived like `forgets`)
        assert st_mem.block_by_id["N2"].lifecycle == "active"
        assert st_mem.block_by_id["N2"].retracted_by == ["N5"]
        assert st_mem.block_by_id["N5"].retracts == ["N2"]
        assert "M2.1" not in st_mem.sealed_span_ids

        snap = snapshot_truespan_store(st_mem)
        assert snap.block_by_id["N1"].happened == "open"
        assert snap.block_by_id["N1"].settled_by == ["N4"]
        assert snap.block_by_id["N4"].settles == ["N1"]
        assert snap.block_by_id["N2"].retracted_by == ["N5"]
        assert snap.block_by_id["N5"].retracts == ["N2"]

        prompt_lines = st_mem.active_steps_for_prompt()
        line_by_id = {ln.split(" ", 1)[0]: ln for ln in prompt_lines}
        assert "[settled]" in line_by_id["N1"]
        assert "[retracted]" in line_by_id["N2"]

        # Verify SQLite reload (`load_store` + `purge._build_store_from_conn`) & save_store
        reloaded, _ = svc.repo.load_store()
        assert reloaded.block_by_id["N1"].happened == "open"
        assert reloaded.block_by_id["N1"].settled_by == ["N4"]
        assert reloaded.block_by_id["N4"].happened == "past"
        assert reloaded.block_by_id["N4"].settles == ["N1"]
        assert reloaded.block_by_id["N2"].retracted_by == ["N5"]
        assert reloaded.block_by_id["N5"].retracts == ["N2"]

        conn = svc.repo._connect()
        try:
            purge_store = _build_store_from_conn(conn)
            assert purge_store.block_by_id["N1"].settled_by == ["N4"]
            assert purge_store.block_by_id["N4"].settles == ["N1"]
            assert purge_store.block_by_id["N2"].retracted_by == ["N5"]
            assert purge_store.block_by_id["N5"].retracts == ["N2"]
            assert purge_store.block_by_id["N1"].happened == "open"
        finally:
            conn.close()

        # Also exercise save_store full sync roundtrip
        save_db = tmp_path / "p5_save_store.sqlite"
        repo_save = SQLiteTrueSpanRepository(save_db)
        repo_save.save_store(reloaded, encode_fn=local_ngram_encode)
        reloaded2, _ = repo_save.load_store()
        assert reloaded2.block_by_id["N1"].settled_by == ["N4"]
        assert reloaded2.block_by_id["N5"].retracts == ["N2"]
        assert all(v == 0 for v in repo_save.verify_integrity().values())

        # D2/D3 kernel closure on `settles`: querying N1 pulls N4 with raw_deref=True
        res_settle = svc.search(
            {
                "user_id": "u1",
                "query": "aurora_broker 无锁环形通道 计划",
                "small_corpus_min_cos": 0.05,
            }
        )
        sum_by_id = {s["global_id"]: s for s in res_settle["summaries"]}
        assert "N1" in sum_by_id and "N4" in sum_by_id
        assert sum_by_id["N4"]["raw_deref"] is True
        span_ids_settle = {sp["span_id"] for sp in res_settle["spans"]}
        assert "M4.1" in span_ids_settle  # settling SB's raw span dereferenced
        rc_settle = res_settle["rendered_context"]
        for stamp in _FORBIDDEN_TERMINATOR_STAMPS:
            assert stamp not in rc_settle, f"§4.1 violation: {stamp!r} in rendered_context"

        # D2/D3 kernel closure on `retracts`: querying N2 pulls N5 with raw_deref=True,
        # AND retracted standing N2 is excluded from active standing_blocks (while N3 stays!)
        res_retract = svc.search(
            {
                "user_id": "u1",
                "query": "批处理任务 禁用并发压缩线程",
                "small_corpus_min_cos": 0.05,
            }
        )
        ret_by_id = {s["global_id"]: s for s in res_retract["summaries"]}
        assert "N2" in ret_by_id and "N5" in ret_by_id
        assert ret_by_id["N5"]["raw_deref"] is True
        standing_ids = [b["global_id"] for b in res_retract["standing_blocks"]]
        assert "N2" not in standing_ids
        assert "N3" in standing_ids
        rc_retract = res_retract["rendered_context"]
        for stamp in _FORBIDDEN_TERMINATOR_STAMPS:
            assert stamp not in rc_retract, f"§4.1 violation: {stamp!r} in rendered_context"

        # Purge unrelated span M3.1 preserves N1/N4/N2/N5 terminator edges cleanly
        purge_res = svc.purge({"user_id": "u1", "span_ids": ["M3.1"]})
        assert purge_res["purged_sbs"] == 1
        assert svc.runtime.store.block_by_id["N1"].settled_by == ["N4"]
        assert svc.runtime.store.block_by_id["N2"].retracted_by == ["N5"]
        assert all(v == 0 for v in svc.repo.verify_integrity().values())
    finally:
        svc.close()


def test_p5_legacy_db_migration_zero_new_tables_and_exact_18_ddl_count(tmp_path: Path) -> None:
    """Verify legacy SQLite DB (missing `semantic_blocks.happened` and `'retracts'/'settles'`
    in `governance_edges` CHECK) migrates atomically, keeps strictly 11 passive tables,
    and preserves exact `CREATE TABLE == 18` ratchet across `src/mr_mem_aml/truespan/*.py`."""
    legacy_db = tmp_path / "legacy_pre_p5.sqlite"
    conn = sqlite3.connect(str(legacy_db))
    conn.executescript(
        """
        PRAGMA foreign_keys = ON;
        CREATE TABLE schema_meta (
            meta_key TEXT PRIMARY KEY,
            meta_value TEXT NOT NULL,
            meta_blob BLOB,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE window_commits (
            window_id TEXT PRIMARY KEY,
            window_sha256 TEXT NOT NULL UNIQUE,
            mode TEXT NOT NULL,
            compile_profile TEXT NOT NULL,
            span_count INTEGER NOT NULL,
            touched_sb_ids_json TEXT NOT NULL,
            noop_span_ids_json TEXT NOT NULL,
            raw_compiler_response TEXT NOT NULL DEFAULT '',
            committed_at TEXT NOT NULL
        );
        CREATE TABLE spans (
            span_id TEXT PRIMARY KEY,
            span_ord INTEGER NOT NULL UNIQUE,
            msg_id TEXT NOT NULL,
            msg_idx INTEGER NOT NULL,
            part_idx INTEGER NOT NULL,
            session_id TEXT NOT NULL,
            role TEXT NOT NULL,
            speaker TEXT NOT NULL,
            timestamp TEXT NOT NULL DEFAULT '',
            time_given INTEGER NOT NULL DEFAULT 1,
            kind TEXT NOT NULL,
            source_kind TEXT NOT NULL DEFAULT 'user_authored',
            full_text TEXT NOT NULL,
            is_noop INTEGER NOT NULL DEFAULT 0,
            is_sealed INTEGER NOT NULL DEFAULT 0,
            window_id TEXT REFERENCES window_commits(window_id)
        );
        CREATE TABLE semantic_blocks (
            global_id TEXT PRIMARY KEY,
            sb_ord INTEGER NOT NULL UNIQUE,
            session_id TEXT NOT NULL,
            text TEXT NOT NULL,
            timestamp TEXT NOT NULL DEFAULT '',
            occurred_at_hint TEXT,
            compile_profile TEXT NOT NULL DEFAULT 'companion',
            standing INTEGER NOT NULL DEFAULT 0,
            lifecycle TEXT NOT NULL DEFAULT 'active',
            created_window_id TEXT REFERENCES window_commits(window_id),
            last_extended_window_id TEXT REFERENCES window_commits(window_id)
        );
        CREATE TABLE sb_span_bindings (
            global_id TEXT NOT NULL REFERENCES semantic_blocks(global_id) ON DELETE CASCADE,
            span_id TEXT NOT NULL REFERENCES spans(span_id) ON DELETE CASCADE,
            bind_ord INTEGER NOT NULL,
            bind_origin TEXT NOT NULL DEFAULT 'compiler',
            PRIMARY KEY (global_id, span_id)
        );
        CREATE TABLE sb_facets (
            global_id TEXT NOT NULL REFERENCES semantic_blocks(global_id) ON DELETE CASCADE,
            facet_ord INTEGER NOT NULL DEFAULT 0,
            facet_label TEXT NOT NULL,
            raw_facet_label TEXT NOT NULL DEFAULT '',
            PRIMARY KEY (global_id, facet_label)
        );
        CREATE TABLE governance_edges (
            src_id TEXT NOT NULL REFERENCES semantic_blocks(global_id) ON DELETE CASCADE,
            dst_id TEXT NOT NULL REFERENCES semantic_blocks(global_id) ON DELETE CASCADE,
            edge_kind TEXT NOT NULL
                CHECK (edge_kind IN (
                    'after', 'updates', 'forgets', 'contradicts', 'stage_d_sibling'
                )),
            edge_ord INTEGER NOT NULL DEFAULT 0,
            origin TEXT NOT NULL DEFAULT 'compiler',
            created_at TEXT NOT NULL DEFAULT '',
            PRIMARY KEY (src_id, dst_id, edge_kind)
        );
        CREATE TABLE session_frontiers (
            session_id TEXT PRIMARY KEY,
            last_msg_idx INTEGER NOT NULL DEFAULT 0,
            open_frontier_ids_json TEXT NOT NULL DEFAULT '[]',
            rolled_over_ids_json TEXT NOT NULL DEFAULT '[]',
            pending_span_ids_json TEXT NOT NULL DEFAULT '[]',
            updated_at TEXT NOT NULL
        );
        CREATE TABLE token_df (
            corpus_kind TEXT NOT NULL,
            token TEXT NOT NULL,
            df INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY (corpus_kind, token)
        );
        CREATE TABLE embed_vectors (
            entity_kind TEXT NOT NULL,
            entity_id TEXT NOT NULL,
            entity_ord INTEGER NOT NULL DEFAULT 0,
            dim INTEGER NOT NULL,
            text_sha256 TEXT NOT NULL,
            vec_f32 BLOB NOT NULL,
            PRIMARY KEY (entity_kind, entity_id)
        );
        CREATE TABLE span_assets (
            span_id TEXT NOT NULL REFERENCES spans(span_id) ON DELETE CASCADE,
            asset_ord INTEGER NOT NULL DEFAULT 0,
            sha256 TEXT NOT NULL,
            mime_type TEXT NOT NULL DEFAULT '',
            uri TEXT NOT NULL DEFAULT '',
            page_idx INTEGER,
            bbox_json TEXT,
            t_start_ms INTEGER,
            t_end_ms INTEGER,
            meta_json TEXT NOT NULL DEFAULT '{}',
            is_sealed INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY (span_id, sha256, asset_ord)
        ) STRICT;

        INSERT INTO window_commits VALUES (
            'W1', 'sha1', 'dynamic', 'work', 2, '["N1","N2"]', '[]', '', '2026-12-01T00:00:00Z'
        );
        INSERT INTO spans VALUES (
            'M1.1', 0, 'M1', 1, 1, 'S1', 'user', 'User', '2026-12-01T10:00:00Z',
            1, 'prose', 'user_authored', 'legacy span one', 0, 0, 'W1'
        );
        INSERT INTO spans VALUES (
            'M2.1', 1, 'M2', 2, 1, 'S1', 'user', 'User', '2026-12-01T10:05:00Z',
            1, 'prose', 'user_authored', 'legacy span two', 0, 0, 'W1'
        );
        INSERT INTO semantic_blocks VALUES (
            'N1', 0, 'S1', 'Legacy open plan block', '2026-12-01T10:00:00Z',
            NULL, 'work', 0, 'active', 'W1', 'W1'
        );
        INSERT INTO semantic_blocks VALUES (
            'N2', 1, 'S1', 'Legacy follow-up block', '2026-12-01T10:05:00Z',
            NULL, 'work', 0, 'active', 'W1', 'W1'
        );
        INSERT INTO sb_span_bindings VALUES ('N1', 'M1.1', 0, 'compiler');
        INSERT INTO sb_span_bindings VALUES ('N2', 'M2.1', 0, 'compiler');
        INSERT INTO governance_edges VALUES (
            'N2', 'N1', 'after', 0, 'compiler', '2026-12-01T10:05:00Z'
        );
        """
    )
    conn.commit()
    conn.close()

    # Open repository -> triggers `happened` migration and `governance_edges` CHECK rebuild
    repo = SQLiteTrueSpanRepository(legacy_db)
    store, _ = repo.load_store()
    assert store.block_by_id["N1"].happened == "unknown"
    assert store.block_by_id["N2"].after == ["N1"]

    # Committing new `settles` + `retracts` edges against the migrated DB succeeds cleanly
    new_sp = [_mk_span(3, "Settling N1 and retracting N2 after migration.", sess="S2")]
    new_cb = [
        CompiledSB(
            id="B1",
            session_id="S2",
            spans=["M3.1"],
            text="Settled legacy plan and retracted mistaken follow-up",
            happened="past",
            settles=["N1"],
            retracts=["N2"],
        )
    ]
    repo.commit_window(store, new_sp, new_cb, compile_profile="work", encode_fn=local_ngram_encode)
    reloaded, _ = repo.load_store()
    assert reloaded.block_by_id["N3"].happened == "past"
    assert reloaded.block_by_id["N3"].settles == ["N1"]
    assert reloaded.block_by_id["N3"].retracts == ["N2"]
    assert reloaded.block_by_id["N1"].settled_by == ["N3"]
    assert reloaded.block_by_id["N2"].retracted_by == ["N3"]
    assert all(v == 0 for v in repo.verify_integrity().values())

    # Strictly 11 passive tables in DB, and strictly 18 CREATE TABLE literals in truespan/*.py
    with sqlite3.connect(str(legacy_db)) as c_chk:
        tables = sorted(
            r[0]
            for r in c_chk.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';"
            ).fetchall()
        )
        ge_sql = c_chk.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='governance_edges';"
        ).fetchone()[0]
    assert len(tables) == 11, f"Expected 11 passive tables, got {len(tables)}: {tables}"
    assert "'retracts'" in ge_sql and "'settles'" in ge_sql

    create_re = re.compile(
        r"\bCREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?([A-Za-z_][A-Za-z0-9_]*)",
        re.IGNORECASE,
    )
    ddl_matches = [
        (py.name, m.group(1))
        for py in sorted(TRUESPAN_ROOT.glob("*.py"))
        for m in create_re.finditer(py.read_text(encoding="utf-8"))
    ]
    assert len(ddl_matches) == 18, f"Expected 18 CREATE TABLE matches, got {len(ddl_matches)}"


def test_p5_contract_dehydration_zero_sanitizer_regex_budget_and_kv_invariance() -> None:
    """Verify `sanitize_sb_text_numbers` is completely deleted from `src/`, `contract.py`
    regex count dropped from 46 -> 19 (<= 20), anchors survive without destructive rewriting,
    `STATIC_SYSTEM_PREFIX_END` stays invariant, and `context_renderer.py` has 0 internal imports."""
    assert not hasattr(contract_mod, "sanitize_sb_text_numbers")
    for py in sorted(SRC_ROOT.rglob("*.py")):
        if "_vendor" in py.parts:
            continue
        assert "sanitize_sb_text_numbers" not in py.read_text(encoding="utf-8"), (
            f"Found deleted sanitize_sb_text_numbers in {py}"
        )

    contract_src = (TRUESPAN_ROOT / "contract.py").read_text(encoding="utf-8")
    re_compile_count = len(re.findall(r"\bre\.compile\(", contract_src))
    assert re_compile_count == 19, f"Expected 19 re.compile (down from 46), got {re_compile_count}"
    banned_rewrites = ("若干金额", "特定时刻", "实测数值", "实测指标", "对应代码处", "目标提交")
    for banned_rewrite in banned_rewrites:
        assert banned_rewrite not in contract_src

    # Anchors survive lint_sb_text & parse_and_lock_window cleanly with 0 rewriting
    anchor_text = (
        "用户在 TrueSpan V4.1.1（Python 3.12 / HTTP/1.1）中排查 INC-03，"
        "于 signal_filter.py L746 提交 a1b2c3d4 调整阈值 0.85 耗时 31.5ms 预算 $350"
    )
    assert lint_sb_text(anchor_text, domain="rd", expect_cjk=True) == []
    spans = presegment_messages(
        [{"session_id": "S1", "role": "user", "content": anchor_text}]
    )
    cbs, _ = parse_and_lock_window(
        json.dumps(
            {
                "blocks": [
                    {
                        "id": "B1",
                        "spans": ["M1.1"],
                        "text": anchor_text,
                        "happened": "open",
                    }
                ],
                "carry_from": None,
            },
            ensure_ascii=False,
        ),
        spans,
        compile_profile="work",
    )
    assert cbs[0].text == anchor_text
    assert cbs[0].happened == "open"

    # Invalid `happened` value or simultaneous `retracts` + `contradicts` rejected cleanly
    with pytest.raises(ContractViolation, match="happened"):
        parse_and_lock_window(
            json.dumps(
                {
                    "blocks": [
                        {
                            "id": "B1",
                            "spans": ["M1.1"],
                            "text": anchor_text,
                            "happened": "maybe_later",
                        }
                    ],
                    "carry_from": None,
                },
                ensure_ascii=False,
            ),
            spans,
            compile_profile="work",
        )
    with pytest.raises(ContractViolation, match="contradicts"):
        parse_and_lock_window(
            json.dumps(
                {
                    "blocks": [
                        {
                            "id": "B1",
                            "spans": ["M1.1"],
                            "text": anchor_text,
                            "retracts": ["N1"],
                            "contradicts": ["N1"],
                        }
                    ],
                    "carry_from": None,
                },
                ensure_ascii=False,
            ),
            spans,
            prior_step_ids={"N1"},
            compile_profile="work",
        )

    # Inline proposal admits `settles`/`retracts`/`happened` and stays within piggyback budget
    adm = admit_or_fallback(
        {
            "v": 1,
            "items": [
                {
                    "action": "retracts",
                    "target_id": "N1",
                    "anchors": ["user"],
                    "text": anchor_text,
                    "happened": "past",
                }
            ],
        },
        spans,
        prior_step_ids={"N1"},
        compile_profile="work",
    )
    assert adm.admitted is True and adm.admission_path == ADMISSION_PATH_FAST
    assert adm.compiled_sbs[0].retracts == ["N1"] and adm.compiled_sbs[0].happened == "past"
    assert estimate_prompt_tokens(build_body_piggyback_instruction("work")) < 250

    # STATIC_SYSTEM_PREFIX_END KV cache invariance across profiles/modes
    sp_a = [_mk_span(1, "Alpha work turn.", sess="S1", ts="2026-12-01T10:00:00Z")]
    sp_b = [_mk_span(9, "Beta different turn.", sess="S9", ts="2026-12-20T10:00:00Z")]
    for prof in ("companion", "work"):
        for atomic in (False, True):
            p1 = build_window_prompt(sp_a, compile_profile=prof, atomic_truespan=atomic)
            p2 = build_window_prompt(
                sp_b,
                compile_profile=prof,
                atomic_truespan=atomic,
                active_steps=["N1 [S1] [open]: Prior open intent"],
                reference_timestamp="2026-12-20",
            )
            assert STATIC_SYSTEM_PREFIX_END in p1 and STATIC_SYSTEM_PREFIX_END in p2
            h1, _ = split_static_dynamic_prompt(p1)
            h2, _ = split_static_dynamic_prompt(p2)
            assert h1 == h2

    # Confirm context_renderer.py retains 0 internal mr_mem_aml imports
    cr_tree = ast.parse((TRUESPAN_ROOT / "context_renderer.py").read_text(encoding="utf-8"))
    for node in ast.walk(cr_tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("mr_mem")
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0 and not (node.module or "").startswith("mr_mem")
