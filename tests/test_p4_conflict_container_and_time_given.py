"""P4 native mechanism tests: first-class `[CONFLICT]` container & `spans.time_given` discipline."""

from __future__ import annotations

import ast
import re
import sqlite3
from pathlib import Path
from typing import Any

from mr_mem_aml.truespan.context_renderer import (
    assemble_search_presentation,
    render_evidence_for_llm,
)
from mr_mem_aml.truespan.runtime_modes import local_ngram_encode
from mr_mem_aml.truespan.segmenter import Span
from mr_mem_aml.truespan.service import TrueSpanV41Service
from mr_mem_aml.truespan.storage_sqlite import SQLiteTrueSpanRepository


def test_p4_conflict_clusters_side_by_side_zero_stamps_and_orphan_stays_in_history() -> None:
    """Connected conflict components render in `[CONFLICT]` (no `[HISTORY]` duplication);
    distinct clusters are blank-line separated; orphan single SB stays in `[HISTORY]`."""
    payload: dict[str, Any] = {
        "abstained": False,
        "forget_tombstones": [
            {
                "global_id": "N90",
                "timestamp": "2026-09-20T00:00:00Z",
                "text": "[FORGET] User requested erasing temporary debug password.",
                "target_ids": ["N1"],
            }
        ],
        "standing_blocks": [
            {
                "global_id": "N91",
                "timestamp": "2026-09-01T00:00:00Z",
                "text": "Prefer concise tables for configuration audits.",
            }
        ],
        "summaries": [
            # Cluster 2 (later dates): N20 <-> N22
            {
                "global_id": "N22",
                "session_id": "s4",
                "timestamp": "2026-09-12T10:00:00Z",
                "text": "Later statement sets retry cap to five [CONFLICT_WITH: N20]",
                "spans": ["M22.1"],
                "conflict_with": ["N20"],
                "z_score": 8.4,
            },
            {
                "global_id": "N20",
                "session_id": "s3",
                "timestamp": "2026-09-10T10:00:00Z",
                "text": "Earlier statement sets retry cap to one [UPDATED_BY: N22]",
                "spans": ["M20.1"],
                "conflict_with": ["N22"],
                "z_score": 7.1,
            },
            # Cluster 1 (earlier dates): N10 <-> N11
            {
                "global_id": "N11",
                "session_id": "s2",
                "timestamp": "2026-09-05T09:00:00Z",
                "text": "User says they hate noisy open offices.",
                "spans": ["M11.1"],
                "conflict_with": ["N10"],
                "z_score": 7.9,
            },
            {
                "global_id": "N10",
                "session_id": "s1",
                "timestamp": "2026-09-02T09:00:00Z",
                "text": "User says they thrive in lively open offices.",
                "spans": ["M10.1"],
                "conflict_with": ["N11"],
                "z_score": 6.5,
            },
            # Orphan conflict SB whose peer N999 is NOT in summaries -> MUST remain in [HISTORY]
            {
                "global_id": "N30",
                "session_id": "s5",
                "timestamp": "2026-09-14T08:00:00Z",
                "text": "Orphan note referencing an unretrieved conflict peer.",
                "spans": ["M30.1"],
                "conflict_with": ["N999"],
                "z_score": 5.0,
            },
        ],
        "spans": [
            {
                "span_id": "M10.1",
                "msg_idx": 10,
                "part_idx": 1,
                "role": "user",
                "speaker": "User",
                "timestamp": "2026-09-02T09:00:00Z",
                "full_text": "I thrive in lively open offices.",
            },
            {
                "span_id": "M11.1",
                "msg_idx": 11,
                "part_idx": 1,
                "role": "user",
                "speaker": "User",
                "timestamp": "2026-09-05T09:00:00Z",
                "full_text": "I cannot focus in noisy open offices at all.",
            },
            {
                "span_id": "M20.1",
                "msg_idx": 20,
                "part_idx": 1,
                "role": "user",
                "speaker": "User",
                "timestamp": "2026-09-10T10:00:00Z",
                "full_text": "Set retry_cap=1 strictly.",
            },
            {
                "span_id": "M22.1",
                "msg_idx": 22,
                "part_idx": 1,
                "role": "user",
                "speaker": "User",
                "timestamp": "2026-09-12T10:00:00Z",
                "full_text": "Always keep retry_cap=5 in production.",
            },
            {
                "span_id": "M30.1",
                "msg_idx": 30,
                "part_idx": 1,
                "role": "user",
                "speaker": "User",
                "timestamp": "2026-09-14T08:00:00Z",
                "full_text": "Orphan conflict detail.",
            },
            {
                "span_id": "M40.1",
                "msg_idx": 40,
                "part_idx": 1,
                "role": "user",
                "speaker": "User",
                "timestamp": "2026-09-18T11:00:00Z",
                "full_text": "Recent uncompiled hot tail check.",
                "raw_fallback": True,
            },
        ],
        "conflict_pairs": [["N10", "N11"], ["N20", "N22"]],
    }

    res = render_evidence_for_llm(payload, query="office preference and retry cap")
    txt = res.text

    # Exact section ordering: FORGET -> STANDING -> CONFLICT -> HISTORY -> HOT_TAIL
    assert (
        txt.index("[FORGET]")
        < txt.index("[STANDING]")
        < txt.index("[CONFLICT]")
        < txt.index("[HISTORY]")
        < txt.index("[HOT_TAIL]")
    )
    assert res.stats["conflict_sb_count"] == 4
    assert res.stats["history_sb_count"] == 1

    cf_sec = res.sections["CONFLICT"]
    hist_sec = res.sections["HISTORY"]
    # Distinct clusters ordered chronologically & separated by blank line
    cf_body = cf_sec.removeprefix("[CONFLICT]\n")
    clusters = cf_body.split("\n\n")
    assert len(clusters) == 2
    assert clusters[0].index("(N10)") < clusters[0].index("(N11)")
    assert "I thrive in lively open offices." in clusters[0]
    assert "I cannot focus in noisy open offices at all." in clusters[0]
    assert clusters[1].index("(N20)") < clusters[1].index("(N22)")
    assert "retry_cap=1" in clusters[1]
    assert "retry_cap=5" in clusters[1]

    # Zero duplication in [HISTORY]; orphan N30 remains in [HISTORY]
    for cf_gid in ("(N10)", "(N11)", "(N20)", "(N22)"):
        assert cf_gid not in hist_sec
    assert "(N30)" in hist_sec

    # Strict §4.1 purity: zero editorial stamps inside SB or span text
    for stamp in ("[CONFLICT_WITH", "[UPDATED_BY", "[SUPERSEDED", "[CONFLICTED"):
        assert stamp not in txt

    # Structured RenderedClusterItem & assemble_search_presentation contract
    cf_items = [it for it in res.items if it.section == "conflict"]
    assert [it.item_id for it in cf_items] == [
        "conflict:N10",
        "conflict:N11",
        "conflict:N20",
        "conflict:N22",
    ]
    assert all(it.metadata["kind"] == "conflict" for it in cf_items)
    assert cf_items[0].metadata["conflict_with"] == ["N11"]

    pres = assemble_search_presentation(
        abstained=False,
        include_spans=True,
        query="office preference",
        summaries=payload["summaries"],
        spans=payload["spans"],
        standing_blocks=payload["standing_blocks"],
        forget_tombstones=payload["forget_tombstones"],
        conflict_pairs=payload["conflict_pairs"],
    )
    assert "CONFLICT" in pres.rendered_sections
    assert any(
        d["id"] == "conflict:N10" and d["metadata"]["kind"] == "conflict"
        for d in pres.data_items
    )

    # Orphan-only payload emits NO [CONFLICT] section at all
    orphan_only = render_evidence_for_llm(
        {
            "summaries": [payload["summaries"][-1]],
            "spans": [payload["spans"][4]],
            "conflict_pairs": [],
        }
    )
    assert "CONFLICT" not in orphan_only.sections
    assert orphan_only.stats["conflict_sb_count"] == 0
    assert orphan_only.stats["history_sb_count"] == 1
    assert "(N30)" in orphan_only.sections["HISTORY"]


def test_p4_spans_time_given_zero_fabrication_persistence_and_legacy_migration(
    tmp_path: Path,
) -> None:
    """Undated `svc.add()` persists `timestamp=''` & `time_given=0` (zero `_utc_now_iso()`
    fabrication), dated `svc.add()` persists `time_given=1`, legacy SQLite migrates via
    `ALTER TABLE`, and passive DB maintains strictly 11 tables (`CREATE TABLE == 18`)."""
    # 1. Span dataclass backward-compatible default behavior
    sp_dated_default = Span(
        "M1.1", "M1", 1, 1, "s1", "user", "User", "2026-06-01T10:00:00Z", "prose", "dated"
    )
    sp_empty_default = Span("M2.1", "M2", 2, 1, "s1", "user", "User", "", "prose", "undated")
    assert sp_dated_default.time_given is True
    assert sp_empty_default.time_given is False

    # 2. Live service add() undated (both `messages` and single `content`) vs dated
    db_path = tmp_path / "p4_time_given.sqlite"
    svc = TrueSpanV41Service(
        sqlite_path=db_path,
        compile_profile="companion",
        encode_fn=lambda texts: local_ngram_encode(texts, dim=256),
        encoder_id="ngram-256",
        vector_dim=256,
        add_fallback_mode="deterministic",
        decision_filter=None,
    )
    try:
        svc.add(
            {
                "request_id": "req-undated-msg",
                "session_id": "S_UNDATED",
                "messages": [
                    {
                        "role": "user",
                        "content": "My undated hobby token is ZEBRA_QUILL_42.",
                    }
                ],
            }
        )
        svc.add(
            {
                "request_id": "req-undated-content",
                "session_id": "S_UNDATED_2",
                "content": "My second undated token is ORBIT_FERN_88.",
            }
        )
        svc.add(
            {
                "request_id": "req-dated-msg",
                "session_id": "S_DATED",
                "messages": [
                    {
                        "role": "user",
                        "timestamp": "2026-07-04T12:30:00Z",
                        "content": "My dated project token is SOLAR_KITE_77.",
                    }
                ],
            }
        )

        # Verify SQLite rows & exact 11 passive tables
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        try:
            tables = [
                r[0]
                for r in conn.execute(
                    "SELECT name FROM sqlite_master "
                    "WHERE type='table' AND name NOT LIKE 'sqlite_%';"
                ).fetchall()
            ]
            assert len(tables) == 11, f"Expected 11 passive tables, got {len(tables)}: {tables}"
            rows = conn.execute(
                "SELECT session_id, timestamp, time_given FROM spans ORDER BY span_ord ASC;"
            ).fetchall()
            by_sess = {
                str(r["session_id"]): (str(r["timestamp"]), int(r["time_given"])) for r in rows
            }
            assert by_sess["S_UNDATED"] == ("", 0)
            assert by_sess["S_UNDATED_2"] == ("", 0)
            assert by_sess["S_DATED"] == ("2026-07-04T12:30:00Z", 1)
        finally:
            conn.close()

        # Verify readout & D4 rendered_context omit timestamps for undated spans and keep dated ones
        r_undated = svc.search({"query": "ZEBRA_QUILL_42", "decision_mode": "off"})
        sp_u = next(sp for sp in r_undated["spans"] if "ZEBRA_QUILL_42" in sp["full_text"])
        assert sp_u["timestamp"] == ""
        assert sp_u["time_given"] is False
        assert not re.search(r"\[\d{4}-\d{2}-\d{2}T", r_undated["rendered_context"])
        assert (
            "    User: My undated hobby token is ZEBRA_QUILL_42."
            in r_undated["rendered_context"]
        )

        r_dated = svc.search({"query": "SOLAR_KITE_77", "decision_mode": "off"})
        sp_d = next(sp for sp in r_dated["spans"] if "SOLAR_KITE_77" in sp["full_text"])
        assert sp_d["timestamp"] == "2026-07-04T12:30:00Z"
        assert sp_d["time_given"] is True
        assert "[2026-07-04T12:30:00Z]" in r_dated["rendered_context"]
    finally:
        svc.close()

    # 3. Legacy SQLite migration test: create a pre-P4 DB WITHOUT spans.time_given column
    legacy_db = tmp_path / "legacy_no_time_given.sqlite"
    conn_l = sqlite3.connect(legacy_db)
    try:
        conn_l.executescript(
            """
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
                kind TEXT NOT NULL,
                source_kind TEXT NOT NULL DEFAULT 'user_authored',
                full_text TEXT NOT NULL,
                is_noop INTEGER NOT NULL DEFAULT 0,
                is_sealed INTEGER NOT NULL DEFAULT 0,
                window_id TEXT
            );
            INSERT INTO spans VALUES (
                'M1.1', 0, 'M1', 1, 1, 'S1', 'user', 'User',
                '2025-11-10T08:00:00Z', 'prose', 'user_authored',
                'Legacy dated span.', 0, 0, NULL
            );
            INSERT INTO spans VALUES (
                'M2.1', 1, 'M2', 2, 1, 'S1', 'user', 'User',
                '', 'prose', 'user_authored',
                'Legacy undated span.', 0, 0, NULL
            );
            """
        )
        conn_l.commit()
    finally:
        conn_l.close()

    repo_l = SQLiteTrueSpanRepository(legacy_db, encoder_id="ngram-256")
    # Calling init_schema() twice must be 100% idempotent
    repo_l.init_schema()
    loaded_store, _ = repo_l.load_store()
    assert loaded_store.span_by_id["M1.1"].time_given is True
    assert loaded_store.span_by_id["M1.1"].timestamp == "2025-11-10T08:00:00Z"
    assert loaded_store.span_by_id["M2.1"].time_given is False
    assert loaded_store.span_by_id["M2.1"].timestamp == ""

    # 4. Exact CREATE TABLE == 18 across truespan/*.py & 0 internal imports in context_renderer.py
    truespan_dir = Path(__file__).resolve().parents[1] / "src" / "mr_mem_aml" / "truespan"
    create_tbl_cnt = sum(
        len(re.findall(r"\bCREATE\s+TABLE\b", py_f.read_text(encoding="utf-8"), re.I))
        for py_f in truespan_dir.glob("*.py")
    )
    assert create_tbl_cnt == 18

    cr_tree = ast.parse((truespan_dir / "context_renderer.py").read_text(encoding="utf-8"))
    for node in cr_tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("mr_mem_aml")
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0
            assert not (node.module or "").startswith("mr_mem_aml")
