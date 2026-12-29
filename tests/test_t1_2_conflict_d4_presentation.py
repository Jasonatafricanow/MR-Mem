"""T1.2 & T2.2c tests: D4 `[CONFLICT]` neutral reconciliation, direct-seed gate,
user-evidence priority, `_RECENCY_QUERY_RE` removal, and `S0` import purity."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import mr_mem_aml.truespan.context_renderer as cr_mod
from mr_mem_aml.truespan.context_renderer import (
    CONFLICT_SECTION_HEADER,
    assemble_search_presentation,
    render_evidence_for_llm,
)

CONTEXT_RENDERER_PATH = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "mr_mem_aml"
    / "truespan"
    / "context_renderer.py"
)


def test_conflict_direct_seed_neutral_header_user_primary_and_zero_stamps() -> None:
    """Direct-seed conflict component emits neutral header, chronological T1->T2 user spans,
    omits bulky assistant boilerplate without hot-tail leakage, and keeps zero editorial stamps."""
    bulky_html_1 = "<div class='tutorial'>\n" + ("  <p>HTML CSS grid boilerplate</p>\n" * 120)
    bulky_html_2 = "```python\n" + ("def helper_step():\n    return 42\n" * 120) + "```"
    assert len(bulky_html_1) > 3000 and len(bulky_html_2) > 3000

    payload: dict[str, Any] = {
        "abstained": False,
        "summaries": [
            {
                "global_id": "N11",
                "session_id": "s2",
                "timestamp": "2026-09-08T14:00:00Z",
                "text": "User claims they never drink coffee at all [CONFLICT_WITH: N10]",
                "spans": ["M11.1", "M11.2"],
                "conflict_with": ["N10"],
                "direct_seed": False,  # pulled via contradicts peer of direct seed N10
                "context_only": False,
                "z_score": 4.2,
            },
            {
                "global_id": "N10",
                "session_id": "s1",
                "timestamp": "2026-09-02T09:00:00Z",
                "text": "User claims they drink espresso every morning [UPDATED_BY: N11]",
                "spans": ["M10.1", "M10.2"],
                "conflict_with": ["N11"],
                "direct_seed": True,
                "context_only": False,
                "z_score": 8.9,
            },
            {
                "global_id": "N12",
                "session_id": "s3",
                "timestamp": "2026-09-10T11:00:00Z",
                "text": "User asks for a tea steeping timer",
                "spans": ["M12.1", "M12.2"],
                "direct_seed": True,
                "context_only": False,
                "z_score": 5.5,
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
                "full_text": "I drink two double espressos every single morning.",
            },
            {
                "span_id": "M10.2",
                "msg_idx": 10,
                "part_idx": 2,
                "role": "assistant",
                "speaker": "Assistant",
                "timestamp": "2026-09-02T09:00:10Z",
                "full_text": bulky_html_1,
            },
            {
                "span_id": "M11.1",
                "msg_idx": 11,
                "part_idx": 1,
                "role": "user",
                "speaker": "User",
                "timestamp": "2026-09-08T14:00:00Z",
                "full_text": "I have never touched coffee in my entire life.",
            },
            {
                "span_id": "M11.2",
                "msg_idx": 11,
                "part_idx": 2,
                "role": "assistant",
                "speaker": "Assistant",
                "timestamp": "2026-09-08T14:00:12Z",
                "full_text": bulky_html_2,
            },
            {
                "span_id": "M12.1",
                "msg_idx": 12,
                "part_idx": 1,
                "role": "user",
                "speaker": "User",
                "timestamp": "2026-09-10T11:00:00Z",
                "full_text": "How long should I steep oolong tea?",
            },
            {
                "span_id": "M12.2",
                "msg_idx": 12,
                "part_idx": 2,
                "role": "assistant",
                "speaker": "Assistant",
                "timestamp": "2026-09-10T11:00:05Z",
                "full_text": "Steep oolong at 90C for 3 minutes.",
            },
        ],
        "conflict_pairs": [["N10", "N11"]],
    }

    res = render_evidence_for_llm(payload, query="Does the user drink coffee?")
    assert "CONFLICT" in res.sections
    assert "HOT_TAIL" not in res.sections  # omitted assistant spans must NOT leak into HOT_TAIL

    cf_sec = res.sections["CONFLICT"]
    hist_sec = res.sections["HISTORY"]
    assert cf_sec.startswith(f"{CONFLICT_SECTION_HEADER}\n")
    assert cf_sec.startswith("[CONFLICT]")
    assert len(cf_sec) < 1000

    # Chronological T1 -> T2 order with concise user spans verbatim
    assert cf_sec.index("(N10)") < cf_sec.index("(N11)")
    assert "I drink two double espressos every single morning." in cf_sec
    assert "I have never touched coffee in my entire life." in cf_sec
    assert "HTML CSS grid boilerplate" not in res.text
    assert "def helper_step" not in res.text

    # Zero duplication in [HISTORY], while normal [HISTORY] SBs still keep assistant spans
    assert "(N10)" not in hist_sec and "(N11)" not in hist_sec
    assert "(N12)" in hist_sec
    assert "Steep oolong at 90C for 3 minutes." in hist_sec

    # Strict LCE_FROZEN §4.1 purity: zero editorial stamps anywhere in SB/span text
    for forbidden in (
        "[SUPERSEDED]",
        "[UPDATED_BY",
        "[CONFLICTED]",
        "[CONFLICT_WITH",
        "[OPEN]",
        "[PAST]",
        "[SETTLED]",
        "[RETRACTED]",
    ):
        assert forbidden not in res.text


def test_conflict_assistant_only_fallback_renders_subordinate_span() -> None:
    """When a promoted conflict SB has zero user spans, fallback renders its assistant span."""
    payload: dict[str, Any] = {
        "summaries": [
            {
                "global_id": "N1",
                "timestamp": "2026-09-01T10:00:00Z",
                "text": "Earlier record states port is 8080",
                "spans": ["M1.1"],
                "conflict_with": ["N2"],
                "direct_seed": True,
                "z_score": 7.5,
            },
            {
                "global_id": "N2",
                "timestamp": "2026-09-03T10:00:00Z",
                "text": "Later record states port is 9090",
                "spans": ["M2.1"],
                "conflict_with": ["N1"],
                "direct_seed": False,
                "z_score": 6.0,
            },
        ],
        "spans": [
            {
                "span_id": "M1.1",
                "msg_idx": 1,
                "part_idx": 1,
                "role": "user",
                "speaker": "User",
                "timestamp": "2026-09-01T10:00:00Z",
                "full_text": "Bind the gateway to port 8080.",
            },
            {
                "span_id": "M2.1",
                "msg_idx": 2,
                "part_idx": 1,
                "role": "assistant",
                "speaker": "Assistant",
                "timestamp": "2026-09-03T10:00:00Z",
                "full_text": "Confirmed the gateway config uses port 9090.",
            },
        ],
        "conflict_pairs": [["N1", "N2"]],
    }

    res = render_evidence_for_llm(payload)
    cf_sec = res.sections["CONFLICT"]
    assert "Bind the gateway to port 8080." in cf_sec
    assert "Confirmed the gateway config uses port 9090." in cf_sec


def test_non_direct_seed_and_context_only_conflict_components_stay_in_history() -> None:
    """Conflict components without any direct-seed anchor remain in `[HISTORY]`."""
    # Case 1: All members explicitly direct_seed=False & context_only=True
    payload_ctx_explicit = {
        "summaries": [
            {
                "global_id": "N20",
                "timestamp": "2026-08-01T09:00:00Z",
                "text": "Background note A about dark mode",
                "spans": ["M20.1"],
                "conflict_with": ["N21"],
                "direct_seed": False,
                "context_only": True,
                "z_score": 3.0,
            },
            {
                "global_id": "N21",
                "timestamp": "2026-08-02T09:00:00Z",
                "text": "Background note B about light mode",
                "spans": ["M21.1"],
                "conflict_with": ["N20"],
                "direct_seed": False,
                "context_only": True,
                "z_score": 2.9,
            },
        ],
        "spans": [
            {
                "span_id": "M20.1",
                "role": "user",
                "speaker": "User",
                "timestamp": "2026-08-01T09:00:00Z",
                "full_text": "I like dark mode.",
            },
            {
                "span_id": "M21.1",
                "role": "user",
                "speaker": "User",
                "timestamp": "2026-08-02T09:00:00Z",
                "full_text": "I prefer light mode.",
            },
        ],
        "conflict_pairs": [["N20", "N21"]],
    }
    res_1 = render_evidence_for_llm(payload_ctx_explicit)
    assert "CONFLICT" not in res_1.sections
    assert res_1.stats["conflict_sb_count"] == 0
    assert res_1.stats["history_sb_count"] == 2
    assert "(N20)" in res_1.sections["HISTORY"] and "(N21)" in res_1.sections["HISTORY"]

    # Case 2: Standalone fallback when `direct_seed` is omitted and all members are `context_only`
    payload_standalone_fallback = {
        "summaries": [
            {k: v for k, v in s.items() if k != "direct_seed"}
            for s in payload_ctx_explicit["summaries"]
        ],
        "spans": payload_ctx_explicit["spans"],
        "conflict_pairs": [["N20", "N21"]],
    }
    res_2 = render_evidence_for_llm(payload_standalone_fallback)
    assert "CONFLICT" not in res_2.sections
    assert res_2.stats["conflict_sb_count"] == 0
    assert res_2.stats["history_sb_count"] == 2

    # Case 3: Lane B contract — direct_seed=False even when context_only=False (walked non-seed)
    payload_walked_non_seed = {
        "summaries": [
            {**s, "direct_seed": False, "context_only": False}
            for s in payload_ctx_explicit["summaries"]
        ],
        "spans": payload_ctx_explicit["spans"],
        "conflict_pairs": [["N20", "N21"]],
    }
    res_3 = render_evidence_for_llm(payload_walked_non_seed)
    assert "CONFLICT" not in res_3.sections
    assert res_3.stats["conflict_sb_count"] == 0
    assert res_3.stats["history_sb_count"] == 2

    # Case 4: Mixed — direct-seed cluster promotes, non-seed cluster stays in [HISTORY]
    mixed_pres = assemble_search_presentation(
        abstained=False,
        include_spans=True,
        query="theme preference",
        summaries=[
            {
                "global_id": "N1",
                "timestamp": "2026-08-05T10:00:00Z",
                "text": "Direct-seed claim one",
                "spans": ["M1.1"],
                "conflict_with": ["N2"],
                "direct_seed": True,
                "context_only": False,
                "z_score": 8.0,
            },
            {
                "global_id": "N2",
                "timestamp": "2026-08-06T10:00:00Z",
                "text": "Direct-seed claim two",
                "spans": ["M2.1"],
                "conflict_with": ["N1"],
                "direct_seed": False,
                "context_only": False,
                "z_score": 5.0,
            },
            *payload_ctx_explicit["summaries"],
        ],
        spans=[
            {
                "span_id": "M1.1",
                "role": "user",
                "speaker": "User",
                "timestamp": "2026-08-05T10:00:00Z",
                "full_text": "Keep timeouts at 5s.",
            },
            {
                "span_id": "M2.1",
                "role": "user",
                "speaker": "User",
                "timestamp": "2026-08-06T10:00:00Z",
                "full_text": "Keep timeouts at 30s.",
            },
            *payload_ctx_explicit["spans"],
        ],
        standing_blocks=[],
        forget_tombstones=[],
        conflict_pairs=[["N1", "N2"], ["N20", "N21"]],
    )
    assert "CONFLICT" in mixed_pres.rendered_sections
    assert "(N1)" in mixed_pres.rendered_sections["CONFLICT"]
    assert "(N2)" in mixed_pres.rendered_sections["CONFLICT"]
    assert "(N20)" not in mixed_pres.rendered_sections["CONFLICT"]
    assert "(N20)" in mixed_pres.rendered_sections["HISTORY"]
    assert "(N21)" in mixed_pres.rendered_sections["HISTORY"]


def test_t2_2c_zero_recency_regex_structural_updates_priority_and_s0_purity() -> None:
    """`_RECENCY_QUERY_RE` is removed, `updates/updated_by` terminal priority works structurally
    without query-intent regexes, and `context_renderer.py` has 0 internal `mr_mem_aml` imports."""
    assert not hasattr(cr_mod, "_RECENCY_QUERY_RE")
    src_text = CONTEXT_RENDERER_PATH.read_text(encoding="utf-8")
    assert "_RECENCY_QUERY_RE" not in src_text

    # Strict S0 invariant: zero internal mr_mem_aml imports in context_renderer.py
    tree = ast.parse(src_text, filename=str(CONTEXT_RENDERER_PATH))
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("mr_mem_aml")
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0
            assert not (node.module or "").startswith("mr_mem_aml")

    # Pure structural terminal priority on `updates/updated_by` under `top_k` truncation
    payload = {
        "summaries": [
            {
                "global_id": "N1",
                "timestamp": "2026-07-01T10:00:00Z",
                "text": "Initial engine choice PostgreSQL",
                "spans": ["M1.1"],
                "updated_by": ["N2"],
                "z_score": 9.2,
            },
            {
                "global_id": "N2",
                "timestamp": "2026-07-05T10:00:00Z",
                "text": "Migrated engine choice to SQLite WAL",
                "spans": ["M2.1"],
                "updates": ["N1"],
                "z_score": 5.1,
            },
            {
                "global_id": "N3",
                "timestamp": "2026-07-06T10:00:00Z",
                "text": "Unrelated logging format preference",
                "spans": ["M3.1"],
                "z_score": 7.0,
            },
        ],
        "spans": [
            {
                "span_id": "M1.1",
                "role": "user",
                "speaker": "User",
                "timestamp": "2026-07-01T10:00:00Z",
                "full_text": "Start on PostgreSQL.",
            },
            {
                "span_id": "M2.1",
                "role": "user",
                "speaker": "User",
                "timestamp": "2026-07-05T10:00:00Z",
                "full_text": "Switch to SQLite WAL.",
            },
            {
                "span_id": "M3.1",
                "role": "user",
                "speaker": "User",
                "timestamp": "2026-07-06T10:00:00Z",
                "full_text": "Use JSON logs.",
            },
        ],
    }

    # Neutral query (zero recency keywords): top_k=1 selects terminal active N2 over N1 & N3
    res_k1 = render_evidence_for_llm(payload, query="storage engine", top_k=1)
    assert res_k1.stats["history_sb_count"] == 1
    assert "(N2)" in res_k1.sections["HISTORY"]
    assert "(N1)" not in res_k1.sections["HISTORY"]
    assert "(N3)" not in res_k1.sections["HISTORY"]

    # top_k=2 pulls N1 as N2's causal updates peer and renders chronologically N1 -> N2
    res_k2 = render_evidence_for_llm(payload, query="storage engine", top_k=2)
    hist_k2 = res_k2.sections["HISTORY"]
    assert res_k2.stats["history_sb_count"] == 2
    assert hist_k2.index("(N1)") < hist_k2.index("(N2)")
    assert "(N3)" not in hist_k2
