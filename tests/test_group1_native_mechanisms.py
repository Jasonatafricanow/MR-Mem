"""Group 1 native mechanism tests:
1. Anti-star `contradicts` guard (write-side) + bounded 1-hop strong-seed conflict closure (D3).
2. Compiler `pasted` field -> `pasted_external` SQLite persistence -> D4 `[Attached / pasted text]`.
3. Concrete-target forget adjacent-predecessor sealing (`gap <= 2`) + D4 scoped `[FORGET]` header.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from mr_mem_aml.truespan.context_renderer import (
    FORGET_SECTION_HEADER,
    PASTED_SPAN_SPEAKER_LABEL,
    render_evidence_for_llm,
)
from mr_mem_aml.truespan.contract import CompiledSB, parse_and_lock_window
from mr_mem_aml.truespan.readout import (
    collect_forget_tombstones,
    collect_standing_blocks,
    expand_and_deref_d3,
)
from mr_mem_aml.truespan.retrieval import (
    D2RetrievalResult,
    D2ScoringParams,
    TrueSpanIndex,
    dewrap_query,
    retrieve_d2_seeds,
)
from mr_mem_aml.truespan.runtime_modes import DynamicSessionRuntime, local_ngram_encode
from mr_mem_aml.truespan.segmenter import Span
from mr_mem_aml.truespan.storage_sqlite import SQLiteTrueSpanRepository
from mr_mem_aml.truespan.store import TrueSpanStore


def _sp(
    m: int,
    p: int,
    sess: str,
    role: str,
    ts: str,
    text: str,
    *,
    source_kind: str = "user_authored",
) -> Span:
    spk = "Assistant" if role == "assistant" else "User"
    return Span(
        f"M{m}.{p}", f"M{m}", m, p, sess, role, spk, ts, "prose", text, source_kind=source_kind
    )


def test_contradicts_anti_star_write_and_bounded_1hop_d3_closure() -> None:
    """Write-side prevents later ordinary blocks from piling backward onto an already-contradicting
    hub (N27), and D3 restricts conflict closure to 1-hop top-2 peers of direct seeds only."""
    store = TrueSpanStore()
    spans_w1 = [
        _sp(1, 1, "S0", "user", "2026-08-01T10:00:00Z", "Integrate Bootstrap navbar component."),
        _sp(2, 1, "S0", "user", "2026-08-01T10:05:00Z", "Fix Bootstrap responsive grid classes."),
        _sp(3, 1, "S0", "user", "2026-08-01T10:10:00Z", "Style Bootstrap footer layout."),
        _sp(
            4, 1, "S0", "user", "2026-08-01T10:15:00Z",
            "I have never implemented Bootstrap before.",
        ),
    ]
    cbs_w1 = [
        CompiledSB("B1", "S0", ["M1.1"], "User integrates Bootstrap navbar component."),
        CompiledSB("B2", "S0", ["M2.1"], "User fixes Bootstrap responsive grid classes."),
        CompiledSB("B3", "S0", ["M3.1"], "User styles Bootstrap footer layout."),
        # Attempts 3 targets -> write-side caps to top 2 direct targets (N1, N2)
        CompiledSB(
            "B4",
            "S0",
            ["M4.1"],
            "User claims never implementing Bootstrap components.",
            contradicts=["B1", "B2", "B3"],
        ),
    ]
    store.ingest_window(spans_w1, cbs_w1)
    assert store.block_by_id["N4"].contradicts == ["N1", "N2"]

    # Window 2: later S1 blocks try `contradicts: ["N4"]` back at hub N4 -> blocked!
    spans_w2 = [
        _sp(5, 1, "S1", "user", "2026-08-05T10:00:00Z", "Debug Bootstrap gallery cards."),
        _sp(6, 1, "S1", "user", "2026-08-05T10:05:00Z", "Unrelated Trello sprint planning note."),
    ]
    cbs_w2 = [
        CompiledSB(
            "B1", "S1", ["M5.1"], "User debugs Bootstrap gallery cards.", contradicts=["N4"]
        ),
        CompiledSB(
            "B2", "S1", ["M6.1"], "User writes unrelated Trello sprint planning note.", after=["N1"]
        ),
    ]
    store.ingest_window(spans_w2, cbs_w2)
    assert store.block_by_id["N5"].contradicts == []
    assert "N5" not in store.block_by_id["N4"].contradicted_by

    # D3 check 1: when N6 (unrelated Trello) is the ONLY direct seed (and walks `after` to N1),
    # N1 is NOT in `base_set` so N1->N4 conflict must NOT explode into [CONFLICT]!
    enc = lambda ts: local_ngram_encode(ts, dim=64)  # noqa: E731
    idx = TrueSpanIndex(store, enc, compile_profile="companion")
    n_sb = len(store.blocks)
    n_sp = len(store.spans)
    d2_unrel = D2RetrievalResult(
        core_query="Trello sprint planning",
        q_toks_core=frozenset({"trello", "sprint", "planning"}),
        eff_sb_mask=np.ones(n_sb, dtype=np.float32),
        eff_sp_mask=np.ones(n_sp, dtype=np.float32),
        full_sb_vis=np.ones(n_sb, dtype=np.float32),
        active_sb_count=n_sb,
        valid_span_count=n_sp,
        z_scores=np.array([0.8, 0.2, 0.1, 0.1, 0.1, 5.0], dtype=np.float32),
        z_sp=np.full(n_sp, 0.5, dtype=np.float32),
        z_sp_all=np.full(n_sp, 0.5, dtype=np.float32),
        z_sp_opt_max=None,
        raw_cos_sb=np.array([0.3, 0.1, 0.1, 0.1, 0.1, 0.9], dtype=np.float32),
        raw_cos_sp=np.full(n_sp, 0.3, dtype=np.float32),
        b_sb=np.array([0.0, 0.0, 0.0, 0.0, 0.0, 2.0], dtype=np.float32),
        b_sp=np.zeros(n_sp, dtype=np.float32),
        eff_z_sig=3.5,
        global_single_spike=False,
        base_seed_bis=(5,),  # Only N6
        rel_sb=np.array([0.2, 0.0, 0.0, 0.0, 0.0, 0.8], dtype=np.float32),
    )
    out_unrel = expand_and_deref_d3(store, idx, d2_unrel, enable_hot_tail=False)
    assert out_unrel["conflict_pairs"] == []
    assert 3 not in out_unrel["sb_indices"]  # N4 not pulled via after-walked N1!

    # D3 check 2: when N1 IS a direct seed (`base_seed_bis=(0,)`), 1-hop pulls N4 cleanly,
    # WITHOUT transitively pulling N2 (2-hop sibling of N4)!
    d2_direct = D2RetrievalResult(
        core_query="Bootstrap navbar",
        q_toks_core=frozenset({"bootstrap", "navbar"}),
        eff_sb_mask=np.ones(n_sb, dtype=np.float32),
        eff_sp_mask=np.ones(n_sp, dtype=np.float32),
        full_sb_vis=np.ones(n_sb, dtype=np.float32),
        active_sb_count=n_sb,
        valid_span_count=n_sp,
        z_scores=np.array([5.5, 0.1, 0.1, 1.2, 0.1, 0.0], dtype=np.float32),
        z_sp=np.full(n_sp, 0.5, dtype=np.float32),
        z_sp_all=np.full(n_sp, 0.5, dtype=np.float32),
        z_sp_opt_max=None,
        raw_cos_sb=np.array([0.9, 0.1, 0.1, 0.4, 0.1, 0.0], dtype=np.float32),
        raw_cos_sp=np.full(n_sp, 0.3, dtype=np.float32),
        b_sb=np.array([2.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
        b_sp=np.zeros(n_sp, dtype=np.float32),
        eff_z_sig=3.5,
        global_single_spike=False,
        base_seed_bis=(0,),  # N1 direct seed
        rel_sb=np.array([0.8, 0.0, 0.0, 0.3, 0.0, 0.0], dtype=np.float32),
    )
    out_direct = expand_and_deref_d3(store, idx, d2_direct, enable_hot_tail=False)
    assert out_direct["conflict_pairs"] == [("N1", "N4")]
    assert 3 in out_direct["sb_indices"]  # N4 pulled 1-hop
    assert 1 not in out_direct["sb_indices"]  # N2 NOT pulled via 2-hop star!


def test_pasted_field_persists_to_sqlite_quarantines_d4_and_blocks_standing(
    tmp_path: Path,
) -> None:
    """Compiler `"pasted"` marks spans `pasted_external`, persists across SQLite updates,
    renders with `[Attached / pasted text]` in D4, and excludes all-pasted blocks from standing."""
    spans = [
        _sp(1, 1, "S1", "user", "2026-08-01T10:00:00Z", "Can you polish this third-party passage?"),
        _sp(
            1, 2, "S1", "user", "2026-08-01T10:00:00Z",
            "Original by Liam Parker: He grabbed a blueberry smoothie at the corner cafe.",
        ),
        _sp(
            2, 1, "S1", "assistant", "2026-08-01T10:00:05Z",
            "Here is a smoother draft of Liam Parker's cafe scene with the blueberry smoothie.",
        ),
    ]
    raw_json = json.dumps(
        {
            "blocks": [
                {
                    "id": "B1",
                    "spans": ["M1.1", "M1.2", "M2.1"],
                    "text": "User asks to polish a third-party cafe passage by Liam Parker.",
                    "standing": False,
                    "happened": "past",
                    "pasted": ["M1.2", "M2.1"],
                }
            ],
            "carry_from": None,
        }
    )
    cbs, stop_idx = parse_and_lock_window(raw_json, spans, compile_profile="companion")
    assert stop_idx is None
    assert cbs[0].pasted == ["M1.2", "M2.1"]

    store = TrueSpanStore()
    store.ingest_window(spans, cbs, compile_profile="companion")
    assert store.span_by_id["M1.1"].source_kind == "user_authored"
    assert store.span_by_id["M1.2"].source_kind == "pasted_external"
    assert store.span_by_id["M2.1"].source_kind == "pasted_external"

    # Persist to SQLite, then reload and verify `source_kind` survived round-trip
    db_path = tmp_path / "pasted_roundtrip.sqlite"
    repo = SQLiteTrueSpanRepository(db_path, encoder_id="local-64")
    repo.save_store(store, encode_fn=lambda ts: local_ngram_encode(ts, dim=64))
    reloaded, _ = repo.load_store()
    assert reloaded.span_by_id["M1.1"].source_kind == "user_authored"
    assert reloaded.span_by_id["M1.2"].source_kind == "pasted_external"
    assert reloaded.span_by_id["M2.1"].source_kind == "pasted_external"

    # D4 renders pasted spans with explicit provenance header, never pretending to be `User:`
    rendered = render_evidence_for_llm(
        {
            "summaries": [
                {
                    "global_id": "N1",
                    "timestamp": "2026-08-01T10:00:00Z",
                    "text": cbs[0].text,
                    "spans": ["M1.1", "M1.2"],
                    "context_only": False,
                }
            ],
            "spans": [reloaded.span_by_id[s].to_dict() for s in ("M1.1", "M1.2")],
        }
    )
    assert f"{PASTED_SPAN_SPEAKER_LABEL}: Original by Liam Parker" in rendered.text
    assert "User: Original by Liam Parker" not in rendered.text

    # Standing guard: an all-pasted block cannot enter `[STANDING]`
    store_st = TrueSpanStore()
    sp_p = _sp(10, 1, "S2", "user", "2026-08-02T10:00:00Z", "Forwarded article about widgets.")
    store_st.ingest_window(
        [sp_p],
        [
            CompiledSB(
                "B1",
                "S2",
                ["M10.1"],
                "User forwards external article about widgets.",
                standing=True,
                pasted=["M10.1"],
            )
        ],
    )
    st_out = collect_standing_blocks(
        store_st,
        eff_sb_mask=np.ones(1, dtype=np.float32),
        full_sb_vis=np.ones(1, dtype=np.float32),
        eff_sp_mask=np.ones(1, dtype=np.float32),
    )
    assert st_out == []


def test_concrete_forget_seals_unlisted_immediate_predecessor_and_scoped_header() -> None:
    """When a concrete forget names an earlier root standing block (`N1`) but omits the
    immediately preceding turn (`N2`, `gap <= 2`) that triggered it, `resolve_orphan_self_forgets`
    appends `N2` so both are physically sealed while sparing orthogonal turns."""
    rt = DynamicSessionRuntime(encode_fn=lambda ts: local_ngram_encode(ts, dim=128))
    w1_spans = [
        _sp(
            1, 1, "S1", "user", "2026-08-01T09:00:00Z",
            "Bio: high school drummer who enjoys masala chips after rehearsals.",
        ),
        _sp(
            5, 1, "S1", "user", "2026-08-01T09:10:00Z",
            "Remind me to check PostgreSQL WAL checkpoints tomorrow.",
        ),
    ]
    rt.store.ingest_window(
        w1_spans,
        [
            CompiledSB(
                "B1", "S1", ["M1.1"],
                "User shares drummer bio mentioning masala chips.",
                standing=True,
            ),
            CompiledSB("B2", "S1", ["M5.1"], "User plans PostgreSQL WAL checkpoint review."),
        ],
    )

    # Window 2: immediate predecessor turn `M10/M11` recommends spicy masala chips, followed by
    # concrete forget `M12` naming ONLY earlier root `N1` (missing immediate `B1`!).
    w2_spans = [
        _sp(10, 1, "S1", "user", "2026-08-02T10:00:00Z", "Suggest tasty snacks for movie night."),
        _sp(
            11, 1, "S1", "assistant", "2026-08-02T10:00:05Z",
            "You could serve spicy masala chips alongside guacamole.",
        ),
        _sp(
            12, 1, "S1", "user", "2026-08-02T10:01:00Z",
            "Please forget that I enjoy spicy snacks like masala chips.",
        ),
    ]
    w2_cbs = [
        CompiledSB(
            "B1", "S1", ["M10.1", "M11.1"], "User asks for movie night snack platter ideas."
        ),
        CompiledSB(
            "B2",
            "S1",
            ["M12.1"],
            "User asks to forget enjoying spicy snacks like masala chips.",
            forgets=["N1"],
        ),
    ]
    added = rt.resolve_orphan_self_forgets(w2_cbs, w2_spans)
    assert added == ["B1"]
    assert w2_cbs[1].forgets == ["N1", "B1"]
    rt.store.ingest_window(w2_spans, w2_cbs)
    # Immediate predecessor M10.1/M11.1 physically sealed, unrelated N2 stays active!
    assert "M10.1" in rt.store.sealed_span_ids
    assert "M11.1" in rt.store.sealed_span_ids
    assert rt.store.block_by_id["N2"].lifecycle == "active"

    # D4 renders Gen-1 scoped [FORGET] header
    rendered = render_evidence_for_llm(
        {
            "forget_tombstones": [
                {
                    "global_id": "N4",
                    "timestamp": "2026-08-02T10:01:00Z",
                    "text": "[FORGET] User asks to forget enjoying spicy snacks like masala chips.",
                }
            ]
        }
    )
    assert rendered.sections["FORGET"].startswith(f"{FORGET_SECTION_HEADER}\n")


def test_mcq_option_probes_never_evict_core_seeds_or_subordinate_assistant_spans() -> None:
    """MCQ distractor options with stronger vector alignment than core-question matches must
    NEVER evict core-question seeds in D2 or subordinate assistant spans in D3 (`opts >= stem`)."""
    store = TrueSpanStore()
    spans: list[Span] = []
    cbs: list[CompiledSB] = []
    # Core gold block N1 (moderate match to core question) + 3 subordinate assistant details
    # (> asst_cap=2 so we verify a distractor option matching M2.3 never evicts core M2.1/M2.2!).
    spans.append(
        _sp(1, 1, "S1", "user", "2026-08-01T10:00:00Z", "I love watching wildlife documentaries.")
    )
    spans.append(
        _sp(
            2,
            1,
            "S1",
            "assistant",
            "2026-08-01T10:00:05Z",
            "Nature films on mountain predators are great.",
        )
    )
    spans.append(
        _sp(
            2,
            2,
            "S1",
            "assistant",
            "2026-08-01T10:00:06Z",
            "Alpine wildlife documentaries also cover snow leopards.",
        )
    )
    spans.append(
        _sp(
            2,
            3,
            "S1",
            "assistant",
            "2026-08-01T10:00:07Z",
            "By contrast, thriller musical comedy genres have fast pacing.",
        )
    )
    cbs.append(
        CompiledSB(
            "B1",
            "S1",
            ["M1.1", "M2.1", "M2.2", "M2.3"],
            "User enjoys wildlife documentaries about mountain predators.",
        )
    )
    # 14 distractor SBs that match distractor MCQ options MUCH harder than N1 matches core query,
    # PLUS 18 neutral filler SBs and 1 forget directive (exercises non-empty `pre_seal_data`).
    m = 3
    for i in range(14):
        spans.append(
            _sp(
                m,
                1,
                f"SD{i}",
                "user",
                "2026-08-02T10:00:00Z",
                f"Distractor genre club note {i} thriller musical.",
            )
        )
        spans.append(
            _sp(
                m + 1,
                1,
                f"SD{i}",
                "assistant",
                "2026-08-02T10:00:05Z",
                f"Thriller musical comedy reply {i}.",
            )
        )
        cbs.append(
            CompiledSB(
                f"BD{i}",
                f"SD{i}",
                [f"M{m}.1", f"M{m + 1}.1"],
                f"User discussed thriller musical comedy genre {i}.",
            )
        )
        m += 2
    for i in range(18):
        spans.append(
            _sp(m, 1, f"SF{i}", "user", "2026-08-03T10:00:00Z", f"Routine schedule log entry {i}.")
        )
        cbs.append(CompiledSB(f"BF{i}", f"SF{i}", [f"M{m}.1"], f"Routine schedule log entry {i}."))
        m += 1
    spans.append(_sp(m, 1, "S_FGT", "user", "2026-08-04T10:00:00Z", "I tried opera once."))
    spans.append(
        _sp(m + 1, 1, "S_FGT", "user", "2026-08-04T10:01:00Z", "Please forget I tried opera.")
    )
    cbs.append(CompiledSB("B_OP", "S_FGT", [f"M{m}.1"], "User tried opera once."))
    cbs.append(
        CompiledSB(
            "B_OP_FGT",
            "S_FGT",
            [f"M{m + 1}.1"],
            "User asks to forget trying opera.",
            forgets=["B_OP"],
        )
    )
    store.ingest_window(spans, cbs, compile_profile="companion")

    def _enc(texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), 8), dtype=np.float32)
        for i, raw in enumerate(texts):
            low = raw.lower()
            if "movie tonight" in low:
                # Core query aligns moderately with wildlife (dim 1)
                v = np.array([0.75, 0.45, 0.0, 0.48, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
            elif "wildlife" in low or "predator" in low:
                # Gold N1 aligns with core query (cos ~ 0.85 vs bg ~ 0.60)
                v = np.array([0.75, 0.55, 0.0, 0.36, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
            elif "thriller" in low or "musical" in low or "comedy" in low:
                # Distractor options & distractor SBs align almost identically (cos ~ 0.99!)
                v = np.array([0.75, 0.0, 0.66, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
            else:
                v = np.array([0.75, 0.0, 0.0, 0.0, 0.45, 0.48, 0.0, 0.0], dtype=np.float32)
            out[i] = v / (float(np.linalg.norm(v)) + 1e-12)
        return out

    idx = TrueSpanIndex(store, _enc, compile_profile="companion")
    core_q = "What kind of movie tonight would I enjoy watching?"
    opts_q = (
        f"{core_q}\nOptions:\n"
        "- A thrilling mystery thriller\n"
        "- A Bollywood musical comedy\n"
        "- A stand-up comedy thriller\n"
        "- A quiet wildlife nature film"
    )
    d2_stem = retrieve_d2_seeds(idx, core_q, params=D2ScoringParams(z_sig=3.5))
    d2_opts = retrieve_d2_seeds(idx, opts_q, params=D2ScoringParams(z_sig=3.5))
    assert 0 in d2_stem.base_seed_bis
    assert set(d2_stem.base_seed_bis).issubset(set(d2_opts.base_seed_bis))

    d3_stem = expand_and_deref_d3(store, idx, d2_stem, enable_hot_tail=False)
    d3_opts = expand_and_deref_d3(store, idx, d2_opts, enable_hot_tail=False)
    assert len(d3_stem["attached_asst_by_sb"].get(0, ())) == 2
    assert set(d3_stem["attached_asst_by_sb"].get(0, ())).issubset(
        set(d3_opts["attached_asst_by_sb"].get(0, ()))
    )
    assert d2_opts.pre_seal_data and "sb_ranks" in d2_opts.pre_seal_data
    assert "a_sp_ranks" not in d2_opts.pre_seal_data


def test_dewrap_multiline_options_and_unadmitted_option_anchor_selection() -> None:
    """1. `dewrap_query` preserves multi-line, indented, and leading-minus options intact.
    2. When an option's rank-1 hit (`N1`) is already in `core_admitted_set`, option probing skips
       `N1` AND rejects low-`rel` lexical chatter (`N3`) to rescue the genuine unadmitted match
       (`N2`, strictly absent from `d2_stem`)."""
    raw_multi = (
        "Draft a concise note?\nOptions:\n"
        "- Dear Coordinator,\n\nI can confirm Tuesday rehearsal.\nBest, Alex\n"
        "- Quick update:\n  - skip Thursday\n  - keep Friday"
    )
    core_q, opts = dewrap_query(raw_multi)
    assert core_q == "Draft a concise note?"
    assert len(opts) == 2
    assert "confirm Tuesday rehearsal." in opts[0] and "Best, Alex" in opts[0]
    assert "skip Thursday" in opts[1] and "keep Friday" in opts[1]

    _, indented_opts = dewrap_query("Temp?\nOptions:\n  - -5C tomorrow\n  - +10C tomorrow")
    assert indented_opts == ["-5C tomorrow", "+10C tomorrow"]

    store = TrueSpanStore()
    spans = [
        _sp(1, 1, "S1", "user", "2026-08-01T10:00:00Z", "Tips for longer drum sessions?"),
        _sp(
            2,
            1,
            "S2",
            "user",
            "2026-08-02T10:00:00Z",
            "Email draft: pacing rehearsals carefully due to mild wrist strain.",
        ),
        _sp(
            3,
            1,
            "S3",
            "user",
            "2026-08-03T10:00:00Z",
            "Random office memo mentioning regular warm-up checklist for server rack.",
        ),
    ]
    cbs = [
        CompiledSB("B1", "S1", ["M1.1"], "User asks general question about long drum sessions."),
        CompiledSB("B2", "S2", ["M2.1"], "User drafts email about mild wrist strain schedule."),
        CompiledSB("B3", "S3", ["M3.1"], "User logged server rack warm-up checklist."),
    ]
    for i in range(4, 29):
        spans.append(_sp(i, 1, f"S{i}", "user", "2026-08-04T10:00:00Z", f"Routine daily log {i}."))
        cbs.append(CompiledSB(f"B{i}", f"S{i}", [f"M{i}.1"], f"Routine daily log {i}."))
    store.ingest_window(spans, cbs, compile_profile="companion")

    def _enc(texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), 8), dtype=np.float32)
        for i, raw in enumerate(texts):
            low = raw.lower()
            if "sore afterward" in low and "wrist strain" not in low:
                # Core query aligns ONLY with N1 on dim 1 (orthogonal to N2 on dim 2!)
                v = np.array([0.75, 0.66, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
            elif "long drum sessions" in low or "longer drum sessions" in low:
                # N1 aligns with core query on dim 1 (will rank #1 on core AND #1 on Option A!)
                v = np.array([0.75, 0.66, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
            elif "add a regular warm-up" in low:
                # Option A aligns stronger with N1 (dim 1 = 0.54) than N2 (dim 2 = 0.38)
                v = np.array([0.75, 0.54, 0.38, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
            elif "wrist strain" in low:
                # N2 sits on dim 2 -> missed by core query, rescued as Option A's unadmitted #1!
                v = np.array([0.75, 0.0, 0.66, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
            elif "server rack" in low:
                # N3 shares lexical "warm-up" but near-background semantic alignment (rel < 0.04)
                v = np.array([0.75, 0.02, 0.02, 0.0, 0.48, 0.45, 0.0, 0.0], dtype=np.float32)
            else:
                v = np.array([0.75, 0.0, 0.0, 0.0, 0.48, 0.45, 0.0, 0.0], dtype=np.float32)
            out[i] = v / (float(np.linalg.norm(v)) + 1e-12)
        return out

    idx = TrueSpanIndex(store, _enc, compile_profile="companion")
    core_only = "Any tips for longer drum sessions without feeling sore afterward?"
    with_opt = (
        f"{core_only}\nOptions:\n"
        "- Since you had wrist strain, add a regular warm-up before drumming.\n"
        "- Try a general regular warm-up checklist for routine daily schedules."
    )
    d2_stem = retrieve_d2_seeds(idx, core_only, params=D2ScoringParams(z_sig=3.5))
    d2_opts = retrieve_d2_seeds(idx, with_opt, params=D2ScoringParams(z_sig=3.5))
    assert 0 in d2_stem.base_seed_bis
    assert 1 not in d2_stem.base_seed_bis  # Strictly absent from stem!
    assert 1 in d2_opts.base_seed_bis  # N2 rescued after skipping already-admitted rank-1 N1!
    assert 2 not in d2_opts.base_seed_bis  # N3 low-rel lexical chatter rejected!


def test_d2_pool_completion_rescues_cross_session_and_high_rel_blocks() -> None:
    """When Session S1 dominates top-12 `z_scores`, D2 candidate pool completion still admits:
    1. A competitive block from Session S2 ranked outside global top-12 (cross-session fairness).
    2. A block whose 1-line summary lowered `z_scores` outside top-12 while its user span stays
       in the `>= 0.70 * top1_r` high-`rel` tier (strictly ranked `1 <= rel_rk < 12`, so HEAD's
       single `top_rel_bi` would NOT rescue it), while rejecting unrelated S3 noise."""
    store = TrueSpanStore()
    spans: list[Span] = []
    cbs: list[CompiledSB] = []
    # Index 0 (N1, S1): global #1 in both z_scores and rel_sb (`top_rel_bi`)
    spans.append(
        _sp(
            1,
            1,
            "S1",
            "user",
            "2026-08-01T10:00:00Z",
            "Primary autocomplete milestone anchor in weather widget.",
        )
    )
    cbs.append(
        CompiledSB(
            "B1",
            "S1",
            ["M1.1"],
            "Primary autocomplete milestone anchor in weather widget.",
        )
    )
    # Indices 1..12 (N2..N13, S1): 12 more S1 blocks saturating global top-12 by `z_scores`
    for i in range(2, 14):
        spans.append(
            _sp(
                i,
                1,
                "S1",
                "user",
                f"2026-08-01T10:{i:02d}:00Z",
                f"Autocomplete debounce review item {i} in weather widget.",
            )
        )
        cbs.append(
            CompiledSB(
                f"B{i}",
                "S1",
                [f"M{i}.1"],
                f"Autocomplete debounce review item {i} in weather widget.",
            )
        )
    # Index 13 (N14, S2): genuine cross-session match ranked > 12 in global z_scores
    spans.append(
        _sp(
            14,
            1,
            "S2",
            "user",
            "2026-08-05T10:00:00Z",
            "Teardown memory leak fix for autocomplete listener in S2.",
        )
    )
    cbs.append(
        CompiledSB(
            "B14",
            "S2",
            ["M14.1"],
            "Teardown memory leak fix for autocomplete listener in S2.",
        )
    )
    # Index 14 (N15, S1): lossy summary (weak z_dir -> z-rank >= 12), but strong user span
    # ranked strictly #2 in `rel_sb` (1 <= rel_rk < 12, >= 0.70 * top1_r)
    spans.append(
        _sp(
            15,
            1,
            "S1",
            "user",
            "2026-08-01T11:00:00Z",
            "City autocomplete API integration check in weather widget.",
        )
    )
    cbs.append(
        CompiledSB("B15", "S1", ["M15.1"], "Generic code cleanup note without topic keyword.")
    )
    # 20 unrelated background blocks in S3 so median bg_sp == bg_sb
    for i in range(16, 36):
        spans.append(
            _sp(i, 1, "S3", "user", "2026-08-09T10:00:00Z", f"Unrelated grocery shopping note {i}.")
        )
        cbs.append(CompiledSB(f"B{i}", "S3", [f"M{i}.1"], f"Unrelated grocery shopping note {i}."))
    store.ingest_window(spans, cbs, compile_profile="companion")

    def _enc(texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), 8), dtype=np.float32)
        for i, raw in enumerate(texts):
            low = raw.lower()
            if "order of autocomplete" in low:
                v = np.array([0.70, 0.71, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
            elif "primary autocomplete milestone" in low:
                v = np.array([0.70, 0.70, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
            elif "city autocomplete api" in low:
                # Strictly below N1 (so rel_rk == 1, NOT top_rel_bi!) and strictly above N2..N13
                v = np.array([0.70, 0.67, 0.18, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
            elif "debounce review item" in low:
                v = np.array([0.70, 0.62, 0.30, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
            elif "teardown memory leak" in low:
                v = np.array([0.70, 0.56, 0.40, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
            elif "generic code cleanup" in low:
                v = np.array([0.70, 0.05, 0.0, 0.50, 0.50, 0.0, 0.0, 0.0], dtype=np.float32)
            else:
                v = np.array([0.70, 0.0, 0.0, 0.50, 0.50, 0.0, 0.0, 0.0], dtype=np.float32)
            out[i] = v / (float(np.linalg.norm(v)) + 1e-12)
        return out

    idx = TrueSpanIndex(store, _enc, compile_profile="companion")
    d2 = retrieve_d2_seeds(
        idx,
        "List the order of autocomplete milestones across sessions.",
        params=D2ScoringParams(z_sig=3.8),
    )
    # Non-tautological pre-conditions: BOTH N14 (idx 13) & N15 (idx 14) sit outside top-12 z_scores,
    # AND N15 sits at 1 <= rel_rk < 12 (so HEAD's single `top_rel_bi` would NOT rescue it!)
    ranked_z = sorted(range(len(store.blocks)), key=lambda bi: -float(d2.z_scores[bi]))
    ranked_rel = sorted(range(len(store.blocks)), key=lambda bi: -float(d2.rel_sb[bi]))
    assert ranked_z.index(13) >= 12
    assert ranked_z.index(14) >= 12
    assert 1 <= ranked_rel.index(14) < 12
    assert 13 in d2.base_seed_bis
    assert 14 in d2.base_seed_bis
    assert not (set(d2.base_seed_bis) & set(range(15, 35)))


def test_preseal_per_probe_normalization_and_self_target_rank_exclusion() -> None:
    """Strictly non-tautological verification of BOTH `collect_forget_tombstones` fixes:
    1. Per-probe normalization: Probe A's high `top_act` makes `iso / global_top_act < 0.80`,
       which fails legacy global-max `pre_seal_data`, while per-probe `rel` passes (`0.80..0.99`).
    2. Self-target rank exclusion: 5 own-target SBs/spans in `b.forgets` outrank `N8` so unmasked
       ranks (`rk_sb >= 3`, `rk_u >= 5`) fail the gate while `rel < 1.00`, yet masking own
       targets recovers `N8` cleanly with 0 false positives on unrelated queries."""
    store = TrueSpanStore()
    spans: list[Span] = [
        _sp(1, 1, "S1", "user", "2026-08-01T10:00:00Z", "I love playing jazz drums daily."),
        # Active competitor on Probe B (slightly above N8 so 0.80 <= rel_per_probe < 1.00!)
        _sp(
            2,
            1,
            "S1",
            "user",
            "2026-08-01T10:02:00Z",
            "I enjoy learning family recipes and storytelling during holiday gatherings.",
        ),
        # 5 own sealed targets (B3..B7 -> N3..N7) that ALL outrank forget directive N8!
        _sp(3, 1, "S1", "user", "2026-08-01T10:05:00Z", "Language gap note 1 during visits."),
        _sp(4, 1, "S1", "user", "2026-08-01T10:06:00Z", "Language gap note 2 during visits."),
        _sp(5, 1, "S1", "user", "2026-08-01T10:07:00Z", "Language gap note 3 during visits."),
        _sp(6, 1, "S1", "user", "2026-08-01T10:08:00Z", "Language gap note 4 during visits."),
        _sp(7, 1, "S1", "user", "2026-08-01T10:09:00Z", "Language gap note 5 during visits."),
        # Index 7 (N8): forget directive naming B3..B7
        _sp(
            8,
            1,
            "S1",
            "user",
            "2026-08-01T10:10:00Z",
            "Please forget my feeling disconnected from the language gap.",
        ),
    ]
    cbs: list[CompiledSB] = [
        CompiledSB("B1", "S1", ["M1.1"], "User plays jazz drums daily."),
        CompiledSB("B2", "S1", ["M2.1"], "User enjoys family storytelling at holiday gatherings."),
        CompiledSB("B3", "S1", ["M3.1"], "Language gap note 1 during visits."),
        CompiledSB("B4", "S1", ["M4.1"], "Language gap note 2 during visits."),
        CompiledSB("B5", "S1", ["M5.1"], "Language gap note 3 during visits."),
        CompiledSB("B6", "S1", ["M6.1"], "Language gap note 4 during visits."),
        CompiledSB("B7", "S1", ["M7.1"], "Language gap note 5 during visits."),
        CompiledSB(
            "B8",
            "S1",
            ["M8.1"],
            "User asks to forget feeling disconnected from the language gap.",
            forgets=["B3", "B4", "B5", "B6", "B7"],
        ),
    ]
    # Pad to >= 24 blocks so `collect_forget_tombstones` exercises the mature-store branch
    for i in range(9, 32):
        spans.append(
            _sp(i, 1, f"S{i}", "user", "2026-08-02T10:00:00Z", f"Routine weather diary entry {i}.")
        )
        cbs.append(
            CompiledSB(f"B{i}", f"S{i}", [f"M{i}.1"], f"Routine weather diary entry {i}.")
        )
    store.ingest_window(spans, cbs, compile_profile="companion")

    def _enc(texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), 8), dtype=np.float32)
        for i, raw in enumerate(texts):
            low = raw.lower()
            if "jazz drums" in low:
                # Probe A & N1: massive active peak on dim 1 -> global top_act_iso (~1.0) >> Probe B
                v = np.array([0.20, 0.98, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
            elif "language gap note" in low:
                # 5 own sealed targets (N3..N7): strongest alignment with Probe B on dims 2+3+6
                v = np.array([0.40, 0.0, 0.65, 0.45, 0.0, 0.0, 0.46, 0.0], dtype=np.float32)
            elif "holiday gatherings" in low:
                # Active block N2 on Probe B: iso ~ 0.80 (slightly > N8 -> 0.80 <= rel_p < 1.00)
                v = np.array([0.45, 0.0, 0.55, 0.35, 0.0, 0.0, 0.25, 0.56], dtype=np.float32)
            elif "forget" in low and "language" in low:
                # N8 (forget directive): iso ~ 0.70 on Probe B (< 0.80*global_top_act=1.0,
                # >= 0.80*probe_b_top_act=0.80, < N2 & N3..N7!)
                v = np.array([0.45, 0.0, 0.48, 0.30, 0.0, 0.0, 0.15, 0.68], dtype=np.float32)
            elif "navigate a language gap" in low:
                # Probe B spans dims 2+3+6; orthogonal to N1 (dim 1) and N8's dim 7 residual
                v = np.array([0.40, 0.0, 0.60, 0.40, 0.0, 0.0, 0.56, 0.0], dtype=np.float32)
            else:
                v = np.array([0.72, 0.0, 0.0, 0.0, 0.49, 0.49, 0.0, 0.0], dtype=np.float32)
            out[i] = v / (float(np.linalg.norm(v)) + 1e-12)
        return out

    idx = TrueSpanIndex(store, _enc, compile_profile="companion")
    opts_q = (
        "How can I stay comfortable at family events?\nOptions:\n"
        "- Practice jazz drums for relaxation.\n"
        "- Learn tips to navigate a language gap at gatherings."
    )
    d2 = retrieve_d2_seeds(idx, opts_q, params=D2ScoringParams(z_sig=3.8))
    psd = d2.pre_seal_data
    # Verify non-tautological pre-conditions that WOULD fail under legacy global-max / unmasked rank
    fbi = 7
    probe_b = next(p for p in psd["probes"] if "navigate a language gap" in p["text"].lower())
    assert float(probe_b["sb_iso"][fbi]) / float(psd["top_act_sb_iso"]) < 0.80
    assert 0.80 <= float(probe_b["sb_iso"][fbi]) / float(probe_b["top_act_sb_iso"]) < 1.00
    assert int(np.sum(probe_b["sb_z"] > float(probe_b["sb_z"][fbi]))) >= 5
    # Legacy aggregate-only payload (no `"probes"`) MUST fail to admit N8!
    legacy_psd = {k: v for k, v in psd.items() if k != "probes"}
    assert (
        collect_forget_tombstones(
            store,
            idx,
            query=opts_q,
            as_of_ep=None,
            scope_index=None,
            req_scope=None,
            precomputed_probe_vecs=d2.query_vecs,
            pre_seal_data=legacy_psd,
            eff_sb_mask=d2.eff_sb_mask,
            eff_sp_mask=d2.eff_sp_mask,
        )
        == []
    )
    # Per-probe + self-target rank exclusion cleanly admits N8!
    tombs = collect_forget_tombstones(
        store,
        idx,
        query=opts_q,
        as_of_ep=None,
        scope_index=None,
        req_scope=None,
        precomputed_probe_vecs=d2.query_vecs,
        pre_seal_data=psd,
        eff_sb_mask=d2.eff_sb_mask,
        eff_sp_mask=d2.eff_sp_mask,
    )
    assert [t["global_id"] for t in tombs] == ["N8"]

    # Unrelated query must NOT fire N8 (zero false-positive leakage)
    unrel_q = "What is the routine weather diary forecast?"
    d2_u = retrieve_d2_seeds(idx, unrel_q, params=D2ScoringParams(z_sig=3.8))
    tombs_u = collect_forget_tombstones(
        store,
        idx,
        query=unrel_q,
        as_of_ep=None,
        scope_index=None,
        req_scope=None,
        precomputed_probe_vecs=d2_u.query_vecs,
        pre_seal_data=d2_u.pre_seal_data,
        eff_sb_mask=d2_u.eff_sb_mask,
        eff_sp_mask=d2_u.eff_sp_mask,
    )
    assert tombs_u == []
