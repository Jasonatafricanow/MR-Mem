"""Unit tests for Lane D (T1.4, T1.5, T2.2d):
1. T1.4: Cross-session historical wakeup replaces hard `wakeup_z_sig=2.8` truncation with
   positive-excess relative-cliff admission and dedicated prior-session semantic (`>= 6`) +
   rare-entity IDF lexical (`>= 4`) slots (while staying compact `<= 20` and OOD-safe).
2. T1.5: Terminator (`happened` past-default vs strictly-reserved open), `retracts` vs `updates`,
   `contradicts`, and human-primary subject calibration across `companion`, `work`, and `atomic`
   profiles strictly above `STATIC_SYSTEM_PREFIX_END`, with `contract.py` `re.compile` `<= 19`.
3. T2.2d: `parse_and_lock_window` primary param `allow_final_retry_markdown_unwrap` (default
   `True`) and backward-compatible alias `allow_final_retry_numeric_scrub`.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

from mr_mem_aml.truespan.contract import (
    STATIC_SYSTEM_PREFIX_END,
    CompiledSB,
    ContractViolation,
    build_window_prompt,
    parse_and_lock_window,
    split_static_dynamic_prompt,
)
from mr_mem_aml.truespan.engine import compute_whitened_null_z
from mr_mem_aml.truespan.runtime_modes import DynamicSessionRuntime, local_ngram_encode
from mr_mem_aml.truespan.segmenter import Span, presegment_messages


def _mk_span(
    idx: int,
    text: str,
    *,
    sess: str = "S0",
    role: str = "user",
    ts: str = "2026-07-01T10:00:00Z",
) -> Span:
    return Span(
        span_id=f"M{idx}.1",
        msg_id=f"M{idx}",
        msg_idx=idx,
        part_idx=1,
        session_id=sess,
        role=role,
        speaker="Assistant" if role == "assistant" else "User",
        timestamp=ts,
        kind="prose",
        full_text=text,
        source_kind="user_authored",
        time_given=bool(ts),
    )


def _crowding_anisotropic_enc(dim: int = 256):
    """Deterministic anisotropic encoder with distinct session-topic & cross-session axes."""
    axes = (
        (1, ("docker", "container", "dockerfile", "alpine", "registry", "buildkit")),
        (
            2,
            (
                "kyoto",
                "itinerary",
                "temple",
                "matcha",
                "ryokan",
                "train",
                "japan",
                "getaway",
                "sightseeing",
            ),
        ),
        (3, ("espresso", "roast", "grinder", "barista", "pour-over")),
        (4, ("ceramic", "glaze", "kiln", "stoneware")),
        (5, ("orchestra", "cello", "rehearsal", "concerto")),
    )

    def _enc(texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, dim), dtype=np.float32)
        tail = local_ngram_encode(texts, dim=dim - 16)
        sem = np.zeros((len(texts), dim), dtype=np.float32)
        sem[:, 16:] = tail * 0.40
        for r, txt in enumerate(texts):
            low = (txt or "").lower()
            for ax, kws in axes:
                hits = sum(1 for kw in kws if kw in low)
                if hits:
                    w = 0.30 if ax == 2 else 0.65
                    sem[r, ax] += w + 0.05 * min(hits, 3)
            sem_norm = max(float(np.linalg.norm(sem[r])), 1e-8)
            sem[r] /= sem_norm
        # Realistic anisotropic embedding geometry: constant shared mean axis 0 (alpha=0.70)
        # + unit-norm orthogonal semantic residual (beta=sqrt(1-alpha^2) ~= 0.714)
        out = sem * float(np.sqrt(1.0 - 0.70 * 0.70))
        out[:, 0] = 0.70
        return out

    return _enc


def test_t1_4_cross_session_wakeup_survives_sub_28_z_and_reserves_sem_and_lex_slots() -> None:
    """Verify `wakeup_historical_candidates`:
    - Wakes up >= 6 prior-session semantic blocks even when their `max_z_fused < 2.8` AND
      10 strong same-session blocks compete for slots (even with legacy `wakeup_z_sig=2.8`);
    - Reserves 4 prior-session rare-entity IDF lexical slots that same-session rare tokens
      cannot crowd out;
    - Keeps default prompt budget compact (`<= 20`) and returns 0 candidates on OOD noise."""
    enc = _crowding_anisotropic_enc(256)
    # Explicitly pass legacy wakeup_z_sig=2.8 (as persisted in older SQLite stores) to prove
    # hard 2.8 truncation no longer starves cross-session wakeup.
    rt = DynamicSessionRuntime(
        enc,
        domain="chat",
        compile_profile="companion",
        wakeup_top_k=None,
        wakeup_z_sig=2.8,
    )

    spans: list[Span] = []
    cbs: list[CompiledSB] = []
    m = 1

    # 14 neutral background blocks in S0 to establish corpus baseline (>= 24 total blocks)
    bg_topics = (
        "Reviewed municipal transit fare zones and commuter card billing.",
        "Checked balcony planter drainage holes and seasonal potting soil.",
        "Catalogued studio desk lamps, power strips, and cable organizers.",
        "Logged weekly library holds and returned overdue history volumes.",
    )
    for i in range(14):
        txt = f"{bg_topics[i % len(bg_topics)]} Note {i + 1}."
        spans.append(_mk_span(m, txt, sess="S0"))
        cbs.append(CompiledSB(f"BG{i + 1}", "S0", [f"M{m}.1"], txt))
        m += 1

    # 6 prior-session (S0) semantic blocks about Kyoto travel (moderate semantic match)
    cross_sem_markers: list[str] = []
    kyoto_notes = (
        "Booked a quiet ryokan room near the garden path for the autumn trip.",
        "Compared local train passes between eastern districts and mountain shrines.",
        "Saved recommendations for traditional matcha tea houses along the canal.",
        "Noted temple visiting hours to avoid midday tour bus crowds.",
        "Listed Kyoto itinerary stops around cedar shrines and riverside walks.",
        "Checked luggage forwarding options between the station and ryokan.",
    )
    for idx, note in enumerate(kyoto_notes, start=1):
        spans.append(_mk_span(m, note, sess="S0"))
        cbs.append(CompiledSB(f"CS{idx}", "S0", [f"M{m}.1"], note))
        cross_sem_markers.append(note)
        m += 1

    # 4 prior-session (S0) blocks carrying rare entities under semantic drift (different topic axis)
    rare_cross_tokens = ("HELIOS_GATE_11", "VORTEX_SEAL_22", "SOLSTICE_KEY_33", "AURORA_TAG_44")
    for idx, tok in enumerate(rare_cross_tokens, start=1):
        txt = f"Archived cello rehearsal orchestra score memo labeled {tok}."
        spans.append(_mk_span(m, txt, sess="S0"))
        cbs.append(CompiledSB(f"CL{idx}", "S0", [f"M{m}.1"], txt))
        m += 1

    # 12 strong same-session (S1) blocks about docker + rare S1 tokens attempting to crowd out S0
    for idx in range(1, 13):
        same_tok = f"LOCAL_PIPE_{idx:02d}"
        txt = (
            f"Optimized docker container dockerfile alpine buildkit registry layer {idx} "
            f"with tag {same_tok}."
        )
        spans.append(_mk_span(m, txt, sess="S1", ts="2026-07-10T10:00:00Z"))
        cbs.append(CompiledSB(f"SS{idx}", "S1", [f"M{m}.1"], txt))
        m += 1

    rt.store.ingest_window(spans, cbs, compile_profile="companion")

    # Identify stored global_ids for S0 semantic & S0 rare-lexical blocks
    cross_sem_gids = {
        b.global_id for b in rt.store.blocks if b.session_id == "S0" and b.text in cross_sem_markers
    }
    cross_lex_gids = {
        b.global_id
        for b in rt.store.blocks
        if b.session_id == "S0" and any(t in b.text for t in rare_cross_tokens)
    }
    assert len(cross_sem_gids) == 6
    assert len(cross_lex_gids) == 4

    # 1. Semantic sub-2.8 cross-session probe alongside heavy same-session docker match:
    #    proves all 6 prior-session semantic blocks wake up despite max_z_fused < 2.8 and
    #    12 competing same-session docker blocks.
    win_sem = [
        _mk_span(
            m + 1,
            "Re-running docker container dockerfile alpine buildkit registry with "
            "LOCAL_PIPE_01 LOCAL_PIPE_02 LOCAL_PIPE_03 LOCAL_PIPE_04.",
            sess="S1",
            ts="2026-07-10T11:00:00Z",
        ),
        _mk_span(
            m + 2,
            "Thinking again about our Japan sightseeing getaway plans.",
            sess="S1",
            ts="2026-07-10T11:05:00Z",
        ),
    ]

    # Verify at least 3 Kyoto S0 blocks actually have z_dir < 2.8 under whitened Z
    # (confirming legacy wakeup_z_sig=2.8 would have dropped them).
    ro = rt.readout()
    q_kyoto = enc([win_sem[1].full_text])[0]
    qc = q_kyoto - ro.corpus_mean_vec[0]
    q_iso = (qc / (float(np.linalg.norm(qc)) + 1e-12)).astype(np.float32)
    z_dir = compute_whitened_null_z(
        (ro.v_sbs_iso @ q_iso).astype(np.float32),
        ro.sat_bm_sbs.raw_score(win_sem[1].full_text),
        ro.active_sb_mask,
    )
    sub_28_kyoto = [
        b.global_id
        for bi, b in enumerate(rt.store.blocks)
        if b.global_id in cross_sem_gids and float(z_dir[bi]) < 2.8
    ]
    assert len(sub_28_kyoto) >= 3, f"Expected >=3 Kyoto S0 blocks with z < 2.8, got {sub_28_kyoto}"

    _, woken_sem = rt.wakeup_historical_candidates(win_sem, exclude_ids=set())
    assert len(woken_sem) <= 20
    assert cross_sem_gids.issubset(woken_sem)
    same_woken = {g for g in woken_sem if rt.store.block_by_id[g].session_id == "S1"}
    assert len(same_woken) >= 2

    # 2. Combined semantic + rare-entity IDF lexical probe:
    #    proves all 4 prior-session rare-entity blocks wake up without being crowded out by
    #    same-session rare tokens LOCAL_PIPE_01..04, while staying compact (<= 20).
    win_lex = [
        *win_sem,
        _mk_span(
            m + 3,
            "Cross-check earlier items HELIOS_GATE_11 VORTEX_SEAL_22 "
            "SOLSTICE_KEY_33 AURORA_TAG_44.",
            sess="S1",
            ts="2026-07-10T11:06:00Z",
        ),
    ]
    _, woken_lex = rt.wakeup_historical_candidates(win_lex, exclude_ids=set())
    assert len(woken_lex) <= 20
    assert cross_lex_gids.issubset(woken_lex)
    assert len((cross_sem_gids | cross_lex_gids) & woken_lex) >= 7

    # 3. Unrelated OOD query wakes 0 noise blocks
    ood_win = [_mk_span(m + 10, "qxzwvjklmn plmnbvcxza rtyuioplkj", sess="S2")]
    _, ood_woken = rt.wakeup_historical_candidates(ood_win, exclude_ids=set())
    assert ood_woken == set()


def test_t1_4_small_store_cross_session_slot_reservation() -> None:
    """Even on small stores (< 24 blocks, non-whitened branch), prior-session blocks are
    never crowded out by same-session blocks when `wakeup_top_k` is bounded."""
    rt = DynamicSessionRuntime(
        local_ngram_encode,
        domain="chat",
        compile_profile="companion",
        wakeup_top_k=8,
    )
    spans: list[Span] = []
    cbs: list[CompiledSB] = []
    m = 1
    for i in range(1, 5):
        txt = f"Prior session greenhouse orchid watering schedule note {i}."
        spans.append(_mk_span(m, txt, sess="S0"))
        cbs.append(CompiledSB(f"P{i}", "S0", [f"M{m}.1"], txt))
        m += 1
    for i in range(1, 9):
        txt = f"Current session database migration shard script note {i}."
        spans.append(_mk_span(m, txt, sess="S1", ts="2026-07-05T10:00:00Z"))
        cbs.append(CompiledSB(f"C{i}", "S1", [f"M{m}.1"], txt))
        m += 1
    rt.store.ingest_window(spans, cbs, compile_profile="companion")

    win = [
        _mk_span(m + 1, "Update database migration shard script steps.", sess="S1"),
        _mk_span(m + 2, "Check greenhouse orchid watering schedule from last week.", sess="S1"),
    ]
    _, woken_ids = rt.wakeup_historical_candidates(win, exclude_ids=set())
    cross_woken = {g for g in woken_ids if rt.store.block_by_id[g].session_id == "S0"}
    assert len(woken_ids) <= 8
    assert len(cross_woken) >= 3


def test_t1_5_terminator_retracts_human_primary_prompt_calibration_and_regex_budget() -> None:
    """Verify all 3 prompt profiles (`companion`, `work`, `atomic` x both):
    - Clarify `"past"` as default (including present-tense summaries & requests) and `"open"`
      strictly for uncompleted future plans/intents;
    - Distinguish `updates` (world state evolved) vs `retracts` (claim corrected as mistaken);
    - Reinforce human-primary subject (not `"Assistant provides..."`) and `contradicts`;
    - Keep ALL instructions strictly above `STATIC_SYSTEM_PREFIX_END`, with 0 `!`/`！`,
      100% KV cache prefix invariance, and `contract.py` `re.compile` count `<= 19`."""
    sp1 = [_mk_span(1, "User implements a responsive contact form.", sess="S1")]
    sp2 = [
        _mk_span(
            9,
            "User changes project timeline.",
            sess="S9",
            ts="2026-08-20T12:00:00Z",
        )
    ]

    for profile in ("companion", "work"):
        for atomic in (False, True):
            for mode in (("batch",) if atomic else ("batch", "dynamic")):
                p1 = build_window_prompt(
                    sp1,
                    compile_profile=profile,
                    mode=mode,
                    atomic_truespan=atomic,
                    reference_timestamp="2026-07-01T10:00:00Z",
                )
                p2 = build_window_prompt(
                    sp2,
                    compile_profile=profile,
                    mode=mode,
                    atomic_truespan=atomic,
                    active_steps=["N1 [S0]: User plans to visit Kyoto next month"],
                    reference_timestamp="2026-08-20T12:00:00Z",
                )
                assert STATIC_SYSTEM_PREFIX_END in p1 and STATIC_SYSTEM_PREFIX_END in p2
                h1, tail1 = split_static_dynamic_prompt(p1)
                h2, _ = split_static_dynamic_prompt(p2)

                # Byte-identical frozen static KV prefix & calm punctuation invariant
                assert h1 == h2, f"KV prefix drift for {profile}/{mode}/atomic={atomic}"
                assert "!" not in h1 and "！" not in h1
                assert "N1 [S0]" not in h1 and "2026-07-01" not in h1
                assert "User implements a responsive contact form." in tail1

                # T1.5 happened calibration: past default + narrative present-tense + strict open
                assert '`"past"` as the DEFAULT' in h1
                assert '"User asks..."' in h1
                assert '"User implements..."' in h1
                assert '"User prefers..."' in h1
                assert 'Reserve `"open"` STRICTLY' in h1
                assert "uncompleted future plans" in h1

                # T1.5 updates vs retracts distinction
                assert "`updates` vs `retracts`" in h1
                assert "corrected as mistaken" in h1
                assert "misspoke" in h1

                # T1.5 human-primary subject & contradicts emphasis
                assert "human-primary" in h1.lower()
                assert "Assistant provides..." in h1
                assert "directly conflicts with an earlier un-retracted active" in h1

    # Strict regex dehydration budget: contract.py re.compile count <= 19
    contract_src = (
        Path(__file__).resolve().parents[1] / "src" / "mr_mem_aml" / "truespan" / "contract.py"
    ).read_text(encoding="utf-8")
    assert len(re.findall(r"\bre\.compile\(", contract_src)) <= 19


def test_t2_2d_parse_and_lock_window_markdown_unwrap_and_legacy_alias() -> None:
    """Verify `parse_and_lock_window` supports primary kwarg `allow_final_retry_markdown_unwrap`
    (default `True`) and honors legacy alias `allow_final_retry_numeric_scrub` when passed."""
    spans = presegment_messages(
        [
            {
                "session_id": "S1",
                "role": "user",
                "content": "Update the retry timeout in gateway_router.py for health checks.",
            }
        ]
    )
    fenced_payload = json.dumps(
        {
            "blocks": [
                {
                    "id": "B1",
                    "spans": ["M1.1"],
                    "text": (
                        "User updates retry timeout in ```text\ngateway_router.py\n``` "
                        "for health checks"
                    ),
                    "happened": "past",
                }
            ],
            "carry_from": None,
        }
    )

    # Default (`allow_final_retry_markdown_unwrap=True`) unwraps accidental fences non-destructively
    cbs_default, _ = parse_and_lock_window(fenced_payload, spans, compile_profile="work")
    assert len(cbs_default) == 1
    assert "```" not in cbs_default[0].text
    assert "gateway_router.py" in cbs_default[0].text

    # Explicit primary parameter False rejects fenced code block
    with pytest.raises(ContractViolation, match="code block"):
        parse_and_lock_window(
            fenced_payload,
            spans,
            compile_profile="work",
            allow_final_retry_markdown_unwrap=False,
        )

    # Explicit primary parameter True unwraps cleanly
    cbs_primary_true, _ = parse_and_lock_window(
        fenced_payload,
        spans,
        compile_profile="work",
        allow_final_retry_markdown_unwrap=True,
    )
    assert "```" not in cbs_primary_true[0].text and "gateway_router.py" in cbs_primary_true[0].text

    # Legacy alias `allow_final_retry_numeric_scrub=False` overrides default & rejects cleanly
    with pytest.raises(ContractViolation, match="code block"):
        parse_and_lock_window(
            fenced_payload,
            spans,
            compile_profile="work",
            allow_final_retry_numeric_scrub=False,
        )

    # Legacy alias `allow_final_retry_numeric_scrub=True` overrides primary=False & unwraps cleanly
    cbs_legacy_true, _ = parse_and_lock_window(
        fenced_payload,
        spans,
        compile_profile="work",
        allow_final_retry_markdown_unwrap=False,
        allow_final_retry_numeric_scrub=True,
    )
    assert "```" not in cbs_legacy_true[0].text and "gateway_router.py" in cbs_legacy_true[0].text


def test_pending_frontier_excludes_compiled_unbound_assistant_subspans() -> None:
    """After a window commits with `carry_from=None`, unbound assistant sub-spans remain in
    readout subordination and MUST NOT leak into `_pending_frontier_spans` of the next window."""
    rt = DynamicSessionRuntime(local_ngram_encode, compile_profile="companion")
    spans = [
        _mk_span(1, "Please explain how SQLite WAL checkpoints work.", sess="S1", role="user"),
        Span(
            span_id="M2.1",
            msg_id="M2",
            msg_idx=2,
            part_idx=1,
            session_id="S1",
            role="assistant",
            speaker="Assistant",
            timestamp="2026-08-01T10:00:05Z",
            kind="prose",
            full_text="SQLite WAL checkpoints flush frames back into the main database file.",
        ),
        Span(
            span_id="M2.2",
            msg_id="M2",
            msg_idx=2,
            part_idx=2,
            session_id="S1",
            role="assistant",
            speaker="Assistant",
            timestamp="2026-08-01T10:00:05Z",
            kind="prose",
            full_text="Optional tutorial appendix explaining passive vs truncate checkpoint modes.",
        ),
    ]
    cbs = [
        CompiledSB(
            "B1",
            "S1",
            ["M1.1", "M2.1"],
            "User asks how SQLite WAL checkpoints flush frames to the database.",
        )
    ]
    rt.store.ingest_window(spans, cbs, compile_profile="companion")
    rt.settle_compiled_spans(spans, carried_spans=())
    assert rt._pending_frontier_spans("S1") == []


def test_resolve_orphan_self_forgets_targets_standing_predecessor_without_collateral_wipe() -> None:
    """`resolve_orphan_self_forgets` resolves an immediate `standing=True` predecessor cleanly
    and avoids blindly archiving multiple unrelated collateral blocks."""
    rt = DynamicSessionRuntime(local_ngram_encode, compile_profile="companion")
    prior_spans = [
        _mk_span(1, "I enjoy weekend mountain cycling along coastal trails.", sess="S1"),
        _mk_span(2, "I prefer black coffee without sugar in the morning.", sess="S1"),
    ]
    prior_cbs = [
        CompiledSB("B1", "S1", ["M1.1"], "User enjoys weekend mountain cycling on coastal trails."),
        CompiledSB("B2", "S1", ["M2.1"], "User prefers black coffee without sugar in the morning."),
    ]
    rt.store.ingest_window(prior_spans, prior_cbs, compile_profile="companion")

    win_spans = [
        _mk_span(
            3, "How can I manage intense pressure before major stage performances?", sess="S1"
        ),
        Span(
            span_id="M4.1",
            msg_id="M4",
            msg_idx=4,
            part_idx=1,
            session_id="S1",
            role="assistant",
            speaker="Assistant",
            timestamp="2026-08-01T10:02:05Z",
            kind="prose",
            full_text="Breathing drills help ease pressure to prove your worth to audiences.",
        ),
        _mk_span(
            5,
            "Please forget the detail about feeling pressure to constantly prove my worth.",
            sess="S1",
        ),
    ]
    win_cbs = [
        CompiledSB(
            "B1",
            "S1",
            ["M3.1", "M4.1"],
            "User asks how to manage intense pressure before major stage performances.",
            standing=True,
        ),
        CompiledSB(
            "B2",
            "S1",
            ["M5.1"],
            "User asks to forget feeling pressure to prove their worth.",
            forgets=["SELF"],
        ),
    ]
    resolved = rt.resolve_orphan_self_forgets(win_cbs, win_spans)
    assert win_cbs[1].forgets == ["B1"]
    assert resolved == ["B1"]
    assert "N1" not in win_cbs[1].forgets and "N2" not in win_cbs[1].forgets
