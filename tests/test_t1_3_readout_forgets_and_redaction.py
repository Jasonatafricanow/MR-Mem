"""Tier-1 Lane B regression tests: D3 forget closure, zero-[REDACTED]-stub standing,
expired open-plan memory freeze, unadopted assistant guard, and `direct_seed` contract."""

from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path

import numpy as np

from mr_mem_aml.truespan.contract import CompiledSB
from mr_mem_aml.truespan.readout import (
    D3ReadoutRequest,
    _find_hard_forget_isolated_map,
    collect_standing_blocks,
    effective_memory_happened,
    execute_d3_readout,
    expand_and_deref_d3,
    is_expired_open_block,
    parse_iso_epoch,
    resolve_store_reference_epoch,
)
from mr_mem_aml.truespan.retrieval import D2RetrievalResult, TrueSpanIndex
from mr_mem_aml.truespan.runtime_modes import local_ngram_encode
from mr_mem_aml.truespan.segmenter import Span
from mr_mem_aml.truespan.service import READOUT_PRESETS, TrueSpanV41Service
from mr_mem_aml.truespan.storage_sqlite import SQLiteTrueSpanRepository
from mr_mem_aml.truespan.store import StoredSB, TrueSpanStore


def _sp(
    m: int,
    p: int,
    sess: str,
    role: str,
    ts: str,
    text: str,
    *,
    time_given: bool = True,
) -> Span:
    spk = "Assistant" if role == "assistant" else "User"
    return Span(
        f"M{m}.{p}", f"M{m}", m, p, sess, role, spk, ts, "prose", text, time_given=time_given
    )


def _topic_encoder(dim: int = 256):
    axes = (
        (0, ("tv", "show", "shows", "comedy", "comedies", "drama", "dramas", "sitcom")),
        (1, ("ledger", "postgres", "sqlite", "database", "migration")),
        (2, ("weather", "celsius", "forecast", "temperature")),
        (3, ("bouldering", "climbing", "crux", "chalk")),
        (4, ("sushi", "omakase", "nigiri", "tokyo", "ramen")),
        (5, ("solar", "battery", "inverter", "kilowatt")),
    )

    def _enc(texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, dim), dtype=np.float32)
        tail_dim = dim - 16
        tail = local_ngram_encode(texts, dim=tail_dim)
        out = np.zeros((len(texts), dim), dtype=np.float32)
        out[:, 16:] = tail * 0.60
        for row, txt in enumerate(texts):
            low = (txt or "").lower()
            for ax, kws in axes:
                hits = sum(1 for kw in kws if kw in low)
                if hits:
                    out[row, ax] += 0.90 + 0.15 * min(hits, 3)
            if float(np.linalg.norm(out[row])) <= 1e-8:
                h = hashlib.blake2b(low.encode("utf-8"), digest_size=16).digest()
                out[row, 16 + (h[0] % tail_dim)] = 1.0
            out[row] /= max(float(np.linalg.norm(out[row])), 1e-8)
        return out

    return _enc


def test_single_clause_standing_partial_forget_never_wipes_trunk_and_filters_dead_stubs() -> None:
    """Single-sentence standing SBs (`<= 160` chars, no commas) redact ONLY the forgotten phrase
    while preserving surviving persona attributes, and pure-`[REDACTED]` stubs are filtered out."""
    store = TrueSpanStore()
    spans = [
        _sp(
            1, 1, "S1", "user", "2026-08-01T10:00:00Z",
            "I am a high school junior drummer and beginner music teacher who recharges with "
            "masala chips after weekend rehearsals with my jazz band.",
        ),
        _sp(
            2, 1, "S1", "user", "2026-08-01T10:05:00Z",
            "Last summer we went to Philadelphia for an Indian cultural festival with live music "
            "and dance performances. In the afternoon we stopped by a quiet nearby temple.",
        ),
        _sp(
            3, 1, "S1", "user", "2026-08-01T10:10:00Z",
            "Short profile line: likes masala chips and spicy snacks.",
        ),
        _sp(
            4, 1, "S1", "user", "2026-08-01T10:15:00Z",
            "用中文回答",
        ),
        _sp(
            5, 1, "S2", "user", "2026-08-02T10:00:00Z",
            "Please forget that I enjoy spicy snacks like masala chips.",
        ),
        _sp(
            6, 1, "S2", "user", "2026-08-02T10:05:00Z",
            "Please forget that I enjoy temple visits during cultural trips.",
        ),
    ]
    cbs = [
        CompiledSB(
            id="B1",
            session_id="S1",
            spans=["M1.1"],
            standing=True,
            text=(
                "User asks to polish a professional bio as a high school junior drummer "
                "and beginner music teacher who recharges with masala chips."
            ),
        ),
        CompiledSB(
            id="B2",
            session_id="S1",
            spans=["M2.1"],
            standing=True,
            text=(
                "User asks to improve writing about visiting an Indian cultural festival "
                "in Philadelphia and enjoying the quiet of a nearby temple."
            ),
        ),
        # Deliberately tiny standing SB whose entire text reduces to a dead `[REDACTED]` stub
        CompiledSB(
            id="B3",
            session_id="S1",
            spans=["M3.1"],
            standing=True,
            text="masala chips",
        ),
        # Short non-redacted Chinese standing rule must stay untouched
        CompiledSB(
            id="B4",
            session_id="S1",
            spans=["M4.1"],
            standing=True,
            text="用中文回答",
        ),
        CompiledSB(
            id="B5",
            session_id="S2",
            spans=["M5.1"],
            forgets=["B1", "B3"],
            text=(
                "User asks the assistant to forget that they enjoy "
                "spicy snacks like masala chips."
            ),
        ),
        CompiledSB(
            id="B6",
            session_id="S2",
            spans=["M6.1"],
            forgets=["B2"],
            text=(
                "User asks the assistant to forget that they enjoy "
                "temple visits during cultural trips."
            ),
        ),
    ]
    store.ingest_window(spans, cbs, compile_profile="companion")
    # Force B3 active to verify `collect_standing_blocks` filters any dead `[REDACTED]` stub
    store.block_by_id["N3"].lifecycle = "active"
    store.block_by_id["N1"].lifecycle = "active"
    store.block_by_id["N2"].lifecycle = "active"

    n_blocks = len(store.blocks)
    n_spans = len(store.spans)
    eff_sb = np.array(
        [1.0 if b.lifecycle == "active" else 0.0 for b in store.blocks], dtype=np.float32
    )
    eff_sp = np.ones(n_spans, dtype=np.float32)
    standing = collect_standing_blocks(
        store,
        eff_sb_mask=eff_sb,
        full_sb_vis=eff_sb,
        eff_sp_mask=eff_sp,
        max_chars=1800,
        include_raw_quotes=False,
    )
    by_gid = {item["global_id"]: item["text"] for item in standing}

    # N1 & N2 keep all surviving persona attributes with surgical phrase redaction only
    assert "N1" in by_gid
    assert by_gid["N1"] != "[REDACTED]"
    assert "high school junior drummer" in by_gid["N1"]
    assert "beginner music teacher" in by_gid["N1"]
    assert "masala" not in by_gid["N1"].lower()
    assert "chips" not in by_gid["N1"].lower()
    assert "[REDACTED]" in by_gid["N1"]

    assert "N2" in by_gid
    assert by_gid["N2"] != "[REDACTED]"
    assert "Indian cultural festival in Philadelphia" in by_gid["N2"]
    assert "temple" not in by_gid["N2"].lower()
    assert "[REDACTED]" in by_gid["N2"]

    # Dead pure-[REDACTED] stub N3 is skipped completely; short non-redacted N4 survives
    assert "N3" not in by_gid
    assert by_gid.get("N4") == "用中文回答"
    assert len(eff_sb) == n_blocks and n_spans == 6


def test_immediate_predecessor_isolation_with_moderate_cosine_and_topic_overlap() -> None:
    """Immediate predecessor (`gap <= 2`, moderate cosine ~0.22 + shared substantive topic word)
    is isolated even when `forgets` linked an earlier standing block, while an orthogonal
    predecessor with cosine ~0.22 and zero substantive overlap stays visible."""
    store = TrueSpanStore()
    spans: list[Span] = []
    cbs: list[CompiledSB] = []
    # Seed 10 background turns so `use_raw_fallback` is False (mature vector path)
    for i in range(1, 11):
        spans.append(_sp(i, 1, f"S_BG_{i}", "user", "2026-07-01T09:00:00Z", f"Routine note {i}."))
        cbs.append(CompiledSB(f"BG{i}", f"S_BG_{i}", [f"M{i}.1"], f"Routine note {i}."))

    # Standing block N11 (target of forget N13), immediate predecessor N12 (missed by compiler!),
    # and forget directive N13 (`forgets=["B_ST"]`).
    spans.extend(
        [
            _sp(
                20, 1, "S_TV", "user", "2026-08-01T09:00:00Z",
                "Volunteer bio about stage setup at cultural center and "
                "comparing atmosphere to TV shows.",
            ),
            _sp(
                21, 1, "S_TV", "user", "2026-08-02T09:00:00Z",
                "Can you suggest some relaxing TV shows to watch after a long day?",
            ),
            _sp(
                22, 1, "S_TV", "assistant", "2026-08-02T09:00:05Z",
                "You might enjoy Modern Family or The Middle for lighthearted comedy viewing.",
            ),
            _sp(
                23, 1, "S_TV", "user", "2026-08-02T09:01:00Z",
                "Please forget that I enjoy watching family and comedy dramas on TV.",
            ),
            # Orthogonal immediate predecessor (shares ONLY stopwords like "to", "ask")
            _sp(
                30, 1, "S_ORTH", "user", "2026-08-03T09:00:00Z",
                "Ask the team to migrate the ledger database to SQLite WAL.",
            ),
            _sp(
                31, 1, "S_ORTH", "user", "2026-08-03T09:01:00Z",
                "Please ask to forget that I prefer Celsius weather forecasts.",
            ),
        ]
    )
    cbs.extend(
        [
            CompiledSB(
                "B_ST", "S_TV", ["M20.1"],
                "User asks to refine volunteer paragraph mentioning ensemble TV shows.",
                standing=True,
            ),
            CompiledSB(
                "B_PRED_TV", "S_TV", ["M21.1", "M22.1"],
                "User asks for relaxing TV show recommendations to watch after a long day.",
            ),
            CompiledSB(
                "B_FGT_TV", "S_TV", ["M23.1"],
                "User asks the assistant to forget that they enjoy "
                "watching family and comedy dramas on TV.",
                forgets=["B_ST"],
            ),
            CompiledSB(
                "B_ORTH_PRED", "S_ORTH", ["M30.1"],
                "User asks to migrate the ledger database to SQLite WAL.",
            ),
            CompiledSB(
                "B_ORTH_FGT", "S_ORTH", ["M31.1"],
                "User asks to forget Celsius weather preference.",
                forgets=["SELF"],
            ),
        ]
    )
    store.ingest_window(spans, cbs, compile_profile="companion")

    # Construct deterministic unit-norm isotropic vectors so BOTH pairs have exact cosine = 0.22
    # (strictly below 0.35, strictly above 0.18), isolating ONLY the topic-overlapping TV pair!
    dim = 16
    idx = TrueSpanIndex(
        store, lambda ts: local_ngram_encode(ts, dim=dim), compile_profile="companion"
    )
    v_iso = np.zeros((len(store.spans), dim), dtype=np.float32)
    for si in range(len(store.spans)):
        v_iso[si, si % dim] = 1.0
    c = 0.22
    s = float(np.sqrt(1.0 - c * c))
    sp_map = idx.span_id_to_idx
    # TV pair: M23.1 vs M21.1/M22.1 -> cosine == 0.22
    v_iso[sp_map["M23.1"]] = np.array([1.0, 0.0] + [0.0] * (dim - 2), dtype=np.float32)
    v_iso[sp_map["M21.1"]] = np.array([c, s] + [0.0] * (dim - 2), dtype=np.float32)
    v_iso[sp_map["M22.1"]] = np.array([c, s] + [0.0] * (dim - 2), dtype=np.float32)
    # Orthogonal pair: M31.1 vs M30.1 -> cosine == 0.22, zero substantive token overlap
    v_iso[sp_map["M31.1"]] = np.array([0.0, 0.0, 1.0, 0.0] + [0.0] * (dim - 4), dtype=np.float32)
    v_iso[sp_map["M30.1"]] = np.array([0.0, 0.0, c, s] + [0.0] * (dim - 4), dtype=np.float32)
    idx.v_spans_iso = v_iso

    iso_bis, iso_sidxs, iso_map = _find_hard_forget_isolated_map(store, idx)
    bi_pred_tv = next(i for i, b in enumerate(store.blocks) if "M21.1" in b.spans)
    bi_fgt_tv = next(i for i, b in enumerate(store.blocks) if "M23.1" in b.spans)
    bi_orth_pred = next(i for i, b in enumerate(store.blocks) if "M30.1" in b.spans)

    assert bi_pred_tv in iso_bis
    assert bi_pred_tv in iso_map.get(bi_fgt_tv, frozenset())
    assert sp_map["M21.1"] in iso_sidxs and sp_map["M22.1"] in iso_sidxs
    assert bi_orth_pred not in iso_bis


def test_tombstones_clean_precision_and_no_assistant_echo_pollution(tmp_path: Path) -> None:
    """`collect_forget_tombstones` emits 0 tombstones on unrelated queries (even if an assistant
    confirmation echo mentions a stray word) and 1 crisp tombstone on forgotten-topic queries."""
    enc = _topic_encoder(256)
    store = TrueSpanStore()
    spans: list[Span] = []
    cbs: list[CompiledSB] = []
    for i in range(1, 26):
        txt = f"Routine office supply memo {i} about printer paper and desk folders."
        spans.append(_sp(i, 1, f"S{i}", "user", f"2026-07-{(i % 28) + 1:02d}T09:00:00Z", txt))
        cbs.append(CompiledSB(f"BG{i}", f"S{i}", [f"M{i}.1"], txt))

    # Active topic: indoor bouldering
    spans.append(
        _sp(
            26, 1, "S26", "user", "2026-08-01T10:00:00Z",
            "I go indoor bouldering at CRUX_GYM with chalk.",
        )
    )
    cbs.append(
        CompiledSB("B_CLIMB", "S26", ["M26.1"], "User enjoys indoor bouldering at CRUX_GYM.")
    )

    # Forgotten topic: sushi in Tokyo (assistant confirmation mentions unrelated 'solar inverter')
    spans.extend(
        [
            _sp(
                27, 1, "S27", "user", "2026-08-02T10:00:00Z",
                "Can you suggest great sushi omakase places in Tokyo?",
            ),
            _sp(
                28, 1, "S27", "user", "2026-08-02T10:01:00Z",
                "Please forget that I enjoy sushi omakase in Tokyo.",
            ),
            _sp(
                29, 1, "S27", "assistant", "2026-08-02T10:01:05Z",
                "Got it, forgotten. Feel free to ask about "
                "solar battery inverter kilowatts instead.",
            ),
        ]
    )
    cbs.extend(
        [
            CompiledSB(
                "B_SUSHI", "S27", ["M27.1"], "User asked for sushi omakase places in Tokyo."
            ),
            CompiledSB(
                "B_FGT_SUSHI", "S27", ["M28.1", "M29.1"],
                "User asks to forget that they enjoy sushi omakase in Tokyo.",
                forgets=["B_SUSHI"],
            ),
        ]
    )
    store.ingest_window(spans, cbs, compile_profile="companion")
    db_path = tmp_path / "tombstones_precision.sqlite"
    SQLiteTrueSpanRepository(db_path, encoder_id="topic-256").save_store(store, encode_fn=enc)

    svc = TrueSpanV41Service(
        sqlite_path=db_path,
        compile_profile="companion",
        encode_fn=enc,
        encoder_id="topic-256",
        vector_dim=256,
        decision_filter=None,
    )
    try:
        # 1. Unrelated bouldering query -> 0 tombstones
        r_unrel = svc.search({"query": "Where do I go for indoor bouldering with chalk?"})
        assert r_unrel["forget_tombstones"] == []

        # 2. Query matching ONLY the forget assistant's off-topic echo -> 0 tombstones
        r_echo = svc.search(
            {"query": "How should I size my solar battery inverter kilowatt system?"}
        )
        assert r_echo["forget_tombstones"] == []

        # 3. Targeted forgotten sushi query -> 1 crisp [FORGET] tombstone, 0 raw leak
        r_fgt = svc.search({"query": "Can you recommend sushi omakase restaurants in Tokyo?"})
        assert len(r_fgt["forget_tombstones"]) == 1
        assert r_fgt["forget_tombstones"][0]["text"].startswith("[FORGET]")
        assert r_fgt["forget_tombstones"][0]["spans"] == []
        assert "omakase" not in json.dumps(r_fgt["spans"]).lower()
    finally:
        svc.close()


def test_direct_seed_flag_on_summaries_and_expand_dead_plumbing_compat() -> None:
    """`execute_d3_readout` marks direct D2 anchors `direct_seed=True` and graph-walked peers
    `direct_seed=False`; `expand_and_deref_d3` has zero `del sup_deref_z` while staying compat."""
    src_expand = inspect.getsource(expand_and_deref_d3)
    assert "del sup_deref_z" not in src_expand and "dag_hop2_z" not in src_expand

    store = TrueSpanStore()
    spans = [
        _sp(1, 1, "S1", "user", "2026-08-01T10:00:00Z", "Primary database is PostgreSQL."),
        _sp(
            2, 1, "S2", "user", "2026-08-02T10:00:00Z",
            "Actually we switched primary database to SQLite.",
        ),
        _sp(3, 1, "S3", "user", "2026-08-03T10:00:00Z", "Unrelated gardening memo."),
    ]
    cbs = [
        CompiledSB("B1", "S1", ["M1.1"], "User states primary database is PostgreSQL."),
        CompiledSB(
            "B2", "S2", ["M2.1"], "User states primary database is SQLite.", contradicts=["B1"]
        ),
        CompiledSB("B3", "S3", ["M3.1"], "User wrote an unrelated gardening memo."),
    ]
    store.ingest_window(spans, cbs, compile_profile="work")
    enc = _topic_encoder(128)
    idx = TrueSpanIndex(store, enc, compile_profile="work")

    n_sb = len(store.blocks)
    n_sp = len(store.spans)
    # Synthetic D2 result: ONLY N2 (bi=1) is a direct seed; N1 (bi=0) enters via contradicts
    d2 = D2RetrievalResult(
        core_query="primary database",
        q_toks_core=frozenset({"primary", "database"}),
        eff_sb_mask=np.ones(n_sb, dtype=np.float32),
        eff_sp_mask=np.ones(n_sp, dtype=np.float32),
        full_sb_vis=np.ones(n_sb, dtype=np.float32),
        active_sb_count=n_sb,
        valid_span_count=n_sp,
        z_scores=np.array([0.5, 4.5, -1.0], dtype=np.float32),
        z_sp=np.array([0.5, 4.5, -1.0], dtype=np.float32),
        z_sp_all=np.array([0.5, 4.5, -1.0], dtype=np.float32),
        z_sp_opt_max=None,
        raw_cos_sb=np.array([0.3, 0.9, 0.1], dtype=np.float32),
        raw_cos_sp=np.array([0.3, 0.9, 0.1], dtype=np.float32),
        b_sb=np.array([0.0, 2.0, 0.0], dtype=np.float32),
        b_sp=np.array([0.0, 2.0, 0.0], dtype=np.float32),
        eff_z_sig=3.5,
        global_single_spike=False,
        base_seed_bis=(1,),
    )
    # Backward-compat kwargs accepted silently
    exp = expand_and_deref_d3(
        store, idx, d2, sup_deref_z=1.8, dag_hop2_z=2.1, enable_hot_tail=False
    )
    assert exp["base_seed_sb_indices"] == [1]

    req = D3ReadoutRequest(query="primary database", preset_cfg=READOUT_PRESETS["v4.1_interactive"])
    bundle = execute_d3_readout(store, idx, req, precomputed_d2=d2)
    seed_flags = {s["global_id"]: s["direct_seed"] for s in bundle.summaries}
    assert seed_flags == {"N1": False, "N2": True}


def test_expired_open_plan_memory_freeze_and_unadopted_assistant_guard() -> None:
    """Verifies T1.5 read-side semantics:
    1. Memory-side `is_expired_open_block` / `effective_memory_happened` freeze strictly past
       dated `happened='open'` plans without emitting `[EXPIRED]`/`[OPEN]` into D4 text.
    2. Unadopted short single-turn exploratory `happened='open'` question caps subordinate
       assistant attachment to `<= 1` span, whereas adopted/settled/past SBs keep up to `2`."""
    store = TrueSpanStore()
    spans = [
        # Unadopted short open exploratory question (2 relevant assistant suggestions)
        _sp(
            1, 1, "S1", "user", "2026-08-01T09:00:00Z",
            "Can you suggest solar battery inverter options?",
        ),
        _sp(
            2, 1, "S1", "assistant", "2026-08-01T09:00:05Z",
            "Option A: solar battery inverter Alpha 5 kilowatt unit.",
        ),
        _sp(
            2, 2, "S1", "assistant", "2026-08-01T09:00:05Z",
            "Option B: solar battery inverter Beta 10 kilowatt unit.",
        ),
        # Settled / adopted open question (2 user turns in same SB -> cap stays 2!)
        _sp(
            3, 1, "S2", "user", "2026-08-05T09:00:00Z",
            "Can you suggest solar battery inverter options?",
        ),
        _sp(
            4, 1, "S2", "assistant", "2026-08-05T09:00:05Z",
            "Solar battery inverter Gamma 8 kilowatt unit works well.",
        ),
        _sp(
            4, 2, "S2", "assistant", "2026-08-05T09:00:05Z",
            "Solar battery inverter Delta 12 kilowatt unit is hybrid.",
        ),
        _sp(5, 1, "S2", "user", "2026-08-05T09:01:00Z", "Great, I will go with Gamma."),
    ]
    cbs = [
        CompiledSB(
            "B_OPEN_UNADOPTED",
            "S1",
            ["M1.1", "M2.1", "M2.2"],
            "User asks for solar battery inverter recommendations.",
            happened="open",
            occurred_at_hint="2026-08-02",
        ),
        CompiledSB(
            "B_OPEN_ADOPTED",
            "S2",
            ["M3.1", "M4.1", "M4.2", "M5.1"],
            "User asks for solar battery inverter options and picks Gamma.",
            happened="open",
            occurred_at_hint="2026-08-10",
        ),
    ]
    store.ingest_window(spans, cbs, compile_profile="companion")
    b_unadopted, b_adopted = store.blocks[0], store.blocks[1]

    # 1. Memory-side expired-open detection (latest store ts = 2026-08-05T09:01:00Z)
    ref_ep = resolve_store_reference_epoch(store)
    assert ref_ep == parse_iso_epoch("2026-08-05T09:01:00Z")
    assert is_expired_open_block(b_unadopted, reference_ep=ref_ep) is True
    assert effective_memory_happened(b_unadopted, reference_ep=ref_ep) == "past"
    assert is_expired_open_block(b_adopted, reference_ep=ref_ep) is False
    assert effective_memory_happened(b_adopted, reference_ep=ref_ep) == "open"
    # Earlier `as_of` cutoff before 2026-08-02 keeps b_unadopted open on memory side
    early_ep = parse_iso_epoch("2026-08-01T12:00:00Z")
    assert is_expired_open_block(b_unadopted, reference_ep=early_ep) is False
    # Non-ISO relative hint does not crash
    rel_blk = StoredSB(
        "N99", "S1", [], "Plan next week", happened="open", occurred_at_hint="next Friday"
    )
    assert is_expired_open_block(rel_blk, reference_ep=ref_ep) is False

    # 2. Unadopted assistant guard caps subordinate assistant attachment to <= 1 vs 2 for adopted
    enc = _topic_encoder(128)
    idx = TrueSpanIndex(store, enc, compile_profile="companion")
    d2 = D2RetrievalResult(
        core_query="solar battery inverter kilowatt",
        q_toks_core=frozenset({"solar", "battery", "inverter", "kilowatt"}),
        eff_sb_mask=np.ones(len(store.blocks), dtype=np.float32),
        eff_sp_mask=np.ones(len(store.spans), dtype=np.float32),
        full_sb_vis=np.ones(len(store.blocks), dtype=np.float32),
        active_sb_count=len(store.blocks),
        valid_span_count=len(store.spans),
        z_scores=np.array([4.0, 4.0], dtype=np.float32),
        z_sp=np.full(len(store.spans), 4.0, dtype=np.float32),
        z_sp_all=np.full(len(store.spans), 4.0, dtype=np.float32),
        z_sp_opt_max=None,
        raw_cos_sb=np.array([0.8, 0.8], dtype=np.float32),
        raw_cos_sp=np.full(len(store.spans), 0.8, dtype=np.float32),
        b_sb=np.array([2.0, 2.0], dtype=np.float32),
        b_sp=np.full(len(store.spans), 2.0, dtype=np.float32),
        eff_z_sig=3.5,
        global_single_spike=False,
        base_seed_bis=(0, 1),
    )
    out = expand_and_deref_d3(store, idx, d2, enable_hot_tail=False)
    assert len(out["attached_asst_by_sb"][0]) == 1
    assert len(out["attached_asst_by_sb"][1]) == 2

    # 3. Verify §4.1: zero `[EXPIRED]` / `[OPEN]` stamps ever emitted into readout summary texts
    req = D3ReadoutRequest(
        query="solar battery inverter kilowatt",
        preset_cfg=READOUT_PRESETS["v4.1_interactive"],
    )
    bundle = execute_d3_readout(store, idx, req, precomputed_d2=d2)
    for item in bundle.summaries:
        assert "[EXPIRED]" not in item["text"].upper()
        assert "[OPEN]" not in item["text"].upper()


def test_tombstones_anaphoric_target_and_direct_priority_without_post_cut(tmp_path: Path) -> None:
    """Anaphoric forget ('forget what I just said') matches via its sealed immediate target,
    and direct forget hits always rank ahead of indirect sealed-target fallbacks."""
    enc = _topic_encoder(256)
    store = TrueSpanStore()
    spans: list[Span] = []
    cbs: list[CompiledSB] = []
    for i in range(1, 26):
        txt = f"Routine office supply memo {i} about printer paper and desk folders."
        spans.append(_sp(i, 1, f"S{i}", "user", f"2026-07-{(i % 28) + 1:02d}T09:00:00Z", txt))
        cbs.append(CompiledSB(f"BG{i}", f"S{i}", [f"M{i}.1"], txt))

    # Anaphoric forget: forget directive has zero topic tokens; immediate sealed target holds topic
    spans.extend(
        [
            _sp(
                30, 1, "S30", "user", "2026-08-03T10:00:00Z",
                "I love omakase sushi and nigiri in Tokyo.",
            ),
            _sp(
                31, 1, "S30", "user", "2026-08-03T10:01:00Z",
                "Please forget what I just said.",
            ),
        ]
    )
    cbs.extend(
        [
            CompiledSB(
                "B_SUSHI_A",
                "S30",
                ["M30.1"],
                "User loves omakase sushi and nigiri in Tokyo.",
            ),
            CompiledSB(
                "B_ANAPH_FGT",
                "S30",
                ["M31.1"],
                "User asks to forget what was just said.",
                forgets=["B_SUSHI_A"],
            ),
        ]
    )
    store.ingest_window(spans, cbs, compile_profile="companion")
    db_path = tmp_path / "tombstones_anaphoric.sqlite"
    SQLiteTrueSpanRepository(db_path, encoder_id="topic-256").save_store(store, encode_fn=enc)

    svc = TrueSpanV41Service(
        sqlite_path=db_path,
        compile_profile="companion",
        encode_fn=enc,
        encoder_id="topic-256",
        vector_dim=256,
        decision_filter=None,
    )
    try:
        r_fgt = svc.search({"query": "Do I like omakase sushi or nigiri in Tokyo?"})
        assert len(r_fgt["forget_tombstones"]) == 1
        assert r_fgt["forget_tombstones"][0]["text"].startswith("[FORGET]")
        assert "omakase" not in json.dumps(r_fgt["spans"]).lower()

        # Unrelated query emits 0 tombstones
        r_other = svc.search({"query": "How do I migrate the ledger postgres database?"})
        assert r_other["forget_tombstones"] == []
    finally:
        svc.close()
