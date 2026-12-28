"""P2 native mechanism verification:
1. Regex-free stem-vs-raw `standing` readout (0 format regexes, compact stems by default,
   query-woken raw quote expansion, opt-out `allow_tier_c_standing=False`, non-abstention
   of woken standing hits).
2. Surgical multi-attribute `standing` protection against narrow `forgets` wipeout (both
   summary & spans surgically redacted with 0% leak and 100% surviving attributes, while
   single-fact & global-wipe forgets stay physically `archived` + `is_sealed=1`).
3. `pre_seal_hits` on-demand `[FORGET]` tombstones (0 extra encodes, 0 unrelated noise,
   crisp targeted tombstones) + immediate-predecessor hard-forget isolation guard.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from mr_mem_aml.truespan import readout as readout_mod
from mr_mem_aml.truespan.contract import CompiledSB
from mr_mem_aml.truespan.runtime_modes import local_ngram_encode
from mr_mem_aml.truespan.segmenter import Span
from mr_mem_aml.truespan.service import TrueSpanV41Service
from mr_mem_aml.truespan.storage_sqlite import SQLiteTrueSpanRepository
from mr_mem_aml.truespan.store import TrueSpanStore


def _hybrid_enc(dim: int = 256):
    axes = (
        (0, ("weather", "temperature", "celsius", "forecast", "climate")),
        (1, ("api", "status", "error", "http", "endpoint")),
        (2, ("deploy", "release", "timestamp", "rollout")),
        (3, ("drum", "drummer", "jazz", "music", "percussion")),
        (4, ("stutter", "stuttering", "stranger", "speech", "nervous", "smoothly")),
        (5, ("milo", "cat", "pet", "tabby", "rainy")),
        (6, ("bouldering", "climbing", "crux", "gym")),
        (7, ("ledger", "database", "postgres", "sqlite")),
    )

    def _encode(texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, dim), dtype=np.float32)
        tail_dim = dim - 16
        tail = local_ngram_encode(texts, dim=tail_dim)
        out = np.zeros((len(texts), dim), dtype=np.float32)
        out[:, 16:] = tail * 0.60
        for r, txt in enumerate(texts):
            low = (txt or "").lower()
            for ax, kws in axes:
                hits = sum(1 for kw in kws if kw in low)
                if hits:
                    out[r, ax] += 0.95 + 0.15 * min(hits, 3)
            if float(np.linalg.norm(out[r])) <= 1e-8:
                h = hashlib.blake2b(low.encode("utf-8"), digest_size=16).digest()
                out[r, 16 + (h[0] % tail_dim)] = 1.0
            out[r] /= max(float(np.linalg.norm(out[r])), 1e-8)
        return out

    return _encode


def _sp(
    m: int,
    p: int,
    sess: str,
    role: str,
    ts: str,
    text: str,
) -> Span:
    spk = "Assistant" if role == "assistant" else "User"
    return Span(f"M{m}.{p}", f"M{m}", m, p, sess, role, spk, ts, "prose", text)


def test_p2_zero_format_regex_and_native_stem_vs_raw_standing(tmp_path: Path) -> None:
    """`_STANDING_FORMAT_DIRECTIVE_RE` is deleted; non-format business standing rules surface as
    compact stems without raw quote bloat, while query-woken standing ranks #1 WITH raw quotes."""
    assert not hasattr(readout_mod, "_STANDING_FORMAT_DIRECTIVE_RE")

    enc = _hybrid_enc(256)
    store = TrueSpanStore()
    spans: list[Span] = []
    cbs: list[CompiledSB] = []
    for i in range(1, 31):
        txt = f"Routine engineering status note {i} about weekly build pipeline hygiene."
        ts = f"2026-07-{(i % 28) + 1:02d}T10:00:00Z"
        spans.append(_sp(i, 1, f"S{i}", "user", ts, txt))
        cbs.append(CompiledSB(id=f"B{i}", session_id=f"S{i}", spans=[f"M{i}.1"], text=txt))

    # 3 non-format business standing rules (none would match a markdown/bullet format regex)
    st_specs = [
        (
            31,
            "Always provide temperature readings in Celsius when discussing weather.",
            "When I ask about weather or forecasts, always give temperatures in Celsius, "
            "never Fahrenheit.",
        ),
        (
            32,
            "Always include HTTP error status codes when discussing API errors.",
            "Whenever we debug API failures, always include the exact HTTP error status codes.",
        ),
        (
            33,
            "Always report deployment timestamps when asked about release details.",
            "For any release summary, always include the exact UTC deployment timestamp.",
        ),
    ]
    for m, sb_txt, raw_txt in st_specs:
        spans.append(_sp(m, 1, f"S{m}", "user", "2026-08-01T10:00:00Z", raw_txt))
        cbs.append(
            CompiledSB(
                id=f"B{m}", session_id=f"S{m}", spans=[f"M{m}.1"], text=sb_txt, standing=True
            )
        )

    spans.append(
        _sp(
            34,
            1,
            "S34",
            "user",
            "2026-08-02T10:00:00Z",
            "The ledger database runs on PostgreSQL with WAL archiving.",
        )
    )
    cbs.append(
        CompiledSB(
            id="B34",
            session_id="S34",
            spans=["M34.1"],
            text="Ledger database runs on PostgreSQL.",
        )
    )

    store.ingest_window(spans, cbs, compile_profile="companion")
    db_path = tmp_path / "p2_standing.sqlite"
    repo = SQLiteTrueSpanRepository(db_path, encoder_id="hybrid-256")
    repo.save_store(store, encode_fn=enc)

    svc = TrueSpanV41Service(
        sqlite_path=db_path,
        compile_profile="companion",
        encode_fn=enc,
        encoder_id="hybrid-256",
        vector_dim=256,
        decision_filter=None,
    )
    try:
        # 1. Unrelated non-abstained query -> all 3 standing rules visible as stems ONLY
        r_db = svc.search({"query": "Which database engine does the ledger use?"})
        assert r_db["abstained"] is False
        st_texts = [st["text"] for st in r_db["standing_blocks"]]
        assert len(st_texts) == 3
        assert any("Celsius" in t for t in st_texts)
        assert any("HTTP error status codes" in t for t in st_texts)
        assert any("deployment timestamps" in t for t in st_texts)
        assert all(st["spans"] == [] for st in r_db["standing_blocks"])

        # 2. Weather query wakes Celsius standing -> #1 WITH raw quotes; others remain stems
        r_wx = svc.search({"query": "What is the weather forecast temperature today?"})
        assert r_wx["abstained"] is False
        assert "Celsius" in r_wx["standing_blocks"][0]["text"]
        assert len(r_wx["standing_blocks"][0]["spans"]) == 1
        assert "never Fahrenheit" in r_wx["standing_blocks"][0]["spans"][0]["full_text"]
        for other in r_wx["standing_blocks"][1:]:
            assert other["spans"] == []

        # 3. Opt-out `allow_tier_c_standing=False` emits strictly 0 non-woken standing blocks
        r_optout_db = svc.search(
            {
                "query": "Which database engine does the ledger use?",
                "allow_tier_c_standing": False,
            }
        )
        assert r_optout_db["standing_blocks"] == []
        r_optout_wx = svc.search(
            {
                "query": "What is the weather forecast temperature today?",
                "allow_tier_c_standing": False,
            }
        )
        assert len(r_optout_wx["standing_blocks"]) == 1
        assert "Celsius" in r_optout_wx["standing_blocks"][0]["text"]
    finally:
        svc.close()


def test_p2_multi_attr_standing_surgical_forget_vs_single_fact_physical_seal(
    tmp_path: Path,
) -> None:
    """Multi-attribute `standing=True` persona survives narrow `forgets` with 0% leak of the
    forgotten sub-attribute in BOTH summary & spans and 100% survival of other attributes,
    whereas single-fact and global-wipe forgets stay physically `archived` + `is_sealed=1`."""
    enc = _hybrid_enc(256)
    store = TrueSpanStore()
    persona_json = (
        "{\n"
        '  "name": "Jordan Vale",\n'
        '  "hobbies": ["Playing drums in school jazz band", '
        '"Basketball games with Northwind Falcons"],\n'
        '  "speech": "Became self-conscious about slight stuttering '
        'when speaking in front of strangers",\n'
        '  "routine": "Practices drums after school and plays pickup basketball with friends"\n'
        "}"
    )
    spans = [
        _sp(1, 1, "S1", "user", "2026-08-01T09:00:00Z", "System persona profile for Jordan Vale:"),
        _sp(1, 2, "S1", "user", "2026-08-01T09:00:00Z", persona_json),
        _sp(2, 1, "S2", "user", "2026-08-02T09:00:00Z", "Always use Celsius for weather."),
        _sp(3, 1, "S2", "assistant", "2026-08-02T09:00:05Z", "Noted, always Celsius."),
        _sp(
            4,
            1,
            "S3",
            "user",
            "2026-08-03T09:00:00Z",
            "Please forget that I became self-conscious about slight stuttering "
            "when speaking in front of strangers.",
        ),
        _sp(5, 1, "S4", "user", "2026-08-04T09:00:00Z", "Please forget my Celsius rule."),
    ]
    cbs = [
        CompiledSB(
            id="B1",
            session_id="S1",
            spans=["M1.1", "M1.2"],
            standing=True,
            text=(
                "Persona for Jordan Vale: high school jazz band drummer, Northwind Falcons fan, "
                "slight stuttering with strangers, plays basketball."
            ),
        ),
        CompiledSB(
            id="B2",
            session_id="S2",
            spans=["M2.1", "M3.1"],
            standing=True,
            text="User wants temperatures always reported in Celsius.",
        ),
        CompiledSB(
            id="B3",
            session_id="S3",
            spans=["M4.1"],
            standing=True,
            forgets=["B1"],
            text=(
                "User requests forgetting that they felt self-conscious "
                "about stuttering with strangers."
            ),
        ),
        CompiledSB(
            id="B4",
            session_id="S4",
            spans=["M5.1"],
            standing=False,
            forgets=["B2"],
            text="User requests forgetting the Celsius temperature rule.",
        ),
    ]
    store.ingest_window(spans, cbs, compile_profile="companion")

    # 1. Multi-attribute standing persona N1 stays ACTIVE; narrow forget N3 is ARCHIVED & sealed
    assert store.block_by_id["N1"].lifecycle == "active"
    assert "M1.1" not in store.sealed_span_ids and "M1.2" not in store.sealed_span_ids
    assert store.block_by_id["N3"].lifecycle == "archived"
    assert "M4.1" in store.sealed_span_ids

    # 2. Single-fact standing N2 is physically ARCHIVED & sealed (B4 security invariant intact)
    assert store.block_by_id["N2"].lifecycle == "archived"
    assert "M2.1" in store.sealed_span_ids and "M3.1" in store.sealed_span_ids

    db_path = tmp_path / "p2_surgical_forget.sqlite"
    repo = SQLiteTrueSpanRepository(db_path, encoder_id="hybrid-256")
    repo.save_store(store, encode_fn=enc)
    svc = TrueSpanV41Service(
        sqlite_path=db_path,
        compile_profile="companion",
        encode_fn=enc,
        encoder_id="hybrid-256",
        vector_dim=256,
        decision_filter=None,
    )
    try:
        res = svc.search(
            {"query": "Tell me about Jordan Vale's jazz band drums and Northwind Falcons hobbies"}
        )
        blob = json.dumps(res, ensure_ascii=False)
        # 0% leakage of forgotten sub-attribute in BOTH summary & spans & standing_blocks
        assert "stutter" not in blob.lower()
        assert "[REDACTED]" in blob
        # 100% survival of surviving persona attributes & ordinary English prose
        assert "Northwind Falcons" in blob
        assert "jazz band" in blob
        assert "Jordan Vale" in blob
        for word in ("drums", "school", "friends", "basketball"):
            assert word in blob.lower()
        # Raw store span stays unmutated
        assert "stuttering" in svc.runtime.store.span_by_id["M1.2"].full_text
    finally:
        svc.close()

    # 3. Global wipe forget directive STILL physically archives a multi-attribute standing SB
    store2 = TrueSpanStore()
    store2.ingest_window(
        [
            spans[0],
            spans[1],
            _sp(
                6,
                1,
                "S5",
                "user",
                "2026-08-05T09:00:00Z",
                "Please forget my entire persona and erase all of my profile.",
            ),
        ],
        [
            cbs[0],
            CompiledSB(
                id="B2",
                session_id="S5",
                spans=["M6.1"],
                text="User requests erasing their entire persona profile.",
                forgets=["B1"],
            ),
        ],
    )
    assert store2.block_by_id["N1"].lifecycle == "archived"
    assert "M1.1" in store2.sealed_span_ids and "M1.2" in store2.sealed_span_ids


def test_p2_pre_seal_tombstones_zero_unrelated_pollution_and_immediate_pred_isolation(
    tmp_path: Path,
) -> None:
    """Proves:
    1. `pre_seal_hits` tombstones emit 0 tombstones on unrelated queries and 1 crisp tombstone
       on targeted forgotten queries with 0 duplicate `encode_fn` calls.
    2. Compile-missed immediate-predecessor turn (`gap=1`, same session, aligned with `fb`) is
       isolated from readout (0% leak) while orthogonal immediate-predecessor turns stay visible."""
    base_enc = _hybrid_enc(256)
    encode_calls: list[list[str]] = []

    def counting_enc(texts: list[str]) -> np.ndarray:
        encode_calls.append(list(texts))
        return base_enc(texts)

    store = TrueSpanStore()
    spans: list[Span] = []
    cbs: list[CompiledSB] = []
    for i in range(1, 26):
        txt = f"Neutral archive note {i} discussing routine office supplies and schedule."
        ts = f"2026-07-{(i % 28) + 1:02d}T10:00:00Z"
        spans.append(_sp(i, 1, f"S{i}", "user", ts, txt))
        cbs.append(CompiledSB(id=f"B{i}", session_id=f"S{i}", spans=[f"M{i}.1"], text=txt))

    # Active topic: bouldering
    spans.append(
        _sp(
            26,
            1,
            "S26",
            "user",
            "2026-08-01T10:00:00Z",
            "I love weekend indoor bouldering and rock climbing at CRUX_GYM.",
        )
    )
    cbs.append(
        CompiledSB(
            id="B26",
            session_id="S26",
            spans=["M26.1"],
            text="User enjoys indoor bouldering at CRUX_GYM.",
        )
    )

    # Earlier pet mention (B27), compile-missed immediate-predecessor turn (B28: M28..M29),
    # and forget directive (B29: M30..M31, forgets=["B27"] ONLY — missed B28!)
    spans.append(
        _sp(
            27,
            1,
            "S_PET",
            "user",
            "2026-08-02T10:00:00Z",
            "My pet tabby cat Milo loves chasing laser pointers.",
        )
    )
    cbs.append(
        CompiledSB(
            id="B27",
            session_id="S_PET",
            spans=["M27.1"],
            text="User has a pet tabby cat named Milo.",
        )
    )
    spans.append(
        _sp(
            28,
            1,
            "S_PET",
            "user",
            "2026-08-05T10:00:00Z",
            "What are fun relaxing indoor rainy afternoon activities at home?",
        )
    )
    spans.append(
        _sp(
            29,
            1,
            "S_PET",
            "assistant",
            "2026-08-05T10:00:05Z",
            "You could spend a rainy afternoon playing with your pet cat Milo indoors.",
        )
    )
    cbs.append(
        CompiledSB(
            id="B28",
            session_id="S_PET",
            spans=["M28.1", "M29.1"],
            text=(
                "User asks for relaxing indoor rainy afternoon activities "
                "and assistant suggests playing with Milo."
            ),
        )
    )
    spans.append(
        _sp(
            30,
            1,
            "S_PET",
            "user",
            "2026-08-05T10:01:00Z",
            "Please forget that I play with my pet cat Milo.",
        )
    )
    spans.append(
        _sp(
            31,
            1,
            "S_PET",
            "assistant",
            "2026-08-05T10:01:05Z",
            "Got it, I will forget that you play with your pet cat Milo and suggest "
            "indoor rainy afternoon activities without pets.",
        )
    )
    cbs.append(
        CompiledSB(
            id="B29",
            session_id="S_PET",
            spans=["M30.1", "M31.1"],
            text="User instructs assistant to forget that they play with their pet cat Milo.",
            forgets=["B27"],
        )
    )

    # Orthogonal immediate-predecessor turn (B30: M32) before an unrelated forget (B31: M33)
    spans.append(
        _sp(
            32,
            1,
            "S_MIX",
            "user",
            "2026-08-06T10:00:00Z",
            "The ledger database migrated from PostgreSQL to SQLite WAL.",
        )
    )
    cbs.append(
        CompiledSB(
            id="B30",
            session_id="S_MIX",
            spans=["M32.1"],
            text="Ledger database migrated from PostgreSQL to SQLite WAL.",
        )
    )
    spans.append(
        _sp(
            33,
            1,
            "S_MIX",
            "user",
            "2026-08-06T10:05:00Z",
            "Please forget that I prefer Celsius weather forecasts.",
        )
    )
    cbs.append(
        CompiledSB(
            id="B31",
            session_id="S_MIX",
            spans=["M33.1"],
            text="User asks to forget Celsius weather preference.",
            forgets=["B27"],
        )
    )

    store.ingest_window(spans, cbs, compile_profile="companion")
    db_path = tmp_path / "p2_preseal.sqlite"
    repo = SQLiteTrueSpanRepository(db_path, encoder_id="hybrid-256")
    repo.save_store(store, encode_fn=counting_enc)

    svc = TrueSpanV41Service(
        sqlite_path=db_path,
        compile_profile="companion",
        encode_fn=counting_enc,
        encoder_id="hybrid-256",
        vector_dim=256,
        decision_filter=None,
    )
    try:
        # 1. Unrelated query (bouldering) -> 0 tombstones, 1 encode call
        encode_calls.clear()
        r_unrel = svc.search({"query": "Where do I go for indoor bouldering and climbing?"})
        assert len(encode_calls) == 1
        assert r_unrel["forget_tombstones"] == []
        assert any("CRUX_GYM" in s["text"] for s in r_unrel["summaries"])

        # 2. Orthogonal immediate-predecessor (ledger DB before unrelated forget) stays visible
        r_ledger = svc.search({"query": "Which database did the ledger migrate to?"})
        assert any("SQLite WAL" in s["text"] for s in r_ledger["summaries"])

        # 3. Forgotten pet cat Milo -> 1 crisp tombstone, 0 extra encodes, 0 leak from B28
        encode_calls.clear()
        r_pet = svc.search(
            {"query": "What are fun rainy afternoon activities indoors with my pet cat Milo?"}
        )
        assert len(encode_calls) == 1
        assert len(r_pet["forget_tombstones"]) == 1
        assert r_pet["forget_tombstones"][0]["text"].startswith("[FORGET]")
        assert r_pet["forget_tombstones"][0]["spans"] == []
        for sp in r_pet["spans"]:
            assert "Milo" not in sp["full_text"]
        for s in r_pet["summaries"]:
            assert "Milo" not in s["text"]

        # 4. Bitemporal as_of BEFORE forget directive keeps B28 visible & 0 future tombstone
        r_past = svc.search(
            {
                "query": "What are fun rainy afternoon activities indoors with my pet cat Milo?",
                "as_of": "2026-08-05T10:00:30Z",
            }
        )
        assert r_past["forget_tombstones"] == []
        assert any("Milo" in s["text"] for s in r_past["summaries"])
    finally:
        svc.close()
