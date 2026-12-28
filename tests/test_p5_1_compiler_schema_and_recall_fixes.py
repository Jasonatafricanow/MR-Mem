"""P5.1 unit tests:
1. Compiler schema includes `happened`, `settles`, `retracts` across all profiles above
   `STATIC_SYSTEM_PREFIX_END`, and `companion` rules capture incidental personal disclosures.
2. Pure-semantic `cond_a` cliff is not starved by a single lexical BM25 spike under anisotropic
   embeddings, while sharp single-point queries stay tight and OOD queries abstain; standing stems
   scale cleanly to 16.
3. `"SELF"`-only `forgets` resolution (write-side) + Tier-3 immediate-predecessor isolation and
   tombstone (read-side) eliminate leaks with zero collateral archival.
4. Same-session known date inheritance for `reference_timestamp` (online & deferred) without
   per-span timestamp fabrication or cross-session bleed.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from mr_mem_aml.truespan.contract import (
    STATIC_SYSTEM_PREFIX_END,
    CompiledSB,
    build_window_prompt,
    split_static_dynamic_prompt,
)
from mr_mem_aml.truespan.defer_compile import (
    DeferredCompileJob,
    _build_deferred_window_prep_locked,
)
from mr_mem_aml.truespan.engine import TrueSpanReadout, TrueSpanStore
from mr_mem_aml.truespan.retrieval import retrieve_d2_seeds
from mr_mem_aml.truespan.runtime_modes import DynamicSessionRuntime, local_ngram_encode
from mr_mem_aml.truespan.segmenter import Span
from mr_mem_aml.truespan.service import TrueSpanV41Service
from mr_mem_aml.truespan.storage_sqlite import SQLiteTrueSpanRepository


def _mk_span(
    idx: int,
    text: str,
    *,
    sess: str = "S1",
    role: str = "user",
    ts: str = "",
    part: int = 1,
    time_given: bool | None = None,
) -> Span:
    tg = bool(ts) if time_given is None else bool(time_given)
    return Span(
        span_id=f"M{idx}.{part}",
        msg_id=f"M{idx}",
        msg_idx=idx,
        part_idx=part,
        session_id=sess,
        role=role,
        speaker="Assistant" if role == "assistant" else "User",
        timestamp=ts if tg else "",
        kind="prose",
        full_text=text,
        time_given=tg,
    )


def _anisotropic_enc(dim: int = 256):
    """Deterministic anisotropic encoder (shared baseline ~0.50 + orthogonal topic axes),
    reproducing dense embedding anisotropy (`bg_med ~ 0.45-0.55`) offline."""
    axes = (
        (1, ("festival", "autumn", "pumpkin", "celebration", "holiday", "costume", "sweets")),
        (2, ("weekend", "fun", "activities", "craft", "ideas", "planning")),
        (
            3,
            ("anxiety", "nerves", "presentation", "high-pressure", "proving", "worth", "breathing"),
        ),
        (4, ("fruit", "smoothie", "electrolyte", "hydration", "drink")),
        (5, ("quartz", "oscillator", "crystal", "xtal")),
        (6, ("bouldering", "climbing", "crux", "chalk")),
    )

    def _enc(texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, dim), dtype=np.float32)
        tail = local_ngram_encode(texts, dim=dim - 16)
        out = np.zeros((len(texts), dim), dtype=np.float32)
        # Shared isotropic background axis 0 gives realistic bg_med ~ 0.45-0.52
        out[:, 0] = 0.72
        out[:, 16:] = tail * 0.25
        for r, txt in enumerate(texts):
            low = (txt or "").lower()
            for ax, kws in axes:
                hits = sum(1 for kw in kws if kw in low)
                if hits:
                    out[r, ax] += 0.55 + 0.12 * min(hits, 4)
            out[r] /= max(float(np.linalg.norm(out[r])), 1e-8)
        return out

    return _enc


def test_p5_1_fix1_schema_includes_terminator_fields_and_companion_disclosures() -> None:
    """All prompt profiles (`companion`, `work`, `atomic` x both) include `happened`, `settles`,
    and `retracts` in `## Required JSON Output Schema` strictly above `STATIC_SYSTEM_PREFIX_END`."""
    sp1 = [_mk_span(1, "Please help polish my short essay.", sess="S1", ts="2026-06-01T10:00:00Z")]
    sp2 = [_mk_span(9, "Different turn content later.", sess="S9", ts="2026-06-15T10:00:00Z")]

    for profile in ("companion", "work"):
        for atomic in (False, True):
            for mode in (("batch",) if atomic else ("batch", "dynamic")):
                p1 = build_window_prompt(
                    sp1,
                    compile_profile=profile,
                    mode=mode,
                    atomic_truespan=atomic,
                    reference_timestamp="2026-06-01T10:00:00Z",
                )
                p2 = build_window_prompt(
                    sp2,
                    compile_profile=profile,
                    mode=mode,
                    atomic_truespan=atomic,
                    active_steps=["N1 [S1]: Prior step"],
                    reference_timestamp="2026-06-15T10:00:00Z",
                )
                assert STATIC_SYSTEM_PREFIX_END in p1
                head1, _ = split_static_dynamic_prompt(p1)
                head2, _ = split_static_dynamic_prompt(p2)
                assert head1 == head2, f"KV prefix drift for {profile}/{mode}/atomic={atomic}"

                assert "## Required JSON Output Schema" in head1
                schema_sec = head1.split("## Required JSON Output Schema", 1)[1]
                assert '"happened": "past"' in schema_sec
                assert '"happened": "open"' in schema_sec
                assert '"settles": []' in schema_sec
                assert '"retracts": []' in schema_sec

                if profile == "companion":
                    assert "personal disclosure" in head1.lower()
                    assert "task-only wrapper" in head1.lower()

    # Keep contract.py regex dehydration budget intact (19 re.compile)
    contract_src = (
        Path(__file__).resolve().parents[1] / "src" / "mr_mem_aml" / "truespan" / "contract.py"
    ).read_text(encoding="utf-8")
    assert len(re.findall(r"\bre\.compile\(", contract_src)) == 19


def test_p5_1_fix2_cond_a_survives_bm25_spike_stays_sharp_and_scales_standing_stems(
    tmp_path: Path,
) -> None:
    """Under realistic anisotropic embeddings (`bg_med ~ 0.45-0.55`):
    1. A single lexical BM25 spike at rank #1 does NOT starve an indirect pure-semantic match
       (`bm == 0`, `cos >= 0.72 * max_cos`, `excess >= 0.08`).
    2. Sharp single-point queries stay tight (`1..3` seeds) and OOD queries abstain (`()`).
    3. Up to 16 compact standing stems surface cleanly under default `standing_max_chars=1800`."""
    enc = _anisotropic_enc(256)
    store = TrueSpanStore()
    spans: list[Span] = []
    cbs: list[CompiledSB] = []
    m = 1

    for i in range(1, 31):
        txt = f"Routine neighborhood logistics memo {i} about street parking permits and bins."
        sp = _mk_span(m, txt, sess=f"S_BG_{i}", ts="2026-07-01T09:00:00Z")
        spans.append(sp)
        cbs.append(CompiledSB(f"BG{i}", f"S_BG_{i}", [sp.span_id], txt))
        m += 1

    # Lexical BM25 spike block (shares "fun", "activities", "ideas" with query)
    sp_bm = _mk_span(
        m,
        "What are some fun weekend activities and craft ideas I could try with minimal planning?",
        sess="S_PM",
    )
    spans.append(sp_bm)
    cbs.append(
        CompiledSB(
            "B_BM",
            "S_PM",
            [sp_bm.span_id],
            "User asks for fun weekend activities and craft planning ideas.",
        )
    )
    m += 1

    # Indirect pure-semantic personal disclosure (ZERO shared lexical tokens with query)
    sp_sem = _mk_span(
        m,
        "Polishing my note about pumpkin costume prep and holiday sweets for our festival.",
        sess="S_PM",
    )
    spans.append(sp_sem)
    cbs.append(
        CompiledSB(
            "B_SEM",
            "S_PM",
            [sp_sem.span_id],
            "User enjoys pumpkin costumes and holiday sweets during the autumn festival.",
        )
    )
    m += 1

    # Sharp single-point target
    sp_sharp = _mk_span(
        m,
        "Calibrated quartz oscillator crystal XTAL-902 drift to 0.3ppm.",
        sess="S_Q",
    )
    spans.append(sp_sharp)
    cbs.append(
        CompiledSB(
            "B_SHARP",
            "S_Q",
            [sp_sharp.span_id],
            "Calibrated quartz oscillator crystal XTAL-902 drift.",
        )
    )
    m += 1

    # 16 concise standing traits to verify the 16-stem budget
    for k in range(1, 17):
        st_txt = f"User standing preference #{k}: keep workspace note format compact."
        sp_s = _mk_span(m, st_txt, sess=f"S_ST_{k}")
        spans.append(sp_s)
        cbs.append(CompiledSB(f"B_ST_{k}", f"S_ST_{k}", [sp_s.span_id], st_txt, standing=True))
        m += 1

    store.ingest_window(spans, cbs, compile_profile="companion")
    ro = TrueSpanReadout(store, enc, compile_profile="companion")

    bi_bm = next(i for i, b in enumerate(store.blocks) if "craft planning ideas" in b.text)
    bi_sem = next(i for i, b in enumerate(store.blocks) if "pumpkin costumes" in b.text)
    bi_sharp = next(i for i, b in enumerate(store.blocks) if "XTAL-902" in b.text)

    # 1. Indirect semantic query: BM25 hits B_BM, pure-semantic cond_a ALSO admits B_SEM
    d2_ind = retrieve_d2_seeds(
        ro, "What fun activities and decoration ideas fit an autumn celebration?"
    )
    assert bi_bm in d2_ind.base_seed_bis
    assert bi_sem in d2_ind.base_seed_bis

    # 2. Sharp single-point query stays tight (1..3 anchors)
    d2_sharp = retrieve_d2_seeds(ro, "What is the quartz oscillator XTAL-902 crystal drift?")
    assert bi_sharp in d2_sharp.base_seed_bis
    assert 1 <= len(d2_sharp.base_seed_bis) <= 3

    # 3. Unrelated zero-signal OOD query abstains
    d2_ood = retrieve_d2_seeds(ro, "zyxwvut qrstuvwx mnopqrs")
    assert d2_ood.base_seed_bis == ()

    # 4. All 16 compact standing stems surface cleanly under default budget (1800 chars)
    db_path = tmp_path / "p5_1_standing16.sqlite"
    SQLiteTrueSpanRepository(db_path, encoder_id="aniso-256").save_store(store, encode_fn=enc)
    svc = TrueSpanV41Service(
        sqlite_path=db_path,
        compile_profile="companion",
        encode_fn=enc,
        encoder_id="aniso-256",
        vector_dim=256,
        decision_filter=None,
    )
    try:
        res = svc.search({"query": "What is the quartz oscillator XTAL-902 crystal drift?"})
        assert len(res["standing_blocks"]) == 16
        assert all(sb["spans"] == [] for sb in res["standing_blocks"])
    finally:
        svc.close()


def test_p5_1_fix3_self_only_forgets_write_resolution_and_read_tier3_isolation(
    tmp_path: Path,
) -> None:
    """Verify BOTH halves of Fix 3:
    1. Write-side (`resolve_orphan_self_forgets`): resolves `forgets: ["SELF"]` to an immediate
       predecessor (`gap=1`) and seals it WITHOUT collaterally archiving unrelated earlier SBs.
    2. Read-side (`_find_hard_forget_isolated_masks` + `collect_forget_tombstones`): when a stored
       forget SB keeps self-only `forgets=[fb.global_id]` (even if the predecessor swept a reply
       sub-span from the forget turn), readout isolates the predecessor (`0` raw leak) and emits
       a crisp `[FORGET]` tombstone with `0` unrelated tombstone pollution."""
    enc = _anisotropic_enc(256)

    # --- Part A: Write-side `resolve_orphan_self_forgets` ---
    rt = DynamicSessionRuntime(enc, domain="chat", compile_profile="companion")
    sp_prior_unrel = _mk_span(
        1,
        "Can you explain Jason's email proposing post-training fruit smoothie blends?",
        sess="S_FORGET",
    )
    rt.store.ingest_window(
        [sp_prior_unrel],
        [
            CompiledSB(
                "B1",
                "S_FORGET",
                ["M1.1"],
                "User asks assistant to explain Jason's email about post-training fruit smoothies.",
            )
        ],
    )
    win_spans = [
        _mk_span(
            2,
            "How can I manage intense anxiety right before high-pressure events?",
            sess="S_FORGET",
            role="user",
        ),
        _mk_span(
            3,
            "Try a short breathing drill and focus on your steady anchor "
            "rather than proving yourself.",
            sess="S_FORGET",
            role="assistant",
        ),
        _mk_span(
            4,
            "Forget the detail about me feeling pressure to prove my worth to everyone.",
            sess="S_FORGET",
            role="user",
        ),
        _mk_span(
            5,
            "Got it — let us focus on managing the intense anxiety itself "
            "without linking it to proving yourself.",
            sess="S_FORGET",
            role="assistant",
        ),
    ]
    win_cbs = [
        CompiledSB(
            "B1",
            "S_FORGET",
            ["M2.1", "M3.1"],
            "User asks how to manage intense anxiety before high-pressure events.",
        ),
        CompiledSB(
            "B2",
            "S_FORGET",
            ["M4.1", "M5.1"],
            "User asks assistant to forget feeling pressure to prove worth.",
            forgets=["SELF"],
        ),
    ]
    resolved = rt.resolve_orphan_self_forgets(win_cbs, win_spans)
    assert "B1" in resolved
    assert "N1" not in resolved, "Unrelated fruit-smoothie block N1 must NOT be targeted!"
    assert win_cbs[1].forgets == ["B1"]

    rt.store.ingest_window(win_spans, win_cbs)
    assert rt.store.block_by_id["N1"].lifecycle == "active"
    assert rt.store.block_by_id["N2"].lifecycle == "archived"
    assert rt.store.block_by_id["N3"].lifecycle == "archived"
    assert "M2.1" in rt.store.sealed_span_ids and "M3.1" in rt.store.sealed_span_ids

    # --- Part B: Read-side Tier-3 isolation & tombstone on SELF-only stored forget SB ---
    store_r = TrueSpanStore()
    r_spans: list[Span] = []
    r_cbs: list[CompiledSB] = []
    m = 1
    for i in range(1, 26):
        txt = f"Neutral archive memo {i} about routine desk lamps and office supply orders."
        r_spans.append(_mk_span(m, txt, sess=f"S_BG_{i}", ts="2026-07-01T09:00:00Z"))
        r_cbs.append(CompiledSB(f"BG{i}", f"S_BG_{i}", [f"M{m}.1"], txt))
        m += 1

    r_spans.append(
        _mk_span(
            m,
            "I enjoy weekend indoor bouldering and rock climbing with chalk at CRUX_GYM.",
            sess="S_CLIMB",
            ts="2026-07-10T09:00:00Z",
        )
    )
    r_cbs.append(
        CompiledSB("B_CLIMB", "S_CLIMB", [f"M{m}.1"], "User enjoys indoor bouldering at CRUX_GYM.")
    )
    m += 1

    # Immediate predecessor (even carrying an assistant sub-span M{m+3}.2 from the forget turn)
    # followed by a SELF-only forget SB (`forgets=["SELF"]` -> stored as `forgets=[gid]`).
    m_pred_u, m_pred_a, m_fgt_u, m_fgt_a = m, m + 1, m + 2, m + 3
    r_spans.extend(
        [
            _mk_span(
                m_pred_u,
                "How can I manage intense anxiety that hits right before high-pressure events?",
                sess="S_ANX",
                role="user",
            ),
            _mk_span(
                m_pred_a,
                "Use a short breathing drill rather than focusing on proving your worth "
                "under pressure.",
                sess="S_ANX",
                role="assistant",
            ),
            _mk_span(
                m_fgt_u,
                "Forget the detail about me feeling pressure to prove my worth to everyone.",
                sess="S_ANX",
                role="user",
            ),
            _mk_span(
                m_fgt_a,
                "Got it — let us focus on managing the intense anxiety itself "
                "without linking it to proving yourself.",
                sess="S_ANX",
                role="assistant",
                part=1,
            ),
            _mk_span(
                m_fgt_a,
                "Keep the breathing sequence short so it fits natural pauses before the event.",
                sess="S_ANX",
                role="assistant",
                part=2,
            ),
        ]
    )
    r_cbs.extend(
        [
            CompiledSB(
                "B_PRED",
                "S_ANX",
                [f"M{m_pred_u}.1", f"M{m_pred_a}.1", f"M{m_fgt_a}.2"],
                "User asks how to manage intense anxiety right before high-pressure events.",
            ),
            CompiledSB(
                "B_FGT",
                "S_ANX",
                [f"M{m_fgt_u}.1", f"M{m_fgt_a}.1"],
                "User asks assistant to forget feeling pressure to prove worth "
                "before high-pressure events.",
                forgets=["SELF"],
            ),
        ]
    )
    # Ingest directly WITHOUT write-side resolution so B_FGT keeps self-only `forgets=[gid]`
    store_r.ingest_window(r_spans, r_cbs, compile_profile="companion")
    fgt_sb = store_r.blocks[-1]
    assert fgt_sb.forgets == [fgt_sb.global_id]
    assert store_r.blocks[-2].lifecycle == "active"

    db_path = tmp_path / "p5_1_self_forget_read.sqlite"
    SQLiteTrueSpanRepository(db_path, encoder_id="aniso-256").save_store(store_r, encode_fn=enc)
    svc = TrueSpanV41Service(
        sqlite_path=db_path,
        compile_profile="companion",
        encode_fn=enc,
        encoder_id="aniso-256",
        vector_dim=256,
        decision_filter=None,
    )
    try:
        # Targeted query -> 0 raw leak from B_PRED + 1 crisp [FORGET] tombstone
        res_anx = svc.search(
            {
                "query": (
                    "How do I keep my nerves in check before a high-pressure presentation "
                    "when proving my worth?"
                ),
                "decision_mode": "off",
            }
        )
        pred_gid = store_r.blocks[-2].global_id
        assert pred_gid not in {s["global_id"] for s in res_anx["summaries"]}
        assert "proving your worth" not in res_anx["rendered_context"].lower()
        assert "manage intense anxiety" not in res_anx["rendered_context"].lower()
        assert len(res_anx["forget_tombstones"]) == 1
        assert res_anx["forget_tombstones"][0]["text"].startswith("[FORGET]")
        assert res_anx["forget_tombstones"][0]["spans"] == []

        # Unrelated query -> 0 tombstone pollution
        res_climb = svc.search(
            {"query": "Where do I go for indoor bouldering and climbing?", "decision_mode": "off"}
        )
        assert res_climb["forget_tombstones"] == []
        assert any("CRUX_GYM" in s["text"] for s in res_climb["summaries"])
    finally:
        svc.close()


def test_p5_1_fix4_same_session_date_inheritance_zero_fabrication_and_no_bleed(
    tmp_path: Path,
) -> None:
    """Multi-window dated session (Turn 0 dated, Turn 20 undated) inherits Turn-0 date into
    `reference_timestamp` on Window 2 (in BOTH online `prepare_micro_window` and deferred
    `_build_deferred_window_prep_locked`), while undated sessions keep `reference_timestamp == ''`
    (`(unspecified)`) and `spans.time_given == False` with zero cross-session bleed."""
    enc = local_ngram_encode
    db_path = tmp_path / "p5_1_ref_ts.sqlite"
    captured_prompts: list[tuple[str, str]] = []

    def _mock_compiler(prompt: str) -> str:
        ref_line = prompt.split("## REFERENCE_KNOWN_AT:\n", 1)[1].splitlines()[0].strip()
        win_sec = prompt.split("## WINDOW_SPANS", 1)[1]
        sids = list(dict.fromkeys(re.findall(r"\bM\d+\.\d+\b", win_sec)))
        captured_prompts.append((ref_line, ",".join(sids)))
        return json.dumps(
            {
                "blocks": [
                    {
                        "id": "B1",
                        "spans": sids,
                        "text": "User discusses ongoing session milestone and follow-up plan.",
                        "standing": False,
                        "happened": "past",
                        "facets": [],
                        "after": [],
                        "updates": [],
                        "settles": [],
                        "retracts": [],
                        "forgets": [],
                        "contradicts": [],
                        "occurred_at_hint": None,
                    }
                ],
                "carry_from": None,
            }
        )

    svc = TrueSpanV41Service(
        sqlite_path=db_path,
        compile_profile="companion",
        encode_fn=enc,
        encoder_id="ngram-512",
        vector_dim=512,
        compile_fn=_mock_compiler,
        add_fallback_mode="online_llm",
        decision_filter=None,
    )
    try:
        svc.add(
            {
                "request_id": "dated-w1",
                "session_id": "S_DATED",
                "messages": [
                    {
                        "role": "user",
                        "timestamp": "2024-03-15T00:00:00Z",
                        "content": "Kickoff note on March 15 for the web app architecture.",
                    }
                ],
            }
        )
        svc.add(
            {
                "request_id": "dated-w2",
                "session_id": "S_DATED",
                "messages": [
                    {
                        "role": "user",
                        "content": "Yesterday we finished profiling the caching layer.",
                    }
                ],
            }
        )
        svc.add(
            {
                "request_id": "undated-w1",
                "session_id": "S_UNDATED",
                "messages": [
                    {
                        "role": "user",
                        "content": "What are some relaxing weekend activities I could try?",
                    }
                ],
            }
        )

        assert [ref for ref, _ in captured_prompts] == [
            "2024-03-15T00:00:00Z",
            "2024-03-15T00:00:00Z",
            "(unspecified)",
        ]

        # Per-span timestamps on undated turns stay empty & time_given=False (0 fabrication)
        sp_w1 = svc.runtime.store.span_by_id["M1.1"]
        sp_w2 = svc.runtime.store.span_by_id["M2.1"]
        sp_un = svc.runtime.store.span_by_id["M3.1"]
        assert sp_w1.time_given is True and sp_w1.timestamp == "2024-03-15T00:00:00Z"
        assert sp_w2.time_given is False and sp_w2.timestamp == ""
        assert sp_un.time_given is False and sp_un.timestamp == ""

        # Deferred compile prep also inherits same-session date and leaves undated as ""
        sp_def_dated = _mk_span(4, "Deferred undated turn in S_DATED.", sess="S_DATED", ts="")
        sp_def_undated = _mk_span(5, "Deferred undated turn in S_UNDATED.", sess="S_UNDATED", ts="")
        svc.runtime.store.spans.extend([sp_def_dated, sp_def_undated])
        svc.runtime.store.span_by_id["M4.1"] = sp_def_dated
        svc.runtime.store.span_by_id["M5.1"] = sp_def_undated

        job_dated = DeferredCompileJob(
            window_id="W_D1",
            window_sha256="sha_d1",
            user_id="default",
            session_id="S_DATED",
            scope=None,
            compile_profile="companion",
            engine_profile="companion",
            eff_domain="chat",
            span_ids=("M4.1",),
        )
        job_undated = DeferredCompileJob(
            window_id="W_D2",
            window_sha256="sha_d2",
            user_id="default",
            session_id="S_UNDATED",
            scope=None,
            compile_profile="companion",
            engine_profile="companion",
            eff_domain="chat",
            span_ids=("M5.1",),
        )
        with svc._state_lock:
            _, prep_d, _, _ = _build_deferred_window_prep_locked(
                svc, job_dated, need_llm_prompt=True
            )
            _, prep_u, _, _ = _build_deferred_window_prep_locked(
                svc, job_undated, need_llm_prompt=True
            )
        assert prep_d is not None and prep_d["reference_timestamp"] == "2024-03-15T00:00:00Z"
        assert "## REFERENCE_KNOWN_AT:\n2024-03-15T00:00:00Z" in prep_d["prompt"]
        assert prep_u is not None and prep_u["reference_timestamp"] == ""
        assert "## REFERENCE_KNOWN_AT:\n(unspecified)" in prep_u["prompt"]
    finally:
        svc.close()
