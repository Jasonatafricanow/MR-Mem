"""P0 Unit & Regression Suite: User-Primary Retrieval + Rank-Based Subordinate Assistant Attachment.

Verifies the native P0 mechanism aligned with `LCE_FROZEN §5`, `LCE_DESIGN §5.5`,
and `told_finds=False`:
1. Assistant spans (both bound and unbound) NEVER enter `admitted_span_mask` / `primary_sp_mask`
   and NEVER hijack `z_sb_bound` or pull up an unselected host SB.
2. Bound and unbound turn-local assistant spans under a selected SB are treated uniformly via
   pure store-wide top-30 rank + `max_asst_per_sb = 2` (zero magic Z thresholds, zero regexes,
   zero `kind=='code'` heuristics), and render nested under their host SB in D4 `rendered_context`
   without mutating `store.blocks[bi].spans` or leaking into `[HOT_TAIL]`.
3. Simulated high-binding-rate store (10 bound assistant spans on one SB) attaches at most `2`
   query-relevant assistant spans (zero unconditional dump).
4. Unbound sibling assistant spans (same `(session_id, msg_idx)` as a bound assistant span) and
   unbound immediate reply turns (`msg_idx = m + 1` when not bound to another active SB) are
   recovered on demand when relevant, while turns owned by a different active SB are not stolen.
5. Sealed assistant spans (`is_sealed=1`) are NEVER attached; pure-assistant SBs remain non-empty.
6. Passive SQLite table count remains `11` and total `CREATE TABLE` definitions remain `18`.
"""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path

import numpy as np

from mr_mem_aml.truespan.contract import CompiledSB
from mr_mem_aml.truespan.retrieval import D2ScoringParams, TrueSpanIndex, retrieve_d2_seeds
from mr_mem_aml.truespan.runtime_modes import local_ngram_encode
from mr_mem_aml.truespan.segmenter import Span
from mr_mem_aml.truespan.service import TrueSpanV41Service
from mr_mem_aml.truespan.storage_sqlite import SQLiteTrueSpanRepository
from mr_mem_aml.truespan.store import TrueSpanStore


def _enc(texts: list[str]) -> np.ndarray:
    return local_ngram_encode(texts, dim=256)


def _seed_background(n_blocks: int = 32) -> tuple[list[Span], list[CompiledSB], int]:
    """Create `n_blocks` diverse compiled background turns (`2 * n_blocks` spans)."""
    topics = (
        "weekly sprint backlog grooming and deployment checklist",
        "botanical greenhouse humidity sensor calibration notes",
        "acoustic guitar fretboard maintenance and string tension",
        "ceramic kiln firing temperature ramp schedule",
        "maritime tide chart verification and harbor mooring",
        "espresso grinder burr alignment and extraction ratio",
        "alpine trail topographic contour survey records",
        "archival film darkroom developer bath timing",
    )
    spans: list[Span] = []
    blocks: list[CompiledSB] = []
    m = 1
    for i in range(1, n_blocks + 1):
        topic = topics[i % len(topics)]
        sess = f"S_BG_{(i - 1) // 4 + 1:02d}"
        ts_u = f"2026-05-{(i % 28) + 1:02d}T10:{i % 60:02d}:00Z"
        ts_a = f"2026-05-{(i % 28) + 1:02d}T10:{i % 60:02d}:10Z"
        u_sid, a_sid = f"M{m}.1", f"M{m + 1}.1"
        spans.append(
            Span(
                u_sid, f"M{m}", m, 1, sess, "user", "User", ts_u, "prose",
                f"Background log {i}: reviewing {topic} token BG_TOK_{i:03d}.",
            )
        )
        spans.append(
            Span(
                a_sid, f"M{m + 1}", m + 1, 1, sess, "assistant", "Assistant", ts_a, "prose",
                f"Acknowledged background log {i} covering {topic} BG_TOK_{i:03d}.",
            )
        )
        blocks.append(
            CompiledSB(
                f"B{i}", sess, [u_sid, a_sid],
                f"User reviewed {topic} log entry",
                facets=["background"],
            )
        )
        m += 2
    return spans, blocks, m


def test_assistant_spans_never_enter_primary_mask_or_hijack_sb_selection() -> None:
    """Neither bound nor unbound assistant spans enter `admitted_span_mask`/`primary_sp_mask`
    or pull up an unselected host SB when queried solely by assistant-only tokens."""
    spans, blocks, m = _seed_background(32)
    u_sid = f"M{m}.1"
    a_bound_sid = f"M{m + 1}.1"
    a_unbound_sid = f"M{m + 1}.2"
    spans.extend(
        [
            Span(
                u_sid, f"M{m}", m, 1, "S_ISO", "user", "User", "2026-06-10T09:00:00Z", "prose",
                "Please summarize our weekend hiking gear packing plan.",
            ),
            Span(
                a_bound_sid, f"M{m + 1}", m + 1, 1, "S_ISO", "assistant", "Assistant",
                "2026-06-10T09:00:05Z", "prose",
                "Bound assistant note mentioning ASST_ONLY_BOUND_KEY_4419.",
            ),
            Span(
                a_unbound_sid, f"M{m + 1}", m + 1, 2, "S_ISO", "assistant", "Assistant",
                "2026-06-10T09:00:05Z", "prose",
                "Unbound assistant tangent mentioning UNBOUND_ASST_CHATTER_9912.",
            ),
        ]
    )
    blocks.append(
        CompiledSB(
            "B_ISO", "S_ISO", [u_sid, a_bound_sid],
            "User discussed weekend hiking gear packing plan",
            facets=["outdoors"],
        )
    )
    store = TrueSpanStore()
    store.ingest_window(spans, blocks, compile_profile="companion")
    idx = TrueSpanIndex(store, _enc, compile_profile="companion")

    # Every assistant span (bound or unbound) is strictly 0.0 in admitted_span_mask
    for si, sp in enumerate(store.spans):
        if sp.role == "assistant":
            assert idx.admitted_span_mask[si] == 0.0
        else:
            assert idx.admitted_span_mask[si] == 1.0

    bi_iso = idx.sb_id_to_idx[store.blocks[-1].global_id]
    si_a_bound = idx.span_id_to_idx[a_bound_sid]
    si_a_unbound = idx.span_id_to_idx[a_unbound_sid]
    assert si_a_bound not in idx.bound_user_sidxs_per_sb[bi_iso]
    assert {si_a_bound, si_a_unbound}.issubset(set(idx.subordinate_asst_sidxs_per_sb[bi_iso]))

    # Query targeting ONLY the bound or unbound assistant token must NOT put assistant spans in
    # primary z_sp and must NOT pull up B_ISO as a primary seed.
    for asst_only_q in ("ASST_ONLY_BOUND_KEY_4419", "UNBOUND_ASST_CHATTER_9912"):
        d2 = retrieve_d2_seeds(idx, asst_only_q, params=D2ScoringParams(z_sig=3.80))
        assert d2.z_sp[si_a_bound] <= -900.0
        assert d2.z_sp[si_a_unbound] <= -900.0
        assert bi_iso not in d2.base_seed_bis


def test_uniform_rank_attachment_caps_high_binding_store_and_recovers_unbound_nested(
    tmp_path: Path,
) -> None:
    """High-binding SB (10 bound assistant spans + 1 unbound sibling) attaches at most `2`
    relevant subordinate assistant spans (bound OR unbound uniformly), renders them nested under
    their host SB in `[HISTORY]` (never `[HOT_TAIL]`), without mutating `store.blocks[bi].spans`."""
    spans, blocks, m = _seed_background(32)
    u_sid = f"M{m}.1"
    spans.append(
        Span(
            u_sid, f"M{m}", m, 1, "S_CODE", "user", "User", "2026-06-15T11:00:00Z", "prose",
            "Implement the KRYPTON_RING_HASH deterministic shard router algorithm in Python.",
        )
    )
    bound_asst_sids: list[str] = []
    # 10 bound assistant spans (8 irrelevant filler paragraphs + 2 relevant target spans)
    for part in range(1, 11):
        sid = f"M{m + 1}.{part}"
        bound_asst_sids.append(sid)
        if part == 4:
            body = "Target bound explanation for KRYPTON_RING_HASH virtual node replication=128."
        elif part == 9:
            body = "Secondary bound note for KRYPTON_RING_HASH ring rebalance step."
        else:
            body = f"Generic conversational filler paragraph number {part} with unrelated prose."
        spans.append(
            Span(
                sid, f"M{m + 1}", m + 1, part, "S_CODE", "assistant", "Assistant",
                "2026-06-15T11:00:08Z", "prose", body,
            )
        )
    # 1 unbound sibling assistant span in the SAME (session_id, msg_idx) holding the exact kernel!
    unbound_sib_sid = f"M{m + 1}.11"
    spans.append(
        Span(
            unbound_sib_sid, f"M{m + 1}", m + 1, 11, "S_CODE", "assistant", "Assistant",
            "2026-06-15T11:00:08Z", "code",
            "def krypton_ring_hash_lookup(key):\n    return fnv1a_krypton_ring(key) % 4096\n",
        )
    )
    blocks.append(
        CompiledSB(
            "B_CODE", "S_CODE", [u_sid, *bound_asst_sids],
            "User requested KRYPTON_RING_HASH deterministic shard router design",
            facets=["distributed_systems"],
        )
    )

    store = TrueSpanStore()
    store.ingest_window(spans, blocks, compile_profile="companion")
    host_gid = store.blocks[-1].global_id
    orig_store_spans = list(store.block_by_id[host_gid].spans)

    db_path = tmp_path / "p0_high_binding.sqlite"
    repo = SQLiteTrueSpanRepository(db_path, encoder_id="ngram-256")
    repo.save_store(store, encode_fn=_enc, compile_profile="companion")

    svc = TrueSpanV41Service(
        sqlite_path=db_path,
        compile_profile="companion",
        encode_fn=_enc,
        encoder_id="ngram-256",
        vector_dim=256,
        decision_filter=None,
    )
    try:
        res = svc.search(
            {
                "query": "What is the KRYPTON_RING_HASH fnv1a_krypton_ring lookup and replication?",
                "decision_mode": "off",
            }
        )
        assert res["abstained"] is False
        ret_sids = {sp["span_id"] for sp in res["spans"]}
        role_by_sid = {sp["span_id"]: sp["role"] for sp in res["spans"]}
        host_asst_ret = [
            sp for sp in res["spans"] if sp["role"] == "assistant" and sp["msg_idx"] == m + 1
        ]

        # Bound user span always dereferenced; at most 2 assistant spans attached despite 10 bound!
        assert u_sid in ret_sids
        assert 1 <= len(host_asst_ret) <= 2
        # Every returned SB attaches at most 2 assistant spans!
        for s_item in res["summaries"]:
            sb_asst_cnt = sum(
                1 for sid in s_item["spans"] if role_by_sid.get(sid) == "assistant"
            )
            assert sb_asst_cnt <= 2
        # Unbound sibling code span recovered via uniform store-wide rank & nested under host SB
        assert unbound_sib_sid in ret_sids
        assert res["hot_tail_spans"] == []
        assert "[HOT_TAIL]" not in res["rendered_context"]
        assert f"({host_gid})" in res["rendered_context"]
        assert "fnv1a_krypton_ring" in res["rendered_context"]
        # Store's canonical b.spans was NEVER mutated!
        assert list(svc.runtime.store.block_by_id[host_gid].spans) == orig_store_spans

        # Verify SQLite passive table count == 11 and CREATE TABLE defs across truespan/*.py == 18
        conn = sqlite3.connect(db_path)
        try:
            tables = [
                r[0]
                for r in conn.execute(
                    "SELECT name FROM sqlite_master "
                    "WHERE type='table' AND name NOT LIKE 'sqlite_%';"
                ).fetchall()
            ]
            assert len(tables) == 11, (
                f"Expected 11 passive SQLite tables, got {len(tables)}: {tables}"
            )
        finally:
            conn.close()
        truespan_dir = Path(__file__).resolve().parents[1] / "src" / "mr_mem_aml" / "truespan"
        create_cnt = sum(
            len(re.findall(r"\bCREATE\s+TABLE\b", f.read_text(encoding="utf-8"), re.I))
            for f in truespan_dir.glob("*.py")
        )
        assert create_cnt == 18, f"Expected 18 CREATE TABLE defs, got {create_cnt}"
    finally:
        svc.close()


def test_immediate_reply_recovery_no_cross_sb_steal_sealed_guard_and_pure_asst_sb(
    tmp_path: Path,
) -> None:
    """Verifies:
    1) Rule 3 recovers an unbound immediate reply turn `(sess, m+1)` when not bound to another SB;
    2) Rule 3 does NOT steal `(sess, m+1)` when another active SB owns that reply turn;
    3) Sealed assistant spans (`is_sealed=1`) are NEVER attached even when matching query tokens;
    4) Selected pure-assistant SB attaches up to 2 visible subordinate spans so it isn't empty;
    5) MCQ option probes (`z_sp_opt_max_all`) rank subordinate assistant spans cleanly."""
    spans, blocks, m = _seed_background(32)

    # Case A: User-only SB whose immediate assistant reply (m+1) is completely unbound
    u_a, a_a = f"M{m}.1", f"M{m + 1}.1"
    spans.extend(
        [
            Span(
                u_a, f"M{m}", m, 1, "S_R3", "user", "User", "2026-06-20T10:00:00Z", "prose",
                "Give me the exact AURORA_QUORUM_PORT configuration setting.",
            ),
            Span(
                a_a, f"M{m + 1}", m + 1, 1, "S_R3", "assistant", "Assistant",
                "2026-06-20T10:00:04Z", "prose",
                "Use AURORA_QUORUM_PORT=7443 with TLS mutual verification.",
            ),
        ]
    )
    blocks.append(
        CompiledSB("B_R3", "S_R3", [u_a], "User asked for AURORA_QUORUM_PORT configuration")
    )
    m += 2

    # Case B: Reply turn (m+1) owned by a DIFFERENT active SB -> must NOT be stolen by B_OWNER_U
    u_b, a_b = f"M{m}.1", f"M{m + 1}.1"
    spans.extend(
        [
            Span(
                u_b, f"M{m}", m, 1, "S_OWN", "user", "User", "2026-06-21T10:00:00Z", "prose",
                "Discuss NEBULA_CACHE_TIER eviction schedule.",
            ),
            Span(
                a_b, f"M{m + 1}", m + 1, 1, "S_OWN", "assistant", "Assistant",
                "2026-06-21T10:00:05Z", "prose",
                "Separate active block topic DELTA_OTHER_OWNER_778.",
            ),
        ]
    )
    blocks.append(
        CompiledSB("B_OWN_U", "S_OWN", [u_b], "User discussed NEBULA_CACHE_TIER eviction")
    )
    blocks.append(
        CompiledSB("B_OWN_A", "S_OWN", [a_b], "Assistant described DELTA_OTHER_OWNER_778 topic")
    )
    m += 2

    # Case C: Sealed assistant span on a forgotten block + pure-assistant active SB
    u_f, a_f = f"M{m}.1", f"M{m + 1}.1"
    u_fcmd = f"M{m + 2}.1"
    a_pure1, a_pure2, a_pure3 = f"M{m + 3}.1", f"M{m + 3}.2", f"M{m + 3}.3"
    spans.extend(
        [
            Span(
                u_f, f"M{m}", m, 1, "S_FGT", "user", "User", "2026-06-22T10:00:00Z", "prose",
                "Remember temporary passcode SEALED_ASST_SECRET_881.",
            ),
            Span(
                a_f, f"M{m + 1}", m + 1, 1, "S_FGT", "assistant", "Assistant",
                "2026-06-22T10:00:03Z", "prose",
                "Saved temporary passcode SEALED_ASST_SECRET_881.",
            ),
            Span(
                u_fcmd, f"M{m + 2}", m + 2, 1, "S_FGT", "user", "User", "2026-06-22T10:05:00Z",
                "prose", "Forget temporary passcode SEALED_ASST_SECRET_881 permanently.",
            ),
            Span(
                a_pure1, f"M{m + 3}", m + 3, 1, "S_PURE", "assistant", "Assistant",
                "2026-06-23T10:00:00Z", "prose",
                "SOLARIS_BEACON_SPEC first telemetry field is pulse_ms.",
            ),
            Span(
                a_pure2, f"M{m + 3}", m + 3, 2, "S_PURE", "assistant", "Assistant",
                "2026-06-23T10:00:00Z", "prose",
                "SOLARIS_BEACON_SPEC second telemetry field is drift_ppm.",
            ),
            Span(
                a_pure3, f"M{m + 3}", m + 3, 3, "S_PURE", "assistant", "Assistant",
                "2026-06-23T10:00:00Z", "prose",
                "SOLARIS_BEACON_SPEC third telemetry field is crc_hex.",
            ),
        ]
    )
    blocks.extend(
        [
            CompiledSB("B_FGT", "S_FGT", [u_f, a_f], "User shared temporary passcode"),
            CompiledSB(
                "B_FCMD", "S_FGT", [u_fcmd], "User asked to forget temporary passcode",
                forgets=["B_FGT"],
            ),
            CompiledSB(
                "B_PURE", "S_PURE", [a_pure1, a_pure2, a_pure3],
                "Assistant summarized SOLARIS_BEACON_SPEC telemetry fields",
            ),
        ]
    )

    store = TrueSpanStore()
    store.ingest_window(spans, blocks, compile_profile="companion")
    db_path = tmp_path / "p0_rules.sqlite"
    repo = SQLiteTrueSpanRepository(db_path, encoder_id="ngram-256")
    repo.save_store(store, encode_fn=_enc, compile_profile="companion")

    svc = TrueSpanV41Service(
        sqlite_path=db_path,
        compile_profile="companion",
        encode_fn=_enc,
        encoder_id="ngram-256",
        vector_dim=256,
        decision_filter=None,
    )
    try:
        idx = svc.runtime.readout()
        # Rule 3 ownership check: B_OWN_U must NOT steal a_b owned by active B_OWN_A
        bi_own_u = next(i for i, b in enumerate(store.blocks) if u_b in b.spans)
        assert idx.span_id_to_idx[a_b] not in idx.subordinate_asst_sidxs_per_sb[bi_own_u]
        # Sealed assistant span a_f is strictly absent from every subordinate list
        si_af = idx.span_id_to_idx[a_f]
        assert a_f in store.sealed_span_ids
        assert all(si_af not in sub for sub in idx.subordinate_asst_sidxs_per_sb)

        # Case A + MCQ option probe: recovers unbound immediate reply a_a (`7443`)
        r_r3 = svc.search(
            {
                "query": "What port was set for AURORA_QUORUM_PORT?",
                "options": ["AURORA_QUORUM_PORT=7443", "AURORA_QUORUM_PORT=9000"],
                "decision_mode": "off",
            }
        )
        assert a_a in {sp["span_id"] for sp in r_r3["spans"]}
        assert "7443" in r_r3["rendered_context"]

        # Sealed assistant span NEVER leaks
        r_fgt = svc.search({"query": "SEALED_ASST_SECRET_881", "decision_mode": "off"})
        assert "SEALED_ASST_SECRET_881" not in str(r_fgt["spans"])
        assert a_f not in {sp["span_id"] for sp in r_fgt["spans"]}

        # Pure-assistant SB selected via SB direct score attaches 1..2 subordinate spans (not empty)
        r_pure = svc.search(
            {"query": "SOLARIS_BEACON_SPEC telemetry fields", "decision_mode": "off"}
        )
        pure_attached = [
            sp["span_id"]
            for sp in r_pure["spans"]
            if sp["span_id"] in {a_pure1, a_pure2, a_pure3}
        ]
        assert 1 <= len(pure_attached) <= 2
    finally:
        svc.close()
