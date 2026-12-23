"""Fault-matrix & end-to-end tests for Compiled Cognition, Worktree Drafts & Universal Rejection."""

from __future__ import annotations

import hashlib
import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mr_mem_aml.server import make_handler
from mr_mem_aml.truespan.cognition_compiler import (
    CognitionCompileCandidate,
    ParsedCognitionProposal,
    build_cognition_compile_prompt,
    compute_qualifying_support_identity,
    count_independent_support_units,
    evaluate_and_commit_proposal,
    parse_cognition_compile_response,
)
from mr_mem_aml.truespan.cognition_store import (
    SQLiteCognitionStore,
    validate_model_trace,
)
from mr_mem_aml.truespan.engine import StoredSB, TrueSpanStore
from mr_mem_aml.truespan.security import AuditLedger, PrincipalAuthPolicy
from mr_mem_aml.truespan.service import TrueSpanV41Service
from mr_mem_aml.truespan.stretch import SQLiteStretchStore, Stretch, StretchLink
from mr_mem_aml.truespan.tenant_pool import TenantTrueSpanPool
from mr_mem_aml.truespan.tree_store import ModuleSOP


def _det_encode(texts: list[str], *, dim: int = 64) -> np.ndarray:
    """Deterministic bag-of-tokens + character-bigram hash encoder (0 network, 0 heavy models)."""
    out = np.zeros((len(texts), dim), dtype=np.float32)
    for row_i, txt in enumerate(texts):
        low = str(txt or "").lower()
        grams: list[str] = [tok for tok in low.split() if len(tok) >= 2]
        cjk = [ch for ch in low if "\u4e00" <= ch <= "\u9fff"]
        grams.extend(cjk[i] + cjk[i + 1] for i in range(max(0, len(cjk) - 1)))
        if not grams:
            grams = [low or "empty"]
        for g in grams:
            h = hashlib.sha256(g.encode("utf-8")).digest()
            idx = int.from_bytes(h[:2], "little") % dim
            sign = 1.0 if (h[2] & 1) == 0 else -1.0
            out[row_i, idx] += sign
        norm = float(np.linalg.norm(out[row_i]))
        if norm > 1e-8:
            out[row_i] /= norm
    return out


def _make_service(tmp_path: Path, **kwargs: Any) -> TrueSpanV41Service:
    return TrueSpanV41Service(
        sqlite_path=tmp_path / "truespan_v41.sqlite",
        encode_fn=_det_encode,
        vector_dim=64,
        add_fallback_mode="deterministic",
        decision_filter=None,
        **kwargs,
    )


def _add_msg(
    svc: TrueSpanV41Service,
    *,
    session_id: str,
    text: str,
    timestamp: str,
    user_id: str = "u1",
    scope: str | None = None,
    facets: list[str] | None = None,
    updates: list[str] | None = None,
    contradicts: list[str] | None = None,
    forgets: list[str] | None = None,
    standing: bool = False,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "user_id": user_id,
        "session_id": session_id,
        "messages": [
            {"role": "user", "speaker": "User", "content": text, "timestamp": timestamp},
        ],
    }
    if scope is not None:
        payload["scope"] = scope
    if facets:
        payload["facets"] = facets
    if updates or contradicts or forgets or standing:
        item: dict[str, Any] = {
            "action": "new",
            "anchors": ["user"],
            "text": text,
            "standing": standing,
            "facets": facets or [],
        }
        if updates:
            item["updates"] = updates
        if contradicts:
            item["contradicts"] = contradicts
        if forgets:
            item["forgets"] = forgets
        payload["inline_proposal"] = {"v": 1, "items": [item]}
    return svc.add(payload)


def _http_post(url: str, body: dict[str, Any], token: str) -> tuple[int, dict[str, Any]]:
    req = urllib.request.Request(
        url,
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


# ---------------------------------------------------------------------------
# 1. Immutable Revisions, SUPPORT_UPDATE vs NO_SEMANTIC_CHANGE & model_trace
# ---------------------------------------------------------------------------


def test_cognition_store_revision_chain_support_update_and_trace_guard(tmp_path: Path) -> None:
    store = SQLiteCognitionStore(tmp_path / "cog.sqlite")

    b1, rev1, r1 = store.commit_revision(
        lineage_id="cog_deploy",
        content="Prefer canary rollouts before full production cutover.",
        supporting_sb_ids=("N1", "N2"),
        known_at="2026-10-01T10:00:00Z",
        model_trace={"provider": "sleep_agent", "confidence": 0.9},
    )
    assert rev1 is True and r1 == "INITIAL_CREATION" and b1.revision_number == 1
    assert b1.previous_baseline_id is None

    # Equivalent wording + permuted support order -> NO_SEMANTIC_CHANGE (LCE PR #43)
    b1_same, rev_same, r_same = store.commit_revision(
        lineage_id="cog_deploy",
        content="  prefer   canary rollouts before full production cutover. ",
        supporting_sb_ids=("N2", "N1"),
        known_at="2026-10-02T10:00:00Z",
    )
    assert rev_same is False and r_same == "NO_SEMANTIC_CHANGE"
    assert b1_same.baseline_id == b1.baseline_id

    # Same wording + genuinely expanded support -> SUPPORT_UPDATE (rev 2, LCE PR #42)
    b2, rev2, r2 = store.commit_revision(
        lineage_id="cog_deploy",
        content="Prefer canary rollouts before full production cutover.",
        supporting_sb_ids=("N1", "N2", "N3"),
        known_at="2026-10-05T10:00:00Z",
    )
    assert rev2 is True and r2 == "SUPPORT_UPDATE" and b2.revision_number == 2
    assert b2.previous_baseline_id == b1.baseline_id

    # Changed wording -> MEANINGFUL_UPDATE (rev 3)
    b3, rev3, r3 = store.commit_revision(
        lineage_id="cog_deploy",
        content="Always run 10% canary with automated rollback before full cutover.",
        supporting_sb_ids=("N1", "N2", "N3", "N4"),
        known_at="2026-10-10T10:00:00Z",
    )
    assert rev3 is True and r3 == "MEANINGFUL_UPDATE" and b3.revision_number == 3
    assert b3.previous_baseline_id == b2.baseline_id
    assert [x.revision_number for x in store.get_history("cog_deploy")] == [3, 2, 1]

    # Allowlist guard on model_trace
    with pytest.raises(ValueError, match="Unsupported model_trace key"):
        validate_model_trace({"raw_prompt": "secret"})
    with pytest.raises(ValueError, match="exceeds 128"):
        validate_model_trace({"model": "x" * 129})


# ---------------------------------------------------------------------------
# 2. Anti-Inflation Fault Matrix (Z0-B4 / Z2 / R3 + Transitive Span Union-Find)
# ---------------------------------------------------------------------------


def test_anti_inflation_union_find_recap_and_permutation_guards(tmp_path: Path) -> None:
    cog_store = SQLiteCognitionStore(tmp_path / "cog.sqlite")
    ts_store = TrueSpanStore()

    def _sb(gid: str, sess: str, spans: list[str], text: str) -> StoredSB:
        blk = StoredSB(
            global_id=gid,
            session_id=sess,
            spans=spans,
            text=text,
            timestamp="2026-10-01T10:00:00Z",
        )
        ts_store.blocks.append(blk)
        ts_store.block_by_id[gid] = blk
        return blk

    # Overlapping spans {E1,E2} + {E2,E3} must collapse to 1 transitive component
    _sb("N1", "S1", ["E1", "E2"], "Chose SQLite WAL for single-node durability.")
    _sb("N2", "S2", ["E2", "E3"], "Confirmed WAL mode avoids extra daemon overhead.")
    overlap_stats = count_independent_support_units(("N1", "N2"), ts_store)
    assert overlap_stats.independent_components == 1

    # Verbatim recap across distinct sessions/spans must also collapse to 1 component
    _sb("N3", "S3", ["E9"], "Chose SQLite WAL for single-node durability.")
    recap_stats = count_independent_support_units(("N1", "N3"), ts_store)
    assert recap_stats.independent_components == 1

    # Qualifying support identity is strictly order-insensitive
    id_a = compute_qualifying_support_identity("cog_x", "emergent", ("N1", "N2"), ts_store)
    id_b = compute_qualifying_support_identity("cog_x", "emergent", ("N2", "N1"), ts_store)
    assert id_a == id_b

    # Staging emergent draft over overlapping spans stays OPEN (0 false promotions)
    cand_overlap = CognitionCompileCandidate(
        lineage_id="cog_db",
        stable_key="",
        support_kind="emergent",
        arriving_sb_ids=("N1", "N2"),
        authorized_sb_ids=("N1", "N2"),
        previous_baseline=None,
        open_draft=None,
        relevant_rejections=(),
    )
    prop_overlap = ParsedCognitionProposal(
        status="PROPOSED",
        content="Architecture standardizes on SQLite WAL.",
        supporting_sb_ids=("N1", "N2"),
    )
    r1 = evaluate_and_commit_proposal(
        cand=cand_overlap, proposal=prop_overlap, store=ts_store, cognition_store=cog_store
    )
    assert r1["promoted"] is False and r1["outcome"] == "STAGED_DRAFT"
    assert r1["qualifying_cycles"] == 1 and r1["independent_components"] == 1

    # Re-evaluating with permuted order (N2, N1) must NOT increment qualifying_cycles
    prop_perm = ParsedCognitionProposal(
        status="PROPOSED",
        content="Architecture standardizes on SQLite WAL.",
        supporting_sb_ids=("N2", "N1"),
    )
    r2 = evaluate_and_commit_proposal(
        cand=cand_overlap, proposal=prop_perm, store=ts_store, cognition_store=cog_store
    )
    assert r2["promoted"] is False and r2["qualifying_cycles"] == 1

    # Adding genuinely independent cross-session evidence (disjoint span E20) promotes cleanly
    _sb("N4", "S4", ["E20"], "Benchmark verified <35ms SQLite WAL hydration on 10k spans.")
    cand_indep = CognitionCompileCandidate(
        lineage_id="cog_db",
        stable_key="",
        support_kind="emergent",
        arriving_sb_ids=("N4",),
        authorized_sb_ids=("N1", "N2", "N4"),
        previous_baseline=None,
        open_draft=cog_store.find_open_draft("cog_db"),
        relevant_rejections=(),
    )
    prop_indep = ParsedCognitionProposal(
        status="PROPOSED",
        content="SQLite WAL is standard for fast single-node hydration.",
        supporting_sb_ids=("N1", "N4"),
    )
    r3 = evaluate_and_commit_proposal(
        cand=cand_indep, proposal=prop_indep, store=ts_store, cognition_store=cog_store
    )
    assert r3["promoted"] is True and r3["revision_number"] == 1
    assert cog_store.find_open_draft("cog_db") is None


# ---------------------------------------------------------------------------
# 3. Non-Destructive Retraction, Rollback, Bitemporal as_of, Auto-Reopen & Reopen
# ---------------------------------------------------------------------------


def test_retraction_rollback_bitemporal_auto_reopen_and_conclusion_claim(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)
    r1 = _add_msg(
        svc,
        session_id="S1",
        text="Ordered budget lunch twice this week.",
        timestamp="2026-10-01T12:00:00Z",
    )
    r2 = _add_msg(
        svc,
        session_id="S2",
        text="Compared coffee bean prices across shops.",
        timestamp="2026-10-02T12:00:00Z",
    )
    r3 = _add_msg(
        svc,
        session_id="S3",
        text="Bought a flagship laptop without hesitation.",
        timestamp="2026-10-05T12:00:00Z",
    )
    r4 = _add_msg(
        svc,
        session_id="S4",
        text="Mentioned valuing build quality over discounts.",
        timestamp="2026-10-08T12:00:00Z",
    )
    n1, n2, n3, n4 = (
        r1["touched_ids"][0],
        r2["touched_ids"][0],
        r3["touched_ids"][0],
        r4["touched_ids"][0],
    )
    spans_before = len(svc.runtime.store.spans)
    sbs_before = len(svc.runtime.store.blocks)

    # Commit B1 at T1 and B2 at T2
    c1 = svc.commit_cognition(
        {
            "lineage_id": "cog_spending",
            "content": "User tracks everyday lunch expenses carefully.",
            "supporting_sb_ids": [n1, n2],
            "known_at": "2026-10-02T18:00:00Z",
        }
    )
    c2 = svc.commit_cognition(
        {
            "lineage_id": "cog_spending",
            "content": "User is strictly frugal and avoids expensive purchases.",
            "supporting_sb_ids": [n1, n2],
            "known_at": "2026-10-03T18:00:00Z",
        }
    )
    assert c1["revision_number"] == 1 and c2["revision_number"] == 2

    # Retract B2 (derivation_only) at T3 -> automatic rollback to B1, zero canonical mutation
    ret = svc.retract_derivation(
        {
            "artifact_kind": "cognition_baseline",
            "artifact_id": c2["baseline_id"],
            "rejection_scope": "derivation_only",
            "reason": "Two cheap lunches do not mean strictly frugal",
            "rejected_at": "2026-10-04T12:00:00Z",
        }
    )
    assert ret["retracted"] is True
    assert ret["effective_baseline_after"]["baseline_id"] == c1["baseline_id"]
    assert (
        len(svc.runtime.store.spans) == spans_before and len(svc.runtime.store.blocks) == sbs_before
    )

    # Bitemporal as_of time-travel fidelity
    cog_store = svc.get_cognition_store()
    assert (
        cog_store.get_effective_baseline("cog_spending", as_of="2026-10-02T20:00:00Z").baseline_id
        == c1["baseline_id"]
    )  # type: ignore[union-attr]
    assert (
        cog_store.get_effective_baseline("cog_spending", as_of="2026-10-03T20:00:00Z").baseline_id
        == c2["baseline_id"]
    )  # type: ignore[union-attr]
    assert (
        cog_store.get_effective_baseline("cog_spending", as_of="2026-10-04T20:00:00Z").baseline_id
        == c1["baseline_id"]
    )  # type: ignore[union-attr]

    # Re-proposing exact B2 over unchanged support (N1, N2) is suppressed
    blocked = svc.commit_cognition(
        {
            "lineage_id": "cog_spending",
            "content": "User is strictly frugal and avoids expensive purchases.",
            "supporting_sb_ids": [n1, n2],
            "known_at": "2026-10-04T15:00:00Z",
        }
    )
    assert blocked["promoted"] is False and blocked["outcome"] == "SUPPRESSED_BY_REJECTION"

    # Prompt builder injects Active User Rejections (2nd semantic layer against paraphrasing)
    rejs = tuple(
        cog_store.relevant_rejections(lineage_keys=("cog_spending",), source_sb_ids=(n1, n2))
    )
    prompt = build_cognition_compile_prompt(
        CognitionCompileCandidate(
            lineage_id="cog_spending",
            stable_key="",
            support_kind="frontier",
            arriving_sb_ids=(n3,),
            authorized_sb_ids=(n1, n2, n3),
            previous_baseline=cog_store.get_effective_baseline("cog_spending"),
            open_draft=None,
            relevant_rejections=rejs,
        ),
        svc.runtime.store,
    )
    assert "Active User Rejections" in prompt and "strictly frugal" in prompt

    # Adding new evidence N3 changes support_signature -> derivation_only auto-reopens cleanly
    reopened_by_evidence = svc.commit_cognition(
        {
            "lineage_id": "cog_spending",
            "content": "User is strictly frugal and avoids expensive purchases.",
            "supporting_sb_ids": [n1, n2, n3],
            "known_at": "2026-10-06T12:00:00Z",
        }
    )
    assert reopened_by_evidence["promoted"] is True and reopened_by_evidence["revision_number"] == 3

    # Now retract with `conclusion_claim` -> remains blocked EVEN when new evidence N4 arrives
    ret_claim = svc.retract_derivation(
        {
            "artifact_kind": "cognition_baseline",
            "artifact_id": reopened_by_evidence["baseline_id"],
            "rejection_scope": "conclusion_claim",
            "reason": "User explicitly stated frugality claim is false",
            "rejected_at": "2026-10-07T12:00:00Z",
        }
    )
    blocked_claim = svc.commit_cognition(
        {
            "lineage_id": "cog_spending",
            "content": "User is strictly frugal and avoids expensive purchases.",
            "supporting_sb_ids": [n1, n2, n3, n4],
            "known_at": "2026-10-09T12:00:00Z",
        }
    )
    assert (
        blocked_claim["promoted"] is False and blocked_claim["outcome"] == "SUPPRESSED_BY_REJECTION"
    )

    # Explicit reopen lifts suppression while keeping the audit row
    rep = svc.reopen_derivation(
        {
            "rejection_id": ret_claim["rejection"]["rejection_id"],
            "authority_ref": "owner_override",
            "reopened_at": "2026-10-10T12:00:00Z",
        }
    )
    assert rep["reopened"] is True
    assert rep["rejection"]["reopened_at"] == "2026-10-10T12:00:00Z"
    assert rep["effective_baseline_after"]["baseline_id"] == reopened_by_evidence["baseline_id"]


# ---------------------------------------------------------------------------
# 4. Dual-Track Sleep `B1 + M4 -> B2` & Fail-Closed Parser Guards
# ---------------------------------------------------------------------------


def test_dual_track_sleep_incremental_b1_m4_to_b2_and_parser_guards(tmp_path: Path) -> None:
    prompts_seen: list[str] = []

    def _fake_sleep_llm(prompt: str) -> str:
        prompts_seen.append(prompt)
        # Extract SB IDs from Delta Arriving Evidence section
        ids = []
        for line in prompt.splitlines():
            if line.startswith("- N") and "[" in line:
                ids.append(line.split()[1])
        if "Previous Accepted Baseline (B1" in prompt:
            return json.dumps(
                {
                    "status": "PROPOSED",
                    "content": (
                        "Deployment policy evolved from manual checks "
                        "to automated CI canary gates."
                    ),
                    "supporting_sb_ids": ids[-1:],
                    "applicability": "production releases",
                    "unresolved": "",
                }
            )
        return json.dumps(
            {
                "status": "PROPOSED",
                "content": "Deployment policy uses staged canary rollout checks.",
                "supporting_sb_ids": ids,
                "applicability": "production releases",
                "unresolved": "",
            }
        )

    svc = _make_service(
        tmp_path, compile_profile="work", sleep_llm_fn=_fake_sleep_llm, sleep_llm_model="fake-llm"
    )
    _add_msg(
        svc,
        session_id="W1",
        scope="work:repo_alpha",
        text="In repo_alpha/deploy.py we added staged canary verification checks.",
        timestamp="2026-10-01T10:00:00Z",
    )
    _add_msg(
        svc,
        session_id="W2",
        scope="work:repo_alpha",
        text="Second run on repo_alpha/deploy.py confirmed canary rollout catches regressions.",
        timestamp="2026-10-02T10:00:00Z",
    )

    # Track A: API sleep creates B1 (rev 1)
    s1 = svc.sleep({"discover_inspirations": False, "compile_cognition": True})
    assert s1["cognition_report"]["promoted"] >= 1
    b1_id = s1["cognition_report"]["baseline_ids"][0]
    b1 = svc.get_cognition_store().get_baseline(b1_id)
    assert b1 is not None and b1.revision_number == 1

    # Add delta M4 in W3 -> second sleep sends B1 + M4 and promotes B2 (rev 2)
    r3 = _add_msg(
        svc,
        session_id="W3",
        scope="work:repo_alpha",
        text="Updated repo_alpha/deploy.py to enforce automated CI canary gates before merge.",
        timestamp="2026-10-05T10:00:00Z",
    )
    n3 = r3["touched_ids"][0]
    s2 = svc.sleep({"discover_inspirations": False, "compile_cognition": True})
    assert s2["cognition_report"]["promoted"] >= 1
    assert any("Previous Accepted Baseline (B1 rev=1" in p for p in prompts_seen)
    b2 = svc.get_cognition_store().get_effective_baseline(b1.lineage_id)
    assert b2 is not None and b2.revision_number == 2 and n3 in b2.supporting_sb_ids

    # Track B: Agent pull/commit sleep protocol (`sleep_prepare` -> `sleep_commit`)
    r4 = _add_msg(
        svc,
        session_id="W4",
        scope="work:repo_alpha",
        text="Added rollback alarm threshold in repo_alpha/deploy.py canary gate.",
        timestamp="2026-10-08T10:00:00Z",
    )
    n4 = r4["touched_ids"][0]
    pkt = svc.sleep_prepare(
        {"discover_inspirations": False, "discover_tree_sops": False, "compile_cognition": True}
    )
    assert pkt["stage"] == "cognition_baselines" and len(pkt["tasks"]) >= 1
    task = pkt["tasks"][0]
    commit_res = svc.sleep_commit(
        {
            "job_id": pkt["job_id"],
            "results": [
                {
                    "task_id": task["task_id"],
                    "output": json.dumps(
                        {
                            "status": "PROPOSED",
                            "content": (
                                "Deployment policy uses automated CI canary gates "
                                "with rollback alarms."
                            ),
                            "supporting_sb_ids": [n4],
                        }
                    ),
                }
            ],
        }
    )
    assert commit_res["ok"] is True and commit_res["promoted_baselines"] == 1
    b3 = svc.get_cognition_store().get_effective_baseline(b1.lineage_id)
    assert b3 is not None and b3.revision_number == 3 and n4 in b3.supporting_sb_ids

    # Parser fail-closed checks: unauthorized SB ID & missing arriving-edge guard
    dummy_cand = CognitionCompileCandidate(
        lineage_id=b1.lineage_id,
        stable_key=b1.stable_key,
        support_kind="frontier",
        arriving_sb_ids=(n4,),
        authorized_sb_ids=(*b2.supporting_sb_ids, n4),
        previous_baseline=b2,
        open_draft=None,
        relevant_rejections=(),
    )
    bad_auth = parse_cognition_compile_response(
        json.dumps({"status": "PROPOSED", "content": "X", "supporting_sb_ids": ["N999"]}),
        dummy_cand,
    )
    assert bad_auth.status == "UNKNOWN" and "unauthorized_sb_ids" in bad_auth.rejection_reason
    bad_edge = parse_cognition_compile_response(
        json.dumps(
            {"status": "PROPOSED", "content": "X", "supporting_sb_ids": [b2.supporting_sb_ids[0]]}
        ),
        dummy_cand,
    )
    assert bad_edge.status == "UNKNOWN" and bad_edge.rejection_reason == "missing_arriving_edge"


# ---------------------------------------------------------------------------
# 5. Compiled-First Readout, Span Compression, Delta/Conflict, Forgets & abstract_only
# ---------------------------------------------------------------------------


def test_compiled_first_readout_span_compression_forgets_and_abstract_only(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)
    long_detail = (
        "Verbose historical meeting transcript about quantum router latency calibration. " * 6
    )
    r1 = _add_msg(
        svc,
        session_id="S1",
        text=f"Initial quantum router calibration baseline. {long_detail}",
        timestamp="2026-10-01T10:00:00Z",
    )
    r2 = _add_msg(
        svc,
        session_id="S2",
        text=f"Second quantum router calibration confirmed 12ms budget. {long_detail}",
        timestamp="2026-10-02T10:00:00Z",
    )
    n1, n2 = r1["touched_ids"][0], r2["touched_ids"][0]
    r3 = _add_msg(
        svc,
        session_id="S3",
        text="New delta alert: quantum router calibration hit 45ms spike after firmware patch!",
        timestamp="2026-10-06T10:00:00Z",
        contradicts=[n2],
    )
    n3 = r3["touched_ids"][0]

    svc.commit_cognition(
        {
            "lineage_id": "cog_router",
            "content": (
                "Quantum router calibration established a 12ms latency baseline "
                "across two sessions."
            ),
            "supporting_sb_ids": [n1, n2],
            "known_at": "2026-10-03T10:00:00Z",
        }
    )
    svc.commit_cognition(
        {
            "lineage_id": "cog_router",
            "content": (
                "Quantum router calibration confirmed stable 12ms latency target "
                "(contact alice@example.com)."
            ),
            "supporting_sb_ids": [n1, n2],
            "known_at": "2026-10-04T10:00:00Z",
        }
    )

    # Default `evidence_only` keeps backward-compatible shape (no compiled_cognition key)
    ev_res = svc.search(
        {"query": "quantum router calibration latency", "small_corpus_min_cos": 0.2}
    )
    assert "compiled_cognition" not in ev_res
    ev_span_count = len(ev_res["spans"])
    assert ev_span_count >= 2

    # `compiled_first` surfaces compiled understanding first & compresses covered spans
    cf_res = svc.search(
        {
            "query": "How has quantum router calibration evolved over time?",
            "readout_mode": "compiled_first",
            "small_corpus_min_cos": 0.2,
        }
    )
    assert cf_res["readout_mode"] == "compiled_first"
    assert len(cf_res["compiled_cognition"]) == 1
    top_cog = cf_res["compiled_cognition"][0]
    assert top_cog["lineage_id"] == "cog_router" and top_cog["revision_number"] == 2
    assert n3 in top_cog["delta_sb_ids"]
    assert len(top_cog.get("earlier_revisions") or ()) == 1
    assert cf_res["data"][0]["metadata"]["kind"] == "compiled_cognition"
    # Covered historical spans were compressed while uncovered conflict/delta SB N3's span survived
    assert len(cf_res["spans"]) < ev_span_count
    kept_span_texts = " ".join(sp["full_text"] for sp in cf_res["spans"])
    assert "45ms spike" in kept_span_texts

    # Explicit drill-down restores full spans
    expanded = svc.search(
        {
            "query": "quantum router calibration latency",
            "readout_mode": "compiled_first",
            "expand_compiled_spans": True,
            "small_corpus_min_cos": 0.2,
        }
    )
    assert len(expanded["spans"]) == ev_span_count

    # `abstract_only` scrubs PII from compiled_cognition and strips all spans
    abs_res = svc.search(
        {
            "query": "quantum router calibration latency",
            "readout_mode": "compiled_first",
            "small_corpus_min_cos": 0.2,
        },
        enforced_read_tier="abstract_only",
    )
    assert abs_res["spans"] == []
    assert "alice@example.com" not in json.dumps(abs_res)

    # `forgets` on supporting SB N1 hides dependent Baseline fail-closed
    _add_msg(
        svc,
        session_id="S4",
        text="Please forget the initial quantum router calibration baseline.",
        timestamp="2026-10-08T10:00:00Z",
        forgets=[n1],
    )
    after_forget = svc.search(
        {
            "query": "quantum router calibration latency",
            "readout_mode": "compiled_first",
            "small_corpus_min_cos": 0.2,
        }
    )
    assert after_forget["compiled_cognition"] == []


# ---------------------------------------------------------------------------
# 6. Universal Retraction for ModuleSOP & StretchLink + Tree-Mount Fusion
# ---------------------------------------------------------------------------


def test_tree_mount_fusion_and_universal_sop_stretch_link_retraction(tmp_path: Path) -> None:
    svc = _make_service(tmp_path, compile_profile="work")
    r1 = _add_msg(
        svc,
        session_id="W1",
        scope="work:repo_beta",
        text="repo_beta/auth.py contract: always validate JWT audience.",
        timestamp="2026-10-01T10:00:00Z",
        standing=True,
    )
    r2 = _add_msg(
        svc,
        session_id="W2",
        scope="work:repo_beta",
        text="repo_beta/auth.py bug: missing expiry check caused stale token reuse.",
        timestamp="2026-10-02T10:00:00Z",
    )
    n1, n2 = r1["touched_ids"][0], r2["touched_ids"][0]
    r3 = _add_msg(
        svc,
        session_id="W3",
        scope="work:repo_beta",
        text="repo_beta/auth.py fixed stale token reuse by enforcing exp check.",
        timestamp="2026-10-03T10:00:00Z",
        contradicts=[n2],
    )
    n3 = r3["touched_ids"][0]

    mount0 = svc.tree_mount({"profile_mode": "work", "scope": "work:repo_beta"})
    assert mount0["matched"] is True
    sk = mount0["stable_key"]

    # Attach compiled baseline, open draft, ModuleSOP, and StretchLink
    svc.commit_cognition(
        {
            "lineage_id": f"cog_{sk}",
            "stable_key": sk,
            "content": "repo_beta auth invariants require both JWT aud and exp validation.",
            "supporting_sb_ids": [n1, n3],
        }
    )
    svc.get_cognition_store().stage_draft(
        lineage_id=f"cog_{sk}_draft",
        stable_key=sk,
        candidate_content="Draft: explore short-lived refresh rotation for repo_beta/auth.py.",
        supporting_sb_ids=(n3,),
        support_identity="qsup_draft_1",
    )
    sop = ModuleSOP(
        sop_id="SOP_auth_exp",
        sop_sha256="sha_sop_auth_exp",
        stable_key=sk,
        module_glob="auth.py",
        trigger_condition="Editing auth.py",
        anti_pattern="Skipping JWT exp validation",
        required_guard="Enforce exp check in auth.py",
        ratchet_candidate=True,
        recurrence_count=2,
        support_sb_ids=(n2, n3),
        known_at="2026-10-04T10:00:00Z",
    )
    svc.get_project_tree_store().upsert_sops([sop])

    st_repo = SQLiteStretchStore(svc.sqlite_path)
    st_repo.upsert_stretches(
        [
            Stretch(
                stretch_id="S1",
                stretch_sha256="sha_s1",
                session_ids=("W1",),
                head_sb_id=n1,
                tail_sb_id=n1,
                member_sb_ids=(n1,),
                occurred_start="2026-10-01T10:00:00Z",
                occurred_end="2026-10-01T10:00:00Z",
                known_at="2026-10-01T10:00:00Z",
            ),
            Stretch(
                stretch_id="S2",
                stretch_sha256="sha_s2",
                session_ids=("W3",),
                head_sb_id=n3,
                tail_sb_id=n3,
                member_sb_ids=(n3,),
                occurred_start="2026-10-03T10:00:00Z",
                occurred_end="2026-10-03T10:00:00Z",
                known_at="2026-10-03T10:00:00Z",
            ),
            Stretch(
                stretch_id="S3",
                stretch_sha256="sha_s3",
                session_ids=("W2",),
                head_sb_id=n2,
                tail_sb_id=n2,
                member_sb_ids=(n2,),
                occurred_start="2026-10-02T10:00:00Z",
                occurred_end="2026-10-02T10:00:00Z",
                known_at="2026-10-02T10:00:00Z",
            ),
        ]
    )
    st_repo.upsert_stretch_links(
        [
            StretchLink(
                link_id="SL_auth_1",
                stretch_a_id="S1",
                stretch_b_id="S2",
                link_kind="SURFACE2_ANALOGY",
                confidence=0.9,
                rationale="Shared validation bypass pattern",
                derived_known_at="2026-10-04T10:00:00Z",
            ),
            StretchLink(
                link_id="SL_auth_2",
                stretch_a_id="S2",
                stretch_b_id="S3",
                link_kind="SURFACE2_ANALOGY",
                confidence=0.85,
                rationale="Secondary token invariant bridge",
                derived_known_at="2026-10-04T10:00:00Z",
            ),
        ]
    )

    mount1 = svc.tree_mount(
        {"profile_mode": "work", "scope": "work:repo_beta", "include_cognition_drafts": True}
    )
    assert len(mount1["compiled_cognition"]) == 1
    assert len(mount1["cognition_drafts"]) == 1
    assert "[COMPILED_COGNITION:" in mount1["cache_aligned_blocks"][0]["text"]
    assert "[DRAFT]" in mount1["cache_aligned_blocks"][-1]["text"]
    assert any(s["sop_id"] == "SOP_auth_exp" for s in mount1["module_guardrails"]["sops"])
    assert any(
        a["link_id"] == "SL_auth_1"
        for a in mount1["repo_guardrails_and_analogies"]["cross_tree_analogies"]
    )

    # Retract ModuleSOP & 1 of 2 StretchLinks -> must invalidate cached forest immediately
    ret_sop = svc.retract_derivation(
        {
            "artifact_kind": "module_sop",
            "artifact_id": "SOP_auth_exp",
            "reason": "false positive SOP",
        }
    )
    ret_lk = svc.retract_derivation(
        {"artifact_kind": "stretch_link", "artifact_id": "SL_auth_1", "reason": "spurious analogy"}
    )
    mount2 = svc.tree_mount({"profile_mode": "work", "scope": "work:repo_beta"})
    assert not any(s["sop_id"] == "SOP_auth_exp" for s in mount2["module_guardrails"]["sops"])
    assert not any(
        a["link_id"] == "SL_auth_1"
        for a in mount2["repo_guardrails_and_analogies"]["cross_tree_analogies"]
    )
    assert any(
        a["link_id"] == "SL_auth_2"
        for a in mount2["repo_guardrails_and_analogies"]["cross_tree_analogies"]
    )
    assert len(mount2["module_guardrails"]["scars"]) >= 1
    assert len(svc.runtime.store.blocks) == 3

    # Reopen both -> immediately restored
    svc.reopen_derivation({"rejection_id": ret_sop["rejection"]["rejection_id"]})
    svc.reopen_derivation({"rejection_id": ret_lk["rejection"]["rejection_id"]})
    mount3 = svc.tree_mount({"profile_mode": "work", "scope": "work:repo_beta"})
    assert any(s["sop_id"] == "SOP_auth_exp" for s in mount3["module_guardrails"]["sops"])
    assert any(
        a["link_id"] == "SL_auth_1"
        for a in mount3["repo_guardrails_and_analogies"]["cross_tree_analogies"]
    )


# ---------------------------------------------------------------------------
# 7. Fine-Grained Purge Zero Disk Residual & Multi-Tenant HTTP Endpoints
# ---------------------------------------------------------------------------


def test_purge_zero_disk_residual_and_http_cognition_endpoints(tmp_path: Path) -> None:
    canary = "ZEBRA_CANARY_TOKEN_948172"
    svc = _make_service(tmp_path / "purge_case")
    r1 = _add_msg(
        svc,
        session_id="S1",
        text=f"Sensitive project note with {canary}.",
        timestamp="2026-10-01T10:00:00Z",
    )
    r2 = _add_msg(
        svc,
        session_id="S2",
        text="Unrelated benign architecture note about caching.",
        timestamp="2026-10-02T10:00:00Z",
    )
    n1 = r1["touched_ids"][0]
    msg_id_1 = svc.runtime.store.spans[0].msg_id

    c1 = svc.commit_cognition(
        {
            "lineage_id": "cog_secret",
            "content": f"Compiled secret understanding containing {canary}.",
            "supporting_sb_ids": [n1],
        }
    )
    svc.get_cognition_store().stage_draft(
        lineage_id="cog_secret_draft",
        candidate_content=f"Draft containing {canary}.",
        supporting_sb_ids=(n1,),
        support_identity="qsup_canary",
    )
    svc.retract_derivation(
        {
            "artifact_kind": "cognition_baseline",
            "artifact_id": c1["baseline_id"],
            "reason": f"drop {canary}",
        }
    )

    purge_res = svc.purge({"user_id": "u1", "msg_ids": [msg_id_1]})
    receipt = purge_res["invalidation_receipt"]
    assert receipt["purged_cognition_baselines"] == 1
    assert receipt["purged_cognition_drafts"] == 2  # MERGED draft + OPEN draft
    assert receipt["purged_derived_rejections"] == 1
    assert all(v == 0 for v in svc.repo.verify_integrity().values())

    # Verify 0 bytes of canary remain anywhere on disk (.sqlite + -wal)
    for p in (svc.sqlite_path, Path(str(svc.sqlite_path) + "-wal")):
        if p.exists():
            assert canary.encode("utf-8") not in p.read_bytes()
    assert r2["touched_ids"][0] in svc.runtime.store.block_by_id

    # Multi-tenant HTTP integration test with scoped tokens & AuditLedger verification
    audit = AuditLedger(tmp_path / "http_audit.sqlite")
    pool = TenantTrueSpanPool(
        data_dir=tmp_path / "http_pool",
        tenant_isolation="per_user",
        encode_fn=_det_encode,
        vector_dim=64,
        add_fallback_mode="deterministic",
        decision_filter=None,
        audit_ledger=audit,
    )
    policy = PrincipalAuthPolicy(
        scoped_tokens={
            "tok_full": {
                "principal_id": "owner",
                "user_ids": ["alice"],
                "read_tier": "full",
                "capabilities": ["memory.read", "memory.write"],
            },
            "tok_abs": {
                "principal_id": "guest",
                "user_ids": ["alice"],
                "read_tier": "abstract_only",
                "capabilities": ["memory.read", "memory.write"],
            },
        }
    )
    server = ThreadingHTTPServer(
        ("127.0.0.1", 0), make_handler(None, None, truespan_service=pool, auth_policy=policy)
    )
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"
    try:
        st_add, body_add = _http_post(
            f"{base}/v1/memory/add",
            {
                "user_id": "alice",
                "session_id": "S1",
                "messages": [
                    {
                        "role": "user",
                        "speaker": "Alice",
                        "content": "Prefer strict schema checks on all boundary parsers.",
                        "timestamp": "2026-10-01T10:00:00Z",
                    }
                ],
            },
            "tok_full",
        )
        assert st_add == 200
        sb_id = body_add["touched_ids"][0]

        st_c, body_c = _http_post(
            f"{base}/v1/memory/cognition/commit",
            {
                "user_id": "alice",
                "lineage_id": "cog_schema",
                "content": "Always enforce strict schema validation at boundaries.",
                "supporting_sb_ids": [sb_id],
            },
            "tok_full",
        )
        assert st_c == 200 and body_c["promoted"] is True

        st_s, body_s = _http_post(
            f"{base}/v1/memory/search",
            {
                "user_id": "alice",
                "query": "strict schema validation boundaries",
                "readout_mode": "compiled_first",
                "small_corpus_min_cos": 0.2,
            },
            "tok_full",
        )
        assert st_s == 200 and len(body_s["compiled_cognition"]) == 1

        st_h, body_h = _http_post(
            f"{base}/v1/memory/cognition/history",
            {"user_id": "alice", "lineage_id": "cog_schema"},
            "tok_abs",
        )
        assert st_h == 200 and len(body_h["compiled_cognition"]) == 1

        # abstract_only principal cannot retract derivations (403 fail-closed)
        st_403, _ = _http_post(
            f"{base}/v1/memory/derivations/retract",
            {
                "user_id": "alice",
                "artifact_kind": "cognition_baseline",
                "artifact_id": body_c["baseline_id"],
            },
            "tok_abs",
        )
        assert st_403 == 403

        st_ret, body_ret = _http_post(
            f"{base}/v1/memory/derivations/retract",
            {
                "user_id": "alice",
                "artifact_kind": "cognition_baseline",
                "artifact_id": body_c["baseline_id"],
                "reason": "re-evaluating",
            },
            "tok_full",
        )
        assert (
            st_ret == 200
            and body_ret["retracted"] is True
            and body_ret["effective_baseline_after"] is None
        )

        st_reo, body_reo = _http_post(
            f"{base}/v1/memory/derivations/reopen",
            {"user_id": "alice", "rejection_id": body_ret["rejection"]["rejection_id"]},
            "tok_full",
        )
        assert st_reo == 200 and body_reo["reopened"] is True
        assert body_reo["effective_baseline_after"]["baseline_id"] == body_c["baseline_id"]
        assert audit.verify_chain()[0] is True
    finally:
        server.shutdown()
        server.server_close()
        pool.close()
        audit.close()


# ---------------------------------------------------------------------------
# 8. Batch Effective Baseline Parity & Historical `known_at` Bitemporal Safety
# ---------------------------------------------------------------------------


def test_batch_effective_baselines_and_historical_known_at_bitemporal_isolation(
    tmp_path: Path,
) -> None:
    svc = _make_service(tmp_path, compile_profile="work")
    try:
        r1 = _add_msg(
            svc,
            session_id="H1",
            scope="work:hist_repo",
            text="In hist_repo/pipeline.py we pinned ingestion batch size to 64.",
            timestamp="2026-06-10T10:00:00Z",
        )
        r2 = _add_msg(
            svc,
            session_id="H2",
            scope="work:hist_repo",
            text="Second audit of hist_repo/pipeline.py confirmed batch size 64 prevents OOM.",
            timestamp="2026-06-15T10:00:00Z",
        )
        n1, n2 = r1["touched_ids"][0], r2["touched_ids"][0]
        s1 = svc.sleep(
            {
                "discover_inspirations": False,
                "compile_cognition": True,
                "offline_cognition_deterministic": True,
            }
        )
        assert s1["cognition_report"]["promoted"] >= 1
        cog_store = svc.get_cognition_store()
        all_eff = cog_store.load_all_effective_baselines()
        assert len(all_eff) >= 1
        lid = next(iter(all_eff))
        b1 = all_eff[lid]
        # Offline sleep over historical corpus anchors known_at to max support timestamp
        assert b1.known_at == "2026-06-15T10:00:00Z"

        # Historical as_of replay sees B1 on 2026-06-20, but hides it before 2026-06-15
        hist_hit = cog_store.load_all_effective_baselines(as_of="2026-06-20T00:00:00Z")
        hist_pre = cog_store.load_all_effective_baselines(as_of="2026-06-12T00:00:00Z")
        assert lid in hist_hit and hist_hit[lid].baseline_id == b1.baseline_id
        assert lid not in hist_pre

        # Add a later revision B2 and verify parity between batch load & single-lineage rollback
        b2 = svc.commit_cognition(
            {
                "lineage_id": lid,
                "content": "Pipeline batch size bumped to 128 after GPU upgrade.",
                "supporting_sb_ids": [n1, n2],
                "known_at": "2026-07-05T10:00:00Z",
            }
        )
        assert b2["promoted"] is True and b2["revision_number"] == 2
        assert (
            cog_store.load_all_effective_baselines(as_of="2026-06-20T00:00:00Z")[lid].baseline_id
            == b1.baseline_id
        )
        assert (
            cog_store.load_all_effective_baselines(as_of="2026-07-10T00:00:00Z")[lid].baseline_id
            == b2["baseline_id"]
        )
        assert cog_store.load_all_effective_baselines(forbidden_sb_ids={n2}) == {}

        # Retract B2 -> batch loader rolls back to B1 identically to get_effective_baseline()
        svc.retract_derivation(
            {
                "artifact_kind": "cognition_baseline",
                "artifact_id": b2["baseline_id"],
                "reason": "test batch rollback parity",
            }
        )
        eff_batch = cog_store.load_all_effective_baselines()
        eff_single = cog_store.get_effective_baseline(lid)
        assert eff_single is not None
        assert eff_batch[lid].baseline_id == eff_single.baseline_id == b1.baseline_id
    finally:
        svc.close()


def test_multibatch_sleep_prepare_advances_watermark_on_unknown_without_looping(
    tmp_path: Path,
) -> None:
    svc = _make_service(tmp_path, compile_profile="work")
    try:
        for idx, repo in enumerate(("repo_one", "repo_two"), start=1):
            _add_msg(
                svc,
                session_id=f"S{idx}A",
                scope=f"work:{repo}",
                text=f"In {repo}/mod.py we validated schema check alpha.",
                timestamp=f"2026-08-0{idx}T10:00:00Z",
            )
            _add_msg(
                svc,
                session_id=f"S{idx}B",
                scope=f"work:{repo}",
                text=f"Second check in {repo}/mod.py confirmed schema guard beta.",
                timestamp=f"2026-08-1{idx}T10:00:00Z",
            )

        pkt1 = svc.sleep_prepare(
            {
                "discover_inspirations": False,
                "discover_tree_sops": False,
                "compile_cognition": True,
                "max_tasks": 1,
            }
        )
        assert pkt1["stage"] == "cognition_baselines" and len(pkt1["tasks"]) == 1
        lid1 = pkt1["tasks"][0]["lineage_id"]
        # Return UNKNOWN for batch 1 -> watermark advances for lid1 so batch 2 moves on
        c1 = svc.sleep_commit(
            {
                "job_id": pkt1["job_id"],
                "results": [{"task_id": pkt1["tasks"][0]["task_id"], "output": "UNKNOWN"}],
            }
        )
        assert c1["unknown_or_no_change"] == 1

        pkt2 = svc.sleep_prepare(
            {
                "discover_inspirations": False,
                "discover_tree_sops": False,
                "compile_cognition": True,
                "max_tasks": 1,
            }
        )
        assert pkt2["stage"] == "cognition_baselines" and len(pkt2["tasks"]) == 1
        assert pkt2["tasks"][0]["lineage_id"] != lid1
    finally:
        svc.close()


def test_macro_baseline_pins_top_anchors_orders_spans_and_prioritizes_source_msg_ids(
    tmp_path: Path,
) -> None:
    svc = _make_service(tmp_path)
    try:
        sb_ids: list[str] = []
        # Add 26 distinct sessions so Null-Z retrieval activates (n_active >= 24)
        for idx in range(1, 21):
            r = _add_msg(
                svc,
                session_id=f"BG_{idx:02d}",
                text=f"Background note {idx} about routine server housekeeping log rotation.",
                timestamp=f"2026-06-{idx:02d}T10:00:00Z",
            )
            sb_ids.append(r["touched_ids"][0])

        macro_sbs: list[str] = []
        for idx in range(1, 6):
            r = _add_msg(
                svc,
                session_id=f"MC_{idx:02d}",
                text=f"General project planning discussion round {idx} about quarterly roadmap.",
                timestamp=f"2026-07-{idx:02d}T10:00:00Z",
            )
            macro_sbs.append(r["touched_ids"][0])

        # 6th SB in the macro Baseline holds an exact high-salience numeric detail
        r_needle = _add_msg(
            svc,
            session_id="MC_06",
            text=(
                "Specific audit finding: spare card 80019 had 18420.50 overdue balance "
                "assigned to advisor ZhaoHeng on 2026-11-27."
            ),
            timestamp="2026-11-27T10:00:00Z",
        )
        needle_sb = r_needle["touched_ids"][0]
        macro_sbs.append(needle_sb)
        needle_sid = svc.runtime.store.block_by_id[needle_sb].spans[0]
        needle_mid = svc.runtime.store.span_by_id[needle_sid].msg_id

        # Commit a macro Baseline covering all 6 MC_* SBs without the exact card number
        svc.commit_cognition(
            {
                "lineage_id": "cog_macro_roadmap",
                "content": (
                    "Long-running quarterly roadmap and financial ops coordination overview."
                ),
                "supporting_sb_ids": macro_sbs,
                "known_at": "2026-11-28T00:00:00Z",
            }
        )

        cf = svc.search(
            {
                "query": "spare card 80019 overdue balance 18420.50 ZhaoHeng",
                "readout_mode": "compiled_first",
            }
        )
        assert cf["compiled_cognition"], "Expected macro baseline to be selected"
        top_cc = cf["compiled_cognition"][0]
        # Query-prioritized source_msg_ids puts the exact matching needle msg_id first
        assert "source_msg_ids" in top_cc and top_cc["source_msg_ids"][0] == needle_mid
        # Top-3 anchor preservation keeps the needle span & puts it at index 0 of spans
        assert cf["spans"] and cf["spans"][0]["msg_id"] == needle_mid
        needle_summary = next(s for s in cf["summaries"] if s["global_id"] == needle_sb)
        assert needle_summary.get("pinned_top_anchor") is True
        assert needle_summary.get("covered_by_baseline") == top_cc["baseline_id"]

        # `abstract_only` MUST omit `source_msg_ids` and strip raw spans
        cf_abs = svc.search(
            {
                "query": "spare card 80019 overdue balance 18420.50 ZhaoHeng",
                "readout_mode": "compiled_first",
            },
            enforced_read_tier="abstract_only",
        )
        assert cf_abs["spans"] == []
        assert all("source_msg_ids" not in c for c in cf_abs["compiled_cognition"])
    finally:
        svc.close()
