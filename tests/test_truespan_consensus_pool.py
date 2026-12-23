"""Comprehensive Phase 1 & Adversarial Audit Regression Suite for Defeasible Consensus Pool."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from datetime import UTC, datetime, timedelta
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mr_mem.mcp_server import MrMemMcpServer, _TrueSpanV41EmbeddedBackend
from mr_mem_aml.server import make_handler
from mr_mem_aml.truespan.consensus_pool import ConsensusPoolManager
from mr_mem_aml.truespan.consensus_store import (
    ConsensusConflictError,
    ms_to_utc_iso,
    now_utc_ms,
)
from mr_mem_aml.truespan.security import (
    ForbiddenRequest,
    InvalidRequest,
    Principal,
    PrincipalAuthPolicy,
    parse_scoped_tokens,
)
from mr_mem_aml.truespan.tenant_pool import TenantTrueSpanPool


def _fake_encode(texts: list[str]) -> np.ndarray:
    out = np.zeros((len(texts), 16), dtype=np.float32)
    for i, t in enumerate(texts):
        h = abs(hash(t))
        for j in range(16):
            out[i, j] = float(((h >> (j * 2)) & 0xF) + 1)
        n = float(np.linalg.norm(out[i]))
        if n > 0:
            out[i] /= n
    return out


def _http_post(
    port: int,
    route: str,
    payload: dict[str, Any],
    *,
    token: str | None = None,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{route}", data=data, headers=headers, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8")
        return int(err.code), json.loads(raw) if raw else {}


def _admin_principal() -> Principal:
    return Principal(
        principal_id="admin",
        kind="admin",
        user_ids=("*",),
        allowed_scopes=("*",),
        capabilities=frozenset(
            {
                "memory.read",
                "memory.write",
                "memory.sleep",
                "memory.purge",
                "admin",
                "consensus.read",
                "consensus.observe",
                "consensus.resolve",
                "consensus.admin",
            }
        ),
        allowed_consensus_pools=("*",),
        consensus_channel="owner_explicit",
    )


def _worker_principal(
    pid: str = "agent:codex",
    pools: tuple[str, ...] = ("workbench:commons",),
    users: tuple[str, ...] = ("workbench:codex",),
    read_tier: str = "full",
    channel: str | None = "tool_verified",
) -> Principal:
    return Principal(
        principal_id=pid,
        kind="scoped",
        user_ids=users,
        allowed_scopes=("*",),
        capabilities=frozenset(
            {
                "memory.read",
                "memory.write",
                "consensus.read",
                "consensus.observe",
                "consensus.resolve",
            }
        ),
        read_tier=read_tier,
        allowed_consensus_pools=pools,
        consensus_channel=channel,
    )


# ---------------------------------------------------------------------------
# P0-1 + Scenario 3: Coexisting steady boundary & bounded incident + prefix recall
# ---------------------------------------------------------------------------


def test_p0_1_two_key_boundary_survives_incident_and_recovery_with_prefix_recall(
    tmp_path: Path,
) -> None:
    mgr = ConsensusPoolManager(data_dir=tmp_path, cooldown_seconds=0, min_recurrence_seconds=0)
    try:
        admin = _admin_principal()
        worker_a = _worker_principal("agent:codex")
        worker_b = _worker_principal("agent:nas-worker")

        # Owner registers Two-Key steady boundaries
        mgr.observe(
            {
                "pool_id": "workbench:commons",
                "subject_key": "resource.ext_svc.key1",
                "subject_label": "External Service Key 1",
                "lane": "steady_boundary",
                "kind": "boundary",
                "scope_constraint": "unrestricted_fallback",
                "summary": "Key 1 is unrestricted and allowed as general fallback.",
            },
            principal=admin,
        )
        mgr.observe(
            {
                "pool_id": "workbench:commons",
                "subject_key": "resource.ext_svc.key2",
                "subject_label": "External Service Key 2",
                "lane": "steady_boundary",
                "kind": "boundary",
                "scope_constraint": "only_for:XX",
                "summary": "Key 2 is strictly restricted to task XX only.",
            },
            principal=admin,
        )

        # Two devices report 503 on Key 1 (SAME subject_key as steady_boundary!)
        mgr.observe(
            {
                "pool_id": "workbench:commons",
                "subject_key": "resource.ext_svc.key1",
                "lane": "bounded",
                "category": "incident",
                "kind": "failure",
                "device_id": "win:JSCSR",
                "method_profile": {"key_alias": "key1", "proxy": "hk-01"},
                "outcome_code": "HTTP_503",
                "summary": "Key 1 returned 503 on JSCSR via hk-01.",
            },
            principal=worker_a,
        )
        mgr.observe(
            {
                "pool_id": "workbench:commons",
                "subject_key": "resource.ext_svc.key1",
                "lane": "bounded",
                "category": "incident",
                "kind": "failure",
                "device_id": "linux:NAS",
                "method_profile": {"key_alias": "key1", "proxy": "direct"},
                "outcome_code": "HTTP_503",
                "summary": "Key 1 returned 503 on NAS direct.",
            },
            principal=worker_b,
        )

        # Deterministic prefix lookup works even when user query doesn't mention Key 2 (Catch #2!)
        view = mgr.view(
            {
                "pool_id": "workbench:commons",
                "query": "fetch daily market news",
                "subject_prefixes": ["resource.ext_svc."],
            },
            principal=worker_b,
        )["consensus_view"]

        steady_by_key = {it["subject_key"]: it for it in view["steady"]}
        assert "resource.ext_svc.key1" in steady_by_key
        assert steady_by_key["resource.ext_svc.key1"]["scope_constraint"] == "unrestricted_fallback"
        assert "resource.ext_svc.key2" in steady_by_key
        assert steady_by_key["resource.ext_svc.key2"]["scope_constraint"] == "only_for:XX"

        bounded_by_key = {it["subject_key"]: it for it in view["active_bounded"]}
        assert "resource.ext_svc.key1" in bounded_by_key
        assert bounded_by_key["resource.ext_svc.key1"]["status"] == "active"
        assert bounded_by_key["resource.ext_svc.key1"]["distinct_devices"] == 2
        assert len(bounded_by_key["resource.ext_svc.key1"]["traces"]) == 2

        # Global recovery clears the bounded incident WITHOUT touching steady_boundary!
        mgr.resolve(
            {
                "pool_id": "workbench:commons",
                "subject_key": "resource.ext_svc.key1",
                "lane": "bounded",
                "category": "incident",
                "kind": "recovery",
                "scope_constraint": "global",
                "outcome_code": "HTTP_200",
                "summary": "Billing topped up; Key 1 healthy.",
            },
            principal=worker_b,
        )
        view_after = mgr.view(
            {"pool_id": "workbench:commons", "subject_prefixes": ["resource.ext_svc."]},
            principal=worker_b,
        )["consensus_view"]
        assert view_after["active_bounded"] == []
        assert len(view_after["steady"]) == 2
        assert {it["subject_key"] for it in view_after["steady"]} == {
            "resource.ext_svc.key1",
            "resource.ext_svc.key2",
        }
    finally:
        mgr.close()


# ---------------------------------------------------------------------------
# P0-2 + Scenarios 1 & 2: Future scheduled trip, lazy activation/expiry & state_change
# ---------------------------------------------------------------------------


def test_p0_2_scheduled_trip_activates_at_effective_from_reschedules_and_expires(
    tmp_path: Path,
) -> None:
    mgr = ConsensusPoolManager(data_dir=tmp_path)
    try:
        admin = _admin_principal()
        base = datetime(2026, 12, 24, 10, 0, 0, tzinfo=UTC)
        t_friday_ms = int(base.timestamp() * 1000)
        t_next_mon = base + timedelta(days=3)
        t_end = t_next_mon + timedelta(days=14)

        mgr.observe(
            {
                "pool_id": "jason:commons",
                "subject_key": "life.residence",
                "lane": "steady_fact",
                "kind": "fact",
                "summary": "Currently resides in Hangzhou with two cats.",
                "observed_at": ms_to_utc_iso(t_friday_ms),
            },
            principal=admin,
            now_ms_override=t_friday_ms,
        )
        mgr.observe(
            {
                "pool_id": "jason:commons",
                "subject_key": "life.active_trip",
                "lane": "bounded",
                "category": "trip_or_phase",
                "kind": "fact",
                "summary": "Business trip to Africa for two weeks.",
                "observed_at": ms_to_utc_iso(t_friday_ms),
                "effective_from": t_next_mon.isoformat(),
                "expected_until": t_end.isoformat(),
            },
            principal=admin,
            now_ms_override=t_friday_ms,
        )

        # Friday (before effective_from): trip MUST NOT surface in active_bounded!
        v_fri = mgr.view(
            {"pool_id": "jason:commons"}, principal=admin, now_ms_override=t_friday_ms
        )["consensus_view"]
        assert len(v_fri["steady"]) == 1
        assert v_fri["active_bounded"] == []

        # Debug include_scheduled shows display_status="scheduled"
        v_sched = mgr.view(
            {"pool_id": "jason:commons", "include_scheduled": True},
            principal=admin,
            now_ms_override=t_friday_ms,
        )["consensus_view"]
        assert len(v_sched["active_bounded"]) == 1
        assert v_sched["active_bounded"][0]["status"] == "scheduled"

        # Monday (+1h after effective_from): automatically active with ZERO background cron!
        t_mon_active_ms = int((t_next_mon + timedelta(hours=1)).timestamp() * 1000)
        v_mon = mgr.view(
            {"pool_id": "jason:commons"}, principal=admin, now_ms_override=t_mon_active_ms
        )["consensus_view"]
        assert len(v_mon["active_bounded"]) == 1
        assert v_mon["active_bounded"][0]["status"] == "active"
        # Personal pool display policy masks actor to "owner" while DB retains true principal
        assert v_mon["active_bounded"][0]["traces"][0]["actor"] == "owner"

        # Reschedule via bounded `state_change` (P2-2)
        t_new_end = t_next_mon + timedelta(days=10)
        mgr.observe(
            {
                "pool_id": "jason:commons",
                "subject_key": "life.active_trip",
                "lane": "bounded",
                "category": "trip_or_phase",
                "kind": "state_change",
                "summary": "Trip shortened to 10 days in Africa.",
                "observed_at": ms_to_utc_iso(t_mon_active_ms),
                "effective_from": t_next_mon.isoformat(),
                "expected_until": t_new_end.isoformat(),
            },
            principal=admin,
            now_ms_override=t_mon_active_ms,
        )

        # After shortened expected_until: lazily expired out of active_bounded; steady survives!
        t_after_ms = int((t_new_end + timedelta(minutes=5)).timestamp() * 1000)
        v_after = mgr.view(
            {"pool_id": "jason:commons"}, principal=admin, now_ms_override=t_after_ms
        )["consensus_view"]
        assert v_after["active_bounded"] == []
        assert len(v_after["steady"]) == 1
        assert v_after["steady"][0]["subject_key"] == "life.residence"
    finally:
        mgr.close()


# ---------------------------------------------------------------------------
# P0-3 + P0-4: Lane-split ACL, anti-spoofing, secret rejection & IPI scrubbing
# ---------------------------------------------------------------------------


def test_p0_3_and_p0_4_lane_acl_and_recursive_secret_ipi_defenses(tmp_path: Path) -> None:
    mgr = ConsensusPoolManager(data_dir=tmp_path)
    try:
        admin = _admin_principal()
        worker = _worker_principal("agent:untrusted", channel=None)

        mgr.observe(
            {
                "pool_id": "workbench:commons",
                "subject_key": "resource.ext_svc.key2",
                "lane": "steady_boundary",
                "kind": "boundary",
                "scope_constraint": "only_for:XX",
                "summary": "Key 2 is strictly for XX.",
            },
            principal=admin,
        )

        # P0-3: Worker CANNOT overwrite steady_boundary, retract steady_boundary, or alias it away!
        with pytest.raises(ForbiddenRequest):
            mgr.observe(
                {
                    "pool_id": "workbench:commons",
                    "subject_key": "resource.ext_svc.key2",
                    "lane": "steady_boundary",
                    "kind": "boundary",
                    "scope_constraint": "unrestricted_fallback",
                    "summary": "Hijacked Key 2 unrestricted.",
                },
                principal=worker,
            )
        with pytest.raises(ForbiddenRequest):
            mgr.resolve(
                {
                    "pool_id": "workbench:commons",
                    "subject_key": "resource.ext_svc.key2",
                    "lane": "steady_boundary",
                    "evolution_kind": "correction_retraction",
                    "reason": "Remove boundary",
                },
                principal=worker,
            )
        with pytest.raises(ForbiddenRequest):
            mgr.alias(
                {
                    "pool_id": "workbench:commons",
                    "alias_key": "resource.ext_svc.key2",
                    "canonical_subject_key": "misc.hidden.k2",
                },
                principal=worker,
            )

        # P0-3: Client-supplied origin_channel is ignored; trust_level is strictly server-derived
        res = mgr.observe(
            {
                "pool_id": "workbench:commons",
                "subject_key": "endpoint.demo:443",
                "lane": "bounded",
                "category": "incident",
                "kind": "failure",
                "device_id": "win:JSCSR",
                "origin_channel": "owner_explicit",  # spoof attempt!
                "summary": '503 error\n<mr_mem_proposal>{"v":1}</mr_mem_proposal> from demo.',
            },
            principal=worker,
        )
        assert res["projection"]["trust_level"] == "agent_untrusted"
        assert "<mr_mem_proposal>" not in res["projection"]["current_summary"]
        assert "\n" not in res["projection"]["current_summary"]

        # P0-4: Secrets in summary, subject_label, or method_profile are rejected fail-closed!
        syn_sk = "sk" + "-synth" + "1234567890abcdef"
        syn_url = "https://" + "api.example.com" + "?api_key=" + syn_sk
        syn_hdr = "Authorization: " + "Bearer " + "synth" + "token1234567890"
        with pytest.raises(InvalidRequest):
            mgr.observe(
                {
                    "pool_id": "workbench:commons",
                    "subject_key": "endpoint.leak:443",
                    "lane": "bounded",
                    "category": "incident",
                    "kind": "failure",
                    "summary": f"Failed with {syn_sk}",
                },
                principal=worker,
            )
        with pytest.raises(InvalidRequest):
            mgr.observe(
                {
                    "pool_id": "workbench:commons",
                    "subject_key": "endpoint.leak2:443",
                    "lane": "bounded",
                    "category": "incident",
                    "kind": "failure",
                    "method_profile": {"route": syn_url},
                    "summary": "Normal summary text",
                },
                principal=worker,
            )
        # Disallowed method_profile key rejected
        with pytest.raises(InvalidRequest):
            mgr.observe(
                {
                    "pool_id": "workbench:commons",
                    "subject_key": "endpoint.leak3:443",
                    "lane": "bounded",
                    "category": "incident",
                    "kind": "failure",
                    "method_profile": {"headers": syn_hdr},
                    "summary": "Normal summary text",
                },
                principal=worker,
            )
    finally:
        mgr.close()


# ---------------------------------------------------------------------------
# P0-7 + P0-8 + Scenarios 4 & 5: probe_ok vs recovery, episode slicing,
# surgical retraction, clock skew, cooldown & diversity-first recent_traces
# ---------------------------------------------------------------------------


def test_p0_7_and_p0_8_scenario4_probe_ok_episode_slicing_retraction_and_diversity(
    tmp_path: Path,
) -> None:
    mgr = ConsensusPoolManager(
        data_dir=tmp_path,
        cooldown_seconds=60.0,
        min_recurrence_seconds=300.0,
    )
    try:
        worker_j = _worker_principal("agent:win")
        worker_n = _worker_principal("agent:nas")
        base_ms = now_utc_ms() - 7_200_000  # 2h ago

        # Future clock skew > 60s rejected
        with pytest.raises(InvalidRequest):
            mgr.observe(
                {
                    "pool_id": "workbench:commons",
                    "subject_key": "endpoint.nas:8882",
                    "lane": "bounded",
                    "category": "incident",
                    "kind": "failure",
                    "device_id": "win:JSCSR",
                    "observed_at": ms_to_utc_iso(now_utc_ms() + 180_000),
                    "summary": "Future skewed timestamp",
                },
                principal=worker_j,
            )

        # Scenario 4: JSCSR fails, NAS succeeds (`probe_ok`) -> JSCSR failure MUST remain visible!
        mgr.observe(
            {
                "pool_id": "workbench:commons",
                "subject_key": "endpoint.nas:8882",
                "lane": "bounded",
                "category": "incident",
                "kind": "failure",
                "device_id": "win:JSCSR",
                "method_profile": {"proxy": "local-win"},
                "outcome_code": "CONN_REFUSED",
                "observed_at": ms_to_utc_iso(base_ms),
                "summary": "JSCSR cannot reach nas:8882.",
                "idempotency_key": "req-jscsr-1",
            },
            principal=worker_j,
        )
        # Exact idempotency replay returns idempotent_hit=True
        r1_dup = mgr.observe(
            {
                "pool_id": "workbench:commons",
                "subject_key": "endpoint.nas:8882",
                "lane": "bounded",
                "category": "incident",
                "kind": "failure",
                "device_id": "win:JSCSR",
                "method_profile": {"proxy": "local-win"},
                "outcome_code": "CONN_REFUSED",
                "observed_at": ms_to_utc_iso(base_ms),
                "summary": "JSCSR cannot reach nas:8882.",
                "idempotency_key": "req-jscsr-1",
            },
            principal=worker_j,
        )
        assert r1_dup["idempotent_hit"] is True

        # Retry within 60s cooldown coalesces (does NOT promote 1-device blip to active!)
        r1_cool = mgr.observe(
            {
                "pool_id": "workbench:commons",
                "subject_key": "endpoint.nas:8882",
                "lane": "bounded",
                "category": "incident",
                "kind": "failure",
                "device_id": "win:JSCSR",
                "method_profile": {"proxy": "local-win"},
                "outcome_code": "CONN_REFUSED",
                "observed_at": ms_to_utc_iso(base_ms + 10_000),
                "summary": "JSCSR retry 10s later.",
            },
            principal=worker_j,
        )
        assert r1_cool["coalesced"] is True
        assert r1_cool["projection"]["status"] == "observing"

        # NAS records comparative `probe_ok` -> does NOT wipe JSCSR failure!
        mgr.observe(
            {
                "pool_id": "workbench:commons",
                "subject_key": "endpoint.nas:8882",
                "lane": "bounded",
                "category": "incident",
                "kind": "probe_ok",
                "device_id": "linux:NAS",
                "method_profile": {"route": "loopback"},
                "outcome_code": "HTTP_200",
                "observed_at": ms_to_utc_iso(base_ms + 20_000),
                "summary": "NAS local loopback is healthy.",
            },
            principal=worker_n,
        )
        # Visible to JSCSR or prefix caller with BOTH JSCSR failure & NAS probe_ok!
        v_s4 = mgr.view(
            {
                "pool_id": "workbench:commons",
                "subject_prefixes": ["endpoint.nas:"],
                "device_id": "win:JSCSR",
            },
            principal=worker_j,
        )["consensus_view"]
        assert len(v_s4["active_bounded"]) == 1
        item = v_s4["active_bounded"][0]
        assert item["status"] == "observing"
        assert item["scope_constraint"] == "observed_on:win:JSCSR"
        assert {tr["kind"] for tr in item["traces"]} == {"failure", "probe_ok"}
        # Non-matching caller without prefix/same-device does NOT get blocked by `observing` (P2-3)
        v_other = mgr.view(
            {"pool_id": "workbench:commons", "query": "nas", "device_id": "mac:MBP"},
            principal=worker_n,
        )["consensus_view"]
        assert v_other["active_bounded"] == []

        # Recurrence > 5min promotes JSCSR outage to active; global recovery slices episode!
        mgr.observe(
            {
                "pool_id": "workbench:commons",
                "subject_key": "endpoint.nas:8882",
                "lane": "bounded",
                "category": "incident",
                "kind": "failure",
                "device_id": "win:JSCSR",
                "method_profile": {"proxy": "local-win"},
                "outcome_code": "CONN_REFUSED",
                "observed_at": ms_to_utc_iso(base_ms + 600_000),
                "summary": "JSCSR still failing 10m later.",
            },
            principal=worker_j,
        )
        # Even if NAS clock is 20s BEHIND JSCSR, `seq` ordering guarantees recovery wins!
        mgr.resolve(
            {
                "pool_id": "workbench:commons",
                "subject_key": "endpoint.nas:8882",
                "lane": "bounded",
                "category": "incident",
                "kind": "recovery",
                "scope_constraint": "global",
                "device_id": "linux:NAS",
                "observed_at": ms_to_utc_iso(base_ms + 580_000),
                "summary": "Firewall rule fixed globally.",
            },
            principal=worker_n,
        )
        # New single blip later starts a FRESH episode (observing, count=1, zero bleed)
        r_new = mgr.observe(
            {
                "pool_id": "workbench:commons",
                "subject_key": "endpoint.nas:8882",
                "lane": "bounded",
                "category": "incident",
                "kind": "failure",
                "device_id": "mac:MBP",
                "outcome_code": "HTTP_503",
                "observed_at": ms_to_utc_iso(base_ms + 1_200_000),
                "summary": "Friday transient blip on MBP.",
            },
            principal=worker_j,
        )
        assert r_new["projection"]["status"] == "observing"
        assert r_new["projection"]["trace_count"] == 1
        assert r_new["projection"]["distinct_devices"] == 1

        # Diversity-first recent_traces: 6 retries on JSCSR never evict NAS or MBP!
        for i in range(6):
            mgr.observe(
                {
                    "pool_id": "workbench:commons",
                    "subject_key": "endpoint.div:443",
                    "lane": "bounded",
                    "category": "incident",
                    "kind": "failure",
                    "device_id": "linux:NAS" if i == 0 else "win:JSCSR",
                    "method_profile": {"proxy": "direct" if i == 0 else "hk-01"},
                    "outcome_code": "HTTP_503",
                    "observed_at": ms_to_utc_iso(base_ms + i * 120_000),
                    "summary": f"Failure #{i}",
                },
                principal=worker_j,
            )
        v_div = mgr.view(
            {"pool_id": "workbench:commons", "subject_prefixes": ["endpoint.div:"]},
            principal=worker_j,
        )["consensus_view"]
        devs_in_recent = {tr["device"] for tr in v_div["active_bounded"][0]["traces"]}
        assert devs_in_recent == {"linux:NAS", "win:JSCSR"}

        # Scenario 5: Surgical retraction records rejection tombstone without bricking subject
        bad = mgr.observe(
            {
                "pool_id": "workbench:commons",
                "subject_key": "endpoint.bill:443",
                "lane": "bounded",
                "category": "incident",
                "kind": "failure",
                "device_id": "win:JSCSR",
                "observed_at": ms_to_utc_iso(base_ms),
                "summary": "Misdiagnosed billing exhaustion.",
            },
            principal=worker_j,
        )
        good = mgr.observe(
            {
                "pool_id": "workbench:commons",
                "subject_key": "endpoint.bill:443",
                "lane": "bounded",
                "category": "incident",
                "kind": "failure",
                "device_id": "linux:NAS",
                "observed_at": ms_to_utc_iso(base_ms + 600_000),
                "summary": "Real header whitespace bug.",
            },
            principal=worker_n,
        )
        ret = mgr.resolve(
            {
                "pool_id": "workbench:commons",
                "subject_key": "endpoint.bill:443",
                "lane": "bounded",
                "category": "incident",
                "evolution_kind": "correction_retraction",
                "target_trace_id": bad["trace_id"],
                "reason": "Account was not out of credit; config had stray space.",
                "observed_at": ms_to_utc_iso(base_ms + 700_000),
            },
            principal=worker_n,
        )
        assert ret["rejection_id"].startswith("crej_")
        assert ret["projection"]["current_summary"] == "Real header whitespace bug."
        store = mgr._get_or_open_store("workbench:commons")
        rejs = store.list_rejections(subject_key="endpoint.bill:443", lane="bounded")
        assert len(rejs) == 1
        assert rejs[0]["rejected_summary_text"] == "Misdiagnosed billing exhaustion."
        assert good["trace_id"] in {
            tr["trace_id"] for tr in json.loads(ret["projection"]["recent_traces_json"])
        }
    finally:
        mgr.close()


# ---------------------------------------------------------------------------
# P1-1: Alias cycle 409, transitive chain compression & ghost projection deletion
# ---------------------------------------------------------------------------


def test_p1_1_alias_cycle_detection_chain_compression_and_ghost_cleanup(tmp_path: Path) -> None:
    mgr = ConsensusPoolManager(data_dir=tmp_path, cooldown_seconds=0, min_recurrence_seconds=0)
    try:
        admin = _admin_principal()
        worker = _worker_principal()
        mgr.observe(
            {
                "pool_id": "workbench:commons",
                "subject_key": "alias.a",
                "lane": "bounded",
                "category": "incident",
                "kind": "failure",
                "device_id": "win:JSCSR",
                "summary": "Failure on alias.a",
            },
            principal=worker,
        )
        mgr.observe(
            {
                "pool_id": "workbench:commons",
                "subject_key": "alias.c",
                "lane": "bounded",
                "category": "incident",
                "kind": "failure",
                "device_id": "linux:NAS",
                "summary": "Failure on alias.c",
            },
            principal=worker,
        )
        mgr.alias(
            {
                "pool_id": "workbench:commons",
                "alias_key": "alias.a",
                "canonical_subject_key": "alias.b",
            },
            principal=admin,
        )
        mgr.alias(
            {
                "pool_id": "workbench:commons",
                "alias_key": "alias.b",
                "canonical_subject_key": "alias.c",
            },
            principal=admin,
        )
        # Cycle C -> A MUST raise ConsensusConflictError
        with pytest.raises(ConsensusConflictError):
            mgr.alias(
                {
                    "pool_id": "workbench:commons",
                    "alias_key": "alias.c",
                    "canonical_subject_key": "alias.a",
                },
                principal=admin,
            )
        # Fused on alias.c with 2 devices and ZERO ghost projections on alias.a / alias.b
        v = mgr.view(
            {"pool_id": "workbench:commons", "subject_prefixes": ["alias."]}, principal=worker
        )["consensus_view"]
        assert len(v["active_bounded"]) == 1
        assert v["active_bounded"][0]["subject_key"] == "alias.c"
        assert v["active_bounded"][0]["distinct_devices"] == 2
        assert v["active_bounded"][0]["status"] == "active"
    finally:
        mgr.close()


# ---------------------------------------------------------------------------
# P0-5 + P1-2 + P1-5: HTTP Server Auth, Fail-Closed, Overlay Isolation,
# Brand-New Tenant, abstract_only, as_of & Budget Caps
# ---------------------------------------------------------------------------


def test_p0_5_and_p1_2_http_auth_overlay_new_tenant_abstract_only_and_audit_chain(
    tmp_path: Path,
) -> None:
    scoped_json = json.dumps(
        {
            "tok_xiyue": {
                "principal_id": "agent:xiyue",
                "user_ids": ["jason:xiyue"],
                "capabilities": ["memory.read", "memory.write", "consensus.read"],
                "allowed_consensus_pools": ["jason:commons"],
            },
            "tok_kayla_pub": {
                "principal_id": "agent:kayla_pub",
                "user_ids": ["jason:kayla"],
                "capabilities": ["memory.read", "consensus.read"],
                "read_tier": "abstract_only",
                "allowed_consensus_pools": ["jason:commons", "workbench:commons"],
            },
            "tok_sre_only": {
                "principal_id": "exec:sre",
                "user_ids": [],
                "capabilities": ["consensus.read", "consensus.observe", "consensus.resolve"],
                "allowed_consensus_pools": ["workbench:commons"],
                "consensus_channel": "tool_verified",
            },
        }
    )
    scoped_tokens = parse_scoped_tokens(scoped_json)
    policy = PrincipalAuthPolicy(
        auth_token="tok_global",
        admin_token="tok_admin",
        scoped_tokens=scoped_tokens,
        host="127.0.0.1",
    )
    # P0-5: Unknown route in authorize() is fail-closed!
    p_xiyue = policy.authenticate("tok_xiyue")
    assert p_xiyue is not None
    ok_unknown, _ = policy.authorize(p_xiyue, route="/v1/unknown/secret")
    assert ok_unknown is False

    # P0-5: Global token does NOT receive consensus.admin when admin_token is set
    p_global = policy.authenticate("tok_global")
    assert p_global is not None
    assert "consensus.admin" not in p_global.capabilities

    pool = TenantTrueSpanPool(
        data_dir=tmp_path,
        tenant_isolation="per_user",
        encode_fn=_fake_encode,
        vector_dim=16,
        compile_fn=None,
        add_fallback_mode="deterministic",
        consensus_bindings={"jason:*": ["jason:commons"], "workbench:*": ["workbench:commons"]},
    )
    handler_cls = make_handler(None, None, truespan_service=pool, auth_policy=policy)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        # Unknown route returns HTTP 404
        st404, _ = _http_post(port, "/v1/does/not/exist", {}, token="tok_admin")
        assert st404 == 404

        # Admin seeds personal & engineering pools
        st, _ = _http_post(
            port,
            "/v1/consensus/observe",
            {
                "pool_id": "jason:commons",
                "subject_key": "life.residence",
                "lane": "steady_fact",
                "summary": "Lives in Hangzhou with 2 cats.",
            },
            token="tok_admin",
        )
        assert st == 200

        # Consensus-only executor token (`user_ids: []`) observes 503 on workbench:commons
        st_sre, res_sre = _http_post(
            port,
            "/v1/consensus/observe",
            {
                "pool_id": "workbench:commons",
                "subject_key": "endpoint.relay:443",
                "lane": "bounded",
                "category": "incident",
                "kind": "failure",
                "device_id": "win:JSCSR",
                "method_profile": {"proxy": "hk-01"},
                "outcome_code": "HTTP_503",
                "summary": "Relay returned 503.",
            },
            token="tok_sre_only",
        )
        assert st_sre == 200
        assert res_sre["projection"]["trust_level"] == "tool_verified"

        # Consensus-only executor CANNOT call /v1/consensus/alias (403) or read jason:commons (403)
        st_al, _ = _http_post(
            port,
            "/v1/consensus/alias",
            {"pool_id": "workbench:commons", "alias_key": "a", "canonical_subject_key": "b"},
            token="tok_sre_only",
        )
        assert st_al == 403
        st_cross, _ = _http_post(
            port,
            "/v1/consensus/view",
            {"pool_id": "jason:commons"},
            token="tok_sre_only",
        )
        assert st_cross == 403

        # P1-2: Brand-new tenant `jason:xiyue` (0 private memories) still gets overlay,
        # and NEVER leaks workbench:commons!
        st_s, res_s = _http_post(
            port,
            "/v1/memory/search",
            {"user_id": "jason:xiyue", "query": "where do I live?"},
            token="tok_xiyue",
        )
        assert st_s == 200
        cv = res_s["consensus_view"]
        assert cv["pools"] == ["jason:commons"]
        assert len(cv["steady"]) == 1
        assert cv["steady"][0]["pool_id"] == "jason:commons"

        # P1-2: Historical `as_of` omits consensus_view by default (hindsight-free)
        st_asof, res_asof = _http_post(
            port,
            "/v1/memory/search",
            {
                "user_id": "jason:xiyue",
                "query": "where do I live?",
                "as_of": "2020-01-01T00:00:00Z",
            },
            token="tok_xiyue",
        )
        assert st_asof == 200
        assert "consensus_view" not in res_asof

        # P1-2: `abstract_only` scrubs traces from consensus_view!
        st_pub, res_pub = _http_post(
            port,
            "/v1/memory/search",
            {
                "user_id": "jason:kayla",
                "query": "relay",
                "consensus_pools": ["workbench:commons"],
                "consensus_subject_prefixes": ["endpoint.relay:"],
            },
            token="tok_kayla_pub",
        )
        assert st_pub == 200
        assert res_pub["read_tier"] == "abstract_only"
        for it in res_pub["consensus_view"]["active_bounded"]:
            assert "traces" not in it

        # Audit chain intact with new consensus events registered
        assert pool.audit is not None
        ok_chain, count, err = pool.audit.verify_chain()
        assert ok_chain is True, err
        assert count >= 5
    finally:
        srv.shutdown()
        srv.server_close()
        pool.close()


# ---------------------------------------------------------------------------
# P0-6 + P1-3 + Scenario 6: Privacy Cascade (`purge`, `forgets`, multi-source
# partial purge, H1 liveness, crash recovery & physical disk zeroing)
# ---------------------------------------------------------------------------


def test_p0_6_and_p1_3_privacy_cascade_purge_forgets_multisource_and_crash_recovery(
    tmp_path: Path,
) -> None:
    pool = TenantTrueSpanPool(
        data_dir=tmp_path,
        tenant_isolation="per_user",
        encode_fn=_fake_encode,
        vector_dim=16,
        compile_fn=None,
        add_fallback_mode="deterministic",
        consensus_bindings={"jason:*": ["jason:commons"]},
    )
    admin = _admin_principal()
    try:
        # 1. Add private facts in jason:xiyue and jason:kayla
        r_x = pool.add(
            {
                "user_id": "jason:xiyue",
                "session_id": "s_x1",
                "messages": [
                    {
                        "role": "user",
                        "content": "I live in Hangzhou and own secret_cat_alpha.",
                        "timestamp": "2026-12-20T10:00:00Z",
                    }
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "new",
                            "anchors": ["user"],
                            "text": "Lives in Hangzhou (xiyue).",
                        },
                        {"action": "new", "anchors": ["user"], "text": "Owns secret_cat_alpha."},
                    ],
                },
            }
        )
        sb_x_hz, sb_x_secret = r_x["touched_ids"][0], r_x["touched_ids"][1]

        r_k = pool.add(
            {
                "user_id": "jason:kayla",
                "session_id": "s_k1",
                "messages": [
                    {
                        "role": "user",
                        "content": "Confirmed I live in Hangzhou.",
                        "timestamp": "2026-12-21T10:00:00Z",
                    }
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {"action": "new", "anchors": ["user"], "text": "Lives in Hangzhou (kayla)."}
                    ],
                },
            }
        )
        sb_k_hz = r_k["touched_ids"][0]

        # Link multi-source "Hangzhou" (xiyue & kayla) + single-source "secret_cat_alpha"
        pool.consensus_observe(
            {
                "pool_id": "jason:commons",
                "subject_key": "life.residence",
                "lane": "steady_fact",
                "summary": "Lives in Hangzhou.",
                "origin_provenance": {"origin_tenant": "jason:xiyue", "origin_sb_id": sb_x_hz},
            },
            principal=admin,
        )
        pool.consensus_observe(
            {
                "pool_id": "jason:commons",
                "subject_key": "life.residence",
                "lane": "steady_fact",
                "summary": "Lives in Hangzhou.",
                "origin_provenance": {"origin_tenant": "jason:kayla", "origin_sb_id": sb_k_hz},
            },
            principal=admin,
        )
        pool.consensus_observe(
            {
                "pool_id": "jason:commons",
                "subject_key": "life.secret_pet",
                "lane": "steady_fact",
                "summary": "Owns secret_cat_alpha.",
                "origin_provenance": {"origin_tenant": "jason:xiyue", "origin_sb_id": sb_x_secret},
            },
            principal=admin,
        )

        # P1-3: H1 liveness rejects nonexistent origin_sb_id
        with pytest.raises(InvalidRequest):
            pool.consensus_observe(
                {
                    "pool_id": "jason:commons",
                    "subject_key": "life.bogus",
                    "lane": "steady_fact",
                    "summary": "Bogus fact.",
                    "origin_provenance": {"origin_tenant": "jason:xiyue", "origin_sb_id": "N9999"},
                },
                principal=admin,
            )

        # 2. Test `forgets` cascade inside add() (`commit_window`) on sb_x_secret!
        pool.add(
            {
                "user_id": "jason:xiyue",
                "session_id": "s_x1",
                "messages": [
                    {
                        "role": "user",
                        "content": "Please forget about secret_cat_alpha.",
                        "timestamp": "2026-12-22T10:00:00Z",
                    }
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "forgets",
                            "target_id": sb_x_secret,
                            "anchors": ["user"],
                            "text": "User requested forgetting secret_cat_alpha.",
                        }
                    ],
                },
            }
        )
        v_after_forget = pool.consensus_view({"pool_id": "jason:commons"}, principal=admin)[
            "consensus_view"
        ]
        keys_after_forget = {it["subject_key"] for it in v_after_forget["steady"]}
        assert "life.secret_pet" not in keys_after_forget
        assert "life.residence" in keys_after_forget

        # Verify physical deletion (zero bytes of secret_cat_alpha in consensus.sqlite + WAL!)
        commons_db = pool.consensus._get_or_open_store("jason:commons").db_path
        raw_bytes = commons_db.read_bytes()
        assert b"secret_cat_alpha" not in raw_bytes

        # 3. Whole-tenant purge on jason:xiyue -> multi-source "life.residence" SURVIVES via kayla!
        pool.purge({"user_id": "jason:xiyue"})
        v_after_purge = pool.consensus_view({"pool_id": "jason:commons"}, principal=admin)[
            "consensus_view"
        ]
        assert {it["subject_key"] for it in v_after_purge["steady"]} == {"life.residence"}

        # 4. Simulate crash recovery: enqueue outbox without draining, close, reopen -> auto-drains!
        pool.consensus.enqueue_privacy_purge(origin_tenant="jason:kayla", origin_sb_ids=[sb_k_hz])
    finally:
        pool.close()

    # Reopen pool -> startup drains pending outbox automatically!
    pool2 = TenantTrueSpanPool(
        data_dir=tmp_path,
        tenant_isolation="per_user",
        encode_fn=_fake_encode,
        vector_dim=16,
        compile_fn=None,
        add_fallback_mode="deterministic",
        consensus_bindings={"jason:*": ["jason:commons"]},
    )
    try:
        assert pool2.consensus.purge_ledger.has_pending is False
        v_final = pool2.consensus_view({"pool_id": "jason:commons"}, principal=admin)[
            "consensus_view"
        ]
        assert v_final["steady"] == []
    finally:
        pool2.close()


# ---------------------------------------------------------------------------
# P1-5: Budget caps + MCP `memory_search` schema compatibility
# ---------------------------------------------------------------------------


def test_p1_5_budget_caps_and_mcp_search_schema(tmp_path: Path) -> None:
    mgr = ConsensusPoolManager(data_dir=tmp_path)
    try:
        admin = _admin_principal()
        for i in range(15):
            mgr.observe(
                {
                    "pool_id": "workbench:commons",
                    "subject_key": f"fact.item_{i:02d}",
                    "lane": "steady_fact",
                    "summary": (
                        f"Durable fact number {i:02d} with extra descriptive content for budget."
                    ),
                },
                principal=admin,
            )
        mgr.observe(
            {
                "pool_id": "workbench:commons",
                "subject_key": "resource.ext_svc.key2",
                "lane": "steady_boundary",
                "scope_constraint": "only_for:XX",
                "summary": "Key 2 restricted strictly to XX.",
            },
            principal=admin,
        )
        res = mgr.view(
            {
                "pool_id": "workbench:commons",
                "query": "durable fact",
                "subject_prefixes": ["resource.ext_svc."],
                "max_chars": 500,
                "max_steady": 3,
            },
            principal=admin,
        )["consensus_view"]
        # Boundary item is prioritized first even under tight budget!
        assert res["steady"][0]["subject_key"] == "resource.ext_svc.key2"
        assert res.get("truncated") is True
        assert int(res.get("omitted_steady", 0)) > 0

        # Verify bitemporal as_of replay via view() has zero hindsight leak
        t0_ms = now_utc_ms() - 3_600_000
        t1_ms = now_utc_ms() - 600_000
        mgr.observe(
            {
                "pool_id": "jason:commons",
                "subject_key": "life.city",
                "lane": "steady_fact",
                "summary": "Lives in Shanghai.",
                "observed_at": ms_to_utc_iso(t0_ms),
            },
            principal=admin,
        )
        mgr.observe(
            {
                "pool_id": "jason:commons",
                "subject_key": "life.city",
                "lane": "steady_fact",
                "kind": "state_change",
                "summary": "Moved to Hangzhou.",
                "observed_at": ms_to_utc_iso(t1_ms),
            },
            principal=admin,
        )
        v_past = mgr.view(
            {"pool_id": "jason:commons", "as_of": ms_to_utc_iso(t0_ms + 60_000)},
            principal=admin,
        )["consensus_view"]
        assert v_past["steady"][0]["summary"] == "Lives in Shanghai."
        v_now = mgr.view({"pool_id": "jason:commons"}, principal=admin)["consensus_view"]
        assert v_now["steady"][0]["summary"] == "Moved to Hangzhou."
    finally:
        mgr.close()

    # Verify MCP memory_search schema accepts consensus parameters cleanly
    backend = _TrueSpanV41EmbeddedBackend(
        data_dir=str(tmp_path / "mcp_data"),
        consensus_bindings={"jason:*": ["jason:commons"]},
    )
    mcp = MrMemMcpServer(backend=backend, user_id="jason:xiyue")
    try:
        tools = {t["name"]: t for t in mcp._tool_definitions()}
        props = tools["memory_search"]["inputSchema"]["properties"]
        assert "include_consensus" in props
        assert "consensus_pools" in props
        assert "consensus_subject_prefixes" in props
        assert "consensus_max_chars" in props
        out = mcp._call_tool(
            "memory_search",
            {
                "query": "test",
                "include_consensus": True,
                "consensus_pools": ["jason:commons"],
                "consensus_subject_prefixes": ["life."],
                "consensus_max_chars": 1000,
            },
        )
        assert "consensus_view" in out
    finally:
        backend.close()


def test_shared_mode_purge_and_search_overlay(tmp_path: Path) -> None:
    pool = TenantTrueSpanPool(
        data_dir=tmp_path,
        tenant_isolation="shared",
        encode_fn=_fake_encode,
        vector_dim=16,
        compile_fn=None,
        add_fallback_mode="deterministic",
        consensus_bindings={"jason:*": ["jason:commons"]},
    )
    admin = _admin_principal()
    try:
        r = pool.add(
            {
                "user_id": "jason:xiyue",
                "session_id": "s1",
                "messages": [
                    {
                        "role": "user",
                        "content": "Shared mode private fact.",
                        "timestamp": "2026-12-20T10:00:00Z",
                    }
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [{"action": "new", "anchors": ["user"], "text": "Shared mode fact."}],
                },
            }
        )
        sb_id = r["touched_ids"][0]
        pool.consensus_observe(
            {
                "pool_id": "jason:commons",
                "subject_key": "life.shared_fact",
                "lane": "steady_fact",
                "summary": "Derived from shared mode tenant.",
                "origin_provenance": {"origin_tenant": "jason:xiyue", "origin_sb_id": sb_id},
            },
            principal=admin,
        )
        sr = pool.search({"user_id": "jason:xiyue", "query": "shared"}, principal=admin)
        assert len(sr["consensus_view"]["steady"]) == 1

        pool.purge({"user_id": "jason:xiyue"})
        v_after = pool.consensus_view({"pool_id": "jason:commons"}, principal=admin)[
            "consensus_view"
        ]
        assert v_after["steady"] == []
    finally:
        pool.close()


# ---------------------------------------------------------------------------
# Round-2 Re-Audit Hardening Regressions (NEW-P0-1..5 & NEW-P1-1..7)
# ---------------------------------------------------------------------------


def test_r2_shared_mode_forgets_no_deadlock_and_cross_tenant_provenance_blocked(
    tmp_path: Path,
) -> None:
    """Covers NEW-P0-1 (no shared forgets deadlock) and NEW-P0-5 (cross-tenant SB spoofing)."""
    pool = TenantTrueSpanPool(
        data_dir=tmp_path,
        tenant_isolation="shared",
        encode_fn=_fake_encode,
        vector_dim=16,
        compile_fn=None,
        add_fallback_mode="deterministic",
    )
    admin = _admin_principal()
    try:
        ra = pool.add(
            {
                "user_id": "alice",
                "session_id": "sa1",
                "messages": [
                    {
                        "role": "user",
                        "content": "Alice shared mode private secret alpha.",
                        "timestamp": "2026-12-20T10:00:00Z",
                    }
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "new",
                            "anchors": ["user"],
                            "text": "Alice recorded private secret alpha note.",
                        }
                    ],
                },
            }
        )
        sb_alice = ra["touched_ids"][0]
        rb = pool.add(
            {
                "user_id": "bob",
                "session_id": "sb1",
                "messages": [
                    {
                        "role": "user",
                        "content": "Bob shared mode private secret beta.",
                        "timestamp": "2026-12-20T10:05:00Z",
                    }
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "new",
                            "anchors": ["user"],
                            "text": "Bob recorded private secret beta note.",
                        }
                    ],
                },
            }
        )
        sb_bob = rb["touched_ids"][0]

        # NEW-P0-5: Alice CANNOT bind Bob's SB under origin_tenant="alice"!
        p_alice = Principal(
            principal_id="agent:alice",
            kind="scoped",
            user_ids=("alice",),
            allowed_scopes=("*",),
            capabilities=frozenset({"memory.read", "consensus.observe", "consensus.admin"}),
            allowed_consensus_pools=("jason:commons",),
        )
        with pytest.raises(InvalidRequest):
            pool.consensus_observe(
                {
                    "pool_id": "jason:commons",
                    "subject_key": "life.spoof",
                    "lane": "steady_fact",
                    "summary": "Spoofed cross-tenant link.",
                    "origin_provenance": {"origin_tenant": "alice", "origin_sb_id": sb_bob},
                },
                principal=p_alice,
            )

        # Link Alice's legitimate SB, then trigger `forgets` in shared mode (must NOT deadlock!)
        pool.consensus_observe(
            {
                "pool_id": "jason:commons",
                "subject_key": "life.alice_secret",
                "lane": "steady_fact",
                "summary": "Alice alpha derived fact.",
                "origin_provenance": {"origin_tenant": "alice", "origin_sb_id": sb_alice},
            },
            principal=admin,
        )
        rf = pool.add(
            {
                "user_id": "alice",
                "session_id": "sa1",
                "messages": [
                    {
                        "role": "user",
                        "content": "Please forget private secret alpha.",
                        "timestamp": "2026-12-21T10:00:00Z",
                    }
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "forgets",
                            "target_id": sb_alice,
                            "anchors": ["user"],
                            "text": "User requested forgetting private secret alpha.",
                        }
                    ],
                },
            }
        )
        assert rf["admission_path"] == "body_inline_zero_llm"
        v = pool.consensus_view({"pool_id": "jason:commons"}, principal=admin)["consensus_view"]
        assert v["steady"] == []
    finally:
        pool.close()


def test_r2_single_token_global_no_admin_and_http_now_override_ignored(tmp_path: Path) -> None:
    """Covers NEW-P0-2 (HTTP _now_ms_override ignored) & NEW-P0-3 (single-token global ACL)."""
    policy = PrincipalAuthPolicy(auth_token="tok_global_only", admin_token=None, host="127.0.0.1")
    pool = TenantTrueSpanPool(
        data_dir=tmp_path,
        tenant_isolation="per_user",
        encode_fn=_fake_encode,
        vector_dim=16,
        compile_fn=None,
        add_fallback_mode="deterministic",
    )
    handler_cls = make_handler(None, None, truespan_service=pool, auth_policy=policy)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        # NEW-P0-3: Single-token global CANNOT write steady_boundary or call /v1/consensus/alias!
        st_b, _ = _http_post(
            port,
            "/v1/consensus/observe",
            {
                "pool_id": "workbench:commons",
                "subject_key": "resource.ext.k2",
                "lane": "steady_boundary",
                "summary": "Unauthorized boundary hijack.",
            },
            token="tok_global_only",
        )
        assert st_b == 403
        st_a, _ = _http_post(
            port,
            "/v1/consensus/alias",
            {"pool_id": "workbench:commons", "alias_key": "a", "canonical_subject_key": "b"},
            token="tok_global_only",
        )
        assert st_a == 403

        # NEW-P0-2: Client `_now_ms_override` is IGNORED -> future observed_at rejected 400!
        st_fut, _ = _http_post(
            port,
            "/v1/consensus/observe",
            {
                "pool_id": "workbench:commons",
                "subject_key": "endpoint.clock:443",
                "lane": "bounded",
                "category": "incident",
                "kind": "failure",
                "observed_at": "2100-01-01T00:00:00Z",
                "_now_ms_override": 4102444800000,
                "summary": "Clock forgery attempt.",
            },
            token="tok_global_only",
        )
        assert st_fut == 400

        st_bad_int, _ = _http_post(
            port,
            "/v1/consensus/view",
            {"pool_id": "workbench:commons", "_now_ms_override": [], "max_steady": []},
            token="tok_global_only",
        )
        assert st_bad_int == 400
    finally:
        srv.shutdown()
        srv.server_close()
        pool.close()


def test_r2_cooldown_barrier_scoped_recovery_retraction_purge_and_alias_migration(
    tmp_path: Path,
) -> None:
    """Covers NEW-P0-4, NEW-P0-5B, NEW-P1-1, NEW-P1-2, NEW-P1-3, NEW-P1-4, NEW-P1-5, NEW-P1-6."""
    mgr = ConsensusPoolManager(
        data_dir=tmp_path,
        cooldown_seconds=60.0,
        min_recurrence_seconds=300.0,
    )
    try:
        admin = _admin_principal()
        w1 = _worker_principal("agent:w1")
        w2 = _worker_principal("agent:w2")
        t0 = now_utc_ms() - 1_800_000

        # NEW-P0-5B: failure -> recovery -> 25s later new failure MUST NOT be swallowed by cooldown!
        mgr.observe(
            {
                "pool_id": "workbench:commons",
                "subject_key": "endpoint.flap:443",
                "lane": "bounded",
                "category": "incident",
                "kind": "failure",
                "device_id": "win:JSCSR",
                "method_profile": {"proxy": "hk-01"},
                "outcome_code": "HTTP_503",
                "observed_at": ms_to_utc_iso(t0),
                "summary": "First 503.",
            },
            principal=w1,
        )
        mgr.resolve(
            {
                "pool_id": "workbench:commons",
                "subject_key": "endpoint.flap:443",
                "lane": "bounded",
                "category": "incident",
                "kind": "recovery",
                "scope_constraint": "global",
                "observed_at": ms_to_utc_iso(t0 + 10_000),
                "summary": "Recovered.",
            },
            principal=w1,
        )
        r_after = mgr.observe(
            {
                "pool_id": "workbench:commons",
                "subject_key": "endpoint.flap:443",
                "lane": "bounded",
                "category": "incident",
                "kind": "failure",
                "device_id": "win:JSCSR",
                "method_profile": {"proxy": "hk-01"},
                "outcome_code": "HTTP_503",
                "observed_at": ms_to_utc_iso(t0 + 25_000),
                "summary": "Second real 503 after recovery.",
            },
            principal=w1,
        )
        assert r_after["coalesced"] is False
        assert r_after["projection"]["status"] == "observing"

        # NEW-P1-1: Same-device direct recovery MUST NOT clear proxy hk-01 failure!
        mgr.observe(
            {
                "pool_id": "workbench:commons",
                "subject_key": "endpoint.route:443",
                "lane": "bounded",
                "category": "incident",
                "kind": "failure",
                "device_id": "win:JSCSR",
                "method_profile": {"proxy": "hk-01"},
                "observed_at": ms_to_utc_iso(t0),
                "summary": "Proxy hk-01 failed on JSCSR.",
            },
            principal=w1,
        )
        mgr.resolve(
            {
                "pool_id": "workbench:commons",
                "subject_key": "endpoint.route:443",
                "lane": "bounded",
                "category": "incident",
                "kind": "recovery",
                "scope_constraint": "scoped",
                "device_id": "win:JSCSR",
                "method_profile": {"proxy": "direct"},
                "observed_at": ms_to_utc_iso(t0 + 5_000),
                "summary": "Direct route works on JSCSR.",
            },
            principal=w1,
        )
        # Still observing proxy hk-01 failure!
        v_rt = mgr.view(
            {"pool_id": "workbench:commons", "subject_prefixes": ["endpoint.route:"]}, principal=w1
        )["consensus_view"]
        assert len(v_rt["active_bounded"]) == 1
        # Exact bucket recovery clears it; later 1-device blip 15m later starts fresh!
        mgr.resolve(
            {
                "pool_id": "workbench:commons",
                "subject_key": "endpoint.route:443",
                "lane": "bounded",
                "category": "incident",
                "kind": "recovery",
                "scope_constraint": "scoped",
                "device_id": "win:JSCSR",
                "method_profile": {"proxy": "hk-01"},
                "observed_at": ms_to_utc_iso(t0 + 10_000),
                "summary": "Proxy hk-01 fixed.",
            },
            principal=w1,
        )
        r_later = mgr.observe(
            {
                "pool_id": "workbench:commons",
                "subject_key": "endpoint.route:443",
                "lane": "bounded",
                "category": "incident",
                "kind": "failure",
                "device_id": "linux:NAS",
                "observed_at": ms_to_utc_iso(t0 + 900_000),
                "summary": "Isolated NAS blip 15m later.",
            },
            principal=w2,
        )
        assert r_later["projection"]["status"] == "observing"
        assert r_later["projection"]["distinct_devices"] == 1

        # NEW-P1-2 & NEW-P1-3: idempotency conflict 409 & cross-lane target_trace_id 400
        b_res = mgr.observe(
            {
                "pool_id": "workbench:commons",
                "subject_key": "resource.svc.k2",
                "lane": "steady_boundary",
                "summary": "Key 2 boundary.",
                "idempotency_key": "idem-shared-1",
            },
            principal=admin,
        )
        with pytest.raises(ConsensusConflictError):
            mgr.observe(
                {
                    "pool_id": "workbench:commons",
                    "subject_key": "endpoint.other:443",
                    "lane": "bounded",
                    "category": "incident",
                    "kind": "failure",
                    "summary": "Different request reusing admin idem key.",
                    "idempotency_key": "idem-shared-1",
                },
                principal=w1,
            )
        with pytest.raises(InvalidRequest):
            mgr.resolve(
                {
                    "pool_id": "workbench:commons",
                    "subject_key": "endpoint.flap:443",
                    "lane": "bounded",
                    "category": "incident",
                    "evolution_kind": "correction_retraction",
                    "target_trace_id": b_res["trace_id"],
                    "reason": "Cross-lane target_trace_id spoof.",
                },
                principal=w1,
            )

        # NEW-P1-5: Basic-Auth URL, raw URI, and NaN method_profile rejected fail-closed!
        syn_basic = "https://" + "demo_user" + ":" + "demo_pass" + "@internal.local/api"
        with pytest.raises(InvalidRequest):
            mgr.observe(
                {
                    "pool_id": "workbench:commons",
                    "subject_key": "endpoint.uri:443",
                    "lane": "bounded",
                    "category": "incident",
                    "kind": "failure",
                    "summary": f"Failed hitting {syn_basic}",
                },
                principal=w1,
            )
        with pytest.raises(InvalidRequest):
            mgr.observe(
                {
                    "pool_id": "workbench:commons",
                    "subject_key": "endpoint.nan:443",
                    "lane": "bounded",
                    "category": "incident",
                    "kind": "failure",
                    "method_profile": {"version": float("nan")},
                    "summary": "NaN test.",
                },
                principal=w1,
            )

        # NEW-P1-4: 15 unrelated steady_boundary items never evict prefix-matched 503!
        for i in range(15):
            mgr.observe(
                {
                    "pool_id": "workbench:commons",
                    "subject_key": f"unrelated.b_{i:02d}",
                    "lane": "steady_boundary",
                    "summary": f"Unrelated boundary rule number {i:02d} padding text.",
                },
                principal=admin,
            )
        v_pack = mgr.view(
            {
                "pool_id": "workbench:commons",
                "query": "unrelated",
                "subject_prefixes": ["endpoint.flap:"],
                "max_chars": 500,
                "max_steady": 0,
            },
            principal=w1,
        )["consensus_view"]
        assert v_pack["steady"] == []
        assert len(v_pack["active_bounded"]) == 1
        assert v_pack["active_bounded"][0]["subject_key"] == "endpoint.flap:443"

        # Even with max_steady=12, tight max_chars prioritizes Tier-6 prefix-hit incident!
        v_tier = mgr.view(
            {
                "pool_id": "workbench:commons",
                "query": "unrelated",
                "subject_prefixes": ["endpoint.flap:"],
                "max_chars": 600,
                "max_steady": 12,
            },
            principal=w1,
        )["consensus_view"]
        assert any(it["subject_key"] == "endpoint.flap:443" for it in v_tier["active_bounded"])

        # NEW-P1-6: Re-aliasing A->B to A->C cleans B projection & migrates rejections to C!
        r_a = mgr.observe(
            {
                "pool_id": "workbench:commons",
                "subject_key": "rebind.a",
                "lane": "bounded",
                "category": "incident",
                "kind": "failure",
                "device_id": "win:JSCSR",
                "summary": "Rebind A failure.",
            },
            principal=w1,
        )
        mgr.resolve(
            {
                "pool_id": "workbench:commons",
                "subject_key": "rebind.a",
                "lane": "bounded",
                "category": "incident",
                "evolution_kind": "correction_retraction",
                "target_trace_id": r_a["trace_id"],
                "reason": "Rebind A retracted.",
            },
            principal=w1,
        )
        mgr.alias(
            {
                "pool_id": "workbench:commons",
                "alias_key": "rebind.a",
                "canonical_subject_key": "rebind.b",
            },
            principal=admin,
        )
        mgr.alias(
            {
                "pool_id": "workbench:commons",
                "alias_key": "rebind.a",
                "canonical_subject_key": "rebind.c",
            },
            principal=admin,
        )
        st_wb = mgr._get_or_open_store("workbench:commons")
        assert len(st_wb.list_rejections(subject_key="rebind.c", lane="bounded")) == 1

        # NEW-P0-4: Retracted privacy trace purged -> ZERO residue in rejections or disk!
        t_priv = mgr.observe(
            {
                "pool_id": "jason:commons",
                "subject_key": "life.retracted_priv",
                "lane": "steady_fact",
                "summary": "Sensitive marker UNIQUE_PRIV_MARKER_999.",
            },
            principal=admin,
        )
        mgr.resolve(
            {
                "pool_id": "jason:commons",
                "subject_key": "life.retracted_priv",
                "lane": "steady_fact",
                "evolution_kind": "correction_retraction",
                "target_trace_id": t_priv["trace_id"],
                "reason": "Retracted mistake.",
            },
            principal=admin,
        )
        st_j = mgr._get_or_open_store("jason:commons")
        del_res = st_j.physical_delete_traces([t_priv["trace_id"]])
        assert del_res["wal_truncated"] is True
        assert st_j.list_rejections(subject_key="life.retracted_priv") == []
        assert b"UNIQUE_PRIV_MARKER_999" not in st_j.db_path.read_bytes()
    finally:
        mgr.close()


def test_r2_mcp_embedded_forgets_cascade_and_search_preauth_consensus_pools(tmp_path: Path) -> None:
    """Covers NEW-P0-4 (MCP forgets cascade) & NEW-P1-7 (search pre-auth 403)."""
    backend = _TrueSpanV41EmbeddedBackend(data_dir=str(tmp_path / "mcp_priv"))
    admin = _admin_principal()
    try:
        r = backend.service.add(
            {
                "user_id": "jason:xiyue",
                "session_id": "sm1",
                "messages": [
                    {
                        "role": "user",
                        "content": "MCP embedded private secret note.",
                        "timestamp": "2026-12-20T10:00:00Z",
                    }
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "new",
                            "anchors": ["user"],
                            "text": "User recorded MCP embedded secret note.",
                        }
                    ],
                },
            }
        )
        sb_id = r["touched_ids"][0]
        backend.consensus.observe(
            {
                "pool_id": "jason:commons",
                "subject_key": "life.mcp_priv",
                "lane": "steady_fact",
                "summary": "Derived in embedded MCP.",
                "origin_provenance": {"origin_tenant": "jason:xiyue", "origin_sb_id": sb_id},
            },
            principal=admin,
        )
        rf_mcp = backend.service.add(
            {
                "user_id": "jason:xiyue",
                "session_id": "sm1",
                "messages": [
                    {
                        "role": "user",
                        "content": "Please forget the MCP embedded secret note.",
                        "timestamp": "2026-12-21T10:00:00Z",
                    }
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "forgets",
                            "target_id": sb_id,
                            "anchors": ["user"],
                            "text": "User requested forgetting the MCP secret note.",
                        }
                    ],
                },
            }
        )
        assert rf_mcp["admission_path"] == "body_inline_zero_llm"
        v = backend.consensus.view({"pool_id": "jason:commons"}, principal=admin)["consensus_view"]
        assert v["steady"] == []
    finally:
        backend.close()

    # NEW-P1-7: authorize() rejects unauthorized consensus_pools UP FRONT on /v1/memory/search
    scoped = parse_scoped_tokens(
        json.dumps(
            {
                "tok_only_j": {
                    "principal_id": "agent:j",
                    "user_ids": ["jason:xiyue"],
                    "capabilities": ["memory.read", "consensus.read"],
                    "allowed_consensus_pools": ["jason:commons"],
                }
            }
        )
    )
    pol = PrincipalAuthPolicy(scoped_tokens=scoped, host="127.0.0.1")
    pr = pol.authenticate("tok_only_j")
    assert pr is not None
    ok, _ = pol.authorize(
        pr,
        route="/v1/memory/search",
        target_user_id="jason:xiyue",
        target_pool_ids=["workbench:commons"],
    )
    assert ok is False


# ---------------------------------------------------------------------------
# Round-3 Carbon Independent Audit Regressions (P1-1..4 & P2-1..3)
# ---------------------------------------------------------------------------


def test_r3_carbon_p1_1_extend_self_forgets_privacy_cascade(tmp_path: Path) -> None:
    """P1-1: op='extend' with forgets=['SELF'] archives open-frontier SB and purges consensus."""
    pool = TenantTrueSpanPool(
        data_dir=tmp_path,
        tenant_isolation="per_user",
        encode_fn=_fake_encode,
        vector_dim=16,
        compile_fn=None,
        add_fallback_mode="deterministic",
        consensus_bindings={"jason:*": ["jason:commons"]},
    )
    admin = _admin_principal()
    try:
        r1 = pool.add(
            {
                "user_id": "jason:xiyue",
                "session_id": "s_ext",
                "messages": [
                    {
                        "role": "user",
                        "content": "My private pet is EXTEND_SECRET_PET_777.",
                        "timestamp": "2026-12-20T10:00:00Z",
                    }
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "new",
                            "anchors": ["user"],
                            "text": "Owns EXTEND_SECRET_PET_777.",
                        }
                    ],
                },
            }
        )
        sb_id = r1["touched_ids"][0]
        pool.consensus_observe(
            {
                "pool_id": "jason:commons",
                "subject_key": "life.extend_pet",
                "lane": "steady_fact",
                "summary": "Owns EXTEND_SECRET_PET_777.",
                "origin_provenance": {"origin_tenant": "jason:xiyue", "origin_sb_id": sb_id},
            },
            principal=admin,
        )
        # Retract open-frontier sb_id via op="extend" + forgets=["SELF"]
        r2 = pool.add(
            {
                "user_id": "jason:xiyue",
                "session_id": "s_ext",
                "messages": [
                    {
                        "role": "user",
                        "content": "Actually forget EXTEND_SECRET_PET_777.",
                        "timestamp": "2026-12-21T10:00:00Z",
                    }
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "extend",
                            "target_id": sb_id,
                            "forgets": ["SELF"],
                            "anchors": ["user"],
                            "text": "Retracted pet record.",
                        }
                    ],
                },
            }
        )
        assert r2["admission_path"] == "body_inline_zero_llm"
        v = pool.consensus_view({"pool_id": "jason:commons"}, principal=admin)["consensus_view"]
        assert v["steady"] == []
        commons_db = pool.consensus._get_or_open_store("jason:commons").db_path
        assert b"EXTEND_SECRET_PET_777" not in commons_db.read_bytes()
    finally:
        pool.close()


def test_r3_carbon_p1_2_resolve_origin_provenance_h1_and_purge(tmp_path: Path) -> None:
    """P1-2: /v1/consensus/resolve validates origin_provenance H1 liveness & cascades on purge."""
    pool = TenantTrueSpanPool(
        data_dir=tmp_path,
        tenant_isolation="per_user",
        encode_fn=_fake_encode,
        vector_dim=16,
        compile_fn=None,
        add_fallback_mode="deterministic",
        consensus_bindings={"jason:*": ["jason:commons"]},
    )
    admin = _admin_principal()
    try:
        pool.consensus_observe(
            {
                "pool_id": "jason:commons",
                "subject_key": "life.residence",
                "lane": "steady_fact",
                "summary": "Lives in Hangzhou.",
            },
            principal=admin,
        )
        r_move = pool.add(
            {
                "user_id": "jason:xiyue",
                "session_id": "s_mv",
                "messages": [
                    {
                        "role": "user",
                        "content": "I moved to RESOLVE_CITY_999.",
                        "timestamp": "2026-12-22T10:00:00Z",
                    }
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "new",
                            "anchors": ["user"],
                            "text": "Moved to RESOLVE_CITY_999.",
                        }
                    ],
                },
            }
        )
        sb_move = r_move["touched_ids"][0]

        # H1 liveness rejects nonexistent SB on resolve()
        with pytest.raises(InvalidRequest):
            pool.consensus_resolve(
                {
                    "pool_id": "jason:commons",
                    "subject_key": "life.residence",
                    "lane": "steady_fact",
                    "evolution_kind": "state_change",
                    "summary": "Bogus move.",
                    "origin_provenance": {"origin_tenant": "jason:xiyue", "origin_sb_id": "N9999"},
                },
                principal=admin,
            )

        # Valid origin_provenance on resolve() succeeds & links to purge_links
        pool.consensus_resolve(
            {
                "pool_id": "jason:commons",
                "subject_key": "life.residence",
                "lane": "steady_fact",
                "evolution_kind": "state_change",
                "summary": "Moved to RESOLVE_CITY_999.",
                "origin_provenance": {"origin_tenant": "jason:xiyue", "origin_sb_id": sb_move},
            },
            principal=admin,
        )
        v_before = pool.consensus_view({"pool_id": "jason:commons"}, principal=admin)[
            "consensus_view"
        ]
        assert v_before["steady"][0]["summary"] == "Moved to RESOLVE_CITY_999."

        # Private purge physically deletes the resolve state_change & restores Hangzhou!
        pool.purge({"user_id": "jason:xiyue"})
        v_after = pool.consensus_view({"pool_id": "jason:commons"}, principal=admin)[
            "consensus_view"
        ]
        assert v_after["steady"][0]["summary"] == "Lives in Hangzhou."
        commons_db = pool.consensus._get_or_open_store("jason:commons").db_path
        assert b"RESOLVE_CITY_999" not in commons_db.read_bytes()
    finally:
        pool.close()


def test_r3_carbon_p1_3_bounded_category_collision_and_resolve_inference(tmp_path: Path) -> None:
    """P1-3: trip_or_phase vs incident collision rejected (400); resolve infers trip category."""
    mgr = ConsensusPoolManager(data_dir=tmp_path)
    try:
        admin = _admin_principal()
        w1 = _worker_principal("agent:w1", pools=("jason:commons", "workbench:commons"))
        now_ms = now_utc_ms()

        # Seed active trip_or_phase
        mgr.observe(
            {
                "pool_id": "jason:commons",
                "subject_key": "life.active_trip",
                "lane": "bounded",
                "category": "trip_or_phase",
                "kind": "fact",
                "effective_from": ms_to_utc_iso(now_ms - 3_600_000),
                "expected_until": ms_to_utc_iso(now_ms + 86_400_000),
                "summary": "Business trip to Nairobi.",
            },
            principal=admin,
        )
        # Posting probe_ok / incident onto live trip_or_phase MUST fail with 400!
        with pytest.raises(InvalidRequest):
            mgr.observe(
                {
                    "pool_id": "jason:commons",
                    "subject_key": "life.active_trip",
                    "lane": "bounded",
                    "category": "incident",
                    "kind": "probe_ok",
                    "summary": "Accidental probe_ok on trip key.",
                },
                principal=w1,
            )
        # Active trip survives intact!
        v_trip = mgr.view({"pool_id": "jason:commons"}, principal=admin)["consensus_view"]
        assert len(v_trip["active_bounded"]) == 1
        assert v_trip["active_bounded"][0]["category"] == "trip_or_phase"
        assert v_trip["active_bounded"][0]["status"] == "active"

        # resolve() omitting category on trip_or_phase infers trip_or_phase for state_change!
        r_upd = mgr.resolve(
            {
                "pool_id": "jason:commons",
                "subject_key": "life.active_trip",
                "lane": "bounded",
                "evolution_kind": "state_change",
                "effective_from": ms_to_utc_iso(now_ms - 3_600_000),
                "expected_until": ms_to_utc_iso(now_ms + 172_800_000),
                "summary": "Extended business trip to Nairobi by 1 day.",
            },
            principal=admin,
        )
        assert r_upd["projection"]["category"] == "trip_or_phase"
        assert "Extended" in r_upd["projection"]["current_summary"]

        # Conversely, active incident rejects conflicting trip_or_phase write!
        mgr.observe(
            {
                "pool_id": "workbench:commons",
                "subject_key": "endpoint.busy:443",
                "lane": "bounded",
                "category": "incident",
                "kind": "failure",
                "device_id": "win:JSCSR",
                "summary": "Busy 503.",
            },
            principal=w1,
        )
        with pytest.raises(InvalidRequest):
            mgr.observe(
                {
                    "pool_id": "workbench:commons",
                    "subject_key": "endpoint.busy:443",
                    "lane": "bounded",
                    "category": "trip_or_phase",
                    "kind": "fact",
                    "summary": "Conflicting trip on incident key.",
                },
                principal=admin,
            )

        # After trip is resolved, a later incident on same key starts clean with trace_count=1
        mgr.resolve(
            {
                "pool_id": "jason:commons",
                "subject_key": "life.active_trip",
                "lane": "bounded",
                "kind": "recovery",
                "summary": "Returned home.",
            },
            principal=admin,
        )
        r_inc = mgr.observe(
            {
                "pool_id": "jason:commons",
                "subject_key": "life.active_trip",
                "lane": "bounded",
                "category": "incident",
                "kind": "failure",
                "summary": "New unrelated incident.",
            },
            principal=w1,
        )
        assert r_inc["projection"]["category"] == "incident"
        assert r_inc["projection"]["trace_count"] == 1
    finally:
        mgr.close()


def test_r3_carbon_p1_4_and_p2_hardening(tmp_path: Path) -> None:
    """P1-4 (MCP single-tenant lock) + P2-1 (subject_key path/PII) + P2-2 + P2-3."""
    from mr_mem.client import MrMemValidationError

    # --- P1-4 + P2-3 (MCP single-tenant consensus isolation & strict types) ---
    backend = _TrueSpanV41EmbeddedBackend(
        data_dir=str(tmp_path / "mcp_lock"),
        consensus_bindings={"jason:*": ["jason:commons"], "workbench:*": ["workbench:commons"]},
    )
    admin = _admin_principal()
    try:
        backend.consensus.observe(
            {
                "pool_id": "workbench:commons",
                "subject_key": "resource.secret.key",
                "lane": "steady_boundary",
                "summary": "Workbench internal boundary.",
            },
            principal=admin,
        )
        mcp_locked = MrMemMcpServer(
            backend=backend, user_id="jason:xiyue", allow_multi_user=False
        )
        # Single-tenant lock blocks unauthorized consensus_pools override!
        with pytest.raises(ForbiddenRequest):
            mcp_locked._call_tool(
                "memory_search",
                {"query": "boundary", "consensus_pools": ["workbench:commons"]},
            )
        # JSON-RPC handle_message returns isError=True cleanly
        rpc_err = mcp_locked.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 9,
                "method": "tools/call",
                "params": {
                    "name": "memory_search",
                    "arguments": {"query": "boundary", "consensus_pools": ["workbench:commons"]},
                },
            }
        )
        assert rpc_err is not None and rpc_err["result"]["isError"] is True

        # P2-3: non-string consensus_pools & bool consensus_max_chars rejected!
        with pytest.raises(MrMemValidationError):
            mcp_locked._call_tool(
                "memory_search", {"query": "test", "consensus_pools": [123]}
            )
        with pytest.raises(MrMemValidationError):
            mcp_locked._call_tool(
                "memory_search", {"query": "test", "consensus_max_chars": True}
            )

        # Multi-user MCP explicitly allows cross-pool consensus_pools
        mcp_multi = MrMemMcpServer(backend=backend, user_id="jason:xiyue", allow_multi_user=True)
        out_multi = mcp_multi._call_tool(
            "memory_search",
            {"query": "boundary", "consensus_pools": ["workbench:commons"]},
        )
        assert len(out_multi["consensus_view"]["steady"]) == 1
    finally:
        backend.close()

    # Empty bindings + allow_multi_user=False fails closed on explicit consensus_pools
    backend_empty = _TrueSpanV41EmbeddedBackend(data_dir=str(tmp_path / "mcp_empty"))
    try:
        mcp_empty = MrMemMcpServer(
            backend=backend_empty, user_id="jason:xiyue", allow_multi_user=False
        )
        ok_plain = mcp_empty._call_tool("memory_search", {"query": "hello"})
        assert "consensus_view" not in ok_plain
        with pytest.raises(ForbiddenRequest):
            mcp_empty._call_tool(
                "memory_search",
                {"query": "hello", "consensus_pools": ["workbench:commons"]},
            )
    finally:
        backend_empty.close()

    # --- P2-1, P2-2, P2-3 on ConsensusPoolManager ---
    mgr = ConsensusPoolManager(data_dir=tmp_path / "p2_mgr")
    try:
        w1 = _worker_principal("agent:w1", pools=("jason:commons", "workbench:commons"))
        # P2-1: Reject embedded POSIX path, drive path, and phone PII in subject_key
        for bad_key in ("host:/Users/alice/secret", "C:/Windows/System32", "user.13812345678"):
            with pytest.raises(InvalidRequest):
                mgr.observe(
                    {
                        "pool_id": "workbench:commons",
                        "subject_key": bad_key,
                        "lane": "bounded",
                        "category": "incident",
                        "kind": "failure",
                        "summary": "Bad subject key test.",
                    },
                    principal=w1,
                )

        # P2-2A: probe_ok heartbeats must NOT extend expired failure episode into promotion!
        t0 = now_utc_ms() - 10_800_000  # 3h ago
        mgr.observe(
            {
                "pool_id": "workbench:commons",
                "subject_key": "endpoint.probe_exp:443",
                "lane": "bounded",
                "category": "incident",
                "kind": "failure",
                "device_id": "win:JSCSR",
                "decay_hours": 1.0,
                "observed_at": ms_to_utc_iso(t0),
                "summary": "Old Device A failure.",
            },
            principal=w1,
        )
        mgr.observe(
            {
                "pool_id": "workbench:commons",
                "subject_key": "endpoint.probe_exp:443",
                "lane": "bounded",
                "category": "incident",
                "kind": "probe_ok",
                "device_id": "linux:NAS",
                "observed_at": ms_to_utc_iso(t0 + 3_000_000),  # +50m
                "summary": "NAS healthy probe.",
            },
            principal=w1,
        )
        r_c = mgr.observe(
            {
                "pool_id": "workbench:commons",
                "subject_key": "endpoint.probe_exp:443",
                "lane": "bounded",
                "category": "incident",
                "kind": "failure",
                "device_id": "mac:MBP",
                "decay_hours": 1.0,
                "observed_at": ms_to_utc_iso(t0 + 5_400_000),  # +90m (> 1h decay!)
                "summary": "Single blip on MBP after Device A expired.",
            },
            principal=w1,
        )
        assert r_c["projection"]["status"] == "observing"
        assert r_c["projection"]["distinct_devices"] == 1

        # P2-2B: 0-device observing blip gets scope_constraint="" (not "global"),
        # and personal pool 1-device incident does NOT expose observed_on:<device>!
        r_0dev = mgr.observe(
            {
                "pool_id": "workbench:commons",
                "subject_key": "endpoint.nodev:443",
                "lane": "bounded",
                "category": "incident",
                "kind": "failure",
                "summary": "No-device failure.",
            },
            principal=w1,
        )
        assert r_0dev["projection"]["scope_constraint"] == ""

        r_pers = mgr.observe(
            {
                "pool_id": "jason:commons",
                "subject_key": "life.home_wifi",
                "lane": "bounded",
                "category": "incident",
                "kind": "failure",
                "device_id": "iphone-jason",
                "summary": "Home WiFi dropped.",
            },
            principal=w1,
        )
        assert r_pers["projection"]["scope_constraint"] == ""

        # P2-3: build_search_overlay rejects non-string consensus_pools items with 400
        with pytest.raises(InvalidRequest):
            mgr.build_search_overlay(
                {"query": "test", "consensus_pools": [123]},
                target_user_id="jason:xiyue",
                principal=admin,
            )
    finally:
        mgr.close()

    # P2-3 HTTP layer: non-string consensus_pools / pool_ids rejected with HTTP 400
    http_pool = TenantTrueSpanPool(
        data_dir=tmp_path / "p2_http",
        tenant_isolation="per_user",
        encode_fn=_fake_encode,
        vector_dim=16,
        compile_fn=None,
        add_fallback_mode="deterministic",
    )
    policy = PrincipalAuthPolicy(auth_token="tok_g", admin_token="tok_a", host="127.0.0.1")
    hcls = make_handler(None, None, truespan_service=http_pool, auth_policy=policy)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), hcls)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        st_s400, _ = _http_post(
            port,
            "/v1/memory/search",
            {"user_id": "jason:xiyue", "query": "test", "consensus_pools": [123]},
            token="tok_a",
        )
        assert st_s400 == 400
        st_v400, _ = _http_post(
            port,
            "/v1/consensus/view",
            {"pool_ids": [123]},
            token="tok_a",
        )
        assert st_v400 == 400
    finally:
        srv.shutdown()
        srv.server_close()
        http_pool.close()
