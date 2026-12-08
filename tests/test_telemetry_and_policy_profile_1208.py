"""Offline tests for T2-2 (Zero-API Structural Telemetry) and T3-2 (policy_profile decoupling)."""

from __future__ import annotations

import json
import re
import threading
import urllib.error
import urllib.request
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from mr_mem import MemoryCore, SemanticMemoryCandidate
from mr_mem.lce.path_a import PathATree
from mr_mem.memory.source import SourceRef
from mr_mem_aml.__main__ import main as cli_main
from mr_mem_aml.compiler import SemanticCompiler
from mr_mem_aml.config import RuntimeConfig, tenant_data_dir
from mr_mem_aml.runtime import MemoryRuntime
from mr_mem_aml.server import RuntimeHost, build_server
from mr_mem_aml.source_store import AmlSourceStore, user_scope
from mr_mem_aml.telemetry import collect_structural_telemetry

_NEW = re.compile(r"\nNEW[:：]\n")
_SBS = re.compile(r"\nSBS[:：]\n")
_MESSAGE = re.compile(r"^\[M(\d+)[^\]]*?\s(\S+)\] ?(.*)$")


class _OfflineCompiler:
    """Deterministic zero-API compiler for offline search / forget / policy_profile tests."""

    def complete(self, prompt: str) -> str:
        if _SBS.search(prompt):
            body = _SBS.split(prompt, maxsplit=1)[1]
            opened = len(re.findall(r"^o\d+\b", body, re.M))
            sbs = len(re.findall(r"^s\d+\b", body, re.M))
            return json.dumps(
                {
                    "stretches": [
                        {
                            "sbs": f"{'o1' if opened else 's1'}-s{sbs}",
                            "from": None,
                            "closed": False,
                        }
                    ],
                    "settles": {},
                }
            )
        messages = [
            m
            for line in _NEW.split(prompt, maxsplit=1)[1].split("\n")
            if (m := _MESSAGE.match(line))
        ]
        sbs = []
        for m in messages:
            txt = m.group(3)
            lower = txt.lower()
            is_forget = ("forget" in lower) or ("忘掉" in txt) or ("忘记" in txt)
            sbs.append(
                {
                    "turns": f"M{m.group(1)}",
                    "text": txt,
                    "when": "before",
                    "status": "confirmed",
                    "standing": is_forget,
                }
            )
        return "JSON:\n" + json.dumps(sbs, ensure_ascii=False) + f"\nSTOP: M{messages[-1].group(1)}"


@contextmanager
def _running_server(config: RuntimeConfig):
    host = RuntimeHost(
        lambda: MemoryRuntime(config, compiler=SemanticCompiler(_OfflineCompiler())),
        config=config,
    )
    server = build_server(config, host)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"

    def get(route: str) -> tuple[int, dict]:
        req = urllib.request.Request(base + route, method="GET")
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.load(resp)

    def post(
        route: str, payload: dict, *, headers: dict[str, str] | None = None
    ) -> tuple[int, dict]:
        req_headers = {"Content-Type": "application/json", **(headers or {})}
        req = urllib.request.Request(
            base + route,
            data=json.dumps(payload).encode("utf-8"),
            headers=req_headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                return resp.status, json.load(resp)
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read().decode("utf-8"))

    try:
        yield get, post
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()
        host.close()


class _FixedClock:
    def __init__(self, dt: datetime) -> None:
        self._dt = dt

    def now(self) -> datetime:
        return self._dt


def _commit_sb(
    core: MemoryCore,
    source: AmlSourceStore,
    scope,
    *,
    source_key: str,
    content: str,
    source_refs: tuple[SourceRef, ...],
    at: datetime,
    attributes: tuple[tuple[str, str], ...] = (),
    contradicts: tuple[str, ...] = (),
) -> str:
    admission = core.semantic_admission(
        sources=source,
        clock=_FixedClock(at),
        origin_runtime_id="test-telemetry",
    )
    cand = SemanticMemoryCandidate(
        semantic_id=source_key,
        scope=scope,
        content=content,
        source_refs=source_refs,
        compiler_version="test-v1",
        attributes=attributes,
        contradicts_memory_ids=contradicts,
    )
    committed = admission.admit(cand)
    return committed.memory_id


def _make_source_ref(record_id: str, session_id: str, at: datetime) -> SourceRef:
    return SourceRef(
        namespace="aml",
        session_id=session_id,
        record_id=record_id,
        occurred_at=at,
        fingerprint=f"fp-{record_id}",
    )


def _seed_synthetic_store(store_dir: Path, *, user_id: str = "u1") -> dict[str, object]:
    """Build a synthetic compiled store with exact known structural properties:
    - 1 giant stretch with 14 active SBs (> 12)
    - 1 singleton stretch with 1 active SB
    - 2 unthreaded active non-standing SBs (+ 1 standing SB that is excluded from unthreaded)
    - 1 non-clique 3-node CONFLICT chain (A -- B -- C, edges=2 < 3)
    - 1 multi-source SB (len(source_refs) == 2)
    - 1 SB missing pointers['own']
    - 1 active forgotten edge + 1 restored forgotten edge (unforgotten_at IS NOT NULL)
    - 0 dangling source_refs
    """
    t0 = datetime(2025, 1, 1, 10, 0, tzinfo=UTC)
    scope = user_scope(user_id)
    source = AmlSourceStore(store_dir / "aml_source.sqlite")
    core = MemoryCore(store_dir / "memory.sqlite")
    tree = PathATree(
        store_dir / "lce_tree",
        scope,
        canonical=core.canonical,
        products=core.products,
        fingerprint="test-fp-v1",
    )
    try:
        # Insert 18 messages via put_request so every SourceRef.record_id exists in messages
        msgs = [
            {
                "role": "user",
                "content": f"Synthetic turn {i} for {user_id}.",
                "timestamp": int((t0 + timedelta(minutes=i)).timestamp() * 1000),
            }
            for i in range(18)
        ]
        source.put_request(
            {
                "request_id": f"req-{user_id}-1",
                "user_id": user_id,
                "session_id": f"sess-{user_id}",
                "messages": msgs,
            },
            received_at=t0,
        )
        stored_msgs = source.messages_between(user_id, 0, 2**62)
        assert len(stored_msgs) == 18

        # Add 1 compiled window and 1 deferred window
        source._conn.execute(
            "INSERT INTO windows(window_id, user_id, first_seq, last_seq, compiled, status) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (f"{user_id}:w1", user_id, 1, 10, "{}", "compiled"),
        )
        source._conn.execute(
            "INSERT INTO windows(window_id, user_id, first_seq, last_seq, compiled, status) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (f"{user_id}:w2", user_id, 11, 18, "{}", "deferred"),
        )
        source._conn.commit()

        # Giant stretch: 14 SBs (indices 0..13)
        # - index 0 is multi-source (uses stored_msgs[0] and stored_msgs[1])
        # - index 1 is missing pointers["own"]
        # - indices 2, 3, 4 form a 3-node CONFLICT chain: 2 -- 3 -- 4 (non-clique: 2 edges < 3)
        giant_ids: list[str] = []
        for i in range(14):
            m = stored_msgs[i]
            refs = (
                (m.ref, stored_msgs[1].ref)
                if i == 0
                else (m.ref,)
            )
            if i == 1:
                attrs: tuple[tuple[str, str], ...] = ()  # deliberately missing pointers["own"]
            else:
                ptr = json.dumps({"own": {m.record_id: [[0, len(m.content)]]}})
                attrs = (("pointers", ptr),)
            contradicts: tuple[str, ...] = ()
            if i == 3:
                contradicts = (giant_ids[2],)
            elif i == 4:
                contradicts = (giant_ids[3],)
            mid = _commit_sb(
                core,
                source,
                scope,
                source_key=f"{user_id}:giant:{i}",
                content=f"Giant step {i} for {user_id}",
                source_refs=refs,
                at=t0 + timedelta(minutes=i),
                attributes=attrs,
                contradicts=contradicts,
            )
            giant_ids.append(mid)

        # Singleton stretch: 1 SB (index 14)
        m14 = stored_msgs[14]
        singleton_id = _commit_sb(
            core,
            source,
            scope,
            source_key=f"{user_id}:singleton:0",
            content=f"Singleton step for {user_id}",
            source_refs=(m14.ref,),
            at=t0 + timedelta(minutes=14),
            attributes=(("pointers", json.dumps({"own": {m14.record_id: None}})),),
        )

        # 2 unthreaded active non-standing SBs (indices 15, 16)
        unthreaded_ids = []
        for i in (15, 16):
            mi = stored_msgs[i]
            uid_sb = _commit_sb(
                core,
                source,
                scope,
                source_key=f"{user_id}:unthreaded:{i}",
                content=f"Unthreaded step {i} for {user_id}",
                source_refs=(mi.ref,),
                at=t0 + timedelta(minutes=i),
                attributes=(("pointers", json.dumps({"own": {mi.record_id: None}})),),
            )
            unthreaded_ids.append(uid_sb)

        # 1 standing active SB (index 17) — must NOT be counted as unthreaded_active_sbs
        m17 = stored_msgs[17]
        standing_id = _commit_sb(
            core,
            source,
            scope,
            source_key=f"{user_id}:standing:0",
            content=f"Standing preference for {user_id}",
            source_refs=(m17.ref,),
            at=t0 + timedelta(minutes=17),
            attributes=(
                ("standing", "true"),
                ("pointers", json.dumps({"own": {m17.record_id: None}})),
            ),
        )

        # Populate threads & thread_members in aml_source.sqlite
        source._conn.execute(
            "INSERT INTO threads(user_id, thread_id, window_id, last_seq, summary) "
            "VALUES (?, ?, ?, ?, ?)",
            (user_id, "t-giant", f"{user_id}:w1", 14, "Giant stretch summary"),
        )
        source._conn.execute(
            "INSERT INTO threads(user_id, thread_id, window_id, last_seq, summary) "
            "VALUES (?, ?, ?, ?, ?)",
            (user_id, "t-single", f"{user_id}:w2", 15, "Singleton stretch summary"),
        )
        for mid in giant_ids:
            source._conn.execute(
                "INSERT INTO thread_members(memory_id, user_id, thread_id) VALUES (?, ?, ?)",
                (mid, user_id, "t-giant"),
            )
        source._conn.execute(
            "INSERT INTO thread_members(memory_id, user_id, thread_id) VALUES (?, ?, ?)",
            (singleton_id, user_id, "t-single"),
        )
        source._conn.commit()

        # Populate a 3-node Line in lines.sqlite (n0 -after-> n1 -part-> n2)
        line = tree.lines.create_line(
            seed_block_ids=(giant_ids[0],),
            created_at=t0,
        )
        n0, _, _ = tree.lines.ensure_node(
            line.line_id,
            block_id=giant_ids[0],
            state_id=giant_ids[0],
            occurred_start=t0,
            occurred_end=t0,
            knowledge_at=t0,
        )
        n1, _, _ = tree.lines.ensure_node(
            line.line_id,
            block_id=giant_ids[1],
            state_id=giant_ids[1],
            occurred_start=t0,
            occurred_end=t0,
            knowledge_at=t0,
        )
        n2, _, _ = tree.lines.ensure_node(
            line.line_id,
            block_id=giant_ids[2],
            state_id=giant_ids[2],
            occurred_start=t0,
            occurred_end=t0,
            knowledge_at=t0,
        )
        tree.lines.add_edge(
            line.line_id, n0.node_id, n1.node_id, kind="after", knowledge_at=t0
        )
        tree.lines.add_edge(
            line.line_id, n1.node_id, n2.node_id, kind="part", knowledge_at=t0
        )

        # Populate forget_ledger: 1 active forgotten edge + 1 restored forgotten edge
        tree.tense.forget(giant_ids[5], at=t0 + timedelta(hours=1), by=standing_id)
        tree.tense.forget(giant_ids[6], at=t0 + timedelta(hours=1), by=standing_id)
        tree.tense.unforget(giant_ids[6], at=t0 + timedelta(hours=2))

        return {
            "giant_ids": giant_ids,
            "singleton_id": singleton_id,
            "unthreaded_ids": unthreaded_ids,
            "standing_id": standing_id,
        }
    finally:
        tree.close()
        core.close()
        source.close()


# ---------------------------------------------------------------------------
# 1. Structural telemetry precision + CLI
# ---------------------------------------------------------------------------


def test_structural_telemetry_metrics_and_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    store_dir = tmp_path / "store"
    _seed_synthetic_store(store_dir, user_id="u1")

    report = collect_structural_telemetry(store_dir)

    assert report["layout"] == "shared"
    assert report["overview"]["users_count"] == 1
    assert report["overview"]["requests_count"] == 1
    assert report["overview"]["messages_count"] == 18
    assert report["overview"]["windows_by_status"] == {"compiled": 1, "deferred": 1}
    assert report["overview"]["memories_total"] == 18
    assert report["overview"]["memories_by_lifecycle"]["active"] == 18
    assert report["overview"]["memories_by_lifecycle"]["superseded"] == 0
    assert report["overview"]["memories_by_lifecycle"]["invalidated"] == 0
    assert report["overview"]["memories_by_lifecycle"]["archived"] == 0

    # Stretches: sizes [1, 14]
    st = report["stretches"]
    assert st["stretch_count"] == 2
    assert st["sbs_per_stretch"] == {
        "min": 1,
        "p50": 7.5,
        "p90": 12.7,
        "max": 14,
        "mean": 7.5,
    }
    assert st["giant_stretches_gt12"] == {"count": 1, "ratio": 0.5}
    assert st["singleton_stretches"] == {"count": 1, "ratio": 0.5}
    # 17 active non-standing SBs (14 + 1 + 2), 2 unthreaded
    assert st["unthreaded_active_sbs"] == {"count": 2, "ratio": round(2 / 17, 4)}

    # Line graph
    lg = report["line_graph"]
    assert lg["lines_count"] == 1
    assert lg["nodes_count"] == 3
    assert lg["edges_by_relation"] == {"after": 1, "part": 1}
    assert lg["largest_component_nodes"] == 3

    # Conflicts: 1 non-clique 3-node chain
    cf = report["conflicts"]
    assert cf["components_total"] == 1
    assert cf["pair_components"] == 0
    assert cf["multi_node_components"] == 1
    assert cf["non_clique_components"] == 1

    # Provenance hygiene
    ph = report["provenance_hygiene"]
    assert ph["multi_source_sbs"] == 1
    assert ph["missing_own_pointer_sbs"] == 1
    assert ph["dangling_source_refs"] == 0

    # Forget ledger
    fl = report["forget_ledger"]
    assert fl["active_forgotten_edges"] == 1
    assert fl["restored_forgotten_edges"] == 1

    # CLI subcommand: `mr-mem-aml telemetry --data-dir ...`
    rc = cli_main(["telemetry", "--data-dir", str(store_dir)])
    assert rc == 0
    cli_report = json.loads(capsys.readouterr().out)
    assert cli_report == report


def test_structural_telemetry_empty_store(tmp_path: Path):
    empty_dir = tmp_path / "empty_store"
    empty_dir.mkdir()
    report = collect_structural_telemetry(empty_dir)
    assert report["layout"] == "empty"
    assert report["overview"]["users_count"] == 0
    assert report["stretches"]["stretch_count"] == 0
    assert report["stretches"]["sbs_per_stretch"] == {
        "min": 0,
        "p50": 0.0,
        "p90": 0.0,
        "max": 0,
        "mean": 0.0,
    }
    assert report["provenance_hygiene"]["dangling_source_refs"] == 0
    assert report["forget_ledger"] == {
        "active_forgotten_edges": 0,
        "restored_forgotten_edges": 0,
    }


# ---------------------------------------------------------------------------
# 2. Multi-tenant per_user telemetry aggregation & user_id filtering
# ---------------------------------------------------------------------------


def test_structural_telemetry_per_user_tenants(tmp_path: Path):
    root = tmp_path / "multi_tenant"
    alice_dir = tenant_data_dir(root, "alice")
    bob_dir = tenant_data_dir(root, "bob")
    _seed_synthetic_store(alice_dir, user_id="alice")
    _seed_synthetic_store(bob_dir, user_id="bob")

    combined = collect_structural_telemetry(root)
    assert combined["layout"] == "per_user"
    assert combined["tenants_scanned"] == 2
    assert combined["overview"]["users_count"] == 2
    assert combined["overview"]["requests_count"] == 2
    assert combined["overview"]["messages_count"] == 36
    assert combined["overview"]["memories_total"] == 36
    assert combined["stretches"]["stretch_count"] == 4
    assert combined["stretches"]["giant_stretches_gt12"]["count"] == 2
    assert combined["stretches"]["singleton_stretches"]["count"] == 2
    assert combined["conflicts"]["non_clique_components"] == 2
    assert combined["provenance_hygiene"]["multi_source_sbs"] == 2
    assert combined["provenance_hygiene"]["dangling_source_refs"] == 0
    assert combined["forget_ledger"]["active_forgotten_edges"] == 2
    assert combined["forget_ledger"]["restored_forgotten_edges"] == 2

    only_alice = collect_structural_telemetry(root, user_id="alice")
    assert only_alice["layout"] == "per_user"
    assert only_alice["user_id"] == "alice"
    assert only_alice["tenants_scanned"] == 1
    assert only_alice["overview"]["users_count"] == 1
    assert only_alice["overview"]["messages_count"] == 18
    assert only_alice["stretches"]["stretch_count"] == 2
    assert only_alice["stretches"]["giant_stretches_gt12"]["count"] == 1
    assert only_alice["conflicts"]["non_clique_components"] == 1


# ---------------------------------------------------------------------------
# 3. aml_benchmark default byte-for-byte zero regression
# ---------------------------------------------------------------------------


def test_aml_benchmark_default_zero_regression(tmp_path: Path):
    cfg = RuntimeConfig(
        data_dir=tmp_path / "aml_default",
        compiler={"type": "command", "argv": ["unused"]},
        raw_base=True,
        line_read={
            "raw_fill": 0,
            "hit_anchors": True,
            "hard_forget_isolation": True,
        },
        compile_before_search=True,
    )
    assert cfg.policy_profile == "aml_benchmark"

    with pytest.raises(ValueError, match="policy_profile"):
        RuntimeConfig(
            data_dir=tmp_path / "bad_cfg",
            compiler={"type": "command", "argv": ["unused"]},
            policy_profile="invalid_profile",
        )

    rt = MemoryRuntime(cfg, compiler=SemanticCompiler(_OfflineCompiler()))
    try:
        # Unmatched query on empty history: must return bare empty list, no meta:* items
        empty_res = rt.search({"user_id": "u-aml", "query": "Mars expedition", "top_k": 5})
        assert empty_res == {"data": []}
        assert not any(str(item["id"]).startswith("meta:") for item in empty_res["data"])

        # Forgotten topic under aml_benchmark: never injects meta:* items
        t0 = int(datetime(2025, 3, 1, 9, 0, tzinfo=UTC).timestamp() * 1000)
        rt.add(
            {
                "request_id": "aml-r1",
                "user_id": "u-aml",
                "session_id": "s1",
                "messages": [
                    {
                        "role": "user",
                        "content": "I am taking saxophone lessons every Tuesday.",
                        "timestamp": t0,
                    },
                    {
                        "role": "user",
                        "content": "Please forget that I am taking saxophone lessons.",
                        "timestamp": t0 + 60_000,
                    },
                ],
            }
        )
        rt.flush("u-aml")
        res_default = rt.search({"user_id": "u-aml", "query": "saxophone lessons", "top_k": 5})
        res_explicit = rt.search(
            {"user_id": "u-aml", "query": "saxophone lessons", "top_k": 5},
            policy_profile="aml_benchmark",
        )
        assert res_default == res_explicit
        assert not any(str(item["id"]).startswith("meta:") for item in res_default["data"])
    finally:
        rt.close()


# ---------------------------------------------------------------------------
# 4. production_assistant explicit no_recorded_evidence + HTTP header override
# ---------------------------------------------------------------------------


def test_production_assistant_no_recorded_evidence_and_http_header(tmp_path: Path):
    # Config defaults to aml_benchmark; HTTP header overrides per-request to production_assistant
    cfg = RuntimeConfig(
        data_dir=tmp_path / "http_policy",
        compiler={"type": "command", "argv": ["unused"]},
        host="127.0.0.1",
        port=0,
        raw_base=True,
        line_read={"raw_fill": 0, "hit_anchors": True},
        compile_before_search=True,
    )
    with _running_server(cfg) as (get, post):
        status, health = get("/health")
        assert status == 200
        assert health["policy_profile"] == "aml_benchmark"

        # Seed one unrelated memory so we can also test Scenario C (normal hit untouched)
        t0 = int(datetime(2025, 4, 1, 12, 0, tzinfo=UTC).timestamp() * 1000)
        st_add, _ = post(
            "/add",
            {
                "request_id": "p-add-1",
                "user_id": "u-prod",
                "session_id": "s1",
                "messages": [
                    {
                        "role": "user",
                        "content": "My favorite coffee shop is Blue Bottle in Kyoto.",
                        "timestamp": t0,
                    }
                ],
            },
        )
        assert st_add == 200

        # Invalid header -> HTTP 400
        st_bad, body_bad = post(
            "/search",
            {"user_id": "u-prod", "query": "quantum gravity", "top_k": 5},
            headers={"X-MRMem-Policy-Profile": "bogus_profile"},
        )
        assert st_bad == 400
        assert "error" in body_bad

        # Default (aml_benchmark) on unrecorded topic -> empty list
        st_aml, body_aml = post(
            "/search",
            {"user_id": "u-prod", "query": "quantum gravity", "top_k": 5},
        )
        assert st_aml == 200
        assert body_aml == {"data": []}

        # Header override to production_assistant (English) -> meta:no_recorded_evidence
        st_en, body_en = post(
            "/search",
            {"user_id": "u-prod", "query": "Have I ever visited Antarctica?", "top_k": 5},
            headers={"X-MRMem-Policy-Profile": "production_assistant"},
        )
        assert st_en == 200
        assert len(body_en["data"]) == 1
        assert body_en["data"][0] == {
            "id": "meta:no_recorded_evidence",
            "content": (
                "[Memory status: No recorded evidence matching this query was found in the "
                "person's history; do not fabricate unrecorded past facts]"
            ),
            "score": 0.0,
        }

        # Header override to production_assistant (Chinese) -> meta:no_recorded_evidence
        st_zh, body_zh = post(
            "/search",
            {"user_id": "u-prod", "query": "我以前去过南极洲吗？", "top_k": 5},
            headers={"X-MRMem-Policy-Profile": "production_assistant"},
        )
        assert st_zh == 200
        assert len(body_zh["data"]) == 1
        assert body_zh["data"][0] == {
            "id": "meta:no_recorded_evidence",
            "content": (
                "【记忆库状态：当前用户的历史记录中未检索到与该问题相关的已存证据；"
                "请勿凭空编造未记录的过往事实】"
            ),
            "score": 0.0,
        }

        # Scenario C: normal hit under production_assistant -> pure evidence, no meta:* injected
        st_hit, body_hit = post(
            "/search",
            {"user_id": "u-prod", "query": "Blue Bottle Kyoto coffee", "top_k": 5},
            headers={"X-MRMem-Policy-Profile": "production_assistant"},
        )
        assert st_hit == 200
        assert len(body_hit["data"]) >= 1
        assert not any(str(item["id"]).startswith("meta:") for item in body_hit["data"])


# ---------------------------------------------------------------------------
# 5. production_assistant zero-leakage forgotten_tombstone
# ---------------------------------------------------------------------------


def test_production_assistant_zero_leakage_forgotten_tombstone(tmp_path: Path):
    cfg = RuntimeConfig(
        data_dir=tmp_path / "prod_forget",
        compiler={"type": "command", "argv": ["unused"]},
        policy_profile="production_assistant",
        raw_base=True,
        line_read={
            "raw_fill": 0,
            "hit_anchors": True,
            "hard_forget_isolation": True,
        },
        compile_before_search=True,
    )
    rt = MemoryRuntime(cfg, compiler=SemanticCompiler(_OfflineCompiler()))
    try:
        t0 = int(datetime(2025, 5, 1, 10, 0, tzinfo=UTC).timestamp() * 1000)

        # English forgotten record + forget directive
        rt.add(
            {
                "request_id": "f-en-1",
                "user_id": "u-en",
                "session_id": "s1",
                "messages": [
                    {
                        "role": "user",
                        "content": "I am taking saxophone lessons every Wednesday evening.",
                        "timestamp": t0,
                    },
                    {
                        "role": "user",
                        "content": "Please forget that I am taking saxophone lessons.",
                        "timestamp": t0 + 120_000,
                    },
                ],
            }
        )
        rt.flush("u-en")

        res_en = rt.search({"user_id": "u-en", "query": "saxophone lessons", "top_k": 5})
        assert len(res_en["data"]) == 1
        item_en = res_en["data"][0]
        assert item_en["id"] == "meta:forgotten_tombstone"
        assert item_en["score"] == 0.0
        assert "saxophone" not in item_en["content"].lower()
        assert "萨克斯" not in item_en["content"]
        assert "sealed per the person's earlier forget request" in item_en["content"]

        # Unrelated unrecorded query for the same user -> no_recorded_evidence (not tombstone!)
        res_unrel = rt.search({"user_id": "u-en", "query": "submarine diving license", "top_k": 5})
        assert len(res_unrel["data"]) == 1
        assert res_unrel["data"][0]["id"] == "meta:no_recorded_evidence"

        # Chinese forgotten record + forget directive
        rt.add(
            {
                "request_id": "f-zh-1",
                "user_id": "u-zh",
                "session_id": "s1",
                "messages": [
                    {
                        "role": "user",
                        "content": "我正在上萨克斯课，每周三晚上练习。",
                        "timestamp": t0,
                    },
                    {
                        "role": "user",
                        "content": "请忘掉我上萨克斯课的事。",
                        "timestamp": t0 + 120_000,
                    },
                ],
            }
        )
        rt.flush("u-zh")

        res_zh = rt.search({"user_id": "u-zh", "query": "我上过萨克斯课吗？", "top_k": 5})
        assert len(res_zh["data"]) == 1
        item_zh = res_zh["data"][0]
        assert item_zh["id"] == "meta:forgotten_tombstone"
        assert item_zh["score"] == 0.0
        assert "saxophone" not in item_zh["content"].lower()
        assert "萨克斯" not in item_zh["content"]
        assert "遗忘指令封存" in item_zh["content"]
    finally:
        rt.close()
