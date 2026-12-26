"""Regression tests for T1-3: bitemporal `search(as_of=...)` knowledge cutoff.

Verifies all 5 bitemporal replay invariants across a single-user T1 < T2 < T3 < T4 history:
1. No future fact, future graph edge, future CONFLICT header, or future stretch summary leak.
2. Exact cross-time replay of forget (T2 -> ARCHIVED) + reaffirmation (T3 -> ACTIVE):
   - as_of=T1: X is active and readable in full, no FORGET tombstone.
   - as_of=T2: X is hard-sealed even though T3 restored it to ACTIVE, with on-demand FORGET
     tombstone.
   - as_of=T3 and default (no as_of): X is restored and readable in full.
3. Bitemporal separation on backfilled history (occurred_at=T1 received at T4):
   - as_of=T2: strictly invisible because received_at (T4) > T2.
   - as_of=T4 / default: visible.
4. Invalid `as_of` parameter defense (HTTP 400 / InvalidRequest for naive ISO-8601, bad types,
   non-finite floats), Unix-ms equivalence, and zero-regression byte-for-byte stability when
   `as_of` is omitted.
5. Canonical `is_active_at` / `active_ids_at` historical replay for INVALIDATED & SUPERSEDED
   and `mode="baseline"` cutoff enforcement.
"""

from __future__ import annotations

import json
import re
import threading
import urllib.error
import urllib.request
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from mr_mem.contracts import Scope, ScopeDomain
from mr_mem.memory.contracts import MemoryLifecycle, SemanticMemoryCandidate
from mr_mem.memory.core import MemoryCore
from mr_mem.memory.source import SourceRef
from mr_mem_aml import line_read as lr
from mr_mem_aml.compiler import SemanticCompiler
from mr_mem_aml.config import RuntimeConfig
from mr_mem_aml.runtime import InvalidRequest, MemoryRuntime
from mr_mem_aml.server import RuntimeHost, build_server


def _ts(dt: datetime) -> int:
    return int(dt.timestamp() * 1000)


class _MutableClock:
    def __init__(self, current: datetime) -> None:
        self._current = current

    def set(self, current: datetime) -> None:
        self._current = current

    def now(self) -> datetime:
        return self._current


class _ScriptedBitemporalBackend:
    """Feeds scripted Step 1 outputs and deterministic stretch summaries per window."""

    def __init__(self, step1_outputs: list[str], stretch_summaries: list[str]) -> None:
        self._step1 = list(step1_outputs)
        self._summaries = list(stretch_summaries)

    def complete(self, prompt: str) -> str:
        if "\nSBS：\n" in prompt or "\nSBS:\n" in prompt:
            marker = "\nSBS：\n" if "\nSBS：\n" in prompt else "\nSBS:\n"
            tail = prompt.split(marker, 1)[1]
            labels = [
                m.group(1)
                for ln in tail.splitlines()
                if (m := re.match(r"^([os]\d+)\b", ln.strip()))
            ]
            sbs_spec = ",".join(labels) if labels else "s1"
            summary = self._summaries.pop(0) if self._summaries else "Auto closed stretch summary."
            return json.dumps(
                {
                    "stretches": [
                        {
                            "sbs": sbs_spec,
                            "from": None,
                            "closed": True,
                            "summary": summary,
                        }
                    ],
                    "settles": {},
                }
            )
        assert self._step1, "unexpected extra step1 backend call"
        return self._step1.pop(0)


def _runtime(
    tmp_path: Path,
    backend,
    *,
    clock: _MutableClock,
    line_read: dict | None = None,
    size: int = 2,
) -> MemoryRuntime:
    cfg = RuntimeConfig(
        data_dir=tmp_path / "rt",
        compiler={"type": "command", "argv": ["unused"]},
        compile_window={"soft": size, "hard": size, "measure": "messages"},
        scene="chat",
        raw_base=True,
        raw_pieces=True,
        line_read=line_read if line_read is not None else {"profile": "elastic"},
    )
    compiler = SemanticCompiler(backend, attempts=1, scene="chat", blocks=True)
    return MemoryRuntime(cfg, compiler=compiler, clock=clock)


def test_bitemporal_evolution_conflict_summary_and_backfill(tmp_path: Path) -> None:
    """Invariants 1, 3, 4: T1 fact A -> T2 progress B + summary -> T3 conflict C -> T4 backfill."""
    t1 = datetime(2026, 6, 1, 9, 0, tzinfo=UTC)
    t2 = datetime(2026, 6, 10, 9, 0, tzinfo=UTC)
    t3 = datetime(2026, 6, 20, 9, 0, tzinfo=UTC)
    t4 = datetime(2026, 6, 30, 9, 0, tzinfo=UTC)
    clock = _MutableClock(t1)

    step1_t1 = json.dumps(
        {
            "blocks": [
                {
                    "turns": "M1",
                    "text": "人计划将 HeliosDB 集群部署在法兰克福机房。",
                    "when": "now",
                    "status": "open",
                }
            ]
        }
    )
    step1_t2 = json.dumps(
        {
            "blocks": [
                {
                    "turns": "M1",
                    "text": "人已完成 HeliosDB 集群的法兰克福机房灰度切换。",
                    "when": "before",
                    "status": "confirmed",
                    "after": "N1",
                },
                {
                    "turns": "M2",
                    "text": "人确认 HeliosDB 集群的法兰克福延迟指标全部达标。",
                    "when": "before",
                    "status": "confirmed",
                    "after": "b1",
                },
            ]
        }
    )
    step1_t3 = json.dumps(
        {
            "blocks": [
                {
                    "turns": "M1",
                    "text": "人称 HeliosDB 集群从未部署在法兰克福机房，一直都在东京机房。",
                    "when": "before",
                    "status": "confirmed",
                    "contradicts": ["N1"],
                }
            ]
        }
    )
    step1_t4 = json.dumps(
        {
            "blocks": [
                {
                    "turns": "M1",
                    "text": "人补录了 HeliosDB 历史审计编号 AUDIT-9941。",
                    "when": "before",
                    "status": "confirmed",
                }
            ]
        }
    )

    backend = _ScriptedBitemporalBackend(
        [step1_t1, step1_t2, step1_t3, step1_t4],
        [
            "T2阶段摘要：HeliosDB 已完成法兰克福灰度切换。",
            "T3阶段摘要：HeliosDB 机房位置出现东京与法兰克福冲突。",
            "T4阶段摘要：补录历史审计编号 AUDIT-9941。",
        ],
    )
    rt = _runtime(
        tmp_path,
        backend,
        clock=clock,
        line_read={"profile": "elastic", "omit_singleton_stretch_summary": False},
    )
    try:
        # T1: fact A
        clock.set(t1)
        rt.add(
            {
                "request_id": "r1",
                "user_id": "u1",
                "session_id": "s1",
                "messages": [
                    {
                        "role": "user",
                        "content": "我计划把 HeliosDB 集群部署在法兰克福机房。",
                        "timestamp": _ts(t1),
                    },
                    {
                        "role": "assistant",
                        "content": "好的，记下了 HeliosDB 法兰克福部署计划。",
                        "timestamp": _ts(t1 + timedelta(seconds=10)),
                    },
                ],
            }
        )
        rt.flush("u1")

        # T2: progress step B (after: A) + T2 stretch summary
        clock.set(t2)
        rt.add(
            {
                "request_id": "r2",
                "user_id": "u1",
                "session_id": "s2",
                "messages": [
                    {
                        "role": "user",
                        "content": "HeliosDB 集群的法兰克福机房灰度切换已经完成了。",
                        "timestamp": _ts(t2),
                    },
                    {
                        "role": "user",
                        "content": "法兰克福延迟指标也全部达标了。",
                        "timestamp": _ts(t2 + timedelta(seconds=10)),
                    },
                ],
            }
        )
        rt.flush("u1")

        # T3: contradiction C (contradicts: A)
        clock.set(t3)
        rt.add(
            {
                "request_id": "r3",
                "user_id": "u1",
                "session_id": "s3",
                "messages": [
                    {
                        "role": "user",
                        "content": "HeliosDB 集群从未部署在法兰克福机房，一直都在东京机房。",
                        "timestamp": _ts(t3),
                    },
                    {
                        "role": "assistant",
                        "content": "明白，记录了这个差异。",
                        "timestamp": _ts(t3 + timedelta(seconds=10)),
                    },
                ],
            }
        )
        rt.flush("u1")

        # T4: backfilled message whose occurred_at is T1, but received_at / known_at is T4!
        clock.set(t4)
        rt.add(
            {
                "request_id": "r4",
                "user_id": "u1",
                "session_id": "s4",
                "messages": [
                    {
                        "role": "user",
                        "content": "补录六月一日的 HeliosDB 历史审计编号 AUDIT-9941。",
                        "timestamp": _ts(t1),
                    },
                    {
                        "role": "assistant",
                        "content": "已补录 AUDIT-9941。",
                        "timestamp": _ts(t1 + timedelta(seconds=5)),
                    },
                ],
            }
        )
        rt.flush("u1")

        # --- Check 1: as_of = T1 + 1 minute ---
        cutoff_t1 = (t1 + timedelta(minutes=1)).isoformat().replace("+00:00", "Z")
        res_t1 = rt.search(
            {"user_id": "u1", "query": "HeliosDB 机房部署", "as_of": cutoff_t1}
        )
        out_t1 = "\n".join(i["content"] for i in res_t1["data"])
        assert "法兰克福" in out_t1
        assert "灰度切换" not in out_t1
        assert "东京机房" not in out_t1
        assert lr.CONFLICT["zh"] not in out_t1
        assert "T2阶段摘要" not in out_t1
        assert "AUDIT-9941" not in out_t1

        # Unix ms integer & float produce identical output to ISO-8601 string
        res_t1_ms = rt.search(
            {
                "user_id": "u1",
                "query": "HeliosDB 机房部署",
                "as_of": _ts(t1 + timedelta(minutes=1)),
            }
        )
        res_t1_flt = rt.search(
            {
                "user_id": "u1",
                "query": "HeliosDB 机房部署",
                "as_of": float(_ts(t1 + timedelta(minutes=1))),
            }
        )
        assert res_t1_ms == res_t1
        assert res_t1_flt == res_t1

        # --- Check 2: as_of = T2 + 1 minute ---
        cutoff_t2 = (t2 + timedelta(minutes=1)).isoformat()
        res_t2 = rt.search(
            {"user_id": "u1", "query": "HeliosDB 机房部署与灰度", "as_of": cutoff_t2}
        )
        out_t2 = "\n".join(i["content"] for i in res_t2["data"])
        assert "法兰克福" in out_t2
        assert "灰度切换" in out_t2
        assert "T2阶段摘要" in out_t2
        assert "东京机房" not in out_t2
        assert lr.CONFLICT["zh"] not in out_t2
        assert "T3阶段摘要" not in out_t2
        # Invariant 3: backfill occurred_at=T1 received_at=T4 MUST be strictly invisible at T2!
        res_t2_audit = rt.search(
            {"user_id": "u1", "query": "HeliosDB AUDIT-9941", "as_of": cutoff_t2}
        )
        out_t2_audit = "\n".join(i["content"] for i in res_t2_audit["data"])
        assert "AUDIT-9941" not in out_t2_audit

        # --- Check 3: as_of = T3 + 1 minute ---
        cutoff_t3 = (t3 + timedelta(minutes=1)).isoformat()
        res_t3 = rt.search(
            {"user_id": "u1", "query": "HeliosDB 机房位置", "as_of": cutoff_t3}
        )
        out_t3 = "\n".join(i["content"] for i in res_t3["data"])
        assert lr.CONFLICT["zh"] in out_t3
        assert "法兰克福" in out_t3
        assert "东京机房" in out_t3
        assert "AUDIT-9941" not in out_t3

        # --- Check 4: as_of = T4 + 1 minute & default (no as_of) ---
        cutoff_t4 = (t4 + timedelta(minutes=1)).isoformat()
        res_t4 = rt.search(
            {"user_id": "u1", "query": "HeliosDB AUDIT-9941", "as_of": cutoff_t4}
        )
        out_t4 = "\n".join(i["content"] for i in res_t4["data"])
        assert "AUDIT-9941" in out_t4

        # Baseline mode also respects as_of cutoff
        res_base_t2 = rt.search(
            {"user_id": "u1", "query": "AUDIT-9941", "as_of": cutoff_t2},
            mode="baseline",
        )
        assert "AUDIT-9941" not in "\n".join(i["content"] for i in res_base_t2["data"])

        # Default (no as_of) zero-regression & cache stability
        res_default_1 = rt.search({"user_id": "u1", "query": "HeliosDB 机房位置"})
        res_default_2 = rt.search({"user_id": "u1", "query": "HeliosDB 机房位置", "as_of": None})
        assert json.dumps(res_default_1, sort_keys=True, ensure_ascii=False) == json.dumps(
            res_default_2, sort_keys=True, ensure_ascii=False
        )
    finally:
        rt.close()


def test_bitemporal_forget_and_reaffirmation_replay(tmp_path: Path) -> None:
    """Invariant 2: T1 secret X -> T2 forget X (ARCHIVED) -> T3 reaffirm X (ACTIVE)."""
    t1 = datetime(2026, 6, 1, 10, 0, tzinfo=UTC)
    t2 = datetime(2026, 6, 10, 10, 0, tzinfo=UTC)
    t3 = datetime(2026, 6, 20, 10, 0, tzinfo=UTC)
    clock = _MutableClock(t1)

    step1_t1 = json.dumps(
        {
            "blocks": [
                {
                    "turns": "M1",
                    "text": "人有一个秘密偏好：最喜欢喝 ObsidianRoast 蓝山咖啡。",
                    "when": "now",
                    "status": "confirmed",
                }
            ]
        }
    )
    step1_t2 = json.dumps(
        {
            "blocks": [
                {
                    "turns": "M1",
                    "text": "人要求忘掉关于 ObsidianRoast 蓝山咖啡的秘密偏好。",
                    "when": "now",
                    "status": "confirmed",
                    "standing": True,
                    "forgets": ["N1"],
                }
            ]
        }
    )
    step1_t3 = json.dumps(
        {
            "blocks": [
                {
                    "turns": "M1",
                    "text": "人重新确认秘密偏好：确实最喜欢喝 ObsidianRoast 蓝山咖啡。",
                    "when": "now",
                    "status": "confirmed",
                }
            ]
        }
    )

    backend = _ScriptedBitemporalBackend(
        [step1_t1, step1_t2, step1_t3],
        ["咖啡偏好", "忘掉咖啡偏好", "重申咖啡偏好"],
    )
    rt = _runtime(tmp_path, backend, clock=clock)
    try:
        clock.set(t1)
        rt.add(
            {
                "request_id": "f1",
                "user_id": "u1",
                "session_id": "s1",
                "messages": [
                    {
                        "role": "user",
                        "content": "我有个秘密偏好，最喜欢喝 ObsidianRoast 蓝山咖啡。",
                        "timestamp": _ts(t1),
                    },
                    {
                        "role": "assistant",
                        "content": "好的，记下你的 ObsidianRoast 蓝山咖啡偏好。",
                        "timestamp": _ts(t1 + timedelta(seconds=10)),
                    },
                ],
            }
        )
        rt.flush("u1")
        mem_x = rt.core.canonical.load_all()[0]
        assert mem_x.lifecycle is MemoryLifecycle.ACTIVE

        clock.set(t2)
        rt.add(
            {
                "request_id": "f2",
                "user_id": "u1",
                "session_id": "s2",
                "messages": [
                    {
                        "role": "user",
                        "content": "请忘掉我之前说的 ObsidianRoast 蓝山咖啡偏好。",
                        "timestamp": _ts(t2),
                    },
                    {
                        "role": "assistant",
                        "content": "好的，已经忘掉你的蓝山咖啡偏好。",
                        "timestamp": _ts(t2 + timedelta(seconds=10)),
                    },
                ],
            }
        )
        rt.flush("u1")
        assert rt.core.canonical.get(mem_x.memory_id).lifecycle is MemoryLifecycle.ARCHIVED

        clock.set(t3)
        rt.add(
            {
                "request_id": "f3",
                "user_id": "u1",
                "session_id": "s3",
                "messages": [
                    {
                        "role": "user",
                        "content": "还是记下来吧，我确实最喜欢喝 ObsidianRoast 蓝山咖啡。",
                        "timestamp": _ts(t3),
                    },
                    {
                        "role": "assistant",
                        "content": "好的，重新记住你的咖啡偏好。",
                        "timestamp": _ts(t3 + timedelta(seconds=10)),
                    },
                ],
            }
        )
        rt.flush("u1")
        # Physical DB now has mem_x restored back to ACTIVE!
        assert rt.core.canonical.get(mem_x.memory_id).lifecycle is MemoryLifecycle.ACTIVE

        # 1) as_of = T1 + 1m: X readable in full, NO FORGET tombstone!
        res_t1 = rt.search(
            {
                "user_id": "u1",
                "query": "ObsidianRoast 蓝山咖啡",
                "as_of": (t1 + timedelta(minutes=1)).isoformat(),
            }
        )
        out_t1 = "\n".join(i["content"] for i in res_t1["data"])
        assert "ObsidianRoast 蓝山咖啡" in out_t1
        assert lr.FORGET["zh"] not in out_t1

        # 2) as_of = T2 + 1m: X MUST be hard-sealed despite T3 restoring it in physical DB,
        #    and on-demand FORGET tombstone MUST be shown!
        res_t2 = rt.search(
            {
                "user_id": "u1",
                "query": "ObsidianRoast 蓝山咖啡",
                "as_of": (t2 + timedelta(minutes=1)).isoformat(),
            }
        )
        out_t2 = "\n".join(i["content"] for i in res_t2["data"])
        assert "我有个秘密偏好" not in out_t2
        assert "请忘掉我之前说的" not in out_t2
        assert lr.FORGET["zh"] in out_t2

        # 3) as_of = T3 + 1m and default (no as_of): X restored and readable in full!
        res_t3 = rt.search(
            {
                "user_id": "u1",
                "query": "ObsidianRoast 蓝山咖啡",
                "as_of": (t3 + timedelta(minutes=1)).isoformat(),
            }
        )
        out_t3 = "\n".join(i["content"] for i in res_t3["data"])
        assert "ObsidianRoast 蓝山咖啡" in out_t3

        res_now = rt.search({"user_id": "u1", "query": "ObsidianRoast 蓝山咖啡"})
        out_now = "\n".join(i["content"] for i in res_now["data"])
        assert "ObsidianRoast 蓝山咖啡" in out_now
    finally:
        rt.close()


def test_as_of_validation_and_http_400(tmp_path: Path) -> None:
    """Invariant 4: naive ISO-8601 and bad types raise InvalidRequest and return HTTP 400."""
    clock = _MutableClock(datetime(2026, 6, 1, 10, 0, tzinfo=UTC))
    cfg = RuntimeConfig(
        data_dir=tmp_path / "rt",
        host="127.0.0.1",
        port=0,
        compiler={"type": "command", "argv": ["unused"]},
        compile_window={"soft": 2, "hard": 2, "measure": "messages"},
        scene="chat",
        raw_base=True,
        raw_pieces=True,
        line_read={"profile": "elastic"},
    )
    compiler = SemanticCompiler(
        _ScriptedBitemporalBackend([], []), attempts=1, scene="chat", blocks=True
    )
    host = RuntimeHost(lambda: MemoryRuntime(cfg, compiler=compiler, clock=clock))
    server = build_server(cfg, host)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with pytest.raises(InvalidRequest, match="as_of must include timezone"):
            host.search(
                {"user_id": "u1", "query": "hello", "as_of": "2026-06-01 10:00:00"}, None
            )
        for bad in (True, False, "", "not-a-date", float("nan"), float("inf"), ["2026-06-01Z"]):
            with pytest.raises(InvalidRequest):
                host.search({"user_id": "u1", "query": "hello", "as_of": bad}, None)

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/search",
            data=json.dumps(
                {"user_id": "u1", "query": "hello", "as_of": "2026-06-01 10:00:00"}
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(req, timeout=10)
        assert exc_info.value.code == 400
        body = json.loads(exc_info.value.read().decode("utf-8"))
        assert "timezone" in body.get("error", "")
    finally:
        server.shutdown()
        server.server_close()
        host.close()


def test_canonical_is_active_at_invalidated_and_superseded(tmp_path: Path) -> None:
    """Invariant 5: is_active_at / active_ids_at for INVALIDATED & SUPERSEDED."""
    t1 = datetime(2026, 6, 1, 8, 0, tzinfo=UTC)
    t2 = datetime(2026, 6, 10, 8, 0, tzinfo=UTC)
    t3 = datetime(2026, 6, 20, 8, 0, tzinfo=UTC)
    scope = Scope(ScopeDomain.USER, user_id="u_canon")
    core = MemoryCore(tmp_path / "canonical.sqlite")

    class _SimpleSource:
        def __init__(self) -> None:
            self.refs: dict[str, SourceRef] = {}

        def current_ref(self, _scope: Scope, ref: SourceRef) -> SourceRef | None:
            return self.refs.get(ref.source_key)

    src = _SimpleSource()
    ref1 = SourceRef("aml", "s1", "r1:0", t1, fingerprint="fp1")
    ref2 = SourceRef("aml", "s2", "r2:0", t2, fingerprint="fp2")
    ref3 = SourceRef("aml", "s3", "r3:0", t3, fingerprint="fp3")
    src.refs[ref1.source_key] = ref1
    src.refs[ref2.source_key] = ref2
    src.refs[ref3.source_key] = ref3

    clock = _MutableClock(t1)
    admission = core.semantic_admission(sources=src, clock=clock, origin_runtime_id="test")
    try:
        m1 = admission.admit(
            SemanticMemoryCandidate(
                semantic_id="s:1",
                scope=scope,
                content="Original address is Berlin.",
                source_refs=(ref1,),
                compiler_version="v1",
            )
        )
        m_inv = admission.admit(
            SemanticMemoryCandidate(
                semantic_id="s:inv",
                scope=scope,
                content="Temporary note to be invalidated at T2.",
                source_refs=(ref1,),
                compiler_version="v1",
            )
        )
        # At T2: invalidate m_inv (via updated ref1 version), and supersede m1 with m2
        clock.set(t2)
        m2 = admission.admit(
            SemanticMemoryCandidate(
                semantic_id="s:2",
                scope=scope,
                content="Updated address is Munich.",
                source_refs=(ref2,),
                compiler_version="v1",
                supersedes_memory_id=m1.memory_id,
            )
        )
        core.canonical.invalidate_source(scope, ref1, deleted=True, at=t3)

        m1_reloaded = core.canonical.get(m1.memory_id)
        m_inv_reloaded = core.canonical.get(m_inv.memory_id)
        assert m1_reloaded.lifecycle is MemoryLifecycle.SUPERSEDED
        assert m_inv_reloaded.lifecycle is MemoryLifecycle.INVALIDATED

        # At T1: m1 and m_inv were both ACTIVE; m2 did not exist yet
        assert core.canonical.is_active_at(m1_reloaded, t1) is True
        assert core.canonical.is_active_at(m_inv_reloaded, t1) is True
        assert core.canonical.is_active_at(m2, t1) is False
        assert core.canonical.active_ids_at(scope, t1) == {m1.memory_id, m_inv.memory_id}

        # At T2: m1 is SUPERSEDED by m2; m_inv is STILL ACTIVE (invalidated at T3)
        assert core.canonical.is_active_at(m1_reloaded, t2) is False
        assert core.canonical.is_active_at(m2, t2) is True
        assert core.canonical.is_active_at(m_inv_reloaded, t2) is True
        assert core.canonical.active_ids_at(scope, t2) == {m2.memory_id, m_inv.memory_id}

        # At T3: m_inv is INVALIDATED; only m2 is ACTIVE
        assert core.canonical.is_active_at(m_inv_reloaded, t3) is False
        assert core.canonical.active_ids_at(scope, t3) == {m2.memory_id}
    finally:
        core.close()
