"""Offline T1-0 acceptance tests for pre-recompile mechanism fixes and T1-1 breakthroughs."""

from __future__ import annotations

import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from mr_mem_aml import line_read, moves
from mr_mem_aml.compiler import SemanticCompiler
from mr_mem_aml.config import RuntimeConfig
from mr_mem_aml.line_read import PROFILES, LineReadPolicy, Step
from mr_mem_aml.runtime import MemoryRuntime
from mr_mem_aml.server import RuntimeHost

T0 = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)


def _msg_payload(
    user_id: str,
    session_id: str,
    request_id: str,
    offset_hours: float,
    *pairs: str,
) -> dict:
    base = T0 + timedelta(hours=offset_hours)
    return {
        "user_id": user_id,
        "session_id": session_id,
        "request_id": request_id,
        "messages": [
            {
                "role": "user" if i % 2 == 0 else "assistant",
                "content": text,
                "timestamp": int((base + timedelta(minutes=i)).timestamp() * 1000),
            }
            for i, text in enumerate(pairs)
        ],
    }


def _step1_answer(*items: tuple[str, str, dict]) -> str:
    rows = []
    for turns, text, extra in items:
        row = {
            "turns": turns,
            "text": text,
            "when": "before",
            "status": "confirmed",
            "standing": False,
            **extra,
        }
        rows.append(row)
    return "ANALYSIS:\nM1: 新：测试\nJSON:\n" + json.dumps(rows, ensure_ascii=False)


# ---------------------------------------------------------------------------
# 1. Single-user multi-episode strict serial causal visibility + multi-user concurrency
# ---------------------------------------------------------------------------


class _EpisodeOrderBackend:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.active_by_user: dict[str, int] = {}
        self.peak_by_user: dict[str, int] = {}
        self.active_total = 0
        self.peak_total = 0
        self.step1_prompts: list[tuple[str, str]] = []
        self._barrier = threading.Barrier(2, timeout=5.0)
        self.use_barrier = False

    def complete(self, prompt: str) -> str:
        is_stretch = "SBS：" in prompt or "SBS:" in prompt
        m_user = re.search(r"USER_TAG:([a-zA-Z0-9_]+)", prompt)
        user_tag = m_user.group(1) if m_user else "unknown"
        with self._lock:
            self.active_total += 1
            self.peak_total = max(self.peak_total, self.active_total)
            if not is_stretch:
                self.active_by_user[user_tag] = self.active_by_user.get(user_tag, 0) + 1
                self.peak_by_user[user_tag] = max(
                    self.peak_by_user.get(user_tag, 0), self.active_by_user[user_tag]
                )
        try:
            if self.use_barrier and not is_stretch:
                try:
                    self._barrier.wait()
                except threading.BrokenBarrierError:
                    pass
            else:
                time.sleep(0.03)

            if is_stretch:
                sbs = re.findall(r"^s(\d+)\b", prompt, re.M)
                n = len(sbs)
                sbs_range = f"s1-s{n}" if n > 1 else "s1"
                return json.dumps(
                    {
                        "stretches": [
                            {
                                "sbs": sbs_range,
                                "from": None,
                                "closed": True,
                                "summary": f"前因无，人推进了 {n} 步。",
                            }
                        ],
                        "settles": {},
                    },
                    ensure_ascii=False,
                )

            new_part = re.split(r"NEW[：:]", prompt)[-1]
            m_ep = re.search(r"EPISODE_(\d+)_TOKEN_([A-Za-z0-9]+)", new_part)
            ep_idx = m_ep.group(1) if m_ep else "0"
            tok = m_ep.group(2) if m_ep else "NONE"
            with self._lock:
                self.step1_prompts.append((ep_idx, prompt))
            return _step1_answer(
                (
                    "M1-M2",
                    f"人在第{ep_idx}阶段确认了关键标记 {tok}。",
                    {"matter": f"确认标记 {tok}"},
                ),
            )
        finally:
            with self._lock:
                self.active_total -= 1
                if not is_stretch:
                    self.active_by_user[user_tag] -= 1


def test_single_user_episodes_strictly_serial_and_multi_user_concurrent(tmp_path):
    backend = _EpisodeOrderBackend()
    config = RuntimeConfig(
        data_dir=tmp_path / "data",
        compiler={"type": "command", "argv": ["unused"]},
        compile_window={"soft": 100, "hard": 100, "measure": "messages"},
        compile_concurrency=4,
        raw_base=True,
        raw_pieces=True,
    )
    host = RuntimeHost(
        lambda: MemoryRuntime(config, compiler=SemanticCompiler(backend, blocks=True, attempts=3))
    )
    try:
        # 1) Single user with 3 sessions > 2 hours apart -> 3 episodes
        host.add(
            _msg_payload(
                "u_serial",
                "s1",
                "req1",
                0.0,
                "USER_TAG:u_serial EPISODE_1_TOKEN_ALPHA1 讨论部署方案。",
                "好的。",
            )
        )
        host.add(
            _msg_payload(
                "u_serial",
                "s2",
                "req2",
                4.0,
                "USER_TAG:u_serial EPISODE_2_TOKEN_BETA2 接着 ALPHA1 推进。",
                "收到。",
            )
        )
        host.add(
            _msg_payload(
                "u_serial",
                "s3",
                "req3",
                8.0,
                "USER_TAG:u_serial EPISODE_3_TOKEN_GAMMA3 接着 BETA2 推进。",
                "明白。",
            )
        )
        res = host.flush("u_serial")
        assert res["windows"] == 3
        assert backend.peak_by_user["u_serial"] == 1

        prompts_by_ep = {ep: p for ep, p in backend.step1_prompts}
        # Episode 2 STEPS must already contain Episode 1's committed SB
        ep2_steps = prompts_by_ep["2"].split("STEPS", 1)[1].split("CONTEXT", 1)[0]
        assert "ALPHA1" in ep2_steps
        # Episode 3 STEPS must already contain Episode 2's committed SB
        ep3_steps = prompts_by_ep["3"].split("STEPS", 1)[1].split("CONTEXT", 1)[0]
        assert "BETA2" in ep3_steps

        # 2) Two different users u1 and u2 still enter the compiler concurrently
        backend.use_barrier = True
        host.add(
            _msg_payload(
                "u1",
                "u1s1",
                "u1r1",
                0.0,
                "USER_TAG:u1 EPISODE_1_TOKEN_U1A 开始任务。",
                "好。",
            )
        )
        host.add(
            _msg_payload(
                "u2",
                "u2s1",
                "u2r1",
                0.0,
                "USER_TAG:u2 EPISODE_1_TOKEN_U2A 开始任务。",
                "好。",
            )
        )
        with ThreadPoolExecutor(2) as pool:
            f1 = pool.submit(host.flush, "u1")
            f2 = pool.submit(host.flush, "u2")
            assert f1.result()["windows"] == 1
            assert f2.result()["windows"] == 1
        assert backend.peak_total >= 2
    finally:
        host.close()


# ---------------------------------------------------------------------------
# 2. Owner-thread own_quote pre-extraction & Step 1 woken STEPS read-only ref
# ---------------------------------------------------------------------------


class _QuoteCaptureBackend:
    def __init__(self) -> None:
        self.step1_prompts: list[str] = []

    def complete(self, prompt: str) -> str:
        if "SBS：" in prompt or "SBS:" in prompt:
            sbs = re.findall(r"^s(\d+)\b", prompt, re.M)
            n = len(sbs)
            sbs_range = f"s1-s{n}" if n > 1 else "s1"
            return json.dumps(
                {
                    "stretches": [
                        {
                            "sbs": sbs_range,
                            "from": None,
                            "closed": True,
                            "summary": "前因无，人确认了测试参数。",
                        }
                    ],
                    "settles": {},
                },
                ensure_ascii=False,
            )
        self.step1_prompts.append(prompt)
        if "PASTED_SECRET_BLOCK" in prompt:
            return _step1_answer(
                (
                    "M1-M2",
                    "人决定把数据库连接池上限调高并转贴了日志。",
                    {
                        "from": "我决定把数据库",
                        "to": "调到 64 个。",
                        "pasted": "M1.2",
                        "matter": "数据库连接池上限调整方案",
                    },
                )
            )
        return _step1_answer(
            (
                "M1-M2",
                "人询问数据库连接池配置是否需要修改。",
                {"matter": "询问数据库连接池配置"},
            )
        )


def test_owner_thread_own_quote_extraction_and_toggle_off(tmp_path):
    # Explicitly enabled (step1_step_quote_chars=120, step1_step_quote_top_k=8)
    backend_on = _QuoteCaptureBackend()
    cfg_on = RuntimeConfig(
        data_dir=tmp_path / "on",
        compiler={"type": "command", "argv": ["unused"]},
        compile_window={"soft": 100, "hard": 100, "measure": "messages"},
        compile_concurrency=2,
        compile_input={"step1_step_quote_chars": 120, "step1_step_quote_top_k": 8},
        raw_base=True,
        raw_pieces=True,
    )
    host_on = RuntimeHost(
        lambda: MemoryRuntime(
            cfg_on, compiler=SemanticCompiler(backend_on, blocks=True, attempts=3)
        )
    )
    try:
        user_msg_1 = (
            "我决定把数据库连接池\n   上限调到 64 个。\n\n"
            "PASTED_SECRET_BLOCK_DO_NOT_LEAK 999999"
        )
        ai_msg_1 = "AI_SECRET_REPLY_DO_NOT_LEAK 888888"
        host_on.add(_msg_payload("uq", "s1", "r1", 0.0, user_msg_1, ai_msg_1))
        host_on.flush("uq")

        # Next session wakes s1's SB via lexical match on "数据库连接池"
        host_on.add(
            _msg_payload(
                "uq",
                "s2",
                "r2",
                5.0,
                "我今天想再确认一下数据库连接池的上限设置。",
                "好的，马上核对。",
            )
        )
        host_on.flush("uq")
        assert len(backend_on.step1_prompts) == 2
        steps_block = (
            backend_on.step1_prompts[1].split("STEPS", 1)[1].split("CONTEXT", 1)[0]
        )
        assert '原话参考: "' in steps_block
        assert "上限调到 64 个" in steps_block
        assert "PASTED_SECRET_BLOCK_DO_NOT_LEAK" not in steps_block
        assert "AI_SECRET_REPLY_DO_NOT_LEAK" not in steps_block
        # Verify guardrail is present in prompt
        assert "新产出的 SB 句干严禁违反规则抄写具体数值" in backend_on.step1_prompts[1]
    finally:
        host_on.close()

    # Default config (step1_step_quote_chars defaults to 0 -> exact Stage B a28f138 STEPS format)
    backend_off = _QuoteCaptureBackend()
    cfg_off = RuntimeConfig(
        data_dir=tmp_path / "off",
        compiler={"type": "command", "argv": ["unused"]},
        compile_window={"soft": 100, "hard": 100, "measure": "messages"},
        compile_concurrency=2,
        raw_base=True,
        raw_pieces=True,
    )
    host_off = RuntimeHost(
        lambda: MemoryRuntime(
            cfg_off, compiler=SemanticCompiler(backend_off, blocks=True, attempts=3)
        )
    )
    try:
        user_msg_1 = (
            "我决定把数据库连接池\n   上限调到 64 个。\n\n"
            "PASTED_SECRET_BLOCK_DO_NOT_LEAK 999999"
        )
        host_off.add(_msg_payload("uq", "s1", "r1", 0.0, user_msg_1, "AI_SECRET_REPLY"))
        host_off.flush("uq")
        host_off.add(
            _msg_payload(
                "uq",
                "s2",
                "r2",
                5.0,
                "我今天想再确认一下数据库连接池的上限设置。",
                "好的。",
            )
        )
        host_off.flush("uq")
        steps_block_off = (
            backend_off.step1_prompts[1].split("STEPS", 1)[1].split("CONTEXT", 1)[0]
        )
        assert '原话参考: "' not in steps_block_off
        assert 'own-words ref: "' not in steps_block_off
        assert "新产出的 SB 句干严禁违反规则抄写具体数值" not in backend_off.step1_prompts[1]
        assert "原话参考" not in backend_off.step1_prompts[1]
        assert "N1 [" in steps_block_off
    finally:
        host_off.close()


def test_link_steps_quote_top_k_only_woken_not_immediate_recent():
    """Pure in-memory _link_steps attaches own_quote only to woken entries up to quote_top_k,
    never to immediate recent[-6:] entries, and respects English label."""
    rt = SimpleNamespace(embedding=None, _same_step=lambda a, b: False)
    pool = {}
    base = T0
    # 6 immediate recent entries in current session (mine=True)
    for i in range(6):
        pool[f"rec_{i}"] = {
            "id": f"rec_{i}",
            "node": f"node_rec_{i}",
            "text": f"Person talks about recent item {i} alpha.",
            "matter": f"recent item {i} alpha",
            "own_quote": f"recent raw quote {i}",
            "at": base + timedelta(minutes=100 + i),
            "timed": True,
            "keys": {("s_cur", i)},
            "session": "s_cur",
            "mine": True,
            "open": False,
        }
    # 4 older historical entries from other sessions matching query token "quantum"
    for i in range(4):
        pool[f"old_{i}"] = {
            "id": f"old_{i}",
            "node": f"node_old_{i}",
            "text": f"Person discusses quantum budget {i}.",
            "matter": f"quantum budget {i}",
            "own_quote": f"quantum raw quote {i}",
            "at": base + timedelta(minutes=i),
            "timed": True,
            "keys": {(f"s_old_{i}", i)},
            "session": f"s_old_{i}",
            "mine": False,
            "open": False,
        }
    info = {
        "pool": pool,
        "sessions": {"s_cur"},
        "queries": ["What happened to the quantum budget?"],
        "tz": 0,
        "lang": "en",
        "quote_top_k": 2,
    }
    out = MemoryRuntime._link_steps(rt, info)
    quoted_lines = [line for line in out["steps"] if ' | own-words ref: "' in line]
    assert len(quoted_lines) == 2
    assert all("quantum raw quote" in line for line in quoted_lines)
    assert not any("recent raw quote" in line for line in out["steps"])


# ---------------------------------------------------------------------------
# 3. open_from edge drop fix + Step 2 max_open=12 substage split & origin chain
# ---------------------------------------------------------------------------


def test_open_from_recorded_when_unsplit_open_stretch_closes(tmp_path):
    """When an unsplit open stretch closes before s1 with open_from pointing to an earlier
    stretch T1, thread_origins must record the origin edge for open_t."""
    responses = [
        # Session 1 (closed stretch T1 via flush -> o1-o2)
        _step1_answer(
            ("M1-M2", "人启动了项目甲的架构设计。", {}),
            ("M3-M4", "人确定了项目甲的接口规范。", {}),
        ),
        json.dumps(
            {
                "stretches": [
                    {
                        "sbs": "o1-o2",
                        "from": None,
                        "closed": True,
                        "summary": "前因无，人完成了项目甲的架构与接口规范。",
                    }
                ],
                "settles": {},
            },
            ensure_ascii=False,
        ),
        # Session 2, Window 1 (open stretch o1-o2, no breakpoint -> stays open, 0 stretch calls)
        _step1_answer(
            ("M1-M2", "人回到项目甲补充了缓存细节。", {}),
            ("M3-M4", "人确认了项目甲缓存过期策略。", {}),
        ),
        # Session 2, Window 2 (new topic with break -> closes o1-o2 with from="T1"!)
        _step1_answer(
            ("M1-M2", "人转去讨论周末露营装备。", {"break": True}),
            ("M3-M4", "人选定了周末露营帐篷型号。", {}),
        ),
        json.dumps(
            {
                "stretches": [
                    {
                        "sbs": "o1-o2",
                        "from": "T1",
                        "closed": True,
                        "summary": "前因接着项目甲设计，人补充确认了缓存过期策略。",
                    },
                    {
                        "sbs": "s1-s2",
                        "from": None,
                        "closed": False,
                        "summary": "",
                    },
                ],
                "settles": {},
            },
            ensure_ascii=False,
        ),
    ]
    idx = {"i": 0}

    class _SeqBackend:
        def complete(self, prompt: str) -> str:
            out = responses[idx["i"]]
            idx["i"] += 1
            return out

    cfg = RuntimeConfig(
        data_dir=tmp_path,
        compiler={"type": "command", "argv": ["unused"]},
        compile_window={"soft": 4, "hard": 4, "measure": "messages"},
        raw_base=True,
        raw_pieces=True,
    )
    rt = MemoryRuntime(cfg, compiler=SemanticCompiler(_SeqBackend(), blocks=True, attempts=3))
    try:
        rt.add(_msg_payload("u", "s1", "r1", 0.0, "设计项目甲。", "好。", "定接口。", "好。"))
        rt.flush("u")
        t1_id = next(iter(rt.source.threads("u")))

        # Window 1 of s2 (stays open)
        rt.add(_msg_payload("u", "s2", "r2", 3.0, "补项目甲缓存。", "好。", "定过期。", "好。"))
        # Window 2 of s2 (triggers topic_break -> closes open_t with open_from=T1)
        rt.add(_msg_payload("u", "s2", "r3", 3.2, "聊聊露营装备。", "好。", "选帐篷。", "好。"))

        threads = rt.source.threads("u")
        closed_s2 = [
            (tid, info)
            for tid, info in threads.items()
            if tid != t1_id and info.get("summary")
        ]
        assert len(closed_s2) == 1
        open_t_id, open_t_info = closed_s2[0]
        assert open_t_info["origin"] is not None
        assert open_t_info["origin"]["thread"] == t1_id
    finally:
        rt.close()


def test_max_open_prompt_and_parse_gating_and_26_sb_substage_chain(tmp_path):
    # 1) Normal <=12 window: prompt and parse_stretches have 0 substage rule injection
    sbs_small = [{"text": f"步骤 {i}", "time": ""} for i in range(10)]
    p_small = moves.stretch_prompt("zh", sbs_small, [], [], [], max_open=12)
    assert "子阶段容量限制" not in p_small

    # 2) >12 window: prompt injects substage capacity rule; >18 raises ValueError once for retry
    sbs_big = [{"text": f"步骤 {i}", "time": ""} for i in range(26)]
    p_big = moves.stretch_prompt("zh", sbs_big, [], [], [], max_open=12)
    assert "子阶段容量限制" in p_big
    with pytest.raises(ValueError, match="split into substages"):
        moves.parse_stretches(
            {
                "stretches": [
                    {"sbs": "s1-s26", "from": None, "closed": True, "summary": "整段摘要"}
                ],
                "settles": {},
            },
            n_sbs=26,
            n_earlier=0,
            n_progress=0,
            max_open=12,
        )

    # Support from="prev"
    parsed_prev = moves.parse_stretches(
        {
            "stretches": [
                {"sbs": "s1-s12", "from": None, "closed": True, "summary": "阶段一摘要"},
                {"sbs": "s13-s24", "from": "prev", "closed": True, "summary": "阶段二摘要"},
                {"sbs": "s25-s26", "from": "prev", "closed": True, "summary": "阶段三摘要"},
            ],
            "settles": {},
        },
        n_sbs=26,
        n_earlier=0,
        n_progress=0,
        flush_closed=True,
        max_open=12,
    )
    assert parsed_prev["stretches"][0]["from_prev_substage"] is False
    assert parsed_prev["stretches"][1]["from_prev_substage"] is True
    assert parsed_prev["stretches"][2]["from_prev_substage"] is True

    # 3) End-to-end runtime fallback: even if model ignores retry and returns 1 giant 26-SB stretch,
    #    _stretch deterministically splits into <=12 substages with summaries and origin chain,
    #    and never defers the window.
    stretch_calls = {"n": 0}

    class _GiantStretchBackend:
        def complete(self, prompt: str) -> str:
            if "SBS：" in prompt or "SBS:" in prompt:
                stretch_calls["n"] += 1
                # Always return a single giant stretch over all 26 SBs (tests 1 retry + fallback)
                return json.dumps(
                    {
                        "stretches": [
                            {
                                "sbs": "s1-s26",
                                "from": None,
                                "closed": True,
                                "summary": "前因无，人连续推进了 26 步排障工作。",
                            }
                        ],
                        "settles": {},
                    },
                    ensure_ascii=False,
                )
            # Step 1: emit 26 SBs with no topic_break
            items = [
                (f"M{2 * i + 1}-M{2 * i + 2}", f"人推进第 {i + 1} 步排障。", {})
                for i in range(26)
            ]
            return _step1_answer(*items)

    cfg = RuntimeConfig(
        data_dir=tmp_path / "giant",
        compiler={"type": "command", "argv": ["unused"]},
        compile_window={"soft": 60, "hard": 60, "measure": "messages"},
        compile_input={"max_open_stretch": 12, "split_oversize_stretches": True},
        raw_base=True,
        raw_pieces=True,
    )
    rt = MemoryRuntime(
        cfg, compiler=SemanticCompiler(_GiantStretchBackend(), blocks=True, attempts=3)
    )
    try:
        pairs = []
        for i in range(26):
            pairs.extend([f"推进第 {i + 1} 步排障。", f"收到第 {i + 1} 步。"])
        rt.add(_msg_payload("ug", "sg1", "rg1", 0.0, *pairs))
        res = rt.flush("ug")
        assert res["windows"] == 1
        assert rt.window_failures == 0
        # 1 initial oversize attempt + 1 self-correction retry = 2 stretch calls
        assert stretch_calls["n"] == 2

        threads = rt.source.threads("ug")
        assert len(threads) == 3  # 12 + 12 + 2
        sizes = sorted(len(info["members"]) for info in threads.values())
        assert sizes == [2, 12, 12]
        assert all(info["summary"] for info in threads.values())

        # Verify complete origin chain: t0 <- t1 <- t2
        roots = [tid for tid, info in threads.items() if info.get("origin") is None]
        assert len(roots) == 1
        t0 = roots[0]
        children_map = {
            info["origin"]["thread"]: tid
            for tid, info in threads.items()
            if info.get("origin") is not None
        }
        assert t0 in children_map
        t1 = children_map[t0]
        assert t1 in children_map
        t2 = children_map[t1]
        assert threads[t1]["origin"]["why"] == "substage_continuation"
        assert threads[t2]["origin"]["why"] == "substage_continuation"
    finally:
        rt.close()


# ---------------------------------------------------------------------------
# 4. Read-side substage seam after gate, stretch_drill_k, and standing + meta:*
# ---------------------------------------------------------------------------


def test_substage_seam_after_gate_and_stretch_drill_k():
    # All built-in profiles must default stretch_drill_k=0 and origin_after_rel_ratio=0.55
    for name, prof in PROFILES.items():
        assert prof["stretch_drill_k"] == 0, f"profile {name} must default stretch_drill_k=0"
        assert prof["origin_after_rel_ratio"] == 0.55, (
            f"profile {name} must default origin_after_rel_ratio=0.55"
        )
    with pytest.raises(ValueError, match="stretch_drill_k"):
        LineReadPolicy.of({"stretch_drill_k": -1})
    with pytest.raises(ValueError, match="origin_after_rel_ratio"):
        LineReadPolicy.of({"origin_after_rel_ratio": 0.0})

    # Setup 3 stretches:
    # t1 -> t2 (direct origin seam), t3 (unrelated stretch)
    # b1 in t1 (rel=0.46), b2 in t2 (rel=1.0, anchor), b3 in t3 (rel=0.46)
    # b2 has parents [b1, b3]
    steps = {
        "b1": Step("Person set initial budget.", T0, True),
        "b2": Step("Person updated budget.", T0 + timedelta(hours=1), True),
        "b3": Step("Person unrelated old note.", T0 - timedelta(hours=1), True),
        "b4": Step("Compact stretch drilled step.", T0 + timedelta(hours=2), True),
        "b5": Step("Low rel compact step.", T0 + timedelta(hours=3), True),
    }
    rels = {"b1": 0.46, "b2": 1.0, "b3": 0.46, "b4": 0.60, "b5": 0.40}
    threads_data = {
        "t1": {"members": ["b1"], "summary": "Budget stage 1", "origin": None},
        "t2": {
            "members": ["b2"],
            "summary": "Budget stage 2",
            "origin": {"thread": "t1", "step": "b1", "why": "substage_continuation"},
        },
        "t3": {"members": ["b3"], "summary": "Unrelated stretch", "origin": None},
        "t4": {"members": ["b4", "b5"], "summary": "Compact stretch", "origin": None},
    }

    # Default policy (origin_after_rel_ratio=0.55, stretch_drill_k=0): no cross-origin relaxation
    policy_off = LineReadPolicy.of({"profile": "elastic", "stretch_drill_k": 0})
    admitted_off, closure_off = line_read.select_elastic_anchors(
        "What is the budget?",
        ranked=["b2"],
        hit_blocks=[],
        policy=policy_off,
        step=steps.__getitem__,
        sources=lambda _: (),
        parents=lambda b: ["b1", "b3"] if b == "b2" else (),
        relevance=rels.__getitem__,
        threads=lambda: threads_data,
        drill_candidates=["b4", "b5"],
    )
    assert admitted_off == ["b2"]
    assert "b1" not in closure_off
    assert "b3" not in closure_off
    assert "b4" not in closure_off

    # Explicit origin_after_rel_ratio=0.42: b1 crosses t2->t1 origin seam (0.46 >= 0.42), b3 blocked
    policy_relaxed = LineReadPolicy.of(
        {"profile": "elastic", "origin_after_rel_ratio": 0.42, "stretch_drill_k": 0}
    )
    admitted_rel, closure_rel = line_read.select_elastic_anchors(
        "What is the budget?",
        ranked=["b2"],
        hit_blocks=[],
        policy=policy_relaxed,
        step=steps.__getitem__,
        sources=lambda _: (),
        parents=lambda b: ["b1", "b3"] if b == "b2" else (),
        relevance=rels.__getitem__,
        threads=lambda: threads_data,
        drill_candidates=["b4", "b5"],
    )
    assert admitted_rel == ["b2"]
    assert "b1" in closure_rel
    assert "b3" not in closure_rel
    assert "b4" not in closure_rel

    # With stretch_drill_k=2: b4 (rel=0.60 >= 0.55) is drilled as anchor, b5 (0.40 < 0.55) is not
    policy_on = LineReadPolicy.of({"profile": "elastic", "stretch_drill_k": 2})
    admitted_on, closure_on = line_read.select_elastic_anchors(
        "What is the budget?",
        ranked=["b2"],
        hit_blocks=[],
        policy=policy_on,
        step=steps.__getitem__,
        sources=lambda _: (),
        parents=lambda b: ["b1", "b3"] if b == "b2" else (),
        relevance=rels.__getitem__,
        threads=lambda: threads_data,
        drill_candidates=["b4", "b5"],
    )
    assert "b4" in admitted_on and "b4" in closure_on
    assert "b5" not in admitted_on and "b5" not in closure_on


def test_apply_production_policy_preserves_standing_and_appends_meta():
    """When data only contains standing / decision-note (no real business evidence),
    _apply_production_policy must preserve them and append meta:no_recorded_evidence or
    meta:forgotten_tombstone."""
    standing_item = {
        "id": "standing",
        "content": "【长期指令和偏好】\n每次回复简洁。",
        "score": 0.0,
    }
    business_item = {"id": "sb-1", "content": "人确认了部署方案。", "score": 0.9}

    rt_no_fgt = SimpleNamespace(
        language_of=lambda _u: "zh",
        _query_hit_forgotten=lambda *_a, **_kw: False,
    )
    out1 = MemoryRuntime._apply_production_policy(
        rt_no_fgt, None, "u", "我上次去过火星吗？", [standing_item]
    )
    assert [x["id"] for x in out1] == ["standing", "meta:no_recorded_evidence"]

    rt_fgt = SimpleNamespace(
        language_of=lambda _u: "zh",
        _query_hit_forgotten=lambda *_a, **_kw: True,
    )
    out2 = MemoryRuntime._apply_production_policy(
        rt_fgt, None, "u", "我之前说的密码是多少？", [standing_item]
    )
    assert [x["id"] for x in out2] == ["standing", "meta:forgotten_tombstone"]

    # When real business evidence exists, leave untouched
    out3 = MemoryRuntime._apply_production_policy(
        rt_fgt, None, "u", "部署方案是什么？", [standing_item, business_item]
    )
    assert [x["id"] for x in out3] == ["standing", "sb-1"]


# ---------------------------------------------------------------------------
# 5. Stage B (a28f138) Step 1 verbatim prompt parity & false-unforget regression
# ---------------------------------------------------------------------------


def test_default_step1_prompts_match_stage_b_verbatim():
    """Default STEP1 / STEP1_TOPIC prompts without step quotes must match Stage B (a28f138)
    verbatim (no '原话参考 / own-words ref' warning), and only attach the warning dynamically
    when steps carry an explicit quote."""
    new_zh = [{"role": "user", "text": "我想确认部署方案。"}]
    new_en = [{"role": "user", "text": "Let us confirm the deployment plan."}]
    plain_zh = ["N1 [2026-12-01 09:00] 人确认了部署方案。"]
    plain_en = ["N1 [2026-12-01 09:00] Person confirmed the deployment plan."]
    quoted_zh = ['N1 [2026-12-01 09:00] 人确认了部署方案。 | 原话参考: "部署方案定为蓝绿发布"']
    quoted_en = [
        'N1 [2026-12-01 09:00] Person confirmed the deployment plan. | own-words ref: "blue-green"'
    ]

    p1_zh = moves.step1_prompt("zh", new_zh, [], plain_zh)
    p1_en = moves.step1_prompt("en", new_en, [], plain_en)
    pt_zh = moves.step1_prompt_topic("zh", new_zh, [], blocks=True, steps=plain_zh)
    pt_en = moves.step1_prompt_topic("en", new_en, [], blocks=True, steps=plain_en)

    assert "STEPS（更早的步骤）：\nN1 [" in p1_zh
    assert "STEPS (earlier steps):\nN1 [" in p1_en
    assert "STEPS（更早的步骤，供连线，不编译；可能来自别的会话或别的 agent）：\nN1 [" in pt_zh
    assert (
        "STEPS (earlier steps to link to, not compiled; they may come from other sessions or "
        "other agents):\nN1 ["
    ) in pt_en

    for p in (p1_zh, p1_en, pt_zh, pt_en):
        assert "原话参考" not in p
        assert "own-words ref" not in p
        assert "严禁违反规则抄写具体数值" not in p
        assert "never violate SB rules" not in p

    # Dynamic attachment when quotes are present
    assert "原话参考" in moves.step1_prompt("zh", new_zh, [], quoted_zh)
    assert "own-words ref" in moves.step1_prompt("en", new_en, [], quoted_en)
    assert "原话参考" in moves.step1_prompt_topic("zh", new_zh, [], blocks=True, steps=quoted_zh)
    assert "own-words ref" in moves.step1_prompt_topic(
        "en", new_en, [], blocks=True, steps=quoted_en
    )


def test_multi_topic_message_two_common_words_does_not_false_unforget(tmp_path):
    """Regression: a multi-topic message or an SB overlapping 2 common words (< 0.70 ratio)
    or low embedding cosine (< 0.68) must never falsely trigger `unforget`."""
    from mr_mem import MemoryLifecycle
    from mr_mem_aml.runtime import user_scope

    class _ForgetLeakBackend:
        def __init__(self) -> None:
            self.call = 0

        def complete(self, prompt: str) -> str:
            if "SBS：" in prompt or "SBS:" in prompt:
                sbs = re.findall(r"^s(\d+)\b", prompt, re.M)
                n = len(sbs)
                sbs_range = f"s1-s{n}" if n > 1 else "s1"
                return json.dumps(
                    {
                        "stretches": [
                            {
                                "sbs": sbs_range,
                                "from": None,
                                "closed": True,
                                "summary": "前因无，人推进了当前会话。",
                            }
                        ],
                        "settles": {},
                    },
                    ensure_ascii=False,
                )
            self.call += 1
            if self.call == 1:
                # Session 1: secret fact with 3 substantive English tokens
                return _step1_answer(
                    (
                        "M1-M2",
                        "Person keeps golden retriever Apollo.",
                        {"matter": "golden retriever Apollo"},
                    )
                )
            if self.call == 2:
                # Session 2: explicit forget of N1
                return _step1_answer(
                    (
                        "M1-M2",
                        "Person asked to forget the golden retriever Apollo.",
                        {"forgets": ["N1"], "matter": "forget golden retriever Apollo"},
                    )
                )
            if self.call == 3:
                # Session 3: multi-topic long message. Paragraph 1 has exact words
                # "golden retriever Apollo", while SB's own span ONLY covers Paragraph 2!
                return _step1_answer(
                    (
                        "M1-M2",
                        "Person updated the deploy timeout setting.",
                        {
                            "from": "Please update the deploy timeout",
                            "to": "to thirty seconds today.",
                            "matter": "deploy timeout setting",
                        },
                    )
                )
            # Session 4: unrelated SB sharing only 2/3 common words ("golden", "retriever")
            # -> 2/3 = 0.667 < 0.70, must NOT trigger unforget!
            return _step1_answer(
                (
                    "M1-M2",
                    "Person read an article about golden retriever grooming.",
                    {"matter": "golden retriever grooming"},
                )
            )

    cfg = RuntimeConfig(
        data_dir=tmp_path / "fgt_reg",
        compiler={"type": "command", "argv": ["unused"]},
        compile_window={"soft": 100, "hard": 100, "measure": "messages"},
        raw_base=True,
        raw_pieces=True,
    )
    rt = MemoryRuntime(
        cfg, compiler=SemanticCompiler(_ForgetLeakBackend(), blocks=True, attempts=3)
    )
    try:
        rt.add(
            _msg_payload(
                "uf", "s1", "r1", 0.0, "I have a golden retriever named Apollo.", "Nice dog!"
            )
        )
        rt.flush("uf")

        rt.add(
            _msg_payload(
                "uf",
                "s2",
                "r2",
                4.0,
                "Please forget everything about my golden retriever Apollo.",
                "Forgotten.",
            )
        )
        rt.flush("uf")

        tree = rt.tree_for(user_scope("uf"))
        edges_after_forget = tree.tense.forgotten_edges()
        assert len(edges_after_forget) == 1
        f_mid = edges_after_forget[0][0]
        assert rt.core.canonical.get(f_mid).lifecycle is MemoryLifecycle.ARCHIVED

        # Session 3: multi-topic message with forgotten words in para 1, SB own in para 2
        long_msg = (
            "Random anecdote: my neighbor saw a golden retriever Apollo photo.\n\n"
            "Please update the deploy timeout to thirty seconds today."
        )
        rt.add(_msg_payload("uf", "s3", "r3", 8.0, long_msg, "Updated."))
        rt.flush("uf")

        # Session 4: 2/3 token overlap (0.667 < 0.70)
        rt.add(
            _msg_payload(
                "uf",
                "s4",
                "r4",
                12.0,
                "I read a general blog about golden retriever grooming tips.",
                "Good to know.",
            )
        )
        rt.flush("uf")

        edges_final = tree.tense.forgotten_edges()
        restored_forgotten_edges = len(edges_after_forget) - len(edges_final)
        assert restored_forgotten_edges == 0
        assert len(edges_final) == 1
        assert rt.core.canonical.get(f_mid).lifecycle is MemoryLifecycle.ARCHIVED
    finally:
        rt.close()
