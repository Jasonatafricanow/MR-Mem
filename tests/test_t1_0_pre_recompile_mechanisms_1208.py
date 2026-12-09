"""Offline acceptance tests for T1-0 production mechanism fixes and Stage B prompt parity."""

from __future__ import annotations

import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

from mr_mem_aml import moves
from mr_mem_aml.compiler import SemanticCompiler
from mr_mem_aml.config import RuntimeConfig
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
# 2. open_from edge drop fix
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


# ---------------------------------------------------------------------------
# 3. Production policy standing + meta:* handling
# ---------------------------------------------------------------------------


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
# 4. Stage B (a28f138) Step 1 verbatim prompt parity & false-unforget regression
# ---------------------------------------------------------------------------


def test_default_step1_prompts_match_stage_b_verbatim():
    """Default STEP1 / STEP1_TOPIC prompts must match Stage B (a28f138) verbatim
    with no quote-note injection."""
    new_zh = [{"role": "user", "text": "我想确认部署方案。"}]
    new_en = [{"role": "user", "text": "Let us confirm the deployment plan."}]
    plain_zh = ["N1 [2026-12-01 09:00] 人确认了部署方案。"]
    plain_en = ["N1 [2026-12-01 09:00] Person confirmed the deployment plan."]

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
