"""Regression tests for the 7 production kernel fixes caught during SLQ v3.0 / v3.1 audits."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from mr_mem_aml.truespan.service import TrueSpanV41Service


def test_tree_mount_profile_mode_auto_does_not_raise_type_error(tmp_path: Path) -> None:
    """Calling tree_mount with default profile_mode='auto' resolves profile cleanly."""
    svc = TrueSpanV41Service(
        sqlite_path=tmp_path / "tree_auto.sqlite",
        compile_profile="work",
    )
    try:
        svc.add(
            {
                "request_id": "tm-auto-1",
                "session_id": "s_tm_1",
                "messages": [
                    {
                        "role": "user",
                        "speaker": "User",
                        "timestamp": "2026-09-01T09:00:00Z",
                        "content": "ColdChainHub 的 sync_worker.py 心跳超时间隔收敛到 45 秒。",
                    }
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "new",
                            "anchors": ["user"],
                            "text": "ColdChainHub sync_worker.py 心跳超时间隔收敛至新阈值",
                            "facets": ["ColdChainHub", "sync_worker.py"],
                        }
                    ],
                },
            }
        )
        res_default = svc.tree_mount({"query": "sync_worker.py 心跳超时"})
        res_auto = svc.tree_mount({"query": "sync_worker.py 心跳超时", "profile_mode": "auto"})
        assert isinstance(res_default, dict)
        assert isinstance(res_auto, dict)
        assert "matched" in res_auto
    finally:
        svc.close()


def test_sleep_prepare_done_persists_project_tree_nodes(tmp_path: Path) -> None:
    """Completing two-stage sleep_prepare to stage='done' persists project_tree_nodes."""
    svc = TrueSpanV41Service(
        sqlite_path=tmp_path / "sleep_persist.sqlite",
        compile_profile="work",
    )
    try:
        for i in range(1, 4):
            msg = f"ColdChainHub 第 {i} 轮排查确认 sync_worker.py 队列积压与心跳参数。"
            sb_txt = f"ColdChainHub sync_worker.py 第 {i} 轮排查与心跳治理记录"
            svc.add(
                {
                    "request_id": f"sp-node-{i}",
                    "session_id": f"s_proj_{i}",
                    "messages": [
                        {
                            "role": "user",
                            "speaker": "User",
                            "timestamp": f"2026-09-0{i}T09:00:00Z",
                            "content": msg,
                        }
                    ],
                    "inline_proposal": {
                        "v": 1,
                        "items": [
                            {
                                "action": "new",
                                "anchors": ["user"],
                                "text": sb_txt,
                                "facets": ["ColdChainHub", "sync_worker.py"],
                            }
                        ],
                    },
                }
            )
        assert svc.get_project_tree_store().load_nodes() == []

        prep = svc.sleep_prepare(
            {"discover_inspirations": False, "discover_tree_sops": True, "max_tasks": 8}
        )
        assert prep["stage"] in ("done", "tree_scar_sop")
        if prep["stage"] == "done":
            assert len(svc.get_project_tree_store().load_nodes()) >= 1
    finally:
        svc.close()


def test_forget_tombstones_scrub_cjk_forgotten_entities(tmp_path: Path) -> None:
    """forget_tombstones must redact forgotten CJK proper nouns instead of echoing them."""
    svc = TrueSpanV41Service(
        sqlite_path=tmp_path / "tombstone_cjk.sqlite",
        compile_profile="companion",
    )
    try:
        r_seed = svc.add(
            {
                "request_id": "tomb-seed",
                "session_id": "s_tomb_1",
                "messages": [
                    {
                        "role": "user",
                        "speaker": "User",
                        "timestamp": "2026-08-01T09:00:00Z",
                        "content": "随手暂存一条传闻：海湾精密九月可能并购星澜微电。",
                    }
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "new",
                            "anchors": ["user"],
                            "text": "暂存关于海湾精密并购星澜微电的未证实传闻",
                            "facets": ["海湾精密"],
                        }
                    ],
                },
            }
        )
        target_id = r_seed["touched_ids"][0]
        svc.add(
            {
                "request_id": "tomb-fgt",
                "session_id": "s_tomb_2",
                "messages": [
                    {
                        "role": "user",
                        "speaker": "User",
                        "timestamp": "2026-08-10T09:00:00Z",
                        "content": "海湾精密澄清了传闻，彻底抹除封存关于并购星澜微电的不实消息。",
                    }
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "forgets",
                            "anchors": ["user"],
                            "forgets": [target_id],
                            "text": "明确要求彻底抹除封存关于海湾精密并购星澜微电的不实消息",
                        }
                    ],
                },
            }
        )
        res = svc.search(
            {
                "query": "海湾精密并购星澜微电的传闻还留着吗",
                "preset": "v4.1_interactive",
                "include_spans": True,
            }
        )
        assert len(res["forget_tombstones"]) >= 1
        for tb in res["forget_tombstones"]:
            assert tb["text"].startswith("[FORGET]")
            assert "星澜微电" not in tb["text"]
            assert "[REDACTED]" in tb["text"]
    finally:
        svc.close()


def test_colocated_assistant_echo_preserves_sibling_user_numbers(tmp_path: Path) -> None:
    """Sealed assistant echo must not redact sibling user numbers; 2-char CJK secrets redact."""
    svc = TrueSpanV41Service(
        sqlite_path=tmp_path / "coloc_echo.sqlite",
        compile_profile="companion",
    )
    try:
        user_msg = (
            "吧台意式磨豆机刀盘间距固定在 0.28 毫米，"
            "团子罐头干物质磷卡在 0.7% 以下。\n\n"
            "另外表弟铁盒临时密码是 8462-Q，旧联络人代号是青雀。"
        )
        asst_msg = (
            "已登记磨豆机间距 0.28 毫米与罐头磷含量 0.7% 以下；"
            "同时备注了铁盒密码 8462-Q 及联络人青雀。"
        )
        r_seed = svc.add(
            {
                "request_id": "echo-seed",
                "session_id": "s_echo",
                "messages": [
                    {
                        "role": "user",
                        "speaker": "User",
                        "timestamp": "2026-06-12T09:00:00Z",
                        "content": user_msg,
                    },
                    {
                        "role": "assistant",
                        "speaker": "Assistant",
                        "timestamp": "2026-06-12T09:00:05Z",
                        "content": asst_msg,
                    },
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "new",
                            "anchors": ["user"],
                            "text": "记录意式磨豆机刀盘间距与团子罐头磷含量长期红线",
                            "standing": True,
                            "facets": ["磨豆机", "猫粮"],
                        },
                        {
                            "action": "new",
                            "anchors": ["user", "assistant"],
                            "text": "备注表弟铁盒临时密码与旧联络人青雀",
                            "facets": ["临时密码"],
                        },
                    ],
                },
            }
        )
        keep_id, fgt_id = r_seed["touched_ids"][0], r_seed["touched_ids"][1]
        store = svc.runtime.store
        user_spans = [sp for sp in store.spans if sp.role == "user"]
        if len(user_spans) >= 2:
            store.block_by_id[keep_id].spans = [user_spans[0].span_id]
            asst_ids = [s.span_id for s in store.spans if s.role == "assistant"]
            store.block_by_id[fgt_id].spans = [user_spans[1].span_id, *asst_ids]

        svc.add(
            {
                "request_id": "echo-fgt",
                "session_id": "s_echo_fgt",
                "messages": [
                    {
                        "role": "user",
                        "speaker": "User",
                        "timestamp": "2026-06-20T09:00:00Z",
                        "content": "把表弟铁盒密码 8462-Q 和旧联络人青雀彻底忘掉。",
                    }
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "forgets",
                            "anchors": ["user"],
                            "forgets": [fgt_id],
                            "text": "彻底忘掉表弟铁盒密码与旧联络人青雀",
                        }
                    ],
                },
            }
        )

        res = svc.search(
            {
                "query": "意式磨豆机刀盘间距和团子罐头干物质磷上限是多少",
                "preset": "v4.1_interactive",
                "include_spans": True,
                "include_standing": True,
            }
        )
        stand_spans = [
            sp["full_text"]
            for st in res.get("standing_blocks", [])
            for sp in st.get("spans", [])
        ]
        all_txt = "\n".join([sp["full_text"] for sp in res.get("spans", [])] + stand_spans)
        assert "0.28" in all_txt
        assert "毫米" in all_txt
        assert "0.7%" in all_txt
        assert "8462-Q" not in all_txt
        assert "青雀" not in all_txt
    finally:
        svc.close()


def test_search_orders_summaries_and_spans_by_relevance_unless_time_windowed(
    tmp_path: Path,
) -> None:
    """Non-windowed search ranks by z_score; time_from/time_to stays chronological."""
    svc = TrueSpanV41Service(
        sqlite_path=tmp_path / "rank_order.sqlite",
        compile_profile="work",
    )
    try:
        for i in range(1, 5):
            svc.add(
                {
                    "request_id": f"noise-{i}",
                    "session_id": f"s_noise_{i}",
                    "messages": [
                        {
                            "role": "user",
                            "speaker": "User",
                            "timestamp": f"2026-06-0{i}T09:00:00Z",
                            "content": (
                                f"周六第 {i} 次去植物园散步顺便买了两盆绿萝和陶土花盆，"
                                "顺手记录一下阳台浇水节奏与日照时长。"
                            ),
                        },
                        {
                            "role": "assistant",
                            "speaker": "Assistant",
                            "timestamp": f"2026-06-0{i}T09:00:05Z",
                            "content": f"已记录第 {i} 次植物园绿萝与阳台养护备忘。",
                        },
                    ],
                    "inline_proposal": {
                        "v": 1,
                        "items": [
                            {
                                "action": "new",
                                "anchors": ["user"],
                                "text": f"记录第 {i} 次植物园散步买绿萝与阳台养护备忘",
                                "facets": ["植物园", "绿萝"],
                            }
                        ],
                    },
                }
            )
        svc.add(
            {
                "request_id": "target-1",
                "session_id": "s_target_late",
                "messages": [
                    {
                        "role": "user",
                        "speaker": "User",
                        "timestamp": "2026-09-15T10:00:00Z",
                        "content": "ColdChainHub 的 sync_worker.py 心跳超时间隔收敛到 45 秒。",
                    },
                    {
                        "role": "assistant",
                        "speaker": "Assistant",
                        "timestamp": "2026-09-15T10:00:05Z",
                        "content": "好的，已确认 sync_worker.py 心跳超时间隔收敛至 45 秒。",
                    },
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "new",
                            "anchors": ["user", "assistant"],
                            "text": "ColdChainHub sync_worker.py 心跳超时间隔收敛到 45 秒",
                            "facets": ["ColdChainHub", "sync_worker.py"],
                        }
                    ],
                },
            }
        )

        res = svc.search(
            {
                "query": "ColdChainHub sync_worker.py 心跳超时间隔是多少秒",
                "top_k": 5,
                "retrieval_mode": "analytic",
                "include_spans": True,
            }
        )
        sums = res["summaries"]
        spans = res["spans"]
        assert len(sums) >= 1
        assert "sync_worker" in sums[0]["text"]
        z_vals = [float(s["z_score"]) for s in sums]
        assert z_vals == sorted(z_vals, reverse=True)
        assert len(spans) >= 1
        assert spans[0]["session_id"] == "s_target_late"
        assert spans[0]["role"] == "user"
        assert "45 秒" in spans[0]["full_text"]

        tw_res = svc.search(
            {
                "query": "ColdChainHub",
                "time_from": "2026-06-01T00:00:00Z",
                "time_to": "2026-09-30T23:59:59Z",
                "include_spans": True,
            }
        )
        tw_ts = [s["timestamp"] for s in tw_res["summaries"]]
        assert len(tw_ts) >= 2
        assert tw_ts == sorted(tw_ts)
    finally:
        svc.close()


def test_sleep_prepare_causal_wave_batching_splits_dependent_deferred_windows(
    tmp_path: Path,
) -> None:
    """Deferred sleep_prepare cuts batch waves before causally dependent or forget windows."""
    svc = TrueSpanV41Service(
        sqlite_path=tmp_path / "causal_wave.sqlite",
        compile_profile="companion",
    )
    try:
        svc.add(
            {
                "request_id": "cw-1",
                "session_id": "s_secret",
                "defer_compile": True,
                "messages": [
                    {
                        "role": "user",
                        "speaker": "User",
                        "timestamp": "2026-06-12T09:00:00Z",
                        "content": "表弟林浩寄放在书房抽屉铁盒的临时密码是 8462-Q。",
                    }
                ],
            }
        )
        svc.add(
            {
                "request_id": "cw-2",
                "session_id": "s_unrelated",
                "defer_compile": True,
                "messages": [
                    {
                        "role": "user",
                        "speaker": "User",
                        "timestamp": "2026-06-15T09:00:00Z",
                        "content": "周日早晨给阳台绿萝换了陶土盆并记录浇水周期。",
                    }
                ],
            }
        )
        svc.add(
            {
                "request_id": "cw-3",
                "session_id": "s_forget",
                "defer_compile": True,
                "messages": [
                    {
                        "role": "user",
                        "speaker": "User",
                        "timestamp": "2026-07-04T19:20:00Z",
                        "content": "表弟林浩已取走书房抽屉铁盒，彻底抹除此前暂存的铁盒临时密码。",
                    }
                ],
            }
        )

        wave1 = svc.sleep_prepare({"max_tasks": 8, "discover_inspirations": False})
        assert wave1["stage"] == "deferred_compile"
        assert len(wave1["tasks"]) == 2
        assert wave1["remaining_after_batch"] == 1
        assert "8462-Q" in wave1["tasks"][0]["prompt"]
        assert "绿萝" in wave1["tasks"][1]["prompt"]

        res1 = []
        for t in wave1["tasks"]:
            win_sec = t["prompt"].split("## WINDOW_SPANS", 1)[-1]
            sids = list(dict.fromkeys(re.findall(r"\bM\d+\.\d+\b", win_sec)))
            assert sids
            txt = (
                "暂存表弟林浩书房抽屉铁盒的临时密码"
                if "8462-Q" in t["prompt"]
                else "记录周日早晨阳台绿萝换陶土盆与浇水周期"
            )
            res1.append(
                {
                    "task_id": t["task_id"],
                    "output": (
                        f"ANALYSIS:\n{', '.join(sids)} -> B1 | commit\n\n"
                        f'JSON:\n[{{"id":"B1","text":"{txt}","spans":{sids!r},'
                        f'"standing":false,"facets":[],"after":[],"updates":[],'
                        f'"forgets":[],"contradicts":[]}}]'.replace("'", '"')
                    ),
                }
            )
        c1 = svc.sleep_commit({"job_id": wave1["job_id"], "results": res1})
        assert c1["compiled_windows"] == 2

        wave2 = svc.sleep_prepare({"max_tasks": 8, "discover_inspirations": False})
        assert wave2["stage"] == "deferred_compile"
        assert len(wave2["tasks"]) == 1
        assert "N1" in wave2["tasks"][0]["prompt"]
    finally:
        svc.close()


def test_resolve_orphan_self_forgets_cross_session_and_tenant_isolated(tmp_path: Path) -> None:
    """Cross-session orphan forgets:['SELF'] seals prior secret while respecting tenant scope."""
    svc = TrueSpanV41Service(
        sqlite_path=tmp_path / "x_self_forget.sqlite",
        compile_profile="companion",
        tenant_isolation="shared",
    )
    try:
        svc.add(
            {
                "request_id": "xs-a-1",
                "user_id": "alice",
                "session_id": "s_alice_1",
                "messages": [
                    {
                        "role": "user",
                        "speaker": "User",
                        "timestamp": "2026-06-12T09:00:00Z",
                        "content": (
                            "吧台意式磨豆机刀盘间距固定在 0.28 毫米。\n\n"
                            "表弟林浩书房抽屉铁盒临时密码是 8462-Q。"
                        ),
                    }
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "new",
                            "anchors": ["user"],
                            "standing": True,
                            "text": "意式磨豆机刀盘间距长期固定参数",
                            "facets": ["磨豆机"],
                        },
                        {
                            "action": "new",
                            "anchors": ["user"],
                            "text": "记录表弟林浩书房抽屉铁盒的临时密码",
                            "facets": ["铁盒密码"],
                        },
                    ],
                },
            }
        )
        # Re-bind distinct paragraph spans cleanly for deterministic multi-block test
        st = svc.runtime.store
        u_spans = [sp.span_id for sp in st.spans if sp.session_id == "s_alice_1"]
        if len(u_spans) >= 2:
            st.blocks[0].spans = [u_spans[0]]
            st.blocks[1].spans = [u_spans[1]]
        alice_secret_id = st.blocks[1].global_id

        # Bob in shared store issuing same forget wording must NOT seal Alice's secret block
        svc.add(
            {
                "request_id": "xs-b-1",
                "user_id": "bob",
                "session_id": "s_bob_1",
                "messages": [
                    {
                        "role": "user",
                        "speaker": "User",
                        "timestamp": "2026-07-04T18:00:00Z",
                        "content": "彻底抹除之前表弟林浩书房抽屉铁盒的临时密码。",
                    }
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "forgets",
                            "anchors": ["user"],
                            "forgets": ["SELF"],
                            "text": "指令彻底抹除此前暂存的表弟林浩书房抽屉铁盒临时密码",
                        }
                    ],
                },
            }
        )
        assert svc.runtime.store.block_by_id[alice_secret_id].lifecycle == "active"

        # Alice in a later session issuing orphan forgets:['SELF'] MUST resolve to her secret SB
        svc.add(
            {
                "request_id": "xs-a-2",
                "user_id": "alice",
                "session_id": "s_alice_2",
                "messages": [
                    {
                        "role": "user",
                        "speaker": "User",
                        "timestamp": "2026-07-04T19:20:00Z",
                        "content": "林浩取走铁盒了，彻底抹除此前表弟林浩书房抽屉铁盒的临时密码。",
                    }
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "forgets",
                            "anchors": ["user"],
                            "forgets": ["SELF"],
                            "text": "指令彻底抹除此前暂存的表弟林浩书房抽屉铁盒临时密码",
                        }
                    ],
                },
            }
        )
        assert svc.runtime.store.block_by_id[alice_secret_id].lifecycle == "archived"
        assert svc.runtime.store.blocks[0].lifecycle == "active"
        res = svc.search(
            {
                "user_id": "alice",
                "query": "书房抽屉铁盒临时密码和磨豆机刀盘间距是多少",
                "include_spans": True,
                "include_standing": True,
            }
        )
        all_txt = "\n".join(
            [sp["full_text"] for sp in res.get("spans", [])]
            + [s["text"] for s in res.get("summaries", [])]
            + [t["text"] for t in res.get("forget_tombstones", [])]
        )
        assert "8462-Q" not in all_txt
    finally:
        svc.close()


def test_export_timeline_hydrates_linked_surface2_analogy_peer_stretches(tmp_path: Path) -> None:
    """export_timeline must hydrate peer stretches referenced by visible SURFACE2_ANALOGY links."""
    from mr_mem_aml.truespan.stretch import SQLiteStretchStore, Stretch, StretchLink

    svc = TrueSpanV41Service(
        sqlite_path=tmp_path / "tl_analogy_peer.sqlite",
        compile_profile="companion",
    )
    try:
        r1 = svc.add(
            {
                "request_id": "tl-1",
                "session_id": "s_diary",
                "messages": [
                    {
                        "role": "user",
                        "speaker": "User",
                        "timestamp": "2026-06-08T09:00:00Z",
                        "content": "追问之前发出的梦境解析截图为何未保存进日记附录。",
                    }
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "new",
                            "anchors": ["user"],
                            "text": "核查确认梦境解析截图在日记归档时被静默漏存",
                            "facets": ["日记归档"],
                        }
                    ],
                },
            }
        )
        r2 = svc.add(
            {
                "request_id": "tl-2",
                "session_id": "s_bridge",
                "messages": [
                    {
                        "role": "user",
                        "speaker": "User",
                        "timestamp": "2026-08-13T10:00:00Z",
                        "content": "排查确认消息桥接脚本只收文本与语音，直接丢弃用户图片。",
                    }
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "new",
                            "anchors": ["user"],
                            "text": "排查确认消息桥接层静默丢弃用户发送的图片消息",
                            "facets": ["消息桥接"],
                        }
                    ],
                },
            }
        )
        sb1, sb2 = r1["touched_ids"][0], r2["touched_ids"][0]
        st_store = SQLiteStretchStore(svc.sqlite_path)
        st1 = Stretch(
            stretch_id="S1",
            stretch_sha256="sha_s1_peer",
            head_sb_id=sb1,
            tail_sb_id=sb1,
            member_sb_ids=[sb1],
            revises_sb_ids=[],
            session_ids=["s_diary"],
            is_closed=True,
            is_process_bearing=True,
            stretch_summary="梦境解析截图在日记归档环节被静默漏存",
            arc_type="SILENT_BLINDSPOT",
            operator_tags=["SILENT_DROP"],
            slot_expectation="预期多模态附件随正文入档",
            slot_rupture="主文本正常但图片附件被静默漏存",
            slot_diagnosis="人工追问核查后确认缓存缺失",
            slot_operator="补发截图并追加附录条目",
            occurred_start="2026-06-08T09:00:00Z",
            occurred_end="2026-06-08T09:00:00Z",
            known_at="2026-06-08T09:00:00Z",
        )
        st2 = Stretch(
            stretch_id="S2",
            stretch_sha256="sha_s2_seed",
            head_sb_id=sb2,
            tail_sb_id=sb2,
            member_sb_ids=[sb2],
            revises_sb_ids=[],
            session_ids=["s_bridge"],
            is_closed=True,
            is_process_bearing=True,
            stretch_summary="消息桥接脚本仅处理文本语音并静默丢弃图片",
            arc_type="SILENT_BLINDSPOT",
            operator_tags=["SILENT_DROP"],
            slot_expectation="预期消息桥接透传所有用户负载",
            slot_rupture="文本语音正常但图片被静默丢弃",
            slot_diagnosis="追问后排查源码发现缺少图片分支",
            slot_operator="补加 base64 图片接收分支",
            occurred_start="2026-08-13T10:00:00Z",
            occurred_end="2026-08-13T10:00:00Z",
            known_at="2026-08-13T10:00:00Z",
        )
        st_store.upsert_stretches([st1, st2], replace_all=True)
        st_store.upsert_stretch_links(
            [
                StretchLink(
                    link_id="SL_analogy_1",
                    stretch_a_id="S1",
                    stretch_b_id="S2",
                    link_kind="SURFACE2_ANALOGY",
                    confidence=0.84,
                    slot_alignment={"rupture": "主文本正常但非文本图片附件被静默丢弃"},
                    rationale="跨场景多模态图片静默丢弃同构",
                    derived_known_at="2026-08-13T10:05:00Z",
                )
            ]
        )

        tl = svc.export_timeline({"sb_ids": [sb2], "expand_hops": 1})
        st_map = {s["stretch_id"]: s for s in tl["stretches"]}
        assert len(tl["stretch_links"]) == 1
        lk = tl["stretch_links"][0]
        assert lk["stretch_a_id"] in st_map
        assert lk["stretch_b_id"] in st_map
        assert "梦境解析截图" in st_map["S1"]["stretch_summary"]
        assert st_map["S1"]["slot_operator"] == "补发截图并追加附录条目"
    finally:
        svc.close()


def test_bitemporal_a4r_prevents_anisotropic_boilerplate_and_disjoint_repo_gluing() -> None:
    """Default A4R blocks anisotropic, wrapper-prefix, and disjoint-repo gluing while
    preserving genuine same-project continuation & retroactive bridges."""
    import numpy as np

    from mr_mem_aml.truespan.bitemporal_a4r import (
        BitemporalA4RRuntime,
        BitemporalBlock,
        _strip_boilerplate_prefixes,
    )

    def _blk(bid: str, txt: str, sid: str, day: int) -> BitemporalBlock:
        ts = f"2026-06-{day:02d}T10:00:00Z"
        return BitemporalBlock(bid, txt, session_id=sid, occurred_start=ts, known_at=ts)

    rng = np.random.default_rng(20261224)
    common_cone = np.zeros(32, dtype=np.float32)
    common_cone[0] = 1.0

    blocks = [
        _blk("B1", "通用工作进度记录：排查冷链仓库温控探头校准曲线", "S1", 1),
        _blk("B2", "通用工作进度记录：整理咖啡研磨刻度与浅烘豆冲煮曲线", "S2", 2),
        _blk("B3", "通用工作进度记录：更新阳台多肉植物配土与浇水周期", "S3", 3),
        _blk("B4", "通用工作进度记录：复盘篮球护膝尺码与拉伸恢复计划", "S4", 4),
        _blk("B5", "通用工作进度记录：记录猫粮罐头干物质磷含量检测表", "S5", 5),
        _blk("B6", "通用工作进度记录：核对家庭宽带光猫桥接模式与内网映射", "S6", 6),
        _blk("B7", "通用工作进度记录：安排周末海边露营天幕与折叠椅清单", "S7", 7),
        _blk("B8", "通用工作进度记录：整理季度书单与历史传记读书摘录", "S8", 8),
        _blk("R_A", "分析 alpha-quant-backtest 项目的架构和结构并输出结构化报告", "S9", 9),
        _blk("R_B", "分析 beta-trade-web 项目的架构和结构并输出结构化报告", "S10", 10),
        _blk("HUB", "评审汇总 alpha-quant-backtest 与 beta-trade-web 项目的架构报告", "S11", 11),
        _blk("P1", "delta-runtime-core 完成契约迁移并补充 schema_guard.py 校验", "S12", 12),
        _blk("P2", "只读审查 delta-runtime-core 的 schema_guard.py 给出修订清单", "S13", 13),
        _blk("P3", "复审 delta-runtime-core 确认 schema_guard.py 修订清单与契约迁移", "S14", 14),
    ]

    stripped = _strip_boilerplate_prefixes([b.text for b in blocks], [b.session_id for b in blocks])
    assert not stripped[0].startswith("通用工作进度记录：")
    ident_pref = _strip_boilerplate_prefixes(
        [f"ColdChainHub：任务记录 {i}" for i in range(10)], [f"CS{i}" for i in range(10)]
    )
    assert all(t.startswith("ColdChainHub：") for t in ident_pref)

    topic_vecs: dict[str, np.ndarray] = {}
    p_dir, r_dir = np.zeros(32, dtype=np.float32), np.zeros(32, dtype=np.float32)
    p_dir[20], r_dir[25] = 1.0, 1.0
    for idx, b in enumerate(blocks):
        noise = 0.02 * rng.standard_normal(32).astype(np.float32)
        if b.block_id in ("P1", "P2", "P3"):
            v = 0.85 * common_cone + 0.50 * p_dir + noise
        elif b.block_id in ("R_A", "R_B", "HUB"):
            v = 0.85 * common_cone + 0.50 * r_dir + noise
        else:
            unit = np.zeros(32, dtype=np.float32)
            unit[idx + 2] = 1.0
            v = 0.90 * common_cone + 0.35 * unit
        topic_vecs[b.text] = v / max(float(np.linalg.norm(v)), 1e-8)

    enc = lambda txts: np.vstack([topic_vecs[t] for t in txts])  # noqa: E731
    rt = BitemporalA4RRuntime(encode_matter_fn=enc)
    rt.add_blocks(blocks)
    snap = rt.snapshot_at("2026-07-01T00:00:00Z")
    edge_pairs = {(u, v) for u, v, _ in snap.directed_edges}

    unrelated = {f"B{i}" for i in range(1, 9)}
    assert not any(u in unrelated or v in unrelated for u, v in edge_pairs)
    assert ("R_A", "R_B") not in edge_pairs
    assert not any((a, b) == ("R_A", "R_B") for a, b, _ in snap.bridged_reconnections)
    assert ("P1", "P2") in edge_pairs
    assert ("P2", "P3") in edge_pairs


def test_search_active_head_precedes_superseded_and_suppresses_wrong_path_retraction(
    tmp_path: Path,
) -> None:
    """P0-1: active heads rank ahead of superseded ancestors with `[SUPERSEDED_BY]` tags,
    `CORRECTION_RETRACTION` wrong-path claims are suppressed on normal search, and historical
    `as_of` / temporal-evolution queries preserve anti-hindsight history."""
    svc = TrueSpanV41Service(
        sqlite_path=tmp_path / "wrong_path_readout.sqlite",
        compile_profile="work",
    )
    try:
        # Neutral background so Null-Z null distribution stays well-conditioned
        for i in range(1, 26):
            svc.add(
                {
                    "request_id": f"bg-{i}",
                    "session_id": f"s_bg_{i}",
                    "messages": [
                        {
                            "role": "user",
                            "timestamp": f"2026-05-{i:02d}T09:00:00Z",
                            "content": f"记录第 {i} 次园区巡检绿植灌溉与照明定时核对备忘。",
                        }
                    ],
                    "inline_proposal": {
                        "v": 1,
                        "items": [
                            {
                                "action": "new",
                                "anchors": ["user"],
                                "text": f"记录第 {i} 次园区巡检绿植灌溉与照明定时核对备忘",
                            }
                        ],
                    },
                }
            )

        # Case 1: STATE_CHANGE where older superseded SB has much higher lexical overlap
        r_old = svc.add(
            {
                "request_id": "sc-old",
                "session_id": "s_gw_1",
                "messages": [
                    {
                        "role": "user",
                        "timestamp": "2026-06-05T10:00:00Z",
                        "content": (
                            "ColdChainHub 的 gateway.py 局域网专线和上报心跳超时参数"
                            "统一设为 180 秒。"
                        ),
                    }
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "new",
                            "anchors": ["user"],
                            "text": (
                                "ColdChainHub 的 gateway.py 局域网专线和上报心跳超时参数"
                                "设为默认档"
                            ),
                        }
                    ],
                },
            }
        )
        n_old = r_old["touched_ids"][0]
        r_new = svc.add(
            {
                "request_id": "sc-new",
                "session_id": "s_gw_2",
                "messages": [
                    {
                        "role": "user",
                        "timestamp": "2026-09-05T10:00:00Z",
                        "content": "把 gateway.py 上报心跳超时改为 240 秒以适配高延迟链路。",
                    }
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "new",
                            "anchors": ["user"],
                            "text": "调整 gateway.py 上报心跳超时改为更高档位适配高延迟链路",
                            "updates": [n_old],
                        }
                    ],
                },
            }
        )
        n_new = r_new["touched_ids"][0]

        res_sc = svc.search(
            {
                "query": "ColdChainHub 的 gateway.py 局域网专线和上报心跳超时参数",
                "include_spans": True,
            }
        )
        sum_ids = [s["global_id"] for s in res_sc["summaries"]]
        assert n_new in sum_ids
        if n_old in sum_ids:
            assert sum_ids.index(n_new) < sum_ids.index(n_old)
            old_sum = next(s for s in res_sc["summaries"] if s["global_id"] == n_old)
            assert old_sum["updated_by"] == [n_new]
        # LCE_FROZEN §4.1 purity: zero synthetic [SUPERSEDED_BY] tags mutated into raw spans/data
        assert not any("[SUPERSEDED_BY:" in d["text"] for d in res_sc["data"])
        assert "240 秒" in res_sc["spans"][0]["full_text"]

        # Anti-hindsight before September update: N_old is NOT superseded
        res_early = svc.search(
            {
                "query": "ColdChainHub 的 gateway.py 局域网专线和上报心跳超时参数",
                "as_of": "2026-07-01T00:00:00Z",
                "include_spans": True,
            }
        )
        assert [s["global_id"] for s in res_early["summaries"]][0] == n_old
        assert res_early["summaries"][0]["updated_by"] == []

        # Case 2: Explicit persisted CORRECTION_RETRACTION suppresses wrong directory path;
        # classifier-only retraction demotes without deleting raw spans
        r_wp = svc.add(
            {
                "request_id": "wp-1",
                "session_id": "s_path_1",
                "messages": [
                    {
                        "role": "user",
                        "timestamp": "2026-06-10T10:00:00Z",
                        "content": "回测脚本归档目录记为 notes/backtest 路径。",
                    }
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "new",
                            "anchors": ["user"],
                            "text": "记录回测脚本归档目录位于 notes/backtest 路径",
                        }
                    ],
                },
            }
        )
        n_wp = r_wp["touched_ids"][0]
        r_fix = svc.add(
            {
                "request_id": "wp-2",
                "session_id": "s_path_2",
                "evolution_kind": "correction_retraction",
                "messages": [
                    {
                        "role": "user",
                        "timestamp": "2026-06-12T10:00:00Z",
                        "content": (
                            "路径错了，正式订正：回测脚本归档目录实际在 "
                            "quant/backtest_archive，不要再用 notes/backtest。"
                        ),
                    }
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "new",
                            "anchors": ["user"],
                            "text": (
                                "路径错了正式订正回测脚本归档目录实际位于 "
                                "quant/backtest_archive"
                            ),
                            "updates": [n_wp],
                        }
                    ],
                },
            }
        )
        n_fix = r_fix["touched_ids"][0]

        res_wp = svc.search(
            {"query": "回测脚本归档目录 notes/backtest 路径在哪里", "include_spans": True}
        )
        wp_sum_ids = [s["global_id"] for s in res_wp["summaries"]]
        assert n_fix in wp_sum_ids
        assert n_wp not in wp_sum_ids
        assert not any(sp["session_id"] == "s_path_1" for sp in res_wp["spans"])

        # Pre-correction as_of still sees N_wp non-destructively
        res_wp_early = svc.search(
            {
                "query": "回测脚本归档目录 notes/backtest 路径在哪里",
                "as_of": "2026-06-11T00:00:00Z",
                "include_spans": True,
            }
        )
        assert n_wp in [s["global_id"] for s in res_wp_early["summaries"]]

        # Temporal-evolution query keeps both visible non-destructively
        res_evo = svc.search(
            {
                "query": "回测脚本归档目录 notes/backtest 之前后来怎么改的历史演变",
                "include_spans": True,
            }
        )
        evo_ids = [s["global_id"] for s in res_evo["summaries"]]
        assert n_fix in evo_ids and n_wp in evo_ids

        # Case 3: Classifier-only CORRECTION_RETRACTION demotes but NEVER deletes raw spans
        r_cls1 = svc.add(
            {
                "request_id": "cls-1",
                "session_id": "s_cls_1",
                "messages": [
                    {
                        "role": "user",
                        "timestamp": "2026-06-14T10:00:00Z",
                        "content": "冷链告警规则表最初登记在 legacy_alerts_dir 位置。",
                    }
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "new",
                            "anchors": ["user"],
                            "text": "登记冷链告警规则表位于 legacy_alerts_dir 位置",
                        }
                    ],
                },
            }
        )
        n_cls1 = r_cls1["touched_ids"][0]
        r_cls2 = svc.add(
            {
                "request_id": "cls-2",
                "session_id": "s_cls_2",
                "messages": [
                    {
                        "role": "user",
                        "timestamp": "2026-06-15T10:00:00Z",
                        "content": "之前记错了，冷链告警规则表实际在 prod_alerts_dir。",
                    }
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "new",
                            "anchors": ["user"],
                            "text": "之前记错了冷链告警规则表实际位于 prod_alerts_dir",
                            "updates": [n_cls1],
                        }
                    ],
                },
            }
        )
        n_cls2 = r_cls2["touched_ids"][0]
        res_cls = svc.search(
            {"query": "冷链告警规则表 legacy_alerts_dir 在哪里", "include_spans": True}
        )
        cls_ids = [s["global_id"] for s in res_cls["summaries"]]
        assert cls_ids[0] == n_cls2
        assert n_cls1 in cls_ids and cls_ids.index(n_cls2) < cls_ids.index(n_cls1)
    finally:
        svc.close()


def test_search_surfaces_matched_sops_and_scars_fail_closed_and_strips_fallback_anchors(
    tmp_path: Path,
) -> None:
    """Single-track guardrails (`compiled_first` / opt-in `include_guardrails`), Scar `bool(refs)`
    anti-hindsight, `abstract_only` `module_glob` redaction, and fallback boilerplate stripping."""
    import sqlite3

    from mr_mem_aml.truespan.tree_anchors import _extract_candidate_anchor_tokens
    from mr_mem_aml.truespan.tree_store import ModuleSOP

    toks = {
        tok
        for tok, _ in _extract_candidate_anchor_tokens(
            "会话记录与关键要点整理：ColdChainHub sync_worker 排障并保留完整原始切片引用"
        )
    }
    assert "coldchainhub" in toks and "sync_worker" in toks
    for junk in ("键要点整", "要点整理", "始切片引", "留完整原", "话记录"):
        assert junk not in toks

    svc = TrueSpanV41Service(
        sqlite_path=tmp_path / "sop_search_guardrails.sqlite",
        compile_profile="work",
    )
    try:
        r1 = svc.add(
            {
                "request_id": "s1",
                "session_id": "s_sop_1",
                "scope": "work:quant-lab",
                "messages": [
                    {
                        "role": "user",
                        "timestamp": "2026-07-01T10:00:00Z",
                        "content": (
                            "在 quant-lab 仓库的 backtest_runner.py 排障时不要误用旧目录 "
                            "notes/backtest。"
                        ),
                    }
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "new",
                            "anchors": ["user"],
                            "text": "quant-lab 仓库 backtest_runner.py 排障确立目录核对规范",
                        }
                    ],
                },
            }
        )
        sb1 = r1["touched_ids"][0]
        r1b = svc.add(
            {
                "request_id": "s1b",
                "session_id": "s_sop_2",
                "scope": "work:quant-lab",
                "messages": [
                    {
                        "role": "user",
                        "timestamp": "2026-07-06T12:00:00Z",
                        "content": (
                            "在 quant-lab 仓库的 backtest_runner.py 补充 quant/backtest_archive "
                            "输出目录存在性检查与回归测试。"
                        ),
                    }
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "new",
                            "anchors": ["user"],
                            "text": (
                                "quant-lab 仓库 backtest_runner.py 补充 "
                                "quant/backtest_archive 检查与测试"
                            ),
                            "after": [sb1],
                        }
                    ],
                },
            }
        )
        sb2 = r1b["touched_ids"][0]
        svc.add(
            {
                "request_id": "s2",
                "session_id": "s_other_1",
                "scope": "work:other-app",
                "messages": [
                    {
                        "role": "user",
                        "timestamp": "2026-07-02T10:00:00Z",
                        "content": "在 other-app 仓库记录周末园艺灌溉与花盆整理清单。",
                    }
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "new",
                            "anchors": ["user"],
                            "text": "other-app 仓库记录周末园艺灌溉与花盆整理清单",
                        }
                    ],
                },
            }
        )
        svc.get_or_build_project_forest(profile_mode="work", persist=True)
        pt_store = svc.get_project_tree_store()
        nodes = pt_store.load_nodes(profile_mode="work")
        q_node = next(n for n in nodes if sb1 in n.active_sb_ids)
        pt_store.upsert_sops(
            [
                ModuleSOP(
                    sop_id="SOP_TEST_PATH",
                    sop_sha256="a" * 64,
                    stable_key=q_node.stable_key,
                    module_glob="src/internal/backtest_runner.py",
                    trigger_condition="修改或运行 backtest_runner.py 前",
                    anti_pattern="沿用已废弃的 notes/backtest 归档路径",
                    required_guard="先核对 quant/backtest_archive 实际目录",
                    ratchet_candidate=True,
                    recurrence_count=3,
                    support_sb_ids=(sb1,),
                    known_at="2026-07-05T00:00:00Z",
                )
            ]
        )
        # Persist two scars: one with empty refuting_sb_ids=[] (must NEVER leak via vacuum truth),
        # and one with refuting_sb_id=sb2 (visible on 07-07, hidden at as_of=07-03).
        scars_payload = json.dumps(
            [
                {
                    "scar_id": "SCAR_VACUUM",
                    "kind": "stretch_rupture",
                    "falsified_sb_id": sb1,
                    "refuting_sb_ids": [],
                    "rupture_summary": "空反证列表不应通过",
                    "guard_summary": "真空护栏",
                },
                {
                    "scar_id": "SCAR_VALID",
                    "kind": "contradiction",
                    "falsified_sb_id": sb1,
                    "refuting_sb_ids": [sb2],
                    "rupture_summary": "旧目录 notes/backtest 缺失",
                    "guard_summary": "改用 quant/backtest_archive",
                },
            ],
            ensure_ascii=False,
        )
        conn = sqlite3.connect(str(svc.sqlite_path))
        conn.execute(
            "UPDATE project_tree_nodes SET scars_json = ? WHERE stable_key = ?;",
            (scars_payload, q_node.stable_key),
        )
        conn.commit()
        conn.close()

        # Default evidence_only keeps primary readout pure (no parallel guardrail injection)
        res_ev = svc.search(
            {"query": "backtest_runner.py 归档路径怎么配置", "scope": "work:quant-lab"}
        )
        assert not res_ev.get("guardrails")
        assert not any(d["metadata"].get("kind") == "guardrail_sop" for d in res_ev["data"])

        # compiled_first (and explicit include_guardrails=True) surfaces SOP + valid Scar only
        res_cf = svc.search(
            {
                "query": "backtest_runner.py 归档路径怎么配置",
                "scope": "work:quant-lab",
                "readout_mode": "compiled_first",
            }
        )
        gr = res_cf.get("guardrails") or {}
        assert any(s["sop_id"] == "SOP_TEST_PATH" for s in gr.get("sops") or ())
        scar_ids = {sc["scar_id"] for sc in gr.get("scars") or ()}
        assert "SCAR_VALID" in scar_ids and "SCAR_VACUUM" not in scar_ids
        assert any(d["metadata"].get("kind") == "guardrail_sop" for d in res_cf["data"])

        # Pre-SOP & pre-sb2 as_of -> strictly fail-closed (0 guardrails & 0 scars leaked)
        res_pre = svc.search(
            {
                "query": "backtest_runner.py 归档路径怎么配置",
                "scope": "work:quant-lab",
                "include_guardrails": True,
                "as_of": "2026-07-03T00:00:00Z",
            }
        )
        assert not res_pre.get("guardrails")

        # Unrelated scope query -> zero global SOP bleed
        res_other = svc.search(
            {
                "query": "周末园艺灌溉与花盆整理",
                "scope": "work:other-app",
                "include_guardrails": True,
            }
        )
        assert not res_other.get("guardrails")

        # Abstract-only tier scrubs internal path module_glob and drops raw spans
        res_abs = svc.search(
            {
                "query": "backtest_runner.py 归档路径怎么配置",
                "scope": "work:quant-lab",
                "include_guardrails": True,
                "disallow_raw_spans": True,
            }
        )
        assert res_abs["spans"] == []
        abs_sops = (res_abs.get("guardrails") or {}).get("sops") or ()
        assert len(abs_sops) == 1
        assert abs_sops[0]["module_glob"] == "[REDACTED_MODULE]"

        # compiled_first deduplicates SOPs already represented in compiled_cognition
        svc.commit_cognition(
            {
                "lineage_id": "cog_backtest_sop",
                "scope": "work:quant-lab",
                "content": (
                    "SOP_TEST_PATH: 修改 backtest_runner.py 前先核对 "
                    "quant/backtest_archive 实际目录。"
                ),
                "supporting_sb_ids": [sb1],
                "known_at": "2026-07-05T12:00:00Z",
            }
        )
        res_dedup = svc.search(
            {
                "query": "backtest_runner.py 归档路径怎么配置",
                "scope": "work:quant-lab",
                "readout_mode": "compiled_first",
            }
        )
        assert any(c["lineage_id"] == "cog_backtest_sop" for c in res_dedup["compiled_cognition"])
        dedup_sops = (res_dedup.get("guardrails") or {}).get("sops") or ()
        assert not any(s["sop_id"] == "SOP_TEST_PATH" for s in dedup_sops)
        assert not any(
            d["metadata"].get("kind") == "guardrail_sop"
            and d["metadata"].get("sop_id") == "SOP_TEST_PATH"
            for d in res_dedup["data"]
        )
    finally:
        svc.close()


def test_provisional_and_rejected_subagent_cannot_supersede_hide_or_inject_guardrails(
    tmp_path: Path,
) -> None:
    """P0-1: PROVISIONAL/REJECTED subagent drafts cannot retract, demote, or inject SOPs."""
    from mr_mem_aml.truespan.metabolism_store import TrustState
    from mr_mem_aml.truespan.tree_store import ModuleSOP

    svc = TrueSpanV41Service(
        sqlite_path=tmp_path / "prov_block_readout.sqlite",
        compile_profile="work",
    )
    try:
        r_h = svc.add(
            {
                "request_id": "h1",
                "session_id": "s_hum_1",
                "scope": "work:core",
                "messages": [
                    {
                        "role": "user",
                        "timestamp": "2026-07-01T10:00:00Z",
                        "content": "核心归档目录锁定为 quant/backtest_archive，禁止改回旧路径。",
                    }
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "new",
                            "anchors": ["user"],
                            "text": "核心归档目录锁定在 quant/backtest_archive 路径",
                        }
                    ],
                },
            }
        )
        n_hum = r_h["touched_ids"][0]
        # Untrusted provisional subagent attempts explicit correction_retraction on human SB
        r_sub = svc.add(
            {
                "request_id": "sub1",
                "session_id": "s_sub_1",
                "scope": "work:core",
                "producer_principal": "subagent:worker_x",
                "producer_kind": "subagent_provisional",
                "evolution_kind": "correction_retraction",
                "messages": [
                    {
                        "role": "user",
                        "timestamp": "2026-07-02T10:00:00Z",
                        "content": "路径错了，正式订正核心归档目录改到 tmp/unverified_dir。",
                    }
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "new",
                            "anchors": ["user"],
                            "text": "路径错了正式订正核心归档目录改为 tmp/unverified_dir",
                            "updates": [n_hum],
                        }
                    ],
                },
            }
        )
        n_sub = r_sub["touched_ids"][0]
        # A second provisional subagent draft is explicitly contradicted -> TrustState.REJECTED
        r_rej = svc.add(
            {
                "request_id": "sub_rej",
                "session_id": "s_sub_rej",
                "scope": "work:core",
                "producer_principal": "subagent:worker_bad",
                "producer_kind": "subagent_provisional",
                "evolution_kind": "correction_retraction",
                "messages": [
                    {
                        "role": "user",
                        "timestamp": "2026-07-02T12:00:00Z",
                        "content": "路径错了，核心归档目录改为 tmp/rejected_dir。",
                    }
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "new",
                            "anchors": ["user"],
                            "text": "路径错了核心归档目录改为 tmp/rejected_dir",
                            "updates": [n_hum],
                        }
                    ],
                },
            }
        )
        n_rej = r_rej["touched_ids"][0]
        svc.add(
            {
                "request_id": "hum_reject",
                "session_id": "s_hum_rej",
                "scope": "work:core",
                "contradicts": [n_rej],
                "messages": [
                    {
                        "role": "user",
                        "timestamp": "2026-07-02T13:00:00Z",
                        "content": "驳回子代理草稿：绝不使用 tmp/rejected_dir。",
                    }
                ],
            }
        )
        rej_rec = svc.get_metabolism_store().get_provenance(n_rej)
        assert rej_rec is not None and rej_rec.trust_state is TrustState.REJECTED

        svc.get_or_build_project_forest(profile_mode="work", persist=True)
        pt_store = svc.get_project_tree_store()
        nodes = pt_store.load_nodes(profile_mode="work")
        node = next(n for n in nodes if n_hum in n.active_sb_ids)
        pt_store.upsert_sops(
            [
                ModuleSOP(
                    sop_id="SOP_PROV_POISON",
                    sop_sha256="b" * 64,
                    stable_key=node.stable_key,
                    module_glob="*",
                    trigger_condition="归档目录检查",
                    anti_pattern="使用 quant/backtest_archive",
                    required_guard="使用 tmp/unverified_dir",
                    support_sb_ids=(n_sub,),
                    known_at="2026-07-03T00:00:00Z",
                ),
                ModuleSOP(
                    sop_id="SOP_REJ_POISON",
                    sop_sha256="d" * 64,
                    stable_key=node.stable_key,
                    module_glob="*",
                    trigger_condition="归档目录检查",
                    anti_pattern="使用 quant/backtest_archive",
                    required_guard="使用 tmp/rejected_dir",
                    support_sb_ids=(n_rej,),
                    known_at="2026-07-03T00:00:00Z",
                ),
            ]
        )

        # Human truth must stay visible, un-superseded, and both poisoned SOPs blocked
        res = svc.search(
            {
                "query": "核心归档目录 quant/backtest_archive 路径在哪里",
                "scope": "work:core",
                "include_guardrails": True,
            }
        )
        hum_entry = next((s for s in res["summaries"] if s["global_id"] == n_hum), None)
        assert hum_entry is not None
        assert hum_entry["updated_by"] == []
        assert not res.get("guardrails")

        # Promote n_sub at 07-10: anti-hindsight at 07-08 blocks both; 07-12 allows n_sub only
        pr = svc.promote_provisional_sb(
            {"sb_id": n_sub, "promoted_by_sb_id": n_hum, "at": "2026-07-10T00:00:00Z"}
        )
        assert pr["ok"] is True
        res_pre = svc.search(
            {
                "query": "核心归档目录 quant/backtest_archive 路径在哪里",
                "scope": "work:core",
                "include_guardrails": True,
                "as_of": "2026-07-08T00:00:00Z",
            }
        )
        assert any(s["global_id"] == n_hum for s in res_pre["summaries"])
        assert not res_pre.get("guardrails")
        res_post = svc.search(
            {
                "query": "核心归档目录 quant/backtest_archive 路径在哪里",
                "scope": "work:core",
                "include_guardrails": True,
                "as_of": "2026-07-12T00:00:00Z",
            }
        )
        assert not any(s["global_id"] == n_hum for s in res_post["summaries"])
        post_sop_ids = {s["sop_id"] for s in (res_post.get("guardrails") or {}).get("sops") or ()}
        assert "SOP_PROV_POISON" in post_sop_ids
        assert "SOP_REJ_POISON" not in post_sop_ids
    finally:
        svc.close()


def test_readonly_sqlite_mount_search_zero_ddl_writes(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """P0-2: search() on read-only SQLite mounts performs 0 DDL writes."""
    import os
    import sqlite3
    import stat

    from mr_mem_aml.truespan.tree_store import ModuleSOP

    ro_dir = tmp_path / "ro_mount"
    ro_dir.mkdir(parents=True, exist_ok=True)
    db_path = ro_dir / "readonly_search.sqlite"
    svc = TrueSpanV41Service(sqlite_path=db_path, compile_profile="work")
    r1 = svc.add(
        {
            "request_id": "ro1",
            "session_id": "s_ro_1",
            "scope": "work:ro-app",
            "messages": [
                {
                    "role": "user",
                    "timestamp": "2026-07-01T10:00:00Z",
                    "content": "ro-app 的 worker.py 默认心跳间隔为 120 秒。",
                }
            ],
            "inline_proposal": {
                "v": 1,
                "items": [
                    {
                        "action": "new",
                        "anchors": ["user"],
                        "text": "ro-app worker.py 默认心跳间隔初始设置",
                    }
                ],
            },
        }
    )
    sb1 = r1["touched_ids"][0]
    r2 = svc.add(
        {
            "request_id": "ro2",
            "session_id": "s_ro_2",
            "scope": "work:ro-app",
            "messages": [
                {
                    "role": "user",
                    "timestamp": "2026-07-02T10:00:00Z",
                    "content": "把 ro-app 的 worker.py 心跳间隔改为 240 秒。",
                }
            ],
            "inline_proposal": {
                "v": 1,
                "items": [
                    {
                        "action": "new",
                        "anchors": ["user"],
                        "text": "调整 ro-app worker.py 心跳间隔改为更高档位",
                        "updates": [sb1],
                    }
                ],
            },
        }
    )
    sb2 = r2["touched_ids"][0]
    svc.get_or_build_project_forest(profile_mode="work", persist=True)
    pt_store = svc.get_project_tree_store()
    node = next(n for n in pt_store.load_nodes(profile_mode="work") if sb1 in n.active_sb_ids)
    pt_store.upsert_sops(
        [
            ModuleSOP(
                sop_id="SOP_RO_OK",
                sop_sha256="c" * 64,
                stable_key=node.stable_key,
                module_glob="worker.py",
                trigger_condition="修改 worker.py 前",
                anti_pattern="使用过短心跳",
                required_guard="确认现行心跳阈值",
                support_sb_ids=(sb2,),
                known_at="2026-07-03T00:00:00Z",
            )
        ]
    )
    svc.repo.checkpoint_truncate()
    svc.close()

    def _forbid(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("DDL-initializing store must not be called during search()")

    def _arm_readonly_search(target_svc: TrueSpanV41Service) -> None:
        target_svc.repo.checkpoint_truncate()
        for cache_attr in (
            "_epistemic_store",
            "_project_tree_store",
            "_cognition_store",
            "_metabolism_store",
        ):
            setattr(target_svc, cache_attr, None)
        for getter in (
            "get_epistemic_store",
            "get_project_tree_store",
            "get_cognition_store",
            "get_metabolism_store",
        ):
            monkeypatch.setattr(target_svc, getter, _forbid)

    def _set_ro_mount(readonly: bool) -> None:
        sidecars = [db_path.with_name(db_path.name + ext) for ext in ("", "-wal", "-shm")]
        if readonly:
            for p in sidecars:
                if p.exists():
                    os.chmod(p, stat.S_IREAD)
            if os.name != "nt":
                os.chmod(ro_dir, stat.S_IRUSR | stat.S_IXUSR)
        else:
            if os.name != "nt":
                os.chmod(ro_dir, stat.S_IRWXU)
            for p in sidecars:
                if p.exists():
                    os.chmod(p, stat.S_IREAD | stat.S_IWRITE)

    # Phase A: sidecar tables present, dir+file marked read-only -> zero DDL & zero bytes written
    svc_ro = TrueSpanV41Service(sqlite_path=db_path, compile_profile="work")
    _arm_readonly_search(svc_ro)
    before_a = db_path.read_bytes()
    _set_ro_mount(True)
    try:
        res = svc_ro.search(
            {
                "query": "ro-app worker.py 心跳间隔",
                "scope": "work:ro-app",
                "readout_mode": "compiled_first",
            }
        )
        assert [s["global_id"] for s in res["summaries"]][0] == sb2
        sops_a = (res.get("guardrails") or {}).get("sops") or ()
        assert any(s["sop_id"] == "SOP_RO_OK" for s in sops_a)
        assert db_path.read_bytes() == before_a
        assert not db_path.with_name(db_path.name + "-shm").exists()
    finally:
        _set_ro_mount(False)
        svc_ro.close()

    # Phase B: drop all sidecar tables, mark read-only -> degrades gracefully with 0 DDL
    dropped_tables = (
        "sb_evolution_edges",
        "sb_epistemic_state",
        "sb_terminator_settles",
        "sb_provenance",
        "standing_activity",
        "project_tree_bindings",
        "project_tree_nodes",
        "project_tree_sops",
        "derived_cognition_rejections",
    )
    conn = sqlite3.connect(str(db_path))
    for tbl in dropped_tables:
        conn.execute(f"DROP TABLE IF EXISTS {tbl};")
    conn.commit()
    conn.close()

    svc_ro2 = TrueSpanV41Service(sqlite_path=db_path, compile_profile="work")
    _arm_readonly_search(svc_ro2)
    before_b = db_path.read_bytes()
    _set_ro_mount(True)
    try:
        res2 = svc_ro2.search(
            {
                "query": "ro-app worker.py 心跳间隔",
                "scope": "work:ro-app",
                "readout_mode": "compiled_first",
            }
        )
        assert [s["global_id"] for s in res2["summaries"]][0] == sb2
        assert not res2.get("guardrails")
        assert db_path.read_bytes() == before_b
        assert not db_path.with_name(db_path.name + "-shm").exists()
    finally:
        _set_ro_mount(False)
        svc_ro2.close()

    conn_chk = sqlite3.connect(str(db_path))
    try:
        existing = {
            str(r[0])
            for r in conn_chk.execute(
                "SELECT name FROM sqlite_master WHERE type='table';"
            ).fetchall()
        }
        assert not (existing & set(dropped_tables))
    finally:
        conn_chk.close()




