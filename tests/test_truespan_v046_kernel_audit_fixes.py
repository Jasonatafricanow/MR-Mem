"""Regression tests for the 7 production kernel fixes caught during SLQ v3.0 / v3.1 audits."""

from __future__ import annotations

import re
from pathlib import Path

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


