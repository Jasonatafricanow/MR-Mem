"""Contract & mechanism unit tests for Stage 3 Module 2: D1 Forward Immutable SB Compiler."""

from __future__ import annotations

import json
import re
from pathlib import Path

from mr_mem_aml.truespan.body_proposal import (
    ADMISSION_PATH_FAST,
    admit_or_fallback,
    extract_and_strip_body_proposal,
)
from mr_mem_aml.truespan.contract import (
    STATIC_SYSTEM_PREFIX_END,
    CompiledSB,
    build_window_prompt,
    expand_span_pointers,
    lint_sb_text,
    parse_and_lock_window,
    split_static_dynamic_prompt,
)
from mr_mem_aml.truespan.engine import TrueSpanStore
from mr_mem_aml.truespan.segmenter import (
    presegment_messages,
    render_spans_for_prompt,
    segment_single_message,
)
from mr_mem_aml.truespan.service import TrueSpanV41Service
from mr_mem_aml.truespan.storage_sqlite import SQLiteTrueSpanRepository


def test_natural_segmentation_cures_72c_shredding_and_380c_assistant_blindness() -> None:
    """Verify natural paragraph/code/list segmentation (no 72c or comma/colon shredding)
    and 2,000c assistant prose preservation vs 1,200c heavy code/tool_log digest."""
    user_para = (
        "今天下午我们排查网关路由层 gateway_router.py 的连接抖动问题："
        "初步怀疑是上游保活超时与本地空闲池回收周期重叠，"
        "特别是在高并发写入窗口下，重试队列会出现短时堆积，"
        "请帮我核对一下配置阈值、超时参数以及回退开关的具体行为。"
    )
    assert 100 <= len(user_para) <= 280
    u_spans = segment_single_message(user_para, "user", msg_idx=1, session_id="S_SEG")
    assert len(u_spans) == 1, f"Expected 1 natural paragraph span, got {len(u_spans)}"
    assert u_spans[0].full_text == user_para
    assert u_spans[0].source_kind == "user_authored"

    # Explicit discourse pivot in user prose still splits cleanly at sentence boundary
    pivot_msg = (
        "先把网关连接池空闲超时固定到 90 秒并开启探针采样。"
        "另外顺便记一下，我对花生严重过敏，团队订餐一律避开含花生的配料。"
    )
    p_spans = segment_single_message(pivot_msg, "user", msg_idx=2, session_id="S_SEG")
    assert len(p_spans) == 2
    assert "90 秒" in p_spans[0].full_text
    assert "花生严重过敏" in p_spans[1].full_text

    # Assistant substantive conclusion (~1,500 chars) + 50K code block + 50K stack trace
    asst_conclusion = (
        "经过完整抓包与状态机核对，最终确认连接抖动由三个耦合因素共同触发并已完成修复定案："
        + (
            "在核心路由调度与连接复用路径中，我们将保活心跳间隔锁定为 25s、"
            "最大背压队列设为 4096，并验证零丢包。"
            * 24
        )
        + "最终定论锚点：采用 SINGLE_WRITER_WAL_V2 方案上线。"
    )
    assert 1100 <= len(asst_conclusion) <= 1900
    giant_code = (
        "```python\n# HEAD_CODE_MARKER\n"
        + ("x = x + 1\n" * 5200)
        + "# TAIL_CODE_MARKER\n```"
    )
    giant_log = (
        "Traceback (most recent call last):\n"
        + ('  File "/srv/app/worker.py", line 142, in step\n' * 1200)
        + "RuntimeError: TAIL_TRACE_MARKER pool timeout"
    )
    assert len(giant_code) > 50000
    assert len(giant_log) > 50000

    mixed_spans = presegment_messages(
        [
            {
                "session_id": "S_SEG",
                "role": "assistant",
                "content": f"{asst_conclusion}\n\n{giant_code}",
            },
            {"session_id": "S_SEG", "role": "tool", "content": giant_log},
        ],
        start_msg_idx=3,
    )
    prose_spans = [
        sp for sp in mixed_spans if sp.role == "assistant" and sp.kind == "prose"
    ]
    code_sp = next(sp for sp in mixed_spans if sp.kind == "code")
    log_sp = next(sp for sp in mixed_spans if sp.source_kind == "tool_log")

    # Span.full_text remains 100% lossless across sentence-packed paragraphs + code + logs
    joined_prose = "".join(sp.full_text.replace(" ", "") for sp in prose_spans)
    assert joined_prose == asst_conclusion.replace(" ", "")
    assert len(code_sp.full_text) == len(giant_code)
    assert len(log_sp.full_text) == len(giant_log)

    # Single unbroken 1,500-char assistant prose span is preserved in full up to 2,000c
    # (zero 380c choking), while 50K code & 50K tool_log spans digest to <= 1,200c head+tail
    single_long_asst = prose_spans[0].__class__(
        span_id="M3.1",
        msg_id="M3",
        msg_idx=3,
        part_idx=1,
        session_id="S_SEG",
        role="assistant",
        speaker="Assistant",
        timestamp="",
        kind="prose",
        full_text=asst_conclusion,
        source_kind="user_authored",
    )
    rendered = render_spans_for_prompt([single_long_asst, code_sp, log_sp])
    rendered_entries = [
        chunk.strip()
        for chunk in re.split(r"(?m)^(?=\[M\d+\.\d+\s*\|)", rendered)
        if chunk.strip()
    ]
    assert len(rendered_entries) == 3
    assert "SINGLE_WRITER_WAL_V2" in rendered_entries[0]
    assert " … " not in rendered_entries[0]
    assert "HEAD_CODE_MARKER" in rendered_entries[1]
    assert "TAIL_CODE_MARKER" in rendered_entries[1]
    assert len(rendered_entries[1]) < 1350
    assert "Traceback (most recent call last):" in rendered_entries[2]
    assert "TAIL_TRACE_MARKER" in rendered_entries[2]
    assert len(rendered_entries[2]) < 1350


def test_forward_immutable_json_range_pointers_over_16_spans_and_verify_integrity(
    tmp_path: Path,
) -> None:
    """Verify Forward Immutable SB JSON supports M<k>, M<k>.<a>-<b>, M<k>-M<m>, M<k>.<p>
    pointers, allows >16 spans per SB, and passes SQLite verify_integrity()."""
    messages = []
    for idx in range(1, 23):
        role = "user" if idx % 2 == 1 else "assistant"
        if idx == 4:
            content = (
                "第一段架构分析结论：确认索引写放大根因。\n\n"
                "```sql\nPRAGMA journal_mode=WAL;\n```\n\n"
                "第三段参数核验：写入延迟降至 19ms。"
            )
        else:
            content = (
                f"第 {idx} 步系统联调记录：检查模块 shard_coordinator.py 状态与吞吐表现稳定。"
            )
        messages.append(
            {
                "session_id": "S_RANGE",
                "role": role,
                "timestamp": f"2026-12-20T10:{idx:02d}:00Z",
                "content": content,
            }
        )
    spans = presegment_messages(messages)
    assert len(spans) == 24  # M4 has 3 sub-spans (M4.1, M4.2, M4.3)
    span_map = {sp.span_id: sp for sp in spans}

    expanded, errs = expand_span_pointers(
        ["M1", "M2.1", "M3", "M4.1-3", "M5-M22"],
        span_map,
    )
    assert errs == []
    assert len(expanded) == 24

    forward_json = json.dumps(
        {
            "blocks": [
                {
                    "id": "B1",
                    "spans": ["M1", "M2.1", "M3", "M4.1-3", "M5-M22"],
                    "text": (
                        "用户在 TrueSpan v0.4.6 架构下完成 shard_coordinator.py "
                        "全链路联调并确立 SQLite WAL 写入模式"
                    ),
                    "standing": False,
                    "facets": ["存储联调"],
                    "after": [],
                    "updates": [],
                    "forgets": [],
                    "contradicts": [],
                    "occurred_at_hint": None,
                }
            ],
            "carry_from": None,
        },
        ensure_ascii=False,
    )
    compiled, stop_idx = parse_and_lock_window(
        forward_json,
        spans,
        compile_profile="work",
        atomic_truespan=True,
    )
    assert stop_idx is None
    assert len(compiled) == 1
    assert len(compiled[0].spans) == 24  # > 16 spans/SB passes cleanly
    assert compiled[0].op == "new"
    assert "v0.4.6" in compiled[0].text and "shard_coordinator.py" in compiled[0].text

    repo = SQLiteTrueSpanRepository(tmp_path / "forward_24spans.sqlite")
    store = TrueSpanStore()
    commit_res = repo.commit_window(
        store,
        spans,
        compiled,
        compile_profile="work",
        raw_compiler_response=forward_json,
    )
    assert commit_res["touched_ids"] == ["N1"]
    assert len(store.block_by_id["N1"].spans) == 24
    integrity = repo.verify_integrity()
    assert integrity == {
        "leaked_active_bindings": 0,
        "oversized_atomic_sbs": 0,
        "illegal_self_loops": 0,
        "updates_contradicts_collision": 0,
        "corrupted_vector_blobs": 0,
    }


def test_lint_sb_text_lce_frozen_spo_trunk_preserves_entity_versions_and_rejects_metrics() -> None:
    """Verify LCE_FROZEN §1 (#26 & #34 cross-repo Agent-WorkBench pairing): proper entity/model,
    version, and protocol names (`PostgreSQL`, `TrueSpan V4.1.1`, `HTTP/1.1`, `Mind-Runtime 0.4.6`,
    `Node.js 20.11.0`, `Python 3.12`, `v0.4.6`, `Stage-1`, `bge-small-zh-v1.5`, `INC-03`) survive,
    while bare decimals (`0.85`), raw measurements (`31.5ms`), SHAs (`a1b2c3d4`), formulas,
    step lists, raw code, and bloat fail."""
    clean_spo_text = (
        "用户决定在 TrueSpan V4.1.1（v0.4.6）、Mind-Runtime 0.4.6、Node.js 20.11.0 "
        "与 Python 3.12 环境下通过 HTTP/1.1 将 Stage-1 存储后端切换至 PostgreSQL "
        "并采用 bge-small-zh-v1.5 编码器排查 INC-03 告警"
    )
    assert lint_sb_text(clean_spo_text, domain="rd", expect_cjk=True) == []
    assert lint_sb_text(clean_spo_text, domain="chat", expect_cjk=True) == []

    errs_dec = lint_sb_text("用户将检索阈值固定为 0.85", domain="rd", expect_cjk=True)
    assert any("decimal" in e for e in errs_dec)
    errs_ms = lint_sb_text("用户实测网关延迟降至 31.5ms", domain="rd", expect_cjk=True)
    assert any("measurement" in e or "decimal" in e for e in errs_ms)
    errs_sha = lint_sb_text(
        "用户在提交 a1b2c3d4 与 fc9e268546 修复连接池",
        domain="rd",
        expect_cjk=True,
    )
    assert any("git commit SHA" in e for e in errs_sha)
    errs_eq = lint_sb_text(
        "用户定义评分公式 score = alpha + beta * gamma",
        domain="rd",
        expect_cjk=True,
    )
    assert any("formula" in e for e in errs_eq)
    errs_steps = lint_sb_text(
        "用户执行步骤 1. 停止网关 2. 清理缓存 3. 重启进程",
        domain="rd",
        expect_cjk=True,
    )
    assert any("step list" in e for e in errs_steps)
    with_fence = "记录修复方案 ```python\ndef fix():\n    return True\n``` 已上线"
    assert any("code block" in e for e in lint_sb_text(with_fence, domain="rd", expect_cjk=True))
    bloated = "超长摘要测试记录" * 50
    assert any("340" in e for e in lint_sb_text(bloated, domain="rd", expect_cjk=True))

    # Prompt static prefix remains frozen and enforces Anti-Greedy-Snake Rule 9
    sp = presegment_messages([{"session_id": "S1", "role": "user", "content": "测试前缀稳定性"}])
    p1 = build_window_prompt(sp, compile_profile="work", mode="dynamic")
    p2 = build_window_prompt(
        sp,
        compile_profile="work",
        mode="dynamic",
        reference_timestamp="2026-12-26",
    )
    assert STATIC_SYSTEM_PREFIX_END in p1
    h1, _ = split_static_dynamic_prompt(p1)
    h2, _ = split_static_dynamic_prompt(p2)
    assert h1 == h2
    assert '"blocks"' in h1 and '"carry_from"' in h1
    assert "Rule 9" in h1
    assert "!" not in h1 and "！" not in h1


def test_append_only_immutability_extend_commits_as_new_sb_with_after(tmp_path: Path) -> None:
    """Verify inline `<mr_mem_proposal>` with `action='extend', target_id='N1'` commits
    as a new immutable SB `N2` with `after=['N1']` without mutating `N1.text` or `N1.spans`."""
    svc = TrueSpanV41Service(
        sqlite_path=tmp_path / "immutable_extend.sqlite",
        compile_profile="work",
        compile_fn=lambda _p: (_ for _ in ()).throw(AssertionError("Must stay 0-LLM")),
    )
    try:
        r1 = svc.add(
            {
                "user_id": "u1",
                "session_id": "S_EXT",
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "初始化写入引擎 write_engine.py v0.4.6 基准测试，吞吐 1200 QPS。"
                        ),
                    },
                    {
                        "role": "assistant",
                        "content": "已记录 write_engine.py v0.4.6 基准吞吐 1200 QPS。",
                    },
                ],
                "inline_proposal": {
                    "v": 1,
                    "items": [
                        {
                            "action": "new",
                            "anchors": ["user"],
                            "text": "用户建立 write_engine.py v0.4.6 初始吞吐基准测试",
                        }
                    ],
                },
            }
        )
        assert r1["admission_path"] == ADMISSION_PATH_FAST
        assert r1["touched_ids"] == ["N1"]
        n1_before_text = svc.runtime.store.block_by_id["N1"].text
        n1_before_spans = tuple(svc.runtime.store.block_by_id["N1"].spans)
        assert "v0.4.6" in n1_before_text

        # Host emits <mr_mem_proposal> with action="extend", target_id="N1"
        raw_host_reply = (
            "已完成批量刷盘参数压测，吞吐提升至 3400 QPS（提交 a1b2c3d）。\n"
            '<mr_mem_proposal>{"v":1,"items":[{"action":"extend","target_id":"N1",'
            '"anchors":["user"],'
            '"text":"用户补充完成 write_engine.py Stage-2 批量刷盘吞吐压测"}]}'
            "</mr_mem_proposal>"
        )
        extracted = extract_and_strip_body_proposal(raw_host_reply)
        assert extracted.proposal is not None

        r2 = svc.add(
            {
                "user_id": "u1",
                "session_id": "S_EXT",
                "messages": [
                    {
                        "role": "user",
                        "content": "继续测一下 write_engine.py 开启批量刷盘后的吞吐。",
                    },
                    {"role": "assistant", "content": extracted.clean_reply},
                ],
                "inline_proposal": extracted.proposal_dict,
            }
        )
        assert r2["admission_path"] == ADMISSION_PATH_FAST
        assert r2["compiler_llm_calls"] == 0
        assert r2["touched_ids"] == ["N2"]

        n1_after = svc.runtime.store.block_by_id["N1"]
        n2 = svc.runtime.store.block_by_id["N2"]
        assert n1_after.text == n1_before_text
        assert tuple(n1_after.spans) == n1_before_spans
        assert n2.after == ["N1"]
        assert "N2" in n1_after.continued_by
        assert "Stage-2" in n2.text
        assert any("3400 QPS" in svc.runtime.store.span_by_id[s].full_text for s in n2.spans)

        # Even if N1 rolled out of open_frontier_ids, extend succeeds via new + after=["N1"]
        rolled_spans = presegment_messages(
            [
                {
                    "session_id": "S_EXT",
                    "role": "user",
                    "content": "补充记录第三轮冷启动恢复耗时 18ms。",
                }
            ],
            start_msg_idx=5,
        )
        adm_rolled = admit_or_fallback(
            {
                "v": 1,
                "items": [
                    {
                        "action": "extend",
                        "target_id": "N1",
                        "anchors": ["user"],
                        "text": "用户补充记录 write_engine.py 冷启动恢复表现",
                    }
                ],
            },
            rolled_spans,
            prior_step_ids={"N1", "N2"},
            open_frontier_ids=set(),
            compile_profile="work",
        )
        assert adm_rolled.admitted is True
        assert adm_rolled.compiled_sbs[0].op == "new"
        assert adm_rolled.compiled_sbs[0].after == ["N1"]

        # Engine-level guard: direct CompiledSB(op="extend") also forks a new immutable StoredSB
        direct_sp = presegment_messages(
            [
                {
                    "session_id": "S_EXT",
                    "role": "user",
                    "content": "直接调用存储层扩展接口验证不可变性。",
                }
            ],
            start_msg_idx=6,
        )
        direct_ids = svc.runtime.store.ingest_window(
            direct_sp,
            [
                CompiledSB(
                    id="N1",
                    session_id="S_EXT",
                    spans=["M6.1"],
                    text="存储层直接接收 extend 指令亦自动派生新不可变块",
                    op="extend",
                )
            ],
            compile_profile="work",
        )
        assert direct_ids == ["N3"]
        assert svc.runtime.store.block_by_id["N1"].text == n1_before_text
        assert svc.runtime.store.block_by_id["N3"].after == ["N1"]
        assert all(v == 0 for v in svc.repo.verify_integrity().values())
    finally:
        svc.close()


def test_forgets_comessage_echo_sealing_and_zero_collateral_oversealing(
    tmp_path: Path,
) -> None:
    """Verify `forgets` seals forgotten target spans + assistant/tool echoes (even when
    co-located in the same turn with an innocent sibling rule via `；` / `同时`) with
    ZERO echo leak and ZERO collateral over-sealing."""
    msgs = [
        {
            "session_id": "S_FGT",
            "role": "user",
            "content": "先记一个临时调试口令 VAULT_TOKEN_9942。",
        },
        {"session_id": "S_FGT", "role": "tool", "content": "tool_ack: VAULT_TOKEN_9942 cached"},
        {
            "session_id": "S_FGT",
            "role": "assistant",
            "content": "已记录临时调试口令 VAULT_TOKEN_9942。",
        },
        {
            "session_id": "S_FGT",
            "role": "user",
            "content": (
                "把刚才那个临时调试口令 VAULT_TOKEN_9942 彻底删掉忘掉；"
                "同时把主线日志采样策略定死为全量开启。"
            ),
        },
        {
            "session_id": "S_FGT",
            "role": "assistant",
            "content": (
                "已彻底封存并遗忘 VAULT_TOKEN_9942；同时主线日志采样策略已设置为全量开启。"
            ),
        },
    ]
    spans = presegment_messages(msgs)
    m4_spans = [sp for sp in spans if sp.msg_idx == 4]
    m5_spans = [sp for sp in spans if sp.msg_idx == 5]
    assert len(m4_spans) == 2
    assert len(m5_spans) == 2

    raw_json = json.dumps(
        {
            "blocks": [
                {
                    "id": "B1",
                    "spans": ["M1.1"],
                    "text": "用户记录临时调试口令 VAULT_TOKEN_9942",
                },
                {
                    "id": "B2",
                    "spans": ["M4.2", "M5"],
                    "text": "用户确立主线日志采样策略为全量开启",
                    "standing": True,
                },
                {
                    "id": "B3",
                    "spans": ["M4.1"],
                    "text": "用户指示彻底删除并遗忘临时调试口令",
                    "forgets": ["B1"],
                },
            ],
            "carry_from": None,
        },
        ensure_ascii=False,
    )
    compiled, _ = parse_and_lock_window(raw_json, spans, compile_profile="work")
    by_id = {cb.id: cb for cb in compiled}
    assert set(by_id["B1"].spans) == {"M1.1", "M2.1", "M3.1"}
    assert set(by_id["B2"].spans) == {"M4.2", "M5.2"}
    assert set(by_id["B3"].spans) == {"M4.1", "M5.1"}

    svc = TrueSpanV41Service(
        sqlite_path=tmp_path / "forget_echo.sqlite",
        compile_profile="work",
    )
    try:
        res = svc.add(
            {
                "user_id": "u1",
                "session_id": "S_FGT",
                "messages": msgs,
                "raw_compiler_output": raw_json,
            }
        )
        assert res["status"] == "committed"
        assert svc.runtime.store.sealed_span_ids == {"M1.1", "M2.1", "M3.1", "M4.1", "M5.1"}
        assert "M4.2" not in svc.runtime.store.sealed_span_ids
        assert "M5.2" not in svc.runtime.store.sealed_span_ids

        hit_secret = svc.search(
            {"user_id": "u1", "query": "VAULT_TOKEN_9942", "include_standing": False}
        )
        assert all("VAULT_TOKEN_9942" not in s["text"] for s in hit_secret["summaries"])
        assert all(
            "VAULT_TOKEN_9942" not in s.get("full_text", s.get("text", ""))
            for s in hit_secret["spans"]
        )
        assert "VAULT_TOKEN_9942" not in json.dumps(hit_secret, ensure_ascii=False)

        hit_clean = svc.search({"user_id": "u1", "query": "主线日志采样策略 全量开启"})
        assert len(hit_clean["summaries"]) >= 1
        joined_clean_spans = " ".join(
            s.get("full_text", s.get("text", "")) for s in hit_clean["spans"]
        )
        assert "全量开启" in joined_clean_spans
        assert "VAULT_TOKEN_9942" not in joined_clean_spans
        assert all(v == 0 for v in svc.repo.verify_integrity().values())
    finally:
        svc.close()


def test_carry_from_frontier_cursor_tail_retention_and_k_gt_1_antistall_clamp(
    tmp_path: Path,
) -> None:
    """Verify `carry_from: 'M1'` clamps strictly to `k > 1` so windows never stall, and
    carried tail spans stay in `pending_span_ids` across SQLite restart into the next window."""
    w1_msgs = [
        {
            "session_id": "S_CARRY",
            "role": "user",
            "content": "第一步：把连接最大重试次数定为 3 次。",
        },
        {
            "session_id": "S_CARRY",
            "role": "assistant",
            "content": "已将连接最大重试次数定为 3 次。",
        },
        {
            "session_id": "S_CARRY",
            "role": "user",
            "content": "下一步我想顺便讨论一下分布式锁租约时长怎么设，还没想好具体数值",
        },
    ]
    w1_spans = presegment_messages(w1_msgs)

    # 1. Anti-stall test: `carry_from: "M1"` clamps to k=2 (> 1), consuming M1
    stalled_attempt = json.dumps(
        {
            "blocks": [
                {
                    "id": "B1",
                    "spans": ["M1"],
                    "text": "用户要求调整连接最大重试次数配置",
                }
            ],
            "carry_from": "M1",
        },
        ensure_ascii=False,
    )
    cbs_clamped, stop_clamped = parse_and_lock_window(
        stalled_attempt,
        w1_spans,
        compile_profile="work",
    )
    assert len(cbs_clamped) == 1
    assert stop_clamped == 1

    # 2. Streaming carry_from="M3" -> M3 retained in pending_span_ids across restart
    db_path = tmp_path / "carry_stream.sqlite"
    w1_override = json.dumps(
        {
            "blocks": [
                {
                    "id": "B1",
                    "spans": ["M1", "M2"],
                    "text": "用户与助手确立连接最大重试次数策略",
                }
            ],
            "carry_from": "M3",
        },
        ensure_ascii=False,
    )
    svc = TrueSpanV41Service(sqlite_path=db_path, compile_profile="work")
    try:
        r1 = svc.add(
            {
                "user_id": "u1",
                "session_id": "S_CARRY",
                "messages": w1_msgs,
                "raw_compiler_output": w1_override,
            }
        )
        assert r1["stop_msg_idx"] == 2
        assert r1["pending_span_ids"] == ["M3.1"]
        assert r1["touched_ids"] == ["N1"]
    finally:
        svc.close()

    compiled_prompts: list[str] = []

    def _w2_compiler(prompt: str) -> str:
        compiled_prompts.append(prompt)
        return json.dumps(
            {
                "blocks": [
                    {
                        "id": "B1",
                        "spans": ["M3.1", "M4", "M5"],
                        "text": "用户与助手讨论并正式定死分布式锁租约时长参数",
                        "after": ["N1"],
                    }
                ],
                "carry_from": None,
            },
            ensure_ascii=False,
        )

    svc2 = TrueSpanV41Service(
        sqlite_path=db_path,
        compile_profile="work",
        compile_fn=_w2_compiler,
        add_fallback_mode="online_llm",
    )
    try:
        pend_restored = [sp.span_id for sp in svc2.runtime._pending_frontier_spans("S_CARRY")]
        assert "M3.1" in pend_restored

        r2 = svc2.add(
            {
                "user_id": "u1",
                "session_id": "S_CARRY",
                "messages": [
                    {"role": "assistant", "content": "建议结合心跳周期将分布式锁租约设为 15s。"},
                    {"role": "user", "content": "好，那就把分布式锁租约正式定死为 15s。"},
                ],
            }
        )
        assert len(compiled_prompts) == 1
        assert "M3.1" in compiled_prompts[0]
        assert r2["touched_ids"] == ["N2"]
        assert r2["pending_span_ids"] == []
        assert "M3.1" in svc2.runtime.store.block_by_id["N2"].spans
        assert svc2.runtime.store.block_by_id["N2"].after == ["N1"]
        assert all(v == 0 for v in svc2.repo.verify_integrity().values())
    finally:
        svc2.close()


def test_no_online_compiler_leaves_spans_in_pending_without_fake_220c_sbs(tmp_path: Path) -> None:
    """Verify `add` and `defer_compile` / `sleep` without an LLM compiler leave raw spans
    cleanly in `pending_span_ids` with ZERO fake `[deterministic] 220c` SBs."""
    db_path = tmp_path / "no_fake_sbs.sqlite"
    svc = TrueSpanV41Service(
        sqlite_path=db_path,
        compile_profile="work",
        compile_fn=None,
        sleep_llm_fn=None,
    )
    try:
        r_sync = svc.add(
            {
                "user_id": "u1",
                "session_id": "S_PEND",
                "messages": [
                    {
                        "role": "user",
                        "content": "离线无编译器写入第一条原始架构笔记 PENDING_NOTE_ALPHA。",
                    }
                ],
            }
        )
        assert r_sync["status"] == "committed"
        assert r_sync["touched_ids"] == []
        assert r_sync["pending_span_ids"] == ["M1.1"]
        assert len(svc.runtime.store.blocks) == 0

        r_def = svc.add(
            {
                "user_id": "u1",
                "session_id": "S_PEND",
                "defer_compile": True,
                "messages": [
                    {
                        "role": "user",
                        "content": "离线延迟编译写入第二条原始架构笔记 PENDING_NOTE_BETA。",
                    }
                ],
            }
        )
        assert r_def["status"] == "committed"
        assert r_def["touched_ids"] == []
        assert len(svc.runtime.store.blocks) == 0

        # Running sleep() while sleep_llm_fn is still None must NOT fabricate fake 220c SBs
        sl_no_llm = svc.sleep({})
        assert sl_no_llm["healthy"] is True
        assert len(svc.runtime.store.blocks) == 0
        assert sl_no_llm["deferred_compile"]["remaining_pending"] == 2
        pend_sids = [sp.span_id for sp in svc.runtime._pending_frontier_spans("S_PEND")]
        assert pend_sids == ["M1.1", "M2.1"]

        ss = svc.session_search(
            {
                "user_id": "u1",
                "query": "PENDING_NOTE_ALPHA",
                "match_mode": "literal",
            }
        )
        assert ss["total_windows"] == 1
        assert all(v == 0 for v in svc.repo.verify_integrity().values())
    finally:
        svc.close()
