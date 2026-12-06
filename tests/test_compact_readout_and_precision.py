"""Acceptance tests for default raw_pieces, single-newline splitting, adopted assistant
sub-paragraph pointers, compact profile + Path B short raw quotes, and Step 1 retry retention."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mr_mem_aml import line_read as lr
from mr_mem_aml import moves as mv
from mr_mem_aml.compiler import SemanticCompiler
from mr_mem_aml.config import RuntimeConfig
from mr_mem_aml.raw_arm import RAW_PART_CHARS, reply_parts
from mr_mem_aml.runtime import MemoryRuntime
from tests.aml_live_backend import _SBS, LiveBackend

pytest.importorskip("lce")


def test_single_newline_long_message_splits_into_numbered_paragraphs():
    # Single-newline multi-item list (>=500 chars, zero blank lines, zero code fences)
    items = [
        "1. 第一阶段接口联调与字段校验：确认所有下游回调签名参数、幂等令牌校验与重试退避策略，"
        "同时梳理异常告警链路与超时降级预案，确保联调验收在 12 月 05 日前完成。",
        "2. 第二阶段灰度切流与指标观测：按 10% 至 50% 分批放量并持续监控核心链路错误率与 "
        "P99 延迟阈值，结合链路追踪定位慢查询，目标延迟控制在 180 毫秒以内。",
        "3. 第三阶段权限收敛与审计复核：生产查询接口默认降级为只读模式并关闭批量导出权限，"
        "所有敏感操作接入审计日志留痕，明确初检 12/11、复查 12/15 必须闭环。",
        "4. 第四阶段压测演练与回滚预案：模拟主库只读故障切换、连接池耗尽与缓存击穿场景，"
        "验证自动熔断与一键回滚脚本耗时达标，演练窗口定在周四晚 22:30。",
        "5. 第五阶段正式上线与值班交接：发布生产变更单并归档监控基线报表与值班通讯录，"
        "同步做好跨团队应急联动演练，留存核心参数快照 30 天供事后核对。",
        "6. 第六阶段复盘归档与容量巡检：核对全链路错误率与磁盘水位基线，汇总优化项清单，"
        "确认次月扩容窗口与值班排期在 12 月 28 日前完成签收。",
    ]
    text = "\n".join(items)
    assert len(text) >= 460 and "\n\n" not in text

    paras = mv.paragraphs(text)
    assert len(paras) >= 2

    spans = mv.piece_spans(text)
    assert len(spans) == len(paras)
    for (s, e), p in zip(spans, paras, strict=True):
        assert text[s:e] == p

    # Compiler _read_blocks preserves paragraph count and retains paragraph tails (dates/figures)
    compiler = SemanticCompiler(LiveBackend(), scene="chat", assistant_head=300, blocks=True)
    short = compiler._read_blocks(text)
    assert len(mv.paragraphs(short)) == len(paras)
    assert "12 月 28 日" in short or "签收" in short

    # raw_arm.reply_parts splits >RAW_PART_CHARS single-newline region into multiple parts
    long_single_nl = text + "\n" + text
    parts = reply_parts(long_single_nl, [(0, len(long_single_nl))])
    assert len(parts) >= 2
    assert sum(e - b for b, e in parts[0]) >= RAW_PART_CHARS

    # Short single-newline text and fenced code cases remain identical to legacy behavior
    assert mv.paragraphs("one line") == ["one line"]
    assert mv.paragraphs("line one\nline two") == ["line one\nline two"]
    assert mv.paragraphs("my code:\n```py\nx = 1\n```\nwhy?") == [
        "my code:",
        "```py\nx = 1\n```",
        "why?",
    ]
    long_code = "```python\n" + "\n".join(f"x_{i} = {i}" for i in range(40)) + "\n```"
    assert len(long_code) >= 240
    assert mv.paragraphs(long_code) == [long_code]


@pytest.mark.parametrize(
    ("turns", "holder", "stance", "expect_carried"),
    [
        ("M1.3,M2", "self", "plan", True),
        ("M1-M2", "self", "plan", True),
        ("M1.3,M2", "self", "question", False),
        ("M1-M2", "self", "hypothetical", False),
    ],
)
def test_adopted_assistant_conclusion_carried_under_human_decision_sb_without_verbose_leak(
    tmp_path: Path, turns: str, holder: str, stance: str, expect_carried: bool
):
    from mr_mem.memory.embedding import EmbeddingIdentity
    from mr_mem.memory.providers.qdrant import open_qdrant_index

    bg1 = (
        "背景铺垫第一段：我们先梳理过去半年历史工单里的通用多租户隔离原则与运维规范，"
        "其中包括角色继承链条、菜单级访问边界以及跨区域同步延迟的常规治理建议。" * 10
    )
    bg2 = (
        "背景铺垫第二段：对比三种可选改造路径后，全量重写鉴权网关周期过长且影响面过大，"
        "临时放宽白名单又会扩大暴露面，因此需要折中推进并分阶段验收。" * 10
    )
    conclusion = (
        "核心排期与接口控制结论：12/11 初检，12/15 复查，接口设为只读。"
        "其余配套监控告警、审计留痕与灰度切换步骤按标准变更单执行，确保每一项验收节点"
        "均有明确责任人与回滚基线，待复查全部通过后再评估是否放开写入通道，"
        "并同步更新运维手册、值班交接清单、权限变更审批模板以及跨团队联动演练记录"
        "和日常巡检项，确保线上接口稳定可控运行，避免未授权变更引发数据风险。"
        "联调窗口期内所有读写调用均保留全链路日志追踪，便于复盘核验每一条参数变更"
        "与异常告警响应耗时，确保验收闭环完整可追溯；后续如涉及写入白名单临时放行，"
        "需经双人复核审批并自动在到期后回收只读策略，所有变更记录统一归档至审计库留存备查，"
        "同时同步知会值班负责人完成最终确认。"
    )
    assert len(conclusion) >= RAW_PART_CHARS
    ai_reply = "\n\n".join([bg1, bg2, conclusion])
    assert len(ai_reply) >= 1500
    assert len(bg1) + len(bg2) >= 1200

    class DecisionCompiler(LiveBackend):
        def complete(self, prompt: str) -> str:
            if _SBS.search(prompt):
                return super().complete(prompt)
            sbs = [
                {
                    "turns": turns,
                    "text": "人确认采用助手给出的复查安排和接口权限方案",
                    "matter": "复查安排和接口权限方案确认",
                    "logic": None,
                    "holder": holder,
                    "stance": stance,
                    "when": "before",
                    "status": "confirmed",
                    "standing": False,
                }
            ]
            return "ANALYSIS: test\nJSON:\n" + json.dumps(sbs, ensure_ascii=False) + "\nSTOP: M2"

    class PlanEmbedding:
        dimension = 4

        @property
        def identity(self) -> EmbeddingIdentity:
            return EmbeddingIdentity("test", "plan-4d", 4, "v1")

        def embed(self, text: str) -> list[float]:
            if any(k in text for k in ("复查安排", "接口权限")):
                return [1.0, 0.0, 0.0, 0.0]
            return [0.0, 1.0, 0.0, 0.0]

        def embed_many(self, texts: list[str]) -> list[list[float]]:
            return [self.embed(t) for t in texts]

    config = RuntimeConfig(
        data_dir=tmp_path / "data",
        compiler={"type": "command", "argv": ["x"]},
        compile_window={"soft": 2, "hard": 4},
        scene="chat",
        raw_base=True,
        raw_pieces=True,
        line_read={
            "by_stretch": True,
            "raw_k": 10,
            "sb_k": 10,
            "sbs": 4,
            "hit_anchors": True,
            "assistant": "told",
            "told_finds": False,
            "marks": False,
            "raw_of_sb": "hits",
            "sb_raw": True,
            "raw_under_sb": True,
            "adopted_ai_max_chars": 360,
        },
    )
    rt = MemoryRuntime(
        config, compiler=SemanticCompiler(DecisionCompiler(), scene="chat", blocks=True)
    )
    emb = PlanEmbedding()
    rt.embedding = emb
    rt.index = open_qdrant_index(
        index_root=tmp_path / "data" / "index",
        canonical_path=rt.canonical_path,
        namespace="aml",
        embedding=emb,
        create=True,
    )
    rt.core.canonical.projection_queue().register_projection_target(rt.index.target)
    try:
        rt.add(
            {
                "request_id": "req-plan",
                "user_id": "u1",
                "session_id": "s1",
                "messages": [
                    {
                        "role": "assistant",
                        "content": ai_reply,
                        "timestamp": 1_700_000_000_000,
                    },
                    {
                        "role": "user",
                        "content": "好，就按这个方案定",
                        "timestamp": 1_700_000_060_000,
                    },
                ],
            }
        )
        rt.flush()
        # Broad query intentionally omits "12/11" and "只读"
        res = rt.search(
            {"user_id": "u1", "query": "上个月定的复查安排和接口权限", "top_k": 10}
        )
        text = "\n".join(i["content"] for i in res["data"])
        assert "复查安排和接口权限" in text
        if expect_carried:
            assert "12/11" in text and "只读" in text
            # Keep assistant provenance prefix; never masquerade as user speech
            ai_lines = [ln for ln in text.splitlines() if "12/11" in ln]
            assert ai_lines and any("助手]" in ln or "Agent]" in ln for ln in ai_lines)
        elif stance == "hypothetical":
            assert "12/11" not in text and "只读" not in text
        # Verbose ~1,200-char background padding is never leaked in any case
        assert "背景铺垫第一段" not in text
        assert "背景铺垫第二段" not in text

        # Also verify pure downward words() whole-pointer adoption (zero raw_records hits)
        from datetime import UTC, datetime

        t_now = datetime(2026, 11, 10, 10, 0, tzinfo=UTC)
        five_para_ai = "\n\n".join(
            [
                bg1,
                bg2,
                "复查排期与接口权限结论：12/11 初检，12/15 复查，接口设为只读。",
                "补充说明第四段：其余常规部署注意事项按文档执行。" * 5,
                "收尾致谢第五段：如有疑问随时继续交流。" * 5,
            ]
        )
        raw_map = {
            "r_ai": lr.RawMessage(five_para_ai, "assistant", t_now, (1, 1)),
            "r_u": lr.RawMessage("好，就按这个方案定", "user", t_now, (1, 2)),
        }
        step_map = {
            "sb1": lr.Step(
                "人确认采用助手给出的复查排期和接口权限方案",
                t_now,
                True,
                (1, 1),
                holder=holder,
                stance=stance,
            )
        }
        ptr_map = {
            "sb1": {
                "chars": True,
                "own": {"r_ai": None, "r_u": [(0, len("好，就按这个方案定"))]},
                "parts": [],
            }
        }
        direct = lr.compose(
            "上个月定的复查安排和接口权限",
            ["sb1"],
            [],
            step=step_map.__getitem__,
            sources=lambda _: ["r_ai", "r_u"],
            parents=lambda _: [],
            children=lambda _: [],
            message=raw_map.get,
            lang="zh",
            policy=lr.LineReadPolicy(
                by_stretch=True,
                sbs=4,
                assistant="told",
                marks=False,
                raw_of_sb="hits",
                sb_raw=True,
                raw_under_sb=True,
                adopted_ai_max_chars=360,
            ),
            pointers=ptr_map.get,
            blocks_of=lambda _: ["sb1"],
        )
        direct_text = "\n".join(i["content"] for i in direct)
        if expect_carried:
            assert "12/11" in direct_text and "只读" in direct_text
            assert any("助手]" in ln for ln in direct_text.splitlines() if "12/11" in ln)
        else:
            assert "12/11" not in direct_text and "只读" not in direct_text
        assert "背景铺垫第一段" not in direct_text
        assert "补充说明第四段" not in direct_text
    finally:
        rt.close()


def test_compact_profile_caps_volume_and_pathb_rescues_cross_week_figure(tmp_path: Path):
    from mr_mem.memory.embedding import EmbeddingIdentity
    from mr_mem.memory.providers.qdrant import open_qdrant_index
    from mr_mem_aml.raw_arm import RawArm

    # Verify compact profile preset and personal-local.json config load cleanly
    compact_pol = lr.LineReadPolicy.of({"profile": "compact"})
    assert compact_pol.by_stretch is True
    assert compact_pol.hit_anchor_k == 6
    assert compact_pol.pathb_skeleton_chars == 1200
    assert compact_pol.pathb_raw_max_chars == 240
    assert compact_pol.readout_tokens == 1800
    personal_cfg = RuntimeConfig.load(Path("examples/runtime.personal-local.json"))
    assert personal_cfg.raw_pieces is True
    personal_pol = lr.LineReadPolicy.of(personal_cfg.line_read)
    assert personal_pol.standing_max_chars == 1200

    class ClusterEmbedding:
        """Deterministic 4D embeddings: mortgage/loan SBs cluster on dim 0; distractors spread
        across dims 1-3 so Path B unites Week 1 & Week 2 without pulling distractors."""

        dimension = 4

        @property
        def identity(self) -> EmbeddingIdentity:
            return EmbeddingIdentity("test", "cluster-4d", 4, "v1")

        def embed(self, text: str) -> list[float]:
            if any(k in text for k in ("房贷", "按揭", "月供", "农商行", "固定还款")):
                if "固定还款" in text or "农商行" in text:
                    return [0.96, 0.28, 0.0, 0.0]
                return [0.99, 0.14, 0.0, 0.0]
            if "预算" in text or "核对" in text:
                return [0.35, 0.85, 0.35, 0.15]
            return [0.05, 0.1, 0.7, 0.7]

        def embed_many(self, texts: list[str]) -> list[list[float]]:
            return [self.embed(t) for t in texts]

    class MultiWeekCompiler(LiveBackend):
        def complete(self, prompt: str) -> str:
            if _SBS.search(prompt):
                return super().complete(prompt)
            if "农商行那边每月 3500 照旧" in prompt:
                sbs = [
                    {
                        "turns": "M1",
                        "text": "人说明一笔固定还款维持原计划不变",
                        "matter": "固定还款计划维持不变",
                        "logic": None,
                        "holder": "self",
                        "stance": "fact",
                        "when": "before",
                        "status": "confirmed",
                        "standing": False,
                    }
                ]
                return (
                    "ANALYSIS: week1\nJSON:\n"
                    + json.dumps(sbs, ensure_ascii=False)
                    + "\nSTOP: M1"
                )
            if "下个月按揭和房贷月供预算重新核对" in prompt:
                sbs = [
                    {
                        "turns": "M1",
                        "text": "人安排核对下月房贷按揭月供预算",
                        "matter": "房贷按揭月供预算核对",
                        "logic": None,
                        "holder": "self",
                        "stance": "plan",
                        "when": "after",
                        "status": "likely",
                        "standing": False,
                    }
                ]
                return (
                    "ANALYSIS: week2\nJSON:\n"
                    + json.dumps(sbs, ensure_ascii=False)
                    + "\nSTOP: M1"
                )
            # Distractor sessions
            import re

            m = re.search(r"闲聊记录#(\d+)", prompt)
            idx = m.group(1) if m else "0"
            sbs = [
                {
                    "turns": "M1",
                    "text": f"人提到闲聊预算核对杂项编号{idx}",
                    "matter": f"闲聊预算核对杂项{idx}",
                    "logic": None,
                    "holder": "self",
                    "stance": "claim",
                    "when": "before",
                    "status": "confirmed",
                    "standing": False,
                }
            ]
            return (
                "ANALYSIS: chat\nJSON:\n"
                + json.dumps(sbs, ensure_ascii=False)
                + "\nSTOP: M1"
            )

    config = RuntimeConfig(
        data_dir=tmp_path / "data",
        compiler={"type": "command", "argv": ["x"]},
        compile_window={"soft": 1, "hard": 2, "measure": "messages"},
        scene="chat",
        raw_base=True,
        raw_pieces=True,
        line_read={"profile": "aml"},
    )
    rt = MemoryRuntime(
        config, compiler=SemanticCompiler(MultiWeekCompiler(), scene="chat", blocks=True)
    )
    emb = ClusterEmbedding()
    rt.embedding = emb
    rt.raw = RawArm(emb)
    rt.index = open_qdrant_index(
        index_root=tmp_path / "data" / "index",
        canonical_path=rt.canonical_path,
        namespace="aml",
        embedding=emb,
        create=True,
    )
    rt.core.canonical.projection_queue().register_projection_target(rt.index.target)
    try:
        base_ts = 1_700_000_000_000
        # Week 1: isolated cross-week short utterance without "房贷/预算/核对" keywords
        rt.add(
            {
                "request_id": "req-w1",
                "user_id": "u1",
                "session_id": "sess-w1",
                "messages": [
                    {
                        "role": "user",
                        "content": "农商行那边每月 3500 照旧",
                        "timestamp": base_ts,
                    }
                ],
            }
        )
        # 14 marginal distractor sessions sharing weak lexical terms ("预算", "核对")
        for i in range(14):
            filler = (
                f"闲聊记录#{i}：关于周末采购预算和零碎清单核对，"
                + "顺便聊聊天气、咖啡豆烘焙参数、阳台绿植浇水频率以及通勤路线琐事。" * 4
            )
            rt.add(
                {
                    "request_id": f"req-d{i}",
                    "user_id": "u1",
                    "session_id": f"sess-d{i}",
                    "messages": [
                        {
                            "role": "user",
                            "content": filler,
                            "timestamp": base_ts + (i + 1) * 86_400_000,
                        }
                    ],
                }
            )
        # Week 3: query-adjacent mortgage budget review
        rt.add(
            {
                "request_id": "req-w3",
                "user_id": "u1",
                "session_id": "sess-w3",
                "messages": [
                    {
                        "role": "user",
                        "content": "下个月按揭和房贷月供预算重新核对一下",
                        "timestamp": base_ts + 20 * 86_400_000,
                    }
                ],
            }
        )
        rt.flush()

        # Wide AML readout pulls all marginal hits (>5KB)
        wide = rt.search({"user_id": "u1", "query": "房贷月供预算核对", "top_k": 50})
        wide_text = "\n".join(i["content"] for i in wide["data"])
        wide_bytes = len(wide_text.encode("utf-8"))

        # Single-request override to compact profile caps volume <= 5KB and rescues figure
        compact = rt.search(
            {"user_id": "u1", "query": "房贷月供预算核对", "top_k": 50, "profile": "compact"}
        )
        compact_text = "\n".join(i["content"] for i in compact["data"])
        compact_bytes = len(compact_text.encode("utf-8"))

        assert wide_bytes > 5120
        assert compact_bytes <= 5120
        assert compact_bytes < wide_bytes
        assert "农商行" in compact_text and "3500" in compact_text

        # Single-request max_tokens override works cleanly
        tight = rt.search(
            {
                "user_id": "u1",
                "query": "房贷月供预算核对",
                "top_k": 50,
                "profile": "compact",
                "max_tokens": 300,
            }
        )
        assert tight["data"]
    finally:
        rt.close()


def test_ask_json_retains_cross_turn_constraint_and_names_reused_claim():
    prompts_seen: list[str] = []
    mixed_claim = "The person combines unrelated topics from M1 and M2 into one mixed claim"

    class ThreeAttemptBackend:
        def complete(self, prompt: str) -> str:
            prompts_seen.append(prompt)
            attempt = len(prompts_seen)
            if attempt == 1:
                # Invalid: M1 spills across M3's turn into M4 -> triggers Cross-turn SB
                sbs = [
                    {
                        "turns": "M1-M2,M4",
                        "text": mixed_claim,
                        "when": "before",
                        "status": "confirmed",
                        "standing": False,
                    },
                    {
                        "turns": "M3",
                        "text": "The person checks the deployment logs",
                        "when": "before",
                        "status": "confirmed",
                        "standing": False,
                    },
                ]
                return "ANALYSIS: bad1\nJSON:\n" + json.dumps(sbs) + "\nSTOP: M4"
            if attempt == 2:
                # Fixes turns split, but reuses the exact blacklisted mixed_claim text!
                sbs = [
                    {
                        "turns": "M1-M2",
                        "text": mixed_claim,
                        "when": "before",
                        "status": "confirmed",
                        "standing": False,
                    },
                    {
                        "turns": "M3-M4",
                        "text": "The person checks the deployment logs",
                        "when": "before",
                        "status": "confirmed",
                        "standing": False,
                    },
                ]
                return "ANALYSIS: bad2\nJSON:\n" + json.dumps(sbs) + "\nSTOP: M4"
            # Attempt 3: clean split and rewritten claims
            sbs = [
                {
                    "turns": "M1-M2",
                    "text": "The person asks about database backups",
                    "when": "before",
                    "status": "confirmed",
                    "standing": False,
                },
                {
                    "turns": "M3-M4",
                    "text": "The person checks the deployment logs",
                    "when": "before",
                    "status": "confirmed",
                    "standing": False,
                },
            ]
            return "ANALYSIS: ok\nJSON:\n" + json.dumps(sbs) + "\nSTOP: M4"

    from datetime import UTC, datetime

    from mr_mem_aml.source_store import RawMessage as StoreRawMessage

    t0 = datetime(2026, 12, 1, 10, 0, tzinfo=UTC)
    msgs = (
        StoreRawMessage(
            record_id="r1",
            request_id="req1",
            user_id="u1",
            session_id="s1",
            index=0,
            role="user",
            content="Please review the nightly database backup schedule.",
            occurred_at=t0,
            fingerprint="fp1",
        ),
        StoreRawMessage(
            record_id="r2",
            request_id="req1",
            user_id="u1",
            session_id="s1",
            index=1,
            role="assistant",
            content="Nightly backups run at 02:00 UTC.",
            occurred_at=t0,
            fingerprint="fp2",
        ),
        StoreRawMessage(
            record_id="r3",
            request_id="req1",
            user_id="u1",
            session_id="s1",
            index=2,
            role="user",
            content="Also check the production deployment logs from last night.",
            occurred_at=t0,
            fingerprint="fp3",
        ),
        StoreRawMessage(
            record_id="r4",
            request_id="req1",
            user_id="u1",
            session_id="s1",
            index=3,
            role="assistant",
            content="Deployment logs show zero errors.",
            occurred_at=t0,
            fingerprint="fp4",
        ),
    )

    compiler = SemanticCompiler(ThreeAttemptBackend(), scene="chat", blocks=True, attempts=3)
    blocks = compiler.compile(msgs, (), {"language": "en"})
    assert len(blocks) == 2
    assert len(prompts_seen) == 3

    p3 = prompts_seen[2]
    assert "previous output was invalid" in p3
    assert mixed_claim in p3
    assert "Cross-turn SB" in p3


def test_standing_mode_relevant_omits_unrelated_and_caps_standing_max_chars():
    from datetime import UTC, datetime

    t1 = datetime(2026, 11, 1, 9, 0, tzinfo=UTC)
    t2 = datetime(2026, 11, 2, 9, 0, tzinfo=UTC)
    t3 = datetime(2026, 11, 3, 9, 0, tzinfo=UTC)
    long_pref = (
        "Always reply in structured Markdown tables with concise bullet takeaways, "
        "avoid verbose preambles, include explicit edge-case checklists, "
        + "and verify every numeric unit before answering. " * 20
    )
    msgs = {
        "rs1": lr.RawMessage(long_pref, "user", t1, (1, 1)),
        "rs2": lr.RawMessage(
            "Remember my cat's name is Mochi and she eats tuna.", "user", t2, (2, 1)
        ),
        "rm1": lr.RawMessage("The database migration is scheduled for Friday.", "user", t3, (3, 1)),
    }
    steps = {
        "st1": lr.Step("The person sets Markdown formatting rules", t1, True, (1, 1)),
        "st2": lr.Step("The person notes cat diet preference", t2, True, (2, 1)),
        "main": lr.Step("The person sets database migration schedule", t3, True, (3, 1)),
    }
    src = {"st1": ["rs1"], "st2": ["rs2"], "main": ["rm1"]}

    # Unrelated query under compact/relevant mode: no standing item emitted at all
    items_unrelated = lr.compose(
        "database migration Friday",
        ["main"],
        ["rm1"],
        step=steps.__getitem__,
        sources=src.__getitem__,
        parents=lambda _: [],
        children=lambda _: [],
        message=msgs.get,
        lang="en",
        policy=lr.LineReadPolicy.of({"profile": "compact"}),
        standing=["st1", "st2"],
        blocks_of=lambda r: [b for b, rs in src.items() if r in rs],
    )
    assert all(i["id"] != "standing" for i in items_unrelated)
    assert [i["id"] for i in items_unrelated] == ["line:main"]

    # Relevant query keeps matching standing SB within standing_max_chars (drops long raw)
    items_related = lr.compose(
        "Markdown formatting rules",
        ["main"],
        ["rm1"],
        step=steps.__getitem__,
        sources=src.__getitem__,
        parents=lambda _: [],
        children=lambda _: [],
        message=msgs.get,
        lang="en",
        policy=lr.LineReadPolicy.of({"profile": "compact", "standing_max_chars": 300}),
        standing=["st1", "st2"],
        blocks_of=lambda r: [b for b, rs in src.items() if r in rs],
    )
    st_items = [i for i in items_related if i["id"] == "standing"]
    assert len(st_items) == 1
    assert "Markdown formatting rules" in st_items[0]["content"]
    assert "cat diet" not in st_items[0]["content"]
    assert len(st_items[0]["content"]) <= 300

    # standing_mode="off" suppresses standing even when relevant
    items_off = lr.compose(
        "Markdown formatting rules",
        ["main"],
        ["rm1"],
        step=steps.__getitem__,
        sources=src.__getitem__,
        parents=lambda _: [],
        children=lambda _: [],
        message=msgs.get,
        lang="en",
        policy=lr.LineReadPolicy(standing_mode="off", marks=False),
        standing=["st1", "st2"],
        blocks_of=lambda r: [b for b, rs in src.items() if r in rs],
    )
    assert all(i["id"] != "standing" for i in items_off)


def test_ai_rare_finds_rescues_assistant_only_permille_and_readonly_tokens(tmp_path: Path):
    class RareCompiler(LiveBackend):
        def complete(self, prompt: str) -> str:
            if _SBS.search(prompt):
                return super().complete(prompt)
            sbs = [
                {
                    "turns": "M1",
                    "text": "人询问费率方案并展开背景讨论",
                    "matter": "费率与权限背景讨论",
                    "logic": None,
                    "holder": "self",
                    "stance": "claim",
                    "when": "before",
                    "status": "confirmed",
                    "standing": False,
                },
                {
                    "turns": "M2",
                    "text": "助手说明了具体费率标准与接口访问模式",
                    "matter": "费率标准与接口访问模式",
                    "logic": None,
                    "holder": "assistant",
                    "stance": "fact",
                    "when": "before",
                    "status": "confirmed",
                    "standing": False,
                },
                {
                    "turns": "M3-M4",
                    "text": "人假设性探讨了另一套虚构方案",
                    "matter": "假设方案探讨",
                    "logic": None,
                    "holder": "self",
                    "stance": "hypothetical",
                    "when": "before",
                    "status": "confirmed",
                    "standing": False,
                },
            ]
            return "ANALYSIS: rare\nJSON:\n" + json.dumps(sbs, ensure_ascii=False) + "\nSTOP: M4"

    config = RuntimeConfig(
        data_dir=tmp_path / "data",
        compiler={"type": "command", "argv": ["x"]},
        compile_window={"soft": 4, "hard": 8, "measure": "messages"},
        scene="chat",
        raw_base=True,
        raw_pieces=True,
        line_read={"profile": "compact"},
    )
    rt = MemoryRuntime(
        config, compiler=SemanticCompiler(RareCompiler(), scene="chat", blocks=True)
    )
    try:
        # Long (>2500 chars) normal human discussion without pasted blob must not block AI raw
        long_human = "我们从业务角度梳理了渠道结算流程、对账周期与常规风控要求。" * 100
        assert len(long_human) > 2500
        ai_detail = (
            "背景说明：通道费率按月度阶梯核算，具体口径以协议附件为准。\n\n"
            "最终核定标准：渠道手续费率为 0.12‰，生产查询接口设为只读。"
        )
        rt.add(
            {
                "request_id": "req-rare",
                "user_id": "u1",
                "session_id": "s1",
                "messages": [
                    {"role": "user", "content": long_human, "timestamp": 1_700_000_000_000},
                    {"role": "assistant", "content": ai_detail, "timestamp": 1_700_000_060_000},
                    {
                        "role": "user",
                        "content": "假如我们虚构一个测试档位呢？",
                        "timestamp": 1_700_000_120_000,
                    },
                    {
                        "role": "assistant",
                        "content": "假设性示例费率可以是 9.99‰。",
                        "timestamp": 1_700_000_180_000,
                    },
                ],
            }
        )
        rt.flush()

        # Compact profile (ai_rare_finds=True) rescues 0.12‰ & 只读 from assistant chunk
        r_permille = rt.search({"user_id": "u1", "query": "0.12‰ 费率", "top_k": 10})
        t_permille = "\n".join(i["content"] for i in r_permille["data"])
        assert "0.12‰" in t_permille

        r_ro = rt.search({"user_id": "u1", "query": "生产查询接口只读", "top_k": 10})
        t_ro = "\n".join(i["content"] for i in r_ro["data"])
        assert "只读" in t_ro

        # Hypothetical SB stays blocked even with ai_rare_finds=True
        r_hyp = rt.search({"user_id": "u1", "query": "9.99‰ 虚构费率", "top_k": 10})
        t_hyp = "\n".join(i["content"] for i in r_hyp["data"])
        assert "9.99‰" not in t_hyp

        # Under AML wide profile (ai_rare_finds=False), pure-assistant SB stays suppressed
        r_aml = rt.search(
            {"user_id": "u1", "query": "0.12‰ 费率", "top_k": 10, "profile": "aml"}
        )
        t_aml = "\n".join(i["content"] for i in r_aml["data"])
        assert "0.12‰" not in t_aml
    finally:
        rt.close()


def test_ssl_context_certifi_fallback_and_dashscope_key_autodetect(monkeypatch):
    import ssl
    import sys
    import types

    from mr_mem_aml import _http
    from mr_mem_aml.compiler import OpenAICompatibleBackend
    from mr_mem_aml.embedding import OpenAICompatibleEmbedding

    # 1. DashScope key auto-detection when api_key_env is omitted on aliyuncs.com
    monkeypatch.setenv("DASHSCOPE_API_KEY", "sk-dash-test-123")
    be = OpenAICompatibleBackend(
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        model="qwen-plus",
    )
    assert be._headers()["Authorization"] == "Bearer sk-dash-test-123"

    emb = OpenAICompatibleEmbedding(
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        model="text-embedding-v3",
        dimension=1024,
    )
    assert emb._auth_headers()["Authorization"] == "Bearer sk-dash-test-123"

    # Non-aliyuncs local endpoint stays headerless when api_key_env is omitted
    local_be = OpenAICompatibleBackend(base_url="http://127.0.0.1:11434/v1", model="qwen2.5")
    assert "Authorization" not in local_be._headers()

    # 2. _ssl_context falls back to certifi when system CA store is empty
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)
    seen_cafile: list[str | None] = []

    class _EmptyCtx:
        def cert_store_stats(self):
            return {"x509_ca": 0}

    class _CertifiCtx:
        def cert_store_stats(self):
            return {"x509_ca": 140}

    def fake_create_default_context(*, cafile=None, **_kw):
        seen_cafile.append(cafile)
        return _CertifiCtx() if cafile else _EmptyCtx()

    fake_certifi = types.SimpleNamespace(where=lambda: "/fake/certifi/cacert.pem")
    monkeypatch.setattr(ssl, "create_default_context", fake_create_default_context)
    monkeypatch.setitem(sys.modules, "certifi", fake_certifi)

    ctx = _http._ssl_context()
    assert isinstance(ctx, _CertifiCtx)
    assert seen_cafile == [None, "/fake/certifi/cacert.pem"]


def test_per_request_profile_layers_over_config_line_read_preserving_non_profile_keys(
    tmp_path: Path,
):
    cfg = RuntimeConfig(
        data_dir=tmp_path / "data",
        compiler={"type": "command", "argv": ["x"]},
        raw_base=True,
        raw_pieces=True,
        tz_minutes=480,
        line_read={
            "raw_k": 30,
            "sb_k": 30,
            "sbs": 16,
            "thread_k": 60,
            "logic_k": 4,
            "logic_min_sim": 0.42,
            "user_full_under": 1200,
        },
    )
    rt = MemoryRuntime(cfg, compiler=SemanticCompiler(LiveBackend(), scene="chat", blocks=True))
    try:
        # Per-request profile="compact" layers compact overrides ON TOP of config.line_read,
        # preserving non-profile keys like logic_k, logic_min_sim, tz_minutes, user_full_under
        compact_pol = rt._read_policy(profile="compact")
        assert compact_pol.logic_k == 4
        assert compact_pol.logic_min_sim == pytest.approx(0.42)
        assert compact_pol.tz_minutes == 480
        assert compact_pol.user_full_under == 1200
        assert compact_pol.by_stretch is True
        assert compact_pol.sbs == 6
        assert compact_pol.hit_anchor_k == 6
        assert compact_pol.thread_k == 0
        assert compact_pol.ai_rare_finds is True
        assert compact_pol.standing_mode == "relevant"
        assert compact_pol.standing_max_chars == 800
        assert compact_pol.readout_tokens == 1800
        assert compact_pol.pathb_skeleton_chars == 1200
        assert compact_pol.pathb_raw_max_chars == 240

        # Switching to profile="aml" from a compact-configured runtime still preserves logic_k
        # while cleanly resetting compact-specific keys
        rt.config = RuntimeConfig(
            data_dir=tmp_path / "data",
            compiler={"type": "command", "argv": ["x"]},
            raw_base=True,
            raw_pieces=True,
            tz_minutes=480,
            line_read={"profile": "compact", "logic_k": 4},
        )
        aml_pol = rt._read_policy(profile="aml")
        assert aml_pol.logic_k == 4
        assert aml_pol.tz_minutes == 480
        assert aml_pol.by_stretch is False
        assert aml_pol.ai_rare_finds is False
        assert aml_pol.standing_mode == "all"
        assert aml_pol.readout_tokens == 110000
        assert aml_pol.pathb_skeleton_chars == 0

        # End-to-end search() layers: config.line_read -> profile="compact" -> per-request overrides
        seen_policies: list[lr.LineReadPolicy] = []
        orig_pieces = rt._line_read_pieces

        def spy_pieces(scope, user_id, text, policy, *, single_item=False):
            seen_policies.append(policy)
            return orig_pieces(scope, user_id, text, policy, single_item=single_item)

        rt._line_read_pieces = spy_pieces  # type: ignore[method-assign]
        rt.search(
            {
                "user_id": "u1",
                "query": "check layered policy",
                "profile": "compact",
                "include_standing": False,
                "max_tokens": 900,
            }
        )
        assert len(seen_policies) == 1
        eff = seen_policies[0]
        assert eff.logic_k == 4
        assert eff.by_stretch is True
        assert eff.standing_mode == "off"
        assert eff.readout_tokens == 900
    finally:
        rt.close()
