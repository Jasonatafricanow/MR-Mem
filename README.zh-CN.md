# MR-Mem

[English](README.md)

[![PyPI](https://img.shields.io/pypi/v/mr-mem?style=flat-square&color=3775A9&logo=pypi&logoColor=white)](https://pypi.org/project/mr-mem/)
[![Official MCP Registry](https://img.shields.io/badge/MCP%20Registry-Official-0A66C2?style=flat-square)](https://registry.modelcontextprotocol.io/v0.1/servers/io.github.Jasonatafricanow%2Fmr-mem/versions/latest)
[![Glama](https://img.shields.io/badge/Glama-Claimed%20%C2%B7%20License%20A-2563EB?style=flat-square)](https://glama.ai/mcp/servers/@Jasonatafricanow/MR-Mem)
[![M8ven Score](https://m8ven.ai/badge/mcp/jasonatafricanow/mr-mem)](https://m8ven.ai/mcp/jasonatafricanow/mr-mem?s=readme)
[![quality](https://img.shields.io/github/actions/workflow/status/Jasonatafricanow/MR-Mem/quality.yml?branch=main&style=flat-square&label=CI)](https://github.com/Jasonatafricanow/MR-Mem/actions/workflows/quality.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-059669?style=flat-square)](LICENSE)

**100% 本地私有的 AI Agent 记忆层——原话永远是唯一权威，不再让黑盒 RAG 或摘要重写悄悄污染你的记忆。**

<p align="center">
  <img src="docs/images/truespan-vs-rag.svg" alt="有损摘要 RAG 与 MR-Mem TrueSpan 本地 SQLite WAL 原文溯源架构对比" width="880">
</p>

大多数 Agent 记忆工具会把你的对话重写成有损摘要。用久了以后，数字和日期会漂移、助手自己写的计划会被当成你拍板的决定、前后矛盾会被静默抹平，要求遗忘的信息还常从同段摘要里漏出来。

**MR-Mem 把原始对话留在本地 SQLite WAL 作为事实权威**；编译产出的语义块（SB）只做轻量索引，通过双向指针精确拉回原始原句。

---

## 30 秒快速上手（Python 3.12+，零云依赖）

通过 [`uvx`](https://docs.astral.sh/uv/) 一行直接运行，或从 PyPI 安装：

```bash
uvx --from mr-mem mr-mem-mcp
# 或：pip install mr-mem && mr-mem-mcp
```

接入 **Claude Desktop**、**Cursor**、**Claude Code** 或 **Gemini CLI**：

```json
{
  "mcpServers": {
    "mr-mem": {
      "command": "uvx",
      "args": ["--from", "mr-mem", "mr-mem-mcp"],
      "env": { "MR_MEM_DATA_DIR": "~/.mr-mem" }
    }
  }
}
```

默认以嵌入式 SQLite WAL 全本地运行，无需任何云端 API Key 即可完成落盘与 `memory_session_search` 原文检索；只有开启后台语义编译时才需要配置编译模型。

---

## MR-Mem 到底好在哪里？

| 常见 Agent 记忆方案的痛点 | **MR-Mem（`v0.4.6`）的解法** |
| --- | --- |
| **摘要覆盖原话，数字与代码失真** | **原话永远是权威。** 具体数字、日期、代码留在原文切块里，不抄进摘要；检索命中语义块后沿双向指针精确拉回原句。 |
| **旧值静默覆盖、前后矛盾被抹平** | **显式时间线与矛盾治理。** 新状态胜出但保留完整历史（**D1**）；用户前后自相矛盾时**并列摆出两条原话**并附冲突提示（**D2**）。 |
| **助手长文反客为主，污染事实库** | **严格说话人隔离。** 助手回复在检索池截断前降权过滤，绝不把助手的推测晋升为用户事实。 |
| **要求遗忘后仍从相邻片段泄露** | **物理封存 + 同段脱敏。** 遗忘片段置 `is_sealed=1` 并对同段共现词做 `[REDACTED]` 脱敏（`18/18` 零泄露探针），支持物理清零 `/v1/memory/purge`。 |
| **云端锁死、每次检索重烧 Token** | **100% 本地 SQLite WAL（按用户物理隔离），检索零编译调用。** 自然断点编译一次、永不重读——单台免费 7.8 GB 机器仅耗 **¥135**（约 ¥0.45 / 百万原始输入）跑完 AML 2026 Full 赛道 **~3 亿原始输入语料 token**（32 个数据源 / 6,000+ 评测实例，非缓存命中虚高口径）。 |

### 一眼看懂的端到端示例

```text
原文   r12 [2026-03-02 10:05 用户] 测试覆盖率现在 65%。
       r87 [2026-03-20 16:40 用户] 重构后到 78% 了。
编译   SB = CompiledBlock(content="用户在跟进项目的测试覆盖率",
                          source_record_ids=("r12", "r87"))    # 数字留在原文，不抄进 SB
提问   "我现在覆盖率多少？" → 命中 r12、r87 → 两条原话连同时间一起读出
D1     答 "78%"：较新的说法胜出；r12 仍然保留可审计

提问   "我搭过 CI 吗？" → r40 "上周搭了 CI" · r95 "我从没搭过 CI"
D2     读出开头加一条：【记忆检索的说明：……人自己的说法不一致】+ 两句原话；
       记忆侧只把矛盾摆出来，不替人瞎猜裁决
```

---

## 核心实测成绩摘要

完整实验数据、消融归因、计费拐点与开放边界全部归档在 **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**；与 Mem0 / Zep / 本地 RAG 的客观横向对比见 **[docs/COMPARISON.md](docs/COMPARISON.md)**。

| 基准 / 审计项 | 核心实测结果 |
| --- | --- |
| **AML 2026 第二轮官方榜（Full 赛道）** | 综合 **59.78**，处于第一梯队密集区——**仅落后开源第 1（`Resurface 61.22`）`1.44` 分、落后闭源第 5 / 商业第 3（`Gedo Memory 62.28`）`2.50` 分、落后总榜第 2（`AIDBS-Groundata 64.32`）`4.54` 分**（全场仅榜首 `MemoraX 69.26` 明显拉开身位）；记忆治理 **D1 `77.6`、D2 `76.4` 均并列第 4**；单台免费 7.8 GB 机器仅耗 **¥135**（约 ¥0.45/百万原始输入）跑完 **~3 亿原始输入语料 token**（32 个数据源 / 6,000+ 实例，非缓存统计口径）（[`feat/aml-20261013`](https://github.com/Jasonatafricanow/MR-Mem/tree/feat/aml-20261013)） |
| **赛后原话召回修复** | BEAM 100K 金标原文送达率 `51.8% →` **`89.4%`**；PersonaMem-v2 32K `65.9% →` **`98.2%`** |
| **双盲问答（`SLQ-60`，`n=60`）** | **`82.76%`** vs 原文基线 `P1+ 69.64%`（`+13.12 ± 4.19 pp`），`0/60` 过时污染错 |
| **零泄露遗忘与并发（`v0.4.4–v0.4.6`）** | 同段 `[REDACTED]` 脱敏 **`18/18`（`100%`）零泄露**；`sleep()` 负载下搜索 P50 提速 **`17.8×`**；`Real-30` 上下文压缩 **`93.36%`** |
| **可选拒答门（`gemini-decision-1`，默认关闭）** | `Companion-18` 达 **`Abstain F1 = 0.957`**；`SLQ-60` 下游读出省 **`32.3%`** token，单次仅 **`$0.00038`** |

> **坦诚边界**：默认本地向量器（`BAAI/bge-small-zh-v1.5`）面向中文及中英混排语料；纯英文库需切换 `BAAI/bge-m3` 离线重算。Path B 主动灵感目前处于静默观测期。详见 [docs/BENCHMARKS.md §6](docs/BENCHMARKS.md#6-path-a--path-b-maturity--unverified-open-boundaries)。

---

## MCP 工具、SDK 与 Docker 侧车部署

`mr-mem-mcp` 提供极简 stdio MCP 接口（支持本地嵌入式 SQLite 与远端 HTTP 侧车双模式）：

| 工具 | 用途 |
| --- | --- |
| `memory_add` | 写入对话或笔记（支持 `< 50ms` 零 LLM `defer_compile` 快落盘） |
| `memory_search` | 检索编译语义块并拉回精确原话，支持双时态 `as_of` 与时间窗回放 |
| `memory_session_search` | 零 LLM 逐字 / 关键词 / 正则 / 时间窗检索未封存原始会话并带出上下文 |
| `memory_sleep` | 运行零 LLM 睡眠整合、SQLite WAL 落盘与 5 项 SQL 完整性自检 |
| `memory_status` | 查看当前运行模式、租户范围与 SQLite 健康状态 |

<details>
<summary><strong>Docker 侧车、SDK 与本地开发冒烟测试（展开）</strong></summary>

```bash
pip install "mr-mem[aml]"            # 独立 HTTP 服务（mr-mem-aml）
pip install "mr-mem[vector]"         # 可选本地向量适配器（qdrant-client + fastembed）
```

```bash
docker run -d --name mrmem-truespan \
  -p 127.0.0.1:8882:8765 \
  -v mrmem-data:/var/lib/mrmem \
  -e MRMEM_AML_TOKEN="<token>" \
  -e MR_MEM_ENGINE_MODE="truespan_v41" \
  -e MR_MEM_SQLITE_PATH="/var/lib/mrmem/truespan_v41.sqlite" \
  -e MR_MEM_SCOPE_MODE="per_user" \
  -e MR_MEM_COMPILE_PROFILE="companion" \
  -e MR_MEM_TRUESPAN_DECISION_MODE="off" \
  -e HF_HUB_OFFLINE="1" \
  ghcr.io/jasonatafricanow/mr-mem:0.4.6
```

零依赖官方客户端位于 `src/mr_mem/client.py`（Python）与 `sdk/js/index.mjs`（Node.js 20+）。完整配置与路由见 [docs/CONFIG_GUIDE_V41.md](docs/CONFIG_GUIDE_V41.md) 与 [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)。

零模型费用的离线开发校验：

```bash
git clone https://github.com/Jasonatafricanow/MR-Mem.git && cd MR-Mem
pip install -e ".[dev,aml,lce]"
ruff check src tests && python -m pytest && python scripts/smoke_offline.py
```

</details>

---

## 深度技术归档与论文级数据（`docs/`）

所有论文级评测、双子空间机制（`V_matter` / `V_logic`）、`Mode A / B` 与 `Stage 1–7` 细节、审计报告与负结果均完整归档在 `docs/`，欢迎同行查阅与交流：

- **[完整基准评测、成本账本与开放边界（英文）](docs/BENCHMARKS.md)** — AML 2026、`SLQ-60`、`122Q`、`Companion-18`、`Real-30`、并发与拒答门经济性全量归档
- **[横向对比：MR-Mem vs Mem0 / Zep / 本地 RAG](docs/COMPARISON.md)** — 客观取舍、常见 FAQ 与“什么时候不该用 MR-Mem”
- **[一页版架构地图](ARCHITECTURE.md)** · **[Sidecar 边界规范](docs/ARCHITECTURE.md)**
- **[研究与工程开发日志](docs/DEVLOG.md)** — 做过什么、留下什么、主动放弃了什么
- **[冻结核心定义](docs/LCE_FROZEN.md)** · **[Gen-2 配置规范](docs/CONFIG_GUIDE_V41.md)** · **[AML 2026 技术报告（中文）](docs/TECHNICAL_REPORT.md)** · **[完整文档地图](docs/README.md)** · **[安全与隐私](SECURITY.md)**

---

## 本地优先个人 Agent 套件

MR-Mem 既可独立使用，也可与另外 3 个本地优先 MCP 服务自由组合（完整 Docker Compose 编排见 [Agent-WorkBench](https://github.com/Jasonatafricanow/Agent-WorkBench)）：

| 服务 | 职责 | 安装 / 官方注册表 |
| --- | --- | --- |
| **[MR-Mem](https://github.com/Jasonatafricanow/MR-Mem)** | 以原话为权威的长期语义记忆引擎 | [PyPI](https://pypi.org/project/mr-mem/) · [MCP Registry](https://registry.modelcontextprotocol.io/v0.1/servers/io.github.Jasonatafricanow%2Fmr-mem/versions/latest) |
| **[Statebar-mcp](https://github.com/Jasonatafricanow/Statebar-mcp)** | 确定性短时当前状态层（代码拍板 + 按睡眠切日） | [PyPI](https://pypi.org/project/statebar-mcp/) · [MCP Registry](https://registry.modelcontextprotocol.io/v0.1/servers/io.github.Jasonatafricanow%2Fstatebar-mcp/versions/latest) |
| **[Nutrition-Tracker-MCP](https://github.com/Jasonatafricanow/Nutrition-Tracker-MCP)** | Agent 优先的家庭 SQLite 营养与健康账本 | [GitHub](https://github.com/Jasonatafricanow/Nutrition-Tracker-MCP) · [MCP Registry](https://registry.modelcontextprotocol.io/v0.1/servers/io.github.Jasonatafricanow%2Fnutrition-tracker-mcp/versions/latest) |
| **[facetide-mcp](https://github.com/Jasonatafricanow/facetide-mcp)** | 证据驱动的周期个人反思（3 工具闭环 + 四视图工作台） | [PyPI](https://pypi.org/project/facetide-mcp/) · [MCP Registry](https://registry.modelcontextprotocol.io/v0.1/servers/io.github.Jasonatafricanow%2Ffacetide-mcp/versions/latest) |

以 [MIT 许可证](LICENSE) 发布。

---

*如果 MR-Mem 帮你摆脱了云端黑盒记忆，欢迎点个 ⭐ 让更多开发者看到。*
