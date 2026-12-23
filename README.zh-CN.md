# MR-Mem

[English](README.md) · [LLM 阅读导览](llms.txt)

[![PyPI](https://img.shields.io/pypi/v/mr-mem?style=flat-square&color=3775A9&logo=pypi&logoColor=white)](https://pypi.org/project/mr-mem/)
[![Official MCP Registry](https://img.shields.io/badge/MCP%20Registry-Official-0A66C2?style=flat-square)](https://registry.modelcontextprotocol.io/v0.1/servers/io.github.Jasonatafricanow%2Fmr-mem/versions/latest)
[![Glama](https://img.shields.io/badge/Glama-Claimed%20%C2%B7%20License%20A-2563EB?style=flat-square)](https://glama.ai/mcp/servers/@Jasonatafricanow/MR-Mem)
[![M8ven](https://img.shields.io/badge/M8ven-Directory-4F46E5?style=flat-square)](https://m8ven.ai/mcp/jasonatafricanow/mr-mem?s=readme)
[![quality](https://img.shields.io/github/actions/workflow/status/Jasonatafricanow/MR-Mem/quality.yml?branch=main&style=flat-square&label=CI)](https://github.com/Jasonatafricanow/MR-Mem/actions/workflows/quality.yml)
[![Tests](https://img.shields.io/badge/tests-761%20pytest%20%2B%205%20JS%20SDK-059669?style=flat-square)](tests/)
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

## 一代冻结参赛快照 vs. 二代生产主线 `main`（`TrueSpan v0.4.6+`）

> [!NOTE]
> **请勿将冻结的 AML 2026 参赛分数等同于当前 `main` 主线能力。** 官方榜 **59.78** 分（第 26 名，**D1 `77.6`、D2 `76.4` 均并列第 4**）产出于**一代冻结参赛快照**（[`feat/aml-20261013`](https://github.com/Jasonatafricanow/MR-Mem/tree/feat/aml-20261013)），且是在 **[`docs/TECHNICAL_REPORT.md` §5.2–6](docs/TECHNICAL_REPORT.md) 记录的 6 项赛期约束与实现落差** 下跑出的成绩。当前生产 `main`（`TrueSpan v0.4.6+`）已在其后演进了 **299 个提交、净增 +132k 行代码**：

| 维度 | 一代冻结参赛快照（`feat/aml-20261013`） | 二代生产主线 `main`（`TrueSpan v0.4.6+`，`+299 提交 / +132k LOC`） |
| --- | --- | --- |
| **底层存储与引擎** | Gen-1 AML 运行时（Qdrant + 分离库）；参赛后冻结 | **TrueSpan SQLite WAL 引擎**（`src/mr_mem_aml/truespan/`，47 个模块，只读零 DDL 检索，5 项 SQL 完整性不变量） |
| **原话精确召回** | 缺少精确块指针；沿 Line/段摘要命中的 SB 不附原话（原文送达 `~44%`） | **双向精确指针与锚点送达**：BEAM 100K 金标原文送达 `51.8% →` **`89.4%`**；PersonaMem-v2 32K `65.9% →` **`98.2%`** |
| **遗忘与零泄露隐私** | 仅靠关键词拆分遗忘请求（**D3 = `20.0`**） | **物理 `forgets` 封存（`is_sealed=1`）+ 同段 `[REDACTED]` 脱敏**：**`18/18`（`100%`）** 对抗探针 & **`PM2 14/14`（`100%`）** 零原话泄露 + 字节清零 `/v1/memory/purge` |
| **双时间轴** | 读出缺年份 + 无时间消息误贴“会话开始于”日期 | **完整 ISO-8601 双时态日期**（`as_of` 截止点与 `time_from..to` 情节回放），彻底消除会话日期污染 |
| **延迟、并发与编译开销** | 每次 Search 强行收口（`compile_before_search=true`），流式题超时 | **`< 50 ms` `defer_compile`** 快落盘 + 零 LLM **`memory_session_search`** + `sleep()` 负载下搜索 P50 提速 **`17.8×`** + **Mode A 宿主内联快路径（Wave-7 编译调用 `-93.75%`，快路径命中 `96.3%`）** |
| **拒答与冲突门控** | 赛期合规关闭“没说过”门控；依赖预览版旁路 | **可选 `gemini-decision-1` 拒答门**（默认 `off`）：`Companion-18` **`Abstain F1 = 0.957`**，`SLQ-60` 下游读出省 **`32.3%`** token，单次仅 **`$0.00038`** |
| **轨迹图抗粘连** | 固定 k 互近邻易出现跨项目粘连 | **`a4r_v2` 双时态去锥化与标识符隔离**（跨项目混连 `8 → 0`，探针误连跨项目边 `43 → 0`） |
| **编译认知与结构发现** | 仅启用 Path A（无 Path B、无 `ProjectTree`、无 `V_logic` 发现） | **Path B 编译认知基线（`compiled_first`）**、认识论/晨昏线侧车、双轴演化（`STATE_CHANGE` / `CORRECTION_RETRACTION`）、**`V_logic`** 跨领域发现、**`ProjectTree v2`**（`memory_tree`，向量化提速 `>110×`） |

---

## 核心实测成绩摘要

完整实验数据、消融归因、计费拐点与开放边界全部归档在 **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**；与 Mem0 / Zep / 本地 RAG 的客观横向对比见 **[docs/COMPARISON.md](docs/COMPARISON.md)**。

| 基准 / 审计项 | 对应版本 / 分支 | 核心实测结果 |
| --- | --- | --- |
| **AML 2026 第二轮官方榜（Full 赛道）** | 一代冻结（[`feat/aml-20261013`](https://github.com/Jasonatafricanow/MR-Mem/tree/feat/aml-20261013)） | 综合 **59.78**（第 26 名，仅落后开源第 1 `Resurface 61.22` `1.44` 分、落后第 5 `Gedo Memory 62.28` `2.50` 分、落后总榜第 2 `AIDBS-Groundata 64.32` `4.54` 分）；**D1 `77.6`、D2 `76.4` 均并列第 4**；单台免费 7.8 GB 机器仅耗 **¥135**（约 ¥0.45/百万原始输入，覆盖 **~3 亿**原始输入语料 token / 32 数据源 / 6,000+ 实例），且在前述 6 项赛期限制下取得 |
| **原话召回修复** | 赛后 → `main` | BEAM 100K 金标原文送达率 `51.8% →` **`89.4%`**；PersonaMem-v2 32K `65.9% →` **`98.2%`** |
| **双盲问答（`SLQ-60`，`n=60`）** | 二代 `TrueSpan` | **`82.76%`** vs 原文基线 `P1+ 69.64%`（`+13.12 ± 4.19 pp`），`0/60` 过时污染错 |
| **零泄露遗忘与并发** | 二代 `v0.4.4–v0.4.6+` | 同段 `[REDACTED]` **`18/18`（`100%`）** & **`PM2 14/14`（`100%`）** 零原话泄露；`sleep()` 负载下搜索 P50 提速 **`17.8×`**；`Real-30` 上下文压缩 **`93.36%`** |
| **可选拒答门（`gemini-decision-1`）** | 二代（默认关闭） | `Companion-18` 达 **`Abstain F1 = 0.957`**；`SLQ-60` 下游读出省 **`32.3%`** token，单次仅 **`$0.00038`** |
| **离线自动化测试套件（`main`）** | 本地 CI（零模型调用） | **`761 passed, 1 skipped`** Python pytest（[`tests/`](tests/)）+ **`5 passed`** JS SDK 测试（`sdk/js/test/client.test.mjs`）+ 离线 smoke + 单调 Ruff/Mypy 门禁 |

> **坦诚边界**：默认本地向量器（`BAAI/bge-small-zh-v1.5`）面向中文及中英混排语料；纯英文库需切换 `BAAI/bge-m3` 离线重算。Path B 主动灵感目前处于静默观测期。详见 [docs/BENCHMARKS.md §6](docs/BENCHMARKS.md#6-path-a--path-b-maturity--unverified-open-boundaries)。

---

## MCP 工具、SDK 与 Docker 侧车部署

`mr-mem-mcp`（`src/mr_mem/mcp_server.py`）按运行模式暴露精简的 stdio MCP 工具面（支持本地嵌入式 SQLite 与远端 HTTP 侧车代理）。跨两种引擎模式与可选管理开关，`mcp_server.py` 共注册了 **9 个去重工具名**（条件分支合计 12 处定义，因此静态扫描器可能计出 11–12 个工具，实际运行期仅暴露当前模式对应的 4–6 个工具）：

### 二代 TrueSpan 模式（`MR_MEM_ENGINE_MODE=truespan_v41`，6 个工具）

| 工具 | 用途 |
| --- | --- |
| `memory_add` | 写入对话或笔记（支持 `< 50 ms` 零 LLM `defer_compile` 快落盘、`source_kind` 与 `window_sha256` 幂等去重） |
| `memory_search` | 检索编译语义块并拉回精确原话，支持双时态 `as_of`、`time_from`/`time_to` 时间窗回放与常驻偏好 |
| `memory_session_search` | 零 LLM 逐字 / 混合 / 正则 / 时间窗检索未封存原始会话并带出相邻上下文 |
| `memory_sleep` | 运行零 LLM 睡眠整合、SQLite WAL 落盘、可选 Phase-2/ProjectTree SOP 与 5 项 SQL 完整性自检 |
| `memory_tree` | 只读零 LLM 挂载 `ProjectTree v2` 子树（`trunk_contracts`、护栏与类比、模块 SOP/伤疤、`active_frontier`） |
| `memory_status` | 查看当前运行模式、租户范围、SQLite WAL 健康状态与编译/拒答门遥测 |

### 默认 Legacy 模式（`MR_MEM_ENGINE_MODE=legacy`，4 个默认 + 2 个可选工具）

| 工具 | 暴露条件 | 用途 |
| --- | --- | --- |
| `memory_search` | 默认 | 弹性 Path A 长期记忆检索，支持可选 `as_of` 双时态截止点 |
| `memory_add` | 默认 | 写入对话或单条笔记（支持 Unix 毫秒或 ISO-8601 时间戳） |
| `memory_discover` | 默认 | 正交 `V_logic` 机制检索，用于排障、架构决策与因果模式召回 |
| `memory_status` | 默认 | 查看连接模式、租户隔离范围与运行时健康状态 |
| `memory_consolidate_sleep` | 可选（`--enable-sleep-consolidation` / `MR_MEM_MCP_ENABLE_SLEEP_CONSOLIDATION=1`） | 运行零 LLM Stage D 轨迹巩固（`BitemporalA4RRuntime`） |
| `memory_purge` | 可选（`--enable-purge` / `MR_MEM_MCP_ENABLE_PURGE=1`，破坏性操作） | 按 `session_id`、`record_ids` 或整用户（需 `confirm_entire_user=true`）执行六层物理级联清除 |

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

零模型费用的离线开发校验（`761 passed, 1 skipped` pytest + `5` 项 JS SDK 测试）：

```bash
git clone https://github.com/Jasonatafricanow/MR-Mem.git && cd MR-Mem
pip install -e ".[dev,aml,lce]"
ruff check src tests && python scripts/check_ruff_baseline.py && python scripts/check_mypy_baseline.py
python -m pytest && python scripts/smoke_offline.py && node --test sdk/js/test/client.test.mjs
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
