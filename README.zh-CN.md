# MR-Mem

[English](README.md)

[![PyPI](https://img.shields.io/pypi/v/mr-mem?color=3775A9&logo=pypi&logoColor=white)](https://pypi.org/project/mr-mem/)
[![quality](https://github.com/Jasonatafricanow/MR-Mem/actions/workflows/quality.yml/badge.svg?branch=main)](https://github.com/Jasonatafricanow/MR-Mem/actions/workflows/quality.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![AML 2026](https://img.shields.io/badge/AML%202026-59.78%20%C2%B7%20D1%2FD2%20tied%20%234-555)
[![M8ven Score](https://m8ven.ai/badge/mcp/jasonatafricanow/mr-mem)](https://m8ven.ai/mcp/jasonatafricanow/mr-mem?s=readme)
[![Official MCP Registry](https://img.shields.io/badge/MCP%20Registry-Official-0A66C2)](https://registry.modelcontextprotocol.io/v0.1/servers/io.github.Jasonatafricanow%2Fmr-mem/versions/latest)

**100% 本地私有的 AI Agent 记忆层——原话永远是唯一权威，不再让黑盒 RAG 或摘要重写悄悄污染你的记忆。**

大多数 Agent 记忆工具会把你的对话重写成有损摘要。用久了以后，数字和日期会漂移、助手自己写的计划会被当成你拍板的决定、前后矛盾会被静默抹平，要求遗忘的信息还常从同段摘要里漏出来。

**MR-Mem 把原始对话留在本地 SQLite WAL 作为事实权威**（拓扑 B 全托管侧车/MCP）或通过 `SourceRef` 保留在宿主原生库中（拓扑 A 嵌入式库，见 [ADR-0003](docs/ADR-0003-DUAL-DEPLOYMENT-SOURCE-AUTHORITY.md)）；Append-Only 不可变语义块（`SB`）只做轻量索引，通过双向指针精确拉回原始原句。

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
      "env": {
        "MR_MEM_ENGINE_MODE": "truespan_v41",
        "MR_MEM_DATA_DIR": "~/.mr-mem"
      }
    }
  }
}
```

默认以嵌入式 SQLite WAL 全本地运行，无需任何云端 API Key 即可完成落盘与 `memory_session_search` 原文检索；只有开启语义编译时才需要配置编译后端。

---

## MR-Mem 到底好在哪里？

| 常见 Agent 记忆方案的痛点 | **MR-Mem（`v0.4.6+` TrueSpan）的解法** |
| --- | --- |
| **摘要覆盖原话，数字与代码失真** | **原话永远是权威。** 具体度量数字、代码与绝对日期留在不可篡改原文切片里（`time_given` 杜绝伪造时间戳）；不可变 `SB` 保留专名锚点，沿双向指针 `1:1` 拉回原句。 |
| **旧值静默覆盖、前后矛盾被抹平** | **显式生命周期治理（`updates / retracts / settles / contradicts`）。** 新状态胜出但保留完整历史（**D1**）；未决自相矛盾在 D4 `[CONFLICT]` 容器中**并列摆出双方带日期原话**（**D2**）；记忆侧晨昏线（`happened`）严守 §4.1 绝不向读出泄漏状态戳。 |
| **助手长文反客为主，污染事实库** | **严格人主助手从属。** 无论已绑还是未绑的助手切片均永不进入主用户检索池；命中 `SB` 下按相关性精准嵌套挂出至多 `2` 段从属助手回复。 |
| **要求遗忘后泄露或误杀整套人设** | **物理封存 + 外科防连坐 + 按需墓碑。** 遗忘片段置 `is_sealed=1` 并对共置切片做 `[REDACTED]` 脱敏（`18/18` 零泄露探针），窄遗忘保护多属性 `standing` 其余合法属性，`pre_seal_hits` 按需输出 `[FORGET]` 墓碑，并支持 6 层物理清零 `/v1/memory/purge`。 |
| **云端锁死、硬正则堆砌与重型在线侧车** | **100% 本地 SQLite WAL（`per_user` 物理隔离，11 张被动核心表），被动查询零侧车加载（`overview_mode="off"`）。** Mode A `<mr_mem_proposal>`（0 额外调用）或 Mode B 自然断点编译（1 调用/窗），零意图/格式硬正则，`Stretch` 归位离线睡眠 `Surface-2`，热查询延迟 `23–29 ms`。 |

### 一眼看懂的端到端示例

```text
原文   r12 [2026-03-02 10:05 用户] 测试覆盖率现在 65%。
       r87 [2026-03-20 16:40 用户] 重构后到 78% 了。
编译   SB1 = StoredSB(text="用户汇报项目测试覆盖率基线", spans=("r12",), happened="past")
       SB2 = StoredSB(text="用户汇报重构后的最新测试覆盖率", spans=("r87",), updates=("SB1",))
提问   "我现在覆盖率多少？" → 命中 SB2 + 有向演进闭合 → [HISTORY] 按时间序呈现两条带日期原话
D1     答 "78%"：新状态胜出；r12 仍完整保留可审计（绝不伪造缺失时间戳）

提问   "我搭过 CI 吗？" → r40 "上周搭了 CI" · r95 "我从没搭过 CI"
D2     D4 在 [CONFLICT] 容器内并列呈现双方带日期原话，记忆侧绝不替人瞎猜裁决
```

D4 标准读出节序：`[FORGET] -> [STANDING] -> [CONFLICT] -> [HISTORY] -> [HOT_TAIL]`。

---

## 核心实测成绩摘要

完整实验数据、消融归因、计费拐点与开放边界归档在 **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** 与 **[docs/MECHANISM_AUDIT_AND_REPAIR_LOG_20261228.md](docs/MECHANISM_AUDIT_AND_REPAIR_LOG_20261228.md)**；横向对比见 **[docs/COMPARISON.md](docs/COMPARISON.md)**。

| 基准 / 审计项 | 核心实测结果 |
| --- | --- |
| **AML 2026 第二轮官方榜（Full 赛道）** | 综合 **59.78**（第 **26** 名，距前五差 2.5 分）；记忆治理 **D1 `77.6`、D2 `76.4` 均并列第 4**；跑完约 3 亿 token 总成本仅 **¥135**（[`feat/aml-20261013`](https://github.com/Jasonatafricanow/MR-Mem/tree/feat/aml-20261013)） |
| **122Q 同尺干净重编基线（`14e98d9`，5 库 2P 均值）** | **`55.97`**（Pass 1 `57.70` / Pass 2 `54.23`；BEAM **`56.29`**，PM2 **`55.64`**，较修复前 `bdd9ad2` `47.25` **`+8.72`**），均读出 `19.0k / 9.7k` 字（`23–29 ms` 热延迟，`0` 被动侧车，`0` 伪造时间戳，`517/517 happened`） |
| **双盲问答（`SLQ-60`，`n=60`）** | **`82.76%`** vs 原文基线 `P1+ 69.64%`（`+13.12 ± 4.19 pp`），`0/60` 过时污染错 |
| **零泄露遗忘与并发（`v0.4.4–v0.4.6`）** | 同段 `[REDACTED]` 脱敏 **`18/18`（`100%`）零泄露**；`sleep()` 负载下搜索 P50 提速 **`17.8×`**；`Real-30` 上下文压缩 **`93.36%`** |
| **可选拒答门（`gemini-decision-1`，默认关闭）** | `Companion-18` 达 **`Abstain F1 = 0.957`**；`SLQ-60` 下游读出省 **`32.3%`** token，单次仅 **`$0.00038`** |

> **坦诚边界**：默认本地向量器（`BAAI/bge-small-zh-v1.5`）面向中文及中英混排语料；纯英文库需切换 `BAAI/bge-m3` 或 `BAAI/bge-small-en-v1.5` 离线重算。`14e98d9` 仍留有两项待清理微问题（纯 `[REDACTED]` 常驻残桩清理与 PM2 `1/14` 跨块遗忘泄漏）。Path B 离线睡眠主动灵感处于静默观测期。详见 [docs/BENCHMARKS.md §6](docs/BENCHMARKS.md#6-path-a--path-b-maturity--unverified-open-boundaries)。

---

## MCP 工具、SDK 与 Docker 侧车部署

`mr-mem-mcp` 提供极简 stdio MCP 接口（支持本地嵌入式 SQLite WAL 与远端 HTTP 侧车双模式）：

| 工具（`truespan_v41` 默认） | 用途 |
| --- | --- |
| `memory_add` | 写入对话或笔记（支持 Mode A `<mr_mem_proposal>` 与 `< 50 ms` 零 LLM `defer_compile` 快落盘） |
| `memory_search` | D2/D3/D4 无状态检索并拉回精确原话，支持双时态 `as_of` / `occurred_before` 与时间窗回放 |
| `memory_session_search` | 零 LLM 逐字 / 混合 / 正则检索未封存原始会话（对 `is_sealed=1` 与 `abstract_only` 强制 fail-closed） |
| `memory_sleep` | 运行离线睡眠整合（`Stretch` `Surface-2`、`ProjectTree`、`Inspiration`）与 5 项 SQL 完整性自检 |
| `memory_status` | 查看当前运行模式、租户范围与 SQLite 健康状态 |

*（破坏性 `memory_purge` 须显式加 `--enable-purge` 启用；legacy 模式提供 `memory_discover` 与可选 `memory_consolidate_sleep`。）*

<details>
<summary><strong>Docker 侧车、SDK 与本地离线校验（展开）</strong></summary>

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

零依赖官方客户端位于 `src/mr_mem/client.py`（Python）与 `sdk/js/index.mjs`（Node.js 20+）。完整配置与路由见 [docs/PRODUCT_QUICKSTART.md](docs/PRODUCT_QUICKSTART.md)、[docs/CONFIG_GUIDE_V41.md](docs/CONFIG_GUIDE_V41.md) 与 [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)。

零模型费用的离线开发校验：

```bash
git clone https://github.com/Jasonatafricanow/MR-Mem.git && cd MR-Mem
pip install -e ".[dev,aml,lce]"
ruff check src tests && python scripts/check_anti_entropy_ratchet.py && python -m pytest && python scripts/smoke_offline.py
```

</details>

---

## 深度技术归档与论文级数据（`docs/`）

所有论文级评测、正交架构设计、消融审计与负结果均完整归档在 `docs/`，欢迎同行查阅与交流：

- **[完整基准评测、成本账本与开放边界（英文）](docs/BENCHMARKS.md)** — AML 2026、`SLQ-60`、`122Q` 同尺（含 `S0+R0+P0–P5.1`）、`Companion-18`、`Real-30` 与并发审计
- **[横向对比：MR-Mem vs Mem0 / Zep / 本地 RAG](docs/COMPARISON.md)** — 客观取舍、常见 FAQ 与“什么时候不该用 MR-Mem”
- **[一页版架构地图](ARCHITECTURE.md)** · **[Sidecar 边界规范](docs/ARCHITECTURE.md)** · **[ADR-0003 双部署拓扑](docs/ADR-0003-DUAL-DEPLOYMENT-SOURCE-AUTHORITY.md)**
- **[研究与工程开发日志](docs/DEVLOG.md)** · **[机制完成度审计与修复总账](docs/MECHANISM_AUDIT_AND_REPAIR_LOG_20261228.md)**
- **[冻结核心定义](docs/LCE_FROZEN.md)** · **[设计稿 v9](docs/LCE_DESIGN.md)** · **[Gen-2 配置规范](docs/CONFIG_GUIDE_V41.md)** · **[存储 Schema 规范](docs/STORAGE_SCHEMA_AND_MIGRATION_V41.md)** · **[完整文档地图](docs/README.md)** · **[安全与隐私](SECURITY.md)** · **[贡献与代理规范](AGENTS.md)**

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
