# MR-Mem

[English](README.md)

[![quality](https://github.com/Jasonatafricanow/MR-Mem/actions/workflows/quality.yml/badge.svg?branch=main)](https://github.com/Jasonatafricanow/MR-Mem/actions/workflows/quality.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![AML 2026](https://img.shields.io/badge/AML%202026-59.78%20%C2%B7%20rank%2026-555)
[![M8ven Score](https://m8ven.ai/badge/mcp/jasonatafricanow/mr-mem)](https://m8ven.ai/mcp/jasonatafricanow/mr-mem?s=readme)
[![Official MCP Registry](https://img.shields.io/badge/MCP%20Registry-Official-0A66C2)](https://registry.modelcontextprotocol.io/v0.1/servers/io.github.Jasonatafricanow%2Fmr-mem/versions/latest)

**本地优先、以原话为权威的 AI Agent 长期记忆引擎——原始对话留在本地 SQLite，编译记忆始终是可回溯的投影。**

### 10 秒本地试跑（Python 3.12+，零云依赖）

```bash
git clone https://github.com/Jasonatafricanow/MR-Mem.git && cd MR-Mem
pip install .
mr-mem-mcp                          # 启动标准 stdio MCP 服务（嵌入式 SQLite WAL，原文检索无需 API Key）
```

### 核心特性与实测基线一览

| 维度 | 常见云端 / 摘要式记忆方案 | **MR-Mem（`v0.4.4`, TrueSpan）** |
| --- | --- | --- |
| **部署与隐私** | 依赖外部云服务或独立向量库 | **100% 本地 SQLite WAL**（`per_user` 物理隔离），外部模型完全可选 |
| **事实权威性** | 摘要覆盖原文，数字、日期、代码易失真 | **原话始终是权威**，`SB ↔ 原文切块`双向索引召回精确原句 |
| **冲突与遗忘** | 静默覆盖旧值，或同段残留已遗忘实体 | **显式并列呈现前后矛盾原话**；物理封存（`is_sealed=1`）+ 同段 `[REDACTED]` 脱敏（`18/18` 零泄露） |
| **公开实测与成本** | 成本不透明或每轮重度调模型 | **AML 2026 Full 赛道公开榜 `59.78`（第 26 名，D1/D2 治理并列第 4），全赛道仅耗 `¥135`**；`Real-30` 压缩 `93.36%` 上下文 |
| **坦诚边界** | 少见明确声明 | 默认向量器面向**中文及中英混合语料**（纯英文需切换 `BAAI/bge-m3` 重算）；Path B 主动灵感仍在静默观测期 |

---

**核心机制**：MR-Mem 把每条消息作为原文证据保存，
将对话编译成**最小的完整语义理解单元**（**SB**：既不断章取义，也不把多步转折捏成段摘要；只写理解主干，具体数字、代码、时间细节留在原文），
同时把每个 SB 投影到双子空间点云——具体事理子空间（`V_matter`，剥离对话转述外壳定位事项）与严格稀疏的底层结构子空间（`V_logic`，剥离具体领域捕捉因果、契约、博弈等可迁移关系模式）。
窗口在自然断点收口，把推进过程切成**段**并写一次"前因 → 谁 → 何时 → 做了什么 → 后果"摘要；跨会话则由细层 SB 互近邻与粗层段质心自然聚出项目级骨架（Tree / Path B，零模型调用）。
回答问题时沿 **SB ↔ 原文双向索引**展开：向上由原文块直达所属 SB，向下由命中 SB 凭指针（自述、贴入长文、常驻偏好）精确取回原话切块；助手回复在检索池前预过滤降权，多人对话按真实说话人保留。编译产物只做索引与结构导航，证据始终回到原话。

```text
原文（人 / 多说话人 / 助手降权）──BM25 + 向量（RRF）──▶ 原文证据          （P1 基线）
  │ 按自然断点窗口编译（每窗至多 2 次调用），切原文块并建立双向指针
  ▼
SB：最小完整理解单元 ◀──双向索引（own / pasted / standing）──▶ 原话切块
  ├─▶ V_matter（事理定位）──▶ 段（前因→谁→何时→做了什么→后果）──▶ 两尺度空间收拢（Line / Tree）
  └─▶ V_logic（稀疏底层结构）──▶ 跨段／跨领域逻辑共鸣发现（/discover, logic_k）
```

**一个完整的例子**（消息内容是编的；字段名和说明文字取自 [`compiler.py`](src/mr_mem_aml/compiler.py)、[`line_read.py`](src/mr_mem_aml/line_read.py)、[`decision.py`](src/mr_mem_aml/decision.py)）：

```text
原文   r12 [2026-03-02 10:05 用户] 测试覆盖率现在 65%。
       r87 [2026-03-20 16:40 用户] 重构后到 78% 了。
编译   SB = CompiledBlock(content="用户在跟进项目的测试覆盖率",
                          source_record_ids=("r12", "r87"))    # 数字留在原文，不抄进 SB
提问   "我现在覆盖率多少？" → 原文命中 r12、r87 → 它们的 SB → 两条原话连同时间一起读出
D1     答 "78%"：较新的说法胜出；r12 仍然保存，没有被改写
提问   "我搭过 CI 吗？" → r40 "上周搭了 CI" · r95 "我从没搭过 CI"
D2     读出开头加一条：【记忆检索的说明：……人自己的说法不一致】+ 两句原话；
       记忆侧只把矛盾摆出来，不替人裁决
```

| | |
|---|---|
| **在哪里测过** | AML 2026 第二轮 Full（11-19 正式榜单：综合 **59.78**，第 26 名；记忆治理 D1、D2 均并列第 4；见[下文](#aml-2026-成绩与成本)）；`Synthetic-Life-Quant v1.1.1`（`n = 60`，120 包双盲）；冻结 Gen-1 `BEAM-100K`（`n = 60`）+ `PM2-32K`（`n = 62`）双遍同尺审计；`Real-30`（`n = 3` 时间切点定性/方向性压缩核验）；以及 `Companion-18`（`n = 18` 现网确定性对抗回归探针） |
| **`main` / `dev` 基线（`v0.4.4`）** | 统一 `TrueSpan v0.4.4` 内核（发版时 `main == dev`）：共置切片被遗忘实体读出期局部遮罩（`colocated_redaction.py`，不改 `segmenter.py` 与活跃兄弟，中间态遗忘探针 `18/18` 零回流）、三锁正交并发拆锁（`_state_lock / _compile_lock / _sleep_lock`，零持锁外网 I/O）、倒排索引比特级 BM25、`O(Δ)` 增量 WAL 落盘、`consume_for_wake` 事务内原子 `H1` 复核（`100/100` 拦截封存竞态）、`GET /health` `telemetry.inline_proposal` 降级遥测，支持宿主内联 `<mr_mem_proposal>` 与全托管 `Stage 1–7` HTTP/MCP 双接入模态、`source_kind` 切分、`forgets -> is_sealed = 1` 物理硬屏蔽 + 按需零原话 `[FORGET]` 墓碑、`contradicts` 双活对账、`< 150` 块平滑缩放白化零分布检索、独立 `standing_blocks`（`<= 1,200c`）常驻槽、`time_from / time_to / include_noop` 时间窗情节回放、可选 `gemini-decision-1` 零输出拒答旁路（默认 `off`）、`per_user` SQLite WAL 分库与离线 `reembed_truespan_sqlite.py` |
| **怎么走到这里的** | [研究开发日志](docs/DEVLOG.md)：做过什么、放弃了什么、为什么 |
| **设计与审计文档** | [冻结定义](docs/LCE_FROZEN.md) · [架构与边界](docs/ARCHITECTURE.md) · [Gen-2 配置规范（v0.4.4）](docs/CONFIG_GUIDE_V41.md) · [v0.4.3/v0.4.4 并发、方差与模式 A/B 实证审计](docs/TRUESPAN_V043_CONCURRENCY_VARIANCE_EQUIVALENCE_AUDIT_20261215.md) · [v0.4.1 封版交接与评审总档](docs/TRUESPAN_V041_SEALED_HANDOVER_AND_AUDIT_REPORT_20261214.md) · [122 题同尺回测审计](docs/GEN2_ON_GEN1_122Q_SAME_RULER_AUDIT_20261214.md) · [技术报告](docs/TECHNICAL_REPORT.md) |

| 分支 | 内容 |
|---|---|
| `main` | 现行已验证发版主干（`v0.4.4`），发版时与 `dev` 对齐 |
| `dev` | 活跃开发主干（`v0.4.4` 与 `main` 对齐；试验开关默认关闭） |
| `feat/aml-20261013` | AML 2026 第二轮参赛版本，只读冻结 |

成绩来自公开数据上的开发测量和一次正式评测，不是独立验证。

## 产品快速启动与双接入模态（`v0.4.4`）

### 安装与可选依赖

MR-Mem `v0.4.4` 在 Python 3.12+ 环境下零 Git 依赖安装：

```bash
pip install .                # 核心包 + MrMemClient + mr-mem-mcp
pip install ".[aml]"         # HTTP 记忆服务（numpy + qdrant-client）
pip install ".[vector]"      # 可选本地向量适配器（qdrant-client + fastembed）
pip install ".[dev,aml]"     # 开发与测试工具链（pytest + ruff）
```

### 双接入模态契约（Stage 5 宿主内联 vs. 全托管 TrueSpan）

为清晰回应“宿主语义权威与侧车全托管引擎”的职责分工，MR-Mem 显式提供两种接入模态：

- **模式 A（Host-Driven Inline / Stage 5 Canonical Admission，架构设计选择）**：当宿主（如 Mind-Runtime Body 随回合回复输出 `<mr_mem_proposal>`，或宿主经 `SourceRefReader` 调用 `SemanticAdmissionService.admit`）负责在线语义提案时，`MR-Mem` 执行 `contract.py` 确定性集合双射校验、生命周期状态结算（`updates`、`contradicts`、`forgets`）与持久化准入，快路径零额外编译 LLM 调用（开源 48 轮语料实测快路径命中率 `96.3%`，下游 `108/108` 探针与模式 B 一致率 `100%`，`GET /health` `telemetry.inline_proposal` 透出降级分类计数）；内联提案缺失或校验失败时自动降级增量编译器。
- **模式 B（Full-Managed TrueSpan Engine，HTTP `/v1/memory/{add,search,sleep}` 与 `mr-mem-mcp`）**：作为独立 HTTP 侧车或 MCP 服务运行时，`MR-Mem` 内部完整托管 `Stage 1–7`：`segmenter.py` `source_kind` 切分（`user_authored`、`pasted_external`、`tool_log`、`longform_essay`）→ 冷热窗口编译与 `close_orphan_assistant_evidence` → SQLite WAL 准入（`SQLiteTrueSpanRepository`）→ 白化零分布检索、独立 `standing_blocks`（`<= 1,200c`）常驻槽、按需 `[FORGET]` 墓碑与时间窗回放（`time_from / time_to / include_spans / include_noop`）。
- **上游编译依赖边界（已知非目标/限制）**：模式 B 中 `raw_fallback_z = 5.30` 可为未封存的孤立字面事实提供兜底直出，但零词面重叠的宽画像覆盖（如隐式偏好选择题）与隐式遗忘标记仍取决于上游编译契约的覆盖质量。

### CLI 入口、Python/JS SDK 与 Docker 部署

- **`mr-mem-aml`**：独立 HTTP 记忆服务（容器监听 `:8765`），同时提供 Gen-2 `truespan_v41` 路由（`POST /v1/memory/{add,search,sleep,purge}`、`/v1/memory/inspirations/{reserve,consume,release,dismiss}`、`GET /health`）与向后兼容的旧版路由（`POST /add`、`POST /search`、`POST /discover`、`POST /admin/{flush,purge}` 以及供 [Atlas](https://github.com/Jasonatafricanow/Atlas) 与 [facetide-mcp](https://github.com/Jasonatafricanow/facetide-mcp) 消费的只读导出接口 `POST /v1/export/{memories,segments,evidence}`）。
- **`mr-mem-mcp`**：标准 stdio MCP 服务（`mr_mem.mcp_server:main`），支持嵌入式 SQLite 与远端 HTTP `truespan_v41` 双模式（暴露 `memory_add`、带 `time_from / time_to / include_spans / include_noop / overview_mode` 的 `memory_search` 及 `memory_sleep`）。
- **零依赖官方 SDK**：`src/mr_mem/client.py`（Python）与 `sdk/js/index.mjs`（`@mr-mem/client`，Node.js 20+）。

```bash
docker build -t mrmem-truespan:v0.4.4 .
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
  -e MR_MEM_TZ_MINUTES="480" \
  mrmem-truespan:v0.4.4
```

| 环境变量 | 默认值 / 示例 | 作用 |
|---|---|---|
| `MRMEM_AML_TOKEN` | *(必填)* | HTTP API Bearer 鉴权令牌 |
| `MR_MEM_ENGINE_MODE` | `legacy`（Gen-2 设为 `truespan_v41`） | 选择 `TrueSpan v0.4.4` SQLite WAL 内核或旧版 AML 服务 |
| `MR_MEM_SQLITE_PATH` | `/var/lib/mrmem/truespan_v41.sqlite` | `truespan_v41` 持久化 SQLite WAL 路径 |
| `MR_MEM_SCOPE_MODE` | `per_user` | 租户隔离模式（`per_user` 按用户物理隔离 SQLite 文件与白化基线） |
| `MR_MEM_COMPILE_PROFILE` | `legacy`（`work` / `companion` / `legacy`） | 默认编译偏好（可由 `MR_MEM_SCOPE_PROFILES_JSON` 或请求头 `X-MRMem-Compile-Profile` 覆写） |
| `MR_MEM_TRUESPAN_DECISION_MODE` | `off`（`off` / `uncertain` / `always`） | 可选 `gemini-decision-1` 零输出拒答门（默认 `off`，保持 100% 本地零外发） |
| `MR_MEM_TRUESPAN_DECISION_SMALL_CORPUS_MAX_BLOCKS` | `150` | 活跃块数低于该阈值时关闭 Gate 0 本地盲拒，改由 `gemini-decision-1` 实审候选 |
| `MR_MEM_TRUESPAN_COMPILER_API_KEY` | *(可选 Paid Tier 密钥)* | 仅在显式开启云端编译或 `decision_mode=uncertain|always` 时使用的零留存 Paid Tier 密钥 |

## AML 2026 成绩与成本

AML 只比记忆系统本身：平台通过 Add 写入对话、按题调用 Search，用平台锁定的答题模型和提示词作答、评分。
各家用的答题模型相同，差别只在记忆侧交出去的材料，以及为此付出的成本。

**正式榜单（Full，2026-11-19 发布）**

| | 得分 | 位置 |
|---|---|---|
| 综合 | **59.78** | 第 26；第 5 名 62.28，相差 2.50 |
| A 显式事实召回 | 61.93 | |
| B 关系与多跳推理 | 57.68 | |
| C 时间与事件序列 | 56.59 | |
| D1 新值覆盖 | 77.6 | 并列第 4 |
| D2 矛盾消解 | 76.4 | 并列第 4 |

评测 11-04 结束，平台复评后 11-19 出榜。11-02 跑完时平台给出的初步平均分是 54.37（[技术报告 §4.1](docs/TECHNICAL_REPORT.md)），以榜单为准。

**成本**

| 项 | 参赛配置 |
|---|---|
| 题库规模 | 文本记忆赛道 6,000+ 评测实例、约 3 亿 token（[官方说明](https://github.com/AML-memory/agent-memory-leaderboard)） |
| 编译模型 | DeepSeek v4.1 flash（1017），每个窗口至多 2 次调用 |
| 向量 | qwen3.7-text-embedding-flash，带本地缓存 |
| 费用 | 编译约 ¥130 + 向量约 ¥5 ≈ **¥135**（按题库规模折合约 ¥0.45 / 百万 token） |
| 运行 | 免费云主机（7.8G 内存），31 小时 39 分 |

开发时的预估是三五千元。成本降下来靠的是结构，不是少做事：

- **推理过的不再推理。** 编译时就留下对话的理解（SB、段摘要），Search 时交出编译产物，不在每次查询时让模型重读原文。
- **SB 只写主干，细节留在原文。** SB 写"谁、做了什么、哪件事"，数字、代码、步骤不抄进去，靠双向索引回原文。编译的输出因此很短（BEAM 留出集：66 万输入 token 只产生 4 万输出 token）。
- **按自然断点开窗，每窗至多 2 次调用。** 第一步切 SB 与原文块；遇到自然断点或未收口段达软上限时触发段层切段并写一次摘要，无断点时跳过段层；段摘要写一次就定下，不反复重写。
- **Search 本身不调用编译模型。** 读出是检索加沿索引展开；向量按文本哈希缓存，重启和重复文本都不重复付费。

**赛后演进：从找回原话到双向精准读出（`main` → `dev`）**

复盘发现，参赛版显式召回失分的主因在读出：九成标准证据进了读出，只有四成是原话（经 Line、段找到的 SB 没带原话，[技术报告 §5.2](docs/TECHNICAL_REPORT.md)）。赛后分两步补齐：

1. **找回原话与精准锚点（已入 `main`）：** 只有检索找到的锚点 SB 携带原话返回，沿线补入的步骤只给一行。BEAM 100K 留出集标准证据原话送达率 51.8% → **89.4%**（P1 前 100 条为 79.4%），PersonaMem-v2 32K 65.9% → **98.2%**。
2. **双子空间底座、双向指针闭环与助手降权（`dev`）：**
   - **结构与空间层：** 校准 SB 为最小完整理解单元，拆出 `V_matter`（消除句式外壳造成的向量各向异性）与稀疏 `V_logic`（支持 `/discover` 跨段发现不同事件背后的同一因果／博弈结构），配合零模型调用的两尺度空间几何（Path B）收拢跨会话同事项段，并原生支持多人／群聊交错对话。
   - **双向精准读出与助手降权：** 修复通用角色标签把助手误判为群聊真人的漏洞，在检索池截断前预过滤助手长文，接通贴入文档（`pasted` 连续切块自动合并）与常驻偏好（`standing`）的向下指针，并禁止前序残缺的助手回复污染文档型人类 SB。在四套异构开发集（BEAM 500K、PM2 128K、CLBench、CLBench-Life，零重编、固定轻量答题模型 `gemini-4-hydrogen-low`）上，确定性金标原文送达率达 **33/33（100%）**（P1@10 为 63.6%、P1@30 为 81.8%），长对话助手原文噪声压降 **72%**，全部 29 题端到端得分 **53.45**（P1@10 为 36.21、P1@30 为 37.93；剔除 4 道题库自身错标／单话题随机抽样题后 **60.00** vs P1 **42.00**）。

**已知限制（早期 `feat/aml-20261013` 参赛版历史局限 vs. 现行 `TrueSpan v0.4.2`）。** 59.78 是平台对冻结分支 `feat/aml-20261013` 参赛运行的复评分数，赛后演进均未计入该分值。在早期 `feat/aml-20261013` 参赛版中，初步子项最弱的是个性化与关怀（E 类 47.21：偏好遵循 48.42、背景与健康 46.28）与删除遗忘（D3 20.00），原因在于该早期版本中遗忘请求仅靠关键词拆分提示、未在检索侧执行硬过滤（详见[技术报告 §4.1、§6.4](docs/TECHNICAL_REPORT.md)）。在现行 **`TrueSpan v0.4.2`** 中，`forgets` 已落地物理硬屏蔽（对用户原话与紧邻助手回声统一置 `is_sealed = 1`，在常规检索、`raw_fallback_z` 与时间窗回放中全部物理屏蔽），并按需输出零原话第三人称 `[FORGET]` 墓碑；显式 `standing=True` 块经独立 `<= 1,200c` 槽位输出并纳入 `decision_filter` 评估视野。未被编译期标注的隐式偏好与漏标遗忘轮仍受上游编译契约覆盖率约束（详见[122 题同尺回测审计 §5](docs/GEN2_ON_GEN1_122Q_SAME_RULER_AUDIT_20261214.md)）。

**怎么看这个成绩。** AML Full 59.78 和第 5 名差 2.5 分，记忆治理两项进了前列；花费是一个公开、可复现的数字（¥135 跑完 Full，代码和配置在 [`feat/aml-20261013`](https://github.com/Jasonatafricanow/MR-Mem/tree/feat/aml-20261013)）。这里不宣称成本-效果的最优，只给出一个可以对照的基点，欢迎复测。


## 安装与免费冒烟测试

需要 Python 3.12+ 和 Git。在仓库根目录执行：

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -e ".[aml,lce]"
python scripts/smoke_offline.py
```

安装会下载依赖；冒烟测试只用合成消息、临时数据库和本机 HTTP，**不调用模型、不消耗模型额度**。
它验证 Add、Search 和用户隔离，不代表语义编译或评测效果。只使用基础 MemoryCore 时安装 `pip install -e .` 即可。

## 连接模型服务

将 `examples/runtime.aml-lce.json` 复制为仓库根目录的 `runtime.json`，按自己的服务修改模型与端点。
示例通过环境变量读取凭据，没有内置密钥。`.env.example` 仅列变量名称，程序不会自动加载 `.env`。

PowerShell 设置环境变量的形式：

```powershell
$env:QWEN_PLAN_API_KEY = "<你的编译服务密钥>"
$env:DASHSCOPE_API_KEY = "<你的向量服务密钥>"
$env:MRMEM_AML_TOKEN = "<你自己生成的服务访问令牌>"
mr-mem-aml serve --config runtime.json
```

模型名称和服务可用性由你的账号决定。Add、Search 可能调用收费服务；`check` 也会调用编译与向量接口。
`check --check-decision` 才额外探测决策服务。默认仅监听 `127.0.0.1`；配置了鉴权变量却未设置时会拒绝启动。
客户端请求携带 `Authorization: Bearer <访问令牌>`。

当前示例采用 topic SB + stretches 两阶段编译。命中原文没有可用 SB 时直接保留原文；其余读出沿结构索引展开。
决策旁路可通过删除 `decision` 配置关闭，失败或超时不影响基础检索；默认总等待上限 15 秒。
`/health` 提供旁路状态与失败计数，不会主动调用模型。

## 开发检查

```bash
python -m pip install -e ".[dev,aml,lce]"
ruff check src tests
python -m pytest tests
python scripts/smoke_offline.py
```

## 仓库地图

| 路径 | 内容 |
|---|---|
| `src/mr_mem/memory` | MemoryCore：canonical 语义记忆、经 SourceRef 写入、BM25 / 向量 / RRF 检索、Thread |
| `src/mr_mem/integrations`、`src/mr_mem/lce` | Path A：成熟的 Thread 和完整的认知交给 LCE 的 Line；统一的读出路径 |
| `src/mr_mem_aml` | AML 服务：原文与双向指针存储、自然断点门控编译器（SB 双子空间 `matter`/`logic`、段）、Line 树与两尺度空间收拢、精准读出（`line_read.py`）、HTTP 服务（`/add`、`/search`、`/discover`、`/admin/flush`、`/health`） |
| `tests/` | 上面各部分的契约与回归测试 |
| `docs/` | 设计、决策、报告，从[文档地图](docs/README.md)开始读 |

## 生产安全数据流、门控账本、实证范围与开放边界（Gen-2 / TrueSpan v0.4.4）

### 本地与云端信任边界

1. **100% 本地零外发底座**：本地向量编码（`BAAI/bge-small-zh-v1.5` 512d ONNX，`HF_HUB_OFFLINE=1`）、SQLite WAL 持久化（`SQLiteTrueSpanRepository`）与默认检索（`MR_MEM_TRUESPAN_DECISION_MODE=off`）全程 100% 在本地运行，不产生任何出站网络请求。
2. **可选云端出站前置防护**：仅当显式启用云端轻量编译或 `MR_MEM_TRUESPAN_DECISION_MODE=uncertain|always`（`gemini-decision-1` 零输出拒答门）时才产生出站请求，且强制前置流经：
   - **`security.py`**：入站密钥检测（`reject_on_secret=True` 时 HTTP 400 零落盘拒收）与出站 `scrub_egress_text` 凭据/PII 脱敏；
   - **`tenant_pool.py`**：`per_user` 独立白化基线（`corpus_mean_blob`）物理分库隔离；
   - **`purge.py`**：`/v1/memory/purge` 引用计数级联物理字节清零；
   - **`AuditLedger`**：零明文 SHA-256 哈希链审计账本；
   - **Paid Tier 数据零留存红线**：凡涉及私有对话与日志的云端编译或拒答裁决，必须绑定已启用数据零留存的 Paid Tier 计费密钥。

### `Gemini Decision 1`（`gemini-decision-1`）计费属性、无缓存边界与净省钱阈值

- **API 原生计费与无缓存属性（设计事实）**：“零输出 Token（`$0.10 / 1M` 输入 Token）”系 Gemini Decisions API 的原生计费属性，单次前向同步输出全局 `has_relevant_evidence` 与逐块 `rel_<global_id>` 概率，且该接口**不支持 Context Caching 与 Batch 折扣**。
- **Gate 1 本地高显著性分流**：`uncertain` 模式下，当 `max_z >= 6.5` 且查询不含显式时间/地点锚点或验证性问句线索时，本地直接放行（`0` 次云端调用、`0 ms` 云端延迟）。在 `active_block_count >= 150` 的大库上，`fallback_argmax_used == True` 亦在 Gate 0 本地零调用短路拒答；在 `< 150` 块的小库上，`v0.4.2` 禁用 Gate 0 盲拒并交由 `gemini-decision-1` 实审候选。
- **实测账单与财务净省钱阈值（已有实证）**：
  - 封存 `SLQ-60`（`n = 60`，`1,061` 块，单遍确定性读出）：`uncertain` 保持 `60/60 (100%)` 可答零误拒（`SpRec = 0.7425` vs `off 0.7480`，`FullQ = 30/60`），门控总账单 **`$0.0228 / 60` 题**（均约 `3,800` 输入 tok = **`$0.00038`/题**），每题压降下游读出 **`6,437` tok**（`19,919 -> 13,482`，`-32.3%`，734 条 DAG 边受保护，`0` 报错）。
  - 冻结 `122Q`（`n = 122`，`v0.4.2 bge-m3` `uncertain`）：门控总账单 **`$0.01574 / 122` 题**（`157,369` 输入 tok，`0` 报错）。
  - **净省钱阈值**：基于 `SLQ-60` 基准触发分布导出（每花 `$0.00038` 门控费压降 `6,437` 下游输入 tok），当下游主模型未缓存输入单价 **`> $0.06 / 1M` Token** 时开启 `uncertain` 具备财务净收益（现网长期自然流量触发率分布另计）。

### 已有实证范围标注与 `v0.4.2` 未验证开放边界

- **已有实证结论（严标样本量与运行遍数）**：
  - **`SLQ-60`（`n = 60`，`1,061` 块，中文/双语）**：120 包双盲独立裁判 `82.76%` vs `P1+ 69.64%`（配对 `+13.12 ± 4.19 pp, t = +3.13`），`0/60` 过时污染错；`v0.4.2` 在 `N >= 150` 库上保持 60/60 比特级零漂移。
  - **`Companion-18`（`n = 18`，现网 2,702 块伴侣库）**：明确定位为**现网确定性对抗回归探针**（非大规模统计基准）——`v0.4.2` `uncertain` 达 `Abstain F1 = 0.957`（可答 `6/6`、越界 `6/6`、时空错位对抗 `5/6`，较 `v0.4.1` 的 `0.909` 提升）。
  - **`Real-30`（`n = 3` 时间切点）**：明确定位为**定性/方向性压缩核验**（`K3` 节省 `93.36%` 上下文，`28,433` vs `428,437` tok，反幻觉得分 `12.5 vs 12.0` 不输全量原文硬塞）。私人原始历史对话语料不公开，公开仓仅发布脱敏聚合指标与机制代码。
  - **冻结 Gen-1 `122Q × 2-Pass` 同尺审计（`BEAM-100K n = 60` + `PM2-32K n = 62`，`gemini-4-hydrogen-low`）**：零重编译三级归因（`v0.4.1 ZH -> v0.4.2 ZH -> v0.4.2 BAAI/bge-m3`）将总分由 `33.00 / 30.07` 拉升至 `42.49 / 41.07`（`+9.49 ± 3.56, t = +2.66` / `+11.00 ± 3.57, t = +3.08`）与 `43.99 / 44.34`（`+10.99 ± 4.62, t = +2.38` / `+14.27 ± 4.38, t = +3.25`）；换算 `BAAI/bge-m3` 后，在五个百块级英文测试库上使 `BEAM-100K`（`49.44 / 48.49`）达到与原文基线 `P1`（`49.26`）统计不可区分的水平（`|t| <= 0.17`），相对 `Arm 10b (63.02)` 剩余 `-18.68 ~ -19.03` 分差距（`t = -4.16 ~ -4.82`）隔离于 `PM2-32K` 宽画像编译覆盖缺口。
  - **编译方差与粗粒度消融定界**：前置细切片边界由 `segmenter.py` 纯确定性代码切分（零切分采样方差），但 `122Q` 2-Pass 与 `SLQ-60`（`82.76%`）正逆序盲评测量的均是“单次温度 `0.0` 编译归属落盘库给定条件下”的答题与裁判方差，跨随机种子的多轮重编译方差尚未单独量化；子模块细粒度消融锚定于确定性 `SpRec`，端到端问答净增益属整包粗粒度归因。
- **语种、小库与跨尺度开放边界（`v0.4.2` 尚未验证）**：
  - 默认 `BAAI/bge-small-zh-v1.5` 编码器与混合分词 BM25（`tokenize_mixed`）针对中文及中英混排代码、研发与日常对话语料优化；纯英文或多语种语料部署需切换对应编码器并用 `scripts/reembed_truespan_sqlite.py` 全量重算 `embed_vectors` 与 `corpus_mean_blob`，严禁跨编码器混算余弦空间。
  - `v0.4.2` 的 `< 150` 块 `ln(max(N, 2)) / ln(150)` 连续缩放与 `BAAI/bge-m3` 离线零 LLM 向量重算，目前**仅在五个百块级（`89–111` 块）英文测试库**上使 `BEAM-100K` 达到与原文基线 `P1` 统计不可区分的水平（`|t| <= 0.17`）并隔离出 `PM2-32K` 宽画像缺口；**中英跨语言互检衰减、`50 -> 1,000` 块过渡区间单调性及其他多语种编码器泛化尚未做网格扫描验证**。

### Path A 与 Path B 演进成熟度

- **`Path A`（可信长程证据检索、双时态状态治理与拒答门控底座）**：已随 `MR-Mem v0.4.2` 封版定型并稳定运行于现网。
- **`Path B`（睡眠期跨时间认知生长、`Stretch` 投影与主动灵感）**：已完成 `H1–H4` 四道零 LLM 防打扰硬门控与原子租约骨架落地，当前处于现网自然流量静默观察期。
- 维护时序防时间投毒、单主体双活冲突 vs. 多 Agent 伪共识隔离、以及 Salience / Ranking / Metabolism 无读计数自强化的部分解耦边界契约见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) 与 [docs/CONFIG_GUIDE_V41.md](docs/CONFIG_GUIDE_V41.md)。

## 双仓分工与 WorkBench / Mind-Runtime 集成

- [设计推导与整体框架：为什么 Sidecar 不拥有任务或 Agent Run](docs/WORKBENCH_DESIGN_RATIONALE.md) · [Host 用户与 SourceRef 接入契约](docs/WORKBENCH_HOST_CONTRACT.md) · [WorkBench 总体业务蓝图](https://github.com/Jasonatafricanow/Agent-WorkBench/blob/main/docs/PROJECT_BLUEPRINT.md)
- **三仓职责边界**：[Agent-WorkBench](https://github.com/Jasonatafricanow/Agent-WorkBench) 负责业务任务 SQL 权威、看板与分发；[Mind-Runtime](https://github.com/Jasonatafricanow/Mind-Runtime) 负责轻量宿主状态、意图与主动投递账本（默认零向量库强依赖，“检索结果仅为候选上下文、不具备写入权威”），经 `MrMemClient`（`api_mode="truespan_v41"`）与 `TrueSpanInspirationPort` 对接本仓（见 Mind-Runtime 的 [docs/mr-mem-core.md](https://github.com/Jasonatafricanow/Mind-Runtime/blob/main/docs/mr-mem-core.md)）；**MR-Mem** 负责语义记忆编译、状态治理与检索。
- **多 Agent 写隔离红线**：多 Agent 场景必须按 `agent:<id>:*` 或 `per_user` 独立 SQLite 分库隔离写入，跨 Agent 共享必须走只读权限或 `read_tier="abstract_only"`，防止多主体共享可写池引发伪共识污染。

## 配套全栈套件（Companion Suite）

本仓库属于 7 仓模块化个人 Agent 套件之一，各组件既可独立运行，也可通过 [Agent-WorkBench](https://github.com/Jasonatafricanow/Agent-WorkBench) 中的 `deploy/compose.stack.yaml` 联合编排：

- **核心栈**：[Agent-WorkBench](https://github.com/Jasonatafricanow/Agent-WorkBench)（任务 SQL 权威、看板、Outbox 分发器与伴侣守护进程） · [Mind-Runtime](https://github.com/Jasonatafricanow/Mind-Runtime)（唤醒意图与主动投递账本） · **[MR-Mem](https://github.com/Jasonatafricanow/MR-Mem)**（语义记忆引擎与 MCP 服务）
- **洞察扩展（`--profile insights`）**：[facetide-mcp](https://github.com/Jasonatafricanow/facetide-mcp) · [Atlas](https://github.com/Jasonatafricanow/Atlas)
- **健康扩展（`--profile health`）**：[Statebar-mcp](https://github.com/Jasonatafricanow/Statebar-mcp) · [Nutrition-Tracker-MCP](https://github.com/Jasonatafricanow/Nutrition-Tracker-MCP)

## 架构与边界

MR-Mem 是 sidecar：宿主已经保存会话时，原文的权威留在宿主，MR-Mem 只保存它编译出的东西，并带着指回原文的引用；
像 AML 这样单独运行时，原文由它自己保存。MR-Mem 管什么、来源怎样写入、Thread 和 LCE 怎样共用同一层语义，
一页版架构地图（模块依赖、接口约定、已踩坑点）见 [ARCHITECTURE.md](ARCHITECTURE.md)。见[架构与边界](docs/ARCHITECTURE.md)（英文）。Path A 见 [PATH_A.md](docs/PATH_A.md)，AML 适配层见 [AML.md](docs/AML.md)，
服务器部署见 [DEPLOYMENT.md](docs/DEPLOYMENT.md)，隐私与发布规则见 [SECURITY.md](SECURITY.md)。

仓库不包含会话数据库、评测原始数据、供应商密钥或模型缓存。外部服务配置和本地评测成绩不能保证其他账号或数据集上的效果。

## 项目状态

个人研究项目，公开开发。`main` 是测过的版本；`dev` 是进行中的工作，新功能都在默认关闭的开关后面。
做过什么、留下什么、放弃了什么，见[研究开发日志](docs/DEVLOG.md)。以 [MIT 许可证](LICENSE) 发布。

---

*如果 MR-Mem 帮到了你的 Agent 记忆工作流，欢迎点个 ⭐ 让更多开发者看到。*
