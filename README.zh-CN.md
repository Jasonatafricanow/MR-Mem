# MR-Mem

[English](README.md)

[![quality](https://github.com/Jasonatafricanow/MR-Mem/actions/workflows/quality.yml/badge.svg?branch=main)](https://github.com/Jasonatafricanow/MR-Mem/actions/workflows/quality.yml)
[![privacy](https://github.com/Jasonatafricanow/MR-Mem/actions/workflows/privacy.yml/badge.svg?branch=main)](https://github.com/Jasonatafricanow/MR-Mem/actions/workflows/privacy.yml)

**一个以原话为权威、把理解当作可追溯投影的记忆系统。** MR-Mem 把每条消息作为原文证据保存，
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
| **在哪里测过** | AML 2026 第二轮 Full（11-19 正式榜单：综合 **59.78**，第 26 名；记忆治理 D1、D2 均并列第 4；见[下文](#aml-2026-成绩与成本)），以及本地公开的 BEAM、PersonaMem-v2、CLBench、CLBench-Life |
| **`main` 上是什么** | 参赛版本，加上赛后首批确认增益的改动：SB 顺着连线带出原话、读出写入消息年份时间、精准读出（开发集 37.1 → 43.1，两遍稳定） |
| **`dev` 上是什么** | 统一 LCE 与双向精准读出：SB 最小理解单元校准与 `V_matter` / `V_logic` 双子空间点云、`/discover` 跨领域逻辑发现、自然断点门控与多人交错对话、两尺度空间骨架（Path B），以及双向指针补齐与助手信息降权（四套异构开发集零重编：金标原文送达 **100%**，长对话助手噪声 −72%，固定轻量模型端到端 **53.45** / 清洗集 **60.00**，对比 P1 基线 36.21 / 42.00） |
| **怎么走到这里的** | [研究开发日志](docs/DEVLOG.md)：做过什么、放弃了什么、为什么 |
| **设计** | [冻结定义](docs/LCE_FROZEN.md) · [LCE 设计稿](docs/LCE_DESIGN.md) · [技术报告](docs/TECHNICAL_REPORT.md) · [v0.4.1 封版交接与评审总档](docs/TRUESPAN_V041_SEALED_HANDOVER_AND_AUDIT_REPORT_20261214.md) · [Gen-2 配置规范](docs/CONFIG_GUIDE_V41.md) |

| 分支 | 内容 |
|---|---|
| `main` | 参赛版与赛后首批合并基线 |
| `feat/aml-20261013` | AML 参赛版本，冻结 |
| `dev` | 现行开发主干（双子空间点云、双向精准读出、助手降权与空间收拢；试验开关默认关闭） |

成绩来自公开数据上的开发测量和一次正式评测，不是独立验证。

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

**已知限制。** 59.78 是平台对参赛那次运行的复评分数；上面的赛后改动都不在这个分数里，
它们对答题分数的作用要等下一轮 AML 验证。初步子项里最弱的是个性化与关怀（E 类 47.21：偏好遵循 48.42、
背景与健康 46.28）和删除与遗忘（D3 20.00；榜单没有公布全部子项）：显式长期指令虽有 standing 置顶，但健康背景与隐性偏好
仍混在普通主干 SB 中（参赛版未附原话），且遗忘请求仅靠关键词拆分提示、未在检索侧做硬过滤。详见[技术报告 §4.1、§6.4](docs/TECHNICAL_REPORT.md)。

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

## 生产安全数据流、语种边界与架构成熟度（Gen-2 / TrueSpan v0.4.1）

### 本地与云端信任边界

1. **100% 本地零外发底座**：本地向量编码（`BAAI/bge-small-zh-v1.5` 512d ONNX，`HF_HUB_OFFLINE=1`）、SQLite WAL 持久化（`SQLiteTrueSpanRepository`）与默认检索（`MR_MEM_TRUESPAN_DECISION_MODE=off`）全程 100% 在本地运行，不产生任何出站网络请求。
2. **可选云端出站前置防护**：仅当显式启用云端轻量编译或 `MR_MEM_TRUESPAN_DECISION_MODE=uncertain|always`（`gemini-decision-1` 零输出拒答门）时才产生出站请求，且强制前置流经：
   - **`security.py`**：入站密钥检测（`reject_on_secret=True` 时 HTTP 400 零落盘拒收）与出站 `scrub_egress_text` 凭据/PII 脱敏；
   - **`tenant_pool.py`**：`per_user` 独立白化基线（`corpus_mean_blob`）物理分库隔离；
   - **`purge.py`**：`/v1/memory/purge` 引用计数级联物理字节清零；
   - **`AuditLedger`**：零明文 SHA-256 哈希链审计账本；
   - **Paid Tier 数据零留存红线**：凡涉及私有对话与日志的云端编译或拒答裁决，必须绑定已启用数据零留存的 Paid Tier 计费密钥。

### 语种与换模边界

- 默认 `BAAI/bge-small-zh-v1.5` 编码器与混合分词 BM25（`tokenize_mixed`）针对中文及中英混排代码、研发与日常对话语料优化。
- 纯英文或多语种语料部署时，需切换为对应英文/多语种编码器并全量重算 `embed_vectors` 与 `corpus_mean_blob`，严禁跨编码器混算余弦空间。

### Path A 与 Path B 演进成熟度

- **`Path A`（可信长程证据检索、双时态状态治理与拒答门控底座）**：已随 `MR-Mem v0.4.1` 封版定型并稳定运行于现网。
- **`Path B`（睡眠期跨时间认知生长、`Stretch` 投影与主动灵感）**：已完成四道防打扰硬门控与原子租约骨架落地，当前处于现网自然流量静默观察期。

## 架构与边界

MR-Mem 是 sidecar：宿主已经保存会话时，原文的权威留在宿主，MR-Mem 只保存它编译出的东西，并带着指回原文的引用；
像 AML 这样单独运行时，原文由它自己保存。MR-Mem 管什么、来源怎样写入、Thread 和 LCE 怎样共用同一层语义，
一页版架构地图（模块依赖、接口约定、已踩坑点）见 [ARCHITECTURE.md](ARCHITECTURE.md)。见[架构与边界](docs/ARCHITECTURE.md)（英文）。Path A 见 [PATH_A.md](docs/PATH_A.md)，AML 适配层见 [AML.md](docs/AML.md)，
服务器部署见 [DEPLOYMENT.md](docs/DEPLOYMENT.md)，隐私与发布规则见 [SECURITY.md](SECURITY.md)。

仓库不包含会话数据库、评测原始数据、供应商密钥或模型缓存。外部服务配置和本地评测成绩不能保证其他账号或数据集上的效果。

## 项目状态

个人研究项目，公开开发。`main` 是测过的版本；`dev` 是进行中的工作，新功能都在默认关闭的开关后面。
做过什么、留下什么、放弃了什么，见[研究开发日志](docs/DEVLOG.md)。以 [MIT 许可证](LICENSE) 发布。
