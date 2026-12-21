# 文档地图 · Documentation map

[返回 README](../README.md)

按用途分组。"状态"一栏说明这份文档现在还算不算数：**现行**是当前的权威，**记录**是某个阶段的报告或决策过程，**历史**已被后来的文档取代、只作留痕。

## 先读这些

| 文档 | 内容 | 状态 |
|---|---|---|
| [BENCHMARKS.md](BENCHMARKS.md) | 完整论文级评测数据、AML 2026 / SLQ-60 / 122Q / 并发审计、`V_matter`/`V_logic` 机制、计费拐点与开放边界汇总（英文） | 现行 |
| [COMPARISON.md](COMPARISON.md) | 客观横向对比（MR-Mem vs Mem0 / Zep / 本地 RAG / 宿主内置记忆）、FAQ 与适用/不适用边界（英文） | 现行 |
| [LCE_FROZEN.md](LCE_FROZEN.md) | LCE 的冻结定义：原文权威、SB 最小完整单元与 `V_matter`/`V_logic` 双子空间、Line 与段、双时间轴、双向精准索引。改动要先改这里 | 现行 |
| [LCE_DESIGN.md](LCE_DESIGN.md) | 设计稿 v8：核心模型、读出（图书馆双向索引、助手降权）、容易犯的错，每条设计都标了实现状态 | 现行 |
| [DEVLOG.md](DEVLOG.md) | 研究开发日志：每个阶段做了什么、放弃了什么、为什么 | 现行 |
| [LCE_HANDOFF_1201.md](LCE_HANDOFF_1201.md) | 12-01 阶段交接笔记：Line 形态、Tree 空间收拢与双向索引现状盘点 | 记录（12-01） |
| [FIELD_POSTMORTEM_1206.md](FIELD_POSTMORTEM_1206.md) | 12-06 外部真实语料烟测复盘：否掉三版扩架构方案，回到源码修补分词、锚点排队与常驻块三个小卡口 | 记录（12-06） |
| [SELECTIVE_READOUT_AND_FOREST_1206.md](SELECTIVE_READOUT_AND_FOREST_1206.md) | 12-06 跨会话结算验收、真 `V_matter` 重编、1,464 次端到端对照、14 变体消融与视界门控证据森林合流报告 | 记录（12-06） |
| [KERNEL_REALIGN_AND_READOUT_PARETO_1207.md](KERNEL_REALIGN_AND_READOUT_PARETO_1207.md) | 12-07 内核原语对齐、15 臂配对与五桶失分账本、读出侧倒 U 型极值定界及转向 P1-H 校准与编译期双破壁路线图 | 记录（12-07） |
| [CEILING_CALIBRATION_AND_GEN1_CLOSURE_1208.md](CEILING_CALIBRATION_AND_GEN1_CLOSURE_1208.md) | 12-08 裁判零信任审计、强弱模型 2×2 上限校准（`50.45 / 58.58 / 63.02 / 70.47`）、公开基准双口径勘误、证伪减法清理与第一代 `main` 封板收口 | 记录（12-08 – 12-09） |
| [TRUESPAN_V411_SEALED_HANDOVER_AND_V42_EXPERIMENT_REPORT_20261212.md](TRUESPAN_V411_SEALED_HANDOVER_AND_V42_EXPERIMENT_REPORT_20261212.md) | 12-12 `TrueSpan v4.1.1` 冷热双模封版报告、GraphRAG 成本对标、SLQ 120 包双盲 `82.76%` 与 `exp/v42..v42.2` 十臂五门禁消融账本 | 记录（12-12） |
| [TRUESPAN_V041_SEALED_HANDOVER_AND_AUDIT_REPORT_20261214.md](TRUESPAN_V041_SEALED_HANDOVER_AND_AUDIT_REPORT_20261214.md) | 12-13 至 12-14 `MR-Mem v0.4.0 / v0.4.1` 与 `Mind-Runtime v0.3.1 / v0.3.2` 封版交接与评审整改总档（五轨架构、`Real-30` 双盲、`Gemini Decisions 1` 零输出拒答门、NAS 三服务对齐） | 现行（12-14） |
| [GEN2_ON_GEN1_122Q_SAME_RULER_AUDIT_20261214.md](GEN2_ON_GEN1_122Q_SAME_RULER_AUDIT_20261214.md) | 12-14 至 12-15 `TrueSpan v0.4.1 -> v0.4.2` 在冻结 Gen-1 英文 `122 题 × 2-Pass` 老尺子上的同尺回测与 `bge-m3` 归因审计 | 记录（12-15） |
| [TRUESPAN_V043_CONCURRENCY_VARIANCE_EQUIVALENCE_AUDIT_20261215.md](TRUESPAN_V043_CONCURRENCY_VARIANCE_EQUIVALENCE_AUDIT_20261215.md) | 12-15 `MR-Mem v0.4.3` 细粒度三锁拆分、投递竞态原子闭锁与三组实证实验（并发争用 / 跨运行编译方差 / 模式 A-B 等价性与委婉改口持久性）审计报告 | 现行（12-15） |
| [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md) | AML 2026 第二轮技术报告：系统结构、开发测量、正式评测和复盘 | 记录（10-31 – 11-02） |

## 结构与边界

| 文档 | 内容 | 状态 |
|---|---|---|
| [ARCHITECTURE.md](ARCHITECTURE.md) | MR-Mem 作为 sidecar 的边界：管什么、来源怎样写入、Thread 和 LCE 怎样共用语义层（英文） | 现行 |
| [ADR-0001](ADR-0001-SIDECAR-MEMORY-BOUNDARY.md) | sidecar 记忆边界和原生来源接入的决策 | 现行 |
| [ADR-0002](ADR-0002-SEMANTIC-DELTA-V1-SOURCE-ADMISSION.md) | Semantic Delta V1 的原生来源写入 | 现行 |
| [canonical-semantic-projection.md](canonical-semantic-projection.md) | canonical SB 投影的契约（PR #12、#13） | 现行 |
| [PATH_A.md](PATH_A.md) | Path A 核心：canonical SB → Thread → LCE，以及统一读出 | 现行 |
| [EXTRACTION_BOUNDARY.md](EXTRACTION_BOUNDARY.md) | 从 Mind Runtime 抽出时划的边界 | 历史（10-01） |
| [SOURCE-REF-ACCEPTANCE.md](SOURCE-REF-ACCEPTANCE.md) | issue #3 的验收记录 | 历史（10-02） |
| [LCE_PORT.md](LCE_PORT.md) | 把 LCE 移植进 MR-Mem 的方案和旧实现审核 | 历史（10-14） |

## 运行与配置

| 文档 | 内容 | 状态 |
|---|---|---|
| [AML.md](AML.md) | AML 适配层：HTTP 协议、配置项、运行方式 | 现行 |
| [CONFIG_GUIDE.md](CONFIG_GUIDE.md) | Gen-1 每个配置项开不开、实测效果、成本；试过没采用的也在里面 | 现行 |
| [CONFIG_GUIDE_V41.md](CONFIG_GUIDE_V41.md) | Gen-2 (`TrueSpan v4.1.1 / v0.4.x`) 生产配置、编译偏好路由、安全数据流与语种边界规范 | 现行 |
| [STORAGE_SCHEMA_AND_MIGRATION_V41.md](STORAGE_SCHEMA_AND_MIGRATION_V41.md) | Gen-2 SQLite WAL 持久化表结构、影子迁移与 5 项 SQL 不变量规范 | 现行 |
| [DEPLOYMENT.md](DEPLOYMENT.md) | 用 Docker Compose 部署到服务器 | 现行 |
| [AML_EVAL_RUNBOOK.md](AML_EVAL_RUNBOOK.md) | 跑配对评测的执行指南（写给执行评测的 agent） | 现行 |
| [AML_SUBMIT_LCE.md](AML_SUBMIT_LCE.md) | 正式评测前的本地准备和验证 | 记录（10-31 – 11-01） |

隐私与发布规则见仓库根目录的 [SECURITY.md](../SECURITY.md)。
