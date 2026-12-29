# 文档地图 · Documentation map

[返回 README](../README.md) · [一页架构图](../ARCHITECTURE.md)

按用途分组。"状态"一栏说明这份文档现在还算不算数：**现行**是当前的权威，**记录**是某个阶段的报告或决策过程，**历史**已被后来的文档取代、只作留痕。

## 先读这些

| 文档 | 内容 | 状态 |
|---|---|---|
| [LCE_FROZEN.md](LCE_FROZEN.md) | LCE 冻结宪法定义（2026-12-29 经授权校准）：原文权威与专名锚点边界、不可变 SB、在线双轨与离线睡眠 `Stretch` 解耦、晨昏线与治理四原语、双时间轴与 `time_given`、人主助手从属读出；保留三项 `【待确认】` 席位 | 现行 |
| [LCE_DESIGN.md](LCE_DESIGN.md) | 干净现行设计稿 **v9**（2026-12-29）：§0–§7 零内部矛盾全景设计，对齐 `LCE_FROZEN.md` 与 `truespan/` 26 模块架构 | 现行 |
| [BENCHMARKS.md](BENCHMARKS.md) | 完整论文级评测数据、AML 2026 / `SLQ-60` / `122Q` 同尺（含 `S0+R0+P0–P5.1` 新鲜重编 `55.97` 里程碑）/ 并发审计、计费拐点与开放边界汇总（英文） | 现行 |
| [COMPARISON.md](COMPARISON.md) | 客观横向对比（MR-Mem vs Mem0 / Zep / 本地 RAG / 宿主内置记忆）、FAQ 与适用/不适用边界（英文） | 现行 |
| [DEVLOG.md](DEVLOG.md) | 研究与工程开发日志：完整保留每个阶段做了什么、放弃了什么、为什么 | 现行 |
| [MECHANISM_AUDIT_AND_REPAIR_LOG_20261228.md](MECHANISM_AUDIT_AND_REPAIR_LOG_20261228.md) | 12-28 至 12-29 机制完成度审计与 `S0 + R0 + P0–P5.1` 正交解耦、原生机制修复与 5 库干净重编 `122Q` 验收总账 | 现行（12-29） |
| [PRODUCT_QUICKSTART.md](PRODUCT_QUICKSTART.md) | `v0.4.6+` TrueSpan SQLite WAL 快速上手：`uvx mr-mem-mcp`、Python/JS SDK 与 `/v1/memory/*` | 现行 |

## 结构、边界与 ADR

| 文档 | 内容 | 状态 |
|---|---|---|
| [ARCHITECTURE.md](ARCHITECTURE.md) | MR-Mem 边界与系统动力学规范（拓扑 A/B、26 模块正交解耦、并发锁与多 Agent 隔离，英文） | 现行 |
| [ADR-0001](ADR-0001-SIDECAR-MEMORY-BOUNDARY.md) | Sidecar 记忆边界与拓扑 A 原生来源接入决策（含 2026-12-29 拓扑澄清） | 现行（经 ADR-0003 修订） |
| [ADR-0002](ADR-0002-SEMANTIC-DELTA-V1-SOURCE-ADMISSION.md) | Semantic Delta V1 拓扑 A 原生来源准入决策（含 2026-12-29 范围说明） | 现行（拓扑 A） |
| [ADR-0003](ADR-0003-DUAL-DEPLOYMENT-SOURCE-AUTHORITY.md) | 双物理部署拓扑（拓扑 A `SourceRef` 嵌入式库 vs 拓扑 B 全托管 SQLite WAL TrueSpan 服务）权属与共同不变量 | 现行（12-29） |
| [WORKBENCH_HOST_CONTRACT.md](WORKBENCH_HOST_CONTRACT.md) | WorkBench 接入契约（拓扑 A `HostMemoryEngine` 离线契约 + 拓扑 B 生产 HTTP 侧车状态） | 现行 |
| [WORKBENCH_DESIGN_RATIONALE.md](WORKBENCH_DESIGN_RATIONALE.md) | WorkBench 接入 MR-Mem 的三态权属推导与双拓扑说明 | 现行 |
| [canonical-semantic-projection.md](canonical-semantic-projection.md) | 拓扑 A `CommittedMemory` 规范投影契约（PR #12、#13） | 现行（拓扑 A） |
| [PATH_A.md](PATH_A.md) | 早期 Gen-1 `mr_mem.integrations` Path A 核心说明 | 历史（Gen-1 冻结参考） |
| [EXTRACTION_BOUNDARY.md](EXTRACTION_BOUNDARY.md) | 从 Mind Runtime 抽出时划的边界 | 历史（10-01） |
| [SOURCE-REF-ACCEPTANCE.md](SOURCE-REF-ACCEPTANCE.md) | issue #3 的验收记录 | 历史（10-02） |
| [LCE_PORT.md](LCE_PORT.md) | 把 LCE 移植进 MR-Mem 的方案和旧实现审核 | 历史（10-14） |
| [archive/LCE_DESIGN_V8_ANNOTATED_202610_202612.md](archive/LCE_DESIGN_V8_ANNOTATED_202610_202612.md) | 2026-10 至 2026-12 原始设计稿 v8 全文（保留全部八层批注与实验细节，零字节丢失） | 历史归档 |

## 运行与配置

| 文档 | 内容 | 状态 |
|---|---|---|
| [CONFIG_GUIDE_V41.md](CONFIG_GUIDE_V41.md) | Gen-2 TrueSpan（`v0.4.6+` / `14e98d9`）生产配置、Forward JSON 契约、双轨后端、`defer_compile`、D2–D4 读出与安全熔断规范 | 现行 |
| [STORAGE_SCHEMA_AND_MIGRATION_V41.md](STORAGE_SCHEMA_AND_MIGRATION_V41.md) | Gen-2 SQLite WAL 18 表规范（11 核心表 + 7 审计/懒加载表）、幂等迁移与 5 项 `verify_integrity()` SQL 自检 | 现行 |
| [DEPLOYMENT.md](DEPLOYMENT.md) | TrueSpan SQLite WAL Docker / 容器与无 Docker 生产部署、TLS 鉴权与 `VACUUM INTO` 热备指南 | 现行 |
| [AML.md](AML.md) | 第一代 AML 适配层 HTTP 协议与运行管路 | 历史（Gen-1 冻结参考） |
| [CONFIG_GUIDE.md](CONFIG_GUIDE.md) | Gen-1 配置项、实测效果与成本账本 | 历史（Gen-1 冻结参考） |
| [AML_EVAL_RUNBOOK.md](AML_EVAL_RUNBOOK.md) | Gen-1 冻结分支 `feat/aml-20261013` 配对评测执行指南 | 历史（Gen-1 冻结参考） |
| [AML_SUBMIT_LCE.md](AML_SUBMIT_LCE.md) | 正式评测前的本地准备和验证 | 记录（10-31 – 11-01） |

## 阶段审计与实验记录

| 文档 | 内容 | 状态 |
|---|---|---|
| [TRUESPAN_V043_CONCURRENCY_VARIANCE_EQUIVALENCE_AUDIT_20261215.md](TRUESPAN_V043_CONCURRENCY_VARIANCE_EQUIVALENCE_AUDIT_20261215.md) | 12-15 `v0.4.3` 三锁并发、编译方差与模式 A/B 等价性审计报告 | 记录（12-15） |
| [GEN2_ON_GEN1_122Q_SAME_RULER_AUDIT_20261214.md](GEN2_ON_GEN1_122Q_SAME_RULER_AUDIT_20261214.md) | 12-14 至 12-15 `TrueSpan v0.4.1 -> v0.4.2` 在 Gen-1 122Q 老尺子上的同尺回测与 `bge-m3` 归因审计 | 记录（12-15） |
| [TRUESPAN_V041_SEALED_HANDOVER_AND_AUDIT_REPORT_20261214.md](TRUESPAN_V041_SEALED_HANDOVER_AND_AUDIT_REPORT_20261214.md) | 12-13 至 12-14 `v0.4.0 / v0.4.1` 封版交接与评审整改总档 | 记录（12-14） |
| [TRUESPAN_V411_SEALED_HANDOVER_AND_V42_EXPERIMENT_REPORT_20261212.md](TRUESPAN_V411_SEALED_HANDOVER_AND_V42_EXPERIMENT_REPORT_20261212.md) | 12-12 `TrueSpan v4.1.1` 冷热封版、`SLQ-60` 82.76% 与 `exp/v42..v42.2` 消融账本 | 记录（12-12） |
| [CEILING_CALIBRATION_AND_GEN1_CLOSURE_1208.md](CEILING_CALIBRATION_AND_GEN1_CLOSURE_1208.md) | 12-08 裁判零信任审计、强弱模型 2×2 上限校准与 Gen-1 封板收口 | 记录（12-08 – 12-09） |
| [KERNEL_REALIGN_AND_READOUT_PARETO_1207.md](KERNEL_REALIGN_AND_READOUT_PARETO_1207.md) | 12-07 内核原语对齐、15 臂配对与读出侧倒 U 型极值定界 | 记录（12-07） |
| [SELECTIVE_READOUT_AND_FOREST_1206.md](SELECTIVE_READOUT_AND_FOREST_1206.md) | 12-06 跨会话结算、1,464 次端到端对照与 14 变体消融报告 | 记录（12-06） |
| [FIELD_POSTMORTEM_1206.md](FIELD_POSTMORTEM_1206.md) | 12-06 外部真实语料烟测复盘 | 记录（12-06） |
| [LCE_HANDOFF_1201.md](LCE_HANDOFF_1201.md) | 12-01 阶段交接笔记 | 记录（12-01） |
| [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md) | AML 2026 第二轮技术报告 | 记录（10-31 – 11-02） |

隐私与发布规则见仓库根目录的 [SECURITY.md](../SECURITY.md)；贡献者与编码代理红线见 [AGENTS.md](../AGENTS.md)。
