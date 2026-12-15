# MR-Mem v0.4.3 并发拆锁、投递竞态修复与三组核心实证审计报告（2026-12-15）

**版本基线**：`MR-Mem v0.4.3 / v0.4.4`（`TrueSpan v4.1.1+` 统一引擎）与 `Mind-Runtime v0.3.3`  
**审计日期**：`2026-12-15`  
**核心范围**：`TrueSpanV41Service` 细粒度三锁拆分、`reserve_next -> consume_for_wake` Check-Then-Act 封存竞态原子闭锁、`GET /health` 内联提案可观测性补齐、`v0.4.4` 共置切片被遗忘实体读出期局部遮罩（`colocated_redaction.py`），以及三组可开源复现定量实验（并发锁争用与投递竞态压测、`SLQ-60` 跨运行编译结构稳定性与方差分解、模式 A 宿主内联提案 vs. 模式 B 全托管微窗编译等价性与委婉隐式改口持久化审计）。

> **不变量与隐私声明**
> 1. `MR-Mem/docs/LCE_FROZEN.md`、`Mind-Runtime/docs/architecture/MR_HOT_START_SOURCE_CURATION_FROZEN_INVARIANT.md` 与 `docs/CONFIG_GUIDE_V41.md` §5.2 五条调优禁区全程保持 `0 diff`。
> 2. 在封存 `SLQ-60`（`N = 1,061` 块、`18,898` 切片）编译库上，`v0.4.3` 被动检索与 `v0.4.2` 保持 **60/60 题比特级零漂移**（`SpRec = 0.7480`，`FullQ = 30/60`，`Reg41 = 0`，`MeanTok = 30,061.05`，`MedTok = 21,145.5`，`TombLeaks = 0`，`NoopLeaks = 0`）。
> 3. 实验三 48 轮评测夹具（`tests/fixtures/truespan_v043_mode_ab_48turns.json`）为 100% 合成零隐私语料；全仓通过 `gitleaks detect --log-opts="--all"` 零泄漏校验。

---

## 一、源码并发加固与可观测性补齐（Stage 1）

### 1.1 `TrueSpanV41Service` 细粒度三锁拆分与临界区压缩

在 `v0.4.2` 中，`TrueSpanV41Service` 使用单把粗粒度 `self._lock = threading.RLock()` 同时包裹内存读写、SQLite WAL 落盘以及所有外部网络/LLM I/O（在线编译器 `_run_online_compiler`、`sleep(discover_inspirations=True)` 的云端灵感核验、以及 `search()` 中可选的 `decision_filter.filter_readout`）。当后台 `sleep()` 执行多轮云端核验时，前台所有 `search()` 与 `add()` 均被整轮阻塞。此外，`v0.4.2` 在单次 `add()`/`sleep()` 提交时调用 `save_runtime_state()` 会全量重刷全部 `18,898` 条 `spans` 与向量块，且 `forgets` 触发 `sync_incremental()` 全量重算并重编码历史向量。

`MR-Mem v0.4.3` 在 `src/mr_mem_aml/truespan/service.py`、`storage_sqlite.py`、`engine.py` 与 `stretch.py` 完成四项正交重构：

1. **三把职责正交的细粒度锁**：
   - `self._state_lock`（`threading.RLock`）：仅保护内存态 `store / readout / telemetry` 快照读写与短事务本地 SQLite WAL 落盘；**严格禁止在持有 `self._state_lock` 期间发起任何外部网络或云端 LLM 请求**。
   - `self._compile_lock`（`threading.Lock`）：串行化同一服务实例内的在线 `add()` 编译提交窗口，保证 `OPEN_FRONTIER` 顺序一致，但绝不阻塞并发 `search()`。
   - `self._sleep_lock`（`threading.Lock`）：串行化后台 `sleep()` 巩固与灵感发现任务（防重叠执行），绝不阻塞并发 `search()`，也绝不阻塞并发 `add()` 状态提交。
2. **睡眠期乐观重验落盘协议**：
   - `sleep(discover_inspirations=True)` 在 `self._state_lock` 内读取只读 `TrueSpanStore` 快照后立即释锁执行 `BitemporalA4RRuntime` 轨迹计算与外部 `llm_fn` 灵感核验；返回后重新获取 `self._state_lock`，落盘每条 `Stretch` 与 `InspirationMaterial` 前实时对照最新 `self.store` 复核全部支撑 `sb_id` 仍满足 `H1`（`lifecycle == "active"`、`is_sealed == 0`、关联切片均不在最新 `sealed_span_ids` 中、无活跃 `updated_by` 后继）；若睡眠计算期间并发 `add(forgets/updates)` 已使支撑块失活，直接丢弃（`stale_support_dropped`），严禁写入过期产物。
   - 同步修复 `SQLiteStretchStore.upsert_stretches` 在增量多轮 `sleep()` 中同一 `stretch_id` 对应新 `stretch_sha256` 触发 `UNIQUE constraint failed: stretches.stretch_id` 的双唯一键冲突，以及冷启动库恢复无 `runtime_config_json` 时 `compile_profile=None` 触发 `window_commits.compile_profile NOT NULL` 违约。
3. **`search()` 并发放行与倒排索引比特级加速**：
   - `search()` 在 `self._state_lock` 内完成本地白化向量 + BM25 检索并深拷贝局部读出字典后立即释锁，在锁外并发执行可选 `decision_filter.filter_readout(...)` 网络请求。
   - `SimpleBM25` 与 `SaturatedBM25` 引入增量倒排索引 `_postings` 与预计算 `_denom_base`，按原始 `query` token 顺序在 IEEE-754 `float64` 累加后单次转 `float32`，实测在 `18,898` 切片上与逐文档扫描最大误差严格为 `0.0`（60/60 题比特级零漂移），单次本地 `search()` 临界区耗时从 `210–262 ms` 降至 `31–45 ms`。
   - `SQLiteTrueSpanRepository` 补齐 `O(Δ)` 增量提交 `_sync_incremental_window_to_conn`、`save_sleep_patch` 与 `save_runtime_state(..., sync_store=False, touched_sessions=...)`，`TrueSpanReadout.sync_incremental` 在 `forgets` 封存时复用已有向量与 BM25 仅重建掩码（保持 `mode="full_rebuild"` 遥测契约），单次 `add(updates/forgets)` 落盘耗时从 `~7,888 ms` 降至 `~158 ms`。

### 1.2 `reserve_next -> consume_for_wake` Check-Then-Act 封存竞态修复

在 `v0.4.2` 中，灵感素材在 `reserve_next()` 阶段检查 `H1` 并加锁为 `RESERVED`，但在 `consume_for_wake()` 将 `RESERVED` 翻转为 `CONSUMED` 时未二次校验支撑块；若两步之间发生并发 `add(forgets)` 或 `add(updates)`，已被封存或取代的旧灵感仍会被核销投递。

`v0.4.3` 与 `Mind-Runtime v0.3.3` 完成双仓端到端原子闭锁：

1. **`MR-Mem` 原子复核（`inspiration_trigger.py` + `service.py` + `tenant_pool.py`）**：
   - 扩展 `SQLiteInspirationStore.consume_for_wake(..., store=..., as_of=..., span_timestamps=..., verify_only=False)`：在 `BEGIN IMMEDIATE` 写事务内将 `RESERVED` 翻转为 `CONSUMED`（或 `verify_only=True` 投递前预检）之前，强制对目标素材关联的全部 `support_sb_ids` 执行 `_is_sb_live_canonical`（`H1`）二次复核。
   - 若支撑块已失活、被封存或已被活跃 `updated_by` 后继取代，事务内原子将该素材状态翻转为 `'INVALIDATED_BY_SUPPORT'`（绝不转 `CONSUMED`），并返回明确拒绝载荷：`{"consumed": False, "invalidated_by_support": True, "reason": "support_sb_invalidated", "material_id": ...}`。
2. **`Mind-Runtime v0.3.3` 投递闸门联动（`mr_mem_core.py` + `truespan_inspiration.py` + `runtime_adapter.py` + `truespan_inline_adapter.py`）**：
   - 主动唤醒路径（`runtime_adapter.py` `_verify_inspiration_before_delivery`）在 `guard_proactive_prose` 放行外发前实时调用 `verify_for_delivery`（`verify_only=True`），一旦返回 `consumed=False` 或 `invalidated_by_support=True`，100% 中止外发（`disposition="REJECT"`, `would_send=None`, `reason_codes=("inspiration_invalidated_by_support", ...)`）；正常通过时保持 `RESERVED` 直至发送完成由 `COMMIT` 核销、`ABORT` 释放回 `PENDING`。
   - `pre_turn` 捎带路径（`truespan_inline_adapter.py`）同步校验有效灵感载荷，失活时自动剔除 `[INSPIRATION_CANDIDATE` 块，避免过期灵感进入提示词。

### 1.3 模式 A 内联提案可观测性与一代/二代文档澄清

- 在 `body_proposal.py`、`service.py`、`tenant_pool.py` 及 `GET /health` 响应的 `telemetry.inline_proposal` 中新增结构化计数：
  - `admitted_fast_path`、`admitted_auto_repair`、`fallback_total`、`fast_path_rate`；
  - `by_reason` 规范分类计数：`no_inline_proposal`、`invalid_proposal_schema`、`noop_forbidden_commit_violation`、`contract_bijection_violation`（以及细化降级原因如 `unknown_anchor`）。
- 在 `Mind-Runtime/ARCHITECTURE.md` 与 `Mind-Runtime/docs/mr-mem-core.md` 显式区分：旧版 `temporary Thread -> accepted LCE Baseline` 投影删除替换窗口仅属于一代遗留 `lce_projection.py` 路径；二代 `truespan_v41` 采用持久化 `spans + semantic_blocks` 加只读隔离 `stretches` 派生表，不存在 `Thread` 删除替换窗口。

---

## 二、实验一：`Path A / Path B` 并发锁争用与投递竞态压测（`v0.4.2` vs. `v0.4.3`）

**复现脚本**：`scripts/eval_v043_exp1_concurrency_stress.py`  
**测试环境**：基于封存 `SLQ-60` 构成的 `1,061` 块 / `18,898` 切片 SQLite WAL 库副本（预埋 10 对跨会话 `Stretch + SURFACE2_ANALOGY` 链接，5 项 SQL 不变量初始全 `0`）。在后台线程连续执行 `sleep(discover_inspirations=True, inspiration_mode="daydream")`（涵盖模拟固定延迟 `800 ms × 10` 轮与真实云端 `gemini-4-hydrogen-low × 3` 轮）期间，前台 8 并发工作线程压入 `200` 次 `search()` 与 `40` 次 `add()`（`20` 次 `updates` + `20` 次 `forgets`）；另执行 `100` 次独立 `reserve_next -> add(forgets) -> consume_for_wake` 封存竞态拦截压测。

### 2.1 并发锁争用压测（拆锁前 `v0.4.2` vs. 三锁拆分后 `v0.4.3` 同机对比）

| 压测场景与版本 | 总耗时 | 后台睡眠轮数 / LLM 调用延迟 | `search()` 延迟 `P50 / P95 / P99 / Max` (ms) | `add()` 延迟 `P50 / P95 / P99 / Max` (ms) | 报错 / `db locked` | 5 项 SQL 不变量 |
| :- | -: | :- | -: | -: | -: | :-: |
| `sim_800ms_x10` — **`v0.4.2` 拆锁前** | `687.6 s` | `10` 轮 / `P50 = 800.6 ms` | `20,919.8 / 36,984.1 / 41,519.5 / 45,169.3` | `28,100.5 / 38,052.4 / 40,936.6 / 40,936.6` | `0 / 0` | 全 `0` |
| `sim_800ms_x10` — **`v0.4.3` 拆锁后** | **`84.8 s` (`-87.7%`)** | `10` 轮 / `P50 = 800.5 ms` | **`1,174.0 / 3,483.6 / 4,092.9 / 4,608.1`** | **`3,205.9 / 7,330.9 / 7,746.3 / 7,746.3`** | **`0 / 0`** | **全 `0`** |
| `sim_800ms_x10` 改善幅度 | **8.1× 提速** | 相同 `800 ms × 10` 负载 | **`P50 -94.4%` (`17.8×`) / `P95 -90.6%` (`10.6×`)** | **`P50 -88.6%` (`8.8×`) / `P95 -80.7%`** | 零退化 | 零退化 |
| `real_cloud_llm` — **`v0.4.2` 拆锁前** | `406.6 s` | `3` 轮 / `P50 = 7,063.6 ms, Max = 7,332.8 ms` | `10,835.6 / 25,843.0 / 28,022.6 / 32,747.4` | `14,875.3 / 28,676.4 / 30,701.8 / 30,701.8` | `0 / 0` | 全 `0` |
| `real_cloud_llm` — **`v0.4.3` 拆锁后** | **`55.0 s` (`-86.5%`)** | `3` 轮 / `P50 = 6,892.8 ms, Max = 11,121.8 ms` | **`867.6 / 2,539.5 / 5,240.5 / 5,590.6`** | **`2,709.5 / 5,987.6 / 7,058.7 / 7,058.7`** | **`0 / 0`** | **全 `0`** |
| `real_cloud_llm` 改善幅度 | **7.4× 提速** | `v0.4.3` 云端峰值达 `11.1 s` 仍未阻塞前台 | **`P50 -92.0%` (`12.5×`) / `P95 -90.2%` (`10.2×`)** | **`P50 -81.8%` (`5.5×`) / `P95 -79.1%`** | 零退化 | 零退化 |

> 注：在真实云端 `real_cloud_llm` 臂中，`v0.4.3` 后台单次 Gemini 核验网络峰值达 `11,121.8 ms`，而前台 200 次并发 `search()` 最大延迟仅 `5,590.6 ms`（低于单次后台云端等待时长一半），直接证实后台 LLM 网络 I/O 已完全移出 `_state_lock` 临界区；残余 `~868–1,174 ms` 队列尾延迟仅源于 8 并发线程在同一 Python 进程内共享 `_state_lock` 与 GIL 执行本地 CPU 检索及 40 次增量写事务。

### 2.2 `reserve_next -> add(forgets) -> consume_for_wake` 封存竞态拦截压测（`100` 次）

| 版本 | 压测次数 | 原子翻转 `INVALIDATED_BY_SUPPORT` | 过期灵感误核销泄漏（`CONSUMED`） | 异常数 | 5 项 SQL 不变量 |
| :- | -: | -: | -: | -: | :-: |
| `MR-Mem v0.4.2`（修复前） | `100` | `0 / 100` (`0.0%`) | `100 / 100` (`100.0%`) | `0` | 全 `0` |
| **`MR-Mem v0.4.3`（原子闭锁后）** | `100` | **`100 / 100` (`100.0%`)** | **`0 / 100` (`0.0%`)** | **`0`** | **全 `0`** |

---

## 三、实验二：`SLQ-60` 编译层跨运行结构稳定性与方差分解

**复现脚本**：`scripts/eval_v043_exp2_slq60_compile_variance.py`  
**实验设计**：在完全相同的 `SLQ-60` 原始语料（`125` 场会话、`18,898` 确定性切片、`68` 个冷启动编译窗）上，使用生产编译器 `gemini-4-hydrogen-low` 新跑 **2 次独立全库冷启动编译（`temperature = 0.0`）**（与既有封存冷启动库共同构成 `K = 3` 次独立 `T = 0.0` 样本：`sealed_t0_0`、`fresh_t0_1`、`fresh_t0_2`）以及 **1 次 `temperature = 0.2` 微扰全库编译（`perturb_t02`）**，共 4 套隔离 SQLite WAL 库（均落在临时评测目录，零触碰封存生产基准库）。为保证四臂严格同口径，全部 4 套库均走完全相同的“68 窗单窗冷启动编译 -> `close_orphan_assistant_evidence` -> `TrueSpanStore.ingest_window` -> SQLite WAL 持久化”链路（不含历史 Gate-2 跨窗后补边）；同时单独在完整封存生产库（含 Gate-2 跨窗后补边，`N = 1,061`）上核验 Hard Red Line #2 比特级零漂移。

### 3.1 封存基准库比特级零漂移核验（Hard Red Line #2）

| 版本 | 活跃块数 | `SpRec` | `FullQ` | `Reg41` | `MeanTok` | `MedTok` | 墓碑/NOOP 泄漏 | 60 题逐题比特一致率 |
| :- | -: | -: | -: | -: | -: | -: | -: | -: |
| `MR-Mem v0.4.2`（封存 `N=1,061`） | 1,059 | `0.7480` (`74.80%`) | `30 / 60` | `0` | `30,061.05` | `21,145.5` | `0 / 0` | 基线 |
| `MR-Mem v0.4.3`（封存 `N=1,061`） | 1,059 | `0.7480` (`74.80%`) | `30 / 60` | `0` | `30,061.05` | `21,145.5` | `0 / 0` | **`60 / 60` (`100.0%`，`rec` 与 `toks` 全等)** |

### 3.2 四套独立冷启动 SQLite 库汇总指标

| 编译运行 | 温度 `T` | 编译总尝试（68 窗） | 活跃 `SB` 数 | `spans/SB` 均值 | `forgets` 封存切片 | `NOOP` 切片 | `standing` 切片 | `updates` 取代切片 | 5 项 SQL 不变量 | `SLQ-60 SpRec` | `FullQ` | `MeanTok / MedTok` |
| :- | -: | -: | -: | -: | -: | -: | -: | -: | :-: | -: | -: | -: |
| `sealed_t0_0`（历史封存冷启动） | `0.0` | 封存基准 | `1,059` | `9.154` | `149` | `1,772` | `1,090` | `1,610` | 全 `0` | `71.00%` | `26/60` | `24,109 / 17,532` |
| `fresh_t0_1`（独立冷启动 #1） | `0.0` | `91` | `967` | `8.544` | `0` | `1,825` | `426` | `729` | 全 `0` | `63.52%` | `24/60` | `18,988 / 12,916` |
| `fresh_t0_2`（独立冷启动 #2） | `0.0` | `101` | `975` | `8.640` | `0` | `1,720` | `472` | `660` | 全 `0` | `68.11%` | `26/60` | `20,652 / 13,708` |
| `perturb_t02`（温度微扰） | `0.2` | `98` | `1,035` | `8.451` | `0` | `1,522` | `453` | `657` | 全 `0` | `65.97%` | `25/60` | `20,603 / 14,643` |

### 3.3 跨编译稳定性与方差分解统计

| 维度与指标 | `K = 3`（`T = 0.0` 全组，3 对） | 同日同模型 `fresh_t0_1 vs fresh_t0_2`（`T = 0.0`） | `T = 0.0 vs T = 0.2`（3 对） |
| :- | :- | :- | :- |
| **(a) `Span` 规范身份成对 Jaccard** | **`1.0000`**（min `1.0000`） | **`1.0000`** | **`1.0000`**（min `1.0000`） |
| **(b) 活跃 `SB` 总数（`Mean ± SD` / 极差）** | `1,000.3 ± 51.0`（极差 `92`） | `967` vs `975`（`Δ = 8`） | `perturb_t02 = 1,035` |
| **(b) `Span` 同块共绑 ARI** | **`0.8027 ± 0.0309`**（`0.7825–0.8383`） | **`0.8383`** | **`0.8133 ± 0.0324`**（`0.7761–0.8351`） |
| **(b) `Span` 同块共绑严格对级 Jaccard** | `0.3550 ± 0.0620`（`0.3179–0.4266`） | `0.4266` | `0.3915 ± 0.0570`（`0.3266–0.4336`） |
| **(c) `NOOP` 分流切片集 F1** | `0.6756`（`0.6344–0.7554`） | **`0.7554`** | `0.6739`（`0.6060–0.7316`） |
| **(c) `updates` 被取代切片集 F1** | `0.3869`（`0.3339–0.4737`） | `0.4737` | `0.3821`（`0.3158–0.4237`） |
| **(c) `standing=True` 覆盖切片集 F1** | `0.2928`（`0.2296–0.3786`） | `0.3786` | `0.3448`（`0.2061–0.4414`） |
| **(c) `forgets` 封存切片集 F1** | `0.3333`（同日 `1.0000`，跨历史 `0.0000`） | `1.0000`（均 `0` 封存） | `0.6667` |
| **(d) 下游 `SLQ-60 SpRec`（`Mean ± SD` / 极差）** | `67.54% ± 3.77 pp`（`63.52%–71.00%`，极差 `7.48 pp`） | `63.52%` vs `68.11%`（`Δ = 4.59 pp`） | `perturb_t02 = 65.97%`（落于 `T=0.0` 包络内） |
| **(d) 下游 `FullQ`（`Mean ± SD` / 极差）** | `25.33 ± 1.15 / 60`（`24–26`，极差 `2`） | `24` vs `26` | `25 / 60` |
| **(d) 下游 `MeanTok / MedTok`** | `21,250 ± 2,613` / `14,718 ± 2,468` | `18,988 / 20,652` | `20,603 / 14,643` |
| **(d) 逐题 `SpRec` 配对相关系数（Pearson `r` / Spearman `ρ`）** | `r = 0.6942 ± 0.0391` / `ρ = 0.7388 ± 0.0654` | `r = 0.6728` / `ρ = 0.7104` | `r = 0.7233 ± 0.1336` / `ρ = 0.7448 ± 0.1128` |

### 3.4 关键实证结论与工程定界

1. **确定性切分与宏聚类稳定，微切分与二元标签存真实编译方差**：全部 4 套库 `Span` 规范身份 Jaccard 恒为 `1.0000`、5 项 SQL 不变量恒为 `0`，同块共绑 ARI 达 `0.80–0.84`（宏观主题簇高度稳定）；但相邻切片的微切分边界（严格对级 Jaccard `0.32–0.43`）与 `standing / updates` 标注即使在 `T = 0.0` 下仍存在不可忽略的云端推理非确定性方差。
2. **云端 `T = 0.0` 非确定性已覆盖 `ΔT = 0.2` 微扰**：`perturb_t02`（`SpRec = 65.97%`, `FullQ = 25/60`, `ARI = 0.8133`）严格落在 `K = 3 (T = 0.0)` 的实测包络（`63.52%–71.00%`, `24–26/60`）内部，表明在长窗编译任务中，小幅温度微扰并非主要方差来源。
3. **评测方法学印证**：独立冷启动编译自带 `SD = 3.77 pp`（同日同模型 `Δ = 4.59 pp`）的下游 `SpRec` 方差，直接印证所有检索层消融与回归门禁**必须在冻结的同一套编译 SQLite 库上执行**（单次跨编译 `±3–4 pp` 波动不足以裁定检索改动优劣）；同时 `sealed_t0_0`（纯冷启动 `71.00%`, `26/60`）与完整封存库（含 Gate-2 跨窗边与标签 `74.80%`, `30/60`）的差值定量印证跨窗后置对账贡献 `+3.80 pp SpRec` 与 `+4 FullQ`。

---

## 四、实验三：模式 A（宿主内联提案）vs. 模式 B（全托管微窗编译）规范等价性与委婉隐式改口持久化联合审计

**开源夹具**：`tests/fixtures/truespan_v043_mode_ab_48turns.json`（零隐私合成语料）  
**复现脚本**：`scripts/eval_v043_exp3_mode_ab_equivalence.py`  
**实验设计**：在 18 轮公共基线（`36` 个先验 `SB`）之上，使用真实 `gemini-4-hydrogen-low` 在相同 **48 轮多会话状态演化语料**上头对头运行 **模式 A（Body 内联 `<mr_mem_proposal>` + `admit_or_fallback`）** 与 **模式 B（全托管微窗编译器，无内联提案）**。48 轮包含 4 类精确标注事件：
1. 显式动词状态更新 `12` 处（`12/12` 命中 `_NOOP_FORBIDDEN_COMMIT_RE`）；
2. **委婉隐式改口 `12` 处（`0/12` 命中 `_NOOP_FORBIDDEN_COMMIT_RE`**，如“上周定的周四上线太赶了，挪到下周二稳妥些”“那家馆子最近太咸，往后改去隔壁粤菜吧”）；
3. 单主体未决矛盾 `6` 处与显式/隐式遗忘 `6` 处（显式 `3` + 隐式 `3`）；
4. 纯例行绿灯巡检/寒暄 `12` 处（`NOOP`）。

在每次状态变化后的第 `+1`、`+3`、`+6` 轮执行被动读出探针（共 `108` 次探针），并在第 48 轮后追加 `6` 轮跟进重申轮（`F01..F06`），同时运行一组**受控 Guardrail-1 盲区注入对照实验**（人为强制模拟上游 Body 将 6 条委婉隐式改口误标为 `{"action": "noop"}`）以精确量化“一旦漏进 `NOOP` 后的旧状态存活轮数与跟进自愈率”。

### 4.1 模式 A vs. 模式 B 头对头实测指标

| 指标项 | 模式 A（Body 内联提案 + `admit_or_fallback`） | 模式 B（全托管微窗编译） |
| :- | -: | -: |
| 终态活跃 `SB` 数 / 总 `SB` 数（`v0.4.3` -> `v0.4.4` 复跑） | `65 / 77` -> `63 / 75` | `65 / 77` -> `65 / 77` |
| 活跃 `SB` 粒度（`mean spans/SB`，`v0.4.4`） | `1.524` | `1.538` |
| 显式更新提交召回率 / `updates` 边召回率 | **`100.0%` (`12/12`) / `100.0%` (`12/12`)** | **`100.0%` (`12/12`) / `100.0%` (`12/12`)** |
| 显式更新 `+1/+3/+6` 下游探针通过率 | **`100.0%` (`36/36`)** | **`100.0%` (`36/36`)** |
| **委婉隐式改口召回率 vs. 漏判 `NOOP` 率** | **`100.0%` (`12/12`) vs. `0.0%` (`0/12`)** | **`100.0%` (`12/12`) vs. `0.0%` (`0/12`)** |
| **委婉隐式改口 `+1 / +3 / +6` 探针通过率** | **`100.0% / 100.0% / 100.0%`** | **`100.0% / 100.0% / 100.0%`** |
| 单主体未决矛盾双活保留率 / `contradicts` 边 | **`100.0%` (`18/18`) / `6/6`** | **`100.0%` (`18/18`) / `6/6`** |
| 显式/隐式 `forgets` 目标物理封存率（`is_sealed=1`） | **`3/3` 显式 + `3/3` 隐式 (`100.0%`)** | **`3/3` 显式 + `3/3` 隐式 (`100.0%`)** |
| 终态 6 主题 `forgets` 零原话泄漏复核 | **`6/6` (`100.0%`，`0` 封存切片回流)** | **`6/6` (`100.0%`，`0` 封存切片回流)** |
| **中间态 `+1/+3/+6` 遗忘探针零关键词出现率（`v0.4.3` -> `v0.4.4`）** | `55.56%` (`10/18`) -> **`100.0%` (`18/18`)** | `55.56%` (`10/18`) -> **`100.0%` (`18/18`)** |
| 全部 108 次下游探针总通过率（`v0.4.3` -> `v0.4.4`） | `92.59%` -> **`100.0%` (`108/108`)** | `92.59%` -> **`100.0%` (`108/108`)** |
| 例行巡检/寒暄 `NOOP` 路由精确率 | **`100.0%` (`12/12`)** | **`100.0%` (`12/12`)** |
| **模式 A vs. 模式 B 下游探针逐题一致率（108 次）** | **`108 / 108` (`100.0%`)** | 基线 |
| Body 响应 `<mr_mem_proposal>` 标签剥离零泄漏 | **`0` 泄漏 (`0/48`)** | N/A |
| **`fast_path` 命中率 / 降级回退数（含 6 轮跟进，共 54 次 `add`）** | **`96.3%` (`52/54`) / `2` 次（原因均为 `unknown_anchor`）** | `0.0%`（`54/54` 全走 `no_inline_proposal`） |
| Guardrail-1 拦截降级率（`noop_forbidden_commit_violation`） | `0.0%`（`0/54`） | `0.0%`（`0/54`） |
| **额外独立编译 LLM 调用次数与节省比例** | **`2` 次 vs. `54` 次（节省 `96.3%`）** | `54` 次 |
| 5 项 SQL 不变量 | 全 `0` | 全 `0` |

### 4.2 委婉隐式改口误判 `NOOP` 的受控持久化与自愈审计

由于真实 `gemini-4-hydrogen-low` 在 12 条无硬动词委婉改口上均未漏判（自然 `NOOP` 漏判率为 `0/12`），为严格量化 §6.1 所声明的“一旦上游把不含 `_NOOP_FORBIDDEN_COMMIT_RE` 硬动词的委婉改口误标为 `NOOP` 后的错误持久性”，实验三在 6 个代表性委婉主题（`T02`、`T07`、`T10`、`T15`、`T26`、`T45`）上注入模拟误判 `{"action": "noop"}`：

| 受控盲区指标 | 实测值 | 机制解释 |
| :- | -: | :- |
| Guardrail-1 正则绕过率（无硬动词委婉改口误标 `NOOP` 时） | **`100.0%` (`6/6`)** | `_NOOP_FORBIDDEN_COMMIT_RE` 仅拦截显式强动词，无硬动词委婉句按契约接受为 `NOOP` 而不触发回退 |
| 旧状态错误存活率（`+1 / +3 / +6` 轮） | **`100.0% / 100.0% / 100.0%`** | 无后续触发时，漏判委婉改口不会自动自愈，旧状态持续存活直至下一次相关对话 |
| 跟进重申前平均错误存活轮数 | **`6.0` 轮（满观测窗）** | 与 `CONFIG_GUIDE_V41.md` §6.1 边界契约定量一致 |
| 追加 1 轮自然跟进/重申后的自愈率（`F01..F06`） | **`100.0%` (`6/6`)** | 后续自然重申触发 `updates` 边并立即完成前向折叠覆盖旧状态 |

### 4.3 共置切片中间态回流根因与 `v0.4.4` 读出期局部遮罩收口

在 48 轮夹具的 18 轮公共基线中，第 16–18 条基线轮将两两成对的临时备忘（如 `N31` 与 `N32`、`N33` 与 `N34`、`N35` 翠竹苑东区与 `N36` 疾风计划）写入了同一轮用户原话或紧邻助手确认切片（`M31.1`、`M33.1`、`M35.1`、`M36.1`）。在 `v0.4.3` 中，由于 `TrueSpanStore._recompute_sealed_spans()` 保留仍被活跃兄弟块（`N32` / `N34` / `N36`）绑定的共享切片为 `is_sealed = 0`，当只遗忘首个实体而尚未遗忘第二个实体时，`+1/+3/+6` 中间态探针可从共享切片中检出已遗忘实体词（`10/18`, `55.56%`）。

`MR-Mem v0.4.4` 在不触碰 `segmenter.py` 切分边界（`Span` 身份 Jaccard 恒为 `1.0000`）且不改写底层原文存储的前提下，于读出组装层新增 `src/mr_mem_aml/truespan/colocated_redaction.py`：仅当库内存在已归档的 `forgets` 目标块，且某条未封存切片（`is_sealed == 0`）被活跃兄弟块绑定并与该被遗忘目标共享切片或紧邻同会话轮次时，提取仅属于被遗忘目标（且按字符区间与 ASCII 词边界保护排除全部活跃兄弟块 `text / facets` 内容）的特异短语，在读出副本中局部替换为 `[REDACTED]`。重跑实验三（聚合产物见 `docs/eval_artifacts/v044_exp3_mode_ab_equivalence_aggregate.json`）实测：
- 模式 A 与模式 B 的中间态 `+1/+3/+6` 遗忘探针零关键词出现率均由 `55.56% (10/18)` 提升至 **`100.0% (18/18)`**，全部 `108` 次探针总通过率达 **`100.0% (108/108)`**，两模式逐题一致率维持 **`100.0% (108/108)`**；
- 活跃兄弟实体（如 `debug-old.qingchuan.invalid`、`legacy_check_rule`、`疾风计划` 以及超串边界测试 `api_v1` vs. `api_v10`）均保持 100% 完整可读无误伤；
- 在封存 `SLQ-60`（`N = 1,061`）上实测 `v0.4.4` 相对 `v0.4.2` 维持 **60/60 题逐题比特级零漂移**（`SpRec = 0.7480`, `FullQ = 30/60`, `Reg41 = 0`, `MeanTok = 30,061.05`）。

---

## 五、质量门禁、双仓发版、飞牛 NAS 现网遥测与云端归档锚点

### 5.1 双仓发版与 CI 核验锚点

- **`MR-Mem v0.4.3`**：`main == dev == d54979f799a61954e62111fb3eccdee3169b609c`，Release `https://github.com/Jasonatafricanow/MR-Mem/releases/tag/v0.4.3`，远端 6/6 CI（`quality #49635480371`、`privacy #49635480624`、`Publish to MCP Registry #49635479265` 及 `dev` 轨道）全绿；`MR-Mem v0.4.4` 在此基础上合入 `colocated_redaction.py` 局部遮罩与专项单测（`tests/test_truespan_v044_colocated_redaction.py`），本地全量 `pytest` 0 失败、`ruff` 0 告警、`smoke_offline` 通过、`sdk/js` `5/5` 通过、`gitleaks --all` 零泄漏、`LCE_FROZEN.md` / `segmenter.py` / `CONFIG_GUIDE_V41.md` §5.2 保持 `0 diff`、`SLQ-60` `60/60` 比特级零漂移。
- **`Mind-Runtime v0.3.3`**：`main == 201ab9d0ed0b8ab3085e5b7ec21a7a894863c856`，Release `https://github.com/Jasonatafricanow/Mind-Runtime/releases/tag/v0.3.3`，本地 `pytest` `3,588 passed, 0 failed`（配对 `mrmem-core` `54 passed`），`check_ruff_baseline.py` / `check_mypy_baseline.py` 通过，`MR_HOT_START_SOURCE_CURATION_FROZEN_INVARIANT.md` 0 diff；远端 7/7 CI（`quality #49635999189`、`semantic-delta-host #49635999187`、`historical-tools #49635999300` 及 `v0.3.3` 标签轨道）全绿，随后将 `quality.yml` 锁版本同步升级至 `MR-Mem v0.4.4`。

### 5.2 飞牛 NAS（`trim-012b`）现网聚合遥测快照（脱敏纯计数，2026-12-15）

以下为飞牛 NAS 现网升级 `v0.4.3` 后运行约 1 小时的脱敏聚合计数快照（升级 `v0.4.4` 前采集；不含任何对话原文或实体；`:8881` 保持 `MR_TRUESPAN_INSPIRATION_ENABLED` 未开启原状）：

| 服务与镜像锚点 | 健康 / 活跃块 / 总切片 | 5 项 SQL 不变量 / 审计链 | `telemetry.inline_proposal` 实测聚合 | `decision` (`uncertain` / `gemini-decision-1`) | 派生表行数（`stretches / links / insp / rejected`） |
| :- | :- | :- | :- | :- | :- |
| `:8882` `mrmem-truespan-v41` (`mrmem-truespan:v0.4.3` `82b426a60e97` -> 滚动至 `v0.4.4`) | `healthy=true` / `1,622` 活跃块 / `30,879` 切片 | 全 `0` / `entries=1,123, chain_ok=true` | `fast_path = 825`, `auto_repair = 0`, `fallback = 43`（**命中率 `95.05%`**；`state_mutation_guard=23`, `user_cov=7`, `unknown_span=5`, `no_prop=4`, `noop_guard=3`, `rolled_frontier=1`） | `req=7, trig=5, short=0, abstain=1, pruned=35, fail=0, timeout=0, tok=21,209` | `137 / 0 / 10 (PENDING=10) / 12` |
| `:8883` `mrmem-xiyue` (`mrmem-truespan:v0.4.3` `82b426a60e97` -> 滚动至 `v0.4.4`) | `healthy=true` / `3,126` 活跃块 / `46,453` 切片 | 全 `0` / `entries=643, chain_ok=true` | `fast_path = 0`, `fallback = 9`（`no_inline_proposal = 9`，全托管侧车路径） | `req=5, trig=3, short=0, abstain=1, pruned=59, fail=0, timeout=0, tok=17,447` | `2,048 / 0 / 4 (PENDING=4) / 13` |
| `:8881` `mind-runtime` (`mind-runtime:v0.3.3` `529a0c9b1799`) | `status=ok`, `body_semantic_ir=true`, `memory_mode=http` | `pending_memory_sync_count=0` | `MR_TRUESPAN_INSPIRATION_ENABLED=unset (off)` | 旁路 `:8880 / :8790 / xiyue-pi` 全部健康在线 | N/A |

### 5.3 Google Drive `LCE-LongBench`（`1ZCOkfrkB3eqFucG0LXzbmjkMMCNuC4bn`）权威文档矩阵

- 本审计报告（Google Doc 无分页版）：`1l1zaxffA0NdfqgmxUXl4qQHZMYEJQkAe9taOR5ecIJs`（同步保留原始 Markdown `_RAW.md`：`1v3Q7msIagoYIyp2D5jCoMG5GyGr2EYJe`）
- 滚动 `DEVLOG.md`（Google Doc）：`1-maUODBPkClYftHb3NoZCRRshoy3MObsOSHcLJIqp0Y`（同步保留原始 Markdown：`1UUjOtkp1Eadcv9xrZ0c81knD4H6lKIWp`）
- 生产配置规范 `CONFIG_GUIDE_V41.md`（原位权威版 Google Doc）：`1_EsrhpD-0zjRpeI8MObkkmJ3ajWBsTCh8i8kh6s_kys`（此前临时冗余副本 `16uG6QBLeHXv7PBc3c7iywThqU6gWe0WeCR670ZcpOe0` 已移入回收站清理）
