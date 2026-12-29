# MR-Mem 机制完成度审计与修复日志（2026-12-28）

> **状态**：`GEN1_RETIRED_AND_STEP3_MECHANISM_REFACTORED (8e048af -18.8k src LOC + Step 3 Frontier/Tombstone/Self-Forget Refactor; Ready for Fresh 5-Store Dual-Ruler 2P 122Q Gate)`
> **基准快照**：起点 `main @ fac3dae` → `14e98d9` (`P5.1`) → `51c4721` (`Tier 1`) → `a17f762` (`Tier 1.1`) → `8e048af` (`Gen-1 退役 -18.8k src LOC`) → Step 3 机制重构（基准宪章：[LCE_FROZEN.md](LCE_FROZEN.md) + [LCE_DESIGN.md](LCE_DESIGN.md) v9）
> **核心铁律**：
> 1. **极端克制 / 奥卡姆剃刀**：拒绝用正则猜意图、拒绝用魔法阈值和特判补丁糊墙（禁止“裱糊匠式迭代”）。
> 2. **先核机制完成度，再查错因，最后定修法**：一切修复必须对齐冻结机制本身，同时做代码减法。
> 3. **合规红线**：严格遵守 [SECURITY.md](../SECURITY.md)，本文档仅记录仓库相对路径、Commit SHA、公开基准聚合统计、库结构遥测与机制诊断，不收录任何原始语料、题干正文、私有本地路径或凭据。

---

## 1. 审计起点：代码膨胀与同尺能力倒退总览

在统一 122 题主实验室标尺（`BEAM-100K` 60 题 + `PM2-32K` 62 题；同一答题与裁判模型 `gemini-4-hydrogen-low`、`decision=off`）下，对照代码体量与真实端到端能力，系统出现了严重的**“体量暴涨、单测全绿、核心能力大幅倒退”**背离：

| 里程碑 / 锚点 | `src/mr_mem_aml/` 规模 | `BEAM-100K` (`n=60`) | `PM2-32K` (`n=62`) | `ALL 122Q` | BEAM / PM2 均读出字符 | 说明 |
|---|---:|---:|---:|---:|---:|---|
| `v0.1-aml2026` (`99a2645`) | 14 文件，**9,340 LOC** | **58.58** (2P) | **62.90** (2P) | **60.78** | 91,452 / 53,444 | 早期冻结基线（384d `bge-small-en-v1.5`） |
| `v0.1.0-gen1` (`Arm 10b`, 12-08) | 18 文件，**19,041 LOC** | **60.64** (2P) | **65.32** (2P) | **63.02** | 31,379 / 18,018 | 第一代封板基线（`elastic` 有向弹性 + 段完整投影） |
| `v0.3.0-truespan-v41.1` (12-12) | 27 文件，**28,088 LOC** | — | — | — | — | Gen-2 中文 SLQ-60 达到 `82.76%`（含 `FastLibraryBuilder` + 助手孤儿闭合） |
| `v0.4.4` (Dec16 Phase 2, `qwen37`) | — | **52.17** (2P) | 42.74 (2P) | 47.38 | 27,574 / — | 12-16 未入 DEVLOG 的 244/244 实测基线 |
| **`main @ fac3dae` (默认 Base)** | **42 文件，53,175 LOC** | **41.07** (1P) | **53.23** (1P) | **47.25** | **11,320 / 4,712** | 当前默认主线（全量 `pytest` 绿、5 条反熵棘轮绿，但 122Q 崩塌） |
| `main @ fac3dae` (Arm D 全开开关) | 同上（无重编） | **49.54** (1P) | — | — | 14,805 / 4,836 | 全开 4 开关且炸穿 OOD 门禁，仍距 `v0.1` 差 `-9.04` 分、距 `v0.1.0-gen1` 差 `-11.10` 分 |

**结论前置**：仅靠还原开关或微调正则/阈值，无法弥合 `-9` 至 `-19` 分的能力鸿沟；病根在于 **`main @ fac3dae` 对冻结核心机制的完成度严重残缺，甚至在若干关键点上与冻结设计南辕北辙**。

---

## 2. 核心机制完成度审计矩阵（`M1`–`M6`）

以 [LCE_FROZEN.md](LCE_FROZEN.md)（§1–§5）和 [LCE_DESIGN.md](LCE_DESIGN.md)（§1–§5）为唯一标尺，逐项核查 `main @ fac3dae` 的源码接线与 5 个真实编译落盘库（`beam100k:2/3/5` + `pm232k:656/689`）的物理遥测：

| ID | 冻结核心机制 | 规范出处 | 当前完成度 | 判定 | 核心缺口一句话定位 |
|---|---|---|---:|---|---|
| **M1** | **双向精准索引 & 以人为主、助手从属但不失明** | `LCE_FROZEN` §1, §5；`LCE_DESIGN` §5.5 | **~45%** | `BROKEN` | D1 扔掉 `71.2%` 助手原文字符（`86.5%` 助手代码块），D2 `primary_sp_mask` 又永久屏蔽历史未绑定助手切片，两头夹死导致全库 59% 原文失明 |
| **M2** | **Line 跨会话连线与演进图（`after`/`updates`/`contradicts`）** | `LCE_FROZEN` §2；`LCE_DESIGN` §4.2–4.4.1 | **~15%** | `SEVERELY_FRACTURED` | 实盘 `40%–76%` SB 为 0 边孤岛，每 100K 库跨会话 `after` 仅 `0–2` 条、`updates` 仅 `0–1` 条；跨窗补边管线被删、唤醒只扫前 6 句、读出侧再切跨会话展开 |
| **M3** | **段（Stretch）收口与局部投影** | `LCE_FROZEN` §2, §5；`KERNEL_REALIGN` §3.2 | **0%** | `DISCONNECTED` | 写了 `8,756` LOC 侧车，但主写入 `add()` 与主检索 `search()` 零接入；5 个实盘库 `stretches = 0`、`stretch_links = 0`，架构退化为扁平散点 SB |
| **M4** | **读出机制：减法 + 局部投影（非分数硬卡拒答、不砍细节原文）** | `LCE_FROZEN` §1, §5；`LCE_DESIGN` §5.2–5.5 | **~30%** | `INVERTED` | 违背 §5.4 把单尖峰 `Null-Z` 硬做成零 LLM 拒答阀；违背 §1/§5 自洽用 `raw_of_sb="hits"` 砍掉邻居原文；再用硬编码正则猜意图兜底 |
| **M5** | **双时间轴、隐藏晨昏线内部戳、遗忘物理隔离** | `LCE_FROZEN` §3, §4, §4.1 | **~80%** | `PARTIAL_OK` | 双时间轴、D4 去内部戳、遗忘物理封存（PM2 `ask_to_forget = 71.43`）基本成型；遗留 1 处粒度冲突：`forgets` 整块归档连坐多属性 `standing` |
| **M6** | **奥卡姆克制与无补丁工程纪律** | `LCE_DESIGN` §1, §5.2 | **FAIL** | `BLOATED` | `truespan/` 达 `32,767` LOC、`124` 条 `re.compile`（其中 `~65` 条为语义猜意图/硬纠偏补丁正则）、`9,686` LOC 主路径断联侧车 |

---

## 3. 逐项机制源码与落盘实证定位

### 3.1 `M1`：双向精准索引残缺 —— `71.2%` 助手原文写入悬空 + 检索永久失明

**设计要求**：
- [LCE_FROZEN.md](LCE_FROZEN.md) §1 & §5：原文是唯一权威，SB 写主干理解不抄细节；切 SB 与切原文块同步完成，向上命中原文直达 SB，向下由 SB 带出原文；助手话术从属、不抢占用户检索名额，但相关助手段落必须能挂在已选中的 SB 之下。
- [LCE_DESIGN.md](LCE_DESIGN.md) §5.5（11-09）：按结构读出时，选中 SB 下面，助手消息里被问题命中的段落照样挂出。
- [TRUESPAN_V411_SEALED_HANDOVER_AND_V42_EXPERIMENT_REPORT_20261212.md](TRUESPAN_V411_SEALED_HANDOVER_AND_V42_EXPERIMENT_REPORT_20261212.md) §2.2：`v4.0 → v4.1` 单靠修复 `69.4%` 助手实证切片悬空，即实现 `+9.27 pp`（`73.50% → 82.76%`）真跨越。

**当前代码断点**：
1. **写入侧主动丢弃助手实证**：
   - `acff3e1`（D1）在 [src/mr_mem_aml/truespan/contract.py](../src/mr_mem_aml/truespan/contract.py#L806) 直接停用了孤儿助手闭合参数（`del max_asst_bound_ratio, max_spans_per_sb, auto_close_orphan_evidence`）；
   - 同时 [src/mr_mem_aml/truespan/contract.py](../src/mr_mem_aml/truespan/contract.py#L1353-L1354) 提示词强压“不要把多段助手回复整条绑定”，仅要求 `>= 92%` 用户覆盖、对助手覆盖零下限；
   - `close_orphan_assistant_evidence` 目前只剩 `body_proposal.py:1249/1253`（inline fast-path）引用，在线编译主路径彻底不运行。
2. **检索侧永久屏蔽历史未绑定助手切片**：
   - `b3ce467`（D2）在 [src/mr_mem_aml/truespan/engine.py](../src/mr_mem_aml/truespan/engine.py#L1264-L1283) 构造 `pending_span_mask`（成熟库仅允许 `msg_idx > max_compiled_msg_by_sess` 的未编译热尾），并在 [src/mr_mem_aml/truespan/engine.py](../src/mr_mem_aml/truespan/engine.py#L2117-L2127) 用 `primary_sp_mask = eff_sp_mask * ((admitted_span_mask > 0) | (pending_span_mask > 0))` 过滤主检索空间。
   - **结果**：任何在编译窗内未被绑定进 SB 的助手切片，既不在 `admitted_span_mask`，也不在 `pending_span_mask`，且不在任何 SB 的 `bound_sidxs_per_sb`——**物理落盘在 `spans` 表里，但检索与读出永久不可见**。

**5 库实盘落盘证据（`main @ fac3dae`）**：

| 落盘库 | 用户切片绑定率（字符） | 助手切片绑定率（片数） | 助手未绑定字符占比 | 助手代码块未绑定数 |
|---|---:|---:|---:|---:|
| `beam100k:2` | `257/261` (`100.0%` 字符) | `257/925` (`27.8%`) | **`259,626 / 378,856` (`68.5%`)** | **`195 / 241` (`80.9%`)** |
| `beam100k:3` | `279/280` (`100.0%` 字符) | `265/953` (`27.8%`) | **`286,252 / 395,587` (`72.4%`)** | **`220 / 239` (`92.1%`)** |
| `beam100k:5` | `120/120` (`100.0%` 字符) | `226/891` (`25.4%`) | **`206,628 / 282,925` (`73.0%`)** | **`8 / 9` (`88.9%`)** |
| `pm232k:656` | `156/156` (`73.4%` 活跃字符) | `208/401` (`51.9%`) | `62,413 / 128,561` (`48.5%`) | `0 / 0` |
| `pm232k:689` | `169/169` (`48.7%` 活跃字符) | `252/415` (`60.7%`) | `48,459 / 124,259` (`39.0%`) | `0 / 0` |

**直接后果**：`BEAM:information_extraction` 从 `v0.1` 的 `93.06` 暴跌至 `52.78`（`-40.28` 分），且 4 臂检索开关全开一动不动（`52.78 → 52.78`）——被屏蔽在黑洞里的 `752,506` 字符助手内容根本不可能被任何检索开关捞出来。

---

### 3.2 `M2`：跨会话 Line 断链 —— `40%–76%` 孤岛点、跨会话边趋近于零

**设计要求**：
- [LCE_FROZEN.md](LCE_FROZEN.md) §2 & [LCE_DESIGN.md](LCE_DESIGN.md) §4.4.1：“session 不是 Line 的边界”；新 SB 先在向量空间找位置，再和历史相邻结构比对连线；`updates` / `contradicts` / `after` 构成事件与思想推进的图。

**当前代码断点**：
1. **历史唤醒盲区**：[src/mr_mem_aml/truespan/runtime_modes.py](../src/mr_mem_aml/truespan/runtime_modes.py#L316-L327) 中 `wakeup_historical_candidates` 仅取本窗前 **6** 条用户切片（`probe_texts = list(user_queries[:6])`）去唤醒历史 SB；对于几十轮的大窗口，第 7 轮之后的话题根本没有机会唤醒对应跨会话历史候选。
2. **唤醒期也受单主题 `Null-Z` 饱和影响**：[src/mr_mem_aml/truespan/runtime_modes.py](../src/mr_mem_aml/truespan/runtime_modes.py#L332-L380) 在 `blocks >= 24` 时对候选唤醒直接跑 `compute_whitened_null_z`（`wakeup_z_sig = 2.8`），单主题长库中位数偏高导致历史同类 SB 唤醒稀疏。
3. **`OPEN_FRONTIER` 严格按 session 隔离且缺冷启动跨窗补边**：[src/mr_mem_aml/truespan/runtime_modes.py](../src/mr_mem_aml/truespan/runtime_modes.py#L259) 限制 `b.session_id == current_session_id`；`1b34d3b` 脱水彻底删除了 `FastLibraryBuilder`（跨窗/同场切缝补边，当前代码库 `0 refs`）。
4. **`ACTIVE_STEPS` 仍存在 12-07 已定位的数值盲区**：历史候选只给剥离数值后的抽象句干（无短原话只读透视），导致跨窗细粒度 `updates` / `contradicts` 漏判。
5. **读出侧二次切断跨会话边**：`72514da` 在 [src/mr_mem_aml/truespan/engine.py](../src/mr_mem_aml/truespan/engine.py#L2734-L2759) 对成熟库禁止 `continued_by` 跨 session 自动展开，并对跨 session `after` 加严门槛（`max(2.75, eff_z_sig - 1.05)`）。

**5 库图拓扑实盘证据**：

| 落盘库 | 活跃 SB | 连通分量数 | 0 边孤岛 SB（占比） | 最大 5 分量规模 | `after` 总边（跨会话） | `updates` | `contradicts` | `facets` 非空 |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| `beam100k:2` | 107 | 72 | **`51` (`47.7%`)** | `[6, 5, 5, 4, 3]` | `33` (**`1`**) | **`0`** | `2` | **`0/107`** |
| `beam100k:3` | 106 | 68 | **`42` (`39.6%`)** | `[7, 3, 3, 3, 3]` | `33` (**`2`**) | **`1`** | `4` | **`0/106`** |
| `beam100k:5` | 98 | 61 | **`44` (`44.9%`)** | `[10, 6, 5, 5, 3]` | `29` (**`0`**) | **`1`** | `9` | **`0/98`** |
| `pm232k:656` | 70 | 58 | **`48` (`68.6%`)** | `[3, 3, 2, 2, 2]` | `14` (`0`) | **`0`** | `0` | **`0/70`** |
| `pm232k:689` | 72 | 63 | **`55` (`76.4%`)** | `[3, 2, 2, 2, 2]` | `10` (`0`) | **`0`** | `0` | **`0/72`** |

---

### 3.3 `M3`：段（Stretch）在主路径 `0%` 空转

**设计要求**：
- [LCE_FROZEN.md](LCE_FROZEN.md) §2：段是 Line 在话题自然截断处切出的一截；段摘要用于辅助检索和局部投影；编译至多 2 次调用（SB 一次、段一次）。
- [KERNEL_REALIGN_AND_READOUT_PARETO_1207.md](KERNEL_REALIGN_AND_READOUT_PARETO_1207.md) §3.2 #7：实证证伪“读出侧切段”，钉死“段是承载局部状态演进的最小完整投影单元”。

**当前代码断点与实盘证据**：
- 静态引用审计证明：`build_stretches_from_store`、`consolidate_sleep_stretches`、`SQLiteStretchStore`、`build_emergent_project_trees`、`BitemporalA4RRuntime`、`discover_sleep_inspirations` **100% 仅被 `sidecar_coordinator.py` / `sleep_protocol.py` 调用**，`service.py:add()`、`engine.py:retrieve_pure_mechanism()` 与默认 `service.py:search()` 引用数为 **`0`**。
- 12-26 脱水提交 `1b34d3b` 新增 [scripts/check_anti_entropy_ratchet.py](../scripts/check_anti_entropy_ratchet.py#L140-L185)，强制要求默认 `add()` + `search()` 期间 `sys.modules` 不得加载 `stretch` / `project_tree` / `sidecar_coordinator`（甚至测试探针查询是 `"按时间顺序总结网关巡检"`），从而倒逼 `overview_mode` 默认改为 `"off"`、把 `Stretch` 彻底逐出主链路。
- 实盘 5 库 SQLite 表行数：`stretches = 0`、`stretch_links = 0`、`rejected_stretch_pairs = 0`、`sb_facets = 0`（PM2 两库连 `stretches` 表均未创建）。
- **结果**：仓库里躺着 **9,686 LOC** 断联侧车代码（`stretch.py` 2,629 + `project_tree.py` 1,874 + `inspiration_trigger.py` 2,831 + `bitemporal_a4r.py` 930 + `sidecar_coordinator.py` 1,422），但主系统退化成了没有任何“段”概念的扁平散点检索。

---

### 3.4 `M4`：读出机制倒置 —— 违背 §5.4/§5.5 的单尖峰硬拒答与邻居原文裁剪

**设计要求**：
- [LCE_DESIGN.md](LCE_DESIGN.md) §5.4：**“向量余弦、通用重排都分不开‘答得上’和‘该拒答’：它们判断的是‘是不是同一件事’，不是‘这个具体事实在不在’。所以不用相关度分数逐题做门槛。”**
- [LCE_DESIGN.md](LCE_DESIGN.md) §5.5：**“探针：检索到 SB，读出时就直接带出它的原文，作为补充证据，对应关系交给答题模型自己理解。不再加别的判断。”**
- [LCE_FROZEN.md](LCE_FROZEN.md) §1 + §5：SB 不抄具体细节，细节靠原文挂在对应 SB 下面。

**当前代码断点（集中引入于 `b3ce467` 与 `1b34d3b`）**：
1. **单尖峰 `Null-Z` 被硬用作零 LLM 拒答分类器（直接违背 §5.4）**：
   - `b3ce467` 为通过合成单测 [tests/test_stage4_d2_d3_retrieval_readout.py](../tests/test_stage4_d2_d3_retrieval_readout.py#L387)（`test_local_nullz_ood_abstention_f1_ge_090_and_zero_small_store_cliff`），将 `allow_fallback_argmax` 改为 `False`，在 [src/mr_mem_aml/truespan/service.py](../src/mr_mem_aml/truespan/service.py#L3389-L3401) 强制空集 `abstained=True`（并一并清空 `standing_blocks`），同时在 [src/mr_mem_aml/truespan/engine.py](../src/mr_mem_aml/truespan/engine.py#L618-L623) 增加 `zc = min(zc_iso, zc_raw)` 压分、删掉 `pre-b3ce467` 的 starved-seed continuity 分支、收紧多块 `obs_tail` 扩展（`2.20/2.75 → 2.35/2.85`）。
   - **数学失效证明**：`Null-Z` 假设全库中位数代表无关噪声、目标只是 1–2 个极端右尾尖峰。在单主题长对话（例如 `beam100k:3` 里 `39/106` 块都在聊同一框架）或多轮散落事实时，信号本身把全库背景中位数抬到 `sb_cos_median = 0.56–0.68`（而同库 OOD 探针仅 `0.36–0.48`），`(x - median) / MAD` 直接把真信号当背景减掉——结果 `maxZ` 被压到 `2.33–3.05 < 3.80`，造成：
     - 6 道纯域内题直接空读出误拒答；
     - 非空读出也被大幅掐瘦（BEAM `31.4k → 11.3k`，PM2 `18.0k → 4.7k`）。
2. **`raw_of_sb="hits"` 与 §1 自相矛盾**：
   - `b3ce467` 在 [src/mr_mem_aml/truespan/engine.py](../src/mr_mem_aml/truespan/engine.py#L2790-L2825) 令沿 `after` / `continued_by` 拉出的邻居 SB 不解引用原文（`raw_deref=False`），只输出 1 行 `SB.text`。但按 §1，SB 本身剥离了具体数字、细节和代码，邻居 SB 不带原文等于把叙事链里的细节砍成空壳。
3. **用硬编码正则修补机制断链（违背奥卡姆原则）**：
   - 缺段与全局骨架 → 写 30 行正则 `MACRO_OVERVIEW_QUERY_RE`（[sidecar_coordinator.py](../src/mr_mem_aml/truespan/sidecar_coordinator.py#L65-L96)）猜用户是否在问总结/排序，差 5 个字符或换个介词就失效；
   - 缺常驻约束统一读出机制 → 写 `_STANDING_FORMAT_DIRECTIVE_RE`（[service.py](../src/mr_mem_aml/truespan/service.py#L208-L221)）猜哪条 `standing` 是格式指令，且 `service.py:3399` 在空集时又把已命中的 `standing_blocks` 清空。

---

### 3.5 `M5`：双时间轴、隐藏晨昏线与遗忘物理隔离（基本完整，1 处粒度冲突）

- **已跑通**：
  - 双时间轴（`occurred_at` / `known_at`）+ 事后时间投影（避免 `as_of` 截断分布）；
  - D4 [src/mr_mem_aml/truespan/context_renderer.py](../src/mr_mem_aml/truespan/context_renderer.py) 按 §4.1 隐藏晨昏线状态戳、按嵌套时间序呈现；
  - `forgets` 物理封存 + `fac3dae` 修复英文共置脱敏误杀后，`PM2-32K` `ask_to_forget = 71.43`（历史新高，`[REDACTED]` 误杀 `0/62`）。
- **遗留结构缺口**：
  - `forgets` 仍以**整块 SB 粒度**执行归档（`lifecycle = "archived"`）。当单个 `standing=True` 块打包了多项长期人设属性、而用户仅要求遗忘其中一项时（实证案例：`pm232k:689` `N1` 被 `N18.forgets=['N1']` 整块归档，导致该库活跃 `standing = 0`、得分跌至 `46.88` vs `pm232k:656` `60.00`），整块归档会连坐误杀未要求遗忘的合法属性。
  - **修复红线（已锁定）**：严禁写“禁止遗忘 `standing=True` 块”的粗暴特判（会击穿 B4 零泄漏）；必须走外科手术式拆分/派生（归档原块的同时，将未命中遗忘条件的其余 span / 剥离该子项后的属性派生为新的活跃 `standing` 块）。

---

### 3.6 `M6`：奥卡姆体量与 `124` 条正则清单（减法审计靶标）

`src/mr_mem_aml/truespan/` 全部 **23 文件 / 32,767 LOC / 124 条 `re.compile`** 按用途拆解：

| 类别 | 正则数量 | 主要落点 | 奥卡姆审计定性 |
|---|---:|---|---|
| **结构协议 / 物理安全** | **~59** | `security.py` (13), `body_proposal.py` (11), `contract.py` ID/指针/日期 (~10), `segmenter.py` 格式切分 (6), `session_search.py` (5), `colocated_redaction.py` (4), `project_tree.py` (3), `inspiration_trigger.py` 泄漏守卫 (3), `purge.py` (2), `context_renderer.py` ID 解析 (2) | **保留（基础设施）** |
| **语义纠偏 / 意图猜测 / 补丁正则** | **~65** | `contract.py` 36 条（数值/度量禁令与洗词正则 25 条 + 问候/第一人称/好奇问句/NOOP/续写确认等语义猜测 11 条）；`context_renderer.py` 7 条（6 条事后剥离编辑戳 + `_RECENCY_QUERY_RE`）；`segmenter.py` 4 条；`engine.py` 3 条（含 `_RETROSPECTIVE_HORIZON_QUERY_RE`）；`service.py` 2 条（`_STANDING_FORMAT_DIRECTIVE_RE`, `_TEMPORAL_EVOLUTION_QUERY_RE`）；`sidecar_coordinator.py` 1 条（`MACRO_OVERVIEW_QUERY_RE`）；`decision_filter.py` 2 条；`stretch.py` 2 条；`runtime_modes.py` 1 条；`inspiration_trigger.py` 1 条 | **重构减法靶标（逐项随机制归位删除，禁止继续新增）** |

**断联重模块清点（`9,686 LOC`）**：
- `inspiration_trigger.py` (`2,831` LOC)、`stretch.py` (`2,629` LOC)、`project_tree.py` (`1,874` LOC)、`sidecar_coordinator.py` (`1,422` LOC)、`bitemporal_a4r.py` (`930` LOC)——当前与主 `add()`/`search()` 链路完全断联，却背着 4 条合成门禁反向约束主路径。

---

## 4. 已验证的实证基线快照（供后续修复前后严格同尺对照）

### 4.1 122Q 细分题型对照（`v0.1-aml2026` vs `v0.1.0-gen1` vs `v0.4.4` vs `main @ fac3dae`）

| 题型 | `v0.1` (2P) | `v0.1.0-gen1` (2P) | `v0.4.4` (2P) | `main` Base (1P) | `main` Arm D (1P) | 对应残缺机制 |
|---|---:|---:|---:|---:|---:|---|
| **BEAM-100K 总分** | **58.58** | **60.64** | **52.17** | **41.07** | **49.54** | M1 + M2 + M3 + M4 |
| └ `information_extraction` | 93.06 | 86.11 | 56.94 | **52.78** | **52.78** | **M1（71% 助手失明）** + M4 |
| └ `summarization` | 59.23 | 59.24 | 44.24 | **10.42** | 43.75 | **M3（0 段）** + M2 + M4 |
| └ `event_ordering` | 57.50 | 57.92 | 48.61 | **18.33** | 44.72 | **M3（0 段）** + M2 + M4 |
| └ `instruction_following` | 50.00 | 50.00 | 50.00 | **16.67** | 33.33 | **M4（standing 正则+空集清空）** |
| └ `preference_following` | 100.00 | 93.75 | 91.67 | **75.00** | 83.33 | M1 + M4 |
| └ `temporal_reasoning` | 41.67 | 45.83 | 33.33 | **33.33** | **33.33** | M1 + M2 + M4 |
| └ `contradiction_resolution` | 0.00 | 16.67 | 3.12 | 16.67 | 0.00 | M2 + M4（Arm C 噪音下拉） |
| └ `multi_session_reasoning` | 34.38 | 38.54 | 43.75 | 37.50 | 54.17 | M2 |
| └ `knowledge_update` | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 单尖峰未受影响 |
| └ `abstention` | 50.00 | 58.33 | 50.00 | 50.00 | 50.00 | — |
| **PM2-32K 总分** | **62.90** | **65.32** | 42.74 | **53.23** | — | M4 + M5 (`N1` 归档) |
| └ `health_and_medical` | 100.00 | 90.00 | — | **60.00** | — | M4（读出仅 4.7k）+ M5 |
| └ `stereotypical_pref` | 60.00 | 60.00 | — | **40.00** | — | M4 + M5 |
| └ `anti_stereotypical_pref` | 45.45 | 50.00 | — | **27.27** | — | M4 + M5 |
| └ `neutral_preferences` | 64.29 | 75.00 | — | **50.00** | — | M4 + M5 |
| └ `ask_to_forget` | 64.29 | 64.29 | 42.86 | **71.43** | — | M5 遗忘封存有效 |

### 4.2 零重编 4 臂开关消融与门禁冲突实证（证明“开关修补论”已证伪）

| 臂 | 开关变更 | BEAM | 空读出 | OOD 拒答 `F1>=0.90` | 被动 D5 去污 | Tier-C 零噪 | 反熵棘轮 | PM2 检索变更 |
|---|---|---:|---:|---|---|---|---|---|
| Base | 默认 | 41.07 | 7/60 | PASS (1.00) | PASS | PASS | PASS | 0/62 |
| Arm A | `overview_mode="auto"` | 44.85 | 5/60 | PASS (1.00) | PASS | PASS | FAIL (载 4 侧车) | 0/62 |
| Arm B | `+ stage_d_z=2.30, s3=3` | 44.85 | 5/60 | PASS (1.00) | PASS | PASS | FAIL | 0/62 |
| Arm C | `+ allow_tier_c_standing=True` | 46.10 | 5/60 | PASS (1.00) | PASS | FAIL (无关=9) | FAIL | 0/62 |
| Arm D | `+ allow_fallback_argmax=True` | 49.54 | 0/60 | **FAIL (0.00)** | PASS | FAIL (无关=9) | FAIL | 2/62 (1 遗忘取消拒答) |

---

## 5. 分阶段机制修复台账（待确认优先级后按阶段逐一执行）

> **原则**：每个阶段只攻克一个底座机制，严禁混改、严禁加意图正则；每阶段完成后必须在本日志第 6 节落盘实测验收数据（122Q 同尺 + SLQ/B4 回归 + 代码/正则净减量），达标才推进下一阶段。

| 阶段 | 目标机制 | 核心动作（机制级，非补丁） | 预期消除的补丁 / 债务 | 状态 |
|---|---|---|---|---|
| **S0** | **核心混杂单体按六维边界解耦**（前置结构整备） | 按 `23 → 26` 极简正交蓝图仅新增 `store.py` / `retrieval.py` / `readout.py` 3 模块；下沉 `service.py:search()` 越位纯 D2/D3/D4 算法，统一 `_commit_compiled_window_locked`，将 `extract_tenant_id` 沉入 `security.py` 破环，16 个无关与 D5/D6 侧车文件 0 改动 | 消除 `engine.py`（L1/D2/D3 混杂）、`service.py`（写/读/工厂混杂）跨维改动冲突与 `service ↔ tenant_pool` 导入环，全目录净减 `-13` LOC | **`COMPLETED_VERIFIED`** |
| **R0** | **宪章与门禁再校准** (`M6`) | 明确哪些合成单测门禁（如拿零 LLM 单尖峰硬卡 OOD 拒答、用总结查询测 0 侧车加载、邻居禁展原文）与 [LCE_FROZEN.md](LCE_FROZEN.md) / [LCE_DESIGN.md](LCE_DESIGN.md) 直接冲突，先修门禁口径再动内核，避免修内核被错门禁绑架；同步净删 C1–C4 零调用死区 | 解除 B1/B2 伪门禁对主链路的反向阉割，净减 `-772` `src/` LOC | **`COMPLETED_VERIFIED`** |
| **R1 → P0** | **人主助手从属原生闭合** (`M1`) | 回退外层 `R1` 补丁，改以 `admitted_span_mask` 排除助手 + `subordinate_asst_sidxs_per_sb` 统一 top-30 挂 `<= 2` 段原生机制闭合 | 消除 `752K` 助手黑洞并免疫高绑定倾倒 | **`COMPLETED_VERIFIED (c52a105)`** |
| **R2 → P1** | **弹性多锚点与跨会话闭合** (`M2/M4`) | 拆 15 道硬 Z 阈值汤，回归弹性 Top-12（`cond_a/b/c`）、有向防倒灌跨会话解封与全窗+稀缺词唤醒 | 消除孤岛断链与单主题误拒答 | **`COMPLETED_VERIFIED (2f00f0d)`** |
| **R5 → P2** | **去正则 `standing` + 多属性防连坐 + 按需墓碑** (`M4/M5`) | 删 `_STANDING_FORMAT_DIRECTIVE_RE`，句干/原话分离、外科保护多属性 `standing`、`pre_seal_hits` 门控墓碑 | 解决 `N1` 整块连坐与非遗忘墓碑污染 | **`COMPLETED_VERIFIED (2cd2ac7)`** |
| **R4 → P4** | **D4 `[CONFLICT]` 容器与零伪造时间戳** (`M4/M5`) | 确立 `[FORGET]->[STANDING]->[CONFLICT]->[HISTORY]->[HOT_TAIL]` 节序（0 §4.1 戳）+ `spans.time_given` | 打通双活矛盾读出并消除 `_utc_now_iso()` 伪造 | **`COMPLETED_VERIFIED (905d45d)`** |
| **R3 → P3(3A)** | **去宏观意图正则与分布脉络骨架** (`M3/M4`) | 删 33 行 `MACRO_OVERVIEW_QUERY_RE`，严守 `Stretch` 离线睡眠边界，以 `broad_multi_session` 驱动 `context_only` 骨架 | 废除意图猜词正则并保持 0 被动侧车 | **`COMPLETED_VERIFIED (66c6660)`** |
| **P5 / P5.1** | **记忆侧晨昏线、`contract.py` 脱水与 4 项重编根因修复** (`M5/M6`) | `happened/settles/retracts` 原生落盘（§4.1 零外露）、删 `sanitize_sb_text_numbers` 及 27 条正则、补 Schema 键/纯语义 `cond_a`/`SELF` 前驱隔离/同会话日期继承 | 消除数字破坏性洗词与首轮重编 4 项根因 | **`COMPLETED_VERIFIED (e9ed1be → 14e98d9)`** |

---

## 6. 变更与验收执行日志（Append-Only）

### [2026-12-28 13:45 CST] `AUDIT-00` 机制完成度初版建档
- **范围**：只读审计 `main @ fac3dae` 源码（`src/mr_mem_aml/truespan/` 23 文件）+ 5 个真实编译落盘 SQLite 库 + 122Q 同尺基线 + 4 臂开关消融 + 4 门禁实测矩阵。
- **关键结论**：确认当前能力塌方由 `M1`（71% 助手失明）、`M2`（跨会话 0–2 边 / 40%–76% 孤岛）、`M3`（Stretch 0% 接入）、`M4`（违背 §5.4 的 `Null-Z` 硬拒答阀 + `raw_of_sb="hits"` 砍原文）四项机制残缺/倒置造成；否决此前提出的正则与阈值补丁方案，零代码改动。

### [2026-12-28 14:26 CST] `S0` 六大混杂单体按功能域物理拆分解耦（零行为漂移）
- **拆分清单（移出 `8,093` 行至 9 个单一职责功能模块，全目录已无 >2,000 LOC 文件）**：
  1. `engine.py` (`3,090 → 1,980` LOC) → 拆出 `lexical_scoring.py` (`555` LOC，纯 D2 BM25/白化 Null-Z 数学) + `canonical_store.py` (`649` LOC，规范内存图与 `forgets` 安全访问器)；`engine.py` 聚焦 `TrueSpanReadout` 并保留全部重导出。
  2. `contract.py` (`1,602 → 1,225` LOC) → 拆出 `compile_prompts.py` (`396` LOC，D1 静态 KV 前缀编译提示词模板与 profile 解析)；`contract.py` 聚焦解析/指针校验并保留重导出。
  3. `service.py` (`3,735 → 858` LOC，`-77.0%`) → 拆出 `providers.py` (`905` LOC，编码器/编译器/睡眠 LLM 工厂与预设) + `service_ingest.py` (`991` LOC，D1 `add()` 写入、提案上下文与在线编译管线) + `service_read.py` (`1,272` LOC，D2–D4 `search()`、standing 与墓碑读出管线)；`service.py` 收敛为薄门面与锁管理层。
  4. `stretch.py` (`2,629 → 1,400` LOC) → 拆出 `stretch_store.py` (`1,277` LOC，Stretch 模型、确定性切段与 3 表 SQLite 存储)。
  5. `inspiration_trigger.py` (`2,831 → 1,237` LOC) → 拆出 `inspiration_store.py` (`1,664` LOC，模型、谱系根、3 表 SQLite 存储、H1–H4 硬门禁与反馈结算)。
  6. `sidecar_coordinator.py` (`1,422 → 820` LOC) → 拆出 `timeline_export.py` (`688` LOC，D5 只读宏观概览与时间线导出投影)。
- **全量验证结果（100% 行为等价）**：
  - `ruff check src/ tests/`：**0 告警通过**；
  - `scripts/check_anti_entropy_ratchet.py`：**5/5 全通过**（SQLite 精确 18 表、0 考题词、0 `BLE001`/静默吞异常、0 被动侧车加载、`do_POST` `C901 <= 20`）；
  - 全仓 `pytest -q`：**699 passed, 1 skipped, 0 failed**；
  - 全部 32 个 `truespan/*.py` 模块独立导入 **0 循环依赖**，24 项跨仓/门面重导出全通，被动 `add()+search()` 加载侧车模块 **`0`**；
  - 冻结 `BEAM-100K`（60 题）检索读出 SHA-256 校验：**`60/60` 逐字节一致（`0` 漂移）**。
### [2026-12-28 14:38 CST] `S0` 已全量回退至 `fac3dae` 干净 23 文件基线
- **回退原因**：前次 `S0` 偏离了“按六维功能边界解耦”的初衷，退化为追逐“单文件 `<2,000` LOC”的水平切香肠（23 → 32 文件、净增 `+608` 行转发胶水），横切了主路径 0% 接入的 3 个 D5/D6 侧车与 `contract.py`，反而没有把 `engine.py` 内真正混杂的 **D2 检索 vs D3 读出** 拆开。
- **当前仓库状态**：`git checkout -- src/` + 删除 9 个未跟踪 `.py`，工作树回归 `fac3dae`（`truespan/` 精确 23 文件 / `32,767` LOC，0 代码 diff，仅保留本日志）。
- **下一步**：先提交极简、边界清晰的解耦设计方案供确认，审批后再动代码。

### [2026-12-28 15:51 CST] `S0` 按 `23 → 26` 极简正交蓝图完成解耦并全门禁验收（100% 行为等价）
- **结构改动清单（`src/mr_mem_aml/truespan/` 精确 `23 → 26` 文件，总规模 `32,767 → 32,754` LOC，净变化 **`-13` LOC**；16 个无关及休眠 D5/D6 侧车文件 `0 diff`）**：
  1. **新增 `store.py` (`544` LOC，L1 规范内存图底座)**：承接 `SpanAssetRef` / `normalize_span_asset` / `StoredSB` / `TrueSpanStore` / 纯文本格式化（`format_span_text` / `format_sb_display_text` / `format_sb_index_text` / `format_bitemporal_text`）及 `snapshot_truespan_store`（零 `numpy`、零 BM25、零锁）。
  2. **新增 `retrieval.py` (`1,603` LOC，D2 检索与索引)**：承接 `SimpleBM25` / `SaturatedBM25` / 白化 `Null-Z` / `dewrap_query` / `TrueSpanIndex` 与显式冻结契约 `D2QueryMasks` / `D2ScoringParams` / `D2RetrievalResult` + `retrieve_d2_seeds()`。
  3. **新增 `readout.py` (`1,395` LOC，D3 纯无状态读出投影)**：零 `service` 引用、零锁、零 D5/D6 侧车导入；承接 `build_forget_safe_span_accessor`、`expand_and_deref_d3()`（图闭包 + 1:1 原文解引用 + 热尾配对 + `raw_fallback`）以及自 `service.py:search()` 下沉的 5 块纯 D2/D3 逻辑（ACL/`replay_known_at`/`as_of` 掩码、`time_window`、`as_of` 因果回溯、`standing`/`forget` 墓碑收集与读出物化/本地拒答），封装为冻结契约 `D3ReadoutRequest` → `D3ReadoutBundle` + `execute_d3_readout()`。
  4. **瘦身门面与接触面微调（7 文件）**：
     - `engine.py` (`3,090 → 556` LOC，`-2,534`)：薄兼容门面 + `TrueSpanReadout(TrueSpanIndex)` 组合壳 + 完整重导出历史符号 + 原样隔离 449L 旧 `tau` 预算打包链路待 `R0/R4` 切除；
     - `service.py` (`3,735 → 2,682` LOC，`-1,053`)：保留工厂/4 锁/D1 `add()`，提取共享 `_commit_compiled_window_locked` 并与 `defer_compile.py` (`1,086 → 1,029` LOC，`-57`) 共用，`search()` 收敛为薄锁调度器，改从 `security.py` 导入 `extract_tenant_id` 彻底断开 `service ↔ tenant_pool` 导入环；
     - `context_renderer.py` (`993 → 1,074` LOC，`+81`)：吸纳 `assemble_search_presentation()`（`data_items` + 可选 `macro_overview` 拼装），保持 0 内部 `truespan` 导入（L0 纯度）；
     - `security.py` (`1,328 → 1,364` LOC，`+36`) 与 `tenant_pool.py` (`1,161 → 1,126` LOC，`-35`)：`extract_tenant_id` 下沉 `security.py`，`tenant_pool.py` 重导出兼容；
     - `storage_sqlite.py` (`1,632 → 1,639` LOC，`+7`) 与 `defer_compile.py`：改从 `store.py` 导入 `format_span_text` / `format_sb_index_text`，破除 12 处对 `TrueSpanReadout._format_*` 的反向依赖。
  5. **新增契约隔离单测**：`tests/test_s0_d2_d3_contract_decoupling.py` (`291` LOC，5 项测试覆盖 `store.py` 零 `numpy`、`context_renderer.py` 零内部导入、`service.py` 零顶层 `tenant_pool` 导入、D2 独立契约不可变性与 D3 绕过 D2 独立消费冻结 `D2RetrievalResult`）。
- **全量验证结果（100% 通过、0 行为漂移）**：
  - `ruff check src/ tests/`：**0 错误**；
  - `scripts/check_anti_entropy_ratchet.py`：**5/5 全通过**（SQLite 精确 18 表、0 考题词、0 `BLE001`/静默吞异常、0 急加载 `mr_mem.memory` 或被动 D5/D6 侧车加载、`server.py:do_POST` `C901 <= 20`）；
  - 全部 26 个 `src/mr_mem_aml/truespan/*.py` 独立子进程导入：**26/26 通过（0 循环依赖）**；`truespan/__init__.py` 全部 105 个 `_LAZY_EXPORTS` + 跨仓白名单符号全通；
  - 清空付费 API 环境变量运行全量 `pytest -q`：**704 passed, 1 skipped, 0 failed**；
  - 冻结 `BEAM-100K` 60 题 `search()` 逐字节 SHA-256 校验：**`60/60` 逐字节一致（`0` 漂移）**；
  - 独立 `fac3dae`（解耦前）vs `S0`（解耦后）隔离对照基准复验：全量 `122Q`（`BEAM-100K` 60Q + `PM2-32K` 62Q）全字段 SHA-256 **`122/122` 逐字节一致**、16 项下沉路径专项查询 **`16/16` 一致**、真实消息写入/延迟编译/多租户 HTTP 往返 **`8/8` 一致**；122Q 热查询均值 `21.34 ms → 21.97 ms`（无性能退化）；跨仓真实联调全绿（`Mind-Runtime` 68/68、`Agent-WorkBench` 12/12、`LCE` 17/17、`smoke_offline.py` PASS）；
  - 本次 `S0` 独立本地提交锁底（不 push），随后推进 `R0`。

### [2026-12-28 18:30 CST] `R0` 门禁校准与 C1–C4 零调用死区清理完成并全门禁验收（122/122 逐字节一致）
- **基线起点**：`496823b`（`S0` 正交解耦锁底），严守“零默认主链路行为漂移、A 类真安全不变量 100% 锁定、不提前触碰 B3–B6”红线。
- **C1–C4 零生产调用死区净删（`src/mr_mem_aml/truespan/` 保持 26 文件，规模 `32,754 → 31,982` LOC，净删 **`-772` LOC**）**：
  1. **C1（`engine.py` 旧 `tau` 预算打包链路，`-473` LOC，`556 → 83` LOC）**：切除 `_span_has_stripped_quantitative_payload`、`asst_payload_mask`、`_score_query_internal`、`score_query`、`_match_surface3`、`retrieve_at_tau`、`format_readout_at_budget` 及无用导入/`__all__`；保留 `SimpleBM25`；同步清理 `tests/test_truespan_v411_batches.py` 中 3 行对 `format_readout_at_budget` 的死调用（完整保留 `retrieve_pure_mechanism` 双活冲突断言）。
  2. **C2（旧 facet `Surface-3`，`-163` LOC：`retrieval.py -107` / `readout.py -52` / `service.py -4`）**：切除 `TrueSpanIndex.surface3_groups`、`_build_surface3_groups`、`D3ReadoutRequest`/`expand_and_deref_d3` 中的旧 facet 聚类与扩展分支；`service.py` 保持对遗留请求 JSON 键（`enable_surface3`、`s3_struct_min_seeds`）的宽容忽略，保留 `project_tree.py` 无标签 Surface-3；清理 `tests/test_truespan_v41_unified.py` 与 `tests/test_truespan_v411_batches.py` 过时注释。
  3. **C3（空壳 `close_orphan_assistant_evidence`，`-37` LOC：`contract.py -31` / `runtime_modes.py -2` / `body_proposal.py -2` / `__init__.py -2`）**：删除 `contract.py` 空壳函数、`parse_and_lock_window` 与 `DynamicSessionRuntime` 废弃无用参数及 `__init__.py` 懒导出；清理 `body_proposal.py` 过时 docstring；更新 3 处空壳 tautology 测试（完整保留 `test_truespan_v046_kernel_and_assets.py` 英文轻量词干与代码标识符断言，并将 `test_truespan_v41_unified.py` 转为真实 `TrueSpanStore` 绑定/NOOP/自遗忘封存防泄漏断言）。
  4. **C4（`segmenter.py:chunk_exchange_windows`，`-99` LOC）**：删除 `DEFAULT_MAX_WINDOW_CHARS`、`resolve_max_window_chars`、`chunk_exchange_windows`、无用 `import os` 及 `__init__.py` 懒导出；改写 `tests/test_truespan_v411_batches.py` 长文单测为按章节标题切分两窗直测 `parse_and_lock_window`。
- **B1 与 B2 违宪合成门禁校准（立住替代真不变量，B3–B6 原样留待 `R1`/`R2`/`R4` 同步切换）**：
  1. **B1（`tests/test_stage4_d2_d3_retrieval_readout.py`，对齐 `LCE_DESIGN` §5.4 & §5.1）**：在 `N=8, 60, 160` 全尺度校准为双层真不变量——① D2 层（`decision_mode="off"`）验证 100% 金标 SB 命中（`fp_abstain == 0`、无小库悬崖）及域内/OOD 统计分离（`min(in_cos) > max(ood_cos) + 0.12`、`median(in_z_sp) > median(ood_z_sp) + 1.0`、`min(in_bm) > max(ood_bm) + 1.0`；成熟库 `N >= 24` 亦满足 `min(in_z_sp) > max(ood_z_sp)`），不再强制零 LLM 向量层硬吐 `abstained=True`；② 决策旁路层挂载真实 `GeminiDecisionFilter` + 确定性离线桩（0 付费 API 调用），在默认 `uncertain` 与候选转发 `always` (`allow_fallback_argmax=True`) 双路径下均验证 OOD `Abstain F1 >= 0.90` 且 `fp_abstain == 0`。
  2. **B2（`scripts/check_anti_entropy_ratchet.py` & `tests/test_truespan_v042_full_managed.py`，对齐 `LCE_FROZEN` §2 & §5）**：`import mr_mem_aml.truespan.service` 仍严禁急加载 `mr_mem.memory.*` 与全部 6 个侧车/段模块（含 `stretch` 与 `bitemporal_a4r`）；被动探针校准为常规点查询，运行期继续严禁加载 `mr_mem.memory.*` 与 5 个 D5/D6 离线重侧车，仅将 `stretch` 从运行期被动黑名单解绑为 `R3` 一等局部投影留出正轨；`overview_mode="always"` 显式懒加载不变。
- **全量验证结果（100% 绿灯、0 行为漂移）**：
  - `ruff check src/ tests/`：**0 错误**；
  - `scripts/check_anti_entropy_ratchet.py`：**5/5 全通过**；
  - 全部 26 个 `src/mr_mem_aml/truespan/*.py` 独立子进程导入：**26/26 通过（0 循环依赖）**；`truespan/__init__.py` 全部 103 个 `_LAZY_EXPORTS`：**103/103 零坏链接**；
  - 清空付费 API 环境变量运行全量 `pytest -q`：**704 passed, 1 skipped, 0 failed**；
  - 5 个实盘编译库（`beam100k:2/3/5` + `pm232k:656/689`）全量 `122Q` 检索 SHA-256 校验（对照 `S0` 基准 `q_hashes`）：**`122/122` 逐字节一致（0 漂移）**，且遗留 JSON 键（`enable_surface3`、`s3_struct_min_seeds`）宽容忽略与默认输出逐字节一致；
  - 工作树待主协调器复核后统一本地提交锁底，随后推进 `R1`。

### [2026-12-28 19:22 CST] `R0` 本地锁底 (`bdd9ad2`) 与 `R1`（`M1` 双向精准索引闭合）实盘同尺验收（未提交，抓出关键 D1↔D3 交互问题）
- **`R0` 锁底**：经 `122/122` 逐字节复核、跨仓回归（`Mind-Runtime` 26/26、`Agent-WorkBench` 12/12）与 `SECURITY.md` 扫描 `0` 违规后，已本地提交锁底于 `bdd9ad2`（`src/` 净减 `-772` LOC，未 push）。
- **`R1` 代码实现与工程门禁（未提交，`src/` 净增 `+388` LOC，0 新增正则，0 新增 SQLite 表）**：
  - Layer 1（`retrieval.py` / `readout.py` / `context_renderer.py` / `decision_filter.py`）：在 `TrueSpanIndex` 构建 B4 隔离的纯拓扑从属助手索引（S1 同消息兄弟 + S2 紧邻用户轮），在从属池内自标准化 `Null-Z` 打分（`sub_down_z=2.5, sub_up_z=5.15`，`primary_sp_mask` 与主 `z_scores` 100% 逐位不动），实现向下按相关度挂载与向上 O(1) 唤醒宿主 SB（不入 `core_seed_sbs` / 不触发 2-hop DAG 扩散）及 D4 原位缩进嵌套；
  - Layer 2（`contract.py`）：更新三套静态提示词（严守 `STATIC_SYSTEM_PREFIX_END`）并新增确定性唯一宿主代码块补绑 `_close_single_host_assistant_code_spans()`；
  - B4 门禁切换 + 新增 `tests/test_r1_bidirectional_assistant_index.py`；
  - 工程门禁全绿：`ruff` 0 错、`check_anti_entropy_ratchet.py` 5/5、全量 `pytest` **710 passed, 1 skipped**、`Mind-Runtime` 26/26、`Agent-WorkBench` 12/12、`LCE` 17/17、`smoke_offline.py` PASS、`SECURITY.md` 0 违规。
- **实盘免重编 122Q 端到端 QA 实测（5 冻结库，`gemini-4-hydrogen-low`，`decision=off`，`\$0.00`）**：
  - **`BEAM-100K:information_extraction`**：`52.78 → 77.78`（**`+25.00`**，Arm D 此前停滞在 `52.78`）；捞回 `+161` 个黑洞代码块，热查询均值 `19.72 ms`；
  - **`BEAM-100K` 总分**：`41.07 → 43.74`（**`+2.67`**，均读出 `18,990` 字，空读出 `7 → 5`）；
  - **`PM2-32K` 总分**：`53.23 → 51.61`（`-1.62`，62 题仅 1 道单选翻转；`ask_to_forget` 稳居 **`71.43`**，`[REDACTED]` 误杀 `0/122`，`sealed_leaks=0`）；
  - **`ALL 122Q`**：`47.25 → 47.74`（`+0.49`）。
- **单库从零重编验收（`beam100k:2`，16 窗 0 劈窗重试，5/5 SQLite 不变量全 0）——暴露关键设计冲突**：
  - 写入绑定率大幅跃升：助手代码块 `46/241 (19.09%) → 241/241 (100.0%)`、助手字符 `31.47% → 97.68%`、助手切片 `27.78% → 95.57%`（`884/925`）；
  - **但重编库 20Q 端到端得分反而回落**：`Base 50.71` / `R1 免重编 51.21` → **`R1 重编 45.96 (-4.75)`**；
  - **实证根因（复现 `LCE_DESIGN §5.5` 11-05 教训）**：
    1. Layer 2 提示词将 `95.6%`（`884/925`）助手切片直接编进 `SB.spans`，而 D3 当前仅按“是否未绑定”区分从属，导致命中 SB 时把这 `884` 片已绑定助手长文**100% 无条件倾倒**，均读出暴涨至 `35,832` 字（峰值 `120k–131k` 字，`contradiction_resolution` 与 `knowledge_update` 被长文淹没）；
    2. `884` 片助手进入 `admitted_span_mask`（占 `primary_sp_mask` `77%`）且新提示词令 SB 变粗（`107 → 91` 块、`standing 4 → 3`），在 `M4` 硬 `Null-Z` 拒答阀尚未拆除前令空读出翻倍至 `4/20`；
    3. 离线只读验证表明：若在 D3 严格按 **`role == "assistant"` 统一走自标准化相关度挂载**（无论是否已绑进 `SB.spans`），重编库均读出立即从 `32,436c → 12,925c`（`-60.2%`，与旧库 `13,559c` 收敛一致）。
- **待拍板**：工作树暂未提交 `R1`，待用户决定采用方案 A（D3 改为按 `role` 统一过滤全部助手段落 + 收紧 `contract.py` 防 SB 粗化，复测 `beam100k:2` 达标后再锁底 `R1`）或方案 B（保留已证实正收益的 Layer 1 + 唯一宿主代码块收口，撤回过度宽松的助手提示词，立即锁底 `R1` 进入 `R2`）。

### [2026-12-28 19:48 CST] 考古校准机制完成度审计、回退 `R1` 补丁、并锁底 `P0`（人主助手从属原生机制）
- **决策转向（从打补丁回归修原生机制）**：完成 `v0.1-aml2026`（`6.00/18 = 33.3%`，同尺 `60.78` / `72.1k` 字）、`v0.1.0-gen1`（`16.50/18 = 91.7%`，同尺 `63.02` / `24.6k` 字）与 `bdd9ad2`（`8.70/18 = 48.3%`，同尺 `47.25` / `8.0k` 字）的 18 项 Path A 原语考古校准审计；确认未提交 `R1` 的 `sub_down_z / sub_up_z` 与 `kind=='code'` 单宿主补丁属于外层补丁而非原生机制，遂**全量回退未提交 `R1` 至干净 `bdd9ad2`**，改按 **`P0 → P1 → P2 → P4 → P3(3A) → P5`** 顺序逐项实施原生机制修复。
- **`P0`（支柱 2：人主助手从属，不抢名额 + 不失明）实现与验证**：
  - **改动范围**：仅 `retrieval.py`、`readout.py`（`src/` 净增 `+169` LOC）+ `tests/test_p0_assistant_subordination.py` + `tests/test_stage4_d2_d3_retrieval_readout.py`（2 处合成 n-gram 校准）；**0 新增魔法 Z 阈值、0 新增正则、0 `kind=='code'` 特判、0 新增 SQLite 表（`11` 被动表 / `18` `CREATE TABLE`）、`contract.py` 0 改动**。
  - **原生机制**：
    1. `TrueSpanIndex` 中 `admitted_span_mask` 与 `primary_sp_mask` 严格排除 `role == "assistant"`，建立 `bound_user_sidxs_per_sb`（驱动 `z_sb_bound` / `zc_sb_bound` / 锚点评分）与 `subordinate_asst_sidxs_per_sb`（统一覆盖已绑助手片 + 同 `(session_id, msg_idx)` 未绑兄弟片 + 未被他块占用的紧邻 `(session_id, m+1)` 回复片）；
    2. `expand_and_deref_d3` 对命中 SB 1:1 展开全部用户片，对其从属助手片（已绑与未绑一视同仁）按全库 `unified_sp = max(z_sp_all, z_sp_opt_max_all)` 纯排名前 `30` 且 `> 0` 挂至多 `2` 段，并嵌套挂回对应 SB；`raw_fallback` 严禁泄漏历史未绑助手闲聊。
  - **工程门禁**：`ruff` 0 错、`check_anti_entropy_ratchet.py` 5/5、`pytest` **707 passed, 1 skipped**、`smoke_offline.py` PASS、`Mind-Runtime` 132/132、`Agent-WorkBench` 16/16、`LCE` 17/17。
  - **同尺 122Q 免重编实测（5 冻结库，`gemini-4-hydrogen-low`，`\$0.00`）**：
    - `BEAM:information_extraction`：**`52.78 → 75.00 (+22.22)`**（免重编捞回 `+186` 未绑助手片与 `30` 个代码块）；`BEAM:summarization` `10.42 → 24.31 (+13.89)`；`BEAM:preference_following` `75.00 → 83.33 (+8.33)`；`PM2:neutral_preferences` `50.00 → 57.14 (+7.14)`；`pm232k:689` `46.88 → 50.00 (+3.12)`；`ask_to_forget` 稳居 **`71.43`**（`0` 封存泄漏、`0` `[REDACTED]`）；
    - 角色占比与防膨胀实证：BEAM 均字数 **`11,320 → 7,534 (-33.4%)`**（助手片 `-57.0%`，用户字数占比 `50.3% → 66.4%`）；PM2 均字数 **`4,712 → 3,759 (-20.2%)`**（助手字数 `-39.2%`）；在 `95.6%` 高绑定重编库（此前 `R1` 暴涨至 `35,832c` 均 / `131k` 峰）上稳定收敛于 **`7,912c` 均 / `20,460c` 峰（`-77.9%` 膨胀消除）**，证明高绑定场景彻底免疫倾倒；
    - 暴露待 `P1` 拆除的耦合瓶颈：因移除助手对 `primary_sp_mask` 抬分，尚未拆除的 `M4` 15 道硬 `Null-Z` 拒答/跨会话封杀阀令 `event_ordering` 1 题翻空（`9,639c → 0c`）及 2 题欠召回，整体 `122Q` 暂为 `46.85`（`BEAM 40.26 / PM2 53.23`），下一步直接推进 `P1` 拆除此阈值汤与跨会话封杀。

### [2026-12-28 21:02 CST] `P1`（弹性多锚点 + 解除跨会话硬封杀的有向防倒灌闭合 + 拆 15 阈值汤）验收与本地锁底
- **改动范围**：`retrieval.py`、`readout.py`（`-87` LOC）、`runtime_modes.py`、`service.py`（`src/` 净增仅 **`+8` LOC**）+ `tests/test_p1_elastic_anchors_and_cross_session.py`；**0 新增正则（净删 `_TEMPORAL_EVOLUTION_QUERY_RE`，切断 `_RETROSPECTIVE_HORIZON_QUERY_RE` 对 D3 的阈值扭曲）、0 新增 SQLite 表（`11` 被动表 / `18` `CREATE TABLE`）、`SECURITY.md` 0 违规**。
- **原生机制**：
  1. **D2 弹性多锚点与单一信号底线（`retrieval.py`）**：彻底拆除 15+ 道耦合绝对魔法 Z 阈值（`sem_sb_z_thr`、`sem_sp_z_thr`、`max_b>=6.8 & z>=1.90`、`global_single_spike`、`obs_tail`、`z>=2.85`、`<24` 5 分支阈值迷宫、`z_span_or`/`z_dir_or`），改用 Top-16 候选池 + 单一零信号底线 + `0fd31e9` 原生三条件弹性扩锚（相对峰比 `cond_a >= 0.72`、未覆盖稀缺/数字实体 `cond_b`、强核边连通 `cond_c`）；
  2. **D3 有向防倒灌演进图与跨会话解封（`readout.py` + `service.py`）**：删除 `mature_dag_guard` 对跨会话 `continued_by` 与 2-hop `after` 的硬 `continue` 封杀、6 道 DAG Z 阈值与 `_TEMPORAL_EVOLUTION_QUERY_RE` hack；`updates/updated_by` 与 `contradicts/contradicted_by` 100% 无条件双向闭合，`after`（`up`）与 `continued_by`（`down`）严格单向（`0` 父→兄弟子倒灌），跨会话按纯相对相关度 `>= 0.55` 放行；
  3. **写侧跨会话历史唤醒（`runtime_modes.py`）**：取消 `user_queries[:6]` 截断，切换为人主 `admitted_span_mask` / `bound_user_sidxs_per_sb`，并补入最多 `4` 个稀缺实体 IDF 词法历史槽位。
- **工程门禁**：`ruff` 0 错、`check_anti_entropy_ratchet.py` 5/5、`pytest` **711 passed, 1 skipped**、`smoke_offline.py` PASS、`LCE` 19/19、`Agent-WorkBench` 12/12、`Mind-Runtime` MR-Mem 专项 85/85。
- **同尺 122Q 免重编实测（5 冻结库，`gemini-4-hydrogen-low`，`\$0.00`）**：
  - **`ALL 122Q`**：`47.25 (Base) → 46.85 (P0) → 52.08 (P1)`（**`+4.83` vs Base、`+5.23` vs P0**，已反超纯 BM25+向量基线 `50.45`）；
  - **`BEAM-100K`**：`41.07 → 40.26 → 49.22 (+8.15)`（均读出仅 **`12.5k` 字** = `v0.1` 的 `1/7.3`，用户占比 `74.34%`）：`information_extraction` **`91.67 (+38.89)`**、`summarization` **`48.47 (+38.05)`**（无正则/无 Stretch 线上入侵！）、`event_ordering` **`45.83 (+27.50)`**、`instruction_following` **`45.83 (+29.16)`**；三库全线上涨（`beam2: 54.04`, `beam3: 46.38`, `beam5: 47.25`）；
  - **`PM2-32K`**：`53.23 → 54.84 (+1.61)`（均读出仅 **`5.5k` 字** = `v0.1` 的 `1/9.7`）：`anti_stereotypical_pref` **`54.55 (+27.28)`**、`health_and_medical` **`80.00 (+20.00)`**、`therapy_background` **`85.71 (+14.28)`**、`pm232k:689` **`56.25 (+9.37)`**；
  - **零误拒答 & 防膨胀验证**：122Q `abstained = 0/122`（`BEAM:abstention` 稳守 `50.00`）；`95.6%` 高绑定库 `beam100k_2_r1` 均 `12.1k` / 峰 `25.7k`（vs R1 `35.8k / 131k`，峰降 `-80.4%`），`physical_sealed_span_leaks = 0`、`[REDACTED] = 0`。
  - **暴露待 `P2`/`P4` 解决的剩余结构短板**：`contradiction_resolution = 0.00`（待 `P4` 补独立 `[CONFLICT]` 容器与 D4 对齐）、`ask_to_forget = 57.14` 及 `pm232k:689` 缺失整块 `N1` 人设与 `54/62` 题墓碑污染（待 `P2` 立即治理）。

### [2026-12-28 21:51 CST] `P2`（去正则 `standing` 原生读出 + `forgets` 防连坐 + `pre_seal_hits` 按需墓碑与硬隔离）验收与本地锁底
- **改动范围**：`colocated_redaction.py`、`readout.py`、`retrieval.py`、`service.py`、`store.py` + `tests/test_p2_standing_and_precision_forgets.py` + 4 处旧正则/Tier-C 门禁校准；**彻底删除 `_STANDING_FORMAT_DIRECTIVE_RE`（0 新增格式/意图正则）、0 新增 SQLite 表（`11` 被动表 / `18` `CREATE TABLE`）、`SECURITY.md` 0 违规**。
- **原生机制**：
  1. **去正则 `standing` 句干/原话分离（`readout.py` + `service.py`）**：彻底删除 15 行格式硬正则；按优先级先排查询唤醒的 `standing`（句干 + 原话），再排其余活跃未取代 `standing` 的 1 行紧凑句干（最多 `12` 条、`spans=[]` 零原话倾倒），显式传 `allow_tier_c_standing=False` 时严格归零；
  2. **多属性 `standing` 外科防连坐（`store.py` + `colocated_redaction.py`）**：窄遗忘指向多属性 `standing=True` 块（如整套人设卡）时不再整块 `archived`，而是保持活跃并用 `build_partial_forget_redactors` 在读出副本的摘要与原文中精准遮罩被忘子项，其余单事实/非 `standing`/全局清空遗忘仍保持 100% 物理 `archived` + `is_sealed=1`；
  3. **`pre_seal_hits` 按需墓碑 + 漏绑硬隔离（`retrieval.py` + `readout.py`）**：零额外编码复用 `c_sb/c_sp` 生成过滤前预排位（`D2RetrievalResult.pre_seal_data`）精准门控 `[FORGET]` 墓碑，并补齐同会话紧邻前驱漏绑硬隔离。
- **工程门禁**：`ruff` 0 错、`check_anti_entropy_ratchet.py` 5/5、`pytest` **714 passed, 1 skipped**（10 套遗忘安全回归全绿）、`smoke_offline.py` PASS、`Mind-Runtime` 85/85、`Agent-WorkBench` 18/18、`LCE` 19/19。
- **同尺 122Q 免重编 + `\$0` 零 LLM `pm232k:689` 回放实测（`gemini-4-hydrogen-low`，`\$0.00`）**：
  - **`ALL 122Q`**：`47.25 (Base) → 52.08 (P1) → 52.94 (P2)`（**`+5.69` vs Base**）；`BEAM 49.32`（均 `12.9k` 字），`PM2 56.45 (+1.61 vs P1, +3.22 vs Base)`（均 `5.85k` 字）；
  - **`standing` 可见度与收益**：BEAM `standing` 可见率 **`11/60 → 60/60 (100%)`**（紧凑句干仅 `+398c`），推动 `BEAM:IF 45.83 → 50.00`（持平 `v0.1`/`0fd31e9`）、`PF 66.67 → 70.83`、`summarization 48.47 → 52.64`；
  - **墓碑降噪与零泄漏**：PM2 非遗忘题墓碑污染 **`40/48 → 14/48`（总量 `-70.3%`）**，14 道遗忘题 **`14/14` 精确金标墓碑且 `0/14` 泄漏**（3 处历史漏封全部闭合、`0` `[REDACTED]` 误杀），带动 `pm232k:656 53.33 → 56.67`、`stereotypical_pref 20 → 60`、`anti_stereotypical_pref 54.55 → 63.64`；
  - **`pm232k:689` 零 LLM 回放实证**：经修复后 `store.py` 回放重演，`N1` 保持 `active`（`32/32` 题 `standing` 可见，`therapy_background +33.3%`），且全 32 题被忘子项非墓碑泄漏严格 **`0`**。
  - **下一步 `P4`**：补齐 D4 独立 `[CONFLICT]` 容器（打通已建 15 条矛盾边）、`spans.time_given` 零伪造时间戳、并让 122Q 评测脚手架直接消费 D4 嵌套渲染。

### [2026-12-28 22:16 CST] `P4`（D4 独立 `[CONFLICT]` 容器 + `spans.time_given` 零伪造时间戳 + D4 评测主路径对齐）验收与本地锁底
- **改动范围**：`context_renderer.py`、`segmenter.py`、`storage_sqlite.py`、`service.py`、`store.py`、`readout.py`、`purge.py`、`sidecar_coordinator.py`（`src/` 净增 `+172` LOC）+ `tests/test_p4_conflict_container_and_time_given.py` + `tests/test_stage5_d4_ordering_delivery.py`；**0 新增正则、0 内部编辑戳泄漏（§4.1）、0 新增 SQLite 表（`11` 被动表 / `18` `CREATE TABLE`，`spans.time_given` 幂等 `ALTER TABLE` 迁移）、`context_renderer.py` 维持 0 内部导入、`SECURITY.md` 0 违规**。
- **原生机制**：
  1. **D4 一等 `[CONFLICT]` 对账容器（`context_renderer.py`）**：确立标准节序 `[FORGET] → [STANDING] → [CONFLICT] → [HISTORY] → [HOT_TAIL]`；将可见矛盾连通分量（`>= 2` 块）按时间序并列于 `[CONFLICT]` 并带 1:1 嵌套原话，零重复打印进 `[HISTORY]`，零正文状态戳；
  2. **`spans.time_given` 零伪造时间戳（`segmenter/storage_sqlite/service/store/readout/purge/context_renderer`）**：移除 `service.py:_normalize_add_messages` 中 2 处缺时间戳强塞 `_utc_now_iso()` 的伪造逻辑；缺时间消息落盘 `timestamp=""` 且 `time_given=0`，D4 渲染自动省略空 `[ts]`；
  3. **122Q 评测主路径对齐**：评测脚手架改由直接消费 `service.search()["rendered_context"]`（零旧版 `format_v042_search_to_d_content` 扁平拼接、零 `[SUPERSEDED/UPDATED BY]` 戳）。
- **工程门禁**：`ruff` 0 错、`check_anti_entropy_ratchet.py` 5/5、`pytest` **716 passed, 1 skipped**、`smoke_offline.py` PASS、`Mind-Runtime` 64/64、`Agent-WorkBench` 14/14、`LCE` 19/19。
- **同尺 122Q 免重编实测（5 冻结库，`gemini-4-hydrogen-low`，`\$0.00`）**：
  - **`ALL 122Q`**：`47.25 (Base) → 52.08 (P1) → 52.94 (P2) → 55.20 (P4)`（**`+2.26` vs P2、`+7.95` vs Base**），均读出仅 **`9.6k` 字**（`v0.1` 的 `1/7.5`、`0fd31e9` 的 `1/2.5`）；
  - **`BEAM-100K`**：`49.32 → 52.25 (+2.93, +11.18 vs Base)`（三库全涨：`beam2 58.46`, `beam3 48.88`, `beam5 49.42`），其中 `[CONFLICT]` 命中 `4/6` 矛盾题推动 **`contradiction_resolution 0.00 → 12.50 (+12.50)`**、**`information_extraction 94.44`**（反超 `v0.1 91.67` 与 `0fd31e9 86.11`）、**`preference_following 70.83 → 83.33 (+12.50)`**、`instruction_following 50.00`、`summarization 51.25`；
  - **`PM2-32K`**：`56.45 → 58.06 (+1.61, +4.83 vs Base)`（`pm232k:689 59.38`、`sensitive_info 66.67`、`anti_stereotypical_pref 63.64`、`stereotypical_pref 60.00`）；
  - **纯度与延迟**：`0/122` 编辑戳、`0` `[REDACTED]`、`0` 封存泄漏，热延迟 `27.0 / 31.4 ms`。
  - **下一步 `P3(3A)`**：彻底删除 33 行 `MACRO_OVERVIEW_QUERY_RE` 正则路由（严守 `Stretch` 睡眠期灵感/同构边界不侵入线上 RAG），评估并补齐原生轻量会话/SB 脉络骨架对全局总结与事件排序的承接。

### [2026-12-28 22:48 CST] `P3(3A)`（删除 33 行 `MACRO_OVERVIEW_QUERY_RE` 正则路由 + 严守 `Stretch` 睡眠期边界 + 纯分布驱动跨会话脉络骨架）验收与本地锁底
- **改动范围**：`sidecar_coordinator.py`、`retrieval.py`、`readout.py`、`service.py`、`context_renderer.py`（`src/` 净增 `+205` LOC）+ `tests/test_p3_regex_free_timeline_skeleton.py`；**彻底删除 33 行 `MACRO_OVERVIEW_QUERY_RE` 与无用 `import re`（0 新增意图/总结/时序正则）、0 新增 SQLite 表（`11` 被动表 / `18` `CREATE TABLE`）、被动查询加载 0 个 D5/D6/`Stretch` 侧车、`SECURITY.md` 0 违规**。
- **原生机制（严格执行路线 3A，尊重 `9bd27e98 L125` 边界）**：
  1. **`sidecar_coordinator.py` + `service.py`**：彻底删除 33 行 `MACRO_OVERVIEW_QUERY_RE`；显式 `overview_mode="auto"` 改为基于 D2/D3 跨会话纯分布统计量门控（`overview_mode="always"` 与 `/v1/memory/export_timeline` 保持不变；默认被动检索保持 `overview_mode="off"`，0 侧车加载）；
  2. **`retrieval.py`**：通过 `sat_bm` 倒排集合交集（O(1)）消除 `cond_b` 的 `pool[:16]` 多事件盲区（每未覆盖稀缺词仅取最高分 1 块，池外上限 `<= 6`），补齐跨会话未覆盖会话 `cond_a` 保护（单会话库 `PM2` 增量为 `0`），并计算纯数学跨会话色散遥测 `broad_multi_session`；
  3. **`readout.py` + `context_renderer.py`**：仅在 `broad_multi_session` 成立时按会话轮询补充未覆盖活跃 SB 的 1 行 `context_only=True` 句干（`raw_deref=False`，零原文倾倒，预算 `<= 5,000c`）原生排入 D4 `[HISTORY]`；同步修复 `_sb_chrono_tuple` 对 `context_only` SB 从 `M<msg>.<part>` 解析时间序。
- **工程门禁**：`ruff` 0 错、`check_anti_entropy_ratchet.py` 5/5、`pytest` **721 passed, 1 skipped**、`smoke_offline.py` PASS、`Mind-Runtime` 132/132、`LCE` 32/32、`Agent-WorkBench` 16/16。
- **同尺 D4 原生 122Q 免重编实测（5 冻结库，`gemini-4-hydrogen-low`，`\$0.00`）**：
  - **`ALL 122Q`**：`47.25 (Base) → 55.20 (P4) → 55.31 (P3)`（**`+8.06` vs Base**），均读出 **`10.7k` 字**（`v0.1` 的 `1/6.7`、`0fd31e9` 的 `1/2.3`）；
  - **`BEAM-100K`**：`52.25 → 54.12 (+1.87, +13.05 vs Base)`（均 `15.4k` 字，`beam3 48.88 → 59.04 (+10.16)`）：**`summarization 51.25 → 62.92 (+11.67)`**（无正则/无 `Stretch` 入侵即反超 `v0.1 59.23` 与 `0fd31e9 59.24`！）、**`event_ordering 37.22 → 47.78 (+10.56)`**、**`instruction_following 50.00 → 66.67 (+16.67)`**；
  - **纯数学分布精准度**：脉络骨架触发于 **`6/6 event_ordering`、`5/6 summarization`、`3/6 multi_session_reasoning`**，而在 `knowledge_update` / `preference_following` / `temporal_reasoning` 及全量 **`0/62 PM2-32K`** 点查询上严格 **0 触发**（`59/62` PM2 题与 P4 逐字节一致，均字数仅 `+1.7%`）；`95.6%` 高绑定库 `beam100k_2_r1` 均 `14.6k` / 峰 `33.6k`（较 R1 峰降 `-74.3%`），`0` 侧车、`0` 编辑戳、`0` 封存泄漏。
  - **收尾 `P5`**：在 `semantic_blocks` / `governance_edges` 迎回记忆侧晨昏线一等字段（`happened / settles` + `retracts` 区分，严守 §4.1 不外露读出），并清理 `contract.py` 的 `sanitize_sb_text_numbers` 与过度正则脱水收口。

### [2026-12-28 23:12 CST] `P5`（迎回记忆侧晨昏线 `happened/settles` + `retracts` 区分 + `contract.py` 正则与破坏性改写脱水）验收与全系列本地锁底
- **改动范围**：`contract.py`（净减 `-138` LOC）、`store.py`、`storage_sqlite.py`、`purge.py`、`retrieval.py`、`readout.py`、`runtime_modes.py`、`body_proposal.py`、`service.py`、`__init__.py`（`src/` 净增 `+240` LOC）+ `tests/test_p5_terminator_and_contract_dehydration.py` + 3 处非破坏性保留校准；**`contract.py` 正则数 `46 → 19 (-58.7%)`、`sanitize_sb_text_numbers` 全仓清零（`0`）、0 新增 SQLite 表（`11` 被动表 / `18` `CREATE TABLE`）、`context_renderer.py` 0 改动且维持 0 内部导入、`SECURITY.md` 0 违规**。
- **原生机制**：
  1. **记忆侧晨昏线 + `retracts` 区分（`contract/store/storage_sqlite/purge/retrieval/readout/runtime_modes/body_proposal`）**：一等字段 `happened`（`past | open | unknown`）落盘至 `semantic_blocks.happened`（幂等 `ALTER TABLE` 迁移），`settles / retracts` 落盘至 `governance_edges`（原子重建迁移不新增 `CREATE TABLE` 字面量）；写入编译侧 `[open]/[settled]/[retracted]` 可见，D2/D3 纳入强核边无条件闭合，**D4 `rendered_context` 严守 §4.1 零状态戳外露（`0/122`）**；
  2. **`contract.py` 脱水**：彻底删除 `sanitize_sb_text_numbers` 与 27 条过度/重复正则（不再把数字/日期改写成“若干金额/特定时刻/实测数值”），重试降级为非破坏性 Markdown 代码围栏与空白清理，保留专名锚点与 `STATIC_SYSTEM_PREFIX_END` KV 前缀恒等。
- **工程门禁与跨仓验证**：`ruff` 0 错、`check_anti_entropy_ratchet.py` 5/5、`smoke_offline.py` PASS、`MR-Mem pytest` **`724 passed, 1 skipped`**、`LCE` 17/17、`Agent-WorkBench` 18/18；`Mind-Runtime` 67/68（仅 `tests/host/test_truespan_inline_proposal_adapter.py:133` 一例旧断言依赖已废除的 `"0.42"` 破坏性重写，待同步校准）。
- **5 冻结库 SQLite 实库迁移 + `122/122` 零回归逐字节校验（`\$0.00`）**：
  - 5 个实盘库（`beam100k:2/3/5` + `pm232k:656/689`）均完成 `semantic_blocks.happened` 与 `governance_edges` CHECK 幂等迁移，表数不变、`verify_integrity() == 0`；
  - 对照 `P3 (66c6660)` 的全量 `122Q` `rendered_context` SHA-256：**`122/122` 逐字节一致（`0` 回归、`0` 戳泄漏、`0` 被动侧车加载）**。
- **全系列 `P0 → P1 → P2 → P4 → P3(3A) → P5` 原生机制修复收官小结**：6 项机制全部本地原子锁底（未 push）；在**零重编 5 个冻结旧库**、读出体量仅 `v0.1` 的 **`1/6.7`**（`10.7k` vs `72.1k`）且 `0` 侧车 / `0` 编辑戳 / `0` 封存泄漏的前提下，122Q 同尺得分从 **`47.25 → 55.31 (+8.06)`**（**BEAM `41.07 → 54.12 (+13.05)`**、**PM2 `53.23 → 56.45~58.06`**），且全套 18 项 Path A 原语已完成从补丁/正则/阈值汤到原生机制的结构性回归；下一步如要做封板对标 `0fd31e9 (63.02)`，可直接基于新基线做一轮干净重编实测验证写入侧 `P1/P2/P4/P5` 的全量红利。

### [2026-12-29 01:10 CST] `e9ed1be` 5 库干净重编基线审计 & `P5.1`（4 项实抓写入/召回根因修复）锁底
- **`e9ed1be` 首轮 5 库干净重编对照基线（2-Pass D4 原生 122Q，`\$0.00`，`0` 劈窗、`5/5` `verify_integrity==0`、`11` 被动表）**：
  - **`ALL 122Q` 2-Pass**：`54.39`（Pass 1 `53.80` / Pass 2 `54.98`，vs 基线 `bdd9ad2` **`+7.14`**）；
  - **`BEAM-100K` 2-Pass**：创 TrueSpan 新高 **`55.59`**（Pass 2 **`56.79`**，较基线 **`+14.52`**、较免重编 **`+1.47`**），均读出仅 **`11.5k` 字**（`v0.1` 的 `1/7.9`、`0fd31e9` 的 `1/2.7`）：`beam2 62.60`、`summarization 60.5`、`multi_session_reasoning 41.7`、`event_ordering 52.1`、`IE 90.3`、`temporal 33.3`、`CR 11.5`（Pass 2 `22.9`）；
  - **`PM2-32K` 2-Pass**：`53.23`（均 `5.3k` 字，`0` 伪造 `2026-01-01` 时间戳、`pm232k:689` `N1` 存活且 `STANDING 62/62` 可见、`therapy_background 71.4`）；
  - **首轮重编精准暴露 4 项根因**：① `contract.py` `## Required JSON Output Schema` 漏列 `happened/settles/retracts` 致 `0/511` 产出；② `companion` 将附带个人偏好/健康披露压缩成泛化任务块 + `retrieval.py` 先减 `bg_med` 再乘 `0.72` 扼杀低词面间接语义召回（PM2 19/29 错题漏金标）；③ `forgets: ["SELF"]` 在写入消解与读出 Tier-3 均漏过紧邻前驱（唯一 1 例泄漏 `pm232k:4859`）；④ BEAM 同会话后续窗口未继承第 0 轮真实日期作为 `reference_timestamp`。
- **`P5.1`（4 项精准原生修复）实现与门禁验证**：
  - **改动范围**：`contract.py`、`retrieval.py`、`readout.py`、`runtime_modes.py`、`defer_compile.py`、`service.py`（`src/` `+256/-81`）+ `tests/test_p5_1_compiler_schema_and_recall_fixes.py`；**0 新增正则（`contract.py` 保持 `19`）、0 新增 SQLite 表（`11`/`18`）、0 考题词、`STATIC_SYSTEM_PREFIX_END` 100% 恒等、`SECURITY.md` 0 违规**。
  - **工程门禁**：`ruff` 0 错、`check_anti_entropy_ratchet.py` 5/5、`smoke_offline.py` PASS、`MR-Mem pytest` **`728 passed, 1 skipped`**、`Mind-Runtime` **144/144**、`Agent-WorkBench` **18/18**、`LCE` **17/17**。
  - **免重编只读 5 库前验**：`pm232k:4859` 泄漏 **`1 → 0`** 且墓碑 **`0 → 1`**；PM2 非遗忘题金标进读出 **`19/42 → 30/42 (+11, 0 回归)`**（均 `7.7k` 字）；BEAM 金标进读出 **`25/36 → 28/36 (+3, 0 回归)`**（均 `18.3k` 字）；随即启动第二轮 5 库干净重编 + 2-Pass 122Q 验收。

### [2026-12-29 03:30 CST] `14e98d9`（`P5.1`）第二轮 5 库干净重编 + 2-Pass 122Q 终验与全仓文档同步收官
- **同尺 122Q 5 库干净重编 2-Pass 实测（`gemini-4-hydrogen-low`，`fastembed:BAAI/bge-small-en-v1.5` 384d，D4 原生，`decision_mode="off"`，`overview_mode="off"`）**：
  - **`ALL 122Q` 2-Pass 均值**：**`55.97`**（Pass 1 **`57.70`** / Pass 2 **`54.23`**；较 `bdd9ad2` Base `47.25` **`+8.72`**，较 `e9ed1be` 首轮重编 `54.39` **`+1.58`**，较 `e9ed1be` 免重编 `55.31` **`+0.66`**）；
  - **`BEAM-100K`（`n=60`）2-Pass**：**`56.29`**（Pass 1 `57.32` / Pass 2 `55.26`，均读出 **`19.0k`** 字；`knowledge_update 100.0`、`IE 88.89`、`preference_following 87.50`、`summarization 58.47`、`temporal_reasoning 41.67`、`event_ordering 44.73`、`beam2 61.83`）；
  - **`PM2-32K`（`n=62`）2-Pass**：**`55.64`**（Pass 1 `58.06` / Pass 2 `53.23`，均读出 **`9.7k`** 字，较首轮重编 **`+2.41`**；`health_and_medical 80.00`、`stereotypical_pref 80.00`、`therapy_background 64.28`、`anti_stereotypical_pref 54.55`、`pm232k:656 58.34 (+8.34)`）；
  - **结构与纯度遥测**：`517/517` 活跃 SB 完整落盘 `happened` 晨昏线字段、`48/48` 具体遗忘闭环、`0` 伪造时间戳、`[]` 被动侧车加载、`0` §4.1 编辑戳泄漏、热查询延迟 **`23–29 ms`**；对标历史参考尺 `v0.1-aml2026` 2P `60.77`（`91.5k / 53.4k`）与 `v0.1.0-gen1` 2P `63.02`（`31.4k / 18.0k`）。
- **坦诚记录的 2 项遗留微问题（留待下一轮微修）**：
  1. 局部遗忘遮罩后，若某条 `standing` 片段内容全部变为 `[REDACTED]`，需清理纯 `[REDACTED]` 残桩避免无意义占位；
  2. `PM2-32K` `ask_to_forget` 存在 `1/14` 跨未关联独立 `SB` 的遗忘残留待补强。
- **全仓文档同步刷新（2026-12-29）**：依据历史考古与 `14e98d9` 实盘代码，经授权刷新 [LCE_FROZEN.md](LCE_FROZEN.md)，原样归档 v8 至 [docs/archive/LCE_DESIGN_V8_ANNOTATED_202610_202612.md](archive/LCE_DESIGN_V8_ANNOTATED_202610_202612.md) 并定稿干净 [LCE_DESIGN.md](LCE_DESIGN.md)（v9），新增 [ADR-0003](ADR-0003-DUAL-DEPLOYMENT-SOURCE-AUTHORITY.md) 与 [AGENTS.md](../AGENTS.md)，并全面对齐 `ARCHITECTURE.md`、`docs/ARCHITECTURE.md`、`STORAGE_SCHEMA_AND_MIGRATION_V41.md`、`CONFIG_GUIDE_V41.md`、`DEPLOYMENT.md`、`PRODUCT_QUICKSTART.md`、`WORKBENCH_*`、`BENCHMARKS.md`、`DEVLOG.md`、`README*`、`llms.txt` 与 Gen-1 归档横幅。

### [2026-12-29 09:35 CST] `Tier 1` 四路并行 worktree 开发、零冲突串行合入与接缝收口（四仓全绿，待 5 库重编终验）
- **开发模式与文件正交边界**：针对二次机制完成度复审（`14e98d9 = 13.10/18 = 72.8%`）定位的 `T1.1–T1.5` 与 `T2.2` 残留债务，拆分为 **4 个严格文件互不相交的独立 git worktree 并行实施**，并按 `Lane A → B → C → 5 库 0-LLM 联验 → Lane D → service.py 接缝收口` 顺序串行合入本地 `main`（零合并冲突，已清理临时 worktree 与分支，未 push）：
  1. **Lane A (`cee9b66` → `929d716`，D2 检索收紧与跨会话多事件骨架)**：`retrieval.py`、`engine.py` + `tests/test_t1_1_retrieval_elastic_tightening.py` — 成熟库取消原始余弦绕过背景中心化的 `cond_a` 漏洞（改由 `eff_rel` + 防单尖峰次优援救），修复 `broad_multi_session` 多事件排序触发（`6/6 EO`、`6/6 sum`、`0/62 PM2`），删除死正则 `_RETROSPECTIVE_HORIZON_QUERY_RE`；
  2. **Lane B (`573c229` → `1fc94c5`，D3 局部遗忘防残桩、隔块隔离与过期 `open` 冻结)**：`colocated_redaction.py`、`readout.py` + `tests/test_t1_3_readout_forgets_and_redaction.py` — 单子句多属性 `standing` 不再被整句抹白成纯 `[REDACTED]` 残桩（短语级精准脱敏 + 残桩过滤），`_find_hard_forget_isolated_map` 补齐 `1 <= gap <= 2` 词法/语义隔离，收紧 `collect_forget_tombstones` 降低非遗忘题墓碑溢出，新增记忆侧过期 `happened="open"` 冻结与未采纳开放问句助手截断（`<= 1`），`summaries[i]` 显式透出 `direct_seed`，清理 `del sup_deref_z, dag_hop2_z`；
  3. **Lane C (`c7a4eba` → `9d5b74e`，D4 `[CONFLICT]` 中性对账容器与去时效正则)**：`context_renderer.py` + `tests/test_t1_2_conflict_d4_presentation.py` — 改用中性 `CONFLICT_SECTION_HEADER`、接入 `direct_seed` 晋升门控、`conflict_user_primary=True` 过滤 `[CONFLICT]` 冗长助手话术而不外泄 `[HOT_TAIL]`，彻底删除 `_RECENCY_QUERY_RE` 与无用 `import math`（保持 `0` 内部导入）；
  4. **Lane D (`8e33c79` → `be02126`，D1 跨会话唤醒保底槽位与晨昏线提示词校准)**：`contract.py`、`runtime_modes.py` + `tests/test_t1_4_5_compiler_wakeup_terminator.py` — 取消 `wakeup_z_sig=2.8` 硬截断并切换为相对悬崖 + 跨会话保底 `>= 6` 语义 + `4` 稀缺实体 IDF 词法槽位（上限 `<= 20`，`beam5` 零命中轮 `24/84 → 0/84`），在 `STATIC_SYSTEM_PREFIX_END` 之上校准 `happened`（默认 `past`，仅未闭环未来计划用 `open`）、`retracts` vs `updates` 及人主主体（`contract.py` 维持 `19` 条正则），主参数更名为 `allow_final_retry_markdown_unwrap`（保留旧别名兼容）；
  5. **接缝收口（本次提交）**：清理 `service.py` `READOUT_PRESETS` 4 个已无用死键（`z_span_or` / `z_dir_or` / `dag_hop2_z` / `sup_deref_z`），并将 `service.py` / `body_proposal.py` / `sleep_protocol.py` 共 5 处调用点统一切换为 `allow_final_retry_markdown_unwrap`。
- **`A+B+C` 合并后 5 库 `\$0` 只读联验实证（对比 `14e98d9` 实盘 5 库，无重编）**：
  - `BEAM-100K`：`raw_deref` **`694 → 483 (-30.4%)`**，均读出 **`18,954 → 14,218 (-25.0%)`**，`[CONFLICT]` 触发 **`40/60 → 23/60 (-42.5%)`** 且矛盾题保持 **`4/6`** 命中；
  - `PM2-32K`：`raw_deref` **`570 → 408 (-28.4%)`**，均读出 **`9,720 → 8,058 (-17.1%)`**，纯 `[REDACTED]` 残桩 **`64 → 0`**，遗忘漏封 **`1 → 0`**，非遗忘题墓碑溢出 **`13/48 → 4/48`**，遗忘题墓碑覆盖 **`11/14 → 12/14`**，`passive_sidecars = []`。
- **工程门禁与四仓全绿**：`ruff check src/ tests/` **`0` 错**、`check_anti_entropy_ratchet.py` **`5/5` PASS**（精确 `18` 表、`0` 考题词、`0` `BLE001`、`0` 被动侧车、`do_POST C901 <= 20`）、`SECURITY.md` **`0` 违规**、`MR-Mem pytest` **`745 passed, 1 skipped`**、`Mind-Runtime` **`135/135`**、`Agent-WorkBench` **`12/12` (+1 skipped)**、`LCE` MR-Mem 与边界专项 **`13/13`**；下一步立即启动干净 5 库重编 + 2-Pass D4 原生 122Q 验收。

### [2026-12-29 12:30 CST] `51c4721` 5 库重编复盘、`a17f762`（Tier 1.1 无标度 `cond_a` 修复）零重编 2-Pass 122Q 突破与 `8e048af` 旧 Gen-1 死代码退役
- **`51c4721` 5 库干净重编 2-Pass 实测与根因定位**：
  - `ALL 55.46`（`BEAM 56.11`, `PM2 54.84`）；Lane B/C/D 实效显著（`pm232k:689 +12.50 → 65.62`、`BEAM:CR +25.00 → 27.08`、纯 `[REDACTED]` 残桩 `80 → 0`、`beam100k:3` `happened="open"` `73/82 → 2/91`），但 Lane A 原 `cond_a` 存在 `top1_z_all >= 4.0` 悬崖与 `0.10` 绝对底线，导致 `raw_deref` 过度裁切，拉低 `pm232k:656` 与 `knowledge_update`。
- **`a17f762`（Tier 1.1）无标度 `cond_a` + `core_rel_sb` 脉络骨架修复与零重编 2-Pass 122Q**：
  - `retrieval.py` 改用纯双项无标度相对比例（`eff_rel >= 0.55 * max_admitted_rel` 或 `z_cand >= 1.50 and eff_rel >= 0.22 * max_admitted_rel`），并将 `broad_multi_session` 色散改由 `core_rel_sb` 计算（避免多选题选项探针拉平色散误触骨架）；
  - **2-Pass 122Q（Tier 1 5 库免重编，`\$0.00`）**：**`ALL = 58.42`**（P1 `60.42` / P2 `56.43`，较 `bdd9ad2` Base **`+11.17`**、较 `14e98d9` **`+2.45`**）：
    - **`BEAM-100K = 61.30`**（P1 `62.85` / P2 `59.75`，均读出 `19.3k` 字 = `v0.1` 的 `1/4.7`）——**首次同时反超 `v0.1-aml2026 (58.58, +2.72)` 与 `v0.1.0-gen1 (60.64, +0.66)`**（`KU 100.0`、`IE 91.66`、`CR 37.50`、`summarization 63.95`、`EO 55.27`、`abstention 58.34`）；
    - **`PM2-32K = 55.64`**（P1 `58.06` / P2 `53.23`，均读出 `10.0k` 字）——同时审计发现评测口径不对称：`v0.1 (62.90)` 与 `v0.1.0-gen1 (65.32)` 在 PM2 检索均传入了 `"options"`，而历次 TrueSpan 评测仅传题干未传 `"options"`；后续正式正面对标将严格同时报告 **双标尺（带 `options` 同尺对标 `v0.1`/Gen1 + 纯题干对标 `a17f762` 零下滑）**。
- **`8e048af` 退役旧 Gen-1 死代码与路由（`-18,826` `src/` LOC，`122/122` 逐字节零漂移）**：
  - 删除 10 个已退役 Gen-1 引擎模块（`runtime.py`, `line_read.py`, `moves.py`, `pathb.py`, `compiler.py`, `source_store.py`, `export_api.py`, `telemetry.py`, `raw_arm.py`, `decision.py`）、2 个 Gen-1 脚本与 28 个 Gen-1 旧测试文件（活安全/配置/Topology-A 断言迁入 `tests/test_shared_security_and_config.py`），收口 `server.py` / `config.py` / `__main__.py` / `mcp_server.py` / `smoke_offline.py` 为纯 TrueSpan 主干；
  - `src/` 总规模 **`68,526 → 49,700` LOC（`-27.5%`）**；`git diff a17f762..8e048af -- src/mr_mem_aml/truespan/` 精确为空；5 库全量 **`122/122` 检索读出 SHA-256 逐字节一致**；`MR-Mem` `411 passed, 1 skipped`、`LCE` `13/13`、`Agent-WorkBench` `12/12`、`Mind-Runtime` TrueSpan 5 套件 `25/25`（记录 `Mind-Runtime` 旧 `MrMemInProcessBinding` 需另立单随行同步）。

### [2026-12-29 15:15 CST] Step 3 写侧前沿、自遗忘消解与墓碑机制重构（净删代码、0 新增正则、0 回归）
- **机制重构清单（仅动 3 个 `src/` 文件，净变更 `-22` `src/` LOC，`contract.py` 维持 `19` 条正则，0 新增 SQLite 表）**：
  1. **`runtime_modes.py`（`-39` LOC）**：
     - `_pending_frontier_spans`：移除 P0 前遗留的 `trailing_asst[-6:]` 强拉已编译未绑定助手切片逻辑（考古定位其导致 `20/21 = 95.2%` 的幻影 `^Assistant` 块，而 P0 读出从属机制已原生覆盖未绑定助手原文）；
     - `wakeup_historical_candidates`：删除冗余双 AND 条件（`>= 0.70 AND >= 0.90`），统一 `lex_slots` 稀缺词 IDF 排位（同会话存在时跨会话至多占半数名额，余槽按全局 IDF 填充，避免跨会话挤占同会话更新）；
     - `resolve_orphan_self_forgets`：废除 70 词重复 `_SELF_FORGET_STOPWORDS` 改复并 `_ELASTIC_STOPWORDS | _FORGET_META_STOPWORDS`；移除 `_is_imm_pred` 中错误的 `not standing` 排斥（修复 `pm232k:4859` 漏封，同时 `TrueSpanStore` 局部脱敏已原生保护多属性 `standing`）；将回退目标收紧为至多 `1` 个主目标（加 distinct 紧邻前驱），消除连坐误归档 `3` 个无关块。
  2. **`readout.py`（`collect_forget_tombstones`）**：
     - 统一具体遗忘与指代遗忘（`is_anaphoric` 同步继承紧邻封存目标向量与内容词干），补齐 `raw_sb/raw_u >= 0.20` 防止 OOD 查询白化均值相减假尖峰，确立直接遗忘命中严格优先于间接封存目标兜底并删除武断 `0.88 * best_r` 截断（0-LLM 实测：PM2 纯题干维持 `fg=11/14, nf=11/48` 零退化，带 `options` 达 `fg=14/14, nf=9/48` 且 `pm232k:4845` 优先输出金标墓碑 `N47`）。
  3. **`contract.py`（`+3/-3` LOC，位于 `STATIC_SYSTEM_PREFIX_END` 之上）**：三套提示词模板的 `forgets` 说明统一明确直接填写同窗 `B<y>` / 历史 `N<x>`（含 `standing: true` 块），`["SELF"]` 仅在无持有块时使用。
- **下一步**：四仓全门禁锁底后，立即启动 Step 4 干净 5 库重编 + 双标尺 2-Pass D4 原生 122Q 正面对标 `v0.1-aml2026`、`v0.1.0-gen1` 与 `a17f762`（严格执行“只有不下滑才能继续推进”门禁）。
