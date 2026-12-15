# 研究开发日志

MR-Mem 从 2026-09-29 开始独立开发。这份日志按时间记下每个阶段做了什么、定了什么、放弃了什么、为什么放弃。设计的权威文本在 [LCE_FROZEN.md](LCE_FROZEN.md) 和 [LCE_DESIGN.md](LCE_DESIGN.md)，实测数字在 [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md) 和 [CONFIG_GUIDE.md](CONFIG_GUIDE.md)，这里只写主线和取舍。

## 一条贯穿始终的原则

**原文是唯一权威，其余都是投影。** 编译出来的语义块（SB）、Line、段，都是对原文的理解，可能有错、可以修正，每个投影都要能沿索引追回原文。**推理过的不再推理**：对话发生时已经理解过一遍，编译只是顺带留下这次理解，读出时交出编译产物，而不是把大量原文丢给答题模型重新理解。后面几乎每一次取舍，都是在回到这两句话。

## 时间线

### 09-29 从 Mind Runtime 抽出来（PR #1）

MR-Mem 起源于 Mind Runtime 的记忆子系统（`main@18d9275`）。第一天把 MemoryCore、存储、投影、产品层逐个文件抽出，补齐测试和 CI，把 Memory 的写入、检索、Thread 归属迁进 MR-Mem。

### 10-01 冻结边界（PR #2、#5）

* **ADR-0001 sidecar 边界**：MR-Mem 不替代宿主的会话库。宿主已有持久历史时，原文权威留在宿主，MR-Mem 只持有编译出的语义记忆和派生的 Thread / LCE。

* 热启动清洗和 LCE 投影语义一起冻结。

### 10-02 Semantic Delta V1（PR #6–#11）

宿主通过 SourceRef 把已经接受的语义交给 MR-Mem：先定契约和严格校验，再做确定性闭包、原子写入、读取和冻结任务的恢复。PR #7–#11 合入；PR #6 是同一方向的早期版本，大部分内容已在后面几个 PR 里，没有单独合入。

### 10-03 canonical 投影，以及一次没有结论的 Point 实验（PR #12、#13、#15、#16）

* **canonical 投影（PR #12 M1、#13 M2，合入）。** "投影"指从已经接受的语义记忆（canonical）派生给下游用的视图。M1 给出只读的 SB 和 SB 之间关系的公开视图，发生时间、知道时间、被取代的时间各自来源清楚，编译中间产物不暴露给消费方；M2 让下游消费方（比如 LCE）可以持久登记成投影目标，登记时先补齐已有的 SB，之后新写入、关系变动、生命周期变化都会重新排队通知，并发修改时不会丢更新。这是后来 Thread、Path A 读 SB 的那一层接口。

* PR #15 锁定了"每轮一个 Point、实时窗口一个 Block"的编译架构和 V2 实施计划；PR #16 按这个架构做了 Point 侧车的对照实验，结论是 **NO-CONCLUSION**（上下文快照复位前后无法分出差异）。之后的设计把 Point 定为"当轮理解的副产品，只给 MR 本体用、不进 LCE"，LCE 只吃 SB。这两个 PR 没有合入。

### 10-09 生命周期时间（PR #17）

失效时间写进记录，按某个时间点回放生命周期时能看到当时的状态（合入）。

### 10-13 Path A：先重造、被审计、再移植（PR #18、#19、#20）

* PR #18 从零写了 canonical → Thread → LCE 和 Search 接口，局部 CI 通过；独立审计发现它重造了状态机、扩大了 Thread 的支撑累积、拆散了统一的读权威。随后发现 Mind Runtime 在 9 月已经实现了成熟 Thread → Path A 的组合。**结论：移植已有架构，不再重新发明。** PR #18 放弃。

* PR #19 记下当天的一次纠偏：一篇自写的长文、一份交易心得，可能本身就是已经成形的认知成果，不应只当成一个过于完整的 SB，也不应机械地要求"第二次交互"才算数；验证结论真假不是 LCE 的职责。这份记录的要点已经写进冻结定义和设计稿。

* PR #20 移植了宿主中立的 Path A 核心，作为 AML 分支的基础。

### 10-13 – 11-02 AML 2026 第二轮

[AML](https://github.com/Jasonatafricanow/MR-Mem/tree/feat/aml-20261013) 只比记忆系统本身：平台调用 Add 写入对话，再按题调用 Search，用平台锁定的模型答题、评分。我们给自己定的门槛是：**在开放数据上不能稳定胜过 P1（原文 BM25 + 向量 + RRF），就不参赛。**

* **10-14 – 10-16 定义 LCE。** Thread 在事情结束时成熟，不是"交互两次"；只有两条时间轴，都是消息的时间，内容里说到的时间是内容；只有一种 Line 结构，Thread 和 Path A 是晨昏线两侧；SB 跨多个 turn，是避免断章取义的最小完整意思，一条消息可以分进几个 SB；工作场景和聊天场景的 SB 装的东西不同。设计稿从 v1 迭代到 v8，编译提示词从 v3 到 v9。

* **10-26 读出第一版。** 原文命中 → 按索引找到 SB → 沿 Line 展开，加上原文片段。开发对话 29 题：18.0，高于原文检索 15.5、只给 SB 14.0。

* **10-31 定版。** 按话题切 SB，再切段、给收口的段写一次摘要；读出带段摘要和它的首尾位置；每条原文命中带出它的 SB（`hit_anchors`，58.5 → 60.1）。一批服务端加固：Search 里不在主线程算向量、重启后续编、每用户编译上限。

* **11-02 正式评测完成**：配置 `preview-1029`，31 小时 39 分，中途 7 次中断后续跑，编译约 ¥130、向量约 ¥5，初步平均 54.37。**11-19 平台复评后出榜：综合 59.78，第 26 名，记忆治理 D1、D2 均并列第 4。** 分项和复盘见技术报告 §4.1、§5.1。这个分数既不能证明 LCE 不行，也不能证明它比 P1 强：同一套题上没有 P1 的成绩，平台也不给逐题结果。按比赛规定，复盘只用本地公开数据，不碰评测数据。

参赛版本冻结在 `feat/aml-20261013`。

### 10-22 – 10-23 原生装配（PR #21，没有合入）

把 MR-Mem 装进 Mind Runtime 的工程线，在隔离副本里做：没接编译器也能跑（只存原文、可检索，健康检查报 degraded）；`NativeMemory` 让宿主保管消息，MR-Mem 只存来源引用、批次和编译结果，原文改动或删除会让对应的 SB 失效；把 Line 读出开放给 MR。方向和 ADR-0001 一致，但它基于 10-16 的代码，之后 AML 线上的运行时、编译器、原文检索都大改过，合并代价太大。**放弃这条分支，以后接 MR 时按当时的代码重做**，原实现保留在归档标签里。

### 11-02 – 11-08 赛后：三项测出增益的改动（已进 `main`）

1. **SB 顺着连线带出。** 检索找到的 SB 带上它投影的原话，命中的原文挂在它所属的 SB 下面。BEAM 100K 留出集上，标准证据以原话出现在读出里的比例 51.8% → 89.4%（P1 前 100 条为 79.4%）。

2. **时间戳植入。** 读出里的时间一律带年份；编译时，相对时间（"昨天""上周"）旁边写上对应的日期。LoCoMo 小集重编后，29 个带相对时间的 SB 有 28 个写上了日期（改写提示词之前，23 个一个都没写）。

3. **精准读出（11-08）。** 只有检索真正找到的 SB 带原话，沿 Line 补进来的步骤只给一行；段摘要只给这些 SB 所在的段，不再按相似度另取 60 条。开发集 29 题 37.1 → 43.1，两遍答题都稳定；BEAM 每题读出 10.5 万 → 6.7 万字，需要的信息基本没丢。

这期间也有没测出增益的：块号编进 SB、整份读出预算、会话日期只写一次、短历史全给、段摘要往下找、全局提纲。它们有的删了，有的留作默认关闭的开关，依据都写在配置说明的"试过没采用"一节。

### 11-08 起 `dev`：精准召回

目标是读出里只放和问题有关的东西，又不能为了去噪把真正相关的砍掉。每一步的数字在 `dev` 分支的配置说明里，这里只记方向：

* 原文命中不再固定取 30 条，按"不低于最高分的几成"截断：话题杂的历史能分清噪音，同一话题的历史分不开。

* 长消息按段落建索引，命中只挂命中的那一块；按共用词机械删段的做法放弃了。

* 决策模型给每条命中打分：只能砍最低的一头，门槛一高就会卡掉答案。

* 按设计让原文和 SB 两路在 SB 上合并打分，再沿结构取原话：方向对，同一话题的历史里仍有一处要改。

* 下一版编译：把人转述、转发的文字和人自己的阐述分开。

这些都是默认关闭的开关，分数还在噪声范围内，没有进 `main`。

### 12-06 外部真实语料烟测与读出卡口修复

一次外部 4,972 条跨月个人聊天语料（22 个自然日会话）的增量接入与跨周检索对账验证了编译归属与双向索引主干本身完好（漏掉的 5 类助手侧采分点中 95.2% 已在编译期挂入联合 SB）。排查期间作者按冻结原则逐一否掉了「往 SB 塞字面量槽位」「外挂可变已登记文件表」和「一刀切放开全量助手检索」三版扩架构方案，回查源码后只针对小数/千分号分词、联合块助手独有强命中排队与紧邻无主回复兜底、`standing` 常驻块 6KB 固定税（限长、按请求开关与 `compact` 紧凑档），以及增量坏窗 `deferred` 隔离与跨平台 TLS/Key 兜底做了最小修补。完整复盘见 [FIELD_POSTMORTEM_1206.md](FIELD_POSTMORTEM_1206.md)。

### 12-06 跨会话结算、真 `V_matter` 基准与视界门控证据森林合流

完成边界回正与 11 项确定性/并发/回放加固，落地跨会话显式状态结算（`settles` 稳定编号、源时钟防倒流、4 跳有界传递闭包、逐锚点去外壳 + `8+4` 稀缺实体分槽唤醒，4 并发实测误结算 `0/9`、原子结算与送达均 `100%`）。在真 `V_matter` 重编库上完成 6 臂 × 2 遍 × 122 题（1,464 次判分）对照：主干 `arm1_dev` 全集 `59.93`（对 `p1` 统计显著 `+9.48 ± 3.06`）；经 14 变体单开关消融后将初版 3B/3C 精修为 `v2`（加性垄断缓解 MMR、首行子句 + 向量确认遗忘密封、仅采纳陷阱收紧问句助手挂载、CSLS + 2-hop Kruskal 无毛球证据森林 + `200K` 字符视界门控、按 `(user_id, user_generation)` 缓存提速 `>7.6×` 与 `0.65×` 收紧 1-gap 桥接），并与 `ba931e4` / `7352e3f` 正交合流进 `dev`（PM2 `ug 62/85, ag 60/85, 0` 误封；BEAM `sup 85/99, spec 43/43, ag 12/49`；开发 4 集 `det33 33/33`、体积压缩至 `25.4k` 字）。详见 [SELECTIVE_READOUT_AND_FOREST_1206.md](SELECTIVE_READOUT_AND_FOREST_1206.md)。

### 12-07 内核原语对齐、弹性读出局部极值与转向编译攻坚

围绕「金标送达已高、端到端答题仍锁在 60 分平台」的分水岭，在 122 题两遍配对主实验室（`gemini-4-hydrogen-low`，`decision` 关闭，`MDE = 4.7` 分）完成 Stage B 单用户严格时序串行重编与 15 臂系统对照。四项改动跑出实证正收益并定格为 `Arm 10b`（全集 `59.93 → 63.02`，对 `p1` 达 `+12.56 ± 2.92, t=+4.30`；`BEAM-100K` 首破 60 达 `60.64`，对 `arm6` `+4.66 ± 2.20, t=+2.11`；`PM2-32K` 达 `65.32` 且均字数压至全臂最短 `18.0k`）：① 编译提示词剥离 `holder/stance` 写入税并保底 4 个历史完结事实词法唤醒槽（BEAM 34 窗 `100%` 零重试，裸数字率 `1.86% → 0.76%`）；② `forgets` 接入内核 `MemoryLifecycle.ARCHIVED` 与紧邻 `seq+1` 助手回声物理封存，配合上游 `pre_seal_hits` + `ARCHIVED target_mid` 按需单条第三人称墓碑，达成 14/14 遗忘题零原话泄漏并消除选择题无墓碑 `25%` 盲猜退化；③ 区分单向状态演进（`updates` → `TenseStore.settle`，知识更新保持 `100%`）与不可逆历史矛盾（`contradicts` → 内核 `CommittedMemory.contradicts_memory_ids` 双活），并设立零内部状态戳的独立 `CONFLICT` 对账容器（零重编令 BEAM 单集跳涨 `+2.57` 分）；④ `PROFILES["elastic"]` 有向无倒灌闭包与 `cond_c` 强边门控（兄弟分支倒灌 `57/60 → 0/60`）。

同期实测证伪并清理了 7 条路径：固定字数上限（`Arm 7 = 57.89`）、选择题盲封遗忘墓碑（`Arm 8 = 56.80`）、Python 事后粘合 `ANALYSIS: same` 的 `_cohabit_merge`（42 窗触发 `0/0` 次，已净删 156 行）、常规事实问答开 `V_logic`（漏检项命中 `0/25`）、对着无原文 `STEPS` 句干催促 Step 1 猜细粒度矛盾（`Arm 9c = 61.71`）、裸余弦扩池 `K=30/36`（`Arm 10 = 59.79`，`+60%` 膨胀稀释信噪比）与读出侧截短同段 `after`（`Arm 11 = 61.03`，击穿知识更新满分）。四个正交方向微扰均回落与零残差五桶账本共同确认读出侧已达当前编译库的可见极值；下一阶段先以强模型 `P1-H` 校准 Flash/Pro 答题上限，再转向上游编译期破除 `STEPS` 只读短原话数值盲区与 Step 2 单窗 `20–40 SB` 超级巨段。完整数据与路线图见 [KERNEL_REALIGN_AND_READOUT_PARETO_1207.md](KERNEL_REALIGN_AND_READOUT_PARETO_1207.md)。

### 12-08 – 12-09 第一代封板（`v0.1.0-gen1`）：证据交付定界与减法收口

在 `Arm 10b`（`63.02`）之后多个平面微调方向接连回落的背景下，封板前用三组正交实验把第一代系统的能力边界、裁判公信力与公开基准噪底彻底算清：

1. **裁判零信任审计**：确认 `PM2-32K` 为零截断确定性正则判分（`248/248` 零异常，抽样 `62` 题与 `Carbon-Medium` 独立语义复核 `62/62` 一致），`BEAM-100K` 为分项 Rubric 核验；主实验室 `Hydrogen-Low` 裁判重判自洽率 `98.4%`（`120/122`），与 `Carbon-Medium` 强裁判在 `366` 份答卷上一致率 `94.0%`（`344/366`），相对净增益无显著偏移（裁判 `DiD = -0.92 ± 0.72, t = -1.28`）。

2. **`2×2` 强弱答题模型正交校准与残差尸检**：锁定同一套编译产物、读出文本与裁判，`{P1, LCE} × {Hydrogen-Low, Carbon-Medium}` 四格两遍均分为 `50.45 / 58.58 / 63.02 / 70.47`。轻量模型挂接 LCE（`63.02`）追平并略高于强模型裸读 `P1` 原文（`58.58`，差值 `+4.44`，接近实验室 `MDE = 4.7` 阈值）；强模型下 LCE 净增益仍稳守 `+11.89 ± 3.46 (t = +3.44)`，交互项 `DiD = -0.68 ± 3.12 (t = -0.22)`，证实结构化状态治理与底座推理能力严格正交。对 `LCE-H` 剩余 `29.53` 分失分逐题尸检后确认：`20.10` 分（`32` 题，占残差 `68.1%`）系公开集语料事实缺失、时间锚点歧义与开放题八股句式税，公开集真实可解上限约为 `79.90` 分——按该上限折算，弱模型 `Hydrogen-Low + LCE (63.02)` 捕获可解空间的 **`78.9%`**，强模型 `Carbon-Medium + LCE (70.47)` 捕获 **`88.2%`**；真正属于记忆侧的残差仅剩 `9.43` 分（读出截断 `6.92` 分、跨窗漏标 `contradicts` 边 `2.51` 分），且 `B3` 全部 `19` 处真实漏召金标在编译库中 **`0/19` 漏编**，全部卡在平面混合检索排名断崖（`8/19` 落于 30 名外，`10/19` 卡在相对分 `0.55–0.72` 灰区，中位 `relR = 0.590`）。

3. **证伪止损与减法合入 `main`**：同期试图在平面框架内继续抠分的 `T1-1` 编译提示词加码（`Arm 12a/12b = 58.78 / 57.60`）、`T1-2` 读出微调（`62.70`）与 `Arm 13` 零重编四模块组合（`59.54`，期间揪出并回滚了 `ff4c8d8` 删去 `not sb_to_part` 造成的 `PM2` 静默跌分回归）全部证伪止损。`c91ed2d` 恢复相对 `Arm 10b`（`e291948`）的 `122/122` 逐字节零差异，`d8a0a40` 净删 `-842` 行被证伪的 `T1-1` 死代码分支，将三份默认运行配置统一升级为 `PROFILES["elastic"]`（保留 `told_finds: false` 与 `readout_tokens: 110000`），携 `494/494` 单测、双阶段安全加固、6 层 `as_of` 时间截止防线、零 API `telemetry`、`policy_profile` 解耦与 `HostMemoryEngine` 原生宿主接缝正式合入 `main` 并打标 `v0.1.0-gen1`（[LCE_FROZEN.md](LCE_FROZEN.md) 保持 `0 diff`）。详见 [CEILING_CALIBRATION_AND_GEN1_CLOSURE_1208.md](CEILING_CALIBRATION_AND_GEN1_CLOSURE_1208.md)。

### 为什么在此处封板转向：卸下 AML 工程妥协，回归九月—十月原始认知架构

如果不把时间轴拉回 2026 年 9 月和 10 月中旬，很容易把 `v0.1.0-gen1` 误读为 LCE 的全部形态，把下一阶段误读为“给问答检索器再加几个召回模块”。事实恰好相反：**LCE 真正的顶层架构在 9 月至 10 月中旬已经完成设计与核心原语验证；10 月中旬切入 AML 竞赛至第一代封板，是为了适应竞赛接口与静态问答基准而主动做出的阶段性工程收窄与妥协。**

#### 一、九月—十月中旬已经定型的原始架构（我们真正要解决的问题）

在 Mind Runtime `ADR-0028 / ADR-0034`、独立 LCE（`09-06` 至 `09-28` V1 闭环）以及 10 月中旬 [LCE_DESIGN.md](LCE_DESIGN.md) 初版中，系统立项的核心命题是**长寿命 Agent 的经历如何沉淀为可增量继承的认知结构（“只对增量做推理 / 推理过的不再推理”）**，其原始设计包含五个环环相扣的支柱：

1. **三时间尺度增量认知闭环与认知优先读出**：`StateBar` 管当下仍成立的短期状态，`MR Memory` 管经准入的历史证据，`LCE` 管跨时间编译出的理解（`Worktree → Baseline HEAD`）。历史 `M1..M3` 一旦沉淀为已接受基线 `B1`，新证据 `M4` 到来时的认知起点是 `B1 + M4 → B2`，而非重读 `M1..M4` 原文重头推导；向外读出优先交付**已接受的适用认知基线 + 本轮所需最小原文增量**，并且严格区分“出处版本增长（复述/重读）”与“有效独立认知支撑增长”，防止派生认知自我引用成新事实。

2. **双速非对称运行与在线零额外调用**：在线交互由宿主 `Body` 在回复当轮顺带产出类型化语义提案（`ADR-0034`），显性推进线索成熟后直接经 `Path A` 免重推交接；长窗口编译遵循“稳定前缀 + 追加原文复用 KV 缓存 + 自然断点翻页即压缩”（设计稿 `§1.6 / §4.7`），并按认知形态区分**工作决策场景**（按“Agent 汇报情况 → 人的反馈决策”切块，承接边锚定被执行的决定）、**成形长文/交易心得**（`PR #19` 直接作为已结晶认知结构编译内部逻辑线）与**日常聊天场景**。

3. **“向量几何更新在前、结构成熟才触发语义解释（Vector-first, LLM-last）”的慢路径发现**：休眠/空闲期的 `Path B` 不重扫全库，也不为每个新点或每对候选边调 LLM（`09-12 Research Route Correction`，可选挂接轻量 `DecisionModelPort` 作推理成本闸门）。点到达先进入高维空间做廉价局部结构更新（`09-27 A4-R` 持续互近邻与偏序轨迹：无 45 天硬时间桶、无全局凝聚度门槛、允许一证多线与漂移重连，数周后新线索 `C` 到来可唤醒桥接旧孤点 `A` 与 `B`）；待结构越过成熟阈值后，经**去中心化多维 Pareto 证据收敛**（5 维支撑剖面无加权竞争，不可比即停在合法 `UNRESOLVED`，严格分离 `Temporal UNKNOWN` 与 `Semantic UNKNOWN`）认定身份，再做受限语义解释。

4. **从点、线走向立体“面”与未来可证伪推演**：在点（满足“盖住原文可功能等价重构原意、对比粒度可分”的 `SB`，`09-25` 冻结）与线之上，早期 `SurfaceRuntime` 已实现跨 Line 分支的**平移不变、弧长重采样轨迹形状比对**（针对过程关系同构 `R(A, B) ≈ R(C, D)` 而非单点相似 `A ≈ C`），并在 10—11 月完整定义了三类“面”（同域并行逻辑面、跨域同构过程面、同域同类独立事件复现面）；下游除被动历史理解外，还产出主动 **`InspirationMaterial`**（未决局部关联 + 已支撑前缀 `A → B → C` 向未来可证伪延伸 `→ D?`），配合唯一拒绝账本（设计稿 `§3.3`，严格区分“否认推导 `A+B ↛ E`”与“否认结论 `E` 本身”）。

5. **双时间轴与晨昏线的时空动力学约束，以及高阶逻辑逆向基准**：`09-12` 至 `10-16` 已确立“语义连续性定义认知单元边界，时间顺序约束认知演化方向”——双时间轴（`occurred_at / known_at`）与扫过整张图的晨昏线（亮侧进行时 `Thread` / 暗侧完成时 `Path A`）是防止静态向量空间平铺坍缩的正交物理坐标。评测上早在 `09-11/12` 就设计了以作者自有深度文章为黄金靶标的 **`Author-Logic Benchmark V2` 四级逆向重建阶梯（`T0 → T1 → T1.5 → T2`，显式将时间/推理深度作为结构恢复的 Alpha 脚手架验证）** 以及成文前真实历史的 `Level 2 / Level 3` 前瞻结构浮现测试。

#### 二、为了 AML 竞赛与静态 QA 调优做出的五项工程妥协，以及第一代的真实遗产

10 月中旬进入 AML 赛道后，平台协议只有无状态离线写入 `Add` 与单轮检索 `Search`，且明令禁止 `Search` 返回合成结论、锁死外部单轮答题模型。为在赛制内打穿基线，系统主动做了五处妥协：

1. **读出妥协**：挂空 `Baseline` 已编译认知消费（`lce=None`），退回纯证据片段拼装（`line_read`），把 `SB` 削薄为检索路标，每次问答仍靠答题模型现场重读几万字原文；

2. **编译与场景妥协**：放弃 `Body` 在线顺带产出与 KV 缓存翻页，退回无状态定窗双调用批处理，把工作决策、自写长文与闲聊压平为单一聊天模板（留下在线 `1.02–1.05 SB/turn` 碎片化未解），并额外引入“段（Stretch）”作为长历史局部召回的工程折中；

3. **空间连线妥协**：搁置“点先入高维空间、结构成熟再触发 LLM”，改为每窗让编译器在局部文本候选表里平面挑 `after` 边（导致闲聊易串成单线、真实跨会话编码项目 124 个 SB 碎成 62 块）；

4. **`Path B` 妥协**：9 月整套慢路径引擎（`A4-R` 轨迹提议、多维 Pareto 收敛、`Worktree / Baseline`、轨迹形状 `Surface`、`Inspiration`）留作第二阶段未迁，现行 `mr_mem_aml/pathb.py` 仅是服务超长问答的查询时静态证据森林与单点稀疏 `V_logic`；

5. **存储与评测标尺妥协**：宿主键控 `SourceRef` 零复制让位于内置 `AMLSourceStore`，评测标尺退化为单轮合成闲聊事实查找（`BEAM / PM2`）。

看清这五处妥协，才能准确评价 `v0.1.0-gen1` 的历史价值：**这两个月的工程收窄没有白费，它把 9 月原型里最欠缺的“真实脏语料下的原文唯一权威、双向精准块指针、单层相对时间锚定与晨昏线状态治理内核（`updates` 单向结算 / `contradicts` 双活对账 / `forgets` 物理封存与按需墓碑 / 人侧权威）”锤炼到了可解上限 `88.2%` 的工业级可靠度。** 但 `Arm 7–13` 与 `T1-1` 的连续证伪也同时证明：在这套“平面找边 + 单轮原文搬运”的妥协框架内，潜力已经榨干。

#### 三、第二代（`dev`）的两步走：在第一代证据底座上迎回完整架构

释放 `dev` 开启第二代，核心任务是**保留第一代锤炼出的证据权威与时间状态内核，逐项卸下 AML 工程妥协，把九月—十月的立体空间与增量认知架构真正合龙**：

1. **架构升级：双子空间高维几何放置、时空动力学演化与真 `Path B` 回归**

   * **重启双子空间与“点 → 线 → 三类面”立体表征**：把双子空间从“单点两路检索分槽”还原为对高维认知空间的立体解耦——先恢复 `SB` 的完整局部语义重构力与合理粒度（含工作决策与自写长文场景，并按 `09-11` 三层归因检验切分粒度对跨域桥接 `A -- C1..C3 -- B` 的保护），用 `V_matter` 锚定具体事项演化，在 `Line` 推进变换序列而非孤立单点上刻画过程关系同构 `R(A, B) ≈ R(C, D)`（衔接 9 月弧长重采样轨迹形状 `Surface`），并落地三类“面”（特别是承接同类独立复现事件、为 `Line` 卸下松散关联负担的第三种面，以及自下而上涌现的嵌套 `Tree`）。

   * **以双时间轴与晨昏线驱动“Vector-first, LLM-last”的空间生长**：恢复“新点先按向量在非排他局部空间安放、结构成熟才触发受限语义解释”的纪律；把 `occurred_at / known_at` 双时间轴与晨昏线作为高维空间的正交时间相位坐标，驱动跨周孤点稀疏重连（`A + B ← C`）、多维 Pareto 收敛认定、`Worktree → Baseline` 增量认知优先读出（真正兑现“推理过的不再推理”）、新证据触发的认知回滚与唯一拒绝账本，以及休眠期面向未来的可证伪 `Inspiration` 推演，并与 Mind Runtime 在线 `Body` 顺带语义提案及 `ADR-0036` 统一接缝闭合。

2. **评测升级：重启九月自有高阶逻辑基准并扩展为私有真实纵向测试集（预留脱敏开源）**

   * 告别单一合成闲聊事实问答标尺，重启并升级 `09-12 Author-Logic Benchmark V2`（自有深度文章 `T0 → T1 → T1.5 → T2` 逆向结构重建阶梯，显式检验时间作为 Alpha 维度的结构恢复增益，以及成文前历史的 `Level 2 / Level 3` 结构浮现评测），融合跨月真实研发会话、量化交易策略演进/复盘与多周个人对话，建成**私有真实纵向认知测试集**。

   * 严格遵循“先在完全掌握真实因果与逻辑脉络的自有熟悉材料上跑通机制、抓到真 Alpha，再去陌生数据验泛化，最终才对 `main` 做减法”的纪律；待机制验证成熟后，配套拓扑保真的隐私实体脱敏清洗流水线，构建开源纵向认知演化基准。

### 12-09 阶段 C 上游粒度死因对账与单层 `TrueSpan` 四条编译契约

对本机全部存量 SQLite 编译库的零 API 粒度扫描确认：第一代所有在线编译库（含 `Stage B / C / T1-1`）仍有 `95.5%–97.0%` 停留在“一轮一 SB”碎片态，研发线 `work_b2` 甚至出现 `28.2%` 无用户锚点的纯助手块（`Active_NS/H = 2.508`）。逐行回查 `moves.py` 与 `compiler.py` 锁定四处机制死因：① `12-06` `V_logic` 提示词明令同一桩事内推进新论点或每次“回 M3”均另起新块，且 `_guard_sources()` 在 `interleaved=False` 下硬截一切跨轮归并；② 官方示例 `"turns": "M1-M3"` 跨消息简写与 `assistant_head=600` 段落拍平机制暗中退回整条长助手回复全挂；③ `agent_steps=True` 允许连续工具排查输出独立成块；④ `ANALYSIS` 按消息记账却让 `JSON` 临场倒排，导致自回归生成大概率滑回一轮一条。

废除固定 `Top-K` 槽位利用率，改按无 `K` 上限连续相关性阈值滑动评测等字符体积黄金召回率与 `Chars@80%`，上游收敛为四条单层契约：**前置确定性子切片 `M_k.p`、`ANALYSIS` 直绑 `M_k.p → B_j` 并由 Python 硬锁 `JSON` 集合双射、禁跨消息区间全包、分场景辨识度锚点留名去数（日常留品类去度量数字，研发留模块文件名去评测小数与行号）加单向 `updates` 追新边**。在 `LoCoMo`（231 题）、`LongMemEval-Cleaned`（18 题）与 `PersonaMem-v2 Val-32K`（16 题）共 `265` 题盲编实测中，单层 `C_TrueSpan` 淘汰了 `81.5%–88.2%` 助手套话子切片，在 `0` 例裸数字堆砌下全面追平或反超双层 `Atom + Episode` 补丁方案（`LongMemEval Chars@80%` 由 `3,579c` 压至 `1,794c`），证伪“跨集必须做双层索引”的假设。

### 12-10 双运行态解耦、`NOOP` 巡检分流与三档弱模型测评包封存（`truespan_engine v2.1 → v3.2`）

完成独立内核 `truespan_engine` 研发，在 `943` 个盲编 `SB` 本体体检（`100%` 双射一次过检、`0` 悬空边、`0` 时间倒置）基础上，将“存量历史快速并行建库（`FastLibraryBuilder`，串行深度 `O(1)`）”与“实时对话微窗增量使用（`DynamicSessionRuntime`，`OPEN_FRONTIER` 原位 `extend`）”彻底拆开。针对 `Wave-7 Haystack` 高噪稀释集（插入 `46%` 同模块名全绿例行巡检且题干 `0%` 出现 `.py` 文件名）暴露的“只读绿灯巡检块争抢预算”隐患，`v3.2` 引入编译期显式 `M_k.p → NOOP` 瞬态分流（配状态变更动词硬护栏）与 `Surface-3` 簇内单事件尖峰防误触门禁，使 `Wave-7` 活跃块从 `51` 块自然收敛至 `33` 块，`@1,500c` 端到端盲答准确率达 `98.3%`（`P1` 纯原文仅 `61.9%` 且遗忘探针全漏），连同 `Wave-5 / Wave-6` 打包为三档 57 题本机弱模型一键测评包。

### 12-11 四臂真机总榜、`Gemini Decision 1 v2.1` 校准、`work / companion` 分治与 `Stage D` 几何预校准

1. **四臂编译模型真机对照与旁路校准**：在 `Wave-7 Haystack` 单集高噪基准（`98.3%` vs `P1 61.9%`）之上，进一步由固定高算力裁判 `grok-4.7` 对 `Wave-5 / Wave-6 / Wave-7` 三档 57 题四臂编译模型记忆包执行盲评，`gemini-4-hydrogen-low` 以 `98.85%` 六组均分、`6/6` 遗忘零泄漏及五分之一输出 Token 优于重思考 `grok-4.7`（`97.68%`），定为云端主力编译器；本地微窗选定 `Qwen3.8-27B-INT4 (think_off)` 搭配经 203 次线上真机校准的 `Gemini Decision 1 v2.1`（改用去重 `[SB_CATALOG]` 后 `Gate 2` 跨片补边 F1 从 `71.4%` 升至 `89.8%`，并确立“微窗开 `Gate 1`、大分片仅开 `Gate 2`”模式解耦铁律与 Paid Tier 1 零留存红线）。
2. **`work / companion / legacy` 按作用域编译偏好分治**：在 `MR-Mem` 设计 `CompileProfile` 三态契约，把编程与写稿统一收进极简 `work` 双轴偏好（客观推进断面 + 人侧取舍思考，卸除 `>= 88%` 人侧覆盖枷锁与 `0` 人块禁令，“继续”与绿灯巡检归入 `NOOP/SKIP`，底层强制 `raw_base = True` 未封存子切片兜底）。
3. **`Stage D` 双子空间 × 双时间轴 `A4-R` 五项沙盒几何校准**：在 `BAAI/bge-small-zh-v1.5`（512 维，同步修复中文误调纯英文向量的窄锥坍缩）下，查明现行 `surface.py` 起点平移在正交领域旋转下余弦跌至 `0.0000`，而纯 `V_matter` 步进夹角 `P-Geo` 受单位球单纯形效应影响产生 `50.0%` 伪面负担；升级为去实体有序过程子空间 `V_process` 前缀对齐、时间锥定向互近邻（前向 Top-k 双向匹配后向 Top-k）与 `updates` 单节点折叠后，`Author-Logic V2` `T0` 与 `T1.5` 跨域 `Surface-2` F1 均达 `100.0%`（伪面率 `0.0%`），定量测出纵向时间坐标贡献 `+54.55` 分（`T0 91.03% vs T1 36.48%`）与 `+51.55` 分（`T1.5 86.90% vs T2 35.35%`）净结构恢复增益，82 天非对角线双时间轴回溯楔入实现 `0` 未来泄漏与 `0` 因果倒置。

### 12-12 竞品审计、`Synthetic-Life-Quant v1.1.1` 纵向硬基准、`TrueSpan v3.3 → v4.1.1` 封版与 `exp/v42` 三轮门禁封账

1. **外部竞品 `Hindsight` 源码审计与贯穿标尺确立**：查明 `Hindsight` 在 `LongMemEval-S` 上的高分依赖每题均值 `43.6k` tok 暴力倾倒与 `8.36` 小时入库开销；切至 `5k` 档后仅 `74.0%`，被零 LLM `P1`（`82.0% @ 3,868 tok`）与 `P1+`（`88.0% @ 4,803 tok`）大幅反超。由此确立全周期评测铁律：**严禁设死硬预算上下限，统一在（平均上下文 Token，同一官方独立裁判盲评准确率）二维帕累托坐标下对决，且拼装器必须居中无损读出严禁头部截断。**
2. **`Synthetic-Life-Quant v1.1.1` 构建与补丁微调止损（`v3.3 → v3.5`）**：基于 `125` 场跨季研发/量化/生活会话（`183.3` 万字符、`18,898` 个子切片）构建 `60` 道零剧透双向跨段难题（`H1..H5` 五桶各 `12` 题）。旧 `620` 块粗编译库在 `120` 包双盲评测中从 `v3.3` 的 `50.60%` 经读出微调补丁推至 `v3.5` 的 `62.77%` 后触顶，暴露单块挂 `165` 片与 `50.7%` 切片漏绑的上游结构硬伤。
3. **拆尽全部 6 类补丁，`TrueSpan v4.0` 纯机制重编译达 `73.50%`**：彻底移除 `[:5]/[:3]` 伪上限、`max_seeds=3` 抽样、正则拆句、`0.94` 邻轮猜测、`0.08` 正则加分与 `TrueSpan` 上的 `±1` 邻轮盲扩；按 `68` 窗精确原子契约重编出 `1,061` 个 `SB`（用户切片入账率 `97.15%`），配合白化双通道 Stouffer 语料零点显著性 `compute_whitened_null_z` 与 `SB → SB.spans` 1:1 外键直出，在 `13,889` 均值 tok 下取得 **`73.50%`** 官方准确率（同尺度 `P1+` `14,185` tok 为 `52.85%`，配对净胜 `+20.65 ± 5.03 pp`，`t = +4.10`，`0/60` 过时污染错）。
4. **短板数学归因与 `TrueSpan v4.1 Unified` 冷热双模封版（`82.76%`，`H3 = 100.00%`）**：误差分解证实 `v4.0` 剩余失分中 `93.4%`（`24.75 / 26.50 pp`）系召回覆盖缺口（`SpRec == 100%` 时盲答均分达 `95.6%`），并揪出碳基编译契约不对称导致 `69.4%`（`9,513` 片）助手切片静默漏绑、冷启动 `16` 对并发会话混窗切碎及热启动 `DynamicSessionRuntime` 的四处流式缺陷（跨会话 `OPEN_FRONTIER` 串场、`wakeup_top_k=8` 卡槽、自由标签漂移、缺后台慢路径整合）。
   - **代码与成本收口（`50/50` 单测全绿）**：`contract.py` 新增排除共享根提问的 `close_orphan_assistant_evidence`（全库绑定片 `7,465 → 10,009`，墓碑/`NOOP` 零泄漏）；`engine.py` 落地保持全局零分布不动的无失真双向或门与基于 `core_seed_sbs` 的非级联星型并集（2 跳因果 DAG + `as_of` 门控 Stage D 轨迹兄弟 + `Surface-3` 结构同群；此前试过的全局 `MaxPool` 与级联串联展开均实测证伪放弃）；`runtime_modes.py` 补齐冷启动 `18.1k` tok 跳读规划、会话隔离分片、同场切缝唤醒及热启动并发字典隔离、无上限白化 `Z` 唤醒、规范标签吸附与零 LLM `consolidate_sleep()`。按同等 `SLQ` `81.5` 万原始 Token 语料规模折算，冷启动全库 `75` 次调用仅产约 `21.0` 万输出 tok（`~0.26x`），约为 Microsoft GraphRAG（`1.5x–3.0x` / `120` 万–`245` 万输出 tok）输出成本的 **`1/6` 至 `1/12`**，且查询期 `0` 次中间 LLM 调用。
   - **120 包双盲终审结果**：在更省的均值 `31,216` tok / 中位数 `21,650` tok 下，`TrueSpan v4.1 Full Structure` 官方独立裁判准确率跃升至 **`82.76%`**（双遍逆序一致率 `97.50%`），配对净胜更高预算 `P1+`（`69.64%` @ 均值 `31,883` / 中位数 `26,174` tok）**`+13.12 ± 4.19 pp`（`t = +3.13`，`21 胜 / 35 平 / 4 负`）**，较 `v4.0` 再净增 **`+9.27 ± 3.45 pp`（`t = +2.68`，`16 胜 / 40 平 / 4 负`）**；其中 `H3` 双时态分桶 `12/12` 题拿满 **`100.00%`**，`H1` 达 `91.67%`，`H4` 复现枚举领先 `P1+` `+22.96 pp`（`73.12% vs 50.16%`），全集满分题 `41/60`（`68.33%`）、零分题仅剩 `3/60`（`SLQ-HARD-07 / 21 / 49`）、过时污染错误 `0/60`（`0.00%`）。
5. **两份工程规范先行冻结与 `v4.1.1` 三批次并行收口落地主仓（`feat/truespan-v41-unified @ 9749cc41`，全仓 `537/537` 通过）**：先冻结两份仓库级生产规范 [CONFIG_GUIDE_V41.md](CONFIG_GUIDE_V41.md) 与 [STORAGE_SCHEMA_AND_MIGRATION_V41.md](STORAGE_SCHEMA_AND_MIGRATION_V41.md)，再按三条正交轨道并行完成剩余 6 处工程盲区并分三批过门禁合入主仓：① **Batch 1（`segmenter.py` + `contract.py`）**：补齐 `Span.source_kind`（分离多行引用外部粘贴 `pasted_external`、工具堆栈 `tool_log` 与 `PR #19` 单作者长文手稿 `longform_essay`，阻断外部摘录挤占 `companion` 覆盖率分母或越权触发 `updates`），将动态规范词表与参考时间彻底剥离至 `STATIC_SYSTEM_PREFIX_END` 下方实现 `100%` 字节恒等 KV Prefix Cache 静态头，并新增双时间轴回溯提示字段 `occurred_at_hint` 与未决矛盾双活边 `contradicts` 校验；② **Batch 2（`engine.py` + `runtime_modes.py`）**：补齐热启动 `OPEN_FRONTIER` 满 `12` 片自动封口（转入历史候选引导 `after` 续接，配入库累计超 `16` 片自动分叉守卫）、`contradicts / contradicted_by` 对称双活拉起与 `[CONFLICT_WITH]` 标注、`consolidate_sleep()` 非对角线 `occurred_at_hint` 接线、`FastLibraryBuilder.run_coldstart_pipeline` 端到端编排器，以及无墓碑变更下的 $O(\Delta)$ `TrueSpanReadout.sync_incremental()` 增量向量与 BM25 热追加；③ **Batch 3（`storage_sqlite.py`）**：落地 9 表 SQLite WAL 持久化引擎 `SQLiteTrueSpanRepository`（`window_sha256` 崩溃幂等提交、紧凑 `float32` 二进制向量页毫秒级零重编码加载、`VACUUM INTO` 热备份、`MR-Mem v0.1.0-gen1` 零停机影子迁移与 5 项 SQL 不变量自检）。合入主仓 `feat/truespan-v41-unified @ 9749cc41` 后，`ruff check` 零告警、全仓 `pytest -q` `537 / 537` 全绿；全量 `18,898` 切片 + `1,061` 块经 SQLite WAL 落盘重载后 5 项 SQL 不变量全为 `0`，`60 / 60` 题与内存态逐题完全一致，且在 `max_spans_per_sb = 16` 硬上限守卫下基线进一步收敛为 `MeanTok = 30,061 / Med = 21,146 / SpRec = 74.80% / FullQ = 30/60 (50.00%) / Reg41 = 0`。
6. **`exp/v42 → v42.1 → v42.2` 三轮事前五门禁消融、减法剪枝与一枪定音（One-Shot Gate）封账**：为在绝不污染 `v4.1.1` 封版基线与测试集公信力的前提下探明剩余 3 道零分题（`SLQ-HARD-07 / 21 / 49`）的真实机制边界，事前冻结五道门禁（`G1`: `MeanTok <= 33,500` 且 `Med <= 23,500`；`G2`: 全仓单测全绿且墓碑/`NOOP` 零泄漏；`G3`: `41` 道满分题零退化 `Reg41 = 0`；`G4`: `SpRec >= 77.94%` 且 `FullQ >= 31/60` 始得触发 120 包双盲复核；`G5`: 单项增益 `< +0.50 pp` 或超体积护栏无条件剪枝），在三条独立实验分支上完成完整证伪链：
   - **`exp/v42-topoclaim-and-vprocess-nav @ bb31237`（`527/527` 单测通过，门禁 4 NO-GO）**：`Exp 2 (H-IntraEpisodeChain)` 同场 `after` 顺藤摸瓜在全库 `63 / 125` 场含多 `facet` 会话下增耗 `+1,673 ~ +1,887 tok` 而 `SpRec` 仅 `+0.00 ~ +0.42 pp`，按门禁 5 彻底剪除；`Exp 3 (H-ProcessNav)` 无门控全局开启时增耗 `+3,989 ~ +5,497 tok` 被否决，加入三通道 **`V_matter` 稀疏度门控（`matter_seed_count <= 3, z_proc_or = 4.6`）** 后体积税立降 10 倍至 `+426 MeanTok / +0 MedTok` 并贡献 `SpRec +1.67 pp`（`SLQ-HARD-21: 0.00 → 0.67`）；叠加 `Exp 1 (H-TopoClaim)` 达 `77.16% (+2.22 pp < +3.00 pp)`、`FullQ 30/60`，未过门禁 4 止损。
   - **`exp/v42.1-sym-owner-and-sb-vprocess @ 4b4c008a`（`540/540` 单测通过，门禁 4 NO-GO）**：基于 `v4.1.1 Base (30,061 tok)` 拆解两处反例机理——① `Mechanism A`（`user >= 2 / assistant >= 3` 对称剔除广播多主消息 + `dist <= 1` 高 IDF 传递吸附）虽确实将 `M5915.1` 精准救回并绑入 `N950 (W_64:B5)`，但 `SLQ-HARD-07` 仍为 `0.00`（证实卡点已不在编译绑定，而在查询侧 `V_matter` 仅命中孤立块 `N898` `max_zs = 3.08` 且与 `N950` 缺跨场演化边），同时全库多挂 `+488 ~ +599` 片在 `<= 16` 卡槽下挤伤 `SLQ-HARD-17` 并推高 `Contam` 至 `53.57%`，按门禁 5 彻底剪除，宣告编译期补绑已达帕累托拐点；② `Mechanism B (+ProcNavIntraSB)` 修复 Python `\b` 中英紧贴词边界与固定模板 108 块同串坍缩，统一覆盖 `m >= 3` 成熟 `Line` 与 `m = 1` 独立张力 `SB` 的去实体自然语言词干，`matter_seed_count <= 3` 在全集仅触发 `6 / 60` 题即 `100%` 覆盖全部 3 道零分题，**首次靠 `m = 1` 独立块过程向量打穿 `SLQ-HARD-49`（`0.00 → 0.33`，`N570` 以 `z_proc = 8.42` 唤醒）**并稳住 `SLQ-HARD-21 (0.67)`，在 `MeanTok = 31,259`、`Contam = 50.00%`、`Reg41 = 0` 下达 `SpRec = 76.47% (+1.67 pp)`，距门禁 4 差 `1.47 pp` 止损。
   - **`exp/v42.2-oneshot-llm-vprocess @ e37fd3c`（锁死参数一枪定音 `NO_GO_ARCHIVE`）**：严守反过拟合红线，事前锁死 `matter_seed_count <= 3`、`z_proc_or = 4.6`、`s2_proc_sib_z = 2.5` 零调参，将全库 `1,059` 个活跃 `SB` 经 `scrub_egress_text` 脱敏拆 5 批并发交 `gemini-4-hydrogen-low` 执行慢路径统一自然语言去实体投影（`1,059 / 1,059` 一次有效解析，查询期 `0` LLM 调用）。唯一一次门禁实测 `MeanTok = 30,253 (+192) / Med = 21,146 / SpRec = 75.36% (+0.56 pp) / FullQ = 30/60`，未过门禁 4，当场封存归档。抽检 `N532 / N570 / N1044` 投影文本证实：每批 212 块无参照条件下对单块做低思考一元映射 $f(\text{SB}_i)$ 只能退化为同域词面近义改写（残留“健康检查探进程”“突破推送被限流吞没”“逐字核对拦截”各自业务动词），在 `bge-small-zh-v1.5` 空间内依然正交——真跨域同构（`Path B / Surface-2`）在物理上必须依赖深睡眠期的成对或簇级对比抽象而非单点批改写。至此实验线干净收口，正式锁定 **`82.76%`（`TrueSpan v4.1.1 @ 9749cc41`）** 为第一阶段生产交付基线，转入 `MR-Mem dev`（`v0.3.0-truespan-v41.1`）合流与 `mr-mem-mcp` / `Agent-WorkBench` 宿主接线。
7. **主仓 `dev` 合流、服务层/MCP 暴露与 `Agent-WorkBench` 双轨接线落盘（`v0.3.0-truespan-v41.1`）**：基于 `origin/dev @ 0b1a8df` 以 `--no-ff` 合入 `feat/truespan-v41-unified @ 9749cc41`（合并提交 `9e970bc`），并在 `6531cac` 补齐 `TrueSpanV41Service`、HTTP `/v1/memory/{add,search,sleep}` 路由、`mr-mem-mcp` 的 `truespan_v41` 嵌入式与远端双模式接线，以及 `scripts/container_entrypoint.py` 在 API Key 校验前加载 `MR_MEM_ENGINE_MODE` / `MR_MEM_SQLITE_PATH` / `MR_MEM_COMPILE_PROFILE` / `MR_MEM_SCOPE_PROFILES_JSON`（未显式开启时 `100%` 保持 `CompileProfile.LEGACY` 与既有 `v0.2.1` 零回归）。全仓 `ruff check` 零告警、`pytest -q` `540 / 540` 全绿，已推送 `origin/dev` 并推送附注标签 `v0.3.0-truespan-v41.1`。同步在 `Agent-WorkBench` 基于 `main @ 370ecbb`（含 `ecde044`）推送 `origin/feat/mrmem-truespan-v41-adapter @ c7f99d2`，保留 `legacy`（`:8880`）与 `v2` 逻辑零改动，新增 `WORKBENCH_MRMEM_API_MODE=truespan_v41`（默认旁路端口 `http://127.0.0.1:8882`，按 `work:*` / `personal:*` 作用域自动路由）与 `daemon.mjs` 非阻塞空闲 `/v1/memory/sleep` 钩子（`294 / 294` Python 单测 + `5 / 5` Node 守护进程测试全绿）。详见 [TRUESPAN_V411_SEALED_HANDOVER_AND_V42_EXPERIMENT_REPORT_20261212.md](TRUESPAN_V411_SEALED_HANDOVER_AND_V42_EXPERIMENT_REPORT_20261212.md)。

### 12-13 TrueSpan v4.3 双仓合龙记录（`v0.4.0-truespan-v43`）

在严格锁定 `v4.1.1` 被动检索内核（`engine.py` 与 `runtime_modes.py` 相对 Wave-1 `77567fb` 保持 `0 diff`）的前提下，将 TrueSpan v4.3 五条正交能力线与 `Mind-Runtime` 窄契约主动唤醒闭环一次性收口至双仓主干：

1. **Track 5 多租户物理隔离与隐私防泄密底座**：落地 `per_user` 独立 SQLite 分片与租约安全 LRU 租户池（`TenantTrueSpanPool`）、入库与回环反向代理出站零前缀破坏脱敏（CJK 紧贴凭证/PII + Luhn 银行卡守卫 + `reject_on_secret` 零写入）、三维 Scoped Token 鉴权（含公域 `abstract_only` 强制零原文投影与 Admin 分离）、细粒度级联物理销毁（`.sqlite`/WAL 零残留）及防篡改 SHA-256 哈希链审计账本（`AuditLedger`）；同步清理历史测试假密钥字面量并锁定 LF `.gitleaksignore` + `.gitattributes`，达成 `gitleaks --log-opts="--all"` 全历史零泄漏。
2. **Track 2 `Body` 呼吸行内提案（`body_proposal.py` + `ADR-0036`）**：打通对话当轮 `Body` 随回复附带 `<mr_mem_proposal>` 语义提案的零额外编译快路径（入库脱敏与 `reject_on_secret` 强制前置，失败自动降级既有增量编译器，KV 静态前缀 100% 字节恒等）。
3. **Track 4 `Surface-1` 涌现式 `ProjectTree` 与无标签 `Surface-3`**：基于语义演化拓扑自下而上涌现主题根锚与项目树结构，配合无自由标签漂移的 `Surface-3` 结构同群，为睡眠派生层与主动灵感提供通用几何/结构坐标。
4. **`stretch.py` 四槽结构卡片睡眠派生与读写解耦**：固化 `updates` 预折叠、Hasse 剪枝、开尾双时态边界、SQLite 三派生表零侵入隔离（`stretches` / `stretch_links` / `rejected_stretch_pairs`，原始 v4.1.1 表结构与 5 项 SQL 不变量恒为 `0`）、动态自锚点脱敏重试（含中文复合词与 ASCII 词边界保护）及双通道睡眠预筛与永久拒绝账本；严格限定为睡眠派生层与主动灵感底座，绝不介入常规被动 `search()` 单跳扩召回。
5. **`inspiration_trigger.py` 主动灵感引擎与 `Mind-Runtime` 双仓窄契约闭环**：落地四道硬筛（实时复核 + 根签名 `pair_sig` 永久负账本 + 认知降级表达 + 双通道互斥）、`SQLiteInspirationStore` 单事务 `BEGIN IMMEDIATE` `wake_id` 原子租约（超时回收、幂等重放、`REWRITE` 保锁、`REJECT/ABORT` 释锁、`COMMIT` 核销与 `CONSUMED -> DISMISSED` 跨轮追认拉黑）、4 个受 `abstract_only` `403` 守卫的窄契约 HTTP 端点与 `/v1/memory/sleep` 活跃 `SB` 水位线增量发现（无新增活跃 `SB` 时 0 LLM 调用）；同步在 `Mind-Runtime` 合入零 `lce-core` 依赖的 `TrueSpanInspirationBackgroundWorker`、`IntentEngine(minimum_initiative) + DeterministicActionPolicy(ALLOW)` 权限铁律、跨进程重启存根恢复销账以及送达后首轮用户回复追认拉黑闭环（主动唤醒期事实表增量恒为 `0`）。在 `Real-30` 真实纵向基准上，`K3` 切点节省 `93.36%` 上下文（`28,433` vs `428,437` tok）的同时，反幻觉表现不输全量原文硬塞（`12.5 vs 12.0`）；`Real-30` 原始个人历史语料与私有加载脚本留存于本地私有仓 `mrmem-eval`，公开仓仅发布脱敏指标与机制代码。至此 `Path A`（可信长程证据与状态治理底座）封版定型，`Path B`（睡眠期跨时间认知生长与主动灵感）完成防打扰硬门控骨架并进入现网自然流量观察期。

### 12-14 TrueSpan v0.4.1（`Gemini Decisions 1` 零输出旁路拒答门、同行评审收口与双仓发版）

围绕伴侣现网实测暴露的“未命中查询仍回退 `argmax` 制造噪音”与“时间/地点错位对抗伪造召回”问题，落地 `Gemini Decisions 1`（`gemini-decision-1`，`noul` 零输出 Token 概率接口）检索后置旁路门控并完成双仓 `MR-Mem v0.4.1` / `Mind-Runtime v0.3.2` 正式发版与评审整改：

1. **三层拒答与去噪门控（`src/mr_mem_aml/truespan/decision_filter.py`、`engine.py`、`service.py`）**：
   - **Gate 0 本地零云端短路**：当 `engine.py` 暴露的 `fallback_argmax_used == True` 时，在 `uncertain / always` 模式下直接本地短路拒答（`0` 次云端调用、`0` 成本、`abstained = True`），彻底拦截无证据 `argmax` 兜底噪音。
   - **Gate 1 精准触发策略**：移除无条件 `len(summaries) <= 8` 触发，保留 `max_z < 6.5` 或问句/时间地点锚点线索触发；确保高置信单点查询零延迟直出（实测 `示例城区 招牌面` `152ms`、`0` 次云端调用），同时对错位时间/地点对抗问句保持拦截。
   - **Gate 2 28+8 近期并入候选与全图 5 类边 BFS 闭包**：单次 `noul` 前向评估上限扩展至 `28` 块并强制并入最新 `8` 个活跃块以保护近期事件；仅保留种子命中块及与 `seed_kept` 在全图 5 类有向边（`updates / updated_by / after / continued_by / conflict_with`）下连通的 BFS 闭包块，同步剥离孤立 `spans`；`service.py` 显式透出 `updates / after / continued_by` 并由 `Mind-Runtime v0.3.2` `_select_truespan_rows` 与 `xiyue-pi` 做宿主侧 5 类边因果链保护。
   - **安全与默认契约**：`MR_MEM_TRUESPAN_DECISION_MODE` 默认值保持 `"off"`（100% 本地零外发）；出站请求经 `PrivacyPolicy`（`egress_scrub` / `egress_redact_pii`）前置脱敏且强制要求 Paid Tier 零留存密钥；异常 fail-soft 不阻塞主检索。
2. **双基准实测验收（`SLQ 60` + 现网 `Companion-18` 对抗集）**：
   - **封存 `SLQ 60`（`H1..H5`）**：`off` 模式 `60/60 (100%)` 保留、`SpRec = 0.7480`、`FullQ = 30/60`、`MeanTok = 19,919`；`uncertain` 模式 **`60/60 (100%)` 零误拒、`SpRec = 0.7425`、`FullQ = 30/60`、`MeanTok = 13,482`（读出压降 `-32.3%`，734 条 DAG 边受保护，`0` 报错，总费用 `$0.0228`）**；`always` 模式 `60/60 (100%)`、`SpRec = 0.7425`、`MeanTok = 13,002`（`-34.7%`）。
   - **现网伴侣库 `Companion-18`（含 6 道时间/地点错位对抗题）**：`uncertain` 模式可答保留 `6/6 (100%)`、越界/虚构/闲聊拒答 `6/6 (100%)`、时间/地点错位对抗拒答 `4/6 (66.7%)`，综合 Abstain F1 达 **`0.909`**。
3. **双仓发版、同行评审收口与飞牛 NAS 正式对齐**：
   - `MR-Mem v0.4.1`（`64df77e`，合入 `feat/truespan-gemini-decisions-abstain`，`quality` + `privacy` CI 全绿）与 `Mind-Runtime v0.3.2`（`7061a29`，修复 `test_proactive_http_loop.py` 适配 `longing` 24h 半衰期的唯一红灯并将 `quality.yml` `mrmem-core` 锁版本升级至 `64df77e`，`quality` / `semantic-delta-host` / `historical-tools` 7/7 CI 全绿）均已正式打标并发布 GitHub Release；飞牛 NAS `:8883 / :8882 / :8881` 全部切换至正式标签镜像。
   - 吸收外部同行评审建议，将封版交接总档纳入仓库 [TRUESPAN_V041_SEALED_HANDOVER_AND_AUDIT_REPORT_20261214.md](TRUESPAN_V041_SEALED_HANDOVER_AND_AUDIT_REPORT_20261214.md)，完成 4 处历史算术/统计口径勘误，并在 `README.md`、`README.zh-CN.md` 与 `docs/CONFIG_GUIDE_V41.md` 补齐本地/云端安全数据流与语种换模边界说明。
4. **Gen-2 (`TrueSpan v0.4.1`) 在冻结 Gen-1 英文 `122 题 × 2-Pass` 老尺子上的零调参同尺回测（一枪定音封账）**：
   - 在冻结 `BEAM-100K`（60 题）+ `PM2-32K`（62 题）上以 `MR-Mem v0.4.1` 默认中文生产配置（`BAAI/bge-small-zh-v1.5` 512d ONNX + `v4.1_interactive` 零调参）跑完 `488/488` 次双遍 `gemini-4-hydrogen-low` 评测（5 个隔离库全部 5 项 SQL 不变量为 `0`，`PM2` 自动封存 `35` 个遗忘块 / `222` 切片，**`14/14` 遗忘题 `100%` 零原话泄漏**）。
   - 实测总均分与红线裁决（严守“纯噪声无差别带 `±1.5 ~ ±2.0` 且 `|t| < 1.0`”与“显著升降红线 `|t| >= 1.96`”，严禁以 `MDE = 4.7` 掩盖回退）：`off = 33.00`（`BEAM 33.77 / PM2 32.26`，相对 `P1 50.45` 为 `-17.45 ± 4.37, t = -3.99`，相对 `Arm 10b 63.02` 为 `-30.02 ± 4.42, t = -6.79`）、`uncertain = 30.07`（`BEAM 25.31 / PM2 34.68`，相对 `Arm 10b` 为 `-32.95 ± 5.37, t = -6.13`，`BEAM:abstention` 升至 `58.33` 噪声带内持平 `Arm 10b`，`gemini-decision-1` 费用 `$0.00534`），双臂均构成**同尺统计显著回退**。零残差拆解显示 `PM2-32K` 贡献 `-16.80` 分（`56.0%`，集中于四选一低词面重叠隐式偏好/医疗/治疗背景：`neutral_preferences -3.28`、`anti_stereotypical_pref -2.87`、`health_and_medical_conditions -2.87 [t=-3.50]`、`therapy_background -2.46`、`stereotypical_pref -2.46 [t=-2.45]`），`BEAM-100K` 贡献 `-13.21` 分（`44.0%`，集中于全局综述与时序：`summarization -2.55 [t=-10.89]`、`event_ordering -2.40 [t=-3.35]`、`instruction_following -1.64`）。
   - 负结果实证根因：中文编码器 `bge-small-zh-v1.5` 叠加纯英文小库（`89–111` 活跃块）导致 `41.7%` `BEAM` 题与 `62.9%` `PM2` 题未能越过 `z_sig = 3.80` 而落入 `fallback_argmax`（`uncertain` 进而 Gate 0 短路拒答 `29/60` 与 `53/62`），叠加缺少全局 `standing` 置顶与第三人称 `[FORGET]` 墓碑提示。实测数据直接印证“纯英文/多语种部署必须切换对应编码器并适配小库门限”，不针对英文老尺反向调参，完整正负分项与 17 类零残差账本归档于 [GEN2_ON_GEN1_122Q_SAME_RULER_AUDIT_20261214.md](GEN2_ON_GEN1_122Q_SAME_RULER_AUDIT_20261214.md)。

### 12-15 TrueSpan v0.4.2（纯 MR-Mem 全托管补完：小库自适应、常驻通道、时间窗回放与宏观综述）

吸收上述 122 题同尺审计暴露的四条非语种结构缺口与现网冷启动小库（`:8882` 44 块）及时间区间回放需求，在分支 `feat/truespan-v042-small-corpus-standing-timewindow` 完成四项正交机制补完（不改写中文大库参数，先将 NAS `:8882` 临时切回 `decision_mode="off"` 解除小库盲拒风险）：

1. **小库（`n_active < 150`）连续平滑白化与禁 Gate 0 盲拒（`engine.py` + `decision_filter.py`）**：当 `n_valid < 150` 时将 `b_floor` 按 `max(1.0, 4.0 * ln(N) / ln(150))` 连续平滑缩放（消除 `N = 149 -> 150` 阶跃跳变），`1 <= n_active < 150` 触发 `fallback_argmax` 时返回前 `3` 块覆盖首日新库，并在 `active_block_count < 150` 时禁止 Gate 0 本地 0ms 盲拒、转交 `gemini-decision-1` 实审候选；`n_valid >= 150` 路径严格不变，在冻结 `SLQ 60`（`N = 1,061`）上实测 **60/60 比特级一致**（`SpRec = 0.7480, FullQ = 30/60, MeanTok = 19,919.1`），在 2,702 块 `Companion-18` 上 `Abstain F1` 升至 **`0.957`**（`Answerable 6/6, OOD 6/6, Adversarial 5/6`，假题“聊过哪些考直升机驾照的事”干净拒答且零残留）。
2. **独立低预算 `STANDING` 常驻槽、`decision_filter` 统一评估视野与按需 `[FORGET]` 墓碑（`service.py` + `decision_filter.py` + `security.py`）**：新增独立 `standing_blocks` 通道（默认 `<= 1,200c`）与按需第三人称 `[FORGET]` 墓碑（`spans: []`，`is_sealed = 1` 零泄漏）；将 `standing_blocks` 与收紧版 `macro_overview` 一并纳入 `decision_filter` 评估视野，禁止 `macro_overview` 覆写 `abstained = True`，确认拒答时清空 `macro_overview` 与非墓碑 `data_items`。
3. **原生 `include_spans`、`time_from / time_to / include_noop` 情节时间窗回放、零 LLM 宏观综述与离线向量重算（`service.py` + `storage_sqlite.py` + `mcp_server.py` + `scripts/reembed_truespan_sqlite.py`）**：`/v1/memory/search` 与 MCP `memory_search` 原生支持对称 `YYYY-MM-DD` 时间窗空查询直读（仅在显式时间窗下允许 `include_noop=true` 读取日常 noop 对白，`is_sealed = 1` 绝对屏蔽）；新增 `SQLiteTrueSpanRepository.reembed_vectors` 与离线 CLI `scripts/reembed_truespan_sqlite.py`（配合长度分桶 CPU ONNX 批处理提速 41x，零编译 LLM 调用切换多语种编码器）。
4. **质量门禁与零重编译三级归因复测（`v0.4.1 ZH -> v0.4.2 ZH -> v0.4.2 BAAI/bge-m3`）**：全仓 `ruff` 0 告警、`smoke_offline.py` 通过、`pytest` 全部 `600+` 项（含新增 7 项 `v0.4.2` 专项单测）0 失败、JS SDK 5/5 通过、`docs/LCE_FROZEN.md` 保持 `0 diff`。在 5 套既有 122Q SQLite 库上零重编译复测（`488 × 2` 次调用 0 失败）：`v0.4.2 ZH` 显著跃升至 **`42.49 / 41.07`**（相对 `v0.4.1 ZH` **`+9.49 ± 3.56, t = +2.66`** / **`+11.00 ± 3.57, t = +3.08`**）；零 LLM 重算 `BAAI/bge-m3`（1024d ONNX，5/5 库 SQL 不变量为 `0`）后进一步升至 **`43.99 / 44.34`**（相对 `v0.4.1` **`+10.99 / +14.27`**，`BEAM-100K` 达 **`49.44 / 48.49`** 在噪声带内严格持平 `Gen-1 P1 49.26`，`knowledge_update` 双臂满分 `100.00`、`preference_following` `91.67`）；同时按红线如实定界：全集相对 `Arm 10b (63.02)` 仍存 `-18.68 ~ -19.03 (t = -4.16 ~ -4.82)` 差距，归因已完全定界于旧 `v0.4.1` 英文库仅标 `1–2` 个 `standing` 块与 `PM2` 18K 宽画像需求，中文生产默认继续保持 `BAAI/bge-small-zh-v1.5` 不变。详表见 [GEN2_ON_GEN1_122Q_SAME_RULER_AUDIT_20261214.md](GEN2_ON_GEN1_122Q_SAME_RULER_AUDIT_20261214.md) 第五节。

### 12-15 TrueSpan v0.4.3（细粒度三锁并发拆分、投递竞态原子闭锁与三组实证审计）

针对源码审计定位的并发阻塞与投递竞态死角，在 `MR-Mem v0.4.3` 与 `Mind-Runtime v0.3.3` 完成全链路并发加固与三组可开源复现定量实验（完整报告见 [TRUESPAN_V043_CONCURRENCY_VARIANCE_EQUIVALENCE_AUDIT_20261215.md](TRUESPAN_V043_CONCURRENCY_VARIANCE_EQUIVALENCE_AUDIT_20261215.md)）：

1. **三锁拆分、乐观重验与比特级倒排索引加速（`service.py` + `storage_sqlite.py` + `engine.py` + `stretch.py`）**：将 `TrueSpanV41Service` 单把粗粒度 `_lock` 拆分为职责正交的 `_state_lock`（`RLock`，严禁持锁发起外部网络/LLM 请求）、`_compile_lock`（串行化 `add()` 编译窗口，不阻塞 `search()`）与 `_sleep_lock`（串行化 `sleep()`，不阻塞 `search()` 与 `add()`）；`sleep(discover_inspirations=True)` 在锁外执行外部核验并在落盘前实时复核 `H1` 支撑块，同期补齐 `O(Δ)` 增量 WAL 落盘、倒排索引比特级精确 BM25（`max_diff = 0.0`，单次检索从 `210–262 ms` 降至 `31–45 ms`）与 `upsert_stretches` 双唯一键冲突修复。在 `1,061` 块 SQLite WAL 库同机压测中（后台 `800ms × 10` 轮与真实云端 `gemini-4-hydrogen-low × 3` 轮期间前台 8 并发压入 `200 search() + 40 add()`）：`sim_800ms_x10` `search P50` 从 `20,919.8 ms` 降至 `1,174.0 ms`（`-94.4%`，`17.8×`），`P95` 从 `36,984.1 ms` 降至 `3,483.6 ms`（`-90.6%`），`add P50` 从 `28,100.5 ms` 降至 `3,205.9 ms`（`-88.6%`）；`real_cloud_llm` `search P50` 从 `10,835.6 ms` 降至 `867.6 ms`（`-92.0%`，`12.5×`），全程 `0` 报错、`0` `database is locked`、5 项 SQL 不变量全 `0`。
2. **`reserve_next -> consume_for_wake` Check-Then-Act 原子 `H1` 闭锁与内联提案遥测（`inspiration_trigger.py` + `body_proposal.py` + `Mind-Runtime v0.3.3`）**：`SQLiteInspirationStore.consume_for_wake` 在 `BEGIN IMMEDIATE` 事务内二次校验全部支撑块满足 `H1`，若租约期间并发发生 `forgets`/`updates` 则原子翻转记录为 `INVALIDATED_BY_SUPPORT` 并返回 `consumed=False, invalidated_by_support=True`，`Mind-Runtime v0.3.3` 在主动外发闸门与 `pre_turn` 捎带侧同步拦截；`100` 次竞态压测中过期投递由 `v0.4.2` 的 `100/100` 降至 `v0.4.3` 的 **`0/100`**（`100/100` 原子拦截）。`GET /health` 新增 `telemetry.inline_proposal` 统计项。
3. **跨运行编译方差与模式 A/B 等价性双实证**：
   - **`SLQ-60` 跨运行编译稳定性（`K = 3` `T = 0.0` + `1` `T = 0.2`，4 套独立 SQLite 库 5 项 SQL 不变量全 `0`）**：封存基准库被动检索保持 **60/60 比特级零漂移**（`SpRec = 0.7480, FullQ = 30/60, Reg41 = 0`）；4 套冷启动库 `Span` 规范身份 Jaccard 恒为 `1.0000`，同块共绑 ARI 为 `0.8027 ± 0.0309`（同日 `0.8383`），下游冷启动 `SpRec = 67.54% ± 3.77 pp`（`FullQ = 25.33 ± 1.15`），`T = 0.2` 微扰（`65.97%`, `25/60`）严格落于 `T = 0.0` 包络内，直接印证检索消融必须锁定冻结编译库。
   - **模式 A vs. 模式 B（零隐私开源 48 轮语料，含 12 处无硬动词委婉隐式改口）**：模式 A 与模式 B 达成 **`108/108` (`100%`) 下游探针逐题一致**，显式更新与委婉隐式改口均 `12/12 (100%)` 召回、终态 `forgets` `6/6 (100%)` 物理封存零泄漏、`<mr_mem_proposal>` `0` 泄漏、快路径命中率 **`96.3%` (`52/54`)**、节省 `96.3%` 额外编译 LLM 调用；受控 Guardrail-1 盲区注入验证无硬动词委婉改口一旦漏进 `NOOP` 会在 `+1/+3/+6` 轮持续保留旧状态（`100%`），追加自然重申轮后 `6/6 (100%)` 自愈。

### 12-15 TrueSpan v0.4.4（共置切片遗忘局部遮罩收口、现网遥测归档与 `v0.5` 四大攻坚立项）

针对 `v0.4.3` 实验三 §4.3 暴露的“同轮共置双实体中遗忘单实体导致未封存共享切片在中间态回流已遗忘实体词”边界，在严守 `segmenter.py` 0 diff、冻结文件 0 diff 及 `SLQ-60` 60/60 比特级零漂移的前提下完成 `v0.4.4` 尾项收口：

1. **共置切片被遗忘实体读出期局部遮罩（`src/mr_mem_aml/truespan/colocated_redaction.py` + `service.py`）**：在读出组装层对仍被活跃兄弟块绑定（`is_sealed == 0`）且与已归档 `forgets` 目标共享切片或紧邻同会话轮次的切片执行精准局部遮罩，基于字符区间保护与 ASCII 词边界校验排除全部活跃兄弟块 `text / facets` 后，仅将被遗忘目标独有的特异短语与技术标识在读出副本中替换为 `[REDACTED]`（不改写底层原文存储与 `segmenter.py` 切分边界）。
2. **双重门禁实证**：封存 `SLQ-60`（`N = 1,061`）实测 `v0.4.4` 与 `v0.4.2` 维持 **60/60 题比特级零漂移**（`SpRec = 0.7480`, `FullQ = 30/60`, `Reg41 = 0`, `MeanTok = 30,061.05`）；重跑实验三 48 轮语料（聚合结果归档于 `docs/eval_artifacts/v044_exp3_mode_ab_equivalence_aggregate.json`），模式 A 与模式 B 的中间态 `+1/+3/+6` 遗忘探针零关键词出现率均由 `55.56% (10/18)` 升至 **`100.0% (18/18)`**，总探针通过率与两模式逐题一致率均达 **`100.0% (108/108)`**，活跃兄弟实体（含 `api_v1` vs. `api_v10` 超串边界）完整可读无误伤。
3. **现网遥测归档与云端清理**：补录飞牛 NAS `:8882`（`1,622` 活跃块 / `30,879` 切片，生产真实流量 `inline_proposal` 快路径命中率 `95.05%` `825/868`，5 项 SQL 不变量全 `0`）与 `:8883`（`3,126` 活跃块 / `46,453` 切片，5 项 SQL 不变量全 `0`）脱敏聚合遥测快照至审计总报第五章，并清理 Google Drive `LCE-LongBench` 中多余的临时 `CONFIG_GUIDE_V41.md` 副本。

#### 下一阶段待攻坚议题与演进路线图（`v0.5` 储备）

当前 `TrueSpan` 被动检索内核已封版定型不动，后续 `v0.5` 迭代聚焦以下四项结构性课题：

1. **冷启动“切片聚块”与“稀疏状态治理标签”两步拆解（压降编译方差）**：针对 `SLQ-60` 跨运行实验测出的 32k 大窗单窗冷启动 `SpRec` 标准差（`±3.77 pp`）及 `standing / updates / forgets` 稀疏标签跨运行低 F1（`0.29–0.47`），下一代冷启动将拆分为“大窗专注高稳定宏聚块（利用 ARI `0.80+` 优势）”与“基于 `Gemini Decision 1` 批量 `choice/noul` 的全库状态边及常驻/遗忘独立精判”两步，目标将跨编译 `SpRec` 标准差压至 `<= 1.5 pp`。
2. **睡眠期增量用户 `NOOP` 软改口碰撞复检与远期低重叠冲突对账**：针对不含硬动词的委婉改口一旦误入 `NOOP` 后 `6.0` 轮零自愈的长尾边界，在夜间 `sleep()` 增加对当日新增 `user_authored` `is_noop = 1` 切片与活跃前沿/常驻块的本地高余弦碰撞预筛及按需轻量复核；同步评估低于热启动 `wakeup_z_sig = 2.80` 的远期零词面重叠隐性冲突周期对账。
3. **`standing=True` 常驻块跨期未印证自然降级代谢（三信号完全解耦）**：设计独立于查询期 `1,200c` 预算裁剪的只读派生生命周期策略（如超 90 天无同脉络续接与印证则自动退回普通活跃检索池，不删底层数据、仅释放常驻置顶槽位），消除长期运行下的偏好淤积，将三信号从“部分解耦”推进至“完全解耦”。
4. **多 Agent 共享底座的 `PROVISIONAL -> CANONICAL` 溯源暂态准入与现网主动灵感灰度**：配合后续 `Agent-WorkBench` ADR-0007（Schema v21）演进，为跨 Agent 经验沉淀引入 `producer_principal` 溯源戳与 `PROVISIONAL` 暂态隔离（标源可读、禁止单方面触发全局 `updates` 覆盖主状态，经用户或工具实证后晋升 `CANONICAL`）；现网侧继续收集飞牛 NAS 7 天自然流量下的 `Decision 1` 真实触发率账单，待人工抽检夜间 `inspiration_materials` 质感达标后灰度开启 `:8881` 主动灵感。

## 没有合入的 PR

这些 PR 没有合进任何保留下来的分支。它们的方向、做法和放弃的原因都是这个项目的一部分，所以逐个记下。

### PR #6 通过 SourceRef 写入宿主原生的语义（`fix/source-ref-semantic-admission`，10-01 – 10-02）

**讲的是什么：** 原文只在宿主那边，MR-Mem 不先复制一份 Evidence / Fact / Observation 再写语义，而是由宿主直接交来已经接受的语义候选，附带一个能核对来源的 SourceRef。写入时核对来源当前的元数据，冻结语义身份和知道时间；原文被改或被删时，只让受影响的语义失效，检索和 Thread 的支撑跟着失效（fail closed）。Thread 的支撑按来源事件计数，不按复制出来的片段计数。顺带修了两个 Path A 一致性测试暴露的问题：已经退休的 Thread 回放时被重新创建，字面相近但实际不同的问题被并进同一个成熟 Thread。

**为什么没合：** 同一方向随后拆成 PR #7–#11（Semantic Delta V1）逐步合入，大部分内容已经在里面；这个早期版本没有单独合入。

### PR #15 冻结 Point / Block 编译架构和 V2 计划（`docs/semantic-compilation-architecture-lock-20261003`，10-03）

**讲的是什么：** 两份文档（ADR-0003 和实施计划），想在继续写代码前把编译架构定下来：Point 是当轮的、随 Body 一起产生的理解，不是脱离上下文的 NLP 原子；Block 是跨轮、上下文完整的编译单元，用来避免断章取义；Block 在原文还在实时窗口里时以低频单独编译，好复用提示前缀缓存；确定性的并查集合并只能用来校验，不是语义算法；Thread、Path A 和 Path B 都只消费已接受的 Block。

**为什么放弃：** 后来的 LCE 设计接住了"Block 是避免断章取义的最小完整单元"这一条（就是现在的 SB），但编译方式改成了按窗口、在自然断点收口；Point 被重新定位为只给 MR 本体用、不进 LCE。这份架构文档的其余部分被 LCE 设计稿取代。

### PR #16 Point 侧车实验：上下文快照复位（`feat/semantic-point-v2-p1-20261003`，10-03 – 10-04）

**讲的是什么：** 验证 Point 应该抽"这一句话说了什么"还是"这一轮当时的整体理解"。只改任务定义中的一句话，A 组用逐句抽取，B 组用上下文快照，其余请求逐字节相同；标准答案在推理前就提交锁定，116 次请求每次只跑一遍，不重试、不修补、不用判分模型。

**结果：NO-CONCLUSION。** 难例上 B 组确认错误更少，但不确定的更多，采纳的 Point 少了一半多，有一组 8 次重复一个 Point 都没采纳；原有 28 例两组几乎持平。错误少不等于修好了，所以不下结论。

**为什么放弃：** 之后 Point 不再进 LCE，这个问题对 MR-Mem 不再是阻塞项。

### PR #18 Path A 的 canonical 优先投影和 LCE 交接（`feat/path-a-canonical-projections-20261013`，10-13，草稿）

**讲的是什么：** 从 main 独立实现一套 Path A：canonical → Thread 的投影、显式的语义成熟（包括整批完整的 Block）、LCE 草稿和基线的只读集成、原生批量 Add 和两路 Search 的接口、失败恢复。PR 自己写明没有经过 AML 的端到端验证，也不宣称提升。

**为什么放弃：** 独立审计发现它重造了状态机、扩大了 Thread 的支撑累积、拆散了统一的读权威。随后发现 Mind Runtime 在 9 月已经实现了成熟 Thread → Path A 的组合，于是改为移植（PR #20），不再重新发明。

### PR #19 LCE 认知 Commit 和单一来源结构的纠偏记录（`docs/lce-cognitive-commit-correction-20261013`，10-13）

**讲的是什么：** 只有一份交接文档，记下作者当天的纠偏原话：LCE 管的是认知结构和像 Git 那样的历史，不负责验证结论真假；一篇自写的文章本身就可能是一份成形的认知，它的内部结构可以编进 Line，而所有结构都指回同一份原文。文档区分了旧规则（Thread 交互两次才成熟）和新发现的情况（高度压缩的长文要做结构编译），并列出待审的问题。

**为什么没合：** 它本来就标明不是正式的 ADR 修订。要点已经写进冻结定义和设计稿：Thread 在事情结束时成熟；SB 是避免断章取义的最小完整意思；推理过的不再推理。

### PR #20 宿主中立的 Path A 核心（`feat/path-a-core-20261013`，10-13 – 10-14）

**讲的是什么：** 把 Mind Runtime 的 Thread → LCE 交接移植过来，加上第一次出现就完整的认知直接入线（`commit`）、已有 HEAD 的线上出现定论时接着推进（`revise`）、证据失效的认知保留并标出而不是悄悄丢掉；所有宿主共用一条 Block 信号的路由，读出统一为"已接受的认知 → 活跃的 Thread → canonical 检索"。

**处理：** 没有单独合进 main，而是合进了 AML 分支，现在随 AML 版本进了 `main`。分支本身删除。

### PR #21 无编译器也能装配、Line 读出、宿主原生写入（`integration/assembly-shell-20261022`，10-22 – 10-23）

**讲的是什么：** 把 MR-Mem 装进 Mind Runtime 的工程线，在隔离副本里做，配套的 Hermes 接线是 Mind Runtime 的 PR #66。三块内容：

* 编译器没配置时也能装配运行：原文照存、可以检索，健康检查报 degraded，Add 返回可重试的 503，不把"存了原文"说成"语义处理完了"。

* `NativeMemory`：宿主保管消息，MR-Mem 只存来源引用、版本、批次和已接受的编译结果；原文改动或删除会让对应语义失效，没做完的旧批次取消后重新登记，重启后不重复调用模型。

* 把持久化的 Line 邻域读出开放给 AML 和 Mind Runtime。

**为什么放弃：** 方向和 ADR-0001 一致，但它基于 10-16 的代码，之后 AML 线上的运行时、编译器、原文检索都大改过，合并代价太大。以后接 Mind Runtime 时，按当时的代码重做。

## 11-09 分支整理与 12-12 实验分支归档表

只保留生产与主开发线（`main`、`dev`，其中 `feat/truespan-v41-unified` 已 `--no-ff` 合入 `dev` 并打标 `v0.3.0-truespan-v41.1`）及只读冻结实验锚点：

| 分支 | 内容 | 处理 | 
| ----- | ----- | ----- | 
| `refactor/memory-owned-admission` | PR #1，抽出 Memory 运行时 | 已合入（之后的代码继续演化） | 
| `docs/freeze-sidecar-memory-boundary-20261001` | PR #2，ADR-0001 | 已合入 | 
| `docs/freeze-hotstart-cleaning-lce-boundary-20261001` | PR #5 | 已合入 | 
| `fix/source-ref-semantic-admission` | PR #6，SourceRef 写入的早期版本 | 大部分已在 PR #7–#11 里 | 
| `feat/semantic-delta-v1-*`（5 个） | PR #7–#11 | 已合入 | 
| `feat/canonical-semantic-projection-m1/m2-20261003` | PR #12、#13 | 已合入 | 
| `docs/semantic-compilation-architecture-lock-20261003` | PR #15，Point / Block 编译架构 | 放弃：架构被 LCE 设计取代 | 
| `feat/semantic-point-v2-p1-20261003` | PR #16，Point 对照实验 | 放弃：NO-CONCLUSION，Point 不进 LCE | 
| `feat/lifecycle-transition-time` | PR #17 | 已合入 | 
| `feat/path-a-canonical-projections-20261013` | PR #18 | 放弃：重造了状态机，改为移植 | 
| `docs/lce-cognitive-commit-correction-20261013` | PR #19，纠偏记录 | 要点已进冻结定义和设计稿（`v4.1.1` 已实装 `longform_essay` 模式） | 
| `feat/path-a-core-20261013` | PR #20，Path A 核心 | 已在 AML 分支和 `main` 里（内容并入，PR 本身未合） | 
| `integration/assembly-shell-20261022` | PR #21，原生装配 | 放弃，以后重做（见上） | 
| `feat/lce-block-pointers` | 赛后开发 | 改名为 `dev` | 
| `feat/truespan-v41-unified`（`@ 9749cc41`） | `TrueSpan v4.1.1` 冷热统一内核、SQLite WAL 与两份工程规范（`537/537` 全绿，`82.76%` 双盲基线） | 已通过 `--no-ff` 合入 `dev`（`9e970bc` → `6531cac`，`540/540` 全绿）并推送附注标签 `v0.3.0-truespan-v41.1` | 
| `exp/v42-topoclaim-and-vprocess-nav`（`@ bb31237`） | `H-TopoClaim` + `H-ProcessNav` 稀疏门控发现 + 剪除 `Exp 2`（`77.16%`） | 门禁 4 NO-GO：保留为只读实验对照锚点，不合入主线 | 
| `exp/v42.1-sym-owner-and-sb-vprocess`（`@ 4b4c008a`） | 剪除 `Mechanism A`，单块+线自然语言 `ProcNavIntraSB` 首破 `SLQ-HARD-49`（`76.47%`） | 门禁 4 NO-GO：保留为只读实验对照锚点，不合入主线 | 
| `exp/v42.2-oneshot-llm-vprocess`（`@ e37fd3c`） | `1,059` 块慢路径单批 LLM 去实体投影一枪定音检验（`75.36%`） | `NO_GO_ARCHIVE`：证伪单点无参照批改写，封存归档 | 
| `exp/v43-stretch-and-structured-links`（`@ 2fe090e`） / `exp/v43.1-stretch-links-and-real30`（`@ 649bf1b`） | `Stretch` 被动单跳扩召回实验分支与 `Real-30` 对照锚点 | 保留为只读实验对照锚点；仅将 `stretch.py` 睡眠派生层及纯单测解耦并入 `dev`（被动 `engine.py` 保持 `0 diff`） | 
| `fix/v43-privacy-gitleaks-hygiene`（`@ 378b829`） + `exp/v43-inspiration-trigger-and-piggyback` | `gitleaks` 测试夹具清零、主动灵感四道硬筛 + 原子租约 + 窄契约端点 | 已合入 `dev` / `main` 并发布 `v0.4.0`（`73f0372`）与 `v0.4.0-truespan-v43` |
| `feat/truespan-gemini-decisions-abstain`（`@ a8cf00d`） | `Gemini Decisions 1` `noul` 零输出拒答旁路、Gate 0 本地短路、28+8 近期候选与全图 5 类边 BFS 闭包 | 已 `--no-ff` 合入 `main` / `dev`（`64df77e`）并发布正式 Release `v0.4.1` | 
| `feat/truespan-v042-small-corpus-standing-timewindow` | `v0.4.2` 全托管检索补完（`< 150` 小库连续 `ln(N)/ln(150)` 与禁 Gate 0 盲拒、`STANDING` 与宏观综述统一进 `decision_filter`、时间窗 `include_noop`、`reembed_truespan_sqlite.py` 与 3 级零重编译归因，`SLQ 60` 60/60 比特级一致、`Companion-18` F1 `0.957`） | 已 `--no-ff` 合入 `main` / `dev` 并发布正式 Release `v0.4.2` | 

## 关于提交署名

早期的一部分提交署名是 `Boss <christopher931649@users.noreply.github.com>`，另有一个 `Claude <noreply@anthropic.com>`。前者是作者本人已经停用的旧账号，后者是 AI 编程助手的署名。历史保持原样，不改写；之后的提交统一署名 Jasonatafricanow。
