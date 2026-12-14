# MR-Mem Gen-2（TrueSpan v0.4.0 → v0.4.1 正式封版 + Mind-Runtime v0.3.1 → v0.3.2 协同合龙）开发总结、实验报告与评审交接总档

**封版与增补日期**：2026-12-13（v0.4.0 / v0.3.1 封版）；2026-12-14（v0.4.1 / v0.3.2 增补与同行评审收口）
**双仓正式发版基线**：
- **`Jasonatafricanow/MR-Mem`**：Release `v0.4.0`（`origin/main == origin/dev == v0.4.0 == 73f0372b3e84bae661d00a909594a36a70ae69fb`，附注标签 `v0.4.0-truespan-v43 @ 7dedb0f`；全量测试 `590 passed, 0 failed`；`gitleaks` 全历史 412 提交 `0 leaks`；GitHub Actions `quality #49101633657` & `privacy #49101633644 / #49101798120` 全绿）
- **`Jasonatafricanow/Mind-Runtime`**：
  - 现网终态 Release **`v0.3.1`**（`origin/main == v0.3.1 == bbd6309dc31f689dec54871d84d4f5ea32a97d05`；无损合入 `feat/truespan-v41-and-persona-upgrade` 全量伴侣宿主提交 `063da98` / `96a56a4` / `6649bc4`；CI 锁定 `mrmem-core @ 73f0372`；跨仓兼容套件 `49 passed, 0 failed`，全仓测试 `3,578 passed, 8 skipped, 4 deselected, 1 xfailed, 0 failed`；GitHub Actions `quality #49114050022`、`semantic-delta-host #49114049997`、`historical-tools #49114049994` 全绿）
  - 不可变前置基线 Release `v0.3.0`（`052a40ed67f2c40b20f92d43aef15f0000514dd1`；全仓 `3,563 passed, 0 failed`；`quality #49102052413 / #49102442444`、`semantic-delta-host #49102442430`、`historical-tools #49102442532` 全绿）
- **飞牛 NAS（`trim-012b` / `192.168.5.198`）三服务现网终态**：`:8882`（`mrmem-truespan-v41`）与 `:8883`（`mrmem-xiyue` 伴侣库）均已零停机升级至 `mrmem-truespan:v0.4.0-73f0372`（镜像 ID `ebc25072579c`，真实 512d `bge-small-zh-v1.5` ONNX + 在线编译器 + `04:15` / `04:25` 睡眠灵感挖掘与 `VACUUM INTO` 冷备，5 项 SQL 不变量全 `0`）；`:8881`（`mind-runtime`）已平滑升级至 `mind-runtime:v0.3.1-bbd6309`（镜像 ID `aa3aac5f65f8`，同步标签 `mind-runtime:0.3.1`），原样保留溪月 `profile_version: 2` 外部人设、`:8883` 伴侣库异步写入与默认静默主动灵感门控，`kayla / xiyue` 双 Agent 健康在线；同机 `workbench`（`:8790` / `:8791`）、`mrmem-vector`（`:8880`）、`xiyue-pi`（`:8891` / `:8892`）与 `kayla-pi`（`:8893`）全程零中断。

**文档导读**：本总档在完整保留 `2026-12-12` `TrueSpan v4.1.1` 封版基线及 `exp/v42`、`v42.1`、`v42.2` 三轮拓扑检索证伪原始账本（第一至七章）、`2026-12-13` `MR-Mem v0.4.0 + Mind-Runtime v0.3.1` 五轨架构与现网验收账本（第八至十二章）的基础上，增补 `2026-12-14` `MR-Mem v0.4.1`（`Gemini Decisions 1` 零输出拒答旁路）、`Mind-Runtime v0.3.2`（5 类边因果链保护与 CI 全绿修复）以及同行评审口径收口说明（第十三章）。

## 一、研发主线演进总览：从第一代封板到 v4.1.1 生产定型与 v4.2 理论定界

自 `2026-12-09` 第一代 `v0.1.0-gen1`（122 题 2×2 校准中，扣除 `20.10` 分硬底噪后的可解上限为 `79.90`：弱模型 `Hydrogen-Low + LCE = 63.02` 捕获 `78.9%`，追平并略高于强模型裸读 `P1 = 58.58`（`+4.44`，接近实验室 `MDE = 4.7` 阈值）；强模型 `Carbon-Medium + LCE = 70.47` 捕获 `88.2%`）封板转向以来，第二代（Gen-2）研发围绕同一条底层准则推进：**原文细切片是唯一事实权威，语义块（SB）与有向图结构只承担索引、状态治理与跨期导航职责；绝不设置硬性 Token 预算上下限，一切方案在（平均上下文消耗，同一独立裁判盲评准确率）二维帕累托坐标下接受证伪检验。**

在四天连续迭代中，系统依次走完七个验证台阶，完成了生产级冷热双模内核定型与第一阶段机制边界封账：

1. **上游单层编译保真与双运行态解耦（`12-09` 至 `12-10`，`TrueSpan v2.1 → v3.2`）**：查明现行 `moves.py` `95.5%–97.0%` 退化为“一轮一 SB”及长助手回复整轮全挂的四处源码死因；以“前置 `M_k.p` 确定性子切片 + `ANALYSIS → B_j` Python 双射硬锁 + 禁跨消息区间全包 + 辨识度锚点留名去数 + `NOOP` 例行巡检分流 + `forgets` 墓碑成对物理封存”替代双层补丁方案，并将历史批量灌库（`FastLibraryBuilder`）与实时流式会话（`DynamicSessionRuntime`）彻底拆开。在 `Wave-7 Haystack` 单集高噪稀释基准（`@1,500c`）上端到端盲答准确率达 `98.3%`（`P1` 纯原文为 `61.9%`）；进一步在 `Wave-5 / Wave-6 / Wave-7` 三档 57 题四臂编译模型盲评（固定裁判 `grok-4.7`）中，`gemini-4-hydrogen-low` 取得 `98.85%` 六组均分与 `6/6`（`100.0%`）遗忘零泄漏；配套 `Gemini Decision 1 v2.1` 线上 203 次真机校准（跨片补边 F1 达 `89.8%`）及 `work / companion / legacy` 按作用域编译偏好分治契约全部跑通。

2. **Stage D 双子空间 × 双时间轴 `A4-R` 几何预校准（`12-11`）**：在真实中文编码器 `BAAI/bge-small-zh-v1.5`（512 维）下证伪现行 `surface.py` 起点平移在正交领域旋转下的失明缺陷（余弦 `0.0000`）与纯 `V_matter` 步进夹角 `P-Geo` 的高维单纯形伪相似陷阱（`50.0%` 伪结构负担）；确立去实体过程子空间 `V_process` 有序前缀对齐、时间锥定向互近邻（前向 Top-k 双向匹配后向 Top-k）与 `updates` 单节点折叠规则，实测时间坐标在 `Author-Logic V2` 上贡献 `+54.55` 分（`T0 91.03% vs T1 36.48%`）与 `+51.55` 分（`T1.5 86.90% vs T2 35.35%`）净结构恢复增益，82 天非对角线双时间轴回溯楔入保持 `0` 未来泄漏与 `0` 因果倒置。

3. **纵向跨段硬基准 `Synthetic-Life-Quant v1.1.1` 构建与补丁路线止损（`12-11` 至 `12-12`，`v3.3 → v3.5`）**：针对公开集语料短、单轮事实查找占比高、缺乏真实多月状态回滚的局限，基于 `125` 场跨季研发/量化/生活会话（`183.3` 万字符、`~81.5` 万原始 Token、`18,898` 个子切片）构建 `60` 道零剧透跨段难题（覆盖 `H1` 状态回滚、`H2` 漂移因果链、`H3` 双时态切面、`H4` 复现全枚举、`H5` 跨域同构五大分桶，每桶 `12` 题）。在旧 `620` 块粗编译库上，`v3.3` 初始得分为 `50.60%`（vs `P1+` `36.14%`），叠加读出侧局部微调补丁的 `v3.5` 推至 `62.77%`（vs `P1+` `37.20%`）后触及粗块表征天花板（单块最大挂 `165` 片，`50.7%` 切片悬空丢失）。

4. **拆尽全部微调补丁，回归 `TrueSpan v4.0` 纯机制重编译（`12-12` 上半场，`73.50%`）**：一次性清除 `v3.5` 全部 6 类读出补丁（`[:5]/[:3]` 伪上限、`max_seeds=3` 块内抽样、正则拆句、`0.94` 邻轮猜测、`0.08` 正则载荷加分与 `TrueSpan` 上的 `±1` 邻轮盲扩）；按 `68` 个对话轮对齐窗口全量原子重编译出 `1,061` 个 `SB`（用户切片入账率 `97.15%`），配合白化双通道 Stouffer 语料零点显著性 `compute_whitened_null_z` 与 `SB → SB.spans` 1:1 外键无损直出，在 `120` 包双盲混评中以更低均值上下文（`13,889` tok vs `P1+` `14,185` tok）将准确率拉升至 **`73.50%`**（`P1+` 为 `52.85%`，配对净胜 `+20.65 ± 5.03 pp`，`t = +4.10`，`0 / 60` 过时污染错）。

5. **精确短板归因与 `TrueSpan v4.1 Unified` 冷热双模封版（`12-12` 下半场，`82.76%`）**：对 `v4.0` 剩余 `26.50 pp` 误差做完备数学分解，证实 **`93.4%`（`24.75 pp`）系召回覆盖缺口，仅 `6.6%`（`1.75 pp`）系读出信噪比损耗**（当金标切片 `100%` 召回时，答题模型盲答均分高达 `95.6%`）。进而定位碳基编译器 `69.4%` 助手实证切片漏绑的不对称契约缺陷、冷启动 `16` 对并发重叠会话混窗切碎缺陷以及热启动流式运行态的四处结构隐患，完成冷热双模统一代码修补（`50 / 50` 测试通过）与 `120` 包双盲终审，准确率跃升至 **`82.76%`**（`H3` 双时态分桶 `12 / 12` 题拿满 `100.00%`）。

6. **工程规范补齐与 `TrueSpan v4.1.1` 三批次并行加固落地主仓（`feat/truespan-v41-unified @ 9749cc41`，全仓 `537/537` 通过）**：先行冻结 `CONFIG_GUIDE_V41.md` 与 `STORAGE_SCHEMA_AND_MIGRATION_V41.md` 两份仓库级规范，按三轨道并行完成 `source_kind` 外部粘贴/长文隔离、`100%` 静态 KV 缓存头、`occurred_at_hint`、`contradicts` 双活冲突边、`OPEN_FRONTIER` `12` 片自动封口、$O(\Delta)$ `sync_incremental()` 增量索引及 9 表 SQLite WAL 持久化引擎 `SQLiteTrueSpanRepository`，分三批通过门禁合入主仓。

7. **`exp/v42 → v42.1 → v42.2` 三轮事前五门禁消融与一枪定音封账（`bb31237 → 4b4c008a → e37fd3c`）**：在独立实验分支系统检验拓扑认领、同场 `after` 链、稀疏门控 `V_process` 单块/轨迹去实体导航及 `1,059` 块慢路径单批 LLM 去实体投影；严格执行门禁 5 减法剪枝与门禁 4 `NO_GO_ARCHIVE` 止损，用实证数据锁定 `82.76%` 为 `bge-small-zh-v1.5` 底座第一阶段机制上限，彻底杜绝评测集过拟合。

## 二、v4.0 到 v4.1 的根因诊断与被证伪死路记录

### 2.1 召回覆盖 vs 读出信噪比（SNR）的定量归因

在 `v4.0`（`73.50%`）未拿满分的 `28 / 60` 道题中，按金标必达切片实际进入读出包的比例分层统计：

* **`SpRec == 100%`（`19` 题）**：官方独立裁判均分 **`95.6%`**（`17 / 19` 题满分 `1.0`，仅 `SLQ-HARD-26` 与 `SLQ-HARD-48` 存在阅读提取折损）。

* **`0 < SpRec < 100%`（`35` 题，平均召回 `48.3%`）**：官方裁判均分 **`70.3%`**。

* **`SpRec == 0%`（`6` 题）**：官方裁判均分 **`22.2%`**（仅靠局部背景答出外围子项）。

* 控制 `SpRec` 后的上下文长度偏相关系数 `partial_corr(Judge, Tokens | SpRec) = +0.089`，直接推翻“上下文变长拖垮答题模型信噪比”的猜测，锁定总失分 `26.50 pp` 中 `24.75 pp`（`93.4%`）来自必达锚点未入包。

### 2.2 82 个漏召必达锚点的三层物理分布与碳基编译不对称根因

对 `v4.0` 漏掉的全部 `82 / 184` 个必达锚点逐一核查打分链路，呈三层清晰分布：

1. **第一层（`32 / 82`，占 `39.0%`）：已有强直接信号（`z >= 3.5`）却在池化或外键绑定处折损**。其中：① `0.50 * z_sb_direct + 0.50 * z_sb_bound` 等权均值池化将“单侧极高（`z_bnd = 6.2`）、另一侧平庸（`z_dir = 0.6`）”的精准技术载荷块稀释至 `3.40` 门限之下；② 历史被覆盖旧块 `B_old` 虽被 `updated_by` 折叠至终态块 `B_new`，但当问题追问“早期为什么放弃旧方案”时未解引用 `B_old` 自身的早期实证切片；③ **编译器契约不对称导致的助手实证切片悬空**——全库 `18,898` 个切片中，`5,185` 个 `user` 切片受 `>= 90%` 硬门槛约束仅静默漏掉 `148` 片（`2.9%`，`0` 个金标漏绑），而 `13,713` 个 `assistant` 切片受旧版 `max_asst_bound_ratio` 与单块 `<= 10` 片上限双重挤压，竟有 **`9,513` 片（`69.4%`）被静默丢弃**，直接造成全部 `22 / 155` 个未绑定金标 `msg_id`（`9` 个被 `<= 10` 卡槽挤出、`8` 个落在多步自主工具排查中间轮、`5` 个同轮兄弟子段漏挂）。

2. **第二层（`26 / 82`，占 `31.7%`）：中等直接信号（`2.0 <= z < 3.5`），需靠二跳衰减因果图与 Stage D 轨迹兄弟拉起**。

3. **第三层（`24 / 82`，占 `29.3%`）：零词面/低余弦信号（`z < 2.0`），依赖冷启动跨窗切缝补齐与受控 `Surface-3` 复现同群结构唤醒**。语料并发审计同时查明：`125` 场会话中存在 **`16` 对墙钟时间并发重叠会话**，旧版纯按时间拼窗导致 `29 / 68` 个窗口混入无关并发场次，另有 `28` 个长会话在窗口边界被拦腰切断而缺失首尾唤醒边。

### 2.3 `v4.1` 阶段实验证伪并彻底放弃的两条死路

* **死路一：以 `MaxPool = max(z_sb_direct, z_sb_bound)` 直接替代全局 `z_scores`**。多切片取最大值会系统性抬高全库噪声块的全局 `Median / MAD` 基准，实测消融使 `H3` 倒退 `-8.4 pp`、`H4` 倒退 `-8.0 pp`。正确解法是保持 `0.50 / 0.50` 全局 `z_scores` 零分布不动，仅在准入端开立高门槛**无失真双向或门**（`z_sb_bound >= 5.45` 或 `z_sb_direct >= 4.80`）。

* **死路二：结构通道级联串联展开（Cascading Snowball）与 Gram-Schmidt 正交残差二次检索**。正交残差在零重叠跨域题上召回增益为 `+0.00 pp`；而在 `Surface-3` 扩群结果之上继续跑 2 跳因果 DAG 与 Stage D 轨迹会引发雪球级联，使平均读出暴涨至 `45,767` tok。改为以核心种子集 `core_seed_sbs` 为唯一中心的非级联星型并集（Star-Union）后，单题均值立降超 `12,400` tok 且核心召回无损。

## 三、TrueSpan v4.1 / v4.1.1 冷热双模统一生产内核架构清单

### 3.1 编译与切分层（`segmenter.py` + `contract.py`）

* **源感知子消息切分（`Span.source_kind`）**：确定性识别 `user_authored`、`pasted_external`（多行 `>` 引用块或外部转发头，不计入 `companion` 用户覆盖率分母且禁止单独触发 `updates` 状态覆盖）、`tool_log`（终端堆栈与日志块）及 `longform_essay`（`PR #19` 单作者 `>= 2,500` 字多章节手稿按论点推进链 `B1 -> B2` 切分）。
* **`100%` 字节恒等 KV Prefix Cache 静态系统头**：所有动态上下文（`REFERENCE_KNOWN_AT`、`EXISTING_CANONICAL_FACETS`、`OPEN_FRONTIER`、`RETRIEVED_HISTORY_CANDIDATES` / `ACTIVE_STEPS`、`WINDOW_SPANS`）严格下移至 `STATIC_SYSTEM_PREFIX_END` 标记之后，确保云端 Context Caching 与本地推理引擎前缀缓存在全生命周期达到 `100%` 字节级命中。
* **编译期孤儿助手实证切片闭合（`close_orphan_assistant_evidence`）**：单块原子上限锁定 `max_spans_per_sb = 16`（`work: 0.95 / companion: 0.85`），排除绑定 `>= 2` 块的共享根提问后，按稀有词 `IDF >= 9.0`、摘要覆盖 `>= 0.10` 与 `>= 2` 个新增特异词增量吸附实证输出，严跳过 `forgets` 归档块、`NOOP`、显式 `SKIP` 与流式末尾未确认助手轮。
* **双时间轴回溯提示与双活冲突契约**：支持可选 ISO-8601 字段 `occurred_at_hint`（保持 `SB.text` 零日期数字准则的同时喂给 `Stage D` 真实发生时间轴）以及未决矛盾双活边 `contradicts`（校验器禁止同一目标同时出现于 `updates` 与 `contradicts`）。

### 3.2 检索与状态治理层（`engine.py`）

* **白化双通道语料零分布显著性（`compute_whitened_null_z`）**：中心化无截断余弦经 `Median / (1.4826 * MAD)` 标准化，去高频泛化词（`DF > 8%` 置零）线性 Okapi BM25 经 `Mean / max(SD, 4.0)` 标准化，按实测通道相关系数 $\rho$ 做白化 Stouffer 融合，免疫 BM25 零膨胀坍缩。
* **无失真双向或门与星型并集（`retrieve_pure_mechanism`）**：准入 `z_scores >= 4.05` 或 `z_sb_bound >= 5.45` 或 `z_sb_direct >= 4.80` 构成 `core_seed_sbs`；从 `core_seed_sbs` 单轮扇出 2 跳衰减因果 DAG（`1.6 / 2.1`）、`as_of` 门控 Stage D 轨迹兄弟（`2.3`）与带单点尖峰守卫的 `Surface-3` 复现同群（`min_seeds = 3`）；配合 `updated_by` 前向折叠、被取代祖先历史解引用（`z >= 1.8`）、`contradicts / contradicted_by` 对称双活拉起（标注 `[CONFLICT_WITH]`）与零墓碑原始切片兜底（`z >= 5.3`）。
* **$O(\Delta)$ 热启动增量索引同步（`sync_incremental()`）**：无墓碑封存变更时仅对新增切片与新增/改写摘要的 `SB` 调用编码器，原地增量更新 `SimpleBM25 / SaturatedBM25` 词频与各向同性中心化投影，与全量重建数值误差 `< 1e-5`。

### 3.3 冷热双运行态与 SQLite WAL 持久化层（`runtime_modes.py` + `storage_sqlite.py`）

* **冷启动 `FastLibraryBuilder`**：提供 `build_skip_read_digest`（`125` 场语料仅 `18.1k` tok 跳读摘要）、`partition_parallel_shards(isolate_sessions=True)` 并发会话物理隔离、`merge_parallel_shards(include_same_session_seams=True)` 同场切缝唤醒、`[SB_CATALOG]` 去重 `Gate 2` 裁决及 `run_coldstart_pipeline` 全流程编排器。
* **热启动 `DynamicSessionRuntime`**：按 `session_id` 字典隔离并发前沿；前沿块满 `12` 片（`max_open_frontier_spans = 12`）自动封口转入历史候选区引导 `after` 续接（入库层配累计超 `16` 片自动分叉守卫）；无硬上限白化 `Z` 唤醒（`wakeup_z_sig = 2.8`）；受控 `canonical_facets` 吸附；零 LLM 慢路径 `consolidate_sleep()` 接通非对角线 `occurred_at_hint`。
* **生产持久化 `SQLiteTrueSpanRepository`**：完整实现 `STORAGE_SCHEMA_AND_MIGRATION_V41.md` 规定的 9 张 WAL 关系表、基于 `window_sha256` 的崩溃重放幂等拦截、紧凑 Little-Endian `float32` `embed_vectors` 二进制页零重编码毫秒级加载、`VACUUM INTO` 热备份、`v0.1.0-gen1` 三阶段零停机影子迁移及 5 条必过 SQL 数据不变量自检。

## 四、冷热灌库成本核算与 Microsoft GraphRAG 定量对标

以 `Synthetic-Life-Quant v1.1.1` 全量语料（`1,832,762` 字符 / `~814,782` 原始 Token，`125` 场会话，`18,898` 个子切片）与三档在线流式语料（`20,196` 字符 / `~13,313` 原始 Token，`40` 个微窗）的真实落盘账单对标 Microsoft GraphRAG：

| 成本与运行维度 | TrueSpan v4.1.1 冷启动批量灌库 | TrueSpan v4.1.1 热启动流式增量 | Microsoft GraphRAG（标准索引管线） | 
| ----- | ----- | ----- | ----- | 
| **入库 LLM 调用结构** | `1` 次跳读规划 + `68` 并发窗 + `6` 批跨窗/切缝补边（共 `75` 次） | 每 `2–3` 轮 `1` 次微窗编译 + `0` LLM `consolidate_sleep()` | 全切片实体关系抽取 + Gleaning 多轮补抽 + 多层级社区摘要 | 
| **输入 Token 倍率（相对原文）** | **`~1.99x`**（约 `1.62M` 输入 tok，并行深度恒为 `O(1)`） | 无缓存 `~3.38x`；**`100%` 静态头开前缀缓存后 `~1.40x`** | `4.0x – 7.0x`（随 Gleaning 轮数线性倍增） | 
| **输出 Token 倍率（核心成本项）** | **`~0.26x`**（约 **`21.0` 万输出 tok**，仅产出轻量索引与边） | **`~0.49x`**（每万字原文约 `6,582` 输出 tok） | **`1.5x – 3.0x`**（同等 `81.5` 万 tok 语料需 **`120` 万–`245` 万输出 tok**） | 
| **增量追加与状态撤回代价** | 支持新归档分片 `O(1)` 局部唤醒接入 | **`O(\Delta)` 原位增量同步**，`forgets` 事务级物理封存零泄漏 | 新增文档触发 Leiden 社区重聚类与上层社区摘要批量重算，无原生双时态回滚 | 
| **查询期 LLM 开销** | **`0` 次中间 LLM 调用**（纯白化向量 + BM25 + 图闭包直出原文） | **`0` 次中间 LLM 调用** | Global Search 需对数百个社区摘要跑 Map-Reduce 多轮 LLM 调用 | 

大模型计费中输出 Token 单价通常是缓存命中输入的 `4–10` 倍。TrueSpan 因坚持“原文不重抄、只编索引头与有向边”，按表内同等 `SLQ` `81.5` 万原始 Token 语料规模折算，**冷启动输出 Token（`~0.26x` / 约 `21.0` 万输出 tok）约为 GraphRAG（`1.5x–3.0x` / `120` 万–`245` 万输出 tok）的 `1/6` 至 `1/12`**，且彻底省去了查询期的中间 Map-Reduce 推理税。

## 五、Synthetic-Life-Quant v1.1.1 四代纵向演进与 120 包双盲终审总表

全部端到端问答评测均在 `60` 道零剧透双向跨段难题上按拉丁方正交匿名混评协议（每轮 `120` 个打乱匿名包 `ANON_001..ANON_120`，答题器与单一独立裁判双盲隔离，裁判执行 `SLQ-HARD-01 → 60` 与 `60 → 01` 正逆双遍核分，触发过时/撤回主张扣 `-0.5` 分）执行：

| 系统版本与评测臂 | 上下文 Token（均值 / 中位 / P95） | 原始 Span 召回 / 整题全找齐 | 60 题官方总分 | H1 状态回滚 | H2 漂移因果 | H3 双时态切面 | H4 复现枚举 | H5 跨域同构 | 满分 / 零分 / 过时错 | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| **`TrueSpan v4.1 Full Structure`** | **`31,216` / `21,650` / `90,944`** | **`74.94%` / `48.33%`** | **`82.76%`** | **`91.67%`** | **`71.25%`** | **`100.00%`** | **`73.12%`** | **`77.78%`** | **`41` / `3` / `0`** | 
| `P1+ Isotropic Zero-LLM (z>=4.35)` | `31,883` / `26,174` / `73,742` | `59.14%` / `36.67%` | `69.64%` | `86.11%` | `56.39%` | `91.67%` | `50.16%` | `63.89%` | `32` / `7` / `0` | 
| `TrueSpan v4.0 Pure Mechanism` | `13,889` / `11,008` / `42,651` | `59.84%` / `31.67%` | `73.50%` | `80.56%` | `62.22%` | `87.50%` | `63.59%` | `73.61%` | `32` / `4` / `0` | 
| `P1+ Isotropic Zero-LLM (z>=5.30)` | `14,185` / `7,820` / `49,785` | `45.79%` / `30.00%` | `52.85%` | `66.67%` | `39.72%` | `76.39%` | `41.19%` | `40.28%` | `21` / `14` / `1` | 
| `TrueSpan v3.5`（旧 620 块 + 读出补丁） | `5,290` / `4,218` / `12,840` | `43.16%` / `18.33%` | `62.77%` | `52.78%` | `54.31%` | `79.17%` | `65.12%` | `62.50%` | `26` / `10` / `0` | 
| `TrueSpan v3.3`（旧 620 块初始态） | `5,107` / `4,012` / `11,920` | `37.04%` / `15.00%` | `50.60%` | `50.00%` | `32.22%` | `75.00%` | `38.83%` | `56.94%` | `18` / `15` / `1` | 
| `P1+ Symmetric Zero-LLM (5.6k 档)` | `5,583` / `4,890` / `11,450` | `30.35%` / `11.67%` | `37.20%` | `38.89%` | `18.61%` | `58.33%` | `28.49%` | `41.67%` | `11` / `23` / `2` | 

* **同预算横向配对检验（`TrueSpan v4.1` vs `P1+ @ 31.9k tok`）**：配对净增益 **`+13.12 ± 4.19 pp`（`t = +3.13`）**，`21 胜 / 35 平 / 4 负`，微平均事实命中率 `152 / 191`（`79.58%`）对 `126 / 191`（`65.97%`），中位上下文比 `P1+` 节省 `4,524` tok（`-17.3%`）。
* **跨代纵向配对检验（`TrueSpan v4.1` vs `TrueSpan v4.0`）**：配对净增益 **`+9.27 ± 3.45 pp`（`t = +2.68`）**，`16 胜 / 40 平 / 4 负`，裁判正逆双遍完全一致率 `117 / 120`（`97.50%`），`H3` 双时态分桶实现 `12 / 12` 全满分。

## 六、v4.1.1 生产工程规范补齐与主仓合入验收（`feat/truespan-v41-unified @ 9749cc41`）

在 `v4.1` 检索与评测基线封板基础上，针对主仓上线所需的配置边界、持久化恢复与边缘输入形态，先补齐两份仓库级规范文档（`docs/CONFIG_GUIDE_V41.md` 与 `docs/STORAGE_SCHEMA_AND_MIGRATION_V41.md`），再按三条正交轨道并行完成 6 项编译与运行态加固，分三批合入主仓分支 `origin/feat/truespan-v41-unified @ 9749cc4167e59115d475e252991597de56ff6371`：

| 合入批次 | 涉及核心模块 | 解决的工程盲区与新增能力 | 主仓与独立包门禁实测结果 |
| ----- | ----- | ----- | ----- |
| **Batch 1** | `segmenter.py`、`contract.py` | ① `Span.source_kind` 区分用户原话、多行外部粘贴（`pasted_external`）、堆栈日志（`tool_log`）与 `PR #19` 长文手稿（`longform_essay`）；② 剥离动态词表与参考时间至 `STATIC_SYSTEM_PREFIX_END` 下方，实现 `100%` 静态 KV Prefix Cache 规则头；③ 支持结构化回溯日期 `occurred_at_hint` 与双活冲突边 `contradicts` 校验，并强制 `close_orphan_assistant_evidence(..., max_spans_per_sb=16)`。 | 独立包快速单测 `47 / 47` 一次全绿（向后兼容全部 68 个历史编译窗 JSON 反序列化） |
| **Batch 2** | `engine.py`、`runtime_modes.py` | ④ 热启动 `OPEN_FRONTIER` 满 `12` 片自动封口移入历史候选区（配入库超 `16` 片自动分叉续接 `after` 守卫）与冷热编译配额对齐；⑤ `contradicts / contradicted_by` 双活对称拉起与 `[CONFLICT_WITH]` 读出标注，`consolidate_sleep()` 接通非对角线 `occurred_at_hint`；⑥ `FastLibraryBuilder.run_coldstart_pipeline` 全流程编排器与 $O(\Delta)$ `TrueSpanReadout.sync_incremental()` 增量向量/BM25 热追加。 | 独立包快速单测 `52 / 52` + CLI 端到端回放 `7 / 7` 全部通过 |
| **Batch 3** | `storage_sqlite.py`、`__init__.py` | 落地 `SQLiteTrueSpanRepository`（连接级 WAL、`window_sha256` 崩溃重放幂等、紧凑 `float32` BLOB 向量零重编码恢复、多会话前沿持久化、`VACUUM INTO` 热备、`v0.1.0-gen1` 影子迁移与 5 项 SQL 不变量自检）。 | 独立包 `62 / 62` 测试通过；合入 `MR-Mem` 主仓后 `ruff check` 零告警、全仓 `pytest -q` **`537 / 537`** 全绿；全库 `18,898` 切片落盘 SQLite WAL 后 **5 项不变量全为 `0`**，`60 / 60` 题与内存态完全一致，且在 `<= 16` 守卫下基线收敛为 **`MeanTok = 30,061 / Med = 21,146 / SpRec = 74.80% / FullQ = 30/60 (50.00%) / Reg41 = 0`** |

## 七、exp/v42 → v42.1 → v42.2 三轮事前五门禁消融实验完整报告与理论定界

为在不污染生产基线与评测集的前提下探明剩余 3 道零分题（`SLQ-HARD-07`、`SLQ-HARD-21`、`SLQ-HARD-49`）的真实机制边界，团队在实验前冻结五道硬门禁：
* **门禁 1（体积护栏）**：`MeanTok <= 33,500` 且 `MedTok <= 23,500`。
* **门禁 2（安全红线）**：全仓 `pytest -q` 全绿，`ruff check` 零告警，`forgets` 墓碑泄漏 `= 0`，`NOOP` 泄漏 `= 0`。
* **门禁 3（满分零退化）**：`v4.1` 已拿满分的 `41` 道题零召回倒退（`Reg41 = 0`）。
* **门禁 4（启动盲测门槛）**：全局 `SpRec` 净提升 `>= +3.00 pp`（即 `>= 77.94%`）且 `FullQ >= 31/60`，未达标一律执行 **NO-GO 止损**，不跑 120 包裁判、不合入主线。
* **门禁 5（减法纪律）**：单项增益 `< +0.50 pp` 或突破体积护栏的分支当场从代码中剪除，并在 `DEVLOG.md` 如实记录负结果。

### 7.1 三轮共 10 个核心消融臂全集 60 题实测总表

| 轮次与实验分支 | 实验臂名称 | 均值 Tok | 中位 Tok | 全局 SpRec | FullQ | 污染率 Contam | 墓碑/NOOP | Reg41 | 门禁裁决与单题机理变化 |
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- |
| `v4.1` 基准 | `v4.1 Base` | `31,216` | `21,650` | `74.94%` | `29/60 (48.33%)` | `50.00%` | `0 / 0` | `0` | 120 包双盲 `82.76%` 基准 |
| `exp/v42` (`bb31237`) | `+Exp1 (H-TopoClaim)` | `32,723` | `22,646` | `76.05%` | `30/60 (50.00%)` | `50.00%` | `0 / 0` | `0` | 单主区间认领救回 `SLQ-HARD-24 / 52` |
| `exp/v42` (`bb31237`) | `+Exp2 (同场 after 链)` | `32,890 ~ 33,103` | `23,491 ~ 24,476` | `74.94% ~ 75.36%` | `29 ~ 30/60` | `50.00%` | `0 / 0` | `0` | **门禁 5 剪枝**（`63/125` 场含多 `facet`，顺藤摸瓜增噪无净收益） |
| `exp/v42` (`bb31237`) | `+Exp3 (无门控 V_process)` | `35,205 ~ 36,713` | `27,578 ~ 30,653` | `76.05% ~ 76.61%` | `29/60` | `50.00%` | `0 / 0` | `0` | **门禁 1/5 否决**（常规强实体题被无差别扩群） |
| `exp/v42` (`bb31237`) | **`+Exp3 (稀疏门控 ms<=3, zp=4.6)`** | **`31,642`** | **`21,650`** | **`76.61%`** | `29/60` | `50.00%` | `0 / 0` | `0` | 体积税压低 10 倍（`+426 / +0 tok`），`SLQ-HARD-21: 0 → 0.67` |
| `exp/v42` (`bb31237`) | `+Exp1 + Exp3 (ms<=3)` | `33,150` | `22,646` | `77.16%` | `30/60` | `50.00%` | `0 / 0` | `0` | 过门禁 1/2/3/5，差 `0.78 pp` 未过门禁 4 → **NO-GO** |
| `v4.1.1` 封版 | **`v4.1.1 Base (<=16 守卫)`** | **`30,061`** | **`21,146`** | **`74.80%`** | **`30/60 (50.00%)`** | **`50.00%`** | **`0 / 0`** | **`0`** | SQLite 不变量 #2 守卫省 `1,155` tok，`FullQ` 升至 `50.00%` |
| `exp/v42.1` (`4b4c008a`) | `+SymTrans (dist<=1 传递吸附)` | `31,890 ~ 32,152` | `22,139 ~ 22,264` | `75.50%` | `30/60` | `53.57%` | `0 / 0` | `0` | **门禁 5 剪枝**（虽将 `M5915.1` 绑回 `N950`，但全库挤槽推高污染 `+3.57 pp`） |
| `exp/v42.1` (`4b4c008a`) | **`+ProcNavIntraSB (ms<=3, zp=4.6/4.8)`** | **`31,259`** | **`22,777`** | **`76.47%`** | **`30/60`** | **`50.00%`** | **`0 / 0`** | **`0`** | **首次打穿 `SLQ-HARD-49`（`0 → 0.33`，`m=1` 块 `N570` `z_proc=8.42`）**，未过门禁 4 → **NO-GO** |
| `exp/v42.2` (`e37fd3c`) | `+LLM-ProcNav-OneShot`（锁死参数一枪定音） | `30,253` | `21,146` | `75.36%` | `30/60` | `50.00%` | `0 / 0` | `0` | `1,059` 块 5 批 `gemini-4-hydrogen-low` 投影，未过门禁 4 → **`NO_GO_ARCHIVE`** |

### 7.2 三项决定性的机理发现（供第二代后续阶段直接继承）

1. **编译层补绑已达帕累托拐点**：`exp/v42.1` 的 `Mechanism A` 证实，即使对称剔除多块共享收尾消息并将 `M5915.1`（`fills=558`）精确绑入 `N950`（`W_64:B5`），`SLQ-HARD-07` 在查询期仍因 `V_matter` 仅命中孤立块 `N898`（`max_zs = 3.08`）且 `N898 ↔ N950` 之间缺跨场演化边而停在 `0.00`；继续放宽编译期邻轮吸附只会挤占 `<= 16` 原子卡槽并推高死分支污染。`v4.1.1` 现行编译层闭合无需再改。
2. **三通道 `V_matter` 稀疏度（`matter_seed_count <= 3`）是接通 `V_process` 而不引噪的精确物理开关**：全集 `60` 题中该门控仅激活 `6` 次，却 `100%` 命中全部 `3` 道零分冷起跳题；修复 Python `\b` 中英边界并把 `m = 1` 独立张力单块与 `m >= 3` 成熟 `Line` 统一纳入自然语言词干索引后，首次将零实体重叠的 `SLQ-HARD-49` 破零（`N570` `z_proc = 8.42`），证明“块内过程同样承载跨步认知张力”。
3. **单块无参照一元映射 $f(\text{SB}_i)$ 无法自发涌现跨域关系态射（`exp/v42.2` 的核心理论证伪）**：在 `exp/v42.2` 中，全库 `1,059` 个活跃块经 `scrub_egress_text` 脱敏拆为 5 批（每批约 212 块）交 `gemini-4-hydrogen-low` 做去实体投影（`100%` 解析成功，查询期 `0` LLM 调用），抽检 `SLQ-HARD-49` 三个同构目标块的真实输出可见：
   * `N532`：`备机未顶上系健康检查端点仅探进程存活，未读取运行状态文件中的平台真实状态。`
   * `N570`：`查明突破推送被网关限流吞没而任务误标无错，立即手动补报五只在线突破标的。`
   * `N1044`：`查明运动与维生素记录因改写原词且缺钟点被逐字核对拦截后，在工作台新增放宽核对规则与增加回执待办。`
   在没有跨领域对照样本参照的 212 块批处理中，低思考模型执行的是**同域词面近义复述**而非跨领域上位关系抽象，三段文本在 `BAAI/bge-small-zh-v1.5` 512 维空间中依旧正交。这从反面印证了 LCE 原始设计中 `Path B / Sleep Inspiration` 的物理必要性：真正的 `Surface-2` 跨域同构必须在深睡眠期基于**候选轨迹对或局部簇的对比抽象**生成，而不能退化为入库期的单点批改写。

## 八、从 v4.1.1 到 MR-Mem v0.4.0：ADR-0034「呼吸模式」回归与五轨正交架构

### 8.1 架构演进动机：找回 `2026-09-26 ADR-0034` 的三次历史断线
复盘 `09-26` 至 `12-12` 的代码演进可以清晰看到，早期 `ADR-0034` 提出的“呼吸模式”（`Body owns online semantics`）在后续迭代中曾发生过三次关键断线：
1. **在线语义解释权旁落**：为了快速跑通独立记忆服务，每轮对话后引入了额外的小模型在线编译器去猜测主模型意图，既增加了每轮 LLM 调用成本，又容易在微妙的立场转折上与主模型脱节。
2. **宏观项目树与 `Surface-3` 标签化退化**：早期尝试用预设分类标签管理长期主题，面对真实跨月思考（如从具体交易风控迁移到 Agent 记忆架构）时，静态标签既无法生长也无法捕捉跨领域结构同构。
3. **纵向演化与被动问答混同**：`11-08` 曾尝试在被动问答检索里直接用高层抽象替代原始 `Span`，导致精确细节题大面积回退；而睡眠期跨会话张力推演与主动灵感唤醒却一直停留在空白状态，缺少抗打扰的硬门禁与负反馈记忆。

`MR-Mem v0.4.0` 与 `Mind-Runtime v0.3.0 / v0.3.1` 通过五条正交轨道一次性补齐上述断线，且严格遵守**“被动检索与后台织网读写解耦”**原则：自 `77567fb` 至最终封版 `73f0372`，被动检索核心 `src/mr_mem_aml/truespan/engine.py` 与 `src/mr_mem_aml/truespan/runtime_modes.py` 保持 **`0` 行差异（`0 diff`）**，确保 `v4.1.1` 已验证的检索精度与延迟零回退。

### 8.2 五轨核心机制与工程落点

| 轨道 | 核心模块（`MR-Mem` / `Mind-Runtime`） | 关键契约与工程机制 | 实测指标与门禁结果 |
| :- | :- | :- | :- |
| **Track 5：多租户安全、物理分库与级联擦除** | `security.py`、`tenant_pool.py`、`purge.py` | 入站脱敏前置至快路径与 `window_sha256` 之前（`reject_on_secret=True` 时 HTTP 400 零落盘）；`PrincipalAuthPolicy` 校验 `user_ids × scopes × read_tier`；`abstract_only` 剥离全部原文 `spans`、捎带块并拦截 `/v1/memory/inspirations/*`（HTTP 403）；`per_user` 独立白化基线分库池 + `AuditLedger` 零明文 SHA-256 哈希链 + `/v1/memory/purge` 引用计数级联物理擦除 | `9/9` 对抗安全单测 + `4/4` 跨轨集成全绿；擦除后残留字节 `= 0`、5 项 SQL 不变量 `= 0`；`gitleaks --log-opts="--all"` 412 提交 `0 leaks` |
| **Track 2：`Body` 内联呼吸提案回路** | `body_proposal.py` / `truespan_inline_adapter.py` | `pre_turn` 在字节级固定锚点 `PIGGYBACK_STATIC_PREFIX_END` 下方捎带 `<= 350` tok 的 `open_frontier + awakened_candidates`；`Body` 内联产出 `<mr_mem_proposal>`；`contract.py` 零 LLM 确定性双射校验 + `allows_state_mutation` 门控，遵循 `Fast-Path → Auto-Repair → Compiler-Fallback` 三级降级 | `Wave-7 Haystack` 16 步回放：在线编译器 LLM 调用 **`16 → 1`（`-93.75%`）**，峰值捎带 `323` tok，缓存前缀字节命中率 `100%` |
| **Track 4：无监督涌现项目树与纯几何 `Surface-3`** | `project_tree.py` | 零 LLM 调用：白化余弦 + CSLS 去中心点修正 + 时间衰减支持图涌现嵌套 `ProjectTree`；基于跨时段几何复发自动聚类生成无预设标签的 `Surface-3` 长期特质簇 | `1,061` 个 `SB` 涌现 `118` 棵树（最大单树占比 `7.46% <= 20%`，加权纯度 `82.63%`，CSLS 拦截枢纽边 `214` 条）；`SLQ` `H4` **`65.54% → 68.87% (+3.33 pp)`**，总 `SpRec` **`75.47%`**，`Reg41 = 0` |
| **Track 1：`Stretch` 四槽投影与睡眠期跨期核验** | `stretch.py`、`storage_sqlite.py` | 将演化轨迹组织为 `Origin / Turning-Point / Current-Landing / Open-Tension` 四槽 `Stretch`；睡眠期采用 `<= 50` 对双通道预筛（跨时段张力对 32 + 跨树几何桥 18）送轻量解释器核验 `after / updates / structural_analog` 边，持久化已审校负账本防止重复烧钱 | `Author-Logic V2` `T0/T1.5` `Surface-2 F1 = 100.00%`、`FalseBurden = 0.00%`；`Real-30` 二次睡眠重复核验对数 `= 0`；`K3` 双盲总分 **`59.5 → 63.0 (+3.5)`**，节省 **`93.36%`** tokens |
| **Track 3：主动灵感四道硬门禁与双仓互斥租约** | `inspiration_trigger.py` / `truespan_inspiration.py` | 四道零 LLM 硬门禁（`H1` 活跃未封存支撑、`H2` 100% 拦截 `ROUTINE_LINEAR`、`H3` 跨 `>= 2/3` 独立会话、`H4` `pir_...` 溯源根签名抗漂移负账本）+ 三类受控触发器（`DAYDREAM <= 3`、`DREAM <= 10`）；`BEGIN IMMEDIATE` 原子租约 `PENDING ↔ RESERVED → CONSUMED` 及投递后 24h 反驳直转 `DISMISSED` | `Real-30` 跨切点泄露 `= 0`；紧邻真实会话贴题捎带 **`12/17 (70.59%)`**；30 条无关闲聊误触发 **`0/30 (0.0%)`**；`pre_turn` 峰值 **`392 <= 420` tok**；双仓真 HTTP 联调 `9/9` 全绿 |

## 九、v4.3 全量实验数据、NO-GO 证伪边界与 Real-30 纵向双盲账本

### 9.1 合成演化基准 `Author-Logic V2`（真实 512d BGE ONNX + `gemini-4-hydrogen-low`）
在包含完整因果链反转、延迟根因唤醒与日常噪音干扰的 `Author-Logic V2` 双切点基准上，`Stretch` 四槽投影与负担门控表现如下：

| 切点阶段 | `ChainF1` | `Surface-2 F1`（活跃张力精准度） | `FalseBurden`（虚假负担率） | `Composite` 综合分 | 细项通过（命中/总数/误报） |
| :- | :- | :- | :- | :- | :- |
| `T0`（中段演化切点） | `80.70%` | **`100.00%`** | **`0.00%`** | **`91.03%`** | `6 / 6 / 0` |
| `T1.5`（跨期收束与新张力并存切点） | `70.37%` | **`100.00%`** | **`0.00%`** | **`86.90%`** | `6 / 6 / 0` |

### 9.2 `SLQ` 150 题被动检索消融与两处诚实的 `NO-GO` 门禁制动
在 `SLQ` 150 题基准上，我们先后验证了“用 `Stretch` 剥离原始 `Span`”（`exp/v43 @ 2fe090e`）与“修复 4 处结构断点后的被动 1-hop 跨期边扩展”（`exp/v43.1 @ 649bf1b`），全部实测对照如下：

| 评测配置 / 分支锚点 | 总体 `SpRec` | `H1` | `H2` | `H3` | `H4`（跨期演进） | `MeanTok / MedTok` | `Reg41` | 门禁裁决与工程处置 |
| :- | :- | :- | :- | :- | :- | :- | :- | :- |
| `TrueSpan v4.1.1` 基线（`0fe403cf`） | `74.80%` | `94.29%` | `66.15%` | `78.41%` | `65.54%` | `31,862 / 21,964` | `0` | 现网被动检索对照基线 |
| `exp/v43` Step A：剥离叶子原文 `Span`（`archive/exp-v43-stretch-2fe090e`） | `70.29%` | `88.57%` | `63.08%` | `73.86%` | `60.81%` | **`25,142 / 16,756`** | **`5`** | **`NO-GO`**：Gen-2 抽象 `SB.text` 不含精确字面数值，剥离原文 `Span` 必伤细节题，归档保留证伪结论 |
| `exp/v43.1`：修复 4 断点 + 被动 1-hop link 扩展（`archive/exp-v43.1-real30-649bf1b`） | `74.80%` | `94.29%` | `66.15%` | `78.41%` | `65.54%` | `32,104 / 22,180` | `0` | **被动检索侧 `NO-GO`**：`1:1` 证据解引用恢复 `Reg41 = 0`，但被动单轮问答无需强塞睡眠边，保持 `engine.py` `0 diff` |
| **`MR-Mem v0.4.0`：涌现项目树 + 纯几何 `Surface-3`（`73f0372`）** | **`75.47% (+0.67 pp)`** | `94.29%` | `66.15%` | `78.41%` | **`68.87% (+3.33 pp)`** | `32,791 / 22,928` | **`0`** | **`GO` 合入主干**：零预设标签纯几何复发簇显著拉升 `H4`（`SLQ-HARD-41: 0.20 → 0.60`），零回退 |

`exp/v43.1` 期间定位并根治的 4 处结构断点（均已沉淀入 `v0.4.0` `stretch.py`）：
1. **单 `standing=1` 多 `SB` 组装门槛过严**：此前要求簇内含多个 `standing` 块才能成链，导致像 `S228` 这类“1 个核心 `standing` 锚点 + 多个演化跟进 `SB`”的真实长链被漏建；放宽为“至少 1 个活跃核心锚点 + 跨会话多 `SB` 支撑”后完整召回。
2. **中文双字滑窗分词碎片乱码**：纯 2-gram 切分把专业复合词切成伪公共词根污染主题纯度；引入复合词优先白名单与混合词法切分（`tokenize_mixed`）后彻底消除。
3. **睡眠期候选对爆炸与重复核验**：收敛为“跨时段张力演化 32 对 + 跨树高显著性几何桥 18 对”的 `<= 50` 对双通道预筛，并把已判否决对写入持久化账本，二次运行 `sleep` 重复 LLM 核验对数严格降为 `0`。
4. **`Stretch` 到原文 `Span` 的 `1:1` 精确证据解引用**：按槽位锚点精确回取支撑 `Span`，不再整簇泛化倾倒，彻底消除 `Reg41` 回退。

### 9.3 `Real-30` 真实 30 会话纵向基准与 `deepseek-chat` 正反序双盲评测
为检验系统在真实长跨度创作与架构思考中的纵向复盘能力，我们在《当抽象开始跑在现实前面》成文日之前的真实对话历史中构建了 **`Real-30`** 纵向基准：
- **隐私与数据边界说明**：`Real-30` 原始个人历史对话语料与含私人实体的加载脚本因个人隐私保护留存于本地私有评测仓 `mrmem-eval`，公开仓 `MR-Mem` 仅发布脱敏后的聚合指标与机制代码。
- **语料规模与防泄露校验**：共 `30` 个真实历史会话、`2,642` 条消息、`835,459` 字符，经 `TrueSpan` 消化为 `9,504` 个 `Span`、`472` 个 `SB`（含 `43` 个跨月延迟根因块），5 项 SQL 不变量全为 `0`；与目标成文全文做 12 字与 18 字滑窗查重，**重叠率为 `0`**；在 `K1 (07-05)`、`K2 (08-25)`、`K3 (09-10 成文前夜)` 三个严格时间切点上，跨切点未来信息泄露为 `0`，`K3` 因果时序倒置为 `0`，延迟楔子关系边从 `7` 条增至 `8` 条。
- **双盲评审协议**：采用 `deepseek-chat` 执行 A/B 与 B/A 正反序双通道盲评取均值，对比 **全量原文拼接基线（General Baseline，最高 42.8 万 tokens）**、**`TrueSpan v4.1.1`** 与 **`TrueSpan v4.3.1 / v0.4.0 Stretch 底座`**：

| 时间切点 | 评测系统 | 上下文开销（Tokens / 相对全量节省） | 双盲总分（满分 100） | 核心分项亮点与结构诊断 |
| :- | :- | :- | :- | :- |
| **`K1`（`07-05` 早期萌芽）** | General Baseline（全量原文） | `134,941` tok（基线） | `68.0 / 66.5` | 早期语料尚短，全量灌入未严重稀释注意力 |
| **`K1`（`07-05` 早期萌芽）** | `TrueSpan v4.1.1` | `10,703` tok（`-92.07%`） | **`68.5`** | 局部事实紧凑，但 `Surface-2` 黄金 4 链结构召回为 `0.0%` |
| **`K1`（`07-05` 早期萌芽）** | `TrueSpan v4.3.1 / v0.4.0` | `17,790` tok（`-86.82%`） | `65.0` | **`Surface-2` 黄金 4 链早期召回从 `0.0%` 升至 `50.0%`**，早期张力骨架已成形 |
| **`K2`（`08-25` 中期分叉）** | General Baseline（全量原文） | `341,398` tok（基线） | `71.0 / 69.5` | 靠 34 万 token 全量暴力覆盖维持召回，单次推理成本极高 |
| **`K2`（`08-25` 中期分叉）** | `TrueSpan v4.1.1` | `18,508` tok（`-94.58%`） | `57.5` | 跨月旧线索开始在局部 top-k 中断链 |
| **`K2`（`08-25` 中期分叉）** | `TrueSpan v4.3.1 / v0.4.0` | `26,789` tok（`-92.15%`） | **`58.0 (+0.5)`** | 证据落点得分 **`11.0 → 13.0 (+2.0)`**，抗幻觉得分 **`10.5 → 11.5 (+1.0)`** |
| **`K3`（`09-10` 成文前夜）** | General Baseline（全量原文） | `428,437` tok（基线） | `66.0 / 72.0` | 42.8 万 token 下已出现中段细节幻觉（抗幻觉得分 `12.0`） |
| **`K3`（`09-10` 成文前夜）** | `TrueSpan v4.1.1` | `20,990` tok（`-95.10%`） | `59.5` | 缺少跨树演化桥，难以把 7 月伏笔与 9 月架构判断合拢 |
| **`K3`（`09-10` 成文前夜）** | **`TrueSpan v4.3.1 / v0.4.0`** | **`28,433` tok（`-93.36%`）** | **`63.0 (+3.5)`** | **`T1-T2` 核心张力复盘 `13.5` 追平 42.8 万全量基线**；证据落点 **`9.0 → 11.0 (+2.0)`**；在节省 `93.36%` 上下文（`28,433` vs `428,437` tok）的同时，**反幻觉表现不输全量原文硬塞（`12.5 vs 12.0`）**（小样本 `+0.5` 分不作统计显著反超宣称） |

### 9.4 主动灵感触发（Active Inspiration）五项门禁回放实测
在 `SLQ` 与 `Real-30 (K1 → K2 → K3)` 上对 `inspiration_trigger.py` 执行全链路回放，5 项硬验收门禁一次全过：

| 验收门禁 | 门禁阈值要求 | `SLQ` / `Real-30` 实测结果 | 判定 |
| :- | :- | :- | :- |
| **G1：日常流水账零 LLM 硬拦截（`H2`）** | `ROUTINE_LINEAR` 拦截率 `= 100%`，消耗 `0` 次 LLM | `SLQ` 拦截 **`216 / 216 (100%)`**；`Real-30` 拦截 **`175 / 175 (100%)`**，零 LLM 调用 | **PASS** |
| **G2：时间切点零未来穿越 & 零越权预写** | 跨切点未来引用 `= 0`；用户回应前写入 `spans / SBs = 0` | `K1/K2/K3` 跨切点泄露 **`0`**；审校放行 `19/24`（淘汰 `5` 条入 `rejected_inspirations`）；`spans/SBs` 预写 **`0`** 行 | **PASS** |
| **G3：溯源根签名负账本抗漂移抑制（`H4`）** | 否决后即使原链追加新 `after/updates` 节点，同根复发率 `= 0%` | 基于 `canonical_lineage_root`（`pir_...`）根锚点哈希，追加新演化节点后二次睡眠复发率 **`0.0%`** | **PASS** |
| **G4：真实语境贴题捎带 vs 闲聊零打扰** | 紧邻会话贴题率显著，无关闲聊误捎带率 `<= 5%` | `Real-30` 紧邻真实会话贴题命中 **`12 / 17 (70.59%)`**；30 条无关日常闲聊误捎带 **`0 / 30 (0.0%)`** | **PASS** |
| **G5：`pre_turn` 预算红线与出站脱敏** | 总捎带（前沿 + 唤醒 + 灵感 + 反驳提示）`<= 420` tok，单条灵感 `<= 90` tok | 实测 `pre_turn` 峰值 **`392` tok**（单条灵感峰值 `<= 90` tok，反驳提示 `33 <= 35` tok），`scrub_egress_text` 100% 生效 | **PASS** |

## 十、Mind-Runtime v0.3.0 / v0.3.1 跨仓合流与全绿 CI 封版矩阵

### 10.1 双仓接线与 `v0.3.1` 现网伴侣宿主合流要点
在将 `Mind-Runtime` 接入 `MR-Mem v0.4.0` 并收拢飞牛 NAS 现网伴侣宿主能力的过程中，系统一次性补齐了四项跨进程工程契约：
1. **双拓扑同契约 `TrueSpanInspirationPort`（`truespan_inspiration.py`）**：提供同进程 `InProcessTrueSpanInspirationPort` 与跨容器 `HttpTrueSpanInspirationPort`（对接 `MR-Mem` `SQLiteInspirationStore` 暴露的 `/v1/memory/inspirations/{reserve,consume,release,dismiss}`），共享 `BEGIN IMMEDIATE` 原子租约状态机（`PENDING ↔ RESERVED → CONSUMED`），确保前台 `Body` `pre_turn` 捎带与后台 `TrueSpanInspirationBackgroundWorker` / `tick.py` 主动推送严格互斥，且 30 分钟僵尸租约自动回收。
2. **`http_server.py` 跨进程重启租约自愈**：针对后台主动推送在容器重启瞬间可能丢失内存中 `wake_id` 租约的边界问题，在宿主持久化槽位存根中补齐跨重启 `consume / release` 恢复路径，杜绝重启导致的槽位悬挂。
3. **投递后 24 小时用户反驳回写负账本（`CONSUMED → DISMISSED`）**：主动消息或 `pre_turn` 灵感一旦送达即转为 `CONSUMED`；在随后 24 小时窗口内，若用户明确否定或表示无需跟进，`Body` 捎带的 `33` token 轻量反驳提示会驱动 `<mr_mem_proposal>` 或后台接口将该条已消费记录直接翻转为 `DISMISSED`，连同其 `pir_...` 溯源根签名永久封入 `rejected_inspirations`，全链路对 `lce-core` 零依赖。
4. **`v0.3.1` 伴侣宿主合流与默认静默安全门控**：以 `--no-ff` 无损合入 `feat/truespan-v41-and-persona-upgrade`（`063da98`、`96a56a4`、`6649bc4`），在 `http_server.py` 完整保留 `MR_PERSONAS_DIR`（`profile_version: 2`）、`MR_MEM_API_MODE=truespan_v41`、`MR_MEM_COMPILE_PROFILE`、`MR_MEM_AGENTS` 按 Agent 精确隔离、`MR_MEM_ASYNC_WRITE=1` 异步写队列排空以及 `Asia/Shanghai` 精简投影；在 `pipeline/orchestrator.py` 新增具名类型辅助函数 `_is_aborted_interaction(interaction: Interaction)` 以通过 D4.7 静态类型溯源审计；未显式设置 `MR_TRUESPAN_INSPIRATION_ENABLED` 时主动灵感与内联提案保持默认静默关闭，支持现网按需单开关灰度开启。

### 10.2 双仓封版门禁与 GitHub Actions 验收总表

| 验收维度 | `MR-Mem v0.4.0`（`73f0372`） | `Mind-Runtime v0.3.0`（`052a40e`，历史基线） | `Mind-Runtime v0.3.1`（`bbd6309`，现网终态） |
| :- | :- | :- | :- |
| **GitHub Release 地址** | `https://github.com/Jasonatafricanow/MR-Mem/releases/tag/v0.4.0` | `https://github.com/Jasonatafricanow/Mind-Runtime/releases/tag/v0.3.0` | `https://github.com/Jasonatafricanow/Mind-Runtime/releases/tag/v0.3.1` |
| **分支与标签一致性** | `origin/main == origin/dev == v0.4.0 == 73f0372`（含 `v0.4.0-truespan-v43`） | 不可变标签 `v0.3.0 == 052a40e` | `origin/main == v0.3.1 == bbd6309`（`quality.yml` 锁 `MR-Mem 73f0372`） |
| **静态检查与隐私门禁** | `ruff` `0` 告警；`gitleaks --log-opts="--all"` 412 提交 `0 leaks`；`.gitleaksignore` 纯 LF | `check_ruff_baseline.py` `609/801`；`check_mypy_baseline.py` `106/125` | `check_ruff_baseline.py` `609/801`；`check_mypy_baseline.py` `106/125`；D4.7 审计全绿 |
| **本地全量测试结果** | **`590 passed, 0 failed`**（含 `smoke_offline.py` `OFFLINE SMOKE OK`） | **`3,563 passed, 8 skipped, 4 deselected, 1 xfailed, 0 failed`**（跨仓 **`49/49`**） | **`3,578 passed, 8 skipped, 4 deselected, 1 xfailed, 0 failed`**（跨仓 **`49/49`**） |
| **远端 GitHub Actions Run ID** | `quality`: `49101633657`；`privacy`: `49101633644` / `49101798120`（全 `success`） | `quality`: `49102052413` / `49102442444`；`semantic-delta-host`: `49102442430`；`historical-tools`: `49102442532`（全 `success`） | `quality`: `49114050022`；`semantic-delta-host`: `49114049997`；`historical-tools`: `49114049994`（全 `success`） |
| **Windows 本地权威主目录** | `C:\projects\MR-Mem-pathA`（可编辑安装指向该目录，`20` 个临时 worktree 已回收） | 历史快照锚点（已保留不可变标签） | `C:\projects\w\mr-main`（可编辑安装指向该目录；`mr-v031-merge` 临时 worktree 已回收；`mind-runtime-main-merge` 未合入 WIP 保持原样并已补丁备份） |

## 十一、飞牛 NAS（fnOS :8882 / :8883 / :8881）三服务现网升级验收与零停机回滚手册

### 11.1 三服务现网升级落盘账本（`2026-12-13` 实测终态）
飞牛 NAS（`trim-012b` / `192.168.5.198`）全部三项核心记忆与运行态服务均于 `2026-12-13` 按“原子热备快照 → 影子沙箱预检 → 单容器零停机切换 → 跨容器健康与 5 项 SQL 不变量复核”规程完成现网升级，全程零触碰 `workbench`（`:8790` / `:8791`）、`mrmem-vector`（`:8880`）、`xiyue-pi`（`:8891` / `:8892`）、`kayla-pi`（`:8893`）及其他全部旁路容器。

| 核验项 | `:8882`（`mrmem-truespan-v41` 主库） | `:8883`（`mrmem-xiyue` 伴侣库） | `:8881`（`mind-runtime` 宿主） |
| :- | :- | :- | :- |
| **切换时间（CST）** | `2026-12-13T20:04:08+08:00` | `2026-12-13T20:51:05+08:00` | `2026-12-13T21:20:55+08:00` |
| **现网镜像与源码版本** | `mrmem-truespan:v0.4.0-73f0372`（镜像 ID `ebc25072579c`，495MB，源码 `MR-Mem v0.4.0 @ 73f0372`） | `mrmem-truespan:v0.4.0-73f0372`（镜像 ID `ebc25072579c`，495MB，源码 `MR-Mem v0.4.0 @ 73f0372`） | `mind-runtime:v0.3.1-bbd6309`（镜像 ID `aa3aac5f65f8`，208MB，同步标签 `mind-runtime:0.3.1`，源码 `Mind-Runtime v0.3.1 @ bbd6309`） |
| **网络与安全隔离契约** | `127.0.0.1:8882->8765/tcp` + `workbench_default`；`read_only: true`、`cap_drop: ALL`、`no-new-privileges:true`、`HF_HUB_OFFLINE=1`、`MR_MEM_TRUESPAN_SCRUB_EGRESS=1` | `127.0.0.1:8883->8765/tcp`；`read_only: true`、`cap_drop: ALL`、`no-new-privileges:true`、`HF_HUB_OFFLINE=1`、`compile_profile=companion` | `network_mode: host`（监听 `127.0.0.1:8881`）；`user: 1000:1001`；挂载 `./data/mind-runtime:/data/mind-runtime` 与 `./data/mind-runtime-personas:/personas:ro`（`xiyue.json` `profile_version: 2`） |
| **健康检查（`GET /health`）** | `status=ok`, `healthy=true`, `tenant_isolation=shared`, `encoder_id=BAAI/bge-small-zh-v1.5`, `vector_dim=512`, `compiler_configured=true` (`gemini-4-hydrogen-low`), `startup_encode_calls=0`, `audit.entries=4, chain_ok=true` | `status=ok`, `healthy=true`, `tenant_isolation=shared`, `compile_profile=companion`, `encoder_id=BAAI/bge-small-zh-v1.5`, `vector_dim=512`, `compiler_configured=true`, `startup_encode_calls=0`, `audit.entries=5, chain_ok=true` | `status=ok`, `agents=["kayla","xiyue"]`, `body_semantic_ir=true`, `memory_mode="http"`, `kayla/xiyue` 均 `active_turn=false, pending_memory_sync_count=0`（`xiyue` 累计 `synced=44, dead=0`），`restarts=0`, `health=healthy` |
| **影子沙箱预检与数据核验** | 切换前后 `spans = 33 -> 33`、`active_blocks = 8`（零丢失，现网自然增长至 `spans = 42, active_blocks = 9`）；`:18882` 影子库实测 16 表迁移 + 挖掘 `1` 条灵感、`search` 捎带、`disallow_raw_spans` 403、`reserve -> release` 与入站假密钥 HTTP 400 零落盘 | 切换前后 `spans = 179 -> 179`、`active_blocks = 25`（零丢失，现网自然增长至 `spans = 215, active_blocks = 26`）；`:18883` 影子库实测 `sleep(discover_inspirations=true)` 16 表迁移、`mature_lines=6, noop_spans=2, new_active_sbs=25, discovered_materials=0`（四道硬门禁精准拦截日常流水账） | 离线镜像冒烟通过（确认 `TrueSpanInlineMemoryEngine`、`HttpTrueSpanInspirationPort`、`HostInjectionConfig`、`_is_aborted_interaction` 与默认静默门控）；现网保留 `MR_MEM_URL=http://127.0.0.1:8883`、`MR_MEM_API_MODE=truespan_v41`、`MR_MEM_COMPILE_PROFILE=companion`、`MR_MEM_AGENTS=xiyue`、`MR_MEM_ASYNC_WRITE=1`，`MR_TRUESPAN_INSPIRATION_ENABLED` 保持 `<unset>` |
| **5 项 SQL 不变量 / 跨服务联检** | `leaked_active_bindings=0`, `oversized_atomic_sbs=0`, `illegal_self_loops=0`, `updates_contradicts_collision=0`, `corrupted_vector_blobs=0`（全 `0`） | `leaked_active_bindings=0`, `oversized_atomic_sbs=0`, `illegal_self_loops=0`, `updates_contradicts_collision=0`, `corrupted_vector_blobs=0`（全 `0`） | 全链路联检全通：`mind-runtime -> :8883/health` OK；`mind-runtime -> :8882/health` OK；`workbench -> mrmem-truespan-v41:8765/health` OK；`:8790/healthz` `{"ok": true}`；`:8880/health` OK；`xiyue-pi` / `kayla-pi` 等旁路容器全部在线无重启 |
| **夜间睡眠与冷备任务** | `/vol1/1000/personal-apps/mrmem-truespan-v41/daily_sleep_backup.py`（cron `15 4 * * *`）：备份原稿 `daily_sleep_backup.py.bak_20261212`，已启用 `{"discover_inspirations": true}`，`py_compile` 通过 | `/vol1/1000/personal-apps/mrmem-xiyue/daily_sleep_backup.py`（cron `25 4 * * *`）：备份原稿 `daily_sleep_backup.py.bak_20261213_pre_v040`，已启用 `{"discover_inspirations": true}`，`py_compile` 通过 | 无需额外夜间定时器（由 `:8882` `04:15` 与 `:8883` `04:25` cron 独立承接睡眠挖掘与冷备） |
| **切换前冷备与回滚镜像锚点** | 回滚镜像：`mrmem-truespan:rollback-pre-v0.4.0-20261213`（`6059c80d6b54`）；库快照：`.../mrmem-truespan-v41/backups/truespan_v41_pre_v040_20261213.sqlite`（`430,080` bytes，`PRAGMA quick_check=ok`） | 回滚镜像：`mrmem-xiyue:rollback-pre-v0.4.0-20261213`（`6059c80d6b54`）；库快照：`.../mrmem-xiyue/backups/xiyue_truespan_v41_pre_v040_20261213.sqlite`（`1,372,160` bytes，`PRAGMA quick_check=ok`） | 回滚镜像：`mind-runtime:rollback-pre-v0.3.0-20261213`（`1d8c14b9aac4`）；全量状态快照：`.../data/mind-runtime_full_pre_v031_20261213.tar.gz`（`746,131` bytes，34 entries）；compose 备份：`compose.yaml.bak_20261213_pre_v031` |

### 11.2 秒级应急回滚手册（三服务均已核验镜像与冷备完备）
由于 `MR-Mem v0.4.0` 对 SQLite 采用纯增量建表（未破坏任何 `v4.1.1` 既有列与索引），且三项服务在切换前均已固化原子快照、原版 `compose.yaml`、原版睡眠脚本与回滚镜像标签，一旦后续观察期出现非预期异常，可在 30 秒内独立或联合回滚：

1. **回滚 `:8882`（`mrmem-truespan-v41`）至 `v4.1.1`**：
```bash
cd /vol1/1000/personal-apps/mrmem-truespan-v41 \
  && cp -p compose.yaml.bak_20261213_pre_v040 compose.yaml \
  && cp -p daily_sleep_backup.py.bak_20261212 daily_sleep_backup.py \
  && sudo docker compose -f compose.yaml up -d --no-build \
  && curl -sS http://127.0.0.1:8882/health
```
（若需同时恢复切换前数据库快照，先 `sudo docker stop mrmem-truespan-v41`，执行 `cp -p backups/truespan_v41_pre_v040_20261213.sqlite data/truespan_v41.sqlite` 并移除 `data/truespan_v41.sqlite-{wal,shm}` 后再启动容器。）

2. **回滚 `:8883`（`mrmem-xiyue`）至 `v4.1.1`**：
```bash
cd /vol1/1000/personal-apps/mrmem-xiyue \
  && cp -p compose.yaml.bak_20261213_pre_v040 compose.yaml \
  && cp -p daily_sleep_backup.py.bak_20261213_pre_v040 daily_sleep_backup.py \
  && sudo docker compose -f compose.yaml up -d --no-build \
  && curl -sS http://127.0.0.1:8883/health
```
（若需同时恢复伴侣库切换前快照，先 `sudo docker stop mrmem-xiyue`，执行 `cp -p backups/xiyue_truespan_v41_pre_v040_20261213.sqlite data/xiyue_truespan_v41.sqlite` 并移除 `data/xiyue_truespan_v41.sqlite-{wal,shm}` 后再启动容器。）

3. **回滚 `:8881`（`mind-runtime`）至 `mind-runtime:0.2.1`（`96a56a4`）**：
```bash
cd /vol1/1000/personal-apps \
  && cp -p compose.yaml.bak_20261213_pre_v031 compose.yaml \
  && sudo docker tag mind-runtime:rollback-pre-v0.3.0-20261213 mind-runtime:0.2.1 \
  && sudo docker compose -f compose.yaml up -d --no-build --no-deps mind-runtime \
  && curl -sS http://127.0.0.1:8881/health
```
（如需恢复切换前完整状态目录，停止容器后执行 `tar -xzf /vol1/1000/personal-apps/data/mind-runtime_full_pre_v031_20261213.tar.gz -C /vol1/1000/personal-apps/data` 再启动。）

## 十二、Google Drive 总目录（`LCE-LongBench`）归档清单与下一阶段演进边界

### 12.1 `LCE-LongBench`（`1ZCOkfrkB3eqFucG0LXzbmjkMMCNuC4bn`）权威文件矩阵
本次封版同步完成后，Google Drive 总目录内保留两代清晰可溯的封版快照与滚动日志：
- **最新 `2026-12-13` `MR-Mem v0.4.0 + Mind-Runtime v0.3.1` 封版基线**：
  - `TRUESPAN_V040_SEALED_HANDOVER_AND_V43_REPORT_20261213.md`（Google Doc 在线审阅版：`1JizYZ-WLVf2nmJO2JagYXfTE-lpHoCy5IuC2jYaql5g`）与 `TRUESPAN_V040_SEALED_HANDOVER_AND_V43_REPORT_20261213_RAW.md`（原始 Markdown 宽表留档版）
  - `DEVLOG_20261213_v0.4.0_sealed.md`（Google Doc 封版快照：`12KQdvpKkjwMCALyXQm3Q8onnXQ0cqBV3Ae3nGPZgIJY`）以及同步至同一状态的滚动版 `DEVLOG.md`（Google Doc：`1-maUODBPkClYftHb3NoZCRRshoy3MObsOSHcLJIqp0Y`）
- **历史只读快照（永久保留不覆盖）**：
  - `TRUESPAN_V411_SEALED_HANDOVER_AND_V42_EXPERIMENT_REPORT_20261212.md`（`1AFBDvH24Jq0eg2xV_dlChoo4UsBqzz6jykjMp-q4UH8`）及 `_RAW.md`（`1811PnoFWgNoX0Fq40BlcI4EPnaABDPPI`）
  - `DEVLOG_20261212_v4.1.1_sealed.md`（`1d1AYMNwEm5TKdS3s5LHAbdzW9MITF43eSlxMVm_mb0U`）

### 12.2 现网观察期纪律与后续演进边界
1. **7 天自然流量静默蓄水观察期**：依托飞牛 NAS 每日 `04:15`（`:8882` 主库）与 `04:25`（`:8883` 伴侣库）两套 `daily_sleep_backup.py`（均已开启 `discover_inspirations=true` 与 `VACUUM INTO` 冷备），连续观察真实自然流量下 `stretches`、`stretch_links`、`inspiration_materials` 与 `rejected_inspirations` 的生长密度、质感与零打扰表现；在此期间冻结检索与触发阈值微调，避免用合成假设干扰真实分布观测。
2. **单环境变量开关灰度开启前台呼吸捎带与后台主动推送**：当前飞牛 NAS `:8882`、`:8883`（`MR-Mem v0.4.0`）与 `:8881`（`Mind-Runtime v0.3.1`）三服务已全部合龙到位，且 `:8881` 默认保持 `MR_TRUESPAN_INSPIRATION_ENABLED` 未设置态静默关闭，不改变溪月当前对话体感；待数个自然夜间睡眠周期产出的真实 `inspiration_materials` 样本经人工抽检确认质感稳定后，无需重新构建镜像，仅需在 `/vol1/1000/personal-apps/compose.yaml` 中为 `mind-runtime` 显式打开 `MR_TRUESPAN_INSPIRATION_ENABLED=1` 即可完成从“后台静默蓄水”到“前台呼吸吐纳”的最后一厘米切换。

## 十三、2026-12-14 `MR-Mem v0.4.1` + `Mind-Runtime v0.3.2` 增补与同行评审收口

### 13.1 架构成熟度定界（Path A vs Path B）与安全/语种边界
1. **`Path A` 与 `Path B` 成熟度区分**：`Path A`（可信长程证据检索、双时态状态治理、`forgets` 物理封存与 `v0.4.1` 拒答门控底座）已完成生产封版与现网稳定运行；`Path B`（睡眠期跨时间认知生长、`Stretch` 投影与主动灵感）已完成 `H1–H4` 防打扰硬门控与原子租约骨架落地，当前处于飞牛 NAS 现网自然流量静默观察期。
2. **本地与云端信任边界**：默认向量编码（`BAAI/bge-small-zh-v1.5` 512d ONNX，`HF_HUB_OFFLINE=1`）、SQLite WAL 存储与默认检索（`MR_MEM_TRUESPAN_DECISION_MODE=off`）100% 本地零外发；仅当启用云端轻量编译或 `decision_mode=uncertain|always`（`gemini-decision-1` 零输出拒答门）时才产生出站请求，且强制前置流经 `security.py`（入站密钥 HTTP 400 零落盘拒收、出站 `scrub_egress_text` 凭据脱敏）、`tenant_pool.py`（`per_user` 独立白化基线物理分库）、`purge.py`（引用计数级联物理字节清零）与 `AuditLedger`（零明文 SHA-256 哈希链），并要求绑定 Paid Tier 数据零留存密钥。
3. **语种与换模边界**：默认 `BAAI/bge-small-zh-v1.5` + 混合分词 BM25 针对中文及中英混排代码、研发与日常对话语料优化；纯英文或多语种语料部署需切换对应编码器并全量重算 `embed_vectors` 与 `corpus_mean_blob`。

### 13.2 `MR-Mem v0.4.1`：`Gemini Decisions 1`（`noul`）零输出旁路拒答门
针对伴侣库现网实测暴露的“未命中查询仍回退 `argmax` 制造噪音”及“时间/地点错位对抗伪造召回”问题，`MR-Mem v0.4.1`（`64df77e91fab9b4bb66d04980804ab3c9e632b01`，默认保持 `MR_MEM_TRUESPAN_DECISION_MODE="off"`）在 `src/mr_mem_aml/truespan/decision_filter.py`、`engine.py`、`service.py` 落地三层去噪门控：
- **Gate 0 本地短路拒答**：当 `engine.py` 暴露 `fallback_argmax_used == True` 时，在 `uncertain / always` 模式下直接本地短路拒答（`0` 次云端调用、`0` 成本、`abstained = True`）。
- **Gate 1 精准触发**：取消 `len(summaries) <= 8` 无条件触发，仅在 `max_z < 6.5` 或问句/时间地点锚点线索命中时调用云端，高置信单点查询零云端延迟直出（实测 `富阳 腰花面` `152ms`、`0` 次云端调用）。
- **Gate 2 28+8 候选与全图 5 类边 BFS 闭包**：单次 `noul` 前向评估上限扩至 `28` 块并强制并入最新 `8` 个活跃块；尾部未进评估块仅保留与 `seed_kept` 在全图 5 类边（`updates / updated_by / after / continued_by / conflict_with`）下连通的 BFS 闭包块，同步清理孤立 `spans`；`service.py` 补齐 `updates / after / continued_by` 字段透出，配合 `Mind-Runtime v0.3.2`（`7061a29c3b8c5a56ebe110c1ebd4b3ef577025cc`）`_select_truespan_rows` 宿主侧 5 类边因果链保护与 `xiyue-pi` 客户端同步升级。

### 13.3 `SLQ 60` 与现网 `Companion-18` 对抗验收数据

| 评测集与模式 | 保留 / 拒答表现 | 召回 / F1 指标 | 上下文体积 / 延迟与费用 |
| :- | :- | :- | :- |
| **封存 `SLQ 60`（`decision_mode=off`）** | 可答保留 `60/60 (100%)` | `SpRec = 0.7480`, `FullQ = 30/60` | `MeanTok = 19,919`（`0` 云端调用） |
| **封存 `SLQ 60`（`decision_mode=uncertain`）** | **可答保留 `60/60 (100%)`（零误拒）** | `SpRec = 0.7425`, `FullQ = 30/60` | **`MeanTok = 13,482`（`-32.3%`）**，`734` 条 DAG 边受保护，`0` 报错，总费用 `$0.0228` |
| **封存 `SLQ 60`（`decision_mode=always`）** | 可答保留 `60/60 (100%)` | `SpRec = 0.7425`, `FullQ = 30/60` | `MeanTok = 13,002`（`-34.7%`） |
| **现网 `Companion-18`（`uncertain`，含 6 道时间/地点错位对抗）** | 可答保留 `6/6 (100%)`；越界/虚构/闲聊拒答 `6/6 (100%)`；时间/地点错位对抗拒答 `4/6 (66.7%)` | **Abstain F1 = `0.909`** | 高置信单点查询（`富阳 腰花面`）`152ms`、`0` 云端调用 |

### 13.4 双仓 `v0.4.1` / `v0.3.2` 发版与 CI 核验锚点
- **`MR-Mem v0.4.1`**：Release `https://github.com/Jasonatafricanow/MR-Mem/releases/tag/v0.4.1`，合并提交 `64df77e91fab9b4bb66d04980804ab3c9e632b01`（`main == dev`），远端 CI `quality #49392947690`、`privacy #49392947752` 全绿。
- **`Mind-Runtime v0.3.2`**：Release `https://github.com/Jasonatafricanow/Mind-Runtime/releases/tag/v0.3.2`，合并提交 `7061a29c3b8c5a56ebe110c1ebd4b3ef577025cc`；查明并修复原 `815126f` 远端唯一红灯（`tests/host/test_proactive_http_loop.py` 在 `+10h` 断言 `allowed==1`，因 `e64de0e` 将 `longing` 半衰期有意延长至 `24h` 导致未越阈，校准测试时钟为 `+24h` 后恢复 7/7 全绿），同步将 `.github/workflows/quality.yml` 中 `mrmem-core` 锁版本升级至 `64df77e91fab9b4bb66d04980804ab3c9e632b01`，远端 `quality #49394684154`、`semantic-delta-host #49394684191`、`historical-tools` 全部 `success`。
