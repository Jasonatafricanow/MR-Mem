# MR-Mem Gen-2（TrueSpan v4.1.1 / v0.4.2 兼容）生产配置与运行参数规范

**文档版本**：`v4.1.1`（兼容 `MR-Mem v0.4.2` 全托管扩展与边界契约）  
**适用内核**：`truespan_engine`、`stage_d_engine`、`mrmem_dual_profile_dispatch`、`decision_filter`  
**对标基线**：`MR-Mem v0.1.0-gen1` 零回归兼容 + `Synthetic-Life-Quant v1.1.1` 120 包双盲评测基线（`82.76%` 准确率，`0 / 60` 过时污染错误；`v0.4.2` 在 `N >= 150` 库上 60/60 比特级零漂移）

## 一、编译偏好路由与作用域优先级契约（CompileProfile Routing）

系统通过 `CompileProfile` 将研发构建/长文写作场景（`work`）、日常个人对话场景（`companion`）与第一代兼容回放场景（`legacy`）在契约层解耦，杜绝用单一说话人字数比例尺强压不同工作流。

### 1.1 四级确定性解析顺序

`resolve_scope_compile_profile` 按以下严格优先级决定每次入库与检索的有效策略，高优先级命中后立即短路：

1. **单次请求显式覆写（`request_override`）**：MCP 工具调用 `memory_add(compile_profile=...)` 或 HTTP Header `X-MRMem-Compile-Profile` 传入的显式值（支持别名：`work / build / coding / writing` 归一为 `work`；`companion / chat / life / personal` 归一为 `companion`；`legacy / aml` 归一为 `legacy`）。
2. **多租户/作用域映射表（`scope_compile_profiles`）**：按 `user_id` 或命名空间精确匹配优先，其次匹配带 `*` 尾缀的前缀规则（例如 `{"work:*": "work", "agent:coder:*": "work", "personal:*": "companion"}`）。
3. **实例级默认配置（`store_default`）**：`RuntimeConfig.compile_profile` 指定的全库默认值。
4. **场景兜底回退（`scene_fallback`）**：当上述三项均未显式配置时，仅在 `scene == "work"` 下进入 `work`，其余一律回退至 `legacy`，确保 `MR-Mem v0.1.0-gen1` 既有 `508` 项单测与 `122 / 122` 基准回放零行为漂移。

### 1.2 三档编译偏好核心策略对照

| 策略字段 | `legacy`（一代回放兼容） | `companion`（个人生活与日常对话） | `work`（研发构建与文字类工作） |
| :--- | :--- | :--- | :--- |
| `min_user_span_coverage` | `0.88` | `0.90`（原子模式）/ `0.88` | `0.00`（允许纯助手推进轮入账） |
| `allow_zero_user_outcome_sb` | `false` | `false`（禁无用户锚点的纯助手块） | `true`（“继续”确认轮实证落于助手侧） |
| `max_assistant_bound_ratio` | `0.55` | `0.85`（统一原子契约） | `0.95`（保障多步排查实证挂齐） |
| `max_spans_per_sb` | `None` | `16`（硬上限，防巨型吞并块） | `16`（硬上限，超限按因果链拆块） |
| `force_raw_base_fallback` | `false` | `true` | `true` |
| `collapse_continuation_acks_to_noop` | `false` | `false` | `true`（裸“继续/跑一下”自动归 `NOOP`） |
| `enable_final_retry_numeric_scrub` | `false` | `true` | `true` |

### 1.3 输入切片来源分流契约（`Span.source_kind`）

前置切分器 `segment_single_message` 为每个 `Span` 标记来源类别 `source_kind`（默认 `"user_authored"`，对历史缓存 JSON 完全向后兼容），编译器与校验器按来源执行差异化治理：

| `source_kind` 取值 | 触发判定条件 | 覆盖率分母计入 | 状态变更（`updates`）权限 | 编译与分片规则 |
| :--- | :--- | :--- | :--- | :--- |
| `user_authored` | 用户本人撰写的自然对话、指令、决策或修订说明 | 计入 `substantive_user` | 允许触发 `updates` 与 `forgets` | 标准子句/转折词切分与 `1:1` 实证绑定 |
| `pasted_external` | 多行 `>` 引用块（`>= 3` 行）或带显式外部粘贴头（如转发邮件、外部文章摘录、第三方公告） | **不计入** `companion` 覆盖率分母 | **禁止单独触发** `updates`（无用户本人表态时自动降级为 `after`） | 允许按参考背景择优挂接或标 `SKIP`，防止几千字外部摘录撑爆单块配额 |
| `tool_log` | 原始终端堆栈回显（`Traceback`）、结构化日志流或 `<｜tool` 协议块 | 不计入用户覆盖率分母 | 禁止单独触发 `updates` | 仅提取含根因路径/错误码的关键诊断切片挂入对应排查块，冗余绿灯日志归 `SKIP` |
| `longform_essay` | 显式 `doc_mode="longform_essay"`，或单条消息 `>= 2,500` 字符且含 `>= 3` 个 Markdown 章节标题、无多说话人交替 | 按章节段落独立核算 | 修订旧稿论点时允许 `updates` | 启用长文手稿模式：按章节与核心论点切分为有序原子块序列 `B1 -> B2 -> B3`，以 `after` 串联论证推进脉络 |

## 二、编译提示词缓存不变量与在线前沿封口规范

### 2.1 100% 静态前缀缓存不变量（KV Prefix Cache Invariant）

无论是云端 Context Caching 还是本地推理引擎（vLLM / SGLang / llama.cpp）的 Automatic Prefix Caching，只要系统指令前缀出现哪怕 1 个字节的动态拼接，整段规则头的 KV 缓存即告失效。`contract.py:build_window_prompt` 严格执行两段式物理隔离：

1. **字节级冻结静态前缀（Static System Prefix）**：包含角色声明、原子指针第一性原理、`work / companion` 编译规则、数字剥离红线与 `ANALYSIS -> JSON` 输出格式模板。在选定 `(compile_profile, domain, mode)` 后，该前缀在全生命周期内保持 **100% 字节恒等**，严禁在规则条文内部插入动态 `existing_facets` 列表、会话 ID 或当前墙钟时间。
2. **动态上下文尾部（Dynamic Context Footer）**：按变动频率由低到高依次排布在静态前缀之后：
   - `## REFERENCE_KNOWN_AT`：当前窗口参考入库时间戳（供相对时间短语推算 `occurred_at_hint`）。
   - `## EXISTING_CANONICAL_FACETS`：当前受控规范复现标签词表。
   - `## OPEN_FRONTIER`（及 `### PENDING_FRONTIER_ASSISTANT_SPANS`）：当前会话尚未封口的活跃前沿块与上一轮待确认助手切片。
   - `## RETRIEVED_HISTORY_CANDIDATES`（热启动）或 `## ACTIVE_STEPS`（冷启动同窗）：白化零点唤醒的历史候选块。
   - `## WINDOW_SPANS`：本窗口待编译的编号子切片。

实测开启前缀缓存后，热启动微窗编译的有效计费输入倍率从无缓存的 `3.38x` 降至 **`1.40x`**。

### 2.2 冷热统一原子规则与 `OPEN_FRONTIER` 自动封口（Rollover）

为消除冷启动（`atomic_truespan=True`）与热启动（`DynamicSessionRuntime`）之间的产物粒度断层，热启动微窗模式同步执行以下原子自包含约束：

- **自包含触发与结论同绑**：任何绑定了用户提问、排查指令或回测核查的 `SB`，必须同时绑定给出根因、实测数值、配置路径或最终裁决的助手子切片，保证 `SB -> SB.spans` 1:1 直出时无需 `±1` 邻轮盲扩即可独立自洽。
- **前沿块 `12` 片自动封口（`max_open_frontier_spans = 12`）**：在多轮连续说“继续”的长排查会话中，若对同一个 `N_open` 无限制执行 `op = "extend"`，该块切片数会突破原子上限并退化为巨型块。`DynamicSessionRuntime` 对每个 `session_id` 的前沿块执行双层阈值治理：
  1. 当某个前沿块 `N_x` 已绑定的累计切片数达到 `max_open_frontier_spans`（默认 `12`）时，下一微窗准备阶段自动将其从 `OPEN_FRONTIER` 移出封口，并保底注入 `RETRIEVED_HISTORY_CANDIDATES`（标注 `[ROLLED_OVER_FRONTIER: link continuation via after]`），引导编译器开立新阶段块 `B1` 并通过 `"after": ["N_x"]` 保持因果不断链。
  2. 当单次微窗对尚未达 `12` 片的 `N_x` 执行 `extend`，且合并后累计切片数将超过硬上限 `max_spans_per_sb`（默认 `16`）时，入库层自动将该次增量切片分叉为新块 `N_new`（继承会话与标签并自动补记 `after = ["N_x"]`），确保全库任意 `SB` 严格满足 `len(spans) <= 16`。

### 2.3 编译层孤儿助手实证闭合参数（`close_orphan_assistant_evidence`）

| 参数名 | 默认值 | 物理作用与安全边界 |
| :--- | :--- | :--- |
| `max_msg_dist` | `8` | 允许向单个活跃 `SB` 专属消息区间外吸附实证助手切片的最大消息轮距离 |
| `min_idf_gain` | `9.0` | 待吸附助手切片与目标 `SB` 重叠稀有词的最低累计 IDF 门槛（区间内或紧邻 `dist <= 1` 乘 `0.72` 折算，远端乘 `1.15` 加严） |
| `min_cov_ratio` | `0.10` | 待吸附切片对目标 `SB.text + facets` 稀有词摘要权重的最低覆盖比例；对紧邻唯一归属 `SB` 用户确认轮前序的结构化定量输出块支持单归属拓扑认领 |
| `max_span_chars` | `620` | 参与自动吸附的单切片字符上限，防止长篇泛泛教科书说明被误吸 |

### 2.4 双时间轴回溯字段（`occurred_at_hint`）与双活冲突边（`contradicts`）

- **`occurred_at_hint`（非对角线双时间轴锚点）**：`SB.text` 继续严格禁止写入年份、日历日期与十进制测量值；当用户在 `known_at`（例如 `2026-10`）回溯陈述发生在过去某明确日期的事实（例如“其实 8 月 15 号那次网关断流是因为证书过期”）时，编译器在 JSON 对象中输出可选字段 `"occurred_at_hint": "2026-08-15"`（支持 `YYYY-MM-DD` 或完整 ISO-8601 UTC 格式，校验器拒绝非法日期格式）。`consolidate_sleep()` 将 `occurred_at_hint` 映射为 `BitemporalBlock.occurred_start / occurred_end`，而保留会话真实墙钟 `timestamp` 作为 `known_at`，支撑非对角线回溯楔入零因果倒置。
- **`contradicts`（未决矛盾双活边）**：当新证据或跨渠道记录与既有记忆块 `N_x` 发生客观事实冲突，但用户尚未拍板废止旧说（例如两份日志对同一故障给出互斥归因，或口头记忆与账单记录矛盾）时，使用 `"contradicts": ["N_x"]`。与单向覆盖折叠的 `updates` 不同，`contradicts` 保持冲突双方均为 `active` 终态，检索命中任一方时对称拉起冲突对偶块并注入 `[CONFLICT_WITH: N<k>]` 显式标记，交由下游推理层基于双侧原始证据裁决。

## 三、白化零分布检索与冷热运行态阈值规范

### 3.1 `TrueSpanReadout.retrieve_pure_mechanism` 参数矩阵

以下两组预设分别对应 **高召回评测/重型问答档（`v4.1_benchmark`）** 与 **日常低延迟流式默认档（`v4.1_interactive`）**，所有门限均建立在中心化余弦与去高频词线性 BM25 的相关系数 $\rho$ 白化零分布 $N(0, 1)$ 之上，不含任何隐藏 `Top-K` 截断：

| 参数名 | `v4.1_benchmark`（60 题官方 82.76% 档） | `v4.1_interactive`（在线交互推荐档） | 机制说明 |
| :--- | :--- | :--- | :--- |
| `w_c` / `w_b` / `b_floor` | `0.60` / `0.40` / `4.0` | `0.60` / `0.40` / `4.0` | 中心化余弦（Median/MAD）与线性 BM25（Mean/SD）的 Stouffer 通道权重及零膨胀方差底 |
| `max_df_ratio` | `0.08` | `0.08` | 库规模 `>= 50` 时屏蔽 `DF > 8%` 的高频泛化对话词，防止虚抬 BM25 基线 |
| `z_sig` | `4.05` | `3.80` | `0.50 * z_sb_direct + 0.50 * z_sb_bound` 融合显著性核心种子准入门槛 |
| `z_span_or` | `5.45` | `5.15` | 无失真双向或门：单侧绑定原文通道独立准入门槛（不污染全局 MAD） |
| `z_dir_or` | `4.80` | `4.55` | 无失真双向或门：单侧 `SB` 摘要通道独立准入门槛 |
| `dag_hop1_z` / `dag_hop2_z` | `1.60` / `2.10` | `1.60` / `2.10` | 从 `core_seed_sbs` 出发的 1 跳与 2 跳因果 DAG（`updates / after / continued_by`）衰减门限 |
| `stage_d_z` | `2.30` | `2.30` | 从 `core_seed_sbs` 出发并受 `as_of` 切面可见性门控的 Stage D 成熟轨迹兄弟门限 |
| `s3_struct_min_seeds` | `3` | `3` | `Surface-3` 复现同群无上限展开所需命中的高置信核心种子数（`z >= 3.0` 且群规模 `<= 28`） |
| `sup_deref_z` | `1.80` | `1.80` | 被 `updated_by` 折叠取代的历史旧块解引用其早期原始切片的显著性门槛 |
| `raw_fallback_z` | `5.30` | `5.30` | 未绑入任何活跃 `SB`、且非墓碑/非 `NOOP` 的孤立高显著原始切片兜底直出门槛 |

### 3.2 热启动流式唤醒、增量同步与后台睡眠整合参数

| 运行组件与参数 | 生产默认值 | 运行行为与触发时机 |
| :--- | :--- | :--- |
| `max_frontier` | `3` | 每个 `session_id` 独立保留的未封口前沿块最大槽位数 |
| `max_open_frontier_spans` | `12` | 单个前沿块触发自动封口转入历史候选区的累计切片阈值 |
| `wakeup_z_sig` | `2.80` | 热启动微窗编译前从全库唤醒历史活跃终态块的白化零点门槛（活跃块 `< 24` 时自动回退 `hybrid_norm_score > 0.15`） |
| `wakeup_top_k` | `None` | 默认不设硬卡槽上限；仅在超低显存边缘端可按需设为 `24–32` |
| `readout.sync_incremental()` | 自动触发 | 当微窗仅包含新增切片、`new / extend` 块且未触发任何 `forgets` 墓碑封存时，以 $O(\Delta)$ 增量编码新切片与新 `SB` 并原地更新 BM25 DF 与中心化均值向量，省去全库重编码 |
| `consolidate_sleep()` | 会话空闲 `>= 15 min` 或累计新增 `>= 25` 个 `SB` | 零 LLM 调用慢路径：对齐漂移 `facets` 至规范词表，重跑 `BitemporalA4RRuntime` 刷新双时间轴轨迹兄弟缓存，并输出跨会话未覆盖漂移候选对 |

### 3.3 `v0.4.2` 全托管检索扩展（小库自适应、常驻通道、时间窗回放与宏观综述）

为覆盖冷启动小库（`< 150` 活跃块）、跨查询零词面重叠的常驻偏好/格式约束、纯时间区间情节回放及全局综述/事件排序场景，`v0.4.2` 在保持 `N >= 150` 大库（`SLQ 60` 等）检索行为比特级不变的前提下，向 `POST /v1/memory/search` 与 MCP `memory_search` 补齐四项正交机制：

| 参数 / 机制 | 默认值 / 环境变量 | 行为与安全边界 |
| :--- | :--- | :--- |
| 小库白化方差底自适应 | 触发阈值 `150` 活跃块（`SMALL_CORPUS_N_THRESHOLD`） | 当有效活跃块 `n_valid < 150` 时，`compute_whitened_null_z` 按 `max(1.0, b_floor * ln(N) / ln(150))` 连续平滑缩放 BM25 方差底（`N = 149 -> 150` 无跳变），且 `1 <= n_active < 150` 触发 `fallback_argmax` 时返回前 `3` 块而非单块；`n_valid >= 150` 时严格保持 `b_floor = 4.0` 零漂移 |
| 小库禁 Gate 0 本地盲拒 | `MR_MEM_TRUESPAN_DECISION_SMALL_CORPUS_MAX_BLOCKS=150` | 当 `active_block_count < 150` 且 `fallback_argmax_used = True` 时，禁止在本地 0ms 短路拒答，改为交由 `gemini-decision-1` 审阅候选后再决定保留或拒答（`>= 150` 块大库仍保留 Gate 0 本地短路） |
| `include_standing` / `standing_max_chars` | `true` / `1200` | 在独立低预算通道 `standing_blocks` 中置顶返回未废止、非遗忘的活跃 `standing=True` 偏好与格式规则块，并纳入 `decision_filter` 评估视野避免隐式偏好题被误拒；若最终裁定 `abstained = True`，则清空 `standing_blocks` 与非墓碑 `data_items` |
| `forget_tombstones`（按需第三人称墓碑） | 自动按需触发（最多 `2` 条） | 仅当查询经语料中心化余弦/词法门控命中已物理封存的 `forgets` 块时，输出 `spans: []` 的第三人称 `[FORGET]` 墓碑声明，严禁读出任何 `is_sealed = 1` 原话切片，且对无关查询保持零粉红大象泄漏 |
| `include_spans` | `true` | 控制是否下发原始 `spans` 切片；在 `abstract_only` 读级强制覆写为 `false` |
| `time_from` / `time_to` / `include_noop` / `filter_session_id` / `max_window_spans` | `None` / `None` / `false` / `None` / `200` | 传入任一时间端点（支持 `YYYY-MM-DD` 对称解析至 `00:00:00Z` / `23:59:59.999999Z`）时切换为 `retrieval_mode="time_window"`，允许 `query=""` 直读 `[time_from, min(time_to, as_of)]` 区间内 `is_sealed = 0` 原始切片；仅在时间窗模式下允许显式传入 `include_noop=true` 读取日常 noop 对白切片，常态检索与 `is_sealed = 1` 物理屏蔽绝对不动 |
| `overview_mode` / `overview_max_chars` | `"auto"` / `12000` | 支持 `"auto" / "always" / "off"`；仅对含明确全局范围或时序限定词的总结/排序查询自动构建零 LLM 宏观视图 `macro_overview` 并纳入 `decision_filter` 评估，严禁覆写 `abstained = True`（假题仍干净拒答并清空 `macro_overview`） |
| `MR_MEM_TRUESPAN_DECISION_MODE`（`gemini-decision-1` 零输出拒答门） | 默认 `"off"`（可选 `"uncertain"` / `"always"`）；`MR_MEM_TRUESPAN_DECISION_UNCERTAIN_MAX_Z=6.5` | 默认 `"off"` 保持 100% 本地零外发；`"uncertain"` 在 `max_z >= 6.5` 且无时空锚点/问句线索时走 Gate 1 本地零云端直出。计费遵循 API 原生零输出 Token 属性（`$0.10 / 1M` 输入 Token，**不支持 Context Caching 与 Batch 折扣**）；实测 `SLQ-60` 总账单 `$0.0228 / 60` 题（均约 `3,800` 输入 tok = `$0.00038`/题，每题压降下游读出 `6,437` tok，`19,919 -> 13,482`），`122Q` 实测 `$0.01574 / 122` 题，基于 `SLQ-60` 基准触发分布导出下游主模型未缓存输入单价 `> $0.06 / 1M` 时具备财务净收益（现网长期自然流量触发率分布另计） |
| 离线向量重算工具（`scripts/reembed_truespan_sqlite.py`） | 零 LLM 调用（`SQLiteTrueSpanRepository.reembed_vectors`） | 针对存量 SQLite 库切换编码器（如切换多语种 `BAAI/bge-m3` ONNX）时，单事务重算全部 `embed_vectors` 与 `corpus_mean_f32` 并校验 5 项 SQL 不变量归零，配合长度分桶批处理规避 CPU ONNX 填充开销；仅允许单库单编码器，严禁跨编码器混算余弦 |

离线向量重算 CLI 标准用法（`--out` 先复制源库再重算，保留原库只读安全；原地改写须显式传 `--in-place`）：

```bash
python scripts/reembed_truespan_sqlite.py \
  --sqlite /var/lib/mrmem/truespan_v41.sqlite \
  --out /var/lib/mrmem/truespan_v41_bge_m3.sqlite \
  --encoder bge_onnx \
  --model-path /models/bge-m3-onnx \
  --encoder-id BAAI/bge-m3 \
  --max-length 512 --stride 256 --batch-size 512
```

> 实证边界说明：`v0.4.2` 的 `< 150` 块 `ln(max(N, 2)) / ln(150)` 平滑缩放与 `reembed_truespan_sqlite.py`（`BAAI/bge-m3`）目前仅在五个百块级（`89–111` 块）英文测试库（`BEAM-100K` / `PM2-32K`）上使 `BEAM-100K` 达到与原文基线 `P1` 统计不可区分的水平（`|t| <= 0.17`）并隔离出 `PM2-32K` 宽画像缺口；中英跨语言互检衰减、`50 -> 1,000` 块过渡区单调性及其他多语种编码器泛化尚未进行网格扫描验证。同时，前置细切片边界由 `segmenter.py` 纯确定性代码切分（零切分采样方差），而 `122Q` 2-Pass 与 `SLQ-60`（`82.76%`）正逆序盲评测量的均是“单次温度 `0.0` 编译归属落盘库给定条件下”的答题与裁判方差，跨随机种子的多轮重编译方差尚未单独量化；子模块细粒度消融锚定于确定性 `SpRec`，端到端问答净增益属整包粗粒度归因。

## 四、模型路由、门控解耦与隐私合规红线

### 4.1 编码器与编译器推荐配型

1. **向量编码器（强制无截断池化与语种边界）**：默认采用 `BAAI/bge-small-zh-v1.5`（`512` 维 L2 归一化 `float32`，`HF_HUB_OFFLINE=1` 全程本地零外发），配合混合分词 BM25（`tokenize_mixed`）针对中文及中英混排代码、研发与日常对话语料优化。生产加载必须对超 `512` Token 的长代码块采用 `max_length=512, stride=256` 滑窗编码再按有效注意力掩码做加权均值归一化，严禁静默截断尾部内容。若部署于纯英文或多语种语料，需切换为对应英文/多语种编码器并全量重算 `embed_vectors` 与 `corpus_mean_blob`，禁止跨模型混算余弦。
2. **云端主力编译路由**：固定采用低思考开销模型 `gemini-4-hydrogen-low`（或同级 `thinking_level=low` 模型），温度 `0.0–0.1`。严禁将重思考模型用于常规分片编译，以免思维链吃掉 `5x` 输出配额并推高尾延迟。
3. **本地主力与云端精判混合路由（`Gemini Decision 1 v2.1`）**：
   - **冷启动大窗口建库**：强制关闭 `Gate 1`（`enable_gate1_micro_noop = false`，防止整窗误判跳过），并发跑完分片编译后开启 `Gate 2`（采用顶部一次输出 `[SB_CATALOG]`、下方仅传 `(later_id, earlier_id, kind, score)` 的去重目录协议统一裁决同场切缝对与跨场语义唤醒对）。
   - **热启动在线微窗**：开启 `Gate 1`（前置 `_NOOP_FORBIDDEN_COMMIT_RE` 硬提交动词本地否决锁，含状态变更动词时无条件禁止短路为 `NOOP`）；后台 `consolidate_sleep()` 攒够 `>= 10` 对跨场漂移候选后再批量触发一次 `Gate 2`。
   - **`Gate 3` 异常兜底**：仅在本地模型连续 `2` 次未通过 `parse_and_lock_window` 双射校验且无损数字清洗仍无法修复时，才将该单个微窗升级至云端重写。

### 4.2 本地与云端信任边界、Paid Tier 1 零留存与出口脱敏硬约束

- **本地与云端数据流边界**：
  1. **100% 本地零外发底座**：本地向量编码（`BAAI/bge-small-zh-v1.5` 512d ONNX，`HF_HUB_OFFLINE=1`）、SQLite WAL 持久化与默认检索（`MR_MEM_TRUESPAN_DECISION_MODE=off`）全程在本地进程内执行，不产生任何外部网络请求。
  2. **按需云端调用前置防护**：仅当显式启用云端轻量编译或 `MR_MEM_TRUESPAN_DECISION_MODE=uncertain|always`（`gemini-decision-1` 零输出拒答门）时才产生出站请求，且强制流经四道生产安全边界：`security.py`（入站密钥检测 HTTP 400 零落盘拒收、出站 `scrub_egress_text` 凭据与 PII 脱敏）、`tenant_pool.py`（`per_user` 独立 SQLite 与白化基线物理分库）、`purge.py`（`/v1/memory/purge` 引用计数级联物理字节清零）以及 `AuditLedger`（零明文 SHA-256 哈希链审计账本）。
- **零留存通道绑定**：凡向云端接口发送含个人对话、交易账本或私有仓库日志的编译、`Gate 1/2/3` 或 `gemini-decision-1` 拒答裁决请求，API Key 必须绑定已启用 Paid Tier 1 数据零留存（不用于模型训练与人工标注审核）的独立计费项目；健康检查若探测到配额降级为 Free Tier，必须立即熔断外发并降级为纯本地离线入库。
- **前置脱敏清洗（`scrub_egress_text`）**：云端请求发出前必须流经本地正则与熵值脱敏器，将 PEM 私钥块、`Bearer / sk- / ghp_` 凭证、数据库连接密码串及身份证号替换为确定性占位符 `<REDACTED_CRED_k>`，同时保留模块名、表名与算法标识符不被误伤。

## 五、生产环境标准配置模板与调优禁区

### 5.1 标准环境变量与 TOML 配置示例

```toml
[mrmem.store]
db_path = "/var/lib/mrmem/truespan_v41.sqlite"
compile_profile = "legacy"          # 顶层默认保持 legacy 兼容，按下方作用域精准分流
schema_version = "v4.1.1"

[mrmem.scope_profiles]
"work:*" = "work"
"agent:workbench:*" = "work"
"personal:*" = "companion"

[mrmem.encoder]
model_name = "BAAI/bge-small-zh-v1.5"
dim = 512
sliding_window_max_tokens = 512
sliding_window_stride = 256

[mrmem.compiler]
mode_cloud_model = "gemini-4-hydrogen-low"
mode_local_model = "Qwen3.8-27B-INT4"
temperature = 0.0
max_spans_per_sb = 16
max_open_frontier_spans = 12
auto_close_orphan_evidence = true
enforce_paid_tier_egress = true

[mrmem.readout]
preset = "v4.1_benchmark"           # 可选 "v4.1_benchmark" 或 "v4.1_interactive"
z_sig = 4.05
z_span_or = 5.45
z_dir_or = 4.80
dag_hop1_z = 1.60
dag_hop2_z = 2.10
stage_d_z = 2.30
s3_struct_min_seeds = 3
sup_deref_z = 1.80
raw_fallback_z = 5.30

[mrmem.runtime]
max_frontier = 3
wakeup_z_sig = 2.80
sleep_idle_seconds = 900
sleep_min_new_sbs = 25
```

### 5.2 严禁触碰的五条调优禁区

1. **严禁将 `MaxPool = max(z_sb_direct, z_sb_bound)` 写回全局 `z_scores`**：已在消融实验中证实会系统性抬高噪声块全局 `Median / MAD`，导致 `H3` 与 `H4` 各倒退约 `8 pp`；单通道强信号只能走 `z_span_or` 与 `z_dir_or` 独立旁路或门。
2. **严禁将星型并集（Star-Union）改成串联级联展开**：`2` 跳因果图、`Stage D` 轨迹兄弟与 `Surface-3` 复现同群只能从 `core_seed_sbs` 中心单轮扇出，禁止在 `Surface-3` 扩群结果上二次跑 DAG 或轨迹扩展。
3. **严禁在 `TrueSpan` 读出路径上加回 `±1` 邻轮盲扩或固定 `Top-K` 槽位上限**：证据完整性由编译层 `<= 16` 原子自包含规则与 `close_orphan_assistant_evidence` 负责，读出层只做 `1:1` 外键精确解引用。
4. **严禁向静态系统指令前缀拼入动态字段**：任何新增动态提示信息（如新增规范标签、会话元数据或参考日期）一律追加至末尾动态上下文区，违者会导致 KV Prefix Cache 命中率归零。
5. **严禁放宽 `forgets` 墓碑与 `NOOP` 的物理屏蔽掩码**：无论 `raw_fallback_z` 调至何值，`is_sealed = 1` 与 `is_noop = 1` 的切片在任何相似度下均不得进入读出结果。

## 六、系统动力学假设、三信号部分解耦与多主体边界契约（v0.4.2）

为便于架构评审与生产运维明确区分“设计选择”“已验证不变量”与“`v0.4.2` 已知非目标/未验证边界”，本节形式化约定三项系统边界契约：

### 6.1 维护时序与防时间投毒（Temporal Poisoning）边界

1. **`Path A` 准入期同步状态结算 vs. `Path B` 睡眠期衍生（设计选择）**：
   - **`Path A` 同步结算**：状态变更无需等待夜间批处理任务。宿主内联提案模式（`<mr_mem_proposal>`）在当轮提交期（`τ_settle ≈ 0`）同步执行 `updates` 前向折叠、`contradicts` 双活标注、`forgets` 物理封存（用户原话与紧邻助手回声统一置 `is_sealed = 1`）与 `O(Δ)` 增量向量/BM25 同步；全托管 `DynamicSessionRuntime` 模式在每 `1–3` 轮微窗或上下文折叠前显式 `flush` 时执行同步结算。
   - **`Path B` 睡眠期衍生**：`consolidate_sleep()` 在空闲/夜间执行零 LLM 规范标签对齐、双时间轴轨迹刷新、`Stretch` 四槽卡片生成与 `Inspiration` 灵感挖掘；所有主动灵感在投递前必须实时通过 `H1` 活跃未封存复核（`lifecycle == 'active'`、未封存、未被取代且 `known_at <= as_of`）。
2. **稳定性假设与上游分类前提**：记状态修正到达率为 `λ_correction`、入库至结算生效延迟为 `τ_settle`，`Path A` 防时间投毒以 **`λ_correction · τ_settle << 1`** 且上游 `source_kind` 切分与编译器状态修正/`NOOP` 分类未漏判为共同前提（若隐式修正被上游误判为 `NOOP`，`Path A` 仍会在残缺输入上同步放行旧状态）。
3. **已知残余边界（`v0.4.2` 限制）**：非内联微窗尚未封口/未触发 `flush` 的缓冲窗口内，新消息尚未产出 `updates` / `forgets` 边；历史对应块显著性低于热唤醒门槛（`wakeup_z_sig = 2.80`）的远期跨会话隐性冲突，仍受 `consolidate_sleep()` 周期对账约束。

### 6.2 单主体双活冲突 vs. 多 Agent 伪共识（False Consensus）边界

1. **单主体双活对账定位（设计选择）**：`contradicts` 双活对账（`[CONFLICT_WITH: N<k>]`）仅定位于**单主体/单租户内的未决事实保留**，配合 `Span.source_kind` 权属约束（禁止 `pasted_external` 与 `tool_log` 单独触发 `updates` 状态覆盖），阻断外部粘贴或工具回显篡改主状态。
2. **多 Agent 共享可写池非目标声明（`v0.4.2` 明确不支持）**：`v0.4.2` 不提供多 Agent 共享可写记忆池下的独立观测法定人数结算，也不提供机器强制的 `GLOBAL_UNRESOLVED` 消费锁。
3. **多 Agent 生产部署红线**：多 Agent 系统必须按 `agent:<id>:*` 命名空间或 `per_user` 独立 SQLite 分库隔离写入；跨 Agent 记忆共享必须走只读授权或 `read_tier="abstract_only"` 投影，严禁多主体向同一可写库交叉写入导致伪共识污染。

### 6.3 Salience / Ranking / Metabolism 三信号无读计数自强化的部分解耦与残余边界

1. **零读取频次正反馈（设计选择与不变量）**：系统不存在任何基于读取/命中次数的加权计分器，高频读取不会抬高记忆块排名或存活权重，从机制上阻断热块马太效应与幻觉自强化。
2. **三信号无读计数自强化的部分解耦**：
   - **`Salience`（`standing`、`source_kind`）**：在写入/编译准入期确定并冻结，不随查询频次漂移；
   - **`Ranking`（白化零分布 + 星型 DAG 闭包）**：纯查询期无状态显著性函数（`< 150` 块叠加 `ln(max(N, 2)) / ln(150)` 连续方差底缩放）；
   - **`Metabolism`（`updated_by`、`is_sealed`、`is_noop`）**：显式退役仅由事件边与入库权属驱动。写入期显著性冻结、查询期无状态排序与显式事件驱动退役已解耦，`standing_blocks` 经独立低预算槽（默认 `standing_max_chars = 1200`）输出。
3. **残余耦合边界（`v0.4.2` 限制）**：无显式 `updates` / `forgets` 事件推翻的自然衰老目前尚无独立被动时间衰减退休表；当活跃 `standing=True` 块累计超过 `1,200c` 预算时，仍依赖查询期近期序与 `decision_filter`（`rel_standing`）被动裁剪（确认拒答时清空非墓碑项）。

### 6.4 并发锁隔离、投递竞态闭锁与内联提案可观测性（`v0.4.3`）

1. **三锁正交并发契约（`TrueSpanV41Service`）**：
   - `self._state_lock`（`RLock`）严格限定于内存态 `store / readout / telemetry` 读写与本地 SQLite WAL 短事务落盘，严禁持锁发起任何外部网络或云端 LLM 请求；
   - `self._compile_lock`（`Lock`）仅串行化同一实例的 `add()` 窗口提交，不阻塞并发 `search()`；
   - `self._sleep_lock`（`Lock`）仅串行化后台 `sleep()` 任务，不阻塞并发 `search()` 与 `add()`，睡眠发现结果落盘前按乐观锁实时复核全部支撑 `sb_id` 仍满足 `H1`。
2. **`reserve_next -> consume_for_wake` 原子 `H1` 闭锁**：
   - `SQLiteInspirationStore.consume_for_wake(..., store=..., as_of=..., verify_only=...)` 在 `BEGIN IMMEDIATE` 写事务内二次校验全部支撑块仍满足活跃、未封存、未被取代条件；若租约期间并发发生 `forgets` 或 `updates`，原子翻转记录为 `INVALIDATED_BY_SUPPORT` 并返回 `consumed=False, invalidated_by_support=True`，宿主侧（`Mind-Runtime v0.3.3`）据此 100% 中止外发或提示词捎带。
3. **`GET /health` 内联提案降级可观测性**：
   - `GET /health` 的 `telemetry.inline_proposal` 固定输出 `admitted_fast_path`、`admitted_auto_repair`、`fallback_total`、`fast_path_rate` 以及规范原因分类 `by_reason`（`no_inline_proposal`、`invalid_proposal_schema`、`noop_forbidden_commit_violation`、`contract_bijection_violation`），用于持续监控模式 A 快路径命中率与降级原因分布。完整压测与三组实证数据见 [TRUESPAN_V043_CONCURRENCY_VARIANCE_EQUIVALENCE_AUDIT_20261215.md](TRUESPAN_V043_CONCURRENCY_VARIANCE_EQUIVALENCE_AUDIT_20261215.md)。
4. **共置切片被遗忘实体读出期局部遮罩（`v0.4.4`，`colocated_redaction.py`）**：
   - 当同一轮用户原话或紧邻助手确认切片同时覆盖被 `forgets` 封存的目标实体与仍活跃的兄弟实体时，底层切片保持 `is_sealed = 0` 且不改写 `segmenter.py` 切分边界与原始存储；读出文本组装层自动识别仅属于被遗忘目标且未出现在活跃兄弟块 `text / facets` 中的特异短语与边界精确 ASCII 标识，在读出副本中局部替换为 `[REDACTED]`，兼顾遗忘零回流与活跃兄弟完整可读。
