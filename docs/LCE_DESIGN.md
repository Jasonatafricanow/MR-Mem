# MR-Mem 记忆治理与 LCE 设计稿（v9）

> - **版本状态**：现行设计主稿（2026-12-29 重写定稿），与经授权校准后的 [LCE_FROZEN.md](LCE_FROZEN.md)、[ADR-0003](ADR-0003-DUAL-DEPLOYMENT-SOURCE-AUTHORITY.md) 及主干 `src/mr_mem_aml/truespan/`（`S0 + R0 + P0–P5.1`）完全对齐，零内部自相矛盾。
> - **演进史留痕**：含 2026-10 至 2026-12 八层批注与实验过程记录的完整 v8 原始手稿已逐字节归档至 [docs/archive/LCE_DESIGN_V8_ANNOTATED_202610_202612.md](archive/LCE_DESIGN_V8_ANNOTATED_202610_202612.md)。
> - **动结构、写提示词、改检索读出前，必先核对 §0、§2、§3 与 §7。**

---

## 0. 目标认识论状态与统一术语

**核心目标：知道就是知道，不知道就是不知道。不知道与无法确认都是合法状态，不是缺陷。**

| 目标效果 | 含义 | 系统底层实现方式 |
|---|---|---|
| **有证据** | 原文说过，当前有效 | 检索命中原文切片或 `SB`，在 D4 `[HISTORY]` 中按时间序呈现 `SB` 句干与 1:1 嵌套原话 |
| **过时** | 曾经为真，后来被推进更新 | `updates` 单向追新，旧 `SB` 完整留存不删；当前态读出前沿新值并沿演进图提供前后经过 |
| **错误** | 前文误述，或推断被用户否认 | `retracts` 标记勘误撤回；拒绝账本拦截已否认推导，用户纠正本身作为新 `SB` 追加 |
| **无法确认** | 有相关证据但证据本身定不了 | 未落定计划（`happened="open"`）不伪装成已发生；未决矛盾以 `contradicts` 双活并列于 `[CONFLICT]` 容器；`pasted_external` 与用户原话隔离 |
| **没说过** | 记录里根本没有 | D2 层不做硬阈值盲拒，可选校准决策旁路（`GeminiDecisionFilter`）判定无关时合法返回 `[]`（绝不合成“记录里没有 X”伪条目） |

### 0.1 统一术语表（全文、代码、提示词共用）

| 术语 | 精确定义 | 禁止混用的旧说法 |
|---|---|---|
| **原文（`Span`）** | 唯一事实权威；由 `segmenter.py` 确定性切出的编号原话切片（`M<k>.<p>`），带 `role / speaker / source_kind / time_given` | — |
| **SB（`SemanticBlock`）** | 避免断章取义的最小完整语义理解单元（“在聊的那件事”），Append-Only 不可变投影；只写主谓宾理解主干与专名锚点，度量数字与代码留在原文 | `block / node / point` 混用、原位修改旧块 |
| **治理边（`governance_edges`）** | 显式语义关系：`after`（事件推进）、`updates`（状态推进）、`retracts`（勘误否定）、`settles`（意图落定）、`contradicts`（双活冲突）、`forgets`（物理遗忘） | 单独的“承接层”、话头相接默认连边 |
| **Line** | 由 `SB` 与有向推进边自然长出的事件/思想演化轨迹，去中心化、无名字、永不结束 | 容器、主干/分支预设层级 |
| **晨昏线（Terminator）** | 记忆侧时态分界：已发生/已冻结（`happened="past"`，暗侧 `Path A`）vs 进行中/未落定（`happened="open"`，亮侧 `Thread`）；严守 §4.1 **不外露给答题模型** | 两个容器、“把 SB 搬进 Path A”、正文拼接 `[confirmed]` 戳 |
| **段（`Stretch`）** | 话题自然截断处收口的一截 `Line`；在 TrueSpan 中统一解耦至**离线睡眠期（`sleep`）**派生结构卡片与跨域同构连接（`Surface-2`），不作在线同步 RAG 依赖 | 在线同步强制二段式检索、靠硬正则触发的 `macro_overview` |
| **Path B** | 离线/睡眠期的跨会话认知演进、三类面（`Surface 1/2/3`）、自下而上 `ProjectTree` 与可证伪主动灵感（`Inspiration`） | 把在线检索侧车塞进 `search()` 热路径 |

---

## 1. 八条第一性原理

1. **原文是唯一权威，原文之上全是投影。** 数字、日期、代码、原始原话保存在不可篡改的 `Span`（拓扑 B）或宿主 `SourceRef`（拓扑 A）中；`SB`、治理边、段与树均为可审计、可重建的语义投影。
2. **Append-Only 不可变投影。** `SB` 一经落盘永不原位篡改正文或历史范围；任何状态推进、纠偏或遗忘一律以新 `SB` + 有向治理边追加，确保 `as_of` 时间旅行与审计可重放。
3. **时间才是确定性；时间流逝 ≠ 已发生证据。** 决定在说出时已发生；带时间计划过点冻结的是“曾有此计划”；无时间意图须等后续事实通过 `settles` 落定。
4. **一次推理，不付两次钱。** 在线交互由宿主 `Body` 当轮顺带吐出 `<mr_mem_proposal>`（Mode A，0 额外 LLM 调用）；离线或非内联写入采用自然断点大窗单次正向编译 + 100% 静态 KV 前缀缓存（Mode B，1 次调用/窗）。
5. **读出只做减法与忠实呈现，不替人裁决、不合成答案。** 冲突并列呈现原话，遗忘按需吐零原话第三人称墓碑，严禁注入编辑指导戳或提示词指令。
6. **自下而上生长，拒绝预设树与外挂正则猜语义。** 先有 `SB` 与精准原文指针，结构与拓扑从证据中涌现；严禁用硬编码意图/格式/认识论正则替代编译器显式语义判断。
7. **同源复述 ≠ 新独立证据（`Repetition != Evidence`）。** 同一来源事件的多次切分、重编或跨窗口复述不累加独立支撑；被动检索不含任何读取频次自强化计数器。
8. **物理拓扑可双轨，逻辑边界唯一。** 嵌入式 `SourceRef` 零复制模式（拓扑 A）与托管 SQLite WAL TrueSpan 服务模式（拓扑 B）共享同一条铁律：单向数据流，MR-Mem 绝不反向篡改宿主业务 SQL 或任务状态（见 [ADR-0003](ADR-0003-DUAL-DEPLOYMENT-SOURCE-AUTHORITY.md)）。

---

## 2. 双时间轴、晨昏线与 §4.1 零外露纪律

### 2.1 只有两条消息时间轴

- **`occurred_at`**：消息什么时候说的（仅取源数据真实时间戳；缺失时置 `timestamp=""` 且 `time_given=0`，**严禁以系统当前时间 `_utc_now_iso()` 伪造**）。
- **`known_at`**：系统什么时候获知并提交该记录（派生结构自有 `derived_known_at`）。
- **不设第三条时间轴**：对话内容里提及的事件时间留在原文内容里，编译器仅以消息时间为基准做一层相对时间解析（可选写入 `occurred_at_hint` 辅助双时态排序，不在 `SB.text` 中抄写具体日历日期）。

### 2.2 常态回望 vs 历史认识截点回放

| 视图模式 | 参数形式 | 时间与可见性规则 | 典型用途 |
|---|---|---|---|
| **常态回望视角** | 默认（无 `as_of`），可选 `occurred_from` / `occurred_before` | `known_at <= now`；允许利用后到信息（如两年前才知道三年前发生的事）捋顺错位事件时间线 | 线上日常对话、回顾过去事件序列 |
| **历史认识截点回放** | 显式传 `as_of` / `replay_known_at = T` | 严格截断一切 `known_at > T` 的块、边、切片与词频，并将晨昏线置于 `T` | 防未来函数评测、睡眠期历史重演 |

### 2.3 晨昏线与 §4.1 零外露铁律

- `semantic_blocks.happened` 显式记录记忆侧晨昏线状态：`past`（暗侧已发生/决定）、`open`（亮侧进行中/待定计划）、`unknown`（无法从当窗定性），配合 `governance_edges(edge_kind='settles')` 在后续事实到达时单向闭合亮侧节点。
- 写入编译期动态上下文（`ACTIVE_STEPS` / `RETRIEVED_HISTORY_CANDIDATES`）允许展示 `[open]` / `[settled]` / `[retracted]` 供编译器准确连边。
- **读出侧绝对红线（`LCE_FROZEN §4.1`）**：D4 `context_renderer.py` 交付给答题/宿主模型的 `rendered_context` 中**严禁出现** `[confirmed; before]`、`[likely; after]`、`[SUPERSEDED]`、`[CONFLICT_WITH: ...]`、`(later settled, see ...)` 等任何记忆侧编辑戳或晨昏线状态标注。

---

## 3. 生命周期与治理原语

| 治理原语 | 存储与图语义 | 检索与读出行为 |
|---|---|---|
| **`after`** | 有向事件推进边（`src` 晚于 `dst`） | D3 沿 `after`（`up`）与 `continued_by`（`down`）严格单向防倒灌展开（禁止父→兄弟子横向污染），跨会话按纯相对相关度 `>= 0.55` 放行 |
| **`updates`** | 状态单向推进（`N_new -> N_old`）；旧块仍保持 `active` 可回放 | D2/D3 无条件双向闭合强核边；当前态读出前沿新值并可按需带出旧史上下文 |
| **`retracts`** | 勘误否定（`N_new -> N_old`），与 `updates` 语义区分；严禁与 `contradicts` 共存于同一对节点 | D2/D3 纳入强核边闭合；与拒绝账本配合区分**否认推导**（`A+B ↛ E`，新证据到达可重评）与**否认结论**（`¬E`，记为新断言 `SB`） |
| **`settles`** | 后续事实闭合先前 `happened="open"` 的意图/计划 | 记忆侧闭合晨昏线；D2/D3 无条件强核闭合，D4 读出零状态戳 |
| **`contradicts`** | 同一主体未决矛盾，双方保持 `active` 双活（禁止写入 `updated_by`） | 命中任一端时无条件对称拉起对偶块；D4 将可见连通分量（`>= 2` 块）归入一等 `[CONFLICT]` 对账容器按时间序并列双方原话，不重复落入 `[HISTORY]` |
| **`forgets`** | 目标块置 `archived`，源切片及紧邻确认回声物理封存（`is_sealed=1`）；支持 `"SELF"` 自遗忘与同会话紧邻前驱隔离 | 常态检索、原文兜底与时间窗均不可回流 `is_sealed=1` 原话；共置兄弟切片在读出副本中做局部 `[REDACTED]` 遮罩；**多属性 `standing` 块命中窄遗忘时走外科防连坐保护**（保留活跃态并在读出副本局部遮罩被忘子项）；仅当封存前预排位 `pre_seal_hits` 命中时在 `[FORGET]` 输出零原话第三人称墓碑 |
| **`standing`** | 写入期静态标记的长期约束、偏好与背景（无读计数自强化） | D3 去正则原生分离：查询唤醒的 `standing` 带句干与原话，其余活跃未取代 `standing` 最多提供 `12` 条紧凑单行句干（`spans=[]`），排在 D4 `[STANDING]` 节且不挤占 `[HISTORY]` 名额 |

---

## 4. 立体结构模型（热路径 vs 离线睡眠期）

```text
热路径（在线写入 & 毫秒级被动检索，0 侧车加载）
  原始消息 ──segmenter.py──▶ 确定性 Span (M<k>.<p>, source_kind, time_given)
     │  Mode A (<mr_mem_proposal>, 0 LLM) 或 Mode B (正向自然断点窗, 1 LLM/窗)
     ▼
  Append-Only SB (semantic_blocks) ◀──1:1 双向外键 (sb_span_bindings)──▶ Span
     │  governance_edges (after / updates / retracts / settles / contradicts / forgets)
     ▼
  D2 弹性检索 (retrieval.py) ─▶ D3 无状态读出 (readout.py) ─▶ D4 规范渲染 (context_renderer.py)

离线 / 睡眠期（sleep / sleep_prepare+commit / export_timeline，懒加载）
  活跃 SB 图 ──▶ Stretch 4-slot 卡片 (stretch.py) ──▶ Surface-2 跨域同构 (SURFACE2_ANALOGY)
            ──▶ 跨会话桥接 (CROSS_SESSION_BRIDGE) ──▶ 自下而上 ProjectTree (project_tree.py)
            ──▶ 4 道硬筛 + 原子 H1 闭锁主动灵感 (inspiration_trigger.py)
```

- **三类面（`Surface 1/2/3`）的分工**：
  - `Surface-1`：同域并行逻辑线（由 `Line` 与自下而上 `ProjectTree` 呈现）；
  - `Surface-2`：不同领域的相同底层逻辑结构（由睡眠期 `Stretch` 四槽卡片 `expectation / rupture / diagnosis / operator` 与 `SURFACE2_ANALOGY` 发现，严禁污染在线 RAG 热路径，也不合并跨项目 `ProjectTree`）；
  - `Surface-3`：同域同类独立复现事件（保留受控 `sb_facets` 与睡眠期 `SURFACE3_RECURRENCE_UPGRADE` 席位；严禁向被动 `search()` 强灌无标签几何聚团噪音）。
- **`LCE_FROZEN §2` 三处 `【待确认】` 席位**：现行向量化 `ProjectTree` 与离线 `Stage-D` 仅属当前工程近似层；真正的语义结构化高维空间表示仍保留为后续研究席位，未提前结案。

---

## 5. 双轨编译契约与四维正交读出流水线（D1–D4）

### 5.1 D1 写入与双轨编译

1. **Mode A（宿主内联快路径，`body_proposal.py`）**：宿主 `Body` 回复当轮顺带输出 `<mr_mem_proposal>`，经 `contract.py` 校验与 `admit_or_fallback` 同步提交，快路径 `0` 额外编译 LLM 调用；格式异常或缺失时无缝回落 Mode B。
2. **Mode B（正向不可变 JSON 窗口契约，`contract.py` + `compiler_backends.py`）**：
   - **纯正向 JSON 输出**：彻底废除逐切片 `ANALYSIS` 账本与 `OPEN_FRONTIER` 原位 `extend`；模型直接输出 `{"blocks": [...], "carry_from": null | "M<k>"}`，支持消息/区间指针（`M1`、`M2.2`、`M3.1-M3.4`、`M4-M6`）与完整治理字段（`standing / happened / facets / after / updates / settles / retracts / forgets / contradicts / occurred_at_hint`）；
   - **100% 静态 KV 前缀不变量**：`STATIC_SYSTEM_PREFIX_END` 之前严格字节恒等，所有动态字段（`REFERENCE_KNOWN_AT`、同会话日期继承、全窗+稀缺词唤醒的 `RETRIEVED_HISTORY_CANDIDATES`、`WINDOW_SPANS`）一律置于尾部；
   - **自然断点与留尾**：冷启动以 **Session-Native**（绝不跨会话混窗）为默认边界，流式长会话在软硬水位处通过 `carry_from: "M<k>"` 将未说完尾轮留至下一窗，或经 `defer_compile.py` `< 50 ms` 落盘未编热尾 WAL 并由真实编译器后端（`agy_sub` / `gemini_batch` / 无状态 API，严禁以 `deterministic` 截断作正常入库终态）异步结算。
   - **非破坏性重试与轻护栏**：已彻底删除 `sanitize_sb_text_numbers` 等破坏性洗词正则；保留 `contract.py` 19 条结构指针/格式/防漏忘护栏正则。

### 5.2 D2 弹性检索（`retrieval.py`）

- **人主助手从属掩码**：`admitted_span_mask`、`primary_sp_mask` 与 `bound_user_sidxs_per_sb` 严格排除 `role == "assistant"`；每个活跃 `SB` 维护独立的 `subordinate_asst_sidxs_per_sb`（统一覆盖已绑助手片、同轮兄弟片及未被他块占用的紧邻 `m+1` 助手回复片）。
- **弹性 Top-12 多锚点（无魔法阈值汤）**：在白化 `Null-Z` 与去高频词 `SaturatedBM25` 融合排序上，使用单一零信号底线与三条件原生弹性扩锚——**`cond_a`**（纯语义相对峰比）、**`cond_b`**（全库稀缺/数字词覆盖，突破 Top-K 池盲区）、**`cond_c`**（直接强核边 `updates / settles / retracts / contradicts` 连通）；同时零额外编码输出 `pre_seal_data`（门控按需 `[FORGET]` 墓碑）与 `broad_multi_session`（纯数学跨会话色散遥测）。
- **解耦可选决策旁路（`decision_filter.py`）**：D2 层只负责高质量弹性召回与排序，不充当零 LLM 拒答分类器；跨查询真假拒答与候选裁剪由可选 `GeminiDecisionFilter`（`MR_MEM_TRUESPAN_DECISION_MODE=off|uncertain|always`，默认 `off`）独立承担。

### 5.3 D3 无状态读出与 D4 规范渲染（`readout.py` + `context_renderer.py`）

1. **有向防倒灌闭包**：`updates / updated_by / contradicts / contradicted_by / settles / settled_by / retracts / retracted_by` 无条件闭合；`after`（`up`）与 `continued_by`（`down`）严格单向防横向倒灌，跨会话按纯相对相关度放行。
2. **1:1 用户原话 + 从属助手精准挂载**：命中 `SB` 完整解引用其绑定用户切片；从属助手切片（无论是否已绑）统一按全库相关度排名前 `30` 且 `> 0` 挂至多 `2` 段并嵌套于所属 `SB` 下。
3. **无正则跨会话脉络骨架**：仅当 `broad_multi_session` 成立时按会话轮询补充未覆盖活跃 `SB` 的单行 `context_only=True` 句干（`raw_deref=False`），自然承接全局总结与事件排序查询，零意图正则、零在线侧车加载。
4. **D4 规范节序（`context_renderer.py`，0 内部导入）**：
   `[FORGET] → [STANDING] → [CONFLICT] → [HISTORY] → [HOT_TAIL]`
   默认采用 `NATIVE_UNBOUNDED_OPTIONS`（无武断硬字符截断，可选宿主显式传上限），严守 §4.1 零内部编辑戳与 `time_given=0` 零伪造时间戳。

---

## 6. 现行主干代码模块映射（`src/mr_mem_aml/truespan/`，26 模块）

| 维度 | 核心模块 | 职责与边界约束 |
|---|---|---|
| **L1 规范图底座** | `store.py`, `segmenter.py`, `storage_sqlite.py` | 零 `numpy` 内存图（`StoredSB` 含 `happened/settles/retracts`）、确定性切片（`time_given`）、11 张被动核心 SQLite WAL 表与 5 项 `verify_integrity()` SQL 自检 |
| **D1 写入与编译** | `contract.py`, `body_proposal.py`, `compiler_backends.py`, `runtime_modes.py`, `defer_compile.py` | 19 条结构正则、Forward Immutable JSON 契约、Mode A 内联提案、`agy_sub / gemini_batch` 双轨后端、全窗+稀缺词历史唤醒、`"SELF"` 遗忘消解、同会话日期继承、热尾 WAL |
| **D2 检索** | `retrieval.py`, `session_search.py` | 人主 `admitted_span_mask`、白化 `Null-Z` + `SaturatedBM25`、弹性 `cond_a/b/c`、`pre_seal_data`、`broad_multi_session`、零 LLM 原始会话全文搜索 |
| **D3 读出与脱敏** | `readout.py`, `colocated_redaction.py`, `decision_filter.py` | 纯无状态读出、有向防倒灌闭包、从属助手 `<= 2` 挂载、去正则 `standing`、外科多属性防连坐、`pre_seal_hits` 按需墓碑、可选校准决策旁路 |
| **D4 渲染与服务门面** | `context_renderer.py`, `service.py`, `engine.py`, `security.py`, `tenant_pool.py`, `purge.py` | 0 内部导入 D4 渲染器、三锁并发门面（0 顶层 `tenant_pool` 导入、`overview_mode="off"` 被动默认）、入站密钥拒收与出站脱敏、`per_user` 物理分库、6 层物理清零 |
| **D5/D6 离线睡眠侧车（被动 0 加载）** | `sidecar_coordinator.py`, `stretch.py`, `project_tree.py`, `inspiration_trigger.py`, `sleep_protocol.py`, `bitemporal_a4r.py` | 纯分布门控的 opt-in `overview_mode="auto"`、`/v1/memory/export_timeline`、睡眠期 `Stretch`/`StretchLinks`（`Surface-2`）、向量化 `ProjectTree`、主动灵感 `H1–H4` 与拉取/提交睡眠协议 |

> 嵌入式拓扑 A 零依赖内核位于 `src/mr_mem/`（`contracts/`、`memory/`、`integrations/`、`lce/`、`client.py`、`mcp_server.py`），绝不反向导入 `mr_mem_aml`。

---

## 7. 经典反模式速查表（每一条都实测踩过坑）

| 反模式（严禁重犯） | 实测后果与血泪教训 | 现行正确机制 |
|---|---|---|
| **把 `v4.1.1` 表结构当不可演进圣旨，在外部私建数十张 Sidecar 碎表** | 曾制造 `+35K` 行胶水代码与 27 张外挂表，拖垮维护与隔离 | 严格受控于 18 个 `CREATE TABLE` 棘轮（11 核心 + 7 懒加载），必要语义字段以幂等 `ALTER TABLE` 原生入主表 |
| **用硬编码正则猜意图 / 格式 / 认识论（如 `MACRO_OVERVIEW_QUERY_RE`、`_STANDING_FORMAT_DIRECTIVE_RE`、58 维离散正则帧）** | 换个措辞即失效，且把正常业务查询误路由到慢侧车 | 由编译器在上下文中显式输出结构字段；检索/读出用纯数学分布特征（`broad_multi_session`、句干/原话分离） |
| **事后正则洗掉 SB 数字（`sanitize_sb_text_numbers`）或在读出层砍掉关联原文（`raw_of_sb="hits"`）** | 把版本号/状态码改写成占位套话，并把邻居 SB 砍成无细节空壳 | 专名锚点照写不误、非破坏性重试；核心/沿线命中块按 1:1 绑定展开用户原话 |
| **让助手切片进入主用户池，或无条件倾倒全部已绑助手长文** | 助手长文把用户事实挤出检索池，或令单题读出暴涨至 `131k` 字 | 严格人主助手从属：`admitted_span_mask` 排除助手，命中 SB 下按全库相关性挂 `<= 2` 段助手切片 |
| **把零 LLM 单尖峰 `Null-Z` 当硬拒答分类器（堆砌 15 道绝对 Z 阈值）** | 单主题长库背景中位数抬高导致真信号被减掉，大面积域内误拒答 | D2 走单一零信号底线 + 弹性三条件扩锚；OOD 拒答交给可选 `GeminiDecisionFilter` |
| **原位 `extend` 改写旧 `SB` 或把缺失时间戳伪造成 `_utc_now_iso()`** | 破坏双时间轴历史回放与事件排序真实性 | `SB` 严格 Append-Only 新建连边；缺时间消息写 `timestamp=""` 且 `time_given=0` |
| **在 `forgets` 时整块归档多属性 `standing` 人设卡** | 忘掉 1 项偏好导致整张长期背景归零 | 窄遗忘命中多属性 `standing` 时保留活跃并在读出副本局部遮罩被忘子项，严守零泄漏 |
| **在 `src/` 字符串字面量硬编码评测集停用词或实体名** | 虚假刷高单集分数、污染泛化能力 | `scripts/check_anti_entropy_ratchet.py` 自动扫描阻断 |
| **在读出正文拼接 `[confirmed; before]`、`[SUPERSEDED]` 等内部状态戳** | 违反 `LCE_FROZEN §4.1` 并诱导答题模型误判 | 晨昏线与治理戳仅限记忆侧使用，D4 仅呈现时间序原话与结构化节头 |
| **把 `Stretch` 当同步在线 RAG 必需层，或把 `deterministic` 截断当 `defer_compile` 正常终态** | 拖慢线上延迟、丢弃所有状态治理边 | `Stretch` 归位离线/睡眠 `Surface-2`；`defer_compile` 热尾必须经真实编译器结算 |
