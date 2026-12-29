# MR-Mem Gen-2（TrueSpan `v0.4.6+` / `14e98d9`）生产配置与运行参数规范

- **文档版本**：`v4.1+`（2026-12-29 对齐 `14e98d9` 正交解耦与 `P0–P5.1` 原生机制校准）
- **适用内核**：`src/mr_mem_aml/truespan/`（26 模块正交架构：`store / segmenter / storage_sqlite / contract / body_proposal / compiler_backends / runtime_modes / defer_compile / retrieval / readout / colocated_redaction / decision_filter / context_renderer / service / session_search / security / tenant_pool / purge` + 懒加载 D5/D6 侧车）
- **权威架构依据**：[LCE_FROZEN.md](LCE_FROZEN.md)、[LCE_DESIGN.md](LCE_DESIGN.md)（v9）、[ADR-0003](ADR-0003-DUAL-DEPLOYMENT-SOURCE-AUTHORITY.md)、[STORAGE_SCHEMA_AND_MIGRATION_V41.md](STORAGE_SCHEMA_AND_MIGRATION_V41.md)

---

## 一、编译偏好路由与来源分流契约（CompileProfile & `source_kind`）

### 1.1 四级确定性解析顺序

`resolve_scope_compile_profile` 按以下优先级短路解析每次写入的有效编译偏好：

1. **单次请求显式覆写（`request_override`）**：MCP `memory_add(compile_profile=...)` 或 HTTP Header `X-MRMem-Compile-Profile`（别名：`work / build / coding / writing → work`；`companion / chat / life / personal → companion`；`legacy / aml → legacy`）。
2. **多租户/作用域映射表（`MR_MEM_SCOPE_PROFILES_JSON`）**：精确匹配优先，其次 `*` 前缀通配（如 `{"work:*": "work", "agent:coder:*": "work", "personal:*": "companion"}`）。
3. **实例级默认配置（`MR_MEM_COMPILE_PROFILE`）**：全库默认值（推荐生产服务显式设为 `companion` 或 `work`）。
4. **场景回退（`scene_fallback`）**：未配置时仅在 `scene == "work"` 进入 `work`，其余回退 `legacy` 兼容。

### 1.2 三档编译偏好与 Forward Immutable SB 策略

现行契约彻底废除了旧版 `ANALYSIS -> JSON` 逐切片账本、`OPEN_FRONTIER` 原位 `extend`、`16` 片人为硬上限、`close_orphan_assistant_evidence` 与破坏性数字洗词 `sanitize_sb_text_numbers`：

| 策略维度 | `legacy`（兼容回放） | `companion`（日常与个人对话） | `work`（研发构建与长文工作） |
| :--- | :--- | :--- | :--- |
| 输出格式 | 正向 JSON `{"blocks": [...], "carry_from": null \| "M<k>"}` | 同左（支持单点与区间指针 `M1`, `M2.2`, `M3.1-M3.4`, `M4-M6`） | 同左 |
| `SB` 不可变性 | Append-Only（`op="new"`），跨窗推进新建块连边 | Append-Only，保留完整历史供双时间轴回放 | Append-Only，禁止原位覆写旧块 |
| 专名与数字边界 | 度量数字/代码留原文；专名/版本/状态码照写，零破坏性改写 | 同左，忠实保留个人偏好与健康/生活背景锚点 | 同左，完整保留模块名、表名、版本号、错误码锚点 |
| 裸续写与工具日志 | 标准用户覆盖率核验 | 区分 `user_authored` 与 `pasted_external` | 豁免纯 `tool_log` 与裸“继续”确认轮用户覆盖率 |
| 记忆侧晨昏线 | 支持 `happened`（`past \| open \| unknown`）与 `settles` / `retracts` | 同左（D4 读出严格零外露，§4.1） | 同左（D4 读出严格零外露，§4.1） |

### 1.3 输入切片来源与真实时间标志（`Span.source_kind` & `time_given`）

前置确定性切分器 `segmenter.py` 为每个 `Span` 标注 `source_kind` 与 `time_given`：

- **`user_authored`**：用户本人撰写内容，允许触发 `updates`、`retracts`、`settles` 与 `forgets`。
- **`pasted_external`**：外部转贴/长引用（`>= 3` 行 `>` 引用或显式外部头），**禁止单独触发 `updates`**（无用户本人确认时降级为 `after`）。
- **`tool_log`**：终端堆栈/结构化日志，不计入用户覆盖率分母，禁止单独覆盖主状态。
- **`longform_essay`**：显式 `doc_mode="longform_essay"` 或多章节长手稿，按论点切为有序 `SB` 序列。
- **`time_given`（零时间戳伪造）**：`service.py` 严禁在源消息缺时间戳时用 `_utc_now_iso()` 冒充；缺时间消息落盘 `timestamp=""` 且 `time_given=0`，同会话后续窗口在编译期自动继承该会话第 0 轮真实日期作为 `reference_timestamp`（仅当该会话存在真实日期时）。

---

## 二、Forward Immutable JSON 编译契约、KV 前缀缓存与双轨后端

### 2.1 `## Required JSON Output Schema` 与 KV 静态前缀不变量

`contract.py` 维护 `19` 条结构指针/格式/防漏忘正则（无语义洗词正则），严格用 `STATIC_SYSTEM_PREFIX_END`（`<!-- STATIC_SYSTEM_PREFIX_END -->`）隔离静态规则前缀与尾部动态上下文：

```json
{
  "blocks": [
    {
      "id": "B1",
      "spans": ["M1", "M2.2"],
      "text": "...",
      "standing": false,
      "happened": "past",
      "facets": [],
      "after": [],
      "updates": [],
      "settles": [],
      "retracts": [],
      "forgets": [],
      "contradicts": [],
      "occurred_at_hint": null
    }
  ],
  "carry_from": null
}
```

- **动态尾部区顺序**（置于 `STATIC_SYSTEM_PREFIX_END` 之后，保证静态前缀 100% 字节恒等）：`REFERENCE_KNOWN_AT` → `EXISTING_CANONICAL_FACETS` → `RETRIEVED_HISTORY_CANDIDATES` / `ACTIVE_STEPS`（全窗用户切片 + 稀缺词 IDF 历史唤醒，不截断前 6 句；带记忆侧 `[open]/[settled]/[retracted]` 提示）→ `WINDOW_SPANS`。
- **自然断点与留尾**：冷启动默认按 **Session-Native**（绝不跨会话混窗）编译，流式大窗可通过 `"carry_from": "M<k>"` 将末尾未说完轮次无损带入下一窗；批处理模式下 `"carry_from": null`。
- **遗忘自指消解**：`forgets: ["SELF"]` 在写入期（`runtime_modes.py`）与读出 Tier-3（`readout.py`）协同消解并封存同会话紧邻前驱，防止自撤回指令泄露前句原话。

### 2.2 Mode A（宿主内联）vs. Mode B（托管编译）与 `defer_compile` 热尾 WAL

| 模式 | 路径与模块 | 延迟与成本 | 适用场景 |
| :--- | :--- | :--- | :--- |
| **Mode A（宿主内联）** | 宿主 `Body` 当轮回复顺带输出 `<mr_mem_proposal>` → `body_proposal.py` 确定性校验入库 | **0 额外编译 LLM 调用**，同步结算 | 已运行在线推理模型的 Agent 宿主（如 Mind-Runtime、WorkBench） |
| **Mode B（托管正向编译）** | `contract.py` + `compiler_backends.py` | 每自然断点窗 **1 次编译调用** | 独立 MCP / HTTP 侧车、历史语料冷启动导入、Mode A 降级回退 |
| **两段式热尾落盘（`defer_compile=true`）** | `defer_compile.py` → `< 50 ms` 落盘 `spans` WAL，立即对 `[HOT_TAIL]` 与 `session_search` 可见；由 `drain_deferred_compile()` 或后台编译结算 | 写入 `< 50 ms` 零超时 | 上下文折叠前 `compact-flush`、高并发流式写入 |

> **关键约束**：`drain_deferred_compile(..., allow_deterministic_fallback=False)` 默认禁止用机械截断作为正常编译终态；生产环境 `MR_MEM_TRUESPAN_ADD_FALLBACK_MODE` 支持 `pending`（推荐，等待真实编译器结算）、`online_llm` 或 `deterministic`（仅限零 LLM 离线测试）。

### 2.3 双轨与无状态编译器后端（`compiler_backends.py`）

通过 `MR_MEM_TRUESPAN_COMPILER_PROVIDER` 选择编译后端（编译器建议锁定低思考开销档位 `MR_MEM_TRUESPAN_THINKING_LEVEL=low`，防止思考 Token 放大吃光输出预算）：

| 后端标识 | 对应实现类 | 核心环境变量 | 特点 |
| :--- | :--- | :--- | :--- |
| `agy_sub` | `AgySubscriptionCompilerBackend` | `MR_MEM_TRUESPAN_AGY_BIN`, `MR_MEM_TRUESPAN_AGY_MAX_WORKERS`, `MR_MEM_TRUESPAN_AGY_MAX_TURNS`, `MR_MEM_TRUESPAN_AGY_WORK_DIR` | 订阅轨并发工作槽，复用静态前缀缓存，适合大库低现金成本编译 |
| `gemini_batch` | `GeminiBatchCompilerBackend` | `MR_MEM_TRUESPAN_COMPILER_API_KEY_ENV`, `MR_MEM_TRUESPAN_COMPILER_MODEL`, `MR_MEM_TRUESPAN_BATCH_SIZE`, `MR_MEM_TRUESPAN_BATCH_POLL_SEC`, `MR_MEM_TRUESPAN_BATCH_TIMEOUT_SEC`, `MR_MEM_TRUESPAN_GEMINI_CACHED_CONTENT` | Gemini 异步 Batch API 批处理，适合大规模冷启动离线建库 |
| `openai_compat` / `gemini` | `StatelessAPICompilerBackend` | `MR_MEM_TRUESPAN_COMPILER_URL`, `MR_MEM_TRUESPAN_COMPILER_MODEL`, `MR_MEM_TRUESPAN_COMPILER_API_KEY_ENV`, `MR_MEM_TRUESPAN_COMPILER_TIMEOUT`, `MR_MEM_TRUESPAN_COMPILER_MAX_RETRIES`, `MR_MEM_TRUESPAN_PROXY_URL` | 同步无状态单窗编译，支持任意 OpenAI 兼容或 Gemini 接口 |

---

## 三、D2 弹性检索、D3 无状态读出与 D4 规范渲染参数

### 3.1 D2 检索与 D3 读出机制（无魔法阈值汤、零意图正则）

- **人主助手从属（`retrieval.py` + `readout.py`）**：`admitted_span_mask` 与 `bound_user_sidxs_per_sb` 严格排除 `role == "assistant"`；所有从属助手切片（已绑 + 同轮兄弟 + 未被占用的 `m+1` 回复）统一进入 `subordinate_asst_sidxs_per_sb`，在选中 `SB` 下按全库相关性排名前 `30` 且 `> 0` 挂至多 `2` 段。
- **弹性 Top-12 多锚点（`retrieval.py`）**：
  - `cond_a`：纯语义相对峰比扩锚（并带跨会话未覆盖保护）；
  - `cond_b`：基于 `SaturatedBM25` 倒排交集的全库稀缺/数字词覆盖（消除 Top-K 池外多事件盲区）；
  - `cond_c`：强核治理边（`updates / settles / retracts / contradicts`）直接连通扩锚；
  - 同步输出 `pre_seal_data`（零额外编码驱动 `[FORGET]` 按需墓碑）与 `broad_multi_session`（纯数学跨会话色散遥测）。
- **有向防倒灌图闭包与无正则脉络骨架（`readout.py`）**：
  - `updates/updated_by`、`contradicts/contradicted_by`、`settles/settled_by`、`retracts/retracted_by` 100% 无条件闭合；
  - `after`（`up`）与 `continued_by`（`down`）严格单向（零父→兄弟子倒灌），跨会话按纯相对相关度放行；
  - 仅在 `broad_multi_session` 成立时按会话轮询补充未覆盖活跃 `SB` 的单行 `context_only=True` 句干（`raw_deref=False`，零原文倾倒），原生承接全局总结与事件排序查询。
- **去正则 `standing` 通道**：已彻底删除 `_STANDING_FORMAT_DIRECTIVE_RE`；查询唤醒的 `standing` 呈现句干+原话，其余活跃未取代 `standing` 最多挂 `12` 条单行紧凑句干（`spans=[]`）；可通过 `allow_tier_c_standing=false` 或 `include_standing=false` 关闭。
- **D4 规范节序（`context_renderer.py`，0 内部导入）**：
  `[FORGET] -> [STANDING] -> [CONFLICT] -> [HISTORY] -> [HOT_TAIL]`
  默认使用 `NATIVE_UNBOUNDED_OPTIONS`（无武断硬字数截断，可选宿主传 `host_max_item_chars` / `host_max_total_chars`），严守 `LCE_FROZEN §4.1` 零正文状态戳。

### 3.2 `POST /v1/memory/search` 常用请求参数与默认值

| 参数 | 默认值 | 行为说明 |
| :--- | :--- | :--- |
| `preset` | `"v4.1_interactive"` | 可选 `"v4.1_interactive"` 或 `"v4.1_benchmark"`（`stage_d_z` 默认 `None`） |
| `overview_mode` | **`"off"`** | 被动检索默认零侧车加载；显式传 `"auto"` 时改由 D2/D3 纯分布色散门控（已删除 `MACRO_OVERVIEW_QUERY_RE`）；`"always"` 强制懒加载宏观视图（上限 `overview_max_chars=12000`） |
| `include_spans` | `true` | 是否下发绑定原话切片；`read_tier="abstract_only"` 或 `disallow_raw_spans=true` 时强制 `false` |
| `include_standing` / `standing_max_chars` | `true` / `1800` | 控制 `[STANDING]` 槽位输出及预算上限（`0..8000`） |
| `as_of` / `occurred_before` | `None` | `occurred_before` 用于常态回望区间过滤；`as_of`（历史认识截点）严格截断 `known_at > as_of` 的块、边与统计量 |
| `time_from` / `time_to` / `include_noop` / `filter_session_id` / `max_window_spans` | `None / None / false / None / 200` | 传入任一时间端点即切换 `retrieval_mode="time_window"`，允许 `query=""` 直读未封存区间原话；`include_noop=true` 仅在时间窗模式合法，`is_sealed=1` 绝对不可见 |

### 3.3 零 LLM 原始会话检索、离线睡眠协议与时间线导出

| 端点 / MCP 工具 | 作用与核心配置 |
| :--- | :--- |
| `POST /v1/memory/session_search` / `memory_session_search` | 零 LLM 逐字、混合或正则检索未封存原始切片并带前后上下文轮次；对 `is_sealed=1` 与 `abstract_only` 强制 fail-closed |
| `POST /v1/memory/sleep` & `/v1/memory/sleep/{prepare,commit}` / `memory_sleep` | 离线/睡眠整合、5 项 SQL 完整性自检、派生 `Stretch` 4 槽卡片（`Surface-2` 跨域同构）、`StretchLink`、`ProjectTree` 与 `Inspiration`；支持 Agent 主动拉取脱敏任务包并经服务端严格校验提交 |
| `POST /v1/memory/export_timeline` | 零 LLM、无 12,000 字截断的只读结构化导出，按 `sb_ids` / `tree_id` / 时间窗 / `as_of` 返回 `blocks`、脱敏 `spans`（`abstract_only` 置空）、`stretches`、`stretch_links` 与 `project_trees` |
| `POST /v1/memory/purge` / `memory_purge`（opt-in） | 不可逆 6 层物理级联删除与 SQLite/WAL 字节清零，支持 `session_id` / `msg_ids` / `span_ids` |

---

## 四、可选决策旁路（`decision_filter.py`）、编码器与安全熔断

### 4.1 校准 OOD 决策旁路（`GeminiDecisionFilter`）

- **默认关闭**：`MR_MEM_TRUESPAN_DECISION_MODE=off`（100% 本地零外发）。
- **按需启用**：支持 `uncertain`（高置信直接本地放行，`MR_MEM_TRUESPAN_DECISION_UNCERTAIN_MAX_Z=6.5`）或 `always`（全量经 `gemini-decision-1` 零输出模型做 OOD 拒答与候选相关性裁剪）。
- 关键环境变量：`MR_MEM_TRUESPAN_DECISION_MODEL`、`MR_MEM_TRUESPAN_DECISION_URL`、`MR_MEM_TRUESPAN_DECISION_API_KEY`、`MR_MEM_TRUESPAN_DECISION_ABSTAIN_THRESHOLD`、`MR_MEM_TRUESPAN_DECISION_PRUNE_THRESHOLD`、`MR_MEM_TRUESPAN_DECISION_TIMEOUT`、`MR_MEM_TRUESPAN_DECISION_TRUST_ZONE`。
- 确认拒答（`abstained=True`）时清空 `[STANDING]`、`[CONFLICT]`、`[HISTORY]` 等非墓碑内容，仅保留命中的按需 `[FORGET]` 墓碑。

### 4.2 向量编码器与语种边界

- 默认本地编码器：`BAAI/bge-small-zh-v1.5`（512 维 ONNX，`HF_HUB_OFFLINE=1` 全本地零外发，长文本 `max_length=512, stride=256` 无截断滑窗池化），面向中文及中英混排语料。
- 纯英文或多语种库切换编码器（如 `BAAI/bge-m3` 或 `BAAI/bge-small-en-v1.5`）时，必须单库单编码器运行离线重算，严禁混算余弦：
  ```bash
  python scripts/reembed_truespan_sqlite.py \
    --sqlite /var/lib/mrmem/truespan_v41.sqlite \
    --out /var/lib/mrmem/truespan_v41_reembed.sqlite \
    --encoder bge_onnx \
    --model-path /models/bge-m3-onnx \
    --encoder-id BAAI/bge-m3 \
    --max-length 512 --stride 256 --batch-size 512
  ```

### 4.3 隐私安全边界与付费云端 API 熔断锁（`scripts/_paid_api_guard.py`）

1. **四道运行时安全闸（`security.py` / `tenant_pool.py` / `purge.py`）**：
   - 入站凭据扫描（`reject_on_secret=True` 时 HTTP 400 零落盘拒收）与出站脱敏（`MR_MEM_TRUESPAN_SCRUB_EGRESS=true`、`MR_MEM_TRUESPAN_REDACT_PII`）；
   - `MR_MEM_SCOPE_MODE=per_user` 物理分库与独立白化基线；
   - `AuditLedger` 零明文 SHA-256 哈希链审计；
   - 云端发送私密对话时必须绑定零留存计费通道（`MR_MEM_COMPILER_TRUST_ZONE` / `MR_MEM_TRUESPAN_DECISION_TRUST_ZONE`）。
2. **评测/脚本付费 API 硬熔断（`scripts/_paid_api_guard.py`）**：
   - 同步付费云端评测脚本**默认硬锁关闭**，防止自动化代理误触发高额账单；
   - 仅当仓库所有者在本地环境显式解锁并设置正数美元累计预算上限（USD cap）后才允许发包，程序实时根据响应 `usageMetadata` 核算累计费用，达到预算上限立即硬中断；报错信息严禁泄露解锁变量名。

---

## 五、容器常用环境变量模板与开发禁区

### 5.1 推荐环境变量模板（TrueSpan 生产侧车）

```bash
MR_MEM_ENGINE_MODE="truespan_v41"
MR_MEM_SQLITE_PATH="/var/lib/mrmem/truespan_v41.sqlite"
MR_MEM_SCOPE_MODE="per_user"
MR_MEM_COMPILE_PROFILE="companion"              # 可选 companion / work / legacy
MR_MEM_SCOPE_PROFILES_JSON='{"work:*":"work","personal:*":"companion"}'
MR_MEM_TRUESPAN_DECISION_MODE="off"             # 可选 off / uncertain / always
MR_MEM_TRUESPAN_ADD_FALLBACK_MODE="pending"     # 严禁在生产以 deterministic 冒充终态
MR_MEM_TRUESPAN_SCRUB_EGRESS="true"
HF_HUB_OFFLINE="1"
MRMEM_AML_TOKEN="<strong-random-token>"
```

### 5.2 五条严禁触碰的工程禁区

1. **严禁破坏 `STATIC_SYSTEM_PREFIX_END` 静态前缀恒等性**：任何动态信息必须放在静态前缀尾部，否则 KV 缓存命中率归零。
2. **严禁放行助手切片进入主用户检索池（`admitted_span_mask`）或无条件倾倒全部已绑助手长文**。
3. **严禁在被动 `add()` / `search()` 热路径加载 D5/D6 离线侧车，或私建第 19 张 SQLite 表**（受 `scripts/check_anti_entropy_ratchet.py` 硬拦截）。
4. **严禁新增意图/总结/格式/认识论硬正则，或在 `src/` 中写入评测集领域词/停用词**。
5. **严禁伪造缺失时间戳（`time_given=0`）、原位改写已落盘 `SB`、或向 D4 读出正文拼接 §4.1 记忆侧内部状态戳**。
