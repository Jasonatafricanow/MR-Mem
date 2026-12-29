# 配置说明：每项开不开、效果、成本

> **历史归档（仅对应 Gen-1 冻结参考）**：本文记录的是第一代 AML 管线（冻结分支 `feat/aml-20261013` 与 `v0.1.0-gen1`）的配置与实测账本，予以原样留存。现行主线 Gen-2 TrueSpan 生产配置请参见 [CONFIG_GUIDE_V41.md](CONFIG_GUIDE_V41.md)。

这份说明讲 `mr_mem_aml` 的每个配置项：建不建议开、实测效果、成本，以及数字的出处。

**开发基线**是 `deploy/runtime.server.json`，内容与 `examples/runtime.aml-lce.json`、`examples/runtime.personal-local.json` 的 `line_read` 预设一致（12-09 第一代封板起统一默认启用 `"profile": "elastic"`，并显式保留 `"told_finds": false` 与 `"readout_tokens": 110000`，开箱即对应 `Arm 10b = 63.02 / 70.47`）。代码里的默认值和这份基线不完全一样，下文的"基线"一栏指配置文件（含 `elastic` 预设展开后）的取值。

**怎么看这些数字：**
- 同一份读出答两遍，分数可以差 3 分，几十道题的小集合上差 5–10 分也常见。所以每组都答两遍取平均；平均差在 3 分以内，算没有差别。
- 出处写成"待办 x.y"的，指 `mrmem-eval/local/LCE_OPEN_ITEMS.md` 里的那一行；写日期的，指同一文件或 `docs/LCE_DESIGN.md` 里当天的记录。
- 编译只有一条路径（冻结定义 §2，11-07 清理），读出的投影也只有一种（relay，11-07 清理）：每个窗口两次模型调用，第一步写 SB，段层切段并写摘要。以前的 flat 引擎、`lines`/`points`/`entries` 放置方式、`slim4` 第一步、`steps` 第二层都已从代码中删除，需要时在 git 历史里找。

## 1. 编译（写入侧）

| 配置项 | 基线 | 建议 | 实测效果 | 成本 |
|---|---|---|---|---|
| `compiler` | qwenplan 的 `deepseek-v4.1-flash-1017`，关思考 | 用它 | 10-31 编译模型对比（BEAM 100K 一段历史 200 条消息、20 题）：端到端 60.8，qwen3.8-flash 55.3；第一步读不出 JSON 的次数 1/13 对 9/21 | 编译 1215 秒、49 次调用、输入 46.3 万 token（qwen3.8-flash 2209 秒、57 次、64.1 万） |
| `scene` | `chat` | 评测用 `chat`；`work` 留给 MR 的 Agent 工作场景 | `chat`：按在聊的那件事切 SB（冻结 §1）。`work`：Agent 汇报 → 人的反馈或决策，是 10-24 的提示词，**没有按冻结定义更新，也没有测过** | 一样 |
| `compile_window.soft` / `hard` / `measure` | 40000 / 80000 / `chars` | 照基线 | 窗口在 soft 之后的第一个自然断点收口，最迟到 hard。模型可以停在 SB 收口处，没编完的尾巴进下一窗（设计稿 4.7） | 窗口越大，固定提示的占比越低 |
| `compile_window.max_messages` | 200 | 开 | 11-01：一窗 500 条短消息时，第一步输出三次超过 16000 token，只留下了原文；设上限后不再发生 | 无 |
| `compile_window.max_chars_per_user` | 1000 万 | 按预算定 | 一个用户超过这个量后只存原文，可以像 P1 那样检索。BEAM 10M 这类历史约占文本赛道三分之一的 token，只占约 3% 的题 | 防止少数长历史吃掉预算 |
| `compile_window.gap_minutes` | 120（代码默认） | 照默认 | 停顿超过这个时长算断点 | 无 |
| `compile_window.count_read` | 关 | **不开** | 11-01 BEAM 100K：窗口 34 → 11 个，输入 −33%，输出 −28%；但段切得更粗（81 → 52），两遍都是 50.9 → 46.5 | 省钱但掉分 |
| `compile_input.assistant_head` | 600 | 开 | 助手每条消息只读开头和结尾共 600 字符，代码块只读前 200 字符；检索和读出仍用全文。BEAM 100K 两遍 50.1 → 50.9（不掉分） | 输入 token −65%，输出 −29% |
| `compile_input.blocks` | 开（聊天场景默认开） | 开 | 第一步写出每个 SB 来自消息的哪几段，读出时只取这几段。PM2 上挂载的原文少了 27%；BEAM 一问一答都在讲同一件事，整条挂载本来就对，体积不变（11-05） | 提示词多一条规则，输出略长 |
| `compile_input.max_open_stretch` | 12（代码默认，0 关） | 开（12） | 自然断点门控的巨型段上限保护：未收口段累积到 12 个 SB 时唤醒段层检查是否已自然换题。BEAM 100K（12-04，`v3` 重编）：Top-10 段总 SB 从 234 降到 132（均长 6.28 → 4.09），纯 Path A 的 Hydrogen `AGG` 45.76 → 51.25（+5.49 pp），`ABST` 50.00 → 58.33 | 无额外正常调用，只在段过长时多 1 次段层收口 |
| `compile_input.allow_interleaved` / 消息 `speaker` | 关（含 `speaker` 或多人角色时自动启用） | 多人微信/群聊直传 `speaker` | 消息带 `speaker`（如 `"小林"`）时自动区分记录本人（`人`）与其他人类对话者，不触发 `agent_steps` 吞步或 `assistant_head` 截断，并允许同窗交错穿插的话题在一次 Step 1 调用内直接合入同一 SB，无需离线二次合并脚本（12-04） | 无额外调用 |
| `context_messages` | 20（代码默认） | 照默认 | 同一会话之前的消息只作上下文，不可引用；实际只取最后 6 条 | 输入略增 |
| `compile_concurrency` | 8 | 按端点限流定 | 不同用户之间并行，同一用户串行 | 并发越高越快，注意 429 |
| `keep_raw_on_compile_failure` | 开 | 开 | 重试后仍失败的窗口只留原文、计数，Add 照常返回 200（AML 契约） | 无 |
| `skip_rejected_compiles` | 开 | 开 | 模型端永久拒绝（4xx，如内容审核）时只留原文、计数 | 无 |

**编译成本参考：**
- 平台冒烟测试实测每百万字符 ¥0.9–1.0（窗口小，固定提示的占比高）；BEAM 100K 窗口大，约每百万字符 ¥0.3（11-01）。
- LoCoMo 小集一段历史 629 条消息：4 次调用，输入约 4 万 token，输出约 1.3 万 token（11-06）。

## 2. 后台编译与 Search 时机

| 配置项 | 基线 | 建议 | 实测效果 | 成本 |
|---|---|---|---|---|
| `background_compile` | 开 | 网关会切断长请求时开（InstaBox 约 20 秒） | Add 存好原文、建好索引就返回，到期的窗口在后台按用户编译（11-01） | 无 |
| `background_compile.search_wait` | 15 秒 | 照基线 | Search 最多等这么久，让这个用户正在进行的编译跑完 | 拉长 Search 延迟 |
| `background_compile.idle_tail` | 30 秒 | 照基线，**不要调小** | 11-01 一度改成 5 秒：Add 要 5–7 秒，尾巴定时器在两次 Add 之间触发，窗口被切碎（34 → 53 个，一个用户 2 → 8 个窗），冒烟测试 57.26 | 无 |
| `background_compile.max_backlog` / `add_wait` | 160000 / 12 | 平台连续 Add 时开 | 积压超过 16 万字符时，Add 等待后返回 503，由平台重试（AML 最多 32 次） | 拖慢写入，换来编译跟得上 |
| `background_compile.search_closes_tail` | 未写（= 开） | 待定 | 关掉后 Search 不再强行收口编译，只等正在进行的编译（冻结 §4.7"滞后编译"）。Full 上流式题窗口被切碎（平均每窗不到 3 条消息），原因就是每次 Search 都强行收口。离线评测测不出效果（11-05） | 无 |
| `compile_before_search` | 开 | 开 | Search 前先编完这个用户剩下的内容（或等后台编译） | Search 变慢 |

## 3. 检索

| 配置项 | 基线 | 建议 | 实测效果 | 成本 |
|---|---|---|---|---|
| `raw_base` | 开 | 开（`line_read` 需要它） | 原文检索：每条消息一个单元，BM25 加向量做 RRF，即 P1 基线协议 | 原文的向量 |
| `raw_pieces` | 开（配置模板开；代码默认关） | 开 | 双向块级索引（设计 §5.5）：编译切出 SB 时同步按指针子段入索引，向上命中原文块查表直达所属 SB，向下仅挂对应子段；代码默认值保持 `false` 以兼容遗留单测，部署与示例配置统一显式开启 | 长消息每块一次向量（有缓存） |
| `embedding` | qwen3.7-text-embedding-flash，1024 维，带本地缓存 | 用它 | 10-31 P1 召回对比（不编译）。`OpenAICompatibleEmbedding` 未显式设 `api_key_env` 且未带 `Authorization` 头时，按 `EMBEDDING_API_KEY` → DashScope 端点 `DASHSCOPE_API_KEY` → OpenAI 端点 `OPENAI_API_KEY` 依次自动识别，本地免鉴权端点保持 `None` | 百炼按量计费，缓存命中不收费 |
| `raw_split` | 0（关） | 待定 | 超过这么多字的消息按段落建索引（相邻短段合到约 300 字），命中的是那一块，读出时 SB 下面只挂命中的块，不再整条贴进来；编译和 SB 不变。11-08 开发集（1500，配 `raw_near` 0.7、`anchors: hits`、`extend` 0）：机制生效，PM2 答案消息保留 26/30 不变；但 BEAM 读出反而变长（同一话题下段落分照样平，命中条数更多），分数在噪声内（待办 5.40） | 长消息每块一次向量（百炼按量） |
| `append_options` | 开 | 开 | 选项拼进检索文本更准：PM2-128K 一段历史 28 题，金标@10 融合检索 0.36 / 只用问句 0.24，第一条金标的中位名次 6 / 20（待办 5.11） | 无 |
| `hyde` / `hyde_backend` | 关 | **不开** | 10-31：58.0 → 53.1。HyDE 带进"像答案但不是原话"的近邻，挤掉了真证据 | 每题多一次模型调用 |
| `search_mode` | `path_a` | 评测时按组设 | `baseline` 就是 P1；单次请求可以用请求头 `X-MRMem-Search-Mode` 覆盖 | 无 |
| `read_policy` | 见基线 | 只在 `baseline` 或不设 `line_read` 时生效 | 核心 `PathAReader` 的读取参数（PATH_A.md §4） | 无 |

## 4. 读出 `line_read`：基线在用的

读出顺序：原文命中 → 所属 SB → SB 所在的 Line 和段 → 交给答题模型（冻结 §5）。

| 配置项 | 基线 | 建议 | 实测效果 | 成本（答题输入） |
|---|---|---|---|---|
| `profile` | `elastic`（三份默认配置统一启用，另保留 `told_finds: false` 与 `readout_tokens: 110000`） | 照基线 | 展开 `PROFILES["elastic"]`：`raw_k=12 / sb_k=12 / sbs=12`、`by_stretch=true`、`thread_locate=10`、`elastic_anchors=true`（`0.72 / 0.55` 断崖与有向无倒灌 `after` 闭包、`cond_c` 强边门控）、`omit_singleton_stretch_summary=true`、`hard_forget_isolation=true`（按需单条 `FORGET` 墓碑 + 独立 `CONFLICT` 对账容器）、`pathb_skeleton_chars=0`；122 题全集 `Hydrogen-Low 63.02` / `Carbon-Medium 70.47`（见 [KERNEL_REALIGN_AND_READOUT_PARETO_1207.md](KERNEL_REALIGN_AND_READOUT_PARETO_1207.md) 与 [CEILING_CALIBRATION_AND_GEN1_CLOSURE_1208.md](CEILING_CALIBRATION_AND_GEN1_CLOSURE_1208.md)） | BEAM 均 31.4k / PM2 均 18.0k 字 |
| `raw_k` / `sb_k` | 12 / 12（由 `profile: "elastic"` 提供；`PROFILES["aml"]` 为 30 / 30） | 照基线 | 从原文检索、SB 检索各取多少条；配合 `elastic` 弹性断崖与 `by_stretch=true`、`thread_locate=10` 时取 12/12 即可兼顾满召回与读出信噪比（12-07） | 读出适中 |
| `raw_near` | 0（关，取 `raw_k` 条） | 待定 | 原文命中不再固定取条数：向量分不低于第一名这个比例的全留，没有上限（只用向量，不走 BM25）。11-08 开发集 0.7：PM2 读出 50.5k → 34.0k、答案消息 26/30（固定 30 条 25/30）；BEAM 整段同一话题，分数平，每题留 6 到 200+ 条，读出翻倍；分数在噪声内（待办 5.36、5.37） | 问题宽时读出变长 |
| `anchors` | `ranked` | 待定 | `hits`：锚点只用原文命中所属的 SB，不再从融合排序里固定取 `sbs` 个。和 `raw_near` 一起试，单独没测（待办 5.37） | 读出变短 |
| `fuse_near` | 0（关） | 试验中 | 按设计 §5.5 两路在 SB 上合并：每个 SB 的原文分（它的消息里最高的向量分）和 SB 分（第一行和问题的相似度）各除以本题最高、取平均，不低于最高合并分这个比例的 SB 作锚点，不设条数；原文命中只挂在它们下面。`told` 下 SB 带人的原话，助手消息只挂被问题命中的块。11-09 开发集：0.75 读出 34.1k、0.7 53.4k（基线 52.7k），只带人的原话 0.7 时 43.2k；分数都在噪声内；BEAM 同话题里助手每块都过线，局部挂块还要改成每条消息只挂它自己最高的一块（待办 5.44-5.47） | 每题多算 SB 第一行的向量（有缓存） |
| `sbs` | 12（由 `profile: "elastic"` 提供；`PROFILES["aml"]` 为 16） | 照基线 | 锚点 SB 候选上限。`elastic` 模式下与 `raw_k=12 / sb_k=12` 对齐构成初始候选池，再由相关性断崖（`0.72`）、稀有实体覆盖与强语义边闭包弹性定界；非弹性模式下配 `mmr_lambda=0.72` 使用 | 锚点越多读出越长 |
| `by_stretch` / `thread_locate` | 开 / 10（代码默认关 / 0） | 开（10） | 按段组织读出并通过最相近的 10 个已收口段摘要提升 RRF 排序，不再沿 Line 盲目扩展或单列 60 条无关段摘要；配合 1-gap 收紧桥接（仅显式 `settled_by` 或 `_rel >= 0.65 * max_found_rel`），12-06 开发 4 集 `det33` 从旧配置 `32/33`（44.5k 字）升至 `33/33`（25.4k 字） | 读出压缩 ~43% |
| `chronology` | `auto`（代码默认 `auto`） | 开（`auto`） | 读出段排序策略：`auto` 仅对显式时间顺序问句全局按时间排核心段，普通问句在因果/承接/归段连通块内按时间排而保持独立段相关性序；相关性优先分配 `words()` 预算且 `_within` 保护 `standing`/`rank #0`/`settled_tails`。另可选 `scoped`/`global`/`rank`（12-06） | 无 |
| `mmr_lambda` / `mmr_dup_sim` | 0.72 / 0.88 | 照基线（1.0 关） | 加性垄断缓解 MMR：当某段占 `top-sbs` 达 `>=3` 席时尾部追加至多 2 个跨段多样性锚点（绝不驱逐任何前 `sbs` RRF 锚点），且传入 Path B 的始终是未改写的纯 RRF 排序（12-06） | 极小 |
| `tight_question_ai` | 开（代码默认开） | 开 | 采纳陷阱问句守卫：仅当问句显式询问用户最终选择/采纳了什么（而非询问助手建议）时，阻止未采纳的 `(holder="self", stance="question")` SB 挂载助手长建议；普通问句保持 `ai_per_sb=2` 不变（12-06） | 减少误把助手建议当事实 |
| `reach` / `extend` / `gap` | 3 / 32 / 3 | 照基线 | 投影固定为 relay：先由命中定锚点，再沿 Line 取离问题最近的步骤（离锚点最多 `reach` 步，一共补 `extend` 步），以及两个锚点之间最多 `gap` 步的那段 Line。10-29 网格：锚点 16、`extend` 32、`reach` 3 时，读出字数约为 P1 的 70–80%。`extend=0` 就是早先的 `hits` 投影 | — |
| `assistant` | `told` | 照基线 | 助手的 SB 只给第一行，挂在它回应的那个人的步骤下面，不给助手原话（人做决定，设计稿 1.2）。10-30：分数和 relay 持平（50.0 对 50.9，P1 51.0），但"6 月 14 日和 HR 谈了什么"不再把助手的建议当成人说的话（待办 4.11） | 读出变短 |
| `marks` | 关 | 关 | 冻结 §4.1：晨昏线标记只在记忆侧用，不给答题模型看 | — |
| `raw_of_sb` | `hits` | 照基线 | SB 只带检索命中的那几条原文：按话题切的 SB 可能跨几十条消息，全部带上会挤掉命中的原文（10-31） | — |
| `hit_anchors` / `hit_anchor_k` | 开 / 0（`compact` 档设 6） | 开 | 每条用户原文命中都带出它的 SB（`hit_anchor_k > 0` 时仅限制额外提升为带原话锚点的条数，其余命中仍参与 RRF）。10-31：58.5 → 60.1；12-04 BEAM 500K 离线 SB 交付 60.8% → 70.9%（SPEC 92.9%）、原文 51.9% → 59.5% | 读出略长 |
| `told_finds` / `ai_rare_finds` / `adopted_ai_max_chars` | 关 / 关 / 360（`compact` 档开 `ai_rare_finds`） | 照基线 | `told_finds=false` 在检索池截断前预过滤助手文本，仅对人类主导共同步骤（自述 `<=4000` 字）作降权/强命中排队及紧邻无主回复兜底；`adopted_ai_max_chars=360` 允许已被人类采纳的决定/计划/事实/批驳 SB 带至多一段不超过 360 字的助手结论；`ai_rare_finds` 在 `compact` 档下放开含人类命中里 0 次出现的数字/专名/稀有词的助手块向上穿透（12-06，见 [FIELD_POSTMORTEM_1206.md](FIELD_POSTMORTEM_1206.md)） | 极小 |
| `user_full_under` | 0（默认关，守住精准切块） | 旧库兜底开 1500；`v3` 新编译默认关 | 不超过该字数的用户消息在读出时保留整条原话（仍剔除 `pasted` 转贴块）。对旧 `06420a6` 过切库救回 +7 项原文；`v3` 编译器已从源头减少 38.5% 误切，不靠它也能直接拿到 71/99 原文交付 | 极小 |
| `pathb_skeleton_chars` / `pathb_mode` / `pathb_min_history_chars` / `pathb_raw_chars` / `pathb_max_promoted` / `pathb_raw_max_chars` | 0 / `forest` / 200000 / 0 / 0 / 0（`profile: "elastic"` 默认关；`compact` 档为 `1200 / legacy / 0 / 0 / 0 / 240`） | 默认关；超长历史（`>200K`）按需显式开启 | **12-06 视界门控证据森林（`pathb_mode="forest"`）**：在 `V_matter` 上用 CSLS 去 hubness + 2-hop 特异性 PPR + 1-swap Kruskal 构树（百万字符无上限探针 `0` 毛球，最大单树 21 SB），按需开启 `pathb_skeleton_chars=3500 / pathb_raw_chars=2400 / pathb_max_promoted=4` 可在 `>200K` 长历史下提升至多 4 个跨段人类 SB 带短原话。12-09 第一代封板将默认配置升至 `profile: "elastic"`（默认 `pathb_skeleton_chars=0`）以保持与 `Arm 10b`（`63.02 / 70.47`）逐字节一致；`compact` 档仍保持 `pathb_mode="legacy", pathb_min_history_chars=0, pathb_raw_max_chars=240` 支持中小型本地库跨周数字救援（详见 [SELECTIVE_READOUT_AND_FOREST_1206.md](SELECTIVE_READOUT_AND_FOREST_1206.md)） | 默认关为 0；按需开启长历史约 +2.5k–3.5k 字/题 |
| `logic_k` / `logic_min_sim` | 0 / 0.45（默认关） | 跨领域结构检索按需开 | 启用稀疏底层结构向量库 `memory_logic`（`V_logic`）作为独立稠密检索臂参与 RRF：仅保留相似度不低于 `logic_min_sim` 的跨领域关系共鸣 SB，并沿双向索引带回对应原话；常规事实检索默认关，探索跨段底层同构时也可直接调 `POST /discover` | 多一次查询向量检索（复用同查询向量） |
| `thread_k` / `thread_sbs` | 0 / 0（非 `by_stretch` 时 60 / 0） | 照基线 | 仅在 `by_stretch=false` 时给出锚点所在段摘要；开启 `by_stretch=true` 后段摘要已内联在各段标题头里，不再单列（12-06） | 读出变短 |
| `thread_span` | 开 | 开 | 段摘要带上首尾位置和消息时间。事件顺序 53.9/53.9 → 63.3/71.7（10-31） | 很小 |
| `forget_scope` | 开 | 开 | 人要求遗忘的内容单独列出，并注明每条只管它点名的那件事；12-06 起叠加首行主体子句 + 向量确认（`sim >= 0.76`/`0.85`）的只读遗忘密封（物理库不删，后有重申自动解封，PM2 `0` 误封） | 很小 |
| `standing_max_chars` | 1200（代码默认 1800，0 不限） | 开（1200） | `id="standing"` 常驻长期指令块的字符上限；超出时优先保留遗忘声明与查询相关/较新的 SB 主干，预算富余时再附带原话，防止常驻块占满读出体积 | 降低每题固定开销 |
| `standing_mode` | `all`（代码默认 `all`） | 评测用 `all`；窄窗口 Agent 可按需设 `relevant` | `all` 全量置顶长期指令；`relevant` 仅保留与当前问句有词面重合或向量相似度 `>= 0.38` 的长期指令（遗忘声明常驻），无命中时不占 `top_k` 槽位；`off` 关闭。`POST /search` 还支持单次请求覆盖 `"profile": "compact" \| "aml" \| "elastic"`（在运行时 `config.line_read` 基础上叠加该预设字段，保留 `logic_k` / `tz_minutes` 等非预设配置；其中 `"elastic"` 启用有向无倒灌 `after` 闭包、`0.72 / 0.55` 相关性断崖、`cond_c` 强边门控、按需单条 `FORGET` 墓碑及独立 `CONFLICT` 对账容器，122 题全集 `63.02`，见 [KERNEL_REALIGN_AND_READOUT_PARETO_1207.md](KERNEL_REALIGN_AND_READOUT_PARETO_1207.md)）、`"include_standing": bool`（设为 `false` 等价于当次 `standing_mode="off"`，被隐藏的偏好仍可被正文检索正常召回）与 `"max_tokens"` / `"readout_tokens": int`（优先级最高，`readout_tokens=0` 表示不限） | 无 |
| `code_diff` | 开 | 开 | 前面出现过的代码只给改动的行（像 git diff） | 省篇幅；没单独测过分数 |
| `sb_raw` | 开（11-07 起默认开） | 开 | 检索找到的 SB（锚点）带上它投影的原话；沿 Line 补进来的前后步骤只给 SB 那一行（11-08 起：原先读出里 50–70 个 SB 都带全部原话，占 80%；改后 BEAM 读出 10.5 万 → 6.7 万字，需要的信息基本没丢，待办 5.31）。BEAM 100K 留出集：标准证据以原话出现在读出里的比例 51.8% → 89.4%（P1 前 100 条为 79.4%）。答题：只挂人的话第一次测 BEAM +3.8，11-05 同批复测没有重现，在噪声内（待办 5.1） | 每题约 3.1 万 / 1.8 万 token（BEAM / PM2；P1 为 5.6 万 / 2.3 万） |
| `sb_raw_assistant` | 关 | 关 | 挂上助手的长回答会让读出翻倍，证据被淹：40 题小样本 BEAM 68/67 → 58/53；也违反 `assistant: told` | 翻倍 |
| `sb_raw_chars` | 30 万（代码默认） | 照默认 | `sb_raw` 带的原话总量上限，离问题最远的 SB 先放弃 | — |
| `raw_under_sb` | 开（11-07 起默认开） | 开 | 冻结 §5：命中的原文挂在所属 SB 下面，带消息时间。字和消息都不变，只换位置；122 题统一测试在噪声内（待办 5.1）。和"带年份的消息时间"一起，LoCoMo 小集的时间题 P1 14.3、LCE 78.6（待办 5.20） | 不变 |
| `readout_tokens` | 110000 | 开 | 整份读出的估算 token 上限，`sb_raw` 只用剩下的额度（内部经 `sb_raw_tokens` 传下去，不用单独设）。AML 从末尾截断答题输入，上限 117,760 token | 防止被截断 |
| `raw_fill` / `fill_skip` | 0 / `shown` | 照基线 | 用 P1 补满到 `raw_fill` 条。10-31：补到 100 条 50.8，不补 51.8（BEAM 低 1 分，在噪声内），每题字数 2.0 万 → 18.4 万。只补没被 SB 用过的原文时，`shown` 在四个数据集里三个最好 | 补满时读出变成九倍 |
| `tz_minutes` | 0 | 按用户所在时区 | 消息时间按这个偏移显示（480 = 北京时间） | — |

读出里的时间一律带年份，没有开关（11-05）。

## 5. 读出：已删除的开关（11-07）

下面这些试过没采用，或者没在现行路径上验证过，已从代码中删除，需要时在 git 历史里找（删除前最后一版 `bb6ba60`）。删除前后，在同一份 LoCoMo 小集编译上用基线配置跑读出，30 道题的读出一字不差。

| 配置项 | 删除依据 |
|---|---|
| `drill` / `drill_sbs` | 从段摘要往下找。BEAM 500K 原话召回 2/27 → 9/27，但答题没变；BEAM 100K 读出翻倍，两遍 46.2/54.2，定版是 52.4/55.1（待办 5.9） |
| `outline` | 整段历史的提纲。10-30：50.4，持平偏低；每题字数 2.1 万 → 5.4 万。11-06 的一行提纲也没有效果 |
| `sb_raw_paras` / `sb_raw_long` | 长消息按问题里的稀有词挑段。BEAM k=5 原话 124/141，但答题掉分（11-05） |
| `whole_under_tokens` | 短历史全给：开发集只救回 G3 一题（0 → 0.5），其余在波动内（待办 5.5） |
| `session_once` | 会话日期只写一次：没测出作用（待办 5.1） |
| `raw_full` | 在 Line 后面原样附上 P1 的命中；没在现行路径上测过，和 `raw_under_sb` 不能同时开 |
| `prune` | 决策模型砍掉最低的固定 10 条命中：+6 分在噪声线上，而且是固定条数，换成按分数的 `judge`（待办 5.33、5.38） |
| `assistant_hits: near` | 命中的助手长回答按和问题共用的词留 3 段：删掉的段落里没有独有的必需信息，但这是事后机械删，应由索引精确定位（换成 `raw_split`，待办 5.33、5.34） |
| `stretch_near` | 先用问题找段、再在段内取原文：BEAM 段摘要分数也平；PM2 隐含背景题答案消息只保住 3/10（待办 5.41） |
| `projection`（`walk` / `hits` / `event` / `all`），`up` / `down` / `near_events` / `extend_from` | 早期投影方式，10-29、10-30 比过，定版选了 relay；`hits` 等于 `extend=0` 的 relay |
| `carry` = `threads` | 只在已删除的 `steps` 第二层上测过（10-30：62.9 对 53.5，20 题），在现在的段层上没有重测 |

还留着、可以再议的：`assistant` 的另外两个取值 `step` / `told_raw`（10-30：47.8 低于 `told`），`raw_of_sb` = `all`，`marks` = `true`（冻结 §4.1 规定不给答题模型看），`rrf_k`（没调过）。

12-07 实测证伪未采用的读出尝试（详见 [KERNEL_REALIGN_AND_READOUT_PARETO_1207.md](KERNEL_REALIGN_AND_READOUT_PARETO_1207.md)）：① 扩宽入口池 `K=30/36`（`Arm 10 = 59.79`，`+60%` 体积膨胀稀释信噪比）；② 读出侧按跳数截断同段 `after` 链（`Arm 11 = 61.03`，击穿 `knowledge_update` 满分）；③ 常规事实/偏好问答开启 `V_logic`（`B3` 漏检项命中 `0/25`）。

12-08 – 12-09 实测证伪并已彻底删除的 4 个实验开关（详见 [CEILING_CALIBRATION_AND_GEN1_CLOSURE_1208.md](CEILING_CALIBRATION_AND_GEN1_CLOSURE_1208.md)）：① `compile_input.step1_step_quote_chars / step1_step_quote_top_k`（Step 1 `STEPS` 注入只读原话参考）；② `compile_input.split_oversize_stretches`（Step 2 子阶段容量强切与机械切块兜底，保留 `max_open_stretch = 12` 自然断点门控）；③ `line_read.origin_after_rel_ratio`（跨 `origin` 承接段放宽 `after` 阈值）；④ `line_read.stretch_drill_k`（段内成员下钻作为额外弹性锚点）。`T1-1` 重编实测 `58.78 / 57.60`，均显著低于 `Arm 10b (63.02)`，已在第一代封板收口中移除死代码分支。

## 6. 决策旁路 `decision`

| 配置项 | 基线 | 建议 | 实测效果 | 成本 |
|---|---|---|---|---|
| `decision` | 开（token plan 的 `decision-model-preview`） | **合规待定** | 决策模型看问题和原文命中，必要时在最前面放一条说明（人前后说法不一致）。说明 56.8 / 关 51.9 / 只排序 52.3（10-31）：增益全来自"人自己的说法不一致"这句判断，而这句正是 BEAM 矛盾题标准答案的核心句。"没说过"说明默认关：PM2 62 题挂了 42 题，关掉后刻板偏好 40 → 60。AML 规定 Search 不得生成最终答案；这条说明算不算，要用户定 | 每题一次决策调用，进程内 16 路并发 |
| `line_read.judge` | 0（关） | 待定 | 决策模型对每条原文命中单独打分（带消息时间和所属 SB），低于这个分数的去掉，没有条数上限，至少留一条。只能砍最低的一头：分数在 0.1–0.88 之间，PM2 门槛 0.3 已丢 4/26 条答案消息，0.5 丢 17/26；0.2 一条不丢，但只砍掉约 1 成（待办 5.38、5.39）。开发集 0.2：42.9 / 46.4，基线 41.1 / 41.1，在噪声内 | 每条命中一次决策调用 |

用户的决定是：重排测试没有增益的不进定版，但接口和脚本保留，等新用法（记忆"决策模型旁路保留"）。

## 7. 已删除的配置项（11-07）

`path_a_engine`、`placement`、`place_policy`、`step1`、`layer2`、`line_policy`、`step_policy`、`assistant_policy`、`lce_enabled`。配置文件里还写着这些字段时会加载失败，删掉即可。`step1` 现在由 `scene` 决定：聊天场景用 topic，工作场景用 moves。`compile_window` 变成必有项，代码默认 40000 / 80000 字符。
