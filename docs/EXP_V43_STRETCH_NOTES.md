# Exp v4.3 Phase 0 Notes: Gen-1 `Stretch` & `11-08` Layered Readout → Gen-2 `TrueSpan` Mapping

> **Branch**: `exp/v43-stretch-and-structured-links` (branched from `origin/dev @ 0fe403cf4d93453211bbf207a8b306745933e88b`)  
> **Scope**: Read-only audit of Gen-1 `mr_mem_aml` Stretch (`10-31`) & precision layered readout (`11-08`) and exact architectural mapping into Gen-2 `TrueSpan` (`src/mr_mem_aml/truespan/stretch.py`).

---

## 1. Gen-1 `Stretch`（段）实现回查（`10-31` 定版）

在 `src/mr_mem_aml/` 的既有源码中，一代段机制由 4 个文件协同完成：

1. **自然断点门控与开尾延展**（`compiler.py:440-476`, `922-982`）：
   - `has_natural_breakpoint(sbs_breaks, n_open, flush_closed, max_open)` 实现零 LLM 门控：仅在归档收尾（`flush_closed`）、`run >= 2` 遇到 `TOPIC_BREAK` / `SESSION_START` 或未收口段达到 `max_open` 时触发段切分；否则返回 `carried_stretches()`，将当前未完结尾部保持 `closed=False, summary=""` 延展至下一窗。
2. **段切分与一次性冻结摘要**（`moves.py:2226-2455`）：
   - 输入上一窗遗留的开尾块 `o1..ok` 与本窗新块 `s1..sm`、`EARLIER` 历史段摘要 `T1..`、`IN PROGRESS` 未决步 `N1..`。
   - 仅当话题离开该段或换会话（`SESSION_START`）或归档（`ARCHIVE_END`）时将段标为 `closed: true` 并**写一次冻结摘要**（`1–3` 句，按“起因 → 人物 → 时间区间 → 动作 → 本段定论”顺序概括，高于单 `SB` 一层，不罗列参数/代码/中间值）；仍在进行中的尾部保持 `closed: false, summary: ""` 不提前总结；独立单块（`len == 1`）可省略摘要（`runtime.py:2292`：“a course of one SB is no stretch and has no summary: the SB is its own summary”）。
3. **持久化与首尾锚点位置**（`source_store.py:169-188`, `324-420`; `runtime.py:2247-2400`; `line_read.py:2506-2514`, `3150-3157`）：
   - `threads(user_id, thread_id, window_id, last_seq, summary)` 存冻结摘要版本；`thread_members(memory_id, user_id, thread_id)` 存成员归属；`thread_origins(thread_id, from_thread, from_memory, why)` 存跨段续接来源。
   - 读出时通过 `part_summary(t)` / `thread_span` 按成员 `SB` 排序后取首尾两步位置 `[at_b(here[0]) - at_b(here[-1])]` 标注整段发生时间跨度，防止新旧段摘要在时间轴上混淆。

---

## 2. Gen-1 `11-08` 精准分层读出规则回查（`line_read.py`）

在 `src/mr_mem_aml/line_read.py` 中，`11-08` 精准读出的三条核心契约如下：

1. **焦点 `SB`（带原话）vs 沿线顺带步骤（仅单行 `SB`）**（`line_read.py:2474`, `3495-3500`, `3537`）：
   - `found = set(top)` 严格记录检索真正直接命中的焦点 `SB`（含 `hit_anchors` 与 RRF 排名命中）。
   - `words([b for b in chain if b in found or b in promoted_set or is_conflict_grp])` 规定：**只有焦点 `SB`（及冲突组、显式结算终态）向下展开所指原话**；沿 `Line` 顺带补进来的邻步（`around`、`bridge_1gap`、`extra_skeleton`）只作为单行 `SB` 脉络呈现，不倾倒整块原话。
2. **段摘要仅服务命中 `SB` 所在段**（`line_read.py:2491-2527`, `3520-3530`）：
   - `thread_hits` 仅取 `found` 焦点 `SB` 所在的段，不再独立按相似度另取 `60` 条段摘要（`11-08` 实测独立取 `60` 条段摘要是误导答题模型的主因）。
   - `omit_singleton_stretch_summary=True`（`line_read.py:472`, `3524-3529`）：当某段只包含 `1` 个 `SB` 时，省略重复段头与段摘要，直接输出该 `SB` 及原话。
3. **投影权威边界**（`line_read.py:68-75`）：
   - `PART` 标头明示段摘要仅作理解定位、原话才是证据（“原文是唯一权威，其余都是投影”）。

---

## 3. Gen-1 → Gen-2 (`TrueSpan v4.3`) 一一映射表

| 设计维度 | Gen-1 (`mr_mem_aml`) | Gen-2 (`truespan/stretch.py`, `exp/v43`) | 升级意图与零遗漏核对 |
| :--- | :--- | :--- | :--- |
| **切段触发机制** | 窗内额外调一次 LLM `moves.stretch_prompt` 依 `TOPIC_BREAK / SESSION_START` 切段 | **零 LLM 确定性图切段 `build_stretches_from_store`**：先折叠 `updates` 修订链（保留 `revises_sb_ids`），再在传递约简后的活跃 `after`（+ 高置信 `Stage D` 同域续接边）有向图上遇 `out_degree > 1` 或 `in_degree > 1` 自然切分极长无分叉链 `[head_sb_id .. tail_sb_id]` | 彻底消除切段 LLM 成本与机械字数硬切，避免同一参数连改三次被误判为 3 步推理链 |
| **晨昏线封口 vs `Open Tail`** | 末尾未收口段 `closed=False, summary=""` 延展至下一窗 | 凡含 `OPEN_FRONTIER` 成员或位于未完结会话尾部的链段标 `is_closed=False`（`Open Tail` 不写段摘要，查询期按焦点直出活跃 `SB` 与原话） | 严格保留“未完结不提前总结”的晨昏线纪律 |
| **孤立单块处理** | `standalone` 孤立块不写摘要（`SB` 自身即摘要），`omit_singleton_stretch_summary=True` | `Unit-Stretch`（`len == 1, head == tail`）直接复用 `SB.text` 为 `stretch_summary`（`0` 摘要 LLM 开销）；静态 `standing=True` 或极短无过程推进块标 `is_process_bearing=False` 不入跨经历比对池 | 适配二代单场多轮收拢为单个跨轮 `SB` 的新粒度，同时避免无意义静态事实污染慢路径 |
| **段首尾锚点与双时态约束** | `part_summary` 取成员首尾 `(session, seq, time)` 区间；`threads` 按 `last_seq` 排序 | 显式落盘 `head_sb_id / tail_sb_id / occurred_start / occurred_end / known_at = max(member.known_at)`；查询带 `as_of` 时凡 `stretch.known_at > as_of` 自动隐藏段摘要并回退至 `sb.known_at <= as_of` 可见前缀 | 补齐双时态硬护栏，`H3` 切面 `0` 未来合成泄漏 |
| **段沉淀产物与跨段连线** | 仅存 1–3 句文本 `summary` + 局部 `thread_origins` | 收口段双产物：`stretch_summary` + 动态自锚点禁词四槽位骨架 `StretchStructureCard`（`slot_expectation / slot_rupture / slot_diagnosis / slot_operator`）；深睡眠期双槽预筛 + 成对同框裁决产出 `stretch_links`（`SURFACE2_ANALOGY` / `CROSS_SESSION_BRIDGE`，严锁 `derived_known_at = max(A.known_at, B.known_at)`）与永久 `rejected_stretch_pairs` 拒绝账本 | 根治 `exp/v42.2` 单点无参照批改写坍缩，以 `Vector-first, LLM-last` 恢复真 `Path B / Surface-2` 跨域同构与跨场断链桥接 |
| **`11-08` 分层读出** | 仅 `found` 焦点 `SB` 展开原话；沿 `Line` 顺带步骤只给单行 `SB`；段摘要只给命中段 | 在 `retrieve_pure_mechanism` 之上分层：`base_set`、`updated_by` 终态、`contradicts` 冲突对、`Surface-3` 枚举、`Open Tail` 与 `stretch_links` 命中按焦点完整展开 `1:1` 绑定原话；1–2 跳 DAG / `Stage D` 顺带拉出的非焦点上下文步骤压缩为 `[Stretch S_k | N_head..N_tail]: stretch_summary` + 单行 `SB.text`（仅当邻步子切片自身 `z_sp` 高显著或命中 `sup_deref_z` 时局部展开该切片） | 保持焦点证据无损（`Reg41 = 0`）的同时，量化压缩非焦点上下文 Token 体积 |
| **存储与表结构** | `source_store.py` 3 张 `threads*` 表 | 零改动 `v4.1.1` 既有 9 张表，新增 3 张可随时清空重算的 WAL 派生表：`stretches`、`stretch_links`、`rejected_stretch_pairs` | 与 `v4.1.1` 生产表物理隔离，满足 5 项既有 SQL 不变量零破坏 |
