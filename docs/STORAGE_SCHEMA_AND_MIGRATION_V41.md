# MR-Mem Gen-2（TrueSpan v4.1.1）存储引擎 Schema 与零停机迁移规范

**文档版本**：`v4.1.1`  
**存储后端**：SQLite 3.38+（WAL 单写多读模式 + 紧凑 `float32` 二进制向量页）  
**实现模块**：`truespan_engine/storage_sqlite.py`（`SQLiteTrueSpanRepository`）  
**兼容目标**：`MR-Mem v0.1.0-gen1`（`lines.sqlite` / JSON 快照）双轨平滑迁移与毫秒级只读回退

## 一、存储设计不变量与并发事务模型

内存态 `TrueSpanStore` 在实验评测中直接驻留进程内存，而接入 `MR-Mem` 主仓与 `Agent-WorkBench` 常驻守护进程后，必须保证进程崩溃重启不丢前沿状态、重复投递微窗不产生双份 `N<k>` 节点、墓碑撤回在同一事务内完成物理封存。持久化层遵循四条硬约束：

1. **连接级 WAL 与外键强制约束**：每个数据库连接打开时必须立即执行以下 PRAGMA 初始化：
   ```sql
   PRAGMA journal_mode = WAL;
   PRAGMA synchronous = NORMAL;
   PRAGMA foreign_keys = ON;
   PRAGMA busy_timeout = 5000;
   PRAGMA temp_store = MEMORY;
   ```
2. **单写者队列 + 多读者无锁并发**：MCP 检索与历史唤醒走只读快照连接，与后台微窗落库或 `consolidate_sleep()` 互不阻塞；所有写操作（微窗提交、冷启动分片合入、睡眠补边、墓碑封存）在进程内经单写者锁串行进入 `BEGIN IMMEDIATE ... COMMIT` 原子事务。
3. **基于 `window_sha256` 的崩溃幂等提交（Crash-Idempotent Commit）**：每次窗口入库前，对有序输入切片列表 `[(span_id, role, session_id, full_text), ...]`、`compile_profile` 及规范化编译块负载计算确定性摘要 `window_sha256`。若客户端重试或守护进程崩溃重启后重放同一微窗，`window_commits` 表检测到已存在的 `window_sha256` 后直接幂等返回既有 `touched_ids`，绝不重复分配 `N<k>` 或重复累加词频。
4. **顺序保真与 `1:1` 内存无损往返**：`spans` 表维护单调递增 `span_ord`，`semantic_blocks` 表维护单调递增 `sb_ord`，`sb_span_bindings` 维护块内 `bind_ord`。从 SQLite 重载回 `TrueSpanStore` 与 `DynamicSessionRuntime` 时，所有列表顺序、双向治理边（`after / continued_by`、`updates / updated_by`、`contradicts / contradicted_by`、`forgets`）、封存掩码（`sealed_span_ids / noop_span_ids`）与多会话前沿状态必须与落盘前 **100% 精确一致**。

## 二、生产级 SQLite WAL 完整 DDL（9 张核心表）

```sql
-- 1. 库级元数据与白化中心向量表
CREATE TABLE IF NOT EXISTS schema_meta (
    meta_key    TEXT PRIMARY KEY,
    meta_value  TEXT NOT NULL,
    meta_blob   BLOB,
    updated_at  TEXT NOT NULL
);
-- 必含键：
-- 'schema_version' -> 'v4.1.1'
-- 'encoder_id'     -> 'BAAI/bge-small-zh-v1.5'
-- 'vector_dim'     -> '512'
-- 'corpus_mean_f32'-> meta_blob 存放 (1, dim) little-endian float32 均值向量

-- 2. 窗口原子提交与崩溃幂等审计表
CREATE TABLE IF NOT EXISTS window_commits (
    window_id               TEXT PRIMARY KEY,
    window_sha256           TEXT NOT NULL UNIQUE,
    mode                    TEXT NOT NULL CHECK (mode IN ('coldstart', 'dynamic', 'sleep_patch', 'migration')),
    compile_profile         TEXT NOT NULL,
    span_count              INTEGER NOT NULL,
    touched_sb_ids_json     TEXT NOT NULL,
    noop_span_ids_json      TEXT NOT NULL,
    raw_compiler_response   TEXT NOT NULL DEFAULT '',
    committed_at            TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_window_commits_time ON window_commits(committed_at);

-- 3. 确定性子切片主表（M<k>.<p> 原文与物理屏蔽掩码）
CREATE TABLE IF NOT EXISTS spans (
    span_id         TEXT PRIMARY KEY,
    span_ord        INTEGER NOT NULL UNIQUE,
    msg_id          TEXT NOT NULL,
    msg_idx         INTEGER NOT NULL,
    part_idx        INTEGER NOT NULL,
    session_id      TEXT NOT NULL,
    role            TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'system', 'tool')),
    speaker         TEXT NOT NULL,
    timestamp       TEXT NOT NULL DEFAULT '',
    kind            TEXT NOT NULL CHECK (kind IN ('prose', 'code')),
    source_kind     TEXT NOT NULL DEFAULT 'user_authored'
                    CHECK (source_kind IN ('user_authored', 'pasted_external', 'tool_log', 'longform_essay')),
    full_text       TEXT NOT NULL,
    is_noop         INTEGER NOT NULL DEFAULT 0 CHECK (is_noop IN (0, 1)),
    is_sealed       INTEGER NOT NULL DEFAULT 0 CHECK (is_sealed IN (0, 1)),
    window_id       TEXT REFERENCES window_commits(window_id)
);
CREATE INDEX IF NOT EXISTS idx_spans_ord ON spans(span_ord);
CREATE INDEX IF NOT EXISTS idx_spans_session_msg ON spans(session_id, msg_idx, part_idx);
CREATE INDEX IF NOT EXISTS idx_spans_visible ON spans(is_sealed, is_noop, span_ord);

-- 4. 单层语义记忆块主表（StoredSB，分离 known_at 与 occurred_at_hint）
CREATE TABLE IF NOT EXISTS semantic_blocks (
    global_id               TEXT PRIMARY KEY,
    sb_ord                  INTEGER NOT NULL UNIQUE,
    session_id              TEXT NOT NULL,
    text                    TEXT NOT NULL,
    timestamp               TEXT NOT NULL DEFAULT '',   -- known_at：系统获知/会话落盘时间
    occurred_at_hint        TEXT,                       -- occurred_at：可选回溯真实发生日期/时间 (ISO-8601)
    compile_profile         TEXT NOT NULL DEFAULT 'companion',
    standing                INTEGER NOT NULL DEFAULT 0 CHECK (standing IN (0, 1)),
    lifecycle               TEXT NOT NULL DEFAULT 'active' CHECK (lifecycle IN ('active', 'archived')),
    created_window_id       TEXT REFERENCES window_commits(window_id),
    last_extended_window_id TEXT REFERENCES window_commits(window_id)
);
CREATE INDEX IF NOT EXISTS idx_sb_ord ON semantic_blocks(sb_ord);
CREATE INDEX IF NOT EXISTS idx_sb_session_life ON semantic_blocks(session_id, lifecycle, sb_ord);

-- 5. SB <-> Span 1:1 双向精确外键绑定表
CREATE TABLE IF NOT EXISTS sb_span_bindings (
    global_id   TEXT NOT NULL REFERENCES semantic_blocks(global_id) ON DELETE CASCADE,
    span_id     TEXT NOT NULL REFERENCES spans(span_id) ON DELETE CASCADE,
    bind_ord    INTEGER NOT NULL,
    bind_origin TEXT NOT NULL DEFAULT 'compiler' CHECK (bind_origin IN ('compiler', 'orphan_closure', 'extend', 'migration')),
    PRIMARY KEY (global_id, span_id)
);
CREATE INDEX IF NOT EXISTS idx_sb_bindings_by_span ON sb_span_bindings(span_id, global_id);
CREATE INDEX IF NOT EXISTS idx_sb_bindings_by_sb_ord ON sb_span_bindings(global_id, bind_ord);

-- 6. Surface-3 非排他复现类别标签表
CREATE TABLE IF NOT EXISTS sb_facets (
    global_id       TEXT NOT NULL REFERENCES semantic_blocks(global_id) ON DELETE CASCADE,
    facet_ord       INTEGER NOT NULL DEFAULT 0,
    facet_label     TEXT NOT NULL,
    raw_facet_label TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (global_id, facet_label)
);
CREATE INDEX IF NOT EXISTS idx_sb_facets_label ON sb_facets(facet_label, global_id);

-- 7. 纵向治理有向边与双活冲突边表
CREATE TABLE IF NOT EXISTS governance_edges (
    src_id      TEXT NOT NULL REFERENCES semantic_blocks(global_id) ON DELETE CASCADE,
    dst_id      TEXT NOT NULL REFERENCES semantic_blocks(global_id) ON DELETE CASCADE,
    edge_kind   TEXT NOT NULL CHECK (edge_kind IN ('after', 'updates', 'forgets', 'contradicts', 'stage_d_sibling')),
    edge_ord    INTEGER NOT NULL DEFAULT 0,
    origin      TEXT NOT NULL DEFAULT 'compiler' CHECK (origin IN ('compiler', 'gate2_seam', 'sleep_a4r', 'rollover', 'migration')),
    created_at  TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (src_id, dst_id, edge_kind)
);
CREATE INDEX IF NOT EXISTS idx_gov_edges_src ON governance_edges(src_id, edge_kind, edge_ord);
CREATE INDEX IF NOT EXISTS idx_gov_edges_dst ON governance_edges(dst_id, edge_kind, edge_ord);

-- 8. 热启动按会话隔离的流式前沿与自动封口状态表
CREATE TABLE IF NOT EXISTS session_frontiers (
    session_id              TEXT PRIMARY KEY,
    last_msg_idx            INTEGER NOT NULL DEFAULT 0,
    open_frontier_ids_json  TEXT NOT NULL DEFAULT '[]',
    rolled_over_ids_json    TEXT NOT NULL DEFAULT '[]',
    pending_span_ids_json   TEXT NOT NULL DEFAULT '[]',
    updated_at              TEXT NOT NULL
);

-- 9. 增量 BM25 词频统计与紧凑 float32 向量页表
CREATE TABLE IF NOT EXISTS token_df (
    corpus_kind TEXT NOT NULL CHECK (corpus_kind IN ('span', 'sb')),
    token       TEXT NOT NULL,
    df          INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (corpus_kind, token)
);

CREATE TABLE IF NOT EXISTS embed_vectors (
    entity_kind TEXT NOT NULL CHECK (entity_kind IN ('span', 'sb', 'facet')),
    entity_id   TEXT NOT NULL,
    entity_ord  INTEGER NOT NULL DEFAULT 0,
    dim         INTEGER NOT NULL,
    text_sha256 TEXT NOT NULL,
    vec_f32     BLOB NOT NULL,  -- 长度严格等于 dim * 4 字节的 little-endian float32 数组
    PRIMARY KEY (entity_kind, entity_id)
);
CREATE INDEX IF NOT EXISTS idx_embed_vectors_kind_ord ON embed_vectors(entity_kind, entity_ord);
```

## 三、关键治理语义的事务执行契约

### 3.1 `forgets` 墓碑成对物理封存（事务内同步重算）

当新提交块 `N_tomb` 含有 `forgets: ["N_old"]` 或 `forgets: ["SELF"]` 时，同一写事务必须原子完成以下四步：

1. 将 `N_tomb` 及所有目标 `N_old` 在 `semantic_blocks` 中置为 `lifecycle = 'archived'`，并在 `governance_edges` 写入 `edge_kind = 'forgets'`（自撤回记录 `src_id = N_tomb, dst_id = N_tomb`）。
2. 计算全库当前所有 `lifecycle = 'active'` 块正在引用的保护集合 `active_bound_sids`。
3. 收集所有 `lifecycle = 'archived'` 块绑定的切片及其所属 `(session_id, msg_idx)`，连同同一会话内配对的相邻响应轮（用户撤回轮紧接的助手确认轮 `msg_idx + 1`，或归档助手轮对应的前序用户触发轮 `msg_idx - 1`），剔除 `active_bound_sids` 后在 `spans` 表批量更新 `is_sealed = 1`（未被封存的切片置 `is_sealed = 0`）。
4. 对任何被活跃块重新绑定的切片同步清除 `is_noop = 0`，确保活跃证据永不被历史 `NOOP` 标记误伤。

### 3.2 `updates` 单向状态折叠与 `contradicts` 对称双活隔离

- **`updates`（状态覆盖）**：`src_id = N_new` 指向 `dst_id = N_old`（`edge_kind = 'updates'`）。内存与检索重载时，`N_new.updates` 包含 `N_old`，`N_old.updated_by` 包含 `N_new`；两块 `lifecycle` 均保持 `'active'`（支持 `as_of` 时间旅行切面回看旧态），但在当前态读出时，`N_old` 自动沿 `updated_by` 前向折叠至终态 `N_new`。
- **`contradicts`（双活冲突）**：`src_id = N_b` 指向 `dst_id = N_a`（`edge_kind = 'contradicts'`）。重载时双方对称填入 `N_b.contradicts` 与 `N_a.contradicted_by`，**绝不写入 `updated_by`**，因此旧块不会被折叠隐藏；读出引擎命中冲突对任一端时，对称并入另一端（只要其在当前可见时间切面未封存）并在返回的 `conflict_pairs` 元数据及读出注释中显式标出冲突关系。

### 3.3 紧凑二进制向量页与 $O(\Delta)$ 增量热启动加载

- `embed_vectors.vec_f32` 直接通过 `vec.astype('<f4').tobytes()` 写入 SQLite `BLOB` 列。以 `Synthetic-Life-Quant v1.1.1` 全库 `18,898` 个切片 + `1,061` 个 `SB`（共 `19,959` 条 `512` 维向量）计算，二进制向量总占用仅 `19,959 * 512 * 4 = 39.0 MB`，按 `ORDER BY entity_ord` 顺序单次游标扫描即可通过 `np.frombuffer` 在 `< 35 ms` 内拼出连续 `(N, 512)` 矩阵，无需引入外部向量数据库进程。
- 热启动微窗落库时，若文本摘要 `text_sha256` 未变（例如未被 `extend` 改写摘要的既有 `SB`），直接复用已落盘 `vec_f32`，仅对新增切片与新增/刷新摘要的 `SB` 调用一次编码器并执行 `INSERT OR REPLACE INTO embed_vectors`。

## 四、从 `MR-Mem v0.1.0-gen1` 零停机迁移规程

针对线上已运行 `MR-Mem v0.1.0-gen1`（旧版 `lines.sqlite` 或 JSON 存储目录）的生产实例，禁止原地覆写旧库文件，统一执行三阶段影子迁移：

### 阶段一：离线影子构建（Shadow Import）

调用 `SQLiteTrueSpanRepository.migrate_from_gen1_records(gen1_turns, gen1_nodes, encode_fn)` 生成独立新库 `truespan_v41.sqlite.shadow`：

1. **历史轮次保真映射**：将一代每条原始对话轮 `Turn(turn_id, session_id, role, content, created_at)` 映射为 `Span(span_id=f"M{idx}.1", part_idx=1, source_kind="user_authored")`，保留原始时间戳与会话归属；若需启用子句级细粒度优势，可选开启 `resegment_prose=True` 并维护 `legacy_turn_id -> [span_ids]` 映射表。
2. **一代记忆节点无损导入**：将一代活跃节点映射为 `semantic_blocks`（标记 `compile_profile = 'legacy'`），原有演进链与覆盖边分别写入 `governance_edges` 的 `after` 与 `updates`，已软删除节点置为 `lifecycle = 'archived'` 并同步计算 `spans.is_sealed = 1`。
3. **批量预热向量与词频页**：分批（每批 `256` 条）计算 `512` 维无截断向量写入 `embed_vectors`，统计 `token_df` 并写入 `schema_meta.corpus_mean_f32`。

### 阶段二：双写对账校验（Dual-Read Parity Check）

在切换流量前运行内置一致性校验（见第五节 5 条必过 SQL 不变量），并抽样 `20` 条历史查询对比新库 `CompileProfile.LEGACY` 读出与一代旧库读出的命中集合；确认 `0` 墓碑泄漏、`0` 外键断链后进入原子切流。

### 阶段三：原子文件指针切换与秒级回滚预案

1. 短暂排空单写者队列（`< 100 ms`），将双写期间产生的新增轮次补入 `.shadow` 库并执行 `PRAGMA wal_checkpoint(TRUNCATE)`。
2. 将 `truespan_v41.sqlite.shadow` 原子重命名（`os.replace`）为正式路径 `truespan_v41.sqlite`，同时保留原 `lines.sqlite.gen1.bak` 只读备份不少于 `14` 天。
3. 若上游业务需紧急回退，仅需将环境变量 `MRMEM_STORAGE_BACKEND` 切回 `gen1_sqlite`，无需任何反向数据拆解即可秒级恢复原状。

## 五、在线备份与五项数据不变量自检 SQL

日常热备份严禁直接拷贝正在写入的 `.sqlite` + `-wal` 裸文件，统一使用 SQLite 原生事务一致性快照命令：

```sql
VACUUM INTO '/var/backups/mrmem/truespan_v41_snapshot_YYYYMMDD.sqlite';
```

每次冷启动灌库完成、迁移切流前或每日 `consolidate_sleep()` 结束后，校验器必须执行以下 5 条不变量自检查询，期望返回值全部为 **`0`**：

```sql
-- 自检 1：活跃块严禁绑定已被封存的墓碑切片或仍标为 NOOP 的切片（期望 = 0）
SELECT COUNT(*) AS leaked_active_bindings
FROM sb_span_bindings b
JOIN semantic_blocks sb ON sb.global_id = b.global_id
JOIN spans sp ON sp.span_id = b.span_id
WHERE sb.lifecycle = 'active' AND (sp.is_sealed = 1 OR sp.is_noop = 1);

-- 自检 2：单块绑定切片数不得突破硬原子上限 16（legacy 导入块除外，期望 = 0）
SELECT COUNT(*) AS oversized_atomic_sbs
FROM (
    SELECT sb.global_id, COUNT(b.span_id) AS cnt
    FROM semantic_blocks sb
    JOIN sb_span_bindings b ON b.global_id = sb.global_id
    WHERE sb.compile_profile IN ('work', 'companion')
    GROUP BY sb.global_id
    HAVING cnt > 16
);

-- 自检 3：治理边严禁出现自环（forgets 自撤回除外，期望 = 0）
SELECT COUNT(*) AS illegal_self_loops
FROM governance_edges
WHERE src_id = dst_id AND edge_kind IN ('after', 'updates', 'contradicts', 'stage_d_sibling');

-- 自检 4：contradicts 双活冲突边严禁与单向吞并的 updates 边同时作用于同一对节点（期望 = 0）
SELECT COUNT(*) AS updates_contradicts_collision
FROM governance_edges e1
JOIN governance_edges e2
  ON ((e1.src_id = e2.src_id AND e1.dst_id = e2.dst_id) OR (e1.src_id = e2.dst_id AND e1.dst_id = e2.src_id))
WHERE e1.edge_kind = 'contradicts' AND e2.edge_kind = 'updates';

-- 自检 5：所有已落盘向量的二进制字节长度必须严格等于 dim * 4（期望 = 0）
SELECT COUNT(*) AS corrupted_vector_blobs
FROM embed_vectors
WHERE length(vec_f32) <> (dim * 4);
```
