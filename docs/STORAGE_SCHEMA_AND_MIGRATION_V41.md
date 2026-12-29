# MR-Mem Gen-2（TrueSpan v4.1+ / `14e98d9`）存储引擎 Schema 与零停机迁移规范

- **文档版本**：`v4.1+`（2026-12-29 对齐 `14e98d9` 实盘代码校准）
- **存储后端**：SQLite 3.38+（WAL 单写多读模式 + 紧凑 `float32` 二进制向量页）
- **实现模块**：`src/mr_mem_aml/truespan/storage_sqlite.py`（`SQLiteTrueSpanRepository`）
- **Schema 棘轮约束**：全 `src/mr_mem_aml/truespan/*.py` 严格锁定 **`18` 处 `CREATE TABLE` 定义**（**`11` 张被动核心主库表** + **`1` 张独立审计表** + **`6` 张懒加载睡眠侧车表**），由 [scripts/check_anti_entropy_ratchet.py](../scripts/check_anti_entropy_ratchet.py) 自动门禁校验，禁止私建外挂碎表。

---

## 一、存储设计不变量与并发事务模型

内存态 `TrueSpanStore`（[store.py](../src/mr_mem_aml/truespan/store.py)，零 `numpy`、零锁）在服务启动与每次落盘时与 SQLite WAL 保持 `1:1` 顺序无损往返，遵循四条硬约束：

1. **连接级 WAL 与外键强制约束**：每个数据库连接打开时立即执行：
   ```sql
   PRAGMA journal_mode = WAL;
   PRAGMA synchronous = NORMAL;
   PRAGMA foreign_keys = ON;
   PRAGMA busy_timeout = 5000;
   PRAGMA temp_store = MEMORY;
   ```
2. **三锁正交隔离 + 单写多读无锁并发**：`TrueSpanV41Service` 将 `_state_lock`（仅内存快照与本地短 WAL 事务，严禁持锁网络 I/O）、`_compile_lock`（串行 `add()` 窗口提交）与 `_sleep_lock`（串行离线 `sleep()`）彻底分离；所有写事务以 `BEGIN IMMEDIATE ... COMMIT` 原子落盘，不阻塞并发 `search()`。
3. **基于 `window_sha256` 的崩溃幂等提交**：窗口提交前对有序切片、治理负载、`inline_proposal`、`occurred_at_hint` 与 `compile_profile` 计算确定性摘要；重放同一窗口时 `window_commits` 幂等返回既有 `touched_ids`，绝不重复分配 `N<k>` 或污染词频。
4. **Append-Only 不可变与零时间戳伪造**：`semantic_blocks` 保持只追加不原位改写；`spans.time_given` 显式标记源消息是否自带真实时间戳（缺失时 `timestamp = ''` 且 `time_given = 0`，严禁写入伪造墙钟时间）；`semantic_blocks.happened` 与 `governance_edges` 的新边型通过幂等 `ALTER TABLE` / 原子表重建无缝升级存量库。

---

## 二、全仓 18 张 SQLite 表清单（11 张被动核心表 + 7 张审计/懒加载表）

### 2.1 被动核心主库表（`11` 张，定义于 `storage_sqlite.py`）

常规 `add()` 与 `search()` 仅依赖以下 `11` 张核心表（零 D5/D6 侧车加载）：

```sql
-- 1. 库级元数据与白化中心向量表
CREATE TABLE IF NOT EXISTS schema_meta (
    meta_key    TEXT PRIMARY KEY,
    meta_value  TEXT NOT NULL,
    meta_blob   BLOB,
    updated_at  TEXT NOT NULL
);
-- 常用键：'schema_version', 'encoder_id', 'vector_dim', 'corpus_mean_f32', 'max_allocated_sb_num'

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

-- 3. 确定性子切片主表（原文权威、真实时间标志 time_given 与物理封存掩码）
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
    time_given      INTEGER NOT NULL DEFAULT 0 CHECK (time_given IN (0, 1)),
    kind            TEXT NOT NULL CHECK (kind IN ('prose', 'code')),
    source_kind     TEXT NOT NULL DEFAULT 'user_authored'
                    CHECK (source_kind IN ('user_authored', 'pasted_external', 'tool_log', 'longform_essay')),
    full_text       TEXT NOT NULL,
    is_noop         INTEGER NOT NULL DEFAULT 0 CHECK (is_noop IN (0, 1)),   -- 历史兼容列；Forward 契约不再主动拉黑常规对话
    is_sealed       INTEGER NOT NULL DEFAULT 0 CHECK (is_sealed IN (0, 1)), -- forgets 物理封存标志
    window_id       TEXT REFERENCES window_commits(window_id)
);
CREATE INDEX IF NOT EXISTS idx_spans_ord ON spans(span_ord);
CREATE INDEX IF NOT EXISTS idx_spans_session_msg ON spans(session_id, msg_idx, part_idx);
CREATE INDEX IF NOT EXISTS idx_spans_visible ON spans(is_sealed, is_noop, span_ord);

-- 4. 不可变语义记忆块主表（StoredSB，含双时间轴与记忆侧晨昏线 happened）
CREATE TABLE IF NOT EXISTS semantic_blocks (
    global_id               TEXT PRIMARY KEY,
    sb_ord                  INTEGER NOT NULL UNIQUE,
    session_id              TEXT NOT NULL,
    text                    TEXT NOT NULL,
    timestamp               TEXT NOT NULL DEFAULT '',   -- known_at / 会话时间
    occurred_at_hint        TEXT,                       -- 可选单层解析事件发生时间 (ISO-8601)
    compile_profile         TEXT NOT NULL DEFAULT 'companion',
    standing                INTEGER NOT NULL DEFAULT 0 CHECK (standing IN (0, 1)),
    lifecycle               TEXT NOT NULL DEFAULT 'active' CHECK (lifecycle IN ('active', 'archived')),
    happened                TEXT NOT NULL DEFAULT 'unknown' CHECK (happened IN ('past', 'open', 'unknown')),
    created_window_id       TEXT REFERENCES window_commits(window_id),
    last_extended_window_id TEXT REFERENCES window_commits(window_id) -- 历史兼容列（Append-Only 下不原位覆写）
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

-- 6. 受控复现类别标签表（Surface-3 席位，被动搜索不强灌无标签聚团）
CREATE TABLE IF NOT EXISTS sb_facets (
    global_id       TEXT NOT NULL REFERENCES semantic_blocks(global_id) ON DELETE CASCADE,
    facet_ord       INTEGER NOT NULL DEFAULT 0,
    facet_label     TEXT NOT NULL,
    raw_facet_label TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (global_id, facet_label)
);
CREATE INDEX IF NOT EXISTS idx_sb_facets_label ON sb_facets(facet_label, global_id);

-- 7. 纵向治理有向边与双活冲突边表（含 retracts 与 settles）
CREATE TABLE IF NOT EXISTS governance_edges (
    src_id      TEXT NOT NULL REFERENCES semantic_blocks(global_id) ON DELETE CASCADE,
    dst_id      TEXT NOT NULL REFERENCES semantic_blocks(global_id) ON DELETE CASCADE,
    edge_kind   TEXT NOT NULL CHECK (
        edge_kind IN ('after', 'updates', 'forgets', 'contradicts', 'retracts', 'settles', 'stage_d_sibling')
    ),
    edge_ord    INTEGER NOT NULL DEFAULT 0,
    origin      TEXT NOT NULL DEFAULT 'compiler' CHECK (origin IN ('compiler', 'gate2_seam', 'sleep_a4r', 'rollover', 'migration')),
    created_at  TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (src_id, dst_id, edge_kind)
);
CREATE INDEX IF NOT EXISTS idx_gov_edges_src ON governance_edges(src_id, edge_kind, edge_ord);
CREATE INDEX IF NOT EXISTS idx_gov_edges_dst ON governance_edges(dst_id, edge_kind, edge_ord);

-- 8. 会话流式水位与热尾待编队列状态表（支撑 defer_compile 与 carry_from）
CREATE TABLE IF NOT EXISTS session_frontiers (
    session_id              TEXT PRIMARY KEY,
    last_msg_idx            INTEGER NOT NULL DEFAULT 0,
    open_frontier_ids_json  TEXT NOT NULL DEFAULT '[]',
    rolled_over_ids_json    TEXT NOT NULL DEFAULT '[]',
    pending_span_ids_json   TEXT NOT NULL DEFAULT '[]',
    updated_at              TEXT NOT NULL
);

-- 9. 增量 BM25 词频统计表
CREATE TABLE IF NOT EXISTS token_df (
    corpus_kind TEXT NOT NULL CHECK (corpus_kind IN ('span', 'sb')),
    token       TEXT NOT NULL,
    df          INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (corpus_kind, token)
);

-- 10. 紧凑 float32 二进制向量页表
CREATE TABLE IF NOT EXISTS embed_vectors (
    entity_kind TEXT NOT NULL CHECK (entity_kind IN ('span', 'sb', 'facet')),
    entity_id   TEXT NOT NULL,
    entity_ord  INTEGER NOT NULL DEFAULT 0,
    dim         INTEGER NOT NULL,
    text_sha256 TEXT NOT NULL,
    vec_f32     BLOB NOT NULL,  -- 严格等于 dim * 4 字节 little-endian float32
    PRIMARY KEY (entity_kind, entity_id)
);
CREATE INDEX IF NOT EXISTS idx_embed_vectors_kind_ord ON embed_vectors(entity_kind, entity_ord);

-- 11. 多模态零二进制外链附件槽表（STRICT）
CREATE TABLE IF NOT EXISTS span_assets (
    span_id     TEXT NOT NULL REFERENCES spans(span_id) ON DELETE CASCADE,
    asset_ord   INTEGER NOT NULL DEFAULT 0,
    sha256      TEXT NOT NULL,
    mime_type   TEXT NOT NULL DEFAULT '',
    uri         TEXT NOT NULL DEFAULT '',
    page_idx    INTEGER,
    bbox_json   TEXT,
    t_start_ms  INTEGER,
    t_end_ms    INTEGER,
    meta_json   TEXT NOT NULL DEFAULT '{}',
    is_sealed   INTEGER NOT NULL DEFAULT 0 CHECK (is_sealed IN (0, 1)),
    PRIMARY KEY (span_id, sha256, asset_ord)
) STRICT;
```

### 2.2 审计与离线睡眠懒加载表（`7` 张，常规搜索零加载）

| 表名 | 所属模块 | 职责与加载边界 |
|---|---|---|
| `audit_events` | `security.py`（独立 `audit.sqlite`） | 零明文防篡改 SHA-256 哈希链审计账本（记录写入、读取、导出、物理清零状态码与主体） |
| `stretches` | `stretch.py` | 睡眠期收口的 4 槽位认知段卡片（`slot_expectation / rupture / diagnosis / operator`） |
| `stretch_links` | `stretch.py` | 睡眠期派生连边：`SURFACE2_ANALOGY`（跨域同构）与 `CROSS_SESSION_BRIDGE`（同域跨会话桥接） |
| `rejected_stretch_pairs` | `stretch.py` | 睡眠期成对评判负账本，避免重复消耗 LLM 评测已否决段对 |
| `inspiration_materials` | `inspiration_trigger.py` | 主动灵感池（`PREFIX_HAZARD_CHECK` / `CROSS_DOMAIN_BRIDGE` / `SURFACE3_RECURRENCE_UPGRADE`）与原子租约状态机（`PENDING -> RESERVED -> CONSUMED | DISMISSED | EXPIRED | INVALIDATED_BY_SUPPORT`） |
| `rejected_inspirations` | `inspiration_trigger.py` | 窄作用域拒绝账本，防止同依据重复打扰 |
| `inspiration_meta` | `inspiration_trigger.py` | 睡眠灵感调度游标与元数据 |

> 注：`ProjectTree`（`project_tree.py`）与 `BitemporalA4RRuntime`（`bitemporal_a4r.py`）均为零表内存/按需派生结构，不占用额外 SQLite 表。

---

## 三、关键治理语义的事务执行契约

### 3.1 `forgets` 物理封存与多属性 `standing` 外科防连坐

当新提交块 `N_tomb` 含有 `forgets: ["N_old"]` 或 `forgets: ["SELF"]` 时：

1. **常规单事实 / 非 `standing` / 全局清空遗忘**：将 `N_tomb` 与目标 `N_old` 置为 `lifecycle = 'archived'`，写入 `governance_edges(edge_kind = 'forgets')`；收集归档块绑定切片及同会话紧邻配对响应轮（含 `"SELF"` 遗忘时的紧邻前驱隔离），剔除仍被活跃块保护的切片后置 `spans.is_sealed = 1`（及对应 `span_assets.is_sealed = 1`）。
2. **多属性 `standing` 外科防连坐保护（`store.py` + `colocated_redaction.py`）**：当窄遗忘指令仅指向承载多项长期属性的 `standing = 1` 块（如复合人设卡）中的单一子项时，目标 `standing` 块保持 `active` 不整块归档，同时记录局部遗忘关系，在读出副本中经 `build_partial_forget_redactors` 精准遮罩被忘子项的摘要与原话片段，既保留其余未忘长期属性，又严守被忘子项零泄漏。
3. **共置兄弟切片局部脱敏**：若单个切片同时承载被忘实体与活跃兄弟实体，底层 `is_sealed = 0` 保留切片原样，读出副本自动做边界精确 `[REDACTED]` 局部遮罩。

### 3.2 `updates`、`retracts`、`settles` 与 `contradicts`

- **`updates` / `retracts`**：均沿 `src_id -> dst_id` 记录；`updates` 表示世界状态单向推进，`retracts` 表示前文勘误或否定。两者严禁与 `contradicts` 同时作用于同一对节点（由自检 4 强制兜底）。
- **`settles`**：由后续事实闭合先前 `happened = 'open'` 的亮侧计划/意图；记忆侧可见，D4 读出严守 `LCE_FROZEN §4.1` 零状态戳外露。
- **`contradicts`**：冲突双方均保持 `active` 双活（绝不写入 `updated_by`）；D4 读出将可见连通分量（`>= 2` 块）归入一等 `[CONFLICT]` 容器按时间序并列呈现双方原话。

### 3.3 紧凑二进制向量页与增量热启动加载

- `embed_vectors.vec_f32` 直接以 little-endian `float32`（`dim * 4` 字节）落盘，按 `ORDER BY entity_ord` 顺序扫描可在数十毫秒内通过 `np.frombuffer` 重建连续向量矩阵，无需外部向量数据库进程。
- 切换编码器（例如从默认 `BAAI/bge-small-zh-v1.5` 切至多语种 `BAAI/bge-m3`）时，必须使用 `scripts/reembed_truespan_sqlite.py` 在单事务内全量重算 `embed_vectors` 与 `schema_meta.corpus_mean_f32`，严禁混算不同编码器向量。

---

## 四、存量库幂等升级与从 Gen-1 零停机迁移

### 4.1 TrueSpan 存量库原地幂等演进

`SQLiteTrueSpanRepository` 初始化连接时自动执行无损幂等迁移（不增表、不损旧数据）：
- 若旧库 `spans` 缺 `time_given` 列，自动 `ALTER TABLE spans ADD COLUMN time_given ...` 并按非空 `timestamp` 回填；
- 若旧库 `semantic_blocks` 缺 `happened` 列，自动 `ALTER TABLE semantic_blocks ADD COLUMN happened TEXT NOT NULL DEFAULT 'unknown'`；
- 若旧库 `governance_edges` 的 `CHECK` 约束不含 `'retracts'` 或 `'settles'`，在同一事务内原子重建表并无损搬迁全部历史边与索引。

### 4.2 从 `MR-Mem v0.1.0-gen1` 影子迁移

对旧版 Gen-1（`lines.sqlite` / JSON）严禁原地覆写，采用三阶段影子迁移（`scripts/migrate_mrmem_vector_to_truespan.py`）：
1. **离线影子构建**：导入历史轮次与节点至独立 `.shadow` 库，按编码器批量预热 `embed_vectors` 与 `token_df`；
2. **双读校验**：执行第五节全部 5 项 `verify_integrity()` 自检（全 `0`）并抽样对比读出；
3. **原子切换**：`PRAGMA wal_checkpoint(TRUNCATE)` 后 `os.replace` 替换正式库，原 Gen-1 备份只读留存至少 14 天以支持秒级回滚。

---

## 五、在线热备与五项数据不变量自检 SQL（`verify_integrity()`）

日常热备份严禁直接拷贝正在写入的 `.sqlite` + `-wal` 裸文件，统一使用 SQLite 事务一致性快照：

```sql
VACUUM INTO '/var/backups/mrmem/truespan_v41_snapshot_YYYYMMDD.sqlite';
```

每次冷启动灌库完成、迁移切流前、`/health` 探针与睡眠整合后，`SQLiteTrueSpanRepository.verify_integrity()` 执行以下 **5 项精确不变量自检**（与 `src/mr_mem_aml/truespan/storage_sqlite.py` 逐字对齐，全部必须等于 **`0`**）：

```sql
-- 自检 1 (leaked_active_bindings)：活跃块严禁绑定已被物理封存的墓碑切片（期望 = 0）
SELECT COUNT(*) AS c
FROM sb_span_bindings b
JOIN semantic_blocks sb ON sb.global_id = b.global_id
JOIN spans sp ON sp.span_id = b.span_id
WHERE sb.lifecycle = 'active' AND sp.is_sealed = 1;

-- 自检 2 (oversized_atomic_sbs)：16 片人为硬上限已随 Forward Immutable SB 契约退役，保留键名兼容返回 0
SELECT 0 AS c;

-- 自检 3 (illegal_self_loops)：治理边严禁自环（forgets 自撤回除外，期望 = 0）
SELECT COUNT(*) AS c
FROM governance_edges
WHERE src_id = dst_id
  AND edge_kind IN ('after', 'updates', 'contradicts', 'retracts', 'settles', 'stage_d_sibling');

-- 自检 4 (updates_contradicts_collision)：双活 contradicts 严禁与单向 updates / retracts 共存于同一对节点（期望 = 0）
SELECT COUNT(*) AS c
FROM governance_edges e1
JOIN governance_edges e2
  ON ((e1.src_id = e2.src_id AND e1.dst_id = e2.dst_id)
      OR (e1.src_id = e2.dst_id AND e1.dst_id = e2.src_id))
WHERE e1.edge_kind = 'contradicts' AND e2.edge_kind IN ('updates', 'retracts');

-- 自检 5 (corrupted_vector_blobs)：所有已落盘向量字节数必须严格等于 dim * 4（期望 = 0）
SELECT COUNT(*) AS c
FROM embed_vectors
WHERE length(vec_f32) <> (dim * 4);
```
