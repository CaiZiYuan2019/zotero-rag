# ZoteroRAG 使用手册

## 目录

1. [环境准备](#1-环境准备)
2. [配置说明](#2-配置说明)
3. [命令行接口 (CLI)](#3-命令行接口-cli)
4. [建库流程](#4-建库流程)
5. [检索接口](#5-检索接口)
6. [HTTP API](#6-http-api)
7. [MCP 工具](#7-mcp-工具)
8. [备份与恢复](#8-备份与恢复)
9. [监控与诊断](#9-监控与诊断)
10. [典型工作流](#10-典型工作流)
11. [架构说明](#11-架构说明)

---

## 1. 环境准备

### 1.1 系统要求

- Python >= 3.11
- 已有的 RAG 库可以在 Zotero Desktop 关闭时使用。首次扫描需要可读的 Zotero 数据目录。实时读写个人库才需要启动桌面端。详见[接入、阅读与迁移方案](ZOTERO_READING_RECORDS.md)。
- Conda 环境（推荐，项目默认使用 `.conda`）

#### 哪些操作要开着 Zotero

| 操作 | 需要 Zotero 运行吗 | 数据来源和注意事项 |
|---|---|---|
| `status`、`doctor`、启动 RAG 的 MCP 或 HTTP 服务、元数据和集合查询、全文检索、向量检索、读取文档 | 否 | 使用 RAG 账本、正文和索引。云端查询向量仍需要网络和相应密钥 |
| 默认检索的 `reading_hints`、`reading search`、`reading get`、`POST /search/reading-records` | 否 | 取上次手动刷新的本地快照。未刷新时没有提示，不能据此断言 Zotero 中没有批注 |
| `shadow-copy`、`scan`、审核、`reading role`、`ocr-plan`、原有不带 `--checked-parent` 的入库及其恢复 | 否 | 按操作读取本机 SQLite、账本或 PDF。OCR 和嵌入仍可能调用外部服务 |
| `reading check`、`reading refresh`、`reading note` 和 `reading annotate` 的预演、MCP 实时检查和写入预演 | 是 | 读取本机个人库 Local API。预演不会新增记录 |
| `ingest start --checked-parent ...` 和这类任务的 `ingest resume` | 是 | 建计划和每次恢复时都实时复查父子关系及 PDF 摘要，未加 `--execute` 的恢复也会复查 |
| `reading note` 或 `reading annotate` 加 `--execute` | 是 | 另需本机授权的 `zotero-mcp` 和 `zotero-cli`。保持运行直至写后回读完成 |

#### 只检查桌面端和授权

需要实时操作时，在 Zotero 的「设置 → 高级」启用“允许此计算机上的其他应用程序与 Zotero 通信”，并保持桌面端运行。这里只访问 `127.0.0.1:23119`，无需向局域网或公网开放端口。无需为原来的 RAG 检索开启此选项。

```bash
zoterorag reading status
zoterorag reading status --check-write
```

第一条只检查个人库 API 的响应头，显示版本及 `read_ready`。默认的 `write_ready: null` 表示未检查。第二条还会核对本地 CLI 和当前服务的既有授权。它不会申请授权或试写。两条命令均可在建库前使用，不打开 RAG 账本，也不会启动 Zotero。请求的检查全部通过时退出码为 0，失败时为 1。

| `status` | 下一步 |
|---|---|
| `ready` | 可以继续所检查的操作。单篇入库还要用 `reading check` 核对目标附件 |
| `connection_refused`、`timeout` | 检查桌面端是否已打开、启动完成并允许本机通信。无法连接本身不能证明客户端已退出 |
| `api_unavailable`、`incompatible_api`、`http_error`、`invalid_response` | 检查本地 API 设置、端口和 Zotero 版本。阅读功能需要可确认服务器身份的 API v3 |
| `write_unavailable` | 读取可用。检查 `zotero-mcp authorize-local --status`、本机 CLI 及当前个人库的本地写授权 |

断连时实时操作会报错，已有快照保留。写后回读失败返回 `unverified`，先去 Zotero 核实，避免重复创建。不要为绕过断连而去掉受检计划的父键。实时检查通过后仍可能遇到 `waiting_for_sqlite`，说明新附件尚未在扫描源中可见，稍后手动重查。

### 1.2 安装

```bash
cd ZoteroRAG

# 核心依赖（状态管理、配置、CLI）
pip install -e .

# 本地 CLI、PDF、外部服务和 LanceDB
pip install -e ".[providers,pdf,lancedb]"

# 包含 HTTP 和 RAG MCP 的完整开发环境
pip install -e ".[api,mcp,providers,pdf,lancedb,dev]"

# 不打开运行时即可检查安装版本
zoterorag --version
```

### 1.3 初始化

```bash
# 创建运行时目录并初始化 state.sqlite
zoterorag init-state
```

以下用 `<data_dir>` 表示当前配置 `[paths].data_dir` 指定的目录。切换新库时保留原目录和原配置，先用 `--config` 验收新库，确认 `vectors list` 中的目录和文档数无误后再切换。长期运行的 MCP 与 HTTP 服务在启动时读取配置，切换后需要重启相关服务。
```
<data_dir>/
  state/state.sqlite          # 唯一任务账本
  shadow/zotero.sqlite        # Zotero 影子副本
  extract_cache/              # OCR 解析缓存
  normalized/                 # 标准化 Markdown / 图片 / chunk
  vector_store/<profile>/     # 向量库（每 profile 一个）
  embedding_cache/<profile>/  # embedding 响应缓存（可选）
```

---

## 2. 配置说明

### 2.1 主配置文件 (`config/config.toml`)

运行时默认读取 `config/config.toml`。`config/config.example.toml` 仅作为模板。

```toml
[paths]
zotero_db = "<ZOTERO_DB_PATH>/zotero.sqlite"     # Zotero 主库（只读）
zotero_storage = "<ZOTERO_STORAGE_PATH>/storage" # Zotero 附件存储（只读）
data_dir = "data"                                # 运行时数据根目录（相对于项目根目录）

[server]
host = "127.0.0.1"                               # API 监听地址
port = 8765                                       # API 端口
require_api_token = true                          # 是否要求 token 鉴权

[extract]
provider = "deepseek"                              # 新任务可选 deepseek 或 mineru
deepseek_concurrency = 15                          # 同一文档内并发处理的 DeepSeek 分段上限
deepseek_pages_per_request = 1000                  # 同时检查实际上传大小不超过 100 MiB
layout_target = 512                                # 新版 DeepSeek 布局的正文目标长度，按字符估算
layout_overlap = 64                                # 连续正文的重叠目标
split_large_pdfs = true                           # 是否自动拆分超大 PDF
max_pages_per_extraction = 200                    # 单次 MinerU 转换的最大页数
job_max_lifetime_seconds = 21600                  # 单个提取任务总寿命上限（秒，自 submitted_at 起算）
per_key_submit_concurrency = 1                    # 每把 MinerU key 允许的在途提交/轮询并发数
submit_min_interval_seconds = 1.5                 # 两次 MinerU 提交的最小间隔（秒，配额 50/min 的保护；0=不限）
harvest_workers = 2                               # 并发收割（poll/download）已提交提取任务的线程数
poll_max_per_minute = 600                         # MinerU 轮询滑动窗口上限（次/分钟，配额 1000/min；0=不限）
poll_interval_seconds = 30                        # 同一在途任务两次轮询的间隔（秒）
max_resubmit_attempts = 3                         # 单个提取任务的最大自动重提次数（跨轮累计，超限转人工裁决）

# 说明：
# - 当 PDF 页数超过 max_pages_per_extraction 且 split_large_pdfs=true 时，
#   系统会自动按页码范围（如 1-200, 201-400）拆分为多个 MinerU 任务提交，
#   本地合并结果后再标准化。
# - 自动拆分需要 PyMuPDF（fitz）读取 PDF 页数；未安装时该功能自动降级为单任务。
# - poll 超时（单轮预算 pages*6+30 秒，钳制在 30min～job_max_lifetime_seconds 之间）
#   不算失败：任务保持 running 并保留远端 batch id，下一轮继续 poll 原 batch，
#   不会重新提交（避免重复计费）；超过 job_max_lifetime_seconds 总寿命的任务转为
#   failed_manual_review，需人工裁决，不会自动重提。
# - Phase 2 并发提取：拆分后的全部分段先一次性提交（submit 全量），再由
#   harvest_workers 个线程并发收割；一把 key 只在单次 provider 调用期间持有，
#   M 把 key 可服务 N 个在途任务（N≫M，假设多把 key 属于同一 MinerU 账号，
#   可互相查询 batch；poll/download 优先使用提交该任务的 key，取不到才退化
#   为任意可用 key）。
# - 错误分级：429/配额 → key 冷却数分钟、任务保持 running 下轮再试；
#   401/403 → key 长冷却，全部 key 失效则本轮中止且任务置 failed_retryable
#   （不会自动重提，待 key 恢复或人工处理）；
#   网络抖动/5xx → 不冷却，本轮内指数退避续试；远端 batch 真失败 →
#   failed_retryable 并自动重提，最多 max_resubmit_attempts 次（计数持久化在
#   任务 payload 中跨轮累计），超限转 failed_manual_review。

[vectors]
stale_embedding_batch_hours = 24                  # vectors prune 自动回收超过此时长仍卡 running 的嵌入批次
                                                  # （崩溃残留），转为 failed；新鲜 running 批次仍会阻止 prune

[ingest]
batch_publish = true                              # Phase 3 批量发布：一轮按 profile 合并一次发布（O(N²)→O(N) 复制）；
                                                  # false 回退为逐篇发布（旧行为）

[[embedding_profiles]]
name = "qwen3vl_cloud_2560_text"
provider = "dashscope"
model = "qwen3-vl-embedding"
dimension = 2560
modality = "text"
backend = "lancedb"                               # 默认向量后端
enabled = true
default_for_text = true
default_for_multimodal = false
batch_size = 16
query_role_mode = "instruction"
document_role_mode = "plain"
instruction_template = ""
image_policy = {}
embed_workers = 12
rate_limit = { requests_per_second = 26 }

[[embedding_profiles]]
name = "qwen3vl_cloud_2560_multimodal"
provider = "dashscope"
model = "qwen3-vl-embedding"
dimension = 2560
modality = "multimodal"
backend = "lancedb"                               # 默认向量后端
enabled = true
default_for_text = false
default_for_multimodal = true
batch_size = 16
query_role_mode = "instruction"
document_role_mode = "plain"
instruction_template = ""
image_policy = {}
embed_workers = 12
rate_limit = { requests_per_second = 26 }
```

项目对每个百炼客户端实例分别限制每秒 HTTP 尝试次数，重试也计入。并发线程可以同时等待返回，启动和空闲后只允许一个请求立即发出。12 个线程、每秒 26 次是本地跑批的起点。并行启动多个进程或多个实例时速率会叠加。若出现 429，先按服务分别记录并发数、请求数、返回状态和用量，再调低速率或并发。单凭 429 无法判断具体触发了哪种额度。改变这两项不会使已有向量失效。

### 2.2 API 密钥文件 (`.env`)

```bash
# 默认 DeepSeek 富布局 OCR，安装 providers 和 pdf 两组依赖
DEEPSEEK_KEY=your_deepseek_key

# 选择 MinerU 时的 PDF 提取密钥（支持多 key 轮询）
# 写法 A：单 key
MINERU_KEY=your_mineru_api_key

# 写法 B：同一变量内用逗号分隔多个 key（key 中不能包含逗号或空格）
MINERU_KEY=your_mineru_api_key,your_second_key

# 写法 C：独立变量（可与其他写法混用）
# MINERU_KEY_2=second_key
# MINERU_KEY_BACKUP=third_key

# 百炼 Qwen Embedding
BAILIAN_KEY=your_bailian_api_key

# 可选：自定义 MinerU 端点
# MINERU_APPLY_UPLOAD_URL=https://mineru.example.com/api/v4/file-urls/batch
# MINERU_BATCH_RESULT_URL=https://mineru.example.com/api/v4/extract-results/batch/{batch_id}

# 可选：自定义 Embedding 端点
# DASHSCOPE_MULTIMODAL_EMBEDDING_URL=https://custom.endpoint/embed

# 注意：BAILIAN_URL 不会被 embedding 模块使用（它通常指向 chat API）
```

多 key 会按轮询使用，并在某个 key 触发限流/失败时自动冷却。可用 `zoterorag providers status --env .env` 查看已读取的 key 数量与状态。

### 2.3 API 鉴权 Token

```bash
# 设置环境变量即可启用 token 鉴权
export ZOTERORAG_API_TOKEN="your-secret-token"
```

注意：`ZOTERORAG_API_TOKEN` 目前只从 `os.environ` 读取，不会从项目 `.env` 文件加载。如需通过 `.env` 管理，请在启动服务前用 `source .env` 或等价方式将其导入当前 shell 环境。

- 不设置时：仅允许 loopback (`127.0.0.1`, `::1`, `localhost`) 访问。
- `require_api_token=false` 且未设置 token 时：非 loopback 仍会被拒绝。

---

## 3. 命令行接口 (CLI)

### 3.1 全局参数

```bash
zoterorag --config path/to/config.toml <command>
```

所有命令输出 JSON，方便脚本解析。

### 3.2 命令索引

| 命令 | 用途 | API调用 |
|------|------|---------|
| `init-state` | 初始化运行时目录和 state.sqlite | 无 |
| `status` | 全局状态摘要 | 无 |
| `serve` | 启动 FastAPI 控制服务器 | 无 |
| `doctor` | 非侵入式诊断 | 无 |
| `progress` | 详细建库进度 | 无 |
| `shadow-copy` | 创建 Zotero 影子副本 | 无 |
| `scan` | 影子复制 + 扫描分类 | 无 |
| `reading status [--check-write]` | 只检查桌面端连通性和可选的既有本地写授权 | 本机 Local API |
| `reading check/refresh` | 实时对照或手动刷新阅读快照 | 本机 Local API |
| `reading role/search/get` | 确认本机 PDF 角色或查询已有阅读快照 | 无 |
| `reading note/annotate` | 新增计划，显式 `--execute` 时调用本机 Zotero CLI 并回读 | 本地 |
| `ocr-plan` | 只读估算页数、请求、费用与可重放缓存 | 无 |
| `providers status` | 检查外部 API 配置 | 无 |
| `models list/activate` | 管理 embedding 配置文件 | 无 |
| `vectors list/verify` | 查看/校验向量索引 | 无 |
| `jobs list/show` | 查看流水线作业 | 无 |
| `ingest start/pause/resume/cancel` | 建库流水线控制 | `--execute` 时 |
| `review list/include/exclude/explain` | 人工审核管理 | 无 |
| `attachments` | 列出附件扫描结果 | 无 |
| `documents list/show` | 查看文档记录 | 无 |
| `search-metadata` | 元数据搜索（作者/年份/集合/BM25 等） | 无 |
| `search-fulltext` | 全文搜索（短语/前缀/BM25） | 无 |
| `list-collections` | 列出已同步的 Zotero 集合 | 无 |
| `search-by-collection` | 在指定集合（文件夹）内检索 | 无 |
| `resync-metadata` | 增量回填书目元数据/集合/FTS（不重跑 MinerU/嵌入） | 无 |
| `search-vector` | 向量搜索 | 默认使用 Qwen3-VL |
| `backup create/list/verify/restore` | 备份管理 | 无 |
| `extract dry-run/jobs/recovery-plan` | 提取作业管理 | `dry-run`(真实) |
| `normalize markdown/list/chunks` | 标准化管理 | 无 |
| `embed index-normalized/batches` | 嵌入管理 | 默认使用 Qwen3-VL |
| `reembed` | 向量重建 | `--execute` 时 |
| `inspect-shadow` | 直接查看影子库 | 无 |

---

## 4. 建库流程

### 4.1 流程概览

```
         ┌─────────────── 本地只读 ───────────────┐
         │                                          │
    shadow-copy ──→ scan ──→ review ──→ ingest     │
         │            │         │           │       │
    Zotero只读   自动分类   人工审核    plan/execute │
    SQLite备份   翻译检测   include/     │           │
                           exclude      ↓           │
         └───────────────────────────────┘           │
                                                    │
         ┌──────────── 外部API调用 ────────────┐     │
         │                                      │     │
         extract ──→ normalize ──→ embed ──→ index  │
         MinerU       Markdown     Qwen    LanceDB   │
         API v4       标准化      DashScope 或SQLite │
                      chunk切分               │     │
                     图片衍生物               ↓     │
                                             向量库  │
         └──────────────────────────────────────┘
```

### 4.2 首次建库

#### 步骤 1：扫描 Zotero

```bash
# 一键完成：复制影子库 + 扫描所有附件 + 自动分类
zoterorag scan

# 分步执行：
zoterorag shadow-copy              # 只做影子复制
zoterorag scan --no-refresh-shadow # 使用已有影子库扫描

# 测试用：限制扫描数量
zoterorag scan --limit 10
```

扫描会将 Zotero 的 SQLite 主库和存在的 WAL 一起复制到临时目录，核对复制前后及副本的摘要，再从副本读取已提交的内容。遇到活动回滚日志或复制期间源文件变化会重试。超时时保留原影子库，等 Zotero 完成写入后再扫描。影子库反映的是已经落盘的内容，桌面端刚出现的条目可能仍需等一会儿。

**分类结果说明：**

| 分类 | 含义 | 后续行为 |
|------|------|---------|
| `included_auto` | 普通 PDF，可以建库 | 默认进入 ingest |
| `needs_review` | 双语/翻译 PDF，需人工确认 | 需人工审核 |
| `report_only` | Word/HTML/非PDF附件 | 不参与建库，仅报告 |
| `orphan_metadata_only` | 无父条目 PDF | 默认不转换 |
| `missing_file` | 文件不存在 | 标记缺失 |
| `included_manual` | 人工纳入 | 仍检查 PDF 角色 |
| `excluded_manual` | 人工排除 | 不参与建库 |

**翻译 PDF 自动检测规则：**
- 强信号包括 `_zh-CN_dual.pdf`、`_dual_DeepSeek.pdf`、`_dual (2).pdf`、`双语`、`中英对照` 和 `Scholaread`。扫描和正文入库前都会检查常见双语文件名。旧账本中的人工纳入决定仍需通过角色检查。
- 逐段对照版可能没有翻译后缀。同一条目有多份 PDF 时抽查页面，确认是双语件后用 `reading role --attachment-key <DUAL_KEY> --role bilingual` 保护它。页序不一致时省略原版配对键，批注仍可跳回阅读件自身。
- 弱信号：`Immersive`, `沉浸式`（不单独触发排除，仅标记）
- 同一条目有普通 PDF + 双语 PDF：默认普通 PDF 建库，双语 PDF 进入 review
- 只有双语 PDF 时，可刷新和检索阅读记录，待原版到位后再入正文。确认 `bilingual` 后，即使人工审核为纳入也会被阻止。

#### 步骤 2：人工审核

```bash
# 查看待审核列表
zoterorag review list

# 解释某条附件的分类理由（含策略说明和建议操作）
zoterorag review explain --attachment-key <KEY>

# 按意图二选一
zoterorag review include --attachment-key <KEY> --reason "已核对确为原件"
zoterorag review exclude --attachment-key <KEY> --reason "仅留在 Zotero 本地，不入正文库"

# 规则在下次扫描时应用。影子库已与 Zotero 一致时可复用
zoterorag scan --no-refresh-shadow
zoterorag review explain --attachment-key <KEY>
zoterorag ocr-plan --zotero-key <KEY>

# 角色独立于审核。先确认原件，再按需配对同版同页的双语件
zoterorag reading role --attachment-key <PDF_KEY> --role original
zoterorag reading role --attachment-key <DUAL_KEY> --role bilingual --original-attachment-key <PDF_KEY>
```

若新增或替换过附件，先用完整的 `zoterorag scan` 获取最新元数据。检查排除结果时使用 PDF 附件键，确认 `classification` 为 `excluded_manual`，单附件 OCR 计划为 0 页。审核按附件键保存，新附件键需要单独审核。排除规则控制后续正文入库，不会删除 Zotero 原件，也不会清理历史正文、向量或备份。

#### 步骤 3：制定建库计划

```bash
# 单篇先检查，再为选定原版生成计划。遇到 waiting_for_sqlite 时稍后复查
zoterorag reading check --parent-key <PARENT_KEY>
zoterorag ocr-plan --zotero-key <PDF_KEY> --details
zoterorag ingest start --zotero-key <PDF_KEY> --checked-parent <PARENT_KEY>

# 以下为原有离线计划方式，均不访问 Zotero Local API
zoterorag ingest start --mode incremental

# 全量计划仍可能复用已有缓存，独立重建见阅读与迁移方案
zoterorag ingest start --mode full

# 只看某篇文档
zoterorag ingest start --zotero-key <ATTACHMENT_KEY_OR_PARENT_KEY>

# 只建纯文本（跳过多模态 embedding）
zoterorag ingest start --text-only
```

计划输出每个文档的状态矩阵：
```json
{
  "document_id": "...",
  "title": "...",
  "stages": [
    {"stage": "extract",      "status": "pending"},
    {"stage": "normalize",    "status": "blocked"},
    {"stage": "embed:text",   "status": "blocked"},
    {"stage": "embed:multimodal", "status": "blocked"}
  ],
  "next_stage": "extract:pending"
}
```

阶段状态：
- `pending` — 需要执行
- `done` — 已完成，可跳过
- `blocked` — 依赖前置阶段完成
- `skipped` — 已跳过（如无多模态配置时跳过多模态 embedding）

#### 步骤 4：执行建库

单篇受检入库先核对步骤 3 输出的 `job.job_id`、唯一 PDF、页数、摘要和费用。使用同一个任务 ID 执行 `zoterorag ingest resume <JOB_ID> --execute`，恢复时桌面端需可用。若旧 Markdown 缺少提取任务、摘要不匹配，或已合并分片无法证明覆盖完整原文，受检增量计划会停止。先核对原始文件和提取记录，再决定是否重新规划。

下列命令沿用已有账本和文件直接执行，适用于已审核的离线工作流。它们不会复用上一步的受检任务。

```bash
# 完整流水线：按配置执行 OCR → Markdown/图片标准化 → Qwen 向量化
zoterorag ingest start --mode incremental --execute

# 只做文本 embedding（不调多模态）
zoterorag ingest start --text-only --execute

# 单篇文档
zoterorag ingest start --zotero-key <KEY> --execute
```

**执行流程：** extract → normalize → embed(text) → embed(multimodal)

**容错机制：** 单篇文档失败不影响其他文档；最终状态四态：`completed`（全部成功）、`completed_with_errors`（有硬失败）、`blocked`（无硬失败但有文档的远端提取仍在进行，下轮继续，不产生截断内容）、`failed`（任务级中止，如连续 5 篇同类异常的熔断或意外崩溃）。blocked 的文档不会被归一化/嵌入，不会以残缺分段充全文。

### 4.3 增量更新

```bash
# 重新扫描 Zotero（检测新增/修改/删除的附件）
zoterorag scan

# 按账本检查可复用的提取、标准化和嵌入阶段，执行缺失的工作
zoterorag ingest start --mode incremental --execute
```

增量计划可以复用已有正文。扫描到文件变化并不保证自动重做 OCR。换版或替换原件时先用受检单篇流程核对摘要和缓存来源。仅增加笔记、标注或双语阅读件时，可以单独刷新阅读快照。

### 4.4 断点续跑

建库过程可随时中断（Ctrl+C），每个文档每个阶段完成后写入 checkpoint。正常按 Ctrl+C 后，ingest / reembed 顶层作业会被标记为 `interrupted`；如果发生未预期异常，则标记为 `failed`。

```bash
# 查看卡住的作业
zoterorag jobs list --kind ingest --status running
zoterorag jobs list --kind ingest --status interrupted

# 暂停/恢复/取消
zoterorag ingest pause <JOB_ID>
zoterorag ingest resume <JOB_ID>
zoterorag ingest cancel <JOB_ID>

# 查看所有作业
zoterorag jobs list
zoterorag jobs show <JOB_ID>
```

**恢复方式：**

- `zoterorag ingest resume <JOB_ID>`：只重建计划（job 置回 planned），不执行。
- `zoterorag ingest resume <JOB_ID> --execute`：在原 job 上接管并真正执行，checkpoint 会跳过已完成的文档。可从 planned / paused / interrupted / failed / completed_with_errors / blocked 状态恢复；已 completed / cancelled 的 job 请改用 `ingest start`。
- 重新 `zoterorag ingest start --execute`：创建一个新 job，但已写入 checkpoint 的文档不会重复处理，也不会重复调用已完成的 API。

ingest 和 reembed 共用 `<data_dir>/state/ingest_runner.lock`。锁被占用时新任务会被拒绝。锁空闲时，旧的 `created` 或 `running` 任务会被标为 `interrupted`。网络中断时远端可能仍在处理，先核实本地响应、请求记录和实际计费，再决定是否恢复执行。

**各阶段恢复策略：**

| 中断点 | 恢复行为 |
|--------|---------|
| MinerU 已提交，未轮询 | 继续 poll |
| MinerU 已完成，未下载 | 继续 download ZIP |
| ZIP 已下载，未解压 | 继续解压 |
| 已解压，未标准化 | 继续 normalize |
| 已标准化，未向量化 | 继续 embed |
| 全部完成 | 跳过（不重复 API 调用） |
| 超大 PDF 部分 segment 完成 | 继续等待/重试未完成的 segment，全部下载后本地合并 |

**超大 PDF 分片续传：**

开启 `split_large_pdfs` 时，DeepSeek 默认整件上传，超过 `deepseek_pages_per_request`（默认 1,000 页）或 100 MiB 时按实际子文件体积拆分。MinerU 仍使用 `max_pages_per_extraction`（默认 200 页）。每片独立记录任务。`ingest resume <JOB_ID> --execute` 沿用已保存的分片边界，复用已完成分片。全部就绪后按原页序合并与标准化。

**表格验收**　将原 PDF 中带合并单元格的表与 `document.md`、`chunks.jsonl` 对照。DeepSeek 转换时把跨行标签带到每个数据行，跨列单元格保留空位。切块后检查续块的表头、组名、数值与页码。异常或冲突的合并标记保留原 HTML，需核对原页。已有 Markdown 不会随代码更新自动变化。原始响应完整时可以[离线重放](ZOTERO_READING_RECORDS.md#72-缓存可以先离线验证)，重放目录不会自动替换账本或向量。

**Embedding 去重**　标准流程按文档和模型配置核对批次及当前索引。已完成且匹配时返回 `reused_existing=true`。正文改动后，即使块数相同也应核对富布局批次，可能需要重新调用该文档的嵌入服务。

#### 复核已付费的异常页

1. 用 `ocr-plan --details` 只读核对 PDF 摘要、页数、分片与可重放缓存。若 `rejected_caches` 非空，先检查对应请求和响应。估算中的未命中页数可能包含已经付费的异常响应。
2. 遇到 `length`、明显漏识别、无法核实的布局框损坏或残留标记，保留原响应，任务进入 `failed_manual_review`，本地格式错误不会触发密钥冷却。按报错的物理页核对原件，尤其注意扫描图片页、横跨多行的表格和只有页眉的页面。
3. 已复核的整件缓存可以附带 `page_review.json`。重放核验清单中的文件摘要、来源 PDF、原请求和响应、页索引、修订正文和所用补页。使用账本估算或执行受检入库时，还会核对任务中的复核摘要。原始结束状态保留。缺失或不一致的复核材料不能绕过截断检查。当前支持读取已有复核记录，补页与人工校阅需单独进行。
4. 替换了 PDF 时以新附件键和内容摘要重新预检。先确认原件完整、版本正确，再按单篇受检流程决定是否发给外部 OCR 和嵌入服务。旧文件的 OCR 不能复用到版本不同的新文件。

若 `text` 框有四个坐标字段但含非数字值，转换器会在同页 PDF 文字层中核对整段正文。统一 Unicode 组合形式、空白及部分连字符，合并换行断开的单词，保留大小写、数值符号和区间。只有唯一匹配才保留段落与物理页，标记 `source=pdf_verified_text_no_bbox`，坐标留空。这条恢复规则不适用于图像、表格或没有可核对文字层的扫描件。

### 4.5 从已有解析结果重建向量库

切换 embedding 模型或向量维度时，只需重建向量：

```bash
# 先看计划
zoterorag reembed --from-normalized --profile new_model --plan-only

# 全量重建文本向量（真实 Qwen API）
zoterorag reembed --from-normalized --profile new_model --execute

# 限制范围
zoterorag reembed --from-normalized --profile new_model --document-id <ID> --execute

# 强制重建（忽略已有 checkpoint）
zoterorag reembed --from-normalized --profile new_model --execute --force

# 测试用（存根 provider，不调 API）
zoterorag reembed --from-normalized --profile new_model --execute --allow-stub-provider
```

**Profile hash 变更检测：** 当 embedding 模型的配置（name/provider/model/dimension/modality/instruction_template/image_policy）发生变化时，系统自动检测并标记需要重建的文档。

### 4.6 手动分步执行

```bash
# 1. 演练单篇提取（本地 stub）；真实提取使用 ingest start --execute
zoterorag extract dry-run --pdf /path/to/paper.pdf

# 2. 标准化 OCR 输出（传入 extract 目录内的 full.md）
zoterorag normalize markdown \
  --markdown mineru_output/full.md \
  --document-id DOC001

# 3. 嵌入单篇（默认 Qwen3-VL）
zoterorag embed index-normalized \
  --profile qwen3vl_cloud_2560_text \
  --document-id DOC001

# 4. 查看嵌入批次
zoterorag embed batches --profile qwen3vl_cloud_2560_text
```

### 4.7 管理 embedding 模型

```bash
# 列出所有配置的模型
zoterorag models list

# 激活文本搜索的默认模型
zoterorag models activate --profile qwen3vl_local_4096 --mode text

# 激活多模态搜索的默认模型
zoterorag models activate --profile qwen3vl_cloud_2560_multimodal --mode multimodal
```

**原则：** 单次查询只使用一个 embedding profile，不跨模型混合 score，不合并不同维度的向量。

---

## 5. 检索接口

### 用 Codex 查本地库

[ZoteroRAG Research](../skills/zoterorag-research/SKILL.md) 使用项目 CLI、脚本与文件检索。以默认的 Codex 技能目录为例，在仓库根目录执行以下 PowerShell 命令可首次安装。已安装时按需同步同名文件，保留本地定制。

~~~powershell
$skills = if ($env:CODEX_HOME) { Join-Path $env:CODEX_HOME 'skills' } else { Join-Path $HOME '.codex/skills' }
New-Item -ItemType Directory -Force -Path $skills | Out-Null
Copy-Item -LiteralPath './skills/zoterorag-research' -Destination $skills -Recurse
~~~

例如，调用 `$zoterorag-research` 在指定集合中按作者和年份筛选，逐篇查找某个方法的原句，按 PDF 物理页给出链接。复杂条件可通过 `inspect-sqlite --sql` 或 Python 的只读连接筛选，再对 `normalized_artifacts.document_md` 运行 `rg`。具体见[本地查询、精简响应与回取](../skills/zoterorag-research/references/local-retrieval.md)。普通检索会初始化 RAG 运行时。要求账本零写入时，只用独立检查命令、只读连接和文件。

实时书目及写入使用上游 Zotero MCP 或 Zotero CLI，详见[阅读记录和单篇入库](../skills/zoterorag-research/references/zotero.md)。本项目第 7 节的 RAG MCP 是可选的检索入口，使用技能不要求注册该服务。

### 检索范围和书目同步

元数据、全文和向量检索互不自动回退或混合。需要交叉验证时由调用方分别查询。

`score` 一律**越大越相关**（含 `sort_by=bm25`；内部对 FTS5 `bm25()` 取负）。

首次使用新元数据能力前，建议同步一次书目与集合（只改 `state.sqlite` / FTS，不触发 MinerU 或嵌入）：

```bash
# 复用现有影子库并重建 attachments_fts
zoterorag resync-metadata --no-refresh-shadow --rebuild-fts

# 若需从当前 Zotero 重新复制影子库再扫描
zoterorag resync-metadata --rebuild-fts
```

### 5.1 元数据搜索（无需 embedding）

FTS5 覆盖：title、authors、abstract、DOI、publication_title、tags、collections、url、date、keys 等。  
默认排序为自定义加权分（`sort_by=score`）；可选 BM25。

```bash
# 基础关键词（AND；大小写不敏感）
zoterorag search-metadata "transformer attention"

# 限定分类
zoterorag search-metadata "CRISPR" --classification included_auto

# 作者 + 年份范围 + 集合过滤（collection 填 list-collections 得到的 key）
zoterorag search-metadata "Vater" \
  --author Vater \
  --date-from 1997 --date-to 1997 \
  --collection 26TP7I8G \
  --limit 20

# BM25 排序（越大越好）
zoterorag search-metadata "glutaraldehyde" --collection 26TP7I8G --sort-by bm25

# 查询语法：短语 / 前缀 / OR；空查询 + 过滤器走纯过滤路径
zoterorag search-metadata "\"organ of Corti\"" --collection 26TP7I8G
zoterorag search-metadata "glutar*" --match-mode any --sort-by bm25
zoterorag search-metadata "" --author Nakajima --date-from 1971 --date-to 1971
```

常用参数：

| 参数 | 说明 |
|------|------|
| `--author` | 作者子串过滤（可重复） |
| `--collection` | 集合 key 过滤（可重复；走关联表，不是 JSON LIKE） |
| `--tag` / `--item-type` / `--doi` / `--publication-title` | 精确或字段过滤 |
| `--date-from` / `--date-to` | 优先按规范化日期比较（脏日期可能漏召） |
| `--sort-by` | `score`（默认）/ `bm25` / `date` / `date_added` / `title` |
| `--sort-order` | `asc` / `desc` |
| `--match-mode` | `all`（默认 AND）/ `any`（OR） |

方法学词汇（如戊二醛）常不在标题或摘要中，元数据无命中时可改用全文检索。极短词（如 `GA`）容易命中 GABA 等无关词。元数据子串回退时 `bm25` 分数为 0，可用 `--sort-by score` 或改用完整词 `glutaraldehyde`。

### 5.2 集合（文件夹）分区检索

```bash
# 列出已同步集合
zoterorag list-collections
zoterorag list-collections --tree

# 在集合内搜索（默认不含子集合）
zoterorag search-by-collection 26TP7I8G --query "Vater 1997" --limit 20
zoterorag search-by-collection 26TP7I8G --query "glutaraldehyde" --sort-by bm25

# 含子集合；无 query 时按过滤器列出该分区附件
zoterorag search-by-collection 26TP7I8G --include-children --query "bat"
zoterorag search-by-collection 26TP7I8G --limit 50
```

集合过滤只使用 `attachment_collections` 关联表；同一文献可同时属于多个集合。

### 5.3 全文搜索（无需 embedding）

在已标准化的分块上检索。支持与元数据相同的短语、前缀和排除词，以及 `--sort-by bm25`。`--match-mode any` 时，排除词作用于所有备选词。例如以下查询保留含任一关键词且不含 survey 的分块。

```bash
zoterorag search-fulltext "pollen tube guidance"
zoterorag search-fulltext "attention memory -survey" --match-mode any
zoterorag search-fulltext "LUREs" --chunk-type text
zoterorag search-fulltext "figure 3" --chunk-type image

# 方法学术语更适合全文；BM25 对比默认加权分
zoterorag search-fulltext "glutaraldehyde" --chunk-type text --sort-by bm25 --limit 10
zoterorag search-fulltext "戊二醛" --chunk-type text --sort-by score
zoterorag search-fulltext "\"glutaraldehyde fixation\"" --match-mode all --sort-by bm25
```

| 参数 | 说明 |
|------|------|
| `--chunk-type` | `text` / `image` |
| `--sort-by` | `score`（默认）/ `bm25` |
| `--match-mode` | `all` / `any` |

FTS 无命中时回退到字面子串匹配，仍应用文档、分块类型、必选词和排除词过滤。此时全文结果使用自定义分数。% 和 _ 按普通字符匹配。

### 5.4 向量搜索

**文本搜索（纯文字检索）：**

```bash
# 存根 provider（无 API 调用，用于测试）
zoterorag search-vector "defensin LURE pollen" --mode text --embedding-provider stub

# 真实 Qwen API（调用 DashScope）
zoterorag search-vector "defensin LURE pollen" \
  --mode text \
  --embedding-provider qwen3vl \
  --top-k 10

# 指定 profile
zoterorag search-vector "query" \
  --mode text \
  --profile qwen3vl_cloud_2560_text \
  --embedding-provider qwen3vl

# LLM 消费者模式（不返回图片）
zoterorag search-vector "query" \
  --mode text \
  --consumer llm_text \
  --image-return none
```

**多模态搜索（文本+图片）：**

```bash
# 纯文本查询 + 多模态 profile
zoterorag search-vector "cell signaling pathway" \
  --mode multimodal \
  --embedding-provider qwen3vl

# 文本 + 图片文件查询
zoterorag search-vector "similar figures to this" \
  --mode multimodal \
  --query-image-file /path/to/query_image.png \
  --consumer manual \
  --image-return file_ref

# 文本 + base64 图片查询
zoterorag search-vector "similar to this diagram" \
  --mode multimodal \
  --query-image-base64 $(base64 query.png) \
  --consumer llm_multimodal \
  --image-return base64 \
  --max-images 3 \
  --max-image-bytes 524288
```

### 5.5 Consumer 与 Image Return 规则

| consumer | 含义 | 图片行为 |
|----------|------|---------|
| `manual` | 人工查看 | 返回本地文件路径 |
| `llm_text` | 纯文本 LLM | **强制无图片**（最安全） |
| `llm_multimodal` | 多模态 LLM | 按 `image_return` 参数返回 |

| image_return | 含义 | 限制 |
|-------------|------|------|
| `file_ref` | 返回本地安全文件路径或 MCP resource id | 不返回 base64 |
| `base64` | 返回 base64 编码图片 | 受 `max_images`、`max_bytes` 限制 |
| `none` | 只返回图注和文本上下文 | 无图片数据 |

**输出安全保证：**
- 纯文字检索（`mode=text`）**永不**返回图片文件/base64/图片 URL
- 图片命中仅以文本形式报告：`has_images=true`, `image_count`, 图注文本
- `consumer=llm_text` 强制降级为纯文字输出

---

## 6. HTTP API

### 6.1 启动服务

```bash
# 默认 127.0.0.1:8765
zoterorag serve

# 自定义地址和端口
zoterorag serve --host 0.0.0.0 --port 9999

# 仅做预检（不启动服务）
zoterorag serve --check
```

### 6.2 端点列表

#### 系统

| 方法 | 路径 | 鉴权 | 说明 |
|------|------|------|------|
| GET | `/health` | 无 | 健康检查 |
| GET | `/status` | 有 | 运行时状态 |
| GET | `/diagnostics` | 有 | 非侵入式诊断 |
| GET | `/providers/status` | 有 | 外部 API 配置状态 |

#### 模型管理

| 方法 | 路径 | 鉴权 | 说明 |
|------|------|------|------|
| GET | `/models/embedding` | 有 | 列出 embedding 模型 |
| POST | `/models/embedding/activate` | 有 | 设置默认模型 |

#### 向量索引

| 方法 | 路径 | 鉴权 | 说明 |
|------|------|------|------|
| GET | `/vectors` | 有 | 列出向量索引 |
| GET | `/vectors/{profile_name}/verify` | 有 | 校验索引完整性 |

#### 建库控制

| 方法 | 路径 | 鉴权 | 说明 |
|------|------|------|------|
| POST | `/scan` | 有 | 影子复制 + 扫描分类 |
| POST | `/ingest/start` | 有 | 创建/执行建库作业 |
| POST | `/ingest/pause` | 有 | 暂停作业 |
| POST | `/ingest/resume` | 有 | 仅重新规划，受检作业同时复查 Zotero。实际执行需 CLI `ingest resume <JOB_ID> --execute` |
| POST | `/ingest/cancel` | 有 | 取消作业 |

入库与向量重建请求中的 `execute`、`include_multimodal`、`force`、`allow_stub_provider` 使用 JSON 布尔值 `true` 或 `false`。传入字符串 `"false"`、数字或 `null` 会返回 HTTP 400。按需传入非空的 `zotero_key` 和 `checked_parent`，无需指定范围时省略字段。`/ingest/resume` 拒绝 `execute: true`。

#### 审核

| 方法 | 路径 | 鉴权 | 说明 |
|------|------|------|------|
| POST | `/review/include` | 有 | 手动纳入 |
| POST | `/review/exclude` | 有 | 手动排除 |
| GET  | `/review` | 有 | 查看审核规则和候选项 |
| GET  | `/review/explain/{attachment_key}` | 有 | 分类解释 |

#### 文档和附件

| 方法 | 路径 | 鉴权 | 说明 |
|------|------|------|------|
| GET | `/attachments` | 有 | 列出附件 |
| GET | `/documents` | 有 | 列出文档 |
| GET | `/documents/{document_id}` | 有 | 文档详情（含 chunk） |

#### 搜索

| 方法 | 路径 | 鉴权 | 说明 |
|------|------|------|------|
| POST | `/search/metadata` | 有 | 元数据搜索（作者/日期/集合/BM25/`match_mode` 等） |
| GET/POST | `/search/collections` | 有 | 列出集合（`tree=true` 返回树） |
| POST | `/search/by-collection` | 有 | 集合内搜索（`include_children` 默认 false） |
| POST | `/search/fulltext` | 有 | 全文搜索（`sort_by`/`match_mode`） |
| POST | `/search/text` | 有 | 文本向量搜索 |
| POST | `/search/multimodal` | 有 | 多模态向量搜索 |
| POST | `/resync-metadata` | 有 | 回填书目元数据与 FTS（可选 `rebuild_fts`） |

#### 备份

| 方法 | 路径 | 鉴权 | 说明 |
|------|------|------|------|
| POST | `/backup/create` | 有 | 创建备份 |
| GET  | `/backup/list` | 有 | 列出备份 |
| POST | `/backup/restore-plan` | 有 | 备份恢复计划 |

#### 作业和进度

| 方法 | 路径 | 鉴权 | 说明 |
|------|------|------|------|
| GET | `/jobs` | 有 | 列出作业 |
| GET | `/jobs/{job_id}` | 有 | 作业详情 |
| GET | `/progress` | 有 | 详细进度 |
| GET | `/extract/jobs` | 有 | 提取作业列表 |
| GET | `/extract/recovery-plan` | 有 | 提取恢复计划 |
| GET | `/normalize/artifacts` | 有 | 标准化产物列表 |
| GET | `/normalize/chunks/{document_id}` | 有 | 文档 chunk 列表 |
| GET | `/embed/batches` | 有 | 嵌入批次列表 |

#### 分步操作

| 方法 | 路径 | 鉴权 | 说明 |
|------|------|------|------|
| POST | `/embed/index-normalized` | 有 | 索引单个标准化文档 |
| POST | `/reembed/plan` | 有 | 重建计划 |
| POST | `/reembed/from-normalized` | 有 | 执行向量重建 |

### 6.3 API 调用示例

```bash
# 健康检查
curl http://127.0.0.1:8765/health

# 状态查询
curl -H "Authorization: Bearer $ZOTERORAG_API_TOKEN" \
  http://127.0.0.1:8765/status

# 元数据 + 集合 + BM25
curl -X POST http://127.0.0.1:8765/search/metadata \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "glutaraldehyde",
    "collections": ["26TP7I8G"],
    "sort_by": "bm25",
    "limit": 10
  }'

# 集合内搜索
curl -X POST http://127.0.0.1:8765/search/by-collection \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "collection_key": "26TP7I8G",
    "query": "Vater 1997",
    "limit": 20
  }'

# 文本向量搜索
curl -X POST http://127.0.0.1:8765/search/text \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "pollen tube attraction mechanism",
    "top_k": 10,
    "consumer": "llm_text"
  }'

# 多模态搜索
curl -X POST http://127.0.0.1:8765/search/multimodal \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "query_text": "similar cell structure",
    "query_image": {"type": "file_path", "value": "/path/to/image.png"},
    "consumer": "llm_multimodal",
    "image_return": "file_ref",
    "max_images": 3
  }'

# 启动建库
curl -X POST http://127.0.0.1:8765/ingest/start \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "mode": "incremental",
    "include_multimodal": true,
    "execute": true
  }'
```

---

## 7. MCP 工具

### 7.1 工具列表

用 `zoterorag mcp` 或 `python -m zoterorag.mcp` 启动 stdio 服务。阅读工具只提供检查、快照查询和写入预演。

| 工具名 | 用途 | 图片安全 |
|--------|------|---------|
| `zotero_rag_check_parent` | 实时对照父条目、SQLite 和 RAG | 无图片 |
| `zotero_rag_search_reading_records` | 显式查子笔记与 PDF 批注，按 `record_key` 展开 | 无图片 |
| `zotero_rag_plan_reading_record` | 预演带 `[AI]` 前缀的新增记录 | 无图片 |
| `zotero_rag_inspect_state` / `zotero_rag_inspect_json` | 固定视图或传入数据的检查 | N/A |
| `zotero_rag_status` | 默认只查 RAG。传 `{"check_zotero": true}` 时附带 `zotero.read_ready` 和诊断信息，连接失败仍保留 RAG 状态 | N/A |
| `zotero_rag_list_models` | 列出 embedding 模型 | N/A |
| `zotero_rag_metadata_search` | 元数据搜索（作者/年份/集合/BM25 等） | 强制无图片 |
| `zotero_rag_list_collections` | 列出 Zotero 集合（可选树） | N/A |
| `zotero_rag_search_collection` | 在指定集合内搜索/列出 | 强制无图片 |
| `zotero_rag_search_text` | 多源文本搜索（元数据+全文+向量） | 强制无图片 |
| `zotero_rag_search_multimodal` | 多模态向量搜索 | 默认无图片 |
| `zotero_rag_get_document` | 获取文档详情 | 默认无图片 |

### 7.2 安全规则

- **`zotero_rag_search_text`**：始终使用 `consumer=llm_text`, `image_return=none`，**决不**返回图片内容
- **`zotero_rag_search_multimodal`**：默认 `consumer=llm_text`（无图片）；仅当显式声明 `consumer=llm_multimodal` 且请求 `file_ref` 或 `base64` 时才返回图片
- **`zotero_rag_get_document`**：默认 `consumer=llm_text`，只列文本块。显式按图像块 ID 查询可读图注，无图片路径
- **错误处理**：Rerank 错误作为警告返回而非崩溃；向量索引不可用时返回空结果 + 警告

### 7.3 多源搜索 (`zotero_rag_search_text`)

默认只启用 `include_vector=true`。另两路按需传 `include_metadata=true` 或 `include_fulltext=true`。可用来源如下。
- **metadata** — Zotero 条目元数据（标题/作者/摘要）
- **fulltext** — 标准化全文 chunk（FTS5，失败时 LIKE 回退）
- **text_vector** — 文本向量搜索（embedding API）


常规结果在 `metadata.retrieval_source` 标明来源。阅读记录只在响应级显示 `reading_hints` 计数。显式查询也可用 `POST /search/reading-records`。

文本和图文工具支持 `distinct_documents=true` 找论文、用 `document_id` 限定论文、用 `context_chars` 控制 JSON 字符数。可从前 20 条正文 40,000 字符、图文 15,000 字符开始。图文精简模式用 `image_return="none"`。需要时加 `preview_chars`，截断后用 `zotero_rag_get_document(document_id=..., chunk_id=...)` 核对。详见[检索实验与上下文](ZOTERO_READING_RECORDS.md)。

---

## 8. 备份与恢复

### 8.1 创建备份

`backup create` 只覆盖当前配置的 ZoteroRAG 运行时。`full` 包含影子库、账本、配置、OCR 缓存、标准化产物、嵌入缓存及向量库。Zotero 源库、`storage` 和项目 `.env` 需另行管理。重建前先停掉写入任务，另存 Zotero 数据目录并检查链接附件。若旧账本尚未升级，先在打开新版 CLI 之前备份，因为初始化可改变账本结构。复制活动 SQLite 时应获得包含已提交 WAL 内容的一致快照。

`--out` 的相对路径以配置的 `<data_dir>/backups/` 为根。以下 `.` 直接使用该目录。

```bash
# 快照备份（配置、state.sqlite、规则、manifest信息）
zoterorag backup create --mode snapshot --out .

# 当前 RAG 运行时全量备份
zoterorag backup create --mode full --out .
```

### 8.2 管理与恢复

```bash
# 列出备份
zoterorag backup list

# 使用创建结果中的 manifest_path 校验完整性
zoterorag backup verify <MANIFEST_PATH>

# 查看恢复计划（不执行）
zoterorag backup restore <BACKUP_ID> --pre-restore-out .

# 执行恢复（自动创建 pre-restore 快照）
zoterorag backup restore <BACKUP_ID> --pre-restore-out . --confirm
```

恢复前自动创建的 `snapshot` 不含向量库和原文缓存。需要完整回退时先单独保留当前运行时。恢复命令只识别项目内置的 `backup_manifest.json` 格式，不会自动还原配置或 Zotero 数据目录。另存的 ZIP 应按各自清单校验并解压到空目录，先验证再切换。

---

## 9. 监控与诊断

### 9.1 状态查看

```bash
# 全局摘要
zoterorag status

# 详细进度（含每个阶段的计数）
zoterorag progress

# 不带 ingest plan 的进度
zoterorag progress --no-ingest-plan
```

进度报告包含：
- **全局**：总文档数、待处理、已完成、失败、review、跳过
- **文档级**：当前阶段、页数、图片数、chunk 数
- **MinerU**：key alias、batch id、状态、poll 次数
- **Embedding**：profile、文本/图片 batch、成功/失败
- **Index**：后端类型、写入行数、校验结果

### 9.2 诊断

```bash
# 非侵入式诊断
zoterorag doctor

# 含向量索引校验
zoterorag doctor --verify-vectors

# 含向量存储自检（在临时目录测试）
zoterorag doctor --self-test-vector-store
```

`doctor` 检查账本和 WAL 模式、Zotero 源路径、已有影子库、向量索引注册信息、访问策略以及项目根目录的 `.env`。LanceDB 以目录为单位，SQLite 以文件为单位。用 `--verify-vectors` 核对索引实际内容。诊断不会访问云端，也不会探测 Zotero 桌面 API。实时连接另用 `reading status` 检查。

### 9.3 Provider 检查

```bash
zoterorag providers status
# 输出 DeepSeek 和 Qwen 的配置状态以及 MinerU 密钥数量等信息
```

---

## 10. 典型工作流

### 10.1 首次建库（260篇PDF）

```bash
# 1. 初始化
zoterorag init-state

# 2. 检查配置
zoterorag providers status
zoterorag doctor

# 3. 扫描 Zotero（纯本地，约1分钟）
zoterorag scan

# 4. 快速浏览审核项
zoterorag review list

# 5. 处理关键审核项
zoterorag review explain --attachment-key <KEY>
zoterorag review include --attachment-key <ORIGINAL_KEY> --reason "唯一版本"
zoterorag review exclude --attachment-key <EXCLUDED_KEY> --reason "仅供本地阅读"
zoterorag scan --no-refresh-shadow
zoterorag review explain --attachment-key <EXCLUDED_KEY>

# 6. 预览计划
zoterorag ingest start --mode incremental
# 核对实际附件范围、数量和下一阶段

# 7. 执行建库（调用外部API，可能需要数小时）
zoterorag ingest start --mode incremental --execute

# 8. 监控进度（另一个终端）
zoterorag progress
zoterorag status

# 9. 中断后先重新规划，核对后再执行
zoterorag ingest resume <JOB_ID>
zoterorag ingest resume <JOB_ID> --execute

# 10. 校验
zoterorag vectors verify --profile qwen3vl_cloud_2560_text
zoterorag vectors verify --profile qwen3vl_cloud_2560_multimodal

# 11. 备份
zoterorag backup create --mode full --out .
```

### 10.2 日常增量更新

#### 只更新笔记和文内批注

打开 Zotero 后，先检查连接，再选一篇刷新。CLI 的 `<PARENT_KEY>` 是书目父键，`<PDF_KEY>` 是实际阅读的附件键。可对双语 PDF 执行同样的阅读操作，它不会进入正文 OCR。`reading refresh --all` 可手动补录个人库的历史记录。

```bash
zoterorag reading status
zoterorag reading refresh --parent-key <PARENT_KEY>

# 以下查询可在关闭 Zotero 后继续使用
zoterorag reading search --parent-key <PARENT_KEY>
zoterorag reading search --kind annotation --attachment-key <PDF_KEY> --page 4
zoterorag reading get --record-key <RECORD_KEY>
```

需要 Agent 记录时，默认新建简短的 `[AI]` 子笔记。下列命令只预演，确认后给相应的 `note` 或 `annotate` 命令加 `--execute` 才会提交一次。

```bash
zoterorag reading status --check-write
zoterorag reading note --parent-key <PARENT_KEY> --text "第 4 页的定义需要和表 2 对照。"
zoterorag reading annotate --parent-key <PARENT_KEY> --attachment-key <PDF_KEY> --page 4 --selection "Unique passage" --text "核对这里的定义。"
```

使用从 1 开始的物理页。只有页码、选文重复或定位不明确时只返回建议。明确位置的便签和区域批注支持 `--note X Y` 或 `--rect X Y W H`，坐标按显示页左上角起算并归一化到 0～1。回读时核对原件、页码和位置，账本只保留页级定位。`check_existing` 表示已有相似记录，`unverified` 表示写后无法确认，均需先核对 Zotero。

#### 更新正文和索引

```bash
# 仅刷新元数据时，执行这一行即可
zoterorag resync-metadata --rebuild-fts

# 新原件走单篇受检流程
zoterorag scan
zoterorag reading check --parent-key <PARENT_KEY>
zoterorag ocr-plan --zotero-key <PDF_KEY> --details
zoterorag ingest start --zotero-key <PDF_KEY> --checked-parent <PARENT_KEY>
# 核对唯一原件、摘要和费用，沿用计划返回的任务 ID
zoterorag ingest resume <JOB_ID> --execute
```

独立清单运行的历史批次带有 `scope` 或 `manual_checked_batch`。通用 `ingest resume` 无法还原清单范围，会在生成计划前停止。需要补件时，为目标原件重新生成单篇受检计划。

### 10.3 切换 Embedding 模型

```bash
# 1. 在 config.toml 中添加新 profile
# 2. 初始化（注册新 profile）
zoterorag init-state

# 3. 预览重建计划
zoterorag reembed --from-normalized --profile new_model --plan-only

# 4. 执行重建（只重算向量，不重新调 MinerU）
zoterorag reembed --from-normalized --profile new_model --execute

# 5. 切换默认模型
zoterorag models activate --profile new_model --mode text

# 6. 验证
zoterorag vectors verify --profile new_model
```

### 10.4 测试与调试

```bash
# 使用隔离的测试库和存根 provider，不调用外部 API
zoterorag embed index-normalized --profile qwen3vl_cloud_2560_text --document-id DOC001 --embedding-provider stub
zoterorag search-vector "test" --mode text --embedding-provider stub
zoterorag reembed --from-normalized --profile qwen3vl_cloud_2560_text --execute --allow-stub-provider

# 限制范围
zoterorag scan --limit 5
zoterorag ingest start --zotero-key <SINGLE_KEY> --execute
```

---

## 11. 架构说明

### 11.1 核心设计原则

1. 扫描只读 Zotero SQLite，阅读快照取自 Local API。只有 `reading note/annotate` 显式执行时才会通过已授权的本地 CLI 新增记录，项目不直接写 Zotero SQLite。
2. **断点可恢复**：每个阶段完成后写入 checkpoint，中断后从最远安全点继续
3. **API 去重**：通过 hash 检测已缓存的 MinerU 批处理和 Embedding batch，避免重复调用
4. **单写入器**：SQLite 通过 WAL 模式和单 writer 线程保证一致性
5. **Provider 抽象**：MinerU、Embedding、VectorDB 均为可替换实现

### 11.2 数据流

```
Zotero (只读源)
  │
  ▼
shadow DB ──→ scan/classify ──→ attachments (state DB)
                                    │
                                    ▼
                              extract_jobs ──→ MinerU API ──→ extract_cache/
                                    │
                                    │  （超大 PDF 拆分为多个 segment jobs，
                                    │   本地合并后再进入 normalize）
                                    ▼
                              normalized_artifacts ──→ normalize ──→ normalized/
                                    │
                                    ▼
                              chunks ──→ Qwen API ──→ vector_store/
                                    │
                                    ▼
                              vector_indexes ──→ search APIs
```

### 11.3 关键抽象

| 层 | 接口 | 实现 |
|----|------|------|
| Extractor | `ExtractorProvider` (Protocol) | `DeepSeekOCRProvider`, `MinerUProvider`, `StubExtractorProvider` |
| Embedding | `EmbeddingProvider` (Protocol) | `Qwen3VLEmbeddingProvider`, `StubEmbeddingProvider` |
| Vector Store | `open_vector_store()` 工厂 | `LocalVectorStore` (SQLite), `LanceDBVectorStore` |
| Search | `search_vector_index()` | 统一接口，按 profile 路由 |
| Rerank | `RerankProvider` (预留) | 暂不实现 |

### 11.4 向量库后端

| 后端 | 文件 | 适用场景 |
|------|------|---------|
| `lancedb` | `<data_dir>/vector_store/<profile>/` | 默认配置，需安装 `.[lancedb]` |
| `sqlite-local` | `<data_dir>/vector_store/<profile>/vectors.sqlite` | 适合测试和小库 |

新建的 LanceDB 表将向量存成固定长度的 float64 列。查询使用分批精确余弦计算，按文档限制、去重和结果数量筛选前保留全部候选。旧 `vector_json` 表仍可读写，在发布新版本时转换保留的向量，转换本身无需调用嵌入服务。旧程序无法读取新列，回退程序时一并使用原库和原配置。

## 检索副本与本地只读工具

全文、文本向量和图像向量检索默认排除账本中已删除或已确认为双语的附件，按提取时的完整 PDF SHA-256 选择命中副本。全文检索先按文档和分块类型筛选，再选择副本和截取结果。优先选择 `included_auto`，再按最高命中分和附件键排序。同一副本的不同分块仍可分别命中。`metadata.duplicate_sources` 列出其他规范化副本及状态，可能包含已删除的历史来源。摘要缺失时保留命中并标注 `metadata.dedup_warning`。使用 `--include-duplicate-sources` 可分别返回有效副本，API 和 MCP 对应 `include_duplicate_sources=true`。元数据和集合查询保留独立书目记录。

Zotero 中合并条目或替换附件后，执行一次完整的 `zoterorag resync-metadata` 同步父项和附件的回收站状态。有限扫描不标记缺失项。已有账本遇到空扫描会停止同步。影子库和单篇受检预检会读取已提交的 WAL（预写日志），遇到桌面端独占时在临时目录验证主库与日志的一致性。这个过程不复制 PDF，也不会清空 Zotero 回收站。若仍显示 `waiting_for_sqlite`，等本地写入稳定后重试。

合并时分别核对条目、附件和阅读记录。相同 PDF 可能挂在不同条目下，同一 DOI 也可能有多个不同版本。保留有独立批注或实际内容不同的版本，先迁移需要保留的子项、集合、标签，再移入回收站。合并后用 `reading refresh --all` 同步笔记和批注，核对原附件链接。若已有快照中的父项或附件消失，刷新可能拒绝更新并保留原记录。先核对回收站、替代关系、笔记键和批注归属，保留合并前备份。不要清空快照或直接修改 Zotero 的 SQLite。元数据刷新会隐藏已删除的附件，磁盘上的历史向量可以保留到下次维护。

以下命令以 UTF-8 JSON 输出，默认限制 20 行，最多 200 行、64 KiB。命令可从项目根目录运行，跨目录时在子命令前传 --config 指定配置。独立入口可将 zoterorag 换成 python -m zoterorag.inspect_tools 或安装后的 zoterorag-inspect。

~~~powershell
zoterorag inspect-json .tmp/results.json --path results.0.metadata
zoterorag inspect-sqlite --view schema
zoterorag inspect-sqlite --view indexes
zoterorag inspect-sqlite --sql 'SELECT document_id, chunk_id FROM chunks WHERE document_id=?' --params '["DOC"]'
zoterorag inspect-duplicates --limit 100
zoterorag find-lines .tmp/results.json 'document_id'
~~~

inspect-json 对对象返回键，对数组返回样本，对标量返回值。inspect-sqlite 支持 schema、attachments、jobs、documents、indexes、duplicates，默认使用状态库，CLI 可用 --db 指定可信本机 SQLite 文件。自定义查询限单条只读 SELECT 或 WITH，函数有白名单。MCP 只开放 zotero_rag_inspect_state 的预设视图和 zotero_rag_inspect_json 的内联数据。独立检查命令跳过运行时初始化和数据库迁移。

find-lines 在单个 UTF-8 文本中逐行匹配固定字符串。优先使用 PATH 的 rg，Windows 可手工把可信的 ripgrep 解压至项目 tools/rg.exe，缺失时使用 Python。可执行文件和压缩包仅供本地使用，不随源码发布。可用 rg --version 和 Get-FileHash tools/rg.exe 记录版本及摘要。
