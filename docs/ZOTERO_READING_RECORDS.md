# Zotero 与 ZoteroRAG 的阅读记录、原文检索和重建验收

2026-12-26 · 个人库 · P0 / P1 和本机重建已完成。第 7 节保留执行前的预算，第 8 节记录正式库验收。早期插件、侧栏及原生批注调研见[接入记录](ZOTERO_AGENT_ANNOTATIONS_20261225.md)。以下流程取代其中的自动入库、段落定位和旧分片设想。

**日常使用**　Zotero 管书目、PDF 和笔记原件。英文原版负责正文检索，双语件只供阅读和回跳。一次检索先看论文证据，命中带阅读记录的论文时顺带给一个计数。需要了解自己或 Agent 的想法时，再显式查记录。新论文先核对、生成单附件计划，确认后手动执行。没有自动触发器。

| 阶段 | 交付内容 | 验证范围 |
|---|---|---|
| P0 接入与检查 | 个人库 Local API、SQLite 和账本对照，附件角色、双语保护、指定附件计划、OCR 用量估算 | 本机只读连接，正式账本副本迁移，临时库扫描和计划 |
| P1 阅读和证据 | 子笔记与 PDF 批注快照、页级链接、显式查询、计数提示、Agent 新增与回读、富布局分块、图文检索和上下文预算 | 本机读取及写入预演，模拟 CLI 创建，5 篇论文实际 OCR、嵌入与 Flash 计量 |
| 正式重建 | 独立目录、缓存重放、按版本验收、切换及回退 | 合并和审核后 391 份原件、9,025 页，两个活动索引与全文库已核验 |

## 1. 从一篇文献开始

### 1.1 先读后查

以下 PowerShell 示例从仓库根目录运行，使用项目内的 Python。`reading status`、`reading check` 和 `ocr-plan` 跳过运行时初始化，兼容旧账本。其他使用 `StateLedger` 的命令或服务在首次打开账本时会增量建表、加列。第一次使用新版前为旧运行时保留一致的备份。建表不触发 OCR 或向量重算。

已有 RAG 检索和快照读取不依赖桌面端。需要实时对照、刷新、受检入库及其恢复、预演或写入时，启动 Zotero 并允许本机 API 通信。`reading status` 读取响应头，`--check-write` 额外核对已安装的本地 CLI 和既有授权。2026 年 12 月 26 日在 Zotero 10.0.11 实测 API v3 和授权检查通过。笔记与文内标注只做了预演。附件替换和重复项整理通过授权的本机 API 完成。按操作区分运行条件和故障状态见[使用手册](USAGE.md#11-系统要求)。

~~~powershell
$py = '.\.conda\python.exe'
& $py -m zoterorag reading status
& $py -m zoterorag reading status --check-write
& $py -m zoterorag reading check --parent-key ZQSRLMIZ
& $py -m zoterorag ocr-plan
~~~

使用已安装的 `zotero-cli` 或上游 MCP 搜索、查重、导入和归入集合。例如 `zotero_add_item` 可指定 `collections` 及 `if_exists`。导入后用实际书目父键检查。测试使用 Zotero 10.0.8、个人库「杂」和 MiniMax-M4 技术报告。检查时库版本 398，父条目版本 385。两类版本分别来自列表和单个对象响应，不能混用。

| 对象 | Zotero key | 接入结果 |
|---|---|---|
| 父条目 | ZQSRLMIZ | 文献聚合键，集合 SAURPW6J |
| 原版 | XQI5EK9I | 78 页，隔离扫描后唯一可生成正文计划的附件 |
| 沉浸式翻译双语件 | MCB3XNRD | 78 页，左右并列，英文左栏逐页词序比对 78/78 相同 |
| 子笔记 | LIGJJZD8 | 直接归父条目，无页码 |
| 原版下划线 | 7US9UBX2 | XQI5EK9I 第 4 页 |
| 双语下划线 | CDSVG9Y7 | MCB3XNRD 第 1 页 |

首次检查时两份附件均已写入 Zotero SQLite，当时的 RAG 账本仍缺这篇，返回 `needs_scan`。重建后已收录原件，双语件只提供阅读定位。入库前先区分以下情况。

| 检查结果 | 下一步 |
|---|---|
| `waiting_for_sqlite` | Local API 已见附件，扫描所读的 SQLite 尚未见到相同关系或文件名。稍后手动再查，保留原件选择 |
| `needs_scan` | 账本缺项或文件信息过期。手动 `scan` 后复查。`ledger_only` 列出已不在实时条目里的旧附件 |
| `missing_or_unreadable_pdf` | 检查本地下载、加密和 PyMuPDF。只接受能在本机 storage 下确认的导入式 PDF 做受检入库或标注 |
| `needs_review`、`confirm_possible_bilingual` | 先看附件内容。文件名等线索只要求确认，误判可确认为原件并单独完成审核 |
| `bilingual_read_only`、`bilingual_review_conflict` | 已确认为阅读副本。即使旧规则是 `included_manual` 也跳过，保留原审核记录供核对 |
| `reconfirm_pdf_role` | 换件或父条目变化后重新核对角色和配对 |
| `ready_for_plan` | 只表示这份文件可生成计划。再看计划中的阶段、页数、哈希及费用 |

### 1.2 独立刷新阅读记录

~~~powershell
& $py -m zoterorag reading refresh --parent-key ZQSRLMIZ
& $py -m zoterorag reading search --parent-key ZQSRLMIZ
& $py -m zoterorag reading search --kind annotation --attachment-key MCB3XNRD --page 1
& $py -m zoterorag reading search --query 'MSA2'
& $py -m zoterorag reading get --record-key CDSVG9Y7
~~~

只要 Zotero 在运行且开启本地 API，即使还没扫描、没有 PDF 文件或没有向量也能刷新记录。`reading refresh --all` 是可选的手动历史补录。它先读子笔记和原生批注，再分批查相关父条目和附件，包含以前有记录、本次可能已经删空的文献。不会扫描 PDF 或提交提取任务。正式库未执行此命令。

显式检索支持 `--query`、`--kind note|annotation`、`--origin agent|human|unknown`、`--parent-key`、`--attachment-key`、`--page`、`--limit` 和 `--offset`。关键词按字面子串匹配评论、笔记和选文，英文 ASCII 忽略大小写，`%`、`_` 作为普通字符。每字段预览约 180 字符，按记录键读取全文。按父键查时 `refreshed_at=null` 表示尚无快照。无提示不代表 Zotero 没有批注。

### 1.3 手动入库

~~~powershell
& $py -m zoterorag scan
& $py -m zoterorag review explain --attachment-key XQI5EK9I
& $py -m zoterorag review explain --attachment-key MCB3XNRD
& $py -m zoterorag reading role --attachment-key XQI5EK9I --role original
& $py -m zoterorag reading role --attachment-key MCB3XNRD --role bilingual --original-attachment-key XQI5EK9I
& $py -m zoterorag reading check --parent-key ZQSRLMIZ
& $py -m zoterorag ocr-plan --zotero-key XQI5EK9I --details
& $py -m zoterorag ingest start --zotero-key XQI5EK9I --checked-parent ZQSRLMIZ
~~~

`scan` 更新影子库、附件和集合。角色只需人工确认一次，原件不明确时省略 `--original-attachment-key`。配对前应确认同版同页，程序复查两份 PDF 的归属、页数和哈希。需要改变审核决定时用 `review include` 或 `review exclude` 后重扫。`reading role` 不会授予审核通过。补充材料用 `supplement` 单独审核。只有双语件时继续查书目和记录，等正文原件到位。

最后一条命令返回 `job.job_id` 和 `plan`。核对只有一个目标、`expected_pdf_sha256`、`pages`、`bytes`、`stages` 和 `skipped` 后，才按需执行 `zoterorag ingest resume <JOB_ID> --execute`。这一步可能收费。本次只验证到 `planned` 和不带执行标志的恢复计划。受检任务恢复会再查实时归属和原文件 SHA-256，换件即停。增量计划验证实际复用的整篇 OCR 或每个分片的原件摘要。已有正文必须关联已完成的提取任务，分片还必须按顺序完整覆盖全篇。手工登记且缺少可核实提取来源的 Markdown 保留在库中，但受检计划会停止。旧的离线 `ingest start` 仍能使用，省略 `--checked-parent` 就没有实时对照。Agent 处理单篇时应走受检流程，避免直接发起不限范围的执行。

## 2. 数据结构及一致性

### 2.1 身份与字段

`state.sqlite` 版本 2 沿用个人库 Zotero key。`attachments.parent_key` 对外为 `parent_item_key`。正文依次关联 `attachment_key → normalized_artifacts.document_id → chunks.chunk_id`。重切块可以改变 chunk ID，阅读记录始终以 Zotero 对象自身的 key 去重。同一页的多条批注、英文和中文选区分别保留。

| 位置 | 字段 | 约束与作用 |
|---|---|---|
| `attachments` | `pdf_role` | 可空，确认后为 `original`、`bilingual` 或 `supplement`。与审核字段 `classification` 分开 |
| `attachments` | `role_sha256` | 确认本附件角色时的文件摘要。普通书目刷新保留，换父条目或删除后重新出现须复核 |
| `attachments` | `original_attachment_key`、`original_sha256` | 仅双语阅读件可配对，指向同一父条目下经确认的原件及当时的文件摘要 |
| `reading_records` | `record_key` 主键，`parent_key`、`kind` | 对象键、书目父键、`note` 或 `annotation`。按 `(parent_key, kind)` 建索引 |
| `reading_records` | `attachment_key`、`annotation_type`、`page_index` | 子笔记全为空。原生批注绑定真实附件，保留类型和零基起始物理页，未知页为空 |
| `reading_records` | `body`、`quote`、`origin`、`modified_at` | 笔记纯文本或批注评论、已有选文、来源线索、源修改时间。无文字的标记也计数 |
| `checkpoints` | `subject_id=父键`、`stage=reading_snapshot` | 记录服务与个人库身份摘要、列表版本、附件键集合、快照修订号和刷新时间。不会改变正文检查点 |

[迁移定义](../src/zoterorag/db/state.py)和[快照实现](../src/zoterorag/zotero/reading.py)是字段约束的依据。阅读表不强制外键到尚未扫描的附件。阅读内容不进 `metadata_json`、附件指纹、FTS、嵌入或默认召回。只存页级锚点，坐标、笔迹和原始 HTML 留在 Zotero。条目子笔记按段转为纯文本，保留用户原有长度。以 `[AI]` 开头暂记 `agent`，其他来源缺少可靠凭据时记 `unknown`，`human` 预留。前缀不能证明作者身份，也不授权修改。群组库和跨论文独立笔记不在当前快照范围内。

### 2.2 完整读取与回跳

[本机只读客户端](../src/zoterorag/zotero/local_api.py) 仅 GET `127.0.0.1:23119/api/users/0`。本机附件 `children` 列表为空时，仍能通过 `items?itemType=annotation` 的 `parentItem` 找到批注。首次读取包含版本 0。核对服务器、库、列表版本、总数、分页、唯一键、子对象归属及修改时间。单篇或整次手动补录在显式事务中替换，完整成功时才移除消失的记录。服务器切换、旧版回流、已知附件缺失、分页异常或并发冲突都保留旧快照。若确实删除或替换了整份附件，当前保守地要求人工核对，尚无自动迁移历史批注的行为。

- 原版下划线回到 `zotero://open-pdf/library/items/XQI5EK9I?page=4&annotation=7US9UBX2`。
- 双语下划线回到 `zotero://open-pdf/library/items/MCB3XNRD?page=1&annotation=CDSVG9Y7`。配对有效时另给 `zotero://open-pdf/library/items/XQI5EK9I?page=1`。原件同页链接从不携带双语批注键。
- 将有效的零基页序号加一得到物理页码。跨版链接在未配对、页数不符、越界或任一摘要变化时省略。未知页返回附件选择链接。子笔记用 `zotero://select/library/items/LIGJJZD8`。
- 检索正文只在可用的 PDF 物理页上提供回跳。标题、图号、期刊页码和 OCR 框都不能替代原生批注位置。


## 3. 侧栏、Agent 写入和 MCP 分工

阅读时在原来打开的 PDF 上记意见。Zotero 阅读器左侧集中看便签、高亮、下划线、区域、文本框及手绘，右侧条目笔记或 Better Notes 写论文级结论。要接近 Word 的侧栏体验，用原生便签或给选区加评论。条目笔记可引用原生批注链接，复制来的评论要当作当时的快照。这里只聚合已有记录，没有实现 Word 式回复线程或状态流转。沉浸式翻译、Actions and Tags、Zotero Agent 和 Better Notes 均保持现有配置。

### 3.1 先预演，每次只新增一条

~~~powershell
& $py -m zoterorag reading note --parent-key ZQSRLMIZ --text '第 4 页介绍 MSA2。待核查预加载的实测数据。'
& $py -m zoterorag reading annotate --parent-key ZQSRLMIZ --attachment-key XQI5EK9I --page 4 --selection 'MiniMax Sparse Attention 2' --underline --text '回看这个定义。'
& $py -m zoterorag reading annotate --parent-key ZQSRLMIZ --attachment-key MCB3XNRD --page 1 --selection '我们推出了 MiniMax-M4' --text '对照原文第 1 页。'
~~~

- 只有用户需要保存时才写。默认单独新建书目下的子笔记，合并为一至三条判断，自动加 `[AI]`，可附物理页。超过 400 字符或三行有精简提示。按段转义 HTML，既有笔记无论来源都不更新。
- 需要文内标注时必须点名实际 PDF 和物理页。`--selection` 默认高亮，配合 `--underline` 写下划线。页内文字层缺失、重复或仅有页号时返回 `suggestion_only`，保留页链接。也可给经版面核实的 `--note X Y` 便签或 `--rect X Y W H` 区域。参数为从左上角起算的 0 到 1 归一化坐标。只在写入时使用位置。工具检查范围，调用者需确认落点。
- 以上示例均预演。仅在有保存授权时给同一命令追加 `--execute`。封装调用安装的 `zotero-mcp authorize-local --status` 确认服务身份、本机写权限及无 Web 凭据，再调用 `zotero-cli notes create` 或 `ann create`。不直接写 Zotero SQLite。若已存在同类同内容记录，返回 `check_existing` 供核对。
- 写后用 Local API 回读新增键、父子关系、正文和选文。文内标注还要核对原件摘要与物理页，便签核对中心点，区域核对矩形，坐标只在内存中使用。核对通过才报告 `created`，并尝试刷新本地快照。`unverified` 或超时先查 Zotero，避免重复创建。只刷新失败时重新运行 `reading refresh`。本机验证了授权状态与两份 PDF 的选文预演，真实创建与故障回读由模拟测试覆盖，未在私人库试写。

### 3.2 两个 MCP 各自的职责

| 入口 | 用途 |
|---|---|
| `zotero_rag_status(check_zotero=true)` | 按需检查本机个人库 API。默认只查 RAG。读取状态不能证明可写 |
| `zotero_rag_check_parent(parent_key)` | 检查实时条目、SQLite 和账本，不扫描或执行 |
| `zotero_rag_search_reading_records(parent_key=...)` | 按需读快照。筛选项同 CLI。用 `record_key` 展开单条。HTTP 也提供 `POST /search/reading-records`，沿用检索鉴权 |
| `zotero_rag_plan_reading_record(parent_key, text, ...)` | 只给计划及上游工具参数，没有写入开关。附件不明确时先查清，不能推断写入另一版本 |
| 已安装的 Zotero CLI / MCP | 查重、添加文献、归入集合或实际写入。可复用计划里的 `zotero_manage_note` 新增参数或 `zotero_create_annotation` 的选文、便签、矩形参数。需要时用 `zotero_get_page_layout` 核对位置 |

写入只选一条路径。若直接调用上游 MCP，调用者要核对目标库和授权、回读结果并手动刷新 RAG。此路径不会经过本项目的 CLI 写入检查。实现按本机 [54yyyu/zotero-mcp](https://github.com/54yyyu/zotero-mcp) 0.18.0 接口核对。`reference/zotero_mcp_main_*/` 是供本机对照的上游源码，已从 Git 和默认测试发现范围排除。运行时不导入这个目录。

### 3.3 默认结果只给计数

元数据、集合、全文、向量、图文和文档详情按命中父键一次汇总。在响应顶层为有记录的文献返回一次 `reading_hints`，例如以下结构。它不参与召回、加权或排序，默认不返回评论、笔记或选文。精简返回时只列实际展示的父条目。

~~~json
{"reading_hints": {"ZQSRLMIZ": {"annotation_count": 2, "note_count": 1}}}
~~~

若用户询问自己以前的想法，显式查记录。核实论文论点时另查原文。用户的评论和 Agent 生成的推论都不能作论文证据。

## 4. OCR 与分块实现

### 4.1 先传完整原件

~~~toml
[extract]
provider = "deepseek"
split_large_pdfs = true
deepseek_pages_per_request = 1000
layout_target = 512
layout_overlap = 64
~~~

- [分片器](../src/zoterorag/extractors/deepseek.py)同时检查 100 MiB 和 1,000 页。两项都满足时直接传原 PDF。超出限制时先按页数划范围，实际序列化子 PDF 测量字节，超限再二分。单页仍太大时停止，发出请求前再查容量和哈希。可为超时或图像密集文件手动下调页上限。禁用分片不会放宽接口限制。
- [入库流程](../src/zoterorag/pipeline/ingest.py)持久化分片页数和任务，恢复时保留原分界。跨片合并将每页映射到原件零基 `source_page_idx`，重写图片路径，生成 `merged_layout.json`。分片标识不进入新正文。单次请求返回少页、重复页、越界、截断时禁止当作完整结果。即使返回 `stop`，若空输出对应至少 80 个原生字符或覆盖半页以上的单张图，也进入复核。该启发式仍可能漏掉稀疏页。
- [转换器](../src/zoterorag/extractors/deepseek_converter.py)在 `deepseek_content_list.json` 中保留块类型和渲染后的 Markdown。无面积图框记录异常并跳过裁切，避免将整页伪装成一张图。支持双层表头和特定 DOI 图号的原文层修复。原始响应、页映射、裁图与图注保留在提取目录，便于重放。

### 4.2 正文、表和图分别处理

[分块器](../src/zoterorag/normalize/layout.py)仅在富布局能逐块还原对应 `full.md` 或 `merged_full.md` 时启用。不匹配会报错。缺少富布局的旧 Markdown 保留兼容路径，已有库不会因升级自动改写。

| 对象 | 新规则 | 检索时保留 |
|---|---|---|
| 正文 | 优先按小节、段落、句子切，忽略识别出的页眉、页脚和页码。目标 512，允许约 1.25 倍的软窗口。连续页可以合并，页号跳跃则断开。切长段时尽量带上一句，最多约 64 | `page_start/end` 一基物理页、`heading_path`、`prev_chunk_id/next_chunk_id`、`overlap_from/overlap_chars` |
| 表格 | 相邻表题跟表格。常规 Markdown 表每段重复表头，最多四行数据。超宽表头或长单元格按长度回退 | 表头、数值行和表所在页 |
| 图片 | 每张有效裁图仍独立向量化，同一图的多个分图共享图注。页内结合排列和双栏续行。只有图号占位且相邻页有唯一对应说明时跨页取图注 | `figure_number`、`caption_page`、`image_run_id`、组内顺序和数量、图自身所在页 |
| 无编号图片 | 邻近无编号图注或最多 600 字符同页正文。避免误用上一幅图的编号图注。缺文字时可只嵌入图片 | 不强行并组，保留单独的图片块 |

`layout_target` 可取 128–2,048，`layout_overlap` 从 0 到目标的三分之一。窗口按每 4 字符约 1 token 估算，中文、数字表和公式误差较大。实际用量见下一节。标题优先取首页合适的较长标题，节名用最近一层。正文向量保留原文，不给每块重复加标题。图文向量有配文时补论文标题与节名，避免重复，不改变展示的图注。元数据和页码可独立展示。

[嵌入与检查](../src/zoterorag/embeddings/indexer.py)将富布局的输入、位置、上下文与图片摘要纳入批次指纹。规划入库或重新嵌入时即使块数相同，也要核对期望批次。新块与标准化记录同事务更新。旧格式向量保留原有兼容判断，不能从旧块推断新页码。

## 5. 五篇论文的隔离试验

### 5.1 OCR 与版面

样本来自「杂」和「超微结构」。只用英文原件。下表使用最终方案，含重放的 DeepSeek 缓存。后两篇为整页扫描图配既有文字层，不能代表全部无文字层扫描件。

| 论文与附件 | 页 | 文本块 | 裁图 | 编号图组 | 检查点 |
|---|---:|---:|---:|---:|---|
| MiniMax-M4 · XQI5EK9I | 78 | 148 | 67 | 31 | 第 21–22 页跨页证据、表格及分图 |
| Ko 与 Lim 2021 · NFTGU5JL | 7 | 24 | 4 | 1 | 样本量与表格 |
| García-Lázaro 等 2015 · TTFDTVML | 13 | 24 | 15 | 4 | 复用两片缓存，第 9 页图 4，两个未分组的小图 |
| Covey 1993 · 9YNVD5N6 | 18 | 56 | 23 | 14 | 早期扫描及图注 |
| Vater 与 Feng 1990 · RNXIYCU8 | 23 | 53 | 60 | 17 | 第 5 页图 2 共 12 个分图，图注在第 4 页。第 7 页图 4 有 9 个分图，说明分两栏 |
| **合计** | **139** | **305** | **169** | **67** | 167 张裁图有编号图组 |

M4 旧上限每次 8 页，共 10 次上传 21,315,864 字节。第 9、23 页返回 `stop` 却无正文，单页补取后产出 69 张裁图，另有第 43 页三个零高框。整篇上传一次 18,160,576 字节，约 17.7 秒，78 页均非空，67 张裁图。两次均有 31 个图组，不能依赖裁图数量完全复现。两轮、两次补页和其余新请求合计提交 206 页，按每页 0.0015 元估算约 0.309 元。缓存页不重复计。

### 5.2 用百炼 Qwen 比较嵌入输入

实测 `qwen3-vl-embedding`，2,560 维。固定同一批 OCR，以五篇混合余弦检索比较。84 个自拟问题含 M4 49 个和生物学 35 个。47 个文本问题要求目标文件和指定文字或数字同时出现在一块，37 个图题按目标文件及图号计，同一图只计一次。问题和锚点借助 OCR 整理，图号沿用样本分组。这是小样本检索回归，未做独立盲评或逐图语义评分。

| 文本输入 | 块数 | 嵌入 token | 前 5 / 10 / 20 命中（共 47） |
|---|---:|---:|---:|
| 旧 Markdown 逻辑 | 82 | 127,141 | 41 / 45 / 47 |
| 320 + 40 | 465 | 142,307 | 44 / 46 / 47 |
| **512 + 64，正文原样** | **305** | **135,791** | **46 / 46 / 47** |
| 896 + 96 | 213 | 130,689 | 46 / 46 / 47 |
| 512 + 64，加论文标题 | 305 | 141,565 | 43 / 46 / 47 |
| 加节标题 | 305 | 137,114 | 45 / 46 / 46 |
| 加两种标题 | 305 | 142,888 | 45 / 46 / 46 |

M4 单篇 27 个正文问题中，512 无重叠时为 142 块、62,622 token，命中 25 / 26 / 26。重叠 64 后为 148 块、65,889 token，命中 27 / 27 / 27，找回第 21–22 页 I/O completion kernel 的跨页证据。大窗口在五篇上命中相同，512 留给多条证据的上下文更充裕。

| 图文输入，均为 169 张裁图 | 嵌入 token | 前 5 / 10 / 20 命中（共 37） |
|---|---:|---:|
| 旧图文上下文 | 166,909 | 35 / 35 / 35 |
| 新图注或邻文与图片 | 93,859 | 35 / 36 / 36 |
| 再加论文标题 | 97,283 | 35 / 36 / 36 |
| 再加节标题 | 95,315 | 35 / 36 / 36 |
| **再加两种标题** | **98,739** | **35 / 36 / 37** |

例如 M4 图 18 的灰线问题从第 50 位进入第 17 位。以找到证据为首要目标，采用正文原样、图片加两种标题。最终两路共 234,530 token，包括文字 167,457、图片 67,073。旧组合 294,050，样本下降 20.2%。对照、查询与其他变体去重后实际缓存 2,923 个向量，接口合计 1,614,961 token。后者含实验开销。

## 6. 给 Agent 的证据与上下文

### 6.1 先找到论文，再展开证据

| 场景 | MCP 调用示意 |
|---|---|
| 不知道论文 | `zotero_rag_search_text(query="...", distinct_documents=true, top_k=10, context_chars=12000, preview_chars=600)`。每篇保留最佳命中，先看标题和节名。已知书目或集合可先用元数据工具 |
| 需要正文证据 | `zotero_rag_search_text(query="...", document_id="XQI5EK9I", top_k=20, context_chars=40000)`。已知文献时直接走这一步。需要跨篇时省略 `document_id` |
| 图表或分图 | `zotero_rag_search_multimodal(query_text="...", top_k=20, context_chars=15000, image_return="none")`。同样支持限定论文和发现论文 |
| 核对某一条 | `zotero_rag_get_document(document_id="XQI5EK9I", chunk_id="XQI5EK9I:text:00001")`。使用上一步实际返回的 ID。取原块、邻接键和可用的页链接。图像块默认只返回配文，确需看图再显式指定多模态消费者 |

以上参数用于示范，M4 已在正式库验证。`document_id` 用检索结果里的文档标识，可能与附件键不同。限定文档和按文档去重都在选取前 K 个候选时处理。限定后取消 `distinct_documents`，否则只保留一块。CLI 对应 `search-vector`、`search-fulltext` 的 `--document-id`、`--distinct-documents` 和 `documents show` 的 `--chunk-id`。HTTP 查询使用相应下划线字段。

`context_chars` 是 MCP 可选的整份 JSON 字符上限，最小 1,024，含转义、警告、文献表和计数。省略时保留完整格式。精简结果在 `documents` 按文档给一次标题与父子键，`results` 列出块 ID、可用页码、节名、文本与图号。同一编号图的多个分图按组折叠。仅当已显示完整上游块且能核对首尾相同时，省掉重叠前缀并给 `continues`。`preview_chars` 可选，最小 80。留意单条 `truncated` 与整体 `budget_exhausted`，缺上下文就按块回取。图文精简模式要求 `image_return="none"`。

### 6.2 实测范围

- **五篇临时索引**用真实 Qwen 缓存向量跑 MCP 工具与精简序列化。两路各取前 20 条，正文上限 40,000 字符，图文上限 15,000 字符。47 个正文问题与 37 个图题均能找到目标。正文返回 925 条、截断 12 条，图文返回 688 条、截断 14 条。给定正确文档 ID 后复测同样能找到全部目标。
- **混合旧库压力测试**只读旧向量，剔除样本同件、同哈希和已删项，在内存混入新向量。背景有 403 篇的 6,695 个文本块和 397 篇的 9,903 个图块。前 20 候选中分别找到 44/47 和 31/37。旧块较长，套用字符预算后可见命中降至 41/47 和 27/37。分别限制每条预览为 2,400 和 600 字符时恢复到 44/47 和 31/37。继续压到 750 和 220 字符、每路取 40 条时变成 27/47 和 32/37。混合库先用适度预览，避免把重要的数值行切掉。
- **只看目标论文是否出现**时，混合库文本问题按文档去重后前 5 篇命中 46/47，前 10 篇为 47/47。图题单靠图文前 10 篇为 33/37，文本和图文各前 10 篇取并集为 34/37，各前 20 篇为 35/37。找到文献后仍须在该文献中核对证据。图题有漏召，可换图注里的实体词、图号或缩小集合再查。不能将五篇结果外推为全库召回率。
- **DeepSeek Flash 实测**取 12 组双路精简结果，等长替换本地标识，不带路径、原图或私人阅读记录。核对线上 `usage.prompt_tokens` 和本地输入摘要，范围 10,378–15,891，中位数 13,271.5，含 26 token 固定测量开销。三组对照的旧版完整文本前 10 条为 15,756–17,435，新版完整文本前 10 条为 6,306–8,237。全部对照和测量共 28 次，输入 287,931 token，输出 28 token。只测输入长度，未让 Flash 判断答案对错。

10–20k 是单轮证据的参考区间。历史对话、系统提示、工具定义、二次取证和像素需另留空间。中文字数较多或表格密集时重新抽测。日常正文问题可只开文本一路，不必凑足预算。默认文本工具只开向量。需要原词时单独传 `include_vector=false, include_fulltext=true`。混开多个来源按已有来源顺序截断，可能挤掉后一路。

## 7. 重建前估算与执行流程

### 7.1 重建前旧账本的只读估算

运行 `ocr-plan --details` 获取每份文件的实际页数、字节、摘要、同件代表键、预计请求范围和可验证缓存。可用 `--price-per-1000` 调整成功页单价。2026-12-26 按[DeepSeek OCR 文档](https://api-docs.deepseek.com/zh-cn/guides/ocr/)每千成功页 1.5 元测算，不含向量与问答。各行范围重叠。

| 口径 | 文件 | 页 | 原 8 页请求数 | 新请求数 | 预计人民币 |
|---|---:|---:|---:|---:|---:|
| 账本纳入且可读，逐附件重跑 | 405 | 9,348 | 1,349 | 405 | 14.022 |
| SHA-256 去重后重跑 | 391 | 9,021 | 1,302 | 391 | 13.5315 |
| 去重并显式重放五份完整 DS 缓存 | 386 | 8,946 | — | 386 | 13.419 |

- 407 份候选，`2XM35W9M` 与 `R4AZWKYC` 本地缺失，单列待查。405 份可读文件最大 606 页、最大约 68.22 MiB，均可单次提交。399 份匹配 MinerU 共 9,253 页，5 份匹配 DeepSeek 共 75 页，另 1 份 20 页与另一附件内容重复。当时未入账的 M4 和试验目录均不折入预算。早期全 Zotero 的 687 份含双语件和待审件，约 23.33 元，范围见[历史记录](ZOTERO_AGENT_ANNOTATIONS_20261225.md)。
- 13.419 元是去重和缓存均落实后的理论值。预留 20% 重试后约 16.10 元。按 405 份全跑留 20% 则约 16.83 元。减少请求主要节省上传和拼接开销，计费仍取决于成功页数。上传和处理存在超时限制，超时先查缓存和服务端状态。不要直接将 M4 的时间乘以篇数作为工期。
- 139 页样本按页线性外推至 9,348 页，Qwen 约 1,126 万文字 token 和 451 万图片 token。扫描件比例、图片分辨率和表格密度都会影响结果。分别乘以实际账号的文字及图片单价后再加 OCR 费用。

### 7.2 缓存可以先离线验证

[重放工具](../src/zoterorag/extractors/replay.py)独立于运行时账本，接受一个完整上传目录或多次 `--cache`。校验原件和上传文件摘要、用途、原页映射、页数、完整性与空页。要求覆盖全篇且无重叠。未复核页面必须正常结束。只写新目录，完整成功后有 `extract/full.md`、`normalized/<ID>` 和 `replay.json`，不调用模型、注册任务或替换现有索引。

~~~powershell
& $py -m zoterorag.extractors.replay --pdf $originalPdf --cache $part1 --cache $part2 --document-id $attachmentKey --output $newDirectory --target 512 --overlap 64
~~~

整件原文的页级复核另存 `page_review.json`，保留原始响应和结束状态。重放会比对清单、原件、请求、响应、页映射和复核文本摘要。有补试时还要验证补试上传与响应。账本内的审核摘要必须与清单一致。缺页、错页、记录不全或非法版面框会阻止复用。当前支持校验和重放已有复核记录，人工判定与补试没有自动化。

初测五份完整缓存共 12 份响应、75 页可重放。`GNW3MJSC` 曾触发 PyMuPDF 结构树警告。另一份 `JVX5R6SM` 的 17–20 页片段在第 20 页出现 `finish_reason=length`，只拿 1–16 页或拼入截断片段都被拒绝。与 `3SKVNGIM` 同摘要，所以预算拒绝项按后者这个代表键列出。

### 7.3 再次重建时的操作顺序

1. 暂停旧写入器，核对备份和剩余磁盘。保留原配置、状态库、审核决定、原始缓存和两个向量目录。单独准备 Git 忽略的 `config/local.rebuild.toml`，将 `data_dir` 指向空的新目录，核对解析后的路径。所有新命令都显式带 `--config config/local.rebuild.toml`。
2. 在新目录 `init-state`、`scan`。复核人工审核、双语角色与配对，按附件及文件摘要比对新旧候选清单。手动 `reading refresh --all` 补阅读记录。用 `ocr-plan --details` 重新定预算。全量模式仍可能复用旧任务，`--mode full` 不保证每篇产生新付费 OCR。
3. 对相同摘要只做一次 OCR，分别保留文献、附件与阅读关系。优先用完整响应重放。可用 `normalize markdown --markdown <新目录>/extract/full.md --document-id <ID> --attachment-key <KEY>` 登记标准化结果，再对两个 profile 分别用 `reembed --from-normalized --profile <PROFILE> --document-id <ID> --plan-only` 预览。**重放不会自动导入账本。** 正式切换前还须登记可复用的提取来源、原件摘要和阶段检查点，避免下一次增量误判。这次迁移使用受检批次和本机操作清单。常规命令不会自动跨库迁移或切换。
4. 缺完整缓存的原版走第 1 节的单件检查和计划。先验收普通论文、扫描件、长文、图表密集样本，逐篇核对总页、首尾页、跨片处、图号与图注页、空页和批注回跳。确认收费范围后才分批执行。
5. 验证 `qwen3vl_cloud_2560_text` 与 `qwen3vl_cloud_2560_multimodal` 的活动版本、行数、块读取及同题召回。确认双语件零正文向量、阅读内容零默认曝光，抽查实际 Flash 预算。验收后将 CLI、HTTP 和 MCP 一起切换到新配置。保留旧版本和目录，回退时停止新写入、恢复旧运行时与配置，再从 Zotero 刷新记录。

## 8. 验证与剩余边界

### 8.1 重建前的隔离验证

- 在正式状态库的临时副本上从 v1 升到 v2。原有 924 个附件、424 份标准化记录、17,940 个块、879 批向量和两份索引保留。对标准化记录、块、批次和索引逐表比较内容摘要。`PRAGMA quick_check` 通过。正式账本与 WAL 的大小、修改时间前后相同。
- 副本上先于扫描刷新 M4 两次，保持一条笔记与两条批注。全库手动刷新得到 47 篇、47 条子笔记、9 条批注。影子扫描后对原版生成 78 页计划并预演恢复，默认只显示计数。此阶段只操作临时副本。
- 通过独立临时配置启动实际 stdio 服务，列出 13 个工具。复核 M4 的实时检查、元数据计数、记录查询、跨版同页链接及一次笔记和两次文内标注的预演。三次都未执行写入。
- 本地回归命令为 `& $py -m pytest -q`。复审修复后 574 项通过，另有一条 Starlette 测试客户端依赖弃用提醒。Ruff 检查通过。覆盖桌面端断连、来源延迟、分页与并发、重复和删除、双语防护、模拟写后回读、分片完整性、离线重放、布局、检索与预算。测试不依赖私人论文、笔记或线上密钥。样本原件、原始响应、查询日志、模型缓存和临时库均留在本地，未纳入源码。

### 8.2 正式库验收

2026 年 12 月 26 日，本机配置切换到 `data/dsocr_20261226`。旧运行时仍保留。已运行的 HTTP 或 MCP 进程需要重新启动才能读入新的配置。项目没有开启自动入库。

- 先验收一篇，再从 409 份候选中剔除 2 份双语件和 3 份不含原文的下载件。首次发布 404 份，按内容共 389 种原件。合并后移除 15 份完全相同的副本，补入 2 份新论文。其余替换件由人工审核排除，保留在 Zotero。
- 最终 383 个书目父项对应 391 份 PDF，合计 9,025 页。核对全部 25,112 个正文块、10,661 个图像块与 2,560 维向量、来源摘要、页码及全文索引。4 份原件没有图块。有 17 页只有空白或页码等内容，未生成证据块。每份原件至少核对一次 MCP 回跳。两个索引均通过 `doctor --verify-vectors`，增量计划全部完成，OCR 预算没有待补缓存。
- 合并后按键核对 46 个父项下的 47 条笔记和 9 条批注，其中 8 条批注来自双语件。M4 正文短语检索返回 6 块并提示 1 条笔记和 2 条批注。显式查记录才能看到内容和两版页面链接。
- 按客户端记录，DeepSeek OCR 成功 511 次共 9,199 页，含异常页补试和后来隔离的错误原件。按第 7 节参考单价约 13.80 元。一次 45 页 TLS 传输异常未收到响应，额外计费情况未知。百炼新增 35,075 个成功输入，合计 15,063,637 token，含检索试验。金额以账单为准。

### 8.3 同一批问题在正式库中的表现

沿用第 5 节 84 道问题和已缓存的查询向量。直接调用 MCP 工具，正文和图文分别限制 40,000 和 15,000 字符。只统计精简结果里能看到的目标原文或图号。

| 检查对象 | 题数 | 前 5 / 10 / 20 条中命中目标证据 | 前 20 条出现目标论文 | 已知论文后补查的累计命中 |
|---|---:|---:|---:|---:|
| 正文 | 47 | 34 / 39 / 43 | 45 | 47 |
| 图文 | 37 | 28 / 32 / 33 | 34 | 37 |

首轮漏了 8 道，其中 3 道已有正确论文。对其余 5 道把同一个问题分别用于文本和图文检索，两路都设置 `distinct_documents=true, top_k=20, context_chars=15000, preview_chars=420`，另找到 3 篇。两道只描述曲线颜色或切片拼图的题仍未找到目标论文。实际查询宜补主题词、作者或集合，再按文档键查证。给定正确文档键后能找回 8 道，不能据此推断未知文献的召回率。评测限于原五篇的既有题目，未独立盲评。

### 8.4 发布 0.3.0 前的离线复核

2026 年 12 月 27 日，按新校验规则复查全部 391 份原件的 OCR 缓存，均可读取。其中 132 份还核对了任务所记录的异常页复核摘要。缓存可重放与正式索引逐字完整是两项不同的检查。

FDM-YOLO 第 17 页有一处正文框坐标损坏，旧版 Markdown 漏掉了 969 个字符。新版在同页 PDF 文字层中核实整段内容后，保留页码并省略损坏的坐标。已在独立目录离线重放验证。正式库仍是第 8.2 节的版本，查这一页时请核对原 PDF，待该篇重新切块和索引后再使用修复段落。
