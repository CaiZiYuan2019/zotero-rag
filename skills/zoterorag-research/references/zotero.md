# 实时书目、阅读记录和受检入库

下文的 `$py` 和 `@rag` 沿用[本地命令](local-retrieval.md)的 PowerShell 7 前缀。`$parent` 是个人库书目父键，`$pdf` 是具体附件键，`$record` 是笔记或批注键。不要把 DOI、RAG 块 ID 或集合键代入这些位置。

## 区分本地资料和实时状态

- 已检索到原文时直接查证。仅需实时信息、刷新、预演写入或受检入库时用 `& $py @rag reading status` 检查 Zotero Desktop 和本机 Local API。写入前加 `--check-write` 检查现有授权。离线可继续检索，说明快照日期和实时核对缺口。
- Zotero MCP 的 `zotero_search_items(query=...)` 用来找条目，`zotero_get_item_metadata(item_key=...)` 核对书目信息、版本和是否进回收站。用 `& $py @rag reading check --parent-key $parent` 对照实时 PDF、SQLite 与 RAG 账本，结果只显示阅读记录计数，内部会读取笔记和批注。上游 `zotero_get_item_children` 可能返回整条笔记，只在需要阅读这些内容时使用。
- 不要将新导入的书目等同于已建好全文，也不要直接写 Zotero 的 SQLite。若当前会话没有 Zotero MCP 工具，已配置的本机 CLI 可处理对应功能。无法确认目标个人库或附件时，仅报告待核对项。

## 用户明确要看阅读记录时

~~~powershell
& $py @rag reading search --parent-key $parent
& $py @rag reading search --kind annotation --attachment-key $pdf --page 4
& $py @rag reading get --record-key $record
~~~

先读预览，按需用 `--query`、`--kind` 或 `--offset` 缩小范围。`[AI]` 前缀标作 `agent`，其余记录当前归为 `unknown`。找用户的批注时不要只筛 `--origin human`。子笔记的 `link` 打开笔记条目，无 PDF 页码。按父键返回 `refreshed_at=null` 表示没有快照。需要最新批注可用 `zotero_get_annotations(item_key=...)`，指定父项或附件以免读整库。要求同步时用 `reading refresh --parent-key $parent` 更新本地快照，无需 OCR 或重建。

批注以来源 PDF 的 `link` 为准。经配对核验后才使用返回的 `original_link` 对照原件同一物理页。双语件的批注键、中文选区和坐标不迁移给原版。缺少映射时保留源链接，另查英文原句。只核实到页时就只给页码。用户评论单独列出，不作为论文结论。

## 用户要求保存时

默认独立新增一条简短的 `[AI]` 子笔记，保留一到三点及页码或待核问题。只在用户要文内标注时对指定版本落点。下列示例是预演，变量值来自已核对的目标和用户要求。

~~~powershell
& $py @rag reading status --check-write
& $py @rag reading note --parent-key $parent --text $shortNote
& $py @rag reading annotate --parent-key $parent --attachment-key $pdf --page $page --selection $literal --underline --text $comment
~~~

- `--selection` 需要在该 PDF 指定页的文字层唯一匹配，默认高亮。便签或区域可用 `zotero_get_page_layout` 等核对实际页面，再用 `--note X Y` 或 `--rect X Y W H`，坐标从左上角归一化。只有页号、文字层不可靠或位置未核实时给回跳建议，不猜坐标、不擅自改写成另一种记录。
- 只有用户已授权该次写入且结果为 `planned`，才给对应的一条命令加 `--execute`。封装自动加前缀、核对来源、调用已授权的 Zotero CLI 新增并回读。`check_existing` 先查已有记录，`suggestion_only` 仅给建议。`created` 后保留新键与链接，只有快照更新失败时单独刷新。`unverified`、超时或断线先查 Zotero，别重复提交。
- 若用户指定走上游 MCP，在核对目标库、附件和授权后，可用计划返回的 `tool` 和 `arguments` 调 `zotero_manage_note` 的 create 或 `zotero_create_annotation`。这条路径需自行回读并刷新。两条写入路径只用一条，保留人工笔记原文。

## 添加到 Zotero 与加入 RAG 分开执行

1. 要添加到 Zotero 时先按 DOI、题名等查重、确认目标集合。按本机工具定义使用 `zotero_add_item(source=..., collections=[...], if_exists="skip")`。已有条目需补集合时选择相应归档操作，`if_exists="file"` 会补集合或标签。要纯书目可选 `attach_mode="none"`。回读实际父键、附件和题名，不自动付费入库。
2. 用户还要入 RAG 时先 `reading check --parent-key $parent`。`waiting_for_sqlite` 等写入落盘再手动复查，`needs_scan` 才运行 `scan` 后重查。核对下载文件是否为正确全文。`review explain --attachment-key $pdf` 查看决定，遇待审、角色冲突、摘要变化或缺页先处理原因，保留已排除项。需要改审核规则时用 `review include` 或 `review exclude` 后重扫。
3. 选择已核实的原文。需要确认角色时用 `reading role --attachment-key $pdf --role original`。阅读副本标成 `--role bilingual`，同版同页且核对过才加 `--original-attachment-key $pdf`。角色不代替审核，双语件不做 OCR 或嵌入。只有阅读副本时仍可查笔记。
4. 仅对 `ready_for_plan` 原件按下列命令估算和生成单篇计划。核对 `job.job_id`、目标数量、摘要、页数、阶段、跳过原因和成本。创建计划会写本地任务记录。

~~~powershell
& $py @rag ocr-plan --zotero-key $pdf --details
& $py @rag ingest start --zotero-key $pdf --checked-parent $parent
~~~

已授权所选原件及所需付费服务时，使用 `ingest resume $jobId --execute` 执行审核过的任务并核验正文、页码和检索。默认 DeepSeek 接收原文 PDF，百炼接收相应文本、图注和裁图。不要上传阅读记录。不要用无范围的增量执行替代受检任务。已有 Zotero 记录或未知提交结果时先回查现状。
