# 从本地索引查到可复核的原文

## 从任何工作目录调用

PowerShell 7 示例。保留调用者目录，不要猜测 `data/state/state.sqlite` 是活动库。优先使用指定的配置，其次取 `ZOTERORAG_CONFIG` 或项目的 `config/config.toml`。以下操作在已安装本项目的 Python 环境中执行。

~~~powershell
$work = (Get-Location).Path
$root = 'E:\ZoteroRAG'
$py = Join-Path $root '.conda\python.exe'
$cfg = if ($env:ZOTERORAG_CONFIG) { (Resolve-Path -LiteralPath $env:ZOTERORAG_CONFIG).Path } else { Join-Path $root 'config\config.toml' }
$rag = @('-B', '-X', 'utf8', '-m', 'zoterorag', '--config', $cfg)
& $py @rag --version
& $py @rag inspect-sqlite --view indexes
~~~

检索前可用 `inspect-sqlite --view schema --limit 100` 看表结构。`inspect-sqlite`、`inspect-duplicates`、`inspect-json`、`find-lines` 不启动运行时。普通 `search-*`、`status`、`documents show` 启动时会初始化 RAG 账本和模型配置。**要求账本零写入时**用只读 SQL 和文件，或在隔离副本上运行普通命令。

## 按问题选择检索面

~~~powershell
& $py @rag list-collections
& $py @rag search-metadata 'MiniMax-M4' --limit 10
& $py @rag search-by-collection $collectionKey --query 'attention' --limit 20
& $py @rag search-fulltext '"sparse attention"' --chunk-type text --sort-by bm25 --distinct-documents --limit 20
& $py @rag search-fulltext 'MSA2' --document-id $doc --limit 10
& $py @rag search-fulltext 'Figure 4' --document-id $doc --chunk-type image --limit 10
~~~

`$collectionKey` 取自集合结果，包含子集合时显式加 `--include-children`。`$doc` 和下文的 `$chunk` 取自实际结果。全文和元数据支持引号短语、`term*`、`+must`、`-exclude` 和 `--match-mode any`。FTS 零命中时可走子串回退。按 PDF 内容去重的结果可用 `--include-duplicate-sources` 比较，历史删除记录不作在库证据。

语义检索用自然语言或图像描述。配置为云端 Qwen 时，查询会调用百炼。只传任务允许的检索词或图片，不把个人笔记、批注或整篇文档拼到查询里。

~~~powershell
& $py @rag search-vector 'long context attention memory traffic' --mode text --distinct-documents --top-k 15
& $py @rag search-vector 'attention architecture diagram' --mode multimodal --document-id $doc --top-k 10 --image-return none
~~~

## 先用只读 SQL 筛附件，再查 Markdown

同一题名可能有双语件、历史附件或多个版本。关联 `normalized_artifacts.attachment_key` 和 `attachments.attachment_key`，保留 `document_id`、父键和路径。下例只查已纳入、已标准化的非双语件，适合限定文献集合。查漏时另外列出未标准化附件，避免将其视为无证据。

~~~powershell
$sql = @'
SELECT a.parent_key, a.attachment_key, n.document_id, n.document_md
FROM normalized_artifacts n JOIN attachments a ON a.attachment_key=n.attachment_key
WHERE a.classification IN ('included_manual','included_auto')
  AND coalesce(a.pdf_role,'') <> 'bilingual' AND n.status='normalized'
  AND a.title LIKE ?
ORDER BY n.document_id
'@
$params = ConvertTo-Json -InputObject @('%MiniMax-M4%') -Compress
$rows = & $py @rag inspect-sqlite --sql $sql --params $params --limit 30 | ConvertFrom-Json
if ($LASTEXITCODE -ne 0 -or $rows.error) { throw $rows.error }
foreach ($row in $rows.rows) {
    $md = $row[3]
    if (Test-Path -LiteralPath $md -PathType Leaf) {
        rg --no-config -n -i -C 2 -m 6 --max-columns 450 --max-columns-preview -- 'MSA2|sparse\s+attention' $md
    }
}
~~~

`--sql` 只接受有界 `SELECT` 或 `WITH`，参数用 JSON 传入。按集合筛选可增加 `EXISTS (SELECT 1 FROM attachment_collections ac WHERE ac.attachment_key=a.attachment_key AND ac.collection_key=?)`。检查 `truncated`，分批用稳定排序与游标。单次最多 200 行和 64 KiB。未装 `rg` 可用 `& $py @rag find-lines $md 'MSA2' --limit 10`，它做区分大小写的字面匹配。Markdown 行号用于复查文本，不能换算成 PDF 页码。

需要多次关联或自定义统计时可从独立 Python 脚本读取活动 RAG 账本。不要导入 `StateLedger` 打开只读目标，也不要对活动库加 `immutable=1`，它会忽略 WAL。

~~~python
from contextlib import closing
import sqlite3
import sys
from zoterorag.config import load_config

cfg, doc_id, term = sys.argv[1:4]
state = load_config(cfg).paths.state_db.resolve()
with closing(sqlite3.connect(state.as_uri() + "?mode=ro", uri=True, timeout=3)) as db:
    db.execute("PRAGMA query_only=ON")
    db.execute("PRAGMA trusted_schema=OFF")
    for row in db.execute("""
        SELECT chunk_id, json_extract(metadata_json, '$.page_start'),
               json_extract(metadata_json, '$.page_end'), substr(text, 1, 180)
        FROM chunks WHERE document_id=? AND instr(lower(text),lower(?)) > 0
        ORDER BY chunk_index LIMIT 15
    """, (doc_id, term)):
        print(row)
~~~

## 限制上下文，再按块回取

CLI 的 `--limit` 和 `--top-k` 限制条数。长响应可保存到调用者的临时目录，调用技能内的脚本处理完整 JSON。脚本只复用项目的本地精简函数，不启动服务、不读库、不发起嵌入。临时文件可能含文献内容，按用户要求保存。

~~~powershell
$tmp = New-Item -ItemType Directory -Force -Path (Join-Path $work '.tmp')
$file = Join-Path $tmp.FullName ('rag-' + [guid]::NewGuid().ToString('N') + '.json')
& $py @rag search-fulltext 'attention' --chunk-type text --limit 20 | Set-Content -LiteralPath $file -Encoding utf8
if ($LASTEXITCODE -ne 0) { throw '全文检索失败，先检查返回信息' }
$compact = Join-Path $root 'skills\zoterorag-research\scripts\compact_hits.py'
& $py -B -X utf8 $compact $file --context-chars 12000 --preview-chars 600
~~~

若技能单独安装，`$compact` 取本技能的 `scripts/compact_hits.py`。看 `documents` 中的题名及附件映射和 `results` 中的节名、页码、`continues`、`truncated`。`budget_exhausted` 为真时不要把首批当全部。`reading_hints` 只含计数。按目标回取原始块，必要时沿 `prev_chunk_id` 或 `next_chunk_id` 看上下文。

~~~powershell
& $py @rag documents show $doc --chunk-id $chunk --consumer llm_text
& $py @rag documents show $doc --chunk-id $imageChunk --consumer llm_multimodal
$info = & $py @rag documents show $doc --consumer manual | ConvertFrom-Json
$md = $info.document.artifact.document_md
~~~

回跳链接在 `document.chunks[0].page_link`，仅在物理起始页可信时返回。元数据命中的 `chunk_id` 是附件键，先在文内搜索获取正文块键。图块取实际 `$imageChunk`，核实 `images[].file_ref` 对应的图像及相邻图注。相对路径按 `artifact.artifact_dir` 解析。`page_start` 和 `page_end` 是物理页，`caption_page` 可与图不同。明确区分看过裁图、只读过图注、已核对原 PDF 三种情况。
