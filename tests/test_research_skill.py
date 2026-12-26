"""Run the installable skill's local helper against actual CLI results."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys

from zoterorag.cli import main
from zoterorag.db import StateLedger
from zoterorag.normalize import normalize_markdown_document


ROOT = Path(__file__).resolve().parents[1]
COMPACT = ROOT / "skills/zoterorag-research/scripts/compact_hits.py"


def test_cli_evidence_can_be_compacted_and_resolved_from_another_directory(tmp_path):
    config = tmp_path / "config.toml"
    config.write_text(
        '[paths]\nzotero_db="ignored.sqlite"\nzotero_storage="storage"\ndata_dir="runtime"\n',
        encoding="utf-8",
    )
    md = tmp_path / "paper.md"
    md.write_text("# Test\n\n" + "Local evidence 证据. " * 50, encoding="utf-8")
    artifact = normalize_markdown_document(
        source_markdown=md, output_root=tmp_path / "artifacts", document_id="DOC", attachment_key="PDFKEY01",
    )
    ledger = StateLedger(tmp_path / "runtime/state/state.sqlite")
    try:
        ledger.upsert_normalized_artifact(artifact.ledger_artifact())
        for chunk in artifact.chunks:
            chunk.setdefault("metadata", {}).update(page_start=4, page_end=4)
        ledger.replace_document_chunks("DOC", artifact.chunks)
    finally:
        ledger.close()

    def cli(*args):
        out = StringIO()
        with redirect_stdout(out):
            assert main(["--config", str(config), *args]) == 0
        return json.loads(out.getvalue())

    data = cli("search-fulltext", "evidence", "--chunk-type", "text")
    raw = tmp_path / "检索 结果.json"
    raw.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8-sig")
    output = subprocess.run(
        [sys.executable, "-B", str(COMPACT), str(raw), "--context-chars", "1024", "--preview-chars", "150"],
        check=True, cwd=tmp_path, capture_output=True, encoding="utf-8",
    ).stdout
    assert len(output.rstrip()) <= 1024
    hit = json.loads(output)["results"][0]
    assert hit["truncated"] and "证据" in hit["text"]
    doc = cli("documents", "show", hit["document_id"], "--chunk-id", hit["chunk_id"], "--consumer", "llm_text")
    chunk = doc["document"]["chunks"][0]
    assert len(chunk["text"]) > len(hit["text"])
    assert chunk["page_link"] == "zotero://open-pdf/library/items/PDFKEY01?page=4"
    assert json.loads(raw.read_text(encoding="utf-8-sig")) == data
