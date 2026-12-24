import sqlite3
from unittest.mock import patch

import pytest

from zoterorag import inspect_tools as tools
from zoterorag.db.state import StateLedger
from zoterorag.search.identity import SourceIdentity
from zoterorag.search.sources import select_hits


@pytest.mark.parametrize("mode", ["text", "image"])
def test_duplicate_evidence(tmp_path, mode):
    ledger = StateLedger(tmp_path / "ledger.sqlite")
    try:
        keys = ["old", "B", "A", "A", "other"]
        rows = [({"score": 1, "modality": mode, "chunk_id": i}, SourceIdentity(k, k, None))
                for i, k in enumerate(keys)]
        states = {"old": "deleted", "B": "included_auto", "A": "included_auto"}
        artifacts = [{"document_id": k, "pdf_sha256": "a"*64} for k in states]
        with patch.object(ledger, "retrieval_sources", return_value=(artifacts, states)), patch(
            "zoterorag.search.sources.document_identities",
            return_value={identity.document_id: identity for _, identity in rows},
        ):
            hits = select_hits(ledger, rows, 3, False)
            assert [r["chunk_id"] for r, _ in hits] == [2, 3, 4]
            assert hits[0][0]["metadata"]["duplicate_sources"][0]["classification"] == "deleted"
            assert hits[2][0]["metadata"]["dedup_warning"]
            assert [r["chunk_id"] for r, _ in select_hits(ledger, rows, 4, True)] == [1, 2, 3, 4]
    finally:
        ledger.close()


def test_inspect(tmp_path):
    path = tmp_path / "example.sqlite"
    db = sqlite3.connect(path)
    db.executescript("CREATE TABLE t(x); INSERT INTO t VALUES (1),(2);")
    db.close()
    assert tools.inspect_db(path)["tables"]["t"] == ["x"]
    assert tools.inspect_db(path, limit=1, sql="SELECT x FROM t WHERE x>=?", params=[1])["truncated"]
    for sql in ["DELETE FROM t", "WITH x AS (SELECT 1) DELETE FROM t", "PRAGMA query_only=0",
                "SELECT load_extension('abc')", "SELECT 1; DROP TABLE t", "ATTACH ':memory:' AS x"]:
        with pytest.raises((sqlite3.Error, ValueError)):
            tools.inspect_db(path, sql=sql)
    assert tools.inspect_db(path, sql="SELECT count(*) FROM t")["rows"] == [(2,)]
    assert tools.inspect_json({"a": [[1, 2]]}, "a.0", 1)["value"] == [1]
    with pytest.raises(ValueError):
        tools.inspect_json("x" * 66000)


def test_lines(tmp_path, monkeypatch):
    path = tmp_path / "a b.md"
    path.write_text("a.b\naxb\na.b\n", encoding="utf8")
    expected = {"matches": ["1:a.b"], "truncated": True}
    assert tools.find_lines(path, "a.b", 1) == expected
    monkeypatch.setattr(tools.shutil, "which", lambda _: "system-rg")
    assert tools.find_rg() == "system-rg"
    monkeypatch.setattr(tools, "find_rg", lambda: None)
    assert tools.find_lines(path, "a.b", 1) == expected
