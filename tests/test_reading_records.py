"""Read-only Zotero fixtures. No desktop, network, model or working library needed."""

import json
import sqlite3
from dataclasses import replace
from unittest.mock import Mock, patch
from urllib.parse import parse_qs, urlsplit

import pytest

from tests.test_mcp_tools import build_context, seed_library
from zoterorag.db import StateLedger
from zoterorag.mcp import (
    zotero_rag_get_document,
    zotero_rag_metadata_search,
    zotero_rag_search_collection,
    zotero_rag_search_multimodal,
    zotero_rag_search_reading_records,
    zotero_rag_search_text,
)
from zoterorag.mcp.compact import compact_evidence
from zoterorag.zotero.local_api import LocalZotero, Snapshot, SnapshotError
from zoterorag.zotero.reading import (
    STAGE,
    page_index,
    refresh,
    refresh_all,
    replace_snapshot,
    search_records,
)

PARENT = "PARENT01"
PDF = "PAPER001"
DUAL = "BILING01"
DATE = "2026-11-01T00:00:00Z"


def annotation(key, pdf, page, **values):
    return dict(
        key=key,
        itemType="annotation",
        parentItem=pdf,
        version=0,
        dateModified=DATE,
        annotationPosition=json.dumps({"pageIndex": page, "rects": [[9, 8, 7, 6]]}),
        annotationType="underline",
        **values,
    )


def snapshot():
    return Snapshot(
        {"key": PARENT, "itemType": "preprint", "version": 2, "title": "Example"},
        {
            k: dict(
                key=k,
                itemType="attachment",
                parentItem=PARENT,
                contentType="application/pdf",
                filename=name,
                linkMode="imported_file",
                version=3,
            )
            for k, name in ((PDF, "paper.pdf"), (DUAL, "article_zh-CN_dual.pdf"))
        },
        [
            dict(
                key="USERNT01",
                itemType="note",
                parentItem=PARENT,
                dateModified=DATE,
                version=0,
                note="<div><p>PrivateToken &amp; 20%</p><script>ignore()</script><p>思考</p></div>",
            )
        ],
        [
            annotation(
                "ANN00001",
                PDF,
                3,
                annotationText="Some Quote",
                annotationComment="复核",
            ),
            annotation(
                "ANN00002",
                DUAL,
                0,
                annotationText="右栏",
                annotationComment="[AI] 暂存",
            ),
        ],
        "fixture",
        5,
        "local",
    )


def client(source):
    return Mock(snapshot=Mock(return_value=source))


@pytest.fixture
def ledger(tmp_path):
    db = StateLedger(tmp_path / "state.sqlite")
    yield db
    db.close()


def _row(value):
    return {
        "key": value["key"],
        "version": value["version"],
        "library": {"type": "user", "id": 123},
        "data": value,
    }


class Paged(LocalZotero):
    def __init__(self, defect=None):
        self.sample = snapshot()
        self.paths = []
        self.defect = defect

    def _get(self, path):
        self.paths.append(path)
        parsed = urlsplit(path)
        args = parse_qs(parsed.query)
        sample = self.sample
        headers = {"zotero-server-id": "local", "last-modified-version": "5"}
        if parsed.path.endswith(PARENT):
            headers["last-modified-version"] = "2"
            return headers, {**_row(sample.parent), "meta": {"numChildren": 3}}
        if parsed.path.endswith("/children"):
            headers["total-results"] = "3"
            return headers, [
                _row(obj) for obj in [*sample.pdfs.values(), *sample.notes]
            ]
        assert args["itemType"] == ["annotation"] and "since" not in args
        start = int(args["start"][0])
        headers["total-results"] = "101"
        if not start:
            return headers, [
                _row(annotation(f"OTHER{i:03d}", "OTHERPDF", 0)) for i in range(99)
            ] + [_row(sample.annotations[0])]
        assert start == 100
        last = _row(sample.annotations[1])
        if self.defect == "server":
            headers["zotero-server-id"] = "different"
        if self.defect == "version":
            headers["last-modified-version"] = "6"
        if self.defect == "count":
            headers["total-results"] = "102"
        if self.defect == "empty":
            return headers, []
        if self.defect == "wrong_library":
            last["library"]["type"] = "group"
        if self.defect == "duplicate":
            last = _row(sample.annotations[0])
        if self.defect == "orphan":
            del last["data"]["parentItem"]
        if self.defect == "unexpected_next":
            headers["link"] = '<other>; rel="next"'
        return headers, [last]


def test_page_all_annotations_without_since_or_attachment_children(ledger):
    source = Paged()
    report = refresh(ledger, PARENT, client=source)
    assert (
        report["library_version"] == 5
        and report["annotation_count"] == 2
        and report["note_count"] == 1
    )
    assert len(source.paths) == 5
    assert not any(PDF in p or DUAL in p for p in source.paths)
    assert all(
        "OTHER" not in r["record_key"] for r in search_records(ledger)["records"]
    )


@pytest.mark.parametrize(
    "defect",
    [
        "server",
        "version",
        "count",
        "empty",
        "wrong_library",
        "duplicate",
        "orphan",
        "unexpected_next",
    ],
)
def test_partial_or_mixed_read_cannot_delete(ledger, defect):
    refresh(ledger, PARENT, client=client(snapshot()))
    prior = search_records(ledger)
    with pytest.raises(SnapshotError):
        refresh(ledger, PARENT, client=Paged(defect))
    assert search_records(ledger) == prior


def test_only_loopback_get_and_reject_redirects():
    with patch("zoterorag.zotero.local_api.http.client.HTTPConnection") as conn:
        with pytest.raises(SnapshotError):
            LocalZotero().snapshot("../items")
        conn.assert_not_called()
        conn.return_value.getresponse.return_value.status = 302
        with pytest.raises(SnapshotError, match="302"):
            LocalZotero().snapshot(PARENT)
        conn.assert_called_once_with("127.0.0.1", 23119, timeout=10)
        assert conn.return_value.request.call_args.args == (
            "GET",
            f"/api/users/0/items/{PARENT}",
        )
        conn.return_value.close.assert_called_once()


def test_before_scan_search_filter_and_idempotent_deletion(ledger):
    assert search_records(ledger, parent_key=PARENT)["refreshed_at"] is None
    src = snapshot()
    src.annotations.append(annotation("ANN00003", DUAL, 0))
    src.annotations.append(annotation("ANN00004", PDF, None))
    for _ in range(2):
        assert refresh(ledger, PARENT, client=client(src))["removed"] == 0
    assert len(search_records(ledger, parent_key=PARENT)["records"]) == 5
    assert len(search_records(ledger, page=1, attachment_key=DUAL)["records"]) == 2
    (note,) = search_records(ledger, kind="note", query="20%")["records"]
    assert note["body"] == "PrivateToken & 20%\n思考" and note["origin"] == "unknown"
    assert note["page"] is None and note["attachment_key"] is None
    assert not search_records(ledger, query="' OR 1=1 --")["records"]
    assert not search_records(ledger, query="_")["records"]
    (ai,) = search_records(ledger, origin="agent", query="右栏")["records"]
    assert ai["page"] == 1 and ai["link"].endswith(
        f"/{DUAL}?page=1&annotation=ANN00002"
    )
    assert "original_link" not in ai and "rects" not in json.dumps(ai)
    assert search_records(ledger, query="some quote")["records"][0]["page"] == 4
    (unknown,) = search_records(ledger, record_key="ANN00004")["records"]
    assert unknown["page"] is None and "?page" not in unknown["link"]
    assert search_records(ledger, limit=1)["has_more"]
    assert not search_records(ledger, limit=1, offset=4)["has_more"]
    src.annotations.pop()
    assert refresh(ledger, PARENT, client=client(src))["removed"] == 1
    assert len(search_records(ledger)["records"]) == 4
    assert (
        not ledger.list_attachments()
        and not ledger.list_extract_jobs()
        and not ledger.list_jobs()
    )
    assert not ledger.list_normalized_artifacts()


@pytest.mark.parametrize(
    "raw",
    ["bad json", {"pageIndex": -1}, {"pageIndex": False}, {"pageIndex": "1"}, None],
)
def test_missing_page_never_becomes_first_page(raw):
    assert page_index(raw) is None


def test_preview_and_explicit_expansion(ledger):
    src = snapshot()
    text = "a" * 500 + "Target" + "b" * 500
    src.notes[0]["note"] = text
    refresh(ledger, PARENT, client=client(src))
    (preview,) = search_records(ledger, query="target")["records"]
    assert (
        "Target" in preview["body"]
        and preview["truncated"]
        and len(preview["body"]) < 200
    )
    assert (
        search_records(ledger, record_key=preview["record_key"])["records"][0]["body"]
        == text
    )
    for filters in (
        {"limit": 101},
        {"page": 0},
        {"record_key": "nope"},
        {"kind": "bogus"},
        {"offset": -1},
    ):
        with pytest.raises(ValueError):
            search_records(ledger, **filters)


def test_snapshot_staleness_rollback_and_isolation(ledger):
    src = snapshot()
    refresh(ledger, PARENT, client=client(src))
    other = replace(
        src,
        parent={**src.parent, "key": "OTHER001"},
        pdfs={},
        annotations=[],
        notes=[{**src.notes[0], "parentItem": "OTHER001", "key": "OTHER999"}],
    )
    refresh(ledger, "OTHER001", client=client(other))
    previous = search_records(ledger)
    for bad in (
        replace(src, version=4),
        replace(src, server="other"),
        replace(src, pdfs={}, annotations=[]),
        replace(src, notes=[{**src.notes[0], "dateModified": "2020-01-01T00:00:00Z"}]),
    ):
        with pytest.raises(SnapshotError):
            refresh(ledger, PARENT, client=client(bad))
    with pytest.raises(SnapshotError, match="Concurrent"):
        replace_snapshot(ledger, PARENT, src, None)
    # A late INSERT conflict must roll back the DELETE and all earlier INSERTs.
    src.notes.append({**src.notes[0], "key": "OTHER999"})
    with pytest.raises(sqlite3.IntegrityError):
        refresh(ledger, PARENT, client=client(src))
    assert search_records(ledger) == previous
    assert ledger.get_checkpoint(PARENT, STAGE)["payload"]["version"] == 5
    refresh(ledger, PARENT, client=client(replace(src, notes=[], annotations=[])))
    assert len(search_records(ledger)["records"]) == 1
    assert search_records(ledger, parent_key=PARENT)["refreshed_at"] is not None


def test_same_version_and_second_cannot_overwrite_newer_refresh(ledger):
    src = snapshot()
    with patch("zoterorag.zotero.reading.utc_now", return_value=DATE):
        refresh(ledger, PARENT, client=client(src))
        old = ledger.get_checkpoint(PARENT, STAGE)
        refresh(ledger, PARENT, client=client(replace(src, notes=[])))
        with pytest.raises(SnapshotError, match="Concurrent"):
            replace_snapshot(ledger, PARENT, src, old)
    assert not search_records(ledger, kind="note")["records"]


def test_default_hints_only_after_ranking_and_never_in_evidence(tmp_path):
    context = build_context(tmp_path)
    ledger = context.ledger
    try:
        seed_library(context)
        ledger.conn.execute(
            "UPDATE attachments SET parent_key=? WHERE attachment_key='ATT1'", (PARENT,)
        )
        ledger.replace_attachment_collections("ATT1", ["BOOKS"])

        def responses():
            return [
                zotero_rag_search_text(context, query="figure evidence"),
                zotero_rag_search_text(
                    context,
                    query="figure evidence",
                    include_vector=False,
                    include_fulltext=True,
                ),
                zotero_rag_search_multimodal(context, query_text="figure evidence"),
                zotero_rag_search_text(
                    context, query="figure evidence", context_chars=4000
                ),
                zotero_rag_search_multimodal(
                    context, query_text="figure evidence", context_chars=4000
                ),
                zotero_rag_metadata_search(context, query="Figure Paper"),
                zotero_rag_search_collection(context, collection_key="BOOKS"),
                zotero_rag_get_document(context, document_id="DOC1"),
            ]

        with patch("zoterorag.embeddings.qwen._load_requests_client") as http:
            reply = http.return_value.post.return_value
            reply.status_code = 200
            reply.json.return_value = {
                "output": {"embeddings": [{"embedding": [1.0] * 256}]}
            }
            before = responses()
            refresh(ledger, PARENT, client=client(snapshot()))
            after = responses()
        for old, new in zip(before, after):
            assert old.get("results") or old.get("document")
            assert "reading_hints" not in old
            assert new.pop("reading_hints") == {
                PARENT: {"annotation_count": 2, "note_count": 1}
            }
            assert old == new
            assert "PrivateToken" not in json.dumps(new)
        assert "PrivateToken" not in str(http.mock_calls)
        assert not zotero_rag_metadata_search(context, query="PrivateToken")["results"]
        assert not zotero_rag_search_text(
            context, query="PrivateToken", include_fulltext=True, include_vector=False
        )["results"]
        assert (
            len(
                zotero_rag_search_reading_records(context, query="PrivateToken")[
                    "records"
                ]
            )
            == 1
        )
    finally:
        ledger.close()


def test_hints_bounded_once_and_only_for_returned_documents():
    hints = {k: {"annotation_count": 2, "note_count": 1} for k in (PARENT, "OTHER001")}
    hits = [
        dict(
            document_id=f"doc{i}",
            chunk_id=str(i),
            parent_item_key=parent,
            text="段落" * 140,
        )
        for i, parent in enumerate((PARENT, PARENT, "OTHER001"))
    ]
    result = compact_evidence(hits, [], context_chars=1024, hints=hints)
    assert len(json.dumps(result, ensure_ascii=False)) <= 1024
    assert result["reading_hints"] == {PARENT: hints[PARENT]}
    assert "doc2" not in result["documents"]
    assert result["budget_exhausted"]


class AllRecords(LocalZotero):
    def __init__(self):
        self.sample = snapshot()
        self.other = {
            **self.sample.notes[0],
            "key": "OTHER999",
            "parentItem": "OTHER001",
        }
        self.other_parent = {**self.sample.parent, "key": "OTHER001"}
        self.changed = False

    def _get(self, path):
        args = parse_qs(urlsplit(path).query)
        rows = []
        if args.get("itemType") == ["note"]:
            rows = [
                *self.sample.notes,
                {**self.sample.notes[0], "key": "LOOSE001", "parentItem": None},
            ]
            if self.other:
                rows.append(self.other)
        elif args.get("itemType") == ["annotation"]:
            rows = self.sample.annotations
        else:
            keys = set(args["itemKey"][0].split(","))
            if keys == {PDF, DUAL}:
                rows = [*self.sample.pdfs.values(), *self.sample.annotations]
            else:
                assert keys == {PARENT, "OTHER001"}
                rows = [
                    self.sample.parent,
                    *self.sample.pdfs.values(),
                    *self.sample.notes,
                    *self.sample.annotations,
                    self.other_parent,
                ]
                if self.other:
                    rows.append(
                        {**self.other, "note": "changed"}
                        if self.changed
                        else self.other
                    )
        headers = {
            "total-results": str(len(rows)),
            "last-modified-version": "9",
            "zotero-server-id": "personal",
        }
        return headers, [
            {
                **_row(r),
                "meta": {
                    "numChildren": sum(x.get("parentItem") == r["key"] for x in rows)
                },
            }
            for r in rows
        ]


def test_bulk_refresh_is_manual_complete_and_catches_last_note_deleted(ledger):
    api = AllRecords()
    result = refresh_all(ledger, client=api)
    assert (
        result["parents"] == 2
        and result["note_count"] == 2
        and result["annotation_count"] == 2
    )
    before = search_records(ledger)
    assert len(before["records"]) == 4
    api.changed = True
    with pytest.raises(SnapshotError, match="notes changed"):
        refresh_all(ledger, client=api)
    assert search_records(ledger) == before
    api.other = None
    assert refresh_all(ledger, client=api)["removed"] == 1
    assert not search_records(ledger, parent_key="OTHER001")["records"]
    assert (
        not ledger.list_jobs()
        and not ledger.list_attachments()
        and not ledger.list_extract_jobs()
    )


def test_a_failed_bulk_write_rolls_back_all_parents(ledger):
    api = AllRecords()
    refresh_all(ledger, client=api)
    previous = search_records(ledger)
    ledger.conn.execute("""CREATE TRIGGER reject_new BEFORE INSERT ON reading_records
                      WHEN NEW.record_key='OTHER999' BEGIN SELECT RAISE(ABORT,'test rollback'); END""")
    api.sample.notes[0]["note"] = "edited"
    with pytest.raises(sqlite3.IntegrityError):
        refresh_all(ledger, client=api)
    assert search_records(ledger) == previous
