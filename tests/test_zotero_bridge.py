"""Exercise the checked workflow on disposable Zotero and RAG fixtures."""

from contextlib import closing
from dataclasses import replace
import json
import sqlite3
import subprocess
from unittest.mock import Mock, patch

import pytest

from tests.test_cli import run_main, write_config
from tests.test_reading_records import DUAL, PARENT, PDF, annotation, client, snapshot
from zoterorag.config import load_config
from zoterorag.db import StateLedger
from zoterorag.extractors.manager import ExtractionManager, ExtractionRequest
from zoterorag.pipeline.ingest import (
    _execute_extract_stage,
    create_ingest_plan,
    resume_ingest_job,
    start_ingest_job,
)
from zoterorag.zotero import agent
from zoterorag.zotero.local_api import LocalZotero
from zoterorag.zotero.preflight import check_parent
from zoterorag.zotero.reading import refresh, search_records
from zoterorag.zotero.roles import require_body_source, set_pdf_role


def make_pdf(path, pages=4, text="Unique selection. Another word. Another word."):
    fitz = pytest.importorskip("fitz")
    path.parent.mkdir(parents=True, exist_ok=True)
    with fitz.open() as doc:
        for _ in range(pages):
            doc.new_page().insert_text((40, 80), text)
        path.write_bytes(doc.tobytes())


def attachment(path, parent=PARENT):
    key = path.parent.name
    return dict(
        attachment_key=key,
        parent_key=parent,
        relative_path="storage:" + path.name,
        title="Sample Paper",
        content_type="application/pdf",
        file_path=str(path),
        classification="included_auto" if key == PDF else "included_manual",
        file_exists=True,
        file_size=path.stat().st_size,
        file_mtime=path.stat().st_mtime,
    )


@pytest.fixture
def library(tmp_path):
    config = write_config(tmp_path)
    paths = load_config(config).paths
    pdfs = {
        key: paths.zotero_storage / key / obj["filename"]
        for key, obj in snapshot().pdfs.items()
    }
    with closing(sqlite3.connect(paths.zotero_db)) as db:
        db.executescript("""
          CREATE TABLE items(itemID INTEGER PRIMARY KEY,key TEXT,libraryID INTEGER);
          CREATE TABLE itemAttachments(itemID INTEGER PRIMARY KEY,parentItemID INTEGER,contentType TEXT,path TEXT);
          CREATE TABLE deletedItems(itemID INTEGER);
          CREATE TABLE libraries(libraryID INTEGER,type TEXT);
          INSERT INTO libraries VALUES(1,'user');
        """)
        db.execute("INSERT INTO items VALUES (1,?,1)", (PARENT,))
        for idx, (key, path) in enumerate(pdfs.items(), 2):
            make_pdf(path)
            db.execute("INSERT INTO items VALUES (?, ?, 1)", (idx, key))
            db.execute(
                "INSERT INTO itemAttachments VALUES (?,1,'application/pdf',?)",
                (idx, "storage:" + path.name),
            )
        db.commit()
    with closing(StateLedger(paths.state_db)) as ledger:
        yield paths, ledger, pdfs, config


def test_lag_only_dual_and_manual_conflict_never_select_a_reading_copy(library):
    paths, ledger, pdfs, config = library
    live = snapshot()
    report = check_parent(paths, PARENT, client=client(live))
    assert {r["status"] for r in report["attachments"]} == {"needs_scan"}
    assert not report["ready_for_plan"] and not ledger.list_jobs()
    ledger.upsert_attachments([attachment(pdfs[DUAL])])
    only = replace(live, pdfs={DUAL: live.pdfs[DUAL]}, annotations=live.annotations[1:])
    assert not check_parent(paths, PARENT, client=client(only))["ready_for_plan"]
    assert not create_ingest_plan(ledger, zotero_key=PARENT)["documents"]
    assert not create_ingest_plan(ledger, zotero_key=PDF)["documents"]
    with closing(sqlite3.connect(paths.zotero_db)) as db:
        db.execute("INSERT INTO deletedItems VALUES(2)")
        db.commit()
    ledger.upsert_attachments([attachment(pdfs[PDF])])
    report = check_parent(paths, PARENT, client=client(live))
    assert report["attachments"][0]["status"] == "waiting_for_sqlite"
    with patch.object(LocalZotero, "snapshot", return_value=live):
        with pytest.raises(ValueError, match="waiting_for_sqlite"):
            start_ingest_job(ledger, zotero_key=PDF, checked_parent=PARENT, paths=paths)
    assert not ledger.list_jobs()
    set_pdf_role(ledger, DUAL, "bilingual")
    plan = create_ingest_plan(ledger, zotero_key=DUAL, mode="full")
    assert (
        not plan["documents"]
        and plan["skipped"][0]["reason"] == "bilingual_review_conflict"
    )
    with pytest.raises(ValueError, match="bilingual"):
        _execute_extract_stage(
            ledger=ledger,
            job_id="old",
            attachment_key=DUAL,
            document={"stages": [{"stage": "extract", "status": "pending"}]},
            extract_manager=Mock(),
            extract_cache_dir=paths.extract_cache_dir,
            extract_config=Mock(),
        )
    manager = ExtractionManager(ledger=ledger, cache_dir=paths.extract_cache_dir)
    with pytest.raises(ValueError, match="bilingual"):
        manager.submit_only(ExtractionRequest(pdfs[DUAL], attachment_key=DUAL))
    assert not ledger.list_extract_jobs()


def test_checked_plan_only_resumes_identical_pdf(library):
    paths, ledger, pdfs, config = library
    ledger.upsert_attachments(map(attachment, pdfs.values()))
    args = ["--config", str(config), "ingest"]
    with patch.object(LocalZotero, "snapshot", return_value=snapshot()):
        code, result = run_main(
            [*args, "start", "--checked-parent", PARENT, "--zotero-key", PDF]
        )
        assert code == 0 and result["job"]["status"] == "planned"
        (doc,) = result["plan"]["documents"]
        assert (
            doc["attachment_key"] == PDF
            and doc["pages"] == 4
            and len(doc["expected_pdf_sha256"]) == 64
        )
        job_id = result["job"]["job_id"]
        assert run_main([*args, "resume", job_id])[0] == 0
        assert (
            run_main(
                [*args, "start", "--checked-parent", PARENT, "--zotero-key", DUAL]
            )[0]
            == 1
        )
        make_pdf(pdfs[PDF], text="a different revision")
        ledger.upsert_attachments([attachment(pdfs[PDF])])
        with pytest.raises(ValueError, match="changed since review"):
            resume_ingest_job(ledger, job_id, paths=paths)
    assert not ledger.list_extract_jobs()


@pytest.mark.parametrize("split", [False, True])
def test_checked_plan_rejects_old_ocr_before_normalization(library, split):
    paths, ledger, pdfs, _ = library
    ledger.upsert_attachments([attachment(pdfs[PDF])])
    digest = agent.file_digest(pdfs[PDF])
    selected = ["1-2", "3-4"] if split else [""]
    ids = [
        ledger.upsert_extract_job(
            dict(
                attachment_key=PDF,
                pdf_sha256=digest,
                selected_pages=pages,
                cache_key=f"old-{i}",
                provider="deepseek",
                provider_version="v1",
                options_hash="fixture",
                state="downloaded",
                local_stage="downloaded",
            )
        )["job_id"]
        for i, pages in enumerate(selected)
    ]
    if split:
        merged = paths.data_dir / "merged.md"
        merged.write_text("old version", encoding="utf-8")
        ledger.checkpoint(
            PDF,
            "extract",
            "done",
            {
                "segment_job_ids": ids,
                "merged_markdown": str(merged),
            },
        )
    options = dict(zotero_key=PDF, checked_parent=PARENT, paths=paths)
    with patch.object(LocalZotero, "snapshot", return_value=snapshot()):
        assert start_ingest_job(ledger, **options)["job"]["status"] == "planned"
        # Only the last segment belongs to a prior edition.
        ledger.conn.execute(
            "UPDATE extract_jobs SET pdf_sha256=? WHERE job_id=?", ("0" * 64, ids[-1])
        )
        with pytest.raises(ValueError, match="cached OCR"):
            start_ingest_job(ledger, **options)
        assert len(ledger.list_jobs()) == 1
        # A fresh full plan intentionally does not reuse the mismatched stage.
        assert (
            start_ingest_job(ledger, **options, mode="full")["job"]["status"]
            == "planned"
        )


def test_roles_persist_independently_pairing_rechecks_bounds_and_both_hashes(library):
    paths, ledger, pdfs, _ = library
    ledger.upsert_attachments(map(attachment, pdfs.values()))
    initial = ledger.get_attachment(PDF)
    with pytest.raises(ValueError, match="confirmed original"):
        set_pdf_role(ledger, DUAL, "bilingual", PDF)
    set_pdf_role(ledger, PDF, "original")
    set_pdf_role(ledger, DUAL, "bilingual", PDF)
    ledger.upsert_attachments(map(attachment, pdfs.values()))
    assert (
        ledger.get_attachment(PDF)["content_fingerprint"]
        == initial["content_fingerprint"]
    )
    assert ledger.get_attachment(PDF)["scan_status"] == "unchanged"
    assert ledger.get_attachment(DUAL)["original_attachment_key"] == PDF
    live = snapshot()
    live.annotations.append(annotation("BOUNDS01", DUAL, 4))
    refresh(ledger, PARENT, client=client(live))

    def dual():
        return search_records(ledger, record_key="ANN00002")["records"][0]

    assert dual()["link"].endswith(f"/{DUAL}?page=1&annotation=ANN00002")
    assert dual()["original_link"].endswith(f"/{PDF}?page=1")
    assert (
        "original_link"
        not in search_records(ledger, record_key="BOUNDS01")["records"][0]
    )
    old = pdfs[DUAL].read_bytes()
    make_pdf(pdfs[DUAL], pages=2)
    assert "original_link" not in dual()
    with pytest.raises(ValueError, match="counts differ"):
        set_pdf_role(ledger, DUAL, "bilingual", PDF)
    pdfs[DUAL].write_bytes(old)
    make_pdf(pdfs[PDF], text="new original")
    assert "original_link" not in dual()
    with pytest.raises(ValueError, match="changed"):
        require_body_source(ledger, PDF)
    set_pdf_role(ledger, PDF, "original")
    assert ledger.get_attachment(DUAL)["original_attachment_key"] is None
    ledger.upsert_attachments([attachment(pdfs[DUAL], "OTHER001")])
    with pytest.raises(ValueError, match="same parent"):
        set_pdf_role(ledger, DUAL, "bilingual", PDF)


def test_explicit_role_can_resolve_false_positive_without_changing_review(library):
    _, ledger, pdfs, _ = library
    ledger.upsert_attachments(
        [{**attachment(pdfs[DUAL]), "classification": "needs_review"}]
    )
    set_pdf_role(ledger, DUAL, "original")
    assert not create_ingest_plan(ledger, zotero_key=DUAL)["documents"]
    ledger.upsert_attachments([attachment(pdfs[DUAL])])
    assert len(create_ingest_plan(ledger, zotero_key=DUAL)["documents"]) == 1
    ledger.upsert_attachments([attachment(pdfs[DUAL], "OTHER001")])
    assert not create_ingest_plan(ledger, zotero_key=DUAL)["documents"]


def test_agent_note_create_only_and_verify_after_timeout(library):
    paths, ledger, _, config = library
    before = snapshot()
    after = snapshot()
    after.notes.append(
        {**before.notes[0], "key": "NEWNOTE1", "note": "<p>[AI] 第四页 &amp; 待查</p>"}
    )
    args = [
        "--config",
        str(config),
        "reading",
        "note",
        "--parent-key",
        PARENT,
        "--text",
        "[AI] 第四页 & 待查",
    ]
    status = Mock(
        returncode=0,
        stdout="Write mode: local — local API\nServer ID: local\nZotero supports local writes: yes\nWeb API credentials: not set\n",
    )
    with (
        patch.object(
            LocalZotero, "snapshot", side_effect=[before, before, after, after]
        ),
        patch.object(agent, "_program", side_effect=lambda name: name),
        patch.object(
            agent.subprocess,
            "run",
            side_effect=[status, subprocess.TimeoutExpired("zotero-cli", 60)],
        ) as run,
    ):
        code, plan = run_main(args)
        assert code == 0 and plan["tool"] == "zotero_manage_note"
        assert plan["arguments"] == dict(
            action="create", item_key=PARENT, note_text="<p>[AI] 第四页 &amp; 待查</p>"
        )
        run.assert_not_called()
        code, result = run_main([*args, "--execute"])
        assert (
            code == 0
            and result["status"] == "created"
            and result["record_key"] == "NEWNOTE1"
        )
        assert (
            result["snapshot"]["note_count"] == 2
            and result["snapshot"]["annotation_count"] == 2
        )
        assert run.call_count == 2
        last = run.call_args
        assert last.args[0] == [
            "zotero-cli",
            "--json",
            "notes",
            "create",
            "--item-key",
            PARENT,
            "--text",
            "-",
        ]
        assert (
            last.kwargs["input"] == plan["arguments"]["note_text"]
            and last.kwargs["env"]["ZOTERO_API_KEY"] == ""
        )
        code, retry = run_main([*args, "--execute"])
        assert code == 1 and retry["status"] == "check_existing" and run.call_count == 2
    (old,) = search_records(ledger, record_key="USERNT01")["records"]
    assert old["body"] == "PrivateToken & 20%\n思考"


@pytest.mark.parametrize(
    "mode,annotation_type",
    [
        ({"selection": "Unique selection"}, "highlight"),
        ({"selection": "Unique selection", "underline": True}, "underline"),
        ({"note": [0.3, 0.6]}, "note"),
        ({"rect": [0.1, 0.2, 0.3, 0.4]}, "image"),
    ],
)
def test_explicit_annotation_is_only_on_selected_pdf(library, mode, annotation_type):
    paths, ledger, _, _ = library
    before, after = snapshot(), snapshot()
    after.annotations.append(
        {
            **annotation("ADDED001", DUAL, 1, annotationComment="[AI] check"),
            "annotationType": annotation_type,
            "annotationText": mode.get("selection", ""),
        }
    )
    with (
        patch.object(agent, "_local_env", return_value={}),
        patch.object(agent, "_program", return_value="zotero-cli"),
        patch.object(agent.subprocess, "run") as send,
    ):
        result = agent.write_record(
            ledger,
            paths.zotero_storage,
            PARENT,
            execute=True,
            client=Mock(snapshot=Mock(side_effect=[before, after])),
            text="check",
            attachment_key=DUAL,
            page=2,
            **mode,
        )
        assert result["status"] == "created" and result["snapshot"]["note_count"] == 1
        assert result["link"].endswith(f"/{DUAL}?page=2&annotation=ADDED001")
        assert len(search_records(ledger, attachment_key=PDF)["records"]) == 1
        command = send.call_args.args[0]
        assert command[:10] == [
            "zotero-cli",
            "--json",
            "ann",
            "create",
            "--attachment-key",
            DUAL,
            "--page",
            "2",
            "--comment",
            "[AI] check",
        ]
        assert ("--underline" in command) == bool(mode.get("underline"))
        assert PDF not in command
        assert "rects" not in json.dumps(search_records(ledger))


def test_ambiguous_annotation_noop_and_misplaced_write_fails_verification(library):
    paths, ledger, _, _ = library
    before = snapshot()
    storage = paths.zotero_storage
    args = dict(text="test", attachment_key=DUAL, page=1)
    with (
        patch.object(agent, "_create") as send,
        patch.object(agent, "_local_env", return_value={}),
    ):
        for options in (
            {},
            {"selection": "Another word"},
            {"selection": "No such quote"},
        ):
            plan = agent.write_record(
                ledger,
                storage,
                PARENT,
                client=client(before),
                execute=True,
                **args,
                **options,
            )
            assert plan["status"] == "suggestion_only" and "tool" not in plan
        send.assert_not_called()
        for extra in (
            {"page": 5},
            {"attachment_key": "OTHER001"},
            {"rect": [0, 0, 0, 0]},
            {"note": [1, 2]},
            {"note": [0.5, 0.5], "selection": "words"},
            {"underline": True},
        ):
            with pytest.raises(ValueError):
                agent.plan_write(before, storage, **{**args, **extra})
        after = snapshot()
        after.annotations.append(
            annotation("WRONG001", PDF, 0, annotationComment="[AI] test")
        )
        result = agent.write_record(
            ledger,
            storage,
            PARENT,
            execute=True,
            client=Mock(snapshot=Mock(side_effect=[before, after])),
            selection="Unique selection",
            underline=True,
            **args,
        )
        assert result["status"] == "unverified" and send.call_count == 1
        assert not search_records(ledger)["records"]


@pytest.mark.parametrize("changes", [{"server": "other"}, {"version": 4}])
def test_never_mix_personal_libraries_even_for_an_unseen_parent(library, changes):
    paths, ledger, _, _ = library
    first = snapshot()
    refresh(ledger, PARENT, client=client(first))
    other = replace(
        first,
        parent={**first.parent, "key": "OTHER001"},
        pdfs={},
        notes=[],
        annotations=[],
        **changes,
    )
    with pytest.raises(ValueError, match="identity or version"):
        refresh(ledger, other.key, client=client(other))
    with patch.object(agent, "_local_env") as authorize:
        with pytest.raises(ValueError, match="identity or version"):
            agent.write_record(
                ledger,
                paths.zotero_storage,
                other.key,
                execute=True,
                client=client(other),
                text="Never submit this note",
            )
        authorize.assert_not_called()
    assert len(search_records(ledger)["records"]) == 3
    assert search_records(ledger, parent_key=other.key)["refreshed_at"] is None


def test_refuse_remote_or_unconfirmed_writes(library):
    paths, ledger, _, _ = library
    with (
        patch.object(agent, "_program", return_value="zotero-mcp"),
        patch.object(
            agent.subprocess,
            "run",
            return_value=Mock(
                returncode=0, stdout="Write mode: hybrid\nServer ID: other"
            ),
        ) as send,
        pytest.raises(ValueError, match="local-only"),
    ):
        agent.write_record(
            ledger,
            paths.zotero_storage,
            PARENT,
            execute=True,
            client=client(snapshot()),
            text="test",
        )
    assert send.call_count == 1 and send.call_args.args[0][-1] == "--status"


def test_cli_role_refresh_search_and_api(library, monkeypatch):
    paths, ledger, pdfs, config = library
    ledger.upsert_attachments(map(attachment, pdfs.values()))
    prefix = ["--config", str(config)]
    args = [*prefix, "reading"]
    with patch.object(LocalZotero, "snapshot", return_value=snapshot()):
        assert run_main([*args, "check", "--parent-key", PARENT])[1][
            "ready_for_plan"
        ] == [PDF]
        assert (
            run_main([*args, "refresh", "--parent-key", PARENT])[1]["annotation_count"]
            == 2
        )
        assert (
            run_main([*args, "role", "--attachment-key", PDF, "--role", "original"])[0]
            == 0
        )
        assert (
            run_main(
                [
                    *args,
                    "role",
                    "--attachment-key",
                    DUAL,
                    "--role",
                    "bilingual",
                    "--original-attachment-key",
                    PDF,
                ]
            )[0]
            == 0
        )
    code, r = run_main([*args, "search", "--query", "右栏", "--page", "1"])
    assert code == 0 and r["records"][0]["original_link"].endswith("?page=1")
    assert (
        run_main([*args, "get", "--record-key", "USERNT01"])[1]["records"][0]["origin"]
        == "unknown"
    )
    assert run_main([*args, "get", "--record-key", "OTHER001"])[0] == 1
    _, response = run_main([*prefix, "search-metadata", "Sample Paper"])
    assert response["reading_hints"][PARENT][
        "note_count"
    ] == 1 and "PrivateToken" not in str(response)
    TestClient = pytest.importorskip("fastapi.testclient").TestClient
    from zoterorag.api.app import create_app

    monkeypatch.setenv("ZOTERORAG_API_TOKEN", "sample")
    with TestClient(create_app(config)) as api:
        headers = {"X-API-Token": "sample"}
        url = "/search/reading-records"
        assert api.post(url, json={}).status_code == 403
        assert api.post(url, json={"page": 0}, headers=headers).status_code == 400
        assert (
            len(
                api.post(url, json={"parent_key": PARENT}, headers=headers).json()[
                    "records"
                ]
            )
            == 3
        )
        meta = api.post(
            "/search/metadata", json={"query": "Sample Paper"}, headers=headers
        ).json()
        assert meta["reading_hints"] == response[
            "reading_hints"
        ] and "PrivateToken" not in str(meta)
