"""Read-only comparison of the live personal library, scan source and RAG ledger."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

from ..config import PathsConfig
from ..pdf_pages import get_pdf_page_count
from .local_api import LocalZotero, Snapshot, item_key
from .roles import INCLUDED, file_digest, looks_bilingual, pdf_block_reason
from .shadow import zotero_read_source


def _read_rows(
    path: Path, sql: str, parent_key: str, *, immutable: bool
) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    uri = path.resolve().as_uri() + "?mode=ro" + ("&immutable=1" if immutable else "")
    with closing(sqlite3.connect(uri, uri=True, timeout=2)) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA query_only=ON")
        return {
            row["attachment_key"]: dict(row) for row in db.execute(sql, (parent_key,))
        }


def local_pdf(storage: Path, obj: dict[str, Any]) -> Path | None:
    name = obj.get("filename")
    if (
        not isinstance(name, str)
        or not name
        or any(c in name for c in ("/", "\\", ":", "\0"))
        or name in (".", "..")
        or obj.get("linkMode") not in ("imported_file", "imported_url")
    ):
        return None
    root = storage.resolve()
    path = (root / item_key(obj["key"]) / name).resolve()
    if path.parent != root / obj["key"] or not path.is_file():
        return None
    return path


def check_parent(
    paths: PathsConfig, parent_key: str, *, client: LocalZotero | None = None
) -> dict[str, Any]:
    snapshot = (client or LocalZotero()).snapshot(item_key(parent_key))
    if snapshot.key != parent_key:
        raise ValueError("Parent key mismatch")
    # Use the same committed view as the scanner, including an active WAL.
    source_sql = """
        SELECT a.key AS attachment_key, ia.path AS relative_path
        FROM itemAttachments ia JOIN items a ON a.itemID=ia.itemID
        JOIN items p ON p.itemID=ia.parentItemID JOIN libraries l ON l.libraryID=p.libraryID
        WHERE p.key=? AND l.type='user' AND ia.contentType='application/pdf'
        AND NOT EXISTS (SELECT 1 FROM deletedItems d WHERE d.itemID IN (a.itemID,p.itemID))
        """
    with zotero_read_source(paths.zotero_db, timeout_seconds=2) as (path, immutable):
        source = _read_rows(path, source_sql, parent_key, immutable=immutable)
    # SELECT * deliberately supports pre-migration ledgers. Only facts below
    # are returned. Do not initialize the runtime or register any index here.
    scanned = _read_rows(
        paths.state_db,
        """SELECT * FROM attachments
        WHERE parent_key=? AND classification!='deleted' AND content_type='application/pdf'""",
        parent_key,
        immutable=False,
    )
    attachments = []
    for key, obj in snapshot.pdfs.items():
        row = scanned.get(key)
        path = local_pdf(paths.zotero_storage, obj)
        filename = obj.get("filename") or ""
        relative = "storage:" + filename
        pages = get_pdf_page_count(path) if path else None
        digest = file_digest(path) if path else None
        reason = _check_pdf(path, relative, pages, digest, source.get(key), row)
        attachments.append(
            {
                "attachment_key": key,
                "filename": filename,
                "version": obj["version"],
                "pages": pages,
                "sha256": digest,
                "bytes": path.stat().st_size if path else None,
                "visible_in_sqlite": key in source,
                "scanned": row is not None,
                "classification": row.get("classification") if row else None,
                "pdf_role": row.get("pdf_role") if row else None,
                "bilingual_signal": looks_bilingual(filename),
                "annotation_count": sum(
                    a["parentItem"] == key for a in snapshot.annotations
                ),
                "status": reason or "ready_for_plan",
            }
        )
    return {
        **parent_summary(snapshot),
        "attachments": attachments,
        "ready_for_plan": [
            a["attachment_key"] for a in attachments if a["status"] == "ready_for_plan"
        ],
        "ledger_only": sorted(set(scanned) - set(snapshot.pdfs)),
        "dry_run": True,
    }


def parent_summary(snapshot: Snapshot) -> dict[str, Any]:
    return {
        "parent_item_key": snapshot.key,
        "title": snapshot.parent.get("title"),
        "library_version": snapshot.version,
        "parent_version": snapshot.parent["version"],
        "note_count": len(snapshot.notes),
        "annotation_count": len(snapshot.annotations),
    }


def _check_pdf(path, relative, pages, digest, source, row) -> str | None:
    if not source or source["relative_path"] != relative:
        return "waiting_for_sqlite"
    if not row or row["relative_path"] != relative:
        return "needs_scan"
    reason = pdf_block_reason(row)
    if reason:
        return reason
    if path is None or not pages:
        return "missing_or_unreadable_pdf"
    if row.get("pdf_role") and row.get("role_sha256") != digest:
        return "reconfirm_pdf_role"
    if (
        not row["file_exists"]
        or not row["file_path"]
        or Path(row["file_path"]).resolve() != path
        or row["file_size"] != path.stat().st_size
        or row["file_mtime"] != path.stat().st_mtime
    ):
        return "needs_scan"
    if row["classification"] not in INCLUDED:
        return row["classification"]
    return None


def checked_source(
    paths: PathsConfig,
    parent_key: str,
    attachment_key: str,
    expected_digest: str | None,
) -> dict[str, Any]:
    key = item_key(attachment_key)
    check = check_parent(paths, parent_key)
    row = next(
        (item for item in check["attachments"] if item["attachment_key"] == key), None
    )
    if not row or key not in check["ready_for_plan"]:
        reason = row["status"] if row else "missing_from_zotero_parent"
        raise ValueError(f"{key}: {reason}")
    if expected_digest is not None and expected_digest != row["sha256"]:
        raise ValueError(f"{key}: PDF changed since review")
    return row
