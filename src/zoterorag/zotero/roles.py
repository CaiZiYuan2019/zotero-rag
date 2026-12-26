"""Manual, file-bound PDF roles. Ordinary scans never grant an OCR override."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from ..db import StateLedger
from ..pdf_pages import get_pdf_page_count

ROLES = ("original", "bilingual", "supplement")
INCLUDED = {"included_manual", "included_auto"}


def looks_bilingual(name: str | None) -> bool:
    # An old 'include' can predate the translated attachment. Require explicit
    # role confirmation for the translation plugin's suffix, not e.g. 'residual.pdf'.
    return bool(
        re.search(
            r"(?:^|[_ .:\-])dual(?:[_ .\-]deepseek)?(?:\s*\(\d+\))?\.pdf$|双语|中英对照",
            name or "",
            re.I,
        )
    )


def pdf_block_reason(row: dict[str, Any]) -> str | None:
    if row.get("pdf_role") == "bilingual":
        return (
            "bilingual_review_conflict"
            if row.get("classification") == "included_manual"
            else "bilingual_read_only"
        )
    if row.get("pdf_role") and not row.get("role_sha256"):
        return "reconfirm_pdf_role"
    if not row.get("pdf_role") and looks_bilingual(
        row.get("relative_path") or Path(row.get("file_path") or "").name
    ):
        return "confirm_possible_bilingual"
    if row.get("content_type") and row["content_type"] != "application/pdf":
        return "non_pdf"
    return None


def file_digest(path: Path) -> str:
    from ..extractors.cache import sha256_file

    before = path.stat()
    digest = sha256_file(path)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError("PDF changed while checking it. Scan again.")
    return digest


def require_body_source(
    ledger: StateLedger,
    key: str | None,
    *,
    path: Path | None = None,
    reviewed: bool = False,
) -> dict[str, Any] | None:
    """Fail closed on changed roles at execution, including old jobs and re-embeds."""
    row = ledger.get_attachment(key) if key else None
    if row is None and path is not None:
        # A direct extraction may omit the key. An explicit bilingual role
        # still protects a file with a neutral name such as "paper.pdf".
        resolved = path.resolve()
        for entry in ledger.conn.execute(
            "SELECT file_path FROM attachments WHERE pdf_role='bilingual' AND file_path IS NOT NULL"
        ):
            if Path(entry[0]).resolve() == resolved:
                raise ValueError("bilingual_read_only")
    if row is None:
        if reviewed or (path and looks_bilingual(path.name)):
            raise ValueError(
                f"No confirmed source for {key}. Check the PDF role and scan again."
            )
        return None  # Standalone Markdown / non-Zotero extractions remain supported.
    reason = pdf_block_reason(row)
    if reason:
        raise ValueError(f"{key}: {reason}")
    if reviewed and row["classification"] not in INCLUDED:
        raise ValueError(f"{key}: review required")
    if (
        path is not None
        and row.get("file_path")
        and Path(row["file_path"]).resolve() != path.resolve()
    ):
        raise ValueError(f"{key}: attachment path changed. Scan again.")
    if (
        row.get("pdf_role")
        and file_digest(Path(row.get("file_path") or "")) != row["role_sha256"]
    ):
        raise ValueError(f"{key}: PDF changed. Reconfirm its role.")
    return row


def _pdf(ledger: StateLedger, key: str) -> dict[str, Any]:
    row = ledger.get_attachment(key)
    if (
        not row
        or row["classification"] == "deleted"
        or row.get("content_type") != "application/pdf"
    ):
        raise ValueError(f"{key}: expected a scanned PDF")
    if not row.get("file_exists") or not row.get("file_path"):
        raise ValueError(f"{key}: missing PDF")
    return row


def set_pdf_role(
    ledger: StateLedger,
    attachment_key: str,
    role: str,
    original_attachment_key: str | None = None,
) -> dict[str, Any]:
    if role not in ROLES or (original_attachment_key and role != "bilingual"):
        raise ValueError("Only a bilingual PDF can be paired to an original")
    row = _pdf(ledger, attachment_key)
    path = Path(row["file_path"])
    digest = file_digest(path)
    pages = get_pdf_page_count(path)
    if not pages:
        raise ValueError("Cannot verify PDF page count")
    original_digest = None
    if original_attachment_key:
        original = _pdf(ledger, original_attachment_key)
        if (
            attachment_key == original_attachment_key
            or not row["parent_key"]
            or original["parent_key"] != row["parent_key"]
            or original["pdf_role"] != "original"
        ):
            raise ValueError(
                "Pair requires a distinct confirmed original under the same parent"
            )
        original_path = Path(original["file_path"])
        original_digest = file_digest(original_path)
        if (
            original_digest != original["role_sha256"]
            or get_pdf_page_count(original_path) != pages
        ):
            raise ValueError("Original changed or page counts differ. Leave unpaired.")
    with ledger.conn as conn:
        conn.execute("BEGIN IMMEDIATE")
        if ledger.get_attachment(attachment_key) != row or (
            original_attachment_key
            and ledger.get_attachment(original_attachment_key) != original
        ):
            raise ValueError("Attachment changed during confirmation")
        conn.execute(
            """UPDATE attachments SET pdf_role=?, role_sha256=?, original_attachment_key=?,
                   original_sha256=? WHERE attachment_key=?""",
            (role, digest, original_attachment_key, original_digest, attachment_key),
        )
        if role != "original" or row.get("role_sha256") != digest:
            conn.execute(
                """UPDATE attachments SET original_attachment_key=NULL, original_sha256=NULL
                   WHERE original_attachment_key=?""",
                (attachment_key,),
            )
    return {
        "attachment_key": attachment_key,
        "pdf_role": role,
        "original_attachment_key": original_attachment_key,
        "pages": pages,
        "sha256": digest,
        "classification": row["classification"],
        "body_block": pdf_block_reason(ledger.get_attachment(attachment_key)),
    }


def verified_pair(
    ledger: StateLedger, parent: str, attachment: str
) -> tuple[str, int] | None:
    """Recheck *both* files only on explicit record lookup, never during normal search."""
    try:
        source = _pdf(ledger, attachment)
        key = source.get("original_attachment_key")
        if (
            not key
            or source["pdf_role"] != "bilingual"
            or source["parent_key"] != parent
        ):
            return None
        target = _pdf(ledger, key)
        if target["pdf_role"] != "original" or target["parent_key"] != parent:
            return None
        if (
            not target["role_sha256"]
            or target["role_sha256"] != source["original_sha256"]
        ):
            return None
        for row in (source, target):
            if file_digest(Path(row["file_path"])) != row["role_sha256"]:
                return None
        pages = get_pdf_page_count(target["file_path"])
        if pages and pages == get_pdf_page_count(source["file_path"]):
            return key, pages
    except (OSError, ValueError):
        pass
    return None
