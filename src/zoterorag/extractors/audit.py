"""Read-only DeepSeek rebuild estimate. No runtime initialization or provider calls."""

from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import closing
from decimal import Decimal
import json
from pathlib import Path
import sqlite3
from typing import Any

from ..config import AppConfig
from ..pdf_pages import PDF_LOCK
from ..zotero.roles import file_digest, pdf_block_reason
from .deepseek import MAX_BYTES, MAX_PAGES, plan_deepseek_segments
from .replay import read_cached_pages


def _candidates(db_path, key):
    # Also works with a v1 ledger. Opening an estimate must never migrate it.
    with closing(
        sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)
    ) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only=ON")
        conn.execute("BEGIN")
        rows = conn.execute(
            """
            SELECT * FROM attachments WHERE content_type='application/pdf'
            AND classification IN ('included_auto','included_manual')
            AND (? IS NULL OR attachment_key=? OR parent_key=?) ORDER BY attachment_key
            """,
            (key, key, key),
        ).fetchall()
        artifacts = {
            r[0]: (r[1], r[2])
            for r in conn.execute("""
            SELECT n.attachment_key,e.pdf_sha256,e.provider FROM normalized_artifacts n
            JOIN extract_jobs e ON e.job_id=n.extract_job_id ORDER BY n.updated_at""")
        }
        caches = defaultdict(list)
        columns = {r[1] for r in conn.execute("PRAGMA table_info(extract_jobs)")}
        payload = "payload_json" if "payload_json" in columns else "'{}'"
        for digest, selected, path, raw in conn.execute(f"""
            SELECT pdf_sha256,selected_pages,artifact_dir,{payload} FROM extract_jobs
            WHERE provider='deepseek' AND state IN ('downloaded','normalized') AND artifact_dir IS NOT NULL
            ORDER BY updated_at DESC"""):
            try:
                pin = json.loads(raw or "{}").get("page_review_sha256", "")
            except (ValueError, AttributeError, TypeError):
                pin = None
            caches[digest].append((selected, Path(path), pin if isinstance(pin, str) else "invalid"))
        return list(map(dict, rows)), artifacts, caches


def _verified_cache(path, uploads):
    """Prefer a complete upload. Treat overlapping or incomplete split sets conservatively."""
    if not uploads:
        return []
    import fitz

    candidates = [[p] for selected, p, _ in uploads if not selected]
    split = [p for selected, p, _ in uploads if selected]
    review_digests = {p: pin for _, p, pin in uploads}
    if split:
        candidates.append(split)
    with PDF_LOCK, fitz.open(path) as doc:
        for group in candidates:
            try:
                read_cached_pages(path, group, doc, review_digests=review_digests)
            except (OSError, RuntimeError, ValueError, KeyError, TypeError, IndexError, AttributeError):
                continue
            return [p.name for p in group]
    return []


def ocr_plan(
    config: AppConfig,
    *,
    zotero_key: str | None = None,
    details: bool = False,
    price_per_1000: str = "1.5",
) -> dict[str, Any]:
    import fitz
    from decimal import InvalidOperation

    try:
        price = Decimal(str(price_per_1000))
        if not price.is_finite() or not 0 <= price <= 1000000:
            raise ValueError("Invalid OCR price")
    except InvalidOperation as exc:
        raise ValueError("Invalid OCR price") from exc
    rows, artifacts, caches = _candidates(config.paths.state_db, zotero_key)
    skipped = []
    attachments = []
    unique = {}
    limit = config.extract.deepseek_pages_per_request
    for row in rows:
        key = row["attachment_key"]
        path = Path(row.get("file_path") or "")
        reason = pdf_block_reason(row)
        if reason or not path.is_file():
            skipped.append({"attachment_key": key, "reason": reason or "missing_file"})
            continue
        try:
            digest = file_digest(path)
            if row.get("pdf_role") and row["role_sha256"] != digest:
                skipped.append({"attachment_key": key, "reason": "reconfirm_pdf_role"})
                continue
            if digest not in unique:
                with PDF_LOCK, fitz.open(path) as doc:
                    if not doc.is_pdf or doc.needs_pass or not doc.page_count:
                        raise ValueError("Cannot read pages")
                    pages = doc.page_count
                size = path.stat().st_size
                if not config.extract.split_large_pdfs and (
                    pages > MAX_PAGES or size > MAX_BYTES
                ):
                    skipped.append({"attachment_key": key, "reason": "split_required"})
                    continue
                segments = plan_deepseek_segments(
                    path, pages, limit if config.extract.split_large_pdfs else MAX_PAGES
                )
                verified = _verified_cache(path, caches.get(digest, []))
                unique[digest] = {
                    "pages": pages,
                    "bytes": size,
                    "first_key": key,
                    "requests": len(segments),
                    "ranges": [s.selected_pages or "all" for s in segments],
                    "verified_cache_dirs": verified,
                    "cache_rejected": bool(caches.get(digest)) and not verified,
                }
            old_digest, provider = artifacts.get(key, (None, None))
            attachments.append(
                {
                    "attachment_key": key,
                    "parent_item_key": row.get("parent_key"),
                    "matching_provider": provider
                    if old_digest == digest
                    else "unmatched",
                    "sha256": digest,
                    **unique[digest],
                }
            )
        except (OSError, RuntimeError, ValueError) as exc:
            skipped.append(
                {
                    "attachment_key": key,
                    "reason": f"pdf_check_failed:{type(exc).__name__}",
                }
            )

    def summarize(group):
        pages = sum(r["pages"] for r in group)
        return {
            "files": len(group),
            "pages": pages,
            "requests": sum(r["requests"] for r in group),
            "cny": float(price * pages / 1000),
        }

    uncached = [r for r in unique.values() if not r["verified_cache_dirs"]]
    result = {
        "dry_run": True,
        "price_per_1000_pages_cny": float(price),
        "included_candidates": len(rows),
        "attachments": summarize(attachments),
        "unique_pdfs": summarize(unique.values()),
        "verified_cached_pdfs": sum(
            bool(r["verified_cache_dirs"]) for r in unique.values()
        ),
        "uncached_unique_pdfs": summarize(uncached),
        "skipped": skipped,
        "rejected_caches": [
            r["first_key"] for r in unique.values() if r["cache_rejected"]
        ],
        "matching_provider": dict(Counter(r["matching_provider"] for r in attachments)),
    }
    if details:
        result["files"] = attachments
    return result
