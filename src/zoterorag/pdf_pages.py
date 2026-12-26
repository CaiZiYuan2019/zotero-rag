from __future__ import annotations

from pathlib import Path
from threading import RLock


# PyMuPDF cannot be used concurrently even for different PDFs. Share one
# process lock across OCR workers and MCP inspection/annotation calls.
PDF_LOCK = RLock()


def get_pdf_page_count(path: str | Path) -> int | None:
    """Return the page count of a PDF, using PyMuPDF if available.

    PyMuPDF is an optional runtime dependency. It is imported lazily so that
    environments without it can still run the rest of the pipeline. If the
    import fails, the file cannot be read, or the page count cannot be
    determined, the function returns ``None`` and callers should fall back to
    their default behavior (usually: do not split the PDF).
    """

    file_path = Path(path)
    if not file_path.is_file():
        return None
    try:
        import fitz  # type: ignore[import-not-found]

        with PDF_LOCK, fitz.open(str(file_path)) as doc:
            return doc.page_count if doc.is_pdf and not doc.needs_pass else None
    except Exception:
        return None
