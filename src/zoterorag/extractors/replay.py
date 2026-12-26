"""Rebuild rich layout from local DeepSeek responses without opening a ledger or API."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
from pathlib import Path

from ..normalize.markdown import NormalizeResult, normalize_markdown_document
from ..normalize.layout import LayoutPolicy
from .cache import sha256_file
from .deepseek import (
    DEFAULT_PURPOSE,
    DeepSeekIncompleteResult,
    _checked_pages,
    _pdf_lock,
    _source_indices,
    _verify_page_content,
)
from .deepseek_converter import convert_pages
from .page_review import apply_page_review


def read_cached_pages(pdf: Path, cache_dirs: Sequence[Path], doc, *, review_digests: dict[Path, str] | None = None):
    """Verify cached uploads against an open original before budgeting or replay."""
    import fitz

    source_hash = sha256_file(pdf)
    pages: dict[int, dict] = {}
    provenance = []
    if not doc.is_pdf or doc.needs_pass or doc.page_count == 0:
        raise ValueError("Expected a readable original PDF")
    for directory in cache_dirs:
        request = json.loads((directory / "request.json").read_text(encoding="utf-8"))
        if (
            request.get("source_pdf_sha256") != source_hash
            or request.get("purpose") != DEFAULT_PURPOSE
        ):
            raise ValueError("Wrong source PDF or OCR purpose in cache")
        upload = directory / "upload.pdf"
        if sha256_file(upload) != request.get("uploaded_pdf_sha256"):
            raise ValueError("Upload checksum mismatch")
        selected = request["selected_pages"]
        indices = _source_indices(selected, doc.page_count)
        if indices != request["selected_original_page_indices"]:
            raise ValueError("Invalid cached page map")
        with fitz.open(upload) as subset:
            if subset.page_count != len(indices) or (
                not selected and request["uploaded_pdf_sha256"] != source_hash
            ):
                raise ValueError("Wrong cached upload or page count")
        raw = directory / "response.json"
        body = json.loads(raw.read_text(encoding="utf-8"))
        checked = _checked_pages(body, DEFAULT_PURPOSE, len(indices))
        checked, reviewed, digest = apply_page_review(
            directory, request, checked,
            expected_digest=review_digests[directory] if review_digests is not None else None,
        )
        for page in checked:
            index = indices[page["index"]]
            if index in pages:
                raise ValueError(f"Duplicate source page {index + 1}")
            if page["finish_reason"] != "stop" and page["index"] not in reviewed:
                raise DeepSeekIncompleteResult(f"Truncated source page {index + 1}")
            pages[index] = {**page, "index": index}
        provenance.append(
            {"selected_pages": selected, "response_sha256": sha256_file(raw),
             **({"page_review_sha256": digest} if digest else {})}
        )
    order = list(range(doc.page_count))
    if len(pages) != len(order):
        missing = [idx + 1 for idx in order if idx not in pages]
        raise DeepSeekIncompleteResult(f"Missing source pages {missing}")
    ordered = [pages[idx] for idx in order]
    _verify_page_content(ordered, doc, order)
    if sha256_file(pdf) != source_hash:
        raise ValueError("Source PDF changed during replay")
    return source_hash, ordered, provenance


def verify_job_page_review(source: dict, expected_pages: int) -> None:
    """Recheck a pinned whole-PDF review before checked reuse, without submitting OCR."""
    pin = source.get("payload", {}).get("page_review_sha256", "")
    folder = source.get("artifact_dir")
    if not folder:
        if pin:
            raise ValueError("Missing reviewed OCR cache directory")
        return
    directory = Path(folder)
    manifest = directory / "manifest.json"
    if not pin and not (directory / "page_review.json").exists():
        if not manifest.is_file() or not json.loads(manifest.read_bytes()).get("page_review_sha256"):
            return
    if not pin or source.get("selected_pages"):
        raise ValueError("Expected a pinned whole-PDF page review")
    import fitz

    upload = directory / "upload.pdf"
    with _pdf_lock, fitz.open(upload) as doc:
        digest, pages, _ = read_cached_pages(upload, [directory], doc, review_digests={directory: pin})
    if digest != source["pdf_sha256"] or len(pages) != expected_pages:
        raise ValueError("Reviewed OCR does not match the checked original")


def replay_deepseek(
    pdf: Path,
    cache_dirs: Sequence[Path],
    output: Path,
    document_id: str,
    *,
    policy: LayoutPolicy = LayoutPolicy(),
    dpi: int = 200,
) -> NormalizeResult:
    """Validate one complete, non-overlapping set of uploads. Publish to a new directory only."""
    import fitz

    if not cache_dirs or not document_id.strip() or type(dpi) is not int or dpi <= 0:
        raise ValueError("Expected cache directories, a document ID and a positive DPI")
    if output.exists():
        raise FileExistsError(f"Replay requires a new output directory: {output}")
    with _pdf_lock, fitz.open(pdf) as doc:
        source_hash, ordered, provenance = read_cached_pages(pdf, cache_dirs, doc)
        order = list(range(len(ordered)))
        output.mkdir(parents=True, exist_ok=False)
        convert_pages(ordered, doc, order, output / "extract", dpi)
    result = normalize_markdown_document(
        source_markdown=output / "extract/full.md",
        output_root=output / "normalized",
        document_id=document_id,
        layout_target=policy.target,
        layout_overlap=policy.overlap,
    )
    manifest = {
        "source_pdf_sha256": source_hash,
        "pages": len(order),
        "dpi": dpi,
        "responses": provenance,
        "document_hash": result.manifest["document_hash"],
    }
    (output / "replay.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", required=True, type=Path, help="Original PDF")
    parser.add_argument(
        "--cache",
        required=True,
        type=Path,
        action="append",
        help="Repeat for each upload directory",
    )
    parser.add_argument(
        "--output", required=True, type=Path, help="New isolated directory"
    )
    parser.add_argument("--document-id", required=True)
    parser.add_argument("--target", type=int, default=512)
    parser.add_argument("--overlap", type=int, default=64)
    args = parser.parse_args()
    result = replay_deepseek(
        args.pdf,
        args.cache,
        args.output,
        args.document_id,
        policy=LayoutPolicy(args.target, args.overlap),
    )
    print(
        json.dumps(
            {
                "document_id": result.document_id,
                "chunks": len(result.chunks),
                "images": len(result.images),
                "manifest": str(result.manifest_path),
            }
        )
    )


if __name__ == "__main__":
    main()
