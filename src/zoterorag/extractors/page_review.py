"""Validate local page corrections without changing the provider response.

Only a complete original may have a v1 review. Page indices are zero-based
in this file and refer to that original, including for a rendered retry.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

from .cache import sha256_file
from .deepseek import DEFAULT_PURPOSE, DeepSeekIncompleteResult, _checked_pages, _source_indices
from .deepseek_converter import REF

_LOCAL_METHODS = {
    "pdf_index_and_image", "pdf_text_and_image", "pdf_table_and_image",
    "scan_checked", "pdf_figure_caption", "caption_relabel", "dedupe_exact_region",
}


def _require(ok, reason):
    if not ok:
        raise DeepSeekIncompleteResult(f"Invalid OCR page review: {reason}")


def _digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _read_verified(path: Path, expected: str):
    raw = path.read_bytes()
    _require(hashlib.sha256(raw).hexdigest() == expected, path.name)
    return json.loads(raw)


def _retry_pages(directory: Path, review: dict, count: int) -> dict[int, dict]:
    info = review.get("retry")
    if info is None:
        return {}
    name = info["folder"]
    _require(re.fullmatch(r"render-[0-9a-f]{16}", name), "retry directory")
    folder = directory / "rescue" / name
    _require(folder.resolve().is_relative_to(directory.resolve()), "retry path")
    req = _read_verified(folder / "request.json", info["request_sha256"])
    indices = req["selected_original_page_indices"]
    _require(
        req["purpose"] == DEFAULT_PURPOSE and req["mode"] == "original-page-render-v1"
        and req["source_pdf_sha256"] == review["source_pdf_sha256"]
        and req["parent_response_sha256"] == review["response_sha256"]
        and req["uploaded_pdf_sha256"] == info["uploaded_pdf_sha256"] == sha256_file(folder / "upload.pdf")
        and req["selected_pages"] and all(type(i) is int for i in indices)
        and indices == _source_indices(req["selected_pages"], count),
        "rendered upload or source pages",
    )
    response = _read_verified(folder / "response.json", info["response_sha256"])
    return dict(zip(indices, _checked_pages(response, DEFAULT_PURPOSE, len(indices)), strict=True))


def _check_omissions(entry: dict, original: dict, retry: dict | None) -> None:
    """A blank crop review can only change the named image labels."""
    base = {"original": original, "render_retry": retry}.get(entry["base_method"])
    _require(base and base["finish_reason"] == "stop", "unverified crop source")
    text = base["text"]
    _require(_digest(text) == entry["base_text_sha256"], "crop source changed")
    images = []
    for match in REF.finditer(text):
        if match[1].strip().lower() != "image":
            continue
        box = [float(x) for x in match[2].split(",")]
        if box[0] != box[2] and box[1] != box[3]:
            images.append((match, box))
    omitted = {}
    for item in entry["omitted_images"]:
        pos = item["index"]
        _require(type(pos) is int and 0 <= pos < len(images) and pos not in omitted, "crop index")
        match, box = images[pos]
        _require(box == item["bbox"], "crop coordinates")
        omitted[pos] = match
    for pos in sorted(omitted, reverse=True):
        m = omitted[pos]
        text = text[:m.start(1)] + "empty_image_box" + text[m.end(1):]
    _require(omitted and text == entry["text"], "non-crop edit")


def _apply(directory, request, pages, expected_digest):
    manifest_path = directory / "manifest.json"
    path = directory / "page_review.json"
    manifest = json.loads(manifest_path.read_bytes()) if manifest_path.exists() else {}
    digest = manifest.get("page_review_sha256", "")
    if expected_digest is not None:
        _require(digest == expected_digest, "ledger and manifest disagree")
    if not digest and not path.exists():
        return pages, set(), ""
    _require(digest and path.is_file(), "missing manifest digest or review file")
    review = _read_verified(path, digest)
    _require(
        type(review["version"]) is int and review["version"] == 1
        and request["purpose"] == DEFAULT_PURPOSE and not request["selected_pages"]
        and request["source_pdf_sha256"] == review["source_pdf_sha256"]
        == review["uploaded_pdf_sha256"] == request["uploaded_pdf_sha256"]
        and review["request_sha256"] == sha256_file(directory / "request.json")
        and review["response_sha256"] == sha256_file(directory / "response.json"),
        "source or response changed",
    )
    retry = _retry_pages(directory, review, len(pages))
    result = list(pages)
    used = set()
    for entry in review["pages"]:
        idx, text, method = entry["index"], entry["text"], entry["method"]
        _require(type(idx) is int and 0 <= idx < len(pages) and idx not in used, "page index")
        _require(
            pages[idx]["finish_reason"] == entry["original_finish_reason"]
            and text.strip() and _digest(text) == entry["text_sha256"],
            f"page {idx + 1} text or finish reason",
        )
        if method == "render_retry":
            _require(idx in retry and retry[idx]["finish_reason"] == "stop"
                     and retry[idx]["text"] == text, "retry page mismatch")
        elif method == "omit_blank_crops":
            _check_omissions(entry, pages[idx], retry.get(idx))
        else:
            _require(method in _LOCAL_METHODS, "unknown correction method")
        result[idx] = {**pages[idx], "text": text}
        used.add(idx)
    _require(used and retry.keys() <= used, "unreviewed retry pages")
    return result, used, digest


def apply_page_review(directory: Path, request: dict, pages: list[dict], *, expected_digest: str | None = None):
    """Return corrected pages, trusted indices and digest. Never trust flags in remote JSON.

    A standalone replay checks the manifest. Ledger-aware callers additionally
    provide the stored digest (empty string for an unreviewed job).
    """
    try:
        return _apply(directory, request, pages, expected_digest)
    except DeepSeekIncompleteResult:
        raise
    except (OSError, ValueError, TypeError, AttributeError, KeyError, IndexError, RuntimeError) as exc:
        raise DeepSeekIncompleteResult(f"Cannot validate OCR page review ({type(exc).__name__})") from exc
