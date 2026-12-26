"""Optional, character-bounded MCP evidence. Keep full chunks in the ledger."""

from __future__ import annotations

import json
from typing import Any

from ..search.results import strip_image_references_from_text


def validate_budget(context_chars: int | None, preview_chars: int | None) -> None:
    if context_chars is not None and (
        type(context_chars) is not int or context_chars < 1024
    ):
        raise ValueError("context_chars must be at least 1024")
    if preview_chars is not None and (
        context_chars is None or type(preview_chars) is not int or preview_chars < 80
    ):
        raise ValueError("preview_chars requires context_chars and must be at least 80")


def _length(obj: Any) -> int:
    # Match the actual TextContent serialization in server.py, including escaping.
    return len(json.dumps(obj, ensure_ascii=False, default=str))


def _fit_text(
    item: dict[str, Any], text: str, available: int, preview: int | None
) -> bool:
    """Clip a copy only. Never represent a partial quote as a complete chunk."""
    item["text"] = text
    if (preview is None or len(text) <= preview) and _length(item) <= available:
        return True
    item["truncated"] = True
    item["text"] = ""
    room = available - _length(item)
    lo, hi = 0, min(len(text), preview or len(text), room)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if _length(text[:mid]) - 2 <= room:
            lo = mid
        else:
            hi = mid - 1
    if lo < min(80, len(text)) or room < 0:
        return False
    item["text"] = text[:lo].rstrip()
    return True


def compact_evidence(
    results: list[dict[str, Any]],
    warnings: list[str],
    *,
    context_chars: int,
    preview_chars: int | None = None,
    top_k: int = 10,
    hints: dict[str, dict[str, int]] | None = None,
) -> dict[str, Any]:
    """Keep a title once per document and a caption once per numbered figure."""
    validate_budget(context_chars, preview_chars)
    docs: dict[str, dict[str, Any]] = {}
    selected: list[dict[str, Any]] = []
    response = {
        "documents": docs,
        "results": selected,
        "warnings": warnings,
        "budget_exhausted": False,
    }
    if _length(response) > context_chars // 2:
        response["warnings"] = ["Warnings truncated. Request full output for details."]
    seen = set()
    displayed_hints: dict[str, dict[str, int]] = {}
    # Only remove a prefix when the corresponding complete source chunk is present.
    for result in results:
        if len(selected) >= top_k:
            break
        key = result["document_id"]
        meta = result.get("metadata") or {}
        chunk_id = result["chunk_id"]
        group = meta.get("image_run_id") if meta.get("figure_number") else None
        ident = (key, group or chunk_id)
        if ident in seen:
            continue
        seen.add(ident)
        new_doc = key not in docs
        if new_doc:
            doc = {"title": str(meta.get("title") or result.get("title") or key)[:240]}
            for field in ("attachment_key", "parent_item_key"):
                if result.get(field):
                    doc[field] = result[field]
            docs[key] = doc
        parent = result.get("parent_item_key")
        added_hint = hints and parent in hints and parent not in displayed_hints
        if added_hint:
            displayed_hints[parent] = hints[parent]
            response["reading_hints"] = displayed_hints
        item = {"document_id": key, "chunk_id": chunk_id}
        if meta.get("retrieval_source") in ("metadata", "fulltext"):
            item["source"] = meta["retrieval_source"]
        for field in (
            "page_start",
            "page_end",
            "figure_number",
            "caption_page",
            "image_run_count",
        ):
            if meta.get(field) is not None:
                item[field] = meta[field]
        headings = meta.get("heading_path") or []
        section = (
            str(headings[-1]).split("\n")[-1].lstrip("# ").strip()[:140]
            if headings
            else ""
        )
        text = strip_image_references_from_text(str(result.get("text") or ""))
        if (
            section
            and section != docs[key]["title"]
            and not text.lstrip("# ").startswith(section)
        ):
            item["section"] = section
        overlap = meta.get("overlap_chars") or 0
        if type(overlap) is int and 0 < overlap < len(text):
            for earlier in selected:
                if (
                    earlier["document_id"] == key
                    and earlier["chunk_id"] == meta.get("overlap_from")
                    and not earlier.get("truncated")
                    and earlier["text"].endswith(text[:overlap])
                ):
                    item["continues"] = earlier["chunk_id"]
                    text = text[overlap:].lstrip()
                    break
        available = context_chars - _length(response) - (2 if selected else 0)
        if not _fit_text(item, text, available, preview_chars):
            if new_doc:
                del docs[key]
            if added_hint:
                del displayed_hints[parent]
                if not displayed_hints:
                    del response["reading_hints"]
            response["budget_exhausted"] = True
            break
        selected.append(item)
        if item.get("truncated") and (
            preview_chars is None
            or len(item["text"].strip()) < len(text[:preview_chars].strip())
        ):
            response["budget_exhausted"] = True
            break
    return response
