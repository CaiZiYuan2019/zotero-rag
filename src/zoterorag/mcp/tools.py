from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Any, Literal

from ..config import AppConfig
from ..db import StateLedger
from ..documents import get_document
from ..embeddings import search_vector_index
from ..embeddings.indexer import SearchMode
from ..models import list_embedding_model_catalog
from ..pipeline.progress import summarize_library
from ..search import (
    fulltext_search,
    get_collection_tree,
    list_collections,
    metadata_search,
    normalize_query_image,
    search_by_collection,
)
from ..search.results import RerankNotSupportedError, ensure_rerank_disabled
from ..search.identity import document_identities
from ..zotero.agent import plan_write
from ..zotero.local_api import LocalZotero
from ..zotero.preflight import check_parent
from ..zotero.reading import reading_hints, search_records, with_hints
from .compact import compact_evidence, validate_budget


McpConsumer = Literal["llm_text", "llm_multimodal"]
ImageReturn = Literal["file_ref", "base64", "none"]


def default_config_path() -> Path:
    return Path(os.environ.get("ZOTERORAG_CONFIG", "config/config.toml"))


@dataclass(frozen=True)
class McpToolContext:
    config: AppConfig
    ledger: StateLedger
    config_path: Path = field(default_factory=default_config_path)


def _search_vector(
    context: McpToolContext, *, profile_name: str | None, mode: SearchMode, **kwargs: Any
) -> list[dict[str, Any]]:
    # Reuse the query CLI's env-file rules only when a vector search is requested.
    from ..cli import _find_project_root_for_env, _resolve_env_path

    root = _find_project_root_for_env(context.config_path)
    return search_vector_index(
        ledger=context.ledger,
        vector_store_dir=context.config.paths.vector_store_dir,
        profile_name=profile_name,
        mode=mode,
        embedding_env_path=_resolve_env_path(".env", root),
        **kwargs,
    )


def zotero_rag_status(context: McpToolContext, *, check_zotero: bool = False) -> dict[str, Any]:
    """Return a concise build status summary safe for an external MCP caller."""

    summary = context.ledger.status_summary()
    attachments = summary.get("attachments", {})
    extract_jobs = summary.get("extract_jobs", {})
    batches = summary.get("embedding_batches", {})
    chunks = summary.get("chunks", {})

    # Profile-level searchable document counts.
    indexes = {idx["profile_name"]: idx for idx in context.ledger.list_vector_indexes()}
    text_idx = indexes.get("qwen3vl_cloud_2560_text", {})
    mm_idx = indexes.get("qwen3vl_cloud_2560_multimodal", {})

    return {
        **({"zotero": LocalZotero().status()} if check_zotero else {}),
        "library": {
            "total_attachments": sum(attachments.values()),
            "buildable": summarize_library(context.ledger.list_attachments(limit=None))["buildable_count"],
            "needs_review": attachments.get("needs_review", 0),
        },
        "build": {
            "extracted": extract_jobs.get("downloaded", 0),
            "normalized": summary.get("normalized_artifacts", 0),
            "text_indexed": text_idx.get("document_count", 0),
            "multimodal_indexed": mm_idx.get("document_count", 0),
            "text_chunks": chunks.get("text", 0),
            "image_chunks": chunks.get("image", 0),
            "failed_retryable": extract_jobs.get("failed_retryable", 0),
            "running_extract": extract_jobs.get("running", 0) + extract_jobs.get("submitted", 0),
            "completed_embedding_batches": batches.get("completed", 0),
        },
        "profiles": [p["name"] for p in context.ledger.list_embedding_profiles()],
    }


def zotero_rag_list_models(context: McpToolContext) -> dict[str, Any]:
    return list_embedding_model_catalog(context.ledger)


def zotero_rag_check_parent(context: McpToolContext, *, parent_key: str) -> dict[str, Any]:
    return check_parent(context.config.paths, parent_key)


def zotero_rag_search_reading_records(context: McpToolContext, **filters: Any) -> dict[str, Any]:
    return search_records(context.ledger, **filters)


def zotero_rag_plan_reading_record(context: McpToolContext, *, parent_key: str, **options: Any) -> dict[str, Any]:
    return plan_write(LocalZotero().snapshot(parent_key), context.config.paths.zotero_storage, **options)


def zotero_rag_metadata_search(
    context: McpToolContext,
    *,
    query: str = "",
    classification: str | None = None,
    top_k: int = 10,
    rerank: bool = False,
    date_from: str | None = None,
    date_to: str | None = None,
    authors: list[str] | None = None,
    collections: list[str] | None = None,
    tags: list[str] | None = None,
    item_type: str | None = None,
    publication_title: str | None = None,
    doi: str | None = None,
    sort_by: str = "score",
    sort_order: str = "desc",
    match_mode: str = "all",
) -> dict[str, Any]:
    try:
        ensure_rerank_disabled(rerank)
    except RerankNotSupportedError as exc:
        return {"results": [], "warnings": [str(exc)]}
    try:
        results = metadata_search(
            context.ledger,
            query=query,
            classification=classification,
            limit=top_k,
            consumer="llm_text",
            rerank=False,
            date_from=date_from,
            date_to=date_to,
            authors=authors,
            collections=collections,
            tags=tags,
            item_type=item_type,
            publication_title=publication_title,
            doi=doi,
            sort_by=sort_by,
            sort_order=sort_order,
            match_mode=match_mode,
        )
    except ValueError as exc:
        return {"results": [], "warnings": [str(exc)]}
    return with_hints(context.ledger, {"results": results, "warnings": []})


def zotero_rag_list_collections(
    context: McpToolContext,
    *,
    tree: bool = False,
) -> dict[str, Any]:
    if tree:
        return {"collections": get_collection_tree(context.ledger)}
    return {"collections": list_collections(context.ledger)}


def zotero_rag_search_collection(
    context: McpToolContext,
    *,
    collection_key: str,
    query: str | None = None,
    include_children: bool = False,
    top_k: int = 10,
    sort_by: str = "score",
    sort_order: str = "desc",
) -> dict[str, Any]:
    try:
        results = search_by_collection(
            context.ledger,
            collection_key,
            query=query,
            include_children=include_children,
            limit=top_k,
            consumer="llm_text",
            sort_by=sort_by,
            sort_order=sort_order,
        )
    except ValueError as exc:
        return {"results": [], "warnings": [str(exc)]}
    return with_hints(context.ledger, {"results": results, "warnings": []})


def zotero_rag_search_text(
    context: McpToolContext,
    *,
    query: str,
    document_id: str | None = None,
    distinct_documents: bool = False,
    profile_name: str | None = None,
    top_k: int = 10,
    include_duplicate_sources: bool = False,
    include_metadata: bool = False,
    include_fulltext: bool = False,
    include_vector: bool = True,
    context_chars: int | None = None,
    preview_chars: int | None = None,
    rerank: bool = False,
) -> dict[str, Any]:
    """Text-only MCP search.

    By default only the text vector index is searched, matching the CLI
    ``search-vector`` behavior. Set ``include_metadata`` or ``include_fulltext``
    only when those sources are explicitly needed; for metadata-only queries
    prefer ``zotero_rag_metadata_search``.

    The result is always safe for plain-text LLMs: no file paths, no base64, and
    no image payloads. Vector search failures are returned as warnings because a
    fresh library can still use direct metadata/fulltext before vectors exist.
    """

    validate_budget(context_chars, preview_chars)
    warnings: list[str] = []
    try:
        ensure_rerank_disabled(rerank)
    except RerankNotSupportedError as exc:
        return {"results": [], "warnings": [str(exc)], "consumer": "llm_text", "image_return": "none"}
    results: list[dict[str, Any]] = []
    if include_metadata:
        attachment_keys = None
        if document_id is not None:
            identity = document_identities(context.ledger, [document_id])[document_id]
            attachment_keys = [identity.attachment_key] if identity.attachment_key else []
        metadata = metadata_search(
            context.ledger, query=query, limit=top_k, attachment_keys=attachment_keys,
            consumer="llm_text", rerank=False,
        )
        if document_id is not None:
            metadata = [row for row in metadata if row["document_id"] == document_id]
        results.extend(label_results(metadata, source="metadata"))
    if include_fulltext:
        results.extend(
            label_results(
                fulltext_search(
                    context.ledger,
                    query=query,
                    document_id=document_id,
                    distinct_documents=distinct_documents,
                    chunk_type="text",
                    include_duplicate_sources=include_duplicate_sources,
                    limit=top_k,
                    consumer="llm_text",
                    image_return="none",
                    rerank=False,
                ),
                source="fulltext",
            )
        )
    if include_vector:
        try:
            results.extend(
                label_results(
                    _search_vector(
                        context,
                        profile_name=profile_name,
                        query=query,
                        mode="text",
                        document_id=document_id,
                        distinct_documents=distinct_documents,
                        include_duplicate_sources=include_duplicate_sources,
                        top_k=top_k,
                        consumer="llm_text",
                        image_return="none",
                        rerank=False,
                    ),
                    source="text_vector",
                )
            )
        except (OSError, KeyError, ValueError, RuntimeError) as exc:
            warnings.append(f"text_vector_unavailable:{exc}")
    if distinct_documents:
        # Each ranked source has already applied the cap before its top_k.
        # Keep the existing source order across metadata, FTS and vectors.
        by_document = {}
        for row in results:
            by_document.setdefault(row["document_id"], row)
        results = list(by_document.values())
    if context_chars is not None:
        _fill_missing_titles(context, results)
        return compact_evidence(results, warnings, context_chars=context_chars,
                                hints=reading_hints(context.ledger, results),
                                preview_chars=preview_chars, top_k=top_k)
    return with_hints(context.ledger, {
        "results": results[:top_k],
        "warnings": warnings,
        "consumer": "llm_text",
        "image_return": "none",
    })


def zotero_rag_search_multimodal(
    context: McpToolContext,
    *,
    query_text: str,
    document_id: str | None = None,
    distinct_documents: bool = False,
    query_image: dict[str, Any] | None = None,
    profile_name: str | None = None,
    top_k: int = 10,
    include_duplicate_sources: bool = False,
    consumer: McpConsumer = "llm_text",
    image_return: ImageReturn = "none",
    max_images: int = 5,
    max_image_bytes: int = 256 * 1024,
    context_chars: int | None = None,
    preview_chars: int | None = None,
    rerank: bool = False,
) -> dict[str, Any]:
    """MCP multimodal search facade.

    `llm_text` remains the default and strips image payloads. A caller must
    explicitly request `consumer='llm_multimodal'` plus `file_ref` or `base64` to
    receive image handles.
    """

    consumer = normalize_mcp_consumer(consumer)
    image_return = normalize_image_return(image_return)
    validate_budget(context_chars, preview_chars)
    if context_chars is not None and image_return != "none":
        raise ValueError("compact results require image_return='none'")
    if consumer == "llm_text":
        image_return = "none"
    try:
        ensure_rerank_disabled(rerank)
        normalized_image = normalize_query_image(
            query_image,
            allowed_roots=[context.config.paths.data_dir],
        )
        results = _search_vector(
            context,
            profile_name=profile_name,
            query=query_text,
            mode="multimodal",
            document_id=document_id,
            collapse_figures=context_chars is not None,
            distinct_documents=distinct_documents,
            include_duplicate_sources=include_duplicate_sources,
            top_k=top_k,
            consumer=consumer,
            image_return=image_return,
            max_images=max_images,
            max_image_bytes=max_image_bytes,
            rerank=False,
            query_image_path=normalized_image.file_path if normalized_image else None,
            query_image_base64=normalized_image.base64_data if normalized_image else None,
            query_image_mime_type=normalized_image.mime_type if normalized_image else None,
        )
        warnings: list[str] = []
    except (OSError, KeyError, ValueError, RuntimeError) as exc:
        results = []
        warnings = [f"multimodal_vector_unavailable:{exc}"]
    if context_chars is not None:
        _fill_missing_titles(context, results)
        return compact_evidence(results, warnings, context_chars=context_chars,
                                hints=reading_hints(context.ledger, results),
                                preview_chars=preview_chars, top_k=top_k)
    return with_hints(context.ledger, {
        "results": label_results(results, source="multimodal_vector"),
        "warnings": warnings,
        "consumer": consumer,
        "image_return": image_return,
    })


def _fill_missing_titles(context: McpToolContext, results: list[dict[str, Any]]) -> None:
    """Legacy Markdown vectors often only carry the document ID as a title."""
    missing = [row for row in results if not (row.get("metadata") or {}).get("title")
               and row.get("attachment_key") and row.get("title") in (None, "", row["document_id"])]
    if missing:
        titles = context.ledger.attachment_titles(row["attachment_key"] for row in missing)
        for row in missing:
            row["title"] = titles.get(row["attachment_key"]) or row["document_id"]


def zotero_rag_get_document(
    context: McpToolContext,
    *,
    document_id: str,
    chunk_id: str | None = None,
    include_chunks: bool = True,
    chunk_type: str | None = None,
    limit: int | None = 20,
    consumer: McpConsumer = "llm_text",
) -> dict[str, Any]:
    consumer = normalize_mcp_consumer(consumer)
    document = get_document(
        context.ledger,
        document_id,
        chunk_id=chunk_id,
        include_chunks=include_chunks,
        chunk_type=chunk_type,
        limit=limit,
        consumer=consumer,
    )
    return with_hints(context.ledger, {"document": document, "consumer": consumer})


def label_results(results: list[dict[str, Any]], *, source: str) -> list[dict[str, Any]]:
    labeled = []
    for result in results:
        item = dict(result)
        metadata = dict(item.get("metadata") or {})
        metadata["retrieval_source"] = source
        item["metadata"] = metadata
        labeled.append(item)
    return labeled


def normalize_mcp_consumer(consumer: str) -> McpConsumer:
    if consumer not in {"llm_text", "llm_multimodal"}:
        raise ValueError("MCP consumer must be 'llm_text' or 'llm_multimodal'")
    return consumer  # type: ignore[return-value]


def normalize_image_return(image_return: str) -> ImageReturn:
    if image_return not in {"file_ref", "base64", "none"}:
        raise ValueError("image_return must be 'file_ref', 'base64', or 'none'")
    return image_return  # type: ignore[return-value]
