from __future__ import annotations

from pathlib import Path
import re
from typing import Any, Literal

from .db import StateLedger
from .search.identity import SourceIdentity, attachment_identities, document_identities
from .search.results import strip_image_payload_metadata, strip_image_references_from_text
from .zotero.reading import page_link


DocumentConsumer = Literal["manual", "llm_text", "llm_multimodal"]


def list_documents(
    ledger: StateLedger,
    *,
    limit: int | None = 50,
    include_metadata_only: bool = True,
) -> list[dict[str, Any]]:
    """List document-level records built from local state only.

    Normalized artifacts are the canonical indexed documents. Attachments that
    have been scanned but not normalized are exposed as metadata-only documents
    so the control plane can review and target them before expensive MinerU or
    embedding work starts.
    """

    attachments = {
        item["attachment_key"]: item
        for item in ledger.list_attachments(limit=None)
    }
    artifacts = ledger.list_normalized_artifacts(limit=None)
    identities = document_identities(ledger, (artifact["document_id"] for artifact in artifacts))
    documents = []
    for artifact in artifacts:
        identity = identities[artifact["document_id"]]
        attachment = attachments.get(identity.attachment_key)
        if attachment and attachment.get("pdf_role") == "bilingual":
            continue
        documents.append(build_normalized_document_summary(artifact, attachment, identity))

    if include_metadata_only:
        normalized_keys = {document["attachment_key"] for document in documents}
        for attachment in attachments.values():
            if attachment["attachment_key"] in normalized_keys:
                continue
            documents.append(build_metadata_only_document_summary(attachment))

    documents.sort(key=document_sort_key, reverse=True)
    return documents if limit is None else documents[:limit]


def get_document(
    ledger: StateLedger,
    document_id: str,
    *,
    include_chunks: bool = False,
    chunk_id: str | None = None,
    chunk_type: str | None = None,
    limit: int | None = None,
    consumer: DocumentConsumer = "llm_text",
) -> dict[str, Any] | None:
    """Return one document with optional chunks.

    `llm_text` is the safe default for MCP/LLM callers: it removes image file
    references and returns only text chunks unless a specific chunk or type
    is requested. Explicit image IDs return captions without file handles.
    """

    consumer = normalize_consumer(consumer)
    identity = document_identities(ledger, [document_id])[document_id]
    artifact = ledger.get_normalized_artifact(identity.document_id)
    if artifact is None and identity.attachment_key is None:
        key = ledger.unique_attachment_for_parent(document_id)
        if key is None:
            return None
        identity = attachment_identities(ledger, [key])[key]
        artifact = ledger.get_normalized_artifact(identity.document_id)

    attachment = ledger.get_attachment(identity.attachment_key) if identity.attachment_key else None
    if attachment and attachment.get("pdf_role") == "bilingual":
        artifact = None
    if artifact is not None:
        document = build_normalized_document_summary(artifact, attachment, identity)
        document["artifact"] = {**artifact_for_consumer(artifact, consumer), **identity.fields()}
        if consumer == "manual" and attachment is not None:
            document["attachment"] = attachment
        if include_chunks:
            selected_chunk_type = "text" if consumer == "llm_text" and chunk_type is None and chunk_id is None else chunk_type
            chunks = ledger.list_chunks(identity.document_id, chunk_id=chunk_id, chunk_type=selected_chunk_type, limit=limit)
            document["chunks"] = [
                identity.enrich_result(chunk_for_consumer(chunk, artifact=artifact, consumer=consumer))
                for chunk in chunks
            ]
            if re.fullmatch("[A-Z0-9]{8}", identity.attachment_key or ""):
                for row in document["chunks"]:
                    page = row["metadata"].get("page_start")
                    if type(page) is int and page > 0:
                        row["page_link"] = page_link(identity.attachment_key, page)
        return document

    if attachment is not None:
        document = build_metadata_only_document_summary(attachment)
        if consumer == "manual":
            document["attachment"] = attachment
        return document
    return None


def build_normalized_document_summary(
    artifact: dict[str, Any],
    attachment: dict[str, Any] | None,
    identity: SourceIdentity,
) -> dict[str, Any]:
    metadata = attachment or {}
    return {
        **identity.fields(),
        "document_kind": "normalized",
        "title": metadata.get("title") or artifact["document_id"],
        "date": metadata.get("date_value"),
        "url": metadata.get("url"),
        "classification": metadata.get("classification"),
        "source_quality": metadata.get("source_quality"),
        "status": artifact["status"],
        "chunk_count": artifact["chunk_count"],
        "image_count": artifact["image_count"],
        "updated_at": artifact["updated_at"],
        "normalized": True,
    }


def build_metadata_only_document_summary(attachment: dict[str, Any]) -> dict[str, Any]:
    key = attachment["attachment_key"]
    return {
        **SourceIdentity(key, key, attachment.get("parent_key")).fields(),
        "document_kind": "metadata_only",
        "title": attachment.get("title") or attachment.get("relative_path") or attachment["attachment_key"],
        "date": attachment.get("date_value"),
        "url": attachment.get("url"),
        "classification": attachment.get("classification"),
        "source_quality": attachment.get("source_quality"),
        "status": attachment.get("scan_status"),
        "chunk_count": 0,
        "image_count": 0,
        "updated_at": attachment["updated_at"],
        "normalized": False,
    }


def artifact_for_consumer(artifact: dict[str, Any], consumer: DocumentConsumer) -> dict[str, Any]:
    if consumer == "llm_text":
        return {
            "document_id": artifact["document_id"],
            "status": artifact["status"],
            "document_hash": artifact["document_hash"],
            "chunk_count": artifact["chunk_count"],
            "image_count": artifact["image_count"],
            "updated_at": artifact["updated_at"],
        }
    return dict(artifact)


def chunk_for_consumer(
    chunk: dict[str, Any],
    *,
    artifact: dict[str, Any],
    consumer: DocumentConsumer,
) -> dict[str, Any]:
    item = dict(chunk)
    item["text"] = strip_image_references_from_text(str(item.get("text", "")))
    metadata = dict(item.get("metadata") or {})
    if consumer == "llm_text":
        # Text-only document reads must not leak local image paths. Image chunks
        # can still expose captions/ids if requested explicitly, but not files.
        item["metadata"] = strip_image_payload_metadata(metadata)
        return item

    if item.get("chunk_type") == "image" and metadata.get("image_path"):
        item["images"] = [image_payload_from_chunk(metadata, artifact)]
    item["metadata"] = metadata
    return item


def image_payload_from_chunk(metadata: dict[str, Any], artifact: dict[str, Any]) -> dict[str, Any]:
    image_path = metadata["image_path"]
    artifact_dir = Path(artifact["artifact_dir"])
    return {
        "image_id": metadata.get("image_run_id") or image_path,
        "file_ref": str(artifact_dir / image_path),
        "caption": metadata.get("caption"),
    }


def document_sort_key(document: dict[str, Any]) -> tuple[str, str]:
    return (str(document.get("updated_at") or ""), str(document.get("document_id") or ""))


def normalize_consumer(consumer: str) -> DocumentConsumer:
    if consumer not in {"manual", "llm_text", "llm_multimodal"}:
        raise ValueError(f"unknown document consumer: {consumer}")
    return consumer  # type: ignore[return-value]
