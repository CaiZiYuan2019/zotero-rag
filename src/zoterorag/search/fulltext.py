from __future__ import annotations

from typing import Any

from ..db import StateLedger
from .identity import document_identities
from .results import SearchResult, ensure_rerank_disabled, sanitize_results_for_consumer


def fulltext_search(
    ledger: StateLedger,
    query: str,
    *,
    document_id: str | None = None,
    distinct_documents: bool = False,
    chunk_type: str | None = None,
    limit: int = 10,
    include_duplicate_sources: bool = False,
    consumer: str = "llm_text",
    image_return: str = "none",
    rerank: bool = False,
    sort_by: str = "score",
    match_mode: str = "all",
) -> list[dict[str, Any]]:
    """Search normalized Markdown chunks without embeddings or external APIs.

    ``sort_by`` accepts ``score`` (default custom chunk score) or ``bm25``;
    bm25 is exposed larger-is-better.
    """

    ensure_rerank_disabled(rerank)
    from .sources import select_hits

    size = max(1, limit)
    while True:
        rows = ledger.search_chunks_fulltext(
            query, document_id=document_id, chunk_type=chunk_type, limit=size, sort_by=sort_by, match_mode=match_mode,
        )
        identities = document_identities(ledger, (row["document_id"] for row in rows))
        hits = select_hits(ledger, ((r, identities[r["document_id"]]) for r in rows),
                           limit, include_duplicate_sources, distinct_documents=distinct_documents)
        if len(hits) >= limit or len(rows) < size:
            break
        size *= 2
    results = []
    for row, identity in hits:
        images = []
        metadata = dict(row.get("metadata") or {})
        if row["chunk_type"] == "image":
            images.append(
                {
                    "image_id": row["chunk_id"],
                    "caption": row["text"],
                    "file_ref": metadata.get("image_path"),
                }
            )
        result = SearchResult(
            document_id=row["document_id"],
            chunk_id=row["chunk_id"],
            title=row["document_id"],
            text=row["text"],
            score=float(row.get("score", 0.0)),
            metadata={
                **metadata,
                "chunk_type": row["chunk_type"],
                "heading_path": row.get("heading_path", []),
                "updated_at": row.get("updated_at"),
            },
            images=images,
        )
        results.append(identity.enrich_result(result.to_dict()))
    return sanitize_results_for_consumer(
        results,
        consumer=consumer,  # type: ignore[arg-type]
        image_return=image_return,  # type: ignore[arg-type]
    )
