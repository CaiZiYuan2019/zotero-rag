from contextlib import closing
import json
from unittest.mock import patch

import pytest

from tests.test_mcp_tools import build_context, seed_library
from zoterorag.embeddings import StubEmbeddingProvider
from zoterorag.index.local_vector import LocalVectorStore
from zoterorag.mcp.compact import compact_evidence
from zoterorag.mcp.tools import (
    zotero_rag_get_document,
    zotero_rag_search_multimodal,
    zotero_rag_search_text,
)
from zoterorag.search import fulltext_search
from zoterorag.search.identity import SourceIdentity
from zoterorag.search.sources import select_hits


def result(chunk, text, doc="DOC1", **metadata):
    return dict(
        document_id=doc,
        chunk_id=chunk,
        title="A paper title",
        parent_item_key="P1",
        attachment_key="A1",
        text=text,
        metadata=metadata,
    )


def test_titles_once_overlap_only_when_visible_and_no_mutation():
    a = result("a", "First. End.", heading_path=["Methods"], page_start=1, page_end=1)
    b = result(
        "b",
        "End.\n\nSecond.",
        overlap_chars=4,
        overlap_from="a",
        page_start=1,
        page_end=2,
    )
    c = result(
        "c", "End.\n\nOther paper.", doc="DOC2", overlap_chars=4, overlap_from="a"
    )
    out = compact_evidence([a, a, b, c], [], context_chars=2000)
    assert len(out["documents"]) == 2 and len(out["results"]) == 3
    assert out["results"][0]["section"] == "Methods"
    assert (
        out["results"][1]["text"] == "Second." and out["results"][1]["continues"] == "a"
    )
    assert out["results"][1]["page_end"] == 2
    assert out["results"][2]["text"] == c["text"]
    assert b["text"] == "End.\n\nSecond."
    assert (
        compact_evidence([b, a], [], context_chars=1200)["results"][0]["text"]
        == b["text"]
    )
    other = result("other", "Unrelated. End.")
    assert (
        compact_evidence([other, b], [], context_chars=1200)["results"][1]["text"]
        == b["text"]
    )


def test_serialized_json_budget_includes_escapes_and_warnings():
    a = result("a", '证据"\n\\\t' * 1200)
    out = compact_evidence([a], ["x" * 3000], context_chars=1024)
    assert len(json.dumps(out, ensure_ascii=False)) <= 1024
    assert out["warnings"] and out["budget_exhausted"]
    assert out["results"][0]["truncated"]
    assert a["text"].startswith(out["results"][0]["text"])
    out = compact_evidence(
        [a, result("b", "more")], [], context_chars=2000, preview_chars=90
    )
    assert not out["budget_exhausted"] and len(out["results"]) == 2
    assert len(out["results"][0]["text"]) <= 90
    assert out["results"][0]["truncated"]
    assert "truncated" not in out["results"][1]


def test_numbered_panels_collapsed_before_top_k():
    rows = [
        result("img1", "Fig. 4.", figure_number="4", image_run_id="a"),
        result("img2", "Fig. 4.", figure_number="4", image_run_id="a"),
        result("img3", "Fig. 5.", figure_number="5", image_run_id="b"),
    ]
    pairs = [(row, SourceIdentity("DOC1", "A1", "P1")) for row in rows]
    with patch("zoterorag.search.sources.source_catalog", return_value=({}, {}, {})):
        full = select_hits(None, pairs, 2, False)
        compact = select_hits(None, pairs, 2, False, collapse_figures=True)
    assert [x[0]["chunk_id"] for x in full] == ["img1", "img2"]
    assert [x[0]["chunk_id"] for x in compact] == ["img1", "img3"]
    assert [
        x["chunk_id"] for x in compact_evidence(rows, [], context_chars=2048)["results"]
    ] == ["img1", "img3"]


@pytest.mark.parametrize("sort_by", ["bm25", "score"])
def test_scope_precedes_fulltext_limits_and_applies_to_like(tmp_path, sort_by):
    context = build_context(tmp_path)
    with closing(context.ledger) as ledger:
        seed_library(context)
        chunks = ledger.list_chunks("DOC1", chunk_type="text")
        rows = [
            dict(chunks[0], chunk_id=f"DOC1:text:{i}", chunk_index=i)
            for i in range(1, 15)
        ]
        ledger.replace_document_chunks("DOC1", rows)
        second = dict(
            ledger.get_normalized_artifact("DOC1"),
            document_id="DOC2",
            attachment_key="ATT2",
        )
        ledger.upsert_normalized_artifact(second)
        ledger.replace_document_chunks(
            "DOC2", [dict(chunks[0], document_id="DOC2", chunk_id="DOC2:text:1")]
        )
        for query in ["figure", "igure"]:
            hits = ledger.search_chunks_fulltext(
                query, document_id="DOC2", limit=1, sort_by=sort_by
            )
            assert [x["chunk_id"] for x in hits] == ["DOC2:text:1"]


@pytest.mark.parametrize("sort_by", ["bm25", "score"])
def test_fulltext_filters_type_and_duplicates_before_limit(tmp_path, sort_by):
    context = build_context(tmp_path)
    with closing(context.ledger) as ledger:
        seed_library(context)
        text = ledger.list_chunks("DOC1", chunk_type="text")[0]
        image = ledger.list_chunks("DOC1", chunk_type="image")[0]
        rows = [
            dict(text, chunk_id=f"DOC1:text:{i}", chunk_index=i, text="figure " * 6)
            for i in range(12)
        ]
        ledger.replace_document_chunks("DOC1", [*rows, dict(image, chunk_index=12)])
        for query in ("figure", "igure"):
            hits = fulltext_search(
                ledger,
                query,
                document_id="DOC1",
                chunk_type="image",
                limit=1,
                sort_by=sort_by,
            )
            assert [h["chunk_id"] for h in hits] == [image["chunk_id"]]
        second = dict(
            ledger.get_normalized_artifact("DOC1"),
            document_id="DOC2",
            attachment_key="ATT2",
        )
        ledger.upsert_normalized_artifact(second)
        ledger.replace_document_chunks(
            "DOC2", [dict(text, document_id="DOC2", chunk_id="DOC2:text:1")]
        )
        artifacts = [
            {"document_id": doc, "pdf_sha256": "a" * 64} for doc in ("DOC1", "DOC2")
        ]
        states = {"ATT1": "included_manual", "ATT2": "included_auto"}
        with patch.object(
            ledger, "retrieval_sources", return_value=(artifacts, states)
        ):
            for limit in (1, 2, 20):
                hits = fulltext_search(ledger, "figure", sort_by=sort_by, limit=limit)
                assert [h["document_id"] for h in hits] == ["DOC2"]
                assert (
                    hits[0]["metadata"]["duplicate_sources"][0]["document_id"] == "DOC1"
                )
            hits = fulltext_search(ledger, "figure", document_id="DOC1", limit=1)
            assert hits[0]["document_id"] == "DOC1"


def test_single_document_scopes_all_sources_before_top_k(tmp_path):
    context = build_context(tmp_path)
    with (
        closing(context.ledger),
        patch(
            "zoterorag.embeddings.indexer._resolve_embedding_provider",
            return_value=StubEmbeddingProvider(dimension=256),
        ),
    ):
        seed_library(context)
        options = dict(
            query="figure",
            include_metadata=True,
            include_fulltext=True,
            include_vector=True,
            context_chars=3000,
        )
        result = zotero_rag_search_text(context, document_id="DOC1", **options)
        assert not result["warnings"] and set(result["documents"]) == {"DOC1"}
        assert [r["source"] for r in result["results"]] == ["metadata", "fulltext"]
        for fn, kwargs in [
            (zotero_rag_search_text, options),
            (zotero_rag_search_multimodal, dict(query_text="figure")),
        ]:
            missing = fn(context, document_id="NOT_REGISTERED", **kwargs)
            assert not missing["warnings"] and not missing["results"]

        def rows(*args, **kwargs):
            return [
                dict(
                    document_id=d,
                    chunk_id=d + ":text:1",
                    text=d,
                    metadata={},
                    modality="text",
                    score=sc,
                )
                for d, sc in [("DOC2", 0.99), ("DOC1", 0.1)]
            ]

        with patch.object(LocalVectorStore, "search", rows):
            result = zotero_rag_search_text(
                context, query="figure", document_id="DOC1", top_k=1
            )
            assert [r["text"] for r in result["results"]] == ["DOC1"]


def test_discover_one_per_document_before_top_k_then_scope(tmp_path):
    context = build_context(tmp_path)
    with (
        closing(context.ledger) as ledger,
        patch(
            "zoterorag.embeddings.indexer._resolve_embedding_provider",
            return_value=StubEmbeddingProvider(dimension=256),
        ),
    ):
        seed_library(context)
        rows = [
            dict(
                document_id=d,
                chunk_id=f"{d}:text:{idx}",
                text="evidence",
                chunk_type="text",
                chunk_index=idx,
                metadata={},
                modality="text",
                score=1 - idx / 10,
            )
            for idx, d in enumerate(["DOC1", "DOC1", "DOC1", "DOC2"])
        ]
        ledger.replace_document_chunks("DOC1", rows[:3])
        ledger.replace_document_chunks("DOC2", rows[3:])
        with patch.object(LocalVectorStore, "search", return_value=rows):
            result = zotero_rag_search_text(context, query="evidence", top_k=2)
            assert [r["document_id"] for r in result["results"]] == ["DOC1", "DOC1"]
            for options in ({}, {"include_fulltext": True, "include_vector": False}):
                discover = zotero_rag_search_text(
                    context,
                    query="evidence",
                    top_k=2,
                    distinct_documents=True,
                    context_chars=2000,
                    **options,
                )
                assert set(discover["documents"]) == {"DOC1", "DOC2"}
                assert len(discover["results"]) == 2
            scoped = zotero_rag_search_text(
                context, query="evidence", document_id="DOC1", top_k=3
            )
            assert len(scoped["results"]) == 3


def test_disabled_by_default_single_chunk_read_scoped_to_document(tmp_path):
    context = build_context(tmp_path)
    with closing(context.ledger):
        seed_library(context)
        options = dict(query="figure", include_vector=False, include_fulltext=True)
        full = zotero_rag_search_text(context, **options)
        assert "documents" not in full and full["image_return"] == "none"
        out = zotero_rag_search_text(context, **options, context_chars=1024)
        assert out["documents"]["DOC1"]["attachment_key"] == "ATT1"
        assert out["documents"]["DOC1"]["title"] == "Figure Paper"
        text = out["results"][0]
        assert "images/" not in json.dumps(out)
        read = zotero_rag_get_document(
            context, document_id="DOC1", chunk_id=text["chunk_id"]
        )
        assert len(read["document"]["chunks"]) == 1
        assert read["document"]["chunks"][0]["text"] == text["text"]
        empty = zotero_rag_get_document(
            context, document_id="DOC1", chunk_id="different:doc"
        )
        assert not empty["document"]["chunks"]
        image_id = context.ledger.list_chunks("DOC1", chunk_type="image")[0]["chunk_id"]
        read_image = zotero_rag_get_document(
            context, document_id="DOC1", chunk_id=image_id
        )
        assert len(read_image["document"]["chunks"]) == 1
        assert "images/" not in json.dumps(read_image)
        with pytest.raises(ValueError, match="compact"):
            zotero_rag_search_multimodal(
                context,
                query_text="test",
                context_chars=1024,
                consumer="llm_multimodal",
                image_return="base64",
            )
        with pytest.raises(ValueError, match="preview_chars"):
            zotero_rag_search_text(context, query="test", preview_chars=100)
        with pytest.raises(ValueError, match="context_chars"):
            zotero_rag_search_text(context, query="test", context_chars=100)
