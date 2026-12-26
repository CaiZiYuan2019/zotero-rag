from __future__ import annotations

import unittest

from tests._support import workspace_tmpdir
from zoterorag.db import StateLedger
from zoterorag.normalize import normalize_markdown_document
from zoterorag.search import fulltext_search


class FulltextSearchTests(unittest.TestCase):
    def test_signed_prefixes_restrict_every_branch_in_fts_and_fallback(self) -> None:
        ledger = StateLedger(":memory:")
        self.addCleanup(ledger.close)
        texts = ["alpha beta", "alpha alphabet", "delta beta gamma", "delta betamax", "beta"]
        ledger.replace_document_chunks("DOC", [
            dict(chunk_id=str(i), chunk_type="text", chunk_index=i, text=text)
            for i, text in enumerate(texts)
        ])
        for terms in ("alpha delta", "lpha elta"):
            hits = fulltext_search(ledger, f"{terms} +bet* -gam*", match_mode="any")
            self.assertEqual({"alpha beta", "delta betamax"}, {hit["text"] for hit in hits})
            hits = fulltext_search(ledger, f"{terms} -bet*", match_mode="any")
            self.assertEqual(["alpha alphabet"], [hit["text"] for hit in hits])
        self.assertEqual([], fulltext_search(ledger, "+bet* -bet*"))
        self.assertEqual(4, len(fulltext_search(ledger, "+bet*")))

    def test_fallback_cannot_reintroduce_excluded_hyphenated_or_accented_prefixes(self) -> None:
        ledger = StateLedger(":memory:")
        self.addCleanup(ledger.close)
        ledger.replace_document_chunks("DOC", [
            dict(chunk_id="1", chunk_type="text", chunk_index=0, text="alpha TNF alpha café")
        ])
        for prefix in ("TNF-a*", "cafe*"):
            for word in ("alpha", "lpha"):
                self.assertEqual([], fulltext_search(ledger, f"{word} -{prefix}"))
                self.assertEqual(1, len(fulltext_search(ledger, f"{word} +{prefix}")))

    def test_exclusions_apply_to_all_alternatives_and_substring_fallback(self) -> None:
        ledger = StateLedger(":memory:")
        self.addCleanup(ledger.close)
        ledger.replace_document_chunks("DOC", [
            dict(chunk_id=str(i), chunk_type="text", chunk_index=i, text=text)
            for i, text in enumerate(("alpha gamma", "beta gamma", "alpha", "beta", "beta delta"))
        ])
        for query in ("alpha beta -gamma -delta", "lpha eta -gamma -delta"):
            hits = fulltext_search(ledger, query, match_mode="any")
            self.assertEqual({"alpha", "beta"}, {hit["text"] for hit in hits})
        self.assertEqual([], fulltext_search(ledger, "alpha +gamma -alpha"))

    def test_fulltext_search_reads_normalized_chunks_without_embeddings(self) -> None:
        with workspace_tmpdir("fulltext-search-") as tmpdir:
            source_dir = tmpdir / "mineru"
            images_dir = source_dir / "images"
            images_dir.mkdir(parents=True)
            (images_dir / "fig.png").write_bytes(b"fake-image")
            markdown = source_dir / "full.md"
            markdown.write_text(
                "# Methods\n\n"
                "reproducible figure workflow text\n\n"
                "![workflow figure](images/fig.png)\n",
                encoding="utf-8",
            )
            ledger = StateLedger(tmpdir / "state.sqlite")
            try:
                normalized = normalize_markdown_document(
                    source_markdown=markdown,
                    output_root=tmpdir / "normalized",
                    document_id="DOC-FULLTEXT",
                )
                ledger.upsert_normalized_artifact(normalized.ledger_artifact())
                ledger.replace_document_chunks(normalized.document_id, normalized.chunks)

                text_hits = fulltext_search(
                    ledger,
                    "reproducible workflow",
                    chunk_type="text",
                    consumer="llm_text",
                )
                image_hits = fulltext_search(
                    ledger,
                    "workflow figure",
                    chunk_type="image",
                    consumer="manual",
                    image_return="file_ref",
                )

                self.assertEqual("DOC-FULLTEXT", text_hits[0]["document_id"])
                self.assertIsNone(text_hits[0]["rerank_score"])
                self.assertNotIn("images/fig.png", text_hits[0]["text"])
                self.assertNotIn("images/img001.png", text_hits[0]["text"])
                self.assertEqual("DOC-FULLTEXT", image_hits[0]["document_id"])
                self.assertEqual("images/img001.png", image_hits[0]["images"][0]["file_ref"])
                with self.assertRaises(RuntimeError):
                    fulltext_search(ledger, "workflow", rerank=True)

                bm25_hits = fulltext_search(
                    ledger,
                    "reproducible workflow",
                    chunk_type="text",
                    consumer="llm_text",
                    sort_by="bm25",
                )
                self.assertTrue(bm25_hits)
                scores = [hit["score"] for hit in bm25_hits]
                self.assertEqual(scores, sorted(scores, reverse=True))
            finally:
                ledger.close()


if __name__ == "__main__":
    unittest.main()
