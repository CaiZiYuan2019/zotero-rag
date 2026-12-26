from __future__ import annotations

import unittest

from tests._support import workspace_tmpdir
from zoterorag.config import EmbeddingProfile
from zoterorag.db import StateLedger
from zoterorag.embeddings import index_normalized_document
from zoterorag.normalize import normalize_markdown_document
from zoterorag.pipeline import build_progress_report
from zoterorag.pipeline.progress import summarize_library


class ProgressReportTests(unittest.TestCase):
    def test_manual_inclusion_cannot_inflate_buildable_count_for_reading_copies(self) -> None:
        report = summarize_library([
            {"classification": "included_manual", "pdf_role": "bilingual"},
            {"classification": "included_auto", "relative_path": "storage:A_zh-CN_dual.pdf"},
            {"classification": "included_manual", "relative_path": "storage:primary.pdf"},
        ])
        self.assertEqual(1, report["buildable_count"])

    def test_progress_report_summarizes_local_build_state(self) -> None:
        with workspace_tmpdir("progress-report-") as tmpdir:
            ledger = StateLedger(tmpdir / "state.sqlite")
            try:
                ledger.upsert_embedding_profiles(
                    [
                        EmbeddingProfile(
                            name="stub_text",
                            provider="stub",
                            model="stub",
                            dimension=8,
                            modality="text",
                            enabled=True,
                            default_for_text=True,
                            backend="sqlite-local",
                        )
                    ]
                )
                ledger.upsert_attachments(
                    [
                        {
                            "attachment_key": "ATT1",
                            "parent_key": "PARENT1",
                            "content_type": "application/pdf",
                            "relative_path": "storage:paper.pdf",
                            "title": "Progress Paper",
                            "abstract": "Progress test",
                            "date": "2026",
                            "url": None,
                            "classification": "included_auto",
                            "source_quality": "primary_candidate",
                            "reasons": ["pdf_with_parent"],
                            "file_path": str(tmpdir / "paper.pdf"),
                            "file_exists": True,
                            "file_size": 12,
                            "file_mtime": 1.0,
                            "metadata": {},
                        },
                        {
                            "attachment_key": "ATT_REVIEW",
                            "parent_key": "PARENT2",
                            "content_type": "application/pdf",
                            "relative_path": "storage:paper_zh-CN_dual.pdf",
                            "title": "Review Paper",
                            "abstract": "",
                            "date": "2026",
                            "url": None,
                            "classification": "needs_review",
                            "source_quality": "suspected_translation_pdf",
                            "reasons": ["translation_marker:_zh-cn_dual.pdf"],
                            "file_path": None,
                            "file_exists": False,
                            "file_size": None,
                            "file_mtime": None,
                            "metadata": {},
                        },
                    ]
                )
                source_dir = tmpdir / "mineru"
                images_dir = source_dir / "images"
                images_dir.mkdir(parents=True)
                (images_dir / "fig.png").write_bytes(b"fake-image")
                markdown = source_dir / "full.md"
                markdown.write_text("# Progress Paper\n\nalpha beta\n\n![figure](images/fig.png)\n", encoding="utf-8")
                normalized = normalize_markdown_document(
                    source_markdown=markdown,
                    output_root=tmpdir / "normalized",
                    document_id="DOC1",
                    attachment_key="ATT1",
                )
                ledger.upsert_normalized_artifact(normalized.ledger_artifact())
                ledger.replace_document_chunks(normalized.document_id, normalized.chunks)
                ledger.upsert_extract_job(
                    {
                        "job_id": "extract-running",
                        "attachment_key": "ATT1",
                        "pdf_sha256": "a" * 64,
                        "selected_pages": "",
                        "cache_key": "cache-running",
                        "provider": "mineru",
                        "provider_version": "api-v4-vlm",
                        "options_hash": "options",
                        "api_key_alias": "mineru_1",
                        "external_job_id": "batch-running",
                        "state": "running",
                        "local_stage": "poll",
                    }
                )
                index_normalized_document(
                    ledger=ledger,
                    vector_store_dir=tmpdir / "vectors",
                    profile_name="stub_text",
                    document_id="DOC1",
                )

                report = build_progress_report(ledger)

                self.assertEqual(2, report["library"]["attachment_count"])
                self.assertEqual(1, report["library"]["buildable_count"])
                self.assertEqual(1, report["library"]["review_count"])
                self.assertEqual(1, report["normalize"]["artifact_count"])
                self.assertEqual(1, report["embedding"]["batch_count"])
                self.assertEqual({"completed": 1}, report["embedding"]["batches_by_status"])
                self.assertEqual(1, report["embedding"]["indexed_chunk_count"])
                self.assertEqual({"poll": 1}, report["extract_recovery"]["by_action"])
                self.assertEqual(1, report["extract_recovery"]["resumable_without_resubmit"])
                self.assertEqual(1, report["ingest_plan"]["document_count"])
                self.assertIn("complete", report["ingest_plan"]["next_stages"])
                self.assertFalse(report["eta"]["available"])
            finally:
                ledger.close()


    def test_progress_report_surfaces_unexpected_plan_errors_without_details(self) -> None:
        with workspace_tmpdir("progress-report-error-") as tmpdir:
            ledger = StateLedger(tmpdir / "state.sqlite")
            try:
                # Force an unexpected planning failure by corrupting the
                # embedding profile table so that list_embedding_profiles raises.
                ledger.conn.execute(
                    "INSERT INTO embedding_profiles(name, provider, model, dimension, modality, enabled, "
                    "default_for_text, default_for_multimodal, profile_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    ("bad", "stub", "stub", 8, "text", 1, 1, 0, "not-json"),
                )

                report = build_progress_report(ledger)

                ingest_plan = report["ingest_plan"]
                self.assertFalse(ingest_plan["available"])
                self.assertEqual("unexpected_error", ingest_plan["reason"])
                self.assertEqual("JSONDecodeError", ingest_plan["error_type"])
                # No raw exception message or traceback should leak.
                self.assertNotIn("error", ingest_plan)
            finally:
                ledger.close()


if __name__ == "__main__":
    unittest.main()
