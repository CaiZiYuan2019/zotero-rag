from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from tests._support import workspace_tmpdir
from tests.test_cli import run_main, write_config
from zoterorag.config import load_config
from zoterorag.db import StateLedger
from zoterorag.extractors.manager import ExtractionManager, ExtractionRequest
from zoterorag.normalize.markdown import normalize_markdown_document
from zoterorag.extractors.deepseek import (
    DEFAULT_PURPOSE,
    DeepSeekIncompleteResult,
    DeepSeekOCRError,
    DeepSeekOCRProvider,
    plan_deepseek_segments,
)
from zoterorag.extractors.cache import sha256_file
from zoterorag.extractors.replay import read_cached_pages, replay_deepseek
from zoterorag.normalize.merge_extract_segments import merge_extract_segments

try:
    import fitz
except ImportError:
    fitz = None


def page(index, text="body", reason="stop"):
    return {"index": index, "text": text, "finish_reason": reason}


def result(pages, purpose=DEFAULT_PURPOSE):
    return {"id": "fixture", "purpose": purpose, "page_count": len(pages), "pages": pages}


def marker(label, content="", bbox="0,0,500,500"):
    return f"<｜ref｜>{label}<｜/ref｜><｜box｜>[[{bbox}]]<｜/box｜>{content}"


@unittest.skipIf(fitz is None, "requires the pdf extra")
class DeepSeekProviderTests(unittest.TestCase):
    def setUp(self):
        self.root = self.enterContext(workspace_tmpdir("deepseek-provider-"))
        self.source = self.root / "original.pdf"
        self.cache = self.root / "cache"
        with fitz.open() as doc:
            for number in range(1, 5):
                p = doc.new_page(width=144, height=72)
                p.insert_text((5, 15), f"source page {number}")
                p.draw_rect(fitz.Rect(0, 36, 72, 72), color=(0, 1, 0), fill=(0, 1, 0))
            doc.save(self.source)
        self.client = Mock()
        self.provider = DeepSeekOCRProvider(api_key="fixture-only", client=self.client)
        self.client.post.return_value.status_code = 200

    def job(self, selection="", **options):
        job = self.provider.submit(self.source, "options-hash", options={"page_ranges": selection, **options})
        self.assertEqual("completed", self.provider.poll(job.external_job_id).state)
        return job.external_job_id

    def fetch(self, job, **options):
        return self.provider.download(job, self.cache, source_pdf=self.source, options=options)

    def test_whole_pdf_and_byte_limited_subsets(self):
        with patch("zoterorag.extractors.deepseek.MAX_BYTES", self.source.stat().st_size):
            self.assertEqual("", plan_deepseek_segments(self.source, 4, 1000)[0].selected_pages)
        by_page = plan_deepseek_segments(self.source, 4, 3)
        self.assertEqual(["1-3", "4-4"], [s.selected_pages for s in by_page])
        sizes = []
        with fitz.open(self.source) as pdf:
            for start in range(4):
                with fitz.open() as part:
                    part.insert_pdf(pdf, from_page=start, to_page=start)
                    sizes.append(len(part.tobytes(garbage=4, deflate=True)))
        with patch("zoterorag.extractors.deepseek.MAX_BYTES", max(sizes) + 8):
            chunks = plan_deepseek_segments(self.source, 4, 1000)
            self.assertEqual(["1-1", "2-2", "3-3", "4-4"], [s.selected_pages for s in chunks])
            for i, chunk in enumerate(chunks):
                self.cache = self.root / f"limited-{i}"
                self.client.post.return_value.json.return_value = result([page(0)])
                self.fetch(self.job(chunk.selected_pages))
                self.assertLessEqual((self.cache / "upload.pdf").stat().st_size, max(sizes) + 8)
        with patch("zoterorag.extractors.deepseek.MAX_BYTES", 1):
            with self.assertRaisesRegex(ValueError, "page 1 exceeds"):
                plan_deepseek_segments(self.source, 4, 1000)

    def test_service_page_limit(self):
        book = self.root / "book.pdf"
        with fitz.open() as doc:
            for _ in range(1001):
                doc.new_page(width=20, height=20)
            doc.save(book)
        self.assertEqual(["1-1000", "1001-1001"], [s.selected_pages for s in plan_deepseek_segments(book, 1001, 2000)])
        with self.assertRaisesRegex(ValueError, "coverage"):
            plan_deepseek_segments(book, 1002, 1000)

    def test_empty_ocr_on_nonempty_native_or_scan_page_is_retained(self):
        self.source = self.root / "nonempty.pdf"
        with fitz.open() as doc:
            p = doc.new_page()
            p.insert_text((20, 30), "A real text layer. " * 8, fontsize=5)
            scan = p.get_pixmap()
            p = doc.new_page()
            p.insert_image(p.rect, pixmap=scan)
            doc.new_page()
            doc.save(self.source)
        self.client.post.return_value.json.return_value = result([page(i, " ") for i in range(3)])
        for _ in range(2):
            with self.assertRaisesRegex(DeepSeekIncompleteResult, r"pages \[1, 2\]"):
                self.fetch(self.job())
        self.client.post.assert_called_once()
        self.assertTrue((self.cache / "response.json").exists())
        self.assertFalse((self.cache / "extract/full.md").exists())

    def test_unique_caption_recovered_from_native_text_when_only_doi_remains(self):
        self.source = self.root / "native.pdf"
        with fitz.open() as doc:
            p = doc.new_page()
            p.insert_text((10, 50), "Fig 4. Native caption missing from OCR")
            doc.save(self.source)
        self.client.post.return_value.json.return_value = result([
            page(0, marker("image") + marker("text", "doi:10.1234/example.g004"))
        ])
        self.fetch(self.job(), dpi=72)
        blocks = json.loads((self.cache / "extract/deepseek_content_list.json").read_bytes())
        self.assertEqual("pdf_text_layer", blocks[1]["source"])
        self.assertTrue(blocks[1]["text"].startswith("Fig 4. Native"))

    def test_offline_replay_requires_exact_hash_complete_source_and_new_output(self):
        dirs = []
        for i, selection in enumerate(["3-4", "1-2"]):
            self.cache = self.root / f"cache-{i}"
            self.client.post.return_value.json.return_value = result([page(0, f"start {selection}"), page(1)])
            self.fetch(self.job(selection))
            dirs.append(self.cache)
        target = self.root / "replayed"
        with self.assertRaisesRegex(DeepSeekIncompleteResult, "Missing source pages"):
            replay_deepseek(self.source, dirs[:1], target, "doc")
        with self.assertRaisesRegex(ValueError, "Duplicate source page"):
            replay_deepseek(self.source, dirs + dirs, target, "doc")
        out = replay_deepseek(self.source, dirs, target, "doc")
        self.assertEqual(4, json.loads((target / "replay.json").read_bytes())["pages"])
        self.assertTrue(out.chunks[0]["text"].startswith("start 1-2"))
        self.assertEqual(4, out.chunks[0]["metadata"]["page_end"])
        with self.assertRaises(FileExistsError):
            replay_deepseek(self.source, dirs, target, "doc")
        (dirs[0] / "upload.pdf").write_bytes(b"corrupted")
        with self.assertRaisesRegex(ValueError, "checksum"):
            replay_deepseek(self.source, dirs, self.root / "again", "doc")
        self.assertEqual(2, self.client.post.call_count)

    def test_rich_subset_matches_wire_pdf_crops_and_merge(self):
        text = (
            "preface\n"
            + marker("Title", "Study")
            + marker("image", bbox="0,500,500,1000")
            + marker("image_caption", "sample")
            + marker("table", "<table><tr><td>A|B</td></tr></table>")
        )
        body = result([page(1, "plain page"), page(0, text)])

        def post(url, *, files, headers, data, timeout):
            self.assertEqual("https://api.deepseek.com/v1/tools/ocr", url)
            self.assertEqual({"purpose": DEFAULT_PURPOSE}, data)
            self.assertEqual("application/pdf", files["file"][2])
            with fitz.open(stream=files["file"][1].read(), filetype="pdf") as doc:
                self.assertEqual(["source page 2", "source page 4"], [p.get_text().strip() for p in doc])
            return Mock(status_code=200, json=Mock(return_value=body))

        self.client.post.side_effect = post
        job = self.job("2,4")
        self.client.post.assert_not_called()
        artifact = self.fetch(job, dpi=72)
        manifest = json.loads(artifact.manifest_path.read_text(encoding="utf-8"))
        self.assertEqual([1, 3], manifest["selected_original_page_indices"])
        self.assertNotEqual(manifest["source_pdf_sha256"], manifest["uploaded_pdf_sha256"])
        markdown = Path(manifest["markdown_path"]).read_text(encoding="utf-8")
        self.assertLess(markdown.index("preface"), markdown.index("# Study"))
        self.assertNotIn("<!-- page", markdown)
        self.assertTrue(markdown.rstrip().endswith("plain page"))
        self.assertIn("*sample*", markdown)
        self.assertIn(r"| A\|B |", markdown)
        img = fitz.Pixmap(str(self.cache / "extract/images/page_002_img_1.png"))
        self.assertEqual((72, 36, (0, 255, 0)), (img.width, img.height, img.pixel(10, 10)))
        blocks = json.loads(Path(manifest["content_list_path"]).read_text(encoding="utf-8"))
        self.assertEqual((1, 3), (blocks[-1]["page_idx"], blocks[-1]["source_page_idx"]))
        merged = merge_extract_segments([artifact.artifact_dir], self.root / "merged")
        self.assertIn("images/img001.png", merged.read_text(encoding="utf-8"))
        self.assertTrue((merged.parent / "images/img001.png").is_file())

    def test_manager_reuses_completed_job_and_normalizes_chunks(self):
        self.client.post.return_value.json.return_value = result(
            [page(0, marker("image")), page(1, "sample")]
        )
        ledger = StateLedger(self.root / "state.sqlite")
        self.addCleanup(ledger.close)
        manager = ExtractionManager(ledger=ledger, provider=self.provider, cache_dir=self.cache)
        request = ExtractionRequest(input_file=self.source, selected_pages="1,4", selected_page_count=2)
        first = manager.ensure_extraction(request)
        second = manager.ensure_extraction(request)
        self.assertTrue(second.cache_hit)
        self.assertEqual("downloaded", first.job["state"])
        self.client.post.assert_called_once()
        normalized = normalize_markdown_document(
            source_markdown=Path(first.job["artifact_dir"]) / "extract/full.md",
            output_root=self.root / "normalized",
            document_id="fixture",
        )
        self.assertEqual(1, len(normalized.images))
        self.assertTrue(any("sample" in c["text"] for c in normalized.chunks))
        self.assertTrue(all("<!-- page" not in c["text"] for c in normalized.chunks))

    def test_readonly_budget_dedup_and_cache_validation(self):
        config = write_config(self.root)
        paths = load_config(config).paths
        ledger = StateLedger(paths.state_db)
        self.addCleanup(ledger.close)
        row = dict(parent_key="PARENT01", content_type="application/pdf", file_path=str(self.source),
                   file_exists=True, classification="included_auto", relative_path="storage:paper.pdf")
        ledger.upsert_attachments([
            dict(row, attachment_key="SOURCE01"), dict(row, attachment_key="SOURCE02"),
            {**row, "attachment_key": "DUAL0001", "classification": "included_manual",
             "relative_path": "storage:paper_zh-CN_dual.pdf"},
            {**row, "attachment_key": "NOPDF001", "file_path": None, "file_exists": False},
        ])
        args = ["--config", str(config), "ocr-plan", "--details", "--price-per-1000", "2"]
        code, report = run_main(args)
        self.assertEqual(0, code)
        self.assertEqual({"pages": 8, "requests": 2, "files": 2, "cny": 0.016}, report["attachments"])
        self.assertEqual(report["unique_pdfs"], report["uncached_unique_pdfs"])
        self.assertEqual(4, report["unique_pdfs"]["pages"])
        self.assertEqual(2, len(report["skipped"]))
        self.assertFalse(ledger.list_jobs())
        self.assertFalse(ledger.list_extract_jobs())
        manager = ExtractionManager(ledger=ledger, provider=self.provider, cache_dir=self.cache)
        self.client.post.return_value.json.return_value = result([page(i, "content") for i in range(2)])
        for selection in ("1-2", "3-4"):
            extracted = manager.ensure_extraction(ExtractionRequest(
                input_file=self.source, selected_pages=selection, selected_page_count=2, attachment_key="SOURCE01"))
            report = run_main(args)[1]
            self.assertEqual(int(selection == "3-4"), report["verified_cached_pdfs"])
        self.assertEqual(0, report["uncached_unique_pdfs"]["pages"])
        self.assertEqual(2, len(report["files"][0]["verified_cache_dirs"]))
        (Path(extracted.job["artifact_dir"]) / "response.json").write_text("{}", encoding="utf-8")
        _, report = run_main([*args, "--zotero-key", "SOURCE01"])
        self.assertEqual(4, report["uncached_unique_pdfs"]["pages"])
        self.assertEqual(["SOURCE01"], report["rejected_caches"])
        self.assertEqual(2, self.client.post.call_count)
        self.assertFalse(ledger.list_jobs())
        self.assertEqual(1, run_main([*args, "--price-per-1000", "nan"])[0])

    def test_manager_records_permanent_truncation(self):
        self.client.post.return_value.json.return_value = result([page(0, reason="length")])
        ledger = StateLedger(self.root / "state.sqlite")
        self.addCleanup(ledger.close)
        manager = ExtractionManager(ledger=ledger, provider=self.provider, cache_dir=self.cache)
        job = manager.submit_only(ExtractionRequest(input_file=self.source, selected_pages="3")).job
        with self.assertRaises(DeepSeekIncompleteResult):
            manager.harvest(job["job_id"])
        failed = ledger.get_extract_job(job_id=job["job_id"])
        self.assertEqual("failed_manual_review", failed["state"])
        self.assertEqual("DeepSeekIncompleteResult", failed["error_code"])
        self.assertFalse((self.cache / job["cache_key"] / "manifest.json").exists())

    def test_broken_box_followed_by_valid_marker_requires_review(self):
        self.client.post.return_value.json.return_value = result([
            page(0, marker("text", "lost text", "5,2,il,8") + marker("text", "valid")),
            page(1, marker("text", "unmatched <｜/box｜>")),
        ])
        with self.assertRaisesRegex(DeepSeekIncompleteResult, r"source pages \[1, 2\]"):
            self.fetch(self.job("1-2"))
        self.assertTrue((self.cache / "response.json").is_file())
        self.assertFalse((self.cache / "manifest.json").exists())

    def test_text_with_unreadable_coordinate_is_kept_only_if_the_pdf_confirms_it(self):
        self.client.post.return_value.json.return_value = result([
            page(0, marker("text", "source page 3", "5,2,il,8") + marker("title", "Section")),
        ])
        self.fetch(self.job("3"))
        blocks = json.loads((self.cache / "extract/deepseek_content_list.json").read_bytes())
        self.assertEqual(["source page 3", "Section"], [b["text"] for b in blocks])
        self.assertEqual("pdf_verified_text_no_bbox", blocks[0]["source"])
        self.assertEqual(2, blocks[0]["source_page_idx"])
        self.assertNotIn("bbox", blocks[0])

    def test_unreadable_coordinate_requires_exact_numbers_and_word_boundaries(self):
        from zoterorag.extractors.deepseek_converter import parse_page

        pdf = Mock()
        for source, recognized in (
            ("-12.5", "12.5"), ("− 12.5", "12.5"), ("10–20 mg", "1020 mg"),
            ("10-20 mg", "20 mg"), ("12.5", "12"), ("12.5", "5"), ("12.50", "12.5"),
            ("2 500", "2500"), ("mM", "mm"), ("treatment", "treat"), ("yes yes", "yes"),
        ):
            with self.subTest(source=source, recognized=recognized):
                pdf.get_text.return_value = source
                with self.assertRaisesRegex(ValueError, "layout box"):
                    list(parse_page(marker("text", recognized, "5,2,il,8"), pdf_page=pdf))
        pdf.get_text.return_value = "TIR–RGB multi- \nmodal analysis -12.5"
        text = "TIR-RGB multimodal analysis -12.5"
        self.assertEqual(list(parse_page(marker("text", text, "5,2,il,8"), pdf_page=pdf)),
                         [("verified_text_no_box", None, text)])

    def test_fully_spanned_row_does_not_shift_the_next_row(self):
        from zoterorag.extractors.deepseek_converter import html_table_to_md

        md = html_table_to_md(
            '<table><tr><th>Name</th><th>Value</th></tr>'
            '<tr><td rowspan="2">A</td><td rowspan="2">1</td></tr><tr></tr>'
            '<tr><td>B</td><td>2</td></tr></table>'
        )
        self.assertEqual(["| A | 1 |", "| A | 1 |", "| B | 2 |"], md.splitlines()[-3:])

    def test_bad_layout_needs_page_review_without_key_cooldown(self):
        from zoterorag.extractors.key_pool import ApiKeyRef, ExtractorKeyPool

        self.client.post.return_value.json.return_value = result([
            page(0, marker("text", "inverted", "0,800,500,400")),
            page(1, "<｜ref｜>partial"),
        ])
        ledger = StateLedger(self.root / "state.sqlite")
        self.addCleanup(ledger.close)
        pool = ExtractorKeyPool([ApiKeyRef("test", "fixture")])
        manager = ExtractionManager(ledger=ledger, provider=self.provider, cache_dir=self.cache, key_pool=pool)
        job = manager.submit_only(ExtractionRequest(input_file=self.source, selected_pages="2,4")).job
        with patch.object(pool, "mark_key_cooldown") as cooldown:
            with self.assertRaisesRegex(DeepSeekIncompleteResult, r"source pages \[2, 4\]"):
                manager.harvest(job["job_id"])
            cooldown.assert_not_called()
        self.assertEqual(ledger.get_extract_job(job_id=job["job_id"])["state"], "failed_manual_review")
        self.assertTrue((self.cache / job["cache_key"] / "response.json").exists())

    def test_reviewed_retry_is_pinned_and_does_not_repost(self):
        job = self.job()
        response = result([page(0, "unfinished", "length"), page(1), page(2), page(3)])
        response["pages"][0]["review_method"] = "render_retry"  # Untrusted server flag.
        self.client.post.return_value.json.return_value = response
        with self.assertRaises(DeepSeekIncompleteResult):
            self.fetch(job)
        raw = self.cache / "response.json"
        request = self.cache / "request.json"
        digest = sha256_file(self.source)
        retry = self.cache / "rescue" / "render-0123456789abcdef"
        retry.mkdir(parents=True)
        with fitz.open(self.source) as doc, fitz.open() as subset:
            subset.insert_pdf(doc, from_page=0, to_page=0)
            subset.save(retry / "upload.pdf")
        subset_hash = sha256_file(retry / "upload.pdf")
        req = dict(source_pdf_sha256=digest, uploaded_pdf_sha256=subset_hash,
                   purpose=DEFAULT_PURPOSE, mode="original-page-render-v1",
                   selected_pages="1", selected_original_page_indices=[0], parent_response_sha256=sha256_file(raw))
        (retry / "request.json").write_text(json.dumps(req), encoding="utf-8")
        (retry / "response.json").write_text(json.dumps(result([page(0, "recovered")])), encoding="utf-8")
        review = dict(
            version=1, source_pdf_sha256=digest, uploaded_pdf_sha256=digest,
            request_sha256=sha256_file(request), response_sha256=sha256_file(raw),
            retry=dict(folder=retry.name, request_sha256=sha256_file(retry / "request.json"),
                       response_sha256=sha256_file(retry / "response.json"), uploaded_pdf_sha256=subset_hash),
            pages=[dict(index=0, method="render_retry", text="recovered", original_finish_reason="length",
                        text_sha256=hashlib.sha256(b"recovered").hexdigest())],
        )
        path = self.cache / "page_review.json"
        path.write_text(json.dumps(review), encoding="utf-8")
        with self.assertRaisesRegex(DeepSeekIncompleteResult, "manifest"):
            self.fetch(job)
        pin = sha256_file(path)
        (self.cache / "manifest.json").write_text(json.dumps({"page_review_sha256": pin}), encoding="utf-8")
        artifact = self.fetch(job, page_review_sha256=pin)
        self.assertEqual(pin, json.loads(artifact.manifest_path.read_bytes())["page_review_sha256"])
        self.assertIn("recovered", (self.cache / "extract/full.md").read_text(encoding="utf-8"))
        with fitz.open(self.source) as doc:
            _, pages, origins = read_cached_pages(self.source, [self.cache], doc, review_digests={self.cache: pin})
            self.assertEqual("length", pages[0]["finish_reason"])
            self.assertEqual("recovered", pages[0]["text"])
            self.assertEqual(pin, origins[0]["page_review_sha256"])
            with self.assertRaisesRegex(DeepSeekIncompleteResult, "ledger"):
                read_cached_pages(self.source, [self.cache], doc, review_digests={self.cache: ""})
        self.assertEqual(sha256_file(raw), review["response_sha256"])
        from zoterorag.pipeline.ingest import _verify_ocr_sources

        ledger = Mock()
        ledger.get_extract_job.return_value = {
            "provider": "deepseek", "state": "downloaded", "pdf_sha256": digest,
            "artifact_dir": str(self.cache), "payload": {"page_review_sha256": pin},
        }
        document = {"expected_pdf_sha256": digest, "pages": 4}
        _verify_ocr_sources(ledger, document, "whole", None)
        with self.assertRaisesRegex(ValueError, "Invalid OCR page review"):
            _verify_ocr_sources(ledger, {**document, "pages": 3}, "whole", None)
        (retry / "response.json").write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError, "Invalid OCR page review"):
            _verify_ocr_sources(ledger, document, "whole", None)
        with self.assertRaisesRegex(DeepSeekIncompleteResult, "response.json"):
            self.fetch(job)
        raw.unlink()
        with self.assertRaisesRegex(DeepSeekIncompleteResult, "Missing cached"):
            self.fetch(job)
        self.client.post.assert_called_once()

    def test_omission_review_cannot_rewrite_unrelated_text(self):
        from zoterorag.extractors.page_review import _check_omissions

        text = marker("text", "keep") + marker("image") + marker("text", "keep")
        entry = dict(base_method="original", base_text_sha256=hashlib.sha256(text.encode()).hexdigest(),
                     omitted_images=[dict(index=0, bbox=[0, 0, 500, 500])],
                     text=text.replace("image", "empty_image_box"))
        _check_omissions(entry, page(0, text), None)
        entry["text"] += " unrelated"
        with self.assertRaisesRegex(DeepSeekIncompleteResult, "non-crop edit"):
            _check_omissions(entry, page(0, text), None)

    def test_full_text_restarts_after_local_failure(self):
        purpose = "text_recognition"
        self.client.post.return_value.json.return_value = result([page(i) for i in range(4)], purpose)
        job = self.job(purpose=purpose)
        with patch("zoterorag.extractors.deepseek.convert_pages", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "disk full"):
                self.fetch(job, purpose=purpose)
        self.assertFalse((self.cache / "manifest.json").exists())
        self.assertTrue((self.cache / "response.json").is_file())
        self.assertEqual(self.source.read_bytes(), (self.cache / "upload.pdf").read_bytes())
        self.source.unlink()
        # A new provider can finish conversion from disk without credentials.
        offline = DeepSeekOCRProvider(client=Mock())
        artifact = offline.download(job, self.cache, source_pdf=self.source, options={"purpose": purpose})
        offline.client.post.assert_not_called()
        self.assertTrue(artifact.manifest_path.is_file())

    def test_incomplete_retained_without_publishing_or_resubmitting(self):
        self.client.post.return_value.json.return_value = result([page(0, reason="length")])
        job = self.job("3")
        for _ in range(2):
            with self.assertRaisesRegex(DeepSeekIncompleteResult, r"length on source pages \[3\]"):
                self.fetch(job)
        self.client.post.assert_called_once()
        self.assertFalse((self.cache / "manifest.json").exists())
        self.assertTrue((self.cache / "response.json").exists())

    def test_rejects_bad_page_coverage_purpose_type_and_api_errors(self):
        job = self.job("1-2")
        for malformed in (
            result([page(0), page(0)]),
            result([page(0), page(2)]),
            result([page(0)]),
            result([page(0), page(True)]),
            result([page(0), page(1, None)]),
            result([page(0), page(1, reason="unknown")]),
            result([page(0), page(1)], "text_recognition"),
            {"error": {"message": "upstream fixture"}},
        ):
            with self.subTest(body=malformed):
                self.client.post.return_value.json.return_value = malformed
                with self.assertRaises(DeepSeekOCRError) as raised:
                    self.fetch(job)
                self.assertNotIn("upstream fixture", str(raised.exception))
                self.assertFalse((self.cache / "manifest.json").exists())
        self.client.post.return_value.status_code = 429
        with self.assertRaises(DeepSeekOCRError) as raised:
            self.fetch(job)
        self.assertEqual(429, raised.exception.status_code)

    def test_refuse_stale_pdf_and_inconsistent_job_before_network(self):
        ledger = StateLedger(self.root / "state.sqlite")
        self.addCleanup(ledger.close)
        manager = ExtractionManager(ledger=ledger, provider=self.provider, cache_dir=self.cache)
        with self.assertRaisesRegex(ValueError, "changed since extraction planning"):
            manager.submit_only(ExtractionRequest(self.source, pdf_sha256="0" * 64))
        self.assertFalse(ledger.list_extract_jobs())
        job = manager.submit_only(ExtractionRequest(self.source, selected_pages="1-2")).job
        ledger.conn.execute("UPDATE extract_jobs SET selected_pages='2-3' WHERE job_id=?", (job["job_id"],))
        with self.assertRaisesRegex(ValueError, "does not match the planned PDF"):
            manager.resume_extraction(job["job_id"])
        self.client.post.assert_not_called()

    def test_pending_cached_upload_revalidates_pdf_and_page_map(self):
        job = self.job("1-2")
        self.client.post.side_effect = TimeoutError("request timed out")
        with self.assertRaises(TimeoutError):
            self.fetch(job)
        original = self.source.read_bytes()
        self.source.write_bytes(original + b"\n%new edition")
        with self.assertRaisesRegex(ValueError, "Source PDF changed"):
            self.fetch(job)
        self.source.write_bytes(original)
        path = self.cache / "request.json"
        request = json.loads(path.read_text(encoding="utf-8"))
        request["selected_original_page_indices"] = [1, 2]
        path.write_text(json.dumps(request), encoding="utf-8")
        with self.assertRaisesRegex(DeepSeekOCRError, "page map"):
            self.fetch(job)
        self.client.post.assert_called_once()

    def test_transport_failure_propagates_and_can_retry(self):
        job = self.job("2")
        self.client.post.side_effect = TimeoutError("request timed out")
        with self.assertRaisesRegex(TimeoutError, "request timed out"):
            self.fetch(job)
        self.assertFalse((self.cache / "response.json").exists())
        self.client.post.side_effect = None
        self.client.post.return_value.json.return_value = result([page(0)])
        self.assertTrue(self.fetch(job).manifest_path.is_file())

    def test_parallel_downloads_share_one_response(self):
        self.client.post.return_value.json.return_value = result([page(0)])
        job = self.job("3")
        with ThreadPoolExecutor(max_workers=2) as pool:
            artifacts = list(pool.map(self.fetch, [job, job]))
        self.client.post.assert_called_once()
        self.assertEqual(artifacts[0], artifacts[1])

    def test_rejects_invalid_selection_before_post(self):
        for selection in ("0", "3-1", "1-5", "1,"):
            with self.subTest(selection=selection), self.assertRaises(ValueError):
                self.fetch(self.job(selection))
        self.client.post.assert_not_called()
