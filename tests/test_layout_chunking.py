from __future__ import annotations

import json

import pytest

from zoterorag.config import ExtractConfig
from zoterorag.embeddings.indexer import embedding_batch_hash, embedding_input_for_chunk
from zoterorag.extractors.deepseek_converter import html_table_to_md, parse_page
from zoterorag.normalize.layout import LayoutPolicy, layout_chunks
from zoterorag.normalize.markdown import normalize_markdown_document
from zoterorag.normalize.merge_extract_segments import merge_extract_segments


def block(text, page=0, label="text", **kwargs):
    return dict(text=text, markdown=text, label=label, source_page_idx=page, **kwargs)


def cut(blocks, overlap=16):
    images = [
        dict(
            chunk_id=f"doc:image:{idx}",
            document_id="doc",
            chunk_type="image",
            metadata={},
        )
        for idx, b in enumerate(blocks)
        if b["label"] == "image"
    ]
    return layout_chunks("doc", blocks, images, LayoutPolicy(128, overlap))


def test_real_overlap_with_global_pages_and_section_boundaries():
    last = "Keep this sentence."
    blocks = [
        block("1. Intro", 7, "title"),
        block("Alpha. " * 65 + last, 7),
        block("Running title", 8, "header"),
        block("22", 8, "page_number"),
        block("Beta. " * 60, 8),
        block("2. Results", 9, "title"),
        block("Findings", 9),
    ]
    a, b, c = cut(blocks)
    assert a["text"].endswith(last) and b["text"].startswith(last)
    assert b["metadata"]["overlap_chars"] == len(last)
    assert b["metadata"]["overlap_from"] == a["chunk_id"]
    assert (b["metadata"]["page_start"], b["metadata"]["page_end"]) == (8, 9)
    assert "Running title" not in b["text"] and "22" not in b["text"]
    assert c["heading_path"] == ["2. Results"] and c["metadata"]["page_start"] == 10
    assert c["prev_chunk_id"] == b["chunk_id"] and a["next_chunk_id"] == b["chunk_id"]
    assert "Beta" not in c["text"]
    assert last not in cut(blocks, overlap=0)[1]["text"]


def test_gap_or_bad_order_is_not_a_continuous_page_range():
    assert [c["text"] for c in cut([block("first"), block("third", 2)])] == [
        "first",
        "third",
    ]
    with pytest.raises(ValueError, match="page map"):
        cut([block("third", 2), block("first")])
    with pytest.raises(ValueError, match="page map"):
        cut([block("negative", -1)])


def test_grouped_tables_keep_names_and_four_row_limit():
    html = (
        '<table><tr><th rowspan="2">Run</th><th colspan="2">Score</th></tr>'
        "<tr><th>CPU</th><th>GPU</th></tr>"
        + "".join(f"<tr><td>{i}</td><td>3</td><td>4</td></tr>" for i in range(9))
        + "</table>"
    )
    text = html_table_to_md(html)
    pieces = cut(
        [block("Table 1. Scores", label="table_caption"), block(text, label="table")]
    )
    assert len(pieces) == 3
    for chunk in pieces:
        assert chunk["text"].startswith(
            "Table 1. Scores\n| Run | Score / CPU | Score / GPU |"
        )
    assert sum(c["text"].count("| 3 | 4 |") for c in pieces) == 9
    assert all(c["metadata"]["page_start"] == 1 for c in pieces)


def test_body_rowspan_repeats_labels_across_table_chunks():
    text = html_table_to_md(
        '<table><tr><th>Group</th><th>Profile</th><th>Count</th></tr>'
        '<tr><td rowspan="2">I</td><td>Alpha</td><td>15</td></tr>'
        '<tr><td>Beta</td><td>22</td></tr>'
        '<tr><td rowspan="3">II</td><td>Alpha</td><td>30</td></tr>'
        '<tr><td>Beta</td><td>48</td></tr>'
        '<tr><td>Gamma</td><td>51</td></tr></table>'
    )
    a, b = cut([block(text, label="table")])
    assert "| I | Beta | 22 |" in a["text"]
    assert "| II | Beta | 48 |" in a["text"]
    assert b["text"].splitlines() == [
        "| Group | Profile | Count |", "| --- | --- | --- |", "| II | Gamma | 51 |"
    ]


def test_interior_spans_keep_column_positions_without_duplicating_data():
    text = html_table_to_md(
        '<table><tr><td>A</td><td>B</td><td>C</td><td>D</td></tr>'
        '<tr><td>1</td><td rowspan="2">same</td><td colspan="2">combined</td></tr>'
        '<tr><td>2</td><td>left<br/>value</td><td>right</td></tr></table>'
    )
    assert text.splitlines()[2:] == [
        "| 1 | same | combined |  |", "| 2 | same | left value | right |"
    ]
    for bad in ('colspan="999999999"', 'rowspan="0"', 'rowspan="many"'):
        malformed = f"<table><tr><td {bad}>keep</td></tr></table>"
        assert html_table_to_md(malformed) == malformed


def test_unbroken_block_and_long_table_do_not_lose_characters():
    text = "X" * 1567
    chunks = cut([block(text)], overlap=0)
    assert max(len(c["text"]) for c in chunks) <= 512
    assert "".join(c["text"] for c in chunks) == text
    table = "| a |\n| --- |\n| " + text + " |"
    rows = cut([block(table, label="table")])
    assert sum(c["text"].count("X") for c in rows) == len(text)


def test_multiple_panels_across_columns_and_number_on_neighboring_page():
    blocks = [
        block("", label="image"),
        block("Fig. 4. Left", label="image_caption", bbox=[4, 720, 490, 810]),
        block("column text " * 35),
        block("", label="image"),
        block("continuation", label="image_caption", bbox=[510, 721, 980, 810]),
        block("Fig. 5. Full caption.", 1),
        block("", 2, "image"),
        block("Fig. 5", 2, "image_caption"),
    ]
    a, b, c = [c for c in cut(blocks) if c["chunk_type"] == "image"]
    assert a["text"] == b["text"] == "Fig. 4. Left continuation"
    assert a["metadata"]["image_run_id"] == b["metadata"]["image_run_id"]
    assert (a["metadata"]["image_run_count"], b["metadata"]["image_run_position"]) == (
        2,
        2,
    )
    assert c["text"] == "Fig. 5. Full caption."
    assert (c["metadata"]["page_start"], c["metadata"]["caption_page"]) == (3, 2)


def test_ambiguous_caption_and_unnumbered_illustration_do_not_steal_a_figure():
    blocks = [
        block("Fig. 2. One"),
        block("", 1, "image"),
        block("Fig. 2", 1, "image_caption"),
        block("", 1, "image"),
        block("Fig. 2. Another", 2),
    ]
    a, b = [c for c in cut(blocks) if c["chunk_type"] == "image"]
    assert a["text"] == "Fig. 2" and b["text"] == ""
    assert "figure_number" not in b["metadata"]
    with pytest.raises(ValueError, match="missing normalized image"):
        layout_chunks("doc", blocks, [], LayoutPolicy())


def test_context_for_an_unlabelled_image_is_local_and_ignores_contact_lines():
    blocks = [
        block("contact@example.test"),
        block("", label="image"),
        block("Current page"),
        block("Next page", 1),
    ]
    image = cut(blocks)[-1]
    assert image["text"] == "Current page"
    assert image["metadata"]["page_start"] == 1


def test_title_and_section_are_image_embedding_context_only(tmp_path):
    title = "A descriptive article title"
    blocks = [
        block(title, label="title"),
        block("1. Results", label="title"),
        block("Evidence"),
        block("", label="image"),
        block("Figure 1. Good.", label="image_caption"),
    ]
    text, image = cut(blocks)
    image["metadata"]["image_embedding_path"] = "sample.png"
    artifact = {"artifact_dir": tmp_path}
    assert embedding_input_for_chunk(text, artifact, "document").text == text["text"]
    assert (
        embedding_input_for_chunk(image, artifact, "document").text
        == title + "\n1. Results\nFigure 1. Good."
    )
    assert image["text"] == "Figure 1. Good."
    image["text"] = ""
    assert embedding_input_for_chunk(image, artifact, "document").text == ""


def test_layout_batch_identity_covers_page_and_crop_but_preserves_legacy_hash(tmp_path):
    image = cut([block("", label="image")])[0]
    meta = image["metadata"]
    meta.update(
        image_embedding_path="sample.png",
        embedding_policy={"embedding_sha256": "first"},
    )
    data = embedding_input_for_chunk(image, {"artifact_dir": tmp_path}, "document")
    args = dict(
        profile_hash="profile", document_id="doc", chunk_type="image", inputs=[data]
    )
    legacy = embedding_batch_hash(**args)
    assert legacy == embedding_batch_hash(
        **args, chunks=[{"metadata": {"title": "legacy"}}]
    )
    initial = embedding_batch_hash(**args, chunks=[image])
    meta["page_start"] = 2
    moved = embedding_batch_hash(**args, chunks=[image])
    meta["embedding_policy"]["embedding_sha256"] = "second"
    replaced = embedding_batch_hash(**args, chunks=[image])
    assert len({legacy, initial, moved, replaced}) == 4


def test_merge_rewrites_image_paths_preserves_pages_and_rejects_stale_layout(tmp_path):
    dirs = []
    for i in range(2):
        d = tmp_path / str(i)
        (d / "images").mkdir(parents=True)
        (d / "images/x.png").write_bytes(b"fixture")
        blocks = [
            block("Page " + str(i + 1), i),
            block("![image](images/x.png)", i, "image", img_path="images/x.png"),
        ]
        (d / "full.md").write_text(
            "\n\n".join(b["markdown"] for b in blocks), encoding="utf-8"
        )
        (d / "deepseek_content_list.json").write_text(
            json.dumps(blocks), encoding="utf-8"
        )
        dirs.append(d)
    merged = merge_extract_segments(dirs, tmp_path / "merged")
    assert "## Part" not in merged.read_text(encoding="utf-8")
    sidecar = json.loads(merged.with_name("merged_layout.json").read_bytes())
    assert (
        sidecar[-1]["img_path"] == "images/img002.png"
        and "img002" in sidecar[-1]["markdown"]
    )
    kwargs = dict(
        source_markdown=merged, output_root=tmp_path / "out", document_id="doc"
    )
    result = normalize_markdown_document(**kwargs)
    assert result.manifest["chunk_policy"]["name"] == "deepseek-layout-v2"
    assert [item["page_start"] for item in result.images] == [1, 2]
    assert (
        result.images[-1]["image_run_id"]
        == result.chunks[-1]["metadata"]["image_run_id"]
    )
    assert [
        c["metadata"]["page_start"] for c in result.chunks if c["chunk_type"] == "image"
    ] == [1, 2]
    merged.write_text("Changed", encoding="utf-8")
    with pytest.raises(ValueError, match="layout does not match"):
        normalize_markdown_document(**kwargs)
    assert (
        normalize_markdown_document(**kwargs, use_layout=False).chunks[0]["text"]
        == "Changed"
    )
    (dirs[1] / "deepseek_content_list.json").write_text(
        '[{"type":"text"}]', encoding="utf-8"
    )
    merged = merge_extract_segments(dirs, tmp_path / "merged")
    assert not merged.with_name("merged_layout.json").exists()
    assert "## Part 2" in merged.read_text(encoding="utf-8")
    assert (
        normalize_markdown_document(**kwargs).manifest["chunk_policy"]["name"]
        == "markdown-v1"
    )


def test_zero_area_placeholder_is_auditable_other_bad_boxes_fail():
    def marker(label, box):
        return f"<｜ref｜>{label}<｜/ref｜><｜box｜>[[{box}]]<｜/box｜>suffix"

    [(label, _, text)] = list(parse_page(marker("image", "1,20,3,20")))
    assert (label, text) == ("empty_image_box", "suffix")
    for tag, box in [
        ("image", "1,3,0,1"),
        ("text", "1,0,1,3"),
        ("image", "0,0,3,1001"),
    ]:
        with pytest.raises(ValueError, match="layout box"):
            list(parse_page(marker(tag, box)))


def test_policy_limits_and_defaults():
    assert ExtractConfig().deepseek_pages_per_request == 1000
    for kw in (
        {"deepseek_pages_per_request": 1001},
        {"layout_target": True},
        {"layout_target": 128, "layout_overlap": 50},
        {"layout_overlap": -1},
    ):
        with pytest.raises(ValueError):
            ExtractConfig(**kw)


def test_page_only_update_requires_new_vectors_and_duplicate_chunk_write_is_atomic(
    tmp_path,
):
    import sqlite3
    from contextlib import closing
    from tests.test_reembed_pipeline import seed_profiles
    from zoterorag.db import StateLedger
    from zoterorag.documents import get_document
    from zoterorag.embeddings import index_normalized_document
    from zoterorag.pipeline.ingest import stage_for_embedding
    from zoterorag.pipeline.reembed import create_reembed_plan

    md = tmp_path / "full.md"
    md.write_text("evidence", encoding="utf-8")
    store = tmp_path / "vectors"
    with closing(StateLedger(tmp_path / "state.sqlite")) as ledger:
        seed_profiles(ledger)

        def save(index):
            (tmp_path / "deepseek_content_list.json").write_text(
                json.dumps([block("evidence", index)]), encoding="utf-8"
            )
            result = normalize_markdown_document(
                source_markdown=md,
                output_root=tmp_path / "normalized",
                attachment_key="PAPER001",
                document_id="DOC1",
            )
            ledger.upsert_artifact_and_chunks(result.ledger_artifact(), result.chunks)
            return result

        def statuses():
            a = stage_for_embedding(
                ledger,
                document_id="DOC1",
                artifact=ledger.get_normalized_artifact("DOC1"),
                profile_name="stub_text",
                force=False,
            )
            b = create_reembed_plan(
                ledger, profile_name="stub_text", vector_store_dir=store
            )["documents"][0]
            return [a["status"], b["status"]]

        old = save(0)
        index_normalized_document(
            ledger=ledger,
            vector_store_dir=store,
            profile_name="stub_text",
            document_id="DOC1",
        )
        assert statuses() == ["done", "done"]
        new = save(1)
        assert old.manifest["document_hash"] == new.manifest["document_hash"]
        assert statuses() == ["pending", "pending"]
        with pytest.raises(sqlite3.IntegrityError):
            ledger.upsert_artifact_and_chunks(
                {**old.ledger_artifact(), "document_hash": "partial"}, old.chunks * 2
            )
        assert (
            ledger.get_normalized_artifact("DOC1")["document_hash"]
            == new.manifest["document_hash"]
        )
        (chunk,) = get_document(ledger, "DOC1", include_chunks=True)["chunks"]
        assert chunk["page_link"].endswith("/PAPER001?page=2")
        assert len(ledger.search_chunks_fulltext("evidence")) == 1
        index_normalized_document(
            ledger=ledger,
            vector_store_dir=store,
            profile_name="stub_text",
            document_id="DOC1",
        )
        assert statuses() == ["done", "done"]
