"""Page-aware chunking of ordered DeepSeek blocks. No PDF coordinates are indexed."""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Iterator
from pathlib import Path
from typing import Any
import json
import re

from .markdown import estimate_tokens, strip_image_paths_for_text_chunk

Block = dict[str, Any]
Chunk = dict[str, Any]


@dataclass(frozen=True)
class LayoutPolicy:
    target: int = 512
    overlap: int = 64

    def __post_init__(self) -> None:
        if type(self.target) is not int or not 128 <= self.target <= 2048:
            raise ValueError("layout_target must be an integer from 128 through 2048")
        if type(self.overlap) is not int or not 0 <= self.overlap <= self.target // 3:
            raise ValueError(
                "layout_overlap must be an integer from 0 through layout_target // 3"
            )


def load_layout(source: Path, markdown: str) -> list[Block] | None:
    """Only accept a rich layout that describes exactly the supplied Markdown."""
    if source.name not in ("full.md", "merged_full.md"):
        return None
    path = source.with_name(
        "merged_layout.json"
        if source.name == "merged_full.md"
        else "deepseek_content_list.json"
    )
    if not path.is_file():
        return None
    blocks = json.loads(path.read_text(encoding="utf-8"))
    if not blocks or not all("markdown" in b and "label" in b for b in blocks):
        return None
    rendered = "\n\n".join(b["markdown"] for b in blocks)
    if rendered.strip() != markdown.strip():
        raise ValueError(
            f"DeepSeek layout does not match {source.name}. Reconvert the cached OCR response or use Markdown mode."
        )
    return blocks


def _paper_title(blocks: list[Block]) -> str:
    # The first page may also contain a journal masthead and abstract heading.
    titles = [
        b["text"].strip()
        for b in blocks
        if b["source_page_idx"] == 0
        and b["label"] in ("title", "sub_title")
        and 16 <= len(b["text"]) <= 240
    ]
    return max(titles, key=len, default="")


_FIGURE = re.compile(r"^(?:fig(?:ure)?\.?|图)\s*([A-Za-z]?\d+[A-Za-z]?)\b", re.I)
_SENTENCE = re.compile(r"(?<=[.!?。！？])\s+(?=[A-Z0-9\u4e00-\u9fff])")
_IGNORE = {"header", "footer", "page_number"}


def _pieces(text: str, size: int) -> Iterator[str]:
    """Prefer sentence boundaries, then whitespace, even in a single long OCR block."""
    while len(text) > size:
        ends = [m.start() for m in _SENTENCE.finditer(text, 0, size)]
        cut = ends[-1] if ends and ends[-1] >= size // 3 else text.rfind(" ", 0, size)
        if cut < size // 3:
            cut = size
        yield text[:cut].strip()
        text = text[cut:].lstrip()
    if text:
        yield text


def _table_parts(text: str, size: int) -> Iterator[str]:
    lines = text.splitlines()
    if len(lines) < 3 or not lines[0].startswith("|"):
        yield from _pieces(text, size)
        return
    header = "\n".join(lines[:2])
    if len(header) > size // 2:
        yield from _pieces(text, size)
        return
    rows = []
    for line in lines[2:]:
        for row in _pieces(line, size - len(header) - 1):
            if rows and (len(rows) >= 4 or len("\n".join([header, *rows, row])) > size):
                yield "\n".join([header, *rows])
                rows = []
            rows.append(row)
    if rows:
        yield "\n".join([header, *rows])


def _captions(blocks: list[Block]) -> dict[int, tuple[str, str | None, int, int, int]]:
    """Associate a numbered caption with the preceding panel run on the same page."""
    result = {}
    descriptions = {}
    for b in blocks:
        if b["label"] not in ("text", "image_caption"):
            continue
        text = b["text"].strip()
        match = _FIGURE.match(text)
        if match and re.match(r"^[.:|]\s+\S", text[match.end() :]):
            descriptions.setdefault((b["source_page_idx"], match[1]), []).append(text)
    pending = []
    active = None
    last_page = None
    for idx, b in enumerate(blocks):
        if last_page != b["source_page_idx"]:
            pending.clear()
            last_page = b["source_page_idx"]
            active = None
        label = b["label"]
        if label == "image":
            pending.append(idx)
        elif label == "image_caption":
            caption = b["text"].strip()
            match = _FIGURE.match(caption)
            if match:
                number = match[1]
                source_page = last_page
                if not caption[match.end() :].strip(" .:|"):
                    candidates = [
                        (page, t)
                        for page in (last_page - 1, last_page + 1)
                        for t in descriptions.get((page, number), [])
                    ]
                    if len(candidates) == 1:
                        source_page, caption = candidates[0]
                panels = list(pending)
            elif active and caption and not re.match(r"^[a-z]\)", caption):
                number, first, panels, source_page, box = active
                other = b.get("bbox")
                aligned = (
                    box
                    and other
                    and other[0] >= box[2] - 8
                    and abs(other[1] - box[1]) <= 15
                )
                if not aligned and (not caption[0].islower() or pending):
                    continue
                caption = first + " " + caption
                panels = panels + pending
            else:
                continue
            active = (number, caption, panels, source_page, b.get("bbox"))
            for pos, index in enumerate(panels, 1):
                result[index] = (caption, number, pos, len(panels), source_page)
            pending.clear()
        elif label in ("title", "sub_title", "table"):
            pending.clear()
            active = None
        elif label == "text" and len(b.get("text", "")) > 300:
            # OCR can read the body below the left caption before the right column.
            pending.clear()
    for idx, b in enumerate(blocks):
        if b["label"] != "image" or idx in result:
            continue
        near = [
            blocks[j]
            for j in (idx + 1, idx - 1)
            if 0 <= j < len(blocks)
            and blocks[j]["source_page_idx"] == b["source_page_idx"]
        ]
        # Do not borrow the preceding figure's numbered caption.
        for c in near:
            if c["label"] == "image_caption" and not _FIGURE.match(c["text"].strip()):
                result[idx] = (c["text"].strip(), None, 1, 1, b["source_page_idx"])
                break
    return result


def layout_chunks(
    document_id: str,
    blocks: list[Block],
    image_chunks: list[Chunk],
    policy: LayoutPolicy,
) -> list[Chunk]:
    captions = _captions(blocks)
    paper_title = _paper_title(blocks)
    image_iter = iter(image_chunks)
    heading = []
    chunks = []
    buffer = []
    target = policy.target * 4
    limit = target * 5 // 4
    overlap = policy.overlap * 4
    previous_page = -1
    repeated = 0

    def flush(carry: bool = False) -> None:
        nonlocal repeated
        if not buffer:
            return
        text = "\n\n".join(part for _, part in buffer)
        start, end = buffer[0][0], buffer[-1][0]
        number = len(chunks) + 1
        chunks.append(
            dict(
                chunk_id=f"{document_id}:text:{number:05d}",
                document_id=document_id,
                chunk_type="text",
                chunk_index=number,
                text=text,
                heading_path=list(heading),
                metadata=dict(
                    token_estimate=estimate_tokens(text), page_start=start, page_end=end
                ),
            )
        )
        if repeated:
            chunks[-1]["metadata"]["overlap_chars"] = repeated
            chunks[-1]["metadata"]["overlap_from"] = chunks[-2]["chunk_id"]
        repeated = 0
        last = buffer[-1][1]
        buffer.clear()
        if carry and overlap:
            # Repeat the final whole sentence where possible. Never cut through a word.
            tail = _SENTENCE.split(last)[-1]
            if len(tail) > overlap:
                tail = tail[-overlap:].partition(" ")[2]
            if tail:
                buffer.append((end, tail))
                repeated = len(tail)

    pending_table = ""
    for i, block in enumerate(blocks):
        page = block["source_page_idx"] + 1
        if page < 1 or page < previous_page:
            raise ValueError("non-monotonic OCR page map")
        if previous_page >= 1 and page > previous_page + 1:
            flush()
            heading = []
        previous_page = page
        label, text = (
            block["label"],
            strip_image_paths_for_text_chunk(block["markdown"]).strip(),
        )
        if label in _IGNORE:
            continue
        if label == "image":
            image = next(image_iter, None)
            if image is None:
                raise ValueError("missing normalized image for OCR block")
            meta = image["metadata"]
            meta.update(page_start=page, page_end=page)
            meta["image_context"] = "title-section"
            image["heading_path"] = list(heading)
            if i in captions:
                caption, figure, pos, count, source_page = captions[i]
                image["text"] = caption
                meta.update(
                    caption=caption, figure_number=figure, caption_page=source_page + 1
                )
                if figure:
                    meta.update(
                        image_run_id=f"{document_id}:p{page}:fig{figure}",
                        image_run_position=pos,
                        image_run_count=count,
                    )
            else:
                image["text"] = " ".join(
                    c["markdown"]
                    for c in blocks[max(i - 1, 0) : i + 2]
                    if c["source_page_idx"] == block["source_page_idx"]
                    and c["label"] == "text"
                    and "@" not in c["markdown"]
                    and not _FIGURE.match(c["markdown"].strip())
                )[:600]
            continue
        if not text:
            continue
        if label in ("title", "sub_title"):
            if buffer and (
                sum(len(t) for _, t in buffer) >= target // 3 or page != buffer[-1][0]
            ):
                flush()
            title = block["text"]
            match = re.match(r"^(\d+(?:\.\d+)*)\.?\s+", title)
            depth = match[1].count(".") + 1 if match else block.get("text_level", 1)
            heading = heading[: depth - 1] + [title]
        if (
            label == "table_caption"
            and i + 1 < len(blocks)
            and blocks[i + 1]["label"] == "table"
            and blocks[i + 1]["source_page_idx"] == block["source_page_idx"]
        ):
            pending_table = text + "\n"
            continue
        if label == "table":
            flush()
            if len(pending_table) > target // 2:
                for part in _pieces(pending_table, target):
                    buffer.append((page, part))
                    flush()
                pending_table = ""
            for part in _table_parts(text, target - len(pending_table)):
                buffer.append((page, pending_table + part))
                flush()
            pending_table = ""
            continue
        for part in _pieces(text, target):
            used = sum(len(t) + 2 for _, t in buffer)
            if buffer and (used >= target or used + len(part) > limit):
                flush(
                    carry=label not in ("title", "sub_title")
                    and used > overlap
                    and not buffer[-1][1].startswith("#")
                    and not buffer[-1][1].startswith("|")
                )
            buffer.append((page, part))
    flush()
    if next(image_iter, None) is not None:
        raise ValueError("extra normalized image without OCR block")
    chunks.extend(image_chunks)
    for i, chunk in enumerate(chunks):
        if paper_title:
            chunk["metadata"]["title"] = paper_title
        chunk["chunk_index"] = i + 1
        chunk["prev_chunk_id"] = chunks[i - 1]["chunk_id"] if i else None
        chunk["next_chunk_id"] = (
            chunks[i + 1]["chunk_id"] if i + 1 < len(chunks) else None
        )
    return chunks
