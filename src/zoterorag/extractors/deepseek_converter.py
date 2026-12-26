"""Convert DeepSeek layout markers, HTML tables and PDF crops to MinerU artifacts.

Adapted from reference/deepseek_ocr_rich.py. API indices refer to the uploaded
PDF; the page map records the corresponding indices in the original PDF.
"""

from __future__ import annotations

from html.parser import HTMLParser
import json
from pathlib import Path
import re
import unicodedata

from ..normalize.markdown import MARKDOWN_IMAGE_RE

# A damaged box must not consume the text up to the next valid block.
REF = re.compile(r"<｜ref｜>([^<>]+)<｜/ref｜>\s*<｜box｜>\s*\[\[([^<>\[\]]+)\]\]\s*<｜/box｜>")
_LAYOUT_MARKER = re.compile(r"<｜/?(?:ref|box)｜>")


def _table_grid(rows: list[list[tuple[str, int, int]]]) -> list[list[str]] | None:
    """Place each OCR cell in its HTML column before splitting the Markdown."""
    # Carry the group label into every spanned row, including rows that may
    # end up in a different chunk. Reserve extra colspan slots without
    # inventing additional measurements. Keep ambiguous HTML intact.
    occupied: dict[int, tuple[int, str]] = {}
    grid = []
    width = 0
    for index, row in enumerate(rows):
        occupied = {i: cell for i, cell in occupied.items() if cell[0] > index}
        column = 0
        for text, height, span in row:
            while column in occupied:
                column += 1
            if not height or not span or column + span > 1024:
                return None
            for offset in range(span):
                if column + offset in occupied:
                    return None
                occupied[column + offset] = (index + height, text if offset == 0 else "")
            column += span
        width = max(width, max(occupied, default=-1) + 1)
        if width * len(rows) > 250_000:
            return None
        grid.append([occupied[i][1] if i in occupied else "" for i in range(width)])
    for row in grid:
        row.extend([""] * (width - len(row)))
    return grid


def html_table_to_md(fragment: str) -> str:
    class P(HTMLParser):
        def __init__(self):
            super().__init__()
            self.rows, self.row, self.cell, self.in_cell = [], [], [], False
            self.preamble = []
            self.height = self.width = 1

        def handle_starttag(self, tag, attrs):
            if tag == "tr":
                self.row = []
            elif tag in ("td", "th"):
                self.in_cell, self.cell = True, []
                values = dict(attrs)

                def span(name):
                    raw = (values.get(name, "1") or "").strip()
                    return int(raw) if re.fullmatch(r"[1-9][0-9]{0,2}", raw) else 0

                self.height, self.width = span("rowspan"), span("colspan")
            elif tag == "br" and self.in_cell:
                self.cell.append(" ")

        def handle_endtag(self, tag):
            if tag in ("td", "th") and self.in_cell:
                text = " ".join("".join(self.cell).splitlines()).strip()
                self.row.append((text, self.height, self.width))
                self.in_cell = False
            elif tag == "tr":
                # Even a row occupied entirely by earlier rowspans advances
                # the row index. Dropping it shifts cells in the next row.
                self.rows.append(self.row)
                self.row = []

        def handle_data(self, data):
            if self.in_cell:
                self.cell.append(data)
            else:
                self.preamble.append(data)

    p = P()
    p.feed(fragment)
    p.close()
    if p.row:
        p.rows.append(p.row)
    if not any(p.rows):
        return fragment
    rows = _table_grid(p.rows)
    if not rows:
        return fragment
    width = len(rows[0])
    # A grouped two-row header must preserve the model names in every split.
    header = p.rows[0]
    if (
        len(rows) >= 3
        and any(h == 2 for _, h, _ in header)
        and any(w > 1 for _, _, w in header)
        and all(h in (1, 2) for _, h, _ in header)
        and sum(w for _, _, w in header) == width
        and sum(w for _, h, w in header if h == 1) == len(p.rows[1])
        and all(h == w == 1 for _, h, w in p.rows[1])
    ):
        children = iter(text for text, _, _ in p.rows[1])
        rows[:2] = [[
            name if height == 2 else f"{name} / {next(children)}"
            for name, height, span in header for _ in range(span)
        ]]

    def esc(cell):
        return cell.replace("|", "\\|")

    lines = []
    preamble = " ".join("".join(p.preamble).split())
    if preamble:
        lines.append(f"*{preamble}*\n")
    lines += [
        "| " + " | ".join(esc(c) for c in rows[0]) + " |",
        "| " + " | ".join("---" for _ in range(width)) + " |",
    ]
    lines += ["| " + " | ".join(esc(c) for c in r) + " |" for r in rows[1:]]
    return "\n".join(lines)


def strip_tags(s: str) -> str:
    s = re.sub(r"</?center>", "", s, flags=re.I)
    s = re.sub(r"<br\s*/?>", "\n", s, flags=re.I)
    return s.strip()


def _verified_text(pdf_page, content: str) -> bool:
    """A damaged text coordinate can be discarded if the page confirms its entire text."""
    def normalized(value: str) -> str:
        # Only join words split at a line break. Keep case, signs, ranges,
        # exponents and word boundaries, which can change a scientific claim.
        value = unicodedata.normalize("NFC", value)
        value = re.sub(r"(?<=[^\W\d_])[-‐\u00ad][ \t]*\r?\n[ \t]*(?=[^\W\d_])", "", value)
        return " ".join(re.sub(r"[‐‑‒–]", "-", value).split())

    needle = normalized(content)
    if pdf_page is None or not needle:
        return False
    text = normalized(pdf_page.get_text())
    start = text.find(needle)
    if start < 0 or text.find(needle, start + 1) >= 0:
        return False
    before, after = text[:start], text[start + len(needle):]
    if (needle[0].isalnum() and before and before[-1].isalnum()) or (
        needle[-1].isalnum() and after and after[0].isalnum()
    ):
        return False
    if needle[0].isdigit() and re.search(r"(?:[+±−-]\s*|[.,])$", before):
        return False
    if needle[-1].isdigit() and re.match(r"(?:[.,]\d|\s*[-−]\s*\d)", after):
        return False
    return True


def parse_page(text: str, *, pdf_page=None):
    matches = list(REF.finditer(text))
    prefix = text[: matches[0].start()] if matches else text
    if _LAYOUT_MARKER.search(prefix):
        raise ValueError("Unparsed DeepSeek layout marker")
    if prefix.strip():
        yield "text", None, prefix.strip()
    for i, match in enumerate(matches):
        label = match[1].strip().lower()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        content = text[match.end() : end].strip()
        if not label or _LAYOUT_MARKER.search(content):
            raise ValueError("Unparsed DeepSeek layout marker")
        coords = match[2].split(",")
        try:
            box = [float(value) for value in coords]
        except ValueError:
            if label == "text" and len(coords) == 4 and _verified_text(pdf_page, content):
                yield "verified_text_no_box", None, content
                continue
            raise ValueError("Invalid DeepSeek OCR layout box") from None
        # Some multi-panel charts contain zero-area placeholder images.
        # Keep an auditable marker instead of invalidating the whole upload.
        if (label == "image" and len(box) == 4 and 0 <= box[0] <= box[2] <= 1000
                and 0 <= box[1] <= box[3] <= 1000 and (box[0] == box[2] or box[1] == box[3])):
            yield "empty_image_box", box, content
            continue
        if len(box) != 4 or not (0 <= box[0] < box[2] <= 1000 and 0 <= box[1] < box[3] <= 1000):
            raise ValueError("Invalid DeepSeek OCR layout box")
        yield label, box, content


def _document_text(content: str, image_targets: set[str]) -> str:
    # The normalizer treats all image references as local file paths. Only the
    # converter can create a legitimate image reference from an OCR response.
    content = MARKDOWN_IMAGE_RE.sub(lambda m: m[0] if m[2] in image_targets else m[1][2:-2], content)
    return re.sub(r"<img\b[^>]*(?:>|$)", "", content, flags=re.IGNORECASE)


def _native_caption(pdf_page, doi: str) -> str | None:
    """Recover a dropped caption only for an unambiguous numbered figure DOI."""
    match = re.fullmatch(r"(?:doi:\s*|https?://doi\.org/)?10\.\d+/\S+\.g(\d+)", doi, re.I)
    if not match:
        return None
    number = match[1].lstrip('0') or '0'
    prefix = re.compile(rf"^Fig(?:ure)?\.?\s*0*{number}[.:|]\s+", re.I)
    hits = [b[4] for b in pdf_page.get_text('blocks') if b[6] == 0 and prefix.match(b[4].strip())]
    return ' '.join(hits[0].split()) if len(hits) == 1 else None


def convert_pages(pages: list[dict], doc, source_indices: list[int], out_dir: Path, dpi: int) -> None:
    """Write full.md, crops, and page-local MinerU content blocks in reading order."""
    import fitz

    images = out_dir / "images"
    images.mkdir(parents=True, exist_ok=True)
    markdown = []
    blocks = []
    image_targets: set[str] = set()
    for page in pages:
        idx = page["index"]
        original_idx = source_indices[idx]
        number = original_idx + 1
        figure = 0
        awaiting_caption = False
        for label, box, content in parse_page(page["text"], pdf_page=doc[idx]):
            verified_no_box = label == "verified_text_no_box" and box is None
            if verified_no_box:
                label = "text"
            content = _document_text(strip_tags(content), set())
            if label == 'image':
                awaiting_caption = True
            elif label == 'image_caption':
                awaiting_caption = False
            elif awaiting_caption and label == 'text':
                native = _native_caption(doc[idx], content)
                if native:
                    native = _document_text(native, set())
                    paragraph = f"*{native}*"
                    blocks.append(dict(page_idx=idx, source_page_idx=original_idx, type='text',
                                       label='image_caption', text=native, markdown=paragraph,
                                       source='pdf_text_layer'))
                    markdown.append(paragraph)
                awaiting_caption = False
            block = {"page_idx": idx, "source_page_idx": original_idx, "type": "text", "label": label}
            if verified_no_box:
                block["source"] = "pdf_verified_text_no_bbox"
            if box is not None:
                block["bbox"] = box
            if label == "image":
                figure += 1
                name = f"page_{number:03d}_img_{figure}.png"
                # Crop on the displayed page, including its PDF rotation.
                pdf_page = doc[idx]
                rect = pdf_page.rect
                clip = fitz.Rect(
                    box[0] * rect.width / 1000,
                    box[1] * rect.height / 1000,
                    box[2] * rect.width / 1000,
                    box[3] * rect.height / 1000,
                )
                pdf_page.get_pixmap(dpi=dpi, clip=clip, alpha=False).save(images / name)
                target = f"images/{name}"
                image_targets.add(target)
                block.update(type="image", img_path=target)
                paragraph = f"![page {number} figure {figure}]({target})"
            elif label in {"title", "sub_title"}:
                level = 1 if label == "title" else 2
                block.update(text=content.lstrip("# "), text_level=level)
                paragraph = content if content.startswith("#") else f"{'#' * level} {content}"
            elif label == "table":
                block.update(type="table", table_body=content)
                paragraph = html_table_to_md(content)
            elif label == "equation":
                block.update(type="equation", text=content)
                paragraph = content
            else:
                block["text"] = content
                paragraph = f"*{content}*" if label == "image_caption" and content else content
            paragraph = _document_text(paragraph, image_targets)
            block["markdown"] = paragraph
            markdown.append(paragraph)
            blocks.append(block)
    (out_dir / "deepseek_content_list.json").write_text(
        json.dumps(blocks, ensure_ascii=False), encoding="utf-8"
    )
    text = _document_text("\n\n".join(markdown), image_targets)
    (out_dir / "full.md").write_text(text + "\n", encoding="utf-8", newline="\n")
