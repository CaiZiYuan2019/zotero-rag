"""Create-only handoff to an installed zotero-cli. No library writes from the RAG MCP."""

from __future__ import annotations

from html import escape
import json
import math
import os
from pathlib import Path
import sqlite3
import shutil
import subprocess
from typing import Any
import unicodedata

from filelock import FileLock

from ..db import StateLedger
from ..pdf_pages import PDF_LOCK, get_pdf_page_count
from .local_api import LocalZotero, Snapshot, item_key
from .preflight import local_pdf
from .reading import (
    STAGE,
    page_link,
    records,
    replace_snapshot,
    require_snapshot_source,
)
from .roles import file_digest


def _body(text: str) -> str:
    text = text.strip().removeprefix("[AI]").strip()
    if not text or "\0" in text:
        raise ValueError("A short, nonempty comment is required")
    return "[AI] " + text


def _plain(value: str) -> str:
    return " ".join(value.split())


def _selection_key(text: str) -> str:
    # zotero-cli also matches across whitespace, dashes, ligatures and smart
    # quotes. Treat these near-duplicates as ambiguous even for a literal hit.
    text = unicodedata.normalize("NFKC", text).casefold()
    text = text.translate(str.maketrans("‘’“”", "''\"\""))
    return "".join(c for c in text if not c.isspace() and c not in "-‐‑‒–—−\u00ad")


def _unique_selection(path: Path, page: int, selection: str) -> bool:
    import fitz

    with PDF_LOCK, fitz.open(str(path)) as doc:
        target = doc[page - 1]
        words = _plain(target.get_text()).casefold()
        needle = _plain(selection).casefold()
        if not needle or words.count(needle) != 1 or not target.search_for(selection):
            return False
        index = _selection_key(
            target.get_text(
                "text", flags=fitz.TEXTFLAGS_TEXT | fitz.TEXT_INHIBIT_SPACES
            )
        )
        key = _selection_key(selection)
        start = index.find(key)
        return bool(key and start >= 0 and index.find(key, start + 1) == -1)


def _geometry(coords, size):
    if len(coords) != size or not all(
        type(v) in (int, float) and math.isfinite(v) and 0 <= v <= 1 for v in coords
    ):
        raise ValueError("Use normalized PDF page coordinates from the top left")
    if size == 4:
        x, y, w, h = coords
        if not w or not h or x + w > 1 or y + h > 1:
            raise ValueError("Area rectangle extends outside page or is empty")
    return list(coords)


def _matching_keys(snapshot, plan):
    return {
        r["record_key"]
        for r in records(snapshot)
        if (
            r["kind"],
            r["attachment_key"],
            r["page_index"],
            r["annotation_type"],
            _plain(r["body"]),
        )
        == (
            plan["kind"],
            plan.get("attachment_key"),
            (plan["page"] - 1 if plan.get("page") else None),
            plan.get("annotation_type"),
            _plain(plan["text"]),
        )
        and (
            not plan["arguments"].get("text")
            or _plain(r["quote"]) == _plain(plan["arguments"]["text"])
        )
    }


def _verify_position(path: Path, plan, annotation) -> bool:
    """Validate a create response in memory. Store only its physical page."""
    import fitz

    position = annotation.get("annotationPosition")
    if isinstance(position, str):
        position = json.loads(position)
    if not isinstance(position, dict) or position.get("nextPageRects"):
        return False
    args = plan["arguments"]
    if "text" in args:
        return True  # Attachment, page and the unique literal quote were checked.
    boxes = position.get("rects")
    if not isinstance(boxes, list) or len(boxes) != 1:
        return False
    box = boxes[0]
    if (
        not isinstance(box, list)
        or len(box) != 4
        or not all(type(v) in (int, float) and math.isfinite(v) for v in box)
    ):
        return False
    if box[0] >= box[2] or box[1] >= box[3]:
        return False
    with PDF_LOCK, fitz.open(path) as doc:
        page = doc[plan["page"] - 1]
        # Zotero stores PDF user coordinates. CLI input uses the visible page
        # after cropping and rotation. Restore crop offsets on rotated pages.
        transform = page.transformation_matrix
        if page.rotation:
            transform = fitz.Matrix(
                1, 0, 0, -1, -page.cropbox.x0, page.mediabox.y1 - page.cropbox.y0
            )
        shown = fitz.Rect(box) * transform * page.rotation_matrix
        width, height = page.rect.width, page.rect.height
        if "note" in args:
            x, y = args["note"]
            actual = ((shown.x0 + shown.x1) / 2, (shown.y0 + shown.y1) / 2)
            expected = (x * width, y * height)
        else:
            x, y, w, h = args["rect"]
            actual = tuple(shown)
            expected = (x * width, y * height, (x + w) * width, (y + h) * height)
        return all(abs(a - b) <= 0.5 for a, b in zip(actual, expected, strict=True))


def plan_write(
    snapshot: Snapshot,
    storage: Path,
    *,
    text: str,
    attachment_key: str | None = None,
    page: int | None = None,
    selection: str | None = None,
    underline: bool = False,
    note: list[float] | None = None,
    rect: list[float] | None = None,
) -> dict[str, Any]:
    """Default to a new child note. No fallback to another attachment or a guessed point."""
    body = _body(text)
    plan = {"parent_item_key": snapshot.key, "text": body, "dry_run": True}
    if len(body) > 400 or len(body.splitlines()) > 3:
        plan["advice"] = "Prefer one short note with up to three observations."
    if attachment_key is None:
        if any(arg is not None for arg in (page, selection, note, rect)) or underline:
            raise ValueError("Inline annotations require the exact attachment key")
        # Send escaped, plain paragraphs. Markdown and raw HTML in a paper
        # cannot introduce extra links or change the visible [AI] prefix.
        html = "".join(f"<p>{escape(line)}</p>" for line in body.splitlines())
        plan.update(
            kind="note",
            tool="zotero_manage_note",
            arguments={"action": "create", "item_key": snapshot.key, "note_text": html},
        )
    else:
        key = item_key(attachment_key)
        obj = snapshot.pdfs.get(key)
        if not obj or obj.get("parentItem") != snapshot.key:
            raise ValueError("PDF does not belong to this parent")
        path = local_pdf(storage, obj)
        if (
            not path
            or type(page) is not int
            or not 1 <= page <= (get_pdf_page_count(path) or 0)
        ):
            raise ValueError(
                "Provide an available PDF and a valid one-based physical page"
            )
        count = sum(arg is not None for arg in (selection, note, rect))
        if count > 1 or (underline and not selection):
            raise ValueError(
                "Choose one annotation mode. Underline requires selected text."
            )
        plan.update(
            kind="annotation",
            attachment_key=key,
            page=page,
            link=page_link(key, page),
            pdf_sha256=file_digest(path),
        )
        args = {"attachment_key": key, "page": page, "comment": body}
        if selection is not None:
            if not _unique_selection(path, page, selection):
                return {
                    **plan,
                    "status": "suggestion_only",
                    "reason": "selection_not_unique_or_missing",
                }
            args.update(text=selection, underline=underline)
            annotation_type = "underline" if underline else "highlight"
        elif note is not None:
            args.update(note=_geometry(note, 2))
            annotation_type = "note"
        elif rect is not None:
            args.update(rect=_geometry(rect, 4))
            annotation_type = "image"
        else:
            return {**plan, "status": "suggestion_only", "reason": "page_only"}
        plan.update(
            tool="zotero_create_annotation",
            annotation_type=annotation_type,
            arguments=args,
        )
    existing = _matching_keys(snapshot, plan)
    if existing:
        # Same page, type and comment may be two genuine annotations. Leave
        # ambiguity for inspection instead of silently merging or resubmitting.
        plan.pop("arguments")
        plan.pop("tool")
        return {**plan, "status": "check_existing", "record_keys": sorted(existing)}
    return {**plan, "status": "planned"}


def _program(name: str) -> str:
    local = (
        Path.home() / ".local" / "bin" / (name + (".exe" if os.name == "nt" else ""))
    )
    path = str(local) if local.is_file() else shutil.which(name)
    if not path:
        raise ValueError(
            f"Install {name} or use the planned MCP tool in the existing client"
        )
    return path


def _local_env(server_id: str):
    # No hybrid/web credential, no interactive authorization flow, no secrets
    # copied into command-line flags, logs, plans or the RAG database.
    env = dict(
        os.environ,
        ZOTERO_LOCAL="true",
        ZOTERO_LIBRARY_TYPE="user",
        ZOTERO_LIBRARY_ID="0",
        ZOTERO_API_KEY="",
        PYTHONUTF8="1",
        PYTHONIOENCODING="utf-8",
    )
    status = subprocess.run(
        [_program("zotero-mcp"), "authorize-local", "--status"],
        env=env,
        capture_output=True,
        encoding="utf-8",
        timeout=20,
    )
    fields = {
        k.strip(): v.strip()
        for line in status.stdout.splitlines()
        if ":" in line
        for k, v in [line.split(":", 1)]
    }
    if (
        status.returncode
        or not server_id
        or fields.get("Server ID") != server_id
        or not fields.get("Write mode", "").startswith("local ")
        or fields.get("Zotero supports local writes") != "yes"
        or fields.get("Web API credentials") != "not set"
    ):
        raise ValueError("Cannot confirm local-only write access to this Zotero server")
    return env


def check_local_write(server_id: str) -> None:
    """Only inspect the installed CLI and current authorization. Never request access."""
    _program("zotero-cli")
    try:
        _local_env(server_id)
    except subprocess.TimeoutExpired as exc:
        raise ValueError("Local write authorization check timed out") from exc


def _create(plan, env):
    args = plan["arguments"]
    stdin = None
    if plan["kind"] == "note":
        command = ["notes", "create", "--item-key", args["item_key"], "--text", "-"]
        stdin = args["note_text"]
    else:
        command = [
            "ann",
            "create",
            "--attachment-key",
            args["attachment_key"],
            "--page",
            str(args["page"]),
            "--comment",
            args["comment"],
        ]
        if "text" in args:
            command.append("--text=" + args["text"])
            if args.get("underline"):
                command.append("--underline")
        for name in ("note", "rect"):
            if name in args:
                command.extend(["--" + name, ",".join(map(str, args[name]))])
    # Only fresh Local API readback counts as success, even on a CLI timeout.
    try:
        subprocess.run(
            [_program("zotero-cli"), "--json", *command],
            input=stdin,
            env=env,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )
    except subprocess.TimeoutExpired:
        pass


def write_record(
    ledger: StateLedger,
    storage: Path,
    parent_key: str,
    *,
    execute: bool = False,
    client: LocalZotero | None = None,
    **options,
) -> dict[str, Any]:
    client = client or LocalZotero()
    parent_key = item_key(parent_key)
    if not execute:
        return plan_write(client.snapshot(parent_key), storage, **options)
    with FileLock(str(ledger.db_path) + ".reading.lock", timeout=0):
        baseline = ledger.get_checkpoint(parent_key, STAGE)
        before = client.snapshot(parent_key)
        require_snapshot_source(ledger, before)
        if before.key != parent_key or (
            baseline
            and (
                baseline["payload"]["server"] != before.server
                or baseline["payload"]["version"] > before.version
                or set(baseline["payload"]["pdfs"]) - set(before.pdfs)
            )
        ):
            raise ValueError("Zotero source changed since last refresh")
        plan = plan_write(before, storage, **options)
        if plan["status"] != "planned":
            return plan
        env = _local_env(before.server_id)
        if plan["kind"] == "annotation":
            path = local_pdf(storage, before.pdfs[plan["attachment_key"]])
            if path is None or file_digest(path) != plan["pdf_sha256"]:
                raise ValueError("PDF changed before annotation")
        old_keys = {row["record_key"] for row in records(before)}
        _create(plan, env)
        result = {
            "parent_item_key": parent_key,
            "kind": plan["kind"],
            "dry_run": False,
            "status": "unverified",
            "advice": "Check Zotero before retrying. No automatic retry.",
        }
        try:
            after = client.snapshot(parent_key)
            if (
                after.server != before.server
                or after.key != parent_key
                or after.version < before.version
            ):
                return result
            matches = _matching_keys(after, plan) - old_keys
            if len(matches) != 1:
                return result
            key = matches.pop()
            if plan["kind"] == "annotation":
                path = local_pdf(storage, after.pdfs[plan["attachment_key"]])
                annotation = next(obj for obj in after.annotations if obj["key"] == key)
                if (
                    path is None
                    or file_digest(path) != plan["pdf_sha256"]
                    or not _verify_position(path, plan, annotation)
                ):
                    return result
        except (ValueError, OSError, RuntimeError, IndexError, KeyError, StopIteration):
            return result
        result = {
            "parent_item_key": parent_key,
            "kind": plan["kind"],
            "dry_run": False,
            "status": "created",
            "record_key": key,
        }
        if plan["kind"] == "annotation":
            result.update(
                attachment_key=plan["attachment_key"],
                page=plan["page"],
                link=page_link(plan["attachment_key"], plan["page"], key),
            )
        try:
            result["snapshot"] = replace_snapshot(ledger, parent_key, after, baseline)
        except (sqlite3.Error, ValueError):
            result["warning"] = (
                "Created in Zotero. Refresh reading records manually. Do not resubmit."
            )
        return result
