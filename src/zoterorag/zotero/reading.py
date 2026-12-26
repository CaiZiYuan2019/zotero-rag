"""Manual, per-parent reading snapshots. Deliberately separate from text/figure retrieval."""

from __future__ import annotations

import json
from datetime import datetime
from html.parser import HTMLParser
from typing import Any

from ..db import StateLedger
from ..db.state import utc_now
from .local_api import LocalZotero, Snapshot, SnapshotError, item_key
from .roles import verified_pair

STAGE = "reading_snapshot"
KINDS = ("note", "annotation")
ORIGINS = ("human", "agent", "unknown")


class _NoteText(HTMLParser):
    blocks = {
        "p",
        "div",
        "br",
        "li",
        "tr",
        "td",
        "blockquote",
        "pre",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
    }

    def __init__(self):
        super().__init__()
        self.parts = []
        self.hidden = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self.hidden += 1
        if tag in self.blocks:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in ("script", "style"):
            self.hidden = max(0, self.hidden - 1)
        if tag in self.blocks:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)


def note_text(html: str) -> str:
    parser = _NoteText()
    parser.feed(html)
    parser.close()
    return "\n".join(
        line.strip() for line in "".join(parser.parts).splitlines() if line.strip()
    )


def page_index(position: Any) -> int | None:
    if isinstance(position, str):
        try:
            position = json.loads(position)
        except ValueError:
            return None
    index = position.get("pageIndex") if isinstance(position, dict) else None
    return index if type(index) is int and index >= 0 else None


def records(snapshot: Snapshot) -> list[dict[str, Any]]:
    parent = item_key(snapshot.key)
    seen = {parent, *snapshot.pdfs}
    result = []
    for obj in [*snapshot.notes, *snapshot.annotations]:
        key = item_key(obj.get("key"))
        kind = obj.get("itemType")
        if key in seen or kind not in KINDS or not obj.get("dateModified"):
            raise SnapshotError("Missing or duplicate reading object")
        seen.add(key)
        datetime.fromisoformat(obj["dateModified"])
        attachment, index, annotation_type, quote = None, None, None, ""
        if kind == "note":
            if obj.get("parentItem") != parent or not isinstance(obj.get("note"), str):
                raise SnapshotError("Incomplete child note")
            body = note_text(obj["note"])
        else:
            attachment = item_key(obj.get("parentItem"))
            if (
                attachment not in snapshot.pdfs
                or snapshot.pdfs[attachment].get("parentItem") != parent
            ):
                raise SnapshotError("Unknown annotation attachment")
            index = page_index(obj.get("annotationPosition"))
            annotation_type = obj.get("annotationType")
            body = obj.get("annotationComment") or ""
            quote = obj.get("annotationText") or ""
            if (
                not annotation_type
                or not isinstance(body, str)
                or not isinstance(quote, str)
            ):
                raise SnapshotError("Incomplete PDF annotation")
        result.append(
            {
                "record_key": key,
                "parent_key": parent,
                "kind": kind,
                "attachment_key": attachment,
                "page_index": index,
                "annotation_type": annotation_type,
                # The prefix is a display convention, never permission to edit a note.
                "origin": "agent" if body.lstrip().startswith("[AI]") else "unknown",
                "body": body,
                "quote": quote,
                "modified_at": obj["dateModified"],
            }
        )
    return result


def refresh(
    ledger: StateLedger, parent_key: str, *, client: LocalZotero | None = None
) -> dict[str, Any]:
    parent_key = item_key(parent_key)
    baseline = ledger.get_checkpoint(parent_key, STAGE)
    snapshot = (client or LocalZotero()).snapshot(parent_key)
    return replace_snapshot(ledger, parent_key, snapshot, baseline)


def replace_snapshot(
    ledger: StateLedger,
    parent_key: str,
    snapshot: Snapshot,
    baseline: dict[str, Any] | None,
) -> dict[str, Any]:
    return _replace(ledger, {parent_key: snapshot}, {parent_key: baseline})


def require_snapshot_source(ledger: StateLedger, snapshot: Snapshot) -> None:
    """A newly seen parent must belong to the same personal library, too."""
    if (
        not snapshot.server
        or ledger.conn.execute(
            """SELECT 1 FROM checkpoints WHERE stage=? AND (
            json_extract(payload_json,'$.server') IS NOT ?
            OR json_extract(payload_json,'$.version') > ?
        ) LIMIT 1""",
            (STAGE, snapshot.server, snapshot.version),
        ).fetchone()
    ):
        raise SnapshotError(
            "Zotero library identity or version changed. Verify the source before continuing."
        )


def refresh_all(
    ledger: StateLedger, *, client: LocalZotero | None = None
) -> dict[str, Any]:
    """Manual catch-up for historical readings, without an attachment scan."""
    with ledger.conn as conn:
        cached = {
            r[0]
            for r in conn.execute(
                "SELECT subject_id FROM checkpoints WHERE stage=?", (STAGE,)
            )
        }
        baselines = {key: ledger.get_checkpoint(key, STAGE) for key in cached}
    snapshots = (client or LocalZotero()).reading_snapshots(cached)
    if cached - snapshots.keys():
        raise SnapshotError("Previously recorded parent missing. Snapshots retained.")
    if not snapshots:
        return {"parents": 0, "annotation_count": 0, "note_count": 0, "removed": 0}
    report = _replace(ledger, snapshots, baselines)
    report.pop("parent_item_key", None)
    return {**report, "parents": len(snapshots)}


def _replace(
    ledger: StateLedger, snapshots: dict[str, Snapshot], baselines: dict
) -> dict[str, Any]:
    first = next(iter(snapshots.values()))
    rows = []
    for parent_key, snapshot in snapshots.items():
        if (
            snapshot.key != parent_key
            or snapshot.server != first.server
            or snapshot.version != first.version
        ):
            raise SnapshotError("Inconsistent Zotero snapshots")
        old = (baselines.get(parent_key) or {}).get("payload") or {}
        if old and (
            old["server"] != snapshot.server or snapshot.version < old["version"]
        ):
            raise SnapshotError(
                "Zotero library identity or version changed. Verify the source before replacing data."
            )
        if set(old.get("pdfs", ())) - set(snapshot.pdfs):
            raise SnapshotError(
                f"Previously observed PDF missing for {parent_key}. Verify the attachment. Snapshot retained."
            )
        rows.extend(records(snapshot))
    # StateLedger is in autocommit mode. Explicitly cover the read, replace,
    # and checkpoint with one write transaction, including a multi-parent pull.
    parents_json = json.dumps(list(snapshots))
    with ledger.conn as conn:
        conn.execute("BEGIN IMMEDIATE")
        require_snapshot_source(ledger, first)
        for key in snapshots:
            if baselines.get(key) != ledger.get_checkpoint(key, STAGE):
                raise SnapshotError("Concurrent snapshot refresh. Retry manually.")
        previous = dict(
            conn.execute(
                "SELECT record_key,modified_at FROM reading_records WHERE parent_key IN (SELECT value FROM json_each(?))",
                (parents_json,),
            )
        )
        for row in rows:
            prior = previous.get(row["record_key"])
            if prior and datetime.fromisoformat(
                row["modified_at"]
            ) < datetime.fromisoformat(prior):
                raise SnapshotError("Older reading record received. Snapshot retained.")
        conn.execute(
            "DELETE FROM reading_records WHERE parent_key IN (SELECT value FROM json_each(?))",
            (parents_json,),
        )
        # Never steal an object still in another parent's snapshot.
        conn.executemany(
            """INSERT INTO reading_records(record_key,parent_key,kind,attachment_key,page_index,
                   annotation_type,origin,body,quote,modified_at) VALUES
                   (:record_key,:parent_key,:kind,:attachment_key,:page_index,
                    :annotation_type,:origin,:body,:quote,:modified_at)""",
            rows,
        )
        timestamp = utc_now()
        conn.executemany(
            """INSERT INTO checkpoints(subject_id,stage,status,payload_json,updated_at) VALUES(?,?,'done',?,?)
               ON CONFLICT(subject_id,stage) DO UPDATE SET status='done', payload_json=excluded.payload_json,
               updated_at=excluded.updated_at""",
            [
                (
                    k,
                    STAGE,
                    json.dumps(
                        {
                            "server": s.server,
                            "version": s.version,
                            "pdfs": sorted(s.pdfs),
                            # Unsynced edits can share the same version and second.
                            "revision": (baselines.get(k) or {})
                            .get("payload", {})
                            .get("revision", 0)
                            + 1,
                        }
                    ),
                    timestamp,
                )
                for k, s in snapshots.items()
            ],
        )
    return {
        "parent_item_key": first.key,
        "library_version": first.version,
        "refreshed_at": timestamp,
        "annotation_count": sum(len(s.annotations) for s in snapshots.values()),
        "note_count": sum(len(s.notes) for s in snapshots.values()),
        "removed": len(set(previous) - {r["record_key"] for r in rows}),
    }


def reading_hints(
    ledger: StateLedger, results: list[dict[str, Any]]
) -> dict[str, dict[str, int]]:
    keys = {
        row.get("parent_item_key")
        for row in results
        if row and row.get("parent_item_key")
    }
    if not keys:
        return {}
    with ledger.conn as conn:
        counts = conn.execute(
            """SELECT parent_key, sum(kind='annotation'), sum(kind='note') FROM reading_records
               WHERE parent_key IN (SELECT value FROM json_each(?)) GROUP BY parent_key""",
            (json.dumps(sorted(keys)),),
        ).fetchall()
    return {key: {"annotation_count": a, "note_count": n} for key, a, n in counts}


def with_hints(ledger: StateLedger, response: dict[str, Any]) -> dict[str, Any]:
    hints = reading_hints(
        ledger,
        response.get("results")
        or response.get("documents")
        or [response.get("document")],
    )
    return {**response, "reading_hints": hints} if hints else response


def page_link(attachment: str, page: int, annotation: str | None = None) -> str:
    if type(page) is not int or page < 1:
        raise ValueError("Use a one-based physical page number")
    link = f"zotero://open-pdf/library/items/{item_key(attachment)}?page={page}"
    return f"{link}&annotation={item_key(annotation)}" if annotation else link


def _preview(value: str, query: str, size: int = 180) -> str:
    if len(value) <= size:
        return value
    match = value.lower().find(query.lower()) if query else 0
    start = max(0, min(len(value) - size, match - 55))
    return (
        ("…" if start else "")
        + value[start : start + size]
        + ("…" if start + size < len(value) else "")
    )


def search_records(
    ledger: StateLedger,
    *,
    query: str = "",
    parent_key: str | None = None,
    attachment_key: str | None = None,
    kind: str | None = None,
    origin: str | None = None,
    page: int | None = None,
    record_key: str | None = None,
    limit: int = 20,
    offset: int = 0,
) -> dict[str, Any]:
    """Literal substring search only. Explicit key lookup expands a single record."""
    if (
        not isinstance(query, str)
        or type(limit) is not int
        or not 1 <= limit <= 100
        or type(offset) is not int
        or offset < 0
    ):
        raise ValueError(
            "Expected a string query, limit 1..100, and nonnegative offset"
        )
    if (kind is not None and kind not in KINDS) or (
        origin is not None and origin not in ORIGINS
    ):
        raise ValueError("Unknown reading record kind or origin")
    if page is not None and (type(page) is not int or page < 1):
        raise ValueError("Use one-based pages")
    clauses, args = [], []
    for column, value in (
        ("parent_key", parent_key),
        ("attachment_key", attachment_key),
        ("record_key", record_key),
        ("kind", kind),
        ("origin", origin),
        ("page_index", page - 1 if page else None),
    ):
        if value is not None:
            clauses.append(column + "=?")
            args.append(item_key(value) if column.endswith("_key") else value)
    if query:
        clauses.append(
            "(instr(lower(body),lower(?))>0 OR instr(lower(quote),lower(?))>0)"
        )
        args.extend([query, query])
    where = " AND ".join(clauses) if clauses else "1"
    with ledger.conn as conn:
        rows = conn.execute(
            f"""SELECT * FROM reading_records WHERE {where}
            ORDER BY modified_at DESC, record_key LIMIT ? OFFSET ?""",
            [*args, limit + 1, offset],
        ).fetchall()
        checkpoint = ledger.get_checkpoint(parent_key, STAGE) if parent_key else None
    result, pairs = [], {}
    for row in rows[:limit]:
        record = dict(row)
        parent = record.pop("parent_key")
        record["parent_item_key"] = parent
        index = record.pop("page_index")
        record["page"] = index + 1 if index is not None else None
        attachment = record["attachment_key"]
        if attachment and index is not None:
            record["link"] = page_link(attachment, index + 1, record["record_key"])
            if attachment not in pairs:
                pairs[attachment] = verified_pair(ledger, parent, attachment)
            pair = pairs[attachment]
            if pair and index < pair[1]:
                record["original_link"] = page_link(pair[0], index + 1)
        else:
            target = attachment or record["record_key"]
            record["link"] = f"zotero://select/library/items/{item_key(target)}"
        if not record_key:
            for field in ("body", "quote"):
                preview = _preview(record[field], query)
                if preview != record[field]:
                    record["truncated"] = True
                    record[field] = preview
        result.append(record)
    response = {
        "records": result,
        "has_more": len(rows) > limit,
        "source": "local_reading_snapshot",
    }
    if parent_key:
        response["refreshed_at"] = checkpoint["updated_at"] if checkpoint else None
    return response
