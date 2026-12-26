"""Explicit read of one Zotero Desktop personal-library item, independent of OCR."""

from __future__ import annotations

import hashlib
import http.client
import json
import re
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlencode


class SnapshotError(ValueError):
    """The source cannot safely replace a previous reading snapshot."""


class LocalAPIError(SnapshotError):
    """A failed desktop request, distinct from a valid empty snapshot."""

    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(message)


def item_key(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Z0-9]{8}", value):
        raise SnapshotError("Expected an eight-character personal-library Zotero key")
    return value


@dataclass(frozen=True)
class Snapshot:
    parent: dict[str, Any]
    pdfs: dict[str, dict[str, Any]]
    notes: list[dict[str, Any]]
    annotations: list[dict[str, Any]]
    server: str
    version: int
    server_id: str = ""

    @property
    def key(self) -> str:
        return self.parent["key"]


class LocalZotero:
    """Fixed loopback, GET only. HTTPConnection never follows redirects or proxies."""

    def _get(self, path: str, *, probe: bool = False) -> tuple[dict[str, str], Any]:
        conn = http.client.HTTPConnection(
            "127.0.0.1", 23119, timeout=2 if probe else 10
        )
        try:
            conn.request(
                "GET", "/api/users/0/" + path, headers={"Zotero-API-Version": "3"}
            )
            response = conn.getresponse()
            if response.status in (401, 403) or (probe and response.status == 404):
                raise LocalAPIError(
                    "api_unavailable",
                    f"Zotero Local API returned HTTP {response.status}. Check Settings > Advanced > "
                    "Allow other applications on this computer to communicate with Zotero.",
                )
            if response.status != 200:
                raise LocalAPIError(
                    "http_error",
                    f"Zotero Local API returned HTTP {response.status}. Check the parent and API access.",
                )
            headers = {k.lower(): v for k, v in response.getheaders()}
            return headers, None if probe else json.load(response)
        except ConnectionRefusedError as exc:
            raise LocalAPIError(
                "connection_refused",
                "No listener on 127.0.0.1:23119. Start Zotero Desktop and check Local API access.",
            ) from exc
        except TimeoutError as exc:
            raise LocalAPIError(
                "timeout",
                "Zotero Desktop did not respond in time. Wait and check reading status.",
            ) from exc
        except (
            OSError,
            http.client.HTTPException,
            json.JSONDecodeError,
            UnicodeError,
        ) as exc:
            raise LocalAPIError(
                "invalid_response",
                "Cannot read the Local API on 127.0.0.1:23119. Check Zotero Desktop.",
            ) from exc
        finally:
            conn.close()

    def status(
        self, *, check_write: Callable[[str], None] | None = None
    ) -> dict[str, Any]:
        """Probe personal-library access without opening a ledger or parsing item data."""
        result = {"ok": False, "read_ready": False, "write_ready": None}
        try:
            headers, _ = self._get("items?limit=1&format=keys", probe=True)
        except LocalAPIError as exc:
            return {**result, "status": exc.code, "error": str(exc)}
        server_id = headers.get("zotero-server-id")
        if (
            not server_id
            or headers.get("zotero-api-version") != "3"
            or not headers.get("total-results", "").isdecimal()
            or not headers.get("last-modified-version", "").isdecimal()
        ):
            return {
                **result,
                "status": "incompatible_api",
                "error": "Cannot verify the personal-library API v3 and Zotero server identity.",
            }
        result.update(
            read_ready=True, version=headers.get("x-zotero-version"), api_version=3
        )
        if check_write is not None:
            try:
                check_write(server_id)
            except (OSError, ValueError) as exc:
                return {
                    **result,
                    "status": "write_unavailable",
                    "write_ready": False,
                    "error": str(exc),
                }
            result["write_ready"] = True
        return {**result, "ok": True, "status": "ready"}

    def snapshot(self, parent_key: str) -> Snapshot:
        parent_key = item_key(parent_key)
        return self._read(parent_key, set())[parent_key]

    def reading_snapshots(self, cached_parents: set[str]) -> dict[str, Snapshot]:
        """Fetch a stable personal-library listing, including parents that lost a note."""
        return self._read(None, cached_parents)

    def _read(self, parent_key: str | None, cached: set[str]) -> dict[str, Snapshot]:
        server = None
        library_version = None
        library_id = None
        child_counts = {}

        def fetch(path: str, *, collection: bool = False):
            nonlocal server, library_version
            headers, body = self._get(path)
            identity = headers.get("zotero-server-id")
            if not identity or (server is not None and identity != server):
                raise SnapshotError("Missing or inconsistent Zotero server identity")
            server = identity
            # Single-item Last-Modified-Version is the item's own version.
            if collection:
                version = headers.get("last-modified-version", "")
                if not version.isdecimal() or (
                    library_version is not None and int(version) != library_version
                ):
                    raise SnapshotError(
                        "Zotero library changed during refresh. Retry manually."
                    )
                library_version = int(version)
            return headers, body

        def data(row):
            nonlocal library_id
            if not isinstance(row, dict) or not isinstance(row.get("data"), dict):
                raise SnapshotError("Incomplete Zotero response")
            value = row["data"]
            library = row.get("library")
            if (
                not isinstance(library, dict)
                or library.get("type") != "user"
                or library.get("id") is None
                or (library_id is not None and library_id != library["id"])
            ):
                raise SnapshotError("Unexpected Zotero library")
            library_id = library["id"]
            if (
                item_key(row.get("key")) != value.get("key")
                or not value.get("itemType")
                or type(row.get("version")) is not int
                or row["version"] != value.get("version")
                or value.get("deleted")
                or row.get("deleted")
            ):
                raise SnapshotError("Invalid or deleted Zotero object")
            child_counts[value["key"]] = (row.get("meta") or {}).get("numChildren")
            return value

        def pages(path, **params):
            seen = set()
            expected = None
            while True:
                query = urlencode({**params, "limit": 100, "start": len(seen)})
                headers, rows = fetch(f"{path}?{query}", collection=True)
                total = headers.get("total-results", "")
                if (
                    not total.isdecimal()
                    or not isinstance(rows, list)
                    or (expected is not None and int(total) != expected)
                ):
                    raise SnapshotError("Cannot verify Zotero pagination")
                expected = int(total)
                if len(rows) != min(100, expected - len(seen)):
                    raise SnapshotError("Incomplete Zotero page")
                for raw in rows:
                    row = data(raw)
                    if row["key"] in seen:
                        raise SnapshotError("Duplicate key in Zotero pagination")
                    seen.add(row["key"])
                    yield row
                if len(seen) == expected:
                    if 'rel="next"' in headers.get("link", ""):
                        raise SnapshotError("Unexpected next page")
                    return

        if parent_key is None:
            # Local /items?itemKey= also returns descendants on Zotero 10. Read
            # only records and their own parents. Listing every PDF can force
            # expensive file checks even on unrelated attachments.
            def by_key(keys):
                keys = sorted(keys)
                objects = {}
                for i in range(0, len(keys), 10):
                    for obj in pages("items", itemKey=",".join(keys[i : i + 10])):
                        objects[obj["key"]] = obj
                if set(keys) - set(objects):
                    raise SnapshotError(
                        "Missing parent or attachment in Zotero listing"
                    )
                return objects

            notes = defaultdict(list)
            for obj in pages("items", itemType="note"):
                if obj["itemType"] != "note":
                    raise SnapshotError("Unexpected object in note listing")
                if obj.get("parentItem"):
                    notes[item_key(obj["parentItem"])].append(obj)
            native = list(pages("items", itemType="annotation"))
            pdf_index = by_key({item_key(obj.get("parentItem")) for obj in native})
            annotations = defaultdict(list)
            for obj in native:
                pdf = pdf_index[obj["parentItem"]]
                if obj["itemType"] != "annotation" or pdf["itemType"] != "attachment":
                    raise SnapshotError("Unresolved annotation in personal library")
                if pdf.get("contentType") == "application/pdf" and pdf.get(
                    "parentItem"
                ):
                    annotations[item_key(pdf["parentItem"])].append(obj)
            parents = cached | set(notes) | set(annotations)
            items = by_key(parents)
            children = defaultdict(list)
            for obj in items.values():
                owner = obj.get("parentItem")
                if owner in parents and obj["itemType"] in ("note", "attachment"):
                    children[owner].append(obj)
            identity = hashlib.sha256(
                f"{server}/user/{library_id}".encode()
            ).hexdigest()
            snapshots = {}
            for key in sorted(parents):
                parent = items[key]
                if parent["itemType"] in ("attachment", "note", "annotation"):
                    raise SnapshotError(
                        f"Missing bibliographic parent {key}. Previous records retained."
                    )
                if child_counts.get(key) != len(children[key]):
                    children[key] = list(pages(f"items/{key}/children"))
                if child_counts.get(key) != len(children[key]) or any(
                    row.get("parentItem") != key for row in children[key]
                ):
                    raise SnapshotError(f"Incomplete child listing for {key}")
                listed = {
                    obj["key"]: obj
                    for obj in children[key]
                    if obj["itemType"] == "note"
                }
                if listed != {obj["key"]: obj for obj in notes[key]}:
                    raise SnapshotError(f"Child notes changed during refresh of {key}")
                pdfs = {
                    obj["key"]: obj
                    for obj in children[key]
                    if obj["itemType"] == "attachment"
                    and obj.get("contentType") == "application/pdf"
                }
                snapshots[key] = Snapshot(
                    parent,
                    pdfs,
                    notes[key],
                    annotations[key],
                    identity,
                    library_version,
                    server,
                )
            return snapshots

        path = f"items/{parent_key}"
        _, first = fetch(path)
        parent = data(first)
        if (
            parent["key"] != parent_key
            or parent["itemType"] in ("attachment", "annotation", "note")
            or parent.get("parentItem")
        ):
            raise SnapshotError("Use the bibliographic parent key")
        pdfs, notes, annotations = {}, [], []
        children = list(pages(f"{path}/children"))
        if len(children) != (first.get("meta") or {}).get("numChildren"):
            raise SnapshotError("Zotero child count changed or is incomplete")
        for row in children:
            if row.get("parentItem") != parent_key or row["itemType"] not in (
                "note",
                "attachment",
            ):
                raise SnapshotError("Unverified child relationship")
            if row["itemType"] == "note":
                notes.append(row)
            elif row.get("contentType") == "application/pdf":
                pdfs[row["key"]] = row
        # Local attachment /children can be empty even with native annotations.
        # Include version zero. Discard unrelated annotations without persisting them.
        for row in pages("items", itemType="annotation"):
            if row["itemType"] != "annotation":
                raise SnapshotError("Unexpected object in annotation listing")
            if item_key(row.get("parentItem")) in pdfs:
                annotations.append(row)
        _, last = fetch(path)
        if data(last) != parent or first.get("meta") != last.get("meta"):
            raise SnapshotError("Zotero parent changed during refresh")
        identity = hashlib.sha256(f"{server}/user/{library_id}".encode()).hexdigest()
        return {
            parent_key: Snapshot(
                parent, pdfs, notes, annotations, identity, library_version, server
            )
        }
