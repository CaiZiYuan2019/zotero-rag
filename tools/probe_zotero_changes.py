"""Read-only Zotero 10 personal-library change probe. Never enqueue OCR."""

import argparse
import json
from urllib.request import ProxyHandler, build_opener


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--since", required=True, type=int)
    args = parser.parse_args()
    if args.since < 0:
        parser.error("expected a nonnegative version")
    client = build_opener(ProxyHandler({}))
    url = f"http://127.0.0.1:23119/api/users/0/items?since={args.since}&limit=100"
    with client.open(url, timeout=10) as response:
        version = int(response.headers["Last-Modified-Version"])
        rows = json.load(response)
        if version < args.since or not response.headers.get("Zotero-Server-ID"):
            raise SystemExit("Check server identity and rebuild baseline")
        if int(response.headers.get("Total-Results", len(rows))) > len(rows) or (
            'rel="next"' in response.headers.get("Link", "")
        ):
            raise SystemExit("Too many changes for this one-page diagnostic")
    for row in sorted(rows, key=lambda item: item["version"]):
        data = row["data"]
        kind = data["itemType"]
        if data.get("deleted"):
            action = "check-trash"
        elif kind in ("annotation", "note"):
            action = "refresh-commentary"
        elif kind == "attachment" and data.get("contentType") == "application/pdf":
            action = "check-pdf-role-and-hash"
        else:
            action = "refresh-metadata"
        print(row["version"], row["key"], kind, data.get("parentItem", "-"), action)
    print(f"since={args.since} library_version={version} changes={len(rows)} dry_run=true")


if __name__ == "__main__":
    main()
