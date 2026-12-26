"""Trim a saved ZoteroRAG search response locally, retaining IDs for follow-up."""

import argparse
import json
from pathlib import Path
import sys

from zoterorag.mcp.compact import compact_evidence


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, help="UTF-8 JSON from search-fulltext or search-vector")
    parser.add_argument("--context-chars", type=int, default=12000)
    parser.add_argument("--preview-chars", type=int)
    parser.add_argument("--top-k", type=int, default=20)
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be positive")
    try:
        data = json.loads(args.file.read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict) or not isinstance(data.get("results"), list) or "documents" in data:
            raise ValueError("Expected a full CLI search response with a results array")
        if data.get("error"):
            raise ValueError("The original search failed. Inspect its error before continuing.")
        result = compact_evidence(
            data["results"], data.get("warnings", []), hints=data.get("reading_hints"),
            context_chars=args.context_chars, preview_chars=args.preview_chars, top_k=args.top_k,
        )
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        parser.error(str(exc))
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
