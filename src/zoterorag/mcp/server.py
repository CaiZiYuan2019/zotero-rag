"""MCP stdio server exposing ZoteroRAG search/retrieval tools.

Run with:

    python -m zoterorag.mcp

The server reads ``config/config.toml`` (or the file pointed to by
``ZOTERORAG_CONFIG``) and opens the configured state database.  It exposes the
same tool functions defined in ``zoterorag.mcp.tools`` through the MCP protocol.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import io
import json
from pathlib import Path
import sys
from typing import Any

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import EmbeddedResource, ImageContent, TextContent, Tool

from .. import __version__
from ..config import AppConfig
from ..db import StateLedger
from ..index.lancedb_vector import warmup_lancedb_connection
from ..runtime import initialize_runtime
from ..inspect_tools import PRESETS, inspect_db, inspect_json
from .tools import (
    McpToolContext,
    default_config_path,
    zotero_rag_check_parent,
    zotero_rag_plan_reading_record,
    zotero_rag_search_reading_records,
    zotero_rag_get_document,
    zotero_rag_list_collections,
    zotero_rag_list_models,
    zotero_rag_metadata_search,
    zotero_rag_search_collection,
    zotero_rag_search_multimodal,
    zotero_rag_search_text,
    zotero_rag_status,
)

SERVER_NAME = "zoterorag"
SERVER_VERSION = __version__

ITEM_KEY = {"type": "string", "pattern": "^[A-Z0-9]{8}$"}
PAGE = {"type": "integer", "minimum": 1, "description": "One-based physical PDF page."}
COORDINATE = {"type": "number", "minimum": 0, "maximum": 1}

EVIDENCE_OPTIONS = {
    "distinct_documents": {
        "type": "boolean", "default": False,
        "description": "Discover papers with one best hit per document before top_k. Then use document_id without this flag to read evidence.",
    },
    "document_id": {
        "type": "string", "minLength": 1,
        "description": "Restrict search to a single document_id before top_k. Use the ID returned by a previous search, not a parent item key.",
    },
    "context_chars": {
        "type": "integer", "minimum": 1024,
        "description": "Optional character limit on the whole JSON response. Returns compact text hits with a shared documents map. For broad evidence use top_k=20 and 40000 for text or 15000 for figures. Omit for full results. Requires image_return='none'.",
    },
    "preview_chars": {
        "type": "integer", "minimum": 80,
        "description": "Optional text limit per hit in compact mode. Read truncated evidence via zotero_rag_get_document with document_id and chunk_id.",
    },
}

# JSON Schema for each exposed tool.  Keep these in sync with the signatures in
# ``zoterorag.mcp.tools``.
TOOL_SCHEMAS: dict[str, dict[str, Any]] = {
    "zotero_rag_check_parent": {
        "type": "object", "additionalProperties": False, "required": ["parent_key"],
        "properties": {"parent_key": ITEM_KEY},
    },
    "zotero_rag_search_reading_records": {
        "type": "object", "additionalProperties": False,
        "properties": {
            "parent_key": ITEM_KEY, "attachment_key": ITEM_KEY, "page": PAGE,
            "record_key": {**ITEM_KEY, "description": "Expand exactly one note or annotation in full."},
            "query": {"type": "string", "description": "Literal substring in a note, comment or selection."},
            "kind": {"type": "string", "enum": ["note", "annotation"]},
            "origin": {"type": "string", "enum": ["human", "agent", "unknown"]},
            "limit": {"type": "integer", "minimum": 1, "maximum": 100, "default": 20},
            "offset": {"type": "integer", "minimum": 0, "default": 0},
        },
    },
    "zotero_rag_plan_reading_record": {
        "type": "object", "additionalProperties": False, "required": ["parent_key", "text"],
        "properties": {
            "parent_key": ITEM_KEY, "attachment_key": ITEM_KEY, "page": PAGE,
            "text": {"type": "string", "minLength": 1, "description": "Short note or comment. [AI] is added automatically."},
            "selection": {"type": "string", "description": "Unique literal PDF text for highlight or underline."},
            "underline": {"type": "boolean"},
            "note": {"type": "array", "minItems": 2, "maxItems": 2, "items": COORDINATE,
                     "description": "Verified sticky-note point [x,y] normalized from the top left."},
            "rect": {"type": "array", "minItems": 4, "maxItems": 4, "items": COORDINATE,
                     "description": "Verified normalized area [x,y,width,height] from the top left."},
        },
    },
    "zotero_rag_inspect_state": {
        "type": "object", "additionalProperties": False,
        "properties": {"view": {"type": "string", "enum": ["schema", *PRESETS]},
                       "limit": {"type": "integer", "minimum": 1, "maximum": 200}},
    },
    "zotero_rag_inspect_json": {
        "type": "object", "required": ["data"], "additionalProperties": False,
        "properties": {"data": {}, "path": {"type": "string"},
                       "limit": {"type": "integer", "minimum": 1, "maximum": 200}},
    },
    "zotero_rag_status": {
        "type": "object",
        "properties": {
            "check_zotero": {"type": "boolean", "default": False,
                             "description": "Also check the local Desktop API, without reading item content."},
        },
        "required": [],
        "additionalProperties": False,
    },
    "zotero_rag_list_models": {
        "type": "object",
        "properties": {},
        "required": [],
        "additionalProperties": False,
    },
    "zotero_rag_metadata_search": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Search query over Zotero metadata. May be empty when filters are provided.",
            },
            "classification": {
                "type": "string",
                "description": "Optional classification filter.",
            },
            "top_k": {"type": "integer", "default": 10},
            "rerank": {"type": "boolean", "default": False},
            "date_from": {"type": "string", "description": "Inclusive lower date bound (YYYY[-MM[-DD]])."},
            "date_to": {"type": "string", "description": "Inclusive upper date bound (YYYY[-MM[-DD]])."},
            "authors": {"type": "array", "items": {"type": "string"}, "description": "Author name substrings (AND)."},
            "collections": {"type": "array", "items": {"type": "string"}, "description": "Collection keys (exact via association table)."},
            "tags": {"type": "array", "items": {"type": "string"}, "description": "Tag labels (exact, case-insensitive, AND)."},
            "item_type": {"type": "string"},
            "publication_title": {"type": "string"},
            "doi": {"type": "string"},
            "sort_by": {"type": "string", "enum": ["score", "bm25", "date", "date_added", "title"], "default": "score"},
            "sort_order": {"type": "string", "enum": ["asc", "desc"], "default": "desc"},
            "match_mode": {"type": "string", "enum": ["all", "any"], "default": "all"},
        },
        "required": [],
        "additionalProperties": False,
    },
    "zotero_rag_list_collections": {
        "type": "object",
        "properties": {
            "tree": {"type": "boolean", "default": False, "description": "Return a nested tree instead of a flat list."},
        },
        "required": [],
        "additionalProperties": False,
    },
    "zotero_rag_search_collection": {
        "type": "object",
        "properties": {
            "collection_key": {"type": "string"},
            "query": {"type": "string", "description": "Optional query; empty lists the partition."},
            "include_children": {"type": "boolean", "default": False},
            "top_k": {"type": "integer", "default": 10},
            "sort_by": {"type": "string", "enum": ["score", "bm25", "date", "date_added", "title"], "default": "score"},
            "sort_order": {"type": "string", "enum": ["asc", "desc"], "default": "desc"},
        },
        "required": ["collection_key"],
        "additionalProperties": False,
    },
    "zotero_rag_search_text": {
        "type": "object",
        "properties": {
            **EVIDENCE_OPTIONS,
            "query": {"type": "string", "description": "Search query."},
            "profile_name": {
                "type": "string",
                "description": "Optional vector profile name.",
            },
            "top_k": {"type": "integer", "default": 10},
            "include_duplicate_sources": {"type": "boolean", "default": False},
            "include_metadata": {
                "type": "boolean",
                "default": False,
                "description": "Whether to search Zotero attachment/item metadata. Prefer zotero_rag_metadata_search when only metadata is needed.",
            },
            "include_fulltext": {
                "type": "boolean",
                "default": False,
                "description": "Whether to search normalized Markdown chunk text without embeddings.",
            },
            "include_vector": {
                "type": "boolean",
                "default": True,
                "description": "Whether to search the text vector index. Enabled by default.",
            },
            "rerank": {"type": "boolean", "default": False},
        },
        "required": ["query"],
        "additionalProperties": False,
    },
    "zotero_rag_search_multimodal": {
        "type": "object",
        "properties": {
            **EVIDENCE_OPTIONS,
            "query_text": {"type": "string", "description": "Text query."},
            "include_duplicate_sources": {"type": "boolean", "default": False},
            "query_image": {
                "type": "object",
                "description": "Optional query image descriptor with type='file_path' or 'base64'.",
                "properties": {
                    "type": {"type": "string", "enum": ["file_path", "base64"]},
                    "value": {"type": "string"},
                    "mime_type": {"type": "string"},
                },
                "required": ["type", "value"],
                "additionalProperties": False,
            },
            "profile_name": {
                "type": "string",
                "description": "Optional vector profile name.",
            },
            "top_k": {"type": "integer", "default": 10},
            "consumer": {
                "type": "string",
                "enum": ["llm_text", "llm_multimodal"],
                "default": "llm_text",
            },
            "image_return": {
                "type": "string",
                "enum": ["file_ref", "base64", "none"],
                "default": "none",
            },
            "max_images": {"type": "integer", "default": 5},
            "max_image_bytes": {"type": "integer", "default": 262144},
            "rerank": {"type": "boolean", "default": False},
        },
        "required": ["query_text"],
        "additionalProperties": False,
    },
    "zotero_rag_get_document": {
        "type": "object",
        "properties": {
            "document_id": {"type": "string"},
            "chunk_id": {"type": "string", "description": "Read exactly this hit in the document, including its neighbor IDs."},
            "include_chunks": {"type": "boolean", "default": True},
            "chunk_type": {"type": "string"},
            "limit": {"type": "integer", "default": 20},
            "consumer": {
                "type": "string",
                "enum": ["llm_text", "llm_multimodal"],
                "default": "llm_text",
            },
        },
        "required": ["document_id"],
        "additionalProperties": False,
    },
}

TOOL_DESCRIPTIONS: dict[str, str] = {
    "zotero_rag_check_parent": "Read-only. Compare a live Zotero parent and PDFs with SQLite and the RAG scan. Never scans, writes, or ingests.",
    "zotero_rag_search_reading_records": "Use only when explicitly asked for notes or annotations. Reads a local snapshot. Reading records are personal commentary, never paper evidence. Use parent_item_key from a result as parent_key.",
    "zotero_rag_plan_reading_record": "Dry run only. Plan a new [AI] child note, or an explicitly requested annotation on a verified PDF. Do not guess coordinates. Never creates or updates anything.",
    "zotero_rag_inspect_state": "Inspect the local ledger via a fixed read-only view.",
    "zotero_rag_inspect_json": "Inspect supplied JSON at a dotted path, including numeric list indices.",
    "zotero_rag_status": "Return RAG status and ingest progress. Only set check_zotero for live Desktop operations. Cached searches do not need Zotero running.",
    "zotero_rag_list_models": "List available embedding model profiles.",
    "zotero_rag_metadata_search": "Search Zotero metadata only (no fulltext or vectors). Supports author/date/collection/tag/DOI/journal filters and sort_by including bm25.",
    "zotero_rag_list_collections": "List Zotero collections synced into the ledger (flat list or nested tree).",
    "zotero_rag_search_collection": "Search or list attachments within a Zotero collection (optionally including child collections).",
    "zotero_rag_search_text": "Search the text vector index by default. Enable include_metadata only when Zotero bibliographic metadata is required (prefer zotero_rag_metadata_search for metadata-only queries). Enable include_fulltext only when normalized chunk text without embeddings is required. Safe for plain-text LLMs.",
    "zotero_rag_search_multimodal": "Multimodal vector search. Use consumer='llm_multimodal' and image_return='file_ref' or 'base64' to receive images.",
    "zotero_rag_get_document": "Retrieve a single document with optional chunks.",
}

TOOL_FUNCTIONS: dict[str, Any] = {
    "zotero_rag_check_parent": zotero_rag_check_parent,
    "zotero_rag_search_reading_records": zotero_rag_search_reading_records,
    "zotero_rag_plan_reading_record": zotero_rag_plan_reading_record,
    "zotero_rag_inspect_state": lambda context, view="schema", limit=20: inspect_db(
        context.config.paths.state_db, view, limit),
    "zotero_rag_inspect_json": lambda context, data, path="", limit=20: inspect_json(data, path, limit),
    "zotero_rag_status": zotero_rag_status,
    "zotero_rag_list_models": zotero_rag_list_models,
    "zotero_rag_metadata_search": zotero_rag_metadata_search,
    "zotero_rag_list_collections": zotero_rag_list_collections,
    "zotero_rag_search_collection": zotero_rag_search_collection,
    "zotero_rag_search_text": zotero_rag_search_text,
    "zotero_rag_search_multimodal": zotero_rag_search_multimodal,
    "zotero_rag_get_document": zotero_rag_get_document,
}


def _make_tools() -> list[Tool]:
    return [
        Tool(
            name=name,
            description=TOOL_DESCRIPTIONS[name],
            inputSchema=schema,
        )
        for name, schema in TOOL_SCHEMAS.items()
    ]


async def serve(config: AppConfig, ledger: StateLedger, *, config_path: Path | None = None) -> None:
    """Run the MCP stdio server.

    Tool handlers execute in a thread pool because several tools call
    LanceDB/SQLite code that blocks the asyncio event loop. Running them on a
    separate thread prevents the MCP stdio heartbeat from starving and avoids
    deadlocks with LanceDB's internal background event loop.
    """
    server = Server(SERVER_NAME, version=SERVER_VERSION)
    context = McpToolContext(config, ledger, config_path or default_config_path())
    tools = _make_tools()

    # ``config.mcp`` may be absent when the config file does not define an
    # ``[mcp]`` section. Default timeout keeps long searches from hanging the
    # MCP client indefinitely.
    mcp_config = getattr(config, "mcp", None)
    tool_timeout: float = 30.0
    if mcp_config is not None:
        tool_timeout = float(getattr(mcp_config, "tool_timeout", tool_timeout))

    # Warm up LanceDB connections on the main thread before any worker thread
    # can trigger ``lancedb.connect()``. This avoids a deadlock between
    # LanceDB's internal background loop and the asyncio event loop that runs
    # the stdio transport.
    for index in ledger.list_vector_indexes():
        if index.get("backend") == "lancedb":
            try:
                warmup_lancedb_connection(Path(str(index["path"])))
            except Exception as exc:  # pragma: no cover - optional warmup
                print(
                    f"[zoterorag_mcp] WARNING: failed to warm up LanceDB connection for {index.get('profile_name')}: {exc}",
                    file=sys.stderr,
                    flush=True,
                )

    executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="mcp_tool_")

    @server.list_tools()
    async def list_tools() -> list[Tool]:
        return tools

    @server.call_tool()
    async def call_tool(
        name: str, arguments: dict[str, Any]
    ) -> list[TextContent | ImageContent | EmbeddedResource]:
        func = TOOL_FUNCTIONS.get(name)
        if func is None:
            return [
                TextContent(
                    type="text", text=json.dumps({"error": f"unknown tool: {name}"})
                )
            ]
        loop = asyncio.get_running_loop()
        try:
            result = await asyncio.wait_for(
                loop.run_in_executor(executor, partial(func, context, **arguments)),
                timeout=tool_timeout,
            )
            return [
                TextContent(
                    type="text",
                    text=json.dumps(result, ensure_ascii=False, default=str),
                )
            ]
        except asyncio.TimeoutError:
            return [
                TextContent(
                    type="text",
                    text=json.dumps(
                        {
                            "error": "TimeoutError",
                            "message": f"tool {name} timed out after {tool_timeout}s",
                        },
                        ensure_ascii=False,
                    ),
                )
            ]
        except Exception as exc:  # pragma: no cover - keep server alive
            error_payload = {"error": type(exc).__name__, "message": str(exc)}
            return [
                TextContent(
                    type="text", text=json.dumps(error_payload, ensure_ascii=False)
                )
            ]

    try:
        async with stdio_server() as (read_stream, write_stream):
            await server.run(
                read_stream,
                write_stream,
                server.create_initialization_options(
                    notification_options=None,
                    experimental_capabilities={},
                ),
            )
    finally:
        executor.shutdown(wait=False, cancel_futures=True)


def main(config_path: str | None = None) -> None:
    """Entry point for ``python -m zoterorag.mcp``.

    Args:
        config_path: Optional TOML config path. Falls back to ``ZOTERORAG_CONFIG``
            env var, then ``config/config.toml``.
    """
    # Re-encode stdout before any operation so MCP JSON lines are always UTF-8.
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

    path = Path(config_path) if config_path is not None else default_config_path()
    try:
        config, ledger = initialize_runtime(path)
    except Exception as exc:
        print(
            f"[zoterorag_mcp] FATAL: failed to load runtime: {exc}",
            file=sys.stderr,
            flush=True,
        )
        raise
    try:
        asyncio.run(serve(config, ledger, config_path=path))
    except Exception as exc:
        print(
            f"[zoterorag_mcp] FATAL: server crashed: {exc}", file=sys.stderr, flush=True
        )
        raise
    finally:
        ledger.close()


if __name__ == "__main__":
    main()
