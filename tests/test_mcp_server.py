"""Exercise the registered MCP tools over their normal stdio transport."""

from __future__ import annotations

from datetime import timedelta
import json
from pathlib import Path
import sys

import pytest

from zoterorag import __version__

mcp = pytest.importorskip("mcp")

pytestmark = pytest.mark.anyio


@pytest.fixture(scope="module")
def anyio_backend():
    return "asyncio"


@pytest.fixture(scope="module", params=["module", "cli"])
async def server(request, anyio_backend, tmp_path_factory):
    root = tmp_path_factory.mktemp("mcp-project")
    (root / "pyproject.toml").touch()
    config = root / "config" / "config.toml"
    config.parent.mkdir()
    config.write_text(
        '[paths]\nzotero_db="zotero.sqlite"\nzotero_storage="storage"\n'
        + "".join(
            f'\n[[embedding_profiles]]\nname="{mode}"\nmodality="{mode}"\n'
            'provider="dashscope"\nmodel="qwen3-vl-embedding"\ndimension=256\n'
            f'default_for_{mode}=true\nbackend="sqlite-local"\n'
            for mode in ("text", "multimodal")
        ),
        encoding="utf-8",
    )
    # A present env file without credentials distinguishes key loading from a missing file.
    (root / ".env").touch()
    env = {"PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
    if request.param == "module":
        args = ["-m", "zoterorag.mcp"]
        env["ZOTERORAG_CONFIG"] = str(config)
    else:
        args = ["-m", "zoterorag", "--config", str(config), "mcp"]
    params = mcp.StdioServerParameters(
        command=sys.executable,
        args=args,
        cwd=str(tmp_path_factory.mktemp("mcp-client")),
        env=env,
    )
    async with mcp.stdio_client(params) as (reader, writer):
        async with mcp.ClientSession(reader, writer, read_timeout_seconds=timedelta(seconds=20)) as client:
            initialized = await client.initialize()
            yield client, initialized


async def test_mcp_initialize(server):
    _, initialized = server
    assert initialized.serverInfo.name == "zoterorag"
    assert initialized.serverInfo.version == __version__


async def test_cli_leaves_runtime_ownership_to_stdio_server(monkeypatch):
    from zoterorag.cli import main

    started = []
    monkeypatch.setattr("zoterorag.mcp.server.main", lambda config_path: started.append(config_path))
    assert main(["--config", "not-opened-by-cli.toml", "mcp"]) == 0
    assert started == ["not-opened-by-cli.toml"]


async def test_mcp_list_tools(server):
    client, _ = server
    response = await client.list_tools()
    assert {tool.name for tool in response.tools} == {
        "zotero_rag_check_parent",
        "zotero_rag_search_reading_records",
        "zotero_rag_plan_reading_record",
        "zotero_rag_inspect_state",
        "zotero_rag_inspect_json",
        "zotero_rag_status",
        "zotero_rag_list_models",
        "zotero_rag_list_collections",
        "zotero_rag_search_collection",
        "zotero_rag_metadata_search",
        "zotero_rag_search_text",
        "zotero_rag_search_multimodal",
        "zotero_rag_get_document",
    }


async def test_explicit_reading_and_reject_write_flags(server):
    client, _ = server
    result = await client.call_tool("zotero_rag_search_reading_records", {"parent_key": "PARENT01"})
    assert json.loads(result.content[0].text) == {
        "records": [], "has_more": False, "source": "local_reading_snapshot", "refreshed_at": None,
    }
    result = await client.call_tool("zotero_rag_plan_reading_record", {
        "parent_key": "PARENT01", "text": "no write", "execute": True,
    })
    assert result.isError


async def test_inspection_tools(server):
    client, _ = server
    result = await client.call_tool("zotero_rag_inspect_json", {"data": {"items": [1]}, "path": "items"})
    assert json.loads(result.content[0].text)["length"] == 1
    result = await client.call_tool("zotero_rag_inspect_state", {"view": "duplicates"})
    assert json.loads(result.content[0].text)["rows"] == []


async def test_mcp_call_status_tool(server):
    client, _ = server
    response = await client.call_tool("zotero_rag_status", {})
    assert not response.isError
    payload = json.loads(response.content[0].text)
    assert "library" in payload
    assert "profiles" in payload
    assert isinstance(payload["build"]["text_indexed"], int)


@pytest.mark.parametrize(("mode", "query_arg"), [("text", "query"), ("multimodal", "query_text")])
async def test_mcp_vector_search_missing_key(server, mode, query_arg):
    client, _ = server
    response = await client.call_tool(f"zotero_rag_search_{mode}", {query_arg: "figure"})
    payload = json.loads(response.content[0].text)
    assert payload["results"] == []
    warning, = payload["warnings"]
    assert warning.startswith(f"{mode}_vector_unavailable:")
    assert "DASHSCOPE_API_KEY" in warning


async def test_scoped_evidence_over_stdio(server):
    client, _ = server
    for mode, args in [("text", {"query": "fig", "include_vector": False, "include_fulltext": True}),
                       ("multimodal", {"query_text": "fig"})]:
        response = await client.call_tool(f"zotero_rag_search_{mode}", {
            **args, "document_id": "DOC1", "context_chars": 1024, "preview_chars": 180,
        })
        assert not response.isError and len(response.content[0].text) <= 1024
        assert json.loads(response.content[0].text)["documents"] == {}
    read = await client.call_tool("zotero_rag_get_document", {"document_id": "DOC1", "chunk_id": "id"})
    assert not read.isError and json.loads(read.content[0].text)["document"] is None


async def test_mcp_call_unknown_tool_returns_error(server):
    client, _ = server
    response = await client.call_tool("zotero_rag_nonexistent", {})
    message = response.content[0].text
    assert response.isError or "error" in json.loads(message)
    assert "zotero_rag_nonexistent" in message
