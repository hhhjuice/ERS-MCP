"""Bind gateway routing and HTTP transfer resources to MCP protocol handlers."""
from contextlib import asynccontextmanager
import json
import logging

import anyio
from mcp import MCPError
from mcp.server.lowlevel import Server
from mcp.types import INVALID_PARAMS, ListResourcesResult, ListToolsResult, ReadResourceResult, Resource, TextContent, TextResourceContents
from mcp.types.version import is_version_at_least
from rs_tool_contracts.models import Artifact


logger = logging.getLogger(__name__)

_BASE_INSTRUCTIONS = "Everything Remote Sensing unified MCP tool server (everything-remote-sensing)."
_TRANSFER_RESOURCE = Resource(uri="rs://transfers/http", name="HTTP file transfers", mime_type="application/json",
                              description="Upload address, request format and size limit for remote assets.")


def _read_transfer_resource(transfers):
    descriptor = {
        "upload_url": transfers.upload_url,
        "method": "POST",
        "content_type": "application/octet-stream",
        "filename_parameter": "filename",
        "max_upload_bytes": transfers.max_upload_bytes,
        "usage": "Send raw bytes with a filename query parameter. For a raster with companion files "
                 "(e.g. ENVI .hdr), POST them with their original names to the receipt's companion_upload_url. "
                 "When all uploads finish, pass the returned path to a tool. Download its output resource links.",
    }
    return ReadResourceResult(contents=[TextResourceContents(
        uri=_TRANSFER_RESOURCE.uri, mime_type=_TRANSFER_RESOURCE.mime_type, text=json.dumps(descriptor),
    )])


def _add_artifact_links(result, transfers, protocol_version):
    if result.is_error or not isinstance(result.structured_content, dict):
        return
    for index, item in enumerate(result.structured_content.get("artifacts", [])):
        try:
            link = transfers.artifact_link(Artifact.model_validate(item))
        except (ValueError, OSError):
            # Keep successful numerical results if an individual published file is unavailable.
            logger.warning("Download unavailable for artifacts[%d]", index)
            result.content.append(TextContent(type="text", text=f"Download unavailable for artifacts[{index}]."))
        else:
            if not is_version_at_least(protocol_version, "2025-06-18"):
                # The first Streamable HTTP revision only understands older content blocks.
                link = TextContent(type="text", text=link.model_dump_json(by_alias=True, exclude_none=True))
            result.content.append(link)


def create_server(gateway, *, transfers=None):
    @asynccontextmanager
    async def lifespan(server):
        try:
            await gateway.start()
            yield gateway
        finally:
            await gateway.close()

    async def list_tools(context, params):
        return ListToolsResult(tools=gateway.tools())

    async def call_tool(context, params):
        if not gateway.has_tool(params.name):
            raise MCPError(code=INVALID_PARAMS, message=f"Unknown tool {params.name!r}")
        result = await gateway.call(params.name, params.arguments or {})
        if transfers is not None:
            await anyio.to_thread.run_sync(_add_artifact_links, result, transfers, context.protocol_version)
        return result

    instructions = _BASE_INSTRUCTIONS
    server_kwargs = {
        "title": "Everything Remote Sensing",
        "version": "4.0.0",
        "lifespan": lifespan,
        "on_list_tools": list_tools,
        "on_call_tool": call_tool,
    }
    if transfers is not None:
        instructions += ("\n\n远程文件传输说明位于 rs://transfers/http。上传后将返回的 path 用于工具输入，"
                         "从工具结果的 resource_link 下载完整产物。")

        async def list_resources(context, params):
            return ListResourcesResult(resources=[_TRANSFER_RESOURCE])

        async def read_resource(context, params):
            uri = str(params.uri)
            if uri == _TRANSFER_RESOURCE.uri:
                return _read_transfer_resource(transfers)
            raise MCPError(code=INVALID_PARAMS, message="Resource not found", data={"uri": uri})

        server_kwargs["on_list_resources"] = list_resources
        server_kwargs["on_read_resource"] = read_resource
    server_kwargs["instructions"] = instructions
    return Server(gateway.name, **server_kwargs)
