"""Bind gateway routing, public resources and prompts to MCP protocol handlers."""
from contextlib import asynccontextmanager
import json

import anyio
from mcp import MCPError
from mcp.server.lowlevel import Server
from mcp.types import INVALID_PARAMS, ListToolsResult, ReadResourceResult, Resource, TextContent, TextResourceContents
from mcp.types.version import is_version_at_least
from rs_tool_contracts.models import Artifact

from . import catalogs, prompts
from .audit import CallAudit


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

    async def list_prompts(context, params):
        return prompts.list_prompts_result()

    async def get_prompt(context, params):
        return prompts.get_prompt_result(params.name, gateway.repo)

    async def list_resources(context, params):
        result = catalogs.list_resources_result(gateway.repo)
        if transfers is not None:
            result.resources.append(_TRANSFER_RESOURCE)
        return result

    async def read_resource(context, params):
        uri = str(params.uri)
        if transfers is not None and uri == _TRANSFER_RESOURCE.uri:
            return _read_transfer_resource(transfers)
        try:
            return catalogs.read_resource_result(uri, gateway.repo)
        except catalogs.UnknownResource as error:
            raise MCPError(code=INVALID_PARAMS, message="Resource not found", data={"uri": uri}) from error

    instructions = prompts.instructions(gateway.repo)
    if transfers is not None:
        instructions += ("\n\n远程文件传输说明位于 rs://transfers/http。上传后将返回的 path 用于工具输入，"
                         "从工具结果的 resource_link 下载完整产物。")
    server = Server(gateway.name, title="Everything Remote Sensing", version="4.0.0", lifespan=lifespan,
                    instructions=instructions,
                    on_list_tools=list_tools, on_call_tool=call_tool,
                    on_list_prompts=list_prompts, on_get_prompt=get_prompt,
                    on_list_resources=list_resources, on_read_resource=read_resource)
    audit = CallAudit.from_environment(gateway.name)
    if audit is not None:
        server.middleware.insert(0, audit)
    return server
