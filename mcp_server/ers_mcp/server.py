"""Bind gateway routing, public resources and prompts to MCP protocol handlers."""
from contextlib import asynccontextmanager

from mcp import MCPError
from mcp.server.lowlevel import Server
from mcp.types import INVALID_PARAMS, ListToolsResult

from . import catalogs, prompts
from .audit import CallAudit


def create_server(gateway):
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
        return await gateway.call(params.name, params.arguments or {})

    async def list_prompts(context, params):
        return prompts.list_prompts_result()

    async def get_prompt(context, params):
        return prompts.get_prompt_result(params.name, gateway.repo)

    async def list_resources(context, params):
        return catalogs.list_resources_result(gateway.repo)

    async def read_resource(context, params):
        return catalogs.read_resource_result(str(params.uri), gateway.repo)

    server = Server(gateway.name, title="Everything Remote Sensing", version="4.0.0", lifespan=lifespan,
                    instructions=prompts.instructions(gateway.repo),
                    on_list_tools=list_tools, on_call_tool=call_tool,
                    on_list_prompts=list_prompts, on_get_prompt=get_prompt,
                    on_list_resources=list_resources, on_read_resource=read_resource)
    audit = CallAudit.from_environment(gateway.name)
    if audit is not None:
        server.middleware.insert(0, audit)
    return server
