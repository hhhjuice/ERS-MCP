"""Typed low-level MCP adapter; schemas are generated from the same request models."""

from dataclasses import dataclass
import json
import logging
import threading
from .models import ErrorInfo

import anyio
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server
from mcp.types import CallToolResult, ListToolsResult, TextContent, Tool, ToolAnnotations

from .execution import error_info, new_run_id
from .paths import AssetPaths


@dataclass(frozen=True)
class Operation:
    name: str
    title: str
    description: str
    request: type
    response: type
    handler: object
    read_only: bool = False

    def tool(self):
        return Tool(name=self.name, title=self.title, description=self.description,
                    input_schema=self.request.model_json_schema(), output_schema=self.response.model_json_schema(),
                    annotations=ToolAnnotations(read_only_hint=self.read_only, destructive_hint=False,
                                                idempotent_hint=self.read_only, open_world_hint=False))

    def execute(self, arguments, *, assets=None, allow_absolute_inputs=None, cancel=None):
        run_id = new_run_id()
        try:
            if assets is None:
                assets = AssetPaths.from_environment(allow_absolute_inputs=allow_absolute_inputs)
        except Exception:
            logging.getLogger("rs_tools").exception("Invalid asset root configuration")
            return self.response(run_id=run_id, status="error", error=ErrorInfo(
                code="CONFIGURATION_ERROR", message="Asset-root configuration could not be loaded.",
                suggestion="Check ERS_CONFIG and the configured data/output roots."))
        try:
            request = self.request.model_validate(arguments)
            result = self.handler(request, assets, run_id, cancel)
            return self.response.model_validate(result)
        except Exception as error:
            info = error_info(error, assets)
            return self.response(run_id=run_id, status="cancelled" if info.code == "CANCELLED" else "error", error=info)


def render(response, response_format="json"):
    body = response.model_dump(mode="json")
    text = json.dumps(body, ensure_ascii=False, allow_nan=False)
    return CallToolResult(content=[TextContent(type="text", text=text)], structured_content=body,
                          is_error=response.status != "success")


def method_server(name, operations):
    lookup = {operation.name: operation for operation in operations}

    async def list_tools(context, params):
        return ListToolsResult(tools=[operation.tool() for operation in operations])

    async def call_tool(context, params):
        operation = lookup[params.name]
        cancel = threading.Event()
        try:
            response = await anyio.to_thread.run_sync(
                lambda: operation.execute(params.arguments or {}, cancel=cancel), abandon_on_cancel=True)
            return render(response)
        finally:
            cancel.set()

    return Server(name, version="4.0.0", on_list_tools=list_tools, on_call_tool=call_tool)


def run_stdio(server):
    logging.basicConfig(level=logging.INFO)

    async def run():
        async with stdio_server() as (read, write):
            await server.run(read, write, server.create_initialization_options())
    anyio.run(run)
