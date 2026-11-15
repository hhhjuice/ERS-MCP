"""Managed backend returning typed JSON and preview asset references."""
import threading

import anyio
from mcp.server.lowlevel import Server
from mcp.types import ListToolsResult
from rs_tool_contracts.paths import AssetPaths
from rs_tool_contracts.protocol import render, run_stdio

from .api import OPERATIONS, OPERATIONS_BY_NAME


def render_response(response, arguments, assets):
    return render(response)


def server():
    async def list_tools(context, params):
        return ListToolsResult(tools=[operation.tool() for operation in OPERATIONS])

    async def call_tool(context, params):
        operation = OPERATIONS_BY_NAME[params.name]
        arguments = params.arguments or {}
        cancellation = threading.Event()
        try:
            assets = AssetPaths.from_environment()
        except Exception:
            # Operation.execute owns the typed configuration-error contract.
            return render(operation.execute(arguments), arguments.get("response_format", "json"))
        try:
            response = await anyio.to_thread.run_sync(
                lambda: operation.execute(arguments, assets=assets, cancel=cancellation), abandon_on_cancel=True)
            return render_response(response, arguments, assets)
        finally:
            cancellation.set()

    return Server("rs_basic_backend", version="4.0.0", on_list_tools=list_tools, on_call_tool=call_tool)


if __name__ == "__main__":
    run_stdio(server())
