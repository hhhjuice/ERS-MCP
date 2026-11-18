"""Test-only subprocess, never included in the production registry."""
from functools import partial
import os
from pathlib import Path
import time
from typing import Literal

from mcp.types import ListToolsResult, PaginatedRequestParams
from pydantic import Field
from rs_tool_contracts.models import ContractModel, Envelope
from rs_tool_contracts.protocol import Operation, method_server, run_stdio

name = os.environ.get("RS_BENCHMARK_RUNTIME_ID", "fixture") + "_probe"
count = 0
version = "7.1.0" if name.startswith("fixture_a") else "9.2.0"


class Request(ContractModel):
    delay: float = Field(default=0, ge=0)
    action: Literal["ok", "crash"] = "ok"
    response_format: Literal["json", "markdown"] = "json"


class Result(ContractModel):
    pid: int
    count: int


class Response(Envelope[Result]):
    tool_version: Literal[version] = version


def handler(tool_name, request, assets, run_id, cancel):
    global count
    count += 1
    if request.action == "crash":
        os._exit(17)
    time.sleep(request.delay)
    return Response(tool_id=tool_name, run_id=run_id, result=Result(pid=os.getpid(), count=count))


if __name__ == "__main__":
    mode_file = Path("mode")
    mode = mode_file.read_text().strip() if mode_file.exists() else ""
    if mode == "wait":
        Path("connecting").write_text(str(os.getpid()))
        while not Path("release").exists():
            time.sleep(.01)

    def operation(tool_name, *, read_only=False):
        return Operation(tool_name, "Fixture", "Test runtime", Request, Response,
                         partial(handler, tool_name), read_only=read_only)

    operations = [operation(name, read_only=mode == "drift")]
    if Path("extra_tool").exists():
        operations.insert(0, operation(name.removesuffix("_probe") + "_aux"))
    if mode == "reorder":
        operations.reverse()
    if mode == "duplicate":
        operations.append(operations[-1])
    server = method_server("fixture", operations)
    if Path("paged_tools").exists():
        async def list_page(context, params):
            index = int(params.cursor) if params.cursor is not None else 0
            next_cursor = str(index + 1) if index + 1 < len(operations) else None
            if mode == "repeat_cursor" and index == 1:
                next_cursor = params.cursor
            return ListToolsResult(tools=[operations[index].tool()], next_cursor=next_cursor)

        server.add_request_handler("tools/list", PaginatedRequestParams, list_page)
    run_stdio(server)
