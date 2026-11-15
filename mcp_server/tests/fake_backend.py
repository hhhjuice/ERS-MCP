"""Test-only subprocess, never included in the production registry."""
import os
import time
from typing import Literal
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


def handler(request, assets, run_id, cancel):
    global count
    count += 1
    if request.action == "crash":
        os._exit(17)
    time.sleep(request.delay)
    return Response(tool_id=name, run_id=run_id, result=Result(pid=os.getpid(), count=count))


if __name__ == "__main__":
    run_stdio(method_server("fixture", [Operation(name, "Fixture", "Test runtime", Request, Response, handler)]))
