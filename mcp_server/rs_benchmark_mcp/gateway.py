"""Each backend Client context is entered and exited by its owning worker task."""
import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass
import json
import os
from pathlib import Path

from mcp import Client, StdioServerParameters
from mcp.server.lowlevel import Server
from mcp.types import ListToolsResult
from rs_tool_contracts.execution import new_run_id
from rs_tool_contracts.models import Envelope, ErrorInfo
from rs_tool_contracts.catalog import Registry
from rs_tool_contracts.paths import project_root
from rs_tool_contracts.protocol import render
from . import catalogs, prompts
from .audit import CallAudit


@dataclass(frozen=True)
class FailureContract:
    schema_version: str
    tool_version: str

    @classmethod
    def from_tool(cls, tool):
        properties = (tool.output_schema or {}).get("properties", {})
        versions = {}
        for name in ("schema_version", "tool_version"):
            field = properties.get(name, {})
            value = field.get("const", field.get("default"))
            if not isinstance(value, str) or not value or (
                    "const" in field and "default" in field and field["const"] != field["default"]):
                raise ValueError(f"Tool {tool.name} must publish a fixed/default {name} for gateway failures")
            versions[name] = value
        identity = properties.get("tool_id", {}).get("const", tool.name)
        if identity != tool.name:
            raise ValueError("Published tool identity differs from its output schema")
        # Fail during startup if the backend uses an incompatible envelope.
        Envelope(**versions, tool_id=tool.name, run_id="contract-check", status="error",
                 error=ErrorInfo(code="CONTRACT_CHECK", message="Contract check", suggestion=""))
        return cls(**versions)


def failure(tool, code, message, retryable=False, *, contract=None, response_format="json"):
    versions = {} if contract is None else {
        "schema_version": contract.schema_version, "tool_version": contract.tool_version}
    return render(Envelope(**versions, tool_id=tool, run_id=new_run_id(),
        status="cancelled" if code == "CANCELLED" else "error",
        error=ErrorInfo(code=code, message=message, retryable=retryable,
                       suggestion="Check runtime installation/configuration, then submit a new call. Calls are never automatically replayed.")), response_format)


@dataclass
class Pending:
    name: str
    arguments: dict
    future: asyncio.Future
    cancelled: asyncio.Event


class Backend:
    def __init__(self, runtime_id, config, repo, expected_names, timeout=600):
        directory = Path(config["directory"])
        if directory.is_absolute() or ".." in directory.parts:
            raise ValueError("Runtime directories must be repository-relative")
        self.runtime_id, self.directory = runtime_id, repo / directory
        self.module, self.expected = config["module"], set(expected_names)
        self.repo, self.timeout = repo, timeout
        self.queue = asyncio.Queue()
        self.ready = asyncio.get_running_loop().create_future()
        self.task = None
        self.current = None
        self.stopping = False
        self.tools = []
        self.failure_contracts = {}
        self.starts = 0

    def failure(self, item, code, message, retryable=True):
        return failure(item.name, code, message, retryable,
                       contract=self.failure_contracts[item.name],
                       response_format=item.arguments.get("response_format", "json"))

    async def start(self):
        self.task = asyncio.create_task(self._worker(), name=f"runtime:{self.runtime_id}")
        await self.ready

    async def call(self, name, arguments):
        item = Pending(name, arguments, asyncio.get_running_loop().create_future(), asyncio.Event())
        await self.queue.put(item)
        try:
            return await item.future
        except asyncio.CancelledError:
            item.cancelled.set()
            raise

    def finish(self, item, result):
        if not item.future.done():
            item.future.set_result(result)

    async def _session(self, first=None):
        env = dict(os.environ, RS_BENCHMARK_ROOT=str(self.repo), RS_BENCHMARK_RUNTIME_ID=self.runtime_id,
                   PYTHONPATH="", PYTHONDONTWRITEBYTECODE="1")
        params = StdioServerParameters(command=str(self.directory / ".venv/bin/python"),
                                      args=["-B", "-u", "-m", self.module], cwd=str(self.directory), env=env)
        async with Client(params, read_timeout_seconds=max(30, self.timeout)) as client:
            listed = await client.list_tools()
            if {t.name for t in listed.tools} != self.expected:
                raise RuntimeError(f"Runtime {self.runtime_id} published an unexpected tool set")
            if self.tools and [t.model_dump() for t in self.tools] != [t.model_dump() for t in listed.tools]:
                raise RuntimeError(f"Runtime {self.runtime_id} changed its contract; restart the gateway")
            contracts = {tool.name: FailureContract.from_tool(tool) for tool in listed.tools}
            self.tools = listed.tools
            self.failure_contracts = contracts
            self.starts += 1
            if not self.ready.done():
                self.ready.set_result(None)
            item = first
            while not self.stopping:
                if item is None:
                    item = await self.queue.get()
                if item is None:
                    return
                if item.future.cancelled() or item.cancelled.is_set():
                    item = None
                    continue
                self.current = item
                call = asyncio.create_task(client.call_tool(item.name, item.arguments, read_timeout_seconds=self.timeout + 5))
                cancelled = asyncio.create_task(item.cancelled.wait())
                try:
                    done, _ = await asyncio.wait({call, cancelled}, timeout=self.timeout, return_when=asyncio.FIRST_COMPLETED)
                    if call in done:
                        self.finish(item, call.result())
                    else:
                        code = "CANCELLED" if cancelled in done else "BACKEND_TIMEOUT"
                        self.finish(item, self.failure(item, code, "Backend call cancelled or exceeded its configured time limit."))
                        return  # Closing this session stops any computation left in a worker thread.
                except Exception:
                    self.finish(item, self.failure(item, "BACKEND_DISCONNECTED", f"Runtime {self.runtime_id} disconnected; execution state may be incomplete."))
                    return
                finally:
                    call.cancel()
                    cancelled.cancel()
                    await asyncio.gather(call, cancelled, return_exceptions=True)
                    self.current = None
                item = None

    async def _worker(self):
        first = None
        try:
            while not self.stopping:
                try:
                    await self._session(first)
                except Exception as error:
                    if not self.ready.done():
                        self.ready.set_exception(RuntimeError(f"BACKEND_START_FAILED: {self.runtime_id}; check its uv environment and module"))
                        return
                    if first:
                        self.finish(first, self.failure(first, "BACKEND_START_FAILED", f"Runtime {self.runtime_id} could not restart."))
                if self.stopping:
                    return
                first = await self.queue.get()  # Reconnect only for the next explicit call.
                while first is not None and first.future.cancelled():
                    first = await self.queue.get()
                if first is None:
                    return
        finally:
            while not self.queue.empty():
                item = self.queue.get_nowait()
                if item:
                    self.finish(item, self.failure(item, "BACKEND_STOPPED", "Gateway is stopping."))

    async def close(self):
        self.stopping = True
        if self.current:
            self.current.cancelled.set()
        await self.queue.put(None)
        if self.task:
            try:
                await asyncio.wait_for(asyncio.shield(self.task), 15)
            except asyncio.TimeoutError:
                self.task.cancel()
                await asyncio.gather(self.task, return_exceptions=True)


class BenchmarkGateway:
    """One unified publisher hosting every registry runtime as managed backends."""

    def __init__(self, repo=None, registry=None, timeout=600, registry_path=None):
        self.repo = Path(repo or project_root()).resolve()
        selected = registry_path or os.environ.get("RS_BENCHMARK_REGISTRY")
        path = Path(selected) if selected else self.repo / "tools/registry.json"
        self.registry = registry if registry is not None else json.loads(path.read_text())
        Registry.model_validate(self.registry)
        self.timeout = timeout
        self.name = self.registry["servers"]["unified"]["name"]
        self.entries = list(self.registry["tools"])
        names = [t["tool_id"] for t in self.entries]
        if len(set(names)) != len(names):
            raise ValueError("Duplicate tool_id in registry")
        self.backends, self.routes, self.local = {}, {}, {}

    async def start(self):
        for entry in self.entries:
            runtime_id = entry["runtime_id"]
            runtime = self.registry["runtimes"][runtime_id]
            if runtime["kind"] == "in_process":
                if entry["category"] != "basic":
                    raise ValueError("Only basic operations may share the in-process runtime")
                import importlib
                module = importlib.import_module(entry["module"])
                operation = getattr(module, entry.get("operation", "OPERATION"))
                if operation.name != entry["tool_id"]:
                    raise ValueError("Registry name differs from local operation")
                self.local[operation.name] = operation
            else:
                self.routes[entry["tool_id"]] = runtime_id
        tasks = [asyncio.create_task(self._spawn(runtime_id), name=f"spawn:{runtime_id}")
                 for runtime_id in dict.fromkeys(self.routes.values())]
        try:
            await asyncio.gather(*tasks)
        except BaseException:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await self.close()
            raise

    async def _spawn(self, runtime_id):
        expected = [name for name, rid in self.routes.items() if rid == runtime_id]
        backend = Backend(runtime_id, self.registry["runtimes"][runtime_id], self.repo, expected, self.timeout)
        self.backends[runtime_id] = backend
        await backend.start()

    async def close(self):
        await asyncio.gather(*(backend.close() for backend in self.backends.values()))

    def tools(self):
        return [op.tool() for op in self.local.values()] + [tool for b in self.backends.values() for tool in b.tools]

    async def call(self, name, arguments):
        if name in self.local:
            # Basic operations run in their shared environment.
            import anyio
            import threading
            cancellation = threading.Event()
            try:
                response = await anyio.to_thread.run_sync(lambda: self.local[name].execute(arguments, cancel=cancellation), abandon_on_cancel=True)
                return render(response, arguments.get("response_format", "json"))
            finally:
                cancellation.set()
        if name not in self.routes:
            return failure(name, "TOOL_NOT_FOUND", "Tool is not registered in this registry.",
                           response_format=arguments.get("response_format", "json"))
        return await self.backends[self.routes[name]].call(name, arguments)

    def server(self):
        @asynccontextmanager
        async def lifespan(server):
            try:
                await self.start()
                yield self
            finally:
                await self.close()

        async def list_tools(context, params):
            return ListToolsResult(tools=self.tools())

        async def call_tool(context, params):
            return await self.call(params.name, params.arguments or {})

        async def list_prompts(context, params):
            return prompts.list_prompts_result()

        async def get_prompt(context, params):
            return prompts.get_prompt_result(params.name, self.repo)

        async def list_resources(context, params):
            return catalogs.list_resources_result(self.repo)

        async def read_resource(context, params):
            return catalogs.read_resource_result(str(params.uri), self.repo)

        server = Server(self.name, version="4.0.0", lifespan=lifespan,
                        instructions=prompts.instructions(self.repo),
                        on_list_tools=list_tools, on_call_tool=call_tool,
                        on_list_prompts=list_prompts, on_get_prompt=get_prompt,
                        on_list_resources=list_resources, on_read_resource=read_resource)
        audit = CallAudit.from_environment(self.name)
        if audit is not None:
            server.middleware.insert(0, audit)
        return server
