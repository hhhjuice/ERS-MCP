"""Select and route the tool definitions published by the configured runtimes."""
import asyncio
import importlib
import os
from pathlib import Path
import threading

import anyio
from rs_tool_contracts.catalog import Registry
from rs_tool_contracts.paths import project_root
from rs_tool_contracts.protocol import render

from .backend import Backend, FailureContract, error_reason, failure
from .server import create_server


class BenchmarkGateway:
    """Publish registry tools through the unified MCP server."""

    def __init__(self, repo=None, registry=None, timeout=600, registry_path=None, *, runtime_ids=None, input_policy=None):
        self.repo = Path(repo or project_root()).resolve()
        if input_policy not in {None, "local_absolute", "confined"}:
            raise ValueError(f"Unknown input policy: {input_policy!r}")
        if registry is None:
            selected = registry_path or os.environ.get("ERS_REGISTRY")
            path = Path(selected) if selected else self.repo / "tools/registry.json"
            self.registry = Registry.model_validate_json(path.read_bytes())
        else:
            self.registry = Registry.model_validate(registry)
        self.timeout = timeout
        self.input_policy = input_policy
        self.name = self.registry.servers["unified"].name
        self.entries = self._select_tools(runtime_ids)
        self.backends, self.local, self._tools = {}, {}, {}
        self._closing = False
        self._local_contracts, self._local_calls = {}, {}
        self.routes = {entry.tool_id: entry.runtime_id for entry in self.entries}

    def _select_tools(self, runtime_ids):
        if runtime_ids is None:
            return list(self.registry.tools)
        if not isinstance(runtime_ids, (list, tuple)) or any(not isinstance(rid, str) for rid in runtime_ids):
            raise ValueError("gateway.runtimes must be a list of runtime ID strings")
        if not runtime_ids:
            raise ValueError("gateway.runtimes cannot be empty")
        selected = set(runtime_ids)
        if len(selected) != len(runtime_ids):
            raise ValueError("gateway.runtimes contains duplicate runtime IDs")
        bound = {entry.runtime_id for entry in self.registry.tools}
        for runtime_id in runtime_ids:
            if runtime_id not in self.registry.runtimes:
                raise ValueError(f"Unknown runtime ID {runtime_id!r} in gateway.runtimes")
            if runtime_id not in bound:
                raise ValueError(f"Runtime {runtime_id!r} has no registered tools")
        return [entry for entry in self.registry.tools if entry.runtime_id in selected]

    async def start(self):
        self._closing = False
        self._tools = {}
        entries_by_runtime = {}
        for entry in self.entries:
            entries_by_runtime.setdefault(entry.runtime_id, []).append(entry)
        tasks = [asyncio.create_task(self._start_runtime(runtime_id, entries), name=f"spawn:{runtime_id}")
                 for runtime_id, entries in entries_by_runtime.items()]
        try:
            definitions = {}
            for tools in await asyncio.gather(*tasks):
                definitions.update(tools)
            if self._closing:
                raise RuntimeError("Gateway stopped before publishing its tools")
            self._tools = {entry.tool_id: definitions[entry.tool_id] for entry in self.entries}
        except BaseException:
            with anyio.CancelScope(shield=True):
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                await self.close()
            raise

    async def _start_runtime(self, runtime_id, entries):
        runtime = self.registry.runtimes[runtime_id]
        try:
            if self._closing:
                raise RuntimeError("Gateway stopped before the runtime started")
            if runtime.kind == "in_process":
                tools = {}
                for entry in entries:
                    module = importlib.import_module(entry.module)
                    operation = getattr(module, entry.operation)
                    if operation.name != entry.tool_id:
                        raise ValueError(f"Local operation {operation.name!r} differs from registry tool {entry.tool_id!r}")
                    tool = operation.tool()
                    self._local_contracts[tool.name] = FailureContract.from_tool(tool)
                    self.local[tool.name] = operation
                    tools[tool.name] = tool
                return tools

            backend = Backend(runtime_id, runtime, self.repo, [entry.tool_id for entry in entries], self.timeout,
                              input_policy=self.input_policy)
            self.backends[runtime_id] = backend
            await backend.start()
            return backend.tools
        except Exception as error:
            raise RuntimeError(f"BACKEND_START_FAILED: {runtime_id} ({error_reason(error)})") from error

    async def close(self):
        self._closing = True
        for backend in self.backends.values():
            backend.stop()
        for task, cancellation in self._local_calls.items():
            cancellation.set()
            task.cancel()
        with anyio.CancelScope(shield=True):
            local_tasks = asyncio.gather(*self._local_calls, return_exceptions=True)
            await asyncio.gather(local_tasks, *(backend.wait_stopped() for backend in self.backends.values()))

    def tools(self):
        return list(self._tools.values())

    def has_tool(self, name):
        return name in self._tools

    async def call(self, name, arguments):
        if not self.has_tool(name):
            return failure(name, "TOOL_NOT_FOUND", "Tool is unavailable on this gateway.",
                           response_format=arguments.get("response_format", "json"))
        if name in self.local:
            return await self._call_local(name, arguments)
        return await self.backends[self.routes[name]].call(name, arguments)

    async def _call_local(self, name, arguments):
        response_format = arguments.get("response_format", "json")
        contract = self._local_contracts[name]
        if self._closing:
            return failure(name, "BACKEND_STOPPED", "Gateway is stopping.", True,
                           contract=contract, response_format=response_format)
        operation = self.local[name]
        cancellation = threading.Event()
        allow_absolute_inputs = None if self.input_policy is None else self.input_policy != "confined"
        task = asyncio.create_task(anyio.to_thread.run_sync(
            lambda: operation.execute(arguments, allow_absolute_inputs=allow_absolute_inputs, cancel=cancellation),
            abandon_on_cancel=True,
        ))
        self._local_calls[task] = cancellation
        try:
            return render(await task, response_format)
        except asyncio.CancelledError:
            if not self._closing:
                raise
            return failure(name, "CANCELLED", "Gateway stopped during the local request.", True,
                           contract=contract, response_format=response_format)
        finally:
            cancellation.set()
            self._local_calls.pop(task)

    def server(self):
        return create_server(self)
