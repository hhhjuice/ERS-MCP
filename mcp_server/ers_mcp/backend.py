"""Each backend Client context is entered and exited by its owning worker task."""
import asyncio
from dataclasses import dataclass
import json
import logging
import os

import anyio
from mcp import Client, StdioServerParameters
from rs_tool_contracts.execution import new_run_id
from rs_tool_contracts.models import Envelope, ErrorInfo
from rs_tool_contracts.protocol import render


logger = logging.getLogger(__name__)


def error_reason(error):
    if isinstance(error, BaseExceptionGroup):
        return ", ".join(error_reason(cause) for cause in error.exceptions)
    return str(error) or type(error).__name__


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
    def __init__(self, runtime_id, config, repo, expected_names, timeout=600, *, input_policy=None):
        if not config.module:
            raise ValueError("The backend module is missing from the registry")
        self.runtime_id, self.directory = runtime_id, repo / config.directory
        self.module, self.expected = config.module, set(expected_names)
        self.repo, self.timeout = repo, timeout
        self.input_policy = input_policy
        self.queue = asyncio.Queue()
        self.ready = asyncio.get_running_loop().create_future()
        self.task = None
        self.current = None
        self.stop_scope = None
        self.stopping = False
        self.tools = {}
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
        if self.stopping:
            return self.failure(item, "BACKEND_STOPPED", "Gateway is stopping.")
        self.queue.put_nowait(item)
        try:
            return await item.future
        except asyncio.CancelledError:
            item.cancelled.set()
            raise

    def finish(self, item, result):
        if not item.future.done():
            item.future.set_result(result)

    async def _list_tools(self, client):
        tools = []
        seen_cursors = set()
        cursor = None
        while True:
            page = await client.list_tools(cursor=cursor)
            tools.extend(page.tools)
            cursor = page.next_cursor
            if cursor is None:
                return tools
            if cursor in seen_cursors:
                raise ValueError(f"Backend returned a repeated tools/list cursor {cursor!r}")
            seen_cursors.add(cursor)

    def _check_tools(self, listed_tools):
        tools = {}
        for tool in listed_tools:
            if tool.name in tools:
                raise ValueError(f"Backend published duplicate tool name {tool.name!r}")
            tools[tool.name] = tool
        if tools.keys() != self.expected:
            missing = sorted(self.expected - tools.keys())
            unexpected = sorted(tools.keys() - self.expected)
            raise ValueError(f"Backend tool set differs from the registry (missing {missing}, unexpected {unexpected})")
        if self.tools:
            if self._definitions(self.tools) != self._definitions(tools):
                raise ValueError("Backend changed its tool contract; restart the gateway")
        else:
            self.failure_contracts = {name: FailureContract.from_tool(tool) for name, tool in tools.items()}
            self.tools = tools

    @staticmethod
    def _definitions(tools):
        # Compare wire values by name, preserving distinctions such as true and 1 in JSON Schema.
        return {name: json.dumps(tool.model_dump(mode="json", by_alias=True, exclude_unset=True), sort_keys=True)
                for name, tool in tools.items()}

    async def _execute(self, client, item):
        if self.stopping:
            return self.failure(item, "CANCELLED", "Gateway stopped during the backend request.")
        return await client.call_tool(item.name, item.arguments, read_timeout_seconds=self.timeout + 5)

    async def _session(self, first=None):
        env = dict(os.environ, ERS_ROOT=str(self.repo), ERS_RUNTIME_ID=self.runtime_id,
                   PYTHONPATH="", PYTHONDONTWRITEBYTECODE="1")
        if self.input_policy is not None:
            env["ERS_INPUT_POLICY"] = self.input_policy
        params = StdioServerParameters(command=str(self.directory / ".venv/bin/python"),
                                      args=["-B", "-u", "-m", self.module], cwd=str(self.directory), env=env)
        async with Client(params, read_timeout_seconds=max(30, self.timeout)) as client:
            listed = await self._list_tools(client)
            if self.stopping:
                return
            self._check_tools(listed)
            self.starts += 1
            if not self.ready.done():
                self.ready.set_result(None)
            item = first
            while not self.stopping:
                if item is None:
                    item = await self.queue.get()
                if item.future.cancelled() or item.cancelled.is_set():
                    self.current = None
                    item = None
                    continue
                self.current = item
                call = asyncio.create_task(self._execute(client, item))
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
                    with anyio.CancelScope(shield=True):
                        await asyncio.gather(call, cancelled, return_exceptions=True)
                self.current = None
                item = None

    async def _worker(self):
        try:
            with anyio.CancelScope() as self.stop_scope:
                while not self.stopping:
                    try:
                        await self._session(self.current)
                    except Exception as error:
                        if self.stopping:
                            return
                        if not self.ready.done():
                            self.ready.set_exception(error)
                            return
                        logger.error("Runtime %s could not reconnect (%s)", self.runtime_id, error_reason(error))
                        if self.current is not None:
                            self.finish(self.current, self.failure(
                                self.current, "BACKEND_START_FAILED", f"Runtime {self.runtime_id} could not restart."))
                    if self.stopping:
                        return
                    self.current = None
                    # Reconnect only for the next explicit call. Track the request
                    # before the handshake so shutdown can complete it as well.
                    while self.current is None:
                        item = await self.queue.get()
                        if not item.future.cancelled():
                            self.current = item
        finally:
            self.stopping = True
            self.stop_scope = None
            if not self.ready.done():
                self.ready.set_exception(RuntimeError("Gateway stopped before the backend was ready"))
            if self.current is not None:
                item = self.current
                self.current = None
                self.finish(item, self.failure(item, "CANCELLED", "Gateway stopped during the backend request."))
            while not self.queue.empty():
                item = self.queue.get_nowait()
                self.finish(item, self.failure(item, "BACKEND_STOPPED", "Gateway is stopping."))

    def stop(self):
        if not self.stopping:
            self.stopping = True
            if self.stop_scope is not None:
                self.stop_scope.cancel()

    async def wait_stopped(self):
        if self.task:
            try:
                await asyncio.wait_for(asyncio.shield(self.task), 15)
            except asyncio.TimeoutError:
                self.task.cancel()
                await asyncio.gather(self.task, return_exceptions=True)
