import asyncio
import json
import os
from pathlib import Path
import shutil

import pytest
from jsonschema import validate

from rs_benchmark_mcp.gateway import BenchmarkGateway
from rs_tool_contracts.paths import project_root


def assert_failure(gateway, result, name, code):
    tool = next(tool for tool in gateway.tools() if tool.name == name)
    validate(result.structured_content, tool.output_schema)
    assert result.is_error
    assert result.structured_content["error"]["code"] == code
    assert result.structured_content["tool_version"] == tool.output_schema["properties"]["tool_version"]["const"]
    assert result.structured_content["status"] == ("cancelled" if code == "CANCELLED" else "error")
    assert result.structured_content["result"] is None


def registry(tmp_path):
    value = json.loads((project_root() / "tools/registry.json").read_text())
    value["tools"] = []
    for runtime_id in ("fixture_a", "fixture_b"):
        directory = tmp_path / "tools" / runtime_id
        directory.mkdir(parents=True)
        shutil.copyfile(Path(__file__).with_name("fake_backend.py"), directory / "fake_backend.py")
        (directory / ".venv").symlink_to(project_root() / "mcp_server/.venv", target_is_directory=True)
        value["runtimes"][runtime_id] = {"kind": "mcp", "directory": f"tools/{runtime_id}", "module": "fake_backend"}
        value["tools"].append({"tool_id": runtime_id + "_probe", "method_id": runtime_id,
                              "runtime_id": runtime_id, "category": "analysis",
                              "physical_types": ["optical_rgb"]})
    return value


def test_crash_isolated_reconnect_no_replay_and_shutdown(tmp_path):
    async def check():
        gateway = BenchmarkGateway(repo=tmp_path, registry=registry(tmp_path))
        try:
            await gateway.start()
            first = (await gateway.call("fixture_a_probe", {})).structured_content["result"]
            again = (await gateway.call("fixture_a_probe", {})).structured_content["result"]
            assert first["pid"] == again["pid"] and again["count"] == 2
            other = (await gateway.call("fixture_b_probe", {})).structured_content["result"]
            failed = await gateway.call("fixture_a_probe", {"action": "crash"})
            assert_failure(gateway, failed, "fixture_a_probe", "BACKEND_DISCONNECTED")
            unchanged = (await gateway.call("fixture_b_probe", {})).structured_content["result"]
            assert unchanged["pid"] == other["pid"]
            recovered = (await gateway.call("fixture_a_probe", {})).structured_content["result"]
            assert recovered["pid"] != first["pid"] and recovered["count"] == 1
        finally:
            await gateway.close()
        for pid in (recovered["pid"], other["pid"]):
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                continue
            raise AssertionError("Backend process survived shutdown")
    asyncio.run(check())


def test_queued_cancel_does_not_run_and_active_cancel_restarts(tmp_path):
    async def check():
        gateway = BenchmarkGateway(repo=tmp_path, registry=registry(tmp_path))
        try:
            await gateway.start()
            active = asyncio.create_task(gateway.call("fixture_a_probe", {"delay": 0.2}))
            await asyncio.sleep(.03)
            queued = asyncio.create_task(gateway.call("fixture_a_probe", {}))
            await asyncio.sleep(.03)
            queued.cancel()
            await asyncio.gather(queued, return_exceptions=True)
            before = (await active).structured_content["result"]
            next_result = (await gateway.call("fixture_a_probe", {})).structured_content["result"]
            assert next_result["pid"] == before["pid"] and next_result["count"] == 2
            active = asyncio.create_task(gateway.call("fixture_a_probe", {"delay": 10}))
            await asyncio.sleep(.05)
            active.cancel()
            await asyncio.gather(active, return_exceptions=True)
            after = (await gateway.call("fixture_a_probe", {})).structured_content["result"]
            assert after["pid"] != before["pid"] and after["count"] == 1
        finally:
            await gateway.close()
    asyncio.run(check())


def test_timeout_and_next_call_recover(tmp_path):
    async def check():
        gateway = BenchmarkGateway(repo=tmp_path, registry=registry(tmp_path), timeout=.1)
        try:
            await gateway.start()
            result = await gateway.call("fixture_a_probe", {"delay": 10})
            assert_failure(gateway, result, "fixture_a_probe", "BACKEND_TIMEOUT")
            assert json.loads(result.content[0].text)["error"]["code"] == "BACKEND_TIMEOUT"
            second = await gateway.call("fixture_b_probe", {"delay": 10})
            assert_failure(gateway, second, "fixture_b_probe", "BACKEND_TIMEOUT")
            assert result.structured_content["tool_version"] != second.structured_content["tool_version"]
            result = await gateway.call("fixture_a_probe", {})
            assert not result.is_error and result.structured_content["result"]["count"] == 1
        finally:
            await gateway.close()
    asyncio.run(check())


def test_restart_failure_uses_previous_published_contract(tmp_path, monkeypatch):
    async def check():
        gateway = BenchmarkGateway(repo=tmp_path, registry=registry(tmp_path))
        try:
            await gateway.start()
            crashed = await gateway.call("fixture_a_probe", {"action": "crash"})
            assert_failure(gateway, crashed, "fixture_a_probe", "BACKEND_DISCONNECTED")
            backend = gateway.backends["fixture_a"]

            async def unavailable(first=None):
                raise OSError("Cannot restart")

            monkeypatch.setattr(backend, "_session", unavailable)
            failed = await gateway.call("fixture_a_probe", {})
            assert_failure(gateway, failed, "fixture_a_probe", "BACKEND_START_FAILED")
        finally:
            await gateway.close()
    asyncio.run(check())


def test_shutdown_cancels_active_and_rejects_queued_with_published_versions(tmp_path):
    async def check():
        gateway = BenchmarkGateway(repo=tmp_path, registry=registry(tmp_path))
        await gateway.start()
        try:
            backend = gateway.backends["fixture_a"]
            active = asyncio.create_task(gateway.call("fixture_a_probe", {"delay": 10}))

            async def started():
                while backend.current is None:
                    await asyncio.sleep(.01)

            await asyncio.wait_for(started(), 5)
            queued = asyncio.create_task(gateway.call("fixture_a_probe", {}))
            await asyncio.sleep(.01)
            await gateway.close()
            assert_failure(gateway, await active, "fixture_a_probe", "CANCELLED")
            assert_failure(gateway, await queued, "fixture_a_probe", "BACKEND_STOPPED")
        finally:
            await gateway.close()
    asyncio.run(check())


@pytest.mark.parametrize("missing", ["schema_version", "tool_version"])
def test_missing_error_version_metadata_rejects_backend_start(tmp_path, monkeypatch, missing):
    from types import SimpleNamespace
    from mcp.types import Tool
    from rs_benchmark_mcp import gateway as implementation
    from rs_tool_contracts.models import Envelope

    schema = Envelope.model_json_schema()
    schema["properties"].pop(missing)
    tool = Tool(name="fixture_a_probe", input_schema={"type": "object"}, output_schema=schema)

    class Client:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def list_tools(self):
            return SimpleNamespace(tools=[tool])

    async def check():
        value = registry(tmp_path)
        value["tools"] = value["tools"][:1]
        gateway = BenchmarkGateway(repo=tmp_path, registry=value)
        monkeypatch.setattr(implementation, "Client", Client)
        try:
            with pytest.raises(RuntimeError, match="BACKEND_START_FAILED"):
                await gateway.start()
            assert not gateway.tools()
        finally:
            await gateway.close()
    asyncio.run(check())


def test_basic_operations_share_the_unified_gateway():
    async def check():
        value = json.loads((project_root() / "tools/registry.json").read_text())
        # Exercise the optional in-process mechanism; production uses one
        # managed shared backend, tested with real basic operations separately.
        value["runtimes"]["basic_shared"] = {"kind": "in_process", "directory": "tools/BasicOperations"}
        value["tools"] = [{"tool_id": "fixture_read_" + name, "method_id": "method_" + name,
                           "runtime_id": "basic_shared", "category": "basic", "module": "fake_basic", "operation": name.upper()}
                          for name in ("one", "two")]
        gateway = BenchmarkGateway(registry=value)
        try:
            await gateway.start()
            assert not gateway.backends
            for name in ("one", "two"):
                result = await gateway.call("fixture_read_" + name, {})
                assert result.structured_content["result"]["pid"] == os.getpid()
        finally:
            await gateway.close()
    asyncio.run(check())
