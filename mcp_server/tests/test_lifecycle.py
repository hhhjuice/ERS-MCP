import asyncio
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import threading
from typing import Literal

import pytest
from jsonschema import validate

from ers_mcp.gateway import BenchmarkGateway
from rs_tool_contracts.paths import project_root


def assert_failure(gateway, result, name, code):
    tool = next(tool for tool in gateway.tools() if tool.name == name)
    validate(result.structured_content, tool.output_schema)
    assert result.is_error
    assert result.structured_content["error"]["code"] == code
    version = tool.output_schema["properties"]["tool_version"]
    assert result.structured_content["tool_version"] == version.get("const", version.get("default"))
    assert result.structured_content["status"] == ("cancelled" if code == "CANCELLED" else "error")
    assert result.structured_content["result"] is None


def registry(tmp_path, *, extra_tool=False):
    value = json.loads((project_root() / "tools/registry.json").read_text())
    value["tools"] = []
    for runtime_id in ("fixture_a", "fixture_b"):
        directory = tmp_path / "tools" / runtime_id
        directory.mkdir(parents=True)
        shutil.copyfile(Path(__file__).with_name("fake_backend.py"), directory / "fake_backend.py")
        (directory / ".venv").symlink_to(project_root() / "mcp_server/.venv", target_is_directory=True)
        value["runtimes"][runtime_id] = {"kind": "mcp", "directory": f"tools/{runtime_id}", "module": "fake_backend"}
        value["tools"].append({"tool_id": runtime_id + "_probe", "method_id": runtime_id,
                              "runtime_id": runtime_id, "category": "algorithm",
                              "physical_types": ["optical_rgb"]})
    if extra_tool:
        (tmp_path / "tools/fixture_a/extra_tool").touch()
        value["tools"].append({**value["tools"][0], "tool_id": "fixture_a_aux"})
    return value


@pytest.mark.parametrize(("runtime_ids", "message"), [
    ([], "empty"),
    (["fixture_a", "fixture_a"], "duplicate"),
    (["missing"], "missing"),
    (["basic_shared"], "basic_shared"),
    ([True], "string"),
    ("fixture_a", "list"),
    ({"fixture_a": True}, "list"),
])
def test_invalid_selection_is_rejected_before_start(tmp_path, runtime_ids, message):
    with pytest.raises(ValueError, match=message):
        BenchmarkGateway(repo=tmp_path, registry=registry(tmp_path), runtime_ids=runtime_ids)


def test_only_selected_runtime_must_be_installed(tmp_path):
    async def check():
        value = registry(tmp_path)
        value["runtimes"]["fixture_b"]["directory"] = "tools/missing"
        gateway = BenchmarkGateway(repo=tmp_path, registry=value, runtime_ids=["fixture_a"])
        try:
            await gateway.start()
            assert [tool.name for tool in gateway.tools()] == ["fixture_a_probe"]
            assert not (await gateway.call("fixture_a_probe", {})).is_error
        finally:
            await gateway.close()
    asyncio.run(check())


def test_selected_startup_failure_reports_runtime_and_reason(tmp_path):
    async def check():
        value = registry(tmp_path)
        value["runtimes"]["fixture_b"]["directory"] = "tools/missing"
        gateway = BenchmarkGateway(repo=tmp_path, registry=value)
        try:
            with pytest.raises(RuntimeError, match=r"BACKEND_START_FAILED: fixture_b.*missing") as error:
                await gateway.start()
            assert error.value.__cause__ is not None
            assert not gateway.tools()
            assert all(backend.task.done() for backend in gateway.backends.values())
        finally:
            await gateway.close()
    asyncio.run(check())


def test_close_during_startup_prevents_pending_workers_from_starting(tmp_path):
    async def check():
        gateway = BenchmarkGateway(repo=tmp_path, registry=registry(tmp_path))
        starting = asyncio.create_task(gateway.start())
        try:
            # Let start schedule the runtime tasks while keeping close ahead of them.
            await asyncio.sleep(0)
            async with asyncio.timeout(5):
                await gateway.close()
                with pytest.raises(RuntimeError, match="stopped"):
                    await starting
            assert not gateway.tools()
            assert all(backend.task.done() for backend in gateway.backends.values())
        finally:
            await gateway.close()
    asyncio.run(check())


def test_duplicate_backend_tool_names_fail_startup(tmp_path):
    async def check():
        gateway = BenchmarkGateway(repo=tmp_path, registry=registry(tmp_path))
        (tmp_path / "tools/fixture_a/mode").write_text("duplicate")
        try:
            with pytest.raises(RuntimeError, match=r"BACKEND_START_FAILED: fixture_a.*duplicate.*fixture_a_probe"):
                await gateway.start()
        finally:
            await gateway.close()
    asyncio.run(check())


def test_discovery_uses_registry_order(tmp_path):
    async def check():
        gateway = BenchmarkGateway(repo=tmp_path, registry=registry(tmp_path, extra_tool=True))
        try:
            await gateway.start()
            assert [tool.name for tool in gateway.tools()] == ["fixture_a_probe", "fixture_b_probe", "fixture_a_aux"]
        finally:
            await gateway.close()
    asyncio.run(check())


def test_reconnect_accepts_reordered_paginated_definitions(tmp_path):
    async def check():
        gateway = BenchmarkGateway(repo=tmp_path, registry=registry(tmp_path, extra_tool=True))
        fixture = tmp_path / "tools/fixture_a"
        (fixture / "paged_tools").touch()
        try:
            await gateway.start()
            original_tools = gateway.tools()
            assert_failure(gateway, await gateway.call("fixture_a_probe", {"action": "crash"}),
                           "fixture_a_probe", "BACKEND_DISCONNECTED")
            (fixture / "mode").write_text("reorder")
            recovered = await gateway.call("fixture_a_aux", {})
            assert not recovered.is_error
            assert recovered.structured_content["result"]["count"] == 1
            assert gateway.tools() == original_tools
        finally:
            await gateway.close()
    asyncio.run(check())


@pytest.mark.parametrize(("mode", "reason"), [
    ("drift", "changed its tool contract"),
    ("duplicate", "duplicate tool name"),
    ("repeat_cursor", "repeated tools/list cursor"),
])
def test_reconnect_rejects_invalid_later_page(tmp_path, caplog, mode, reason):
    async def check():
        gateway = BenchmarkGateway(repo=tmp_path, registry=registry(tmp_path, extra_tool=True))
        fixture = tmp_path / "tools/fixture_a"
        (fixture / "paged_tools").touch()
        try:
            await gateway.start()
            original_tools = gateway.tools()
            assert_failure(gateway, await gateway.call("fixture_a_probe", {"action": "crash"}),
                           "fixture_a_probe", "BACKEND_DISCONNECTED")
            (fixture / "mode").write_text(mode)
            assert_failure(gateway, await gateway.call("fixture_a_probe", {}),
                           "fixture_a_probe", "BACKEND_START_FAILED")
            assert gateway.tools() == original_tools
            assert any("fixture_a" in record.message and reason in record.message for record in caplog.records)
        finally:
            await gateway.close()
    asyncio.run(check())


def test_shutdown_completes_call_reconnecting_and_rejects_queued_calls(tmp_path):
    async def check():
        gateway = BenchmarkGateway(repo=tmp_path, registry=registry(tmp_path))
        fixture = tmp_path / "tools/fixture_a"
        pending = []
        try:
            await gateway.start()
            assert_failure(gateway, await gateway.call("fixture_a_probe", {"action": "crash"}),
                           "fixture_a_probe", "BACKEND_DISCONNECTED")
            (fixture / "mode").write_text("wait")
            pending.append(asyncio.create_task(gateway.call("fixture_a_probe", {})))
            connecting = fixture / "connecting"

            async def reconnecting_pid():
                while not connecting.exists() or not (pid := connecting.read_text()):
                    await asyncio.sleep(.01)
                return int(pid)

            pid = await asyncio.wait_for(reconnecting_pid(), 5)
            pending.append(asyncio.create_task(gateway.call("fixture_a_probe", {})))
            await asyncio.sleep(0)
            await asyncio.wait_for(gateway.close(), 5)
            reconnecting, queued = await asyncio.wait_for(asyncio.gather(*pending), 1)
            assert_failure(gateway, reconnecting, "fixture_a_probe", "CANCELLED")
            assert_failure(gateway, queued, "fixture_a_probe", "BACKEND_STOPPED")
            after_close = await asyncio.wait_for(gateway.call("fixture_a_probe", {}), 1)
            assert_failure(gateway, after_close, "fixture_a_probe", "BACKEND_STOPPED")
            with pytest.raises(ProcessLookupError):
                os.kill(pid, 0)
        finally:
            (fixture / "release").touch()
            await gateway.close()
            for call in pending:
                call.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
    asyncio.run(check())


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
    from ers_mcp import backend as implementation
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

        async def list_tools(self, *, cursor=None):
            return SimpleNamespace(tools=[tool], next_cursor=None)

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


def local_registry():
    value = json.loads((project_root() / "tools/registry.json").read_text())
    # Production uses the managed shared backend.
    value["runtimes"]["basic_shared"] = {"kind": "in_process", "directory": "tools/BasicOperations"}
    value["tools"] = [{"tool_id": "fixture_read_" + name, "method_id": "method_" + name,
                       "runtime_id": "basic_shared", "category": "basic", "module": "fake_basic", "operation": name.upper()}
                      for name in ("one", "two")]
    return value


def test_basic_operations_share_the_unified_gateway():
    async def check():
        gateway = BenchmarkGateway(registry=local_registry())
        try:
            await gateway.start()
            assert not gateway.backends
            for name in ("one", "two"):
                result = await gateway.call("fixture_read_" + name, {})
                assert result.structured_content["result"]["pid"] == os.getpid()
        finally:
            await gateway.close()
    asyncio.run(check())


def test_shutdown_cancels_active_local_tool_and_rejects_later_calls(monkeypatch):
    import fake_basic
    from rs_tool_contracts.models import Envelope

    class Response(Envelope[fake_basic.Result]):
        tool_version: Literal["8.4.2"] = "8.4.2"

    started, notified = threading.Event(), threading.Event()

    def handler(request, assets, run_id, cancel):
        started.set()
        if cancel.wait(5):
            notified.set()
        return Response(tool_id="fixture_read_one", run_id=run_id, result=fake_basic.Result(pid=os.getpid()))

    monkeypatch.setattr(fake_basic, "ONE", replace(fake_basic.ONE, handler=handler, response=Response))

    async def check():
        gateway = BenchmarkGateway(registry=local_registry())
        await gateway.start()
        active = asyncio.create_task(gateway.call("fixture_read_one", {}))
        try:
            assert await asyncio.to_thread(started.wait, 5)
            await gateway.close()
            assert await asyncio.to_thread(notified.wait, 1)
            assert_failure(gateway, await asyncio.wait_for(active, 1), "fixture_read_one", "CANCELLED")
            assert_failure(gateway, await gateway.call("fixture_read_one", {}), "fixture_read_one", "BACKEND_STOPPED")
        finally:
            active.cancel()
            await asyncio.gather(active, return_exceptions=True)
            await gateway.close()
    asyncio.run(check())


def test_invalid_input_policy_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="input policy"):
        BenchmarkGateway(repo=tmp_path, registry=registry(tmp_path), input_policy="invalid")


def test_in_process_confined_policy_rejects_absolute_and_allows_relative_inputs(tmp_path, monkeypatch):
    import fake_basic
    from pydantic import BaseModel
    from rs_tool_contracts.models import Envelope

    class PathRequest(BaseModel):
        path: str

    class PathResult(BaseModel):
        resolved: str

    class PathResponse(Envelope[PathResult]):
        tool_id: Literal["fixture_read_one"] = "fixture_read_one"

    def handler(request, assets, run_id, cancel):
        resolved = assets.resolve_input(request.path, must_exist=True)
        return PathResponse(run_id=run_id, result=PathResult(resolved=str(resolved)))

    data = tmp_path / "data"
    outputs = tmp_path / "outputs"
    external = tmp_path / "external"
    (data / "sub").mkdir(parents=True)
    outputs.mkdir()
    external.mkdir()
    inside = data / "sub/in.tif"
    outside = external / "outside.tif"
    inside.write_bytes(b"in")
    outside.write_bytes(b"out")

    monkeypatch.setenv("ERS_DATA_ROOT", str(data))
    monkeypatch.setenv("ERS_OUTPUT_ROOT", str(outputs))
    monkeypatch.delenv("ERS_INPUT_POLICY", raising=False)
    monkeypatch.setattr(
        fake_basic,
        "ONE",
        replace(fake_basic.ONE, request=PathRequest, response=PathResponse, handler=handler),
    )

    async def check():
        gateway = BenchmarkGateway(registry=local_registry(), input_policy="confined")
        await gateway.start()
        try:
            for blocked in (str(outside), str(inside)):
                rejected = await gateway.call("fixture_read_one", {"path": blocked})
                assert_failure(gateway, rejected, "fixture_read_one", "INVALID_INPUT")
            for allowed in ("data/sub/in.tif", "sub/in.tif"):
                accepted = await gateway.call("fixture_read_one", {"path": allowed})
                assert not accepted.is_error, accepted.content
                assert accepted.structured_content["result"]["resolved"] == str(inside.resolve())
        finally:
            await gateway.close()
    asyncio.run(check())


def test_in_process_confined_policy_does_not_fallback_when_asset_config_fails(tmp_path, monkeypatch):
    import fake_basic
    from pydantic import BaseModel
    from rs_tool_contracts.models import Envelope
    from rs_tool_contracts.paths import AssetPaths

    class PathRequest(BaseModel):
        path: str

    class PathResult(BaseModel):
        resolved: str

    class PathResponse(Envelope[PathResult]):
        tool_id: Literal["fixture_read_one"] = "fixture_read_one"

    def handler(request, assets, run_id, cancel):
        resolved = assets.resolve_input(request.path, must_exist=True)
        return PathResponse(run_id=run_id, result=PathResult(resolved=str(resolved)))

    data = tmp_path / "data"
    outputs = tmp_path / "outputs"
    external = tmp_path / "external"
    data.mkdir()
    outputs.mkdir()
    external.mkdir()
    outside = external / "outside.tif"
    outside.write_bytes(b"out")

    monkeypatch.setenv("ERS_DATA_ROOT", str(data))
    monkeypatch.setenv("ERS_OUTPUT_ROOT", str(outputs))
    monkeypatch.delenv("ERS_INPUT_POLICY", raising=False)
    monkeypatch.setattr(
        fake_basic,
        "ONE",
        replace(fake_basic.ONE, request=PathRequest, response=PathResponse, handler=handler),
    )

    async def check():
        gateway = BenchmarkGateway(registry=local_registry(), input_policy="confined")
        await gateway.start()
        try:
            # 1) Broken ERS_CONFIG must fail with CONFIGURATION_ERROR without retrying unconfined.
            observed_policies = []
            real_from_env = AssetPaths.from_environment.__func__

            def spy_from_env(cls, *, allow_absolute_inputs=None):
                observed_policies.append(allow_absolute_inputs)
                return real_from_env(cls, allow_absolute_inputs=allow_absolute_inputs)

            monkeypatch.setenv("ERS_CONFIG", str(tmp_path / "missing-roots.toml"))
            monkeypatch.setattr(AssetPaths, "from_environment", classmethod(spy_from_env))
            failed = await gateway.call("fixture_read_one", {"path": str(outside)})
            assert_failure(gateway, failed, "fixture_read_one", "CONFIGURATION_ERROR")
            assert observed_policies == [False]

            # 2) A failure scoped to confined loading must return CONFIGURATION_ERROR, never unconfined access.
            monkeypatch.delenv("ERS_CONFIG", raising=False)

            def fail_confined_only(cls, *, allow_absolute_inputs=None):
                if allow_absolute_inputs is False:
                    raise OSError("Simulated confined root load failure")
                return real_from_env(cls, allow_absolute_inputs=allow_absolute_inputs)

            monkeypatch.setattr(AssetPaths, "from_environment", classmethod(fail_confined_only))
            blocked = await gateway.call("fixture_read_one", {"path": str(outside)})
            assert_failure(gateway, blocked, "fixture_read_one", "CONFIGURATION_ERROR")
        finally:
            await gateway.close()
    asyncio.run(check())
