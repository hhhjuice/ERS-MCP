import json
from pathlib import Path

import anyio
import numpy as np
import rasterio
from affine import Affine
from mcp import Client
from mcp.client.stdio import StdioServerParameters

from drnet_tool.runtime import ROOT


def test_real_stdio_discovery_validation_reuse_and_recovery(tmp_path):
    image = tmp_path / "rgb.tif"
    with rasterio.open(image, "w", driver="GTiff", width=64, height=64,
                       count=3, dtype="uint8", crs="EPSG:4326",
                       transform=Affine(.00001, 0, 120, 0, -.00001, 30)) as ds:
        ds.write(np.full((3, 64, 64), 128, dtype="uint8"))

    async def check():
        params = StdioServerParameters(command="bash", args=[str(ROOT / "run.sh")], cwd=str(tmp_path),
                                       env={"CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": "", "RS_BENCHMARK_DATA_ROOT": str(tmp_path), "RS_BENCHMARK_OUTPUT_ROOT": str(tmp_path / "results"), "RS_TOOL_DEVICE": "cpu", "RS_TOOL_AUDIT_ROOT": str(tmp_path.parent / (tmp_path.name + "-audit"))})
        async with Client(params, read_timeout_seconds=120) as client:
            tools = await client.list_tools()
            assert [tool.name for tool in tools.tools] == ["drnet_detect_oriented_objects"]
            invalid = await client.call_tool("drnet_detect_oriented_objects", {"inputs": [{"path": "data/rgb.tif"}], "score_threshold": 2})
            assert invalid.is_error
            missing = await client.call_tool("drnet_detect_oriented_objects", {"inputs": [{"path": "data/missing.png"}]})
            assert missing.is_error
            args = {"inputs": [{"path": "data/rgb.tif"}], "score_threshold": 1, "visualize": False}
            first = await client.call_tool("drnet_detect_oriented_objects", args)
            assert not first.is_error, first.content
            a = first.structured_content
            assert a["status"] == "success" and "model" not in a
            assert json.loads((tmp_path.parent / (tmp_path.name + "-audit") / (a["run_id"] + ".json")).read_text())["runtime"]["device_actual"] == "cpu" and a["result"]["total_count"] == 0
            assert a["result"]["image"]["georeferenced"]
            assert json.loads((tmp_path / "results" / next(v["path"].removeprefix("outputs/") for v in a["artifacts"] if v["role"] == "geojson")).read_text())["features"] == []
            second = await client.call_tool("drnet_detect_oriented_objects", args)
            assert not second.is_error, second.content
            b = second.structured_content
            assert a["run_id"] != b["run_id"] and json.loads((tmp_path.parent / (tmp_path.name + "-audit") / (b["run_id"] + ".json")).read_text())["runtime"]["model_loads"] == 1

    anyio.run(check)


def test_legacy_stdio_client_can_discover_tool(tmp_path):
    async def check():
        params = StdioServerParameters(command="bash", args=[str(ROOT / "run.sh")], cwd=str(tmp_path))
        async with Client(params, mode="legacy", read_timeout_seconds=30) as client:
            tools = await client.list_tools()
            assert [tool.name for tool in tools.tools] == ["drnet_detect_oriented_objects"]
            assert tools.tools[0].annotations.destructive_hint is False
    anyio.run(check)


def test_cancelled_stdio_call_recovers_without_publishing_success(tmp_path):
    image = tmp_path / "rgb.tif"
    with rasterio.open(image, "w", driver="GTiff", width=64, height=64,
                       count=3, dtype="uint8", transform=Affine(1, 0, 0, 0, -1, 64)) as ds:
        ds.write(np.full((3, 64, 64), 128, dtype="uint8"))

    async def check():
        params = StdioServerParameters(command="bash", args=[str(ROOT / "run.sh")], cwd=str(tmp_path),
                                       env={"CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": "", "RS_BENCHMARK_DATA_ROOT": str(tmp_path), "RS_BENCHMARK_OUTPUT_ROOT": str(tmp_path / "results"), "RS_TOOL_DEVICE": "cpu", "RS_TOOL_AUDIT_ROOT": str(tmp_path.parent / (tmp_path.name + "-audit"))})
        async with Client(params, read_timeout_seconds=120) as client:
            args = {"inputs": [{"path": "data/rgb.tif"}], "score_threshold": 1, "visualize": False}
            with anyio.move_on_after(0.1) as scope:
                await client.call_tool("drnet_detect_oriented_objects", args)
            assert scope.cancel_called
            result = await client.call_tool("drnet_detect_oriented_objects", args)
            assert not result.is_error, result.content
            assert json.loads((tmp_path.parent / (tmp_path.name + "-audit") / (result.structured_content["run_id"] + ".json")).read_text())["runtime"]["model_loads"] == 1
            assert len(list((tmp_path / "results").glob("**/summary.json"))) == 1
    anyio.run(check)
