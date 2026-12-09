from unittest.mock import patch
"""End-to-end contract parity and the real shared basic backend lifecycle."""
import asyncio
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pytest
import rasterio
from affine import Affine
from jsonschema import validate
from mcp import Client, StdioServerParameters
from ers_mcp.gateway import BenchmarkGateway
from rs_tool_contracts.paths import AssetPaths, project_root
from rs_basic_operations.api import OPERATIONS, OPERATIONS_BY_NAME, execute
from rs_basic_operations.common import read_raster
from rs_basic_operations.contracts import RasterRequest


def candidate_registry():
    value = json.loads((project_root() / "tools/registry.json").read_text())
    value["runtimes"]["basic_shared"] = {
        "kind": "mcp", "directory": "tools/BasicOperations", "module": "rs_basic_operations.server"}
    value["tools"] = [{"tool_id": op.name, "method_id": op.name.split("_")[0],
        "runtime_id": "basic_shared", "category": "basic", "task_ids": [], "element_ids": [],
        "role": "deterministic_auxiliary_operation"} for op in OPERATIONS]
    return value


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    data, output = tmp_path / "data", tmp_path / "outputs"
    data.mkdir()
    output.mkdir()
    array = np.zeros((16, 16), dtype="uint8")
    array[3:13, 4:12] = 1
    with rasterio.open(data / "scene.tif", "w", driver="GTiff", width=16, height=16, count=1,
                       dtype="uint8", crs="EPSG:32650", transform=Affine(2, 0, 100, 0, -2, 200)) as dataset:
        dataset.write(array, 1)
    for name, value in {"ERS_ROOT": project_root(), "ERS_DATA_ROOT": data,
                        "ERS_OUTPUT_ROOT": output}.items():
        monkeypatch.setenv(name, str(value))
    config = tmp_path / "isolated.toml"
    config.write_text("", encoding="utf-8")
    monkeypatch.setenv("ERS_CONFIG", str(config))
    assets = AssetPaths(project_root(), data, output)
    return assets, data, output


def requests():
    frame = {"reference_path": "data/scene.tif"}
    source = {"kind": "inline", "layer": {"frame": frame, "features": [{"feature_id": "object-a",
        "geometry": {"type": "Polygon", "coordinates": [[[4, 3], [12, 3], [12, 13], [4, 13], [4, 3]]]}}]}}
    raster = {"inputs": [{"path": "data/scene.tif", "object_id": "scene"}]}
    return {
        "rasterio_inspect_raster_metadata": raster,
        "rasterio_read_raster_window": {**raster, "window": {"x": 2, "y": 2, "width": 12, "height": 12}},
        "pillow_render_raster_view": {**raster, "overlays": source},
        "rasterio_clip_raster_aoi": {**raster, "aoi": source},
        "rasterio_resample_raster_grid": {**raster, "output_size": {"width": 8, "height": 8}, "data_kind": "mask"},
        "affine_transform_coordinates": {"source": source, "target_frame": frame, "transforms": [[1, 0, 2, 0, 1, 3]]},
        "shapely_measure_geometries": {"source": source},
        "shapely_analyze_spatial_relations": {"source": source, "other": source, "operation": "contains"},
        "shapely_validate_repair_geometries": {"source": source},
        "rasterio_convert_raster_vector": {**raster, "mode": "polygonize", "data_kind": "mask"},
        "numpy_summarize_valid_pixels": raster,
        "scipy_process_threshold_mask": {**raster, "threshold": 0.5},
    }


def stable(value):
    return re.sub(r"outputs/[a-z_]+/[0-9a-f]{32}/", "outputs/operation/RUN/", json.dumps(value, sort_keys=True))


def assert_artifacts(body, assets):
    for item in body["artifacts"]:
        path = assets.resolve(item["path"], must_exist=True)
        assert path.stat().st_size == item["size_bytes"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"]
    full = assets.resolve(next(item["path"] for item in body["artifacts"] if item["role"] == "predictions"))
    assert json.loads((full.parent / "summary.json").read_text()) == body
    assert json.loads((full.parent / "status.json").read_text())["status"] == "success"
    return json.loads(full.read_text())


def test_all_twelve_python_cli_classified_mcp_and_images(prepared, tmp_path):
    assets, _, _ = prepared
    request_map = requests()
    assert set(request_map) == set(OPERATIONS_BY_NAME) and len(request_map) == 12
    registry_path = tmp_path / "candidate-registry.json"
    registry_path.write_text(json.dumps(candidate_registry()))
    expected = {}
    for name, payload in request_map.items():
        python = execute(name, payload, assets=assets).model_dump(mode="json")
        assert python["status"] == "success", python
        assert python["runtime"]["device_actual"] == "cpu"
        assert python["model"] is None
        validate(python, OPERATIONS_BY_NAME[name].response.model_json_schema())
        assert_artifacts(python, assets)
        request_path = tmp_path / "request.json"
        request_path.write_text(json.dumps(payload))
        command = [sys.executable, "-B", "-m", "rs_basic_operations", name, "--input-json", str(request_path)]
        completed = subprocess.run(command, cwd=tmp_path, env=os.environ.copy(), capture_output=True, text=True, timeout=30)
        assert completed.returncode == 0, completed.stderr
        cli = json.loads(completed.stdout)
        assert stable(cli["result"]) == stable(python["result"])
        assert_artifacts(cli, assets)
        expected[name] = python

    async def check():
        params = StdioServerParameters(command=sys.executable,
            args=["-B", "-m", "ers_mcp", "--registry", str(registry_path)],
            cwd=str(tmp_path), env=os.environ.copy())
        async with Client(params, read_timeout_seconds=60) as client:
            listed = await client.list_tools()
            assert {item.name for item in listed.tools} == set(request_map)
            for tool in listed.tools:
                assert tool.input_schema == OPERATIONS_BY_NAME[tool.name].request.model_json_schema()
                assert tool.output_schema == OPERATIONS_BY_NAME[tool.name].response.model_json_schema()
                response = await client.call_tool(tool.name, request_map[tool.name])
                assert not response.is_error, response
                body = response.structured_content
                assert stable(body["result"]) == stable(expected[tool.name]["result"])
                validate(body, tool.output_schema)
                assert_artifacts(body, assets)
                images = [content for content in response.content if content.type == "image"]
                assert images == []
                assert "base64" not in json.dumps(body)
            hidden = await client.call_tool("rasterio_read_raster_window", {**request_map["rasterio_read_raster_window"], "inline_image": False})
            assert hidden.is_error and hidden.structured_content["error"]["code"] == "INVALID_INPUT"
    asyncio.run(check())


def test_unknown_parameters_devices_preview_and_confinement(prepared, tmp_path, monkeypatch):
    assets, data, _ = prepared
    for name, payload in requests().items():
        assert execute(name, {**payload, "dataset": "forbidden"}, assets=assets).error.code == "INVALID_INPUT"
        assert execute(name, {**payload, "device": "cuda:0"}, assets=assets).error.code == "INVALID_INPUT"
    outside = tmp_path / "external.tif"
    outside.write_bytes((data / "scene.tif").read_bytes())
    (data / "escape.tif").symlink_to(outside)
    for valid_path in (str(outside), "scene.tif"):
        ok = execute("numpy_summarize_valid_pixels", {"inputs": [{"path": valid_path}]}, assets=assets)
        assert ok.status == "success", ok.error
        assert ok.runtime.device_actual == "cpu" and ok.model is None
    for path in ("data/../external.tif", "data/escape.tif", "repo/README.md"):
        response = execute("numpy_summarize_valid_pixels", {"inputs": [{"path": path}]}, assets=assets)
        assert response.status == "error"
    monkeypatch.setenv("RS_TOOL_PREVIEW_LIMIT", "0")
    result = execute("numpy_summarize_valid_pixels", requests()["numpy_summarize_valid_pixels"], assets=assets)
    assert result.result.bands == [] and result.result.preview_truncated
    full = assert_artifacts(result.model_dump(mode="json"), assets)
    assert len(full["result"]["bands"]) == 1 and not full["result"]["preview_truncated"]


@patch.dict("os.environ", {'RS_TOOL_MAX_MEMORY_MB': '1024'})
def test_shared_backend_timeout_cancellation_queue_and_recovery(prepared):
    _, _, output = prepared

    async def check():
        gateway = BenchmarkGateway(registry=candidate_registry(), timeout=60)
        await gateway.start()
        backend = gateway.backends["basic_shared"]
        payload = {"inputs": [{"path": "data/scene.tif"}], "output_size": {"width": 2048, "height": 2048},
                   "resampling": "bilinear"}
        try:
            active = asyncio.create_task(gateway.call("rasterio_read_raster_window", payload))
            while not any(output.rglob("status.json")):
                await asyncio.sleep(.005)
            queued = asyncio.create_task(gateway.call("numpy_summarize_valid_pixels", requests()["numpy_summarize_valid_pixels"]))
            await asyncio.sleep(.005)
            queued.cancel()
            await asyncio.gather(queued, return_exceptions=True)
            active.cancel()
            await asyncio.gather(active, return_exceptions=True)
            recovered = await gateway.call("numpy_summarize_valid_pixels", requests()["numpy_summarize_valid_pixels"])
            assert not recovered.is_error and backend.starts >= 2
            assert len(list((output / "numpy_summarize_valid_pixels").iterdir())) == 1
            for status in (output / "rasterio_read_raster_window").rglob("status.json"):
                assert json.loads(status.read_text())["status"] != "success"
                assert not (status.parent / "summary.json").exists()
            backend.timeout = .005
            timed_out = await gateway.call("rasterio_read_raster_window", payload)
            assert timed_out.is_error and timed_out.structured_content["error"]["code"] == "BACKEND_TIMEOUT"
            backend.timeout = 60
            assert not (await gateway.call("numpy_summarize_valid_pixels", requests()["numpy_summarize_valid_pixels"])).is_error
        finally:
            await gateway.close()
        assert backend.task.done()
    asyncio.run(asyncio.wait_for(check(), 60))
