"""Rebuild the three basic-operation packages offline and exercise relocated MCP."""
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

import numpy as np
import rasterio
from affine import Affine
from mcp import Client, StdioServerParameters


TOOL_NAMES = (
    "rasterio_inspect_raster_metadata", "rasterio_read_raster_window", "pillow_render_raster_view", "rasterio_clip_raster_aoi",
    "affine_transform_coordinates", "rasterio_resample_raster_grid", "shapely_measure_geometries",
    "shapely_analyze_spatial_relations", "rasterio_convert_raster_vector", "shapely_validate_repair_geometries",
    "numpy_summarize_valid_pixels", "scipy_process_threshold_mask",
)
PACKAGES = ("tools/BasicOperations", "tools/contracts", "mcp_server")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def candidate_registry():
    """A maintenance-only registry; no public catalog or method weights are needed."""
    return {"schema_version": "3.0", "servers": {
        "unified": {"name": "rs_benchmark_mcp", "environment": "mcp_server"}},
        "runtimes": {"basic_shared": {"kind": "mcp", "directory": "tools/BasicOperations",
                                       "module": "rs_basic_operations.server"}},
        "tools": [{"tool_id": name, "method_id": "basic_shared", "runtime_id": "basic_shared",
                   "category": "basic", "role": "auxiliary", "task_ids": [], "element_ids": []}
                  for name in TOOL_NAMES]}


def verify_read_only_evaluations(tools, evaluation_path):
    """Resolve frozen answers solely from discovered schemas; never call a tool."""
    records = []
    pairs = ET.parse(evaluation_path).getroot().findall("qa_pair")
    assert len(pairs) == 10
    for index, pair in enumerate(pairs, 1):
        value = tools[pair.attrib["tool"]].input_schema
        for key in pair.attrib["pointer"].split("/")[1:]:
            value = value[key]
        if "contains" in pair.attrib:
            value = pair.attrib["contains"] in value
        answer = str(value).lower() if isinstance(value, bool) else str(value)
        assert answer == pair.findtext("answer"), (index, answer, pair.findtext("answer"))
        records.append({"question": index, "tool": pair.attrib["tool"], "answer": answer, "verified": True})
    return {"status": "passed", "read_only": True, "mode": "MCP schema inspection only", "records": records}


def clean_environment(repo, data, outputs):
    environment = dict(os.environ)
    for name in ("RS_BENCHMARK_CONFIG", "RS_BENCHMARK_REGISTRY", "RS_BENCHMARK_RUNTIME_ID", "PYTHONHOME",
                 "PYTHONPATH", "VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT"):
        environment.pop(name, None)
    environment.update(RS_BENCHMARK_ROOT=str(repo), RS_BENCHMARK_DATA_ROOT=str(data),
                       RS_BENCHMARK_OUTPUT_ROOT=str(outputs), PYTHONDONTWRITEBYTECODE="1",
                       CUDA_VISIBLE_DEVICES="", UV_OFFLINE="1")
    return environment


def fixture(data):
    data.mkdir()
    values = np.arange(48, dtype="float32").reshape(6, 8)
    valid = np.ones_like(values, dtype=bool)
    valid[2, 3] = False
    with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True):
        with rasterio.open(data / "observation.tif", "w", driver="GTiff", width=8, height=6, count=1,
                           dtype="float32", crs="EPSG:32650", transform=Affine(2, 0, 500000, 0, -3, 4000000)) as target:
            target.write(values[None])
            target.write_mask(valid.astype("uint8") * 255)
    return values, valid


async def exercise(repo, data, outputs, cwd, evaluations, values, valid):
    audit = cwd / "private-audit"
    environment = clean_environment(repo, data, outputs)
    environment["RS_TOOL_AUDIT_ROOT"] = str(audit)
    params = StdioServerParameters(command=str(repo / "tools/BasicOperations/.venv/bin/python"),
        args=["-B", "-m", "rs_benchmark_mcp"],
        cwd=str(cwd), env=environment)
    evidence = {}
    async with Client(params, read_timeout_seconds=90) as client:
        tools = {tool.name: tool for tool in (await client.list_tools()).tools}
        assert set(tools) == set(TOOL_NAMES)
        evidence["discovered_tools"] = sorted(tools)
        evidence["read_only_evaluations"] = verify_read_only_evaluations(tools, evaluations)
        assert not outputs.exists(), "Schema-only evaluation must not create runs"
        metadata = await client.call_tool("rasterio_inspect_raster_metadata", {
            "inputs": [{"path": "data/observation.tif"}]})
        assert not metadata.is_error, metadata.content
        metadata_body = metadata.structured_content
        metadata_result = metadata_body["result"]
        assert metadata_body["tool_id"] == "rasterio_inspect_raster_metadata"
        assert metadata_body["status"] == "success"
        assert metadata_result["kind"] == "raster_metadata"
        assert metadata_result["read_scope"] == "header_only"
        assert metadata_result["driver"] == "GTiff"
        assert (metadata_result["width"], metadata_result["height"], metadata_result["count"]) == (8, 6, 1)
        assert len(metadata_result["bands"]) == 1
        assert metadata_result["bands"][0]["dtype"] == "float32"
        assert metadata_result["bands"][0]["mask_flags"] == ["per_dataset"]
        assert metadata_result["georeference"]["crs"]["epsg"] == 32650
        assert metadata_result["georeference"]["affine"]["coefficients"] == [2, 0, 500000, 0, -3, 4000000]
        processing_reference = next(artifact["path"] for artifact in metadata_body["artifacts"]
                                    if artifact["role"] == "processing")
        processing = json.loads((outputs / processing_reference.removeprefix("outputs/")).read_text(encoding="utf-8"))
        assert processing["read_scope"] == "header_only"
        assert processing["pixel_values_read"] is False and processing["pixel_masks_read"] is False
        assert not any(item.type == "image" for item in metadata.content)
        window = await client.call_tool("rasterio_read_raster_window", {
            "inputs": [{"path": "data/observation.tif", "object_id": "known-grid"}],
            "window": {"x": 2, "y": 1, "width": 4, "height": 3}})
        assert not window.is_error, window.content
        body = window.structured_content
        assert "runtime" not in body and "model" not in body
        runtime_audit = json.loads((audit / f"{body['run_id']}.json").read_text(encoding="utf-8"))
        assert runtime_audit["runtime"]["device_actual"] == "cpu"
        window_result = body["result"]
        reference = window_result["raster"]["path"]
        assert reference.startswith("outputs/")
        window_path = outputs / reference.removeprefix("outputs/")
        with rasterio.open(window_path) as dataset:
            np.testing.assert_array_equal(dataset.read(1), values[1:4, 2:6])
            np.testing.assert_array_equal(dataset.read_masks(1) > 0, valid[1:4, 2:6])
        preview_path = outputs / window_result["preview"]["path"].removeprefix("outputs/")
        assert preview_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        assert not any(item.type == "image" for item in window.content)
        summarized = await client.call_tool("numpy_summarize_valid_pixels", {
            "inputs": [{"path": reference}], "quantiles": [0.0, 0.5, 1.0]})
        assert not summarized.is_error, summarized.content
        band = summarized.structured_content["result"]["bands"][0]
        expected = values[1:4, 2:6][valid[1:4, 2:6]]
        assert band["valid_count"] == len(expected) == 11
        np.testing.assert_allclose(band["mean"], expected.mean(dtype="float64"))
        np.testing.assert_allclose(band["quantile_values"], np.quantile(expected, [0, 0.5, 1]))
        transformed = await client.call_tool("affine_transform_coordinates", {
            "source": {"kind": "inline", "layer": {"frame": {"reference_path": reference},
                "features": [{"feature_id": "corner", "geometry": {"type": "Point", "coordinates": [0.0, 0.0]}}]}},
            "target_frame": {"reference_path": "data/observation.tif"},
            "transforms": [window_result["transform"]["target_to_source"]]})
        assert not transformed.is_error, transformed.content
        point = transformed.structured_content["result"]["features"][0]["geometry"]["coordinates"]
        assert point == [2.0, 1.0]
        evidence["checks"] = {"header_metadata": True, "header_only_io": True, "private_cpu_audit": True,
            "native_window_values": True, "native_validity": True,
            "png_asset_reference": True, "output_asset_reuse": True, "exact_statistics": True,
            "crop_to_parent_coordinates": True}
        evidence["calls"] = [{"tool_id": response.structured_content["tool_id"],
                               "status": response.structured_content["status"],
                               "run_id": response.structured_content["run_id"],
                               "artifact_hashes": {artifact["role"] + ":" + Path(artifact["path"]).name: artifact["sha256"]
                                                   for artifact in response.structured_content["artifacts"]}}
                              for response in (metadata, window, summarized, transformed)]
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True, help="Parent of the retained temporary deployment")
    parser.add_argument("--uv-cache", type=Path, required=True, help="Prepopulated uv cache; no downloads are permitted")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[4]
    args.work_dir.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="基础工具 迁移 ", dir=args.work_dir.resolve()))
    repo = work / "部署 repository"
    repo.mkdir()
    ignore = shutil.ignore_patterns("roots.local.toml", ".venv", ".cache", ".uv-cache", "__pycache__", ".pytest_cache", "tests",
                                    "outputs", "build", "dist", "*.egg-info", ".python", ".toolchains")
    for package in PACKAGES:
        shutil.copytree(root / package, repo / package, ignore=ignore)
    (repo / "resources").mkdir()
    shutil.copyfile(root / "resources/instructions.md", repo / "resources/instructions.md")
    (repo / "tools/registry.json").write_text(json.dumps(candidate_registry(), ensure_ascii=False, indent=2) + "\n")
    data, outputs, cwd = work / "输入 data", work / "输出 outputs", work / "unrelated cwd"
    cwd.mkdir()
    values, valid = fixture(data)
    environment = clean_environment(repo, data, outputs)
    interpreter = Path(sys.executable).resolve(strict=True)
    if interpreter.is_relative_to(root):
        raise RuntimeError("Run this validator using Python 3.11 whose base interpreter is outside the original repository")
    lock = repo / "tools/BasicOperations/uv.lock"
    frozen_lock_hash = sha256(lock)
    command = ["uv", "sync", "--project", str(repo / "tools/BasicOperations"), "--frozen", "--offline",
               "--no-python-downloads", "--no-dev", "--python", str(interpreter),
               "--cache-dir", str(args.uv_cache.resolve()), "--link-mode", "copy"]
    rebuild = subprocess.run(command, cwd=cwd, env=environment, text=True, capture_output=True, timeout=300)
    (work / "rebuild.log").write_text(rebuild.stdout + rebuild.stderr)
    if rebuild.returncode:
        raise RuntimeError("Offline frozen environment rebuild failed; inspect the retained rebuild.log")
    assert sha256(lock) == frozen_lock_hash
    inspect = """import json,pathlib,sys
import rs_basic_operations,rs_tool_contracts,rs_benchmark_mcp
from rs_basic_operations.common import dependency_versions
root=pathlib.Path(sys.argv[1]).resolve()
paths=[pathlib.Path(module.__file__).resolve() for module in (rs_basic_operations,rs_tool_contracts,rs_benchmark_mcp)]
assert all(path.is_relative_to(root) for path in paths), paths
print(json.dumps({'modules':[str(path.relative_to(root)) for path in paths],'dependencies':dependency_versions()}))
"""
    inspected = subprocess.run([str(repo / "tools/BasicOperations/.venv/bin/python"), "-B", "-c", inspect, str(repo)],
                               cwd=cwd, env=environment, text=True, capture_output=True, check=True, timeout=60)
    evidence = asyncio.run(exercise(repo, data, outputs, cwd, Path(__file__).with_name("evaluations") / "basic.xml", values, valid))
    for path in outputs.rglob("*.json"):
        text = path.read_text()
        assert all(str(location) not in text for location in (root, repo, data, outputs, cwd)), path
    source_hashes = {}
    for package in PACKAGES:
        for path in (repo / package).rglob("*"):
            if ".venv" not in path.parts and path.is_file() and (path.suffix == ".py" or path.name in {"uv.lock", "pyproject.toml", "run.sh"}):
                source_hashes[str(path.relative_to(repo))] = sha256(path)
    source_hashes["resources/instructions.md"] = sha256(repo / "resources/instructions.md")
    evidence.update(status="passed", source_sha256=source_hashes,
        rebuilt_environment=json.loads(inspected.stdout), frozen_lock_unchanged=True,
        offline_environment_rebuild=True, environments_rebuilt=1, packages_relocated=list(PACKAGES),
        unicode_and_space_path=True, cwd_independent=True, no_absolute_persisted_paths=True,
        public_catalogs_and_model_weights_not_required=True, deployment_subdirectory=work.name,
        inference_network_isolated=False,
        unverified_boundaries=["The original repository and network were not hidden by an OS namespace; imported package locations were verified inside the relocated deployment."])
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": "passed", "tool_count": len(TOOL_NAMES), "read_only_questions": 10}, ensure_ascii=False))


if __name__ == "__main__":
    main()
