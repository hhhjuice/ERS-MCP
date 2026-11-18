"""Offline, real-weight three-branch integration through classified stdio MCP.

This maintenance-only acceptance uses three anonymous observations, one per
branch. It checks interface and coordinate compatibility, never model accuracy,
cross-vocabulary equivalence, or independent anomaly ground truth.
"""
import argparse
import asyncio
from contextlib import AsyncExitStack
from datetime import datetime, timezone
import hashlib
import json
from math import ceil, floor
import os
from pathlib import Path
import re
import shutil
import subprocess
import traceback

from affine import Affine
from jsonschema import validate
from mcp import Client, StdioServerParameters
import numpy as np
import rasterio
from shapely.geometry import Polygon, shape

from rs_tool_contracts.execution import write_json
from rs_tool_contracts.paths import AssetPaths, project_root
from rs_basic_operations.common import dependency_versions


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def sample_path(root, value):
    relative = Path(value)
    require(not relative.is_absolute() and ".." not in relative.parts, "Samples must be relative to --data-root")
    resolved = (root / relative).resolve(strict=True)
    require(resolved.is_relative_to(root) and resolved.is_file(), "Sample escapes --data-root or is not a file")
    require(resolved.suffix.lower() != ".hdr", "Pass the spectral binary raster, not its ENVI header")
    return resolved


def stage_sample(source, destination, data_root):
    """Copy the unchanged observation and physical sidecars, without its source name."""
    shutil.copyfile(source, destination)
    files = [{"path": "data/" + destination.name, "sha256": sha256(destination), "size_bytes": destination.stat().st_size}]
    candidates = {}
    for suffix in (".hdr", ".HDR", ".aux.xml", ".msk", ".ovr", ".xml"):
        candidates[Path(str(source) + suffix)] = Path(str(destination) + suffix)
    for suffix in (".hdr", ".HDR", ".tfw", ".wld", ".prj"):
        candidates[source.with_suffix(suffix)] = destination.with_suffix(suffix)
    for original, target in candidates.items():
        if original == source or not original.exists():
            continue
        require(original.resolve().is_relative_to(data_root), "Sample sidecar escapes --data-root")
        shutil.copyfile(original, target)
        files.append({"path": "data/" + target.name, "sha256": sha256(target), "size_bytes": target.stat().st_size})
    with rasterio.open(destination) as raster:
        metadata = {"width": raster.width, "height": raster.height, "bands": raster.count,
                    "dtype": list(raster.dtypes), "crs": str(raster.crs) if raster.crs else None,
                    "affine": list(raster.transform)[:6], "scales": list(raster.scales), "offsets": list(raster.offsets)}
    return {"input": "data/" + destination.name, "files": files, "raster": metadata}


def prediction_reference(response):
    return next(item["path"] for item in response["artifacts"] if item["role"] == "predictions")


def source_reference(response, identifiers=None):
    source = {"kind": "result", "path": prediction_reference(response)}
    if identifiers is not None:
        source["ids"] = identifiers
    return source


class PipelineClient:
    def __init__(self, args, assets, report):
        self.args, self.assets, self.report = args, assets, report
        self.clients, self.tools = {}, {}

    def persist(self):
        write_json(self.args.work_dir / "report.json", self.report)

    async def connect(self, stack):
        env = dict(os.environ, RS_BENCHMARK_ROOT=str(self.assets.roots["repo"]),
            RS_BENCHMARK_DATA_ROOT=str(self.assets.roots["data"]),
            RS_BENCHMARK_OUTPUT_ROOT=str(self.assets.roots["outputs"]),
            RS_BENCHMARK_REGISTRY=str(self.args.registry), PYTHONDONTWRITEBYTECODE="1")
        for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            env.setdefault(key, "4")
        registry = json.loads(Path(self.args.registry).read_text())
        categories = {entry["tool_id"]: entry["category"] for entry in registry["tools"]}
        params = StdioServerParameters(command="bash", args=[str(self.assets.roots["repo"] / "mcp_server/run.sh"),
            "--config", str(self.assets.roots["repo"] / "mcp_server/roots.example.toml"),
            "--registry", str(self.args.registry), "--timeout", "1800"],
            cwd=str(self.args.work_dir), env=env)
        client = await stack.enter_async_context(Client(params, read_timeout_seconds=1860))
        discovered = (await client.list_tools()).tools
        self.clients["unified"] = client
        for tool in discovered:
            require(tool.name not in self.tools, "Duplicate tool name in the unified service")
            self.tools[tool.name] = (categories.get(tool.name, "analysis"), tool)
        self.report["discovery"]["unified"] = sorted(tool.name for tool in discovered)
        self.persist()
        require(len(self.tools) == 17, "Candidate deployment must discover exactly 17 tools in the unified service")

    async def call(self, name, arguments, branch):
        category, tool = self.tools[name]
        payload = dict(arguments, device=self.args.device if category != "basic" else "cpu",
                       output_dir=f"outputs/{branch}", preview_limit=1)
        validate(payload, tool.input_schema)
        call = {"branch": branch, "tool_id": name, "request": payload, "status": "running"}
        self.report["calls"].append(call)
        self.persist()
        print(json.dumps({"branch": branch, "tool": name, "status": "running"}), flush=True)
        response = await self.clients[category].call_tool(name, payload)
        body = response.structured_content
        validate(body, tool.output_schema)
        call.update(status=body["status"], runtime=body.get("runtime"), model=body.get("model"),
                    result=body.get("result"), artifacts=body.get("artifacts"), error=body.get("error"))
        self.persist()
        require(not response.is_error and body["status"] == "success", f"{name} failed: {body.get('error')}")
        expected_device = "cpu" if category == "basic" else self.args.device
        require(body["runtime"]["device_actual"] == expected_device, f"{name} executed on an unexpected device")
        for artifact in body["artifacts"]:
            path = self.assets.resolve(artifact["path"], must_exist=True)
            require(path.stat().st_size == artifact["size_bytes"] and sha256(path) == artifact["sha256"], "Artifact hash/size mismatch")
        path = self.assets.resolve(prediction_reference(body), must_exist=True)
        full = json.loads(path.read_text())
        require(full["status"] == "success", "Complete result must be successful")
        require(json.loads((path.parent / "status.json").read_text())["status"] == "success", "Final success marker missing")
        require(json.loads((path.parent / "summary.json").read_text()) == body, "Committed summary differs from MCP response")
        result = full["result"]
        if "preview_truncated" in result:
            require(not result["preview_truncated"] and result["returned_count"] == result["total_count"], "Full result unexpectedly truncated")
        call["complete_result_path"] = prediction_reference(body)
        call["complete_total_count"] = result.get("total_count")
        self.persist()
        print(json.dumps({"branch": branch, "tool": name, "status": "success", "total_count": result.get("total_count")}), flush=True)
        return body, full


def choose_candidate(rows, image_path, assets, identifier, *, square=False, margin=0, ships=False):
    candidates = []
    with rasterio.open(assets.resolve(image_path, must_exist=True)) as raster:
        valid = np.all(raster.read_masks() > 0, axis=0)
        width, height = raster.width, raster.height
    for row in rows:
        # This maintenance-only filter reads the already public object semantics;
        # it is not a public tool mapping, ontology merge, or autonomous-plan hint.
        if ships and row.get("parent_name") not in {"船舶", "ship", "Ship"}:
            continue
        polygon = Polygon(row["polygon_pixels"])
        if polygon.is_empty or not polygon.is_valid or polygon.area <= 0:
            continue
        left, top, right, bottom = polygon.bounds
        left, top, right, bottom = floor(left-margin), floor(top-margin), ceil(right+margin), ceil(bottom+margin)
        if square:
            side = max(right-left, bottom-top)
            left, top = floor((left+right-side)/2), floor((top+bottom-side)/2)
            right, bottom = left+side, top+side
        if left < 0 or top < 0 or right > width or bottom > height or min(right-left, bottom-top) < 4:
            continue
        if not valid[top:bottom, left:right].all():
            continue
        candidates.append((polygon.area, row[identifier], row))
    require(candidates, "No nonempty valid internal candidate yields a fully observed crop; another real observation is required")
    return sorted(candidates, key=lambda entry: (-entry[0], entry[1]))[0][2], len(candidates)


async def ship_branch(client, observation):
    name, path = "ship", observation["input"]
    detection, complete = await client.call("drnet_detect_oriented_objects",
        {"inputs": [{"path": path, "object_id": "observation-0"}], "visualize": False}, name)
    rows = complete["result"]["detections"]
    selected, eligible = choose_candidate(rows, path, client.assets, "object_id", ships=True)
    interpretations = complete["result"]["image"]["source"]["color_interpretation"]
    require(all(interpretations.count(color) == 1 for color in ("red", "green", "blue")),
            "Ship classification requires three physically identified RGB bands")
    rgb_bands = [interpretations.index(color) + 1 for color in ("red", "green", "blue")]
    crop, crop_full = await client.call("rasterio_clip_raster_aoi", {"inputs": [{"path": path, "object_id": selected["object_id"]}],
        "aoi": source_reference(detection, [selected["object_id"]]), "bands": rgb_bands,
        "mode": "rectangle", "require_all_valid": True}, name)
    cropped = crop_full["result"]["raster"]
    require(cropped["object_id"] == selected["object_id"] and crop_full["result"]["source_ids"] == [selected["object_id"]], "Crop lost the selected object identity")
    classification, classified = await client.call("p2net_classify_ships",
        {"inputs": [{"path": cropped["path"], "object_id": selected["object_id"]}]}, name)
    require(classified["result"]["total_count"] == 1, "Selected ship crop did not produce one classification")
    return {"status": "passed", "same_observation": path, "detected_objects": len(rows), "eligible_ships": eligible,
            "selected_object_id": selected["object_id"], "selected_rgb_bands": rgb_bands, "crop": cropped, "classified_objects": 1,
            "vocabulary_equivalence_claimed": False, "crop_to_parent": crop_full["result"]["transform"]["target_to_source"]}


async def building_branch(client, observation):
    name, path = "building", observation["input"]
    polygons, full = await client.call("polyworld_extract_building_polygons", {"inputs": [{"path": path, "object_id": "observation-1"}]}, name)
    rows = full["result"]["instances"]
    selected, eligible = choose_candidate(rows, path, client.assets, "instance_id", square=True, margin=8)
    topology, checked = await client.call("shapely_validate_repair_geometries",
        {"source": source_reference(polygons, [selected["instance_id"]])}, name)
    require(checked["result"]["reports"][0]["original_valid"], "Selected native polygon failed topology checking")
    crop, crop_full = await client.call("rasterio_clip_raster_aoi", {"inputs": [{"path": path, "object_id": selected["instance_id"]}],
        "aoi": {"kind": "layer", "path": checked["result"]["layer_path"]}, "mode": "square", "margin_px": 8., "require_all_valid": True}, name)
    cropped = crop_full["result"]["raster"]
    require(cropped["width"] == cropped["height"], "Building crop must be square")
    resized, resized_full = await client.call("rasterio_resample_raster_grid", {"inputs": [{"path": cropped["path"], "object_id": selected["instance_id"]}],
        "mask": cropped["valid_mask"], "output_size": {"width": 512, "height": 512}}, name)
    raster = resized_full["result"]["raster"]
    require(all(count == 512 * 512 for count in raster["valid_pixels"]), "Roof input must be fully observed")
    roof, roof_full = await client.call("roofmapnet_extract_roof_structure", {"inputs": [{"path": raster["path"], "object_id": selected["instance_id"]}]}, name)
    lines = roof_full["result"]["lines"]
    require(lines, "Zero roof lines do not establish a successful chain with inspectable intermediate geometry")
    transforms = [resized_full["result"]["transform"]["target_to_source"], crop_full["result"]["transform"]["target_to_source"]]
    mapped, mapped_full = await client.call("affine_transform_coordinates", {"source": source_reference(roof),
        "target_frame": {"reference_path": path}, "transforms": transforms}, name)
    features = mapped_full["result"]["features"]
    require(len(features) == len(lines), "Roof line count changed during coordinate mapping")
    matrix = Affine(*transforms[1]) * Affine(*transforms[0])
    expected = {line["line_id"]: np.asarray([matrix * tuple(point) for point in line["endpoints_pixels"]]) for line in lines}
    maximum_mapping_error = max(float(np.max(np.abs(np.asarray(feature["geometry"]["coordinates"]) - expected[feature["feature_id"]]))) for feature in features)
    require(maximum_mapping_error < 1e-9, "Coordinate composition differs from independently computed parent coordinates")
    restored, restored_full = await client.call("affine_transform_coordinates", {"source": {"kind": "layer", "path": mapped_full["result"]["layer_path"]},
        "target_frame": {"reference_path": raster["path"]}, "transforms": [mapped_full["result"]["transform"]], "inverse": True}, name)
    originals = {line["line_id"]: np.asarray(line["endpoints_pixels"]) for line in lines}
    maximum_roundtrip_error = max(float(np.max(np.abs(np.asarray(feature["geometry"]["coordinates"]) - originals[feature["feature_id"]])))
                                  for feature in restored_full["result"]["features"])
    require(maximum_roundtrip_error < 1e-9, "Roof coordinate roundtrip exceeds numerical tolerance")
    measured, measurements = await client.call("shapely_measure_geometries", {"source": {"kind": "layer", "path": mapped_full["result"]["layer_path"]}}, name)
    require(measurements["result"]["length_unit"] == "px", "Pixel geometry was incorrectly assigned metric units")
    line_lengths = {feature["feature_id"]: shape(feature["geometry"]).length for feature in features}
    maximum_length_error = max(abs(item["length"] - line_lengths[item["feature_id"]]) for item in measurements["result"]["measurements"])
    require(maximum_length_error < 1e-9, "Mapped line length differs from independent geometry measurement")
    return {"status": "passed", "same_observation": path, "native_polygons": len(rows), "eligible_internal_polygons": eligible,
            "selected_instance_id": selected["instance_id"], "context_margin_px": 8, "crop": cropped,
            "roof_input": raster, "roof_lines": len(lines), "parent_geometry_layer": mapped_full["result"]["layer_path"],
            "coordinate_max_abs_error_px": maximum_mapping_error, "roundtrip_max_abs_error_px": maximum_roundtrip_error,
            "line_length_max_abs_error_px": maximum_length_error, "topology_repair_applied": False}


async def spectral_branch(client, observation):
    name, path = "spectral", observation["input"]
    anomaly, full = await client.call("asd_detect_anomalies", {"inputs": [{"path": path, "object_id": "observation-2"}]}, name)
    require(len(full["result"]["maps"]) == 1, "Expected one same-observation anomaly map")
    scores = full["result"]["maps"][0]
    raster_path = scores["raster_asset"]
    mask = {"path": scores["scores_asset"], "key": "valid_native", "reference_path": raster_path}
    stats, statistics = await client.call("numpy_summarize_valid_pixels", {"inputs": [{"path": raster_path}], "mask": mask}, name)
    with np.load(client.assets.resolve(scores["scores_asset"]), allow_pickle=False) as arrays:
        raw, valid = arrays["raw_native"], arrays["valid_native"].astype(bool)
    with rasterio.open(client.assets.resolve(raster_path)) as raster:
        np.testing.assert_array_equal(raster.read(1), raw)
    selected = raw[valid & np.isfinite(raw)].astype(np.float64)
    require(selected.size > 0, "Anomaly branch requires real valid observations")
    band = statistics["result"]["bands"][0]
    require(band["valid_count"] == selected.size, "ASD valid_native and B22 valid count differ")
    expected = {"minimum": float(selected.min()), "maximum": float(selected.max()), "mean": float(selected.mean()),
                "standard_deviation": float(selected.std(ddof=0))}
    errors = {key: abs(band[key] - value) for key, value in expected.items()}
    for key, error in errors.items():
        require(error <= 1e-10 * max(1., abs(expected[key])), f"Exact native score {key} disagrees with NumPy")
    quantiles = np.quantile(selected, statistics["result"]["quantiles"], method="linear")
    np.testing.assert_allclose(band["quantile_values"], quantiles, rtol=1e-12, atol=1e-12)
    # Zero is fixed before viewing model values or any labels. This is solely a
    # numerical wiring probe and is explicitly not an anomaly decision threshold.
    threshold = 0.0
    thresholded, threshold_full = await client.call("scipy_process_threshold_mask", {"inputs": [{"path": raster_path}],
        "mask": mask, "threshold": threshold, "comparison": "ge"}, name)
    binary = threshold_full["result"]["after"]
    with rasterio.open(client.assets.resolve(binary["path"])) as raster:
        actual_mask = raster.read(1)
    expected_mask = ((raw >= threshold) & valid & np.isfinite(raw)).astype(np.uint8)
    np.testing.assert_array_equal(actual_mask, expected_mask)
    require(int(actual_mask.sum()) > 0, "A zero-foreground mask does not provide an inspectable vector chain")
    polygons, polygon_full = await client.call("rasterio_convert_raster_vector", {"inputs": [{"path": binary["path"]}],
        "mask": binary["valid_mask"], "mode": "polygonize", "data_kind": "mask"}, name)
    count = polygon_full["result"]["total_count"]
    require(count > 0, "Threshold mask produced no polygon geometry")
    pixel_count = sum(item["pixel_count"] for item in polygon_full["result"]["label_mappings"])
    require(pixel_count == int(expected_mask.sum()), "Vector regions lost foreground pixels")
    return {"status": "passed", "same_observation": path, "raw_distance_raster": raster_path,
            "validity_mask": mask, "valid_pixels": int(selected.size), "statistics_abs_errors": errors,
            "quantiles_max_abs_error": float(np.max(np.abs(np.asarray(band["quantile_values"]) - quantiles))),
            "fixed_threshold": threshold, "threshold_purpose": "interface/numerical acceptance only; not an anomaly decision",
            "foreground_pixels": pixel_count, "polygon_count": count, "polygon_layer": polygon_full["result"]["vector_path"],
            "current_request_normalized_scores_used": False}


async def run(args, assets, report):
    client = PipelineClient(args, assets, report)
    async with AsyncExitStack() as stack:
        await client.connect(stack)
        for index, (name, branch) in enumerate((("ship", ship_branch), ("building", building_branch), ("spectral", spectral_branch))):
            try:
                report["branches"][name] = await branch(client, report["observations"][index])
            except Exception as error:
                report["branches"][name] = {"status": "failed", "error_type": type(error).__name__, "message": str(error)}
                traceback.print_exc()
            client.persist()
    report["status"] = "passed" if all(branch["status"] == "passed" for branch in report["branches"].values()) else "failed"
    client.persist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--ship-sample", required=True)
    parser.add_argument("--building-sample", required=True)
    parser.add_argument("--spectral-sample", required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.device != "cpu" and not re.fullmatch(r"cuda:\d+", args.device):
        parser.error("Use explicit cpu or cuda:N for a verifiable device result")
    args.data_root, args.registry = args.data_root.resolve(strict=True), args.registry.resolve(strict=True)
    require(args.work_dir.is_absolute(), "--work-dir must be an absolute /tmp directory")
    args.work_dir = args.work_dir.resolve()
    require(args.work_dir.is_relative_to(Path("/tmp")) and args.work_dir != Path("/tmp"), "--work-dir must be contained under /tmp")
    require(not args.work_dir.exists() or not any(args.work_dir.iterdir()), "--work-dir must be new or empty; acceptance never overwrites existing evidence")
    args.work_dir.mkdir(parents=True, exist_ok=True)
    data, outputs = args.work_dir / "data", args.work_dir / "outputs"
    data.mkdir()
    outputs.mkdir()
    repo = project_root()
    assets = AssetPaths(repo=repo, data=data, outputs=outputs)
    report = {"status": "running", "started_utc": datetime.now(timezone.utc).isoformat(),
              "verification": "same-observation, real-weight classified MCP integration; not accuracy or ground-truth acceptance",
              "device_requested": args.device, "registry_sha256": sha256(args.registry),
              "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip(),
              "dependencies": dependency_versions(), "observations": [], "discovery": {}, "calls": [], "branches": {}}
    for index, reference in enumerate((args.ship_sample, args.building_sample, args.spectral_sample)):
        source = sample_path(args.data_root, reference)
        report["observations"].append(stage_sample(source, data / (f"observation-{index}" + source.suffix.lower()), args.data_root))
    report["source_sha256"] = {str(path.relative_to(repo)): sha256(path) for directory in (
        repo / "tools/BasicOperations/rs_basic_operations", repo / "tools/contracts/rs_tool_contracts", repo / "mcp_server/rs_benchmark_mcp")
        for path in sorted(directory.glob("*.py"))}
    write_json(args.work_dir / "report.json", report)
    try:
        asyncio.run(run(args, assets, report))
    except Exception as error:
        report.update(status="failed", failure={"error_type": type(error).__name__, "message": str(error)})
        traceback.print_exc()
    report["completed_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(args.work_dir / "report.json", report)
    print(json.dumps({"status": report["status"], "report": str(args.work_dir / "report.json"),
                      "branches": {key: value["status"] for key, value in report["branches"].items()}}, ensure_ascii=False))
    raise SystemExit(0 if report["status"] == "passed" else 1)


if __name__ == "__main__":
    main()
