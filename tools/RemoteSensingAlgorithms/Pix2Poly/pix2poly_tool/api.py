"""One inference handler shared by Python, CLI and the managed MCP backend."""
from __future__ import annotations

import threading
import time

import numpy as np

from rs_tool_contracts.execution import RunFiles, ToolFailure, check_cancelled, digest, error_info, write_json
from rs_tool_contracts.geometry import BuildingPolygonResult, GeometryImage, PolygonInstance, PolygonQuality
from rs_tool_contracts.method_runtime import model_descriptor, read_weight_manifest, select_device, verify_weights
from rs_tool_contracts.models import ModelListRequest, RuntimeInfo
from rs_tool_contracts.protocol import Operation
from rs_tool_contracts.paths import method_weights_dir
from .contracts import (DEFAULT_PIX2POLY_MODEL, BuildingOutlineRequest, BuildingOutlineResponse,
                        Pix2PolyModelListResponse, Pix2PolyModelListResult, Pix2PolyModelSummary)
from .runtime import IMG_SIZE, PROFILES

METHOD_NAME = "Pix2Poly"
MODEL_VERSION = "upstream-vit-small-patch8-224-dino-1.0.0"
CHECKPOINT_ROLES = {"checkpoint-" + model_id.split("-")[1] for model_id in PROFILES}
_LOCK = threading.RLock()
_MODELS = {}
_LOADS = 0


def _manifest_components(repo=None):
    return read_weight_manifest(METHOD_NAME, repo=repo)[1]["components"]


def list_handler(request, assets, run_id, cancel):
    try:
        components = {item["role"]: item for item in _manifest_components(assets.roots["repo"])}
    except Exception:
        components = {}
    models = []
    for model_id in PROFILES:
        role = f"checkpoint-{model_id.split('-')[1]}"
        item = components.get(role)
        models.append(Pix2PolyModelSummary(
            model_id=model_id, model_version=MODEL_VERSION,
            label_set_id="pix2poly-building-polygon-v1",
            available=bool(item and (method_weights_dir(METHOD_NAME, repo=assets.roots["repo"]) / item["file"]).is_file())))
    return Pix2PolyModelListResponse(run_id=run_id, result=Pix2PolyModelListResult(
        default_model_id=DEFAULT_PIX2POLY_MODEL, total_count=len(models), models=models))


def _get_model(device, model_id, repo):
    global _LOADS
    components = verify_weights(METHOD_NAME, repo=repo)
    if set(components) != CHECKPOINT_ROLES:
        raise ToolFailure("MODEL_ASSET_ERROR", "Model deployment components do not match this inference profile")
    role = f"checkpoint-{model_id.split('-')[1]}"
    key = (str(device), model_id, digest(method_weights_dir(METHOD_NAME, repo=repo) / "manifest.json"))
    if key not in _MODELS:
        _MODELS.clear()
        from .runtime import Pix2PolyExtractor
        _MODELS[key] = Pix2PolyExtractor(model_id, components[role], device)
        _LOADS += 1
    return _MODELS[key]


def _polygon_quality(points, width, height):
    from shapely.geometry import LinearRing, Polygon

    ring = LinearRing(points)
    return PolygonQuality(closed=bool(points and points[0] == points[-1]),
                          self_intersects=not ring.is_simple,
                          touches_boundary=any(x <= 0 or y <= 0 or x >= width or y >= height for x, y in points),
                          degenerate=len(set(points)) < 3 or Polygon(points).area == 0,
                          occlusion="unknown")


def _read_image(path, index):
    from PIL import Image

    try:
        image = Image.open(path)
        image.load()
    except Exception as error:
        raise ToolFailure("INVALID_INPUT", f"inputs[{index}] could not be decoded: {error}")
    converted = np.asarray(image.convert("RGB"), dtype=np.uint8)
    if converted.ndim != 3 or converted.shape[2] != 3:
        raise ToolFailure("INVALID_INPUT", f"inputs[{index}] is not decodable to three-channel RGB")
    return converted, image.mode


def extract_handler(request: BuildingOutlineRequest, assets, run_id, cancel):
    global _LOADS
    started = time.perf_counter()
    device = select_device(request.device)
    import torch

    torch.set_num_threads(4)
    arrays, modes = [], []
    for index, asset in enumerate(request.inputs):
        check_cancelled(cancel)
        path = assets.resolve_input(asset.path, must_exist=True)
        array, mode = _read_image(path, index)
        arrays.append(array)
        modes.append(mode)
    run = RunFiles(assets, "pix2poly", run_id, request.output_dir, cancel)
    try:
        instances = []
        with _LOCK:
            model = _get_model(device, request.model_id, assets.roots["repo"])
            for index, array in enumerate(arrays):
                check_cancelled(cancel)
                height, width = array.shape[:2]
                polygons_224 = model.predict(array)
                mapped = []
                for polygon in polygons_224:
                    points = [(float(x) * width / IMG_SIZE, float(y) * height / IMG_SIZE) for x, y in polygon]
                    if points[0] != points[-1]:
                        points.append(points[0])
                    mapped.append(points)
                for polygon_index, points in enumerate(mapped):
                    instances.append(PolygonInstance(
                        instance_id=f"input-{index:06d}:polygon-{polygon_index:06d}",
                        input_index=index, object_id=request.inputs[index].object_id or f"input-{index:06d}",
                        path=request.inputs[index].path, polygon_pixels=points,
                        quality_flags=_polygon_quality(points, width, height)))
        coco = _coco_document(request, instances)
        coco_file = run.path / "polygons.json"
        write_json(coco_file, coco)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        images = []
        for index, array in enumerate(arrays):
            height, width = array.shape[:2]
            count = sum(1 for row in instances if row.input_index == index)
            images.append(GeometryImage(
                path=request.inputs[index].path, object_id=request.inputs[index].object_id or f"input-{index:06d}",
                width=width, height=height, valid_pixels=width * height, observation_status="observed",
                result_count=count))
        warnings = ["Whole-image resize to 224x224 before inference; resampling does not add observed detail.",
                    "No native instance confidence; polygons carry the upstream fixed score 1 in the COCO artifact.",
                    "The upstream area>50 polygon filter is applied in the 224 domain before backmapping.",
                    "Vertex budget is finite (192 or 144 vertices per image); complex boundaries may be truncated."]
        if any(mode != "RGB" for mode in modes):
            warnings.append("One or more inputs were not stored as RGB and were converted with the native PIL reader.")
        response = BuildingOutlineResponse(
            run_id=run_id,
            inputs=request.inputs,
            model=model_descriptor(METHOD_NAME, assets, request.model_id, MODEL_VERSION),
            runtime=RuntimeInfo(
                device_requested=request.device,
                device_actual=str(device),
                gpu_name=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                elapsed_seconds=time.perf_counter() - started,
                cpu_threads=torch.get_num_threads(),
                model_loads=_LOADS,
            ),
            result=BuildingPolygonResult(images=images, instances=instances,
                                         total_count=len(instances), returned_count=len(instances)),
            warnings=warnings,
        )
        return run.complete(response, "instances", request.preview_limit,
                            extra_artifacts=[run.artifact("polygons_coco", coco_file, "application/json")])
    except Exception as error:
        run.fail(error_info(error, assets))
        raise


def _coco_document(request, instances):
    per_input = {}
    for row in instances:
        per_input.setdefault(row.input_index, []).append(row)
    annotations = []
    for index, rows in per_input.items():
        for row in rows:
            flat = [coordinate for point in row.polygon_pixels for coordinate in point]
            xs, ys = flat[0::2], flat[1::2]
            annotations.append({
                "image_id": index, "category_id": 100, "score": 1,
                "segmentation": [flat],
                "bbox": [min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)],
                "instance_id": row.instance_id})
    return {"description": "Pix2Poly building polygon predictions in input pixel coordinates",
            "model_id": request.model_id, "annotations": annotations}


OPERATIONS = [
    Operation("pix2poly_list_models", "Pix2Poly 模型查询",
        "List the frozen Pix2Poly polygon checkpoints (inria, spacenet, whu building profiles). "
        "available reports file presence only; integrity is validated at load. Read-only.",
        ModelListRequest, Pix2PolyModelListResponse, list_handler, read_only=True),
    Operation("pix2poly_extract_building_polygons", "Pix2Poly 建筑轮廓提取",
        "Extract closed building polygon candidates from RGB images with the selected Pix2Poly checkpoint, using "
        "local absolute paths or data_root-relative paths. Each image is resized to 224x224 (the native patch scale); the upstream area>50 filter is "
        "applied in that domain and polygons are mapped back to continuous input pixels. No native instance "
        "confidence; vertex budgets are 192 (inria, spacenet) or 144 (whu). Returns bounded instance previews, "
        "per-image observations, a native-format COCO artifact and complete run records.",
        BuildingOutlineRequest, BuildingOutlineResponse, extract_handler),
]


def execute(arguments, *, assets=None, cancel=None):
    return OPERATIONS[1].execute(arguments, assets=assets, cancel=cancel).model_dump(mode="json")


def extract_building_polygons(**arguments):
    return execute(arguments)


def list_models(**arguments):
    return OPERATIONS[0].execute(arguments).model_dump(mode="json")
