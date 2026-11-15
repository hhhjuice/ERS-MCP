"""One inference handler shared by Python, CLI and the managed MCP backend."""
from __future__ import annotations

import threading
import time

import numpy as np
from PIL import Image

from rs_tool_contracts.execution import RunFiles, ToolFailure, check_cancelled, digest, error_info, write_json
from rs_tool_contracts.method_runtime import model_descriptor, select_device, read_weight_manifest, verify_weights
from rs_tool_contracts.models import ModelListRequest, RuntimeInfo
from rs_tool_contracts.protocol import Operation
from rs_tool_contracts.paths import method_weights_dir
from .contracts import (DEFAULT_DPA_MODEL, DPA_MODEL_CITIES, DpaModelId, DpaModelListResponse, DpaModelListResult,
                        DpaModelSummary, LandCoverImage,
                        LandCoverMap, LandCoverRequest, LandCoverResponse, LandCoverResult, ClassCount)
from .palette import gid24_colors

Image.MAX_IMAGE_PIXELS = None  # upstream disables the decompression-bomb guard for large tiles

METHOD_NAME = "DPA"
MODEL_VERSION = "upstream-city-checkpoints-1.0.0"
CITY_ROLES = {f"checkpoint-{city}" for city in DPA_MODEL_CITIES.values()}
_LOCK = threading.RLock()
_MODELS = {}
_LOADS = 0
CLASS_NAMES = [f"class-{index:02d}" for index in range(24)]


def _manifest_components(repo=None):
    return read_weight_manifest(METHOD_NAME, repo=repo)[1]["components"]


def list_handler(request, assets, run_id, cancel):
    try:
        components = {item["role"]: item for item in _manifest_components(assets.roots["repo"])}
    except Exception:
        components = {}
    models = []
    for model_id, city in DPA_MODEL_CITIES.items():
        role = f"checkpoint-{city}"
        item = components.get(role)
        models.append(DpaModelSummary(
            model_id=model_id, model_version=MODEL_VERSION, label_set_id="dpa-gid24-opaque-v1",
            num_classes=24,
            available=bool(item and (method_weights_dir(METHOD_NAME, repo=assets.roots["repo"]) / item["file"]).is_file())))
    return DpaModelListResponse(run_id=run_id, result=DpaModelListResult(
        default_model_id=DEFAULT_DPA_MODEL, total_count=len(models), models=models),
        warnings=["Class names are positional placeholders; upstream ships no verified class-name table."])


def _get_model(device, model_id, repo):
    global _LOADS
    city = DPA_MODEL_CITIES[model_id]
    components = verify_weights(METHOD_NAME, repo=repo)
    if set(components) != CITY_ROLES:
        raise ToolFailure("MODEL_ASSET_ERROR", "Model deployment components do not match this inference profile")
    key = (str(device), model_id, digest(method_weights_dir(METHOD_NAME, repo=repo) / "manifest.json"))
    if key not in _MODELS:
        _MODELS.clear()
        from .runtime import DpaPredictor
        _MODELS[key] = DpaPredictor(city, components[f"checkpoint-{city}"], device)
        _LOADS += 1
    return _MODELS[key]


def _probe_georeference(path):
    import rasterio

    try:
        with rasterio.open(path) as source:
            crs, transform = source.crs, source.transform
    except Exception:
        return False, None, None, None
    if crs is None or transform is None:
        return False, None, None, None
    return True, crs.to_string(), crs.to_wkt(), [transform.a, transform.b, transform.c, transform.d, transform.e, transform.f]


def _export(run, index, image, class_map, georeference, city):
    import rasterio
    from affine import Affine

    prefix = f"image-{index:04d}"
    classes_file = run.path / f"{prefix}-classes.tif"
    preview_file = run.path / f"{prefix}-preview.png"
    processing_file = run.path / f"{prefix}-processing.json"
    height, width = class_map.shape
    georeferenced, crs, crs_wkt, affine = georeference
    profile = dict(driver="GTiff", width=width, height=height, count=1, dtype="uint8", compress="deflate")
    if georeferenced:
        profile.update(crs=crs_wkt, transform=Affine(*affine))
    with rasterio.open(classes_file, "w", **profile) as target:
        target.write(class_map.astype("uint8"), 1)
        target.set_band_description(1, "DPA GID-24 class index (0-23); model background class excluded")
    colors = gid24_colors()
    rgb = colors[class_map]
    Image.fromarray(rgb.astype("uint8"), "RGB").save(preview_file, format="PNG")
    counts = np.bincount(class_map.ravel(), minlength=24)
    write_json(processing_file, {
        "city_profile": city,
        "decoder": "PIL open + convert('CMYK'); 4 channels; upstream reader",
        "normalization": "per-city fixed mean/std over 4 CMYK channels (values in runtime.CITY_NORMALIZATION)",
        "internal_resize": "three-quarters nearest (chengdu, shanghai) or none; class indices resized back with nearest on the native grid",
        "tiling": {"patch": 512, "stride": 256, "gap": 128, "padding": "upstream ZeroPad2d formula"},
        "prediction": "argmax over model classes 1: (24 of 25); model class 0 is excluded upstream",
        "class_indices": "0-23 correspond to the model's classes 1-24; names are not published upstream (opaque)",
        "confidence": "none; argmax only, no per-pixel scores",
        "palette": "upstream GID-24 display colours; preview only, not quantitative output",
        "georeference_passthrough": "output grid equals the decoded input grid; CRS/affix copied from source when present (packaging addition; predictions unchanged)",
        "coordinate_domain": "source_crs_grid" if georeferenced else "input_pixel_grid",
    })
    artifacts = [run.artifact(role, file, media) for role, file, media in [
        ("land_cover_classes", classes_file, "image/tiff"),
        ("preview", preview_file, "image/png"),
        ("processing", processing_file, "application/json"),
    ]]
    valid = int(height * width)
    row = LandCoverMap(
        input_index=index, object_id=image["object_id"], path=image["path"], native_shape=(height, width),
        classes_asset=run.assets.reference(classes_file), preview_asset=run.assets.reference(preview_file),
        processing_asset=run.assets.reference(processing_file), valid_pixels=valid,
        class_counts=[ClassCount(class_index=cls, pixel_count=int(counts[cls]), pixel_fraction=float(counts[cls] / valid))
                      for cls in range(24)])
    return row, artifacts


def predict_handler(request: LandCoverRequest, assets, run_id, cancel):
    global _LOADS
    started = time.perf_counter()
    device = select_device(request.device)
    import torch

    torch.set_num_threads(4)
    images = []
    for index, asset in enumerate(request.inputs):
        check_cancelled(cancel)
        path = assets.resolve(asset.path, must_exist=True)
        try:
            image = Image.open(path)
            image.load()
        except Exception as error:
            raise ToolFailure("INVALID_INPUT", f"inputs[{index}] could not be decoded by the native PIL reader: {error}")
        images.append({"pil": image.convert("CMYK"), "channels": len(image.getbands()),
                       "path": asset.path, "object_id": asset.object_id or f"input-{index:06d}",
                       "georeference": _probe_georeference(path)})
        image.close()
    run = RunFiles(assets, "dpa", run_id, request.output_dir, cancel)
    try:
        maps, artifacts, metadata = [], [], []
        with _LOCK:
            model = _get_model(device, request.model_id, assets.roots["repo"])
            city = DPA_MODEL_CITIES[request.model_id]
            for index, item in enumerate(images):
                check_cancelled(cancel)
                class_map = model.predict(item["pil"])
                if class_map.shape != (item["pil"].height, item["pil"].width) or class_map.min() < 0 or class_map.max() > 23:
                    raise ToolFailure("INFERENCE_FAILED", "The model did not produce a valid 24-class map")
                row, files = _export(run, index, item, class_map, item["georeference"], city)
                maps.append(row)
                artifacts.extend(files)
                metadata.append(LandCoverImage(
                    path=item["path"], object_id=item["object_id"], width=class_map.shape[1],
                    height=class_map.shape[0], source_channels=item["channels"],
                    internal_resize="three-quarters-nearest" if city in {"chengdu", "shanghai"} else "none",
                    georeferenced=item["georeference"][0], source_crs=item["georeference"][1],
                    source_crs_wkt=item["georeference"][2], affine=item["georeference"][3],
                    georeference_note="CRS and affine copied from the source raster when present; otherwise pixel grid only"))
                item["pil"].close()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        warnings = ["Class indices follow the model's fixed 24-class system; upstream publishes no verified class names (opaque).",
                    "Argmax output without per-pixel confidence; scores are not probabilities."]
        if city in {"chengdu", "shanghai"}:
            warnings.append("This city profile internally downscales input to three-quarters (nearest) and maps classes back to the input grid, following the native pipeline.")
        run.audit(model=model_descriptor(METHOD_NAME, assets, request.model_id, MODEL_VERSION),
            runtime=RuntimeInfo(device_requested=request.device, device_actual=str(device),
                gpu_name=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                elapsed_seconds=time.perf_counter() - started, cpu_threads=torch.get_num_threads(), model_loads=_LOADS))
        response = LandCoverResponse(run_id=run_id, inputs=request.inputs,
            result=LandCoverResult(images=metadata, maps=maps, total_count=len(maps),
                                   returned_count=len(maps)),
            warnings=warnings)
        return run.complete(response, "maps", request.preview_limit, extra_artifacts=artifacts)
    except Exception as error:
        run.fail(error_info(error, assets))
        raise


OPERATIONS = [
    Operation("dpa_list_models", "DPA 模型查询",
        "List the frozen per-city DPA land-cover profiles and optionally the positional 24-class table. "
        "Class names are placeholders because upstream ships no verified name table; the label system is opaque. "
        "available reports file presence only; integrity is validated at load. Read-only.",
        ModelListRequest, DpaModelListResponse, list_handler, read_only=True),
    Operation("dpa_predict_land_cover", "DPA 城市地表覆盖预测",
        "Predict a 24-class land-cover map per input image with the selected per-city DPA U-Net, using logical assets. "
        "Inputs are decoded by the native PIL reader and converted to CMYK; chengdu and shanghai profiles internally "
        "downscale to three-quarters (nearest). Output is per-pixel argmax without confidence; model background class 0 "
        "is excluded upstream. Returns class-index GeoTIFF artifacts with georeference passthrough, display previews, "
        "per-class pixel counts and complete processing records.",
        LandCoverRequest, LandCoverResponse, predict_handler),
]


def execute(arguments, *, assets=None, cancel=None):
    return OPERATIONS[1].execute(arguments, assets=assets, cancel=cancel).model_dump(mode="json")


def predict_land_cover(**arguments):
    return execute(arguments)


def list_models(**arguments):
    return OPERATIONS[0].execute(arguments).model_dump(mode="json")
