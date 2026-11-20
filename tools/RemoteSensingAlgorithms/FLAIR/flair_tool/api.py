"""One inference handler shared by Python, CLI and the managed MCP backend."""
from __future__ import annotations

import threading
import time

import numpy as np

from rs_tool_contracts.execution import RunFiles, ToolFailure, check_cancelled, digest, error_info, write_json
from rs_tool_contracts.method_runtime import model_descriptor, read_weight_manifest, select_device, verify_weights
from rs_tool_contracts.models import ModelListRequest, RuntimeInfo
from rs_tool_contracts.protocol import Operation
from rs_tool_contracts.paths import method_weights_dir
from .contracts import (DEFAULT_FLAIR_MODEL, ClassCount, FlairModelListResponse, FlairModelListResult,
                        FlairModelSummary, LandCoverImage, LandCoverMap, LandCoverRequest, LandCoverResponse,
                        LandCoverResult)
from .runtime import AERIAL_CHANNELS, NUM_CLASSES, PATCH_SIZE

METHOD_NAME = "FLAIR"
MODEL_ID = DEFAULT_FLAIR_MODEL
MODEL_VERSION = "upstream-lc-a-swinbase-upernet-1.0.0"
CLASS_NAMES = [f"class-{index:02d}" for index in range(NUM_CLASSES)]
CHECKPOINT_ROLES = {"checkpoint-lc-aerial"}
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
    item = components.get("checkpoint-lc-aerial")
    model = FlairModelSummary(
        model_id=MODEL_ID, model_version=MODEL_VERSION, label_set_id="flair-lc-19-opaque-v1",
        num_classes=NUM_CLASSES,
        available=bool(item and (method_weights_dir(METHOD_NAME, repo=assets.roots["repo"]) / item["file"]).is_file()))
    return FlairModelListResponse(run_id=run_id, result=FlairModelListResult(
        default_model_id=DEFAULT_FLAIR_MODEL, total_count=1, models=[model]),
        warnings=["Class names are positional placeholders; the upstream repository ships no verified LC name table.",
                  "Fused and SPOT/LPIS profiles are not part of this package version."])


def _get_model(device, repo):
    global _LOADS
    components = verify_weights(METHOD_NAME, repo=repo)
    if set(components) != CHECKPOINT_ROLES:
        raise ToolFailure("MODEL_ASSET_ERROR", "Model deployment components do not match this inference profile")
    key = (str(device), digest(method_weights_dir(METHOD_NAME, repo=repo) / "manifest.json"))
    if key not in _MODELS:
        _MODELS.clear()
        from .runtime import FlairAerialPredictor
        _MODELS[key] = FlairAerialPredictor(components["checkpoint-lc-aerial"], device)
        _LOADS += 1
    return _MODELS[key]


def _read_patch(path, index):
    import rasterio

    try:
        with rasterio.open(path) as source:
            if source.count < 4:
                raise ToolFailure("INVALID_INPUT",
                                  f"inputs[{index}] must be a four-band aerial raster (found {source.count} bands)")
            if source.width != PATCH_SIZE or source.height != PATCH_SIZE:
                raise ToolFailure("INVALID_INPUT",
                                  f"inputs[{index}] must be a native {PATCH_SIZE}x{PATCH_SIZE} patch "
                                  f"(found {source.width}x{source.height}); slice larger scenes upstream")
            array = source.read(AERIAL_CHANNELS)
            metadata = (source.crs, source.transform, source.dtypes)
    except ToolFailure:
        raise
    except Exception as error:
        raise ToolFailure("INVALID_INPUT", f"inputs[{index}] could not be decoded by the native rasterio reader: {error}")
    return array, metadata


def _export(run, index, path, object_id, class_map, crs, transform):
    import rasterio
    from affine import Affine

    prefix = f"patch-{index:04d}"
    classes_file = run.path / f"{prefix}-classes.tif"
    preview_file = run.path / f"{prefix}-preview.png"
    processing_file = run.path / f"{prefix}-processing.json"
    profile = dict(driver="GTiff", width=PATCH_SIZE, height=PATCH_SIZE, count=1, dtype="uint8", compress="deflate")
    if crs is not None and transform is not None:
        profile.update(crs=crs.to_wkt(), transform=Affine(transform.a, transform.b, transform.c,
                                                          transform.d, transform.e, transform.f))
    with rasterio.open(classes_file, "w", **profile) as target:
        target.write(class_map.astype("uint8"), 1)
        target.set_band_description(1, "FLAIR LC class index (0-18); positional names pending acceptance review")
    from PIL import Image

    Image.fromarray((class_map * 13 % 255).astype("uint8"), "L").save(preview_file, format="PNG")
    counts = np.bincount(class_map.ravel(), minlength=NUM_CLASSES)
    valid = int(PATCH_SIZE * PATCH_SIZE)
    write_json(processing_file, {
        "decoder": "rasterio read of bands [4, 1, 2] (native flair_hub read_patch)",
        "normalization": "custom (x - mean) / std with published AERIAL_RGBI statistics",
        "model": "FLAIR_HUB_Model monotemporal swin_base_patch4_window12_384 UPerNet, 19-class LC head",
        "prediction": "argmax over the 19-class head; no per-pixel confidence",
        "patch_size": PATCH_SIZE,
        "dummy_label_note": "a same-shaped zero label tensor occupies the native label batch slot; values are unused",
        "georeference_passthrough": "CRS/affine copied from the source raster when present",
    })
    artifacts = [run.artifact(role, file, media) for role, file, media in [
        ("land_cover_classes", classes_file, "image/tiff"),
        ("preview", preview_file, "image/png"),
        ("processing", processing_file, "application/json"),
    ]]
    row = LandCoverMap(
        input_index=index, object_id=object_id, path=path, native_shape=(PATCH_SIZE, PATCH_SIZE),
        classes_asset=run.assets.reference(classes_file), preview_asset=run.assets.reference(preview_file),
        processing_asset=run.assets.reference(processing_file), valid_pixels=valid,
        class_counts=[ClassCount(class_index=cls, pixel_count=int(counts[cls]),
                                 pixel_fraction=float(counts[cls] / valid)) for cls in range(NUM_CLASSES)])
    return row, artifacts


def predict_handler(request: LandCoverRequest, assets, run_id, cancel):
    global _LOADS
    started = time.perf_counter()
    device = select_device(request.device)
    import torch

    torch.set_num_threads(4)
    patches = []
    for index, asset in enumerate(request.inputs):
        check_cancelled(cancel)
        path = assets.resolve(asset.path, must_exist=True)
        array, (crs, transform, dtypes) = _read_patch(path, index)
        patches.append({"path": asset.path, "object_id": asset.object_id or f"input-{index:06d}",
                        "array": array, "crs": crs, "transform": transform, "dtypes": dtypes})
    run = RunFiles(assets, "flair", run_id, request.output_dir, cancel)
    try:
        maps, artifacts, images = [], [], []
        with _LOCK:
            model = _get_model(device, assets.roots["repo"])
            for index, patch in enumerate(patches):
                check_cancelled(cancel)
                class_map = model.predict(patch["array"])
                if class_map.shape != (PATCH_SIZE, PATCH_SIZE) or class_map.min() < 0 or class_map.max() > 18:
                    raise ToolFailure("INFERENCE_FAILED", "The model did not produce a valid 19-class map")
                row, files = _export(run, index, patch["path"], patch["object_id"], class_map,
                                     patch["crs"], patch["transform"])
                maps.append(row)
                artifacts.extend(files)
                images.append(LandCoverImage(
                    path=patch["path"], object_id=patch["object_id"], width=PATCH_SIZE, height=PATCH_SIZE,
                    band_count=4, dtypes=list(patch["dtypes"]), selected_channels_one_based=list(AERIAL_CHANNELS),
                    georeferenced=patch["crs"] is not None,
                    source_crs=patch["crs"].to_string() if patch["crs"] else None,
                    source_crs_wkt=patch["crs"].to_wkt() if patch["crs"] else None,
                    affine=[patch["transform"].a, patch["transform"].b, patch["transform"].c,
                            patch["transform"].d, patch["transform"].e, patch["transform"].f]
                    if patch["crs"] else None,
                    georeference_note="CRS and affine copied from the source raster when present; otherwise pixel grid only"))
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        run.audit(model=model_descriptor(METHOD_NAME, assets, MODEL_ID, MODEL_VERSION),
            runtime=RuntimeInfo(device_requested=request.device, device_actual=str(device),
                gpu_name=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                elapsed_seconds=time.perf_counter() - started, cpu_threads=torch.get_num_threads(), model_loads=_LOADS))
        response = LandCoverResponse(run_id=run_id, inputs=request.inputs,
            result=LandCoverResult(images=images, maps=maps, total_count=len(maps), returned_count=len(maps)),
            warnings=["Class indices follow the model's fixed 19-class LC system; only part of the classes are "
                      "validated upstream and names are positional placeholders (opaque).",
                      "Argmax output without per-pixel confidence; scores are not probabilities.",
                      "Only the aerial monotemporal profile is packaged; fused and SPOT/LPIS checkpoints are not "
                      "supported in this version."])
        return run.complete(response, "maps", request.preview_limit, extra_artifacts=artifacts)
    except Exception as error:
        run.fail(error_info(error, assets))
        raise


OPERATIONS = [
    Operation("flair_list_models", "FLAIR 模型查询",
        "List the frozen FLAIR land-cover profile packaged in this version (aerial monotemporal, 19-class LC, "
        "512x512 four-band patches). Fused and SPOT/LPIS profiles are not packaged. available reports file presence "
        "only. Read-only.",
        ModelListRequest, FlairModelListResponse, list_handler, read_only=True),
    Operation("flair_predict_land_cover", "FLAIR 航拍地表覆盖预测",
        "Predict a 19-class land-cover map per 512x512 four-band aerial patch with the frozen FLAIR aerial model, "
        "using logical assets. Bands 4, 1, 2 (NIR, R, G) are read and normalized exactly like the native flair_hub "
        "pipeline; larger scenes must be sliced upstream. Output is per-pixel argmax without confidence; class names "
        "are positional placeholders. Returns class-index GeoTIFF artifacts with georeference passthrough, previews, "
        "per-class pixel counts and complete processing records.",
        LandCoverRequest, LandCoverResponse, predict_handler),
]


def execute(arguments, *, assets=None, cancel=None):
    return OPERATIONS[1].execute(arguments, assets=assets, cancel=cancel).model_dump(mode="json")


def predict_land_cover(**arguments):
    return execute(arguments)


def list_models(**arguments):
    return OPERATIONS[0].execute(arguments).model_dump(mode="json")
