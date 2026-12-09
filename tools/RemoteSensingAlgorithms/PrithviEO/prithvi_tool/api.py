"""One inference handler shared by Python, CLI and managed MCP backend."""
from __future__ import annotations

import os
import threading
import time

import cv2
import numpy as np
import rasterio
import torch
from affine import Affine

from rs_tool_contracts.execution import RunFiles, ToolFailure, check_cancelled, digest, error_info, write_json
from rs_tool_contracts.method_runtime import model_descriptor, select_device, verify_weights
from rs_tool_contracts.models import RuntimeInfo
from rs_tool_contracts.paths import method_weights_dir
from rs_tool_contracts.protocol import Operation
from .contracts import AnomalyMask, PrithviRequest, PrithviResponse, PrithviResult
from .images import read_prithvi
from .runtime import PrithviEngine

MODEL_VERSION = "1.0.0"
MODEL_ROLE = {"prithvi-flood-v2": "flood_v2", "prithvi-burn-scar-v2": "burn_scar_v2"}
_LOCK = threading.RLock()
_ENGINES = {}
_MODEL_LOADS = 0


def _semantics(model_id):
    if model_id == "prithvi-flood-v2":
        return "water", "not_water", "prithvi-flood-binary-v1"
    return "burn_scar", "not_burn_scar", "prithvi-burn-scar-binary-v1"


def _preview(path, six_band, positive, model_id):
    rgb = six_band[..., [2, 1, 0]].astype(np.float32)
    low, high = np.percentile(rgb, (2, 98), axis=(0, 1))
    rgb = np.clip((rgb - low) / np.maximum(high - low, 1e-12), 0, 1)
    canvas = (rgb * 255).astype(np.uint8)
    color = np.array([255, 40, 20], dtype=np.uint8) if model_id == "prithvi-flood-v2" else np.array([255, 140, 0], dtype=np.uint8)
    canvas[positive] = (0.4 * canvas[positive] + 0.6 * color).astype(np.uint8)
    if not cv2.imwrite(str(path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)):
        raise ToolFailure("INFERENCE_FAILED", "Could not write the segmentation preview")


def _export(run, index, metadata, six_band, valid, probability, model_id):
    positive_class, negative_class, label_set_id = _semantics(model_id)
    positive = (probability > 0.5) & valid
    negative = (probability <= 0.5) & valid
    classes = np.full(valid.shape, 255, dtype=np.uint8)
    classes[negative] = 0
    classes[positive] = 1
    prefix = f"image-{index:04d}"
    class_file = run.path / f"{prefix}-class.tif"
    probability_file = run.path / f"{prefix}-positive-probability.tif"
    preview_file = run.path / f"{prefix}-preview.png"
    processing_file = run.path / f"{prefix}-processing.json"
    profile = {"driver": "GTiff", "width": metadata.width, "height": metadata.height,
               "count": 1, "compress": "deflate"}
    if metadata.georeferenced:
        profile.update(crs=metadata.source_crs_wkt, transform=Affine(*metadata.affine))
    with rasterio.open(class_file, "w", dtype="uint8", nodata=255, **profile) as target:
        target.write(classes, 1)
        target.set_band_description(1, f"0={negative_class}; 1={positive_class}; 255=invalid")
    probability_output = np.where(valid, probability, np.nan).astype(np.float32)
    with rasterio.open(probability_file, "w", dtype="float32", nodata=np.nan, **profile) as target:
        target.write(probability_output, 1)
        target.set_band_description(1, f"Uncalibrated softmax probability for {positive_class}")
    _preview(preview_file, six_band, positive, model_id)
    write_json(processing_file, {
        "model_id": model_id,
        "label_set_id": label_set_id,
        "preprocessing_version": "prithvi-v2-six-band-512-v1",
        "selected_band_semantics": ["BLUE", "GREEN", "RED", "NIR_NARROW", "SWIR_1", "SWIR_2"],
        "input_scaling": metadata.value_scaling,
        "normalization": "TerraTorch model configuration mean/std after the verified six-band selection",
        "window": {"size": 512, "stride": 512, "padding": "reflect", "class_rule": "argmax over two logits"},
        "invalid_policy": "NoData pixels are separated in the class raster (255) and probability raster (NaN); they are never assigned a class.",
        "scientific_limits": "Binary closed-set segmentation only; probabilities are uncalibrated, and zero positives do not prove absence.",
    })
    artifacts = [run.artifact(role, path, media) for role, path, media in [
        ("class_raster", class_file, "image/tiff"),
        ("positive_probability_raster", probability_file, "image/tiff"),
        ("preview", preview_file, "image/png"),
        ("processing", processing_file, "application/json"),
    ]]
    return AnomalyMask(
        input_index=index, object_id=metadata.object_id, path=metadata.path,
        native_shape=(metadata.height, metadata.width), positive_class=positive_class,
        negative_class=negative_class, positive_pixels=int(positive.sum()),
        negative_pixels=int(negative.sum()), invalid_pixels=int((~valid).sum()),
        class_asset=run.assets.reference(class_file), probability_asset=run.assets.reference(probability_file),
        preview_asset=run.assets.reference(preview_file), processing_asset=run.assets.reference(processing_file),
    ), artifacts


def _handler(request, assets, run_id, cancel):
    global _MODEL_LOADS
    started = time.perf_counter()
    images, observed, warnings = [], [], []
    for index, item in enumerate(request.inputs):
        check_cancelled(cancel)
        array, valid, metadata = read_prithvi(
            assets.resolve_input(item.path, must_exist=True), item.path, item.object_id or f"input-{index}",
            request.model_id, request.input_band_indices_zero_based,
        )
        images.append(metadata)
        if metadata.observation_status == "unobservable":
            warnings.append(f"UNOBSERVABLE_INPUT: input {index} has no valid pixels; inference was skipped.")
        else:
            observed.append((index, array, valid))
        if metadata.observation_status == "partially_observed":
            warnings.append(f"PARTIALLY_OBSERVED_INPUT: input {index} contains invalid pixels; they are excluded from statistics.")
    device = select_device(request.device)
    run = RunFiles(assets, "prithvi", run_id, request.output_dir, cancel)
    acquired = False
    try:
        while not _LOCK.acquire(timeout=0.1):
            check_cancelled(cancel)
        acquired = True
        check_cancelled(cancel)
        threads = int(os.environ.get("RS_TOOL_CPU_THREADS", "4"))
        if threads < 1:
            raise ValueError("RS_TOOL_CPU_THREADS must be positive")
        torch.set_num_threads(threads)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        components = verify_weights("Prithvi-EO", repo=assets.roots["repo"])
        if set(components) != {"flood_v2", "burn_scar_v2"}:
            raise ToolFailure("MODEL_ASSET_ERROR", "Unexpected Prithvi component roles")
        root = method_weights_dir("Prithvi-EO", repo=assets.roots["repo"])
        key = (str(device), request.model_id, str(root), digest(root / "manifest.json"))
        for stale in list(_ENGINES):
            if stale[:3] == key[:3] and stale != key:
                _ENGINES.pop(stale)
        if device.type == "cuda":
            torch.cuda.set_device(device)
            torch.cuda.reset_peak_memory_stats(device)
        if key not in _ENGINES:
            _ENGINES[key] = PrithviEngine(device, components[MODEL_ROLE[request.model_id]], request.model_id)
            _MODEL_LOADS += 1
        engine = _ENGINES[key]
        masks, artifacts = [], []
        for index, array, valid in observed:
            check_cancelled(cancel)
            probability = engine.predict(array, cancel=cancel)
            mask, files = _export(run, index, images[index], array, valid, probability, request.model_id)
            masks.append(mask)
            artifacts.extend(files)
            if mask.positive_pixels == 0:
                warnings.append(f"ZERO_POSITIVES: input {index} produced no positive pixels; this does not prove absence.")
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        _, _, label_set_id = _semantics(request.model_id)
        response = PrithviResponse(
            run_id=run_id,
            inputs=request.inputs,
            model=model_descriptor("Prithvi-EO", assets, request.model_id, MODEL_VERSION),
            runtime=RuntimeInfo(
                device_requested=request.device,
                device_actual=str(device),
                gpu_name=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                elapsed_seconds=time.perf_counter() - started,
                cpu_threads=torch.get_num_threads(),
                peak_cuda_memory_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" and observed else None,
                model_loads=_MODEL_LOADS,
            ),
            result=PrithviResult(model_id=request.model_id, label_set_id=label_set_id, images=images,
                                 masks=masks, total_count=len(images), returned_count=len(masks)),
            warnings=["Class assignments use argmax of two uncalibrated logits; probabilities are not calibrated.",
                      "Only the fixed flood/non-flood or burn-scar/non-burn-scar closed set is returned.",
                      *warnings],
        )
        return run.complete(response, "masks", request.preview_limit, artifacts)
    except Exception as error:
        run.fail(error_info(error, assets))
        raise
    finally:
        if acquired:
            _LOCK.release()


OPERATION = Operation(
    "prithvi_segment_anomalies", "Prithvi-EO-2.0 洪水/火烧迹地分割",
    "Run a fixed two-class Prithvi-EO-2.0 segmentation model for either flood water or burn scar. "
    "Accepts six-band HLS surface-reflectance rasters in BLUE/GREEN/RED/NIR_NARROW/SWIR_1/SWIR_2 order, "
    "or Sentinel-2 L1C 13-band rasters with verified band selection. Returns original-grid binary class "
    "rasters, positive-class probability rasters, previews and processing records. Invalid pixels remain "
    "separate. This closed-set model does not detect other anomaly types, severity, vectors or open-vocabulary "
    "targets; probabilities are uncalibrated and zero positives do not prove absence.",
    PrithviRequest, PrithviResponse, _handler,
)


def segment_anomalies(**arguments):
    return OPERATION.execute(arguments).model_dump(mode="json")


def execute(arguments, *, assets=None, cancel=None):
    return OPERATION.execute(arguments, assets=assets, cancel=cancel).model_dump(mode="json")
