"""One inference handler shared by Python, CLI and the managed MCP backend."""
from __future__ import annotations

import threading
import time

import cv2
import numpy as np
import rasterio
from affine import Affine
import torch

from rs_tool_contracts.execution import RunFiles, ToolFailure, check_cancelled, digest, error_info, write_json
from rs_tool_contracts.method_runtime import model_descriptor, select_device, verify_weights
from rs_tool_contracts.models import RuntimeInfo
from rs_tool_contracts.protocol import Operation
from rs_tool_contracts.paths import method_weights_dir
from .contracts import AnomalyMap, AnomalyRequest, AnomalyResponse, AnomalyResult, SpectralImage
from .images import read_image, read_valid_mask
from .runtime import InferenceEngine, normalize_batch

MODEL_ID = "asd-spectral-anomaly-v1"
MODEL_VERSION = "1.0.0"
_LOCK = threading.RLock()
_ENGINES = {}
_MODEL_LOADS = 0


def _preview(path, image, scores):
    """A display-only stretch; scientific arrays are never modified."""
    low, high = np.percentile(image, (2, 98), axis=(0, 1))
    rgb = np.clip((image - low) / np.maximum(high - low, 1e-12), 0, 1)
    rgb = cv2.resize((rgb * 255).astype(np.uint8), (256, 256), interpolation=cv2.INTER_LINEAR)
    minimum, maximum = float(scores.min()), float(scores.max())
    relative = np.clip((scores - minimum) / max(maximum - minimum, 1e-12), 0, 1)
    heat = cv2.applyColorMap((relative * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    canvas = np.full((316, 512, 3), 255, dtype=np.uint8)
    canvas[28:284, :256] = rgb[..., ::-1]
    canvas[28:284, 256:] = heat
    for text, xy in [("Selected-band display", (8, 19)), ("Anomaly distance", (264, 19)),
                     (f"Display: 2-98 percentiles", (8, 305)), (f"{minimum:.6g} to {maximum:.6g}", (264, 305))]:
        cv2.putText(canvas, text, xy, cv2.FONT_HERSHEY_SIMPLEX, .43, (0, 0, 0), 1, cv2.LINE_AA)
    if not cv2.imwrite(str(path), canvas):
        raise ToolFailure("INFERENCE_FAILED", "Could not write the anomaly preview")


def _export(run, index, image, metadata, valid, raw, normalized, limits):
    prefix = f"image-{index:04d}"
    scores_file = run.path / f"{prefix}-scores.npz"
    raster_file = run.path / f"{prefix}-distance.tif"
    preview_file = run.path / f"{prefix}-preview.png"
    processing_file = run.path / f"{prefix}-processing.json"
    native = cv2.resize(raw, (metadata.width, metadata.height), interpolation=cv2.INTER_LINEAR)
    native_normalized = ((native - limits["min"]) / (limits["max"] - limits["min"])).astype(np.float32)
    if not all(np.isfinite(a).all() for a in (raw, normalized, native, native_normalized)):
        raise ToolFailure("INFERENCE_FAILED", "Anomaly scores contain non-finite values")
    np.savez_compressed(scores_file, raw_model=raw, normalized_model=normalized,
                        raw_native=native, normalized_native=native_normalized, valid_native=valid)
    profile = dict(driver="GTiff", width=metadata.width, height=metadata.height,
                   count=1, dtype="float32", compress="deflate")
    if metadata.georeferenced:
        profile.update(crs=metadata.source_crs_wkt, transform=Affine(*metadata.affine))
    with rasterio.open(raster_file, "w", **profile) as target:
        target.write(native.astype(np.float32), 1)
        target.set_band_description(1, "Mahalanobis anomaly distance; uncalibrated")
    _preview(preview_file, image, raw)
    write_json(processing_file, {
        "input": metadata.model_dump(mode="json"),
        "preprocessing_version": "spectral-selected-bands-256-v1",
        "network_input": {"dtype": "float32", "shape": [256, 256, 3],
                          "resize": "OpenCV INTER_LINEAR", "scale_offset_applied": False},
        "model_internal_resize": "nearest", "scales": [0.5, 1.0, 2.0],
        "raw_model": "256x256 Mahalanobis distances, higher means more anomalous; not probabilities",
        "raw_native": "OpenCV INTER_LINEAR remapping to input dimensions; no additional observations",
        "normalization": limits,
        "normalized_model": "1 - (1 - (raw_model - min) / (max - min)); float32 upstream rounding",
        "normalized_native": "(raw_native - min) / (max - min), float32",
        "valid_native": "Intersection of source masks for the three selected bands; not applied to predictions",
        "preview": "Selected-band 2-98 percentile display and per-image anomaly-distance color stretch only",
        "coordinate_domain": "source_affine_grid" if metadata.georeferenced else "input_pixel_grid",
    })
    artifacts = [run.artifact(role, file, media) for role, file, media in [
        ("anomaly_scores", scores_file, "application/x-npz"),
        ("anomaly_raster", raster_file, "image/tiff"),
        ("preview", preview_file, "image/png"),
        ("processing", processing_file, "application/json"),
    ]]
    return AnomalyMap(input_index=index, object_id=metadata.object_id, path=metadata.path,
                      native_shape=(metadata.height, metadata.width), raw_min=float(raw.min()), raw_max=float(raw.max()),
                      scores_asset=run.assets.reference(scores_file), raster_asset=run.assets.reference(raster_file),
                      preview_asset=run.assets.reference(preview_file), processing_asset=run.assets.reference(processing_file)), artifacts


def _handler(request, assets, run_id, cancel):
    global _MODEL_LOADS
    started = time.perf_counter()
    device = select_device(request.device)
    images, arrays, masks = [], [], []
    for index, item in enumerate(request.inputs):
        check_cancelled(cancel)
        path = assets.resolve_input(item.path, must_exist=True)
        array, metadata = read_image(path, item.path, item.object_id or f"input-{index}", assets=assets)
        images.append(SpectralImage.model_validate(metadata))
        arrays.append(array)
        masks.append(read_valid_mask(path, assets=assets, reference=item.path))
    run = RunFiles(assets, "asd", run_id, request.output_dir, cancel)
    acquired = False
    try:
        while not _LOCK.acquire(timeout=.1):
            check_cancelled(cancel)
        acquired = True
        check_cancelled(cancel)
        components = verify_weights("ASD", repo=assets.roots["repo"])
        if set(components) != {"network", "scale_050", "scale_100", "scale_200", "background"}:
            raise ToolFailure("MODEL_ASSET_ERROR", "Unexpected spectral model component roles")
        root = method_weights_dir("ASD", repo=assets.roots["repo"])
        key = (str(device), str(root), digest(root / "manifest.json"))
        for stale in list(_ENGINES):
            if stale[0] == key[0] and stale != key:
                _ENGINES.pop(stale)
        if device.type == "cuda":
            # Memory statistics require an initialized CUDA context, including
            # on a non-default GPU during the first request in this process.
            torch.cuda.set_device(device)
            torch.cuda.reset_peak_memory_stats(device)
        if key not in _ENGINES:
            _ENGINES[key] = InferenceEngine(device, components, repo=assets.roots["repo"])
            _MODEL_LOADS += 1
        engine = _ENGINES[key]
        predictions = []
        for array in arrays:
            check_cancelled(cancel)
            try:
                raw = engine.predict(array)
            except Exception:
                _ENGINES.pop(key, None)
                raise
            if raw.shape != (256, 256) or raw.dtype != np.float32 or not np.isfinite(raw).all():
                raise ToolFailure("INFERENCE_FAILED", "The model did not produce finite float32 anomaly scores")
            predictions.append(raw)
        raw_batch = np.stack(predictions)
        normalized, limits = normalize_batch(raw_batch)
        maps, artifacts = [], []
        for index, (array, metadata, valid, raw, scaled) in enumerate(zip(arrays, images, masks, predictions, normalized)):
            check_cancelled(cancel)
            row, files = _export(run, index, array, metadata, valid, raw, scaled, limits)
            maps.append(row)
            artifacts.extend(files)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        response = AnomalyResponse(
            run_id=run_id,
            inputs=request.inputs,
            model=model_descriptor("ASD", assets, MODEL_ID, MODEL_VERSION),
            runtime=RuntimeInfo(
                device_requested=request.device,
                device_actual=str(device),
                gpu_name=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                elapsed_seconds=time.perf_counter() - started,
                cpu_threads=torch.get_num_threads(),
                peak_cuda_memory_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
                model_loads=_MODEL_LOADS,
            ),
            result=AnomalyResult(images=images, maps=maps, normalization=limits,
                                 total_count=len(maps), returned_count=len(maps)),
            warnings=["Scores are relative to a fixed normal reference; they are not probabilities or anomaly-type labels.",
                      "Normalized scores depend on the current request and are not calibrated across requests.",
                      *[f"Input {index}: {warning}" for index, image in enumerate(images) for warning in image.warnings]],
        )
        return run.complete(response, "maps", request.preview_limit, artifacts)
    except Exception as error:
        run.fail(error_info(error, assets))
        raise
    finally:
        if acquired:
            _LOCK.release()


OPERATION = Operation("asd_detect_anomalies", "ASD 光谱影像异常分数推理",
    "Compute continuous spectral anomaly-distance maps relative to a fixed deployed normal background. "
    "Accepts one or more locally readable multiband rasters with at least 111 bands, selecting zero-based "
    "bands [110,70,33] in that order and resizing each image to 256x256. Stored values are cast to float32 "
    "without scale/offset application or mask filtering; source validity is reported separately. "
    "The verified spectral positions are approximately 641.409, 552.947 and 471.120 nm; other inputs have "
    "unverified scientific applicability. Returns raw distances, current-request normalized maps, "
    "original-grid remapping and display previews. Larger distances indicate greater deviation; scores "
    "are not probabilities, binary anomaly decisions or anomaly-type labels. Full arrays are artifacts.",
    AnomalyRequest, AnomalyResponse, _handler)


def detect_anomalies(**arguments):
    """Infer submitted images using only the deployed model and frozen reference."""
    return OPERATION.execute(arguments).model_dump(mode="json")


def execute(arguments, *, assets=None, cancel=None):
    return OPERATION.execute(arguments, assets=assets, cancel=cancel).model_dump(mode="json")
