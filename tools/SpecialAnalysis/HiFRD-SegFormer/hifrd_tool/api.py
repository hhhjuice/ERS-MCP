"""HiFRD-SegFormer rooftop-material segmentation operation."""
from __future__ import annotations

import threading
import time

import numpy as np
from rs_tool_contracts.execution import RunFiles, check_cancelled, error_info, write_json
from rs_tool_contracts.method_runtime import model_descriptor, select_device, verify_weights
from rs_tool_contracts.models import RuntimeInfo
from rs_tool_contracts.protocol import Operation

from .contracts import (
    ClassPixelStat, HiFRDImage, HiFRDRequest, HiFRDResponse, HiFRDResult, HiFRDSegmentation,
    HIFRD_CLASSES,
)
from .runtime import HiFRDEngine, read_rgb, save_maps

MODEL_ID = "hifrd-segformer-roof-material-4-v1"
MODEL_VERSION = "1.0.0"
_LOCK = threading.Lock()
_ENGINES = {}
_MODEL_LOADS = 0


def _handler(request, assets, run_id, cancel):
    global _MODEL_LOADS
    started = time.perf_counter()
    components = verify_weights("HiFRD-SegFormer", repo=assets.roots["repo"])
    required = {f"fold{i}" for i in range(5)}
    if set(components) != required:
        raise RuntimeError("HiFRD-SegFormer requires exactly five fold checkpoints")
    device = select_device(request.device)
    item = request.inputs[0]
    path = assets.resolve(item.path, must_exist=True)
    image, metadata = read_rgb(path)
    if metadata["width"] <= 0 or metadata["height"] <= 0:
        raise ValueError("Input image has invalid dimensions")
    run = RunFiles(assets, "hifrd_segformer", run_id, request.output_dir, cancel)
    acquired = False
    try:
        while not _LOCK.acquire(timeout=0.1):
            check_cancelled(cancel)
        acquired = True
        device_key = str(device)
        if device_key not in _ENGINES:
            checkpoints = [components[f"fold{i}"] for i in range(5)]
            _ENGINES[device_key] = HiFRDEngine(device, checkpoints)
            _MODEL_LOADS += 1
        class_map, probabilities = _ENGINES[device_key].predict(image)
        check_cancelled(cancel)
        stem = path.stem
        class_path = run.path / f"{stem}_roof_material_classes.tif"
        probability_path = run.path / f"{stem}_roof_material_probabilities.tif"
        save_maps(class_map, probabilities, metadata, class_path, probability_path)
        counts = np.bincount(class_map.ravel(), minlength=4).astype(int)
        total = int(class_map.size)
        stats = [
            ClassPixelStat(class_index=i, class_name=name, pixels=int(counts[i]),
                           fraction=float(counts[i] / total))
            for i, name in enumerate(HIFRD_CLASSES)
        ]
        roof_pixels = int(counts[1:].sum())
        if roof_pixels:
            roof_counts = counts[1:]
            dominant = int(roof_counts.argmax() + 1)
            dominant_fraction = float(stats[dominant].fraction)
        else:
            dominant = 0
            dominant_fraction = float(stats[0].fraction)
        image_record = HiFRDImage(
            path=item.path, object_id=item.object_id or "input-0",
            width=metadata["width"], height=metadata["height"],
            source_band_count=metadata["source_band_count"], stored_dtypes=metadata["stored_dtypes"],
            source_crs=metadata["source_crs"], source_crs_wkt=metadata["source_crs_wkt"],
            affine=metadata["affine"], georeferenced=metadata["georeferenced"],
            valid_pixels=total,
        )
        segmentation = HiFRDSegmentation(
            input_index=0, object_id=image_record.object_id, path=image_record.path,
            class_pixels=stats, roof_pixel_count=roof_pixels,
            dominant_class_index=dominant, dominant_class_name=HIFRD_CLASSES[dominant],
            dominant_fraction=dominant_fraction,
        )
        processing = run.path / "processing.json"
        write_json(processing, {
            "model_id": MODEL_ID,
            "label_set_id": "hifrd-roof-material-4-v1",
            "ensemble_members": 5,
            "tile_size": 512,
            "overlap": 256,
            "class_names": list(HIFRD_CLASSES),
            "scientific_limits": "RGB appearance segmentation only; background and roof materials are not instance identities or verified construction materials.",
        })
        artifacts = [
            run.artifact("classification_raster", class_path, "image/tiff"),
            run.artifact("probability_raster", probability_path, "image/tiff"),
            run.artifact("processing", processing, "application/json"),
        ]
        device_actual = "cpu" if device.type == "cpu" else f"cuda:{device.index or 0}"
        gpu_name = __import__("torch").cuda.get_device_name(device) if device.type == "cuda" else None
        run.audit(model=model_descriptor("HiFRD-SegFormer", assets, MODEL_ID, MODEL_VERSION),
                  runtime=RuntimeInfo(
                      device_requested=request.device, device_actual=device_actual, gpu_name=gpu_name,
                      elapsed_seconds=time.perf_counter() - started, model_loads=_MODEL_LOADS,
                  ))
        response = HiFRDResponse(
            run_id=run_id, inputs=request.inputs,
            result=HiFRDResult(images=[image_record], segmentations=[segmentation],
                               total_count=1, returned_count=1),
            warnings=[
                "Scores are uncalibrated softmax probabilities from a fixed four-class closed set.",
                "Material classes describe visible roofing appearance; they do not prove construction materials or structural condition.",
                "Only training samples and masks are published by the upstream repository; full raw scene coverage is not distributed.",
            ],
        )
        return run.complete(response, "segmentations", request.preview_limit, artifacts)
    except Exception as error:
        run.fail(error_info(error, assets))
        raise
    finally:
        if acquired:
            _LOCK.release()


OPERATION = Operation(
    "hifrd_segformer_segment_roof_materials", "HiFRD-SegFormer 屋顶材料分割",
    "Segment a single RGB aerial image into background, PV-installed roof, metal pitched roof and "
    "non-metal flat roof classes using a frozen five-fold HiFRD-SegFormer ensemble. Returns a class "
    "raster, per-class probabilities and aggregate pixel statistics. It does not identify roof instances, "
    "detect buildings or verify physical construction materials.",
    HiFRDRequest, HiFRDResponse, _handler,
)


def segment_roof_materials(**arguments):
    return OPERATION.execute(arguments).model_dump(mode="json")


def execute(arguments, *, assets=None, cancel=None):
    return OPERATION.execute(arguments, assets=assets, cancel=cancel).model_dump(mode="json")
