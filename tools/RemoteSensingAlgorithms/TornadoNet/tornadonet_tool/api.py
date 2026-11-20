"""TornadoNet single-image building damage detection operation."""
from __future__ import annotations

import csv
import threading
import time

from PIL import Image, ImageDraw
from rs_tool_contracts.execution import RunFiles, check_cancelled, error_info, write_json
from rs_tool_contracts.method_runtime import model_descriptor, select_device, verify_weights
from rs_tool_contracts.models import RuntimeInfo
from rs_tool_contracts.protocol import Operation

from .contracts import DamageDetection, TornadoImage, TornadoRequest, TornadoResponse, TornadoResult
from .runtime import TornadoEngine

MODEL_ID = "tornadonet-rtdetr-l-ordinal-ds0-ds4-v1"
MODEL_VERSION = "1.0.0"
_LOCK = threading.Lock()
_ENGINES = {}
_MODEL_LOADS = 0


def _write_preview(rgb, detections, path):
    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    for row in detections:
        x1, y1, x2, y2 = row.bbox_pixels
        draw.rectangle((x1, y1, x2, y2), outline=(255, 64, 32), width=max(2, image.width // 300))
        draw.text((x1 + 2, y1 + 2), f"{row.label_name} {row.confidence:.2f}", fill=(255, 255, 0))
    image.save(path)


def _handler(request, assets, run_id, cancel):
    global _MODEL_LOADS
    started = time.perf_counter()
    components = verify_weights("TornadoNet", repo=assets.roots["repo"])
    if set(components) != {"checkpoint"}:
        raise RuntimeError("TornadoNet checkpoint manifest is incomplete")
    device = select_device(request.device)
    run = RunFiles(assets, "tornadonet", run_id, request.output_dir, cancel)
    acquired = False
    try:
        while not _LOCK.acquire(timeout=0.1):
            check_cancelled(cancel)
        acquired = True
        device_key = str(device)
        if device_key not in _ENGINES:
            _ENGINES[device_key] = TornadoEngine(device, components["checkpoint"])
            _MODEL_LOADS += 1
        engine = _ENGINES[device_key]
        images, detections, preview_artifacts = [], [], []
        for index, item in enumerate(request.inputs):
            check_cancelled(cancel)
            path = assets.resolve(item.path, must_exist=True)
            rgb, metadata = engine.read_image(path)
            object_id = item.object_id or f"input-{index}"
            images.append(TornadoImage(path=item.path, object_id=object_id, **metadata))
            inferred = engine.predict(rgb, request.score_threshold)
            current = [
                DamageDetection(
                    input_index=index, object_id=object_id, path=item.path,
                    bbox_pixels=row["bbox_pixels"], label_index=row["label_index"],
                    label_name=row["label_name"], damage_level=row["damage_level"],
                    confidence=row["confidence"],
                ) for row in inferred
            ]
            detections.extend(current)
            preview = run.path / f"{path.stem}_preview.png"
            _write_preview(rgb, current, preview)
            preview_artifacts.append(run.artifact("preview", preview, "image/png"))
        counts = {}
        for row in detections:
            counts[row.label_name] = counts.get(row.label_name, 0) + 1
        csv_path = run.path / "predictions.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["input_index", "object_id", "path", "x1", "y1", "x2", "y2",
                             "label_index", "label_name", "damage_level", "confidence"])
            for row in detections:
                writer.writerow([row.input_index, row.object_id, row.path, *row.bbox_pixels,
                                 row.label_index, row.label_name, row.damage_level, row.confidence])
        processing = run.path / "processing.json"
        write_json(processing, {
            "model_id": MODEL_ID,
            "label_set_id": "tornadonet-ds0-ds4-v1",
            "class_names": ["DS1-Slight", "DS2-Moderate", "DS3-Extensive", "DS4-Complete", "DS0-Undamaged"],
            "image_size": 896,
            "score_threshold": request.score_threshold,
            "scientific_limits": "Detection scores are not calibrated probabilities; DS levels are ordinal appearance categories, not structural inspections.",
        })
        artifacts = [
            run.artifact("predictions_csv", csv_path, "text/csv"),
            run.artifact("processing", processing, "application/json"),
            *preview_artifacts,
        ]
        device_actual = "cpu" if device.type == "cpu" else f"cuda:{device.index or 0}"
        gpu_name = __import__("torch").cuda.get_device_name(device) if device.type == "cuda" else None
        run.audit(model=model_descriptor("TornadoNet", assets, MODEL_ID, MODEL_VERSION),
                  runtime=RuntimeInfo(
                      device_requested=request.device, device_actual=device_actual, gpu_name=gpu_name,
                      elapsed_seconds=time.perf_counter() - started, model_loads=_MODEL_LOADS,
                  ))
        response = TornadoResponse(
            run_id=run_id, inputs=request.inputs,
            result=TornadoResult(
                images=images, detections=detections, total_count=len(detections),
                returned_count=len(detections), class_counts=counts,
                score_threshold=request.score_threshold,
            ),
            warnings=[
                "Detection scores are uncalibrated and are not probabilities of structural condition.",
                "Zero detections do not establish that no damaged buildings are present.",
                "Street-view detections are two-dimensional boxes and do not provide building footprints.",
            ],
        )
        return run.complete(response, "detections", request.preview_limit, artifacts)
    except Exception as error:
        run.fail(error_info(error, assets))
        raise
    finally:
        if acquired:
            _LOCK.release()


OPERATION = Operation(
    "tornadonet_detect_building_damage", "TornadoNet 建筑损伤检测",
    "Detect buildings and classify visible tornado damage on one or more single-time RGB street-view "
    "images using the frozen ordinal RT-DETR TornadoNet checkpoint. Returns two-dimensional boxes and "
    "DS0-DS4 classes. It does not use pre-event imagery, provide calibrated probabilities, recover "
    "building footprints or substitute for a structural inspection.",
    TornadoRequest, TornadoResponse, _handler,
)


def detect_building_damage(**arguments):
    return OPERATION.execute(arguments).model_dump(mode="json")


def execute(arguments, *, assets=None, cancel=None):
    return OPERATION.execute(arguments, assets=assets, cancel=cancel).model_dump(mode="json")
