"""MSTAR SCA-CoNet inference operation."""
from __future__ import annotations

import threading
import time

import numpy as np
from rs_tool_contracts.execution import RunFiles, check_cancelled, error_info, write_json
from rs_tool_contracts.method_runtime import model_descriptor, select_device, verify_weights
from rs_tool_contracts.models import ClassScore, RuntimeInfo
from rs_tool_contracts.protocol import Operation

from .contracts import MSTAR_CLASSES, MSTARImage, MSTARPrediction, MSTARRequest, MSTARResponse, MSTARResult
from .runtime import MSTAREngine

MODEL_ID = "mstar-sca-conet-soc10-v1"
MODEL_VERSION = "1.0.0"
_LOCK = threading.Lock()
_ENGINES = {}
_MODEL_LOADS = 0


def _handler(request, assets, run_id, cancel):
    global _MODEL_LOADS
    started = time.perf_counter()
    components = verify_weights("MSTAR-SCA-CoNet", repo=assets.roots["repo"])
    if set(components) != {"checkpoint"}:
        raise RuntimeError("MSTAR checkpoint manifest is incomplete")
    device = select_device(request.device)
    images, tensors = [], []
    run = RunFiles(assets, "mstar_sca_conet", run_id, request.output_dir, cancel)
    acquired = False
    try:
        for index, item in enumerate(request.inputs):
            check_cancelled(cancel)
            path = assets.resolve(item.path, must_exist=True)
            tensor, metadata = MSTAREngine.read_image(path)
            images.append(MSTARImage(
                path=item.path, object_id=item.object_id or f"input-{index}", **metadata,
            ))
            tensors.append(tensor)
        while not _LOCK.acquire(timeout=0.1):
            check_cancelled(cancel)
        acquired = True
        device_key = str(device)
        if device_key not in _ENGINES:
            _ENGINES[device_key] = MSTAREngine(device, components["checkpoint"])
            _MODEL_LOADS += 1
        engine = _ENGINES[device_key]
        predictions = []
        for index, tensor in enumerate(tensors):
            check_cancelled(cancel)
            probability = engine.predict(tensor)
            if probability.shape != (10,) or not np.isfinite(probability).all():
                raise RuntimeError("SCA-CoNet returned an invalid probability vector")
            scores = [ClassScore(class_index=i, class_name=name, confidence=float(v))
                      for i, (name, v) in enumerate(zip(MSTAR_CLASSES, probability))]
            label_index = int(probability.argmax())
            predictions.append(MSTARPrediction(
                input_index=index, object_id=images[index].object_id, path=images[index].path,
                label_index=label_index, label_name=MSTAR_CLASSES[label_index],
                confidence=float(probability[label_index]), class_scores=scores,
            ))
        processing = run.path / "processing.json"
        write_json(processing, {
            "model_id": MODEL_ID,
            "label_set_id": "mstar-soc-10-v1",
            "input_shape": [128, 128],
            "input_mode": "grayscale",
            "preprocessing": "Pillow convert L, bilinear resize to 128x128, scale to [0,1]",
            "classes": list(MSTAR_CLASSES),
            "scientific_limits": "Closed-set SAR chip classification; no target detection, deployment identity confirmation or calibrated probability.",
        })
        artifact = run.artifact("processing", processing, "application/json")
        device_actual = "cpu" if device.type == "cpu" else f"cuda:{device.index or 0}"
        gpu_name = __import__("torch").cuda.get_device_name(device) if device.type == "cuda" else None
        run.audit(model=model_descriptor("MSTAR-SCA-CoNet", assets, MODEL_ID, MODEL_VERSION),
                  runtime=RuntimeInfo(
                      device_requested=request.device, device_actual=device_actual, gpu_name=gpu_name,
                      elapsed_seconds=time.perf_counter() - started, model_loads=_MODEL_LOADS,
                  ))
        response = MSTARResponse(
            run_id=run_id, inputs=request.inputs,
            result=MSTARResult(images=images, predictions=predictions, total_count=len(images),
                               returned_count=len(predictions)),
            warnings=[
                "Scores are uncalibrated softmax outputs from a fixed ten-class closed set.",
                "Class names identify the model's training labels; they do not verify real-world target identity.",
            ],
        )
        return run.complete(response, "predictions", request.preview_limit, [artifact])
    except Exception as error:
        run.fail(error_info(error, assets))
        raise
    finally:
        if acquired:
            _LOCK.release()


OPERATION = Operation(
    "mstar_sca_conet_classify_targets", "MSTAR SAR 目标切片分类",
    "Classify one or more single-channel SAR target chips into the fixed ten-class MSTAR-SOC vocabulary. "
    "The tool resizes each chip to 128x128 and returns all class probabilities. It does not detect targets, "
    "confirm deployment identity or provide calibrated confidence.",
    MSTARRequest, MSTARResponse, _handler,
)


def classify_targets(**arguments):
    return OPERATION.execute(arguments).model_dump(mode="json")


def execute(arguments, *, assets=None, cancel=None):
    return OPERATION.execute(arguments, assets=assets, cancel=cancel).model_dump(mode="json")
