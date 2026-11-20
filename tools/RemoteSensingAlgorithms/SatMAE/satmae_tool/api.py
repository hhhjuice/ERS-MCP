"""One inference handler shared by Python, CLI and the managed MCP backend."""
from __future__ import annotations

import threading
import time

from rs_tool_contracts.execution import RunFiles, ToolFailure, check_cancelled, digest, error_info
from rs_tool_contracts.method_runtime import model_descriptor, read_weight_manifest, verify_weights
from rs_tool_contracts.models import ClassScore, Classification, ClassificationResult, ModelListRequest, RuntimeInfo
from rs_tool_contracts.protocol import Operation
from rs_tool_contracts.paths import method_weights_dir
from .contracts import (DEFAULT_SATMAE_MODEL, SATMAE_MODEL_CLASSES, SatmaeModelListResponse, SatmaeModelListResult,
                        SatmaeModelSummary, SceneClassificationRequest,
                        SceneClassificationResponse)
from .runtime import parse_timestamp
from .device import select_device

METHOD_NAME = "SatMAE"
MODEL_VERSION = "upstream-finetune-vit-1.0.0"
LABEL_SET_ID = "functional-land-use-62-opaque-v1"
CLASS_NAMES = [f"class-{index:02d}" for index in range(62)]
CHECKPOINT_ROLES = {"checkpoint-fmow-rgb", "checkpoint-fmow-temporal"}
PROFILE_ROLES = {"satmae-fmow-rgb-v1": "checkpoint-fmow-rgb", "satmae-fmow-temporal-v1": "checkpoint-fmow-temporal"}
PROFILE_FILES = {"satmae-fmow-rgb-v1": "fmow_rgb_finetune.pth", "satmae-fmow-temporal-v1": "fmow_temporal_finetune.pth"}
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
    for model_id, classes in SATMAE_MODEL_CLASSES.items():
        role = PROFILE_ROLES[model_id]
        item = components.get(role)
        models.append(SatmaeModelSummary(
            model_id=model_id, model_version=MODEL_VERSION, label_set_id=LABEL_SET_ID,
            num_classes=classes,
            available=bool(item and (method_weights_dir(METHOD_NAME, repo=assets.roots["repo"]) / item["file"]).is_file())))
    return SatmaeModelListResponse(run_id=run_id, result=SatmaeModelListResult(
        default_model_id=DEFAULT_SATMAE_MODEL, total_count=len(models), models=models),
        warnings=["Class names are positional placeholders; upstream ships no in-repo class-name table (opaque)."])


def _get_model(device, model_id, repo):
    global _LOADS
    components = verify_weights(METHOD_NAME, repo=repo)
    if set(components) != CHECKPOINT_ROLES:
        raise ToolFailure("MODEL_ASSET_ERROR", "Model deployment components do not match this inference profile")
    key = (str(device), model_id, digest(method_weights_dir(METHOD_NAME, repo=repo) / "manifest.json"))
    if key not in _MODELS:
        _MODELS.clear()
        from .runtime import SatmaeClassifier
        _MODELS[key] = SatmaeClassifier(model_id, components[PROFILE_ROLES[model_id]], device)
        _LOADS += 1
    return _MODELS[key]


def _read_image(path, index):
    from PIL import Image

    try:
        image = Image.open(path)
        image.load()
    except Exception as error:
        raise ToolFailure("INVALID_INPUT", f"inputs[{index}] could not be decoded: {error}")
    if image.mode != "RGB":
        image = image.convert("RGB")
    return image


def _temporal_series(request):
    """Group inputs into temporal samples by object_id (first-appearance order)."""
    series, order, index = {}, [], 0
    for position, asset in enumerate(request.inputs):
        key = asset.object_id or f"input-{position:06d}"
        if key not in series:
            series[key] = []
            order.append((key, asset, position))
        series[key].append((position, asset))
    samples = []
    for key, primary, position in order:
        entries = series[key]
        if len(entries) > 3:
            raise ToolFailure("INVALID_INPUT",
                              f"inputs grouped under object_id '{key}' exceed the native three-image series limit")
        images = [{"position": position, "asset": asset} for position, asset in entries]
        samples.append({"key": key, "primary": primary, "position": position, "images": images})
    return samples


def classify_handler(request: SceneClassificationRequest, assets, run_id, cancel):
    global _LOADS
    started = time.perf_counter()
    device, fallback_reason = select_device(request.device, cancel)
    import torch

    torch.set_num_threads(4)
    temporal = request.model_id == "satmae-fmow-temporal-v1"
    if temporal:
        samples = _temporal_series(request)
        for sample in samples:
            for entry in sample["images"]:
                check_cancelled(cancel)
                asset = entry["asset"]
                entry["stamp"] = parse_timestamp(asset.timestamp)
                entry["image"] = _read_image(assets.resolve(asset.path, must_exist=True), entry["position"])
        units = [(sample["primary"], sample["images"]) for sample in samples]
    else:
        units = []
        for position, asset in enumerate(request.inputs):
            check_cancelled(cancel)
            units.append((asset, [{"image": _read_image(assets.resolve(asset.path, must_exist=True), position),
                                   "asset": asset, "position": position}]))
    run = RunFiles(assets, "satmae", run_id, request.output_dir, cancel)
    try:
        predictions = []
        with _LOCK:
            model = _get_model(device, request.model_id, assets.roots["repo"])
            for primary, entries in units:
                check_cancelled(cancel)
                if temporal:
                    scores = model.predict_temporal([(entry["image"], entry["stamp"]) for entry in entries])
                    object_id = primary.object_id or f"input-{entries[0]['position']:06d}"
                    path = primary.path
                else:
                    scores = model.predict_rgb(entries[0]["image"])
                    object_id = primary.object_id or f"input-{entries[0]['position']:06d}"
                    path = primary.path
                if scores.shape != (62,) or not (scores >= 0).all() or abs(float(scores.sum()) - 1.0) > 1e-3:
                    raise ToolFailure("INFERENCE_FAILED", "The model did not produce a valid 62-class distribution")
                order = scores.argsort()[::-1][: request.top_k]
                predictions.append(Classification(
                    object_id=object_id, path=path, class_index=int(order[0]), class_name=CLASS_NAMES[int(order[0])],
                    confidence=float(scores[int(order[0])]),
                    top_k=[ClassScore(class_index=int(index), class_name=CLASS_NAMES[int(index)],
                                      confidence=float(scores[int(index)])) for index in order]))
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        warnings = ["Class indices follow the model's fixed 62-class functional system; upstream ships no verified "
                    "in-repo name table, so labels are opaque positional placeholders.",
                    "Scores are uncalibrated softmax; functional-class prediction does not verify real-world use."]
        if fallback_reason:
            fallback_reason = assets.redact(fallback_reason)
            warnings.append(f"Automatic device selection used CPU. {fallback_reason}")
        if temporal:
            warnings.append("Temporal samples group inputs sharing an object_id (max three images, caller order); "
                            "a single image is replicated across time slots following the native fallback.")
        run.audit(model=model_descriptor(METHOD_NAME, assets, request.model_id, MODEL_VERSION),
                  device_fallback_reason=fallback_reason,
                  runtime=RuntimeInfo(device_requested=request.device, device_actual=str(device),
                gpu_name=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                elapsed_seconds=time.perf_counter() - started, cpu_threads=torch.get_num_threads(), model_loads=_LOADS))
        response = SceneClassificationResponse(run_id=run_id, inputs=request.inputs,
            result=ClassificationResult(label_set_id=LABEL_SET_ID, total_count=len(predictions),
                                        returned_count=len(predictions), predictions=predictions),
            warnings=warnings)
        return run.complete(response, "predictions", request.preview_limit)
    except Exception as error:
        run.fail(error_info(error, assets))
        raise


OPERATIONS = [
    Operation("satmae_list_models", "SatMAE 模型查询",
        "List the frozen SatMAE functional-class profiles (single-image RGB ViT-B and temporal ViT-L). Class names are "
        "positional placeholders because upstream ships no in-repo name table; the label system is opaque. "
        "available reports file presence only. Read-only.",
        ModelListRequest, SatmaeModelListResponse, list_handler, read_only=True),
    Operation("satmae_classify_scene", "SatMAE 场景功能分类",
        "Classify scene images into the frozen 62-class functional system of the selected SatMAE checkpoint, using "
        "logical assets. The temporal profile groups inputs sharing an object_id into one series of up to three "
        "images (a single image is replicated per the native fallback); the RGB profile treats every input "
        "independently. Scores are uncalibrated softmax over a closed set; no open-set rejection. "
        "Returns bounded prediction previews and complete artifacts.",
        SceneClassificationRequest, SceneClassificationResponse, classify_handler),
]


def execute(arguments, *, assets=None, cancel=None):
    return OPERATIONS[1].execute(arguments, assets=assets, cancel=cancel).model_dump(mode="json")


def classify_scene(**arguments):
    return execute(arguments)


def list_models(**arguments):
    return OPERATIONS[0].execute(arguments).model_dump(mode="json")
