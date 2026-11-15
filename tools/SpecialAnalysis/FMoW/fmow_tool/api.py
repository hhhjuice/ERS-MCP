"""One inference handler shared by Python, CLI and the managed MCP backend."""
from __future__ import annotations

import threading
import time

import numpy as np

from rs_tool_contracts.execution import RunFiles, ToolFailure, check_cancelled, digest, error_info
from rs_tool_contracts.method_runtime import model_descriptor, read_weight_manifest, verify_weights
from rs_tool_contracts.models import ClassScore, Classification, ClassificationResult, ModelListRequest, RuntimeInfo
from rs_tool_contracts.protocol import Operation
from rs_tool_contracts.paths import method_weights_dir
from .contracts import (DEFAULT_FMOW_MODEL, FMOW_MODEL_CLASSES, FmowModelListResponse, FmowModelListResult,
                        FmowModelSummary, LandUseRequest, LandUseResponse)

METHOD_NAME = "FMoW"
MODEL_ID = DEFAULT_FMOW_MODEL
MODEL_VERSION = "upstream-densenet161-nometa-1.0.0"
LABEL_SET_ID = "fmow-functional-63-v1"
CHECKPOINT_ROLES = {"checkpoint-nometa"}
_LOCK = threading.RLock()
_MODELS = {}
_LOADS = 0

CATEGORY_NAMES = ['false_detection', 'airport', 'airport_hangar', 'airport_terminal', 'amusement_park', 'aquaculture',
                  'archaeological_site', 'barn', 'border_checkpoint', 'burial_site', 'car_dealership',
                  'construction_site', 'crop_field', 'dam', 'debris_or_rubble', 'educational_institution',
                  'electric_substation', 'factory_or_powerplant', 'fire_station', 'flooded_road', 'fountain',
                  'gas_station', 'golf_course', 'ground_transportation_station', 'helipad', 'hospital', 'interchange',
                  'lake_or_pond', 'lighthouse', 'military_facility', 'multi-unit_residential', 'nuclear_powerplant',
                  'office_building', 'oil_or_gas_facility', 'park', 'parking_lot_or_garage', 'place_of_worship',
                  'police_station', 'port', 'prison', 'race_track', 'railway_bridge', 'recreational_facility',
                  'impoverished_settlement', 'road_bridge', 'runway', 'shipyard', 'shopping_mall',
                  'single-unit_residential', 'smokestack', 'solar_farm', 'space_facility', 'stadium', 'storage_tank',
                  'surface_mine', 'swimming_pool', 'toll_booth', 'tower', 'tunnel_opening', 'waste_disposal',
                  'water_treatment_facility', 'wind_farm', 'zoo']


def _manifest_components(repo=None):
    return read_weight_manifest(METHOD_NAME, repo=repo)[1]["components"]


def list_handler(request, assets, run_id, cancel):
    try:
        components = {item["role"]: item for item in _manifest_components(assets.roots["repo"])}
    except Exception:
        components = {}
    item = components.get("checkpoint-nometa")
    model = FmowModelSummary(
        model_id=MODEL_ID, model_version=MODEL_VERSION, label_set_id=LABEL_SET_ID,
        num_classes=63,
        available=bool(item and (method_weights_dir(METHOD_NAME, repo=assets.roots["repo"]) / item["file"]).is_file()),
        classes=list(CATEGORY_NAMES))
    return FmowModelListResponse(run_id=run_id, result=FmowModelListResult(
        default_model_id=DEFAULT_FMOW_MODEL, total_count=1, models=[model]),
        warnings=["Metadata-fused and LSTM profiles are not part of this package version.",
                  "Label semantics mix facility function and appearance; prediction does not verify real-world use."])


def _get_model(device, repo):
    global _LOADS
    components = verify_weights(METHOD_NAME, repo=repo)
    if set(components) != CHECKPOINT_ROLES:
        raise ToolFailure("MODEL_ASSET_ERROR", "Model deployment components do not match this inference profile")
    key = (str(device), digest(method_weights_dir(METHOD_NAME, repo=repo) / "manifest.json"))
    if key not in _MODELS:
        _MODELS.clear()
        from .runtime import FmowClassifier
        _MODELS[key] = FmowClassifier(components["checkpoint-nometa"], device)
        _LOADS += 1
    return _MODELS[key]


def _read_image(path, index):
    from PIL import Image

    try:
        image = Image.open(path)
        image.load()
    except Exception as error:
        raise ToolFailure("INVALID_INPUT", f"inputs[{index}] could not be decoded: {error}")
    array = np.asarray(image.convert("RGB"), dtype=np.uint8)
    if array.ndim != 3 or array.shape[2] != 3:
        raise ToolFailure("INVALID_INPUT", f"inputs[{index}] is not decodable to three-channel RGB")
    return array


def _gpu_name(device_spec):
    import tensorflow as tf

    if device_spec.startswith("/GPU:"):
        return tf.config.list_physical_devices("GPU")[int(device_spec.split(":")[1])].name
    return None


def classify_handler(request: LandUseRequest, assets, run_id, cancel):
    global _LOADS
    started = time.perf_counter()
    arrays = []
    for index, asset in enumerate(request.inputs):
        check_cancelled(cancel)
        path = assets.resolve(asset.path, must_exist=True)
        arrays.append(_read_image(path, index))
    run = RunFiles(assets, "fmow", run_id, request.output_dir, cancel)
    try:
        predictions = []
        with _LOCK:
            model = _get_model(request.device, assets.roots["repo"])
            for index, array in enumerate(arrays):
                check_cancelled(cancel)
                scores = model.predict(array)
                if scores.shape != (63,) or not (scores >= 0).all() or abs(float(scores.sum()) - 1.0) > 1e-3:
                    raise ToolFailure("INFERENCE_FAILED", "The model did not produce a valid 63-class distribution")
                order = scores.argsort()[::-1][: request.top_k]
                predictions.append(Classification(
                    object_id=request.inputs[index].object_id or f"input-{index:06d}",
                    path=request.inputs[index].path,
                    class_index=int(order[0]), class_name=CATEGORY_NAMES[int(order[0])],
                    confidence=float(scores[int(order[0])]),
                    top_k=[ClassScore(class_index=int(i), class_name=CATEGORY_NAMES[int(i)],
                                      confidence=float(scores[int(i)])) for i in order]))
        run.audit(model=model_descriptor(METHOD_NAME, assets, MODEL_ID, MODEL_VERSION),
            runtime=RuntimeInfo(device_requested=request.device,
                device_actual="cuda:" + _gpu_name(model.device_spec).split(":")[-1] if _gpu_name(model.device_spec)
                else "cpu",
                gpu_name=_gpu_name(model.device_spec),
                elapsed_seconds=time.perf_counter() - started, model_loads=_LOADS))
        response = LandUseResponse(run_id=run_id, inputs=request.inputs,
            result=ClassificationResult(label_set_id=LABEL_SET_ID, total_count=len(predictions),
                                        returned_count=len(predictions), predictions=predictions),
            warnings=["Scores are uncalibrated softmax over a closed 63-class system including false_detection; no open-set "
                      "rejection. Functional prediction does not verify real-world use.",
                      "Only the no-metadata CNN profile is packaged; metadata-fused and temporal LSTM profiles are "
                      "not supported in this version."])
        return run.complete(response, "predictions", request.preview_limit)
    except Exception as error:
        run.fail(error_info(error, assets))
        raise


OPERATIONS = [
    Operation("fmow_list_models", "fMoW 基线模型查询",
        "List the frozen fMoW baseline profile packaged in this version (DenseNet-161, no metadata, 63 classes "
        "with semantic names including false_detection). available reports file presence only. Read-only.",
        ModelListRequest, FmowModelListResponse, list_handler, read_only=True),
    Operation("fmow_classify_land_use", "fMoW 场景功能分类基线",
        "Classify RGB AOI crops into the frozen 63-class system of the official fMoW DenseNet-161 "
        "baseline, using logical assets. Crops are resized to 224x224 and preprocessed exactly like the native test "
        "pipeline. Scores are uncalibrated softmax over a closed set; no open-set rejection. Returns bounded "
        "prediction previews and complete artifacts.",
        LandUseRequest, LandUseResponse, classify_handler),
]


def execute(arguments, *, assets=None, cancel=None):
    return OPERATIONS[1].execute(arguments, assets=assets, cancel=cancel).model_dump(mode="json")


def classify_land_use(**arguments):
    return execute(arguments)


def list_models(**arguments):
    return OPERATIONS[0].execute(arguments).model_dump(mode="json")
