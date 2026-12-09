"""One inference handler shared by Python, CLI and managed MCP backend."""
from __future__ import annotations

import time
import threading

import rasterio

from rs_tool_contracts.execution import RunFiles, ToolFailure, check_cancelled, digest, error_info, write_json
from rs_tool_contracts.imagery import read_rgb
from rs_tool_contracts.method_runtime import model_descriptor, verify_weights
from rs_tool_contracts.models import ClassScore, RuntimeInfo
from rs_tool_contracts.paths import method_weights_dir
from rs_tool_contracts.protocol import Operation
from .contracts import MaterialPrediction, RoofMaterialImage, RoofMaterialRequest, RoofMaterialResponse, RoofMaterialResult
from .runtime import CLASS_NAMES, BRIGHTNESS_MAX, BRIGHTNESS_MIN, RoofMaterialEnsemble

MODEL_ID = "roofmaterial-namur-ensemble-v1"
MODEL_VERSION = "1.0.0"
_LOCK = threading.RLock()
_ENGINES = {}
_MODEL_LOADS = 0


def _handler(request, assets, run_id, cancel):
    global _MODEL_LOADS
    started = time.perf_counter()
    arrays, images = [], []
    for index, item in enumerate(request.inputs):
        check_cancelled(cancel)
        path = assets.resolve_input(item.path, must_exist=True)
        array, geometry = read_rgb(path, item.path, item.object_id or f"input-{index}", required_shape=(64, 64))
        with rasterio.open(path) as source:
            dtypes = list(source.dtypes[:3])
        arrays.append(array)
        images.append(RoofMaterialImage(
            path=geometry.path, object_id=geometry.object_id, width=geometry.width, height=geometry.height,
            source_channels=geometry.source_channels if hasattr(geometry, "source_channels") else 3,
            stored_dtypes=dtypes, median_brightness=0.0, brightness_in_training_domain=True,
            valid_pixels=geometry.valid_pixels, observation_status=geometry.observation_status,
            source_crs=geometry.source_crs, source_crs_wkt=geometry.source_crs_wkt, affine=geometry.affine,
            georeferenced=geometry.georeferenced, georeference_note=geometry.georeference_note,
        ))
    components = verify_weights("RoofMaterial", repo=assets.roots["repo"])
    expected = {f"ensemble_{index:02d}" for index in range(1, 13)}
    if set(components) != expected:
        raise ToolFailure("MODEL_ASSET_ERROR", "Unexpected rooftop-material ensemble component roles")
    device_requested = request.device
    root = method_weights_dir("RoofMaterial", repo=assets.roots["repo"])
    key = (device_requested, str(root), digest(root / "manifest.json"))
    run = RunFiles(assets, "roofmaterial", run_id, request.output_dir, cancel)
    acquired = False
    try:
        while not _LOCK.acquire(timeout=0.1):
            check_cancelled(cancel)
        acquired = True
        check_cancelled(cancel)
        if key not in _ENGINES:
            _ENGINES[key] = RoofMaterialEnsemble(device_requested, components)
            _MODEL_LOADS += 1
        engine = _ENGINES[key]
        device_actual = "cpu" if engine.device_name == "/CPU:0" else engine.device_name.replace("/GPU:", "cuda:")
        predictions, warnings = [], []
        for index, (array, metadata) in enumerate(zip(arrays, images)):
            check_cancelled(cancel)
            _, brightness = engine.preprocess(array)
            in_domain = BRIGHTNESS_MIN < brightness < BRIGHTNESS_MAX
            images[index] = metadata.model_copy(update={
                "median_brightness": brightness, "brightness_in_training_domain": in_domain,
            })
            if metadata.observation_status == "unobservable":
                warnings.append(f"UNOBSERVABLE_INPUT: input {index} has no valid pixels; inference was skipped.")
                continue
            probability = engine.predict(array)
            if probability.shape != (12,) or not (probability >= 0).all():
                raise ToolFailure("INFERENCE_FAILED", "The ensemble returned an invalid probability vector")
            scores = [ClassScore(class_index=class_index, class_name=name, confidence=float(value))
                      for class_index, (name, value) in enumerate(zip(CLASS_NAMES, probability))]
            label_index = int(probability.argmax())
            predictions.append(MaterialPrediction(
                input_index=index, object_id=metadata.object_id, path=metadata.path,
                label_index=label_index, label_name=CLASS_NAMES[label_index],
                confidence=float(probability[label_index]), class_scores=scores, ensemble_members=12,
            ))
            if not in_domain:
                warnings.append(f"BRIGHTNESS_OUT_OF_DOMAIN: input {index} median brightness {brightness:.3f} is outside the training range (0.2, 0.9); treat the material prediction as weak evidence.")
        processing_file = run.path / "processing.json"
        write_json(processing_file, {
            "model_id": MODEL_ID,
            "label_set_id": "namur-roof-material-12-v1",
            "ensemble_members": 12,
            "input_shape": [64, 64],
            "input_channel_order_used_by_model": "BGR as in upstream training loader",
            "preprocessing": "per-channel CLAHE, brightness check, /255 normalization, HOG anisotropy rotation",
            "brightness_training_range": [BRIGHTNESS_MIN, BRIGHTNESS_MAX],
            "class_names": CLASS_NAMES,
            "scientific_limits": "Visible material proxy classification only; no roof detection, material composition assay, condition assessment or calibrated probability.",
        })
        artifact = run.artifact("processing", processing_file, "application/json")
        response = RoofMaterialResponse(
            run_id=run_id,
            inputs=request.inputs,
            model=model_descriptor("RoofMaterial", assets, MODEL_ID, MODEL_VERSION),
            runtime=RuntimeInfo(
                device_requested=device_requested,
                device_actual=device_actual,
                gpu_name=getattr(engine, "gpu_name", None),
                elapsed_seconds=time.perf_counter() - started,
                cpu_threads=None,
                peak_cuda_memory_bytes=None,
                model_loads=_MODEL_LOADS,
            ),
            result=RoofMaterialResult(images=images, predictions=predictions,
                                      total_count=len(images), returned_count=len(predictions)),
            warnings=["Scores are uncalibrated softmax outputs from a fixed 12-class closed set.",
                      "Material labels describe visible roofing appearance, not verified chemical composition.",
                      *warnings],
        )
        return run.complete(response, "predictions", request.preview_limit, [artifact])
    except Exception as error:
        run.fail(error_info(error, assets))
        raise
    finally:
        if acquired:
            _LOCK.release()


OPERATION = Operation(
    "roofmaterial_classify_materials", "屋顶材料 12 类集成分类",
    "Classify a 64x64 RGB roof-surface patch into a fixed twelve-class visible material vocabulary using "
    "a twelve-member CNN ensemble. The upstream recipe uses per-channel CLAHE, HOG-based anisotropy rotation "
    "and a BGR input order. Returns all class probabilities and the ensemble argmax. It does not detect roofs, "
    "measure chemical composition, grade condition or provide calibrated confidence.",
    RoofMaterialRequest, RoofMaterialResponse, _handler,
)


def classify_materials(**arguments):
    return OPERATION.execute(arguments).model_dump(mode="json")


def execute(arguments, *, assets=None, cancel=None):
    return OPERATION.execute(arguments, assets=assets, cancel=cancel).model_dump(mode="json")
