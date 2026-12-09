"""One inference handler shared by Python, CLI and the managed MCP backend."""
from __future__ import annotations

import threading
import time

import torch

from rs_tool_contracts.execution import RunFiles, ToolFailure, check_cancelled, digest, error_info
from rs_tool_contracts.method_runtime import model_descriptor, read_weight_manifest, select_device, verify_weights
from rs_tool_contracts.models import ModelListRequest, RuntimeInfo
from rs_tool_contracts.protocol import Operation
from rs_tool_contracts.paths import method_weights_dir
from .contracts import (DEFAULT_SGG_MODEL, SceneGraphImage, SceneGraphRequest, SceneGraphResponse, SceneGraphResult,
                        SggModelListResponse, SggModelListResult, SggModelSummary, Triple)

METHOD_NAME = "SGGToolkit"
MODEL_ID = DEFAULT_SGG_MODEL
MODEL_VERSION = "upstream-rpcm-hbb-sgdet-1.0.0"
CHECKPOINT_ROLES = {"checkpoint-sgg-hbb", "detector-hbb", "glove-embeddings", "dataset-statistics",
                    "pruning-autoencoder-hbb", "pruning-autoencoder-obb"}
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
    item = components.get("checkpoint-sgg-hbb")
    model = SggModelSummary(
        model_id=MODEL_ID, model_version=MODEL_VERSION, label_set_id="star-objects-relations-opaque-v1",
        num_classes=48,
        available=bool(item and (method_weights_dir(METHOD_NAME, repo=assets.roots["repo"]) / item["file"]).is_file()))
    return SggModelListResponse(run_id=run_id, result=SggModelListResult(
        default_model_id=DEFAULT_SGG_MODEL, total_count=1, models=[model]),
        warnings=["The compiled STAR engine runs on CUDA devices only in this package version.",
                  "Object and relation vocabularies are opaque positional names pending acceptance review."])


def _get_model(device, repo):
    global _LOADS
    components = verify_weights(METHOD_NAME, repo=repo)
    if set(components) != CHECKPOINT_ROLES:
        raise ToolFailure("MODEL_ASSET_ERROR", "Model deployment components do not match this inference profile")
    key = (str(device), digest(method_weights_dir(METHOD_NAME, repo=repo) / "manifest.json"))
    if key not in _MODELS:
        _MODELS.clear()
        from .runtime import RpcmSceneGraphPredictor
        _MODELS[key] = RpcmSceneGraphPredictor(components, device)
        _LOADS += 1
    return _MODELS[key]


def _read_image(path, index):
    from PIL import Image

    try:
        image = Image.open(path)
        image.load()
    except Exception as error:
        raise ToolFailure("INVALID_INPUT", f"inputs[{index}] could not be decoded: {error}")
    return image.convert("RGB")


def predict_handler(request: SceneGraphRequest, assets, run_id, cancel):
    global _LOADS
    started = time.perf_counter()
    device_requested = request.device
    images, metadata = [], []
    for index, asset in enumerate(request.inputs):
        check_cancelled(cancel)
        path = assets.resolve_input(asset.path, must_exist=True)
        image = _read_image(path, index)
        images.append(image)
        metadata.append({"path": asset.path, "object_id": asset.object_id or f"input-{index:06d}",
                         "width": image.width, "height": image.height})
    run = RunFiles(assets, "sgg", run_id, request.output_dir, cancel)
    try:
        triples = []
        with _LOCK:
            device = select_device(device_requested)
            model = _get_model(device, assets.roots["repo"])
            for index, image in enumerate(images):
                check_cancelled(cancel)
                for triple_index, row in enumerate(model.predict(image, request.score_threshold)):
                    triples.append(Triple(
                        triple_id=f"input-{index:06d}:triple-{triple_index:06d}", input_index=index,
                        subject_object_id=metadata[index]["object_id"], object_object_id=metadata[index]["object_id"],
                        subject_class=row["subject_class"], object_class=row["object_class"],
                        predicate=row["predicate"], score=row["score"],
                        subject_box_xyxy=row["subject_box_xyxy"], object_box_xyxy=row["object_box_xyxy"]))
        images_meta = [SceneGraphImage(
            path=row["path"], object_id=row["object_id"], width=row["width"], height=row["height"], dtype="uint8",
            georeferenced=False) for row in metadata]
        response = SceneGraphResponse(
            run_id=run_id,
            inputs=request.inputs,
            model=model_descriptor(METHOD_NAME, assets, MODEL_ID, MODEL_VERSION),
            runtime=RuntimeInfo(
                device_requested=device_requested,
                device_actual=str(device),
                gpu_name=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                elapsed_seconds=time.perf_counter() - started,
                model_loads=_LOADS,
            ),
            result=SceneGraphResult(images=images_meta, triples=triples, total_count=len(triples),
                                    returned_count=len(triples)),
            warnings=["Object and relation vocabularies are opaque positional names pending acceptance review.",
                      "SGDet scores are uncalibrated; prior-relation bias is not image evidence.",
                      "Boxes are continuous input-pixel rectangles; they are not footprints or 3-D geometry."],
        )
        return run.complete(response, "triples", request.preview_limit)
    except Exception as error:
        run.fail(error_info(error, assets))
        raise


OPERATIONS = [
    Operation("sgg_list_models", "SGG-ToolKit 模型查询",
        "List the frozen RPCM HBB SGDet scene-graph profile (48 object classes, 58 relation classes, CUDA only). "
        "available reports file presence only. Read-only.",
        ModelListRequest, SggModelListResponse, list_handler, read_only=True),
    Operation("sgg_predict_scene_graph", "SGG 场景图预测",
        "Predict subject-predicate-object scene-graph triples from a large RGB scene image with the frozen RPCM HBB "
        "SGDet checkpoint, accepting local absolute paths or data_root-relative paths (including data/... and "
        "outputs/...). Boxes are continuous input pixels; object and relation names are "
        "opaque positional placeholders pending acceptance review; SGDet scores are uncalibrated. The compiled STAR "
        "engine runs on CUDA devices only.",
        SceneGraphRequest, SceneGraphResponse, predict_handler),
]


def execute(arguments, *, assets=None, cancel=None):
    return OPERATIONS[1].execute(arguments, assets=assets, cancel=cancel).model_dump(mode="json")


def predict_scene_graph(**arguments):
    return execute(arguments)


def list_models(**arguments):
    return OPERATIONS[0].execute(arguments).model_dump(mode="json")
