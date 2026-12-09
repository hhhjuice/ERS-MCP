"""Public v4 API with a fixed semantic ship vocabulary."""
import time
from rs_tool_contracts.execution import RunFiles, ToolFailure, check_cancelled, error_info
from rs_tool_contracts.models import (DEFAULT_SHIP_MODEL, ClassificationResult, ModelDescriptor, ModelInfo, ModelListRequest, ModelListResponse,
                                    ModelListResult, RuntimeInfo, ShipClassificationRequest, ShipClassificationResponse)
from rs_tool_contracts.protocol import Operation
from .registry import get_spec


def model_info(spec, assets, include_labels=False):
    return ModelInfo(model_id=spec["model_id"], model_version=spec["model_version"],
        label_set_id=spec["label_set_id"], label_semantics=spec["label_semantics"], num_classes=spec["num_classes"],
        checkpoint_sha256=spec["checkpoint_sha256"], labels_sha256=spec["labels_sha256"],
        checkpoint_asset=assets.reference(spec["checkpoint_path"]), available=spec.get("available", True),
        classes=spec["classes"] if include_labels else None)


def list_handler(request, assets, run_id, cancel):
    spec = get_spec(DEFAULT_SHIP_MODEL, repo=assets.roots["repo"])
    return ModelListResponse(run_id=run_id, result=ModelListResult(model=ModelDescriptor(
        model_id=DEFAULT_SHIP_MODEL, label_set_id=spec["label_set_id"], classes=spec["classes"])))


def classify_handler(request, assets, run_id, cancel):
    from .inference import classify_ships as infer
    from .device import resolve_device
    from PIL import Image
    import torch
    started = time.perf_counter()
    spec = get_spec(DEFAULT_SHIP_MODEL, repo=assets.roots["repo"])
    resolve_device(request.device)
    images = []
    for index, asset in enumerate(request.inputs):
        check_cancelled(cancel)
        path = assets.resolve_input(asset.path, must_exist=True)
        with Image.open(path) as image:
            bits = getattr(image, "tag_v2", {}).get(258, (8,))
            bits = (bits,) if isinstance(bits, int) else bits
            with path.open("rb") as stream:
                header = stream.read(25)
            png_16 = header[:8] == b"\x89PNG\r\n\x1a\n" and len(header) > 24 and header[24] != 8
            if image.mode != "RGB" or any(bit != 8 for bit in bits) or png_16:
                raise ValueError(f"inputs[{index}] must be three-channel uint8 RGB; convert it explicitly upstream")
        images.append({"image_path": str(path), "object_id": asset.object_id or f"{run_id}:{index:06d}"})
    run = RunFiles(assets, "p2net", run_id, request.output_dir, cancel)
    try:
        raw = infer(images, model_id=spec["model_id"], device=request.device, top_k=request.top_k,
                    batch_size=request.batch_size, cancel=cancel, repo=assets.roots["repo"])
        predictions = [{**{k: v for k, v in row.items() if k != "image_path"}, "path": asset.path}
                       for row, asset in zip(raw["predictions"], request.inputs)]
        result = ClassificationResult(label_set_id=spec["label_set_id"], total_count=len(predictions),
                                      returned_count=len(predictions), predictions=predictions)
        response = ShipClassificationResponse(
            run_id=run_id,
            inputs=request.inputs,
            model=model_info(spec, assets),
            runtime=RuntimeInfo(
                device_requested=request.device,
                device_actual=raw["device"],
                gpu_name=raw["gpu"],
                elapsed_seconds=time.perf_counter() - started,
                cpu_threads=torch.get_num_threads(),
            ),
            result=result,
        )
        if spec["label_semantics"] == "opaque":
            response.warnings.append("Category semantics are unverified; opaque category names do not identify specific ship types.")
        return run.complete(response, "predictions", request.preview_limit)
    except Exception as error:
        run.fail(error_info(error, assets))
        raise


OPERATIONS = [
    Operation("p2net_list_models", "P²Net 模型查询",
        "Return the complete ordered 42-class semantic ship vocabulary of the fixed deployed P2Net model. Classification is closed-set and scores are uncalibrated.",
        ModelListRequest, ModelListResponse, list_handler, read_only=True),
    Operation("p2net_classify_ships", "P²Net 船舶细粒度分类",
        "Classify localized single-ship uint8 RGB crops from any source, using local absolute paths or data_root-relative paths. No localization or open-set rejection. Uses the fixed 42-class vocabulary; scores are uncalibrated softmax. Preserves object IDs; returns bounded previews and full artifacts.",
        ShipClassificationRequest, ShipClassificationResponse, classify_handler),
]


def classify_ships(**arguments):
    return OPERATIONS[1].execute(arguments).model_dump(mode="json")


def list_models(**arguments):
    return OPERATIONS[0].execute(arguments).model_dump(mode="json")
