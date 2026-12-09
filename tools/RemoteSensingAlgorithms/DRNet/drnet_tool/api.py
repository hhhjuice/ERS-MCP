"""Public v4 contract over the numeric DRNet inference engine."""
import hashlib
import json
import time
from rs_tool_contracts.execution import RunFiles, error_info, write_json
from rs_tool_contracts.models import DetectionResult, ModelInfo, OrientedDetectionRequest, OrientedDetectionResponse, RuntimeInfo
from rs_tool_contracts.protocol import Operation
from rs_tool_contracts.method_runtime import weight_components
from .runtime import Detector, select_device
from .taxonomy import CLASSES, ONTOLOGY_VERSION

DETECTOR = Detector()


def detect_handler(request, assets, run_id, cancel):
    started = time.perf_counter()
    path = assets.resolve_input(request.inputs[0].path, must_exist=True)
    select_device(request.device)
    run = RunFiles(assets, "drnet", run_id, request.output_dir, cancel)
    try:
        raw = DETECTOR.detect(str(path), request.device, request.score_threshold,
            str(run.path.parent), request.visualize, cancel=cancel, assets=assets, run_id=run_id, publish_success=False,
            input_reference=request.inputs[0].path)
        full = json.loads((run.path / "predictions.json").read_text())
        # Model labels and public benchmark elements are independent ontologies.
        for detection in full["detections"]:
            detection["label_id"] = detection.pop("element_id")
        keys = ("image", "box_convention", "total_count", "class_counts", "parent_counts", "score_threshold",
                "tile_size", "overlap", "merge_nms_iou", "tile_count", "inferred_tiles", "skipped_nodata_tiles")
        result = DetectionResult(**{key: raw[key] for key in keys}, returned_count=raw["total_count"], detections=full["detections"])
        weights, components = weight_components("DRNet", repo=assets.roots["repo"])
        checkpoint = components[0]
        model = ModelInfo(model_id="drnet-oriented-objects-v1", model_version="epoch_12",
            label_set_id=ONTOLOGY_VERSION, label_semantics="semantic", num_classes=37, checkpoint_sha256=checkpoint["sha256"],
            checkpoint_asset=assets.reference(weights / checkpoint["file"]),
            labels_sha256=hashlib.sha256(json.dumps({"label_set_id": ONTOLOGY_VERSION, "classes": CLASSES}, sort_keys=True).encode()).hexdigest())
        runtime = RuntimeInfo(device_requested=request.device, device_actual=raw["device"], gpu_name=raw["gpu_name"],
            elapsed_seconds=time.perf_counter() - started, cpu_threads=raw["cpu_threads"],
            peak_cuda_memory_bytes=raw["peak_cuda_memory_bytes"], model_loads=raw["model_loads"])
        response = OrientedDetectionResponse(run_id=run_id, inputs=request.inputs, model=model, runtime=runtime,
            result=result, warnings=raw["warnings"])
        extras = []
        for key, media in (("native_predictions", "application/json"), ("geojson", "application/geo+json"), ("visualization", "image/png")):
            if raw["artifacts"][key]:
                if key == "visualization":
                    from PIL import Image
                    original = assets.resolve(raw["artifacts"][key])
                    preview = original.with_suffix(".png")
                    with Image.open(original) as image:
                        image.save(preview, format="PNG")
                    original.unlink()
                    raw["artifacts"][key] = assets.reference(preview)
                if key == "geojson":
                    path = assets.resolve(raw["artifacts"][key])
                    collection = json.loads(path.read_text())
                    for feature in collection["features"]:
                        properties = feature["properties"]
                        properties["label_id"] = properties.pop("element_id")
                    write_json(path, collection)
                extras.append(run.artifact(key, assets.resolve(raw["artifacts"][key]), media))
        processing = run.path / "processing.json"
        write_json(processing, {"run_id": run_id, "windows": full["windows"], "visualization_info": raw["visualization_info"]})
        extras.append(run.artifact("processing", processing, "application/json"))
        return run.complete(response, "detections", request.preview_limit, extras)
    except Exception as error:
        run.fail(error_info(error, assets))
        raise


OPERATION = Operation("drnet_detect_oriented_objects", "DRNet 细粒度旋转目标检测",
    "Detect 37 fine-grained object classes in optical scenes. Accepts one local image (absolute path or data_root-relative path) including RGB, RGBA, grayscale and decodable high-bit-depth files. Color decoding does not preserve quantitative sensor values. Returns original-pixel LE90 clockwise-radian boxes. Source masks provide quality metadata without filtering predictions; zero detections do not establish absence. Reliable affine georeferencing adds WGS84 GeoJSON; otherwise pixel results remain available. Five presentation parents are fixed mappings, not independent hierarchical decisions. Full structured and native class-ordered results are artifacts.",
    OrientedDetectionRequest, OrientedDetectionResponse, detect_handler)


def detect_oriented_objects(**arguments):
    return OPERATION.execute(arguments).model_dump(mode="json")
