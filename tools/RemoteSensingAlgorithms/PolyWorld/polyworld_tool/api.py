"""One handler for Python, CLI and MCP."""
from pathlib import Path
import threading
import time

from rs_tool_contracts.execution import RunFiles, check_cancelled, digest, error_info
from rs_tool_contracts.geometry import (BuildingPolygonRequest, BuildingPolygonResponse,
                                       BuildingPolygonResult, PolygonInstance, PolygonQuality)
from rs_tool_contracts.models import RuntimeInfo
from rs_tool_contracts.protocol import Operation
from rs_tool_contracts.paths import method_weights_dir

TOOL_DIR = Path(__file__).resolve().parents[1]
MODEL_ID = "polyworld-building-outline-single-v1"
MODEL_VERSION = "single-image-train-bn-reset-1.0.0"
_LOCK = threading.RLock()
_MODELS = {}
_LOADS = 0


def polygon_quality(points, width, height):
    from shapely.geometry import LinearRing, Polygon
    ring = LinearRing(points)
    return PolygonQuality(closed=bool(points and points[0] == points[-1]), self_intersects=not ring.is_simple,
        degenerate=len(set(points)) < 3 or Polygon(points).area == 0,
        touches_boundary=any(x <= 0 or y <= 0 or x >= width or y >= height for x, y in points),
        occlusion="unknown")


def _get_model(device, *, repo=None):
    global _LOADS
    from rs_tool_contracts.method_runtime import verify_weights
    from polyworld.core import PolyWorldExtractor
    paths = verify_weights("PolyWorld", repo=repo)
    if set(paths) != {"backbone", "segmentation_head", "matching"}:
        from rs_tool_contracts.execution import ToolFailure
        raise ToolFailure("MODEL_ASSET_ERROR", "Model deployment components do not match this inference profile")
    root = method_weights_dir("PolyWorld", repo=repo)
    key = (str(device), str(root), digest(root / "manifest.json"))
    if key not in _MODELS:
        _MODELS.clear()
        _MODELS[key] = PolyWorldExtractor(str(device), weight_paths=paths)
        _LOADS += 1
    return _MODELS[key]


def extract_handler(request, assets, run_id, cancel):
    import torch
    from rs_tool_contracts.imagery import read_rgb
    from rs_tool_contracts.method_runtime import model_descriptor, select_device
    started = time.perf_counter()
    device = select_device(request.device)
    torch.set_num_threads(4)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        # Memory-stat reset does not perform PyTorch's lazy CUDA initialization.
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(device)
    images, arrays = [], []
    for index, asset in enumerate(request.inputs):
        check_cancelled(cancel)
        image, metadata = read_rgb(assets.resolve_input(asset.path, must_exist=True), asset.path,
                                   asset.object_id or f"input-{index:06d}")
        images.append(metadata)
        arrays.append(image)
    run = RunFiles(assets, "polyworld", run_id, request.output_dir, cancel)
    try:
        instances = []
        with _LOCK:
            check_cancelled(cancel)
            model = _get_model(device, repo=assets.roots["repo"]) if any(m.observation_status == "observed" for m in images) else None
            for index, (array, metadata) in enumerate(zip(arrays, images)):
                check_cancelled(cancel)
                if metadata.observation_status == "unobservable":
                    continue
                polygons = model.predict_image(array)
                for polygon_index, flat in enumerate(polygons):
                    points = [(float(flat[i]) * metadata.width / 300,
                               float(flat[i + 1]) * metadata.height / 300)
                              for i in range(0, len(flat), 2)]
                    if points[0] != points[-1]:
                        points.append(points[0])
                    instances.append(PolygonInstance(
                        instance_id=f"input-{index:06d}:polygon-{polygon_index:06d}",
                        input_index=index, object_id=metadata.object_id, path=metadata.path,
                        polygon_pixels=points, quality_flags=polygon_quality(points, metadata.width, metadata.height)))
                images[index] = metadata.model_copy(update={"result_count": len(polygons)})
            check_cancelled(cancel)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            response = BuildingPolygonResponse(
                run_id=run_id,
                inputs=request.inputs,
                model=model_descriptor("PolyWorld", assets, MODEL_ID, MODEL_VERSION),
                runtime=RuntimeInfo(
                    device_requested=request.device,
                    device_actual=str(device),
                    gpu_name=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                    elapsed_seconds=time.perf_counter() - started,
                    cpu_threads=torch.get_num_threads(),
                    peak_cuda_memory_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
                    model_loads=_LOADS,
                ),
                result=BuildingPolygonResult(images=images, instances=instances,
                    total_count=len(instances), returned_count=len(instances)),
                warnings=["No native instance confidence; polygon holes and occlusion are not resolved.",
                          "Pixel geometry only; resizing does not add observed spatial detail."] +
                         (["One or more inputs are unobservable because all required RGB pixels are NoData; inference was skipped."]
                          if any(image.observation_status == "unobservable" for image in images) else []))
            return run.complete(response, "instances", request.preview_limit)
    except Exception as error:
        run.fail(error_info(error, assets))
        raise


OPERATION = Operation("polyworld_extract_building_polygons", "PolyWorld 建筑轮廓提取",
    "Extract two-dimensional building outline instances from three-channel uint8 RGB tiles using local absolute paths or data_root-relative paths. "
    "Returns candidates on the original input grid; internal resizing adds no observed detail. "
    "Coordinates are continuous input-image pixels (x,y). No native instance confidence or reliable hole recovery; "
    "no height estimation. All-NoData images are unobservable; partial NoData requires a valid ROI. "
    "Returns bounded instance previews, per-image observations and complete artifacts.",
    BuildingPolygonRequest, BuildingPolygonResponse, extract_handler)
OPERATIONS = [OPERATION]


def execute(arguments, *, assets=None, cancel=None):
    return OPERATION.execute(arguments, assets=assets, cancel=cancel).model_dump(mode="json")


def extract_building_polygons(**arguments):
    return execute(arguments)
