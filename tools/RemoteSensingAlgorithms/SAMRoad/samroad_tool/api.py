"""One inference handler shared by Python, CLI and managed MCP backend."""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import rasterio
import torch
from affine import Affine

from rs_tool_contracts.execution import RunFiles, ToolFailure, check_cancelled, digest, error_info, write_json
from rs_tool_contracts.imagery import read_rgb
from rs_tool_contracts.method_runtime import model_descriptor, select_device, verify_weights
from rs_tool_contracts.models import RuntimeInfo
from rs_tool_contracts.paths import method_weights_dir
from rs_tool_contracts.protocol import Operation
from .contracts import RoadEdge, RoadNetwork, RoadNetworkRequest, RoadNetworkResponse, RoadNetworkResult, RoadNode
from .runtime import RoadNetworkEngine

MODEL_IDS = {"samroad-road-v1", "samroad-road-compact-v1"}
MODEL_VERSION = "1.0.0"
_CHECKPOINT_ROLE = {
    "samroad-road-v1": "checkpoint_cityscale",
    "samroad-road-compact-v1": "checkpoint_spacenet",
}
_LOCK = threading.RLock()
_ENGINES = {}
_MODEL_LOADS = 0


def _geojson(nodes_xy, edges, metadata):
    features = []
    transform = Affine(*metadata.affine) if metadata.georeferenced else None
    for edge_index, (source, target) in enumerate(edges):
        points = []
        for node_index in (int(source), int(target)):
            x, y = map(float, nodes_xy[node_index])
            if transform is not None:
                x, y = transform * (x, y)
            points.append([x, y])
        features.append({
            "type": "Feature",
            "id": f"edge:{edge_index}",
            "properties": {"edge_id": f"edge:{edge_index}", "source_node_id": f"node:{int(source)}",
                           "target_node_id": f"node:{int(target)}"},
            "geometry": {"type": "LineString", "coordinates": points},
        })
    return {
        "type": "FeatureCollection",
        "name": "samroad-road-network",
        "crs": metadata.source_crs if metadata.georeferenced else "pixel-grid",
        "coordinate_note": ("Coordinates are in the source CRS; input pixel coordinates are retained in graph.json."
                            if metadata.georeferenced else "Coordinates are continuous input pixel x/y coordinates."),
        "features": features,
    }


def _preview(path, rgb, prediction):
    canvas = np.ascontiguousarray(rgb.copy())
    road = prediction["road_mask"].astype(np.float32) / 255.0
    overlay = np.zeros_like(canvas)
    overlay[..., 0] = (road * 255).astype(np.uint8)
    canvas = np.clip(canvas * 0.75 + overlay * 0.25, 0, 255).astype(np.uint8)
    for source, target in prediction["edges"]:
        x0, y0 = prediction["nodes_xy"][int(source)]
        x1, y1 = prediction["nodes_xy"][int(target)]
        cv2.line(canvas, (int(round(x0)), int(round(y0))), (int(round(x1)), int(round(y1))), (20, 220, 255), 2)
    for x, y in prediction["nodes_xy"]:
        cv2.circle(canvas, (int(round(x)), int(round(y))), 2, (0, 255, 0), -1)
    if not cv2.imwrite(str(path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)):
        raise ToolFailure("INFERENCE_FAILED", "Could not write the road-network preview")


def _export(run, index, metadata, prediction, model_id):
    prefix = f"image-{index:04d}"
    nodes = [RoadNode(node_id=f"node:{i}", xy_pixels=tuple(map(float, point)))
             for i, point in enumerate(prediction["nodes_xy"])]
    edges = [RoadEdge(edge_id=f"edge:{i}", source_node_id=f"node:{int(source)}", target_node_id=f"node:{int(target)}")
             for i, (source, target) in enumerate(prediction["edges"])]
    graph_file = run.path / f"{prefix}-graph.json"
    geojson_file = run.path / f"{prefix}-network.geojson"
    preview_file = run.path / f"{prefix}-preview.png"
    processing_file = run.path / f"{prefix}-processing.json"
    write_json(graph_file, {
        "coordinate_convention": "continuous_pixel_xy_top_left_corner",
        "coordinate_unit": "pixel",
        "image": metadata.model_dump(mode="json"),
        "nodes": [node.model_dump(mode="json") for node in nodes],
        "edges": [edge.model_dump(mode="json") for edge in edges],
        "topology_semantics": "Thresholded undirected road graph; edge scores are not returned.",
    })
    write_json(geojson_file, _geojson(prediction["nodes_xy"], prediction["edges"], metadata))
    _preview(preview_file, prediction.pop("rgb"), prediction)
    write_json(processing_file, {
        "model_id": model_id,
        "preprocessing_version": "samroad-native-patch-v1",
        "network_input": "three-channel uint8 RGB, continuous pixel x/y at top-left convention",
        "mask_maps": "keypoint and road sigmoid outputs fused over overlapping native patches",
        "graph": "NMS point extraction then thresholded TopoNet edge classification",
        "thresholds": {"keypoint": 0.248 if model_id == "samroad-road-v1" else 0.195,
                       "road": 0.364 if model_id == "samroad-road-v1" else 0.341,
                       "topology": 0.500 if model_id == "samroad-road-v1" else 0.705},
        "georeferencing": "GeoJSON uses source CRS only when a reliable affine CRS is recorded; graph.json stays in input pixels.",
        "scientific_limits": "The output is a road-centerline connectivity hypothesis, not road width, surface class, legal access or verified ground truth.",
    })
    artifacts = [run.artifact(role, path, media) for role, path, media in [
        ("road_graph", graph_file, "application/json"),
        ("road_network_geojson", geojson_file, "application/geo+json"),
        ("preview", preview_file, "image/png"),
        ("processing", processing_file, "application/json"),
    ]]
    return RoadNetwork(
        input_index=index, object_id=metadata.object_id, path=metadata.path,
        native_shape=(metadata.height, metadata.width), node_count=len(nodes), edge_count=len(edges),
        nodes=nodes, edges=edges, graph_asset=run.assets.reference(graph_file),
        geojson_asset=run.assets.reference(geojson_file),
        preview_asset=run.assets.reference(preview_file),
        processing_asset=run.assets.reference(processing_file),
    ), artifacts


def _handler(request, assets, run_id, cancel):
    global _MODEL_LOADS
    started = time.perf_counter()
    images, observed = [], []
    for index, item in enumerate(request.inputs):
        check_cancelled(cancel)
        array, metadata = read_rgb(assets.resolve_input(item.path, must_exist=True), item.path,
                                   item.object_id or f"input-{index}")
        images.append(metadata)
        if metadata.observation_status == "observed":
            observed.append((index, array))
    device = select_device(request.device)
    run = RunFiles(assets, "samroad", run_id, request.output_dir, cancel)
    acquired = False
    try:
        while not _LOCK.acquire(timeout=0.1):
            check_cancelled(cancel)
        acquired = True
        check_cancelled(cancel)
        threads = int(os.environ.get("RS_TOOL_CPU_THREADS", "4"))
        if threads < 1:
            raise ValueError("RS_TOOL_CPU_THREADS must be positive")
        torch.set_num_threads(threads)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        components = verify_weights("SAM-Road", repo=assets.roots["repo"])
        if set(components) != {"checkpoint_cityscale", "checkpoint_spacenet", "sam_backbone"}:
            raise ToolFailure("MODEL_ASSET_ERROR", "Unexpected SAM-Road component roles")
        selected = {
            "checkpoint": components[_CHECKPOINT_ROLE[request.model_id]],
            "sam_backbone": components["sam_backbone"],
        }
        root = method_weights_dir("SAM-Road", repo=assets.roots["repo"])
        key = (str(device), request.model_id, str(root), digest(root / "manifest.json"))
        for stale in list(_ENGINES):
            if stale[:3] == key[:3] and stale != key:
                _ENGINES.pop(stale)
        if device.type == "cuda":
            torch.cuda.set_device(device)
            torch.cuda.reset_peak_memory_stats(device)
        if key not in _ENGINES:
            _ENGINES[key] = RoadNetworkEngine(device, selected, request.model_id)
            _MODEL_LOADS += 1
        engine = _ENGINES[key]
        networks, artifacts, warnings = [], [], []
        for index, array in observed:
            check_cancelled(cancel)
            prediction = engine.predict(array, cancel=cancel)
            prediction["rgb"] = array
            network, files = _export(run, index, images[index], prediction, request.model_id)
            networks.append(network)
            artifacts.extend(files)
            images[index] = images[index].model_copy(update={"result_count": network.edge_count})
            if not network.node_count:
                warnings.append(f"ZERO_DETECTIONS: input {index} produced no road nodes; this does not prove absence.")
            elif not network.edge_count:
                warnings.append(f"NO_CONNECTED_EDGES: input {index} produced nodes but no accepted topology edges.")
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        response = RoadNetworkResponse(
            run_id=run_id,
            inputs=request.inputs,
            model=model_descriptor("SAM-Road", assets, request.model_id, MODEL_VERSION),
            runtime=RuntimeInfo(
                device_requested=request.device,
                device_actual=str(device),
                gpu_name=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                elapsed_seconds=time.perf_counter() - started,
                cpu_threads=torch.get_num_threads(),
                peak_cuda_memory_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" and observed else None,
                model_loads=_MODEL_LOADS,
            ),
            result=RoadNetworkResult(images=images, networks=networks, total_count=len(images),
                                     returned_count=len(networks)),
            warnings=["Graph edges are thresholded topology hypotheses, not calibrated probabilities.",
                      "No road width, surface material, access or legal status is inferred.", *warnings],
        )
        return run.complete(response, "networks", request.preview_limit, artifacts)
    except Exception as error:
        run.fail(error_info(error, assets))
        raise
    finally:
        if acquired:
            _LOCK.release()


OPERATION = Operation(
    "samroad_extract_road_network", "SAM-Road 道路网络图提取",
    "Extract a two-dimensional road-centerline graph from RGB scenes. Returns native-pixel nodes and undirected "
    "topology edges, complete graph/GeoJSON artifacts and a display preview. The model expects visible road "
    "structure; inputs with insufficient spatial resolution, severe occlusion or no usable RGB bands may be "
    "unobservable or produce incomplete graphs. Zero output does not prove road absence. No road width, surface "
    "type or legal access is returned.",
    RoadNetworkRequest, RoadNetworkResponse, _handler,
)


def extract_road_network(**arguments):
    return OPERATION.execute(arguments).model_dump(mode="json")


def execute(arguments, *, assets=None, cancel=None):
    return OPERATION.execute(arguments, assets=assets, cancel=cancel).model_dump(mode="json")
