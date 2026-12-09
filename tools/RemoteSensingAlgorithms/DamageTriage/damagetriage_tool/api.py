"""One inference handler shared by Python, CLI and managed MCP backend."""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

import cv2
import geopandas as gpd
import numpy as np
import torch
from affine import Affine
from shapely.geometry import Polygon, shape

from rs_tool_contracts.execution import RunFiles, ToolFailure, check_cancelled, digest, error_info, write_json
from rs_tool_contracts.imagery import read_rgb
from rs_tool_contracts.method_runtime import model_descriptor, select_device, verify_weights
from rs_tool_contracts.models import ClassScore, RuntimeInfo
from rs_tool_contracts.paths import method_weights_dir
from rs_tool_contracts.protocol import Operation
from .contracts import BuildingDamageRequest, BuildingDamageResponse, BuildingDamageResult, BuildingPrediction, DamageImage, FootprintLayer, PixelFootprintLayer
from .runtime import CLASS_NAMES, DamageTriageEngine

MODEL_ID = "damagetriage-crop-dinov3-vitl16-v1"
MODEL_VERSION = "1.0.0"
MARGIN = 32
MIN_AREA = 30.0
_LOCK = threading.RLock()
_ENGINES = {}
_MODEL_LOADS = 0


def _footprint_id(row, index):
    value = row.get("footprint_id") if hasattr(row, "get") else None
    return str(value) if value is not None and str(value).strip() else f"footprint-{index}"


def _read_footprints(path, image_reference, geometry, assets):
    # Explicit layer keys select the strict pixel contract. Never infer pixel space
    # from missing CRS, filename, bounds, or source dataset.
    if path.suffix.lower() in {".json", ".geojson"}:
        try:
            body = json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, OSError) as error:
            raise ToolFailure("INVALID_INPUT", "The footprint JSON could not be read") from error
        if isinstance(body, dict) and ("frame" in body or "schema_version" in body):
            pixel_layer = PixelFootprintLayer.model_validate(body)
            if (
                assets.resolve_input(pixel_layer.frame.reference_path, must_exist=False)
                != assets.resolve_input(image_reference, must_exist=False)
            ):
                raise ToolFailure("INVALID_INPUT", "Pixel footprints must reference the exact input image asset")
            layer = gpd.GeoDataFrame(
                {"footprint_id": [feature.feature_id for feature in pixel_layer.features]},
                geometry=[shape(feature.geometry.model_dump(exclude_none=True)) for feature in pixel_layer.features],
            )
            return layer, pixel_layer
    if not geometry.georeferenced or geometry.source_crs is None or geometry.affine is None:
        raise ToolFailure("INVALID_INPUT", "Map footprints require imagery with a reliable affine CRS",
                          "Provide georeferenced RGB imagery or an explicit image-bound pixel GeometryLayer/1.0.")
    try:
        layer = gpd.read_file(path)
    except Exception as error:
        raise ToolFailure("INVALID_INPUT", "The footprint layer could not be read",
                          "Provide a valid GeoPackage, GeoJSON, Shapefile or pixel GeometryLayer/1.0.") from error
    if layer.crs is None:
        raise ToolFailure("INVALID_INPUT", "The footprint layer has no CRS", "Provide footprints in a defined CRS.")
    if len(layer) == 0:
        raise ToolFailure("INVALID_INPUT", "The footprint layer contains no features")
    return layer, None


def _plan(gdf, metadata, coordinate_space="map"):
    transform = Affine.identity() if coordinate_space == "pixel" else Affine(*metadata.affine)
    inverse = ~transform
    left, bottom, right, top = (transform @ (0, 0))[0], (transform @ (0, metadata.height))[1], (transform @ (metadata.width, 0))[0], (transform @ (0, 0))[1]
    left, right = min(left, right), max(left, right)
    bottom, top = min(bottom, top), max(bottom, top)
    loc = gdf.to_crs(metadata.source_crs) if coordinate_space == "map" and gdf.crs is not None and gdf.crs != metadata.source_crs else gdf
    pixel_area = abs(transform.a * transform.e - transform.b * transform.d)
    plans, skipped, supported = {}, {}, 0
    for index, row in loc.iterrows():
        geometry = row.geometry
        identifier = _footprint_id(row, index)
        if geometry is None or geometry.is_empty:
            skipped[index] = (identifier, "empty footprint geometry")
            continue
        if geometry.geom_type not in {"Polygon", "MultiPolygon"}:
            skipped[index] = (identifier, "unsupported footprint geometry")
            continue
        supported += 1
        center = geometry.centroid
        if not (left <= center.x <= right and bottom <= center.y <= top):
            skipped[index] = (identifier, "footprint centroid outside the imagery")
            continue
        parts = [geometry] if isinstance(geometry, Polygon) else list(geometry.geoms)
        xs, ys = [], []
        for part in parts:
            for x, y in part.exterior.coords:
                px, py = inverse @ (x, y)
                xs.append(px)
                ys.append(py)
        x0, x1 = int(np.floor(min(xs) + 1e-6)), int(np.ceil(max(xs) - 1e-6))
        y0, y1 = int(np.floor(min(ys) + 1e-6)), int(np.ceil(max(ys) - 1e-6))
        area = float(geometry.area / pixel_area)
        if area < MIN_AREA:
            skipped[index] = (identifier, f"footprint smaller than {int(MIN_AREA)} image pixels")
            continue
        plans[index] = (identifier, x0, y0, x1, y1, area)
    return plans, skipped, supported


def _preview(path, rgb, predictions_by_index):
    canvas = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    colors = [(255, 255, 255), (51, 221, 255), (0, 140, 255), (211, 85, 186), (28, 25, 215)]
    for index, prediction in predictions_by_index.items():
        if prediction.status != "scored":
            continue
        x0, y0, x1, y1 = prediction.geometry_bbox_pixels
        color = colors[prediction.label_index]
        cv2.rectangle(canvas, (x0, y0), (x1, y1), color, 2)
        cv2.putText(canvas, prediction.label_name, (x0, max(12, y0 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA)
    if not cv2.imwrite(str(path), canvas):
        raise ToolFailure("INFERENCE_FAILED", "Could not write the building-damage preview")


def _handler(request, assets, run_id, cancel):
    global _MODEL_LOADS
    started = time.perf_counter()
    item = request.inputs[0]
    image_path = assets.resolve_input(item.path, must_exist=True)
    rgb, geometry = read_rgb(image_path, item.path, item.object_id or "input-0")
    footprints_path = assets.resolve_input(request.footprints.path, must_exist=True)
    layer, pixel_layer = _read_footprints(footprints_path, item.path, geometry, assets)
    pixel_frame = pixel_layer.frame if pixel_layer is not None else None
    coordinate_space = "pixel" if pixel_frame is not None else "map"
    metadata = DamageImage(
        path=geometry.path, object_id=geometry.object_id, width=geometry.width, height=geometry.height,
        stored_dtypes=["uint8", "uint8", "uint8"],
        source_crs=geometry.source_crs, source_crs_wkt=geometry.source_crs_wkt,
        affine=geometry.affine, valid_pixels=geometry.valid_pixels,
    )
    plans, skipped, supported = _plan(layer, metadata, coordinate_space)
    if not plans:
        raise ToolFailure("INVALID_INPUT", "No usable building footprints were found",
                          "Provide at least one polygon with centroid in the image and area of at least 30 image pixels.")
    device = select_device(request.device)
    run = RunFiles(assets, "damagetriage", run_id, request.output_dir, cancel)
    acquired = False
    try:
        while not _LOCK.acquire(timeout=0.1):
            check_cancelled(cancel)
        acquired = True
        check_cancelled(cancel)
        components = verify_weights("DamageTriage", repo=assets.roots["repo"])
        if set(components) != {"checkpoint"}:
            raise ToolFailure("MODEL_ASSET_ERROR", "Unexpected Damage-TriageFormer component roles")
        root = method_weights_dir("DamageTriage", repo=assets.roots["repo"])
        key = (str(device), str(root), digest(root / "manifest.json"))
        if device.type == "cuda":
            torch.cuda.set_device(device)
            torch.cuda.reset_peak_memory_stats(device)
        if key not in _ENGINES:
            _ENGINES[key] = DamageTriageEngine(device, components["checkpoint"])
            _MODEL_LOADS += 1
        engine = _ENGINES[key]
        batch_size = max(1, int(os.environ.get("RS_TOOL_BATCH_SIZE", "32")))
        ordered = sorted(plans.items())
        probabilities = {}
        for start in range(0, len(ordered), batch_size):
            check_cancelled(cancel)
            batch = ordered[start:start + batch_size]
            crops = []
            for index, (footprint_id, x0, y0, x1, y1, area) in batch:
                xa, ya = max(0, x0 - MARGIN), max(0, y0 - MARGIN)
                xb, yb = min(metadata.width, x1 + MARGIN), min(metadata.height, y1 + MARGIN)
                if xb <= xa or yb <= ya:
                    skipped[index] = (footprint_id, "empty crop after clipping to imagery")
                    continue
                crops.append(rgb[ya:yb, xa:xb])
            if crops:
                values = engine.predict(crops)
                cursor = 0
                for index, (footprint_id, x0, y0, x1, y1, area) in batch:
                    if index in skipped:
                        continue
                    probabilities[index] = values[cursor]
                    cursor += 1
        buildings, by_index = [], {}
        for index, row in layer.iterrows():
            if index in probabilities:
                probability = probabilities[index]
                label = int(probability.argmax())
                scores = [ClassScore(class_index=i, class_name=name, confidence=float(value))
                          for i, (name, value) in enumerate(zip(CLASS_NAMES, probability))]
                footprint_id, x0, y0, x1, y1, area = plans[index]
                prediction = BuildingPrediction(
                    footprint_id=footprint_id, status="scored", geometry_bbox_pixels=(x0, y0, x1, y1),
                    area_pixels=area, label_index=label, label_name=CLASS_NAMES[label],
                    confidence=float(probability[label]), p_damaged=float(1 - probability[0]), class_scores=scores,
                )
            else:
                footprint_id, reason = skipped.get(index, (_footprint_id(row, index), "not scored"))
                prediction = BuildingPrediction(footprint_id=footprint_id, status="skipped", skip_reason=reason)
            buildings.append(prediction)
            by_index[index] = prediction
        preview_file = run.path / "preview.png"
        _preview(preview_file, rgb, by_index)
        # Source properties can contain private labels or provenance. Only the
        # footprint identity, geometry, and this invocation's predictions survive.
        output = gpd.GeoDataFrame(geometry=layer.geometry.copy(), crs=layer.crs)
        for column in ["footprint_id", "status", "label_index", "label_name", "confidence", "p_damaged", "skip_reason"]:
            output[column] = None
        for column in [f"p{index}" for index in range(5)]:
            output[column] = np.nan
        for index, prediction in by_index.items():
            output.at[index, "footprint_id"] = prediction.footprint_id
            output.at[index, "status"] = prediction.status
            output.at[index, "label_index"] = prediction.label_index
            output.at[index, "label_name"] = prediction.label_name
            output.at[index, "confidence"] = prediction.confidence
            output.at[index, "p_damaged"] = prediction.p_damaged
            output.at[index, "skip_reason"] = prediction.skip_reason
            if prediction.status == "scored":
                for score in prediction.class_scores:
                    output.at[index, f"p{score.class_index}"] = score.confidence
        csv_file = run.path / "predictions.csv"
        if pixel_frame is not None:
            layer_file = run.path / "predictions.layer.json"
            write_json(layer_file, {
                "schema_version": "1.0", "frame": pixel_frame.model_dump(mode="json"),
                # Preserve validated native geometry, including empty Points and
                # empties nested in collections that Shapely.mapping cannot emit.
                "predictions": [{**by_index[index].model_dump(mode="json"),
                                 "geometry": feature.geometry.model_dump(mode="json", exclude_none=True)}
                                for index, feature in enumerate(pixel_layer.features)],
            })
            layer_artifact = ("predictions_layer", layer_file, "application/json")
        else:
            layer_file = run.path / "predictions.gpkg"
            try:
                output.to_file(layer_file, driver="GPKG")
            except Exception as error:
                raise ToolFailure("INFERENCE_FAILED", "Could not write the complete footprint predictions") from error
            layer_artifact = ("predictions_gpkg", layer_file, "application/geopackage+sqlite3")
        output.drop(columns="geometry").to_csv(csv_file, index=False)
        processing_file = run.path / "processing.json"
        write_json(processing_file, {
            "model_id": MODEL_ID,
            "label_set_id": "damage-triage-typology-5-v1",
            "input_mode": "single post-event RGB image plus building footprints",
            "coordinate_space": coordinate_space,
            "reference_path": item.path,
            "frame": pixel_frame.model_dump(mode="json") if pixel_frame is not None else {
                "space": "map", "crs": str(layer.crs), "reference_path": item.path, "convention": "map_xy"},
            "crop_margin_pixels": MARGIN,
            "minimum_footprint_area_pixels": MIN_AREA,
            "resize": [224, 224],
            "jpeg_quality": 90,
            "normalization": {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
            "class_names": CLASS_NAMES,
            "scientific_limits": "Footprint-conditioned damage typology; not building detection, ordinate severity, structural inspection or calibrated probability.",
        })
        artifacts = [run.artifact(role, path, media) for role, path, media in [
            layer_artifact,
            ("predictions_csv", csv_file, "text/csv"),
            ("preview", preview_file, "image/png"),
            ("processing", processing_file, "application/json"),
        ]]
        scored_count = sum(row.status == "scored" for row in buildings)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        warnings = ["Classes are a fixed damage typology, not an ordinal severity scale.",
                    "Probabilities are uncalibrated; building footprints and source imagery must be verified independently."]
        if skipped:
            warnings.append(f"SKIPPED_FOOTPRINTS: {len(skipped)} footprint(s) were not scored; see each skip_reason.")
        response = BuildingDamageResponse(
            run_id=run_id,
            inputs=request.inputs,
            model=model_descriptor("DamageTriage", assets, MODEL_ID, MODEL_VERSION),
            runtime=RuntimeInfo(
                device_requested=request.device,
                device_actual=str(device),
                gpu_name=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                elapsed_seconds=time.perf_counter() - started,
                cpu_threads=torch.get_num_threads(),
                peak_cuda_memory_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
                model_loads=_MODEL_LOADS,
            ),
            result=BuildingDamageResult(image=metadata, coordinate_space=coordinate_space, reference_path=item.path,
                footprints=FootprintLayer(path=request.footprints.path, total_features=len(layer),
                                          feature_crs=str(layer.crs) if layer.crs is not None else None, supported_geometry_count=supported),
                buildings=buildings, scored_count=scored_count, skipped_count=len(buildings)-scored_count,
                total_count=len(buildings), returned_count=len(buildings)),
            warnings=warnings,
        )
        return run.complete(response, "buildings", request.preview_limit, artifacts)
    except Exception as error:
        run.fail(error_info(error, assets))
        raise
    finally:
        if acquired:
            _LOCK.release()


OPERATION = Operation(
    "damagetriage_classify_buildings", "Damage-TriageFormer 建筑损伤类型分类",
    "Classify existing building footprints from one post-event 8-bit RGB PNG/JPEG/GeoTIFF. Accepts "
    "CRS-defined map footprints with georeferenced imagery or an explicit pixel GeometryLayer/1.0 bound "
    "to the exact image reference, with null CRS and continuous_pixel_xy_top_left_corner convention. Each footprint is cropped "
    "with a 32-pixel context margin, resized to 224x224, JPEG quality-90 round-tripped and classified into a "
    "fixed five-class damage typology. Returns five uncalibrated probabilities per scored footprint and a "
    "complete framed pixel JSON/CSV or map GeoPackage/CSV. At least one usable polygon is required; other "
    "features carry skip reasons. It does not use pre-event imagery, detect buildings, infer ordinal severity, "
    "or establish habitability or safety.",
    BuildingDamageRequest, BuildingDamageResponse, _handler,
)


def classify_buildings(**arguments):
    return OPERATION.execute(arguments).model_dump(mode="json")


def execute(arguments, *, assets=None, cancel=None):
    return OPERATION.execute(arguments, assets=assets, cancel=cancel).model_dump(mode="json")
