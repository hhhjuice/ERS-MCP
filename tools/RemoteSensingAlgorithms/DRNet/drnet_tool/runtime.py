"""Reusable model, tiled detection, and standalone result artifacts."""

import contextlib
import json
import logging
import math
import os
import re
import sys
import threading
import time
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from rs_tool_contracts.execution import digest
from rs_tool_contracts.method_runtime import read_weight_manifest, verify_weights, weight_components

from . import __version__
from .images import OVERLAP, TILE_SIZE, RasterSource, box_polygon
from .taxonomy import CLASSES, ONTOLOGY_VERSION, class_metadata

ROOT = Path(__file__).resolve().parents[1]
LOG = logging.getLogger("drnet")
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))


class InferenceCancelled(RuntimeError):
    pass


def check_cancelled(cancel):
    if cancel is not None and cancel.is_set():
        raise InferenceCancelled("DRNet inference was cancelled")


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def select_device(requested):
    import torch
    if requested == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if requested == "cpu":
        return torch.device("cpu")
    if not re.fullmatch(r"cuda:\d+", requested):
        raise ValueError("device must be auto, cpu, or cuda:N")
    selected = torch.device(requested)
    if not torch.cuda.is_available() or selected.index >= torch.cuda.device_count():
        raise ValueError(f"Requested CUDA device is unavailable: {requested}")
    return selected


def validate_predictions(result):
    if not isinstance(result, list) or len(result) != len(CLASSES):
        raise RuntimeError("Expected predictions in the fixed 37-class model order")
    for boxes in result:
        if not isinstance(boxes, np.ndarray) or boxes.ndim != 2 or boxes.shape[1] != 6:
            raise RuntimeError("Predictions must be N x 6 arrays")
        if not np.isfinite(boxes).all():
            raise RuntimeError("Non-finite model prediction")


def save_visualization(source, detections, path):
    import cv2
    canvas = source.preview()
    sx, sy = canvas.shape[1] / source.width, canvas.shape[0] / source.height
    for item in detections:
        index = item["class_id"]
        color = ((index * 67 + 53) % 256, (index * 101 + 91) % 256, (index * 43 + 173) % 256)
        points = np.array(item["polygon_pixels"][:-1]) * (sx, sy)
        points = np.rint(points).astype(np.int32)
        cv2.polylines(canvas, [points], True, color, 1, cv2.LINE_AA)
        cv2.putText(canvas, f'{item["class_name"]} {item["score"]:.2f}', tuple(points[0]),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1, cv2.LINE_AA)
    if not cv2.imwrite(str(path), canvas):
        raise RuntimeError("Could not write visualization")
    return {"scale_x": sx, "scale_y": sy, "width": canvas.shape[1], "height": canvas.shape[0]}


class Detector:
    def __init__(self):
        self._lock = threading.Lock()
        self.model = None
        self.model_loads = 0
        self.checkpoint_info = None
        self._model_key = None

    def _get_model(self, device, threshold, *, repo=None):
        import torch
        root, components = weight_components("DRNet", repo=repo)
        path = root / components[0]["file"]
        stat = path.stat()
        key = (str(root), digest(root / "manifest.json"), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        if self.model is None or self._model_key != key:
            self.model = None
            self._model_key = None
            path = verify_weights("DRNet", repo=repo)["detector"]
            _, manifest = read_weight_manifest("DRNet", repo=repo)
            from mmcv import Config
            from mmrotate.datasets.fair import FAIR1MDataset
            from mmrotate.models import build_detector
            if tuple(FAIR1MDataset.CLASSES) != CLASSES:
                raise RuntimeError("Model and tool class orders differ")
            cfg = Config.fromfile(str(ROOT / "configs/drnet.py"))
            model = build_detector(cfg.model)
            state = torch.load(path, map_location="cpu", weights_only=False)
            meta = state.get("meta", {})
            if "CLASSES" in meta and tuple(meta["CLASSES"]) != CLASSES:
                raise RuntimeError("Checkpoint class order differs from the public vocabulary")
            state = state.get("state_dict", state)
            state = {key.removeprefix("module."): value for key, value in state.items()}
            if len(state) != manifest["state_dict_keys"]:
                raise RuntimeError("Unexpected checkpoint state dictionary size")
            model.load_state_dict(state, strict=True)
            model.cfg, model.CLASSES = cfg, CLASSES
            self.model = model.eval()
            self.model_loads += 1
            self.checkpoint_info = {"sha256": manifest["sha256"], "state_dict_keys": len(state), "strict": True}
            self._model_key = key
        self.model.to(device)
        self.model.cfg.model.test_cfg.rcnn.score_thr = threshold
        self.model.roi_head.test_cfg.score_thr = threshold
        return self.model

    def _infer(self, image, cancel, windows):
        from mmrotate.apis.inference import inference_detector_by_patches

        def on_batch(batch, seconds):
            for window in batch:
                windows.append({"offset": window[:2].tolist(), "window": window.tolist(),
                                "status": "inferred", "seconds": seconds / len(batch)})

        return inference_detector_by_patches(self.model, image, [TILE_SIZE],
            [TILE_SIZE - OVERLAP], [1.0], 0.1, bs=1,
            check_cancelled=lambda: check_cancelled(cancel), on_batch=on_batch)

    def detect(self, image_path, device="auto", score_threshold=0.05,
               output_dir=None, visualize=True, *, cancel=None, assets=None, run_id=None, publish_success=True,
               input_reference=None):
        if not isinstance(score_threshold, (int, float)) or isinstance(score_threshold, bool) or not math.isfinite(score_threshold) or not 0 <= score_threshold <= 1:
            raise ValueError("score_threshold must be a finite number in [0, 1]")
        if not isinstance(visualize, bool):
            raise ValueError("visualize must be boolean")
        check_cancelled(cancel)
        while not self._lock.acquire(timeout=0.1):
            check_cancelled(cancel)
        try:
            # SDK captures the protocol stream before this worker starts.
            with contextlib.redirect_stdout(sys.stderr):
                return self._detect(image_path, device, float(score_threshold), output_dir, visualize, cancel,
                                    assets, run_id, publish_success, input_reference=input_reference)
        finally:
            self._lock.release()

    def _detect(self, image_path, requested, threshold, output_dir, visualize, cancel,
                assets=None, supplied_run_id=None, publish_success=True, input_reference=None):
        import torch
        check_cancelled(cancel)
        selected = select_device(requested)
        if selected.type == "cpu":
            torch.set_num_threads(2)
        started = time.perf_counter()
        with RasterSource(image_path) as source:
            base = Path(output_dir).expanduser().resolve() if output_dir else ROOT / "outputs"
            run_id = supplied_run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:12]
            run_dir = base / run_id
            if supplied_run_id is None:
                run_dir.mkdir(parents=True, exist_ok=False)
            if input_reference is not None:
                source.metadata["path"] = input_reference
            elif assets is not None:
                source.metadata["path"] = assets.reference(source.path)
            try:
                self._get_model(selected, threshold, repo=assets.roots["repo"] if assets else None)
                if selected.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(selected)
                windows = []
                merged = self._infer(source.image, cancel, windows)
                check_cancelled(cancel)
                validate_predictions(merged)
                rows = [(index, box) for index, boxes in enumerate(merged) for box in boxes]
                rows.sort(key=lambda item: (-float(item[1][5]), item[0], *map(float, item[1][:5])))
                detections, features = [], []
                for index, (class_id, box) in enumerate(rows):
                    check_cancelled(cancel)
                    item = {"object_id": f"{run_id}:{index:06d}", **class_metadata(class_id),
                            "bbox_cxcywha": list(map(float, box[:5])), "score": float(box[5]),
                            "polygon_pixels": box_polygon(box[:5])}
                    detections.append(item)
                # Geographic enrichment must not suppress native pixel results.
                if source.georeferenced:
                    try:
                        geographic = [source.geometry(item["polygon_pixels"]) for item in detections]
                    except Exception:
                        LOG.debug("Optional geographic geometry could not be produced", exc_info=True)
                        source.disable_georeference("Geographic transformation failed; native pixel results retained")
                    else:
                        for item, (source_geometry, wgs84) in zip(detections, geographic):
                            item["geometry_source_crs"] = source_geometry
                            item["geometry_wgs84"] = wgs84
                            features.append({"type": "Feature", "id": item["object_id"], "geometry": wgs84,
                                             "properties": {key: value for key, value in item.items() if not key.startswith("geometry_")}})
                check_cancelled(cancel)
                artifacts = {"predictions_json": str(run_dir / "predictions.json"),
                             "summary_json": str(run_dir / "summary.json"),
                             "native_predictions": str(run_dir / "native_predictions.json"),
                             "geojson": None, "visualization": None}
                write_json(artifacts["native_predictions"], [boxes.tolist() for boxes in merged])
                check_cancelled(cancel)
                preview_info = None
                if visualize:
                    artifacts["visualization"] = str(run_dir / "visualization.jpg")
                    preview_info = save_visualization(source, detections, artifacts["visualization"])
                if source.georeferenced:
                    artifacts["geojson"] = str(run_dir / "detections.geojson")
                    write_json(artifacts["geojson"], {"type": "FeatureCollection", "features": features})
                check_cancelled(cancel)
                summary = {
                    "schema_version": "1.0", "tool_id": "drnet_detect", "tool_version": __version__,
                    "status": "success", "run_id": run_id, "image": source.metadata,
                    "device_requested": requested, "device": str(selected),
                    "gpu_name": torch.cuda.get_device_name(selected) if selected.type == "cuda" else None,
                    "cpu_threads": torch.get_num_threads(), "elapsed_seconds": time.perf_counter() - started,
                    "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(selected) if selected.type == "cuda" else None,
                    "ontology": ONTOLOGY_VERSION, "checkpoint": self.checkpoint_info,
                    "model_loads": self.model_loads, "score_threshold": threshold,
                    "box_convention": "cx,cy,width,height,angle_radians; le90; clockwise in pixel axes",
                    "tile_size": TILE_SIZE, "overlap": OVERLAP, "merge_nms_iou": 0.1,
                    "tile_count": len(windows), "inferred_tiles": len(windows),
                    "skipped_nodata_tiles": 0,
                    "total_count": len(detections),
                    "class_counts": dict(Counter(item["class_name"] for item in detections)),
                    "parent_counts": dict(Counter(item["parent_id"] for item in detections)),
                    "detections_preview": detections[:20], "preview_truncated": len(detections) > 20,
                    "artifacts": {key: assets.reference(value) if value and assets else value for key, value in artifacts.items()}, "visualization_info": preview_info,
                    "warnings": source.warnings,
                }
                # The managed public adapter must never stage deployment metadata
                # in its agent-readable output root, even before final publication.
                complete = {"windows": windows, "detections": detections}
                if publish_success:
                    complete = {key: value for key, value in summary.items() if key != "detections_preview"} | complete
                write_json(artifacts["predictions_json"], complete)
                check_cancelled(cancel)
                if publish_success:
                    write_json(artifacts["summary_json"], summary)
                    check_cancelled(cancel)
                    write_json(run_dir / "status.json", {"status": "success"})
                return summary
            except BaseException as exc:
                (run_dir / "summary.json").unlink(missing_ok=True)
                if assets is not None:
                    from rs_tool_contracts.execution import error_info
                    detail = error_info(exc, assets).model_dump(mode="json")
                else:
                    detail = str(exc)
                write_json(run_dir / "status.json", {"status": "cancelled" if isinstance(exc, InferenceCancelled) else "error", "error": detail})
                raise
