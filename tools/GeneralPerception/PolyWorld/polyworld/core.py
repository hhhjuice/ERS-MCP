"""Single-image PolyWorld inference with restored loaded BatchNorm state.

This profile retains the upstream resize, /255 scaling and train-mode forward.
It is versioned separately from the historical batch-of-six reproduction.
"""
from __future__ import annotations

from pathlib import Path
import threading
import time

import numpy as np
import torch
from skimage.transform import resize
from rs_tool_contracts.execution import ToolFailure

from .models.backbone import DetectionBranch, NonMaxSuppression, R2U_Net
from .models.matching import OptimalMatching

TOOL_DIR = Path(__file__).resolve().parents[1]
WINDOW = 320
COCO_SPACE = 300


def resolve_device(device: str) -> torch.device:
    from rs_tool_contracts.method_runtime import select_device
    return select_device(device)


def load_rgb(path: str | Path) -> np.ndarray:
    """Maintenance-only reader using the same strict physical contract."""
    from rs_tool_contracts.imagery import read_rgb
    image, metadata = read_rgb(Path(path), "repo/local-image", "local-image")
    if metadata.observation_status != "observed":
        raise ValueError("Maintenance inference requires observed RGB images")
    return image


class PolyWorldExtractor:
    def __init__(self, device: str = "auto", *, weight_paths=None):
        from rs_tool_contracts.method_runtime import verify_weights
        self.device = resolve_device(device)
        paths = weight_paths or verify_weights("PolyWorld")
        if set(paths) != {"backbone", "segmentation_head", "matching"}:
            raise ToolFailure("MODEL_ASSET_ERROR", "Model deployment components do not match this inference profile")
        self.model = R2U_Net().to(self.device)
        self.head_ver = DetectionBranch().to(self.device)
        self.suppression = NonMaxSuppression().to(self.device)
        self.matching = OptimalMatching().to(self.device)
        for module, role in ((self.model, "backbone"),
                             (self.head_ver, "segmentation_head"),
                             (self.matching, "matching")):
            module.load_state_dict(torch.load(paths[role], map_location="cpu", weights_only=True), strict=True)
            module.train()
        self._lock = threading.RLock()
        self._bn_buffers = []
        for parent in (self.model, self.head_ver, self.matching):
            for module in parent.modules():
                if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                    for name in ("running_mean", "running_var", "num_batches_tracked"):
                        value = getattr(module, name)
                        if value is not None:
                            self._bn_buffers.append((module, name, value.detach().clone()))

    @torch.no_grad()
    def restore_bn(self):
        for module, name, loaded in self._bn_buffers:
            getattr(module, name).copy_(loaded)

    @torch.no_grad()
    def predict_image(self, image: np.ndarray) -> list[list[float]]:
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Input must be three-channel uint8 RGB")
        resized = resize(image, (WINDOW, WINDOW, 3), anti_aliasing=True, preserve_range=True)
        array = np.rollaxis(resized, 2).copy()[None].astype(np.float32) / 255.0
        with self._lock:
            self.restore_bn()
            try:
                rgb = torch.from_numpy(array).to(self.device)
                features = self.model(rgb)
                occupancy = self.head_ver(features)
                if not torch.isfinite(features).all() or not torch.isfinite(occupancy).all():
                    raise ToolFailure("INFERENCE_FAILED", "Non-finite PolyWorld network output")
                _, graph = self.suppression(occupancy)
                polygons = self.matching.predict(rgb, features, graph)
                if len(polygons) != 1:
                    raise ToolFailure("INFERENCE_FAILED", "PolyWorld single-image output count mismatch")
                for polygon in polygons[0]:
                    if len(polygon) < 6 or len(polygon) % 2 or not np.isfinite(polygon).all():
                        raise ToolFailure("INFERENCE_FAILED", "Invalid PolyWorld polygon output")
                return polygons[0]
            except ToolFailure:
                raise
            except Exception as error:
                raise ToolFailure("INFERENCE_FAILED", "PolyWorld model forward failed",
                                  "Inspect the backend stderr log and the verified model deployment.") from error
            finally:
                self.restore_bn()

    def extract(self, image_paths: list[str | Path]) -> list[dict]:
        """Maintenance adapter: no batching, rounding or source labels."""
        started = time.perf_counter()
        results = []
        for path in image_paths:
            image = load_rgb(path)
            height, width = image.shape[:2]
            polygons = self.predict_image(image)
            mapped = [[float(c) * (width if i % 2 == 0 else height) / COCO_SPACE
                       for i, c in enumerate(flat)] for flat in polygons]
            results.append({"path": str(path), "width": width, "height": height,
                            "n_polygons": len(polygons), "polygons_coco": polygons,
                            "polygons_image": mapped})
        elapsed = time.perf_counter() - started
        self.last_stats = {"device": str(self.device), "n_images": len(results),
                           "seconds": elapsed, "seconds_per_image": elapsed / max(1, len(results))}
        return results
