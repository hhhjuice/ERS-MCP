"""Shared inference engine with a single, serialized, lazy model cache."""

from contextlib import contextmanager
from pathlib import Path
import threading
import time

import cv2
from PIL import Image
import torch
from torchvision.transforms.functional import to_tensor

from . import __version__
from .device import configure_runtime, resolve_device, synchronize
from .model import PPNet
from .preprocessing import customResize
from .registry import get_spec, verify_checkpoint
from .schemas import PredictRequest, PredictResponse
from rs_tool_contracts.execution import check_cancelled
from rs_tool_contracts.models import DEFAULT_SHIP_MODEL

_lock = threading.RLock()
_cached_runner = None


def image_tensor(image):
    """Match the original RGB -> OpenCV letterbox -> ToTensor test transform."""
    if image.mode != "RGB":
        raise ValueError(f"Unsupported image mode {image.mode}; supply an 8-bit optical RGB crop")
    return to_tensor(customResize(image.convert("RGB")))


class ModelRunner:
    def __init__(self, spec, device):
        checkpoint = verify_checkpoint(spec)
        configure_runtime(device)
        self.spec = spec
        self.device = device
        self.model = PPNet("resnet50", dim=2048, pred_dim=512, pretrained=False,
                           baseline=False, num_classes=spec["num_classes"],
                           proxy_per_cls=spec["proxy_per_cls"])
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state, strict=True)
        self.model.to(device).eval()

    def probabilities(self, images):
        with torch.inference_mode():
            images = images.to(self.device, non_blocking=self.device.type == "cuda")
            return self.model(images, images, False)[0].softmax(dim=1).cpu()


@contextmanager
def inference_session(model_id, requested_device, cancel=None, *, repo=None):
    """Keep model selection and the entire call under the same lock."""
    global _cached_runner
    while not _lock.acquire(timeout=0.1):
        check_cancelled(cancel)
    try:
        check_cancelled(cancel)
        spec = get_spec(model_id, repo=repo)
        device = resolve_device(requested_device)
        path = spec["checkpoint_path"]
        if not path.is_file():
            raise FileNotFoundError(f"Bundled checkpoint is missing: {path}")
        stat = path.stat()
        key = (spec["model_id"], str(device), str(path), spec["checkpoint_manifest_sha256"], spec["checkpoint_sha256"],
               spec["labels_sha256"], stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        if _cached_runner is None or _cached_runner[0] != key:
            # Release the previous model before allocating another GPU model.
            _cached_runner = None
            _cached_runner = (key, ModelRunner(spec, device))
        yield _cached_runner[1]
    finally:
        _lock.release()


def classify_ships(images, model_id=DEFAULT_SHIP_MODEL, device="auto",
                   top_k=5, batch_size=32, *, cancel=None, repo=None):
    request = PredictRequest(images=images, model_id=model_id,
                             device=device, top_k=top_k, batch_size=batch_size)
    spec = get_spec(request.model_id, repo=repo)
    if request.top_k > spec["num_classes"]:
        raise ValueError(f"top_k must be between 1 and {spec['num_classes']}")
    paths = []
    for index, item in enumerate(request.images):
        path = Path(item.image_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"images[{index}].image_path is not a file: {path}")
        paths.append(path)

    started = time.perf_counter()
    predictions = []
    with inference_session(request.model_id, request.device, cancel, repo=repo) as runner:
        for start in range(0, len(paths), request.batch_size):
            check_cancelled(cancel)
            tensors = []
            for index in range(start, min(start + request.batch_size, len(paths))):
                try:
                    with Image.open(paths[index]) as image:
                        tensors.append(image_tensor(image))
                except (OSError, ValueError, Image.DecompressionBombError, cv2.error) as error:
                    raise ValueError(f"images[{index}].image_path cannot be decoded: {paths[index]}: {error}") from error
            probabilities = runner.probabilities(torch.stack(tensors))
            # Stable ties preserve torch.max's first-class Top-1 convention.
            scores, indices = probabilities.sort(dim=1, descending=True, stable=True)
            scores, indices = scores[:, :request.top_k], indices[:, :request.top_k]
            for offset, (row_scores, row_indices) in enumerate(zip(scores.tolist(), indices.tolist())):
                index = start + offset
                top = [{"class_index": cls, "class_name": spec["classes"][cls], "confidence": score}
                       for cls, score in zip(row_indices, row_scores)]
                predictions.append({"object_id": request.images[index].object_id
                                    if request.images[index].object_id is not None else str(index),
                                    "image_path": str(paths[index]), **top[0], "top_k": top})
        synchronize(runner.device)
        check_cancelled(cancel)
        result = PredictResponse(
            tool_version=__version__,
            model={name: spec[name] for name in ("model_id", "model_version", "label_set_id", "label_semantics",
                                                "num_classes", "checkpoint_sha256", "labels_sha256")},
            device=str(runner.device),
            gpu=torch.cuda.get_device_name(runner.device) if runner.device.type == "cuda" else None,
            count=len(predictions), elapsed_seconds=time.perf_counter() - started,
            predictions=predictions)
    return result.model_dump()
