"""Frozen spectral anomaly inference; no fitting or label-dependent operations."""

from __future__ import annotations

import os
import random
from pathlib import Path

import cv2
import numpy as np
import torch

from rs_tool_contracts.execution import ToolFailure
from rs_tool_contracts.method_runtime import verify_weights

from .vendor.encoder import ASD_Encoder
from .vendor.density import GaussianDensityTorch

ROOT = Path(__file__).resolve().parents[1]
BANDS = (110, 70, 33)
IMAGE_SIZE = 256
SCALES = (0.5, 1.0, 2.0)
COMPONENT_ROLES = {"network", "scale_050", "scale_100", "scale_200", "background"}


class InferenceEngine:
    """One immutable model/background per device, with one image per forward."""

    def __init__(self, device: torch.device, components: dict[str, Path], *, repo=None):
        verified = verify_weights("ASD", repo=repo)
        if set(components) != COMPONENT_ROLES or any(
            Path(components[role]).resolve() != verified.get(role, Path()).resolve()
            for role in COMPONENT_ROLES
        ):
            raise ToolFailure("MODEL_ASSET_ERROR", "Model components do not match the deployment manifest")
        self.device = torch.device(device)
        if self.device.type not in {"cpu", "cuda"}:
            raise ToolFailure("DEVICE_UNAVAILABLE", "Only CPU and CUDA devices are supported")
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)
        try:
            threads = int(os.environ.get("RS_TOOL_CPU_THREADS", "4"))
            if threads < 1:
                raise ValueError
        except ValueError as error:
            raise ToolFailure("INVALID_INPUT", "RS_TOOL_CPU_THREADS must be a positive integer") from error
        torch.set_num_threads(threads)
        cv2.setNumThreads(1)
        random.seed(111)
        np.random.seed(111)
        torch.manual_seed(111)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(111)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True)
        try:
            self.model = ASD_Encoder(
                pH=15, pW=15, imH=IMAGE_SIZE, imW=IMAGE_SIZE,
                scales="0.5, 1.0, 2.0", class_number=3, latent_dim=1,
                device=str(self.device), first_channel=3,
            ).to(self.device)
            for module, role in zip(self.model.models, ("scale_050", "scale_100", "scale_200")):
                module.load_state_dict(torch.load(components[role], map_location=self.device, weights_only=True), strict=True)
            self.model.load_state_dict(
                torch.load(components["network"], map_location=self.device, weights_only=True), strict=True,
            )
            # The three scale networks are upstream plain-list members.
            for module in (self.model, *self.model.models):
                module.eval()
                module.requires_grad_(False)
                if any(not torch.isfinite(value).all() for value in module.state_dict().values()):
                    raise ValueError("Non-finite model parameters")
            with np.load(components["background"], allow_pickle=False) as stored:
                if set(stored.files) != {"mean", "precision"}:
                    raise ValueError("Unexpected background fields")
                mean, precision = stored["mean"].copy(), stored["precision"].copy()
            if mean.shape != (1,) or mean.dtype != np.float64 or precision.shape != (1, 1) or precision.dtype != np.float32:
                raise ValueError("Invalid background dimensions or dtypes")
            if not np.isfinite(mean).all() or not np.isfinite(precision).all() or precision[0, 0] <= 0:
                raise ValueError("Invalid background statistics")
            self.density = GaussianDensityTorch()
            self.density.mean = torch.from_numpy(mean).to(self.device)
            self.density.inv_cov = torch.from_numpy(precision).to(self.device)
        except Exception as error:
            raise ToolFailure("MODEL_ASSET_ERROR", "Model weights or frozen background could not be loaded") from error

    @torch.inference_mode()
    def predict(self, image: np.ndarray) -> np.ndarray:
        if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 1:
            raise ToolFailure("INVALID_INPUT", "Decoded input must contain three selected bands on a nonempty grid")
        resized = cv2.resize(image.astype(np.float32), (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR)
        tensor = torch.from_numpy(np.moveaxis(resized, -1, 0).copy()).unsqueeze(0).to(self.device)
        descriptors, _ = self.model(tensor)
        values = descriptors.permute(0, 2, 3, 1).reshape(-1, 1)
        # The upstream density first subtracts its float64 mean, then casts
        # both residual operands to float32 for the einsum and square root.
        raw = self.density.predict(values).reshape(IMAGE_SIZE, IMAGE_SIZE).cpu().numpy().copy()
        if raw.dtype != np.float32 or not np.isfinite(raw).all():
            raise ToolFailure("INFERENCE_FAILED", "Anomaly scores are non-finite or have an unexpected dtype", "Inspect source stored values and model applicability.")
        return raw


def normalize_batch(raw: np.ndarray) -> tuple[np.ndarray, dict]:
    """Upstream float32 double inversion, over this request's model grids."""
    if raw.ndim != 3 or raw.shape[0] < 1 or raw.shape[1:] != (IMAGE_SIZE, IMAGE_SIZE) or raw.dtype != np.float32:
        raise ValueError("Normalization expects one or more float32 256x256 score grids")
    if not np.isfinite(raw).all():
        raise ToolFailure("INFERENCE_FAILED", "Cannot normalize non-finite anomaly scores")
    low, high = float(raw.min()), float(raw.max())
    if not high > low:
        raise ToolFailure("INFERENCE_FAILED", "Constant anomaly scores: upstream normalization is undefined", "Use a nonconstant observation; no finite normalized score can be reported for this request.")
    normal_scores = 1 - (raw - low) / (high - low)
    normalized = 1 - normal_scores
    if not np.isfinite(normalized).all():
        raise ToolFailure("INFERENCE_FAILED", "Normalization produced non-finite anomaly scores")
    return normalized, {"min": low, "max": high, "scope": "current_request", "input_count": len(raw), "calibrated": False}
