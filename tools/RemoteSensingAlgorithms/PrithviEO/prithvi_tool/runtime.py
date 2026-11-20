"""Internal Prithvi-EO-2.0 inference engine."""
from __future__ import annotations

from pathlib import Path
import os
import random
import sys

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import torch
from terratorch.cli_tools import LightningInferenceModel, build_lightning_cli

from rs_tool_contracts.execution import ToolFailure, check_cancelled


TOOL_DIR = Path(__file__).resolve().parents[1]
MODEL_CONFIG = {
    "prithvi-flood-v2": TOOL_DIR / "configs/flood.yaml",
    "prithvi-burn-scar-v2": TOOL_DIR / "configs/burn.yaml",
}
WINDOW_SIZE = 512


def _seed_everything():
    random.seed(111)
    np.random.seed(111)
    torch.manual_seed(111)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(111)


class PrithviEngine:
    def __init__(self, device: torch.device, checkpoint: Path, model_id: str):
        _seed_everything()
        self.device = device
        self.model_id = model_id
        try:
            original_argv = sys.argv
            sys.argv = sys.argv[:1]
            try:
                cli = build_lightning_cli([
                    "--config", str(MODEL_CONFIG[model_id]),
                    "--trainer.accelerator", "cpu",
                    "--trainer.devices", "1",
                    "--trainer.precision", "32-true",
                ], run=False)
            finally:
                sys.argv = original_argv
            self.inference_model = LightningInferenceModel(
                cli.trainer, cli.model, cli.datamodule, checkpoint_path=checkpoint,
            )
            self.task = self.inference_model.model
            self.datamodule = self.inference_model.datamodule
            self.task.eval().to(device)
            for parameter in self.task.parameters():
                parameter.requires_grad_(False)
        except Exception as error:
            raise ToolFailure(
                "MODEL_ASSET_ERROR",
                "Prithvi weights could not be loaded with the pinned TerraTorch configuration",
                "Restore the verified checkpoint, configuration and TerraTorch environment together.",
            ) from error

    def _run_window(self, window: np.ndarray) -> np.ndarray:
        transformed = self.datamodule.test_transform(image=window)
        image = transformed["image"] if isinstance(transformed, dict) else transformed
        if not isinstance(image, torch.Tensor):
            image = torch.as_tensor(image)
        if image.ndim == 3:
            image = image.unsqueeze(0)
        if image.ndim != 4:
            raise ToolFailure("INFERENCE_FAILED", "The model preprocessing did not produce a batched image tensor")
        image = self.datamodule.aug({"image": image})["image"].to(self.device, dtype=torch.float32)
        with torch.inference_mode():
            output = self.task(image, temporal_coords=None, location_coords=None).output
            if output.ndim != 4 or output.shape[1] != 2:
                raise ToolFailure("INFERENCE_FAILED", "The segmentation model did not return two-class logits")
            probabilities = torch.softmax(output, dim=1)[0, 1]
        return probabilities.cpu().numpy().astype(np.float32)

    def predict(self, six_band_image: np.ndarray, cancel=None) -> np.ndarray:
        height, width = six_band_image.shape[:2]
        pad_h = (WINDOW_SIZE - height % WINDOW_SIZE) % WINDOW_SIZE
        pad_w = (WINDOW_SIZE - width % WINDOW_SIZE) % WINDOW_SIZE
        if height < WINDOW_SIZE:
            pad_h = WINDOW_SIZE - height
        if width < WINDOW_SIZE:
            pad_w = WINDOW_SIZE - width
        padded = np.pad(six_band_image, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect") if pad_h or pad_w else six_band_image
        probability = np.zeros(padded.shape[:2], dtype=np.float32)
        for row in range(0, padded.shape[0], WINDOW_SIZE):
            for col in range(0, padded.shape[1], WINDOW_SIZE):
                check_cancelled(cancel)
                prediction = self._run_window(padded[row:row + WINDOW_SIZE, col:col + WINDOW_SIZE])
                if prediction.shape != (WINDOW_SIZE, WINDOW_SIZE) or not np.isfinite(prediction).all():
                    raise ToolFailure("INFERENCE_FAILED", "The segmentation model returned an invalid probability window")
                probability[row:row + WINDOW_SIZE, col:col + WINDOW_SIZE] = prediction
        return probability[:height, :width]
