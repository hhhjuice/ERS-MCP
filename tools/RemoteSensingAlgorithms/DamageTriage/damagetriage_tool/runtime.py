"""Internal Damage-TriageFormer crop-mode model."""
from __future__ import annotations

import json
import os
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from transformers import DINOv3ViTConfig, DINOv3ViTModel

from rs_tool_contracts.execution import ToolFailure

CLASS_NAMES = [
    "Undamaged", "Partial Roof Damage", "Total Roof Damage",
    "Partial Structural Damage", "Total Structural Collapse",
]
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
SIZE = 224
CONFIG_FILE = Path(__file__).resolve().parents[1] / "configs/dinov3_vitl16.json"


class GatedDinoCrop(nn.Module):
    """Full fine-tuned DINOv3 ViT-L/16 crop classifier."""

    def __init__(self):
        super().__init__()
        config = DINOv3ViTConfig.from_dict(json.loads(CONFIG_FILE.read_text(encoding="utf-8")))
        self.vit = DINOv3ViTModel(config)
        dim = self.vit.config.hidden_size
        self.gate = nn.Linear(dim, 1)
        self.leaf = nn.Linear(dim, len(CLASS_NAMES) - 1)
        self.aux = nn.Linear(dim, 1)

    def forward(self, pixel_values):
        cls = self.vit(pixel_values=pixel_values).last_hidden_state[:, 0]
        gate = torch.sigmoid(self.gate(cls))
        leaf = torch.softmax(self.leaf(cls), dim=-1)
        return torch.cat([1 - gate, gate * leaf], dim=1)


class DamageTriageEngine:
    def __init__(self, device: torch.device, checkpoint: Path):
        torch.set_num_threads(max(1, int(os.environ.get("RS_TOOL_CPU_THREADS", "4"))))
        try:
            self.model = GatedDinoCrop()
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            # Transformers 5 wraps the DINOv3 encoder as ``model`` while the
            # released checkpoint uses the pre-5.x flattened encoder keys.
            remapped = {
                ("vit.model." + key[4:] if key.startswith("vit.layer.") else key): value
                for key, value in state.items()
            }
            self.model.load_state_dict(remapped, strict=True)
            self.model.eval().to(device)
            for parameter in self.model.parameters():
                parameter.requires_grad_(False)
        except Exception as error:
            raise ToolFailure(
                "MODEL_ASSET_ERROR",
                "Damage-TriageFormer checkpoint could not be loaded with the pinned DINOv3 ViT-L definition",
                "Restore the verified crop-mode checkpoint and the local DINOv3 architecture configuration.",
            ) from error
        self.device = device

    @torch.inference_mode()
    def predict(self, rgb_crops: list[np.ndarray]) -> np.ndarray:
        if not rgb_crops:
            return np.zeros((0, len(CLASS_NAMES)), dtype=np.float32)
        batch = []
        for rgb in rgb_crops:
            bgr = np.ascontiguousarray(rgb[:, :, ::-1])
            crop = cv2.resize(bgr, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
            ok, encoded = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if not ok:
                raise ToolFailure("INFERENCE_FAILED", "Could not apply the upstream JPEG-90 crop round trip")
            decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)[:, :, ::-1]
            normalized = (decoded.astype(np.float32) / 255.0 - MEAN) / STD
            batch.append(np.ascontiguousarray(normalized.transpose(2, 0, 1)))
        tensor = torch.from_numpy(np.stack(batch)).to(self.device, dtype=torch.float32)
        probability = self.model(tensor).float().cpu().numpy()
        if probability.shape != (len(rgb_crops), len(CLASS_NAMES)) or not np.isfinite(probability).all():
            raise ToolFailure("INFERENCE_FAILED", "The damage classifier returned invalid probabilities")
        return probability.astype(np.float32)
