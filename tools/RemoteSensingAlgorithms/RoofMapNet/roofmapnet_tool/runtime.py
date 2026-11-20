"""Numerical RoofMapNet engine. Public requests are validated by api.py."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from rs_tool_contracts.execution import ToolFailure, check_cancelled
from rs_tool_contracts.method_runtime import select_device, verify_weights
from roofmapnet.config import C, M
from roofmapnet.models.regression import MultitaskHead
from roofmapnet.models.roofmapnet import RoofMapNet
from roofmapnet.utils import recursive_to

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = Path(__file__).with_name("model.yaml")
HEAT = 128


def decode_lines(lines, scores):
    """Remove only the exact empty sentinel; preserve official repeat-first truncation."""
    lines = np.asarray(lines)
    scores = np.asarray(scores)
    if lines.ndim != 3 or lines.shape[1:] != (2, 2) or scores.shape != (len(lines),):
        raise ToolFailure("INFERENCE_FAILED", "Unexpected roof line tensor shape")
    if not np.isfinite(lines).all() or not np.isfinite(scores).all():
        raise ToolFailure("INFERENCE_FAILED", "Roof line output contains non-finite values")
    if np.any(scores < 0) or np.any(scores > 1):
        raise ToolFailure("INFERENCE_FAILED", "Roof line scores fall outside [0,1]")
    if len(lines) and not np.any(lines) and not np.any(scores):
        return lines[:0], scores[:0]
    for index in range(1, len(lines)):
        if np.array_equal(lines[index], lines[0]):
            return lines[:index], scores[:index]
    return lines, scores


class RoofStructureExtractor:
    def __init__(self, device="auto", *, repo=None):
        self.device = select_device(device)
        components = verify_weights("RoofMapNet", repo=repo)
        if set(components) != {"roof_structure"}:
            raise ToolFailure("MODEL_ASSET_ERROR", "Unexpected roof model component roles")
        C.update(C.from_yaml(filename=str(CONFIG_PATH)))
        M.update(C.model)
        model = RoofMapNet(depth=M.depth, head=lambda c_in, c_out: MultitaskHead(c_in, c_out),
                           num_stacks=M.num_stacks, num_blocks=M.num_blocks,
                           num_classes=sum(sum(M.head_size, [])))
        state = torch.load(components["roof_structure"], map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        self.model = model.to(self.device).eval()

    @staticmethod
    def _dummy_meta():
        n = 300
        return {"junc": torch.zeros(n, 2), "jtyp": torch.zeros(n, dtype=torch.uint8),
                "Lpos": torch.zeros(n + 1, n + 1, dtype=torch.uint8),
                "Lneg": torch.zeros(n + 1, n + 1, dtype=torch.uint8)}

    @staticmethod
    def _dummy_target(batch):
        return {"jmap": torch.zeros(batch, 1, HEAT, HEAT),
                "joff": torch.zeros(batch, 1, 2, HEAT, HEAT),
                "lmap": torch.zeros(batch, HEAT, HEAT)}

    _dedup_lines = staticmethod(decode_lines)

    @torch.no_grad()
    def extract_arrays(self, images, batch_size=4, cancel=None):
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        for image in images:
            if image.shape != (512, 512, 3) or image.dtype != np.uint8:
                raise ValueError("RoofMapNet requires 512x512 three-channel uint8 RGB")
        check_cancelled(cancel)
        output = []
        for start in range(0, len(images), batch_size):
            check_cancelled(cancel)
            batch = images[start:start + batch_size]
            norm = [(image.astype(float) - np.array(M.image.mean)) / np.array(M.image.stddev)
                    for image in batch]
            image_t = torch.from_numpy(np.stack([np.rollaxis(x, 2).copy() for x in norm])).float()
            count = len(batch)
            inputs = {"image": recursive_to(image_t, self.device),
                      "meta": recursive_to([self._dummy_meta() for _ in batch], self.device),
                      "target": recursive_to(self._dummy_target(count), self.device), "mode": "validation"}
            predictions = self.model(inputs)["preds"]
            check_cancelled(cancel)
            for index in range(count):
                lines, scores = decode_lines(predictions["lines"][index].cpu().numpy(),
                                             predictions["score"][index].cpu().numpy())
                # The decoder already includes its own half-cell convention. Do not shift again.
                xy = lines[:, :, ::-1].astype(np.float64) * 4.0
                output.append({"lines_grid": lines, "endpoints_pixels": xy, "scores": scores})
        return output
