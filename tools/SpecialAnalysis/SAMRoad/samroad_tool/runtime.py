"""Internal SAM-Road model and topology inference."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import math
import os
import random

import cv2
import numpy as np
import torch
import yaml
from addict import Dict

from rs_tool_contracts.execution import ToolFailure, check_cancelled
from samroad_upstream.graph_extraction import extract_graph_points
from samroad_upstream.model import SAMRoad


TOOL_DIR = Path(__file__).resolve().parents[1]
PROFILE_CONFIG = {
    "samroad-road-v1": TOOL_DIR / "configs/cityscale.yaml",
    "samroad-road-compact-v1": TOOL_DIR / "configs/spacenet.yaml",
}


def _load_config(profile: str, sam_backbone: Path) -> Dict:
    config = Dict(yaml.safe_load(PROFILE_CONFIG[profile].read_text(encoding="utf-8")))
    config.SAM_CKPT_PATH = str(sam_backbone)
    return config


def _seed_everything():
    random.seed(111)
    np.random.seed(111)
    torch.manual_seed(111)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(111)


def _patch_infos(width: int, height: int, config) -> list[tuple[int, int]]:
    """Return (x0, y0) origins; small scenes use one centered patch."""
    patch, margin = int(config.PATCH_SIZE), int(config.SAMPLE_MARGIN)
    if width < patch or height < patch:
        return [(0, 0)]
    xs = np.linspace(0, width - patch, num=max(1, int(math.ceil(width / patch))))
    ys = np.linspace(0, height - patch, num=max(1, int(math.ceil(height / patch))))
    if width >= patch + 2 * margin and height >= patch + 2 * margin:
        count = int(config.INFER_PATCHES_PER_EDGE)
        xs = np.linspace(margin, width - patch - margin, num=count)
        ys = np.linspace(margin, height - patch - margin, num=count)
    return [(int(round(x)), int(round(y))) for y in ys for x in xs]


def _crop_patches(image: np.ndarray, patch_infos, patch_size: int):
    return [image[y:y + patch_size, x:x + patch_size] for x, y in patch_infos]


class RoadNetworkEngine:
    def __init__(self, device: torch.device, components: dict[str, Path], profile: str):
        _seed_everything()
        self.device = device
        self.profile = profile
        self.config = _load_config(profile, components["sam_backbone"])
        try:
            self.net = SAMRoad(self.config)
            checkpoint = torch.load(components["checkpoint"], map_location="cpu", weights_only=True)
            state = checkpoint["state_dict"] if isinstance(checkpoint, dict) and "state_dict" in checkpoint else checkpoint
            self.net.load_state_dict(state, strict=True)
            self.net.eval().to(device)
            for parameter in self.net.parameters():
                parameter.requires_grad_(False)
        except Exception as error:
            raise ToolFailure(
                "MODEL_ASSET_ERROR",
                "SAM-Road weights could not be loaded with the pinned model definition",
                "Restore the E0 checkpoint, SAM ViT-B backbone and model configuration as one verified set.",
            ) from error

    def _batch_size(self) -> int:
        configured = int(self.config.INFER_BATCH_SIZE)
        return 1 if self.device.type == "cpu" else max(1, min(configured, 8))

    @torch.inference_mode()
    def _infer(self, rgb: np.ndarray, cancel=None):
        height, width = rgb.shape[:2]
        patch_size = int(self.config.PATCH_SIZE)
        pad_h = max(0, patch_size - height)
        pad_w = max(0, patch_size - width)
        padded = np.pad(rgb, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect") if pad_h or pad_w else rgb
        infos = _patch_infos(width, height, self.config)
        patches = _crop_patches(padded, infos, patch_size)
        batch_size = self._batch_size()

        fused_keypoint = np.zeros((padded.shape[0], padded.shape[1]), dtype=np.float32)
        fused_road = np.zeros_like(fused_keypoint)
        pixel_counter = np.zeros_like(fused_keypoint)
        features = []
        for start in range(0, len(patches), batch_size):
            check_cancelled(cancel)
            batch = torch.from_numpy(np.stack(patches[start:start + batch_size]).astype(np.float32, copy=False)).to(self.device)
            mask_scores, patch_features = self.net.infer_masks_and_img_features(batch)
            features.append((start, patch_features.detach()))
            masks = mask_scores.detach().cpu().numpy()
            for local_index, (x0, y0) in enumerate(infos[start:start + batch_size]):
                keypoint = masks[local_index, :, :, 0]
                road = masks[local_index, :, :, 1]
                fused_keypoint[y0:y0 + patch_size, x0:x0 + patch_size] += keypoint
                fused_road[y0:y0 + patch_size, x0:x0 + patch_size] += road
                pixel_counter[y0:y0 + patch_size, x0:x0 + patch_size] += 1.0

        fused_keypoint /= np.maximum(pixel_counter, 1.0)
        fused_road /= np.maximum(pixel_counter, 1.0)
        keypoint_u8 = np.clip(fused_keypoint * 255.0, 0, 255).astype(np.uint8)
        road_u8 = np.clip(fused_road * 255.0, 0, 255).astype(np.uint8)

        points = extract_graph_points(keypoint_u8, road_u8, self.config)
        if points.shape[0] == 0:
            return keypoint_u8[:height, :width], road_u8[:height, :width], points, np.zeros((0, 2), dtype=np.int32)

        import rtree
        import scipy

        index = rtree.index.Index()
        for index_value, (x, y) in enumerate(points):
            index.insert(index_value, (float(x), float(y), float(x), float(y)))

        edge_scores = defaultdict(float)
        edge_counts = defaultdict(float)
        for batch_index, (start, batch_features) in enumerate(features):
            check_cancelled(cancel)
            batch_infos = infos[start:start + int(batch_features.shape[0])]
            point_lists, pair_lists, valid_lists = [], [], []
            index_maps = []
            for x0, y0 in batch_infos:
                patch_indices = list(index.intersection((float(x0), float(y0), float(x0 + patch_size), float(y0 + patch_size))))
                index_maps.append({local: global_index for local, global_index in enumerate(patch_indices)})
                patch_points = points[patch_indices] - np.array([[x0, y0]], dtype=points.dtype)
                if patch_points.shape[0] == 0:
                    point_lists.append(np.zeros((0, 2), dtype=np.float32))
                    pair_lists.append(np.zeros((0, int(self.config.MAX_NEIGHBOR_QUERIES), 2), dtype=np.int32))
                    valid_lists.append(np.zeros((0, int(self.config.MAX_NEIGHBOR_QUERIES)), dtype=bool))
                    continue
                tree = scipy.spatial.KDTree(patch_points)
                _, neighbours = tree.query(
                    patch_points,
                    # Keep the topology width fixed; KDTree pads missing
                    # neighbours with len(patch_points), masked below.
                    k=int(self.config.MAX_NEIGHBOR_QUERIES) + 1,
                    distance_upper_bound=float(self.config.NEIGHBOR_RADIUS),
                )
                sources = np.tile(np.arange(len(patch_points))[:, None], (1, int(self.config.MAX_NEIGHBOR_QUERIES)))
                valid = neighbours[:, 1:] < len(patch_points)
                targets = np.where(valid, neighbours[:, 1:], sources)
                point_lists.append(patch_points.astype(np.float32))
                pair_lists.append(np.stack([sources, targets], axis=-1).astype(np.int32))
                valid_lists.append(valid)

            if max((array.shape[0] for array in point_lists), default=0) == 0:
                continue
            max_points = max(array.shape[0] for array in point_lists)
            collated_points = np.stack([
                np.pad(array, ((0, max_points - array.shape[0]), (0, 0))) for array in point_lists
            ])
            collated_pairs = np.stack([
                np.pad(array, ((0, max_points - array.shape[0]), (0, 0), (0, 0))) for array in pair_lists
            ])
            collated_valid = np.stack([
                np.pad(array, ((0, max_points - array.shape[0]), (0, 0))) for array in valid_lists
            ])
            scores = self.net.infer_toponet(
                batch_features,
                torch.as_tensor(collated_points, device=self.device),
                torch.as_tensor(collated_pairs, device=self.device),
                torch.as_tensor(collated_valid, device=self.device),
            )
            scores = torch.where(torch.isnan(scores), torch.full_like(scores, -100.0), scores).squeeze(-1).cpu().numpy()
            for batch_pos, mapping in enumerate(index_maps):
                for source_pos in range(scores.shape[1]):
                    for pair_pos in range(scores.shape[2]):
                        if not collated_valid[batch_pos, source_pos, pair_pos]:
                            continue
                        source_local, target_local = collated_pairs[batch_pos, source_pos, pair_pos]
                        source_global = mapping[int(source_local)]
                        target_global = mapping[int(target_local)]
                        edge_scores[(source_global, target_global)] += float(scores[batch_pos, source_pos, pair_pos])
                        edge_counts[(source_global, target_global)] += 1.0

        edges = []
        for (source, target), total in edge_scores.items():
            score = total / edge_counts[(source, target)]
            if score > float(self.config.TOPO_THRESHOLD):
                edges.append((int(source), int(target)))
        edge_array = np.asarray(edges, dtype=np.int32).reshape(-1, 2)
        valid_nodes = (
            (points[:, 0] >= 0) & (points[:, 0] < width) &
            (points[:, 1] >= 0) & (points[:, 1] < height)
        )
        remap = np.full(len(points), -1, dtype=np.int64)
        remap[np.flatnonzero(valid_nodes)] = np.arange(int(valid_nodes.sum()))
        if edge_array.size:
            edge_array = edge_array[valid_nodes[edge_array[:, 0]] & valid_nodes[edge_array[:, 1]]]
            edge_array = remap[edge_array]
        points = points[valid_nodes]
        return keypoint_u8[:height, :width], road_u8[:height, :width], points.astype(np.float32), edge_array

    def predict(self, rgb: np.ndarray, cancel=None):
        keypoint, road, points, edges = self._infer(rgb, cancel=cancel)
        if not np.isfinite(points).all():
            raise ToolFailure("INFERENCE_FAILED", "SAM-Road produced non-finite node coordinates")
        return {"keypoint_mask": keypoint, "road_mask": road, "nodes_xy": points, "edges": edges}
