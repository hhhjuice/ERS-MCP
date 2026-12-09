"""HiFRD-SegFormer architecture and single-image sliding-window inference."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from transformers import SegformerConfig, SegformerModel

IMG_SIZE = 512
OVERLAP = 256
NUM_CLASSES = 4
COARSE_NUM_CLASSES = 3
FINE_NUM_CLASSES = 2
DECODE_CHANNELS = 256
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
CLASS_NAMES = ("Background", "PV-installed roof", "Metal pitched roof", "Non-metal flat roof")


class DetailDecodeHead(nn.Module):
    def __init__(self, encoder_channels, decode_channels=DECODE_CHANNELS,
                 coarse_classes=COARSE_NUM_CLASSES, fine_classes=FINE_NUM_CLASSES):
        super().__init__()
        self.num_stages = len(encoder_channels)
        self.align_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(ch, decode_channels, 1, bias=False),
                nn.BatchNorm2d(decode_channels), nn.ReLU(inplace=True),
            ) for ch in encoder_channels
        ])
        self.fuse_conv = nn.Sequential(
            nn.Conv2d(decode_channels * self.num_stages, decode_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(decode_channels), nn.ReLU(inplace=True),
        )
        self.up1 = nn.Sequential(
            nn.ConvTranspose2d(decode_channels, decode_channels // 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(decode_channels // 2), nn.ReLU(inplace=True),
            nn.Conv2d(decode_channels // 2, decode_channels // 2, 3, padding=1, bias=False),
            nn.BatchNorm2d(decode_channels // 2), nn.ReLU(inplace=True),
        )
        self.up2 = nn.Sequential(
            nn.ConvTranspose2d(decode_channels // 2, decode_channels // 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(decode_channels // 4), nn.ReLU(inplace=True),
            nn.Conv2d(decode_channels // 4, decode_channels // 4, 3, padding=1, bias=False),
            nn.BatchNorm2d(decode_channels // 4), nn.ReLU(inplace=True),
        )
        self.coarse_head = nn.Conv2d(decode_channels // 4, coarse_classes, 1)
        self.fine_head = nn.Conv2d(decode_channels // 4, fine_classes, 1)

    def forward(self, features):
        target_h, target_w = features[0].shape[2:]
        aligned = []
        for index, feature in enumerate(features):
            value = self.align_convs[index](feature)
            if value.shape[2:] != (target_h, target_w):
                value = F.interpolate(value, size=(target_h, target_w), mode="bilinear", align_corners=False)
            aligned.append(value)
        x = self.up2(self.up1(self.fuse_conv(torch.cat(aligned, dim=1))))
        return {"coarse": self.coarse_head(x), "fine": self.fine_head(x)}


class SegFormerHierarchicalDetail(nn.Module):
    def __init__(self, decode_channels=DECODE_CHANNELS):
        super().__init__()
        config = SegformerConfig(
            num_channels=3,
            hidden_sizes=[64, 128, 320, 512],
            depths=[3, 4, 6, 3],
            num_attention_heads=[1, 2, 5, 8],
            sr_ratios=[8, 4, 2, 1],
            mlp_ratios=[4, 4, 4, 4],
            patch_sizes=[7, 3, 3, 3],
            strides=[4, 2, 2, 2],
            decoder_hidden_size=768,
            drop_path_rate=0.0,
            reshape_last_stage=True,
        )
        self.encoder = SegformerModel(config)
        with torch.no_grad():
            hidden = self.encoder(pixel_values=torch.zeros(1, 3, IMG_SIZE, IMG_SIZE),
                                  output_hidden_states=True, return_dict=True).hidden_states
        self.hs_indices = list(range(len(hidden) - 4, len(hidden)))
        channels = [hidden[i].shape[2] if hidden[i].ndim == 3 else hidden[i].shape[1] for i in self.hs_indices]
        self.decode_head = DetailDecodeHead(channels, decode_channels)

    def forward(self, pixel_values):
        all_hidden = self.encoder(pixel_values=pixel_values, output_hidden_states=True, return_dict=True).hidden_states
        features = []
        for index in self.hs_indices:
            value = all_hidden[index]
            if value.ndim == 3:
                batch, length, channels = value.shape
                side = int(length ** 0.5)
                value = value.permute(0, 2, 1).reshape(batch, channels, side, side)
            features.append(value)
        return self.decode_head(features)


def hierarchical_to_final_probs(outputs):
    coarse = torch.softmax(outputs["coarse"].float(), dim=1)
    fine = torch.softmax(outputs["fine"].float(), dim=1)
    return torch.cat([
        coarse[:, 0:1],
        coarse[:, 1:2],
        coarse[:, 2:3] * fine[:, 0:1],
        coarse[:, 2:3] * fine[:, 1:2],
    ], dim=1)


def normalize_patch(patch):
    value = patch.astype(np.float32) / 255.0
    value = (value - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(value.transpose(2, 0, 1))


def read_rgb(path):
    try:
        import rasterio
    except ImportError:
        rasterio = None
    if rasterio is not None:
        with rasterio.Env(GDAL_VRT_ENABLE_PYTHON="NO"):
            source = None
            for driver in ("GTiff", "PNG", "JPEG"):
                try:
                    source = rasterio.open(path, driver=driver)
                    break
                except rasterio.errors.RasterioIOError:
                    continue
            if source is not None:
                with source:
                    if source.driver not in {"GTiff", "PNG", "JPEG"}:
                        raise ValueError("Supported RGB input containers are GTiff, PNG and JPEG")
                    data = source.read()
                    profile = source.profile.copy()
                    bands = source.count
                    dtypes = list(source.dtypes)
                    crs = source.crs.to_string() if source.crs else None
                    crs_wkt = source.crs.to_wkt() if source.crs else None
                    affine = list(source.transform)[:6]
                    height, width = source.height, source.width
                if data.shape[0] == 1:
                    data = np.repeat(data, 3, axis=0)
                else:
                    data = data[:3]
                    if data.shape[0] < 3:
                        data = np.repeat(data[:1], 3, axis=0)
                image = np.transpose(data, (1, 2, 0))
                if image.dtype != np.uint8:
                    maximum = float(np.nanmax(image)) if np.isfinite(image).any() else 1.0
                    image = (image.astype(np.float32) / (maximum or 1.0) * 255.0).clip(0, 255).astype(np.uint8)
                return np.ascontiguousarray(image), {
                    "width": width, "height": height, "source_band_count": bands, "stored_dtypes": dtypes,
                    "source_crs": crs, "source_crs_wkt": crs_wkt, "affine": affine,
                    "georeferenced": crs is not None, "profile": profile,
                }
    with Image.open(path) as image:
        original = image.convert("RGB")
        width, height = original.size
        array = np.asarray(original, dtype=np.uint8)
    return np.ascontiguousarray(array), {
        "width": width, "height": height, "source_band_count": 3,
        "stored_dtypes": ["uint8"], "source_crs": None, "source_crs_wkt": None,
        "affine": None, "georeferenced": False, "profile": None,
    }


class HiFRDEngine:
    def __init__(self, device, checkpoints):
        self.device = device
        self.models = []
        for checkpoint in checkpoints:
            model = SegFormerHierarchicalDetail().to(device)
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
            state = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
            model.load_state_dict(state)
            model.eval()
            self.models.append(model)

    @staticmethod
    def _starts(length):
        if length <= IMG_SIZE:
            return [0]
        stride = IMG_SIZE - OVERLAP
        values = list(range(0, length - IMG_SIZE + 1, stride))
        last = length - IMG_SIZE
        if not values or values[-1] != last:
            values.append(last)
        return sorted(set(values))

    @torch.inference_mode()
    def predict(self, image):
        height, width = image.shape[:2]
        probability_sum = np.zeros((NUM_CLASSES, height, width), dtype=np.float32)
        count = np.zeros((height, width), dtype=np.float32)
        for y1 in self._starts(height):
            for x1 in self._starts(width):
                y2, x2 = min(y1 + IMG_SIZE, height), min(x1 + IMG_SIZE, width)
                patch = image[y1:y2, x1:x2]
                valid_h, valid_w = patch.shape[:2]
                padded = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
                padded[:valid_h, :valid_w] = patch
                tensor = normalize_patch(padded).unsqueeze(0).to(self.device)
                probability = None
                for model in self.models:
                    current = hierarchical_to_final_probs(model(tensor))
                    probability = current if probability is None else probability + current
                probability = (probability / len(self.models))[0].float().cpu().numpy()
                probability_sum[:, y1:y2, x1:x2] += probability[:, :valid_h, :valid_w]
                count[y1:y2, x1:x2] += 1.0
        probability_sum /= np.maximum(count[None, :, :], 1.0)
        class_map = probability_sum.argmax(axis=0).astype(np.uint8)
        return class_map, probability_sum


def save_maps(class_map, probabilities, metadata, class_path, probability_path):
    try:
        import rasterio
        profile = metadata.get("profile")
        if profile is None:
            raise ValueError("no raster profile")
        profile.update(count=1, dtype="uint8", compress="deflate", nodata=None, photometric="MINISBLACK")
        with rasterio.open(class_path, "w", **profile) as destination:
            destination.write(class_map[None])
        profile.update(count=4, dtype="float32")
        profile.pop("photometric", None)
        with rasterio.open(probability_path, "w", **profile) as destination:
            destination.write(probabilities.astype(np.float32))
    except Exception:
        import tifffile
        tifffile.imwrite(class_path, class_map)
        tifffile.imwrite(probability_path, probabilities.astype(np.float32))
