"""Frozen Ultralytics RT-DETR inference for TornadoNet."""
from __future__ import annotations

import os
import re

os.environ.setdefault("YOLO_VERBOSE", "false")
os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/rs-benchmark-ultralytics")

import numpy as np
from PIL import Image

CLASS_NAMES = ("DS1-Slight", "DS2-Moderate", "DS3-Extensive", "DS4-Complete", "DS0-Undamaged")


def damage_level(name):
    match = re.search(r"DS(\d)", name)
    if not match:
        raise ValueError("Unexpected TornadoNet class name")
    return int(match.group(1))


class TornadoEngine:
    def __init__(self, device, checkpoint):
        from ultralytics import RTDETR
        self.device = device
        self.model = RTDETR(str(checkpoint))
        names = self.model.names
        self.names = list(names.values()) if isinstance(names, dict) else list(names)
        if len(self.names) != 5:
            raise ValueError("TornadoNet checkpoint does not expose five damage classes")

    def read_image(self, path):
        with Image.open(path) as image:
            source_format = image.format
            width, height = image.size
            rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        return rgb, {"width": width, "height": height, "source_channels": 3, "source_format": source_format}

    def predict(self, rgb, threshold):
        bgr = np.ascontiguousarray(rgb[:, :, ::-1])
        device = "cpu" if self.device.type == "cpu" else self.device.index or 0
        result = self.model.predict(source=bgr, imgsz=896, conf=float(threshold), device=device, verbose=False)[0]
        boxes = result.boxes
        rows = []
        if boxes is not None and len(boxes):
            xyxy = boxes.xyxy.detach().cpu().numpy()
            conf = boxes.conf.detach().cpu().numpy()
            classes = boxes.cls.detach().cpu().numpy().astype(int)
            for box, score, class_index in zip(xyxy, conf, classes):
                rows.append({
                    "bbox_pixels": [float(v) for v in box.tolist()],
                    "label_index": int(class_index),
                    "label_name": self.names[int(class_index)],
                    "damage_level": damage_level(self.names[int(class_index)]),
                    "confidence": float(score),
                })
        return rows
