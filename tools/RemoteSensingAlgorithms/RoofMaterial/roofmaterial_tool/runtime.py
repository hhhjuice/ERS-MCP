"""Internal TensorFlow rooftop-material ensemble."""
from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np

CLASS_NAMES = [
    "Solar panels", "Brown tiles", "Orange tiles", "Black tiles",
    "Dark membranes", "White membranes", "Asbestos-containing slates",
    "Non-asbestos slates", "Corrugated asbestos-cement sheets", "Gravel",
    "Vegetation", "Metals",
]
BRIGHTNESS_MIN = 0.2
BRIGHTNESS_MAX = 0.9
HOG_ORIENTATIONS = 32
HOG_MIN_THRESHOLD = 5
HOG_MAX_THRESHOLD = 15
HOG_ACCUMULATION_THRESHOLD = 30


def _clahe_channels(bgr: np.ndarray) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return np.stack([clahe.apply(bgr[..., index]) for index in range(3)], axis=-1)


def _rotate_if_anisotropic(bgr_normalized: np.ndarray) -> np.ndarray:
    from skimage.feature import hog

    result = bgr_normalized.copy()
    # Upstream stores the patch in BGR order and uses those weights.
    pan = 0.1140 * result[..., 0] + 0.5870 * result[..., 1] + 0.2989 * result[..., 2]
    features, _ = hog(pan, orientations=HOG_ORIENTATIONS, pixels_per_cell=(8, 8),
                      cells_per_block=(1, 1), visualize=True)
    orientation_scores = np.zeros(HOG_ORIENTATIONS)
    for index, value in enumerate(features):
        orientation_scores[index % HOG_ORIENTATIONS] += value
    accumulated = np.sum((orientation_scores > HOG_MIN_THRESHOLD) & (orientation_scores < HOG_MAX_THRESHOLD))
    if accumulated < HOG_ACCUMULATION_THRESHOLD:
        height, width = pan.shape
        angle = float(np.argmax(orientation_scores)) * (180.0 / HOG_ORIENTATIONS)
        matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
        for channel in range(3):
            result[..., channel] = cv2.warpAffine(result[..., channel], matrix, (width, height))
    return result


class RoofMaterialEnsemble:
    def __init__(self, device_requested: str, components: dict[str, Path]):
        self.device_requested = device_requested
        if device_requested == "cpu":
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        import tensorflow as tf
        self.tf = tf
        gpus = tf.config.list_physical_devices("GPU")
        for gpu in gpus:
            try:
                tf.config.experimental.set_memory_growth(gpu, True)
            except RuntimeError:
                pass
        self.gpu_name = None
        if device_requested.startswith("cuda:"):
            index = int(device_requested.split(":")[1])
            if index >= len(gpus):
                raise RuntimeError(f"TensorFlow GPU index {index} is unavailable")
            self.device_name = f"/GPU:{index}"
            self.gpu_name = tf.config.experimental.get_device_details(gpus[index]).get("device_name")
        elif device_requested == "cpu":
            self.device_name = "/CPU:0"
        elif device_requested == "auto" and gpus:
            self.device_name = "/GPU:0"
            self.gpu_name = tf.config.experimental.get_device_details(gpus[0]).get("device_name")
        else:
            self.device_name = "/CPU:0"
        self.models = []
        with tf.device(self.device_name):
            for role in sorted(components, key=lambda value: int(value.rsplit("_", 1)[-1])):
                self.models.append(tf.keras.models.load_model(components[role], compile=False))
        if len(self.models) != 12:
            raise RuntimeError("The rooftop-material ensemble requires exactly 12 models")

    def preprocess(self, rgb: np.ndarray):
        bgr = np.ascontiguousarray(rgb[..., ::-1])
        enhanced = _clahe_channels(bgr)
        hsv = cv2.cvtColor(enhanced, cv2.COLOR_BGR2HSV)
        brightness = float(np.median(hsv[..., 2]) / 255.0)
        normalized = _rotate_if_anisotropic(enhanced.astype(np.float32) / 255.0)
        return normalized.astype(np.float32), brightness

    def predict(self, rgb: np.ndarray) -> np.ndarray:
        image, _ = self.preprocess(rgb)
        batch = image[None, ...]
        with self.tf.device(self.device_name):
            predictions = [model(batch, training=False).numpy()[0] for model in self.models]
        probability = np.mean(np.stack(predictions, axis=0), axis=0)
        probability = probability / probability.sum()
        return probability.astype(np.float32)
