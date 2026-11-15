"""ASD sample inference. Public entry point: detect_anomalies."""
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ["NVIDIA_TF32_OVERRIDE"] = "0"

from .api import detect_anomalies

__all__ = ["detect_anomalies"]
