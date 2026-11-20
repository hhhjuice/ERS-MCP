"""Explicit CPU/CUDA selection shared by all entry points."""

import re

import torch


def resolve_device(requested):
    if not isinstance(requested, str) or not re.fullmatch(r"auto|cpu|cuda(?::[0-9]+)?", requested):
        raise ValueError("Invalid device; use auto, cpu, cuda or cuda:N")
    if requested == "auto":
        requested = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(requested)
    if device.type == "cuda":
        if torch.version.cuda is None:
            raise RuntimeError("CPU-only PyTorch; install this tool's locked CUDA environment with uv sync --frozen")
        if not torch.cuda.is_available():
            raise RuntimeError("No CUDA device available; check the NVIDIA driver, device access and CUDA_VISIBLE_DEVICES")
        index = device.index if device.index is not None else torch.cuda.current_device()
        count = torch.cuda.device_count()
        if index >= count:
            raise ValueError(f"CUDA device {index} is out of range; {count} device(s) are visible")
        device = torch.device("cuda", index)
    return device


def configure_runtime(device):
    torch.set_num_threads(8)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
