"""Deployment weights and device checks, with no data-archive fallback."""

import json
from pathlib import Path

from .execution import ToolFailure, digest
from .geometry import CheckpointComponent, PublicModelInfo
from .paths import method_weights_dir


def select_device(requested):
    import re
    import torch

    if not isinstance(requested, str) or re.fullmatch(r"auto|cpu|cuda:\d+", requested) is None:
        raise ToolFailure("INVALID_INPUT", "Device must be auto, cpu or cuda:N")
    selected = "cuda:0" if requested == "auto" and torch.cuda.is_available() else requested
    if selected == "auto":
        selected = "cpu"
    if selected.startswith("cuda:"):
        index = int(selected.split(":")[1])
        if not torch.cuda.is_available() or index >= torch.cuda.device_count():
            raise ToolFailure("DEVICE_UNAVAILABLE", "The requested CUDA device is unavailable", "Choose an available device explicitly.")
    return torch.device(selected)


def read_weight_manifest(method_name, *, repo=None):
    """Read deployment metadata without allowing a manifest symlink to escape."""
    try:
        root = method_weights_dir(method_name, repo=repo)
        path = (root / "manifest.json").resolve()
        if not path.is_relative_to(root):
            raise ValueError("Manifest escapes the deployed method weights")
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise ValueError("Invalid deployment manifest")
        return root, manifest
    except Exception as error:
        raise ToolFailure("MODEL_ASSET_ERROR", "Model deployment manifest is invalid", "Restore the method's verified deployment assets.") from error


def weight_components(method_name, *, repo=None):
    """Validate component metadata; DRNet retains its existing singleton format."""
    root, manifest = read_weight_manifest(method_name, repo=repo)
    try:
        components = ([{"role": "detector", "file": manifest["file"],
                        "sha256": manifest["sha256"], "size_bytes": manifest["bytes"]}]
                      if method_name == "DRNet" else manifest["components"])
        if not isinstance(components, list) or not components:
            raise ValueError("Empty component list")
        roles = set()
        for item in components:
            if set(item) != {"role", "file", "sha256", "size_bytes"}:
                raise ValueError("Invalid component fields")
            if item["role"] in roles:
                raise ValueError("Duplicate component role")
            roles.add(item["role"])
            path = (root / item["file"]).resolve()
            if Path(item["file"]).is_absolute() or ".." in Path(item["file"]).parts or not path.is_relative_to(root.resolve()):
                raise ValueError("Invalid component location")
            CheckpointComponent(role=item["role"], path=f"repo/RS-Weights/{method_name}/" + item["file"],
                                sha256=item["sha256"], size_bytes=item["size_bytes"])
        return root, components
    except Exception as error:
        raise ToolFailure("MODEL_ASSET_ERROR", "Model deployment manifest is invalid", "Restore the method's verified deployment assets.") from error


def verify_weights(method_name, *, repo=None):
    root, components = weight_components(method_name, repo=repo)
    paths = {}
    for item in components:
        path = root / item["file"]
        if not path.is_file() or path.stat().st_size != item["size_bytes"] or digest(path) != item["sha256"]:
            raise ToolFailure("MODEL_ASSET_ERROR", "A required model component is missing or has an invalid checksum", "Restore the verified method weights before starting inference.")
        paths[item["role"]] = path
    return paths


def model_descriptor(method_name, assets, model_id, model_version):
    root, components = weight_components(method_name, repo=assets.roots["repo"])
    return PublicModelInfo(
        model_id=model_id, model_version=model_version,
        available=all((root / item["file"]).is_file() for item in components),
        checkpoints=[CheckpointComponent(role=item["role"], path=assets.reference(root / item["file"]),
                                         sha256=item["sha256"], size_bytes=item["size_bytes"])
                     for item in components],
    )
