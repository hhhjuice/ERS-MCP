"""Frozen public model profiles; no dataset identity is needed for inference."""

import hashlib
import json
from pathlib import Path

from rs_tool_contracts.models import DEFAULT_SHIP_MODEL, SHIP_MODEL_CLASSES
from rs_tool_contracts.execution import ToolFailure
from rs_tool_contracts.method_runtime import weight_components
from . import __version__

TOOL_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = Path(__file__).resolve().parent / "assets"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def get_spec(model_id=DEFAULT_SHIP_MODEL, *, repo=None):
    if model_id not in SHIP_MODEL_CLASSES:
        raise ValueError("Unknown P2Net model_id; query the public model catalog")
    manifest = json.loads((ASSETS_DIR / "models.json").read_text(encoding="utf-8"))
    spec = next(m for m in manifest["models"] if m["model_id"] == model_id)
    labels = json.loads((ASSETS_DIR / spec["labels_file"]).read_text(encoding="utf-8"))
    if (len(labels["classes"]) != spec["num_classes"]
            or len(set(labels["classes"])) != spec["num_classes"]
            or spec["num_classes"] != SHIP_MODEL_CLASSES[model_id]
            or labels["label_set_id"] != spec["label_set_id"]
            or labels["label_semantics"] != spec["label_semantics"]):
        raise RuntimeError("Invalid bundled public label table")
    if sha256(ASSETS_DIR / spec["labels_file"]) != spec["labels_sha256"]:
        raise RuntimeError("Public label table SHA-256 mismatch")
    root, components = weight_components("P2Net", repo=repo)
    component = next((item for item in components if item["role"] == model_id), None)
    if component is None:
        raise ToolFailure("MODEL_ASSET_ERROR", "The model is missing from the deployment manifest")
    return {**spec, "classes": labels["classes"],
            "checkpoint_file": component["file"], "checkpoint_sha256": component["sha256"],
            "checkpoint_size_bytes": component["size_bytes"],
            "checkpoint_manifest_sha256": sha256(root / "manifest.json"),
            "checkpoint_path": root / component["file"]}


def verify_checkpoint(spec):
    path = spec["checkpoint_path"]
    if not path.is_file():
        raise FileNotFoundError(f"Bundled checkpoint is missing: {path}")
    if path.stat().st_size != spec["checkpoint_size_bytes"] or sha256(path) != spec["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint size/SHA-256 mismatch: {path}")
    return path


def list_models():
    models = []
    for model_id in SHIP_MODEL_CLASSES:
        spec = get_spec(model_id)
        path = spec.pop("checkpoint_path")
        models.append({**spec, "checkpoint_path": str(path), "available": path.is_file()})
    return {"tool": "p2net", "tool_version": __version__, "default_model_id": DEFAULT_SHIP_MODEL,
            "devices": ["auto", "cpu", "cuda:N"],
            "scope": "Closed-set classification of localized optical RGB ship crops",
            "confidence_type": "uncalibrated_softmax", "models": models}
