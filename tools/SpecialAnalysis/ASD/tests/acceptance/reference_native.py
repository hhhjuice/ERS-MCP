"""Maintenance-only original-source inference, executed by --source-python.

This adapter never imports the deployed tool or the reproduction fas_runtime.
It reads submitted source files with the author's reader and preprocessing,
loads the fixed deployed background, and forbids background fitting.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys


BANDS = (110, 70, 33)
SOURCES = (
    "models/asd_encoder.py", "models/__init__.py", "utils/FDFE.py",
    "utils/__init__.py", "utils/img_io.py", "criterions/density.py",
    "configs/FAS/asd_config.yaml", "runners/base_runner.py",
    "datasets/fas_dataset.py",
)


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def model_digest(model):
    value = hashlib.sha256()
    for label, module in [("network", model), *[(f"scale-{i}", item) for i, item in enumerate(model.models)]]:
        for key, tensor in sorted(module.state_dict().items()):
            value.update(f"{label}/{key}".encode())
            value.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return value.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method-source", type=Path, required=True)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", required=True)
    args = parser.parse_args()
    if args.device != "cpu" and not re.fullmatch(r"cuda:\d+", args.device):
        parser.error("Reference inference requires an explicit cpu or cuda:N device")
    source = args.method_source.resolve(strict=True)
    for name in SOURCES:
        if not (source / name).is_file():
            raise FileNotFoundError(f"Required original source is missing: {name}")
    source_hashes = {name: sha256(source / name) for name in SOURCES}
    request = json.loads(args.request.read_text(encoding="utf-8"))
    checkpoints = {role: Path(path).resolve(strict=True) for role, path in request["checkpoints"].items()}
    if set(checkpoints) != {"network", "scale_050", "scale_100", "scale_200"}:
        raise ValueError("Expected the original main checkpoint and three scale checkpoints")
    background = Path(request["background"]).resolve(strict=True)
    immutable = {str(path): sha256(path) for path in [*checkpoints.values(), background]}
    args.output_dir.mkdir(parents=True, exist_ok=False)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    sys.path.insert(0, str(source))

    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    import cv2
    import numpy as np
    import torch
    from models.asd_encoder import ASD_Encoder
    from criterions.density import GaussianDensityTorch
    from utils.img_io import read_img

    device = torch.device(args.device)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Only CPU and CUDA references are supported")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Requested CUDA reference is unavailable")
        torch.cuda.set_device(device)
    random.seed(111)
    np.random.seed(111)
    torch.manual_seed(111)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)

    def forbid_fit(*_args, **_kwargs):
        raise AssertionError("Reference inference must never fit a background")

    GaussianDensityTorch.fit = forbid_fit
    model = ASD_Encoder(pH=15, pW=15, imH=256, imW=256,
                        scales="0.5, 1.0, 2.0", class_number=3,
                        latent_dim=1, device=str(device), first_channel=3).to(device)
    for module, role in zip(model.models, ("scale_050", "scale_100", "scale_200")):
        module.load_state_dict(torch.load(checkpoints[role], map_location=device, weights_only=True), strict=True)
    model.load_state_dict(torch.load(checkpoints["network"], map_location=device, weights_only=True), strict=True)
    for module in [model, *model.models]:
        module.eval()
        module.requires_grad_(False)
    parameter_hash = model_digest(model)
    with np.load(background, allow_pickle=False) as stored:
        mean = stored["mean"].copy()
        precision = stored["precision"].copy()
    if mean.dtype != np.float64 or precision.dtype != np.float32:
        raise ValueError("The reference requires the original mean/precision dtypes")
    if mean.shape != (1,) or precision.shape != (1, 1):
        raise ValueError("Invalid fixed background dimensions")
    density = GaussianDensityTorch()
    density.mean = torch.from_numpy(mean).to(device)
    density.inv_cov = torch.from_numpy(precision).to(device)
    transforms = A.Compose([A.ToFloat(max_value=1.0), A.Resize(height=256, width=256, p=1), ToTensorV2(p=1)])
    raw, shapes, inputs = [], [], []
    for index, entry in enumerate(request["inputs"]):
        path = Path(entry["path"]).resolve(strict=True)
        # These are the original reader, original band order and original transforms.
        selected = read_img(str(path))[:, :, list(BANDS)]
        converted = A.ToFloat(max_value=1.0)(image=selected)["image"]
        tensor = transforms(image=selected)["image"].unsqueeze(0).to(device)
        np.save(args.output_dir / f"{index:04d}-decoded.npy", converted, allow_pickle=False)
        np.save(args.output_dir / f"{index:04d}-preprocessed.npy", tensor.detach().cpu().numpy(), allow_pickle=False)
        with torch.inference_mode():
            descriptors, _ = model(tensor)
            values = descriptors.permute(0, 2, 3, 1).reshape(-1, 1)
            scores = density.predict(values).reshape(256, 256).cpu().numpy().copy()
        if scores.dtype != np.float32 or not np.isfinite(scores).all():
            raise ValueError("Original inference did not produce finite float32 scores")
        raw.append(scores)
        shapes.append(selected.shape[:2])
        inputs.append({"input_index": index, "sha256": sha256(path), "decoded_dtype": str(selected.dtype),
                       "decoded_shape": list(selected.shape), "converted_dtype": str(converted.dtype)})
    raw = np.stack(raw)
    low, high = float(raw.min()), float(raw.max())
    if not high > low:
        raise ValueError("Original request min/max normalization is undefined for constant scores")
    normal_scores = 1 - (raw - low) / (high - low)
    normalized = 1 - normal_scores
    for index, (score, norm, (height, width)) in enumerate(zip(raw, normalized, shapes)):
        native = cv2.resize(score, (width, height), interpolation=cv2.INTER_LINEAR)
        # This is the existing reproduction's native-grid export convention.
        native_normalized = ((native - low) / (high - low)).astype(np.float32)
        np.savez_compressed(args.output_dir / f"{index:04d}-scores.npz", raw_model=score,
                            normalized_model=norm, raw_native=native, normalized_native=native_normalized)
    if model_digest(model) != parameter_hash:
        raise AssertionError("Original model parameters changed during inference")
    if source_hashes != {name: sha256(source / name) for name in SOURCES}:
        raise AssertionError("Original source changed during inference")
    if immutable != {path: sha256(path) for path in immutable}:
        raise AssertionError("Model assets changed during inference")
    revision = subprocess.run(["git", "-C", str(source), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    write_json(args.output_dir / "reference.json", {
        "status": "passed", "device": str(device), "source_revision": revision,
        "source_sha256": source_hashes, "parameter_sha256": parameter_hash,
        "checkpoint_sha256": {role: sha256(path) for role, path in checkpoints.items()},
        "background_sha256": sha256(background), "background_fit_called": False,
        "inputs": inputs, "normalization": {"min": low, "max": high, "scope": "current_request"},
        "versions": {"torch": torch.__version__, "numpy": np.__version__, "opencv": cv2.__version__,
                     "albumentations": A.__version__, "python": sys.version.split()[0]},
        "tf32": False, "source_and_assets_unchanged": True,
    })


if __name__ == "__main__":
    main()
