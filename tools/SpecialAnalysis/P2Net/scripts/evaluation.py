"""Offline maintenance evaluation; excluded from the inference Python package.

Import this module explicitly from maintenance workflows. It is never registered
as a Python/CLI/MCP inference operation and is not included in the method wheel.
"""

import csv
import importlib.metadata
import json
import platform
import sys
import time
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import PurePosixPath

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm import tqdm

from p2net_tool import __version__
from p2net_tool.inference import image_tensor, inference_session
from p2net_tool.registry import TOOL_DIR, get_spec, sha256

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def maintenance_spec(dataset_name, variant):
    root = TOOL_DIR.parents[2]
    metadata = root / "docs/候选方法复现结果记录/contract-v3-2026-10-15/source-metadata"
    mappings = json.loads((metadata / "p2net-migration.json").read_text())["models"]
    mapping = next(row for row in mappings if row["dataset"] == dataset_name and row["variant"] == variant)
    originals = json.loads((metadata / "P2Net/models.json").read_text())["models"]
    original = next(row for row in originals if row["model_id"] == mapping["old_model_id"])
    return {**get_spec(mapping["model_id"]), "source_classes": mapping["source_classes"],
            "reference_AA_percent": original["reference_AA_percent"]}


def environment_info(device):
    packages = ["torch", "torchvision", "pretrainedmodels", "numpy", "Pillow",
                "opencv-python-headless", "tqdm", "mcp"]
    return {
        "python": platform.python_version(), "platform": platform.platform(),
        "tool_version": __version__, "device": str(device), "cpu_threads": torch.get_num_threads(),
        "torch_cuda_build": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "gpu_capability": list(torch.cuda.get_device_capability(device)) if device.type == "cuda" else None,
        "torch_cuda_arch_list": torch.cuda.get_arch_list() if device.type == "cuda" else [],
        "cudnn_version": torch.backends.cudnn.version() if device.type == "cuda" else None,
        "tf32_matmul": torch.backends.cuda.matmul.allow_tf32 if device.type == "cuda" else False,
        "tf32_cudnn": torch.backends.cudnn.allow_tf32 if device.type == "cuda" else False,
        "packages": {name: importlib.metadata.version(name) for name in packages},
        "source_sha256": {str(path.relative_to(TOOL_DIR)): sha256(path)
                          for path in sorted((TOOL_DIR / "p2net_tool").rglob("*.py"))},
        "uv_lock_sha256": sha256(TOOL_DIR / "uv.lock"),
    }


def inspect_archive(path, expected_classes, frozen_classes):
    """Keep the same lexicographic class ordering as torchvision.ImageFolder."""
    splits = defaultdict(list)
    with zipfile.ZipFile(path) as archive:
        for info in archive.infolist():
            parts = PurePosixPath(info.filename).parts
            if info.is_dir() or len(parts) < 4 or "__MACOSX" in parts:
                continue
            if PurePosixPath(info.filename).suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            split = parts[1].lower()
            if split == "val":
                split = "valid"
            if split in {"train", "valid", "test"}:
                splits[split].append((parts[2], info.filename))
    classes = sorted({name for name, _ in splits["train"]})
    if len(classes) != expected_classes:
        raise ValueError("{}: expected {} classes, found {}".format(
            path, expected_classes, len(classes)))
    if classes != frozen_classes:
        raise ValueError(f"{path}: archive class order differs from bundled labels")
    for split in ("train", "valid", "test"):
        found = {name for name, _ in splits[split]}
        if found != set(classes):
            raise ValueError("{}: {} has a different class set".format(path, split))
        splits[split].sort()
    return classes, splits


class ZipImageFolder(Dataset):
    def __init__(self, path, classes, samples):
        self.path = path
        self.class_to_idx = {name: index for index, name in enumerate(classes)}
        self.samples = samples
        self.archive = None

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        if self.archive is None:
            self.archive = zipfile.ZipFile(self.path)
        class_name, member = self.samples[index]
        with self.archive.open(member) as stream:
            with Image.open(stream) as image:
                tensor = image_tensor(image)
        return tensor, self.class_to_idx[class_name], member

    def __getstate__(self):
        state = self.__dict__.copy()
        state["archive"] = None
        return state

def evaluate(args, dataset_name, variant, output_dir, runner):
    settings = maintenance_spec(dataset_name, variant)
    archive_path = args.data_root / "P²Net-Datasets" / (dataset_name + "-" + variant + ".zip")
    checkpoint = settings["checkpoint_path"]
    if not archive_path.is_file():
        raise FileNotFoundError(archive_path)
    classes, splits = inspect_archive(archive_path, settings["num_classes"], settings["source_classes"])
    dataset = ZipImageFolder(archive_path, classes, splits["test"])
    complete = args.limit is None or args.limit >= len(dataset)
    selected = dataset if complete else Subset(dataset, range(args.limit))
    device = runner.device
    loader = DataLoader(selected, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, pin_memory=device.type == "cuda",
                        **({"multiprocessing_context": "spawn"} if args.workers else {}))
    confusion = np.zeros((len(classes), len(classes)), dtype=np.int64)
    predictions = []
    top5_correct = 0
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    with torch.no_grad():
        for images, labels, members in tqdm(loader, desc=dataset_name + "-" + variant, file=sys.stderr):
            # Preserve the official test call and use its first classification output.
            probabilities = runner.probabilities(images)
            confidence, predicted = probabilities.max(dim=1)
            top5 = probabilities.topk(min(5, len(classes)), dim=1).indices
            top5_correct += (top5 == labels[:, None]).any(dim=1).sum().item()
            np.add.at(confusion, (labels.numpy(), predicted.numpy()), 1)
            for member, label, prediction, score in zip(
                    members, labels.tolist(), predicted.tolist(), confidence.tolist()):
                predictions.append({"image": member, "label": label,
                                    "label_name": classes[label], "prediction": prediction,
                                    "prediction_name": classes[prediction], "confidence": score})
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    support = confusion.sum(axis=1)
    predicted_support = confusion.sum(axis=0)
    correct = confusion.diagonal()
    recall = np.divide(correct, support, out=np.zeros(len(classes)), where=support != 0)
    precision = np.divide(correct, predicted_support, out=np.zeros(len(classes)),
                          where=predicted_support != 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(len(classes)), where=(precision + recall) != 0)
    aa = float(recall.mean() * 100)
    result = {
        "dataset": dataset_name, "variant": variant, "complete_test": complete,
        "evaluated_images": len(selected), "total_test_images": len(dataset),
        "num_classes": len(classes), "proxy_per_cls": settings["proxy_per_cls"],
        "split_counts": {name: len(samples) for name, samples in splits.items()},
        "class_to_idx": dataset.class_to_idx,
        "AA_percent": aa, "OA_percent": float(correct.sum() / len(selected) * 100),
        "top5_percent": float(top5_correct / len(selected) * 100),
        "macro_F1_percent": float(f1.mean() * 100),
        "reference_AA_percent": settings["reference_AA_percent"],
        "AA_difference_percentage_points": aa - settings["reference_AA_percent"] if complete else None,
        "per_class": [{"class": name, "support": int(support[index]),
                       "recall": float(recall[index]), "precision": float(precision[index]),
                       "F1": float(f1[index])} for index, name in enumerate(classes)],
        "confusion_matrix": confusion.tolist(), "evaluation_seconds": elapsed,
        "images_per_second": len(selected) / elapsed,
        "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        "checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint),
        "dataset_archive": str(archive_path), "dataset_archive_sha256": sha256(archive_path),
        "preprocessing": "RGB; official customResize 224x224 with black padding; ToTensor; no Normalize",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "environment": environment_info(device),
    }
    stem = dataset_name + "-" + variant + ("-smoke" if not complete else "")
    output_dir.mkdir(parents=True, exist_ok=True)
    result_path = output_dir / (stem + ".json")
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (output_dir / (stem + "-predictions.csv")).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    print("{}: AA={:.4f}% OA={:.4f}% macro-F1={:.4f}% ({}/{})".format(
        stem, aa, result["OA_percent"], result["macro_F1_percent"], len(selected), len(dataset)), file=sys.stderr)
    print("Result: {}".format(result_path), file=sys.stderr)
    if dataset.archive is not None:
        dataset.archive.close()
    return result



def evaluate_all(args):
    if args.batch_size < 1 or args.workers < 0 or (args.limit is not None and args.limit < 1):
        raise ValueError("batch-size and limit must be positive; workers must be nonnegative")
    datasets = ["FGSC-23", "FGSCR-42"] if args.dataset == "all" else [args.dataset]
    variants = ["NoAug", "Aug"] if args.variant == "all" else [args.variant]
    results = []
    for dataset in datasets:
        for variant in variants:
            with inference_session(maintenance_spec(dataset, variant)["model_id"], args.device) as runner:
                results.append(evaluate(args, dataset, variant, args.output_dir, runner))
    return {"tool": "p2net", "tool_version": __version__, "results": results}
