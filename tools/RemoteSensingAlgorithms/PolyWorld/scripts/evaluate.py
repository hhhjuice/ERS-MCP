"""Offline maintenance evaluation; excluded from the inference Python package.

Inference writes one JSONL record per submitted GT image, including zero-output
images. Evaluation uses the complete ground-truth image list as its denominator;
missing records fail rather than disguising execution failures as empty results.
"""
import argparse
import csv
import json
from pathlib import Path
import platform
import time


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def infer(args):
    import numpy as np
    import torch
    from polyworld.core import PolyWorldExtractor, load_rgb
    from rs_tool_contracts.execution import digest, write_json
    from polyworld_tool.api import MODEL_ID, MODEL_VERSION
    from rs_tool_contracts.method_runtime import weight_components
    torch.set_num_threads(4)
    torch.manual_seed(0)
    np.random.seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    truth = load_json(args.ground_truth)
    images = truth["images"]
    if len(images) != args.expected_images:
        raise ValueError(f"Expected {args.expected_images} GT images, found {len(images)}")
    if len({image["id"] for image in images}) != len(images):
        raise ValueError("Duplicate ground-truth image IDs")
    selected = images[:args.limit] if args.limit else images
    args.output_dir.mkdir(parents=True, exist_ok=False)
    status = args.output_dir / "status.json"
    write_json(status, {"status": "running", "model_id": MODEL_ID})
    started = time.perf_counter()
    try:
        model = PolyWorldExtractor(args.device)
        root = args.image_dir.resolve()
        predictions = args.output_dir / "predictions.jsonl"
        total = 0
        with predictions.open("w", encoding="utf-8") as stream:
            for index, image in enumerate(selected):
                path = (root / image["file_name"]).resolve()
                if not path.is_relative_to(root):
                    raise ValueError("Ground-truth filename escapes image root")
                array = load_rgb(path)
                if array.shape[:2] != (image["height"], image["width"]):
                    raise ValueError(f"Image/GT dimensions disagree for image_id={image['id']}")
                polygons = model.predict_image(array)
                mapped = [[float(value) * (image["width"] if k % 2 == 0 else image["height"]) / 300
                           for k, value in enumerate(polygon)] for polygon in polygons]
                stream.write(json.dumps({"image_id": image["id"], "input_sha256": digest(path),
                                         "polygons": mapped}, allow_nan=False) + "\n")
                total += len(mapped)
                if index % 100 == 0:
                    stream.flush()
                    print(f"inferred {index + 1}/{len(selected)}", flush=True)
        write_json(args.output_dir / "inference-summary.json", {
            "model_id": MODEL_ID, "model_version": MODEL_VERSION,
            "preprocessing_version": "rgb320-single-image-v1", "batch_size": 1,
            "batchnorm": "train mode, loaded buffers restored before and after each image",
            "device_requested": args.device, "device_actual": str(model.device),
            "gpu_name": torch.cuda.get_device_name(model.device) if model.device.type == "cuda" else None,
            "python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
            "cpu_threads": torch.get_num_threads(), "n_images": len(selected), "n_polygons": total,
            "ground_truth_images": len(images), "is_full_split": len(selected) == len(images),
            "ground_truth_sha256": digest(args.ground_truth), "predictions_sha256": digest(predictions),
            "checkpoint_components": weight_components("PolyWorld")[1],
            "elapsed_seconds": time.perf_counter() - started})
        write_json(status, {"status": "success", "n_images": len(selected)})
    except Exception:
        write_json(status, {"status": "error", "message": "Inference incomplete; do not evaluate as a complete split"})
        raise


EVALUATOR_VERSION = "2.0.0"
VERTEX_COUNT_POLICY = "exclude trailing vertices exactly equal to the first vertex; preserve interior vertices"


def ring_vertex_count(ring):
    """Count geometric vertices without the serialization-only closing point."""
    count = len(ring) // 2
    while count > 1 and ring[2 * (count - 1):2 * count] == ring[:2]:
        count -= 1
    return count


def polygon_mask(segmentations, height, width):
    import numpy as np
    from pycocotools import mask as cocomask
    mask = np.zeros((height, width), dtype=bool)
    vertices = 0
    for polygons in segmentations:
        if isinstance(polygons, dict):
            raise ValueError("This IoU/C-IoU evaluator requires polygon ground truth, not RLE")
        if not polygons:
            continue
        rles = cocomask.frPyObjects(polygons, height, width)
        decoded = cocomask.decode(rles)
        if decoded.ndim == 3:
            decoded = decoded.any(axis=2)
        mask |= decoded.astype(bool)
        vertices += sum(ring_vertex_count(ring) for ring in polygons)
    return mask, vertices


def evaluate(args):
    from collections import defaultdict
    import numpy as np
    from rs_tool_contracts.execution import digest, write_json
    truth = load_json(args.ground_truth)
    image_index = {image["id"]: image for image in truth["images"]}
    if len(image_index) != args.expected_images:
        raise ValueError("Ground-truth image count differs from --expected-images")
    annotations = defaultdict(list)
    for annotation in truth["annotations"]:
        annotations[annotation["image_id"]].append(annotation["segmentation"])
    predictions = {}
    with args.predictions.open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            image_id = record["image_id"]
            if image_id in predictions or image_id not in image_index:
                raise ValueError("Duplicate or unknown prediction image ID")
            predictions[image_id] = record["polygons"]
    if not args.allow_subset and set(predictions) != set(image_index):
        raise ValueError("Every ground-truth image requires an explicit completed prediction record, including zero outputs")
    if not predictions:
        raise ValueError("No completed prediction records")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for image_id, image in image_index.items():
        if image_id not in predictions:
            continue
        predicted, n = polygon_mask([[polygon] for polygon in predictions[image_id]], image["height"], image["width"])
        actual, n_gt = polygon_mask(annotations[image_id], image["height"], image["width"])
        intersection = np.logical_and(predicted, actual).sum()
        union = np.logical_or(predicted, actual).sum()
        iou = 1.0 if union == 0 else float(intersection / (union + 1e-9))
        complexity = 1 - abs(n - n_gt) / (n + n_gt + 1e-9)
        rows.append({"image_id": image_id, "iou": iou, "c_iou": iou * complexity,
                     "n_vertices_pred": n, "n_vertices_gt": n_gt})
    with (args.output_dir / "iou-ciou.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {"evaluator_version": EVALUATOR_VERSION, "vertex_count_policy": VERTEX_COUNT_POLICY,
               "n_images": len(rows), "ground_truth_images": len(image_index),
               "is_full_split": len(rows) == len(image_index),
               "zero_prediction_images": sum(not predictions[row["image_id"]] for row in rows),
               "zero_prediction_nonempty_gt_images": sum(not predictions[row["image_id"]] and row["n_vertices_gt"] > 0 for row in rows),
               "mean_iou": float(np.mean([row["iou"] for row in rows])),
               "mean_c_iou": float(np.mean([row["c_iou"] for row in rows])),
               "denominator": ("complete GT image list" if len(rows) == len(image_index) else "explicitly selected GT image subset")
                              + "; nonempty GT and zero predictions receive zero",
               "empty_empty_policy": "IoU=1, complexity similarity=1",
               "ground_truth_sha256": digest(args.ground_truth), "predictions_sha256": digest(args.predictions)}
    write_json(args.output_dir / "evaluation-summary.json", summary)
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    inference = sub.add_parser("infer")
    inference.add_argument("--image-dir", type=Path, required=True)
    inference.add_argument("--device", required=True)
    inference.add_argument("--limit", type=int, default=0)
    evaluation = sub.add_parser("evaluate")
    evaluation.add_argument("--predictions", type=Path, required=True)
    evaluation.add_argument("--allow-subset", action="store_true")
    for command in (inference, evaluation):
        command.add_argument("--ground-truth", type=Path, required=True)
        command.add_argument("--expected-images", type=int, default=60317)
        command.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "infer" and args.limit < 0:
        parser.error("--limit must be nonnegative")
    (infer if args.command == "infer" else evaluate)(args)


if __name__ == "__main__":
    main()
