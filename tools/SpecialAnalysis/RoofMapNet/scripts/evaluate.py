#!/usr/bin/env python3
"""Maintenance-only full-set inference and sAP evaluation, independent of methods/.

The directory and source labels are audit inputs, never public method parameters.
Run with this method's locked environment. GPU full validation defaults to 2684.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from roofmapnet import metric
from roofmapnet_tool.runtime import RoofStructureExtractor
from rs_tool_contracts.execution import digest, write_json
from rs_tool_contracts.imagery import read_rgb
from rs_tool_contracts.method_runtime import verify_weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True, help="Maintenance source PNG/GT directory")
    parser.add_argument("--output-dir", type=Path, required=True, help="New audit run directory")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--expected-count", type=int, default=2684)
    parser.add_argument("--limit", type=int, help="Optional smoke subset; never marks full validation passed")
    args = parser.parse_args()
    if args.batch_size < 1 or args.expected_count < 1 or args.limit is not None and args.limit < 1:
        parser.error("Counts must be positive")
    pairs = [(gt.with_name(gt.name.removesuffix("_label.npz") + ".png"), gt)
             for gt in sorted(args.input_dir.glob("*_label.npz"))]
    if len(pairs) != args.expected_count or any(not image.is_file() for image, _ in pairs):
        parser.error(f"Expected {args.expected_count} complete image/GT pairs; found {len(pairs)}")
    if args.limit:
        pairs = pairs[:args.limit]
    args.output_dir.mkdir(parents=True, exist_ok=False)
    write_json(args.output_dir / "status.json", {"status": "running"})
    started = time.perf_counter()
    try:
        torch.set_num_threads(4)
        torch.manual_seed(0)
        np.random.seed(0)
        if args.device.startswith("cuda:"):
            torch.cuda.manual_seed_all(0)
            torch.backends.cudnn.deterministic = True
        engine = RoofStructureExtractor(args.device)
        evaluated, manifest = [], []
        pred_dir = args.output_dir / "npz"
        pred_dir.mkdir()
        for start in range(0, len(pairs), args.batch_size):
            batch = pairs[start:start + args.batch_size]
            arrays = []
            for image, _ in batch:
                array, metadata = read_rgb(image, f"data/audit-input/{image.name}", image.stem, (512, 512))
                if metadata.observation_status != "observed":
                    raise ValueError("Accuracy audit requires observable RGB images")
                arrays.append(array)
            predictions = engine.extract_arrays(arrays, args.batch_size)
            for offset, ((image, gt), raw) in enumerate(zip(batch, predictions)):
                index = start + offset
                with np.load(gt) as target:
                    truth = target["lpos"][:, :, :2].copy()
                lines, scores = raw["lines_grid"], raw["scores"]
                np.savez_compressed(pred_dir / f"{index:06}.npz", lines=lines, score=scores)
                evaluated.append((lines, scores, truth))
                manifest.append({"index": index, "image": image.name, "image_sha256": digest(image),
                                 "gt": gt.name, "gt_sha256": digest(gt), "line_count": len(lines)})
            print(f"{min(start + args.batch_size,len(pairs))}/{len(pairs)}", file=sys.stderr, flush=True)
        n_gt = sum(len(row[2]) for row in evaluated)
        if n_gt == 0:
            raise ValueError("No GT lines available")
        metrics = {}
        for threshold in (5, 10, 15):
            rows = [(metric.msTPFP(lines, truth, threshold) if len(truth) else
                     (np.zeros(len(lines)), np.ones(len(lines)))) + (scores,)
                    for lines, scores, truth in evaluated]
            tp, fp, scores = [np.concatenate([row[column] for row in rows]) for column in range(3)]
            order = np.argsort(-scores)
            metrics[f"sAP{threshold}"] = round(100 * float(metric.ap(np.cumsum(tp[order])/n_gt, np.cumsum(fp[order])/n_gt)), 2)
        weights = verify_weights("RoofMapNet")
        summary = {"model_id": "roofmapnet-roof-lines-v1", "model_version": "1.0.0",
                   "preprocessing_version": "rgb512-native-v1", "device": str(engine.device),
                   "gpu_name": torch.cuda.get_device_name(engine.device) if engine.device.type == "cuda" else None,
                   "torch": torch.__version__, "numpy": np.__version__, "batch_size": args.batch_size,
                   "images": len(pairs), "expected_count": args.expected_count, "n_gt_lines": n_gt,
                   "full_set": len(pairs) == args.expected_count,
                   "cuda_full_set_verified": engine.device.type == "cuda" and len(pairs) == args.expected_count,
                   "seconds": time.perf_counter() - started, "metrics": metrics,
                   "checkpoint_sha256": {role: digest(path) for role, path in weights.items()}}
        write_json(args.output_dir / "manifest.json", manifest)
        write_json(args.output_dir / "summary.json", summary)
        write_json(args.output_dir / "status.json", {"status": "success", "cuda_full_set_verified": summary["cuda_full_set_verified"]})
        print(json.dumps(summary, ensure_ascii=False))
    except Exception as error:
        write_json(args.output_dir / "status.json", {"status": "error", "error": str(error)})
        raise


if __name__ == "__main__":
    main()
