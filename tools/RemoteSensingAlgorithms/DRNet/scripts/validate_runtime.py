"""Compare raw source images against methods/DRNet in an independent process.

This is maintenance-only evidence generation. Deployed inference does not import
methods/, consult datasets, or depend on the source interpreter.
"""

import argparse
import ast
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time


ROOT = Path(__file__).resolve().parents[1]


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def versions():
    return {name: importlib.metadata.version(name) for name in
            ("torch", "torchvision", "mmcv-full", "mmdet", "numpy", "opencv-python")}


def snapshot(method_source):
    paths = [*sorted((method_source / "mmrotate").rglob("*.py")),
             *sorted((method_source / "configs").rglob("*.py")), method_source / "demo/huge_image_demo.py"]
    return {"root": "methods/DRNet", "git_revision": subprocess.check_output(
        ["git", "-C", str(method_source), "rev-parse", "HEAD"], text=True).strip(),
        "worktree_files_sha256": {str(p.relative_to(method_source)): digest(p) for p in paths}}


def reference_worker(args):
    """Load the actual source package and inference function, never tool code."""
    import numpy as np
    import torch
    import mmcv
    method = args.method_source.resolve()
    sys.path.insert(0, str(method.parents[1]))
    import methods.DRNet.mmrotate as native
    # Its apis/__init__.py also imports an unavailable training-only optimizer.
    # Load the unchanged inference file directly; preserve all its own imports.
    spec = importlib.util.spec_from_file_location("drnet_source_inference", method / "mmrotate/apis/inference.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cfg = mmcv.Config.fromfile(str(method / "configs/drnet/drnet_r50_fpn_1x_fair1m_le90.py"))
    cfg.model.backbone.init_cfg = None  # We immediately load every official parameter.
    cfg.model.test_cfg.rcnn.score_thr = args.score_threshold
    model = native.build_detector(cfg.model)
    state = torch.load(str(args.checkpoint), map_location="cpu")
    model.load_state_dict(state.get("state_dict", state), strict=True)
    model.cfg = cfg
    model.eval().to(torch.device(args.device))
    torch.set_num_threads(2)
    records = []
    for number, sample in enumerate(json.loads(args.resolved_samples.read_text())):
        started = time.perf_counter()
        image = mmcv.imread(sample["path"])
        result = module.inference_detector_by_patches(model, sample["path"], [1024], [824], [1.0], .1, bs=1)
        name = "sample-%02d.native.json" % number
        dump(args.output_dir / name, [boxes.tolist() for boxes in result])
        records.append({"id": sample["id"], "native_file": name,
            "decoded_shape": list(image.shape), "decoded_dtype": str(image.dtype),
            "decoded_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
            "detections": sum(len(boxes) for boxes in result), "seconds": time.perf_counter() - started})
        print(json.dumps({"reference_sample": sample["id"], "detections": records[-1]["detections"]}), flush=True)
    dump(args.output_dir / "reference.json", {"device": args.device, "python": platform.python_version(),
        "versions": versions(), "gpu_name": torch.cuda.get_device_name(args.device) if args.device.startswith("cuda:") else None,
        "checkpoint_sha256": digest(args.checkpoint), "samples": records})


def compare_native(reference, actual):
    import numpy as np
    assert len(reference) == len(actual) == 37
    box_delta = score_delta = 0.0
    for class_id, (expected, observed) in enumerate(zip(reference, actual)):
        a, b = np.asarray(expected).reshape(-1, 6), np.asarray(observed).reshape(-1, 6)
        assert a.shape == b.shape, ("native class count differs", class_id, a.shape, b.shape)
        if len(a):
            box_delta = max(box_delta, float(np.max(np.abs(a[:, :5] - b[:, :5]))))
            score_delta = max(score_delta, float(np.max(np.abs(a[:, 5] - b[:, 5]))))
    assert box_delta <= 1e-3 and score_delta <= 1e-5, (box_delta, score_delta)
    return {"native_class_and_row_order_equal": True, "count_equal": True,
        "max_box_delta": box_delta, "max_score_delta": score_delta}


def compare_preprocessing(method_source):
    """Compare three synthetic sizes with the explicitly supplied source function."""
    import numpy as np
    import torch
    from mmcv import Config
    import mmrotate.apis.inference as implementation
    from drnet_tool.taxonomy import CLASSES

    path = method_source / "mmrotate/apis/inference.py"
    function = next(node for node in ast.parse(path.read_text()).body
                    if isinstance(node, ast.FunctionDef) and node.name == "inference_detector_by_patches")
    namespace = dict(vars(implementation))
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)

    class RecordingModel(torch.nn.Module):
        def __init__(self, prediction):
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.zeros(1))
            self.cfg = Config.fromfile(str(ROOT / "configs/drnet.py"))
            self.prediction = prediction
            self.inputs = []

        def forward(self, img, img_metas, **kwargs):
            self.inputs.append(img[0].detach().cpu().clone())
            return [[boxes.copy() for boxes in self.prediction] for _ in img_metas[0]]

    torch.set_num_threads(2)
    records = []
    for shape in ((1, 1), (40, 48), (1100, 1900)):
        prediction = [np.empty((0, 6), dtype=np.float32) for _ in CLASSES]
        prediction[0] = np.array([[5, 4, 2, 2, 0, .9], [100, 100, 2, 2, 0, .01]], dtype=np.float32)
        expected, actual = RecordingModel(prediction), RecordingModel(prediction)
        image = np.arange(shape[0] * shape[1] * 3, dtype=np.uint8).reshape(*shape, 3)
        reference = namespace[function.name](expected, image, [1024], [824], [1.0], .1)
        observed = implementation.inference_detector_by_patches(actual, image, [1024], [824], [1.0], .1,
            check_cancelled=lambda: None, on_batch=lambda *_: None)
        assert len(expected.inputs) == len(actual.inputs)
        for a, b in zip(expected.inputs, actual.inputs):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        assert len(reference) == len(observed) == len(CLASSES)
        for a, b in zip(reference, observed):
            np.testing.assert_array_equal(a, b)
        records.append({"shape": list(shape), "batches": len(actual.inputs),
            "preprocessing_tensors_equal": True, "merged_predictions_equal": True})
    return {"source_file": "mmrotate/apis/inference.py", "source_sha256": digest(path),
        "status": "passed", "cases": records}


def validate(args):
    import numpy as np
    import torch
    sys.path.insert(0, str(ROOT))
    from drnet_tool.api import OPERATION
    from drnet_tool.images import RasterSource
    from rs_tool_contracts.paths import AssetPaths, method_weights_dir

    method = args.method_source.resolve()
    repo = ROOT.parents[2]
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    source_snapshot = snapshot(method)
    dump(output / "source-snapshot.json", source_snapshot)
    preprocessing = compare_preprocessing(method)
    dump(output / "preprocessing-comparison.json", preprocessing)
    checkpoint = method_weights_dir("DRNet", repo=repo) / "epoch_12.pth"
    samples = json.loads(args.samples.read_text())["samples"]
    source_assets = AssetPaths(repo, args.data_root.resolve(), output / "runs")
    resolved = [dict(sample, path=str(source_assets.resolve(sample["asset"], must_exist=True))) for sample in samples]
    staging = tempfile.TemporaryDirectory(prefix="drnet-anonymous-inputs-")
    assets = AssetPaths(repo, staging.name, output / "runs")
    for number, sample in enumerate(resolved):
        source = Path(sample["path"])
        sample["tool_asset"] = "data/scene-%02d%s" % (number, source.suffix)
        target = assets.resolve(sample["tool_asset"])
        shutil.copyfile(source, target)
        for suffix in (".msk", ".aux.xml"):
            if Path(str(source) + suffix).is_file():
                shutil.copyfile(str(source) + suffix, str(target) + suffix)
    with tempfile.TemporaryDirectory(prefix="drnet-source-comparison-") as temporary:
        manifest = Path(temporary) / "resolved.json"
        dump(manifest, resolved)
        # Preserve the venv executable symlink: resolving it selects bare Python.
        subprocess.run([str(args.source_python.absolute()), "-B", str(Path(__file__).resolve()),
            "--reference-worker", "--method-source", str(method), "--checkpoint", str(checkpoint),
            "--device", args.device, "--score-threshold", str(args.score_threshold),
            "--resolved-samples", str(manifest), "--output-dir", str(output / "reference")],
            env=dict(os.environ, PYTHONPATH="", PYTHONDONTWRITEBYTECODE="1", MPLCONFIGDIR=str(Path(temporary) / "matplotlib")), check=True)
    reference = json.loads((output / "reference/reference.json").read_text())
    records = []
    for sample, expected in zip(resolved, reference["samples"]):
        body = OPERATION.execute({"inputs": [{"path": sample["tool_asset"]}], "device": args.device,
            "score_threshold": args.score_threshold, "visualize": True}, assets=assets).model_dump(mode="json")
        assert body["status"] == "success", body
        native_artifact = next(a for a in body["artifacts"] if a["role"] == "native_predictions")
        actual = json.loads(assets.resolve(native_artifact["path"]).read_text())
        raw_reference = json.loads((output / "reference" / expected["native_file"]).read_text())
        comparison = compare_native(raw_reference, actual)
        with RasterSource(sample["path"]) as image:
            assert hashlib.sha256(image.image.tobytes()).hexdigest() == expected["decoded_sha256"]
        full_path = assets.resolve(next(a["path"] for a in body["artifacts"] if a["role"] == "predictions"))
        full = json.loads(full_path.read_text())
        structured = sorted((d["class_id"], *d["bbox_cxcywha"], d["score"]) for d in full["result"]["detections"])
        flat_native = sorted((label, *row) for label, boxes in enumerate(actual) for row in boxes)
        assert structured == flat_native
        records.append({"id": sample["id"], "source_asset": sample["asset"], "source_sha256": digest(sample["path"]),
            "native_artifact": native_artifact["path"], "summary_asset": assets.reference(full_path.parent / "summary.json"),
            "count": body["result"]["total_count"], "image": body["result"]["image"], "comparison": comparison,
            "input_preparation": "byte-identical anonymous staging; no image conversion", "runtime": body["runtime"]})
        print(json.dumps({"tool_sample": sample["id"], "comparison": comparison, "count": records[-1]["count"]}), flush=True)
    assert snapshot(method) == source_snapshot, "Source worktree changed during validation"
    report = {"status": "passed", "tool_version": "4.0.0", "device": args.device,
        "python": platform.python_version(), "versions": versions(), "reference_environment": reference,
        "checkpoint_sha256": digest(checkpoint), "source_snapshot": "source-snapshot.json", "samples": records,
        "preprocessing_comparison": preprocessing,
        "tolerances": {"box_absolute": 1e-3, "score_absolute": 1e-5},
        "sample_count": len(records), "detections": sum(r["count"] for r in records),
        "tool_code_sha256": {str(p.relative_to(ROOT)): digest(p) for p in
            [*sorted((ROOT / "drnet_tool").glob("*.py")), ROOT / "configs/drnet.py", ROOT / "mmrotate/apis/inference.py",
             ROOT / "mmrotate/core/bbox/label_convert.py", ROOT / "uv.lock"]}}
    dump(output / "validation.json", report)
    staging.cleanup()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method-source", type=Path, required=True,
        help="Upstream source checkout, including an archived .../methods/DRNet checkout")
    parser.add_argument("--source-python", type=Path)
    parser.add_argument("--samples", type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--device", required=True)
    parser.add_argument("--score-threshold", type=float, default=.05)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reference-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--resolved-samples", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--checkpoint", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not (args.method_source / "mmrotate/apis/inference.py").is_file():
        parser.error("--method-source must contain mmrotate/apis/inference.py; source comparison cannot be skipped")
    if args.reference_worker:
        reference_worker(args)
    else:
        if not all((args.samples, args.source_python, args.data_root)):
            parser.error("--samples, --source-python and --data-root are required")
        validate(args)


if __name__ == "__main__":
    main()
