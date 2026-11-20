"""Maintenance acceptance of deployed inference against independent original source.

Run with the deployed method environment. --source-python is a separate environment
containing the original method's dependencies. No truth or training images are read.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time


TOLERANCE = 1e-6
BANDS = (110, 70, 33)
CHECKPOINT_NAMES = {
    "network": "checkpoint-model-mseoad.pth",
    "scale_050": "checkpoint-model-scale-0.50.pth",
    "scale_100": "checkpoint-model-scale-1.01.pth",
    "scale_200": "checkpoint-model-scale-2.02.pth",
}
SCORE_KEYS = ("raw_model", "normalized_model", "raw_native", "normalized_native")


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def copy_originals(data_root, destination):
    root = data_root.resolve(strict=True)
    if not (root / "test").is_dir() and (root / "FAS-Datasets/test").is_dir():
        root = root / "FAS-Datasets"
    records, references = [], []
    for index in range(5):
        source = root / "test" / f"test{index + 1}"
        header = source.with_name(source.name + ".hdr")
        if not source.is_file() or not header.is_file():
            raise FileNotFoundError(f"Required original test image/header is missing at index {index}")
        target = destination / f"observation-{index:04d}"
        for before, after in [(source, target), (header, target.with_name(target.name + ".hdr"))]:
            shutil.copyfile(before, after)
            check(sha256(before) == sha256(after), "Staging changed an original input file")
            records.append({"source_relative": before.relative_to(root).as_posix(),
                            "staged_relative": after.relative_to(destination).as_posix(),
                            "sha256": sha256(before), "size_bytes": before.stat().st_size})
        references.append({"path": f"data/{target.name}", "object_id": f"observation-{index:04d}"})
    return references, records


def generate_boundaries(first_source, destination):
    import numpy as np
    import rasterio
    from rasterio.transform import Affine

    with rasterio.open(first_source) as source:
        base = source.read()
        crs, transform = source.crs, source.transform
    definitions = [
        ("scale-offset", base[:111].copy(), {"scale_offset": True}),
        ("partial-nodata", base[:111].copy(), {"nodata": 0.0, "partial": True}),
        ("all-masked", base[:111].copy(), {"all_masked": True}),
        ("integer", (base[:111] * 10000).astype(np.uint16), {}),
        ("float64", base[:111].astype(np.float64) + 1e-10, {}),
        ("different-shape", base[:, ::2, ::3].copy(), {}),
        ("different-band-count", base[:111].copy(), {}),
        ("no-crs", base[:111].copy(), {"no_crs": True}),
    ]
    references, records = [], []
    for index, (name, array, flags) in enumerate(definitions):
        # Deliberately use an unfamiliar extension; the native decoder chooses the driver.
        target = destination / f"boundary-{index:04d}.raster"
        if flags.get("partial"):
            array[:, :7, :9] = 0
        profile = {"driver": "GTiff", "width": array.shape[2], "height": array.shape[1],
                   "count": array.shape[0], "dtype": str(array.dtype)}
        if not flags.get("no_crs"):
            profile.update(crs=crs, transform=transform)
        else:
            profile.update(transform=Affine.identity())
        if "nodata" in flags:
            profile["nodata"] = flags["nodata"]
        with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True):
            with rasterio.open(target, "w", **profile) as sink:
                sink.write(array)
                if flags.get("scale_offset"):
                    sink.scales = [2.0] * array.shape[0]
                    sink.offsets = [7.0] * array.shape[0]
                if flags.get("all_masked"):
                    sink.write_mask(np.zeros(array.shape[1:], dtype=np.uint8))
        references.append({"path": f"data/{target.name}", "object_id": f"boundary-{index:04d}"})
        records.append({"case": name, "path": references[-1]["path"], "sha256": sha256(target),
                        "dtype": str(array.dtype), "shape": list(array.shape), "flags": flags})
    return references, records


def native_reference(args, name, inputs, assets, checkpoints, background, root):
    output = root / name
    request = {"inputs": [{"path": str(assets.resolve(item["path"], must_exist=True))} for item in inputs],
               "checkpoints": {role: str(path) for role, path in checkpoints.items()},
               "background": str(background)}
    request_path = root / f"{name}-request.json"
    write_json(request_path, request)
    environment = {**os.environ, "CUBLAS_WORKSPACE_CONFIG": ":4096:8", "PYTHONDONTWRITEBYTECODE": "1",
                   "MPLCONFIGDIR": str(root / "matplotlib-cache")}
    # No deployed module path is injected into the independent reference environment.
    environment.pop("PYTHONPATH", None)
    command = [str(args.source_python), "-B", str(Path(__file__).with_name("reference_native.py")),
               "--method-source", str(args.method_source), "--request", str(request_path),
               "--output-dir", str(output), "--device", args.device]
    process = subprocess.run(command, cwd=root, env=environment, capture_output=True, text=True, timeout=600)
    (root / f"{name}-stdout.log").write_text(process.stdout, encoding="utf-8")
    (root / f"{name}-stderr.log").write_text(process.stderr, encoding="utf-8")
    check(process.returncode == 0, f"Independent original-source reference failed ({name}); see stderr log")
    report = json.loads((output / "reference.json").read_text(encoding="utf-8"))
    check(report["status"] == "passed" and not report["background_fit_called"], "Reference did not complete pure inference")
    return output


def compare_arrays(actual, expected, label, *, tolerance=TOLERANCE):
    import numpy as np
    check(actual.shape == expected.shape, f"{label}: shape mismatch")
    check(actual.dtype == expected.dtype, f"{label}: dtype mismatch {actual.dtype} vs {expected.dtype}")
    check(np.isfinite(actual).all() and np.isfinite(expected).all(), f"{label}: non-finite values")
    error = float(np.max(np.abs(actual.astype(np.float64) - expected.astype(np.float64))))
    check(error <= tolerance, f"{label}: max absolute difference {error} exceeds fixed tolerance {tolerance}")
    return error


def load_complete(body, assets):
    check(body["status"] == "success", f"Tool inference failed: {body.get('error')}")
    predictions = next(item for item in body["artifacts"] if item["role"] == "predictions")
    path = assets.resolve(predictions["path"], must_exist=True)
    check(sha256(path) == predictions["sha256"], "Predictions digest mismatch")
    check(json.loads((path.parent / "status.json").read_text())["status"] == "success", "Missing final success marker")
    check(json.loads((path.parent / "summary.json").read_text()) == body, "Summary differs from public response")
    complete = json.loads(path.read_text(encoding="utf-8"))
    # Common RunFiles stores the full response; tolerate a result-only artifact if explicitly adopted.
    return complete.get("result", complete)


def run_case(args, name, inputs, assets, checkpoints, background, root):
    import numpy as np
    import rasterio
    from asd_tool.api import execute
    from asd_tool.images import read_image

    reference = native_reference(args, name, inputs, assets, checkpoints, background, root)
    body = execute({"inputs": inputs, "device": args.device,
                    "output_dir": f"outputs/{name}", "preview_limit": 100}, assets=assets)
    write_json(root / f"{name}-response.json", body)
    full = load_complete(body, assets)
    rows = full["maps"]
    check(len(rows) == len(inputs), f"{name}: incomplete map coverage")
    errors, raw_by_input = [], {}
    for index, (entry, row) in enumerate(zip(inputs, rows)):
        check(row["input_index"] == index and row["object_id"] == entry["object_id"], "Input mapping changed")
        input_path = assets.resolve(entry["path"], must_exist=True)
        image, _ = read_image(input_path, entry["path"], entry["object_id"], assets=assets)
        decoded_error = compare_arrays(image, np.load(reference / f"{index:04d}-decoded.npy", allow_pickle=False),
                                       f"{name}/{index}/decoded", tolerance=0)
        np.save(reference / f"{index:04d}-tool-decoded.npy", image, allow_pickle=False)
        with np.load(assets.resolve(row["scores_asset"], must_exist=True), allow_pickle=False) as actual:
            check(set(SCORE_KEYS) <= set(actual.files) and "valid_native" in actual.files, "Missing score/mask arrays")
            with np.load(reference / f"{index:04d}-scores.npz", allow_pickle=False) as expected:
                score_errors = {key: compare_arrays(actual[key], expected[key], f"{name}/{index}/{key}") for key in SCORE_KEYS}
            with rasterio.open(input_path) as source:
                expected_mask = np.all(source.read_masks(indexes=[i + 1 for i in BANDS]) != 0, axis=0).astype(np.uint8)
                check(np.array_equal(actual["valid_native"], expected_mask), "Validity mask changed or was omitted")
                with rasterio.open(assets.resolve(row["raster_asset"], must_exist=True)) as raster:
                    check(np.array_equal(raster.read(1), actual["raw_native"]), "Raster differs from quantitative raw scores")
                    check((raster.height, raster.width) == (source.height, source.width), "Raster native shape changed")
                    if source.crs is None:
                        check(raster.crs is None, "Pixel-only input acquired a fabricated CRS")
                    elif source.transform != rasterio.Affine.identity():
                        check(source.transform == raster.transform, "Reliable source affine was not preserved")
                        yy, xx = np.indices((source.height, source.width))
                        xs, ys = rasterio.transform.xy(source.transform, yy.ravel(), xx.ravel(), offset="center")
                        from rasterio.warp import transform as transform_coordinates
                        tx, ty = transform_coordinates(source.crs, raster.crs, xs, ys)
                        check(np.allclose(tx, xs, rtol=0, atol=1e-10) and np.allclose(ty, ys, rtol=0, atol=1e-10),
                              "Source and output pixel-center coordinates differ")
            raw_by_input[entry["object_id"]] = actual["raw_model"].copy()
        errors.append({"input_index": index, "decoded_max_abs_error": decoded_error, "scores_max_abs_error": score_errors})
    public_text = json.dumps(body, ensure_ascii=False) + json.dumps(full, ensure_ascii=False)
    for hidden in ["FAS", "test1", "train1", str(args.method_source), str(args.data_root), str(root)]:
        check(hidden not in public_text, f"Public result leaks maintenance provenance: {hidden}")
    return {"case": name, "input_count": len(inputs), "device_actual": body["runtime"]["device_actual"],
            "model_loads": body["runtime"].get("model_loads"), "errors": errors}, raw_by_input


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method-source", type=Path, required=True)
    parser.add_argument("--source-python", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--device", required=True, help="Explicit cpu or cuda:N")
    args = parser.parse_args()
    if args.device != "cpu" and not re.fullmatch(r"cuda:\d+", args.device):
        parser.error("Acceptance requires an explicit cpu or cuda:N device")
    args.method_source = args.method_source.resolve(strict=True)
    # Preserve a virtualenv interpreter symlink: resolving it loses pyvenv.cfg.
    args.source_python = args.source_python.absolute()
    if not args.source_python.is_file():
        raise FileNotFoundError("--source-python does not exist")
    args.data_root = args.data_root.resolve(strict=True)
    args.output_dir = args.output_dir.resolve()
    if not (args.method_source / "models/asd_encoder.py").is_file():
        raise FileNotFoundError("--method-source must provide the original method source; a stored summary is insufficient")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    try:
        from rs_tool_contracts.paths import AssetPaths, project_root
        from rs_tool_contracts.method_runtime import verify_weights
        repo = project_root()
        method = Path(__file__).resolve().parents[2]
        components = verify_weights("ASD", repo=repo)
        check(set(components) == {*CHECKPOINT_NAMES, "background"}, "Unexpected deployment component roles")
        checkpoints = ({role: args.checkpoint_dir.resolve(strict=True) / name for role, name in CHECKPOINT_NAMES.items()}
                       if args.checkpoint_dir else {role: components[role] for role in CHECKPOINT_NAMES})
        for role, path in checkpoints.items():
            check(path.is_file() and sha256(path) == sha256(components[role]), "Original and deployed checkpoint mismatch")
        immutable = {role: sha256(path) for role, path in components.items()}
        stage = args.output_dir / "inputs"
        stage.mkdir()
        assets = AssetPaths(repo=repo, data=stage, outputs=args.output_dir / "tool-outputs")
        inputs, original_manifest = copy_originals(args.data_root, stage)
        boundaries, fixture_manifest = generate_boundaries(assets.resolve(inputs[0]["path"]), stage)
        write_json(args.output_dir / "original-input-manifest.json", original_manifest)
        write_json(args.output_dir / "boundary-fixtures.json", fixture_manifest)
        all_input_hashes = {p.name: sha256(p) for p in stage.iterdir() if p.is_file()}
        cases = []
        full, baseline = run_case(args, "full-five", inputs, assets, checkpoints, components["background"], args.output_dir)
        cases.append(full)
        for name, selected in [("single", inputs[:1]), ("subset", inputs[1:4:2]), ("reverse", list(reversed(inputs)))]:
            result, raw = run_case(args, name, selected, assets, checkpoints, components["background"], args.output_dir)
            result["request_independence_max_abs_error"] = {
                object_id: compare_arrays(score, baseline[object_id], f"{name}/{object_id}/raw_request_independence", tolerance=0)
                for object_id, score in raw.items()}
            cases.append(result)
        boundary_case, _ = run_case(args, "boundaries", boundaries, assets, checkpoints, components["background"], args.output_dir)
        cases.append(boundary_case)
        check(immutable == {role: sha256(path) for role, path in components.items()}, "Deployment assets changed")
        check(all_input_hashes == {p.name: sha256(p) for p in stage.iterdir() if p.is_file()}, "Staged inputs changed")
        for result in cases:
            check(result["device_actual"] == args.device, "Requested device was silently changed")
        summary = {"status": "passed", "device": args.device, "same_device_tolerance": TOLERANCE,
                   "full_original_test_coverage": "5/5", "ground_truth_read": False, "fit_exposed_or_called": False,
                   "boundary_cases": [entry["case"] for entry in fixture_manifest], "cases": cases,
                   "checkpoint_and_background_sha256": immutable, "assets_and_inputs_unchanged": True,
                   "elapsed_seconds": time.perf_counter() - started}
        write_json(args.output_dir / "acceptance.json", summary)
        print(json.dumps({"status": "passed", "device": args.device, "cases": len(cases), "tolerance": TOLERANCE}))
    except Exception as error:
        write_json(args.output_dir / "failure.json", {"status": "failed", "error": type(error).__name__, "message": str(error)})
        raise


if __name__ == "__main__":
    main()
