"""Maintenance CPU acceptance on fixed real tiles; private filenames stay here."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import shutil
from tempfile import TemporaryDirectory

import torch
import rasterio
import shapely

from polyworld_tool import api
from rs_tool_contracts.paths import AssetPaths

SAMPLE_NAMES = ["000000000000.jpg", "000000000001.jpg", "000000000002.jpg"]


def shape_digest(rows):
    shapes = [{"polygon_pixels": row["polygon_pixels"], "quality_flags": row["quality_flags"]} for row in rows]
    return hashlib.sha256(json.dumps(shapes, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    rows = []
    with TemporaryDirectory(prefix="polyworld-cpu-") as temp:
        root = Path(temp)
        for index, name in enumerate(SAMPLE_NAMES):
            shutil.copy2(args.image_root / name, root / f"sample-{index}.jpg")
        assets = AssetPaths(repo=api.TOOL_DIR.parents[2], data=root, outputs=root / "results")
        def call(indices):
            result = api.execute({"inputs": [{"path": f"data/sample-{index}.jpg", "object_id": str(index)}
                                               for index in indices], "device": "cpu", "preview_limit": 100}, assets=assets)
            assert result["status"] == "success", result["error"]
            grouped = {index: [] for index in range(len(indices))}
            for instance in result["result"]["instances"]:
                grouped[instance["input_index"]].append(instance)
            assert result["result"]["total_count"] <= 100
            return result, [shape_digest(grouped[index]) for index in range(len(indices))]
        cold, first = call([0, 1, 2])
        loads = cold["runtime"]["model_loads"]
        reordered, re = call([2, 0, 1])
        assert re == [first[2], first[0], first[1]]
        repeated, duplicate = call([0, 0])
        assert duplicate == [first[0], first[0]]
        _, single_a = call([0])
        call([1])
        hot, again_a = call([0])
        assert single_a == again_a == [first[0]]
        assert hot["runtime"]["model_loads"] == loads
        assert all(torch.equal(getattr(module, name), saved) for model in api._MODELS.values()
                   for module, name, saved in model._bn_buffers)
        api._MODELS.clear()
        fresh, restarted = call([0])
        assert restarted == single_a
        for index, name in enumerate(SAMPLE_NAMES):
            source = args.image_root / name
            rows.append({"maintenance_filename": name,
                         "input_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                         "n_polygons": cold["result"]["images"][index]["result_count"],
                         "geometry_sha256": first[index]})
        result = {"status": "cpu_verified_gpu_pending", "model_id": api.MODEL_ID, "model_version": api.MODEL_VERSION,
                  "python": platform.python_version(), "torch": torch.__version__, "device_actual": "cpu",
                  "cpu_threads": torch.get_num_threads(), "gpu_available": torch.cuda.is_available(),
                  "gdal": rasterio.__gdal_version__, "geos": shapely.geos_version_string,
                  "single_image_order_independent": True, "duplicate_independent": True,
                  "cold_hot_equal": True, "a_b_a_equal": True, "bn_buffers_unchanged": True,
                  "hot_cache_model_reused": True, "samples": rows,
                  "checkpoint_components": json.loads((api.method_weights_dir("PolyWorld") / "manifest.json").read_text())["components"]}
    if args.baseline:
        baseline = json.loads(args.baseline.read_text())
        assert baseline["samples"] == rows, "Same-device representative geometry regression"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({"status": result["status"], "samples": len(rows), "all_determinism_checks": True}))


if __name__ == "__main__":
    main()
