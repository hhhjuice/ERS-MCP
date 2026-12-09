"""Contract, observation, state and real CPU regressions for the new profile."""
import hashlib
import json
from pathlib import Path
import threading

import numpy as np
from PIL import Image
import pytest
import rasterio

from polyworld_tool import api
from rs_tool_contracts.geometry import BuildingPolygonResponse
from rs_tool_contracts.paths import AssetPaths, method_weights_dir

TOOL_DIR = Path(__file__).resolve().parents[1]
REPO = TOOL_DIR.parents[2]


@pytest.fixture
def assets(tmp_path, monkeypatch):
    monkeypatch.setenv("RS_TOOL_DEVICE", "cpu")
    data = tmp_path / "data"
    data.mkdir()
    Image.fromarray(np.full((40, 60, 3), 90, np.uint8), "RGB").save(data / "a.png")
    return AssetPaths(repo=REPO, data=data, outputs=tmp_path / "outputs")


class FakeModel:
    def predict_image(self, array):
        return [[0, 0, 150, 0, 150, 150, 0, 0],
                [30, 30, 100, 30, 100, 100, 30, 30]]


@pytest.fixture
def fake_model(monkeypatch):
    monkeypatch.setattr(api, "_get_model", lambda device, **_: FakeModel())


def call(assets, **kwargs):
    return api.execute({"inputs": [{"path": "data/a.png", "object_id": "A"}],
                        **kwargs}, assets=assets)


@pytest.mark.parametrize("invalid", [
    {"images": ["data/a.png"]}, {"batch_size": 1}, {"batch_size": -1},
    {"unexpected": True}, {"device": "cuda"}, {"device": "cuda:-1"},
    {"preview_limit": True}, {"preview_limit": 101}, {"model_id": "unknown"},
    {"inputs": [{"path": "repo/a.png"}]}, {"inputs": [{"path": "~/a.png"}]}, {"inputs": [{"path": "data/../a.png"}]},
    {"output_dir": "repo/results"},
])
def test_strict_request(assets, invalid):
    response = call(assets, **invalid)
    assert response["status"] == "error"
    assert response["error"]["code"] == "INVALID_INPUT"


@pytest.mark.parametrize("limit", [0, 1, 100])
def test_complete_artifacts_and_preview(assets, fake_model, limit, monkeypatch):
    monkeypatch.setenv("RS_TOOL_PREVIEW_LIMIT", str(limit))
    response = call(assets)
    assert response["status"] == "success", response["error"]
    BuildingPolygonResponse.model_validate(response)
    assert response["model"]["model_id"] == api.MODEL_ID
    assert response["runtime"]["device_actual"] == "cpu"
    result = response["result"]
    assert result["total_count"] == 2
    assert result["returned_count"] == min(limit, 2)
    assert result["images"][0]["result_count"] == 2
    prediction = next(a for a in response["artifacts"] if a["role"] == "predictions")
    path = assets.resolve(prediction["path"])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == prediction["sha256"]
    full = json.loads(path.read_text())
    assert full["result"]["returned_count"] == 2
    assert len(full["result"]["instances"]) == 2
    assert full["result"]["instances"][0]["polygon_pixels"][1] == [30.0, 0.0]
    assert full["result"]["instances"][0]["polygon_pixels"][2] == [30.0, 20.0]
    assert json.loads((path.parent / "status.json").read_text())["status"] == "success"
    assert json.loads((path.parent / "summary.json").read_text()) == response
    assert "training_source" not in json.dumps(response)
    assert str(assets.roots["repo"]) not in json.dumps(response)


@pytest.mark.parametrize("mode,dtype", [("L", np.uint8), ("RGBA", np.uint8), ("I;16", np.uint16)])
def test_invalid_physical_rgb_before_model(assets, monkeypatch, mode, dtype):
    shape = (40, 60, 4) if mode == "RGBA" else (40, 60)
    Image.fromarray(np.ones(shape, dtype), mode).save(assets.resolve("data/invalid.png"))
    monkeypatch.setattr(api, "_get_model", lambda *_, **__: pytest.fail("model must not load"))
    response = call(assets, inputs=[{"path": "data/invalid.png"}])
    assert response["error"]["code"] == "INVALID_INPUT"


def write_masked(assets, name, partial=False):
    path = assets.resolve("data/" + name)
    with rasterio.open(path, "w", driver="GTiff", width=60, height=40, count=3, dtype="uint8",
                       nodata=0, crs="EPSG:32632", transform=rasterio.Affine(2, 0, 500000, 0, -2, 4500000)) as out:
        array = np.zeros((3, 40, 60), np.uint8)
        if partial:
            array[:, 1:, :] = 90
        out.write(array)


def test_nodata_distinct_from_zero_detection(assets, monkeypatch):
    write_masked(assets, "nodata.tif")
    monkeypatch.setattr(api, "_get_model", lambda *_, **__: pytest.fail("NoData must skip inference"))
    response = call(assets, inputs=[{"path": "data/nodata.tif"}])
    assert response["status"] == "success"
    image = response["result"]["images"][0]
    assert image["observation_status"] == "unobservable" and image["valid_pixels"] == 0
    assert image["source_crs"] == "EPSG:32632" and image["affine"][0] == 2
    class Empty:
        def predict_image(self, _):
            return []
    monkeypatch.setattr(api, "_get_model", lambda *_, **__: Empty())
    response = call(assets)
    assert response["status"] == "success"
    assert response["result"]["total_count"] == 0
    assert response["result"]["images"][0]["observation_status"] == "observed"


def test_partial_nodata_rejected_before_model(assets, monkeypatch):
    write_masked(assets, "partial.tif", partial=True)
    monkeypatch.setattr(api, "_get_model", lambda *_, **__: pytest.fail("model must not load"))
    response = call(assets, inputs=[{"path": "data/partial.tif"}])
    assert response["error"]["code"] == "INVALID_INPUT"
    assert "ROI" in response["error"]["message"]


def test_missing_and_escaping_assets(assets, tmp_path):
    response = call(assets, inputs=[{"path": "data/missing.png"}])
    assert response["error"]["code"] == "ASSET_NOT_FOUND"
    outside = tmp_path / "outside.png"
    outside.write_bytes(b"outside")
    (assets.roots["data"] / "escape.png").symlink_to(outside)
    response = call(assets, inputs=[{"path": "data/escape.png"}])
    assert response["error"]["code"] == "INVALID_INPUT"


def test_accepts_external_absolute_and_unprefixed_relative_inputs(assets, fake_model, tmp_path):
    external = tmp_path / "outside.png"
    Image.fromarray(np.full((40, 60, 3), 90, np.uint8), "RGB").save(external)
    for valid_path in (str(external), "a.png"):
        response = call(assets, inputs=[{"path": valid_path, "object_id": "EXT"}])
        assert response["status"] == "success", response
        assert response["result"]["images"][0]["path"] == valid_path
        assert response["runtime"]["device_actual"] == "cpu"


def test_cancelled_call(assets):
    cancel = threading.Event()
    cancel.set()
    response = api.execute({"inputs": [{"path": "data/a.png"}]}, assets=assets, cancel=cancel)
    assert response["status"] == "cancelled"
    assert response["error"]["code"] == "CANCELLED"


def test_native_degenerate_cycle_is_preserved(assets, monkeypatch):
    class Degenerate:
        def predict_image(self, _):
            return [[30, 30, 100, 100, 30, 30]]
    monkeypatch.setattr(api, "_get_model", lambda *_, **__: Degenerate())
    response = call(assets)
    assert response["status"] == "success", response["error"]
    instance = response["result"]["instances"][0]
    assert len(instance["polygon_pixels"]) == 3
    assert instance["quality_flags"]["degenerate"]
    assert instance["quality_flags"]["closed"]


def test_execution_failure_and_recovery(assets, monkeypatch):
    from rs_tool_contracts.execution import ToolFailure
    class Failed:
        def predict_image(self, _):
            raise ToolFailure("INFERENCE_FAILED", "Non-finite network output")
    monkeypatch.setattr(api, "_get_model", lambda *_, **__: Failed())
    failed = call(assets)
    assert failed["status"] == "error" and failed["result"] is None
    run_path = assets.roots["outputs"] / "polyworld" / failed["run_id"]
    assert json.loads((run_path / "status.json").read_text())["status"] == "error"
    assert not (run_path / "summary.json").exists()
    monkeypatch.setattr(api, "_get_model", lambda *_, **__: FakeModel())
    assert call(assets)["status"] == "success"


def test_forward_library_value_error_is_inference_failure():
    import torch
    from polyworld.core import PolyWorldExtractor
    from rs_tool_contracts.execution import ToolFailure
    model = PolyWorldExtractor.__new__(PolyWorldExtractor)
    model.device = torch.device("cpu")
    model._lock = threading.RLock()
    model._bn_buffers = []
    def failed(_):
        raise ValueError("numeric library failure inside model forward")
    model.model = failed
    with pytest.raises(ToolFailure) as caught:
        model.predict_image(np.full((40, 60, 3), 90, np.uint8))
    assert caught.value.info.code == "INFERENCE_FAILED"


def test_verified_manifest_identity_invalidates_hot_cache_even_with_same_stats(tmp_path, monkeypatch):
    import os
    import polyworld.core
    import rs_tool_contracts.method_runtime
    root = tmp_path / "RS-Weights/PolyWorld"
    root.mkdir(parents=True)
    manifest = root / "manifest.json"
    manifest.write_text("manifest-A")
    fixed = manifest.stat()
    paths = {role: root / (role + ".pt") for role in ("backbone", "segmentation_head", "matching")}
    calls = []
    def constructor(device, *, weight_paths):
        model = object()
        calls.append(model)
        return model
    monkeypatch.setenv("ERS_ROOT", str(tmp_path))
    monkeypatch.setattr(api, "_MODELS", {})
    monkeypatch.setattr(api, "_LOADS", 0)
    monkeypatch.setattr(polyworld.core, "PolyWorldExtractor", constructor)
    monkeypatch.setattr(rs_tool_contracts.method_runtime, "verify_weights", lambda *_, **__: paths)
    first = api._get_model("cpu")
    assert api._get_model("cpu") is first and len(calls) == 1
    manifest.write_text("manifest-B")
    os.utime(manifest, ns=(fixed.st_atime_ns, fixed.st_mtime_ns))
    assert manifest.stat().st_size == fixed.st_size
    assert manifest.stat().st_mtime_ns == fixed.st_mtime_ns
    assert api._get_model("cpu") is not first and len(calls) == 2


def test_corrupt_and_missing_component(tmp_path):
    from rs_tool_contracts.execution import ToolFailure
    from rs_tool_contracts.method_runtime import verify_weights
    root = tmp_path / "RS-Weights/PolyWorld"
    root.mkdir(parents=True)
    manifest = {"components": [{"role": "backbone", "file": "backbone.pt", "size_bytes": 4,
                                "sha256": hashlib.sha256(b"good").hexdigest()}]}
    (root / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ToolFailure, match="missing or has an invalid checksum"):
        verify_weights("PolyWorld", repo=tmp_path)
    (root / "backbone.pt").write_bytes(b"evil")
    with pytest.raises(ToolFailure, match="missing or has an invalid checksum"):
        verify_weights("PolyWorld", repo=tmp_path)


@pytest.mark.skipif(not (method_weights_dir("PolyWorld") / "backbone.pt").is_file(), reason="deploy verified weights first")
def test_real_cpu_single_image_state_and_cold_hot_determinism():
    import torch
    from polyworld.core import PolyWorldExtractor
    torch.set_num_threads(4)
    rng = np.random.RandomState(42)
    a = rng.randint(0, 256, (73, 91, 3), dtype=np.uint8)
    b = rng.randint(0, 256, (81, 65, 3), dtype=np.uint8)
    model = PolyWorldExtractor("cpu")
    first = model.predict_image(a)
    assert all(torch.equal(getattr(module, name), loaded) for module, name, loaded in model._bn_buffers)
    model.predict_image(b)
    assert model.predict_image(a) == first
    assert model.predict_image(a) == first
    assert model.model.training and model.head_ver.training and model.matching.training
    fresh = PolyWorldExtractor("cpu")
    assert fresh.predict_image(a) == first
    assert all(torch.equal(getattr(module, name), loaded) for module, name, loaded in model._bn_buffers)
