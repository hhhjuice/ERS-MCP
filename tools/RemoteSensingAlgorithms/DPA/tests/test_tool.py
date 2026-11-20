"""Contract, artifact and error-path regressions for the DPA tool package."""
import hashlib
import json
from pathlib import Path
import threading

import numpy as np
import pytest
import rasterio

from dpa_tool import api
from dpa_tool.contracts import DpaModelListResponse, LandCoverResponse
from rs_tool_contracts.paths import AssetPaths

TOOL_DIR = Path(__file__).resolve().parents[1]
REPO = TOOL_DIR.parents[2]

import rs_tool_contracts.method_runtime as _method_runtime


def point_weights_root_at(monkeypatch, api, root):
    """Redirect every central-weights resolution (contracts and api) to root."""
    monkeypatch.setattr(_method_runtime, "method_weights_dir", lambda name, repo=None: root)
    monkeypatch.setattr(api, "method_weights_dir", lambda name, repo=None: root)



@pytest.fixture
def assets(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    width, height = 300, 200
    array = np.tile(np.arange(width * height * 4, dtype=np.uint16).reshape(height, width, 4) % 251, (1, 1, 1)).astype(np.uint8)
    with rasterio.open(data / "scene.tif", "w", driver="GTiff", width=width, height=height, count=4, dtype="uint8",
                       crs="EPSG:32650", transform=rasterio.Affine(2.0, 0.0, 500000.0, 0.0, -2.0, 4400000.0)) as out:
        out.write(array.transpose(2, 0, 1))
    return AssetPaths(repo=REPO, data=data, outputs=tmp_path / "outputs")


class FakeModel:
    def predict(self, image):
        grid = np.indices((image.height, image.width)).sum(axis=0)
        return (grid % 24).astype("int64")


@pytest.fixture
def fake_model(monkeypatch):
    from rs_tool_contracts.geometry import PublicModelInfo
    monkeypatch.setattr(api, "_get_model", lambda device, model_id, repo: FakeModel())
    monkeypatch.setattr(api, "model_descriptor",
                        lambda *arguments, **kwargs: PublicModelInfo(model_id="dpa-fake", model_version="test", available=True,
                                                                     checkpoints=[{"role": "checkpoint-test", "path": "repo/weights/test.pth",
                                                                                  "sha256": "0" * 64, "size_bytes": 1}]))


def call(assets, **kwargs):
    return api.execute({"inputs": [{"path": "data/scene.tif", "object_id": "S"}], **kwargs}, assets=assets)


@pytest.fixture(autouse=True)
def deployment_settings(monkeypatch):
    monkeypatch.setenv("RS_TOOL_DEVICE", "cpu")


@pytest.mark.parametrize("invalid", [
    {"images": ["data/scene.tif"]}, {"unexpected": True}, {"device": "cuda"}, {"device": "cuda:-1"},
    {"preview_limit": True}, {"preview_limit": 101}, {"model_id": "dpa-unet-xian-v1"},
    {"inputs": [{"path": "/tmp/scene.tif"}]}, {"inputs": [{"path": "data/../scene.tif"}]},
    {"output_dir": "repo/results"}, {"inputs": []},
])
def test_strict_request(assets, invalid):
    response = call(assets, **invalid)
    assert response["status"] == "error"
    assert response["error"]["code"] == "INVALID_INPUT"


def test_model_catalog():
    response = api.list_models()
    assert response["status"] == "success"
    DpaModelListResponse.model_validate(response)
    result = response["result"]
    assert result["total_count"] == 5 and result["default_model_id"] == "dpa-unet-wuhan-v1"
    assert all(model["label_semantics"] == "opaque" and model["num_classes"] == 24 for model in result["models"])


def test_missing_weights_before_model(assets, monkeypatch, tmp_path):
    point_weights_root_at(monkeypatch, api, tmp_path)
    response = call(assets)
    assert response["status"] == "error"
    assert response["error"]["code"] == "MODEL_ASSET_ERROR"


@pytest.mark.parametrize("model_id", ["dpa-unet-wuhan-v1", "dpa-unet-chengdu-v1"])
@pytest.mark.parametrize("limit", [0, 1, 100])
def test_complete_artifacts_and_preview(assets, fake_model, monkeypatch, model_id, limit):
    monkeypatch.setenv("RS_TOOL_PREVIEW_LIMIT", str(limit))
    response = call(assets, model_id=model_id)
    assert response["status"] == "success", response["error"]
    LandCoverResponse.model_validate(response)
    result = response["result"]
    assert result["total_count"] == 1
    assert result["returned_count"] == min(limit, 1)
    assert len(result["maps"]) == min(limit, 1)
    prediction = next(a for a in response["artifacts"] if a["role"] == "predictions")
    path = assets.resolve(prediction["path"])
    full = json.loads(path.read_text())
    row = full["result"]["maps"][0]
    assert row["native_shape"] == [200, 300]
    counts = row["class_counts"]
    assert sum(item["pixel_count"] for item in counts) == 200 * 300
    assert all(0 <= item["class_index"] <= 23 for item in counts)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == prediction["sha256"]
    with rasterio.open(assets.resolve(row["classes_asset"])) as raster:
        stored = raster.read(1)
        assert stored.shape == (200, 300) and stored.dtype == np.uint8
        assert raster.crs is not None and raster.crs.to_string() == "EPSG:32650"
        assert raster.transform.a == 2.0
    assert full["result"]["returned_count"] == 1 and len(full["result"]["maps"]) == 1
    assert json.loads((path.parent / "status.json").read_text())["status"] == "success"
    assert json.loads((path.parent / "summary.json").read_text()) == response
    assert str(assets.roots["repo"]) not in json.dumps(response)


def test_chengdu_internal_resize_recorded(assets, fake_model):
    response = call(assets, model_id="dpa-unet-chengdu-v1")
    assert response["status"] == "success"
    image = response["result"]["images"][0]
    assert image["internal_resize"] == "three-quarters-nearest"
    assert any("three-quarters" in warning for warning in response["warnings"])


def test_missing_asset(assets, fake_model):
    response = call(assets, inputs=[{"path": "data/absent.tif"}])
    assert response["error"]["code"] == "ASSET_NOT_FOUND"


def test_undecodable_input(assets, fake_model):
    assets.resolve("data/broken.tif").write_bytes(b"not a tiff")
    response = call(assets, inputs=[{"path": "data/broken.tif"}])
    assert response["error"]["code"] == "INVALID_INPUT"


def test_cancelled_run(assets, fake_model):
    cancel = threading.Event()
    cancel.set()
    response = api.execute({"inputs": [{"path": "data/scene.tif"}]}, assets=assets, cancel=cancel)
    assert response["status"] == "cancelled"
    assert response["error"]["code"] == "CANCELLED"


def test_cli_matches_python(assets, fake_model, capsys, monkeypatch):
    monkeypatch.setenv("RS_BENCHMARK_ROOT", str(assets.roots["repo"]))
    monkeypatch.setenv("RS_BENCHMARK_DATA_ROOT", str(assets.roots["data"]))
    monkeypatch.setenv("RS_BENCHMARK_OUTPUT_ROOT", str(assets.roots["outputs"]))
    from dpa_tool.cli import main
    monkeypatch.setenv("RS_TOOL_PREVIEW_LIMIT", "5")
    main(["dpa_predict_land_cover", "--asset", "data/scene.tif"])
    printed = json.loads(capsys.readouterr().out)
    reference = call(assets)
    assert printed["status"] == "success"
    assert printed["result"]["total_count"] == reference["result"]["total_count"]
    left, right = printed["result"]["images"][0], reference["result"]["images"][0]
    left.pop("object_id"), right.pop("object_id")
    assert left == right
    assert printed["result"]["maps"][0]["class_counts"] == reference["result"]["maps"][0]["class_counts"]


def test_no_training_or_evaluation_surface():
    import inspect
    from dpa_tool import api as module
    source = inspect.getsource(module)
    for forbidden in ("train", "fit(", "optimizer", "ground_truth", "evaluate"):
        assert forbidden not in source, forbidden
