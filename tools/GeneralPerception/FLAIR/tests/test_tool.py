"""Contract, artifact and error-path regressions for the FLAIR tool package."""
import hashlib
import json
from pathlib import Path
import threading

import numpy as np
import pytest
import rasterio

from flair_tool import api
from flair_tool.contracts import FlairModelListResponse, LandCoverResponse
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
    array = np.tile(np.arange(512 * 512 * 4, dtype=np.uint16).reshape(512, 512, 4) % 251, (1, 1, 1)).astype(np.uint8)
    with rasterio.open(data / "patch.tif", "w", driver="GTiff", width=512, height=512, count=4, dtype="uint8",
                       crs="EPSG:2154", transform=rasterio.Affine(0.2, 0.0, 400000.0, 0.0, -0.2, 6900000.0)) as out:
        out.write(array.transpose(2, 0, 1))
    with rasterio.open(data / "small.tif", "w", driver="GTiff", width=256, height=256, count=4, dtype="uint8") as out:
        out.write(np.zeros((4, 256, 256), np.uint8))
    with rasterio.open(data / "rgb.tif", "w", driver="GTiff", width=512, height=512, count=3, dtype="uint8") as out:
        out.write(np.zeros((3, 512, 512), np.uint8))
    return AssetPaths(repo=REPO, data=data, outputs=tmp_path / "outputs")


class FakeModel:
    def predict(self, normalized):
        grid = np.indices(normalized.shape[1:]).sum(axis=0)
        return (grid % 19).astype("int64")


@pytest.fixture
def fake_model(monkeypatch):
    from rs_tool_contracts.geometry import PublicModelInfo
    monkeypatch.setattr(api, "_get_model", lambda device, repo: FakeModel())
    monkeypatch.setattr(api, "model_descriptor",
                        lambda *a, **k: PublicModelInfo(model_id="flair-fake", model_version="test", available=True,
                                                        checkpoints=[{"role": "checkpoint-test", "path": "repo/weights/test.safetensors",
                                                                     "sha256": "0" * 64, "size_bytes": 1}]))


@pytest.fixture(autouse=True)
def deployment_settings(monkeypatch):
    monkeypatch.setenv("RS_TOOL_DEVICE", "cpu")


def call(assets, **kwargs):
    return api.execute({"inputs": [{"path": "data/patch.tif", "object_id": "P"}], **kwargs}, assets=assets)


@pytest.mark.parametrize("invalid", [
    {"images": ["data/patch.tif"]}, {"unexpected": True}, {"device": "cuda"}, {"preview_limit": 101},
    {"model_id": "flair-lc-fused-v1"}, {"model_id": "unknown"},
    {"inputs": [{"path": "/tmp/patch.tif"}]}, {"inputs": [{"path": "data/../patch.tif"}]},
    {"output_dir": "repo/results"}, {"inputs": []},
])
def test_strict_request(assets, invalid):
    response = call(assets, **invalid)
    assert response["status"] == "error"
    assert response["error"]["code"] == "INVALID_INPUT"


def test_model_catalog():
    response = api.list_models()
    assert response["status"] == "success"
    FlairModelListResponse.model_validate(response)
    result = response["result"]
    assert result["total_count"] == 1 and result["models"][0]["num_classes"] == 19
    assert result["models"][0]["label_semantics"] == "opaque"


def test_missing_weights_before_model(assets, monkeypatch, tmp_path):
    point_weights_root_at(monkeypatch, api, tmp_path)
    response = call(assets)
    assert response["status"] == "error"
    assert response["error"]["code"] == "MODEL_ASSET_ERROR"


def test_patch_size_and_band_constraints(assets, fake_model):
    for name, message in (("small.tif", "512x512"), ("rgb.tif", "four-band")):
        response = call(assets, inputs=[{"path": f"data/{name}"}])
        assert response["error"]["code"] == "INVALID_INPUT"
        assert message in response["error"]["message"]


@pytest.mark.parametrize("limit", [0, 1, 100])
def test_complete_artifacts_and_preview(assets, fake_model, monkeypatch, limit):
    monkeypatch.setenv("RS_TOOL_PREVIEW_LIMIT", str(limit))
    response = call(assets)
    assert response["status"] == "success", response["error"]
    LandCoverResponse.model_validate(response)
    result = response["result"]
    assert result["total_count"] == 1
    assert result["returned_count"] == min(limit, 1)
    assert len(result["maps"]) == min(limit, 1)
    assert result["images"][0]["selected_channels_one_based"] == [4, 1, 2]
    prediction = next(a for a in response["artifacts"] if a["role"] == "predictions")
    path = assets.resolve(prediction["path"])
    full = json.loads(path.read_text())
    row = full["result"]["maps"][0]
    assert row["native_shape"] == [512, 512]
    assert sum(item["pixel_count"] for item in row["class_counts"]) == 512 * 512
    with rasterio.open(assets.resolve(row["classes_asset"])) as raster:
        stored = raster.read(1)
        assert stored.shape == (512, 512) and stored.dtype == np.uint8
        assert raster.crs.to_string() == "EPSG:2154"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == prediction["sha256"]
    assert json.loads((path.parent / "status.json").read_text())["status"] == "success"
    assert json.loads((path.parent / "summary.json").read_text()) == response
    assert str(assets.roots["repo"]) not in json.dumps(response)


def test_missing_asset(assets, fake_model):
    response = call(assets, inputs=[{"path": "data/absent.tif"}])
    assert response["error"]["code"] == "ASSET_NOT_FOUND"


def test_cancelled_run(assets, fake_model):
    cancel = threading.Event()
    cancel.set()
    response = api.execute({"inputs": [{"path": "data/patch.tif"}]}, assets=assets, cancel=cancel)
    assert response["status"] == "cancelled"


def test_cli_matches_python(assets, fake_model, capsys, monkeypatch):
    monkeypatch.setenv("RS_BENCHMARK_ROOT", str(assets.roots["repo"]))
    monkeypatch.setenv("RS_BENCHMARK_DATA_ROOT", str(assets.roots["data"]))
    monkeypatch.setenv("RS_BENCHMARK_OUTPUT_ROOT", str(assets.roots["outputs"]))
    monkeypatch.setenv("RS_TOOL_PREVIEW_LIMIT", "5")
    from flair_tool.cli import main
    main(["flair_predict_land_cover", "--asset", "data/patch.tif"])
    printed = json.loads(capsys.readouterr().out)
    reference = call(assets)
    assert printed["status"] == "success"
    assert printed["status"] == "success"
    assert printed["result"]["total_count"] == reference["result"]["total_count"]
    left, right = printed["result"]["images"][0], reference["result"]["images"][0]
    left.pop("object_id"), right.pop("object_id")
    assert left == right
    assert printed["result"]["maps"][0]["class_counts"] == reference["result"]["maps"][0]["class_counts"]


def test_no_training_or_evaluation_surface():
    import inspect
    from flair_tool import api as module
    source = inspect.getsource(module)
    for forbidden in ("train", "optimizer", "ground_truth", "evaluate"):
        assert forbidden not in source, forbidden
