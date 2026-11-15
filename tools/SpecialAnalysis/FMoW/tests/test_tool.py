"""Contract, artifact and error-path regressions for the fMoW tool package."""
import json
from pathlib import Path
import threading

import numpy as np
import pytest
from PIL import Image

from fmow_tool import api
from fmow_tool.contracts import FmowModelListResponse, LandUseResponse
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
    Image.fromarray(np.full((300, 400, 3), 120, np.uint8), "RGB").save(data / "aoi.png")
    return AssetPaths(repo=REPO, data=data, outputs=tmp_path / "outputs")


class FakeModel:
    device_spec = "/CPU:0"

    def predict(self, array):
        scores = np.full(63, 0.2 / 62)
        scores[11] = 0.8
        return scores


@pytest.fixture
def fake_model(monkeypatch):
    from rs_tool_contracts.geometry import PublicModelInfo
    monkeypatch.setattr(api, "_get_model", lambda device, repo: FakeModel())
    monkeypatch.setattr(api, "_gpu_name", lambda spec: None)
    monkeypatch.setattr(api, "model_descriptor",
                        lambda *a, **k: PublicModelInfo(model_id="fmow-fake", model_version="test", available=True,
                                                        checkpoints=[{"role": "checkpoint-test", "path": "repo/weights/test.model",
                                                                     "sha256": "0" * 64, "size_bytes": 1}]))


def call(assets, **kwargs):
    return api.execute({"inputs": [{"path": "data/aoi.png", "object_id": "A"}], **kwargs}, assets=assets)


@pytest.fixture(autouse=True)
def deployment_settings(monkeypatch):
    monkeypatch.setenv("RS_TOOL_DEVICE", "cpu")


@pytest.mark.parametrize("invalid", [
    {"images": ["data/aoi.png"]}, {"unexpected": True}, {"device": "cuda"}, {"device": "cuda:x"},
    {"preview_limit": 101}, {"model_id": "fmow-densenet161-meta-v1"}, {"top_k": 0}, {"top_k": 64},
    {"inputs": [{"path": "/tmp/aoi.png"}]}, {"inputs": [{"path": "data/../aoi.png"}]},
    {"output_dir": "repo/results"}, {"inputs": []},
])
def test_strict_request(assets, invalid):
    response = call(assets, **invalid)
    assert response["status"] == "error"
    assert response["error"]["code"] == "INVALID_INPUT"


def test_model_catalog():
    response = api.list_models()
    assert response["status"] == "success"
    FmowModelListResponse.model_validate(response)
    result = response["result"]
    assert result["total_count"] == 1
    assert result["models"][0]["label_semantics"] == "semantic"
    assert len(result["models"][0]["classes"]) == 63
    assert result["models"][0]["classes"][1] == "airport"


def test_missing_weights_before_model(assets, monkeypatch, tmp_path):
    point_weights_root_at(monkeypatch, api, tmp_path)
    response = call(assets)
    assert response["status"] == "error"
    assert response["error"]["code"] == "MODEL_ASSET_ERROR"


@pytest.mark.parametrize("limit", [0, 1, 100])
def test_complete_artifacts_and_preview(assets, fake_model, monkeypatch, limit):
    monkeypatch.setenv("RS_TOOL_PREVIEW_LIMIT", str(limit))
    response = call(assets)
    assert response["status"] == "success", response["error"]
    LandUseResponse.model_validate(response)
    result = response["result"]
    assert result["total_count"] == 1
    assert result["returned_count"] == min(limit, 1)
    prediction = next(a for a in response["artifacts"] if a["role"] == "predictions")
    full = json.loads(assets.resolve(prediction["path"]).read_text())
    row = full["result"]["predictions"][0]
    assert row["class_index"] == 11 and row["class_name"] == "construction_site"
    assert len(row["top_k"]) == 5
    assert json.loads((assets.resolve(prediction["path"]).parent / "status.json").read_text())["status"] == "success"
    assert str(assets.roots["repo"]) not in json.dumps(response)


def test_missing_asset(assets, fake_model):
    response = call(assets, inputs=[{"path": "data/absent.png"}])
    assert response["error"]["code"] == "ASSET_NOT_FOUND"


def test_undecodable_input(assets, fake_model):
    assets.resolve("data/broken.png").write_bytes(b"not an image")
    response = call(assets, inputs=[{"path": "data/broken.png"}])
    assert response["error"]["code"] == "INVALID_INPUT"


def test_cancelled_run(assets, fake_model):
    cancel = threading.Event()
    cancel.set()
    response = api.execute({"inputs": [{"path": "data/aoi.png"}]}, assets=assets, cancel=cancel)
    assert response["status"] == "cancelled"


def test_cli_matches_python(assets, fake_model, capsys, monkeypatch):
    monkeypatch.setenv("RS_BENCHMARK_ROOT", str(assets.roots["repo"]))
    monkeypatch.setenv("RS_BENCHMARK_DATA_ROOT", str(assets.roots["data"]))
    monkeypatch.setenv("RS_BENCHMARK_OUTPUT_ROOT", str(assets.roots["outputs"]))
    from fmow_tool.cli import main
    monkeypatch.setenv("RS_TOOL_PREVIEW_LIMIT", "5")
    main(["fmow_classify_land_use", "--asset", "data/aoi.png"])
    printed = json.loads(capsys.readouterr().out)
    reference = call(assets)
    assert printed["status"] == "success"
    assert printed["result"]["predictions"][0]["top_k"] == reference["result"]["predictions"][0]["top_k"]


def test_no_training_or_evaluation_surface():
    import inspect
    from fmow_tool import api as module
    source = inspect.getsource(module)
    for forbidden in ("train", "optimizer", "ground_truth", "evaluate"):
        assert forbidden not in source, forbidden
