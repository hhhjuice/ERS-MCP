"""Contract and error-path regressions for the SGG tool package (CUDA engine)."""
import json
from pathlib import Path
import threading

import numpy as np
import pytest
from PIL import Image

from sgg_tool import api
from sgg_tool.contracts import SceneGraphResponse, SggModelListResponse
from rs_tool_contracts.paths import AssetPaths

TOOL_DIR = Path(__file__).resolve().parents[1]
REPO = TOOL_DIR.parents[2]

import rs_tool_contracts.method_runtime as _method_runtime


def point_weights_root_at(monkeypatch, root):
    """Redirect every central-weights resolution (contracts and api) to root."""
    monkeypatch.setattr(_method_runtime, "method_weights_dir", lambda name, repo=None: root)
    monkeypatch.setattr(api, "method_weights_dir", lambda name, repo=None: root)


def deploy_fake_manifest(weights):
    import hashlib

    weights.mkdir(parents=True, exist_ok=True)
    components = []
    for role, filename in (("checkpoint-sgg-hbb", "rpcm_hbb_sgdet.pth"),
                           ("detector-hbb", "hbb_swin_l_obd.pth"),
                           ("glove-embeddings", "glove.6B.200d.zip"),
                           ("dataset-statistics", "STAR_with_attribute_train_statistics.cache"),
                           ("pruning-autoencoder-hbb", "best_model_HBB.pth"),
                           ("pruning-autoencoder-obb", "best_model_OBB.pth")):
        target = weights / filename
        target.write_bytes(b"x" * 4096)
        components.append({"role": role, "file": filename,
                           "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
                           "size_bytes": target.stat().st_size})
    (weights / "manifest.json").write_text(json.dumps({"components": components}) + "\n")



@pytest.fixture
def assets(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    Image.fromarray(np.full((400, 600, 3), 80, np.uint8), "RGB").save(data / "scene.png")
    return AssetPaths(repo=REPO, data=data, outputs=tmp_path / "outputs")


def call(assets, **kwargs):
    return api.execute({"inputs": [{"path": "data/scene.png", "object_id": "S"}], **kwargs}, assets=assets)


@pytest.fixture(autouse=True)
def deployment_settings(monkeypatch):
    monkeypatch.setenv("RS_TOOL_DEVICE", "cpu")


@pytest.mark.parametrize("invalid", [
    {"images": ["data/scene.png"]}, {"unexpected": True}, {"device": "cuda"}, {"preview_limit": 101},
    {"model_id": "sgg-rpcm-obb-sgdet-v1"}, {"score_threshold": 1.5}, {"score_threshold": "0.5"},
    {"inputs": [{"path": "repo/scene.png"}]}, {"inputs": [{"path": "~/scene.png"}]}, {"inputs": [{"path": "data/../scene.png"}]},
    {"output_dir": "repo/results"}, {"inputs": []},
])
def test_strict_request(assets, invalid):
    response = call(assets, **invalid)
    assert response["status"] == "error"
    assert response["error"]["code"] == "INVALID_INPUT"


def test_model_catalog():
    response = api.list_models()
    assert response["status"] == "success"
    assert response["model"] is None and response["runtime"] is None
    SggModelListResponse.model_validate(response)
    result = response["result"]
    assert result["total_count"] == 1
    assert result["models"][0]["label_semantics"] == "opaque"
    assert any("CUDA" in warning for warning in response["warnings"])


def test_missing_weights_before_model(assets, monkeypatch, tmp_path):
    point_weights_root_at(monkeypatch, tmp_path)
    response = call(assets)
    assert response["status"] == "error"
    assert response["error"]["code"] == "MODEL_ASSET_ERROR"


def test_cpu_device_refusal_with_deployed_manifest(assets, monkeypatch, tmp_path):
    """A verified deployment still refuses CPU devices with a structured error."""
    weights = tmp_path / "weights"
    deploy_fake_manifest(weights)
    point_weights_root_at(monkeypatch, weights)
    response = call(assets)
    assert response["status"] == "error"
    assert response["error"]["code"] == "DEVICE_UNAVAILABLE"
    assert "CUDA" in response["error"]["message"]


def test_missing_asset(assets):
    response = call(assets, inputs=[{"path": "data/absent.png"}])
    assert response["error"]["code"] == "ASSET_NOT_FOUND"


def test_undecodable_input(assets):
    assets.resolve("data/broken.png").write_bytes(b"not an image")
    response = call(assets, inputs=[{"path": "data/broken.png"}])
    assert response["error"]["code"] == "INVALID_INPUT"


def test_cancelled_run(assets):
    cancel = threading.Event()
    cancel.set()
    response = api.execute({"inputs": [{"path": "data/scene.png"}]}, assets=assets, cancel=cancel)
    assert response["status"] == "cancelled"


def test_success_shape_with_fake_predictor(assets, monkeypatch, tmp_path):
    weights = tmp_path / "weights"
    deploy_fake_manifest(weights)
    point_weights_root_at(monkeypatch, weights)

    class FakePredictor:
        def predict(self, image, score_threshold):
            return [{"subject_class": "obj-03", "object_class": "obj-07", "predicate": "rel-11", "score": 0.5,
                     "subject_box_xyxy": [10.0, 10.0, 90.0, 90.0], "object_box_xyxy": [100.0, 40.0, 180.0, 120.0]}]

    from rs_tool_contracts.geometry import PublicModelInfo
    monkeypatch.setattr(api, "_get_model", lambda device, repo: FakePredictor())
    monkeypatch.setattr(api, "model_descriptor",
                        lambda *a, **k: PublicModelInfo(model_id="sgg-fake", model_version="test", available=True,
                                                        checkpoints=[{"role": "checkpoint-test", "path": "repo/weights/test.pth",
                                                                     "sha256": "0" * 64, "size_bytes": 1}]))
    monkeypatch.setenv("RS_TOOL_PREVIEW_LIMIT", "0")
    response = call(assets)
    assert response["status"] == "success", response["error"]
    assert response["model"]["model_id"] == "sgg-fake"
    assert response["runtime"]["device_requested"] == "cpu"
    SceneGraphResponse.model_validate(response)
    prediction = next(a for a in response["artifacts"] if a["role"] == "predictions")
    full = json.loads(assets.resolve(prediction["path"]).read_text())
    assert full["result"]["total_count"] == 1
    assert full["result"]["triples"][0]["predicate"] == "rel-11"
    assert response["result"]["returned_count"] == 0 and response["result"]["preview_truncated"]

    external = tmp_path / "outside-scene.png"
    external.write_bytes(assets.resolve("data/scene.png").read_bytes())
    for valid_path in (str(external), "scene.png"):
        ext_resp = call(assets, inputs=[{"path": valid_path, "object_id": "S"}])
        assert ext_resp["status"] == "success", ext_resp
        assert ext_resp["result"]["images"][0]["path"] == valid_path


def test_cli_reports_device_refusal(assets, capsys, monkeypatch, tmp_path):
    monkeypatch.setenv("ERS_ROOT", str(assets.roots["repo"]))
    monkeypatch.setenv("ERS_DATA_ROOT", str(assets.roots["data"]))
    monkeypatch.setenv("ERS_OUTPUT_ROOT", str(assets.roots["outputs"]))
    weights = tmp_path / "weights"
    deploy_fake_manifest(weights)
    point_weights_root_at(monkeypatch, weights)
    from sgg_tool.cli import main
    with pytest.raises(SystemExit):
        main(["sgg_predict_scene_graph", "--asset", "data/scene.png"])
    printed = json.loads(capsys.readouterr().out)
    assert printed["status"] == "error"
    assert printed["error"]["code"] == "DEVICE_UNAVAILABLE"
    assert "CUDA" in printed["error"]["message"]


def test_no_training_or_evaluation_surface():
    import inspect
    from sgg_tool import api as module
    source = inspect.getsource(module)
    for forbidden in ("train", "optimizer", "ground_truth", "evaluate"):
        assert forbidden not in source, forbidden
