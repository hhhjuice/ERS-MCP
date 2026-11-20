"""Contract, artifact and error-path regressions for the SatMAE tool package."""
import hashlib
import json
from pathlib import Path
import threading

import numpy as np
import pytest
from PIL import Image

from satmae_tool import api
from satmae_tool.contracts import SatmaeModelListResponse, SceneClassificationResponse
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
    Image.fromarray(np.full((240, 260, 3), 110, np.uint8), "RGB").save(data / "scene.png")
    Image.fromarray(np.full((240, 260, 3), 130, np.uint8), "RGB").save(data / "scene2.png")
    Image.fromarray(np.full((240, 260, 3), 150, np.uint8), "RGB").save(data / "scene3.png")
    return AssetPaths(repo=REPO, data=data, outputs=tmp_path / "outputs")


class FakeModel:
    def __init__(self):
        self.temporal_calls = []

    def predict_rgb(self, image):
        scores = np.full(62, 0.25 / 61)
        scores[7] = 0.75
        return scores

    def predict_temporal(self, images):
        self.temporal_calls.append(len(images))
        return self.predict_rgb(None)


@pytest.fixture
def fake_model(monkeypatch):
    from rs_tool_contracts.geometry import PublicModelInfo
    fake = FakeModel()
    monkeypatch.setattr(api, "_get_model", lambda device, model_id, repo: fake)
    monkeypatch.setattr(api, "model_descriptor",
                        lambda *a, **k: PublicModelInfo(model_id="satmae-fake", model_version="test", available=True,
                                                        checkpoints=[{"role": "checkpoint-test", "path": "repo/weights/test.pth",
                                                                     "sha256": "0" * 64, "size_bytes": 1}]))
    return fake


def call(assets, **kwargs):
    return api.execute({"inputs": [{"path": "data/scene.png", "object_id": "S", "timestamp": "2016-05-01T10"}],
                        **kwargs}, assets=assets)


@pytest.fixture(autouse=True)
def deployment_settings(monkeypatch):
    monkeypatch.setenv("RS_TOOL_DEVICE", "cpu")


@pytest.mark.parametrize("invalid", [
    {"images": ["data/scene.png"]}, {"unexpected": True}, {"device": "cuda"}, {"preview_limit": 101},
    {"model_id": "satmae-sentinel-v1"}, {"top_k": 0}, {"top_k": 63},
    {"inputs": [{"path": "/tmp/scene.png"}]}, {"inputs": [{"path": "data/../scene.png"}]},
    {"output_dir": "repo/results"}, {"inputs": []},
    {"model_id": "satmae-fmow-temporal-v1", "inputs": [{"path": "data/scene.png"}]},
    {"inputs": [{"path": "data/scene.png", "timestamp": "2016-5-01T10"}]},
])
def test_strict_request(assets, invalid):
    response = call(assets, **invalid)
    assert response["status"] == "error"
    assert response["error"]["code"] == "INVALID_INPUT"


def test_model_catalog():
    response = api.list_models()
    assert response["status"] == "success"
    SatmaeModelListResponse.model_validate(response)
    result = response["result"]
    assert result["total_count"] == 2 and result["default_model_id"] == "satmae-fmow-temporal-v1"


def test_missing_weights_before_model(assets, monkeypatch, tmp_path):
    point_weights_root_at(monkeypatch, api, tmp_path)
    response = call(assets)
    assert response["status"] == "error"
    assert response["error"]["code"] == "MODEL_ASSET_ERROR"


@pytest.mark.parametrize("model_id", ["satmae-fmow-rgb-v1", "satmae-fmow-temporal-v1"])
@pytest.mark.parametrize("limit", [0, 1, 100])
def test_complete_artifacts_and_preview(assets, fake_model, monkeypatch, model_id, limit):
    monkeypatch.setenv("RS_TOOL_PREVIEW_LIMIT", str(limit))
    response = call(assets, model_id=model_id)
    assert response["status"] == "success", response["error"]
    SceneClassificationResponse.model_validate(response)
    result = response["result"]
    assert result["total_count"] == 1
    assert result["returned_count"] == min(limit, 1)
    prediction = next(a for a in response["artifacts"] if a["role"] == "predictions")
    path = assets.resolve(prediction["path"])
    full = json.loads(path.read_text())
    row = full["result"]["predictions"][0]
    assert row["class_index"] == 7 and abs(row["confidence"] - 0.75) < 1e-9
    assert len(row["top_k"]) == 5 and row["top_k"][0]["class_index"] == 7
    assert hashlib.sha256(path.read_bytes()).hexdigest() == prediction["sha256"]
    assert json.loads((path.parent / "status.json").read_text())["status"] == "success"
    assert json.loads((path.parent / "summary.json").read_text()) == response
    assert str(assets.roots["repo"]) not in json.dumps(response)


def test_temporal_grouping_by_object_id(assets, fake_model):
    response = call(assets, model_id="satmae-fmow-temporal-v1", top_k=3, inputs=[
        {"path": "data/scene.png", "object_id": "AOI-1", "timestamp": "2016-05-01T10"},
        {"path": "data/scene2.png", "object_id": "AOI-1", "timestamp": "2017-06-01T10"},
        {"path": "data/scene3.png", "object_id": "AOI-1", "timestamp": "2018-07-01T10"},
        {"path": "data/scene.png", "timestamp": "2016-05-01T10"},
    ])
    assert response["status"] == "success", response["error"]
    assert response["result"]["total_count"] == 2
    assert fake_model.temporal_calls == [3, 1]
    assert response["result"]["predictions"][0]["object_id"] == "AOI-1"
    assert response["result"]["predictions"][1]["object_id"].startswith("input-")


def test_temporal_over_three_rejected(assets, fake_model):
    response = call(assets, model_id="satmae-fmow-temporal-v1", inputs=[
        {"path": "data/scene.png", "object_id": "AOI-1", "timestamp": "2016-05-01T10"},
        {"path": "data/scene2.png", "object_id": "AOI-1", "timestamp": "2017-06-01T10"},
        {"path": "data/scene3.png", "object_id": "AOI-1", "timestamp": "2018-07-01T10"},
        {"path": "data/scene.png", "object_id": "AOI-1", "timestamp": "2016-05-01T10"},
    ])
    assert response["error"]["code"] == "INVALID_INPUT"


def test_missing_asset(assets, fake_model):
    response = call(assets, inputs=[{"path": "data/absent.png", "timestamp": "2016-05-01T10"}])
    assert response["error"]["code"] == "ASSET_NOT_FOUND"


def test_undecodable_input(assets, fake_model):
    assets.resolve("data/broken.png").write_bytes(b"not an image")
    response = call(assets, inputs=[{"path": "data/broken.png", "timestamp": "2016-05-01T10"}])
    assert response["error"]["code"] == "INVALID_INPUT"


def test_cancelled_run(assets, fake_model):
    cancel = threading.Event()
    cancel.set()
    response = api.execute({"inputs": [{"path": "data/scene.png", "timestamp": "2016-05-01T10"}]}, assets=assets, cancel=cancel)
    assert response["status"] == "cancelled"


def tmp_json(tmp_path, payload):
    import json as jsonlib
    path = tmp_path / "satmae_cli_payload.json"
    path.write_text(jsonlib.dumps(payload))
    return str(path)


def test_cli_matches_python(assets, fake_model, capsys, monkeypatch, tmp_path):
    monkeypatch.setenv("RS_BENCHMARK_ROOT", str(assets.roots["repo"]))
    monkeypatch.setenv("RS_BENCHMARK_DATA_ROOT", str(assets.roots["data"]))
    monkeypatch.setenv("RS_BENCHMARK_OUTPUT_ROOT", str(assets.roots["outputs"]))
    from satmae_tool.cli import main
    monkeypatch.setenv("RS_TOOL_PREVIEW_LIMIT", "5")
    payload = tmp_json(tmp_path, {"inputs": [{"path": "data/scene.png", "timestamp": "2016-05-01T10"}]})
    main(["satmae_classify_scene", "--input-json", payload])
    printed = json.loads(capsys.readouterr().out)
    reference = call(assets, inputs=[{"path": "data/scene.png", "timestamp": "2016-05-01T10"}])
    assert printed["status"] == "success"
    assert printed["result"]["total_count"] == reference["result"]["total_count"]
    assert printed["result"]["predictions"][0]["top_k"] == reference["result"]["predictions"][0]["top_k"]


def test_no_training_or_evaluation_surface():
    import inspect
    from satmae_tool import api as module
    source = inspect.getsource(module)
    for forbidden in ("train", "optimizer", "ground_truth", "evaluate"):
        assert forbidden not in source, forbidden


@pytest.fixture
def cuda_probe(monkeypatch):
    """Exercise selection on a CPU test host; only CUDA operations are isolated."""
    import torch

    monkeypatch.setenv("RS_TOOL_DEVICE", "auto")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "test GPU")
    original_ones = torch.ones
    allocations, synchronizations = [], []

    def cpu_storage(*args, **kwargs):
        allocations.append((args, dict(kwargs)))
        kwargs["device"] = "cpu"
        return original_ones(*args, **kwargs)

    monkeypatch.setattr(torch, "ones", cpu_storage)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: synchronizations.append(str(device)))
    return allocations, synchronizations


@pytest.mark.parametrize("model_id", ["satmae-fmow-rgb-v1", "satmae-fmow-temporal-v1"])
@pytest.mark.parametrize("message", [
    "cuDNN error: CUDNN_STATUS_NOT_INITIALIZED",
    "cuDNN error: CUDNN_STATUS_ARCH_MISMATCH",
    "CUDA error: no kernel image is available for execution on the device",
    "CUDA error: invalid device function",
])
def test_auto_cuda_incompatibility_falls_back_before_model(
        assets, fake_model, monkeypatch, cuda_probe, tmp_path, model_id, message):
    import torch

    def incompatible(*args, **kwargs):
        raise RuntimeError(message)

    monkeypatch.setattr(torch.nn.functional, "conv2d", incompatible)
    loaded = []
    monkeypatch.setattr(api, "_get_model", lambda device, *args: loaded.append(str(device)) or fake_model)
    audit = tmp_path / "private-audit"
    monkeypatch.setenv("RS_TOOL_AUDIT_ROOT", str(audit))
    response = call(assets, model_id=model_id)
    assert response["status"] == "success", response["error"]
    assert loaded == ["cpu"]
    assert any("CPU" in warning and message in warning for warning in response["warnings"])
    record = json.loads((audit / f"{response['run_id']}.json").read_text())
    assert record["runtime"]["device_requested"] == "auto"
    assert record["runtime"]["device_actual"] == "cpu"
    assert record["runtime"]["gpu_name"] is None
    assert message in record["device_fallback_reason"]


def test_auto_compatible_cuda_is_probed_and_kept(assets, fake_model, monkeypatch, cuda_probe, tmp_path):
    loaded = []
    monkeypatch.setattr(api, "_get_model", lambda device, *args: loaded.append(str(device)) or fake_model)
    audit = tmp_path / "private-audit"
    monkeypatch.setenv("RS_TOOL_AUDIT_ROOT", str(audit))
    response = call(assets)
    assert response["status"] == "success", response["error"]
    assert loaded == ["cuda:0"]
    allocations, synchronizations = cuda_probe
    assert allocations  # A CUDA kernel must be attempted before the large model is loaded.
    assert synchronizations == ["cuda:0", "cuda:0"]  # Probe completion and inference completion.
    assert all(str(kwargs["device"]) == "cuda:0" for _, kwargs in allocations)
    record = json.loads((audit / f"{response['run_id']}.json").read_text())
    assert record["runtime"]["device_actual"] == "cuda:0"
    assert record["device_fallback_reason"] is None


@pytest.mark.parametrize("requested,available", [("cpu", True), ("auto", False)])
def test_cpu_selection_does_not_probe(assets, fake_model, monkeypatch, cuda_probe, requested, available):
    import torch

    monkeypatch.setenv("RS_TOOL_DEVICE", requested)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: available)
    response = call(assets)
    assert response["status"] == "success", response["error"]
    assert cuda_probe == ([], [])


def test_explicit_cuda_incompatibility_fails_without_loading_model(assets, fake_model, monkeypatch, cuda_probe):
    import torch

    monkeypatch.setenv("RS_TOOL_DEVICE", "cuda:1")

    def incompatible(*args, **kwargs):
        raise RuntimeError("cuDNN error: CUDNN_STATUS_NOT_INITIALIZED")

    monkeypatch.setattr(torch.nn.functional, "conv2d", incompatible)
    loaded = []
    monkeypatch.setattr(api, "_get_model", lambda *args: loaded.append(True) or fake_model)
    response = call(assets)
    assert response["status"] == "error"
    assert response["error"]["code"] == "DEVICE_UNAVAILABLE"
    assert loaded == []


@pytest.mark.parametrize("failure", [
    RuntimeError("CUDA out of memory"),
    RuntimeError("CUDNN_STATUS_NOT_INITIALIZED: CUDA out of memory"),
    RuntimeError("cuDNN error: CUDNN_STATUS_ALLOC_FAILED"),
    RuntimeError("cuDNN error: CUDNN_STATUS_EXECUTION_FAILED"),
    RuntimeError("unexpected internal failure"),
    ValueError("invalid tensor input"),
])
def test_auto_probe_other_errors_do_not_load_model_or_fallback(
        assets, fake_model, monkeypatch, cuda_probe, failure):
    import torch

    def fail(*args, **kwargs):
        raise failure

    monkeypatch.setattr(torch.nn.functional, "conv2d", fail)
    loaded = []
    monkeypatch.setattr(api, "_get_model", lambda *args: loaded.append(True) or fake_model)
    response = call(assets)
    assert response["status"] == "error"
    assert loaded == []


def test_cancelled_auto_does_not_probe_or_load_model(assets, fake_model, monkeypatch, cuda_probe):
    cancelled = threading.Event()
    cancelled.set()
    loaded = []
    monkeypatch.setattr(api, "_get_model", lambda *args: loaded.append(True) or fake_model)
    response = api.execute({"inputs": [{"path": "data/scene.png", "timestamp": "2016-05-01T10"}]},
                           assets=assets, cancel=cancelled)
    assert response["status"] == "cancelled"
    assert cuda_probe == ([], [])
    assert loaded == []


@pytest.mark.parametrize("failure", [
    RuntimeError("cuDNN error: CUDNN_STATUS_NOT_INITIALIZED"),
    RuntimeError("CUDA out of memory"),
])
def test_auto_never_retries_model_failures_on_cpu(assets, fake_model, monkeypatch, cuda_probe, failure):
    loaded = []

    def fail(device, *args):
        loaded.append(str(device))
        raise failure

    monkeypatch.setattr(api, "_get_model", fail)
    response = call(assets)
    assert response["status"] == "error"
    assert loaded == ["cuda:0"]


def test_auto_synchronization_incompatibility_falls_back(assets, fake_model, monkeypatch, cuda_probe):
    import torch

    def incompatible(device):
        raise RuntimeError("CUDA error: no kernel image is available for execution on the device")

    monkeypatch.setattr(torch.cuda, "synchronize", incompatible)
    loaded = []
    monkeypatch.setattr(api, "_get_model", lambda device, *args: loaded.append(str(device)) or fake_model)
    response = call(assets)
    assert response["status"] == "success", response["error"]
    assert loaded == ["cpu"]


def test_cancellation_during_probe_prevents_fallback_and_model_load(
        assets, fake_model, monkeypatch, cuda_probe):
    import torch

    cancelled = threading.Event()

    def cancel_probe(*args, **kwargs):
        cancelled.set()
        raise RuntimeError("cuDNN error: CUDNN_STATUS_NOT_INITIALIZED")

    monkeypatch.setattr(torch.nn.functional, "conv2d", cancel_probe)
    loaded = []
    monkeypatch.setattr(api, "_get_model", lambda *args: loaded.append(True) or fake_model)
    response = api.execute({"inputs": [{"path": "data/scene.png", "timestamp": "2016-05-01T10"}]},
                           assets=assets, cancel=cancelled)
    assert response["status"] == "cancelled"
    assert loaded == []


def test_explicit_compatible_cuda_uses_requested_index(assets, fake_model, monkeypatch, cuda_probe):
    monkeypatch.setenv("RS_TOOL_DEVICE", "cuda:1")
    loaded = []
    monkeypatch.setattr(api, "_get_model", lambda device, *args: loaded.append(str(device)) or fake_model)
    response = call(assets)
    assert response["status"] == "success", response["error"]
    assert loaded == ["cuda:1"]
    assert cuda_probe[1] == ["cuda:1", "cuda:1"]
