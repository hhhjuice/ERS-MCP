"""Inference contract, artifact integrity and failure-path regressions."""
import json
from pathlib import Path
import shutil
import threading

import numpy as np
import pytest
import rasterio
from rs_tool_contracts.execution import ToolFailure, digest
from rs_tool_contracts.paths import AssetPaths, method_weights_dir

from asd_tool import api
from asd_tool.contracts import AnomalyResponse


@pytest.fixture
def assets(tmp_path, monkeypatch):
    monkeypatch.setenv("RS_TOOL_DEVICE", "cpu")
    monkeypatch.setenv("RS_TOOL_AUDIT_ROOT", str(tmp_path / "audit"))
    data = tmp_path / "data"
    data.mkdir()
    array = np.arange(111 * 9 * 11, dtype=np.float32).reshape(111, 9, 11) / 100000
    with rasterio.open(data / "observation.tif", "w", driver="GTiff", width=11, height=9,
                       count=111, dtype="float32") as target:
        target.write(array)
    return AssetPaths(repo=Path(__file__).resolve().parents[4], data=data, outputs=tmp_path / "outputs")


@pytest.fixture
def fake_engine(monkeypatch):
    class Engine:
        def __init__(self, device, components, *, repo=None):
            pass

        def predict(self, image):
            return np.linspace(.1, .9, 256 * 256, dtype=np.float32).reshape(256, 256)
    monkeypatch.setattr(api, "InferenceEngine", Engine)
    monkeypatch.setattr(api, "_ENGINES", {})
    monkeypatch.setattr(api, "_MODEL_LOADS", 0)
    return Engine


def request(**extra):
    return {"inputs": [{"path": "data/observation.tif"}], **extra}


@pytest.mark.parametrize("extra", [{"mode": "train"}, {"evaluate": True}, {"background": "data/x.npz"},
                                  {"ground_truth": "data/x.tif"}, {"model_id": api.MODEL_ID},
                                  {"preview_limit": True}, {"preview_limit": 101}])
def test_rejected_controls_create_no_runs(assets, extra):
    response = api.execute(request(**extra), assets=assets)
    assert response["error"]["code"] == "INVALID_INPUT"
    assert not assets.roots["outputs"].exists()


def test_preview_retains_all_artifacts_and_model_is_reused(assets, fake_engine, monkeypatch):
    for limit in (0, 1, 100):
        monkeypatch.setenv("RS_TOOL_PREVIEW_LIMIT", str(limit))
        response = api.execute(request(inputs=[{"path": "data/observation.tif"}] * 2), assets=assets)
        AnomalyResponse.model_validate(response)
        assert response["status"] == "success", response
        assert json.loads((assets.roots["data"].parent / "audit" / (response["run_id"] + ".json")).read_text())["runtime"]["model_loads"] == 1
        assert response["result"]["total_count"] == 2
        assert response["result"]["returned_count"] == min(limit, 2)
        for artifact in response["artifacts"]:
            path = assets.resolve(artifact["path"], must_exist=True)
            assert digest(path) == artifact["sha256"]
            assert path.stat().st_size == artifact["size_bytes"]
        full_ref = next(a["path"] for a in response["artifacts"] if a["role"] == "predictions")
        full_path = assets.resolve(full_ref)
        full = json.loads(full_path.read_text())
        assert len(full["result"]["maps"]) == 2
        assert json.loads((full_path.parent / "summary.json").read_text()) == response
        assert json.loads((full_path.parent / "status.json").read_text())["status"] == "success"
        with np.load(assets.resolve(full["result"]["maps"][0]["scores_asset"]), allow_pickle=False) as arrays:
            assert arrays["raw_native"].shape == (9, 11)
            assert arrays["valid_native"].all()


def test_export_failure_has_no_success_marker(assets, fake_engine, monkeypatch):
    def fail(*args):
        raise ToolFailure("INFERENCE_FAILED", "Simulated disk export failure")
    monkeypatch.setattr(api, "_preview", fail)
    response = api.execute(request(), assets=assets)
    assert response["status"] == "error"
    assert response["error"]["code"] == "INFERENCE_FAILED"
    assert not list(assets.roots["outputs"].rglob("summary.json"))
    markers = list(assets.roots["outputs"].rglob("status.json"))
    assert len(markers) == 1
    assert json.loads(markers[0].read_text())["status"] == "error"


def test_cancel_after_forward_does_not_publish_success(assets, fake_engine, monkeypatch):
    cancel = threading.Event()
    original = fake_engine.predict
    def predict(self, image):
        raw = original(self, image)
        cancel.set()
        return raw
    monkeypatch.setattr(fake_engine, "predict", predict)
    response = api.execute(request(), assets=assets, cancel=cancel)
    assert response["status"] == "cancelled"
    assert not list(assets.roots["outputs"].rglob("summary.json"))
    assert all(json.loads(p.read_text())["status"] == "cancelled" for p in assets.roots["outputs"].rglob("status.json"))


@pytest.mark.parametrize("mutation", ["missing", "corrupt"])
@pytest.mark.parametrize("role", ["network", "background"])
def test_missing_or_corrupt_components_are_model_asset_error(assets, tmp_path, monkeypatch, mutation, role):
    deployment = tmp_path / "deployment"
    root = deployment / "RS-Weights/ASD"
    shutil.copytree(method_weights_dir("ASD"), root)
    manifest = json.loads((root / "manifest.json").read_text())
    filename = next(item["file"] for item in manifest["components"] if item["role"] == role)
    background = root / filename
    if mutation == "missing":
        background.unlink()
    else:
        background.write_bytes(b"corrupt")
    assets.roots["repo"] = deployment
    response = api.execute(request(), assets=assets)
    assert response["error"]["code"] == "MODEL_ASSET_ERROR"
    assert not list(assets.roots["outputs"].rglob("summary.json"))


def test_explicit_unavailable_gpu_does_not_fallback(assets, monkeypatch):
    import torch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setenv("RS_TOOL_DEVICE", "cuda:0")
    response = api.execute(request(), assets=assets)
    assert response["error"]["code"] == "DEVICE_UNAVAILABLE"
    assert response["result"] is None


def test_first_gpu_request_initializes_context_before_memory_statistics(assets, fake_engine, monkeypatch):
    import torch
    initialized = []
    monkeypatch.setattr(api, "select_device", lambda requested: torch.device("cuda:1"))
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: initialized.append(str(device)))
    def reset(device):
        assert initialized == ["cuda:1"]
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", reset)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "test GPU")
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: 0)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setenv("RS_TOOL_DEVICE", "cuda:1")
    response = api.execute(request(), assets=assets)
    assert response["status"] == "success", response
    assert json.loads((assets.roots["data"].parent / "audit" / (response["run_id"] + ".json")).read_text())["runtime"]["device_actual"] == "cuda:1"


def test_real_network_parameters_and_background_remain_frozen():
    import torch
    from rs_tool_contracts.method_runtime import verify_weights
    from asd_tool.runtime import InferenceEngine
    engine = InferenceEngine(torch.device("cpu"), verify_weights("ASD"))
    modules = [engine.model, *engine.model.models]
    before = [{key: value.clone() for key, value in module.state_dict().items()} for module in modules]
    mean, precision = engine.density.mean.clone(), engine.density.inv_cov.clone()
    image = np.random.default_rng(111).random((17, 19, 3), dtype=np.float32)
    first = engine.predict(image)
    engine.predict(image[:, ::-1].copy())
    assert np.array_equal(first, engine.predict(image))
    for module, saved in zip(modules, before):
        assert not module.training and all(not parameter.requires_grad for parameter in module.parameters())
        assert all(torch.equal(value, module.state_dict()[key]) for key, value in saved.items())
    assert torch.equal(mean, engine.density.mean) and torch.equal(precision, engine.density.inv_cov)


def test_path_escape_and_missing_input_precede_model_loading(assets, tmp_path, monkeypatch):
    def forbidden(*args):
        raise AssertionError("Invalid input must not allocate a model")
    monkeypatch.setattr(api, "InferenceEngine", forbidden)
    outside = tmp_path / "outside.tif"
    outside.write_bytes(b"outside")
    (assets.roots["data"] / "escape.tif").symlink_to(outside)
    for path, expected in [("data/escape.tif", "INVALID_INPUT"), ("data/missing.tif", "ASSET_NOT_FOUND")]:
        response = api.execute(request(inputs=[{"path": path}]), assets=assets)
        assert response["error"]["code"] == expected
    assert not assets.roots["outputs"].exists()


@pytest.mark.parametrize("content", ["[]", "null", '"string"', "{malformed"])
def test_cli_invalid_control_file_is_structured_error(assets, tmp_path, monkeypatch, capsys, content):
    from asd_tool.__main__ import main
    monkeypatch.setenv("RS_BENCHMARK_ROOT", str(assets.roots["repo"]))
    monkeypatch.setenv("RS_BENCHMARK_DATA_ROOT", str(assets.roots["data"]))
    monkeypatch.setenv("RS_BENCHMARK_OUTPUT_ROOT", str(assets.roots["outputs"]))
    path = tmp_path / "control.json"
    path.write_text(content)
    assert main(["predict", "--input-json", str(path)]) == 1
    response = json.loads(capsys.readouterr().out)
    assert response["status"] == "error"
    assert response["error"]["code"] == "INVALID_INPUT"
