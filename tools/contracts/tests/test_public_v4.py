"""Public v4 rejects deployment controls and exposes optional public model and runtime metadata."""
import json

import pytest
from pydantic import ValidationError
from rs_tool_contracts.execution import RunFiles, error_info
from rs_tool_contracts.models import (
    AssetInput,
    Envelope,
    ErrorInfo,
    ModelInfo,
    ModelListRequest,
    ModelListResponse,
    ModelListResult,
    PublicModelInfo,
    RuntimeInfo,
    ShipClassificationRequest,
    ShipClassificationResponse,
)
from rs_tool_contracts.paths import AssetPaths


@pytest.mark.parametrize("field", ["device", "output_dir", "preview_limit", "response_format", "batch_size", "model_id"])
def test_deployment_fields_are_not_public_parameters(field):
    assert field not in ShipClassificationRequest.model_json_schema()["properties"]
    with pytest.raises(ValidationError):
        ShipClassificationRequest(inputs=[{"path": "data/image.png"}], **{field: "ignored"})


def test_fixed_model_and_private_configuration_are_not_serialized(monkeypatch):
    monkeypatch.setenv("RS_TOOL_DEVICE", "cpu")
    monkeypatch.setenv("RS_TOOL_PREVIEW_LIMIT", "0")
    request = ShipClassificationRequest(inputs=[{"path": "data/image.png"}])
    assert request.device == "cpu" and request.preview_limit == 0
    assert request.model_id == "p2net-ship-set-b-base-v1"
    assert set(request.model_dump()) == {"inputs", "top_k"}
    assert ModelListRequest.model_json_schema()["properties"] == {}
    response_props = ShipClassificationResponse.model_json_schema()["properties"]
    assert {"model", "runtime"} <= set(response_props)
    assert {"model", "runtime"} <= set(ModelListResponse.model_json_schema()["properties"])
    assert "checkpoint" not in json.dumps(ModelListResult.model_json_schema())


def test_envelope_publishes_optional_model_and_runtime():
    runtime = RuntimeInfo(device_requested="cpu", device_actual="cpu", elapsed_seconds=0.1, model_loads=1)
    model = ModelInfo(
        model_id="m1",
        model_version="1.0",
        label_set_id="ls1",
        label_semantics="semantic",
        num_classes=2,
        checkpoint_sha256="a" * 64,
        checkpoint_asset="repo/RS-Weights/M/model.pt",
    )
    pub_model = PublicModelInfo(
        model_id="m2",
        model_version="1.0",
        checkpoints=[{"role": "network", "path": "repo/RS-Weights/M/net.pt", "sha256": "b" * 64, "size_bytes": 4}],
    )
    ok = Envelope[dict](tool_id="t", run_id="r", model=model, runtime=runtime, result={"ok": True})
    assert ok.schema_version == "4.0" and ok.model == model and ok.runtime == runtime
    ok_pub = Envelope[dict](tool_id="t", run_id="r", model=pub_model, runtime=runtime, result={"ok": True})
    assert ok_pub.model == pub_model
    minimal = Envelope[dict](tool_id="t", run_id="r", result={"ok": True})
    assert minimal.model is None and minimal.runtime is None
    with pytest.raises(ValidationError):
        Envelope[dict](
            tool_id="t",
            run_id="r",
            status="error",
            error=ErrorInfo(code="INVALID_INPUT", message="bad", suggestion="fix"),
            runtime=runtime,
        )
    with pytest.raises(ValidationError):
        Envelope[dict](
            tool_id="t",
            run_id="r",
            status="cancelled",
            error=ErrorInfo(code="CANCELLED", message="cancelled", suggestion="retry"),
            model=model,
        )


def test_public_asset_cannot_read_repository_but_internal_weights_can(tmp_path):
    (tmp_path / "RS-Weights/Method").mkdir(parents=True)
    (tmp_path / "RS-Weights/Method/model.pt").write_bytes(b"fixture")
    with pytest.raises(ValidationError):
        AssetInput(path="repo/RS-Weights/Method/model.pt")
    assert AssetPaths(repo=tmp_path).resolve("repo/RS-Weights/Method/model.pt", must_exist=True).is_file()


def test_run_files_has_no_private_audit_and_missing_model_does_not_reveal_paths(tmp_path):
    assert not hasattr(RunFiles, "audit")
    assets = AssetPaths(repo=tmp_path, data=tmp_path / "data", outputs=tmp_path / "outputs")
    info = error_info(FileNotFoundError(f"Bundled checkpoint is missing: {tmp_path}/RS-Weights/Method/model.pt"), assets)
    assert info.code == "MODEL_ASSET_ERROR"
    assert "repo/" not in info.message and "model.pt" not in info.message
