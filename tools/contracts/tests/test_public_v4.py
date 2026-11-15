"""Public v4 rejects deployment controls and never publishes private model evidence."""
import json
from pathlib import Path

import pytest
from pydantic import ValidationError
from rs_tool_contracts.execution import RunFiles, ToolFailure, error_info
from rs_tool_contracts.models import (AssetInput, ShipClassificationRequest, ModelListRequest,
                                     ModelListResponse, ShipClassificationResponse, RuntimeInfo)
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
    assert "runtime" not in ShipClassificationResponse.model_json_schema()["properties"]
    assert "checkpoint" not in json.dumps(ModelListResponse.model_json_schema())


def test_public_asset_cannot_read_repository_but_internal_weights_can(tmp_path):
    (tmp_path / "RS-Weights/Method").mkdir(parents=True)
    (tmp_path / "RS-Weights/Method/model.pt").write_bytes(b"fixture")
    with pytest.raises(ValidationError):
        AssetInput(path="repo/RS-Weights/Method/model.pt")
    assert AssetPaths(repo=tmp_path).resolve("repo/RS-Weights/Method/model.pt", must_exist=True).is_file()


@pytest.mark.parametrize("directory", ["data/private", "outputs/private", "case/private"])
def test_private_audit_cannot_be_inside_agent_readable_roots(tmp_path, monkeypatch, directory):
    assets = AssetPaths(repo=tmp_path, data=tmp_path / "data", outputs=tmp_path / "outputs")
    monkeypatch.setenv("RS_FORWARD_CASE_DIR", str(tmp_path / "case"))
    monkeypatch.setenv("RS_TOOL_AUDIT_ROOT", str(tmp_path / directory))
    run = RunFiles(assets, "method", "run")
    with pytest.raises(ValueError, match="outside"):
        run.audit(runtime=RuntimeInfo(device_requested="cpu", device_actual="cpu", elapsed_seconds=0))
    assert not (tmp_path / directory).exists()


def test_missing_model_and_private_audit_failures_do_not_reveal_paths(tmp_path, monkeypatch):
    assets = AssetPaths(repo=tmp_path, data=tmp_path / "data", outputs=tmp_path / "outputs")
    info = error_info(FileNotFoundError(f"Bundled checkpoint is missing: {tmp_path}/RS-Weights/Method/model.pt"), assets)
    assert info.code == "MODEL_ASSET_ERROR"
    assert "repo/" not in info.message and "model.pt" not in info.message
    audit = tmp_path / "audit"
    audit.write_text("not a directory")
    monkeypatch.setenv("RS_TOOL_AUDIT_ROOT", str(audit))
    run = RunFiles(assets, "method", "run")
    with pytest.raises(ToolFailure) as failure:
        run.audit(runtime={"device": "cpu"})
    assert failure.value.info.code == "CONFIGURATION_ERROR"
    assert str(tmp_path) not in failure.value.info.message
