"""Public v4 rejects deployment controls and supports local paths and public model/runtime metadata."""
import json

import pytest
from pydantic import ValidationError
from rs_tool_contracts.execution import InputAssetNotFoundError, RunFiles, error_info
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
    validate_input_path,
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


@pytest.mark.parametrize("valid_path", [
    "/tmp/a.png",
    "/var/data/scene with spaces.tif",
    "data/image.png",
    "outputs/run/image.png",
    "incoming/ship.png",
    "scene.tif",
])
def test_input_path_accepts_local_absolute_and_data_relative(valid_path):
    assert validate_input_path(valid_path) == valid_path
    assert AssetInput(path=valid_path).path == valid_path


@pytest.mark.parametrize("invalid_path", [
    "",
    "\x00",
    "a\\b.png",
    "file:///tmp/a.png",
    "s3://bucket/a.tif",
    "C:image.png",
    "C:\\image.png",
    "~",
    "~/a.png",
    "/",
    "//tmp/a.png",
    "/tmp/a/",
    "/tmp/../etc/passwd",
    "/tmp/./a.png",
    "data/../escape",
    "data/a/../../escape",
    "data//a.png",
    "repo/RS-Weights/Method/model.pt",
])
def test_input_path_rejects_traversal_schemes_and_repo_internals(invalid_path):
    with pytest.raises(ValidationError):
        AssetInput(path=invalid_path)


def test_public_asset_cannot_read_repository_but_internal_weights_can(tmp_path):
    (tmp_path / "RS-Weights/Method").mkdir(parents=True)
    (tmp_path / "RS-Weights/Method/model.pt").write_bytes(b"fixture")
    with pytest.raises(ValidationError):
        AssetInput(path="repo/RS-Weights/Method/model.pt")
    assert AssetPaths(repo=tmp_path).resolve("repo/RS-Weights/Method/model.pt", must_exist=True).is_file()


def test_resolve_input_supports_absolute_and_confined_relative_paths(tmp_path):
    repo, data, outputs, external = tmp_path / "repo", tmp_path / "data", tmp_path / "outputs", tmp_path / "external"
    for directory in (repo, data, outputs, external):
        directory.mkdir()
    (repo / "RS-Weights/ASD").mkdir(parents=True)
    (repo / "RS-Weights/ASD/manifest.json").write_text("{}")
    (repo / "secret.toml").write_text("secret = 1")
    (data / "sub").mkdir()
    (data / "sub/in.tif").write_bytes(b"d")
    (outputs / "out.tif").write_bytes(b"o")
    ext_file = external / "scene.tif"
    ext_file.write_bytes(b"e")
    (data / "escape").symlink_to(external, target_is_directory=True)
    (data / "escape.tif").symlink_to(ext_file)
    (outputs / "escape_out.tif").symlink_to(data / "sub/in.tif")
    (external / "leak.json").symlink_to(repo / "secret.toml")
    assets = AssetPaths(repo=repo, data=data, outputs=outputs)

    assert assets.resolve_input(str(ext_file), must_exist=True) == ext_file.resolve()
    assert assets.resolve_input("sub/in.tif", must_exist=True) == (data / "sub/in.tif").resolve()
    assert assets.resolve_input("data/sub/in.tif", must_exist=True) == (data / "sub/in.tif").resolve()
    assert assets.resolve_input("outputs/out.tif", must_exist=True) == (outputs / "out.tif").resolve()

    with pytest.raises(InputAssetNotFoundError):
        assets.resolve_input(str(external / "missing.tif"), must_exist=True)
    with pytest.raises(ValueError, match="escapes"):
        assets.resolve_input("escape/scene.tif", must_exist=True)
    with pytest.raises(ValueError, match="escapes"):
        assets.resolve_input("data/escape/scene.tif", must_exist=True)
    with pytest.raises(ValueError, match="escapes"):
        assets.resolve_input(str(data / "escape.tif"), must_exist=True)
    with pytest.raises(ValueError, match="escapes"):
        assets.resolve_input(str(data / "escape/scene.tif"), must_exist=True)
    with pytest.raises(ValueError, match="escapes"):
        assets.resolve_input(str(outputs / "escape_out.tif"), must_exist=True)

    for repo_ref in (
        str(repo / "RS-Weights/ASD/manifest.json"),
        str(repo / "RS-Weights/ASD/missing.json"),
        str(external / "leak.json"),
    ):
        with pytest.raises(ValueError, match="repo"):
            assets.resolve_input(repo_ref, must_exist=True)
        with pytest.raises(ValueError, match="repo"):
            assets.resolve_input(repo_ref, must_exist=False)


def test_default_repo_layout_allows_data_outputs_and_blocks_repo_internals(tmp_path):
    repo = tmp_path / "repo"
    data = repo / "RS-Data/data"
    outputs = repo / "RS-Data/outputs"
    (repo / "RS-Weights/ASD").mkdir(parents=True)
    (repo / "RS-Weights/ASD/manifest.json").write_text("{}")
    (repo / "README.md").write_text("docs")
    data.mkdir(parents=True)
    outputs.mkdir(parents=True)
    (data / "scene.tif").write_bytes(b"d")
    (outputs / "run.tif").write_bytes(b"o")
    assets = AssetPaths(repo=repo, data=data, outputs=outputs)

    assert assets.resolve_input(str(data / "scene.tif"), must_exist=True) == (data / "scene.tif").resolve()
    assert assets.resolve_input(str(outputs / "run.tif"), must_exist=True) == (outputs / "run.tif").resolve()
    for internal in (str(repo / "README.md"), str(repo / "RS-Weights/ASD/manifest.json")):
        with pytest.raises(ValueError, match="repo"):
            assets.resolve_input(internal, must_exist=True)


def test_confined_input_policy_blocks_all_absolute_paths_and_honors_env(tmp_path, monkeypatch):
    repo, data, outputs, external = tmp_path / "repo", tmp_path / "data", tmp_path / "outputs", tmp_path / "external"
    for directory in (repo, data, outputs, external):
        directory.mkdir()
    (data / "sub").mkdir()
    (data / "sub/in.tif").write_bytes(b"d")
    (outputs / "out.tif").write_bytes(b"o")
    ext_file = external / "scene.tif"
    ext_file.write_bytes(b"e")

    confined = AssetPaths(repo=repo, data=data, outputs=outputs, allow_absolute_inputs=False)
    for blocked in (str(ext_file), str(data / "sub/in.tif"), str(outputs / "out.tif")):
        with pytest.raises(ValueError, match="confined"):
            confined.resolve_input(blocked, must_exist=True)
    assert confined.resolve_input("data/sub/in.tif", must_exist=True) == (data / "sub/in.tif").resolve()
    assert confined.resolve_input("sub/in.tif", must_exist=True) == (data / "sub/in.tif").resolve()
    assert confined.resolve_input("outputs/out.tif", must_exist=True) == (outputs / "out.tif").resolve()

    monkeypatch.setenv("ERS_ROOT", str(repo))
    monkeypatch.setenv("ERS_DATA_ROOT", str(data))
    monkeypatch.setenv("ERS_OUTPUT_ROOT", str(outputs))
    monkeypatch.delenv("ERS_INPUT_POLICY", raising=False)
    assert AssetPaths.from_environment().allow_absolute_inputs is True
    monkeypatch.setenv("ERS_INPUT_POLICY", "local_absolute")
    assert AssetPaths.from_environment().allow_absolute_inputs is True
    monkeypatch.setenv("ERS_INPUT_POLICY", "confined")
    assert AssetPaths.from_environment().allow_absolute_inputs is False
    monkeypatch.setenv("ERS_INPUT_POLICY", "strict")
    with pytest.raises(ValueError, match="ERS_INPUT_POLICY"):
        AssetPaths.from_environment()


def test_run_files_has_no_private_audit_and_missing_model_vs_user_repo_input(tmp_path):
    assert not hasattr(RunFiles, "audit")
    assets = AssetPaths(repo=tmp_path / "repo", data=tmp_path / "data", outputs=tmp_path / "outputs")
    info = error_info(FileNotFoundError(f"Bundled checkpoint is missing: {tmp_path}/repo/RS-Weights/Method/model.pt"), assets)
    assert info.code == "MODEL_ASSET_ERROR"
    assert "repo/" not in info.message and "model.pt" not in info.message

    for deployment_err in (
        ValueError("Checkpoint size/SHA-256 mismatch: /tmp/m.pt"),
        RuntimeError("Public label table SHA-256 mismatch"),
        RuntimeError("Unexpected checkpoint state dictionary size"),
    ):
        assert error_info(deployment_err, assets).code == "MODEL_ASSET_ERROR"

    with pytest.raises(InputAssetNotFoundError) as missing_exc:
        assets.resolve_input("/tmp/checkpoint_dir/missing.tif", must_exist=True)
    assert error_info(missing_exc.value, assets).code == "ASSET_NOT_FOUND"

    with pytest.raises(InputAssetNotFoundError) as spaced_missing_exc:
        assets.resolve_input("/tmp/my checkpoint dir/missing.tif", must_exist=True)
    assert error_info(spaced_missing_exc.value, assets).code == "ASSET_NOT_FOUND"
    assert error_info(InputAssetNotFoundError("checkpoint missing"), assets).code == "ASSET_NOT_FOUND"

    for raw_missing in (
        "Input asset does not exist: /tmp/checkpoint_dir/missing.tif",
        "Input asset does not exist: /tmp/my checkpoint dir/missing.tif",
        "Input asset does not exist: /tmp/sha-256/missing.tif",
        "Input asset does not exist: /tmp/my sha-256 dir/missing.tif",
        "Input asset does not exist: /tmp/my_repo/missing.tif",
    ):
        user_missing = error_info(FileNotFoundError(raw_missing), assets)
        assert user_missing.code == "ASSET_NOT_FOUND", raw_missing

    for raw_corrupt in (
        "'/tmp/my checkpoint dir/corrupt.tif' not recognized",
        "Cannot open /tmp/my checkpoint dir/corrupt.tif: invalid format",
        "Cannot open /tmp/my sha-256 dir/corrupt.tif: invalid format",
        "Cannot open /tmp/dir/my checkpoint.tif: invalid format",
        "Cannot open data/my checkpoint dir/corrupt.tif: invalid format",
    ):
        user_corrupt = error_info(OSError(raw_corrupt), assets)
        assert user_corrupt.code == "INVALID_INPUT", raw_corrupt

    for deployment_err in (
        FileNotFoundError("Repository asset does not exist: repo/RS-Weights/Method/model.pt"),
        OSError("Cannot open /tmp/m.pt: checkpoint state dict invalid"),
        RuntimeError("Failed to load /tmp/m.pt because checkpoint differs from /tmp/b.pt"),
    ):
        assert error_info(deployment_err, assets).code == "MODEL_ASSET_ERROR", deployment_err


def test_operation_execute_honors_allow_absolute_inputs(tmp_path, monkeypatch):
    from typing import Literal
    from pydantic import BaseModel
    from rs_tool_contracts.protocol import Operation

    class PathRequest(BaseModel):
        path: str

    class PathResult(BaseModel):
        resolved: str

    class PathResponse(Envelope[PathResult]):
        tool_id: Literal["probe"] = "probe"

    op = Operation(
        "probe",
        "Probe",
        "Test operation",
        PathRequest,
        PathResponse,
        lambda req, assets, run_id, cancel: PathResponse(
            run_id=run_id, result=PathResult(resolved=str(assets.resolve_input(req.path, must_exist=True)))
        ),
    )
    repo, data, outputs, external = tmp_path / "repo", tmp_path / "data", tmp_path / "outputs", tmp_path / "external"
    for directory in (repo, data, outputs, external):
        directory.mkdir()
    inside = data / "in.tif"
    outside = external / "out.tif"
    inside.write_bytes(b"in")
    outside.write_bytes(b"out")

    monkeypatch.setenv("ERS_ROOT", str(repo))
    monkeypatch.setenv("ERS_DATA_ROOT", str(data))
    monkeypatch.setenv("ERS_OUTPUT_ROOT", str(outputs))
    monkeypatch.delenv("ERS_INPUT_POLICY", raising=False)

    rejected = op.execute({"path": str(outside)}, allow_absolute_inputs=False)
    assert rejected.status == "error" and rejected.error.code == "INVALID_INPUT"

    accepted = op.execute({"path": "in.tif"}, allow_absolute_inputs=False)
    assert accepted.status == "success" and accepted.result.resolved == str(inside.resolve())

    monkeypatch.setenv("ERS_CONFIG", str(tmp_path / "missing.toml"))
    broken = op.execute({"path": "in.tif"}, allow_absolute_inputs=False)
    assert broken.status == "error" and broken.error.code == "CONFIGURATION_ERROR"
