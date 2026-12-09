import hashlib
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from rs_tool_contracts.execution import RunFiles, ToolFailure, digest
from rs_tool_contracts.geometry import (
    BuildingPolygonRequest, BuildingPolygonResponse, BuildingPolygonResult,
    GeometryImage, PolygonInstance, PolygonQuality, RoofStructureRequest,
    RoofStructureResponse,
)
from rs_tool_contracts.method_runtime import model_descriptor, verify_weights
from rs_tool_contracts.paths import AssetPaths


@pytest.mark.parametrize("request_type,payload", [
    (BuildingPolygonRequest, {"inputs": []}),
    (BuildingPolygonRequest, {"images": ["data/a.png"]}),
    (BuildingPolygonRequest, {"inputs": [{"path": "data/a.png"}], "batch_size": 1}),
    (BuildingPolygonRequest, {"inputs": [{"path": "repo/a.png"}]}),
    (BuildingPolygonRequest, {"inputs": [{"path": "~/a.png"}]}),
    (BuildingPolygonRequest, {"inputs": [{"path": "file:///tmp/a.png"}]}),
    (BuildingPolygonRequest, {"inputs": [{"path": "data/../a.png"}]}),
    (BuildingPolygonRequest, {"inputs": [{"path": "data/a.png"}], "dataset": "source"}),
    (RoofStructureRequest, {"inputs": [{"path": "data/a.png"}], "batch_size": -1}),
    (RoofStructureRequest, {"inputs": [{"path": "data/a.png"}], "batch_size": True}),
    (RoofStructureRequest, {"inputs": [{"path": "data/a.png"}], "device": "cuda"}),
])
def test_rejects_invalid_requests(request_type, payload):
    with pytest.raises(ValidationError):
        request_type.model_validate(payload)


@pytest.mark.parametrize("path", ["/tmp/a.png", "incoming/a.png", "data/a.png", "outputs/run/a.png"])
def test_accepts_local_absolute_and_data_relative_requests(path):
    request = BuildingPolygonRequest.model_validate({"inputs": [{"path": path}]})
    assert request.inputs[0].path == path


def full_response():
    image = GeometryImage(path="data/a.png", object_id="roof", width=10, height=10,
                          valid_pixels=100, observation_status="observed", result_count=2)
    ring = [(0.5, 0.5), (5.5, 0.5), (5.5, 5.5), (0.5, 0.5)]
    instances = [PolygonInstance(instance_id=f"instance-{index}", input_index=0,
                                object_id="roof", path=image.path, polygon_pixels=ring,
                                quality_flags=PolygonQuality(closed=True, self_intersects=False,
                                                             touches_boundary=False))
                 for index in range(2)]
    return BuildingPolygonResponse(run_id="test", result=BuildingPolygonResult(
        images=[image], instances=instances, total_count=2, returned_count=2))


@pytest.mark.parametrize("limit", [0, 1, 100])
def test_geometry_preview_keeps_complete_artifacts_and_image_counts(tmp_path, limit):
    assets = AssetPaths(repo=tmp_path, data=tmp_path / "data", outputs=tmp_path / "out")
    files = RunFiles(assets, "polyworld", "test")
    response = files.complete(full_response(), "instances", limit)
    public = response.model_dump(mode="json")
    BuildingPolygonResponse.model_validate(public)
    assert response.result.returned_count == min(2, limit)
    assert response.result.images[0].result_count == 2
    complete = BuildingPolygonResponse.model_validate_json((files.path / "predictions.json").read_text())
    assert len(complete.result.instances) == 2
    assert json.loads((files.path / "summary.json").read_text()) == public
    assert json.loads((files.path / "status.json").read_text())["status"] == "success"
    assert response.artifacts[0].sha256 == digest(files.path / "predictions.json")


def test_counts_and_references_are_checked():
    body = full_response().model_dump(mode="json")
    body["result"]["instances"][0]["input_index"] = 2
    with pytest.raises(ValidationError, match="unknown input"):
        BuildingPolygonResponse.model_validate(body)
    body = full_response().model_dump(mode="json")
    body["result"]["total_count"] = 3
    with pytest.raises(ValidationError, match="sum to total_count"):
        BuildingPolygonResponse.model_validate(body)


def test_unobservable_is_distinct_from_observed_empty():
    image = GeometryImage(path="data/a.png", object_id="a", width=2, height=2,
                          valid_pixels=0, observation_status="unobservable")
    assert image.result_count == 0
    with pytest.raises(ValidationError):
        GeometryImage(**{**image.model_dump(), "observation_status": "observed"})


@pytest.mark.parametrize("response", [BuildingPolygonResponse, RoofStructureResponse])
def test_new_public_schemas_contain_no_source_or_task_mapping(response):
    text = json.dumps(response.model_json_schema())
    for forbidden in ("training_source", "source_dataset", "task_ids", "element_ids", "CrowdAI", "RoofMapSet"):
        assert forbidden not in text


def test_weights_require_a_verified_in_directory_deployment(tmp_path):
    weights = tmp_path / "RS-Weights/tool"
    weights.mkdir(parents=True)
    content = b"model-deployment-fixture"
    (weights / "model.pt").write_bytes(content)
    manifest = {"components": [{"role": "network", "file": "model.pt", "size_bytes": len(content),
                                 "sha256": hashlib.sha256(content).hexdigest()}]}
    (weights / "manifest.json").write_text(json.dumps(manifest))
    assert verify_weights("tool", repo=tmp_path)["network"] == weights / "model.pt"
    info = model_descriptor("tool", AssetPaths(repo=tmp_path), "network-v1", "1")
    assert info.checkpoints[0].path == "repo/RS-Weights/tool/model.pt"
    (weights / "model.pt").write_bytes(b"changed")
    with pytest.raises(ToolFailure) as failure:
        verify_weights("tool", repo=tmp_path)
    assert failure.value.info.code == "MODEL_ASSET_ERROR"
    manifest["components"][0]["file"] = "../escape.pt"
    (weights / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ToolFailure):
        verify_weights("tool", repo=tmp_path)
