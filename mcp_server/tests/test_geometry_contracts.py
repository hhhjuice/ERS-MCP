"""Public geometry invariants that protect result consumers and benchmark isolation."""
import pytest
from pydantic import ValidationError

from rs_tool_contracts.geometry import (
    BuildingPolygonRequest, BuildingPolygonResponse, BuildingPolygonResult, GeometryImage,
    PolygonInstance, PublicModelInfo, RoofStructureRequest, RoofStructureResponse, RoofStructureResult,
)
from rs_tool_contracts.models import PublicModelInfo as ModelsPublicModelInfo, RuntimeInfo


@pytest.mark.parametrize("request_type", [BuildingPolygonRequest, RoofStructureRequest])
@pytest.mark.parametrize("extra", [
    {"images": ["data/a.png"]}, {"dataset": "private"}, {"device": "cuda"},
    {"preview_limit": True}, {"preview_limit": 101}, {"output_dir": "repo/overwrite"},
])
def test_geometry_rejects_legacy_untyped_or_private_parameters(request_type, extra):
    with pytest.raises(ValidationError):
        request_type.model_validate({"inputs": [{"path": "data/a.png"}], **extra})


def test_single_image_policy_and_roof_positive_batches():
    with pytest.raises(ValidationError):
        BuildingPolygonRequest(inputs=[{"path": "data/a.png"}], batch_size=1)
    assert RoofStructureRequest(inputs=[{"path": "data/a.png"}]).batch_size == 4
    for value in (0, -1, True, 1.5):
        with pytest.raises(ValidationError):
            RoofStructureRequest(inputs=[{"path": "data/a.png"}], batch_size=value)


def image(**changes):
    return dict(path="data/a.png", object_id="a", width=512, height=512, valid_pixels=512 * 512,
                observation_status="observed", result_count=0, **changes)


def test_zero_observation_is_not_zero_detection():
    observed = GeometryImage(**image())
    unknown = GeometryImage(**{**image(), "valid_pixels": 0, "observation_status": "unobservable"})
    for metadata in (observed, unknown):
        result = BuildingPolygonResult(images=[metadata], total_count=0, returned_count=0, instances=[])
        assert result.images[0].observation_status == metadata.observation_status
    with pytest.raises(ValidationError):
        GeometryImage(**{**image(), "observation_status": "unobservable"})


def test_full_image_count_survives_empty_preview():
    result = RoofStructureResult(images=[{**image(), "result_count": 3}], total_count=3,
                                 returned_count=0, preview_truncated=True, lines=[])
    assert result.images[0].result_count == 3
    with pytest.raises(ValidationError):
        RoofStructureResult(**{**result.model_dump(), "preview_truncated": False})
    with pytest.raises(ValidationError):
        RoofStructureResult(**{**result.model_dump(), "total_count": 2})


def test_polygon_closed_finite_and_linked_to_its_image():
    row = dict(instance_id="a:0", input_index=0, object_id="a", path="data/a.png",
               polygon_pixels=[(0, 0), (2, 0), (0, 2), (0, 0)],
               quality_flags={"closed": True, "self_intersects": False, "touches_boundary": True})
    instance = PolygonInstance(**row)
    BuildingPolygonResult(images=[{**image(), "result_count": 1}], total_count=1,
                          returned_count=1, instances=[instance])
    for change in ({"object_id": "different"}, {"path": "data/b.png"}, {"input_index": 1}):
        with pytest.raises(ValidationError):
            BuildingPolygonResult(images=[{**image(), "result_count": 1}], total_count=1,
                                  returned_count=1, instances=[{**row, **change}])
    for ring in ([(0, 0), (2, 0), (0, 2), (1, 1)], [(0, 0), (float("nan"), 0), (0, 2), (0, 0)]):
        with pytest.raises(ValidationError):
            PolygonInstance(**{**row, "polygon_pixels": ring})


def test_public_model_requires_hashed_logical_components_and_no_source():
    value = dict(model_id="model-v1", model_version="1.0", checkpoints=[{
        "role": "network", "path": "repo/RS-Weights/Method/network.pt", "sha256": "a" * 64,
        "size_bytes": 1}])
    PublicModelInfo(**value)
    for change in ({"training_source": "private"}, {"dataset": "private"}):
        with pytest.raises(ValidationError):
            PublicModelInfo(**{**value, **change})
    for change in ({"path": "/file/secret.pt"}, {"sha256": "bad"}, {"size_bytes": 0}):
        with pytest.raises(ValidationError):
            PublicModelInfo(**{**value, "checkpoints": [{**value["checkpoints"][0], **change}]})
    assert PublicModelInfo is ModelsPublicModelInfo
    runtime = RuntimeInfo(device_requested="cpu", device_actual="cpu", elapsed_seconds=0.01)
    poly_resp = BuildingPolygonResponse(
        run_id="r", model=PublicModelInfo(**value), runtime=runtime,
        result=BuildingPolygonResult(images=[GeometryImage(**image())], total_count=0, returned_count=0, instances=[]),
    )
    assert poly_resp.model is not None and poly_resp.runtime == runtime
    roof_resp = RoofStructureResponse(
        run_id="r", model=PublicModelInfo(**value), runtime=runtime,
        result=RoofStructureResult(images=[GeometryImage(**image())], total_count=0, returned_count=0, lines=[]),
    )
    assert roof_resp.model is not None and roof_resp.runtime == runtime
