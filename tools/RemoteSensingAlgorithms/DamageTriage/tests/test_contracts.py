import pytest
from pydantic import ValidationError
from damagetriage_tool.contracts import BuildingDamageRequest


def test_request_is_strict_and_requires_one_image_and_footprints():
    request = BuildingDamageRequest(inputs=[{"path": "data/post.tif"}], footprints={"path": "data/buildings.geojson"})
    assert request.footprints.path == "data/buildings.geojson"
    with pytest.raises(ValidationError):
        BuildingDamageRequest(inputs=[], footprints={"path": "data/buildings.geojson"})
    with pytest.raises(ValidationError):
        BuildingDamageRequest(inputs=[{"path": "data/a.tif"}, {"path": "data/b.tif"}], footprints={"path": "data/buildings.geojson"})
    with pytest.raises(ValidationError):
        BuildingDamageRequest(inputs=[{"path": "data/post.tif"}], footprints={"path": "/tmp/buildings.geojson"})
    with pytest.raises(ValidationError):
        BuildingDamageRequest(inputs=[{"path": "data/post.tif"}], footprints={"path": "data/buildings.geojson"}, pre_event_image={"path": "data/pre.tif"})
