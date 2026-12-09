import pytest
from pydantic import ValidationError
from damagetriage_tool.contracts import BuildingDamageRequest


def test_request_is_strict_and_requires_one_image_and_footprints():
    request = BuildingDamageRequest(inputs=[{"path": "data/post.tif"}], footprints={"path": "data/buildings.geojson"})
    assert request.footprints.path == "data/buildings.geojson"
    for valid_footprints in ("/tmp/buildings.geojson", "buildings.geojson"):
        assert BuildingDamageRequest(
            inputs=[{"path": "/tmp/post.tif"}], footprints={"path": valid_footprints}
        ).footprints.path == valid_footprints
    with pytest.raises(ValidationError):
        BuildingDamageRequest(inputs=[], footprints={"path": "data/buildings.geojson"})
    with pytest.raises(ValidationError):
        BuildingDamageRequest(inputs=[{"path": "data/a.tif"}, {"path": "data/b.tif"}], footprints={"path": "data/buildings.geojson"})
    for bad_footprints in ("repo/buildings.geojson", "data/../buildings.geojson", "~/buildings.geojson"):
        with pytest.raises(ValidationError):
            BuildingDamageRequest(inputs=[{"path": "data/post.tif"}], footprints={"path": bad_footprints})
    with pytest.raises(ValidationError):
        BuildingDamageRequest(inputs=[{"path": "data/post.tif"}], footprints={"path": "data/buildings.geojson"}, pre_event_image={"path": "data/pre.tif"})
