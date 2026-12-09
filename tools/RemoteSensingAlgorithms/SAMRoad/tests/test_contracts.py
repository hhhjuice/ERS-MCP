import pytest
from pydantic import ValidationError
from samroad_tool.contracts import RoadNetwork, RoadNetworkRequest


def test_request_is_strict_and_model_is_fixed_to_declared_variants():
    request = RoadNetworkRequest(inputs=[{"path": "data/scene.tif"}])
    assert request.model_id == "samroad-road-v1"
    for valid_path in ("/tmp/scene.tif", "scene.tif"):
        assert RoadNetworkRequest(inputs=[{"path": valid_path}]).inputs[0].path == valid_path
    with pytest.raises(ValidationError):
        RoadNetworkRequest(inputs=[{"path": "data/scene.tif"}], dataset="cityscale")
    with pytest.raises(ValidationError):
        RoadNetworkRequest(inputs=[{"path": "data/scene.tif"}], model_id="unknown")
    for bad_path in ("repo/scene.tif", "data/../scene.tif", "~/scene.tif"):
        with pytest.raises(ValidationError):
            RoadNetworkRequest(inputs=[{"path": bad_path}])


def test_road_network_allows_absolute_input_path_but_rejects_absolute_output_assets():
    base = {
        "input_index": 0,
        "object_id": "input-0",
        "path": "/tmp/outside-scene.tif",
        "native_shape": (64, 64),
        "node_count": 0,
        "edge_count": 0,
        "nodes": [],
        "edges": [],
        "graph_asset": "outputs/r/graph.json",
        "geojson_asset": "outputs/r/roads.geojson",
        "preview_asset": "outputs/r/preview.png",
        "processing_asset": "outputs/r/proc.json",
    }
    assert RoadNetwork(**base).path == "/tmp/outside-scene.tif"
    for field in ("graph_asset", "geojson_asset", "preview_asset", "processing_asset"):
        with pytest.raises(ValidationError):
            RoadNetwork(**{**base, field: "/tmp/out.json"})
