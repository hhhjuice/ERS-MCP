import pytest
from pydantic import ValidationError
from samroad_tool.contracts import RoadNetworkRequest


def test_request_is_strict_and_model_is_fixed_to_declared_variants():
    request = RoadNetworkRequest(inputs=[{"path": "data/scene.tif"}])
    assert request.model_id == "samroad-road-v1"
    with pytest.raises(ValidationError):
        RoadNetworkRequest(inputs=[{"path": "data/scene.tif"}], dataset="cityscale")
    with pytest.raises(ValidationError):
        RoadNetworkRequest(inputs=[{"path": "data/scene.tif"}], model_id="unknown")
    with pytest.raises(ValidationError):
        RoadNetworkRequest(inputs=[{"path": "/tmp/scene.tif"}])
