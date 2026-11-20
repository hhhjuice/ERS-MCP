import pytest
from pydantic import ValidationError
from roofmaterial_tool.contracts import RoofMaterialRequest


def test_request_is_strict_and_requires_public_assets():
    request = RoofMaterialRequest(inputs=[{"path": "data/roof.png"}])
    assert request.inputs[0].path == "data/roof.png"
    with pytest.raises(ValidationError):
        RoofMaterialRequest(inputs=[{"path": "data/roof.png"}], model_id="other")
    with pytest.raises(ValidationError):
        RoofMaterialRequest(inputs=[{"path": "/tmp/roof.png"}])
