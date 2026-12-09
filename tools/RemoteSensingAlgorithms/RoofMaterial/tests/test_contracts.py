import pytest
from pydantic import ValidationError
from roofmaterial_tool.contracts import RoofMaterialRequest


def test_request_is_strict_and_requires_public_assets():
    request = RoofMaterialRequest(inputs=[{"path": "data/roof.png"}])
    assert request.inputs[0].path == "data/roof.png"
    for valid_path in ("/tmp/roof.png", "roof.png"):
        assert RoofMaterialRequest(inputs=[{"path": valid_path}]).inputs[0].path == valid_path
    with pytest.raises(ValidationError):
        RoofMaterialRequest(inputs=[{"path": "data/roof.png"}], model_id="other")
    for bad_path in ("repo/roof.png", "data/../roof.png", "~/roof.png"):
        with pytest.raises(ValidationError):
            RoofMaterialRequest(inputs=[{"path": bad_path}])
