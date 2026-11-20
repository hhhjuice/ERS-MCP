import pytest
from pydantic import ValidationError

from mstar_tool.contracts import MSTARRequest


def test_request_is_strict_and_requires_public_assets():
    request = MSTARRequest(inputs=[{"path": "data/mstar/chip.jpeg"}])
    assert request.inputs[0].path == "data/mstar/chip.jpeg"
    with pytest.raises(ValidationError):
        MSTARRequest(inputs=[{"path": "data/mstar/chip.jpeg"}], model_id="other")
    with pytest.raises(ValidationError):
        MSTARRequest(inputs=[{"path": "/tmp/chip.jpeg"}])
