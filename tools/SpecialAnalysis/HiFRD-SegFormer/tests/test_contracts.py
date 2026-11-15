import pytest
from pydantic import ValidationError

from hifrd_tool.contracts import HiFRDRequest


def test_request_is_strict_and_requires_one_public_image():
    request = HiFRDRequest(inputs=[{"path": "data/hifrd/sample.tif"}])
    assert request.inputs[0].path == "data/hifrd/sample.tif"
    with pytest.raises(ValidationError):
        HiFRDRequest(inputs=[])
    with pytest.raises(ValidationError):
        HiFRDRequest(inputs=[{"path": "data/a.tif"}, {"path": "data/b.tif"}])
    with pytest.raises(ValidationError):
        HiFRDRequest(inputs=[{"path": "/tmp/a.tif"}])
