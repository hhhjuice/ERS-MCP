import pytest
from pydantic import ValidationError

from tornadonet_tool.contracts import TornadoRequest


def test_request_is_strict_and_requires_public_assets():
    request = TornadoRequest(inputs=[{"path": "data/tornadonet/image.jpg"}])
    assert request.score_threshold == 0.25
    with pytest.raises(ValidationError):
        TornadoRequest(inputs=[{"path": "data/tornadonet/image.jpg"}], device="cuda")
    with pytest.raises(ValidationError):
        TornadoRequest(inputs=[{"path": "/tmp/image.jpg"}])
    with pytest.raises(ValidationError):
        TornadoRequest(inputs=[{"path": "data/tornadonet/image.jpg"}], score_threshold=2)
