import pytest
from pydantic import ValidationError
from prithvi_tool.contracts import PrithviRequest


def test_request_is_strict_and_band_selection_is_exact():
    request = PrithviRequest(inputs=[{"path": "data/scene.tif"}], model_id="prithvi-flood-v2")
    assert request.input_band_indices_zero_based is None
    assert PrithviRequest(inputs=[{"path": "data/scene.tif"}],
                          input_band_indices_zero_based=[0, 1, 2, 3, 4, 5]).model_id == "prithvi-flood-v2"
    with pytest.raises(ValidationError):
        PrithviRequest(inputs=[{"path": "data/scene.tif"}], task="train")
    with pytest.raises(ValidationError):
        PrithviRequest(inputs=[{"path": "data/scene.tif"}], model_id="prithvi-open-vocabulary")
    with pytest.raises(ValidationError):
        PrithviRequest(inputs=[{"path": "data/scene.tif"}], input_band_indices_zero_based=[0, 1, 2])
    with pytest.raises(ValidationError):
        PrithviRequest(inputs=[{"path": "data/scene.tif"}], input_band_indices_zero_based=[0, 1, 2, 3, 4, 4])
