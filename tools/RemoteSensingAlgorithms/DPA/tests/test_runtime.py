"""Exercise the actual city resize pipeline with a transparent pixel scorer."""
import numpy as np
from PIL import Image
import pytest
import torch

from dpa_tool.runtime import DpaPredictor


class ChannelThresholdScores(torch.nn.Module):
    def forward(self, image):
        scores = torch.full((1, 25, image.shape[2], image.shape[3]), -10.0)
        positive = image[:, 0] > 0.5
        scores[:, 1] = (~positive).float()
        scores[:, 2] = positive.float()
        return scores


@pytest.mark.parametrize("city", ["chengdu", "shanghai"])
def test_three_quarter_nearest_resize_preserves_pixel_class_mapping(city):
    # Pinned Pillow 10.4 nearest selects [0,2,3,4,5,7] (native tie rounding).
    # This was characterized directly with an index ramp, independently of
    # DpaPredictor. Mapping
    # six columns back to eight with torch nearest gives [0,0,1,2,3,3,4,5].
    # Bilinear downsampling would flip the class near source column four.
    image = np.zeros((8, 8, 4), dtype=np.uint8)
    image[:, :, 0] = [0, 51, 255, 0, 120, 255, 0, 204]
    predictor = object.__new__(DpaPredictor)
    predictor.city = city
    predictor.device = torch.device("cpu")
    predictor.mean = torch.zeros(4, 1, 1)
    predictor.std = torch.ones(4, 1, 1)
    predictor.model = ChannelThresholdScores()
    result = predictor.predict(Image.fromarray(image, mode="CMYK"))
    assert result.shape == (8, 8)
    np.testing.assert_array_equal(result, np.tile([0, 0, 1, 0, 0, 0, 1, 1], (8, 1)))
