"""Run in either geometry method's environment (rasterio is method-local)."""
import warnings

import pytest

rasterio = pytest.importorskip("rasterio")
import numpy as np
from rasterio.errors import NotGeoreferencedWarning

from rs_tool_contracts.imagery import read_rgb


@pytest.mark.parametrize("with_transform", [False, True])
def test_crs_alone_does_not_invent_an_affine_transform(tmp_path, with_transform):
    path = tmp_path / "rgb.tif"
    options = dict(driver="GTiff", width=3, height=3, count=3, dtype="uint8", crs="EPSG:32650")
    if with_transform:
        options["transform"] = rasterio.Affine(2, 0, 500000, 0, -2, 4500000)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        with rasterio.open(path, "w", **options) as destination:
            destination.write(np.ones((3, 3, 3), np.uint8))
    _, metadata = read_rgb(path, "data/rgb.tif", "rgb")
    assert metadata.source_crs == "EPSG:32650"
    assert metadata.georeferenced == with_transform
    assert (metadata.affine is not None) == with_transform
    if with_transform:
        assert metadata.affine == [2, 0, 500000, 0, -2, 4500000]
