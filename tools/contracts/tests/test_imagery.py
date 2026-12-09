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


def test_read_rgb_rejects_vrt_without_opening_indirect_sources(tmp_path):
    target = tmp_path / "secret.tif"
    with rasterio.open(target, "w", driver="GTiff", width=3, height=3, count=3, dtype="uint8") as dst:
        dst.write(np.ones((3, 3, 3), np.uint8))
    vrt = tmp_path / "indirect.vrt"
    vrt.write_text(
        '<VRTDataset rasterXSize="3" rasterYSize="3">'
        '<VRTRasterBand dataType="Byte" band="1"><SimpleSource>'
        f'<SourceFilename relativeToVRT="0">{target}</SourceFilename>'
        '</SimpleSource></VRTRasterBand>'
        '<VRTRasterBand dataType="Byte" band="2"><SimpleSource>'
        f'<SourceFilename relativeToVRT="0">{target}</SourceFilename>'
        '</SimpleSource></VRTRasterBand>'
        '<VRTRasterBand dataType="Byte" band="3"><SimpleSource>'
        f'<SourceFilename relativeToVRT="0">{target}</SourceFilename>'
        '</SimpleSource></VRTRasterBand>'
        '</VRTDataset>',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Supported RGB input containers"):
        read_rgb(vrt, str(vrt), "vrt")
