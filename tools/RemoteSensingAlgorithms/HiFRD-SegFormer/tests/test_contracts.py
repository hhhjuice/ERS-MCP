import pytest
from pydantic import ValidationError

from hifrd_tool.contracts import HiFRDRequest


def test_request_is_strict_and_requires_one_public_image():
    request = HiFRDRequest(inputs=[{"path": "data/hifrd/sample.tif"}])
    assert request.inputs[0].path == "data/hifrd/sample.tif"
    for valid_path in ("/tmp/a.tif", "hifrd/sample.tif"):
        assert HiFRDRequest(inputs=[{"path": valid_path}]).inputs[0].path == valid_path
    with pytest.raises(ValidationError):
        HiFRDRequest(inputs=[])
    with pytest.raises(ValidationError):
        HiFRDRequest(inputs=[{"path": "data/a.tif"}, {"path": "data/b.tif"}])
    for bad_path in ("repo/a.tif", "data/../a.tif", "~/a.tif"):
        with pytest.raises(ValidationError):
            HiFRDRequest(inputs=[{"path": bad_path}])


def test_read_rgb_rejects_vrt_and_reads_supported_formats(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    rasterio = pytest.importorskip("rasterio")
    import numpy as np
    from PIL import Image
    from hifrd_tool.runtime import read_rgb

    target = tmp_path / "secret.tif"
    rgb = np.full((3, 4, 4), 120, dtype=np.uint8)
    with rasterio.open(target, "w", driver="GTiff", width=4, height=4, count=3, dtype="uint8") as dst:
        dst.write(rgb)
    sample_png = tmp_path / "sample.png"
    Image.fromarray(np.full((4, 4, 3), 64, dtype=np.uint8)).save(sample_png)

    opened_drivers = []
    real_open = rasterio.open

    def spy_open(*args, **kwargs):
        dataset = real_open(*args, **kwargs)
        opened_drivers.append(dataset.driver)
        return dataset

    monkeypatch.setattr(rasterio, "open", spy_open)

    vrt_body = (
        '<VRTDataset rasterXSize="4" rasterYSize="4">'
        + "".join(
            f'<VRTRasterBand dataType="Byte" band="{band}"><SimpleSource>'
            f'<SourceFilename relativeToVRT="0">{target}</SourceFilename>'
            f'<SourceBand>{band}</SourceBand></SimpleSource></VRTRasterBand>'
            for band in (1, 2, 3)
        )
        + "</VRTDataset>"
    )
    for name, content in (
        ("plain.vrt", vrt_body),
        ("padded.vrt", "<!-- " + ("x" * 700) + " -->\n" + vrt_body),
    ):
        vrt = tmp_path / name
        vrt.write_text(content, encoding="utf-8")
        with pytest.raises((ValueError, OSError)):
            read_rgb(vrt)
    assert opened_drivers == []

    image, metadata = read_rgb(target)
    assert image.shape == (4, 4, 3)
    assert metadata["width"] == 4 and metadata["height"] == 4
    assert opened_drivers == ["GTiff"]

    png_image, png_meta = read_rgb(sample_png)
    assert png_image.shape == (4, 4, 3)
    assert png_meta["width"] == 4 and png_meta["height"] == 4
