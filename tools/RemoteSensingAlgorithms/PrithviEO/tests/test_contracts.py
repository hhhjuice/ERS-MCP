import pytest
from pydantic import ValidationError
from prithvi_tool.contracts import AnomalyMask, PrithviRequest


def test_request_is_strict_and_band_selection_is_exact():
    request = PrithviRequest(inputs=[{"path": "data/scene.tif"}], model_id="prithvi-flood-v2")
    assert request.input_band_indices_zero_based is None
    assert PrithviRequest(inputs=[{"path": "data/scene.tif"}],
                          input_band_indices_zero_based=[0, 1, 2, 3, 4, 5]).model_id == "prithvi-flood-v2"
    for valid_path in ("/tmp/scene.tif", "scene.tif", "data/scene.tif", "outputs/run/scene.tif"):
        assert PrithviRequest(inputs=[{"path": valid_path}]).inputs[0].path == valid_path
    for bad_path in ("repo/scene.tif", "data/../scene.tif", "~/scene.tif", "file:///tmp/scene.tif"):
        with pytest.raises(ValidationError):
            PrithviRequest(inputs=[{"path": bad_path}])
    with pytest.raises(ValidationError):
        PrithviRequest(inputs=[{"path": "data/scene.tif"}], task="train")
    with pytest.raises(ValidationError):
        PrithviRequest(inputs=[{"path": "data/scene.tif"}], model_id="prithvi-open-vocabulary")
    with pytest.raises(ValidationError):
        PrithviRequest(inputs=[{"path": "data/scene.tif"}], input_band_indices_zero_based=[0, 1, 2])
    with pytest.raises(ValidationError):
        PrithviRequest(inputs=[{"path": "data/scene.tif"}], input_band_indices_zero_based=[0, 1, 2, 3, 4, 4])


def test_anomaly_mask_allows_absolute_input_path_but_rejects_absolute_output_assets():
    base = {
        "input_index": 0,
        "object_id": "input-0",
        "path": "/tmp/outside-scene.tif",
        "native_shape": (8, 8),
        "positive_class": "water",
        "negative_class": "not_water",
        "positive_pixels": 10,
        "negative_pixels": 54,
        "invalid_pixels": 0,
        "class_asset": "outputs/r/class.tif",
        "probability_asset": "outputs/r/prob.tif",
        "preview_asset": "outputs/r/preview.png",
        "processing_asset": "outputs/r/proc.json",
    }
    assert AnomalyMask(**base).path == "/tmp/outside-scene.tif"
    for field in ("class_asset", "probability_asset", "preview_asset", "processing_asset"):
        with pytest.raises(ValidationError):
            AnomalyMask(**{**base, field: "/tmp/out.tif"})


def test_read_prithvi_rejects_vrt_before_opening(tmp_path, monkeypatch):
    rasterio = pytest.importorskip("rasterio")
    import numpy as np
    from prithvi_tool.images import read_prithvi

    opened_drivers = []
    real_open = rasterio.open

    def spy_open(*args, **kwargs):
        dataset = real_open(*args, **kwargs)
        opened_drivers.append(dataset.driver)
        return dataset

    monkeypatch.setattr(rasterio, "open", spy_open)

    vrt_body = (
        '<VRTDataset rasterXSize="4" rasterYSize="4">'
        '<VRTRasterBand dataType="Byte" band="1"><SimpleSource>'
        '<SourceFilename>/vsimem/secret.tif</SourceFilename>'
        '</SimpleSource></VRTRasterBand></VRTDataset>'
    )
    for name, content in (
        ("indirect.vrt", vrt_body),
        ("padded.vrt", "<!-- " + ("x" * 700) + " -->\n" + vrt_body),
    ):
        vrt = tmp_path / name
        vrt.write_text(content, encoding="utf-8")
        with pytest.raises(ValueError, match="GeoTIFF"):
            read_prithvi(vrt, str(vrt), "input-0", "prithvi-flood-v2")
    assert opened_drivers == []

    valid_tif = tmp_path / "valid.tif"
    data = np.full((6, 4, 4), 0.25, dtype=np.float32)
    with real_open(valid_tif, "w", driver="GTiff", width=4, height=4, count=6, dtype="float32") as target:
        target.write(data)
    array, valid, metadata = read_prithvi(valid_tif, str(valid_tif), "input-0", "prithvi-flood-v2")
    assert array.shape == (4, 4, 6)
    assert valid.all()
    assert metadata.width == 4 and metadata.height == 4
    assert opened_drivers == ["GTiff"]
