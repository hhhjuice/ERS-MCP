"""Discovery must expose safe header declarations without loading image pixels."""
from contextlib import contextmanager
import json
from pathlib import Path
import threading
import warnings

import numpy as np
import pytest
import rasterio
from affine import Affine
from rasterio.control import GroundControlPoint
from rasterio.enums import ColorInterp
from rasterio.rpc import RPC

from rs_basic_operations import rasterio_inspect_raster_metadata
from rs_basic_operations.api import execute
from rs_basic_operations import common, metadata_ops
from rs_tool_contracts.paths import AssetPaths, project_root


@pytest.fixture
def prepared(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    return AssetPaths(project_root(), data, tmp_path / "outputs"), data


def raster(data, name="image.tif", *, count=3, driver="GTiff", dtype="uint8", georef=True, nodata=None):
    profile = dict(driver=driver, width=7, height=5, count=count, dtype=dtype)
    if georef:
        profile.update(crs="EPSG:32650", transform=Affine(2, 0, 100, 0, -3, 200))
    if nodata is not None:
        profile["nodata"] = nodata
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", rasterio.errors.NotGeoreferencedWarning)
        with rasterio.open(data / name, "w", **profile) as target:
            target.write(np.zeros((count, 5, 7), dtype=dtype))
    return "data/" + name


def inspect(assets, reference):
    response = rasterio_inspect_raster_metadata({"inputs": [{"path": reference}]}, assets=assets)
    assert response.status == "success", response
    json.dumps(response.model_dump(mode="json"), allow_nan=False)
    return response


class HeaderOnlyProxy:
    def __init__(self, dataset, **overrides):
        object.__setattr__(self, "dataset", dataset)
        object.__setattr__(self, "overrides", overrides)

    def __getattr__(self, name):
        assert name not in {"read", "read_masks", "dataset_mask", "statistics", "stats", "descriptions"}, name
        return self.overrides[name] if name in self.overrides else getattr(self.dataset, name)

    def __setattr__(self, name, value):
        self.overrides[name] = value


def test_rgb_header_only_safe_values_and_processing(prepared, monkeypatch):
    assets, data = prepared
    reference = raster(data, nodata=0)
    with rasterio.open(data / "image.tif", "r+") as target:
        target.scales, target.offsets = (0.1, 0.2, 0.3), (1, 2, 3)
        target.colorinterp = (ColorInterp.red, ColorInterp.green, ColorInterp.blue)
        target.update_tags(source="PRIVATE_SOURCE", sensor="PRIVATE_SOURCE", acquisition_time="PRIVATE_SOURCE")
        target.set_band_description(1, "PRIVATE_SOURCE")
        target.set_band_unit(1, "PRIVATE_SOURCE")
        target.set_band_unit(2, "m")
    original_open = metadata_ops.open_raster_header

    @contextmanager
    def protected_open(*args):
        with original_open(*args) as dataset:
            yield HeaderOnlyProxy(dataset)

    monkeypatch.setattr(metadata_ops, "open_raster_header", protected_open)
    response = inspect(assets, reference)
    result = response.result
    assert (result.width, result.height, result.count) == (7, 5, 3)
    assert [band.dtype for band in result.bands] == ["uint8"] * 3
    assert [band.color_interpretation for band in result.bands] == ["red", "green", "blue"]
    assert [band.scale.value for band in result.bands] == [0.1, 0.2, 0.3]
    assert [band.offset.value for band in result.bands] == [1, 2, 3]
    assert result.bands[0].unit.state == "unsupported"
    assert result.bands[1].unit.value == "m"
    assert result.bands[0].nodata.value == 0 and result.bands[0].mask_flags == ["nodata"]
    assert result.georeference.state == "affine" and result.georeference.crs.epsg == 32650
    assert result.georeference.affine.coefficients == [2, 0, 100, 0, -3, 200]
    assert result.bands[0].wavelength.state == "unsupported"
    for artifact in response.artifacts:
        body = assets.resolve(artifact.path).read_text()
        assert "PRIVATE_SOURCE" not in body and str(data) not in body
    processing = json.loads(assets.resolve(next(a.path for a in response.artifacts if a.role == "processing")).read_text())
    assert processing["read_scope"] == "header_only"
    assert processing["pixel_values_read"] is False and processing["pixel_masks_read"] is False
    assert "no pixel validity evaluated" in processing["mask_policy"]
    assert {item.role for item in response.artifacts} == {"predictions", "processing"}


@pytest.mark.parametrize("driver,name,dtype,count", [("PNG", "image.png", "uint8", 3),
    ("JPEG", "image.jpg", "uint8", 3), ("GTiff", "image.tif", "complex64", 1)])
def test_unreferenced_and_complex_rasters_need_no_pixel_support(prepared, driver, name, dtype, count):
    assets, data = prepared
    result = inspect(assets, raster(data, name, count=count, driver=driver, dtype=dtype, georef=False)).result
    assert result.georeference.state == "missing"
    assert result.georeference.affine.coefficients is None
    assert result.georeference.crs.state == "missing"
    assert result.bands[0].dtype == dtype
    assert result.bands[0].scale.value == 1 and result.bands[0].offset.value == 0
    assert result.coefficient_provenance == "driver_header_or_default"
    assert result.bands[0].nodata.state == "missing"
    assert result.physical_modality_state == "not_inferred" and result.acquisition_time_state == "unsupported"


@pytest.mark.parametrize("values,unit,states,expected_unit", [
    ("{450, 550, 650}", "Nanometers", ["reported"] * 3, "nm"),
    ("{0.45, 0.55, 0.65}", "Micrometers", ["reported"] * 3, "um"),
    ("{450, 550}", "nm", ["invalid"] * 3, "nm"),
    ("{450, nan, -10}", "PRIVATE_SOURCE", ["reported", "invalid", "invalid"], None),
    (None, None, ["missing"] * 3, None),
])
def test_envi_wavelengths_are_numeric_cardinality_checked_and_units_filtered(prepared, values, unit, states, expected_unit):
    assets, data = prepared
    reference = raster(data, "image.dat", driver="ENVI", dtype="float32", georef=False)
    with rasterio.open(data / "image.dat", "r+") as target:
        tags = {"description": "PRIVATE_SOURCE"}
        if values is not None:
            tags["wavelength"] = values
        if unit is not None:
            tags["wavelength_units"] = unit
        target.update_tags(ns="ENVI", **tags)
    response = inspect(assets, reference)
    assert [band.wavelength.state for band in response.result.bands] == states
    assert response.result.wavelength_unit.value == expected_unit
    assert "PRIVATE_SOURCE" not in response.model_dump_json()


def test_nonfinite_headers_and_nodata_are_strict_json(prepared, monkeypatch):
    assets, data = prepared
    reference = raster(data, count=1, dtype="float32", nodata=float("nan"))
    original_open = metadata_ops.open_raster_header

    @contextmanager
    def invalid_coefficients(*args):
        with original_open(*args) as dataset:
            yield HeaderOnlyProxy(dataset, scales=(float("inf"),), offsets=(float("nan"),))

    monkeypatch.setattr(metadata_ops, "open_raster_header", invalid_coefficients)
    band = inspect(assets, reference).result.bands[0]
    assert band.scale.state == band.offset.state == "invalid"
    assert band.nodata.state == "reported" and band.nodata.nonfinite == "nan" and band.nodata.value is None


@pytest.mark.parametrize("color", [
    ColorInterp.pan, ColorInterp.coastal, ColorInterp.rededge, ColorInterp.nir,
    ColorInterp.swir, ColorInterp.mwir, ColorInterp.lwir, ColorInterp.tir, ColorInterp.other_ir,
    ColorInterp.sar_ka, ColorInterp.sar_k, ColorInterp.sar_ku, ColorInterp.sar_x,
    ColorInterp.sar_c, ColorInterp.sar_s, ColorInterp.sar_l, ColorInterp.sar_p,
])
def test_gdal_310_color_interpretations_fall_back_to_unsupported(prepared, monkeypatch, color):
    assets, data = prepared
    reference = raster(data, count=1)
    original_open = metadata_ops.open_raster_header

    @contextmanager
    def declared_color(*args):
        with original_open(*args) as dataset:
            yield HeaderOnlyProxy(dataset, colorinterp=(color,))

    monkeypatch.setattr(metadata_ops, "open_raster_header", declared_color)
    assert inspect(assets, reference).result.bands[0].color_interpretation == "unsupported"


def test_crs_label_without_transform_and_custom_crs_do_not_leak_or_invent_geometry(prepared):
    assets, data = prepared
    reference = raster(data, count=1, georef=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", rasterio.errors.NotGeoreferencedWarning)
        with rasterio.open(data / "image.tif", "r+") as target:
            target.crs = rasterio.crs.CRS.from_epsg(32650)
    geo = inspect(assets, reference).result.georeference
    assert geo.state == "incomplete" and geo.crs.epsg == 32650 and geo.affine.state == "missing"
    custom = rasterio.crs.CRS.from_wkt('LOCAL_CS["PRIVATE_SOURCE",UNIT["metre",1],AXIS["Easting",EAST],AXIS["Northing",NORTH]]')
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", rasterio.errors.NotGeoreferencedWarning)
        with rasterio.open(data / "image.tif", "r+") as target:
            target.crs = custom
            target.transform = Affine(2, 0, 100, 0, -3, 200)
    response = inspect(assets, reference)
    assert response.result.georeference.crs.state == "unsupported"
    assert response.result.georeference.affine.state == "reported"
    assert "PRIVATE_SOURCE" not in response.model_dump_json()


def test_gcp_header_is_reported_but_processing_scope_stays_affine_only(prepared):
    assets, data = prepared
    reference = raster(data, count=1, georef=False)
    with rasterio.open(data / "image.tif", "r+") as target:
        target.gcps = ([GroundControlPoint(row=0, col=0, x=100, y=200),
                        GroundControlPoint(row=5, col=7, x=114, y=185)], rasterio.crs.CRS.from_epsg(32650))
    geo = inspect(assets, reference).result.georeference
    assert geo.state == "gcp" and geo.gcp_count == 2 and geo.gcp_crs.epsg == 32650
    assert geo.affine.state == "missing"
    response = execute("numpy_summarize_valid_pixels", {"inputs": [{"path": reference}]}, assets=assets)
    assert response.status == "error" and "RPC/GCP" in response.error.message


def test_rpc_header_does_not_create_an_affine_grid(prepared):
    assets, data = prepared
    reference = raster(data, count=1, georef=False)
    coefficients = [1.] + [0.] * 19
    rpc = RPC(height_off=0, height_scale=1, lat_off=0, lat_scale=1, long_off=0, long_scale=1,
              line_off=0, line_scale=1, samp_off=0, samp_scale=1,
              line_num_coeff=coefficients, line_den_coeff=coefficients,
              samp_num_coeff=coefficients, samp_den_coeff=coefficients)
    with rasterio.open(data / "image.tif", "r+") as target:
        target.update_tags(ns="RPC", **rpc.to_gdal())
    geo = inspect(assets, reference).result.georeference
    assert geo.state == "rpc" and geo.rpc_state == "reported" and geo.affine.state == "missing"
    with pytest.raises(ValueError, match="RPC/GCP"):
        with common.open_raster(assets, reference):
            pass


@pytest.mark.parametrize("transform", [Affine(0, 0, 0, 0, 0, 0), Affine(float("nan"), 0, 0, 0, 1, 0)])
def test_invalid_georef_is_metadata_and_not_usable_geometry(prepared, monkeypatch, transform):
    assets, data = prepared
    reference = raster(data, count=1)
    original_open = common.open_raster_header

    @contextmanager
    def invalid_grid(*args):
        with original_open(*args) as dataset:
            yield HeaderOnlyProxy(dataset, transform=transform)

    monkeypatch.setattr(common, "open_raster_header", invalid_grid)
    monkeypatch.setattr(metadata_ops, "open_raster_header", invalid_grid)
    geo = inspect(assets, reference).result.georeference
    assert geo.state == geo.affine.state == "invalid" and geo.affine.coefficients is None
    with pytest.raises(ValueError, match="finite and invertible"):
        with common.open_raster(assets, reference):
            pass


@pytest.mark.parametrize("suffix", [".hdr", ".aux.xml", ".msk", ".ovr", ".tfw"])
def test_escaping_sidecars_are_rejected_before_open(prepared, tmp_path, monkeypatch, suffix):
    assets, data = prepared
    reference = raster(data)
    external = tmp_path / "external"
    external.write_bytes(b"private")
    source = data / "image.tif"
    companion = source.with_suffix(suffix) if suffix in {".hdr", ".tfw"} else Path(str(source) + suffix)
    companion.symlink_to(external)

    def must_not_open(*args, **kwargs):
        pytest.fail("Companion confinement must be checked before GDAL opens files")

    monkeypatch.setattr(common.rasterio, "open", must_not_open)
    response = rasterio_inspect_raster_metadata({"inputs": [{"path": reference}]}, assets=assets)
    assert response.status == "error" and response.error.code == "INVALID_INPUT"


def test_indirect_driver_and_invalid_requests_are_rejected(prepared, tmp_path):
    assets, data = prepared
    reference = raster(data)
    (data / "indirect.vrt").write_text('<VRTDataset rasterXSize="7" rasterYSize="5"><VRTRasterBand dataType="Byte" band="1"/></VRTDataset>')
    external = tmp_path / "outside.tif"
    external.write_bytes((data / "image.tif").read_bytes())
    (data / "escape.tif").symlink_to(external)
    ext_resp = rasterio_inspect_raster_metadata({"inputs": [{"path": str(external)}]}, assets=assets)
    assert ext_resp.status == "success"
    assert ext_resp.runtime.device_actual == "cpu" and ext_resp.model is None
    rel_resp = rasterio_inspect_raster_metadata({"inputs": [{"path": "image.tif"}]}, assets=assets)
    assert rel_resp.status == "success"
    invalid = [[], [{"path": reference}] * 2, [{"path": "repo/outside.tif"}], [{"path": "data/../outside.tif"}],
               [{"path": "data/escape.tif"}], [{"path": "data/indirect.vrt"}]]
    for inputs in invalid:
        response = rasterio_inspect_raster_metadata({"inputs": inputs}, assets=assets)
        assert response.status == "error"
    response = rasterio_inspect_raster_metadata({"inputs": [{"path": reference}], "bands": [1]}, assets=assets)
    assert response.status == "error" and response.error.code == "INVALID_INPUT"
    cancel = threading.Event()
    cancel.set()
    response = rasterio_inspect_raster_metadata({"inputs": [{"path": reference}]}, assets=assets, cancel=cancel)
    assert response.status == "cancelled"
