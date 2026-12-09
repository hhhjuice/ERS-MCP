import json
import io
from pathlib import Path
import zipfile
import warnings

import numpy as np
import pytest
import rasterio
from affine import Affine
from pydantic import ValidationError
from rs_tool_contracts.execution import InputAssetNotFoundError
from rs_tool_contracts.paths import AssetPaths, project_root
from rs_basic_operations.api import execute
from rs_basic_operations.common import load_layer, open_raster
from rs_basic_operations.contracts import Geometry, ResultGeometrySource


def fixture(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    with rasterio.open(data / "image.tif", "w", driver="GTiff", width=4, height=4, count=1,
                       dtype="uint8", crs="EPSG:32650", transform=Affine(1, 0, 100, 0, -1, 200)) as target:
        target.write(np.ones((1, 4, 4), dtype="uint8"))
    return AssetPaths(project_root(), data, tmp_path / "outputs"), data


@pytest.mark.parametrize("suffix", [".tfw", ".aux.xml", ".hdr", ".prj"])
def test_outside_sidecar_symlinks_rejected_before_gdal_open(tmp_path, suffix):
    assets, data = fixture(tmp_path)
    outside = tmp_path / "external"
    outside.write_text("external metadata")
    path = Path(str(data / "image.tif") + suffix) if suffix == ".aux.xml" else (data / "image.tif").with_suffix(suffix)
    path.symlink_to(outside)
    for ref in ("data/image.tif", str(data / "image.tif")):
        with pytest.raises(ValueError, match="escapes"):
            with open_raster(assets, ref):
                pass


def test_repo_sidecar_symlinks_rejected_for_confined_and_external_rasters(tmp_path):
    assets, data = fixture(tmp_path)
    repo_target = project_root() / "README.md"
    (data / "image.hdr").symlink_to(repo_target)
    for ref in ("data/image.tif", str(data / "image.tif")):
        with pytest.raises(ValueError):
            with open_raster(assets, ref):
                pass

    ext_raster = tmp_path / "ext.tif"
    ext_raster.write_bytes((data / "image.tif").read_bytes())
    (tmp_path / "ext.hdr").symlink_to(repo_target)
    with pytest.raises(ValueError, match="repo"):
        with open_raster(assets, str(ext_raster)):
            pass
    resp = execute("rasterio_inspect_raster_metadata", {"inputs": [{"path": str(ext_raster)}]}, assets=assets)
    assert resp.status == "error" and resp.error.code == "INVALID_INPUT"


def test_external_raster_broken_companion_symlink_is_asset_not_found(tmp_path):
    assets, data = fixture(tmp_path)
    ext_raster = tmp_path / "ext.tif"
    ext_raster.write_bytes((data / "image.tif").read_bytes())
    (tmp_path / "ext.hdr").symlink_to(tmp_path / "missing.hdr")
    with pytest.raises(InputAssetNotFoundError):
        with open_raster(assets, str(ext_raster)):
            pass
    resp = execute("rasterio_inspect_raster_metadata", {"inputs": [{"path": str(ext_raster)}]}, assets=assets)
    assert resp.status == "error" and resp.error.code == "ASSET_NOT_FOUND"


def test_external_copied_tiff_with_valid_mask_tag_falls_back_safely(tmp_path):
    assets, _ = fixture(tmp_path)
    produced = execute("rasterio_read_raster_window", {"inputs": [{"path": "data/image.tif"}]}, assets=assets)
    assert produced.status == "success"
    copied = tmp_path / "copied.tif"
    copied.write_bytes(assets.resolve(produced.result.raster.path).read_bytes())
    resp = execute("numpy_summarize_valid_pixels", {"inputs": [{"path": str(copied)}]}, assets=assets)
    assert resp.status == "success", resp.error
    assert resp.result.bands[0].valid_count == 16


def test_incomplete_result_counts_and_wrong_producer_are_rejected(tmp_path):
    assets, data = fixture(tmp_path)
    base = {"status": "success", "schema_version": "4.0", "tool_id": "drnet_detect_oriented_objects",
            "result": {"kind": "oriented_detection", "image": {"path": "data/image.tif"}, "detections": []}}
    for extra in ({}, {"total_count": 1, "returned_count": 1}, {"total_count": -1, "returned_count": -1}):
        value = json.loads(json.dumps(base))
        value["result"].update(extra)
        (data / "predictions.json").write_text(json.dumps(value))
        with pytest.raises(ValueError):
            load_layer(ResultGeometrySource(path="data/predictions.json"), assets)
    base["result"].update(total_count=0, returned_count=0)
    base["tool_id"] = "other_tool"
    (data / "predictions.json").write_text(json.dumps(base))
    with pytest.raises(ValueError, match="producer identity"):
        load_layer(ResultGeometrySource(path="data/predictions.json"), assets)


def test_derived_mask_checksum_tampering_is_rejected(tmp_path):
    assets, data = fixture(tmp_path)
    result = execute("rasterio_read_raster_window", {"inputs": [{"path": "data/image.tif"}]}, assets=assets)
    assert result.status == "success"
    raster = result.result.raster
    mask = assets.resolve(raster.valid_mask.path)
    with rasterio.open(mask, "r+") as target:
        target.write(np.zeros((1, 4, 4), dtype="uint8"))
    failed = execute("numpy_summarize_valid_pixels", {"inputs": [{"path": raster.path}]}, assets=assets)
    assert failed.status == "error" and "checksum" in failed.error.message


@pytest.mark.parametrize("coordinate", ["1", True, float("nan"), float("inf")])
def test_geometry_does_not_coerce_non_numeric_or_nonfinite_coordinates(coordinate):
    with pytest.raises(ValidationError):
        Geometry(type="Point", coordinates=[coordinate, 0])


def test_npz_mask_header_cannot_trigger_unbounded_allocation(tmp_path, monkeypatch):
    assets, data = fixture(tmp_path)
    stream = io.BytesIO()
    np.lib.format.write_array_header_1_0(stream, {"descr": "|u1", "fortran_order": False, "shape": (100000000,)})
    with zipfile.ZipFile(data / "mask.npz", "w") as archive:
        archive.writestr("valid.npy", stream.getvalue())

    def must_not_load(*args, **kwargs):
        raise AssertionError("NPY must be rejected before array allocation")

    monkeypatch.setattr(np, "load", must_not_load)
    monkeypatch.setenv("RS_TOOL_MAX_MEMORY_MB", "1")
    response = execute("numpy_summarize_valid_pixels", {"inputs": [{"path": "data/image.tif"}],
        "mask": {"path": "data/mask.npz", "key": "valid", "reference_path": "data/image.tif"}}, assets=assets)
    assert response.status == "error" and response.error.code == "INVALID_INPUT"
    assert "header" in response.error.message


def test_crs_label_without_affine_stays_pixel_only_across_repeated_calls(tmp_path):
    assets, data = fixture(tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", rasterio.errors.NotGeoreferencedWarning)
        with rasterio.open(data / "no-grid.tif", "w", driver="GTiff", width=4, height=4, count=1,
                           dtype="uint8", crs="EPSG:32650") as target:
            target.write(np.ones((1, 4, 4), dtype="uint8"))
    point = {"kind": "inline", "layer": {"frame": {"reference_path": "data/no-grid.tif"},
        "features": [{"feature_id": "p", "geometry": {"type": "Point", "coordinates": [1, 1]}}]}}
    for _ in range(2):
        window = execute("rasterio_read_raster_window", {"inputs": [{"path": "data/no-grid.tif"}]}, assets=assets)
        assert window.status == "success" and window.result.raster.affine is None
        assert window.result.raster.crs is not None  # Preserve the source label, without inventing its grid.
        measured = execute("shapely_measure_geometries", {"source": point}, assets=assets)
        assert measured.status == "success" and measured.result.length_unit == "px"
        transformed = execute("affine_transform_coordinates", {"source": point,
            "target_frame": {"reference_path": "data/no-grid.tif", "space": "map", "crs": "EPSG:32650"}}, assets=assets)
        assert transformed.status == "error" and transformed.error.code == "INVALID_INPUT"
        derived = execute("numpy_summarize_valid_pixels", {"inputs": [{"path": window.result.raster.path}]}, assets=assets)
        assert derived.status == "success" and derived.result.source.affine is None
