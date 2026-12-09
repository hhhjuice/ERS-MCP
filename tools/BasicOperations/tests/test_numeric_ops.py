from unittest.mock import patch
"""Known-answer tests for valid-domain numerics and discrete geometry conversion."""
import json
from pathlib import Path
import threading

import numpy as np
import pytest
import rasterio
from affine import Affine
from rs_tool_contracts.paths import AssetPaths

from rs_basic_operations.numeric_ops import OPERATIONS


@pytest.fixture
def assets(tmp_path):
    data = tmp_path / "data"
    outputs = tmp_path / "outputs"
    data.mkdir()
    outputs.mkdir()
    return AssetPaths(repo=Path(__file__).resolve().parents[3], data=data, outputs=outputs)


def write_raster(assets, values, *, name="source.tif", valid=None, transform=None, crs=None, scales=None, offsets=None):
    values = np.asarray(values)
    if values.ndim == 2:
        values = values[None]
    path = assets.resolve(f"data/{name}")
    profile = dict(driver="GTiff", height=values.shape[1], width=values.shape[2], count=values.shape[0],
                   dtype=values.dtype, transform=transform or Affine.identity())
    if crs:
        profile["crs"] = crs
    with rasterio.open(path, "w", **profile) as target:
        target.write(values)
        if valid is not None:
            target.write_mask(np.asarray(valid, dtype="uint8") * 255)
        if scales is not None:
            target.scales = scales
        if offsets is not None:
            target.offsets = offsets
    return f"data/{name}"


def call(assets, tool_id, *, cancel=None, **arguments):
    operation = next(operation for operation in OPERATIONS if operation.name == tool_id)
    return operation.execute(arguments, assets=assets, cancel=cancel)


def stats(assets, path, **arguments):
    return call(assets, "numpy_summarize_valid_pixels", inputs=[{"path": path}], **arguments)


def threshold(assets, path, **arguments):
    return call(assets, "scipy_process_threshold_mask", inputs=[{"path": path}], **arguments)


def conversion(assets, path, **arguments):
    return call(assets, "rasterio_convert_raster_vector", inputs=[{"path": path}], **arguments)


def values_of(assets, info):
    with rasterio.open(assets.resolve(info.path)) as source:
        return source.read(1), source.read_masks(1) > 0


def assert_success(response):
    assert response.status == "success", response.model_dump(mode="json")
    assert response.tool_version == "4.0.0"
    assert response.runtime is not None and response.runtime.device_actual == "cpu"
    assert response.model is None


def test_statistics_combines_native_finite_and_external_npz_validity(assets):
    path = write_raster(assets, [[0.0, 1.0, 2.0], [3.0, np.nan, np.inf]])
    external = np.array([[True, True, False], [True, True, True]])
    np.savez(assets.resolve("data/quality.npz"), valid_native=external)
    response = stats(assets, path, quantiles=[0.0, 0.5, 1.0], histogram_bins=3,
                     mask={"path": "data/quality.npz", "key": "valid_native", "reference_path": path})
    assert_success(response)
    band = response.result.bands[0]
    assert (band.total_count, band.valid_count, band.valid_fraction) == (6, 3, 0.5)
    assert (band.minimum, band.maximum) == (0, 3)
    assert band.mean == pytest.approx(4 / 3)
    assert band.standard_deviation == pytest.approx(np.std([0, 1, 3]))
    assert band.quantile_values == pytest.approx([0, 1, 3])
    assert band.histogram.counts == [1, 1, 1]


def test_statistics_all_invalid_is_null_not_zero(assets):
    path = write_raster(assets, np.zeros((3, 4), dtype="float32"), valid=np.zeros((3, 4), dtype=bool))
    response = stats(assets, path)
    assert_success(response)
    band = response.result.bands[0]
    assert band.valid_count == 0
    assert band.valid_fraction == 0
    assert all(getattr(band, field) is None for field in
               ["minimum", "maximum", "mean", "standard_deviation", "quantile_values", "histogram"])


def test_statistics_constant_zero_keeps_real_zero_and_histogram_counts(assets):
    path = write_raster(assets, np.zeros((2, 3), dtype="uint8"))
    response = stats(assets, path, histogram_bins=4)
    assert_success(response)
    band = response.result.bands[0]
    assert band.valid_count == 6
    assert band.minimum == band.maximum == band.mean == band.standard_deviation == 0
    assert band.quantile_values == [0] * 5
    assert sum(band.histogram.counts) == 6


@pytest.mark.parametrize("data,expected_mean,expected_std", [
    ([[-1e308, 1e308]], 0.0, 1e308),
    ([[1.7e308, 1.7e308]], 1.7e308, 0.0),
    ([[-1.7e308, -1.7e308]], -1.7e308, 0.0),
])
def test_statistics_finite_extremes_do_not_overflow(assets, data, expected_mean, expected_std):
    path = write_raster(assets, np.array(data, dtype="float64"))
    response = stats(assets, path, histogram_bins=4)
    assert_success(response)
    band = response.result.bands[0]
    assert band.mean == pytest.approx(expected_mean)
    assert band.standard_deviation == pytest.approx(expected_std)
    assert sum(band.histogram.counts) == 2
    assert np.isfinite(band.histogram.edges).all()


def test_statistics_preserves_selected_band_scale_and_reports_histogram_tails(assets):
    path = write_raster(assets, np.array([[[9, 9, 9, 9]], [[0, 1, 2, 3]]], dtype="int16"),
                        scales=[1, 2], offsets=[0, 10])
    response = stats(assets, path, bands=[2], histogram_bins=1, histogram_range=[1.0, 2.0])
    assert_success(response)
    assert response.result.source.scales == [2]
    assert response.result.source.offsets == [10]
    assert response.result.bands[0].band == 2
    assert response.result.bands[0].mean == 1.5
    histogram = response.result.bands[0].histogram
    assert (histogram.counts, histogram.below_range, histogram.above_range) == ([2], 1, 1)


@patch.dict("os.environ", {'RS_TOOL_MAX_MEMORY_MB': '1'})
def test_exact_statistics_memory_limit_fails_instead_of_sampling(assets):
    path = write_raster(assets, np.arange(256 * 256, dtype="float32").reshape(256, 256))
    response = stats(assets, path)
    assert response.status == "error"
    assert response.error.code == "RESOURCE_LIMIT"
    assert response.result is None


@pytest.mark.parametrize("data", [
    np.array([[2**53, 2**53 + 1]], dtype="uint64"),
    np.array([[-(2**53) - 1, -(2**53)]], dtype="int64"),
])
def test_statistics_rejects_valid_integers_outside_exact_float64_domain(assets, data):
    path = write_raster(assets, data)
    response = stats(assets, path)
    assert response.status == "error"
    assert response.error.code == "INVALID_INPUT"
    assert "2**53" in response.error.message


def test_statistics_adjacent_large_integers_have_nonzero_exact_deviation(assets):
    path = write_raster(assets, np.array([[2**53 - 1, 2**53]], dtype="uint64"))
    response = stats(assets, path, histogram_bins=1)
    assert_success(response)
    assert response.result.bands[0].standard_deviation == 0.5
    assert response.result.bands[0].minimum == 2**53 - 1
    assert response.result.bands[0].maximum == 2**53


def test_statistics_out_of_domain_invalid_integers_do_not_change_validity(assets):
    path = write_raster(assets, np.array([[1, 2**53 + 1]], dtype="uint64"), valid=[[True, False]])
    response = stats(assets, path)
    assert_success(response)
    assert response.result.bands[0].valid_count == 1
    assert response.result.bands[0].mean == 1


@pytest.mark.parametrize("comparison,expected", [("ge", [0, 1, 1]), ("gt", [0, 0, 1]),
                                                ("le", [1, 1, 0]), ("lt", [1, 0, 0])])
def test_threshold_equality_and_discrete_scale(assets, comparison, expected):
    path = write_raster(assets, np.array([[0, 1, 2]], dtype="int16"), scales=[2], offsets=[10])
    response = threshold(assets, path, threshold=1.0, comparison=comparison)
    assert_success(response)
    data, valid = values_of(assets, response.result.after)
    assert data.tolist() == [expected]
    assert valid.all()
    assert response.result.after.scales == [1]
    assert response.result.after.offsets == [0]
    assert response.result.source.scales == [2]


def test_threshold_invalid_domain_is_preserved_after_hole_filling(assets):
    data = np.zeros((7, 7), dtype="float32")
    data[1:6, 1:6] = 1
    data[2:5, 2:5] = 0
    valid = np.ones((7, 7), dtype=bool)
    valid[3, 3] = False
    path = write_raster(assets, data, valid=valid)
    response = threshold(assets, path, threshold=0.5, fill_holes=True)
    assert_success(response)
    after, after_valid = values_of(assets, response.result.after)
    np.testing.assert_array_equal(after, data.astype("uint8"))
    np.testing.assert_array_equal(after_valid, valid)
    assert not after[3, 3]
    assert response.result.foreground_after == 16


def test_threshold_holes_and_component_size_are_explicit(assets):
    data = np.zeros((9, 9), dtype="uint8")
    data[2:7, 2:7] = 1
    data[3:6, 3:6] = 0
    data[0, 0] = 1
    path = write_raster(assets, data)
    response = threshold(assets, path, threshold=0.5, fill_holes=True, min_component_pixels=2)
    assert_success(response)
    before, _ = values_of(assets, response.result.before)
    after, _ = values_of(assets, response.result.after)
    np.testing.assert_array_equal(before, data)
    assert np.all(after[2:7, 2:7] == 1)
    assert after.sum() == 25
    assert response.result.removed_small_components == 1
    assert response.result.component_count_before == 2
    assert response.result.component_count_after == 1
    assert response.result.operation_order == ["threshold", "fill_holes", "remove_small_components"]


def test_threshold_disk_opening_removes_isolated_pixel(assets):
    data = np.zeros((9, 9), dtype="uint8")
    data[3:6, 3:6] = 1
    data[1, 1] = 1
    path = write_raster(assets, data)
    response = threshold(assets, path, threshold=0.5, opening_radius_px=1)
    assert_success(response)
    after, _ = values_of(assets, response.result.after)
    assert after[1, 1] == 0
    assert after.sum() == 5


def test_polygonization_preserves_holes_and_round_trips_integer_labels(assets):
    data = np.full((5, 5), 7, dtype="int16")
    data[1:4, 1:4] = 0
    path = write_raster(assets, data)
    response = conversion(assets, path, mode="polygonize", data_kind="instance")
    assert_success(response)
    mapping = response.result.label_mappings[0]
    assert (mapping.value, mapping.pixel_count, mapping.source_ids) == (7, 16, ["7"])
    layer = json.loads(assets.resolve(response.result.vector_path).read_text())
    assert layer["frame"]["space"] == "pixel"
    assert len(layer["features"][0]["geometry"]["coordinates"]) == 2
    back = conversion(assets, path, mode="rasterize", data_kind="instance",
                      geometry_source={"kind": "layer", "path": response.result.vector_path},
                      label_values=[{"feature_id": mapping.feature_id, "value": mapping.value}])
    assert_success(back)
    restored, valid = values_of(assets, back.result.raster)
    np.testing.assert_array_equal(restored, data)
    assert valid.all()


def test_polygonization_keeps_zero_background_distinct_from_invalid(assets):
    data = np.array([[0, 1, 1], [0, 1, 0]], dtype="uint8")
    valid = np.array([[True, True, False], [True, True, True]])
    path = write_raster(assets, data, valid=valid)
    response = conversion(assets, path, mode="polygonize")
    assert_success(response)
    assert sum(item.pixel_count for item in response.result.label_mappings) == 2
    assert response.result.source.valid_pixels == [5]
    assert response.result.source.valid_mask is not None


def test_polygonization_connectivity_and_background(assets):
    path = write_raster(assets, np.eye(2, dtype="uint8"))
    four = conversion(assets, path, mode="polygonize")
    eight = conversion(assets, path, mode="polygonize", connectivity=8)
    assert_success(four)
    assert_success(eight)
    assert four.result.total_count == 2
    assert eight.result.total_count == 1
    assert eight.result.label_mappings[0].pixel_count == 2
    assert eight.warnings  # Preserve the original diagonal connectivity and report its self-touch.


def test_polygonization_signed_int32_extremes_remain_exact(assets):
    data = np.array([[-(2**31), 0, 2**31 - 1]], dtype="int32")
    path = write_raster(assets, data)
    response = conversion(assets, path, mode="polygonize")
    assert_success(response)
    assert {item.value for item in response.result.label_mappings} == {-(2**31), 2**31 - 1}
    back = conversion(assets, path, mode="rasterize",
                      geometry_source={"kind": "layer", "path": response.result.vector_path},
                      label_values=[{"feature_id": item.feature_id, "value": item.value}
                                    for item in response.result.label_mappings])
    assert_success(back)
    restored, _ = values_of(assets, back.result.raster)
    np.testing.assert_array_equal(restored, data)


def test_polygonization_rejects_float_scores_and_out_of_int32_labels(assets):
    scores = write_raster(assets, np.array([[0.0, 1.0]], dtype="float32"), name="scores.tif")
    too_large = write_raster(assets, np.array([[2**32 - 1]], dtype="uint32"), name="labels.tif")
    for path in [scores, too_large]:
        response = conversion(assets, path, mode="polygonize")
        assert response.status == "error"
        assert response.error.code == "INVALID_INPUT"


def layer(path, *, space="pixel", crs=None):
    frame = {"reference_path": path, "space": space}
    if crs:
        frame["crs"] = crs
    return {"kind": "inline", "layer": {"frame": frame, "features": [
        {"feature_id": "first", "source_ids": ["object-a"], "geometry": {"type": "Polygon", "coordinates": [[[0, 0], [2, 0], [2, 2], [0, 2], [0, 0]]]}},
        {"feature_id": "second", "source_ids": ["object-b"], "geometry": {"type": "Polygon", "coordinates": [[[1, 1], [3, 1], [3, 3], [1, 3], [1, 1]]]}},
    ]}}


def test_rasterization_overlap_is_explicit_and_records_conflicts(assets):
    path = write_raster(assets, np.zeros((3, 3), dtype="uint8"))
    failed = conversion(assets, path, mode="rasterize", geometry_source=layer(path))
    assert failed.status == "error"
    assert failed.error.code == "INVALID_INPUT"
    response = conversion(assets, path, mode="rasterize", geometry_source=layer(path), overlap="last")
    assert_success(response)
    restored, valid = values_of(assets, response.result.raster)
    np.testing.assert_array_equal(restored, [[1, 1, 0], [1, 2, 2], [0, 2, 2]])
    assert valid.all()
    assert response.result.conflict_pixels == 1
    assert response.result.label_mappings[0].source_ids == ["object-a"]
    assert response.result.label_mappings[0].pixel_count == 4
    assert response.result.label_mappings[0].retained_pixel_count == 3


def test_rasterization_rejects_wrong_pixel_reference_and_different_crs(assets):
    path = write_raster(assets, np.zeros((3, 3), dtype="uint8"), crs="EPSG:32650",
                        transform=Affine(2, 0, 500000, 0, -3, 4000000))
    wrong_pixel = conversion(assets, path, mode="rasterize", geometry_source=layer("data/other.tif"))
    wrong_crs = conversion(assets, path, mode="rasterize", geometry_source=layer(path, space="map", crs="EPSG:4326"))
    assert wrong_pixel.status == wrong_crs.status == "error"
    assert wrong_pixel.error.code == wrong_crs.error.code == "INVALID_INPUT"


def test_rasterization_map_frame_requires_existing_trustworthy_reference(assets):
    path = write_raster(assets, np.zeros((3, 3), dtype="uint8"), crs="EPSG:32650",
                        transform=Affine(2, 0, 500000, 0, -3, 4000000))
    missing = conversion(assets, path, mode="rasterize",
                         geometry_source=layer("data/missing.tif", space="map", crs="EPSG:32650"))
    assert missing.status == "error" and missing.error.code == "ASSET_NOT_FOUND"
    other = write_raster(assets, np.zeros((3, 3), dtype="uint8"), name="other-crs.tif", crs="EPSG:4326",
                         transform=Affine(0.01, 0, 100, 0, -0.01, 30))
    wrong_reference = conversion(assets, path, mode="rasterize",
                                 geometry_source=layer(other, space="map", crs="EPSG:32650"))
    assert wrong_reference.status == "error" and wrong_reference.error.code == "INVALID_INPUT"


def test_rasterization_instance_values_are_unique_but_categories_can_repeat(assets):
    path = write_raster(assets, np.zeros((3, 3), dtype="uint8"))
    values = [{"feature_id": "first", "value": 7}, {"feature_id": "second", "value": 7}]
    instance = conversion(assets, path, mode="rasterize", data_kind="instance", geometry_source=layer(path),
                          label_values=values, overlap="last")
    assert instance.status == "error" and instance.error.code == "INVALID_INPUT"
    category = conversion(assets, path, mode="rasterize", data_kind="categorical", geometry_source=layer(path),
                          label_values=values, overlap="last")
    assert_success(category)
    restored, _ = values_of(assets, category.result.raster)
    assert set(np.unique(restored)) == {0, 7}


def test_rasterization_cannot_silently_skip_collection_with_empty_member(assets):
    path = write_raster(assets, np.zeros((3, 3), dtype="uint8"))
    source = layer(path)
    source["layer"]["features"] = source["layer"]["features"][:1]
    feature = source["layer"]["features"][0]
    feature["geometry"] = {"type": "GeometryCollection", "geometries": [
        feature["geometry"], {"type": "Point", "coordinates": []}]}
    response = conversion(assets, path, mode="rasterize", geometry_source=source)
    assert response.status == "error"
    assert response.error.code == "INVALID_INPUT"
    assert response.result is None


def test_rasterization_respects_non_square_map_grid(assets):
    transform = Affine(2, 0, 500000, 0, -3, 4000000)
    path = write_raster(assets, np.zeros((3, 3), dtype="uint8"), crs="EPSG:32650", transform=transform)
    source = layer(path, space="map", crs="EPSG:32650")
    source["layer"]["features"] = source["layer"]["features"][:1]
    geometry = source["layer"]["features"][0]["geometry"]
    geometry["coordinates"] = [[list(transform * tuple(xy)) for xy in geometry["coordinates"][0]]]
    response = conversion(assets, path, mode="rasterize", geometry_source=source)
    assert_success(response)
    restored, _ = values_of(assets, response.result.raster)
    np.testing.assert_array_equal(restored, [[1, 1, 0], [1, 1, 0], [0, 0, 0]])


def test_rasterization_multiband_reference_uses_joint_validity(assets):
    data = np.ones((3, 3, 3), dtype="float32")
    data[2, 0, 0] = np.nan
    path = write_raster(assets, data)
    source = layer(path)
    source["layer"]["features"] = source["layer"]["features"][:1]
    response = conversion(assets, path, mode="rasterize", geometry_source=source)
    assert_success(response)
    restored, valid = values_of(assets, response.result.raster)
    assert restored[0, 0] == 0
    assert not valid[0, 0]
    assert restored.sum() == 3
    assert response.result.raster.count == 1
    assert response.result.source.count == 3


@pytest.mark.parametrize("tool_id,arguments", [
    ("numpy_summarize_valid_pixels", {}),
    ("scipy_process_threshold_mask", {"threshold": 0.5}),
    ("rasterio_convert_raster_vector", {"mode": "polygonize"}),
])
def test_numeric_contracts_reject_unknown_parameters_cuda_and_cancel(assets, tool_id, arguments):
    path = write_raster(assets, np.zeros((2, 2), dtype="uint8"))
    unknown = call(assets, tool_id, inputs=[{"path": path}], unexpected=True, **arguments)
    cuda = call(assets, tool_id, inputs=[{"path": path}], device="cuda:0", **arguments)
    cancel = threading.Event()
    cancel.set()
    cancelled = call(assets, tool_id, inputs=[{"path": path}], cancel=cancel, **arguments)
    assert unknown.status == "error" and unknown.error.code == "INVALID_INPUT"
    assert cuda.status == "error" and cuda.error.code == "INVALID_INPUT"
    assert cancelled.status == "cancelled"


@patch.dict("os.environ", {'RS_TOOL_PREVIEW_LIMIT': '1'})
def test_numeric_preview_keeps_full_result_artifact(assets):
    path = write_raster(assets, np.eye(3, dtype="uint8"))
    response = conversion(assets, path, mode="polygonize")
    assert_success(response)
    assert response.result.total_count == 3
    assert response.result.returned_count == 1
    assert response.result.preview_truncated
    assert len(response.result.label_mappings) == 1
    full_artifact = next(artifact for artifact in response.artifacts if artifact.role == "predictions")
    full = json.loads(assets.resolve(full_artifact.path).read_text())
    assert len(full["result"]["label_mappings"]) == 3
    full_layer = json.loads(assets.resolve(response.result.vector_path).read_text())
    assert len(full_layer["features"]) == 3


def test_numeric_rejects_path_escape_and_nonfinite_threshold(assets):
    escaped = stats(assets, "data/../secret.tif")
    assert escaped.status == "error" and escaped.error.code == "INVALID_INPUT"
    repo_escaped = stats(assets, "repo/README.md")
    assert repo_escaped.status == "error" and repo_escaped.error.code == "INVALID_INPUT"
    path = write_raster(assets, np.zeros((2, 2), dtype="uint8"))
    nonfinite = threshold(assets, path, threshold=float("nan"))
    assert nonfinite.status == "error" and nonfinite.error.code == "INVALID_INPUT"


def test_numeric_accepts_external_absolute_and_normalizes_mask_reference(assets, tmp_path):
    path = write_raster(assets, [[1.0, 2.0], [3.0, 4.0]], name="local.tif")
    external = tmp_path / "outside-input.tif"
    external.write_bytes(assets.resolve(path).read_bytes())
    ext_resp = stats(assets, str(external))
    assert_success(ext_resp)
    assert ext_resp.result.bands[0].mean == pytest.approx(2.5)

    external_mask = np.array([[True, False], [True, True]])
    np.savez(assets.resolve("data/ext-mask.npz"), valid_native=external_mask)
    # "local.tif", "data/local.tif", and absolute path to data/local.tif resolve identically.
    abs_local = str(assets.resolve(path))
    rel_resp = stats(assets, "local.tif", mask={"path": "ext-mask.npz", "key": "valid_native", "reference_path": abs_local})
    assert_success(rel_resp)
    assert rel_resp.result.bands[0].valid_count == 3
