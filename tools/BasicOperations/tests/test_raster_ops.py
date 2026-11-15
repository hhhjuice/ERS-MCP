from unittest.mock import patch
"""Known-answer checks for raster windows, geometry crops, previews and grids."""
from pathlib import Path
import json
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import rasterio
from affine import Affine
from PIL import Image
from rs_tool_contracts.paths import AssetPaths

from rs_basic_operations.raster_ops import OPERATIONS, PixelSize, _sample


class RasterOperationsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.data = self.root / "data"
        self.data.mkdir()
        self.assets = AssetPaths(repo=Path(__file__).resolve().parents[3],
                                 data=self.data, outputs=self.root / "outputs")
        self.operations = {operation.name: operation for operation in OPERATIONS}
        self.array = np.arange(3*8*10, dtype="uint8").reshape(3, 8, 10)
        self.write("rgb.tif", self.array, affine=Affine(2, 0, 100, 0, -3, 200), crs="EPSG:32650")

    def tearDown(self):
        self.temp.cleanup()

    def write(self, name, data, affine=None, crs=None, mask=None, scales=None, offsets=None):
        data = np.asarray(data)
        if data.ndim == 2:
            data = data[None]
        profile = dict(driver="GTiff", width=data.shape[2], height=data.shape[1], count=data.shape[0], dtype=str(data.dtype))
        if crs:
            profile.update(crs=crs, transform=affine)
        with rasterio.open(self.data / name, "w", **profile) as dst:
            dst.write(data)
            if mask is not None:
                dst.write_mask(np.asarray(mask, dtype="uint8")*255)
            if scales:
                dst.scales = scales
            if offsets:
                dst.offsets = offsets
        return "data/"+name

    def call(self, name, **kwargs):
        args = {"inputs": [{"path": "data/rgb.tif", "object_id": "source-object"}], **kwargs}
        response = self.operations[name].execute(args, assets=self.assets)
        self.assertEqual(response.status, "success", str(response.error))
        return response

    def failure(self, name, **kwargs):
        args = {"inputs": [{"path": "data/rgb.tif"}], **kwargs}
        response = self.operations[name].execute(args, assets=self.assets)
        self.assertEqual(response.status, "error")
        self.assertIsNone(response.result)
        return response

    def read_output(self, raster):
        with rasterio.open(self.assets.resolve(raster.path, must_exist=True)) as dataset:
            data = dataset.read()
        with rasterio.open(self.assets.resolve(raster.valid_mask.path, must_exist=True)) as dataset:
            valid = dataset.read().astype(bool)
        return data, valid

    def polygon(self, coordinates, path="data/rgb.tif"):
        return {"kind": "inline", "layer": {"frame": {"reference_path": path}, "features": [
            {"feature_id": "building-7", "geometry": {"type": "Polygon", "coordinates": coordinates},
             "source_ids": ["original-detection-7"]}]}}

    def test_window_band_order_mapping_and_preview(self):
        response = self.call("rasterio_read_raster_window", bands=[3, 1, 2],
            window={"x": 2, "y": 1, "width": 4, "height": 6}, output_size={"width": 2, "height": 3},
            preview_max_edge=2)
        result = response.result
        data, valid = self.read_output(result.raster)
        np.testing.assert_array_equal(data, self.array[[2, 0, 1], 2:7:2, 3:6:2])
        self.assertTrue(valid.all())
        self.assertEqual(result.raster.affine, [4., 0., 104., 0., -6., 197.])
        self.assertEqual(result.transform.target_to_source, [2., 0., 2., 0., 2., 1.])
        self.assertEqual(result.preview_source_bands, [3, 1, 2])
        with Image.open(self.assets.resolve(result.preview.path)) as preview:
            self.assertEqual(preview.size, (1, 2))
        self.assertEqual(result.raster.object_id, "source-object")

    def test_window_outside_requires_explicit_clipping(self):
        window = {"x": -2, "y": 1, "width": 5, "height": 3}
        self.failure("rasterio_read_raster_window", window=window)
        response = self.call("rasterio_read_raster_window", window=window, bounds="clip")
        self.assertTrue(response.result.truncated)
        self.assertEqual(response.result.window.width, 3)

    @patch.dict("os.environ", {'RS_TOOL_MAX_MEMORY_MB': '1'})
    def test_read_window_does_not_load_full_scene(self):
        path = self.write("large.tif", np.zeros((1, 2048, 2048), dtype="uint8"))
        result = self.call("rasterio_read_raster_window", inputs=[{"path": path}],
            window={"x": 1000, "y": 1000, "width": 8, "height": 8}).result
        self.assertEqual(result.raster.width, 8)

    def test_multiband_window_default_preview_is_first_gray_band(self):
        path = self.write("spectral.tif", np.arange(5*4*4, dtype="float32").reshape(5, 4, 4))
        result = self.call("rasterio_read_raster_window", inputs=[{"path": path}]).result
        self.assertEqual(result.raster.count, 5)
        self.assertEqual(result.preview_source_bands, [1])

    def test_square_context_and_composed_resize(self):
        aoi = self.polygon([[[3, 2], [6, 2], [6, 4], [3, 4], [3, 2]]])
        crop = self.call("rasterio_clip_raster_aoi", aoi=aoi, mode="square", margin_px=1,
                         require_all_valid=True).result
        self.assertEqual(crop.raster.width, 5)
        self.assertEqual(crop.raster.height, 5)
        self.assertEqual(crop.source_ids, ["building-7", "original-detection-7"])
        self.assertEqual(crop.raster.object_id, "building-7")
        resized = self.call("rasterio_resample_raster_grid", inputs=[{"path": crop.raster.path}],
            output_size={"width": 10, "height": 10}).result
        combined = Affine(*crop.transform.target_to_source) * Affine(*resized.transform.target_to_source)
        self.assertEqual(combined * (0, 0), (2, 0))
        self.assertEqual(combined * (10, 10), (7, 5))
        self.assertEqual(resized.raster.dtype, "uint8")
        self.assertEqual(resized.integer_rounding, "nearest_even_and_dtype_clip")

    def test_roof_grid_preserves_uint8_and_float_output_is_explicit(self):
        result = self.call("rasterio_resample_raster_grid", output_size={"width": 512, "height": 512}).result
        self.assertEqual((result.raster.count, result.raster.dtype), (3, "uint8"))
        self.assertTrue(self.read_output(result.raster)[1].all())
        floating = self.call("rasterio_resample_raster_grid", output_size={"width": 16, "height": 16},
                             output_dtype="float32").result
        self.assertEqual(floating.raster.dtype, "float32")
        self.assertIsNone(floating.integer_rounding)

    def test_polygon_holes_and_observation_mask_are_separate(self):
        array = np.ones((1, 6, 6), dtype="uint16")
        mask = np.ones((6, 6), dtype=bool)
        mask[0, 0] = False
        path = self.write("hole.tif", array, mask=mask, scales=[0.01], offsets=[-1])
        polygon = self.polygon([[[0, 0], [6, 0], [6, 6], [0, 6], [0, 0]],
                                [[2, 2], [2, 4], [4, 4], [4, 2], [2, 2]]], path)
        result = self.call("rasterio_clip_raster_aoi", inputs=[{"path": path}], aoi=polygon, mode="mask").result
        _, valid = self.read_output(result.raster)
        aoi, _ = self.read_output(result.aoi_mask)
        observed, _ = self.read_output(result.image_valid_mask)
        self.assertFalse(valid[0, 0, 0])
        self.assertEqual(aoi[0, 0, 0], 1)
        self.assertEqual(observed[0, 2, 2], 1)
        self.assertEqual(aoi[0, 2, 2], 0)
        self.assertFalse(valid[0, 2, 2])
        self.assertEqual(result.raster.scales, [0.01])
        self.assertEqual(result.aoi_mask.scales, [1.0])
        self.assertEqual(result.image_valid_mask.offsets, [0.0])
        self.failure("rasterio_clip_raster_aoi", inputs=[{"path": path}], aoi=polygon,
                     mode="rectangle", require_all_valid=True)

    def test_bilinear_does_not_mix_invalid_values(self):
        path = self.write("quantitative.tif", np.array([[10., 10000.], [10., 10000.]], dtype="float32"),
                          mask=np.array([[1, 0], [1, 0]], dtype=bool))
        result = self.call("rasterio_resample_raster_grid", inputs=[{"path": path}],
                          output_size={"width": 4, "height": 4}).result
        data, valid = self.read_output(result.raster)
        np.testing.assert_allclose(data[valid], 10)
        self.assertTrue(valid[0, :, :3].all())
        self.assertFalse(valid[0, :, 3].any())

    def test_same_shape_reference_is_not_same_grid(self):
        self.write("shifted.tif", np.zeros((1, 8, 10), dtype="uint8"),
                   crs="EPSG:32650", affine=Affine(2, 0, 102, 0, -3, 200))
        result = self.call("rasterio_resample_raster_grid", reference_path="data/shifted.tif",
                          data_kind="categorical").result
        data, valid = self.read_output(result.raster)
        np.testing.assert_array_equal(data[:, :, :-1], self.array[:, :, 1:])
        self.assertFalse(valid[:, :, -1].any())
        self.assertEqual(result.transform.target_to_source, [1., 0., 1., 0., 1., 0.])

    def test_resample_constraints_and_pixel_only_resize(self):
        self.failure("rasterio_resample_raster_grid", output_size={"width": 4, "height": 4},
                     data_kind="mask", resampling="bilinear")
        self.write("other.tif", np.zeros((1, 4, 4), dtype="uint8"),
                   crs="EPSG:4326", affine=Affine(0.1, 0, 20, 0, -0.1, 30))
        self.failure("rasterio_resample_raster_grid", reference_path="data/other.tif")
        path = self.write("pixel.tif", np.ones((1, 3, 4), dtype="uint8"))
        result = self.call("rasterio_resample_raster_grid", inputs=[{"path": path}],
                          output_size={"width": 8, "height": 6}).result
        self.assertIsNone(result.raster.crs)
        self.assertIsNone(result.raster.affine)

    def test_render_recipe_overlay_and_source_preservation(self):
        before = (self.data / "rgb.tif").read_bytes()
        response = self.call("pillow_render_raster_view", display={"ranges": [[0, 255]]*3},
            overlays=self.polygon([[[2, 2], [6, 2], [6, 6], [2, 6], [2, 2]]]), preview_max_edge=5)
        self.assertEqual(response.result.overlay_ids, ["building-7"])
        self.assertTrue(self.assets.resolve(response.result.display_recipe_path).is_file())
        self.assertEqual((self.data / "rgb.tif").read_bytes(), before)
        with Image.open(self.assets.resolve(response.result.preview.path)) as image:
            self.assertEqual(image.size, (5, 4))

    def test_heatmap_requires_same_affine_grid(self):
        self.write("heat.tif", np.ones((1, 8, 10), dtype="float32"),
                   crs="EPSG:32650", affine=Affine(2, 0, 102, 0, -3, 200))
        self.failure("pillow_render_raster_view", heatmap={"path": "data/heat.tif", "value_range": [0, 2]})

    def test_pixel_heatmap_requires_explicit_parent_identity(self):
        path = self.write("pixel-image.tif", np.ones((3, 4, 4), dtype="uint8"))
        heat = self.write("pixel-heat.tif", np.ones((1, 4, 4), dtype="float32"))
        self.failure("pillow_render_raster_view", inputs=[{"path": path}],
                     heatmap={"path": heat, "value_range": [0, 2]})
        self.failure("pillow_render_raster_view", inputs=[{"path": path}],
                     heatmap={"path": heat, "value_range": [0, 2], "reference_path": "data/unrelated.tif"})
        response = self.call("pillow_render_raster_view", inputs=[{"path": path}],
                     heatmap={"path": heat, "value_range": [0, 2], "reference_path": path})
        self.assertEqual(response.result.preview.width, 4)

    def test_geometry_overlay_rejects_unrelated_pixel_frame(self):
        self.failure("pillow_render_raster_view", overlays=self.polygon(
            [[[1, 1], [3, 1], [3, 3], [1, 3], [1, 1]]], "data/another-image.tif"))

    def test_invalid_requests_and_cpu_only(self):
        self.failure("rasterio_read_raster_window", device="cuda:0")
        self.failure("rasterio_read_raster_window", undocumented_parameter=True)
        self.failure("rasterio_read_raster_window", inputs=[{"path": "../private.tif"}])
        self.failure("rasterio_resample_raster_grid", output_size={"width": 20000, "height": 20000})

    def test_derived_single_band_restores_its_own_validity(self):
        data = np.ones((3, 4, 4), dtype="float32")
        data[0, 1, 1] = np.nan
        path = self.write("per-band.tif", data)
        first = self.call("rasterio_read_raster_window", inputs=[{"path": path}]).result
        # Models still see the conservative joint mask, but a selected valid band retains its own observation.
        with rasterio.open(self.assets.resolve(first.raster.path)) as dataset:
            self.assertEqual(dataset.read_masks(2)[1, 1], 0)
        selected = self.call("rasterio_read_raster_window", inputs=[{"path": first.raster.path}], bands=[2],
                             window={"x": 1, "y": 1, "width": 2, "height": 2}).result
        values, valid = self.read_output(selected.raster)
        self.assertTrue(valid.all())
        self.assertEqual(values[0, 0, 0], 1)

    def test_integer_window_resize_preserves_extremes_band_order_and_masks(self):
        cases = {
            "uint64": [[2**64 - 1, 2**60 + 1], [2**60 + 3, 2**53 + 1]],
            "int64": [[-(2**63), -(2**60 + 1)], [2**60 + 3, 2**63 - 1]],
        }
        affine = Affine(2, 0, 100, 0, -3, 200)
        for dtype, values in cases.items():
            with self.subTest(dtype=dtype):
                values = np.array(values, dtype=dtype)
                data = np.zeros((2, 4, 4), dtype=dtype)
                data[0, 1:3, 1:3] = values
                data[1, 1:3, 1:3] = values[::-1, ::-1]
                path = self.write(f"window-{dtype}.tif", data, affine=affine, crs="EPSG:32650")
                masks = np.ones(data.shape, dtype="uint8")
                masks[0, 1, 1] = 0
                masks[1, 2, 2] = 0
                mask_path = self.write(f"window-{dtype}-mask.tif", masks, affine=affine, crs="EPSG:32650")
                response = self.call("rasterio_read_raster_window", inputs=[{"path": path}], bands=[2, 1],
                    mask={"path": mask_path, "reference_path": path},
                    window={"x": 1, "y": 1, "width": 2, "height": 2},
                    output_size={"width": 4, "height": 4}, display={"ranges": [[-2e19, 2e19]]})
                output, valid = self.read_output(response.result.raster)
                expected = data[[1, 0], 1:3, 1:3].repeat(2, axis=1).repeat(2, axis=2)
                # An external multiband mask follows the selected output bands.
                expected_valid = masks[:, 1:3, 1:3].repeat(2, axis=1).repeat(2, axis=2).astype(bool)
                expected[~expected_valid] = 0
                self.assertEqual(output.dtype, np.dtype(dtype))
                np.testing.assert_array_equal(output, expected)
                np.testing.assert_array_equal(valid, expected_valid)
                self.assertEqual(response.result.transform.target_to_source, [0.5, 0., 1., 0., 0.5, 1.])
                self.assertEqual(response.result.raster.affine, [1., 0., 102., 0., -1.5, 197.])
                self.assertEqual(response.tool_version, "4.0.1")
                processing = next(item for item in response.artifacts if item.role == "processing")
                self.assertEqual(json.loads(self.assets.resolve(processing.path).read_text())["tool_version"], response.tool_version)

    def test_integer_resample_downsampling_keeps_ids_and_half_ties(self):
        cases = {
            "uint64": [[2**64 - 1, 2**60 + 1], [2**60 + 3, 2**53 + 1]],
            "int64": [[-(2**63), -(2**60 + 1)], [2**60 + 3, 2**63 - 1]],
        }
        for dtype, values in cases.items():
            for data_kind in ("categorical", "instance", "mask"):
                with self.subTest(dtype=dtype, data_kind=data_kind):
                    data = np.full((4, 4), 7, dtype=dtype)
                    expected = np.array(values, dtype=dtype)
                    data[1::2, 1::2] = expected
                    path = self.write(f"downsample-{dtype}-{data_kind}.tif", data)
                    response = self.call("rasterio_resample_raster_grid", inputs=[{"path": path}],
                        output_size={"width": 2, "height": 2}, data_kind=data_kind)
                    output, valid = self.read_output(response.result.raster)
                    np.testing.assert_array_equal(output[0], expected)
                    self.assertEqual(output.dtype, np.dtype(dtype))
                    self.assertTrue(valid.all())
                    self.assertEqual(response.tool_version, "4.0.1")
                    self.assertIsNone(response.result.integer_rounding)

    def test_integer_reference_resample_preserves_negative_edge_and_masks(self):
        affine = Affine(2, 0, 100, 0, -3, 200)
        data = np.array([[2**60 + 1, 2**60 + 3, 2**64 - 1]], dtype="uint64")
        path = self.write("edge-labels.tif", data, affine=affine, crs="EPSG:32650", mask=[[1, 0, 1]])
        reference = self.write("edge-reference.tif", np.zeros((1, 5), dtype="uint8"),
            affine=affine * Affine.translation(-0.5, 0), crs="EPSG:32650")
        response = self.call("rasterio_resample_raster_grid", inputs=[{"path": path}],
            reference_path=reference, data_kind="instance")
        output, valid = self.read_output(response.result.raster)
        np.testing.assert_array_equal(output, np.array([[[2**60 + 1, 0, 2**64 - 1, 0, 0]]], dtype="uint64"))
        np.testing.assert_array_equal(valid, [[[True, False, True, False, False]]])
        self.assertEqual(response.result.transform.target_to_source, [1., 0., -0.5, 0., 1., 0.])

    def test_integer_window_geometry_mapping_stays_in_pixel_edge_coordinates(self):
        from rs_basic_operations.api import affine_transform_coordinates
        path = self.write("geometry-labels.tif", np.full((4, 4), 2**60 + 1, dtype="uint64"))
        result = self.call("rasterio_read_raster_window", inputs=[{"path": path}],
            window={"x": 1, "y": 1, "width": 2, "height": 2}, output_size={"width": 4, "height": 4}).result
        source = {"kind": "inline", "layer": {"frame": {"reference_path": result.raster.path},
            "features": [{"feature_id": "boundary", "geometry": {"type": "Point", "coordinates": [2., 4.]}}]}}
        mapped = affine_transform_coordinates({"source": source, "target_frame": {"reference_path": path},
            "transforms": [result.transform.target_to_source]}, assets=self.assets)
        self.assertEqual(mapped.status, "success", mapped.error)
        self.assertEqual(mapped.result.features[0].geometry.coordinates, [2., 3.])
        restored = affine_transform_coordinates({"source": {"kind": "layer", "path": mapped.result.layer_path},
            "target_frame": {"reference_path": result.raster.path},
            "transforms": [result.transform.source_to_target]}, assets=self.assets)
        self.assertEqual(restored.status, "success", restored.error)
        self.assertEqual(restored.result.features[0].geometry.coordinates, [2., 4.])

    def test_integer_nearest_boundary_ties_and_nonfinite_coordinates(self):
        data = np.array([[[10, 20, 30, 40, 50]]], dtype="int64")
        request = SimpleNamespace(max_memory_mb=256)
        ctx = SimpleNamespace(check=lambda: None)
        cases = [(-0.5, 10, True), (0.5 - 1e-8, 10, True), (0.5, 20, True),
                 (0.5 + 1e-8, 20, True), (1.5, 30, True),
                 (np.nextafter(4.5, 0), 50, True), (4.5, 0, False),
                 (-0.500001, 0, False), (float("nan"), 0, False),
                 (float("inf"), 0, False), (-float("inf"), 0, False)]
        for coordinate, expected, expected_valid in cases:
            with self.subTest(coordinate=coordinate):
                output, valid = _sample(data, np.ones_like(data, dtype=bool), PixelSize(width=1, height=1),
                    Affine.translation(coordinate, 0), "nearest", request, ctx)
                self.assertEqual(output[0, 0, 0], expected)
                self.assertEqual(bool(valid[0, 0, 0]), expected_valid)


if __name__ == "__main__":
    unittest.main()
