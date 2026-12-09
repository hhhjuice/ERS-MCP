from unittest.mock import patch
"""Known-answer geometry checks including units, topology and frame safety."""
import hashlib
import json
from pathlib import Path
import tempfile
import threading
import unittest
import warnings

from affine import Affine
import numpy as np
import rasterio
from shapely.geometry import box, mapping, Polygon

from rs_tool_contracts.paths import AssetPaths
from rs_basic_operations.geometry_ops import OPERATIONS


OPS = {operation.name: operation for operation in OPERATIONS}


class GeometryOperationsTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        (self.root / "repo").mkdir()
        (self.root / "data").mkdir()
        self.assets = AssetPaths(repo=self.root / "repo", data=self.root / "data", outputs=self.root / "outputs")
        self.write_raster("pixel.tif")
        self.write_raster("other.tif")
        self.write_raster("metric.tif", crs="EPSG:32650", transform=Affine(2, 0, 100, 0, -3, 200))
        self.write_raster("geographic.tif", crs="EPSG:4326", transform=Affine(.01, 0, 100, 0, -.01, 50))

    def write_raster(self, name, crs=None, transform=None):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", rasterio.errors.NotGeoreferencedWarning)
            with rasterio.open(self.root / "data" / name, "w", driver="GTiff", width=20, height=20,
                    count=1, dtype="uint8", crs=crs, transform=transform) as dataset:
                dataset.write(np.ones((1, 20, 20), dtype="uint8"))

    def source(self, geometries, name="pixel.tif", crs=None):
        frame = {"reference_path": f"data/{name}", "space": "map" if crs else "pixel"}
        if crs:
            frame["crs"] = crs
        return {"kind": "inline", "layer": {"frame": frame, "features": [
            {"feature_id": str(index), "geometry": mapping(geometry), "source_ids": [f"parent-{index}"]}
            for index, geometry in enumerate(geometries)]}}

    def execute(self, name, **arguments):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", rasterio.errors.NotGeoreferencedWarning)
            response = OPS[name].execute(arguments, assets=self.assets)
        return response

    def successful(self, name, **arguments):
        response = self.execute(name, **arguments)
        self.assertEqual(response.status, "success", response.error)
        self.assertEqual(response.runtime.device_actual, "cpu")
        self.assertIsNone(response.model)
        for artifact in response.artifacts:
            path = self.assets.resolve(artifact.path, must_exist=True)
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), artifact.sha256)
        full = next(item for item in response.artifacts if item.role == "predictions")
        directory = self.assets.resolve(full.path).parent
        self.assertEqual(json.loads((directory / "status.json").read_text())["status"], "success")
        return response

    @patch.dict("os.environ", {'RS_TOOL_PREVIEW_LIMIT': '1'})
    def test_affine_composition_inverse_and_preview_are_lossless(self):
        source = self.source([box(1, 2, 3, 4), box(8, 8, 9, 9)])
        response = self.successful("affine_transform_coordinates", source=source,
            target_frame=source["layer"]["frame"], transforms=[[2., 0., 0., 0., 3., 0.], [1., 0., 10., 0., 1., 20.]])
        result = response.result
        self.assertEqual(result.transform, [2, 0, 10, 0, 3, 20])
        self.assertEqual(result.features[0].geometry.to_shapely().bounds, (12, 26, 16, 32))
        self.assertTrue(result.preview_truncated)
        full = json.loads(self.assets.resolve(result.layer_path).read_text())
        self.assertEqual(len(full["features"]), 2)
        reverse = self.successful("affine_transform_coordinates", source={"kind": "layer", "path": result.layer_path},
            target_frame=source["layer"]["frame"], transforms=[result.transform], inverse=True)
        self.assertTrue(reverse.result.features[0].geometry.to_shapely().equals(box(1, 2, 3, 4)))
        self.assertEqual(reverse.result.features[0].source_ids, ["parent-0"])

    def test_affine_corner_no_shift_and_explicit_center(self):
        from shapely.geometry import Point
        source = self.source([Point(0, 0)], name="metric.tif")
        target = {"reference_path": "data/metric.tif", "space": "map", "crs": "EPSG:32650"}
        result = self.successful("affine_transform_coordinates", source=source, target_frame=target).result
        self.assertEqual(result.features[0].geometry.coordinates, [100, 200])
        result = self.successful("affine_transform_coordinates", source=source, target_frame=target,
            source_coordinates="pixel_index_center").result
        self.assertEqual(result.features[0].geometry.coordinates, [101, 198.5])
        restored = self.successful("affine_transform_coordinates", source={"kind": "layer", "path": result.layer_path},
            target_frame=source["layer"]["frame"]).result
        self.assertEqual(restored.features[0].geometry.coordinates, [.5, .5])

    def test_implicit_different_pixel_grids_and_cross_crs_are_rejected(self):
        source = self.source([box(1, 1, 3, 3)])
        response = self.execute("affine_transform_coordinates", source=source, target_frame={"reference_path": "data/other.tif"})
        self.assertEqual(response.error.code, "INVALID_INPUT")
        response = self.execute("affine_transform_coordinates", source=self.source([box(1, 1, 3, 3)], name="metric.tif"),
            target_frame={"reference_path": "data/geographic.tif", "space": "map", "crs": "EPSG:4326"})
        self.assertEqual(response.error.code, "INVALID_INPUT")

    def test_singular_inverse_and_nonfinite_transform_are_rejected(self):
        source = self.source([box(1, 1, 3, 3)])
        arguments = {"source": source, "target_frame": source["layer"]["frame"], "transforms": [[0., 0., 0., 0., 0., 0.]], "inverse": True}
        self.assertEqual(self.execute("affine_transform_coordinates", **arguments).error.code, "INVALID_INPUT")
        arguments["transforms"] = [[float("nan"), 0., 0., 0., 1., 0.]]
        self.assertEqual(self.execute("affine_transform_coordinates", **arguments).error.code, "INVALID_INPUT")

    def test_explicit_pixel_mapping_rejects_conflicting_known_crs(self):
        source = self.source([box(1, 1, 3, 3)], name="metric.tif")
        response = self.execute("affine_transform_coordinates", source=source,
            target_frame={"reference_path": "data/geographic.tif"},
            transforms=[[1., 0., 0., 0., 1., 0.]])
        self.assertEqual(response.status, "error")
        self.assertEqual(response.error.code, "INVALID_INPUT")
        self.assertIn("Cross-CRS", response.error.message)

    def test_explicit_pixel_mapping_with_unknown_crs_stays_in_pixel_space(self):
        source = self.source([box(1, 1, 3, 3)], name="pixel.tif")
        response = self.successful("affine_transform_coordinates", source=source,
            target_frame={"reference_path": "data/metric.tif"},
            transforms=[[1., 0., 10., 0., 1., 20.]])
        self.assertEqual(response.result.frame.space, "pixel")
        self.assertIsNone(response.result.frame.crs)
        self.assertEqual(response.result.features[0].geometry.to_shapely().bounds, (11, 21, 13, 23))
        response = self.execute("affine_transform_coordinates", source=source,
            target_frame={"reference_path": "data/metric.tif", "space": "map", "crs": "EPSG:32650"},
            transforms=[[1., 0., 10., 0., 1., 20.]])
        self.assertEqual(response.error.code, "INVALID_INPUT")

    def test_measurements_respect_holes_lines_and_distance(self):
        from shapely.geometry import LineString
        polygon = Polygon([(0, 0), (10, 0), (10, 10), (0, 10)], holes=[[(2, 2), (2, 4), (4, 4), (4, 2)]])
        result = self.successful("shapely_measure_geometries", source=self.source([polygon, LineString([(0, 0), (3, 4)])]),
            other=self.source([box(12, 0, 14, 4)])).result
        self.assertEqual(result.length_unit, "px")
        self.assertEqual(result.area_unit, "px²")
        self.assertEqual((result.measurements[0].area, result.measurements[0].perimeter), (96, 48))
        self.assertEqual(result.measurements[0].length, 0)
        self.assertEqual(result.measurements[0].distances[0].distance, 2)
        self.assertEqual(result.measurements[1].length, 5)

    def test_projected_units_are_actual_and_geographic_measurement_fails(self):
        source = self.source([box(100, 100, 104, 106)], name="metric.tif", crs="EPSG:32650")
        result = self.successful("shapely_measure_geometries", source=source).result
        self.assertEqual(result.length_unit, "metre")
        self.assertEqual(result.measurements[0].area, 24)
        self.write_raster("feet.tif", crs="EPSG:2263", transform=Affine(2, 0, 100, 0, -3, 200))
        source = self.source([box(100, 100, 104, 106)], name="feet.tif", crs="EPSG:2263")
        result = self.successful("shapely_measure_geometries", source=source).result
        self.assertIn("foot", result.length_unit)
        source = self.source([box(100, 40, 101, 41)], name="geographic.tif", crs="EPSG:4326")
        self.assertEqual(self.execute("shapely_measure_geometries", source=source).error.code, "INVALID_INPUT")

    def test_measurements_reject_invalid_topology_and_empty_distances_are_null(self):
        from shapely.geometry import Point
        invalid = Polygon([(0, 0), (2, 2), (0, 2), (2, 0), (0, 0)])
        response = self.execute("shapely_measure_geometries", source=self.source([invalid]))
        self.assertEqual(response.error.code, "INVALID_INPUT")
        result = self.successful("shapely_measure_geometries", source=self.source([Point()]),
            other=self.source([box(0, 0, 1, 1)])).result
        self.assertTrue(result.measurements[0].empty)
        self.assertIsNone(result.measurements[0].distances[0].distance)

    def test_spatial_predicates_preserve_pairs_and_boundary_semantics(self):
        from shapely.geometry import Point
        source, other = self.source([box(0, 0, 2, 2)]), self.source([Point(0, 1)])
        contains = self.successful("shapely_analyze_spatial_relations", source=source, other=other, operation="contains").result
        covers = self.successful("shapely_analyze_spatial_relations", source=source, other=other, operation="covers").result
        self.assertFalse(contains.relations[0].value)
        self.assertTrue(covers.relations[0].value)
        self.assertEqual((covers.relations[0].source_id, covers.relations[0].other_id), ("0", "0"))
        self.assertIsNone(covers.layer_path)

    def test_intersection_preserves_empty_and_buffer_retains_hole_semantics(self):
        source, other = self.source([box(0, 0, 2, 2)]), self.source([box(1, 1, 3, 3), box(5, 5, 6, 6)])
        result = self.successful("shapely_analyze_spatial_relations", source=source, other=other, operation="intersection").result
        self.assertEqual(result.relations[0].geometry.to_shapely().area, 1)
        self.assertTrue(result.relations[1].geometry.to_shapely().is_empty)
        self.assertEqual(len(json.loads(self.assets.resolve(result.layer_path).read_text())["features"]), 2)
        result = self.successful("shapely_analyze_spatial_relations", source=source, operation="buffer", distance=-1.).result
        self.assertTrue(result.relations[0].geometry.to_shapely().is_empty)
        self.assertEqual(result.distance_unit, "px")

    def test_pairing_different_pixel_references_is_rejected(self):
        source, other = self.source([box(0, 0, 2, 2)]), self.source([box(0, 0, 2, 2)], name="other.tif")
        response = self.execute("shapely_analyze_spatial_relations", source=source, other=other, operation="intersects")
        self.assertEqual(response.error.code, "INVALID_INPUT")

    def test_topology_check_preserves_original_and_explicit_repair_records_splitting(self):
        invalid = Polygon([(0, 0), (2, 2), (0, 2), (2, 0), (0, 0)])
        source = self.source([invalid])
        checked = self.successful("shapely_validate_repair_geometries", source=source).result
        self.assertFalse(checked.reports[0].original_valid)
        self.assertIsNone(checked.reports[0].repaired_geometry)
        self.assertEqual(checked.layer_path, checked.original_layer_path)
        repaired = self.successful("shapely_validate_repair_geometries", source=source, repair=True).result
        report = repaired.reports[0]
        self.assertTrue(report.repaired_valid)
        self.assertTrue(report.split)
        self.assertEqual(report.repaired_geometry.type, "MultiPolygon")
        self.assertEqual(report.area_change, 2)
        self.assertEqual(report.original_geometry.to_shapely().wkt, invalid.wkt)

    def test_repair_keeps_lower_dimensional_remnants(self):
        collapsed = Polygon([(0, 0), (1, 0), (2, 0), (0, 0)])
        result = self.successful("shapely_validate_repair_geometries", source=self.source([collapsed]), repair=True).result
        report = result.reports[0]
        self.assertEqual(report.original_dimension, 2)
        self.assertEqual(report.repaired_dimension, 1)
        self.assertTrue(report.lowered_dimension)
        self.assertGreater(report.lower_dimensional_parts, 0)
        self.assertFalse(report.repaired_empty)
        layer = json.loads(self.assets.resolve(result.layer_path).read_text())
        self.assertIn(layer["features"][0]["geometry"]["type"], ("LineString", "MultiLineString"))

    def test_upstream_failure_cannot_supply_reference_raster(self):
        import shutil
        failed = self.root / "outputs" / "failed"
        failed.mkdir(parents=True)
        shutil.copy(self.root / "data" / "pixel.tif", failed / "image.tif")
        (failed / "status.json").write_text('{"status":"error"}')
        source = self.source([box(0, 0, 2, 2)])
        source["layer"]["frame"]["reference_path"] = "outputs/failed/image.tif"
        response = self.execute("shapely_measure_geometries", source=source)
        self.assertEqual(response.error.code, "INVALID_INPUT")

    def test_unknown_parameters_cuda_and_cancellation(self):
        source = self.source([box(0, 0, 2, 2)])
        self.assertEqual(self.execute("shapely_measure_geometries", source=source, undocumented=True).error.code, "INVALID_INPUT")
        self.assertEqual(self.execute("shapely_measure_geometries", source=source, device="cuda:0").error.code, "INVALID_INPUT")
        event = threading.Event()
        event.set()
        response = OPS["shapely_measure_geometries"].execute({"source": source}, assets=self.assets, cancel=event)
        self.assertEqual(response.status, "cancelled")
        self.assertEqual(response.error.code, "CANCELLED")
        self.assertIsNone(response.runtime)
        self.assertIsNone(response.model)

    def test_external_absolute_and_unprefixed_relative_reference_paths(self):
        external = self.root / "external.tif"
        external.write_bytes((self.root / "data" / "pixel.tif").read_bytes())
        for ref in (str(external), "pixel.tif"):
            source = {"kind": "inline", "layer": {"frame": {"reference_path": ref, "space": "pixel"}, "features": [
                {"feature_id": "0", "geometry": mapping(box(0, 0, 3, 4))}]}}
            result = self.successful("shapely_measure_geometries", source=source).result
            self.assertEqual(result.measurements[0].area, 12)


if __name__ == "__main__":
    unittest.main()
