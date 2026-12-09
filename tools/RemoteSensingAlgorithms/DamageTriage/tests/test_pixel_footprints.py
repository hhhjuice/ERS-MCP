"""Real image/layer IO and artifacts; only expensive model deployment is replaced."""
import copy
import csv
import json

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from affine import Affine
from PIL import Image
from shapely.geometry import Polygon, box, mapping

from damagetriage_tool import api
from rs_tool_contracts.models import PublicModelInfo
from rs_tool_contracts.paths import AssetPaths


class TinyEngine:
    def __init__(self, device, checkpoint):
        pass

    def predict(self, crops):
        # Crops remain real: the edge fixture must be clipped after a 32px margin.
        assert all(crop.ndim == 3 and crop.shape[2] == 3 for crop in crops)
        return np.tile([0.5, 0.2, 0.1, 0.1, 0.1], (len(crops), 1))


@pytest.fixture
def assets(tmp_path, monkeypatch):
    repo, data, outputs = tmp_path / "repo", tmp_path / "data", tmp_path / "outputs"
    data.mkdir()
    Image.fromarray(np.full((80, 100, 3), 128, dtype=np.uint8)).save(data / "post.png")
    root = repo / "RS-Weights" / "DamageTriage"
    root.mkdir(parents=True)
    (root / "manifest.json").write_text("{}")
    monkeypatch.setenv("RS_TOOL_DEVICE", "cpu")
    monkeypatch.setattr(api, "verify_weights", lambda *args, **kwargs: {"checkpoint": root / "fake.pth"})
    monkeypatch.setattr(api, "DamageTriageEngine", TinyEngine)
    monkeypatch.setattr(
        api,
        "model_descriptor",
        lambda *args: PublicModelInfo(
            model_id=api.MODEL_ID,
            model_version=api.MODEL_VERSION,
            available=True,
            checkpoints=[{
                "role": "checkpoint",
                "path": "repo/RS-Weights/DamageTriage/fake.pth",
                "sha256": "0" * 64,
                "size_bytes": 1,
            }],
        ),
    )
    monkeypatch.setattr(api, "_ENGINES", {})
    return AssetPaths(repo=repo, data=data, outputs=outputs)


def layer_body(geometries=None):
    return {
        "schema_version": "1.0",
        "frame": {"reference_path": "data/post.png", "space": "pixel", "crs": None,
                  "convention": "continuous_pixel_xy_top_left_corner"},
        "features": [{"feature_id": f"anon-{i}", "geometry": mapping(geometry), "source_ids": ["private-source"]}
                     for i, geometry in enumerate(geometries or [box(10, 10, 20, 20)])],
    }


def execute(assets, body, image="data/post.png"):
    path = assets.resolve("data/footprints.json")
    path.write_text(json.dumps(body))
    return api.execute({"inputs": [{"path": image}], "footprints": {"path": "data/footprints.json"}}, assets=assets)


def artifact(assets, response, role):
    return assets.resolve(next(row["path"] for row in response["artifacts"] if row["role"] == role))


def test_png_pixel_layer_scores_and_preserves_frame_and_complete_artifacts(assets, monkeypatch):
    # Catches the old unconditional CRS rejection and accidental summary-only output.
    monkeypatch.setenv("RS_TOOL_PREVIEW_LIMIT", "1")
    response = execute(assets, layer_body([box(10, 10, 20, 20), box(30, 20, 40, 30)]))
    assert response["status"] == "success", response
    assert response["model"]["model_id"] == api.MODEL_ID
    assert response["runtime"]["device_actual"] == "cpu"
    result = response["result"]
    assert result["coordinate_space"] == "pixel"
    assert result["reference_path"] == "data/post.png"
    assert result["image"]["source_crs"] is None
    assert result["image"]["source_crs_wkt"] is None
    assert result["image"]["affine"] is None
    assert result["footprints"]["feature_crs"] is None
    assert result["scored_count"] == 2
    assert result["returned_count"] == 1 and result["preview_truncated"]
    full = json.loads(artifact(assets, response, "predictions").read_text())
    assert len(full["result"]["buildings"]) == 2
    pixel = json.loads(artifact(assets, response, "predictions_layer").read_text())
    assert pixel["frame"] == layer_body()["frame"]
    assert len(pixel["predictions"]) == 2
    assert pixel["predictions"][0]["geometry"] == json.loads(json.dumps(mapping(box(10, 10, 20, 20))))
    assert "private-source" not in json.dumps(pixel)
    assert not any(row["role"] == "predictions_gpkg" for row in response["artifacts"])
    rows = list(csv.DictReader(artifact(assets, response, "predictions_csv").open()))
    assert len(rows) == 2 and rows[0]["footprint_id"] == "anon-0"
    assert "geometry" not in rows[0] and "source_ids" not in rows[0]
    assert artifact(assets, response, "preview").stat().st_size > 0


@pytest.mark.parametrize("mutation", ["binding", "crs", "unknown", "nan", "duplicate", "malformed", "single-point-line", "z", "invalid", "open-ring", "nested-point"])
def test_pixel_layer_rejects_ambiguous_or_malformed_coordinates(assets, mutation):
    # Catches accepting unbound coordinates, leaking unknown properties, and silently fixing bad geometry.
    body = layer_body([box(10, 10, 20, 20), box(30, 30, 40, 40)])
    if mutation == "binding":
        body["frame"]["reference_path"] = "data/other.png"
    elif mutation == "crs":
        body["frame"]["crs"] = "EPSG:4326"
    elif mutation == "unknown":
        body["features"][0]["properties"] = {"private_label": 4}
    elif mutation == "nan":
        body["features"][0]["geometry"] = {"type": "Point", "coordinates": [float("nan"), 1]}
    elif mutation == "duplicate":
        body["features"].append(copy.deepcopy(body["features"][0]))
    elif mutation == "malformed":
        body["features"][0]["geometry"] = {"type": "Polygon", "coordinates": [[1, 2]]}
    elif mutation == "single-point-line":
        body["features"][0]["geometry"] = {"type": "LineString", "coordinates": [[1, 2]]}
    elif mutation == "nested-point":
        body["features"][0]["geometry"] = {"type": "Point", "coordinates": [[1, 2]]}
    elif mutation == "z":
        body["features"][0]["geometry"] = {"type": "Point", "coordinates": [1, 2, 3]}
    elif mutation == "open-ring":
        body["features"][0]["geometry"] = {"type": "Polygon", "coordinates": [[[0, 0], [10, 0], [10, 10], [0, 10]]]}
    else:
        body["features"][0]["geometry"] = mapping(Polygon([(1, 1), (10, 10), (1, 10), (10, 1)]))
    response = execute(assets, body)
    assert response["status"] == "error"
    assert response["error"]["code"] == "INVALID_INPUT"
    assert not assets.roots["outputs"].exists()


def test_plain_unreferenced_vector_is_rejected(assets):
    body = {"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {},
              "geometry": mapping(box(10, 10, 20, 20))}]}
    response = execute(assets, body)
    assert response["status"] == "error"
    assert response["error"]["code"] == "INVALID_INPUT"


def test_holes_multipolygons_boundary_and_nonpolygon_skips(assets):
    from shapely.geometry import GeometryCollection, LineString, MultiPolygon, Point
    hole = Polygon([(10, 10), (20, 10), (20, 20), (10, 20)],
                   [[(12, 12), (12, 18), (18, 18), (18, 12)]])
    multi = MultiPolygon([box(30, 10, 35, 15), box(40, 10, 45, 15)])
    response = execute(assets, layer_body([hole, multi, box(-5, 20, 5, 30), box(110, 10, 120, 20),
                                         box(1, 1, 2, 2), Point(5, 5), box(0, 0, 5, 6),
                                         GeometryCollection([LineString([(1, 1), (2, 2)])])]))
    assert response["status"] == "success", response
    rows = response["result"]["buildings"]
    assert rows[0]["area_pixels"] == 64
    assert rows[1]["area_pixels"] == 50
    assert rows[1]["geometry_bbox_pixels"] == [30, 10, 45, 15]
    assert rows[2]["status"] == "scored" and rows[2]["geometry_bbox_pixels"] == [-5, 20, 5, 30]
    assert "outside" in rows[3]["skip_reason"]
    assert "smaller" in rows[4]["skip_reason"]
    assert "unsupported" in rows[5]["skip_reason"]
    assert rows[6]["status"] == "scored" and rows[6]["area_pixels"] == 30
    assert "unsupported" in rows[7]["skip_reason"]
    assert response["result"]["scored_count"] == 4


def test_no_usable_polygon_is_not_a_successful_empty_inference(assets):
    from shapely.geometry import Point
    response = execute(assets, layer_body([Point(2, 3), box(1, 1, 2, 2)]))
    assert response["status"] == "error"
    assert response["error"]["code"] == "INVALID_INPUT"
    assert not assets.roots["outputs"].exists()


@pytest.mark.parametrize("empty_geometry", [
    {"type": "Point", "coordinates": []},
    {"type": "GeometryCollection", "geometries": [{"type": "Point", "coordinates": []}]},
])
def test_scored_polygon_and_empty_point_preserve_complete_pixel_layer(assets, empty_geometry):
    # Empty Point is a valid skipped feature; Shapely.mapping cannot serialize it.
    body = layer_body([box(10, 10, 20, 20), box(30, 30, 40, 40)])
    body["features"][1]["geometry"] = empty_geometry
    response = execute(assets, body)
    assert response["status"] == "success", response
    result = response["result"]
    assert result["total_count"] == 2
    assert result["scored_count"] == 1
    assert result["skipped_count"] == 1
    assert result["buildings"][1]["status"] == "skipped"
    assert "empty" in result["buildings"][1]["skip_reason"]
    pixel = json.loads(artifact(assets, response, "predictions_layer").read_text())
    assert pixel["frame"] == body["frame"]
    assert len(pixel["predictions"]) == 2
    assert pixel["predictions"][1]["geometry"] == empty_geometry
    assert pixel["predictions"][1]["footprint_id"] == "anon-1"
    assert pixel["predictions"][1]["status"] == "skipped"


def test_georeferenced_raster_retains_map_gpkg_reprojection_and_no_private_properties(assets):
    transform = Affine(2, 0, 100, 0, -2, 200)
    with rasterio.open(assets.resolve("data/post.tif"), "w", driver="GTiff", width=100, height=80,
                       count=3, dtype="uint8", crs="EPSG:3857", transform=transform) as dst:
        dst.write(np.full((3, 80, 100), 100, dtype=np.uint8))
    layer = gpd.GeoDataFrame({"footprint_id": ["anon-map"], "private_label": ["secret"]},
                             geometry=[box(120, 160, 140, 180)], crs="EPSG:3857").to_crs(4326)
    layer.to_file(assets.resolve("data/buildings.gpkg"), driver="GPKG")
    response = api.execute({"inputs": [{"path": "data/post.tif"}],
                            "footprints": {"path": "data/buildings.gpkg"}}, assets=assets)
    assert response["status"] == "success", response
    assert response["result"]["coordinate_space"] == "map"
    row = response["result"]["buildings"][0]
    assert row["geometry_bbox_pixels"] == [10, 10, 20, 20]
    assert row["area_pixels"] == pytest.approx(100)
    output = gpd.read_file(artifact(assets, response, "predictions_gpkg"))
    assert output.crs.to_epsg() == 4326
    assert output.geometry.iloc[0].equals_exact(layer.geometry.iloc[0], 1e-10)
    assert "private_label" not in output.columns
    assert "secret" not in artifact(assets, response, "predictions_csv").read_text()


def test_crop_keeps_32_pixel_context_and_clips_to_real_image(assets, monkeypatch):
    class CropGuardEngine(TinyEngine):
        def predict(self, crops):
            if [crop.shape for crop in crops] != [(52, 52, 3), (62, 37, 3)]:
                raise ValueError("Crop extent differs from the independently calculated context and clipping")
            return super().predict(crops)
    monkeypatch.setattr(api, "DamageTriageEngine", CropGuardEngine)
    response = execute(assets, layer_body([box(10, 10, 20, 20), box(-5, 20, 5, 30)]))
    assert response["status"] == "success", response
    assert response["result"]["scored_count"] == 2


@pytest.mark.parametrize("location", ["top", "frame", "geometry"])
def test_pixel_layer_unknown_fields_are_not_silently_ignored(assets, location):
    body = layer_body()
    target = body if location == "top" else body["frame"] if location == "frame" else body["features"][0]["geometry"]
    target["private_annotation"] = "hidden"
    response = execute(assets, body)
    assert response["status"] == "error" and response["error"]["code"] == "INVALID_INPUT"


def test_unreferenced_shapefile_is_rejected_even_with_georeferenced_image(assets):
    with rasterio.open(assets.resolve("data/post.tif"), "w", driver="GTiff", width=100, height=80,
                       count=3, dtype="uint8", crs="EPSG:3857", transform=Affine(2, 0, 100, 0, -2, 200)) as dst:
        dst.write(np.full((3, 80, 100), 100, dtype=np.uint8))
    # A Shapefile without a .prj has no default coordinate reference system.
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        gpd.GeoDataFrame(geometry=[box(120, 160, 140, 180)]).to_file(assets.resolve("data/plain.shp"))
    response = api.execute({"inputs": [{"path": "data/post.tif"}], "footprints": {"path": "data/plain.shp"}}, assets=assets)
    assert response["status"] == "error" and response["error"]["code"] == "INVALID_INPUT"


def test_accepts_external_absolute_image_and_normalizes_pixel_frame_reference(assets, tmp_path):
    external_img = tmp_path / "external-post.png"
    external_img.write_bytes(assets.resolve("data/post.png").read_bytes())
    footprints = tmp_path / "external-footprints.json"
    footprints.write_text(json.dumps(layer_body()))
    # Image passed as unprefixed "post.png", pixel layer frame references "data/post.png"
    response = api.execute(
        {"inputs": [{"path": "post.png"}], "footprints": {"path": str(footprints)}},
        assets=assets,
    )
    assert response["status"] == "success", response
    assert response["runtime"]["device_actual"] == "cpu"
    # Image passed as external absolute path, pixel layer frame references the exact same external absolute path
    ext_body = layer_body()
    ext_body["frame"]["reference_path"] = str(external_img)
    footprints.write_text(json.dumps(ext_body))
    ext_resp = api.execute(
        {"inputs": [{"path": str(external_img)}], "footprints": {"path": str(footprints)}},
        assets=assets,
    )
    assert ext_resp["status"] == "success", ext_resp
