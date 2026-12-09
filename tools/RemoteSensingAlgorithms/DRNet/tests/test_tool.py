import json
import threading
from pathlib import Path

import numpy as np
import pytest
import rasterio
import torch
from affine import Affine
from rasterio.control import GroundControlPoint
from rasterio.crs import CRS

from drnet_tool.images import RasterSource, box_polygon
from drnet_tool.runtime import Detector, InferenceCancelled, ROOT, select_device
from drnet_tool.taxonomy import CLASSES, FINE_TO_COARSE, PARENTS


def write_raster(path, width=48, height=40, count=3, dtype="uint8", crs=None,
                 transform=Affine(2, 0, 100, 0, -2, 200), nodata=None):
    pixels = np.full((count, height, width), 128, dtype=dtype)
    with rasterio.open(path, "w", driver="GTiff", width=width, height=height,
                       count=count, dtype=dtype, crs=crs, transform=transform, nodata=nodata) as ds:
        ds.write(pixels)
    return path


def empty_predictions():
    return [np.empty((0, 6), dtype=np.float32) for _ in CLASSES]


@pytest.mark.parametrize("length", [1, 512, 1024, 1025, 1848, 10000])
def test_native_window_coverage(length):
    from mmrotate.core.patch.split import slide_window
    positions = slide_window(length, 1024, [1024], [824])[:, 0].tolist()
    assert len(positions) == len(set(positions))
    assert positions[0] == 0 and positions[-1] + 1024 >= length
    assert all(b - a <= 824 for a, b in zip(positions, positions[1:]))


def test_native_inverse_groups_and_presentation_parents_are_independent():
    from mmrotate.core.bbox.label_convert import convert_label, convert_label_inverse
    from mmrotate.datasets.fair import FAIR1MDataset
    assert tuple(FAIR1MDataset.CLASSES) == CLASSES
    inverse = [list(convert_label_inverse(i)) for i in range(5)]
    assert inverse == [list(range(a, b)) for a, b in ((0, 11), (11, 20), (20, 30), (30, 34), (33, 37))]
    assert 33 in inverse[3] and 33 in inverse[4]
    assert convert_label(torch.arange(38)).tolist() == [*FINE_TO_COARSE, 5]
    assert [len(p["class_ids"]) for p in PARENTS] == [11, 9, 10, 4, 3]


@pytest.mark.parametrize("dtype,count", [("uint8", 3), ("uint16", 3), ("uint8", 4), ("uint8", 1)])
@pytest.mark.parametrize("extension", [".tif", ".asset"])
def test_native_decoder_acceptance_and_pixel_equivalence(tmp_path, dtype, count, extension):
    import mmcv
    image = write_raster(tmp_path / ("image" + extension), dtype=dtype, count=count)
    expected = mmcv.imread(str(image))
    with RasterSource(image) as source:
        np.testing.assert_array_equal(source.image, expected)
        assert source.metadata["dtype"] == str(expected.dtype)
        assert source.metadata["source"]["band_count"] == count
        assert source.metadata["source"]["dtypes"] == [dtype] * count


def test_corrupt_image_fails_in_decoder(tmp_path):
    import mmcv
    image = tmp_path / "invalid.tif"
    image.write_bytes(b"not an image")
    assert mmcv.imread(str(image)) is None
    with pytest.raises(ValueError, match="decoded"):
        with RasterSource(image):
            pass


def test_affine_rotation_shear_and_projected_reprojection(tmp_path):
    transform = Affine(2, 0.4, 500000, 0.3, -2, 3300000)
    image = write_raster(tmp_path / "projected.tif", crs="EPSG:32650", transform=transform)
    with RasterSource(image) as source:
        ring = box_polygon([15, 12, 8, 4, 0.3])
        projected, geo = source.geometry(ring)
        np.testing.assert_allclose(projected["coordinates"][0][0], transform * tuple(ring[0]))
        from rasterio.warp import transform as project_points
        xs, ys = zip(*projected["coordinates"][0])
        lon, lat = project_points("EPSG:32650", "EPSG:4326", xs, ys)
        # GeoJSON may reverse winding; compare corresponding vertex sets.
        actual = sorted(map(tuple, geo["coordinates"][0][:-1]))
        expected = sorted(zip(lon[:-1], lat[:-1]))
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-8)
        assert all(116 < point[0] < 118 and 29 < point[1] < 31 for point in actual)


def test_rgb_channel_order_nodata_is_metadata_only(tmp_path):
    image = write_raster(tmp_path / "rgb.tif", nodata=0)
    with rasterio.open(image, "r+") as ds:
        pixels = np.zeros((3, 40, 48), dtype="uint8")
        pixels[:, 4, 5] = [10, 20, 30]
        ds.write(pixels)
    with RasterSource(image) as source:
        assert not source.georeferenced
        assert source.image[4, 5].tolist() == [30, 20, 10]
        assert source.metadata["source"]["valid_pixels"] == 1
        assert any("SOURCE_INVALID_PIXELS" in warning for warning in source.warnings)


def test_gcp_only_retains_pixel_input(tmp_path):
    image = write_raster(tmp_path / "gcp.tif")
    with rasterio.open(image, "r+") as ds:
        ds.gcps = ([GroundControlPoint(row=0, col=0, x=120, y=30),
                    GroundControlPoint(row=0, col=48, x=121, y=30),
                    GroundControlPoint(row=40, col=0, x=120, y=29)], CRS.from_epsg(4326))
    with RasterSource(image) as source:
        assert not source.georeferenced and source.image is not None
        assert "GCP/RPC" in source.metadata["georeference_note"]


def test_invalid_affine_retains_pixel_input(tmp_path):
    image = write_raster(tmp_path / "singular.tif", crs="EPSG:4326", transform=Affine(1, 1, 120, 1, 1, 30))
    with RasterSource(image) as source:
        assert not source.georeferenced and source.image is not None
        assert "Invalid affine" in source.metadata["georeference_note"]


def test_invalid_geographic_coordinates_are_not_exported(tmp_path):
    image = write_raster(tmp_path / "bad_latitude.tif", crs="EPSG:4326")
    with RasterSource(image) as source:
        with pytest.raises(ValueError, match="WGS84"):
            source.geometry(box_polygon([2, 2, 1, 1, 0]))


class RecordingModel(torch.nn.Module):
    """Exercise the real native pipeline with controlled model predictions."""
    def __init__(self, prediction):
        super().__init__()
        from mmcv import Config
        self.anchor = torch.nn.Parameter(torch.zeros(1))
        self.cfg = Config.fromfile(str(ROOT / "configs/drnet.py"))
        self.prediction = prediction
        self.inputs = []

    def forward(self, img, img_metas, **kwargs):
        self.inputs.append(img[0].detach().cpu().clone())
        return [[boxes.copy() for boxes in self.prediction] for _ in img_metas[0]]


def fake_detector(monkeypatch, prediction):
    detector = Detector()
    detector.model = RecordingModel(prediction)
    monkeypatch.setattr(detector, "_get_model", lambda device, _, **__: detector.model.to(device))
    return detector


def test_empty_outputs_remain_successful_and_isolated(tmp_path, monkeypatch):
    image = write_raster(tmp_path / "source.tif", crs="EPSG:4326", transform=Affine(.00001, 0, 120, 0, -.00001, 30))
    detector = fake_detector(monkeypatch, empty_predictions())
    first = detector.detect(str(image), "cpu", output_dir=str(tmp_path), visualize=True)
    second = detector.detect(str(image), "cpu", output_dir=str(tmp_path), visualize=False)
    assert first["total_count"] == 0 and first["status"] == "success"
    assert first["run_id"] != second["run_id"]
    assert second["artifacts"]["visualization"] is None
    assert json.loads(Path(first["artifacts"]["geojson"]).read_text())["features"] == []
    assert Path(first["artifacts"]["visualization"]).is_file()


def test_nodata_and_padding_do_not_filter_native_detections(tmp_path, monkeypatch):
    image = write_raster(tmp_path / "nodata.tif", nodata=128)
    prediction = empty_predictions()
    prediction[0] = np.array([[5, 4, 2, 2, 0, .9], [100, 100, 2, 2, 0, .01]], dtype=np.float32)
    detector = fake_detector(monkeypatch, prediction)
    summary = detector.detect(str(image), "cpu", output_dir=str(tmp_path), visualize=False)
    assert summary["inferred_tiles"] == 1 and summary["skipped_nodata_tiles"] == 0
    assert summary["total_count"] == 2
    native = json.loads(Path(summary["artifacts"]["native_predictions"]).read_text())
    assert native == [boxes.tolist() for boxes in prediction]
    assert summary["image"]["source"]["valid_pixels"] == 0


def test_optional_metadata_failure_keeps_decoded_pixels(tmp_path, monkeypatch):
    image = write_raster(tmp_path / "image.tif")
    import mmcv
    expected = mmcv.imread(str(image))
    def unavailable(*args, **kwargs):
        raise OSError("metadata reader unavailable")
    monkeypatch.setattr(rasterio, "open", unavailable)
    with RasterSource(image) as source:
        np.testing.assert_array_equal(source.image, expected)
        assert not source.georeferenced and source.metadata["source"] is None
        assert any("GEOREFERENCE_UNAVAILABLE" in item for item in source.warnings)


def test_geographic_failure_retains_all_native_pixel_results(tmp_path, monkeypatch):
    image = write_raster(tmp_path / "bad_latitude.tif", crs="EPSG:4326")
    prediction = empty_predictions()
    prediction[0] = np.array([[2, 2, 1, 1, 0, .9]], dtype=np.float32)
    summary = fake_detector(monkeypatch, prediction).detect(str(image), "cpu", output_dir=str(tmp_path), visualize=False)
    assert summary["total_count"] == 1 and not summary["image"]["georeferenced"]
    assert summary["artifacts"]["geojson"] is None
    assert any("Geographic transformation failed" in item for item in summary["warnings"])
    native = json.loads(Path(summary["artifacts"]["native_predictions"]).read_text())
    assert native == [boxes.tolist() for boxes in prediction]


def test_native_json_and_public_contract_preserve_every_prediction(tmp_path, monkeypatch):
    from drnet_tool import api
    from rs_tool_contracts.paths import AssetPaths
    image = write_raster(tmp_path / "scene.asset", count=4)
    prediction = empty_predictions()
    prediction[0] = np.array([[100, 100, 2, 2, 0, .01]], dtype=np.float32)
    prediction[33] = np.array([[5, 4, 2, 2, 0, .9]], dtype=np.float32)
    monkeypatch.setattr(api, "DETECTOR", fake_detector(monkeypatch, prediction))
    assets = AssetPaths(ROOT.parents[2], tmp_path, tmp_path / "results")
    monkeypatch.setenv("RS_TOOL_DEVICE", "cpu")
    monkeypatch.setenv("RS_TOOL_PREVIEW_LIMIT", "1")
    body = api.OPERATION.execute({"inputs": [{"path": "data/scene.asset"}], "visualize": False}, assets=assets)
    assert body.status == "success" and body.tool_version == "4.0.0"
    assert body.result.total_count == 2 and body.result.returned_count == 1
    assert body.result.image.source.band_count == 4
    native = json.loads(assets.resolve(next(a.path for a in body.artifacts if a.role == "native_predictions")).read_text())
    assert native == [boxes.tolist() for boxes in prediction]
    full = json.loads(assets.resolve(next(a.path for a in body.artifacts if a.role == "predictions")).read_text())
    structured = sorted((d["class_id"], *d["bbox_cxcywha"], d["score"]) for d in full["result"]["detections"])
    assert structured == sorted((label, *row) for label, rows in enumerate(native) for row in rows)
    assert body.model is not None and body.model.model_id == "drnet-oriented-objects-v1"
    assert body.runtime is not None and body.runtime.device_actual == "cpu"
    assert body.result.label_set_id == "aerial-object-types-v1"
    assert all(row["label_id"].startswith("aerial-object-types-v1.") for row in full["result"]["detections"])
    assert "training_source" not in json.dumps(body.model_dump())
    assert "fair1m" not in ''.join(p.read_text().lower() for p in (tmp_path / "results").rglob("*.json"))

    external = write_raster(tmp_path.parent / "external_scene.asset", count=4)
    ext_body = api.OPERATION.execute({"inputs": [{"path": str(external)}], "visualize": False}, assets=assets)
    assert ext_body.status == "success" and ext_body.result.image.path == str(external)


@pytest.mark.parametrize("error_kind", ["cancelled", "failure"])
def test_partial_public_artifacts_do_not_restore_private_metadata(tmp_path, monkeypatch, error_kind):
    from drnet_tool import api
    from drnet_tool import runtime
    from rs_tool_contracts.paths import AssetPaths
    write_raster(tmp_path / "scene.tif", crs="EPSG:4326",
                 transform=Affine(.00001, 0, 120, 0, -.00001, 30))
    predictions = empty_predictions()
    predictions[11] = np.array([[20, 20, 10, 5, .2, .9]], dtype=np.float32)
    monkeypatch.setattr(api, "DETECTOR", fake_detector(monkeypatch, predictions))
    original = runtime.write_json

    def interrupted(path, body):
        original(path, body)
        if Path(path).name == "predictions.json":
            assert set(body) == {"detections", "windows"}
            if error_kind == "cancelled":
                raise InferenceCancelled("Operation cancelled")
            raise RuntimeError("private internal implementation failure")

    monkeypatch.setattr(runtime, "write_json", interrupted)
    assets = AssetPaths(ROOT.parents[2], tmp_path, tmp_path / "results")
    monkeypatch.setenv("RS_TOOL_DEVICE", "cpu")
    body = api.OPERATION.execute({"inputs": [{"path": "data/scene.tif"}],
                                 "visualize": False}, assets=assets)
    assert body.status == ("cancelled" if error_kind == "cancelled" else "error")
    assert not list((tmp_path / "results").rglob("summary.json"))
    artifacts = list((tmp_path / "results").rglob("*.json")) + list((tmp_path / "results").rglob("*.geojson"))
    assert not any(p.name == "predictions.json" for p in artifacts)
    for path in artifacts:
        text = path.read_text().lower()
        for source in ("fair1m", "training_source", "private internal implementation"):
            assert source not in text


def test_nonempty_geographic_artifacts_and_bounded_mcp_preview(tmp_path, monkeypatch):
    image = write_raster(tmp_path / "ships.tif", width=1024, crs="EPSG:4326",
                         transform=Affine(.00001, 0, 120, 0, -.00001, 30))
    predictions = empty_predictions()
    predictions[11] = np.array([[20 + 30 * i, 20, 10, 5, .2, .9 - .01 * i] for i in range(23)], dtype=np.float32)
    detector = fake_detector(monkeypatch, predictions)
    summary = detector.detect(str(image), "cpu", output_dir=str(tmp_path), visualize=False)
    assert summary["total_count"] == 23 and len(summary["detections_preview"]) == 20
    assert summary["preview_truncated"] and summary["parent_counts"] == {"ship": 23}
    complete = json.loads(Path(summary["artifacts"]["predictions_json"]).read_text())
    geojson = json.loads(Path(summary["artifacts"]["geojson"]).read_text())
    assert len(complete["detections"]) == len(geojson["features"]) == 23
    first = complete["detections"][0]
    assert first["parent_evidence"] == "fixed_ontology_mapping"
    assert geojson["features"][0]["id"] == first["object_id"]
    assert first["geometry_wgs84"]["type"] == "Polygon"


def test_cancellation_releases_lock_and_does_not_publish_success(tmp_path, monkeypatch):
    image = write_raster(tmp_path / "wide.tif", width=1848)
    detector = fake_detector(monkeypatch, empty_predictions())
    cancelled = threading.Event()
    original = detector.model.forward
    def predict(*args, **kwargs):
        cancelled.set()
        return original(*args, **kwargs)
    monkeypatch.setattr(detector.model, "forward", predict)
    with pytest.raises(InferenceCancelled):
        detector.detect(str(image), "cpu", output_dir=str(tmp_path), visualize=False, cancel=cancelled)
    assert not detector._lock.locked()
    assert not list(tmp_path.glob("*/summary.json"))
    status = json.loads(next(tmp_path.glob("*/status.json")).read_text())
    assert status["status"] == "cancelled"


def test_explicit_unavailable_gpu_is_not_silently_changed(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert str(select_device("auto")) == "cpu"
    with pytest.raises(ValueError, match="unavailable"):
        select_device("cuda:0")
    with pytest.raises(ValueError, match="device must"):
        select_device("cuda")


@pytest.mark.parametrize("cancel_at", ["native_predictions.json", "predictions.json", "summary.json"])
def test_cancel_during_artifact_publication_removes_success_summary(tmp_path, monkeypatch, cancel_at):
    import drnet_tool.runtime as runtime
    image = write_raster(tmp_path / "rgb.tif")
    detector = fake_detector(monkeypatch, empty_predictions())
    cancelled = threading.Event()
    original = runtime.write_json
    def write_and_cancel(path, value):
        original(path, value)
        if Path(path).name == cancel_at:
            cancelled.set()
    monkeypatch.setattr(runtime, "write_json", write_and_cancel)
    with pytest.raises(InferenceCancelled):
        detector.detect(str(image), "cpu", output_dir=str(tmp_path), visualize=False, cancel=cancelled)
    assert not list(tmp_path.glob("*/summary.json"))
    assert json.loads(next(tmp_path.glob("*/status.json")).read_text())["status"] == "cancelled"


@pytest.mark.parametrize("device_name", ["cpu", "cuda:0"])
def test_real_rotated_operators(device_name):
    if device_name.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("GPU validation requires host NVIDIA access")
    from mmcv.ops import RoIAlignRotated, box_iou_rotated, nms_rotated
    device = torch.device(device_name)
    boxes = torch.tensor([[32, 32, 16, 10, 0], [32, 32, 16, 10, 0], [80, 80, 10, 10, .1]], dtype=torch.float32, device=device)
    scores = torch.tensor([.9, .8, .7], device=device)
    torch.testing.assert_close(box_iou_rotated(boxes, boxes).diag(), torch.ones(3, device=device))
    assert nms_rotated(boxes, scores, .1)[1].tolist() == [0, 2]
    features = torch.arange(512, dtype=torch.float32, device=device).reshape(1, 2, 16, 16)
    rois = torch.tensor([[0, 8, 8, 4, 4, .1]], dtype=torch.float32, device=device)
    op = RoIAlignRotated((7, 7), spatial_scale=1, sampling_ratio=2, clockwise=True)
    result = op(features, rois)
    assert result.shape == (1, 2, 7, 7) and result.device == device
    torch.testing.assert_close(result.cpu(), op(features.cpu(), rois.cpu()), rtol=1e-4, atol=1e-4)


def test_strict_checkpoint_and_transport_class_mask():
    from mmcv import ConfigDict
    detector = Detector()
    model = detector._get_model(torch.device("cpu"), .001)
    assert detector.checkpoint_info["strict"] and detector.checkpoint_info["state_dict_keys"] == 370
    assert model.cfg.model.backbone.init_cfg is None
    rois = torch.tensor([[0, 32, 32, 16, 10, 0]], dtype=torch.float32)
    coarse = torch.tensor([[-20., -20., -20., -20., 20., -20.]])
    fine = torch.full((1, 38), -20.)
    fine[0, 33], fine[0, 34] = 14., 10.
    cfg = ConfigDict(score_thr=.001, nms=ConfigDict(iou_thr=.1), max_per_img=2000)
    boxes, labels = model.roi_head.bbox_head.get_bbox(rois, coarse, fine, torch.zeros((1, 5)), (128, 128, 3), 1., cfg=cfg)
    assert labels.tolist() == [33, 34]  # Preserve the local source repository's inverse mask.
    assert boxes.shape == (2, 6)
    empty_boxes, empty_labels = model.roi_head.bbox_head.get_bbox(rois[:0], coarse[:0], fine[:0], torch.zeros((0, 5)), (128, 128, 3), 1., cfg=cfg)
    assert empty_boxes.shape == (0, 6) and empty_labels.numel() == 0


def test_model_cache_tracks_manifest_content_and_repository(tmp_path, monkeypatch):
    import hashlib
    from types import SimpleNamespace
    import mmrotate.models

    content = b"verified detector fixture"
    manifest = {"file": "model.pth", "bytes": len(content),
                "sha256": hashlib.sha256(content).hexdigest(), "state_dict_keys": 1}
    repositories = [tmp_path / name for name in ("deployment one", "deployment two")]
    for repo in repositories:
        weights = repo / "RS-Weights/DRNet"
        weights.mkdir(parents=True)
        (weights / "model.pth").write_bytes(content)
        (weights / "manifest.json").write_text(json.dumps(manifest))
    loads = []

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.roi_head = SimpleNamespace(test_cfg=SimpleNamespace(score_thr=0))

        def load_state_dict(self, state, strict):
            assert strict and set(state) == {"parameter"}

    def load(path, **kwargs):
        loads.append(path)
        return {"state_dict": {"parameter": torch.tensor(1.)}}

    monkeypatch.setattr(mmrotate.models, "build_detector", lambda _: Model())
    monkeypatch.setattr(torch, "load", load)
    detector = Detector()
    first = detector._get_model(torch.device("cpu"), .05, repo=repositories[0])
    assert detector._get_model(torch.device("cpu"), .05, repo=repositories[0]) is first
    assert detector.model_loads == 1
    path = repositories[0] / "RS-Weights/DRNet/manifest.json"
    path.write_text(path.read_text() + "\n")
    assert detector._get_model(torch.device("cpu"), .05, repo=repositories[0]) is not first
    assert detector.model_loads == 2
    detector._get_model(torch.device("cpu"), .05, repo=repositories[1])
    assert detector.model_loads == 3
    assert [path.parent for path in loads] == [repo / "RS-Weights/DRNet" for repo in (repositories[0], repositories[0], repositories[1])]
    from rs_tool_contracts.execution import ToolFailure
    (repositories[1] / "RS-Weights/DRNet/model.pth").write_bytes(b"invalid")
    with pytest.raises(ToolFailure) as error:
        detector._get_model(torch.device("cpu"), .05, repo=repositories[1])
    assert error.value.info.code == "MODEL_ASSET_ERROR"
