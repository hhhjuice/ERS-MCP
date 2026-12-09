"""Strict contract, numerical semantics and real CPU regression tests."""
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import rasterio
from rasterio.enums import ColorInterp
from rasterio.transform import from_origin

from rs_tool_contracts.paths import AssetPaths, method_weights_dir
from roofmapnet_tool.api import OPERATION
from roofmapnet_tool.runtime import ROOT, decode_lines


@pytest.fixture
def assets(tmp_path, monkeypatch):
    monkeypatch.setenv("RS_TOOL_DEVICE", "cpu")
    data = tmp_path / "data"
    data.mkdir()
    return AssetPaths(repo=ROOT.parents[2], data=data, outputs=tmp_path / "outputs")


def image(assets, name="crop.tif", shape=(512, 512), count=3, dtype="uint8", mask=None):
    path = assets.resolve("data/" + name)
    with rasterio.open(path, "w", driver="GTiff", height=shape[0], width=shape[1], count=count,
                       dtype=dtype, transform=from_origin(100, 200, 1, 1), crs="EPSG:32650") as target:
        target.write(np.full((count, *shape), 127, dtype=dtype))
        if count == 3:
            target.colorinterp = (ColorInterp.red, ColorInterp.green, ColorInterp.blue)
        if mask is not None:
            target.write_mask(mask)
    return "data/" + name


def test_exact_empty_sentinel_and_official_valid_truncation():
    lines = np.zeros((2500, 2, 2))
    scores = np.zeros(2500)
    assert len(decode_lines(lines, scores)[0]) == 0
    valid = np.array([[[1., 2.], [3., 4.]], [[5., 6.], [7., 8.]]])
    result, actual = decode_lines(np.concatenate([valid, valid]), np.array([.8, .7, .8, .7]))
    np.testing.assert_array_equal(result, valid)
    np.testing.assert_array_equal(actual, [.8, .7])
    # A low-score degenerate line alone is not the exact model sentinel.
    assert len(decode_lines(np.zeros((1, 2, 2)), np.array([.2]))[0]) == 1
    with pytest.raises(Exception, match="non-finite"):
        decode_lines(valid * np.nan, np.array([.8, .7]))


@pytest.mark.parametrize("shape,count,dtype", [((256, 256), 3, "uint8"), ((512, 511), 3, "uint8"),
    ((512, 512), 1, "uint8"), ((512, 512), 4, "uint8"), ((512, 512), 3, "uint16")])
def test_rejects_input_before_model(assets, shape, count, dtype):
    reference = image(assets, shape=shape, count=count, dtype=dtype)
    with patch("roofmapnet_tool.api.RoofStructureExtractor", side_effect=AssertionError("model loaded")):
        response = OPERATION.execute({"inputs": [{"path": reference}]}, assets=assets)
    assert response.error.code == "INVALID_INPUT"


@pytest.mark.parametrize("updates", [{"batch_size": -1}, {"batch_size": 0}, {"batch_size": True},
    {"batch_size": "4"}, {"images": ["data/crop.tif"]}, {"unknown": 1}, {"device": "cuda"}])
def test_rejects_invalid_parameters(assets, updates):
    response = OPERATION.execute({"inputs": [{"path": "data/crop.tif"}], **updates}, assets=assets)
    assert response.error.code == "INVALID_INPUT"


def test_all_nodata_skips_model_and_preserves_metadata(assets):
    reference = image(assets, mask=np.zeros((512, 512), dtype=np.uint8))
    with patch("roofmapnet_tool.api.RoofStructureExtractor", side_effect=AssertionError("model loaded")):
        response = OPERATION.execute({"inputs": [{"path": reference}]}, assets=assets)
    assert response.status == "success"
    assert response.result.total_count == 0
    assert response.result.images[0].observation_status == "unobservable"
    assert response.result.images[0].source_crs == "EPSG:32650"
    assert response.result.images[0].affine == [1., 0., 100., 0., -1., 200.]
    status = json.loads(assets.resolve(response.artifacts[0].path).with_name("status.json").read_text())
    assert status["status"] == "success"


def test_partial_nodata_rejected(assets):
    mask = np.full((512, 512), 255, dtype=np.uint8)
    mask[0, 0] = 0
    response = OPERATION.execute({"inputs": [{"path": image(assets, mask=mask)}]}, assets=assets)
    assert response.error.code == "INVALID_INPUT"
    assert "ROI" in response.error.message


def test_coordinates_preview_and_complete_artifacts(assets, monkeypatch):
    from roofmapnet_tool import api
    reference = image(assets)
    class Engine:
        def extract_arrays(self, arrays, batch_size, cancel):
            return [{"endpoints_pixels": np.array([[[8., 4.], [16., 12.]]]), "scores": [.75]} for _ in arrays]
    root = method_weights_dir("RoofMapNet", repo=assets.roots["repo"])
    cache_key = ("cpu", str(root), api.digest(root / "manifest.json"))
    with patch.dict(api._EXTRACTORS, {cache_key: Engine()}, clear=True), patch("roofmapnet_tool.api.verify_weights", return_value={"roof_structure": Path("unused")}):
        for limit in (0, 1, 100):
            monkeypatch.setenv("RS_TOOL_PREVIEW_LIMIT", str(limit))
            response = OPERATION.execute({"inputs": [{"path": reference}]}, assets=assets)
            assert response.status == "success"
            assert response.model is not None and response.model.model_id == api.MODEL_ID
            assert response.runtime is not None and response.runtime.device_actual == "cpu"
            assert response.result.total_count == 1
            assert response.result.returned_count == min(limit, 1)
            full = json.loads(assets.resolve(response.artifacts[0].path).read_text())
            assert full["result"]["lines"][0]["endpoints_pixels"] == [[8., 4.], [16., 12.]]
            assert full["result"]["images"][0]["result_count"] == 1


def test_runtime_heatmap_xy_conversion():
    import torch
    from roofmapnet_tool.runtime import RoofStructureExtractor
    from roofmapnet.config import M
    M.image = {"mean": [0, 0, 0], "stddev": [1, 1, 1]}
    engine = object.__new__(RoofStructureExtractor)
    engine.device = torch.device("cpu")
    engine.model = lambda _: {"preds": {"lines": torch.tensor([[[[1., 2.], [3., 4.]]]]), "score": torch.tensor([[.75]])}}
    result = engine.extract_arrays([np.zeros((512, 512, 3), dtype=np.uint8)])
    np.testing.assert_array_equal(result[0]["endpoints_pixels"], [[[8., 4.], [16., 12.]]])


@pytest.mark.skipif(not (method_weights_dir("RoofMapNet") / "roof-lines-v1.pth").is_file(), reason="deployment weights unavailable")
def test_cpu_baseline_and_cache(assets, monkeypatch):
    monkeypatch.setenv("RS_TOOL_PREVIEW_LIMIT", "100")
    from roofmapnet_tool import api
    reference = image(assets)
    api._EXTRACTORS.clear()
    payload = {"inputs": [{"path": reference}]}
    cold = OPERATION.execute(payload, assets=assets)
    warm = OPERATION.execute(payload, assets=assets)
    assert cold.status == warm.status == "success"
    assert cold.result.model_dump() == warm.result.model_dump()
    assert cold.model is not None and cold.model.model_id == api.MODEL_ID
    assert cold.runtime.model_loads == warm.runtime.model_loads
    full = json.loads(assets.resolve(cold.artifacts[0].path).read_text())
    # Stable same-device baseline for a neutral RGB crop; not an accuracy claim.
    baseline = json.loads((ROOT / "tests/cpu-baseline.json").read_text())
    assert full["result"]["total_count"] == baseline["total_count"]
    if baseline["first_lines"]:
        actual = full["result"]["lines"][:len(baseline["first_lines"])]
        np.testing.assert_allclose([row["endpoints_pixels"] for row in actual], baseline["first_lines"], atol=.02, rtol=0)
        np.testing.assert_allclose([row["score"] for row in actual], baseline["first_scores"], atol=1e-5, rtol=0)


def test_cli_module_uses_standard_validation(tmp_path):
    request = tmp_path / "request.json"
    request.write_text(json.dumps({"images": ["data/input.png"]}))
    process = subprocess.run([sys.executable, "-m", "roofmapnet_tool", "--input-json", str(request)],
                             text=True, capture_output=True, cwd=tmp_path)
    assert process.returncode == 1
    assert json.loads(process.stdout)["error"]["code"] == "INVALID_INPUT"


@pytest.mark.skipif(not os.environ.get("RS_ROOFMAPNET_VALIDATION_DIR"), reason="maintenance validation directory not configured")
def test_fixed_real_cpu_representatives(tmp_path, monkeypatch):
    monkeypatch.setenv("RS_TOOL_DEVICE", "cpu")
    monkeypatch.setenv("RS_TOOL_BATCH_SIZE", "4")
    monkeypatch.setenv("RS_TOOL_PREVIEW_LIMIT", "0")
    from roofmapnet_tool import api
    from rs_tool_contracts.execution import digest
    baseline = json.loads((ROOT / "tests/cpu-real-baseline.json").read_text())
    source = Path(os.environ["RS_ROOFMAPNET_VALIDATION_DIR"])
    audit_assets = AssetPaths(repo=ROOT.parents[2], data=source, outputs=tmp_path / "outputs")
    inputs = []
    for item in baseline["samples"]:
        assert digest(source / item["file"]) == item["sha256"]
        inputs.append({"path": "data/" + item["file"]})
    payload = {"inputs": inputs}
    response = OPERATION.execute(payload, assets=audit_assets)
    assert response.status == "success"
    full = json.loads(audit_assets.resolve(response.artifacts[0].path).read_text())
    for index, expected in enumerate(baseline["samples"]):
        lines = [row for row in full["result"]["lines"] if row["input_index"] == index]
        assert len(lines) == expected["line_count"]
        actual = lines[:len(expected["first_lines"])]
        np.testing.assert_allclose([row["endpoints_pixels"] for row in actual], expected["first_lines"], atol=.02, rtol=0)
        np.testing.assert_allclose([row["score"] for row in actual], expected["first_scores"], atol=1e-5, rtol=0)


def test_hot_cache_revalidates_deployment(assets):
    from rs_tool_contracts.execution import ToolFailure
    reference = image(assets)
    with patch("roofmapnet_tool.api.verify_weights", side_effect=ToolFailure("MODEL_ASSET_ERROR", "invalid checksum")):
        response = OPERATION.execute({"inputs": [{"path": reference}]}, assets=assets)
    assert response.error.code == "MODEL_ASSET_ERROR"


def test_verified_manifest_change_reloads_model(assets):
    from roofmapnet_tool import api
    reference = image(assets)
    class Engine:
        def extract_arrays(self, arrays, batch_size, cancel):
            return [{"endpoints_pixels": np.empty((0, 2, 2)), "scores": []} for _ in arrays]
    with patch.dict(api._EXTRACTORS, {}, clear=True), \
         patch("roofmapnet_tool.api.verify_weights", return_value={"roof_structure": Path("unused")}), \
         patch("roofmapnet_tool.api.digest", side_effect=["deployment-a", "deployment-a", "deployment-b"]), \
         patch("roofmapnet_tool.api.RoofStructureExtractor", side_effect=lambda *_, **__: Engine()) as constructor:
        for expected_loads in (1, 1, 2):
            response = OPERATION.execute({"inputs": [{"path": reference}]}, assets=assets)
            assert response.status == "success"
            assert constructor.call_count == expected_loads
        assert list(api._EXTRACTORS) == [("cpu", str(method_weights_dir("RoofMapNet", repo=assets.roots["repo"])), "deployment-b")]


def test_accepts_external_absolute_and_unprefixed_relative_inputs(assets, tmp_path):
    from roofmapnet_tool import api
    external = tmp_path / "external-crop.tif"
    image(assets, name="crop.tif", mask=np.zeros((512, 512), dtype=np.uint8))
    external.write_bytes(assets.resolve("data/crop.tif").read_bytes())
    with patch("roofmapnet_tool.api.RoofStructureExtractor", side_effect=AssertionError("NoData skips model")):
        for valid_path in (str(external), "crop.tif"):
            response = OPERATION.execute({"inputs": [{"path": valid_path}]}, assets=assets)
            assert response.status == "success"
            assert response.runtime.device_actual == "cpu"
            assert response.model.model_id == api.MODEL_ID
