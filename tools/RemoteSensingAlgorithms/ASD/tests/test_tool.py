"""Inference contract, artifact integrity and failure-path regressions."""
import json
from pathlib import Path
import shutil
import threading

import numpy as np
import pytest
import rasterio
from rs_tool_contracts.execution import ToolFailure, digest
from rs_tool_contracts.paths import AssetPaths, method_weights_dir

from asd_tool import api
from asd_tool.contracts import AnomalyMap, AnomalyResponse


@pytest.fixture
def assets(tmp_path, monkeypatch):
    monkeypatch.setenv("RS_TOOL_DEVICE", "cpu")
    data = tmp_path / "data"
    data.mkdir()
    array = np.arange(111 * 9 * 11, dtype=np.float32).reshape(111, 9, 11) / 100000
    with rasterio.open(data / "observation.tif", "w", driver="GTiff", width=11, height=9,
                       count=111, dtype="float32") as target:
        target.write(array)
    return AssetPaths(repo=Path(__file__).resolve().parents[4], data=data, outputs=tmp_path / "outputs")


@pytest.fixture
def fake_engine(monkeypatch):
    class Engine:
        def __init__(self, device, components, *, repo=None):
            pass

        def predict(self, image):
            return np.linspace(.1, .9, 256 * 256, dtype=np.float32).reshape(256, 256)
    monkeypatch.setattr(api, "InferenceEngine", Engine)
    monkeypatch.setattr(api, "_ENGINES", {})
    monkeypatch.setattr(api, "_MODEL_LOADS", 0)
    return Engine


def request(**extra):
    return {"inputs": [{"path": "data/observation.tif"}], **extra}


@pytest.mark.parametrize("extra", [{"mode": "train"}, {"evaluate": True}, {"background": "data/x.npz"},
                                  {"ground_truth": "data/x.tif"}, {"model_id": api.MODEL_ID},
                                  {"preview_limit": True}, {"preview_limit": 101}])
def test_rejected_controls_create_no_runs(assets, extra):
    response = api.execute(request(**extra), assets=assets)
    assert response["error"]["code"] == "INVALID_INPUT"
    assert not assets.roots["outputs"].exists()


def test_preview_retains_all_artifacts_and_model_is_reused(assets, fake_engine, monkeypatch):
    for limit in (0, 1, 100):
        monkeypatch.setenv("RS_TOOL_PREVIEW_LIMIT", str(limit))
        response = api.execute(request(inputs=[{"path": "data/observation.tif"}] * 2), assets=assets)
        AnomalyResponse.model_validate(response)
        assert response["status"] == "success", response
        assert response["runtime"]["model_loads"] == 1
        assert response["runtime"]["device_actual"] == "cpu"
        assert response["model"]["model_id"] == api.MODEL_ID
        assert response["result"]["total_count"] == 2
        assert response["result"]["returned_count"] == min(limit, 2)
        for artifact in response["artifacts"]:
            path = assets.resolve(artifact["path"], must_exist=True)
            assert digest(path) == artifact["sha256"]
            assert path.stat().st_size == artifact["size_bytes"]
        full_ref = next(a["path"] for a in response["artifacts"] if a["role"] == "predictions")
        full_path = assets.resolve(full_ref)
        full = json.loads(full_path.read_text())
        assert len(full["result"]["maps"]) == 2
        assert json.loads((full_path.parent / "summary.json").read_text()) == response
        assert json.loads((full_path.parent / "status.json").read_text())["status"] == "success"
        with np.load(assets.resolve(full["result"]["maps"][0]["scores_asset"]), allow_pickle=False) as arrays:
            assert arrays["raw_native"].shape == (9, 11)
            assert arrays["valid_native"].all()


def test_export_failure_has_no_success_marker(assets, fake_engine, monkeypatch):
    def fail(*args):
        raise ToolFailure("INFERENCE_FAILED", "Simulated disk export failure")
    monkeypatch.setattr(api, "_preview", fail)
    response = api.execute(request(), assets=assets)
    assert response["status"] == "error"
    assert response["error"]["code"] == "INFERENCE_FAILED"
    assert not list(assets.roots["outputs"].rglob("summary.json"))
    markers = list(assets.roots["outputs"].rglob("status.json"))
    assert len(markers) == 1
    assert json.loads(markers[0].read_text())["status"] == "error"


def test_cancel_after_forward_does_not_publish_success(assets, fake_engine, monkeypatch):
    cancel = threading.Event()
    original = fake_engine.predict
    def predict(self, image):
        raw = original(self, image)
        cancel.set()
        return raw
    monkeypatch.setattr(fake_engine, "predict", predict)
    response = api.execute(request(), assets=assets, cancel=cancel)
    assert response["status"] == "cancelled"
    assert not list(assets.roots["outputs"].rglob("summary.json"))
    assert all(json.loads(p.read_text())["status"] == "cancelled" for p in assets.roots["outputs"].rglob("status.json"))


@pytest.mark.parametrize("mutation", ["missing", "corrupt"])
@pytest.mark.parametrize("role", ["network", "background"])
def test_missing_or_corrupt_components_are_model_asset_error(assets, tmp_path, monkeypatch, mutation, role):
    deployment = tmp_path / "deployment"
    root = deployment / "RS-Weights/ASD"
    shutil.copytree(method_weights_dir("ASD"), root)
    manifest = json.loads((root / "manifest.json").read_text())
    filename = next(item["file"] for item in manifest["components"] if item["role"] == role)
    background = root / filename
    if mutation == "missing":
        background.unlink()
    else:
        background.write_bytes(b"corrupt")
    assets.roots["repo"] = deployment
    response = api.execute(request(), assets=assets)
    assert response["error"]["code"] == "MODEL_ASSET_ERROR"
    assert not list(assets.roots["outputs"].rglob("summary.json"))


def test_explicit_unavailable_gpu_does_not_fallback(assets, monkeypatch):
    import torch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setenv("RS_TOOL_DEVICE", "cuda:0")
    response = api.execute(request(), assets=assets)
    assert response["error"]["code"] == "DEVICE_UNAVAILABLE"
    assert response["result"] is None


def test_first_gpu_request_initializes_context_before_memory_statistics(assets, fake_engine, monkeypatch):
    import torch
    initialized = []
    monkeypatch.setattr(api, "select_device", lambda requested: torch.device("cuda:1"))
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: initialized.append(str(device)))
    def reset(device):
        assert initialized == ["cuda:1"]
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", reset)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "test GPU")
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: 0)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setenv("RS_TOOL_DEVICE", "cuda:1")
    response = api.execute(request(), assets=assets)
    assert response["status"] == "success", response
    assert response["runtime"]["device_actual"] == "cuda:1"


def test_real_network_parameters_and_background_remain_frozen():
    import torch
    from rs_tool_contracts.method_runtime import verify_weights
    from asd_tool.runtime import InferenceEngine
    engine = InferenceEngine(torch.device("cpu"), verify_weights("ASD"))
    modules = [engine.model, *engine.model.models]
    before = [{key: value.clone() for key, value in module.state_dict().items()} for module in modules]
    mean, precision = engine.density.mean.clone(), engine.density.inv_cov.clone()
    image = np.random.default_rng(111).random((17, 19, 3), dtype=np.float32)
    first = engine.predict(image)
    engine.predict(image[:, ::-1].copy())
    assert np.array_equal(first, engine.predict(image))
    for module, saved in zip(modules, before):
        assert not module.training and all(not parameter.requires_grad for parameter in module.parameters())
        assert all(torch.equal(value, module.state_dict()[key]) for key, value in saved.items())
    assert torch.equal(mean, engine.density.mean) and torch.equal(precision, engine.density.inv_cov)


def test_path_escape_and_missing_input_precede_model_loading(assets, tmp_path, monkeypatch):
    def forbidden(*args):
        raise AssertionError("Invalid input must not allocate a model")
    monkeypatch.setattr(api, "InferenceEngine", forbidden)
    outside = tmp_path / "outside.tif"
    outside.write_bytes(b"outside")
    (assets.roots["data"] / "escape.tif").symlink_to(outside)
    for path, expected in [("data/escape.tif", "INVALID_INPUT"), ("data/missing.tif", "ASSET_NOT_FOUND"),
                           ("repo/RS-Weights/ASD/manifest.json", "INVALID_INPUT")]:
        response = api.execute(request(inputs=[{"path": path}]), assets=assets)
        assert response["error"]["code"] == expected
    assert not assets.roots["outputs"].exists()


def test_accepts_external_absolute_and_rejects_vsi_vrt(assets, fake_engine, tmp_path):
    external = tmp_path / "outside-observation.tif"
    shutil.copyfile(assets.resolve("data/observation.tif"), external)
    for valid_path in (str(external), "observation.tif"):
        response = api.execute(request(inputs=[{"path": valid_path}]), assets=assets)
        assert response["status"] == "success", response
        assert response["runtime"]["device_actual"] == "cpu"
    vrt = tmp_path / "remote.vrt"
    vrt.write_text('<VRTDataset rasterXSize="1" rasterYSize="1"><VRTRasterBand dataType="Float32" band="1">'
                   '<SimpleSource><SourceFilename>/vsimem/remote.tif</SourceFilename></SimpleSource>'
                   '</VRTRasterBand></VRTDataset>')
    rejected = api.execute(request(inputs=[{"path": str(vrt)}]), assets=assets)
    assert rejected["error"]["code"] == "INVALID_INPUT"


def test_anomaly_map_allows_absolute_input_path_but_rejects_absolute_output_assets():
    from pydantic import ValidationError

    base = {
        "input_index": 0,
        "object_id": "input-0",
        "path": "/tmp/outside-observation.tif",
        "native_shape": (9, 11),
        "raw_min": 0.1,
        "raw_max": 0.9,
        "scores_asset": "outputs/r/scores.npz",
        "raster_asset": "outputs/r/dist.tif",
        "preview_asset": "outputs/r/preview.png",
        "processing_asset": "outputs/r/proc.json",
    }
    assert AnomalyMap(**base).path == "/tmp/outside-observation.tif"
    for field in ("scores_asset", "raster_asset", "preview_asset", "processing_asset"):
        with pytest.raises(ValidationError):
            AnomalyMap(**{**base, field: "/tmp/out.bin"})


def test_confined_absolute_sidecar_and_external_vrt_dependencies_are_rejected(assets, fake_engine, tmp_path):
    outside = tmp_path / "outside.hdr"
    outside.write_text("ENVI\n")
    (assets.roots["data"] / "observation.hdr").symlink_to(outside)
    for ref in ("data/observation.tif", str(assets.roots["data"] / "observation.tif")):
        resp = api.execute(request(inputs=[{"path": ref}]), assets=assets)
        assert resp["error"]["code"] == "INVALID_INPUT"

    rel_vrt = tmp_path / "relative-untagged.vrt"
    rel_vrt.write_text(
        '<VRTDataset rasterXSize="1" rasterYSize="1"><VRTRasterBand dataType="Float32" band="1">'
        '<SimpleSource><SourceFilename>outside.tif</SourceFilename></SimpleSource>'
        '</VRTRasterBand></VRTDataset>'
    )
    assert api.execute(request(inputs=[{"path": str(rel_vrt)}]), assets=assets)["error"]["code"] == "INVALID_INPUT"

    repo_vrt = tmp_path / "repo-leak.vrt"
    manifest = assets.roots["repo"] / "RS-Weights/ASD/manifest.json"
    repo_vrt.write_text(
        '<VRTDataset rasterXSize="1" rasterYSize="1"><VRTRasterBand dataType="Float32" band="1">'
        f'<SimpleSource><SourceFilename relativeToVRT="0">{manifest}</SourceFilename></SimpleSource>'
        '</VRTRasterBand></VRTDataset>'
    )
    assert api.execute(request(inputs=[{"path": str(repo_vrt)}]), assets=assets)["error"]["code"] == "INVALID_INPUT"


def test_comment_padded_vrt_dependencies_rejected_in_preflight(assets, tmp_path, monkeypatch):
    from asd_tool import images

    padding = "<!-- " + ("x" * 700) + " -->\n"

    # Valid local comment-padded VRT inside data root remains readable.
    valid_vrt = assets.roots["data"] / "valid-padded.vrt"
    bands_xml = "".join(
        f'<VRTRasterBand dataType="Float32" band="{band}"><SimpleSource>'
        f'<SourceFilename relativeToVRT="1">observation.tif</SourceFilename>'
        f'<SourceBand>{band}</SourceBand></SimpleSource></VRTRasterBand>'
        for band in range(1, 112)
    )
    valid_vrt.write_text(
        f'<?xml version="1.0" encoding="utf-8"?>\n{padding}'
        f'<VRTDataset rasterXSize="11" rasterYSize="9">{bands_xml}</VRTDataset>',
        encoding="utf-8",
    )
    array, metadata = images.read_image(valid_vrt, "data/valid-padded.vrt", "input-0", assets=assets)
    assert array.shape == (9, 11, 3)
    assert metadata["band_count"] == 111

    def forbidden_open(*args, **kwargs):
        raise AssertionError("rasterio.open must not be called when _preflight rejects a VRT")

    monkeypatch.setattr(rasterio, "open", forbidden_open)

    outside = tmp_path / "outside.tif"
    shutil.copyfile(assets.resolve("data/observation.tif"), outside)
    manifest = assets.roots["repo"] / "RS-Weights/ASD/manifest.json"

    cases = [
        (
            tmp_path / "padded-vsi.vrt",
            None,
            padding
            + '<VRTDataset rasterXSize="1" rasterYSize="1"><VRTRasterBand dataType="Float32" band="1">'
            '<SimpleSource><SourceFilename>/vsimem/remote.tif</SourceFilename></SimpleSource>'
            '</VRTRasterBand></VRTDataset>',
        ),
        (
            assets.roots["data"] / "padded-escape.vrt",
            "data/padded-escape.vrt",
            padding
            + '<VRTDataset rasterXSize="1" rasterYSize="1"><VRTRasterBand dataType="Float32" band="1">'
            f'<SimpleSource><SourceFilename relativeToVRT="0">{outside}</SourceFilename></SimpleSource>'
            '</VRTRasterBand></VRTDataset>',
        ),
        (
            tmp_path / "padded-relative-untagged.vrt",
            None,
            padding
            + '<VRTDataset rasterXSize="1" rasterYSize="1"><VRTRasterBand dataType="Float32" band="1">'
            '<SimpleSource><SourceFilename relativeToVRT="0">outside.tif</SourceFilename></SimpleSource>'
            '</VRTRasterBand></VRTDataset>',
        ),
        (
            tmp_path / "padded-repo.vrt",
            None,
            "\ufeff<?xml version=\"1.0\"?>\n"
            + padding
            + '<VRTDataset rasterXSize="1" rasterYSize="1"><VRTRasterBand dataType="Float32" band="1">'
            f'<SimpleSource><SourceFilename relativeToVRT="0">{manifest}</SourceFilename></SimpleSource>'
            '</VRTRasterBand></VRTDataset>',
        ),
        (
            tmp_path / "junk-prefix.vrt",
            None,
            'junk <VRTDataset rasterXSize="1" rasterYSize="1"><VRTRasterBand dataType="Float32" band="1">'
            '<SimpleSource><SourceFilename>/vsimem/remote.tif</SourceFilename></SimpleSource>'
            '</VRTRasterBand></VRTDataset>',
        ),
        (
            tmp_path / "formfeed-prefix.vrt",
            None,
            '\x0c<VRTDataset rasterXSize="1" rasterYSize="1"><VRTRasterBand dataType="Float32" band="1">'
            '<SimpleSource><SourceFilename>/vsimem/remote.tif</SourceFilename></SimpleSource>'
            '</VRTRasterBand></VRTDataset>',
        ),
        (
            tmp_path / "long-nonlt-prefix.vrt",
            None,
            ("a" * 1000)
            + '<VRTDataset rasterXSize="1" rasterYSize="1"><VRTRasterBand dataType="Float32" band="1">'
            '<SimpleSource><SourceFilename>/vsimem/remote.tif</SourceFilename></SimpleSource>'
            '</VRTRasterBand></VRTDataset>',
        ),
    ]
    for path, reference, content in cases:
        path.write_text(content, encoding="utf-8")
        with pytest.raises(ToolFailure) as exc:
            images.read_image(path, reference or str(path), "input-0", assets=assets)
        assert exc.value.info.code == "INVALID_INPUT"


def test_remote_gdal_xml_drivers_are_rejected_and_local_envi_gtiff_work(assets, tmp_path, monkeypatch):
    from asd_tool import images

    # Extensionless ENVI + .hdr and non-.tif GTiff remain readable.
    array = np.arange(111 * 9 * 11, dtype=np.float32).reshape(111, 9, 11) / 100000
    envi_path = assets.roots["data"] / "scene_envi"
    with rasterio.open(envi_path, "w", driver="ENVI", width=11, height=9, count=111, dtype="float32") as dst:
        dst.write(array)
    raster_ext_path = assets.roots["data"] / "scene.raster"
    with rasterio.open(raster_ext_path, "w", driver="GTiff", width=11, height=9, count=111, dtype="float32") as dst:
        dst.write(array)
    for path, ref in ((envi_path, "data/scene_envi"), (raster_ext_path, "data/scene.raster")):
        selected, meta = images.read_image(path, ref, "input-0", assets=assets)
        assert selected.shape == (9, 11, 3) and meta["band_count"] == 111
        assert images.read_valid_mask(path, assets=assets, reference=ref).shape == (9, 11)

    opened_drivers = []
    real_open = rasterio.open

    def spy_open(*args, **kwargs):
        dataset = real_open(*args, **kwargs)
        opened_drivers.append(dataset.driver)
        return dataset

    monkeypatch.setattr(rasterio, "open", spy_open)

    wms_xml = assets.roots["data"] / "ssrf.xml"
    wms_xml.write_text(
        '<GDAL_WMS>'
        '<Service name="TMS"><ServerUrl>http://127.0.0.1:1/${z}/${x}/${y}.png</ServerUrl></Service>'
        '<DataWindow><UpperLeftX>-20037508.34</UpperLeftX><UpperLeftY>20037508.34</UpperLeftY>'
        '<LowerRightX>20037508.34</LowerRightX><LowerRightY>-20037508.34</LowerRightY>'
        '<TileLevel>1</TileLevel><YOrigin>top</YOrigin></DataWindow>'
        '<Projection>EPSG:3857</Projection><BlockSizeX>256</BlockSizeX><BlockSizeY>256</BlockSizeY>'
        '<BandsCount>111</BandsCount>'
        '</GDAL_WMS>',
        encoding="utf-8",
    )
    wrapper_vrt = assets.roots["data"] / "wrapper-ssrf.vrt"
    wrapper_vrt.write_text(
        '<VRTDataset rasterXSize="11" rasterYSize="9"><VRTRasterBand dataType="Byte" band="1">'
        '<SimpleSource><SourceFilename relativeToVRT="1">ssrf.xml</SourceFilename></SimpleSource>'
        '</VRTRasterBand></VRTDataset>',
        encoding="utf-8",
    )
    for path, ref in ((wms_xml, "data/ssrf.xml"), (wrapper_vrt, "data/wrapper-ssrf.vrt")):
        with pytest.raises(ToolFailure) as exc:
            images.read_image(path, ref, "input-0", assets=assets)
        assert exc.value.info.code == "INVALID_INPUT"
        with pytest.raises(ToolFailure) as exc:
            images.read_valid_mask(path, assets=assets, reference=ref)
        assert exc.value.info.code == "INVALID_INPUT"
    assert opened_drivers == []


@pytest.mark.parametrize("content", ["[]", "null", '"string"', "{malformed"])
def test_cli_invalid_control_file_is_structured_error(assets, tmp_path, monkeypatch, capsys, content):
    from asd_tool.__main__ import main
    monkeypatch.setenv("ERS_ROOT", str(assets.roots["repo"]))
    monkeypatch.setenv("ERS_DATA_ROOT", str(assets.roots["data"]))
    monkeypatch.setenv("ERS_OUTPUT_ROOT", str(assets.roots["outputs"]))
    path = tmp_path / "control.json"
    path.write_text(content)
    assert main(["predict", "--input-json", str(path)]) == 1
    response = json.loads(capsys.readouterr().out)
    assert response["status"] == "error"
    assert response["error"]["code"] == "INVALID_INPUT"
