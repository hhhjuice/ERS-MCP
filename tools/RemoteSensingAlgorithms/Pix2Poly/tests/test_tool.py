"""Contract, artifact and error-path regressions for the Pix2Poly tool package."""
import hashlib
import json
from pathlib import Path
import threading

import numpy as np
import pytest
from PIL import Image

from pix2poly_tool import api
from pix2poly_tool.contracts import BuildingOutlineResponse, Pix2PolyModelListResponse
from rs_tool_contracts.paths import AssetPaths

TOOL_DIR = Path(__file__).resolve().parents[1]
REPO = TOOL_DIR.parents[2]

import rs_tool_contracts.method_runtime as _method_runtime


def point_weights_root_at(monkeypatch, api, root):
    """Redirect every central-weights resolution (contracts and api) to root."""
    monkeypatch.setattr(_method_runtime, "method_weights_dir", lambda name, repo=None: root)
    monkeypatch.setattr(api, "method_weights_dir", lambda name, repo=None: root)



@pytest.fixture
def assets(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    Image.fromarray(np.full((224, 448, 3), 90, np.uint8), "RGB").save(data / "patch.png")
    Image.fromarray(np.full((120, 130, 4), 90, np.uint8), "RGBA").save(data / "rgba.png")
    return AssetPaths(repo=REPO, data=data, outputs=tmp_path / "outputs")


class FakeModel:
    def predict(self, array):
        return [[(10.0, 20.0), (100.0, 20.0), (100.0, 80.0), (10.0, 80.0)],
                [(150.0, 30.0), (200.0, 30.0), (200.0, 90.0), (150.0, 90.0)]]


@pytest.fixture
def fake_model(monkeypatch):
    from rs_tool_contracts.geometry import PublicModelInfo
    monkeypatch.setattr(api, "_get_model", lambda device, model_id, repo: FakeModel())
    monkeypatch.setattr(api, "model_descriptor",
                        lambda *arguments, **kwargs: PublicModelInfo(model_id="pix2poly-fake", model_version="test",
                                                                     available=True,
                                                                     checkpoints=[{"role": "checkpoint-test", "path": "repo/weights/test.pth",
                                                                                  "sha256": "0" * 64, "size_bytes": 1}]))


@pytest.fixture(autouse=True)
def deployment_settings(monkeypatch):
    monkeypatch.setenv("RS_TOOL_DEVICE", "cpu")


def call(assets, **kwargs):
    return api.execute({"inputs": [{"path": "data/patch.png", "object_id": "P"}], **kwargs}, assets=assets)


@pytest.mark.parametrize("invalid", [
    {"images": ["data/patch.png"]}, {"unexpected": True}, {"device": "cuda"}, {"preview_limit": 101},
    {"model_id": "pix2poly-massroads-v1"}, {"model_id": "unknown"},
    {"inputs": [{"path": "repo/patch.png"}]}, {"inputs": [{"path": "~/patch.png"}]}, {"inputs": [{"path": "data/../patch.png"}]},
    {"output_dir": "repo/results"}, {"inputs": []},
])
def test_strict_request(assets, invalid):
    response = call(assets, **invalid)
    assert response["status"] == "error"
    assert response["error"]["code"] == "INVALID_INPUT"


def test_model_catalog():
    response = api.list_models()
    assert response["status"] == "success"
    assert response["model"] is None and response["runtime"] is None
    Pix2PolyModelListResponse.model_validate(response)
    result = response["result"]
    assert result["total_count"] == 3 and result["default_model_id"] == "pix2poly-spacenet-v1"


def test_missing_weights_before_model(assets, monkeypatch, tmp_path):
    point_weights_root_at(monkeypatch, api, tmp_path)
    response = call(assets)
    assert response["status"] == "error"
    assert response["error"]["code"] == "MODEL_ASSET_ERROR"


@pytest.mark.parametrize("model_id", ["pix2poly-inria-v1", "pix2poly-whu-v1"])
@pytest.mark.parametrize("limit", [0, 1, 100])
def test_complete_artifacts_and_backmapping(assets, fake_model, monkeypatch, model_id, limit):
    monkeypatch.setenv("RS_TOOL_PREVIEW_LIMIT", str(limit))
    response = call(assets, model_id=model_id)
    assert response["status"] == "success", response["error"]
    assert response["model"]["model_id"] == "pix2poly-fake"
    assert response["runtime"]["device_actual"] == "cpu"
    BuildingOutlineResponse.model_validate(response)
    result = response["result"]
    assert result["total_count"] == 2
    assert result["returned_count"] == min(limit, 2)
    assert result["images"][0]["result_count"] == 2
    prediction = next(a for a in response["artifacts"] if a["role"] == "predictions")
    path = assets.resolve(prediction["path"])
    full = json.loads(path.read_text())
    first = full["result"]["instances"][0]
    # input is 448x224, native polygons live in the 224 domain: x doubles, y unchanged
    assert first["polygon_pixels"][0] == [20.0, 20.0]
    assert first["polygon_pixels"][1] == [200.0, 20.0]
    assert first["polygon_pixels"][2] == [200.0, 80.0]
    assert first["polygon_pixels"][3] == [20.0, 80.0]
    assert first["polygon_pixels"][0] == first["polygon_pixels"][-1]
    coco = next(a for a in response["artifacts"] if a["role"] == "polygons_coco")
    document = json.loads(assets.resolve(coco["path"]).read_text())
    assert len(document["annotations"]) == 2
    assert document["annotations"][0]["segmentation"][0][:4] == [20.0, 20.0, 200.0, 20.0]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == prediction["sha256"]
    assert json.loads((path.parent / "status.json").read_text())["status"] == "success"
    assert json.loads((path.parent / "summary.json").read_text()) == response
    assert str(assets.roots["repo"]) not in json.dumps(response)


def test_non_rgb_input_converted_with_warning(assets, fake_model):
    response = call(assets, inputs=[{"path": "data/rgba.png", "object_id": "R"}])
    assert response["status"] == "success"
    assert any("converted" in warning for warning in response["warnings"])
    assert response["result"]["images"][0]["width"] == 130


def test_missing_asset(assets, fake_model):
    response = call(assets, inputs=[{"path": "data/absent.png"}])
    assert response["error"]["code"] == "ASSET_NOT_FOUND"


def test_accepts_external_absolute_and_unprefixed_relative_inputs(assets, fake_model, tmp_path):
    external = tmp_path / "outside-patch.png"
    external.write_bytes(assets.resolve("data/patch.png").read_bytes())
    for valid_path in (str(external), "patch.png"):
        response = call(assets, inputs=[{"path": valid_path, "object_id": "P"}])
        assert response["status"] == "success", response
        assert response["result"]["images"][0]["path"] == valid_path
        assert response["runtime"]["device_actual"] == "cpu"


def test_undecodable_input(assets, fake_model):
    assets.resolve("data/broken.png").write_bytes(b"not an image")
    response = call(assets, inputs=[{"path": "data/broken.png"}])
    assert response["error"]["code"] == "INVALID_INPUT"


def test_cancelled_run(assets, fake_model):
    cancel = threading.Event()
    cancel.set()
    response = api.execute({"inputs": [{"path": "data/patch.png"}]}, assets=assets, cancel=cancel)
    assert response["status"] == "cancelled"


def test_cli_matches_python(assets, fake_model, capsys, monkeypatch):
    monkeypatch.setenv("ERS_ROOT", str(assets.roots["repo"]))
    monkeypatch.setenv("ERS_DATA_ROOT", str(assets.roots["data"]))
    monkeypatch.setenv("ERS_OUTPUT_ROOT", str(assets.roots["outputs"]))
    monkeypatch.setenv("RS_TOOL_PREVIEW_LIMIT", "5")
    from pix2poly_tool.cli import main
    main(["pix2poly_extract_building_polygons", "--asset", "data/patch.png"])
    printed = json.loads(capsys.readouterr().out)
    reference = call(assets)
    assert printed["status"] == "success"
    assert printed["result"]["total_count"] == reference["result"]["total_count"]
    assert len(printed["result"]["instances"]) == len(reference["result"]["instances"])
    assert printed["result"]["images"][0]["result_count"] == reference["result"]["images"][0]["result_count"]


def test_no_training_or_evaluation_surface():
    import inspect
    from pix2poly_tool import api as module
    source = inspect.getsource(module)
    for forbidden in ("train", "optimizer", "ground_truth", "evaluate"):
        assert forbidden not in source, forbidden


def test_engine_pipeline_random_weights(assets, monkeypatch, tmp_path):
    """End-to-end CPU run of the native pipeline with a random-weight checkpoint."""
    import json as jsonlib

    torch = pytest.importorskip("torch")
    from rs_tool_contracts.geometry import PublicModelInfo

    def build_random_checkpoint(path):
        from pix2poly.models.model import Decoder, Encoder, EncoderDecoder
        from pix2poly_tool.runtime import NUM_PATCHES
        from types import SimpleNamespace

        n_vertices = 192
        cfg = SimpleNamespace(N_VERTICES=n_vertices, MAX_LEN=n_vertices * 2 + 2, NUM_PATCHES=NUM_PATCHES,
                              SINKHORN_ITERATIONS=100, PAD_IDX=None)
        from pix2poly.tokenizer import Tokenizer
        tokenizer = Tokenizer(num_classes=1, num_bins=224, width=224, height=224, max_len=cfg.MAX_LEN)
        cfg.PAD_IDX = tokenizer.PAD_code
        model = EncoderDecoder(cfg=cfg, encoder=Encoder(model_name="vit_small_patch8_224_dino", pretrained=False, out_dim=256),
                               decoder=Decoder(cfg=cfg, vocab_size=tokenizer.vocab_size, encoder_len=NUM_PATCHES,
                                               dim=256, num_heads=8, num_layers=6))
        torch.save({"state_dict": model.state_dict()}, path)

    import hashlib
    import shutil

    weights = tmp_path / "weights"
    weights.mkdir()
    checkpoint = weights / "pix2poly_spacenet.pth"
    build_random_checkpoint(checkpoint)
    components = []
    for role in ("inria", "spacenet", "whu"):
        name = f"pix2poly_{role}.pth"
        if name != checkpoint.name:
            shutil.copyfile(checkpoint, weights / name)
        components.append({"role": f"checkpoint-{role}", "file": name,
                           "sha256": hashlib.sha256((weights / name).read_bytes()).hexdigest(),
                           "size_bytes": (weights / name).stat().st_size})
    (weights / "manifest.json").write_text(jsonlib.dumps({"components": components}) + "\n")
    point_weights_root_at(monkeypatch, api, weights)
    monkeypatch.setattr(api, "model_descriptor",
                        lambda *a, **k: PublicModelInfo(model_id="pix2poly-fake", model_version="test", available=True,
                                                        checkpoints=[{"role": "checkpoint-test", "path": "repo/weights/test.pth",
                                                                     "sha256": "0" * 64, "size_bytes": 1}]))
    monkeypatch.setenv("RS_TOOL_PREVIEW_LIMIT", "100")
    response = call(assets, model_id="pix2poly-spacenet-v1")
    assert response["status"] == "success", response["error"]
    assert response["result"]["images"][0]["observation_status"] == "observed"
    for instance in response["result"]["instances"]:
        assert instance["polygon_pixels"][0] == instance["polygon_pixels"][-1]
        assert len(instance["polygon_pixels"]) >= 4
