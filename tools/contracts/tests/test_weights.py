"""Central deployment roots, containment, and portable manifest verification."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from rs_tool_contracts import paths
from rs_tool_contracts.execution import ToolFailure
from rs_tool_contracts.method_runtime import verify_weights
from rs_tool_contracts.paths import method_weights_dir


METHODS = ("PolyWorld", "ASD", "DRNet", "P2Net", "RoofMapNet", "SAM-Road", "Prithvi-EO", "RoofMaterial", "DamageTriage", "MSTAR-SCA-CoNet", "HiFRD-SegFormer", "TornadoNet", "FLAIR", "Pix2Poly", "SatMAE", "DPA", "FMoW", "SGGToolkit")


def deploy(repo, method="PolyWorld"):
    root = repo / "RS-Weights" / method
    root.mkdir(parents=True)
    content = b"verified deployment fixture"
    (root / "model.pt").write_bytes(content)
    component = {"role": "network", "file": "model.pt", "size_bytes": len(content),
                 "sha256": hashlib.sha256(content).hexdigest()}
    manifest = ({"file": component["file"], "bytes": component["size_bytes"], "sha256": component["sha256"]}
                if method == "DRNet" else {"components": [component]})
    (root / "manifest.json").write_text(json.dumps(manifest))
    return root, manifest


def test_root_uses_explicit_repository_then_environment_and_ignores_cwd(tmp_path, monkeypatch):
    selected = tmp_path / "selected repo"
    configured = tmp_path / "configured repo"
    monkeypatch.setenv("RS_BENCHMARK_ROOT", str(configured))
    monkeypatch.chdir(tmp_path)
    assert method_weights_dir("ASD") == configured / "RS-Weights/ASD"
    assert method_weights_dir("ASD", repo=selected) == selected / "RS-Weights/ASD"
    assert not selected.exists() and not configured.exists()


@pytest.mark.parametrize("method", ["", ".", "..", "../ASD", "ASD/other", "/ASD", "ASD\\other", None])
def test_method_names_cannot_inject_paths(tmp_path, method):
    with pytest.raises(ValueError):
        method_weights_dir(method, repo=tmp_path)


@pytest.mark.parametrize("level", ["root", "method"])
def test_weight_directory_symlinks_cannot_escape(tmp_path, level):
    repo, outside = tmp_path / "repo", tmp_path / "outside"
    repo.mkdir()
    outside.mkdir()
    if level == "root":
        (repo / "RS-Weights").symlink_to(outside, target_is_directory=True)
    else:
        (repo / "RS-Weights").mkdir()
        (repo / "RS-Weights/ASD").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="escape"):
        method_weights_dir("ASD", repo=repo)


@pytest.mark.parametrize("filename", ["../model.pt", "/model.pt", "sub/../../model.pt", "sub\\model.pt", ".", ""])
def test_manifest_component_paths_are_confined(tmp_path, filename):
    root, manifest = deploy(tmp_path)
    manifest["components"][0]["file"] = filename
    (root / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ToolFailure) as error:
        verify_weights("PolyWorld", repo=tmp_path)
    assert error.value.info.code == "MODEL_ASSET_ERROR"


@pytest.mark.parametrize("name", ["manifest.json", "model.pt"])
def test_manifest_and_component_symlinks_cannot_escape(tmp_path, name):
    root, _ = deploy(tmp_path)
    target = tmp_path / name
    (root / name).rename(target)
    (root / name).symlink_to(target)
    with pytest.raises(ToolFailure) as error:
        verify_weights("PolyWorld", repo=tmp_path)
    assert error.value.info.code == "MODEL_ASSET_ERROR"


def test_old_method_deployment_is_never_a_fallback(tmp_path):
    root, _ = deploy(tmp_path)
    old = tmp_path / "tools/RemoteSensingAlgorithms/PolyWorld/weights"
    old.parent.mkdir(parents=True)
    root.rename(old)
    with pytest.raises(ToolFailure) as error:
        verify_weights("PolyWorld", repo=tmp_path)
    assert error.value.info.code == "MODEL_ASSET_ERROR"


def test_all_method_manifests_relocate_to_a_path_with_spaces(tmp_path):
    original = tmp_path / "original"
    for method in METHODS:
        deploy(original, method)
    relocated = tmp_path / "迁移 deployment"
    shutil.move(original / "RS-Weights", relocated / "RS-Weights")
    package = relocated / "tools/contracts/rs_tool_contracts"
    shutil.copytree(Path(paths.__file__).parent, package, ignore=shutil.ignore_patterns("__pycache__"))
    work = tmp_path / "unrelated cwd"
    work.mkdir()
    script = """
import json, pathlib, sys
import rs_tool_contracts.paths as paths
from rs_tool_contracts.method_runtime import verify_weights
repo = pathlib.Path(sys.argv[1])
assert pathlib.Path(paths.__file__).is_relative_to(repo)
methods = json.loads(sys.argv[2])
for method in methods:
    root = paths.method_weights_dir(method)
    assert root == repo / 'RS-Weights' / method
    files = verify_weights(method)
    assert len(files) == 1 and all(path.is_relative_to(root) for path in files.values())
print('verified', len(methods))
"""
    environment = dict(os.environ, RS_BENCHMARK_ROOT=str(relocated), PYTHONDONTWRITEBYTECODE="1",
                       PYTHONPATH=str(package.parent))
    process = subprocess.run([sys.executable, "-c", script, str(relocated), json.dumps(METHODS)],
                             cwd=work, env=environment, text=True, capture_output=True, timeout=30)
    assert process.returncode == 0, process.stdout + process.stderr
    assert process.stdout.strip() == f"verified {len(METHODS)}"


@pytest.mark.parametrize("mutation", ["missing", "corrupt"])
@pytest.mark.parametrize("method", METHODS)
def test_missing_or_corrupt_weights_fail_for_every_manifest_format(tmp_path, method, mutation):
    root, _ = deploy(tmp_path, method)
    assert next(iter(verify_weights(method, repo=tmp_path).values())) == root / "model.pt"
    if mutation == "missing":
        (root / "model.pt").unlink()
    else:
        (root / "model.pt").write_bytes(b"invalid")
    with pytest.raises(ToolFailure) as error:
        verify_weights(method, repo=tmp_path)
    assert error.value.info.code == "MODEL_ASSET_ERROR"
