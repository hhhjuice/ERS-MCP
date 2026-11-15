"""Every run path must be confined before its first filesystem mutation."""
import json

import pytest

from rs_tool_contracts.execution import RunFiles
from rs_tool_contracts.paths import AssetPaths


@pytest.mark.parametrize("location", ["method", "run", "custom"])
@pytest.mark.parametrize("destination", ["outside", "data"])
def test_run_rejects_existing_escape_before_writing(tmp_path, location, destination):
    outputs, data, outside = (tmp_path / name for name in ("outputs", "data", "outside"))
    for path in (outputs, data, outside):
        path.mkdir()
    target = data if destination == "data" else outside
    if location == "method":
        (outputs / "polyworld").symlink_to(target, target_is_directory=True)
        reference = "outputs"
    elif location == "run":
        (outputs / "polyworld").mkdir()
        (outputs / "polyworld" / "run").symlink_to(target, target_is_directory=True)
        reference = "outputs"
    else:
        (outputs / "custom").symlink_to(target, target_is_directory=True)
        reference = "outputs/custom"
    assets = AssetPaths(repo=tmp_path, data=data, outputs=outputs)
    before = sorted(p.relative_to(target) for p in target.rglob("*"))
    with pytest.raises(ValueError, match="escapes"):
        RunFiles(assets, "polyworld", "run", reference)
    assert sorted(p.relative_to(target) for p in target.rglob("*")) == before
    assert not list(outputs.rglob("status.json"))


@pytest.mark.parametrize("method,run_id", [("../outside", "run"), ("/absolute", "run"),
                                           ("method", "../outside"), ("method", "a/b")])
def test_run_identifiers_cannot_add_path_components(tmp_path, method, run_id):
    assets = AssetPaths(repo=tmp_path, data=tmp_path / "data", outputs=tmp_path / "outputs")
    with pytest.raises(ValueError):
        RunFiles(assets, method, run_id)
    assert not (tmp_path / "outputs").exists()


def test_valid_nested_unicode_and_root_internal_symlink(tmp_path, monkeypatch):
    outputs = tmp_path / "输出 with spaces"
    (outputs / "实际目录").mkdir(parents=True)
    (outputs / "alias").symlink_to(outputs / "实际目录", target_is_directory=True)
    monkeypatch.chdir(tmp_path.parent)
    assets = AssetPaths(repo=tmp_path, data=tmp_path / "data", outputs=outputs)
    run = RunFiles(assets, "method", "run", "outputs/alias/新目录")
    assert run.path == outputs / "实际目录/新目录/method/run"
    assert json.loads((run.path / "status.json").read_text())["status"] == "running"
    with pytest.raises(FileExistsError):
        RunFiles(assets, "method", "run", "outputs/alias/新目录")


def test_run_rejects_another_logical_root(tmp_path):
    with pytest.raises(ValueError, match="outputs"):
        RunFiles(AssetPaths(repo=tmp_path, data=tmp_path), "method", "run", "data")
    assert not (tmp_path / "method").exists()
