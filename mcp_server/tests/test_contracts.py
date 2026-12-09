import asyncio
import json
from pathlib import Path
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from jsonschema import Draft202012Validator
from pydantic import ValidationError
from rs_tool_contracts.catalog import Registry
from rs_tool_contracts.models import AssetInput, ModelListRequest, OrientedDetectionRequest, ShipClassificationRequest
from rs_tool_contracts.paths import AssetPaths, project_root
from rs_tool_contracts.execution import RunFiles, ToolFailure
from deployment_expectations import ALGORITHM_TOOLS, BASIC_TOOLS


@pytest.mark.parametrize("path", [
    "data/../escape",
    "data/a/../../escape",
    "~/a",
    "C:\\image.png",
    "data//a",
    "repo/secret.png",
    "file:///tmp/a.png",
    "//tmp/a.png",
    "/",
])
def test_asset_rejects_nonportable_paths(path):
    with pytest.raises(ValidationError):
        AssetInput(path=path)


@pytest.mark.parametrize("path", [
    "/tmp/a.png",
    "incoming/image.png",
    "data/image.png",
    "outputs/run/image.png",
])
def test_asset_accepts_local_absolute_and_data_relative_paths(path):
    assert AssetInput(path=path).path == path


@pytest.mark.parametrize("settings,overrides,data,outputs", [
    (None, {}, "RS-Data/data", "RS-Data/outputs"),
    ('[paths]\n', {}, "RS-Data/data", "RS-Data/outputs"),
    (None, {"ERS_DATA_ROOT": "inputs"}, "inputs", "inputs/tool-results"),
    (None, {"ERS_OUTPUT_ROOT": "results"}, "RS-Data/data", "results"),
    ('[paths]\ndata_root = "inputs"\n', {}, "configuration/inputs", "configuration/inputs/tool-results"),
    ('[paths]\noutput_root = "results"\n', {}, "RS-Data/data", "configuration/results"),
])
def test_default_and_partial_roots_ignore_cwd(tmp_path, monkeypatch, settings, overrides, data, outputs):
    repo = tmp_path / "部署 with spaces"
    for name in ("ERS_CONFIG", "ERS_DATA_ROOT", "ERS_OUTPUT_ROOT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ERS_ROOT", str(repo))
    if settings is not None:
        config = repo / "configuration/roots.toml"
        config.parent.mkdir(parents=True)
        config.write_text(settings)
        monkeypatch.setenv("ERS_CONFIG", "configuration/roots.toml")
    for name, value in overrides.items():
        monkeypatch.setenv(name, value)
    source = repo / data / "image.png"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_bytes(b"input")
    monkeypatch.chdir(tmp_path)

    assets = AssetPaths.from_environment()

    assert assets.resolve("data/image.png", must_exist=True).read_bytes() == b"input"
    destination = assets.resolve("outputs/result.json")
    assert destination == repo / outputs / "result.json"
    assert assets.reference(destination) == "outputs/result.json"


def test_roots_ignore_cwd_and_prevent_symlink_escape(tmp_path, monkeypatch):
    data = tmp_path / "数据 with space"
    data.mkdir()
    (data / "image.png").write_bytes(b"data")
    config = tmp_path / "roots.toml"
    config.write_text('[paths]\ndata_root = "数据 with space"\n')
    monkeypatch.setenv("ERS_CONFIG", str(config))
    monkeypatch.delenv("ERS_DATA_ROOT", raising=False)
    monkeypatch.delenv("ERS_OUTPUT_ROOT", raising=False)
    monkeypatch.chdir(tmp_path.parent)
    assets = AssetPaths.from_environment()
    assert assets.resolve("data/image.png", must_exist=True).read_bytes() == b"data"
    assert assets.reference(assets.resolve("outputs/new/file.json")) == "outputs/new/file.json"
    (data / "escape").symlink_to(tmp_path.parent, target_is_directory=True)
    with pytest.raises(ValueError, match="escapes"):
        assets.resolve("data/escape/another.png")


def test_deployment_root_does_not_require_public_catalogs(tmp_path, monkeypatch):
    from rs_tool_contracts import paths
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools/registry.json").write_text('{}')
    monkeypatch.delenv("ERS_ROOT", raising=False)
    monkeypatch.setattr(paths, "__file__", str(tmp_path / "tools/contracts/rs_tool_contracts/paths.py"))
    assert paths.project_root() == tmp_path
    assert not (tmp_path / "TaskSet.json").exists()


@pytest.mark.parametrize("payload", [
    {"inputs": []}, {"inputs": [{"path": "data/x"}], "dataset": "FGSC-23"},
    {"inputs": [{"path": "data/x"}], "device": "cuda"},
    {"inputs": [{"path": "data/x"}], "top_k": True},
    {"inputs": [{"path": "data/x"}], "model_id": "p2net-ship-set-a-base-v1", "top_k": 24},
    {"inputs": [{"path": "data/x"}], "output_dir": "repo/overwrite"},
    {"inputs": [{"path": "data/x"}], "preview_limit": 101},
])
def test_invalid_classification_contract(payload):
    with pytest.raises(ValidationError):
        ShipClassificationRequest.model_validate(payload)


def test_registered_categories_and_backend_projects():
    root = project_root()
    registry = Registry.model_validate_json((root / "tools/registry.json").read_bytes())
    expected = {"basic": BASIC_TOOLS, "algorithm": ALGORITHM_TOOLS}
    for category, tool_ids in expected.items():
        assert {tool.tool_id for tool in registry.tools if tool.category == category} == tool_ids
    for tool in registry.tools:
        directory = root / registry.runtimes[tool.runtime_id].directory
        if tool.category == "basic":
            assert directory == root / "tools/BasicOperations"
        else:
            assert directory.parent == root / "tools/RemoteSensingAlgorithms"
        assert (directory / "pyproject.toml").is_file()
        assert (directory / "uv.lock").is_file()


def test_registry_version_distinguishes_basic_only_custom_registries():
    tools = project_root() / "tools"
    data = json.loads((tools / "registry.json").read_bytes())
    schema = json.loads((tools / "registry.schema.json").read_bytes())
    assert data["schema_version"] == "4.0"
    assert schema == Registry.model_json_schema()
    data["tools"] = [entry for entry in data["tools"] if entry["category"] == "basic"]
    validator = Draft202012Validator(schema)
    validator.validate(data)
    Registry.model_validate(data)
    data["schema_version"] = "3.0"
    assert [list(error.path) for error in validator.iter_errors(data)] == [["schema_version"]]
    with pytest.raises(ValidationError, match="schema_version"):
        Registry.model_validate(data)


@pytest.mark.parametrize("old_name", ["rs_benchmark_mcp", "ERS", "RES"])
def test_legacy_registry_name_is_rejected(old_name):
    repo = project_root()
    data = json.loads((repo / "tools/registry.json").read_bytes())
    data["servers"]["unified"]["name"] = old_name

    with pytest.raises(ValidationError, match="everything-remote-sensing"):
        Registry.model_validate(data)
    schema = json.loads((repo / "tools/registry.schema.json").read_bytes())
    assert [list(error.path) for error in Draft202012Validator(schema).iter_errors(data)] == [
        ["servers", "unified", "name"],
    ]


def test_cardinality_numeric_schema_and_registry():
    with pytest.raises(ValidationError):
        OrientedDetectionRequest(inputs=[{"path": "data/a"}, {"path": "data/b"}])
    with pytest.raises(ValidationError):
        OrientedDetectionRequest(inputs=[{"path": "data/a"}], score_threshold=True)
    props = ShipClassificationRequest.model_json_schema()["properties"]
    assert props["inputs"]["minItems"] == 1 and props["top_k"]["minimum"] == 1
    assert not {"device", "batch_size", "model_id", "output_dir", "preview_limit", "response_format"} & props.keys()
    assert ModelListRequest.model_json_schema()["properties"] == {}
    registry = Registry.model_validate_json((project_root() / "tools/registry.json").read_text())
    expected = [
        "p2net", "p2net", "drnet", "polyworld", "pix2poly", "pix2poly",
        "roofmapnet", "asd",
    ] + ["basic_shared"] * 12 + [
        "samroad", "prithvi", "roofmaterial", "damagetriage",
        "hifrd_segformer", "sgg", "sgg",
    ]
    assert [t.runtime_id for t in registry.tools] == expected
    assert registry.runtimes["p2net"].directory != registry.runtimes["drnet"].directory
    anomaly = next(tool for tool in registry.tools if tool.tool_id == "asd_detect_anomalies")
    assert anomaly.task_ids == ["T07"] and anomaly.task_support == {"T07": "partial"}
    assert anomaly.element_ids == []
    assert registry.runtimes["asd"].module == "asd_tool.server"
    assert registry.runtimes["basic_shared"].module == "rs_basic_operations.server"
    assert registry.runtimes["basic_shared"].kind == "mcp"
    assert all(not tool.task_ids and not tool.element_ids for tool in registry.tools if tool.category == "basic")


def test_removed_runtime_ids_are_rejected_by_gateway_selection():
    from ers_mcp.gateway import BenchmarkGateway
    for runtime_id in ("flair", "satmae", "dpa", "fmow", "mstar_sca_conet", "tornadonet"):
        with pytest.raises(ValueError, match=f"Unknown runtime ID {runtime_id!r}"):
            BenchmarkGateway(runtime_ids=[runtime_id])


@pytest.mark.parametrize("old_output", [
    None,
    b"{invalid json",
    b"\xff",
    b'{"enum": [true, "other"]}',
    b'{"enum": ["other", 1]}',
])
def test_schema_export_preserves_equivalent_snapshots_and_updates_changes(tmp_path, monkeypatch, old_output):
    from mcp_server.scripts import export_schemas

    destination = tmp_path / "tools/contracts/schemas"
    destination.mkdir(parents=True)
    input_path = destination / "example.input.schema.json"
    existing_input = b'{"properties":{"value":{"type":"integer","title":"Value"}},"type":"object"}\n'
    input_path.write_bytes(existing_input)
    output_path = destination / "example.output.schema.json"
    if old_output is not None:
        output_path.write_bytes(old_output)
    registry_path = tmp_path / "tools/registry.schema.json"
    existing_registry = json.dumps(Registry.model_json_schema(), sort_keys=True).encode("utf-8")
    registry_path.write_bytes(existing_registry)
    tool = SimpleNamespace(
        name="example",
        input_schema={"type": "object", "properties": {"value": {"title": "Value", "type": "integer"}}},
        output_schema={"enum": [1, "other"]},
    )
    gateway = SimpleNamespace(start=AsyncMock(), close=AsyncMock(), tools=lambda: [tool])
    monkeypatch.setattr(export_schemas, "BenchmarkGateway", lambda: gateway)
    monkeypatch.setattr(export_schemas, "project_root", lambda: tmp_path)

    asyncio.run(export_schemas.export())

    assert input_path.read_bytes() == existing_input
    assert output_path.read_bytes() == b'{\n  "enum": [\n    1,\n    "other"\n  ]\n}\n'
    assert registry_path.read_bytes() == existing_registry


def test_cancelled_run_never_publishes_success(tmp_path):
    cancel = threading.Event()
    run = RunFiles(AssetPaths(data=tmp_path), "test", "run", cancel=cancel)
    cancel.set()
    with pytest.raises(ToolFailure):
        run.complete(None, "predictions", 20)
    run.fail(ToolFailure("CANCELLED", "cancelled").info)
    assert json.loads((run.path / "status.json").read_text())["status"] == "cancelled"
    assert not (run.path / "summary.json").exists()
