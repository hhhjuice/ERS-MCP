import asyncio
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tomllib

import pytest
from mcp import Client, StdioServerParameters
from rs_tool_contracts.paths import AssetPaths

from deployment_expectations import PRODUCTION_TOOLS


REPO = Path(__file__).resolve().parents[2]
GENERATOR = REPO / "mcp_server/scripts/client_config.py"
RUN_GATEWAY = REPO / "mcp_server/run.sh"


def clean_environment():
    return {key: value for key, value in os.environ.items()
            if not key.startswith("RS_BENCHMARK_")}


def generate(format, cwd, *, env=None, options=()):
    environment = clean_environment()
    environment.update(env or {})
    result = subprocess.run(
        [sys.executable, "-B", str(GENERATOR), "--format", format, *options],
        cwd=cwd, env=environment, capture_output=True, text=True, check=True, timeout=15,
    )
    if format == "json":
        return json.loads(result.stdout)["mcpServers"]
    return tomllib.loads(result.stdout)["mcp"]["servers"]


@pytest.mark.parametrize("format", ["json", "toml"])
def test_generated_clients_start_in_a_clean_terminal(format, tmp_path):
    config = tmp_path / "full.toml"
    config.write_text("")
    servers = generate(format, tmp_path, options=("--config", config.name))

    async def check():
        assert set(servers) == {"rs_benchmark_mcp"}
        server = servers["rs_benchmark_mcp"]
        assert "env_from_env" not in server
        environment = clean_environment()
        environment.update(server.get("env", {}))
        params = StdioServerParameters(
            command=server["command"], args=server["args"],
            cwd=str(tmp_path), env=environment,
        )
        async with Client(params, read_timeout_seconds=120) as client:
            assert {tool.name for tool in (await client.list_tools()).tools} == PRODUCTION_TOOLS

    asyncio.run(check())


@pytest.mark.parametrize("format", ["json", "toml"])
@pytest.mark.parametrize("mode", ["defaults", "data_only", "output_only", "config", "local_config",
                                  "overrides", "local_overrides", "create_local_config",
                                  "create_local_config_with_overrides", "remove_local_config"])
def test_saved_paths_survive_terminal_and_workdir_changes(format, mode, tmp_path):
    # Quotes, Unicode and shell metacharacters must remain literal argv data.
    repo = tmp_path / "部署 'with spaces' $(touch INJECTED)"
    server_dir = repo / "mcp_server"
    server_dir.mkdir(parents=True)
    probe = (
        "import json; from rs_tool_contracts.paths import AssetPaths; "
        "print(json.dumps({key: str(path) for key, path "
        "in AssetPaths.from_environment().roots.items()}))"
    )
    (server_dir / "run.sh").write_text(
        f"#!/usr/bin/env bash\nexec {shlex.quote(sys.executable)} -B -c {shlex.quote(probe)}\n"
    )
    environment = {"RS_BENCHMARK_ROOT": str(repo)}
    options = []
    expected = {"repo": str(repo), "data": str(repo / "RS-Dataset/data"),
                "outputs": str(repo / "RS-Dataset/outputs")}
    if mode == "data_only":
        environment["RS_BENCHMARK_DATA_ROOT"] = "输入 with spaces"
        expected.update(data=str(repo / "输入 with spaces"),
                        outputs=str(repo / "输入 with spaces/tool-results"))
    if mode == "output_only":
        environment["RS_BENCHMARK_OUTPUT_ROOT"] = "成果 output"
        expected["outputs"] = str(repo / "成果 output")
    if mode == "create_local_config_with_overrides":
        environment.update(RS_BENCHMARK_DATA_ROOT="relative inputs",
                           RS_BENCHMARK_OUTPUT_ROOT="relative results")
    if mode in ("config", "local_config", "overrides", "local_overrides"):
        local_config = server_dir / "roots.local.toml"
        if mode in ("config", "overrides"):
            local_config.write_text('[paths]\ndata_root = "unselected"\n')
        config = local_config if mode in ("local_config", "local_overrides") else tmp_path / 'roots "本机" $cash.toml'
        config.write_text('[paths]\ndata_root = "inputs"\noutput_root = "results"\n')
        options = [] if config == local_config else ["--config", config.name]
        expected.update(data=str(config.parent / "inputs"), outputs=str(config.parent / "results"))
        if mode == "config":
            # An explicit flag takes precedence over the environment selection.
            environment["RS_BENCHMARK_CONFIG"] = str(local_config)
        if mode in ("overrides", "local_overrides"):
            # Relative environment overrides follow the existing TOML base rule.
            environment.update(RS_BENCHMARK_DATA_ROOT="影像 $cash 'quoted'",
                               RS_BENCHMARK_OUTPUT_ROOT="成果 output")
            if mode == "overrides":
                environment["RS_BENCHMARK_CONFIG"] = os.path.relpath(config, repo)
            options = []
            expected["data"] = str(config.parent / environment["RS_BENCHMARK_DATA_ROOT"])
            expected["outputs"] = str(config.parent / environment["RS_BENCHMARK_OUTPUT_ROOT"])
    if mode == "remove_local_config":
        (server_dir / "roots.local.toml").write_text('[paths]\ndata_root = "custom"\n')
    server = generate(format, tmp_path, env=environment, options=options)["rs_benchmark_mcp"]
    if mode == "remove_local_config":
        (server_dir / "roots.local.toml").unlink()
    if mode in ("config", "local_config"):
        # Updating the saved TOML must take effect at the next client launch.
        config.write_text('[paths]\ndata_root = "new-inputs"\noutput_root = "new-results"\n')
        expected.update(data=str(config.parent / "new-inputs"), outputs=str(config.parent / "new-results"))
    if mode in ("create_local_config", "create_local_config_with_overrides"):
        config = server_dir / "roots.local.toml"
        config.write_text('[paths]\ndata_root = "new-inputs"\noutput_root = "new-results"\n')
        expected.update(data=str(config.parent / environment.get("RS_BENCHMARK_DATA_ROOT", "new-inputs")),
                        outputs=str(config.parent / environment.get("RS_BENCHMARK_OUTPUT_ROOT", "new-results")))
    if mode == "create_local_config_with_overrides":
        manual = subprocess.run(
            ["bash", str(server_dir / "run.sh")], cwd=tmp_path.parent,
            env={**clean_environment(), **environment}, capture_output=True, text=True, check=True, timeout=15,
        )
        assert json.loads(manual.stdout) == expected
    launch_env = clean_environment()
    launch_env.update(server.get("env", {}))
    result = subprocess.run(
        [server["command"], *server["args"]], cwd=tmp_path.parent,
        env=launch_env, capture_output=True, text=True, check=True, timeout=15,
    )
    assert json.loads(result.stdout) == expected
    assert not (tmp_path.parent / "INJECTED").exists()


def test_missing_local_config_is_rejected(tmp_path):
    result = subprocess.run(
        [sys.executable, "-B", str(GENERATOR), "--config", "missing.toml"],
        cwd=tmp_path, env=clean_environment(), capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == 2
    assert "Local roots configuration does not exist" in result.stderr


def test_asset_paths_find_repo_local_config(monkeypatch, tmp_path):
    repo = tmp_path / "repo"
    config = repo / "mcp_server/roots.local.toml"
    config.parent.mkdir(parents=True)
    config.write_text('[paths]\ndata_root = "inputs"\n')
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RS_BENCHMARK_ROOT", str(repo))
    monkeypatch.delenv("RS_BENCHMARK_CONFIG", raising=False)
    monkeypatch.delenv("RS_BENCHMARK_OUTPUT_ROOT", raising=False)
    monkeypatch.setenv("RS_BENCHMARK_DATA_ROOT", "overridden-inputs")

    assets = AssetPaths.from_environment()

    assert assets.roots["data"] == config.parent / "overridden-inputs"
    assert assets.roots["outputs"] == config.parent / "overridden-inputs/tool-results"


@pytest.fixture
def local_gateway(tmp_path):
    repo = tmp_path / "repo"
    (repo / "tools").mkdir(parents=True)
    (repo / "resources").mkdir()
    (repo / "resources/instructions.md").write_text("Fixture instructions")
    config = repo / "mcp_server/roots.local.toml"
    config.parent.mkdir()
    config.write_text('[gateway]\nruntimes = ["test_one"]\n')
    registry = repo / "tools/registry.json"
    registry.write_text(json.dumps({
        "schema_version": "3.0",
        "servers": {"unified": {"name": "rs_benchmark_mcp", "environment": "mcp_server"}},
        "runtimes": {
            "test_one": {"kind": "in_process", "directory": "tools/one"},
            "test_two": {"kind": "in_process", "directory": "tools/two"},
            "unused": {"kind": "mcp", "directory": "tools/missing", "module": "missing"},
        },
        "tools": [
            {"tool_id": f"fixture_read_{name}", "method_id": name, "runtime_id": f"test_{name}",
             "category": "basic", "module": "fake_basic", "operation": name.upper()}
            for name in ("one", "two")
        ],
    }))
    env = clean_environment()
    env.update(RS_BENCHMARK_ROOT=str(repo), PYTHONPATH=str(Path(__file__).parent))
    return config, registry, env


def test_gateway_reads_local_runtime_selection_on_each_restart(tmp_path, local_gateway):
    config, _, env = local_gateway
    params = StdioServerParameters(command="bash", args=[str(RUN_GATEWAY)], cwd=str(tmp_path), env=env)

    async def list_tools():
        async with Client(params, read_timeout_seconds=10) as client:
            return [tool.name for tool in (await client.list_tools()).tools]

    assert asyncio.run(list_tools()) == ["fixture_read_one"]
    config.write_text('[gateway]\nruntimes = ["test_two"]\n')
    assert asyncio.run(list_tools()) == ["fixture_read_two"]


def test_list_runtimes_uses_full_registry_without_backend_environments(tmp_path, local_gateway):
    _, registry, env = local_gateway
    candidate = json.loads(registry.read_text())
    for runtime in candidate["runtimes"].values():
        runtime.update(kind="mcp", module="missing")
    registry.write_text(json.dumps(candidate))
    env["RS_BENCHMARK_REGISTRY"] = str(tmp_path / "missing-registry.json")
    command = [sys.executable, "-B", "-m", "rs_benchmark_mcp", "--list-runtimes",
               "--registry", str(registry.relative_to(tmp_path))]

    result = subprocess.run(command, cwd=tmp_path, env=env, input="", capture_output=True,
                            text=True, check=True, timeout=15)

    assert [line.split("\t") for line in result.stdout.splitlines()] == [
        ["runtime_id", "directory", "tools"],
        ["test_one", "tools/one", "1"], ["test_two", "tools/two", "1"],
        ["unused", "tools/missing", "0"],
    ]


@pytest.mark.parametrize("content,diagnostic", [
    ('gateway = "test_one"\n', "gateway must be a table"),
    ('[gateway]\nruntime = ["test_one"]\n', "Unknown gateway setting: runtime"),
    ('[gateway]\nruntimes = "test_one"\n', "gateway.runtimes"),
    ('[gateway]\nruntimes = [true]\n', "gateway.runtimes"),
    ('[gateway]\nruntimes = [\n', "roots.local.toml"),
])
def test_gateway_rejects_invalid_local_configuration(tmp_path, local_gateway, content, diagnostic):
    config, _, env = local_gateway
    config.write_text(content)
    command = [sys.executable, "-B", "-m", "rs_benchmark_mcp"]

    result = subprocess.run(command, cwd=tmp_path, env=env, input="", capture_output=True,
                            text=True, timeout=15)

    assert result.returncode == 2
    assert result.stdout == ""
    assert diagnostic in result.stderr
