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

from deployment_expectations import PRODUCTION_TOOLS


REPO = Path(__file__).resolve().parents[2]
GENERATOR = REPO / "mcp_server/scripts/client_config.py"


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
    servers = generate(format, tmp_path)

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
@pytest.mark.parametrize("mode", ["defaults", "data_only", "output_only", "config", "local_config", "overrides", "local_overrides"])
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
    server = generate(format, tmp_path, env=environment, options=options)["rs_benchmark_mcp"]
    if mode in ("config", "local_config"):
        # Updating the saved TOML must take effect at the next client launch.
        config.write_text('[paths]\ndata_root = "new-inputs"\noutput_root = "new-results"\n')
        expected.update(data=str(config.parent / "new-inputs"), outputs=str(config.parent / "new-results"))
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
