import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


REPO = Path(__file__).resolve().parents[2]
GENERATOR = REPO / "mcp_server/scripts/client_config.py"


@pytest.mark.parametrize("output_format", [None, "json"])
def test_http_binding_keeps_the_remote_endpoint_and_ignores_local_paths(tmp_path, output_format):
    url = "https://gateway.example.org/remote%20sensing/mcp"
    args = [sys.executable, str(GENERATOR)]
    if output_format is not None:
        args.extend(["--format", output_format])
    args.extend(["--transport", "streamable-http", "--url", url])
    result = subprocess.run(
        args,
        cwd=tmp_path, capture_output=True, text=True, timeout=15,
        env={**os.environ, "ERS_ROOT": str(tmp_path / "missing-repo"),
             "ERS_CONFIG": str(tmp_path / "missing.toml")},
    )

    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {"mcpServers": {"everything-remote-sensing": {"type": "http", "url": url}}}


def test_http_binding_rejects_removed_toml_format(tmp_path):
    result = subprocess.run(
        [sys.executable, str(GENERATOR), "--format", "toml",
         "--transport", "streamable-http", "--url", "https://gateway.example.org/mcp"],
        cwd=tmp_path, capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == 2
    assert "invalid choice" in result.stderr


@pytest.mark.parametrize("options, diagnostic", [
    (["--transport", "streamable-http"], "requires --url"),
    (["--url", "http://localhost:8000/mcp"], "requires --transport streamable-http"),
    (["--transport", "streamable-http", "--url", "ftp://gateway.example.org/mcp"], "HTTP(S)"),
    (["--transport", "streamable-http", "--url", "https://user:secret@gateway.example.org/mcp"], "credentials"),
    (["--transport", "streamable-http", "--url", "https://gateway.example.org/mcp#fragment"], "fragments"),
    (["--transport", "streamable-http", "--url", "http://localhost:bad/mcp"], "HTTP(S)"),
    (["--transport", "streamable-http", "--url", "https://gateway.example.org/mcp", "--config", "roots.toml"],
     "--config is only used for stdio"),
])
def test_client_binding_rejects_invalid_transport_options(tmp_path, options, diagnostic):
    result = subprocess.run(
        [sys.executable, str(GENERATOR), *options], cwd=tmp_path,
        capture_output=True, text=True, timeout=15,
    )

    assert result.returncode == 2
    assert result.stdout == ""
    assert diagnostic in result.stderr
    assert "secret" not in result.stderr


def test_list_runtimes_remains_available_with_http_transport(tmp_path):
    result = subprocess.run(
        [sys.executable, "-m", "ers_mcp", "--transport", "streamable-http",
         "--list-runtimes", "--config", str(tmp_path / "missing.toml")],
        cwd=REPO, capture_output=True, text=True, timeout=15,
        env={key: value for key, value in os.environ.items() if not key.startswith("ERS_")},
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines()[0] == "runtime_id\tdirectory\ttools"


def test_http_server_reports_invalid_port_as_a_cli_error(tmp_path):
    config = tmp_path / "roots.toml"
    config.write_text("")
    result = subprocess.run(
        [sys.executable, "-m", "ers_mcp", "--config", str(config),
         "--transport", "streamable-http", "--port", "65536"],
        cwd=REPO, capture_output=True, text=True, timeout=15,
        env={key: value for key, value in os.environ.items() if not key.startswith("ERS_")},
    )

    assert result.returncode == 2
    assert "error:" in result.stderr
    assert "65535" in result.stderr
