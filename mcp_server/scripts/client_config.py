"""Generate client bindings for a local process or a Streamable HTTP endpoint."""
import argparse
import json
import os
from pathlib import Path
from urllib.parse import urlsplit

from rs_tool_contracts.catalog import UNIFIED_SERVER_NAME
from rs_tool_contracts.paths import project_root, resolve_config_path


TOML_HEADER = f'[mcp]\ntimeout_s = 660\n\n[mcp.servers.{UNIFIED_SERVER_NAME}]'


def _endpoint_url(value):
    invalid_url = "--url must be an absolute HTTP(S) URL for the MCP endpoint"
    try:
        url = urlsplit(value)
        port = url.port
    except ValueError:
        raise ValueError(invalid_url) from None
    if (url.scheme not in {"http", "https"} or not url.hostname or port == 0 or "\\" in value
            or any(character.isspace() or ord(character) < 32 or ord(character) == 127 for character in value)):
        raise ValueError(invalid_url)
    if url.username is not None or "#" in value:
        raise ValueError("--url must omit credentials and fragments")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--format", choices=["json", "toml"], default="json")
    parser.add_argument("--transport", choices=("stdio", "streamable-http"), default="stdio")
    parser.add_argument("--url", help="Streamable HTTP MCP endpoint URL (including its path)")
    parser.add_argument("--config", type=Path, help="Local TOML configuration saved in the client binding")
    args = parser.parse_args()
    if args.transport == "streamable-http":
        if args.url is None:
            parser.error("--transport streamable-http requires --url")
        if args.config is not None:
            parser.error("--config is only used for stdio")
        try:
            url = _endpoint_url(args.url)
        except ValueError as error:
            parser.error(str(error))
        if args.format == "json":
            server = {"type": "http", "url": url}
            print(json.dumps({"mcpServers": {UNIFIED_SERVER_NAME: server}}, ensure_ascii=False, indent=2))
        else:
            print(TOML_HEADER)
            print('transport = "http"')
            print("url = " + json.dumps(url, ensure_ascii=False))
        return
    if args.url is not None:
        parser.error("--url requires --transport streamable-http")

    root = project_root()
    env = {key: os.environ[key] for key in (
        "ERS_DATA_ROOT", "ERS_OUTPUT_ROOT",
        "ERS_REGISTRY",
    ) if os.environ.get(key)}
    env["ERS_ROOT"] = str(root)
    # A repository-local default is rediscovered on every launch, including after removal.
    if args.config is not None or os.environ.get("ERS_CONFIG"):
        try:
            env["ERS_CONFIG"] = str(resolve_config_path(args.config, repo=root))
        except OSError as error:
            parser.error(str(error))
    if "ERS_REGISTRY" in env:
        env["ERS_REGISTRY"] = str(Path(env["ERS_REGISTRY"]).expanduser().resolve())
    script = str(root / "mcp_server/run.sh")
    if args.format == "json":
        server = {"command": "bash", "args": [script], "env": env}
        print(json.dumps({"mcpServers": {UNIFIED_SERVER_NAME: server}}, ensure_ascii=False, indent=2))
    else:
        print(TOML_HEADER)
        print('transport = "stdio"\ncommand = "env"')
        # RS-Harness accepts fixed environment assignments as literal argv items.
        launch = [f"{key}={value}" for key, value in env.items()]
        print("args = " + json.dumps([*launch, "bash", script], ensure_ascii=False))


if __name__ == "__main__":
    main()
