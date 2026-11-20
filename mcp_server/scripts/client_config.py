"""Generate local client bindings; computed host paths are not repository logic."""
import argparse
import json
import os
from pathlib import Path
from rs_tool_contracts.catalog import UNIFIED_SERVER_NAME
from rs_tool_contracts.paths import project_root, resolve_config_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--format", choices=["json", "toml"], default="json")
    parser.add_argument("--config", type=Path, help="Local TOML configuration saved in the client binding")
    args = parser.parse_args()
    root = project_root()
    env = {key: os.environ[key] for key in (
        "RS_BENCHMARK_DATA_ROOT", "RS_BENCHMARK_OUTPUT_ROOT",
        "RS_BENCHMARK_REGISTRY",
    ) if os.environ.get(key)}
    env["RS_BENCHMARK_ROOT"] = str(root)
    # A repository-local default is rediscovered on every launch, including after removal.
    if args.config is not None or os.environ.get("RS_BENCHMARK_CONFIG"):
        try:
            env["RS_BENCHMARK_CONFIG"] = str(resolve_config_path(args.config, repo=root))
        except OSError as error:
            parser.error(str(error))
    if "RS_BENCHMARK_REGISTRY" in env:
        env["RS_BENCHMARK_REGISTRY"] = str(Path(env["RS_BENCHMARK_REGISTRY"]).expanduser().resolve())
    script = str(root / "mcp_server/run.sh")
    if args.format == "json":
        server = {"command": "bash", "args": [script], "env": env}
        print(json.dumps({"mcpServers": {UNIFIED_SERVER_NAME: server}}, ensure_ascii=False, indent=2))
    else:
        print('[mcp]\ntimeout_s = 660\n\n'
              f'[mcp.servers.{UNIFIED_SERVER_NAME}]\ntransport = "stdio"\ncommand = "env"')
        # RS-Harness accepts fixed environment assignments as literal argv items.
        launch = [f"{key}={value}" for key, value in env.items()]
        print("args = " + json.dumps([*launch, "bash", script], ensure_ascii=False))


if __name__ == "__main__":
    main()
