"""Generate local client bindings; computed host paths are not repository logic."""
import argparse
import json
import os
from pathlib import Path
from rs_tool_contracts.paths import project_root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--format", choices=["json", "toml"], default="json")
    parser.add_argument("--config", type=Path, help="Local roots TOML saved in the client binding")
    args = parser.parse_args()
    root = project_root()
    env = {key: os.environ[key] for key in (
        "RS_BENCHMARK_DATA_ROOT", "RS_BENCHMARK_OUTPUT_ROOT",
        "RS_BENCHMARK_CONFIG", "RS_BENCHMARK_REGISTRY",
    ) if os.environ.get(key)}
    env["RS_BENCHMARK_ROOT"] = str(root)
    if args.config:
        env["RS_BENCHMARK_CONFIG"] = str(args.config.expanduser().resolve())
    elif "RS_BENCHMARK_CONFIG" not in env:
        local_config = root / "mcp_server/roots.local.toml"
        if local_config.is_file():
            env["RS_BENCHMARK_CONFIG"] = str(local_config)
    base = root
    if "RS_BENCHMARK_CONFIG" in env:
        config = Path(env["RS_BENCHMARK_CONFIG"]).expanduser()
        config = config if config.is_absolute() else root / config
        if not config.is_file():
            parser.error(f"Local roots configuration does not exist: {config}")
        config = config.resolve()
        env["RS_BENCHMARK_CONFIG"] = str(config)
        base = config.parent
    elif "RS_BENCHMARK_DATA_ROOT" not in env:
        env["RS_BENCHMARK_DATA_ROOT"] = str(root / "RS-Dataset/data")
        env.setdefault("RS_BENCHMARK_OUTPUT_ROOT", str(root / "RS-Dataset/outputs"))
    for key in ("RS_BENCHMARK_DATA_ROOT", "RS_BENCHMARK_OUTPUT_ROOT"):
        if key in env:
            path = Path(env[key]).expanduser()
            env[key] = str((path if path.is_absolute() else base / path).resolve())
    if "RS_BENCHMARK_REGISTRY" in env:
        env["RS_BENCHMARK_REGISTRY"] = str(Path(env["RS_BENCHMARK_REGISTRY"]).expanduser().resolve())
    servers = {}
    servers["rs_benchmark_mcp"] = {"command": "bash",
                                   "args": [str(root / "mcp_server/run.sh")], "env": env}
    if args.format == "json":
        print(json.dumps({"mcpServers": servers}, ensure_ascii=False, indent=2))
    else:
        print("[mcp]\ntimeout_s = 660")
        for name, server in servers.items():
            print(f'\n[mcp.servers.{name}]\ntransport = "stdio"\ncommand = "env"')
            # RSH supports env_from_env, but no fixed env table. Pass each local
            # assignment as one argv item; shell expansion is never involved.
            launch = [f"{key}={value}" for key, value in server["env"].items()]
            launch.extend([server["command"], *server["args"]])
            print("args = " + json.dumps(launch, ensure_ascii=False))


if __name__ == "__main__":
    main()
