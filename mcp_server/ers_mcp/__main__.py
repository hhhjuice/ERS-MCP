import argparse
from collections import Counter
import os
from pathlib import Path

from rs_tool_contracts.paths import read_local_config, resolve_config_path
from rs_tool_contracts.protocol import run_stdio

from .gateway import BenchmarkGateway


def _runtime_ids(config):
    try:
        settings = read_local_config(config).get("gateway", {})
        if not isinstance(settings, dict):
            raise ValueError("gateway must be a table")
        unknown = settings.keys() - {"runtimes"}
        if unknown:
            raise ValueError(f"Unknown gateway setting: {', '.join(sorted(unknown))}")
        return settings.get("runtimes")
    except ValueError as error:
        raise ValueError(f"{config}: {error}") from error


def main():
    parser = argparse.ArgumentParser(description="ERS MCP server (Everything Remote Sensing)")
    parser.add_argument("--config", type=Path, help="Local TOML configuration for asset roots and enabled runtimes")
    parser.add_argument("--registry", type=Path, help="Maintenance-only registry override for candidate acceptance")
    parser.add_argument("--list-runtimes", action="store_true", help="List all runtimes in the registry and exit")
    parser.add_argument("--timeout", type=float, default=600)
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    if args.registry:
        os.environ["RS_BENCHMARK_REGISTRY"] = str(args.registry.resolve())
    try:
        runtime_ids = None
        if not args.list_runtimes:
            config = resolve_config_path(args.config)
            if config is not None:
                runtime_ids = _runtime_ids(config)
                os.environ["RS_BENCHMARK_CONFIG"] = str(config)
        gateway = BenchmarkGateway(timeout=args.timeout, runtime_ids=runtime_ids)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    if args.list_runtimes:
        counts = Counter(tool.runtime_id for tool in gateway.registry.tools)
        print("runtime_id\tdirectory\ttools")
        for runtime_id, runtime in gateway.registry.runtimes.items():
            print(runtime_id, runtime.directory, counts[runtime_id], sep="\t")
        return
    run_stdio(gateway.server())


if __name__ == "__main__":
    main()
