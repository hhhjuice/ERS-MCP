import argparse
import os
from pathlib import Path
from rs_tool_contracts.protocol import run_stdio
from .gateway import BenchmarkGateway


def main():
    parser = argparse.ArgumentParser(description="RS Benchmark unified MCP server")
    parser.add_argument("--config", type=Path, help="Local roots configuration TOML")
    parser.add_argument("--registry", type=Path, help="Maintenance-only registry override for candidate acceptance")
    parser.add_argument("--timeout", type=float, default=600)
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    if args.config:
        os.environ["RS_BENCHMARK_CONFIG"] = str(args.config.resolve())
    if args.registry:
        os.environ["RS_BENCHMARK_REGISTRY"] = str(args.registry.resolve())
    run_stdio(BenchmarkGateway(timeout=args.timeout).server())


if __name__ == "__main__":
    main()
