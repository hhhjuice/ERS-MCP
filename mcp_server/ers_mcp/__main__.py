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
    parser = argparse.ArgumentParser(description="Everything Remote Sensing MCP server")
    parser.add_argument("--config", type=Path, help="Local TOML configuration for asset roots and enabled runtimes")
    parser.add_argument("--registry", type=Path, help="Maintenance-only registry override for candidate acceptance")
    parser.add_argument("--list-runtimes", action="store_true", help="List all runtimes in the registry and exit")
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--transport", choices=("stdio", "streamable-http"), default="stdio",
                        help="Server transport (default: stdio)")
    http = parser.add_argument_group("Streamable HTTP options")
    http.add_argument("--host", default="127.0.0.1", help="Listen address (default: 127.0.0.1)")
    http.add_argument("--port", type=int, default=8000, help="Listen port (default: 8000)")
    http.add_argument("--public-base-url", help="Public base URL, including any reverse proxy path prefix")
    http.add_argument("--max-upload-bytes", type=int, default=1024 ** 3,
                      help="Maximum size per upload (default: 1 GiB)")
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    if args.registry:
        os.environ["ERS_REGISTRY"] = str(args.registry.resolve())
    try:
        runtime_ids = None
        if not args.list_runtimes:
            config = resolve_config_path(args.config)
            if config is not None:
                runtime_ids = _runtime_ids(config)
                os.environ["ERS_CONFIG"] = str(config)
        gateway = BenchmarkGateway(timeout=args.timeout, runtime_ids=runtime_ids)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    if args.list_runtimes:
        counts = Counter(tool.runtime_id for tool in gateway.registry.tools)
        print("runtime_id\tdirectory\ttools")
        for runtime_id, runtime in gateway.registry.runtimes.items():
            print(runtime_id, runtime.directory, counts[runtime_id], sep="\t")
        return
    if args.transport == "stdio":
        run_stdio(gateway.server())
        return

    import uvicorn

    from .http import create_http_app

    try:
        app = create_http_app(gateway, host=args.host, port=args.port,
                              public_base_url=args.public_base_url, max_upload_bytes=args.max_upload_bytes)
    except ValueError as error:
        parser.error(str(error))
    uvicorn.run(app, host=args.host, port=args.port, workers=1, access_log=False, proxy_headers=False)


if __name__ == "__main__":
    main()
