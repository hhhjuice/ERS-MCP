"""Internal method backend managed by rs_benchmark_mcp."""
from rs_tool_contracts.protocol import method_server, run_stdio
from .api import OPERATION


def main():
    run_stdio(method_server("roofmapnet_backend", [OPERATION]))


if __name__ == "__main__":
    main()
