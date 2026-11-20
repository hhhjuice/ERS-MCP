"""Internal method backend managed by rs_benchmark_mcp."""
from rs_tool_contracts.protocol import method_server, run_stdio
from .api import OPERATIONS


def main():
    run_stdio(method_server("p2net_backend", OPERATIONS))


if __name__ == "__main__":
    main()
