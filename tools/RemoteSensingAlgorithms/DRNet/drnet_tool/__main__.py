"""v2 CLI: the same typed requests and responses as MCP/Python."""
from rs_tool_contracts.cli import main as cli_main
from .api import OPERATION


def main():
    cli_main({"detect": OPERATION}, "detect")


if __name__ == "__main__":
    main()
