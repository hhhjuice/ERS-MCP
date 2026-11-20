"""CLI shares all request validation and artifacts with Python and MCP."""
from rs_tool_contracts.cli import main as cli_main
from .api import OPERATION


def main():
    cli_main({"predict": OPERATION}, "predict")


if __name__ == "__main__":
    main()
