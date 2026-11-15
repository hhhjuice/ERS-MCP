"""v2 CLI: the same typed requests and responses as MCP/Python."""
from rs_tool_contracts.cli import main as cli_main
from .api import OPERATIONS


def main(argv=None):
    cli_main({"models": OPERATIONS[0], "predict": OPERATIONS[1]}, "predict", argv)
