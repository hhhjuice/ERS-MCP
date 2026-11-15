"""JSON CLI: identical typed requests to Python and MCP."""
from rs_tool_contracts.cli import main as contract_cli
from .api import OPERATIONS_BY_NAME


def main(argv=None):
    contract_cli(OPERATIONS_BY_NAME, "rasterio_read_raster_window", argv)


if __name__ == "__main__":
    main()
