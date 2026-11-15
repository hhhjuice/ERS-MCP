from rs_tool_contracts.protocol import method_server, run_stdio
from .api import OPERATIONS


def main():
    run_stdio(method_server("pix2poly_backend", OPERATIONS))


if __name__ == "__main__":
    main()
