from rs_tool_contracts.protocol import method_server, run_stdio

from .api import OPERATION


def main():
    run_stdio(method_server("mstar_sca_conet_backend", [OPERATION]))


if __name__ == "__main__":
    main()
