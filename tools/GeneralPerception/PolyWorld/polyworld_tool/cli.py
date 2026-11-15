from rs_tool_contracts.cli import main as contract_cli
from .api import OPERATIONS


def main(argv=None):
    import sys
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments and arguments[0] == "predict":
        arguments[0] = OPERATIONS[0].name
    contract_cli({op.name: op for op in OPERATIONS}, OPERATIONS[0].name, arguments)


if __name__ == "__main__":
    main()
