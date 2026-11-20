import argparse
import json
import sys

from rs_tool_contracts.protocol import render

from .api import OPERATION


def main(argv=None):
    parser = argparse.ArgumentParser(description="MSTAR SCA-CoNet SAR target inference")
    parser.add_argument("operation", nargs="?", choices=["classify"], default="classify")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--asset", action="append")
    source.add_argument("--input-json")
    args = parser.parse_args(argv)
    payload = json.loads(open(args.input_json, encoding="utf-8").read()) if args.input_json else {}
    if args.asset:
        payload["inputs"] = [{"path": item} for item in args.asset]
    response = OPERATION.execute(payload)
    print(render(response).content[0].text)
    if response.status != "success":
        sys.exit(1)
