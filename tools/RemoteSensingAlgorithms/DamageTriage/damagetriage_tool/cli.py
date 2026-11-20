import argparse,json,sys
from rs_tool_contracts.protocol import render
from .api import OPERATION


def main(argv=None):
    parser=argparse.ArgumentParser(description="Damage-TriageFormer building damage inference")
    parser.add_argument("operation",nargs="?",choices=["classify"],default="classify")
    parser.add_argument("--input-json")
    parser.add_argument("--asset")
    parser.add_argument("--footprints")
    args=parser.parse_args(argv)
    if args.input_json:
        payload=json.loads(open(args.input_json,encoding="utf-8").read())
    else:
        if not args.asset or not args.footprints:
            parser.error("--asset and --footprints are required without --input-json")
        payload={"inputs":[{"path":args.asset}],"footprints":{"path":args.footprints}}
    response=OPERATION.execute(payload)
    print(render(response).content[0].text)
    if response.status!="success": sys.exit(1)
