"""Inference-only CLI with the same strict request as MCP and Python."""
import argparse
import json
from pathlib import Path

from rs_tool_contracts.protocol import render
from rs_tool_contracts.execution import new_run_id
from rs_tool_contracts.models import ErrorInfo
from .api import OPERATION
from .contracts import AnomalyResponse


def main(argv=None):
    parser = argparse.ArgumentParser(description="ASD spectral anomaly sample inference")
    parser.add_argument("operation", choices=["predict"], nargs="?", default="predict")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--asset", action="append", help="Local absolute or data_root-relative image path; repeat for multiple images")
    source.add_argument("--input-json", type=Path, help="Local control file containing the strict inference request")
    args = parser.parse_args(argv)
    try:
        payload = json.loads(args.input_json.read_text(encoding="utf-8")) if args.input_json else {}
    except (OSError, ValueError) as error:
        response = AnomalyResponse(run_id=new_run_id(), status="error", error=ErrorInfo(
            code="ASSET_NOT_FOUND" if isinstance(error, FileNotFoundError) else "INVALID_INPUT",
            message="The local request control file could not be read as JSON.",
            suggestion="Supply an existing UTF-8 JSON object containing the inference request."))
        print(render(response).content[0].text)
        return 1
    if not isinstance(payload, dict):
        response = OPERATION.execute(payload)
        print(render(response).content[0].text)
        return 1
    if args.asset:
        payload["inputs"] = [{"path": path} for path in args.asset]
    response = OPERATION.execute(payload)
    print(render(response).content[0].text)
    return 0 if response.status == "success" else 1


if __name__ == "__main__":
    raise SystemExit(main())
