"""CLI controls may locate a request file; inference assets accept local absolute or data_root-relative paths."""
import argparse
import json
from pathlib import Path
import sys


def main(operations, default, argv=None):
    parser = argparse.ArgumentParser(description="Remote sensing tool contract v4")
    parser.add_argument("operation", choices=list(operations), nargs="?", default=default)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--asset", action="append")
    source.add_argument("--input-json", type=Path)
    for field in ("top-k",):
        parser.add_argument("--" + field, type=int)
    parser.add_argument("--score-threshold", type=float)
    parser.add_argument("--no-visualize", action="store_true")
    args = parser.parse_args(argv)
    payload = json.loads(args.input_json.read_text(encoding="utf-8")) if args.input_json else {}
    if args.asset:
        payload["inputs"] = [{"path": item} for item in args.asset]
    for field in ("top_k", "score_threshold"):
        value = getattr(args, field)
        if value is not None:
            payload[field] = value
    if args.no_visualize:
        payload["visualize"] = False
    response = operations[args.operation].execute(payload)
    from .protocol import render
    print(render(response).content[0].text)
    if response.status != "success":
        sys.exit(1)
