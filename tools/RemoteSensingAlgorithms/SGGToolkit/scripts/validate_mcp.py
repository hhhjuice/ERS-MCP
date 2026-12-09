"""Verify the SGG backend directly over stdio MCP with a local or data_root-relative asset.

The device stays a deployment property (RS_TOOL_DEVICE), never a public
request field, matching the shared inference contracts.
"""
import argparse
import asyncio
import json
import os
from pathlib import Path
from mcp import Client, StdioServerParameters


async def run(args):
    directory = Path(__file__).resolve().parents[1]
    environment = {key: value for key, value in os.environ.items() if key.startswith("RS_")}
    params = StdioServerParameters(command=str(directory / ".venv/bin/python"),
                                   args=["-B", "-u", "-m", "sgg_tool.server"], cwd=str(directory),
                                   env=environment)
    async with Client(params, read_timeout_seconds=660) as client:
        catalog = await client.list_tools()
        arguments = {"inputs": [{"path": args.asset}]}
        result = await client.call_tool("sgg_predict_scene_graph", arguments)
        report = {"status": "passed" if not result.is_error else "failed",
                  "tools": [t.name for t in catalog.tools], "result": result.structured_content}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": report["status"]}))
    assert not result.is_error, result.content


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", required=True)
    parser.add_argument("--report", type=Path, required=True)
    asyncio.run(run(parser.parse_args()))
