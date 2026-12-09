"""Verify the Pix2Poly backend directly over stdio MCP with a local or data_root-relative asset."""
import argparse
import asyncio
import json
from pathlib import Path
from mcp import Client, StdioServerParameters


async def run(args):
    directory = Path(__file__).resolve().parents[1]
    params = StdioServerParameters(command=str(directory / ".venv/bin/python"),
                                   args=["-B", "-u", "-m", "pix2poly_tool.server"], cwd=str(directory))
    async with Client(params, read_timeout_seconds=660) as client:
        catalog = await client.list_tools()
        result = await client.call_tool("pix2poly_extract_building_polygons",
                                        {"inputs": [{"path": args.asset}], "device": args.device})
        report = {"status": "passed" if not result.is_error else "failed",
                  "tools": [t.name for t in catalog.tools], "result": result.structured_content}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": report["status"]}))
    assert not result.is_error, result.content


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--report", type=Path, required=True)
    asyncio.run(run(parser.parse_args()))
