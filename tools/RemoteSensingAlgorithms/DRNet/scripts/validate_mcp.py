"""Verify DRNet via the unified public MCP service using a local or data_root-relative asset."""
import argparse
import asyncio
import json
import os
from pathlib import Path
from mcp import Client, StdioServerParameters
from rs_tool_contracts.paths import project_root

async def run(args):
    root=project_root()
    params=StdioServerParameters(command="bash", args=[str(root/"mcp_server/run.sh")], env=dict(os.environ), cwd=str(root.parent))
    async with Client(params,read_timeout_seconds=660) as client:
        catalog=await client.list_tools()
        result=await client.call_tool("drnet_detect_oriented_objects",{"inputs":[{"path":args.asset}],"device":args.device})
        assert not result.is_error, result.content
        report={"status":"passed","tools":[t.name for t in catalog.tools],"result":result.structured_content}
    args.report.parent.mkdir(parents=True,exist_ok=True)
    args.report.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({"status":"passed","detections":report["result"]["result"]["total_count"]}))

if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset",required=True)
    parser.add_argument("--device",default="auto")
    parser.add_argument("--report",type=Path,required=True)
    asyncio.run(run(parser.parse_args()))
