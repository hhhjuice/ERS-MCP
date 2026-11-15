"""Export schemas from actual backend definitions, never a second signature inventory."""
import asyncio
import argparse
import json
from pathlib import Path
from rs_benchmark_mcp.gateway import BenchmarkGateway
from rs_tool_contracts.catalog import Registry
from rs_tool_contracts.paths import project_root


async def export(registry=None):
    root = project_root()
    destination = root / "tools/contracts/schemas"
    destination.mkdir(exist_ok=True)
    gateway = BenchmarkGateway(registry_path=registry) if registry else BenchmarkGateway()
    try:
        await gateway.start()
        for tool in gateway.tools():
            for name, schema in (("input", tool.input_schema), ("output", tool.output_schema)):
                (destination / f"{tool.name}.{name}.schema.json").write_text(
                    json.dumps(schema, ensure_ascii=False, indent=2) + "\n")
    finally:
        await gateway.close()
    (root / "tools/registry.schema.json").write_text(json.dumps(Registry.model_json_schema(), ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, help="Administrative registry selection; never a tool input")
    asyncio.run(export(parser.parse_args().registry))
