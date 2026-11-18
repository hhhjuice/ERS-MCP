"""Export schemas from actual backend definitions, never a second signature inventory."""
import asyncio
import argparse
import json
from pathlib import Path
from rs_benchmark_mcp.gateway import BenchmarkGateway
from rs_tool_contracts.catalog import Registry
from rs_tool_contracts.paths import project_root


def _write_schema(path: Path, schema: dict) -> None:
    try:
        existing = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, UnicodeDecodeError, json.JSONDecodeError):
        pass
    else:
        # Sort object keys for comparison while preserving array order and JSON value types.
        if json.dumps(existing, sort_keys=True) == json.dumps(schema, sort_keys=True):
            return
    path.write_text(json.dumps(schema, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


async def export(registry=None):
    root = project_root()
    destination = root / "tools/contracts/schemas"
    destination.mkdir(exist_ok=True)
    gateway = BenchmarkGateway(registry_path=registry) if registry else BenchmarkGateway()
    try:
        await gateway.start()
        for tool in gateway.tools():
            for name, schema in (("input", tool.input_schema), ("output", tool.output_schema)):
                _write_schema(destination / f"{tool.name}.{name}.schema.json", schema)
    finally:
        await gateway.close()
    _write_schema(root / "tools/registry.schema.json", Registry.model_json_schema())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, help="Administrative registry selection; never a tool input")
    asyncio.run(export(parser.parse_args().registry))
