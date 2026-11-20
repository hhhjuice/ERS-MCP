"""Prove runtime independence using private mounts, no GPU and no network."""

import argparse
import asyncio
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

from p2net_tool.registry import TOOL_DIR

ROOT = TOOL_DIR.parents[2]
DATA_ROOT = Path(os.environ["RS_TEST_HIDDEN_DATA_ROOT"]) if os.environ.get("RS_TEST_HIDDEN_DATA_ROOT") else None


async def probe(request):
    from mcp import Client, StdioServerParameters
    import torch
    from p2net_tool import classify_ships

    assert not list((ROOT / "methods").iterdir())
    assert not list(DATA_ROOT.iterdir())
    assert not torch.cuda.is_available()
    python = classify_ships(**request)
    assert python["runtime"]["device_actual"] == "cpu"
    cli = subprocess.run([str(TOOL_DIR / ".venv/bin/p2net"), "predict", "--input-json",
                          str(Path(os.environ["RS_BENCHMARK_DATA_ROOT"]) / "request.json")], capture_output=True, text=True, check=True)
    cli = json.loads(cli.stdout)
    server = StdioServerParameters(command=str(TOOL_DIR / ".venv/bin/python"),
                                  args=["-m", "p2net_tool.server"], env=dict(os.environ))
    async with Client(server, read_timeout_seconds=120) as client:
        mcp = await client.call_tool("p2net_classify_ships", request)
        assert not mcp.is_error
        assert mcp.structured_content["result"]["predictions"] == python["result"]["predictions"]
    assert cli["result"]["predictions"] == python["result"]["predictions"]
    assert not any(str(ROOT / "methods") in str(getattr(module, "__file__", "")) for module in sys.modules.values())
    return {"methods_hidden": True, "external_data_and_checkpoints_hidden": True,
            "gpu_devices_hidden": True, "network_namespace_isolated": True,
            "python_cli_mcp_agree": True, "actual_device": python["runtime"]["device_actual"],
            "prediction": python["result"]["predictions"][0], "model": python["model"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--child", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.child:
        print(json.dumps(asyncio.run(probe(json.loads(args.child.read_text())))))
        return
    if args.output is None or args.data_root is None:
        parser.error("--output and --data-root are required")
    with tempfile.TemporaryDirectory(prefix="p2net-isolation-") as directory:
        temp = Path(directory)
        archive = args.data_root / "P²Net-Datasets/FGSCR-42-NoAug.zip"
        with zipfile.ZipFile(archive) as source:
            member = sorted(n for n in source.namelist() if '/test/' in n.lower() and n.endswith('.jpg'))[0]
            image = temp / "ship.jpg"
            image.write_bytes(source.read(member))
        request = temp / "request.json"
        request.write_text(json.dumps({"inputs": [{"path": "data/ship.jpg", "object_id": "ship-001"}], "device": "cpu"}))
        command = ["bwrap", "--unshare-user", "--unshare-pid", "--unshare-net", "--die-with-parent",
                   "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc",
                   "--tmpfs", "/tmp", "--ro-bind", str(temp), str(temp),
                   "--tmpfs", str(ROOT / "methods"), "--tmpfs", str(args.data_root.resolve()), "--chdir", str(temp),
                   str(TOOL_DIR / ".venv/bin/python"), str(Path(__file__).resolve()), "--child", str(request)]
        completed = subprocess.run(command, capture_output=True, text=True, timeout=180,
                                   env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", RS_TEST_HIDDEN_DATA_ROOT=str(args.data_root.resolve()), RS_BENCHMARK_DATA_ROOT=str(temp), RS_BENCHMARK_OUTPUT_ROOT="/tmp/generated", CUDA_VISIBLE_DEVICES=""))
        if completed.returncode:
            raise RuntimeError(completed.stderr + completed.stdout)
        result = json.loads(completed.stdout)
        baseline = ROOT / "docs/候选方法复现结果记录/P²Net-reproduction-results/FGSCR-42-NoAug-predictions.csv"
        with baseline.open() as stream:
            expected = next(row for row in csv.DictReader(stream) if row["image"] == member)
        assert int(expected["prediction"]) == result["prediction"]["class_index"]
        assert abs(float(expected["confidence"]) - result["prediction"]["confidence"]) < 1e-4
        result.update(source_archive=archive.relative_to(args.data_root).as_posix(), source_member=member, historical_prediction_agrees=True)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
