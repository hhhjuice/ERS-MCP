"""Rebuild an isolated ASD deployment and deny original-workspace/network access."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


BOOTSTRAP = r'''
import contextlib, io, json, os, pathlib, runpy, sys
original, deployed, request, result = sys.argv[1:]
blocked = {"file": 0, "network": 0}
def audit(event, args):
    if event == "open" and isinstance(args[0], (str, bytes)):
        path = pathlib.Path(os.fsdecode(args[0])).absolute()
        if path.is_relative_to(original):
            blocked["file"] += 1
            raise PermissionError("Original workspace access is forbidden in relocation acceptance")
    if event == "socket.connect":
        blocked["network"] += 1
        raise PermissionError("Network access is forbidden in relocation acceptance")
sys.addaudithook(audit)
sys.argv = ["asd_tool", "predict", "--input-json", request]
capture = io.StringIO()
with contextlib.redirect_stdout(capture):
    try:
        runpy.run_module("asd_tool", run_name="__main__")
    except SystemExit as error:
        if error.code not in (None, 0):
            raise RuntimeError(capture.getvalue()) from error
response = json.loads(capture.getvalue())
assert response["status"] == "success", response
files = {name: module.__file__ for name, module in sys.modules.copy().items()
         if name.startswith(("asd_tool", "rs_tool_contracts")) and getattr(module, "__file__", None)}
assert all(pathlib.Path(path).resolve().is_relative_to(deployed) for path in files.values()), files
assert not any(blocked.values()), blocked
pathlib.Path(result).write_text(json.dumps({"response": response, "blocked_attempts": blocked,
    "runtime_modules_from_relocated_deployment": True, "network_guard_active": True,
    "original_workspace_guard_active": True}, ensure_ascii=False, indent=2))
'''


def checksum(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[4])
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--devices", nargs="+", default=["cpu", "cuda:0"])
    args = parser.parse_args()
    repo = args.repo.resolve(strict=True)
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(prefix="rs ASD 迁移 ") as temporary:
        work = Path(temporary)
        deployed, data, results = work / "部署 项目", work / "输入 影像", work / "输出 成果"
        data.mkdir()
        ignored = shutil.ignore_patterns(".venv", "__pycache__", ".pytest_cache", "tests", "build", "dist")
        for relative in ("tools/contracts", "tools/RemoteSensingAlgorithms/ASD", "RS-Weights/ASD"):
            shutil.copytree(repo / relative, deployed / relative, ignore=ignored)
        shutil.copyfile(repo / "tools/registry.json", deployed / "tools/registry.json")
        inputs = []
        for index in range(1, 6):
            for suffix in ("", ".hdr"):
                shutil.copyfile(args.data_root / "test" / f"test{index}{suffix}", data / f"observation-{index}{suffix}")
            inputs.append({"path": f"data/observation-{index}", "object_id": f"observation-{index}"})
        method = deployed / "tools/RemoteSensingAlgorithms/ASD"
        environment = dict(os.environ, RS_BENCHMARK_ROOT=str(deployed), RS_BENCHMARK_DATA_ROOT=str(data),
                           RS_BENCHMARK_OUTPUT_ROOT=str(results), PYTHONPATH="", PYTHONDONTWRITEBYTECODE="1",
                           UV_OFFLINE="1", GDAL_VRT_ENABLE_PYTHON="NO")
        for key in ("RS_BENCHMARK_CONFIG", "RS_BENCHMARK_REGISTRY"):
            environment.pop(key, None)
        command = ["uv", "sync", "--project", str(method), "--frozen", "--offline", "--python", "3.11"]
        build = subprocess.run(command, cwd=work, env=environment, capture_output=True, text=True, timeout=600)
        (out / "environment-build.log").write_text(build.stdout + build.stderr)
        if build.returncode:
            raise RuntimeError("Relocated frozen environment build failed; see environment-build.log")
        weights = deployed / "RS-Weights/ASD"
        before = {p.name: checksum(p) for p in weights.iterdir() if p.is_file()}
        reports = []
        for device in args.devices:
            tag = device.replace(":", "-")
            request = work / f"{tag}-request.json"
            request.write_text(json.dumps({"inputs": inputs, "device": device, "preview_limit": 100}))
            result = work / f"{tag}-result.json"
            process = subprocess.run([str(method / ".venv/bin/python"), "-B", "-c", BOOTSTRAP,
                str(repo), str(deployed), str(request), str(result)], cwd=work, env=environment,
                capture_output=True, text=True, timeout=600)
            (out / f"{tag}-stderr.log").write_text(process.stderr)
            if process.returncode:
                raise RuntimeError(f"Relocated inference failed on {device}; see stderr log")
            report = json.loads(result.read_text())
            response = report["response"]
            assert response["runtime"]["device_actual"] == device
            destination = out / tag
            destination.mkdir()
            for row in response["result"]["maps"]:
                source = results.joinpath(*row["scores_asset"].split("/")[1:])
                shutil.copyfile(source, destination / f"image-{row['input_index']}.npz")
            report["device"] = device
            (destination / "response.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
            reports.append({"device": device, "images": response["result"]["total_count"],
                "runtime": response["runtime"], "network_guard_active": True,
                "original_workspace_guard_active": True, "blocked_attempts": report["blocked_attempts"],
                "runtime_modules_from_relocated_deployment": True})
        after = {p.name: checksum(p) for p in weights.iterdir() if p.is_file()}
        assert before == after
        evidence = {"status": "passed", "deployment_scope": "ASD method and shared contracts; standalone CLI",
            "frozen_environment_rebuilt_offline": True, "unrelated_cwd": True,
            "chinese_and_space_paths": True, "maintenance_tests_not_deployed": True,
            "assets_unchanged": True, "component_sha256": after, "devices": reports}
        (out / "acceptance.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": "passed", "devices": args.devices}))


if __name__ == "__main__":
    main()
