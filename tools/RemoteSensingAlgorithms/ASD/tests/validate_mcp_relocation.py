"""Rebuild a relocated deployment and exercise its actual stdio MCP backend.

The server refuses original-repository file access and socket connections. Its
continuous score arrays must exactly match a supplied same-device acceptance
baseline. This is a maintenance test, excluded from the deployed wheel.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time


SCORE_KEYS = ("raw_model", "normalized_model", "raw_native", "normalized_native")
TOOL = "asd_detect_anomalies"

BOOTSTRAP = r'''
import json, os, pathlib, runpy, sys
original = pathlib.Path(sys.argv[1]).resolve()
deployed = pathlib.Path(sys.argv[2]).resolve()
evidence = pathlib.Path(sys.argv[3])
weights = deployed / "RS-Weights/ASD"
blocked = {"file": 0, "network": 0}
opened_weights = set()
def audit(event, args):
    if event == "open" and isinstance(args[0], (str, bytes)):
        path = pathlib.Path(os.fsdecode(args[0])).resolve()
        if path.is_relative_to(original):
            blocked["file"] += 1
            raise PermissionError("Original repository access is forbidden in MCP relocation acceptance")
        if path.is_relative_to(weights):
            opened_weights.add(path)
    if event == "socket.connect":
        blocked["network"] += 1
        raise PermissionError("Network access is forbidden in MCP relocation acceptance")
sys.addaudithook(audit)
from rs_tool_contracts.protocol import Operation
original_execute = Operation.execute
def observed_execute(self, arguments, *, assets=None, cancel=None):
    # Post-call observation only: preserve the original arguments and response.
    response = original_execute(self, arguments, assets=assets, cancel=cancel)
    modules = {name: pathlib.Path(module.__file__).resolve()
               for name, module in sys.modules.copy().items()
               if name.startswith(("asd_tool", "rs_tool_contracts")) and getattr(module, "__file__", None)}
    assert modules and all(path.is_relative_to(deployed) for path in modules.values()), modules
    assert opened_weights and all(path.is_relative_to(weights) for path in opened_weights)
    assert not any(blocked.values()), blocked
    evidence.write_text(json.dumps({"status": "passed", "response_status": response.status,
        "original_repository_guard_active": True, "network_guard_active": True,
        "blocked_attempts": blocked, "runtime_modules_from_relocated_deployment": True,
        "modules": {name: path.relative_to(deployed).as_posix() for name, path in modules.items()},
        "opened_model_files": sorted(path.relative_to(deployed).as_posix() for path in opened_weights)},
        ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return response
Operation.execute = observed_execute
sys.argv = ["asd_tool.server"]
runpy.run_module("asd_tool.server", run_name="__main__")
'''


def checksum(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def output_path(root, reference):
    parts = reference.split("/")
    require(parts[0] == "outputs" and all(part not in ("", ".", "..") for part in parts), "Invalid output reference")
    path = root.joinpath(*parts[1:]).resolve(strict=True)
    require(path.is_relative_to(root.resolve()), "Output reference escapes the relocated root")
    return path


def compare_scores(actual, expected):
    import numpy as np
    errors = {}
    with np.load(actual, allow_pickle=False) as left, np.load(expected, allow_pickle=False) as right:
        for key in SCORE_KEYS:
            a, b = left[key], right[key]
            require(a.shape == b.shape and a.dtype == b.dtype, f"{key}: shape/dtype differs after relocation")
            require(np.isfinite(a).all() and np.isfinite(b).all(), f"{key}: non-finite result")
            difference = float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))
            require(difference == 0, f"{key}: relocated MCP differs from same-device baseline by {difference}")
            errors[key] = difference
    return errors


async def run_device(device, args, repo, deployed, method, work, data, results, inputs, environment, components):
    from mcp import Client, StdioServerParameters
    tag = device.replace(":", "-")
    destination = args.output_dir / tag
    destination.mkdir()
    guard = work / f"{tag}-guard.json"
    parameters = StdioServerParameters(
        command=str(method / ".venv/bin/python"),
        args=["-B", "-c", BOOTSTRAP, str(repo), str(deployed), str(guard)],
        cwd=str(work), env=environment,
    )
    request = {"inputs": inputs, "device": device, "preview_limit": 100, "output_dir": f"outputs/{tag}"}
    async with Client(parameters, read_timeout_seconds=660) as client:
        published = {item.name: item for item in (await client.list_tools()).tools}
        require(set(published) == {TOOL}, "Relocated backend published an unexpected tool set")
        write_json(destination / "discovered-tool.json", published[TOOL].model_dump(mode="json", by_alias=True))
        result = await client.call_tool(TOOL, request, read_timeout_seconds=660)
        require(not result.is_error, f"Relocated MCP request failed: {result.structured_content}")
        body = result.structured_content
        require(body["status"] == "success", "MCP did not return success")
        require(body["runtime"]["device_actual"] == device, "MCP silently changed requested device")
        require(body["runtime"]["model_loads"] == 1, "A fresh relocated MCP connection loaded the model more than once")
        require(body["result"]["total_count"] == 5 and len(body["result"]["maps"]) == 5, "Relocation did not cover all five inputs")
        audit = json.loads(guard.read_text(encoding="utf-8"))
        require(audit["status"] == "passed" and audit["response_status"] == "success", "Relocation guard failed")
        require(not any(audit["blocked_attempts"].values()), "Inference attempted forbidden fallback access")
        opened = set(audit["opened_model_files"])
        for component in components:
            relative = "RS-Weights/ASD/" + component["file"]
            require(relative in opened, f"Deployed {component['role']} was not read by the relocated process")
        public_components = body["model"]["checkpoints"]
        require(len(public_components) == 5, "Model descriptor does not contain all deployed components")
        for component in public_components:
            reference = component["path"]
            require(reference.startswith("repo/RS-Weights/ASD/"), "Model descriptor points outside deployed assets")
            physical = deployed.joinpath(*reference.split("/")[1:]).resolve(strict=True)
            require(physical.is_relative_to((deployed / "RS-Weights/ASD").resolve()), "Model path escapes relocated weights")
            require(checksum(physical) == component["sha256"], "Deployed model descriptor digest mismatch")
        for artifact in body["artifacts"]:
            physical = output_path(results, artifact["path"])
            require(physical.stat().st_size == artifact["size_bytes"] and checksum(physical) == artifact["sha256"],
                    "Relocated artifact digest or size mismatch")
        # Check the MCP connection remains usable after the inference response.
        require({item.name for item in (await client.list_tools()).tools} == {TOOL}, "Backend disconnected after inference")
    baseline_dir = args.baseline_root / ("cpu" if device == "cpu" else "gpu")
    baseline = json.loads((baseline_dir / "full-five-response.json").read_text(encoding="utf-8"))
    require(baseline["status"] == "success" and baseline["runtime"]["device_actual"] == device,
            "Baseline is missing or was produced on a different device")
    errors = []
    for row, expected in zip(body["result"]["maps"], baseline["result"]["maps"]):
        require(row["input_index"] == expected["input_index"], "Input order changed after relocation")
        actual_path = output_path(results, row["scores_asset"])
        baseline_path = output_path(baseline_dir / "tool-outputs", expected["scores_asset"])
        errors.append({"input_index": row["input_index"], "max_abs_error": compare_scores(actual_path, baseline_path),
                       "baseline_scores_sha256": checksum(baseline_path), "relocated_scores_sha256": checksum(actual_path)})
    # Copy the full run, including raw arrays, processing history and success marker.
    first_score = output_path(results, body["result"]["maps"][0]["scores_asset"])
    shutil.copytree(first_score.parent, destination / "artifacts")
    write_json(destination / "response.json", body)
    write_json(destination / "guard.json", audit)
    write_json(destination / "comparison.json", errors)
    return {"device": device, "runtime": body["runtime"], "images": 5,
            "same_device_max_abs_error": max(value for row in errors for value in row["max_abs_error"].values()),
            "baseline_response_sha256": checksum(baseline_dir / "full-five-response.json"),
            "response_sha256": checksum(destination / "response.json"),
            "guard_sha256": checksum(destination / "guard.json"),
            "network_guard_active": True, "original_repository_guard_active": True,
            "blocked_attempts": audit["blocked_attempts"], "all_five_components_read_from_relocated_deployment": True,
            "runtime_modules_from_relocated_deployment": True, "mcp_connection_healthy_after_inference": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--devices", nargs="+", required=True)
    args = parser.parse_args()
    if any(device != "cpu" and not re.fullmatch(r"cuda:\d+", device) for device in args.devices):
        parser.error("Devices must be explicit cpu or cuda:N")
    require(len(args.devices) == len(set(args.devices)), "Duplicate devices are not allowed")
    repo = Path(__file__).resolve().parents[4]
    args.data_root = args.data_root.resolve(strict=True)
    args.baseline_root = args.baseline_root.resolve(strict=True)
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    try:
        with tempfile.TemporaryDirectory(prefix="rs ASD MCP 迁移 ") as temporary:
            work = Path(temporary)
            deployed, data, results = work / "部署 项目", work / "输入 影像", work / "输出 成果"
            data.mkdir()
            ignored = shutil.ignore_patterns(".venv", "__pycache__", ".pytest_cache", "tests", "build", "dist",
                                            "*.egg-info", "*.dist-info", "build-info")
            for relative in ("tools/contracts", "tools/RemoteSensingAlgorithms/ASD", "RS-Weights/ASD"):
                shutil.copytree(repo / relative, deployed / relative, ignore=ignored)
            shutil.copyfile(repo / "tools/registry.json", deployed / "tools/registry.json")
            require(not list(deployed.rglob("tests")), "Maintenance tests entered the deployment")
            source_manifest, inputs = [], []
            for index in range(1, 6):
                for suffix in ("", ".hdr"):
                    source = args.data_root / "test" / f"test{index}{suffix}"
                    target = data / f"observation-{index}{suffix}"
                    shutil.copyfile(source, target)
                    require(checksum(source) == checksum(target), "Anonymous staging changed an original input")
                    source_manifest.append({"relative_asset": target.name, "sha256": checksum(target),
                                            "size_bytes": target.stat().st_size})
                inputs.append({"path": f"data/observation-{index}", "object_id": f"observation-{index}"})
            write_json(args.output_dir / "input-manifest.json", source_manifest)
            method = deployed / "tools/RemoteSensingAlgorithms/ASD"
            environment = dict(os.environ, RS_BENCHMARK_ROOT=str(deployed), RS_BENCHMARK_DATA_ROOT=str(data),
                               RS_BENCHMARK_OUTPUT_ROOT=str(results), PYTHONPATH="", PYTHONDONTWRITEBYTECODE="1",
                               UV_OFFLINE="1", GDAL_VRT_ENABLE_PYTHON="NO", CUBLAS_WORKSPACE_CONFIG=":4096:8")
            for key in ("RS_BENCHMARK_CONFIG", "RS_BENCHMARK_REGISTRY", "RS_BENCHMARK_RUNTIME_ID"):
                environment.pop(key, None)
            build = subprocess.run(["uv", "sync", "--project", str(method), "--frozen", "--offline", "--python", "3.11"],
                                   cwd=work, env=environment, capture_output=True, text=True, timeout=600)
            (args.output_dir / "environment-build.log").write_text(build.stdout + build.stderr, encoding="utf-8")
            require(build.returncode == 0, "Frozen offline environment reconstruction failed; see environment-build.log")
            weights = deployed / "RS-Weights/ASD"
            components = json.loads((weights / "manifest.json").read_text(encoding="utf-8"))["components"]
            before = {path.name: checksum(path) for path in weights.iterdir() if path.is_file()}
            reports = [asyncio.run(run_device(device, args, repo, deployed, method, work, data, results,
                                              inputs, environment, components)) for device in args.devices]
            after = {path.name: checksum(path) for path in weights.iterdir() if path.is_file()}
            require(before == after, "Relocated weights/background changed during inference")
            require(all(checksum(data / entry["relative_asset"]) == entry["sha256"] for entry in source_manifest),
                    "Relocated source imagery changed during inference")
            report = {"status": "passed", "deployment_scope": "ASD method plus shared contracts, real stdio MCP backend",
                      "frozen_environment_rebuilt_offline": True, "chinese_and_space_paths": True,
                      "unrelated_cwd": True, "maintenance_tests_not_deployed": True, "ground_truth_read": False,
                      "weights_and_inputs_unchanged": True, "component_sha256": after, "devices": reports,
                      "test_script_sha256": checksum(__file__), "elapsed_seconds": time.perf_counter() - started}
        files = [{"path": path.relative_to(args.output_dir).as_posix(), "sha256": checksum(path), "size_bytes": path.stat().st_size}
                 for path in sorted(args.output_dir.rglob("*")) if path.is_file()]
        write_json(args.output_dir / "artifact-manifest.json", files)
        report["artifact_manifest_sha256"] = checksum(args.output_dir / "artifact-manifest.json")
        report["temporary_deployment_removed"] = True
        write_json(args.output_dir / "acceptance.json", report)
        print(json.dumps({"status": "passed", "devices": args.devices, "same_device_max_abs_error": 0.0}))
    except BaseException as error:
        write_json(args.output_dir / "failure.json", {"status": "failed", "error": type(error).__name__, "message": str(error)})
        raise


if __name__ == "__main__":
    main()
