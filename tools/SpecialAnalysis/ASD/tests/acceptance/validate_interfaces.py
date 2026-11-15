"""Real Python/CLI/category-stdio agreement and backend lifecycle acceptance.

Run in the ASD method environment; the category implementation is imported from
this checkout for lifecycle controls, while actual category and method calls
use their installed stdio servers. This maintenance script is not published.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from validate_asd import SCORE_KEYS, check, compare_arrays, copy_originals, load_complete, sha256, write_json


TOOL = "asd_detect_anomalies"


def verify_artifacts(body, assets):
    for artifact in body["artifacts"]:
        path = assets.resolve(artifact["path"], must_exist=True)
        check(path.stat().st_size == artifact["size_bytes"], "Artifact byte count differs from public metadata")
        check(sha256(path) == artifact["sha256"], "Artifact digest differs from public metadata")


def score_arrays(body, assets):
    import numpy as np
    complete = load_complete(body, assets)
    verify_artifacts(body, assets)
    result = {}
    for row in complete["maps"]:
        with np.load(assets.resolve(row["scores_asset"], must_exist=True), allow_pickle=False) as arrays:
            check(set(SCORE_KEYS) <= set(arrays.files), "Quantitative score artifact is incomplete")
            result[row["input_index"]] = {key: arrays[key].copy() for key in SCORE_KEYS}
    return result


def compare_scores(actual, expected, label):
    check(actual.keys() == expected.keys(), f"{label}: input coverage changed")
    errors = {}
    for index in actual:
        errors[str(index)] = {key: compare_arrays(actual[index][key], expected[index][key],
                                                f"{label}/{index}/{key}", tolerance=0)
                              for key in SCORE_KEYS}
    return errors


def record_body(directory, name, body, assets, device):
    check(body["status"] == "success", f"{name}: {body.get('error')}")
    check(body["runtime"]["device_actual"] == device, f"{name}: actual device differs from request")
    write_json(directory / f"{name}-response.json", body)
    verify_artifacts(body, assets)
    return {"case": name, "runtime": body["runtime"], "artifacts": body["artifacts"]}


def subprocess_interface(args, interface, payload, env, directory):
    request = directory / f"{interface}-request.json"
    write_json(request, payload)
    if interface == "python":
        command = [sys.executable, "-B", "-c",
                   "import json,sys; from asd_tool.api import detect_anomalies; "
                   "print(json.dumps(detect_anomalies(**json.load(open(sys.argv[1])))))", str(request)]
    else:
        command = [sys.executable, "-B", "-m", "asd_tool", "predict", "--input-json", str(request)]
    process = subprocess.run(command, cwd=directory, env=env, capture_output=True, text=True, timeout=660)
    (directory / f"{interface}-stderr.log").write_text(process.stderr, encoding="utf-8")
    (directory / f"{interface}-stdout.log").write_text(process.stdout, encoding="utf-8")
    check(process.returncode == 0, f"{interface} interface failed; see saved logs")
    return json.loads(process.stdout)


async def interfaces(args, repo, inputs, assets, env, directory):
    from mcp import Client, StdioServerParameters
    payload = {"inputs": inputs, "device": args.device, "preview_limit": 100}
    evidence = []
    python_body = subprocess_interface(args, "python", {**payload, "output_dir": "outputs/python"}, env, directory)
    evidence.append(record_body(directory, "python", python_body, assets, args.device))
    baseline = score_arrays(python_body, assets)
    cli_body = subprocess_interface(args, "cli", {**payload, "output_dir": "outputs/cli"}, env, directory)
    cli_record = record_body(directory, "cli", cli_body, assets, args.device)
    cli_record["agreement_max_abs_error"] = compare_scores(score_arrays(cli_body, assets), baseline, "python-vs-cli")
    evidence.append(cli_record)
    command = ["bash", str(repo / "mcp_server/run.sh"), "--registry", str(args.registry)]
    parameters = StdioServerParameters(command=command[0], args=command[1:], cwd=str(directory), env=env)
    async with Client(parameters, read_timeout_seconds=660) as client:
        tools = {item.name: item for item in (await client.list_tools()).tools}
        check(TOOL in tools, "ASD is absent from the unified service tools/list")
        discovered = tools[TOOL].model_dump(mode="json", by_alias=True)
        write_json(directory / "discovered-tool.json", discovered)

        async def call(name, request):
            response = await client.call_tool(TOOL, request, read_timeout_seconds=660)
            check(not response.is_error, f"{name}: stdio call failed: {response.structured_content}")
            body = response.structured_content
            record = record_body(directory, name, body, assets, args.device)
            check(body["runtime"]["model_loads"] == 1, "Persistent stdio connection reloaded the unchanged model")
            evidence.append(record)
            return body, record

        initial, initial_record = await call("stdio", {**payload, "output_dir": "outputs/stdio"})
        initial_record["agreement_max_abs_error"] = compare_scores(score_arrays(initial, assets), baseline, "python-vs-stdio")
        for limit in (0, 1, 100):
            name = f"preview-{limit}"
            body, record = await call(name, {**payload, "output_dir": f"outputs/{name}", "preview_limit": limit})
            result = body["result"]
            check(result["total_count"] == len(inputs), "Preview changed total input count")
            check(result["returned_count"] == min(limit, len(inputs)), "Preview returned count is incorrect")
            check(len(result["maps"]) == min(limit, len(inputs)), "Preview map truncation is incorrect")
            check(result["preview_truncated"] == (len(inputs) > limit), "Preview truncation flag is incorrect")
            check(len(result["images"]) == len(inputs), "Preview truncated physical observation metadata")
            record["agreement_max_abs_error"] = compare_scores(score_arrays(body, assets), baseline, name)
            record["preview_limit"] = limit
            record["complete_npz_count"] = len(score_arrays(body, assets))
        first, first_record = await call("sequence-a1", {**payload, "inputs": inputs[:1], "output_dir": "outputs/sequence-a1"})
        await call("sequence-b", {**payload, "inputs": inputs[1:2], "output_dir": "outputs/sequence-b"})
        repeated, repeated_record = await call("sequence-a2", {**payload, "inputs": inputs[:1], "output_dir": "outputs/sequence-a2"})
        repeated_record["sequence_a_b_a_max_abs_error"] = compare_scores(score_arrays(repeated, assets), score_arrays(first, assets), "A-B-A")
    return {"status": "passed", "real_unified_stdio": True, "server": "rs_benchmark_mcp",
            "continuous_connection_model_loads": 1, "cases": evidence}


def assert_interrupted(directory):
    statuses = [json.loads(path.read_text(encoding="utf-8"))["status"] for path in directory.rglob("status.json")]
    check("success" not in statuses, "Interrupted run has a success marker")
    check(not list(directory.rglob("summary.json")), "Interrupted run has a consumable success summary")
    return {"statuses": statuses, "success_summary_present": False,
            "partial_artifact_count": sum(1 for path in directory.rglob("*") if path.is_file())}


async def wait_running(task, directory, *, timeout=60):
    deadline = asyncio.get_running_loop().time() + timeout
    while True:
        for path in directory.rglob("status.json"):
            try:
                if json.loads(path.read_text(encoding="utf-8"))["status"] == "running":
                    return
            except (FileNotFoundError, json.JSONDecodeError):
                pass
        check(not task.done(), "Cancellation probe completed before a running marker was observed")
        check(asyncio.get_running_loop().time() < deadline, "Cancellation probe produced no running marker")
        await asyncio.sleep(.01)


async def lifecycle(args, inputs, assets, directory):
    from rs_benchmark_mcp.gateway import BenchmarkGateway
    gateway = BenchmarkGateway(registry_path=args.registry, timeout=.05)
    payload = {"inputs": inputs[:1], "device": args.device, "preview_limit": 100}
    output = assets.roots["outputs"]
    try:
        await gateway.start()
        backend = gateway.backends["asd"]
        timeout_response = await gateway.call(TOOL, {**payload, "output_dir": "outputs/lifecycle/timeout"})
        check(timeout_response.is_error, "Timeout unexpectedly succeeded")
        check(timeout_response.structured_content["error"]["code"] == "BACKEND_TIMEOUT", "Timeout returned an unexpected error code")
        write_json(directory / "timeout-response.json", timeout_response.structured_content)
        timeout_files = assert_interrupted(output / "lifecycle/timeout")
        backend.timeout = 600
        recovered = await gateway.call(TOOL, {**payload, "output_dir": "outputs/lifecycle/after-timeout"})
        check(not recovered.is_error, "Explicit recovery after timeout failed")
        recovery_timeout = record_body(directory, "recovery-timeout", recovered.structured_content, assets, args.device)
        check(recovered.structured_content["runtime"]["model_loads"] == 1, "Timeout recovery retained an old model process")
        check(backend.starts >= 2, "Backend did not restart after timeout")
        starts_after_timeout = backend.starts

        active_payload = {**payload, "inputs": payload["inputs"] * 32, "output_dir": "outputs/lifecycle/active-cancel"}
        active = asyncio.create_task(gateway.call(TOOL, active_payload))
        active_directory = output / "lifecycle/active-cancel"
        await wait_running(active, active_directory)
        queued_directory = output / "lifecycle/queued-cancel"
        queued = asyncio.create_task(gateway.call(TOOL, {**payload, "output_dir": "outputs/lifecycle/queued-cancel"}))
        deadline = asyncio.get_running_loop().time() + 10
        while backend.queue.qsize() < 1:
            check(not active.done() and not queued.done(), "Queue cancellation probe lost the active request")
            check(asyncio.get_running_loop().time() < deadline, "Second request was not queued")
            await asyncio.sleep(.005)
        check(backend.current is not None and backend.current.arguments["output_dir"] == active_payload["output_dir"],
              "The request selected for queued cancellation is already running")
        queued.cancel()
        await asyncio.gather(queued, return_exceptions=True)
        await asyncio.sleep(.05)
        check(not queued_directory.exists(), "A cancelled queued request started an output run")
        check(not active.done(), "Active work ended before the active-cancellation check")
        check(backend.starts == starts_after_timeout, "Cancelling a queued request restarted the active backend")
        active.cancel()
        await asyncio.gather(active, return_exceptions=True)
        after_cancel = await gateway.call(TOOL, {**payload, "output_dir": "outputs/lifecycle/after-cancel"})
        check(not after_cancel.is_error, "Explicit recovery after active cancellation failed")
        recovery_cancel = record_body(directory, "recovery-cancel", after_cancel.structured_content, assets, args.device)
        check(after_cancel.structured_content["runtime"]["model_loads"] == 1, "Cancellation recovery did not start a fresh model")
        check(backend.starts > starts_after_timeout, "Backend did not restart after active cancellation")
        check(not queued_directory.exists(), "Previously cancelled queued work was replayed after restart")
        compare_scores(score_arrays(after_cancel.structured_content, assets), score_arrays(recovered.structured_content, assets),
                       "timeout-recovery-vs-cancel-recovery")
        evidence = {"status": "passed", "timeout_seconds": .05, "timeout_code": "BACKEND_TIMEOUT",
                    "timeout_files": timeout_files, "active_cancel_observed_running_marker": True,
                    "active_cancel_files": assert_interrupted(active_directory),
                    "queued_cancel_never_started": True, "queued_cancel_did_not_restart_active_backend": True,
                    "backend_starts_after_timeout": starts_after_timeout, "backend_starts_after_cancel": backend.starts,
                    "recovery_after_timeout": recovery_timeout, "recovery_after_cancel": recovery_cancel}
    finally:
        await gateway.close()
    check(all(backend.task.done() for backend in gateway.backends.values()), "Category close left backend worker tasks alive")
    evidence["gateway_workers_closed"] = True
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--registry", type=Path)
    args = parser.parse_args()
    if args.device != "cpu" and not re.fullmatch(r"cuda:\d+", args.device):
        parser.error("An explicit cpu or cuda:N device is required")
    from rs_tool_contracts.paths import AssetPaths, project_root
    repo = project_root()
    sys.path.insert(0, str(repo / "mcp_server"))
    args.registry = (args.registry or repo / "tools/registry.json").resolve(strict=True)
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    args.data_root = args.data_root.resolve(strict=True)
    started = time.perf_counter()
    try:
        data = args.output_dir / "anonymous-inputs"
        data.mkdir()
        inputs, original_manifest = copy_originals(args.data_root, data)
        write_json(args.output_dir / "original-input-manifest.json", original_manifest)
        assets = AssetPaths(repo=repo, data=data, outputs=args.output_dir / "tool-outputs")
        environment = dict(os.environ, RS_BENCHMARK_ROOT=str(repo), RS_BENCHMARK_DATA_ROOT=str(data),
                           RS_BENCHMARK_OUTPUT_ROOT=str(assets.roots["outputs"]), RS_BENCHMARK_REGISTRY=str(args.registry),
                           PYTHONDONTWRITEBYTECODE="1", CUBLAS_WORKSPACE_CONFIG=":4096:8")
        environment.pop("PYTHONPATH", None)
        # Gateway workers inherit these roots; subprocess interfaces receive the same values explicitly.
        os.environ.update({key: value for key, value in environment.items() if key.startswith("RS_BENCHMARK_")})
        interface_result = asyncio.run(interfaces(args, repo, inputs, assets, environment, args.output_dir))
        lifecycle_result = asyncio.run(lifecycle(args, inputs, assets, args.output_dir))
        payloads = [{"path": path.relative_to(args.output_dir).as_posix(), "sha256": sha256(path),
                     "size_bytes": path.stat().st_size}
                    for path in sorted(assets.roots["outputs"].rglob("*")) if path.is_file()]
        write_json(args.output_dir / "artifact-manifest.json", payloads)
        report = {"status": "passed", "device_requested": args.device,
                  "interfaces": interface_result, "lifecycle": lifecycle_result,
                  "source_sha256": {path.name: sha256(path) for path in [Path(__file__), Path(__file__).with_name("validate_asd.py")]},
                  "registry_sha256": sha256(args.registry), "ground_truth_read": False,
                  "artifact_manifest_sha256": sha256(args.output_dir / "artifact-manifest.json"),
                  "elapsed_seconds": time.perf_counter() - started}
        write_json(args.output_dir / "acceptance.json", report)
        print(json.dumps({"status": "passed", "device": args.device, "interfaces": ["python", "cli", "category-stdio"],
                          "lifecycle": "timeout, queued cancellation, active cancellation and explicit recovery"}))
    except BaseException as error:
        write_json(args.output_dir / "failure.json", {"status": "failed", "error": type(error).__name__, "message": str(error)})
        raise


if __name__ == "__main__":
    main()
