"""Exercise original RGBA bytes through Python/CLI/MCP and isolated relocation."""
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from mcp import Client, StdioServerParameters
from rs_tool_contracts.paths import AssetPaths, project_root


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def native_result(body, assets):
    assert body["status"] == "success" and body["tool_version"] == "4.0.0", body
    image = body["result"]["image"]
    assert image["georeferenced"] and image["source_crs"] == "EPSG:4326"
    assert image["source"]["band_count"] == 4
    assert any(a["role"] == "geojson" for a in body["artifacts"])
    for artifact in body["artifacts"]:
        path = assets.resolve(artifact["path"])
        assert sha(path) == artifact["sha256"] and path.stat().st_size == artifact["size_bytes"]
    artifact = next(a for a in body["artifacts"] if a["role"] == "native_predictions")
    return json.loads(assets.resolve(artifact["path"]).read_text())


async def exercise(repo, data, output, cwd, device, original_registry, prefix=()):
    selected = dict(original_registry)
    selected["tools"] = [t for t in selected["tools"] if t["method_id"] == "drnet"]
    selected["runtimes"] = {k: v for k, v in selected["runtimes"].items() if k == "drnet"}
    registry = cwd / "drnet-registry.json"
    registry.write_text(json.dumps(selected))
    env = dict(os.environ, RS_BENCHMARK_ROOT=str(repo), RS_BENCHMARK_DATA_ROOT=str(data),
        RS_BENCHMARK_OUTPUT_ROOT=str(output), PYTHONPATH="", PYTHONDONTWRITEBYTECODE="1")
    env.pop("RS_BENCHMARK_CONFIG", None)
    env.pop("RS_BENCHMARK_REGISTRY", None)
    assets = AssetPaths(repo, data, output)
    payload = {"inputs": [{"path": "data/scene.tif"}], "device": device, "visualize": True}
    request = cwd / "request.json"
    request.write_text(json.dumps(payload))
    interpreter = repo / "tools/RemoteSensingAlgorithms/DRNet/.venv/bin/python"
    code = "import json,sys;from drnet_tool import detect_oriented_objects;print(json.dumps(detect_oriented_objects(**json.load(open(sys.argv[1])))))"
    results = []
    for command in ([str(interpreter), "-B", "-c", code, str(request)],
                    [str(interpreter), "-B", "-m", "drnet_tool", "--input-json", str(request)]):
        completed = subprocess.run([*prefix, *command], cwd=cwd, env=env, capture_output=True, text=True, timeout=300)
        if completed.returncode:
            raise RuntimeError(completed.stderr + completed.stdout)
        results.append(json.loads(completed.stdout))
    native = native_result(results[0], assets)
    assert native_result(results[1], assets) == native
    command = [*prefix, "bash", str(repo / "mcp_server/run.sh"), "--registry", str(registry)]
    params = StdioServerParameters(command=command[0], args=command[1:], cwd=str(cwd), env=env)
    async with Client(params, read_timeout_seconds=330) as client:
        listed = await client.list_tools()
        assert [t.name for t in listed.tools] == ["drnet_detect_oriented_objects"]
        for _ in range(2):
            call = await client.call_tool("drnet_detect_oriented_objects", payload)
            assert not call.is_error, call.content
            body = call.structured_content
            assert native_result(body, assets) == native
            assert body["runtime"]["model_loads"] == 1
            results.append(body)
    for path in output.rglob("*.json"):
        text = path.read_text()
        assert all(str(root) not in text for root in (repo, data, output))
    return {"status": "passed", "device": device, "detections": sum(map(len, native)),
        "native_sha256": hashlib.sha256(json.dumps(native).encode()).hexdigest(),
        "entrypoints": ["Python", "CLI", "MCP cold", "MCP warm"], "native_arrays_equal": True,
        "rgba_source_direct": True, "georeferencing_retained": True,
        "model_reused": True, "all_artifact_hashes_verified": True, "no_absolute_output_paths": True}


def copy_file(source, target):
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--relocate", action="store_true")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--archive-root", type=Path, help="Optional development archive root hidden during relocated inference")
    args = parser.parse_args()
    root = project_root()
    source = AssetPaths.from_environment().resolve(args.asset, must_exist=True)
    registry = json.loads((root / "tools/registry.json").read_text())
    registry["tools"] = [entry for entry in registry["tools"]
                         if entry["tool_id"] == "drnet_detect_oriented_objects"]
    report = {"tool_version": "4.0.0", "source_sha256": sha(source)}
    with tempfile.TemporaryDirectory(prefix="drnet-interfaces-") as temporary:
        work = Path(temporary)
        for label in (["original", "relocated"] if args.relocate else ["original"]):
            repo, prefix = root, []
            if label == "relocated":
                repo = work / "迁移 deployment"
                for name in ("tools/contracts", "mcp_server", "tools/RemoteSensingAlgorithms/DRNet", "prompts"):
                    shutil.copytree(root / name, repo / name, copy_function=copy_file,
                        ignore=shutil.ignore_patterns(".venv", ".python", ".cache", "__pycache__", ".pytest_cache", "outputs", ".toolchains", ".uv-cache", "*.egg-info"))
                (repo / "tools/registry.json").write_text(json.dumps(registry))
                if args.cache_dir is None:
                    parser.error("Relocation requires --cache-dir")
                for name in ("mcp_server", "tools/RemoteSensingAlgorithms/DRNet"):
                    subprocess.run(["uv", "sync", "--frozen", "--project", str(repo / name),
                        "--python", str(Path(sys.executable).resolve())], env=dict(os.environ,
                            UV_CACHE_DIR=str(args.cache_dir.resolve()), UV_LINK_MODE="copy"), check=True)
                prefix = ["bwrap", "--unshare-net", "--ro-bind", "/", "/", "--bind", "/tmp", "/tmp",
                    "--proc", "/proc", "--dev", "/dev", "--tmpfs", str(root)]
                if args.archive_root:
                    prefix += ["--tmpfs", str(args.archive_root.resolve())]
                prefix += ["--"]
                check = "import pathlib,socket;assert not pathlib.Path(" + repr(str(root / "methods")) + ").exists();assert len(socket.if_nameindex()) == 1"
                if args.archive_root:
                    check += ";assert not any(pathlib.Path(" + repr(str(args.archive_root.resolve())) + ").iterdir())"
                subprocess.run([*prefix, str(repo / "tools/RemoteSensingAlgorithms/DRNet/.venv/bin/python"), "-c", check], check=True)
            data, output, cwd = (work / (label + suffix) for suffix in (" data", " outputs", " unrelated cwd"))
            data.mkdir(); cwd.mkdir()
            shutil.copyfile(source, data / "scene.tif")
            report[label] = asyncio.run(exercise(repo, data, output, cwd, args.device, registry, prefix))
        if args.relocate:
            assert report["original"]["native_sha256"] == report["relocated"]["native_sha256"]
            report.update(frozen_environments_rebuilt=2, unicode_space_path=True,
                original_repository_hidden=True, offline_archives_hidden=bool(args.archive_root),
                network_disabled_during_inference=True, standalone_deployment=True)
    report["status"] = "passed"
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
