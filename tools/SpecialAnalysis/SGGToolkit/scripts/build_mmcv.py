"""Build the engine environment's MMCV dependency for sm_90, without system changes.

Downloads are exclusively CUDA compiler packages and MMCV source code.
No remote-sensing datasets or model checkpoints are accessed.

The CUDA 11.8 toolchain is unpacked under the scratch root (package-local
``.toolchains`` by default; override with ``RS_SGG_BUILD_SCRATCH`` when the
package volume is tight). The resulting wheel is written to ``.wheels/`` and
referenced by ``pyproject.toml``. Run after the stage-1 environment with
torch 2.0.0+cu118 exists (``.venv``), and before the final ``uv sync``:

    .venv/bin/python scripts/build_mmcv.py
"""

import concurrent.futures
import hashlib
import json
import os
import subprocess
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRATCH = Path(os.environ.get("RS_SGG_BUILD_SCRATCH") or ROOT / ".toolchains").resolve()
WORK = SCRATCH / "mmcv-build"
CUDA = WORK / "cuda-11.8"
CHANNEL = "https://conda.anaconda.org/nvidia/label/cuda-11.8.0/linux-64/"
PACKAGES = (
    ("cuda-nvcc-11.8.89-0.tar.bz2", "33f9af6dac16b94a7dc1111a18fd19bf"),
    ("cuda-cudart-11.8.89-0.tar.bz2", "b68c7ef3eda01e95d5903fb508c5e440"),
    ("cuda-cudart-dev-11.8.89-0.tar.bz2", "fda2522594365c493121c517d3cc5a29"),
    ("cuda-cccl-11.8.89-0.tar.bz2", "9c48a93deca9c86ab9393c717b55c89d"),
    ("libcublas-dev-11.11.3.6-0.tar.bz2", "d2097d064d1437dbbcce39c3e8018a4e"),
    ("libcurand-dev-10.3.0.86-0.tar.bz2", "5639b483c7c51ce2acb578444c0e10ce"),
    ("libcusparse-dev-11.7.5.86-0.tar.bz2", "e0c8805b9b08087d1cce37bcc270a3e4"),
    ("libcusolver-dev-11.4.1.48-0.tar.bz2", "eef8b2209666925de40dc52dc2bd0036"),
    ("cuda-driver-dev-11.8.89-0.tar.bz2", "afd39b647ee4eca8a36dc996da4915c4"),
)
MMCV_SOURCE_URL = (
    "https://files.pythonhosted.org/packages/c9/cc/"
    "21ba65de872f57418d8b233c718cddb6f55f86ef1aa399141344887c052c/"
    "mmcv-full-1.7.2.tar.gz")
MMCV_SOURCE_SHA256 = "aa276a2c68fa84db9bbcdcf6ae941e30f0cb4a7f175bd283516669e00bab3759"


def digest(path, algorithm):
    result = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def fetch(url, path, checksum, algorithm):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and digest(path, algorithm) == checksum:
        return path
    print("Environment dependency:", path.name, flush=True)
    temporary = path.with_name(path.name + ".part")
    with urllib.request.urlopen(url, timeout=60) as source, temporary.open("wb") as output:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            output.write(block)
    if digest(temporary, algorithm) != checksum:
        raise RuntimeError("Checksum mismatch: " + str(temporary))
    temporary.replace(path)
    return path


def prepare_package(package):
    name, checksum = package
    return fetch(CHANNEL + name, WORK / "packages" / name, checksum, "md5")


def main():
    CUDA.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        archives = list(pool.map(prepare_package, PACKAGES))
    if not (CUDA / "bin" / "nvcc").is_file():
        for archive in archives:
            with tarfile.open(archive) as stream:
                members = [member for member in stream.getmembers()
                           if not member.name.startswith("info/")]
                # These immutable compiler packages are from NVIDIA's own channel.
                stream.extractall(CUDA, members=members)
        # CUDA conda packages install libraries in lib rather than lib64.
        if not (CUDA / "lib64").exists():
            (CUDA / "lib64").symlink_to("lib", target_is_directory=True)
    sdist = fetch(MMCV_SOURCE_URL, WORK / "packages/mmcv-full-1.7.2.tar.gz",
                  MMCV_SOURCE_SHA256, "sha256")
    source_root = WORK / "mmcv-full-1.7.2"
    if not source_root.is_dir():
        with tarfile.open(sdist) as stream:
            stream.extractall(WORK)
    environment = os.environ.copy()
    environment.update(
        CUDA_HOME=str(CUDA), MMCV_WITH_OPS="1", FORCE_CUDA="1",
        TORCH_CUDA_ARCH_LIST="9.0+PTX", MAX_JOBS="16",
        CC="/usr/bin/gcc-11", CXX="/usr/bin/g++-11",
        PATH=str(CUDA / "bin") + ":" + str(ROOT / ".venv/bin") + ":" + environment["PATH"],
    )
    # Drive the legacy setup.py build through the package venv's own pip so the
    # build interpreter is pinned; a bare "pip" on PATH may belong to anyone.
    venv_python = str(ROOT / ".venv/bin/python")
    subprocess.run(["uv", "pip", "install", "--python", venv_python, "pip==24.0", "ninja==1.11.1.1"],
                   check=True, cwd=str(ROOT),
                   env={**os.environ, "PATH": str(ROOT / ".venv/bin") + ":" + os.environ.get("PATH", "")})
    print("Building MMCV 1.7.2 for H100 (sm_90) with CUDA 11.8", flush=True)
    subprocess.run(
        [venv_python, "-m", "pip", "wheel", "--no-build-isolation", "--no-deps",
         "--wheel-dir", str(ROOT / ".wheels"), str(source_root)],
        check=True, cwd=str(ROOT), env=environment)
    wheels = sorted((ROOT / ".wheels").glob("mmcv_full-1.7.2-cp310-cp310-*.whl"))
    if len(wheels) != 1:
        raise RuntimeError("Expected one freshly built MMCV wheel")
    manifest = {
        "cuda_version": "11.8.89", "cuda_architecture": "9.0+PTX",
        "compiler": "/usr/bin/g++-11", "wheel": str(wheels[0].relative_to(ROOT)),
        "wheel_sha256": digest(wheels[0], "sha256"),
        "source_sha256": MMCV_SOURCE_SHA256,
        "scratch": "package-local .toolchains" if SCRATCH == (ROOT / ".toolchains").resolve() else "external RS_SGG_BUILD_SCRATCH",
        "nvidia_packages": [
            {"name": path.name, "sha256": digest(path, "sha256"),
             "upstream_md5": checksum}
            for path, (_, checksum) in zip(archives, PACKAGES)],
    }
    destination = ROOT / "build-info/mmcv-build.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
