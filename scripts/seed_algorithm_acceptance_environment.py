"""Offline seed from a same-ABI deployment, verifying installed RECORD hashes.

Frozen uv sync is still required afterwards. Native MMCV/torch-scatter wheels
and editable project packages are deliberately left to the frozen installer.
"""
import argparse
import base64
import csv
from email.parser import Parser
import hashlib
import json
from pathlib import Path
import shutil
import tomllib


def canonical(name):
    return name.lower().replace("_", "-").replace(".", "-")


def seed(source, target, lock, output):
    expected = {canonical(p["name"]): p["version"] for p in tomllib.loads(lock.read_text())["package"]}
    installed = {}
    for path in target.glob("*.dist-info/METADATA"):
        metadata = Parser().parsestr(path.read_text())
        installed[canonical(metadata["Name"])] = metadata["Version"]
    excluded = {"mmcv-full", "torch-scatter", "rs-tool-contracts", "rs-benchmark-sgg-toolkit-tool"}
    distributions = []
    for path in sorted(source.glob("*.dist-info/METADATA")):
        metadata = Parser().parsestr(path.read_text())
        name, version = canonical(metadata["Name"]), metadata["Version"]
        if name in excluded or expected.get(name) != version or installed.get(name) == version:
            continue
        record = path.parent / "RECORD"
        if not record.is_file():
            continue
        files = []
        with record.open() as stream:
            for relative, checksum, size in csv.reader(stream):
                relative = Path(relative)
                if relative.is_absolute() or ".." in relative.parts or "__pycache__" in relative.parts:
                    continue
                item = source / relative
                if not item.is_file():
                    raise ValueError(f"Missing installed {name} file: {relative}")
                with item.open("rb") as inp:
                    digest = hashlib.file_digest(inp, "sha256").digest()
                if checksum:
                    algorithm, wanted = checksum.split("=", 1)
                    if algorithm != "sha256" or base64.urlsafe_b64encode(digest).decode().rstrip("=") != wanted:
                        raise ValueError(f"Installed {name} RECORD mismatch: {relative}")
                destination = target / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(item, destination)
                files.append({"file": str(relative), "sha256": digest.hex(), "size_bytes": item.stat().st_size,
                              "record_hash_present": bool(checksum)})
        distributions.append({"name": name, "version": version, "files": files})
        output.write_text(json.dumps({"source": str(source), "distributions": distributions}, indent=2))
        print("verified/copied", name, version, len(files), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-site", type=Path, required=True)
    parser.add_argument("--target-site", type=Path, required=True)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    seed(arguments.source_site.resolve(), arguments.target_site.resolve(), arguments.lock.resolve(), arguments.output.resolve())
