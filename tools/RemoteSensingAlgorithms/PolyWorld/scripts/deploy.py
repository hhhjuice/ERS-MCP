"""Offline asset preparation; inference never downloads or locates archives."""
import argparse
import hashlib
from pathlib import Path
import shutil
from rs_tool_contracts.method_runtime import weight_components


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for role in ("backbone", "vertex-head", "matching"):
        parser.add_argument("--" + role, type=Path, required=True)
    args = parser.parse_args()
    root, components = weight_components("PolyWorld")
    sources = {"backbone": args.backbone, "segmentation_head": args.vertex_head, "matching": args.matching}
    for component in components:
        source = sources[component["role"]]
        if source.stat().st_size != component["size_bytes"] or digest(source) != component["sha256"]:
            raise ValueError(f"Source checksum mismatch for {component['role']}")
    for component in components:
        destination = root / component["file"]
        temporary = destination.with_suffix(".part")
        try:
            shutil.copyfile(sources[component["role"]], temporary)
            if digest(temporary) != component["sha256"]:
                raise ValueError("Copied asset checksum mismatch")
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
    print("Deployment assets verified and prepared")


if __name__ == "__main__":
    main()
