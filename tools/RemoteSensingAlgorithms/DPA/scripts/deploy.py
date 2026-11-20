"""Offline weight preparation; inference never downloads or locates archives.

Copies the five per-city checkpoints downloaded from the upstream release into
weights/, computes SHA-256 digests and writes weights/manifest.json, which the
inference handler strictly verifies on every call. Run from the tool directory:

    .venv/bin/python scripts/deploy.py --wuhan /path/unet_wuhan.pth.tar ... \
        --guangzhou /path/unet_guangzhou.pth.tar
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

CITIES = ["wuhan", "chengdu", "shanghai", "beijing", "guangzhou"]


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for city in CITIES:
        parser.add_argument("--" + city, type=Path, required=True, help=f"Local unet_{city}.pth.tar source file")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1] / "weights"
    root.mkdir(parents=True, exist_ok=True)
    components = []
    for city in CITIES:
        source = getattr(args, city)
        if source.stat().st_size < 1024:
            raise ValueError(f"Source for {city} is suspiciously small")
        destination = root / f"unet_{city}.pth.tar"
        temporary = destination.with_suffix(".pth.tar.part")
        try:
            shutil.copyfile(source, temporary)
            components.append({"role": f"checkpoint-{city}", "file": destination.name,
                               "sha256": digest(temporary), "size_bytes": temporary.stat().st_size})
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
    (root / "manifest.json").write_text(
        json.dumps({"components": components}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "deployed", "components": components}, indent=2))


if __name__ == "__main__":
    main()
