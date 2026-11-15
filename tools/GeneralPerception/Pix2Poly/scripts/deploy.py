"""Offline weight preparation; inference never downloads or locates archives.

Copies the Pix2Poly checkpoints extracted from the upstream runs_share.zip
release into weights/, computes SHA-256 digests and writes
weights/manifest.json. Run from the tool directory:

    .venv/bin/python scripts/deploy.py --inria /path/ckpt.pth --spacenet /path/ckpt.pth --whu /path/ckpt.pth
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

PROFILES = {"inria": "pix2poly_inria.pth", "spacenet": "pix2poly_spacenet.pth", "whu": "pix2poly_whu.pth"}


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for profile in PROFILES:
        parser.add_argument("--" + profile, type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1] / "weights"
    root.mkdir(parents=True, exist_ok=True)
    components = []
    for profile, filename in PROFILES.items():
        source = getattr(args, profile)
        if source.stat().st_size < 1024:
            raise ValueError(f"Source for {profile} is suspiciously small")
        destination = root / filename
        temporary = destination.with_suffix(".part")
        try:
            shutil.copyfile(source, temporary)
            components.append({"role": f"checkpoint-{profile}", "file": filename,
                               "sha256": digest(temporary), "size_bytes": temporary.stat().st_size})
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
    (root / "manifest.json").write_text(
        json.dumps({"components": components}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "deployed", "components": components}, indent=2))


if __name__ == "__main__":
    main()
