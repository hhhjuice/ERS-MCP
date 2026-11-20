"""Offline weight preparation; inference never downloads or locates archives.

Copies the SatMAE finetuned checkpoints downloaded from the upstream Zenodo
release into weights/, computes SHA-256 digests and writes
weights/manifest.json. Run from the tool directory:

    .venv/bin/python scripts/deploy.py --fmow-rgb /path/fmow_finetune.pth --fmow-temporal /path/finetune_fmow_temporal.pth
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

PROFILES = {"fmow-rgb": ("checkpoint-fmow-rgb", "fmow_rgb_finetune.pth"),
            "fmow-temporal": ("checkpoint-fmow-temporal", "fmow_temporal_finetune.pth")}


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
    for profile, (role, filename) in PROFILES.items():
        source = getattr(args, profile.replace("-", "_"))
        if source.stat().st_size < 1024:
            raise ValueError(f"Source for {profile} is suspiciously small")
        destination = root / filename
        temporary = destination.with_suffix(".part")
        try:
            shutil.copyfile(source, temporary)
            components.append({"role": role, "file": filename,
                               "sha256": digest(temporary), "size_bytes": temporary.stat().st_size})
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
    (root / "manifest.json").write_text(
        json.dumps({"components": components}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "deployed", "components": components}, indent=2))


if __name__ == "__main__":
    main()
