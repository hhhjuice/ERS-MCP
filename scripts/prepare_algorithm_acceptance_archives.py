"""Extract selected STAR/Inria observations, not complete image datasets.

Run with py7zr==1.0.0 and multivolumefile==0.2.3 available.
"""
import argparse
import json
from pathlib import Path
import shutil
import time
import zipfile


def extract_selected(source, run):
    import multivolumefile
    import py7zr

    staging = run / "staging"
    staging.mkdir(parents=True, exist_ok=True)
    records = []
    selections = [
        ("STAR-Datasets/_raw/STAR.7z", "STAR/STAR-object/test/testimg正确/0004.png"),
        ("Inria-Datasets/aerialimagelabeling.7z", "NEW2-AerialImageDataset.zip"),
    ]
    for name, target in selections:
        started = time.monotonic()
        print("extract selected member", name, target, flush=True)
        with multivolumefile.open(str(source / name), mode="rb") as stream:
            with py7zr.SevenZipFile(stream) as archive:
                archive.extract(path=staging, targets=[target])
        path = staging / target
        if path.suffix == ".zip":
            try:
                with zipfile.ZipFile(path) as archive:
                    matches = sorted(n for n in archive.namelist()
                                     if "/test/images/" in "/" + n.lower() and n.lower().endswith(".tif"))
                    if not matches:
                        raise ValueError("No Inria test image member")
                    member = matches[0]
                    print("extract nested selected image", member, flush=True)
                    destination = staging / "inria-test.tif"
                    with archive.open(member) as inp, destination.open("wb") as output:
                        shutil.copyfileobj(inp, output)
                    records.append({"source_archive": name, "outer_member": target, "selected_member": member,
                                    "prepared": str(destination), "seconds": time.monotonic() - started})
            finally:
                path.unlink(missing_ok=True)
        else:
            records.append({"source_archive": name, "selected_member": target, "prepared": str(path),
                            "seconds": time.monotonic() - started})
        (run / "archive-selection.json").write_text(json.dumps(records, ensure_ascii=False, indent=2))
        print("done", name, round(time.monotonic() - started, 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    extract_selected(args.source.resolve(), args.run.resolve())
