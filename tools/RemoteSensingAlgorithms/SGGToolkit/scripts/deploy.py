"""Offline weight preparation into the central RS-Weights root; inference never downloads.

Copies the SGG-ToolKit assets downloaded from the upstream HuggingFace
repositories into RS-Weights/SGGToolkit/, extracts the GloVe archive, derives
the frozen dataset-statistics cache the model constructor loads and writes the
deployment manifest. Run from the repository root after the upstream files are
available locally:

    tools/RemoteSensingAlgorithms/SGGToolkit/.venv/bin/python \
      tools/RemoteSensingAlgorithms/SGGToolkit/scripts/deploy.py \
      --sgg-hbb /path/LHBB_RPCM_SGDet.pth \
      --detector-hbb /path/HBB_swin_L_OBD.pth \
      --glove /path/glove.6B.200d.zip

The statistics cache carries only vocabulary lengths and zero priors: the SGDet
profile runs with MODEL.ROI_RELATION_HEAD.PREDICT_USE_BIAS False, so no
training-frequency prior participates in inference. Object classes keep the
checkpoint's shipped 48-name vocabulary for GloVe lookup at construction;
relation names stay positional placeholders pending acceptance review (both
embedding tables are overwritten by the checkpoint at load time).
"""
import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
DESTINATION = REPO / "RS-Weights" / "SGGToolkit"
PROFILES = {"sgg-hbb": ("checkpoint-sgg-hbb", "rpcm_hbb_sgdet.pth"),
            "detector-hbb": ("detector-hbb", "hbb_swin_l_obd.pth"),
            "glove": ("glove-embeddings", "glove.6B.200d.zip")}
NUM_OBJECT_CLASSES = 48
NUM_RELATION_CLASSES = 58


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def checkpoint_classes(path):
    import torch

    meta = torch.load(path, map_location="cpu").get("meta", {})
    classes = meta.get("CLASSES", ())
    if isinstance(classes, str):
        classes = eval(classes)  # the checkpoint stores the tuple repr  # noqa: S307
    return [name for name in classes]


def write_statistics_cache(root, object_classes):
    import torch

    vocabulary = ["__background__"] + object_classes
    assert len(vocabulary) == NUM_OBJECT_CLASSES + 1, "unexpected object vocabulary size"
    statistics = {
        "fg_matrix": torch.zeros(NUM_OBJECT_CLASSES + 1, NUM_OBJECT_CLASSES + 1, NUM_RELATION_CLASSES + 1),
        "pred_dist": torch.zeros(NUM_OBJECT_CLASSES + 1, NUM_OBJECT_CLASSES + 1, NUM_RELATION_CLASSES + 1),
        "obj_classes": vocabulary,
        "rel_classes": ["__background__"] + [f"predicate-{index + 1:02d}" for index in range(NUM_RELATION_CLASSES)],
        "att_classes": [],
    }
    # get_dataset_statistics derives the cache name from the merged yacs
    # config: ''.join(cfg.DATASETS.TRAIN) + '_statistics' + '.cache'.
    cache_name = "STAR_with_attribute_train_statistics.cache"
    torch.save(statistics, root / cache_name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for profile in PROFILES:
        parser.add_argument("--" + profile, type=Path, required=True)
    parser.add_argument("--repo", type=Path, default=REPO,
                        help="repository root holding RS-Weights/")
    args = parser.parse_args()
    root = args.repo / "RS-Weights" / "SGGToolkit"
    root.mkdir(parents=True, exist_ok=True)
    components = []
    for profile, (role, filename) in PROFILES.items():
        source = getattr(args, profile.replace("-", "_"))
        if source.stat().st_size < 1024:
            raise ValueError(f"Source for {profile} is suspiciously small")
        target = root / filename
        if profile == "glove":
            destination = root / "glove"
            destination.mkdir(exist_ok=True)
            with zipfile.ZipFile(source) as archive:
                archive.extractall(destination)
            # the upstream archive nests one glove/ folder; flatten it so
            # load_word_vectors finds glove.<dim>d.(pt|txt) directly
            nested = destination / "glove"
            if nested.is_dir():
                for item in nested.iterdir():
                    item.rename(destination / item.name)
                nested.rmdir()
            shutil.copyfile(source, target)
        else:
            shutil.copyfile(source, target)
        components.append({"role": role, "file": filename,
                           "sha256": digest(target), "size_bytes": target.stat().st_size})
    object_classes = checkpoint_classes(root / "rpcm_hbb_sgdet.pth")
    write_statistics_cache(root, object_classes)
    cache = root / "_statistics.cache"
    components.append({"role": "dataset-statistics", "file": cache.name,
                       "sha256": digest(cache), "size_bytes": cache.stat().st_size})
    (root / "manifest.json").write_text(
        json.dumps({"components": components}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "deployed", "root": str(root), "components": components}, indent=2))


if __name__ == "__main__":
    main()
