"""Prepare real observations in an isolated maintenance acceptance directory."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import tarfile
import zipfile

from algorithm_device_acceptance import REPO, digest, write_json


def first(directory, pattern):
    return next(iter(sorted(directory.glob(pattern))))


def crop_native(source, target, size):
    """Integer native-grid window: no resampling, band substitution or scaling."""
    import numpy as np
    import rasterio
    from rasterio.windows import Window
    with rasterio.open(source) as dataset:
        width, height = min(size[0], dataset.width), min(size[1], dataset.height)
        window = Window((dataset.width - width) // 2, (dataset.height - height) // 2, width, height)
        if dataset.profile.get("photometric") == "cmyk":
            # GDAL's default CMYK read yields converted RGBA, whereas this
            # model uses PIL's four stored CMYK channels. Preserve that native
            # observation and verify it through the same decoder.
            from PIL import Image
            if dataset.crs is not None:
                raise ValueError("Georeferenced CMYK requires an explicit raw-band geospatial writer")
            with Image.open(source) as image:
                if image.mode != "CMYK":
                    raise ValueError("Unexpected CMYK decoder mode")
                box = (int(window.col_off), int(window.row_off), int(window.col_off + width), int(window.row_off + height))
                patch = image.crop(box)
                patch.save(target, compression="tiff_deflate")
                with Image.open(target) as check:
                    if check.mode != "CMYK" or not np.array_equal(np.asarray(check), np.asarray(patch)):
                        raise ValueError("Native stored CMYK window mismatch")
            return {"window_xywh": [box[0], box[1], width, height], "resampling": None,
                    "scale_offset_applied": False, "bands_preserved": 4, "decoder": "PIL CMYK; GDAL presents a converted RGBA view",
                    "georeferenced": False}
        values = dataset.read(window=window)
        profile = dataset.profile.copy()
        profile.update(driver="GTiff", width=width, height=height, transform=dataset.window_transform(window))
        profile.pop("blockxsize", None)
        profile.pop("blockysize", None)
        profile.pop("tiled", None)
        with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True), rasterio.open(target, "w", **profile) as output:
            output.write(values)
            output.colorinterp = dataset.colorinterp
            output.scales, output.offsets = dataset.scales, dataset.offsets
            output.descriptions = dataset.descriptions
            output.update_tags(**dataset.tags())
            for index in dataset.indexes:
                output.update_tags(index, **dataset.tags(index))
            output.write_mask(dataset.dataset_mask(window=window))
        with rasterio.open(target) as check:
            if not np.array_equal(check.read(), values, equal_nan=True):
                raise ValueError("Native window pixel mismatch")
        return {"window_xywh": [int(window.col_off), int(window.row_off), width, height],
                "resampling": None, "scale_offset_applied": False, "bands_preserved": dataset.count}


def describe(path):
    import rasterio
    with rasterio.open(path) as dataset:
        return {"width": dataset.width, "height": dataset.height, "count": dataset.count,
                "dtype": list(dataset.dtypes), "crs": str(dataset.crs) if dataset.crs else None,
                "transform": list(dataset.transform)[:6], "scales": list(dataset.scales),
                "offsets": list(dataset.offsets), "descriptions": list(dataset.descriptions),
                "nodata": dataset.nodata}


def prepare(source, run, gpu_uuid):
    data = run / "data"
    data.mkdir(parents=True, exist_ok=True)
    staging = run / "staging"
    staging.mkdir(exist_ok=True)
    configs, assets = [], []

    def register(key, tool, selected, split, model=None, window=None, note=None, extra=None):
        target = data / (key + (".tif" if window else selected.suffix))
        operation = crop_native(selected, target, window) if window else {"operation": "byte-identical copy"}
        if not window:
            shutil.copyfile(selected, target)
        ref = "data/" + target.name
        arguments = {"inputs": [{"path": ref}]}
        if model:
            arguments["model_id"] = model
        if extra:
            arguments.update(extra)
        configs.append({"key": key, "tool_id": tool, "model_id": model,
                        "input_status": "ready", "arguments": arguments})
        assets.append({"key": key, "path": ref, "sha256": digest(target), "size_bytes": target.stat().st_size,
                       "source": str(selected), "source_sha256": digest(selected), "split": split,
                       "preparation": operation, "metadata": describe(target), "note": note})
        return configs[-1]

    def pending(key, tool, model, reason):
        configs.append({"key": key, "tool_id": tool, "model_id": model,
                        "input_status": "insufficient", "reason": reason})

    register("p2net", "p2net_classify_ships", first(source / "P²Net-Datasets/raw/FGSCR-42-NoAug/Test", "*/*"), "test")
    register("drnet", "drnet_detect_oriented_objects", first(source / "DRNet-Datasets/FAIR1M-1.0/raw/test/images", "*.tif"), "test", window=(1024, 1024))
    register("polyworld", "polyworld_extract_building_polygons", first(source / "PolyWorld-Datasets/CrowdAI-Mapping-Challenge/raw/val/images", "*.jpg"), "validation")
    register("roofmapnet", "roofmapnet_extract_roof_structure", first(source / "RoofMapNet-Datasets/RoofMapSet/raw/valid", "*.png"), "validation")
    selected = source / "ASD-Datasets/test/test1"
    shutil.copyfile(selected.with_suffix(".hdr"), (data / "asd").with_suffix(".hdr"))
    register("asd", "asd_detect_anomalies", selected, "test")
    assets.append({"key": "asd-header", "path": "data/asd.hdr", "sha256": digest(data / "asd.hdr"),
                   "size_bytes": (data / "asd.hdr").stat().st_size, "source": str(selected.with_suffix(".hdr"))})
    # Test CSV records the split independently of the storage directory.
    table = source / "FLAIR-Datasets/csv/FLAIR-HUB_TOY-DATASET_TEST.csv"
    with table.open() as stream:
        row = next(csv.DictReader(stream))
    selected = source / "FLAIR-Datasets/FLAIR-HUB_TOY" / row["AERIAL_RGBI"].removeprefix("../")
    register("flair", "flair_predict_land_cover", selected, "test", model="flair-lc-aerial-v1", note="split CSV: " + str(table))
    # The RGB metadata file, not its multispectral sibling, supplies the timestamp.
    selected = first(source / "fMoW-Datasets/fmow-rgb/val", "*/*/*_rgb.jpg")
    metadata_path = selected.with_suffix(".json")
    metadata = json.loads(metadata_path.read_text())
    # fMoW classifiers consume the given AOI, not an uncropped commercial scene.
    from PIL import Image
    scene = selected
    box = metadata["bounding_boxes"][0]["box"]
    x, y, width, height = map(int, box)
    selected = staging / "fmow-aoi.png"
    with Image.open(scene) as image:
        if x < 0 or y < 0 or x + width > image.width or y + height > image.height:
            raise ValueError("fMoW source AOI extends beyond the native scene")
        image.crop((x, y, x + width, y + height)).save(selected)
    aoi_note = json.dumps({"source": str(scene), "source_sha256": digest(scene),
                          "metadata": str(metadata_path), "metadata_sha256": digest(metadata_path),
                          "native_window_xywh": box, "acquisition_timestamp": metadata["timestamp"],
                          "gsd_source": metadata.get("gsd"), "resampling": None,
                          "encoding": "lossless PNG of decoded source JPEG AOI"})
    for key, model in (("satmae-rgb", "satmae-fmow-rgb-v1"), ("satmae-temporal", "satmae-fmow-temporal-v1")):
        config = register(key, "satmae_classify_scene", selected, "validation", model=model,
                          note=aoi_note)
        config["arguments"]["inputs"][0].update(timestamp=metadata["timestamp"][:13], object_id="observation-1")
    register("fmow", "fmow_classify_land_use", selected, "validation", model="fmow-densenet161-nometa-v1", note=aoi_note)
    selected = first(source / "downloads/5bp-test/Image__8bit_NirRGB", "GF1_PMS1_E114.0_N30.5_*.tif")
    for city in ("wuhan", "chengdu", "shanghai", "beijing", "guangzhou"):
        register("dpa-" + city, "dpa_predict_land_cover", selected, "target test image download; city match not asserted",
                 model=f"dpa-unet-{city}-v1", window=(512, 512),
                 note="Same real four-band native window tests five profiles; this is deployment availability, not target-city accuracy. Native PIL CMYK decoding remains inside the tool.")
    table = source / "SAMRoad-Datasets/data/data_split.json"
    region = json.loads(table.read_text())["test"][0]
    selected = source / f"SAMRoad-Datasets/data/20cities/region_{region}_sat.png"
    if not selected.exists():
        selected = source / f"SAMRoad-Datasets/data/20cities/region_{region}_rgb.png"
    register("samroad-cityscale", "samroad_extract_road_network", selected, "test", model="samroad-road-v1", window=(512, 512), note="split: " + str(table))
    register("samroad-spacenet", "samroad_extract_road_network", first(source / "SAMRoad-Datasets/RGB_1.0_meter", "*__rgb.png"),
             "processed source; split not verified", model="samroad-road-compact-v1", window=(512, 512))
    table = source / "PrithviEO-Datasets/sen1floods11/v1.1/splits/flood_handlabeled/flood_test_data.csv"
    with table.open() as stream:
        name = next(csv.reader(stream))[0].replace("S1Hand", "S2Hand")
    register("prithvi-flood", "prithvi_segment_anomalies", source / "PrithviEO-Datasets/sen1floods11/v1.1/data/flood_events/HandLabeled/S2Hand" / name,
             "test", model="prithvi-flood-v2", note="Original 13 S2 bands and masks; native model selects its declared six bands.")
    # Only a selected validation member is retained from the tar archive.
    selected = staging / "burn-validation.tif"
    archive_path = source / "PrithviEO-Datasets/hls_burn_scars.tar.gz"
    if not selected.exists():
        with tarfile.open(archive_path, "r|gz") as archive:
            for member in archive:
                if member.isfile() and "validation/" in member.name and member.name.endswith("_merged.tif"):
                    with archive.extractfile(member) as inp, selected.open("wb") as out:
                        shutil.copyfileobj(inp, out)
                    write_json(staging / "burn-member.json", {"archive": str(archive_path), "member": member.name})
                    break
    if selected.exists():
        register("prithvi-burn", "prithvi_segment_anomalies", selected, "validation", model="prithvi-burn-scar-v2",
                 note=json.dumps(json.loads((staging / "burn-member.json").read_text())))
    else:
        pending("prithvi-burn", "prithvi_segment_anomalies", "prithvi-burn-scar-v2", "Validation six-band archive member not located")
    # RoofMaterial is three co-named, truly co-gridded physical channels.
    import numpy as np
    import rasterio
    selected = first(source / "RoofMaterial-Datasets/red", "*.tif")
    channels = [source / "RoofMaterial-Datasets" / c / selected.name for c in ("red", "green", "blue")]
    values, descriptions, masks, properties = [], [], [], []
    for path in channels:
        with rasterio.open(path) as dataset:
            if dataset.count != 1:
                raise ValueError("RoofMaterial source is not single-band")
            properties.append((dataset.width, dataset.height, dataset.crs, dataset.transform, dataset.dtypes,
                               dataset.scales, dataset.offsets, dataset.nodata))
            values.append(dataset.read(1)); masks.append(dataset.read_masks(1))
            if len(properties) == 1:
                profile = dataset.profile.copy()
    if any(prop != properties[0] for prop in properties) or any(not np.array_equal(mask, masks[0]) for mask in masks):
        raise ValueError("RoofMaterial physical channel grids/radiometry/masks differ")
    profile.update(count=3, photometric="RGB")
    combined = staging / "roof-rgb.tif"
    with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True), rasterio.open(combined, "w", **profile) as output:
        output.write(np.stack(values)); output.write_mask(masks[0]); output.descriptions = ("red", "green", "blue")
        output.scales = properties[0][5] * 3; output.offsets = properties[0][6] * 3
    register("roofmaterial", "roofmaterial_classify_materials", combined, "released source patches; split not verified",
             note=json.dumps([{"source": str(p), "sha256": digest(p)} for p in channels]))
    pending("damagetriage", "damagetriage_classify_buildings", None,
            "Official PNG observations lack georeferencing and footprints. The auxiliary TIFF/footprints carry a CRS but have no traceable registration provenance; they cannot establish a valid geospatial pair.")
    register("mstar", "mstar_sca_conet_classify_targets", first(source / "MSTAR-SCA-CoNet-Datasets/MSTAR-SOC/test", "*/*.jpeg"), "test")
    selected = next(p for p in sorted((source / "HiFRD-SegFormer-Datasets/Samples/Samples").glob("*.tif")) if not p.name.startswith("AUXNEG"))
    register("hifrd", "hifrd_segformer_segment_roof_materials", selected, "released training sample; independent test split unavailable")
    register("tornadonet", "tornadonet_detect_building_damage", first(source / "TornadoNet-Datasets/TornadoNet/test/images", "*.jpg"), "test")
    # These files are produced by selected-member archive extraction.
    selected = staging / "STAR/STAR-object/test/testimg正确/0004.png"
    if selected.exists():
        register("sgg", "sgg_predict_scene_graph", selected, "STAR object test", model="sgg-rpcm-hbb-sgdet-v1", window=(1600, 1200))
    else:
        pending("sgg", "sgg_predict_scene_graph", "sgg-rpcm-hbb-sgdet-v1", "Selected STAR test image extraction pending")
    selected = staging / "inria-test.tif"
    if selected.exists():
        register("pix2poly-inria", "pix2poly_extract_building_polygons", selected, "test", model="pix2poly-inria-v1", window=(224, 224))
    else:
        pending("pix2poly-inria", "pix2poly_extract_building_polygons", "pix2poly-inria-v1", "Selected Inria test image extraction pending")
    selected = first(source / "SAMRoad-Datasets/RGB_1.0_meter", "*__rgb.png")
    register("pix2poly-spacenet", "pix2poly_extract_building_polygons", selected,
             "processed SpaceNet RGB; split not independently verified", model="pix2poly-spacenet-v1", window=(224, 224),
             note="The original three-band uint16 SpaceNet2 TIFF is not supported by this tool's PIL decoder. This existing real SpaceNet RGB product supplies a legal byte-preserved RGB window; no display stretch or guessed radiometric conversion was applied. Resolution/domain equivalence to the building training patches is not asserted.")
    archive_path = source / "WHU-Datasets/3. The cropped aerial image tiles and raster labels.zip"
    selected = staging / "whu-test.tif"
    if not selected.exists():
        with zipfile.ZipFile(archive_path) as archive:
            member = next(n for n in sorted(archive.namelist()) if "/test/image/" in "/" + n.lower() and n.lower().endswith(".tif"))
            with archive.open(member) as inp, selected.open("wb") as out:
                shutil.copyfileobj(inp, out)
            write_json(staging / "whu-member.json", {"archive": str(archive_path), "member": member})
    register("pix2poly-whu", "pix2poly_extract_building_polygons", selected, "test", model="pix2poly-whu-v1", window=(224, 224), note=(staging / "whu-member.json").read_text())
    if len(configs) != 27:
        raise ValueError(f"Expected 27 model configurations, got {len(configs)}")
    write_json(run / "inputs.json", {"source_root": str(source), "gpu_index": 3,
        "gpu_uuid": gpu_uuid, "configs": configs, "assets": assets})
    print(json.dumps({"configs": len(configs), "ready": sum(c["input_status"] == "ready" for c in configs)}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--gpu-uuid", required=True, help="Physical GPU 3 UUID from the host mapping probe")
    args = parser.parse_args()
    prepare(args.source.resolve(), args.run.resolve(), args.gpu_uuid)
