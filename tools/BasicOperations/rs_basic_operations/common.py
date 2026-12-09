"""Confined asset IO and transactional results; no model, task or dataset routing."""
from contextlib import contextmanager
from dataclasses import dataclass
import importlib.metadata
import json
import math
from pathlib import Path
import time
import warnings
import zipfile

import numpy as np
import rasterio
from affine import Affine
from rs_tool_contracts.execution import InputAssetNotFoundError, RunFiles, ToolFailure, check_cancelled, digest, error_info, write_json
from rs_tool_contracts.models import RuntimeInfo

from .contracts import Feature, Frame, Geometry, GeometryLayer, MaskRef, RasterInfo


def resolve_input(assets, reference):
    path = assets.resolve_input(reference, must_exist=True)
    outputs_root = assets.roots.get("outputs")
    resolved_outputs = outputs_root.resolve() if outputs_root is not None else None
    if resolved_outputs is not None and path.is_relative_to(resolved_outputs):
        for parent in path.parents:
            if parent == resolved_outputs:
                break
            status = parent / "status.json"
            if status.exists() or status.is_symlink():
                resolved_status = status.resolve()
                if not resolved_status.is_relative_to(resolved_outputs) or not resolved_status.is_file():
                    raise ValueError("Upstream status.json escapes outputs root")
                state = json.loads(resolved_status.read_text())
                if state.get("status") != "success":
                    raise ValueError("An upstream output has no successful completion marker")
                return path
        raise ValueError("An upstream output requires a successful run status.json")
    return path


def read_json_asset(assets, reference, max_bytes=64 * 1024 * 1024):
    path = resolve_input(assets, reference)
    if path.stat().st_size > max_bytes:
        raise ValueError("JSON asset exceeds the supported memory budget")
    return json.loads(path.read_text(encoding="utf-8"))


@contextmanager
def open_raster_header(assets, reference):
    """Open confined local raster headers without imposing processing geometry rules."""
    path = resolve_input(assets, reference)
    # These drivers operate on local rasters. VRT and remote/indirect drivers
    # could bypass the logical-root resolver through embedded asset references.
    companions = {Path(str(path) + suffix) for suffix in (".msk", ".ovr", ".aux.xml", ".hdr", "w")}
    companions.update(path.with_suffix(suffix) for suffix in (".hdr", ".HDR", ".tfw", ".jgw", ".pgw", ".wld", ".prj"))
    companions.update(candidate.with_suffix(candidate.suffix.upper()) for candidate in list(companions))
    owner_root = assets.public_root(path)
    repo_root = assets.roots["repo"].resolve()
    for companion in companions:
        if companion.exists() or companion.is_symlink():
            resolved_companion = companion.resolve()
            if owner_root is not None:
                if not resolved_companion.is_relative_to(owner_root):
                    raise ValueError("Input companion escapes its configured root (including symlinks)")
                if not resolved_companion.is_file():
                    raise InputAssetNotFoundError(f"Input companion does not exist: {companion}")
            else:
                if resolved_companion.is_relative_to(repo_root) and assets.public_root(resolved_companion) is None:
                    raise ValueError("Input companion cannot reference repo/... internals")
                if not resolved_companion.is_file():
                    raise InputAssetNotFoundError(f"Input companion does not exist: {companion}")
    # Rasterio 1.4.3 rejects the documented driver-list form. Try only these
    # local drivers, so VRT/remote handlers never get to open the primary file.
    with warnings.catch_warnings(record=True, action="always", category=rasterio.errors.NotGeoreferencedWarning) as georeference_warnings:
        dataset = None
        for driver in ("GTiff", "PNG", "JPEG", "ENVI"):
            georeference_warnings.clear()
            try:
                dataset = rasterio.open(path, driver=driver)
                break
            except rasterio.errors.RasterioIOError:
                continue
        if dataset is None:
            raise ValueError("Raster could not be opened using supported GTiff, PNG, JPEG or ENVI drivers")
    with dataset:
        # Rasterio warns at open when GDAL substituted an identity transform.
        # A CRS label alone must never turn that fallback into map geometry.
        if dataset.driver not in {"GTiff", "PNG", "JPEG", "ENVI"}:
            raise ValueError("Supported raster drivers are GTiff, PNG, JPEG and ENVI")
        dataset.rs_missing_transform = any(
            issubclass(item.category, rasterio.errors.NotGeoreferencedWarning) for item in georeference_warnings)
        yield dataset


@contextmanager
def open_raster(assets, reference):
    with open_raster_header(assets, reference) as dataset:
        if dataset.gcps[0] or dataset.rpcs:
            raise ValueError("RPC/GCP georeferencing is outside the affine-only tool scope")
        transform = dataset.transform
        dataset.rs_has_affine = bool(dataset.crs) and not dataset.rs_missing_transform
        if not all(math.isfinite(value) for value in tuple(transform)[:6]) or abs(transform.determinant) < 1e-20:
            raise ValueError("Raster affine must be finite and invertible")
        yield dataset


def raster_info(dataset, reference, bands, object_id=None):
    def finite(value):
        return float(value) if value is not None and math.isfinite(value) else None

    scales = [float(dataset.scales[b - 1]) for b in bands]
    offsets = [float(dataset.offsets[b - 1]) for b in bands]
    if not all(math.isfinite(v) for v in scales + offsets):
        raise ValueError("Non-finite scale/offset metadata is not supported")
    return RasterInfo(path=reference, width=dataset.width, height=dataset.height,
        count=len(bands), bands=list(bands), dtype=dataset.dtypes[bands[0] - 1],
        crs=dataset.crs.to_wkt() if dataset.crs else None,
        affine=list(tuple(dataset.transform)[:6]) if dataset.rs_has_affine else None,
        scales=scales, offsets=offsets,
        band_names=[dataset.descriptions[b - 1] for b in bands],
        units=[dataset.units[b - 1] for b in bands],
        nodata=[finite(dataset.nodatavals[b - 1]) for b in bands], object_id=object_id)


def check_memory(shape, dtype, max_memory_mb, multiplier=8):
    required = math.prod(shape) * (np.dtype(dtype).itemsize + 1) * multiplier
    if required > max_memory_mb * 1024 * 1024:
        raise ToolFailure("RESOURCE_LIMIT", "Requested array exceeds max_memory_mb; select a smaller window or input")


def source_valid_masks(dataset, assets, reference, bands, window=None):
    """Restore authenticated per-band validity of our derived GTiffs.

    Other consumers see the conservative dataset mask. Basic operations use
    the retained per-band mask, never an unverified arbitrary TIFF link.
    """
    name = dataset.tags(ns="RS_BASIC").get("VALID_MASK")
    if not name:
        return dataset.read_masks(bands, window=window) > 0
    source = assets.resolve_input(reference, must_exist=True)
    outputs_root = assets.roots.get("outputs")
    if outputs_root is None or not source.is_relative_to(outputs_root.resolve()):
        return dataset.read_masks(bands, window=window) > 0
    if Path(name).name != name or name in {".", ".."} or "\\" in name:
        raise ValueError("Invalid derived validity-mask reference")
    mask_path = assets.resolve(assets.reference(source.parent / name), must_exist=True)
    status = read_json_asset(assets, assets.reference(source.parent / "status.json"))
    summary = read_json_asset(assets, assets.reference(source.parent / "summary.json"))
    if status.get("status") != "success" or summary.get("status") != "success":
        raise ValueError("Derived validity requires a successful producer")
    matches = [artifact for artifact in summary.get("artifacts", [])
               if artifact.get("role") == "valid_mask" and Path(artifact.get("path", "")).name == name]
    if len(matches) != 1 or digest(mask_path) != matches[0].get("sha256"):
        raise ValueError("Derived validity mask differs from its published checksum")
    with open_raster(assets, assets.reference(mask_path)) as mask:
        if mask.driver != "GTiff" or (mask.width, mask.height, mask.count) != (dataset.width, dataset.height, dataset.count):
            raise ValueError("Derived per-band mask dimensions are inconsistent")
        if mask.crs != dataset.crs or mask.transform != dataset.transform:
            raise ValueError("Derived per-band mask grid is inconsistent")
        values = mask.read(bands, window=window)
        if not np.isin(values, [0, 1]).all():
            raise ValueError("Derived validity mask must be binary")
        return values != 0


@dataclass
class RasterData:
    data: np.ndarray
    valid: np.ndarray
    info: RasterInfo

    @property
    def joint_valid(self):
        return self.valid.all(axis=0)


def read_mask(mask, assets, info, max_memory_mb=256):
    if (mask.reference_path is not None
            and assets.resolve_input(mask.reference_path, must_exist=False) != assets.resolve_input(info.path, must_exist=False)):
        raise ValueError("Mask reference_path must identify the raster being processed")
    path = resolve_input(assets, mask.path)
    if mask.key is not None:
        if mask.reference_path is None:
            raise ValueError("An NPZ mask requires reference_path to declare its pixel grid")
        with zipfile.ZipFile(path) as archive:
            entries = {entry.filename: entry for entry in archive.infolist()}
            entry = entries.get(mask.key + ".npy")
            if entry is None or entry.file_size > max_memory_mb * 1024 * 1024:
                raise ValueError("Mask key is missing or exceeds the memory budget")
            # A tiny truncated NPY can advertise an enormous array. Inspect the
            # header and uncompressed payload size before numpy allocates it.
            with archive.open(entry) as stream:
                version = np.lib.format.read_magic(stream)
                if version == (1, 0):
                    shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
                elif version == (2, 0):
                    shape, _, dtype = np.lib.format.read_array_header_2_0(stream)
                else:
                    raise ValueError("Mask NPY header version must be 1.0 or 2.0")
                if (dtype.hasobject or dtype.kind not in "buif" or len(shape) not in (2, 3)
                        or shape[-2:] != (info.height, info.width)
                        or (len(shape) == 3 and shape[0] not in (1, info.count))):
                    raise ValueError("Mask array header does not match the declared raster grid")
                byte_count = math.prod(shape) * dtype.itemsize
                if byte_count > max_memory_mb * 1024 * 1024 or stream.tell() + byte_count != entry.file_size:
                    raise ValueError("Mask array payload is truncated or exceeds the memory budget")
        with np.load(path, allow_pickle=False) as archive:
            values = archive[mask.key]
    else:
        with open_raster(assets, mask.path) as dataset:
            if dataset.width != info.width or dataset.height != info.height:
                raise ValueError("Mask dimensions differ from the raster")
            if dataset.rs_has_affine != (info.crs is not None and info.affine is not None):
                raise ValueError("Mask and source georeferencing differ")
            if info.crs and info.affine is not None:
                if dataset.crs != rasterio.crs.CRS.from_user_input(info.crs) or not np.allclose(
                        tuple(dataset.transform)[:6], info.affine, rtol=0, atol=1e-10):
                    raise ValueError("Mask and source must have the same CRS and affine grid")
            elif mask.reference_path is None:
                raise ValueError("A pixel-only mask requires reference_path; equal shape alone is insufficient")
            check_memory((dataset.count, dataset.height, dataset.width), dataset.dtypes[0], max_memory_mb)
            values = dataset.read()
            values = np.where(source_valid_masks(dataset, assets, mask.path, list(range(1, dataset.count + 1))), values, 0)
    if values.ndim == 2:
        values = values[None, ...]
    if values.shape[-2:] != (info.height, info.width) or values.shape[0] not in (1, info.count):
        raise ValueError("Mask must match the source grid and have one or the selected number of bands")
    if not np.isin(values, [0, 1, 255]).all():
        raise ValueError("Masks must contain boolean, 0/1 or 0/255 values")
    return np.broadcast_to(values != 0, (info.count, info.height, info.width))


def read_raster(request, assets):
    item = request.inputs[0]
    with open_raster(assets, item.path) as dataset:
        bands = request.bands or list(range(1, dataset.count + 1))
        if not bands or min(bands) < 1 or max(bands) > dataset.count:
            raise ValueError("Requested band is outside the source raster")
        if len({dataset.dtypes[index - 1] for index in bands}) != 1:
            raise ValueError("Selected bands must share one dtype")
        dtype = np.dtype(dataset.dtypes[bands[0] - 1])
        if dtype.kind not in "buif":
            raise ValueError("Only real numeric raster values are supported")
        check_memory((len(bands), dataset.height, dataset.width), dtype, request.max_memory_mb)
        info = raster_info(dataset, item.path, bands, item.object_id)
        data = dataset.read(bands)
        valid = source_valid_masks(dataset, assets, item.path, bands) & np.isfinite(data)
    if request.mask is not None:
        valid &= read_mask(request.mask, assets, info, request.max_memory_mb)
        info.valid_mask = request.mask
    info.valid_pixels = [int(mask.sum()) for mask in valid]
    return RasterData(data, valid, info)


def load_layer(source, assets):
    if source.kind == "inline":
        return source.layer.model_copy(deep=True)
    body = read_json_asset(assets, source.path)
    if source.kind == "layer":
        return GeometryLayer.model_validate(body)
    if Path(source.path).name != "predictions.json" or body.get("status") != "success" or body.get("schema_version") != "4.0":
        raise ValueError("Result geometry requires complete successful contract-4.0 predictions.json")
    result = body.get("result") or {}
    if not isinstance(result, dict):
        raise ValueError("Complete result must contain a typed result object")
    total, returned = result.get("total_count"), result.get("returned_count")
    if (type(total) is not int or type(returned) is not int or total < 0 or
            result.get("preview_truncated") or returned != total):
        raise ValueError("Truncated result previews cannot be used as complete geometry")
    kind = result.get("kind")
    from rs_tool_contracts.models import OrientedDetectionResponse
    from rs_tool_contracts.geometry import BuildingPolygonResponse, RoofStructureResponse
    response_types = {"oriented_detection": OrientedDetectionResponse,
                      "building_polygons": BuildingPolygonResponse, "roof_structure": RoofStructureResponse}
    if kind not in response_types:
        raise ValueError("Result has no supported spatial geometry; use a typed layer asset")
    expected_tool = {"oriented_detection": "drnet_detect_oriented_objects", "building_polygons":
                     "polyworld_extract_building_polygons", "roof_structure": "roofmapnet_extract_roof_structure"}[kind]
    if body.get("tool_id") != expected_tool:
        raise ValueError("Result kind and producer identity disagree")
    response_types[kind].model_validate(body)
    if kind == "oriented_detection":
        images, rows, key = [result["image"]], result["detections"], "object_id"
    elif kind == "building_polygons":
        images, rows, key = result["images"], result["instances"], "instance_id"
    elif kind == "roof_structure":
        images, rows, key = result["images"], result["lines"], "line_id"
    else:
        raise ValueError("Result has no supported spatial geometry; use a typed layer asset")
    if len(rows) != total:
        raise ValueError("Complete result count disagrees with its geometry rows")
    resolved_images = {assets.resolve_input(item["path"], must_exist=False): item["path"] for item in images}
    selected = source.image_path
    if selected is None:
        if len(resolved_images) != 1:
            raise ValueError("Multiple source images require an explicit image_path")
        selected_resolved, selected = next(iter(resolved_images.items()))
    else:
        selected_resolved = assets.resolve_input(selected, must_exist=False)
        if selected_resolved not in resolved_images:
            raise ValueError("image_path is absent from the complete result")
    features = []
    for row in rows:
        row_path = row.get("path")
        if row_path is not None and assets.resolve_input(row_path, must_exist=False) != selected_resolved:
            continue
        identifier = row[key]
        if source.ids is not None and identifier not in source.ids:
            continue
        geometry = Geometry(type="LineString", coordinates=row["endpoints_pixels"]) if kind == "roof_structure" else Geometry(
            type="Polygon", coordinates=[row["polygon_pixels"]])
        features.append(Feature(feature_id=identifier, geometry=geometry,
                                source_ids=list(dict.fromkeys([identifier, row.get("object_id", identifier)]))))
    if source.ids is not None and set(source.ids) != {item.feature_id for item in features}:
        raise ValueError("One or more requested object identifiers were not found in the selected image")
    return GeometryLayer(frame=Frame(reference_path=selected), features=features)


def dependency_versions():
    import shapely
    return {**{name: importlib.metadata.version(name) for name in (
        "rs-basic-operations", "numpy", "rasterio", "affine", "pillow", "shapely", "scipy")},
        "GDAL": rasterio.__gdal_version__, "PROJ": rasterio.__proj_version__, "GEOS": shapely.geos_version_string}


class RunContext:
    def __init__(self, request, assets, run_id, cancel, tool_id):
        if request.device not in {"auto", "cpu"}:
            raise ToolFailure("DEVICE_UNAVAILABLE", "Basic operations support CPU execution only")
        check_cancelled(cancel)
        self.request, self.assets, self.cancel = request, assets, cancel
        self.started, self.tool_id = time.perf_counter(), tool_id
        self.files = RunFiles(assets, tool_id, run_id, request.output_dir, cancel)
        self.path, self.run_id = self.files.path, run_id
        self.artifacts, self.warnings = [], []
        self.committed = False

    def __enter__(self):
        return self

    def __exit__(self, kind, error, traceback):
        if error is not None:
            self.files.fail(error_info(error, self.assets))
        elif not self.committed:
            self.files.fail(error_info(ValueError("Operation did not commit its result"), self.assets))
        for path in self.path.glob("*.part"):
            path.unlink(missing_ok=True)
        return False

    def check(self):
        check_cancelled(self.cancel)

    def ref(self, path):
        return self.assets.reference(path)

    def add_artifact(self, role, path, media_type):
        self.check()
        path = Path(path)
        if not path.is_absolute():
            path = self.path / path
        confined = self.assets.resolve(self.ref(path), must_exist=True)
        if not confined.is_relative_to(self.path):
            raise ValueError("Artifacts must belong to the current run")
        artifact = self.files.artifact(role, confined, media_type)
        self.artifacts.append(artifact)
        return artifact.path

    def write_json(self, name, value, role="data"):
        self.check()
        path = self.assets.resolve(self.ref(self.path / name))
        if not path.is_relative_to(self.path):
            raise ValueError("Output must belong to the current run")
        write_json(path, value.model_dump(mode="json") if hasattr(value, "model_dump") else value)
        return self.add_artifact(role, path, "application/json")

    def write_raster(self, name, data, valid, source_info, affine=None):
        self.check()
        data = np.asarray(data)
        if data.ndim == 2:
            data = data[None, ...]
        valid = np.broadcast_to(np.asarray(valid, dtype=bool), data.shape).copy()
        valid &= np.isfinite(data)
        count, height, width = data.shape
        check_memory(data.shape, data.dtype, self.request.max_memory_mb, multiplier=2)
        path = self.assets.resolve(self.ref(self.path / name))
        if not path.is_relative_to(self.path):
            raise ValueError("Output must belong to the current run")
        profile = dict(driver="GTiff", width=width, height=height, count=count, dtype=str(data.dtype), compress="deflate")
        transform = affine if affine is not None else source_info.affine
        if source_info.crs:
            profile["crs"] = source_info.crs
        if source_info.crs and transform is not None:
            profile.update(crs=source_info.crs, transform=Affine(*list(transform)[:6]))
        scales = source_info.scales if len(source_info.scales) == count else [1.] * count
        offsets = source_info.offsets if len(source_info.offsets) == count else [0.] * count
        names = source_info.band_names if len(source_info.band_names) == count else [None] * count
        units = source_info.units if len(source_info.units) == count else [None] * count
        mask_path = path.with_name(path.stem + "-valid.tif")
        with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True):
            with rasterio.open(path, "w", **profile) as target:
                target.write(data)
                target.write_mask(valid.all(axis=0).astype("uint8") * 255)
                target.update_tags(ns="RS_BASIC", VALID_MASK=mask_path.name)
                target.scales, target.offsets = scales, offsets
                for band, (description, unit) in enumerate(zip(names, units), 1):
                    if description:
                        target.set_band_description(band, description)
                    if unit:
                        target.set_band_unit(band, unit)
        self.add_artifact("raster", path, "image/tiff")
        mask_profile = dict(profile, dtype="uint8")
        with rasterio.open(mask_path, "w", **mask_profile) as target:
            target.write(valid.astype("uint8"))
        self.add_artifact("valid_mask", mask_path, "image/tiff")
        reference = self.ref(path)
        return RasterInfo(path=reference, width=width, height=height, count=count,
            bands=list(range(1, count + 1)), dtype=str(data.dtype), crs=source_info.crs,
            affine=list(transform)[:6] if source_info.crs and transform is not None else None,
            scales=scales, offsets=offsets, band_names=names, units=units, nodata=[None] * count,
            valid_pixels=[int(m.sum()) for m in valid], object_id=source_info.object_id,
            valid_mask=MaskRef(path=self.ref(mask_path), reference_path=reference))

    def finish(self, response, preview_field=None, *, header_only=False):
        self.check()
        response.inputs = getattr(self.request, "inputs", [])
        response.model = None
        response.runtime = RuntimeInfo(
            device_requested=self.request.device,
            device_actual="cpu",
            elapsed_seconds=time.perf_counter() - self.started,
        )
        response.warnings = list(dict.fromkeys(response.warnings + self.warnings))
        self.write_json("processing.json", {"tool_id": self.tool_id, "tool_version": response.tool_version,
            "request": self.request.model_dump(mode="json"),
            "dependencies": dependency_versions(),
            "mask_policy": ("Header mask declarations only; no pixel validity evaluated" if header_only else
                            "Per-band finite source validity; derived dataset mask is the intersection, with per-band validity retained separately"),
            **({"read_scope": "header_only", "pixel_values_read": False, "pixel_masks_read": False} if header_only else {}),
            "scale_offset_applied": False}, role="processing")
        result = response.result
        if preview_field is not None:
            rows = getattr(result, preview_field)
            result.total_count = result.returned_count = len(rows)
            result.preview_truncated = False
        response.artifacts = list(self.artifacts)
        full = self.path / "predictions.json"
        write_json(full, response.model_dump(mode="json"))
        response.artifacts = [self.files.artifact("predictions", full, "application/json"), *self.artifacts]
        if preview_field is not None:
            rows = getattr(result, preview_field)
            setattr(result, preview_field, rows[:self.request.preview_limit])
            result.returned_count = len(getattr(result, preview_field))
            result.preview_truncated = result.returned_count < result.total_count
        self.check()
        # Validate the committed summary, not only the pre-truncation object.
        response = type(response).model_validate(response.model_dump(mode="json"))
        write_json(self.path / "summary.json", response.model_dump(mode="json"))
        self.check()
        write_json(self.path / "status.json", {"status": "success", "run_id": self.run_id})
        self.committed = True
        return response
