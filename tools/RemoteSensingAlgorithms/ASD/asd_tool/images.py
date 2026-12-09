"""Read native stored spectral values and report physical observation metadata."""

from __future__ import annotations

import math
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import rasterio
from rasterio.errors import NotGeoreferencedWarning

from rs_tool_contracts.execution import InputAssetNotFoundError, ToolFailure

BANDS = (110, 70, 33)
INDEXES = [index + 1 for index in BANDS]
REFERENCE_WAVELENGTHS_NM = (641.408997, 552.947021, 471.119995)


def _number(value):
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else str(value)


def _root_for(assets, reference, path=None):
    if assets is None:
        return None
    if reference is not None and not reference.startswith("/"):
        if reference.startswith("outputs/") or reference == "outputs":
            if "outputs" not in assets.roots:
                raise ToolFailure("INVALID_INPUT", "Input asset root is not configured")
            return assets.roots["outputs"].resolve()
        if "data" not in assets.roots:
            raise ToolFailure("INVALID_INPUT", "Input asset root is not configured")
        return assets.roots["data"].resolve()
    return assets.public_root(path) if path is not None else None


def _confined(path, root, assets=None):
    path = Path(path)
    resolved = path.resolve()
    if root is not None:
        if not resolved.is_relative_to(root):
            raise ToolFailure("INVALID_INPUT", "A raster dependency escapes the input asset root")
    elif assets is not None:
        repo_root = assets.roots["repo"].resolve()
        if resolved.is_relative_to(repo_root) and assets.public_root(resolved) is None:
            raise ToolFailure("INVALID_INPUT", "A raster dependency cannot reference repo/... internals")
    return path


_VRT_MARKER = b"<VRTDataset"
_MAX_VRT_XML_BYTES = 16 * 1024 * 1024
_HEADER_SCAN_BYTES = 4096
_SCAN_CHUNK_BYTES = 64 * 1024
_LOCAL_DRIVERS = ("GTiff", "ENVI")


def _open_local_raster(path: Path, drivers: tuple[str, ...], captured=None):
    for driver in drivers:
        if captured is not None:
            captured.clear()
        try:
            source = rasterio.open(path, driver=driver)
        except rasterio.errors.RasterioIOError:
            continue
        if source.driver not in drivers:
            source.close()
            raise ToolFailure("INVALID_INPUT", "Input raster must use a supported local GTiff, ENVI or VRT driver")
        return source
    raise ToolFailure("INVALID_INPUT", "Input raster must be a supported local GTiff, ENVI or VRT asset")


def _is_vrt_xml(path: Path) -> bool:
    """Detect VRT XML regardless of leading BOM, whitespace, declaration, comments or header prefix."""
    overlap = len(_VRT_MARKER) - 1
    scanned = 0
    seen_lt = False
    tail = b""
    with path.open("rb") as stream:
        first = True
        while True:
            chunk = stream.read(_HEADER_SCAN_BYTES if first else _SCAN_CHUNK_BYTES)
            if not chunk:
                return False
            scanned += len(chunk)
            if first:
                first = False
                nul_pos = chunk.find(b"\x00")
                vrt_pos = chunk.find(_VRT_MARKER)
                if vrt_pos != -1 and (nul_pos == -1 or vrt_pos < nul_pos):
                    if path.stat().st_size > _MAX_VRT_XML_BYTES:
                        raise ToolFailure("INVALID_INPUT", "Virtual raster XML exceeds supported size limit")
                    return True
                if chunk.startswith(b"\xef\xbb\xbf"):
                    chunk = chunk[3:]
            if not seen_lt:
                stripped = chunk.lstrip(b" \t\r\n\x0b\x0c")
                if not stripped:
                    if scanned > _MAX_VRT_XML_BYTES:
                        raise ToolFailure("INVALID_INPUT", "Virtual raster XML exceeds supported size limit")
                    continue
                if not stripped.startswith(b"<"):
                    return False
                seen_lt = True
                chunk = stripped
            window = tail + chunk
            nul_pos = window.find(b"\x00")
            vrt_pos = window.find(_VRT_MARKER)
            if vrt_pos != -1 and (nul_pos == -1 or vrt_pos < nul_pos):
                if path.stat().st_size > _MAX_VRT_XML_BYTES:
                    raise ToolFailure("INVALID_INPUT", "Virtual raster XML exceeds supported size limit")
                return True
            if nul_pos != -1:
                return False
            if scanned >= _MAX_VRT_XML_BYTES:
                if stream.read(1):
                    raise ToolFailure("INVALID_INPUT", "Virtual raster XML exceeds supported size limit")
                return False
            tail = window[-overlap:]


def _preflight(path, root, seen=None, *, assets=None, _verified_leaves=None) -> bool:
    """Check automatic sidecars and explicit VRT sources before pixel decoding."""
    raw = str(path)
    if raw.startswith("/vsi") or "://" in raw:
        raise ToolFailure("INVALID_INPUT", "Raster dependencies must be confined local assets")
    path = _confined(path, root, assets=assets)
    if root is not None or assets is not None:
        # GDAL may inspect these files while opening the raster. In particular,
        # an ENVI header must not bypass the public resolver through a symlink.
        candidates = {Path(str(path) + suffix) for suffix in (".hdr", ".HDR", ".aux.xml", ".ovr", ".msk", ".xml")}
        candidates.update(path.with_suffix(suffix) for suffix in (".hdr", ".HDR", ".aux.xml", ".xml", ".tfw", ".wld", ".prj"))
        for candidate in candidates:
            if candidate.exists() or candidate.is_symlink():
                _confined(candidate, root, assets=assets)
    if not path.is_file():
        raise InputAssetNotFoundError("Input raster does not exist")
    verified_leaves = set() if _verified_leaves is None else _verified_leaves
    if not _is_vrt_xml(path):
        if seen:
            identity = path.resolve()
            if identity not in verified_leaves:
                with rasterio.Env(GDAL_VRT_ENABLE_PYTHON="NO"), warnings.catch_warnings():
                    warnings.simplefilter("ignore", NotGeoreferencedWarning)
                    with _open_local_raster(path, _LOCAL_DRIVERS):
                        pass
                verified_leaves.add(identity)
        return False
    seen = set() if seen is None else seen
    identity = path.resolve()
    if identity in seen or len(seen) >= 32:
        raise ToolFailure("INVALID_INPUT", "Cyclic or excessive virtual raster dependencies")
    seen = seen | {identity}
    try:
        document = ET.parse(path)
    except ET.ParseError as error:
        raise ToolFailure("INVALID_INPUT", "Invalid virtual raster XML") from error
    for element in document.iter():
        if element.tag.rsplit("}", 1)[-1] not in ("SourceFilename", "SourceDataset"):
            continue
        value = (element.text or "").strip()
        if not value or value.startswith("/vsi") or "://" in value:
            raise ToolFailure("INVALID_INPUT", "Virtual raster dependencies must be confined local assets")
        dependency = Path(value)
        if not dependency.is_absolute():
            if element.get("relativeToVRT") != "1":
                raise ToolFailure("INVALID_INPUT", "Relative virtual raster dependencies must set relativeToVRT='1'")
            dependency = path.parent / dependency
        _preflight(dependency, root, seen, assets=assets, _verified_leaves=verified_leaves)
    return True


def _check_open_files(source, root, *, assets=None):
    for filename in source.files:
        if filename.startswith("/vsi") or "://" in filename:
            raise ToolFailure("INVALID_INPUT", "Raster dependencies must be confined local assets")
        _confined(filename, root, assets=assets)


def _wavelengths(source):
    envi = source.tags(ns="ENVI")
    units = envi.get("wavelength_units") or source.tags().get("wavelength_units")
    if units is not None and (len(units) > 80 or "/" in units or "\\" in units):
        units = None
    values = envi.get("wavelength", "").strip().strip("{}").split(",")
    result = []
    for index in BANDS:
        raw = values[index].strip() if index < len(values) else None
        if not raw:
            tags = source.tags(index + 1)
            raw = tags.get("wavelength") or tags.get("WAVELENGTH")
        try:
            value = _number(raw)
            result.append(value if isinstance(value, float) else None)
        except (TypeError, ValueError):
            result.append(None)
    return result, units


def read_image(path, reference, object_id, *, assets=None):
    """Select native bands, without scale/offset application or mask filtering."""
    path = Path(path)
    root = _root_for(assets, reference, path)
    is_vrt = _preflight(path, root, assets=assets)
    drivers = ("VRT",) if is_vrt else _LOCAL_DRIVERS
    with rasterio.Env(GDAL_VRT_ENABLE_PYTHON="NO"):
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always", NotGeoreferencedWarning)
            source = _open_local_raster(path, drivers, captured=captured)
        with source:
            _check_open_files(source, root, assets=assets)
            if source.count <= max(BANDS):
                raise ToolFailure("INVALID_INPUT", f"At least 111 bands are required; input has {source.count}")
            stored = source.read(indexes=INDEXES)
            selected = stored.astype(np.float32)
            masks = source.read_masks(indexes=INDEXES) != 0
            valid = masks.all(axis=0)
            valid_count = int(np.count_nonzero(valid))
            total = source.height * source.width
            ranges = []
            for band in stored:
                finite = np.isfinite(band)
                values = band[finite]
                if np.iscomplexobj(values):
                    # Native astype(float32) keeps the real component.
                    values = values.real
                ranges.append({"min": float(values.min()) if values.size else None,
                               "max": float(values.max()) if values.size else None,
                               "nonfinite_count": int(band.size - np.count_nonzero(finite))})
            geo_error = False
            try:
                gcps, _ = source.gcps
                has_rpc = bool(source.rpcs)
                source_crs = source.crs
                affine = list(source.transform)[:6]
                degenerate = source.transform.is_degenerate
                crs_text = source_crs.to_string() if source_crs else None
                crs_wkt = source_crs.to_wkt() if source_crs else None
            except Exception:
                # Optional malformed geolocation metadata cannot turn readable
                # spectral values into an inference failure.
                gcps, has_rpc, affine = [], False, [None] * 6
                source_crs = crs_text = crs_wkt = None
                degenerate, geo_error = True, True
            missing_affine = any(issubclass(item.category, NotGeoreferencedWarning) for item in captured)
            georeferenced = bool(source_crs is not None and not gcps and not has_rpc and not missing_affine
                                 and not geo_error and np.isfinite(affine).all() and not degenerate)
            notices = []
            if not georeferenced:
                notices.append("GEOREFERENCE_UNAVAILABLE: no reliable affine CRS; outputs use pixel coordinates")
            if valid_count < total:
                notices.append("SOURCE_INVALID_PIXELS: source masks are reported but do not filter native predictions")
            scales = [_number(source.scales[index]) for index in BANDS]
            offsets = [_number(source.offsets[index]) for index in BANDS]
            if scales != [1.0] * 3 or offsets != [0.0] * 3:
                notices.append("STORED_VALUES_USED: nonidentity scale/offset is recorded but not applied by this model")
            wavelengths, wavelength_units = _wavelengths(source)
            unit = (wavelength_units or "").strip().lower()
            factor = 1.0 if unit in {"nm", "nanometer", "nanometers", "nanometre", "nanometres"} else (
                1000.0 if unit in {"um", "µm", "μm", "micrometer", "micrometers", "micrometre", "micrometres", "microns"} else None)
            if factor is None or any(value is None for value in wavelengths):
                notices.append("SPECTRAL_APPLICABILITY_UNVERIFIED: selected-band wavelengths or their physical units are unavailable")
            elif not np.allclose(np.asarray(wavelengths) * factor, REFERENCE_WAVELENGTHS_NM, rtol=0, atol=0.001):
                notices.append("SPECTRAL_APPLICABILITY_UNVERIFIED: selected-band wavelengths differ from the model's reference wavelengths")
            metadata = {
                "object_id": object_id, "path": reference,
                "width": source.width, "height": source.height, "band_count": source.count,
                "dtypes": list(source.dtypes), "selected_band_indices_zero_based": list(BANDS),
                "selected_scales": scales, "selected_offsets": offsets,
                "selected_units": list(source.units[index] for index in BANDS),
                "selected_wavelengths": wavelengths, "wavelength_units": wavelength_units,
                "stored_value_ranges": ranges, "nodata_values": [_number(value) for value in source.nodatavals],
                "selected_valid_pixels": [int(np.count_nonzero(mask)) for mask in masks],
                "all_selected_valid_pixels": valid_count,
                "mask_policy": "Metadata only; native model predicts all stored pixels, including masked pixels",
                "scale_offset_policy": "Stored values cast to float32; source scale and offset are not applied",
                "observation_status": "observed" if valid_count == total else "partially_observed" if valid_count else "unobservable",
                "georeferenced": georeferenced,
                "source_crs": crs_text,
                "source_crs_wkt": crs_wkt,
                "affine": [_number(value) for value in affine] if georeferenced else None,
                "source_affine": [_number(value) for value in affine],
                "gcp_count": len(gcps), "has_rpc": has_rpc, "warnings": notices,
            }
    return np.moveaxis(selected, 0, -1), metadata


def read_valid_mask(path, *, assets=None, reference=None):
    """Original-grid intersection of the selected bands' validity masks (0/1)."""
    path = Path(path)
    root = _root_for(assets, reference, path)
    is_vrt = _preflight(path, root, assets=assets)
    drivers = ("VRT",) if is_vrt else _LOCAL_DRIVERS
    with rasterio.Env(GDAL_VRT_ENABLE_PYTHON="NO"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", NotGeoreferencedWarning)
            with _open_local_raster(path, drivers) as source:
                _check_open_files(source, root, assets=assets)
                if source.count <= max(BANDS):
                    raise ToolFailure("INVALID_INPUT", f"At least 111 bands are required; input has {source.count}")
                return (source.read_masks(indexes=INDEXES) != 0).all(axis=0).astype(np.uint8)
