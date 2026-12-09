"""Prithvi six-band raster reading and validity handling."""
from __future__ import annotations

import warnings

import numpy as np
import rasterio
from rasterio.enums import ColorInterp
from rasterio.errors import NotGeoreferencedWarning

from .contracts import PrithviImage, PrithviModelId

HLS_ORDER = [0, 1, 2, 3, 4, 5]
SENTINEL2_L1C_ORDER = [1, 2, 3, 8, 11, 12]


def read_prithvi(path, reference, object_id, model_id: PrithviModelId, explicit_indices=None):
    with rasterio.Env(GDAL_VRT_ENABLE_PYTHON="NO"), warnings.catch_warnings(record=True) as georeference_warnings:
        warnings.simplefilter("always", NotGeoreferencedWarning)
        try:
            source = rasterio.open(path, driver="GTiff")
        except rasterio.errors.RasterioIOError as error:
            raise ValueError("Prithvi inputs must be GeoTIFF or Cloud Optimized GeoTIFF rasters") from error
        with source:
            if source.driver not in {"GTiff", "COG"}:
                raise ValueError("Prithvi inputs must be GeoTIFF or Cloud Optimized GeoTIFF rasters")
            if source.count == 6:
                indices, mode = HLS_ORDER, "six_band_hls_order"
            elif source.count >= 13:
                indices, mode = SENTINEL2_L1C_ORDER, "sentinel2_l1c_13_band_order"
            else:
                indices, mode = None, "explicit_band_selection"
            if explicit_indices is not None:
                indices, mode = list(explicit_indices), "explicit_band_selection"
            if indices is None:
                raise ValueError("Provide six source band indices for rasters that are not six-band HLS or Sentinel-2 L1C")
            if any(index >= source.count for index in indices):
                raise ValueError("A selected band index is outside the source raster")
            if model_id == "prithvi-burn-scar-v2" and source.count != 6 and explicit_indices is None:
                raise ValueError("The burn-scar model expects six HLS bands; provide explicit indices only after verifying band meaning")
            bands = source.read([index + 1 for index in indices]).astype(np.float32, copy=False)
            masks = source.read_masks([index + 1 for index in indices]) > 0
            valid = masks.all(axis=0) & np.isfinite(bands).all(axis=0)
            for band_index, nodata in enumerate(source.nodatavals):
                if band_index in indices and nodata is not None:
                    selected_position = indices.index(band_index)
                    if np.isfinite(nodata):
                        valid &= bands[selected_position] != np.float32(nodata)
            valid &= np.all(bands != -9999.0, axis=0)
            valid_pixels = int(valid.sum())
            invalid_pixels = int(valid.size - valid_pixels)
            stored_ranges = []
            for band in bands:
                finite = band[np.isfinite(band)]
                stored_ranges.append((float(finite.min()), float(finite.max())) if finite.size else (0.0, 0.0))
            scaling = "divide_by_10000" if valid_pixels and float(bands[:, valid].mean()) > 1.0 else "none"
            if scaling == "divide_by_10000":
                bands = bands / 10000.0
            bands = np.where(valid[None, :, :], bands, 0.0).astype(np.float32)
            missing_transform = any(issubclass(item.category, NotGeoreferencedWarning) for item in georeference_warnings)
            has_affine = source.crs is not None and not missing_transform
            affine = list(source.transform)[:6] if has_affine else None
            if affine is not None and (not np.isfinite(affine).all() or source.transform.is_degenerate):
                raise ValueError("Invalid georeferencing transform")
            note = "Pixel geometry is relative to the submitted raster; no parent-scene offset is inferred."
            if not has_affine:
                note += " No reliable affine CRS is available."
            metadata = PrithviImage(
                path=reference, object_id=object_id, width=source.width, height=source.height,
                source_band_count=source.count, selected_band_indices_zero_based=indices,
                input_band_mode=mode, stored_dtypes=[source.dtypes[index] for index in indices],
                stored_ranges=stored_ranges, valid_pixels=valid_pixels, invalid_pixels=invalid_pixels,
                observation_status=("unobservable" if valid_pixels == 0 else
                                    "observed" if invalid_pixels == 0 else "partially_observed"),
                value_scaling=scaling,
                nodata_policy="Invalid or NoData pixels are set to zero and excluded from class statistics.",
                source_crs=source.crs.to_string() if source.crs else None,
                source_crs_wkt=source.crs.to_wkt() if source.crs else None,
                affine=affine, georeferenced=has_affine, georeference_note=note,
            )
    return np.moveaxis(bands, 0, -1), valid, metadata
