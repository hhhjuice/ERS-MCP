"""Strict RGB reading for geometry methods; raster dependencies are method-local."""

import warnings

from .geometry import GeometryImage


def read_rgb(path, reference, object_id, required_shape=None):
    import numpy as np
    import rasterio
    from rasterio.enums import ColorInterp
    from rasterio.errors import NotGeoreferencedWarning

    with warnings.catch_warnings(record=True) as georeference_warnings:
        warnings.simplefilter("always", NotGeoreferencedWarning)
        source = None
        for driver in ("GTiff", "PNG", "JPEG"):
            georeference_warnings.clear()
            try:
                source = rasterio.open(path, driver=driver)
                break
            except rasterio.errors.RasterioIOError:
                continue
        if source is None:
            raise ValueError("Supported RGB input containers are PNG, JPEG and TIFF")
        with source:
            if source.driver not in {"PNG", "JPEG", "GTiff"}:
                raise ValueError("Supported RGB input containers are PNG, JPEG and TIFF")
            if source.count != 3 or any(dtype != "uint8" for dtype in source.dtypes):
                raise ValueError("Input must be three-channel uint8 RGB; convert explicitly upstream")
            colors = source.colorinterp
            rgb = (ColorInterp.red, ColorInterp.green, ColorInterp.blue)
            if all(color in colors for color in rgb):
                bands = [colors.index(color) + 1 for color in rgb]
                interpretation = "RGB selected from explicit color interpretation"
            elif all(color in (ColorInterp.undefined, ColorInterp.gray) for color in colors):
                bands = [1, 2, 3]
                interpretation = "Untagged three bands interpreted as RGB in stored order"
            else:
                raise ValueError("Input bands conflict with the required RGB interpretation")
            if required_shape is not None and (source.height, source.width) != tuple(required_shape):
                raise ValueError(f"Input dimensions must be {required_shape[1]}x{required_shape[0]} pixels")
            scales = [float(source.scales[index - 1]) for index in bands]
            offsets = [float(source.offsets[index - 1]) for index in bands]
            if scales != [1.0] * 3 or offsets != [0.0] * 3:
                raise ValueError("Input must contain uint8 RGB display values without unapplied scale/offset")
            data = source.read(bands).transpose(1, 2, 0)
            # All required bands must be valid; dataset_mask() alone may use OR semantics.
            valid = (source.read_masks(bands) > 0).all(axis=0)
            valid_pixels = int(valid.sum())
            if 0 < valid_pixels < source.width * source.height:
                raise ValueError("Partially invalid RGB inputs are unsupported; supply a fully valid ROI")
            gcps, _ = source.gcps
            if gcps or source.rpcs:
                raise ValueError("GCP/RPC georeferencing is unsupported; provide an orthorectified RGB asset")
            # A CRS alone is not evidence of an affine transform. GDAL supplies an
            # identity fallback when no transform exists, accompanied by this warning.
            missing_transform = any(issubclass(item.category, NotGeoreferencedWarning)
                                    for item in georeference_warnings)
            has_affine = source.crs is not None and not missing_transform
            affine = list(source.transform)[:6] if has_affine else None
            if affine is not None and (not np.isfinite(affine).all() or source.transform.is_degenerate):
                raise ValueError("Invalid georeferencing transform")
            note = "Pixel geometry is relative to this submitted image; no parent-scene offsets are inferred."
            if not has_affine:
                note += " No reliable affine CRS is available."
            nodata = source.nodata
            band_nodata = [source.nodatavals[index - 1] for index in bands]
            if any(value is not None and not np.isfinite(value) for value in band_nodata):
                raise ValueError("Non-finite NoData is incompatible with uint8 RGB")
            metadata = GeometryImage(
                path=reference, object_id=object_id, width=source.width, height=source.height,
                rgb_bands=bands, band_interpretation=interpretation,
                source_crs=source.crs.to_string() if source.crs else None,
                source_crs_wkt=source.crs.to_wkt() if source.crs else None,
                affine=affine, georeferenced=has_affine, georeference_note=note,
                nodata=nodata, band_nodata=band_nodata, scales=scales, offsets=offsets,
                valid_pixels=valid_pixels,
                observation_status="observed" if valid_pixels else "unobservable",
            )
    return np.ascontiguousarray(data), metadata
