"""Native MMCV decoding with optional, non-blocking geospatial metadata."""

import logging
import math
import warnings
from pathlib import Path

import numpy as np
import rasterio
from rasterio.errors import NotGeoreferencedWarning
from rasterio.warp import transform_geom
from shapely.geometry import mapping, shape
from shapely.geometry.polygon import orient

TILE_SIZE = 1024
OVERLAP = 200
LOG = logging.getLogger("drnet")


def box_polygon(box):
    """LE90 clockwise image-coordinate box -> closed continuous-pixel ring."""
    cx, cy, width, height, angle = map(float, box)
    c, s = math.cos(angle), math.sin(angle)
    points = [[cx + x * c - y * s, cy + x * s + y * c]
              for x, y in ((-width / 2, -height / 2), (width / 2, -height / 2),
                           (width / 2, height / 2), (-width / 2, height / 2))]
    return points + [points[0].copy()]


def metadata_number(value):
    """Keep non-finite source metadata explicit without non-standard JSON."""
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else str(value)


class RasterSource:
    def __init__(self, path):
        self.path = Path(path).expanduser().resolve()
        self.dataset = None
        self.image = None
        self.crs = self.transform = None
        self.georeferenced = False
        self.warnings = []

    def __enter__(self):
        import mmcv
        # Match methods/DRNet: let the native decoder determine admissibility.
        self.image = mmcv.imread(str(self.path))
        if self.image is None:
            raise ValueError("Image could not be decoded by mmcv.imread")
        self.height, self.width = self.image.shape[:2]
        self.metadata = {
            "path": str(self.path), "width": self.width, "height": self.height,
            "dtype": str(self.image.dtype), "rgb_bands": [],
            "decoded_channels": self.image.shape[2] if self.image.ndim == 3 else 1,
            "decoder": "mmcv.imread(flag=color, channel_order=bgr, default backend)",
            "band_interpretation": "Upstream default color decoding; network preprocessing converts BGR to RGB",
            "source": None, "georeferenced": False, "source_crs": None,
            "source_crs_wkt": None, "affine": None, "nodata": None,
            "georeference_note": "No reliable affine CRS: pixel coordinates only",
        }
        self._read_metadata()
        return self

    def _read_metadata(self):
        try:
            with warnings.catch_warnings(record=True) as recorded:
                warnings.simplefilter("always", NotGeoreferencedWarning)
                self.dataset = rasterio.open(self.path)
            ds = self.dataset
            self.crs, self.transform = ds.crs, ds.transform
            source = {
                "width": ds.width, "height": ds.height, "band_count": ds.count,
                "dtypes": list(ds.dtypes),
                "color_interpretation": [color.name for color in ds.colorinterp],
                "scales": [metadata_number(v) for v in ds.scales],
                "offsets": [metadata_number(v) for v in ds.offsets],
                "nodata_values": [metadata_number(v) for v in ds.nodatavals],
                "valid_pixels": None,
                "mask_policy": "Quality metadata only; upstream inference ignores source masks and alpha",
            }
            self.metadata["source"] = source
            try:
                source["valid_pixels"] = int(np.count_nonzero(ds.dataset_mask()))
                if source["valid_pixels"] < ds.width * ds.height:
                    self.warnings.append("SOURCE_INVALID_PIXELS: native predictions are retained; source masks do not filter inference. Zero detections do not establish absence.")
            except Exception:
                self.warnings.append("SOURCE_MASK_UNAVAILABLE: native inference is unaffected.")
            self.metadata["source_crs"] = self.crs.to_string() if self.crs else None
            self.metadata["source_crs_wkt"] = self.crs.to_wkt() if self.crs else None
            nodata = metadata_number(ds.nodata)
            self.metadata["nodata"] = nodata if isinstance(nodata, (float, int)) else None
            if tuple(source["color_interpretation"][:3]) == ("red", "green", "blue"):
                self.metadata["rgb_bands"] = [1, 2, 3]
            gcps, _ = ds.gcps
            missing_affine = any(issubclass(item.category, NotGeoreferencedWarning) for item in recorded)
            if self.crs is None or missing_affine or gcps or ds.rpcs:
                self.disable_georeference("No reliable affine CRS, or GCP/RPC georeferencing; pixel results retained")
                return
            coefficients = list(self.transform)[:6]
            if not np.isfinite(coefficients).all() or self.transform.is_degenerate:
                self.disable_georeference("Invalid affine transform; pixel results retained")
                return
            if (ds.height, ds.width) != (self.height, self.width) or self._has_orientation():
                self.disable_georeference("Decoded image orientation/grid differs from source metadata; pixel results retained")
                return
            self.georeferenced = True
            self.metadata.update(georeferenced=True, affine=coefficients,
                georeference_note="CRS and affine transform; continuous pixel coordinates, no added half-pixel offset")
        except Exception:
            LOG.debug("Optional raster metadata could not be read", exc_info=True)
            self.disable_georeference("Raster metadata unavailable; upstream-decoded pixel results retained")

    def _has_orientation(self):
        from PIL import Image
        try:
            with Image.open(self.path) as image:
                return image.getexif().get(274, 1) != 1
        except Exception:
            return self.dataset.tags().get("TIFFTAG_ORIENTATION", "1") not in {"1", "top-left"}

    def disable_georeference(self, note):
        self.georeferenced = False
        self.metadata.update(georeferenced=False, affine=None, georeference_note=note)
        message = "GEOREFERENCE_UNAVAILABLE: " + note
        if message not in self.warnings:
            self.warnings.append(message)

    def __exit__(self, *args):
        if self.dataset is not None:
            self.dataset.close()
        self.image = None

    def geometry(self, pixel_ring):
        a, b, c, d, e, f = list(self.transform)[:6]
        source_ring = [[a * x + b * y + c, d * x + e * y + f] for x, y in pixel_ring]
        source_geometry = {"type": "Polygon", "coordinates": [source_ring]}
        wgs84 = transform_geom(self.crs, "EPSG:4326", source_geometry, antimeridian_cutting=True)
        geom = shape(wgs84)
        if geom.is_empty or not geom.is_valid:
            raise ValueError("Reprojection produced invalid geographic geometry")
        if geom.geom_type == "Polygon":
            wgs84 = mapping(orient(geom, sign=1.0))
        elif geom.geom_type == "MultiPolygon":
            from shapely.geometry import MultiPolygon
            wgs84 = mapping(MultiPolygon([orient(p, sign=1.0) for p in geom.geoms]))
        if not np.isfinite(geom.bounds).all():
            raise ValueError("Reprojection produced non-finite coordinates")
        west, south, east, north = geom.bounds
        if west < -180 or east > 180 or south < -90 or north > 90:
            raise ValueError("Reprojection produced coordinates outside WGS84 longitude/latitude bounds")
        return source_geometry, wgs84

    def preview(self, max_size=2048):
        import mmcv
        scale = min(1.0, max_size / max(self.width, self.height))
        size = (max(1, round(self.width * scale)), max(1, round(self.height * scale)))
        return np.ascontiguousarray(mmcv.imresize(self.image, size))
