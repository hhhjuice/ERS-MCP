"""CPU raster and geometry operations with identical Python/CLI/MCP contracts."""

from .api import (
    execute, rasterio_inspect_raster_metadata, rasterio_read_raster_window, pillow_render_raster_view,
    rasterio_clip_raster_aoi, affine_transform_coordinates,
    rasterio_resample_raster_grid, shapely_measure_geometries,
    shapely_analyze_spatial_relations, rasterio_convert_raster_vector,
    shapely_validate_repair_geometries, numpy_summarize_valid_pixels,
    scipy_process_threshold_mask,
)

__all__ = [
    "execute", "rasterio_inspect_raster_metadata", "rasterio_read_raster_window", "pillow_render_raster_view",
    "rasterio_clip_raster_aoi", "affine_transform_coordinates",
    "rasterio_resample_raster_grid", "shapely_measure_geometries",
    "shapely_analyze_spatial_relations", "rasterio_convert_raster_vector",
    "shapely_validate_repair_geometries", "numpy_summarize_valid_pixels",
    "scipy_process_threshold_mask",
]
