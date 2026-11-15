"""Stable CPU operations. All dispatch is restricted to this published tool set."""
from .raster_ops import OPERATIONS as RASTER_OPERATIONS
from .geometry_ops import OPERATIONS as GEOMETRY_OPERATIONS
from .numeric_ops import OPERATIONS as NUMERIC_OPERATIONS
from .metadata_ops import OPERATIONS as METADATA_OPERATIONS

OPERATIONS = (*METADATA_OPERATIONS, *RASTER_OPERATIONS, *GEOMETRY_OPERATIONS, *NUMERIC_OPERATIONS)
OPERATIONS_BY_NAME = {operation.name: operation for operation in OPERATIONS}


def execute(tool_id, arguments, *, assets=None, cancel=None):
    """Execute a published operation with exactly its MCP request contract."""
    if tool_id not in OPERATIONS_BY_NAME:
        raise ValueError("Unknown basic operation")
    return OPERATIONS_BY_NAME[tool_id].execute(arguments, assets=assets, cancel=cancel)


def rasterio_read_raster_window(arguments, **options):
    return execute("rasterio_read_raster_window", arguments, **options)


def rasterio_inspect_raster_metadata(arguments, **options):
    return execute("rasterio_inspect_raster_metadata", arguments, **options)


def pillow_render_raster_view(arguments, **options):
    return execute("pillow_render_raster_view", arguments, **options)


def rasterio_clip_raster_aoi(arguments, **options):
    return execute("rasterio_clip_raster_aoi", arguments, **options)


def affine_transform_coordinates(arguments, **options):
    return execute("affine_transform_coordinates", arguments, **options)


def rasterio_resample_raster_grid(arguments, **options):
    return execute("rasterio_resample_raster_grid", arguments, **options)


def shapely_measure_geometries(arguments, **options):
    return execute("shapely_measure_geometries", arguments, **options)


def shapely_analyze_spatial_relations(arguments, **options):
    return execute("shapely_analyze_spatial_relations", arguments, **options)


def rasterio_convert_raster_vector(arguments, **options):
    return execute("rasterio_convert_raster_vector", arguments, **options)


def shapely_validate_repair_geometries(arguments, **options):
    return execute("shapely_validate_repair_geometries", arguments, **options)


def numpy_summarize_valid_pixels(arguments, **options):
    return execute("numpy_summarize_valid_pixels", arguments, **options)


def scipy_process_threshold_mask(arguments, **options):
    return execute("scipy_process_threshold_mask", arguments, **options)
