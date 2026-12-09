"""Window, display, crop and grid operations with explicit pixel-edge transforms."""
from math import ceil, floor
from typing import Literal

import numpy as np
from affine import Affine
from PIL import Image, ImageDraw
from pydantic import Field, StrictBool, StrictFloat, StrictInt, field_validator, model_validator
from rasterio.crs import CRS
from rasterio.features import rasterize
from rasterio.windows import Window
from scipy.ndimage import map_coordinates
from shapely.affinity import affine_transform

from rs_tool_contracts.models import ContractModel, Envelope, validate_input_path
from rs_tool_contracts.execution import ToolFailure
from rs_tool_contracts.protocol import Operation
from .contracts import GeometrySource, Preview, RasterInfo, RasterRequest
from .common import (RasterData, RunContext, check_memory, load_layer, open_raster,
                     raster_info, read_mask, read_raster, source_valid_masks)


class PixelSize(ContractModel):
    width: StrictInt = Field(gt=0)
    height: StrictInt = Field(gt=0)


class PixelWindow(PixelSize):
    x: StrictInt = 0
    y: StrictInt = 0


class RasterTransform(ContractModel):
    source_path: str
    target_path: str
    source_to_target: list[float] = Field(min_length=6, max_length=6)
    target_to_source: list[float] = Field(min_length=6, max_length=6)
    source_size: PixelSize
    target_size: PixelSize
    convention: Literal["continuous_pixel_xy_top_left_corner"] = "continuous_pixel_xy_top_left_corner"


class DisplayRecipe(ContractModel):
    ranges: list[tuple[StrictFloat, StrictFloat]] | None = Field(default=None, min_length=1)
    percentiles: tuple[StrictFloat, StrictFloat] = (2.0, 98.0)

    @model_validator(mode="after")
    def valid_ranges(self):
        if not 0 <= self.percentiles[0] < self.percentiles[1] <= 100:
            raise ValueError("Display percentiles must increase within [0,100]")
        if self.ranges is not None and any(lo > hi for lo, hi in self.ranges):
            raise ValueError("Each display range must be ordered")
        return self


class PreviewOptions(ContractModel):
    preview_max_edge: StrictInt = Field(default=1024, ge=1, le=8192)


class ReadWindowRequest(RasterRequest, PreviewOptions):
    window: PixelWindow | None = None
    output_size: PixelSize | None = None
    bounds: Literal["error", "clip"] = "error"
    resampling: Literal["nearest", "bilinear"] = "nearest"
    output_dtype: Literal["preserve", "float32", "float64"] = "preserve"
    display: DisplayRecipe = Field(default_factory=DisplayRecipe)
    preview_bands: list[StrictInt] | None = Field(default=None,
        description="One or three 1-based positions within selected output bands. Defaults to all for 1/3 bands, otherwise first band as grayscale.")

    @field_validator("preview_bands")
    @classmethod
    def preview_selection(cls, value):
        if value is not None and (len(value) not in {1, 3} or min(value) < 1 or len(set(value)) != len(value)):
            raise ValueError("preview_bands requires one or three distinct positive positions")
        return value


class HeatmapSpec(ContractModel):
    path: str
    reference_path: str | None = Field(default=None, description="Required for pixel-only heatmaps to declare the parent grid")
    band: StrictInt = Field(default=1, ge=1)
    value_range: tuple[StrictFloat, StrictFloat]
    opacity: StrictFloat = Field(default=0.5, ge=0, le=1)
    _path = field_validator("path")(validate_input_path)

    @field_validator("reference_path")
    @classmethod
    def input_reference(cls, value):
        return validate_input_path(value) if value is not None else value

    @model_validator(mode="after")
    def increasing_range(self):
        if self.value_range[0] >= self.value_range[1]:
            raise ValueError("Heatmap value_range must be strictly increasing")
        return self


class RenderRequest(RasterRequest, PreviewOptions):
    display: DisplayRecipe = Field(default_factory=DisplayRecipe)
    overlays: GeometrySource | None = None
    overlay_color: tuple[StrictInt, StrictInt, StrictInt] = (255, 255, 0)
    overlay_width: StrictInt = Field(default=2, ge=1, le=64)
    heatmap: HeatmapSpec | None = None

    @field_validator("overlay_color")
    @classmethod
    def color_bytes(cls, value):
        if any(channel < 0 or channel > 255 for channel in value):
            raise ValueError("Overlay color channels must be in [0,255]")
        return value


class ClipRequest(RasterRequest):
    window: PixelWindow | None = None
    aoi: GeometrySource | None = None
    mode: Literal["rectangle", "square", "mask"] = "rectangle"
    margin_px: StrictFloat = Field(default=0, ge=0)
    bounds: Literal["error", "clip"] = "error"
    require_all_valid: StrictBool = False

    @model_validator(mode="after")
    def region_choice(self):
        if (self.window is None) == (self.aoi is None):
            raise ValueError("Provide exactly one of window and aoi")
        if self.mode == "mask" and self.aoi is None:
            raise ValueError("Polygon mask clipping requires an aoi geometry source")
        return self


class ResampleRequest(RasterRequest):
    output_size: PixelSize | None = None
    reference_path: str | None = None
    data_kind: Literal["continuous", "categorical", "instance", "mask"] = "continuous"
    resampling: Literal["nearest", "bilinear"] | None = None
    output_dtype: Literal["preserve", "float32", "float64"] = "preserve"

    @field_validator("reference_path")
    @classmethod
    def input_reference(cls, value):
        return validate_input_path(value) if value is not None else value

    @model_validator(mode="after")
    def grid_choice(self):
        if (self.output_size is None) == (self.reference_path is None):
            raise ValueError("Provide exactly one of output_size and reference_path")
        if self.data_kind != "continuous" and self.resampling not in {None, "nearest"}:
            raise ValueError("Categorical, instance and mask rasters require nearest resampling")
        if self.data_kind != "continuous" and self.output_dtype != "preserve":
            raise ValueError("Categorical, instance and mask rasters preserve their discrete dtype")
        return self


class WindowResult(ContractModel):
    kind: Literal["raster_window"] = "raster_window"
    raster: RasterInfo
    preview: Preview
    transform: RasterTransform
    window: PixelWindow
    truncated: bool
    display_ranges: list[tuple[float, float]]
    preview_source_bands: list[int]
    output_dtype_policy: Literal["preserve", "float32", "float64"]
    integer_rounding: Literal["nearest_even_and_dtype_clip"] | None


class RenderResult(ContractModel):
    kind: Literal["raster_view"] = "raster_view"
    source: RasterInfo
    preview: Preview
    display_ranges: list[tuple[float, float]]
    display_recipe_path: str
    overlay_ids: list[str]
    quantitative_asset_unchanged: Literal[True] = True


class ClipResult(ContractModel):
    kind: Literal["raster_clip"] = "raster_clip"
    raster: RasterInfo
    aoi_mask: RasterInfo
    image_valid_mask: RasterInfo
    transform: RasterTransform
    window: PixelWindow
    truncated: bool
    source_ids: list[str]
    mode: Literal["rectangle", "square", "mask"]


class ResampleResult(ContractModel):
    kind: Literal["resampled_raster"] = "resampled_raster"
    raster: RasterInfo
    transform: RasterTransform
    source: RasterInfo
    data_kind: Literal["continuous", "categorical", "instance", "mask"]
    resampling: Literal["nearest", "bilinear"]
    reference_path: str | None
    output_dtype_policy: Literal["preserve", "float32", "float64"]
    integer_rounding: Literal["nearest_even_and_dtype_clip"] | None
    spatial_detail_added: Literal[False] = False


class ReadWindowResponse(Envelope[WindowResult]):
    tool_id: Literal["rasterio_read_raster_window"] = "rasterio_read_raster_window"
    tool_version: Literal["4.0.1"] = "4.0.1"


class RenderResponse(Envelope[RenderResult]):
    tool_id: Literal["pillow_render_raster_view"] = "pillow_render_raster_view"
    tool_version: Literal["4.0.0"] = "4.0.0"


class ClipResponse(Envelope[ClipResult]):
    tool_id: Literal["rasterio_clip_raster_aoi"] = "rasterio_clip_raster_aoi"
    tool_version: Literal["4.0.0"] = "4.0.0"


class ResampleResponse(Envelope[ResampleResult]):
    tool_id: Literal["rasterio_resample_raster_grid"] = "rasterio_resample_raster_grid"
    tool_version: Literal["4.0.1"] = "4.0.1"


def _six(transform):
    return [float(value) for value in tuple(transform)[:6]]


def _transform(source, target, target_to_source):
    return RasterTransform(source_path=source.path, target_path=target.path,
        source_to_target=_six(~target_to_source), target_to_source=_six(target_to_source),
        source_size=PixelSize(width=source.width, height=source.height),
        target_size=PixelSize(width=target.width, height=target.height))


def _window(window, info, bounds):
    original = window or PixelWindow(x=0, y=0, width=info.width, height=info.height)
    left, top = max(0, original.x), max(0, original.y)
    right = min(info.width, original.x + original.width)
    bottom = min(info.height, original.y + original.height)
    truncated = (left, top, right, bottom) != (original.x, original.y,
        original.x + original.width, original.y + original.height)
    if truncated and bounds == "error":
        raise ValueError("Requested crop extends outside the source; choose bounds='clip' to record truncation")
    if right <= left or bottom <= top:
        raise ValueError("Requested crop does not intersect the source raster")
    return PixelWindow(x=left, y=top, width=right-left, height=bottom-top), truncated


def _allocation(size, count, request):
    # Float coordinates, values and validity weights coexist while sampling.
    estimate = size.width * size.height * (32 + 24 * count)
    if estimate > request.max_memory_mb * 1024 * 1024:
        raise ToolFailure("RESOURCE_LIMIT", "Target grid exceeds max_memory_mb; request a smaller grid or raise the explicit limit")


def _raster_header(request, assets):
    item = request.inputs[0]
    with open_raster(assets, item.path) as dataset:
        bands = request.bands or list(range(1, dataset.count + 1))
        if max(bands) > dataset.count:
            raise ValueError("Requested band is outside the source raster")
        if len({dataset.dtypes[index-1] for index in bands}) != 1:
            raise ValueError("Selected bands must share one dtype")
        if np.dtype(dataset.dtypes[bands[0]-1]).kind not in "buif":
            raise ValueError("Only real numeric raster values are supported")
        return raster_info(dataset, item.path, bands, item.object_id)


def _read_window_source(request, assets, info, window):
    """Read just the requested pixels; the attached info retains the parent frame."""
    rio_window = Window(window.x, window.y, window.width, window.height)
    check_memory((info.count, window.height, window.width), info.dtype, request.max_memory_mb)
    with open_raster(assets, info.path) as dataset:
        data = dataset.read(info.bands, window=rio_window)
        valid = (source_valid_masks(dataset, assets, info.path, info.bands, window=rio_window) > 0) & np.isfinite(data)
    if request.mask is not None:
        mask = request.mask
        if mask.key is not None:
            # NPZ compression requires decoding its complete array, with the common reader's budget check.
            external = read_mask(mask, assets, info, request.max_memory_mb)
            valid &= external[:, window.y:window.y+window.height, window.x:window.x+window.width]
        else:
            if (mask.reference_path is not None
                    and assets.resolve_input(mask.reference_path, must_exist=False) != assets.resolve_input(info.path, must_exist=False)):
                raise ValueError("Mask reference_path must identify the raster being processed")
            with open_raster(assets, mask.path) as dataset:
                if (dataset.width, dataset.height) != (info.width, info.height):
                    raise ValueError("Mask dimensions differ from the raster")
                if dataset.rs_has_affine != (info.crs is not None and info.affine is not None):
                    raise ValueError("Mask and source georeferencing differ")
                if info.crs and info.affine is not None:
                    if dataset.crs != CRS.from_user_input(info.crs) or not np.allclose(
                        tuple(dataset.transform)[:6], info.affine, rtol=0, atol=1e-10):
                        raise ValueError("Mask and source must have the same CRS and affine grid")
                elif mask.reference_path is None:
                    raise ValueError("A pixel-only mask requires reference_path")
                if dataset.count not in {1, info.count}:
                    raise ValueError("Mask must have one or the selected number of bands")
                check_memory((dataset.count, window.height, window.width), dataset.dtypes[0], request.max_memory_mb)
                values = dataset.read(window=rio_window)
                values = np.where(source_valid_masks(dataset, assets, mask.path,
                    list(range(1, dataset.count+1)), window=rio_window) > 0, values, 0)
                if not np.isin(values, [0, 1, 255]).all():
                    raise ValueError("Masks must contain boolean, 0/1 or 0/255 values")
                valid &= values != 0
        info.valid_mask = mask
    return RasterData(data, valid, info)


def _sample(data, valid, size, target_to_source, method, request, ctx):
    """Sample centers while transforms themselves always address pixel boundaries."""
    _allocation(size, data.shape[0], request)
    if size.width == data.shape[2] and size.height == data.shape[1] and target_to_source == Affine.identity():
        return data.copy(), valid.copy()
    yy, xx = np.indices((size.height, size.width), dtype=np.float64)
    xx += 0.5
    yy += 0.5
    sx = target_to_source.a * xx + target_to_source.b * yy + target_to_source.c - 0.5
    sy = target_to_source.d * xx + target_to_source.e * yy + target_to_source.f - 0.5
    inside = (sx >= -0.5) & (sy >= -0.5) & (sx < data.shape[2] - 0.5) & (sy < data.shape[1] - 0.5)
    integer_nearest = method == "nearest" and data.dtype.kind in "iu"
    if integer_nearest:
        # SciPy's order-0 sampler still converts integer values through double,
        # which merges distinct int64/uint64 labels beyond 2**53. Gather native
        # values directly, matching order-0 ties and nearest border extension.
        # Out-of-footprint/nonfinite coordinates must be safe before casting;
        # their gathered values are discarded by the existing inside mask.
        ix = np.clip(np.floor(np.where(inside, sx, 0.0) + 0.5), 0, data.shape[2] - 1).astype(np.intp)
        iy = np.clip(np.floor(np.where(inside, sy, 0.0) + 0.5), 0, data.shape[1] - 1).astype(np.intp)
    else:
        coords = np.stack([sy, sx])
    if method == "bilinear" and data.dtype.kind in "iu" and np.any(np.abs(data.astype(np.float64)) > 2**53):
        raise ValueError("Bilinear sampling cannot preserve integer precision beyond 2**53; use nearest")
    dtype = data.dtype if method == "nearest" else np.float64
    output = np.zeros((data.shape[0], size.height, size.width), dtype=dtype)
    output_valid = np.zeros(output.shape, dtype=bool)
    for band in range(data.shape[0]):
        ctx.check()
        if integer_nearest:
            weights = valid[band, iy, ix]
            values = data[band, iy, ix]
        elif method == "nearest":
            weights = map_coordinates(valid[band].astype(np.uint8), coords, order=0, mode="nearest")
            values = map_coordinates(data[band], coords, order=0, mode="nearest")
        else:
            weights = map_coordinates(valid[band].astype(np.float64), coords, order=1, mode="nearest")
            numerator = map_coordinates(np.where(valid[band], data[band], 0).astype(np.float64),
                                        coords, order=1, mode="nearest")
            values = np.divide(numerator, weights, out=np.zeros_like(numerator), where=weights > 1e-12)
        ok = inside & (weights > 1e-12) & np.isfinite(values)
        output[band] = np.where(ok, values, 0)
        output_valid[band] = ok
    return output, output_valid


def _output_dtype(data, source_dtype, policy):
    target = np.dtype(source_dtype if policy == "preserve" else policy)
    if target.kind in "iu" and data.dtype != target:
        limits = np.iinfo(target)
        return np.clip(np.rint(data), limits.min, limits.max).astype(target), "nearest_even_and_dtype_clip"
    return data.astype(target, copy=False), None


def _preview_size(width, height, max_edge):
    factor = min(1, max_edge / max(width, height))
    return PixelSize(width=max(1, round(width * factor)), height=max(1, round(height * factor)))


def _rgba(data, valid, recipe):
    if data.shape[0] not in {1, 3}:
        raise ValueError("Display requires exactly one grayscale band or three explicitly ordered RGB bands")
    if recipe.ranges is not None and len(recipe.ranges) != data.shape[0]:
        raise ValueError("Display ranges must contain one pair per displayed band")
    channels, ranges = [], []
    for index, band in enumerate(data):
        if recipe.ranges is None:
            values = band[valid[index]]
            lo, hi = (np.percentile(values, recipe.percentiles).tolist() if values.size else [0, 0])
        else:
            lo, hi = recipe.ranges[index]
        ranges.append((float(lo), float(hi)))
        scaled = np.clip((band.astype(float) - lo) / (hi - lo), 0, 1) if hi > lo else np.zeros(band.shape)
        channels.append(np.rint(np.where(valid[index], scaled, 0) * 255).astype(np.uint8))
    if len(channels) == 1:
        channels *= 3
    return np.stack(channels + [(np.all(valid, axis=0) * 255).astype(np.uint8)], axis=-1), ranges


def _save_preview(ctx, image, source_to_preview):
    path = ctx.path / "preview.png"
    image.save(path, format="PNG")
    logical = ctx.ref(path)
    ctx.add_artifact("preview", path, "image/png")
    return Preview(path=logical, width=image.width, height=image.height,
                   source_to_preview=_six(source_to_preview))


def _source_affine(info, local_to_source):
    return _six(Affine(*info.affine) * local_to_source) if info.affine is not None else None


def _pixel_geometries(source, info, assets):
    layer = load_layer(source, assets)
    if assets.resolve_input(layer.frame.reference_path, must_exist=False) != assets.resolve_input(info.path, must_exist=False):
        raise ValueError("Geometry must reference the input raster; transform it explicitly first")
    geometries = [feature.geometry.to_shapely() for feature in layer.features]
    if layer.frame.space == "map":
        if info.affine is None or info.crs is None or CRS.from_user_input(info.crs) != CRS.from_user_input(layer.frame.crs):
            raise ValueError("Map geometry requires the same reliable affine CRS as the raster")
        inverse = ~Affine(*info.affine)
        geometries = [affine_transform(geom, [inverse.a, inverse.b, inverse.d, inverse.e, inverse.c, inverse.f])
                      for geom in geometries]
    return layer, geometries


def _draw_geometry(draw, geometry, transform, color, width):
    if geometry.is_empty:
        return
    def points(coordinates):
        return [transform * tuple(point) for point in coordinates]
    if geometry.geom_type == "Point":
        x, y = transform * (geometry.x, geometry.y)
        draw.ellipse((x-width, y-width, x+width, y+width), fill=color)
    elif geometry.geom_type in {"LineString", "LinearRing"}:
        draw.line(points(geometry.coords), fill=color, width=width)
    elif geometry.geom_type == "Polygon":
        draw.line(points(geometry.exterior.coords), fill=color, width=width)
        for ring in geometry.interiors:
            draw.line(points(ring.coords), fill=color, width=width)
    else:
        for part in geometry.geoms:
            _draw_geometry(draw, part, transform, color, width)


def read_window_handler(request, assets, run_id, cancel):
    with RunContext(request, assets, run_id, cancel, "rasterio_read_raster_window") as ctx:
        info = _raster_header(request, assets)
        window, truncated = _window(request.window, info, request.bounds)
        source = _read_window_source(request, assets, info, window)
        data, valid = source.data, source.valid
        size = request.output_size or PixelSize(width=window.width, height=window.height)
        target_to_window = Affine.scale(window.width / size.width, window.height / size.height)
        data, valid = _sample(data, valid, size, target_to_window, request.resampling, request, ctx)
        data, rounding = _output_dtype(data, source.info.dtype, request.output_dtype)
        target_to_source = Affine.translation(window.x, window.y) * target_to_window
        raster = ctx.write_raster("window.tif", data, valid, source.info,
                                  affine=_source_affine(source.info, target_to_source))
        preview_bands = request.preview_bands or (list(range(1, data.shape[0]+1)) if data.shape[0] in {1, 3} else [1])
        if max(preview_bands) > data.shape[0]:
            raise ValueError("preview_bands exceeds the selected output band count")
        selected = [band-1 for band in preview_bands]
        rgba, ranges = _rgba(data[selected], valid[selected], request.display)
        preview_size = _preview_size(size.width, size.height, request.preview_max_edge)
        image = Image.fromarray(rgba).resize((preview_size.width, preview_size.height), Image.Resampling.NEAREST)
        source_to_preview = Affine.scale(preview_size.width/size.width, preview_size.height/size.height) * ~target_to_source
        preview = _save_preview(ctx, image, source_to_preview)
        return ctx.finish(ReadWindowResponse(run_id=run_id, result=WindowResult(raster=raster,
            preview=preview, transform=_transform(source.info, raster, target_to_source),
            window=window, truncated=truncated, display_ranges=ranges,
            preview_source_bands=[source.info.bands[index] for index in selected],
            output_dtype_policy=request.output_dtype, integer_rounding=rounding)))


def render_handler(request, assets, run_id, cancel):
    with RunContext(request, assets, run_id, cancel, "pillow_render_raster_view") as ctx:
        source = read_raster(request, assets)
        rgba, ranges = _rgba(source.data, source.valid, request.display)
        size = _preview_size(source.info.width, source.info.height, request.preview_max_edge)
        image = Image.fromarray(rgba).resize((size.width, size.height), Image.Resampling.NEAREST)
        source_to_preview = Affine.scale(size.width/source.info.width, size.height/source.info.height)
        if request.heatmap is not None:
            heat = read_raster(RasterRequest(inputs=[{"path": request.heatmap.path}],
                bands=[request.heatmap.band]), assets)
            same_grid = (heat.info.width, heat.info.height, heat.info.crs, heat.info.affine) == (
                source.info.width, source.info.height, source.info.crs, source.info.affine)
            if not same_grid:
                raise ValueError("Heatmap and raster must share the same explicit grid; resample first")
            if (request.heatmap.reference_path is not None
                    and assets.resolve_input(request.heatmap.reference_path, must_exist=False) != assets.resolve_input(source.info.path, must_exist=False)):
                raise ValueError("Heatmap reference_path must identify the displayed raster")
            if source.info.crs is None and request.heatmap.reference_path is None:
                raise ValueError("A pixel-only heatmap requires reference_path; equal shape alone is insufficient")
            lo, hi = request.heatmap.value_range
            values = np.clip((heat.data[0].astype(float)-lo)/(hi-lo), 0, 1)
            colors = np.zeros((*values.shape, 4), dtype=np.uint8)
            colors[..., 0] = np.rint(np.where(heat.valid[0], values, 0)*255).astype(np.uint8)
            colors[..., 2] = np.rint(np.where(heat.valid[0], 1-values, 0)*255).astype(np.uint8)
            colors[..., 3] = np.rint(heat.valid[0] * np.all(source.valid, axis=0) * request.heatmap.opacity * 255).astype(np.uint8)
            image = Image.alpha_composite(image, Image.fromarray(colors).resize(image.size, Image.Resampling.NEAREST))
        overlay_ids = []
        if request.overlays is not None:
            layer, geometries = _pixel_geometries(request.overlays, source.info, assets)
            draw = ImageDraw.Draw(image)
            for feature, geometry in zip(layer.features, geometries):
                ctx.check()
                _draw_geometry(draw, geometry, source_to_preview, (*request.overlay_color, 255), request.overlay_width)
                overlay_ids.append(feature.feature_id)
        preview = _save_preview(ctx, image, source_to_preview)
        recipe_path = ctx.write_json("display_recipe.json", {
            "source": source.info.model_dump(mode="json"), "display": request.display.model_dump(mode="json"),
            "actual_ranges": ranges, "preview": preview.model_dump(mode="json"),
            "overlays": request.overlays.model_dump(mode="json") if request.overlays else None,
            "overlay_color": request.overlay_color, "overlay_width": request.overlay_width,
            "heatmap": request.heatmap.model_dump(mode="json") if request.heatmap else None}, role="display_recipe")
        return ctx.finish(RenderResponse(run_id=run_id, result=RenderResult(source=source.info,
            preview=preview, display_ranges=ranges, display_recipe_path=recipe_path, overlay_ids=overlay_ids)))


def clip_handler(request, assets, run_id, cancel):
    with RunContext(request, assets, run_id, cancel, "rasterio_clip_raster_aoi") as ctx:
        source_info = _raster_header(request, assets)
        geometries, source_ids = [], []
        if request.aoi is not None:
            layer, geometries = _pixel_geometries(request.aoi, source_info, assets)
            if not geometries or any(g.is_empty or not g.is_valid for g in geometries):
                raise ValueError("AOI must contain non-empty valid geometries; check or repair topology first")
            if request.mode == "mask" and any(g.geom_type not in {"Polygon", "MultiPolygon"} for g in geometries):
                raise ValueError("Masked clipping requires polygon AOIs")
            left = min(geom.bounds[0] for geom in geometries)
            top = min(geom.bounds[1] for geom in geometries)
            right = max(geom.bounds[2] for geom in geometries)
            bottom = max(geom.bounds[3] for geom in geometries)
            source_ids = list(dict.fromkeys(identifier for feature in layer.features
                                           for identifier in [feature.feature_id, *feature.source_ids]))
        else:
            left, top = request.window.x, request.window.y
            right, bottom = left + request.window.width, top + request.window.height
        left, top = floor(left-request.margin_px), floor(top-request.margin_px)
        right, bottom = ceil(right+request.margin_px), ceil(bottom+request.margin_px)
        if request.mode == "square":
            side = max(right-left, bottom-top)
            left, top = floor((left+right-side)/2), floor((top+bottom-side)/2)
            right, bottom = left+side, top+side
        window, truncated = _window(PixelWindow(x=left, y=top, width=right-left, height=bottom-top), source_info, request.bounds)
        source = _read_window_source(request, assets, source_info, window)
        data, image_valid = source.data, source.valid
        target_to_source = Affine.translation(window.x, window.y)
        affine = _source_affine(source.info, target_to_source)
        aoi = np.ones((window.height, window.width), dtype=np.uint8)
        if geometries:
            aoi = rasterize([(geom, 1) for geom in geometries], out_shape=aoi.shape,
                            transform=target_to_source, fill=0, all_touched=False, dtype="uint8")
        valid = image_valid & aoi[None].astype(bool) if request.mode == "mask" else image_valid
        if request.require_all_valid and not np.all(valid):
            raise ValueError("The requested model crop contains invalid pixels; choose a fully observed ROI")
        output_info = source.info
        if request.aoi is not None and len(layer.features) == 1:
            output_info = source.info.model_copy(update={"object_id": layer.features[0].feature_id})
        raster = ctx.write_raster("clip.tif", data, valid, output_info, affine=affine)
        # The two masks distinguish missing observations from deliberate AOI exclusion.
        mask_info = source.info.model_copy(update={"count": 1, "bands": [1], "scales": [1.0],
            "offsets": [0.0], "band_names": ["aoi_membership"], "units": [None], "nodata": [None]})
        aoi_info = ctx.write_raster("aoi_mask.tif", aoi[None], np.ones((1,*aoi.shape), dtype=bool), mask_info, affine=affine)
        valid_source_info = source.info.model_copy(update={"scales": [1.0]*len(source.info.bands),
            "offsets": [0.0]*len(source.info.bands), "band_names": ["image_valid"]*len(source.info.bands),
            "units": [None]*len(source.info.bands), "nodata": [None]*len(source.info.bands)})
        valid_info = ctx.write_raster("image_valid_mask.tif", image_valid.astype(np.uint8),
                                     np.ones(image_valid.shape, dtype=bool), valid_source_info, affine=affine)
        return ctx.finish(ClipResponse(run_id=run_id, result=ClipResult(raster=raster,
            aoi_mask=aoi_info, image_valid_mask=valid_info, transform=_transform(source.info, raster, target_to_source),
            window=window, truncated=truncated, source_ids=source_ids, mode=request.mode)))


def resample_handler(request, assets, run_id, cancel):
    with RunContext(request, assets, run_id, cancel, "rasterio_resample_raster_grid") as ctx:
        source = read_raster(request, assets)
        if request.reference_path is not None:
            reference = _raster_header(RasterRequest(inputs=[{"path": request.reference_path}], bands=[1]), assets)
            if source.info.crs is None or source.info.affine is None or reference.crs is None or reference.affine is None:
                raise ValueError("Reference-grid adaptation requires reliable affine CRS metadata on both rasters")
            if CRS.from_user_input(source.info.crs) != CRS.from_user_input(reference.crs):
                raise ValueError("Cross-CRS transformation is outside this tool's scope")
            target_to_source = ~Affine(*source.info.affine) * Affine(*reference.affine)
            affine = reference.affine
            size = PixelSize(width=reference.width, height=reference.height)
        else:
            size = request.output_size
            target_to_source = Affine.scale(source.info.width/size.width, source.info.height/size.height)
            affine = _source_affine(source.info, target_to_source)
        method = request.resampling or ("bilinear" if request.data_kind == "continuous" else "nearest")
        data, valid = _sample(source.data, source.valid, size, target_to_source, method, request, ctx)
        data, rounding = _output_dtype(data, source.info.dtype, request.output_dtype)
        raster = ctx.write_raster("resampled.tif", data, valid, source.info, affine=affine)
        return ctx.finish(ResampleResponse(run_id=run_id, result=ResampleResult(raster=raster,
            transform=_transform(source.info, raster, target_to_source), source=source.info,
            data_kind=request.data_kind, resampling=method, reference_path=request.reference_path,
            output_dtype_policy=request.output_dtype, integer_rounding=rounding)))


OPERATIONS = (
    Operation("rasterio_read_raster_window", "Raster window and multiscale preview",
        "Read a bounded raster window with explicit 1-based band selection and optional resizing. "
        "Return quantitative raster, PNG preview and reversible continuous pixel-edge mapping. "
        "Preview uses explicit one/three band positions, defaulting to first-band grayscale for other band counts. CPU only.",
        ReadWindowRequest, ReadWindowResponse, read_window_handler),
    Operation("pillow_render_raster_view", "Raster display and geometry overlay",
        "Render one grayscale or three explicitly ordered RGB bands using stated display ranges or percentiles. "
        "Optionally overlay point/line/polygon geometry or a same-grid heatmap; quantitative assets are unchanged. "
        "PNG previews are for display only and include pixel mapping and display recipe. CPU only.",
        RenderRequest, RenderResponse, render_handler),
    Operation("rasterio_clip_raster_aoi", "Raster AOI and context crop",
        "Crop a rectangle, square context or polygon AOI with explicit margins and bounds policy. "
        "Keep image validity separate from AOI exclusion, object identities and reversible parent-pixel mapping. "
        "An optional all-valid requirement protects model inputs. CPU only.",
        ClipRequest, ClipResponse, clip_handler),
    Operation("rasterio_resample_raster_grid", "Raster size and same-CRS grid adaptation",
        "Resample to a declared size or reliable same-CRS affine reference grid. "
        "Categorical, instance and mask data require nearest; continuous data defaults to validity-weighted bilinear. "
        "Preserve scale and parent mapping; resampling adds no observed detail and performs no registration. CPU only.",
        ResampleRequest, ResampleResponse, resample_handler),
)
