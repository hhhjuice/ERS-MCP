"""Deterministic discrete conversion, exact statistics, and threshold morphology."""
from typing import Annotated, Literal

import numpy as np
import shapely
from affine import Affine
from pydantic import Field, StrictBool, StrictInt, model_validator
from rasterio.crs import CRS
from rasterio.features import rasterize, shapes
from scipy import ndimage
from rs_tool_contracts.execution import ToolFailure
from rs_tool_contracts.models import ContractModel, Envelope
from rs_tool_contracts.protocol import Operation

from .common import RunContext, load_layer, open_raster, read_raster
from .contracts import Feature, Frame, Geometry, GeometryLayer, GeometrySource, MaskRef, RasterInfo, RasterRequest


FiniteNumber = Annotated[float, Field(strict=True)]
LabelValue = Annotated[StrictInt, Field(ge=-(2**31), le=2**31 - 1)]


class LabelAssignment(ContractModel):
    feature_id: str = Field(min_length=1)
    value: LabelValue


class RasterVectorRequest(RasterRequest):
    mode: Literal["polygonize", "rasterize"]
    data_kind: Literal["categorical", "instance", "mask"] = "categorical"
    geometry_source: GeometrySource | None = None
    label_values: list[LabelAssignment] | None = None
    background: LabelValue = 0
    connectivity: Literal[4, 8] = 4
    all_touched: StrictBool = False
    overlap: Literal["error", "last"] = "error"

    @model_validator(mode="after")
    def direction_parameters(self):
        if self.mode == "polygonize" and self.bands is not None and len(self.bands) != 1:
            raise ValueError("Raster/vector conversion requires exactly one selected band")
        if self.mode == "polygonize":
            if self.geometry_source is not None or self.label_values is not None:
                raise ValueError("Geometry and label assignments apply only to rasterization")
            if self.all_touched or self.overlap != "error":
                raise ValueError("all_touched and overlap apply only to rasterization")
        else:
            if self.geometry_source is None:
                raise ValueError("Rasterization requires geometry_source and a target reference raster")
            if self.label_values is not None:
                identifiers = [entry.feature_id for entry in self.label_values]
                if len(set(identifiers)) != len(identifiers):
                    raise ValueError("Label assignment feature identifiers must be unique")
                if any(entry.value == self.background for entry in self.label_values):
                    raise ValueError("Foreground label assignments must differ from background")
                if self.data_kind == "instance" and len({entry.value for entry in self.label_values}) != len(self.label_values):
                    raise ValueError("Instance rasterization requires a distinct label value for every feature")
        return self


class LabelMapping(LabelAssignment):
    source_ids: list[str] = Field(default_factory=list)
    pixel_count: int = Field(ge=0, description="Valid pixels in this input feature's raster footprint")
    retained_pixel_count: int = Field(ge=0, description="Pixels owned by this feature after explicit input-order overwrite")


class RasterVectorResult(ContractModel):
    kind: Literal["raster_vector_conversion"] = "raster_vector_conversion"
    mode: Literal["polygonize", "rasterize"]
    source: RasterInfo
    frame: Frame
    vector_path: str | None = None
    raster: RasterInfo | None = None
    label_mappings: list[LabelMapping]
    background: int
    conflict_pixels: int = Field(default=0, ge=0)
    total_count: int = Field(ge=0)
    returned_count: int = Field(ge=0)
    preview_truncated: bool = False


class RasterVectorResponse(Envelope[RasterVectorResult]):
    tool_id: Literal["rasterio_convert_raster_vector"] = "rasterio_convert_raster_vector"
    tool_version: Literal["4.0.0"] = "4.0.0"


class StatisticsRequest(RasterRequest):
    quantiles: list[Annotated[float, Field(ge=0, le=1, strict=True)]] = Field(
        default_factory=lambda: [0.0, 0.25, 0.5, 0.75, 1.0], min_length=1, max_length=101)
    histogram_bins: StrictInt = Field(default=32, ge=1, le=4096)
    histogram_range: tuple[FiniteNumber, FiniteNumber] | None = None

    @model_validator(mode="after")
    def ordered_parameters(self):
        if self.quantiles != sorted(set(self.quantiles)):
            raise ValueError("quantiles must be distinct and sorted")
        if self.histogram_range is not None and self.histogram_range[0] >= self.histogram_range[1]:
            raise ValueError("Histogram lower bound must be smaller than upper bound")
        return self


class Histogram(ContractModel):
    edges: list[float]
    counts: list[int]
    below_range: int = Field(ge=0)
    above_range: int = Field(ge=0)


class BandStatistics(ContractModel):
    band: int = Field(gt=0)
    total_count: int = Field(ge=0)
    valid_count: int = Field(ge=0)
    valid_fraction: float = Field(ge=0, le=1)
    minimum: float | None = None
    maximum: float | None = None
    mean: float | None = None
    standard_deviation: float | None = None
    quantile_values: list[float] | None = None
    histogram: Histogram | None = None


class StatisticsResult(ContractModel):
    kind: Literal["valid_pixel_statistics"] = "valid_pixel_statistics"
    source: RasterInfo
    value_domain: Literal["stored_native_values"] = "stored_native_values"
    integer_exact_range: tuple[Literal[-9007199254740992], Literal[9007199254740992]] = (-(2**53), 2**53)
    quantiles: list[float]
    quantile_method: Literal["linear_exact"] = "linear_exact"
    standard_deviation_ddof: Literal[0] = 0
    bands: list[BandStatistics]
    total_count: int = Field(ge=0)
    returned_count: int = Field(ge=0)
    preview_truncated: bool = False


class StatisticsResponse(Envelope[StatisticsResult]):
    tool_id: Literal["numpy_summarize_valid_pixels"] = "numpy_summarize_valid_pixels"
    tool_version: Literal["4.0.0"] = "4.0.0"


class ThresholdRequest(RasterRequest):
    threshold: FiniteNumber
    comparison: Literal["ge", "gt", "le", "lt"] = "ge"
    opening_radius_px: StrictInt = Field(default=0, ge=0, le=64)
    closing_radius_px: StrictInt = Field(default=0, ge=0, le=64)
    fill_holes: StrictBool = False
    min_component_pixels: StrictInt = Field(default=0, ge=0)
    connectivity: Literal[4, 8] = 4

    @model_validator(mode="after")
    def single_band(self):
        if self.bands is not None and len(self.bands) != 1:
            raise ValueError("Thresholding requires exactly one selected band")
        return self


class ThresholdResult(ContractModel):
    kind: Literal["threshold_mask"] = "threshold_mask"
    source: RasterInfo
    before: RasterInfo
    after: RasterInfo
    threshold: float
    comparison: Literal["ge", "gt", "le", "lt"]
    value_domain: Literal["stored_native_values"] = "stored_native_values"
    foreground_before: int = Field(ge=0)
    foreground_after: int = Field(ge=0)
    valid_pixels: int = Field(ge=0)
    component_count_before: int = Field(ge=0)
    component_count_after: int = Field(ge=0)
    removed_small_components: int = Field(ge=0)
    operation_order: list[str]
    footprint: Literal["euclidean_disk_pixels"] = "euclidean_disk_pixels"


class ThresholdResponse(Envelope[ThresholdResult]):
    tool_id: Literal["scipy_process_threshold_mask"] = "scipy_process_threshold_mask"
    tool_version: Literal["4.0.0"] = "4.0.0"


def _memory_guard(request, required_bytes):
    if required_bytes > request.max_memory_mb * 1024**2:
        raise ToolFailure("RESOURCE_LIMIT", "Exact processing exceeds max_memory_mb; select a smaller window or increase the explicit memory budget.")


def _single_band(raster):
    if raster.data.shape[0] != 1:
        raise ValueError("Select exactly one raster band")
    return raster.data[0], raster.valid[0]


def _discrete_info(info, name):
    return info.model_copy(update={"count": 1, "bands": [1], "scales": [1.0], "offsets": [0.0],
                                   "band_names": [name], "units": [None], "nodata": [None]})


def _rasterization_transform(layer, info, assets):
    if layer.frame.space == "pixel":
        if assets.resolve_input(layer.frame.reference_path, must_exist=False) != assets.resolve_input(info.path, must_exist=False):
            raise ValueError("Pixel geometries must reference the target raster; transform coordinates explicitly first")
        return Affine.identity()
    if not info.crs or not info.affine:
        raise ValueError("Map geometries require a target raster with reliable affine georeferencing")
    if CRS.from_user_input(layer.frame.crs) != CRS.from_user_input(info.crs):
        raise ValueError("Rasterization requires the same CRS; reprojection is not supported")
    with open_raster(assets, layer.frame.reference_path) as reference:
        if not reference.rs_has_affine or reference.crs != CRS.from_user_input(layer.frame.crs):
            raise ValueError("Map frame CRS must match its actual reference raster")
    return Affine(*info.affine)


def convert_raster_vector(request, assets, run_id, cancel):
    with RunContext(request, assets, run_id, cancel, "rasterio_convert_raster_vector") as ctx:
        raster = read_raster(request, assets)
        data, valid = _single_band(raster) if request.mode == "polygonize" else (raster.data[0], raster.joint_valid)
        _memory_guard(request, raster.data.nbytes + raster.valid.nbytes + data.size * 32)
        ctx.check()
        frame = Frame(reference_path=raster.info.path)
        mappings = []
        vector_path = None
        output_raster = None
        conflicts = 0
        if request.mode == "polygonize":
            if data.dtype.kind not in "biu":
                raise ValueError("Polygonization accepts discrete integer rasters only; threshold continuous scores first")
            if np.any(valid) and (data[valid].min() < -(2**31) or data[valid].max() > 2**31 - 1):
                raise ValueError("Discrete labels must fit signed 32-bit integers without loss")
            selected = valid & (data != request.background)
            validity = ctx.write_raster("source_validity.tif", valid.astype("uint8")[None],
                                        np.ones_like(valid)[None], _discrete_info(raster.info, "source_validity"))
            raster.info.valid_mask = MaskRef(path=validity.path, reference_path=raster.info.path)
            features = []
            geometry_bytes = 0
            for index, (geometry, value) in enumerate(shapes(data.astype(np.int32), mask=selected,
                                                           connectivity=request.connectivity, transform=Affine.identity())):
                ctx.check()
                value = int(value)
                feature_id = f"label-{value}-component-{index + 1}"
                feature = Feature(feature_id=feature_id, geometry=Geometry.model_validate(geometry), source_ids=[str(value)])
                features.append(feature)
                # Exact polygon area in pixel space equals its count of unit pixels, including holes.
                shaped = feature.geometry.to_shapely()
                if not shaped.is_valid:
                    ctx.warnings.append("Connected pixel regions produced self-touching polygon geometry; inspect topology before operations requiring valid geometry.")
                geometry_bytes += int(shapely.get_num_coordinates(shaped)) * 160 + 1024
                _memory_guard(request, raster.data.nbytes + raster.valid.nbytes + data.size * 32 + geometry_bytes)
                pixel_count = int(round(shaped.area))
                mappings.append(LabelMapping(feature_id=feature_id, value=value, source_ids=feature.source_ids,
                                             pixel_count=pixel_count, retained_pixel_count=pixel_count))
            vector_path = ctx.write_json("geometry_layer.json", GeometryLayer(frame=frame, features=features).model_dump(mode="json"), "geometry_layer")
        else:
            layer = load_layer(request.geometry_source, assets)
            transform = _rasterization_transform(layer, raster.info, assets)
            frame = layer.frame
            feature_ids = {feature.feature_id for feature in layer.features}
            if request.label_values is not None:
                values = {entry.feature_id: entry.value for entry in request.label_values}
                if set(values) != feature_ids:
                    raise ValueError("label_values must assign every geometry feature exactly once")
            else:
                # Labels are stable within this layer's explicit feature order; identity is retained in the mapping.
                values = {}
                candidate = 1
                for feature in layer.features:
                    if candidate == request.background:
                        candidate += 1
                    values[feature.feature_id] = candidate
                    candidate += 1
            output = np.full(data.shape, request.background, dtype=np.int32)
            occupied = np.zeros(data.shape, dtype=bool)
            conflict_mask = np.zeros(data.shape, dtype=bool)
            ownership = np.zeros(data.shape, dtype="int32")
            for index, feature in enumerate(layer.features, 1):
                ctx.check()
                geometry = feature.geometry.to_shapely()
                if geometry.is_empty or not geometry.is_valid:
                    raise ValueError("Rasterization requires nonempty valid geometries; inspect or repair first")
                burned = rasterize([(feature.geometry.model_dump(exclude_none=True), 1)], out_shape=data.shape,
                                   transform=transform, all_touched=request.all_touched, dtype="uint8",
                                   skip_invalid=False).astype(bool) & valid
                conflict_mask |= occupied & burned
                if request.overlap == "error" and np.any(conflict_mask):
                    raise ValueError("Geometries overlap on valid target pixels; explicitly choose overlap='last' to apply input order")
                output[burned] = values[feature.feature_id]
                ownership[burned] = index
                occupied |= burned
                mappings.append(LabelMapping(feature_id=feature.feature_id, value=values[feature.feature_id],
                                             source_ids=feature.source_ids, pixel_count=int(np.count_nonzero(burned)),
                                             retained_pixel_count=0))
            retained_counts = np.bincount(ownership.ravel(), minlength=len(mappings) + 1)
            for index, item in enumerate(mappings, 1):
                item.retained_pixel_count = int(retained_counts[index])
            conflicts = int(np.count_nonzero(conflict_mask))
            output_raster = ctx.write_raster("labels.tif", output[None], valid[None], _discrete_info(raster.info, "discrete_label"))
        result = RasterVectorResult(mode=request.mode, source=raster.info, frame=frame, vector_path=vector_path,
                                    raster=output_raster, label_mappings=mappings, background=request.background,
                                    conflict_pixels=conflicts, total_count=len(mappings), returned_count=len(mappings))
        return ctx.finish(RasterVectorResponse(run_id=run_id, inputs=request.inputs, result=result), preview_field="label_mappings")


def _exact_histogram(values, bins, requested_range):
    """Finite bin edges without subtraction overflow for large signed values."""
    lower, upper = requested_range if requested_range is not None else (float(values.min()), float(values.max()))
    if lower == upper:
        if lower - 0.5 < lower < upper + 0.5:
            lower, upper = lower - 0.5, upper + 0.5
        elif lower > 0:
            lower = lower * 0.5
        else:
            upper = upper * 0.5
    edge_scale = max(abs(lower), abs(upper)) or 1.0
    edges = np.linspace(lower / edge_scale, upper / edge_scale, bins + 1) * edge_scale
    edges[0], edges[-1] = lower, upper
    if not np.isfinite(edges).all() or np.any(edges[1:] <= edges[:-1]):
        raise ValueError("Histogram range and bin count do not produce distinct finite bin edges")
    indices = np.searchsorted(edges, values, side="right") - 1
    indices[values == upper] = bins - 1
    included = (values >= lower) & (values <= upper)
    counts = np.bincount(indices[included], minlength=bins)
    return Histogram(edges=edges.tolist(), counts=counts.tolist(),
                     below_range=int(np.count_nonzero(values < lower)),
                     above_range=int(np.count_nonzero(values > upper)))


def summarize_valid_pixels(request, assets, run_id, cancel):
    with RunContext(request, assets, run_id, cancel, "numpy_summarize_valid_pixels") as ctx:
        raster = read_raster(request, assets)
        # The exact sorted quantile copy, float64 values, histogram and working arrays are accounted for.
        _memory_guard(request, raster.data.nbytes + raster.valid.nbytes + raster.data.shape[1] * raster.data.shape[2] * 48)
        statistics = []
        for index, (band, valid) in enumerate(zip(raster.data, raster.valid)):
            ctx.check()
            total = int(band.size)
            count = int(np.count_nonzero(valid))
            item = BandStatistics(band=raster.info.bands[index], total_count=total, valid_count=count,
                                  valid_fraction=count / total)
            if count:
                native_values = band[valid]
                if band.dtype.kind in "iu" and (int(native_values.min()) < -(2**53) or int(native_values.max()) > 2**53):
                    raise ValueError("Exact statistics require valid integer values within [-2**53, 2**53]; conversion outside this range would lose information")
                values = native_values.astype(np.float64)
                histogram = _exact_histogram(values, request.histogram_bins, request.histogram_range)
                minimum, maximum = float(np.min(values)), float(np.max(values))
                span = maximum - minimum
                if span == 0:
                    mean, standard_deviation = minimum, 0.0
                    quantile_values = [minimum] * len(request.quantiles)
                elif np.isfinite(span):
                    # Center before normalization: adjacent large integers retain their small differences.
                    normalized = (values - minimum) / span
                    mean = float(minimum + np.mean(normalized) * span)
                    standard_deviation = float(np.std(normalized, ddof=0) * span)
                    quantile_values = np.quantile(values, request.quantiles, method="linear").tolist()
                else:
                    # Opposite finite extrema can have an unrepresentable difference. Normalize first in this case.
                    scale = max(abs(minimum), abs(maximum))
                    normalized = values / scale
                    mean = float(np.mean(normalized) * scale)
                    standard_deviation = float(np.std(normalized, ddof=0) * scale)
                    quantile_values = (np.quantile(normalized, request.quantiles, method="linear") * scale).tolist()
                item = item.model_copy(update={"minimum": minimum, "maximum": maximum, "mean": mean,
                    "standard_deviation": standard_deviation, "quantile_values": quantile_values,
                    "histogram": histogram})
            statistics.append(item)
        result = StatisticsResult(source=raster.info, quantiles=request.quantiles, bands=statistics,
                                  total_count=len(statistics), returned_count=len(statistics))
        return ctx.finish(StatisticsResponse(run_id=run_id, inputs=request.inputs, result=result), preview_field="bands")


def _disk(radius):
    y, x = np.ogrid[-radius:radius + 1, -radius:radius + 1]
    return x*x + y*y <= radius*radius


def process_threshold_mask(request, assets, run_id, cancel):
    with RunContext(request, assets, run_id, cancel, "scipy_process_threshold_mask") as ctx:
        raster = read_raster(request, assets)
        data, valid = _single_band(raster)
        _memory_guard(request, raster.data.nbytes + raster.valid.nbytes + data.size * 32)
        compare = {"ge": np.greater_equal, "gt": np.greater, "le": np.less_equal, "lt": np.less}[request.comparison]
        before = compare(data, request.threshold) & valid
        after = before.copy()
        structure = ndimage.generate_binary_structure(2, 1 if request.connectivity == 4 else 2)
        _, components_before = ndimage.label(before, structure=structure)
        operations = ["threshold"]
        ctx.check()
        for radius, operation, label in [(request.opening_radius_px, ndimage.binary_opening, "opening"),
                                         (request.closing_radius_px, ndimage.binary_closing, "closing")]:
            if radius:
                after = operation(after, structure=_disk(radius), border_value=0) & valid
                operations.append(label)
                ctx.check()
        if request.fill_holes:
            # Invalid pixels are open to exterior, never treated as observed enclosed background.
            background = ~after
            seeds = ~valid
            seeds[0, :] |= background[0, :]
            seeds[-1, :] |= background[-1, :]
            seeds[:, 0] |= background[:, 0]
            seeds[:, -1] |= background[:, -1]
            exterior = ndimage.binary_propagation(seeds, structure=structure, mask=background)
            after = (~exterior) & valid
            operations.append("fill_holes")
            ctx.check()
        labels, component_count = ndimage.label(after, structure=structure)
        removed = 0
        if request.min_component_pixels:
            counts = np.bincount(labels.ravel())
            remove = counts < request.min_component_pixels
            remove[0] = False
            removed = int(np.count_nonzero(remove))
            after[remove[labels]] = False
            operations.append("remove_small_components")
            ctx.check()
        source_info = _discrete_info(raster.info, "foreground_mask")
        before_info = ctx.write_raster("threshold_before.tif", before.astype("uint8")[None], valid[None], source_info)
        after_info = ctx.write_raster("threshold_after.tif", after.astype("uint8")[None], valid[None], source_info)
        result = ThresholdResult(source=raster.info, before=before_info, after=after_info,
            threshold=request.threshold, comparison=request.comparison,
            foreground_before=int(np.count_nonzero(before)), foreground_after=int(np.count_nonzero(after)),
            valid_pixels=int(np.count_nonzero(valid)), component_count_before=int(components_before),
            component_count_after=int(component_count) - removed, removed_small_components=removed,
            operation_order=operations)
        return ctx.finish(ThresholdResponse(run_id=run_id, inputs=request.inputs, result=result))


OPERATIONS = [
    Operation("rasterio_convert_raster_vector", "Discrete raster/vector conversion",
              "Convert integer label rasters and explicitly framed geometries on one grid. Preserve holes, object identifiers and valid pixels. Overlap requires explicit input-order overwrite.",
              RasterVectorRequest, RasterVectorResponse, convert_raster_vector),
    Operation("numpy_summarize_valid_pixels", "Valid pixel statistics",
              "Compute exact native-value statistics, linear quantiles and a histogram per selected band using finite valid pixels. Valid integer values must fit [-2**53, 2**53] without float64 precision loss. All-invalid statistics are null; memory exhaustion is an explicit failure.",
              StatisticsRequest, StatisticsResponse, summarize_valid_pixels),
    Operation("scipy_process_threshold_mask", "Threshold and mask morphology",
              "Apply an explicit fixed threshold to one band, optional pixel-disk opening/closing, hole filling and small-component removal. Save before/after masks without expanding valid observation coverage.",
              ThresholdRequest, ThresholdResponse, process_threshold_mask),
]
