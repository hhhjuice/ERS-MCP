"""Deterministic geometry operations in declared pixel or affine map frames.

These layers deliberately are not GeoJSON FeatureCollections: pixel coordinates and
projected coordinates carry their explicit reference frame throughout the pipeline.
"""
from typing import Annotated, Literal

from affine import Affine, TransformNotInvertibleError
from pydantic import Field, StrictBool, StrictInt, model_validator
from rasterio.crs import CRS
from shapely import make_valid
from shapely.affinity import affine_transform
from shapely.validation import explain_validity

from rs_tool_contracts.models import ContractModel, Envelope
from rs_tool_contracts.protocol import Operation

from .common import RunContext, load_layer, open_raster
from .contracts import BasicRequest, Feature, Frame, Geometry, GeometryLayer, GeometrySource


Number = Annotated[float, Field(strict=True)]
Matrix = tuple[Number, Number, Number, Number, Number, Number]


class TransformRequest(BasicRequest):
    source: GeometrySource
    target_frame: Frame
    transforms: list[Matrix] = Field(default_factory=list, max_length=64,
        description="Affine [a,b,c,d,e,f] matrices, applied in list order: x'=a*x+b*y+c; y'=d*x+e*y+f. Empty requests a trustworthy frame-derived mapping.")
    inverse: StrictBool = Field(default=False, description="Invert the complete composed mapping; source and target frame declarations must describe the actual input and output.")
    source_coordinates: Literal["pixel_edge", "pixel_index_center"] = "pixel_edge"

    @model_validator(mode="after")
    def explicit_inverse(self):
        if self.inverse and not self.transforms:
            raise ValueError("inverse requires explicit transforms; automatic mappings follow source to target")
        return self


class GeometryResult(ContractModel):
    frame: Frame
    layer_path: str
    total_count: int
    returned_count: int
    preview_truncated: bool = False
    features: list[Feature]


class TransformResult(GeometryResult):
    transform: list[float] = Field(min_length=6, max_length=6)
    inverse_transform: list[float] | None = None
    source_frame: Frame
    source_coordinates: Literal["pixel_edge", "pixel_index_center"]
    target_coordinates: Literal["pixel_edge"] = "pixel_edge"


class TransformResponse(Envelope[TransformResult]):
    tool_id: Literal["affine_transform_coordinates"] = "affine_transform_coordinates"
    tool_version: Literal["4.0.0"] = "4.0.0"


class MeasureRequest(BasicRequest):
    source: GeometrySource
    other: GeometrySource | None = Field(default=None, description="Optional same-frame layer for every pair's shortest distance.")


class Distance(ContractModel):
    other_id: str
    distance: float | None


class Measurement(ContractModel):
    feature_id: str
    source_ids: list[str]
    geometry_type: str
    empty: bool
    area: float
    perimeter: float
    length: float
    distances: list[Distance] = Field(default_factory=list)


class MeasureResult(ContractModel):
    frame: Frame
    length_unit: str
    area_unit: str
    measurements_path: str
    total_count: int
    returned_count: int
    preview_truncated: bool = False
    measurements: list[Measurement]


class MeasureResponse(Envelope[MeasureResult]):
    tool_id: Literal["shapely_measure_geometries"] = "shapely_measure_geometries"
    tool_version: Literal["4.0.0"] = "4.0.0"


class RelationsRequest(BasicRequest):
    source: GeometrySource
    operation: Literal["buffer", "intersection", "intersects", "contains", "covers"]
    other: GeometrySource | None = None
    distance: Number | None = Field(default=None, description="Buffer distance in the frame's actual units; negative values are allowed.")
    quadrant_segments: StrictInt = Field(default=16, ge=1, le=256)

    @model_validator(mode="after")
    def operation_parameters(self):
        if self.operation == "buffer":
            if self.distance is None or self.other is not None:
                raise ValueError("buffer requires distance and does not accept other")
        elif self.other is None or self.distance is not None:
            raise ValueError("Binary relations require other and do not accept distance")
        return self


class Relation(ContractModel):
    feature_id: str
    source_id: str
    other_id: str | None = None
    value: bool | None = None
    geometry: Geometry | None = None
    source_ids: list[str]


class RelationsResult(ContractModel):
    frame: Frame
    operation: str
    distance_unit: str | None = None
    relations_path: str
    layer_path: str | None = None
    total_count: int
    returned_count: int
    preview_truncated: bool = False
    relations: list[Relation]


class RelationsResponse(Envelope[RelationsResult]):
    tool_id: Literal["shapely_analyze_spatial_relations"] = "shapely_analyze_spatial_relations"
    tool_version: Literal["4.0.0"] = "4.0.0"


class TopologyRequest(BasicRequest):
    source: GeometrySource
    repair: StrictBool = False


class TopologyReport(ContractModel):
    feature_id: str
    source_ids: list[str]
    original_geometry: Geometry
    original_valid: bool
    validity_reason: str
    original_empty: bool
    original_dimension: int
    original_parts: int
    original_area: float
    repaired_geometry: Geometry | None = None
    repaired_valid: bool | None = None
    repaired_empty: bool | None = None
    repaired_dimension: int | None = None
    repaired_parts: int | None = None
    repaired_area: float | None = None
    area_change: float | None = None
    split: bool | None = None
    lowered_dimension: bool | None = None
    lower_dimensional_parts: int | None = None


class TopologyResult(ContractModel):
    frame: Frame
    repair_requested: bool
    reports_path: str
    original_layer_path: str
    layer_path: str
    total_count: int
    returned_count: int
    preview_truncated: bool = False
    reports: list[TopologyReport]


class TopologyResponse(Envelope[TopologyResult]):
    tool_id: Literal["shapely_validate_repair_geometries"] = "shapely_validate_repair_geometries"
    tool_version: Literal["4.0.0"] = "4.0.0"


def _raster_frame(frame, assets):
    """Validate every reference, and demand real, invertible affine georeferencing for map frames."""
    with open_raster(assets, frame.reference_path) as dataset:
        transform = dataset.transform
        crs = dataset.crs if dataset.rs_has_affine else None
        gcps, _ = dataset.gcps
        if frame.space == "map":
            if dataset.rpcs is not None or gcps:
                raise ValueError("RPC/GCP map coordinates are outside the affine-only contract")
            if crs is None or not crs == CRS.from_user_input(frame.crs):
                raise ValueError("Map frame CRS must match the reference raster's actual CRS")
            try:
                ~transform
            except TransformNotInvertibleError as error:
                raise ValueError("Reference raster has a non-invertible affine transform") from error
        return transform, crs, bool(gcps or dataset.rpcs is not None)


def _compatible(left, right, assets):
    _raster_frame(left, assets)
    _raster_frame(right, assets)
    if left.space != right.space:
        raise ValueError("Geometry layers must use the same coordinate space; transform explicitly first")
    if left.space == "pixel":
        if assets.resolve_input(left.reference_path, must_exist=False) != assets.resolve_input(right.reference_path, must_exist=False):
            raise ValueError("Pixel geometry layers must reference the same image; equal shapes do not establish a shared grid")
    elif CRS.from_user_input(left.crs) != CRS.from_user_input(right.crs):
        raise ValueError("Cross-CRS geometry operations are not supported")


def _units(frame, assets):
    _, crs, _ = _raster_frame(frame, assets)
    if frame.space == "pixel":
        return "px", "px²"
    if not crs.is_projected:
        raise ValueError("Metric geometry measurement and buffering require a projected CRS, not angular/geographic coordinates")
    unit = crs.linear_units
    if not unit or unit.lower() == "unknown":
        raise ValueError("Projected CRS must have a known linear unit")
    return unit, f"{unit}²"


def _geometries(layer):
    return [(feature, feature.geometry.to_shapely()) for feature in layer.features]


def _require_valid(geometries):
    for feature, geometry in geometries:
        if not geometry.is_valid:
            raise ValueError(f"Invalid geometry {feature.feature_id!r}: {explain_validity(geometry)}; inspect or explicitly repair it first")


def _pair_budget(left, right, request):
    # Responses preserve every requested pair; never silently sample or truncate full artifacts.
    if len(left) * len(right) > min(100_000, request.max_memory_mb * 1024):
        raise ValueError("Pairwise geometry result exceeds the resource limit; select smaller object sets")


def _compose(request, layer, assets):
    source_transform, source_crs, source_rpc = _raster_frame(layer.frame, assets)
    target_transform, target_crs, target_rpc = _raster_frame(request.target_frame, assets)
    if source_crs is not None and target_crs is not None and source_crs != target_crs:
        raise ValueError("Cross-CRS transformations are not supported, including explicit pixel-frame mappings")
    if layer.frame.space == "map" and request.source_coordinates != "pixel_edge":
        raise ValueError("Index-center conversion is only defined for pixel coordinates")
    if layer.frame.space == "map" or request.target_frame.space == "map":
        if source_rpc or target_rpc:
            raise ValueError("RPC/GCP transformations are outside the affine-only contract")
        if source_crs is None or target_crs is None or source_crs != target_crs:
            raise ValueError("Map transformations require trustworthy affine rasters with the same CRS")
    transform = Affine.identity()
    if request.transforms:
        for coefficients in request.transforms:
            transform = Affine(*coefficients) * transform
        if request.inverse:
            try:
                transform = ~transform
            except TransformNotInvertibleError as error:
                raise ValueError("Cannot invert a singular composed transformation") from error
    elif layer.frame.space == request.target_frame.space == "pixel":
        if assets.resolve_input(layer.frame.reference_path, must_exist=False) != assets.resolve_input(request.target_frame.reference_path, must_exist=False):
            raise ValueError("Different pixel references require explicit crop/resize transformations")
    else:
        if layer.frame.space == "pixel":
            transform = source_transform * transform
        if request.target_frame.space == "pixel":
            try:
                transform = ~target_transform * transform
            except TransformNotInvertibleError as error:
                raise ValueError("Cannot invert target raster transform") from error
    if request.source_coordinates == "pixel_index_center":
        transform = transform * Affine.translation(0.5, 0.5)
    return transform


def transform_handler(request, assets, run_id, cancel):
    with RunContext(request, assets, run_id, cancel, "affine_transform_coordinates") as ctx:
        layer = load_layer(request.source, assets)
        transform = _compose(request, layer, assets)
        features = []
        for feature, geometry in _geometries(layer):
            ctx.check()
            transformed = affine_transform(geometry, [transform.a, transform.b, transform.d, transform.e, transform.c, transform.f])
            features.append(Feature(feature_id=feature.feature_id, geometry=Geometry.from_shapely(transformed), source_ids=feature.source_ids))
        output = GeometryLayer(frame=request.target_frame, features=features)
        layer_path = ctx.write_json("layer.json", output.model_dump(mode="json"), "geometry_layer")
        try:
            inverse_transform = list((~transform)[:6])
        except TransformNotInvertibleError:
            inverse_transform = None
        result = TransformResult(frame=output.frame, layer_path=layer_path, total_count=len(features), returned_count=len(features),
            features=features, transform=list(transform[:6]), inverse_transform=inverse_transform,
            source_frame=layer.frame, source_coordinates=request.source_coordinates)
        return ctx.finish(TransformResponse(run_id=run_id, result=result), preview_field="features")


def _parts(geometry):
    if geometry.is_empty:
        return []
    if hasattr(geometry, "geoms"):
        return [part for child in geometry.geoms for part in _parts(child)]
    return [geometry]


def _dimension(geometry):
    if geometry.is_empty:
        return -1
    if hasattr(geometry, "geoms"):
        return max((_dimension(part) for part in geometry.geoms), default=-1)
    return {"Point": 0, "LineString": 1, "LinearRing": 1, "Polygon": 2}[geometry.geom_type]


def measure_handler(request, assets, run_id, cancel):
    with RunContext(request, assets, run_id, cancel, "shapely_measure_geometries") as ctx:
        layer = load_layer(request.source, assets)
        length_unit, area_unit = _units(layer.frame, assets)
        geometries = _geometries(layer)
        _require_valid(geometries)
        others = []
        if request.other is not None:
            other = load_layer(request.other, assets)
            _compatible(layer.frame, other.frame, assets)
            others = _geometries(other)
            _require_valid(others)
            _pair_budget(geometries, others, request)
        measurements = []
        for feature, geometry in geometries:
            ctx.check()
            parts = _parts(geometry)
            measurements.append(Measurement(feature_id=feature.feature_id, source_ids=feature.source_ids,
                geometry_type=geometry.geom_type, empty=geometry.is_empty, area=geometry.area,
                perimeter=sum(part.length for part in parts if _dimension(part) == 2),
                length=sum(part.length for part in parts if _dimension(part) == 1),
                distances=[Distance(other_id=other_feature.feature_id,
                    distance=None if geometry.is_empty or other_geometry.is_empty else geometry.distance(other_geometry))
                    for other_feature, other_geometry in others]))
        measurements_path = ctx.write_json("measurements.json", {"frame": layer.frame.model_dump(mode="json"),
            "length_unit": length_unit, "area_unit": area_unit, "measurements": [item.model_dump(mode="json") for item in measurements]}, "measurements")
        result = MeasureResult(frame=layer.frame, length_unit=length_unit, area_unit=area_unit, measurements_path=measurements_path,
            total_count=len(measurements), returned_count=len(measurements), measurements=measurements)
        return ctx.finish(MeasureResponse(run_id=run_id, result=result), preview_field="measurements")


def relations_handler(request, assets, run_id, cancel):
    with RunContext(request, assets, run_id, cancel, "shapely_analyze_spatial_relations") as ctx:
        layer = load_layer(request.source, assets)
        _raster_frame(layer.frame, assets)
        geometries = _geometries(layer)
        _require_valid(geometries)
        distance_unit = None
        others = []
        if request.operation == "buffer":
            distance_unit, _ = _units(layer.frame, assets)
        else:
            other = load_layer(request.other, assets)
            _compatible(layer.frame, other.frame, assets)
            others = _geometries(other)
            _require_valid(others)
            _pair_budget(geometries, others, request)
        relations, output_features = [], []
        for feature, geometry in geometries:
            ctx.check()
            if request.operation == "buffer":
                output_geometry = Geometry.from_shapely(geometry.buffer(request.distance, quad_segs=request.quadrant_segments))
                provenance = list(dict.fromkeys([feature.feature_id, *feature.source_ids]))
                relations.append(Relation(feature_id=feature.feature_id, source_id=feature.feature_id,
                    geometry=output_geometry, source_ids=provenance))
                output_features.append(Feature(feature_id=feature.feature_id, geometry=output_geometry, source_ids=provenance))
            else:
                for other_feature, other_geometry in others:
                    ctx.check()
                    pair_id = f"pair-{len(relations) + 1}"
                    provenance = list(dict.fromkeys([feature.feature_id, *feature.source_ids, other_feature.feature_id, *other_feature.source_ids]))
                    value, output_geometry = None, None
                    if request.operation == "intersection":
                        output_geometry = Geometry.from_shapely(geometry.intersection(other_geometry))
                        output_features.append(Feature(feature_id=pair_id, geometry=output_geometry, source_ids=provenance))
                    else:
                        value = bool(getattr(geometry, request.operation)(other_geometry))
                    relations.append(Relation(feature_id=pair_id, source_id=feature.feature_id, other_id=other_feature.feature_id,
                        value=value, geometry=output_geometry, source_ids=provenance))
        layer_path = None
        if request.operation in {"buffer", "intersection"}:
            output = GeometryLayer(frame=layer.frame, features=output_features)
            layer_path = ctx.write_json("layer.json", output.model_dump(mode="json"), "geometry_layer")
        relations_path = ctx.write_json("relations.json", {"frame": layer.frame.model_dump(mode="json"), "operation": request.operation,
            "distance_unit": distance_unit, "relations": [item.model_dump(mode="json") for item in relations]}, "relations")
        result = RelationsResult(frame=layer.frame, operation=request.operation, distance_unit=distance_unit,
            relations_path=relations_path, layer_path=layer_path, total_count=len(relations), returned_count=len(relations), relations=relations)
        return ctx.finish(RelationsResponse(run_id=run_id, result=result), preview_field="relations")


def topology_handler(request, assets, run_id, cancel):
    with RunContext(request, assets, run_id, cancel, "shapely_validate_repair_geometries") as ctx:
        layer = load_layer(request.source, assets)
        _raster_frame(layer.frame, assets)
        original_path = ctx.write_json("original_layer.json", layer.model_dump(mode="json"), "original_geometry_layer")
        reports, features = [], []
        for feature, geometry in _geometries(layer):
            ctx.check()
            dimension = _dimension(geometry)
            report = TopologyReport(feature_id=feature.feature_id, source_ids=feature.source_ids, original_geometry=feature.geometry,
                original_valid=bool(geometry.is_valid), validity_reason=explain_validity(geometry),
                original_empty=bool(geometry.is_empty), original_dimension=dimension, original_parts=len(_parts(geometry)), original_area=geometry.area)
            if request.repair:
                repaired = make_valid(geometry)
                parts = _parts(repaired)
                repaired_model = Geometry.from_shapely(repaired)
                report.repaired_geometry = repaired_model
                report.repaired_valid = bool(repaired.is_valid)
                report.repaired_empty = bool(repaired.is_empty)
                report.repaired_dimension = _dimension(repaired)
                report.repaired_parts = len(parts)
                report.repaired_area = repaired.area
                report.area_change = repaired.area - geometry.area
                report.split = len(parts) > report.original_parts
                report.lower_dimensional_parts = sum(_dimension(part) < dimension for part in parts)
                report.lowered_dimension = report.repaired_dimension < dimension or bool(report.lower_dimensional_parts)
                features.append(Feature(feature_id=feature.feature_id, geometry=repaired_model, source_ids=feature.source_ids))
            reports.append(report)
        layer_path = original_path
        if request.repair:
            output = GeometryLayer(frame=layer.frame, features=features)
            layer_path = ctx.write_json("layer.json", output.model_dump(mode="json"), "geometry_layer")
        reports_path = ctx.write_json("topology.json", {"frame": layer.frame.model_dump(mode="json"),
            "repair_requested": request.repair, "reports": [report.model_dump(mode="json") for report in reports]}, "topology")
        result = TopologyResult(frame=layer.frame, repair_requested=request.repair, reports_path=reports_path,
            original_layer_path=original_path, layer_path=layer_path, total_count=len(reports), returned_count=len(reports), reports=reports)
        return ctx.finish(TopologyResponse(run_id=run_id, result=result), preview_field="reports")


OPERATIONS = (
    Operation("affine_transform_coordinates", "Affine 坐标变换",
        "Transform declared pixel/map geometry using composed six-coefficient affine matrices or trustworthy same-CRS raster georeferencing. Pixel geometry uses continuous top-left corner coordinates; index-center conversion must be explicit. RPC/GCP and cross-CRS transforms are rejected. Complete geometry layers and inverse mappings are artifacts.",
        TransformRequest, TransformResponse, transform_handler),
    Operation("shapely_measure_geometries", "Shapely 几何量测",
        "Measure area, polygon perimeter, line length and optional pairwise shortest distance. Pixel units are px/px²; projected coordinates retain their real CRS units. Geographic/angular metric measurements and invalid geometries are rejected. Empty-geometry distances are null. Full measurements are artifacts.",
        MeasureRequest, MeasureResponse, measure_handler),
    Operation("shapely_analyze_spatial_relations", "Shapely 空间关系",
        "Compute explicit buffer, intersection, intersects, contains or covers operations in a shared declared frame. Buffer distances use pixel or projected CRS units; cross-CRS and angular buffering are rejected. Object pairs and source identifiers are preserved, with no semantic ownership inference.",
        RelationsRequest, RelationsResponse, relations_handler),
    Operation("shapely_validate_repair_geometries", "Shapely 拓扑检查与修复",
        "Check geometry topology by default. Explicit repair preserves original geometries and all repaired components, including lower-dimensional remnants. Reports validity, splitting, dimension loss, empty results and area changes. Invalid input topology is evidence, never silently removed.",
        TopologyRequest, TopologyResponse, topology_handler),
)
