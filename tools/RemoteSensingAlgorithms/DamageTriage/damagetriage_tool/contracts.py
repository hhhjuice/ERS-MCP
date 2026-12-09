"""Versioned Damage-TriageFormer building-damage contracts."""
from typing import Literal

from pydantic import Field, StrictFloat, field_validator, model_validator
from rs_tool_contracts.models import AssetInput, ClassScore, ContractModel, Envelope, InferenceRequest, validate_input_path


class BuildingDamageRequest(InferenceRequest):
    """Submit one post-event RGB raster and one building-footprint layer."""

    inputs: list[AssetInput] = Field(min_length=1, max_length=1)
    footprints: AssetInput


class DamageImage(ContractModel):
    path: str
    object_id: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    band_count: Literal[3] = 3
    stored_dtypes: list[str] = Field(min_length=3, max_length=3)
    source_crs: str | None
    source_crs_wkt: str | None
    affine: list[float] | None = Field(min_length=6, max_length=6)
    valid_pixels: int = Field(gt=0)
    observation_status: Literal["observed"] = "observed"
    _path = field_validator("path")(validate_input_path)


class FootprintLayer(ContractModel):
    path: str
    total_features: int = Field(ge=0)
    feature_crs: str | None
    supported_geometry_count: int = Field(ge=0)
    _path = field_validator("path")(validate_input_path)


class PixelFrame(ContractModel):
    """Explicit native-image binding from BasicOperations GeometryLayer/1.0."""

    reference_path: str
    space: Literal["pixel"]
    crs: None
    convention: Literal["continuous_pixel_xy_top_left_corner"]
    _reference_path = field_validator("reference_path")(validate_input_path)


Coordinates = list[StrictFloat] | list[list[StrictFloat]] | list[list[list[StrictFloat]]] | list[list[list[list[StrictFloat]]]]


class PixelGeometry(ContractModel):
    type: Literal["Point", "MultiPoint", "LineString", "MultiLineString", "Polygon", "MultiPolygon", "GeometryCollection"]
    coordinates: Coordinates | None = None
    geometries: list["PixelGeometry"] | None = None

    @model_validator(mode="after")
    def geometry_structure(self):
        from shapely.errors import GEOSException
        from shapely.geometry import shape
        if self.type == "GeometryCollection":
            if self.coordinates is not None or self.geometries is None:
                raise ValueError("GeometryCollection requires geometries, not coordinates")
        elif self.coordinates is None or self.geometries is not None:
            raise ValueError("Geometry requires coordinates, not geometries")
        if self.type != "GeometryCollection" and self.coordinates:
            depth = {"Point": 0, "MultiPoint": 1, "LineString": 1,
                     "MultiLineString": 2, "Polygon": 2, "MultiPolygon": 3}[self.type]

            def positions(value, remaining):
                if remaining == 0:
                    if len(value) != 2 or any(isinstance(item, list) for item in value):
                        raise ValueError("Geometry positions must contain exactly two coordinates")
                else:
                    for item in value:
                        if not isinstance(item, list):
                            raise ValueError("Invalid footprint geometry coordinate nesting")
                        positions(item, remaining - 1)

            positions(self.coordinates, depth)
        try:
            geometry = shape(self.model_dump(exclude_none=True))
        except (ValueError, TypeError, IndexError, GEOSException) as error:
            raise ValueError("Invalid footprint geometry coordinate structure") from error
        if geometry.has_z or not geometry.is_valid:
            raise ValueError("Footprint geometry must be valid and two-dimensional")
        # Shapely silently closes rings; malformed input must be repaired explicitly upstream.
        polygons = ([self.coordinates] if self.type == "Polygon" else
                    self.coordinates if self.type == "MultiPolygon" else [])
        for polygon in polygons:
            for ring in polygon:
                if len(ring) < 4 or ring[0] != ring[-1]:
                    raise ValueError("Polygon rings must be closed and contain at least four positions")
        return self


class PixelFeature(ContractModel):
    feature_id: str = Field(min_length=1)
    geometry: PixelGeometry
    source_ids: list[str] = Field(default_factory=list)


class PixelFootprintLayer(ContractModel):
    schema_version: Literal["1.0"]
    frame: PixelFrame
    features: list[PixelFeature] = Field(min_length=1)

    @model_validator(mode="after")
    def unique_ids(self):
        if len({feature.feature_id for feature in self.features}) != len(self.features):
            raise ValueError("Feature identifiers must be unique within a layer")
        return self


class BuildingPrediction(ContractModel):
    footprint_id: str
    input_index: Literal[0] = 0
    status: Literal["scored", "skipped"]
    geometry_bbox_pixels: tuple[int, int, int, int] | None = None
    area_pixels: float | None = Field(default=None, ge=0)
    label_index: int | None = Field(default=None, ge=0, le=4)
    label_name: str | None = None
    confidence: float | None = Field(default=None, ge=0, le=1)
    p_damaged: float | None = Field(default=None, ge=0, le=1)
    class_scores: list[ClassScore] = Field(default_factory=list)
    skip_reason: str | None = None

    @model_validator(mode="after")
    def status_consistency(self):
        if self.status == "scored":
            if (self.geometry_bbox_pixels is None or self.label_index is None or self.label_name is None or
                    self.confidence is None or self.p_damaged is None or self.skip_reason is not None):
                raise ValueError("Scored footprints require geometry, label, confidence and p_damaged")
            if len(self.class_scores) != 5:
                raise ValueError("Scored footprints require five class probabilities")
            if self.class_scores[self.label_index].class_name != self.label_name:
                raise ValueError("Top label and class scores disagree")
            if self.confidence != self.class_scores[self.label_index].confidence:
                raise ValueError("Confidence and top score disagree")
            if abs(sum(score.confidence for score in self.class_scores) - 1.0) > 1e-5:
                raise ValueError("Class probabilities do not sum to one")
        elif not self.skip_reason:
            raise ValueError("Skipped footprints require a reason")
        return self


class BuildingDamageResult(ContractModel):
    kind: Literal["building_damage_classifications"] = "building_damage_classifications"
    label_set_id: Literal["damage-triage-typology-5-v1"] = "damage-triage-typology-5-v1"
    closed_set: Literal[True] = True
    confidence_type: Literal["uncalibrated_softmax"] = "uncalibrated_softmax"
    coordinate_space: Literal["pixel", "map"]
    reference_path: str
    image: DamageImage
    footprints: FootprintLayer
    buildings: list[BuildingPrediction]
    scored_count: int = Field(ge=0)
    skipped_count: int = Field(ge=0)
    total_count: int = Field(gt=0)
    returned_count: int = Field(ge=0)
    preview_truncated: bool = False
    _reference_path = field_validator("reference_path")(validate_input_path)

    @model_validator(mode="after")
    def consistent_buildings(self):
        if self.total_count != len(self.buildings):
            raise ValueError("Building count and total_count disagree")
        scored = sum(row.status == "scored" for row in self.buildings)
        skipped = sum(row.status == "skipped" for row in self.buildings)
        if self.scored_count != scored or self.skipped_count != skipped:
            raise ValueError("Scored/skipped counts disagree")
        if self.returned_count > self.total_count or self.preview_truncated != (self.returned_count < self.total_count):
            raise ValueError("Preview counts disagree")
        return self


class BuildingDamageResponse(Envelope[BuildingDamageResult]):
    tool_id: Literal["damagetriage_classify_buildings"] = "damagetriage_classify_buildings"
    tool_version: Literal["1.1.0"] = "1.1.0"
