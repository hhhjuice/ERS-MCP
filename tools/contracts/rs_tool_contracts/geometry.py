"""Typed pixel geometry contracts without training-source or task-routing metadata."""

from typing import Literal

from pydantic import Field, StrictInt, field_validator, model_validator

from .models import ContractModel, Envelope, InferenceRequest, XY, validate_reference, validate_internal_reference, runtime_integer


class CheckpointComponent(ContractModel):
    role: str
    path: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    size_bytes: int = Field(gt=0)
    _path = field_validator("path")(validate_internal_reference)


class PublicModelInfo(ContractModel):
    model_id: str
    model_version: str
    checkpoints: list[CheckpointComponent] = Field(min_length=1)
    available: bool = True


class GeometryImage(ContractModel):
    path: str
    object_id: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    dtype: Literal["uint8"] = "uint8"
    rgb_bands: list[int] = Field(default_factory=lambda: [1, 2, 3])
    band_interpretation: str = "RGB in stored band order"
    source_crs: str | None = None
    source_crs_wkt: str | None = None
    affine: list[float] | None = None
    georeferenced: bool = False
    georeference_note: str = "Geometry is relative to this input's continuous pixel coordinates."
    nodata: float | None = None
    band_nodata: list[float | None] = Field(default_factory=lambda: [None, None, None])
    scales: list[float] = Field(default_factory=lambda: [1.0, 1.0, 1.0])
    offsets: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    valid_pixels: int = Field(ge=0)
    observation_status: Literal["observed", "unobservable"]
    result_count: int = Field(default=0, ge=0)
    _path = field_validator("path")(validate_reference)

    @model_validator(mode="after")
    def observation(self):
        if self.valid_pixels > self.width * self.height:
            raise ValueError("valid_pixels exceeds the image area")
        if self.observation_status == "unobservable" and (self.valid_pixels or self.result_count):
            raise ValueError("Unobservable inputs have no valid pixels or predictions")
        if self.observation_status == "observed" and not self.valid_pixels:
            raise ValueError("Observed inputs require valid pixels")
        return self


class PolygonQuality(ContractModel):
    closed: bool
    self_intersects: bool
    touches_boundary: bool
    degenerate: bool = False
    occlusion: Literal["unknown"] = "unknown"


class PolygonInstance(ContractModel):
    instance_id: str
    input_index: int = Field(ge=0)
    object_id: str
    path: str
    polygon_pixels: list[XY] = Field(min_length=3, description="Closed native candidate ring; consult quality flags before treating it as a valid polygon")
    quality_flags: PolygonQuality
    _path = field_validator("path")(validate_reference)

    @model_validator(mode="after")
    def closed_ring(self):
        if self.polygon_pixels[0] != self.polygon_pixels[-1]:
            raise ValueError("Polygon rings must be explicitly closed")
        return self


class RoofLine(ContractModel):
    line_id: str
    input_index: int = Field(ge=0)
    object_id: str
    path: str
    endpoints_pixels: tuple[XY, XY]
    score: float = Field(ge=0, le=1)
    _path = field_validator("path")(validate_reference)


class GeometryResult(ContractModel):
    coordinate_convention: Literal["continuous_pixel_xy_top_left_corner"] = "continuous_pixel_xy_top_left_corner"
    coordinate_unit: Literal["pixel"] = "pixel"
    images: list[GeometryImage] = Field(min_length=1)
    total_count: int = Field(ge=0)
    returned_count: int = Field(ge=0)
    preview_truncated: bool = False

    @model_validator(mode="after")
    def counts(self):
        if self.total_count != sum(image.result_count for image in self.images):
            raise ValueError("Image counts must sum to total_count")
        rows = getattr(self, "instances", getattr(self, "lines", []))
        if self.returned_count != len(rows) or self.returned_count > self.total_count:
            raise ValueError("Returned geometry counts are inconsistent")
        if self.preview_truncated != (self.returned_count < self.total_count):
            raise ValueError("preview_truncated must describe the returned geometry")
        for row in rows:
            if row.input_index >= len(self.images):
                raise ValueError("Geometry references an unknown input")
            image = self.images[row.input_index]
            if row.path != image.path or row.object_id != image.object_id:
                raise ValueError("Geometry and image references disagree")
        return self


class BuildingPolygonResult(GeometryResult):
    kind: Literal["building_polygons"] = "building_polygons"
    confidence_type: Literal["unavailable"] = "unavailable"
    preprocessing_version: Literal["rgb320-single-image-v1"] = "rgb320-single-image-v1"
    instances: list[PolygonInstance]


class RoofStructureResult(GeometryResult):
    kind: Literal["roof_structure"] = "roof_structure"
    confidence_type: Literal["uncalibrated_sigmoid"] = "uncalibrated_sigmoid"
    preprocessing_version: Literal["rgb512-native-v1"] = "rgb512-native-v1"
    lines: list[RoofLine]


class BuildingPolygonRequest(InferenceRequest):
    pass


class RoofStructureRequest(InferenceRequest):
    @property
    def batch_size(self):
        value = runtime_integer("RS_TOOL_BATCH_SIZE", 4)
        if not value:
            raise ValueError("RS_TOOL_BATCH_SIZE must be positive")
        return value


class BuildingPolygonResponse(Envelope[BuildingPolygonResult]):
    tool_id: Literal["polyworld_extract_building_polygons"] = "polyworld_extract_building_polygons"


class RoofStructureResponse(Envelope[RoofStructureResult]):
    tool_id: Literal["roofmapnet_extract_roof_structure"] = "roofmapnet_extract_roof_structure"
