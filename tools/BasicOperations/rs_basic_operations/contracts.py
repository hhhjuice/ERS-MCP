"""Strict, source-independent contracts for deterministic raster and geometry tools."""
from typing import Annotated, Literal

from pydantic import Field, StrictFloat, StrictInt, field_validator, model_validator
from rs_tool_contracts.models import (AssetInput, ContractModel, ExecutionRequest,
                                      runtime_integer, validate_input_path, validate_reference)


class BasicRequest(ExecutionRequest):
    @property
    def device(self):
        # Deterministic raster/geometry operations run on CPU independently of model deployment.
        return "cpu"

    @property
    def max_memory_mb(self):
        value = runtime_integer("RS_TOOL_MAX_MEMORY_MB", 256, 4096)
        if not value:
            raise ValueError("RS_TOOL_MAX_MEMORY_MB must be positive")
        return value


class MaskRef(ContractModel):
    path: str
    key: str | None = None
    reference_path: str | None = None
    _path = field_validator("path")(validate_input_path)

    @field_validator("reference_path")
    @classmethod
    def reference(cls, value):
        return validate_input_path(value) if value is not None else None


class RasterRequest(BasicRequest):
    inputs: list[AssetInput] = Field(min_length=1, max_length=1)
    bands: list[StrictInt] | None = Field(default=None, min_length=1)
    mask: MaskRef | None = None

    @field_validator("bands")
    @classmethod
    def band_indices(cls, value):
        if value is not None and (min(value) < 1 or len(value) != len(set(value))):
            raise ValueError("Band indices must be distinct positive 1-based integers")
        return value


class Frame(ContractModel):
    reference_path: str
    space: Literal["pixel", "map"] = "pixel"
    crs: str | None = None
    convention: Literal["continuous_pixel_xy_top_left_corner", "map_xy"] = "continuous_pixel_xy_top_left_corner"
    _path = field_validator("reference_path")(validate_input_path)

    @model_validator(mode="after")
    def coordinate_space(self):
        if self.space == "map":
            if not self.crs:
                raise ValueError("Map coordinates require an explicit CRS")
            self.convention = "map_xy"
        elif self.crs is not None or self.convention != "continuous_pixel_xy_top_left_corner":
            raise ValueError("Pixel coordinates use the continuous corner convention and no map CRS")
        return self


Coordinates = list[StrictFloat] | list[list[StrictFloat]] | list[list[list[StrictFloat]]] | list[list[list[list[StrictFloat]]]]


class Geometry(ContractModel):
    type: Literal["Point", "MultiPoint", "LineString", "MultiLineString", "Polygon", "MultiPolygon", "GeometryCollection"]
    coordinates: Coordinates | None = None
    geometries: list["Geometry"] | None = None

    @model_validator(mode="after")
    def structure(self):
        from shapely.geometry import shape
        if self.type == "GeometryCollection":
            if self.coordinates is not None or self.geometries is None:
                raise ValueError("GeometryCollection requires geometries, not coordinates")
        elif self.coordinates is None or self.geometries is not None:
            raise ValueError("Geometry requires coordinates, not geometries")
        try:
            geom = shape(self.model_dump(exclude_none=True))
        except (ValueError, TypeError, IndexError) as error:
            raise ValueError("Invalid geometry coordinate structure") from error
        if geom.has_z:
            raise ValueError("Only two-dimensional geometry is supported")
        return self

    def to_shapely(self):
        from shapely.geometry import shape
        return shape(self.model_dump(exclude_none=True))

    @classmethod
    def from_shapely(cls, geometry):
        from shapely.geometry import mapping
        return cls.model_validate(mapping(geometry))


class Feature(ContractModel):
    feature_id: str = Field(min_length=1)
    geometry: Geometry
    source_ids: list[str] = Field(default_factory=list)


class GeometryLayer(ContractModel):
    schema_version: Literal["1.0"] = "1.0"
    frame: Frame
    features: list[Feature]

    @model_validator(mode="after")
    def unique_ids(self):
        if len({feature.feature_id for feature in self.features}) != len(self.features):
            raise ValueError("Feature identifiers must be unique within a layer")
        return self


class InlineGeometrySource(ContractModel):
    kind: Literal["inline"] = "inline"
    layer: GeometryLayer


class LayerGeometrySource(ContractModel):
    kind: Literal["layer"] = "layer"
    path: str
    _path = field_validator("path")(validate_input_path)


class ResultGeometrySource(ContractModel):
    kind: Literal["result"] = "result"
    path: str
    ids: list[str] | None = None
    image_path: str | None = None
    _path = field_validator("path")(validate_input_path)

    @field_validator("image_path")
    @classmethod
    def image_reference(cls, value):
        return validate_input_path(value) if value is not None else None


GeometrySource = Annotated[InlineGeometrySource | LayerGeometrySource | ResultGeometrySource, Field(discriminator="kind")]


class RasterInfo(ContractModel):
    path: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    count: int = Field(gt=0)
    bands: list[int]
    dtype: str
    crs: str | None = None
    affine: list[float] | None = Field(default=None, min_length=6, max_length=6)
    scales: list[float]
    offsets: list[float]
    band_names: list[str | None]
    units: list[str | None]
    nodata: list[float | None] = Field(default_factory=list)
    valid_pixels: list[int] = Field(default_factory=list)
    valid_mask: MaskRef | None = None
    object_id: str | None = None
    _path = field_validator("path")(validate_input_path)


class Preview(ContractModel):
    path: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    source_to_preview: list[float] = Field(min_length=6, max_length=6)
    _path = field_validator("path")(validate_reference)
