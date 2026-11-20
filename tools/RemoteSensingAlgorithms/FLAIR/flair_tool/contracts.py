"""Versioned FLAIR land-cover inference contracts (aerial monotemporal profile)."""
from typing import Literal

from pydantic import Field, field_validator, model_validator
from rs_tool_contracts.models import ContractModel, Envelope, InferenceRequest, validate_reference

FlairModelId = Literal["flair-lc-aerial-v1"]
DEFAULT_FLAIR_MODEL = "flair-lc-aerial-v1"


class LandCoverRequest(InferenceRequest):
    """Submit 512x512 four-band aerial patches to the frozen FLAIR LC model."""

    model_id: FlairModelId = DEFAULT_FLAIR_MODEL


class LandCoverImage(ContractModel):
    path: str
    object_id: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    band_count: int = Field(ge=4)
    dtypes: list[str]
    selected_channels_one_based: list[int]
    decoder: str = "rasterio read (native flair_hub read_patch)"
    georeferenced: bool
    source_crs: str | None = None
    source_crs_wkt: str | None = None
    affine: list[float] | None = None
    georeference_note: str
    mask_policy: str = "native reader has no NoData policy; every decoded pixel is inferred"
    _path = field_validator("path")(validate_reference)


class ClassCount(ContractModel):
    class_index: int = Field(ge=0, le=18)
    pixel_count: int = Field(ge=0)
    pixel_fraction: float = Field(ge=0, le=1)


class LandCoverMap(ContractModel):
    input_index: int = Field(ge=0)
    object_id: str
    path: str
    native_shape: tuple[int, int]
    classes_asset: str
    preview_asset: str
    processing_asset: str
    class_counts: list[ClassCount]
    valid_pixels: int = Field(ge=0)
    _paths = field_validator("path", "classes_asset", "preview_asset", "processing_asset")(validate_reference)


class LandCoverResult(ContractModel):
    kind: Literal["land_cover_maps"] = "land_cover_maps"
    label_set_id: Literal["flair-lc-19-opaque-v1"] = "flair-lc-19-opaque-v1"
    confidence_type: Literal["argmax_no_confidence"] = "argmax_no_confidence"
    closed_set: Literal[True] = True
    preprocessing_version: Literal["aerial-rgbi-412-512-v1"] = "aerial-rgbi-412-512-v1"
    images: list[LandCoverImage] = Field(min_length=1)
    maps: list[LandCoverMap]
    total_count: int = Field(gt=0, description="Number of classified patches, not land-cover objects")
    returned_count: int = Field(ge=0)
    preview_truncated: bool = False

    @model_validator(mode="after")
    def consistent_maps(self):
        if self.total_count != len(self.images) or self.returned_count != len(self.maps):
            raise ValueError("Image and map counts disagree")
        if self.returned_count > self.total_count or self.preview_truncated != (self.returned_count < self.total_count):
            raise ValueError("Preview counts disagree")
        for row in self.maps:
            if row.input_index >= len(self.images):
                raise ValueError("Map references an unknown image")
            image = self.images[row.input_index]
            if (row.path, row.object_id, row.native_shape) != (image.path, image.object_id, (image.height, image.width)):
                raise ValueError("Map and image metadata disagree")
        return self


class FlairModelSummary(ContractModel):
    model_id: FlairModelId
    model_version: str
    label_set_id: str
    label_semantics: Literal["opaque"] = "opaque"
    num_classes: int
    available: bool


class FlairModelListResult(ContractModel):
    kind: Literal["model_catalog"] = "model_catalog"
    default_model_id: FlairModelId
    total_count: int
    models: list[FlairModelSummary]


class LandCoverResponse(Envelope[LandCoverResult]):
    tool_id: Literal["flair_predict_land_cover"] = "flair_predict_land_cover"
    tool_version: Literal["1.0.0"] = "1.0.0"


class FlairModelListResponse(Envelope[FlairModelListResult]):
    tool_id: Literal["flair_list_models"] = "flair_list_models"
    tool_version: Literal["1.0.0"] = "1.0.0"
