"""Versioned HiFRD-SegFormer rooftop-material contracts."""
from typing import Literal

from pydantic import Field, field_validator, model_validator
from rs_tool_contracts.models import AssetInput, ContractModel, Envelope, InferenceRequest, validate_input_path

HIFRD_CLASSES = ("Background", "PV-installed roof", "Metal pitched roof", "Non-metal flat roof")


class HiFRDRequest(InferenceRequest):
    """Submit one RGB image tile to the frozen five-fold rooftop-material ensemble."""

    inputs: list[AssetInput] = Field(min_length=1, max_length=1)


class HiFRDImage(ContractModel):
    path: str
    object_id: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    source_band_count: int = Field(gt=0)
    stored_dtypes: list[str] = Field(min_length=1)
    source_crs: str | None = None
    source_crs_wkt: str | None = None
    affine: list[float] | None = None
    georeferenced: bool = False
    valid_pixels: int = Field(gt=0)
    preprocessing: Literal["rgb-imagenet-512-overlap-256-v1"] = "rgb-imagenet-512-overlap-256-v1"
    _path = field_validator("path")(validate_input_path)


class ClassPixelStat(ContractModel):
    class_index: int = Field(ge=0, le=3)
    class_name: str
    pixels: int = Field(ge=0)
    fraction: float = Field(ge=0, le=1)


class HiFRDSegmentation(ContractModel):
    input_index: int = Field(ge=0)
    object_id: str
    path: str
    class_pixels: list[ClassPixelStat] = Field(min_length=4, max_length=4)
    roof_pixel_count: int = Field(ge=0)
    dominant_class_index: int = Field(ge=0, le=3)
    dominant_class_name: str
    dominant_fraction: float = Field(ge=0, le=1)
    _path = field_validator("path")(validate_input_path)

    @model_validator(mode="after")
    def consistent_fractions(self):
        if sum(item.fraction for item in self.class_pixels) > 1.00001:
            raise ValueError("Class fractions exceed one")
        row = self.class_pixels[self.dominant_class_index]
        if (row.class_name, row.fraction) != (self.dominant_class_name, self.dominant_fraction):
            raise ValueError("Dominant class and class statistics disagree")
        return self


class HiFRDResult(ContractModel):
    kind: Literal["roof_material_segmentations"] = "roof_material_segmentations"
    label_set_id: Literal["hifrd-roof-material-4-v1"] = "hifrd-roof-material-4-v1"
    closed_set: Literal[True] = True
    confidence_type: Literal["uncalibrated_softmax"] = "uncalibrated_softmax"
    images: list[HiFRDImage] = Field(min_length=1)
    segmentations: list[HiFRDSegmentation]
    total_count: int = Field(gt=0)
    returned_count: int = Field(ge=0)
    preview_truncated: bool = False

    @model_validator(mode="after")
    def consistent_counts(self):
        if self.total_count != len(self.images) or self.returned_count != len(self.segmentations):
            raise ValueError("Image and segmentation counts disagree")
        if self.returned_count > self.total_count or self.preview_truncated != (self.returned_count < self.total_count):
            raise ValueError("Preview counts disagree")
        for row in self.segmentations:
            if row.input_index >= len(self.images):
                raise ValueError("Segmentation references an unknown image")
            image = self.images[row.input_index]
            if (row.path, row.object_id) != (image.path, image.object_id):
                raise ValueError("Segmentation and image references disagree")
        return self


class HiFRDResponse(Envelope[HiFRDResult]):
    tool_id: Literal["hifrd_segformer_segment_roof_materials"] = "hifrd_segformer_segment_roof_materials"
    tool_version: Literal["1.0.0"] = "1.0.0"
