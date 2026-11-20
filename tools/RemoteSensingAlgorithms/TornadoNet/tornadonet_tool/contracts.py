"""Versioned TornadoNet building-damage detection contracts."""
from typing import Literal

from pydantic import Field, field_validator, model_validator
from rs_tool_contracts.models import AssetInput, ContractModel, Envelope, InferenceRequest, validate_reference

TORNADO_CLASSES = (
    "DS1-Slight", "DS2-Moderate", "DS3-Extensive", "DS4-Complete", "DS0-Undamaged",
)


class TornadoRequest(InferenceRequest):
    """Submit one or more single-time RGB street-view images."""

    score_threshold: float = Field(default=0.25, ge=0, le=1)


class TornadoImage(ContractModel):
    path: str
    object_id: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    source_channels: int = Field(gt=0)
    source_format: str | None = None
    observation_status: Literal["observed"] = "observed"
    preprocessing: Literal["rgb-detector-896-v1"] = "rgb-detector-896-v1"
    _path = field_validator("path")(validate_reference)


class DamageDetection(ContractModel):
    input_index: int = Field(ge=0)
    object_id: str
    path: str
    bbox_pixels: list[float] = Field(min_length=4, max_length=4)
    label_index: int = Field(ge=0, le=4)
    label_name: str
    damage_level: int = Field(ge=0, le=4)
    confidence: float = Field(ge=0, le=1)
    _path = field_validator("path")(validate_reference)


class TornadoResult(ContractModel):
    kind: Literal["building_damage_detections"] = "building_damage_detections"
    label_set_id: Literal["tornadonet-ds0-ds4-v1"] = "tornadonet-ds0-ds4-v1"
    closed_set: Literal[True] = True
    confidence_type: Literal["uncalibrated_detection_score"] = "uncalibrated_detection_score"
    images: list[TornadoImage] = Field(min_length=1)
    detections: list[DamageDetection]
    total_count: int = Field(ge=0)
    returned_count: int = Field(ge=0)
    preview_truncated: bool = False
    class_counts: dict[str, int]
    score_threshold: float = Field(ge=0, le=1)

    @model_validator(mode="after")
    def consistent_counts(self):
        if self.total_count != len(self.detections) or self.returned_count != len(self.detections):
            raise ValueError("Detection counts disagree")
        if self.preview_truncated != (self.returned_count < self.total_count):
            raise ValueError("Preview counts disagree")
        for row in self.detections:
            if row.input_index >= len(self.images):
                raise ValueError("Detection references an unknown image")
            image = self.images[row.input_index]
            if (row.path, row.object_id) != (image.path, image.object_id):
                raise ValueError("Detection and image references disagree")
        return self


class TornadoResponse(Envelope[TornadoResult]):
    tool_id: Literal["tornadonet_detect_building_damage"] = "tornadonet_detect_building_damage"
    tool_version: Literal["1.0.0"] = "1.0.0"
