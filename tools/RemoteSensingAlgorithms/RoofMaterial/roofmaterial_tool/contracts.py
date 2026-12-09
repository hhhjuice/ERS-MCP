"""Versioned rooftop-material ensemble contracts."""
from typing import Literal

from pydantic import Field, field_validator, model_validator
from rs_tool_contracts.models import ClassScore, ContractModel, Envelope, InferenceRequest, validate_input_path


class RoofMaterialRequest(InferenceRequest):
    """Submit 64x64 RGB roof patches to the fixed twelve-model ensemble."""


class RoofMaterialImage(ContractModel):
    path: str
    object_id: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    source_channels: int = Field(gt=0)
    stored_dtypes: list[str] = Field(min_length=3, max_length=3)
    median_brightness: float = Field(ge=0, le=1)
    brightness_in_training_domain: bool
    valid_pixels: int = Field(ge=0)
    observation_status: Literal["observed", "unobservable"]
    preprocessing: Literal["per-channel-clahe-hog-rotation-bgr-v1"] = "per-channel-clahe-hog-rotation-bgr-v1"
    source_crs: str | None = None
    source_crs_wkt: str | None = None
    affine: list[float] | None = None
    georeferenced: bool = False
    georeference_note: str
    _path = field_validator("path")(validate_input_path)

    @model_validator(mode="after")
    def valid_mask(self):
        if self.valid_pixels > self.width * self.height:
            raise ValueError("valid_pixels exceeds the patch area")
        if self.observation_status == "unobservable" and self.valid_pixels:
            raise ValueError("Unobservable patches cannot contain valid pixels")
        return self


class MaterialPrediction(ContractModel):
    input_index: int = Field(ge=0)
    object_id: str
    path: str
    label_index: int = Field(ge=0, le=11)
    label_name: str
    confidence: float = Field(ge=0, le=1)
    class_scores: list[ClassScore] = Field(min_length=12, max_length=12)
    ensemble_members: int = Field(ge=1)
    _path = field_validator("path")(validate_input_path)

    @model_validator(mode="after")
    def consistent_scores(self):
        if self.class_scores[self.label_index].class_name != self.label_name:
            raise ValueError("Top label and class scores disagree")
        if self.confidence != self.class_scores[self.label_index].confidence:
            raise ValueError("Confidence and top score disagree")
        if abs(sum(score.confidence for score in self.class_scores) - 1.0) > 1e-5:
            raise ValueError("Class probabilities do not sum to one")
        return self


class RoofMaterialResult(ContractModel):
    kind: Literal["roof_material_classifications"] = "roof_material_classifications"
    label_set_id: Literal["namur-roof-material-12-v1"] = "namur-roof-material-12-v1"
    closed_set: Literal[True] = True
    confidence_type: Literal["uncalibrated_softmax"] = "uncalibrated_softmax"
    images: list[RoofMaterialImage] = Field(min_length=1)
    predictions: list[MaterialPrediction]
    total_count: int = Field(gt=0)
    returned_count: int = Field(ge=0)
    preview_truncated: bool = False

    @model_validator(mode="after")
    def consistent_predictions(self):
        if self.total_count != len(self.images) or self.returned_count != len(self.predictions):
            raise ValueError("Image and prediction counts disagree")
        if self.returned_count > self.total_count or self.preview_truncated != (self.returned_count < self.total_count):
            raise ValueError("Preview counts disagree")
        for row in self.predictions:
            if row.input_index >= len(self.images):
                raise ValueError("Prediction references an unknown image")
            image = self.images[row.input_index]
            if (row.path, row.object_id) != (image.path, image.object_id):
                raise ValueError("Prediction and image references disagree")
        return self


class RoofMaterialResponse(Envelope[RoofMaterialResult]):
    tool_id: Literal["roofmaterial_classify_materials"] = "roofmaterial_classify_materials"
    tool_version: Literal["1.0.0"] = "1.0.0"
