"""Versioned MSTAR SAR target classification contracts."""
from typing import Literal

from pydantic import Field, field_validator, model_validator
from rs_tool_contracts.models import ClassScore, ContractModel, Envelope, InferenceRequest, validate_reference

MSTAR_CLASSES = (
    "2S1", "BMP2", "BRDM_2", "BTR70", "BTR_60",
    "D7", "T62", "T72", "ZIL131", "ZSU_23_4",
)


class MSTARRequest(InferenceRequest):
    """Submit SAR target chips to the fixed ten-class SCA-CoNet classifier."""


class MSTARImage(ContractModel):
    path: str
    object_id: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    source_mode: str
    stored_dtype: str
    source_format: str | None = None
    observation_status: Literal["observed"] = "observed"
    preprocessing: Literal["grayscale-resize-128-v1"] = "grayscale-resize-128-v1"
    _path = field_validator("path")(validate_reference)


class MSTARPrediction(ContractModel):
    input_index: int = Field(ge=0)
    object_id: str
    path: str
    label_index: int = Field(ge=0, le=9)
    label_name: str
    confidence: float = Field(ge=0, le=1)
    class_scores: list[ClassScore] = Field(min_length=10, max_length=10)
    _path = field_validator("path")(validate_reference)

    @model_validator(mode="after")
    def consistent_scores(self):
        if self.class_scores[self.label_index].class_name != self.label_name:
            raise ValueError("Top label and class scores disagree")
        if self.confidence != self.class_scores[self.label_index].confidence:
            raise ValueError("Confidence and top score disagree")
        if abs(sum(score.confidence for score in self.class_scores) - 1.0) > 1e-5:
            raise ValueError("Class probabilities do not sum to one")
        return self


class MSTARResult(ContractModel):
    kind: Literal["sar_target_classifications"] = "sar_target_classifications"
    label_set_id: Literal["mstar-soc-10-v1"] = "mstar-soc-10-v1"
    closed_set: Literal[True] = True
    confidence_type: Literal["uncalibrated_softmax"] = "uncalibrated_softmax"
    images: list[MSTARImage] = Field(min_length=1)
    predictions: list[MSTARPrediction]
    total_count: int = Field(gt=0)
    returned_count: int = Field(ge=0)
    preview_truncated: bool = False

    @model_validator(mode="after")
    def consistent_counts(self):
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


class MSTARResponse(Envelope[MSTARResult]):
    tool_id: Literal["mstar_sca_conet_classify_targets"] = "mstar_sca_conet_classify_targets"
    tool_version: Literal["1.0.0"] = "1.0.0"
