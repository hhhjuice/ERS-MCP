"""Versioned SatMAE scene classification contracts."""
from typing import Literal

from pydantic import Field, StrictInt, StrictStr, model_validator
from rs_tool_contracts.models import (AssetInput, ClassificationResult, ContractModel, Envelope, InferenceRequest)

SatmaeModelId = Literal["satmae-fmow-rgb-v1", "satmae-fmow-temporal-v1"]
DEFAULT_SATMAE_MODEL = "satmae-fmow-temporal-v1"
SATMAE_MODEL_CLASSES = {"satmae-fmow-rgb-v1": 62, "satmae-fmow-temporal-v1": 62}


class TemporalAssetInput(AssetInput):
    """Asset reference with the acquisition timestamp required by temporal models."""

    timestamp: StrictStr | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}T\d{2}$",
                                         description="Acquisition time 'YYYY-MM-DDTHH'; required for temporal models")


class SceneClassificationRequest(InferenceRequest):
    """Submit scene images to a frozen SatMAE functional-class checkpoint.

    For the temporal profile, inputs sharing an object_id form one time series
    (one to three images; a single image is replicated per the native fallback)
    and every input requires its acquisition timestamp; without object_id every
    input is its own single-image series. For the RGB profile every input is an
    independent scene and timestamps are ignored.
    """

    model_id: SatmaeModelId = DEFAULT_SATMAE_MODEL
    top_k: StrictInt = Field(default=5, ge=1, le=62)
    inputs: list[TemporalAssetInput] = Field(min_length=1)

    @model_validator(mode="after")
    def profile_requirements(self):
        if self.top_k > SATMAE_MODEL_CLASSES[self.model_id]:
            raise ValueError(f"top_k cannot exceed this model's {SATMAE_MODEL_CLASSES[self.model_id]} classes")
        if self.model_id == "satmae-fmow-temporal-v1":
            for index, item in enumerate(self.inputs):
                if not item.timestamp:
                    raise ValueError(f"Temporal inputs require a timestamp: inputs[{index}]")
        return self


class SatmaeModelSummary(ContractModel):
    model_id: SatmaeModelId
    model_version: str
    label_set_id: str
    label_semantics: Literal["opaque"] = "opaque"
    num_classes: int
    available: bool


class SatmaeModelListResult(ContractModel):
    kind: Literal["model_catalog"] = "model_catalog"
    default_model_id: SatmaeModelId
    total_count: int
    models: list[SatmaeModelSummary]


class SceneClassificationResponse(Envelope[ClassificationResult]):
    tool_id: Literal["satmae_classify_scene"] = "satmae_classify_scene"
    tool_version: Literal["1.0.0"] = "1.0.0"


class SatmaeModelListResponse(Envelope[SatmaeModelListResult]):
    tool_id: Literal["satmae_list_models"] = "satmae_list_models"
    tool_version: Literal["1.0.0"] = "1.0.0"
