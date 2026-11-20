"""Versioned fMoW baseline classification contracts."""
from typing import Literal

from pydantic import Field, StrictInt, model_validator
from rs_tool_contracts.models import ClassificationResult, ContractModel, Envelope, InferenceRequest

FmowModelId = Literal["fmow-densenet161-nometa-v1"]
DEFAULT_FMOW_MODEL = "fmow-densenet161-nometa-v1"
FMOW_MODEL_CLASSES = {"fmow-densenet161-nometa-v1": 63}


class LandUseRequest(InferenceRequest):
    """Submit RGB AOI crops to the frozen fMoW baseline CNN."""

    model_id: FmowModelId = DEFAULT_FMOW_MODEL
    top_k: StrictInt = Field(default=5, ge=1, le=63)

    @model_validator(mode="after")
    def matching_top_k(self):
        if self.top_k > FMOW_MODEL_CLASSES[self.model_id]:
            raise ValueError(f"top_k cannot exceed this model's {FMOW_MODEL_CLASSES[self.model_id]} classes")
        return self


class FmowModelSummary(ContractModel):
    model_id: FmowModelId
    model_version: str
    label_set_id: str
    label_semantics: Literal["semantic"] = "semantic"
    num_classes: int
    available: bool
    classes: list[str]


class FmowModelListResult(ContractModel):
    kind: Literal["model_catalog"] = "model_catalog"
    default_model_id: FmowModelId
    total_count: int
    models: list[FmowModelSummary]


class LandUseResponse(Envelope[ClassificationResult]):
    tool_id: Literal["fmow_classify_land_use"] = "fmow_classify_land_use"
    tool_version: Literal["1.0.0"] = "1.0.0"


class FmowModelListResponse(Envelope[FmowModelListResult]):
    tool_id: Literal["fmow_list_models"] = "fmow_list_models"
    tool_version: Literal["1.0.0"] = "1.0.0"
