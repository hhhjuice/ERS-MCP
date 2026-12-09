"""Versioned SGG-ToolKit scene-graph inference contracts (HBB SGDet profile)."""
from typing import Literal

from pydantic import Field, field_validator, model_validator
from rs_tool_contracts.models import ContractModel, Envelope, InferenceRequest, validate_input_path

SggModelId = Literal["sgg-rpcm-hbb-sgdet-v1"]
DEFAULT_SGG_MODEL = "sgg-rpcm-hbb-sgdet-v1"


class SceneGraphRequest(InferenceRequest):
    """Submit one large RGB scene image to the frozen RPCM HBB SGDet checkpoint."""

    model_id: SggModelId = DEFAULT_SGG_MODEL
    score_threshold: float = Field(default=0.05, ge=0, le=1, strict=True)


class SceneGraphImage(ContractModel):
    path: str
    object_id: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    dtype: str
    georeferenced: bool
    source_crs: str | None = None
    georeference_note: str = "Geometry stays in continuous input pixel coordinates unless stated otherwise"
    _path = field_validator("path")(validate_input_path)


class Triple(ContractModel):
    triple_id: str
    input_index: int = Field(ge=0)
    subject_object_id: str
    object_object_id: str
    subject_class: str
    object_class: str
    predicate: str
    score: float = Field(ge=0, le=1, description="Uncalibrated SGDet triple score; not a probability")
    subject_box_xyxy: tuple[float, float, float, float]
    object_box_xyxy: tuple[float, float, float, float]
    track: Literal["sgdet"] = "sgdet"


class SceneGraphResult(ContractModel):
    kind: Literal["scene_graphs"] = "scene_graphs"
    label_set_id: Literal["star-objects-relations-opaque-v1"] = "star-objects-relations-opaque-v1"
    confidence_type: Literal["uncalibrated_sgg_score"] = "uncalibrated_sgg_score"
    closed_set: Literal[True] = True
    images: list[SceneGraphImage] = Field(min_length=1)
    triples: list[Triple]
    total_count: int = Field(ge=0)
    returned_count: int = Field(ge=0)
    preview_truncated: bool = False

    @model_validator(mode="after")
    def consistent(self):
        if self.returned_count != len(self.triples) or self.returned_count > self.total_count:
            raise ValueError("Triple counts disagree")
        if self.preview_truncated != (self.returned_count < self.total_count):
            raise ValueError("preview_truncated must describe the returned triples")
        for row in self.triples:
            if row.input_index >= len(self.images):
                raise ValueError("Triple references an unknown image")
        return self


class SggModelSummary(ContractModel):
    model_id: SggModelId
    model_version: str
    label_set_id: str
    label_semantics: Literal["opaque"] = "opaque"
    num_classes: int
    available: bool


class SggModelListResult(ContractModel):
    kind: Literal["model_catalog"] = "model_catalog"
    default_model_id: SggModelId
    total_count: int
    models: list[SggModelSummary]


class SceneGraphResponse(Envelope[SceneGraphResult]):
    tool_id: Literal["sgg_predict_scene_graph"] = "sgg_predict_scene_graph"
    tool_version: Literal["0.1.0"] = "0.1.0"


class SggModelListResponse(Envelope[SggModelListResult]):
    tool_id: Literal["sgg_list_models"] = "sgg_list_models"
    tool_version: Literal["0.1.0"] = "0.1.0"
