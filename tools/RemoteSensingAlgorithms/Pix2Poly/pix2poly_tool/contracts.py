"""Versioned Pix2Poly building-outline inference contracts."""
from typing import Literal

from rs_tool_contracts.geometry import BuildingPolygonResult
from rs_tool_contracts.models import ContractModel, Envelope, InferenceRequest

Pix2PolyModelId = Literal["pix2poly-inria-v1", "pix2poly-spacenet-v1", "pix2poly-whu-v1"]
DEFAULT_PIX2POLY_MODEL = "pix2poly-spacenet-v1"


class BuildingOutlineRequest(InferenceRequest):
    """Submit RGB images to one of the frozen Pix2Poly polygon checkpoints."""

    model_id: Pix2PolyModelId = DEFAULT_PIX2POLY_MODEL


class Pix2PolyModelSummary(ContractModel):
    model_id: Pix2PolyModelId
    model_version: str
    label_set_id: str
    available: bool


class Pix2PolyModelListResult(ContractModel):
    kind: Literal["model_catalog"] = "model_catalog"
    default_model_id: Pix2PolyModelId
    total_count: int
    models: list[Pix2PolyModelSummary]


class BuildingOutlineResponse(Envelope[BuildingPolygonResult]):
    tool_id: Literal["pix2poly_extract_building_polygons"] = "pix2poly_extract_building_polygons"
    tool_version: Literal["1.0.0"] = "1.0.0"


class Pix2PolyModelListResponse(Envelope[Pix2PolyModelListResult]):
    tool_id: Literal["pix2poly_list_models"] = "pix2poly_list_models"
    tool_version: Literal["1.0.0"] = "1.0.0"
