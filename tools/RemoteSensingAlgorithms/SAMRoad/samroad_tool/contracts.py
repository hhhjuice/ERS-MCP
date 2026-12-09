"""Versioned SAM-Road road-network graph contracts."""
from typing import Literal

from pydantic import Field, field_validator, model_validator
from rs_tool_contracts.geometry import GeometryImage
from rs_tool_contracts.models import ContractModel, Envelope, InferenceRequest, validate_input_path, validate_reference

SamRoadModelId = Literal["samroad-road-v1", "samroad-road-compact-v1"]


class RoadNetworkRequest(InferenceRequest):
    """Submit large RGB scenes to a fixed road-network graph model."""

    model_id: SamRoadModelId = "samroad-road-v1"


class RoadNode(ContractModel):
    node_id: str
    xy_pixels: tuple[float, float]


class RoadEdge(ContractModel):
    edge_id: str
    source_node_id: str
    target_node_id: str


class RoadNetwork(ContractModel):
    input_index: int = Field(ge=0)
    object_id: str
    path: str
    native_shape: tuple[int, int]
    node_count: int = Field(ge=0)
    edge_count: int = Field(ge=0)
    nodes: list[RoadNode]
    edges: list[RoadEdge]
    graph_asset: str
    geojson_asset: str
    preview_asset: str
    processing_asset: str
    _path = field_validator("path")(validate_input_path)
    _assets = field_validator("graph_asset", "geojson_asset", "preview_asset", "processing_asset")(validate_reference)

    @model_validator(mode="after")
    def graph_counts(self):
        if self.node_count != len(self.nodes) or self.edge_count != len(self.edges):
            raise ValueError("Road graph counts disagree with returned topology")
        ids = {node.node_id for node in self.nodes}
        if len(ids) != len(self.nodes):
            raise ValueError("Duplicate road node IDs")
        if any(edge.source_node_id not in ids or edge.target_node_id not in ids for edge in self.edges):
            raise ValueError("Road edge references an unknown node")
        return self


class RoadNetworkResult(ContractModel):
    kind: Literal["road_network_graphs"] = "road_network_graphs"
    coordinate_convention: Literal["continuous_pixel_xy_top_left_corner"] = "continuous_pixel_xy_top_left_corner"
    coordinate_unit: Literal["pixel"] = "pixel"
    confidence_type: Literal["thresholded_uncalibrated"] = "thresholded_uncalibrated"
    preprocessing_version: Literal["samroad-native-patch-v1"] = "samroad-native-patch-v1"
    images: list[GeometryImage] = Field(min_length=1)
    networks: list[RoadNetwork]
    total_count: int = Field(gt=0, description="Number of input scenes, not network objects")
    returned_count: int = Field(ge=0)
    preview_truncated: bool = False

    @model_validator(mode="after")
    def consistent_networks(self):
        if self.total_count != len(self.images) or self.returned_count != len(self.networks):
            raise ValueError("Image and network counts disagree")
        if self.returned_count > self.total_count or self.preview_truncated != (self.returned_count < self.total_count):
            raise ValueError("Preview counts disagree")
        for row in self.networks:
            if row.input_index >= len(self.images):
                raise ValueError("Network references an unknown image")
            image = self.images[row.input_index]
            if (row.path, row.object_id, row.native_shape) != (image.path, image.object_id, (image.height, image.width)):
                raise ValueError("Network and image metadata disagree")
            image.result_count = row.edge_count
        return self


class RoadNetworkResponse(Envelope[RoadNetworkResult]):
    tool_id: Literal["samroad_extract_road_network"] = "samroad_extract_road_network"
    tool_version: Literal["1.0.0"] = "1.0.0"
