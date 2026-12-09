"""One source for request validation, published JSON Schema and result validation."""

import os
from pathlib import PureWindowsPath
import re

from typing import Annotated, Generic, Literal, TypeVar
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, StrictStr, field_validator, model_validator


def validate_internal_reference(value: str) -> str:
    parts = value.split("/")
    if parts[0] not in {"data", "outputs", "repo"} or any(p in {"", ".", ".."} for p in parts):
        raise ValueError("Use a root-relative asset reference: data/..., outputs/... or repo/...")
    if "\\" in value or "\x00" in value:
        raise ValueError("Asset references use POSIX separators and contain no NUL")
    return value


def validate_reference(value: str) -> str:
    validate_internal_reference(value)
    if value.split("/")[0] not in {"data", "outputs"}:
        raise ValueError("Public assets must use data/... or outputs/...")
    return value


def validate_input_path(value: str) -> str:
    if not value or "\x00" in value or "\\" in value or "://" in value or PureWindowsPath(value).drive:
        raise ValueError("Use a POSIX local absolute path or data_root-relative path")
    if value == "~" or value.startswith("~/"):
        raise ValueError("Tilde home-relative paths are not supported; pass an explicit path")
    if value.startswith("/"):
        rest = value[1:]
        if not rest or any(part in {"", ".", ".."} for part in rest.split("/")):
            raise ValueError("Absolute input paths must be normalized POSIX paths without '.' or '..' segments")
        return value
    parts = value.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        raise ValueError("Relative input paths must use normalized POSIX segments without '.' or '..'")
    if parts[0] == "repo":
        raise ValueError("Public inputs cannot reference repo/... internals")
    return value


def runtime_integer(name: str, default: int, maximum: int | None = None) -> int:
    value = int(os.environ.get(name, str(default)))
    if value < 0 or (maximum is not None and value > maximum):
        raise ValueError(f"Invalid deployment setting {name}")
    return value


class ContractModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, regex_engine="python-re")


class AssetInput(ContractModel):
    path: StrictStr = Field(
        min_length=1,
        description="Local absolute path or data_root-relative path (including data/... or outputs/...), e.g. /path/to/scene.tif or incoming/ship.png",
    )
    object_id: StrictStr | None = Field(default=None, min_length=1)
    _path = field_validator("path")(validate_input_path)


class ExecutionRequest(ContractModel):
    """Deployment properties are deliberately absent from public request schemas."""

    @property
    def device(self):
        value = os.environ.get("RS_TOOL_DEVICE", "auto")
        if re.fullmatch(r"auto|cpu|cuda:\d+", value) is None:
            raise ValueError("Invalid deployment setting RS_TOOL_DEVICE")
        return value

    @property
    def output_dir(self):
        return "outputs"

    @property
    def preview_limit(self):
        return runtime_integer("RS_TOOL_PREVIEW_LIMIT", 20, 100)


class InferenceRequest(ExecutionRequest):
    inputs: list[AssetInput] = Field(min_length=1)


ShipModelId = Literal["p2net-ship-set-a-base-v1", "p2net-ship-set-a-alt-v1",
                      "p2net-ship-set-b-base-v1", "p2net-ship-set-b-alt-v1"]
DEFAULT_SHIP_MODEL = "p2net-ship-set-b-base-v1"
SHIP_MODEL_CLASSES = {
    "p2net-ship-set-a-base-v1": 23, "p2net-ship-set-a-alt-v1": 23,
    "p2net-ship-set-b-base-v1": 42, "p2net-ship-set-b-alt-v1": 42,
}


class ShipClassificationRequest(InferenceRequest):
    top_k: StrictInt = Field(default=5, ge=1, le=42)

    @property
    def model_id(self):
        return DEFAULT_SHIP_MODEL

    @property
    def batch_size(self):
        value = runtime_integer("RS_TOOL_BATCH_SIZE", 32)
        if not value:
            raise ValueError("RS_TOOL_BATCH_SIZE must be positive")
        return value


class OrientedDetectionRequest(InferenceRequest):
    inputs: list[AssetInput] = Field(min_length=1, max_length=1)
    score_threshold: Annotated[float, Field(ge=0, le=1, strict=True)] = 0.05
    visualize: StrictBool = True


class ModelListRequest(ContractModel):
    """The deployed vocabulary is fixed; discovery takes no arguments."""


class ModelDescriptor(ContractModel):
    model_id: str
    label_set_id: str
    label_semantics: Literal["semantic"] = "semantic"
    classes: list[str] = Field(min_length=42, max_length=42)
    closed_set: Literal[True] = True
    confidence_type: Literal["uncalibrated_softmax"] = "uncalibrated_softmax"


class ModelInfo(ContractModel):
    model_id: str
    model_version: str
    label_set_id: str
    label_semantics: Literal["opaque", "semantic"] = Field(
        description="Opaque labels distinguish fixed categories whose real-world semantics are unverified; do not infer a ship type from them.")
    num_classes: int = Field(ge=1)
    checkpoint_sha256: str
    labels_sha256: str | None = None
    checkpoint_asset: str
    available: bool = True
    classes: list[str] | None = None


class RuntimeInfo(ContractModel):
    device_requested: str
    device_actual: str
    gpu_name: str | None = None
    elapsed_seconds: float = Field(ge=0)
    cpu_threads: int | None = None
    peak_cuda_memory_bytes: int | None = None
    model_loads: int | None = None


class CheckpointComponent(ContractModel):
    role: str
    path: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    size_bytes: int = Field(gt=0)
    _path = field_validator("path")(validate_internal_reference)


class PublicModelInfo(ContractModel):
    model_id: str
    model_version: str
    checkpoints: list[CheckpointComponent] = Field(min_length=1)
    available: bool = True


class Artifact(ContractModel):
    role: str
    path: str
    media_type: str
    sha256: str
    size_bytes: int = Field(ge=0)
    _path = field_validator("path")(validate_reference)


class ErrorInfo(ContractModel):
    code: str
    message: str
    suggestion: str
    retryable: bool = False


class ClassScore(ContractModel):
    class_index: int = Field(ge=0)
    class_name: str
    confidence: float = Field(ge=0, le=1)


class Classification(ClassScore):
    object_id: str
    path: str
    top_k: list[ClassScore]
    _path = field_validator("path")(validate_input_path)


class ClassificationResult(ContractModel):
    kind: Literal["classification"] = "classification"
    label_set_id: str
    confidence_type: Literal["uncalibrated_softmax"] = "uncalibrated_softmax"
    closed_set: Literal[True] = True
    total_count: int = Field(ge=0)
    returned_count: int = Field(ge=0)
    preview_truncated: bool = False
    predictions: list[Classification]


XY = tuple[float, float]


class Geometry(ContractModel):
    type: Literal["Polygon", "MultiPolygon"]
    coordinates: list[list[XY]] | list[list[list[XY]]]


class Detection(ContractModel):
    object_id: str
    class_id: int = Field(ge=0, le=36)
    class_name: str
    label_id: str = Field(description="Model-local label identifier; global element mapping lives in the tool registry")
    parent_id: str
    parent_name: str
    parent_evidence: Literal["fixed_ontology_mapping"]
    score: float = Field(ge=0, le=1)
    bbox_cxcywha: tuple[float, float, float, float, float]
    polygon_pixels: list[XY]
    geometry_source_crs: Geometry | None = None
    geometry_wgs84: Geometry | None = None


class SourceRasterMetadata(ContractModel):
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    band_count: int = Field(gt=0)
    dtypes: list[str]
    color_interpretation: list[str]
    scales: list[float | str | None]
    offsets: list[float | str | None]
    nodata_values: list[float | str | None]
    valid_pixels: int | None = Field(default=None, ge=0)
    mask_policy: str


class ImageMetadata(ContractModel):
    path: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    dtype: str = Field(description="Actual dtype returned by the native color decoder")
    decoded_channels: int = Field(default=3, gt=0)
    decoder: str = "mmcv.imread default color decoding"
    source: SourceRasterMetadata | None = None
    rgb_bands: list[int]
    band_interpretation: str
    georeferenced: bool
    source_crs: str | None
    source_crs_wkt: str | None
    affine: list[float] | None
    georeference_note: str
    nodata: float | None
    _path = field_validator("path")(validate_input_path)


class DetectionResult(ContractModel):
    kind: Literal["oriented_detection"] = "oriented_detection"
    label_set_id: Literal["aerial-object-types-v1"] = "aerial-object-types-v1"
    confidence_type: Literal["uncalibrated_detection_score"] = "uncalibrated_detection_score"
    image: ImageMetadata
    box_convention: str
    total_count: int = Field(ge=0)
    returned_count: int = Field(ge=0)
    preview_truncated: bool = False
    detections: list[Detection]
    class_counts: dict[str, int]
    parent_counts: dict[str, int]
    score_threshold: float
    tile_size: int
    overlap: int
    merge_nms_iou: float
    tile_count: int
    inferred_tiles: int
    skipped_nodata_tiles: int


class ModelListResult(ContractModel):
    kind: Literal["model_catalog"] = "model_catalog"
    model: ModelDescriptor


T = TypeVar("T")


class Envelope(ContractModel, Generic[T]):
    schema_version: Literal["4.0"] = "4.0"
    tool_id: str
    tool_version: str = "4.0.0"
    run_id: str
    status: Literal["success", "error", "cancelled"] = "success"
    inputs: list[AssetInput] = Field(default_factory=list)
    model: ModelInfo | PublicModelInfo | None = None
    runtime: RuntimeInfo | None = None
    result: T | None = None
    artifacts: list[Artifact] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    error: ErrorInfo | None = None

    @model_validator(mode="after")
    def consistent_status(self):
        if self.status == "success" and (self.result is None or self.error is not None):
            raise ValueError("Successful responses require result and no error")
        if self.status != "success" and (
            self.error is None or self.result is not None or self.model is not None or self.runtime is not None
        ):
            raise ValueError("Failed responses require error and no result, model, or runtime")
        return self


class ShipClassificationResponse(Envelope[ClassificationResult]):
    tool_id: Literal["p2net_classify_ships"] = "p2net_classify_ships"


class OrientedDetectionResponse(Envelope[DetectionResult]):
    tool_id: Literal["drnet_detect_oriented_objects"] = "drnet_detect_oriented_objects"
    tool_version: Literal["4.0.0"] = "4.0.0"


class ModelListResponse(Envelope[ModelListResult]):
    tool_id: Literal["p2net_list_models"] = "p2net_list_models"
