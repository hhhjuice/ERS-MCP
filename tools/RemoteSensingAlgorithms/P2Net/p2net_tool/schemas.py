"""Private numerical runner records; public v3 contracts live in rs_tool_contracts."""

from rs_tool_contracts.models import DEFAULT_SHIP_MODEL, ShipModelId

from pydantic import BaseModel, ConfigDict, Field, StrictInt, StrictStr


class ImageInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    image_path: StrictStr = Field(min_length=1, description="Local path to one optical RGB ship crop")
    object_id: StrictStr | None = Field(default=None, description="Caller identifier; defaults to input index")


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    images: list[ImageInput] = Field(min_length=1)
    model_id: ShipModelId = DEFAULT_SHIP_MODEL
    device: StrictStr = "auto"
    top_k: StrictInt = Field(default=5, ge=1)
    batch_size: StrictInt = Field(default=32, ge=1)


class ClassScore(BaseModel):
    class_index: int
    class_name: str
    confidence: float


class Prediction(ClassScore):
    object_id: str
    image_path: str
    top_k: list[ClassScore]


class ModelInfo(BaseModel):
    model_id: str
    model_version: str
    label_set_id: str
    label_semantics: str
    num_classes: int
    checkpoint_sha256: str
    labels_sha256: str


class PredictResponse(BaseModel):
    schema_version: str = "1.0"
    tool: str = "p2net"
    tool_version: str
    model: ModelInfo
    device: str
    gpu: str | None
    confidence_type: str = "uncalibrated_softmax"
    closed_set: bool = True
    count: int
    elapsed_seconds: float
    predictions: list[Prediction]
