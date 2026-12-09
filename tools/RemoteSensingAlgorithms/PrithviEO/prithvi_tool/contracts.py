"""Versioned Prithvi flood and burn-scar segmentation contracts."""
from typing import Literal

from pydantic import Field, field_validator, model_validator
from rs_tool_contracts.models import ContractModel, Envelope, InferenceRequest, validate_input_path, validate_reference

PrithviModelId = Literal["prithvi-flood-v2", "prithvi-burn-scar-v2"]


class PrithviRequest(InferenceRequest):
    """Submit six-band surface-reflectance scenes to a fixed binary model."""

    model_id: PrithviModelId = "prithvi-flood-v2"
    input_band_indices_zero_based: list[int] | None = None

    @field_validator("input_band_indices_zero_based")
    @classmethod
    def six_band_selection(cls, value):
        if value is None:
            return value
        if len(value) != 6 or any(index < 0 for index in value) or len(set(value)) != 6:
            raise ValueError("Provide exactly six distinct non-negative band indices")
        return value


class PrithviImage(ContractModel):
    path: str
    object_id: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    source_band_count: int = Field(gt=0)
    selected_band_indices_zero_based: list[int] = Field(min_length=6, max_length=6)
    input_band_mode: Literal["six_band_hls_order", "sentinel2_l1c_13_band_order", "explicit_band_selection"]
    stored_dtypes: list[str] = Field(min_length=6, max_length=6)
    stored_ranges: list[tuple[float, float]] = Field(min_length=6, max_length=6)
    valid_pixels: int = Field(ge=0)
    invalid_pixels: int = Field(ge=0)
    observation_status: Literal["observed", "partially_observed", "unobservable"]
    value_scaling: Literal["none", "divide_by_10000"]
    nodata_policy: str
    source_crs: str | None = None
    source_crs_wkt: str | None = None
    affine: list[float] | None = None
    georeferenced: bool = False
    georeference_note: str
    _path = field_validator("path")(validate_input_path)

    @model_validator(mode="after")
    def valid_counts(self):
        if self.valid_pixels + self.invalid_pixels != self.width * self.height:
            raise ValueError("Valid and invalid pixel counts must cover the input")
        if self.observation_status == "unobservable" and self.valid_pixels:
            raise ValueError("Unobservable inputs cannot contain valid pixels")
        if self.observation_status == "observed" and self.invalid_pixels:
            raise ValueError("Observed inputs cannot contain invalid pixels")
        return self


class AnomalyMask(ContractModel):
    input_index: int = Field(ge=0)
    object_id: str
    path: str
    native_shape: tuple[int, int]
    positive_class: Literal["water", "burn_scar"]
    negative_class: Literal["not_water", "not_burn_scar"]
    positive_pixels: int = Field(ge=0)
    negative_pixels: int = Field(ge=0)
    invalid_pixels: int = Field(ge=0)
    class_asset: str
    probability_asset: str
    preview_asset: str
    processing_asset: str
    _path = field_validator("path")(validate_input_path)
    _assets = field_validator("class_asset", "probability_asset", "preview_asset", "processing_asset")(validate_reference)

    @model_validator(mode="after")
    def pixel_counts(self):
        if self.positive_pixels + self.negative_pixels + self.invalid_pixels != self.native_shape[0] * self.native_shape[1]:
            raise ValueError("Mask class counts must cover the input")
        return self


class PrithviResult(ContractModel):
    kind: Literal["binary_anomaly_masks"] = "binary_anomaly_masks"
    model_id: PrithviModelId
    label_set_id: Literal["prithvi-flood-binary-v1", "prithvi-burn-scar-binary-v1"]
    probability_type: Literal["uncalibrated_softmax"] = "uncalibrated_softmax"
    preprocessing_version: Literal["prithvi-v2-six-band-512-v1"] = "prithvi-v2-six-band-512-v1"
    images: list[PrithviImage] = Field(min_length=1)
    masks: list[AnomalyMask]
    total_count: int = Field(gt=0, description="Number of input scenes, not anomaly objects")
    returned_count: int = Field(ge=0)
    preview_truncated: bool = False

    @model_validator(mode="after")
    def consistent_masks(self):
        if self.total_count != len(self.images) or self.returned_count != len(self.masks):
            raise ValueError("Image and mask counts disagree")
        if self.returned_count > self.total_count or self.preview_truncated != (self.returned_count < self.total_count):
            raise ValueError("Preview counts disagree")
        expected = "prithvi-flood-binary-v1" if self.model_id == "prithvi-flood-v2" else "prithvi-burn-scar-binary-v1"
        if self.label_set_id != expected:
            raise ValueError("Label set does not match the selected model")
        for row in self.masks:
            if row.input_index >= len(self.images):
                raise ValueError("Mask references an unknown image")
            image = self.images[row.input_index]
            if (row.path, row.object_id, row.native_shape) != (image.path, image.object_id, (image.height, image.width)):
                raise ValueError("Mask and image metadata disagree")
            positive = "water" if self.model_id == "prithvi-flood-v2" else "burn_scar"
            if row.positive_class != positive:
                raise ValueError("Mask class semantics do not match the selected model")
        return self


class PrithviResponse(Envelope[PrithviResult]):
    tool_id: Literal["prithvi_segment_anomalies"] = "prithvi_segment_anomalies"
    tool_version: Literal["1.0.0"] = "1.0.0"
