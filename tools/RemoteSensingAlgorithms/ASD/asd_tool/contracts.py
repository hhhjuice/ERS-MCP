"""Versioned spectral anomaly inference contracts; no fitting or evaluation API."""
from typing import Literal

from pydantic import Field, field_validator, model_validator
from rs_tool_contracts.models import ContractModel, Envelope, InferenceRequest, validate_input_path, validate_reference


class AnomalyRequest(InferenceRequest):
    """Submit images to the fixed deployed spectral anomaly model."""


class StoredRange(ContractModel):
    min: float | None
    max: float | None
    nonfinite_count: int = Field(ge=0)


class SpectralImage(ContractModel):
    path: str
    object_id: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    band_count: int = Field(ge=111)
    dtypes: list[str]
    selected_band_indices_zero_based: list[int]
    selected_scales: list[float | str | None]
    selected_offsets: list[float | str | None]
    selected_units: list[str | None]
    selected_wavelengths: list[float | None]
    wavelength_units: str | None
    stored_value_ranges: list[StoredRange]
    nodata_values: list[float | str | None]
    selected_valid_pixels: list[int]
    all_selected_valid_pixels: int = Field(ge=0)
    observation_status: Literal["observed", "partially_observed", "unobservable"]
    mask_policy: str
    scale_offset_policy: str
    georeferenced: bool
    source_crs: str | None
    source_crs_wkt: str | None
    affine: list[float] | None
    source_affine: list[float | str | None]
    gcp_count: int = Field(ge=0)
    has_rpc: bool
    warnings: list[str]
    _path = field_validator("path")(validate_input_path)


class RequestNormalization(ContractModel):
    min: float
    max: float
    scope: Literal["current_request"] = "current_request"
    input_count: int = Field(gt=0)
    calibrated: Literal[False] = False

    @model_validator(mode="after")
    def nonconstant(self):
        if self.max <= self.min:
            raise ValueError("Min/max normalization requires a nonconstant score range")
        return self


class AnomalyMap(ContractModel):
    input_index: int = Field(ge=0)
    object_id: str
    path: str
    model_shape: tuple[int, int] = (256, 256)
    native_shape: tuple[int, int]
    raw_min: float
    raw_max: float
    scores_asset: str
    raster_asset: str
    preview_asset: str
    processing_asset: str
    _path = field_validator("path")(validate_input_path)
    _asset_paths = field_validator("scores_asset", "raster_asset", "preview_asset", "processing_asset")(validate_reference)


class AnomalyResult(ContractModel):
    kind: Literal["anomaly_score_maps"] = "anomaly_score_maps"
    score_type: Literal["mahalanobis_distance"] = "mahalanobis_distance"
    score_direction: Literal["higher_is_more_anomalous"] = "higher_is_more_anomalous"
    calibrated: Literal[False] = False
    preprocessing_version: Literal["spectral-selected-bands-256-v1"] = "spectral-selected-bands-256-v1"
    background_id: Literal["spectral-normal-reference-v1"] = "spectral-normal-reference-v1"
    normalization: RequestNormalization
    images: list[SpectralImage] = Field(min_length=1)
    maps: list[AnomalyMap]
    total_count: int = Field(gt=0, description="Number of image score maps, not anomaly objects or pixels")
    returned_count: int = Field(ge=0)
    preview_truncated: bool = False

    @model_validator(mode="after")
    def consistent_maps(self):
        if self.total_count != len(self.images) or self.returned_count != len(self.maps):
            raise ValueError("Image and map counts disagree")
        if self.returned_count > self.total_count or self.preview_truncated != (self.returned_count < self.total_count):
            raise ValueError("Preview counts disagree")
        for row in self.maps:
            if row.input_index >= len(self.images):
                raise ValueError("Map references an unknown image")
            image = self.images[row.input_index]
            if (row.path, row.object_id, row.native_shape) != (image.path, image.object_id, (image.height, image.width)):
                raise ValueError("Map and image metadata disagree")
        return self


class AnomalyResponse(Envelope[AnomalyResult]):
    tool_id: Literal["asd_detect_anomalies"] = "asd_detect_anomalies"
    tool_version: Literal["4.0.0"] = "4.0.0"
