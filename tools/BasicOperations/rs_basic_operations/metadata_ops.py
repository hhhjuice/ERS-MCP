"""Header-only discovery; declarations never establish physical calibration or truth."""
import math
from typing import Literal, get_args

from pydantic import Field, model_validator
from rs_tool_contracts.models import AssetInput, ContractModel, Envelope
from rs_tool_contracts.protocol import Operation

from .common import RunContext, open_raster_header
from .contracts import BasicRequest


class InspectMetadataRequest(BasicRequest):
    inputs: list[AssetInput] = Field(min_length=1, max_length=1)


class NumberDeclaration(ContractModel):
    state: Literal["reported", "missing", "invalid", "unsupported"]
    value: float | None = None
    nonfinite: Literal["nan", "positive_infinity", "negative_infinity"] | None = None

    @model_validator(mode="after")
    def consistent(self):
        if (self.state == "reported") != ((self.value is not None) != (self.nonfinite is not None)):
            raise ValueError("Reported declarations require exactly one finite value or nonfinite sentinel")
        if self.state != "reported" and (self.value is not None or self.nonfinite is not None):
            raise ValueError("Unavailable declarations cannot contain a value")
        return self


class UnitDeclaration(ContractModel):
    state: Literal["reported", "missing", "unsupported"]
    value: Literal["1", "%", "m", "km", "cm", "mm", "nm", "um", "degree", "rad", "K", "s", "Hz", "dB"] | None = None

    @model_validator(mode="after")
    def consistent(self):
        if (self.state == "reported") != (self.value is not None):
            raise ValueError("Only reported units have a value")
        return self


class CRSDeclaration(ContractModel):
    state: Literal["reported", "missing", "invalid", "unsupported"]
    epsg: int | None = Field(default=None, gt=0)


class AffineDeclaration(ContractModel):
    state: Literal["reported", "missing", "invalid"]
    coefficients: list[float] | None = Field(default=None, min_length=6, max_length=6)


class GeoreferenceDeclaration(ContractModel):
    state: Literal["affine", "gcp", "rpc", "gcp_rpc", "missing", "incomplete", "invalid"]
    crs: CRSDeclaration
    affine: AffineDeclaration
    gcp_count: int = Field(ge=0)
    gcp_crs: CRSDeclaration
    rpc_state: Literal["reported", "missing", "invalid"]


ColorInterpretation = Literal["undefined", "gray", "palette", "red", "green", "blue", "alpha",
    "hue", "saturation", "lightness", "cyan", "magenta", "yellow", "black", "Y", "Cb", "Cr", "unsupported"]
_COLOR_INTERPRETATIONS = frozenset(get_args(ColorInterpretation))


class BandMetadata(ContractModel):
    index: int = Field(gt=0)
    dtype: str
    color_interpretation: ColorInterpretation
    scale: NumberDeclaration
    offset: NumberDeclaration
    unit: UnitDeclaration
    nodata: NumberDeclaration
    mask_flags: list[Literal["all_valid", "per_dataset", "alpha", "nodata"]]
    wavelength: NumberDeclaration


class RasterMetadata(ContractModel):
    kind: Literal["raster_metadata"] = "raster_metadata"
    read_scope: Literal["header_only"] = "header_only"
    source: AssetInput
    driver: Literal["GTiff", "PNG", "JPEG", "ENVI"]
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    count: int = Field(gt=0)
    bands: list[BandMetadata]
    georeference: GeoreferenceDeclaration
    wavelength_unit: UnitDeclaration
    coefficient_provenance: Literal["driver_header_or_default"] = "driver_header_or_default"
    sensor_state: Literal["unsupported"] = "unsupported"
    acquisition_time_state: Literal["unsupported"] = "unsupported"
    physical_modality_state: Literal["not_inferred"] = "not_inferred"
    calibration_state: Literal["not_verified"] = "not_verified"


class InspectMetadataResponse(Envelope[RasterMetadata]):
    tool_id: Literal["rasterio_inspect_raster_metadata"] = "rasterio_inspect_raster_metadata"
    tool_version: Literal["4.0.0"] = "4.0.0"


def _number(value, *, allow_nonfinite=False, positive=False):
    if value is None:
        return NumberDeclaration(state="missing")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return NumberDeclaration(state="invalid")
    if not math.isfinite(number):
        if allow_nonfinite:
            sentinel = "nan" if math.isnan(number) else "positive_infinity" if number > 0 else "negative_infinity"
            return NumberDeclaration(state="reported", nonfinite=sentinel)
        return NumberDeclaration(state="invalid")
    if positive and number <= 0:
        return NumberDeclaration(state="invalid")
    return NumberDeclaration(state="reported", value=number)


# Raw units can contain descriptions or provenance. Export recognized physical
# units only, never arbitrary source strings or spectral band names.
_UNITS = {
    "1": "1", "unitless": "1", "dimensionless": "1", "%": "%", "percent": "%",
    "m": "m", "meter": "m", "meters": "m", "metre": "m", "metres": "m",
    "km": "km", "kilometers": "km", "cm": "cm", "centimeters": "cm", "mm": "mm", "millimeters": "mm",
    "nm": "nm", "nanometer": "nm", "nanometers": "nm", "nanometres": "nm",
    "um": "um", "µm": "um", "μm": "um", "micrometer": "um", "micrometers": "um", "micrometres": "um", "microns": "um",
    "degree": "degree", "degrees": "degree", "rad": "rad", "radian": "rad", "radians": "rad",
    "k": "K", "kelvin": "K", "s": "s", "second": "s", "seconds": "s", "hz": "Hz", "db": "dB",
}


def _color_interpretation(value):
    name = value.name
    return name if name in _COLOR_INTERPRETATIONS else "unsupported"


def _unit(value, *, spectral=False):
    if value is None or not value.strip():
        return UnitDeclaration(state="missing")
    normalized = _UNITS.get(value.strip().strip("{}").strip().lower())
    if normalized is None or (spectral and normalized not in {"m", "cm", "mm", "nm", "um"}):
        return UnitDeclaration(state="unsupported")
    return UnitDeclaration(state="reported", value=normalized)


def _crs(crs):
    if crs is None:
        return CRSDeclaration(state="missing")
    try:
        epsg = crs.to_epsg()
        return CRSDeclaration(state="reported", epsg=epsg) if epsg else CRSDeclaration(state="unsupported")
    except (ValueError, TypeError):
        return CRSDeclaration(state="invalid")


def _georeference(dataset):
    gcps, gcp_crs = dataset.gcps
    # Presence is sufficient for discovery. Do not parse/echo arbitrary RPC tags
    # or manufacture an affine transform from non-affine georeferencing.
    rpc_tags = dataset.tags(ns="RPC")
    rpc_state = "missing"
    if rpc_tags:
        try:
            rpc_state = "reported" if dataset.rpcs is not None else "invalid"
        except (KeyError, ValueError, TypeError):
            rpc_state = "invalid"
    transform = dataset.transform
    values = list(tuple(transform)[:6])
    invalid = not all(math.isfinite(value) for value in values) or abs(transform.determinant) < 1e-20
    # GDAL can suppress NotGeoreferencedWarning when GCP/RPC exists while still
    # returning an identity placeholder. Keep that placeholder out of results.
    missing = dataset.rs_missing_transform or (bool(gcps or rpc_tags) and transform.is_identity)
    affine = AffineDeclaration(state="invalid" if invalid else "missing" if missing else "reported",
                               coefficients=None if invalid or missing else values)
    crs = _crs(dataset.crs)
    if invalid or rpc_state == "invalid" or crs.state == "invalid":
        state = "invalid"
    elif gcps and rpc_tags:
        state = "gcp_rpc"
    elif gcps:
        state = "gcp"
    elif rpc_tags:
        state = "rpc"
    elif affine.state == "reported" and dataset.crs:
        state = "affine"
    elif affine.state == "missing" and crs.state == "missing":
        state = "missing"
    else:
        state = "incomplete"
    return GeoreferenceDeclaration(state=state, crs=crs, affine=affine,
        gcp_count=len(gcps), gcp_crs=_crs(gcp_crs), rpc_state=rpc_state)


def _wavelengths(dataset):
    if dataset.driver != "ENVI":
        return [NumberDeclaration(state="unsupported") for _ in range(dataset.count)], UnitDeclaration(state="unsupported")
    tags = dataset.tags(ns="ENVI")
    raw = tags.get("wavelength")
    unit = _unit(tags.get("wavelength_units"), spectral=True)
    if raw is None:
        return [NumberDeclaration(state="missing") for _ in range(dataset.count)], unit
    values = raw.strip().strip("{}").split(",")
    if len(values) != dataset.count:
        return [NumberDeclaration(state="invalid") for _ in range(dataset.count)], unit
    return [_number(value.strip(), positive=True) for value in values], unit


def inspect_metadata_handler(request, assets, run_id, cancel):
    with RunContext(request, assets, run_id, cancel, "rasterio_inspect_raster_metadata") as ctx:
        item = request.inputs[0]
        with open_raster_header(assets, item.path) as dataset:
            wavelengths, wavelength_unit = _wavelengths(dataset)
            bands = []
            for index in range(dataset.count):
                ctx.check()
                bands.append(BandMetadata(index=index + 1, dtype=dataset.dtypes[index],
                    color_interpretation=_color_interpretation(dataset.colorinterp[index]),
                    scale=_number(dataset.scales[index]), offset=_number(dataset.offsets[index]),
                    unit=_unit(dataset.units[index]), nodata=_number(dataset.nodatavals[index], allow_nonfinite=True),
                    mask_flags=[flag.name for flag in dataset.mask_flag_enums[index]], wavelength=wavelengths[index]))
            result = RasterMetadata(source=item, driver=dataset.driver, width=dataset.width, height=dataset.height,
                count=dataset.count, bands=bands, georeference=_georeference(dataset), wavelength_unit=wavelength_unit)
        return ctx.finish(InspectMetadataResponse(run_id=run_id, result=result, warnings=[
            "Header declarations and GDAL defaults do not verify calibration, physical modality, observation time or pixel validity.",
            "CRS export is limited to recognized EPSG identifiers; free-text tags and band descriptions are omitted."
        ]), header_only=True)


OPERATIONS = (
    Operation("rasterio_inspect_raster_metadata", "Raster header metadata inspection",
        "Inspect one local GTiff, PNG, JPEG or ENVI asset without reading pixel arrays or masks. "
        "Return dimensions, storage bands, per-band dtype, color interpretation, scale/offset, nodata, mask declarations, "
        "affine/GCP/RPC presence and recognized EPSG CRS, plus ENVI wavelengths and recognized units. "
        "Missing, invalid and unsupported metadata are explicit. Driver defaults may supply scale/offset; "
        "no calibration, modality, sensor or acquisition time is inferred. No preview or pixel statistics. CPU only.",
        InspectMetadataRequest, InspectMetadataResponse, inspect_metadata_handler),
)
