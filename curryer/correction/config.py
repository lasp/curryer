"""Configuration models and enumerations for the geolocation correction pipeline.

This module defines the data structures that represent the complete configuration
for a correction analysis run, including:

- ``ParameterType`` – enum of the three parameter application strategies
- ``ParameterSpec`` – sampling specification for a single correction parameter
- ``ParameterConfig`` – assembles a parameter's type, kernel file, and sampling spec
- ``GeolocationConfig`` – SPICE kernel paths and instrument settings
- ``NetCDFParameterMetadata`` / ``NetCDFConfig`` – NetCDF output metadata (re-exported from io_config)
- ``GeolocationSetup`` – durable, mission-specific setup (built once, reused across sweeps)
- ``Sweep`` – the lightweight, frequently-varied parameter experiment
- ``OutputConfig`` – output settings (NetCDF metadata + filename)
- ``CalibrationData`` – lightweight NamedTuple used to pass state between pipeline helper
  functions
- ``load_setup_from_json`` / ``load_sweep_from_json`` / ``load_config_files`` – build the
  ``setup`` / ``sweep`` / ``output`` models from a JSON file

All mission-specific values (kernel filenames, parameter ranges, instrument names)
live in each mission's configuration and are injected via ``GeolocationSetup`` / ``Sweep``.

All config objects are ``pydantic.BaseModel`` subclasses which provide:
- Automatic type validation and clear ``ValidationError`` messages on construction
- Free JSON serialization via ``model_dump_json()`` / ``model_validate_json()``
- IDE autocomplete on every field

Parameter configuration — three cooperating classes
----------------------------------------------------
These three classes each capture a distinct, orthogonal concern:

``ParameterType`` (enum)
    *How the value is applied to the pipeline.*  Each member maps to a different
    pipeline code path:

    - ``CONSTANT_KERNEL`` — set one rotation angle of a fixed-attitude frame
    - ``OFFSET_KERNEL``   — shift the existing kernel value by the sampled offset
    - ``OFFSET_TIME``     — shift the input timestamps by the sampled offset

    ``ParameterType`` belongs on :class:`ParameterConfig` (not on
    :class:`ParameterSpec`) because it describes application mechanics, not
    sampling statistics.

``ParameterSpec``
    *How to draw samples.*  Holds the statistical description of the search
    space: the nominal ``current_value``, the ``bounds`` that clip samples, the
    ``sigma`` for normal-distribution sampling, physical ``units``, and optional
    ``field`` / ``coordinate_frames`` hints consumed by kernel-creation routines.
    ``ParameterSpec`` is intentionally agnostic about how any drawn value will
    be applied — that is ``ParameterType``'s job.

``ParameterConfig``
    *Assembles the three concerns.*  A single ``ParameterConfig`` answers:
    "vary *this* kernel file (``config_file``), applied as *this kind* of change
    (``ptype``), drawing samples according to *this spec* (``spec``)."
    ``ParameterConfig`` is also the right place for cross-field validation (e.g.
    confirming that ``data.field`` is provided whenever ``ptype`` requires it).

Typical construction::

    ParameterConfig(
        ptype=ParameterType.OFFSET_TIME,
        config_file=None,          # time offsets need no kernel file
        spec=ParameterSpec(
            current_value=0.0,
            bounds=[-50.0, 50.0],
            sigma=10.0,
            units="milliseconds",
            field="time_ugps",     # required for OFFSET_KERNEL / OFFSET_TIME
        ),
    )
"""

import json
import logging
from collections.abc import Callable  # noqa: E402  (kept adjacent to other stdlib usage)
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Literal, NamedTuple

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, field_validator, model_validator

from curryer.correction.io_config import (  # noqa: F401
    DEFAULT_NETCDF_ATTRIBUTES,
    NetCDFConfig,
    NetCDFParameterMetadata,
)

logger = logging.getLogger(__name__)

# ============================================================================
# Pipeline Helper NamedTuples (not config – pass-through state only)
# ============================================================================


class CalibrationData(NamedTuple):
    """Pre-loaded calibration data for image matching."""

    los_vectors: np.ndarray | None
    optical_psfs: list | None


# ============================================================================
# Data Loading Configuration
# ============================================================================


class DataConfig(BaseModel):
    """Configuration for config-driven internal data loading.

    Replaces mission-specific loader callables with a declarative specification
    of how files should be read.  The correction loop reads the telemetry file
    directly from its path using pandas/xarray; observation files are NetCDF
    (:func:`~curryer.correction.pipeline.loop`).

    Attributes
    ----------
    file_format
        File format of the telemetry file.
        ``"csv"`` uses :func:`pandas.read_csv`; ``"netcdf"`` converts via
        :func:`xarray.open_dataset`; ``"hdf5"`` uses :func:`pandas.read_hdf`.
    position_columns
        Telemetry columns holding the spacecraft's ECEF position in meters,
        e.g. ``["sc_pos_x", "sc_pos_y", "sc_pos_z"]``.  Required when
        :func:`~curryer.correction.verification.image_matching` reads the
        position from telemetry; ``None`` otherwise.
    """

    model_config = ConfigDict(extra="forbid")

    file_format: Literal["csv", "netcdf", "hdf5"] = "csv"
    position_columns: list[str] | None = None


# ============================================================================
# Parameter Configuration
# ============================================================================


class ParameterType(str, Enum):
    """Parameter types used in the correction configuration.

    Specifies how a parameter is applied during geolocation analysis:
    whether as a constant kernel value, a kernel offset, or a time offset.
    String-valued so JSON configs use readable names (``"OFFSET_TIME"``).

    Attributes
    ----------
    CONSTANT_KERNEL
        Set one rotation angle of a fixed-attitude frame kernel.
    OFFSET_KERNEL
        Modify input kernel data by an offset.
    OFFSET_TIME
        Modify input timetags by an offset.
    """

    CONSTANT_KERNEL = "CONSTANT_KERNEL"  # Set a specific value.
    OFFSET_KERNEL = "OFFSET_KERNEL"  # Modify input kernel data by an offset.
    OFFSET_TIME = "OFFSET_TIME"  # Modify input timetags by an offset


class SearchStrategy(str, Enum):
    """Strategy used to generate parameter sets during correction analysis.

    Attributes
    ----------
    RANDOM
        Monte Carlo random walk (current default).  Each iteration draws an
        independent sample from a normal distribution centered on the
        parameter's ``current_value`` with the specified ``sigma``, clipped
        to ``bounds``.  Requires ``seed`` and ``n_iterations`` on
        :class:`Sweep`.
    GRID_SEARCH
        Deterministic cartesian-product sweep.  For every parameter,
        ``grid_points_per_param`` evenly-spaced values are generated across
        the full ``bounds`` offset range and the cartesian product of all
        per-parameter grids is enumerated.  ``n_iterations`` is ignored.
    SINGLE_OFFSET
        Deterministic single-parameter sweep.  Each parameter with
        non-zero-width bounds is varied independently across ``n_iterations``
        evenly-spaced values (spanning its ``bounds`` offset range) while all
        other parameters are held at their nominal ``current_value``.  Total
        parameter sets produced: ``n_swept × n_iterations``.

    In every strategy a parameter with zero-width ``bounds`` (``[b, b]``) is
    held at ``current_value + b``.
    """

    RANDOM = "random"
    GRID_SEARCH = "grid"
    SINGLE_OFFSET = "single"


class ParameterSpec(BaseModel):
    """Typed sampling specification for a single correction parameter.

    Strict by design (``extra="forbid"``): unknown fields raise a
    ``ValidationError`` so typos surface immediately.  Mission-specific extras
    that the pipeline does not interpret go in :attr:`metadata`.

    Attributes
    ----------
    current_value
        Baseline parameter value.  For CONSTANT_KERNEL, the nominal angle of
        the frame axis named by ``field``.
    bounds
        ``[min, max]`` offset limits (same units as ``sigma``).  Zero width
        (``[b, b]``) holds the parameter at ``current_value + b`` in every
        strategy.
    sigma
        Standard deviation for normal-distribution sampling.  ``None`` holds
        the parameter at ``current_value`` in a ``RANDOM`` sweep.
    units
        Units of ``current_value``, ``bounds`` and ``sigma``: ``None``,
        ``"radians"`` or ``"arcseconds"`` for CONSTANT_KERNEL and OFFSET_KERNEL
        (``None`` = radians); ``None``,
        ``"seconds"``, ``"milliseconds"`` or ``"microseconds"`` for OFFSET_TIME
        (``None`` = seconds).  :class:`ParameterConfig` raises on any other.
    distribution
        Sampling distribution name.  Stored for documentation purposes;
        the current implementation always uses a normal distribution.
    field
        Telemetry column an ``OFFSET_KERNEL`` parameter modifies (required for
        it); the rotation axis a ``CONSTANT_KERNEL`` parameter sets
        (``"angle_x"``, ``"angle_y"`` or ``"angle_z"``, required for it); for
        ``OFFSET_TIME`` it only names the output variable.
    transformation_type
        Optional hint consumed by kernel-creation routines (e.g.
        ``"dcm_rotation"`` or ``"angle_bias"``).
    coordinate_frames
        Optional list of SPICE frame names affected by this parameter.
    metadata
        Free-form mission-specific extras not interpreted by the pipeline
        (e.g. a display ``"name"``, provenance, calibration date).
    """

    model_config = ConfigDict(extra="forbid")

    current_value: float = 0.0
    bounds: list[FiniteFloat] = Field(default_factory=lambda: [-1.0, 1.0], min_length=2, max_length=2)
    sigma: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    units: str | None = None
    distribution: str = "normal"
    field: str | None = None
    transformation_type: str | None = None
    coordinate_frames: list[str] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("bounds")
    @classmethod
    def _ordered_bounds(cls, bounds: list[float]) -> list[float]:
        """Allow fixed parameters but reject reversed intervals."""
        if bounds[0] > bounds[1]:
            raise ValueError("Lower bound must not exceed upper bound.")
        return bounds


# Rotation axes of a CONSTANT_KERNEL frame (its CK's input columns) and their output-variable names.
_CONSTANT_KERNEL_AXES = {"angle_x": "roll", "angle_y": "pitch", "angle_z": "yaw"}

# Units each parameter type converts (see ``curryer.correction.parameters``); None is the internal unit.
_PARAMETER_UNITS = {
    ParameterType.CONSTANT_KERNEL: {None, "radians", "arcseconds"},
    ParameterType.OFFSET_KERNEL: {None, "radians", "arcseconds"},
    ParameterType.OFFSET_TIME: {None, "seconds", "milliseconds", "microseconds"},
}


class ParameterConfig(BaseModel):
    """A single parameter to vary during correction analysis.

    Attributes
    ----------
    ptype
        How this parameter is applied (constant kernel, offset kernel, or
        time offset).
    config_file
        Path to the SPICE kernel JSON template, or ``None`` for time
        offsets that require no kernel file.
    spec
        Sampling specification.  Accepts a plain ``dict`` or ``None`` on
        construction (Pydantic coerces both to :class:`ParameterSpec`
        automatically; ``None`` becomes an empty ``ParameterSpec()``).
    """

    model_config = ConfigDict(extra="forbid")

    ptype: ParameterType
    config_file: Path | None = None
    spec: ParameterSpec = Field(default_factory=ParameterSpec)

    @model_validator(mode="before")
    @classmethod
    def _coerce_none_spec(cls, values: Any) -> Any:
        """Convert ``spec=None`` to an empty ``ParameterSpec`` (backward compat)."""
        if isinstance(values, dict) and values.get("spec") is None:
            values = dict(values)
            values["spec"] = {}
        return values

    @model_validator(mode="after")
    def _check_units(self) -> "ParameterConfig":
        """Raise if ``spec.units`` is not one this parameter type converts."""
        allowed = _PARAMETER_UNITS[self.ptype]
        if self.spec.units not in allowed:
            raise ValueError(
                f"{self.ptype.name} parameter units must be one of {sorted(allowed, key=str)}, got {self.spec.units!r}."
            )
        return self

    @model_validator(mode="after")
    def _check_constant_kernel_axis(self) -> "ParameterConfig":
        """Raise if a CONSTANT_KERNEL parameter names no kernel file or no rotation axis."""
        if self.ptype == ParameterType.CONSTANT_KERNEL:
            if self.config_file is None:
                raise ValueError("CONSTANT_KERNEL parameter requires a config_file.")
            if self.spec.field not in _CONSTANT_KERNEL_AXES:
                raise ValueError(
                    f"CONSTANT_KERNEL parameter field must be one of {list(_CONSTANT_KERNEL_AXES)}, "
                    f"got {self.spec.field!r} ({self.config_file.name})."
                )
        return self


# ============================================================================
# Geolocation Configuration
# ============================================================================


class GeolocationConfig(BaseModel):
    """SPICE kernel paths and instrument settings for geolocation.

    Attributes
    ----------
    meta_kernel_file
        Path to the mission meta-kernel JSON file.
    generic_kernel_dir
        Directory containing generic/shared SPICE kernels.
    dynamic_kernels
        Kernels regenerated from telemetry each run (SC-SPK, SC-CK, etc.)
        but *not* altered by parameter variations.
    instrument_name
        SPICE instrument name, as the instrument kernel defines it.
    time_field
        Telemetry column holding uGPS timestamps; read by
        :func:`~curryer.correction.verification.image_matching` when the
        geolocated data has no ``frame`` coordinate.
    dem_data_dir
        Directory of the elevation (DEM) data the correction loop uses to
        terrain-correct each parameter set's re-geolocated subimage.  ``None``
        uses curryer's standard location (:class:`~curryer.compute.elevation.Elevation`).
    minimum_correlation
        Optional image-matching quality threshold (0.0–1.0).  When set,
        :func:`~curryer.correction.verification.verify` and the correction
        loop's final aggregate statistics drop measurements whose
        ``correlation`` is below it; per-pair errors inside the loop are not
        gated.  Raises :class:`ValueError` if the image-matching results carry
        no correlation variable or if no measurement survives.
    minimum_peak_margin
        Optional distinctness threshold for a match (correlation units).  When
        set, measurements whose ``correlation`` exceeds ``correlation_secondary``
        (the strongest competing correlation, see
        :attr:`SearchConfig.peak_exclusion_km`) by less than this are dropped,
        under the same rules as *minimum_correlation*.  Raises
        :class:`ValueError` if the results carry no ``correlation_secondary``.
    """

    model_config = ConfigDict(extra="forbid")

    meta_kernel_file: Path
    generic_kernel_dir: Path
    dynamic_kernels: list[Path] = Field(default_factory=list)
    instrument_name: str
    time_field: str
    dem_data_dir: Path | None = None
    minimum_correlation: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    minimum_peak_margin: float | None = Field(default=None, gt=0, allow_inf_nan=False)


# ============================================================================
# Verification Requirements Configuration
# ============================================================================


class RequirementsConfig(BaseModel):
    """Verification requirements / thresholds.

    Held as the required ``requirements`` field on :class:`GeolocationSetup`
    and consumed by :func:`~curryer.correction.verification.verify` and the
    correction verdict.

    Attributes
    ----------
    performance_threshold_m : float
        Per-measurement nadir-equivalent error limit in meters (must be > 0).
        A measurement *passes* when its error is **below** this value.
    performance_spec_percent : float
        Percentage of accepted measurements below the threshold that a run must
        exceed to pass, in [0, 100); a run at exactly this percentage fails.
    """

    model_config = ConfigDict(extra="forbid")

    performance_threshold_m: float = Field(gt=0)
    performance_spec_percent: float = Field(ge=0, lt=100)


# ============================================================================
# Image-Matching Configuration
# ============================================================================


@dataclass(frozen=True)
class PSFSamplingConfig:
    """Configuration for PSF sampling during image matching.

    Default values are calibrated for Landsat 30 m GCPs, which are the
    standard reference for GCP-based geolocation verification.

    Parameters
    ----------
    psf_lat_sample_dist_deg : float, optional
        PSF sample distance in the latitude direction in degrees.
        Default approximately 2.7 m at the equator (Landsat calibration).
    psf_lon_sample_dist_deg : float, optional
        PSF sample distance in the longitude direction in degrees.
        Default approximately 2.7 m at the equator (Landsat calibration).

    Raises
    ------
    ValueError
        If a sample distance is not finite and positive.
    """

    psf_lat_sample_dist_deg: float = 2.4397105613972e-05
    psf_lon_sample_dist_deg: float = 2.8737038710207e-05

    __pydantic_config__ = ConfigDict(extra="forbid")

    def __post_init__(self) -> None:
        for name in ("psf_lat_sample_dist_deg", "psf_lon_sample_dist_deg"):
            value = getattr(self, name)
            if not (np.isfinite(value) and value > 0):
                raise ValueError(f"PSFSamplingConfig.{name} must be finite and positive, got {value!r}.")


@dataclass(frozen=True)
class SearchConfig:
    """Configuration for the image-matching correlation search grid.

    Default values are tuned for Landsat 30 m GCPs. Override all fields
    for instruments with different ground resolution.

    Parameters
    ----------
    grid_size : int, optional
        Number of grid points per axis in the correlation search grid.
        Default 44 (Landsat-tuned).
    grid_span_km : float, optional
        Full width of the first search grid in kilometers (shifts up to about
        ``grid_span_km / 2`` each way). Default 11.0.
    reduction_factor : float, optional
        Multiplicative reduction applied to grid spacing each iteration.
        Default 0.8.
    spacing_limit_m : float, optional
        Minimum grid spacing in meters; search stops when reached.
        Default 10.0 (Landsat-tuned).
    peak_exclusion_km : float, optional
        Distance from the first-pass correlation peak beyond which the
        strongest competing correlation is reported (``ccv_secondary``), used
        to judge whether a match is distinct. Must be less than
        ``grid_span_km / 2``, so that some first-grid point always lies beyond
        it. Default 2.0.

    Raises
    ------
    ValueError
        If ``grid_size`` is not an integer of at least 2; if ``grid_span_km``,
        ``spacing_limit_m`` or ``peak_exclusion_km`` is not finite and positive;
        if ``reduction_factor`` is not in (0, 1); if ``spacing_limit_m`` is not
        smaller than the first grid's step (the search would not run); or if
        ``peak_exclusion_km`` is not less than ``grid_span_km / 2``.

    The instance is frozen, so these checks hold for its lifetime.
    """

    grid_size: int = 44
    grid_span_km: float = 11.0
    reduction_factor: float = 0.8
    spacing_limit_m: float = 10.0
    peak_exclusion_km: float = 2.0

    __pydantic_config__ = ConfigDict(extra="forbid")

    def __post_init__(self) -> None:
        if isinstance(self.grid_size, bool) or not isinstance(self.grid_size, int) or self.grid_size < 2:
            raise ValueError(f"SearchConfig.grid_size must be an integer >= 2, got {self.grid_size!r}.")
        for name in ("grid_span_km", "spacing_limit_m", "peak_exclusion_km"):
            value = getattr(self, name)
            if not (np.isfinite(value) and value > 0):
                raise ValueError(f"SearchConfig.{name} must be finite and positive, got {value!r}.")
        if not 0 < self.reduction_factor < 1:
            raise ValueError(f"SearchConfig.reduction_factor must be in (0, 1), got {self.reduction_factor!r}.")
        first_step_m = 1000.0 * self.grid_span_km / (self.grid_size - 1)
        if self.spacing_limit_m >= first_step_m:
            raise ValueError(
                f"SearchConfig.spacing_limit_m ({self.spacing_limit_m} m) must be smaller than the first grid step "
                f"({first_step_m:.3f} m = grid_span_km / (grid_size - 1)), or the search does not run."
            )
        if self.peak_exclusion_km >= self.grid_span_km / 2:
            raise ValueError(
                f"SearchConfig.peak_exclusion_km ({self.peak_exclusion_km} km) must be less than grid_span_km / 2 "
                f"({self.grid_span_km / 2} km), or no first-grid point may lie beyond it and the peak margin is "
                "undefined."
            )

    def max_shift_km(self) -> float:
        """Upper bound (km) on how far the iterative search can move the subimage along each axis.

        Each iteration re-centres a grid of ``grid_size // 2`` steps each way, and
        the step shrinks by ``reduction_factor``; the sum of the geometric series
        bounds the total shift.  It is the worst case, the best point on the
        grid's edge in every iteration, so it is a sufficient margin rather than a
        required one: a subimage at least this far inside the searchable part of
        the GCP chip on every side never samples outside it.  Every search
        reaches the first grid's half-width, ``grid_size // 2`` steps of
        ``grid_span_km / (grid_size - 1)``, beyond the subimage, so the margin
        needed in practice is that half-width plus the distance to the match.
        """
        first_step_km = self.grid_span_km / (self.grid_size - 1)
        return (self.grid_size // 2) * first_step_km / (1.0 - self.reduction_factor)


class RegridConfig(BaseModel):
    """Configuration for GCP chip regridding.

    Specifies output grid parameters for transforming irregular geodetic grids
    to regular latitude/longitude grids. ECEF → geodetic conversion always
    uses the WGS84 ellipsoid, which is the only ellipsoid supported by
    ``curryer.compute.spatial.ecef_to_geodetic``.

    Parameters
    ----------
    output_grid_size : tuple[int, int], optional
        Desired output grid dimensions as (nrows, ncols). Mutually exclusive
        with ``output_resolution_deg``.
    output_resolution_deg : tuple[float, float], optional
        Desired output resolution as (dlat, dlon) in degrees. Mutually
        exclusive with ``output_grid_size``. Required when ``output_bounds``
        is set.
    output_bounds : tuple[float, float, float, float], optional
        Explicit output grid bounds as (minlon, maxlon, minlat, maxlat) in
        degrees. Requires ``output_resolution_deg``.
    conservative_bounds : bool, default=True
        If True, shrink bounds to ensure all output points lie within the
        input irregular grid (avoids edge extrapolation).
    interpolation_method : str, default="bilinear"
        Interpolation method; one of ``"bilinear"`` or ``"nearest"``.
    fill_value : float, default=NaN
        Value assigned to output points that fall outside the input grid.
    """

    model_config = ConfigDict(extra="forbid")

    output_grid_size: tuple[int, int] | None = None
    output_resolution_deg: tuple[float, float] | None = None
    output_bounds: tuple[float, float, float, float] | None = None
    conservative_bounds: bool = True
    interpolation_method: str = "bilinear"
    fill_value: float = float("nan")

    @field_validator("interpolation_method")
    @classmethod
    def validate_method(cls, v: str) -> str:
        """Validate interpolation method name."""
        valid = {"bilinear", "nearest"}
        if v not in valid:
            raise ValueError(f"interpolation_method must be one of {valid}, got '{v}'")
        return v

    @field_validator("output_grid_size")
    @classmethod
    def validate_grid_size(cls, v: tuple[int, int] | None) -> tuple[int, int] | None:
        """Validate that grid size has at least 2 rows and 2 columns."""
        if v is not None:
            if v[0] < 2:
                raise ValueError(f"Grid size must have at least 2 rows and 2 columns, got {v}")
            if v[1] < 2:
                raise ValueError(f"Grid size must have at least 2 rows and 2 columns, got {v}")
        return v

    @field_validator("output_resolution_deg")
    @classmethod
    def validate_resolution(cls, v: tuple[float, float] | None) -> tuple[float, float] | None:
        """Validate that resolution values are positive."""
        if v is not None:
            if v[0] <= 0 or v[1] <= 0:
                raise ValueError(f"Resolution values must be positive (dlat, dlon), got {v}")
        return v

    @field_validator("output_bounds")
    @classmethod
    def validate_bounds(cls, v: tuple[float, float, float, float] | None) -> tuple[float, float, float, float] | None:
        """Validate that bounds are properly ordered."""
        if v is not None:
            minlon, maxlon, minlat, maxlat = v
            if minlon >= maxlon:
                raise ValueError(f"minlon must be < maxlon, got {minlon} >= {maxlon}")
            if minlat >= maxlat:
                raise ValueError(f"minlat must be < maxlat, got {minlat} >= {maxlat}")
        return v

    @model_validator(mode="after")
    def validate_grid_spec(self) -> "RegridConfig":
        """Validate that grid specification options are mutually consistent."""
        has_size = self.output_grid_size is not None
        has_res = self.output_resolution_deg is not None
        has_bounds = self.output_bounds is not None

        if has_size and has_res:
            raise ValueError("Cannot specify both output_grid_size and output_resolution_deg")
        if has_bounds and not has_res:
            raise ValueError("output_bounds requires output_resolution_deg")
        if has_bounds and has_size:
            raise ValueError("Cannot specify both output_bounds and output_grid_size")
        return self


# ============================================================================
# Setup / Sweep / Output — the config surface
# ============================================================================
#
# ``GeolocationSetup`` holds the durable, mission-specific setup (built once);
# ``Sweep`` is the lightweight experiment varied between runs; ``OutputConfig``
# holds output settings.  A run is ``run_correction(setup, sweep, inputs, work_dir)``.


class CalibrationFiles(BaseModel):
    """Direct paths to instrument calibration inputs.

    Both fields are optional and interim: real line-of-sight vectors and
    spacecraft geometry will be SPICE-derived from telemetry rather than loaded
    from files, so nothing in the pipeline *requires* these.

    Attributes
    ----------
    los_vectors_file
        Per-detector line-of-sight unit vectors (instrument frame).
    psf_file
        Optical point-spread-function calibration.
    """

    model_config = ConfigDict(extra="forbid")

    los_vectors_file: Path | None = None
    psf_file: Path | None = None


class GeolocationSetup(BaseModel):
    """Durable, mission-specific setup for geolocation correction/verification.

    Built once per mission and reused across many :class:`Sweep` runs.  Holds
    everything that does *not* change when you vary which parameters are swept:
    SPICE kernels and instrument identity (:class:`GeolocationConfig`), the
    pass/fail :class:`RequirementsConfig`, how input data is read
    (:class:`DataConfig`), static instrument calibration
    (:class:`CalibrationFiles`), the science-Dataset variable names, and an
    optional custom image-matching implementation.

    Attributes
    ----------
    geo
        SPICE kernels, instrument name, and telemetry time field.
    requirements
        Pass/fail thresholds used by verification and the correction verdict.
    data_config
        How the telemetry file is read.  ``None`` uses CSV defaults.
    calibration
        Optional direct calibration file paths.  ``None`` when geometry is
        supplied another way (e.g. SPICE-derived).
    spacecraft_position_name, boresight_name, transformation_matrix_name
        Variable names for the spacecraft-state fields in the image-matching
        ``xr.Dataset`` (mission-configurable; generic defaults).
    psf_sampling
        PSF sampling used by the built-in image matching.  Defaults to
        :class:`PSFSamplingConfig` (Landsat calibration).
    search
        Correlation search grid used by the built-in image matching.
        Defaults to :class:`SearchConfig` (44 points, first grid 11 km wide).
    image_matching_func
        Optional custom image-matching callable for
        :func:`~curryer.correction.verification.verify` with ``geolocated_data``:
        called with the geolocated dataset, returns one image-matching dataset or
        a list of them.  ``None`` pairs and matches the GCP chips with the
        built-in matching.  Excluded from JSON serialisation.
    observation_matching_func
        Optional replacement for the image matching in the correction loop
        (:func:`~curryer.correction.pipeline.loop`), with the signature and
        return of :func:`~curryer.correction.verification.match_observation`.
        ``None`` uses that function.  Excluded from JSON serialisation.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    geo: GeolocationConfig
    requirements: RequirementsConfig
    data_config: DataConfig | None = None
    calibration: CalibrationFiles | None = None

    spacecraft_position_name: str = "sc_position"
    boresight_name: str = "boresight"
    transformation_matrix_name: str = "t_inst2ref"

    psf_sampling: PSFSamplingConfig = Field(default_factory=PSFSamplingConfig)
    search: SearchConfig = Field(default_factory=SearchConfig)

    image_matching_func: Callable | None = Field(default=None, exclude=True)
    observation_matching_func: Callable | None = Field(default=None, exclude=True)


class Sweep(BaseModel):
    """A parameter-variation experiment run against a :class:`GeolocationSetup`.

    Lightweight and cheap to copy, so a setup can be held fixed while rapidly
    trying parameter variations.

    Attributes
    ----------
    parameters
        The parameters to vary (at least one). Each OFFSET_KERNEL parameter needs
        its own file. Each CONSTANT_KERNEL kernel
        file needs one parameter for each of its three axes; hold an axis with
        ``bounds=[0.0, 0.0]`` (or at an offset ``b`` with ``[b, b]``).
    search_strategy
        How parameter sets are generated (RANDOM / GRID_SEARCH / SINGLE_OFFSET).
    n_iterations
        Iterations for RANDOM and values-per-parameter for SINGLE_OFFSET;
        ignored by GRID_SEARCH.
    seed
        Random seed for reproducible RANDOM sweeps.
    grid_points_per_param
        Evenly-spaced points per parameter for GRID_SEARCH.
    max_grid_sets
        Safety cap on total GRID_SEARCH parameter sets.
    """

    model_config = ConfigDict(extra="forbid")

    parameters: list[ParameterConfig] = Field(min_length=1)
    search_strategy: SearchStrategy = SearchStrategy.RANDOM
    n_iterations: int = Field(default=10, gt=0)
    seed: int | None = None
    grid_points_per_param: int = Field(default=10, ge=2)
    max_grid_sets: int = Field(default=100_000, ge=1)

    @model_validator(mode="after")
    def _validate_search_strategy(self) -> "Sweep":
        """Ensure strategy-specific settings are consistent."""
        if self.search_strategy in (SearchStrategy.GRID_SEARCH, SearchStrategy.SINGLE_OFFSET):
            if not self.parameters:
                raise ValueError(
                    f"SearchStrategy.{self.search_strategy.name} requires at least one parameter in `parameters`."
                )
        return self

    @model_validator(mode="after")
    def _validate_offset_kernel_files(self) -> "Sweep":
        """Reject offsets that would overwrite the same kernel."""
        seen: set[Path] = set()
        for param in self.parameters:
            if param.ptype == ParameterType.OFFSET_KERNEL and param.config_file is not None:
                if param.config_file in seen:
                    raise ValueError(f"Duplicate OFFSET_KERNEL file: {param.config_file}")
                seen.add(param.config_file)
        return self

    @model_validator(mode="after")
    def _validate_constant_kernel_axes(self) -> "Sweep":
        """Raise unless each CONSTANT_KERNEL kernel file has exactly one parameter per axis."""
        axes_by_file: dict[Path, list[str]] = {}
        for p in self.parameters:
            if p.ptype == ParameterType.CONSTANT_KERNEL:
                axes_by_file.setdefault(p.config_file, []).append(p.spec.field)
        for config_file, axes in axes_by_file.items():
            if sorted(axes) != sorted(_CONSTANT_KERNEL_AXES):
                raise ValueError(
                    f"CONSTANT_KERNEL {config_file.name} needs one parameter for each of "
                    f"{list(_CONSTANT_KERNEL_AXES)}, got {axes}."
                )
        return self

    # ------------------------------------------------------------------
    # Ergonomics — cheap, re-validated copies for rapid experimentation
    # ------------------------------------------------------------------

    def with_strategy(self, strategy: "SearchStrategy | str", **sweep_changes: Any) -> "Sweep":
        """Return a copy of this sweep using a different search strategy.

        Additional sweep-level fields (``n_iterations``, ``seed``,
        ``grid_points_per_param``, ``max_grid_sets``) may be overridden via
        keyword arguments.  The result is re-validated, so typos and
        strategy-inconsistent settings fail eagerly.

        Examples
        --------
        >>> grid = sweep.with_strategy("grid", grid_points_per_param=5)
        >>> repro = sweep.with_strategy(SearchStrategy.RANDOM, seed=7, n_iterations=200)
        """
        data = self.model_dump()
        data["search_strategy"] = strategy.value if isinstance(strategy, SearchStrategy) else strategy
        data.update(sweep_changes)
        return Sweep.model_validate(data)

    def update_param(self, selector: "int | str", **spec_changes: Any) -> "Sweep":
        """Return a copy of this sweep with one parameter's :class:`ParameterSpec` changed.

        *selector* is either an integer index into :attr:`parameters`, or a
        string matched against each parameter's ``spec.field`` or its
        ``config_file`` stem; a string matching more than one parameter
        raises ``KeyError``.  The changed spec is re-validated against
        :class:`ParameterSpec` (which is ``extra="forbid"``), so out-of-spec
        values or unknown field names raise immediately rather than being
        silently swallowed.

        Examples
        --------
        >>> wider = sweep.update_param("hps.az_ang_nonlin", bounds=[-100.0, 100.0])
        >>> tighter = sweep.update_param(0, sigma=5.0)
        """
        idx = self._resolve_param_index(selector)
        data = self.model_dump()
        spec_dict = {**data["parameters"][idx]["spec"], **spec_changes}
        # Validate eagerly so unknown fields / bad values fail here, not deep in a run.
        ParameterSpec.model_validate(spec_dict)
        data["parameters"][idx]["spec"] = spec_dict
        return Sweep.model_validate(data)

    def _resolve_param_index(self, selector: "int | str") -> int:
        """Resolve *selector* (index, ``spec.field``, or ``config_file`` stem) to an index."""
        if isinstance(selector, int):
            if not -len(self.parameters) <= selector < len(self.parameters):
                raise IndexError(f"Parameter index {selector} out of range (have {len(self.parameters)}).")
            return selector
        matches = [
            i
            for i, p in enumerate(self.parameters)
            if p.spec.field == selector or (p.config_file is not None and p.config_file.stem == selector)
        ]
        if len(matches) != 1:
            raise KeyError(
                f"Selector {selector!r} matches {len(matches)} parameters; use an index, or a spec.field "
                "or config_file stem that names exactly one."
            )
        return matches[0]


class OutputConfig(BaseModel):
    """Output settings for a correction run.

    Attributes
    ----------
    netcdf
        NetCDF structure/metadata config.  ``None`` is auto-populated by
        :func:`~curryer.correction.pipeline.run_correction` from the setup's
        performance threshold.
    output_filename
        Output NetCDF filename.  ``None`` falls back to the default in
        :meth:`get_output_filename`.
    """

    model_config = ConfigDict(extra="forbid")

    netcdf: NetCDFConfig | None = None
    output_filename: str | None = None

    def get_output_filename(self, default: str = "correction_results.nc") -> str:
        """Return :attr:`output_filename` if set, otherwise *default*."""
        return self.output_filename or default


# ============================================================================
# Typed Input Structure
# ============================================================================


class CorrectionInput(BaseModel):
    """A single input set for the correction loop.

    Replaces the positional tuple ``(telemetry_path, science_path, gcp_path)``
    with named fields for clarity and IDE autocomplete.

    Parameters
    ----------
    telemetry_file : Path
        Telemetry the dynamic kernels are built from, read with
        :attr:`DataConfig.file_format`.
    science_file : Path
        Observation subimage (NetCDF) cropped inside the GCP chip, in the form
        :func:`~curryer.correction.pipeline.load_loop_observation` reads.
    gcp_file : Path
        GCP reference-image file (NetCDF or ``.mat``).

    Examples
    --------
    >>> from curryer.correction import CorrectionInput
    >>> inputs = [
    ...     CorrectionInput(
    ...         telemetry_file="data/telemetry_20240317.csv",
    ...         science_file="data/obs_20240317__chip_001.nc",
    ...         gcp_file="gcps/landsat_chip_001.nc",
    ...     )
    ... ]
    """

    model_config = ConfigDict(extra="forbid")

    telemetry_file: Path
    science_file: Path
    gcp_file: Path


# ============================================================================
# Setup / Sweep / Output JSON loading
# ============================================================================


def _read_config_json(config_path: Path) -> dict:
    """Read and parse a JSON config file, raising clear errors on failure."""
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    try:
        with open(config_path) as f:
            return json.load(f)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON in config file {config_path}: {e}") from e


def load_setup_from_json(config_path: Path) -> GeolocationSetup:
    """Load a :class:`GeolocationSetup` from the ``"setup"`` section of a JSON file."""
    data = _read_config_json(config_path)
    if "setup" not in data:
        raise KeyError(f"Missing required 'setup' section in {config_path}")
    return GeolocationSetup.model_validate(data["setup"])


def load_sweep_from_json(config_path: Path) -> Sweep:
    """Load a :class:`Sweep` from the ``"sweep"`` section of a JSON file."""
    data = _read_config_json(config_path)
    if "sweep" not in data:
        raise KeyError(f"Missing required 'sweep' section in {config_path}")
    return Sweep.model_validate(data["sweep"])


def load_config_files(config_path: Path) -> tuple[GeolocationSetup, Sweep, OutputConfig]:
    """Load ``(GeolocationSetup, Sweep, OutputConfig)`` from one JSON file.

    The file has three top-level sections — ``"setup"``, ``"sweep"``, and an
    optional ``"output"`` — each validated directly against its model.  The
    ``"sweep".parameters`` entries mirror :class:`ParameterConfig` (``ptype`` /
    ``config_file`` / ``spec``); a rotation frame is authored as three
    ``CONSTANT_KERNEL`` parameters sharing a ``config_file``, one per
    ``spec.field`` axis (``angle_x``, ``angle_y``, ``angle_z``).
    """
    data = _read_config_json(config_path)
    for section in ("setup", "sweep"):
        if section not in data:
            raise KeyError(f"Missing required '{section}' section in {config_path}")
    setup = GeolocationSetup.model_validate(data["setup"])
    sweep = Sweep.model_validate(data["sweep"])
    output = OutputConfig.model_validate(data.get("output", {}))
    return setup, sweep, output
