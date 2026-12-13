# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Wireless System Research Group, McMaster University

"""Versioned, pickle-free ADC artifacts usable without a bundle or board catalog."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping

import numpy as np

from .adc_arrays import load_adc
from .errors import BundleValidationError

if TYPE_CHECKING:
    from .contract import BundleSensorConfig
from .safe_npz import DEFAULT_NPZ_LIMITS, NpzLimits, preflight_npz, require_array

ADC_SCHEMA_VERSION = 1
_MAX_METADATA_BYTES = 8 * 1024**2
_ARRAY_NAMES = (
    "adc",
    "times",
    "frame_start_times_s",
    "sample_offsets_s",
    "channel_time_offsets_s",
    "channel_map",
    "virtual_positions_lambda",
    "tx_positions_m",
    "rx_positions_m",
    "channel_phase_signs",
    "frame_motion_times_s",
)


@dataclass(frozen=True)
class ADCArtifact:
    """Standalone ADC samples, acquisition coordinates, and decoded JSON metadata.

    Sample acquisition time is ``times[f,m] + channel_time_offsets_s[c] +
    sample_offsets_s[n]``. For a three-dimensional background, omit ``f``.
    All times are seconds after this artifact's first physical frame start.
    """

    arrays: Mapping[str, np.ndarray]
    metadata: Mapping[str, Any]

    @property
    def adc(self) -> np.ndarray:
        """Return samples without squeezing or reordering axes."""
        return self.arrays["adc"]

    @property
    def times(self) -> np.ndarray:
        """Return physical chirp starts, or loop starts for TDM."""
        return self.arrays["times"]


def _json(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def adc_conventions() -> dict[str, Any]:
    """Define axes, angle signs and mixer phase inside every written artifact."""
    return {
        "coordinate_system": {
            "handedness": "right",
            "origin": "sensor_reference_point",
            "positive_axes": {"x": "forward_boresight", "y": "left", "z": "up"},
            "array_columns": {
                "tx_positions_m": ["x", "y", "z"],
                "rx_positions_m": ["x", "y", "z"],
                "virtual_positions_lambda": ["y", "z"],
            },
            "angle_units": "radians",
            "azimuth": "atan2(y,x)",
            "elevation": "atan2(z,sqrt(x*x+y*y))",
            "direction_cosines": {"u": "sin(azimuth)*cos(elevation)", "v": "sin(elevation)"},
        },
        "phase_convention": {
            "mixer_equation": "adc = tx * conj(rx)",
            "path_coefficient": "a[c] includes exp(-1j*2*pi*carrier_frequency_hz*tau[c])",
            "adc_equation": (
                "adc[n,c] = conj(a[c]) * exp(+1j*2*pi*slope_hz_per_s*tau[c]*t_fast[n])"
            ),
            "fast_time": "t_fast[n] = sample_offsets_s[n] - adc_start_delay_s",
            "fast_time_reference": "first_adc_sample",
            "spatial_phase_sign": -1,
            "steering_model": "far_field_virtual_array",
            "steering_equation": "exp(-1j*2*pi*(p_y*u+p_z*v))",
            "channel_phase_correction": "multiply adc[...,c] by channel_phase_signs[c]",
            "doppler_positive": "increasing_path_length_receding",
        },
    }


def _check_schema(metadata) -> None:
    if (
        not isinstance(metadata, dict)
        or metadata.get("format") != "hermes_adc"
        or type(metadata.get("schema_version")) is not int
        or metadata["schema_version"] != ADC_SCHEMA_VERSION
    ):
        raise ValueError("Unsupported ADC metadata schema; expected hermes_adc version 1")


def acquisition_arrays(sensor: BundleSensorConfig) -> dict[str, np.ndarray]:
    """Resolve board geometry and physical TDM offsets in stored channel order."""
    hardware = sensor.to_sensor().hardware
    physical = hardware.board_metadata
    channel_map = np.column_stack(
        (
            np.asarray(physical["physical_tx_indices"])[hardware.virtual_tx_indices()],
            np.asarray(physical["physical_rx_indices"])[hardware.virtual_rx_indices()],
        )
    ).astype(np.int64)
    full = sensor.full_hardware()
    virtual = hardware.virtual_channel_positions_lambda
    if virtual is None:
        virtual = (
            hardware.tx_positions[hardware.virtual_tx_indices(), 1:]
            + hardware.rx_positions[hardware.virtual_rx_indices(), 1:]
        ) / sensor.fmcw.wavelength
    offsets = np.zeros(hardware.num_virtual_channels)
    if sensor.fmcw.tx_schedule == "tdm":
        slots = {int(tx): slot for slot, tx in enumerate(sensor.slot_order())}
        offsets = np.asarray([slots[int(tx)] for tx in channel_map[:, 0]], dtype=float)
        offsets *= sensor.fmcw.chirp_repetition_time
    waveform = sensor.source_fmcw or {}
    delay = float(waveform.get("adc_start_time_s", waveform.get("adc_start_time", 0.0)))
    if not np.isfinite(delay) or delay < 0:
        raise ValueError("adc_start_time_s must be finite and non-negative")
    return {
        "sample_offsets_s": delay
        + np.arange(sensor.fmcw.num_adc_samples) / sensor.fmcw.sampling_frequency,
        "channel_time_offsets_s": offsets,
        "channel_map": channel_map,
        "virtual_positions_lambda": np.asarray(virtual),
        "tx_positions_m": np.asarray(full.tx_positions),
        "rx_positions_m": np.asarray(full.rx_positions),
        "channel_phase_signs": (
            np.ones(hardware.num_virtual_channels)
            if hardware.virtual_channel_phase_signs is None
            else np.asarray(hardware.virtual_channel_phase_signs).real.astype(float)
        ),
    }


def build_adc_artifact(adc, times, *, sensor, frames, artifact) -> ADCArtifact:
    """Attach a complete acquisition snapshot to an unchanged ADC array."""
    from .contract import normalize_adc_times

    adc = np.asarray(adc)
    frame_count = adc.shape[0] if adc.ndim == 4 else 1
    background = artifact["origin"] == "background"
    frame_times = (
        np.arange(frame_count) * sensor.fmcw.frame_period
        if background
        else np.asarray([f.motion_time_s for f in frames])
    )
    supplied = times is not None
    values = None if times is None else np.asarray(times).reshape(frame_count, -1)
    if background and supplied:
        # Background captures have their own clock, not the target's motion clock.
        frame_times = values[:, 0]
    values = normalize_adc_times(
        values, frame_times, sensor.fmcw, tolerance_s=sensor.timestamp_tolerance_s
    )
    arrays = {
        "adc": adc,
        "times": values if adc.ndim == 4 else values[0],
        "frame_start_times_s": values[:, 0],
        **acquisition_arrays(sensor),
    }
    if not background:
        arrays["frame_motion_times_s"] = frame_times
    runtime_sensor = sensor.to_sensor()
    metadata = {
        "schema_version": ADC_SCHEMA_VERSION,
        "format": "hermes_adc",
        "axes": (
            ["frame", "loop", "sample", "channel"]
            if adc.ndim == 4
            else ["loop", "sample", "channel"]
        ),
        "shape": list(adc.shape),
        "dtype": str(adc.dtype),
        "artifact": dict(artifact),
        "sensor": sensor.to_json(),
        "time_reference": "first_frame_start",
        "timestamp_kind": "loop_start" if sensor.fmcw.tx_schedule == "tdm" else "chirp_start",
        "timestamp_source": "provided" if supplied else "nominal_waveform",
        "source_timestamp_origin_s": None if times is None else float(np.asarray(times).flat[0]),
        "sample_interval_s": 1.0 / sensor.fmcw.sampling_frequency,
        "adc_start_delay_s": float(arrays["sample_offsets_s"][0]),
        "channel_index_base": 0,
        "coordinate_frame": "sensor_local",
        "virtual_positions_source": (
            "catalog"
            if runtime_sensor.hardware.virtual_channel_positions_lambda is not None
            else "physical_array_at_carrier"
        ),
        "position_units": "metres",
        "time_units": "seconds",
        "adc_units": sensor.adc_units,
        "mixer": "tx_times_conj_rx",
        "phase_signs": "retained_in_adc",
        **adc_conventions(),
        "tx_power_dbm": runtime_sensor.tx_power_dbm,
        "combined_antenna_gain_dbi": runtime_sensor.hardware.scalar_antenna_gain_dbi,
    }
    return ADCArtifact(arrays, metadata)


def save_adc_npz(path: str | Path, artifact: ADCArtifact) -> None:
    """Write numeric coordinates and a scalar Unicode JSON record, never pickle."""
    np.savez_compressed(
        path, **artifact.arrays, metadata_json=np.asarray(_json(artifact.metadata))
    )


def load_adc_npz(path: str | Path, *, limits: NpzLimits = DEFAULT_NPZ_LIMITS) -> ADCArtifact:
    """Load and validate a standalone ADC NPZ; legacy bare cubes need upgrading."""
    path = Path(path)
    headers = preflight_npz(path, limits=limits)
    require_array(headers, "metadata_json", allowed_ndim=(0,), dtype_kinds=frozenset({"U"}))
    if headers["metadata_json"].nbytes > _MAX_METADATA_BYTES:
        raise ValueError("ADC metadata_json exceeds the 8 MiB limit")
    for name in _ARRAY_NAMES:
        if name in headers:
            require_array(headers, name, dtype_kinds=frozenset({"i", "u", "f", "c"}))
    with np.load(path, allow_pickle=False) as archive:
        try:
            metadata = json.loads(str(archive["metadata_json"].item()))
        except (ValueError, TypeError) as exc:
            raise ValueError("ADC metadata_json must contain valid JSON") from exc
        _check_schema(metadata)
        arrays = {
            name: archive[name]
            for name in _ARRAY_NAMES
            if name in archive and name not in {"adc", "times"}
        }
    # Check the metadata version before allocating the potentially large ADC cube.
    adc, times = load_adc(path, allowed_ndim=(3, 4), limits=limits)
    arrays["adc"] = adc
    if times is not None:
        arrays["times"] = times
    result = ADCArtifact(arrays, metadata)
    validate_adc_artifact(result)
    return result


def validate_adc_artifact(artifact: ADCArtifact) -> None:
    """Check standalone timing, geometry and conventions without a board catalog."""
    a, m = artifact.arrays, artifact.metadata
    _check_schema(m)
    # Definitions are additive v1 metadata. Earlier v1 artifacts remain readable,
    # but a supplied definition must agree with the convention named by the file.
    for key, definition in adc_conventions().items():
        if key in m and m[key] != definition:
            raise ValueError(f"Unsupported ADC {key} definition")
    adc = a["adc"]
    shape = adc.shape if adc.ndim == 4 else (1, *adc.shape)
    frames, loops, samples, channels = shape
    expected_axes = (
        ["frame", "loop", "sample", "channel"] if adc.ndim == 4 else ["loop", "sample", "channel"]
    )
    if (
        m.get("shape") != list(adc.shape)
        or m.get("dtype") != str(adc.dtype)
        or m.get("axes") != expected_axes
    ):
        raise ValueError("ADC metadata shape, dtype or axes disagree with adc")
    for name, expected_shape in {
        "times": adc.shape[:-2],
        "frame_start_times_s": (frames,),
        "sample_offsets_s": (samples,),
        "channel_time_offsets_s": (channels,),
        "channel_map": (channels, 2),
        "virtual_positions_lambda": (channels, 2),
        "channel_phase_signs": (channels,),
    }.items():
        if (
            name not in a
            or a[name].shape != expected_shape
            or a[name].dtype.kind not in "iuf"
            or not np.all(np.isfinite(a[name]))
        ):
            raise ValueError(
                f"ADC {name} must contain finite real values with shape {expected_shape}"
            )
    for name in ("tx_positions_m", "rx_positions_m"):
        value = a.get(name)
        if (
            value is None
            or value.ndim != 2
            or value.shape[1] != 3
            or value.shape[0] == 0
            or value.dtype.kind not in "iuf"
            or not np.all(np.isfinite(value))
        ):
            raise ValueError(f"ADC {name} must have finite shape [elements,3]")
    if (
        a["channel_map"].dtype.kind not in "iu"
        or np.any(a["channel_map"] < 0)
        or len(set(map(tuple, a["channel_map"].tolist()))) != channels
    ):
        raise ValueError("ADC channel_map must contain unique non-negative integer pairs")
    if np.any(a["channel_map"][:, 0] >= len(a["tx_positions_m"])) or np.any(
        a["channel_map"][:, 1] >= len(a["rx_positions_m"])
    ):
        raise ValueError("ADC channel_map indexes outside the embedded physical array")
    if not np.all(np.isin(a["channel_phase_signs"], [-1, 1])):
        raise ValueError("ADC channel_phase_signs must contain only -1 or +1")
    sensor = m.get("sensor")
    if not isinstance(sensor, dict) or not isinstance(sensor.get("fmcw"), dict):
        raise ValueError("ADC metadata requires sensor.fmcw")
    f = sensor["fmcw"]
    for key in (
        "carrier_frequency_hz",
        "sampling_frequency_hz",
        "chirp_duration_s",
        "frame_period_s",
    ):
        value = f.get(key)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not np.isfinite(value)
            or value <= 0
        ):
            raise ValueError(f"ADC {key} must be finite and positive")
    slope = f.get("slope_hz_per_s")
    if (
        isinstance(slope, bool)
        or not isinstance(slope, (int, float))
        or not np.isfinite(slope)
        or slope == 0
        or f.get("carrier_reference") != "first_adc_sample"
    ):
        raise ValueError("ADC requires an explicit slope and first-sample carrier reference")
    if sensor.get("channel_map") is not None and not np.array_equal(
        sensor["channel_map"], a["channel_map"]
    ):
        raise ValueError("ADC channel_map disagrees with embedded sensor metadata")
    dt = m.get("sample_interval_s")
    delay = m.get("adc_start_delay_s")
    if isinstance(dt, bool) or not isinstance(dt, (int, float)) or not np.isfinite(dt) or dt <= 0:
        raise ValueError("ADC sample_interval_s must be finite and positive")
    if (
        isinstance(delay, bool)
        or not isinstance(delay, (int, float))
        or not np.isfinite(delay)
        or delay < 0
    ):
        raise ValueError("ADC adc_start_delay_s must be finite and non-negative")
    if f.get("num_adc_samples") != samples or f.get("num_chirps_per_frame") != loops:
        raise ValueError("Embedded waveform dimensions disagree with adc")
    if not np.isclose(
        dt * f.get("sampling_frequency_hz", 0), 1, rtol=1e-12, atol=0
    ) or not np.allclose(
        a["sample_offsets_s"], delay + np.arange(samples) * dt, rtol=1e-12, atol=1e-15
    ):
        raise ValueError("ADC sample offsets disagree with the embedded waveform")
    tdm = f.get("tx_schedule") == "tdm"
    if f.get("tx_schedule") not in {"tdm", "simultaneous"}:
        raise ValueError("ADC requires an explicit TX schedule")
    pri = f.get("chirp_repetition_time_s")
    if (
        isinstance(pri, bool)
        or not isinstance(pri, (int, float))
        or not np.isfinite(pri)
        or pri <= 0
    ):
        raise ValueError("ADC chirp_repetition_time_s must be finite and positive")
    expected_offsets = np.zeros(channels)
    slots = f.get("tdm_tx_order", []) if tdm else []
    if tdm:
        if (
            not isinstance(slots, list)
            or len(slots) != f.get("num_tx")
            or any(type(tx) is not int or tx < 0 or tx >= len(a["tx_positions_m"]) for tx in slots)
            or len(set(slots)) != len(slots)
        ):
            raise ValueError("ADC requires the full physical TDM slot schedule")
        lookup = {tx: slot for slot, tx in enumerate(slots)}
        if not set(a["channel_map"][:, 0]).issubset(lookup):
            raise ValueError("ADC channel TX is absent from the physical TDM schedule")
        expected_offsets = np.asarray([lookup[int(tx)] * pri for tx in a["channel_map"][:, 0]])
    if not np.allclose(a["channel_time_offsets_s"], expected_offsets, rtol=1e-12, atol=1e-15):
        raise ValueError("ADC channel offsets disagree with the physical TDM schedule")
    times = a["times"].reshape(frames, loops)
    if (
        times[0, 0] != 0
        or not np.array_equal(a["frame_start_times_s"], times[:, 0])
        or np.any(np.diff(times, axis=1) <= 0)
        or np.any(np.diff(times[:, 0]) <= 0)
    ):
        raise ValueError("ADC timestamps must start at zero and increase across loops/frames")
    tolerance = max(1e-9, 0.01 * pri * (len(slots) if tdm else 1))
    tolerance = sensor.get("timestamp_tolerance_s", tolerance)
    if (
        isinstance(tolerance, bool)
        or not isinstance(tolerance, (int, float))
        or not np.isfinite(tolerance)
        or tolerance < 0
    ):
        raise ValueError("ADC timestamp_tolerance_s must be finite and non-negative")
    expected = times[:, :1] + np.arange(loops) * pri * (len(slots) if tdm else 1)
    if not np.allclose(times, expected, rtol=0, atol=tolerance):
        raise ValueError("ADC loop timestamps disagree with the embedded waveform")
    if "frame_motion_times_s" in a:
        motion = a["frame_motion_times_s"]
        if (
            motion.shape != (frames,)
            or motion.dtype.kind not in "iuf"
            or not np.all(np.isfinite(motion))
            or not np.allclose(motion - motion[0], times[:, 0], rtol=0, atol=tolerance)
        ):
            raise ValueError("ADC motion alignment disagrees with frame timestamps")
    if (
        m.get("time_reference") != "first_frame_start"
        or m.get("timestamp_source") not in {"provided", "nominal_waveform"}
        or m.get("timestamp_kind") != ("loop_start" if tdm else "chirp_start")
        or m.get("channel_index_base") != 0
        or m.get("time_units") != "seconds"
        or m.get("position_units") != "metres"
        or m.get("coordinate_frame") != "sensor_local"
        or m.get("virtual_positions_source") not in {"catalog", "physical_array_at_carrier"}
        or m.get("mixer") != "tx_times_conj_rx"
        or m.get("phase_signs") != "retained_in_adc"
    ):
        raise ValueError("Unsupported ADC timing, channel, coordinate or IQ conventions")
    declaration = m.get("artifact")
    if not isinstance(declaration, dict):
        raise ValueError("ADC artifact metadata must be an object")
    origin = declaration.get("origin")
    source_origin = m.get("source_timestamp_origin_s")
    if source_origin is not None and (
        isinstance(source_origin, bool)
        or not isinstance(source_origin, (int, float))
        or not np.isfinite(source_origin)
    ):
        raise ValueError("ADC source_timestamp_origin_s must be finite when known")
    if origin not in {"measurement", "simulation", "background", "processed"} or m.get(
        "adc_units"
    ) != sensor.get("adc_units"):
        raise ValueError("ADC requires an explicit origin and consistent amplitude units")
    if origin != "background" and "frame_motion_times_s" not in a:
        raise ValueError("ADC requires frame_motion_times_s alignment")
    if origin != "background" and adc.ndim != 4:
        raise ValueError("Non-background ADC requires [frames,loops,samples,channels] axes")
    if (
        f.get("adc_mode") not in {"complex1x", "complex2x", "real"}
        or (f["adc_mode"] != "real" and not np.iscomplexobj(adc))
        or (f["adc_mode"] == "real" and np.iscomplexobj(adc) and np.any(adc.imag != 0))
    ):
        raise BundleValidationError(
            "ADC dtype disagrees with its real/complex acquisition mode",
            file=declaration.get("path", "radar_adc.npz"),
            field="adc",
            code="adc.mode_dtype",
        )


def validate_bundle_adc(artifact, *, sensor, frames, declaration) -> None:
    """Reject conflicting standalone snapshots and shared bundle sidecars."""
    m = artifact.metadata
    if _json(m["sensor"]) != _json(sensor.to_json()) or _json(m["artifact"]) != _json(declaration):
        raise ValueError("ADC embedded sensor/artifact metadata disagrees with the bundle")
    for name, expected in acquisition_arrays(sensor).items():
        if not np.array_equal(artifact.arrays[name], expected):
            raise ValueError(f"ADC embedded {name} disagrees with sensor.json")
    if declaration["origin"] != "background" and not np.array_equal(
        artifact.arrays["frame_motion_times_s"], [frame.motion_time_s for frame in frames]
    ):
        raise ValueError("ADC embedded motion timing disagrees with frames.json")
