# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Wireless System Research Group, McMaster University

"""Pickle-free ADC array reading without simulator imports."""

from pathlib import Path
import numpy as np
from .safe_npz import DEFAULT_NPZ_LIMITS, preflight_npz, require_array


def load_adc(
    path: Path,
    *,
    key: str = "adc",
    allowed_ndim: tuple[int, ...] = (4,),
    limits=DEFAULT_NPZ_LIMITS,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Load a pickle-free ADC array and validate its optional timestamps."""

    arrays = preflight_npz(path, limits=limits)
    adc_key = key if key in arrays else "adc"
    if adc_key not in arrays:
        raise ValueError(f"{path} must contain an {key!r} or 'adc' array")
    try:
        adc_info = require_array(
            arrays,
            adc_key,
            allowed_ndim=allowed_ndim,
            dtype_kinds=frozenset({"i", "u", "f", "c"}),
        )
    except ValueError as exc:
        if adc_key in arrays and len(arrays[adc_key].shape) not in allowed_ndim:
            expected = (
                "[frames, chirps, samples, channels]"
                if allowed_ndim == (4,)
                else ("[frames, chirps, samples, channels] or [chirps, samples, channels]")
            )
            raise ValueError(f"{path} adc must have shape {expected}") from exc
        raise
    if any(size <= 0 for size in adc_info.shape):
        raise ValueError(f"{path} adc dimensions must all be non-empty")
    if "times" in arrays:
        require_array(
            arrays,
            "times",
            dtype_kinds=frozenset({"i", "u", "f"}),
        )
    archive = np.load(path, allow_pickle=False)
    if not isinstance(archive, np.lib.npyio.NpzFile):
        raise ValueError(f"Expected a NumPy NPZ archive: {path}")
    with archive:
        adc_key = key if key in archive.files else "adc"
        if adc_key not in archive.files:
            raise ValueError(f"{path} must contain an {key!r} or 'adc' array")
        adc = np.array(archive[adc_key], copy=True)
        if adc.ndim not in allowed_ndim:
            expected = (
                "[frames, chirps, samples, channels]"
                if allowed_ndim == (4,)
                else "[frames, chirps, samples, channels] or [chirps, samples, channels]"
            )
            raise ValueError(f"{path} adc must have shape {expected}")
        if any(size <= 0 for size in adc.shape):
            raise ValueError(f"{path} adc dimensions must all be non-empty")
        if adc.dtype.kind not in {"i", "u", "f", "c"}:
            raise ValueError(f"{path} adc must use a plain numeric dtype")
        if not np.all(np.isfinite(adc)):
            raise ValueError(f"{path} adc must contain only finite values")
        times = np.array(archive["times"], copy=True) if "times" in archive.files else None
    expected_times_shape = adc.shape[:-2]
    if times is not None:
        if times.shape != expected_times_shape:
            raise ValueError(f"{path} times must have shape {expected_times_shape}")
        if times.dtype.kind not in {"i", "u", "f"} or not np.all(np.isfinite(times)):
            raise ValueError(f"{path} times must contain finite real values")
    return adc, times
