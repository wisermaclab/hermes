# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Wireless System Research Group, McMaster University

"""Convert a standalone HERMES ADC NPZ to a MATLAB MAT file."""

from __future__ import annotations

import argparse
from dataclasses import replace
import errno
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
from scipy.io import savemat

from .adc import load_adc_npz
from .safe_npz import DEFAULT_NPZ_LIMITS, NpzLimits

_MAT5_MAX_VARIABLE_BYTES = 2**31 - 4096


def _publish_without_overwrite(temporary: Path, output: Path) -> None:
    try:
        os.link(temporary, output)
        return
    except OSError as exc:
        if exc.errno not in {errno.EPERM, errno.EOPNOTSUPP, errno.ENOSYS, errno.EXDEV}:
            raise
    # Filesystems such as exFAT do not implement hard links. Reserve the name
    # exclusively, then rename the completed MAT payload over that reservation.
    with output.open("xb") as reservation:
        reserved = os.fstat(reservation.fileno())
    try:
        os.replace(temporary, output)
    except BaseException:
        try:
            current = output.lstat()
            if stat.S_ISREG(current.st_mode) and (current.st_dev, current.st_ino) == (
                reserved.st_dev,
                reserved.st_ino,
            ):
                output.unlink()
        except FileNotFoundError:
            pass
        raise


def _matlab_value(value: Any):
    """Make JSON values readable as MATLAB structs/cells, retaining null as []."""
    if value is None:
        return np.empty((0, 0))
    if isinstance(value, dict):
        if not value:
            return np.empty((0, 0))
        result = {}
        for original, item in value.items():
            key = re.sub(r"[^a-zA-Z0-9_]", "_", original)
            if not key or not key[0].isalpha():
                key = "field_" + key
            if key != original or len(key) > 63:
                key = key[:52] + "_" + sha256(original.encode()).hexdigest()[:10]
            if key in result:
                raise ValueError(f"MATLAB field-name collision for {original!r}")
            result[key] = _matlab_value(item)
        return result
    if isinstance(value, list):
        if not value:
            return np.empty((0, 0))
        if all(isinstance(item, (bool, int, float)) for item in value):
            return np.asarray(value)
        converted = [_matlab_value(item) for item in value]
        if all(isinstance(item, np.ndarray) and item.dtype.kind in "biuf" for item in converted):
            try:
                return np.stack(converted)
            except ValueError:
                pass
        cells = np.empty((len(converted), 1), dtype=object)
        for index, item in enumerate(converted):
            cells[index, 0] = item
        return cells
    return value


def _column_vectors(value):
    """Keep numeric vectors as columns while allowing MATLAB character rows."""
    if isinstance(value, dict):
        return {key: _column_vectors(item) for key, item in value.items()}
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            for index in np.ndindex(value.shape):
                value[index] = _column_vectors(value[index])
        if value.ndim == 1:
            return value.reshape(-1, 1)
    return value


def adc_npz_to_mat(
    source: str | Path,
    output: str | Path | None = None,
    *,
    format: str = "auto",
    force: bool = False,
    limits: NpzLimits = DEFAULT_NPZ_LIMITS,
) -> Path:
    """Convert a self-contained NPZ, preserving complex samples and logical axes.

    ``format`` is ``auto``, ``5`` (SciPy), or ``7.3`` (the optional hdf5storage
    backend). One-dimensional coordinates become MATLAB column vectors. The
    original JSON is retained alongside a MATLAB-friendly ``metadata`` struct.
    Complete payloads are staged before publication; existing files require
    ``force=True``.
    """
    source = Path(source).expanduser()
    output = source.with_suffix(".mat") if output is None else Path(output).expanduser()
    if source.resolve() == output.resolve():
        raise ValueError("MAT output must not replace its source NPZ")
    if output.is_symlink():
        raise ValueError("MAT output must not be a symlink")
    if output.exists() and not force:
        raise FileExistsError(f"{output} exists; use --force to replace it")
    if format not in {"auto", "5", "7.3"}:
        raise ValueError("MAT format must be auto, 5 or 7.3")
    artifact = load_adc_npz(source, limits=limits)
    metadata_json = json.dumps(
        artifact.metadata, ensure_ascii=False, allow_nan=False, sort_keys=True
    )
    payload = _column_vectors(
        {
            **artifact.arrays,
            "metadata": _matlab_value(dict(artifact.metadata)),
            "metadata_json": metadata_json,
            # MATLAB drops trailing singleton dimensions; this records the original axes.
            "adc_shape": np.asarray(artifact.adc.shape, dtype=np.int64),
        }
    )
    large = any(value.nbytes >= _MAT5_MAX_VARIABLE_BYTES for value in artifact.arrays.values())
    selected = ("7.3" if large else "5") if format == "auto" else format
    if selected == "5" and large:
        raise ValueError("An ADC variable exceeds the MAT v5 size limit; use --format 7.3")
    hdf5storage = None
    if selected == "7.3":
        try:
            import hdf5storage as backend
        except ImportError as exc:
            raise ValueError(
                "MAT v7.3 export requires hdf5storage: pip install 'hdf5storage>=0.2.2,<0.3'"
            ) from exc
        hdf5storage = backend
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".hermes-mat-", dir=output.parent) as directory:
        temporary = Path(directory) / "output.mat"
        if hdf5storage is not None:
            hdf5storage.savemat(
                str(temporary),
                payload,
                appendmat=False,
                fmt="7.3",
                store_python_metadata=False,
                matlab_compatible=True,
                oned_as="row",
                truncate_existing=True,
                action_for_matlab_incompatible="error",
            )
        else:
            savemat(
                temporary,
                payload,
                appendmat=False,
                long_field_names=True,
                do_compression=True,
                oned_as="column",
            )
        if force:
            os.replace(temporary, output)
        else:
            _publish_without_overwrite(temporary, output)
    return output


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point for standalone NPZ to MAT conversion."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Self-contained HERMES ADC NPZ")
    parser.add_argument(
        "output", nargs="?", type=Path, help="Output MAT file (default: input name with .mat)"
    )
    parser.add_argument(
        "--format",
        choices=("auto", "5", "7.3"),
        default="auto",
        help="MAT format; auto selects v7.3 for large variables",
    )
    parser.add_argument("--force", action="store_true", help="Replace an existing MAT output")
    parser.add_argument(
        "--max-array-gib",
        type=float,
        default=2.0,
        help="Bound each uncompressed input array (default: 2 GiB); raise explicitly for large captures",
    )
    args = parser.parse_args(argv)
    try:
        if not np.isfinite(args.max_array_gib) or args.max_array_gib <= 0:
            raise ValueError("--max-array-gib must be finite and positive")
        bound = int(args.max_array_gib * 1024**3)
        if bound < 1:
            raise ValueError("--max-array-gib must allow at least one byte")
        limits = replace(
            DEFAULT_NPZ_LIMITS,
            max_archive_bytes=2 * bound + 16 * 1024**2,
            max_member_bytes=bound + DEFAULT_NPZ_LIMITS.max_header_bytes,
            max_array_bytes=bound,
            max_total_uncompressed_bytes=2 * bound + 16 * 1024**2,
            max_total_array_bytes=2 * bound,
            max_array_elements=max(bound, DEFAULT_NPZ_LIMITS.max_array_elements),
        )
        output = adc_npz_to_mat(
            args.source, args.output, format=args.format, force=args.force, limits=limits
        )
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.exit(1, f"Conversion failed: {exc}\n")
    print(f"Saved {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
