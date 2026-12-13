# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Wireless System Research Group, McMaster University

"""Public, GUI-independent construction and publication of portable bundles."""

from __future__ import annotations

from dataclasses import replace
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory, mkdtemp
import zipfile

import numpy as np

from .paths import publish, safe_bundle_destination, safe_bundle_file
from .contract import (
    BundleSensorConfig,
    BundleValidationError,
    read_json,
    required_bundle_features,
    load_adc,
    load_frames,
)
from .safe_npz import preflight_npz, require_array


def _check_prepared_directory(root: Path) -> dict:
    """New geometry-bearing bundles must support re-simulation at publication."""
    from .integrity import check_and_load_bundle

    bundle, report = check_and_load_bundle(root)
    if bundle.resimulation_issues:
        raise BundleValidationError(
            "Cannot prepare bundle for re-simulation: " + "; ".join(bundle.resimulation_issues),
            field="resimulation",
            code="resimulation.unavailable",
        )
    return report


def canonicalize_directory(root: Path) -> dict:
    """Normalize producer aliases without changing ADC samples or motion."""
    descriptor = read_json(root / "bundle.json")
    if (
        not isinstance(descriptor, dict)
        or type(descriptor.get("schema_version")) is not int
        or descriptor["schema_version"] not in (1, 2, 3)
    ):
        raise ValueError("Cannot prepare an unsupported bundle schema version")
    original = read_json(root / "sensor.json")
    sensor = BundleSensorConfig.from_mapping(original)
    frames = load_frames(root / "frames.json")
    # Preserve the precision floor of epoch-valued clocks after rebasing to zero.
    quantization = float(np.max(np.abs(np.spacing([f.motion_time_s for f in frames]))))
    for declaration in descriptor["adcs"].values():
        path = safe_bundle_file(root, declaration["path"], label="ADC artifact")
        headers = preflight_npz(path)
        if "times" in headers:
            require_array(headers, "times", dtype_kinds=frozenset({"i", "u", "f"}))
            with np.load(path, allow_pickle=False) as archive:
                timestamps = np.asarray(archive["times"], dtype=float)
            if timestamps.size and np.all(np.isfinite(timestamps)):
                quantization = max(quantization, float(np.max(np.abs(np.spacing(timestamps)))))
    tolerance = sensor.timestamp_tolerance_s
    if tolerance is None:
        tolerance = max(1e-9, 0.01 * sensor.fmcw.slow_time_interval)
    if 4 * quantization > tolerance:
        sensor = replace(sensor, timestamp_tolerance_s=4 * quantization)
    if sensor.fmcw.tx_schedule == "tdm":
        if sensor.tdm_tx_order is None and not any(
            (sensor.metadata or {}).get(k) is not None for k in ("tx_to_enable", "tdm_tx_order")
        ):
            raise ValueError("New TDM bundles require an explicit fmcw.tdm_tx_order")
        stored = sensor.to_sensor().hardware
        metadata = stored.board_metadata
        channel_map = tuple(
            zip(
                np.asarray(metadata["physical_tx_indices"])[stored.virtual_tx_indices()].tolist(),
                np.asarray(metadata["physical_rx_indices"])[stored.virtual_rx_indices()].tolist(),
            )
        )
        sensor = replace(
            sensor, tdm_tx_order=tuple(sensor.slot_order().tolist()), channel_map=channel_map
        )
    canonical = {**original, **sensor.to_json()}
    canonical["fmcw"] = {**original.get("fmcw", {}), **canonical["fmcw"]}
    canonical["fmcw"].pop("tdm_enabled", None)
    canonical.pop("tdm_enabled", None)
    features = set(descriptor.get("required_features", [])) | required_bundle_features(
        descriptor, sensor
    )
    descriptor["schema_version"] = 3
    if features:
        descriptor["required_features"] = sorted(features)
    from .scene import merge_environment
    from .adc import (
        adc_conventions,
        build_adc_artifact,
        load_adc_npz,
        save_adc_npz,
        validate_bundle_adc,
    )

    merge_environment(root, descriptor)
    preparation = (
        read_json(root / "preparation.json") if (root / "preparation.json").is_file() else {}
    )
    for declaration in descriptor["adcs"].values():
        path = safe_bundle_file(root, declaration["path"], label="ADC artifact")
        with np.load(path, allow_pickle=False) as archive:
            embedded = "metadata_json" in archive.files
        if embedded:
            existing = load_adc_npz(path)
            validate_bundle_adc(existing, sensor=sensor, frames=frames, declaration=declaration)
            metadata = {**existing.metadata, **adc_conventions()}
            if metadata != existing.metadata:
                save_adc_npz(path, replace(existing, metadata=metadata))
            continue
        adc, times = load_adc(
            path, allowed_ndim=(3, 4) if declaration["origin"] == "background" else (4,)
        )
        standalone = build_adc_artifact(
            adc, times, sensor=sensor, frames=frames, artifact=declaration
        )
        if (
            declaration["origin"] != "background"
            and "source_adc_timestamp_origin_s" in preparation
        ):
            source_origin = preparation["source_adc_timestamp_origin_s"]
            standalone = replace(
                standalone,
                metadata={
                    **standalone.metadata,
                    "source_timestamp_origin_s": source_origin,
                    "timestamp_source": (
                        "nominal_waveform" if source_origin is None else "provided"
                    ),
                },
            )
        save_adc_npz(path, standalone)
    (root / "sensor.json").write_text(json.dumps(canonical, indent=2, allow_nan=False) + "\n")
    (root / "bundle.json").write_text(json.dumps(descriptor, indent=2, allow_nan=False) + "\n")
    return descriptor


def publish_staged_directory(
    staged: Path, output: Path, *, force: bool = False, ownership_check=None
) -> None:
    """Publish a checked directory, retaining the previous output for rollback."""
    output = Path(output)
    if output.is_symlink():
        raise ValueError("Bundle output must not be a symlink")
    backup = None
    reserved = False
    container = Path(mkdtemp(prefix=f".{output.name}.backup-", dir=output.parent))
    try:
        try:
            output.mkdir()
            reserved = True
        except FileExistsError:
            if not force:
                raise FileExistsError(f"{output} exists; use --force to replace it")
            if not output.is_dir() or not (output / "bundle.json").is_file():
                raise ValueError("Refusing to replace a directory that is not a bundle")
            if ownership_check is not None and not ownership_check(output):
                raise ValueError("Refusing to replace a bundle not owned by this adapter")
            backup = container / "previous"
            os.replace(output, backup)
            if ownership_check is not None and not ownership_check(backup):
                raise ValueError("Bundle ownership changed during publication")
            output.mkdir()
            reserved = True
        os.replace(staged, output)
        if backup is not None:
            shutil.rmtree(backup)
    except BaseException:
        if reserved and output.is_dir():
            try:
                output.rmdir()
            except OSError:
                pass
        if backup is not None and backup.exists() and not output.exists():
            os.replace(backup, output)
        raise
    finally:
        # Keep a recoverable previous bundle if a concurrent writer prevented
        # rollback. Never clean up the only remaining copy of the old output.
        if not any(container.iterdir()):
            container.rmdir()


class BundleWriter:
    """Stage files, normalize metadata, check, then publish a directory or ZIP.

    With no output path, ``to_bytes()`` returns an in-memory ZIP suitable for
    GUI downloads. The file-writing methods intentionally resemble ZipFile.
    Exceptions leave the destination untouched. Writers must be used as
    context managers so staging is always cleaned up.
    """

    def __init__(self, output: str | Path | None = None, *, force: bool = False):
        self.output = None if output is None else Path(output).expanduser().absolute()
        self.force = force
        self._archive = None
        self.report = None

    @staticmethod
    def publish_directory(
        staged: str | Path, output: str | Path, *, force=False, ownership_check=None
    ) -> dict:
        """Finish an adapter-owned staging tree without copying its large ADC."""
        staged, output = Path(staged), Path(output)
        canonicalize_directory(staged)
        report = _check_prepared_directory(staged)
        from mmWaveRadar.provenance import write_bundle_provenance

        write_bundle_provenance(staged)
        publish_staged_directory(staged, output, force=force, ownership_check=ownership_check)
        return {**report, "path": str(output)}

    def __enter__(self):
        parent = None if self.output is None else self.output.parent
        if parent is not None:
            parent.mkdir(parents=True, exist_ok=True)
        self._temporary = TemporaryDirectory(prefix=".hermes-bundle-", dir=parent)
        self.root = Path(self._temporary.name) / "bundle"
        self.root.mkdir()
        return self

    def _destination(self, name: str) -> Path:
        result = safe_bundle_destination(self.root, name, label="Unsafe bundle path")
        result.parent.mkdir(parents=True, exist_ok=True)
        return result

    def writestr(self, name: str, payload: str | bytes) -> None:
        if self.report is not None:
            raise ValueError("Bundle writer has already finished")
        path = self._destination(name)
        if path.exists():
            raise ValueError(f"Duplicate bundle path: {name}")
        path.write_bytes(payload.encode("utf-8") if isinstance(payload, str) else payload)

    def write_json(self, name: str, value) -> None:
        self.writestr(name, json.dumps(value, indent=2, allow_nan=False) + "\n")

    def write_npz(self, name: str, **arrays) -> None:
        stream = BytesIO()
        for key, value in arrays.items():
            if np.asarray(value).dtype.hasobject:
                raise ValueError(f"NPZ {key} cannot contain Python objects")
        np.savez_compressed(stream, **arrays)
        self.writestr(name, stream.getvalue())

    def copy_file(self, source: str | Path, name: str) -> None:
        source = Path(source)
        if source.is_symlink() or not source.is_file():
            raise ValueError(f"Input must be a regular file: {source}")
        target = self._destination(name)
        if target.exists():
            raise ValueError(f"Duplicate bundle path: {name}")
        shutil.copyfile(source, target)

    def add_scene(
        self,
        source: str | Path,
        *,
        preserve_layout: bool = False,
        xml_payload: bytes | None = None,
        validate_only: bool = False,
    ) -> dict:
        """Copy a local XML/OBJ/MTL asset graph and rewrite its references.

        Referenced files must remain within the source scene directory. XML
        includes and remote URLs are unsupported. Content-addressed names
        avoid collisions and avoid embedding absolute source paths. With
        preserve_layout, XML is stored as scene/scene.xml and its asset hierarchy
        is retained. xml_payload can supply the original XML before runtime
        filename resolution. validate_only checks the same dependency graph
        without writing files.
        """
        from .scene_assets import collect_scene_assets

        descriptor, files = collect_scene_assets(
            source,
            preserve_layout=preserve_layout,
            xml_payload=xml_payload,
            include_data=not validate_only,
        )
        if validate_only:
            return descriptor
        for name, payload in files.items():
            existing = self.root / name
            if not existing.exists():
                self.writestr(name, payload)
            elif existing.read_bytes() != payload:
                raise ValueError("Scene asset name collision")
        return descriptor

    def finish(self) -> dict:
        if self.report is not None:
            return self.report
        canonicalize_directory(self.root)
        report = _check_prepared_directory(self.root)
        from mmWaveRadar.provenance import write_bundle_provenance

        write_bundle_provenance(self.root)
        if self.output is None or self.output.suffix.lower() == ".zip":
            stream = BytesIO()
            with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as archive:
                for path in sorted(self.root.rglob("*")):
                    if path.is_file():
                        archive.write(path, path.relative_to(self.root).as_posix())
            self._archive = stream.getvalue()
            if self.output is not None:
                if self.output.is_symlink():
                    raise ValueError("Output must not be a symlink")
                temporary = Path(self._temporary.name) / "output.zip"
                temporary.write_bytes(self._archive)
                publish(temporary, self.output, force=self.force)
        else:
            publish_staged_directory(self.root, self.output, force=self.force)
        self.report = report
        return self.report

    def to_bytes(self) -> bytes:
        self.finish()
        if self._archive is None:
            raise ValueError("Directory writers do not retain an in-memory ZIP")
        return self._archive

    def __exit__(self, kind, value, traceback):
        try:
            if kind is None:
                self.finish()
        finally:
            self._temporary.cleanup()
