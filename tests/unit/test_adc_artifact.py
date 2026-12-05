# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Wireless System Research Group, McMaster University

"""Standalone timing, v3 migration, and lossless MATLAB interchange."""

from dataclasses import replace
import json
import shutil
import errno
import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.io import loadmat

from bundle_prepare import Bundle, BundleSensorConfig, BundleWriter, load_adc_npz
from bundle_prepare.adc import ADCArtifact, build_adc_artifact, save_adc_npz
from bundle_prepare.contract import make_bundle_descriptor
from bundle_prepare.integrity import check_bundle_integrity
from bundle_prepare.matlab import adc_npz_to_mat, main


@pytest.fixture
def standalone(tmp_path):
    sensor = BundleSensorConfig.from_mapping(
        {
            "array": {
                "tx_positions_m": [[0, 0, 0], [0, 0.0025, 0], [0, 0.005, 0]],
                "rx_positions_m": [[0, 0, 0], [0, 0.0075, 0]],
                "phase_signs": [1, -1, 1, -1, 1, -1],
            },
            "fmcw": {
                "carrier_frequency_hz": 60e9,
                "carrier_reference": "first_adc_sample",
                "slope_hz_per_s": 30e12,
                "sampling_frequency_hz": 1e6,
                "chirp_duration_s": 40e-6,
                "chirp_repetition_time_s": 60e-6,
                "adc_start_time_s": 2e-6,
                "frame_period_s": 0.01,
                "num_adc_samples": 5,
                "num_chirps_per_frame": 3,
                "num_tx": 3,
                "tx_schedule": "tdm",
                "tdm_tx_order": [2, 1, 0],
            },
            "tx_indices_zero_based": [0, 2],
            "channel_map": [[0, 1], [2, 1], [0, 0], [2, 0]],
            "adc_units": "V",
            "metadata": {"a-b": "preserved", "long_field_" + "x" * 70: [1, 2]},
        }
    )
    adc = (np.arange(120).reshape(2, 3, 5, 4) * (1 + 2j)).astype(np.complex64)
    output = tmp_path / "bundle"
    descriptor = make_bundle_descriptor(
        primary_origin="simulation",
        background_path="background.npz",
        environment="environment.json",
    )
    descriptor["adcs"]["primary"]["solver"] = "po"
    descriptor["adcs"]["rt"] = {"path": "rt.npz", "origin": "simulation", "solver": "rt"}
    with BundleWriter(output) as writer:
        writer.write_json("bundle.json", descriptor)
        writer.write_json("sensor.json", sensor.to_json())
        writer.write_json("frames.json", [{"motion_time_s": 0.4}, {"motion_time_s": 0.41}])
        writer.write_npz("radar_adc.npz", adc=adc)
        writer.write_npz("rt.npz", adc=2 * adc)
        writer.write_npz("background.npz", adc=adc[0])
        writer.writestr("scene.xml", '<scene version="2.1.0"/>')
        writer.write_json(
            "environment.json",
            {
                "scene_path": "scene.xml",
                "human_position_m": [1, 2, 3],
                "human_yaw_deg": 30,
                "motion_coordinate_settings": {"up_axis": "+z", "forward_axis": "+x"},
                "target_anchor_m": [1, 2, 3],
                "coordinate_system": "world",
                "scene_source": "synthetic-room",
                "metadata": {"source": "test"},
                "extension": {"anything": 3},
            },
        )
    return output, adc


def test_v3_merge_and_all_adc_artifacts_are_self_contained(standalone, tmp_path, monkeypatch):
    output, adc = standalone
    descriptor = json.loads((output / "bundle.json").read_text())
    assert descriptor["schema_version"] == 3
    assert "environment" not in descriptor and not (output / "environment.json").exists()
    assert descriptor["scene"]["file"] == "scene.xml"
    assert descriptor["scene"]["metadata"] == {
        "coordinate_system": "world",
        "extension": {"anything": 3},
    }
    assert descriptor["motion"]["placement"] == {"position_m": [1, 2, 3], "yaw_deg": 30}
    assert descriptor["motion"]["coordinate_settings"] == {
        "up_axis": "+z",
        "forward_axis": "+x",
    }
    assert descriptor["target"]["anchor_m"] == [1, 2, 3]
    assert "motion_coordinate_settings" not in descriptor["provenance"]["scene"]
    assert descriptor["provenance"]["scene"]["scene_source"] == "synthetic-room"
    assert check_bundle_integrity(output)["valid"]
    loaded = Bundle.load(output)
    assert loaded.motion_placement == descriptor["motion"]["placement"]
    assert loaded.scene_metadata == descriptor["scene"]["metadata"]
    detached = tmp_path / "detached"
    detached.mkdir()
    for item in ("radar_adc.npz", "rt.npz", "background.npz"):
        shutil.copyfile(output / item, detached / item)
    shutil.rmtree(output)
    monkeypatch.setattr(
        BundleSensorConfig,
        "full_hardware",
        lambda *args: pytest.fail("Standalone reading must not use a board catalog"),
    )
    for name, multiplier in (("radar_adc.npz", 1), ("rt.npz", 2), ("background.npz", 1)):
        item = load_adc_npz(detached / name)
        assert item.metadata["adc_units"] == "V"
        coordinates = item.metadata["coordinate_system"]
        assert coordinates["positive_axes"] == {
            "x": "forward_boresight",
            "y": "left",
            "z": "up",
        }
        assert coordinates["array_columns"]["virtual_positions_lambda"] == ["y", "z"]
        assert item.metadata["phase_convention"]["spatial_phase_sign"] == -1
        np.testing.assert_array_equal(
            item.adc, multiplier * (adc[0] if name == "background.npz" else adc)
        )
        if name == "background.npz":
            assert "frame_motion_times_s" not in item.arrays
            assert item.metadata["timestamp_source"] == "nominal_waveform"


@pytest.mark.parametrize("azimuth_deg,elevation_deg", [(-20, -15), (-20, 15), (20, -15), (20, 15)])
def test_detached_adc_definitions_recover_angle_signs(
    tmp_path, monkeypatch, azimuth_deg, elevation_deg
):
    from mmWaveRadar.simulation.point_targets import (
        PointTarget,
        synthesize_virtual_center_point_targets,
    )

    wavelength = 299792458.0 / 60e9
    sensor = BundleSensorConfig.from_mapping(
        {
            "array": {
                "tx_positions_m": [[0, 0, 0]],
                "rx_positions_m": (
                    wavelength * np.array([[0, 0, 0], [0, 0.5, 0], [0, 0, 0.5], [0, 0.5, 0.5]])
                ).tolist(),
                "phase_signs": [1, -1, 1, -1],
            },
            "channel_map": [[0, 2], [0, 0], [0, 3], [0, 1]],
            "fmcw": {
                "carrier_frequency_hz": 60e9,
                "carrier_reference": "first_adc_sample",
                "slope_hz_per_s": 1e12,
                "sampling_frequency_hz": 1e6,
                "chirp_duration_s": 40e-6,
                "chirp_repetition_time_s": 60e-6,
                "frame_period_s": 0.01,
                "num_adc_samples": 8,
                "num_chirps_per_frame": 1,
                "num_tx": 1,
                "tx_schedule": "simultaneous",
            },
        }
    )
    generated = synthesize_virtual_center_point_targets(
        sensor.to_sensor().hardware,
        sensor.fmcw,
        [PointTarget(range_m=3, azimuth_deg=azimuth_deg, elevation_deg=elevation_deg)],
    )
    path = tmp_path / "detached.npz"
    save_adc_npz(
        path,
        build_adc_artifact(
            generated.adc[None, None],
            None,
            sensor=sensor,
            frames=[SimpleNamespace(motion_time_s=0)],
            artifact={"path": path.name, "origin": "simulation", "solver": "po"},
        ),
    )
    monkeypatch.setattr(
        BundleSensorConfig,
        "full_hardware",
        lambda *args: pytest.fail("Angle reconstruction must not consult the board catalog"),
    )
    capture = load_adc_npz(path)
    axes = capture.metadata["coordinate_system"]
    assert axes["handedness"] == "right" and axes["angle_units"] == "radians"
    assert axes["positive_axes"]["y"] == "left"
    assert axes["positive_axes"]["z"] == "up"
    assert axes["azimuth"] == "atan2(y,x)"
    assert axes["elevation"] == "atan2(z,sqrt(x*x+y*y))"
    columns = axes["array_columns"]["virtual_positions_lambda"]
    positions = capture.arrays["virtual_positions_lambda"][
        :, [columns.index("y"), columns.index("z")]
    ]
    azimuth, elevation = np.meshgrid(
        np.deg2rad(np.arange(-40, 41, 5)), np.deg2rad(np.arange(-30, 31, 5))
    )
    directions = np.stack([np.sin(azimuth) * np.cos(elevation), np.sin(elevation)], axis=-1)
    sign = capture.metadata["phase_convention"]["spatial_phase_sign"]
    steering = np.exp(sign * 2j * np.pi * (positions @ directions.reshape(-1, 2).T))
    snapshot = capture.adc[0, 0, 0] * capture.arrays["channel_phase_signs"]
    peak = np.argmax(np.abs(steering.conj().T @ snapshot))
    assert np.rad2deg(azimuth.ravel()[peak]) == pytest.approx(azimuth_deg)
    assert np.rad2deg(elevation.ravel()[peak]) == pytest.approx(elevation_deg)
    # A positive slope/delay has positive fast-time phase after tx*conj(rx).
    phase_step = capture.adc[0, 0, 1] / capture.adc[0, 0, 0]
    expected = np.exp(
        2j * np.pi * sensor.fmcw.slope * (6 / 299792458.0) / sensor.fmcw.sampling_frequency
    )
    np.testing.assert_allclose(phase_step, expected, atol=1e-12)


def test_writer_enriches_earlier_v1_adc_metadata_without_changing_samples(standalone):
    from bundle_prepare.writer import canonicalize_directory

    output, _ = standalone
    originals = {}
    for name in ("radar_adc.npz", "rt.npz", "background.npz"):
        item = load_adc_npz(output / name)
        originals[name] = item.adc.copy()
        metadata = dict(item.metadata)
        metadata.pop("coordinate_system")
        metadata.pop("phase_convention")
        save_adc_npz(output / name, replace(item, metadata=metadata))
        assert load_adc_npz(output / name).metadata["schema_version"] == 1
    canonicalize_directory(output)
    for name, samples in originals.items():
        item = load_adc_npz(output / name)
        assert item.metadata["coordinate_system"]["positive_axes"]["y"] == "left"
        assert item.metadata["phase_convention"]["spatial_phase_sign"] == -1
        np.testing.assert_array_equal(item.adc, samples)


@pytest.mark.parametrize("field", ["coordinate_system", "phase_convention"])
def test_conflicting_standalone_convention_definitions_are_rejected(standalone, field):
    path = standalone[0] / "radar_adc.npz"
    original = load_adc_npz(path)
    metadata = {**original.metadata, field: {"conflicting": "definition"}}
    save_adc_npz(path, replace(original, metadata=metadata))
    with pytest.raises(ValueError, match=field):
        load_adc_npz(path)


def test_legacy_motion_coordinate_conflict_is_rejected(tmp_path):
    from bundle_prepare.scene import merge_environment

    path = tmp_path / "environment.json"
    path.write_text(json.dumps({"motion_coordinate_settings": {"up_axis": "+y"}}))
    descriptor = {
        "environment": path.name,
        "motion": {"coordinate_settings": {"up_axis": "+z"}},
    }
    with pytest.raises(ValueError, match="motion.coordinate_settings"):
        merge_environment(tmp_path, descriptor)
    assert path.exists()


def test_tdm_subset_uses_full_schedule_and_adc_start_delay(standalone):
    item = load_adc_npz(standalone[0] / "radar_adc.npz")
    a = item.arrays
    np.testing.assert_allclose(a["channel_time_offsets_s"], [120e-6, 0, 120e-6, 0])
    np.testing.assert_allclose(a["times"], [[0, 180e-6, 360e-6], [0.01, 0.01018, 0.01036]])
    np.testing.assert_allclose(a["sample_offsets_s"], 2e-6 + np.arange(5) * 1e-6)
    np.testing.assert_array_equal(a["channel_map"], [[0, 1], [2, 1], [0, 0], [2, 0]])
    np.testing.assert_array_equal(a["channel_phase_signs"], [-1, -1, 1, 1])
    wavelength = 299792458.0 / item.metadata["sensor"]["fmcw"]["carrier_frequency_hz"]
    expected_virtual = (
        a["tx_positions_m"][a["channel_map"][:, 0], 1:]
        + a["rx_positions_m"][a["channel_map"][:, 1], 1:]
    ) / wavelength
    np.testing.assert_allclose(a["virtual_positions_lambda"], expected_virtual)
    np.testing.assert_array_equal(a["frame_motion_times_s"], [0.4, 0.41])
    # Channel 0 is TX0's third slot, even though only TX0/TX2 were stored.
    sample_time = a["times"][1, 2] + a["channel_time_offsets_s"][0] + a["sample_offsets_s"][4]
    assert sample_time == pytest.approx(0.010486)


@pytest.mark.parametrize(
    "field",
    [
        "channel_time_offsets_s",
        "sample_offsets_s",
        "times",
        "channel_phase_signs",
        "frame_motion_times_s",
    ],
)
def test_corrupt_standalone_timing_and_channels_are_rejected(standalone, field):
    path = standalone[0] / "radar_adc.npz"
    original = load_adc_npz(path)
    arrays = dict(original.arrays)
    arrays[field] = arrays[field].copy()
    arrays[field].flat[-1] += 1
    save_adc_npz(path, replace(original, arrays=arrays))
    with pytest.raises(ValueError):
        load_adc_npz(path)


def test_bundle_rejects_conflicting_embedded_sensor(standalone):
    output = standalone[0]
    sensor = json.loads((output / "sensor.json").read_text())
    sensor["fmcw"]["slope_hz_per_s"] *= 2
    (output / "sensor.json").write_text(json.dumps(sensor))
    with pytest.raises(ValueError, match="disagrees with the bundle"):
        Bundle.load(output)


def test_unknown_adc_schema_is_rejected_before_reading_samples(standalone, monkeypatch):
    from bundle_prepare import adc as module

    path = standalone[0] / "radar_adc.npz"
    original = load_adc_npz(path)
    save_adc_npz(path, replace(original, metadata={**original.metadata, "schema_version": 999}))
    monkeypatch.setattr(
        module,
        "load_adc",
        lambda *args, **kwargs: pytest.fail(
            "Unsupported metadata must be rejected before ADC allocation"
        ),
    )
    with pytest.raises(ValueError, match="Unsupported ADC metadata schema"):
        load_adc_npz(path)


def test_epoch_clock_precision_and_source_origin_survive_rebasing(standalone, tmp_path):
    source = load_adc_npz(standalone[0] / "radar_adc.npz")
    sensor = dict(source.metadata["sensor"])
    sensor["fmcw"] = {
        **sensor["fmcw"],
        "chirp_repetition_time_s": 1e-6,
        "chirp_duration_s": 0.9e-6,
        "sampling_frequency_hz": 10e6,
        "adc_start_time_s": 0.1e-6,
    }
    epoch = 1_700_000_000.0
    times = epoch + np.array([[0, 3e-6, 6e-6], [0.01, 0.010003, 0.010006]])
    output = tmp_path / "epoch"
    with BundleWriter(output) as writer:
        writer.write_json("bundle.json", make_bundle_descriptor(primary_origin="measurement"))
        writer.write_json("sensor.json", sensor)
        writer.write_json("frames.json", [{"motion_time_s": 0.4}, {"motion_time_s": 0.41}])
        writer.write_npz("radar_adc.npz", adc=source.adc, times=times)
    result = load_adc_npz(output / "radar_adc.npz")
    assert result.metadata["source_timestamp_origin_s"] == epoch
    assert result.metadata["sensor"]["timestamp_tolerance_s"] >= 4 * np.spacing(epoch)
    np.testing.assert_array_equal(result.times, times - epoch)
    assert Bundle.load(output).num_frames == 2


def test_preparation_preserves_background_clock(standalone, tmp_path):
    from bundle_prepare.cli import prepare_from_config

    source = standalone[0]
    adc = standalone[1]
    clock = 12.0 + np.arange(3) * 180e-6
    np.savez(tmp_path / "background.npz", adc=adc[0], times=clock)
    config = tmp_path / "prepare.json"
    config.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "adc": str(source / "radar_adc.npz"),
                "sensor": str(source / "sensor.json"),
                "frames": str(source / "frames.json"),
                "background_adc": "background.npz",
                "output": "prepared",
            }
        )
    )
    prepare_from_config(config)
    background = load_adc_npz(tmp_path / "prepared" / "background_adc.npz")
    assert background.metadata["timestamp_source"] == "provided"
    assert background.metadata["source_timestamp_origin_s"] == 12.0
    np.testing.assert_array_equal(background.times, clock - clock[0])
    assert "frame_motion_times_s" not in background.arrays


@pytest.mark.parametrize("shape", [(2, 3, 5, 4), (1, 3, 5, 1)])
def test_mat5_round_trip_preserves_complex_axes_and_metadata(standalone, tmp_path, shape):
    original = load_adc_npz(standalone[0] / "radar_adc.npz")
    if shape[-1] == 1:
        a = dict(original.arrays)
        a["adc"] = a["adc"][:1, :, :, :1]
        a["times"] = a["times"][:1]
        for name in (
            "frame_start_times_s",
            "frame_motion_times_s",
            "channel_map",
            "virtual_positions_lambda",
            "channel_phase_signs",
            "channel_time_offsets_s",
        ):
            a[name] = a[name][:1]
        sensor = dict(
            original.metadata["sensor"],
            channel_map=a["channel_map"].tolist(),
            tx_indices_zero_based=[0],
            rx_indices_zero_based=[1],
        )
        m = dict(original.metadata, shape=list(shape), sensor=sensor)
        original = ADCArtifact(a, m)
    source = tmp_path / "standalone.npz"
    save_adc_npz(source, original)
    output = adc_npz_to_mat(source)
    result = loadmat(output, struct_as_record=False, squeeze_me=False)
    assert result["adc"].shape == shape
    assert result["adc"].dtype == original.adc.dtype
    np.testing.assert_array_equal(result["adc"], original.adc)
    for name in (
        "times",
        "channel_map",
        "sample_offsets_s",
        "channel_time_offsets_s",
        "frame_motion_times_s",
    ):
        np.testing.assert_array_equal(
            result[name],
            (
                original.arrays[name].reshape(-1, 1)
                if original.arrays[name].ndim == 1
                else original.arrays[name]
            ),
        )
    assert json.loads(result["metadata_json"].item()) == original.metadata
    assert result["metadata"][0, 0].sensor[0, 0].fmcw[0, 0].num_tx.item() == 3
    coordinates = result["metadata"][0, 0].coordinate_system[0, 0]
    assert coordinates.positive_axes[0, 0].y.item() == "left"
    assert result["metadata"][0, 0].phase_convention[0, 0].spatial_phase_sign.item() == -1
    np.testing.assert_array_equal(result["adc_shape"].ravel(), shape)


@pytest.mark.parametrize("empty_metadata", [False, True])
def test_mat73_and_auto_large_path_round_trip(standalone, tmp_path, monkeypatch, empty_metadata):
    hdf5storage = pytest.importorskip("hdf5storage")
    from bundle_prepare import matlab

    monkeypatch.setattr(matlab, "_MAT5_MAX_VARIABLE_BYTES", 1)
    source = standalone[0] / "radar_adc.npz"
    if empty_metadata:
        original = load_adc_npz(source)
        sensor = {**original.metadata["sensor"], "metadata": {}}
        source = tmp_path / "empty-metadata.npz"
        save_adc_npz(source, replace(original, metadata={**original.metadata, "sensor": sensor}))
    output = adc_npz_to_mat(source, tmp_path / "v73.mat")
    result = hdf5storage.loadmat(output)
    original = load_adc_npz(source)
    np.testing.assert_array_equal(result["adc"], original.adc)
    np.testing.assert_array_equal(result["channel_map"], original.arrays["channel_map"])
    np.testing.assert_array_equal(
        result["virtual_positions_lambda"], original.arrays["virtual_positions_lambda"]
    )
    assert result["adc"].dtype == original.adc.dtype
    for name in ("times", "sample_offsets_s", "channel_time_offsets_s", "frame_motion_times_s"):
        np.testing.assert_array_equal(
            result[name],
            (
                original.arrays[name].reshape(-1, 1)
                if original.arrays[name].ndim == 1
                else original.arrays[name]
            ),
        )
    assert json.loads("".join(result["metadata_json"].ravel().tolist())) == original.metadata
    assert result["metadata_json"].shape[0] == 1  # MATLAB character row, not a column.
    assert output.read_bytes().startswith(b"MATLAB 7.3 MAT-file")
    with pytest.raises(ValueError, match="size limit"):
        adc_npz_to_mat(source, tmp_path / "too-large.mat", format="5")


def test_converter_cli_protects_outputs_and_rejects_bare_legacy_npz(standalone, tmp_path):
    source = standalone[0] / "radar_adc.npz"
    output = tmp_path / "result.mat"
    assert main([str(source), str(output)]) == 0
    previous = output.read_bytes()
    with pytest.raises(FileExistsError):
        adc_npz_to_mat(source, output)
    assert output.read_bytes() == previous
    assert main([str(source), str(output), "--force", "--max-array-gib", "4"]) == 0
    with pytest.raises(ValueError, match="source NPZ"):
        adc_npz_to_mat(source, source, force=True)
    np.savez(tmp_path / "bare.npz", adc=standalone[1])
    with pytest.raises(ValueError, match="metadata_json"):
        adc_npz_to_mat(tmp_path / "bare.npz")


@pytest.mark.parametrize("code", [errno.EPERM, errno.EOPNOTSUPP, errno.ENOSYS])
def test_converter_publishes_without_hard_link_support(standalone, tmp_path, monkeypatch, code):
    from bundle_prepare import matlab

    def unsupported_link(*_args):
        raise OSError(code, "Hard links unsupported")

    monkeypatch.setattr(matlab.os, "link", unsupported_link)
    output = adc_npz_to_mat(standalone[0] / "radar_adc.npz", tmp_path / "output.mat")
    np.testing.assert_array_equal(loadmat(output)["adc"], standalone[1])


def test_hard_link_fallback_does_not_overwrite_concurrent_output(
    standalone, tmp_path, monkeypatch
):
    from bundle_prepare import matlab

    output = tmp_path / "competing.mat"
    real_savemat = matlab.savemat

    def competing_save(*args, **kwargs):
        real_savemat(*args, **kwargs)
        output.write_bytes(b"another converter owns this file")

    def unsupported_link(*_args):
        raise OSError(errno.EOPNOTSUPP, "Hard links unsupported")

    monkeypatch.setattr(matlab, "savemat", competing_save)
    monkeypatch.setattr(matlab.os, "link", unsupported_link)
    with pytest.raises(FileExistsError):
        adc_npz_to_mat(standalone[0] / "radar_adc.npz", output)
    assert output.read_bytes() == b"another converter owns this file"


def test_hard_link_fallback_cleans_failed_reservation(standalone, tmp_path, monkeypatch):
    from bundle_prepare import matlab

    def unsupported_link(*_args):
        raise OSError(errno.EOPNOTSUPP, "Hard links unsupported")

    def failed_replace(*_args):
        raise OSError(errno.EIO, "Simulated rename failure")

    monkeypatch.setattr(matlab.os, "link", unsupported_link)
    monkeypatch.setattr(matlab.os, "replace", failed_replace)
    output = tmp_path / "failed.mat"
    with pytest.raises(OSError, match="rename failure"):
        adc_npz_to_mat(standalone[0] / "radar_adc.npz", output)
    assert not output.exists()


def test_standalone_converter_stage_runs_with_simulator_imports_forbidden(standalone, tmp_path):
    import build_adc_converter

    stage = tmp_path / "independent-converter"
    build_adc_converter.stage_converter(stage)
    metadata = (stage / "pyproject.toml").read_text()
    assert 'dependencies = ["numpy>=1.26", "scipy>=1.14.1"]' in metadata
    assert not any(name in metadata for name in ["sionna", "mitsuba", "drjit", "matplotlib"])
    script = """
import sys, importlib.abc
from pathlib import Path
class NoSimulator(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'mmWaveRadar', 'bundle_prepare', 'sionna', 'mitsuba', 'drjit', 'panel', 'matplotlib', 'torch'}:
            raise AssertionError('Unexpected simulator dependency: ' + fullname)
sys.meta_path.insert(0, NoSimulator())
from hermes_adc import load_adc_npz, adc_npz_to_mat
artifact = load_adc_npz(sys.argv[1])
assert artifact.metadata['coordinate_system']['positive_axes']['y'] == 'left'
output = adc_npz_to_mat(sys.argv[1], sys.argv[2])
assert output.is_file()
"""
    environment = dict(os.environ, PYTHONPATH=str(stage), PYTHONDONTWRITEBYTECODE="1")
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            str(standalone[0] / "radar_adc.npz"),
            str(tmp_path / "standalone.mat"),
        ],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
