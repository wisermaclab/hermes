# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Wireless System Research Group, McMaster University

"""Room views keep geometry fixed as the radar pose and playback frame change."""

from types import SimpleNamespace

import numpy as np
import pytest

go = pytest.importorskip("plotly.graph_objects")

from mmWaveRadar.geometry import rotation_matrix
from mmWaveRadar.gui.app import _human_room_scene_figure, _update_human_room_scene_frame
from mmWaveRadar.targets import MeshSequence


def preview():
    vertices = np.array([[1, -0.2, -0.1], [1, 0.2, -0.1], [1, 0, 0.1]], dtype=np.float32)
    return SimpleNamespace(
        room_boxes=({"id": "floor", "translate": (2, 0, -0.1), "scale": (4, 4, 0.1)},),
        mesh_sequence=MeshSequence(
            vertices=np.stack((vertices, vertices + [0.2, 0.1, 0])),
            faces=np.array([[0, 1, 2]], dtype=np.uint32),
            times=np.array([0.0, 0.1]),
        ),
        scene_source_name="room.xml",
        source_name="motion.npz",
    )


def xyz(trace):
    return np.column_stack((trace.x, trace.y, trace.z)).astype(float)


def test_room_human_radar_and_diagnostic_rays_share_the_same_display_frame():
    motion = preview()
    diagnostics = SimpleNamespace(
        po=None,
        rt=SimpleNamespace(
            segment_starts_m=np.array([[0.5, -0.3, 0.6], [1, 0, 0]]),
            segment_ends_m=np.array([[1, 0, 0], [0.5, -0.3, 0.6]]),
        ),
    )
    position, orientation = (0.5, -0.3, 0.6), (30, -15, 20)
    args = dict(
        frame_index=0,
        radar_position_m=position,
        radar_orientation_deg=orientation,
        diagnostics=diagnostics,
        plot_template="plotly_dark",
    )
    world = _human_room_scene_figure(motion, go, **args)
    radar = next(t for t in world.data if t.name == "Radar")
    np.testing.assert_allclose(xyz(radar), [position], atol=1e-12)
    direction = next(t for t in world.data if t.name == "Radar boresight")
    boresight = np.asarray(position) + 0.55 * rotation_matrix(orientation, degrees=True)[:, 0]
    np.testing.assert_allclose(xyz(direction), [position, boresight], atol=1e-12)
    rays = next(t for t in world.data if t.name == "Top target-touching RT rays")
    np.testing.assert_allclose(xyz(rays)[:2], [position, [1, 0, 0]])
    floor = next(t for t in world.data if t.name == "Below-floor vertices")
    assert "Floor penetration: 10.00 cm" in floor.meta["floor_status"]


def test_playback_retains_world_coordinates_and_room_based_floor_checks():
    motion = preview()
    position, orientation = (0.5, -0.3, 0.6), (30, -15, 20)
    figure = _human_room_scene_figure(
        motion,
        go,
        frame_index=0,
        radar_position_m=position,
        radar_orientation_deg=orientation,
        plot_template="plotly_dark",
    )
    camera = figure.layout.scene.camera.to_plotly_json()
    assert _update_human_room_scene_frame(figure, motion, frame_index=1, update_title=False)
    mesh = next(t for t in figure.data if t.name == "Human mesh")
    vertices = motion.mesh_sequence.vertices_at(0.1)
    np.testing.assert_allclose(xyz(mesh), vertices)
    floor = next(t for t in figure.data if t.name == "Below-floor vertices")
    np.testing.assert_allclose(xyz(floor), vertices[:2])
    assert "Floor penetration: 10.00 cm" in floor.meta["floor_status"]
    assert figure.layout.scene.camera.to_plotly_json() == camera


def test_room_view_keeps_geometry_and_axes_fixed_while_radar_moves_and_rotates():
    motion = preview()
    args = dict(frame_index=0, plot_template="plotly_dark")
    original = _human_room_scene_figure(motion, go, **args)
    moved = _human_room_scene_figure(
        motion,
        go,
        radar_position_m=(2, 0, 0),
        radar_orientation_deg=(90, 0, 90),
        **args,
    )
    for before, after in zip(original.data, moved.data):
        if before.name not in ("Radar", "Radar boresight"):
            np.testing.assert_allclose(xyz(after), xyz(before), equal_nan=True)
    for axis in "xyz":
        before, after = (getattr(f.layout.scene, f"{axis}axis") for f in (original, moved))
        assert before.range == after.range
        assert after.title.text == f"Room {axis.upper()} [m]"
    assert moved.layout.scene.aspectmode == "manual"
    assert moved.layout.scene.aspectratio == original.layout.scene.aspectratio
    radar = next(t for t in moved.data if t.name == "Radar")
    np.testing.assert_allclose(xyz(radar), [[2, 0, 0]])
    direction = next(t for t in moved.data if t.name == "Radar boresight")
    np.testing.assert_allclose(xyz(direction), [[2, 0, 0], [2, 0.55, 0]])
    camera = moved.layout.scene.camera.to_plotly_json()
    assert _update_human_room_scene_frame(moved, motion, frame_index=1, update_title=False)
    mesh = next(t for t in moved.data if t.name == "Human mesh")
    np.testing.assert_allclose(xyz(mesh), motion.mesh_sequence.vertices_at(0.1))
    assert moved.layout.scene.camera.to_plotly_json() == camera
