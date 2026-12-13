# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Wireless System Research Group, McMaster University

"""Canvas editing, radar hardware, and single-radar simulation runs."""

import asyncio
from io import BytesIO
from threading import get_ident
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest

pn = pytest.importorskip("panel")
import param
from bokeh.document import Document

from mmWaveRadar.gui.assembly import AppBuilder
from mmWaveRadar.gui import app as gui_app
from mmWaveRadar.geometry import rotation_matrix
from mmWaveRadar.scene_editing import RadarPlacement


def builder_with_motion():
    builder = AppBuilder()
    builder.build()
    c = builder.context
    motion = BytesIO()
    np.savez(
        motion,
        vertices=np.asarray([[[2, 0, 0], [2, 0.1, 0], [2, 0, 0.1]]]),
        faces=[[0, 1, 2]],
        times=[0.0],
    )
    with param.parameterized.discard_events(c.human_room_upload):
        c.human_room_upload.filename = "motion.npz"
        c.human_room_upload.value = motion.getvalue()
    return builder


def test_editor_applies_material_and_radar_pose_to_dynamic_scene(monkeypatch):
    builder = builder_with_motion()
    c = builder.context
    editor = c.scene_editor
    enabled_model = editor.enabled.get_root(Document())
    refresh = AsyncMock(wraps=c.refresh_human_room_preview)
    monkeypatch.setattr(c, "refresh_human_room_preview", refresh)
    assert editor.use.label == "Apply scene"
    assert editor.use.color == "primary"
    assert not editor.use.disabled
    editor.material.value = "glass"
    editor.assign_material(None)
    editor.pose["x"].value = 1.5
    editor.pose["yaw"].value = 45
    asyncio.run(editor.apply(None))
    assert editor.enabled.value
    assert enabled_model.active
    refresh.assert_awaited_once()
    assert c.tabs.active == 1
    assert editor.use.label == "Applied"
    assert editor.use.color == "default"
    assert editor.use.disabled
    assert c.dynamic_radar_yaw.disabled
    assert c.current_dynamic_radar_position() == (1.5, 0, 0)
    assert c.current_dynamic_radar_orientation() == (45, 0, 0)
    assert b'"glass"' in c.current_human_room_scene()[0]
    assert editor.applied.objects[0]["material"] == "glass"
    marker = next(t for t in c.human_room_scene.object.data if t.name == "Radar")
    assert (marker.x[0], marker.y[0], marker.z[0]) == (1.5, 0, 0)
    assert "radar_display_pose" not in (c.human_room_scene.object.layout.meta or {})
    snapshot = c.capture_result_settings("dynamic")["fingerprint"]
    editor.pose["x"].value = 4
    assert editor.use.label == "Apply scene"
    assert editor.use.color == "primary"
    assert not editor.use.disabled
    editor.pose["x"].value = 1.5
    assert editor.use.label == "Applied"
    assert editor.use.disabled
    assert str(editor.status.object).startswith("**Applied**")
    editor.pose["x"].value = 4
    editor.save_placement(None)
    assert c.capture_result_settings("dynamic")["fingerprint"] == snapshot
    asyncio.run(editor.apply(None))
    assert refresh.await_count == 2
    assert c.current_dynamic_radar_position() == (4, 0, 0)
    marker = next(t for t in c.human_room_scene.object.data if t.name == "Radar")
    assert marker.x[0] == 4
    assert c.human_room_scene.object.layout.scene.xaxis.title.text == "Room X [m]"
    editor.enabled.value = False
    assert editor.use.label == "Apply scene"
    assert not editor.use.disabled
    assert not c.dynamic_radar_yaw.disabled
    assert not enabled_model.active
    editor.enabled.value = True
    assert editor.use.label == "Applied"
    assert editor.use.disabled
    assert c.dynamic_radar_yaw.disabled
    assert enabled_model.active
    assert refresh.await_count == 4


def test_scene_editor_settings_disable_rerun_without_disabling_apply():
    builder = AppBuilder()
    builder.build()
    c = builder.context
    c.tabs.active = 2
    c.on_open_settings(None)
    assert c.rerun_after_apply.disabled
    c.carrier_frequency.value = 61.0
    asyncio.run(c.on_apply_solver_settings(None))
    assert c.carrier_frequency.value == 61.0
    assert not c.settings_dialog_state["editing"]
    c.tabs.active = 1
    c.on_open_settings(None)
    assert not c.rerun_after_apply.disabled
    asyncio.run(c.on_cancel_settings(None))


def test_scene_edits_during_apply_preview_remain_pending(monkeypatch):
    builder = builder_with_motion()
    c = builder.context
    editor = c.scene_editor

    async def edit_during_refresh():
        editor.pose["x"].value = 0.75

    monkeypatch.setattr(c, "refresh_human_room_preview", edit_during_refresh)
    asyncio.run(editor.apply(None))
    assert editor.applied.radar.position_m == (0, 0, 0)
    assert editor.project.radar.position_m == (0.75, 0, 0)
    assert editor.use.label == "Apply scene"
    assert editor.use.color == "primary"
    assert not editor.use.disabled
    assert str(editor.status.object).startswith("**Unapplied scene**")


def test_session_restores_applied_radar_pose_before_loading_motion():
    async def round_trip():
        builder = AppBuilder()
        builder.build()
        c = builder.context
        c.default_amass_motion = None
        editor = c.scene_editor
        for key, value in {"x": 3.0, "y": -1.0, "z": 0.5, "yaw": 45.0}.items():
            editor.pose[key].value = value
        await editor.apply(None)
        saved = c.gui_session_storage.saved_state
        assert not saved["has_motion"]
        assert c.human_room_state["preview"] is None

        restored = AppBuilder()
        restored.build()
        context = restored.context
        context.default_amass_motion = None
        context.restore_gui_session(SimpleNamespace(new=saved), page_ready=True)
        # Let queued widget callbacks observe the restoration guard.
        await asyncio.sleep(0)
        return context

    c = asyncio.run(round_trip())
    assert c.scene_editor.enabled.value
    assert c.human_room_state["preview"] is None
    assert c.current_dynamic_radar_position() == (3.0, -1.0, 0.5)
    assert c.current_dynamic_radar_orientation() == (45.0, 0.0, 0.0)
    marker = next(t for t in c.human_room_scene.object.data if t.name == "Radar")
    assert (marker.x[0], marker.y[0], marker.z[0]) == (3, -1, 0.5)
    assert "radar_display_pose" not in (c.human_room_scene.object.layout.meta or {})


def pick(editor, kind, **kwargs):
    editor.canvas.gesture = {
        "kind": kind,
        "sequence": editor.canvas.gesture.get("sequence", 0) + 1,
        **kwargs,
    }


def test_canvas_selection_highlights_the_object_and_opens_its_material_editor():
    builder = builder_with_motion()
    editor = builder.context.scene_editor
    pick(editor, "object", index=1, open_menu=False)
    trace = next(t for t in editor.preview.object.data if t.meta.get("object_index") == 1)
    assert trace.color == "#fbbf24"
    assert not editor.canvas.menu_open
    pick(editor, "object", index=1, open_menu=True)
    assert editor.canvas.menu_open
    assert editor.material_menu.visible
    assert not editor.radar_menu.visible
    editor.material.value = "custom"
    assert editor.parameters["relative_permittivity"].visible
    for key, value in {
        "relative_permittivity": 4.2,
        "conductivity": 0.04,
        "thickness": 0.2,
        "xpd_coefficient": 0.1,
    }.items():
        editor.parameters[key].value = value
    editor.scattering.value = 0.3
    editor.assign_material(None)
    assert not editor.canvas.menu_open
    obj = editor.project.objects[1]
    assert obj["material"] == "custom"
    assert obj["relative_permittivity"] == 4.2
    assert obj["conductivity"] == 0.04
    assert obj["scattering"] == 0.3
    pick(editor, "object", index=1, open_menu=True)
    assert editor.material.value == "custom"
    assert editor.parameters["relative_permittivity"].value == 4.2
    pick(editor, "object", index=-1, open_menu=True)
    assert editor.selection == {"kind": "object", "index": 1}


def test_radar_context_editor_applies_and_exports_the_hardware_preset(monkeypatch):
    from mmWaveRadar.scene_editing import SceneProject

    builder = builder_with_motion()
    c = builder.context
    editor = c.scene_editor
    pick(editor, "radar", open_menu=True)
    assert editor.canvas.menu_open
    assert editor.radar_menu.visible
    assert not editor.material_menu.visible
    editor.hardware.value = "AWRL6844EVM"
    editor.pose["x"].value = 1.5
    editor.save_placement(None)
    assert editor.project.radar.board_model == "AWRL6844EVM"
    asyncio.run(editor.apply(None))
    assert c.board.value == "AWRL6844EVM"
    assert (
        c.carrier_frequency.value
        == gui_app.get_ti_board_spec("AWRL6844EVM").design_frequency_hz / 1e9
    )
    caller_thread = get_ident()
    pack = SceneProject.to_zip

    def pack_scene(project):
        assert get_ident() != caller_thread
        return pack(project)

    monkeypatch.setattr(SceneProject, "to_zip", pack_scene)
    download = asyncio.run(editor.download.callback())
    exported = SceneProject.load(download.getvalue(), filename="scene.zip")
    assert exported.radar == editor.applied.radar
    assert len(exported.radars) == 1
    c.board.value = "IWR6843AOPEVM"
    assert editor.applied.radar.board_model == c.board.value
    assert editor.project.radar.board_model == c.board.value


def test_selection_restyles_the_scene_without_replacing_it_or_changing_its_size():
    builder = builder_with_motion()
    editor = builder.context.scene_editor
    figure = editor.preview.object
    layout = figure.layout.to_plotly_json()
    assert layout["height"] == editor.preview.height == 720
    for kind, kwargs in (("object", {"index": 0}), ("object", {"index": 1}), ("radar", {})):
        pick(editor, kind, **kwargs)
        assert editor.preview.object is figure
        assert figure.layout.to_plotly_json() == layout
    marker = next(trace for trace in figure.data if trace.name == "Radar")
    assert marker.marker.size >= 15
    assert marker.marker.color == "#fbbf24"


def test_upload_can_reopen_the_same_zip_after_editing_the_scene():
    editor = builder_with_motion().context.scene_editor
    source = editor.project.to_zip().getvalue()
    material = editor.project.objects[0]["material"]
    editor.upload.param.update(filename="room.zip", value=source)
    editor.project = editor.project.with_material(0, "wood")
    editor.changed()
    assert editor.project.objects[0]["material"] == "wood"

    # Re-selecting the same file must load it again rather than being ignored
    # because the FileInput still holds an identical value.
    editor.upload.param.update(filename="room.zip", value=source)
    assert editor.project.objects[0]["material"] == material


def test_browser_camera_event_is_not_echoed_when_plotly_omits_unchanged_fields(monkeypatch):
    editor = builder_with_motion().context.scene_editor
    pane = editor.preview
    camera = pane.object.layout.scene.camera.to_plotly_json()
    camera["eye"] = {"x": -0.9, "y": -1.1, "z": 0.7}
    aspect = pane.object.layout.scene.aspectratio.to_plotly_json()
    updates = []
    monkeypatch.setattr(pane, "_send_update_msg", lambda *args: updates.append(args))

    pane.relayout_data = {"scene.camera": camera, "scene.aspectratio": aspect}
    assert pane.object.layout.scene.camera.to_plotly_json() == camera
    assert updates == []

    # Explicit server layout changes must still reach the browser.
    pane.object.plotly_relayout({"height": 640})
    assert updates == [({}, {"height": 640}, None, None)]


def test_failed_upload_leaves_the_scene_usable_and_allows_retry():
    editor = builder_with_motion().context.scene_editor
    source = editor.project.to_zip().getvalue()
    editor.upload.param.update(filename="room.zip", value=source)
    original = editor.project
    editor.upload.param.update(filename="room.zip", value=b"not a ZIP")
    assert editor.project is original
    assert "Scene edit failed" in editor.status.object
    editor.upload.param.update(filename="room.zip", value=source)
    assert editor.project is not original
    assert "Scene edit failed" not in editor.status.object


def test_toolbar_has_one_radar_settings_action_and_move_mode_is_in_its_panel():
    builder = builder_with_motion()
    editor = builder.context.scene_editor
    assert editor.radar_settings.label == "Place radar"
    assert editor.radar_settings in editor.toolbar.objects
    assert editor.move_radar not in editor.toolbar.select(pn.widgets.Widget)
    assert editor.move_radar in editor.placement_advanced[1].objects
    assert not hasattr(editor, "edit_selected")
    assert not hasattr(editor, "edit_radar")
    editor.radar_settings.clicks += 1
    assert editor.selection == {"kind": "radar"}
    assert editor.canvas.menu_open
    assert editor.radar_menu.visible
    assert not editor.material_menu.visible
    editor.move_radar.value = True
    assert editor.canvas.menu_open
    assert editor.canvas.move_mode
    assert editor.move_hint.visible
    editor.move_radar.value = False
    assert editor.canvas.menu_open
    assert not editor.canvas.move_mode
    assert not editor.move_hint.visible


def plan_gesture(editor, kind="point", **kwargs):
    editor.floor_plan.gesture = {
        "kind": kind,
        "sequence": editor.floor_plan.gesture.get("sequence", 0) + 1,
        "pose_key": editor.radar_pose_key(),
        **kwargs,
    }


def test_floor_plan_previews_position_and_direction_before_confirming():
    editor = builder_with_motion().context.scene_editor
    source = bytes(editor.project.scene_xml)
    original = editor.project.radar
    plan_gesture(editor, point=[1.0, 0.5])
    assert editor.project.radar == original
    assert editor.floor_plan.phase == "aim"
    assert editor.floor_plan.draft["position_m"] == [1.0, 0.5, 0.0]
    assert not editor.confirm_radar.disabled
    assert editor.use.disabled
    assert editor.download.disabled
    assert all(editor.preview.object.data[i].visible for i in editor._proposal_traces)
    plan_gesture(editor, point=[1.0, 1.5])
    assert editor.floor_plan.draft["orientation_deg"][0] == pytest.approx(90.0)
    plan_gesture(editor, "confirm")
    assert editor.project.radar.position_m == (1.0, 0.5, 0.0)
    assert editor.project.radar.orientation_deg == (90.0, 0.0, 0.0)
    assert not editor.floor_plan.draft
    assert not editor.undo_radar.disabled
    assert bytes(editor.project.scene_xml) == source
    editor.undo_placement()
    assert editor.project.radar == original


def test_height_is_above_the_floor_and_cancel_discards_the_proposal():
    editor = builder_with_motion().context.scene_editor
    original = editor.project.radar
    editor.radar_height.value = 1.6
    assert editor._placement_draft.position_m[2] == pytest.approx(0.565)
    assert editor.project.radar == original
    editor.cancel_placement()
    assert not editor.floor_plan.draft
    assert editor.radar_height.value == pytest.approx(1.035)
    assert editor.project.radar == original


def test_invalid_plan_drag_and_typed_positions_cannot_escape_the_room():
    editor = builder_with_motion().context.scene_editor
    original = editor.project.radar
    plan_gesture(editor, point=[100.0, 100.0])
    assert not editor.floor_plan.valid
    assert editor.confirm_radar.disabled
    editor.confirm_placement()
    assert editor.project.radar == original
    editor.cancel_placement()
    editor.canvas.radar_drag = {
        "sequence": 1,
        "pose_key": editor.radar_pose_key(),
        "delta_room_m": [100, 0, 0],
    }
    assert editor.canvas.radar_drag_result["ok"] is False
    editor.pose["x"].value = 100
    assert editor.project.radar == original
    assert editor.pose["x"].value == 100
    assert not editor.save_placement(None)
    assert not editor._radar_undo


def test_limits_can_be_disabled_explicitly_and_grid_snaps_the_plan():
    editor = builder_with_motion().context.scene_editor
    editor.snap_grid.value = True
    plan_gesture(editor, point=[1.023, 0.477])
    np.testing.assert_allclose(editor._placement_draft.position_m[:2], [1.0, 0.5])
    editor.keep_in_room.value = False
    plan_gesture(editor, point=[2.0, 0.5])  # finish aiming
    plan_gesture(editor, point=[100.0, 100.0])
    assert editor.floor_plan.valid
    editor.confirm_placement()
    assert editor.project.radar.position_m[:2] == (100.0, 100.0)


def test_nudges_keep_height_and_fine_steps_do_not_force_grid_rounding():
    editor = builder_with_motion().context.scene_editor
    editor.snap_grid.value = True
    plan_gesture(editor, "nudge", direction=[1, 0], step_m=0.05)
    plan_gesture(editor, "nudge", direction=[0, 1], step_m=0.01)
    np.testing.assert_allclose(editor._placement_draft.position_m, [0.05, 0.01, 0.0])
    editor.confirm_placement()
    assert len(editor._radar_undo) == 1
    editor.undo_placement()
    assert editor.project.radar.position_m == (0.0, 0.0, 0.0)


def test_snapping_can_be_enabled_after_choosing_a_location():
    editor = builder_with_motion().context.scene_editor
    plan_gesture(editor, point=[1.023, 0.477])
    editor.snap_grid.value = True
    np.testing.assert_allclose(editor._placement_draft.position_m[:2], [1.0, 0.5])
    assert editor.project.radar.position_m == (0.0, 0.0, 0.0)


def test_cumulative_keyboard_positions_survive_skipped_intermediate_events():
    editor = builder_with_motion().context.scene_editor
    plan_gesture(editor, "nudge", direction=[0, 1], step_m=0.01, position_xy=[0.15, 0.01])
    np.testing.assert_allclose(editor._placement_draft.position_m, [0.15, 0.01, 0.0])
    plan_gesture(editor, "confirm", pending_nudge_xy=[0.20, 0.01])
    np.testing.assert_allclose(editor.project.radar.position_m, [0.20, 0.01, 0.0])
    assert editor.floor_plan.event_ack == 2
    assert len(editor._radar_undo) == 1


def test_room_limits_are_automatic_and_placement_preferences_survive_snapshot():
    editor = builder_with_motion().context.scene_editor
    assert not editor.placement_advanced.select(pn.Accordion)
    assert editor.radar_name.visible and editor.hardware.visible and editor.save_radar.visible
    assert not hasattr(editor, "draw_area")
    assert not hasattr(editor, "use_scene_floor")
    assert not hasattr(editor, "floor_elevation")
    editor.keep_in_room.value = False
    editor.snap_grid.value = True
    saved = editor.snapshot()
    assert "placement_rectangle" not in saved
    assert "floor_elevation" not in saved
    # Old snapshots no longer override the scene floor or its world-Z reference.
    saved.update(placement_rectangle=[[-0.1, -0.1], [1.0, 1.0]], floor_elevation=-10.0)
    restored = builder_with_motion().context.scene_editor
    restored.restore(saved)
    assert not restored.keep_in_room.value
    assert restored.snap_grid.value
    assert restored.placement_area.position_error((2.0, 0.0, 0.0)) is None
    assert restored.placement_area.floor_z == pytest.approx(-1.035)


def test_pending_placement_is_cancelled_when_closed_or_replaced():
    editor = builder_with_motion().context.scene_editor
    editor.open_radar()
    plan_gesture(editor, point=[1, 1])
    editor.dismiss_menu()
    assert editor._placement_draft is None
    assert editor.project.radar.position_m == (0.0, 0.0, 0.0)
    plan_gesture(editor, point=[1, 1])
    editor.reset_scene(None)
    assert editor._placement_draft is None
    assert not editor._radar_undo


def test_busy_scene_cannot_accept_a_plan_placement():
    editor = builder_with_motion().context.scene_editor
    editor.set_busy(True)
    plan_gesture(editor, point=[1, 1])
    assert not editor.floor_plan.editable
    assert editor._placement_draft is None
    editor.set_busy(False)
    assert editor.floor_plan.editable


@pytest.mark.parametrize("exit_action", ["close", "canvas", "object", "busy", "reset"])
def test_move_mode_exits_when_radar_settings_are_dismissed(exit_action):
    editor = builder_with_motion().context.scene_editor
    editor.open_radar()
    editor.move_radar.value = True
    if exit_action == "close":
        editor.close_menu.clicks += 1
    elif exit_action == "canvas":
        editor.canvas.menu_open = False
    elif exit_action == "object":
        pick(editor, "object", index=0, open_menu=True)
        assert editor.material_menu.visible
    elif exit_action == "busy":
        editor.set_busy(True)
    else:
        editor.reset_scene(None)
    assert not editor.move_radar.value
    assert not editor.canvas.move_mode
    assert not editor.move_hint.visible


def test_radar_fields_preview_live_without_closing_or_applying_the_inspector():
    editor = builder_with_motion().context.scene_editor
    editor.open_radar()
    original_xml = bytes(editor.project.scene_xml)
    floor = next(t for t in editor.preview.object.data if t.name == "Floor")
    original_floor = np.column_stack((floor.x, floor.y, floor.z))
    original_ranges = [
        getattr(editor.preview.object.layout.scene, f"{a}axis").range for a in "xyz"
    ]
    editor.pose["x"].value = 1.5
    floor = next(t for t in editor.preview.object.data if t.name == "Floor")
    np.testing.assert_allclose(
        np.column_stack((floor.x, floor.y, floor.z)),
        original_floor,
    )
    for key, value in {"y": -0.4, "z": 0.8, "yaw": 30, "pitch": -10, "roll": 8}.items():
        editor.pose[key].value = value
    editor.hardware.value = "AWRL6844EVM"
    editor.radar_name.value = "Desk radar"
    radar = editor.project.radar
    assert radar.position_m == (1.5, -0.4, 0.8)
    assert radar.orientation_deg == (30, -10, 8)
    assert radar.board_model == "AWRL6844EVM"
    assert "radar_display_pose" not in (editor.preview.object.layout.meta or {})
    marker = next(t for t in editor.preview.object.data if t.name == "Radar")
    assert marker.text == ("Desk radar",)
    assert (marker.x[0], marker.y[0], marker.z[0]) == radar.position_m
    up = next(t for t in editor.preview.object.data if t.name == "Radar up")
    np.testing.assert_allclose(
        [up.x[1], up.y[1], up.z[1]],
        np.asarray(radar.position_m)
        + rotation_matrix(radar.orientation_deg, degrees=True) @ [0, 0, 0.25],
    )
    for axis, index in enumerate(editor._gizmo_traces):
        trace = editor.preview.object.data[index]
        points = np.column_stack((trace.x, trace.y, trace.z))
        np.testing.assert_allclose(points[0], radar.position_m)
        delta = points[1] - points[0]
        np.testing.assert_allclose(
            delta / np.linalg.norm(delta),
            rotation_matrix(radar.orientation_deg, degrees=True)[:, axis],
        )
        assert f"+{'XYZ'[axis]}" in trace.text[1]
    floor = next(t for t in editor.preview.object.data if t.name == "Floor")
    np.testing.assert_allclose(np.column_stack((floor.x, floor.y, floor.z)), original_floor)
    assert [
        getattr(editor.preview.object.layout.scene, f"{a}axis").range for a in "xyz"
    ] == original_ranges
    assert editor.canvas.menu_open
    assert editor.menu_title.object == "**Desk radar**"
    assert editor.applied is None
    assert bytes(editor.project.scene_xml) == original_xml
    editor.save_radar.clicks += 1
    assert not editor.canvas.menu_open


def test_radar_refresh_syncs_fields_without_creating_intermediate_scene_edits():
    editor = builder_with_motion().context.scene_editor
    editor.project = editor.project.with_radar(
        RadarPlacement(
            "Restored radar",
            (2, 3, 1),
            (30, -10, 8),
            board_model="AWRL6844EVM",
        )
    )
    project, revision = editor.project, editor.revision
    editor.refresh_controls()
    assert editor.project is project
    assert editor.revision == revision
    assert [w.value for w in editor.pose.values()] == [2, 3, 1, 30, -10, 8]
    assert editor.radar_name.value == "Restored radar"
    assert editor.hardware.value == "AWRL6844EVM"


def test_incomplete_radar_input_keeps_the_last_valid_preview_and_other_fields_live():
    editor = builder_with_motion().context.scene_editor
    editor.open_radar()
    original = editor.project
    editor.pose["x"].value = None
    assert editor.project is original
    editor.pose["y"].value = 2
    assert editor.project.radar.position_m == (0, 2, 0)
    assert not editor.save_placement(None)
    assert editor.canvas.menu_open
    editor.pose["x"].value = 1
    assert editor.project.radar.position_m == (1, 2, 0)
    assert editor.canvas.menu_open


def test_live_radar_redraw_retains_the_docked_viewport_height():
    editor = builder_with_motion().context.scene_editor
    revision = editor.revision
    editor.canvas.viewport_height = 380
    assert editor.preview.height == editor.preview.object.layout.height == 380
    assert editor.revision == revision
    editor.open_radar()
    editor.pose["z"].value = 1
    assert editor.preview.height == editor.preview.object.layout.height == 380
    assert editor.canvas.height == 720
    editor.canvas.viewport_height = 720
    assert editor.preview.height == editor.preview.object.layout.height == 720


@pytest.mark.parametrize(
    "orientation, expected_axes",
    [
        ((0, 0, 0), [[1, 0, 0], [0, 1, 0], [0, 0, 1]]),
        ((90, 0, 0), [[0, 1, 0], [-1, 0, 0], [0, 0, 1]]),
        ((0, 0, 90), [[1, 0, 0], [0, 0, 1], [0, -1, 0]]),
    ],
)
def test_normal_radar_view_shows_all_three_labeled_axes_without_drag_mode(
    orientation, expected_axes
):
    editor = builder_with_motion().context.scene_editor
    editor.project = editor.project.with_radar(RadarPlacement("Radar", (1, 0, 0.5), orientation))
    editor.refresh_controls()
    assert not editor.move_radar.value
    for axis, (name, color) in enumerate(
        (
            ("Radar boresight", "#f87171"),
            ("Radar left", "#4ade80"),
            ("Radar up", "#60a5fa"),
        )
    ):
        trace = next(t for t in editor.preview.object.data if t.name == name)
        points = np.column_stack((trace.x, trace.y, trace.z))
        direction = points[1] - points[0]
        np.testing.assert_allclose(
            direction / np.linalg.norm(direction), expected_axes[axis], atol=1e-12
        )
        assert trace.visible is not False
        assert trace.text[1] == f"+{'XYZ'[axis]}"
        assert trace.line.color == color
    assert not any(editor.preview.object.data[i].visible for i in editor._gizmo_traces)


@pytest.mark.parametrize(
    "orientation, expected_axes",
    [
        ((90, 0, 0), [[0, 1, 0], [-1, 0, 0], [0, 0, 1]]),
        ((0, 90, 0), [[0, 0, -1], [0, 1, 0], [1, 0, 0]]),
        ((0, 0, 90), [[1, 0, 0], [0, 0, 1], [0, -1, 0]]),
        ((90, 0, 90), [[0, 1, 0], [0, 0, 1], [1, 0, 0]]),
    ],
)
def test_radar_axes_follow_boresight_and_board_plane(orientation, expected_axes):
    editor = builder_with_motion().context.scene_editor
    original_room = np.column_stack(
        tuple(getattr(editor.preview.object.data[0], a) for a in "xyz")
    )
    editor.project = editor.project.with_radar(
        RadarPlacement(
            "Radar",
            (1, -0.5, 0.8),
            orientation,
        )
    )
    editor.refresh_controls()
    editor.open_radar()
    editor.move_radar.value = True
    origin = np.asarray(editor.project.radar.position_m)
    axes = []
    for axis, index in enumerate(editor._gizmo_traces):
        trace = editor.preview.object.data[index]
        points = np.column_stack((trace.x, trace.y, trace.z))
        np.testing.assert_allclose(points[0], origin)
        delta = points[1] - points[0]
        axes.append(delta / np.linalg.norm(delta))
        assert ("boresight", "left", "up")[axis] in trace.text[1]
        assert ("normal to board plane" if axis == 0 else "in board plane") in trace.hovertemplate
        assert trace.visible
    np.testing.assert_allclose(axes, expected_axes, atol=1e-12)
    np.testing.assert_allclose(
        editor.canvas.radar_pose["axis_directions"], expected_axes, atol=1e-12
    )
    forward = next(t for t in editor.preview.object.data if t.name == "Radar boresight")
    np.testing.assert_allclose(
        np.asarray([forward.x[1], forward.y[1], forward.z[1]]) - origin,
        0.55 * np.asarray(expected_axes[0]),
        atol=1e-12,
    )
    up = next(t for t in editor.preview.object.data if t.name == "Radar up")
    np.testing.assert_allclose(
        np.asarray([up.x[1], up.y[1], up.z[1]]) - origin,
        0.25 * np.asarray(expected_axes[2]),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        np.column_stack(tuple(getattr(editor.preview.object.data[0], a) for a in "xyz")),
        original_room,
    )


def test_free_radar_drag_uses_room_offsets_at_nonzero_radar_orientation():
    builder = builder_with_motion()
    editor = builder.context.scene_editor
    editor.project = editor.project.with_radar(
        RadarPlacement(
            "Radar",
            (2, 3, 1),
            (90, 0, 0),
        )
    )
    editor.refresh_controls()
    original_xml = bytes(editor.project.scene_xml)
    original_floor = np.column_stack(
        tuple(getattr(editor.preview.object.data[0], a) for a in "xyz")
    )
    editor.move_radar.value = True
    assert editor.canvas.move_mode
    assert all(editor.preview.object.data[i].visible for i in editor._gizmo_traces)
    editor.canvas.radar_drag = {
        "sequence": 1,
        "pose_key": editor.radar_pose_key(),
        "delta_room_m": [1, 0.5, 0],
    }
    assert editor.canvas.menu_open
    assert editor.move_radar.value
    np.testing.assert_allclose(editor.project.radar.position_m, [3, 3.5, 1], atol=1e-12)
    assert editor.project.radar.orientation_deg == (90, 0, 0)
    assert bytes(editor.project.scene_xml) == original_xml
    assert editor.canvas.radar_drag_result == {"sequence": 1, "ok": True}
    marker = next(t for t in editor.preview.object.data if t.name == "Radar")
    assert (marker.x[0], marker.y[0], marker.z[0]) == (3, 3.5, 1)
    np.testing.assert_allclose(
        np.column_stack(tuple(getattr(editor.preview.object.data[0], a) for a in "xyz")),
        original_floor,
    )
    assert editor.pose["x"].value == pytest.approx(3)
    assert editor.pose["y"].value == pytest.approx(3.5)
    asyncio.run(editor.apply(None))
    np.testing.assert_allclose(builder.context.current_dynamic_radar_position(), [3, 3.5, 1])
    marker = next(t for t in builder.context.human_room_scene.object.data if t.name == "Radar")
    assert (marker.x[0], marker.y[0], marker.z[0]) == (3, 3.5, 1)


@pytest.mark.parametrize("invalid", ["stale", "nan", "busy"])
def test_invalid_or_stale_drag_does_not_change_the_scene(invalid):
    builder = builder_with_motion()
    editor = builder.context.scene_editor
    original = editor.project
    key = "old pose" if invalid == "stale" else editor.radar_pose_key()
    delta = [float("nan"), 0, 0] if invalid == "nan" else [1, 0, 0]
    if invalid == "busy":
        editor.set_busy(True)
    editor.canvas.radar_drag = {"sequence": 1, "pose_key": key, "delta_room_m": delta}
    assert editor.project is original
    assert editor.canvas.radar_drag_result == {"sequence": 1, "ok": False}


def test_running_simulation_blocks_canvas_edits():
    builder = builder_with_motion()
    editor = builder.context.scene_editor
    pick(editor, "radar", open_menu=True)
    editor.set_busy(True)
    assert not editor.canvas.menu_open
    assert not editor.canvas.editable
    assert editor.save_radar.disabled
    pick(editor, "object", index=0, open_menu=True)
    assert editor.selection == {"kind": "radar"}
    editor.set_busy(False)
    assert editor.canvas.editable
    assert not editor.save_radar.disabled


def test_enabling_a_scene_for_the_first_time_applies_its_radar_hardware():
    builder = builder_with_motion()
    c = builder.context
    editor = c.scene_editor
    editor.hardware.value = "AWRL6844EVM"
    editor.pose["x"].value = 1.5
    editor.save_placement(None)
    assert editor.applied is None
    editor.enabled.value = True
    assert editor.applied.radar.board_model == "AWRL6844EVM"
    assert c.board.value == "AWRL6844EVM"
    assert c.current_dynamic_radar_position() == (1.5, 0, 0)


@pytest.mark.parametrize("stop", [False, True])
def test_single_radar_runs_selected_solvers_and_retains_completed_results(monkeypatch, stop):
    builder = builder_with_motion()
    c = builder.context
    editor = c.scene_editor
    editor.project = editor.project.with_radar(
        RadarPlacement("Radar", (1, 2, 3), (90, -10, 20), board_model="AWRL6844EVM")
    )
    editor.refresh_controls()
    asyncio.run(editor.apply(None))
    for widget in c.human_room_solver_checkboxes.values():
        widget.value = True
    monkeypatch.setattr(
        gui_app,
        "_human_room_results_view",
        lambda results, *_a, **_k: pn.pane.Markdown(str(list(results))),
    )
    calls = []

    def run(**kwargs):
        calls.append(kwargs)
        if stop and len(calls) == 2:
            raise InterruptedError("stop after the first solver")
        return SimpleNamespace(
            solver=kwargs["solver"],
            adc=np.full((1, 2, 16, 1), len(calls)),
            runtime_s=0.01,
        )

    monkeypatch.setattr(gui_app, "run_human_room_experiment", run)
    asyncio.run(builder._human_room.on_run_human_room(None))
    assert all(call["radar_position_m"] == (1, 2, 3) for call in calls)
    assert all(call["radar_orientation_deg"] == (90, -10, 20) for call in calls)
    assert all(call["board_model"] == "AWRL6844EVM" for call in calls)
    assert not c.human_room_state["running"]
    assert editor.use.label == "Applied"
    assert editor.use.disabled
    assert editor.canvas.editable
    assert not hasattr(c, "human_room_radar_result")
    assert not hasattr(c, "human_room_batch_download")
    if stop:
        assert len(calls) == 2
        assert set(c.human_room_state["results"]) == {calls[0]["solver"]}
        assert "STOPPED" in c.human_room_status.object
    else:
        assert len(calls) == 3
        assert set(c.human_room_state["results"]) == {"rt", "po", "hybrid_po"}
        assert "SIMULATION READY" in c.human_room_status.object
