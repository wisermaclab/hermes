# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Wireless System Research Group, McMaster University

"""Ownership, restoration and scene archive regressions across GUI sessions."""

import asyncio
import base64
from collections import OrderedDict
from functools import wraps
from io import BytesIO
import json
from types import SimpleNamespace
import threading
from unittest.mock import Mock
import zipfile

import numpy as np
import param
import pytest

pn = pytest.importorskip("panel")

from mmWaveRadar.gui import app as gui_app
from mmWaveRadar.gui import cli, scene_cli
from mmWaveRadar.gui.assembly import AppBuilder
from mmWaveRadar.gui.workflows.human_room import HumanRoomWorkflow
from mmWaveRadar.scene_editing import RadarPlacement, SceneProject
from mmWaveRadar.scene_io import edit_scene_xml, load_scene_xml, scene_preview_meshes
from mmWaveRadar.tutorial_support import prepared_room_scene_xml_for_boxes


def builder(motion=False):
    app = AppBuilder()
    app.build()
    c = app.context
    c.default_amass_motion = None
    if motion:
        data = BytesIO()
        np.savez(
            data,
            vertices=[[[2.0, -0.1, 0.0], [2.0, 0.1, 0.0], [2.0, 0.0, 0.5]]],
            faces=[[0, 1, 2]],
            times=[0.0],
        )
        with param.parameterized.discard_events(c.human_room_upload):
            c.human_room_upload.param.update(filename="motion.npz", value=data.getvalue())
    return app


def offset_project():
    xml = prepared_room_scene_xml_for_boxes(
        (
            {"id": "floor", "translate": (20, 30, -1.05), "scale": (5, 5, 0.05)},
            {"id": "back_wall", "translate": (25, 30, 0.5), "scale": (0.05, 5, 1.5)},
            {"id": "left_wall", "translate": (20, 25, 0.5), "scale": (5, 0.05, 1.5)},
            {"id": "right_wall", "translate": (20, 35, 0.5), "scale": (5, 0.05, 1.5)},
        )
    ).encode()
    return SceneProject.load(xml).with_radar(
        RadarPlacement("Archive radar", (20, 30, 0), (40, -5, 2), board_model="AWRL6844EVM")
    )


def test_only_cache_creator_can_replace_a_result_snapshot(monkeypatch):
    monkeypatch.setattr(gui_app, "_THEME_GUI_RESULT_CACHE", OrderedDict())
    a, b = object(), object()
    key_a = gui_app._cache_theme_gui_results(owner=a, static_result="A", scene_editor="draft A")
    key_b = gui_app._cache_theme_gui_results(
        cache_key=key_a, owner=b, static_result="B", scene_editor="draft B"
    )
    assert key_b != key_a
    assert gui_app._get_theme_gui_results(key_a)["static_result"] == "A"
    assert gui_app._cache_theme_gui_results(cache_key=key_a, owner=a, static_result="A2") == key_a
    assert gui_app._get_theme_gui_results(key_b)["scene_editor"] == "draft B"


def test_duplicated_tab_forks_its_restored_editor_cache(monkeypatch):
    monkeypatch.setattr(gui_app, "_THEME_GUI_RESULT_CACHE", OrderedDict())
    a = builder().context
    a.scene_editor.pose["x"].value = 1.0
    project_a = a.scene_editor.project
    key_a = a.cache_current_gui_results()
    b = builder().context
    b.restore_cached_gui_results({"gui_result_cache_key": key_a})
    b.scene_editor.pose["x"].value = 2.0
    key_b = b.cache_current_gui_results()
    assert key_b != key_a
    assert gui_app._get_theme_gui_results(key_a)["scene_editor"]["project"] is project_a
    a.scene_editor.pose["x"].value = 3.0
    assert a.cache_current_gui_results() == key_a
    assert (
        gui_app._get_theme_gui_results(key_b)["scene_editor"]["project"].radar.position_m[0] == 2.0
    )


def test_preflight_busy_state_recomputes_scene_dependent_disabled_controls(monkeypatch):
    c = builder(motion=True).context
    release = threading.Event()

    async def scenario():
        await c.scene_editor.apply(None)
        loop = asyncio.get_running_loop()
        started = asyncio.Event()

        def check(source):
            loop.call_soon_threadsafe(started.set)
            assert release.wait(5)

        monkeypatch.setattr(gui_app, "validate_scene_export", check)
        run = Mock(side_effect=AssertionError("changed scene must not simulate"))
        monkeypatch.setattr(gui_app, "run_human_room_experiment", run)
        task = asyncio.create_task(c.on_run_human_room(None))
        try:
            await asyncio.wait_for(started.wait(), 2)
            assert c.gui_activity_state["dynamic"]
            assert c.scene_editor.enabled.disabled
            with param.parameterized.discard_events(c.scene_editor.enabled):
                c.scene_editor.enabled.value = False
            await c.scene_editor.on_enabled(None)
            assert c.dynamic_radar_yaw.disabled
        finally:
            release.set()
            await task
        run.assert_not_called()
        assert not c.gui_activity_state["dynamic"]
        assert not c.human_room_scene_upload.disabled
        assert all(
            not widget.disabled
            for widget in (c.dynamic_radar_yaw, c.dynamic_radar_pitch, c.dynamic_radar_roll)
        )

    asyncio.run(scenario())


def test_websocket_limit_fits_all_restored_uploads_in_one_message(monkeypatch):
    sizes = {
        "_MAX_MOTION_UPLOAD_BYTES": 60000,
        "_MAX_SCENE_ZIP_UPLOAD_BYTES": 100000,
        "_MAX_STATIC_MESH_UPLOAD_BYTES": 25000,
        "_MAX_SCENE_XML_UPLOAD_BYTES": 1000,
    }
    for name, value in sizes.items():
        monkeypatch.setattr(gui_app, name, value)
    monkeypatch.setattr(cli, "_WEBSOCKET_PROTOCOL_OVERHEAD_BYTES", 1024)
    served = {}
    monkeypatch.setattr(pn, "serve", lambda *args, **kwargs: served.update(kwargs))
    assert cli.main(["-np", "--no-browser"]) == 0
    payload = {
        name: {"filename": name, "payload": base64.b64encode(b"x" * size).decode()}
        for name, size in (("motion", 60000), ("scene_xml", 100000), ("static_mesh", 25000))
    }
    size = len(json.dumps({"loaded_uploads": payload}).encode())
    assert size > cli._websocket_message_limit(max(sizes.values()))
    assert size < served["websocket_max_message_size"]


def test_material_save_reuses_mesh_buffers_and_placement_geometry(monkeypatch, tmp_path):
    mesh = tmp_path / "floor.ply"
    mesh.write_text(
        "ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\n"
        "property float y\nproperty float z\nelement face 1\n"
        "property list uchar int vertex_indices\nend_header\n"
        "0 0 -1\n5 0 -1\n0 5 -1\n3 0 1 2\n"
    )
    xml = tmp_path / "scene.xml"
    xml.write_text(
        '<scene version="3.0.0"><bsdf type="itu-radio-material" id="wood">'
        '<string name="type" value="wood"/></bsdf><shape type="ply" id="floor">'
        '<string name="filename" value="floor.ply"/><ref name="bsdf" id="wood"/>'
        "</shape></scene>"
    )
    project = SceneProject.load(xml)
    original = scene_preview_meshes(project.scene_xml)[0]
    editor = builder().context.scene_editor
    editor._replace_project(project)
    area = editor.placement_area
    import mitsuba as mi

    native = Mock(side_effect=AssertionError("material save must not reload geometry"))
    monkeypatch.setattr(mi, "load_string", native)
    editor.material.value = "glass"
    editor.assign_material(None)
    native.assert_not_called()
    assert "Scene edit failed" not in editor.status.object
    changed = scene_preview_meshes(editor.project.scene_xml)[0]
    assert changed["vertices"] is original["vertices"]
    assert changed["faces"] is original["faces"]
    assert changed["material"] != original["material"]
    assert editor.placement_area is area
    geometry_edit = edit_scene_xml(editor.project.scene_xml, lambda root: None)
    assert geometry_edit.preview_meshes is None


def test_theme_restores_editor_room_before_clamping_human_position(monkeypatch):
    monkeypatch.setattr(gui_app, "_THEME_GUI_RESULT_CACHE", OrderedDict())
    c = builder().context
    c.scene_editor._replace_project(offset_project())
    asyncio.run(c.scene_editor.apply(None))
    c.human_room_position_mode.value = "manual"
    c.human_room_x.value, c.human_room_y.value, c.human_room_z.value = 20.0, 30.0, 0.0
    c.persist_gui_session()
    saved = dict(c.gui_session_storage.saved_state)
    assert not saved["has_uploads"]
    restored = builder().context
    restored.restore_gui_session(SimpleNamespace(new=saved), page_ready=True)
    assert restored.scene_editor.enabled.value
    assert (restored.human_room_x.value, restored.human_room_y.value) == (20.0, 30.0)


def test_revert_preserves_unapplied_material_hardware_and_pose_edits():
    app = builder(motion=True)
    c = app.context

    async def scenario():
        editor = c.scene_editor
        await editor.apply(None)
        applied = editor.applied
        settings = c.capture_result_settings("dynamic")
        c.result_records["dynamic"] = {
            "settings": settings,
            "status": "retained",
            "result": None,
            "results": {},
        }
        editor.material.value = "glass"
        editor.assign_material(None)
        editor.pose["x"].value = 1.5
        editor.hardware.value = "AWRL6844EVM"
        c.board.value = "AWRL6844EVM"
        draft = editor.project
        editor.floor_plan.gesture = {
            "kind": "point",
            "point": [2.0, 1.0],
            "sequence": 1,
            "pose_key": editor.radar_pose_key(),
        }
        proposal = editor._placement_draft
        await app._session.revert_page_settings("dynamic")
        assert editor.project is draft
        assert editor._placement_draft is proposal
        assert editor.applied is applied
        assert editor.use.label == "Apply scene"
        assert c.board.value == applied.radar.board_model

    asyncio.run(scenario())


def test_overlapping_preview_imports_share_one_unpack_and_preserve_errors(monkeypatch):
    upload = SimpleNamespace(value=b"broken", filename="room.zip")
    flow = HumanRoomWorkflow(SimpleNamespace(remote_access=False, human_room_scene_upload=upload))
    release = threading.Event()
    calls = []

    async def scenario():
        loop = asyncio.get_running_loop()
        started = asyncio.Event()

        def unpack(*args, **kwargs):
            calls.append(1)
            loop.call_soon_threadsafe(started.set)
            assert release.wait(5)
            raise ValueError("archive has a missing floor.ply")

        monkeypatch.setattr(gui_app, "_load_scene_upload", unpack)
        a = asyncio.create_task(flow.prepare_scene_inputs())
        await asyncio.wait_for(started.wait(), 2)
        b = asyncio.create_task(flow.prepare_scene_inputs())
        await asyncio.sleep(0)
        release.set()
        results = await asyncio.gather(a, b, return_exceptions=True)
        assert all(isinstance(error, ValueError) for error in results)
        assert len(calls) == 1
        with pytest.raises(ValueError, match="missing floor.ply"):
            flow.current_human_room_scene()
        with pytest.raises(ValueError, match="missing floor.ply"):
            await flow.prepare_scene_inputs()
        assert len(calls) == 1

    asyncio.run(scenario())


def test_dynamic_zip_restores_radar_pose_and_keeps_manual_orientation_on_theme(monkeypatch):
    monkeypatch.setattr(gui_app, "_THEME_GUI_RESULT_CACHE", OrderedDict())
    c = builder(motion=True).context
    archive = offset_project().to_zip().getvalue()

    async def scenario():
        with param.parameterized.discard_events(c.human_room_scene_upload):
            c.human_room_scene_upload.param.update(filename="room.zip", value=archive)
        await c.on_human_room_controls(SimpleNamespace(obj=c.human_room_scene_upload, new=archive))
        assert c.current_dynamic_radar_position() == (20.0, 30.0, 0.0)
        assert c.current_dynamic_radar_orientation() == (40.0, -5.0, 2.0)
        assert c.board.value == "AWRL6844EVM"
        radar = next(t for t in c.human_room_scene.object.data if t.name == "Radar")
        assert (radar.x[0], radar.y[0], radar.z[0]) == (20.0, 30.0, 0.0)
        c.dynamic_radar_yaw.value = 68.0
        c.persist_gui_uploads()
        saved, uploads = dict(c.gui_session_storage.saved_state), dict(
            c.gui_session_storage.saved_uploads
        )
        restored = builder().context
        restored.restore_gui_session(SimpleNamespace(new=saved), page_ready=True)
        await restored.restore_gui_uploads(SimpleNamespace(new=uploads), page_ready=True)
        assert restored.human_room_state["preview"] is c.human_room_state["preview"]
        assert restored.current_dynamic_radar_position() == (20.0, 30.0, 0.0)
        assert restored.current_dynamic_radar_orientation()[0] == 68.0
        restored_radar = next(
            t for t in restored.human_room_scene.object.data if t.name == "Radar"
        )
        assert (restored_radar.x[0], restored_radar.y[0], restored_radar.z[0]) == (20.0, 30.0, 0.0)

    asyncio.run(scenario())


def test_cli_uses_archive_pose_and_accepts_explicit_overrides(tmp_path):
    archive = tmp_path / "room.zip"
    archive.write_bytes(offset_project().to_zip().getvalue())
    parse = lambda *args: scene_cli.resolve_config(scene_cli.build_parser().parse_args(args))
    config = parse("--scene", str(archive), "--dry-run")
    assert config["radar_position_m"] == [20.0, 30.0, 0.0]
    assert config["radar_orientation_deg"] == [40.0, -5.0, 2.0]
    assert config["board_model"] == "AWRL6844EVM"
    assert len(config["selected_tx_indices"]) == 4
    config = parse(
        "--scene",
        str(archive),
        "--radar-position",
        "0",
        "1",
        "2",
        "--radar-orientation",
        "0",
        "0",
        "0",
        "--board",
        "IWR6843AOPEVM",
    )
    assert config["radar_position_m"] == [0.0, 1.0, 2.0]
    assert config["radar_orientation_deg"] == [0.0, 0.0, 0.0]
    assert config["board_model"] == "IWR6843AOPEVM"


def test_cli_warns_on_config_radar_overrides_without_extracting_zip(tmp_path, monkeypatch, capsys):
    archive = tmp_path / "room.zip"
    with zipfile.ZipFile(offset_project().to_zip()) as original:
        with zipfile.ZipFile(archive, "w") as nested:
            for name in original.namelist():
                nested.writestr("bedroom/" + name, original.read(name))
    source = tmp_path / "config.json"
    config = scene_cli.default_config()
    config["scene_xml"] = archive.name
    source.write_text(json.dumps(config))
    opened = []
    open_member = zipfile.ZipFile.open

    def record_opened_member(archive, name, *args, **kwargs):
        opened.append(name.filename if isinstance(name, zipfile.ZipInfo) else name)
        return open_member(archive, name, *args, **kwargs)

    monkeypatch.setattr(zipfile.ZipFile, "open", record_opened_member)
    monkeypatch.setattr(
        scene_cli, "load_scene_xml", Mock(side_effect=AssertionError("no extraction"))
    )
    resolved = tmp_path / "resolved.json"
    assert (
        scene_cli.main(["--config", str(source), "--dry-run", "--write-config", str(resolved)])
        == 0
    )
    log = capsys.readouterr()
    assert "Config overrides the scene ZIP radar settings" in log.err
    assert all(
        key in log.err for key in ("board_model", "radar_position_m", "radar_orientation_deg")
    )
    assert opened == ["bedroom/scene.xml", "bedroom/radars.json"]
    assert json.loads(resolved.read_text()) == json.loads(log.out)
    assert json.loads(log.out)["radar_position_m"] == [0.0, 0.0, 0.0]


def test_theme_restore_keeps_legacy_results_missing_wideband_setting(monkeypatch):
    monkeypatch.setattr(gui_app, "_THEME_GUI_RESULT_CACHE", OrderedDict())
    monkeypatch.setattr(
        gui_app, "_human_room_results_view", lambda *a, **k: pn.pane.Markdown("cached result")
    )
    c = builder().context
    previous_result = object()
    c.human_room_state.update(result=previous_result, results={"po": previous_result})
    c.remember_result_settings("dynamic")
    c.persist_gui_session()
    saved = dict(c.gui_session_storage.saved_state)
    saved["po_defaults_version"] -= 1
    saved["solver_settings"] = dict(saved["solver_settings"])
    saved["solver_settings"].pop("po_wideband_integration")
    restored = builder().context
    restored.restore_gui_session(SimpleNamespace(new=saved), page_ready=True)
    assert restored.human_room_state["result"] is previous_result


def test_partial_failure_caches_results_and_download_handles_cleared_state(monkeypatch):
    monkeypatch.setattr(gui_app, "_THEME_GUI_RESULT_CACHE", OrderedDict())
    c = builder(motion=True).context
    result = SimpleNamespace(solver="po", adc=np.zeros((1, 1, 1, 1)))

    def run(**kwargs):
        if kwargs["solver"] == "po":
            return result
        raise RuntimeError("second solver failed")

    monkeypatch.setattr(gui_app, "run_human_room_experiment", run)
    monkeypatch.setattr(
        gui_app, "_human_room_results_view", lambda *a, **k: pn.pane.Markdown("retained")
    )
    caller_thread = threading.get_ident()

    def export(primary, *, solver_results):
        assert threading.get_ident() != caller_thread
        assert primary is result and solver_results == {"po": result}
        return BytesIO(b"bundle")

    monkeypatch.setattr(gui_app, "_human_room_export", export)

    async def scenario():
        await c.refresh_human_room_preview()
        for solver, widget in c.human_room_solver_checkboxes.items():
            widget.value = solver in {"rt", "po"}
        await c.on_run_human_room(None)
        assert "second solver failed" in c.human_room_status.object
        assert c.gui_session_state["dynamic_cacheable"]
        cached = gui_app._get_theme_gui_results(
            c.gui_session_storage.saved_state["gui_result_cache_key"]
        )
        assert cached["dynamic_results"] == {"po": result}
        restored = builder().context
        restored.restore_cached_gui_results(c.gui_session_storage.saved_state)
        assert restored.human_room_state["result"] is result
        assert (await c.human_room_download.callback()).getvalue() == b"bundle"
        c.human_room_state["result"] = None
        with pytest.raises(ValueError, match="No bundle is available"):
            await c.human_room_download.callback()

    asyncio.run(scenario())


@pytest.mark.parametrize("name", ["wall_north", "Wall_North", "WALL_NORTH"])
def test_wall_opacity_uses_case_insensitive_names(name):
    import plotly.graph_objects as go

    figure = gui_app._human_room_scene_figure(
        None,
        go,
        frame_index=0,
        room_boxes_override=({"id": name, "translate": [0, 0, 0], "scale": [0.1, 2, 2]},),
        plot_template="plotly_dark",
    )
    assert figure.data[0].opacity == 0.18


def test_cli_scene_archive_pose_reaches_the_simulation(monkeypatch, tmp_path):
    archive = tmp_path / "room.zip"
    archive.write_bytes(offset_project().to_zip().getvalue())
    monkeypatch.setattr(
        scene_cli,
        "load_amass_motion",
        lambda *a, **k: SimpleNamespace(sequence=SimpleNamespace(times=np.asarray([0.0, 0.1]))),
    )
    calls = []

    @wraps(scene_cli.run_human_room_experiment)
    def run(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(adc=np.zeros((1, 1, 1, 1)))

    monkeypatch.setattr(scene_cli, "run_human_room_experiment", run)
    monkeypatch.setattr(scene_cli, "_human_room_export", lambda *a, **k: BytesIO(b"bundle"))
    assert (
        scene_cli.main(
            [
                "--scene",
                str(archive),
                "--motion",
                str(tmp_path / "motion.npz"),
                "--output",
                str(tmp_path / "bundle.zip"),
                "--quiet",
            ]
        )
        == 0
    )
    assert calls[0]["radar_position_m"] == [20.0, 30.0, 0.0]
    assert calls[0]["radar_orientation_deg"] == [40.0, -5.0, 2.0]
    assert calls[0]["board_model"] == "AWRL6844EVM"
