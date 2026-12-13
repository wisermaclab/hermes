# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Wireless System Research Group, McMaster University

"""Scene import, publication, error reporting and session isolation regressions."""

import asyncio
from collections import OrderedDict
from functools import wraps
from io import BytesIO
import json
from types import SimpleNamespace
import threading
from unittest.mock import Mock

import numpy as np
import param
import pytest

pn = pytest.importorskip("panel")

from mmWaveRadar.gui import app as gui_app
from mmWaveRadar.gui import cli, scene_cli
from mmWaveRadar.gui.assembly import AppBuilder
from mmWaveRadar.gui.workflows.human_room import HumanRoomWorkflow
from mmWaveRadar.scene_editing import SceneProject
from mmWaveRadar.scene_io import SceneExportError, load_scene_xml, validate_scene_export


def builder_with_motion():
    builder = AppBuilder()
    builder.build()
    c = builder.context
    motion = BytesIO()
    np.savez(
        motion,
        vertices=[[[2.0, 0.0, 0.0], [2.0, 0.1, 0.0], [2.0, 0.0, 0.1]]],
        faces=[[0, 1, 2]],
        times=[0.0],
    )
    with param.parameterized.discard_events(c.human_room_upload):
        c.human_room_upload.param.update(filename="motion.npz", value=motion.getvalue())
    return builder


def unexportable_scene(tmp_path, kind):
    directory = tmp_path / "room"
    directory.mkdir()
    path = directory / "scene.xml"
    if kind == "large":
        path.write_bytes(b'<scene version="3.0.0">' + b" " * (2 * 1024**2) + b"</scene>")
    else:
        mesh = tmp_path / "outside.obj"
        mesh.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
        path.write_text(
            '<scene version="3.0.0"><shape type="obj">'
            '<string name="filename" value="../outside.obj"/></shape></scene>'
        )
    return path


@pytest.mark.parametrize("kind", ["large", "external"])
@pytest.mark.parametrize("termination", [None, InterruptedError, RuntimeError])
def test_nonportable_scene_can_simulate_but_cannot_export_a_gui_bundle(
    monkeypatch, tmp_path, kind, termination
):
    scene, name = load_scene_xml(unexportable_scene(tmp_path, kind))
    with pytest.raises(ValueError, match="cannot be exported"):
        validate_scene_export(scene)
    c = builder_with_motion().context
    monkeypatch.setattr(c, "current_human_room_scene", lambda: (scene, name))
    for solver, widget in c.human_room_solver_checkboxes.items():
        widget.value = solver == "rt" or (termination is not None and solver == "po")
    result = SimpleNamespace(adc=np.zeros((1, 1, 1, 1)), runtime_s=0.01)
    run = Mock(
        side_effect=[result, termination("second solver stopped")] if termination else [result]
    )
    monkeypatch.setattr(gui_app, "run_human_room_experiment", run)
    monkeypatch.setattr(
        gui_app, "_human_room_results_view", lambda *a, **k: pn.pane.Markdown("result")
    )
    export = Mock(side_effect=AssertionError("nonportable scene must not export"))
    monkeypatch.setattr(gui_app, "_human_room_export", export)
    asyncio.run(c.on_run_human_room(None))
    assert run.call_count == (2 if termination else 1)
    assert c.human_room_state["result"] is result
    assert "Bundle export unavailable" in c.human_room_status.object
    assert c.human_room_download.disabled
    assert "cannot be exported" in c.human_room_download.description
    with pytest.raises(ValueError, match="Bundle export unavailable"):
        asyncio.run(c.human_room_download.callback())
    export.assert_not_called()
    cached = gui_app._get_theme_gui_results(
        c.gui_session_storage.saved_state["gui_result_cache_key"]
    )
    assert cached["dynamic_export_error"]
    assert not c.human_room_state["running"]


@pytest.mark.parametrize("kind", ["large", "external"])
@pytest.mark.parametrize("failure", ["preflight", "force", "late_scene", "create", "publish"])
def test_cli_saves_a_checkpoint_and_fails_when_the_bundle_was_not_written(
    monkeypatch, tmp_path, kind, capsys, failure
):
    path = unexportable_scene(tmp_path, kind)
    output = tmp_path / "result.zip"
    existing = tmp_path / "result.results.npz"
    concurrent = tmp_path / "result.results-1.npz"
    rejected_before_export = failure in {"preflight", "force"}
    if not rejected_before_export:
        existing.write_bytes(b"earlier checkpoint")
    if failure == "force":
        output.write_bytes(b"previous bundle")
    load = Mock(
        return_value=SimpleNamespace(sequence=SimpleNamespace(times=np.asarray([0.0, 1.0])))
    )
    monkeypatch.setattr(scene_cli, "load_amass_motion", load)

    @wraps(scene_cli.run_human_room_experiment)
    def run(**kwargs):
        assert len(list(tmp_path.glob(".hermes-results-*.npz"))) == 1
        if not rejected_before_export:
            concurrent.write_bytes(b"checkpoint from another run")
        if failure == "publish":
            output.write_bytes(b"bundle from another run")
        values = dict.fromkeys(
            (
                "adc",
                "adc_times_s",
                "radar_position_m",
                "radar_orientation_rad",
                "ranges_m",
                "range_time_power",
                "range_time_ranges_m",
                "range_doppler_power",
                "range_doppler_ranges_m",
                "velocities_mps",
            ),
            np.asarray([1.0]),
        )
        return SimpleNamespace(
            **values, manifest=SimpleNamespace(to_dict=lambda: {"solver": kwargs["solver"]})
        )

    monkeypatch.setattr(scene_cli, "run_human_room_experiment", run)
    if not rejected_before_export:
        monkeypatch.setattr(scene_cli, "validate_scene_export", lambda scene: None)
    if failure == "publish":
        export = Mock(return_value=BytesIO(b"new bundle"))
    elif failure == "create":
        export = Mock(side_effect=KeyError("unrelated bundle generation error"))
    else:
        export = Mock(
            side_effect=SceneExportError("scene exceeded its bundle size limit after validation")
        )
    monkeypatch.setattr(scene_cli, "_human_room_export", export)
    assert (
        scene_cli.main(
            [
                "--motion",
                str(tmp_path / "motion.npz"),
                "--scene",
                str(path),
                "--solvers",
                "rt",
                "po",
                "--output",
                str(output),
                *(["--force"] if failure == "force" else []),
            ]
        )
        == 3
    )
    load.assert_called_once()
    if not rejected_before_export:
        export.assert_called_once()
        assert existing.read_bytes() == b"earlier checkpoint"
        assert concurrent.read_bytes() == b"checkpoint from another run"
        saved_path = tmp_path / "result.results-2.npz"
    else:
        export.assert_not_called()
        saved_path = existing
    if failure == "publish":
        assert output.read_bytes() == b"bundle from another run"
    elif failure == "force":
        assert output.read_bytes() == b"previous bundle"
    else:
        assert not output.exists()
    log = capsys.readouterr()
    assert "Bundle export failed" in log.err
    assert f"Saved results checkpoint to {saved_path}" in log.err
    assert "Saved" not in log.out
    with np.load(saved_path, allow_pickle=False) as saved:
        assert {"rt_adc", "po_adc", "rt_manifest_json", "po_manifest_json"} <= set(saved.files)
        error = {
            "preflight": "cannot be exported",
            "force": "cannot be exported",
            "late_scene": "size limit",
            "create": "unrelated bundle generation error",
            "publish": "FileExistsError",
        }[failure]
        assert error in str(saved["bundle_export_error"])
        assert json.loads(str(saved["config_json"]))["scene_xml"] == str(path)
        for key in saved.files:
            assert saved[key].dtype.kind != "O"
    assert not list(tmp_path.glob(".hermes-results-*.npz"))


def test_apply_scene_reports_motion_failure_and_switches_to_dynamic(monkeypatch):
    c = builder_with_motion().context
    c.tabs.active = 2
    monkeypatch.setattr(
        gui_app, "load_amass_motion", Mock(side_effect=ValueError("SMPL unavailable"))
    )
    asyncio.run(c.scene_editor.apply(None))
    assert c.scene_editor.enabled.value
    assert c.scene_editor.applied is not None
    assert c.tabs.active == 1
    assert "Dynamic input load failed" in c.human_room_status.object
    assert "SMPL unavailable" in c.human_room_status.object
    assert c.run_human_room.disabled and c.human_room_player.disabled
    assert all(button.disabled for button in c.human_room_transport_buttons)


def test_missing_mesh_dependency_reports_editor_upload_failure(monkeypatch):
    editor = builder_with_motion().context.scene_editor
    original = editor.project
    with param.parameterized.discard_events(editor.upload):
        editor.upload.param.update(filename="scene.zip", value=b"upload")
    monkeypatch.setattr(SceneProject, "load", Mock(side_effect=ImportError("mitsuba missing")))
    asyncio.run(editor.load_upload(None))
    assert editor.project is original
    assert "mitsuba missing" in editor.status.object
    assert not editor.upload.value


def test_dynamic_zip_import_and_mesh_loading_leave_the_event_loop_responsive(monkeypatch):
    context = SimpleNamespace(
        remote_access=False,
        human_room_scene_upload=SimpleNamespace(value=b"archive", filename="room.zip"),
    )
    workflow = HumanRoomWorkflow(context)
    release = threading.Event()
    main_thread = threading.get_ident()
    workers = []

    async def scenario():
        loop = asyncio.get_running_loop()
        started = asyncio.Event()

        def load(*args, **kwargs):
            workers.append(threading.get_ident())
            loop.call_soon_threadsafe(started.set)
            assert release.wait(5)
            return load_scene_xml(b'<scene version="3.0.0"/>')

        def geometry(source, **_kwargs):
            workers.append(threading.get_ident())
            return ()

        monkeypatch.setattr(gui_app, "_load_scene_upload", load)
        monkeypatch.setattr(gui_app, "_scene_preview_geometry", geometry)
        task = asyncio.create_task(workflow.prepare_scene_inputs())
        try:
            await asyncio.wait_for(started.wait(), 2)
            await asyncio.sleep(0)
            assert not task.done()
        finally:
            release.set()
            await task
        assert workflow.current_human_room_scene()[0] is workflow._scene_import

    asyncio.run(scenario())
    assert len(workers) == 2 and all(worker != main_thread for worker in workers)


def test_older_zip_import_cannot_replace_a_newer_upload(monkeypatch):
    upload = SimpleNamespace(value=b"old", filename="old.zip")
    workflow = HumanRoomWorkflow(
        SimpleNamespace(remote_access=False, human_room_scene_upload=upload)
    )
    release = threading.Event()

    async def scenario():
        loop = asyncio.get_running_loop()
        started = asyncio.Event()

        def load(payload, **kwargs):
            if payload == b"old":
                loop.call_soon_threadsafe(started.set)
                assert release.wait(5)
            return load_scene_xml(
                b'<scene version="3.0.0"/>', filename=kwargs["filename"].replace(".zip", ".xml")
            )

        monkeypatch.setattr(gui_app, "_load_scene_upload", load)
        monkeypatch.setattr(gui_app, "_scene_preview_geometry", lambda source, **_kwargs: ())
        older = asyncio.create_task(workflow.prepare_scene_inputs())
        try:
            await asyncio.wait_for(started.wait(), 2)
            upload.value, upload.filename = b"new", "new.zip"
            newer, _ = await workflow.prepare_scene_inputs()
        finally:
            release.set()
            await older
        assert workflow.current_human_room_scene() == (newer, "new.zip")

    asyncio.run(scenario())


def test_editor_edits_update_one_cache_entry_and_preserve_other_sessions(monkeypatch):
    monkeypatch.setattr(gui_app, "_THEME_GUI_RESULT_CACHE", OrderedDict())
    retained = [object(), object(), object()]
    keys = [gui_app._cache_theme_gui_results(static_result=result) for result in retained]
    c = builder_with_motion().context
    key = c.cache_current_gui_results()
    for i in range(1, 16):
        c.scene_editor.pose["x"].value = i / 10
        assert c.cache_current_gui_results() == key
    assert len(gui_app._THEME_GUI_RESULT_CACHE) == 4
    for other_key, result in zip(keys, retained):
        assert gui_app._get_theme_gui_results(other_key)["static_result"] is result
    snapshot = gui_app._get_theme_gui_results(key)["scene_editor"]
    assert snapshot["project"] is c.scene_editor.project


@pytest.mark.parametrize(
    "error", [ValueError("bad XML"), ImportError("mitsuba missing"), RuntimeError("missing mesh")]
)
def test_broken_bundle_scene_keeps_the_remaining_preview_usable(monkeypatch, tmp_path, error):
    scene = tmp_path / "scene.xml"
    scene.write_text('<scene version="3.0.0"><shape type="cube" id="floor"/></scene>')
    monkeypatch.setattr(gui_app, "_scene_preview_meshes", Mock(side_effect=error))
    assert [box["id"] for box in gui_app._bundle_scene_boxes(scene)] == ["floor"]


def test_missing_bundle_asset_keeps_cube_preview(tmp_path):
    scene = tmp_path / "scene.xml"
    scene.write_text(
        '<scene version="3.0.0"><shape type="cube" id="floor"/>'
        '<shape type="ply"><string name="filename" value="mesh.ply"/></shape></scene>'
    )
    assert [box["id"] for box in gui_app._bundle_scene_boxes(scene)] == ["floor"]


def test_bundle_preview_uses_saved_radar_position_and_orientation(monkeypatch):
    bundle = SimpleNamespace(
        scene_path=None,
        target_obj_path=None,
        sensor_config=SimpleNamespace(
            position=(20.0, -10.0, 12.0), orientation=(np.pi / 2, 0.0, 0.0)
        ),
    )
    monkeypatch.setattr(
        gui_app, "_bundle_mesh_sequence", lambda *args, **kwargs: (None, None, None)
    )
    import plotly.graph_objects as go

    figure = gui_app._bundle_scene_figure(
        SimpleNamespace(bundle=bundle, bundle_id="offset"), go, plot_template="plotly_dark"
    )
    radar = next(trace for trace in figure.data if trace.name == "Radar")
    np.testing.assert_allclose([radar.x[0], radar.y[0], radar.z[0]], [20.0, -10.0, 12.0])
    direction = next(trace for trace in figure.data if trace.name == "Radar boresight")
    np.testing.assert_allclose(
        [direction.x[1], direction.y[1], direction.z[1]], [20.0, -9.45, 12.0]
    )
    for axis in "xyz":
        limits = getattr(figure.layout.scene, f"{axis}axis").range
        assert (
            limits[0]
            <= min(getattr(direction, axis))
            <= max(getattr(direction, axis))
            <= limits[1]
        )


def test_outside_editor_radar_and_drag_handles_remain_visible():
    editor = builder_with_motion().context.scene_editor
    original_floor = np.column_stack(
        [getattr(editor.preview.object.data[0], axis) for axis in "xyz"]
    )
    editor.keep_in_room.value = False
    editor.move_radar.value = True
    for axis, value in zip("xyz", [100.0, -100.0, 25.0]):
        editor.pose[axis].value = value
    figure = editor.preview.object
    np.testing.assert_array_equal(
        np.column_stack([getattr(figure.data[0], axis) for axis in "xyz"]), original_floor
    )
    for trace in figure.data:
        if (trace.meta or {}).get("editor_kind") != "radar":
            continue
        for axis in "xyz":
            lower, upper = getattr(figure.layout.scene, f"{axis}axis").range
            assert lower <= min(getattr(trace, axis)) <= max(getattr(trace, axis)) <= upper


def test_gui_transport_limit_includes_scene_zip_limit(monkeypatch):
    served = {}
    monkeypatch.setattr(gui_app, "_MAX_SCENE_ZIP_UPLOAD_BYTES", 256 * 1024**2)
    monkeypatch.setattr(pn, "serve", lambda *args, **kwargs: served.update(kwargs))
    assert cli.main(["-np", "--no-browser"]) == 0
    assert served["websocket_max_message_size"] == cli._websocket_message_limit(
        256 * 1024**2 + gui_app._MAX_MOTION_UPLOAD_BYTES + gui_app._MAX_STATIC_MESH_UPLOAD_BYTES
    )


@pytest.mark.parametrize(
    "position", [[], [0, 0], [0, 0, 0, 0], [True, 0, 0], [float("nan"), 0, 0], [0, "bad", 0]]
)
def test_cli_dry_run_rejects_invalid_radar_position(tmp_path, position):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"radar_position_m": position}))
    with pytest.raises(SystemExit) as error:
        scene_cli.main(["--config", str(config), "--dry-run"])
    assert error.value.code == 2
