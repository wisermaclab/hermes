# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Wireless System Research Group, McMaster University

"""Scene selection, validation and restoration must respect newer user work."""

import asyncio
import base64
from io import BytesIO
import json
from types import SimpleNamespace
import threading
from unittest.mock import Mock
import zipfile

import param
import pytest

pytest.importorskip("panel")

from mmWaveRadar.experiments import human_room
from mmWaveRadar.gui import app as gui_app
from mmWaveRadar import scene_io
from test_scene_followup_regressions import builder, offset_project


def select_upload(c, payload, filename="room.zip"):
    widget = c.human_room_scene_upload
    with param.parameterized.discard_events(widget):
        widget.param.update(value=payload, filename=filename)
    return SimpleNamespace(obj=widget, new=payload)


def test_editor_toggle_reuses_upload_without_resetting_manual_radar_settings(monkeypatch):
    app = builder()
    c = app.context
    unpack = Mock(wraps=gui_app._load_scene_upload)
    monkeypatch.setattr(gui_app, "_load_scene_upload", unpack)
    monkeypatch.setattr(human_room, "_load_environment_scene", lambda *a, **k: SimpleNamespace())

    async def scenario():
        await c.on_human_room_controls(select_upload(c, offset_project().to_zip().getvalue()))
        imported = c.current_human_room_scene()[0]
        assert c.board.value == "AWRL6844EVM"
        await c.scene_editor.apply(None)
        for widget, value in (
            (c.board, "IWR6843AOPEVM"),
            (c.dynamic_radar_yaw, 73),
            (c.chirp_repetition, 85),
        ):
            with param.parameterized.discard_events(widget):
                widget.value = value
        with param.parameterized.discard_events(c.scene_editor.enabled):
            c.scene_editor.enabled.value = False
        await c.scene_editor.on_enabled(None)
        assert c.current_human_room_scene()[0] is imported
        assert c.current_dynamic_radar_position() == (20.0, 30.0, 0.0)
        assert c.board.value == "IWR6843AOPEVM"
        assert c.dynamic_radar_yaw.value == 73
        assert c.chirp_repetition.value == 85
        assert unpack.call_count == 1

    asyncio.run(scenario())


def test_zip_defaults_wait_until_an_inflight_upload_becomes_active(monkeypatch):
    c = builder().context
    release = threading.Event()
    load = gui_app._load_scene_upload
    monkeypatch.setattr(human_room, "_load_environment_scene", lambda *a, **k: SimpleNamespace())

    async def scenario():
        started = asyncio.Event()
        loop = asyncio.get_running_loop()

        def import_zip(*args, **kwargs):
            loop.call_soon_threadsafe(started.set)
            assert release.wait(5)
            return load(*args, **kwargs)

        monkeypatch.setattr(gui_app, "_load_scene_upload", import_zip)
        event = select_upload(c, offset_project().to_zip().getvalue())
        task = asyncio.create_task(c.on_human_room_controls(event))
        try:
            await asyncio.wait_for(started.wait(), 2)
            assert await c.scene_editor.apply(None)
            original_board = c.board.value
            assert original_board != "AWRL6844EVM"
        finally:
            release.set()
            await task
        assert c.board.value == original_board
        c.scene_editor._set_enabled(False)
        await c.scene_editor.on_enabled(None)
        assert c.current_dynamic_radar_position() == (20.0, 30.0, 0.0)
        assert c.current_dynamic_radar_orientation() == (40.0, -5.0, 2.0)
        assert c.board.value == "AWRL6844EVM"

    asyncio.run(scenario())


@pytest.mark.parametrize("zipped", [False, True])
def test_applying_scene_without_radar_keeps_the_selected_board_and_waveform(monkeypatch, zipped):
    c = builder().context
    editor = c.scene_editor
    c.board.value = "AWRL6844EVM"
    c.chirp_repetition.value = 93
    c.num_adc_samples.value = 127
    c.tx_antennas.value = [1]
    monkeypatch.setattr(human_room, "_load_environment_scene", lambda *a, **k: SimpleNamespace())
    filename = "room.xml"
    payload = editor.project.scene_xml.portable_xml
    if zipped:
        data = BytesIO()
        with zipfile.ZipFile(data, "w") as archive:
            archive.writestr(filename, payload)
        filename, payload = "room.zip", data.getvalue()
    with param.parameterized.discard_events(editor.upload):
        editor.upload.param.update(filename=filename, value=payload)

    async def scenario():
        await editor.load_upload(None)
        assert editor.project.radar.board_model == c.board.value
        assert await editor.apply(None)
        assert c.board.value == "AWRL6844EVM"
        assert c.chirp_repetition.value == 93
        assert c.num_adc_samples.value == 127
        assert c.tx_antennas.value == [1]

    asyncio.run(scenario())


@pytest.mark.parametrize("cached", [None, {"static_result": None}])
def test_session_restore_without_editor_snapshot_keeps_the_saved_board(monkeypatch, cached):
    original = builder().context
    original.board.value = "AWRL6844EVM"
    original.chirp_repetition.value = 93
    original.persist_gui_session()
    state = dict(original.gui_session_storage.saved_state)
    monkeypatch.setattr(gui_app, "_get_theme_gui_results", lambda _key: cached)
    monkeypatch.setattr(human_room, "_load_environment_scene", lambda *a, **k: SimpleNamespace())
    restored = builder().context
    restored.restore_gui_session(SimpleNamespace(new=state), page_ready=True)

    assert restored.scene_editor.project.radar.board_model == "AWRL6844EVM"
    assert restored.scene_editor.hardware.value == "AWRL6844EVM"
    assert asyncio.run(restored.scene_editor.apply(None))
    assert restored.board.value == "AWRL6844EVM"
    assert restored.chirp_repetition.value == 93


def test_applied_only_board_sync_advances_the_editor_revision(monkeypatch):
    c = builder().context
    editor = c.scene_editor
    monkeypatch.setattr(human_room, "_load_environment_scene", lambda *a, **k: SimpleNamespace())
    assert asyncio.run(editor.apply(None))
    previous_board = c.board.value
    editor.hardware.value = "AWRL6844EVM"
    draft = editor.project
    revision = editor.revision

    editor.sync_board(previous_board, "IWR6843ISK")

    assert editor.project is draft
    assert editor.applied.radar.board_model == "IWR6843ISK"
    assert editor.revision == revision + 1


@pytest.mark.parametrize("apply_settings", [False, True])
def test_settings_board_change_is_committed_to_editor_only_on_apply(monkeypatch, apply_settings):
    c = builder().context
    editor = c.scene_editor
    monkeypatch.setattr(human_room, "_load_environment_scene", lambda *a, **k: SimpleNamespace())

    async def scenario():
        assert await editor.apply(None)
        previous = c.board.value
        c.on_open_settings(None)
        c.board.value = "AWRL6844EVM"
        assert editor.project.radar.board_model == previous
        assert editor.applied.radar.board_model == previous
        if apply_settings:
            await c.on_apply_solver_settings(None)
        else:
            await c.on_cancel_settings(None)
        expected = "AWRL6844EVM" if apply_settings else previous
        assert editor.project.radar.board_model == expected
        assert editor.applied.radar.board_model == expected
        assert editor.hardware.value == expected
        assert await editor.apply(None)
        assert c.board.value == expected

    asyncio.run(scenario())


def test_static_revert_updates_editor_and_exported_board(monkeypatch):
    c = builder().context
    editor = c.scene_editor
    monkeypatch.setattr(human_room, "_load_environment_scene", lambda *a, **k: SimpleNamespace())

    async def scenario():
        previous = c.board.value
        assert await editor.apply(None)
        c.board.value = "AWRL6844EVM"
        editor.pose["x"].value = 1.0
        assert editor.applied.radar.board_model == "AWRL6844EVM"
        await c.revert_page_settings("static")
        assert c.board.value == editor.hardware.value == previous
        assert editor.applied.radar.board_model == previous
        assert editor.project.radar.position_m[0] == 1.0
        with zipfile.ZipFile(await editor.export()) as archive:
            assert json.loads(archive.read("radars.json"))["radars"][0]["board_model"] == previous

    asyncio.run(scenario())


@pytest.mark.parametrize("finished", [False, True])
def test_apply_cannot_commit_if_a_run_started_during_validation(monkeypatch, finished):
    c = builder().context
    release = threading.Event()

    async def scenario():
        started = asyncio.Event()
        loop = asyncio.get_running_loop()

        def validate(*args, **kwargs):
            loop.call_soon_threadsafe(started.set)
            assert release.wait(5)
            return SimpleNamespace()

        monkeypatch.setattr(human_room, "_load_environment_scene", validate)
        task = asyncio.create_task(c.scene_editor.apply(None))
        try:
            await asyncio.wait_for(started.wait(), 2)
            c.human_room_state["revision"] += 1
            if not finished:
                c.set_gui_activity("dynamic", True)
            release.set()
            assert await task is False
            assert c.scene_editor.applied is None
            assert "Apply the scene again" in c.scene_editor.status.object
        finally:
            release.set()
            await task

    asyncio.run(scenario())


def test_coordinate_prefix_stays_in_field_until_it_becomes_valid():
    editor = builder().context.scene_editor
    editor._replace_project(offset_project())
    editor.pose["x"].value = 2  # A normal prefix of 21, outside X=15..25.
    assert editor.pose["x"].value == 2
    assert editor.project.radar.position_m[0] == 20
    assert not editor.save_placement(None)
    editor.pose["x"].value = 21
    assert editor.project.radar.position_m[0] == 21
    assert editor.save_placement(None)


@pytest.mark.parametrize("diagnostics", [False, True])
def test_playback_defers_when_replacement_scene_is_loading(monkeypatch, diagnostics):
    c = builder(motion=True).context
    asyncio.run(c.refresh_human_room_preview())
    old_figure = c.human_room_scene.object
    if diagnostics:
        monkeypatch.setattr(c, "diagnostics_for_time", lambda t: object())
    select_upload(c, b"pending scene")
    c.display_human_room_frame(0)
    assert c.human_room_scene.object is old_figure
    assert c.human_room_state["preview"] is not None


def test_start_during_import_reports_loading_without_export_check(monkeypatch):
    c = builder(motion=True).context
    select_upload(c, b"pending scene")
    check = Mock(side_effect=AssertionError("loading is not an export failure"))
    monkeypatch.setattr(gui_app, "validate_scene_export", check)
    asyncio.run(c.on_run_human_room(None))
    assert "Still loading" in c.human_room_status.object
    assert "export check failed" not in c.human_room_status.object
    assert not c.gui_activity_state["dynamic"]
    check.assert_not_called()


@pytest.mark.parametrize("fail", [False, True])
def test_stale_theme_restore_never_clears_newer_preview(monkeypatch, fail):
    c = builder(motion=True).context
    original = gui_app._load_scene_upload
    release = threading.Event()
    old = offset_project().to_zip().getvalue()
    new = c.scene_editor.project.to_zip().getvalue()

    async def scenario():
        await c.refresh_human_room_preview()
        started = asyncio.Event()
        loop = asyncio.get_running_loop()

        def load(payload, **kwargs):
            if payload == old:
                loop.call_soon_threadsafe(started.set)
                assert release.wait(5)
                if fail:
                    raise ValueError("outdated archive failed")
            return original(payload, **kwargs)

        monkeypatch.setattr(gui_app, "_load_scene_upload", load)
        restored = {
            "scene_xml": {"filename": "old.zip", "payload": base64.b64encode(old).decode()}
        }
        task = asyncio.create_task(
            c.restore_gui_uploads(SimpleNamespace(new=restored), page_ready=True)
        )
        try:
            await asyncio.wait_for(started.wait(), 2)
            await c.on_human_room_controls(select_upload(c, new, "new.zip"))
            preview, motion = c.human_room_state["preview"], c.human_room_state["loaded_motion"]
            assert preview is not None
            release.set()
            await task
            assert c.human_room_state["preview"] is preview
            assert c.human_room_state["loaded_motion"] is motion
            assert "load failed" not in c.human_room_status.object
            assert "still loading" not in c.human_room_status.object.lower()
        finally:
            release.set()
            await task

    asyncio.run(scenario())


@pytest.mark.parametrize("via_button", [False, True])
def test_failed_upload_can_retry_same_file(monkeypatch, via_button):
    app = builder()
    c = app.context
    raw = c.scene_editor.project.to_zip().getvalue()
    original = gui_app._load_scene_upload
    calls = []

    def load(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise OSError("temporary disk full")
        return original(*args, **kwargs)

    monkeypatch.setattr(gui_app, "_load_scene_upload", load)

    async def scenario():
        await c.on_human_room_controls(select_upload(c, raw))
        assert "temporary disk full" in c.human_room_status.object
        assert c.scene_import_retry.visible
        with pytest.raises(ValueError, match="temporary disk full"):
            c.current_human_room_scene()
        if via_button:
            await app._human_room.retry_scene_import()
        else:
            await c.on_human_room_controls(select_upload(c, raw))
        assert len(calls) == 2
        assert c.current_human_room_scene()[0] is not None
        assert not c.scene_import_retry.visible
        assert "load failed" not in c.human_room_status.object

    asyncio.run(scenario())


@pytest.mark.parametrize("original_scene", ["preset", "zip"])
def test_revert_discards_a_failed_scene_and_restores_the_run_settings(original_scene):
    app = builder(motion=True)
    c = app.context
    preset, archive = c.human_room_preset.value, None

    async def scenario():
        nonlocal archive
        if original_scene == "zip":
            archive = offset_project().to_zip().getvalue()
            await c.on_human_room_controls(select_upload(c, archive, "saved.zip"))
            assert c.board.value == "AWRL6844EVM"
        else:
            await c.refresh_human_room_preview()
        c.board.value = "IWR6843AOPEVM"
        c.dynamic_radar_yaw.value = 73
        c.dynamic_radar_pitch.value = -13
        c.chirp_repetition.value = 85
        c.human_room_start_time.value = 0.005
        result = object()
        c.human_room_state.update(result=result, results={"po": result})
        c.human_room_status.object = "**SIMULATION READY** · saved run"
        c.remember_result_settings("dynamic")
        original = c.capture_result_settings("dynamic")

        if archive is not None:
            replacement = c.scene_editor.project.to_zip().getvalue()
            await c.on_human_room_controls(select_upload(c, replacement, "other.zip"))
        await c.on_human_room_controls(select_upload(c, b"broken ZIP", "broken.zip"))
        # The real chooser sends an empty value back after the server clears it.
        c.human_room_scene_upload.param.update(value=None, filename=None)
        assert c.result_banners["dynamic"].visible
        assert c.scene_import_retry.visible
        assert not c.human_room_preset.disabled

        await app._session.revert_page_settings("dynamic")
        await asyncio.sleep(0)
        assert c.capture_result_settings("dynamic")["fingerprint"] == original["fingerprint"]
        assert c.human_room_state["result"] is result
        assert not c.result_banners["dynamic"].visible
        assert not c.scene_import_retry.visible
        assert c.human_room_state["preview"] is not None
        assert c.human_room_status.object == "**SIMULATION READY** · saved run"
        assert c.human_room_preset.value == preset
        if archive is not None:
            assert c.current_dynamic_radar_position() == (20.0, 30.0, 0.0)
            assert c.gui_session_storage.saved_uploads["scene_xml"]["filename"] == "saved.zip"
        else:
            assert c.current_human_room_scene() == (None, None)
            assert "scene_xml" not in c.gui_session_storage.saved_uploads

    asyncio.run(scenario())


def test_revert_reports_preview_failure_and_saves_restored_inputs(monkeypatch):
    app = builder(motion=True)
    c = app.context

    async def scenario():
        await c.refresh_human_room_preview()
        c.remember_result_settings("dynamic")
        c.dynamic_radar_yaw.value = 37
        monkeypatch.setattr(
            gui_app,
            "prepare_human_room_preview",
            Mock(side_effect=ValueError("preview unavailable")),
        )
        await app._session.revert_page_settings("dynamic")
        assert "preview unavailable" in c.human_room_status.object
        assert c.dynamic_radar_yaw.value == 0
        assert c.gui_session_storage.saved_state["dynamic_controls"]["radar_yaw"] == 0
        assert c.run_human_room.disabled

    asyncio.run(scenario())


def test_placement_preferences_survive_theme_reload_without_a_scene_edit():
    c = builder().context
    key = c.cache_current_gui_results()
    c.scene_editor.keep_in_room.value = False
    c.scene_editor.snap_grid.value = True
    saved = dict(c.gui_session_storage.saved_state)
    assert saved["gui_result_cache_key"] == key
    restored = builder().context
    restored.restore_cached_gui_results(saved)
    assert not restored.scene_editor.keep_in_room.value
    assert restored.scene_editor.snap_grid.value


def test_run_stays_disabled_until_motion_preview_finishes(monkeypatch):
    c = builder(motion=True).context
    release = threading.Event()
    original = gui_app.prepare_human_room_preview

    async def scenario():
        started = asyncio.Event()
        loop = asyncio.get_running_loop()

        def prepare(*args, **kwargs):
            loop.call_soon_threadsafe(started.set)
            assert release.wait(5)
            return original(*args, **kwargs)

        monkeypatch.setattr(gui_app, "prepare_human_room_preview", prepare)
        task = asyncio.create_task(c.refresh_human_room_preview())
        try:
            await asyncio.wait_for(started.wait(), 2)
            c.refresh_result_validity()
            assert c.run_human_room.disabled
            await c.on_run_human_room(None)
            assert "Still loading" in c.human_room_status.object
        finally:
            release.set()
            await task
        assert not c.run_human_room.disabled

    asyncio.run(scenario())


def test_session_close_during_preflight_cannot_start_a_simulation(monkeypatch):
    c = builder(motion=True).context
    release = threading.Event()
    run = Mock(side_effect=AssertionError("closed session must not start work"))
    monkeypatch.setattr(gui_app, "run_human_room_experiment", run)

    async def scenario():
        started = asyncio.Event()
        loop = asyncio.get_running_loop()

        def validate(*args):
            loop.call_soon_threadsafe(started.set)
            assert release.wait(5)

        monkeypatch.setattr(gui_app, "validate_scene_export", validate)
        task = asyncio.create_task(c.on_run_human_room(None))
        try:
            await asyncio.wait_for(started.wait(), 2)
            c.cancel_session_work(None)
        finally:
            release.set()
            await task
        run.assert_not_called()
        assert not c.gui_activity_state["dynamic"]

    asyncio.run(scenario())


@pytest.mark.parametrize("editor_upload", [False, True])
def test_session_close_stops_active_zip_extraction(monkeypatch, tmp_path, editor_upload):
    c = builder().context
    data = BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        archive.writestr("asset.bin", b"\0" * (2 * 1024**2))
        archive.writestr("scene.xml", '<scene version="3.0.0"/>')
    temporary_directory = scene_io.TemporaryDirectory
    workspace = tmp_path / "imports"
    workspace.mkdir()
    monkeypatch.setattr(
        scene_io,
        "TemporaryDirectory",
        lambda **kwargs: temporary_directory(dir=workspace, **kwargs),
    )
    release = threading.Event()
    read = zipfile.ZipExtFile.read
    chunks = []

    async def scenario():
        started = asyncio.Event()
        loop = asyncio.get_running_loop()

        def read_chunk(handle, n=-1):
            if handle.name == "asset.bin":
                chunks.append(n)
                loop.call_soon_threadsafe(started.set)
                assert release.wait(5)
            return read(handle, n)

        monkeypatch.setattr(zipfile.ZipExtFile, "read", read_chunk)
        if editor_upload:
            with param.parameterized.discard_events(c.scene_editor.upload):
                c.scene_editor.upload.param.update(value=data.getvalue(), filename="room.zip")
            task = asyncio.create_task(c.scene_editor.load_upload(None))
        else:
            task = asyncio.create_task(c.on_human_room_controls(select_upload(c, data.getvalue())))
        try:
            await asyncio.wait_for(started.wait(), 2)
            c.cancel_session_work(None)
        finally:
            release.set()
            await asyncio.gather(task, return_exceptions=True)
        assert len(chunks) == 1
        assert not list(workspace.iterdir())
        assert not c.scene_import_retry.visible

    asyncio.run(scenario())


def test_failed_settings_capture_does_not_leave_run_locked(monkeypatch):
    app = builder(motion=True)
    c = app.context
    check = Mock()
    run = Mock(side_effect=RuntimeError("solver reached"))
    monkeypatch.setattr(gui_app, "validate_scene_export", check)
    monkeypatch.setattr(gui_app, "run_human_room_experiment", run)

    async def scenario():
        await c.refresh_human_room_preview()
        with monkeypatch.context() as override:
            override.setattr(
                c, "capture_result_settings", Mock(side_effect=ValueError("capture failed"))
            )
            await c.on_run_human_room(None)
        assert "capture failed" in c.human_room_status.object
        check.assert_not_called()
        assert not c.run_human_room.disabled
        await c.on_run_human_room(None)
        check.assert_called_once()
        run.assert_called_once()

    asyncio.run(scenario())


def test_old_apply_error_does_not_replace_a_new_apply_success(monkeypatch):
    c = builder().context
    release = threading.Event()
    calls = []

    async def scenario():
        started = asyncio.Event()
        loop = asyncio.get_running_loop()

        def validate(*args, **kwargs):
            calls.append(1)
            if len(calls) == 1:
                loop.call_soon_threadsafe(started.set)
                assert release.wait(5)
                raise ValueError("obsolete validation failed")
            return SimpleNamespace()

        monkeypatch.setattr(human_room, "_load_environment_scene", validate)
        old = asyncio.create_task(c.scene_editor.apply(None))
        try:
            await asyncio.wait_for(started.wait(), 2)
            assert await c.scene_editor.apply(None)
            status = c.scene_editor.status.object
            release.set()
            assert await old is False
            assert c.scene_editor.status.object == status
        finally:
            release.set()
            await old

    asyncio.run(scenario())


@pytest.mark.parametrize("input_name", ["dynamic_radar_yaw", "human_room_upload"])
def test_inflight_input_changes_during_preflight_require_a_fresh_start(monkeypatch, input_name):
    c = builder(motion=True).context
    release = threading.Event()
    run = Mock(side_effect=AssertionError("changed inputs must not simulate"))
    monkeypatch.setattr(gui_app, "run_human_room_experiment", run)

    async def scenario():
        started = asyncio.Event()
        loop = asyncio.get_running_loop()

        def validate(*args):
            loop.call_soon_threadsafe(started.set)
            assert release.wait(5)

        monkeypatch.setattr(gui_app, "validate_scene_export", validate)
        task = asyncio.create_task(c.on_run_human_room(None))
        try:
            await asyncio.wait_for(started.wait(), 2)
            widget = getattr(c, input_name)
            with param.parameterized.discard_events(widget):
                widget.value = 30 if input_name == "dynamic_radar_yaw" else b"replacement motion"
        finally:
            release.set()
            await task
        assert "Inputs changed during validation" in c.human_room_status.object
        run.assert_not_called()
        assert not c.gui_activity_state["dynamic"]

    asyncio.run(scenario())
